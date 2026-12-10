"""流程编排层单元测试。

覆盖重点:
- 索引加载与强制重建(reindex 端点失效 bug 的回归测试)
- 拒答闸门的两个分支(coverage 过低 / relevance 过低)
- 引用校验闸门
- 查询向量缓存的跨后端污染(bug 的回归测试)
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import embeddings, pipeline
from app.config import get_settings


@pytest.fixture
def temp_index(tmp_path: Path):
    """把 INDEX_DIR 指到临时目录,并重置 pipeline 内部状态。

    同时把 embedding 后端切到 local(哈希向量)——
    否则测试会去加载 2.2GB 的 BGE-M3 模型,单测跑一次要 50 秒。
    单测只验证流程编排,不需要真实语义向量。
    """
    original_dir = pipeline.INDEX_DIR
    original_backend = get_settings().embedding_backend

    pipeline.INDEX_DIR = tmp_path / ".index"
    pipeline._indexed = False
    get_settings().embedding_backend = "local"
    embeddings._query_cache.clear()
    embeddings._cache_signature = ("local", "BAAI/bge-m3")

    yield pipeline.INDEX_DIR

    pipeline.INDEX_DIR = original_dir
    pipeline._indexed = False
    get_settings().embedding_backend = original_backend
    embeddings._query_cache.clear()
    embeddings._cache_signature = ("local", "BAAI/bge-m3")


class TestEnsureIndex:
    @pytest.mark.asyncio
    async def test_force_rebuild_picks_up_new_documents(self, temp_index, tmp_path):
        """回归测试:/reindex 端点曾经完全失效。

        原因:ensure_index_async 开头 `if _indexed: return True` 直接短路,
        新增的文档永远不会进索引。实测:加文档后调 reindex,chunks 数不变。
        """
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.md").write_text("# A\n\n第一篇文档。", encoding="utf-8")

        # 首次建索引
        ok = await pipeline.ensure_index_async(data_dir)
        assert ok is True
        first_count = len(pipeline.get_retriever().chunks)
        assert first_count == 1

        # 新增文档
        (data_dir / "b.md").write_text("# B\n\n第二篇文档。", encoding="utf-8")

        # 走 /reindex 端点的路径:force=True
        ok = await pipeline.ensure_index_async(data_dir, force=True)
        assert ok is True
        second_count = len(pipeline.get_retriever().chunks)
        assert second_count == 2, f"force 重建后应为 2 个片段,实际 {second_count}"

    @pytest.mark.asyncio
    async def test_force_rebuild_clears_stale_state(self, temp_index, tmp_path):
        """force 重建时不能残留旧的内存态。"""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.md").write_text("# A\n\n内容。", encoding="utf-8")

        await pipeline.ensure_index_async(data_dir)
        assert len(pipeline.get_retriever().chunks) == 1

        await pipeline.ensure_index_async(data_dir, force=True)
        # 重建后索引文件应只含新内容,不能出现重复累积
        chunks_file = temp_index / "chunks.json"
        if chunks_file.exists():
            data = json.loads(chunks_file.read_text(encoding="utf-8"))
            assert len(data) == len(pipeline.get_retriever().chunks)

    @pytest.mark.asyncio
    async def test_empty_data_dir_returns_false(self, temp_index, tmp_path):
        """空目录 → 建索引失败,而不是抛异常。"""
        data_dir = tmp_path / "empty"
        data_dir.mkdir()
        ok = await pipeline.ensure_index_async(data_dir)
        assert ok is False


class TestQueryCache:
    @pytest.mark.asyncio
    async def test_cache_cleared_when_backend_changes(self):
        """回归测试:查询向量缓存曾跨后端污染。

        缓存 key 只有文本 → 换 embedding 后端后,同一个问题仍命中旧后端的向量,
        而索引已按新后端重建,两边对不上导致检索错乱。
        """
        settings = get_settings()
        original = settings.embedding_backend

        try:
            settings.embedding_backend = "local"          # 哈希后端,无需 API
            embeddings._query_cache.clear()
            embeddings._cache_signature = ("local_st", "BAAI/bge-m3")  # 假装之前是别的后端

            await embeddings.embed_query("测试问题")

            assert embeddings._cache_signature[0] == "local", "后端变化后签名必须更新"
            assert len(embeddings._query_cache) == 1, "旧缓存应被清空,只留新的一条"
        finally:
            settings.embedding_backend = original
            embeddings._query_cache.clear()

    @pytest.mark.asyncio
    async def test_cache_still_hits_within_same_backend(self):
        """修了 bug 不能把缓存功能也废了 —— 同后端重复查询应命中缓存。"""
        settings = get_settings()
        original = settings.embedding_backend
        try:
            settings.embedding_backend = "local"
            embeddings._query_cache.clear()
            embeddings._cache_signature = ("local", "BAAI/bge-m3")

            await embeddings.embed_query("缓存命中测试")
            assert len(embeddings._query_cache) == 1

            await embeddings.embed_query("缓存命中测试")
            assert len(embeddings._query_cache) == 1, "重复查询不应新增缓存条目"
        finally:
            settings.embedding_backend = original
            embeddings._query_cache.clear()


class TestGateLogic:
    def test_thresholds_differ_per_mode(self):
        """阈值必须按检索模式分别标定 —— 三档的召回行为不同。"""
        settings = get_settings()
        cov_v, rel_v = settings.thresholds_for("vector")
        cov_b, rel_b = settings.thresholds_for("bm25")
        cov_h, rel_h = settings.thresholds_for("hybrid")
        # bm25 精确匹配强 → coverage 闸门更松;hybrid 召回更杂 → relevance 更严
        assert cov_b > cov_v
        assert rel_h < rel_v

    def test_unknown_mode_falls_back_to_global(self):
        settings = get_settings()
        cov, rel = settings.thresholds_for("不存在的模式")
        assert cov == settings.coverage_threshold
        assert rel == settings.relevance_threshold


class TestGateSignals:
    """闸门信号(gate)的暴露。

    动机:Demo 要回答"为什么拒了",而"相关度不足"这句话本身不含信息 ——
    是覆盖率没过还是语义没过,修法完全不同。所以把两个信号和阈值一起带出来。
    """

    @pytest.mark.asyncio
    async def test_gate_attached_to_result(self, temp_index, tmp_path, monkeypatch):
        """正常链路:gate 必须挂上,且数值与阈值同源。"""
        from app.schemas import AnswerResult, Citation

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "cache.md").write_text(
            "# 缓存\n\n缓存穿透是指查询不存在的数据,请求直接打到数据库。"
            "常用空值缓存与布隆过滤器防护。",
            encoding="utf-8",
        )
        await pipeline.ensure_index_async(data_dir)

        async def fake_generate(question, hits):
            # 用真实检索结果造引用,避免被"引用校验"闸门挡掉
            return AnswerResult(
                answer="缓存穿透用空值缓存和布隆过滤器防护。",
                confidence=0.9,
                used_context=True,
                citations=[
                    Citation(
                        chunk_id=hits[0][0].id,
                        source=hits[0][0].source,
                        page=hits[0][0].page,
                        snippet=hits[0][0].text[:40],
                    )
                ],
            )

        monkeypatch.setattr(pipeline, "generate_answer", fake_generate)

        result = await pipeline.answer_question("缓存穿透怎么防护?", mode="hybrid")
        assert result.gate is not None, "gate 没挂上,Demo 就无从解释判定过程"
        assert result.gate.mode == "hybrid"
        assert 0.0 <= result.gate.coverage <= 1.0
        assert 0.0 <= result.gate.relevance <= 1.0
        # 阈值必须来自同一模式的分模式配置,不能是全局兜底值
        cov_t, rel_t = get_settings().thresholds_for("hybrid")
        assert result.gate.coverage_threshold == cov_t
        assert result.gate.relevance_threshold == rel_t
        # passed 必须与"两个信号是否都达标"一致,不能是独立算的
        expected = result.gate.coverage >= cov_t and result.gate.relevance >= rel_t
        assert result.gate.passed is expected

    @pytest.mark.asyncio
    async def test_gate_attached_when_low_relevance_refusal(self, temp_index, tmp_path, monkeypatch):
        """被闸门拦下时也要带信号 —— 这时才是最需要解释的时刻。"""
        from app.schemas import AnswerResult

        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.md").write_text("# A\n\n全部内容都在这里。", encoding="utf-8")
        await pipeline.ensure_index_async(data_dir)

        async def fake_generate(question, hits):  # pragma: no cover - 不该被调用
            return AnswerResult(answer="should not be called", confidence=0.9)

        monkeypatch.setattr(pipeline, "generate_answer", fake_generate)

        result = await pipeline.answer_question(
            "如何用 Rust 从零实现操作系统内核并进行内存分页管理?", mode="hybrid"
        )
        assert result.refused is True
        assert result.gate is not None
        assert result.gate.passed is False
        # 拒答原因里出现的数字要与 gate 里的数字一致,不能两套口径
        assert f"{result.gate.coverage:.3f}" in (result.refuse_reason or "") or (
            f"{result.gate.relevance:.3f}" in (result.refuse_reason or "")
        )

    @pytest.mark.asyncio
    async def test_gate_is_none_on_empty_retrieval(self):
        """检索为空时没有信号可算,必须是 None 而不是全 0 的假信号。

        全 0 会被读成"覆盖率 0、相关度 0",让人误以为是阈值判下来的;
        实际根本没检索到东西,那是另一个问题(索引/向量对不上)。
        """
        result = await pipeline._gate_and_generate("随便问", [], [], "hybrid")
        assert result.refused is True
        assert result.refuse_reason == "no_retrieval"
        assert result.gate is None
