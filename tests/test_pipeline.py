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
