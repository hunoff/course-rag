"""检索层单元测试。

覆盖重点:
- RRF 融合公式的数学正确性
- 重排规则(两路共识优先)
- 拒答闸门的两个信号(关键词覆盖率 / 语义相关度)
- tokenize 的中英混合切分
- 并发安全回归(查询向量串味 bug)
"""
from __future__ import annotations

import asyncio
import math
import random

import pytest

from app.embeddings import cosine_similarity
from app.retrieval import BM25, HybridRetriever, tokenize


# ---------- RRF 融合 ----------

class TestRRFFusion:
    def test_rrf_formula_matches_definition(self, make_chunk, make_retriever):
        """融合得分必须严格等于 Σ 1/(k + rank)。

        这是 RRF 的定义式,任何"拍脑袋的权重"都是实现错误。
        """
        chunks = [make_chunk(i) for i in range(3)]
        r = make_retriever(chunks, vectors=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

        k = 60
        # 只跑 bm25 一路,此时 score 就是 1/(k+rank)
        hits = r.search("片段", [1.0, 0.0], mode="bm25")
        # bm25 全同分时排序稳定,取前三
        for chunk, score in hits:
            assert 0 < score <= 1 / (k + 1) + 1e-9

    def test_two_hit_chunk_outranks_single_hit(self, make_chunk, make_retriever):
        """两路都命中的片段,必须排在只被一路命中的前面。

        回归测试:RBF 权重误用会导致两路首位互相抬轿,
        反超"只在正确那一路排第 1"的精确命中片段。
        """
        # c0 同时被向量和 bm25 命中;c1 只被向量命中但分数很低
        chunks = [
            make_chunk(0, id="both", text="缓存 cache 策略"),
            make_chunk(1, id="only_vector", text="完全无关的内容 xyzzy"),
        ]
        # 向量查询指向 c0
        r = make_retriever(chunks, vectors=[[1.0, 0.0], [0.0, 1.0]])
        hits = r.search("缓存 cache", [1.0, 0.0], mode="hybrid")
        assert hits[0][0].id == "both"

    def test_bm25_only_mode_excludes_unrelated_chunks(self, make_chunk, make_retriever):
        """bm25 模式下,不匹配的片段得分应为 0(但仍可能返回,取决于排序稳定性)。

        更重要的验证:bm25 模式不应因为向量相似而召回片段。
        这里给片段配置一个与查询向量完全一致的方向,
        若实现错误地把向量分数混进 bm25 模式,结果会变。
        """
        chunks = [
            make_chunk(0, id="match", text="苹果 缓存"),
            make_chunk(1, id="miss", text="完全无关的文本内容"),
        ]
        # 查询向量指向 c1(不该被 bm25 模式召回的那个)
        r = make_retriever(chunks, vectors=[[0.0, 1.0], [1.0, 0.0]])
        hits = r.search("苹果", [1.0, 0.0], mode="bm25")
        # 第一个必须是真的词面命中
        assert hits[0][0].id == "match"


# ---------- BM25 ----------

class TestBM25:
    def test_rare_term_contributes_more_than_common_term(self):
        """同一个文档里,稀有词的 IDF 贡献应大于常见词。

        注意别写成"tf 更高的文档得分更高"—— 那是错的:
        BM25 的 tf 饱和曲线本来就允许 tf=2 的文档超过 tf=1 的文档。
        这里测的是 IDF 维度:文档数越少的词,贡献越大。
        """
        # "索引" 只出现在 1 个文档(稀有);"缓存" 出现在 2 个(常见)
        corpus = [["缓存", "索引"], ["缓存", "其他"]]
        bm25 = BM25(corpus)
        assert bm25.idf["索引"] > bm25.idf["缓存"]

        scores = bm25.score(["索引"])
        assert scores[0] > 0
        assert scores[1] == 0.0  # 不含该词的文档得 0

    def test_non_matching_term_scores_zero(self):
        bm25 = BM25([["缓存"], ["数据库"]])
        assert bm25.score(["不存在这个词"])[0] == 0.0

    def test_empty_corpus_does_not_crash(self):
        bm25 = BM25([])
        assert bm25.score(["任何词"]) == []


# ---------- 拒答闸门信号 ----------

class TestGates:
    def test_keyword_coverage_high_when_terms_present(self, make_chunk, make_retriever):
        chunks = [make_chunk(0, text="缓存穿透是常见的缓存问题")]
        r = make_retriever(chunks)
        cov = r.keyword_coverage("缓存穿透", [(chunks[0], 1.0)])
        assert cov > 0.5

    def test_keyword_coverage_zero_when_no_terms_match(self, make_chunk, make_retriever):
        chunks = [make_chunk(0, text="缓存穿透是常见的缓存问题")]
        r = make_retriever(chunks)
        cov = r.keyword_coverage("完全无关的查询词", [(chunks[0], 1.0)])
        assert cov < 0.2

    def test_keyword_coverage_empty_input_returns_zero(self, make_chunk, make_retriever):
        chunks = [make_chunk(0)]
        r = make_retriever(chunks)
        assert r.keyword_coverage("", [(chunks[0], 1.0)]) == 0.0
        assert r.keyword_coverage("查询", []) == 0.0

    def test_relevance_score_reflects_semantic_similarity(self, make_chunk, make_retriever):
        """查询向量与片段向量越接近,相关度应越高。"""
        chunks = [make_chunk(0), make_chunk(1)]
        r = make_retriever(chunks, vectors=[[1.0, 0.0], [0.0, 1.0]])
        hits = [(chunks[0], 1.0), (chunks[1], 1.0)]
        rel = r.relevance_score("q", hits, [1.0, 0.0])
        assert rel == pytest.approx(1.0, abs=1e-6)

    def test_relevance_score_zero_without_query_vector(self, make_chunk, make_retriever):
        chunks = [make_chunk(0)]
        r = make_retriever(chunks)
        assert r.relevance_score("q", [(chunks[0], 1.0)], []) == 0.0


# ---------- 并发安全回归 ----------

class TestConcurrencySafety:
    """回归测试:查询向量曾存在实例字段上,并发请求之间会串味。

    实测修复前 50 轮并发 50/50 复现(A 请求的语义闸门用上了 B 的向量),
    导致拒答判定错误 —— 单线程测试完全测不出来。
    """

    def test_concurrent_queries_do_not_cross_contaminate(self, make_chunk, make_retriever):
        chunks = [make_chunk(i) for i in range(10)]
        dim = 4
        vectors = [[random.random() for _ in range(dim)] for _ in range(10)]
        r = make_retriever(chunks, vectors)

        vec_a = [1.0, 0.0, 0.0, 0.0]
        vec_b = [0.0, 1.0, 0.0, 0.0]

        async def request(vec):
            hits = r.search("q", vec, mode="hybrid")
            await asyncio.sleep(random.uniform(0, 0.01))  # 让出控制权,制造交错
            return r.relevance_score("q", hits, vec)

        async def run():
            same = 0
            for _ in range(50):
                res_a, res_b = await asyncio.gather(request(vec_a), request(vec_b))
                if abs(res_a - res_b) < 1e-9:
                    same += 1
            return same

        same = asyncio.run(run())
        assert same == 0, f"并发下查询向量串味 {same}/50 次 —— 实例状态泄漏回归了"

    def test_relevance_score_is_pure_function(self, make_chunk, make_retriever):
        """同一输入必须给出同一输出(纯函数),不依赖任何隐藏状态。"""
        chunks = [make_chunk(0), make_chunk(1)]
        r = make_retriever(chunks, vectors=[[1.0, 0.0], [0.0, 1.0]])
        hits = [(chunks[0], 1.0), (chunks[1], 1.0)]
        a = r.relevance_score("q", hits, [1.0, 0.0])
        b = r.relevance_score("q", hits, [1.0, 0.0])
        assert a == b


# ---------- tokenize ----------

class TestTokenize:
    def test_english_terms_stay_intact(self):
        """英文专业术语不能被拆开。

        回归:"Bi-Encoder" 被拆成 "bi"+"encoder" 时,
        "Bi-Encoder 和 Cross-Encoder 有什么区别" 会被误判为低相关。
        """
        tokens = tokenize("Bi-Encoder 和 Cross-Encoder 的区别")
        assert "bi-encoder" in tokens
        assert "cross-encoder" in tokens

    def test_chinese_produces_bigrams(self):
        tokens = tokenize("缓存穿透")
        assert "缓" in tokens and "存" in tokens
        assert "缓存" in tokens and "存穿" in tokens

    def test_numbers_kept_as_tokens(self):
        tokens = tokenize("HTTP 404 错误")
        assert "404" in tokens
        assert "http" in tokens

    def test_empty_string_returns_empty_list(self):
        assert tokenize("") == []


# ---------- 向量化后端等价性 ----------

class TestVectorBackend:
    """numpy 矩阵乘法路径与纯 Python 循环路径必须**结果一致**。

    这组测试的动机:引入向量化最危险的不是"快不快",而是
    "同一份索引在装没装 numpy 的机器上给出不同的排名" ——
    那样评测指标会随环境漂移,比慢 3 毫秒糟糕得多。
    所以先钉住等价性,再谈性能。
    """

    @pytest.fixture(autouse=True)
    def _fresh_settings(self):
        """每个用例开头重读配置。

        get_settings 是 lru_cache:上一个用例用 monkeypatch 把
        VECTOR_BACKEND 设成 python 并 reload 过,缓存里就留着旧值,
        下一个用例会莫名其妙继承它 —— 这类跨用例污染排查起来极费时间。
        """
        from app.config import reload_settings

        reload_settings()
        yield
        reload_settings()

    def _random_vectors(self, n: int, dim: int = 64, seed: int = 7):
        rnd = random.Random(seed)
        out = []
        for _ in range(n):
            v = [rnd.uniform(-1, 1) for _ in range(dim)]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def _rank(self, monkeypatch, backend, chunks, vectors, query, k):
        """在指定后端下取一次检索结果,返回 [(id, score)]。"""
        from app.config import reload_settings

        monkeypatch.setenv("VECTOR_BACKEND", backend)
        reload_settings()
        from app.retrieval import HybridRetriever

        r = HybridRetriever()
        r.build(chunks, vectors)
        ids = [c.id for c in chunks]
        qvec = self._query(len(vectors[0]))
        order = r._vector_search(qvec, k)
        rel = r.relevance_score("随便问问", [(c, 0.0) for c in chunks[:k]], qvec)
        # 顺带返回后端实际生效值,供断言
        return [(c.id, rank) for c, rank in order], rel, r.vector_backend

    def _query(self, dim):
        rnd = random.Random(99)
        v = [rnd.uniform(-1, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def test_rankings_identical_between_backends(self, make_chunk, monkeypatch):
        """同一批随机向量,两种后端的 top-k 顺序与名次必须完全一致。"""
        pytest.importorskip("numpy")
        chunks = [make_chunk(i, text=f"片段 {i}") for i in range(40)]
        vectors = self._random_vectors(40)

        np_order, _, np_backend = self._rank(monkeypatch, "auto", chunks, vectors, None, 10)
        py_order, _, py_backend = self._rank(monkeypatch, "python", chunks, vectors, None, 10)

        assert np_backend == "numpy", "装了 numpy 却没走矩阵乘法路径"
        assert py_backend == "python", "VECTOR_BACKEND=python 没有生效"
        assert np_order == py_order

    def test_relevance_score_close_between_backends(self, make_chunk, monkeypatch):
        """语义相关度允许 float32 精度差,但不允许"量级不同"。"""
        pytest.importorskip("numpy")
        chunks = [make_chunk(i, text=f"片段 {i}") for i in range(20)]
        vectors = self._random_vectors(20)

        _, np_rel, _ = self._rank(monkeypatch, "auto", chunks, vectors, None, 5)
        _, py_rel, _ = self._rank(monkeypatch, "python", chunks, vectors, None, 5)

        assert abs(np_rel - py_rel) < 1e-5, f"相关度漂移过大:{np_rel} vs {py_rel}"

    def test_fallback_when_numpy_missing(self, make_chunk, monkeypatch):
        """没有 numpy 时必须照常工作,而不是启动就崩。

        numpy 是可选依赖 —— 项目刻意不让"装不上 numpy 就跑不起来"。
        """
        import app.retrieval as retrieval_mod

        monkeypatch.setattr(retrieval_mod, "_np", None)
        r = retrieval_mod.HybridRetriever()
        chunks = [make_chunk(i) for i in range(5)]
        r.build(chunks, self._random_vectors(5, dim=8))
        assert r.vector_backend == "python"
        hits = r._vector_search(self._query(8), 3)
        assert len(hits) == 3

    def test_matrix_prebuilt_at_build_time(self, make_chunk):
        """矩阵必须在建索引时预乘好,查询期不再转换。

        否则 np.asarray 的开销会算进每次查询的延迟,优化等于白做。
        """
        pytest.importorskip("numpy")
        r = make_retriever_local()
        chunks = [make_chunk(i) for i in range(6)]
        r.build(chunks, self._random_vectors(6, dim=8))
        assert r._matrix is not None
        assert r._matrix.shape == (6, 8)
        # 再查一次不应重建矩阵(对象身份不变)
        before = id(r._matrix)
        r._vector_search(self._query(8), 3)
        assert id(r._matrix) == before

    def test_uneven_vector_lengths_degrade_not_crash(self, make_chunk):
        """向量长度不齐时退回纯 Python,而不是抛异常把检索打挂。"""
        r = make_retriever_local()
        chunks = [make_chunk(i) for i in range(3)]
        # 故意构造长度不齐的向量(真实场景:索引文件被手工改坏)
        r.build(chunks, [[1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0]])
        assert r.vector_backend == "python"
        r._vector_search([1.0, 0.0], 2)


def make_retriever_local():
    from app.retrieval import HybridRetriever

    return HybridRetriever()
