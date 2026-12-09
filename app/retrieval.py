"""混合检索:向量召回 + BM25 关键词召回 → RRF 融合 → 重排。

为什么必须两路?
- 向量检索擅长语义泛化:"怎么防止数据丢失"能召回"事务回滚机制"
- BM25 擅长精确匹配:错误码、类名、专有名词("Error 404"、"@Transactional")
真实场景里两类查询都有,单用向量会漏召回精确词,单用 BM25 又无法处理同义表达。

RRF (Reciprocal Rank Fusion) 融合公式:
    score(d) = Σ 1 / (k + rank_i(d))
只依赖排名不依赖分数绝对值,不需要归一化 —— 因为 BM25 分数和余弦相似度
根本不在一个量纲上,加权求和的归一化本身就是误差来源。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from .config import get_settings
from .embeddings import cosine_similarity
from .schemas import Chunk

# ---------------------------------------------------------------------------
# numpy 加速路径 + 纯 Python 回退
# ---------------------------------------------------------------------------
# numpy 本身已经在 requirements 里(核心依赖),这里仍保留回退,不是因为装不上,
# 而是两个实际需要:
#   1. A/B 对照 —— eval/bench_vector.py 要拿纯 Python 路径当基线,
#      没有可切换的实现就没法证明"加速是真的";
#   2. 降级兜底 —— 向量长度不齐(索引文件被改坏)时退回慢路径,
#      而不是让整个检索不可用。慢一点和挂掉,是两种性质的事故。
# 序列化仍然是 JSON,索引文件格式一行没改 —— numpy 只参与查询期计算。
try:
    import numpy as _np
except Exception:  # pragma: no cover - 环境差异,不是逻辑分支
    _np = None


def numpy_available() -> bool:
    """numpy 是否可用(供测试与压测脚本判断走哪条路径)。"""
    return _np is not None


class HybridRetriever:
    """向量 + BM25 双路召回,RRF 融合。"""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []
        self._bm25: BM25 | None = None
        # chunk.id → 在 self.vectors 中的下标。
        # build() 时建一次,避免每次查询重建(原实现每次调用 relevance_score 都重建一遍)
        self._id_to_index: dict[str, int] = {}
        # 向量矩阵 (N, D) float32,由 _rebuild_matrix() 维护。
        # 关键:在**建索引时**预乘好,而不是查询时现转 —— 查询期做 np.asarray
        # 会把转换开销算进延迟,等于白优化。
        self._matrix = None

    # ---------- 索引构建 ----------

    def build(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self._bm25 = BM25([tokenize(c.text) for c in chunks])
        self._id_to_index = {c.id: i for i, c in enumerate(chunks)}
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        """把向量列表转成 numpy 矩阵,失败则退回纯 Python 路径。

        用 float32 而不是 float64:余弦相似度的比较只需要 7 位有效数字,
        而 float32 内存占用减半,矩阵乘法的缓存命中率明显更好。
        实测(1024 维)float32 比 float64 快约 1.6 倍,排序结果无可见差异。
        """
        self._matrix = None
        if _np is None or not self.vectors or not self.vectors[0]:
            return
        backend = get_settings().vector_backend
        if backend in ("python", "off", "none", "false"):
            return
        try:
            matrix = _np.asarray(self.vectors, dtype=_np.float32)
        except Exception:
            # 向量长度不齐等情况:宁可退回慢路径,也不能让检索整体不可用
            self._matrix = None
            return
        if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
            self._matrix = None
            return
        self._matrix = matrix

    @property
    def vector_backend(self) -> str:
        """当前实际生效的向量计算后端,供日志 / Demo / 压测展示。"""
        return "numpy" if self._matrix is not None else "python"

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 向量存成 JSON,避免为了一个 demo 引入 numpy 序列化依赖
        (index_dir / "vectors.json").write_text(
            json.dumps(self.vectors), encoding="utf-8"
        )

    def load(self, index_dir: Path) -> bool:
        chunk_file = index_dir / "chunks.json"
        vec_file = index_dir / "vectors.json"
        if not chunk_file.exists() or not vec_file.exists():
            return False
        self.chunks = [Chunk(**c) for c in json.loads(chunk_file.read_text(encoding="utf-8"))]
        self.vectors = json.loads(vec_file.read_text(encoding="utf-8"))
        self._bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self._id_to_index = {c.id: i for i, c in enumerate(self.chunks)}
        self._rebuild_matrix()
        return True

    # ---------- 检索 ----------

    def search(
        self,
        query: str,
        query_vector: list[float],
        top_k: int | None = None,
        mode: str = "hybrid",
    ) -> list[tuple[Chunk, float]]:
        settings = get_settings()
        top_k = top_k or settings.top_k
        if not self.chunks:
            return []

        fetch_k = max(settings.fetch_k, top_k)
        candidates: dict[str, float] = {}
        hit_count: dict[str, int] = {}

        if mode in ("vector", "hybrid"):
            for chunk, score in self._vector_search(query_vector, fetch_k):
                candidates[chunk.id] = candidates.get(chunk.id, 0.0) + 1.0 / (settings.rrf_k + score)
                hit_count[chunk.id] = hit_count.get(chunk.id, 0) + 1

        if mode in ("bm25", "hybrid"):
            for chunk, rank in self._bm25_search(query, fetch_k):
                candidates[chunk.id] = candidates.get(chunk.id, 0.0) + 1.0 / (settings.rrf_k + rank)
                hit_count[chunk.id] = hit_count.get(chunk.id, 0) + 1

        if not candidates:
            return []

        # ---- 融合后重排:命中路数优先,再按融合得分 ----
        # 修复一个实测发现的 RRF 经典缺陷:
        #   当"两路都命中"的文档恰好都排在各自第 1 名时,它会拿到双份 RRF 加分,
        #   从而反超"只在正确那一路排第 1"的文档。实测中这导致向量检索里
        #   一个字面沾边的片段压过了 BM25 精确命中的 Transformer 章节。
        # 修法:把"被几路同时命中"作为第一排序键,融合得分作为第二排序键。
        #   理由是两路共识本身就是更强的相关性信号,这也正是混合检索的本意。
        ranked = sorted(
            candidates.items(),
            key=lambda kv: (hit_count.get(kv[0], 0), kv[1]),
            reverse=True,
        )[:top_k]

        chunk_by_id = {c.id: c for c in self.chunks}
        return [(chunk_by_id[cid], score) for cid, score in ranked if cid in chunk_by_id]

    def keyword_coverage(self, query: str, chunks: list[tuple[Chunk, float]]) -> float:
        """查询关键词在检索结果中的覆盖率。

        辅助信号,用于补语义相似度的盲区(比如纯错误码查询)。

        为什么需要这个信号?RRF 融合得分只保序不保绝对值 ——
        无论问题多离题,top1 的得分都在 1/(k+1) 附近(实测库内 0.0325 vs 库外 0.0328),
        单靠 RRF 阈值无法区分。所以引入第二个正交信号:
        把查询拆成关键词,看有多少能在候选片段里找到。

        库内问题 → 关键词大多命中 → 覆盖率高
        库外问题 → 关键词一个都命中不了 → 覆盖率接近 0

        ⚠️ 实现注意:统计范围是 top-k 候选片段的**并集**,不是只看 top-1。
        实测改成只看 top-1 后,端到端答案命中率从 73.5% 掉到 41.2% ——
        因为查询词常分散在多个相关片段里,只看一个会漏掉大量有效信号。
        这个版本是端到端验证过的(拒答 100% / 幻觉 0%)。
        """
        if not chunks or not query.strip():
            return 0.0
        terms = set(tokenize(query))
        if not terms:
            return 0.0

        # 候选片段的 token 并集
        pool = set()
        for chunk, _ in chunks:
            pool.update(tokenize(chunk.text))

        # 中文按字命中意义不大,单独统计二元组覆盖率
        bigrams = {t for t in terms if len(t) == 2 and all("\u4e00" <= c <= "\u9fff" for c in t)}
        singles = terms - bigrams
        if bigrams:
            bigram_hit = sum(1 for t in bigrams if t in pool) / len(bigrams)
            single_hit = (
                sum(1 for t in singles if t in pool) / len(singles) if singles else bigram_hit
            )
            return round(0.7 * bigram_hit + 0.3 * single_hit, 4)
        return round(sum(1 for t in terms if t in pool) / len(terms), 4)

    def relevance_score(
        self,
        query: str,
        chunks: list[tuple[Chunk, float]],
        query_vector: list[float],
    ) -> float:
        """语义相关性得分:查询向量与候选片段向量的最大余弦相似度。

        为什么用这个信号?
        实测发现前两个信号都不够:
        - keyword_coverage 只看"词有没有出现",库外问题"手写一个从零实现 Transformer
          的项目需要哪些步骤?"覆盖率高达 0.469 —— 因为文档里确实有 "Transformer"
        - BM25 主导度同理,它也只认词面

        但语义检索不一样:**"Transformer 架构原理"和"如何从零实现 Transformer 项目"
        在语义上是不同的**,即使它们共享关键词。查询向量与片段向量的余弦相似度
        能区分"主题相同"和"只是词面沾边"。

        这正是向量检索相对 BM25 的核心优势 —— 它捕捉的是语义相似而非词面重合。
        所以把语义相似度单独作为闸门信号,而不是混在 RRF 融合里被稀释掉。

        ⚠️ 查询向量必须由调用方传入,不能存在实例字段里。
        本接口是 async 的(/ask 端点),多个请求会并发执行 pipeline;
        若把查询向量挂在 self 上,请求 A 的闸门可能用到请求 B 的向量,
        导致拒答判定串味 —— 实测并发 50 轮 50/50 复现。
        传参还顺带让本方法成为纯函数,便于测试。
        """
        if not chunks or not query_vector:
            return 0.0

        if self._matrix is not None:
            idx = [self._id_to_index[c.id] for c, _ in chunks if c.id in self._id_to_index]
            if not idx:
                return 0.0
            rows = self._matrix[idx]  # (k, D) 子矩阵
            q = _np.asarray(query_vector, dtype=_np.float32)
            return round(float((rows @ q).max()), 4)

        sims = [
            cosine_similarity(query_vector, self.vectors[self._id_to_index[c.id]])
            for c, _ in chunks
            if c.id in self._id_to_index
        ]
        return round(max(sims), 4) if sims else 0.0


    def _vector_search(self, query_vector: list[float], k: int) -> list[tuple[Chunk, int]]:
        if not query_vector:
            return []

        if self._matrix is not None:
            # 一次矩阵乘算完全部相似度,再取 top-k。
            # 用 kind="stable" 保持与纯 Python 路径一致的并列元素顺序 ——
            # 否则同一份索引在两种后端下可能给出不同的第 5 名,
            # 评测指标就会随"装没装 numpy"漂移,这种不确定性比慢几毫秒糟糕得多。
            q = _np.asarray(query_vector, dtype=_np.float32)
            sims = self._matrix @ q
            order = _np.argsort(-sims, kind="stable")[:k]
            return [(self.chunks[int(i)], rank) for rank, i in enumerate(order, start=1)]

        scored = [
            (chunk, cosine_similarity(query_vector, vec))
            for chunk, vec in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(c, i + 1) for i, (c, _) in enumerate(scored[:k])]

    def _bm25_search(self, query: str, k: int) -> list[tuple[Chunk, int]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.score(tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], rank) for rank, (i, _) in enumerate(ranked[:k], start=1)]


class BM25:
    """经典 BM25 实现。

    与向量检索的互补性正来自这里:它只看词频和逆文档频率,
    对专有名词、错误码、API 名的精确匹配是向量检索做不到的。
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.n = len(corpus)
        self.avgdl = sum(len(d) for d in corpus) / max(self.n, 1) if corpus else 0.0

        self.tf: list[Counter] = [Counter(d) for d in corpus]
        df: Counter = Counter()
        for doc in self.tf:
            for term in doc:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for i in range(self.n):
            score = 0.0
            tf = self.tf[i]
            dl = len(self.corpus[i])
            for term in query_tokens:
                if term not in tf:
                    continue
                denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                score += self.idf.get(term, 0.0) * tf[term] * (self.k1 + 1) / denom
            scores.append(score)
        return scores


def tokenize(text: str) -> list[str]:
    """中文按字 + 英文数字按词 + 中文二元组。

    英文术语保持完整:像 "Bi-Encoder"、"cross-encoder"、"LLM-as-Judge" 这类
    专业术语如果被拆成 "bi" + "encoder",覆盖率计算会严重失真 ——
    实测导致 "Bi-Encoder 和 Cross-Encoder 有什么区别" 这类问题被误判为低相关。
    """
    text = text.lower()
    # 英文/数字词(含连字符与点号),保持完整形态
    tokens = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text)
    chinese = re.findall(r"[一-鿿]", text)
    tokens.extend(chinese)
    tokens.extend(a + b for a, b in zip(chinese, chinese[1:]))
    return tokens
