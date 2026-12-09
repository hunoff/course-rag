"""pytest 共享夹具。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 保证能 import app 包
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas import Chunk  # noqa: E402


@pytest.fixture
def make_chunk():
    """构造 Chunk 的工厂函数,避免每个测试都写全字段。"""

    def _make(idx: int, text: str = "", **kw) -> Chunk:
        return Chunk(
            id=kw.pop("id", f"c{idx}"),
            text=text or f"片段 {idx} 的内容",
            source=kw.pop("source", "test.md"),
            page=kw.pop("page", 1),
            section=kw.pop("section", "小节"),
            **kw,
        )

    return _make


@pytest.fixture
def make_retriever():
    """构造 HybridRetriever 的工厂函数。

    用可控的假向量,不依赖 embedding 模型 —— 单测必须快且离线可跑。
    """
    from app.retrieval import HybridRetriever

    def _make(chunks, vectors=None):
        r = HybridRetriever()
        if vectors is None:
            # 默认给每个片段一个可区分的单位向量
            dim = 4
            vectors = []
            for i in range(len(chunks)):
                v = [0.0] * dim
                v[i % dim] = 1.0
                vectors.append(v)
        r.build(chunks, vectors)
        return r

    return _make
