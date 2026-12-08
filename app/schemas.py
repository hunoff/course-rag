"""数据结构定义。

这里用 Pydantic 做两件事:
1. 定义 LLM 的结构化输出格式 —— 让模型只能返回合法 JSON,而不是自由发挥
2. 定义 API 的请求/响应契约 —— 前后端解耦
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """切分后的文档片段。metadata 承载来源信息,用于引用溯源。"""

    id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None
    metadata: dict = Field(default_factory=dict)


class Citation(BaseModel):
    """引用溯源信息:答案里每句话都能追回原文。"""

    chunk_id: str
    source: str
    page: int | None = None
    snippet: str


class AnswerResult(BaseModel):
    """最终答案。

    refused 字段是本项目的关键设计:检索置信度不足时直接拒答,
    而不是让模型用自己的"知识"补全 —— 这是抑制幻觉的第一道闸门。
    """

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, description="综合置信度,低于阈值即拒答")
    refused: bool = False
    refuse_reason: str | None = None
    used_context: bool = Field(default=False, description="是否真的基于检索内容作答")


class EvalCase(BaseModel):
    """评测集里的一条样本。"""

    question: str
    expected_keywords: list[str] = Field(
        default_factory=list, description="答案中应包含的关键点,用于判定答对与否"
    )
    should_refuse: bool = Field(default=False, description="是否属于知识库外问题,用于测拒答")
    note: str | None = None


class EvalResult(BaseModel):
    """单条评测结果。"""

    question: str
    answer: str
    expected_keywords: list[str]
    keyword_hit: bool
    should_refuse: bool
    correctly_refused: bool
    confidence: float
    citations_count: int


class EvalReport(BaseModel):
    """评测汇总。"""

    total: int
    keyword_accuracy: float = Field(description="答案命中率")
    refusal_accuracy: float = Field(description="拒答准确率")
    citation_coverage: float = Field(description="引用覆盖率")
    hallucination_rate: float = Field(description="幻觉率:该拒答却编造了答案")
    cases: list[EvalResult]


SearchMode = Literal["vector", "bm25", "hybrid"]
