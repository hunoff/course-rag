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


class AgentStep(BaseModel):
    """Agent 的一步动作。

    为什么要逐步骤记录?Agent 和"单轮检索"最大的区别是**过程不可预测**:
    同一个问题,这次可能一次检索就够,下次可能拆成三轮。没有轨迹就没法解释
    "为什么答错",也没法测"循环是不是跑满了上限还在空转"。
    """

    round: int = Field(description="第几轮工具调用,0 表示规划阶段")
    action: str = Field(description="plan / presearch / tool_call / answer")
    tool: str | None = None
    arguments: dict = Field(default_factory=dict)
    hits: int = Field(default=0, description="本次调用命中片段数")
    elapsed_ms: float = Field(default=0.0)
    note: str | None = None


class AgentTrace(BaseModel):
    """一次 Agent 调用的完整轨迹,用于排查和 A/B 对照。"""

    impl: str = Field(description="langgraph / lightweight")
    route: str = Field(default="direct", description="复杂度判定结果:direct / decompose")
    plan_reason: str | None = None
    sub_questions: list[str] = Field(default_factory=list)
    rounds: int = Field(default=0, description="实际执行的工具轮数")
    steps: list[AgentStep] = Field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    total_ms: float = 0.0
    hit_cap: bool = Field(default=False, description="是否因触达循环上限而中断")

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.steps if s.tool]


class GateInfo(BaseModel):
    """闸门的两个信号与它们对应的阈值。

    为什么要把这个暴露出来?因为"拒答"是个结果,不是解释。同一句
    "相关度不足"可能是覆盖率没过、也可能是语义没过,而两者的修法完全不同:
    前者通常是切分或分词问题,后者是检索或阈值问题。
    没有这两个数字,回答"为什么拒了"就只能靠猜。

    只用于观测(Demo / 排查),不参与判定 —— 判定逻辑仍是 pipeline 里的那两行比较。
    """

    mode: str
    coverage: float = 0.0
    coverage_threshold: float = 0.0
    relevance: float = 0.0
    relevance_threshold: float = 0.0
    passed: bool = False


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
    # 只有 mode="agent" 才有轨迹。三档原有模式恒为 None,响应契约不变
    agent_trace: AgentTrace | None = None
    # 闸门信号,仅观测用;检索为空时没有信号可言,故为 None
    gate: GateInfo | None = None


class EvalCase(BaseModel):
    """评测集里的一条样本。"""

    question: str
    expected_keywords: list[str] = Field(
        default_factory=list, description="答案中应包含的关键点,用于判定答对与否"
    )
    should_refuse: bool = Field(default=False, description="是否属于知识库外问题,用于测拒答")
    category: str = Field(
        default="single_hop",
        description="题型:single_hop / multi_hop / out_of_scope / adversarial",
    )
    note: str | None = None


class EvalResult(BaseModel):
    """单条评测结果。"""

    question: str
    answer: str
    expected_keywords: list[str]
    keyword_hit: bool
    should_refuse: bool
    correctly_refused: bool
    # 系统实际有没有拒答。和 correctly_refused 是两个维度:
    # correctly_refused 是"判对了没有",refused 是"做了什么动作"。
    # 算拒答 precision/recall 需要后者(拒了但拒错了 = 误拒)。
    refused: bool = False
    confidence: float
    citations_count: int
    category: str = "single_hop"


class EvalReport(BaseModel):
    """评测汇总。"""

    total: int
    keyword_accuracy: float = Field(description="答案命中率")
    refusal_accuracy: float = Field(description="拒答准确率")
    citation_coverage: float = Field(description="引用覆盖率")
    hallucination_rate: float = Field(description="幻觉率:该拒答却编造了答案")
    cases: list[EvalResult]


SearchMode = Literal["vector", "bm25", "hybrid"]
