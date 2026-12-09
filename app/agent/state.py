"""LangGraph 的图状态定义。

状态里**只放跨步骤必需的原始数据**,不放能推导出来的东西:
- 放 candidates(候选片段 id + 得分),不放 Chunk 对象 —— 需要时按 id 取,
  这样状态是可 JSON 序列化的,换成持久化 checkpointer 时不用改代码
- 不放"当前一共命中几条"这类可由 candidates 算出的汇总值 ——
  存了就要在每处更新它,是状态膨胀和 bug 的主要来源

两个 reducer 是这里最容易踩的坑:
- messages 用 add_messages:漏写 reducer 时列表会被**整体覆盖**而不是追加,
  表现为"越循环越看不见前面的工具结果",而且不报错,极难查
- candidates / steps 用 operator.add:同理,工具轮一多就会只剩最后一轮
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Agent 图状态。

    total=False 是因为图是分步填充的:规划节点只写 route,
    工具节点只写 candidates —— 要求每个节点返回全量字段既啰嗦又容易写错。
    """

    # ---- 输入 ----
    question: str
    mode: str                       # 检索模式:hybrid / vector / bm25
    max_rounds: int

    # ---- 对话 ----
    # 必须是 Annotated[..., add_messages],否则工具结果会把历史整体覆盖
    messages: Annotated[list[Any], add_messages]

    # ---- 规划结果(plan 节点写) ----
    route: str                      # direct / decompose
    plan_reason: str
    sub_questions: list[str]

    # ---- 循环计数(tools 节点累加) ----
    rounds: int
    # 上一轮工具调用带来的**新**片段数。0 表示收敛 ——
    # 检索到的还是那几条,再循环只是烧 token
    last_new: int
    # 系统判定"不必再问模型了"。和 hit_cap 区分开:
    # 这是主动收尾(召回打满 / 无新增),hit_cap 是被上限强制中断
    force_stop: bool

    # ---- 累计产物(带 reducer,多轮追加) ----
    candidates: Annotated[list[dict], operator.add]   # {"chunk_id","score","query"}
    steps: Annotated[list[dict], operator.add]        # 轨迹,最后转 AgentStep
