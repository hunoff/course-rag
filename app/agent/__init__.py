"""Agent 编排层统一入口。

两个实现共用同一套工具、同一份判定、同一份提示词,只有"循环由谁驱动"不同:

    impl="langgraph"   → app/agent/graph.py      状态图 + 条件边(主链路)
    impl="lightweight" → app/agent/lightweight.py  while 循环(对照版)

为什么要留一个可切换的 impl 参数,而不是直接选一个?
因为"用框架"和"用对了框架"是两件事。只有在同一套评测集上跑过两版,
才能回答"框架多花多少延迟、换来了什么"。这个参数就是那次对照实验的开关。
"""
from __future__ import annotations

from .base import MAX_ROUNDS, AgentOutcome
from .planner import Plan, plan_question

IMPLS = ("langgraph", "lightweight")
DEFAULT_IMPL = "langgraph"


def build_agent(impl: str = DEFAULT_IMPL, **kwargs):
    """返回一个 ``async (question, *, mode, max_rounds) -> AgentOutcome`` 的 runner。

    延迟导入实现模块:langgraph 是可选依赖,
    没装的时候原有 vector/bm25/hybrid 三档模式必须照常能用。
    """
    if impl not in IMPLS:
        raise ValueError(f"未知的编排实现:{impl},可选 {IMPLS}")

    if impl == "langgraph":
        from .graph import run_agent

        return lambda question, **kw: run_agent(question, **kw)

    from .lightweight import run_agent as run_light

    return lambda question, **kw: run_light(question, **kw)


async def run_agent(
    question: str,
    *,
    impl: str = DEFAULT_IMPL,
    mode: str = "hybrid",
    max_rounds: int = MAX_ROUNDS,
    **kwargs,
) -> AgentOutcome:
    """便捷入口,等价于 ``build_agent(impl)(question, ...)``。"""
    runner = build_agent(impl, **kwargs)
    return await runner(question, mode=mode, max_rounds=max_rounds)


__all__ = [
    "AgentOutcome",
    "DEFAULT_IMPL",
    "IMPLS",
    "MAX_ROUNDS",
    "Plan",
    "build_agent",
    "plan_question",
    "run_agent",
]
