"""LangGraph 主链路:plan → (presearch) → agent ⇄ tools → END。

图结构:

    ┌────────┐  direct   ┌────────┐
    │  plan  │──────────▶│        │
    └───┬────┘            │ agent  │◀──┐
        │ decompose       │        │   │
        ▼                 └───┬────┘   │
    ┌──────────┐              │ tool_  │
    │presearch │─────────────▶│ calls  │
    └──────────┘              ▼        │
                          ┌────────┐   │
                          │ tools  │───┘
                          └────────┘
                               │ 无 tool_calls / 触达上限
                               ▼
                              END

两个刻意的设计:

**1. 循环必须有上限,且上限检查放在路由函数里。**
LangGraph 的回边(agent ⇄ tools)是最容易写成死循环的地方:模型只要一直返回
tool_calls,图就会一直转。这里两道保险 —— 路由函数显式判 rounds 上限,
图本身再设 recursion_limit。前者给出可解释的 "hit_cap" 标记,
后者兜住所有没预料到的路径。

**2. 图的产出是 hits,不是答案。**
生成、闸门、引用校验全部留在 pipeline 里复用。这样 Agent 层再怎么写坏,
也只是"检索得不好",不可能让原本 100% 的拒答判定失真。
"""
from __future__ import annotations

import json
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from ..config import get_settings
from ..schemas import AgentStep, AgentTrace
from ..tools import TOOL_SEARCH, TOOL_SPECS, merge_candidates, run_tool
from .base import (
    AGENT_SYSTEM_PROMPT,
    TOOL_RESULT_HINT,
    AgentOutcome,
    build_user_message,
    run_presearch,
)
from .planner import plan_question
from .state import AgentState

IMPL = "langgraph"


def _make_llm(settings):
    """DeepSeek 走 OpenAI 兼容协议,直接指向它的 base_url 即可。"""
    return ChatOpenAI(
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        temperature=0.0,
        timeout=60.0,
        max_retries=1,
    )


def _tool_call_fields(call: dict) -> tuple[str, dict, str]:
    """兼容两种 tool_call 结构。

    LangChain 给的是 {"name","args","id"},
    原始 OpenAI 响应给的是 {"function":{"name","arguments"},"id"}。
    编排层两种都可能拿到(取决于谁在调用),统一收敛在这里。
    """
    if "function" in call:
        fn = call.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        return fn.get("name", ""), args if isinstance(args, dict) else {}, call.get("id", "")
    return call.get("name", ""), call.get("args") or {}, call.get("id", "")


def build_graph(
    *,
    llm=None,
    mode: str = "hybrid",
    max_rounds: int = 3,
    plan_chat=None,
):
    """构造状态图。

    参数全部可注入,是为了能脱离真实模型做单测:
    假 LLM 只要实现 ``bind_tools()`` 和 ``ainvoke()`` 就够了。
    """
    settings = get_settings()
    llm = llm or _make_llm(settings)
    llm_with_tools = llm.bind_tools(TOOL_SPECS)

    async def plan_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        plan = await plan_question(state["question"], chat=plan_chat)
        step = AgentStep(
            round=0,
            action="plan",
            hits=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            note=f"{plan.route} / {plan.reason}",
        )
        return {
            "route": plan.route,
            "plan_reason": plan.reason,
            "sub_questions": plan.sub_questions,
            "steps": [step.model_dump()],
            # 首条人话消息在这里落地 —— 带上判定结果,让 agent 知道该拆还是不该拆
            "messages": [
                HumanMessage(
                    content=build_user_message(
                        state["question"], plan.route, plan.sub_questions
                    )
                )
            ],
        }

    async def presearch_node(state: AgentState) -> dict:
        """子问题预检索。逻辑与轻量版共用,只在这里做状态映射。"""
        candidates, steps, summary = await run_presearch(
            state["question"], state.get("sub_questions") or [], mode
        )
        return {
            "candidates": candidates,
            "steps": [s.model_dump() for s in steps],
            "messages": [HumanMessage(content=summary)],
        }

    async def agent_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        resp = await llm_with_tools.ainvoke(state["messages"])
        calls = getattr(resp, "tool_calls", None) or []
        step = AgentStep(
            round=state.get("rounds", 0),
            action="llm",
            hits=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            note=(
                "决定调用:" + ", ".join(c.get("name", "?") for c in calls)
                if calls
                else "不再调用工具"
            ),
        )
        return {"messages": [resp], "steps": [step.model_dump()]}

    async def tools_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        messages: list = []
        candidates: list[dict] = []
        steps: list[dict] = []
        this_round = state.get("rounds", 0) + 1
        existing = {c.get("chunk_id") for c in state.get("candidates", [])}
        max_search_hits = 0

        for call in calls:
            name, args, call_id = _tool_call_fields(call)
            t0 = time.perf_counter()
            outcome = await run_tool(name, args, mode=mode)
            elapsed = (time.perf_counter() - t0) * 1000
            if name == TOOL_SEARCH:
                max_search_hits = max(max_search_hits, len(outcome.chunks))

            # 工具结果必须以 role=tool 回传,并带上对应的 tool_call_id ——
            # 少这个 id,模型下一轮就不知道这条结果对应哪个调用
            messages.append(
                ToolMessage(
                    content=outcome.to_json() + TOOL_RESULT_HINT,
                    tool_call_id=call_id,
                    name=name or "unknown",
                )
            )
            candidates.extend(
                {"chunk_id": c.id, "score": s, "query": args.get("query", "")}
                for c, s in outcome.chunks
            )
            steps.append(
                AgentStep(
                    round=this_round,
                    action="tool_call",
                    tool=name,
                    arguments=args,
                    hits=len(outcome.chunks),
                    elapsed_ms=elapsed,
                    note=outcome.payload.get("error"),
                ).model_dump()
            )

        # 新增片段数 —— 收敛检测的依据。检索到的东西和上一轮完全一样,
        # 说明已经在知识库召回能力的天花板上,再循环只是烧 token
        new_ids = {c["chunk_id"] for c in candidates} - existing
        force_stop = False

        if not new_ids:
            steps.append(
                AgentStep(
                    round=this_round,
                    action="converge",
                    hits=0,
                    note="本轮无新增片段,判定已收敛",
                ).model_dump()
            )
            force_stop = True
        elif state.get("route") == "direct" and this_round == 1:
            # direct 路径语义上就是"一次检索能覆盖",首轮召回已经打满 top_k
            # 就没必要再问模型要不要补查 —— 实测模型出于"保险"会再列一遍目录,
            # 白花 1-2 秒。这里直接确定性收尾。
            top_k = get_settings().top_k
            if max_search_hits >= top_k:
                steps.append(
                    AgentStep(
                        round=this_round,
                        action="converge",
                        hits=max_search_hits,
                        note=f"direct 首轮召回已打满 top_k={top_k},跳过补充检索",
                    ).model_dump()
                )
                force_stop = True

        return {
            "messages": messages,
            "candidates": candidates,
            "steps": steps,
            "rounds": this_round,
            "last_new": len(new_ids),
            "force_stop": force_stop,
        }

    def route_after_plan(state: AgentState) -> str:
        return "presearch" if state.get("route") == "decompose" else "agent"

    def route_after_agent(state: AgentState) -> str:
        """agent 之后:还要不要调工具。"""
        messages = state.get("messages") or []
        if not messages:
            return END
        calls = getattr(messages[-1], "tool_calls", None) or []
        if not calls:
            return END
        if state.get("rounds", 0) >= max_rounds:
            return END
        if state.get("last_new", 1) == 0:
            return END
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        """tools 之后:还要不要回 agent。

        这条边必须是条件边,不能用 add_edge("tools", "agent") 直接连回去 ——
        无条件回边会**先**再跑一次 agent,然后才在 agent 的出口判断要不要停,
        白白多烧一次模型调用(实测框架版因此比轻量版多 1-2 秒)。
        收敛/打满的时候我们在 tools 这层就已经知道不需要再问了,直接出图。
        """
        return END if state.get("force_stop") else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("presearch", presearch_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.set_entry_point("plan")
    graph.add_conditional_edges("plan", route_after_plan, {"presearch": "presearch", "agent": "agent"})
    graph.add_edge("presearch", "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})
    return graph.compile()


def _last_ai_tool_calls(messages: list) -> list:
    """倒着找最后一条 assistant 消息的 tool_calls。

    不能直接看 messages[-1]:出图的那一刻末尾通常是 ToolMessage,
    它没有 tool_calls,会让"撞上限"的判定永远落空。
    """
    for msg in reversed(messages or []):
        calls = getattr(msg, "tool_calls", None)
        if calls is not None:
            return calls
    return []


def _build_trace(final: dict, elapsed_ms: float, max_rounds: int) -> AgentTrace:
    steps = [AgentStep(**s) for s in final.get("steps", [])]
    rounds = int(final.get("rounds", 0))
    last_calls = _last_ai_tool_calls(final.get("messages") or [])

    # 收敛和"撞上限"要分开:前者是正常收尾(库里就这么多东西 / 召回已打满),
    # 后者才是被强制中断,结果质量要打折看
    converged = any(s.action == "converge" for s in steps)

    return AgentTrace(
        impl=IMPL,
        route=final.get("route", "direct"),
        plan_reason=final.get("plan_reason"),
        sub_questions=final.get("sub_questions", []),
        rounds=rounds,
        steps=steps,
        llm_calls=sum(1 for s in steps if s.action in {"llm", "plan"}),
        tool_calls=sum(1 for s in steps if s.action in {"tool_call", "presearch"}),
        total_ms=elapsed_ms,
        hit_cap=bool(last_calls) and rounds >= max_rounds and not converged,
    )


async def run_agent(
    question: str,
    *,
    mode: str = "hybrid",
    max_rounds: int = 3,
    llm=None,
    plan_chat=None,
) -> AgentOutcome:
    """跑一次 LangGraph Agent。"""
    t0 = time.perf_counter()
    graph = build_graph(llm=llm, mode=mode, max_rounds=max_rounds, plan_chat=plan_chat)

    final = await graph.ainvoke(
        {
            "question": question,
            "mode": mode,
            "max_rounds": max_rounds,
            "rounds": 0,
            "candidates": [],
            "steps": [],
            "messages": [SystemMessage(content=AGENT_SYSTEM_PROMPT)],
        },
        # 图步数上限:每轮循环实际走 2 个节点(agent + tools),再加规划/预检索/收尾
        config={"recursion_limit": 2 * max_rounds + 8},
    )

    hits = merge_candidates(final.get("candidates", []))
    return AgentOutcome(
        hits=hits,
        trace=_build_trace(final, (time.perf_counter() - t0) * 1000, max_rounds),
    )
