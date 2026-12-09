"""自研轻量编排 —— A/B 对照版。

它不是"框架版的简化版",而是**同一套逻辑的另一种写法**:
同样的工具、同样的判定、同样的循环上限,区别只在"循环由谁驱动"。
LangGraph 把循环表达成状态图的回边,这里表达成一个 while。

保留它不是为了炫技,是为了能在面试里回答"为什么用框架":
只有两版都跑过同一套评测,才谈得上"框架多花多少延迟、换来什么"。
没有对照就选框架,那是跟风;有对照再选,那是选型。

和框架版的行为差异(有意为之,且会被 A/B 评测量化):
- 消息是原始 dict(list[dict]),不是 LangChain 的 Message 对象
  → 少一层序列化开销,但不能直接用 LangGraph 的 checkpointer 断点续跑
- 状态是一组局部变量,不是可恢复的 TypedDict
  → 加一种工具要动循环体里的分发逻辑,框架版只需往 TOOL_SPECS 加一条
"""
from __future__ import annotations

import json
import time

from ..config import get_settings
from ..llm import generate_with_tools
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

IMPL = "lightweight"


def _parse_args(raw) -> dict:
    """工具参数可能是 JSON 字符串(原始 OpenAI 协议),也可能已经是 dict。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


async def run_agent(
    question: str,
    *,
    mode: str = "hybrid",
    max_rounds: int = 3,
    chat=None,
    plan_chat=None,
) -> AgentOutcome:
    """跑一次自研轻量 Agent。

    Args:
        chat: 可注入的对话函数 ``async (messages, tools) -> dict``,测试用
    """
    t0 = time.perf_counter()
    chat = chat or generate_with_tools

    steps: list[AgentStep] = []
    candidates: list[dict] = []
    llm_calls = 0

    # ---- 规划 ----
    tp = time.perf_counter()
    plan = await plan_question(question, chat=plan_chat)
    llm_calls += 1
    steps.append(
        AgentStep(
            round=0,
            action="plan",
            elapsed_ms=(time.perf_counter() - tp) * 1000,
            note=f"{plan.route} / {plan.reason}",
        )
    )

    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_message(question, plan.route, plan.sub_questions),
        },
    ]

    # ---- 多跳:预检索 ----
    if plan.need_decompose:
        pre_cands, pre_steps, summary = await run_presearch(question, plan.sub_questions, mode)
        candidates.extend(pre_cands)
        steps.extend(pre_steps)
        messages.append({"role": "user", "content": summary})

    # ---- 决策循环 ----
    rounds = 0
    hit_cap = False
    seen_ids: set[str] = {c["chunk_id"] for c in candidates}
    while True:
        tl = time.perf_counter()
        try:
            reply = await chat(messages, TOOL_SPECS)
        except Exception as exc:  # 模型调用失败不能把整个问答打崩
            steps.append(
                AgentStep(
                    round=rounds,
                    action="llm",
                    elapsed_ms=(time.perf_counter() - tl) * 1000,
                    note=f"调用失败:{type(exc).__name__},提前收尾",
                )
            )
            break
        llm_calls += 1

        tool_calls = reply.get("tool_calls") or []
        steps.append(
            AgentStep(
                round=rounds,
                action="llm",
                elapsed_ms=(time.perf_counter() - tl) * 1000,
                note=(
                    "决定调用:" + ", ".join(c.get("function", {}).get("name", "?") for c in tool_calls)
                    if tool_calls
                    else "不再调用工具"
                ),
            )
        )

        if not tool_calls:
            break
        # 上限检查放在"还想继续调工具"之后 —— 只有模型确实还想调,才算被迫中断
        if rounds >= max_rounds:
            hit_cap = True
            break

        # assistant 的 tool_calls 必须原样回传,否则下一轮 role=tool 的消息找不到归属
        messages.append(
            {
                "role": "assistant",
                "content": reply.get("content") or "",
                "tool_calls": tool_calls,
            }
        )

        rounds += 1
        new_in_round = 0
        max_search_hits = 0
        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args = _parse_args(fn.get("arguments"))
            ts = time.perf_counter()
            outcome = await run_tool(name, args, mode=mode)
            elapsed = (time.perf_counter() - ts) * 1000
            if name == TOOL_SEARCH:
                max_search_hits = max(max_search_hits, len(outcome.chunks))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": name or "unknown",
                    "content": outcome.to_json() + TOOL_RESULT_HINT,
                }
            )
            for c, s in outcome.chunks:
                if c.id not in seen_ids:
                    seen_ids.add(c.id)
                    new_in_round += 1
                candidates.append({"chunk_id": c.id, "score": s, "query": args.get("query", "")})
            steps.append(
                AgentStep(
                    round=rounds,
                    action="tool_call",
                    tool=name,
                    arguments=args,
                    hits=len(outcome.chunks),
                    elapsed_ms=elapsed,
                    note=outcome.payload.get("error"),
                )
            )

        if new_in_round == 0:
            # 和框架版同样的收敛判定:本轮一条新片段都没有,再循环也没有增量
            steps.append(
                AgentStep(
                    round=rounds,
                    action="converge",
                    note="本轮无新增片段,判定已收敛",
                )
            )
            break

        if plan.route == "direct" and rounds == 1 and max_search_hits >= get_settings().top_k:
            # direct 路径首轮召回已打满 top_k:语义上"一次检索能覆盖"已经成立,
            # 不必再让模型决定要不要补查(实测它会出于保险再查一次,白花 1-2 秒)
            steps.append(
                AgentStep(
                    round=rounds,
                    action="converge",
                    hits=max_search_hits,
                    note=f"direct 首轮召回已打满 top_k={get_settings().top_k},跳过补充检索",
                )
            )
            break

    trace = AgentTrace(
        impl=IMPL,
        route=plan.route,
        plan_reason=plan.reason,
        sub_questions=plan.sub_questions,
        rounds=rounds,
        steps=steps,
        llm_calls=llm_calls,
        tool_calls=sum(1 for s in steps if s.action in {"tool_call", "presearch"}),
        total_ms=(time.perf_counter() - t0) * 1000,
        hit_cap=hit_cap,
    )
    return AgentOutcome(hits=merge_candidates(candidates), trace=trace)
