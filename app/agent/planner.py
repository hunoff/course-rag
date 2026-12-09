"""问题复杂度判定 —— Agent 的决策入口。

这一层要回答一个问题:**这道题值不值得走多步?**

为什么不能省掉它、让模型自己决定要不要拆?
因为"要不要拆"是**元决策**,让模型在检索之前就判断,比让它在检索
失败之后再补救更省轮次;而且判定结果决定了后面走哪条边,
这是 LangGraph 条件边的输入,不是可有可无的提示词。

为什么用 LLM 判定、又保留规则兜底?
纯规则判不准("为什么 X 会同时导致 A 和 B"看着像多跳,其实一段话能答完);
纯 LLM 又可能超时或吐不出合法 JSON。所以 LLM 优先,失败退回规则。
规则刻意**偏保守**:只有命中明确的多跳标记才判 decompose ——
误判成多跳会多花一次 LLM 调用和一次检索,误判成单跳只是少拆一次,
检索本身仍可能命中。代价不对称,所以保守。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..llm import _parse_json, chat_completion
from .base import MAX_SUB_QUESTIONS

PLAN_SYSTEM_PROMPT = """你是一个问题复杂度判别器。判断用户的问题应该怎么检索。

判断标准:
- direct:问题指向单一知识点,一次检索能覆盖。例如"RRF 为什么只依赖排名"
- decompose:问题需要组合两处以上不同位置的信息才能回答。典型特征:
  同时问两个概念的对比、问"先做什么再做什么"的多步流程、一句话里包含两个独立子问题

只输出 JSON,不要输出其他内容。格式:
{"route": "direct" 或 "decompose", "sub_questions": ["子问题1", "子问题2"], "reason": "一句话理由"}

route 为 direct 时 sub_questions 必须是空数组。
route 为 decompose 时,拆出 2 到 3 个**能独立检索**的子问题 ——
每个子问题都要能直接拿去搜知识库,不要把原问题换个说法重复一遍。"""

# 多跳的显式信号。宁可漏判也不误判,所以每一条都是"几乎只能靠拆解回答"的说法
_MULTI_HOP_MARKERS = (
    "分别",
    "各自",
    "对比",
    "有什么区别",
    "有什么不同",
    "和.*相比",
    "以及",
    "同时",
    "并且",
    "还有",
    "先.*再",
)


@dataclass
class Plan:
    """判定结果。"""

    route: str = "direct"
    sub_questions: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def need_decompose(self) -> bool:
        return self.route == "decompose" and bool(self.sub_questions)


def _rule_based_plan(question: str, reason: str) -> Plan:
    """没有模型时的兜底判定。"""
    q = question.strip()
    hits = [m for m in _MULTI_HOP_MARKERS if re.search(m, q)]
    q_marks = q.count("?") + q.count("？")
    if len(hits) >= 2 or q_marks >= 2:
        # 规则拆不出高质量子问题,只标 route,子问题交给 Agent 自己按提示拆
        return Plan(route="decompose", sub_questions=[], reason=f"{reason};命中多跳信号 {hits}")
    return Plan(route="direct", sub_questions=[], reason=reason)


def _sanitize(raw: dict, question: str) -> Plan:
    """校验模型输出的判定结果。

    模型经常给出"route=decompose 但 sub_questions 为空",或者拆出
    "原问题的复述"。这两种都退化成 direct —— 拆解没落地就不要假装拆了。
    """
    route = str(raw.get("route", "")).strip().lower()
    if route not in {"direct", "decompose"}:
        return _rule_based_plan(question, "模型输出 route 非法")

    subs = [
        str(s).strip()
        for s in (raw.get("sub_questions") or [])
        if isinstance(s, (str, int, float)) and str(s).strip()
    ]
    # 丢掉和原问题几乎一样的"子问题"(字符集重合度过高)
    q_set = set(question)
    subs = [s for s in subs if s != question and len(set(s) & q_set) / max(len(set(s)), 1) < 0.9]
    subs = subs[:MAX_SUB_QUESTIONS]

    if route == "decompose" and not subs:
        return Plan(route="direct", reason="模型判为多跳但没给出有效子问题,退化单跳")
    if route == "direct":
        subs = []

    return Plan(route=route, sub_questions=subs, reason=str(raw.get("reason", ""))[:120])


async def plan_question(question: str, chat=None) -> Plan:
    """判定问题复杂度。

    Args:
        chat: 可注入的对话函数 ``async (messages, ...) -> dict``。
            测试时传入假实现,生产走默认的 httpx 直调。
    """
    chat = chat or chat_completion
    messages = [
        {"role": "system", "content": PLAN_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        msg = await chat(messages, response_format={"type": "json_object"}, timeout=20.0)
        raw = _parse_json(msg.get("content") or "")
    except Exception:
        return _rule_based_plan(question, "判定调用失败,走规则兜底")

    if not isinstance(raw, dict):
        # 有些服务不支持 json_object,退一步从纯文本里抠 JSON
        raw = _parse_json(str(raw)) if raw else None
    if not isinstance(raw, dict):
        return _rule_based_plan(question, "判定输出无法解析,走规则兜底")
    return _sanitize(raw, question)


def plan_to_json(plan: Plan) -> str:
    return json.dumps(
        {"route": plan.route, "sub_questions": plan.sub_questions, "reason": plan.reason},
        ensure_ascii=False,
    )
