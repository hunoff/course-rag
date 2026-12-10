"""Demo 的展示层纯函数 —— 不 import streamlit。

为什么单独拆一个文件?
Streamlit 的代码很难做单元测试(它要跑在 runtime 里才有 st.* 的上下文),
但只要把"把结果翻译成人话"这部分抽成纯函数,就能用普通 pytest 覆盖。
这里放的都是「给定 AnswerResult,该显示什么文案」的判断,没有副作用。
"""
from __future__ import annotations

import json
from typing import Any

from app.schemas import AgentTrace, AnswerResult, GateInfo

# ---------------------------------------------------------------------------
# 拒答归因:拒答是个结果,"被哪道闸门拦的"才是解释
# ---------------------------------------------------------------------------
# reason 是字符串而不是枚举,因为 pipeline 里已经有历史格式(low_relevance(覆盖率...));
# 这里按前缀匹配,不要求精确相等。
_REFUSAL_STAGES: list[tuple[str, str, str]] = [
    (
        "empty_index",
        "知识库为空",
        "data/ 目录里还没有文档,或索引没建起来。先跑 run index。",
    ),
    (
        "no_retrieval",
        "闸门一 · 检索为空",
        "检索器一个片段都没返回。通常是问题与文档完全无关,或索引与查询向量对不上(例如换了 embedding 后端却没重建索引)。",
    ),
    (
        "low_relevance",
        "闸门一 · 双信号判定未通过",
        "关键词覆盖率和语义相关度是「任一过弱即拒」。被拦说明模型没拿到资料 —— "
        "所以它不会编,这是设计意图,不是故障。",
    ),
    (
        "low_model_confidence",
        "闸门二 · 模型自评置信度低",
        "检索过了,但模型读完资料后给的 confidence 低于 0.25。常见于资料只沾边、不足以回答。",
    ),
    (
        "no_valid_citation",
        "闸门三 · 引用校验失败",
        "模型给了答案却没给出任何真实存在的 chunk_id —— 典型的幻觉形态,已被拦下。",
    ),
    (
        "agent_fallback",
        "Agent 链路异常,已降级为单轮混合检索",
        "决策层抛异常时不会让整个问答崩,而是退回单轮检索。reason 里的异常类型就是崩的原因。",
    ),
]

UNKNOWN_REFUSAL = (
    "unknown",
    "其他原因",
    "reason 没有匹配到已知闸门,请看原始 reason 字段。",
)


def classify_refusal(reason: str | None) -> tuple[str, str, str]:
    """把 refuse_reason 映射成 (阶段 key, 标题, 解释)。

    匹配规则:取 reason 在 ':' 或 '(' 之前的部分做精确匹配,
    匹配不上再退化成前缀匹配 —— 这样 `agent_fallback:TypeError` 和
    `low_relevance(...)` 两种格式都能认。
    """
    if not reason:
        return UNKNOWN_REFUSAL
    head = reason.split(":")[0].split("(")[0].strip()
    for key, title, detail in _REFUSAL_STAGES:
        if head == key:
            return key, title, detail
    for key, title, detail in _REFUSAL_STAGES:
        if reason.startswith(key):
            return key, title, detail
    return UNKNOWN_REFUSAL


# ---------------------------------------------------------------------------
# 闸门信号
# ---------------------------------------------------------------------------

def gate_rows(gate: GateInfo | None) -> list[dict[str, Any]]:
    """把闸门信号整理成"信号 / 实测 / 阈值 / 判定"四列,给表格用。

    阈值单独成列,是为了让人一眼看出差多少 —— 只给一个 0.489 是没法判断的。
    """
    if gate is None:
        return []
    return [
        {
            "信号": "关键词覆盖率",
            "实测": round(gate.coverage, 3),
            "阈值": round(gate.coverage_threshold, 3),
            "判定": "通过" if gate.coverage >= gate.coverage_threshold else "拦住",
        },
        {
            "信号": "语义相关度",
            "实测": round(gate.relevance, 3),
            "阈值": round(gate.relevance_threshold, 3),
            "判定": "通过" if gate.relevance >= gate.relevance_threshold else "拦住",
        },
    ]


def gate_margin_text(gate: GateInfo | None) -> str:
    """一句话说清"差多少"。"""
    if gate is None:
        return "没有闸门信号(检索为空时不做信号计算)"
    gaps = []
    d_cov = gate.coverage - gate.coverage_threshold
    d_rel = gate.relevance - gate.relevance_threshold
    gaps.append(f"覆盖率 {d_cov:+.3f}")
    gaps.append(f"相关度 {d_rel:+.3f}")
    verdict = "两道都过" if gate.passed else "至少一道没过"
    return f"{verdict}(相对阈值:{' / '.join(gaps)})"


# ---------------------------------------------------------------------------
# Agent 轨迹
# ---------------------------------------------------------------------------

def trace_summary(trace: AgentTrace) -> dict[str, Any]:
    """轨迹的概要信息,给指标卡用。"""
    route_label = {
        "direct": "直接检索(未拆解)",
        "decompose": "拆解为子问题",
    }.get(trace.route, trace.route)
    return {
        "实现": trace.impl,
        "路由": route_label,
        "工具轮数": trace.rounds,
        "LLM 调用": trace.llm_calls,
        "工具调用": trace.tool_calls,
        "耗时(ms)": round(trace.total_ms, 1),
        "打满上限": "是" if trace.hit_cap else "否",
    }


def step_lines(trace: AgentTrace | None, arg_limit: int = 72) -> list[str]:
    """把每一步压成一行文本。

    为什么不用表格?实测 st.dataframe 是 canvas 渲染的,列一多就横向溢出、
    右侧被裁,而且文字不可选中、不进无障碍树;st.table 又会被参数列撑爆。
    轨迹恰恰是 Demo 最该看清的东西,所以改成一行一步的文本:
    自动换行、可复制、窄屏也不会丢内容。
    """
    if trace is None:
        return []
    lines = []
    for i, s in enumerate(trace.steps, start=1):
        seg = [f"`{i:02d}`", f"**{s.action}**"]
        if s.tool:
            seg.append(f"`{s.tool}`")
        if s.arguments:
            seg.append(f"`{_compact(s.arguments, arg_limit)}`")
        seg.append(f"{s.hits} 命中")
        seg.append(f"{s.elapsed_ms:.0f} ms")
        if s.note:
            seg.append(f"— {s.note}")
        lines.append("　".join(seg))
    return lines


def _compact(obj: Any, limit: int = 60) -> str:
    """"{a: 1}" 这种单行形式,超长截断。"""
    if not obj:
        return "—"
    try:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        text = str(obj)
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# 用量与结论
# ---------------------------------------------------------------------------

def usage_delta(before: dict, after: dict) -> dict[str, int]:
    """两次快照相减,得到"这次提问花了多少"。"""
    return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in after}


def verdict_text(result: AnswerResult) -> tuple[str, str]:
    """给一句总判定 + 严重级别(ok / warn / error),供 st.success/warning/error 选择。

    注意 refused 不等于失败:库外问题被拒答是**正确行为**。
    所以这里不按 refused 直接判 error,而是看它有没有基于资料作答。
    """
    if not result.refused:
        if result.citations:
            return f"已基于 {len(result.citations)} 个片段作答", "ok"
        return "已作答,但没有可溯源的引用", "warn"
    key, title, _ = classify_refusal(result.refuse_reason)
    if key in ("low_relevance", "no_retrieval", "empty_index"):
        # 检索层拦下的:对库外问题是正确行为,对库内问题才是误拒
        return f"已拒答 —— {title}", "warn"
    return f"已拒答 —— {title}", "error"


def citation_rows(result: AnswerResult) -> list[dict[str, Any]]:
    """引用溯源表。page 为 None 时显示 —,不要留空字符串。"""
    return [
        {
            "chunk_id": c.chunk_id,
            "来源": c.source,
            "页码": c.page if c.page is not None else "—",
            "片段": c.snippet,
        }
        for c in result.citations
    ]
