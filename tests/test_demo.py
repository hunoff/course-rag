"""Demo 展示层测试。

只测 `demo/presenters.py` —— 那是纯函数,不依赖 streamlit runtime。
streamlit 的渲染正确性靠启动后截图肉眼验,不写进单测:
给 UI 写断言的成本远高于收益,而且 UI 一改测试就红,维护不住。
"""
from __future__ import annotations

from app.schemas import AgentStep, AgentTrace, AnswerResult, Citation, GateInfo
from demo.presenters import (
    UNKNOWN_REFUSAL,
    citation_rows,
    classify_refusal,
    gate_margin_text,
    gate_rows,
    step_lines,
    trace_summary,
    usage_delta,
    verdict_text,
)


# ---------- 拒答归因 ----------

class TestClassifyRefusal:
    def test_low_relevance_with_parenthesis(self):
        """真实格式是 `low_relevance(关键词覆盖率过低(0.346 < 0.5))` —— 带括号还嵌套括号。"""
        key, title, detail = classify_refusal(
            "low_relevance(关键词覆盖率过低(0.346 < 0.5))"
        )
        assert key == "low_relevance"
        assert "闸门一" in title
        assert detail  # 有解释,不是空串

    def test_agent_fallback_with_exception_type(self):
        """`agent_fallback:TypeError` —— 冒号后的异常类型不能影响归因。"""
        key, title, _ = classify_refusal("agent_fallback:TypeError")
        assert key == "agent_fallback"
        assert "降级" in title

    def test_none_returns_unknown(self):
        assert classify_refusal(None) == UNKNOWN_REFUSAL

    def test_unrecognized_reason_falls_back(self):
        key, _, _ = classify_refusal("something_new_we_didnt_teach")
        assert key == "unknown"

    def test_each_documented_stage_is_reachable(self):
        """文档里写的每个阶段都必须能被认出来 —— 防止改名后 Demo 悄悄显示"其他原因"。"""
        for reason in [
            "empty_index",
            "no_retrieval(agent)",
            "low_relevance(x)",
            "low_model_confidence",
            "no_valid_citation",
            "agent_fallback:ValueError",
        ]:
            key, _, _ = classify_refusal(reason)
            assert key != "unknown", f"{reason} 没能归因"


# ---------- 闸门信号 ----------

class TestGateRows:
    def test_two_signals_with_verdict(self):
        gate = GateInfo(
            mode="hybrid",
            coverage=0.62,
            coverage_threshold=0.5,
            relevance=0.41,
            relevance_threshold=0.55,
        )
        rows = gate_rows(gate)
        assert len(rows) == 2
        assert rows[0]["判定"] == "通过"
        assert rows[1]["判定"] == "拦住"

    def test_none_gate_yields_empty(self):
        assert gate_rows(None) == []

    def test_margin_text_reports_both_deltas(self):
        gate = GateInfo(
            mode="hybrid",
            coverage=0.60,
            coverage_threshold=0.50,
            relevance=0.45,
            relevance_threshold=0.55,
        )
        text = gate_margin_text(gate)
        assert "+0.100" in text
        assert "-0.100" in text
        assert "没过" in text

    def test_margin_text_handles_none(self):
        assert "没有闸门信号" in gate_margin_text(None)


# ---------- Agent 轨迹 ----------

class TestTrace:
    def test_summary_labels_route(self):
        summary = trace_summary(
            AgentTrace(impl="langgraph", route="decompose", rounds=2, total_ms=1234.56)
        )
        assert summary["路由"] == "拆解为子问题"
        assert summary["耗时(ms)"] == 1234.6
        assert summary["打满上限"] == "否"

    def test_hit_cap_shown_as_yes(self):
        summary = trace_summary(AgentTrace(impl="lightweight", hit_cap=True))
        assert summary["打满上限"] == "是"

    def test_step_lines_one_line_per_step(self):
        """一步一行:参数压成单行 JSON,不换行、不丢字段。"""
        trace = AgentTrace(
            impl="langgraph",
            steps=[
                AgentStep(
                    round=1,
                    action="tool_call",
                    tool="search_knowledge",
                    arguments={"query": "混合检索为什么更稳", "top_k": 5},
                    hits=3,
                    elapsed_ms=12.34,
                ),
                AgentStep(round=1, action="converge", note="本轮无新增片段"),
            ],
        )
        lines = step_lines(trace)
        assert len(lines) == 2, "一步必须严格对应一行"
        assert "search_knowledge" in lines[0]
        assert '{"query":"混合检索为什么更稳","top_k":5}' in lines[0]
        assert "3 命中" in lines[0]
        assert "12 ms" in lines[0]
        # 没有工具的那一步不应出现反引号包裹的空工具名
        assert "converge" in lines[1]
        assert "本轮无新增片段" in lines[1]

    def test_step_lines_truncates_long_arguments(self):
        """长参数要截断,否则一行会横穿整个页面。"""
        trace = AgentTrace(
            impl="langgraph",
            steps=[
                AgentStep(
                    round=1,
                    action="tool_call",
                    tool="search_knowledge",
                    arguments={"q": "长" * 200},
                )
            ],
        )
        line = step_lines(trace, arg_limit=40)[0]
        assert "…" in line
        assert len(line) < 200

    def test_none_trace_yields_empty(self):
        assert step_lines(None) == []


# ---------- 用量 ----------

class TestUsage:
    def test_delta_subtracts(self):
        before = {"calls": 3, "prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 0}
        after = {"calls": 5, "prompt_tokens": 160, "completion_tokens": 80, "reasoning_tokens": 12}
        d = usage_delta(before, after)
        assert d == {"calls": 2, "prompt_tokens": 60, "completion_tokens": 30, "reasoning_tokens": 12}

    def test_delta_with_no_change_is_all_zero(self):
        """降级模式不调模型,deltas 应全 0 —— Demo 会显示"本轮 0 次调用"。"""
        snap = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        assert set(usage_delta(snap, snap).values()) == {0}


# ---------- 总判定 ----------

class TestVerdict:
    def _result(self, **kw) -> AnswerResult:
        base = dict(answer="a", confidence=0.8, used_context=True)
        base.update(kw)
        return AnswerResult(**base)

    def test_answered_with_citations_is_ok(self):
        r = self._result(citations=[Citation(chunk_id="c1", source="a.md", snippet="s")])
        text, level = verdict_text(r)
        assert level == "ok"
        assert "1 个片段" in text

    def test_answered_without_citations_warns(self):
        _, level = verdict_text(self._result(citations=[]))
        assert level == "warn"

    def test_gate_refusal_is_warn_not_error(self):
        """库外问题被闸门拦下是正确行为,不该标成红色 error 吓用户。"""
        r = self._result(
            refused=True, refuse_reason="low_relevance(覆盖率过低)", confidence=0.0
        )
        _, level = verdict_text(r)
        assert level == "warn"

    def test_citation_gate_refusal_is_error(self):
        """引用校验失败 = 模型真的想编,这才是 error 级别。"""
        r = self._result(
            refused=True, refuse_reason="no_valid_citation", confidence=0.0
        )
        _, level = verdict_text(r)
        assert level == "error"


# ---------- 引用表 ----------

class TestCitations:
    def test_page_none_becomes_dash(self):
        r = AnswerResult(
            answer="a",
            confidence=0.9,
            citations=[
                Citation(chunk_id="c1", source="a.md", page=None, snippet="片段一"),
                Citation(chunk_id="c2", source="b.md", page=7, snippet="片段二"),
            ],
        )
        rows = citation_rows(r)
        assert rows[0]["页码"] == "—"
        assert rows[1]["页码"] == 7

    def test_empty_citations(self):
        assert citation_rows(AnswerResult(answer="a", confidence=0.9)) == []
