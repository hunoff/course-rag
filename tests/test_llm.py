"""LLM 层单元测试。

覆盖重点:
- JSON 解析容错(模型偶尔会包 markdown 代码块、加前后废话)
- 引用校验(幻觉引用必须被过滤)
- 降级模式(没配 Key 时不能装作答了)
- 上下文拼接格式
"""
from __future__ import annotations

import pytest

from app.llm import (
    ANSWER_SCHEMA,
    _fallback_answer,
    _parse_json,
    _to_result,
    build_context,
)


class TestParseJson:
    def test_plain_json(self):
        assert _parse_json('{"answer": "x"}') == {"answer": "x"}

    def test_markdown_fenced_json(self):
        """模型经常把 JSON 包在 ```json 里。"""
        content = '```json\n{"answer": "缓存穿透"}\n```'
        assert _parse_json(content) == {"answer": "缓存穿透"}

    def test_bare_fence_without_language(self):
        assert _parse_json('```\n{"a": 1}\n```') == {"a": 1}

    def test_json_with_surrounding_prose(self):
        """模型爱说"好的,以下是 JSON:"。"""
        content = '好的,以下是结果:\n{"answer": "x"}\n希望有帮助!'
        assert _parse_json(content) == {"answer": "x"}

    def test_invalid_json_returns_none(self):
        assert _parse_json("完全不是 JSON") is None

    def test_empty_content_returns_none(self):
        assert _parse_json("") is None


class TestCitationValidation:
    def test_hallucinated_chunk_id_filtered(self, make_chunk):
        """模型引用不存在的 chunk_id → 必须被过滤掉。

        这是第二道防幻觉闸门的核心:模型可能编造 chunk 引用。
        """
        chunks = [make_chunk(0, id="real")]
        data = {
            "answer": "答案",
            "confidence": 0.9,
            "refused": False,
            "citations": [
                {"chunk_id": "fake", "source": "x.md"},
                {"chunk_id": "real", "source": "test.md"},
            ],
        }
        result = _to_result(data, [(chunks[0], 1.0)])
        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "real"

    def test_all_fake_citations_yields_empty(self, make_chunk):
        chunks = [make_chunk(0, id="real")]
        data = {
            "answer": "答案",
            "confidence": 0.9,
            "refused": False,
            "citations": [{"chunk_id": "fake", "source": "x.md"}],
        }
        result = _to_result(data, [(chunks[0], 1.0)])
        assert result.citations == []

    def test_citation_fills_missing_fields_from_chunk(self, make_chunk):
        """模型只给 chunk_id 时,来源信息应从真实片段补全。"""
        chunks = [make_chunk(0, id="real", source="手册.md", page=7)]
        data = {
            "answer": "答案",
            "confidence": 0.9,
            "refused": False,
            "citations": [{"chunk_id": "real"}],
        }
        result = _to_result(data, [(chunks[0], 1.0)])
        assert result.citations[0].source == "手册.md"
        assert result.citations[0].page == 7

    def test_snippet_truncated_to_300_chars(self, make_chunk):
        chunks = [make_chunk(0, id="real", text="x" * 1000)]
        data = {
            "answer": "答案",
            "confidence": 0.9,
            "refused": False,
            "citations": [{"chunk_id": "real", "snippet": "y" * 1000}],
        }
        result = _to_result(data, [(chunks[0], 1.0)])
        assert len(result.citations[0].snippet) == 300


class TestFallback:
    def test_fallback_without_chunks_is_refusal(self):
        """降级模式且没检索到内容 → 必须拒答。"""
        result = _fallback_answer("问题", [], "没配 Key")
        assert result.refused is True
        assert result.confidence == 0.0

    def test_fallback_does_not_claim_to_answer(self, make_chunk):
        """降级模式不能把检索片段伪装成答案。

        关键设计:必须明确标注"非生成式答案",否则评测会虚高。
        """
        chunks = [make_chunk(0, text="这是检索到的原文片段")]
        result = _fallback_answer("问题", [(chunks[0], 1.0)], "没配 Key")
        assert result.refused is True
        assert "未启用 LLM" in result.answer
        assert "非生成式答案" in result.answer

    def test_fallback_still_provides_citation(self, make_chunk):
        """降级时仍要给出引用,方便人工核对。"""
        chunks = [make_chunk(0, id="c1")]
        result = _fallback_answer("问题", [(chunks[0], 1.0)], "没配 Key")
        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "c1"


class TestBuildContext:
    def test_context_contains_chunk_ids_and_numbering(self, make_chunk):
        chunks = [make_chunk(0, id="abc", text="内容一"), make_chunk(1, id="def", text="内容二")]
        ctx = build_context([(chunks[0], 1.0), (chunks[1], 0.5)])
        assert "[1] chunk_id=abc" in ctx
        assert "[2] chunk_id=def" in ctx
        assert "内容一" in ctx and "内容二" in ctx

    def test_context_includes_source_and_section(self, make_chunk):
        chunks = [make_chunk(0, id="abc", source="手册.md", section="第一章", page=3)]
        ctx = build_context([(chunks[0], 1.0)])
        assert "手册.md" in ctx
        assert "第一章" in ctx
        assert "第3页" in ctx

    def test_empty_chunks_gives_empty_context(self):
        assert build_context([]) == ""


class TestSchema:
    def test_schema_requires_core_fields(self):
        """结构化输出的 schema 必须强制要求关键字段。"""
        assert set(ANSWER_SCHEMA["required"]) >= {"answer", "confidence", "refused", "citations"}

    def test_confidence_bounded(self):
        conf = ANSWER_SCHEMA["properties"]["confidence"]
        assert conf["minimum"] == 0 and conf["maximum"] == 1


class TestThinkingMode:
    """思考模式开关。

    为什么单独测?这个参数传错**不会报错**,只会让成本悄悄翻倍或效果悄悄下降 ——
    实测 enable_thinking=false 是无效的(推理 token 仍然产生),
    只有 thinking={"type":"disabled"} 才真的关掉。
    """

    def test_disabled_maps_to_thinking_param(self):
        from app.llm import _thinking_param

        class S:
            llm_thinking = "disabled"

        assert _thinking_param(S()) == {"thinking": {"type": "disabled"}}

    def test_auto_sends_no_extra_param(self):
        """auto 时不要塞任何参数,交给服务端默认。"""
        from app.llm import _thinking_param

        class S:
            llm_thinking = "auto"

        assert _thinking_param(S()) == {}

    def test_various_off_spellings(self):
        from app.llm import _thinking_param

        for val in ("off", "none", "false", "disabled"):
            class S:
                llm_thinking = val

            assert _thinking_param(S()) == {"thinking": {"type": "disabled"}}


class TestUsageAccounting:
    """token 记账 —— 评测脚本的成本列靠它,算错不会报错,只会让表里的数字是假的。"""

    def test_accumulates_across_calls(self):
        from app import llm

        llm.reset_usage()
        llm._record_usage(
            {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 30},
            }
        )
        llm._record_usage({"prompt_tokens": 20, "completion_tokens": 10})
        snap = llm.usage_snapshot()
        assert snap["calls"] == 2
        assert snap["prompt_tokens"] == 120
        assert snap["completion_tokens"] == 60
        # 第二次没有 reasoning_tokens 字段,不能抛异常、不能算错
        assert snap["reasoning_tokens"] == 30

    def test_missing_usage_is_ignored(self):
        from app import llm

        llm.reset_usage()
        llm._record_usage(None)
        assert llm.usage_snapshot()["calls"] == 0
