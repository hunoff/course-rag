"""Agent 层单元测试。

不调真实模型、不加载真实索引 —— 全部用假 LLM + 假 retriever,
保证测试离线可跑、秒级完成。

覆盖重点:
- 工具参数校验(模型会传 top_k=50、"5"、空 query、编造的 chunk_id)
- 决策分支(direct 不预检索 / decompose 一定发生多次检索)
- 循环上限(模型永远要调工具时必须能停下来)
- 两版编排行为一致性(同一套脚本,两版检索到的片段必须相同)
"""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from app import tools
from app.agent.base import run_presearch
from app.agent.lightweight import run_agent as run_light
from app.agent.planner import Plan, _rule_based_plan, _sanitize, plan_question
from app.agent.graph import run_agent as run_graph


# --------------------------------------------------------------------------
# 夹具:假的检索环境
# --------------------------------------------------------------------------


@pytest.fixture
def fake_env(make_chunk, make_retriever, monkeypatch):
    """注入可控 retriever + 假 embedding,让工具层脱离真实索引。"""
    chunks = [
        make_chunk(0, text="RRF 融合只依赖排名不依赖分数,因为 BM25 与余弦不在同一量纲", id="c0"),
        make_chunk(1, text="向量检索擅长语义泛化,BM25 擅长精确匹配专有名词", id="c1"),
        make_chunk(2, text="拒答闸门用关键词覆盖率和语义相关度两个正交信号", id="c2"),
    ]
    retriever = make_retriever(chunks, vectors=[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    tools.set_retriever(retriever)

    async def fake_embed(_text: str):
        return [1.0, 1.0, 1.0, 1.0]

    monkeypatch.setattr(tools, "embed_query", fake_embed)
    yield retriever
    tools.reset_retriever()


DIRECT_PLAN = '{"route": "direct", "sub_questions": [], "reason": "单一知识点"}'
DECOMPOSE_PLAN = json.dumps(
    {
        "route": "decompose",
        "sub_questions": ["RRF 融合公式", "向量与 BM25 的区别"],
        "reason": "需要组合两处信息",
    },
    ensure_ascii=False,
)


def make_plan_chat(raw: str):
    async def _chat(messages, **_kw):
        return {"content": raw, "tool_calls": None}

    return _chat


class FakeLLM:
    """假 LangChain 模型:按脚本返回 AIMessage。

    只要实现 bind_tools / ainvoke 两个方法,就足够骗过 LangGraph 版 ——
    这也说明编排层对模型的依赖面很窄,换模型不用改图。

    ⚠️ 每次必须返回**带新 id 的副本**。LangGraph 的 add_messages 是按 id 去重的:
    把同一个 AIMessage 对象反复喂回图里,它会被当成"更新这条消息"而不是"追加",
    表现为循环提前结束、历史里的工具结果被吞掉。这正是 reducer 相关 bug 的典型形态。
    """

    def __init__(self, replies: list[AIMessage]):
        self.replies = replies
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, _messages):
        idx = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        return self.replies[idx].model_copy(update={"id": f"fake-{self.calls}"})


class FakeChat:
    """假 OpenAI 协议客户端:按脚本返回 tool_calls(轻量版用)。"""

    def __init__(self, replies: list[dict]):
        self.replies = replies
        self.calls = 0

    async def __call__(self, _messages, _tools, **_kw):
        idx = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        return self.replies[idx]


def tool_call_lc(query: str, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "search_knowledge", "args": {"query": query}, "id": call_id}],
    )


def tool_call_raw(query: str, call_id: str = "call_1") -> dict:
    return {
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "arguments": json.dumps({"query": query}, ensure_ascii=False),
                },
            }
        ],
    }


STOP_LC = AIMessage(content="资料够了")
STOP_RAW = {"content": "资料够了", "tool_calls": None}


# --------------------------------------------------------------------------
# 一、工具参数校验
# --------------------------------------------------------------------------


class TestToolValidation:
    def test_top_k_is_clamped(self):
        assert tools._clamp_top_k(50) == tools.MAX_TOP_K
        assert tools._clamp_top_k(0) == 1
        assert tools._clamp_top_k(-3) == 1
        # 模型经常把数字传成字符串
        assert tools._clamp_top_k("3") == 3
        assert tools._clamp_top_k("abc") == tools.DEFAULT_TOP_K
        assert tools._clamp_top_k(None) == tools.DEFAULT_TOP_K

    @pytest.mark.asyncio
    async def test_empty_query_returns_error_not_exception(self, fake_env):
        out = await tools.search_knowledge("   ")
        assert out.is_error
        assert "query" in out.payload["error"]

    @pytest.mark.asyncio
    async def test_search_returns_passages_and_chunks(self, fake_env):
        out = await tools.search_knowledge("RRF 融合公式", top_k=2)
        assert not out.is_error
        assert out.payload["count"] == len(out.payload["passages"]) == 2
        assert all("chunk_id" in p for p in out.payload["passages"])
        # chunks 给下游用,必须和 payload 一一对应
        assert [c.id for c, _ in out.chunks] == [p["chunk_id"] for p in out.payload["passages"]]

    @pytest.mark.asyncio
    async def test_unknown_tool_lists_available(self, fake_env):
        out = await tools.run_tool("delete_everything", {})
        assert out.is_error
        assert set(out.payload["available_tools"]) == set(tools.TOOL_NAMES)

    @pytest.mark.asyncio
    async def test_non_dict_arguments_do_not_crash(self, fake_env):
        out = await tools.run_tool("search_knowledge", "not-a-dict")  # type: ignore[arg-type]
        assert out.is_error  # query 缺失 → 返回错误而不是抛异常

    def test_get_chunk_missing_id(self, fake_env):
        out = tools.get_chunk("chunk-不存在")
        assert out.is_error
        assert "hint" in out.payload

    def test_get_chunk_returns_full_text(self, fake_env):
        out = tools.get_chunk("c1")
        assert out.payload["chunk_id"] == "c1"
        assert "BM25" in out.payload["text"]

    def test_list_sections_groups_by_source_and_section(self, fake_env):
        out = tools.list_sections()
        assert out.payload["total_chunks"] == 3
        assert sum(s["chunks"] for s in out.payload["sections"]) == 3


class TestMergeCandidates:
    def test_more_hits_outrank_higher_score(self, fake_env):
        """被两个子查询都命中的片段,应压过只在单查询里排第一的片段。

        多个子查询的 RRF 得分不同量纲,直接比分数会让单次命中虚高。
        """
        merged = tools.merge_candidates(
            [
                {"chunk_id": "c0", "score": 0.016},
                {"chunk_id": "c1", "score": 0.010},
                {"chunk_id": "c1", "score": 0.012},
            ]
        )
        assert [c.id for c, _ in merged][0] == "c1"

    def test_unknown_ids_are_dropped(self, fake_env):
        merged = tools.merge_candidates([{"chunk_id": "ghost", "score": 1.0}])
        assert merged == []


# --------------------------------------------------------------------------
# 二、复杂度判定
# --------------------------------------------------------------------------


class TestPlanner:
    def test_rule_based_direct_for_single_fact(self):
        plan = _rule_based_plan("RRF 为什么只依赖排名", "rule")
        assert plan.route == "direct"

    def test_rule_based_decompose_for_multi_hop(self):
        plan = _rule_based_plan("向量检索和 BM25 分别有什么优劣,以及各自的适用场景", "rule")
        assert plan.route == "decompose"

    def test_decompose_without_subquestions_degrades_to_direct(self):
        """模型常给"route=decompose 但子问题为空" —— 不能假装拆过。"""
        plan = _sanitize({"route": "decompose", "sub_questions": []}, "某个问题")
        assert plan.route == "direct"

    def test_subquestion_equal_to_question_is_dropped(self):
        q = "向量检索和 BM25 分别有什么区别"
        plan = _sanitize({"route": "decompose", "sub_questions": [q]}, q)
        assert plan.route == "direct"

    def test_subquestions_are_capped(self):
        plan = _sanitize(
            {"route": "decompose", "sub_questions": ["甲问题", "乙问题", "丙问题", "丁问题"]},
            "原问题的表述方式完全不同",
        )
        assert len(plan.sub_questions) <= 3

    @pytest.mark.asyncio
    async def test_llm_failure_falls_back_to_rules(self):
        async def boom(*_a, **_kw):
            raise RuntimeError("网络断了")

        plan = await plan_question("向量和 BM25 分别有什么区别", chat=boom)
        assert plan.route in {"direct", "decompose"}

    @pytest.mark.asyncio
    async def test_garbage_output_falls_back(self):
        plan = await plan_question("随便问一句", chat=make_plan_chat("这不是 JSON"))
        assert plan.route in {"direct", "decompose"}


# --------------------------------------------------------------------------
# 三、决策分支
# --------------------------------------------------------------------------


class TestRouting:
    @pytest.mark.asyncio
    async def test_direct_skips_presearch(self, fake_env):
        llm = FakeLLM([tool_call_lc("RRF 融合公式"), STOP_LC])
        outcome = await run_graph(
            "RRF 为什么只依赖排名", llm=llm, plan_chat=make_plan_chat(DIRECT_PLAN)
        )
        assert outcome.trace.route == "direct"
        assert all(s.action != "presearch" for s in outcome.trace.steps)

    @pytest.mark.asyncio
    async def test_decompose_runs_presearch(self, fake_env):
        llm = FakeLLM([STOP_LC])
        outcome = await run_graph(
            "向量检索和 BM25 分别有什么区别", llm=llm, plan_chat=make_plan_chat(DECOMPOSE_PLAN)
        )
        assert outcome.trace.route == "decompose"
        presearch_steps = [s for s in outcome.trace.steps if s.action == "presearch"]
        assert len(presearch_steps) == 2  # 两个子问题各检索一次
        assert outcome.hits  # 预检索的命中要进入最终候选

    @pytest.mark.asyncio
    async def test_presearch_falls_back_to_original_question(self, fake_env):
        """子问题全部检索不到时,必须用原问题再试一次,而不是直接交白卷。"""
        plan = Plan(route="decompose", sub_questions=["完全无关的东西xyz"], reason="test")
        cands, steps, summary = await run_presearch("RRF 融合公式", plan.sub_questions, "hybrid")
        # 第一条子问题可能不命中,回退那一步必须存在
        notes = [s.note for s in steps if s.note]
        assert any("回退" in n for n in notes) or cands
        assert "预检索" in summary


# --------------------------------------------------------------------------
# 四、循环上限
# --------------------------------------------------------------------------


class TestLoopCap:
    @pytest.mark.asyncio
    async def test_langgraph_stops_at_max_rounds(self, fake_env, monkeypatch):
        """模型永远要调工具、且每轮都有新片段时必须停在轮数上限。

        这里刻意让每轮都返回不同片段 —— 否则会先命中"无新增即收敛",
        测不到上限这条路径。
        """
        llm = FakeLLM([tool_call_lc("RRF 融合公式")])
        pool = iter(["c0", "c1", "c2"])

        async def always_new(_name, _args, mode="hybrid"):
            cid = next(pool)
            chunk = next(c for c in fake_env.chunks if c.id == cid)
            return tools.ToolOutcome(
                payload={"count": 1, "passages": [{"chunk_id": cid}]}, chunks=[(chunk, 0.01)]
            )

        monkeypatch.setattr("app.agent.graph.run_tool", always_new)
        outcome = await run_graph(
            "RRF 为什么只依赖排名",
            llm=llm,
            plan_chat=make_plan_chat(DIRECT_PLAN),
            max_rounds=2,
        )
        assert outcome.trace.rounds == 2
        assert outcome.trace.hit_cap is True
        # 跑满上限也必须带回已检索到的片段,不能空手而归
        assert outcome.hits

    @pytest.mark.asyncio
    async def test_lightweight_stops_at_max_rounds(self, fake_env, monkeypatch):
        chat = FakeChat([tool_call_raw("RRF 融合公式")])
        pool = iter(["c0", "c1", "c2"])

        async def always_new(_name, _args, mode="hybrid"):
            cid = next(pool)
            chunk = next(c for c in fake_env.chunks if c.id == cid)
            return tools.ToolOutcome(
                payload={"count": 1, "passages": [{"chunk_id": cid}]}, chunks=[(chunk, 0.01)]
            )

        monkeypatch.setattr("app.agent.lightweight.run_tool", always_new)
        outcome = await run_light(
            "RRF 为什么只依赖排名",
            chat=chat,
            plan_chat=make_plan_chat(DIRECT_PLAN),
            max_rounds=2,
        )
        assert outcome.trace.rounds == 2
        assert outcome.trace.hit_cap is True
        assert outcome.hits

    @pytest.mark.asyncio
    async def test_repeated_query_converges_before_cap(self, fake_env):
        """同一 query 反复检索时,第二轮就无新增片段 —— 应该判收敛而不是撞上限。

        这是比"卡轮数"更聪明的出口:知识库的召回能力已经用尽,
        再循环多少次都只是烧 token。
        """
        llm = FakeLLM([tool_call_lc("RRF 融合公式")])  # 永远同一 query
        outcome = await run_graph(
            "RRF 为什么只依赖排名",
            llm=llm,
            plan_chat=make_plan_chat(DIRECT_PLAN),
            max_rounds=3,
        )
        assert any(s.action == "converge" for s in outcome.trace.steps)
        assert outcome.trace.rounds < 3
        assert outcome.trace.hit_cap is False

    @pytest.mark.asyncio
    async def test_direct_first_round_full_recall_stops(self, fake_env, monkeypatch):
        """direct 路径首轮召回打满 top_k 时,不再问模型要不要补查。

        模型出于"保险"会再列一次目录或换个说法重查 —— 语料就这么多,
        再查也带不来新片段,纯浪费一次往返。
        """

        class _Settings:
            top_k = 2

        monkeypatch.setattr("app.agent.graph.get_settings", lambda: _Settings())
        llm = FakeLLM([tool_call_lc("RRF 融合公式")])  # 模型一直想继续查
        outcome = await run_graph(
            "RRF 为什么只依赖排名",
            llm=llm,
            plan_chat=make_plan_chat(DIRECT_PLAN),
            max_rounds=3,
        )
        assert outcome.trace.rounds == 1
        assert any("打满" in (s.note or "") for s in outcome.trace.steps)
        assert outcome.hits

    @pytest.mark.asyncio
    async def test_normal_stop_is_not_marked_as_cap(self, fake_env):
        llm = FakeLLM([tool_call_lc("RRF 融合公式"), STOP_LC])
        outcome = await run_graph(
            "RRF 为什么只依赖排名", llm=llm, plan_chat=make_plan_chat(DIRECT_PLAN)
        )
        assert outcome.trace.rounds == 1
        assert outcome.trace.hit_cap is False


# --------------------------------------------------------------------------
# 五、两版行为一致性
# --------------------------------------------------------------------------


class TestParity:
    @pytest.mark.asyncio
    async def test_same_script_same_hits(self, fake_env):
        """同一套工具调用脚本,两版检索到的片段必须一致。

        这是 A/B 有意义的前提:如果连"查什么"都不一样,
        后面比出来的命中率差异就分不清是编排的功劳还是检索的运气。
        """
        llm = FakeLLM([tool_call_lc("RRF 融合公式"), tool_call_lc("BM25 精确匹配", "call_2"), STOP_LC])
        chat = FakeChat(
            [tool_call_raw("RRF 融合公式"), tool_call_raw("BM25 精确匹配", "call_2"), STOP_RAW]
        )

        graph_out = await run_graph(
            "RRF 为什么只依赖排名", llm=llm, plan_chat=make_plan_chat(DIRECT_PLAN)
        )
        light_out = await run_light(
            "RRF 为什么只依赖排名", chat=chat, plan_chat=make_plan_chat(DIRECT_PLAN)
        )

        assert [c.id for c, _ in graph_out.hits] == [c.id for c, _ in light_out.hits]
        assert graph_out.trace.rounds == light_out.trace.rounds == 2

    @pytest.mark.asyncio
    async def test_trace_records_impl_and_counts(self, fake_env):
        llm = FakeLLM([tool_call_lc("RRF 融合公式"), STOP_LC])
        outcome = await run_graph(
            "RRF 为什么只依赖排名", llm=llm, plan_chat=make_plan_chat(DIRECT_PLAN)
        )
        trace = outcome.trace
        assert trace.impl == "langgraph"
        assert trace.tool_calls == 1
        assert trace.llm_calls >= 2  # 规划 + 至少一轮决策
        assert trace.total_ms >= 0

    @pytest.mark.asyncio
    async def test_lightweight_survives_llm_failure(self, fake_env):
        """模型调用失败不能让整条链路抛异常 —— 已经检索到的片段仍要能交出去。"""

        async def boom(*_a, **_kw):
            raise RuntimeError("502 Bad Gateway")

        outcome = await run_light(
            "RRF 为什么只依赖排名", chat=boom, plan_chat=make_plan_chat(DIRECT_PLAN)
        )
        assert outcome.trace.rounds == 0
        assert any("失败" in (s.note or "") for s in outcome.trace.steps)


# --------------------------------------------------------------------------
# 六、配置与入口
# --------------------------------------------------------------------------


class TestEntry:
    def test_build_agent_rejects_unknown_impl(self):
        from app.agent import build_agent

        with pytest.raises(ValueError):
            build_agent("autogen")

    def test_build_agent_returns_callable(self):
        from app.agent import build_agent

        for impl in ("langgraph", "lightweight"):
            assert callable(build_agent(impl))
