"""CourseRAG 交互 Demo(Streamlit)。

启动:
    run.bat demo
    # 或
    streamlit run demo/streamlit_app.py

设计取舍:
1. **直接调 pipeline,不走 HTTP**。演示要展示的是闸门和 Agent 轨迹这些内部信号,
   走 /ask 会多一层序列化;而且 Demo 和 API 用的是同一个 answer_question,
   不存在"演示版逻辑"这种第二套实现。
2. **streamlit 是可选依赖**。它是 Demo 专用,不该拖累"装依赖 → 跑服务"的主路径,
   所以 requirements 里单独分组(和 sentence-transformers 一样)。
3. **每个交互一次 asyncio.run()**。Streamlit 的回调是同步的;pipeline 里所有
   httpx 客户端都是 `async with` 随用随建,没有跨事件循环的全局 client,
   所以反复 run 不会踩 "Event loop is closed"。
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

# Streamlit 会把脚本所在目录加进 sys.path,但项目的包根在上层
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.llm import usage_snapshot  # noqa: E402
from app.pipeline import answer_question, ensure_index_async, get_retriever  # noqa: E402
from app.schemas import AnswerResult  # noqa: E402
from demo.presenters import (  # noqa: E402
    citation_rows,
    classify_refusal,
    gate_margin_text,
    gate_rows,
    step_lines,
    trace_summary,
    usage_delta,
    verdict_text,
)

MODE_LABELS = {
    "hybrid": "hybrid · 混合检索(向量 + BM25,RRF 融合)",
    "vector": "vector · 纯向量检索",
    "bm25": "bm25 · 纯关键词检索",
    "agent": "agent · Agent 决策链路(先判复杂度,再决定查几次)",
}
MODE_HELP = {
    "hybrid": "两路召回按 RRF 融合。默认档,也是闸门阈值标定的基准。",
    "vector": "只看向量召回。语义泛化强,但专有名词/错误码容易漏。",
    "bm25": "只看词频与 IDF。精确词强,同义表达无能为力。",
    "agent": "多一次规划调用:判定是否需要拆子问题,再决定补充检索几轮。更准但更慢。",
}
AGENT_IMPLS = {
    "langgraph": "langgraph · LangGraph(主链路)",
    "lightweight": "lightweight · 自研轻量循环(对照版)",
}
# 示例问题都是从 eval/retrieval_dataset_v2.json 里挑出来并**实测过**的:
# 前三条走 hybrid 都能答(覆盖率 0.567~0.900),第四条是评测集里的库外题,
# 实测覆盖率 0.458 < 0.5 会被闸门拦下 —— 正好用来演示"拒答不是故障"。
EXAMPLES = [
    ("库内 · 单跳", "自回归生成时为什么要把 K、V 缓存起来?"),
    ("库内 · 精确词", "JSON Mode 和 JSON Schema 两种结构化输出方式有什么区别?"),
    ("库内 · 多跳", "幻觉产生的三个主要原因是什么,分别怎么缓解?"),
    ("库外 · 应当拒答", "什么是 Raft 共识算法?"),
]

st.set_page_config(page_title="CourseRAG · 知识库问答", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="正在加载索引(首次会加载 BGE-M3,约 10~30 秒)…")
def warm_up() -> bool:
    """索引只加载一次,后续交互复用。"""
    return asyncio.run(ensure_index_async())


def run_once(question: str, mode: str, agent_impl: str, top_k: int):
    """跑一次问答,顺带量耗时和 token 用量。"""
    before = usage_snapshot()
    t0 = time.perf_counter()
    result = asyncio.run(
        answer_question(question, mode=mode, top_k=top_k, agent_impl=agent_impl)
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    delta = usage_delta(before, usage_snapshot())
    return result, elapsed_ms, delta


# ---------------------------------------------------------------------------
# 侧边栏:系统状态 + 参数
# ---------------------------------------------------------------------------
settings = get_settings()
ready = warm_up()

with st.sidebar:
    st.title("🔎 CourseRAG")
    st.caption("混合检索 + 三道防幻觉闸门 + Agentic RAG")

    if not ready:
        st.error("索引为空:先在 `data/` 放文档,再跑 `run index`。")
        st.stop()

    retriever = get_retriever()
    st.metric("知识库片段", len(retriever.chunks))
    # 这里用 caption 而不是第二张 metric 卡:两列窄侧栏放不下 "local_st / BAAI/bge-m3",
    # 实测会被截成 "local…",关键信息反而丢了。
    st.caption(
        f"向量计算 **{retriever.vector_backend}** · embedding **{settings.embedding_backend}**"
    )

    with st.expander("系统配置", expanded=False):
        st.write(
            {
                "检索模型": settings.embedding_model,
                "生成模型": settings.llm_model,
                "思考模式": settings.llm_thinking,
                "chunk": f"{settings.chunk_size} / overlap {settings.chunk_overlap}",
                "top_k": settings.top_k,
                "fetch_k": settings.fetch_k,
            }
        )
        if not settings.has_real_llm:
            st.warning("未配置 LLM Key:生成会走降级模式,答案不是真实模型产出。")

    st.divider()
    mode = st.selectbox(
        "检索模式", list(MODE_LABELS), format_func=MODE_LABELS.get, index=0
    )
    st.caption(MODE_HELP[mode])

    agent_impl = "langgraph"
    if mode == "agent":
        agent_impl = st.selectbox(
            "Agent 编排实现", list(AGENT_IMPLS), format_func=AGENT_IMPLS.get, index=0
        )
        st.caption("两版跑同一套工具与闸门,只是循环写法不同,可直接对比轨迹。")

    top_k = st.slider("top_k(返回片段数)", 1, 10, settings.top_k)

    st.divider()
    gate_mode = "hybrid" if mode == "agent" else mode
    cov_t, rel_t = settings.thresholds_for(gate_mode)
    st.caption(
        f"当前闸门阈值({gate_mode}):覆盖率 ≥ **{cov_t:.2f}**、"
        f"相关度 ≥ **{rel_t:.2f}**,任一不满足即拒答。"
    )
    st.caption("阈值是按检索模式分别标定的 —— 不同策略的召回行为不同,用一套阈值会顾此失彼。")

# ---------------------------------------------------------------------------
# 主区
# ---------------------------------------------------------------------------
st.subheader("提问")
st.caption(
    "答案只依据知识库原文,每个结论带引用溯源;检索不到就明确拒答,而不是编一个。"
    "库外问题被拒答是**正确行为**。"
)

# 示例按钮在被点后写入 state 并 rerun,下一次运行开头再灌进输入框 ——
# 这样不会撞上"widget 已实例化后不能再改它的 state"。
pending = st.session_state.pop("_pending_example", None)
if pending:
    st.session_state["question_input"] = pending

with st.form("ask_form", clear_on_submit=False):
    question = st.text_input(
        "你的问题",
        key="question_input",
        placeholder="例如:自回归生成时为什么要把 K、V 缓存起来?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("提问", type="primary")

st.write("试试这些:")
cols = st.columns(len(EXAMPLES))
for col, (label, q) in zip(cols, EXAMPLES):
    if col.button(label, width="stretch", help=q):
        st.session_state["_pending_example"] = q
        st.rerun()

st.divider()


def render_result(result: AnswerResult, elapsed_ms: float, delta: dict) -> None:
    text, level = verdict_text(result)
    {"ok": st.success, "warn": st.warning, "error": st.error}[level](text)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("置信度", f"{result.confidence:.2f}")
    m2.metric("引用片段", len(result.citations))
    m3.metric("端到端耗时", f"{elapsed_ms / 1000:.2f} s")
    m4.metric("本轮 LLM 调用", delta.get("calls", 0))

    tab_names = ["答案", "闸门信号", "引用溯源"]
    if result.agent_trace is not None:
        tab_names.append("决策轨迹")
    tab_names.append("原始 JSON")
    tabs = st.tabs(tab_names)
    idx = 0

    with tabs[idx]:
        idx += 1
        if result.refused:
            key, title, detail = classify_refusal(result.refuse_reason)
            st.markdown(f"**{title}**")
            st.write(detail)
            st.code(result.refuse_reason or "(无 reason)", language="text")
            st.caption(
                "注意:`refused=True` 不等于出错。库外问题被拦下正是闸门在工作;"
                "真正要盯的是**库内问题被误拒**。"
            )
        st.markdown(result.answer or "_(模型没有返回内容)_")
        st.caption(
            f"used_context = {result.used_context}　|　"
            f"token:prompt {delta.get('prompt_tokens', 0)} / "
            f"completion {delta.get('completion_tokens', 0)} / "
            f"推理 {delta.get('reasoning_tokens', 0)}"
        )

    with tabs[idx]:
        idx += 1
        rows = gate_rows(result.gate)
        if rows:
            st.table(rows)
            st.caption(gate_margin_text(result.gate))
        else:
            st.info("没有闸门信号 —— 检索阶段就没有候选片段,双信号无从计算。")
        st.caption(
            "两个信号是正交的:覆盖率看「问的词在不在片段里」,相关度看「说的主题是不是一回事」。"
            "只用一个都不够 —— 库外问题可能共享关键词,纯错误码查询又可能语义相似度不高。"
        )

    with tabs[idx]:
        idx += 1
        rows = citation_rows(result)
        if not rows:
            st.info("本次没有有效引用。")
        for i, row in enumerate(rows, start=1):
            with st.expander(f"[{i}] {row['chunk_id']} · {row['来源']} · p.{row['页码']}"):
                st.write(row["片段"])
        if rows:
            st.caption(
                "引用是**校验过**的:模型给的 chunk_id 必须真实存在于本次检索结果里,"
                "编造的会被直接过滤掉,过滤后没有引用的答案会降级为拒答。"
            )

    if result.agent_trace is not None:
        with tabs[idx]:
            idx += 1
            trace = result.agent_trace
            summary = trace_summary(trace)
            # 只把"短数值"做成指标卡。实现名和路由名是长字符串,
            # 塞进 7 张窄卡里会被截成 "langgr…" / "拆解…"(实测),
            # 信息反而丢了 —— 它们改成一行文字,数值留给卡片。
            st.caption(
                f"实现 **{summary['实现']}** · 路由 **{summary['路由']}** · "
                f"打满上限 **{summary['打满上限']}**"
            )
            c = st.columns(4)
            c[0].metric("工具轮数", summary["工具轮数"])
            c[1].metric("LLM 调用", summary["LLM 调用"])
            c[2].metric("工具调用", summary["工具调用"])
            c[3].metric("轨迹耗时", f"{summary['耗时(ms)'] / 1000:.2f} s")
            if trace.hit_cap:
                st.warning("本轮打满了循环上限还在要工具 —— 说明问题没被收敛,答案可能不完整。")
            if trace.sub_questions:
                st.markdown("**子问题拆解**")
                for i, q in enumerate(trace.sub_questions, start=1):
                    st.markdown(f"{i}. {q}")
            else:
                st.caption(f"未拆解:{trace.plan_reason or '判定为单跳问题'}")
            st.markdown("**逐步轨迹**")
            lines = step_lines(trace)
            if lines:
                # markdown 里两个空格 + 换行 = 硬换行,一步一行
                st.markdown("  \n".join(lines))
            st.caption(
                "轨迹是这个项目里最有信息量的部分:同一个问题,这次可能一轮收敛,"
                "下次可能拆三轮。没有轨迹就没法解释「为什么答错」。"
            )

    with tabs[idx]:
        st.json(result.model_dump(), expanded=False)


if submitted or pending:
    if not question.strip():
        st.warning("先输入一个问题。")
    else:
        with st.spinner(f"检索中…(mode = {mode})"):
            try:
                result, elapsed_ms, delta = run_once(question, mode, agent_impl, top_k)
            except Exception as exc:  # 演示环境里把异常显示出来,别白屏
                st.error(f"调用失败:{type(exc).__name__}: {exc}")
                st.stop()
        st.caption(
            f"mode = **{mode}**"
            + (f" · impl = **{agent_impl}**" if mode == "agent" else "")
            + f" · top_k = **{top_k}**"
        )
        render_result(result, elapsed_ms, delta)
else:
    st.info("输入问题后点「提问」,或直接点上面的示例。")
