"""Agent 编排层的公共定义。

两个实现(LangGraph / 自研轻量)共享这里的**提示词、结果结构、工具** ——
A/B 对照的前提是"只换编排层",所以能共享的一律共享。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..schemas import AgentStep, AgentTrace, Chunk

MAX_ROUNDS = 3
MAX_SUB_QUESTIONS = 3

AGENT_SYSTEM_PROMPT = """你是一个知识库检索 Agent。你的职责是**收集资料**,不是写最终答案 ——
系统会拿你检索到的片段去生成带引用的答案。

工作方式:
1. 需要事实依据就调用工具检索,不要凭自己的记忆作答
2. **检索到能覆盖问题的资料后立即停止调用工具**,直接回复"资料已足够"
3. 一次检索通常就够;只有明显缺信息时才做第二次,且换一种说法,不要重复相同 query
4. 多个子问题请分别调用 search_knowledge,不要塞进一个 query
5. 连续两轮检索到相同片段,说明已到知识库的召回上限,也应停止
6. 多次检索仍未找到相关内容,直接说明"知识库中没有相关内容",不要编造

判断标准:资料里没有的内容,一律不要补充。你的价值在于准确,不在于查得多。"""

# 拼在每条工具结果后面的提醒。
# 为什么需要它:模型看到片段后倾向于"再查一次更保险",实测简单题会白跑 2-3 轮,
# 甚至撞到轮数上限。这句话把"什么时候该停"从系统提示挪到了模型注意力最近的位置
TOOL_RESULT_HINT = "\n\n[系统提示] 若以上片段已能回答用户问题,请立即停止调用工具并回复「资料已足够」。"

# 传给模型的对话前缀。注意这里是"工具世界的对话",不是最终答案生成 ——
# 最终答案仍由 pipeline 的 generate_answer 产出,闸门与引用校验完全复用
PLAN_HINT = {
    "direct": "这是一个可以直接检索回答的问题。",
    "decompose": "这个问题包含多个子问题,需要分别检索后再综合。",
}


@dataclass
class AgentOutcome:
    """Agent 跑完一轮的产物。

    hits 直接喂给现有的三道闸门 + generate_answer,
    所以 Agent 层只负责"决定查什么",不碰"怎么生成、怎么校验"。
    这样新增 mode 就不可能改坏原有三档模式的指标。
    """

    hits: list[tuple[Chunk, float]] = field(default_factory=list)
    trace: AgentTrace = field(default_factory=lambda: AgentTrace(impl="unknown"))


def build_user_message(question: str, route: str, sub_questions: list[str]) -> str:
    """把判定结果拼进用户消息。

    为什么不塞进 system:system 里放动态内容会破坏前缀缓存
    (同一系统提示词可以被所有请求复用),而这里的判定结果每题都不同。
    """
    lines = [f"问题:{question}", "", PLAN_HINT.get(route, PLAN_HINT["direct"])]
    if sub_questions:
        lines.append("建议按以下子问题分别检索:")
        lines.extend(f"  {i}. {q}" for i, q in enumerate(sub_questions, start=1))
    return "\n".join(lines)


async def run_presearch(
    question: str,
    sub_questions: list[str],
    mode: str,
) -> tuple[list[dict], list[AgentStep], str]:
    """子问题预检索 —— 两版编排共用。

    为什么不让 agent 自己去搜这些子问题?
    因为"拆了却没搜"是模型最常见的偷懒:判定成多跳,它可能只搜第一条就下结论。
    把子问题的检索做成确定性步骤,保证多跳路径上**一定**发生了多次检索,
    同时 agent 后面仍可自主补充检索。

    子问题全部空手时的补救也在这里:退回原问题再搜一次,
    而不是把一堆空结果喂给模型让它硬答。

    Returns:
        (candidates, steps, 给模型看的摘要文本)
    """
    from ..tools import run_tool  # 延迟导入:tools 会反向依赖 pipeline

    steps: list[AgentStep] = []
    candidates: list[dict] = []
    lines = ["[自动预检索] 已按拆解出的子问题检索,结果如下:"]
    any_hit = False

    for q in sub_questions:
        t0 = time.perf_counter()
        outcome = await run_tool("search_knowledge", {"query": q}, mode=mode)
        elapsed = (time.perf_counter() - t0) * 1000
        n = len(outcome.chunks)
        any_hit = any_hit or n > 0
        candidates.extend({"chunk_id": c.id, "score": s, "query": q} for c, s in outcome.chunks)
        steps.append(
            AgentStep(
                round=0,
                action="presearch",
                tool="search_knowledge",
                arguments={"query": q},
                hits=n,
                elapsed_ms=elapsed,
            )
        )
        ids = ", ".join(c.id for c, _ in outcome.chunks[:3])
        lines.append(f"- 子问题「{q}」命中 {n} 条{f':{ids}' if ids else ''}")

    if sub_questions and not any_hit:
        t0 = time.perf_counter()
        outcome = await run_tool("search_knowledge", {"query": question}, mode=mode)
        elapsed = (time.perf_counter() - t0) * 1000
        candidates.extend(
            {"chunk_id": c.id, "score": s, "query": question} for c, s in outcome.chunks
        )
        steps.append(
            AgentStep(
                round=0,
                action="presearch",
                tool="search_knowledge",
                arguments={"query": question},
                hits=len(outcome.chunks),
                elapsed_ms=elapsed,
                note="子问题全部未命中,回退原问题重试",
            )
        )
        lines.append(f"- 子问题均未命中,已用原问题回退检索,命中 {len(outcome.chunks)} 条")

    lines.append("如需补充资料,可以继续调用 search_knowledge;资料够了就直接给结论。")
    return candidates, steps, "\n".join(lines)
