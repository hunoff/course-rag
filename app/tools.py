"""Agent 工具集:检索 / 列章节 / 取片段原文。

为什么写成"纯函数 + 一份 schema",而不是直接做成某个框架的工具类?

1. **两版编排共用一套工具** —— LangGraph 版和自研轻量版必须用同一批工具、
   同一份 schema,否则 A/B 比出来的差异不是"编排层"的差异,而是工具的差异。
   工具一旦跟框架绑定,这个对照就不成立了。
2. **工具逻辑能脱离 Agent 单测** —— 工具是这个系统里唯一有真实副作用
   (读索引、算向量)的部分,也是唯一需要反复调参的部分。把它做成纯函数,
   可以不起 Agent、不调 LLM 就测完。
3. **换传输层不改业务** —— 后面 P0-② 要把它包成 MCP Server,
   MCP 层只需要做参数转发,不用重写检索逻辑。

设计约定:工具**不抛异常**。参数错、片段不存在、索引为空,都返回带
``error`` 字段的正常结果。Agent 要靠错误信息自我纠正(比如把 top_k 调小重试),
抛异常只会让循环崩掉。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .embeddings import embed_query
from .schemas import Chunk

# 工具名常量:拼错工具名是 Agent 最常见的静默失败,全部收口到这里
TOOL_SEARCH = "search_knowledge"
TOOL_SECTIONS = "list_sections"
TOOL_CHUNK = "get_chunk"
TOOL_NAMES = (TOOL_SEARCH, TOOL_SECTIONS, TOOL_CHUNK)

DEFAULT_TOP_K = 5
# 上限刻意压到 10:知识库只有 60 个片段,top_k 给大了只会把无关片段塞进上下文,
# 反而拉低闸门的 relevance 判定
MAX_TOP_K = 10
# 回给模型的片段长度。太长会挤掉其他片段,太短模型看不到关键结论
SNIPPET_CHARS = 320


@dataclass
class ToolOutcome:
    """一次工具调用的结果。

    payload 给模型看(JSON,可序列化);chunks 给下游用(真实 Chunk 对象 + 融合得分)。
    分开是因为两者诉求不同:模型只需要文本和 id,而生成层和闸门需要原始对象。
    """

    payload: dict
    chunks: list[tuple[Chunk, float]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def is_error(self) -> bool:
        return "error" in self.payload

    def to_json(self) -> str:
        return json.dumps(self.payload, ensure_ascii=False)


# --------------------------------------------------------------------------
# 工具 schema —— 描述即提示词
# --------------------------------------------------------------------------
# 模型完全靠 description 决定"调不调、怎么传参",写得含糊就会瞎调:
# 该检索的时候自己用参数化知识硬答,或者一次塞三个问题进 query 导致召回变差。
# 所以每条描述都写清三件事:什么时候用、参数怎么填、什么时候别用。
TOOL_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": TOOL_SEARCH,
            "description": (
                "在课程知识库中做混合检索(BM25 关键词 + 向量语义 + RRF 融合)。"
                "凡是问题涉及具体概念、原理、实现步骤、方案对比、参数取值,都应该先调用它,"
                "不要凭记忆作答。query 请写成一句完整、具体的中文提问句(例如"
                "「RRF 融合为什么只依赖排名而不依赖分数」),不要只丢几个关键词。"
                "一次只问一件事:如果一个问题包含多个子问题,请拆成多次调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索用的完整问句,而不是关键词堆砌",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": (
                            f"返回片段数,默认 {DEFAULT_TOP_K},范围 1-{MAX_TOP_K}。"
                            "问题宽泛时可以调大,精确查某个名词时保持默认即可"
                        ),
                        "minimum": 1,
                        "maximum": MAX_TOP_K,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": TOOL_SECTIONS,
            "description": (
                "列出知识库的章节结构(文件名 + 章节标题 + 该章节片段数)。"
                "只在你**完全没有检索到任何片段**、不知道知识库覆盖了哪些内容时使用。"
                "已经有检索结果就不要调用它 —— 它不会带来新的正文内容,只会多花一次往返。"
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": TOOL_CHUNK,
            "description": (
                "按 chunk_id 取回片段的完整原文。检索结果里的正文是截断的,"
                "当你需要精确引用原文(代码、公式、完整枚举列表)时,用它读全文。"
                "chunk_id 必须是 search_knowledge 结果里真实出现过的 id,不要自己编。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "search_knowledge 返回的 chunk_id 原值",
                    }
                },
                "required": ["chunk_id"],
            },
        },
    },
]


# --------------------------------------------------------------------------
# retriever 注入点
# --------------------------------------------------------------------------
_retriever_override = None


def set_retriever(retriever) -> None:
    """测试用:注入一个可控的 retriever,避免测试去加载真实索引。"""
    global _retriever_override
    _retriever_override = retriever


def reset_retriever() -> None:
    global _retriever_override
    _retriever_override = None


def _get_retriever():
    """延迟导入 pipeline —— pipeline 会 import agent,顶层 import 会成环。"""
    if _retriever_override is not None:
        return _retriever_override
    from .pipeline import get_retriever

    return get_retriever()


# --------------------------------------------------------------------------
# 工具实现
# --------------------------------------------------------------------------


def _clamp_top_k(raw) -> int:
    """把模型传来的 top_k 收进合法区间。

    模型给 top_k=50 或 "5" 都是常事。这里不报错而是收敛 ——
    参数不合理但意图明确时,校正比拒绝更有用。
    """
    try:
        k = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(1, min(MAX_TOP_K, k))


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"


async def search_knowledge(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    mode: str = "hybrid",
) -> ToolOutcome:
    """混合检索知识库。"""
    t0 = time.perf_counter()
    if not isinstance(query, str) or not query.strip():
        return ToolOutcome(
            payload={"error": "query 不能为空,请传一句具体的问题"},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    retriever = _get_retriever()
    if not retriever.chunks:
        return ToolOutcome(
            payload={"error": "知识库索引为空,检索不可用"},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    k = _clamp_top_k(top_k)
    qvec = await embed_query(query)
    hits = retriever.search(query, qvec, top_k=k, mode=mode)

    payload = {
        "query": query,
        "count": len(hits),
        "passages": [
            {
                "chunk_id": chunk.id,
                "source": chunk.source,
                "section": chunk.section,
                "score": round(score, 4),
                "text": _snippet(chunk.text),
            }
            for chunk, score in hits
        ],
    }
    if not hits:
        # 明确告诉模型"没命中",而不是给一个空数组让它自己猜 ——
        # 空数组经常被模型读成"没有相关信息所以我不该继续检索"
        payload["hint"] = "该 query 未命中任何片段,可以换个说法重试,或用 list_sections 先看目录"
    return ToolOutcome(payload=payload, chunks=hits, elapsed_ms=(time.perf_counter() - t0) * 1000)


def list_sections() -> ToolOutcome:
    """列出知识库章节结构。"""
    t0 = time.perf_counter()
    retriever = _get_retriever()
    if not retriever.chunks:
        return ToolOutcome(
            payload={"error": "知识库索引为空"},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    # 按 (文件, 章节) 聚合。保持插入顺序,读起来和文档目录一致
    grouped: dict[tuple[str, str], int] = {}
    for chunk in retriever.chunks:
        key = (chunk.source, chunk.section or "(无章节)")
        grouped[key] = grouped.get(key, 0) + 1

    return ToolOutcome(
        payload={
            "total_chunks": len(retriever.chunks),
            "sections": [
                {"source": src, "section": sec, "chunks": cnt}
                for (src, sec), cnt in grouped.items()
            ],
        },
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


def get_chunk(chunk_id: str) -> ToolOutcome:
    """按 id 取片段全文。"""
    t0 = time.perf_counter()
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        return ToolOutcome(
            payload={"error": "chunk_id 不能为空"},
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    retriever = _get_retriever()
    target = next((c for c in retriever.chunks if c.id == chunk_id.strip()), None)
    if target is None:
        return ToolOutcome(
            payload={
                "error": f"chunk_id={chunk_id} 不存在",
                "hint": "只能用 search_knowledge 返回过的 id,不要自行构造",
            },
            elapsed_ms=(time.perf_counter() - t0) * 1000,
        )

    return ToolOutcome(
        payload={
            "chunk_id": target.id,
            "source": target.source,
            "section": target.section,
            "page": target.page,
            "text": target.text,
        },
        # 读全文也把它当候选片段返回:模型既然专门读了它,说明它相关
        chunks=[(target, 0.0)],
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


async def run_tool(name: str, arguments: dict | None, mode: str = "hybrid") -> ToolOutcome:
    """按名字分发工具调用。两版编排都只走这一个入口。

    未知工具名 / 参数不是 dict 都返回错误结果而不是抛异常 ——
    模型的 tool_call 参数是自由生成的,校验是必须的,但出错要能继续跑。
    """
    arguments = arguments if isinstance(arguments, dict) else {}

    if name == TOOL_SEARCH:
        return await search_knowledge(
            query=arguments.get("query", ""),
            top_k=arguments.get("top_k", DEFAULT_TOP_K),
            mode=mode,
        )
    if name == TOOL_SECTIONS:
        return list_sections()
    if name == TOOL_CHUNK:
        return get_chunk(arguments.get("chunk_id", ""))

    return ToolOutcome(
        payload={
            "error": f"未知工具 {name}",
            "available_tools": list(TOOL_NAMES),
        }
    )


# --------------------------------------------------------------------------
# 候选片段汇总
# --------------------------------------------------------------------------


def merge_candidates(
    candidates: list[dict],
    retriever=None,
    limit: int | None = None,
) -> list[tuple[Chunk, float]]:
    """把多轮 / 多子查询的命中合并成一份候选列表。

    排序沿用检索层的思路:**先看被命中几次,再看得分**。
    不同子查询的 RRF 得分不在同一量纲上(RRF 只保序不保绝对值),
    直接按分数相加会让"某个子查询排第一的片段"虚高压过"多个子查询都命中"的片段。

    Args:
        candidates: [{"chunk_id":..., "score":..., "query":...}, ...]
        retriever: 用来按 id 取回 Chunk;缺省取全局 retriever
        limit: 截断长度,默认取 settings.top_k
    """
    retriever = retriever or _get_retriever()
    if limit is None:
        from .config import get_settings

        limit = get_settings().top_k

    counts: dict[str, int] = {}
    scores: dict[str, float] = {}
    for item in candidates:
        cid = item.get("chunk_id")
        if not cid:
            continue
        counts[cid] = counts.get(cid, 0) + 1
        scores[cid] = scores.get(cid, 0.0) + float(item.get("score") or 0.0)

    by_id = {c.id: c for c in retriever.chunks}
    ranked = sorted(
        (cid for cid in counts if cid in by_id),
        key=lambda cid: (counts[cid], scores[cid]),
        reverse=True,
    )[:limit]
    return [(by_id[cid], scores[cid]) for cid in ranked]
