"""MCP Server:把检索能力封装成标准协议(stdio 传输)。

为什么工具逻辑不写在这里?
- **一份实现,两个消费者** —— Agent 的 tool calling 和外部 MCP 客户端调的必须是
  同一个 ``search_knowledge``,否则"Agent 查到的"和"Cursor 查到的"会慢慢分叉。
  所以这里只做协议薄封装,参数直接透传给 ``app/tools.py``。
- **可脱离协议单测** —— 业务逻辑在纯函数层测,协议层只测"工具有没有正确暴露"。

为什么工具描述从 ``TOOL_SPECS`` 取、而不是在这里另写一份?
模型是靠 description 决定"调不调、怎么传参"的。给 LLM 看一份、给 MCP 客户端看
另一份,两份迟早不一致 —— 而这类不一致不会报错,只会让调用准确率悄悄变差。

⚠️ SDK 版本:``mcp`` 2.x 把 v1 的 ``FastMCP`` 改名成了 ``MCPServer``
(``mcp.server.mcpserver``)。网上多数教程还是 ``from mcp.server.fastmcp import FastMCP``,
那是 v1 的写法,在 2.x 上会直接 ImportError。requirements 里锁的是 ``mcp>=2.0``。

⚠️ stdio 模式下 **stdout 是 JSON-RPC 的协议通道**,任何 print 都会让客户端解析失败。
项目里索引加载会打日志(``[embeddings] 从本地目录加载 BGE-M3...``),所以启动时
把 stdout 临时接到 stderr,加载完再恢复 —— 这是 MCP 服务最常见的线上事故来源。
"""
from __future__ import annotations

import sys

from mcp.server.mcpserver import MCPServer

from .tools import (
    DEFAULT_TOP_K,
    TOOL_CHUNK,
    TOOL_SECTIONS,
    TOOL_SEARCH,
    TOOL_SPECS,
    get_chunk,
    list_sections,
    search_knowledge,
)

SERVER_NAME = "courserag"

mcp = MCPServer(SERVER_NAME)

# 工具描述的单一来源
_SPECS = {t["function"]["name"]: t["function"] for t in TOOL_SPECS}


def _description(name: str) -> str:
    return _SPECS[name]["description"]


# --------------------------------------------------------------------------
# 三个工具:薄封装,只做「调用 → 序列化」
# --------------------------------------------------------------------------


@mcp.tool(name=TOOL_SEARCH, description=_description(TOOL_SEARCH))
async def mcp_search_knowledge(query: str, top_k: int = DEFAULT_TOP_K) -> str:
    """在知识库中做混合检索。"""
    outcome = await search_knowledge(query=query, top_k=top_k)
    return outcome.to_json()


@mcp.tool(name=TOOL_SECTIONS, description=_description(TOOL_SECTIONS))
def mcp_list_sections() -> str:
    """列出知识库章节结构。"""
    return list_sections().to_json()


@mcp.tool(name=TOOL_CHUNK, description=_description(TOOL_CHUNK))
def mcp_get_chunk(chunk_id: str) -> str:
    """按 id 取片段全文。"""
    return get_chunk(chunk_id).to_json()


# --------------------------------------------------------------------------
# 启动
# --------------------------------------------------------------------------


def preload_index() -> bool:
    """启动时加载一次索引,避免第一次工具调用卡几十秒。

    BGE-M3 首次加载要几十秒,如果放到第一次 ``search_knowledge`` 里做,
    客户端那边会以为服务挂了(多数 MCP 客户端有 30s 超时)。
    宁可在启动阶段等,也不要让第一次调用超时。
    """
    saved = sys.stdout
    # 索引加载过程中的 print 全部改道 stderr —— stdout 是协议通道,不能污染
    sys.stdout = sys.stderr
    try:
        from .pipeline import ensure_index

        ok = ensure_index()
    except Exception as exc:  # 索引坏了也要让 server 起得来,工具层会返回错误
        print(f"[mcp] 索引预加载失败:{type(exc).__name__}: {exc}", file=sys.stderr)
        ok = False
    finally:
        sys.stdout = saved
    return ok


def main() -> None:
    if not preload_index():
        print("[mcp] 警告:索引为空,检索类工具会返回错误而非崩溃", file=sys.stderr)
    # stdio:由客户端拉起进程,通过 stdin/stdout 走 JSON-RPC
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
