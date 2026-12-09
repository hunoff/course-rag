"""MCP 客户端:用标准 JSON-RPC 连自己的 server。

存在的意义不是"再写一个客户端",而是**证明它是真 MCP**:
如果只能被自己的代码用某种私有方式调用,那叫函数调用,不叫协议。
这个客户端走的是和 Claude Desktop / Cursor 完全相同的 stdio + JSON-RPC 路径,
它能连上,第三方客户端就能连上。

用法:
    python -m app.mcp_client                      # 列出工具
    python -m app.mcp_client -t list_sections     # 调一个不需要参数的工具
    python -m app.mcp_client -t search_knowledge -a query="RRF 为什么只依赖排名"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def server_params() -> StdioServerParameters:
    """用当前解释器拉起 server,避免 PATH 上找不到 python 的环境问题。"""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=None,  # 继承当前工作目录,保证能 import app 包
    )


async def with_session(fn):
    """开一个 stdio 会话执行 fn(session)。会话结束自动关子进程。"""
    async with stdio_client(server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


def _parse_args(pairs: list[str] | None) -> dict:
    """把 key=value 解析成 dict,并把纯数字转成 int(schema 要求 integer 时不能传字符串)。"""
    out: dict = {}
    for item in pairs or []:
        if "=" not in item:
            continue
        key, _, value = item.partition("=")
        try:
            out[key.strip()] = int(value)
        except ValueError:
            out[key.strip()] = value
    return out


async def _demo(tool: str | None, args: dict) -> None:
    async def run(session: ClientSession) -> None:
        tools = await session.list_tools()
        if not tool:
            print(f"已连接 MCP server,共 {len(tools.tools)} 个工具:\n")
            for t in tools.tools:
                desc = (t.description or "").split("\n")[0]
                print(f"  {t.name:<18} {desc[:60]}")
            return

        result = await session.call_tool(tool, args)
        print(f"[{tool}] is_error={result.is_error}")
        for block in result.content:
            text = getattr(block, "text", None)
            if text is None:
                print(block)
                continue
            try:
                print(json.dumps(json.loads(text), ensure_ascii=False, indent=2))
            except json.JSONDecodeError:
                print(text)

    await with_session(run)


def main() -> None:
    parser = argparse.ArgumentParser(description="CourseRAG MCP 客户端")
    parser.add_argument("-t", "--tool", default=None, help="要调用的工具名,缺省只列工具")
    parser.add_argument(
        "-a",
        "--arg",
        action="append",
        default=None,
        help='工具参数,形如 query="RRF 为什么只依赖排名",可重复',
    )
    ns = parser.parse_args()
    asyncio.run(_demo(ns.tool, _parse_args(ns.arg)))


if __name__ == "__main__":
    main()
