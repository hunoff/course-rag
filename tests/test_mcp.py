"""MCP 协议层测试。

分两层:
- **进程内**(快):直接调 ``mcp.list_tools()`` / ``mcp.call_tool()``,
  验证工具定义、schema、分发逻辑。不启子进程、不加载真实索引。
- **端到端**(慢,默认跳过):真的用 stdio 拉起 ``python -m app.mcp_server``,
  走完整 JSON-RPC。这是"真 MCP"和"私有函数调用"的分界线,
  用 ``RUN_MCP_E2E=1 pytest tests/test_mcp.py`` 打开。

为什么必须两层都有?
进程内测试保证改代码不破坏协议定义;端到端测试保证协议真的能被外部进程连上 ——
前者跑得勤,后者跑得少但不可替代(它验证的是"别人能不能用",不是"我能不能调")。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from app import tools
from app.mcp_server import mcp
from app.tools import TOOL_CHUNK, TOOL_SECTIONS, TOOL_SEARCH, TOOL_SPECS

EXPECTED_TOOLS = {TOOL_SEARCH, TOOL_SECTIONS, TOOL_CHUNK}


@pytest.fixture
def fake_env(make_chunk, make_retriever, monkeypatch):
    """和 test_agent 同款:可控 retriever + 假 embedding,协议测试不需要真模型。"""
    chunks = [
        make_chunk(0, text="RRF 融合只依赖排名不依赖分数,因为 BM25 与余弦不同量纲", id="c0"),
        make_chunk(1, text="向量检索擅长语义泛化,BM25 擅长精确匹配", id="c1"),
    ]
    retriever = make_retriever(chunks, vectors=[[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    tools.set_retriever(retriever)

    async def fake_embed(_text: str):
        return [1.0, 1.0, 1.0, 1.0]

    monkeypatch.setattr(tools, "embed_query", fake_embed)
    yield retriever
    tools.reset_retriever()


def _text_of(result) -> str:
    return "\n".join(getattr(b, "text", "") or "" for b in result.content)


# --------------------------------------------------------------------------
# 一、协议定义
# --------------------------------------------------------------------------


class TestToolDefinition:
    @pytest.mark.asyncio
    async def test_three_tools_exposed(self):
        listed = await mcp.list_tools()
        assert {t.name for t in listed} == EXPECTED_TOOLS

    @pytest.mark.asyncio
    async def test_description_matches_spec(self):
        """MCP 描述必须和喂给 LLM 的 TOOL_SPECS 一致。

        两份描述各写各的,就会出现"模型看到一个说法、客户端看到另一个说法",
        而且不会报错 —— 只会让调用准确率悄悄变差。
        """
        spec_desc = {t["function"]["name"]: t["function"]["description"] for t in TOOL_SPECS}
        for tool in await mcp.list_tools():
            assert tool.description == spec_desc[tool.name]

    @pytest.mark.asyncio
    async def test_input_schema_keeps_required_params(self):
        """schema 的 required 不能被包装层吃掉。

        search_knowledge 的 query 是必填;如果包装层把参数全设成可选,
        客户端漏传 query 时会静默返回空结果而不是报参数错误。
        """
        by_name = {t.name: t for t in await mcp.list_tools()}
        # SDK 2.x 用 snake_case(input_schema);v1 是 inputSchema
        search_schema = by_name[TOOL_SEARCH].input_schema
        assert "query" in search_schema.get("properties", {})
        assert search_schema.get("required") == ["query"]

    @pytest.mark.asyncio
    async def test_no_param_tool_has_empty_schema(self):
        by_name = {t.name: t for t in await mcp.list_tools()}
        assert by_name[TOOL_SECTIONS].input_schema.get("properties", {}) == {}


# --------------------------------------------------------------------------
# 二、调用分发
# --------------------------------------------------------------------------


class TestCallDispatch:
    @pytest.mark.asyncio
    async def test_search_returns_json_payload(self, fake_env):
        result = await mcp.call_tool(TOOL_SEARCH, {"query": "RRF 融合", "top_k": 2})
        assert result.is_error is False
        payload = json.loads(_text_of(result))
        assert payload["count"] >= 1
        assert payload["passages"][0]["chunk_id"].startswith("c")

    @pytest.mark.asyncio
    async def test_list_sections_sums_chunks(self, fake_env):
        payload = json.loads(_text_of(await mcp.call_tool(TOOL_SECTIONS, {})))
        assert payload["total_chunks"] == 2

    @pytest.mark.asyncio
    async def test_unknown_chunk_id_returns_json_error(self, fake_env):
        """业务错误必须变成正常的工具结果,不能让协议层抛异常。

        抛异常在 MCP 里表现为"工具崩了",客户端通常直接终止会话;
        返回带 error 字段的结果,客户端还能把它交给模型自我纠正。
        """
        result = await mcp.call_tool(TOOL_CHUNK, {"chunk_id": "不存在的id"})
        payload = json.loads(_text_of(result))
        assert "error" in payload
        assert "hint" in payload

    @pytest.mark.asyncio
    async def test_top_k_out_of_range_is_clamped(self, fake_env):
        """schema 里写了 maximum=10,但模型/客户端不一定遵守,工具层要自己兜住。"""
        result = await mcp.call_tool(TOOL_SEARCH, {"query": "检索", "top_k": 999})
        assert result.is_error is False
        payload = json.loads(_text_of(result))
        assert payload["count"] <= tools.MAX_TOP_K


# --------------------------------------------------------------------------
# 三、stdio 协议卫生
# --------------------------------------------------------------------------


class TestStdioHygiene:
    def test_preload_keeps_stdout_clean(self, monkeypatch, capsys):
        """索引加载的日志不能进 stdout —— 那是 JSON-RPC 通道。

        这条测试守的是一个真实的坑:embeddings/pipeline 里到处是 print,
        stdio 模式下客户端的第一个 JSON 解析就会失败,报错信息还完全指不到 print 上。
        """
        import app.pipeline as pipeline
        import app.mcp_server as server

        def fake_ensure_index(*_a, **_kw):
            print("[embeddings] 从本地目录加载 BGE-M3")  # 模拟真实日志
            return True

        monkeypatch.setattr(pipeline, "ensure_index", fake_ensure_index)
        assert server.preload_index() is True

        captured = capsys.readouterr()
        assert "加载 BGE-M3" not in captured.out
        assert "加载 BGE-M3" in captured.err

    def test_preload_failure_does_not_raise(self, monkeypatch, capsys):
        """索引加载失败也要让 server 起得来 —— 否则一次坏索引就整个服务不可用。"""
        import app.pipeline as pipeline
        import app.mcp_server as server

        def boom(*_a, **_kw):
            raise RuntimeError("索引文件损坏")

        monkeypatch.setattr(pipeline, "ensure_index", boom)
        assert server.preload_index() is False
        assert "索引预加载失败" in capsys.readouterr().err


# --------------------------------------------------------------------------
# 四、端到端:真 stdio + JSON-RPC
# --------------------------------------------------------------------------

INDEX_FILE = Path(__file__).resolve().parent.parent / ".index" / "chunks.json"


@pytest.mark.skipif(
    os.getenv("RUN_MCP_E2E") != "1",
    reason="端到端测试会拉起子进程并加载 BGE-M3(约 10s),设 RUN_MCP_E2E=1 打开",
)
@pytest.mark.asyncio
async def test_stdio_end_to_end():
    """真的用 stdio 连一次,证明第三方客户端能连上。"""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    if not INDEX_FILE.exists():
        pytest.skip("没有索引文件,先跑 python -m scripts.build_index")

    params = StdioServerParameters(
        command=sys.executable, args=["-m", "app.mcp_server"], cwd=None
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            assert {t.name for t in listed.tools} == EXPECTED_TOOLS

            result = await session.call_tool(
                TOOL_SEARCH, {"query": "RRF 融合为什么只依赖排名", "top_k": 2}
            )
            assert result.is_error is False
            payload = json.loads(_text_of(result))
            assert payload["count"] >= 1
            assert payload["passages"][0]["source"].endswith(".md")
