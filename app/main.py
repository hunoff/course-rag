"""FastAPI 应用入口。

接口设计保持简单,但刻意区分了检索模式参数(mode),
这样评测时可以跑「纯向量 vs 混合检索」的对照实验。
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DATA_DIR, INDEX_DIR, get_settings
from .pipeline import answer_question, ensure_index_async, get_retriever
from .schemas import AnswerResult

app = FastAPI(
    title="RAG 知识库问答系统",
    description="混合检索 + 结构化输出 + 置信度闸门的文档问答服务",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., description="要提问的问题")
    mode: str = Field(
        "hybrid",
        description="检索模式:vector / bm25 / hybrid,或 agent(决策链路)",
    )
    top_k: int | None = Field(None, description="返回片段数,默认取配置值")
    agent_impl: str = Field(
        "langgraph",
        description="Agent 编排实现:langgraph(主链路)/ lightweight(对照版),仅 mode=agent 时生效",
    )


@app.get("/health")
async def health() -> dict:
    """健康检查,同时暴露当前配置,方便演示时说明。"""
    settings = get_settings()
    # 触发一次索引加载,否则 chunks 一直是 0(懒加载)
    await ensure_index_async()
    retriever = get_retriever()
    return {
        "status": "ok",
        "chunks": len(retriever.chunks),
        "embedding_backend": settings.embedding_backend,
        "llm_model": settings.llm_model,
        "has_llm_key": settings.has_real_llm,
        "confidence_threshold": settings.confidence_threshold,
        "coverage_threshold": settings.coverage_threshold,
    }


@app.post("/ask", response_model=AnswerResult)
async def ask(req: AskRequest) -> AnswerResult:
    """核心问答接口。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")
    if req.mode not in {"vector", "bm25", "hybrid", "agent"}:
        raise HTTPException(
            status_code=400, detail="mode 必须是 vector / bm25 / hybrid / agent"
        )
    if req.agent_impl not in {"langgraph", "lightweight"}:
        raise HTTPException(status_code=400, detail="agent_impl 必须是 langgraph / lightweight")
    return await answer_question(
        req.question, mode=req.mode, top_k=req.top_k, agent_impl=req.agent_impl
    )


@app.post("/reindex")
async def reindex() -> dict:
    """重建索引。文档更新后调用。

    必须传 force=True —— 否则 ensure_index_async 会因 _indexed 短路直接返回,
    新增的文档不会进索引(这是个实测确认过的失效端点)。
    """
    await ensure_index_async(force=True)
    return {"status": "rebuilt", "chunks": len(get_retriever().chunks)}


@app.get("/chunks")
async def list_chunks(limit: int = 10) -> dict:
    """查看已入库的片段,用于调试和现场演示。"""
    retriever = get_retriever()
    items = [
        {
            "id": c.id,
            "source": c.source,
            "page": c.page,
            "section": c.section,
            "preview": c.text[:120],
        }
        for c in retriever.chunks[:limit]
    ]
    return {"total": len(retriever.chunks), "items": items}
