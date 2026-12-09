"""LLM 调用与结构化输出。

两个关键设计:
1. 结构化输出:用 JSON Schema 约束模型,避免它输出散文。解析失败会自动重试。
2. 提示词里明确"只能依据给定资料回答,资料中没有就说不知道" —— 第二道防幻觉闸门。
"""
from __future__ import annotations

import json
import re

import httpx

from .config import get_settings
from .schemas import AnswerResult, Chunk

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。请严格遵守以下规则:

1. 只依据【参考资料】中的内容回答问题,不要使用你自己的知识补充
2. 如果参考资料不足以回答问题,必须在 "refused" 字段标记为 true,并在 "answer" 中说明资料中未找到相关内容
3. 回答要具体,尽量使用参考资料的原文表述
4. 每个关键结论都要标注引用来源,citations 数组里填写引用的 chunk_id
5. confidence 表示你对答案的置信度(0-1),如果资料不足请给低分
6. 严格输出 JSON,不要输出任何其他文字"""


# --------------------------------------------------------------------------
# token 用量统计 —— 只服务评测脚本
# --------------------------------------------------------------------------
# 为什么不用返回值传 usage?因为 usage 要穿过 pipeline → AnswerResult 一路带出来,
# 会把面向业务的响应契约污染成"评测探针"。评测是旁路需求,就该用旁路手段。
_USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}


def _record_usage(usage: dict | None) -> None:
    if not usage:
        return
    _USAGE["calls"] += 1
    _USAGE["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    _USAGE["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    _USAGE["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)


def usage_snapshot() -> dict:
    """当前累计 token 用量(评测脚本在每组跑完时读一次)。"""
    return dict(_USAGE)


def reset_usage() -> None:
    for k in _USAGE:
        _USAGE[k] = 0


def _thinking_param(settings) -> dict:
    """把配置里的思考模式翻译成请求参数。

    DeepSeek V4 默认带推理链(usage 里能看到 reasoning_tokens),
    要关掉得显式传 thinking={"type":"disabled"};传 enable_thinking=false 是**无效**的
    —— 实测那样 reasoning_tokens 仍是 63,只有 thinking 参数才真的起作用。
    """
    if settings.llm_thinking in {"disabled", "off", "none", "false"}:
        return {"thinking": {"type": "disabled"}}
    return {}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "回答内容"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "refused": {"type": "boolean"},
        "refuse_reason": {"type": "string"},
        "used_context": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "source": {"type": "string"},
                    "page": {"type": "integer"},
                    "snippet": {"type": "string"},
                },
                "required": ["chunk_id", "source"],
            },
        },
    },
    "required": ["answer", "confidence", "refused", "citations"],
}


def build_context(chunks: list[tuple[Chunk, float]]) -> str:
    """把检索结果拼成上下文,带编号方便模型引用。"""
    blocks = []
    for i, (chunk, _score) in enumerate(chunks, start=1):
        loc = f"{chunk.source}"
        if chunk.page:
            loc += f" 第{chunk.page}页"
        if chunk.section:
            loc += f" [{chunk.section}]"
        blocks.append(f"[{i}] chunk_id={chunk.id} (来源:{loc})\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


async def generate_answer(
    question: str,
    chunks: list[tuple[Chunk, float]],
    timeout: float = 60.0,
) -> AnswerResult:
    """调用 LLM 生成结构化答案。失败时降级为拒答,而不是抛异常。"""
    settings = get_settings()
    if not settings.has_real_llm:
        return _fallback_answer(question, chunks, "未配置 LLM_API_KEY,使用降级模式")

    context = build_context(chunks)
    user_prompt = f"【参考资料】\n{context}\n\n【问题】\n{question}"

    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": ANSWER_SCHEMA},
        },
        **_thinking_param(settings),
    }

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            _record_usage(body.get("usage"))
            content = body["choices"][0]["message"]["content"]
    except Exception as exc:  # 网络/格式/额度问题都走这里
        return _fallback_answer(question, chunks, f"模型调用失败:{type(exc).__name__}")

    parsed = _parse_json(content)
    if parsed is None:
        # 某些服务不支持 json_schema,退一步用普通 JSON 模式再试
        return await _retry_without_schema(url, headers, payload, question, chunks)

    return _to_result(parsed, chunks)


async def _retry_without_schema(
    url: str,
    headers: dict,
    payload: dict,
    question: str,
    chunks: list[tuple[Chunk, float]],
) -> AnswerResult:
    """降级重试:去掉 json_schema,改用 json_object + 提示词约束。"""
    fallback_payload = {
        **payload,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + "\n请只输出 JSON 对象。"},
            *payload["messages"],
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, headers=headers, json=fallback_payload)
            resp.raise_for_status()
            body = resp.json()
            _record_usage(body.get("usage"))
            content = body["choices"][0]["message"]["content"]
        parsed = _parse_json(content)
        if parsed is None:
            return _fallback_answer(question, chunks, "模型返回内容无法解析为 JSON")
        return _to_result(parsed, chunks)
    except Exception as exc:
        return _fallback_answer(question, chunks, f"模型调用失败:{type(exc).__name__}")


def _parse_json(content: str) -> dict | None:
    """从模型输出里抠出 JSON,容忍 ```json 包裹和前后废话。"""
    if not content:
        return None
    content = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)\s*```", content, re.DOTALL)
    if fenced:
        content = fenced.group(1).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    # 退而求其次:抓第一个 {...} 块
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _to_result(data: dict, chunks: list[tuple[Chunk, float]]) -> AnswerResult:
    """把模型输出映射成 AnswerResult,并校验引用的 chunk_id 真实存在。"""
    valid_ids = {c.id for c, _ in chunks}
    citations = []
    for c in data.get("citations", []) or []:
        cid = c.get("chunk_id", "")
        if cid not in valid_ids:
            continue  # 过滤幻觉引用
        chunk = next((ch for ch, _ in chunks if ch.id == cid), None)
        citations.append(
            {
                "chunk_id": cid,
                "source": c.get("source") or (chunk.source if chunk else ""),
                "page": c.get("page") or (chunk.page if chunk else None),
                "snippet": (c.get("snippet") or (chunk.text[:120] if chunk else ""))[:300],
            }
        )

    return AnswerResult(
        answer=data.get("answer", ""),
        citations=citations,
        confidence=float(data.get("confidence", 0.0)),
        refused=bool(data.get("refused", False)),
        refuse_reason=data.get("refuse_reason"),
        used_context=bool(data.get("used_context", len(citations) > 0)),
    )


def _fallback_answer(question: str, chunks: list[tuple[Chunk, float]], reason: str) -> AnswerResult:
    """降级答案:不生成,只回显检索到的片段。

    关键设计:降级模式**不声称自己回答了问题**,而是明确标注"以下是检索到的相关片段"。
    这样做有两个好处:
    1. 不会把检索片段伪装成答案,造成"看似有回答实则未作答"的误导
    2. 评测时降级模式能被正确识别,不会虚高指标
    """
    if not chunks:
        return AnswerResult(
            answer="检索未找到相关内容,无法回答该问题。",
            confidence=0.0,
            refused=True,
            refuse_reason=reason,
            used_context=False,
        )
    top = chunks[0]
    return AnswerResult(
        answer=f"[未启用 LLM,以下为检索到的原始片段,非生成式答案]\n\n{top[0].text[:500]}",
        citations=[
            {
                "chunk_id": top[0].id,
                "source": top[0].source,
                "page": top[0].page,
                "snippet": top[0].text[:200],
            }
        ],
        confidence=0.0,
        refused=True,
        refuse_reason=f"llm_unavailable:{reason}",
        used_context=True,
    )


# --------------------------------------------------------------------------
# 通用对话接口 —— 供 Agent 编排层使用
# --------------------------------------------------------------------------
# 为什么另起一个函数,而不是把 generate_answer 改造一下?
# generate_answer 是**为了生产答案**:它绑死 JSON Schema、绑死"只依据参考资料"
# 的系统提示,还带降级回显。而 Agent 需要的是**为了决定下一步动作**:
# 要能带 tools、要能返回 tool_calls、要能多轮追加消息。
# 两者职责不同,混在一起会把现有三档模式的提示词和降级行为一起改坏。
#
# 这里仍然是 httpx 直调,不经过 LangChain —— 自研轻量版必须不依赖框架,
# 否则 A/B 对照就不是"编排层之争"了。


async def chat_completion(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    response_format: dict | None = None,
    temperature: float = 0.0,
    timeout: float = 60.0,
) -> dict:
    """调用 OpenAI 兼容的 /chat/completions,返回 assistant message。

    返回结构统一为 ``{"content": str | None, "tool_calls": list | None}`` ——
    抹平"有时返回 tool_calls 有时返回 content"的差异,调用方不用到处判空。

    与 generate_answer 的区别:**这里失败会抛异常**。
    Agent 循环需要知道"模型这一步没回话"才能决定重试还是收尾,
    静默降级成空答案会让轨迹看起来像"模型主动放弃了"。
    """
    settings = get_settings()
    if not settings.has_real_llm:
        raise RuntimeError("未配置 LLM_API_KEY,Agent 模式需要真实模型")

    payload: dict = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    if response_format:
        payload["response_format"] = response_format
    payload.update(_thinking_param(settings))

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()
        _record_usage(body.get("usage"))
        message = body["choices"][0]["message"]

    return {
        "content": message.get("content"),
        "tool_calls": message.get("tool_calls") or None,
    }


async def generate_with_tools(
    messages: list[dict],
    tools: list[dict],
    *,
    tool_choice: str = "auto",
    timeout: float = 60.0,
) -> dict:
    """带工具的对话调用(自研轻量编排版用)。tool_calls 为 None 表示模型不再调工具。"""
    return await chat_completion(
        messages,
        tools=tools,
        tool_choice=tool_choice,
        temperature=0.0,
        timeout=timeout,
    )
