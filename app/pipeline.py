"""RAG 主流程编排。

完整链路:
    问题 → 混合检索 → 置信度闸门 → 结构化生成 → 引用校验 → 返回

两道防幻觉闸门:
1. 检索层:RRF 融合得分低于阈值 → 直接拒答,不给模型看任何内容
2. 生成层:提示词约束 + 引用 chunk_id 真实性校验 + 模型自评置信度

第二道是很多同学会漏的 —— 模型可能引用不存在的 chunk,必须过滤。
"""
from __future__ import annotations

from .config import DATA_DIR, INDEX_DIR, get_settings
from .embeddings import clear_query_cache, embed_query, embed_texts
from .llm import generate_answer
from .retrieval import HybridRetriever
from .schemas import AnswerResult, GateInfo

_retriever = HybridRetriever()
_indexed = False


async def ensure_index_async(data_dir=None, force: bool = False) -> bool:
    """ensure_index 的异步版本。异步上下文里必须用这个。

    Args:
        data_dir: 文档目录,默认用配置里的 DATA_DIR
        force: 强制重建索引,忽略已加载状态。
            /reindex 端点必须传 True —— 否则 _indexed 短路会让端点形同虚设
            (实测:新增文档后调 /reindex,新文档不会进索引)。
    """
    from .chunking import load_directory

    global _indexed
    if _indexed and not force:
        return True

    data_dir = data_dir or DATA_DIR

    meta_file = INDEX_DIR / "meta.json"
    current = {
        "backend": get_settings().embedding_backend,
        "model": get_settings().embedding_model,
    }

    if meta_file.exists() and not force:
        import json

        try:
            saved = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
        if saved.get("backend") != current["backend"] or saved.get("model") != current["model"]:
            print(
                f"[pipeline] 向量后端/模型已变化({saved.get('backend')}/{saved.get('model')}"
                f" → {current['backend']}/{current['model']}),重建索引"
            )
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            for f in INDEX_DIR.glob("*"):
                if f.is_file():
                    f.unlink()
        else:
            if _retriever.load(INDEX_DIR):
                # 加载的是磁盘上的既有索引,缓存也要对齐到当前后端/模型
                clear_query_cache()
                _indexed = True
                return True

    if force:
        print("[pipeline] 强制重建索引")
        # force 时必须先清空内存态,否则 load() 失败时会残留旧的 chunks
        _retriever.chunks = []
        _retriever.vectors = []
        _retriever._bm25 = None

    chunks = load_directory(data_dir)
    if not chunks:
        _indexed = False
        return False

    # 索引即将重建 —— 查询向量缓存必须一起清掉。
    # 否则索引已经是新向量,查询却命中旧后端/旧模型的缓存向量,两边对不上。
    clear_query_cache()

    vectors = await embed_texts([c.text for c in chunks])
    _retriever.build(chunks, vectors)
    _retriever.save(INDEX_DIR)

    import json

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / "meta.json").write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _indexed = True
    return True


def ensure_index(data_dir=None, force: bool = False) -> bool:
    """同步版本,供脚本(build_index 等)使用。

    注意:这个函数内部用 asyncio.run(),所以不能在 async 上下文里调用,
    异步场景请用 ensure_index_async。
    """
    import asyncio

    return asyncio.run(ensure_index_async(data_dir, force=force))


def get_retriever() -> HybridRetriever:
    return _retriever


async def answer_question(
    question: str,
    mode: str = "hybrid",
    top_k: int | None = None,
    agent_impl: str = "langgraph",
) -> AnswerResult:
    """对一个问题给出带引用溯源的回答。

    mode 新增 "agent":走 Agent 决策链路(先判定复杂度,再决定检索几次)。
    vector / bm25 / hybrid 三档的代码路径一字未动 —— 这是硬约束:
    简历上"拒答准确率 100%"是拿这三档测出来的,Agent 链路再怎么改都不能影响它。
    """
    # 非法 mode 必须立刻报错。之前这里不校验,传错 mode(比如把 agent_impl 填进 mode)
    # 会让 retriever.search 两路都不命中 → 静默返回"拒答",看起来像闸门太严,
    # 实际是调用方写错了。这类静默失败排查成本极高。
    if mode not in {"vector", "bm25", "hybrid", "agent"}:
        raise ValueError(f"未知检索模式:{mode},可选 vector / bm25 / hybrid / agent")

    if mode == "agent":
        return await _answer_with_agent(question, top_k=top_k, impl=agent_impl)

    if not await ensure_index_async():
        return AnswerResult(
            answer="知识库为空。请先在 data/ 目录放入文档,然后运行 python -m scripts.build_index",
            confidence=0.0,
            refused=True,
            refuse_reason="empty_index",
        )

    qvec = await embed_query(question)
    hits = _retriever.search(question, qvec, top_k=top_k, mode=mode)
    return await _gate_and_generate(question, hits, qvec, mode)


async def _answer_with_agent(
    question: str,
    top_k: int | None = None,
    impl: str = "langgraph",
) -> AnswerResult:
    """Agent 决策链路。

    分层边界:Agent 只负责"查什么"(可能查多轮),查完之后
    **原封不动交给 _gate_and_generate** —— 三道闸门、引用校验、降级策略全部复用。
    这样 Agent 出问题最多是"检索得不好",不会让拒答判定失真。
    """
    if not await ensure_index_async():
        return AnswerResult(
            answer="知识库为空。请先在 data/ 目录放入文档,然后运行 python -m scripts.build_index",
            confidence=0.0,
            refused=True,
            refuse_reason="empty_index",
        )

    from .agent import run_agent

    try:
        outcome = await run_agent(question, impl=impl, mode="hybrid")
    except Exception as exc:
        # Agent 链路崩了不能把整个问答打崩 —— 退回单轮混合检索,
        # 并用 refuse_reason 明说"降级了",不伪装成正常结果
        qvec = await embed_query(question)
        hits = _retriever.search(question, qvec, top_k=top_k, mode="hybrid")
        result = await _gate_and_generate(question, hits, qvec, "hybrid")
        result.refuse_reason = (
            f"agent_fallback:{type(exc).__name__}"
            if result.refused
            else result.refuse_reason
        )
        return result

    trace = outcome.trace
    if not outcome.hits:
        return AnswerResult(
            answer="未在知识库中检索到相关内容,无法回答该问题。",
            confidence=0.0,
            refused=True,
            refuse_reason="no_retrieval(agent)",
            used_context=False,
            agent_trace=trace,
        )

    # 闸门阈值按 hybrid 标定:工具默认走混合检索,和 hybrid 档是同一套召回行为
    qvec = await embed_query(question)
    result = await _gate_and_generate(
        question,
        outcome.hits,
        qvec,
        "hybrid",
        # 多跳场景的闸门修正:候选片段是按**子问题**召回的,
        # 用原问题去算关键词覆盖率会系统性偏低(实测某题 0.489 < 0.5 被误拒,
        # 而同题走 hybrid 单轮是能答的)。覆盖率取"原问题与各子问题的最大值",
        # 语义相关度仍只用原问题 —— 主题是否匹配不能被子问题替代。
        coverage_queries=trace.sub_questions,
    )
    result.agent_trace = trace
    return result


async def _gate_and_generate(
    question: str,
    hits: list,
    qvec: list[float],
    mode: str,
    coverage_queries: list[str] | None = None,
) -> AnswerResult:
    """三道闸门 + 生成。hybrid 与 agent 两条链路共用同一份实现。

    抽成独立函数是为了让"Agent 复用同一套闸门"成为代码事实,
    而不是一句口头承诺 —— 两条链路跑的是同一个函数,不存在实现漂移。

    Args:
        coverage_queries: 额外参与覆盖率计算的问句(Agent 模式传子问题)。
            只影响 coverage 这个信号,relevance 恒用原问题。
    """
    settings = get_settings()

    # ---- 闸门一:检索置信度 ----
    if not hits:
        return AnswerResult(
            answer="未在知识库中检索到相关内容,无法回答该问题。",
            confidence=0.0,
            refused=True,
            refuse_reason="no_retrieval",
            used_context=False,
        )

    coverage = _retriever.keyword_coverage(question, hits)
    if coverage_queries:
        coverage = max([coverage] + [_retriever.keyword_coverage(q, hits) for q in coverage_queries])
    # 查询向量直接传参,不用实例字段 —— 避免并发请求之间串味
    relevance = _retriever.relevance_score(question, hits, qvec)

    # ---- 闸门一:双信号判定 ----
    # 两个正交信号,任一认为"不相关"就拒答:
    #   ① coverage  关键词覆盖率 —— 查的词有没有在候选片段里出现
    #   ② relevance 语义相似度   —— 出现的主题和问的主题是不是一回事
    #
    # 实测(40 条评测集,真实 LLM 参与):
    #   拒答准确率 100%,幻觉率 0%,三档检索模式一致。
    #
    # 两个信号缺一不可:
    #   - 只看覆盖率:库外问题"手写一个从零实现 Transformer 的项目需要哪些步骤"
    #     覆盖率高达 0.469(知识库里确实有 Transformer),会被误放行
    #   - 只看语义相似度:纯关键词查询(错误码、API 名)场景失效,需要覆盖率兜底
    #
    # 阈值按检索模式分别标定(见 eval/calibrate_per_mode.py):
    # 不同策略的召回行为不同 —— hybrid 融合两路,召回更全但也更容易带进沾边片段,
    # 需要更严的 relevance 闸门;bm25 精确匹配强,coverage 闸门可以松一些。
    cov_t, rel_t = settings.thresholds_for(mode)
    coverage_too_low = coverage < cov_t
    relevance_too_low = relevance < rel_t

    # 记录下来供观测(Demo 展示「哪道闸门拦的、差多少」)。不参与判定。
    gate = GateInfo(
        mode=mode,
        coverage=coverage,
        coverage_threshold=cov_t,
        relevance=relevance,
        relevance_threshold=rel_t,
        passed=not (coverage_too_low or relevance_too_low),
    )

    if coverage_too_low or relevance_too_low:
        reasons = []
        if coverage_too_low:
            reasons.append(f"关键词覆盖率过低({coverage:.3f} < {cov_t})")
        if relevance_too_low:
            reasons.append(f"语义相关度过低({relevance:.3f} < {rel_t})")
        return AnswerResult(
            answer="检索到的内容与问题的相关度较低,无法给出可靠答案。",
            confidence=0.0,
            refused=True,
            refuse_reason="low_relevance(" + ";".join(reasons) + ")",
            used_context=False,
            gate=gate,
        )

    # ---- 生成 ----
    result = await generate_answer(question, hits)

    # ---- 闸门二:模型自评置信度 ----
    if not result.refused and result.confidence < 0.25:
        result.refused = True
        result.refuse_reason = "low_model_confidence"

    # ---- 闸门三:引用校验 ----
    # 模型引用的 chunk 必须真实存在且来自本次检索,否则是幻觉引用
    valid_ids = {c.id for c, _ in hits}
    result.citations = [c for c in result.citations if c.chunk_id in valid_ids]

    # 没有有效引用却给了具体答案 → 视为幻觉,降级为拒答
    if not result.refused and not result.citations and settings.require_citation:
        result.refused = True
        result.refuse_reason = "no_valid_citation"
        result.confidence = 0.0

    # 闸门信号在生成之后才挂上去,是因为后两道闸门(置信度 / 引用)也会改 refused,
    # 这里返回的是"实际生效"的那份判定,而不是生成前的那份。
    result.gate = gate
    return result
