"""检索层评测 —— 不依赖 LLM,只测"检索有没有找对"。

为什么需要这个?
- 端到端评测受 LLM 生成质量干扰,指标混在一起不好归因
- 检索层是 RAG 的地基:检索错了,后面生成再好也没用
- 没有 API Key 也能跑,适合快速迭代和对比不同向量后端

指标定义:
- recall_at_k: 正确片段是否出现在 top-k 里(检索召回能力)
- hit_rate    : top-1 是否就是正确片段(检索精度)
- mrr         : 平均倒数排名,第一个正确片段排第几(整体排序质量)
- refuse_acc  : 库外问题是否被正确拒答(检索层闸门能力)

每条评测样本需要标注 expected_chunk_ids(该问题应该在哪些片段里找到答案)。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.embeddings import embed_query
from app.pipeline import ensure_index_async, get_retriever

RETRIEVAL_EVAL_FILE = Path(__file__).resolve().parent / "retrieval_dataset.json"


async def eval_mode(mode: str, cases: list[dict], top_k: int = 5) -> dict:
    """在指定检索模式下评测。"""
    retriever = get_retriever()

    total = len(cases)
    recall_hits = 0
    top1_hits = 0
    reciprocal_sum = 0.0
    refuse_correct = 0
    refuse_total = 0

    details = []

    for case in cases:
        question = case["question"]
        expected = set(case.get("expected_chunk_ids", []))
        should_refuse = case.get("should_refuse", False)

        qvec = await embed_query(question)
        hits = retriever.search(question, qvec, top_k=top_k, mode=mode)
        retriever.set_query_vector(qvec)
        coverage = retriever.keyword_coverage(question, hits)
        relevance = retriever.relevance_score(question, hits)
        hit_ids = [c.id for c, _ in hits]

        if should_refuse:
            # 库外问题:看双信号闸门能否拦住(阈值按模式分别标定)
            settings = get_settings()
            cov_t, rel_t = settings.thresholds_for(mode)
            refused = coverage < cov_t or relevance < rel_t
            refuse_total += 1
            if refused:
                refuse_correct += 1
            details.append(
                {
                    "question": question,
                    "should_refuse": True,
                    "coverage": round(coverage, 4),
                    "relevance": round(relevance, 4),
                    "thresholds": {"coverage": cov_t, "relevance": rel_t},
                    "correctly_refused": refused,
                }
            )
            continue

        # 库内问题:看正确片段排第几
        rank = None
        for i, cid in enumerate(hit_ids, start=1):
            if cid in expected:
                rank = i
                break

        if rank is not None:
            recall_hits += 1
            reciprocal_sum += 1.0 / rank
        if rank == 1:
            top1_hits += 1

        details.append(
            {
                "question": question,
                "should_refuse": False,
                "expected_ids": list(expected),
                "hit_ids": hit_ids,
                "rank": rank,
            }
        )

    answerable = total - refuse_total
    return {
        "mode": mode,
        "total": total,
        "answerable": answerable,
        "recall_at_k": round(recall_hits / max(answerable, 1), 3),
        "hit_rate_top1": round(top1_hits / max(answerable, 1), 3),
        "mrr": round(reciprocal_sum / max(answerable, 1), 3),
        "refuse_acc": round(refuse_correct / max(refuse_total, 1), 3),
        "details": details,
    }


def print_table(summaries: list[dict]) -> None:
    print(f"\n{'=' * 70}")
    print("检索层评测(不依赖 LLM)")
    print(f"{'=' * 70}")
    print(
        f"{'模式':<10}{'Recall@5':<12}{'HitRate@1':<13}{'MRR':<10}{'拒答准确率':<14}"
    )
    for s in summaries:
        print(
            f"{s['mode']:<10}{s['recall_at_k']:<12.1%}{s['hit_rate_top1']:<13.1%}"
            f"{s['mrr']:<10.3f}{s['refuse_acc']:<14.1%}"
        )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", default="hybrid", choices=["vector", "bm25", "hybrid"]
    )
    parser.add_argument("--compare", action="store_true", help="对比三种检索模式")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default="eval/retrieval_results.json")
    args = parser.parse_args()

    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    settings = get_settings()
    print(f"向量后端:{settings.embedding_backend} | 模型:{settings.embedding_model}")

    if not RETRIEVAL_EVAL_FILE.exists():
        print(f"找不到检索评测集:{RETRIEVAL_EVAL_FILE}")
        print("先运行 python -m eval.build_retrieval_dataset 自动生成")
        return

    cases = json.loads(RETRIEVAL_EVAL_FILE.read_text(encoding="utf-8"))

    modes = ["vector", "bm25", "hybrid"] if args.compare else [args.mode]
    summaries = []
    all_details = {}

    for mode in modes:
        print(f"\n>>> 评测检索模式:{mode}")
        result = await eval_mode(mode, cases, top_k=args.top_k)
        summaries.append(result)
        all_details[mode] = result.pop("details")

    print_table(summaries)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"summary": summaries, "details": all_details}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
