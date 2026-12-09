"""检索层评测 —— 不依赖 LLM,只测"检索有没有找对"。

为什么需要这个?
- 端到端评测受 LLM 生成质量干扰,指标混在一起不好归因
- 检索层是 RAG 的地基:检索错了,后面生成再好也没用
- **不消耗 LLM 额度**,所以可以跑很大的样本量(扩到 200+ 条成本几乎不变)

指标定义:
- recall_at_k: 正确片段是否出现在 top-k 里(检索召回能力)
- hit_rate    : top-1 是否就是正确片段(检索精度)
- mrr         : 平均倒数排名,第一个正确片段排第几(整体排序质量)
- refuse_acc  : 库外问题是否被正确拒答(检索层闸门能力)

**按类别分开报**是这次升级的重点:
整体一个数字会被大类稀释 —— 章节标题题天然容易(问题里就有章节名),
正文细节题才是真实提问形态。只报整体等于拿容易的题给难题目抬轿。

每条样本需要 expected_chunk_ids(该问题应该在哪些片段里找到答案),
以及可选的 category / self_check(见 build_retrieval_dataset_v2.py)。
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

EVAL_DIR = Path(__file__).resolve().parent
# 优先用扩充版;没有就回退到原来的 40 条
DEFAULT_FILES = [EVAL_DIR / "retrieval_dataset_v2.json", EVAL_DIR / "retrieval_dataset.json"]

CATEGORY_LABELS = {
    "section_title": "章节标题题",
    "content_detail": "正文细节题",
    "original": "原有库内题",
    "out_of_scope": "库外题",
    "unknown": "未分类",
}


def pick_dataset(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for p in DEFAULT_FILES:
        if p.exists():
            return p
    return None


async def eval_case(case: dict, mode: str, top_k: int) -> dict:
    """跑一条样本,返回该条的结果(聚合留给 _aggregate)。"""
    retriever = get_retriever()
    question = case["question"]
    expected = set(case.get("expected_chunk_ids", []))
    should_refuse = case.get("should_refuse", False)

    qvec = await embed_query(question)
    hits = retriever.search(question, qvec, top_k=top_k, mode=mode)
    hit_ids = [c.id for c, _ in hits]

    row = {
        "question": question,
        "category": case.get("category", "unknown"),
        "self_check": case.get("self_check"),
        "should_refuse": should_refuse,
    }

    if should_refuse:
        coverage = retriever.keyword_coverage(question, hits)
        relevance = retriever.relevance_score(question, hits, qvec)
        cov_t, rel_t = get_settings().thresholds_for(mode)
        row.update(
            {
                "coverage": round(coverage, 4),
                "relevance": round(relevance, 4),
                "correctly_refused": coverage < cov_t or relevance < rel_t,
            }
        )
        return row

    rank = next((i for i, cid in enumerate(hit_ids, start=1) if cid in expected), None)
    row.update({"expected_ids": list(expected), "rank": rank, "hit_ids": hit_ids})
    return row


def _aggregate(rows: list[dict]) -> dict:
    answerable = [r for r in rows if not r["should_refuse"]]
    refuseable = [r for r in rows if r["should_refuse"]]

    def rate(num: int, den: int):
        return round(num / den, 3) if den else None

    hits = [r for r in answerable if r.get("rank") is not None]
    top1 = [r for r in answerable if r.get("rank") == 1]
    rr = sum(1.0 / r["rank"] for r in hits)
    refused = [r for r in refuseable if r.get("correctly_refused")]

    return {
        "n": len(rows),
        "answerable": len(answerable),
        "refuseable": len(refuseable),
        "recall_at_k": rate(len(hits), len(answerable)),
        "hit_rate_top1": rate(len(top1), len(answerable)),
        "mrr": round(rr / len(answerable), 3) if answerable else None,
        "refuse_acc": rate(len(refused), len(refuseable)),
    }


async def eval_mode(mode: str, cases: list[dict], top_k: int = 5) -> dict:
    rows = [await eval_case(c, mode, top_k) for c in cases]

    by_category: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        by_category[cat] = _aggregate([r for r in rows if r["category"] == cat])

    # 自检不通过的样本单独算一份,用来判断标注质量有没有拖累指标
    unchecked = [r for r in rows if r.get("self_check") is False]

    return {
        "mode": mode,
        "top_k": top_k,
        "overall": _aggregate(rows),
        "by_category": by_category,
        "unchecked": {"n": len(unchecked), **(_aggregate(unchecked) if unchecked else {})},
        "details": rows,
    }


def print_report(result: dict) -> None:
    o = result["overall"]
    print(f"\n{'=' * 74}")
    print(f"检索层评测(不依赖 LLM)| 模式 {result['mode']} | top-{result['top_k']}")
    print(f"{'=' * 74}")
    print(f"样本 {o['n']} 条(库内 {o['answerable']} / 库外 {o['refuseable']})")
    print(
        f"整体:Recall@{result['top_k']} "
        f"{_fmt(o['recall_at_k'])} | HitRate@1 {_fmt(o['hit_rate_top1'])} "
        f"| MRR {o['mrr']} | 拒答准确率 {_fmt(o['refuse_acc'])}"
    )

    rk = f"Recall@{result['top_k']}"
    print(f"\n{'类别':<16}{'条数':<8}{rk:<12}{'HitRate@1':<12}{'MRR':<8}")
    print("-" * 60)
    for cat, s in result["by_category"].items():
        label = CATEGORY_LABELS.get(cat, cat)
        print(
            f"{label:<16}{s['n']:<8}{_fmt(s['recall_at_k']):<12}"
            f"{_fmt(s['hit_rate_top1']):<12}{s['mrr']}"
        )

    un = result["unchecked"]
    if un["n"]:
        print(
            f"\n标注自检未通过 {un['n']} 条(top-10 找不到期望片段):"
            f" Recall@{result['top_k']} {_fmt(un.get('recall_at_k'))}"
        )
        print("  这批样本要么标注错了、要么题目与原文偏离太远,看整体指标时要心里有数")


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.1%}"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    parser.add_argument("--compare", action="store_true", help="对比三种检索模式")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--dataset", default=None, help="指定评测集文件,默认自动选扩充版")
    parser.add_argument(
        "--drop-unchecked",
        action="store_true",
        help="剔除标注自检未通过的样本(排除标注错误对指标的干扰)",
    )
    parser.add_argument("--out", default="eval/retrieval_results.json")
    args = parser.parse_args()

    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    dataset = pick_dataset(args.dataset)
    if dataset is None:
        print("找不到检索评测集。先运行 python -m eval.build_retrieval_dataset_v2 生成")
        return

    settings = get_settings()
    print(f"向量后端:{settings.embedding_backend} | 模型:{settings.embedding_model}")
    print(f"评测集:{dataset.name}")

    cases = json.loads(dataset.read_text(encoding="utf-8"))
    if args.drop_unchecked:
        before = len(cases)
        cases = [c for c in cases if c.get("self_check") is not False]
        print(f"已剔除自检未通过样本 {before - len(cases)} 条")

    modes = ["vector", "bm25", "hybrid"] if args.compare else [args.mode]
    results = []
    all_details = {}

    for mode in modes:
        print(f"\n>>> 评测检索模式:{mode}")
        result = await eval_mode(mode, cases, top_k=args.top_k)
        results.append({k: v for k, v in result.items() if k != "details"})
        all_details[mode] = result["details"]
        print_report(result)

    if len(results) > 1:
        print(f"\n{'=' * 74}")
        print("三模式对比(整体)")
        print(f"{'=' * 74}")
        header = f"{'模式':<10}{'Recall@5':<12}{'HitRate@1':<12}{'MRR':<10}{'拒答准确率':<12}"
        print(header)
        for r in results:
            o = r["overall"]
            print(
                f"{r['mode']:<10}{_fmt(o['recall_at_k']):<12}"
                f"{_fmt(o['hit_rate_top1']):<12}{o['mrr']:<10}{_fmt(o['refuse_acc']):<12}"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"dataset": dataset.name, "summary": results, "details": all_details},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
