"""闸门阈值标定:自动寻找 coverage + relevance 双信号的最优阈值组合。

为什么需要这个?
阈值不能拍脑袋。不同向量后端、不同文档、���同切分策略,合适的阈值都不同。
拍脑袋定的阈值会导致两种失败:
- 太松 → 库外问题被放行,幻觉率上升
- 太严 → 库内问题被误拒,答案命中率下降

这个脚本遍历阈值网格,输出每个组合下的指标,并给出推荐值。
这本身就是很好的工程实践素材 —— 面试时可以说"阈值是我用评测集标定出来的,
不是拍的"。

用法:
    python -m eval.calibrate_thresholds
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embeddings import embed_query
from app.pipeline import ensure_index_async, get_retriever

EVAL_FILE = Path(__file__).resolve().parent / "retrieval_dataset.json"

# 阈值搜索网格
COVERAGE_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
RELEVANCE_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


async def collect_signals(cases: list[dict], mode: str = "hybrid") -> list[dict]:
    """预采集每个问题的 (coverage, relevance, is_answerable) 三元组。

    先算好信号再遍历阈值,避免对每个阈值组合重复做检索 —— 这是关键的效率优化。
    """
    retriever = get_retriever()
    rows = []

    for case in cases:
        question = case["question"]
        qvec = await embed_query(question)
        hits = retriever.search(question, qvec, top_k=5, mode=mode)
        retriever.set_query_vector(qvec)
        coverage = retriever.keyword_coverage(question, hits)
        relevance = retriever.relevance_score(question, hits)
        rows.append(
            {
                "coverage": coverage,
                "relevance": relevance,
                "answerable": not case.get("should_refuse", False),
            }
        )
    return rows


def evaluate(rows: list[dict], cov_t: float, rel_t: float) -> dict:
    """给定阈值组合,计算分类指标。"""
    tp = fp = tn = fn = 0

    for r in rows:
        refused = (r["coverage"] < cov_t) or (r["relevance"] < rel_t)
        if r["answerable"] and not refused:
            tp += 1  # 库内问题放行(正确)
        elif r["answerable"] and refused:
            fn += 1  # 库内问题误拒(错误)
        elif not r["answerable"] and refused:
            tn += 1  # 库外问题拒答(正确)
        else:
            fp += 1  # 库外问题放行(危险)

    total = max(len(rows), 1)
    answerable = tp + fn
    refuseable = tn + fp

    return {
        "coverage_threshold": cov_t,
        "relevance_threshold": rel_t,
        # 库内问题的放行率 —— 越高越好(误拒会伤害用户体验)
        "answer_pass_rate": round(tp / max(answerable, 1), 3),
        # 库外问题的拒答率 —— 越高越好(放行意味着幻觉风险)
        "refuse_rate": round(tn / max(refuseable, 1), 3),
        # 平衡指标:两项的调和平均,最大化它
        "f1": round(
            2
            * (tp / max(answerable, 1))
            * (tn / max(refuseable, 1))
            / max((tp / max(answerable, 1)) + (tn / max(refuseable, 1)), 1e-9),
            3,
        ),
        "mis_answer_rate": round(fn / max(answerable, 1), 3),
        "hallucination_rate": round(fp / max(refuseable, 1), 3),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


async def main() -> None:
    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    if not EVAL_FILE.exists():
        print(f"找不到检索评测集:{EVAL_FILE}")
        print("先运行 python -m eval.build_retrieval_dataset")
        return

    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    print(f"评测样本:{len(cases)} 条,开始采集信号...")

    rows = await collect_signals(cases)
    print("信号采集完成,遍历阈值网格...\n")

    results = []
    for cov_t in COVERAGE_GRID:
        for rel_t in RELEVANCE_GRID:
            results.append(evaluate(rows, cov_t, rel_t))

    # 按 f1 排序
    results.sort(key=lambda r: r["f1"], reverse=True)

    print(f"{'=' * 88}")
    print("阈值标定结果(按 F1 排序,前 12 组)")
    print(f"{'=' * 88}")
    print(
        f"{'cov阈值':<10}{'rel阈值':<10}{'F1':<9}{'库内放行':<12}"
        f"{'库外拒答':<12}{'误拒率':<10}{'幻觉率':<10}"
    )
    for r in results[:12]:
        print(
            f"{r['coverage_threshold']:<10.2f}{r['relevance_threshold']:<10.2f}"
            f"{r['f1']:<9.3f}{r['answer_pass_rate']:<12.1%}{r['refuse_rate']:<12.1%}"
            f"{r['mis_answer_rate']:<10.1%}{r['hallucination_rate']:<10.1%}"
        )

    best = results[0]
    print(f"\n推荐阈值:COVERAGE_THRESHOLD={best['coverage_threshold']}")
    print(f"          RELEVANCE_THRESHOLD={best['relevance_threshold']}")
    print(
        f"预期效果:库内问题放行率 {best['answer_pass_rate']:.1%},"
        f"库外问题拒答率 {best['refuse_rate']:.1%},"
        f"幻觉率 {best['hallucination_rate']:.1%}"
    )

    # 找出"零幻觉"的阈值组合(如果有)
    zero_halluc = [r for r in results if r["hallucination_rate"] == 0.0]
    if zero_halluc:
        b = max(zero_halluc, key=lambda r: r["answer_pass_rate"])
        print(
            f"\n若优先保证零幻觉:cov={b['coverage_threshold']:.2f}, "
            f"rel={b['relevance_threshold']:.2f} → "
            f"库内放行率 {b['answer_pass_rate']:.1%},幻觉率 0%"
        )

    out = Path(__file__).resolve().parent / "threshold_calibration.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
