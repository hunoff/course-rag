"""按检索模式分别标定闸门阈值。

为什么要分模式标定?
实测发现不同检索策略的召回行为差异很大:
- bm25  精确匹配强,召回来的片段基本都是真的相关 → 闸门可以松
- vector 语义泛化,容易召回"主题沾边"的片段 → 闸门需要严
- hybrid 融合两路,召回最全(Recall@5 最高)但也最容易带进噪音 → 闸门需要最严

用一个全局阈值,必然有一档策略表现差。所以按模式分别标定。

用法:
    python -m eval.calibrate_per_mode
输出会打印推荐的每模式阈值,以及可直接写进 .env 的配置片段。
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

COVERAGE_GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]
RELEVANCE_GRID = [0.50, 0.52, 0.54, 0.55, 0.56, 0.58, 0.60, 0.62, 0.65]


async def collect(cases: list[dict], mode: str) -> list[dict]:
    retriever = get_retriever()
    rows = []
    for case in cases:
        q = case["question"]
        v = await embed_query(q)
        hits = retriever.search(q, v, top_k=5, mode=mode)
        retriever.set_query_vector(v)
        rows.append(
            {
                "coverage": retriever.keyword_coverage(q, hits),
                "relevance": retriever.relevance_score(q, hits),
                "answerable": not case.get("should_refuse", False),
            }
        )
    return rows


def score(rows: list[dict], cov_t: float, rel_t: float) -> dict:
    tp = fn = tn = fp = 0
    for r in rows:
        refused = (r["coverage"] < cov_t) or (r["relevance"] < rel_t)
        if r["answerable"]:
            if refused:
                fn += 1
            else:
                tp += 1
        else:
            if refused:
                tn += 1
            else:
                fp += 1

    ans = max(tp + fn, 1)
    ref = max(tn + fp, 1)
    pass_rate = tp / ans
    refuse_rate = tn / ref
    denom = pass_rate + refuse_rate
    return {
        "coverage_threshold": cov_t,
        "relevance_threshold": rel_t,
        "answer_pass_rate": round(pass_rate, 3),
        "refuse_rate": round(refuse_rate, 3),
        "f1": round(2 * pass_rate * refuse_rate / denom, 3) if denom else 0.0,
        "hallucination_rate": round(fp / ref, 3),
        "mis_answer_rate": round(fn / ans, 3),
    }


async def main() -> None:
    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return
    if not EVAL_FILE.exists():
        print(f"找不到检索评测集:{EVAL_FILE}")
        return

    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    best_by_mode: dict[str, dict] = {}

    for mode in ["vector", "bm25", "hybrid"]:
        rows = await collect(cases, mode)
        results = [score(rows, c, r) for c in COVERAGE_GRID for r in RELEVANCE_GRID]

        # 选阈值策略:在「幻觉率为 0」的组合中,优先选库内放行率最高的。
        #
        # 为什么不直接按 F1 最高选?
        # F1 会掩盖误拒的代价差异。实测 hybrid 的 F1 最优组合放行率只有 91.2%
        # (误拒 3 道库内题),而 bm25 是 97.1%。但 F1 上 bm25 反而更低。
        #
        # 业务上的不对称性:
        #   误拒库内问题 → 用户得不到答案,直接损失可用性,后续闸门也救不回来
        #   放过库外问题 → 后面还有生成层闸门(模型自评置信度 + 引用真实性校验),
        #                   大概率会被拦下;即使漏了,幻觉率指标会暴露出来
        # 所以检索层的正确姿态是「宁可放行,交给后续闸门判」。
        zero_halluc = [r for r in results if r["hallucination_rate"] == 0.0]
        if zero_halluc:
            best = max(zero_halluc, key=lambda r: (r["answer_pass_rate"], r["f1"]))
        else:
            # 没有零幻觉组合时,退而求其次选 F1 最高
            best = max(results, key=lambda r: r["f1"])

        best_by_mode[mode] = best

        print(f"\n=== {mode} ===")
        print(
            f"  推荐 cov={best['coverage_threshold']:.2f} rel={best['relevance_threshold']:.2f} "
            f"| 库内放行 {best['answer_pass_rate']:.1%} "
            f"| 库外拒答 {best['refuse_rate']:.1%} | 幻觉率 {best['hallucination_rate']:.1%} "
            f"| 误拒率 {best['mis_answer_rate']:.1%}"
        )

        # 顺带打印:如果放宽覆盖率阈值,库内放行率能到多少
        loosest = max(
            [r for r in results if r["hallucination_rate"] == 0.0] or results,
            key=lambda r: r["answer_pass_rate"],
        )
        if loosest["coverage_threshold"] != best["coverage_threshold"]:
            print(
                f"  (若放宽到 cov={loosest['coverage_threshold']:.2f}/"
                f"rel={loosest['relevance_threshold']:.2f} → "
                f"放行率 {loosest['answer_pass_rate']:.1%},"
                f"幻觉率 {loosest['hallucination_rate']:.1%})"
            )

    print("\n" + "=" * 70)
    print("可直接写入 .env 的配置:")
    print("=" * 70)
    for mode, b in best_by_mode.items():
        print(
            f"THRESHOLD_{mode.upper()}_COVERAGE={b['coverage_threshold']:.2f}\n"
            f"THRESHOLD_{mode.upper()}_RELEVANCE={b['relevance_threshold']:.2f}"
        )

    out = Path(__file__).resolve().parent / "per_mode_thresholds.json"
    out.write_text(json.dumps(best_by_mode, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
