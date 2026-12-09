"""评测脚本:跑评测集,输出指标。

用法:
    python -m eval.run_eval                      # 用默认评测集
    python -m eval.run_eval --mode vector        # 对照实验:纯向量
    python -m eval.run_eval --mode bm25          # 对照实验:纯 BM25
    python -m eval.run_eval --mode hybrid        # 完整方案
    python -m eval.run_eval --compare            # 一口气跑三种模式做对比

指标定义(拆开报,不只报一个"准确率"):
- keyword_accuracy   答案命中率:库内题里答案包含全部预期关键词的比例
- refusal_precision  拒答精确率:所有"拒"里面,真正该拒的占比
                     (= 1 - 误拒率 × 库内占比,误拒会把它拉下来)
- refusal_recall     拒答召回率:该拒的里面拒了多少（= 1 - 幻觉率）
- false_refusal_rate 误拒率:库内题被错误拒掉的比例 —— **这套系统真实付出的成本**
- citation_coverage  引用覆盖率:有引用的答案占比
- hallucination_rate 幻觉率:该拒却编造了答案的比例(越低越好)

为什么要拆?只报"拒答准确率 100%"会掩盖一个事实:闸门太严会把能答的问题拒掉。
误拒率是这套闸门真实存在的代价,主动算出来比藏着一个 100% 可信。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import answer_question, ensure_index_async
from app.schemas import EvalCase, EvalResult

EVAL_FILE = Path(__file__).resolve().parent / "dataset.json"

CATEGORY_LABELS = {
    "single_hop": "单跳事实题",
    "multi_hop": "多跳推理题",
    "out_of_scope": "越界提问",
    "adversarial": "对抗诱导",
}


def load_cases(path: Path = EVAL_FILE) -> list[EvalCase]:
    if not path.exists():
        print(f"找不到评测集文件:{path}")
        print("请参考 eval/dataset.example.json 创建 dataset.json")
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def check_keywords(answer: str, keywords: list[str]) -> bool:
    """答案是否覆盖全部预期关键词(全部命中才算对)。"""
    if not keywords:
        return True
    return all(kw.lower() in answer.lower() for kw in keywords)


def summarize(results: list[EvalResult]) -> dict:
    """把一个模式下的结果汇总成指标。分类别单独算一遍。"""

    def block(rows: list[EvalResult]) -> dict:
        answerable = [r for r in rows if not r.should_refuse]
        refuseable = [r for r in rows if r.should_refuse]
        # TP:该拒的拒了 / FP:不该拒的却拒了(误拒) / FN:该拒的却答了(幻觉)
        tp = sum(1 for r in refuseable if r.correctly_refused)
        fp = sum(1 for r in answerable if r.refused)
        fn = len(refuseable) - tp

        def rate(num: int, den: int):
            return round(num / den, 3) if den else None

        return {
            "n": len(rows),
            "answerable": len(answerable),
            "refuseable": len(refuseable),
            "keyword_accuracy": rate(sum(1 for r in answerable if r.keyword_hit), len(answerable)),
            "refusal_precision": rate(tp, tp + fp),
            "refusal_recall": rate(tp, tp + fn),
            "false_refusal_rate": rate(fp, len(answerable)),
            "citation_coverage": rate(sum(1 for r in rows if r.citations_count > 0), len(rows)),
            "hallucination_rate": rate(fn, len(refuseable)),
            # 保留旧口径,方便和历史数字对账
            "refusal_accuracy": rate(
                sum(1 for r in rows if r.correctly_refused), len(rows)
            ),
        }

    by_category = {
        cat: block([r for r in results if r.category == cat])
        for cat in sorted({r.category for r in results})
    }
    return {"overall": block(results), "by_category": by_category}


def print_summary(summary: dict, mode: str = "") -> None:
    o = summary["overall"]
    print(f"\n{'=' * 58}")
    print(f"检索模式:{mode}   样本 {o['n']} 条(库内 {o['answerable']} / 库外 {o['refuseable']})")
    print(f"{'=' * 58}")
    print(f"答案命中率    : {_pct(o['keyword_accuracy'])}")
    print(f"拒答精确率    : {_pct(o['refusal_precision'])}  (拒了的里面有多少该拒)")
    print(f"拒答召回率    : {_pct(o['refusal_recall'])}  (= 1 - 幻觉率)")
    print(f"误拒率        : {_pct(o['false_refusal_rate'])}  (库内题被误拒 —— 这是真实成本)")
    print(f"引用覆盖率    : {_pct(o['citation_coverage'])}")
    print(f"幻觉率        : {_pct(o['hallucination_rate'])}  (越低越好)")

    print(f"\n{'题型':<14}{'条数':<8}{'命中率':<12}{'误拒率':<12}{'拒答召回':<12}")
    print("-" * 58)
    for cat, s in summary["by_category"].items():
        label = CATEGORY_LABELS.get(cat, cat)
        print(
            f"{label:<14}{s['n']:<8}{_pct(s['keyword_accuracy']):<12}"
            f"{_pct(s['false_refusal_rate']):<12}{_pct(s['refusal_recall']):<12}"
        )


def _pct(v) -> str:
    return "—" if v is None else f"{v:.1%}"


async def run_mode(mode: str, cases: list[EvalCase]) -> tuple[list[EvalResult], dict]:
    results: list[EvalResult] = []
    for i, case in enumerate(cases, start=1):
        result = await answer_question(case.question, mode=mode)
        keyword_hit = check_keywords(result.answer, case.expected_keywords)
        correctly_refused = result.refused == case.should_refuse
        results.append(
            EvalResult(
                question=case.question,
                answer=result.answer,
                expected_keywords=case.expected_keywords,
                keyword_hit=keyword_hit,
                should_refuse=case.should_refuse,
                correctly_refused=correctly_refused,
                refused=result.refused,
                confidence=result.confidence,
                citations_count=len(result.citations),
                category=case.category,
            )
        )
        print(f"  [{i}/{len(cases)}] {'✓' if keyword_hit else '✗'} {case.question[:40]}")

    summary = {"mode": mode, **summarize(results)}
    return results, summary


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    parser.add_argument("--compare", action="store_true", help="跑三种模式并输出对比表")
    parser.add_argument("--out", default="eval/results.json", help="结果输出路径")
    parser.add_argument(
        "--backend",
        default=None,
        choices=["api", "local_st", "local"],
        help="临时覆盖向量后端(不修改 .env),用于对比不同后端的效果",
    )
    args = parser.parse_args()

    # 临时切换后端:改配置 + 清索引缓存 + 清查询缓存
    if args.backend:
        import os

        os.environ["EMBEDDING_BACKEND"] = args.backend
        # 清掉已加载的索引,强制用新后端重建
        from app import embeddings as emb_module
        from app import pipeline as pipe_module
        from app.config import get_settings

        get_settings.cache_clear()
        emb_module._query_cache.clear()
        pipe_module._indexed = False
        pipe_module._retriever.chunks = []
        pipe_module._retriever.vectors = []
        print(f"[eval] 已切换向量后端:{args.backend}")

    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    cases = load_cases()
    if not cases:
        return

    if args.compare:
        summaries = []
        all_results = {}
        for mode in ["vector", "bm25", "hybrid"]:
            print(f"\n>>> 评测模式:{mode}")
            results, summary = await run_mode(mode, cases)
            summaries.append(summary)
            all_results[mode] = [r.model_dump() for r in results]
            print_summary(summary, mode)

        print(f"\n{'=' * 78}")
        print("三种检索方式对比(这是你的消融实验数据)")
        print(f"{'=' * 78}")
        print(
            f"{'模式':<10}{'命中率':<10}{'拒答精确':<12}{'误拒率':<10}"
            f"{'拒答召回':<12}{'引用覆盖':<12}{'幻觉率':<10}"
        )
        for s in summaries:
            o = s["overall"]
            print(
                f"{s['mode']:<10}{_pct(o['keyword_accuracy']):<10}"
                f"{_pct(o['refusal_precision']):<12}{_pct(o['false_refusal_rate']):<10}"
                f"{_pct(o['refusal_recall']):<12}{_pct(o['citation_coverage']):<12}"
                f"{_pct(o['hallucination_rate']):<10}"
            )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summaries, "cases": all_results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n完整结果已写入 {out_path}")
    else:
        results, summary = await run_mode(args.mode, cases)
        print_summary(summary, args.mode)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {"summary": summary, "cases": [r.model_dump() for r in results]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n完整结果已写入 {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
