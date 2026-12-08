"""评测脚本:跑评测集,输出指标。

用法:
    python -m eval.run_eval                      # 用默认评测集
    python -m eval.run_eval --mode vector        # 对照实验:纯向量
    python -m eval.run_eval --mode bm25          # 对照实验:纯 BM25
    python -m eval.run_eval --mode hybrid        # 完整方案
    python -m eval.run_eval --compare            # 一口气跑三种模式做对比

指标定义:
- keyword_accuracy 答案命中率:答案包含全部预期关键词的比例
- refusal_accuracy 拒答准确率:该拒答的拒对了 + 不该拒答的答对了
- citation_coverage 引用覆盖率:有引用的答案占比
- hallucination_rate 幻觉率:该拒答却编造了答案的比例(越低越好)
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
                confidence=result.confidence,
                citations_count=len(result.citations),
            )
        )
        print(f"  [{i}/{len(cases)}] {'✓' if keyword_hit else '✗'} {case.question[:40]}")

    n = max(len(results), 1)
    answerable = [r for r in results if not r.should_refuse]
    refuseable = [r for r in results if r.should_refuse]

    summary = {
        "mode": mode,
        "total": len(results),
        "keyword_accuracy": round(sum(1 for r in answerable if r.keyword_hit) / max(len(answerable), 1), 3),
        "refusal_accuracy": round(sum(1 for r in refuseable if r.correctly_refused) / max(len(refuseable), 1), 3),
        "citation_coverage": round(sum(1 for r in results if r.citations_count > 0) / n, 3),
        "hallucination_rate": round(
            sum(1 for r in refuseable if not r.correctly_refused) / max(len(refuseable), 1), 3
        ),
    }
    return results, summary


def print_summary(summary: dict) -> None:
    print(f"\n{'=' * 46}")
    print(f"检索模式:{summary['mode']}")
    print(f"{'=' * 46}")
    print(f"样本数        : {summary['total']}")
    print(f"答案命中率    : {summary['keyword_accuracy']:.1%}")
    print(f"拒答准确率    : {summary['refusal_accuracy']:.1%}")
    print(f"引用覆盖率    : {summary['citation_coverage']:.1%}")
    print(f"幻觉率        : {summary['hallucination_rate']:.1%}  (越低越好)")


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
            print_summary(summary)

        print(f"\n{'=' * 62}")
        print("三种检索方式对比(这是你的消融实验数据)")
        print(f"{'=' * 62}")
        print(f"{'模式':<12}{'答案命中率':<14}{'拒答准确率':<14}{'引用覆盖率':<14}{'幻觉率':<10}")
        for s in summaries:
            print(
                f"{s['mode']:<12}{s['keyword_accuracy']:<14.1%}"
                f"{s['refusal_accuracy']:<14.1%}{s['citation_coverage']:<14.1%}"
                f"{s['hallucination_rate']:<10.1%}"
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
        print_summary(summary)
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
