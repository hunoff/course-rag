"""模型选型对比:同一套评测集,换模型(和思考模式)跑一遍。

为什么这件事值得做?
"熟悉模型选型"这句话谁都会写,但被问"你怎么选的"时,答"大家都说 flash 够用"
和答"我实测过三组,pro 多花 2.4 倍 token 只换来 2 个点的命中率"是两个层级。

对比维度:
- 效果:答案命中率 / 拒答精确率 / 误拒率 / 幻觉率
- 成本:平均输出 token(含推理链)—— 成本与 completion token 基本线性,
        所以不编"每次多少钱"(价目会变),只报硬数据
- 延迟:平均 / P95

对照组设计:
1. flash + 思考(默认)
2. flash + 非思考 —— 关掉推理链,看省下的 token 值不值
3. pro + 思考 —— 上位模型,看边际收益有多少

用法:
    python -m eval.run_model_compare              # 全量 3 组(约 15 分钟)
    python -m eval.run_model_compare --limit 5    # 先验证链路
    python -m eval.run_model_compare --only flash # 只跑某一组
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm as llm_module
from app.config import get_settings
from app.pipeline import answer_question, ensure_index_async
from eval.run_eval import EVAL_FILE, check_keywords, load_cases, summarize

OUT_FILE = Path(__file__).resolve().parent / "model_compare_results.json"

# (标签, 环境变量覆盖)。为什么用环境变量而不是直接改 Settings?
# 因为 Settings 是 lru_cache 的单例,重建它比"改一个全局"更不容易留下脏状态。
PROFILES = [
    ("deepseek-flash", "思考", {"LLM_MODEL": "deepseek-v4-flash", "LLM_THINKING": "auto"}),
    ("deepseek-flash", "非思考", {"LLM_MODEL": "deepseek-v4-flash", "LLM_THINKING": "disabled"}),
    ("deepseek-v4-pro", "思考", {"LLM_MODEL": "deepseek-v4-pro", "LLM_THINKING": "auto"}),
]


def apply_profile(env: dict) -> None:
    os.environ.update(env)
    get_settings.cache_clear()  # 让下一次 get_settings() 重新读环境变量


async def run_profile(label: str, thinking: str, env: dict, cases: list) -> dict:
    apply_profile(env)
    s = get_settings()
    print(f"\n>>> {label} · {thinking}  (model={s.llm_model}, thinking={s.llm_thinking})")

    llm_module.reset_usage()
    latencies: list[float] = []
    rows = []

    for i, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        result = await answer_question(case.question, mode="hybrid")
        elapsed = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed)

        keyword_hit = check_keywords(result.answer, case.expected_keywords)
        rows.append(
            {
                "question": case.question,
                "category": case.category,
                "keyword_hit": keyword_hit,
                "refused": result.refused,
                "should_refuse": case.should_refuse,
                "correctly_refused": result.refused == case.should_refuse,
                "citations": len(result.citations),
                "elapsed_ms": round(elapsed, 1),
            }
        )
        print(f"  [{i}/{len(cases)}] {'✓' if keyword_hit else '✗'} {elapsed:7.0f}ms  {case.question[:32]}")

    usage = llm_module.usage_snapshot()
    # 复用端到端评测的指标口径,避免两套算法对不上
    from app.schemas import EvalResult

    eval_rows = [
        EvalResult(
            question=r["question"],
            answer="",
            expected_keywords=[],
            keyword_hit=r["keyword_hit"],
            should_refuse=r["should_refuse"],
            correctly_refused=r["correctly_refused"],
            refused=r["refused"],
            confidence=1.0,
            citations_count=r["citations"],
            category=r["category"],
        )
        for r in rows
    ]
    metrics = summarize(eval_rows)["overall"]

    return {
        "label": label,
        "thinking": thinking,
        "model": s.llm_model,
        "metrics": metrics,
        "usage": usage,
        "avg_ms": round(statistics.mean(latencies), 1) if latencies else 0,
        "p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0, 1),
        "rows": rows,
    }


def print_table(results: list[dict]) -> None:
    base_tokens = next((r["usage"]["completion_tokens"] for r in results if r["usage"]["calls"]), 1) or 1
    width = 15
    print(f"\n{'=' * (18 + width * len(results))}")
    print("模型选型对比(同一 40 条评测集 / 同一检索链路 / 同一闸门)")
    print(f"{'=' * (18 + width * len(results))}")
    heads = [f"{r['label']}\n{r['thinking']}" for r in results]
    print(f"{'指标':<18}" + "".join(f"{h.splitlines()[0][:13]:<{width}}" for h in heads))
    print(f"{'':<18}" + "".join(f"{h.splitlines()[1]:<{width}}" for h in heads))
    print("-" * (18 + width * len(results)))

    def cell(v, kind):
        if v is None:
            return "—"
        if kind == "pct":
            return f"{v:.1%}"
        if kind == "ms":
            return f"{v:.0f}"
        if kind == "num":
            return f"{v:.0f}"
        if kind == "x":
            return f"{v:.2f}x"
        return f"{v:.3f}"

    rows = [
        ("答案命中率", lambda r: r["metrics"]["keyword_accuracy"], "pct"),
        ("拒答精确率", lambda r: r["metrics"]["refusal_precision"], "pct"),
        ("误拒率", lambda r: r["metrics"]["false_refusal_rate"], "pct"),
        ("幻觉率", lambda r: r["metrics"]["hallucination_rate"], "pct"),
        ("平均延迟", lambda r: r["avg_ms"], "ms"),
        ("P95 延迟", lambda r: r["p95_ms"], "ms"),
        ("总调用次数", lambda r: r["usage"]["calls"], "num"),
        ("平均输出 token", lambda r: round(r["usage"]["completion_tokens"] / max(r["usage"]["calls"], 1)), "num"),
        ("其中推理 token", lambda r: round(r["usage"]["reasoning_tokens"] / max(r["usage"]["calls"], 1)), "num"),
        ("相对输出成本", lambda r: round(r["usage"]["completion_tokens"] / base_tokens, 2), "x"),
    ]
    for name, fn, kind in rows:
        print(f"{name:<18}" + "".join(f"{cell(fn(r), kind):<{width}}" for r in results))

    print(
        "\n注:成本按 completion token 线性估算(不含输入),不折成金额 —— "
        "价目会变,token 不会。"
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条,用于验证链路")
    parser.add_argument("--only", default=None, help="只跑标签里包含该字符串的组,如 flash / pro")
    parser.add_argument("--out", default=str(OUT_FILE))
    args = parser.parse_args()

    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    # 预热:向量模型首次加载不算进任何一组的延迟
    from app.embeddings import embed_query

    t = time.perf_counter()
    await embed_query("预热")
    print(f"[warmup] {time.perf_counter() - t:.1f}s")

    cases = load_cases(EVAL_FILE)
    if args.limit:
        cases = cases[: args.limit]

    profiles = PROFILES
    if args.only:
        profiles = [p for p in PROFILES if args.only in p[0]]

    results = []
    for label, thinking, env in profiles:
        results.append(await run_profile(label, thinking, env, cases))

    print_table(results)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"cases": len(cases), "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完整结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
