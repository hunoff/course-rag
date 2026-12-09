"""Agent 编排 A/B 对照评测。

同一套评测集、同一套工具、同一套闸门,只换编排层:

    langgraph   状态图 + 条件边(主链路)
    lightweight 自研 while 循环(对照版)
    hybrid      原有单轮混合检索(基线)

这个脚本产出的不是"哪个更好",而是**取舍**:
框架版多花多少延迟、换来哪些能力;自研版省下什么、又失去了什么。
没有这张表,"为什么用框架"这个问题就只能答"大家都用"。

用法:
    python -m eval.run_agent_ab                 # 跑完整 40 条,两版 + 基线
    python -m eval.run_agent_ab --limit 5       # 先跑 5 条验证链路
    python -m eval.run_agent_ab --skip-baseline # 不跑 hybrid 基线,省一半时间
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from app.pipeline import answer_question, ensure_index_async
from eval.run_eval import EVAL_FILE, check_keywords, load_cases

OUT_FILE = Path(__file__).resolve().parent / "agent_ab_results.json"

# 编排层的代码量:面试里"框架让代码更短"是个常见说法,得用数字证实或证伪
CODE_FILES = {
    "langgraph": ["app/agent/graph.py", "app/agent/state.py"],
    "lightweight": ["app/agent/lightweight.py"],
    "shared": ["app/tools.py", "app/agent/base.py", "app/agent/planner.py"],
}
ROOT = Path(__file__).resolve().parent.parent


def count_lines(paths: list[str]) -> dict:
    """统计代码行:total 含空行注释,code 只算非空非注释行。

    只报 total 会虚高,只报 code 又对不上文件长度,两个都给。
    """
    total = code = 0
    for rel in paths:
        p = ROOT / rel
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            total += 1
            s = line.strip()
            if s and not s.startswith("#"):
                code += 1
    return {"total": total, "code": code}


async def run_one(question: str, impl: str) -> tuple[object, float]:
    t0 = time.perf_counter()
    result = await answer_question(question, mode="agent", agent_impl=impl)
    return result, (time.perf_counter() - t0) * 1000


async def run_suite(impl_labels: list[tuple[str, str]], cases: list, limit: int | None) -> dict:
    """跑一组编排实现。impl_labels 为 [(标签, impl 或 'baseline')]。"""
    if limit:
        cases = cases[:limit]

    report: dict = {}
    for label, impl in impl_labels:
        rows = []
        print(f"\n>>> {label}")
        for i, case in enumerate(cases, start=1):
            if impl == "baseline":
                t0 = time.perf_counter()
                result = await answer_question(case.question, mode="hybrid")
                elapsed = (time.perf_counter() - t0) * 1000
            else:
                result, elapsed = await run_one(case.question, impl)

            keyword_hit = check_keywords(result.answer, case.expected_keywords)
            rows.append(
                {
                    "question": case.question,
                    "answer": result.answer,
                    "refused": result.refused,
                    "refuse_reason": result.refuse_reason,
                    "should_refuse": case.should_refuse,
                    "keyword_hit": keyword_hit,
                    "citations": len(result.citations),
                    "elapsed_ms": round(elapsed, 1),
                    "route": getattr(result.agent_trace, "route", None),
                    "rounds": getattr(result.agent_trace, "rounds", 0),
                    "tool_calls": getattr(result.agent_trace, "tool_calls", 0),
                    "hit_cap": getattr(result.agent_trace, "hit_cap", False),
                }
            )
            flag = "✓" if keyword_hit else "✗"
            print(
                f"  [{i}/{len(cases)}] {flag} {case.question[:34]:<34}"
                f" refuse={result.refused} {elapsed:7.0f}ms"
            )
        report[label] = {"impl": impl, "rows": rows, "summary": summarize(rows)}
    return report


def summarize(rows: list[dict]) -> dict:
    """按类别拆指标。

    拒答只报"准确率"会掩盖真实成本:闸门太严会把库内问题拒掉。
    所以这里把 precision / recall / 误拒率分开报 —— 误拒率是这套系统
    真实付出的代价,主动算出来比藏着一个 100% 可信得多。
    """
    answerable = [r for r in rows if not r["should_refuse"]]
    refuseable = [r for r in rows if r["should_refuse"]]
    refused_in_lib = [r for r in answerable if r["refused"]]
    lat = [r["elapsed_ms"] for r in rows]

    def rate(num: int, den: int):
        # 分母为 0 时返回 None 而不是 0.0 —— 没样本不等于"全错",
        # 显示成 0% 会让表格看起来像"拒答全崩了",是纯粹的误导
        return round(num / den, 3) if den else None

    return {
        "total": len(rows),
        "answerable": len(answerable),
        "refuseable": len(refuseable),
        "keyword_accuracy": rate(sum(1 for r in answerable if r["keyword_hit"]), len(answerable)),
        "refusal_accuracy": rate(sum(1 for r in refuseable if r["refused"]), len(refuseable)),
        # 该拒的拒了多少(precision)/ 库内题被误拒的比例(真实成本)
        "refusal_precision": rate(sum(1 for r in refuseable if r["refused"]), len(refuseable)),
        "false_refusal_rate": rate(len(refused_in_lib), len(answerable)),
        "hallucination_rate": rate(sum(1 for r in refuseable if not r["refused"]), len(refuseable)),
        "citation_coverage": rate(sum(1 for r in rows if r["citations"] > 0), len(rows)),
        "avg_ms": round(statistics.mean(lat), 1) if lat else 0.0,
        "p95_ms": round(sorted(lat)[int(len(lat) * 0.95)] if lat else 0.0, 1),
        "avg_rounds": round(statistics.mean([r["rounds"] for r in rows]), 2) if rows else 0,
        "avg_tool_calls": round(statistics.mean([r["tool_calls"] for r in rows]), 2) if rows else 0,
        "decomposed": sum(1 for r in rows if r["route"] == "decompose"),
        "hit_cap": sum(1 for r in rows if r["hit_cap"]),
    }


def print_table(report: dict) -> None:
    labels = list(report.keys())
    metrics = [
        ("答案命中率", "keyword_accuracy", "pct"),
        ("拒答准确率", "refusal_accuracy", "pct"),
        ("误拒率", "false_refusal_rate", "pct"),
        ("幻觉率", "hallucination_rate", "pct"),
        ("引用覆盖率", "citation_coverage", "pct"),
        ("平均延迟", "avg_ms", "ms"),
        ("P95 延迟", "p95_ms", "ms"),
        ("平均工具轮数", "avg_rounds", "num"),
        ("平均工具调用", "avg_tool_calls", "num"),
    ]
    width = 14
    print(f"\n{'=' * (16 + width * len(labels))}")
    print("Agent 编排 A/B 对照(同一评测集 / 同一工具 / 同一闸门)")
    print(f"{'=' * (16 + width * len(labels))}")
    print(f"{'指标':<16}" + "".join(f"{lb:<{width}}" for lb in labels))
    print("-" * (16 + width * len(labels)))
    for name, key, fmt in metrics:
        cells = []
        for lb in labels:
            v = report[lb]["summary"][key]
            if v is None:
                cells.append("—")  # 该组没有这类样本
            elif fmt == "pct":
                cells.append(f"{v:.1%}")
            elif fmt == "ms":
                cells.append(f"{v:.1f}")
            else:
                cells.append(f"{v}")
        print(f"{name:<16}" + "".join(f"{c:<{width}}" for c in cells))

    print(
        f"\n样本构成: 库内题 {report[labels[0]]['summary']['answerable']} 条"
        f" / 越界题 {report[labels[0]]['summary']['refuseable']} 条"
    )

    print(f"\n{'编排层代码量(非空非注释行)':<16}")
    for impl in ("langgraph", "lightweight"):
        c = count_lines(CODE_FILES[impl])
        print(f"  {impl:<14} {c['code']} 行(含注释空行共 {c['total']} 行)")
    shared = count_lines(CODE_FILES["shared"])
    print(f"  {'两版共用':<14} {shared['code']} 行(工具 + 共享提示词 + 判定)")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条,用于快速验证")
    parser.add_argument("--skip-baseline", action="store_true", help="不跑 hybrid 基线")
    parser.add_argument("--out", default=str(OUT_FILE))
    args = parser.parse_args()

    if not await ensure_index_async():
        print("索引为空。先运行:python -m scripts.build_index")
        return

    # 预热:BGE-M3 首次加载要几十秒,这段时间计到第一条样本头上会把
    # 平均延迟彻底带偏(实测首条 88s,第二条 2s)
    from app.embeddings import embed_query

    t_warm = time.perf_counter()
    await embed_query("预热")
    print(f"[warmup] embedding 预热完成 {time.perf_counter() - t_warm:.1f}s")

    cases = load_cases(EVAL_FILE)
    if not cases:
        return

    labels: list[tuple[str, str]] = []
    if not args.skip_baseline:
        labels.append(("hybrid 基线", "baseline"))
    labels += [("LangGraph", "langgraph"), ("自研轻量", "lightweight")]

    report = await run_suite(labels, cases, args.limit)
    print_table(report)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整结果已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
