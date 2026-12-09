"""向量检索层规模压测:纯 Python 循环 vs numpy 矩阵乘法。

为什么要有这个脚本?
因为"numpy 快 100 倍"这种说法本身没有决策价值 —— 快 100 倍的 3 毫秒还是 3 毫秒。
真正要回答的是两个问题:
  1. 在**当前**索引规模下,这点时间占端到端延迟多少?(答案:可忽略)
  2. 在**多大**的索引规模下,纯 Python 才开始真的拖后腿?(答案:见输出)

只有第 2 个问题有答案,才知道这次优化是"值得做"还是"提前优化"。

用法:
    python -m eval.bench_vector
    python -m eval.bench_vector --dim 1024 --sizes 60 500 2000
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from app.retrieval import HybridRetriever, numpy_available

OUT_FILE = Path(__file__).resolve().parent / "vector_bench_results.json"

DEFAULT_SIZES = (60, 200, 500, 1000, 2000, 5000)
DEFAULT_DIM = 1024


def make_vectors(n: int, dim: int, seed: int = 42) -> list[list[float]]:
    """生成 n 条单位向量。

    用固定随机种子,保证两种后端拿到**完全相同**的输入 ——
    否则测出来的差异里混进了数据差异,不是后端差异。
    """
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        v = [rnd.uniform(-1, 1) for _ in range(dim)]
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / norm for x in v])
    return out


def make_query(dim: int, seed: int = 99) -> list[float]:
    rnd = random.Random(seed)
    v = [rnd.uniform(-1, 1) for _ in range(dim)]
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


def bench(backend: str, vectors: list[list[float]], qvec: list[float], repeat: int) -> float:
    """测一次全扫描的耗时(毫秒),backend 由环境变量控制。

    返回**中位数**而不是平均值:测性能时偶发的一次调度抖动
    会把平均值拉得很难看,而中位数更能代表"典型情况"。

    两个必须做的处理,都是被"数据倒挂"逼出来的:
    1. warmup:第一次调用要吃解释器内联缓存冷启动,直接计进去会高估慢的那一方。
    2. 计时期间关掉 GC:纯 Python 路径每次查询都新建一个大列表,
       会周期性触发循环垃圾回收 —— 第一版没关 GC,测出
       "1000 条 118ms、2000 条 107ms" 这种物理上不可能的结果。
       关掉之后才是算法本身的耗时。
    """
    import gc
    import os

    from app.config import reload_settings

    os.environ["VECTOR_BACKEND"] = backend
    reload_settings()

    r = HybridRetriever()
    # build 需要 chunks 才能建 _id_to_index,这里只关心 _vector_search,
    # 用轻量占位对象避免构造 5000 个真实 Chunk 拖慢准备阶段
    r.chunks = [_FakeChunk(i) for i in range(len(vectors))]
    r.vectors = vectors
    r._rebuild_matrix()

    # 期望值要和"实际生效的后端"比,不能和入参比:
    # 传 "auto" 进去,生效的是 "numpy" —— 第一版就是在这里直接比入参,
    # 导致 numpy 那一列全是 NaN,差点误判成"numpy 没生效"。
    expected = "python" if backend == "python" else "numpy"
    if r.vector_backend != expected:
        return float("nan")

    r._vector_search(qvec, 5)  # warmup

    samples = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeat):
            t = time.perf_counter()
            r._vector_search(qvec, 5)
            samples.append((time.perf_counter() - t) * 1000)
    finally:
        if gc_was_enabled:
            gc.enable()
    samples.sort()
    return samples[len(samples) // 2]


class _FakeChunk:
    """只带 id 的占位 chunk,_vector_search 只用到身份。"""

    __slots__ = ("id",)

    def __init__(self, i: int) -> None:
        self.id = f"c{i}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM)
    ap.add_argument("--sizes", type=int, nargs="*", default=list(DEFAULT_SIZES))
    ap.add_argument("--repeat", type=int, default=7)
    args = ap.parse_args()

    if not numpy_available():
        print("[bench] 未安装 numpy,只能测纯 Python 路径")

    qvec = make_query(args.dim)
    rows = []
    print(f"\n向量维度 {args.dim},每个规模测 {args.repeat} 次取中位数\n")
    print(f"{'片段数':>8} | {'纯 Python':>12} | {'numpy':>10} | {'加速比':>7} | {'占 1332ms 端到端':>16}")
    print("-" * 72)

    for n in args.sizes:
        vectors = make_vectors(n, args.dim)
        py_ms = bench("python", vectors, qvec, args.repeat)
        np_ms = bench("auto", vectors, qvec, args.repeat) if numpy_available() else float("nan")
        speedup = py_ms / np_ms if np_ms and np_ms == np_ms else float("nan")
        share = py_ms / 1332 * 100  # 端到端基准延迟,取自 model_compare 的 flash 非思考
        rows.append(
            {
                "chunks": n,
                "dim": args.dim,
                "python_ms": round(py_ms, 3),
                "numpy_ms": round(np_ms, 4) if np_ms == np_ms else None,
                "speedup": round(speedup, 1) if speedup == speedup else None,
                "share_of_1332ms_pct": round(share, 2),
            }
        )
        np_str = f"{np_ms:.3f} ms" if np_ms == np_ms else "—"
        sp_str = f"{speedup:.0f}x" if speedup == speedup else "—"
        print(f"{n:>8} | {py_ms:>9.2f} ms | {np_str:>10} | {sp_str:>7} | {share:>14.2f}%")

    # 线性外推:找出"纯 Python 扫描超过 10ms / 50ms"的规模
    print()
    for budget in (10, 50, 100):
        base = next((r for r in rows if r["chunks"] >= 200), None)
        if base and base["python_ms"] > 0:
            per_chunk = base["python_ms"] / base["chunks"]
            need = int(budget / per_chunk)
            print(f"纯 Python 扫描耗时超过 {budget:>3} ms 的索引规模:约 {need:>6} 条片段")
    print(
        "\n结论:在当前 60 条索引下,向量扫描只占端到端延迟的零点几个百分点,\n"
        "      这次优化的意义不是'更快',而是'拆掉一个在两三百条片段就会撞到的墙'。"
    )

    OUT_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {OUT_FILE.relative_to(Path.cwd()) if OUT_FILE.is_relative_to(Path.cwd()) else OUT_FILE}")


if __name__ == "__main__":
    main()
