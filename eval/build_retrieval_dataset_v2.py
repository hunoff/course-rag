"""生成扩充版检索层评测集(约 220 条)。

为什么要扩?
原来 40 条评测集上有 5 个指标全是 100%,这个组合本身就让人怀疑样本是不是挑过的。
40 条里一条错就是 2.5%,指标分辨率太粗,而且 5 个 100% 看起来像"自证"。

**关键的成本事实:检索层评测不消耗 LLM 额度。**
端到端每条都要调模型,扩样本等于烧钱;检索层只跑本地 BM25 + 向量,
扩到 200 条和扩到 40 条的成本几乎一样。所以"扩样本"这个诉求应该由检索层来满足。
(生成评测集本身要调一次 LLM,但那是**一次性**的,落盘之后评测永久免费。)

三类样本:
- ``section_title``  章节标题题:每个章节一条"这个主题讲什么" —— 测下限能力
- ``content_detail`` 正文细节题:对每个片段用 LLM 出 2 个口语化问题 —— 测真实提问的召回
- ``original``       原有 32 条库内题,保留以便和历史数字对得上
- ``out_of_scope``   8 条库外题,测闸门

生成完会做一次**自检**:用 hybrid 检索 top-10,看标注的期望片段能不能被找到。
找不到的标 ``self_check: false`` —— 说明要么标注错了,要么题目和原文偏离太远,
这类样本不该混进指标里当分子也不该当分母。

用法:
    python -m eval.build_retrieval_dataset_v2            # 生成(约 3-5 分钟)
    python -m eval.build_retrieval_dataset_v2 --dry-run  # 只看样本构成,不调模型
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.llm import chat_completion, _parse_json
from app.pipeline import ensure_index_async, get_retriever

OUT_FILE = Path(__file__).resolve().parent / "retrieval_dataset_v2.json"
ORIGINAL_FILE = Path(__file__).resolve().parent / "retrieval_dataset.json"
CACHE_FILE = Path(__file__).resolve().parent / ".gen_cache.json"

# 题量控制:每个片段出几道细节题
PER_CHUNK = 2

GEN_PROMPT = """你是一个出题人,要为检索系统出测试题。

给你一段知识库原文(带章节标题)。请出 {n} 个**用户真的会问**的问题,要求:

1. 用口语化的提问方式,像学生问老师,不要照抄标题措辞
2. 问题必须能且只能靠这段原文回答(别的段落回答不了)
3. 每题不超过 30 字
4. {n} 个问题要问不同的点,不要换个说法问同一件事
5. 不要出现"根据这段文字""上述材料中"之类的元指代

只输出 JSON:{{"questions": ["问题1", "问题2"]}}"""


def _clean(q: str) -> str:
    q = " ".join(str(q).split())
    return q.strip("　 .。?？") + "?"


def _dedupe(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for item in items:
        key = re.sub(r"[\s?？。.,、]", "", item["question"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


async def gen_for_chunk(chunk, n: int = PER_CHUNK) -> list[str]:
    user = f"章节标题:{chunk.section or '(无)'}\n\n原文:\n{chunk.text}"
    msg = await chat_completion(
        [
            {"role": "system", "content": GEN_PROMPT.format(n=n)},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
        temperature=0.7,  # 出题要有点变化,温度给 0 会出千篇一律的问法
        timeout=60.0,
    )
    data = _parse_json(msg.get("content") or "")
    if not isinstance(data, dict):
        return []
    qs = data.get("questions") or []
    return [_clean(q) for q in qs if isinstance(q, str) and len(q.strip()) >= 4][:n]


async def self_check(cases: list[dict], top_k: int = 10) -> None:
    """用 hybrid 检索验证标注是否站得住。

    这一步是给标注质量兜底的:如果连生成问题时用的那段原文都检索不到,
    要么是标注指错了片段,要么是这个问题和原文的语义距离太远。
    两种情况下这条样本都不该算进指标。
    """
    from app.embeddings import embed_query

    retriever = get_retriever()
    for case in cases:
        if case.get("should_refuse") or not case.get("expected_chunk_ids"):
            case["self_check"] = None
            continue
        qvec = await embed_query(case["question"])
        hits = retriever.search(case["question"], qvec, top_k=top_k, mode="hybrid")
        hit_ids = {c.id for c, _ in hits}
        case["self_check"] = bool(hit_ids & set(case["expected_chunk_ids"]))


async def build(use_cache: bool = True) -> list[dict]:
    if not await ensure_index_async():
        print("索引为空,先运行 python -m scripts.build_index")
        return []

    retriever = get_retriever()
    chunks = retriever.chunks
    if not chunks:
        return []

    cache: dict[str, list[str]] = {}
    if use_cache and CACHE_FILE.exists():
        try:
            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    cases: list[dict] = []

    # ---- 1. 章节标题题 ----
    for chunk in chunks:
        section = chunk.section or "(无章节)"
        cases.append(
            {
                "question": _clean(f"{section} 讲的是什么"),
                "expected_chunk_ids": [chunk.id],
                "should_refuse": False,
                "category": "section_title",
                "note": f"章节标题题:{section}",
            }
        )

    # ---- 2. 正文细节题(LLM 生成) ----
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        qs = cache.get(chunk.id)
        if not qs:
            try:
                qs = await gen_for_chunk(chunk)
                cache[chunk.id] = qs
                # 每条都落盘:中途挂掉不用从头再花一遍钱
                CACHE_FILE.write_text(
                    json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception as exc:
                print(f"  [{i}/{total}] 生成失败 {chunk.id}:{type(exc).__name__}")
                continue
        print(f"  [{i}/{total}] {chunk.section or chunk.id} → {len(qs)} 题")
        for q in qs:
            cases.append(
                {
                    "question": q,
                    "expected_chunk_ids": [chunk.id],
                    "should_refuse": False,
                    "category": "content_detail",
                    "note": f"LLM 生成:{chunk.section or chunk.id}",
                }
            )

    # ---- 3. 原有 32 条库内题 ----
    if ORIGINAL_FILE.exists():
        for item in json.loads(ORIGINAL_FILE.read_text(encoding="utf-8")):
            cases.append(
                {
                    "question": item["question"],
                    "expected_chunk_ids": item.get("expected_chunk_ids", []),
                    "should_refuse": item.get("should_refuse", False),
                    "category": "out_of_scope" if item.get("should_refuse") else "original",
                    "note": item.get("note"),
                }
            )

    return _dedupe(cases)


def summarize(cases: list[dict]) -> None:
    from collections import Counter

    counts = Counter(c["category"] for c in cases)
    print("\n样本构成:")
    for cat, n in counts.most_common():
        print(f"  {cat:<16} {n}")
    print(f"  {'合计':<14} {len(cases)}")

    checked = [c for c in cases if c.get("self_check") is not None]
    if checked:
        ok = sum(1 for c in checked if c["self_check"])
        print(f"\n自检(top-10 能否找到期望片段):{ok}/{len(checked)} = {ok / len(checked):.1%}")
        bad = [c for c in checked if not c["self_check"]]
        if bad:
            print(f"未通过 {len(bad)} 条,前 3 条:")
            for c in bad[:3]:
                print(f"  - [{c['category']}] {c['question']}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT_FILE))
    parser.add_argument("--dry-run", action="store_true", help="只统计现有缓存,不调模型")
    parser.add_argument("--no-cache", action="store_true", help="忽略缓存重新生成")
    parser.add_argument("--no-selfcheck", action="store_true", help="跳过自检")
    args = parser.parse_args()

    if args.dry_run:
        if not CACHE_FILE.exists():
            print("没有生成缓存,先正常跑一次")
            return
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        print(f"已缓存 {len(cache)} 个片段的题目,共 {sum(len(v) for v in cache.values())} 题")
        return

    cases = await build(use_cache=not args.no_cache)
    if not cases:
        return

    if not args.no_selfcheck:
        print("\n自检中...")
        await self_check(cases)

    out = Path(args.out)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    summarize(cases)
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    asyncio.run(main())
