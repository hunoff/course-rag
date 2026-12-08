"""自动生成检索层评测集。

思路:
1. 读端到端评测集(dataset.json)里的问题
2. 对每个问题,在文档里找出应该包含答案的片段 —— 用关键词匹配定位
3. 标注 expected_chunk_ids,生成 retrieval_dataset.json

为什么需要这一步?
端到端评测有个问题:答案对不对,取决于 LLM 和检索两个环节,指标混在一起不好归因。
检索层评测直接问"该找到的片段有没有被找到",能把检索能力单独量化出来 ——
这也是调切分策略、选向量模型时最需要的信号。

局限性(要诚实):
这里的 expected_chunk_ids 是用关键词自动标注的,不是人工标注,
所以它衡量的是"关键词覆盖的片段",存在一定偏差。
更严格的做法是人工标注,但那是几倍的工作量,作为个人项目的对照实验够用了。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import load_directory
from app.config import DATA_DIR, get_settings
from app.pipeline import ensure_index_async, get_retriever

EVAL_FILE = Path(__file__).resolve().parent / "dataset.json"
OUT_FILE = Path(__file__).resolve().parent / "retrieval_dataset.json"


def tokenize(text: str) -> set[str]:
    """中文按字 + 英文数字按词 + 中文二元组。"""
    text = text.lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    chinese = re.findall(r"[一-鿿]", text)
    tokens.update(chinese)
    tokens.update(a + b for a, b in zip(chinese, chinese[1:]))
    return tokens


async def build() -> list[dict]:
    if not EVAL_FILE.exists():
        print(f"找不到评测集:{EVAL_FILE}")
        return []

    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    if not await ensure_index_async():
        print("索引为空,先运行 python -m scripts.build_index")
        return []

    retriever = get_retriever()
    chunks = retriever.chunks
    chunk_tokens = [tokenize(c.text) for c in chunks]

    out: list[dict] = []
    for case in cases:
        question = case["question"]
        keywords = case.get("expected_keywords", [])
        should_refuse = case.get("should_refuse", False)

        if should_refuse:
            # 库外问题:不标注期望片段,只看能否拒答
            out.append(
                {
                    "question": question,
                    "expected_chunk_ids": [],
                    "should_refuse": True,
                    "note": case.get("note"),
                }
            )
            continue

        # 库内问题:找出包含全部关键词的片段
        q_tokens = tokenize(question)
        scored = []
        for chunk, tokens in zip(chunks, chunk_tokens):
            # 关键词命中数
            kw_hit = sum(1 for kw in keywords if kw.lower() in chunk.text.lower())
            # 问题与片段的词面重叠(用于排序)
            overlap = len(q_tokens & tokens) / max(len(q_tokens), 1)
            if kw_hit > 0:
                scored.append((kw_hit, overlap, chunk.id))

        # 取关键词命中最多的一批片段作为期望值
        if scored:
            best = max(s[0] for s in scored)
            expected = [cid for kw_hit, _, cid in scored if kw_hit == best]
        else:
            expected = []

        out.append(
            {
                "question": question,
                "expected_chunk_ids": expected,
                "should_refuse": False,
                "note": case.get("note"),
            }
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT_FILE))
    args = parser.parse_args()

    data = asyncio.run(build())
    if not data:
        return

    out_path = Path(args.out)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    labeled = sum(1 for d in data if d["expected_chunk_ids"])
    print(f"已生成检索评测集:{out_path}")
    print(f"  总计 {len(data)} 条 | 库内(已标注期望片段){labeled} 条 | 库外 {len(data) - labeled} 条")


if __name__ == "__main__":
    main()
