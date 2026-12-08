"""构建索引:扫描 data/ 目录,切分 + 向量化,写入 .index/。

用法:
    python -m scripts.build_index
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunking import load_directory
from app.config import DATA_DIR, INDEX_DIR
from app.embeddings import embed_texts
from app.retrieval import HybridRetriever


async def main() -> None:
    print(f"扫描目录:{DATA_DIR}")
    chunks = load_directory(DATA_DIR)
    if not chunks:
        print(
            "没找到可索引的文档。请把 .md / .pdf / .txt 放进 data/ 目录再运行。\n"
            "示例:把你某门课程的教材或实验指导书放进去。"
        )
        return

    print(f"切分完成,得到 {len(chunks)} 个片段")
    print("正在向量化 ...")
    vectors = await embed_texts([c.text for c in chunks])

    retriever = HybridRetriever()
    retriever.build(chunks, vectors)
    retriever.save(INDEX_DIR)

    sources = {}
    for c in chunks:
        sources[c.source] = sources.get(c.source, 0) + 1
    print(f"索引已保存到 {INDEX_DIR}")
    print("各来源片段数:")
    for src, n in sorted(sources.items()):
        print(f"  - {src}: {n}")


if __name__ == "__main__":
    asyncio.run(main())
