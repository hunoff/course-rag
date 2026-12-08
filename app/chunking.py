"""文档解析与切分。

设计要点:按文档结构切分,而不是机械按字数切。
- Markdown / 纯文本:按标题层级切成 section,section 内部再按段落聚合
- PDF:按页提取文本,保留页码用于引用溯源

为什么按结构切?因为固定字数切会把一个完整语义单元劈成两半,
检索时召回半句话,模型只能靠猜。切分质量直接决定 RAG 效果上限。
"""
from __future__ import annotations

import re
from pathlib import Path

from .config import get_settings
from .schemas import Chunk

# Markdown 标题正则:# 一级 ## 二级 ### 三级
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
# 段落分隔:空行
PARA_RE = re.compile(r"\n\s*\n")


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_headings(text: str) -> list[tuple[str | None, str]]:
    """把 Markdown 按标题切成 (标题, 正文) 列表。"""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [(None, text)]

    sections: list[tuple[str | None, str]] = []
    # 第一个标题之前的内容(前言、目录)
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((None, preamble))

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((m.group(2).strip(), body))
    return sections


def _split_by_size(text: str, size: int, overlap: int) -> list[str]:
    """段落聚合到接近 size,超过则按句子边界再切,保证不劈开句子。"""
    if len(text) <= size:
        return [text]

    paras = [p.strip() for p in PARA_RE.split(text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for para in paras:
        # 单段超长(比如一整张表格),按句号切
        if len(para) > size:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            sentences = re.split(r"(?<=[。！？!?;；\n])", para)
            for sent in sentences:
                if len(buf) + len(sent) > size and buf:
                    chunks.append(buf.strip())
                    # 保留重叠:从上一块尾部取 overlap 个字符
                    buf = buf[-overlap:] + sent if overlap else sent
                else:
                    buf += sent
            continue

        if len(buf) + len(para) > size and buf:
            chunks.append(buf.strip())
            buf = buf[-overlap:] + para if overlap else para
        else:
            buf += "\n\n" + para

    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def chunk_text(
    text: str,
    source: str,
    page: int | None = None,
    section: str | None = None,
) -> list[Chunk]:
    """把一段文本切成带元数据的 Chunk 列表。"""
    settings = get_settings()
    text = _clean(text)
    if not text:
        return []

    pieces = _split_by_size(text, settings.chunk_size, settings.chunk_overlap)
    chunks: list[Chunk] = []
    for i, piece in enumerate(pieces):
        if not piece.strip():
            continue
        chunks.append(
            Chunk(
                id=f"{source}#p{page or 0}#s{section or 'root'}#i{i}",
                text=piece,
                source=source,
                page=page,
                section=section,
                metadata={"index": i},
            )
        )
    return chunks


def load_markdown(path: Path) -> list[Chunk]:
    """解析 Markdown:先按标题分层,再在每层内切分。保留标题作为 section。"""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    chunks: list[Chunk] = []
    for heading, body in _split_by_headings(raw):
        chunks.extend(chunk_text(body, source=path.name, section=heading))
    return chunks


def load_txt(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return chunk_text(raw, source=path.name)


def load_pdf(path: Path) -> list[Chunk]:
    """解析 PDF:按页提取,页码写进元数据用于引用溯源。

    没装 PyMuPDF 时降级为提示,而不是直接崩溃。
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return [
            Chunk(
                id=f"{path.name}#unavailable",
                text=f"[无法解析 PDF: {path.name},请安装 pymupdf]",
                source=path.name,
            )
        ]

    chunks: list[Chunk] = []
    with fitz.open(path) as doc:
        for page_no, page in enumerate(doc, start=1):
            text = page.get_text()
            if not text.strip():
                continue
            chunks.extend(chunk_text(text, source=path.name, page=page_no))
    return chunks


def load_file(path: Path) -> list[Chunk]:
    """按扩展名分派。"""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return load_markdown(path)
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".text"}:
        return load_txt(path)
    return []


def load_directory(data_dir: Path) -> list[Chunk]:
    """加载目录下所有支持的文件。"""
    if not data_dir.exists():
        return []
    chunks: list[Chunk] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".pdf", ".txt", ".text"}:
            chunks.extend(load_file(path))
    return chunks
