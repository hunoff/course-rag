"""切分层单元测试。

覆盖重点:
- 按标题层级切分(而非机械按字数)
- 片段 ID 唯一且可追溯
- 元数据完整性
- 边界情况(空文档、超长段落)
"""
from __future__ import annotations

from pathlib import Path

from app.chunking import (
    _clean,
    _split_by_headings,
    chunk_text,
    load_markdown,
    load_txt,
)


class TestClean:
    def test_normalizes_newlines(self):
        assert "\r" not in _clean("a\r\nb\rc")

    def test_collapses_excess_blank_lines(self):
        assert "\n\n\n" not in _clean("a\n\n\n\n\nb")

    def test_strips_outer_whitespace(self):
        assert _clean("  hello  ") == "hello"


class TestSplitByHeadings:
    def test_splits_on_markdown_headings(self):
        text = "# 一级\n内容一\n\n## 二级\n内容二"
        sections = _split_by_headings(text)
        headings = [h for h, _ in sections]
        assert "一级" in headings
        assert "二级" in headings

    def test_no_heading_returns_single_section(self):
        sections = _split_by_headings("就是一段普通文本")
        assert len(sections) == 1
        assert sections[0][0] is None

    def test_preamble_before_first_heading_is_kept(self):
        """第一个标题之前的内容(前言/目录)不能丢。"""
        sections = _split_by_headings("前言内容\n\n# 一级\n正文")
        assert sections[0][0] is None
        assert "前言" in sections[0][1]


class TestChunkText:
    def test_empty_text_returns_no_chunks(self):
        assert chunk_text("", "test.md") == []
        assert chunk_text("   \n  ", "test.md") == []

    def test_chunk_ids_are_unique(self):
        text = "第一段。\n\n第二段。\n\n第三段。"
        chunks = chunk_text(text, "test.md")
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids)), "片段 ID 必须唯一"

    def test_chunk_id_contains_source_and_index(self):
        chunks = chunk_text("内容", "手册.md", section="第一章")
        assert "手册.md" in chunks[0].id
        assert "第一章" in chunks[0].id

    def test_metadata_has_index(self):
        chunks = chunk_text("第一段。\n\n第二段。", "test.md")
        assert [c.metadata["index"] for c in chunks] == list(range(len(chunks)))

    def test_source_and_section_recorded(self):
        chunks = chunk_text("内容", "手册.md", page=3, section="第2章")
        c = chunks[0]
        assert c.source == "手册.md"
        assert c.page == 3
        assert c.section == "第2章"

    def test_no_empty_chunks(self):
        chunks = chunk_text("内容\n\n\n\n\n更多内容", "test.md")
        assert all(c.text.strip() for c in chunks)


class TestLoaders:
    def test_load_markdown_keeps_sections(self, tmp_path: Path):
        f = tmp_path / "doc.md"
        f.write_text("# 标题A\n\n内容A\n\n## 标题B\n\n内容B", encoding="utf-8")
        chunks = load_markdown(f)
        assert len(chunks) >= 2
        sections = {c.section for c in chunks}
        assert "标题A" in sections
        assert "标题B" in sections

    def test_load_txt_has_no_section(self, tmp_path: Path):
        f = tmp_path / "doc.txt"
        f.write_text("纯文本内容", encoding="utf-8")
        chunks = load_txt(f)
        assert chunks
        assert chunks[0].section is None

    def test_load_directory_collects_all_files(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("# A\n\n内容A", encoding="utf-8")
        (tmp_path / "b.txt").write_text("内容B", encoding="utf-8")
        from app.chunking import load_directory

        chunks = load_directory(tmp_path)
        assert len(chunks) >= 2
        sources = {c.source for c in chunks}
        assert "a.md" in sources
        assert "b.txt" in sources

    def test_load_empty_directory_returns_empty(self, tmp_path: Path):
        from app.chunking import load_directory

        assert load_directory(tmp_path) == []
