from __future__ import annotations

import pytest

from groundediq.ingestion.markdown import parse_markdown
from tests.conftest import SEED_DOCS

SAMPLE = """---
title: Front Matter Title
---
# Main Title

Intro paragraph line one.
Intro paragraph line two.

## Empty Section
### Nested

Nested content.

```bash
# this is a comment, not a heading
echo hi
```

Setext Heading
--------------

Final paragraph.
"""


def _source_slice(text: str, start: int, end: int) -> str:
    return "\n".join(text.splitlines()[start - 1 : end])


def test_title_and_heading_hierarchy() -> None:
    doc = parse_markdown(SAMPLE, "docs/a.md", chunk_size=800, chunk_overlap=100)
    assert doc.title == "Main Title"
    assert [(h.level, h.text, h.line) for h in doc.headings] == [
        (1, "Main Title", 4),
        (2, "Empty Section", 9),
        (3, "Nested", 10),
        (2, "Setext Heading", 19),
    ]


def test_headings_inside_code_fences_are_ignored() -> None:
    doc = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    assert all("comment" not in h.text for h in doc.headings)


def test_title_falls_back_to_front_matter_then_filename() -> None:
    assert (
        parse_markdown("---\ntitle: FM\n---\ntext", "x.md", chunk_size=200, chunk_overlap=0).title
        == "FM"
    )
    assert (
        parse_markdown("just text", "dir/my-file.md", chunk_size=200, chunk_overlap=0).title
        == "my-file"
    )


def test_chunk_text_matches_exact_source_lines() -> None:
    doc = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    for chunk in doc.chunks:
        assert chunk.text == _source_slice(SAMPLE, chunk.start_line, chunk.end_line)


def test_bare_heading_is_merged_into_next_section() -> None:
    doc = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    nested = next(c for c in doc.chunks if "Nested content." in c.text)
    assert nested.text.startswith("## Empty Section")
    assert nested.heading_context == "Main Title > Empty Section > Nested"
    assert all(c.text.strip() not in {"## Empty Section"} for c in doc.chunks)


def test_front_matter_excluded_from_chunks() -> None:
    doc = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    assert all("title: Front Matter" not in c.text for c in doc.chunks)


@pytest.mark.parametrize(("size", "overlap"), [(200, 50), (300, 0), (800, 120)])
def test_chunks_respect_size_and_are_never_empty(size: int, overlap: int) -> None:
    for path in sorted(SEED_DOCS.rglob("*.md")):
        text = path.read_text()
        doc = parse_markdown(text, path.name, chunk_size=size, chunk_overlap=overlap)
        assert doc.chunks, path
        for c in doc.chunks:
            assert c.text.strip()
            # chunk_size bounds the packed lines; blank separator lines may add a little
            assert len(c.text) <= size + 20 * (c.end_line - c.start_line + 1)
            assert 1 <= c.start_line <= c.end_line
            assert c.text == _source_slice(text, c.start_line, c.end_line)
        assert [c.index for c in doc.chunks] == list(range(len(doc.chunks)))


def test_overlap_repeats_trailing_lines_between_consecutive_chunks() -> None:
    body = "\n".join(f"Sentence number {i} with some filler words." for i in range(40))
    doc = parse_markdown(f"# T\n\n{body}\n", "a.md", chunk_size=300, chunk_overlap=100)
    assert len(doc.chunks) > 2
    for prev, nxt in zip(doc.chunks, doc.chunks[1:], strict=False):
        assert nxt.start_line <= prev.end_line  # overlapping line ranges
        assert prev.text.splitlines()[-1] in nxt.text


def test_no_overlap_when_disabled() -> None:
    body = "\n".join(f"Sentence number {i} with some filler words." for i in range(40))
    doc = parse_markdown(f"# T\n\n{body}\n", "a.md", chunk_size=300, chunk_overlap=0)
    for prev, nxt in zip(doc.chunks, doc.chunks[1:], strict=False):
        assert nxt.start_line > prev.end_line


def test_very_long_line_is_hard_split_with_same_line_number() -> None:
    long_line = "x" * 1000
    doc = parse_markdown(f"# T\n\n{long_line}\n", "a.md", chunk_size=300, chunk_overlap=50)
    pieces = [c for c in doc.chunks if "x" * 50 in c.text]
    assert len(pieces) >= 4
    assert all(c.start_line == c.end_line == 3 for c in pieces)
    assert all(len(c.text) <= 300 + 10 for c in pieces)


def test_empty_document_produces_no_chunks() -> None:
    assert parse_markdown("   \n\n", "a.md", chunk_size=200, chunk_overlap=0).chunks == []


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        parse_markdown("text", "a.md", chunk_size=100, chunk_overlap=100)


def test_content_hash_is_stable_and_content_sensitive() -> None:
    a = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    b = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    c = parse_markdown(
        SAMPLE.replace("line one", "line 1"), "a.md", chunk_size=800, chunk_overlap=100
    )
    assert [x.content_hash for x in a.chunks] == [x.content_hash for x in b.chunks]
    assert a.chunks[0].content_hash != c.chunks[0].content_hash


def test_embedding_input_includes_heading_context() -> None:
    doc = parse_markdown(SAMPLE, "a.md", chunk_size=800, chunk_overlap=100)
    nested = next(c for c in doc.chunks if "Nested content." in c.text)
    assert nested.embedding_input().startswith("Main Title > Empty Section > Nested\n\n")
