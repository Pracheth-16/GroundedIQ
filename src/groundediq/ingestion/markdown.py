"""Heading-aware Markdown parsing and chunking with exact line ranges.

Design choices:
* A small line-based parser (ATX ``#`` headings, setext ``===``/``---`` headings, fenced
  code blocks, YAML front matter). Headings inside code fences are ignored.
* Chunks never cross a section boundary, so every chunk has one heading context.
* Chunk text is a contiguous run of **verbatim source lines**, so ``start_line`` and
  ``end_line`` are exact and quoted evidence can be checked against the stored text.
* Overlap is applied at line granularity (whole lines from the end of the previous
  chunk in the same section, up to ``overlap`` characters). A single line longer than
  ``chunk_size`` is hard-split by characters; those pieces share the same line number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from groundediq.ids import sha256_text

PARSER_VERSION = "md-v1"

_ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_SETEXT_H1 = re.compile(r"^ {0,3}=+[ \t]*$")
_SETEXT_H2 = re.compile(r"^ {0,3}-+[ \t]*$")


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    line: int  # 1-based

    def as_dict(self) -> dict[str, int | str]:
        return {"level": self.level, "text": self.text, "line": self.line}


@dataclass
class Section:
    path: list[str]  # heading hierarchy, outermost first
    start_line: int  # 1-based line of the first line in `lines`
    lines: list[str] = field(default_factory=list)
    heading_lines: int = 0  # how many leading lines are heading syntax


@dataclass(frozen=True)
class ChunkDraft:
    index: int
    text: str
    heading_context: str | None
    start_line: int
    end_line: int
    content_hash: str

    def embedding_input(self) -> str:
        """Text sent to the embedding model: heading context improves retrieval."""
        if self.heading_context:
            return f"{self.heading_context}\n\n{self.text}"
        return self.text


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    headings: list[Heading]
    chunks: list[ChunkDraft]


def _front_matter_end(lines: list[str]) -> int:
    """Return the number of leading lines that are YAML front matter (0 if none)."""
    if not lines or lines[0].strip() != "---":
        return 0
    for i in range(1, min(len(lines), 200)):
        if lines[i].strip() in {"---", "..."}:
            return i + 1
    return 0


def _clean_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sections(text: str) -> tuple[list[Section], list[Heading], str | None]:
    lines = text.splitlines()
    fm_end = _front_matter_end(lines)
    fm_title: str | None = None
    for line in lines[:fm_end]:
        m = re.match(r"^title:\s*['\"]?(.+?)['\"]?\s*$", line)
        if m:
            fm_title = m.group(1)

    headings: list[Heading] = []
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section(path=[], start_line=fm_end + 1)
    in_fence: str | None = None

    def start_section(level: int, title: str, line_no: int) -> None:
        nonlocal current
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sections.append(current)
        current = Section(path=[t for _, t in stack], start_line=line_no)
        headings.append(Heading(level=level, text=title, line=line_no))

    i = fm_end
    while i < len(lines):
        line = lines[i]
        line_no = i + 1
        fence = _FENCE.match(line)
        if in_fence is not None:
            if fence and fence.group(1)[0] == in_fence[0] and len(fence.group(1)) >= len(in_fence):
                in_fence = None
            current.lines.append(line)
            i += 1
            continue
        if fence:
            in_fence = fence.group(1)
            current.lines.append(line)
            i += 1
            continue

        atx = _ATX.match(line)
        if atx:
            start_section(len(atx.group(1)), _clean_heading(atx.group(2)), line_no)
            current.lines.append(line)
            current.heading_lines = 1
            i += 1
            continue

        # Setext heading: a non-blank paragraph line followed by === or ---.
        if (
            i + 1 < len(lines)
            and line.strip()
            and not line.lstrip().startswith(("-", "*", "+", ">", "|"))
            and (not current.lines or not current.lines[-1].strip())
        ):
            nxt = lines[i + 1]
            level = 1 if _SETEXT_H1.match(nxt) else 2 if _SETEXT_H2.match(nxt) else 0
            if level:
                start_section(level, _clean_heading(line), line_no)
                current.lines.extend([line, nxt])
                current.heading_lines = 2
                i += 2
                continue

        current.lines.append(line)
        i += 1

    sections.append(current)
    return [s for s in sections if s.lines], headings, fm_title


def _blocks(section: Section) -> list[list[tuple[int, str]]]:
    """Group a section's lines into blocks (paragraphs / fenced code) of numbered lines."""
    blocks: list[list[tuple[int, str]]] = []
    buf: list[tuple[int, str]] = []
    in_fence: str | None = None
    heading_end = section.start_line + section.heading_lines - 1
    for offset, line in enumerate(section.lines):
        line_no = section.start_line + offset
        fence = _FENCE.match(line)
        if in_fence is None and fence:
            in_fence = fence.group(1)
        elif in_fence is not None and fence and fence.group(1)[0] == in_fence[0]:
            in_fence = None
            buf.append((line_no, line))
            continue
        if in_fence is None and not line.strip():
            if buf and buf[-1][0] <= heading_end:
                continue  # keep a heading attached to the paragraph that follows it
            if buf:
                blocks.append(buf)
                buf = []
            continue
        buf.append((line_no, line))
    if buf:
        blocks.append(buf)
    return blocks


@dataclass
class _Line:
    number: int
    text: str


def _section_lines(section: Section, chunk_size: int) -> list[list[_Line]]:
    """Return blocks as lists of numbered lines, hard-splitting over-long lines."""
    result: list[list[_Line]] = []
    for block in _blocks(section):
        numbered: list[_Line] = []
        for n, raw in block:
            if len(raw) <= chunk_size:
                numbered.append(_Line(n, raw))
            else:
                for pos in range(0, len(raw), chunk_size):
                    numbered.append(_Line(n, raw[pos : pos + chunk_size]))
        result.append(numbered)
    return result


def _length(lines: list[_Line]) -> int:
    return sum(len(line.text) for line in lines) + max(len(lines) - 1, 0)


def _render(lines: list[_Line], section: Section) -> str:
    """Rebuild chunk text exactly as it appears in the source, including blank lines."""
    parts: list[str] = []
    prev: _Line | None = None
    for line in lines:
        if prev is not None:
            if line.number == prev.number:
                pass  # continuation of a hard-split long line
            else:
                gap = section.lines[
                    prev.number - section.start_line + 1 : line.number - section.start_line
                ]
                parts.append("\n" + "".join(g + "\n" for g in gap))
        parts.append(line.text)
        prev = line
    return "".join(parts)


def chunk_section(section: Section, chunk_size: int, overlap: int) -> list[list[_Line]]:
    """Pack a section's lines into chunks of <= chunk_size characters (line-granular).

    Paragraphs are kept together when they fit. ``fresh`` counts lines added since the
    last emitted chunk so an overlap tail alone is never emitted as a duplicate chunk.
    """
    chunks: list[list[_Line]] = []
    current: list[_Line] = []
    fresh = 0

    def flush() -> None:
        nonlocal current, fresh
        if fresh > 0 and any(line.text.strip() for line in current):
            chunks.append(current)
            tail: list[_Line] = []
            for line in reversed(current):
                candidate = [line, *tail]
                if _length(candidate) > overlap or len(candidate) >= len(current):
                    break
                tail = candidate
            current = tail
        else:
            current = []
        fresh = 0

    for block in _section_lines(section, chunk_size):
        if fresh and _length(current + block) > chunk_size:
            flush()
        for line in block:
            if current and _length([*current, line]) > chunk_size:
                if fresh:
                    flush()
                if current and _length([*current, line]) > chunk_size:
                    current = []  # the overlap tail itself does not fit; drop it
            current.append(line)
            fresh += 1
    flush()
    return chunks


def parse_markdown(
    text: str, relative_path: str, *, chunk_size: int, chunk_overlap: int
) -> ParsedDocument:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    sections, headings, fm_title = split_sections(text)

    h1 = next((h.text for h in headings if h.level == 1), None)
    title = h1 or fm_title or PurePosixPath(relative_path).stem

    drafts: list[ChunkDraft] = []
    pending_heading_lines: Section | None = None
    for section in sections:
        is_heading_only = bool(section.path) and not any(
            line.strip() for line in section.lines[section.heading_lines :]
        )
        if is_heading_only:
            # Carry a bare heading into the next section so it isn't an empty chunk.
            if pending_heading_lines is None:
                pending_heading_lines = Section(path=section.path, start_line=section.start_line)
            gap = section.start_line - (
                pending_heading_lines.start_line + len(pending_heading_lines.lines)
            )
            pending_heading_lines.lines.extend([""] * max(gap, 0) + section.lines)
            continue
        if pending_heading_lines is not None:
            gap = section.start_line - (
                pending_heading_lines.start_line + len(pending_heading_lines.lines)
            )
            merged_lines = pending_heading_lines.lines + [""] * gap + section.lines
            section = Section(
                path=section.path,
                start_line=pending_heading_lines.start_line,
                lines=merged_lines,
                heading_lines=len(pending_heading_lines.lines) + gap + section.heading_lines,
            )
            pending_heading_lines = None

        context = " > ".join(section.path) if section.path else None
        for lines in chunk_section(section, chunk_size, chunk_overlap):
            body = _render(lines, section)
            if not body.strip():
                continue
            drafts.append(
                ChunkDraft(
                    index=len(drafts),
                    text=body,
                    heading_context=context,
                    start_line=lines[0].number,
                    end_line=lines[-1].number,
                    content_hash=sha256_text(f"{context or ''}\n{body}"),
                )
            )

    if pending_heading_lines is not None:  # document ends with bare headings
        body = "\n".join(pending_heading_lines.lines).strip()
        if body:
            drafts.append(
                ChunkDraft(
                    index=len(drafts),
                    text=body,
                    heading_context=" > ".join(pending_heading_lines.path) or None,
                    start_line=pending_heading_lines.start_line,
                    end_line=pending_heading_lines.start_line
                    + len(pending_heading_lines.lines)
                    - 1,
                    content_hash=sha256_text(body),
                )
            )
    return ParsedDocument(title=title, headings=headings, chunks=drafts)
