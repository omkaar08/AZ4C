"""Section-aware handbook parser, table linearizer, and abbreviation extractor."""
from __future__ import annotations

from dataclasses import dataclass
import re

SECTION_HEADING_RE = re.compile(r"^###\s+((?:[A-Z]\.\d+)|(?:\d+\.\d+))\s+(.+?)\s*$")
CHAPTER_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
ABBREV_LINE_RE = re.compile(r"^-\s*([A-Za-z0-9&]+)\s*:\s*(.+?)(?:\s*\(([A-Z]\.\d+|\d+\.\d+)\))?\.?\s*$")
NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


@dataclass(frozen=True)
class SectionChunk:
    """One section-level unit extracted from the Markdown handbook."""

    section_id: str
    title: str
    heading: str
    chapter: str
    text: str
    searchable_text: str
    is_superseded: bool = False
    is_reference_only: bool = False


def _normalize_numbers(text: str) -> str:
    """Produce plain numeric forms alongside formatted Indian numbers (e.g. ₹1,50,000 -> 150000)."""
    cleaned = NUMBER_COMMA_RE.sub("", text).replace("₹", " ")
    return cleaned


def _linearize_tables(body: str) -> str:
    """Convert Markdown pipe tables into searchable key-value text lines."""
    lines = body.splitlines()
    linear_rows: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            headers = [cell.strip() for cell in line.strip("|").split("|")]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                if len(cells) == len(headers):
                    pairs = [f"{h}: {c}" for h, c in zip(headers, cells) if h and c]
                    if pairs:
                        linear_rows.append(" | ".join(pairs))
                i += 1
            continue
        i += 1
    return "\n".join(linear_rows)


def _is_superseded_section(chapter: str, heading: str, body: str) -> bool:
    """Detect whether a section represents an old/superseded policy (e.g. Appendix A)."""
    chapter_lower = chapter.lower()
    heading_lower = heading.lower()
    if "appendix a" in chapter_lower or "superseded policies" in chapter_lower:
        return True
    if "(superseded" in heading_lower or "no longer in force" in body.lower():
        return True
    return False


def parse_handbook(markdown_text: str) -> list[SectionChunk]:
    """Parse the handbook Markdown into section-aware chunks, ignoring the table of contents."""
    chunks: list[SectionChunk] = []
    current_chapter = ""
    current_sid: str | None = None
    current_title = ""
    current_lines: list[str] = []
    in_contents = False

    def flush_section() -> None:
        if current_sid is None:
            return
        body = "\n".join(current_lines).strip()
        heading = f"{current_sid} {current_title}".strip()
        linear_tables = _linearize_tables(body)
        raw_searchable = "\n".join(
            part for part in (heading, current_chapter, body, linear_tables) if part
        )
        plain_numbers = _normalize_numbers(raw_searchable)
        searchable_text = f"{raw_searchable}\n{plain_numbers}"
        superseded = _is_superseded_section(current_chapter, heading, body)
        reference_only = superseded or "appendix b" in current_chapter.lower()
        chunks.append(
            SectionChunk(
                section_id=current_sid,
                title=current_title,
                heading=heading,
                chapter=current_chapter,
                text=body,
                searchable_text=searchable_text,
                is_superseded=superseded,
                is_reference_only=reference_only,
            )
        )

    for line in markdown_text.splitlines():
        chap_match = CHAPTER_HEADING_RE.match(line)
        if chap_match:
            flush_section()
            current_sid = None
            current_title = ""
            current_lines = []
            chap_name = chap_match.group(1).strip()
            in_contents = chap_name.lower() == "contents"
            if not in_contents:
                current_chapter = chap_name
            continue

        if in_contents:
            continue

        sec_match = SECTION_HEADING_RE.match(line)
        if sec_match:
            flush_section()
            current_sid = sec_match.group(1).strip()
            current_title = sec_match.group(2).strip()
            current_lines = []
            continue

        if current_sid is not None:
            current_lines.append(line)

    flush_section()
    return chunks


def extract_abbreviations(chunks: list[SectionChunk]) -> dict[str, tuple[str, str | None]]:
    """Extract abbreviation -> (expansion, target_section_id) dynamically from Appendix B."""
    mapping: dict[str, tuple[str, str | None]] = {}
    for chunk in chunks:
        if "abbreviation" not in chunk.title.lower() and "appendix b" not in chunk.chapter.lower():
            continue
        for line in chunk.text.splitlines():
            match = ABBREV_LINE_RE.match(line.strip())
            if not match:
                continue
            abbr = match.group(1).strip().lower()
            desc = match.group(2).strip()
            ref = match.group(3).strip() if match.group(3) else None
            expansion = desc.split(",")[0].strip()
            mapping[abbr] = (expansion, ref)
    return mapping
