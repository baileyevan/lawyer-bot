"""Parse O.C.G.A. title ODT files into one record per Statute section.

The files mark each section with a heading (`44-7-34. Heading.`) followed by a `Text`
paragraph, the statutory text, a `History` paragraph with the history line, and an
`Annotations` paragraph followed by editorial notes. Tables of contents repeat the
headings without a `Text` marker. Automatic style names (`P2`, `P7`, ...) differ between
files, so parsing keys on paragraph text and order only.

The ODT is untrusted input: only `content.xml` is read, in memory, with a size cap, and
documents that declare a DTD are refused (no entity expansion or external fetching).
"""

import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

from lawyer_bot.ingest.errors import IngestError
from lawyer_bot.ingest.models import StatuteSection

TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
P_TAG = f"{{{TEXT_NS}}}p"
H_TAG = f"{{{TEXT_NS}}}h"
S_TAG = f"{{{TEXT_NS}}}s"
TAB_TAG = f"{{{TEXT_NS}}}tab"
BREAK_TAG = f"{{{TEXT_NS}}}line-break"
NOTE_TAG = f"{{{TEXT_NS}}}note"

MAX_CONTENT_BYTES = 200 * 1024 * 1024

SECTION_RE = re.compile(r"^(\d+[A-Z]?-\d+[A-Z]?-\d+(?:\.\d+)?)\.\s+(.*)$")
# Hierarchy headings, e.g. "CHAPTER 7 Landlord and Tenant" or "Article 2 Security Deposits".
# The keyword's case varies between levels and files. A heading never ends with a period,
# which tells it apart from annotation sentences such as "Part 1 of this article was ...".
LEVEL_RE = re.compile(
    r"^(TITLE|CHAPTER|ARTICLE|PART|SUBPART)\s+(\d+[A-Z]?)\s+(\S.*[^.\s])$", re.IGNORECASE
)
LEVELS = ("TITLE", "CHAPTER", "ARTICLE", "PART", "SUBPART")
DEAD_HEADING_RE = re.compile(r"^\[(Repealed|Reserved|Expired|Redesignated|Renumbered)\b", re.I)
DEAD_TEXT_RE = re.compile(r"^(Reserved|Repealed)\b[.\s]")
HISTORY_PREFIX_RE = re.compile(r"^History\.\s*")

TEXT_MARKER = "Text"
HISTORY_MARKER = "History"
ANNOTATIONS_MARKER = "Annotations"


@dataclass
class ParseStats:
    parsed: int = 0
    skipped: int = 0  # repealed, reserved or empty
    duplicates: int = 0
    warnings: list[str] = field(default_factory=list)


def citation_for(number: str) -> str:
    """The canonical citation (ADR 0002), e.g. `O.C.G.A. § 44-7-34`."""
    return f"O.C.G.A. § {number}"


def _paragraph_text(element: ET.Element) -> str:
    pieces: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.text:
            pieces.append(node.text)
        for child in node:
            if child.tag == S_TAG:
                count = child.get(f"{{{TEXT_NS}}}c", "1")
                pieces.append(" " * (int(count) if count.isdigit() else 1))
            elif child.tag in (TAB_TAG, BREAK_TAG):
                pieces.append(" ")
            elif child.tag != NOTE_TAG:
                walk(child)
            if child.tail:
                pieces.append(child.tail)

    walk(element)
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def read_paragraphs(path: Path) -> list[str]:
    """The text of every paragraph and heading in the ODT, in document order."""
    try:
        with zipfile.ZipFile(path) as archive:
            try:
                info = archive.getinfo("content.xml")
            except KeyError:
                raise IngestError(f"{path.name} has no content.xml; not an ODT file") from None
            if info.file_size > MAX_CONTENT_BYTES:
                raise IngestError(f"{path.name}: content.xml is larger than the size limit")
            with archive.open(info) as member:
                content = member.read(MAX_CONTENT_BYTES + 1)
    except zipfile.BadZipFile as exc:
        raise IngestError(f"{path.name} is not a valid ODT (zip) file") from exc
    except OSError as exc:
        raise IngestError(f"cannot read {path.name}: {exc.strerror or exc}") from exc
    if len(content) > MAX_CONTENT_BYTES:
        raise IngestError(f"{path.name}: content.xml is larger than the size limit")
    if b"<!DOCTYPE" in content or b"<!ENTITY" in content:
        raise IngestError(f"{path.name}: content.xml declares a DTD, which is not allowed")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise IngestError(f"{path.name}: content.xml is not well-formed XML ({exc})") from exc
    return [_paragraph_text(el) for el in root.iter() if el.tag in (P_TAG, H_TAG)]


def _level_label(keyword: str, number: str, name: str) -> str:
    return f"{keyword.capitalize()} {number} {name}"


def _next_nonempty(paragraphs: list[str], index: int) -> str | None:
    for text in paragraphs[index + 1 :]:
        if text:
            return text
    return None


@dataclass
class _Open:
    number: str
    heading: str
    levels: dict[str, tuple[str, str]]
    text: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)


def parse_paragraphs(
    paragraphs: list[str], source_file: str, stats: ParseStats
) -> list[StatuteSection]:
    """Turn the paragraphs of one title into sections. Updates `stats.parsed/skipped`."""
    sections: list[StatuteSection] = []
    levels: dict[str, tuple[str, str]] = {}  # keyword -> (number, label)
    current: _Open | None = None
    # None | "pre_text" | "no_text" | "text" | "history" | "annotations"
    mode: str | None = None

    def close() -> None:
        nonlocal current
        if current is None:
            return
        open_section, current = current, None
        text = "\n".join(open_section.text).strip()
        if not text or DEAD_HEADING_RE.match(open_section.heading) or DEAD_TEXT_RE.match(text):
            stats.skipped += 1
            return
        stats.parsed += 1
        sections.append(_build(open_section, text, source_file))

    for index, para in enumerate(paragraphs):
        section_match = SECTION_RE.match(para)
        if section_match:
            following = _next_nonempty(paragraphs, index)
            if following in (TEXT_MARKER, HISTORY_MARKER):
                close()
                current = _Open(
                    number=section_match.group(1),
                    heading=section_match.group(2).strip(),
                    levels=dict(levels),
                )
                # A heading followed straight by History has no text: repealed or reserved.
                mode = "pre_text" if following == TEXT_MARKER else "no_text"
                continue

        if para == TEXT_MARKER:
            if current is not None and mode == "pre_text":
                mode = "text"
            continue
        if para == HISTORY_MARKER:
            mode = "history" if current is not None else None
            continue
        if para == ANNOTATIONS_MARKER:
            mode = "annotations"
            continue

        level_match = LEVEL_RE.match(para)
        # Inside section text, only an all-capitals keyword ends the section, so a sentence
        # such as "Article 3 Notice Requirements" in the text cannot.
        if level_match and (mode != "text" or level_match.group(1).isupper()):
            close()
            keyword, number, name = level_match.groups()
            keyword = keyword.upper()
            depth = LEVELS.index(keyword)
            for deeper in LEVELS[depth:]:
                levels.pop(deeper, None)
            levels[keyword] = (number, _level_label(keyword, number, name))
            mode = None
            continue

        if not para or current is None:
            continue
        if mode == "text":
            current.text.append(para)
        elif mode == "history":
            # The history line is a single paragraph; anything after it is not the Statute.
            current.history.append(HISTORY_PREFIX_RE.sub("", para))
            mode = None

    close()
    return sections


def _build(open_section: _Open, text: str, source_file: str) -> StatuteSection:
    number = open_section.number
    title_number, _middle, section_number = number.split("-", 2)
    levels = open_section.levels
    hierarchy = ["Georgia"]
    if "TITLE" not in levels:
        hierarchy.append(f"Title {title_number}")
    hierarchy.extend(label for keyword in LEVELS if (label := levels.get(keyword, ("", ""))[1]))
    hierarchy.append(f"§ {number}")

    def num(keyword: str) -> str | None:
        return levels[keyword][0] if keyword in levels else None

    history = " ".join(h for h in open_section.history if h).strip() or None
    return StatuteSection(
        citation=citation_for(number),
        number=number,
        heading=open_section.heading,
        text=text,
        history=history,
        hierarchy=hierarchy,
        title=title_number,
        chapter=num("CHAPTER"),
        article=num("ARTICLE"),
        part=num("PART"),
        section=section_number,
        source_file=source_file,
    )


def parse_title_file(path: Path, stats: ParseStats) -> list[StatuteSection]:
    return parse_paragraphs(read_paragraphs(path), path.name, stats)


def parse_release(paths: Iterable[Path]) -> tuple[list[StatuteSection], ParseStats]:
    """Parse every title file of a release. A repeated citation keeps its first occurrence."""
    stats = ParseStats()
    seen: set[str] = set()
    kept: list[StatuteSection] = []
    for path in paths:
        for section in parse_title_file(path, stats):
            if section.citation in seen:
                stats.duplicates += 1
                stats.warnings.append(
                    f"duplicate citation {section.citation} in {path.name}; keeping the first"
                )
                continue
            seen.add(section.citation)
            kept.append(section)
    return kept, stats
