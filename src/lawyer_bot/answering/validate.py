"""Checks on the model's reply (brief R1, R2): JSON shape, citations and verdicts.

The reply is untrusted. It is parsed as JSON only and only each point's `text` and
`sources` are used. A point survives only if every source id it gives is one of the
retrieved pieces, every citation-like string in its text is the citation of one of those
pieces (or, for a section number, appears in their text), it holds no link or markup,
it is supported by its sources' text (`grounding`), and it has no verdict. A deadline
point must also state a duration its sources give.
"""

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lawyer_bot.answering.grounding import has_duration, supported
from lawyer_bot.answering.prompts import MAX_SOURCE_CHARS
from lawyer_bot.evaluation.answers import verdict_check
from lawyer_bot.evaluation.questions import normalise_citation
from lawyer_bot.retrieval import SearchResult

DIRECT_LISTS: tuple[str, ...] = ("points",)
ASSESSMENT_LISTS: tuple[str, ...] = ("elements", "deadlines", "strengthens", "weakens")
MAX_POINTS_PER_LIST = 6
MAX_POINT_CHARS = 800
MAX_SOURCES_PER_POINT = 6

# "S1", and "S1(a)" or "S1 (b)(2)": a subsection of a source is still that source.
_SOURCE_ID = re.compile(r"^S(\d{1,3})(?:\s*\([0-9A-Za-z.]{1,6}\))*$")

# Section numbers such as 44-7-34, 51-12-5.1, 40-5A-1, 1950.5, 92.103 (any dash).
_NUM = r"\d+[A-Za-z]?(?:[-‐-―−]\d+[A-Za-z]?)*(?:\.\d+)*"
_SECTION = r"\s*(?:§§?\s*)?(?:Sec(?:tion)?\.?\s*)?"
# Full citations, checked by equality of `normalise_citation` keys.
FULL_CITATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?<![\w.])(?:O\.?\s?C\.?\s?G\.?\s?A\.?|Ga\.?\s+Code(?:\s+Ann\.?)?)" + _SECTION + _NUM,
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+\s+U\.?\s?S\.?\s?C\.?" + _SECTION + r"\d+[a-z]*(?:-\d+[a-z]*)?"),
    re.compile(r"\b\d+\s+C\.?\s?F\.?\s?R\.?" + _SECTION + r"\d+(?:\.\d+)?"),
    re.compile(r"\b(?:Cal|Tex)\.\s[A-Za-z.&\s]{1,40}?§§?\s*" + _NUM),
    # <volume> <reporter> <page>, e.g. 268 Ga. 735, 13 Cal. 3d 804, 687 S.W.2d 733.
    re.compile(r"\b\d{1,4}\s+(?:[A-Z][A-Za-z]{0,6}\.\s?)+(?:\d[a-z]{1,2}\s+)?\d{1,5}\b"),
)
# Section numbers without a code name: "§ 44-7-34", "Code Section 44-7-35", "Sec. 9-3-33"
# and a bare Georgia-style "44-7-35". Each must end its own source's citation or appear in
# its source's text.
SECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"§§?\s*(" + _NUM + ")"),
    re.compile(r"\b(?:Code\s+)?(?:Section|Sec\.)\s*(" + _NUM + ")", re.IGNORECASE),
    re.compile(
        r"(?<![\w.§-])(\d+[A-Z]?[-\u2010-\u2015\u2212]\d+[A-Z]?[-\u2010-\u2015\u2212]\d+(?:\.\d+)?)\b"
    ),
)
_SEC_WORD = re.compile(r"\bsec(?:tion)?\b\.?", re.IGNORECASE)
# Links come only from `source_url`: model text with a URL, a markdown link or HTML is
# dropped whole, as a statement carrying its own link did not come from the sources.
# It is matched against the NFKC form of the text, so full-width look-alikes are caught.
# "data:" and "file:" count only when a non-space follows ("data:text/html", "file:///"),
# so ordinary prose such as "personal data: name" is not dropped. A bare domain ends in
# one of the common TLDs below written all in lower or all in upper case, not followed
# by a longer word ("Cal.Gov.Code"). Citation abbreviations such as
# "Cal.Gov. Code", "Cal.Gov.Code" and "Tex.Gov't Code" capitalise only the first letter.
LINK_TLDS = ("com", "org", "net", "gov", "edu", "us", "io", "info", "law")
_TLD = "(?-i:" + "|".join([*LINK_TLDS, *(tld.upper() for tld in LINK_TLDS)]) + ")"
LINK_OR_MARKUP = re.compile(
    r"https?:|\bwww\.|javascript:|vbscript:|\bmailto:|\bdata:(?=\S)|\bfile:(?=\S)"
    r"|//[a-z0-9]"
    r"|\b[a-z0-9][a-z0-9-]*\." + _TLD + r"\b(?!\.[a-z]{3,})"
    r"|\[[^\]]*\]\([^)]*\)|<\s*/?\s*[a-z][^>]*>",
    re.IGNORECASE,
)


def has_link_or_markup(text: str) -> bool:
    """Whether the text, in NFKC form, holds a link, a bare domain, markdown or HTML."""
    return LINK_OR_MARKUP.search(unicodedata.normalize("NFKC", text)) is not None


@dataclass(frozen=True)
class Point:
    """A statement that passed every check, with the 0-based indexes of its sources."""

    text: str
    sources: tuple[int, ...]


@dataclass(frozen=True)
class ParsedReply:
    insufficient: bool
    lists: dict[str, list[Any]]


@dataclass
class CheckedReply:
    lists: dict[str, list[Point]] = field(default_factory=dict)
    dropped: int = 0

    @property
    def total(self) -> int:
        return sum(len(points) for points in self.lists.values())


def first_json_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in the text, or None."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    return None


def parse_reply(text: str, list_names: Sequence[str]) -> ParsedReply | None:
    """The reply's `insufficient` flag and lists, or None when it is not JSON of the
    required shape. A missing list is empty; at least one must be present unless
    `insufficient` is true."""
    data = first_json_object(text)
    if data is None:
        return None
    insufficient = data.get("insufficient", False)
    if not isinstance(insufficient, bool):
        return None
    lists: dict[str, list[Any]] = {}
    for name in list_names:
        value = data.get(name, [])
        if not isinstance(value, list):
            return None
        lists[name] = value
    if not insufficient and not any(name in data for name in list_names):
        return None
    return ParsedReply(insufficient=insufficient, lists=lists)


def clean_text(text: str) -> str:
    """One line with no control characters, cut to MAX_POINT_CHARS."""
    text = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") else ch for ch in text
    )
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_POINT_CHARS:
        text = text[:MAX_POINT_CHARS].rstrip() + "…"
    return text


def _source_indexes(raw: object, count: int) -> tuple[int, ...] | None:
    """0-based indexes for the point's source ids, or None if any id is unknown."""
    if isinstance(raw, str):
        raw = raw.split(",")  # "S1" or "S1, S2"
    if not isinstance(raw, list) or not raw or len(raw) > MAX_SOURCES_PER_POINT:
        return None
    indexes: list[int] = []
    for item in raw:
        if not isinstance(item, str):
            return None
        match = _SOURCE_ID.match(item.strip().strip("[]").strip().upper())
        if match is None or not 1 <= int(match.group(1)) <= count:
            return None
        index = int(match.group(1)) - 1
        if index not in indexes:
            indexes.append(index)
    return tuple(indexes)


def _bare_matches(section_key: str, citation_key: str) -> bool:
    if not section_key or not citation_key.endswith(section_key):
        return False
    before = citation_key[: -len(section_key)]
    return not before or not (before[-1].isdigit() or before[-1] in "-.")


def citations_in(text: str) -> tuple[list[str], list[str]]:
    """The full citations and the section numbers without a code name in the text."""
    taken: list[tuple[int, int]] = []

    def free(match: re.Match[str]) -> bool:
        if any(match.start() < end and start < match.end() for start, end in taken):
            return False
        taken.append(match.span())
        return True

    full = [m.group() for p in FULL_CITATION_PATTERNS for m in p.finditer(text) if free(m)]
    sections = [m.group(1) for p in SECTION_PATTERNS for m in p.finditer(text) if free(m)]
    return full, sections


def _in_text(section_key: str, texts: Sequence[str]) -> bool:
    pattern = re.compile(r"(?<![\w.-])" + re.escape(section_key) + r"(?![\w-]|\.\d)")
    return any(pattern.search(text) for text in texts)


def citations_agree(
    text: str, own_citations: Sequence[str], source_texts: Sequence[str] = ()
) -> bool:
    """Whether every citation-like string in the text is one of the given citations. A
    section number without a code name may instead appear in the sources' text."""
    keys = [normalise_citation(citation) for citation in own_citations]
    full, sections = citations_in(text)
    for citation in full:
        if normalise_citation(_SEC_WORD.sub(" ", citation)) not in keys:
            return False
    texts = [_flat(t) for t in source_texts]
    for section in sections:
        section_key = normalise_citation(section)
        if not any(_bare_matches(section_key, key) for key in keys) and not _in_text(
            section_key, texts
        ):
            return False
    return True


_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"))


def _flat(text: str) -> str:
    """Source text with one kind of dash and in lower case, for finding section numbers."""
    return text.casefold().translate(_DASHES)


def check_points(parsed: ParsedReply, results: Sequence[SearchResult]) -> CheckedReply:
    """Keep the points that cite retrieved pieces, agree with their citations, are
    supported by their sources' text and hold no verdict. Every other point is dropped
    and counted."""
    checked = CheckedReply()
    for name, items in parsed.lists.items():
        kept: list[Point] = []
        for item in items:
            point = _check_point(item, results)
            if point is not None and name == "deadlines" and not has_duration(point.text):
                point = None  # a deadline with no duration from the sources says nothing
            if point is None or len(kept) >= MAX_POINTS_PER_LIST:
                checked.dropped += 1
            else:
                kept.append(point)
        checked.lists[name] = kept
    return checked


def _check_point(item: object, results: Sequence[SearchResult]) -> Point | None:
    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
        return None
    text = clean_text(item["text"])
    if not text:
        return None
    indexes = _source_indexes(item.get("sources"), len(results))
    if indexes is None:
        return None
    if has_link_or_markup(text):
        return None
    source_texts = [source_text(results[i]) for i in indexes]
    if not citations_agree(text, [results[i].citation for i in indexes], source_texts):
        return None
    if not supported(text, source_texts):
        return None
    if verdict_check(text):
        return None
    return Point(text=text, sources=indexes)


def source_text(result: SearchResult) -> str:
    """What the model saw of a source: its citation, title and text (cut as in the prompt)."""
    return " ".join(
        part for part in (result.citation, result.title or "", result.text[:MAX_SOURCE_CHARS])
    )
