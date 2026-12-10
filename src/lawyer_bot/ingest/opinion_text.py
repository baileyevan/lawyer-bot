"""Opinion text: HTML or plain text to paragraphs, paragraphs to pieces (R11), and the
overrule statements an Opinion makes about the Opinions it links to (R12).

HTML from the source is only parsed to text with the stdlib `html.parser`. It is never
rendered or executed, and piece text is plain text.
"""

import re
from dataclasses import dataclass
from html.parser import HTMLParser

# Controlling Opinion types (the source's own spelling). Dissents, concurrences and
# other types are never kept (ADR 0001).
CONTROLLING_TYPES = ("010combined", "015unamimous", "020lead", "025plurality")
# The first non-empty field is the text source.
TEXT_FIELDS = (
    "html_with_citations",
    "html_columbia",
    "html_lawbox",
    "xml_harvard",
    "html",
    "plain_text",
)
BLOCK_TAGS = frozenset(
    {"p", "blockquote", "li", "h1", "h2", "h3", "h4", "h5", "h6", "div"}
    | {"ul", "ol", "table", "tr", "td", "th", "section", "article", "center"}
    | {"opinion", "author", "footnote", "headmatter"}
)
SKIP_TAGS = frozenset({"script", "style", "page-number", "head", "title"})
STAR_PAGE_RE = re.compile(r"(?<![\w*])\*{1,2}\d{1,5}(?!\w)")
BLANK_LINE_RE = re.compile(r"\n[ \t\r\f\v]*\n")
OPINION_HREF_RE = re.compile(r"^/opinion/(\d+)/")
MARK_OPEN, MARK_CLOSE = "", ""
MARK_RE = re.compile(MARK_OPEN + r"(\d+)" + MARK_CLOSE)
MAX_SENTENCE_CHARS = 300


def collapse(text: str) -> str:
    """Remove star-pagination markers and collapse whitespace."""
    return " ".join(STAR_PAGE_RE.sub(" ", text).split())


class _Paragraphs(HTMLParser):
    """Collects paragraphs from block elements. Linked Opinion citations
    (`<a href="/opinion/<cluster_id>/...">`) become markers when `mark_links` is set.

    `<pre>` is not a block: CourtListener closes and reopens `<pre class="inline">`
    around every linked citation, so consecutive pre segments and the inline citations
    between them are joined, and split into paragraphs only at blank lines."""

    def __init__(self, mark_links: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.mark_links = mark_links
        self.paragraphs: list[str] = []
        self.links: list[tuple[int, str]] = []  # (cluster_id, anchor text) by marker number
        self._buffer: list[str] = []
        self._skip: list[str] = []  # open tags whose content is dropped
        self._pre = False  # the buffer holds preformatted text (split at blank lines)
        self._link: int | None = None
        self._link_text: list[str] = []

    def _flush(self) -> None:
        text = "".join(self._buffer)
        self._buffer = []
        parts = BLANK_LINE_RE.split(text) if self._pre else [text]
        self._pre = False
        for part in parts:
            cleaned = collapse(part)
            if cleaned:
                self.paragraphs.append(cleaned)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip:
            if tag == self._skip[-1]:
                self._skip.append(tag)
            return
        classes = (dict(attrs).get("class") or "").split()
        if tag in SKIP_TAGS or (tag == "span" and "star-pagination" in classes):
            self._skip.append(tag)
            return
        if tag in BLOCK_TAGS:
            self._flush()
        elif tag == "pre":
            if not self._pre:
                self._flush()
                self._pre = True
        elif tag == "br":
            self._buffer.append("\n")
        elif tag == "a" and self.mark_links:
            match = OPINION_HREF_RE.match(dict(attrs).get("href") or "")
            if match:
                self._link = int(match.group(1))
                self._link_text = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br" and not self._skip:
            self._buffer.append("\n")
        elif tag in BLOCK_TAGS and not self._skip:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if self._skip:
            if tag == self._skip[-1]:
                self._skip.pop()
            return
        if tag in BLOCK_TAGS:
            self._flush()
        elif tag == "a" and self._link is not None:
            text = " ".join("".join(self._link_text).split())
            self.links.append((self._link, text))
            self._buffer.append(f" {MARK_OPEN}{len(self.links) - 1}{MARK_CLOSE} ")
            self._link = None

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        data = data.replace(MARK_OPEN, "").replace(MARK_CLOSE, "")
        if self._link is not None:
            self._link_text.append(data)
        else:
            self._buffer.append(data)

    def finish(self) -> list[str]:
        self.close()
        if self._link is not None:
            self._buffer.append("".join(self._link_text))
            self._link = None
        self._flush()
        return self.paragraphs


def html_paragraphs(html: str) -> list[str]:
    parser = _Paragraphs(mark_links=False)
    parser.feed(html)
    return parser.finish()


def plain_paragraphs(text: str) -> list[str]:
    return [p for p in (collapse(part) for part in BLANK_LINE_RE.split(text)) if p]


def opinion_paragraphs(fields: dict[str, str]) -> tuple[str | None, list[str]]:
    """The text source field and its paragraphs (empty if every field is empty)."""
    for name in TEXT_FIELDS:
        value = fields.get(name) or ""
        if value.strip():
            if name == "plain_text":
                return name, plain_paragraphs(value)
            return name, html_paragraphs(value)
    return None, []


# --- pieces ---


@dataclass(frozen=True)
class PieceDraft:
    paragraph_start: int
    paragraph_end: int
    text: str  # the paragraphs only; the header is added by piece_text()


SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split one paragraph at sentence ends into parts of at most `max_chars`, falling
    back to word and then character boundaries. Joining the parts with spaces gives the
    paragraph back."""
    units: list[str] = []
    for sentence in SENTENCE_END_RE.split(paragraph):
        if len(sentence) <= max_chars:
            units.append(sentence)
            continue
        for word in sentence.split(" "):
            if len(word) <= max_chars:
                units.append(word)
            else:
                units.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
    parts: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + 1 + len(unit) > max_chars:
            parts.append(current)
            current = unit
        else:
            current = f"{current} {unit}" if current else unit
    if current:
        parts.append(current)
    return parts


def group_paragraphs(paragraphs: list[str], max_chars: int, min_chars: int) -> list[PieceDraft]:
    """Group whole paragraphs in order into pieces of at most `max_chars`.

    A piece is closed when the next paragraph would push it over the limit. A paragraph
    over the limit is split at sentence ends. A last piece under `min_chars` is merged
    into the previous one. Paragraphs are separated by a blank line; parts of one split
    paragraph by a space.
    """
    units: list[tuple[int, str]] = []
    for index, paragraph in enumerate(paragraphs):
        if len(paragraph) <= max_chars:
            units.append((index, paragraph))
        else:
            units.extend((index, part) for part in _split_long(paragraph, max_chars))

    groups: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    length = 0
    for index, text in units:
        added = len(text) + (2 if current else 0)
        if current and length + added > max_chars:
            groups.append(current)
            current, length, added = [], 0, len(text)
        current.append((index, text))
        length += added
    if current:
        groups.append(current)
    if len(groups) > 1 and _joined_length(groups[-1]) < min_chars:
        last = groups.pop()
        groups[-1].extend(last)
    return [PieceDraft(group[0][0], group[-1][0], _join_units(group)) for group in groups if group]


def _joined_length(group: list[tuple[int, str]]) -> int:
    return len(_join_units(group))


def _join_units(group: list[tuple[int, str]]) -> str:
    out: list[str] = []
    previous: int | None = None
    for index, text in group:
        if out:
            out.append(" " if index == previous else "\n\n")
        out.append(text)
        previous = index
    return "".join(out)


def piece_header(case_name: str, citation: str, court_citation: str, year: int | None) -> str:
    """`<case name>, <citation> (<court citation string> <year>)`."""
    parenthetical = " ".join(part for part in (court_citation, str(year or "")) if part)
    return (
        f"{case_name}, {citation} ({parenthetical})"
        if parenthetical
        else (f"{case_name}, {citation}")
    )


def piece_text(header: str, body: str) -> str:
    return f"{header}\n\n{body}"


# --- overrule statements (R12) ---

PASSIVE_RE = re.compile(
    r"(?:\bis|\bare|\bwas|\bwere|\bbeen|\bhereby|,|\()\s*(?:overruled|disapproved|abrogated)\b",
    re.IGNORECASE,
)
ACTIVE_RE = re.compile(r"\bwe (?:hereby |expressly |now )?(?:overrule|disapprove)", re.IGNORECASE)
NEGATION_RE = re.compile(
    r"(?:\bnot|\bnever|n't)\s+(?!hesitate\b)(?:\w+\s+){0,2}(?:overrul|disapprov|abrogat)"
    r"|declined? to overrule"
    r"|\b(?:asks?|asked|asking|urges?|urged|urging|invites?|invited|inviting|requests?"
    r"|requested|requesting|contends?|argues?)\b[^.]{0,60}?\b(?:overrule|disapprove)"
    r"|should be overruled|would overrule|need not overrule",
    re.IGNORECASE,
)
# Between a passive target and its verb only citation residue may stand, such as a
# pinpoint or year: "<cite> (1990), overruled". A longer gap, or one naming a ruling on a
# motion, objection and the like, means the verb is about something else.
MAX_PASSIVE_GAP = 60
# The progeny formula joins later Opinions to the target, not a new clause: "<cite> and its
# progeny are overruled". It is removed from the gap before the conjunction check.
PROGENY_RE = re.compile(
    r"\band\s+(?:(?:its|their)\s+progeny|(?:similar|other|related)\s+cases"
    r"|cases\s+(?:like|following)\s+(?:it|them))\b",
    re.IGNORECASE,
)
PROCEDURAL_RE = re.compile(
    r"\b(?:motions?|objections?|exceptions?|demurrers?|pleas?|requests?|assignments?"
    r"|enumerations?|grounds?|points?|but|and|which|whose|when|where|because)\b",
    re.IGNORECASE,
)
# "Brown, 260 Ga. 5 (1995), overruled Smith": the verb has an object, so the Opinion
# before it is the overruling one, not the overruled one.
TRANSITIVE_RE = re.compile(
    r"\s+(?!by\b|on\b|in\b|to\b|as\b|insofar\b|sub\b)[A-Z" + MARK_OPEN + r"]"
)
PARTIAL_RE = re.compile(r"on other grounds|in part|to the extent", re.IGNORECASE)
_BOUNDARY_RE = re.compile(r"[.!?][\"'”)\]]*\s+")
_NEXT_START_RE = re.compile(r"[\"'“(\[]*[A-Z" + MARK_OPEN + r"]")
ABBREVIATIONS = frozenset(
    "v vs inc co corp ltd no nos id ibid cf ga cal tex app ct supp rptr f fed "
    "mr mrs ms dr jr sr st art sec stat ann ed cir dist ex rel ry assn bros dept gen "
    "govt hosp ins mfg mut natl prof univ op atty comm cert pet rev sup civ proc evid "
    "jur amend seq al etc p pp n nn ch cl par subd tit fla ala miss la okla ark ariz "
    "colo conn del ind kan ky md mass mich minn mo mont neb nev pa tenn vt va wash "
    "wis wyo 2d 3d 4th 5th cty twp".split()
)


@dataclass(frozen=True)
class OverruleStatement:
    target_cluster_id: int
    form: str  # "active" or "passive"
    scope: str  # "full" or "partial"
    sentence: str

    def to_dict(self) -> dict[str, object]:
        return {
            "target_cluster_id": self.target_cluster_id,
            "form": self.form,
            "scope": self.scope,
            "sentence": self.sentence,
        }


def split_sentences(paragraph: str) -> list[str]:
    """Split at `.`, `!` or `?` followed by a capitalised word, but not after common
    legal abbreviations (`v.`, `Ga.`, `App.`) or initials."""
    sentences: list[str] = []
    start = 0
    for match in _BOUNDARY_RE.finditer(paragraph):
        if not _NEXT_START_RE.match(paragraph, match.end()):
            continue
        before = paragraph[start : match.start()].rsplit(None, 1)
        word = before[-1].lstrip("(\"'[").lower() if before else ""
        if not word or (len(word) == 1 and word.isalpha()) or word in ABBREVIATIONS or "." in word:
            continue
        sentences.append(paragraph[start : match.end()].strip())
        start = match.end()
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _readable(sentence: str, links: list[tuple[int, str]]) -> str:
    text = MARK_RE.sub(lambda m: links[int(m.group(1))][1], sentence)
    text = " ".join(text.split())
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    return text if len(text) <= MAX_SENTENCE_CHARS else text[: MAX_SENTENCE_CHARS - 1] + "…"


def overrule_statements(html_with_citations: str, own_cluster_id: int) -> list[OverruleStatement]:
    """Statements in which this Opinion says a linked Opinion was (or is) overruled."""
    if not html_with_citations.strip():
        return []
    parser = _Paragraphs(mark_links=True)
    parser.feed(html_with_citations)
    paragraphs = parser.finish()
    links = parser.links
    found: list[OverruleStatement] = []
    seen: set[tuple[int, str]] = set()
    for paragraph in paragraphs:
        if MARK_OPEN not in paragraph:
            continue
        for sentence in split_sentences(paragraph):
            if MARK_OPEN not in sentence or NEGATION_RE.search(sentence):
                continue
            markers = [(m.start(), m.end(), int(m.group(1))) for m in MARK_RE.finditer(sentence)]
            targets: list[tuple[int, str]] = []
            for verb in PASSIVE_RE.finditer(sentence):
                before = [(end, n) for start, end, n in markers if start < verb.start()]
                if not before or TRANSITIVE_RE.match(sentence, verb.end()):
                    continue
                end, marker = before[-1]
                gap = sentence[end : verb.start()]
                core = PROGENY_RE.sub(" ", gap)
                if len(gap) <= MAX_PASSIVE_GAP and not PROCEDURAL_RE.search(core):
                    targets.append((marker, "passive"))
            for verb in ACTIVE_RE.finditer(sentence):
                targets.extend((n, "active") for start, _, n in markers if start > verb.end())
            if not targets:
                continue
            scope = "partial" if PARTIAL_RE.search(sentence) else "full"
            text = _readable(sentence, links)
            for marker, form in targets:
                cluster_id = links[marker][0]
                if cluster_id == own_cluster_id or (cluster_id, form) in seen:
                    continue
                seen.add((cluster_id, form))
                found.append(OverruleStatement(cluster_id, form, scope, text))
    return found
