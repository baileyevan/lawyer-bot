"""The rows retrieval works with: a candidate piece, and a ranked search result."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Candidate:
    """A retrievable piece with the fields of its Authority that are shown or ranked on.

    `case_name`, `court`, `court_level` and `year` are None for Statutes and Regulations.
    """

    piece_id: int
    authority_id: int
    position: int
    text: str
    kind: str
    jurisdiction: str
    citation: str
    title: str | None
    source_url: str
    as_of_date: date
    case_name: str | None = None
    court: str | None = None
    court_level: str | None = None
    year: int | None = None


@dataclass(frozen=True)
class SearchResult:
    """One ranked piece. `source_url` and `as_of_date` let an answer cite it (R2, R3).

    `keyword_rank` and `vector_rank` are the piece's 1-based places in the full-text and
    vector candidate lists (None when absent). `citation_match` is True when the query
    typed the Authority's citation; such pieces are ranked first.
    """

    piece_id: int
    authority_id: int
    position: int
    text: str
    kind: str
    jurisdiction: str
    citation: str
    title: str | None
    source_url: str
    as_of_date: date
    case_name: str | None
    court: str | None
    court_level: str | None
    year: int | None
    score: float
    keyword_rank: int | None
    vector_rank: int | None
    citation_match: bool
