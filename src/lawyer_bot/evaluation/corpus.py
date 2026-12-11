"""Which expected Authorities are in the Corpus (brief R25, R26; ADR 0002).

A `CorpusIndex` maps (kind, normalised citation) to the Authority's id and overruled flag.
An expected Authority that is absent is "not loaded": a visible gap in the Corpus, not a
retrieval miss. One that is marked overruled cannot be retrieved (R12).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import psycopg

from lawyer_bot.evaluation.questions import normalise_citation

ExpectedStatus = Literal["available", "not_loaded", "overruled"]
STATUSES: tuple[ExpectedStatus, ...] = ("available", "not_loaded", "overruled")

# One read-only query, no user input. Parallel citations are read only for Opinions, and
# only when metadata.citations is a JSON array (its non-string items are skipped below).
CORPUS_INDEX_SQL = """
SELECT id, kind, citation, overruled,
       CASE
           WHEN kind = 'opinion' AND jsonb_typeof(metadata->'citations') = 'array'
           THEN metadata->'citations'
           ELSE '[]'::jsonb
       END AS parallel_citations
FROM authority
ORDER BY id
"""

# What the Corpus holds, for the published results (R27). A constant, read-only query with
# no user input; it runs on the evaluation's read-only connection.
CORPUS_SCOPE_SQL = (
    "SELECT jurisdiction, kind, count(*), min(as_of_date), max(as_of_date) "
    "FROM authority GROUP BY 1, 2 ORDER BY 1, 2"
)


@dataclass(frozen=True)
class IndexedAuthority:
    authority_id: int
    overruled: bool


@dataclass(frozen=True)
class AuthorityRow:
    """What the index needs about one Authority."""

    authority_id: int
    kind: str
    citation: str
    overruled: bool = False
    parallel_citations: tuple[str, ...] = ()


class CorpusIndex:
    """(kind, normalised citation) -> (authority_id, overruled).

    An Authority's own citation wins over another's parallel citation; otherwise the
    Authority with the lowest id wins.
    """

    def __init__(self, rows: Iterable[AuthorityRow] = ()) -> None:
        rows = sorted(rows, key=lambda row: row.authority_id)
        self._entries: dict[tuple[str, str], IndexedAuthority] = {}
        for row in rows:
            self._entries.setdefault(
                (row.kind, normalise_citation(row.citation)),
                IndexedAuthority(row.authority_id, row.overruled),
            )
        for row in rows:
            for citation in row.parallel_citations:
                self._entries.setdefault(
                    (row.kind, normalise_citation(citation)),
                    IndexedAuthority(row.authority_id, row.overruled),
                )

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, kind: str, citation: str) -> IndexedAuthority | None:
        return self._entries.get((kind, normalise_citation(citation)))

    def status(self, kind: str, citation: str) -> ExpectedStatus:
        entry = self.lookup(kind, citation)
        if entry is None:
            return "not_loaded"
        return "overruled" if entry.overruled else "available"

    def resolve_any(self, citation: str) -> IndexedAuthority | None:
        """The Authority with this citation whatever its kind, preferring one not
        overruled. For citations in answers, which carry no kind."""
        key = normalise_citation(citation)
        found = [entry for (_, cited), entry in self._entries.items() if cited == key]
        if not found:
            return None
        return min(found, key=lambda entry: (entry.overruled, entry.authority_id))


def _strings(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str) and item.strip())


def load_corpus_index(conn: psycopg.Connection) -> CorpusIndex:
    """Build the index with one SELECT over `authority`."""
    rows = conn.execute(CORPUS_INDEX_SQL).fetchall()
    return CorpusIndex(
        AuthorityRow(
            authority_id=authority_id,
            kind=kind,
            citation=citation,
            overruled=bool(overruled),
            parallel_citations=_strings(parallel),
        )
        for authority_id, kind, citation, overruled, parallel in rows
    )


@dataclass(frozen=True)
class ScopeRow:
    """How many Authorities of one kind a Jurisdiction has, and their As-of Dates."""

    jurisdiction: str
    kind: str
    count: int
    min_as_of: date | None
    max_as_of: date | None


def load_corpus_scope(conn: psycopg.Connection) -> tuple[ScopeRow, ...]:
    """Authority counts by Jurisdiction and kind, with one read-only SELECT."""
    rows = conn.execute(CORPUS_SCOPE_SQL).fetchall()
    return tuple(
        ScopeRow(
            jurisdiction=jurisdiction,
            kind=kind,
            count=int(count),
            min_as_of=min_as_of,
            max_as_of=max_as_of,
        )
        for jurisdiction, kind, count, min_as_of, max_as_of in rows
    )
