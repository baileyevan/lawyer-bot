"""Fusion of the candidate lists and the R16 ranking preference. Pure functions.

Full-text and vector scores are on incomparable scales, so the two lists are fused with
reciprocal rank fusion (RRF), which uses ranks only: a piece scores
`sum(1 / (RRF_K + rank))` over the lists it is in. Pieces of Authorities whose citation
was typed in the query come first. For Opinions, a small bounded factor prefers recent
Opinions and higher courts (R16); it breaks near-ties and never overrides relevance.
The constants are starting values for the Milestone 5 eval to tune.
"""

from collections.abc import Iterable, Sequence
from dataclasses import fields

from lawyer_bot.retrieval.models import Candidate, SearchResult

RRF_K = 60

# Candidate pool per route: min(max(POOL_FACTOR * k, POOL_MIN), POOL_MAX).
POOL_FACTOR = 5
POOL_MIN = 50
POOL_MAX = 200

# R16: score = fused * (1 - PREFERENCE_WEIGHT * (1 - preference)) for Opinions.
PREFERENCE_WEIGHT = 0.1
COURT_WEIGHT_SHARE = 0.5
RECENCY_SHARE = 0.5
COURT_WEIGHTS = {
    "state_supreme": 1.0,
    "state_appellate": 0.5,
    "federal_appellate": 0.5,
}
DEFAULT_COURT_WEIGHT = 0.5
RECENCY_WINDOW_YEARS = 50


def pool_size(k: int) -> int:
    """How many candidates each route returns for a search of k results."""
    return min(max(POOL_FACTOR * k, POOL_MIN), POOL_MAX)


def rrf(lists: Iterable[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal rank fusion of ranked lists of piece ids (ranks start at 1)."""
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, piece_id in enumerate(ranked, start=1):
            scores[piece_id] = scores.get(piece_id, 0.0) + 1.0 / (k + rank)
    return scores


def recency(year: object, reference_year: int) -> float:
    """1.0 for this year, falling linearly to 0 over RECENCY_WINDOW_YEARS. A missing or
    non-integer year gives 0."""
    if isinstance(year, bool) or not isinstance(year, int):
        return 0.0
    return min(max(1.0 - (reference_year - year) / RECENCY_WINDOW_YEARS, 0.0), 1.0)


def preference_factor(
    kind: str, court_level: str | None, year: object, reference_year: int
) -> float:
    """The R16 multiplier: 1.0 for Statutes and Regulations; for Opinions between
    1 - PREFERENCE_WEIGHT (old, intermediate court) and 1.0 (this year, supreme court)."""
    if kind != "opinion":
        return 1.0
    court_weight = COURT_WEIGHTS.get(court_level or "", DEFAULT_COURT_WEIGHT)
    preference = COURT_WEIGHT_SHARE * court_weight + RECENCY_SHARE * recency(year, reference_year)
    return 1.0 - PREFERENCE_WEIGHT * (1.0 - preference)


_CANDIDATE_FIELDS = [f.name for f in fields(Candidate)]


def _result(
    candidate: Candidate,
    score: float,
    keyword_rank: int | None,
    vector_rank: int | None,
    citation_match: bool,
) -> SearchResult:
    return SearchResult(
        **{name: getattr(candidate, name) for name in _CANDIDATE_FIELDS},
        score=score,
        keyword_rank=keyword_rank,
        vector_rank=vector_rank,
        citation_match=citation_match,
    )


def _ranks(rows: Sequence[Candidate]) -> dict[int, int]:
    ranks: dict[int, int] = {}
    for rank, row in enumerate(rows, start=1):
        ranks.setdefault(row.piece_id, rank)
    return ranks


def rank(
    citation_rows: Sequence[Candidate],
    keyword_rows: Sequence[Candidate],
    vector_rows: Sequence[Candidate],
    k: int,
    reference_year: int,
) -> list[SearchResult]:
    """The best k results: citation matches first (in the given order), then the fused
    and preference-adjusted score descending, then piece id ascending."""
    keyword_ranks = _ranks(keyword_rows)
    vector_ranks = _ranks(vector_rows)
    fused = rrf([list(keyword_ranks), list(vector_ranks)])
    by_id: dict[int, Candidate] = {}
    for row in [*citation_rows, *keyword_rows, *vector_rows]:
        by_id.setdefault(row.piece_id, row)

    def build(piece_id: int, citation_match: bool) -> SearchResult:
        candidate = by_id[piece_id]
        factor = preference_factor(
            candidate.kind, candidate.court_level, candidate.year, reference_year
        )
        return _result(
            candidate,
            fused.get(piece_id, 0.0) * factor,
            keyword_ranks.get(piece_id),
            vector_ranks.get(piece_id),
            citation_match,
        )

    pinned: list[SearchResult] = []
    seen: set[int] = set()
    for row in citation_rows:
        if row.piece_id not in seen:
            seen.add(row.piece_id)
            pinned.append(build(row.piece_id, True))
    rest = [build(piece_id, False) for piece_id in fused if piece_id not in seen]
    rest.sort(key=lambda result: (-result.score, result.piece_id))
    return (pinned + rest)[:k]
