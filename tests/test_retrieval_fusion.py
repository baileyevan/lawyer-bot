"""Milestone 4 AC4, AC9, AC10: fusion and ranking, with no database."""

from datetime import date

import pytest

from lawyer_bot.retrieval import fusion
from lawyer_bot.retrieval.fusion import pool_size, preference_factor, rank, recency, rrf
from lawyer_bot.retrieval.models import Candidate

YEAR = 2026


def piece(piece_id, kind="statute", court_level=None, year=None, citation=None):
    return Candidate(
        piece_id=piece_id,
        authority_id=1000 + piece_id,
        position=0,
        text=f"text {piece_id}",
        kind=kind,
        jurisdiction="GA",
        citation=citation or f"O.C.G.A. § 1-1-{piece_id}",
        title=None,
        source_url=f"https://example.test/{piece_id}",
        as_of_date=date(2022, 11, 1),
        case_name=f"Case {piece_id}" if kind == "opinion" else None,
        court="Court" if kind == "opinion" else None,
        court_level=court_level,
        year=year,
    )


def opinion(piece_id, court_level="state_appellate", year=2000):
    return piece(piece_id, kind="opinion", court_level=court_level, year=year)


def filler(start, count):
    return [piece(i) for i in range(start, start + count)]


# --- AC9: RRF and order ---


def test_rrf_formula():
    scores = rrf([[1, 2], [2, 3]])
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[3] == pytest.approx(1 / 62)


def test_rrf_constant():
    assert fusion.RRF_K == 60


@pytest.mark.parametrize(("k", "expected"), [(1, 50), (10, 50), (11, 55), (40, 200), (50, 200)])
def test_pool_size(k, expected):
    assert pool_size(k) == expected


def test_piece_in_both_lists_outranks_same_rank_in_one():
    a, b = piece(1), piece(2)
    results = rank([], [b, a], [a], k=10, reference_year=YEAR)
    # a is rank 2 + rank 1; b is rank 1 in keyword only.
    assert [r.piece_id for r in results] == [1, 2]
    results = rank([], [a], [b, a], k=10, reference_year=YEAR)
    assert [r.piece_id for r in results] == [1, 2]


def test_ranks_and_score_are_reported():
    a, b = piece(1), piece(2)
    first, second = rank([], [a, b], [b], k=10, reference_year=YEAR)
    assert (first.piece_id, first.keyword_rank, first.vector_rank) == (2, 2, 1)
    assert first.score == pytest.approx(1 / 62 + 1 / 61)
    assert (second.keyword_rank, second.vector_rank, second.citation_match) == (1, None, False)


def test_ties_break_by_piece_id():
    a, b = piece(7), piece(3)
    # Same rank (1) in one list each: equal scores, so lower id first, whatever the input.
    assert [r.piece_id for r in rank([], [a], [b], 10, YEAR)] == [3, 7]
    assert [r.piece_id for r in rank([], [b], [a], 10, YEAR)] == [3, 7]


def test_top_k_only():
    rows = filler(1, 30)
    results = rank([], rows, list(reversed(rows)), k=5, reference_year=YEAR)
    assert len(results) == 5


def test_empty_lists_give_no_results():
    assert rank([], [], [], 10, YEAR) == []


# --- AC4: citation pinning ---


def test_citation_matches_come_first_without_repeats():
    cited_a, cited_b = piece(50), piece(40)
    others = filler(1, 5)
    results = rank(
        [cited_a, cited_b],
        [*others, cited_b],
        [cited_a, *others],
        k=10,
        reference_year=YEAR,
    )
    ids = [r.piece_id for r in results]
    assert ids[:2] == [50, 40]  # citation order, not score order
    assert len(ids) == len(set(ids)) == 7
    assert [r.citation_match for r in results] == [True, True] + [False] * 5
    assert results[0].vector_rank == 1 and results[0].keyword_rank is None
    assert results[1].keyword_rank == 6


def test_citation_match_not_in_any_list_still_comes_first():
    cited = piece(99)
    results = rank([cited], filler(1, 3), filler(1, 3), k=2, reference_year=YEAR)
    assert [r.piece_id for r in results] == [99, 1]
    assert results[0].score == 0.0 and results[0].citation_match


# --- AC10: R16 preference ---


def test_preference_constants():
    assert fusion.PREFERENCE_WEIGHT == 0.1
    assert fusion.COURT_WEIGHTS == {
        "state_supreme": 1.0,
        "state_appellate": 0.5,
        "federal_appellate": 0.5,
    }
    assert fusion.DEFAULT_COURT_WEIGHT == 0.5
    assert fusion.RECENCY_WINDOW_YEARS == 50


@pytest.mark.parametrize(
    ("year", "expected"),
    [(2026, 1.0), (2001, 0.5), (1976, 0.0), (1900, 0.0), (2030, 1.0), (None, 0.0), ("2001", 0.0)],
)
def test_recency(year, expected):
    assert recency(year, 2026) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kind", "level", "year", "expected"),
    [
        ("statute", None, None, 1.0),
        ("regulation", None, None, 1.0),
        ("opinion", "state_supreme", 2026, 1.0),
        ("opinion", "state_supreme", 1950, 0.95),
        ("opinion", "state_appellate", 2026, 0.975),
        ("opinion", "federal_appellate", 2001, 0.95),
        ("opinion", None, 2026, 0.975),
        ("opinion", "unknown", None, 0.925),
        ("opinion", "state_appellate", 1950, 0.925),
    ],
)
def test_preference_factor(kind, level, year, expected):
    assert preference_factor(kind, level, year, 2026) == pytest.approx(expected)


def test_newer_opinion_beats_older_with_equal_ranks():
    old, new = opinion(1, year=1990), opinion(2, year=2020)
    results = rank([], [old], [new], 10, YEAR)
    assert [r.piece_id for r in results] == [2, 1]


def test_supreme_court_beats_appellate_with_equal_ranks():
    appellate = opinion(1, court_level="state_appellate", year=2010)
    supreme = opinion(2, court_level="state_supreme", year=2010)
    results = rank([], [appellate], [supreme], 10, YEAR)
    assert [r.piece_id for r in results] == [2, 1]


def test_preference_does_not_override_relevance():
    old_low = opinion(1, court_level="state_appellate", year=1900)
    new_high = opinion(2, court_level="state_supreme", year=YEAR)
    rest = filler(10, 4)
    keyword = [old_low, *rest, new_high]  # 1st and 6th
    vector = [old_low, *rest, new_high]
    results = rank([], keyword, vector, 10, YEAR)
    ids = [r.piece_id for r in results]
    assert ids.index(1) < ids.index(2)
    by_id = {r.piece_id: r for r in results}
    assert by_id[1].score > by_id[2].score


def test_statutes_are_not_adjusted():
    statute = piece(1)
    (result,) = rank([], [statute], [statute], 10, YEAR)
    assert result.score == pytest.approx(2 / 61)


def test_reference_year_changes_recency():
    a = opinion(1, year=2000)
    early = rank([], [a], [], 10, 2000)[0].score
    late = rank([], [a], [], 10, 2100)[0].score
    assert early > late
