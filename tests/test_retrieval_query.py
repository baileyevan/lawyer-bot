"""Milestone 4 AC2, AC4: query validation and typed Georgia citations."""

import pytest

from lawyer_bot.ingest.statute_cites import find_ga, find_ga_in_query, ga_canonical
from lawyer_bot.retrieval import QueryError
from lawyer_bot.retrieval.query import citation_candidates, normalise_state, validate

TARGET = "O.C.G.A. § 44-7-34"


# --- AC2: validation ---


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_empty_query_is_rejected(query):
    with pytest.raises(QueryError, match="empty"):
        validate(query, "GA", 10)


def test_query_of_1000_chars_is_accepted_and_1001_rejected():
    assert validate("a" * 1000, "GA", 10)[0] == "a" * 1000
    with pytest.raises(QueryError, match="1,000"):
        validate("a" * 1001, "GA", 10)


def test_long_query_message_does_not_repeat_the_query():
    secret = "my-name-is-jane-doe " * 60
    with pytest.raises(QueryError) as exc_info:
        validate(secret, "GA", 10)
    assert "jane" not in str(exc_info.value)


@pytest.mark.parametrize("k", [0, 51, -1, True, 2.0, "10", None])
def test_k_out_of_range_or_not_an_integer(k):
    with pytest.raises(QueryError, match="k must be"):
        validate("deposit", "GA", k)


@pytest.mark.parametrize("k", [1, 10, 50])
def test_k_in_range(k):
    assert validate("deposit", "GA", k)[2] == k


@pytest.mark.parametrize(
    ("state", "expected"),
    [("GA", "GA"), ("ga", "GA"), ("Ca", "CA"), ("tx", "TX"), (" GA ", "GA"), (None, None)],
)
def test_state_is_normalised(state, expected):
    assert normalise_state(state) == expected
    assert validate("deposit", state, 10)[1] == expected


@pytest.mark.parametrize("state", ["NY", "", "federal", "G A", 1])
def test_unknown_state_is_rejected(state):
    with pytest.raises(QueryError, match="GA, CA, TX"):
        validate("deposit", state, 10)


def test_query_is_stripped():
    assert validate("  security deposit \n", "GA", 5) == ("security deposit", "GA", 5)


def test_query_error_is_a_value_error():
    assert issubclass(QueryError, ValueError)


# --- AC4: typed Georgia citations ---


@pytest.mark.parametrize(
    "query",
    [
        "O.C.G.A. § 44-7-34",
        "OCGA § 44-7-34",
        "Ga. Code Ann. § 44-7-34",
        "§ 44-7-34",
        "44-7-34",
        "44-7-34(a)",
        "what does O.C.G.A. §44-7-34 (a) (1) say?",
        "044-7-34",
        "O.C.G.A. § 044-7-34",
    ],
)
def test_every_citation_form_finds_the_section(query):
    assert citation_candidates(query) == [TARGET]


def test_citations_keep_query_order_without_repeats():
    query = "Compare 44-7-35 with O.C.G.A. § 44-7-34, then OCGA § 44-7-35 and 9-3-33."
    assert find_ga_in_query(query) == [
        "O.C.G.A. § 44-7-35",
        TARGET,
        "O.C.G.A. § 9-3-33",
    ]


def test_citation_lists_in_one_full_citation():
    assert find_ga_in_query("O.C.G.A. §§ 44-7-34, 44-7-35 and 44-7-36") == [
        TARGET,
        "O.C.G.A. § 44-7-35",
        "O.C.G.A. § 44-7-36",
    ]


def test_letters_and_decimals_are_canonical():
    assert find_ga_in_query("51-12-5.1 and 44-7-14a") == ["O.C.G.A. § 51-12-5.1"]
    assert find_ga_in_query("40-5A-1") == ["O.C.G.A. § 40-5A-1"]


def test_text_without_numbers_has_no_citations():
    assert citation_candidates("can my landlord keep my security deposit") == []


def test_date_is_a_candidate_that_simply_matches_no_authority():
    # The database lookup is what rejects it: no such Authority exists.
    assert citation_candidates("on 2020-01-15") == ["O.C.G.A. § 2020-01-15"]


def test_ga_canonical_drops_leading_zeros():
    assert ga_canonical("044-7-34") == TARGET
    assert ga_canonical("9-11-67.1") == "O.C.G.A. § 9-11-67.1"


def test_find_ga_is_unchanged_for_opinion_text():
    # Bare numbers still do not count in Opinion text (Milestone 3 rule (a)).
    assert find_ga("Code § 44-7-34 and 44-7-35 alone") == set()
    assert find_ga("See OCGA § 9-11-67.1.") == {"O.C.G.A. § 9-11-67.1"}


# --- Milestone 6 AC28: NUL and lone surrogates ---


@pytest.mark.parametrize("query", ["jane doe\x00", "jane \ud800 doe", "jane \udfff"])
def test_nul_and_lone_surrogate_are_rejected_without_echo(query):
    with pytest.raises(QueryError, match="unsupported characters") as exc_info:
        validate(query, "GA", 10)
    assert "jane" not in str(exc_info.value)


def test_paired_astral_characters_are_accepted():
    assert validate("deposit \U0001f600 §", "GA", 10)[0] == "deposit \U0001f600 §"
