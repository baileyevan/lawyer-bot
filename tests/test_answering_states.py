"""Milestone 6 AC18: parsing the user's state."""

import pytest

from lawyer_bot.answering import parse_state
from lawyer_bot.answering.states import STATE_NAMES


def test_fifty_states_and_dc():
    assert len(STATE_NAMES) == 51 and "DC" in STATE_NAMES


@pytest.mark.parametrize("code", sorted(STATE_NAMES))
def test_every_code_and_name_parses(code):
    name = STATE_NAMES[code]
    for text in (code, code.lower(), name, name.upper(), f"  {name.lower()}.  ", f" {code}. "):
        choice = parse_state(text)
        assert choice is not None, text
        assert (choice.code, choice.name) == (code, name)


@pytest.mark.parametrize(
    ("text", "code", "covered"),
    [("GA", "GA", True), ("california", "CA", True), ("Texas.", "TX", True), ("ny", "NY", False)],
)
def test_covered_flag(text, code, covered):
    choice = parse_state(text)
    assert (choice.code, choice.covered) == (code, covered)


@pytest.mark.parametrize(
    "text", ["D.C.", "Washington DC", "washington d.c.", "District of Columbia"]
)
def test_dc_forms(text):
    assert parse_state(text).code == "DC"


def test_new_york_and_west_virginia_are_two_words():
    assert parse_state("new   york").code == "NY"
    assert parse_state("West Virginia").code == "WV"
    assert parse_state("Virginia").code == "VA"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Georgia please",
        "Gerogia",
        "XX",
        "G.A.",
        "Georgia..",
        "I'm in Georgia",
        "x" * 500,
    ],
)
def test_junk_is_none(text):
    assert parse_state(text) is None


def test_non_string_is_none():
    assert parse_state(None) is None
