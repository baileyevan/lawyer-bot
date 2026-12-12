"""Milestone 6 AC18: parsing the user's state."""

import pytest

from lawyer_bot.answering import parse_state
from lawyer_bot.answering.states import STATE_NAMES

# Codes that are also common English words: they count only in upper case (Milestone 9).
WORD_CODES = ("HI", "OK", "ME", "IN", "OR", "OH")


def test_fifty_states_and_dc():
    assert len(STATE_NAMES) == 51 and "DC" in STATE_NAMES


@pytest.mark.parametrize("code", sorted(STATE_NAMES))
def test_every_code_and_name_parses(code):
    name = STATE_NAMES[code]
    texts = [code, name, name.upper(), f"  {name.lower()}.  ", f" {code}. "]
    if code not in WORD_CODES:
        texts.append(code.lower())
    for text in texts:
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


@pytest.mark.parametrize("value", [None, 42, b"GA", ["GA"]])
def test_non_string_is_none(value):
    assert parse_state(value) is None


# --- Milestone 9 AC1-AC4, AC8: codes that are also common words ---


@pytest.mark.parametrize("code", WORD_CODES)
@pytest.mark.parametrize("form", ["{}", " {} ", "{}.", "  {}.  "])
def test_word_codes_in_lower_or_title_case_are_none(code, form):
    for word in (code.lower(), code.title()):
        assert parse_state(form.format(word)) is None, form.format(word)


@pytest.mark.parametrize("code", WORD_CODES)
@pytest.mark.parametrize("form", ["{}", " {} ", "{}.", "  {}.  "])
def test_word_codes_in_upper_case_still_parse(code, form):
    choice = parse_state(form.format(code))
    assert (choice.code, choice.name) == (code, STATE_NAMES[code])


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("hawaii", "HI"),
        ("OKLAHOMA", "OK"),
        ("Maine.", "ME"),
        ("indiana", "IN"),
        ("oregon", "OR"),
        ("Ohio", "OH"),
    ],
)
def test_word_code_states_parse_by_name_in_any_case(text, code):
    assert parse_state(text).code == code


@pytest.mark.parametrize(
    ("text", "code"),
    [("ga", "GA"), ("Tx", "TX"), ("ny", "NY"), ("dc", "DC"), ("pa", "PA"), ("mA", "MA")],
)
def test_other_codes_parse_in_any_case(text, code):
    assert parse_state(text).code == code
