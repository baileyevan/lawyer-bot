"""Milestone 6 fix round 1: statements must be supported by their sources' text (R2)."""

import pytest

from fixtures.answering import (
    DEPOSIT,
    DEPOSIT_POINT,
    GA,
    REMEDIES,
    assessment_reply,
    direct_reply,
    make_answerer,
    point,
    result,
)
from lawyer_bot.answering import grounding, render
from lawyer_bot.answering.validate import citations_agree

DECEPTIVE = "O.C.G.A. § 10-1-393"
DECEPTIVE_TEXT = (
    "(a) Unfair or deceptive acts or practices in the conduct of consumer transactions and "
    "consumer acts or practices in trade or commerce are declared unlawful. (b) By way of "
    "illustration only and without limiting the scope of subsection (a) of this Code section, "
    "the following practices are declared unlawful: (1) Passing off goods or services as those "
    "of another; (2) Causing actual confusion or actual misunderstanding as to the source, "
    "sponsorship, approval, or certification of goods or services;"
)
RETURN_TEXT = (
    "(a) Within 30 days after obtaining possession of the premises as provided in subsection "
    "(b) of Code Section 44-7-33, a landlord shall return to the tenant the full security "
    "deposit which was deposited with the landlord by the tenant."
)
LIST_TEXT = (
    "Within three business days after the date of the termination of occupancy, the landlord "
    "shall inspect the premises and compile a comprehensive list of any damage done to the "
    "premises which is the basis for any charge against the security deposit."
)
SLIP = "I slipped on a wet floor at a grocery store and hurt my back. Should I sue?"
QUESTION = "How long does a landlord in Georgia have to return a security deposit?"


def deceptive_only():
    return [result(7, DECEPTIVE, text=DECEPTIVE_TEXT, title="Unfair or deceptive practices")]


def deposit_pair():
    return [
        result(1, "O.C.G.A. § 44-7-34", text=RETURN_TEXT, title="Return of security deposit"),
        result(2, "O.C.G.A. § 44-7-33", text=LIST_TEXT, title="Lists of existing defects"),
    ]


# --- the scenarios from the QA finding ---


def test_two_years_and_wet_floor_points_on_a_deceptive_practices_statute_are_dropped():
    reply = assessment_reply(
        elements=[
            point("The grocery store failed to maintain a safe environment.", "S1"),
            point("The grocery store knew or should have known about the wet floor.", "S1"),
        ],
        deadlines=[
            point(
                "Statute of limitations for personal injury claims in Georgia is generally "
                "2 years from the date of the incident.",
                "S1",
            )
        ],
        strengthens=[point("The user was injured due to the store's negligence.", "S1")],
    )
    answerer, _, _ = make_answerer(reply, results=deceptive_only())
    answer = answerer.assess(SLIP, None, GA)
    assert answer.declined and answer.decline_reason == "no_valid_points"
    assert answer.dropped_points == 4
    assert "2 years" not in answer.text


def test_thirty_days_credited_to_the_wrong_source_is_dropped():
    reply = direct_reply(
        point("A landlord must return the security deposit within 30 days.", "S2"),
        point("A landlord must return the security deposit within 30 days.", "S1"),
    )
    answerer, _, _ = make_answerer(reply, results=deposit_pair())
    answer = answerer.answer(QUESTION, GA)
    assert answer.dropped_points == 1
    assert [c.citation for c in answer.citations] == ["O.C.G.A. § 44-7-34"]


def test_number_words_match_digits_but_qualifiers_must_match():
    sources = [LIST_TEXT.replace("three", "3")]
    assert grounding.quantities_supported("within three business days", sources)
    assert grounding.quantities_supported("within 3 business days", [LIST_TEXT])
    assert not grounding.quantities_supported("within 3 days", [LIST_TEXT])
    assert not grounding.quantities_supported("within 5 business days", [LIST_TEXT])


def test_one_month_never_supports_thirty_days():
    month = ["Within one month after the tenancy ends, the landlord shall return the deposit."]
    assert not grounding.quantities_supported("The deposit is due within 30 days.", month)
    assert grounding.quantities_supported("The deposit is due within one month.", month)
    assert grounding.quantities_supported("The deposit is due within 1 month.", month)


def test_one_month_point_on_a_thirty_day_source_is_dropped():
    reply = direct_reply(
        point("The landlord must return the security deposit within one month.", "S1")
    )
    answerer, _, _ = make_answerer(reply, results=deposit_pair())
    assert answerer.answer(QUESTION, GA).decline_reason == "no_valid_points"


# --- quantities ---


@pytest.mark.parametrize(
    ("text", "source", "ok"),
    [
        ("within 30 days", "within thirty (30) days", True),
        ("within 30 days", "a thirty-day period", True),
        ("within twenty-one days", "within 21 days", True),
        ("2 years", "(2) The landlord shall keep records for five years.", False),
        ("a fee of $1,500", "a fee of $1500.00", True),
        ("a fee of $1,500", "a fee of $150", False),
        ("10 percent", "10% of the deposit", True),
        ("10%", "25% of the deposit", False),
        ("Section (2) applies to the deposit.", "Nothing numeric here.", True),
        ("within 7 business days", "within seven business days", True),
    ],
)
def test_quantities(text, source, ok):
    assert grounding.quantities_supported(text, [source]) is ok


def test_deadline_point_without_a_duration_is_dropped_and_fixed_text_shows():
    reply = assessment_reply(
        elements=[point("A landlord shall return the full security deposit.", "S1")],
        deadlines=[point("The landlord must return the security deposit promptly.", "S1")],
    )
    answerer, _, _ = make_answerer(reply, results=deposit_pair())
    answer = answerer.assess("My landlord kept my deposit.", None, GA)
    assert not answer.declined and answer.dropped_points == 1
    assert "Deadlines\n" + render.NO_DEADLINE_TEXT in answer.text


def test_deadline_with_a_supported_duration_is_kept():
    reply = assessment_reply(
        deadlines=[point("The landlord must return the security deposit within 30 days.", "S1")]
    )
    answerer, _, _ = make_answerer(reply, results=deposit_pair())
    answer = answerer.assess("My landlord kept my deposit.", None, GA)
    assert "within 30 days. (O.C.G.A. § 44-7-34" in answer.text


# --- content-word overlap ---


@pytest.mark.parametrize(
    "text",
    [
        "A landlord shall return the full security deposit to the tenant.",
        "Landlords have to give back the whole security deposit to tenants.",
        "The landlord must inspect the premises and list any damage.",
    ],
)
def test_genuine_paraphrases_pass_the_overlap_floor(text):
    assert grounding.words_supported(text, [RETURN_TEXT, LIST_TEXT])


@pytest.mark.parametrize(
    "text",
    [
        "The grocery store failed to maintain a safe environment.",
        "The grocery store knew or should have known about the wet floor.",
        "The user did not seek medical attention immediately after the incident.",
        "Deposit.",  # one shared stem is not enough
    ],
)
def test_unrelated_statements_fail_the_overlap_floor(text):
    assert not grounding.words_supported(text, [DECEPTIVE_TEXT, RETURN_TEXT])


def test_overlap_numbers():
    shared, fraction = grounding.overlap(
        "The grocery store knew about the wet floor.", [DECEPTIVE_TEXT]
    )
    assert (shared, fraction) == (0, 0.0)
    shared, fraction = grounding.overlap("The landlord shall return the deposit.", [RETURN_TEXT])
    assert shared == 3 and fraction == 1.0
    assert grounding.MIN_SHARED_STEMS == 2 and grounding.MIN_SHARED_FRACTION == 0.30


def test_stems():
    assert grounding.stem("deposits") == grounding.stem("deposit")
    assert grounding.stem("returned") == grounding.stem("return")
    assert grounding.stem("parties") == grounding.stem("party")
    assert grounding.stem("inspection") == grounding.stem("inspect")


def test_the_citation_and_title_count_as_source_text():
    reply = direct_reply(point("Return of security deposit is covered here.", "S1"))
    results = [result(1, DEPOSIT, text="(a) Text that says little.", title="Return of deposit")]
    answerer, _, _ = make_answerer(reply, results=results)
    assert not answerer.answer(QUESTION, GA).declined


# --- section numbers without a code name ---


@pytest.mark.parametrize(
    "text",
    [
        "Code Section 44-7-35 sets the remedies.",
        "Section 44-7-35 sets the remedies.",
        "Sec. 44-7-35 sets the remedies.",
        "See 44-7-35 for the remedies.",
        "O.C.G.A. Sec. 9-3-33 sets the deadline.",
    ],
)
def test_section_numbers_must_be_the_points_own_or_in_its_text(text):
    assert not citations_agree(text, [DEPOSIT], [RETURN_TEXT])


@pytest.mark.parametrize(
    "text",
    [
        "Code Section 44-7-34 sets the deadline.",
        "Section 44-7-33 describes the list.",  # appears in the source's text
        "See 44-7-33 for the list.",
        "O.C.G.A. Sec. 44-7-34 sets the deadline.",
        "Under § 44-7-33 the list is made.",
    ],
)
def test_section_numbers_that_are_own_or_in_the_text_pass(text):
    assert citations_agree(text, [DEPOSIT], [RETURN_TEXT])


def test_section_point_end_to_end():
    reply = direct_reply(
        point(f"{DEPOSIT_POINT} Code Section 44-7-35 adds remedies.", "S1"),
        point(DEPOSIT_POINT, "S1"),
    )
    answerer, _, _ = make_answerer(reply)
    answer = answerer.answer(QUESTION, GA)
    assert answer.dropped_points == 1 and "44-7-35" not in answer.text
    assert REMEDIES not in [c.citation for c in answer.citations]


# --- fix round 2: "a year", "N dollars", multipliers, ordinals, hundreds ---

ONE_YEAR_TEXT = (
    "An action to recover the deposit shall be brought within one year after it accrues."
)


@pytest.mark.parametrize(
    "text",
    [
        "You have a year to sue the landlord for the security deposit.",
        "The landlord must return the security deposit within a month.",
        "The tenant can recover up to 1500 dollars of the security deposit.",
        "The landlord who keeps the security deposit owes the tenant double the deposit.",
    ],
)
def test_unsupported_article_durations_dollars_and_multipliers_are_dropped(text):
    reply = direct_reply(point(text, "S1"))
    answerer, _, _ = make_answerer(reply, results=deposit_pair())
    answer = answerer.answer(QUESTION, GA)
    assert answer.decline_reason == "no_valid_points"


def test_a_year_is_kept_when_the_source_says_one_year():
    results = [result(1, "O.C.G.A. § 44-7-34", text=ONE_YEAR_TEXT, title="Deposit actions")]
    reply = direct_reply(
        point("An action to recover the deposit must be brought within a year.", "S1")
    )
    answerer, _, _ = make_answerer(reply, results=results)
    answer = answerer.answer(QUESTION, GA)
    assert not answer.declined and "within a year" in answer.text


@pytest.mark.parametrize(
    ("text", "source", "ok"),
    [
        ("a year", "within one year", True),
        ("a year", RETURN_TEXT, False),
        ("an hour", "within 1 hour", True),
        ("a business day", "one business day", True),
        ("1500 dollars", "a deposit of $1,500", True),
        ("1500 dollars", "a deposit of $150", False),
        ("$2,500", "two thousand five hundred dollars", True),
        ("three times the amount withheld", "a sum equal to three times the amount", True),
        ("triple the amount withheld", "three times the amount", True),
        ("twice the deposit", "three times the amount", False),
        ("within 30 days", "within 30 (thirty) days", True),
        ("by the 30th day", "on or before the thirtieth day", True),
        ("within 30 days", "on or before the 30th day after surrender", True),
        ("within 180 days", "within one hundred eighty days", True),
        ("within 80 days", "within one hundred eighty days", False),
        ("within 21 days", "by the twenty-first day", True),
    ],
)
def test_more_number_forms(text, source, ok):
    assert grounding.quantities_supported(text, [source]) is ok


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30 (thirty) days", {("duration", "30", "", "day")}),
        ("the 30th day", {("duration", "30", "", "day")}),
        ("the thirtieth day", {("duration", "30", "", "day")}),
        ("one hundred eighty days", {("duration", "180", "", "day")}),
        ("a business day", {("duration", "1", "business", "day")}),
        ("1500 dollars", {("money", "1500")}),
        ("double the sum", {("times", "2")}),
        ("the second time", set()),
        ("no one can say", set()),
    ],
)
def test_quantity_parsing(text, expected):
    assert grounding.quantities(text) == expected


# --- Milestone 7 AC34, AC35: rates, tenancy kinds and "double-check" ---

WAGE = "O.C.G.A. § 34-4-3"
WAGE_TEXT = (
    "Every employer shall pay to each of his employees wages at a rate of not less than $5.15 "
    "per hour for employment in this state."
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$5.15 an hour", {("money", "5.15")}),
        ("$ 7.25 an hour", {("money", "7.25")}),
        ("5 dollars a day", {("money", "5")}),
        ("paid per a day", set()),
        ("a year-to-year tenancy", set()),
        ("a month-to-month lease", set()),
        ("a month‐to‐month lease", set()),
        ("a week-to-week rental", set()),
        ("month-to-month", set()),
        ("within a year", {("duration", "1", "", "year")}),
        ("an hour later", {("duration", "1", "", "hour")}),
        ("double-check the lease", set()),
        ("double–check the lease", set()),
        ("double the deposit", {("times", "2")}),
        ("twice the rent", {("times", "2")}),
    ],
)
def test_rates_tenancy_kinds_and_double_check(text, expected):
    assert grounding.quantities(text) == expected


def test_minimum_wage_point_is_kept():
    results = [result(1, WAGE, text=WAGE_TEXT, title="Minimum wage")]
    reply = direct_reply(point("The minimum wage is $5.15 an hour.", "S1"))
    answerer, _, _ = make_answerer(reply, results=results)
    answer = answerer.answer("What is the minimum wage in Georgia?", GA)
    assert not answer.declined
    assert "The minimum wage is $5.15 an hour." in answer.text


def test_double_check_point_is_not_read_as_a_multiplier():
    text = "The tenant should double-check that the landlord returns the security deposit."
    assert grounding.quantities_supported(text, [RETURN_TEXT])


def test_a_year_to_year_tenancy_point_needs_no_one_year_source():
    text = "A landlord must return the security deposit at the end of a year-to-year tenancy."
    assert grounding.quantities_supported(text, [RETURN_TEXT])
