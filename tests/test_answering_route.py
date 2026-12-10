"""Milestone 6 AC6, AC7: rule-based routing, checked over the reviewed question set."""

import pytest

from lawyer_bot.answering import route
from lawyer_bot.answering.route import OUT_OF_SCOPE_GROUPS
from lawyer_bot.evaluation import load_question_set

QUESTIONS = load_question_set()


def by_type(question_type):
    return [q for q in QUESTIONS if q.question_type == question_type]


# --- AC7: the question set ---


def test_every_out_of_scope_question_routes_out_of_scope():
    wrong = [q.id for q in by_type("out_of_scope") if route(q.question).kind != "out_of_scope"]
    assert wrong == [], f"misrouted: {wrong}"


def test_no_in_scope_question_routes_out_of_scope():
    wrong = [q.id for q in QUESTIONS if q.in_scope and route(q.question).kind == "out_of_scope"]
    assert wrong == [], f"misrouted: {wrong}"


@pytest.mark.parametrize(
    ("question_type", "kind"), [("intake", "situation"), ("direct", "question")]
)
def test_at_least_90_percent_of_intake_and_direct_route_as_expected(question_type, kind):
    questions = by_type(question_type)
    wrong = [q.id for q in questions if route(q.question).kind != kind]
    assert len(wrong) <= 0.1 * len(questions), f"misrouted: {wrong}"


def test_issue_assessment_questions_get_an_assessment():
    wrong = [
        q.id
        for q in by_type("issue_assessment")
        if not (route(q.question).kind == "situation" or route(q.question).wants_assessment)
    ]
    assert wrong == [], f"misrouted: {wrong}"


def test_practice_area_guess_on_the_set():
    wrong = [
        q.id for q in QUESTIONS if q.in_scope and route(q.question).practice_area != q.practice_area
    ]
    # A guess, not a rule; most should still be right.
    assert len(wrong) <= 0.2 * len([q for q in QUESTIONS if q.in_scope]), f"wrong: {wrong}"


# --- AC6: rules ---


def test_spec_examples():
    assert route("How long do I have to sue after a car accident in Georgia?").kind == "question"
    assert route("My landlord kept my deposit. What does the law say?").kind == "situation"


@pytest.mark.parametrize(
    "text",
    [
        "my landlord kept my deposit",  # no punctuation at all
        "We rent a house and the roof leaks. Can the landlord ignore it?",
        "I’m behind on rent. What happens next?",  # curly apostrophe
        "The collector calls me every day! Is that legal?",
    ],
)
def test_first_person_statements_are_situations(text):
    assert route(text).kind == "situation"


@pytest.mark.parametrize(
    "text",
    [
        "What is the minimum wage in Georgia?",
        "Can my landlord keep my deposit?",  # first person, but a question
        "What does O.C.G.A. § 44-7-34 say about my deposit?",
        "The landlord kept the deposit. What does the law say?",  # no first person
    ],
)
def test_questions(text):
    assert route(text).kind == "question"


@pytest.mark.parametrize(
    "text",
    [
        "Should I sue?",
        "should i take them to court?",
        "Should I take this to court?",
        "Should I take my landlord to court?",
        "Is it worth suing?",
        "Is it worth taking this to court?",
        "Is this worth taking to court?",
        "Do I have a case?",
        "Can I sue my employer?",
    ],
)
def test_wants_assessment(text):
    assert route(text).wants_assessment is True


@pytest.mark.parametrize(
    "text", ["What does the law say about deposits?", "How do courts decide fault?"]
)
def test_does_not_want_assessment(text):
    assert route(text).wants_assessment is False


@pytest.mark.parametrize(
    ("text", "group"),
    [
        ("I was arrested last night.", "criminal law"),
        ("My brother was charged with a felony.", "criminal law"),
        ("What happens after a DUI arrest?", "criminal law"),
        ("Can I get off probation early?", "criminal law"),
        ("I got a speeding ticket", "traffic tickets"),
        ("How do points on my license work?", "traffic tickets"),
        ("How do I file for divorce?", "family law"),
        ("Who pays child support?", "family law"),
        ("How do I register a TRADEMARK?", "niche areas such as tax, patents and immigration"),
        ("I owe the IRS money.", "niche areas such as tax, patents and immigration"),
        ("How do I renew my work visa?", "niche areas such as tax, patents and immigration"),
        ("Is there a noise ordinance in my city?", "city and county ordinances"),
    ],
)
def test_out_of_scope_groups(text, group):
    routed = route(text)
    assert routed.kind == "out_of_scope"
    assert routed.out_of_scope_reason == group
    assert routed.wants_assessment is False


@pytest.mark.parametrize(
    "text",
    [
        "A debt collector said I would be arrested if I do not pay. Is that allowed?",
        "Someone charged my Visa card twice. What does the law say?",
        "My landlord is patently ignoring repairs.",
        "The first payment was late.",
    ],
)
def test_word_boundaries_and_narrow_phrases_keep_these_in_scope(text):
    assert route(text).kind != "out_of_scope"


def test_route_is_deterministic_and_pure():
    text = "My employer fired me after I complained. Should I sue?"
    assert route(text) == route(text)
    routed = route(text)
    assert (routed.kind, routed.wants_assessment, routed.practice_area) == (
        "situation",
        True,
        "employment",
    )


def test_unknown_practice_area_is_none():
    assert route("What does the law say about this?").practice_area is None


def test_groups_are_module_constants():
    assert [label for label, _ in OUT_OF_SCOPE_GROUPS] == [
        "criminal law",
        "traffic tickets",
        "family law",
        "niche areas such as tax, patents and immigration",
        "city and county ordinances",
    ]
