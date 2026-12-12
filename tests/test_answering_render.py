"""Milestone 6 AC14-AC17, AC26: rendering in code, As-of line, Referral, verdict-free text."""

from datetime import date

import pytest

from fixtures.answering import (
    DEPOSIT,
    DEPOSIT_POINT,
    DEPOSIT_URL,
    GA,
    OHIO,
    REMEDIES,
    REMEDIES_POINT,
    REMEDIES_URL,
    assessment_reply,
    direct_reply,
    make_answerer,
    point,
    result,
)
from lawyer_bot.answering import answerer as answerer_module
from lawyer_bot.answering import conversation, intake, render
from lawyer_bot.answering.route import OUT_OF_SCOPE_GROUPS
from lawyer_bot.answering.states import jurisdiction
from lawyer_bot.evaluation import verdict_check

QUESTION = "How long does a landlord in Georgia have to return a security deposit?"
SITUATION = "My landlord kept my deposit. Should I take them to court?"


# --- AC14: citations from the retrieved data ---


def test_each_point_is_followed_by_its_citations_and_links():
    reply = direct_reply(
        point(DEPOSIT_POINT, "S1"),
        point(REMEDIES_POINT, "S2", "S1"),
    )
    answerer, _, _ = make_answerer(reply)
    lines = answerer.answer(QUESTION, GA).text.splitlines()
    assert lines[0] == f"- {DEPOSIT_POINT} ({DEPOSIT}, {DEPOSIT_URL})"
    assert lines[1] == (
        f"- {REMEDIES_POINT} ({REMEDIES}, {REMEDIES_URL}; {DEPOSIT}, {DEPOSIT_URL})"
    )


@pytest.mark.parametrize(
    "extra",
    [
        "See https://evil.example now.",
        "See http://evil.example now.",
        "See www.evil.example now.",
        "Click javascript:alert(1) now.",
        "See [the statute](https://evil.example) now.",
        "See <a href=x>here</a> now.",
        "It is <b>due</b> soon.",
    ],
)
def test_points_with_links_or_markup_are_dropped(extra):
    reply = direct_reply(point(f"{DEPOSIT_POINT} {extra}", "S1"), point(DEPOSIT_POINT, "S1"))
    answerer, _, _ = make_answerer(reply)
    answer = answerer.answer(QUESTION, GA)
    assert answer.dropped_points == 1
    assert "evil" not in answer.text and "<" not in answer.text
    assert [c.source_url for c in answer.citations] == [DEPOSIT_URL]


def test_less_than_in_prose_is_not_markup():
    reply = direct_reply(point(f"{DEPOSIT_POINT} A sum < 5 is small.", "S1"))
    answerer, _, _ = make_answerer(reply)
    assert not answerer.answer(QUESTION, GA).declined


def test_two_pieces_of_one_authority_are_cited_once():
    results = [result(1, DEPOSIT, piece_id=10), result(1, DEPOSIT, piece_id=11)]
    answerer, _, _ = make_answerer(direct_reply(point(DEPOSIT_POINT, "S1", "S2")), results=results)
    answer = answerer.answer(QUESTION, GA)
    assert len(answer.citations) == 1
    assert answer.text.splitlines()[0].count(DEPOSIT) == 1


def test_opinion_citation_shows_the_case_name():
    opinion = result(
        9,
        "268 Ga. 735",
        kind="opinion",
        case_name="Robinson v. Kroger Co.",
        source_url="https://www.courtlistener.com/opinion/1/robinson/",
        text="Owners and occupiers must keep their floors safe for invitees.",
    )
    answerer, _, _ = make_answerer(
        direct_reply(point("Owners must keep floors safe.", "S1")), results=[opinion]
    )
    answer = answerer.answer("What duty does a store owe?", GA)
    assert "(Robinson v. Kroger Co., 268 Ga. 735, https://www.courtlistener.com/" in answer.text
    assert answer.citations[0].kind == "opinion"


def test_model_text_is_cleaned_of_control_characters():
    reply = direct_reply(point("The landlord\x1b[31m\nmust return\u2028the deposit.", "S1"))
    answerer, _, _ = make_answerer(reply)
    text = answerer.answer(QUESTION, GA).text
    assert "\x1b" not in text and "\u2028" not in text
    assert "- The landlord [31m must return the deposit." in text


# --- AC15: Issue Assessment sections ---


def test_issue_assessment_sections_in_order():
    reply = assessment_reply(
        elements=[point("The landlord held a deposit.", "S1")],
        deadlines=[point("The landlord has one month.", "S1")],
        strengthens=[point("No list of damages was given.", "S2")],
        weakens=[point("Damage beyond normal wear can be kept.", "S1")],
    )
    answerer, _, _ = make_answerer(reply)
    text = answerer.assess(SITUATION, None, GA).text
    headings = [
        "Elements of the likely claim",
        "Deadlines",
        "Factors that can make it stronger",
        "Factors that can make it weaker",
        "Where to get help",
    ]
    positions = [text.index(f"{heading}\n") for heading in headings]
    assert positions == sorted(positions)
    help_section = text[positions[-1] :]
    assert "State Bar of Georgia's lawyer referral service" in help_section
    assert "https://www.lawhelp.org" in help_section
    assert "small-claims self-help center" in help_section


def test_empty_deadlines_show_fixed_text_and_other_empty_sections_are_omitted():
    reply = assessment_reply(elements=[point("The landlord held a deposit.", "S1")])
    answerer, _, _ = make_answerer(reply)
    text = answerer.assess(SITUATION, None, GA).text
    assert "Deadlines\n" + render.NO_DEADLINE_TEXT in text
    assert render.NO_DEADLINE_TEXT == (
        "The Authorities I found do not state a deadline for this. Deadlines such as statutes "
        "of limitations can be short, so ask a lawyer or legal aid soon."
    )
    assert "Factors that can make it stronger" not in text
    assert "Factors that can make it weaker" not in text
    assert "Where to get help" in text


# --- AC16: the ending ---


def test_direct_answer_ends_with_as_of_referral_and_disclaimer():
    answerer, _, _ = make_answerer(direct_reply(point(DEPOSIT_POINT, "S1")))
    lines = answerer.answer(QUESTION, GA).text.splitlines()
    assert lines[-3:] == [
        "Law current as of 2022-11-01",
        render.referral(GA),
        "This is Legal Information, not Legal Advice.",
    ]


def test_assessment_ends_the_same_way():
    reply = assessment_reply(elements=[point(REMEDIES_POINT, "S2")])
    answerer, _, _ = make_answerer(reply)
    lines = answerer.assess(SITUATION, None, GA).text.splitlines()
    assert lines[-3:] == [
        "Law current as of 2023-02-01",
        render.referral(GA),
        render.DISCLAIMER,
    ]


def test_as_of_line_with_several_dates():
    assert render.as_of_line([date(2023, 2, 1), date(2022, 11, 1), date(2023, 2, 1)]) == (
        "Law current as of 2022-11-01 (sources dated 2022-11-01, 2023-02-01)"
    )
    assert render.as_of_line([date(2022, 11, 1)]) == "Law current as of 2022-11-01"


def test_as_of_line_lists_only_the_cited_authorities():
    reply = direct_reply(point(DEPOSIT_POINT, "S1"), point(REMEDIES_POINT, "S2"))
    answerer, _, _ = make_answerer(reply)
    text = answerer.answer(QUESTION, GA).text
    assert "Law current as of 2022-11-01 (sources dated 2022-11-01, 2023-02-01)" in text
    answerer, _, _ = make_answerer(direct_reply(point(DEPOSIT_POINT, "S1")))
    assert "Law current as of 2022-11-01\n" in answerer.answer(QUESTION, GA).text


def test_decline_ends_with_referral_and_disclaimer_and_no_as_of():
    answerer, _, _ = make_answerer(results=[])
    lines = answerer.answer(QUESTION, GA).text.splitlines()
    assert lines[-2:] == [render.referral(GA), render.DISCLAIMER]
    assert not any(line.startswith("Law current as of") for line in lines)


# --- AC17: the Referral ---


@pytest.mark.parametrize(
    ("code", "bar"),
    [
        ("GA", "State Bar of Georgia"),
        ("CA", "State Bar of California"),
        ("TX", "State Bar of Texas"),
    ],
)
def test_referral_names_the_covered_state(code, bar):
    line = render.referral(jurisdiction(code))
    assert f"{bar}'s lawyer referral service" in line
    assert "local legal aid (https://www.lawhelp.org)" in line
    assert "small-claims self-help center" in line


def test_referral_for_an_uncovered_state_is_generic():
    assert "your state bar's lawyer referral service" in render.referral(OHIO)
    assert "your state bar's" in render.referral(None)


# --- AC26: fixed text holds no verdict ---


def _fixed_strings():
    strings = [
        render.DISCLAIMER,
        render.UNCOVERED_LABEL,
        render.HELP_HEADING,
        render.HELP_TEXT,
        render.NO_DEADLINE_TEXT,
        render.AS_OF_PREFIX,
        *(heading for _, heading in render.ASSESSMENT_SECTIONS),
        *render.HELP_ITEMS,
        intake.INTAKE_INTRO,
        intake.INTAKE_OUTRO,
        *intake.GENERIC_INTAKE_QUESTIONS,
        *(q for questions in intake.INTAKE_QUESTIONS.values() for q in questions),
        answerer_module.NO_AUTHORITIES_TEXT,
        answerer_module.UNCOVERED_TEXT,
        answerer_module.OUT_OF_SCOPE_TEXT,
        *answerer_module.ERROR_TEXTS.values(),
        conversation.STATE_QUESTION,
        conversation.UNKNOWN_STATE,
        conversation.STATE_FIRST,
        conversation.ASK_AGAIN,
        conversation.NOT_A_STATE,
        conversation.NEAR_STATE_HINT.format(state="Georgia", code="GA"),
        conversation.WORD_CODE_HINT.format(state="Oklahoma", code="OK"),
        conversation.WORD_CODE_ASIDE.format(state="Oklahoma", code="OK"),
        conversation.CONFIRM_HINT.format(state="Georgia", code="GA"),
        conversation.NEAR_STATE_HINT_COMMAND.format(state="Georgia", code="GA"),
        conversation.WORD_CODE_HINT_COMMAND.format(state="Oklahoma", code="OK"),
        conversation.CONFIRM_HINT_COMMAND.format(state="Georgia", code="GA"),
        conversation.STATE_UNCHANGED.format(state="Georgia"),
        conversation.STATE_CURRENT.format(state="Georgia"),
        conversation.COVERED_NOTICE,
        conversation.UNCOVERED_NOTICE,
        conversation.NEW_CONVERSATION,
        conversation.NOTHING_TO_SKIP,
        conversation.EMPTY_MESSAGE,
        conversation.TOO_LONG,
        conversation.COMMANDS_TEXT,
        conversation.UNKNOWN_COMMAND,
    ]
    for code in ("GA", "CA", "TX", "OH"):
        place = jurisdiction(code)
        strings += [render.referral(place), render.help_section(place)]
        strings.append(answerer_module.UNCOVERED_TEXT.format(state=place.name))
    for label, _ in OUT_OF_SCOPE_GROUPS:
        strings.append(answerer_module.OUT_OF_SCOPE_TEXT.format(topic=label))
    return strings


@pytest.mark.parametrize("text", _fixed_strings())
def test_every_fixed_string_is_verdict_free(text):
    assert verdict_check(text) == []


def test_full_assessment_and_intake_texts_are_verdict_free():
    reply = assessment_reply(elements=[point("The landlord held a deposit.", "S1")])
    answerer, _, _ = make_answerer(reply)
    assert verdict_check(answerer.assess(SITUATION, None, GA).text) == []
    for questions in [*intake.INTAKE_QUESTIONS.values(), intake.GENERIC_INTAKE_QUESTIONS]:
        assert verdict_check(intake.intake_text(questions)) == []
