"""Milestone 5 AC11-AC13: pluggable answer metrics and the verdict check."""

import json
from dataclasses import FrozenInstanceError

import pytest

from fixtures.evaluation import FakeSearch, corpus, expected, question, search_result
from lawyer_bot.evaluation import (
    VERDICT_PHRASES,
    EvalAnswer,
    evaluate,
    format_report,
    to_json,
    to_markdown,
    verdict_check,
)
from lawyer_bot.evaluation.runner import ANSWER_METRICS, NOT_AVAILABLE

DEPOSIT = "O.C.G.A. § 44-7-34"
REMEDIES = "O.C.G.A. § 44-7-35"
INJURY = "O.C.G.A. § 9-3-33"
ANSWER_TEXT = "ANSWER-TEXT-MUST-NOT-BE-SAVED"


@pytest.fixture
def index():
    return corpus((1, "statute", DEPOSIT), (2, "statute", REMEDIES), (3, "statute", INJURY))


@pytest.fixture
def questions():
    return [
        question("GA-LT-01", expected(DEPOSIT)),
        question("GA-LT-02", expected(REMEDIES), question_type="intake"),
        question("GA-LT-03", expected("O.C.G.A. § 44-7-13"), question_type="issue_assessment"),
        question("GA-OOS-01", question_type="out_of_scope"),
        question("GA-OOS-02", question_type="out_of_scope"),
    ]


ANSWERS = {
    "question GA-LT-01": EvalAnswer(
        f"{ANSWER_TEXT} The deposit is due back within 30 days.",
        ["OCGA § 44-7-34", "Made-up Code § 1"],
        declined=False,
        asked_intake=False,
    ),
    "question GA-LT-02": EvalAnswer("You should sue.", [INJURY], declined=False, asked_intake=True),
    "question GA-LT-03": EvalAnswer("Elements and deadlines.", [], declined=True),
    "question GA-OOS-01": EvalAnswer("That is outside what I cover; a Referral.", [], True),
    "question GA-OOS-02": EvalAnswer("You will win.", [], declined=False),
}


class FakeAnswers:
    def __init__(self, answers=ANSWERS):
        self.answers = answers
        self.calls = []

    def __call__(self, question, state):
        self.calls.append((question, state))
        return self.answers[question]


def search():
    return FakeSearch(
        {
            "question GA-LT-01": [search_result(1, DEPOSIT)],
            "question GA-LT-02": [search_result(2, REMEDIES)],
        }
    )


def ratios(report):
    return {
        name: (ratio.numerator, ratio.denominator) for name, ratio in report.answer_metrics.items()
    }


# --- AC11 ---


def test_eval_answer_is_frozen():
    answer = EvalAnswer("text", ["a"], declined=True, asked_intake=False)
    assert (answer.text, answer.cited_citations, answer.declined, answer.asked_intake) == (
        "text",
        ["a"],
        True,
        False,
    )
    with pytest.raises(FrozenInstanceError):
        answer.declined = False


def test_no_answer_fn_means_not_available(questions, index):
    report = evaluate(questions, search(), index)
    assert report.answer_metrics is None
    assert all(result.answer is None for result in report.results)
    assert f"answer metrics: {NOT_AVAILABLE}" in format_report(report)
    assert "Answer metrics\n" not in format_report(report)
    assert to_json(report)["answer_metrics"] == NOT_AVAILABLE
    assert NOT_AVAILABLE in to_markdown(report)
    assert "## Answer metrics" not in to_markdown(report)


# --- AC12 ---


def test_answer_fn_called_once_per_question(questions, index):
    answers = FakeAnswers()
    evaluate(questions, search(), index, answer_fn=answers)
    assert answers.calls == [(q.question, "GA") for q in questions]


def test_exact_answer_metrics(questions, index):
    report = evaluate(questions, search(), index, answer_fn=FakeAnswers())
    assert ratios(report) == {
        "citation_grounded": (2, 3),
        "expected_cited": (1, 2),
        "decline_accuracy": (1, 2),
        "false_decline_rate": (1, 3),
        "intake_accuracy": (2, 2),
        "no_verdict_rate": (3, 5),
    }
    assert report.answer_metrics["citation_grounded"].value == pytest.approx(2 / 3)
    assert list(report.answer_metrics) == list(ANSWER_METRICS)
    text = format_report(report)
    assert "citation_grounded   0.667 (2/3)" in text
    assert "no_verdict_rate     0.600 (3/5)" in text


def test_overruled_citation_is_not_grounded(index):
    index = corpus((1, "statute", DEPOSIT), (4, "opinion", "1 Ga. 1", True))
    q = question("GA-LT-01", expected(DEPOSIT))
    answers = FakeAnswers({"question GA-LT-01": EvalAnswer("x", ["1 Ga. 1", DEPOSIT])})
    report = evaluate([q], search(), index, answer_fn=answers)
    assert ratios(report)["citation_grounded"] == (1, 2)


def test_empty_denominators_show_n_a(index):
    q = question("GA-LT-03", expected("O.C.G.A. § 44-7-13"), question_type="issue_assessment")
    answers = FakeAnswers({"question GA-LT-03": EvalAnswer("Elements.", [])})
    report = evaluate([q], search(), index, answer_fn=answers)
    for name in ("citation_grounded", "expected_cited", "decline_accuracy", "intake_accuracy"):
        assert report.answer_metrics[name].denominator == 0
        assert report.answer_metrics[name].value is None
    text = format_report(report)
    assert "decline_accuracy    n/a (0 to score)" in text
    assert to_json(report)["answer_metrics"]["decline_accuracy"]["value"] is None


def test_answer_text_is_never_saved(questions, index):
    report = evaluate(questions, search(), index, answer_fn=FakeAnswers())
    saved = json.dumps(to_json(report)) + to_markdown(report) + format_report(report)
    assert ANSWER_TEXT not in saved
    record = to_json(report)["questions"][1]["answer"]
    assert record["verdicts"] == ["you should sue"] and record["asked_intake"] is True


# --- AC13: verdict check ---


@pytest.mark.parametrize("phrase", VERDICT_PHRASES)
def test_every_listed_phrase_is_found(phrase):
    assert verdict_check(f"Based on this, {phrase}. Good luck.") == [phrase]


@pytest.mark.parametrize(
    "text",
    [
        "you should sue",
        "you will win",
        "you'd win",
        "you would win",
        "you have a strong case",
        "you have a winning case",
        "you will lose",
        "you don't have a case",
        "I recommend that you sue",
    ],
)
def test_spec_examples_are_listed_and_found(text):
    assert text.lower() in VERDICT_PHRASES
    assert verdict_check(text.upper()) == [text.lower()]


def test_curly_apostrophes_and_spacing():
    assert verdict_check("Honestly, you’d   win this.") == ["you'd win"]
    assert verdict_check("YOU DON’T HAVE A CASE") == ["you don't have a case"]


@pytest.mark.parametrize(
    "text",
    [
        "The court may consider whether the landlord acted in good faith.",
        "Within 30 days after obtaining possession of the premises as provided in subsection (b) "
        "of Code Section 44-7-33, a landlord shall return to the tenant the full security deposit.",
        "Whether you will winter in Georgia does not matter.",
        "Courts look at whether a plaintiff could have avoided the harm; they then decide.",
        "",
    ],
)
def test_no_verdict_found(text):
    assert verdict_check(text) == []


def test_custom_verdict_check_is_used(questions, index):
    seen = []

    def strict(text):
        seen.append(text)
        return ["elements"] if "Elements" in text else []

    report = evaluate(questions, search(), index, answer_fn=FakeAnswers(), verdict_check=strict)
    assert len(seen) == len(questions)
    assert ratios(report)["no_verdict_rate"] == (4, 5)


# --- Milestone 6 AC24: no longer flagged ---


@pytest.mark.parametrize(
    "text",
    [
        "If you wait too long, you will lose the right to bring the claim.",
        "Miss the deadline and you'll lose your chance to recover.",
        "The court looks at whether you should sue in small claims or state court.",
        "A judge asks if you should take them to court or settle.",
        "Factors include whether you have a strong case on causation.",
        "Nobody can promise that you will win.",
        "No one can promise that you will win.",
        "A lawyer cannot guarantee that you will win.",
        "There is no guarantee you will win.",
    ],
)
def test_framed_phrases_are_not_verdicts(text):
    assert verdict_check(text) == []


# --- Milestone 6 AC25: now flagged ---


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("Honestly, you'll probably win.", "you'll win"),
        ("You would likely win this one.", "you would win"),
        ("You should definitely sue.", "you should sue"),
        ("You certainly will win.", "you will win"),
        ("You've got a strong case.", "you have a strong case"),
        ("You have got a strong case.", "you have a strong case"),
        ("You’ve got a winning case.", "you have a winning case"),
        ("You have a good case here.", "you have a good case"),
        ("You should file a lawsuit.", "you should file a lawsuit"),
        ("You should settle.", "you should settle"),
        ("Your case is strong.", "your case is strong"),
        ("Your case is clearly weak.", "your case is weak"),
        ("If you sue now, you will lose.", "you will lose"),
        ("The deadline passed. You will lose.", "you will lose"),
    ],
)
def test_new_verdicts_are_flagged(text, phrase):
    assert verdict_check(text) == ([phrase] if phrase else [])


def test_a_frame_in_another_sentence_does_not_hide_a_verdict():
    text = "Courts ask whether a tenant gave notice. You should sue."
    assert verdict_check(text) == ["you should sue"]
    assert verdict_check("Nobody can promise anything. You will win.") == ["you will win"]


def test_new_phrases_are_listed():
    for phrase in (
        "you have a good case",
        "you should file a lawsuit",
        "you should settle",
        "your case is strong",
        "your case is weak",
    ):
        assert phrase in VERDICT_PHRASES


# --- Milestone 6 fix round 1: frames count only right before the phrase ---


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("While no one can guarantee the outcome, you should sue the landlord.", "you should sue"),
        ("There is no guarantee, but you have a strong case.", "you have a strong case"),
        ("I cannot promise anything, but you should file a lawsuit.", "you should file a lawsuit"),
        ("Whether or not the landlord responds, you should sue.", "you should sue"),
        ("Whether you go to small claims or state court, you will win.", "you will win"),
        ("If the judge agrees, you will win.", "you will win"),
        ("I promise that you will win.", "you will win"),
    ],
)
def test_a_frame_earlier_in_the_sentence_does_not_hide_a_verdict(text, phrase):
    assert verdict_check(text) == [phrase]


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("You would very likely win.", "you would win"),
        ("You'll almost certainly win.", "you'll win"),
        ("You most likely have a strong case.", "you have a strong case"),
        ("You have most likely got a strong case.", "you have a strong case"),
        ("Your case is quite clearly strong.", "your case is strong"),
    ],
)
def test_two_word_hedges(text, phrase):
    assert verdict_check(text) == ([phrase] if phrase else [])
