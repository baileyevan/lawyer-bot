"""Milestone 5 AC8-AC10: retrieval scoring with a fake search and a fake Corpus index."""

import pytest

from fixtures.evaluation import FakeSearch, corpus, expected, question, search_result
from lawyer_bot.evaluation import evaluate, format_report
from lawyer_bot.evaluation.runner import NOT_AVAILABLE

GA_DEPOSIT = "O.C.G.A. § 44-7-34"
GA_REMEDIES = "O.C.G.A. § 44-7-35"
GA_INJURY = "O.C.G.A. § 9-3-33"
GA_CONTRACT = "O.C.G.A. § 9-3-24"
OVERRULED = "1 Ga. 1"


@pytest.fixture
def index():
    return corpus(
        (1, "statute", GA_DEPOSIT),
        (2, "statute", GA_REMEDIES),
        (3, "statute", GA_INJURY),
        (4, "opinion", OVERRULED, True),
        (7, "statute", GA_CONTRACT),
    )


@pytest.fixture
def questions():
    return [
        question("GA-LT-01", expected(GA_DEPOSIT), expected(GA_REMEDIES)),
        question(
            "GA-PI-01",
            expected(GA_INJURY),
            expected("15 U.S.C. § 1692g", jurisdiction="federal"),
            practice_area="personal_injury",
            question_type="issue_assessment",
        ),
        question(
            "GA-DC-01", expected(GA_CONTRACT), practice_area="debt_consumer", question_type="intake"
        ),
        question(
            "CA-PI-01",
            expected("Cal. Code Civ. Proc. § 335.1", jurisdiction="CA"),
            practice_area="personal_injury",
        ),
        question(
            "GA-PI-02",
            expected(OVERRULED, kind="opinion", case_name="A v. B"),
            practice_area="personal_injury",
            landmark=True,
        ),
        question("GA-OOS-01", question_type="out_of_scope"),
    ]


@pytest.fixture
def search():
    return FakeSearch(
        {
            "question GA-LT-01": [
                search_result(9),
                search_result(2, GA_REMEDIES),
                search_result(2, GA_REMEDIES, piece_id=201),
                search_result(5),
                search_result(6),
                search_result(1, GA_DEPOSIT),
            ],
            "question GA-PI-01": [search_result(3, GA_INJURY)],
            "question GA-DC-01": [],
        }
    )


def by_id(report):
    return {result.question.id: result for result in report.results}


# --- AC8: per-question metrics and search calls ---


def test_search_called_once_per_evaluable_question(questions, search, index):
    evaluate(questions, search, index, k=10)
    assert search.calls == [
        ("question GA-LT-01", "GA", 10),
        ("question GA-PI-01", "GA", 10),
        ("question GA-DC-01", "GA", 10),
    ]


def test_exact_per_question_metrics(questions, search, index):
    results = by_id(evaluate(questions, search, index, k=10))

    deposit = results["GA-LT-01"]
    assert deposit.evaluated
    assert [item.rank for item in deposit.expected] == [6, 2]
    assert (deposit.hit_at_1, deposit.hit_at_5, deposit.hit_at_k) == (False, True, True)
    assert deposit.recall_at_k == 1.0
    assert deposit.reciprocal_rank == 0.5

    injury = results["GA-PI-01"]
    assert [item.rank for item in injury.expected] == [1, None]
    assert (injury.hit_at_1, injury.hit_at_5, injury.hit_at_k) == (True, True, True)
    assert injury.recall_at_k == 1.0  # scored on the available expected Authority only
    assert injury.reciprocal_rank == 1.0

    contract = results["GA-DC-01"]
    assert (contract.hit_at_1, contract.hit_at_5, contract.hit_at_k) == (False, False, False)
    assert contract.recall_at_k == 0.0 and contract.reciprocal_rank == 0.0
    assert [item.rank for item in contract.expected] == [None]


def test_k_limits_the_results_scored(questions, search, index):
    deposit = by_id(evaluate(questions, search, index, k=5))["GA-LT-01"]
    assert [item.rank for item in deposit.expected] == [None, 2]
    assert deposit.recall_at_k == 0.5
    assert len(deposit.retrieved) == 5
    assert search.calls[0] == ("question GA-LT-01", "GA", 5)

    top1 = by_id(evaluate(questions, search, index, k=1))["GA-LT-01"]
    assert (top1.hit_at_1, top1.hit_at_5, top1.hit_at_k) == (False, False, False)
    assert top1.reciprocal_rank == 0.0


def test_match_is_by_authority_id_not_citation_text(index):
    q = question("GA-LT-01", expected(GA_DEPOSIT))
    search = FakeSearch({"question GA-LT-01": [search_result(99, GA_DEPOSIT)]})
    result = evaluate([q], search, index).results[0]
    assert result.hit_at_k is False and result.expected[0].rank is None


@pytest.mark.parametrize("k", [0, 51, -1, True, 2.5, "10"])
def test_bad_k_raises_value_error(questions, search, index, k):
    with pytest.raises(ValueError, match="k must be"):
        evaluate(questions, search, index, k=k)
    assert search.calls == []


# --- AC9: not loaded and overruled ---


def test_not_evaluable_questions_are_not_searched(questions, search, index):
    results = by_id(evaluate(questions, search, index))
    for qid in ("CA-PI-01", "GA-PI-02", "GA-OOS-01"):
        assert results[qid].evaluated is False
        assert results[qid].hit_at_k is None and results[qid].recall_at_k is None
    assert results["CA-PI-01"].expected[0].status == "not_loaded"
    assert results["GA-PI-02"].expected[0].status == "overruled"


def test_not_loaded_list_is_apart_from_misses(questions, search, index):
    report = evaluate(questions, search, index)
    assert [
        (i.question_id, i.citation, i.kind, i.status, i.landmark) for i in report.not_loaded
    ] == [
        ("GA-PI-01", "15 U.S.C. § 1692g", "statute", "not_loaded", False),
        ("CA-PI-01", "Cal. Code Civ. Proc. § 335.1", "statute", "not_loaded", False),
        ("GA-PI-02", OVERRULED, "opinion", "overruled", True),
    ]
    assert [r.question.id for r in report.misses] == ["GA-DC-01"]
    assert [item.citation for item in report.misses[0].missed] == [GA_CONTRACT]


def test_only_ga_statutes_loaded_adds_no_misses():
    index = corpus((1, "statute", GA_DEPOSIT), (2, "statute", GA_INJURY))
    questions = [
        question(
            "GA-LT-01",
            expected(GA_DEPOSIT),
            expected("42 U.S.C. § 3604", jurisdiction="federal"),
        ),
        question("CA-LT-01", expected("Cal. Civ. Code § 1950.5", jurisdiction="CA")),
        question(
            "CA-PI-02",
            expected("13 Cal. 3d 804", kind="opinion", jurisdiction="CA", case_name="Li"),
            practice_area="personal_injury",
            landmark=True,
        ),
        question("TX-LT-01", expected("Tex. Prop. Code § 92.103", jurisdiction="TX")),
        question(
            "TX-DC-01",
            expected("12 C.F.R. § 1006.14", kind="regulation", jurisdiction="federal"),
            practice_area="debt_consumer",
        ),
    ]
    search = FakeSearch({"question GA-LT-01": [search_result(1, GA_DEPOSIT)]})
    report = evaluate(questions, search, index)

    assert report.misses == ()
    assert sum(len(r.missed) for r in report.results) == 0
    assert report.overall.evaluated == 1 and report.overall.not_evaluable == 4
    assert report.overall.recall_at_k == 1.0
    assert {i.citation for i in report.not_loaded} == {
        "42 U.S.C. § 3604",
        "Cal. Civ. Code § 1950.5",
        "13 Cal. 3d 804",
        "Tex. Prop. Code § 92.103",
        "12 C.F.R. § 1006.14",
    }
    assert [i.citation for i in report.not_loaded if i.landmark] == ["13 Cal. 3d 804"]
    text = format_report(report)
    assert "Misses: 0 available expected Authorities" in text
    assert "CA-PI-02  opinion  Li, 13 Cal. 3d 804  [landmark]" in text


# --- AC10: aggregates ---


def group(groups, name):
    return next(g for g in groups if g.name == name)


def test_overall_aggregates(questions, search, index):
    overall = evaluate(questions, search, index).overall
    assert (overall.questions, overall.evaluated, overall.not_evaluable) == (5, 3, 2)
    assert overall.hit_at_1 == pytest.approx(1 / 3)
    assert overall.hit_at_5 == pytest.approx(2 / 3)
    assert overall.hit_at_k == pytest.approx(2 / 3)
    assert overall.recall_at_k == pytest.approx(2 / 3)
    assert overall.mrr == pytest.approx(0.5)


def test_group_aggregates(questions, search, index):
    report = evaluate(questions, search, index)
    assert [g.name for g in report.by_state] == ["GA", "CA"]
    ga = group(report.by_state, "GA")
    assert (ga.questions, ga.evaluated, ga.not_evaluable) == (4, 3, 1)

    ca = group(report.by_state, "CA")
    assert (ca.questions, ca.evaluated, ca.not_evaluable) == (1, 0, 1)
    assert (ca.hit_at_1, ca.hit_at_5, ca.hit_at_k, ca.recall_at_k, ca.mrr) == (None,) * 5

    injury = group(report.by_practice_area, "personal_injury")
    assert (injury.questions, injury.evaluated, injury.not_evaluable) == (3, 1, 2)
    assert injury.mrr == 1.0
    assert [g.name for g in report.by_practice_area] == [
        "personal_injury",
        "landlord_tenant",
        "debt_consumer",
    ]

    assert [g.name for g in report.by_question_type] == ["direct", "intake", "issue_assessment"]
    direct = group(report.by_question_type, "direct")
    assert (direct.questions, direct.evaluated, direct.mrr) == (3, 1, 0.5)
    assert group(report.by_question_type, "intake").mrr == 0.0


def test_out_of_scope_only_in_answer_metrics(questions, search, index):
    report = evaluate(questions, search, index)
    assert report.overall.questions == 5
    names = {g.name for g in report.by_question_type}
    assert "out_of_scope" not in names


def test_empty_groups_show_n_a_in_the_report(index):
    q = question("CA-PI-01", expected("Cal. Code Civ. Proc. § 335.1", jurisdiction="CA"))
    report = evaluate([q], FakeSearch(), index, k=10)
    text = format_report(report)
    overall = next(line for line in text.splitlines() if line.startswith("overall"))
    assert overall.split() == ["overall", "1", "0", "1", "n/a", "n/a", "n/a", "n/a", "n/a"]
    assert report.overall.mrr is None
    assert f"answer metrics: {NOT_AVAILABLE}" in text


def test_as_of_dates_come_from_the_results(questions, search, index):
    report = evaluate(questions, search, index)
    assert [d.isoformat() for d in report.as_of_dates] == ["2022-11-01"]


# --- Milestone 6 AC32, AC33: answer errors and the citation cap ---


def test_a_failing_answer_fn_is_recorded_per_question(index):
    from lawyer_bot.evaluation import EvalAnswer, to_json, to_markdown

    questions = [
        question("GA-LT-01", expected(GA_DEPOSIT)),
        question("GA-LT-02", expected(GA_REMEDIES)),
        question("GA-OOS-01", question_type="out_of_scope"),
    ]

    def answer_fn(text, state):
        if text == "question GA-LT-02":
            raise ConnectionError("model down at SECRET-HOST")
        if text == "question GA-OOS-01":
            return EvalAnswer("Outside what I cover.", [], declined=True)
        return EvalAnswer("Answer.", [GA_DEPOSIT])

    report = evaluate(questions, FakeSearch(), index, answer_fn=answer_fn)
    records = {r.question.id: r.answer for r in report.results}
    assert records["GA-LT-02"].error == "ConnectionError"
    assert records["GA-LT-01"].error is None
    assert report.answer_errors == 1
    metrics = {name: (r.numerator, r.denominator) for name, r in report.answer_metrics.items()}
    assert metrics["no_verdict_rate"] == (2, 2)
    assert metrics["false_decline_rate"] == (0, 1)
    assert metrics["decline_accuracy"] == (1, 1)
    assert metrics["expected_cited"] == (1, 1)
    assert metrics["citation_grounded"] == (1, 1)
    text = format_report(report)
    assert "answer errors: 1" in text and "GA-LT-02  ConnectionError" in text
    assert "SECRET-HOST" not in text
    data = to_json(report)
    assert data["answer_errors"] == 1
    lt02 = next(q for q in data["questions"] if q["id"] == "GA-LT-02")
    assert lt02["answer"]["error"] == "ConnectionError"
    assert "Answer errors: 1" in to_markdown(report)


def test_cited_citations_are_capped_and_cleaned(index):
    from lawyer_bot.evaluation import EvalAnswer, to_json

    long = ["\x1b[31m" + "x" * 1000 + "\x00" for _ in range(50)]
    q = question("GA-LT-01", expected(GA_DEPOSIT))
    report = evaluate([q], FakeSearch(), index, answer_fn=lambda t, s: EvalAnswer("a", long))
    cited = report.results[0].answer.cited_citations
    assert len(cited) == 20
    assert all(len(c) == 200 for c in cited)
    assert all("\x1b" not in c and "\x00" not in c for c in cited)
    saved = to_json(report)["questions"][0]["answer"]["cited_citations"]
    assert saved == list(cited)


def test_no_answer_errors_line_without_answers(index):
    report = evaluate([question("GA-LT-01", expected(GA_DEPOSIT))], FakeSearch(), index)
    assert "answer errors" not in format_report(report)
    assert NOT_AVAILABLE == "not available (run with --answers)"
