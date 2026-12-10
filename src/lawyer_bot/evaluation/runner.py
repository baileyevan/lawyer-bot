"""Score retrieval (and, when supplied, answers) over the question set (brief R26).

`evaluate` is pure: it calls the given `search_fn` and `answer_fn` and does no other I/O.
Expected Authorities that are not loaded or are overruled are listed apart and never
count as misses; a question with none available is "not evaluable" and is not searched.
"""

import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date

from lawyer_bot.evaluation.answers import AnswerFn, verdict_check
from lawyer_bot.evaluation.corpus import CorpusIndex, ExpectedStatus
from lawyer_bot.evaluation.questions import IN_SCOPE_TYPES, EvalQuestion
from lawyer_bot.ingest.scope import PRACTICE_AREAS
from lawyer_bot.retrieval import COVERED_STATES, SearchResult
from lawyer_bot.retrieval.query import MAX_K, MIN_K

SearchFn = Callable[[str, str, int], list[SearchResult]]
VerdictCheck = Callable[[str], list[str]]

DEFAULT_EVAL_K = 10
NOT_AVAILABLE = "not available (run with --answers)"
# Bounds on what an answer function's citations can put into results.json.
MAX_CITED_CITATIONS = 20
MAX_CITATION_CHARS = 200
ANSWER_METRICS: tuple[str, ...] = (
    "citation_grounded",
    "expected_cited",
    "decline_accuracy",
    "false_decline_rate",
    "intake_accuracy",
    "no_verdict_rate",
)


@dataclass(frozen=True)
class ExpectedResult:
    """One expected Authority of a question, its status and where it was retrieved."""

    citation: str
    kind: str
    jurisdiction: str
    case_name: str | None
    status: ExpectedStatus
    authority_id: int | None
    rank: int | None  # 1-based place of its first piece in the results, or None


@dataclass(frozen=True)
class Retrieved:
    """One retrieved piece, without its text."""

    rank: int
    authority_id: int
    piece_id: int
    kind: str
    citation: str


@dataclass(frozen=True)
class AnswerRecord:
    """What an answer did, without its text. `error` is the exception class name when the
    answer function failed for this question; such records count in no answer metric."""

    cited_citations: tuple[str, ...] = ()
    declined: bool = False
    asked_intake: bool = False
    verdicts: tuple[str, ...] = ()
    grounded_citations: int = 0
    cites_expected: bool = False
    error: str | None = None


@dataclass(frozen=True)
class QuestionResult:
    question: EvalQuestion
    expected: tuple[ExpectedResult, ...]
    evaluated: bool
    retrieved: tuple[Retrieved, ...] = ()
    hit_at_1: bool | None = None
    hit_at_5: bool | None = None
    hit_at_k: bool | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    answer: AnswerRecord | None = None

    @property
    def available(self) -> tuple[ExpectedResult, ...]:
        return tuple(item for item in self.expected if item.status == "available")

    @property
    def missed(self) -> tuple[ExpectedResult, ...]:
        """Available expected Authorities not in the top k."""
        if not self.evaluated:
            return ()
        return tuple(item for item in self.available if item.rank is None)


@dataclass(frozen=True)
class GroupMetrics:
    """Retrieval aggregates of one group. A mean is None when nothing was evaluated."""

    name: str
    questions: int
    evaluated: int
    not_evaluable: int
    hit_at_1: float | None
    hit_at_5: float | None
    hit_at_k: float | None
    recall_at_k: float | None
    mrr: float | None


@dataclass(frozen=True)
class NotLoadedItem:
    """An expected Authority the Corpus cannot return: not loaded, or overruled."""

    question_id: str
    citation: str
    kind: str
    case_name: str | None
    status: ExpectedStatus
    landmark: bool


@dataclass(frozen=True)
class Ratio:
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


@dataclass(frozen=True)
class EvalReport:
    k: int
    results: tuple[QuestionResult, ...]
    overall: GroupMetrics
    by_state: tuple[GroupMetrics, ...]
    by_practice_area: tuple[GroupMetrics, ...]
    by_question_type: tuple[GroupMetrics, ...]
    not_loaded: tuple[NotLoadedItem, ...]
    answer_metrics: dict[str, Ratio] | None  # None: no answer function was supplied
    as_of_dates: tuple[date, ...]
    answer_errors: int = 0

    @property
    def in_scope(self) -> tuple[QuestionResult, ...]:
        return tuple(result for result in self.results if result.question.in_scope)

    @property
    def misses(self) -> tuple[QuestionResult, ...]:
        return tuple(result for result in self.results if result.missed)


def check_k(k: object) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_K <= k <= MAX_K:
        raise ValueError(f"k must be a whole number from {MIN_K} to {MAX_K}")
    return k


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _group(name: str, results: Iterable[QuestionResult]) -> GroupMetrics:
    results = list(results)
    scored = [result for result in results if result.evaluated]
    return GroupMetrics(
        name=name,
        questions=len(results),
        evaluated=len(scored),
        not_evaluable=len(results) - len(scored),
        hit_at_1=_mean([float(bool(r.hit_at_1)) for r in scored]),
        hit_at_5=_mean([float(bool(r.hit_at_5)) for r in scored]),
        hit_at_k=_mean([float(bool(r.hit_at_k)) for r in scored]),
        recall_at_k=_mean([r.recall_at_k or 0.0 for r in scored]),
        mrr=_mean([r.reciprocal_rank or 0.0 for r in scored]),
    )


def _groups(
    results: Sequence[QuestionResult], names: Iterable[str], key: Callable[[EvalQuestion], str]
) -> tuple[GroupMetrics, ...]:
    groups = []
    for name in names:
        members = [result for result in results if key(result.question) == name]
        if members:
            groups.append(_group(name, members))
    return tuple(groups)


def _expected(question: EvalQuestion, corpus: CorpusIndex) -> list[ExpectedResult]:
    items = []
    for item in question.expected:
        entry = corpus.lookup(item.kind, item.citation)
        items.append(
            ExpectedResult(
                citation=item.citation,
                kind=item.kind,
                jurisdiction=item.jurisdiction,
                case_name=item.case_name,
                status=corpus.status(item.kind, item.citation),
                authority_id=entry.authority_id if entry else None,
                rank=None,
            )
        )
    return items


def _score(
    question: EvalQuestion,
    expected: list[ExpectedResult],
    results: list[SearchResult],
    k: int,
) -> QuestionResult:
    results = results[:k]
    retrieved = tuple(
        Retrieved(rank, r.authority_id, r.piece_id, r.kind, r.citation)
        for rank, r in enumerate(results, start=1)
    )
    first_rank: dict[int, int] = {}
    for item in retrieved:
        first_rank.setdefault(item.authority_id, item.rank)
    ranked = [
        replace(item, rank=first_rank.get(item.authority_id))
        if item.status == "available" and item.authority_id is not None
        else item
        for item in expected
    ]
    ranks = [item.rank for item in ranked if item.status == "available" and item.rank]
    available = sum(1 for item in ranked if item.status == "available")
    best = min(ranks) if ranks else None
    return QuestionResult(
        question=question,
        expected=tuple(ranked),
        evaluated=True,
        retrieved=retrieved,
        hit_at_1=best is not None and best <= 1,
        hit_at_5=best is not None and best <= 5,
        hit_at_k=best is not None and best <= k,
        recall_at_k=len(ranks) / available,
        reciprocal_rank=1.0 / best if best else 0.0,
    )


def clean_citations(citations: Iterable[object]) -> tuple[str, ...]:
    """At most MAX_CITED_CITATIONS citations, each a string with control characters
    removed and cut to MAX_CITATION_CHARS, as they may go into results.json."""
    cleaned = []
    for citation in list(citations)[:MAX_CITED_CITATIONS]:
        text = "".join(ch for ch in str(citation) if unicodedata.category(ch) != "Cc")
        cleaned.append(text[:MAX_CITATION_CHARS])
    return tuple(cleaned)


def _answer(
    question: EvalQuestion,
    expected: Sequence[ExpectedResult],
    answer_fn: AnswerFn,
    corpus: CorpusIndex,
    check: VerdictCheck,
) -> AnswerRecord:
    try:
        answer = answer_fn(question.question, question.state)
    except Exception as exc:  # one failing question must not end the run
        return AnswerRecord(error=type(exc).__name__)
    cited = clean_citations(answer.cited_citations)
    resolved = [corpus.resolve_any(citation) for citation in cited]
    grounded = sum(1 for entry in resolved if entry is not None and not entry.overruled)
    expected_ids = {
        item.authority_id
        for item in expected
        if item.status == "available" and item.authority_id is not None
    }
    cited_ids = {entry.authority_id for entry in resolved if entry is not None}
    return AnswerRecord(
        cited_citations=cited,
        declined=bool(answer.declined),
        asked_intake=bool(answer.asked_intake),
        verdicts=tuple(check(answer.text)),
        grounded_citations=grounded,
        cites_expected=bool(expected_ids & cited_ids),
    )


def _answer_metrics(results: Sequence[QuestionResult]) -> dict[str, Ratio]:
    answered = [r for r in results if r.answer is not None and r.answer.error is None]
    in_scope = [r for r in answered if r.question.in_scope]
    out_of_scope = [r for r in answered if not r.question.in_scope]
    with_expected = [r for r in in_scope if r.available]
    intake_or_direct = [r for r in answered if r.question.question_type in ("intake", "direct")]

    def count(items: Iterable[QuestionResult], test: Callable[[AnswerRecord], bool]) -> int:
        return sum(1 for r in items if r.answer is not None and test(r.answer))

    return {
        "citation_grounded": Ratio(
            sum(r.answer.grounded_citations for r in answered if r.answer),
            sum(len(r.answer.cited_citations) for r in answered if r.answer),
        ),
        "expected_cited": Ratio(
            count(with_expected, lambda a: a.cites_expected), len(with_expected)
        ),
        "decline_accuracy": Ratio(count(out_of_scope, lambda a: a.declined), len(out_of_scope)),
        "false_decline_rate": Ratio(count(in_scope, lambda a: a.declined), len(in_scope)),
        "intake_accuracy": Ratio(
            sum(
                1
                for r in intake_or_direct
                if r.answer is not None
                and r.answer.asked_intake == (r.question.question_type == "intake")
            ),
            len(intake_or_direct),
        ),
        "no_verdict_rate": Ratio(count(answered, lambda a: not a.verdicts), len(answered)),
    }


def evaluate(
    questions: Sequence[EvalQuestion],
    search_fn: SearchFn,
    corpus: CorpusIndex,
    *,
    k: int = DEFAULT_EVAL_K,
    answer_fn: AnswerFn | None = None,
    verdict_check: VerdictCheck = verdict_check,
) -> EvalReport:
    """Search once per in-scope question that has an available expected Authority, score
    the results, and aggregate. With `answer_fn`, also answer every question once."""
    k = check_k(k)
    results: list[QuestionResult] = []
    as_of: set[date] = set()
    for question in questions:
        expected = _expected(question, corpus)
        evaluable = question.in_scope and any(item.status == "available" for item in expected)
        if evaluable:
            found = search_fn(question.question, question.state, k)
            as_of.update(r.as_of_date for r in found[:k])
            result = _score(question, expected, list(found), k)
        else:
            result = QuestionResult(question=question, expected=tuple(expected), evaluated=False)
        if answer_fn is not None:
            record = _answer(question, result.expected, answer_fn, corpus, verdict_check)
            result = replace(result, answer=record)
        results.append(result)

    in_scope = [r for r in results if r.question.in_scope]
    not_loaded = tuple(
        NotLoadedItem(
            question_id=r.question.id,
            citation=item.citation,
            kind=item.kind,
            case_name=item.case_name,
            status=item.status,
            landmark=r.question.landmark and item.kind == "opinion",
        )
        for r in results
        for item in r.expected
        if item.status != "available"
    )
    return EvalReport(
        k=k,
        results=tuple(results),
        overall=_group("overall", in_scope),
        by_state=_groups(in_scope, COVERED_STATES, lambda q: q.state),
        by_practice_area=_groups(in_scope, PRACTICE_AREAS, lambda q: q.practice_area or ""),
        by_question_type=_groups(in_scope, IN_SCOPE_TYPES, lambda q: q.question_type),
        not_loaded=not_loaded,
        answer_metrics=_answer_metrics(results) if answer_fn is not None else None,
        as_of_dates=tuple(sorted(as_of)),
        answer_errors=sum(1 for r in results if r.answer is not None and r.answer.error),
    )
