"""Evaluation of retrieval and answers over a reviewed question set (brief R25, R26).

`load_question_set()` reads the packaged `test_set.toml`. `evaluate(questions, search_fn,
corpus, k=..., answer_fn=...)` scores retrieval against each question's expected
Authorities; the answer metrics stay "not available" unless an `AnswerFn` is supplied
(`lawyer_bot.answering.make_answer_fn`, or `run --answers`). Run it with
`python -m lawyer_bot.evaluation {validate,run}`.
Importing this package loads no embedding model.
"""

from lawyer_bot.evaluation.answers import VERDICT_PHRASES, AnswerFn, EvalAnswer, verdict_check
from lawyer_bot.evaluation.corpus import (
    AuthorityRow,
    CorpusIndex,
    ExpectedStatus,
    IndexedAuthority,
    ScopeRow,
    load_corpus_index,
    load_corpus_scope,
)
from lawyer_bot.evaluation.questions import (
    EvalQuestion,
    ExpectedAuthority,
    QuestionSetError,
    load_question_set,
    normalise_citation,
)
from lawyer_bot.evaluation.report import (
    PublishError,
    RunInfo,
    format_report,
    publish,
    save,
    to_json,
    to_markdown,
    to_published_markdown,
)
from lawyer_bot.evaluation.runner import EvalReport, GroupMetrics, QuestionResult, evaluate

__all__ = [
    "VERDICT_PHRASES",
    "AnswerFn",
    "AuthorityRow",
    "CorpusIndex",
    "EvalAnswer",
    "EvalQuestion",
    "EvalReport",
    "ExpectedAuthority",
    "ExpectedStatus",
    "GroupMetrics",
    "IndexedAuthority",
    "QuestionResult",
    "PublishError",
    "QuestionSetError",
    "RunInfo",
    "ScopeRow",
    "evaluate",
    "format_report",
    "load_corpus_index",
    "load_corpus_scope",
    "load_question_set",
    "normalise_citation",
    "publish",
    "save",
    "to_json",
    "to_markdown",
    "to_published_markdown",
    "verdict_check",
]
