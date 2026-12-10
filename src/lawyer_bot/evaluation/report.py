"""The evaluation report: printed text, `results.json` and `summary.md` (brief R26, R27).

Nothing here prints or saves piece text or answer text: only ids, citations, statuses,
ranks and metrics (brief R5, R7).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any

from lawyer_bot.evaluation.runner import (
    ANSWER_METRICS,
    NOT_AVAILABLE,
    EvalReport,
    GroupMetrics,
    QuestionResult,
    Ratio,
)

RESULTS_NAME = "results.json"
SUMMARY_NAME = "summary.md"
TOP_N_IN_MISSES = 3
RUN_DIR_FORMAT = "%Y%m%d-%H%M%S"
NOT_APPLICABLE = "n/a"


@dataclass(frozen=True)
class RunInfo:
    """Facts about one run that the pure evaluation does not know."""

    started_at: datetime
    question_file: str
    state_filter: str | None = None
    git_commit: str | None = None

    @property
    def question_file_name(self) -> str:
        """The file name only, never the folders it is in."""
        return _file_name(self.question_file)


def _file_name(path: str) -> str:
    # Both separators, whatever the platform, so no folder name can slip through.
    return PurePath(path.replace("\\", "/")).name


def _number(value: float | None) -> str:
    return NOT_APPLICABLE if value is None else f"{value:.3f}"


def _ratio(ratio: Ratio) -> str:
    if ratio.value is None:
        return f"{NOT_APPLICABLE} (0 to score)"
    return f"{ratio.value:.3f} ({ratio.numerator}/{ratio.denominator})"


def _headers(k: int) -> list[str]:
    return [
        "group",
        "questions",
        "evaluated",
        "not evaluable",
        "hit@1",
        "hit@5",
        f"hit@{k}",
        f"recall@{k}",
        "MRR",
    ]


def _groups(report: EvalReport) -> list[tuple[str, GroupMetrics]]:
    rows = [("overall", report.overall)]
    rows += [(f"state {g.name}", g) for g in report.by_state]
    rows += [(f"area {g.name}", g) for g in report.by_practice_area]
    rows += [(f"type {g.name}", g) for g in report.by_question_type]
    return rows


def _cells(label: str, group: GroupMetrics) -> list[str]:
    return [
        label,
        str(group.questions),
        str(group.evaluated),
        str(group.not_evaluable),
        _number(group.hit_at_1),
        _number(group.hit_at_5),
        _number(group.hit_at_k),
        _number(group.recall_at_k),
        _number(group.mrr),
    ]


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]

    def line(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = [cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True)]
        return "  ".join([first, *rest]).rstrip()

    return [line(headers), *(line(row) for row in rows)]


def _counts(report: EvalReport) -> dict[str, int]:
    results = report.results
    expected = [item for r in results for item in r.expected]
    return {
        "questions": len(results),
        "in_scope": len(report.in_scope),
        "out_of_scope": len(results) - len(report.in_scope),
        "evaluated": report.overall.evaluated,
        "not_evaluable": report.overall.not_evaluable,
        "landmark": sum(1 for r in results if r.question.landmark),
        "expected": len(expected),
        "expected_available": sum(1 for item in expected if item.status == "available"),
        "expected_not_loaded": sum(1 for item in expected if item.status == "not_loaded"),
        "expected_overruled": sum(1 for item in expected if item.status == "overruled"),
        "misses": sum(len(r.missed) for r in results),
    }


def _as_of(report: EvalReport) -> str:
    return ", ".join(d.isoformat() for d in report.as_of_dates) or "none (nothing retrieved)"


def _top(result: QuestionResult, n: int = TOP_N_IN_MISSES) -> str:
    return "; ".join(item.citation for item in result.retrieved[:n]) or "nothing retrieved"


def _label(citation: str, case_name: str | None) -> str:
    return f"{case_name}, {citation}" if case_name else citation


def format_report(report: EvalReport, info: RunInfo | None = None) -> str:
    """The text the `run` command prints."""
    counts = _counts(report)
    lines = ["Retrieval evaluation (brief R26)"]
    if info is not None:
        lines.append(f"state filter: {info.state_filter or 'all'}")
    lines += [
        f"As-of Dates of the Authorities seen: {_as_of(report)}",
        f"k: {report.k}",
        f"questions: {counts['questions']} ({counts['in_scope']} in scope, "
        f"{counts['out_of_scope']} out of scope, {counts['landmark']} landmark)",
        f"in scope: {counts['evaluated']} evaluated, {counts['not_evaluable']} not evaluable "
        "(no expected Authority in the Corpus)",
        f"expected Authorities: {counts['expected']} ({counts['expected_available']} available, "
        f"{counts['expected_not_loaded']} not loaded, {counts['expected_overruled']} overruled)",
    ]
    if report.answer_metrics is None:
        lines.append(f"answer metrics: {NOT_AVAILABLE}")
    lines += ["", "Retrieval metrics (means over evaluated questions; n/a = none evaluated)"]
    lines += _table(_headers(report.k), [_cells(label, g) for label, g in _groups(report)])

    if report.answer_metrics is not None:
        lines += ["", "Answer metrics (questions with an answer error are left out)"]
        lines += _table(
            ["metric", "value"],
            [[name, _ratio(report.answer_metrics[name])] for name in ANSWER_METRICS],
        )
        lines.append(f"answer errors: {report.answer_errors}")
        for result in report.results:
            if result.answer is not None and result.answer.error:
                lines.append(f"  {result.question.id}  {result.answer.error}")

    misses = report.misses
    lines += ["", f"Misses: {counts['misses']} available expected Authorities not in the top k"]
    for result in misses:
        missed = "; ".join(_label(item.citation, item.case_name) for item in result.missed)
        lines.append(f"  {result.question.id}  expected: {missed}  top 3: {_top(result)}")
    if not misses:
        lines.append("  none")

    lines += [
        "",
        f"Not loaded: {len(report.not_loaded)} expected Authorities the Corpus cannot return "
        "(not counted as misses)",
    ]
    for item in report.not_loaded:
        flag = "  [landmark]" if item.landmark else ""
        status = "" if item.status == "not_loaded" else f"  ({item.status})"
        lines.append(
            f"  {item.question_id}  {item.kind}  {_label(item.citation, item.case_name)}"
            f"{status}{flag}"
        )
    if not report.not_loaded:
        lines.append("  none")
    return "\n".join(lines)


def _group_json(group: GroupMetrics) -> dict[str, Any]:
    return {
        "name": group.name,
        "questions": group.questions,
        "evaluated": group.evaluated,
        "not_evaluable": group.not_evaluable,
        "hit_at_1": group.hit_at_1,
        "hit_at_5": group.hit_at_5,
        "hit_at_k": group.hit_at_k,
        "recall_at_k": group.recall_at_k,
        "mrr": group.mrr,
    }


def _result_json(result: QuestionResult) -> dict[str, Any]:
    question = result.question
    record: dict[str, Any] = {
        "id": question.id,
        "state": question.state,
        "practice_area": question.practice_area,
        "question_type": question.question_type,
        "landmark": question.landmark,
        "evaluated": result.evaluated,
        "expected": [
            {
                "citation": item.citation,
                "kind": item.kind,
                "jurisdiction": item.jurisdiction,
                "case_name": item.case_name,
                "status": item.status,
                "authority_id": item.authority_id,
                "rank": item.rank,
            }
            for item in result.expected
        ],
        "retrieved": [
            {
                "rank": item.rank,
                "authority_id": item.authority_id,
                "piece_id": item.piece_id,
                "kind": item.kind,
                "citation": item.citation,
            }
            for item in result.retrieved
        ],
        "hit_at_1": result.hit_at_1,
        "hit_at_5": result.hit_at_5,
        "hit_at_k": result.hit_at_k,
        "recall_at_k": result.recall_at_k,
        "reciprocal_rank": result.reciprocal_rank,
        "answer": None,
    }
    if result.answer is not None:
        record["answer"] = {
            "cited_citations": list(result.answer.cited_citations),
            "declined": result.answer.declined,
            "asked_intake": result.answer.asked_intake,
            "verdicts": list(result.answer.verdicts),
            "grounded_citations": result.answer.grounded_citations,
            "cites_expected": result.answer.cites_expected,
            "error": result.answer.error,
        }
    return record


def to_json(report: EvalReport, info: RunInfo | None = None) -> dict[str, Any]:
    """Everything `results.json` holds: run metadata, aggregates and every question."""
    answers: dict[str, Any] | str
    if report.answer_metrics is None:
        answers = NOT_AVAILABLE
    else:
        answers = {
            name: {
                "numerator": ratio.numerator,
                "denominator": ratio.denominator,
                "value": ratio.value,
            }
            for name, ratio in report.answer_metrics.items()
        }
    return {
        "run": {
            "started_at": info.started_at.isoformat() if info else None,
            "question_file": info.question_file_name if info else None,
            "state_filter": info.state_filter if info else None,
            "git_commit": info.git_commit if info else None,
            "k": report.k,
            "as_of_dates": [d.isoformat() for d in report.as_of_dates],
        },
        "counts": _counts(report),
        "aggregates": {
            "overall": _group_json(report.overall),
            "by_state": [_group_json(g) for g in report.by_state],
            "by_practice_area": [_group_json(g) for g in report.by_practice_area],
            "by_question_type": [_group_json(g) for g in report.by_question_type],
        },
        "answer_metrics": answers,
        "answer_errors": report.answer_errors if report.answer_metrics is not None else None,
        "not_loaded": [
            {
                "question_id": item.question_id,
                "citation": item.citation,
                "kind": item.kind,
                "case_name": item.case_name,
                "status": item.status,
                "landmark": item.landmark,
            }
            for item in report.not_loaded
        ],
        "questions": [_result_json(result) for result in report.results],
    }


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_md_escape(cell) for cell in row) + " |" for row in rows]
    return lines


def to_markdown(report: EvalReport, info: RunInfo | None = None) -> str:
    """`summary.md`: aggregates and the not-loaded list, ready for the README (R27)."""
    counts = _counts(report)
    lines = ["# Retrieval evaluation", ""]
    if info is not None:
        lines.append(f"- Run: {info.started_at.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        lines.append(f"- Question file: {info.question_file_name}")
        lines.append(f"- State filter: {info.state_filter or 'all'}")
        if info.git_commit:
            lines.append(f"- Commit: `{info.git_commit}`")
    lines += [
        f"- As-of Dates of the Authorities seen: {_as_of(report)}",
        f"- k: {report.k}",
        f"- Questions: {counts['questions']} ({counts['in_scope']} in scope, "
        f"{counts['out_of_scope']} out of scope); {counts['evaluated']} evaluated, "
        f"{counts['not_evaluable']} not evaluable",
        f"- Expected Authorities: {counts['expected_available']} available, "
        f"{counts['expected_not_loaded']} not loaded, {counts['expected_overruled']} overruled",
    ]
    if report.answer_metrics is None:
        lines.append(f"- Answer metrics: {NOT_AVAILABLE}")
    lines += ["", "## Retrieval metrics", ""]
    lines += _md_table(_headers(report.k), [_cells(label, g) for label, g in _groups(report)])
    lines += [
        "",
        "Means over evaluated questions; n/a means no question in the group was evaluated.",
    ]
    if report.answer_metrics is not None:
        lines += ["", "## Answer metrics", ""]
        lines += _md_table(
            ["metric", "value"],
            [[name, _ratio(report.answer_metrics[name])] for name in ANSWER_METRICS],
        )
        lines += [
            "",
            f"Answer errors: {report.answer_errors} (left out of every answer metric).",
        ]
    lines += [
        "",
        "## Not loaded",
        "",
        "Expected Authorities the Corpus cannot return yet. They are not counted as misses.",
        "",
    ]
    if report.not_loaded:
        lines += _md_table(
            ["question", "kind", "citation", "status", "landmark"],
            [
                [
                    item.question_id,
                    item.kind,
                    _label(item.citation, item.case_name),
                    item.status,
                    "yes" if item.landmark else "",
                ]
                for item in report.not_loaded
            ],
        )
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def save(report: EvalReport, out_dir: Path, info: RunInfo | None = None) -> Path:
    """Write `results.json` and `summary.md` to `out_dir/<UTC yyyymmdd-HHMMSS>/` and return
    that folder. A second run in the same second gets a `-2`, `-3`... suffix."""
    started = info.started_at if info else datetime.now(UTC)
    stamp = started.astimezone(UTC).strftime(RUN_DIR_FORMAT)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / stamp
    suffix = 1
    while True:
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            suffix += 1
            run_dir = out_dir / f"{stamp}-{suffix}"
    (run_dir / RESULTS_NAME).write_text(
        json.dumps(to_json(report, info), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / SUMMARY_NAME).write_text(to_markdown(report, info), encoding="utf-8", newline="\n")
    return run_dir
