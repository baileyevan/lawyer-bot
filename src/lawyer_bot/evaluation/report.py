"""The evaluation report: printed text, `results.json` and `summary.md` (brief R26, R27).

Nothing here prints or saves piece text or answer text: only ids, citations, statuses,
ranks and metrics (brief R5, R7).
"""

import errno
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from lawyer_bot.evaluation.corpus import ScopeRow
from lawyer_bot.evaluation.runner import (
    ANSWER_METRICS,
    NOT_AVAILABLE,
    EvalReport,
    GroupMetrics,
    QuestionResult,
    Ratio,
)
from lawyer_bot.retrieval import COVERED_STATES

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
    embedding_model: str | None = None
    # "provider:model" when answers were scored (run --answers), otherwise None.
    answering_model: str | None = None

    @property
    def question_file_name(self) -> str:
        """The file name only, never the folders it is in."""
        return _file_name(self.question_file)


def _file_name(path: str) -> str:
    # Both separators, whatever the platform, so no folder name can slip through.
    return PurePath(path.replace("\\", "/")).name


def _model_label(name: str) -> str:
    """A model name as written to results and published files. A Hugging Face id
    ("BAAI/bge-m3") or "provider:model" is kept as is; a local folder path is cut to its
    last part, so no folder name is written."""
    text = name.strip()
    looks_like_path = (
        "\\" in text
        or text.startswith((".", "~", "/"))
        or PureWindowsPath(text).drive != ""
        or text.count("/") > 1
    )
    return _file_name(text) if looks_like_path else text


def _optional_label(name: str | None) -> str | None:
    return None if name is None else _model_label(name)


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
            "embedding_model": _optional_label(info.embedding_model if info else None),
            "answering_model": _optional_label(info.answering_model if info else None),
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
        if info.embedding_model:
            lines.append(f"- Embedding model: `{_model_label(info.embedding_model)}`")
        if info.answering_model:
            lines.append(f"- Answering model: `{_model_label(info.answering_model)}`")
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


# --- Published results (run --publish, brief R27) ---

BEGIN_MARKER = "<!-- BEGIN GENERATED: lawyer_bot.evaluation run --publish -->"
END_MARKER = "<!-- END GENERATED -->"
PUBLISHED_HEADING = "# Evaluation results"
NOT_RUN = "not run in this refresh"
PUBLISHED_CAVEAT = (
    "Small sample; only Authorities in the Corpus can be found; Authorities not loaded are "
    "not counted as misses."
)
# Every (Jurisdiction, kind) the brief plans to load, so the gaps can be named.
PLANNED_SCOPE: tuple[tuple[str, str], ...] = (
    *((state, kind) for state in COVERED_STATES for kind in ("statute", "opinion")),
    ("federal", "statute"),
    ("federal", "regulation"),
    ("federal", "opinion"),
)


class PublishError(Exception):
    """The file to publish into cannot take the generated block (no markers, not text)."""


def _short_commit(commit: str | None) -> str:
    return f"`{commit[:7]}`" if commit else "unknown"


def _scope_dates(row: ScopeRow) -> str:
    if row.min_as_of is None or row.max_as_of is None:
        return "none"
    if row.min_as_of == row.max_as_of:
        return row.min_as_of.isoformat()
    return f"{row.min_as_of.isoformat()} to {row.max_as_of.isoformat()}"


def _published_cells(label: str, group: GroupMetrics) -> list[str]:
    return [
        label,
        f"{group.evaluated} / {group.questions}",
        _number(group.hit_at_1),
        _number(group.hit_at_5),
        _number(group.hit_at_k),
        _number(group.recall_at_k),
        _number(group.mrr),
    ]


def to_published_markdown(report: EvalReport, info: RunInfo, scope: Sequence[ScopeRow]) -> str:
    """The block `run --publish` writes between the markers. Aggregates and counts only:
    no question, piece or answer text, no folder path, nothing from the settings except
    the model names."""
    k = report.k
    answering = f"`{_model_label(info.answering_model)}`" if info.answering_model else NOT_RUN
    embedding = f"`{_model_label(info.embedding_model)}`" if info.embedding_model else "unknown"
    lines = [
        "_Generated by `python -m lawyer_bot.evaluation run --publish`; edit outside the "
        "markers only._",
        "",
        f"- Run date: {info.started_at.astimezone(UTC).strftime('%Y-%m-%d')} (UTC)",
        f"- Commit: {_short_commit(info.git_commit)}",
        f"- Question file: {info.question_file_name}",
        f"- State filter: {info.state_filter or 'all'}",
        f"- k: {k}",
        f"- Embedding model: {embedding}",
        f"- Answering model: {answering}",
        "",
        "### Corpus scope",
        "",
    ]
    if scope:
        lines += _md_table(
            ["Jurisdiction", "kind", "Authorities", "As-of Date"],
            [[row.jurisdiction, row.kind, str(row.count), _scope_dates(row)] for row in scope],
        )
    else:
        lines.append("The Corpus is empty.")
    loaded = {(row.jurisdiction, row.kind) for row in scope if row.count > 0}
    missing = [f"{where} {kind}" for where, kind in PLANNED_SCOPE if (where, kind) not in loaded]
    lines += ["", f"Nothing loaded yet: {', '.join(missing) if missing else 'none'}."]

    lines += ["", "### Retrieval metrics", ""]
    lines += _md_table(
        ["group", "evaluated / questions", "hit@1", "hit@5", f"hit@{k}", f"recall@{k}", "MRR"],
        [_published_cells(label, group) for label, group in _groups(report)],
    )
    lines += [
        "",
        "Means over evaluated in-scope questions. A question is evaluated when at least one of "
        "its expected Authorities is in the Corpus; n/a means no question in the group was "
        "evaluated.",
        "",
        "### Answer metrics",
        "",
    ]
    if report.answer_metrics is None:
        lines.append(f"Answer metrics: {NOT_RUN}.")
    else:
        lines += _md_table(
            ["metric", "value (numerator/denominator)"],
            [[name, _ratio(report.answer_metrics[name])] for name in ANSWER_METRICS],
        )
        lines += ["", f"Answer errors: {report.answer_errors} (left out of every answer metric)."]
    lines += [
        "",
        f"Not loaded: {len(report.not_loaded)} expected Authorities the Corpus cannot return.",
        "",
        PUBLISHED_CAVEAT,
    ]
    return "\n".join(lines) + "\n"


def _replace_block(text: str, block: str, name: str) -> str:
    begin = text.find(BEGIN_MARKER)
    end = text.find(END_MARKER)
    if (
        text.count(BEGIN_MARKER) != 1
        or text.count(END_MARKER) != 1
        or end < begin + len(BEGIN_MARKER)
    ):
        raise PublishError(f"{name} has no generated-results markers")
    head = text[: begin + len(BEGIN_MARKER)]
    newline = "\r\n" if "\r\n" in text else "\n"
    body = block.replace("\n", newline)
    return f"{head}{newline}{newline}{body}{newline}{text[end:]}"


def _read_text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PublishError(f"{path.name} is not UTF-8 text") from exc


def check_publish_target(path: Path) -> None:
    """Raise now if `publish` would refuse `path` later, so a long run is not wasted: a
    `NotADirectoryError` naming the nearest existing ancestor of `path` when it is a file
    (`file.md/sub/out.md` -> "file.md is not a folder"), `FileNotFoundError` when its folder
    does not exist, `PublishError` for a file without markers or not UTF-8 text. A missing
    file in an existing folder is fine: it is created."""
    ancestor = next((p for p in path.parents if p.exists()), None)
    if ancestor is not None and not ancestor.is_dir():
        raise NotADirectoryError(errno.ENOTDIR, f"{ancestor} is not a folder", str(ancestor))
    if not path.parent.is_dir():
        raise FileNotFoundError(
            errno.ENOENT, f"folder {path.parent} does not exist", str(path.parent)
        )
    text = _read_text(path)
    if text is not None:
        _replace_block(text, "", path.name)


def publish(path: Path, block: str) -> None:
    """Put `block` between the markers in `path`, keeping every byte outside them. A missing
    file is created with a heading and the block. A file without exactly one well-ordered
    marker pair is left untouched and `PublishError` is raised. OSError passes through."""
    text = _read_text(path)
    if text is None:
        new = f"{PUBLISHED_HEADING}\n\n{BEGIN_MARKER}\n\n{block}\n{END_MARKER}\n"
    else:
        new = _replace_block(text, block, path.name)
    # Write a sibling temp file with an unpredictable name (created exclusively, in the same
    # folder so the swap stays atomic), close it, then swap it in: a failed write never
    # truncates PATH and no existing file is clobbered.
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as temp:
            temp.write(new.encode("utf-8"))
        # mkstemp creates the file 0600; a published doc should be readable like any other
        # (on Windows this only clears the read-only flag, which is not set).
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)
