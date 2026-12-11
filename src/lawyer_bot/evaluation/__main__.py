"""Evaluate retrieval over the question set (brief R25, R26).

    python -m lawyer_bot.evaluation validate [--file PATH]
    python -m lawyer_bot.evaluation run [--k 10] [--state GA|CA|TX] [--file PATH]
                                        [--out DIR] [--no-save] [--answers]
                                        [--publish PATH]

`validate` checks the question set and prints its counts and every `needs_review` item.
It runs offline: no database, no model.

`run` searches once per in-scope question whose expected Authorities are in the Corpus and
reports hit@1, hit@5, hit@k, recall@k and MRR. Expected Authorities not in the Corpus yet
are listed as "not loaded" and are not counted as misses. Results are saved to
DATA_DIR/eval/<UTC yyyymmdd-HHMMSS>/ (git-ignored) unless --no-save is given.
`run` needs the database and the embedding model: uv sync --extra embed

With --answers, `run` also answers every question with the answering model from the
settings (LLM_PROVIDER) and reports the answer metrics; without it they are "not
available". A question whose answer fails is counted under "answer errors" and the run
goes on.

With --publish PATH, `run` also writes the aggregates, the Corpus scope (Authority counts
by Jurisdiction and kind) and the model names into PATH, between the lines
<!-- BEGIN GENERATED: lawyer_bot.evaluation run --publish --> and <!-- END GENERATED -->.
Text outside them is kept as it is. A missing PATH is created; a PATH without exactly one
pair of markers is refused before the run starts, and nothing is written. No question,
piece or answer text, no folder path and no setting other than the model names is written.

Exit codes: 0 ok (whatever the scores); 1 database unreachable or a query failure;
2 bad arguments, question set or settings, missing `embed` extra, an embedding model whose
dimension does not fit the database, or results that cannot be written or published.
"""

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from pydantic import ValidationError

from lawyer_bot.answering import Answerer, ChatProvider, LlmError, get_provider, make_answer_fn
from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _safe_reason, _settings_error, connect, describe_target
from lawyer_bot.embedding import Embedder, EmbeddingSetupError, get_embedder, require_extra
from lawyer_bot.evaluation.corpus import ScopeRow, load_corpus_index, load_corpus_scope
from lawyer_bot.evaluation.questions import (
    IN_SCOPE_TYPES,
    QUESTION_SET_NAME,
    EvalQuestion,
    QuestionSetError,
    load_question_set,
)
from lawyer_bot.evaluation.report import (
    PublishError,
    RunInfo,
    check_publish_target,
    format_report,
    publish,
    save,
    to_published_markdown,
)
from lawyer_bot.evaluation.runner import DEFAULT_EVAL_K, EvalReport, evaluate
from lawyer_bot.ingest.scope import PRACTICE_AREAS
from lawyer_bot.retrieval import COVERED_STATES, QueryError, Retriever
from lawyer_bot.retrieval.query import MAX_K, MIN_K

INIT_HINT = "run: uv run python -m lawyer_bot.db init"
EVAL_DIR_NAME = "eval"
GIT_TIMEOUT_SECONDS = 5


def _k_arg(value: str) -> int:
    try:
        k = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid count {value!r}: expected a number") from exc
    if not MIN_K <= k <= MAX_K:
        raise argparse.ArgumentTypeError(f"--k must be from {MIN_K} to {MAX_K}")
    return k


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lawyer_bot.evaluation",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    file_help = f"question set TOML (default: the packaged {QUESTION_SET_NAME})"

    check = commands.add_parser("validate", help="check the question set and print its counts")
    check.add_argument("--file", type=Path, help=file_help)

    run = commands.add_parser("run", help="evaluate retrieval (needs the database and model)")
    run.add_argument(
        "--k",
        type=_k_arg,
        default=DEFAULT_EVAL_K,
        help=f"results per question, {MIN_K}-{MAX_K} (default {DEFAULT_EVAL_K})",
    )
    run.add_argument(
        "--state",
        type=str.upper,
        choices=COVERED_STATES,
        help="only this Covered State's questions",
    )
    run.add_argument("--file", type=Path, help=file_help)
    run.add_argument("--out", type=Path, help="folder for saved results (default: DATA_DIR/eval)")
    run.add_argument("--no-save", action="store_true", help="print the report only")
    run.add_argument(
        "--answers",
        action="store_true",
        help="also answer every question with the answering model and report answer metrics",
    )
    run.add_argument(
        "--publish",
        type=Path,
        metavar="PATH",
        help="also write the results between the generated-results markers in PATH",
    )
    return parser


# --- validate ---


def format_validation(questions: list[EvalQuestion], source: str) -> str:
    """Counts by state, Practice Area and question type, and every needs_review item."""
    in_scope = [q for q in questions if q.in_scope]
    out_of_scope = [q for q in questions if not q.in_scope]
    landmark = [q for q in questions if q.landmark]
    lines = [
        f"Question set: {source}",
        f"{len(questions)} questions: {len(in_scope)} in scope, "
        f"{len(out_of_scope)} out of scope, {len(landmark)} landmark",
        "",
    ]
    counts = Counter((q.state, q.practice_area, q.question_type) for q in in_scope)
    headers = ["state", "practice_area", *IN_SCOPE_TYPES, "total"]
    rows = []
    for state in COVERED_STATES:
        for area in PRACTICE_AREAS:
            cells = [counts[(state, area, kind)] for kind in IN_SCOPE_TYPES]
            rows.append([state, area, *(str(c) for c in cells), str(sum(cells))])
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    for row in [headers, *rows]:
        left = [row[0].ljust(widths[0]), row[1].ljust(widths[1])]
        right = [cell.rjust(width) for cell, width in zip(row[2:], widths[2:], strict=True)]
        lines.append("  ".join(left + right))

    by_state = Counter(q.state for q in out_of_scope)
    per_state = ", ".join(f"{state} {by_state[state]}" for state in COVERED_STATES)
    lines += ["", f"out of scope: {len(out_of_scope)} ({per_state})"]
    lines.append(f"landmark: {len(landmark)} ({', '.join(q.id for q in landmark) or 'none'})")

    review = [(q, item) for q in questions for item in q.expected if item.needs_review]
    lines += ["", f"needs_review: {len(review)}"]
    for question, item in review:
        name = f" ({item.case_name})" if item.case_name else ""
        lines.append(f"  {question.id}  {item.citation}{name}  {item.why}")
    return "\n".join(lines)


def _validate(args: argparse.Namespace) -> str:
    questions = load_question_set(args.file)
    source = str(args.file) if args.file is not None else QUESTION_SET_NAME
    return format_validation(questions, source)


# --- run ---


def _git_commit() -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    try:
        done = subprocess.run(
            [git, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = done.stdout.strip()
    return commit if done.returncode == 0 and commit else None


def _evaluate(
    args: argparse.Namespace,
    settings: Settings,
    questions: list[EvalQuestion],
    embedder_factory: Callable[[Settings], Embedder] | None,
    provider: ChatProvider | None = None,
) -> tuple[EvalReport, tuple[ScopeRow, ...]]:
    """The report, and the Corpus scope when publishing (both on one read-only
    connection)."""
    if embedder_factory is None:
        require_extra()  # before connecting, so a missing extra fails fast
        embedder_factory = get_embedder
    target = describe_target(settings.database_url)
    with connect(settings) as conn:
        conn.read_only = True
        retriever = Retriever(settings, embedder_factory=embedder_factory)

        def search_fn(query, state, k):
            return retriever.search(conn, query, state=state, k=k)

        answer_fn = None
        if provider is not None:
            answer_fn = make_answer_fn(Answerer(search_fn, provider))
        try:
            corpus = load_corpus_index(conn)
            scope = load_corpus_scope(conn) if args.publish is not None else ()
            report = evaluate(questions, search_fn, corpus, k=args.k, answer_fn=answer_fn)
            return report, scope
        except psycopg.errors.UndefinedTable as exc:
            raise DatabaseError(
                f"the database at {target} has no Corpus tables or retrieval view; {INIT_HINT}"
            ) from exc
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"evaluation failed at {target}: {reason}") from exc


def _warn(message: str) -> None:
    print(message, file=sys.stderr)


def _use_replacement_on_unencodable_output() -> None:
    # Citations can hold characters (§) the console encoding lacks; print "?" rather than fail.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def _run(
    args: argparse.Namespace,
    embedder_factory: Callable[[Settings], Embedder] | None,
    provider: ChatProvider | None,
) -> int:
    started = datetime.now(UTC)
    questions = load_question_set(args.file)
    if args.state:
        questions = [q for q in questions if q.state == args.state]
    settings = Settings()  # a missing ANTHROPIC_API_KEY fails here, before connecting
    if args.publish is not None:
        try:
            check_publish_target(args.publish)  # refuse a file without markers before the run
        except OSError as exc:
            reason = exc.strerror or exc
            print(f"error: cannot publish to {args.publish}: {reason}", file=sys.stderr)
            return 2
    owned = None
    if args.answers and provider is None:
        provider = owned = get_provider(settings, warn=_warn)
    try:
        report, scope = _evaluate(
            args, settings, questions, embedder_factory, provider if args.answers else None
        )
    finally:
        if owned is not None:
            owned.close()
    info = RunInfo(
        started_at=started,
        question_file=args.file.name if args.file is not None else QUESTION_SET_NAME,
        state_filter=args.state,
        git_commit=_git_commit(),
        embedding_model=settings.embedding_model,
        answering_model=":".join(settings.answering_model) if args.answers else None,
    )
    _use_replacement_on_unencodable_output()
    print(format_report(report, info))
    if not args.no_save:
        out_dir = args.out if args.out is not None else settings.data_dir / EVAL_DIR_NAME
        try:
            run_dir = save(report, out_dir, info)
        except OSError as exc:
            reason = exc.strerror or exc
            print(f"error: cannot write results to {out_dir}: {reason}", file=sys.stderr)
            return 2
        print(f"\nResults saved to {run_dir}")
    if args.publish is not None:
        try:
            publish(args.publish, to_published_markdown(report, info, scope))
        except OSError as exc:
            reason = exc.strerror or exc
            print(f"error: cannot publish to {args.publish}: {reason}", file=sys.stderr)
            return 2
        print(f"\nResults published to {args.publish}")
    return 0


def main(
    argv: list[str] | None = None,
    *,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
    provider: ChatProvider | None = None,
) -> int:
    """Run the CLI. `embedder_factory` and `provider` let tests replace the embedding
    model and the answering model."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            text = _validate(args)
            _use_replacement_on_unencodable_output()
            print(text)
            return 0
        return _run(args, embedder_factory, provider)
    except QuestionSetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: {_settings_error(exc)}", file=sys.stderr)
        return 2
    except (EmbeddingSetupError, LlmError, PublishError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (QueryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DatabaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
