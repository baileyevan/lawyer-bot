"""Search the Corpus by hand and print ranked pieces.

    python -m lawyer_bot.search "QUERY" --state {GA,CA,TX} [--k N]

Results are federal Authorities plus those of the chosen Covered State (brief R15).
Needs the embedding model: uv sync --extra embed

Exit codes: 0 ok (also when nothing is found); 1 database unreachable or a query failure;
2 bad arguments or settings, missing `embed` extra, or an embedding model whose dimension
does not fit the database.
"""

import argparse
import re
import sys
from collections.abc import Callable

import psycopg
from pydantic import ValidationError

from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _safe_reason, _settings_error, connect, describe_target
from lawyer_bot.embedding import Embedder, EmbeddingSetupError, get_embedder, require_extra
from lawyer_bot.retrieval import COVERED_STATES, DEFAULT_K, QueryError, Retriever, SearchResult
from lawyer_bot.retrieval.query import MAX_K, MIN_K, validate

SNIPPET_CHARS = 200
INIT_HINT = "run: uv run python -m lawyer_bot.db init"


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
        prog="python -m lawyer_bot.search",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", help='question or citation, e.g. "O.C.G.A. § 44-7-34"')
    parser.add_argument(
        "--state",
        required=True,
        type=str.upper,
        choices=COVERED_STATES,
        help="Covered State whose Authorities are searched with the federal ones",
    )
    parser.add_argument(
        "--k",
        type=_k_arg,
        default=DEFAULT_K,
        help=f"number of results, {MIN_K}-{MAX_K} (default {DEFAULT_K})",
    )
    return parser


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The text on one line, cut to `limit` characters with `…` when longer."""
    line = _one_line(text)
    if len(line) <= limit:
        return line
    return line[:limit].rstrip() + "…"


def _where(result: SearchResult) -> str:
    if result.kind == "opinion":
        parts = [part for part in (result.court, result.year) if part is not None]
        if parts:
            return ", ".join(str(part) for part in parts)
    return result.jurisdiction


def format_results(results: list[SearchResult], query: str, state: str) -> str:
    """The text the CLI prints for a search."""
    if not results:
        return "No results."
    lines = [f'{len(results)} results for "{_one_line(query)}" in {state} (federal + {state})']
    for number, result in enumerate(results, start=1):
        line = f"{number}. {result.score:.4f}  {result.kind}  {result.citation}  {_where(result)}"
        if result.citation_match:
            line += "  [citation match]"
        lines.append(line)
        lines.append(f"    {snippet(result.text)}  {result.source_url}")
    return "\n".join(lines)


def _run(
    args: argparse.Namespace,
    settings: Settings,
    embedder_factory: Callable[[Settings], Embedder] | None,
) -> list[SearchResult]:
    if embedder_factory is None:
        require_extra()  # before connecting, so a missing extra fails fast
        embedder_factory = get_embedder
    target = describe_target(settings.database_url)
    retriever = Retriever(settings, embedder_factory=embedder_factory)
    with connect(settings) as conn:
        conn.read_only = True
        try:
            return retriever.search(conn, args.query, state=args.state, k=args.k)
        except psycopg.errors.UndefinedTable as exc:
            raise DatabaseError(
                f"the database at {target} has no retrieval tables or view; {INIT_HINT}"
            ) from exc
        except psycopg.Error as exc:
            reason = _safe_reason(exc, settings.database_url)
            raise DatabaseError(f"search failed at {target}: {reason}") from exc


def _use_replacement_on_unencodable_output() -> None:
    # Piece text can hold characters the console encoding lacks; print "?" rather than fail.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def main(
    argv: list[str] | None = None,
    *,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
) -> int:
    """Run the CLI. `embedder_factory` lets tests replace the model."""
    args = _parser().parse_args(argv)
    try:
        validate(args.query, args.state, args.k)
        settings = Settings()
        results = _run(args, settings, embedder_factory)
    except QueryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: {_settings_error(exc)}", file=sys.stderr)
        return 2
    except EmbeddingSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DatabaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _use_replacement_on_unencodable_output()
    print(format_results(results, args.query, args.state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
