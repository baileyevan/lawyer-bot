"""Ingest Authorities into the Corpus.

    python -m lawyer_bot.ingest georgia download [--release NAME] [--as-of YYYY-MM-DD]
    python -m lawyer_bot.ingest georgia build    [--release NAME] [--as-of YYYY-MM-DD]
    python -m lawyer_bot.ingest georgia load     [--release NAME] [--as-of YYYY-MM-DD]
    python -m lawyer_bot.ingest georgia all      [--release NAME] [--as-of YYYY-MM-DD]

Exit codes: 0 ok; 1 runtime, network or database error; 2 bad input or settings, missing
`embed` extra, or an embedding model whose dimension does not fit the database.
"""

import argparse
import sys
from collections.abc import Callable
from datetime import date

import httpx
from pydantic import ValidationError

from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _settings_error
from lawyer_bot.embedding import Embedder, EmbeddingSetupError, get_embedder, require_extra
from lawyer_bot.ingest import georgia
from lawyer_bot.ingest.errors import IngestError
from lawyer_bot.ingest.georgia_source import RELEASE_RE, parse_as_of

STEPS = ("download", "build", "load", "all")


def _as_of_arg(value: str) -> date:
    try:
        return parse_as_of(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _release_arg(value: str) -> str:
    if not RELEASE_RE.match(value):
        raise argparse.ArgumentTypeError(
            f"invalid release {value!r}: expected a name such as release86.2022.11"
        )
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lawyer_bot.ingest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sources = parser.add_subparsers(dest="source", required=True)
    ga = sources.add_parser("georgia", help="Georgia Statutes (O.C.G.A.)")
    steps = ga.add_subparsers(dest="step", required=True)
    helps = {
        "download": "download the title files the scope needs from archive.org",
        "build": "parse the downloaded files into in-scope sections (sections.jsonl)",
        "load": "embed the sections and refresh the GA Statutes in the database",
        "all": "download, build and load",
    }
    for step in STEPS:
        sub = steps.add_parser(step, help=helps[step])
        sub.add_argument(
            "--release",
            type=_release_arg,
            help="release folder, e.g. release86.2022.11 (default: the newest)",
        )
        sub.add_argument(
            "--as-of",
            type=_as_of_arg,
            dest="as_of",
            metavar="YYYY-MM-DD",
            help="As-of Date of the snapshot (default: from the release name)",
        )
    return parser


def _print_summary(summary: georgia.Summary) -> None:
    for warning in summary.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    seen: set[tuple[str, str]] = set()
    for label, value in summary.lines:
        key = (label, str(value))
        if key in seen:
            continue
        seen.add(key)
        print(f"{label}: {value}")


def main(
    argv: list[str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Run the CLI. The keyword arguments let tests replace the network and the model."""
    args = _parser().parse_args(argv)
    summary = georgia.Summary()
    try:
        settings = Settings()
        release, as_of, step = args.release, args.as_of, args.step
        if step in ("download", "all"):
            release = georgia.download(
                settings, summary, release=release, as_of=as_of, transport=transport, sleep=sleep
            )
        if step in ("build", "all"):
            release = georgia.build(settings, summary, release=release, as_of=as_of)
        if step in ("load", "all"):
            if embedder_factory is None:
                require_extra()
                factory = get_embedder
            else:
                factory = embedder_factory
            georgia.load(
                settings,
                summary,
                release=release,
                as_of=as_of,
                embedder_factory=lambda: factory(settings),
            )
    except ValidationError as exc:
        _print_summary(summary)
        print(f"error: {_settings_error(exc)}", file=sys.stderr)
        return 2
    except EmbeddingSetupError as exc:
        _print_summary(summary)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except IngestError as exc:
        _print_summary(summary)
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except DatabaseError as exc:
        _print_summary(summary)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # disk full, permissions, unreadable DATA_DIR
        _print_summary(summary)
        print(f"error: {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "), file=sys.stderr)
        return 1
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
