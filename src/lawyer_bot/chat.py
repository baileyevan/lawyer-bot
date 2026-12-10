"""Try the bot in a terminal: a developer harness, not the user-facing interface.

    python -m lawyer_bot.chat

It asks for your state, then answers questions with Legal Information from the Corpus,
cited, dated and with a Referral. Nothing is saved: the conversation exists only while the
program runs. Commands: /state <name or code>, /skip, /new, /help, /quit.

Needs the database, the embedding model (uv sync --extra embed) and the answering model
from the settings (Ollama by default). An unreachable model is reported per message.

Exit codes: 0 ok; 1 database unreachable or without tables; 2 bad settings, missing
`embed` extra, missing ANTHROPIC_API_KEY, or an embedding model whose dimension does not
fit the database.
"""

import argparse
import sys
from collections.abc import Callable

import psycopg
from pydantic import ValidationError

from lawyer_bot.answering import Answerer, ChatProvider, Conversation, LlmError, get_provider
from lawyer_bot.answering.conversation import MAX_MESSAGE_CHARS, STATE_QUESTION
from lawyer_bot.config import Settings
from lawyer_bot.db import DatabaseError, _safe_reason, _settings_error, connect, describe_target
from lawyer_bot.embedding import Embedder, EmbeddingSetupError, get_embedder, require_extra
from lawyer_bot.retrieval import Retriever

INIT_HINT = "run: uv run python -m lawyer_bot.db init"
PROMPT = "> "
BANNER = (
    "Lawyer Bot: Legal Information, not Legal Advice.",
    "Opinions are not checked for later reversal.",
    "Don't type names, account numbers or other personal details; nothing is saved.",
    "Type /help for commands.",
)
HELP = (
    "/state <name or code>  change your state (e.g. /state GA)",
    "/skip                  skip the follow-up questions and get the Issue Assessment",
    "/new                   start a new conversation",
    "/quit                  end the chat (Ctrl+C or end of input also work)",
)
TOO_LONG = f"That message is longer than {MAX_MESSAGE_CHARS:,} characters; please shorten it."
CHECK_SQL = "SELECT 1 FROM retrievable_piece LIMIT 1"


def _parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="python -m lawyer_bot.chat",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def _use_replacement_on_unencodable_output() -> None:
    # Citations hold characters (§) the console encoding may lack; print "?" rather than fail.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def _check_tables(conn: psycopg.Connection, settings: Settings) -> None:
    target = describe_target(settings.database_url)
    try:
        with conn.transaction():
            conn.execute(CHECK_SQL)
    except psycopg.errors.UndefinedTable as exc:
        raise DatabaseError(
            f"the database at {target} has no Corpus tables or retrieval view; {INIT_HINT}"
        ) from exc
    except psycopg.Error as exc:
        reason = _safe_reason(exc, settings.database_url)
        raise DatabaseError(f"the database at {target} cannot be read: {reason}") from exc


def _loop(conversation: Conversation, input_fn: Callable[[str], str]) -> None:
    print(STATE_QUESTION)
    while True:
        try:
            line = input_fn(PROMPT)
        except (EOFError, KeyboardInterrupt):
            print()
            return
        text = line.strip()
        if text.lower() == "/quit":
            return
        if text.lower() == "/help":
            print("\n".join(HELP))
            continue
        if len(text) > MAX_MESSAGE_CHARS:
            print(TOO_LONG)
            continue
        if not text:
            continue
        print(conversation.send(text).text)
        print()


def _session(
    settings: Settings,
    embedder_factory: Callable[[Settings], Embedder] | None,
    provider: ChatProvider | None,
    input_fn: Callable[[str], str],
) -> None:
    if embedder_factory is None:
        require_extra()  # before connecting, so a missing extra fails fast
        embedder_factory = get_embedder
    owned = None
    if provider is None:
        provider = owned = get_provider(settings)
    try:
        with connect(settings) as conn:
            conn.read_only = True
            _check_tables(conn, settings)
            retriever = Retriever(settings, embedder_factory=embedder_factory)
            print("Loading the search model...", file=sys.stderr)
            retriever.embedder()  # a setup problem fails here, not on the first question

            def search_fn(query, state, k):
                return retriever.search(conn, query, state=state, k=k)

            _use_replacement_on_unencodable_output()
            print("\n".join(BANNER))
            _loop(Conversation(Answerer(search_fn, provider)), input_fn)
    finally:
        if owned is not None:
            owned.close()


def main(
    argv: list[str] | None = None,
    *,
    embedder_factory: Callable[[Settings], Embedder] | None = None,
    provider: ChatProvider | None = None,
    input_fn: Callable[[str], str] = input,
) -> int:
    """Run the chat. `embedder_factory`, `provider` and `input_fn` let tests drive a whole
    session offline."""
    _parser().parse_args(argv)
    try:
        settings = Settings()
        _session(settings, embedder_factory, provider, input_fn)
    except ValidationError as exc:
        print(f"error: {_settings_error(exc)}", file=sys.stderr)
        return 2
    except (EmbeddingSetupError, LlmError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DatabaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
