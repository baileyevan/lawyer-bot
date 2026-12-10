# Lawyer Bot

A RAG chatbot that explains everyday U.S. law as **Legal Information** (never Legal Advice), with a cited Authority behind every legal point, tailored to the user's Jurisdiction. It is a portfolio project that runs locally first.

- What we are building and why: [`docs/BRIEF.md`](docs/BRIEF.md)
- Terms used in the code and docs: [`GLOSSARY.md`](GLOSSARY.md)
- Architecture decisions: [`docs/adr/`](docs/adr/)

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Docker Desktop. uv installs Python 3.12 for the project, so you do not need it installed yourself.

```bash
# 1. Install uv (Windows), then open a new terminal so it is on PATH
winget install --id=astral-sh.uv -e

# 2. Install Python 3.12 and the project's dependencies into .venv
uv sync

# 3. Create your local settings (never commit .env)
cp .env.example .env

# 4. Start Postgres with pgvector (a fresh volume gets the schema automatically)
docker compose up -d db

# 5. Apply the schema to an existing database (safe to run again)
uv run python -m lawyer_bot.db init
```

### Answering model

The model that writes answers is a setting (brief R6). In `.env`:

- `LLM_PROVIDER=ollama` (default): a local Ollama model, set by `OLLAMA_MODEL`.
- `LLM_PROVIDER=anthropic`: Claude Haiku (`ANTHROPIC_MODEL`). This needs `ANTHROPIC_API_KEY`.

## Checks

```bash
uv run pytest                                    # database tests skip if the db is not running
uv run pytest -m db                              # database tests only (needs docker compose up -d db)
uv run ruff check . && uv run ruff format --check .
```

Legal data downloaded or built by the scripts goes in `data/`, which git ignores (brief R7).
