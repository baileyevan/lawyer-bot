# Getting started

Part of the [Lawyer Bot](../README.md) documentation.

You need [uv](https://docs.astral.sh/uv/) and Docker Desktop. uv installs Python 3.12 for the
project, so you do not need it installed yourself.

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

## Answering model

The model that writes answers is a setting (brief R6). In `.env`:

- `LLM_PROVIDER=ollama` (default): a local Ollama model, set by `OLLAMA_MODEL` (default
  `qwen2:7b`). For steadier JSON output, the optional upgrade `qwen2.5:7b` also fits a 12 GB GPU:
  run `ollama pull qwen2.5:7b` and set `OLLAMA_MODEL=qwen2.5:7b`. `OLLAMA_NUM_CTX` (default 8192)
  is the context window; Ollama's smaller default would silently cut the retrieved sources.
- `LLM_PROVIDER=anthropic`: Claude Haiku (`ANTHROPIC_MODEL`). This needs an `ANTHROPIC_API_KEY`
  that you create yourself in the Anthropic console and put only in `.env`. With this provider,
  your messages are sent to Anthropic's API to be answered.
- `LLM_TIMEOUT_SECONDS` (default 120) is how long one answer may take.
