# Lawyer Bot

A local RAG chatbot that explains everyday U.S. law (personal injury, landlord and tenant, debt collection, employment) as **legal information, never legal advice**. Every legal point cites an Authority from the Corpus, with a source link and an As-of Date. When nothing in the Corpus supports an answer, the bot declines and gives a Referral. It is a portfolio project that runs at near $0 on a local machine; a hosted showcase may come later.

The requirements (R1–R27) are in `docs/BRIEF.md`, the terms are in `GLOSSARY.md`, and the decisions are in `docs/adr/`. Milestones 1–12 are merged. The Corpus holds only 485 Georgia statutes; California, Texas, federal law and court opinions are not loaded.

**Current goal: Milestone 13, the Milestone 12 follow-ups.** Smaller fixes to the state prompts (web chat hints that name `/state`, a bare `/state` with a state set, near-miss hints for ordinary words, "yes" with an Intake pending) and a doc line. Other queued work is listed in `.factory/AWAY-LOG.md` under "Factory runs ready to start later".

## Stack
- Python 3.12 with uv and hatchling. There is no ORM and no LLM SDK: both LLM providers are called with httpx.
- Postgres 17 with pgvector, in Docker. The schema is `src/lawyer_bot/schema.sql`; there is no migration tool.
- Embeddings are `BAAI/bge-m3` (1024 dimensions), run locally from the `embed` extra (CUDA torch).
- The default LLM is Ollama `qwen2:7b`. Claude Haiku (`claude-haiku-5-5`) is an optional, paid model for demos only (R6).
- FastAPI serves the web chat from static files in `web/static/`.

## Layout
- `src/lawyer_bot/ingest/`: Georgia statute and CourtListener opinion pipelines.
- `src/lawyer_bot/retrieval/`: hybrid search (typed citation, full-text and vector search, fused with RRF).
- `src/lawyer_bot/answering/`: routing, Intake, LLM calls, grounding (`grounding.py`, `validate.py`) and rendering (`render.py`).
- `src/lawyer_bot/evaluation/`: the eval test set (`test_set.toml`) and runner.
- `data/`: downloaded and processed legal data. It is git-ignored and rebuilt by the scripts (R7).
- `.factory/`: Code Factory run records. It is git-ignored and is not app code.

## Commands
Setup:
- `uv sync --extra embed`, then `docker compose up -d db` and `uv run python -m lawyer_bot.db init`.

Data:
- Ingest Georgia statutes: `uv run python -m lawyer_bot.ingest georgia all`.

Run:
- Web chat (http://127.0.0.1:8000): `uv run --extra embed python -m lawyer_bot.web`
- Terminal chat: `uv run --extra embed python -m lawyer_bot.chat`

Checks:
- Tests: `uv run pytest` (offline, with fakes), then `uv run pytest -m db` (needs the Docker database).
- Opt-in test markers: `network`, `embed_model`, `llm`.
- Lint and format: `uv run ruff check . && uv run ruff format --check .`

Eval:
- `uv run --extra embed python -m lawyer_bot.evaluation run --state GA [--answers] [--publish docs/eval-results.md]`

More detail is in `docs/setup.md`, `docs/development.md` and `docs/evaluation.md`.

## Conventions
- Build features with `/code-factory:build "..." --brief docs/BRIEF.md`: one PR per milestone, on a `factory/milestone-N-*` branch, started from a clean main. Small fixes can be made directly.
- A change is done only when `uv run pytest`, `uv run pytest -m db` and both ruff checks pass.
- Hard rules (BRIEF R1–R7). Never trade these for better eval numbers:
  - Give legal information only. No verdicts such as "you should sue"; "should I sue?" gets an Issue Assessment and a Referral.
  - Cite or decline. Never answer law from the model's general knowledge. Do not loosen the checks in `grounding.py` or `validate.py`.
  - Citations, links, As-of Dates, disclaimers and Referrals are built by code in `render.py` from retrieved data, never from model text.
  - Never store or log chat content (R5).
  - Stay at $0 by default: use Ollama, and call Anthropic only when asked.
- Use the GLOSSARY terms (Authority, Corpus, As-of Date, Intake, Referral) in code and docs.
- Ruff settings: line length 100; rule sets E, F, I, B, UP.

## Gotchas
- Some tests check the docs: `tests/test_readme.py` checks README sections, links, commands and eval numbers. Editing the README or docs can fail tests.
- The block between the `BEGIN GENERATED` and `END GENERATED` markers in `docs/eval-results.md` is written by `evaluation run --publish`. Don't edit it by hand.
- Retrieval must read through the `retrievable_piece` view, which hides overruled opinions.
- `db init` re-applies `schema.sql`. Changing the embedding dimension needs a manual migration.
- Use `127.0.0.1`, not `localhost`: on Windows, `localhost` adds an IPv6 delay.
- The opinion ingest (`ingest opinions all`) downloads about 63 GB and takes hours. Run it only when asked.
- The Georgia statute release is from 2022-11, so later amendments are missing.
