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

## Ingesting Georgia Statutes

The Corpus gets Georgia Statutes (O.C.G.A.) for the four Practice Areas from the
[Public.Resource.Org bulk release on the Internet Archive](https://archive.org/details/gov.ga.ocga.2018)
(item `gov.ga.ocga.2018`). The O.C.G.A. is public domain after *Georgia v. Public.Resource.Org*
(2020), and the item is marked CC public domain. Each release folder (for example
`release86.2022.11`) holds one `.odt` file per title.

### 1. Install the embedding model (once)

Embeddings are computed locally on the GPU with [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3)
(1024 dimensions, MIT licence), at no API cost (brief R17). Its dependencies (CUDA 12.6 `torch`
and `sentence-transformers`, several GB) are in an optional extra, so the default install stays light:

```bash
uv sync --extra embed
```

The model itself (about 2 GB) is downloaded from the Hugging Face Hub on first use and kept in the
Hugging Face cache, outside the repo. Without a CUDA GPU it runs on the CPU, slowly, with a
warning. The model, device and batch size are set by `EMBEDDING_MODEL`, `EMBEDDING_DEVICE`
(`auto`, `cuda` or `cpu`) and `EMBEDDING_BATCH_SIZE` in `.env`. A model with a dimension other
than 1024 needs a schema migration first; `load` refuses to run with one.

### 2. Run the ingestion

```bash
docker compose up -d db
uv run python -m lawyer_bot.db init                       # applies schema changes to an existing volume
uv run python -m lawyer_bot.ingest georgia all            # download, build and load the newest release
```

Or one step at a time (each takes `--release NAME`, default the newest, and `--as-of YYYY-MM-DD`):

```bash
uv run python -m lawyer_bot.ingest georgia download   # title files the scope needs -> data/raw/ga/<release>/
uv run python -m lawyer_bot.ingest georgia build      # in-scope sections -> data/processed/ga/<release>/sections.jsonl
uv run python -m lawyer_bot.ingest georgia load       # embed and refresh the GA Statutes in the database
```

- **Where data goes:** everything is under `DATA_DIR` (default `data/`), which git ignores (brief R7).
  Downloads are polite: one request per second at most, retries with backoff, and an md5 check of
  every file. A file already downloaded is not fetched again.
- **As-of Date:** taken from the release name (`release86.2022.11` gives 2022-11-01) unless
  `--as-of` is given. The newest bulk release is from November 2022, so the Corpus may miss later
  amendments; a newer release is picked up automatically when one appears.
- **Scope:** only sections listed in
  [`src/lawyer_bot/ingest/georgia_scope.toml`](src/lawyer_bot/ingest/georgia_scope.toml) are kept,
  each tagged with its Practice Areas. Edit that file to widen or narrow the Corpus.
- **One piece per section:** each section becomes one Authority with its citation
  (`O.C.G.A. § 44-7-34`), hierarchy and history, and one piece holding the statutory text only
  (annotations are left out). A refresh replaces the GA Statutes as one snapshot: sections missing
  from the new release are removed, and unchanged sections reuse their stored embeddings.

## Checks

```bash
uv run pytest                                    # database tests skip if the db is not running
uv run pytest -m db                              # database tests only (needs docker compose up -d db)
uv run ruff check . && uv run ruff format --check .
```

Two opt-in test groups are deselected by default:

```bash
uv run pytest -m network                         # reads the real archive.org metadata
uv run --extra embed pytest -m embed_model       # loads the real embedding model (needs the embed extra)
```

Legal data downloaded or built by the scripts goes in `data/`, which git ignores (brief R7).
