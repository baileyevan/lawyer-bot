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

- `LLM_PROVIDER=ollama` (default): a local Ollama model, set by `OLLAMA_MODEL` (default
  `qwen2:7b`). For steadier JSON output, the optional upgrade `qwen2.5:7b` also fits a 12 GB GPU:
  run `ollama pull qwen2.5:7b` and set `OLLAMA_MODEL=qwen2.5:7b`. `OLLAMA_NUM_CTX` (default 8192)
  is the context window; Ollama's smaller default would silently cut the retrieved sources.
- `LLM_PROVIDER=anthropic`: Claude Haiku (`ANTHROPIC_MODEL`). This needs an `ANTHROPIC_API_KEY`
  that you create yourself in the Anthropic console and put only in `.env`. With this provider,
  your messages are sent to Anthropic's API to be answered.
- `LLM_TIMEOUT_SECONDS` (default 120) is how long one answer may take.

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

## Ingesting Opinions

Opinions come from the quarterly [CourtListener bulk data](https://www.courtlistener.com/help/api/bulk-data/)
of Free Law Project, on a public S3 bucket (`com-courtlistener-storage`, prefix `bulk-data/`).
No account or API token is needed. Court Opinions are public domain (government edicts), and Free
Law Project describes its bulk files as free of known copyright restrictions; you may want to
read [courtlistener.com/terms](https://www.courtlistener.com/terms/) once yourself.

```bash
docker compose up -d db
uv run python -m lawyer_bot.db init                 # adds the overruled columns and view
uv run python -m lawyer_bot.ingest georgia all      # load Statutes first: rule (a) reads them
uv run python -m lawyer_bot.ingest opinions all     # download, build and load the newest snapshot
```

Or one step at a time (each takes `--snapshot YYYY-MM-DD`, default the newest, and
`--as-of YYYY-MM-DD`, default the snapshot date):

```bash
uv run python -m lawyer_bot.ingest opinions download  # 5 bz2 CSVs -> data/raw/courtlistener/<date>/
uv run python -m lawyer_bot.ingest opinions build     # selection -> data/processed/courtlistener/<date>/opinions.jsonl
uv run python -m lawyer_bot.ingest opinions load      # embed and refresh the Opinions in the database
```

- **Disk, time and bandwidth:** the 2026-09-30 snapshot is about **63 GB** to download (opinions
  55.3 GB, dockets 5.1 GB, clusters 2.5 GB, citations 0.13 GB) and needs the same free disk under
  `DATA_DIR`; `download` checks this first and refuses if space is short. `build` streams the
  compressed files (nothing is unpacked to disk) and takes several hours single-threaded, with a
  progress line on stderr every 30 seconds. `load` embeds tens of thousands of pieces, which takes
  tens of minutes on a GPU. After `build`, `data/raw/courtlistener/` can be deleted.
- **Be kind to the source:** every download costs Free Law Project AWS egress fees. Download at
  most once a quarter. An interrupted download resumes where it stopped, and complete files are
  never fetched again. Sizes are checked against the bucket listing; bz2 checksums catch
  corruption during `build`.
- **Courts:** the state supreme and intermediate appellate courts of Georgia, California and Texas
  (civil only; the Texas Court of Criminal Appeals is left out), plus the 11th, 9th and 5th
  Circuits. Only Opinions marked Published are kept, and criminal ones are skipped by case name.
  Circuit Opinions get Jurisdiction `federal` and `metadata.covered_states` (for example `["GA"]`).
- **Selection (brief R10, [ADR 0002](docs/adr/0002-opinion-selection-by-citation.md)):** an Opinion
  enters if (a) it cites a Statute already in the Corpus (the 20 most-cited citing Opinions per
  Statute), or (b) it is among the 25 most-cited Opinions of a Covered State's courts that mention
  a Practice Area keyword at least twice. "Most-cited" is CourtListener's `citation_count`. Only
  Georgia Statute citations are recognised so far (`O.C.G.A. §`, `OCGA §`, `Ga. Code Ann. §`), so
  California and Texas Opinions enter by rule (b) until their Statutes are loaded. Each Opinion
  records the rule and rank that selected it in `metadata.selected_by`. Courts, caps and keywords
  are in [`src/lawyer_bot/ingest/opinion_selection.toml`](src/lawyer_bot/ingest/opinion_selection.toml);
  edit it and rerun `build` and `load`.
- **Pieces (R11):** only the controlling Opinion (combined, unanimous, lead or plurality) is kept;
  dissents, concurrences, headnotes, syllabi and summaries are left out. Its paragraphs are grouped
  into pieces of whole paragraphs up to about 3,000 characters, each starting with a line such as
  `Case Name, 13 Cal. 3d 804 (Cal. 1975)`. A refresh replaces all Opinions as one snapshot and
  reuses stored embeddings for unchanged text. Statutes are never touched.
- **Overruled marking (R12) and its limits:** CourtListener has no structured "overruled" data, so
  `build` reads each selected Opinion's linked citations and flags sentences such as "we overrule
  *X*" or "*X*, overruled by *Y*". At `load`, an Opinion is marked when a later Opinion in the
  Corpus says so (and, for "we overrule", its court can overrule the earlier court). Marked
  Opinions, including partial overrulings ("on other grounds", "in part"), are left out of the
  `retrievable_piece` view that retrieval searches; the evidence is kept in
  `authority.overruled_evidence`. This heuristic misses overrulings by Opinions outside the Corpus
  or newer than the snapshot, implicit overrulings, abrogation by statute, mentions without a
  citation link and unusual wording, and it can misfire on odd sentences. Only the nearest
  linked citation before a passive verb is marked, so in "*X* and *Y* are overruled" *X* is missed. It is not a citator, so
  the answer disclaimer (brief R4) remains the user's safeguard.

## Searching the Corpus

Retrieval (brief R14) finds pieces three ways: exact typed Georgia citations (`O.C.G.A. § 44-7-34`,
`OCGA § 44-7-34`, `Ga. Code Ann. § 44-7-34`, or just `44-7-34`), Postgres full-text search, and
vector search on the meaning of the query. Full-text and vector results are fused by rank
(reciprocal rank fusion), and pieces of a typed citation come first.

Run `db init` once to build the search indexes on the data you already loaded. It takes seconds
for the 485 Georgia Statutes and needs no re-ingest or re-embedding:

```bash
docker compose up -d db
uv run python -m lawyer_bot.db init
```

Then search by hand. The query is embedded with the local model, so the CLI needs the `embed`
extra (`uv sync --extra embed`); without it, it stops with a one-line hint. `--state` is required
(`GA`, `CA` or `TX`), and `--k` sets the number of results (1-50, default 10):

```bash
uv run --extra embed python -m lawyer_bot.search "can my landlord keep my security deposit" --state GA --k 5
uv run --extra embed python -m lawyer_bot.search "O.C.G.A. § 44-7-34" --state GA
```

Each result shows its rank, score, kind, citation and court and year (or Jurisdiction), then the
start of the piece text and its source URL. `[citation match]` marks pieces of a typed citation.

- **Jurisdiction filter (R15):** only the chosen Covered State's Authorities, federal Statutes and
  Regulations, and circuit Opinions whose `covered_states` lists that state (the 11th Circuit for
  GA) are searched. Overruled Opinions are never returned.
- **Ranking preference (R16):** among similarly relevant Opinions, newer ones and state supreme
  courts rank a little higher (at most a 10% score adjustment), so relevance always comes first.
- The Python API for later milestones is `lawyer_bot.retrieval.search` and `Retriever`. Query
  text is never logged or stored (R5).

## Asking questions

Try the bot in a terminal (needs the database, the `embed` extra and the answering model; with
Ollama, start it and pull the model first):

```bash
docker compose up -d db
ollama pull qwen2:7b
uv run --extra embed python -m lawyer_bot.chat
```

It asks which state you are in, then takes questions. Commands: `/state <name or code>` changes
the state, `/skip` skips the follow-up questions, `/new` starts over, `/help` lists the commands
and `/quit` (or Ctrl+C) ends the chat. Nothing is saved or logged (R5): the conversation exists
only while the program runs. Don't type names, account numbers or other personal details.

- **Direct answers (R21):** a question about what the law says ("What is Georgia's deadline to
  return a security deposit?") is answered straight away.
- **Intake (R20):** a message describing your own situation ("My landlord kept my deposit...")
  gets 2-4 follow-up questions first, then an **Issue Assessment**: elements of the likely claim,
  deadlines, factors that can make it stronger or weaker, and where to get help. It contains no
  verdict (ADR 0001). The follow-up questions are fixed per Practice Area, not written by the model.
- **Out of scope:** criminal law, traffic tickets, family law, niche areas (tax, patents,
  immigration...) and city or county ordinances get a plain decline with a Referral.
- **Uncovered states (R19):** for a state that is not a Covered State, only federal Authorities
  are searched and answers start with "General, may differ in your state:". No federal
  Authorities are loaded yet, so these questions decline for now.

How the answer is kept to Legal Information (R1-R3):

- The model sees only the retrieved pieces, numbered S1..Sn, and must return JSON whose every
  statement points at those ids. The answer text, citations and links are then written by code
  from the retrieved data, so every citation shown is a retrieved Authority and every link is its
  source. Each answer ends with "Law current as of <As-of Date>", a Referral and "This is Legal
  Information, not Legal Advice."
- **Cite or decline (R2):** a statement is dropped when it has no source id or an unknown one,
  when a citation or section number in its text is not its own source's (a section number may
  also appear in the source's text), or when it holds a link or HTML. It is also checked
  against the text of the sources it cites: every duration, dollar amount and percentage in it
  must appear there (number words, ordinals and "a year" count as numbers; "one month" never
  supports "30 days"; "N dollars" and "double"/"three times" are checked too), and
  it must share at least 2 content words and 30% of its content words with them. A deadline
  must state a duration its source gives. If nothing survives, or retrieval finds nothing that
  shares words with the question, or the model says the sources are insufficient, the bot says
  it doesn't have Authorities that answer this and gives a Referral.
- **Verdict check (R1):** statements with verdict phrases ("you should sue", "you'll probably
  win"...) are dropped, and the finished text is checked again.
- **Where this falls short:** before these grounding checks, the local model answered a
  slip-and-fall question with "the statute of limitations for personal injury claims in
  Georgia is generally 2 years", cited to O.C.G.A. § 10-1-393 (a deceptive-practices statute);
  that statement is now dropped. What is still not caught: a statement on the same topic as
  its source, sharing its words and numbers, that misstates what the source says (e.g. reversing
  who must do what), and a correct number credited to the right source but to the wrong
  event. Nor is an Authority that is stated accurately but does not apply to the question:
  a slip-and-fall can get the 30-day demand-letter rule of O.C.G.A. § 10-1-399 (a consumer
  protection rule), and "How long do I have to sue for a personal injury?" can get the
  8-year construction rule of O.C.G.A. § 9-3-51 instead of the 2-year rule of § 9-3-33,
  because the statement matches the text it cites. Retrieval quality decides this. The
  checks are lexical, not a reading of the law. A larger model (`qwen2.5:7b`,
  Claude Haiku) makes such errors less often. The verdict check is a phrase list, so a verdict
  worded another way can get through. Routing is keyword-based, so an unusual wording can take
  the wrong path; `/skip` and `/state` let you steer.

## Web chat

The same bot in a browser (brief R22-R24). It needs what the terminal chat needs: the database,
the `embed` extra and the answering model.

```bash
docker compose up -d db
uv run --extra embed python -m lawyer_bot.web          # then open http://127.0.0.1:8000
uv run --extra embed python -m lawyer_bot.web --port 8080
```

Startup checks the settings, the database and its Corpus tables, and loads the search model
once; any of those failing stops it with a one-line `error: ...` (exit code 1 for the database,
2 for the rest, as for the terminal chat). An unreachable answering model only prints a warning:
the page shows a banner and each answer gets a fixed error decline until the model is back.
`GET /api/health` reports `database`, `search_model` and `answering_model` as `ok` or a short
fixed reason (HTTP 503 when any is down).

The page always shows three notices above the conversation: this is Legal Information, not Legal
Advice; court Opinions are not checked for later reversal or overruling (R4); and don't type
names, account numbers or other personal details (R5). Answers are shown as plain text, with a
**Sources** list linking each cited Authority to its source and showing its As-of Date. Pick your
state from the list first (Covered States are at the top) and press **Use this state**; **Skip the
follow-up questions** and **New conversation** do what `/skip` and `/new` do in the terminal.

What is and isn't stored (R5):

- The server stores nothing: no database writes, no files, no cookies, no access log, and no
  request content in any log or error message (an unexpected error logs only its type).
  Responses are sent with `Cache-Control: no-store`.
- The browser keeps the conversation only in the open page's memory (no browser storage). The
  chosen state and a pending situation are sent back with each message; reloading the page or
  pressing **New conversation** forgets them.
- With `LLM_PROVIDER=anthropic`, each question and the retrieved sources are sent to Anthropic's
  API to be answered.

Settings (in `.env`; see `.env.example`):

- `WEB_RATE_LIMIT_PER_MINUTE` (default 10): API requests per minute per client address; more get
  HTTP 429 with `Retry-After`.
- `WEB_MAX_CONCURRENT_ANSWERS` (default 2): answers worked on at once; a request that cannot
  start within 1 second gets HTTP 503. The database pool holds this many connections plus one.
- `WEB_ALLOWED_HOSTS` (default `127.0.0.1,localhost`): the `Host` header values accepted, a guard
  against DNS rebinding. Add a name here only if you serve the page under it.
- `OLLAMA_ALLOW_REMOTE_HTTP` (default `false`): `OLLAMA_BASE_URL` must be `http`/`https`, and plain
  `http` to another machine is refused unless this is `true` (prompts would travel unencrypted).
  This applies to the terminal chat and the evaluation too.

Threat-model limits: there is **no authentication**. The server listens on `127.0.0.1` only, so
just this computer can use it. `--host 0.0.0.0` (or another address) prints a warning: anyone who
can reach that port could then use your answering model, and your Anthropic credit with it. It
serves plain HTTP with no TLS, and is not set up to run behind a reverse proxy (it ignores
`X-Forwarded-*` headers, so behind a proxy all users would share one rate-limit bucket). Other
protections: a strict Content-Security-Policy, no framing, JSON-only requests with a same-origin
check, 32 KiB request bodies and a 1 MiB cap on answering-model replies. The answering-model
clients ignore proxy and CA environment variables (`HTTPS_PROXY`, `SSL_CERT_FILE`...), so a
machine that reaches Anthropic only through a corporate proxy cannot use that provider.

## Evaluating retrieval

A reviewed question set (brief R25) lives in
[`src/lawyer_bot/evaluation/test_set.toml`](src/lawyer_bot/evaluation/test_set.toml): 60 in-scope
questions (5 for each Covered State and Practice Area, typed `direct`, `intake` or
`issue_assessment`) and out-of-scope questions the bot should decline with a Referral. Each
in-scope question lists its expected Authorities, including landmark Opinions such as
*Li v. Yellow Cab Co.*, so gaps in Opinion selection (R10) show up. Questions ask for Legal
Information; "should I sue?" questions expect an Issue Assessment with no verdict (ADR 0001).

Check the file offline (no database or model needed). It prints counts per state, Practice Area
and question type, and every expected Authority still marked `needs_review`:

```bash
uv run python -m lawyer_bot.evaluation validate
```

Then measure retrieval (needs the database and the `embed` extra). `--k` is 1-50 (default 10),
`--state` limits the run to one Covered State, `--file` uses another question set:

```bash
docker compose up -d db
uv run --extra embed python -m lawyer_bot.evaluation run --state GA
```

- **Metrics (R26):** hit@1, hit@5, hit@k, recall@k and MRR, overall and per state, Practice
  Area and question type, plus each miss with the top 3 citations retrieved.
- **Not loaded:** an expected Authority that is not in the Corpus yet (for now every California,
  Texas and federal Authority and every Opinion) is listed under "not loaded" and is not counted
  as a miss. A question with no expected Authority in the Corpus is "not evaluable" and is not
  searched; a group with nothing evaluated shows `n/a`. Overruled Opinions are listed the same way.
- **Answer metrics:** add `--answers` to also answer every question with the answering model
  and report citation grounding, citing an expected Authority, declining out-of-scope questions,
  Intake, and no verdicts (R1). Each question is asked in a fresh conversation; when the bot asks
  Intake, the run answers `/skip` and scores the Issue Assessment. A question whose answer fails
  (e.g. the model is unreachable) is listed under "answer errors" and left out of the metrics;
  the run goes on. Without `--answers` they show as "not available" and no model is needed.

  ```bash
  uv run --extra embed python -m lawyer_bot.evaluation run --state GA --answers
  ```
- **Saved results:** each run writes `results.json` (every question's statuses, ranks,
  retrieved and cited citations, no piece or answer text, and only the question file's name)
  and `summary.md` (the tables, for the README) to
  `DATA_DIR/eval/<UTC yyyymmdd-HHMMSS>/`, which git ignores. Use `--out DIR` to choose another
  folder or `--no-save` to only print.
- **Review step:** citations outside the planner's checked pool, and the least certain ones in it,
  carry `needs_review = true`. A person checks each against the source and clears the flag by
  editing the file. `validate` lists them.

## Checks

```bash
uv run pytest                                    # database tests skip if the db is not running
uv run pytest -m db                              # database tests only (needs docker compose up -d db)
uv run ruff check . && uv run ruff format --check .
```

Three opt-in test groups are deselected by default:

```bash
uv run pytest -m network                         # reads the real archive.org metadata and CourtListener bucket listing
uv run --extra embed pytest -m embed_model       # loads the real embedding model (needs the embed extra)
uv run pytest -m llm                             # one question through the real Ollama model (skips if Ollama is down)
```

Retrieval tests: `tests/test_retrieval_query.py`, `test_retrieval_fusion.py`,
`test_retrieval_search.py` and `test_search_cli.py` use fakes and run offline;
`test_retrieval_db.py` runs the SQL on a throwaway schema (`db`); `test_retrieval_real.py` runs a
real `bge-m3` query end to end (`embed_model`, and the db running).

Evaluation tests: `tests/test_eval_question_set.py`, `test_eval_citations.py`,
`test_eval_runner.py`, `test_eval_answers.py` and `test_eval_cli.py` use fakes and run offline;
`test_eval_corpus_db.py` reads the Corpus index SQL on a throwaway schema (`db`).

Answering tests: `tests/test_answering_llm.py` (providers over `httpx.MockTransport`),
`test_answering_route.py`, `test_answering_states.py`, `test_answering_answerer.py`,
`test_answering_render.py`, `test_answering_conversation.py` and `test_chat_cli.py` use a fake
provider and fake search and run offline; `test_answering_real.py` sends one question through the
real Ollama model (`llm`).

Web tests: `tests/test_web_api.py`, `test_web_security.py`, `test_web_page.py` and
`test_web_cli.py` drive the app with FastAPI's `TestClient`, a fake provider, fake search and a
fake embedder, and run offline; `test_web_pool_db.py` checks the connection pool on a throwaway
schema (`db`).

Legal data downloaded or built by the scripts goes in `data/`, which git ignores (brief R7).
