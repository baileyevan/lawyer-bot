# Lawyer Bot

A retrieval-augmented chatbot that explains everyday U.S. law (personal injury, landlord and
tenant, debt collection, employment) as **Legal Information**, never Legal Advice. Every legal
point in an answer cites a specific Authority, with a link to its source and its As-of Date;
when no Authority in the Corpus supports an answer, the bot declines and gives a Referral. It
is a portfolio project that runs locally, at close to $0, on Postgres, pgvector and a local model.

**Status:** the Corpus holds 485 Georgia Statutes (O.C.G.A.), As-of Date 2022-11-01; California, Texas, federal law and Opinions are not loaded yet.

## Legal Information, not Legal Advice

The bot explains what the law says and how it generally applies: the rule, the deadline, the
elements a claim needs, with the Authority behind each point. It never tells you what to do
about your own situation: no "you should sue", no "you'd win", no "settle". Telling a person
what to do about their legal problem is Legal Advice, which only a lawyer may give.

So "Is this worth taking to court?" gets an **Issue Assessment** instead of a verdict: the
elements of the likely claim, the deadlines, the factors that can make it stronger or weaker,
and a **Referral** to legal aid, the state bar's lawyer referral service or a small claims
court. The reasoning is in [ADR 0001: the bot gives Legal Information, never Legal
Advice](docs/adr/0001-legal-information-not-advice.md).

## Demo

A recorded demo is a pending human task: see the recording recipe in [docs/demo.md](docs/demo.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/), Docker Desktop, and either
[Ollama](https://ollama.com/) or an Anthropic API key of your own. The local embedding model
needs about 2 GB of disk; a CUDA GPU is recommended (the CPU works, slowly).

```bash
uv sync --extra embed
cp .env.example .env
docker compose up -d db
uv run python -m lawyer_bot.db init
uv run python -m lawyer_bot.ingest georgia all
ollama pull qwen2:7b
uv run --extra embed python -m lawyer_bot.web
```

Then open <http://127.0.0.1:8000>. The `ingest georgia all` step downloads the Georgia
Statutes and embeds them locally; it can take several minutes (longer without a GPU), so it has
not hung.

Ollama is the free default answering model. The Anthropic path is optional and paid: set
`LLM_PROVIDER=anthropic` and your own `ANTHROPIC_API_KEY` in `.env` (never commit it), and
you can skip `ollama pull qwen2:7b`. Your questions are then sent to Anthropic's API.

Step by step, the answering-model settings and loading Opinions are in
[docs/setup.md](docs/setup.md) and [docs/ingestion.md](docs/ingestion.md).

## Architecture

```mermaid
flowchart LR
    subgraph sources["Sources"]
        ocga["archive.org O.C.G.A. (Georgia Statutes)"]
        courtlistener["CourtListener bulk data (Opinions)"]
    end
    ingest["ingest: download, build, embed with bge-m3"]
    corpus[("Corpus: Postgres + pgvector (Authorities, pieces, embeddings)")]
    retrieval["hybrid retrieval: citation match + full-text + vector, RRF, Jurisdiction filter"]
    subgraph answer["answering"]
        route["route / Intake"]
        llm["LLM (Ollama or Claude Haiku)"]
        checks["validation, grounding, verdict check"]
        render["render: citations, As-of Date, Referral"]
        route --> llm --> checks --> render
    end
    web["web chat (FastAPI)"]
    chat["terminal chat"]
    testset["test set (60 in-scope + 6 out-of-scope questions)"]
    evaluation["evaluation: retrieval and answer metrics"]

    ocga --> ingest
    courtlistener --> ingest
    ingest --> corpus
    corpus --> retrieval
    retrieval --> route
    render --> web
    render --> chat
    testset --> evaluation
    evaluation --> retrieval
    evaluation --> route
```

- **Ingest:** [`lawyer_bot.ingest`](src/lawyer_bot/ingest/) downloads the sources, builds one
  piece per Statute section (or paragraph groups per Opinion) and embeds them locally.
- **Corpus and retrieval:** [`lawyer_bot.retrieval`](src/lawyer_bot/retrieval/) searches the
  Postgres tables defined in [`schema.sql`](src/lawyer_bot/schema.sql).
- **Answering:** [`lawyer_bot.answering`](src/lawyer_bot/answering/) routes each message,
  calls the LLM, checks its statements and renders the answer.
- **Interfaces:** [`lawyer_bot.web`](src/lawyer_bot/web/) (FastAPI and the chat page) and
  [`lawyer_bot.chat`](src/lawyer_bot/chat.py) (terminal).
- **Evaluation:** [`lawyer_bot.evaluation`](src/lawyer_bot/evaluation/) scores retrieval and
  answers over the question set.

## How answers are grounded

Cite or decline ([brief R2](docs/BRIEF.md)): the model writes the substance, but code decides
what may be shown.

- The model sees only the numbered retrieved pieces (S1..Sn) and must return JSON in which
  every statement names the source id it comes from.
- The citations, the links, the As-of Date line, the Referral and the disclaimer are written
  by code from the retrieved data, never by the model.
- A statement is dropped when its source id is missing or unknown, or when a citation in it is
  not its own source's.
- It is dropped when a number or duration in it (days, dollars, percentages) does not appear in
  the text of its source.
- It is dropped when it shares too few words with its source, holds a link or HTML, or contains
  a verdict phrase ("you should sue", "you'll probably win").
- When nothing survives, or retrieval finds nothing relevant, the bot declines: it says it has
  no Authority that answers this and gives a Referral.

The full rules and the cases they still miss ("Where this falls short") are in
[docs/answering.md](docs/answering.md).

## Evaluation results

**Retrieval**, run on 2026-12-11 (UTC) with the embedding model `BAAI/bge-m3`, k = 10, over
all Covered States: 19 of 60 in-scope questions evaluated; only Georgia Statutes are loaded, so
the other questions have no expected Authority in the Corpus and are not counted.

| questions evaluated | hit@1 | hit@5 | hit@10 | recall@10 | MRR |
|---|---|---|---|---|---|
| 19 of 60 (Georgia only) | 0.421 | 0.632 | 0.684 | 0.596 | 0.526 |

**Answers**, recorded from the last real answer run and not rerun in this milestone:
Milestone 6, 2026-12-10, Ollama `qwen2:7b`, GA questions only.

| metric | value |
|---|---|
| expected_cited | 0.684 (13/19) |
| decline_accuracy | 1.000 (2/2) |
| false_decline_rate | 0.100 (2/20) |
| intake_accuracy | 1.000 (16/16) |
| no_verdict_rate | 1.000 (22/22) |

These numbers do not show legal accuracy: the sample is small, only Georgia Statutes are in
the Corpus, and the answer checks are lexical (word, number and phrase matching).

Full tables (by state, Practice Area and question type, and the Corpus scope):
[docs/eval-results.md](docs/eval-results.md). How to reproduce them:
[docs/evaluation.md](docs/evaluation.md).

## Limitations

- The Corpus holds Georgia Statutes only; California, Texas, federal law and Opinions are not
  loaded, so questions for other states and federal questions decline for now.
- The Statutes come from the 2022-11 bulk release, so later amendments may be missing.
- The grounding and verdict checks are lexical (word and number matching, phrase lists), not a
  legal reading: an accurate but inapplicable Authority can still be cited.
- Routing (direct answer, Intake or out of scope) is keyword-based.
- Overruling detection is a heuristic, not a citator, and the interface says so
  ([brief R4](docs/BRIEF.md)); the Opinion pipeline (ADR 0002) is built but no Opinions are
  loaded in the current Corpus.
- The eval set is small, some expected Authorities still carry `needs_review`, and the recorded
  answers come from a local 7B model.
- The web server has no authentication and is for local use only. With `LLM_PROVIDER=anthropic`,
  questions are sent to Anthropic's API.
- Some requirements in the [Brief](docs/BRIEF.md) are only partly delivered: R8-R12 (loading
  and dating the sources and Opinions; only Georgia Statutes are loaded), R19 (federal
  Authorities for uncovered states; none are loaded yet) and R27 (the demo GIF; the
  recording is pending).
- This is not a substitute for a lawyer.

## Documentation

- [Brief](docs/BRIEF.md): what is being built and why. The R-numbers in this README (R2,
  R8-R12 and so on) are the requirement IDs R1-R27 in the Brief.
- [Glossary](GLOSSARY.md): the terms used in the code and docs.
- Architecture decisions:
  - [ADR 0001: the bot gives Legal Information, never Legal Advice](docs/adr/0001-legal-information-not-advice.md)
  - [ADR 0002: Opinions enter the Corpus by citation, not by topic](docs/adr/0002-opinion-selection-by-citation.md)
- Guides:
  - [Setup](docs/setup.md): install, settings and the answering model.
  - [Ingestion](docs/ingestion.md): loading Georgia Statutes and Opinions.
  - [Retrieval](docs/retrieval.md): searching the Corpus.
  - [Answering](docs/answering.md): the terminal chat, Intake and the grounding rules.
  - [Web chat](docs/web.md): the browser interface, its storage rules and threat-model limits.
  - [Evaluation](docs/evaluation.md): the question set, metrics and publishing results.
  - [Evaluation results](docs/eval-results.md): the latest published numbers.
  - [Demo recipe](docs/demo.md): how to record the demo GIF.
  - [Development](docs/development.md): tests and checks.

## License

A licence has not been chosen yet. Until a `LICENSE` file is added, the code is all rights
reserved.

The legal data is not part of this repository and none of it is committed
([brief R7](docs/BRIEF.md)): the O.C.G.A. text is public domain after *Georgia v.
Public.Resource.Org* (2020), and CourtListener data comes from Free Law Project. The scripts
download and rebuild it locally.

A code licence is not legal advice, and neither is this bot: it gives Legal Information, not
Legal Advice.
