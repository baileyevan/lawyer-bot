# Brief: Lawyer Bot

Agreed in a `/grill-with-docs` interview on 2026-12-09. These are the requirements for the Code Factory: every requirement below should become at least one acceptance criterion in the run that builds it. Use the terms in [`GLOSSARY.md`](../GLOSSARY.md) and follow the ADRs in [`docs/adr/`](adr/).

## What we are building

A RAG chatbot that explains everyday U.S. law the way a lawyer would talk to someone at a first meeting, with a citation behind every legal point. It tailors answers to the user's **Jurisdiction**. It is a **portfolio / résumé project**: it runs locally first, should cost close to $0, and may go live later. It is not meant for large-scale public use.

## Hard rules (apply to every milestone)

- **R1 – Legal Information only.** The bot never gives **Legal Advice**: no "you should sue", "you will win" or other verdicts. A "should I take this to court?" question gets an **Issue Assessment**: the elements of the likely claim, deadlines (statutes of limitations above all), factors that make it stronger or weaker, and a **Referral**. See [ADR 0001](adr/0001-legal-information-not-advice.md).
- **R2 – Cite or decline.** Every legal claim in an answer cites a specific **Authority** from the **Corpus**, with a link to the source. If retrieval finds nothing relevant, the bot says it doesn't know and gives a **Referral**. It never answers law from the model's general memory.
- **R3 – Show the date.** Every answer shows the **As-of Date** of the Authorities it used ("law current as of …").
- **R4 – Overruling disclaimer.** The interface says plainly that cases are not checked for later reversal.
- **R5 – No conversation storage.** Conversations exist only in the browser session. The server stores no chat content and keeps no logs of it. The interface warns users not to type names or account numbers.
- **R6 – Swappable answering model.** The LLM that writes answers is a configuration setting: a local Ollama model for development (free), Claude Haiku (`claude-haiku-5-5`) for demos.
- **R7 – Raw legal data is never committed.** Downloaded and processed legal data stays out of git (`.gitignore`). Scripts rebuild it from the sources.

## Scope

### Jurisdictions

- **Covered States:** Georgia (required), California and Texas.
- **Federal:** only the federal law relevant to the Practice Areas, not the whole U.S. Code:
  - FDCPA (15 U.S.C. §1692 et seq.), FCRA (15 U.S.C. §1681 et seq.)
  - FLSA (29 U.S.C. §201 et seq.)
  - Title VII, ADA, ADEA (employment discrimination)
  - Fair Housing Act (42 U.S.C. §3601 et seq.)
  - the CFR parts that implement these laws (e.g. CFPB Regulation F for debt collection)

### Practice Areas (common problems only; niche areas are out of scope)

1. Car accidents / personal injury
2. Landlord–tenant (deposits, repairs, evictions)
3. Debt collection and consumer problems (collectors, repossession, scams)
4. Employment (unpaid wages, firing, discrimination basics)

Family law (divorce, custody, child support) is the planned fifth area and is **not** in the first build.

### Out of scope

- Criminal law and traffic tickets
- Niche Practice Areas (tax, maritime, patents, etc.)
- States other than GA, CA and TX
- City and county ordinances
- User accounts, saved chat history, payments
- A live deployment (it comes later; build so that moving it online is a deployment, not a rewrite)
- Checking whether a case has been overruled with a paid service (Shepard's, KeyCite)

## Data sources

| Authority | Source | Notes |
|---|---|---|
| Georgia Statutes (O.C.G.A.) | Public.Resource.Org / UniCourt release on the Internet Archive (`archive.org/details/gov.ga.ocga.*`), updated quarterly | Public domain after *Georgia v. Public.Resource.Org* (2020) |
| California Statutes | California Legislature bulk "pubinfo" database (see `leginfo.public.ca.gov/FTProtocol.html`) | Large zip; the site's robots.txt disallows crawling, so use the bulk files |
| Texas Statutes | `statutes.capitol.texas.gov`: per-code zipped chapter files | No single bulk dump |
| Federal Statutes | U.S. Code bulk XML (uscode.house.gov / govinfo.gov) | Only the titles and sections listed above |
| Federal Regulations | eCFR bulk XML (govinfo.gov / ecfr.gov) | Only the parts listed above |
| Opinions | CourtListener (Free Law Project) API and bulk data, including citation data | Selected per R10 |

## Requirements by component

### Ingestion

- **R8 – Dated snapshots.** Each source is loaded as a snapshot that carries its As-of Date. Re-running the loaders refreshes the Corpus; it's expected a few times a year at most.
- **R9 – Statute pieces.** Statutes and Regulations are split **one section per piece**, and each piece keeps its full place in the hierarchy (e.g. `Georgia › Title 44 › Chapter 7 › § 44-7-34`) and its official citation.
- **R10 – Opinion selection** ([ADR 0002](adr/0002-opinion-selection-by-citation.md)). An Opinion from a Covered State's state courts, or from the federal circuit covering that state (11th for GA, 9th for CA, 5th for TX), is ingested only if it:
  - (a) cites a Statute already in the Corpus, or
  - (b) is among the most-cited Opinions matching a Practice Area keyword search (e.g. negligence, comparative fault, security deposit, wrongful termination).
- **R11 – Opinion pieces.** Opinions are split into **groups of paragraphs**, each tagged with case name, court, decision year, citation and source URL.
- **R12 – Overruled marking.** If a later Opinion in the Corpus says an earlier one was overruled, the earlier one is marked and left out of retrieval.

### Storage and retrieval

- **R13 – Postgres + pgvector** running in Docker (Docker Desktop on Windows). One database holds the pieces, their metadata and their embeddings.
- **R14 – Hybrid search.** Retrieval combines exact/keyword search (so a typed citation such as "O.C.G.A. § 44-7-34" is found) with vector search on meaning.
- **R15 – Jurisdiction filter.** Retrieval returns only federal Authorities plus those of the user's selected Covered State.
- **R16 – Ranking preference.** All else equal, prefer more recent Opinions and higher courts.
- **R17 – Local embeddings.** Embeddings are computed locally on the user's GPU (RTX 4070 SUPER, 12 GB) with an open embedding model, at no API cost.

### Conversation

- **R18 – Ask for the state.** At the start of each conversation, the bot asks which state the user is in. The user can change it at any time.
- **R19 – Uncovered state.** If the user picks a state that is not a Covered State, the bot says so plainly and answers with federal law plus general principles, labeled "general, may differ in your state".
- **R20 – Intake.** When the user describes a situation and the answer depends on facts they haven't given, the bot first asks 2–4 targeted follow-up questions (e.g. when it happened, injuries, anything in writing), then gives the Issue Assessment.
- **R21 – Direct answers.** A simple question about what the law says (e.g. "What's Georgia's deadline to return a security deposit?") is answered directly, with no Intake.

### Interface

- **R22 – FastAPI backend + simple web chat page.** Runs locally, structured so it can later be deployed as is.
- **R23 – Visible citations.** Citations are shown as clickable links to the Authority's source.
- **R24 – Disclaimers.** The page shows: this is Legal Information, not Legal Advice; cases are not checked for reversal (R4); don't enter personal details (R5).

### Evaluation

- **R25 – Test set.** About 60 questions (4 Practice Areas × 3 Covered States × about 5), each paired with the Authority that should be cited. Include known landmark Opinions (e.g. *Li v. Yellow Cab*, 1975) to catch gaps in R10. Include out-of-scope questions the bot should decline and questions that should trigger Intake.
- **R26 – Eval script.** A script reports: whether the expected Authority was retrieved, citation accuracy, correct declining of out-of-scope questions, and whether answers stay within R1 (no verdicts).

### Repository

- **R27 – Public GitHub repo** with a strong README: architecture diagram, eval results, links to the ADRs, and a demo GIF.

## Technical constraints

- **Python 3.12** for the project (the machine has 3.14, which some RAG libraries may not support yet), managed with `uv`.
- Budget: near $0. No paid services except Claude Haiku calls for demos.
- Platform: Windows 11, PowerShell, Docker Desktop, NVIDIA GPU available.
- Later live deployment (not now): free-tier hosted Postgres, rate limiting per visitor, and a hard spending cap of about $5/month.

## Suggested build order (one Code Factory run each)

Run each with `--brief docs/BRIEF.md` and the request text shown. Each milestone should build on the previous one.

1. **Skeleton.** "Milestone 1: project skeleton: uv/Python 3.12 project, Docker Compose with Postgres + pgvector, schema for Authorities and pieces with As-of Date and jurisdiction, config for the swappable LLM (R6), .gitignore for data (R7), pytest + ruff set up."
2. **Statute ingestion.** "Milestone 2: ingest Georgia Statutes for the four Practice Areas (R8, R9), with local embeddings (R17)." Then repeat for California, Texas and the federal laws/regulations.
3. **Opinion ingestion.** "Milestone 3: ingest CourtListener Opinions using the R10 selection rules, with paragraph pieces (R11) and overruled marking (R12)."
4. **Retrieval.** "Milestone 4: hybrid search with jurisdiction filter and ranking (R14–R16)."
5. **Evaluation.** "Milestone 5: test set and eval script (R25, R26)." Build this before the chat, so retrieval quality is measured from the start.
6. **Answering.** "Milestone 6: answer generation with Legal Information only, cite-or-decline, As-of Date, Intake and direct answers (R1–R3, R18–R21)."
7. **Interface.** "Milestone 7: FastAPI + web chat page with citations and disclaimers (R4, R5, R22–R24)."
8. **Portfolio polish.** "Milestone 8: README, architecture diagram, eval results, demo GIF (R27)."
