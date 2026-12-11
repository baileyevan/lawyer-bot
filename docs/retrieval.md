# Searching the Corpus

Part of the [Lawyer Bot](../README.md) documentation.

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
