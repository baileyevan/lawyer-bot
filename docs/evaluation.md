# Evaluating retrieval

Part of the [Lawyer Bot](../README.md) documentation.

A reviewed question set (brief R25) lives in
[`src/lawyer_bot/evaluation/test_set.toml`](../src/lawyer_bot/evaluation/test_set.toml): 60 in-scope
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

## Publishing results

`--publish PATH` also writes the run's results into a Markdown file, between two marker lines:

```text
<!-- BEGIN GENERATED: lawyer_bot.evaluation run --publish -->
<!-- END GENERATED -->
```

Only the text between the markers is replaced; everything outside them is kept byte for byte,
so hand-written notes survive a refresh. A missing file is created with a `# Evaluation
results` heading and the block. A file that has no markers, or more than one pair, is refused
before the run starts (`error: <file name> has no generated-results markers`, exit code 2) and
is not changed. A PATH whose folder does not exist is also refused before the run
(`error: cannot publish to <PATH>: folder <folder> does not exist`, exit code 2); nothing is
created. The new text is written to a temp file with a random name in the same folder, then
swapped in, so a failed write leaves the file as it was. `--publish` works with or without
`--no-save` and `--answers`.

The published block holds the run date (UTC), the short commit, the question file's name, the
state filter, k, the embedding model, the answering model (`provider:model`, or "not run in
this refresh" without `--answers`), the Corpus scope (Authority counts by Jurisdiction and kind
with their As-of Dates, and what is not loaded yet), the retrieval and answer tables, and the
not-loaded count. It never holds question, piece or answer text, folder paths, `DATABASE_URL`
or any other setting.

The repository's results page is refreshed with:

```bash
docker compose up -d db
uv run --extra embed python -m lawyer_bot.evaluation run --publish docs/eval-results.md
```

The latest published numbers are in [eval-results.md](eval-results.md).
