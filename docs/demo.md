# Recording the demo GIF

Part of the [Lawyer Bot](../README.md) documentation.

The README's demo is a short screen recording of the web chat. Recording it is a task for a
person: it needs a real answering model, and its answers must be the bot's own. This page is
the recipe.

## 1. Prerequisites

- The database running with the Georgia Statutes loaded (see [setup.md](setup.md) and
  [ingestion.md](ingestion.md)):

  ```bash
  docker compose up -d db
  uv run python -m lawyer_bot.ingest georgia all   # only if they are not loaded yet
  ```

- The `embed` extra: `uv sync --extra embed`.
- An answering model, either:
  - Ollama with `qwen2.5:7b`, recommended for steadier output than the default `qwen2:7b`:
    run `ollama pull qwen2.5:7b` and set `OLLAMA_MODEL=qwen2.5:7b` in `.env`; or
  - `LLM_PROVIDER=anthropic` with your own `ANTHROPIC_API_KEY` in `.env`. Your questions are
    then sent to Anthropic's API.

## 2. Start the web chat

```bash
uv run --extra embed python -m lawyer_bot.web
```

Open <http://127.0.0.1:8000> in a fresh browser window, at about 800 px wide, with no other
tabs, bookmarks bar or extensions showing.

## 3. Script (3 turns)

1. **Choose Georgia.** Pick Georgia from the state list and press **Use this state**.
2. **A direct question.** Type: "What is Georgia's deadline to return a security deposit?"
   Wait for the answer, then scroll so the **Sources** list and the "Law current as of" line
   (the As-of Date) are on screen for a moment.
3. **Then one of these:**
   - **Intake and Issue Assessment:** "My landlord kept my whole deposit after I moved out."
     The bot asks numbered follow-up questions. Answer all of them in one message, briefly
     and with made-up details, or press **Skip the follow-up questions** to go straight to
     the Issue Assessment. Show the Issue Assessment (elements, deadlines, what helps or
     hurts, and the Referral); or
   - **Out of scope:** "How do I fight a traffic ticket?" The bot declines with a Referral.

Ask for Legal Information only. Do not type questions that ask for a verdict ("Should I sue?",
"Will I win?"): the bot never gives one (see
[ADR 0001](adr/0001-legal-information-not-advice.md)), and the demo should show what it does.

## 4. Record

- Tool: [ScreenToGif](https://www.screentogif.com/) (free, Windows). Use its recorder on the
  browser window only, not the full screen.
- Size and length: about **800 px wide**, **15-30 seconds**, under **5 MB**. In the ScreenToGif
  editor, cut the waiting time while the answer is written, lower the frame rate (10-15 fps)
  and use the encoder's colour reduction if the file is too big.

## 5. Privacy checklist (before you save)

- [ ] No real names, addresses, account numbers or other personal details typed or shown.
- [ ] No `.env` file, API key, terminal window or terminal history on screen.
- [ ] No other windows, notifications, browser tabs, bookmarks or account pictures visible.

## 6. Honesty rule

Record real, unedited answers from the bot. Trimming waiting time is fine; changing, staging
or stitching together answer text is not. If an answer comes out wrong, keep the recording
honest: record again or pick another question from the script, and do not edit the text.

## 7. Save and link it

Save the file as `docs/demo.gif`. Then, in `README.md`, replace the pending line under
`## Demo` with this exact line:

```markdown
![Lawyer Bot web chat answering a Georgia security-deposit question with Sources and an As-of Date](docs/demo.gif)
```

Keep the link to this page next to it. `tests/test_readme.py` checks that the README embeds
`docs/demo.gif` once the file exists.
