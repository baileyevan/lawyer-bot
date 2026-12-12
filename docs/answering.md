# Asking questions

Part of the [Lawyer Bot](../README.md) documentation.

Try the bot in a terminal (needs the database, the `embed` extra and the answering model; with
Ollama, start it and pull the model first):

```bash
docker compose up -d db
ollama pull qwen2:7b
uv run --extra embed python -m lawyer_bot.chat
```

It asks which state you are in, then takes questions. Commands: `/state <name or code>` changes
the state (type HI, OK, ME, IN, OR and OH in capitals or as the full state name, since "ok" or
"hi" is read as a word, not a state), `/skip` skips the follow-up questions, `/new` starts over,
`/help` lists the commands and `/quit` (or Ctrl+C) ends the chat. Nothing is saved or logged
(R5): the conversation exists only while the program runs. Don't type names, account numbers or
other personal details. A misspelt state name ("Gorgia") gets a "Did you mean Georgia?" hint, but
the state is set only when you type a name or code exactly; a "yes" asks you to type it.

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
