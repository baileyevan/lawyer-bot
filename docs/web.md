# Web chat

Part of the [Lawyer Bot](../README.md) documentation.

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
  HTTP 429 with `Retry-After`. `/api/health` has its own bucket with the same limit, so health
  checks and chat requests never use up each other's allowance.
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
