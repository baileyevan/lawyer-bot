# Checks

Part of the [Lawyer Bot](../README.md) documentation.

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
`test_eval_runner.py`, `test_eval_answers.py`, `test_eval_cli.py` and `test_eval_publish.py`
use fakes and run offline; `test_eval_corpus_db.py` reads the Corpus index and Corpus scope SQL
on a throwaway schema (`db`).

Answering tests: `tests/test_answering_llm.py` (providers over `httpx.MockTransport`),
`test_answering_route.py`, `test_answering_states.py`, `test_answering_answerer.py`,
`test_answering_render.py`, `test_answering_conversation.py` and `test_chat_cli.py` use a fake
provider and fake search and run offline; `test_answering_real.py` sends one question through the
real Ollama model (`llm`).

Web tests: `tests/test_web_api.py`, `test_web_security.py`, `test_web_page.py` and
`test_web_cli.py` drive the app with FastAPI's `TestClient`, a fake provider, fake search and a
fake embedder, and run offline; `test_web_pool_db.py` checks the connection pool on a throwaway
schema (`db`).

Docs and repository tests: `tests/test_readme.py` checks the README's sections, quick-start
commands, diagram, evaluation numbers and that every relative link in `README.md` and `docs/`
resolves; `test_gitignore.py` checks what git ignores and that nothing from `.factory/`,
`data/`, `.env` or saved results is tracked. Both run offline.

Legal data downloaded or built by the scripts goes in `data/`, which git ignores (brief R7).
