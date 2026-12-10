"""Milestone 6 AC37: one direct question through the real Ollama model (opt-in: -m llm).

Retrieval is faked with the text of O.C.G.A. § 44-7-34, so only the model is real.
Skipped when Ollama is not reachable.
"""

import httpx
import pytest

from fixtures.answering import DEPOSIT, GA, FakeSearchFn, result
from lawyer_bot.answering import Answerer, OllamaProvider
from lawyer_bot.config import Settings
from lawyer_bot.evaluation import verdict_check

pytestmark = pytest.mark.llm

DEPOSIT_TEXT = (
    "O.C.G.A. § 44-7-34. Return of security deposit. (a) Within one month after "
    "obtaining possession of the premises as provided in subsection (b) of Code Section "
    "44-7-33, a landlord shall return to the tenant the full security deposit which was "
    "deposited with the landlord by the tenant. No security deposit shall be retained to "
    "cover ordinary wear and tear which occurred as a result of the use of the premises "
    "for the purposes for which the premises were intended. In the event that actual "
    "cause exists for retaining any portion of the security deposit, the landlord shall "
    "provide the tenant with a written statement listing the exact reasons for the "
    "retention thereof."
)


@pytest.fixture
def provider():
    settings = Settings()
    try:
        httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=3)
    except httpx.HTTPError:
        pytest.skip(f"Ollama is not reachable at {settings.ollama_base_url}")
    with OllamaProvider(
        settings.ollama_base_url,
        settings.ollama_model,
        num_ctx=settings.ollama_num_ctx,
        timeout_seconds=settings.llm_timeout_seconds,
    ) as provider:
        yield provider


def test_real_model_answers_a_georgia_deposit_question(provider):
    search = FakeSearchFn([result(1, DEPOSIT, text=DEPOSIT_TEXT)])
    answer = Answerer(search, provider).answer(
        "What is Georgia's deadline to return a security deposit?", GA
    )
    assert not answer.declined, answer.decline_reason
    assert [c.citation for c in answer.citations] == [DEPOSIT]
    assert verdict_check(answer.text) == []
    assert "Law current as of 2022-11-01" in answer.text
