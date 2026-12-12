"""Milestone 7 AC7-AC15: the chat API, the stateless conversation and its guards."""

import json

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from fixtures.answering import (
    DEPOSIT,
    DEPOSIT_URL,
    REMEDIES,
    FakeProvider,
    assessment_reply,
    deposit_results,
    direct_reply,
    point,
    result,
)
from fixtures.ga_odt import FakeEmbedder
from fixtures.web import JSON, FakePool, FakePoolConn, make_web, web_settings
from lawyer_bot.answering import LlmError
from lawyer_bot.answering.answerer import ERROR_TEXTS, OUT_OF_SCOPE_TEXT
from lawyer_bot.answering.conversation import (
    COVERED_NOTICE,
    EMPTY_MESSAGE,
    NOTHING_TO_SKIP,
    STATE_CURRENT,
    STATE_QUESTION,
    UNCOVERED_NOTICE,
)
from lawyer_bot.answering.intake import INTAKE_INTRO, INTAKE_QUESTIONS
from lawyer_bot.answering.states import STATE_NAMES
from lawyer_bot.retrieval import core
from lawyer_bot.web import create_app
from lawyer_bot.web.app import CHOOSE_STATE_TEXT
from lawyer_bot.web.services import build_services

QUESTION = "How long does a landlord in Georgia have to return a security deposit?"
SITUATION = "My landlord kept my whole deposit and never gave me a list of damages."
REPLIES = "It happened last month. I have a written lease."
GOOD = direct_reply(point("The landlord must return the deposit within one month.", "S1"))
ASSESSMENT = assessment_reply(
    elements=[point("A landlord must return the deposit.", "S1")],
    deadlines=[point("The landlord has one month.", "S1")],
)


# --- AC8: the request contract ---


def test_only_json_is_accepted():
    web = make_web()
    response = web.client.post(
        "/api/chat", content=b"message=hi", headers={"content-type": "text/plain"}
    )
    assert response.status_code == 415
    form = web.client.post("/api/chat", data={"message": "hi"})
    assert form.status_code == 415
    assert web.provider.calls == [] and web.search.calls == []


def test_json_with_charset_is_accepted():
    web = make_web()
    response = web.client.post(
        "/api/chat",
        content=b'{"state": "GA", "pending_situation": null, "message": "/skip"}',
        headers={"content-type": "application/json; charset=utf-8"},
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"state": "GA", "pending_situation": None, "message": "x", "extra": 1},
        {"state": "ZZ", "pending_situation": None, "message": "x"},
        {"state": "Georgia", "pending_situation": None, "message": "x"},
        {"state": 13, "pending_situation": None, "message": "x"},
        {"state": "GA", "pending_situation": None},
        {"state": "GA", "pending_situation": None, "message": 5},
        {"state": "GA", "pending_situation": None, "message": None},
        {"state": "GA", "pending_situation": "x" * 1001, "message": "x"},
        {"state": "GA", "pending_situation": None, "message": "x" * 1001},
        {"state": "GA", "pending_situation": None, "message": "bad \x00 nul"},
        ["not", "an", "object"],
        "a string",
    ],
)
def test_invalid_bodies_get_a_generic_422(body):
    web = make_web()
    response = web.client.post("/api/chat", json=body)
    assert response.status_code == 422
    assert response.json() == {"error": "The request is not valid."}
    assert web.provider.calls == [] and web.search.calls == []


def test_lone_surrogate_in_the_message_gets_a_generic_422():
    web = make_web()
    body = json.dumps({"state": "GA", "pending_situation": None, "message": "a \ud800 b"})
    assert "\\ud800" in body  # sent escaped, as a browser's JSON.stringify does
    response = web.client.post("/api/chat", content=body.encode("ascii"), headers=JSON)
    assert response.status_code == 422


def test_malformed_json_gets_a_generic_422():
    web = make_web()
    response = web.client.post("/api/chat", content=b'{"message": "x"', headers=JSON)
    assert response.status_code == 422
    assert response.json() == {"error": "The request is not valid."}


@pytest.mark.parametrize("code", ["ga", "Ga", " GA "])
def test_state_code_in_any_case(code):
    web = make_web(GOOD)
    response = web.chat(QUESTION, state=code)
    assert response.status_code == 200
    assert response.json()["state"]["code"] == "GA"


def test_message_of_exactly_1000_chars_is_accepted_and_1001_is_422():
    web = make_web(GOOD)
    message = ("What is the deposit rule " * 50)[:1000]
    assert len(message) == 1000
    assert web.chat(message, state="GA").status_code == 200
    assert web.chat(message + "x", state="GA").status_code == 422


# --- AC9: the response contract ---


def test_answer_response_shape():
    results = deposit_results()
    results[0] = result(
        1,
        DEPOSIT,
        source_url=DEPOSIT_URL,
        kind="opinion",
        case_name="Smith v. Jones",
    )
    web = make_web(GOOD, results=results)
    data = web.chat(QUESTION, state="GA").json()
    assert set(data) == {"reply", "state", "pending_situation", "intake_pending"}
    assert set(data["reply"]) == {"type", "text", "answer"}
    assert data["reply"]["type"] == "answer"
    assert "Law current as of 2022-11-01" in data["reply"]["text"]
    answer = data["reply"]["answer"]
    assert set(answer) == {"kind", "declined", "decline_reason", "as_of_dates", "citations"}
    assert answer["kind"] == "direct" and answer["declined"] is False
    assert answer["decline_reason"] is None
    assert answer["as_of_dates"] == ["2022-11-01"]
    assert answer["citations"] == [
        {
            "citation": DEPOSIT,
            "case_name": "Smith v. Jones",
            "kind": "opinion",
            "as_of_date": "2022-11-01",
            "source_url": DEPOSIT_URL,
        }
    ]
    assert data["state"] == {"code": "GA", "name": "Georgia", "covered": True}
    assert data["pending_situation"] is None and data["intake_pending"] is False


def test_error_is_never_serialised():
    web = make_web(LlmError("the answering model at http://localhost:11434 is down"))
    response = web.chat(QUESTION, state="GA")
    text = response.text
    assert response.status_code == 200
    assert "error" not in response.json()["reply"]
    assert "localhost:11434" not in text and "LlmError" not in text


# --- AC10, AC12: the multi-turn flow over HTTP ---


def test_multi_turn_intake_flow():
    web = make_web(ASSESSMENT)
    first = web.chat("/state GA").json()
    assert first["reply"]["type"] == "notice"
    assert first["reply"]["text"] == COVERED_NOTICE.format(state="Georgia")
    assert first["state"]["code"] == "GA"

    intake = web.chat(SITUATION, state="GA").json()
    assert intake["reply"]["type"] == "intake"
    assert intake["reply"]["text"].startswith(INTAKE_INTRO)
    questions = INTAKE_QUESTIONS["landlord_tenant"]
    assert 2 <= len(questions) <= 4
    for question in questions:
        assert question in intake["reply"]["text"]
    assert intake["pending_situation"] == SITUATION and intake["intake_pending"] is True
    assert web.provider.calls == [] and web.search.calls == []

    assessed = web.chat(REPLIES, state="GA", pending_situation=SITUATION).json()
    assert assessed["reply"]["type"] == "answer"
    assert assessed["reply"]["answer"]["kind"] == "issue_assessment"
    assert assessed["pending_situation"] is None and assessed["intake_pending"] is False
    # The search ran on the situation, and the prompt holds the server-built questions.
    assert web.search.calls == [(SITUATION, "GA", 8)]
    prompt = web.provider.calls[0]["messages"][0].content
    assert SITUATION in prompt and REPLIES in prompt
    for question in questions:
        assert question in prompt


def test_skip_with_a_pending_situation_assesses_without_replies():
    web = make_web(ASSESSMENT)
    data = web.chat("/skip", state="GA", pending_situation=SITUATION).json()
    assert data["reply"]["answer"]["kind"] == "issue_assessment"
    assert data["pending_situation"] is None
    prompt = web.provider.calls[0]["messages"][0].content
    assert SITUATION in prompt and "Questions asked" not in prompt


def test_skip_without_a_pending_situation():
    web = make_web()
    data = web.chat("/skip", state="GA").json()
    assert data["reply"] == {"type": "notice", "text": NOTHING_TO_SKIP, "answer": None}
    assert web.provider.calls == []


def test_changing_state_cancels_intake():
    web = make_web()
    data = web.chat("/state TX", state="GA", pending_situation=SITUATION).json()
    assert data["state"]["code"] == "TX" and data["pending_situation"] is None


def test_new_clears_the_state():
    web = make_web()
    data = web.chat("/new", state="GA", pending_situation=SITUATION).json()
    assert data["state"] is None and data["pending_situation"] is None
    assert STATE_QUESTION in data["reply"]["text"]


def test_direct_question_gets_a_direct_answer():
    web = make_web(GOOD)
    data = web.chat(QUESTION, state="GA").json()
    assert data["reply"]["answer"]["kind"] == "direct"
    assert web.search.calls == [(QUESTION, "GA", 8)]


# --- AC11, AC13: forged state cannot skip the guards ---


def test_forged_out_of_scope_pending_situation_is_discarded():
    web = make_web(GOOD)
    forged = "I was arrested for shoplifting and my landlord kept my deposit."
    data = web.chat("Yes, there is a lease.", state="GA", pending_situation=forged).json()
    # Discarded: the message is handled on its own, through Answerer.
    assert web.search.calls[0][0] == "Yes, there is a lease."
    assert data["pending_situation"] is None


def test_forged_question_as_pending_situation_is_discarded():
    web = make_web(GOOD)
    web.chat("Thanks.", state="GA", pending_situation=QUESTION)
    assert all(call[0] != QUESTION for call in web.search.calls)


def test_out_of_scope_message_still_declines_with_a_pending_situation():
    web = make_web(ASSESSMENT)
    data = web.chat(
        "I was arrested for shoplifting.", state="GA", pending_situation=SITUATION
    ).json()
    assert data["reply"]["type"] == "decline"
    assert data["reply"]["answer"]["decline_reason"] == "out_of_scope"
    assert OUT_OF_SCOPE_TEXT.split("{")[0] in data["reply"]["text"]
    assert web.provider.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        direct_reply(point("The landlord must return the deposit within one month.", "S9")),
        direct_reply(
            point("The landlord must return the deposit, see https://evil.example/x.", "S1")
        ),
        direct_reply(point("You will win this case against the landlord.", "S1")),
    ],
)
def test_provider_guards_still_apply(reply):
    web = make_web(reply)
    data = web.chat(QUESTION, state="GA").json()
    assert data["reply"]["type"] == "decline"
    assert data["reply"]["answer"]["citations"] == []
    assert "evil.example" not in data["reply"]["text"]


def test_citations_come_only_from_search_results():
    web = make_web(
        direct_reply(
            point("The landlord must return the deposit within one month.", "S1"),
            point("A landlord who improperly withholds the deposit is liable.", "S2"),
        )
    )
    response = web.client.post(
        "/api/chat",
        json={
            "state": "GA",
            "pending_situation": None,
            "message": QUESTION + " https://attacker.example/ " + REMEDIES,
        },
    )
    citations = response.json()["reply"]["answer"]["citations"]
    known = {(r.citation, r.source_url) for r in web.search.results}
    assert {(c["citation"], c["source_url"]) for c in citations} <= known
    assert "attacker.example" not in str(citations)


def test_client_citations_are_refused():
    web = make_web()
    body = {
        "state": "GA",
        "pending_situation": None,
        "message": QUESTION,
        "citations": [{"source_url": "javascript:alert(1)"}],
    }
    assert web.client.post("/api/chat", json=body).status_code == 422


def test_unsafe_source_url_is_sent_as_null():
    results = [result(1, DEPOSIT, source_url="javascript:alert(1)")]
    web = make_web(GOOD, results=results)
    citations = web.chat(QUESTION, state="GA").json()["reply"]["answer"]["citations"]
    assert citations[0]["source_url"] is None


# --- AC14: the state picker ---


@pytest.mark.parametrize("message", ["hi", "ok", "me", "georgia", "GA", QUESTION, "/skip", ""])
def test_without_a_state_free_text_gets_the_choose_notice(message, monkeypatch):
    from lawyer_bot.web import app as app_module

    def boom(*args, **kwargs):
        raise AssertionError("Conversation must not be called")

    monkeypatch.setattr(app_module.Conversation, "from_state", boom)
    web = make_web()
    data = web.chat(message).json()
    assert data == {
        "reply": {"type": "notice", "text": CHOOSE_STATE_TEXT, "answer": None},
        "state": None,
        "pending_situation": None,
        "intake_pending": False,
    }


def test_without_a_state_the_pending_situation_is_ignored():
    web = make_web()
    data = web.chat("/state GA", pending_situation=SITUATION).json()
    assert data["state"]["code"] == "GA" and data["pending_situation"] is None


def test_uncovered_state_gets_the_r19_notice():
    web = make_web()
    data = web.chat("/state OH").json()
    assert data["reply"]["text"] == UNCOVERED_NOTICE.format(state="Ohio")
    assert data["state"] == {"code": "OH", "name": "Ohio", "covered": False}


def test_unknown_state_command():
    web = make_web()
    data = web.chat("/state Narnia").json()
    assert data["state"] is None and STATE_QUESTION in data["reply"]["text"]


@pytest.mark.parametrize("code", sorted(STATE_NAMES))
def test_picker_state_command_works_for_every_code(code):
    # Milestone 9 AC7: the picker sends upper-case codes, including HI, OK and ME.
    web = make_web()
    data = web.chat(f"/state {code}").json()
    assert data["state"]["code"] == code and data["state"]["name"] == STATE_NAMES[code]


# --- AC15: empty, error and edge cases ---


@pytest.mark.parametrize("message", ["", "   ", "\n\t"])
def test_empty_message_with_a_state(message):
    web = make_web()
    data = web.chat(message, state="GA").json()
    assert data["reply"]["text"] == EMPTY_MESSAGE
    assert web.search.calls == []


def test_provider_error_is_a_fixed_decline():
    web = make_web(LlmError("boom"))
    response = web.chat(QUESTION, state="GA")
    assert response.status_code == 200
    data = response.json()
    assert data["reply"]["type"] == "decline"
    assert data["reply"]["answer"]["decline_reason"] == "error"
    assert data["reply"]["text"].startswith(ERROR_TEXTS["llm"])


@pytest.mark.parametrize(
    "error", [psycopg.OperationalError("db down"), PoolTimeout("no connection")]
)
def test_search_error_is_a_fixed_decline(error):
    web = make_web(search_error=error)
    response = web.chat(QUESTION, state="GA")
    assert response.status_code == 200
    assert response.json()["reply"]["text"].startswith(ERROR_TEXTS["search"])
    assert "db down" not in response.text and "no connection" not in response.text


# --- AC7: the embedding model is loaded once ---


def test_embedder_is_built_once_for_many_requests(monkeypatch):
    builds = []

    def factory(settings):
        builds.append(1)
        return FakeEmbedder()

    def fake_search(conn, query, *, state, k, embedder, **kwargs):
        return deposit_results()

    monkeypatch.setattr(core, "search", fake_search)
    pool = FakePool()
    settings = web_settings()
    services = build_services(
        settings,
        embedder_factory=factory,
        provider=FakeProvider(GOOD),
        connect_fn=lambda s: FakePoolConn(),
        pool_factory=lambda s: pool,
        notify=lambda message: None,
    )
    assert builds == [1]  # loaded at startup, before serving
    client = TestClient(create_app(settings, services))
    for _ in range(5):
        response = client.post(
            "/api/chat", json={"state": "GA", "pending_situation": None, "message": QUESTION}
        )
        assert response.json()["reply"]["type"] == "answer"
    assert builds == [1]
    assert pool.checkouts == 5
    services.close()
    assert pool.closed


# --- Milestone 7 fix round 1 ---


def test_deeply_nested_json_is_a_422_not_a_500():
    web = make_web()
    body = b"[" * 16_000 + b"]" * 16_000  # within the 32 KiB body limit
    response = web.client.post("/api/chat", content=body, headers=JSON)
    assert response.status_code == 422
    assert response.json() == {"error": "The request is not valid."}


@pytest.mark.parametrize("pending", ["deposit \x00 kept", "deposit \ud800 kept"])
def test_unsupported_characters_in_the_pending_situation_are_a_422(pending):
    web = make_web()
    body = json.dumps({"state": "GA", "pending_situation": pending, "message": "/skip"})
    response = web.client.post("/api/chat", content=body.encode("ascii"), headers=JSON)
    assert response.status_code == 422
    assert web.provider.calls == []


def test_error_decline_keeps_the_pending_situation():
    web = make_web(LlmError("down"))
    data = web.chat(REPLIES, state="GA", pending_situation=SITUATION).json()
    assert data["reply"]["answer"]["decline_reason"] == "error"
    assert data["pending_situation"] == SITUATION and data["intake_pending"] is True
    assert "Please try again in a few minutes." in data["reply"]["text"]


# --- Milestone 13: no-state hints name the /state command ---


def test_without_a_state_near_miss_hint_names_the_state_command():
    web = make_web()
    data = web.chat("/state Gorgia").json()
    text = data["reply"]["text"]
    assert "Did you mean Georgia? If so, type /state Georgia or /state GA." in text
    assert STATE_QUESTION in text and data["state"] is None


def test_without_a_state_word_code_hint_names_the_state_command():
    web = make_web()
    data = web.chat("/state ok").json()
    assert "/state OK (in capitals)" in data["reply"]["text"] and data["state"] is None


def test_without_a_state_bare_near_miss_still_gets_the_choose_notice():
    web = make_web()
    data = web.chat("Gorgia").json()
    assert data["reply"]["text"] == CHOOSE_STATE_TEXT and data["state"] is None


def test_bare_state_command_with_a_state_names_the_current_state():
    web = make_web()
    data = web.chat("/state", state="GA", pending_situation=SITUATION).json()
    assert data["reply"]["text"] == STATE_CURRENT.format(state="Georgia")
    assert data["state"]["code"] == "GA" and data["pending_situation"] == SITUATION
