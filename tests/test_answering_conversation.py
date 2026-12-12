"""Milestone 6 AC19, AC20, AC22, AC23, AC30: the conversation, Intake, errors, no storage."""

import re
from pathlib import Path

import psycopg
import pytest

from fixtures.answering import (
    DEPOSIT,
    GOOD_DIRECT,
    FakeProvider,
    FakeSearchFn,
    assessment_reply,
    direct_reply,
    make_answerer,
    point,
)
from fixtures.answering import result as search_result
from lawyer_bot.answering import (
    Answerer,
    Conversation,
    Jurisdiction,
    LlmError,
    jurisdiction,
    make_answer_fn,
)
from lawyer_bot.answering.conversation import STATE_QUESTION, ConversationState
from lawyer_bot.answering.intake import GENERIC_INTAKE_QUESTIONS, INTAKE_QUESTIONS
from lawyer_bot.embedding import EmbeddingSetupError
from lawyer_bot.retrieval import QueryError

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "lawyer_bot" / "answering"
CHAT = PACKAGE.parent / "chat.py"

QUESTION = "How long does a landlord in Georgia have to return a security deposit?"
SITUATION = "My landlord kept my whole deposit and never gave me a list of damages."
ASSESSMENT = assessment_reply(
    elements=[point("A landlord must return the deposit.", "S1")],
    deadlines=[point("The landlord has one month.", "S1")],
)


def conversation(*replies, results=None, error=None, state="GA"):
    answerer, search, provider = make_answerer(*replies, results=results, error=error)
    conv = Conversation(answerer)
    if state:
        conv.send(state)
    return conv, search, provider


# --- AC19: the state ---


@pytest.mark.parametrize("first", [QUESTION, "hello there", "", "/skip"])
def test_every_reply_asks_for_the_state_until_it_is_set(first):
    conv, search, provider = conversation(state=None)
    reply = conv.send(first)
    assert STATE_QUESTION in reply.text
    assert conv.state is None and search.calls == [] and provider.calls == []


def test_a_state_name_sets_it():
    conv, _, _ = conversation(state=None)
    reply = conv.send("georgia")
    assert conv.state.code == "GA" and "Georgia" in reply.text
    assert reply.answer is None


def test_state_command_changes_the_state_and_cancels_intake():
    conv, _, provider = conversation(ASSESSMENT)
    assert conv.send(SITUATION).asked_intake
    reply = conv.send("/state tx")
    assert conv.state.code == "TX" and not conv.intake_pending
    assert "Texas" in reply.text
    conv.send("/state California")
    assert conv.state.code == "CA"
    assert provider.calls == []


def test_state_command_with_junk_keeps_the_state():
    conv, _, _ = conversation()
    reply = conv.send("/state Narnia")
    assert conv.state.code == "GA" and "don't recognize" in reply.text


def test_uncovered_state_is_named_plainly():
    conv, _, _ = conversation(state=None)
    reply = conv.send("OH")
    assert conv.state.code == "OH" and not conv.state.covered
    assert "Ohio is not a Covered State" in reply.text
    assert "General, may differ in your state" in reply.text


def test_uncovered_state_answers_search_federal_only():
    conv, search, _ = conversation(results=[], state="Ohio")
    reply = conv.send(QUESTION)
    assert search.calls[0][1] is None
    assert reply.declined and "Ohio is not a Covered State" in reply.text


def test_new_clears_everything():
    conv, _, _ = conversation()
    conv.send(SITUATION)
    reply = conv.send("/new")
    assert conv.state is None and not conv.intake_pending
    assert STATE_QUESTION in reply.text


# --- AC20: routing per turn ---


def test_question_gets_a_direct_answer_without_intake():
    conv, search, provider = conversation(GOOD_DIRECT)
    reply = conv.send(QUESTION)
    assert not reply.asked_intake and not reply.declined
    assert reply.answer.kind == "direct"
    assert provider.calls[0]["max_tokens"] > 0 and len(search.calls) == 1


def test_question_wanting_an_assessment_gets_one_without_replies():
    conv, _, provider = conversation(ASSESSMENT)
    reply = conv.send("Is it worth suing a landlord over a deposit?")
    assert reply.answer.kind == "issue_assessment" and not reply.asked_intake
    assert "FOLLOW-UP" not in provider.calls[0]["messages"][0].content


def test_situation_starts_intake_without_the_model():
    conv, search, provider = conversation(ASSESSMENT)
    reply = conv.send(SITUATION)
    assert reply.asked_intake is True and reply.answer is None
    assert search.calls == [] and provider.calls == []
    numbered = re.findall(r"^(\d)\. ", reply.text, re.MULTILINE)
    assert 2 <= len(numbered) <= 4
    for question in INTAKE_QUESTIONS["landlord_tenant"]:
        assert question in reply.text
    assert "/skip" in reply.text


def test_unknown_practice_area_uses_the_generic_three():
    conv, _, _ = conversation()
    reply = conv.send("I signed something last week and now I regret it.")
    assert reply.asked_intake
    assert all(q in reply.text for q in GENERIC_INTAKE_QUESTIONS)
    assert len(GENERIC_INTAKE_QUESTIONS) == 3


def test_every_template_has_three_or_four_questions():
    assert set(INTAKE_QUESTIONS) == {
        "personal_injury",
        "landlord_tenant",
        "debt_consumer",
        "employment",
    }
    assert all(3 <= len(questions) <= 4 for questions in INTAKE_QUESTIONS.values())


def test_intake_replies_give_the_assessment_and_no_second_round():
    conv, search, provider = conversation(ASSESSMENT)
    conv.send(SITUATION)
    reply = conv.send("Last month. I have the lease. I am also hurt and upset.")
    assert reply.answer.kind == "issue_assessment" and not reply.asked_intake
    assert search.calls[0][0] == SITUATION
    user = provider.calls[0]["messages"][0].content
    assert "I have the lease" in user and "Questions asked:" in user
    assert not conv.intake_pending
    assert "Elements of the likely claim" in reply.text


def test_skip_gives_the_assessment_from_the_situation_alone():
    conv, search, provider = conversation(ASSESSMENT)
    conv.send(SITUATION)
    reply = conv.send("/skip")
    assert reply.answer.kind == "issue_assessment"
    assert "FOLLOW-UP" not in provider.calls[0]["messages"][0].content
    assert not conv.intake_pending


def test_skip_without_intake_says_so():
    conv, _, provider = conversation()
    assert "no follow-up questions" in conv.send("/skip").text
    assert provider.calls == []


@pytest.mark.parametrize("pending", [False, True])
def test_out_of_scope_declines_at_any_point(pending):
    conv, search, provider = conversation()
    if pending:
        conv.send(SITUATION)
    reply = conv.send("I got a speeding ticket. Can I fight it?")
    assert reply.declined and reply.answer.decline_reason == "out_of_scope"
    assert not conv.intake_pending
    assert search.calls == [] and provider.calls == []


def test_later_situation_starts_a_new_intake():
    conv, _, _ = conversation(ASSESSMENT)
    conv.send(SITUATION)
    conv.send("/skip")
    assert conv.send("My boss fired me yesterday.").asked_intake


def test_too_long_message_is_refused():
    conv, search, _ = conversation()
    reply = conv.send("x" * 1001)
    assert "1,000" in reply.text and search.calls == []


def test_unknown_command_lists_the_commands():
    conv, _, _ = conversation()
    text = conv.send("/frobnicate").text
    assert "/state" in text and "/skip" in text and "/new" in text


# --- AC22: the error boundary ---


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (LlmError("the answering model at http://x is not reachable"), "not reachable right now"),
        (RuntimeError("SECRET"), "Something went wrong"),
    ],
)
def test_provider_errors_become_fixed_declines(error, message):
    conv, _, _ = conversation(error)
    reply = conv.send(QUESTION)
    assert reply.declined and reply.answer.decline_reason == "error"
    assert message in reply.text
    assert "SECRET" not in reply.text and "http://x" not in reply.text
    assert "Traceback" not in reply.text
    assert reply.error is error
    assert "SECRET" not in repr(reply)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (QueryError("the query contains SECRET"), "can't be searched"),
        (psycopg.OperationalError("SECRET password"), "The search failed."),
        (EmbeddingSetupError("SECRET model"), "search model is not set up"),
        (ValueError("SECRET"), "Something went wrong"),
    ],
)
def test_search_errors_become_fixed_declines(error, message):
    conv, _, _ = conversation(error=error)
    reply = conv.send(QUESTION)
    assert reply.answer.decline_reason == "error" and message in reply.text
    assert "SECRET" not in reply.text


def test_nul_in_intake_replies_is_a_query_error_decline():
    conv, _, provider = conversation(ASSESSMENT)
    conv.send(SITUATION)
    reply = conv.send("bad\x00reply")
    assert "can't be searched" in reply.text and provider.calls == []


def test_error_during_intake_keeps_it_pending_for_a_retry():
    # Milestone 7 fix round 1 (UX): an error decline keeps the pending Intake, so the
    # replies can be sent again (this reverses the Milestone 6 behaviour).
    conv, _, _ = conversation(RuntimeError("boom"), ASSESSMENT)
    conv.send(SITUATION)
    assert conv.send("Last week.").answer.decline_reason == "error"
    assert conv.intake_pending
    reply = conv.send("Last week.")
    assert reply.answer.kind == "issue_assessment" and not reply.declined
    assert not conv.intake_pending


def test_send_never_raises_on_odd_input():
    conv, _, _ = conversation()
    assert conv.send(None).text


# --- AC23: R5, nothing stored or logged ---


def _code_files():
    return [*PACKAGE.glob("*.py")]


@pytest.mark.parametrize("needle", ["open(", "write_text", "write_bytes", "logging", "print("])
def test_answering_package_writes_and_logs_nothing(needle):
    found = [path.name for path in _code_files() if needle in path.read_text(encoding="utf-8")]
    assert found == []


def test_chat_writes_no_files_and_does_not_log():
    text = CHAT.read_text(encoding="utf-8")
    for needle in ("open(", "write_text", "write_bytes", "logging"):
        assert needle not in text


def test_history_lives_only_in_instance_attributes():
    conv, _, _ = conversation()
    conv.send(SITUATION)
    assert set(vars(conv)) == {"_answerer", "_state_by_command", "state", "_pending", "_hinted"}
    assert conv._state_by_command is False  # a flag set by the caller, never chat text
    assert SITUATION in repr(vars(conv)["_pending"])
    conv.send("/state Gorgia")
    # The pending hint is a state from the fixed table, never chat text.
    assert conv._hinted == jurisdiction("GA")
    conv.send("/new")
    assert conv._pending is None and conv._hinted is None


# --- AC30: the evaluation adapter ---


def test_answer_fn_direct_question():
    answerer, search, _ = make_answerer(GOOD_DIRECT)
    result = make_answer_fn(answerer)(QUESTION, "GA")
    assert search.calls[0][1] == "GA"
    assert result.cited_citations == [DEPOSIT]
    assert (result.declined, result.asked_intake) == (False, False)
    assert "Law current as of" in result.text


def test_answer_fn_skips_intake_and_scores_the_assessment():
    answerer, _, provider = make_answerer(ASSESSMENT)
    result = make_answer_fn(answerer)(SITUATION, "TX")
    assert result.asked_intake is True and result.declined is False
    assert result.cited_citations == [DEPOSIT]
    assert len(provider.calls) == 1


def test_answer_fn_out_of_scope_declines():
    answerer, _, _ = make_answerer()
    result = make_answer_fn(answerer)("How is child custody decided in a divorce?", "CA")
    assert result.declined is True and result.cited_citations == []


def test_answer_fn_uses_a_fresh_conversation_each_time():
    answerer, _, _ = make_answerer(ASSESSMENT)
    answer_fn = make_answer_fn(answerer)
    assert answer_fn(SITUATION, "GA").asked_intake
    assert answer_fn(SITUATION, "GA").asked_intake


def test_answer_fn_reraises_errors_for_the_runner():
    error = LlmError("the answering model is not reachable")
    answerer = Answerer(FakeSearchFn(), FakeProvider(error))
    with pytest.raises(LlmError):
        make_answer_fn(answerer)(QUESTION, "GA")


@pytest.mark.parametrize("text", ["x" * 1001, "/frobnicate"])
def test_other_replies_before_a_state_still_ask_for_it(text):
    conv, _, _ = conversation(state=None)
    assert conv.send(text).text.endswith(STATE_QUESTION)


# --- Milestone 7 AC10, AC11: from_state and export_state ---


def resumed(pending, state="GA", *replies):
    answerer, search, provider = make_answerer(*(replies or (ASSESSMENT,)))
    place = jurisdiction(state) if state else None
    saved = ConversationState(state=place, pending_situation=pending)
    return Conversation.from_state(answerer, saved), search, provider


def test_export_and_from_state_round_trip():
    conv, _, _ = conversation(ASSESSMENT)
    conv.send(SITUATION)
    saved = conv.export_state()
    assert saved == ConversationState(state=jurisdiction("GA"), pending_situation=SITUATION)
    again, search, provider = resumed(saved.pending_situation)
    assert again.state == conv.state and again.intake_pending
    reply = again.send("Last month; there is a lease.")
    assert reply.answer.kind == "issue_assessment"
    assert again.export_state() == ConversationState(jurisdiction("GA"), None)


def test_from_state_rebuilds_the_intake_questions_on_the_server():
    conv, _, provider = resumed(SITUATION)
    conv.send("It was in May.")
    prompt = provider.calls[0]["messages"][0].content
    for question in INTAKE_QUESTIONS["landlord_tenant"]:
        assert question in prompt


def test_from_state_matches_a_live_conversation():
    live, _, live_provider = conversation(ASSESSMENT)
    live.send(SITUATION)
    live.send("It was in May.")
    resumed_conv, _, resumed_provider = resumed(SITUATION)
    resumed_conv.send("It was in May.")
    assert live_provider.calls == resumed_provider.calls


@pytest.mark.parametrize(
    "pending",
    [
        "x" * 1001,
        "My landlord kept my deposit \x00 and more.",
        "My landlord kept my deposit \ud800 and more.",
        "How long does a landlord have to return a security deposit?",
        "I was arrested for shoplifting after my landlord kept my deposit.",
        "",
        "   ",
        None,
        42,
    ],
)
def test_bad_pending_situations_are_discarded(pending):
    conv, _, _ = resumed(pending)
    assert conv.state.code == "GA"
    assert not conv.intake_pending
    assert conv.export_state().pending_situation is None


def test_pending_situation_without_a_state_is_discarded():
    conv, _, _ = resumed(SITUATION, state=None)
    assert conv.state is None and not conv.intake_pending


def test_from_state_rebuilds_the_jurisdiction_from_its_code():
    forged = Jurisdiction(code="OH", name="Georgia", covered=True)
    answerer, _, _ = make_answerer()
    conv = Conversation.from_state(answerer, ConversationState(state=forged))
    assert conv.state == jurisdiction("OH") and conv.state.covered is False
    unknown = Jurisdiction(code="ZZ", name="Nowhere", covered=True)
    conv = Conversation.from_state(answerer, ConversationState(state=unknown))
    assert conv.state is None


def test_conversation_state_holds_only_the_state_and_the_pending_situation():
    from dataclasses import fields

    assert [f.name for f in fields(ConversationState)] == ["state", "pending_situation"]


# --- Milestone 9: common words are not state codes; the wage point is kept ---


@pytest.mark.parametrize("word", ["hi", "ok", "me", "Hi", "Ok", "Me", "ok."])
def test_common_words_do_not_set_the_state(word):
    conv, search, provider = conversation(state=None)
    reply = conv.send(word)
    assert conv.state is None
    assert STATE_QUESTION in reply.text
    assert search.calls == [] and provider.calls == []


@pytest.mark.parametrize(("then", "code"), [("Hawaii", "HI"), ("/state OK", "OK"), ("ME", "ME")])
def test_a_real_state_after_a_common_word_sets_it(then, code):
    conv, _, _ = conversation(state=None)
    conv.send("hi")
    conv.send(then)
    assert conv.state.code == code


@pytest.mark.parametrize("word", ["ok", "me"])
def test_common_words_do_not_change_a_set_state(word):
    conv, _, _ = conversation()
    conv.send(word)
    assert conv.state.code == "GA"


def test_lower_case_word_code_in_state_command_is_refused():
    conv, _, _ = conversation()
    reply = conv.send("/state ok")
    assert conv.state.code == "GA" and "don't recognize" not in reply.text


# --- Milestone 9 Amendment 1 AC14, AC15: wording ---


@pytest.mark.parametrize(
    ("word", "name", "code"),
    [
        ("ok", "Oklahoma", "OK"),
        ("me", "Maine", "ME"),
        ("Hi", "Hawaii", "HI"),
        ("oh.", "Ohio", "OH"),
    ],
)
@pytest.mark.parametrize("state", ["GA", None])
def test_word_code_in_state_command_names_the_state_and_how_to_type_it(word, name, code, state):
    conv, search, provider = conversation(state=state)
    reply = conv.send(f"/state {word}")
    step = f"{name} or {code}" if state is None else f"/state {name} or /state {code}"
    assert f"Did you mean {name}? If so, type {step} (in capitals)." in reply.text
    assert "don't recognize" not in reply.text
    assert (conv.state.code if conv.state else None) == state
    assert search.calls == [] and provider.calls == []


@pytest.mark.parametrize("word", ["hi", "ok", "me", "hello", "thanks", QUESTION])
def test_non_state_first_message_gets_a_friendly_state_question(word):
    conv, _, _ = conversation(state=None)
    reply = conv.send(word)
    assert conv.state is None and STATE_QUESTION in reply.text
    assert "recognize" not in reply.text and "Did you mean" not in reply.text
    assert not reply.text.startswith("Hello")


SHORT_PROMPT = "I need to know your state before I can help. Which state are you in?"


@pytest.mark.parametrize("text", ["hi", "ok", "hello", "hello there"])
def test_short_first_message_does_not_ask_to_ask_again(text):
    conv, _, _ = conversation(state=None)
    reply = conv.send(text)
    assert conv.state is None
    assert reply.text.startswith(SHORT_PROMPT)
    assert "ask it again" not in reply.text


@pytest.mark.parametrize("text", [QUESTION, "can I sue", "deposit?", "rent?"])
def test_question_like_first_message_asks_to_ask_again(text):
    conv, search, provider = conversation(state=None)
    reply = conv.send(text)
    assert conv.state is None
    assert reply.text == f"{SHORT_PROMPT} If you asked a question, please ask it again after that."
    assert search.calls == [] and provider.calls == []
    assert conv.export_state() == ConversationState()  # the question is not stored


@pytest.mark.parametrize(
    ("word", "name", "code"),
    [
        ("ok", "Oklahoma", "OK"),
        ("Hi", "Hawaii", "HI"),
        ("me.", "Maine", "ME"),
        ("or", "Oregon", "OR"),
    ],
)
def test_bare_word_code_before_a_state_adds_an_aside_without_setting_it(word, name, code):
    conv, search, provider = conversation(state=None)
    reply = conv.send(word)
    assert conv.state is None
    assert reply.text == f"{SHORT_PROMPT} If you meant {name}, type {name} or {code} (in capitals)."
    assert search.calls == [] and provider.calls == []


@pytest.mark.parametrize("word", ["hello", "thanks", "ga", QUESTION])
def test_non_word_code_first_message_has_no_aside(word):
    conv, _, _ = conversation(state=None)
    reply = conv.send(word)
    assert "If you meant" not in reply.text


def test_bare_word_code_after_a_state_is_set_has_no_aside():
    conv, _, _ = conversation()
    reply = conv.send("ok")
    assert conv.state.code == "GA" and "If you meant" not in reply.text


@pytest.mark.parametrize("text", ["/state ın", "ın"])
def test_unicode_look_alike_is_not_read_as_a_word_code(text):
    conv, _, _ = conversation(state=None)
    reply = conv.send(text)
    assert conv.state is None
    assert "Did you mean" not in reply.text and "If you meant" not in reply.text


@pytest.mark.parametrize(
    ("text", "name", "code"),
    [("Gorgia", "Georgia", "GA"), ("georgai", "Georgia", "GA"), ("Calfornia", "California", "CA")],
)
def test_near_miss_first_message_hints_without_setting_the_state(text, name, code):
    conv, search, provider = conversation(state=None)
    reply = conv.send(text)
    assert reply.text == f"Did you mean {name}? If so, type {name} or {code}. {SHORT_PROMPT}"
    assert conv.state is None
    reply = conv.send("yes")
    assert conv.state is None and "Did you mean" not in reply.text
    assert reply.text == f"Please type {name} or {code} to confirm. {STATE_QUESTION}"
    assert search.calls == [] and provider.calls == []


def test_near_miss_state_command_hints_without_setting_the_state():
    conv, _, _ = conversation(state=None)
    reply = conv.send("/state Gorgia")
    assert reply.text.startswith(
        "I don't recognize that as a U.S. state. Did you mean Georgia? If so, type Georgia or GA."
    )
    assert conv.state is None
    conv.send("yes")
    assert conv.state is None


def test_near_miss_state_command_after_a_state_keeps_the_state():
    conv, _, _ = conversation(state="TX")
    reply = conv.send("/state Gorgia")
    assert reply.text == (
        "I don't recognize that as a U.S. state. Did you mean Georgia? If so, type /state Georgia"
        " or /state GA. Your state is still Texas."
    )
    assert conv.state.code == "TX"


def test_word_code_gets_the_word_code_hint_not_a_near_miss_hint():
    conv, _, _ = conversation(state=None)
    assert "Did you mean" not in conv.send("ok").text
    reply = conv.send("/state ok")
    assert "(in capitals)" in reply.text and "don't recognize" not in reply.text
    assert conv.state is None


@pytest.mark.parametrize("state", ["TX", None])
@pytest.mark.parametrize(("text", "code"), [("/state GA", "GA"), ("/state Georgia", "GA")])
def test_valid_state_command_still_sets_the_state(text, code, state):
    conv, _, _ = conversation(state=state)
    conv.send(text)
    assert conv.state.code == code


def test_valid_first_message_still_sets_the_state():
    conv, _, _ = conversation(state=None)
    conv.send("Georgia")
    assert conv.state.code == "GA"


def test_unknown_state_command_before_a_state_keeps_the_unknown_wording():
    conv, _, _ = conversation(state=None)
    reply = conv.send("/state Narnia")
    assert conv.state is None and "don't recognize" in reply.text
    assert STATE_QUESTION in reply.text


# --- Milestone 12: "yes" after a hint, unchanged state, hint first ---

CONFIRM_GA = "Please type Georgia or GA to confirm."


@pytest.mark.parametrize("yes", ["yes", "Yeah", "y", "YEP", "yes.", "Yes!"])
def test_yes_after_a_near_miss_hint_asks_to_type_the_state(yes):
    conv, search, provider = conversation(state=None)
    conv.send("Gorgia")
    reply = conv.send(yes)
    assert reply.text == f"{CONFIRM_GA} {STATE_QUESTION}"
    assert conv.state is None
    assert search.calls == [] and provider.calls == []


def test_the_hint_lasts_for_one_message_only():
    conv, _, _ = conversation(state=None)
    conv.send("Gorgia")
    conv.send("yes")
    reply = conv.send("yes")
    assert "to confirm" not in reply.text and STATE_QUESTION in reply.text
    conv.send("Gorgia")
    conv.send("hello")
    assert "to confirm" not in conv.send("yes").text
    assert conv.state is None


def test_yes_without_a_hint_is_unchanged():
    conv, _, _ = conversation(state=None)
    assert "to confirm" not in conv.send("yes").text


@pytest.mark.parametrize("text", ["yes please", "no", "yess"])
def test_only_a_bare_yes_gets_the_confirm_reply(text):
    conv, _, _ = conversation(state=None)
    conv.send("Gorgia")
    assert "to confirm" not in conv.send(text).text


def test_yes_after_a_word_code_hint_asks_to_type_the_state():
    conv, _, _ = conversation(state=None)
    conv.send("/state ok")
    reply = conv.send("yes")
    assert reply.text.startswith("Please type Oklahoma or OK to confirm.")
    assert conv.state is None


def test_new_clears_the_hint():
    conv, _, _ = conversation(state=None)
    conv.send("Gorgia")
    conv.send("/new")
    assert "to confirm" not in conv.send("yes").text


def test_a_state_change_clears_the_hint():
    conv, _, _ = conversation(state=None)
    conv.send("Gorgia")
    conv.send("Georgia")
    assert conv.state.code == "GA"
    assert "to confirm" not in conv.send("yes").text


def test_yes_after_a_failed_state_command_with_a_state_does_not_ask_the_answerer():
    conv, search, provider = conversation()
    conv.send("/state Calfornia")
    reply = conv.send("yes")
    assert reply.text == "Please type /state California or /state CA to confirm."
    assert conv.state.code == "GA"
    assert search.calls == [] and provider.calls == []


def test_following_the_confirm_step_with_a_state_changes_the_state():
    conv, search, provider = conversation()
    conv.send("/state Calfornia")
    assert "/state California" in conv.send("yes").text
    conv.send("/state California")
    assert conv.state.code == "CA"
    assert search.calls == [] and provider.calls == []


def test_yes_after_a_word_code_hint_with_a_state_names_the_command():
    conv, _, _ = conversation()
    conv.send("/state ok")
    assert conv.send("yes").text == "Please type /state Oklahoma or /state OK to confirm."
    assert conv.state.code == "GA"


def test_failed_state_command_with_a_state_says_it_is_unchanged():
    conv, _, _ = conversation()
    reply = conv.send("/state Calfornia")
    assert reply.text == (
        "I don't recognize that as a U.S. state. Did you mean California? If so, type "
        "/state California or /state CA. Your state is still Georgia."
    )
    assert conv.state.code == "GA" and STATE_QUESTION not in reply.text


def test_unknown_state_command_with_a_state_says_it_is_unchanged():
    conv, _, _ = conversation()
    reply = conv.send("/state xyzzy")
    assert reply.text == "I don't recognize that as a U.S. state. Your state is still Georgia."
    assert conv.state.code == "GA"


def test_word_code_state_command_with_a_state_says_it_is_unchanged():
    conv, _, _ = conversation()
    reply = conv.send("/state ok")
    assert reply.text == (
        "Did you mean Oklahoma? If so, type /state Oklahoma or /state OK (in capitals). "
        "Your state is still Georgia."
    )
    assert conv.state.code == "GA"


def test_near_miss_free_text_leads_with_the_hint():
    conv, _, _ = conversation(state=None)
    assert conv.send("Gorgia").text.startswith("Did you mean Georgia?")
    reply = conv.send("Gorgia?")
    assert reply.text == (
        "Did you mean Georgia? If so, type Georgia or GA. I need to know your state before I "
        "can help. Which state are you in?"
    )
    assert "ask it again" not in reply.text


# --- Milestone 13: Milestone 12 follow-ups ---

STATE_CURRENT_GA = (
    "Your state is still Georgia. To change it, type /state and the state name or code."
)


@pytest.mark.parametrize("command", ["/state", "/state   ", "/STATE"])
def test_bare_state_command_with_a_state_names_the_current_state(command):
    conv, search, provider = conversation(direct_reply(point("The landlord has one month.", "S1")))
    reply = conv.send(command)
    assert reply.text == STATE_CURRENT_GA
    assert STATE_QUESTION not in reply.text
    assert conv.state.code == "GA"
    assert search.calls == [] and provider.calls == []
    # No "waiting for a state" mode and no hint: the next text goes to the answerer.
    conv.send(QUESTION)
    assert search.calls[0][0] == QUESTION
    assert "to confirm" not in conv.send("yes").text


def test_bare_state_command_keeps_a_pending_intake():
    conv, search, provider = conversation(ASSESSMENT)
    conv.send(SITUATION)
    assert conv.send("/state").text == STATE_CURRENT_GA
    assert conv.intake_pending and search.calls == [] and provider.calls == []
    reply = conv.send("Last month. I have the lease.")
    assert reply.answer.kind == "issue_assessment"
    assert search.calls[0][0] == SITUATION


def test_bare_state_command_without_a_state_asks_for_it():
    conv, _, _ = conversation(state=None)
    assert conv.send("/state").text == STATE_QUESTION
    assert conv.state is None


def test_in_georgia_free_text_hints_without_setting_the_state():
    conv, search, provider = conversation(state=None)
    reply = conv.send("In Georgia?")
    assert reply.text.startswith("Did you mean Georgia?")
    assert conv.state is None
    assert search.calls == [] and provider.calls == []


def _intake_with_state():
    conv, search, provider = conversation(ASSESSMENT)
    conv.send(SITUATION)
    assert conv.intake_pending
    return conv, search, provider


def test_yes_right_after_a_state_hint_with_an_intake_is_the_confirm_step():
    conv, search, provider = _intake_with_state()
    conv.send("/state Calfornia")
    reply = conv.send("yes")
    assert reply.text == "Please type /state California or /state CA to confirm."
    assert search.calls == [] and provider.calls == []
    assert conv.intake_pending and conv.state.code == "GA"


def test_second_yes_after_the_confirm_step_goes_to_the_intake():
    conv, search, provider = _intake_with_state()
    conv.send("/state Calfornia")
    conv.send("yes")
    reply = conv.send("yes")
    assert reply.answer.kind == "issue_assessment"
    assert search.calls[0][0] == SITUATION
    assert not conv.intake_pending


def test_yes_without_a_hint_with_an_intake_goes_to_the_intake():
    conv, search, _ = _intake_with_state()
    reply = conv.send("yes")
    assert reply.answer.kind == "issue_assessment"
    assert search.calls[0][0] == SITUATION


def test_yes_after_another_message_following_a_hint_goes_to_the_intake():
    conv, search, provider = _intake_with_state()
    conv.send("/state Calfornia")
    conv.send("/state")  # any other message ends the hint
    assert conv.intake_pending and provider.calls == []
    reply = conv.send("yes")
    assert reply.answer.kind == "issue_assessment"
    assert search.calls[0][0] == SITUATION


def _by_command():
    answerer, _, _ = make_answerer()
    return Conversation(answerer, state_by_command=True)


def test_state_by_command_hints_name_the_command_before_a_state():
    conv = _by_command()
    reply = conv.send("/state Gorgia")
    assert "Did you mean Georgia? If so, type /state Georgia or /state GA." in reply.text
    assert STATE_QUESTION in reply.text and conv.state is None
    reply = conv.send("/state ok")
    assert "type /state Oklahoma or /state OK (in capitals)." in reply.text
    assert conv.send("yes").text.startswith("Please type /state Oklahoma or /state OK")
    assert conv.state is None


def test_from_state_passes_state_by_command():
    answerer, _, _ = make_answerer()
    conv = Conversation.from_state(answerer, ConversationState(), state_by_command=True)
    assert "type /state Georgia or /state GA." in conv.send("/state Gorgia").text


def test_terminal_chat_hints_stay_bare_before_a_state():
    conv, _, _ = conversation(state=None)
    assert "type Georgia or GA." in conv.send("/state Gorgia").text


WAGE = "O.C.G.A. § 34-4-3"
WAGE_URL = "https://archive.org/details/gov.ga.ocga.2022/34-4-3"
WAGE_TEXT = (
    "Every employer shall pay to each of his employees wages at a rate of not less than $5.15 "
    "per hour for employment in this state."
)
WAGE_POINT = "The minimum wage is $5.15 an hour."


def test_wage_question_keeps_the_wage_point_end_to_end():
    results = [search_result(1, WAGE, source_url=WAGE_URL, text=WAGE_TEXT, title="Minimum wage")]
    conv, search, _ = conversation(direct_reply(point(WAGE_POINT, "S1")), results=results)
    reply = conv.send("What is the minimum wage in Georgia? Is it $5.15 an hour?")
    assert not reply.declined and reply.answer.kind == "direct"
    assert reply.answer.dropped_points == 0
    assert WAGE_POINT in reply.text
    assert [(c.citation, c.source_url) for c in reply.answer.citations] == [(WAGE, WAGE_URL)]
    assert f"{WAGE}, {WAGE_URL}" in reply.text
    assert len(search.calls) == 1
