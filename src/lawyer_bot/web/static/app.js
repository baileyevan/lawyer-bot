// Lawyer Bot chat page. Conversation state lives only in the variables below and is lost
// on reload (brief R5). The DOM is built with createElement and textContent only, so no
// text from the server or the user is ever read as HTML.
"use strict";

(function () {
  const MAX_MESSAGE_CHARS = 1000;
  const CHOOSE_STATE_TEXT = "Choose your state from the list first.";
  const ANSWERING_TEXT = "Answering… this can take up to a minute.";
  const NEW_TAB_TEXT = " (opens in a new tab)";
  // What stops working when a health check fails, in plain words.
  const HEALTH_EFFECTS = {
    database: "search the law",
    search_model: "search the law",
    answering_model: "write answers",
  };
  const STATUS_TEXTS = {
    403: "The request was refused. Reload the page and try again.",
    413: "That message is too long. Please shorten it.",
    415: "The message could not be sent. Reload the page and try again.",
    422: "The message could not be sent. Please shorten it or remove unusual characters.",
    429: "Too many messages. Please wait a minute and try again.",
    503: "The server is busy. Please try again in a moment.",
  };
  const TOO_LONG_TEXT = "That message is longer than 1,000 characters. Please shorten it.";
  const DEFAULT_ERROR_TEXT = "Something went wrong on the server. Please try again.";
  const NETWORK_ERROR_TEXT = "The server could not be reached. Check that it is running.";

  // The conversation: the chosen state and the situation whose follow-up questions are open.
  let currentState = null;
  let pendingSituation = null;
  let busy = false;

  let log, form, textarea, sendButton, skipButton, select, useStateButton, newButton;
  let statusLine, banner, stateHint, counter;

  function safeHref(url) {
    if (typeof url !== "string" || url === "") {
      return null;
    }
    try {
      const parsed = new URL(url);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch (error) {
      return null;
    }
    return null;
  }

  function withCommas(number) {
    return String(number).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function scrollToEnd() {
    log.scrollTop = log.scrollHeight;
  }

  // Show the start of a new reply, so a long answer is read from its first line.
  function scrollToStart(entry) {
    log.scrollTop = entry.offsetTop;
  }

  function addEntry(role, label) {
    const entry = document.createElement("div");
    entry.className = "message " + role;
    const who = document.createElement("p");
    who.className = "who";
    who.textContent = label;
    entry.appendChild(who);
    log.appendChild(entry);
    return entry;
  }

  function addText(entry, text) {
    const body = document.createElement("p");
    body.className = "text";
    body.textContent = text;
    entry.appendChild(body);
  }

  function sourceLabel(citation) {
    let label = citation.citation;
    if (citation.kind === "opinion" && citation.case_name) {
      label = citation.case_name + ", " + citation.citation;
    }
    return label;
  }

  function addSources(entry, citations) {
    const heading = document.createElement("h2");
    heading.className = "sources-heading";
    heading.textContent = "Sources";
    entry.appendChild(heading);
    const list = document.createElement("ul");
    list.className = "sources";
    for (const citation of citations) {
      const item = document.createElement("li");
      const href = safeHref(citation.source_url);
      const label = sourceLabel(citation);
      if (href !== null) {
        const link = document.createElement("a");
        link.href = href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = label;
        const newTab = document.createElement("span");
        newTab.className = "visually-hidden";
        newTab.textContent = NEW_TAB_TEXT;
        link.appendChild(newTab);
        item.appendChild(link);
      } else {
        const text = document.createElement("span");
        text.textContent = label;
        item.appendChild(text);
      }
      const date = document.createElement("span");
      date.className = "as-of";
      date.textContent = " (law current as of " + citation.as_of_date + ")";
      item.appendChild(date);
      list.appendChild(item);
    }
    entry.appendChild(list);
  }

  function showUser(text) {
    addText(addEntry("user", "You"), text);
    scrollToEnd();
  }

  function showReply(reply) {
    const entry = addEntry("bot " + reply.type, "Lawyer Bot");
    addText(entry, reply.text);
    const answer = reply.answer;
    if (answer && !answer.declined && Array.isArray(answer.citations) && answer.citations.length) {
      addSources(entry, answer.citations);
    }
    scrollToStart(entry);
  }

  function showProblem(text) {
    const entry = addEntry("bot problem", "Lawyer Bot");
    addText(entry, text);
    scrollToStart(entry);
  }

  function selectedLabel() {
    const option = select.options[select.selectedIndex];
    return option ? option.textContent : "";
  }

  // The picker only changes the state when the user confirms with "Use this state" (or
  // Enter), because arrow keys in a closed select fire "change" on some systems.
  function stateIsUnconfirmed() {
    return select.value !== "" && (currentState === null || select.value !== currentState.code);
  }

  function updateStateHint() {
    let text = "";
    if (stateIsUnconfirmed()) {
      text = currentState === null
        ? "Press “Use this state” to start with " + selectedLabel() + "."
        : "Press “Use this state” to switch to " + selectedLabel() + ".";
    }
    stateHint.textContent = text;
  }

  function updateCounter() {
    const length = textarea.value.length;
    let text = withCommas(length) + " / 1,000 characters";
    if (length > MAX_MESSAGE_CHARS) {
      text += ", too long";
    }
    counter.textContent = text;
    counter.classList.toggle("over", length > MAX_MESSAGE_CHARS);
  }

  function updateControls() {
    const ready = currentState !== null;
    textarea.disabled = !ready || busy;
    sendButton.disabled = !ready || busy;
    useStateButton.disabled = busy || !stateIsUnconfirmed();
    newButton.disabled = busy;
    skipButton.hidden = pendingSituation === null;
    skipButton.disabled = busy;
    updateStateHint();
  }

  function setBusy(value) {
    busy = value;
    statusLine.textContent = value ? ANSWERING_TEXT : "";
    updateControls();
  }

  function syncSelect() {
    select.value = currentState === null ? "" : currentState.code;
  }

  function applyResponse(data) {
    const before = currentState === null ? null : currentState.code;
    currentState = data.state || null;
    pendingSituation = typeof data.pending_situation === "string" ? data.pending_situation : null;
    // Move the list only when the state changed, so a choice made while waiting is kept.
    if ((currentState === null ? null : currentState.code) !== before) {
      syncSelect();
    }
    showReply(data.reply);
  }

  async function post(message) {
    const body = JSON.stringify({
      state: currentState === null ? null : currentState.code,
      pending_situation: pendingSituation,
      message: message,
    });
    let response;
    try {
      response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body,
        cache: "no-store",
        credentials: "same-origin",
      });
    } catch (error) {
      return { ok: false, text: NETWORK_ERROR_TEXT };
    }
    if (!response.ok) {
      return { ok: false, text: STATUS_TEXTS[response.status] || DEFAULT_ERROR_TEXT };
    }
    try {
      return { ok: true, data: await response.json() };
    } catch (error) {
      return { ok: false, text: DEFAULT_ERROR_TEXT };
    }
  }

  // Sends one message. Returns "ok", "error" (the reply is an error decline, such as an
  // unreachable answering model) or "failed" (no reply).
  async function send(message, shown) {
    if (busy) {
      return "failed";
    }
    showUser(shown);
    setBusy(true);
    let result;
    try {
      result = await post(message);
    } finally {
      setBusy(false);
    }
    if (!result.ok) {
      showProblem(result.text);
      updateControls();
      return "failed";
    }
    applyResponse(result.data);
    updateControls();
    const answer = result.data.reply.answer;
    return answer && answer.decline_reason === "error" ? "error" : "ok";
  }

  async function confirmState() {
    if (busy || !stateIsUnconfirmed()) {
      return;
    }
    const code = select.value;
    const outcome = await send("/state " + code, "State: " + selectedLabel());
    if (outcome !== "failed" && currentState !== null && currentState.code === code) {
      textarea.focus();
    } else {
      select.focus(); // the choice is kept in the list, so it can be confirmed again
      updateControls();
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (busy) {
      return;
    }
    if (currentState === null) {
      showProblem(CHOOSE_STATE_TEXT);
      select.focus();
      return;
    }
    const text = textarea.value;
    if (text.length > MAX_MESSAGE_CHARS) {
      showProblem(TOO_LONG_TEXT);
      textarea.focus();
      return;
    }
    textarea.value = "";
    updateCounter();
    const outcome = await send(text, text.trim() === "" ? "(empty message)" : text);
    if (outcome !== "ok" && textarea.value === "") {
      textarea.value = text; // keep what was typed, so it can be sent again
      updateCounter();
    }
    if (!textarea.disabled) {
      textarea.focus();
    }
  }

  function onKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  }

  function onSelectKeyDown(event) {
    if (event.key === "Enter") {
      event.preventDefault();
      confirmState();
    }
  }

  async function onSkip() {
    await send("/skip", "Skip the follow-up questions");
    if (!textarea.disabled) {
      textarea.focus();
    }
  }

  function clearLog() {
    while (log.firstChild) {
      log.removeChild(log.firstChild);
    }
  }

  function onNewConversation() {
    if (busy) {
      return;
    }
    currentState = null;
    pendingSituation = null;
    clearLog();
    const hint = document.createElement("p");
    hint.className = "log-hint";
    hint.textContent = "Started a new conversation. Choose your state above to start.";
    log.appendChild(hint);
    textarea.value = "";
    updateCounter();
    syncSelect();
    updateControls();
    select.focus();
  }

  async function checkHealth() {
    let report = null;
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      report = await response.json();
    } catch (error) {
      report = null;
    }
    let text = "";
    if (report === null || typeof report !== "object" || !report.checks) {
      text = "The bot's status could not be checked, so answers may fail.";
    } else if (report.status !== "ok") {
      const effects = [];
      for (const name of Object.keys(HEALTH_EFFECTS)) {
        const effect = HEALTH_EFFECTS[name];
        if (report.checks[name] !== "ok" && effects.indexOf(effect) === -1) {
          effects.push(effect);
        }
      }
      if (effects.length) {
        text = "Right now the bot can't " + effects.join(" or ") +
          ", so questions will get an error reply. Please try again in a few minutes.";
      }
    }
    banner.textContent = text;
    banner.hidden = text === "";
  }

  function init() {
    log = document.getElementById("chat-log");
    form = document.getElementById("chat-form");
    textarea = document.getElementById("message");
    sendButton = document.getElementById("send");
    skipButton = document.getElementById("skip");
    select = document.getElementById("state-select");
    useStateButton = document.getElementById("use-state");
    newButton = document.getElementById("new-conversation");
    statusLine = document.getElementById("status");
    banner = document.getElementById("health-banner");
    stateHint = document.getElementById("state-hint");
    counter = document.getElementById("message-count");

    form.addEventListener("submit", onSubmit);
    textarea.addEventListener("keydown", onKeyDown);
    textarea.addEventListener("input", updateCounter);
    select.addEventListener("change", updateControls);
    select.addEventListener("keydown", onSelectKeyDown);
    useStateButton.addEventListener("click", confirmState);
    skipButton.addEventListener("click", onSkip);
    newButton.addEventListener("click", onNewConversation);
    select.value = "";
    updateCounter();
    updateControls();
    checkHealth();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
