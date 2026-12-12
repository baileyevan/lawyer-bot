"""Milestone 7 AC16-AC20, AC24, AC36: the page, its disclaimers, the client script and CSS."""

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from fixtures.web import make_web
from lawyer_bot.answering.states import STATE_NAMES
from lawyer_bot.retrieval import COVERED_STATES
from lawyer_bot.web import page as page_module
from lawyer_bot.web.page import (
    DISCLAIMER_INFO,
    DISCLAIMER_PRIVACY,
    DISCLAIMER_REVERSAL,
    render_page,
    state_options,
)

STATIC = Path(__file__).resolve().parents[1] / "src" / "lawyer_bot" / "web" / "static"
APP_JS = (STATIC / "app.js").read_text(encoding="utf-8")
STYLE = (STATIC / "style.css").read_text(encoding="utf-8")


class Tree(HTMLParser):
    """Records each element with its attributes, its ancestors and the text inside it."""

    VOID = {"meta", "link", "input", "br", "img", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict]] = []
        self.elements: list[tuple[str, dict, list[tuple[str, dict]]]] = []
        self.texts: list[tuple[str, list[tuple[str, dict]]]] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.elements.append((tag, attributes, list(self.stack)))
        if tag not in self.VOID:
            self.stack.append((tag, attributes))

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data):
        if data.strip():
            self.texts.append((data, list(self.stack)))

    def find(self, tag, **attrs):
        return [
            (a, anc)
            for t, a, anc in self.elements
            if t == tag and all(a.get(k) == v for k, v in attrs.items())
        ]


@pytest.fixture(scope="module")
def page() -> str:
    response = make_web().client.get("/")
    assert response.status_code == 200
    return response.text


@pytest.fixture(scope="module")
def tree(page) -> Tree:
    parser = Tree()
    parser.feed(page)
    return parser


def function_body(name: str) -> str:
    start = APP_JS.index(f"function {name}(")
    return APP_JS[start : APP_JS.index("\n  }\n", start)]


def text_ancestors(tree: Tree, needle: str):
    found = [anc for text, anc in tree.texts if needle in " ".join(text.split())]
    assert found, needle
    return found[0]


# --- AC16: the disclaimers ---


@pytest.mark.parametrize("needle", [DISCLAIMER_INFO, DISCLAIMER_REVERSAL, DISCLAIMER_PRIVACY])
def test_disclaimers_are_server_rendered_outside_the_log(tree, needle):
    ancestors = text_ancestors(tree, needle)
    ids = {a.get("id") for _, a in ancestors}
    classes = " ".join(a.get("class", "") for _, a in ancestors)
    assert "chat-log" not in ids and "chat-log" not in classes
    assert any(tag == "header" for tag, _ in ancestors)
    assert not any("hidden" in a for _, a in ancestors)
    # Not dismissible: no button sits in the notices.
    assert not [
        t for t, _, anc in tree.elements if t == "button" and any(a == "header" for a, _ in anc)
    ]


def test_disclaimer_wording():
    assert DISCLAIMER_INFO == "This is Legal Information, not Legal Advice."
    assert "not checked for later reversal or overruling" in DISCLAIMER_REVERSAL
    assert "Opinions" in DISCLAIMER_REVERSAL
    assert "names, account numbers or other personal details" in DISCLAIMER_PRIVACY
    assert "Nothing is saved" in DISCLAIMER_PRIVACY


def css_block(selector: str, css: str = STYLE) -> str:
    return re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css).group(1)


def test_page_is_a_fixed_shell_so_the_notices_never_scroll_away():
    # Fix round 1 (UI): the page never scrolls; only the area below the header does.
    # Checked in headless Chrome: header top stays 0 at 320x568 and 568x320 with a long
    # conversation scrolled to the end.
    body = css_block("\n\nbody")
    assert "height: 100vh;" in body and "height: 100dvh;" in body
    assert body.index("100vh") < body.index("100dvh")  # 100vh is the fallback
    assert "overflow: hidden" in body
    header = css_block(".site-header")
    assert "flex: none" in header
    chat = css_block("\n.chat")
    assert "min-height: 0" in chat and "overflow-y: auto" in chat
    log = css_block(".chat-log")
    assert "overflow-y: auto" in log


def test_header_and_chat_share_one_gutter():
    # Milestone 10 AC12: one --gutter variable, 1rem by default and 0.75rem on small screens.
    assert "--gutter: 1rem;" in css_block(":root")
    start = STYLE.index("@media (max-width: 600px), (max-height: 500px) {")
    small = STYLE[start : STYLE.index("\n}\n", start)]
    assert "--gutter: 0.75rem;" in css_block(":root", small)
    assert css_block("\n.site-header-inner").strip().endswith("padding: 0 var(--gutter);")
    assert "padding: 0.75rem var(--gutter) 1rem;" in css_block("\n.chat")
    assert "padding: 0.5rem var(--gutter) 0.75rem;" in css_block(".chat", small)
    for block in re.findall(r"\.(?:site-header-inner|chat)\s*\{([^}]*)\}", STYLE):
        assert "0 0.75rem" not in block and "0 1rem" not in block


# --- AC17: the state picker ---


def test_state_picker_lists_51_states_covered_first(tree):
    selects = tree.find("select", id="state-select")
    assert len(selects) == 1
    assert tree.find("label", **{"for": "state-select"})
    options = [a for t, a, anc in tree.elements if t == "option" and a.get("value")]
    assert len(options) == 51
    values = [a["value"] for a in options]
    assert sorted(values) == sorted(STATE_NAMES)
    assert values[: len(COVERED_STATES)] == list(COVERED_STATES)


def test_covered_states_are_marked(page):
    for code in COVERED_STATES:
        assert f'<option value="{code}">{STATE_NAMES[code]} (covered)</option>' in page
    assert "Ohio (covered)" not in page


def test_option_values_and_text_are_escaped(monkeypatch):
    monkeypatch.setitem(STATE_NAMES, "ZZ", '<script>x</script> & "q"')
    options = state_options()
    assert "<script>x</script>" not in options
    assert html.escape('<script>x</script> & "q"') in options


def test_message_box_is_disabled_until_a_state_is_chosen(tree):
    ((attrs, _),) = tree.find("textarea", id="message")
    assert "disabled" in attrs
    ((send, _),) = tree.find("button", id="send")
    assert "disabled" in send
    assert "textarea.disabled = !ready || busy" in APP_JS


# --- AC18, AC19, AC20: the client script ---


@pytest.mark.parametrize(
    "pattern",
    [
        r"innerHTML",
        r"outerHTML",
        r"insertAdjacentHTML",
        r"document\.write",
        r"\beval\s*\(",
        r"new\s+Function",
        r"\bFunction\s*\(",
        r"localStorage",
        r"sessionStorage",
        r"indexedDB",
        r"document\.cookie",
        r"setTimeout\s*\(\s*[\"']",
        r"\.setAttribute\s*\(\s*[\"']on",
        r"https?://",
    ],
)
def test_app_js_avoids_unsafe_apis(pattern):
    assert not re.search(pattern, APP_JS), pattern


def test_app_js_renders_text_and_safe_links():
    assert "textContent" in APP_JS
    assert 'link.rel = "noopener noreferrer"' in APP_JS
    assert 'link.target = "_blank"' in APP_JS
    assert 'parsed.protocol === "http:" || parsed.protocol === "https:"' in APP_JS
    assert "safeHref(citation.source_url)" in APP_JS
    assert "!answer.declined" in APP_JS
    assert '"Sources"' in APP_JS


def test_answer_text_keeps_line_breaks_as_plain_text():
    block = re.search(r"\.message \.text\s*\{([^}]*)\}", STYLE).group(1)
    assert "white-space: pre-wrap" in block


def test_state_lives_in_variables_and_new_conversation_clears_it():
    assert "let currentState = null;" in APP_JS
    assert "let pendingSituation = null;" in APP_JS
    new_handler = APP_JS[APP_JS.index("function onNewConversation") :]
    new_handler = new_handler[: new_handler.index("\n  }\n")]
    assert "currentState = null;" in new_handler and "pendingSituation = null;" in new_handler
    assert "fetch(" not in new_handler  # client-side only


def test_chat_content_is_posted_never_put_in_a_url():
    assert re.search(r'fetch\("/api/chat", \{\s*method: "POST"', APP_JS)
    assert "URLSearchParams" not in APP_JS and "?message" not in APP_JS


def test_the_picker_sends_a_state_command_only_when_confirmed(tree):
    # Fix round 1 (UX, WCAG 3.2.2): "change" only updates the controls; the state is sent
    # by the "Use this state" button or Enter in the list.
    assert 'send("/state " + code' in APP_JS
    assert 'select.addEventListener("change", updateControls);' in APP_JS
    assert 'useStateButton.addEventListener("click", confirmState);' in APP_JS
    assert 'select.addEventListener("keydown", onSelectKeyDown);' in APP_JS
    on_key = function_body("onSelectKeyDown")
    assert 'event.key === "Enter"' in on_key and "confirmState()" in on_key
    ((button, _),) = tree.find("button", id="use-state")
    assert "disabled" in button and button.get("type") == "button"
    assert button.get("class") == "secondary"  # Milestone 8 AC27
    assert tree.find("p", id="state-hint")
    assert "select.disabled" not in APP_JS  # the list stays usable and keeps focus


def test_focus_moves_to_the_message_box_only_after_a_confirmed_state():
    confirm = function_body("confirmState")
    assert "currentState.code === code" in confirm
    assert confirm.index("textarea.focus()") < confirm.index("select.focus()")
    assert "focus()" not in function_body("updateControls")


# --- AC24: no inline code, no external URLs ---


def test_page_has_no_inline_script_style_or_handlers(page, tree):
    for attrs, _ in tree.find("script"):
        assert attrs.get("src", "").startswith("/static/")
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", page)
    assert "<style" not in page
    assert not re.search(r"\sstyle\s*=", page)
    assert not re.search(r"\son[a-z]+\s*=", page, re.IGNORECASE)


def test_page_has_no_external_urls(page):
    assert not re.search(r"(?:https?:)?//", page)
    assert not re.search(r"https?://|//", STYLE.replace("/*", "").replace("*/", ""))


def test_page_template_is_filled_completely():
    assert "${" not in render_page()


def test_static_files_are_inside_the_package():
    assert page_module.static_text("app.js") == APP_JS


# --- AC36: accessibility and layout ---


def test_document_basics(page, tree):
    assert tree.find("html", lang="en")
    assert tree.find("meta", name="viewport")
    assert tree.find("label", **{"for": "message"})
    ((log, _),) = tree.find("div", id="chat-log")
    assert log.get("role") == "log" and log.get("aria-live") == "polite"
    ((banner, _),) = tree.find("div", id="health-banner")
    assert banner.get("role") == "alert"
    ((status, _),) = tree.find("p", id="status")
    assert status.get("role") == "status"


def test_controls_are_native(tree):
    ids = {a.get("id") for t, a, _ in tree.elements if t == "button"}
    assert {"send", "skip", "new-conversation"} <= ids
    assert not [a for _, a, _ in tree.elements if "tabindex" in a and a["tabindex"] not in ("0",)]


def test_keyboard_and_focus_behaviour():
    assert 'event.key === "Enter" && !event.shiftKey' in APP_JS
    assert "form.requestSubmit()" in APP_JS
    assert "textarea.focus()" in APP_JS
    assert 'statusLine.textContent = value ? ANSWERING_TEXT : ""' in APP_JS
    assert '"Answering… this can take up to a minute."' in APP_JS
    assert "sendButton.disabled = !ready || busy" in APP_JS
    assert ":focus-visible" in STYLE and "outline: 3px solid" in STYLE


def test_health_banner_uses_fixed_plain_wording():
    assert 'fetch("/api/health"' in APP_JS
    assert '"Right now the bot can\'t "' in APP_JS
    assert '"search the law"' in APP_JS and '"write answers"' in APP_JS
    assert "Corpus" not in APP_JS and "search model" not in APP_JS
    assert "banner.textContent = text" in APP_JS


def _luminance(colour: str) -> float:
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_listed_colour_pairs_meet_4_5_to_1():
    pairs = re.findall(r"(#[0-9a-f]{6}) on (#[0-9a-f]{6})", STYLE)
    assert len(pairs) >= 8
    for text, background in pairs:
        high, low = sorted((_luminance(text), _luminance(background)), reverse=True)
        assert (high + 0.05) / (low + 0.05) >= 4.5, (text, background)


def test_mobile_layout_is_single_column():
    media = STYLE[STYLE.index("@media (max-width: 600px) {") :]
    assert "flex: 1 1 100%" in media  # label and picker each take a full row
    assert "width: 100%" in media
    assert "margin-left: 0" in media
    assert "overflow-wrap: anywhere" in STYLE


# --- Milestone 7 fix round 1 ---


def test_small_screens_get_short_notices_with_the_full_text_in_details(page, tree):
    assert tree.find("div", **{"class": "notices-full"})
    assert tree.find("div", **{"class": "notices-short"})
    assert tree.find("details") and tree.find("summary")
    short = page[page.index('class="notices-short"') :]
    short = short[: short.index("</details>")]
    assert f"<strong>{DISCLAIMER_INFO}</strong>" in short
    assert html.escape(page_module.SHORT_REVERSAL) in short
    assert html.escape(page_module.SHORT_PRIVACY) in short
    details = short[short.index("<details>") :]
    for text in (DISCLAIMER_REVERSAL, DISCLAIMER_PRIVACY, page_module.DISCLAIMER_INFO_DETAIL):
        assert html.escape(text) in details
    small = STYLE[STYLE.index("@media (max-width: 600px), (max-height: 500px)") :]
    small = small[: small.index("\n}\n")]
    assert ".notices-full {\n    display: none;" in small
    assert ".notices-short {\n    display: block;" in small
    assert "display: none" in css_block(".notices-short")
    assert "max-height: 30vh" in css_block(".notices-more")
    assert "@media (max-height: 500px) {" in STYLE


def test_message_box_has_no_maxlength_and_a_live_counter(tree):
    ((textarea, _),) = tree.find("textarea", id="message")
    assert "maxlength" not in textarea
    assert textarea["aria-describedby"].split() == ["message-hint", "message-count"]
    ((count, _),) = tree.find("p", id="message-count")
    assert count is not None
    assert 'textarea.addEventListener("input", updateCounter);' in APP_JS
    assert '" / 1,000 characters"' in APP_JS
    assert "text.length > MAX_MESSAGE_CHARS" in APP_JS  # the JS check stays


def test_status_region_is_hidden_visually_not_removed():
    assert ".status:empty {\n  display: none" not in STYLE
    block = re.search(
        r"\.visually-hidden,\s*\.status:empty,\s*\.hint:empty\s*\{([^}]*)\}", STYLE
    ).group(1)
    assert "position: absolute" in block and "clip: rect(0 0 0 0)" in block
    assert "display: none" not in block


def test_new_conversation_is_disabled_while_busy():
    assert "newButton.disabled = busy;" in function_body("updateControls")


def test_source_links_say_they_open_in_a_new_tab():
    assert 'const NEW_TAB_TEXT = " (opens in a new tab)";' in APP_JS
    sources = function_body("addSources")
    assert 'newTab.className = "visually-hidden"' in sources
    assert "link.appendChild(newTab)" in sources


def test_replies_scroll_to_their_start():
    assert "scrollToStart(entry)" in function_body("showReply")
    assert "log.scrollTop = entry.offsetTop" in APP_JS
    assert "position: relative" in css_block(".chat-log")


def test_typed_text_is_restored_after_an_error_reply():
    submit = function_body("onSubmit")
    assert 'outcome !== "ok"' in submit and "textarea.value = text" in submit
    assert 'answer.decline_reason === "error" ? "error" : "ok"' in APP_JS


def test_failed_first_state_choice_returns_focus_to_the_list():
    assert "select.focus()" in function_body("confirmState")


def test_light_colour_scheme_variables_and_interaction_states():
    root = css_block(":root")
    assert "color-scheme: light" in root
    assert root.count("--") >= 10
    for selector in (
        "button:hover",
        "button:active",
        "button.secondary:hover",
        "button.secondary:active",
        ".sources a:visited",
    ):
        assert css_block(selector), selector
    assert 'name="color-scheme" content="light"' in render_page()


# --- Milestone 8 AC23, AC24, AC26: web page follow-ups ---


def test_short_privacy_notice_names_names_and_account_numbers(page):
    assert "names or account numbers" in page_module.SHORT_PRIVACY
    assert html.escape(page_module.SHORT_PRIVACY) in page


def test_empty_state_hint_stays_in_the_accessibility_tree(tree):
    assert not re.search(r"\.hint:empty\s*\{[^}]*display:\s*none", STYLE)
    block = re.search(
        r"\n\.visually-hidden,\s*\.status:empty,\s*\.hint:empty\s*\{([^}]*)\}", STYLE
    ).group(1)
    assert "position: absolute" in block and "clip: rect(0 0 0 0)" in block
    ((hint, _),) = tree.find("p", id="state-hint")
    assert hint["class"] == "hint" and hint["aria-live"] == "polite"


def test_header_content_lines_up_with_the_chat_column(tree):
    ((_, ancestors),) = tree.find("h1", **{"class": "site-title"})
    assert [tag for tag, _ in ancestors][-2:] == ["header", "div"]
    assert ancestors[-1][1].get("class") == "site-header-inner"
    ((_, section_ancestors),) = tree.find("section", **{"class": "disclaimers"})
    assert section_ancestors[-1][1].get("class") == "site-header-inner"
    inner = css_block(".site-header-inner")
    assert "max-width: 50rem" in inner and "margin: 0 auto" in inner
    chat = css_block("\n.chat")
    assert "max-width: 50rem" in chat and "margin: 0 auto" in chat
    # Same side padding as .chat (the shared --gutter), so the text edges line up; the header
    # keeps its full-width background and border.
    assert "padding: 0 var(--gutter)" in inner and "padding: 0.75rem var(--gutter) 1rem" in chat
    header = css_block(".site-header")
    assert "background: var(--notice-bg)" in header and "border-bottom" in header
    assert "max-width" not in header
    small = STYLE[STYLE.index("@media (max-width: 600px), (max-height: 500px)") :]
    small = small[: small.index("\n}\n")]
    assert "--gutter: 0.75rem" in css_block(":root", small)  # both edges move together
    assert "padding: 0.5rem var(--gutter) 0.75rem" in css_block(".chat", small)
    landscape = STYLE[STYLE.index("@media (max-height: 500px) {") :]
    assert "display: flex" in css_block(".site-header-inner", landscape)
    assert ".site-header {" not in landscape
