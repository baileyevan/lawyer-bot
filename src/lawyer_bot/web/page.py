"""The chat page: `static/index.html` filled once at startup (brief R4, R5, R24).

The disclaimers are server-rendered, so they show without JavaScript, and sit in a header
outside the chat log that never scrolls, so they are always visible. Small screens show a
short version, with the full text in a `<details>` element. Every value put into the
template is HTML-escaped.
"""

import html
from importlib import resources
from string import Template

from lawyer_bot.answering.render import DISCLAIMER
from lawyer_bot.answering.states import STATE_NAMES
from lawyer_bot.retrieval import COVERED_STATES

STATIC_PACKAGE = "lawyer_bot.web"
STATIC_DIR = "static"

DISCLAIMER_INFO = DISCLAIMER  # "This is Legal Information, not Legal Advice."
DISCLAIMER_INFO_DETAIL = (
    "It explains what the law says and cites its sources; it does not tell you what to do. "
    "For advice about your own situation, talk to a lawyer."
)
DISCLAIMER_REVERSAL = (
    "Court Opinions are not checked for later reversal or overruling, so a cited Opinion "
    "may no longer be good law."
)
DISCLAIMER_PRIVACY = (
    "Don't type names, account numbers or other personal details. Nothing is saved: the "
    "conversation is gone when you reload or close this page."
)
# The short notices shown on small screens; the full text is one tap away.
SHORT_REVERSAL = "Court Opinions aren't checked for later reversal."
SHORT_PRIVACY = "Don't type names or account numbers; nothing is saved."
FULL_NOTICES_SUMMARY = "Read the full notices"
COVERED_LABEL = "Covered States"
OTHER_LABEL = "Other states (federal law only)"
CHOOSE_PROMPT = "Choose your state"


def static_text(name: str) -> str:
    """The text of a file in the package's `static` directory."""
    return resources.files(STATIC_PACKAGE).joinpath(STATIC_DIR, name).read_text(encoding="utf-8")


def _option(code: str, label: str) -> str:
    return f'<option value="{html.escape(code)}">{html.escape(label)}</option>'


def state_options() -> str:
    """The `<option>`s of the state picker: a disabled prompt, then the Covered States
    (marked as covered), then every other state and DC by name."""
    covered = [_option(code, f"{STATE_NAMES[code]} (covered)") for code in COVERED_STATES]
    others = sorted(
        (name, code) for code, name in STATE_NAMES.items() if code not in COVERED_STATES
    )
    lines = [
        f'<option value="" selected disabled>{html.escape(CHOOSE_PROMPT)}</option>',
        f'<optgroup label="{html.escape(COVERED_LABEL)}">',
        *covered,
        "</optgroup>",
        f'<optgroup label="{html.escape(OTHER_LABEL)}">',
        *(_option(code, name) for name, code in others),
        "</optgroup>",
    ]
    return "\n".join(lines)


def render_page() -> str:
    """The page's HTML, with the disclaimers and the state picker filled in."""
    template = Template(static_text("index.html"))
    return template.substitute(
        disclaimer_info=html.escape(DISCLAIMER_INFO),
        disclaimer_info_detail=html.escape(DISCLAIMER_INFO_DETAIL),
        disclaimer_reversal=html.escape(DISCLAIMER_REVERSAL),
        disclaimer_privacy=html.escape(DISCLAIMER_PRIVACY),
        short_reversal=html.escape(SHORT_REVERSAL),
        short_privacy=html.escape(SHORT_PRIVACY),
        full_notices_summary=html.escape(FULL_NOTICES_SUMMARY),
        state_options=state_options(),
    )
