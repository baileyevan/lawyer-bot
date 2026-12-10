"""The answer text, written by code and never by the model (brief R1, R2, R3, R19).

Every citation shown comes from a retrieved `SearchResult`, with its `source_url` as the
link, so the model cannot invent an Authority or a link. Every answer ends with the
Referral and the disclaimer; every non-declined answer also shows the As-of Date.
"""

from collections.abc import Sequence
from datetime import date

from lawyer_bot.answering.answer_types import CitedAuthority
from lawyer_bot.answering.states import Jurisdiction
from lawyer_bot.answering.validate import Point
from lawyer_bot.retrieval import SearchResult

DISCLAIMER = "This is Legal Information, not Legal Advice."
UNCOVERED_LABEL = "General, may differ in your state:"
LAWHELP_URL = "https://www.lawhelp.org"

STATE_BARS: dict[str, str] = {
    "GA": "the State Bar of Georgia",
    "CA": "the State Bar of California",
    "TX": "the State Bar of Texas",
}
REFERRAL = (
    "For help with your own situation, contact {bar}'s lawyer referral service, local legal "
    f"aid ({LAWHELP_URL}) or your court's small-claims self-help center."
)
GENERIC_BAR = "your state bar"

ASSESSMENT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("elements", "Elements of the likely claim"),
    ("deadlines", "Deadlines"),
    ("strengthens", "Factors that can make it stronger"),
    ("weakens", "Factors that can make it weaker"),
)
HELP_HEADING = "Where to get help"
HELP_TEXT = (
    "A lawyer can look at the facts of your situation and explain your options and the "
    "deadlines that apply to you. Many offer a free or low-cost first meeting."
)
# The Referral as a list, for the Issue Assessment's last section.
HELP_ITEMS = (
    "Lawyer referral: {bar}'s lawyer referral service",
    f"Legal aid: {LAWHELP_URL}",
    "Small claims: your court's small-claims self-help center",
)
NO_DEADLINE_TEXT = (
    "The Authorities I found do not state a deadline for this. Deadlines such as statutes "
    "of limitations can be short, so ask a lawyer or legal aid soon."
)
AS_OF_PREFIX = "Law current as of"


def _bar(place: Jurisdiction | None) -> str:
    return STATE_BARS.get(place.code, GENERIC_BAR) if place and place.covered else GENERIC_BAR


def referral(place: Jurisdiction | None) -> str:
    """The Referral line, naming the state bar for a Covered State."""
    return REFERRAL.format(bar=_bar(place))


def help_section(place: Jurisdiction | None) -> str:
    """The "Where to get help" section of an Issue Assessment (the Referral, in full)."""
    items = [f"- {item.format(bar=_bar(place))}" for item in HELP_ITEMS]
    return "\n".join([HELP_HEADING, HELP_TEXT, *items])


def cited_authorities(
    points: Sequence[Point], results: Sequence[SearchResult]
) -> tuple[CitedAuthority, ...]:
    """Each Authority the points cite, once, in order of first use."""
    seen: set[int] = set()
    cited: list[CitedAuthority] = []
    for point in points:
        for index in point.sources:
            result = results[index]
            if result.authority_id in seen:
                continue
            seen.add(result.authority_id)
            cited.append(
                CitedAuthority(
                    citation=result.citation,
                    source_url=result.source_url,
                    as_of_date=result.as_of_date,
                    kind=result.kind,
                    case_name=result.case_name,
                )
            )
    return tuple(cited)


def _citation(result: SearchResult) -> str:
    if result.kind == "opinion" and result.case_name:
        return f"{result.case_name}, {result.citation}, {result.source_url}"
    return f"{result.citation}, {result.source_url}"


def point_line(point: Point, results: Sequence[SearchResult]) -> str:
    """`- text (citation, url; citation, url)`, one entry per cited Authority."""
    seen: set[int] = set()
    refs = []
    for index in point.sources:
        result = results[index]
        if result.authority_id not in seen:
            seen.add(result.authority_id)
            refs.append(_citation(result))
    return f"- {point.text} ({'; '.join(refs)})"


def as_of_line(dates: Sequence[date]) -> str:
    """`Law current as of <earliest>`, plus every distinct date when there are several."""
    distinct = sorted(set(dates))
    line = f"{AS_OF_PREFIX} {distinct[0].isoformat()}"
    if len(distinct) > 1:
        line += f" (sources dated {', '.join(d.isoformat() for d in distinct)})"
    return line


def _ending(cited: Sequence[CitedAuthority], place: Jurisdiction) -> list[str]:
    return [as_of_line([c.as_of_date for c in cited]), referral(place), DISCLAIMER]


def render_direct(
    points: Sequence[Point],
    results: Sequence[SearchResult],
    place: Jurisdiction,
    cited: Sequence[CitedAuthority],
) -> str:
    lines = [] if place.covered else [UNCOVERED_LABEL]
    lines += [point_line(point, results) for point in points]
    return "\n".join([*lines, "", *_ending(cited, place)])


def render_assessment(
    sections: dict[str, list[Point]],
    results: Sequence[SearchResult],
    place: Jurisdiction,
    cited: Sequence[CitedAuthority],
) -> str:
    blocks: list[str] = [] if place.covered else [UNCOVERED_LABEL]
    for key, heading in ASSESSMENT_SECTIONS:
        points = sections.get(key, [])
        if points:
            body = [point_line(point, results) for point in points]
        elif key == "deadlines":
            body = [NO_DEADLINE_TEXT]
        else:
            continue
        blocks.append("\n".join([heading, *body]))
    blocks.append(help_section(place))
    blocks.append("\n".join(_ending(cited, place)))
    return "\n\n".join(blocks)


def render_decline(message: str, place: Jurisdiction | None) -> str:
    """A decline: the message, then the Referral and the disclaimer. No As-of line."""
    return "\n".join([message, "", referral(place), DISCLAIMER])
