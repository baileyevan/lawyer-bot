"""Synthetic O.C.G.A. ODT files and archive.org metadata, built in code.

The structure copies the real Public.Resource.Org files (title/chapter/article headings,
a table of contents, `Text`/`History`/`Annotations` markers, automatic style names that
vary), but every heading and sentence is made up. No legal data is stored in the repo.
"""

import hashlib
import io
import zipfile
from collections.abc import Callable
from xml.sax.saxutils import escape

import httpx

OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
ITEM_BASE = "https://archive.org/download/gov.ga.ocga.2018/"
METADATA_URL = "https://archive.org/metadata/gov.ga.ocga.2018"


def _paragraph(text: str, style: str) -> str:
    """One text:p. A leading "(a)" gets the real files' space/tab/span markup."""
    if text.startswith("(") and ")" in text:
        label, rest = text.split(")", 1)
        body = (
            f'<text:s/><text:tab/><text:span text:style-name="T1">{escape(label)})</text:span>'
            f"<text:s/>{escape(rest)}"
        )
    elif text.startswith("History."):
        body = (
            '<text:span text:style-name="T1">History.</text:span><text:s/><text:line-break/>'
            + escape(text.removeprefix("History.").strip())
        )
    else:
        body = escape(text)
    return f'<text:p text:style-name="{style}">{body}</text:p>'


def content_xml(paragraphs: list[str], style_offset: int = 0) -> bytes:
    styles = [f"P{(i % 7) + 1 + style_offset}" for i in range(len(paragraphs))]
    body = "".join(_paragraph(p, s) for p, s in zip(paragraphs, styles, strict=True))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<office:document-content xmlns:office="{OFFICE_NS}" xmlns:text="{TEXT_NS}">'
        f"<office:body><office:text>{body}</office:text></office:body>"
        "</office:document-content>"
    ).encode()


def odt_bytes(paragraphs: list[str], style_offset: int = 0) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        archive.writestr("content.xml", content_xml(paragraphs, style_offset))
        archive.writestr("META-INF/manifest.xml", "<manifest/>")
    return buffer.getvalue()


def section(number: str, heading: str, text: list[str], history: str | None = None) -> list[str]:
    """A section as the real files lay it out, with annotations after it."""
    paras = [f"{number}. {heading}", "Text", *text]
    if history is not None:
        paras += ["History", f"History.{history}"]
    paras += [
        "Annotations",
        "JUDICIAL DECISIONS",
        "Synthetic case note that must never reach the piece text.",
        "Law reviews.",
        "For a made-up article, see 1 Fake L. Rev. 1 (2001).",
        "",
    ]
    return paras


def title_44() -> list[str]:
    """A synthetic Title 44 with chapters, articles, parts, a TOC and odd sections."""
    return [
        "TITLE 44 Property",
        "CHAPTER 1 General Provisions ",
        "CHAPTER 7 Landlord and Tenant ",
        "Annotations",
        "RESEARCH REFERENCES",
        "Made-up research reference.",
        "CHAPTER 1 General Provisions",
        "44-1-1. Synthetic definitions. ",
        *section("44-1-1", "Synthetic definitions.", ["Synthetic words mean things."], "Ga. L. 1."),
        "CHAPTER 7 Landlord and Tenant",
        "Article 1 In General ",
        "Article 2 Security Deposits ",
        "Annotations",
        "Cross references.",
        "Article 3 of this chapter was made up, see § 44-7-50.",
        "Article 1 In General",
        "44-7-1. Synthetic tenancy rule. ",
        "44-7-2. [Repealed] Old synthetic rule. ",
        *section(
            "44-7-1",
            "Synthetic tenancy rule.",
            ["(a)A synthetic landlord does a synthetic thing.", "(b)A synthetic tenant also."],
            "Ga. L. 1990, p. 1.",
        ),
        "44-7-2. [Repealed] Old synthetic rule.",
        "History",
        "History.Repealed by Ga. L. 2000, p. 2.",
        "Annotations",
        "Editor's notes.",
        "This synthetic section was repealed.",
        "",
        *section("44-7-3", "Synthetic empty section.", [""], "Ga. L. 2001."),
        "Article 2 Security Deposits",
        "PART 1 Synthetic Part One ",
        "PART 1 Synthetic Part One",
        *section(
            "44-7-34",
            "Synthetic deposit return.",
            ["Synthetic deposits come back within a made-up number of days."],
            "Ga. L. 1976, p. 1.",
        ),
        *section("44-7-34.1", "Synthetic suffix rule.", ["Suffix text."], "Ga. L. 2010."),
        *section("44-7-34", "Synthetic second version.", ["Second copy."], "Ga. L. 2020."),
    ]


def title_9() -> list[str]:
    return [
        "TITLE 9 Civil Practice",
        "CHAPTER 3 Limitations of Actions",
        "Article 2 Specific Periods of Limitation",
        *section("9-3-33", "Synthetic two-year rule.", ["Two synthetic years."], "Ga. L. 1."),
        "CHAPTER 11 Civil Practice Act",
        *section("9-11-67.1", "Synthetic offer rule.", ["Synthetic offers."], "Ga. L. 2."),
    ]


# --- archive.org metadata and a fake network ---


def md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def archive_metadata(releases: dict[str, dict[str, bytes]]) -> dict:
    """Metadata in archive.org's shape. `releases` maps folder -> file name -> bytes."""
    files: list[dict] = [
        {"name": "Coat_of_arms.png", "md5": "0" * 32, "size": "10", "format": "PNG"},
        {"name": "history/old.rtf", "md5": "1" * 32, "size": "10"},
    ]
    for folder, members in releases.items():
        for name, data in members.items():
            files.append({"name": f"{folder}/{name}", "md5": md5(data), "size": str(len(data))})
    return {"files": files, "metadata": {"identifier": "gov.ga.ocga.2018"}}


class FakeArchive:
    """An httpx.MockTransport handler that serves metadata and release files."""

    def __init__(
        self,
        releases: dict[str, dict[str, bytes]],
        *,
        override: Callable[[httpx.Request], httpx.Response | None] | None = None,
    ) -> None:
        self.releases = releases
        self.metadata = archive_metadata(releases)
        self.override = override
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.override is not None:
            response = self.override(request)
            if response is not None:
                return response
        url = str(request.url)
        if url == METADATA_URL:
            return httpx.Response(200, json=self.metadata)
        if url.startswith(ITEM_BASE):
            folder, _, name = url.removeprefix(ITEM_BASE).partition("/")
            data = self.releases.get(folder, {}).get(name)
            if data is not None:
                return httpx.Response(200, content=data)
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def file_requests(self) -> list[str]:
        return [str(r.url) for r in self.requests if str(r.url) != METADATA_URL]


class FakeEmbedder:
    """A deterministic embedder with no model. Counts what it embeds."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimension: int = 1024,
        max_chars: int = 10_000,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.max_chars = max_chars
        self.embedded: list[str] = []

    def embed(self, texts):
        self.embedded.extend(texts)
        vectors = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) / 0xFFFFFF
            vector = [0.0] * self.dimension
            vector[0] = round(seed, 6)
            vector[1] = 1.0
            vectors.append(vector)
        return vectors

    def truncated(self, texts):
        return [len(t) > self.max_chars for t in texts]
