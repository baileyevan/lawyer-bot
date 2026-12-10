"""Synthetic CourtListener bulk files and S3 listings, built in code.

The structure copies the real bulk data (PostgreSQL COPY CSV with backslash escapes,
bz2-compressed, columns by header name; ListObjectsV2 XML), but every case name, court
text and number is made up. No legal data is stored in the repo.
"""

import bz2
import random
from pathlib import Path
from xml.sax.saxutils import escape

import httpx

HOST = "com-courtlistener-storage.s3-us-west-2.amazonaws.com"
S3_NS = "http://s3.amazonaws.com/doc/2006-03-01/"
COLUMNS = {
    "courts": ["id", "full_name", "citation_string", "jurisdiction"],
    "dockets": ["id", "court_id", "docket_number", "case_name"],
    "opinion-clusters": [
        "id",
        "docket_id",
        "case_name",
        "case_name_short",
        "case_name_full",
        "slug",
        "date_filed",
        "citation_count",
        "precedential_status",
        "blocked",
        "headnotes",
        "syllabus",
        "summary",
    ],
    "citations": ["id", "volume", "reporter", "page", "type", "cluster_id"],
    "opinions": [
        "id",
        "cluster_id",
        "type",
        "html_with_citations",
        "html_columbia",
        "html_lawbox",
        "xml_harvard",
        "html",
        "plain_text",
    ],
}
COURTS = [
    ("ga", "Supreme Court of Georgia", "Ga."),
    ("gactapp", "Court of Appeals of Georgia", "Ga. Ct. App."),
    ("ca11", "Court of Appeals for the Eleventh Circuit", "11th Cir."),
    ("cal", "California Supreme Court", "Cal."),
    ("calctapp", "California Court of Appeal", "Cal. Ct. App."),
    ("ca9", "Court of Appeals for the Ninth Circuit", "9th Cir."),
    ("tex", "Texas Supreme Court", "Tex."),
    ("texapp", "Court of Appeals of Texas", "Tex. App."),
    ("ca5", "Court of Appeals for the Fifth Circuit", "5th Cir."),
    ("texcrimapp", "Court of Criminal Appeals of Texas", "Tex. Crim. App."),
    ("gasuperct", "Superior Court of Georgia", "Ga. Super. Ct."),
]


def copy_value(value: object) -> str:
    """One field as PostgreSQL COPY CSV writes it with ESCAPE '\\' and FORCE_QUOTE."""
    if value is None:
        return ""
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def copy_csv(columns: list[str], rows: list[dict]) -> str:
    lines = [",".join(columns)]
    lines += [",".join(copy_value(row.get(c)) for c in columns) for row in rows]
    return "\n".join(lines) + "\n"


def bz2_csv(kind: str, rows: list[dict], pad: bool = True, columns: list[str] | None = None):
    """bz2 bytes of one bulk file. `pad` adds an unknown column holding incompressible
    text on the first row, so the file is larger than the 1 KB placeholder limit."""
    columns = list(columns or COLUMNS[kind])
    rows = [dict(r) for r in rows]
    if pad:
        columns.append("synthetic_padding")
        filler = random.Random(kind).randbytes(1500).hex()
        rows = rows or [{}]
        rows[0]["synthetic_padding"] = filler
    return bz2.compress(copy_csv(columns, rows).encode("utf-8"))


def sentences(topic: str, count: int, start: int = 0) -> str:
    return " ".join(
        f"Synthetic sentence {i} explains the made-up {topic} rule in plain words."
        for i in range(start, start + count)
    )


def html_opinion(paragraphs: list[str]) -> str:
    return "".join(f"<p>{p}</p>" for p in paragraphs)


def court_rows() -> list[dict]:
    return [
        {"id": i, "full_name": n, "citation_string": c, "jurisdiction": "S"} for i, n, c in COURTS
    ]


def cluster_row(cid, docket_id, name, date="2001-05-06", cites=10, status="Published", **kw):
    row = {
        "id": cid,
        "docket_id": docket_id,
        "case_name": name,
        "case_name_short": "",
        "case_name_full": name,
        "slug": name.lower().replace(" ", "-").replace(".", ""),
        "date_filed": date,
        "citation_count": cites,
        "precedential_status": status,
        "blocked": "f",
        "headnotes": "Synthetic HEADNOTE that must never reach a piece.",
        "syllabus": "Synthetic SYLLABUS that must never reach a piece.",
        "summary": "Synthetic SUMMARY that must never reach a piece.",
    }
    row.update(kw)
    return row


def write_snapshot(directory: Path, day: str, files: dict[str, list[dict]]) -> dict[str, Path]:
    """Write the five bz2 files of a snapshot and return their paths by kind."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind in COLUMNS:
        path = directory / f"{kind}-{day}.csv.bz2"
        path.write_bytes(bz2_csv(kind, files.get(kind, [])))
        paths[kind] = path
    return paths


def snapshot_files(day: str, files: dict[str, list[dict]]) -> dict[str, bytes]:
    return {f"bulk-data/{k}-{day}.csv.bz2": bz2_csv(k, files.get(k, [])) for k in COLUMNS}


def listing_xml(objects: list[tuple[str, int]], token: str | None) -> str:
    contents = "".join(
        f"<Contents><Key>{escape(k)}</Key><LastModified>2026-10-01T00:00:00.000Z</LastModified>"
        f'<ETag>"0123456789abcdef-12"</ETag><Size>{s}</Size>'
        "<StorageClass>STANDARD</StorageClass></Contents>"
        for k, s in objects
    )
    more = f"<NextContinuationToken>{escape(token)}</NextContinuationToken>" if token else ""
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="{S3_NS}">'
        "<Name>com-courtlistener-storage</Name><Prefix>bulk-data/</Prefix>"
        f"<KeyCount>{len(objects)}</KeyCount><MaxKeys>1000</MaxKeys>"
        f"<IsTruncated>{'true' if token else 'false'}</IsTruncated>{more}{contents}"
        "</ListBucketResult>"
    )


class FakeBucket:
    """An httpx.MockTransport handler for the public bucket: listing pages and files,
    with optional Range support."""

    def __init__(
        self,
        files: dict[str, bytes],
        *,
        sizes: dict[str, int] | None = None,
        page_size: int = 1000,
        ranges: bool = True,
    ) -> None:
        self.files = files
        self.sizes = sizes or {}
        self.page_size = page_size
        self.ranges = ranges
        self.requests: list[httpx.Request] = []

    def objects(self) -> list[tuple[str, int]]:
        keys = sorted(set(self.files) | set(self.sizes))
        return [(k, self.sizes.get(k, len(self.files.get(k, b"")))) for k in keys]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host != HOST:
            return httpx.Response(404)
        if request.url.path == "/":
            params = request.url.params
            assert params.get("list-type") == "2" and params.get("prefix") == "bulk-data/"
            start = int(params.get("continuation-token", "tok-0").removeprefix("tok-"))
            objects = self.objects()
            end = start + self.page_size
            token = f"tok-{end}" if end < len(objects) else None
            return httpx.Response(200, text=listing_xml(objects[start:end], token))
        data = self.files.get(request.url.path.lstrip("/"))
        if data is None:
            return httpx.Response(404)
        wanted = request.headers.get("Range")
        if wanted and self.ranges:
            first = int(wanted.removeprefix("bytes=").rstrip("-"))
            headers = {"Content-Range": f"bytes {first}-{len(data) - 1}/{len(data)}"}
            return httpx.Response(206, content=data[first:], headers=headers)
        return httpx.Response(200, content=data)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def file_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path != "/"]


def inline_pre(*parts) -> str:
    """html_with_citations as CourtListener builds it from plain text: the text sits in
    `<pre class="inline">` segments that close and reopen around every linked citation.
    `parts` are strings or (cluster_id, citation text) pairs."""
    out = []
    for part in parts:
        if isinstance(part, tuple):
            cluster_id, text = part
            out.append(
                f'<span class="citation" data-id="{cluster_id}"><a href="/opinion/'
                f'{cluster_id}/synthetic/" aria-description="Citation for case">{text}</a></span>'
            )
        else:
            out.append(f'<pre class="inline">{escape(part)}</pre>')
    return "".join(out)
