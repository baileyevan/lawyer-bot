"""AC2, AC3: the polite downloader."""

import httpx
import pytest

from lawyer_bot import __version__
from lawyer_bot.ingest.errors import IngestError
from lawyer_bot.ingest.http import USER_AGENT, NetworkError, PoliteClient, md5_file

URL = "https://archive.org/download/item/file.odt"
BODY = b"synthetic body bytes"


class Clock:
    """A fake monotonic clock that only moves when the client sleeps."""

    def __init__(self):
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def client_for(handler, clock=None, **kwargs):
    clock = clock or Clock()
    return PoliteClient(
        transport=httpx.MockTransport(handler), clock=clock, sleep=clock.sleep, **kwargs
    ), clock


def body_md5():
    import hashlib

    return hashlib.md5(BODY, usedforsecurity=False).hexdigest()


def test_user_agent_is_fixed_and_impersonal():
    seen = []

    def handler(request):
        seen.append(request.headers["User-Agent"])
        return httpx.Response(200, json={})

    client, _ = client_for(handler)
    client.get_json("https://archive.org/metadata/item")
    assert seen == [f"lawyer-bot-ingest/{__version__}"] == [USER_AGENT]
    assert "@" not in USER_AGENT


def test_requests_are_at_least_one_second_apart():
    starts = []
    clock = Clock()

    def handler(request):
        starts.append(clock.now)
        clock.now += 0.25  # the request itself takes a quarter second
        return httpx.Response(200, json={})

    client, _ = client_for(handler, clock)
    for _ in range(3):
        client.get_json("https://archive.org/metadata/item")
    gaps = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert gaps and all(gap >= 1.0 for gap in gaps)


@pytest.mark.parametrize("status", [429, 503])
def test_retry_honours_retry_after(status):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(status, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"ok": True})

    client, clock = client_for(handler)
    assert client.get_json("https://archive.org/metadata/item") == {"ok": True}
    assert len(calls) == 2
    assert 7 in clock.sleeps


def test_retry_backoff_without_retry_after():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500) if len(calls) < 3 else httpx.Response(200, json=[])

    client, clock = client_for(handler)
    assert client.get_json("https://archive.org/metadata/item") == []
    assert clock.sleeps[:1] == [2.0] and 4.0 in clock.sleeps


def test_gives_up_after_three_attempts():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    client, _ = client_for(handler)
    with pytest.raises(NetworkError, match="after 3 attempts"):
        client.get_json("https://archive.org/metadata/item")
    assert len(calls) == 3


def test_connection_errors_are_retried_then_reported():
    def handler(request):
        raise httpx.ConnectError("synthetic failure")

    client, _ = client_for(handler)
    with pytest.raises(NetworkError, match="ConnectError"):
        client.get_json("https://archive.org/metadata/item")


def test_not_found_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    client, _ = client_for(handler)
    with pytest.raises(NetworkError, match="404"):
        client.get_json("https://archive.org/metadata/item")
    assert len(calls) == 1


def test_download_writes_file_with_matching_md5(tmp_path):
    client, _ = client_for(lambda r: httpx.Response(200, content=BODY))
    dest = tmp_path / "sub" / "file.odt"
    assert client.download(URL, dest, body_md5()) is True
    assert dest.read_bytes() == BODY
    assert list(dest.parent.iterdir()) == [dest]


def test_md5_mismatch_leaves_no_file(tmp_path):
    client, _ = client_for(lambda r: httpx.Response(200, content=BODY))
    dest = tmp_path / "file.odt"
    with pytest.raises(IngestError, match="md5 mismatch for file.odt"):
        client.download(URL, dest, "0" * 32)
    assert list(tmp_path.iterdir()) == []


def test_failed_download_leaves_no_part_file(tmp_path):
    client, _ = client_for(lambda r: httpx.Response(503))
    dest = tmp_path / "file.odt"
    with pytest.raises(NetworkError):
        client.download(URL, dest, body_md5())
    assert list(tmp_path.iterdir()) == []


def test_existing_good_file_is_not_downloaded_again(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=BODY)

    dest = tmp_path / "file.odt"
    dest.write_bytes(BODY)
    client, _ = client_for(handler)
    assert client.download(URL, dest, body_md5()) is False
    assert calls == []


def test_existing_bad_file_is_replaced(tmp_path):
    dest = tmp_path / "file.odt"
    dest.write_bytes(b"stale")
    client, _ = client_for(lambda r: httpx.Response(200, content=BODY))
    assert client.download(URL, dest, body_md5()) is True
    assert md5_file(dest) == body_md5()


def test_redirect_within_archive_org_is_followed(tmp_path):
    def handler(request):
        if request.url.host == "archive.org":
            return httpx.Response(302, headers={"Location": "https://ia800.us.archive.org/f"})
        return httpx.Response(200, content=BODY)

    client, _ = client_for(handler)
    assert client.download(URL, tmp_path / "f.odt", body_md5()) is True


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example/f",
        "http://ia800.us.archive.org/f",
        "https://archive.org.evil.example/",
    ],
)
def test_redirect_off_archive_org_is_refused(tmp_path, location):
    client, _ = client_for(lambda r: httpx.Response(302, headers={"Location": location}))
    with pytest.raises(NetworkError, match="not an allowed host"):
        client.download(URL, tmp_path / "f.odt", body_md5())
    assert list(tmp_path.iterdir()) == []


# --- Milestone 3, AC2: size-checked, resumable downloads from the CourtListener bucket ---

S3_URL = "https://com-courtlistener-storage.s3-us-west-2.amazonaws.com/bulk-data/opinions.csv.bz2"
DATA = bytes(range(256)) * 8  # 2048 synthetic bytes


def ranged(data, *, status=206, content_range=None, log=None):
    def handler(request):
        if log is not None:
            log.append(request.headers.get("Range"))
        wanted = request.headers.get("Range")
        if not wanted:
            return httpx.Response(200, content=data)
        first = int(wanted.removeprefix("bytes=").rstrip("-"))
        header = content_range or f"bytes {first}-{len(data) - 1}/{len(data)}"
        if status == 200:
            return httpx.Response(200, content=data)
        return httpx.Response(206, content=data[first:], headers={"Content-Range": header})

    return handler


def test_sized_download_writes_file(tmp_path):
    client, _ = client_for(ranged(DATA))
    dest = tmp_path / "f.bz2"
    assert client.download_sized(S3_URL, dest, len(DATA)) is True
    assert dest.read_bytes() == DATA
    assert list(tmp_path.iterdir()) == [dest]


def test_sized_download_resumes_with_range(tmp_path):
    log = []
    dest = tmp_path / "f.bz2"
    (tmp_path / "f.bz2.part").write_bytes(DATA[:700])
    client, _ = client_for(ranged(DATA, log=log))
    assert client.download_sized(S3_URL, dest, len(DATA)) is True
    assert log == ["bytes=700-"]
    assert dest.read_bytes() == DATA


def test_sized_download_restarts_on_200(tmp_path):
    dest = tmp_path / "f.bz2"
    (tmp_path / "f.bz2.part").write_bytes(b"x" * 700)
    client, _ = client_for(ranged(DATA, status=200))
    assert client.download_sized(S3_URL, dest, len(DATA)) is True
    assert dest.read_bytes() == DATA


def test_sized_download_restarts_on_wrong_content_range(tmp_path):
    log = []
    dest = tmp_path / "f.bz2"
    (tmp_path / "f.bz2.part").write_bytes(DATA[:700])
    client, _ = client_for(ranged(DATA, content_range="bytes 5-2047/2048", log=log))
    assert client.download_sized(S3_URL, dest, len(DATA)) is True
    assert log == ["bytes=700-", None]
    assert dest.read_bytes() == DATA


def test_sized_download_resumes_after_interruption(tmp_path):
    calls = []

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield DATA[:1000]
            raise httpx.ReadError("synthetic interruption")

    def handler(request):
        calls.append(request.headers.get("Range"))
        if len(calls) == 1:
            return httpx.Response(200, stream=Broken())
        return ranged(DATA)(request)

    client, _ = client_for(handler)
    dest = tmp_path / "f.bz2"
    assert client.download_sized(S3_URL, dest, len(DATA)) is True
    assert calls == [None, "bytes=1000-"]
    assert dest.read_bytes() == DATA


def test_sized_download_failure_keeps_part_for_next_run(tmp_path):
    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield DATA[:1000]
            raise httpx.ReadError("synthetic interruption")

    client, _ = client_for(lambda r: httpx.Response(200, stream=Broken()), max_attempts=1)
    dest = tmp_path / "f.bz2"
    with pytest.raises(NetworkError):
        client.download_sized(S3_URL, dest, len(DATA))
    assert not dest.exists()
    assert (tmp_path / "f.bz2.part").stat().st_size == 1000


@pytest.mark.parametrize("body", [DATA[:-1], DATA + b"extra"])
def test_sized_download_size_mismatch_leaves_no_file(tmp_path, body):
    client, _ = client_for(lambda r: httpx.Response(200, content=body))
    with pytest.raises(IngestError, match="size mismatch for f.bz2"):
        client.download_sized(S3_URL, tmp_path / "f.bz2", len(DATA))
    assert list(tmp_path.iterdir()) == []


def test_sized_download_skips_complete_file(tmp_path):
    calls = []
    dest = tmp_path / "f.bz2"
    dest.write_bytes(DATA)
    client, _ = client_for(lambda r: calls.append(1) or httpx.Response(500))
    assert client.download_sized(S3_URL, dest, len(DATA)) is False
    assert calls == []


def test_get_text():
    client, _ = client_for(lambda r: httpx.Response(200, text="<xml/>"))
    assert client.get_text(S3_URL) == "<xml/>"


def test_s3_host_allowed_others_refused():
    client, _ = client_for(lambda r: httpx.Response(200, text="ok"))
    assert client.get_text(S3_URL) == "ok"
    for url in (
        "https://s3-us-west-2.amazonaws.com/other-bucket/x",
        "https://other-bucket.s3-us-west-2.amazonaws.com/x",
        "http://com-courtlistener-storage.s3-us-west-2.amazonaws.com/x",
        "https://www.courtlistener.com/api/rest/v4/search/",
    ):
        with pytest.raises(NetworkError, match="not an allowed host"):
            client.get_text(url)
