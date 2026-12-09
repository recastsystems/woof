"""The one fetcher for large pinned first-use files (woof/pinned_fetch.py).

The breakage these hold: on 3 Dec 2026 the 2.28 GB land-cover file came
from one server on one stream; a second machine got HTTP 403 from that
server and the file had to be carried by hand; a hand-carried copy with no
record beside it was not recognised and would have been fetched again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import io
import os
import threading
import urllib.error
from pathlib import Path

import pytest

from woof import pinned_fetch
from woof.static import highres_fetch
from woof.static.highres_fetch import LANDCOVER_SOURCES, fetch_landcover


def _row(payload: bytes, urls) -> pinned_fetch.PinnedFile:
    return pinned_fetch.PinnedFile(
        id="test-file", file_name="file.bin", bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        sources=tuple(pinned_fetch.Source(url=url) for url in urls))


def test_the_land_cover_row_carries_the_engines_pins_and_more_than_one_source():
    row = pinned_fetch.pinned_file("cglc-modis-lcz")
    assert row.bytes == highres_fetch.CGLC_MODIS_LCZ_BYTES
    assert row.sha256 == highres_fetch.CGLC_MODIS_LCZ_SHA256
    assert row.md5 == highres_fetch.CGLC_MODIS_LCZ_MD5
    assert row.sources[0].url == highres_fetch.CGLC_MODIS_LCZ_URL
    assert len(row.sources) >= 2
    # No source needs a login or a key.
    assert not any("token" in s.url or "@" in s.url for s in row.sources)
    # The published land-cover row takes every source of the table row.
    bound = highres_fetch._pinned_row_of(LANDCOVER_SOURCES["cglc-modis-lcz"])
    assert bound.sources == row.sources


def test_a_refusing_source_is_passed_over_and_the_next_one_serves(tmp_path):
    payload = b"pinned bytes " * 100
    row = _row(payload, ["https://first.invalid/f", "https://second.invalid/f"])
    asked = []

    def transport(source, pinned, dest):
        asked.append(source.url)
        if "first" in source.url:
            raise RuntimeError("HTTP status 403 Forbidden: unusual traffic")
        dest.write_bytes(payload)
        return {"bytes": len(payload), "sha256": pinned.sha256,
                "streams_used": 4}

    result = pinned_fetch.fetch_pinned(row, tmp_path / "file.bin",
                                       transport=transport, progress=lambda _: None)
    assert asked == ["https://first.invalid/f", "https://second.invalid/f"]
    assert result.url == "https://second.invalid/f" and result.how == "fetched"
    assert (tmp_path / "file.bin").read_bytes() == payload
    assert [a.outcome for a in result.attempts][1] == "ok"
    assert "403" in result.attempts[0].outcome


def test_when_every_source_fails_the_refusal_names_each_and_the_hand_fix(tmp_path):
    payload = b"x" * 1000
    row = _row(payload, ["https://a.invalid/f", "https://b.invalid/f"])

    def transport(source, pinned, dest):
        raise RuntimeError("HTTP status 403" if "a." in source.url
                           else "HTTP status 404")

    dest = tmp_path / "cache" / "file.bin"
    with pytest.raises(pinned_fetch.PinnedFetchError) as failure:
        pinned_fetch.fetch_pinned(row, dest, transport=transport,
                                  progress=lambda _: None)
    text = str(failure.value)
    assert "[1] https://a.invalid/f -> HTTP status 403" in text
    assert "[2] https://b.invalid/f -> HTTP status 404" in text
    assert str(dest) in text and row.sha256 in text and "1,000 bytes" in text
    assert pinned_fetch.MIRRORS_ENV in text and "scp" in text
    assert not dest.exists()


def test_a_file_already_in_place_is_checked_and_used_without_a_download(tmp_path):
    payload = b"carried by hand" * 50
    row = _row(payload, ["https://never.invalid/f"])
    dest = tmp_path / "file.bin"
    dest.write_bytes(payload)

    def transport(*_):
        raise AssertionError("a file already in place was downloaded again")

    result = pinned_fetch.fetch_pinned(row, dest, transport=transport,
                                       progress=lambda _: None)
    assert result.how == "adopted" and dest.read_bytes() == payload


def test_a_failed_fetch_never_costs_the_file_in_place(tmp_path):
    old = b"older bytes" * 10
    new = b"newer bytes" * 10
    row = _row(new, ["https://a.invalid/f"])
    dest = tmp_path / "file.bin"
    dest.write_bytes(old)

    def transport(source, pinned, staging):
        staging.write_bytes(b"half")
        raise RuntimeError("the response ended early")

    with pytest.raises(pinned_fetch.PinnedFetchError):
        pinned_fetch.fetch_pinned(row, dest, transport=transport,
                                  progress=lambda _: None)
    assert dest.read_bytes() == old


def test_copies_named_in_the_environment_are_tried_first(tmp_path):
    folder = tmp_path / "carried"
    sources = pinned_fetch.mirror_sources(
        "file.bin", {pinned_fetch.MIRRORS_ENV:
                     f"{folder} https://box.example/cache/"})
    assert sources[0].url == (folder / "file.bin").resolve().as_uri()
    assert sources[1].url == "https://box.example/cache/file.bin"
    payload = b"local copy" * 20
    folder.mkdir()
    (folder / "file.bin").write_bytes(payload)
    row = _row(payload, ["https://far.invalid/f"])
    asked = []

    def transport(source, pinned, dest):
        asked.append(source.url)
        dest.write_bytes(Path(source.url.removeprefix("file://")).read_bytes())
        return {"bytes": pinned.bytes, "sha256": pinned.sha256}

    pinned_fetch.fetch_pinned(
        row, tmp_path / "out" / "file.bin", transport=transport,
        progress=lambda _: None,
        environ={pinned_fetch.MIRRORS_ENV: str(folder)})
    assert asked == [(folder / "file.bin").resolve().as_uri()]


# ---------------------------------------------------------------------------
# Through the high-resolution land-cover door
# ---------------------------------------------------------------------------

def _lc_row(payload: bytes):
    return dataclasses.replace(
        LANDCOVER_SOURCES["cglc-modis-lcz"],
        url="https://example.invalid/lc.tif", pinned_bytes=len(payload),
        pinned_md5=hashlib.md5(payload).hexdigest(),
        pinned_sha256=hashlib.sha256(payload).hexdigest())


def test_a_hand_carried_land_cover_file_is_used_without_a_download(tmp_path):
    payload = b"II*\x00" + bytes(range(256)) * 4
    target = tmp_path / "cglc_modis_lcz" / "CGLC_MODIS_LCZ.tif"
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)        # no .sha256.json beside it

    def urlopen(url, offset, length=None):
        raise AssertionError("a pinned file already in the cache was fetched again")

    _, raster = fetch_landcover(_lc_row(payload), 2018, tmp_path, urlopen=urlopen)
    assert raster.path == target and raster.sha256 == hashlib.sha256(payload).hexdigest()
    # It is recorded now, so the next preparation reads the record.
    assert target.with_name(target.name + ".sha256.json").is_file()


def test_a_403_from_the_publisher_says_what_was_tried_and_how_to_fix_it(tmp_path):
    payload = b"II*\x00" * 64

    def urlopen(url, offset, length=None):
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO())

    with pytest.raises(highres_fetch.HighresFetchRefusal) as failure:
        fetch_landcover(_lc_row(payload), 2018, tmp_path, urlopen=urlopen)
    text = str(failure.value) + " " + str(getattr(failure.value, "remedy", ""))
    assert "https://example.invalid/lc.tif" in text and "HTTP 403" in text
    assert "scp" in text and pinned_fetch.MIRRORS_ENV in text


# ---------------------------------------------------------------------------
# The real Rust transport against a local origin
# ---------------------------------------------------------------------------

class _Ranged(http.server.BaseHTTPRequestHandler):
    payload = b""

    def log_message(self, *args):
        pass

    def _send(self, head: bool):
        if self.path.startswith("/blocked"):
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data, total = self.payload, len(self.payload)
        spec = self.headers.get("Range")
        if spec:
            first, last = spec.removeprefix("bytes=").split("-")
            first = int(first)
            last = total - 1 if last == "" else min(int(last), total - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
            body = data[first:last + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def do_GET(self):
        self._send(False)

    def do_HEAD(self):
        self._send(True)


def test_the_rust_backbone_passes_a_403_and_takes_the_file_from_the_next_source(tmp_path):
    if pinned_fetch._rust_backbone() is None:
        pytest.skip("rw_fetch is not installed here")
    payload = os.urandom(3 * 1024 * 1024 + 17)
    handler = type("Handler", (_Ranged,), {"payload": payload})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        row = _row(payload, [f"{base}/blocked/file.bin", f"{base}/file.bin"])
        result = pinned_fetch.fetch_pinned(row, tmp_path / "file.bin",
                                           progress=lambda _: None)
    finally:
        server.shutdown()
    assert (tmp_path / "file.bin").read_bytes() == payload
    assert result.url == f"{base}/file.bin"
    assert "403" in result.attempts[0].outcome
