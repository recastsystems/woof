# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 start's analysis-ozone fetch tries a transient network failure again instead of stopping the run.

THE BREAKAGE: a plain 60 km ``woof hex global`` run from ``--source gfs`` (GFS 4 Dec 2026 00Z) stopped at its start
with "<urlopen error [Errno 104] Connection reset by peer>": one of 41 O3MR range requests was reset and none was
tried twice."""
import os
import urllib.error
from unittest.mock import patch

import pytest

from woof.hex import gfs_v17_start

URL, INDEX = "https://example.invalid/a", "https://example.invalid/a.idx"


def _records(n=6):
    chunks, lines, offset = [], [], 0
    for i in range(n):
        chunk = f"REC-{i:02d}-".encode() + bytes([65 + i]) * 10
        chunks.append(chunk)
        lines.append(f"{i + 1}:{offset}:d=2026120400:O3MR:{10 * (i + 1)} mb:anl:")
        offset += len(chunk)
    lines.append(f"{n + 1}:{offset}:d=2026120400:TMP:1000 mb:anl:")
    return ("\n".join(lines) + "\n").encode(), b"".join(chunks)


class _Answer:
    def __init__(self, body, status=206):
        self.body, self.status = body, status

    def read(self):
        return self.body


def _server(index, blob, failures):
    """Answers like the bucket; ``failures`` maps a request key ('index' or a range start) to errors raised first."""
    def answer(req, timeout=None):
        key = "index" if isinstance(req, str) else int(req.headers["Range"].split("=", 1)[1].split("-")[0])
        if failures.get(key):
            raise failures[key].pop(0)
        if key == "index":
            return _Answer(index, status=200)
        start, end = req.headers["Range"].split("=", 1)[1].split("-")
        return _Answer(blob[int(start):int(end) + 1 if end else len(blob)])
    return answer


@pytest.fixture
def online(monkeypatch):
    monkeypatch.setattr(gfs_v17_start, "O3MR_RETRY_BASE_S", 0.0)
    env = {k: v for k, v in os.environ.items() if k != "WOOF_OFFLINE"}
    with patch.dict(os.environ, env, clear=True):
        yield


def test_a_reset_range_and_a_reset_index_are_tried_again(tmp_path, online):
    index, blob = _records()
    second = len(b"REC-00-") + 10
    failures = {"index": [urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))],
                0: [ConnectionResetError(104, "Connection reset by peer")],
                second: [TimeoutError("timed out"), urllib.error.URLError(ConnectionResetError(104, "reset"))]}
    out = tmp_path / "o3mr.grib2"
    with patch("urllib.request.urlopen", side_effect=_server(index, blob, failures)):
        got = gfs_v17_start.fetch_o3mr({"pgrb_url": URL, "pgrb_index_url": INDEX}, out)
    assert got == out and out.read_bytes() == blob
    assert not any(failures.values())


def test_a_short_read_is_tried_again(tmp_path, online):
    index, blob = _records()
    calls = {"n": 0}
    server = _server(index, blob, {})

    def answer(req, timeout=None):
        if not isinstance(req, str) and req.headers["Range"].startswith("bytes=0-") and calls["n"] == 0:
            calls["n"] += 1
            return _Answer(b"short")
        return server(req, timeout)
    out = tmp_path / "o3mr.grib2"
    with patch("urllib.request.urlopen", side_effect=answer):
        gfs_v17_start.fetch_o3mr({"pgrb_url": URL, "pgrb_index_url": INDEX}, out)
    assert out.read_bytes() == blob and calls["n"] == 1


def test_a_failure_that_lasts_still_stops_the_start_and_a_404_is_not_retried(tmp_path, online):
    index, blob = _records()
    resets = [ConnectionResetError(104, "reset") for _ in range(gfs_v17_start.O3MR_FETCH_ATTEMPTS)]
    out = tmp_path / "o3mr.grib2"
    with patch("urllib.request.urlopen", side_effect=_server(index, blob, {0: resets})):
        with pytest.raises(ConnectionResetError):
            gfs_v17_start.fetch_o3mr({"pgrb_url": URL, "pgrb_index_url": INDEX}, out)
    assert not out.exists() and not resets

    calls = []

    def missing(req, timeout=None):
        calls.append(req)
        raise urllib.error.HTTPError(INDEX, 404, "Not Found", {}, None)
    with patch("urllib.request.urlopen", side_effect=missing):
        with pytest.raises(urllib.error.HTTPError):
            gfs_v17_start.fetch_o3mr({"pgrb_url": URL, "pgrb_index_url": INDEX}, out)
    assert len(calls) == 1
