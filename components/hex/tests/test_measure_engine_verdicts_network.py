"""tools/measure_engine_verdicts.py reads PyPI again after a passing network fault, and only then."""
import importlib.util
import io
from pathlib import Path
import sys
import urllib.error

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def tool(monkeypatch):
    spec = importlib.util.spec_from_file_location("measure_engine_verdicts_network", ROOT / "tools/measure_engine_verdicts.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec.loader.exec_module(module)
    module.waited = []
    monkeypatch.setattr(module.time, "sleep", module.waited.append)
    return module


def serve(tool, monkeypatch, *answers):
    left = list(answers)

    def urlopen(url, timeout):
        answer = left.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(tool.urllib.request, "urlopen", urlopen)
    return left


def refusal(code):
    return urllib.error.HTTPError("https://pypi.example/x", code, "refused", None, None)


def test_a_reset_and_a_busy_server_are_read_again(tool, monkeypatch, tmp_path):
    serve(tool, monkeypatch, urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer")), refusal(503), b'{"releases": {}}')
    assert tool.WheelStore(tmp_path, offline=False).project() == {"releases": {}}
    assert tool.waited == [2, 10]


def test_a_missing_page_is_refused_at_once(tool, monkeypatch):
    left = serve(tool, monkeypatch, refusal(404), b"never read")
    with pytest.raises(urllib.error.HTTPError):
        tool.read_url("https://pypi.example/x", timeout=1)
    assert left == [b"never read"] and tool.waited == []


def test_a_fault_that_stays_ends_with_that_fault(tool, monkeypatch):
    serve(tool, monkeypatch, *(TimeoutError("timed out") for _ in range(4)))
    with pytest.raises(TimeoutError):
        tool.read_url("https://pypi.example/x", timeout=1)
    assert tool.waited == [2, 10, 30]


def test_bytes_that_miss_the_published_digest_are_not_kept(tool, monkeypatch, tmp_path):
    serve(tool, monkeypatch, b"other bytes")
    entry = {"filename": "x.whl", "url": "https://pypi.example/x.whl", "size": 1, "digests": {"sha256": "0" * 64}}
    with pytest.raises(SystemExit, match="do not hash"):
        tool.WheelStore(tmp_path, offline=False).fetch(entry)
    assert not (tmp_path / "x.whl").exists()


def test_a_cached_wheel_is_never_seen_half_written(tool, tmp_path, monkeypatch):
    """Two measurements shared a cache and one read a wheel the other was still writing (20 Dec 2026)."""
    import hashlib
    import os
    body, seen, swap = b"wheel" * 1000, [], os.replace
    entry = {"filename": "gpuwm-9.9.9-py3-none-any.whl", "digests": {"sha256": hashlib.sha256(body).hexdigest()}, "size": len(body), "url": "u"}
    monkeypatch.setattr(tool, "read_url", lambda url, timeout: body)
    monkeypatch.setattr(tool.os, "replace", lambda a, b: (seen.append((Path(b).exists(), Path(a).read_bytes() == body)), swap(a, b)))
    got = tool.WheelStore(tmp_path, offline=False).fetch(entry)
    assert got.read_bytes() == body and seen == [(False, True)] and [f.name for f in tmp_path.iterdir()] == [entry["filename"]]
