"""init-source names a host it cannot reach at once and refuses in seconds (woof hex 0.7.6, 9 Dec 2026).

THE BREAKAGE: with no route out, init-source retried each read ten times with a growing backoff and printed nothing
for minutes. A connection refused (the same answer a dead proxy gives) is now said on its first failure and refused
after three attempts."""
from __future__ import annotations

import time

import pytest

from woof.hex import init_sources


def test_an_unreachable_host_is_named_at_once_and_refused_in_seconds(capsys):
    started = time.monotonic()
    with pytest.raises(Exception, match="cannot reach 127.0.0.1"):
        init_sources._hedged("http://127.0.0.1:9/index.json", sink_factory=lambda n: init_sources._MemorySink())
    assert time.monotonic() - started < 20
    assert "init-source: cannot reach 127.0.0.1" in capsys.readouterr().err


def test_an_http_answer_is_not_called_unreachable():
    import urllib.error
    error = urllib.error.HTTPError("http://x/y", 503, "Slow Down", {}, None)
    assert init_sources._unreachable(error) is None
    assert init_sources._unreachable(urllib.error.URLError(ConnectionRefusedError(111, "refused"))) is not None
