"""The gfs_v17 fix-file staging (radiation tables, photochem, the MERRA-2 month pair) is tried again on a transient
network failure. THE BREAKAGE IT PREVENTS: a plain gfs_v17 global run stopped at "The read operation timed out" while
the engine fetched 2 GB of MERRA-2 into an empty cache (0.7.6 release doors, 8 Dec 2026)."""
import sys
import types
import urllib.error

import pytest

from woof.hex import gfs_v17_start as start


def _fake_engine(monkeypatch, outcomes):
    calls = []

    def stage(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    grf = types.SimpleNamespace(
        merra2_months_for_date=lambda y, m, d, h: (11, 12),
        default_gfs_v17_cache_dir=lambda: "/nonexistent/gfs_v17",
        stage_gfs_v17_fix_files=stage,
    )
    monkeypatch.setitem(sys.modules, "woof.core.gfs_radiation_fix", grf)
    monkeypatch.setattr(start, "O3MR_RETRY_BASE_S", 0.0)
    import woof.core
    monkeypatch.setattr(woof.core, "gfs_radiation_fix", grf, raising=False)
    return calls


def test_a_read_timeout_while_staging_is_tried_again(monkeypatch):
    ok = {"radiation": ["r"], "photochem": ["p"], "merra2": ["m11", "m12"]}
    calls = _fake_engine(monkeypatch, [TimeoutError("The read operation timed out"), ok])
    assert start.stage_gfs_v17_fix_files("2026-12-07T12", log=lambda text: None) == ["r", "p", "m11", "m12"]
    assert len(calls) == 2
    assert calls[0] == {"months": (11, 12), "year": 2026, "verify": True}


def test_a_permanent_answer_stops_at_once(monkeypatch):
    gone = urllib.error.HTTPError("https://example.invalid/m11", 404, "Not Found", None, None)
    calls = _fake_engine(monkeypatch, [gone])
    with pytest.raises(urllib.error.HTTPError):
        start.stage_gfs_v17_fix_files("2026-12-07T12", log=lambda text: None)
    assert len(calls) == 1


def test_the_tries_are_bounded(monkeypatch):
    calls = _fake_engine(monkeypatch, [TimeoutError("timed out")] * start.O3MR_FETCH_ATTEMPTS)
    with pytest.raises(TimeoutError):
        start.stage_gfs_v17_fix_files("2026-12-07T12", log=lambda text: None)
    assert len(calls) == start.O3MR_FETCH_ATTEMPTS
