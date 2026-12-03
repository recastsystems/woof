"""A multi-rank resume reaches its driver: in a new work dir and in place (samehost_restart_v841, global_door).

What these prevent (1 Dec 2026, gfs_v17 on two ranks): (1) a resume into a new work dir was refused because the
checkpoint identity hashed the constructor receipt's init_path, the work dir's own file path; (2) a resume in
place started while the straight run's store follower was still keeping its last hours stopped on 'output root
must be absent', because the follower made <work>/forecast/products again after the root was moved aside.
"""
from __future__ import annotations

from dataclasses import dataclass
import subprocess
import sys
import time

import pytest

from woof.hex import global_door
from woof.hex.drivers import samehost_restart_v841 as restart


@dataclass
class _Config:
    config_dt: float = 360.0


def _host(work):
    return {"config": _Config(), "scalar_names": ["qv"], "physics_backend": "row",
            "constructor_receipt": {"p_top_seed": 30000.0, "init_path": f"/w/{work}/forecast.physics-init.nc"}}


def _ids(host, **kw):
    return restart.identity(host=host, grid_sha256="g", layouts_sha256="l", part_sha256="p", **kw)


def _checkpoint(identity):
    return {"schema": restart.SCHEMA, "identity": identity, "ranks": [], "step": 10,
            "valid_time": "t10", "dt_seconds": 360.0}


_SCHEDULE = {"capture_steps": [10], "steps": 20, "valid_times": {10: "t10"}}


def test_a_checkpoint_resumes_in_another_work_dir():
    written, here = _host("a"), _host("b")
    assert _ids(written) == _ids(here)
    assert restart.validate(_checkpoint(_ids(written)), expected=_ids(here), schedule=_SCHEDULE, rank_count=0) == 10


def test_a_checkpoint_written_before_still_resumes_where_it_was_written():
    host = _host("a")
    old = _ids(host, with_paths=True)
    assert old != _ids(host)
    assert restart.validate(_checkpoint(old), expected=_ids(host), schedule=_SCHEDULE, rank_count=0,
                            earlier=_ids(host, with_paths=True)) == 10


def test_another_constructor_value_is_still_refused():
    written, here = _host("a"), _host("a")
    here["constructor_receipt"]["p_top_seed"] = 25000.0
    with pytest.raises(ValueError, match="constructor_sha256"):
        restart.validate(_checkpoint(_ids(written)), expected=_ids(here), schedule=_SCHEDULE, rank_count=0)


class _Status:
    def __init__(self):
        self.notes = []

    def note(self, text):
        self.notes.append(text)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_resume_in_place_waits_for_the_follower(tmp_path):
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    (forecast / "checkpoint.f001.pkl").write_bytes(b"x")
    # a stand-in follower: the same argv words a store follower carries, alive for 3 s
    follower = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)", "store", str(forecast),
                                 "--follow"])
    try:
        time.sleep(0.3)
        assert follower.pid in global_door._live_followers(forecast)
        status = _Status()
        began = time.monotonic()
        command = global_door._resume_aside(["forecast", "--restart-from", str(forecast / "checkpoint.f001.pkl")],
                                            forecast, status)
        assert time.monotonic() - began >= 2.0
        assert follower.poll() is not None
        assert "waiting for the previous run's store follower" in status.notes[0]
        assert not forecast.exists() and "resumed-from-" in command[-1]
    finally:
        follower.kill()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_follower_that_does_not_end_is_named(tmp_path):
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    follower = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "store", str(forecast),
                                 "--follow"])
    try:
        time.sleep(0.3)
        with pytest.raises(global_door.GlobalDoorError, match=rf"store follower \(pid {follower.pid}\) is still"):
            global_door._wait_for_followers(forecast, _Status(), timeout=1.0, poll=0.2)
        assert forecast.exists()
    finally:
        follower.kill()


def test_no_follower_no_wait(tmp_path):
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    status = _Status()
    global_door._wait_for_followers(forecast, status, timeout=0.0)
    assert status.notes == []
