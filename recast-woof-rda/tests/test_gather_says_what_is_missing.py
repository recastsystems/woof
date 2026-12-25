"""A radar that could not be listed is named, stations are asked for to the end, and a time without a zone is UTC."""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time

import pytest
import requests

from test_damaged_radar_file import gather  # noqa: F401  (a gather without a network)
from woof_rda.obs import build_cycle_obs as B


def test_a_radar_whose_files_were_not_listed_is_named(gather, monkeypatch, capsys):  # noqa: F811
    raw, names, serve, asked, seen, run = gather
    listed = B.s3_list_all

    def busy(sess, bucket, prefix):
        if "/KAMX/" in prefix:
            raise requests.exceptions.HTTPError("503 Slow Down")
        return listed(sess, bucket, prefix)

    monkeypatch.setattr(B, "s3_list_all", busy)
    monkeypatch.setattr(B, "find_covering_radars_for_box", lambda *a, **k: [("KTBW", 1.0), ("KAMX", 2.0)])
    # the fixture asks for one radar; here both are wanted
    rec = B.build_archive_cycle_obs(t0_dt=dt.datetime(2025, 8, 5, 23, 15, tzinfo=dt.timezone.utc), bounds_wesn=(-83.2, -81.8, 27.2, 28.4),
                                    out_dir=raw.parents[1], window_min=15, cadence_min=15, use_hrrr_bg=False)
    assert rec["n_volumes_processed"] == 3
    assert [r["file"] for r in rec["volumes_left_out"]] == ["all files of KAMX on 2025-08-05"]
    assert "KAMX" in capsys.readouterr().err


class Archive:
    """Answers every state at once with five stations; the first ten states are turned away ``fails`` times."""

    def __init__(self, first, fails, how):
        self.first, self.fails, self.how, self.asked = set(first), fails, how, 0

    def get(self, url, **kw):
        states = re.findall(r"network=(\w\w)_ASOS", url)
        if set(states) & self.first and self.asked < self.fails:
            self.asked += 1
            if self.how == "drop":
                raise requests.exceptions.ConnectionError("dropped")
            raise requests.exceptions.RetryError("too many 429 error responses")
        rows = "".join(f"{s}{i:02d},2024-05-21 18:10,-95.0,41.0,300.0,80.0,60.0,180,10,29.9,M\n" for s in states for i in range(5))
        text = "station,valid,lon,lat,elevation,tmpf,dwpf,drct,sknt,alti,mslp\n" + rows
        return type("R", (), {"text": text, "status_code": 200, "raise_for_status": lambda self: None})()


@pytest.mark.parametrize("how", ["drop", "429"])
def test_old_days_are_asked_for_as_long_as_there_is_time(tmp_path, monkeypatch, how):
    box = (-101.17, -87.75, 36.26, 46.34)
    now = [time.time()]
    monkeypatch.setattr(B, "time", type("T", (), {"time": staticmethod(lambda: now[0]), "sleep": staticmethod(lambda s: now.__setitem__(0, now[0] + s))}))
    states = B.select_states_for_bounds(*box)
    sess = Archive(states[:10], 7, how)
    out = B.fetch_and_build_surface_obs(sess, tmp_path, dt.datetime(2024, 5, 21, 18, 15, tzinfo=dt.timezone.utc), 15, box[2], box[3], box[0], box[1])
    assert out["n_total_stations_reported"] == 5 * len(states) and out["states"]["no_answer"] == []


def test_an_archive_that_never_answers_ends_with_the_time(tmp_path, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(B, "time", type("T", (), {"time": staticmethod(lambda: now[0]), "sleep": staticmethod(lambda s: now.__setitem__(0, now[0] + s))}))
    t = now[0]
    out = B.fetch_and_build_surface_obs(Archive(B.CONUS_STATE_BOUNDS, 10 ** 6, "drop"), tmp_path, dt.datetime(2024, 5, 21, 18, 15, tzinfo=dt.timezone.utc),
                                        15, 27.0, 29.0, -83.0, -81.0)
    assert out["n_total_stations_reported"] == 0 and now[0] - t <= B.STATION_TOTAL_S + 1.0


@pytest.mark.parametrize("text, hour", [("2026-08-20T17:15", 17), ("2026-08-20T17:15:00Z", 17), ("2026-08-20T17:15-07:00", 24)])
def test_a_time_without_a_zone_is_utc_on_every_machine(tmp_path, monkeypatch, text, hour):
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    try:
        got = []
        monkeypatch.setattr(B, "build_archive_cycle_obs", lambda **k: got.append(k["t0_dt"]) or {})
        monkeypatch.setattr(sys, "argv", ["build-obs", "--t0", text, "--bounds=-84,-80,26,30", "--out-dir", str(tmp_path)])
        assert B.main() == 0
        assert got == [dt.datetime(2026, 8, 20, tzinfo=dt.timezone.utc) + dt.timedelta(hours=hour, minutes=15)]
    finally:
        monkeypatch.undo()
        time.tzset()
