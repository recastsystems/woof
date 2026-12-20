"""gfs_v17 runs GFS v17's hourly radiation (fhswr = fhlwr = 3600) when the user names no interval.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.0, 1 Dec 2026): ``--physics-suite gfs_v17`` ran its radiation group every
1800 s, the doors' MPAS default, unless ``--radiation-seconds 3600`` was also given, while the suite's row, the run
plan and the docs say it runs every hour; the global door's plan at 120 km took 600 s, not 720 s.  The interval is the
row's data (``radiation_seconds``); a named interval still decides, and no other suite's step moves."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.hex import forecast_door as door
from woof.hex import global_door
from woof.hex.physics_suites import load_table

from test_global_door import _args


def test_the_gfs_v17_row_declares_hourly_radiation_and_no_other_row_does():
    from woof.hex.physics_suites import suite_radiation_seconds

    rows = {row["name"]: row for row in load_table()["suites"]}
    assert suite_radiation_seconds("gfs_v17") == 3600.0
    assert rows["gfs_v17"]["gfs_v17_namelist"]["fhswr"]["value"] == 3600.0
    assert rows["gfs_v17"]["gfs_v17_namelist"]["fhlwr"]["value"] == 3600.0
    for name in rows:
        if name != "gfs_v17":
            assert suite_radiation_seconds(name) is None, name
    assert suite_radiation_seconds(None) is None and suite_radiation_seconds("no-such-suite") is None


@pytest.mark.parametrize("extra,step", [
    ((), 720.0),                                              # the suite's own hourly radiation
    (("--forecast-arg=--radiation-seconds=3600",), 720.0),    # the same, named
    (("--forecast-arg=--radiation-seconds=1800",), 600.0),    # a named interval still decides
])
def test_the_global_plan_takes_the_gfs_v17_step_from_hourly_radiation(tmp_path, monkeypatch, extra, step):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = global_door.plan(_args(tmp_path, "--row", "global-120km", "--hours", "6",
                                   "--forecast-arg=--physics-suite=gfs_v17", *extra))
    assert value["step"]["dt_seconds"] == step


def test_another_suite_keeps_the_doors_default_interval(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = global_door.plan(_args(tmp_path, "--row", "global-120km", "--hours", "6",
                                   "--forecast-arg=--physics-suite=arwen_mpas_column"))
    assert value["step"]["mesh_dt_seconds"] == 600.0


def test_the_forecast_door_gives_gfs_v17_its_rows_hourly_radiation():
    assert door.default_radiation_seconds(SimpleNamespace(suite="gfs_v17")) == 3600.0


def test_every_other_forecast_keeps_mpas_default_interval():
    assert door.default_radiation_seconds(None) == 1800.0                       # MPAS route / bare door
    for suite in ("arwen_mpas_column", "tempo_edmf", "rrfs_v2_dev", "arwen_thompson_column"):
        assert door.default_radiation_seconds(SimpleNamespace(suite=suite)) == 1800.0, suite


def test_a_named_interval_gfs_v17_does_not_take_is_said():
    """woof's GFS v17 group calls its radiation hourly whatever the door names: the run says so (silent in 0.7.7)."""
    from woof.hex import forecast_door as door

    line = door.fixed_radiation_notice(SimpleNamespace(suite="gfs_v17"), 1800.0)
    assert "calls its radiation every 3600 s" in line and "interval of 1800 s does not change that" in line
    assert door.fixed_radiation_notice(SimpleNamespace(suite="gfs_v17"), 3600.0) is None
    for suite in ("tempo_edmf", "hrrrv5", None):
        assert door.fixed_radiation_notice(SimpleNamespace(suite=suite), 900.0) is None, suite
    assert door.fixed_radiation_notice(None, 900.0) is None
