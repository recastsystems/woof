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
    (("--forecast-arg=--radiation-seconds=1800",), 720.0),    # the step divides the hour, whatever the radiation interval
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
    assert value["step"]["mesh_dt_seconds"] == 720.0


def test_the_forecast_door_gives_gfs_v17_its_rows_hourly_radiation():
    assert door.default_radiation_seconds(SimpleNamespace(suite="gfs_v17")) == 3600.0


def test_every_other_forecast_keeps_mpas_default_interval():
    assert door.default_radiation_seconds(None) == 1800.0                       # MPAS route / bare door
    for suite in ("arwen_mpas_column", "tempo_edmf", "rrfs_v2_dev", "arwen_thompson_column"):
        assert door.default_radiation_seconds(SimpleNamespace(suite=suite)) == 1800.0, suite


class _Host:
    """The engine's GFS host as far as the period goes: a pool of values read at every step."""

    def __init__(self, dt=360.0):
        self.dt, self.kdt = dt, 0
        self.f = {"period_of_shortwave_radiation_calls": 3600.0, "period_of_longwave_radiation_calls": 3600.0,
                  "number_of_timesteps_between_shortwave_radiation_calls": 10,
                  "number_of_timesteps_between_longwave_radiation_calls": 10}

    def step(self):
        self.kdt += 1
        n = int(round(self.f["period_of_shortwave_radiation_calls"] / self.dt))
        return n <= 1 or self.kdt % n == 1


class _Seam:
    _gfs_group, _gfs_host = True, None

    def _run_gfs_group(self, **inputs):
        return self._gfs_host.step()


def test_a_named_interval_is_the_one_gfs_v17s_radiation_runs_on(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (0.7.0 to 0.7.13): the interval was read, checked and printed, and the GFS radiation still
    ran hourly."""
    from woof.hex import gfs_v17_radiation_period as period, moving_gfs_v17

    def build(seam):
        if seam._gfs_host is None:
            seam._gfs_host = _Host()
        return seam._gfs_host

    monkeypatch.setattr(moving_gfs_v17, "build_host", build)
    seam = _Seam()
    assert period.install(seam, 1800.0)
    assert [n for n in range(1, 21) if seam._run_gfs_group()] == [1, 6, 11, 16]           # every 1800 s at 360 s
    assert set(seam._gfs_host.f.values()) == {1800.0, 5}
    seam._gfs_host = None                                                                 # a resume builds the host again
    assert [n for n in range(1, 13) if seam._run_gfs_group()] == [1, 6, 11]
    # A step that does not divide the interval: the nearest whole number of steps, and the sun averaged over that time.
    host = _Host(dt=720.0)
    period.set_period(host, 1800.0)
    assert set(host.f.values()) == {1440.0, 2}
    # The default is the engine's own path, untouched, and so is any other suite.
    plain = _Seam()
    assert not period.install(plain, 3600.0) and "_run_gfs_group" not in vars(plain)
    assert not period.install(SimpleNamespace(_gfs_group=False), 900.0)


def test_the_suite_backend_hands_the_seam_its_interval():
    import inspect

    from woof.hex.cuda_suite_physics_v841 import PersistentSuiteCudaPhysicsBackendV841 as Backend

    assert 'gfs_v17_radiation_period.install(seam, float(kwargs["radiation_seconds"]))' in inspect.getsource(Backend._new_seam)


def test_the_pbl_cadence_help_and_manual_name_the_radiation_interval_a_run_takes():
    """The --pbl-cadence help and the manual said radiation keeps "its own 600 s cadence"; a run that names no interval
    takes 30 minutes at 5 km and coarser, 10 to 15 minutes below, and an hour with gfs_v17."""
    from pathlib import Path

    from woof.hex import cli, mpas_defaults
    from woof.hex.physics_suites import suite_radiation_seconds

    assert mpas_defaults.radiation_seconds_for(60_000.0) == 1800.0
    assert 600.0 <= mpas_defaults.radiation_seconds_for(3_000.0) <= 900.0
    assert suite_radiation_seconds("gfs_v17") == 3600.0
    parser = cli.build_parser("forecast")
    (forecast,) = [action.choices["forecast"] for action in parser._actions if getattr(action, "choices", None)
                   and "forecast" in action.choices]
    (cadence,) = [action for action in forecast._actions if "--pbl-cadence" in action.option_strings]
    words = " ".join(cadence.help.split())
    assert "600 s" not in words
    assert "30 minutes at 5 km and coarser, 10 to 15 minutes on finer meshes, hourly with gfs_v17" in words
    manual = " ".join((Path(__file__).resolve().parents[1] / "docs" / "manual" / "06-forecast.md").read_text().split())
    assert "600 s cadence" not in manual
    assert "30 minutes at 5 km and coarser, 10 to 15 minutes on finer meshes and hourly with `gfs_v17`" in manual
