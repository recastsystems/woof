# SPDX-License-Identifier: Apache-2.0
"""--ocean-mode coupled takes a physics step that divides the coupling window, at the door, before the ocean is built.

THE BREAKAGE THIS PREVENTS (0.7.6 fold, 6 Dec 2026): ``woof hex global --row global-120km
--forecast-arg=--ocean-mode=coupled`` planned the row's 720 s step, built the ocean, and stopped inside the first
composite step on "CoupledOceanRefusal: the physics step 720 s does not divide the coupling window 900 s".  Now the
door's DEFAULT step moves to the largest step at or below it that divides the window (and the radiation interval):
450 s at 120 km; a step the caller names that does not divide it is refused before anything is built, naming the
steps that do.  A run without the coupled ocean plans exactly what it planned before.  CPU only, no card."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from woof.hex import global_door

from test_global_door import _args

COUPLED = "--forecast-arg=--ocean-mode=coupled"
ROWS = ("global-120km", "global-60km", "global-30km", "global-15km", "global-10km", "global-120km-morrison",
        "global-60km-morrison", "global-30km-morrison", "global-15km-morrison", "global-10km-morrison",
        "global-120km-high-top")
SUITES = (None, "gfs_v17", "mesoscale_reference")
#: The uncoupled plan's step on every global row and suite, as woof hex 0.7.6 planned it before the coupled step.
UNCOUPLED_STEP = {
    "global-120km": (720.0, 720.0, 600.0), "global-60km": (360.0, 360.0, 360.0),
    "global-30km": (180.0, 180.0, 180.0), "global-15km": (90.0, 90.0, 90.0), "global-10km": (60.0, 60.0, 60.0),
    "global-120km-morrison": (300.0, 720.0, 600.0), "global-60km-morrison": (300.0, 360.0, 360.0),
    "global-30km-morrison": (180.0, 180.0, 180.0), "global-15km-morrison": (90.0, 90.0, 90.0),
    "global-10km-morrison": (60.0, 60.0, 60.0), "global-120km-high-top": (600.0, 720.0, 600.0),
}


def _plan(tmp_path, monkeypatch, row, suite, *extra):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    named = (f"--forecast-arg=--physics-suite={suite}",) if suite else ()
    return global_door.plan(_args(tmp_path, "--row", row, "--hours", "6", *named, *extra))


def test_the_120km_row_coupled_takes_450_s_from_its_720_s_step(tmp_path, monkeypatch):
    value = _plan(tmp_path, monkeypatch, "global-120km", None, COUPLED)
    assert value["step"]["dt_seconds"] == 450.0
    moved = value["step"]["coupled_ocean_window"]
    assert moved["window_seconds"] == 900.0 and moved["default_step_seconds"] == 720.0
    assert value["history_every_minutes"] * 60 % 450 == 0


def test_a_named_window_moves_the_step_onto_it(tmp_path, monkeypatch):
    value = _plan(tmp_path, monkeypatch, "global-120km", "gfs_v17", COUPLED,
                  "--forecast-arg=--coupled-ocean-seconds=1800")
    assert value["step"]["dt_seconds"] == 600.0


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("suite", SUITES)
def test_every_global_row_coupled_takes_the_largest_step_that_divides_the_window(tmp_path, monkeypatch, row, suite):
    base = UNCOUPLED_STEP[row][SUITES.index(suite)]
    value = _plan(tmp_path, monkeypatch, row, suite, COUPLED)
    step = value["step"]["dt_seconds"]
    rad = 3600.0 if suite == "gfs_v17" or (suite is None and row in ("global-120km", "global-60km", "global-30km",
                                                                      "global-15km", "global-10km")) else None
    assert step <= base and 900.0 % step == 0.0, (row, suite, step)
    # the largest such step: nothing between it and the uncoupled step divides 900 s and the radiation interval
    for s in range(int(step) + 1, int(base) + 1):
        assert 900.0 % s != 0.0 or (rad is not None and rad % s != 0.0) or (rad is None and 1800.0 % s != 0.0)
    if base == step:
        assert "coupled_ocean_window" not in value["step"]
    else:
        assert value["step"]["coupled_ocean_window"]["step_seconds"] == step
    if "--dt" in value["commands"]["forecast"]:
        argv = value["commands"]["forecast"]
        assert 900.0 % float(argv[argv.index("--dt") + 1]) == 0.0


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("suite", SUITES)
def test_the_uncoupled_plan_is_unchanged_on_every_global_row(tmp_path, monkeypatch, row, suite):
    import woof.hex.ocean_coupled as oc

    def never(*a, **k):
        raise AssertionError("an uncoupled plan reached the coupled step")

    monkeypatch.setattr(oc, "coupled_step", never)
    monkeypatch.setattr(oc, "step_refusal", never)
    value = _plan(tmp_path, monkeypatch, row, suite)
    assert value["step"]["dt_seconds"] == UNCOUPLED_STEP[row][SUITES.index(suite)]
    assert "coupled_ocean_window" not in json.dumps(value)


def test_a_named_dt_that_does_not_divide_the_window_is_refused_before_anything_is_built(tmp_path, monkeypatch):
    with pytest.raises(global_door.GlobalDoorError) as caught:
        _plan(tmp_path, monkeypatch, "global-120km", None, COUPLED, "--forecast-arg=--dt=720")
    words = str(caught.value)
    assert "720 s does not divide the coupling window 900 s" in words
    assert "--forecast-arg=--dt=450" in words and "--forecast-arg=--dt=900" in words
    assert "Nothing was built" in words
    assert not (tmp_path / "run").exists() and not (tmp_path / "cache").exists()


def test_a_named_dt_that_divides_the_window_runs_as_given(tmp_path, monkeypatch):
    value = _plan(tmp_path, monkeypatch, "global-120km", None, COUPLED, "--forecast-arg=--dt=300")
    # the plan records the step the forecast door runs (def-u3, forecast_door_step): the named 300 s, beside the
    # row's 720 s it was computed from
    assert "--dt=300" in value["commands"]["forecast"] and value["step"]["dt_seconds"] == 300.0
    assert value["step"]["global_door_dt_seconds"] == 720.0
    assert "coupled_ocean_window" not in value["step"]


# -- the forecast door (woof hex forecast --ocean-mode coupled / woof.hex.ocean_coupled.forecast) ------------------
def test_the_forecast_doors_default_step_moves_onto_the_window_and_says_so(capsys):
    from woof.hex.ocean_coupled import coupled_step

    out = coupled_step({"dt_seconds": 720.0, "source": "mesh"}, 900.0, radiation_seconds=3600.0)
    assert out["dt_seconds"] == 450.0 and out["source"] == "mesh"
    line = capsys.readouterr().err.strip().splitlines()[0]
    assert line.startswith("woof hex: timestep 450 s, under the 720 s default step: the coupled ocean exchanges "
                           "every 900 s")
    # a capped default keeps its source, so the caps after it still read it as a default
    capped = coupled_step({"dt_seconds": 360.0, "source": "physics cap"}, 900.0, radiation_seconds=1800.0)
    assert capped["dt_seconds"] == 300.0 and capped["source"] == "physics cap"
    same = {"dt_seconds": 450.0, "source": "mesh"}
    assert coupled_step(same, 900.0, radiation_seconds=1800.0) == same


@pytest.mark.parametrize("source,flag", [("explicit", "--dt=450"), ("namelist", "config_dt=450")])
def test_the_forecast_door_refuses_a_named_step_off_the_window(source, flag):
    from woof.hex.ocean_coupled import CoupledOceanRefusal, coupled_step

    with pytest.raises(CoupledOceanRefusal, match="720 s does not divide the coupling window 900 s") as caught:
        coupled_step({"dt_seconds": 720.0, "source": source}, 900.0, radiation_seconds=3600.0)
    assert flag in str(caught.value)


def test_the_mpas_route_refuses_a_namelist_step_off_the_window_before_the_ocean(monkeypatch):
    from woof.hex import forecast_door
    from woof.hex.ocean_coupled import ENV

    monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "coupled")
    monkeypatch.setenv(ENV, json.dumps({"coupling_seconds": 900.0}))
    with pytest.raises(Exception, match="720 s does not divide the coupling window 900 s"):
        forecast_door.bind_native_step(SimpleNamespace(dt=None), "&nhyd_model\n config_dt = 720.0\n/\n")


def test_the_forecast_preflight_reads_no_step_from_auto(monkeypatch):
    """--dt auto (or row) is the door's own step, moved onto the window below; the preflight no longer stops on
    float('auto')."""
    from woof.hex import forecast_door
    import woof.hex.ocean_coupled as oc

    class Stop(Exception):
        pass

    seen = []

    def preflight(dt_seconds=None):
        seen.append(dt_seconds)
        raise Stop()

    monkeypatch.setenv("WOOF_HEX_OCEAN_MODE", "coupled")
    monkeypatch.setattr(oc, "door_preflight", preflight)
    for dt, passed in (("auto", None), ("row", None), (None, None), ("450", "450")):
        with pytest.raises(Stop):
            forecast_door._run_forecast(SimpleNamespace(dt=dt))
        assert seen.pop() == passed


def test_the_nearest_steps_divide_the_window_and_the_radiation_interval():
    from woof.hex.ocean_coupled import nearest_window_steps, window_steps

    assert nearest_window_steps(720.0, 900.0) == [450.0, 900.0]
    assert nearest_window_steps(360.0, 900.0, 1800.0) == [300.0, 450.0]
    assert window_steps(900.0, 3600.0)[:4] == [900.0, 450.0, 300.0, 225.0]
