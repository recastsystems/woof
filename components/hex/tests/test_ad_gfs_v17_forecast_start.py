# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 derivative window steps the forecast's own start (woof.hex.ad.gfs_v17_forecast_start).

THE BREAKAGE THIS PREVENTS: the window assembled a dycore of its own (its own levels with the init interpolated
onto them, vertical wind, ozone and TKE at zero, no horizontal mixing, another species order) and never handed the
TKE tracer to the physics, so its forward was another model than the forecast the derivative is said to be of: at
60 km the two differed by more than 1 % in pressure in 34,881 of 163,842 columns at the first hand-over.

What is checked here, without a card: the window's dycore comes from the forecast door and nowhere else; the plan's
forecast command is replayed with this machine's files and no stepping words; the door is stopped exactly at the
driver's first step and left as it was; every tracer of the forecast's species row has a tendency slot.  The
real-case proof is tools/ad/gfs_v17_mp_post_check.py --dump-pool with tools/ad/gfs_v17_forecast_pool_compare.py
against the forecast door's own checkpoints (120 km and 60 km)."""
from __future__ import annotations

import inspect
import json
import sys
import types

import pytest

FORECAST_ROW = ("qv", "qc", "qr", "qi", "qs", "qg", "nr", "ni", "tke_edmf", "o3mr")


def _plan(tmp_path, static_exists=True):
    grid = tmp_path / "mesh" / "x1.40962.grid.nc"
    grid.parent.mkdir()
    grid.write_bytes(b"g")
    static = tmp_path / "mesh" / "x1.40962.native.static.nc"
    if static_exists:
        static.write_bytes(b"s")
    run = tmp_path / "run"
    (run / "init").mkdir(parents=True)
    init = run / "init" / "init.nc"
    init.write_bytes(b"i")
    words = ["forecast", "--mesh", "hex-x1.40962-native", "--grid", "/elsewhere/x1.40962.grid.nc",
             "--static", str(static) if static_exists else "/elsewhere/x1.40962.native.static.nc",
             "--init", "/elsewhere/init.nc", "--start-time", "2024-05-21_00:00:00", "--hours", "24",
             "--history-every-minutes", "60", "--out", "/elsewhere/forecast", "--scratch", "/elsewhere/scratch",
             "--no-products", "--waves", "off", "--physics-suite=gfs_v17", "--radiation-seconds=3600",
             "--checkpoint-hours=0.2,0.4", "--samehost-devices", "0,1", "--memory-margin", "0.9"]
    (run / "global-plan.json").write_text(json.dumps({"commands": {"forecast": words}}), encoding="utf-8")
    return grid, static, init, run


def test_the_door_builds_its_dycore_from_the_forecast_door_and_assembles_none_of_its_own():
    from woof.hex.ad import gfs_v17_door as G
    text = inspect.getsource(G.Run.build)
    assert "build_column_coupled_dycore" not in text
    assert "FS.hand_over(FS.forecast_command(" in text and "FS.build_dycore(handed)" in text
    assert "FS.door_environment(plan" in text
    assert "is not inside a" in text          # a bare init with no run folder plan is refused by name


def test_the_plan_is_found_beside_the_init_or_one_folder_up(tmp_path):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    _grid, _static, init, run = _plan(tmp_path)
    assert FS.find_plan(init) == run / "global-plan.json"
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "init.nc").write_bytes(b"i")
    assert FS.find_plan(flat / "init.nc") is None
    (flat / "global-plan.json").write_text("{}", encoding="utf-8")
    assert FS.find_plan(flat / "init.nc") == flat / "global-plan.json"


def test_the_forecast_command_keeps_the_plans_words_and_takes_this_machines_files(tmp_path):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    grid, static, init, run = _plan(tmp_path)
    out = tmp_path / "out" / "forecast-start"
    cmd = FS.forecast_command(run / "global-plan.json", grid=grid, init=init, out=out, seconds=1440.0)
    assert cmd[0] == "forecast"
    for kept in ("--mesh", "hex-x1.40962-native", "--start-time", "2024-05-21_00:00:00", "--no-products",
                 "--physics-suite=gfs_v17", "--radiation-seconds=3600"):
        assert kept in cmd
    assert cmd.count("--no-store") == 1      # nothing is stepped, so nothing is kept hour by hour
    value = lambda flag: cmd[cmd.index(flag) + 1]
    assert (value("--grid"), value("--static"), value("--init")) == (str(grid), str(static), str(init))
    assert (value("--out"), value("--scratch")) == (str(out / "forecast"), str(out / "scratch"))
    assert float(value("--hours")) == pytest.approx(0.4) and float(value("--history-every-minutes")) == 24.0
    for flag in ("--grid", "--static", "--init", "--out", "--scratch", "--hours", "--history-every-minutes"):
        assert cmd.count(flag) == 1
    joined = " ".join(cmd)
    for gone in ("checkpoint", "samehost", "memory-margin", "/elsewhere", "0,1"):
        assert gone not in joined


def test_a_static_file_named_on_another_machine_is_looked_for_beside_the_grid(tmp_path):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    grid, static, init, run = _plan(tmp_path, static_exists=False)
    with pytest.raises(FS.ForecastStartError, match="no static file"):
        FS.forecast_command(run / "global-plan.json", grid=grid, init=init, out=tmp_path / "o", seconds=720.0)
    static.write_bytes(b"s")
    cmd = FS.forecast_command(run / "global-plan.json", grid=grid, init=init, out=tmp_path / "o", seconds=720.0)
    assert cmd[cmd.index("--static") + 1] == str(static)


def test_a_plan_with_an_inner_microphysics_step_is_refused_by_name(tmp_path):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    grid, _static, init, run = _plan(tmp_path)
    plan = run / "global-plan.json"
    value = json.loads(plan.read_text(encoding="utf-8"))
    value["commands"]["forecast"] += ["--physics", "tempo_inner_seconds=90"]
    plan.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(FS.ForecastStartError, match="inner step .tempo_inner_seconds=90."):
        FS.forecast_command(plan, grid=grid, init=init, out=tmp_path / "o", seconds=720.0)


def test_a_plan_without_a_forecast_command_is_refused_by_name(tmp_path):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    plan = tmp_path / "global-plan.json"
    plan.write_text(json.dumps({"commands": {"forecast": []}}), encoding="utf-8")
    with pytest.raises(FS.ForecastStartError, match="names no forecast command"):
        FS.forecast_command(plan, grid=tmp_path / "g", init=tmp_path / "i", out=tmp_path / "o", seconds=720.0)


def test_the_door_gets_the_runs_mesh_rows_as_the_global_door_gives_them(tmp_path, monkeypatch):
    import os
    from woof.hex.ad import gfs_v17_forecast_start as FS
    grid, _static, _init, run = _plan(tmp_path)
    plan = run / "global-plan.json"
    monkeypatch.setenv("WOOF_HEX_MESH_ROWS", "/already/rows.json")
    env = FS.door_environment(plan, grid)
    assert env == {"WOOF_HEX_MESH_ROWS": "/already/rows.json", "WOOF_HEX_OBSERVATION_SCORING": "off"}
    beside = grid.parent / "mesh-rows.json"
    beside.write_text("[]", encoding="utf-8")
    assert FS.door_environment(plan, grid)["WOOF_HEX_MESH_ROWS"] == os.pathsep.join([str(beside), "/already/rows.json"])
    own = run / "rows.json"
    own.write_text("[]", encoding="utf-8")
    value = json.loads(plan.read_text(encoding="utf-8"))
    value["paths"] = {"mesh_rows": str(own)}
    plan.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.delenv("WOOF_HEX_MESH_ROWS")
    assert FS.door_environment(plan, grid)["WOOF_HEX_MESH_ROWS"] == str(own)


def _fake_door(monkeypatch, handler):
    """A forecast door whose parser takes --out/--scratch and whose handler is ``handler``; a driver module with a
    real ``execute_forecast`` attribute to stop at."""
    from woof.hex import forecast_door as FD
    driver = types.ModuleType("woof.hex.drivers.run_cuda_v841_forecast")
    driver.execute_forecast = lambda **words: "stepped"
    monkeypatch.setitem(sys.modules, "woof.hex.drivers.run_cuda_v841_forecast", driver)

    def add(commands):
        parser = commands.add_parser("forecast")
        parser.add_argument("--out")
        parser.add_argument("--scratch")
        parser.set_defaults(handler=handler)
    monkeypatch.setattr(FD, "add_forecast_parser", add)
    return driver


def test_the_door_is_stopped_at_the_drivers_first_step_and_left_as_it_was(tmp_path, monkeypatch):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    seen = {}

    def handler(arguments):
        import importlib
        driver = importlib.import_module("woof.hex.drivers.run_cuda_v841_forecast")
        seen["out"] = arguments.out
        import os
        seen["rows"] = os.environ.get("WOOF_HEX_MESH_ROWS")
        from woof.hex import forecast_door as door
        # the forecast's own card admission does not refuse the window's start (the window takes none of it)
        seen["verdict"] = door.admit_device(mesh="m", cells=10)
        try:
            driver.execute_forecast(host={"scalar_names": FORECAST_ROW}, cache_root="cache", arwen_checkout="here")
        except Exception:      # the door wraps a driver's errors; what is handed back must pass through it
            raise AssertionError("the hand-back was caught as an error")
        return 0
    driver = _fake_door(monkeypatch, handler)
    from woof.hex import forecast_door as door

    def short(**words):
        seen["asked"] = words
        return door.AdmissionVerdict(admitted=False, mesh="m", cells=10, predicted_bytes=9, headroom_bytes=1,
                                     required_bytes=10, free_bytes=5, total_bytes=20, shortfall_bytes=5,
                                     fitted_cells=5, alternatives=(), model_provenance="test")
    monkeypatch.setattr(door, "admit_device", short)
    stepped = driver.execute_forecast
    old = tmp_path / "forecast"
    old.mkdir()
    (old / "stale").write_text("x", encoding="utf-8")
    import os
    monkeypatch.setenv("WOOF_HEX_MESH_ROWS", "outer")
    seen_env = {}
    real = driver.execute_forecast
    words = FS.hand_over(["forecast", "--out", str(old), "--scratch", str(tmp_path / "scratch")],
                         {"WOOF_HEX_MESH_ROWS": "rows-of-the-run", "WOOF_HEX_OBSERVATION_SCORING": "off"})
    assert os.environ["WOOF_HEX_MESH_ROWS"] == "outer" and "WOOF_HEX_OBSERVATION_SCORING" not in os.environ
    del seen_env, real
    assert words["host"]["scalar_names"] == FORECAST_ROW and words["cache_root"] == "cache"
    assert driver.execute_forecast is stepped          # the driver steps again for whoever calls it next
    assert seen["out"] == str(old) and not old.exists()   # this window's earlier start is gone before the door runs
    assert seen["rows"] == "rows-of-the-run"              # the door ran with the run's mesh rows
    assert seen["verdict"].admitted is True and seen["verdict"].free_bytes == 5 and seen["asked"] == {"mesh": "m", "cells": 10}
    assert door.admit_device is short                    # the door's own admission is put back


def test_a_door_that_ends_before_its_drivers_first_step_is_refused_and_the_driver_restored(tmp_path, monkeypatch):
    from woof.hex.ad import gfs_v17_forecast_start as FS
    driver = _fake_door(monkeypatch, lambda arguments: 2)
    stepped = driver.execute_forecast
    with pytest.raises(FS.ForecastStartError, match="returned 2 before its driver reached the first step"):
        FS.hand_over(["forecast", "--out", str(tmp_path / "f"), "--scratch", str(tmp_path / "s")])
    assert driver.execute_forecast is stepped

    def refusing(arguments):
        raise RuntimeError("the door refused")
    driver = _fake_door(monkeypatch, refusing)
    stepped = driver.execute_forecast
    with pytest.raises(RuntimeError, match="the door refused"):
        FS.hand_over(["forecast", "--out", str(tmp_path / "f"), "--scratch", str(tmp_path / "s")])
    assert driver.execute_forecast is stepped


def test_every_tracer_of_the_forecasts_species_row_has_a_tendency_slot():
    from woof.hex.ad import external_tendency as ET
    from woof.hex.ad import gfs_v17_coupled as C
    slots = [C.FIELD_OF_SCALAR.get(name, name) for name in FORECAST_ROW]
    assert all(slot in ET.FIELDS for slot in slots), slots
    assert sorted(slots) == sorted(f for f in ET.FIELDS if f not in ("theta", "u", "v"))
    text = inspect.getsource(C.CoupledGfsV17Adjoint._run_dynamics_step_with_ext)
    assert "FIELD_OF_SCALAR.get(nm, nm) in ET.FIELDS" in text


def test_the_radii_handed_to_radiation_are_rounded_as_the_forecasts_state_arrays_hold_them():
    from woof.hex.ad import gfs_v17_window as W
    text = inspect.getsource(W.WindowPhysics._record_radii)
    assert "y[i].astype(cp.float32).astype(cp.float64)" in text
    assert "self.radii = {name: cp.ascontiguousarray(y[i]) for" not in text


def test_the_radii_see_the_forecasts_binary32_theta_and_tempos_own_binary32_exner():
    from woof.hex.ad import gfs_v17_window as W
    text = inspect.getsource(W.WindowPhysics._radii_inputs)
    assert "th = (T / ex).astype(cp.float32).astype(cp.float64)" in text
    assert ".rt.exner(p32, pii32)" in text and "pii = pii32.astype(cp.float64)" in text
    assert "** float(K.RCP)" not in text


def test_the_temperature_handed_to_the_physics_is_the_binary64_product_the_forecast_host_forms():
    from woof.hex.ad import gfs_v17_coupled as C
    text = inspect.getsource(C.CoupledGfsV17Adjoint._prepare_atm_scal)
    assert "temp = WR.host_temperature(prepared.th_p, prepared.pi_p)" in text
    assert "temp = prepared.th_p * prepared.pi_p" not in text
    # the kernel is the host statement in binary64 (tests/test_ad_window_rules.py holds its words to the host's)
    from woof.hex.ad import window_rules as WR
    assert "__dmul_rn(theta[i], exner[i])" in WR.HOST_TEMPERATURE_SOURCE
    assert "const double* theta" in WR.HOST_TEMPERATURE_SOURCE


def test_the_first_step_reads_the_diagnostics_the_start_was_loaded_with_in_the_forward_and_every_replay():
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad import gfs_v17_door as G
    from woof.hex.ad import gfs_v17_window as W
    rebuild = "self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()"
    rec = inspect.getsource(C.CoupledGfsV17Adjoint.record_forward)
    assert rec.index(rebuild) < rec.index("self._pin_start(0)") < rec.index("for k in range(self.nsteps)")
    # every rebuild inside a replay of the dynamics or the preparation is followed by the pin of step 1
    for method, sites in ((C.CoupledGfsV17Adjoint.run_tl, 2), (C.CoupledGfsV17Adjoint.run_ad, 2), (W.Window.run_ad, 2)):
        lines = [line.strip() for line in inspect.getsource(method).splitlines()]
        at = [i for i, line in enumerate(lines) if line == rebuild]
        assert len(at) == sites, (method.__qualname__, len(at))
        assert all(lines[i + 1] == "self._pin_start(k)" for i in at), method.__qualname__
    pin = inspect.getsource(C.CoupledGfsV17Adjoint._pin_start)
    assert "k == 0 and self.start_saved is not None" in pin
    # a nudged start keeps the same offset, and the door asks for all of it
    fwd = inspect.getsource(W.Window._forward_from)
    assert fwd.index(rebuild) < fwd.index("self._offset_start()") < fwd.index("for k in range(int(nsteps))")
    assert "self.window.use_start_diagnostics()" in inspect.getsource(G.Run.build)


def test_a_nudged_start_moves_its_rebuilt_diagnostics_by_the_recorded_starts_offset():
    import numpy as np
    from woof.hex.ad import gfs_v17_window as W

    class Saved:
        theta_m = np.array([1.0, 2.0, 3.0], np.float32)

    class Fake:
        start_offset = {"theta_m": np.array([0.5, 0.0, -1.0], np.float64)}
        dycore = type("D", (), {"atmosphere": type("A", (), {"saved": Saved})})
    cp = type("cp", (), {"float64": np.float64, "asarray": staticmethod(lambda v, dtype=None: np.asarray(v, dtype))})
    real, W._cp = W._cp, lambda: cp
    try:
        W.Window._offset_start(Fake)
        assert Saved.theta_m.tolist() == [1.5, 2.0, 2.0] and Saved.theta_m.dtype == np.float32
        Fake.start_offset = None
        W.Window._offset_start(Fake)
        assert Saved.theta_m.tolist() == [1.5, 2.0, 2.0]
    finally:
        W._cp = real
