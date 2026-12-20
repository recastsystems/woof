"""The gfs_v17 start takes a run's own land when it is made from one of that run's frames (woof.hex.gfs_v17_start)."""
from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
engine = pytest.importorskip("woof.gfs_v17_start")

from woof.hex import gfs_v17_start as S

N = 6   # land, land that froze over in the frame, ice, thin ice, open water, frozen ground
KIND = np.array([1, 1, 2, 2, 0, 1.0])


def _start(path):
    """A gfs_v17 start file of six cells with every field the run's land touches."""
    rng = np.random.default_rng(3)
    one = {"gfs_slmsk": KIND, "gfs_landfrac": (KIND == 1) * 1.0, "gfs_vtype": np.where(KIND == 1, 10.0, 0.0),
           "gfs_stype": np.where(KIND == 1, 3.0, 0.0), "gfs_fice": np.where(KIND == 2, [0, 0, 0.9, 0.3, 0, 0], 0.0),
           "gfs_canopy": np.zeros(N), "gfs_tg3": np.full(N, 281.0), "gfs_snowd": np.zeros(N), "gfs_weasd": np.zeros(N)}
    for name in ("gfs_tsfcl", "gfs_tsfc", "gfs_tsfco", "gfs_tisfc"):
        one[name] = np.full(N, 271.4)
    for k in range(1, 5):
        one[f"gfs_stc{k}"] = np.full(N, 280.0)
        one[f"gfs_smc{k}"] = np.full(N, 0.30)
        one[f"gfs_slc{k}"] = np.array([0.30, 0.30, 0.30, 0.30, 0.30, 0.15])
    for name in engine.NOAHMP_SCALARS:
        one["gfs_" + name] = rng.random(N)
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", N)
        for name, value in one.items():
            d.createVariable(name, "f8", ("nCells",))[:] = value
        for name, m in engine.NOAHMP_LAYERED:
            if f"z{m}" not in d.dimensions:
                d.createDimension(f"z{m}", m)
            d.createVariable("gfs_" + name, "f8", ("nCells", f"z{m}"))[:] = rng.random((N, m))


def _read(path):
    with netCDF4.Dataset(path) as d:
        return {k: np.array(v[:]) for k, v in d.variables.items()}


def _cold_start(inputs, table, month, precision="double"):
    """The engine's Noah-MP cold start, which runs on a card, stood in for: it says what it was handed."""
    assert month == 12
    out = {k: np.array(inputs[k]) for k in ("stc", "smc", "slc", "weasd")}
    out.update({k: np.array(inputs["tsfcl"]) for k in engine.NOAHMP_SCALARS})
    out.update({k: np.tile(inputs["tsfcl"], (m, 1)) for k, m in engine.NOAHMP_LAYERED})
    return {**out, "errflg": 0}


def test_the_start_takes_the_runs_land(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (120 km, 19 Dec 2026): a window at 21Z opened on the 00Z analysis's land, 7.8 K off at
    the skin."""
    start = tmp_path / "start.nc"
    _start(start)
    before = _read(start)
    surface = tmp_path / S.RUN_SURFACE_FILE
    np.savez(surface, tsk=np.array([295.0, 270.0, 262.0, 268.0, 272.0, 268.0]),
             soil_temperature=np.tile([[290.0, 286.0, 283.0, 281.0]], (N, 1)) - np.array([0, 0, 0, 0, 0, 20.0])[:, None],
             soil_water=np.full((N, 4), 0.20), snow_water_mm=np.array([0, 0, 0, 0, 0, 12.0]),
             snow_depth_m=np.array([0, 0, 0, 0, 0, 0.06]), ice_fraction=np.array([0, 0.4, 0.9, 0.3, 0, 0]),
             xland=np.array([1, 1, 1, 1, 2, 1.0]))
    monkeypatch.setattr(engine, "noahmp_cold_start", _cold_start)
    monkeypatch.setattr(engine, "read_noahmp_table", lambda path: {"smcmax": np.full(19, 0.45), "isurban": 13, "isice": 15})
    said = S.apply_run_surface(start, surface, tmp_path / "table", 12)
    after = _read(start)
    assert after["gfs_stc1"].tolist() == [290.0, 280.0, 280.0, 280.0, 280.0, 270.0]
    assert after["gfs_tsfcl"].tolist() == [295.0, 271.4, 271.4, 271.4, 271.4, 268.0]
    assert np.allclose(after["gfs_slc1"], [0.20, 0.30, 0.30, 0.30, 0.30, 0.10])   # thawed: all liquid; frozen: the start's share
    assert after["gfs_snowd"][5] == 60.0 and after["gfs_weasd"][5] == 12.0
    assert after["gfs_tgxy"][0] == 295.0 and after["gfs_tsnoxy"][5].tolist() == [268.0] * 3
    assert np.allclose(after["gfs_tisfc"][2], (262.0 - 0.1 * 271.4) / 0.9)
    for name, values in before.items():       # open water, thin ice and the land that froze over keep the start's
        assert np.array_equal(after[name][[1, 3, 4]], values[[1, 3, 4]]), name
    assert (said["land_cells_set"], said["land_cells_left"], said["ice_cells_set"], said["ice_cells_left"]) == (2, 1, 1, 1)


def test_a_start_with_no_run_behind_it_is_not_read_twice(tmp_path):
    """No file beside the init: nothing is opened, so every ordinary start is the bytes it was."""
    start = tmp_path / "start.nc"
    _start(start)
    held = start.read_bytes()
    assert S.apply_run_surface(start, tmp_path / S.RUN_SURFACE_FILE, tmp_path / "table", 12) is None
    assert start.read_bytes() == held
