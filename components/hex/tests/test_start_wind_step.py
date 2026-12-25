"""Row 697 of the 20 Dec 2026 list: on a mesh with pinched cells the plan stated a 12.45 s limit and the forecast ran
18 s, past its own estimate for winds above 86 m/s, reading no wind of the case. The forecast takes its step from its
start's strongest wind, and a plan never prints a limit its step breaks."""
from __future__ import annotations

import numpy as np
from netCDF4 import Dataset

from woof.hex import start_wind
from woof.hex.mesh_ask import price_lines


def mesh_and_start(tmp_path, shortest_m, wind):
    static, init = tmp_path / "static.nc", tmp_path / "init.nc"
    with Dataset(static, "w") as d:
        d.createDimension("nEdges", 4)
        d.createVariable("dcEdge", "f8", ("nEdges",))[:] = [shortest_m, 3000.0, 3000.0, 3000.0]
    with Dataset(init, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nEdges", 4)
        d.createDimension("nVertLevels", 3)
        u = d.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))
        u[0] = np.array([[5.0, -wind, 10.0]] * 4, dtype=np.float32)
    return static, init


def holds(tmp_path, shortest_m):
    """The wind an 18 s step holds on this shortest edge (the estimate is linear in the edge)."""
    static, init = mesh_and_start(tmp_path, shortest_m, 1.0)
    return start_wind.wind_step(18.0, init=init, static=static, radiation_seconds=1800.0)["holds_m_s"]


def test_a_calm_start_keeps_the_step_and_says_what_it_holds(tmp_path):
    shortest = 3000.0 * 86.0 / holds(tmp_path, 3000.0)        # 18 s holds about 86 m/s here, under the assumed 125
    static, init = mesh_and_start(tmp_path, shortest, 40.0)
    chosen = start_wind.wind_step(18.0, init=init, static=static, radiation_seconds=1800.0)
    assert chosen["dt_seconds"] == 18.0 and not chosen["changed"]
    assert chosen["strongest_wind_m_s"] == 40.0 and chosen["bound_m_s"] == 50.0
    assert start_wind.wind_step_words(chosen) == (
        "woof hex: timestep 18 s holds for winds up to 86 m/s; the start's strongest is 40 m/s")


def test_a_start_with_winds_the_step_breaks_takes_a_shorter_step(tmp_path):
    shortest = 3000.0 * 86.0 / holds(tmp_path, 3000.0)
    static, init = mesh_and_start(tmp_path, shortest, 90.0)
    chosen = start_wind.wind_step(18.0, init=init, static=static, radiation_seconds=1800.0)
    assert chosen["changed"] and chosen["bound_m_s"] == 112.5
    # the largest step on the default steps' grid that divides the radiation interval and holds 112.5 m/s
    assert chosen["dt_seconds"] == 12.5 and 1800.0 % chosen["dt_seconds"] == 0.0
    assert chosen["holds_m_s"] * 18.0 / chosen["dt_seconds"] >= 112.5
    assert "timestep 12.5 s: the start's strongest wind is 90 m/s, and 18 s holds only to 86 m/s" in (
        start_wind.wind_step_words(chosen))


def test_a_step_inside_the_estimate_at_125_reads_no_wind(tmp_path):
    static, _init = mesh_and_start(tmp_path, 3000.0, 200.0)
    chosen = start_wind.wind_step(18.0, init=tmp_path / "no-such-start.nc", static=static, radiation_seconds=1800.0)
    assert chosen["strongest_wind_m_s"] is None and not chosen["changed"] and chosen["holds_m_s"] > 125.0


def test_a_plan_never_prints_a_limit_its_step_breaks():
    assert start_wind.step_words(18.0, 22.4) == "limit 22.4 s, 1.24x"
    said = start_wind.step_words(18.0, 12.45)
    assert "limit" not in said and said.startswith("holds for winds up to 86 m/s")
    lines = price_lines({"dt_seconds": 18.0, "courant_limit_seconds": 12.45, "basis": "6 s per km"},
                        {"hrrrv5": {"dt_seconds": 18.0, "source": "the mesh's step", "courant_limit_seconds": 12.45,
                                    "margin": 12.45 / 18.0}}, {})
    assert not any("limit 12.45" in line or "inside the limit" in line for line in lines)
    assert all("holds for winds up to 86 m/s" in line for line in lines[:2])
