"""A 127-level, 45 km-top globe on the tempo_edmf route keeps the temperature of its top level.

THE BREAKAGE THIS GUARDS (engine 3.0.8 fix c6d967fb80, "RTE+RRTMGP longwave closes the column above a high model
top"): on the tempo_edmf route (RTE+RRTMGP) the engine adds WRF's ``nint(p_top / 400 Pa)`` buffer layers above the
model lid. For a top above about 43 km (top pressure under 200 Pa) that is 0, and the longwave column then ended at
the lid with no air above it; WRF's own wrapper always ends at 0 Pa. The top layer lost the downward emission of
the air above it and cooled to space too fast. The 20 km, 127-level global run (GFS 2026-11-25 12Z, this file's
``data/l127-v1.json``) cooled its top level's area-weighted global mean by 10.78 K in 12 h and 17.77 K in 24 h,
where the GFS analyses at 1.5 hPa did not cool. The engine fix gives the longwave the one closing layer the
shortwave already had; every top at 200 Pa or higher pressure keeps WRF's ladder.

WHAT THE CARD MEMBER RUNS: the global door's plan for the 120 km row with the 20 km run's own vertical spec (127
levels, 45 km top), tempo_edmf, 12 h, hourly frames, on one card. 60 km L127 tempo_edmf does not fit a 32 GB card
on one card (the one-card door refuses it), so 120 km is the largest home-card shape with the same levels and lid.
It asserts the top level's area-weighted global-mean temperature at +12 h is within ``BOUND_K`` of the start.

THE BOUND, 3 K in 12 h: the closed column's offline radiative rate at level 127 on 39,799 real columns of that
start is -1.81 K/day (about -0.9 K in 12 h), and the GFS analyses' own global mean at 1.5 hPa moved by 0.2 K in
24 h. 3 K leaves room for the dynamics' response at the lid and is under a third of the open column's 12 h drift.

INPUTS (the card member skips by name without them):
  HEX_L127_TOP_PLAN   the ``global-plan.json`` of
                      ``woof hex global --row global-120km --cycle 2026-11-25T12 --hours 12
                      --history-every-minutes 60 --vertical-spec tests/data/l127-v1.json
                      --forecast-arg=--physics-suite=tempo_edmf --stage plan`` after its mesh, static and init stages.
  HEX_L127_TOP_OUT    optional: keep the run here instead of the test's temporary folder.
  HEX_L127_TOP_PREP_CACHE  optional: a warm prep/kernel cache (conftest turns the cache off for the test process).
  HEX_L127_TOP_FORCE=1     run it on an engine that leaves the column open; it then fails, which is the point.

On an engine without the fix the card member skips by name (the engine gives a 139.2 Pa top no longwave layer above
the lid) unless HEX_L127_TOP_FORCE=1, which runs it so that it fails. Measured on a
32 GB card: 19,736 MiB peak and 502 s with the fix (-1.33 K), 21,530 MiB and 387 s without it (-10.74 K, fails).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

SPEC = Path(__file__).with_name("data") / "l127-v1.json"
#: The canonical digest of the 20 km L127 run's spec (woof.hex.vertical_spec.VerticalSpec.sha256), as its plan names it.
SPEC_SHA256 = "3defdea2778320a3aafe1f621151fe66e6190363163c42aef685890d62ba50bb"
BOUND_K = 3.0
HOURS = 12
#: A model top under 200 Pa (the engine fix's own test case, Pa): the engine with the fix gives it one longwave layer.
HIGH_TOP_PA = 139.2
RD_OVER_CP = 287.04 / 1004.5

PLAN = os.environ.get("HEX_L127_TOP_PLAN")
OUT = os.environ.get("HEX_L127_TOP_OUT")
PREP_CACHE = os.environ.get("HEX_L127_TOP_PREP_CACHE")
FORCE = os.environ.get("HEX_L127_TOP_FORCE") == "1"


def engine_longwave_layers_above(top_pa: float = HIGH_TOP_PA) -> int | None:
    """The installed engine's longwave layer count above a model top at ``top_pa``, or None without the engine."""
    try:
        from woof.core.rrtmgp import rrtmgp_above_model_layer_counts
    except ImportError:
        return None
    return int(rrtmgp_above_model_layer_counts(top_pa)[0])


def top_level_mean_temperature(history: Path, area: np.ndarray) -> float:
    """Area-weighted global mean of the top level's temperature (K) in one history frame."""
    import netCDF4

    with netCDF4.Dataset(history) as frame:
        theta = np.asarray(frame["theta"][0, :, -1], dtype=np.float64)
        pressure = np.asarray(frame["pressure"][0, :, -1], dtype=np.float64)
    temperature = theta * (pressure / 1.0e5) ** RD_OVER_CP
    weights = np.asarray(area, dtype=np.float64)
    return float(weights @ temperature / weights.sum())


def top_level_change(start: Path, end: Path, grid: Path) -> dict:
    """The top level's area-weighted global-mean temperature at ``start`` and ``end`` and their difference."""
    import netCDF4

    with netCDF4.Dataset(grid) as mesh:
        area = np.asarray(mesh["areaCell"][:], dtype=np.float64)
    first = top_level_mean_temperature(start, area)
    last = top_level_mean_temperature(end, area)
    return {"start_K": first, "end_K": last, "change_K": last - first}


def _frame(directory: Path, start_time: str, hours: int) -> Path:
    valid = datetime.strptime(start_time, "%Y-%m-%d_%H:%M:%S") + timedelta(hours=hours)
    return directory / f"cuda-history.{valid:%Y-%m-%d_%H.%M.%S}.nc"


# ----------------------------------------------------------------------------------------------------- CPU members


def test_spec_is_the_20km_runs_own_127_level_45km_top() -> None:
    from woof.hex.vertical_spec import VerticalSpec

    spec = VerticalSpec.from_file(SPEC)
    raw = json.loads(SPEC.read_text(encoding="utf-8"))
    assert (raw["n_vert_levels"], raw["ztop_m"]) == (127, 45000.0)
    assert spec.sha256() == SPEC_SHA256


def _write_frame(path: Path, theta: np.ndarray, pressure: np.ndarray) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w") as frame:
        frame.createDimension("Time", None)
        frame.createDimension("nCells", theta.shape[0])
        frame.createDimension("nVertLevels", theta.shape[1])
        for name, values in (("theta", theta), ("pressure", pressure)):
            frame.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = values


def test_top_level_change_is_the_area_weighted_top_level_temperature(tmp_path: Path) -> None:
    """The reading takes the TOP level, weights by cell area and converts theta to temperature."""
    pytest.importorskip("netCDF4")
    import netCDF4

    grid = tmp_path / "grid.nc"
    with netCDF4.Dataset(grid, "w") as mesh:
        mesh.createDimension("nCells", 3)
        mesh.createVariable("areaCell", "f8", ("nCells",))[:] = [1.0, 1.0, 2.0]
    pressure = np.array([[50000.0, 140.0]] * 3)
    exner = (pressure / 1.0e5) ** RD_OVER_CP
    start_t = np.array([[250.0, 260.0], [250.0, 262.0], [250.0, 258.0]])
    end_t = start_t + np.array([[5.0, -1.0], [5.0, -3.0], [5.0, -2.0]])
    _write_frame(tmp_path / "a.nc", start_t / exner, pressure)
    _write_frame(tmp_path / "b.nc", end_t / exner, pressure)
    reading = top_level_change(tmp_path / "a.nc", tmp_path / "b.nc", grid)
    assert reading["start_K"] == pytest.approx(259.5, abs=1e-3)
    assert reading["change_K"] == pytest.approx(-2.0, abs=1e-3)


def test_frame_names_follow_the_history_writer() -> None:
    assert _frame(Path("f"), "2026-11-25_12:00:00", 12).name == "cuda-history.2026-11-26_00.00.00.nc"


# ----------------------------------------------------------------------------------------------------- card member


@pytest.mark.gpu
@pytest.mark.slow
def test_l127_45km_top_level_holds_its_temperature_for_12_hours(tmp_path: Path) -> None:
    if not PLAN:
        pytest.skip("HEX_L127_TOP_PLAN is not set: it names the global door's 120 km L127 tempo_edmf plan "
                    "(see this file's docstring for the command that writes it)")
    layers = engine_longwave_layers_above()
    if layers is None:
        pytest.skip("the engine (woof) is not installed")
    if layers < 1 and not FORCE:
        pytest.skip(f"the installed engine gives a {HIGH_TOP_PA} Pa top {layers} longwave layers above the lid: it "
                    "leaves the column open (fixed in engine 3.0.8, c6d967fb80), and this test fails on it. "
                    "HEX_L127_TOP_FORCE=1 runs it anyway")
    plan = json.loads(Path(PLAN).read_text(encoding="utf-8"))
    assert plan["vertical"]["sha256"] == SPEC_SHA256, "the plan is not built on the 20 km run's own L127 spec"
    assert plan["vertical"]["n_vert_levels"] == 127
    argv = list(plan["commands"]["forecast"])
    assert "--physics-suite=tempo_edmf" in argv, "the plan's forecast is not the tempo_edmf route"
    run = Path(OUT) if OUT else tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    for flag, value in (("--out", run / "forecast"), ("--scratch", run / "scratch"), ("--hours", HOURS),
                        ("--history-every-minutes", 60)):
        argv[argv.index(flag) + 1] = str(value)
    env = {**os.environ, "WOOF_HEX_MESH_ROWS": plan["paths"]["mesh_rows"]}
    if PREP_CACHE:
        env["WOOF_HEX_PREP_CACHE"] = PREP_CACHE
    with (run / "forecast.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "woof.hex", *argv], stdout=log, stderr=subprocess.STDOUT,
                                env=env, cwd=run)
    assert result.returncode == 0, (run / "forecast.log").read_text(encoding="utf-8")[-4000:]
    forecast = run / "forecast"
    reading = top_level_change(_frame(forecast, plan["start_time"], 0), _frame(forecast, plan["start_time"], HOURS),
                               Path(plan["paths"]["grid"]))
    reading.update(level=127, hours=HOURS, bound_K=BOUND_K, mesh=plan["mesh"]["id"],
                   engine_longwave_layers_above_139_2_Pa=layers)
    (run / "top-level-change.json").write_text(json.dumps(reading, indent=2) + "\n", encoding="utf-8")
    print("top level", json.dumps(reading))
    assert abs(reading["change_K"]) <= BOUND_K, (
        f"the top level's area-weighted global-mean temperature moved {reading['change_K']:+.2f} K in {HOURS} h "
        f"(bound {BOUND_K} K): the longwave column is open above the lid")
