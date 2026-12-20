"""The global door checks a history interval against the step the forecast door runs.

THE BREAKAGE THIS PREVENTS (gfs_v17 open item 7 of 30 Nov 2026; the TEMPO and Grell-Freitas cases found 8 Dec 2026):
the global door checked --history-every-minutes against a step it computed itself.  On 30 Nov that step ignored
gfs_v17's hourly radiation (600 s at 120 km where the suite ran 720 s; fixed by ee0f0ef3 and 66f51872).  Until 8 Dec
it still ignored TEMPO's 150 s default cap on the WOOF-ArWen route and the Grell-Freitas arm's 300 s cap: tempo_edmf on the
60 km globe runs at 150 s while the door checked 360 s, so 6 min was admitted and refused by the forecast door after
the init had run, and 5 min (two 150 s steps) was refused before any stage.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from woof.hex import global_door
from woof.hex.cli import build_parser


def _plan(tmp_path, row, *extra, hours="6"):
    return global_door.plan(build_parser().parse_args(
        ["global", "--row", row, "--cycle", "2026-12-08T12", "--work-dir", str(tmp_path / "run"),
         "--cache-dir", str(tmp_path / "cache"), "--stage", "plan", "--hours", hours, *extra]))


@pytest.fixture(autouse=True)
def _no_cards(monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])


@pytest.mark.parametrize("row, flags, step, fits, misses", [
    # TEMPO over an ArWen-route suite: the 150 s default cap (data/global-runs.v1.json microphysics_step_caps).
    ("global-60km", ["--forecast-arg=--physics-suite=tempo_edmf"], 150.0, 5, 6),
    ("global-60km", ["--forecast-arg=--physics-suite=rrfs_v2_tempo_candidate"], 150.0, 5, 6),
    ("global-120km", ["--forecast-arg=--physics=config_microp_scheme=mp_tempo"], 150.0, 5, 6),
    ("global-120km", ["--forecast-arg=--physics-suite=tempo_edmf", "--forecast-arg=--radiation-seconds=3600"],
     150.0, 5, 12),
    # Grell-Freitas on the legacy road takes the morrison arm's 300 s cap.
    ("global-120km", ["--forecast-arg=--convection=gf"], 300.0, 5, 12),
    # gfs_v17 (open item 7): exempt from the TEMPO cap, hourly radiation.
    ("global-120km", ["--forecast-arg=--physics-suite=gfs_v17"], 720.0, 12, 10),
    ("global-60km", ["--forecast-arg=--physics-suite=gfs_v17"], 360.0, 6, 5),
    ("global-60km", ["--forecast-arg=--physics-suite=gfs_v17", "--vertical-spec", "gfs-v17-l127"], 360.0, 6, 5),
    ("global-15km", ["--forecast-arg=--physics-suite=gfs_v17"], 90.0, 3, 1),
    # An explicit step is the caller's, above the cap included.
    ("global-120km", ["--forecast-arg=--physics-suite=tempo_edmf", "--forecast-arg=--dt=360"], 360.0, 6, 5),
    ("global-60km", ["--forecast-arg=--physics-suite=gfs_v17", "--forecast-arg=--dt=300"], 300.0, 5, 6),
])
def test_a_history_interval_is_checked_against_the_forecast_doors_step(tmp_path, row, flags, step, fits, misses):
    value = _plan(tmp_path, row, *flags, "--history-every-minutes", str(fits))
    assert value["step"]["dt_seconds"] == step
    assert value["history_every_minutes"] == fits
    with pytest.raises(global_door.GlobalDoorError, match=f"in whole {step:g} s steps"):
        _plan(tmp_path, row, *flags, "--history-every-minutes", str(misses))


def test_the_door_step_reads_the_forecast_flags_as_the_forecast_door_does():
    step = global_door.forecast_door_step
    assert step(["--physics-suite", "tempo_edmf"], nominal_dx_m=60000.0)["dt_seconds"] == 150.0
    assert step(["--physics-suite", "gfs_v17"], nominal_dx_m=120000.0)["dt_seconds"] == 720.0
    assert step(["--physics-suite", "gfs_v17", "--radiation-seconds", "1800"], nominal_dx_m=120000.0)["dt_seconds"] == 600.0
    # tempo_profile=gfs_v17 takes GFS v17's long-step rule on any ArWen-route suite carrying TEMPO.
    assert step(["--physics-suite", "tempo_edmf", "--physics", "tempo_profile=gfs_v17"],
                nominal_dx_m=60000.0)["dt_seconds"] == 360.0
    # An MPAS-A suite sub-steps its own microphysics: no cap.
    assert step(["--physics-suite", "hrrrv5"], nominal_dx_m=60000.0)["dt_seconds"] == 360.0
    # The legacy road: no suite, no microphysics cap; --convection gf takes the morrison arm's cap, which no engine
    # retires.
    assert step(["--convection", "gf"], nominal_dx_m=120000.0)["dt_seconds"] == 300.0
    # Flags the forecast door refuses resolve to None, and the forecast door says why.
    assert step(["--physics-suite", "no_such_suite"], nominal_dx_m=60000.0) is None
    assert step(["--dt", "row"], nominal_dx_m=60000.0) is None


_CROSS = r"""
import contextlib, importlib.util, io, json, sys, types

# The engine imports CuPy for its state dtype even during CPU planning.
# Supply only that dtype in this child when CuPy is absent. Any attempt
# to allocate an array or run a kernel still fails.
if importlib.util.find_spec("cupy") is None:
    import numpy
    dtype_only = types.ModuleType("cupy")
    dtype_only.float32 = numpy.float32
    dtype_only.ndarray = numpy.ndarray
    sys.modules["cupy"] = dtype_only

from woof.hex import forecast_door, global_door
from woof.hex.cli import build_parser
from woof.hex.forecast_door import MeshRow
global_door._visible_cards = lambda: []
row, work, flags = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
plan = global_door.plan(build_parser().parse_args(
    ["global", "--row", row, "--cycle", "2026-12-08T12", "--work-dir", work + "/w", "--cache-dir", work + "/c",
     "--stage", "plan", "--hours", "6", *flags]))
class Scheduled(Exception):
    pass
def schedule(hours, every, dt, mesh, start=0.0):
    raise Scheduled(float(dt))
forecast_door._schedule = schedule
arguments = build_parser().parse_args(plan["commands"]["forecast"])
registry = {arguments.mesh: MeshRow(name=arguments.mesh, cells=int(plan["mesh"]["cells"]), dt_seconds=0.0,
                                    nominal_dx_m=float(plan["mesh"]["nominal_dx_m"]))}
try:
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        forecast_door.resolve_request(arguments, registry=registry)
except Scheduled as scheduled:
    print(json.dumps({"plan": plan["step"]["dt_seconds"], "forecast": scheduled.args[0]}))
"""


@pytest.mark.parametrize("row, flags", [
    ("global-60km", []),
    ("global-60km", ["--forecast-arg=--physics-suite=tempo_edmf"]),
    ("global-60km", ["--forecast-arg=--physics-suite=rrfs_v2_tempo_candidate"]),
    ("global-60km", ["--forecast-arg=--physics-suite=gfs_v17", "--vertical-spec", "gfs-v17-l127"]),
    ("global-120km", []),
    ("global-120km", ["--forecast-arg=--physics=config_microp_scheme=mp_tempo"]),
    ("global-120km", ["--forecast-arg=--convection=gf"]),
    ("global-120km", ["--forecast-arg=--physics-suite=tempo_edmf", "--forecast-arg=--physics=tempo_profile=gfs_v17"]),
    ("global-120km-high-top", ["--forecast-arg=--physics-suite=tempo_edmf", "--forecast-arg=--radiation-seconds=3600"]),
    ("global-60km-morrison", ["--forecast-arg=--physics-suite=arwen_mpas_column",
                              "--forecast-arg=--physics=config_microp_scheme=mp_tempo"]),
    ("global-15km", ["--forecast-arg=--physics-suite=gfs_v17"]),
])
def test_the_plans_step_is_the_step_the_forecast_door_schedules(tmp_path, row, flags):
    """The forecast door itself, on the plan's own forecast command: the step it schedules history on is the plan's.
    One process per case: the engine registers a species row per TEMPO configuration once per process."""
    pytest.importorskip("woof")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(Path(global_door.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", _CROSS, row, str(tmp_path), json.dumps(flags)],
                          capture_output=True, text=True, env=env, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["plan"] == got["forecast"], got
