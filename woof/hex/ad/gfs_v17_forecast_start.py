# SPDX-License-Identifier: Apache-2.0
"""The forecast's own start for the gfs_v17 derivative window.

A derivative of a forecast is a derivative of THAT forecast's step from THAT forecast's start.  The window's
dycore is therefore not assembled here: it is the one the forecast door prepares for the same run folder.  The
forecast command of the run folder's plan (``global-plan.json``, written by ``woof hex global``) goes through
the forecast door itself (:func:`woof.hex.forecast_door.run_forecast`: the mesh bind, the physics resolution, the
admission, the driver's host preparation) and is stopped at the one point where the driver would start stepping
(``execute_forecast``); what the driver was about to step is handed back.  Nothing of the door or the driver is
copied, so the levels, the start state, the species row and every dynamics option are the forecast's by
construction.

THE BREAKAGE THIS PREVENTS (60 km x1.163842 from GFS 2024-05-21 00Z, 2 Dec 2026): the window assembled a dycore
of its own (levels built with another transition height and smoothing, the init interpolated onto them, vertical
wind, ozone and TKE at zero, no horizontal mixing, another species order), so its forward was a different model:
pressure differed from the forecast's by more than 1 % in 34,881 of 163,842 columns at the first hand-over, and
the forward left the forecast within four steps.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Sequence

#: forecast words that make no sense for a start that is never stepped by the driver
_DROP_WITH_VALUE = ("--checkpoint-hours", "--restart-from", "--samehost-devices", "--icechunk-store",
                    "--memory-margin", "--devices")
_REPLACE = ("--grid", "--static", "--init", "--out", "--scratch", "--hours", "--history-every-minutes",
            "--history-from-minutes")


class ForecastStartError(RuntimeError):
    """The forecast's start cannot be had for this window, with the reason named."""


class _Handed(BaseException):
    """Carries what the driver was about to step out of the forecast door (never an error)."""

    def __init__(self, words: dict):
        super().__init__("the forecast's prepared start")
        self.words = words


def find_plan(init: Path) -> Path | None:
    """The run folder's plan for an init inside it (``RUN/init/init.nc`` or ``RUN/init.nc``)."""
    init = Path(init)
    for folder in (init.parent, init.parent.parent):
        plan = folder / "global-plan.json"
        if plan.is_file():
            return plan
    return None


def _strip(argv: Sequence[str], names: Sequence[str]) -> list[str]:
    out, skip = [], False
    for word in argv:
        if skip:
            skip = False
            continue
        key = word.split("=", 1)[0]
        if key in names:
            skip = "=" not in word
            continue
        out.append(word)
    return out


def forecast_command(plan: Path, *, grid: Path, init: Path, out: Path, seconds: float) -> list[str]:
    """The plan's forecast command for this machine and this window: its own words (mesh, suite, radiation,
    start time, anything the run was planned with), the files where they are here, a schedule of the window's
    length, and an output folder under the derivative door's."""
    value = json.loads(Path(plan).read_text(encoding="utf-8"))
    words = [str(w) for w in (value.get("commands", {}) or {}).get("forecast", ())]
    if not words or words[0] != "forecast":
        raise ForecastStartError(f"{plan} names no forecast command")
    if "--grid" in words and Path(words[words.index("--grid") + 1]).is_file():
        grid = Path(words[words.index("--grid") + 1])     # the plan's own grid, when it is on this machine
    # The window's TEMPO takes one call a model step, which is what a gfs_v17 forecast does unless its plan names
    # an inner step.  THE BREAKAGE THIS PREVENTS: a run planned with an inner microphysics step would be stepped
    # by the forecast in sub-steps and by the window in one, and nothing would say so.
    inner = [w for w in words if "inner_seconds" in w]
    if inner:
        raise ForecastStartError(f"the plan {plan} runs the microphysics on an inner step ({' '.join(inner)}); the "
                                 "gfs_v17 window steps TEMPO once a model step and has no derivative of the "
                                 "sub-stepped call: a run folder planned without that word is needed")
    static = None
    if "--static" in words:
        static = Path(words[words.index("--static") + 1])
    if static is None or not static.is_file():
        near = sorted(Path(grid).parent.glob("*.static.nc"))
        named = [p for p in near if static is not None and p.name == static.name]
        static = (named or near or [None])[0]
    if static is None:
        raise ForecastStartError(f"no static file for the mesh beside {grid} (the plan {plan} names one that is "
                                 "not on this machine): run woof hex global --stages mesh,static here first")
    minutes = float(seconds) / 60.0
    words = _strip(words[1:], _DROP_WITH_VALUE + _REPLACE)
    if "--no-store" not in words:
        # no hour is ever written, so no store follower: started, it ends with "recorded no hour" and the
        # forecast door prints that the forecast did not complete, under a derivative door's name
        words.append("--no-store")
    return ["forecast", *words, "--grid", str(grid), "--static", str(static), "--init", str(init),
            "--hours", f"{float(seconds) / 3600.0:.10g}", "--history-every-minutes", f"{minutes:.10g}",
            "--out", str(Path(out) / "forecast"), "--scratch", str(Path(out) / "scratch")]


def door_environment(plan: Path, grid: Path) -> dict:
    """The environment ``woof hex global`` gives its forecast stage for this plan: the run's mesh rows (the
    forecast door binds the plan's mesh name against them; the plan's file, or the one beside the grid when the
    plan was written on another machine) in front of any already named, and no automatic scorer."""
    import os
    value = json.loads(Path(plan).read_text(encoding="utf-8"))
    rows = Path(str((value.get("paths", {}) or {}).get("mesh_rows", "")))
    if not rows.is_file():
        rows = Path(grid).parent / "mesh-rows.json"
    named = [str(rows)] if rows.is_file() else []
    return {"WOOF_HEX_MESH_ROWS": os.pathsep.join(filter(None, named + [os.environ.get("WOOF_HEX_MESH_ROWS")])),
            "WOOF_HEX_OBSERVATION_SCORING": "off"}


def hand_over(command: Sequence[str], environment: dict | None = None) -> dict:
    """Run ``command`` through the forecast door up to the driver's first step and return what the driver was
    about to step: ``execute_forecast``'s own words (``host``, ``schedule``, ``cache_root``, ``arwen_checkout``, ...).
    The driver steps nothing and writes no history.  ``environment`` is set for the door's run and put back."""
    import argparse
    import importlib
    import os
    from .. import forecast_door as FD
    parser = argparse.ArgumentParser(prog="woof hex")
    FD.add_forecast_parser(parser.add_subparsers(dest="command"))
    arguments = parser.parse_args(list(command))
    for name in ("out", "scratch"):
        folder = getattr(arguments, name, None)
        if folder is not None and Path(folder).exists():
            shutil.rmtree(folder)    # this window's own earlier start; the driver makes both folders itself
        if folder is not None:
            Path(folder).parent.mkdir(parents=True, exist_ok=True)
    driver = importlib.import_module("woof.hex.drivers.run_cuda_v841_forecast")
    stepped = driver.execute_forecast

    def stop_here(**words: Any):
        raise _Handed(words)

    before = {key: os.environ.get(key) for key in (environment or {})}
    os.environ.update(environment or {})
    # The forecast door admits a FORECAST against the card's free memory (its physics backend, radiation and
    # history on the card).  The window builds none of that: it takes the prepared host and builds the dycore
    # alone, and the derivative door has priced and admitted its own window before this call.  THE BREAKAGE
    # THIS PREVENTS (60 km, a card with 46,406 MiB free, 2 Dec 2026): the derivative door priced its window at
    # 34,198 MiB, admitted it, and was then refused here by the forecast's own figure (47,559 MiB) for memory
    # the window never takes.  The door's verdict is taken as admitted (its numbers are kept and printed); setting
    # only the refusal aside is not enough: an unadmitted door first writes a refusal receipt into the output
    # folder, and the driver then stops on a folder that must be absent (read on a card with 32,639 MiB free, 2 Dec 2026).
    import dataclasses
    admit = FD.admit_device

    def admitted(**words):
        verdict = admit(**words)
        if not verdict.admitted:
            print("woof hex: gfs_v17 window start: the forecast's own card admission is not applied (the window "
                  "builds the dycore alone; the derivative door priced and admitted its window)", flush=True)
        return dataclasses.replace(verdict, admitted=True)
    FD.admit_device = admitted
    driver.execute_forecast = stop_here
    try:
        rc = arguments.handler(arguments)
    except _Handed as handed:
        return handed.words
    finally:
        driver.execute_forecast = stepped
        FD.admit_device = admit
        for key, old in before.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
    raise ForecastStartError(f"the forecast door returned {rc} before its driver reached the first step")


def build_dycore(handed: dict):
    """The dycore the forecast steps, built from the driver's prepared host exactly as the driver's device stack
    builds it (``run_cuda_v841_full_physics_x4._construct_device_stack``, a global mesh), on a kernel cache the
    derivative engine can observe: (dycore, mesh, physics geometry, preparation geometry, scalar names)."""
    from ..cuda_backend import require_cuda
    from ..cuda_backend.cupy_cache import forecast_directory
    from ..cuda_driver import CudaDryDycoreDriver
    from ..cuda_physics_prep_v841 import CudaMpasToPhysGeometryV841
    from ..cuda_physics_v841 import CudaPhysicsGeometryV841
    from .compiled import engine as E
    host = handed["host"]
    if host.get("regional") is not None:
        raise ForecastStartError("the gfs_v17 window runs global meshes; this start is a limited-area one")
    prepared = host["prepared"]
    images = forecast_directory(handed["cache_root"])
    capability = require_cuda(min_compute=(12, 0), cache_dir=images)
    cache = E.ObservingKernelCache(capability=capability, cache_dir=images)
    dycore = CudaDryDycoreDriver.from_host(
        prepared.mesh, prepared.state, prepared.vertical, prepared.reference, host["config"],
        saved_diagnostics=prepared.saved_diagnostics, terrain_metrics=prepared.terrain_metrics,
        advection_coefficients=prepared.advection_coefficients, kernel_cache=cache,
        reference_wind_profiles=prepared.reference_wind_profiles, les_dissipation=None)
    return (dycore, prepared.mesh, CudaPhysicsGeometryV841.from_host(prepared.mesh),
            CudaMpasToPhysGeometryV841.from_host(prepared.mesh), tuple(host["scalar_names"]))
