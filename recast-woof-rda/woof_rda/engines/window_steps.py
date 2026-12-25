"""The steps of a regional 4D-Var window: the step its mesh admits, and the observation times on it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
from typing import Any, TypeVar

from woof_rda.errors import RefusedInputError

T = TypeVar("T")

#: The steps one window may be run at before the run stops: the first, and two shorter ones.
STEP_TRIES = 3
EARTH_RADIUS_M = 6371229.0
#: Default step (s) of the global driver, for the 15 km mesh.
GLOBAL_STEP_S = 90.0


class WindowUnstableError(FloatingPointError):
    """The analysis model left its valid range within the window: the step was too long for the weather in it."""

    exit_code = 6


def validate_observation_steps(indices: Iterable[int], n_steps: int) -> None:
    """Reject an observation that would be skipped or taken at another time."""
    for step in indices:
        if not isinstance(step, Real) or not 0 <= step <= n_steps or int(step) != step:
            raise ValueError(
                f"observation step {step!r} must be an integer from 0 to {n_steps}"
            )


def regional_slot_steps(minutes: list[int], dt_s: float, n_steps: int) -> list[int]:
    """The regional solvers store only one observation group per step."""
    steps = [int(round(m * 60.0 / dt_s)) for m in minutes]
    validate_observation_steps(steps, n_steps)
    if len(set(steps)) != len(steps):
        raise ValueError("multiple observation slots round to the same regional step")
    return steps


def mesh_step_limit(mesh_nc: Path | str, *, acoustic_substeps: int = 4, dynamics_splits: int = 3) -> float:
    """The longest step (s) the engine admits on this mesh for the analysis model schedule: the rule the forecasts are
    admitted by (woof.hex.timestep_admission), on the smallest dcEdge the file holds."""
    import netCDF4
    import numpy as np
    from woof.hex.timestep_admission import SplitExplicitSchedule, admit_timestep, edge_length_authority

    with netCDF4.Dataset(str(mesh_nc)) as ds:
        dc = np.asarray(ds.variables["dcEdge"][:], dtype=np.float64)
        radius = float(getattr(ds, "sphere_radius", 1.0) or 1.0)
    if float(dc.max()) < 10.0:   # a grid on the unit sphere
        dc = dc * (EARTH_RADIUS_M / radius)
    schedule = SplitExplicitSchedule(acoustic_substeps=int(acoustic_substeps), dynamics_splits=int(dynamics_splits))
    # The limit does not depend on the step asked about; this one passes on every mesh.
    asked = 1.0e-3
    return float(admit_timestep(asked, edge_length_authority(dc, source=f"{Path(mesh_nc).name} dcEdge"),
                                schedule=schedule).maximum_admitted_dt_seconds)


@dataclass(frozen=True)
class WindowStepPlan:
    """The step a recipe asks, the limit of the mesh, and the steps the window may run at, longest first."""

    wanted_s: float
    limit_s: float
    steps: tuple[float, ...]


def window_step_choices(wanted_s: float, limit_s: float, slot_s: float, tries: int = STEP_TRIES) -> tuple[float, ...]:
    """The steps to run a window at, longest first, none above limit_s. The recipe step comes first where the mesh
    admits it. The others divide slot_s, so every observation time falls on a step: whole seconds, and below one second
    whole fractions of slot_s."""
    wanted, limit = float(wanted_s), float(limit_s)
    if not (math.isfinite(limit) and limit > 0.0):
        raise ValueError(f"the step limit of the mesh is {limit_s!r} s")
    eps = 1.0e-9
    out = [wanted] if wanted <= limit * (1.0 + eps) else []
    top = min(wanted, limit) * (1.0 + eps)
    whole = int(round(slot_s))
    if abs(slot_s - whole) < eps:
        out += [float(s) for s in range(int(math.floor(top)), 0, -1) if whole % s == 0 and float(s) not in out]
    while len(out) < tries:
        below = 0.75 * out[-1] if out else top
        out.append(slot_s / math.ceil(slot_s / below - eps))
    return tuple(out[:tries])


MOST_LEVELS = 64


def refuse_too_many_levels(mesh_nc: Path | str) -> None:
    """The compiled backward run holds its columns in arrays of 64 levels; with more it gave no slope at all for the
    tracers and wrote past the column of the sound waves, and the analysis was wrong without a word."""
    import netCDF4

    with netCDF4.Dataset(str(mesh_nc)) as ds:
        levels = len(ds.dimensions["nVertLevels"]) if "nVertLevels" in ds.dimensions else 0
    if levels > MOST_LEVELS:
        raise RefusedInputError(f"4D-Var runs on meshes of at most {MOST_LEVELS} levels; {Path(mesh_nc).name} has {levels}. "
                                "Make the mesh with a --vertical-spec of fewer levels")


def plan_window_steps(model: Mapping[str, Any], mesh_nc: Path | str) -> WindowStepPlan:
    """The steps for one recipe (its model block) on one mesh."""
    refuse_too_many_levels(mesh_nc)
    limit = mesh_step_limit(mesh_nc, acoustic_substeps=int(model.get("n_acoustic_sub_steps", 4)))
    window_s = int(round(float(model.get("window_minutes", 15)) * 60.0))
    slot_s = math.gcd(window_s, max(1, int(round(float(model.get("slot_interval_minutes", 5)) * 60.0))))
    wanted = float(model["dt_s"])
    return WindowStepPlan(wanted, limit, window_step_choices(wanted, limit, float(slot_s)))


def at_step(cfg: Mapping[str, Any], step_s: float) -> dict[str, Any]:
    """The recipe with its window at step_s."""
    model = cfg["model"]
    n_steps = int(round(float(model["window_minutes"]) * 60.0 / float(step_s)))
    return {**cfg, "model": {**model, "dt_s": float(step_s), "n_steps": n_steps}}


def forecast_step(model: Mapping[str, Any], limit_s: float) -> int:
    """The step (whole seconds) of the forecast that follows: the recipe step where the mesh admits it, else the longest
    one below the limit that divides the radiation interval."""
    from woof.hex.timestep_admission import largest_schedulable_dt

    wanted = int(model["free_forecast_dt_s"])
    if wanted <= float(limit_s) * (1.0 + 1.0e-9):
        return wanted
    fits = largest_schedulable_dt(min(float(limit_s), wanted), float(int(model["free_forecast_radiation_seconds"])))
    return int(fits) if fits >= 1.0 else wanted


def global_step(asked_s: float | None, mesh_nc: Path | str, *, acoustic_substeps: int = 4) -> float:
    """The step of the global driver: the one asked for, else GLOBAL_STEP_S. A mesh that does not admit the default
    stops the run before it starts, since the driver counts its window and slots in steps; a step asked for by hand runs,
    with one line when it is above the limit."""
    limit = mesh_step_limit(mesh_nc, acoustic_substeps=acoustic_substeps)
    step = GLOBAL_STEP_S if asked_s is None else float(asked_s)
    if step <= limit * (1.0 + 1.0e-9):
        return step
    if asked_s is None:
        fits = window_step_choices(step, limit, 900.0, tries=1)[0]
        raise RefusedInputError(f"this mesh admits a step of {limit:.1f} s and the default is {step:g} s: "
                                f"give --dt-s {fits:g}, with the window in --window-minutes")
    print(f"[woof-rda] --dt-s {step:g} is above the {limit:.1f} s this mesh admits", flush=True)
    return step


def run_stepping_down(steps: Sequence[float], run: Callable[[float], T],
                      say: Callable[[str], None] | None = None) -> tuple[T, list[float]]:
    """run(step) at the first of steps; when the window is unstable there, one line, and the next. Returns the result and
    the steps that were unstable. Any other error, and an unstable window at the last step, goes to the caller."""
    say = say or (lambda text: print(text, flush=True))
    unstable: list[float] = []
    for i, step in enumerate(steps):
        try:
            return run(float(step)), unstable
        except WindowUnstableError as exc:
            unstable.append(float(step))
            if i + 1 == len(steps):
                tried = ", ".join(f"{s:g}" for s in unstable)
                raise WindowUnstableError(
                    f"the 4D-Var window is unstable at every step tried ({tried} s): {exc}") from exc
            say(f"[woof-rda] the window is unstable at a {step:g} s step; running it again at {steps[i + 1]:g} s")
    raise ValueError("no step to run the window at")
