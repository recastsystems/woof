"""A checkpoint of the default global physics' route, taken up with another time step.

THE BREAKAGE THIS PREVENTS (woof hex to 0.7.13): with the default global physics a resume had to keep the step of the run
that wrote the checkpoint. A run that had stopped on an instability at hour 60 could go on with a shorter step only from
hour 0. The MPAS suites' checkpoints have taken another step since 0.4.

What a checkpoint holds is the model at one instant: state, held radiation, land, running averages, rates per second.
None of it is an amount per step. What does count steps is the clock (the step number of the run, of the physics and of the
GFS group), and three settings are formed from the step length (the group's two step lengths and its steps between two
radiation calls). They are counted again here for the new step; the instant has to be a whole number of new steps from the
run's start. The first steps after the resume read the radiation the run held, as they would have.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

#: The key a payload of the physics carries after the change: its restore takes the live names for :data:`OF_THE_STEP`.
KEY = "step_changed"
#: The key of a checkpoint's plain configuration (:func:`woof.hex.drivers.samehost_restart_v841.identity_detail`).
DETAIL = "identity_detail"

#: Physics identity fields the step length decides. Everything else has to match as before.
OF_THE_STEP = frozenset({"constructor_identity_sha256", "dt", "stepra", "stepbl", "stepcu"})
#: Configuration and constructor leaves the step length decides, by their last name, and whole sections of it.
_LEAVES = frozenset({"dt", "dt_seconds", "config_dt", "config_bldt_seconds", "config_cudt_seconds", "surface_pbl_seconds",
                     "cumulus_seconds", "identity_sha256"})
_SECTIONS = ("step_clock_coherence", "dt_admission", "pbl_cadence", "sealed_host_contract_audit")

_STEP_LENGTHS = ("timestep_for_physics", "timestep_for_dynamics")
_PERIOD = "period_of_{}_radiation_calls"
_STEPS_BETWEEN = "number_of_timesteps_between_{}_radiation_calls"


def steps_to(seconds: float, dt: float) -> int:
    """The whole number of ``dt`` steps from the run's start to ``seconds``; refused with a step that reaches it."""

    count = float(seconds) / float(dt)
    whole = round(count)
    if whole >= 1 and abs(count - whole) <= 1e-9 * max(count, 1.0):
        return int(whole)
    common = math.gcd(round(seconds), 3600)
    near = next((step for step in (Fraction(common, n) for n in range(max(math.ceil(common / dt), 1), 40 * common + 1))
                 if step.denominator in (1, 2, 4, 5, 8, 10)), None) if common else None
    named = "" if near is None else f"; --dt {float(near):g} does"
    raise ValueError(f"the checkpoint stands at {seconds:g} s of the forecast, which steps of {dt:g} s do not reach{named}")


def changed(checkpoint: Any, dt: float) -> bool:
    """Whether ``checkpoint`` was written under another step than ``dt``."""

    return isinstance(checkpoint, Mapping) and "dt_seconds" in checkpoint and float(checkpoint["dt_seconds"]) != float(dt)


def changed_again(checkpoint: Mapping[str, Any]) -> bool:
    """Whether :func:`retimed` counted this checkpoint again."""

    entries = checkpoint["ranks"] if "ranks" in checkpoint else [checkpoint]
    return any(entry["backend_state"].get(KEY) for entry in entries)


def same_but_for_the_step(written: Any, live: Any) -> list[str]:
    """The configuration and constructor leaves that differ for another reason than the step length. A path is none: the
    run's work folder is in it, and the digests leave it out."""

    from .drivers.samehost_restart_v841 import _PATH_FIELDS, _leaves
    held: dict[str, Any] = {}
    now: dict[str, Any] = {}
    _leaves("", written, held)
    _leaves("", live, now)
    return [name for name in sorted(set(held) | set(now)) if held.get(name) != now.get(name)
            and name.rsplit("/", 1)[-1] not in _LEAVES.union(_PATH_FIELDS) and not any(part in _SECTIONS for part in name.split("/"))]


def _pool(pool: Mapping[str, Any], step: int, dt: float) -> dict[str, Any]:
    """The GFS group's payload with its clock counted in steps of ``dt``."""

    scalars = dict(pool.get("scalars", {}))
    for name in _STEP_LENGTHS:
        if name in scalars:
            scalars[name] = type(scalars[name])(dt)
    for kind in ("shortwave", "longwave"):
        period = scalars.get(_PERIOD.format(kind), scalars.get(_PERIOD.format("shortwave")))
        if _STEPS_BETWEEN.format(kind) in scalars and period is not None:
            scalars[_STEPS_BETWEEN.format(kind)] = max(int(round(float(period) / dt)), 1)
    return {**pool, "dt": float(dt), "kdt": int(step), "scalars": scalars}


def physics(payload: Mapping[str, Any], *, step: int, dt: float, written: float) -> dict[str, Any]:
    """One card's physics payload with its clocks counted in steps of ``dt``."""

    seam = dict(payload["seam"])
    scalars = dict(seam["scalars"])
    scalars["step_index"] = int(step)
    if "elapsed_seconds" in scalars:
        scalars["elapsed_seconds"] = float(step) * float(dt)
    if isinstance(scalars.get("gfs_v17_host"), Mapping):
        scalars["gfs_v17_host"] = _pool(scalars["gfs_v17_host"], step, dt)
    return {**payload, "seam": {**seam, "scalars": scalars}, KEY: float(written)}


def _entry(entry: Mapping[str, Any], *, step: int, dt: float, written: float) -> dict[str, Any]:
    seconds = float(step) * float(dt)
    state = entry["state"]
    out = {**entry, "backend_state": physics(entry["backend_state"], step=step, dt=dt, written=written),
           "state": ({**state, "time_seconds": seconds} if isinstance(state, Mapping)
                     else dataclasses.replace(state, time_seconds=seconds))}
    for name in ("forcing", "gf_dynamics_tendencies"):
        if isinstance(out.get(name), Mapping):
            out[name] = {**out[name], "time_seconds": seconds}
    return out


def retimed(checkpoint: Any, *, dt: float, expected: Mapping[str, Any] | None = None,
            detail: Mapping[str, Any] | None = None) -> Any:
    """``checkpoint`` as a run of ``dt`` steps would have written it; itself where the step is the one it was written with.

    ``expected`` and ``detail``: this run's identity and the plain values behind it. The two digests of the configuration
    and of the constructor go over to this run's where nothing but the step length moved them; where something else did,
    they stay, and the refusal names it."""

    if not changed(checkpoint, dt) or "backend_state" not in checkpoint and "ranks" not in checkpoint:
        return checkpoint
    written = float(checkpoint["dt_seconds"])
    step = steps_to(int(checkpoint["step"]) * written, dt)
    how = {"step": step, "dt": float(dt), "written": written}
    out = dict(checkpoint) if "ranks" in checkpoint else _entry(checkpoint, **how)
    if "ranks" in checkpoint:
        out["ranks"] = [_entry(entry, **how) for entry in checkpoint["ranks"]]
    out.update(step=step, dt_seconds=float(dt))
    held_detail = checkpoint.get(DETAIL)
    other = (same_but_for_the_step(held_detail, detail)
             if isinstance(held_detail, Mapping) and isinstance(detail, Mapping) else [])
    if not other and isinstance(expected, Mapping):
        for key in ("identity", "host_identity"):
            if isinstance(checkpoint.get(key), Mapping):
                out[key] = {**checkpoint[key], **{name: expected[name] for name in (
                    "configuration_sha256", "constructor_sha256") if name in expected and name in checkpoint[key]}}
        if detail is not None and held_detail is not None:
            out[DETAIL] = dict(detail)
    print(f"woof hex: the checkpoint was written with steps of {written:g} s; the run goes on from step {step} of "
          f"{float(dt):g} s", flush=True)
    return out


def other_reasons(written: Any, live: Any, limit: int = 8) -> str:
    """What a refused resume names: the leaves of :func:`same_but_for_the_step`, with both runs' values."""

    from .drivers.samehost_restart_v841 import _leaves
    held: dict[str, Any] = {}
    now: dict[str, Any] = {}
    _leaves("", written if isinstance(written, Mapping) else {}, held)
    _leaves("", live if isinstance(live, Mapping) else {}, now)
    names = same_but_for_the_step(written, live) if held and now else []
    return "; ".join([f"{name}: {held.get(name)} != {now.get(name)}" for name in names[:limit]]
                     + ([f"{len(names) - limit} more"] if len(names) > limit else []))


def rebind(written: Mapping[str, Any], live: Mapping[str, Any]) -> dict[str, Any]:
    """A payload's identity with the live run's own values for :data:`OF_THE_STEP`; the rest is compared as before."""

    return {name: (live[name] if name in OF_THE_STEP and name in live else value) for name, value in written.items()}


__all__ = ["DETAIL", "KEY", "OF_THE_STEP", "changed", "changed_again", "other_reasons", "physics", "rebind", "retimed", "same_but_for_the_step", "steps_to"]
