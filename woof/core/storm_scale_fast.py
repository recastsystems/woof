"""Opt-in storm-scale long-step accelerations (three separable switches + named profile).

All switches are OFF by default so ordinary forecasts, certified runs, strict
numerics, WRF-exact proofs, and checkpoints remain 100% byte-identical and
never freeze process numerics mode.

Three strictly separable switches (long step first):
  1. ``WOOF_IEVA_LONG_STEP=1``: enables Wicker & Skamarock (2020) implicit-explicit
     vertical advection (IEVA) and raises the single-domain storm-scale adaptive
     timestep ceiling to ``36 s`` (configurable via ``GPUWM_IEVA_LONG_STEP_*``).
  2. ``WOOF_MULTIRATE_PHYSICS=1``: conservative multi-rate surface/PBL and optional
     microphysics decoupling on adaptive clocks. Defaults to ``N_pbl = 2`` and
     ``N_mp = 1`` for clean zero-ripple MSLP; explicit ``WOOF_MULTIRATE_MP_STEPS=2``
     with ``WOOF_MULTIRATE_MP_SMOOTH=1`` enables conservative 50/50 diabatic and
     hydrometeor spreading.
  3. ``WOOF_SPARSE_RADIATION=1``: physics-gated sparse-column radiation (Delta-Rad)
     with analytic solar-cosine shortwave scaling between full refreshes.

Named fast profile:
  - ``WOOF_STORM_SCALE_FAST=1``: composes the long step and multi-rate physics
    (``WOOF_IEVA_LONG_STEP`` and ``WOOF_MULTIRATE_PHYSICS`` with ``N_pbl=2, N_mp=1``).
    Setting either to ``0`` keeps that part off. Sparse radiation is not in the
    profile: on the two cases it was timed on it bought no wall time while it
    recomputed 55 to 96 percent of columns per call (CHANGELOG, docs/storm-scale-fast.md);
    ``WOOF_SPARSE_RADIATION=1`` still turns it on by itself.

Refusals (by name):
  - ``--numerics strict`` and ``GPUWM_WRF_EXACT=1``.
  - Regional adjoint / launch observer (``ad_seams.HANDLER`` or
    ``launch_observer.OBSERVER``).
  - Nested trees (``len(domains) > 1`` or ``cfg.nested``).
  - Multi-card ``[devices]`` split runs and ``[tiles]`` streamed runs.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction

PROFILE_ENV = "WOOF_STORM_SCALE_FAST"
IEVA_LONG_STEP_ENV = "WOOF_IEVA_LONG_STEP"
MULTIRATE_PHYSICS_ENV = "WOOF_MULTIRATE_PHYSICS"
SPARSE_RADIATION_ENV = "WOOF_SPARSE_RADIATION"

ALL_SWITCH_ENVS = (
    IEVA_LONG_STEP_ENV,
    MULTIRATE_PHYSICS_ENV,
    SPARSE_RADIATION_ENV,
)

#: The switches ``WOOF_STORM_SCALE_FAST=1`` turns on.  Sparse radiation is not one: timed on a 3 km
#: 200 x 160 x 49 case and a steep 3 km 300 x 240 x 49 case it saved nothing and recomputed 55 to 96
#: percent of columns per call, so in the profile it changed values for no time.
PROFILE_SWITCH_ENVS = (
    IEVA_LONG_STEP_ENV,
    MULTIRATE_PHYSICS_ENV,
)

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))


def _parse_bool_env(name: str) -> bool | None:
    """Return True/False if ``name`` is set, None if unset/empty; refuse unknown words."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    raise ValueError(
        f"{name}={raw!r} is not recognized; use 1/0, on/off, true/false, or yes/no"
    )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def profile_requested() -> bool:
    """True when ``WOOF_STORM_SCALE_FAST=1`` is set (read only; no numerics query)."""
    return bool(_parse_bool_env(PROFILE_ENV))


def requested_by(env: str) -> str | None:
    """Return the variable requesting ``env`` (``env`` itself, or ``WOOF_STORM_SCALE_FAST`` for a
    switch of :data:`PROFILE_SWITCH_ENVS`), or None when off. Reads the environment only so OFF never
    freezes numerics mode."""
    own = _parse_bool_env(env)
    if own is True:
        return env
    if own is False:
        return None
    if env not in PROFILE_SWITCH_ENVS:
        return None
    return PROFILE_ENV if profile_requested() else None


def any_requested() -> tuple[tuple[str, str], ...]:
    """Return ``((switch_env, requested_by_env), ...)`` for every requested switch."""
    out = []
    for env in ALL_SWITCH_ENVS:
        by = requested_by(env)
        if by is not None:
            out.append((env, by))
    return tuple(out)


def _refuse_strict_or_adjoint(by: str) -> None:
    from woof.core import regional_speed
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(
            f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
        )
    from woof.core import ad_seams, launch_observer
    if ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None:
        raise ValueError(
            f"{by}=1 has no regional adjoint and is refused while a regional adjoint "
            f"(ad_seams / launch_observer) is attached; unset {by}"
        )


def _switch_enabled(env: str) -> bool:
    by = requested_by(env)
    if by is None:
        return False
    _refuse_strict_or_adjoint(by)
    return True


def ieva_long_step_requested() -> bool:
    """True when ``WOOF_IEVA_LONG_STEP`` is asked for (without querying numerics)."""
    return requested_by(IEVA_LONG_STEP_ENV) is not None


def ieva_long_step_enabled() -> bool:
    """Switch 1: IEVA + storm-scale long adaptive step (default OFF)."""
    return _switch_enabled(IEVA_LONG_STEP_ENV)


def multirate_physics_requested() -> bool:
    """True when ``WOOF_MULTIRATE_PHYSICS`` is asked for (without querying numerics)."""
    return requested_by(MULTIRATE_PHYSICS_ENV) is not None


def multirate_physics_enabled() -> bool:
    """Switch 2: conservative multi-rate physics (default OFF)."""
    return _switch_enabled(MULTIRATE_PHYSICS_ENV)


def multirate_pbl_steps() -> int:
    """Surface/PBL call cadence of switch 2: 1 when it is off, else ``WOOF_MULTIRATE_PBL_STEPS`` (default 2).

    It lives here rather than in :mod:`woof.core.multirate` (whose module body imports cupy) so that a
    memory-sizing query, which ``woof domain`` makes on a CPU-only install, never imports cupy.  It asks
    :func:`multirate_physics_enabled`, so it refuses exactly where the switch is refused."""
    if not multirate_physics_enabled():
        return 1
    raw = os.environ.get("WOOF_MULTIRATE_PBL_STEPS")
    return max(1, int(raw.strip())) if raw is not None and raw.strip() != "" else 2


def sparse_radiation_requested() -> bool:
    """True when ``WOOF_SPARSE_RADIATION`` is asked for (without querying numerics)."""
    return requested_by(SPARSE_RADIATION_ENV) is not None


def sparse_radiation_enabled() -> bool:
    """Switch 3: physics-gated sparse-column radiation (default OFF)."""
    return _switch_enabled(SPARSE_RADIATION_ENV)


_NEST_REASONS = {
    IEVA_LONG_STEP_ENV: (
        "applies a single-domain storm-scale adaptive ceiling/CFL override that does not "
        "scale across multi-resolution nest trees and nest substep ratios"
    ),
    MULTIRATE_PHYSICS_ENV: (
        "held PBL tendencies and deferred microphysics increments would desynchronize "
        "parent-child FORCE and two-way FEEDBACK diabatic states across nest boundaries"
    ),
    SPARSE_RADIATION_ENV: (
        "cached per-driver column radiation snapshots are not re-interpolated on nest "
        "relocation or synchronized across nested boundary coupling"
    ),
}

_DEVICES_REASONS = {
    IEVA_LONG_STEP_ENV: (
        "runtime max_dt override can raise time_step_sound above the static split-slab "
        "halo radius (10 + 3*time_step_sound//2)"
    ),
    MULTIRATE_PHYSICS_ENV: (
        "pending multi-rate increments and per-driver cadence accumulators are not "
        "halo-exchanged across ranks or serialized in split host-store checkpoints"
    ),
    SPARSE_RADIATION_ENV: (
        "conflicts with tilestream.radiation_halo owned-column subsetting and leaves "
        "neighbor halo radiation columns unsynchronized"
    ),
}


def refuse_if_nested(env: str | None = None, *, context: str = "nested domain") -> None:
    """Refuse active storm-scale switch(es) by name on nested trees."""
    targets = ((env, requested_by(env)),) if env is not None else any_requested()
    for sw, by in targets:
        if by is None:
            continue
        _refuse_strict_or_adjoint(by)
        reason = _NEST_REASONS[sw]
        label = f"{by}=1 ({sw})" if by != sw else f"{by}=1"
        raise ValueError(f"{label} is refused on {context}: {reason}")


def refuse_if_split_or_streamed(env: str | None = None, *, road: str = "[devices]") -> None:
    """Refuse active storm-scale switch(es) by name on ``[devices]`` or ``[tiles]`` runs."""
    targets = ((env, requested_by(env)),) if env is not None else any_requested()
    for sw, by in targets:
        if by is None:
            continue
        _refuse_strict_or_adjoint(by)
        from woof.core.devices import DevicesRefused
        reason = _DEVICES_REASONS[sw]
        label = f"{by}=1 ({sw})" if by != sw else f"{by}=1"
        raise DevicesRefused(f"{label} is refused on {road} runs: {reason}")


def validate_experiment_door(exp) -> None:
    """Door-level check for storm-scale switches before device setup or stepping."""
    active = any_requested()
    if not active:
        return
    for _sw, by in active:
        _refuse_strict_or_adjoint(by)
    domains = tuple(getattr(exp, "domains", ()))
    if len(domains) > 1 or any(bool(getattr(getattr(dc, "run", dc), "nested", False)) for dc in domains):
        refuse_if_nested(context="nested trees")
    if getattr(getattr(exp, "devices", None), "enabled", False):
        refuse_if_split_or_streamed(road="[devices]")
    tiles_on = bool(getattr(getattr(exp, "tiles", None), "enabled", False)) or any(
        bool(getattr(getattr(dc, "tiles", None), "enabled", False)) for dc in domains
    )
    if tiles_on:
        refuse_if_split_or_streamed(road="[tiles]")


# ---------------------------------------------------------------------------
# Switch 1 (WOOF_IEVA_LONG_STEP) adaptive timestep & IEVA tuning overrides
# ---------------------------------------------------------------------------

def ieva_override_enabled(cfg=None) -> bool:
    if not ieva_long_step_enabled():
        return False
    if cfg is not None and bool(getattr(cfg, "nested", False)):
        refuse_if_nested(IEVA_LONG_STEP_ENV, context="nested domain")
    return True


def w_crit_cfl_override(default_val: float, cfg=None) -> float:
    if ieva_override_enabled(cfg):
        return _env_float("WOOF_IEVA_LONG_STEP_W_CRIT_CFL", 2.2)
    return float(default_val)


def target_cfl_override(default_val: float) -> float:
    if ieva_long_step_enabled():
        return _env_float("WOOF_IEVA_LONG_STEP_TARGET_CFL", 2.5)
    return float(default_val)


def target_hcfl_override(default_val: float) -> float:
    if ieva_long_step_enabled():
        return _env_float("WOOF_IEVA_LONG_STEP_TARGET_HCFL", 1.10)
    return float(default_val)


def max_dt_override(default_val):
    if ieva_long_step_enabled():
        val = _env_float("WOOF_IEVA_LONG_STEP_MAX_DT", 36.0)
        return Fraction(int(round(val * 100)), 100)
    return default_val


def max_inc_pct_override(default_val: float) -> float:
    if ieva_long_step_enabled():
        return _env_float("WOOF_IEVA_LONG_STEP_MAX_INC_PCT", 10.0)
    return float(default_val)


def sound_speed_override() -> float:
    if ieva_long_step_enabled():
        return _env_float("WOOF_IEVA_LONG_STEP_SOUND_SPEED", 300.0)
    return 300.0


def log_step(period: int, gid: int, dt: float, proposed: float,
             vert: float, horiz: float, sound_steps: int) -> None:
    path = os.environ.get("WOOF_IEVA_LONG_STEP_LOG", "").strip()
    if not path:
        return
    rec = {
        "period": int(period),
        "gid": int(gid),
        "dt": float(dt),
        "proposed": float(proposed),
        "cfl_v": float(vert),
        "cfl_h": float(horiz),
        "time_step_sound": int(sound_steps),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
