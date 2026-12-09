"""Switch 2: Conservative Multi-Rate Physics (``WOOF_MULTIRATE_PHYSICS=1``).

Strictly OFF by default (100% bitwise-untouched baseline). Active only when
``WOOF_MULTIRATE_PHYSICS=1`` (or ``WOOF_STORM_SCALE_FAST=1`` with
``WOOF_MULTIRATE_PHYSICS`` not explicitly set to ``0``).

Configurable sub-knobs when active:
  - ``WOOF_MULTIRATE_PBL_STEPS`` (int >= 1, default ``2``): run SFCLAY+LSM+PBL
    every ``N_pbl`` steps with exact accumulated ``dtbl = sum(dt)`` so surface
    fluxes and implicit soil/PBL updates remain strictly conservative on adaptive
    clocks.
  - ``WOOF_MULTIRATE_PBL_EXTRAP`` (``"hold"`` | ``"ab2"``, default ``"hold"``):
    zero-order tendency hold or bounded midpoint Adams-Bashforth extrapolation
    of ``(rtheta, rqv, ru, rv)`` across skipped steps.
  - ``WOOF_MULTIRATE_MP_STEPS`` (int >= 1, default ``1``): run microphysics every
    ``N_mp`` steps (always due on step 1 and ``refl_10cm_due`` output steps) with
    exact accumulated ``dt_mp = sum(dt)``. Defaults to ``1`` for zero-ripple MSLP.
  - ``WOOF_MULTIRATE_MP_SMOOTH`` (0 | 1, default ``0``): when ``N_mp >= 2``,
    conservatively spread the microphysics heating (``thp``) and hydrometeor
    increments 50/50 across step ``k`` and skipped step ``k+1``, conserving 100%
    of total latent heat and water mass while halving per-step diabatic shocks.
"""
from __future__ import annotations

import os
import weakref

import cupy as cp
import numpy as np

from woof.core import storm_scale_fast as ssf


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return max(1, int(raw.strip())) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{name}={raw!r} is not recognized; use 1/0, on/off, true/false, or yes/no"
    )


def pbl_steps() -> int:
    return ssf.multirate_pbl_steps()


def pbl_extrap_mode() -> str:
    if not ssf.multirate_physics_enabled():
        return "hold"
    mode = os.environ.get("WOOF_MULTIRATE_PBL_EXTRAP", "hold").strip().lower() or "hold"
    if mode not in ("hold", "ab2"):
        raise ValueError(f"WOOF_MULTIRATE_PBL_EXTRAP must be 'hold' or 'ab2', got {mode!r}")
    return mode


def mp_steps() -> int:
    if not ssf.multirate_physics_enabled():
        return 1
    return _env_int("WOOF_MULTIRATE_MP_STEPS", 1)


def mp_smooth_enabled() -> bool:
    if not ssf.multirate_physics_enabled():
        return False
    return _env_bool("WOOF_MULTIRATE_MP_SMOOTH", False)


class _PblState:
    __slots__ = (
        "step_idx", "dt_accum", "last_eval_t", "prev_eval_t",
        "curr_rates", "prev_rates", "extrap_bufs", "n_calls", "n_skipped",
    )

    def __init__(self):
        self.step_idx = 0
        self.dt_accum = 0.0
        self.last_eval_t = 0.0
        self.prev_eval_t = 0.0
        self.curr_rates: dict[str, cp.ndarray] | None = None
        self.prev_rates: dict[str, cp.ndarray] | None = None
        self.extrap_bufs: dict[str, cp.ndarray] = {}
        self.n_calls = 0
        self.n_skipped = 0


_PBL_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_AB2_FIELDS = ("rtheta", "rqv", "ru", "rv")


def pbl_step_decision(driver, dt: float, now: float, *, cfg=None) -> tuple[bool, float]:
    """Return ``(is_due, dtbl_seconds)`` for conservative multi-rate PBL/SFCLAY/LSM."""
    n_pbl = pbl_steps()
    if n_pbl <= 1:
        return True, float(dt)
    if cfg is not None and bool(getattr(cfg, "nested", False)):
        ssf.refuse_if_nested(ssf.MULTIRATE_PHYSICS_ENV, context="nested domain")
    st = _PBL_STATES.get(driver)
    if st is None:
        st = _PblState()
        _PBL_STATES[driver] = st

    st.dt_accum += float(dt)
    due = (st.step_idx == 0) or (st.step_idx % n_pbl == 0)
    st.step_idx += 1

    if due:
        dtbl = st.dt_accum
        st.dt_accum = 0.0
        st.n_calls += 1
        return True, dtbl
    st.n_skipped += 1
    return False, float(dt)


def pbl_after_eval(driver, now: float) -> None:
    """Snapshot PBL tendencies after a due evaluation when AB2 extrapolation is enabled."""
    if pbl_steps() <= 1 or pbl_extrap_mode() != "ab2":
        return
    st = _PBL_STATES.get(driver)
    if st is None:
        return
    pbl = driver.pbl_tendencies
    if pbl is None:
        return
    st.prev_rates = st.curr_rates
    st.prev_eval_t = st.last_eval_t
    st.curr_rates = {}
    for name in _AB2_FIELDS:
        arr = getattr(pbl, name, None)
        if arr is not None:
            st.curr_rates[name] = arr.copy()
    st.last_eval_t = float(now)


def pbl_apply_extrap(driver, now: float) -> None:
    """Apply bounded midpoint AB2 extrapolation to held ``pbl_tendencies`` on skipped steps."""
    if pbl_steps() <= 1 or pbl_extrap_mode() != "ab2":
        return
    st = _PBL_STATES.get(driver)
    if st is None or st.curr_rates is None or st.prev_rates is None:
        return
    dt_span = st.last_eval_t - st.prev_eval_t
    if dt_span <= 1.0e-6:
        return
    alpha = min(0.5, max(0.0, 0.5 * (float(now) - st.last_eval_t) / dt_span))
    if alpha <= 0.0:
        return
    pbl = driver.pbl_tendencies
    a_f = np.float32(alpha)
    for name in _AB2_FIELDS:
        c = st.curr_rates.get(name)
        p = st.prev_rates.get(name)
        if c is not None and p is not None:
            buf = st.extrap_bufs.get(name)
            if buf is None or buf.shape != c.shape:
                buf = cp.empty_like(c)
                st.extrap_bufs[name] = buf
            cp.subtract(c, p, out=buf)
            buf *= a_f
            buf += c
            setattr(pbl, name, buf)


def pbl_restore_curr(driver) -> None:
    """Restore un-extrapolated ``curr_rates`` onto ``driver.pbl_tendencies`` if needed."""
    if pbl_steps() <= 1 or pbl_extrap_mode() != "ab2":
        return
    st = _PBL_STATES.get(driver)
    if st is None or st.curr_rates is None:
        return
    pbl = driver.pbl_tendencies
    if pbl is None:
        return
    for name, c in st.curr_rates.items():
        setattr(pbl, name, c)


def pbl_checkpoint_payload(driver) -> tuple[dict | None, dict[str, object]]:
    """Serialize active multi-rate PBL state for bit-exact restart continuation."""
    if pbl_steps() <= 1:
        return None, {}
    st = _PBL_STATES.get(driver)
    if st is None:
        return None, {}
    meta = {
        "step_idx": int(st.step_idx),
        "dt_accum": float(st.dt_accum),
        "last_eval_t": float(st.last_eval_t),
        "prev_eval_t": float(st.prev_eval_t),
        "n_calls": int(st.n_calls),
        "n_skipped": int(st.n_skipped),
        "bldt_seconds": float(getattr(driver, "bldt_seconds", 0.0)),
        "has_curr": st.curr_rates is not None,
        "has_prev": st.prev_rates is not None,
    }
    arrays: dict[str, object] = {}
    if st.curr_rates is not None:
        for name, arr in st.curr_rates.items():
            arrays[f"longstep/mr_pbl/curr/{name}"] = arr
    if st.prev_rates is not None:
        for name, arr in st.prev_rates.items():
            arrays[f"longstep/mr_pbl/prev/{name}"] = arr
    return meta, arrays


def pbl_restore_payload(driver, meta: dict | None, stored: dict, asarray) -> None:
    """Restore multi-rate PBL state from a checkpoint."""
    if not meta:
        return
    st = _PblState()
    st.step_idx = int(meta["step_idx"])
    st.dt_accum = float(meta["dt_accum"])
    st.last_eval_t = float(meta["last_eval_t"])
    st.prev_eval_t = float(meta["prev_eval_t"])
    st.n_calls = int(meta["n_calls"])
    st.n_skipped = int(meta["n_skipped"])
    if "bldt_seconds" in meta:
        driver.bldt_seconds = float(meta["bldt_seconds"])
    if meta.get("has_curr"):
        st.curr_rates = {}
        for name in _AB2_FIELDS:
            k = f"mr_pbl/curr/{name}"
            if k in stored:
                st.curr_rates[name] = asarray(stored[k]).copy()
    if meta.get("has_prev"):
        st.prev_rates = {}
        for name in _AB2_FIELDS:
            k = f"mr_pbl/prev/{name}"
            if k in stored:
                st.prev_rates[name] = asarray(stored[k]).copy()
    _PBL_STATES[driver] = st


# ---------------------------------------------------------------------------
# Conservative Multi-Rate Microphysics (with optional 2-step 50/50 spreading)
# ---------------------------------------------------------------------------

_MP_SPREAD_FIELDS = (
    "thp", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "ni", "nr", "nc", "ng", "nh",
)


class _MpState:
    __slots__ = (
        "step_idx", "dt_accum", "n_calls", "n_skipped",
        "has_pending", "pre_bufs", "rem_bufs",
    )

    def __init__(self):
        self.step_idx = 0
        self.dt_accum = 0.0
        self.n_calls = 0
        self.n_skipped = 0
        self.has_pending = False
        self.pre_bufs: dict[str, cp.ndarray] = {}
        self.rem_bufs: dict[str, cp.ndarray] = {}


_MP_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _get_mp_state(state) -> _MpState:
    st = _MP_STATES.get(state)
    if st is None:
        st = _MpState()
        _MP_STATES[state] = st
    return st


def mp_step_decision(state, dt: float, *, force_due: bool = False, cfg=None) -> tuple[bool, float]:
    """Return ``(is_due, dt_mp_accum)`` for conservative multi-rate microphysics."""
    n_mp = mp_steps()
    if n_mp <= 1:
        return True, float(dt)
    if cfg is not None and bool(getattr(cfg, "nested", False)):
        ssf.refuse_if_nested(ssf.MULTIRATE_PHYSICS_ENV, context="nested domain")
    st = _get_mp_state(state)

    st.dt_accum += float(dt)
    st.step_idx += 1
    due = (st.step_idx == 1) or (st.step_idx % n_mp == 0) or bool(force_due)
    if due:
        dt_mp = st.dt_accum
        st.dt_accum = 0.0
        st.n_calls += 1
        return True, dt_mp
    st.n_skipped += 1
    return False, 0.0


def mp_apply_pending(state) -> bool:
    """Apply any held second-half microphysics increment onto ``state``."""
    st = _MP_STATES.get(state)
    if st is None or not st.has_pending:
        return False
    zero = np.float32(0.0)
    for name, rem in st.rem_bufs.items():
        arr = getattr(state, name, None)
        if arr is None:
            continue
        arr += rem
        if name != "thp":
            cp.maximum(arr, zero, out=arr)
    st.has_pending = False
    return True


def mp_capture_pre(state) -> dict[str, cp.ndarray]:
    """Capture pre-microphysics fields into reusable GPU buffers for 50/50 spreading."""
    st = _get_mp_state(state)
    captured: dict[str, cp.ndarray] = {}
    for name in _MP_SPREAD_FIELDS:
        arr = getattr(state, name, None)
        if arr is None:
            continue
        buf = st.pre_bufs.get(name)
        if buf is None or buf.shape != arr.shape or buf.dtype != arr.dtype:
            buf = cp.empty_like(arr)
            st.pre_bufs[name] = buf
        cp.copyto(buf, arr)
        captured[name] = buf
    return captured


def mp_should_split_next(state, *, force_due: bool) -> bool:
    """True when the current due step should apply 50% now and defer 50% to next step."""
    if not mp_smooth_enabled():
        return False
    n_mp = mp_steps()
    if n_mp < 2 or force_due:
        return False
    st = _MP_STATES.get(state)
    if st is None:
        return False
    if st.step_idx <= 1:
        return False
    next_due = ((st.step_idx + 1) % n_mp == 0)
    return not next_due


def mp_split_and_store_half(state, pre_bufs: dict[str, cp.ndarray]) -> None:
    """Split ``(post - pre)`` conservatively 50/50: keep first half now, defer exact remainder."""
    st = _get_mp_state(state)
    half_f = np.float32(0.5)
    for name, pre in pre_bufs.items():
        arr = getattr(state, name, None)
        if arr is None:
            continue
        rem = st.rem_bufs.get(name)
        if rem is None or rem.shape != arr.shape or rem.dtype != arr.dtype:
            rem = cp.empty_like(arr)
            st.rem_bufs[name] = rem
        cp.subtract(arr, pre, out=rem)
        first_half = rem * half_f
        cp.subtract(rem, first_half, out=rem)
        cp.add(pre, first_half, out=arr)
    st.has_pending = True


def mp_checkpoint_payload(state) -> tuple[dict | None, dict[str, object]]:
    """Serialize active multi-rate microphysics state for bit-exact restarts."""
    if mp_steps() <= 1:
        return None, {}
    st = _MP_STATES.get(state)
    if st is None:
        return None, {}
    meta = {
        "step_idx": int(st.step_idx),
        "dt_accum": float(st.dt_accum),
        "n_calls": int(st.n_calls),
        "n_skipped": int(st.n_skipped),
        "has_pending": bool(st.has_pending),
        "pending_fields": sorted(st.rem_bufs.keys()) if st.has_pending else [],
    }
    arrays: dict[str, object] = {}
    if st.has_pending:
        for name in meta["pending_fields"]:
            arrays[f"longstep/mr_mp/rem/{name}"] = st.rem_bufs[name]
    return meta, arrays


def mp_restore_payload(state, meta: dict | None, stored: dict, asarray) -> None:
    """Restore multi-rate microphysics state from a checkpoint."""
    if not meta:
        return
    st = _MpState()
    st.step_idx = int(meta["step_idx"])
    st.dt_accum = float(meta["dt_accum"])
    st.n_calls = int(meta["n_calls"])
    st.n_skipped = int(meta["n_skipped"])
    st.has_pending = bool(meta.get("has_pending", False))
    if st.has_pending:
        for name in meta.get("pending_fields", []):
            k = f"mr_mp/rem/{name}"
            if k in stored:
                st.rem_bufs[name] = asarray(stored[k]).copy()
    _MP_STATES[state] = st
