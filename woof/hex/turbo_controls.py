"""Opt-in runtime speed controls for hexcore (Turbo Builder B).

Every switch defaults to OFF so untouched runs remain byte-for-byte unchanged
and each optimization can be A/B tested and verified for 0 B bitwise identity.

Environment variables:
  WOOF_HEX_DEFER_HEALTH_LEDGER=1   Wrap WOOF-ArWen run_phase1/run_phase2 in
                                    woof.core.health_ledger.deferring(...)
                                    with async poll() per step and drain() on
                                    history/snapshot/restart boundaries.
  WOOF_HEX_DEFER_HEALTH_LEDGER=0   (default: phase) The scheme health words of
                                    one WOOF-ArWen phase are recorded on the device
                                    and read in ONE drain before the phase
                                    returns, inside its transaction: a refusal
                                    still comes before the step commits, from
                                    the same site and exception type. =0 reads
                                    each word at its site again.
  GPUWM_HEX_NO_ROLLBACK=1           Disable per-step WOOF-ArWen rollback snapshots
                                    (rollback_snapshot=False), skip per-step
                                    scalar_backup / theta_m_before DtoD copies,
                                    defer 4B/8B DtoH checks, and cache device
                                    pointer tables / zero planes.
  WOOF_HEX_CACHE_PTR_TABLES=0      (on by default) Cache device pointer tables and shared
                                    zero_rate planes across steps (also enabled
                                    by GPUWM_HEX_NO_ROLLBACK=1).
  WOOF_HEX_VALIDATE_CADENCE=N      Run validate_prep_v841_f32 and
                                    solve_region_validate_v841 on step 1,
                                    every N steps (N>0), and history/final
                                    steps (N=0 -> step 1 + history/final only).
  GPUWM_HEX_SINGLE_PASS_CLAMP=1     Run clamp_wsm6_v841_f32 in 1 pass
                                    (apply_clamp=1) instead of 2 passes.
  GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION=1
                                    Fuse acoustic_prepare + acoustic_rs_ts +
                                    acoustic_column_solve_fused into one
                                    cell-local kernel on global meshes
                                    (nlev <= 144), eliminating rs/ts HBM traffic.
  GPUWM_HEX_FUSED_DAMP_RU_MULTI=1   Enable fused divergence_damping_3d +
                                    acoustic_ru_chunk_v841 on multi-rank runs
                                    for interior acoustic substeps.
  WOOF_HEX_DEFER_RUC_SYNC=1        Skip per-step (1,),(1,) RUC preflight and
                                    blocking stream.synchronize()/errors.get()
                                    after step 1 (always runs on step 1).
"""

from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
import os
from typing import Any, Sequence

import numpy as np

_ON_VALUES = frozenset(("1", "on", "true", "yes"))
_TABLE_CACHE_LIMIT = 512

# Per-context step/history metadata and step-scoped HealthLedger.
_STEP_CONTEXT: ContextVar[tuple[int | None, bool]] = ContextVar(
    "hexcore_turbo_step_context", default=(None, False)
)
_STEP_LEDGER: ContextVar[Any] = ContextVar(
    "hexcore_turbo_step_ledger", default=None
)

_UINT64_TABLE_CACHE: OrderedDict[tuple[int, tuple[int, ...]], Any] = OrderedDict()
_INT32_TABLE_CACHE: OrderedDict[tuple[int, tuple[int, ...]], Any] = OrderedDict()
_ZERO_PLANE_CACHE: dict[tuple[int, tuple[int, ...]], Any] = {}


def _flag_on(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    return str(raw).strip().lower() in _ON_VALUES


def defer_health_ledger_enabled() -> bool:
    return _flag_on("WOOF_HEX_DEFER_HEALTH_LEDGER")


def phase_health_ledger_enabled() -> bool:
    """On by default (1 Dec 2026): each WOOF-ArWen phase drains its own ledger before it returns.

    THE COST THIS ENDS (60 km gfs_v17, a 96 GB workstation card): each scheme status word and each
    validated physics output was its own blocking read inside the phase, so the card drained and idled behind
    the host's Python between them, about 57 reads a step. Recorded on the device and read in one drain at the
    end of the phase, the same checks refuse the same step before it commits; history bytes are unchanged.
    WOOF_HEX_DEFER_HEALTH_LEDGER=0 restores the read at every site; =1 is the commit-time opt-in above.
    """
    raw = os.environ.get("WOOF_HEX_DEFER_HEALTH_LEDGER")
    if raw is None or not str(raw).strip():
        return True
    value = str(raw).strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    return not _flag_on("WOOF_HEX_DEFER_HEALTH_LEDGER")


def no_rollback_enabled() -> bool:
    return _flag_on("GPUWM_HEX_NO_ROLLBACK")


def cache_ptr_tables_enabled() -> bool:
    # On by default (27 Nov 2026): 0 bytes at 60 km, tempo_edmf and the default suite, default and strict numerics.
    # WOOF_HEX_CACHE_PTR_TABLES=0 builds the tables every step again.
    raw = os.environ.get("WOOF_HEX_CACHE_PTR_TABLES")
    if raw is not None and str(raw).strip().lower() in ("0", "off", "false", "no"):
        return no_rollback_enabled()
    return True


def single_pass_clamp_enabled() -> bool:
    return _flag_on("GPUWM_HEX_SINGLE_PASS_CLAMP")


def _flag_explicit(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    val = str(raw).strip().lower()
    if val in _ON_VALUES:
        return True
    if val in ("0", "off", "false", "no"):
        return False
    return None


PROVEN_FWD_SPEED_SHAPES: tuple[tuple[str, bool, int, int, int], ...] = (
    # (suite, is_regional, n_cells, n_levels, world_size)
    ("gfs_v17", False, 163842, 55, 1),
    ("gfs_v17", False, 655362, 55, 2),
    ("gfs_v17", False, 2621442, 55, 4),
    ("hrrrv5", True, 59419, 59, 1),
    ("hrrrv5", True, 2341818, 59, 8),
)


def _refuse_if_strict(flag_name: str) -> None:
    from . import numerics
    if numerics.is_strict():
        raise ValueError(f"{flag_name}=1 is refused under strict numerics (--numerics strict)")


#: Every switch that turns on part of the experimental fast path, by name, and the name prefix of the fast kernels'
#: own sub-switches. A strict-numerics proof run in its own process (the regional class mint and the contract deck)
#: starts without them; see :func:`strict_proof_environment`.
FORWARD_SPEED_SWITCHES: tuple[str, ...] = (
    "GPUWM_FWD_SPEED",
    "WOOF_HEX_FAST_DYCORE",
    "WOOF_HEX_FAST_IO",
    "GPUWM_HEX_WARM_PARENT_INCLUDES",
    "WOOF_HEX_P2P_HALO",
    "WOOF_HEX_GFS_V17_CACHE",
    "WOOF_GFS_V17_FP32_POOL",
)
FORWARD_SPEED_PREFIXES: tuple[str, ...] = ("GPUWM_HEX_FAST_",)


def strict_proof_environment(environ: Any = None) -> dict[str, str]:
    """A copy of ``environ`` (default ``os.environ``) without the fast-path switches, for a strict proof process.

    THE BREAKAGE THIS PREVENTS (0.7.1 card check): ``GPUWM_FWD_SPEED=1 woof hex regional ...`` stopped at its
    contract stage with "regional class mint run 1 exited 1". The mint runs in strict numerics, it inherited the
    user's switch, and fast mode refuses strict numerics. The mint and the contract deck prove the default strict
    kernels, which the fast path never takes part in, so they run without the switches; the forecast keeps them.
    A user who asks for fast mode together with ``--numerics strict`` on a forecast is still refused.
    """
    source = os.environ if environ is None else environ
    return {name: value for name, value in source.items()
            if name not in FORWARD_SPEED_SWITCHES and not name.startswith(FORWARD_SPEED_PREFIXES)}


def fwd_speed_enabled() -> bool:
    """Unified opt-in forward speedup master switch (GPUWM_FWD_SPEED=1, default OFF; refused in strict mode)."""
    if not _flag_on("GPUWM_FWD_SPEED"):
        return False
    _refuse_if_strict("GPUWM_FWD_SPEED")
    return True


def fast_dycore_enabled() -> bool:
    """Opt-in fast MPAS forward dycore (WOOF_HEX_FAST_DYCORE=1 or GPUWM_FWD_SPEED=1, default OFF; refused in strict)."""
    fwd_on = fwd_speed_enabled()
    exp = _flag_explicit("WOOF_HEX_FAST_DYCORE")
    if exp is True:
        _refuse_if_strict("WOOF_HEX_FAST_DYCORE")
        return True
    if exp is False:
        return False
    return fwd_on


def fast_io_enabled() -> bool:
    """Opt-in fast lossless NetCDF-4 history I/O (WOOF_HEX_FAST_IO=1 or GPUWM_FWD_SPEED=1; refused in strict)."""
    fwd_on = fwd_speed_enabled()
    exp = _flag_explicit("WOOF_HEX_FAST_IO")
    if exp is True:
        _refuse_if_strict("WOOF_HEX_FAST_IO")
        return True
    if exp is False:
        return False
    return fwd_on


def warm_parent_includes_enabled() -> bool:
    """Opt-in SHA-256 hashing of parent-dir relative CUDA headers in kernel_warm (refused in strict)."""
    fwd_on = fwd_speed_enabled()
    exp = _flag_explicit("GPUWM_HEX_WARM_PARENT_INCLUDES")
    if exp is True:
        _refuse_if_strict("GPUWM_HEX_WARM_PARENT_INCLUDES")
        return True
    if exp is False:
        return False
    return fwd_on


def p2p_halo_enabled() -> bool:
    """Opt-in GPU-Direct PIX P2P halo exchange (requires GPUWM_FWD_SPEED=1 and WOOF_HEX_P2P_HALO=1).

    Default OFF: unset or ``0`` keeps the existing shared-host-memory path with
    zero NVML probes, visibility changes, IPC allocations, or wire framing.
    Explicit ``GPUWM_FWD_SPEED=0`` (or unset) always wins over ``WOOF_HEX_P2P_HALO=1``.
    When ``GPUWM_FWD_SPEED=1`` is active, values outside ``0`` and ``1`` are rejected.
    """
    if not fwd_speed_enabled():
        return False
    raw = os.environ.get("WOOF_HEX_P2P_HALO")
    if raw is None or not str(raw).strip():
        return False
    val = str(raw).strip()
    if val == "0":
        return False
    if val == "1":
        return True
    raise ValueError(f"WOOF_HEX_P2P_HALO must be 0 or 1, got {raw!r}")


def require_proven_fwd_speed_shape(
    *,
    suite: str | None,
    n_cells: int | None,
    n_levels: int | None,
    world_size: int = 1,
    is_regional: bool = False,
    local_timestep: bool = False,
    fullstep_local_timestep: bool = False,
) -> None:
    """Refuse strict numerics by name when GPUWM_FWD_SPEED=1 or a fast sub-switch is set; any shape runs (0.7.2)."""
    fwd_on = fwd_speed_enabled()
    dyc_on = fast_dycore_enabled()
    io_on = fast_io_enabled()
    warm_on = warm_parent_includes_enabled()
    if not (fwd_on or dyc_on):
        return
    active_switch = "GPUWM_FWD_SPEED" if fwd_on else "WOOF_HEX_FAST_DYCORE"
    proven_desc = (
        "gfs_v17 global 60 km (x1.163842, 163842 cells, 55 levels, 1 rank), "
        "gfs_v17 global 30 km (x1.655362, 655362 cells, 55 levels, 2 ranks), "
        "gfs_v17 global 15 km (x1.2621442, 2621442 cells, 55 levels, 4 ranks), "
        "hrrrv5 regional 3 km (59419 cells, 59 levels, 1 rank), or "
        "hrrrv5 regional CONUS 3 km (2341818 cells, 59 levels, 8 ranks); non-LTS, fast numerics"
    )
    # 0.7.2: the shape list no longer refuses anything. It was a list of the shapes that had been run, not of shapes
    # known to break; fast mode is opt-in and experimental, and it now runs on any suite, mesh, level count and rank
    # count (global and regional, with or without local time stepping). PROVEN_FWD_SPEED_SHAPES stays as the record
    # of the shapes measured for a release; docs/gfs-v17.md lists them with their numbers.
    return


def lift_engine_fwd_speed_shape_list() -> bool:
    """Stop gpuwm 3.0.9's own fast-mode shape list from refusing a gfs_v17 run; True when it changed anything.

    gpuwm 3.0.9 builds its binary32 GFS v17 host through ``woof.core.gfs_v17_pool_f32.require_proven_fwd_speed_shape``,
    which with ``GPUWM_FWD_SPEED=1`` refuses every column and level count but three it lists. That list, like the one
    this module carried until 0.7.2, recorded what had been run, not what was known to fail. gpuwm 3.0.10 removes it in
    the engine; until that engine is installed, the drivers call this before they hand the engine its GFS v17 start, in
    the process that builds the host. The engine's strict-numerics refusal is kept: the replacement still calls the
    engine's own master-switch check. A no-op when fast mode is off, when the engine has no such list, or when it has
    already been lifted."""
    if not (fwd_speed_enabled() or fast_dycore_enabled()):
        return False
    try:
        from woof.core import gfs_v17_pool_f32 as _pool
    except Exception:  # an engine without the binary32 pool has no list to lift
        return False
    gate = getattr(_pool, "require_proven_fwd_speed_shape", None)
    master = getattr(_pool, "_fwd_speed_master", None)
    if gate is None or master is None or getattr(gate, "_gpuwm_hex_shape_list_lifted", False):
        return False
    if not getattr(_pool, "PROVEN_FWD_SPEED_PARTITIONED_SHAPES", None):
        return False

    def _strict_only(ncol, nlev, numerics_mode="fast", nmesh=None):  # noqa: ARG001 - the engine's signature
        master(numerics_mode)  # raises under strict numerics, as the engine's gate did

    _strict_only._gpuwm_hex_shape_list_lifted = True
    _pool.require_proven_fwd_speed_shape = _strict_only
    return True


def global_acoustic_fusion_enabled() -> bool:
    return _flag_on("GPUWM_HEX_GLOBAL_ACOUSTIC_FUSION")


def fused_damp_ru_multi_enabled() -> bool:
    return _flag_on("GPUWM_HEX_FUSED_DAMP_RU_MULTI")


def defer_ruc_sync_enabled() -> bool:
    exp = _flag_explicit("WOOF_HEX_DEFER_RUC_SYNC")
    if exp is not None:
        return exp
    return fwd_speed_enabled()


def validate_cadence() -> int | None:
    raw = os.environ.get("WOOF_HEX_VALIDATE_CADENCE")
    if raw is None or not str(raw).strip():
        if fwd_speed_enabled():
            return 0
        return None
    value = int(str(raw).strip())
    if value < 0:
        raise ValueError(
            f"WOOF_HEX_VALIDATE_CADENCE must be >= 0, got {value}"
        )
    return value


def set_step_context(step: int | None, *, is_history: bool = False) -> None:
    _STEP_CONTEXT.set((None if step is None else int(step), bool(is_history)))


def current_step_context() -> tuple[int | None, bool]:
    return _STEP_CONTEXT.get()


def should_validate(
    *,
    force: bool = False,
    step: int | None = None,
    is_history: bool | None = None,
) -> bool:
    if force:
        return True
    cadence = validate_cadence()
    if cadence is None:
        return True
    ctx_step, ctx_history = _STEP_CONTEXT.get()
    eff_step = ctx_step if step is None else int(step)
    eff_history = ctx_history if is_history is None else bool(is_history)
    if eff_history:
        return True
    if eff_step is None or eff_step <= 1:
        return True
    if cadence == 0:
        return False
    return (eff_step % cadence) == 0


def set_step_ledger(ledger: Any) -> None:
    _STEP_LEDGER.set(ledger)


def get_step_ledger() -> Any:
    return _STEP_LEDGER.get()


def _make_ledger_raiser(message: str, error_cls: type[Exception]):
    def _describe(flags: int) -> None:
        raise error_cls(f"{message} (deferred health flag={flags})")

    return _describe


def defer_validation_word(
    flag: Any,
    *,
    site: str,
    message: str,
    error_cls: type[Exception] = FloatingPointError,
    allow_cadence_skip: bool = True,
) -> bool:
    """Defer a 1-element device int32/uint32 status word off the critical path.

    Returns True when the caller should skip its immediate blocking DtoH readback
    (the word has been recorded into an active DeferredChecks/HealthLedger or
    skipped under an active validation cadence), or False when the caller must
    perform its normal immediate readback.
    """
    from .mpasphys.deferred_checks_v842 import active as _deferred_active, defer as _defer_word

    if _deferred_active() is not None:
        _defer_word(flag, message, error=error_cls)
        return True

    cadence_skip = allow_cadence_skip and not should_validate()
    want_defer = defer_health_ledger_enabled() or no_rollback_enabled() or cadence_skip
    if not want_defer:
        return False

    ledger = None
    try:
        from woof.core import health_ledger as _hl

        ledger = _hl.active()
    except Exception:
        ledger = None
    if ledger is None:
        ledger = _STEP_LEDGER.get()

    if ledger is not None:
        ledger.record(site, flag, _make_ledger_raiser(message, error_cls))
        return True

    # If cadence explicitly requested skipping validation on this interior step,
    # skip even when no ledger is installed.
    if cadence_skip:
        return True

    return False


def cached_uint64_table(cp: Any, ptrs: Sequence[int]) -> Any:
    """Return a cached resident uint64 pointer table keyed by (device, ptrs)."""
    dev = int(cp.cuda.runtime.getDevice())
    key = (dev, tuple(int(p) for p in ptrs))
    found = _UINT64_TABLE_CACHE.get(key)
    if found is not None:
        _UINT64_TABLE_CACHE.move_to_end(key)
        return found
    arr = cp.asarray(np.asarray(key[1], dtype=np.uint64))
    _UINT64_TABLE_CACHE[key] = arr
    if len(_UINT64_TABLE_CACHE) > _TABLE_CACHE_LIMIT:
        _UINT64_TABLE_CACHE.popitem(last=False)
    return arr


def cached_int32_array(cp: Any, values: Sequence[int]) -> Any:
    """Return a cached resident int32 small table keyed by (device, values)."""
    dev = int(cp.cuda.runtime.getDevice())
    key = (dev, tuple(int(v) for v in values))
    found = _INT32_TABLE_CACHE.get(key)
    if found is not None:
        _INT32_TABLE_CACHE.move_to_end(key)
        return found
    arr = cp.asarray(np.asarray(key[1], dtype=np.int32))
    _INT32_TABLE_CACHE[key] = arr
    if len(_INT32_TABLE_CACHE) > _TABLE_CACHE_LIMIT:
        _INT32_TABLE_CACHE.popitem(last=False)
    return arr


def cached_zero_plane(cp: Any, shape: tuple[int, ...]) -> Any:
    """Return a cached read-only float32 zero array keyed by (device, shape)."""
    dev = int(cp.cuda.runtime.getDevice())
    key = (dev, tuple(int(d) for d in shape))
    found = _ZERO_PLANE_CACHE.get(key)
    if found is None:
        if len(_ZERO_PLANE_CACHE) >= 32:
            _ZERO_PLANE_CACHE.clear()
        found = cp.zeros(key[1], dtype=cp.float32)
        _ZERO_PLANE_CACHE[key] = found
    return found


__all__ = [
    "cache_ptr_tables_enabled",
    "cached_int32_array",
    "cached_uint64_table",
    "cached_zero_plane",
    "current_step_context",
    "defer_health_ledger_enabled",
    "phase_health_ledger_enabled",
    "defer_ruc_sync_enabled",
    "defer_validation_word",
    "fast_dycore_enabled",
    "fast_io_enabled",
    "PROVEN_FWD_SPEED_SHAPES",
    "fwd_speed_enabled",
    "FORWARD_SPEED_PREFIXES",
    "FORWARD_SPEED_SWITCHES",
    "strict_proof_environment",
    "p2p_halo_enabled",
    "lift_engine_fwd_speed_shape_list",
    "require_proven_fwd_speed_shape",
    "warm_parent_includes_enabled",
    "fused_damp_ru_multi_enabled",
    "get_step_ledger",
    "global_acoustic_fusion_enabled",
    "no_rollback_enabled",
    "set_step_context",
    "set_step_ledger",
    "should_validate",
    "single_pass_clamp_enabled",
    "validate_cadence",
]
