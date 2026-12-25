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
  WOOF_HEX_NO_ROLLBACK=1           Disable per-step WOOF-ArWen rollback snapshots
                                    (rollback_snapshot=False), skip per-step
                                    scalar_backup / theta_m_before DtoD copies,
                                    defer 4B/8B DtoH checks, and cache device
                                    pointer tables / zero planes.
  WOOF_HEX_CACHE_PTR_TABLES=0      (on by default) Cache device pointer tables and shared
                                    zero_rate planes across steps (also enabled
                                    by WOOF_HEX_NO_ROLLBACK=1).
  WOOF_HEX_VALIDATE_CADENCE=N      Run validate_prep_v841_f32 and
                                    solve_region_validate_v841 on step 1,
                                    every N steps (N>0), and history/final
                                    steps (N=0 -> step 1 + history/final only).
  GPUWM_HEX_SINGLE_PASS_CLAMP=1     Run clamp_wsm6_v841_f32 in 1 pass
                                    (apply_clamp=1) instead of 2 passes.
  WOOF_HEX_DEFER_RUC_SYNC=1        Skip per-step (1,),(1,) RUC preflight and
                                    blocking stream.synchronize()/errors.get()
                                    after step 1 (always runs on step 1).
"""

from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
import importlib.util
import os
import sys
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


def _flag_on(name: str, environ: Any = None) -> bool:
    raw = (os.environ if environ is None else environ).get(name)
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
    return _flag_on("WOOF_HEX_NO_ROLLBACK")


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
    "WOOF_HEX_WARM_PARENT_INCLUDES",
    "WOOF_HEX_P2P_HALO",
    "WOOF_HEX_GFS_V17_CACHE",
    "WOOF_GFS_V17_FP32_POOL",
    "WOOF_HEX_MOVING_BUDGET_GPU",
    "WOOF_HEX_GFS_V17_FAST_DEFAULT",
    "WOOF_HEX_FAST_DEFAULT",
)
FORWARD_SPEED_PREFIXES: tuple[str, ...] = ("GPUWM_HEX_FAST_", "WOOF_HEX_FAST_")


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
            if name not in FORWARD_SPEED_SWITCHES and name not in FAST_PART_SWITCHES
            and name not in FWD_SPEED_ENGINE_WORDS
            and not name.startswith(FORWARD_SPEED_PREFIXES)}


#: The engine's own binary32 GFS v17 column words that ``GPUWM_FWD_SPEED=1`` turns on (0.7.6). woof reads them as
#: developer words: ``WOOF_SATMEDMF_FAST_FLOAT`` runs the SA-TKE-EDMF boundary layer in binary32,
#: ``WOOF_SATMEDMF_SCALAR_PROMOTE`` keeps that binary32 column's per-column scalars in registers, and
#: ``WOOF_SAS_FAST_FLOAT`` runs the SAS deep and shallow convection in binary32. The engine ignores all three under
#: strict numerics.
#: THE GAP THIS CLOSES: the 60 km gfs_v17 fast measurements were made with ``GPUWM_FWD_SPEED=1`` and these three
#: words, but the umbrella did not set them, so ``GPUWM_FWD_SPEED=1`` alone ran both columns in binary64 and was not
#: the configuration that was measured. A word the user set (``=0`` included) is kept.
FWD_SPEED_ENGINE_WORDS: tuple[str, ...] = (
    "WOOF_SATMEDMF_FAST_FLOAT",
    "WOOF_SATMEDMF_SCALAR_PROMOTE",
    "WOOF_SAS_FAST_FLOAT",
    # 0.7.15: every other kernel the engine compiles for the run (woof.fp32, gpuwm 3.1.0 and later). ArWen's own doors
    # take it by default; a hex run enters none of them, so the GFS columns kept their binary64 words without this one.
    "WOOF_BINARY32",
    # 0.7.15: the engine's fast legacy RRTMG (one-kernel solvers) and Thompson powers, its own default since 3.0.13. The word
    # is set by ArWen's doors alone, so both routes' radiation kept the ordinary solvers with their per-g-point work arrays.
    "WOOF_FAST_DEFAULTS",
)


def _strict_in_environment(env: Any) -> bool:
    return any(str(env.get(name, "") or "").strip().lower() == "strict"
               for name in ("WOOF_HEX_NUMERICS", "GPUWM_NUMERICS"))


def apply_fwd_speed_engine_words(environ: Any = None, argv: Sequence[str] = ()) -> tuple[str, ...]:
    """Under ``GPUWM_FWD_SPEED=1`` set each of :data:`FWD_SPEED_ENGINE_WORDS` the user left unset to ``1``.

    Called by the console door before any door runs (``woof.hex.cli.main``), so every process the run starts
    inherits the words. Nothing is set when the umbrella is off, or when strict numerics is asked for in the
    environment or on the command line (``--numerics strict``): the door then refuses the umbrella by name and the
    engine would ignore the words anyway. Returns the names it set."""

    env = os.environ if environ is None else environ
    if str(env.get("GPUWM_FWD_SPEED", "") or "").strip().lower() not in _ON_VALUES:
        return ()
    words = [str(item) for item in argv]
    if _strict_in_environment(env) or any(
            item == "--numerics=strict" or (item == "--numerics" and nxt == "strict")
            for item, nxt in zip(words, [*words[1:], ""])):
        return ()
    applied = []
    for name in FWD_SPEED_ENGINE_WORDS:
        if name not in env or not str(env.get(name) or "").strip():
            env[name] = "1"
            applied.append(name)
    return tuple(applied)


#: THE ONE PLACE that lists what the fast front door turns on. ``GPUWM_FWD_SPEED=1`` is the one switch for the
#: fastest supported configuration; each member below follows it when the member's own switch is unset, and a
#: member's own switch set to 0 keeps that member off under the umbrella. docs/fast-mode.md carries the same table
#: and tests/test_fast_front_door.py checks the two against each other both ways and checks that each hex member
#: really follows the umbrella. Columns: switch, which package reads it, and what it changes.
FAST_FRONT_DOOR_MEMBERS: tuple[tuple[str, str, str], ...] = (
    ("WOOF_HEX_FAST_DYCORE", "woof hex", "fast dynamics, transport and acoustic kernels"),
    ("WOOF_HEX_FAST_IO", "woof hex", "fast lossless history writer"),
    ("WOOF_HEX_WARM_PARENT_INCLUDES", "woof hex", "kernel cache keys hash parent-directory headers; on by default since 0.7.6, 0 turns it off"),
    ("WOOF_HEX_PREPARE_OVERLAP", "woof hex", "kernel replay overlaps the physics init step"),
    ("WOOF_HEX_DEFER_RUC_SYNC", "woof hex", "the RUC land preflight read is taken on step 1 only"),
    ("WOOF_HEX_VALIDATE_CADENCE", "woof hex", "prep validation on step 1 and history steps only (0)"),
    ("WOOF_HEX_FAST_PHYSICS", "woof hex", "MPAS column schemes in binary32: Thompson, MYNN and RRTMG"),
    ("WOOF_HEX_FAST_NATIVE_MATH", "woof hex", "CUDA binary32 math functions in the MPAS physics carriers"),
    ("WOOF_HEX_FAST_GFS_FOLD", "woof hex", "gfs-sfcf averages and extremes in one binary32 kernel"),
    ("WOOF_HEX_MOVING_BUDGET_GPU", "woof hex", "moving balance budgets on the card"),
    ("WOOF_GFS_V17_FP32_POOL", "woof", "GFS v17 physics state in binary32"),
    ("WOOF_GFS_V17_FAST_FORWARD", "woof", "fast GFS v17 forward physics kernels"),
    ("WOOF_SATMEDMF_FAST_FLOAT", "woof", "SA-TKE-EDMF boundary layer column in binary32"),
    ("WOOF_SATMEDMF_SCALAR_PROMOTE", "woof", "binary32 boundary layer column scalars kept in registers"),
    ("WOOF_SAS_FAST_FLOAT", "woof", "SAS deep and shallow convection in binary32"),
    ("WOOF_BINARY32", "woof", "every kernel the engine compiles for the run in binary32 (woof 3.1.0 and later)"),
    ("WOOF_FAST_DEFAULTS", "woof", "the engine's own fast defaults: one-kernel RRTMG solvers and binary32 Thompson powers"),
)

#: Switches that change speed or numerics but are NOT members of the front door, each with the reason. They are
#: recorded in a run's receipt when set (:func:`speed_switches_in_force`).
OUTSIDE_FRONT_DOOR: tuple[tuple[str, str], ...] = (
    ("WOOF_HEX_P2P_HALO", "multi-card halo over GPU peer-to-peer: needs =1 on top of the umbrella and a card pair "
                           "that allows it"),
    ("WOOF_HEX_FAST_WAVE5", "experimental: the Wave-5 dynamics and transport kernels, gfs_v17 global runs only"),
    ("WOOF_HEX_HISTORY_WRITER_NICE", "experimental: the history writer processes' CPU priority; no measured gain"),
    ("WOOF_HEX_NO_ROLLBACK", "behaviour: removes the step rollback snapshots"),
    ("WOOF_HEX_DEFER_HEALTH_LEDGER", "behaviour: =1 moves the scheme health refusal after the step commits"),
    ("GPUWM_HEX_SINGLE_PASS_CLAMP", "behaviour: one-pass WSM6 clamp"),
    ("ARWEN_OCEAN_MIXED_PREC", "woof global ocean mixed precision: experimental in that package"),
)

#: Size knobs of the fast path's bounded scratch (the forecast's values do not depend on them).
FAST_PATH_KNOBS: tuple[str, ...] = ("WOOF_HEX_MYNN_FAST_ARENA_MB", "WOOF_HEX_FAST_TRANSPORT_BUDGET_MB",
                                    "WOOF_HEX_FAST_SMALL_WORK", "GPUWM_HEX_PHYSICS_BLOCK")

#: Other words a receipt records when set, because they decide the route or the numerics a timing was taken on.
_RECORDED_ROUTE_WORDS: tuple[str, ...] = (
    "GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS", "WOOF_HEX_CUDA_GRAPHS", "WOOF_HEX_GRAPH_ZEROCOPY",
    "WOOF_HEX_HISTORY_CODEC", "GPUWM_OCEAN_FAST_CUDA", "WOOF_HEX_FAST_DEFAULT", "WOOF_HEX_GFS_V17_FAST_DEFAULT",
    "WOOF_HEX_GFS_V17_CACHE", "WOOF_HEX_CACHE_PTR_TABLES", "CUDA_VISIBLE_DEVICES",
    "WOOF_HEX_ACOUSTIC_L59_SPLIT", "WOOF_TEMPO_REGIONAL_DRY",
    # gfs_v17 land in full sun (gpuwm 3.0.16, woof.core.noahmp_gfs.land_heat): 0 runs NOAA's land code as written
    "WOOF_GFS_V17_LAND_HEAT",
    # gfs_v17 of gpuwm 3.1.0: clear radiation layers above a low model top and the sea's own droplet number (on unless
    # set to 0), and the opt-in cloud form that radiates each layer at its own fraction
    "WOOF_GFS_V17_RAD_LID_LAYERS", "WOOF_GFS_V17_SEA_DROPLETS", "WOOF_GFS_RRTMGP_W30",
    # gfs_v17 convection of gpuwm 3.1.0 closes its water: 0 runs NOAA's lines as written
    "WOOF_GFS_V17_SAMF_WATER",
)


def speed_switches_in_force(environ: Any = None) -> dict[str, str]:
    """Every speed or numerics switch set in ``environ`` (default ``os.environ``), by name: the front door, its
    members, the switches outside it, the fast-path knobs and the route words. Only these names are read, so no
    other variable of the environment reaches a receipt."""

    env = os.environ if environ is None else environ
    names = [*_RECORDED_ROUTE_WORDS, *(row[0] for row in FAST_FRONT_DOOR_MEMBERS),
             *(row[0] for row in OUTSIDE_FRONT_DOOR), *FAST_PATH_KNOBS]
    found = {name: str(env[name]) for name in dict.fromkeys(names) if name in env}
    for name in sorted(env):
        if name.startswith(FORWARD_SPEED_PREFIXES) and name not in found:
            found[name] = str(env[name])
    return dict(sorted(found.items()))


def fwd_speed_enabled() -> bool:
    """Unified opt-in forward speedup master switch (GPUWM_FWD_SPEED=1, default OFF; refused in strict mode)."""
    if not _flag_on("GPUWM_FWD_SPEED"):
        return False
    _refuse_if_strict("GPUWM_FWD_SPEED")
    return True


def prepare_overlap_enabled() -> bool:
    """``WOOF_HEX_PREPARE_OVERLAP``: the forecast door admits the run and starts the background kernel replay before
    the physics init step (prepare_forecast_init), so the compiles overlap it. Unset, it follows ``GPUWM_FWD_SPEED``
    as in 0.7.1 (overlap in fast mode only); ``1`` overlaps on every run, ``0`` keeps 0.7.0's order (physics init
    first). It reorders work only: the forecast's files are meant to be the same bytes either way; that is not yet
    measured on every route, so the default stays 0.7.1's."""
    exp = _flag_explicit("WOOF_HEX_PREPARE_OVERLAP")
    if exp is not None:
        return exp
    raw = os.environ.get("WOOF_HEX_PREPARE_OVERLAP")
    if raw is not None and str(raw).strip():
        raise ValueError(f"WOOF_HEX_PREPARE_OVERLAP must be 0 or 1, got {raw!r}")
    return fwd_speed_enabled()


def _fast_part(name: str) -> bool:
    """An experimental fast part that moves forecast values: ``name=1`` turns it on (refused under strict numerics),
    ``name=0`` keeps it off, unset follows ``GPUWM_FWD_SPEED`` (the umbrella that turns on every such part)."""
    exp = _flag_explicit(name)
    if exp is True:
        _refuse_if_strict(name)
        return True
    if exp is False:
        return False
    from . import numerics
    return (not numerics.is_strict()) and fwd_speed_enabled()


def fast_native_math_enabled() -> bool:
    """``WOOF_HEX_FAST_NATIVE_MATH`` (experimental; follows GPUWM_FWD_SPEED when unset): the MPAS physics carriers'
    and the UGWP non-stationary drag's elementary functions use CUDA's own binary32 sinf/cosf/logf/expf/powf instead of
    the glibc-exact versions, whose kernels hold binary64 steps (slow on cards whose binary64 rate is 1/64 of binary32).
    Values move in their last bits; see docs/gfs-v17.md."""
    return _fast_part("WOOF_HEX_FAST_NATIVE_MATH")


def fast_physics_enabled() -> bool:
    """``WOOF_HEX_FAST_PHYSICS`` (follows GPUWM_FWD_SPEED when unset, so on in a default run since 0.7.15): the column
    schemes whose native statements hold DOUBLE PRECISION, or whose elementary functions were software copies of
    glibc's, run in binary32 throughout (Thompson, MYNN, RRTMG). ``0`` keeps their binary64 statements; strict numerics
    always does (mpasphys.binary32_source.form)."""
    return _fast_part("WOOF_HEX_FAST_PHYSICS")


def fast_gfs_fold_enabled() -> bool:
    """``WOOF_HEX_FAST_GFS_FOLD`` (experimental; follows GPUWM_FWD_SPEED when unset): the gfs-sfcf stream folds its
    hourly averages, extremes and the 10 m wind maximum in one binary32 kernel a step, where the default keeps the
    averages in binary64. The averaged fields move in their last bits."""
    return _fast_part("WOOF_HEX_FAST_GFS_FOLD")


def moving_budget_gpu_enabled() -> bool:
    """``WOOF_HEX_MOVING_BUDGET_GPU`` (experimental; follows GPUWM_FWD_SPEED when unset): compute the moving-column
    balance budget dot products and diagnostics on the card instead of via host NumPy reductions. The balanced columns
    move in their last binary64 bits."""
    return _fast_part("WOOF_HEX_MOVING_BUDGET_GPU")


#: The experimental fast parts that move values, each with its own switch; GPUWM_FWD_SPEED=1 turns on all of them.
FAST_PART_SWITCHES: tuple[str, ...] = (
    "WOOF_HEX_FAST_PHYSICS",
    "WOOF_HEX_FAST_NATIVE_MATH",
    "WOOF_HEX_FAST_GFS_FOLD",
    "WOOF_HEX_MOVING_BUDGET_GPU",
)


def refuse_fast_parts_if_strict() -> None:
    """At the door: a fast part asked for by name under strict numerics is refused before the run starts."""
    for name in (*FAST_PART_SWITCHES, "WOOF_HEX_FAST_WAVE5"):
        if _flag_explicit(name) is True:
            _refuse_if_strict(name)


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


def fast_wave5_enabled() -> bool:
    """Experimental opt-in Wave-5 fast kernels (WOOF_HEX_FAST_WAVE5=1, default OFF; refused in strict numerics).

    Takes effect only inside the fast dycore (GPUWM_FWD_SPEED=1 or WOOF_HEX_FAST_DYCORE=1): FFMA-contractible
    scalar transport arithmetic under fast numerics, 6-slot cell hoisting, a multiply by 1/12 for the third-order
    flux, the multi-card FCT edge flux split into separate low-order and residual planes (the low-order plane is
    released before the Round E halo exchange), rho_edge fused into the PV edge kernel with a packed (u, pv) edge
    pair read by the momentum kernel, and the wind reconstruction's sealed-geometry check done once per geometry.
    Checked on the gfs_v17 global route only; strict numerics, a regional run, another suite and a run outside fast
    mode refuse it by name (:func:`refuse_wave5_off_its_route`). Unset or 0 compiles and launches the same kernels as
    a build without it.
    """
    if not _flag_on("WOOF_HEX_FAST_WAVE5"):
        return False
    if not fast_dycore_enabled():
        return False
    _refuse_if_strict("WOOF_HEX_FAST_WAVE5")
    return True


def refuse_wave5_off_its_route(*, suite: str | None, is_regional: bool) -> None:
    """At the door: ``WOOF_HEX_FAST_WAVE5=1`` is refused by name anywhere but a fast-mode global ``gfs_v17`` run.

    THE BREAKAGE IT PREVENTS: the Wave-5 kernels move forecast values at binary32 rounding and were checked against
    the kernels they replace, and run on a real case, for the global ``gfs_v17`` route alone. A limited-area run
    launches padded and boundary kernels that check never covered; another suite, strict numerics or a run outside
    fast mode would say the switch is on in its receipt while it runs unchecked kernels or none of them."""
    if not _flag_on("WOOF_HEX_FAST_WAVE5"):
        return
    _refuse_if_strict("WOOF_HEX_FAST_WAVE5")
    if is_regional:
        raise ValueError(
            "WOOF_HEX_FAST_WAVE5=1 is refused for a regional run: the Wave-5 kernels were checked on the global "
            "gfs_v17 route only. Unset WOOF_HEX_FAST_WAVE5 to run this region."
        )
    if suite is not None and str(suite) != "gfs_v17":
        raise ValueError(
            f"WOOF_HEX_FAST_WAVE5=1 is refused for the physics suite {suite}: the Wave-5 kernels were checked on the "
            "global gfs_v17 route only. Unset WOOF_HEX_FAST_WAVE5 to run this suite."
        )
    if not fast_dycore_enabled():
        raise ValueError(
            "WOOF_HEX_FAST_WAVE5=1 acts only in fast mode, and this run turns fast mode off (GPUWM_FWD_SPEED=0, "
            "WOOF_HEX_FAST_DYCORE=0 or WOOF_HEX_GFS_V17_FAST_DEFAULT=0). Unset one of the two."
        )


def warm_parent_includes_enabled() -> bool:
    """Opt-in SHA-256 hashing of parent-dir relative CUDA headers in kernel_warm (refused in strict)."""
    fwd_on = fwd_speed_enabled()
    exp = _flag_explicit("WOOF_HEX_WARM_PARENT_INCLUDES")
    if exp is True:
        _refuse_if_strict("WOOF_HEX_WARM_PARENT_INCLUDES")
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
    refuse_fast_parts_if_strict()
    refuse_wave5_off_its_route(suite=suite, is_regional=bool(is_regional))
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


#: The one switch of the binary32 default (0.7.15, :func:`apply_fast_default`). ``=0`` returns every suite to the
#: default it had in 0.7.13 and earlier (``gfs_v17`` included: its binary64 state of 0.7.5). The door sets it to ``1``
#: when it chose binary32 for the run, so the receipt and every process the run starts say the speed words were the
#: default and not a user's own.
FAST_DEFAULT_MARK = "WOOF_HEX_FAST_DEFAULT"

#: ``gfs_v17``'s own switch of the same default, kept from 0.7.6: ``=0`` returns that suite alone to binary64.
GFS_V17_FAST_DEFAULT_MARK = "WOOF_HEX_GFS_V17_FAST_DEFAULT"

#: What a plain run of any suite takes under fast numerics when ``GPUWM_FWD_SPEED`` is not set (0.7.15): the fast
#: front door, whose members follow ``GPUWM_FWD_SPEED`` when their own switch is unset, with the engine's three
#: binary32 GFS columns named (the engine reads those words itself; a suite without the columns ignores them).
#: Strict numerics exists to match the reference; no default path computes in binary64. A switch the user set is
#: never overridden, so each part can still be turned off by its own name.
FAST_DEFAULT: tuple[tuple[str, str], ...] = (
    ("GPUWM_FWD_SPEED", "1"),
    *((name, "1") for name in FWD_SPEED_ENGINE_WORDS),
)

#: The ``gfs_v17`` words: the same ones since 0.7.15 (0.7.6 to 0.7.13 held :data:`FAST_PART_SWITCHES` at ``0``).
GFS_V17_FAST_DEFAULT: tuple[tuple[str, str], ...] = FAST_DEFAULT


def _held_off(env: Any, name: str) -> bool:
    return str(env.get(name, "") or "").strip().lower() in ("0", "off", "false", "no")


def fast_default_held_off(suite: str | None = None, environ: Any = None) -> bool:
    """True when the binary32 default is switched off for ``suite``: ``WOOF_HEX_FAST_DEFAULT`` at an off value, or
    for ``gfs_v17`` its own ``WOOF_HEX_GFS_V17_FAST_DEFAULT``."""

    env = os.environ if environ is None else environ
    return _held_off(env, FAST_DEFAULT_MARK) or (suite == "gfs_v17" and _held_off(env, GFS_V17_FAST_DEFAULT_MARK))


def gfs_v17_fast_default_held_off(environ: Any = None) -> bool:
    """True when a ``gfs_v17`` run's binary32 default is switched off, by either switch."""

    return fast_default_held_off("gfs_v17", environ)


def apply_fast_default(suite: str | None = None, environ: Any = None) -> bool:
    """Make the binary32 fast path the default of a run of ``suite`` (:data:`FAST_DEFAULT`); True when it did.

    Nothing is set when the default is switched off (:func:`fast_default_held_off`), when ``GPUWM_FWD_SPEED`` is set
    to anything (the user's own choice), or under strict numerics (the proof lane, whose processes hold none of these
    words). Called by the doors after the process's numerics mode is settled and before anything reads a switch (the
    history codec, admission, the engine), so the whole run, and every process it starts, takes the same words."""

    env = os.environ if environ is None else environ
    if fast_default_held_off(suite, env):
        return False
    if str(env.get("GPUWM_FWD_SPEED", "") or "").strip():
        return False
    if _strict_in_environment(env) or str(env.get("GPUWM_WRF_EXACT", "") or "").strip() == "1":
        return False
    if environ is None:
        from . import numerics
        if numerics.is_strict():
            return False
    for name, value in FAST_DEFAULT:
        if not str(env.get(name, "") or "").strip():
            env[name] = value
    env[FAST_DEFAULT_MARK] = "1"
    if suite == "gfs_v17":
        env[GFS_V17_FAST_DEFAULT_MARK] = "1"
        if environ is None and importlib.util.find_spec("woof.fp32") is None:
            from importlib.metadata import version
            fast_part_not_taken("the rest of the GFS columns in binary32",
                                f"woof {version('recast-woof')} has no binary32 form of them; 3.1.0 and later do")
    return True


_NOT_TAKEN: dict[str, str] = {}


def fast_part_not_taken(part: str, why: str) -> None:
    """Print, once per part and process, that a fast run does not take ``part``, and why; a run outside fast mode
    prints nothing.

    THE BREAKAGE THIS PREVENTS (0.7.3): a regional run over several cards took the slow acoustic path under
    ``GPUWM_FWD_SPEED=1`` without a word, so its time and its precision were not the ones its switches named."""

    if part in _NOT_TAKEN or not _flag_on("GPUWM_FWD_SPEED"):
        return
    _NOT_TAKEN[part] = str(why)
    print(f"fast mode: {part} not taken: {why}", file=sys.stderr, flush=True)


def p2p_halo_passed_over(road: str) -> None:
    """``WOOF_HEX_P2P_HALO=1`` acts only where the halos would be staged through host memory: on another road
    (NCCL, the default where it is installed) one line says that the switch does nothing."""

    if p2p_halo_enabled():
        fast_part_not_taken("the peer-to-peer halo switch (WOOF_HEX_P2P_HALO=1)",
                            f"the halos go through {road}; --samehost-transport staged gives the switch its place")


#: What every fast forecast takes, whatever its suite, mesh and route.
FAST_PARTS_OF_EVERY_RUN = ("the fast momentum and theta tendencies", "the fast acoustic step",
                           "the fast scalar transport")
_EXPECTED: set[str] = set()
_TAKEN: set[str] = set()


def fast_part_expected(part: str) -> None:
    """This run's shape calls for ``part``: said where the part is installed, so its absence can be told at the end."""

    _EXPECTED.add(part)


def fast_part_taken(part: str) -> None:
    """``part`` ran: said where it runs, never where it is chosen."""

    _TAKEN.add(part)


def close_fast_parts() -> dict[str, Any]:
    """At a run's end: each part this run should have taken that neither ran nor said why gets its line, and the
    receipt's two rows, the parts that ran and the ones that did not.

    THE BREAKAGE THIS PREVENTS (0.7.1 to 0.7.13): the boundary copy kernels and the replayed dynamics graph never ran
    in a limited-area run, and nothing said so, because only a branch that knew it was refusing could speak."""

    if _flag_on("GPUWM_FWD_SPEED"):
        named = "the fast dynamics" in _NOT_TAKEN  # its reason stands for the parts it is made of
        dynamics = FAST_PARTS_OF_EVERY_RUN if fast_dycore_enabled() and not named else ()
        for part in (*dynamics, *sorted(_EXPECTED)):
            if part not in _TAKEN:
                fast_part_not_taken(part, "the run never reached it")
    return {"fast_parts_taken": sorted(_TAKEN), "fast_parts_not_taken": fast_parts_not_taken()}


def fast_parts_not_taken() -> dict[str, str]:
    """``{part: why}`` for this process (:func:`fast_part_not_taken`); empty for a run that took every fast part."""

    return dict(_NOT_TAKEN)


def announce_fast_parts_off(environ: Any = None) -> tuple[str, ...]:
    """At the door: one line for the default held off, or one for each fast part the user switched off by name."""

    env = os.environ if environ is None else environ
    for name in (FAST_DEFAULT_MARK, "GPUWM_FWD_SPEED"):
        if _held_off(env, name):
            lines = (f"fast mode: off ({name}={env[name]}): this run takes the default of woof hex 0.7.13",)
            break
    else:
        lines = tuple(f"fast mode: {what} not taken: {name}={env[name]}"
                      for name, _, what in FAST_FRONT_DOOR_MEMBERS
                      if name != "WOOF_HEX_VALIDATE_CADENCE" and _held_off(env, name)
                      ) if _flag_on("GPUWM_FWD_SPEED", env) else ()
    for line in lines:
        print(line, file=sys.stderr, flush=True)
    return lines


def apply_gfs_v17_fast_default(suite: str | None, environ: Any = None) -> bool:
    """:func:`apply_fast_default` for a ``gfs_v17`` run and nothing for another suite (the 0.7.6 name)."""

    return apply_fast_default(suite, environ) if suite == "gfs_v17" else False


__all__ = [
    "announce_fast_parts_off",
    "apply_fast_default",
    "close_fast_parts",
    "fast_part_expected",
    "fast_part_not_taken",
    "fast_part_taken",
    "FAST_PARTS_OF_EVERY_RUN",
    "fast_parts_not_taken",
    "fast_default_held_off",
    "FAST_DEFAULT",
    "FAST_DEFAULT_MARK",
    "apply_gfs_v17_fast_default",
    "fast_wave5_enabled",
    "refuse_wave5_off_its_route",
    "apply_fwd_speed_engine_words",
    "GFS_V17_FAST_DEFAULT",
    "GFS_V17_FAST_DEFAULT_MARK",
    "gfs_v17_fast_default_held_off",
    "FAST_FRONT_DOOR_MEMBERS",
    "FAST_PATH_KNOBS",
    "FWD_SPEED_ENGINE_WORDS",
    "OUTSIDE_FRONT_DOOR",
    "speed_switches_in_force",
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
    "fast_gfs_fold_enabled",
    "fast_native_math_enabled",
    "fast_physics_enabled",
    "moving_budget_gpu_enabled",
    "FAST_PART_SWITCHES",
    "refuse_fast_parts_if_strict",
    "prepare_overlap_enabled",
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
    "get_step_ledger",
    "no_rollback_enabled",
    "set_step_context",
    "set_step_ledger",
    "should_validate",
    "single_pass_clamp_enabled",
    "validate_cadence",
]
