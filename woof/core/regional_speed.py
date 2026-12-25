"""Opt-in regional WRF-ARW forward speedups (``GPUWM_FWD_SPEED=1``).

Every optimization controlled here is OFF by default so ordinary certified
runs, source-identity tests, and ``GPUWM_WRF_EXACT=1`` / ``GPUWM_NUMERICS=strict``
replays stay 100% byte-identical and never freeze process numerics mode.

Master switch:
  - ``GPUWM_FWD_SPEED=1``: enables all vetted regional forward speedups below
    in fast numerics mode unless an individual sub-switch is explicitly set
    to ``0``/``false``/``no``/``off``. Refused with ``ValueError`` under
    ``strict`` numerics or ``GPUWM_WRF_EXACT=1``.

Sub-switches (all OFF by default, individually overridable):
  - ``WOOF_REGIONAL_FAST_LIBM``: replaces 1/64-rate Blackwell (sm_120/sm_103)
    FP64 software glibc transcendental shims (``gfk_exp/log/pow/log10/cbrt``,
    ``glibc_sinf/cosf/...``, ``glibc_exp/log/pow``, ``mynn_glibc_*``, ``SL_*``,
    Noah-MP ``r_exp/log/pow``, ``glibc_expf/logf/powf``, ``vp_glibc_expf/powf``,
    the upper-level wind limiter's ``gfk_pow``, the nest edge's binary64 mp8 ->
    mp18 number diagnosis (rewrite_nest_microphysics_fast_libm), and ``acoustic.cu``'s
    four Rayleigh-damping ``sinf``
    -> ``__sinf``) with FP32 CUDA hardware math at source-assembly time, without
    modifying any ``.cu`` file on disk.  Since 3.0.12 it also covers: the binary64 intermediates of MYNN, YSU
    and Noah; 1980s Kain-Fritsch, both Tiedtke schemes, Dudhia shortwave, the
    legacy RRTMG solar geometry and nest microphysics; and the fast
    units composed from kernels/fast/*.diff (MYNN through the hook below; WSM6,
    Grell-Freitas and Tiedtke in woof.core.physics_fast, the WSM6 one with
    contracted multiply-adds; P3 in its own loader) with the drivers that
    launch them.  (RRTMGP's fast form, from the
    same folder, is GPUWM_RRTMG_FAST's.)
  - ``WOOF_REGIONAL_DYCORE_FAST``: enables vetted regional dycore launch/alloc
    optimizations (``WOOF_STAGE_FACE_FLUX``, ``WOOF_ACOUSTIC_GRAPH``, and
    stream-safe ready-event cached unit map factors in ``launch_diff6``).
    Deliberately leaves ``GPUWM_SMAG_W_STRESS_CACHE`` OFF (real-case W-tendency
    word divergence).
  - ``WOOF_REGIONAL_PHY_PREP_REUSE``: fuses FP32 atmosphere preparation
    destaggering/heights (with 64-bit ``size_t`` indexing) and reuses
    ``state.scratch`` for private ``layer`` workspace while preserving returned
    array ownership and moving-frame winds.
  - ``WOOF_REGIONAL_YSU_REUSE``: reuses thread-local/stream-safe YSU column
    workspace and passes validated ``state.scratch`` output destinations when
    YSU outputs are not retained across steps.
  - ``WOOF_REGIONAL_RUC_DEVICE_EXNER``: computes RUC's two 2-m Exner powers
    on-device in one FP32 kernel instead of D2H ``psfc`` + side-stream sync +
    CPU ``powf_array`` + 2x H2D upload.
  - ``WOOF_REGIONAL_MYNN_SCRATCH``: reuses thread-local/stream-safe MYNN
    scalar-diffusion work buffer across steps instead of allocating a fresh
    ``cp.empty`` every call.

Umbrella (3.0.13): ``WOOF_FWD_SPEED_ALL=1`` acts as ``GPUWM_FWD_SPEED=1`` and
also turns on every other switch of docs/regional-fast.md (:data:`ALL_FAST_MEMBERS`);
refused under strict numerics like the master.

Fast numerics defaults (3.0.13, all of them since 3.0.20): every switch of that page is on by default in fast
numerics (:data:`FAST_DEFAULT_ENVS`), and so are binary32 kernels (:mod:`woof.fp32`) and, where its kernels hold the
configuration, WOOF-ArWen+ (:mod:`woof.core.arwen_plus`).  Each is turned off by name with ``=0``;
``WOOF_FAST_DEFAULTS=0`` restores the 3.0.12 default path; strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional
adjoint keep the ordinary kernels.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from woof.core import arwen_plus

MASTER_ENV = "GPUWM_FWD_SPEED"

FAST_LIBM_ENV = "WOOF_REGIONAL_FAST_LIBM"
DYCORE_FAST_ENV = "WOOF_REGIONAL_DYCORE_FAST"
PHY_PREP_REUSE_ENV = "WOOF_REGIONAL_PHY_PREP_REUSE"
YSU_REUSE_ENV = "WOOF_REGIONAL_YSU_REUSE"
RUC_DEVICE_EXNER_ENV = "WOOF_REGIONAL_RUC_DEVICE_EXNER"
MYNN_SCRATCH_ENV = "WOOF_REGIONAL_MYNN_SCRATCH"

#: EXPERIMENTAL, its own switch (GPUWM_FWD_SPEED does not turn it on): the large-eddy
#: closure units' software libm (calculate_N2, tke_km and the km_opt=5 closure call WOOF's
#: float32 glibc words, whose powf/expf/logf run in binary64) replaced by CUDA's binary32
#: libm.  The units keep their IEEE division/sqrt and no-FMA compile; only the libm changes.
LES_FAST_LIBM_ENV = "WOOF_REGIONAL_LES_FAST_LIBM"

#: EXPERIMENTAL (3.0.13): one door to every switch of docs/regional-fast.md.  It acts as
#: ``GPUWM_FWD_SPEED=1`` for the six below and turns on the rest of :data:`ALL_FAST_MEMBERS`,
#: unless each is set to 0 on its own.
ALL_FAST_ENV = "WOOF_FWD_SPEED_ALL"

#: What WOOF_FWD_SPEED_ALL turns on: the GPUWM_FWD_SPEED group and every other switch of
#: docs/regional-fast.md.  Each member reads :func:`requested_by`, so the umbrella reaches it;
#: tests/test_experimental_fast_umbrella.py holds this list and the page equal.
ALL_FAST_MEMBERS = (
    MASTER_ENV,
    LES_FAST_LIBM_ENV,
    "WOOF_THOMPSON_F32",
    "WOOF_THOMPSON_FAST_POW",
    "GPUWM_RRTMG_FAST",
    "GPUWM_DYCORE_FAST_ACOUSTIC",
    "GPUWM_DYCORE_FAST_ADVECTION",
    "GPUWM_DYCORE_FAST_DEFORMATION",
    "GPUWM_DYCORE_FAST_SLOW",
    "GPUWM_NEST_FAST_INTERP",
)

ALL_SUBSWITCH_ENVS = (
    FAST_LIBM_ENV,
    DYCORE_FAST_ENV,
    PHY_PREP_REUSE_ENV,
    YSU_REUSE_ENV,
    RUC_DEVICE_EXNER_ENV,
    MYNN_SCRATCH_ENV,
)

#: Switches that change no arithmetic (launch fusion, YSU workspace reuse, MYNN
#: scratch reuse): under strict numerics they are turned off with one line
#: rather than refused (refusal audit, 3 Dec 2026).
INERT_UNDER_STRICT = frozenset((DYCORE_FAST_ENV, YSU_REUSE_ENV, MYNN_SCRATCH_ENV))
_INERT_NOTED: set[str] = set()

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))
_LEGACY_FALSY = frozenset(("0", "false", "no", "off", ""))


def wrf_exact_requested() -> bool:
    """True when the WRF-exact proof mode is on, read without importing anything.

    The environment word decides; a ``woof.wrf_exact`` module that is already
    imported is honoured too (its ``ENABLED`` is the process's answer).
    """
    if os.environ.get("GPUWM_WRF_EXACT", "0").strip() == "1":
        return True
    import sys
    exact = sys.modules.get("woof.wrf_exact")
    return bool(getattr(exact, "ENABLED", False)) if exact is not None else False


def refuse_under_wrf_exact(what: str) -> None:
    """Raise when ``what`` (a fast source or switch) is asked for in a WRF-exact process."""
    if wrf_exact_requested():
        raise ValueError(
            f"{what} is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")


def _resolve_mode(numerics_mode: str | None = None) -> str:
    # WRF-exact is checked before an explicit mode: the breakage it prevents is
    # fast_libm_enabled("fast") returning True inside a GPUWM_WRF_EXACT=1 process
    # (Track 6 audit R2/R3, P1-4), which handed fast sources to an exact replay.
    if wrf_exact_requested():
        return "strict"
    if numerics_mode is not None:
        return str(numerics_mode).strip().lower()
    from woof import numerics
    return numerics.mode()


def all_fast_requested() -> bool:
    """``WOOF_FWD_SPEED_ALL`` set truthy (read only; no refusal, no numerics query)."""
    return os.environ.get(ALL_FAST_ENV, "").strip().lower() in _TRUTHY


#: 3.0.13: the fast parts that are the default of fast numerics (docs/regional-fast.md, "On by
#: default").  Each is on in a fast-numerics process that entered one of ArWen's own doors
#: (:func:`arwen_door_scope`) unless it is set to 0 by name.  Strict
#: numerics, ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep the ordinary kernels without
#: a word (a part asked for by name is still refused there), and ``WOOF_FAST_DEFAULTS=0`` restores
#: the whole 3.0.12 default path.  ``GPUWM_FWD_SPEED=0`` turns its six parts off together.
FAST_DEFAULT_ENVS = (
    "GPUWM_RRTMG_FAST",
    "WOOF_THOMPSON_FAST_POW",
    "GPUWM_DYCORE_FAST_ACOUSTIC",
    "GPUWM_DYCORE_FAST_ADVECTION",
    "GPUWM_DYCORE_FAST_DEFORMATION",
    # 3.0.20: the rest of WOOF_FWD_SPEED_ALL, the six GPUWM_FWD_SPEED parts included.  Without them a default run
    # did its physics in WRF's binary64 words, which only strict numerics needs.
    "WOOF_THOMPSON_F32",
    "GPUWM_DYCORE_FAST_SLOW",
    "GPUWM_NEST_FAST_INTERP",
    LES_FAST_LIBM_ENV,
    *ALL_SUBSWITCH_ENVS,
)

#: ``WOOF_FAST_DEFAULTS=0``: every part of :data:`FAST_DEFAULT_ENVS` off unless set by name; the
#: run is 3.0.12's default run.
FAST_DEFAULTS_ENV = "WOOF_FAST_DEFAULTS"

#: What :func:`requested_by` returns for a part that is on only because it is a fast default.
BY_DEFAULT = "the fast numerics default"

#: The history global attribute naming the fast defaults a run has on.
FAST_DEFAULTS_ATTR = "GPUWM_FAST_NUMERICS_DEFAULTS"

_DEFAULT_NOT_READ: dict[str, str] = {}
_SLOW_PATHS: dict[tuple[str, str], None] = {}
_DEFAULT_TAKEN: set[str] = set()


def _mode_now() -> str:
    """The process's numerics mode: the fixed one, or the one the environment would fix (read without
    fixing it, so asking never freezes a default process's selection)."""
    import sys
    numerics = sys.modules.get("woof.numerics")
    if numerics is None:
        from woof import numerics
    fixed = getattr(numerics, "_mode", None)
    return fixed if fixed is not None else numerics._resolve()


def arwen_door_scope() -> None:
    """Mark this process as one that runs WOOF-ArWen's own doors: the fast defaults apply in it from here on.

    THE BREAKAGE THIS PREVENTS (3.0.13 cut, 8 Dec 2026): the fast defaults were decided for the whole
    process, so a program that imports the engine's physics directly (published woof hex 0.7.5's
    ArWen physics arm, its RRTMG radiation) took them where 3.0.12 ran the ordinary arithmetic, and
    its forecasts changed under a new engine with nothing asked.  They now apply only in a process
    that entered one of WOOF-ArWen's doors: the ``woof`` command (every subcommand, so also
    ``python -m woof``), the two prepared runners' command lines (``regional_speed.door``), and the
    library entry points ``run_prepared_forecast``, ``run_prepared_tree`` and the regional adjoint's
    ``woof.ad.regional.attach`` (so also the PyTorch front on ``arwen-regional``).  The mark is
    ``WOOF_FAST_DEFAULTS=1`` in the environment, so the processes a run starts inherit it, and a
    process that entered stays entered: forecasts sharing a process never see the defaults change
    under them.  A ``WOOF_FAST_DEFAULTS`` already set (``0`` restores the 3.0.12 default path) is
    kept.  Any other program takes them by setting ``WOOF_FAST_DEFAULTS=1`` or a switch by name.
    """
    if not os.environ.get(FAST_DEFAULTS_ENV, "").strip():
        os.environ[FAST_DEFAULTS_ENV] = "1"


def fast_defaults_active(environ=None) -> bool:
    """Whether the fast defaults are on in this process's environment: ``WOOF_FAST_DEFAULTS=1``
    (set by :func:`arwen_door_scope` at WOOF-ArWen's doors, or by the caller) and no strict numerics asked
    for.  Unset, the process did not enter a WOOF-ArWen door and keeps 3.0.12's arithmetic; ``0`` restores
    3.0.12's default path inside one.  Reads the environment only."""
    env = os.environ if environ is None else environ
    if env.get(FAST_DEFAULTS_ENV, "").strip().lower() not in _TRUTHY:
        return False
    return not strict_requested(environ)


def _adjoint_attached() -> bool:
    import sys
    observer = sys.modules.get("woof.core.launch_observer")
    seams = sys.modules.get("woof.core.ad_seams")
    return ((observer is not None and getattr(observer, "OBSERVER", None) is not None)
            or (seams is not None and getattr(seams, "HANDLER", None) is not None))


def fast_default_holds(env: str) -> bool:
    """For ``env`` on by default (:data:`BY_DEFAULT`): whether this launch takes the fast part.

    False, without a word, under strict numerics or ``GPUWM_WRF_EXACT=1`` and while the regional
    adjoint's tape (a launch observer) or its seams are attached: those runs keep the ordinary
    kernels, which is the arithmetic they promise and the one the tape has rules for.
    """
    if wrf_exact_requested() or _mode_now() == "strict" or _adjoint_attached():
        return False
    _DEFAULT_TAKEN.add(env)
    return True


def requested_by(env: str) -> str | None:
    """The variable that asks for the experimental switch ``env``, or None.

    ``env`` itself when it is set truthy; None when it is set falsy (``0`` keeps that part off
    under the umbrella and by default); otherwise ``WOOF_FWD_SPEED_ALL`` when the umbrella is set;
    otherwise :data:`BY_DEFAULT` for a part of :data:`FAST_DEFAULT_ENVS` while the fast defaults are
    on (:func:`fast_defaults_active`).  Reads the environment only, so a default process never
    consults or freezes its numerics mode.
    """
    raw = os.environ.get(env, "").strip().lower()
    if raw in _TRUTHY:
        return env
    if raw in _FALSY:
        return None
    if all_fast_requested():
        return ALL_FAST_ENV
    if env in FAST_DEFAULT_ENVS and fast_defaults_active():
        return BY_DEFAULT
    return None


# ---------------------------------------------------------------------------
# What a run records about its experimental switches, and their door under strict numerics.
# ---------------------------------------------------------------------------

#: The MYNN boundary layer's two experimental forms (woof.core.mynn_w30, woof.core.mynn_radiation;
#: docs/regional-fast.md), recorded and refused under strict numerics like this page's.
MYNN_EXPERIMENTAL_ENVS = ("WOOF_MYNN_W30", "GPUWM_MYNN_RADIATION_CLOUD")

#: The gfs_v17 suite's experimental switches (docs/gfs-v17.md), recorded like this page's.
GFS_V17_EXPERIMENTAL_ENVS = (
    "WOOF_GFS_V17_FP32_POOL",
    "WOOF_GFS_V17_FAST_FORWARD",
    "GPUWM_RRTMGP_FAST_FLOAT",
    "WOOF_SATMEDMF_FAST_FLOAT",
    "WOOF_SAS_FAST_FLOAT",
    "WOOF_GFS_V17_START_FAST",
    "WOOF_GFS_RRTMGP_W30",
    "WOOF_GFS_V17_NOAHMP_OPTIONS",
)

#: RUC's soil and snow with their heat closed (woof.core.ruc_tier.heat_books), recorded and refused under strict
#: numerics like this page's.
RUC_EXPERIMENTAL_ENVS = ("GPUWM_RUC_HEAT_BOOKS",)

#: Experimental dynamics switches that are not speed switches, so no umbrella turns them on:
#: ``GPUWM_OPEN_PD_FCT`` (woof/core/open_pd_fct.py).  Recorded and refused under strict numerics
#: like the rest.
DYCORE_EXPERIMENTAL_ENVS = ("GPUWM_OPEN_PD_FCT",)

#: Defect fixes on by default in fast numerics at ArWen's doors whose name set to ``0`` keeps the
#: scheme's old arithmetic (woof.core.mynn_surface.zolri_solve_enabled,
#: woof.core.ruc_tier.canopy_drip_closed, ground_cover, snow_books, soil_books, drainage_counted and
#: leaf_transpiration, ground_vapour and level_heat,
#: woof.core.thompson_closed), and the
#: gfs_v17 suite's land heat and land water corrections (woof.core.noahmp_gfs.land_heat, land_water), radiation layers above a
#: low model top (woof.core.gfs_v17_lid), sea droplet number (woof.core.tempo.sea_droplets_mask) and convective
#: water (woof.core.samf_books), the heat and water budgets of the boundary-layer schemes (woof.core.pbl_budget), the
#: particle sizes the radiation looks up (woof.core.ice_size), the resolved cloud radiation keeps where MYNN has none
#: (woof.core.mynn_radiation), the sizes of the start's cloud before the first radiation call
#: (woof.core.start_sizes), and the heat of rain and snowfall on Noah's snow (woof.core.noah_precip_heat).
#: A run that sets one to 0 records it, and one that sets the layers' number.
LID_LAYERS_ENV = "WOOF_GFS_V17_RAD_LID_LAYERS"
FIXES_ON_BY_DEFAULT_ENVS = ("WOOF_MYNN_ZOLRI_SOLVE", "GPUWM_RUC_CANOPY_DRIP", "GPUWM_RUC_GROUND_COVER",
                            "GPUWM_RUC_SNOW_BOOKS", "GPUWM_RUC_SOIL_BOOKS", "GPUWM_RUC_DRAINAGE",
                            "GPUWM_RUC_LEAF_TRANSPIRATION", "GPUWM_RUC_GROUND_VAPOUR", "GPUWM_RUC_LEVEL_HEAT",
                            "WOOF_THOMPSON_CLOSED", "WOOF_GFS_V17_LAND_HEAT", "WOOF_GFS_V17_LAND_WATER", LID_LAYERS_ENV,
                            "WOOF_GFS_V17_SEA_DROPLETS", "WOOF_GFS_V17_SAMF_WATER", "WOOF_PBL_LAND_HEAT", "GPUWM_PBL_COLUMN_WATER",
                            "GPUWM_PBL_AIR_DENSITY", "GPUWM_BOULAC_COLUMN_HEAT", "GPUWM_KEPS_COLUMN_HEAT",
                            "GPUWM_PBL_SURFACE_FLUX", "WOOF_GFS_SFCLAY_MAVAIL", "WOOF_TKE_VAPOUR_FLUX",
                            "WOOF_WIND_AIR_DENSITY", "WOOF_ICE_SIZE", "WOOF_START_SIZES",
                            "WOOF_MYNN_RESOLVED_CLOUD", "WOOF_NOAH_PRECIP_HEAT",
                            "WOOF_NOAH_ICE_SNOW")

#: The wave-30 microphysics rewrite (woof.core.micro_w30): experimental, opt-in, recorded and
#: refused under strict numerics like this page's.
MICROPHYSICS_EXPERIMENTAL_ENVS = ("WOOF_MICRO_W30",)

#: ArWen+ (woof.core.arwen_plus, docs/arwen-plus.md): the switch and its parts, recorded and refused under
#: strict numerics like this page's.
ARWEN_PLUS_ENVS = ("ARWEN_PLUS", *arwen_plus.PARTS)

#: Every switch a run records when one of them is set: the umbrella, its members, the
#: GPUWM_FWD_SPEED group, the gfs_v17 suite's, the dynamics switches and the microphysics rewrite.  A default run sets
#: none and records none of
#: these (it records its fast defaults under their own key, :func:`fast_defaults_record`).
RECORDED_ENVS = (ALL_FAST_ENV, *ALL_FAST_MEMBERS, *ALL_SUBSWITCH_ENVS, *GFS_V17_EXPERIMENTAL_ENVS,
                 *DYCORE_EXPERIMENTAL_ENVS, *RUC_EXPERIMENTAL_ENVS, *MYNN_EXPERIMENTAL_ENVS,
                 *MICROPHYSICS_EXPERIMENTAL_ENVS, *ARWEN_PLUS_ENVS)

#: The history global attribute that names them, as set (``NAME=value`` words).
WRFOUT_ATTR = "GPUWM_EXPERIMENTAL_SWITCHES"

#: Recorded switches whose default is a word, not 0: that word set by name is a default run.
DEFAULT_WORDS = {"GPUWM_MYNN_RADIATION_CLOUD": "wrf", arwen_plus.ENV: arwen_plus.DEFAULT_WORD}


def _is_default_value(name: str, value: str) -> bool:
    v = value.strip().lower()
    return v in _FALSY or v == DEFAULT_WORDS.get(name)

_NOT_READ: dict[str, str] = {}
_ANNOUNCED: set[str] = set()


def strict_requested(environ=None) -> bool:
    """Strict numerics asked for (``GPUWM_WRF_EXACT=1``, ``GPUWM_NUMERICS=strict``, or a process
    mode already fixed strict), read without fixing the process's mode."""
    env = os.environ if environ is None else environ
    if env.get("GPUWM_WRF_EXACT", "0").strip() == "1":
        return True
    if (env.get("GPUWM_NUMERICS") or "").strip().lower() == "strict":
        return True
    if environ is not None:
        return False
    import sys
    numerics = sys.modules.get("woof.numerics")
    return wrf_exact_requested() or getattr(numerics, "_mode", None) == "strict"


def switches_set(environ=None) -> dict[str, str]:
    """``{name: value}`` of every recorded switch the environment sets, when at least one is on.

    ``{}`` when none is on (a ``0``, or a default word of :data:`DEFAULT_WORDS`, alone is a
    default run) and no fix of
    :data:`FIXES_ON_BY_DEFAULT_ENVS` is turned off.  Under strict numerics the three
    switches it ignores (:data:`INERT_UNDER_STRICT`) are left out: they do not run.
    """
    env = os.environ if environ is None else environ
    strict = strict_requested(environ)
    found = {}
    for name in RECORDED_ENVS:
        value = env.get(name, "").strip()
        if value and not (strict and name in INERT_UNDER_STRICT):
            found[name] = value
    off = {name: env.get(name, "").strip() for name in FIXES_ON_BY_DEFAULT_ENVS
           if not strict and env.get(name, "").strip().lower() in _FALSY}
    layers = env.get(LID_LAYERS_ENV, "").strip()
    if layers and not strict:                    # a number, not a word: any but the default's changes the run
        off[LID_LAYERS_ENV] = layers
    if not off and all(_is_default_value(name, value) for name, value in found.items()):
        return {}
    return {**found, **off}


def switches_line(environ=None) -> str:
    """The set switches as ``NAME=value`` words, or ``""`` for a default run."""
    return " ".join(f"{name}={value}" for name, value in switches_set(environ).items())


def note_not_read(env: str, why: str) -> None:
    """``env`` was asked for by name and this run does not read it: said once, and recorded."""
    if env in _NOT_READ:
        return
    _NOT_READ[env] = why
    import sys
    print(f"note: {env}=1 is not read by this run ({why}); it changes nothing here",
          file=sys.stderr, flush=True)


def note_slow_path(part: str, why: str) -> None:
    """``part`` is on and this launch runs the ordinary kernel instead: said once for each reason, and recorded.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): WOOF-ArWen+ TEMPO gave every step of an HRRR-started run back to the
    ordinary kernel, because the start sets the surface emission's order, and nothing in the log said so."""
    if why.startswith("the first call only"):
        return                     # how the scheme starts, in every run: the steps after it take the fast kernel
    if (part, why) in _SLOW_PATHS:
        return
    _SLOW_PATHS[part, why] = None
    import sys
    print(f"note: {part} is on, and this run takes the ordinary kernel: {why}", file=sys.stderr, flush=True)


def note_default_not_read(env: str, why: str) -> None:
    """``env`` is on by default and this run's suite does not read it: recorded, not said."""
    _DEFAULT_NOT_READ.setdefault(env, why)


def fast_defaults_on(environ=None) -> list[str]:
    """The parts of :data:`FAST_DEFAULT_ENVS` on by default in this environment (not set by name,
    not set to 0, and not noted as unread by this run's suite)."""
    env = os.environ if environ is None else environ
    if not fast_defaults_active(environ):
        return []
    on = []
    for name in FAST_DEFAULT_ENVS:
        raw = env.get(name, "").strip().lower()
        if raw in _TRUTHY or raw in _FALSY or name in _DEFAULT_NOT_READ:
            continue
        if env.get(ALL_FAST_ENV, "").strip().lower() in _TRUTHY:
            continue
        if name in ALL_SUBSWITCH_ENVS and env.get(MASTER_ENV, "").strip():
            continue    # GPUWM_FWD_SPEED was set by name: its parts are asked for, or off
        on.append(name)
    return on


def fast_defaults_record(environ=None) -> dict:
    """What the run's report says about the fast defaults; ``{}`` when they are off (strict numerics,
    ``WOOF_FAST_DEFAULTS=0``).  ``taken`` names the parts a launch actually took."""
    if not fast_defaults_active(environ):
        return {}
    out = {"on": fast_defaults_on(environ), "taken": sorted(_DEFAULT_TAKEN)}
    if _DEFAULT_NOT_READ:
        out["not_read"] = dict(_DEFAULT_NOT_READ)
    if _SLOW_PATHS:
        out["ordinary_kernel"] = [{"part": part, "why": why} for part, why in _SLOW_PATHS]
    out["arwen_plus"] = arwen_plus.default_record(environ)
    from woof import fp32
    out["binary32"] = fp32.record()
    return out


def record(environ=None) -> dict:
    """What the run's report says about its experimental switches; ``{}`` when none is set."""
    found = switches_set(environ)
    if not found:
        return {}
    import sys
    mynn_w30 = sys.modules.get("woof.core.mynn_w30")
    limits = mynn_w30.limits_record() if mynn_w30 is not None else {}
    return {"set": found, **({"not_read": dict(_NOT_READ)} if _NOT_READ else {}),
            **({"mynn_w30_tke_limits": limits} if limits else {})}


def report_fields() -> dict:
    """``{"experimental_switches": ...}`` for a run with one set, and ``{"fast_numerics_defaults": ...}``
    while the fast defaults are on; ``{}`` for a strict run or one with ``WOOF_FAST_DEFAULTS=0``."""
    found = record()
    defaults = fast_defaults_record()
    return {**({"experimental_switches": found} if found else {}),
            **({"fast_numerics_defaults": defaults} if defaults else {})}


def wrfout_global_attrs() -> dict[str, str]:
    """The history global attributes naming the set switches and the fast defaults on; ``{}`` for a
    strict run or one with ``WOOF_FAST_DEFAULTS=0``, so its file is 3.0.12's."""
    line = switches_line()
    defaults = " ".join(fast_defaults_on())
    return {**({WRFOUT_ATTR: line} if line else {}),
            **({FAST_DEFAULTS_ATTR: defaults} if defaults else {})}


def refused_under_strict(environ=None) -> list[str]:
    """The switches of docs/regional-fast.md and :data:`DYCORE_EXPERIMENTAL_ENVS` set on, as
    ``NAME=value``, that strict numerics refuses."""
    env = os.environ if environ is None else environ
    refused = []
    for name in (ALL_FAST_ENV, *ALL_FAST_MEMBERS, *ALL_SUBSWITCH_ENVS, *DYCORE_EXPERIMENTAL_ENVS, *RUC_EXPERIMENTAL_ENVS,
                 *MICROPHYSICS_EXPERIMENTAL_ENVS, *ARWEN_PLUS_ENVS,
                 *FIXES_ON_BY_DEFAULT_ENVS):
        value = env.get(name, "").strip()
        if value.lower() in _TRUTHY and name not in INERT_UNDER_STRICT:
            refused.append(f"{name}={value}")
    for name, on in zip(MYNN_EXPERIMENTAL_ENVS, ("1", "preserve")):
        value = env.get(name, "").strip()
        if value.lower() == on:
            refused.append(f"{name}={value}")
    return refused


def door(environ=None) -> None:
    """A forecast's door for the experimental switches.

    Under strict numerics every switch of docs/regional-fast.md that is on is refused here, in one
    sentence, before anything is fetched, prepared or written (it used to be refused by the first
    kernel that read it: after the preparation, as a traceback, leaving a partial run folder; and a
    switch the run's suite does not read was not refused at all).  Otherwise the switches that are on
    are said once.  A forecast's door is one of WOOF-ArWen's doors: the process enters
    :func:`arwen_door_scope`.
    """
    if environ is None:
        arwen_door_scope()
        if not strict_requested():
            arwen_plus.activate()
    arwen_plus.refuse_conflicts(environ)
    if strict_requested(environ):
        refused = refused_under_strict(environ)
        if refused:
            one = len(refused) == 1
            raise ValueError(
                f"{', '.join(refused)} {'is' if one else 'are'} refused under strict numerics "
                f"(--numerics strict / GPUWM_WRF_EXACT=1): {'it changes' if one else 'they change'} "
                f"forecast values; unset {'it' if one else 'them'} for a strict run")
        return
    announce(environ)


def announce(environ=None) -> None:
    """Say once, on stderr, which experimental switches are on (nothing for a default run)."""
    line = switches_line(environ)
    if not line or line in _ANNOUNCED:
        return
    _ANNOUNCED.add(line)
    import sys
    print(f"note: experimental switches on (they change forecast values): {line}",
          file=sys.stderr, flush=True)


def _switch_enabled(sub_env: str, numerics_mode: str | None = None) -> bool:
    """Resolve ``sub_env`` with ``GPUWM_FWD_SPEED`` fallback; refuse under strict.

    ``WOOF_FWD_SPEED_ALL`` acts as ``GPUWM_FWD_SPEED`` here.  When neither master
    nor ``sub_env`` is truthy, returns ``False`` immediately WITHOUT consulting
    :func:`woof.numerics.mode`, so OFF-mode source inspection never freezes
    process numerics selection.
    """
    fwd = os.environ.get(MASTER_ENV, "").strip().lower()
    raw = os.environ.get(sub_env, "").strip().lower()
    master = MASTER_ENV if fwd in _TRUTHY else (ALL_FAST_ENV if all_fast_requested() else None)
    fwd_on = master is not None
    raw_on = raw in _TRUTHY
    if not fwd_on and not raw_on:
        # On by default (FAST_DEFAULT_ENVS), unless the part or its group is set to 0.  Strict numerics and the
        # adjoint keep the ordinary kernels without a word.
        if (raw in _FALSY or fwd in _FALSY or requested_by(sub_env) != BY_DEFAULT
                or str(numerics_mode or "").strip().lower() == "strict"):
            return False
        return fast_default_holds(sub_env)
    mode = _resolve_mode(numerics_mode)
    if fwd_on and mode == "strict":
        raise ValueError(
            f"{master}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
        )
    if raw_on:
        if mode == "strict":
            if sub_env in INERT_UNDER_STRICT:
                # These three change scheduling and buffer reuse, not arithmetic;
                # a strict proof run left with one set in its shell runs with it off.
                if sub_env not in _INERT_NOTED:
                    _INERT_NOTED.add(sub_env)
                    import sys
                    print(f"woof: {sub_env}=1 is ignored under strict numerics; running with it off",
                          file=sys.stderr, flush=True)
                return False
            raise ValueError(
                f"{sub_env}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
            )
        return True
    if raw in _FALSY:
        return False
    return fwd_on


def fast_libm_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(FAST_LIBM_ENV, numerics_mode)


def les_fast_libm_enabled(numerics_mode: str | None = None) -> bool:
    """``WOOF_REGIONAL_LES_FAST_LIBM=1`` (or the umbrella) turns it on; refused under strict numerics."""
    by = requested_by(LES_FAST_LIBM_ENV)
    if by is None:
        return False
    if by == BY_DEFAULT:
        return str(numerics_mode or "").strip().lower() != "strict" and fast_default_holds(LES_FAST_LIBM_ENV)
    if _resolve_mode(numerics_mode) == "strict":
        raise ValueError(
            f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    return True


def dycore_fast_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(DYCORE_FAST_ENV, numerics_mode)


def phy_prep_reuse_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(PHY_PREP_REUSE_ENV, numerics_mode)


def ysu_reuse_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(YSU_REUSE_ENV, numerics_mode)


def ruc_device_exner_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(RUC_DEVICE_EXNER_ENV, numerics_mode)


def mynn_scratch_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(MYNN_SCRATCH_ENV, numerics_mode)


def _legacy_or_dycore_fast(legacy_env: str, numerics_mode: str | None = None) -> bool:
    """Resolve an existing opt-in dycore switch while preserving legacy ``_env_flag`` semantics.

    Any explicitly supplied non-empty value for ``legacy_env`` uses the
    historical ``dycore._env_flag`` rule (non-empty and not in
    ``{"0","false","no","off",""}`` -> True), AFTER validating that no
    regional speed switch is illegally requested under strict numerics.
    """
    regional_on = dycore_fast_enabled(numerics_mode)
    raw = os.environ.get(legacy_env)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in _LEGACY_FALSY
    return regional_on


def stage_face_flux_enabled(numerics_mode: str | None = None) -> bool:
    """True when ``WOOF_STAGE_FACE_FLUX`` is set or enabled via ``GPUWM_FWD_SPEED=1``."""
    return _legacy_or_dycore_fast("WOOF_STAGE_FACE_FLUX", numerics_mode)


def acoustic_graph_enabled(numerics_mode: str | None = None) -> bool:
    """True when ``WOOF_ACOUSTIC_GRAPH`` is set or enabled via ``GPUWM_FWD_SPEED=1``."""
    return _legacy_or_dycore_fast("WOOF_ACOUSTIC_GRAPH", numerics_mode)


# ---------------------------------------------------------------------------
# Checked CUDA source specializations for WOOF_REGIONAL_FAST_LIBM=1
# (never executed when OFF; zero .cu files mutated on disk).
# ---------------------------------------------------------------------------

#: Regional physics modules in ``woof.core.kernels`` whose software FP64
#: glibc shims (``gfk_*``, ``glibc_*``, ``mynn_glibc_*``, ``r_*``) are aliased
#: to CUDA hardware math when ``WOOF_REGIONAL_FAST_LIBM=1`` (fast mode only).
FAST_LIBM_MODULES = frozenset({
    "ysu",
    "ysu_480",
    "sfclay",
    "sfclay_tofd",
    "sfclay_dx2d",
    "ruc",
    "noah",
    "noah_mosaic",
    "noah_ua",
    "noah_mosaic_ua",
    "noah_seaice_options",
    "noah_fractional",
    "pxlsm",
    "pxsfclay",
    "gf",
    "g3",
    "gd",
    "bmj",
    "myjpbl",
    "myjsfc",
    "shinhong",
    "shinhong_480",
    "fer_hires",
    "mynn_surface",
    "wsm6",
    "wsm6r",
    "wsm5",
    "wsm3",
    "wdm6",
    "wdm5",
    "wdm7",
    "morrison",
    "morrison_aero",
    "morrison_aero_refl",
    # WRF's upper-level wind limiter (gfk_pow(2, 0.4*(k-nz+1)) per limited cell).
    "upper_wind_limiter",
    # 3.0.12: the 1980s Kain-Fritsch, both Tiedtke schemes, Dudhia shortwave, the legacy
    # RRTMG solar geometry and nest microphysics.  (kernels/kf.cu compiles on kf.py's own
    # route, which this list does not reach.)
    "kf_old",
    "tiedtke",
    "ntiedtke",
    "dudhia_sw",
    "rrtmg_legacy_solar",
    "nest_microphysics",
})


#: Large-eddy closure units under WOOF_REGIONAL_LES_FAST_LIBM (not WOOF_REGIONAL_FAST_LIBM):
#: smag2d holds km_opt=2/3's calculate_N2 and tke_km, km5 the km_opt=5 closure.
LES_FAST_LIBM_MODULES = frozenset({
    "smag2d",
    "km5",
})

#: MYNN PBL units whose own source defines ``mynn_glibc_*`` before its kernels.
FAST_LIBM_MYNN_PBL_MODULES = frozenset({
    "mynn_pbl",
    "mynn_pbl_v61",
    "mynn_dmp_sibling",
})

#: Dycore units with targeted fast-libm source rewrites.
FAST_LIBM_DYCORE_MODULES = frozenset({
    "acoustic",
})

#: Full set of ``woof.core.kernels`` modules affected by ``WOOF_REGIONAL_FAST_LIBM=1``.
ALL_KERNEL_FAST_LIBM_MODULES = (
    FAST_LIBM_MODULES | FAST_LIBM_MYNN_PBL_MODULES | FAST_LIBM_DYCORE_MODULES
)


#: WOOF_REGIONAL_LES_FAST_LIBM (3.0.12): the closure units' fixed 0.5 and 1.5
#: powers (the stable mixing length's (|g/theta dtheta/dz|)**0.5, the
#: dissipation's tke**1.5) as a square root and x*sqrt(x).  The exponent is a
#: literal at every call, so the comparison folds away when the call inlines.
_LES_FIXED_POWERS = (
    "// GPUWM_REGIONAL_LES_FAST_LIBM=1: fixed 0.5 and 1.5 powers as square roots\n"
    "static __device__ __forceinline__ float gpuwm_les_pow(float x, float y)\n"
    "{ return y == 0.5f ? sqrtf(x) : (y == 1.5f ? x * sqrtf(x) : powf(x, y)); }\n"
    "#undef gfk_pow\n"
    "#define gfk_pow gpuwm_les_pow\n"
)


#: YSU's and Noah's binary64 intermediates made binary32 in the fast-libm build (3.0.12):
#: defined after their first header, before the units, so each unit's ``#ifndef AD_WIDE``
#: block is skipped -- every macro of that block is defined here.
_WIDE_FLOAT_DEFINES = {
    unit: ("// GPUWM_REGIONAL_FAST_LIBM=1 (3.0.12): binary32 intermediates\n"
           "#define AD_WIDE float\n"
           "#define AD_WIDEN(x) ((float)(x))\n"
           "#define AD_NARROW(x) ((real)(x))\n"
           "#define AD_PASSIVE_VAL(x) (x)\n")
    for unit in ("ysu", "noah")
}


def fast_libm_defines_for_header(name: str, header: str) -> str:
    """Macro aliases emitted immediately after ``header`` for regional fast-libm mode."""
    if name not in FAST_LIBM_MODULES and name not in LES_FAST_LIBM_MODULES:
        return ""
    if header == "glibc_flt32.cuh":
        text = (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
            "#define gfk_exp expf\n"
            "#define gfk_log logf\n"
            "#define gfk_pow powf\n"
        ) + _WIDE_FLOAT_DEFINES.get(name, "")
        if name in LES_FAST_LIBM_MODULES:
            text += _LES_FIXED_POWERS
        return text
    if header == "glibc_flt32_extra.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA extra libm\n"
            "#define gfk_log10 log10f\n"
            "#define gfk_cbrt cbrtf\n"
        )
    if header == "glibc_flt64.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: CUDA native libm for double wrappers\n"
            "#define glibc_exp exp\n"
            "#define glibc_log log\n"
            "#define glibc_pow pow\n"
        )
    if header == "flt32_expf_fma.cuh":
        return "\n// GPUWM_REGIONAL_FAST_LIBM=1\n#define gfk_exp_fma expf\n"
    if header == "glibc_trig_flt32.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA trig\n"
            "#define glibc_sinf sinf\n"
            "#define glibc_cosf cosf\n"
            "#define glibc_tanf tanf\n"
            "#define glibc_asinf asinf\n"
            "#define glibc_acosf acosf\n"
            "#define glibc_atanf atanf\n"
        )
    if header in ("mynn_libm.cuh", "mynn_surface_libm.cuh"):
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
            "#define mynn_glibc_expf expf\n"
            "#define mynn_glibc_logf logf\n"
            "#define mynn_glibc_powf powf\n"
            "#define mynn_glibc_log10f log10f\n"
            "#define mynn_glibc_atanf atanf\n"
        )
    return ""


def fast_libm_header_defines(name: str, headers: tuple[str, ...]) -> str:
    """Aggregate fast-libm defines across ``headers`` for ``name``."""
    return "".join(fast_libm_defines_for_header(name, h) for h in headers)


def _replace_device_function(
    source: str,
    fn_name: str,
    replacement: str,
    *,
    required: bool = True,
) -> str:
    """Replace one ``__device__ ... fn_name(...) { ... }`` body with comment-aware brace matching."""
    pat = re.compile(
        rf"__device__(?:\s+__forceinline__|\s+__noinline__|\s+static)*\s+"
        rf"(?:real|float)\s+{re.escape(fn_name)}\s*\([^)]*\)\s*\{{",
        re.M,
    )
    matches = list(pat.finditer(source))
    if not matches:
        if required:
            raise RuntimeError(
                f"WOOF_REGIONAL_FAST_LIBM: anchor function {fn_name!r} not found"
            )
        return source
    if len(matches) != 1:
        raise RuntimeError(
            f"WOOF_REGIONAL_FAST_LIBM: expected 1 definition of {fn_name!r}, found {len(matches)}"
        )
    m = matches[0]
    brace_pos = m.end() - 1
    depth = 0
    end_pos = -1
    i = brace_pos
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = source.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end_c = source.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if ch == '"' or ch == "'":
            quote = ch
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_pos = i + 1
                break
        i += 1
    if end_pos < 0:
        raise RuntimeError(
            f"WOOF_REGIONAL_FAST_LIBM: unbalanced braces in {fn_name!r}"
        )
    return source[:m.start()] + replacement + source[end_pos:]


_MYNN_PBL_REPLACEMENTS = (
    ("mynn_glibc_logf", "__device__ __forceinline__ real mynn_glibc_logf(real x) { return logf(x); }"),
    ("mynn_glibc_expf", "__device__ __forceinline__ real mynn_glibc_expf(real x) { return expf(x); }"),
    ("mynn_glibc_powf", "__device__ __forceinline__ real mynn_glibc_powf(real x, real y) { return powf(x, y); }"),
    ("mynn_glibc_log10f", "__device__ __forceinline__ real mynn_glibc_log10f(real x) { return log10f(x); }"),
    ("mynn_glibc_atanf", "__device__ __forceinline__ real mynn_glibc_atanf(real x) { return atanf(x); }"),
    ("mynn_tanhf", "__device__ real mynn_tanhf(real x) { return tanhf(x); }"),
)


def _replace_exact(source: str, rows, unit: str) -> str:
    """Apply ``(old, new)`` rows, each of whose ``old`` must occur exactly once in ``source``.

    The breakage this prevents: a row whose anchor drifted (an edit to the ordinary unit)
    would otherwise leave that part of the fast unit silently ordinary.
    """
    out = source
    for old, new in rows:
        count = out.count(old)
        if count != 1:
            raise RuntimeError(
                f"WOOF_REGIONAL_FAST_LIBM: {unit}: expected 1 occurrence of {old!r}, found {count}")
        out = out.replace(old, new, 1)
    return out


#: The binary64 intermediates (AD_WIDE) of the PBL and land units, made binary32 (3.0.12).
_WIDE_TO_FLOAT = (
    ("#define AD_WIDE double", "#define AD_WIDE float"),
    ("#define AD_WIDEN(x) ((double)(x))", "#define AD_WIDEN(x) ((float)(x))"),
)


def rewrite_mynn_pbl_fast_libm(source: str) -> str:
    """MYNN PBL's binary64 glibc libm bodies as CUDA's binary32 libm, and (3.0.12) its fast
    form (kernels/fast/mynn_pbl.cu.diff), its binary64 intermediates (AD_WIDE) and
    ``mynn_glibc_atanf`` in binary32."""
    from woof.core import mynn_w30
    if mynn_w30.enabled():
        # WOOF_MYNN_W30=1 (experimental, opt-in): its own transport and plume kernels.
        out = mynn_w30.fast_source(source)
    else:
        out = apply_fast_diff("mynn_pbl.cu", source)
    for fn_name, repl in _MYNN_PBL_REPLACEMENTS:
        out = _replace_device_function(out, fn_name, repl, required=True)
    out = _replace_exact(out, _WIDE_TO_FLOAT, "mynn_pbl")
    from woof.core import arwen_plus
    if arwen_plus.on("ARWEN_PLUS_MYNN"):
        # ARWEN_PLUS (experimental, opt-in): its gsd_41 bodies, behind their own define.
        from woof.core.arwen_plus_mynn import fast_source as arwen_plus_source
        out = arwen_plus_source(out)
    return out


# ---------------------------------------------------------------------------
# Fast units composed from the ordinary ones (3.0.12).  Each diff in
# kernels/fast/ turns one ordinary file into its fast form: its hunks put the
# binary32 and fused code beside the ordinary code (under the unit's own fast
# define, or under fast libm's gfk_exp) and append the new kernels.  The
# ordinary files are not changed on disk, so a default process compiles the
# bytes it compiled before; a fast form exists only in a process with its
# switch on, under that switch's module keys (woof.core.physics_fast, the MYNN
# hook below, P3's own loader).
# ---------------------------------------------------------------------------

_FAST_DIR = Path(__file__).resolve().parent / "kernels" / "fast"

#: Ordinary file name -> its diff in kernels/fast/.
FAST_DIFF_UNITS = {
    "gf.cu": "gf.cu.diff",
    "mynn_pbl.cu": "mynn_pbl.cu.diff",
    "p3.cu": "p3.cu.diff",
    "rrtmgp_mcica.cu": "rrtmgp_mcica.cu.diff",
    "rrtmgp_rte_default.cu": "rrtmgp_rte_default.cu.diff",
    "tiedtke.cu": "tiedtke.cu.diff",
    "tiedtke_support.cuh": "tiedtke_support.cuh.diff",
    "wsm6.cu": "wsm6.cu.diff",
}

_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def parse_fast_diff(text: str) -> list[tuple[str, str]]:
    """The ``(ordinary text, fast text)`` pair of every hunk of a unified diff."""
    hunks: list[tuple[list[str], list[str]]] = []
    cur = None
    for line in text.splitlines(keepends=True):
        if line.startswith(("--- ", "+++ ")) and cur is None:
            continue
        if _HUNK_HEADER.match(line):
            cur = ([], [])
            hunks.append(cur)
            continue
        if cur is None:
            continue
        tag, body = line[:1], line[1:]
        if tag == " ":
            cur[0].append(body)
            cur[1].append(body)
        elif tag == "-":
            cur[0].append(body)
        elif tag == "+":
            cur[1].append(body)
        elif tag == "\\":
            raise ValueError("fast diffs end every file with a newline")
        else:
            raise ValueError(f"not a unified diff line: {line!r}")
    return [("".join(a), "".join(b)) for a, b in hunks]


def apply_fast_diff(file_name: str, source: str) -> str:
    """``source`` (the ordinary ``file_name``) with its fast diff applied.

    Each hunk's ordinary text must occur exactly once; otherwise the composition is refused
    by name, so an edit to the ordinary unit cannot leave its fast form half applied.
    """
    diff = (_FAST_DIR / FAST_DIFF_UNITS[file_name]).read_text(encoding="utf-8")
    out = source
    for n, (old, new) in enumerate(parse_fast_diff(diff), 1):
        count = out.count(old)
        if count != 1:
            raise RuntimeError(
                f"WOOF_REGIONAL_FAST_LIBM: fast hunk {n} of {file_name} matches {count} places "
                "in the ordinary unit (expected 1); regenerate kernels/fast/" + FAST_DIFF_UNITS[file_name])
        out = out.replace(old, new, 1)
    return out


_NOAHMP_REPLACEMENTS = (
    ("r_log", "__device__ __forceinline__ real r_log(real x) { return logf(x); }"),
    ("r_exp", "__device__ __forceinline__ real r_exp(real x) { return expf(x); }"),
    ("r_pow", "__device__ __forceinline__ real r_pow(real x, real y) { return powf(x, y); }"),
    ("glibc_logf", "__device__ __forceinline__ float glibc_logf(float x) { return logf(x); }"),
    ("glibc_expf", "__device__ __forceinline__ float glibc_expf(float x) { return expf(x); }"),
    ("glibc_powf", "__device__ __forceinline__ float glibc_powf(float x, float y) { return powf(x, y); }"),
    ("vp_glibc_expf", "__device__ __forceinline__ float vp_glibc_expf(float x) { return expf(x); }"),
    ("vp_glibc_powf", "__device__ __forceinline__ float vp_glibc_powf(float x, float y) { return powf(x, y); }"),
)


def rewrite_noahmp_fast_libm(source: str) -> str:
    """Replace Noah-MP's FP64 glibc libm bodies (``r_*``/``glibc_*``/``vp_glibc_*``) with FP32 CUDA libm."""
    out = source
    for fn_name, repl in _NOAHMP_REPLACEMENTS:
        out = _replace_device_function(out, fn_name, repl, required=False)
    return out


_ACOUSTIC_SINF_ANCHOR = "real sn = sinf(1.5707963267948966f * (hk - hbot) / zdamp);"
_ACOUSTIC_SINF_FAST = "real sn = __sinf(1.5707963267948966f * (hk - hbot) / zdamp);"
#: The same damping in the map-factor column kernel advance_w_phi_msf_fast, whose
#: angle is an IEEE quotient.  Its argument is in [0, pi/2] as above.
_ACOUSTIC_SINF_MSF_FAST_ANCHOR = (
    "real sn = sinf(__fdiv_rn(1.5707963267948966f * (hk - hbot), zdamp));")
_ACOUSTIC_SINF_MSF_FAST = (
    "real sn = __sinf(__fdiv_rn(1.5707963267948966f * (hk - hbot), zdamp));")
#: And in GPUWM_DYCORE_FAST_ACOUSTIC's fused column kernel, whose angle
#: (phk - ph_bot) * (pi/2) / (zdamp*g) is the same quarter period.
_ACOUSTIC_SINF_FUSED_ANCHOR = "real sn = sinf((phk - ph_bot) * damp_scale);"
_ACOUSTIC_SINF_FUSED_FAST = "real sn = __sinf((phk - ph_bot) * damp_scale);"


def rewrite_acoustic_fast_libm(source: str) -> str:
    """Replace Rayleigh-damping ``sinf`` on ``[0, pi/2]`` with SFU ``__sinf`` (0 FP64 ops).

    Four sites: ``advance_w_phi`` and ``advance_w_phi_msf`` (the division
    form), ``advance_w_phi_msf_fast`` (the IEEE quotient form) and
    GPUWM_DYCORE_FAST_ACOUSTIC's fused column kernel.
    """
    count = source.count(_ACOUSTIC_SINF_ANCHOR)
    if count != 2:
        raise RuntimeError(
            f"WOOF_REGIONAL_FAST_LIBM: expected 2 acoustic Rayleigh sinf anchors, found {count}"
        )
    count_msf = source.count(_ACOUSTIC_SINF_MSF_FAST_ANCHOR)
    if count_msf != 1:
        raise RuntimeError(
            "WOOF_REGIONAL_FAST_LIBM: expected 1 acoustic Rayleigh sinf anchor in "
            f"advance_w_phi_msf_fast, found {count_msf}"
        )
    count_fused = source.count(_ACOUSTIC_SINF_FUSED_ANCHOR)
    if count_fused != 1:
        raise RuntimeError(
            "WOOF_REGIONAL_FAST_LIBM: expected 1 acoustic Rayleigh sinf anchor in "
            f"the fused column kernel, found {count_fused}"
        )
    return source.replace(_ACOUSTIC_SINF_ANCHOR, _ACOUSTIC_SINF_FAST).replace(
        _ACOUSTIC_SINF_MSF_FAST_ANCHOR, _ACOUSTIC_SINF_MSF_FAST).replace(
        _ACOUSTIC_SINF_FUSED_ANCHOR, _ACOUSTIC_SINF_FUSED_FAST)


_NEST_MICROPHYSICS_PRELUDE = (
    "\n// GPUWM_REGIONAL_FAST_LIBM=1: the mp8 -> mp18 number diagnosis in binary32\n"
    "typedef float nmp_real;\n"
    "static __device__ __forceinline__ float nmp_qroot(float x)"
    " { return sqrtf(sqrtf(fmaxf(x, 0.0f))); }\n"
)
_NEST_MICROPHYSICS_QROOT = re.compile(
    r"pow\(\s*((?:\(double\)\w+\s*\*\s*)+\(double\)\w+),\s*0\.25\)")


def rewrite_nest_microphysics_fast_libm(source: str) -> str:
    """kernels/nest_microphysics.cu's binary64 number diagnosis in binary32.

    The mp8 -> mp18 nest edge (``diagnose_mp8_mass_as_mp18`` and its hail
    sibling) forms each slope with binary64 ``pow(x, 0.25)`` and divides by the
    density in binary64.  Here every ``double`` becomes ``nmp_real`` (binary32),
    ``pow(x, 0.25)`` becomes ``sqrtf(sqrtf(x))`` and ``fmin`` ``fminf``.  The
    unit's own text is not touched: woof.core.microphysics_transition compiles
    this rewrite as its own module under WOOF_REGIONAL_FAST_LIBM.
    """
    out, n_root = _NEST_MICROPHYSICS_QROOT.subn(r"nmp_qroot(\1)", source)
    if n_root != 4:
        raise RuntimeError(
            f"{FAST_LIBM_ENV}: expected 4 nest_microphysics pow(x, 0.25) anchors, found {n_root}")
    for anchor, fast, count in (
            ("fmin(intercept_number, maximum_number)",
             "fminf(intercept_number, maximum_number)", 1),
            ("const double ", "const nmp_real ", None),
            ("(double)", "(nmp_real)", None)):
        found = out.count(anchor)
        if (count is not None and found != count) or found == 0:
            raise RuntimeError(
                f"{FAST_LIBM_ENV}: nest_microphysics anchor {anchor!r} found {found} times")
        out = out.replace(anchor, fast)
    if re.search(r"\bdouble\b", out):
        raise RuntimeError(f"{FAST_LIBM_ENV}: nest_microphysics keeps a binary64 word")
    return _NEST_MICROPHYSICS_PRELUDE + out


_SFCLAY_RESCUE_WIDE = (
    "return AD_NARROW(log(AD_WIDEN(num)) - log(zd));",
    "return (float)(log((double)num) - log(zd));",
)
_SFCLAY_RESCUE_FAST = "return logf(num) - logf(fmaxf(z0, 1.1754943508222875e-38f));"


def rewrite_sfclay_rescue_fast_libm(source: str) -> str:
    """The surface layer's non-finite-log rescue in binary32 (fast libm only).

    ``ALOG(num/z0)`` that overflows binary32 (z0 at or below num/FLT_MAX, or z0 <= 0) is rescued
    as ``log(num) - log(max(z0, FLT_MIN))``; the ordinary build does that in binary64 to keep
    subnormal roughness distinct, which leaves 1,814 binary64 instructions in sfclay_column's
    fast-libm image.  In fast libm the floor is applied in binary32: a subnormal z0 then reads as
    FLT_MIN (|log| about 87 instead of up to 103), on a path that runs only when the binary32
    logarithm is not finite.
    """
    out = source
    for wide in _SFCLAY_RESCUE_WIDE:
        out = out.replace(wide, _SFCLAY_RESCUE_FAST)
    return out


def active_summary(numerics_mode: str | None = None) -> dict[str, bool]:
    """Return the resolved state of every regional speed switch."""
    return {
        "fast_libm": fast_libm_enabled(numerics_mode),
        "dycore_fast": dycore_fast_enabled(numerics_mode),
        "stage_face_flux": stage_face_flux_enabled(numerics_mode),
        "acoustic_graph": acoustic_graph_enabled(numerics_mode),
        "phy_prep_reuse": phy_prep_reuse_enabled(numerics_mode),
        "ysu_reuse": ysu_reuse_enabled(numerics_mode),
        "ruc_device_exner": ruc_device_exner_enabled(numerics_mode),
        "mynn_scratch": mynn_scratch_enabled(numerics_mode),
    }
