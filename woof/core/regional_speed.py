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
    and ``acoustic.cu`` Rayleigh-damping ``sinf`` -> ``__sinf``) with FP32 CUDA
    hardware math at source-assembly time, without modifying any ``.cu`` file on
    disk.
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
"""
from __future__ import annotations

import os
import re

MASTER_ENV = "GPUWM_FWD_SPEED"

FAST_LIBM_ENV = "WOOF_REGIONAL_FAST_LIBM"
DYCORE_FAST_ENV = "WOOF_REGIONAL_DYCORE_FAST"
PHY_PREP_REUSE_ENV = "WOOF_REGIONAL_PHY_PREP_REUSE"
YSU_REUSE_ENV = "WOOF_REGIONAL_YSU_REUSE"
RUC_DEVICE_EXNER_ENV = "WOOF_REGIONAL_RUC_DEVICE_EXNER"
MYNN_SCRATCH_ENV = "WOOF_REGIONAL_MYNN_SCRATCH"

ALL_SUBSWITCH_ENVS = (
    FAST_LIBM_ENV,
    DYCORE_FAST_ENV,
    PHY_PREP_REUSE_ENV,
    YSU_REUSE_ENV,
    RUC_DEVICE_EXNER_ENV,
    MYNN_SCRATCH_ENV,
)

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))
_LEGACY_FALSY = frozenset(("0", "false", "no", "off", ""))


def _resolve_mode(numerics_mode: str | None = None) -> str:
    if numerics_mode is not None:
        return str(numerics_mode).strip().lower()
    if os.environ.get("GPUWM_WRF_EXACT", "0").strip() == "1":
        return "strict"
    from woof import numerics
    return numerics.mode()


def _switch_enabled(sub_env: str, numerics_mode: str | None = None) -> bool:
    """Resolve ``sub_env`` with ``GPUWM_FWD_SPEED`` fallback; refuse under strict.

    When neither ``GPUWM_FWD_SPEED`` nor ``sub_env`` is truthy, returns
    ``False`` immediately WITHOUT consulting :func:`woof.numerics.mode`, so
    OFF-mode source inspection never freezes process numerics selection.
    """
    fwd = os.environ.get(MASTER_ENV, "").strip().lower()
    raw = os.environ.get(sub_env, "").strip().lower()
    fwd_on = fwd in _TRUTHY
    raw_on = raw in _TRUTHY
    if not fwd_on and not raw_on:
        return False
    mode = _resolve_mode(numerics_mode)
    if fwd_on and mode == "strict":
        raise ValueError(
            f"{MASTER_ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
        )
    if raw_on:
        if mode == "strict":
            raise ValueError(
                f"{sub_env}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
            )
        return True
    if raw in _FALSY:
        return False
    return fwd_on


def fast_libm_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(FAST_LIBM_ENV, numerics_mode)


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


def fast_libm_defines_for_header(name: str, header: str) -> str:
    """Macro aliases emitted immediately after ``header`` for regional fast-libm mode."""
    if name not in FAST_LIBM_MODULES:
        return ""
    if header == "glibc_flt32.cuh":
        return (
            "\n// WOOF_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
            "#define gfk_exp expf\n"
            "#define gfk_log logf\n"
            "#define gfk_pow powf\n"
        )
    if header == "glibc_flt32_extra.cuh":
        return (
            "\n// WOOF_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA extra libm\n"
            "#define gfk_log10 log10f\n"
            "#define gfk_cbrt cbrtf\n"
        )
    if header == "glibc_flt64.cuh":
        return (
            "\n// WOOF_REGIONAL_FAST_LIBM=1: CUDA native libm for double wrappers\n"
            "#define glibc_exp exp\n"
            "#define glibc_log log\n"
            "#define glibc_pow pow\n"
        )
    if header == "flt32_expf_fma.cuh":
        return "\n// GPUWM_REGIONAL_FAST_LIBM=1\n#define gfk_exp_fma expf\n"
    if header == "glibc_trig_flt32.cuh":
        return (
            "\n// WOOF_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA trig\n"
            "#define glibc_sinf sinf\n"
            "#define glibc_cosf cosf\n"
            "#define glibc_tanf tanf\n"
            "#define glibc_asinf asinf\n"
            "#define glibc_acosf acosf\n"
            "#define glibc_atanf atanf\n"
        )
    if header in ("mynn_libm.cuh", "mynn_surface_libm.cuh"):
        return (
            "\n// WOOF_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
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
    ("mynn_tanhf", "__device__ real mynn_tanhf(real x) { return tanhf(x); }"),
)


def rewrite_mynn_pbl_fast_libm(source: str) -> str:
    """Replace MYNN PBL's FP64 glibc libm bodies with IEEE FP32 CUDA libm."""
    out = source
    for fn_name, repl in _MYNN_PBL_REPLACEMENTS:
        out = _replace_device_function(out, fn_name, repl, required=True)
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


def rewrite_acoustic_fast_libm(source: str) -> str:
    """Replace Rayleigh-damping ``sinf`` on ``[0, pi/2]`` with SFU ``__sinf`` (0 FP64 ops)."""
    count = source.count(_ACOUSTIC_SINF_ANCHOR)
    if count != 2:
        raise RuntimeError(
            f"WOOF_REGIONAL_FAST_LIBM: expected 2 acoustic Rayleigh sinf anchors, found {count}"
        )
    return source.replace(_ACOUSTIC_SINF_ANCHOR, _ACOUSTIC_SINF_FAST)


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
