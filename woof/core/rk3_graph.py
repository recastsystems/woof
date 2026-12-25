"""Opt-in adaptive-dt and dynamic-LBC RK3 CUDA graph (``WOOF_RK3_GRAPH=1``).

Captures the Runge-Kutta dynamics core of :func:`woof.core.dycore.step` into a
CUDA graph that replays across adaptive ``cfg.dt`` changes, advancing specified
or nested lateral boundaries, full physics tendencies, and ``use_theta_m = 1``.

Design invariants:
- OFF by default; when unset, :func:`enabled` returns ``False`` without reading
  :func:`woof.numerics.mode`, leaving default and strict runs byte-identical.
- Refused by name under ``--numerics strict``, ``GPUWM_WRF_EXACT=1``, and the
  regional adjoint tape.
- Replays the package's own RK3 kernels (with ``dt_ptr`` variants that read
  step-varying scalars from a 16-float device buffer instead of immediate kernel
  arguments) and exact :func:`woof.ingest.lateral_bc._weights` Davies weights,
  so single-domain and nested runs match eager execution without replacement
  kernel drift or nest-boundary jumps.
- Isolates per-step temporary allocations inside a graph-owned pre-warmed CuPy
  ``MemoryPool`` and validates the ``data.ptr`` of every state, scratch,
  stabilized physics-tendency, and 4-side lateral-boundary array before every
  replay so checkpointing or pool reallocation can never dereference a stale
  device pointer.
- All persistent scratch slots use the ``rk3g_`` prefix, registered in
  ``REBUILT_SCRATCH_PREFIXES`` (``woof/io/restart.py``).
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from weakref import WeakKeyDictionary

import numpy as np

ENV = "WOOF_RK3_GRAPH"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_MAX_LBC_WEIGHTS = 16

_STATS = {"captures": 0, "replays": 0, "fallbacks": 0, "pointer_invalidations": 0}
_GRAPHS: WeakKeyDictionary = WeakKeyDictionary()
_KERNEL_CACHE: dict = {}
_HOOKS_LOCK = threading.Lock()
_HOOKS_INSTALLED = False


class _CaptureCtx(threading.local):
    active: bool = False
    dt_buf = None
    lbc_fcx = None
    lbc_gcx = None
    stage: int = 0
    dt_dry_coef: float = 0.0
    dt_moist_coef: float = 0.0
    use_hdiab: bool = False
    cfl_row = None


_CTX = _CaptureCtx()


def enabled(numerics_mode: str | None = None) -> bool:
    """Return True when ``WOOF_RK3_GRAPH=1``; refuse strict, WRF-exact, and adjoint."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw not in _TRUTHY:
        return False
    from woof.core import regional_speed, ad_seams
    mode = regional_speed._resolve_mode(numerics_mode)
    if mode == "strict":
        raise ValueError(
            f"{ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
        )
    if ad_seams.HANDLER is not None:
        raise ValueError(f"{ENV}=1 is refused by the regional adjoint")
    return True


def is_capturing() -> bool:
    """Return True while the current thread is executing inside an RK3 graph capture."""
    return bool(_CTX.active)


def get_stats() -> dict[str, int]:
    return dict(_STATS)


def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


def clear_graphs() -> None:
    _GRAPHS.clear()


# ---------------------------------------------------------------------------
# Device scalar & Davies-weight upload kernel (1 thread, stream-ordered)
# ---------------------------------------------------------------------------
_HELPER_CU = r"""
typedef float real;

extern "C" __global__
void rk3g_set_step_scalars(
    real* __restrict__ dt_buf,
    real* __restrict__ lbc_fcx,
    real* __restrict__ lbc_gcx,
    int lbc_width,
    real v0, real v1, real v2, real v3,
    real v4, real v5, real v6,
    real v7, real v8, real v9,
    real v10, real v11, real v12,
    real v13, real v14, real v15,
    real f0, real f1, real f2, real f3, real f4, real f5, real f6, real f7,
    real f8, real f9, real f10, real f11, real f12, real f13, real f14, real f15,
    real g0, real g1, real g2, real g3, real g4, real g5, real g6, real g7,
    real g8, real g9, real g10, real g11, real g12, real g13, real g14, real g15)
{
    dt_buf[0]  = v0;  dt_buf[1]  = v1;  dt_buf[2]  = v2;  dt_buf[3]  = v3;
    dt_buf[4]  = v4;  dt_buf[5]  = v5;  dt_buf[6]  = v6;
    dt_buf[7]  = v7;  dt_buf[8]  = v8;  dt_buf[9]  = v9;
    dt_buf[10] = v10; dt_buf[11] = v11; dt_buf[12] = v12;
    dt_buf[13] = v13; dt_buf[14] = v14; dt_buf[15] = v15;
    if (lbc_width <= 0) return;
    real fv[16] = {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15};
    real gv[16] = {g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15};
    int n = lbc_width < 16 ? lbc_width : 16;
    for (int d = 0; d < n; ++d) {
        lbc_fcx[d] = fv[d];
        lbc_gcx[d] = gv[d];
    }
}
"""


def _strip_wrf_exact_arms(src: str) -> str:
    """Resolve simple ``#if GPUWM_WRF_EXACT`` / ``#else`` / ``#endif`` blocks for fast mode."""
    # We keep the original source intact and instead locate the balanced signature/body
    # on a view where only comments are skipped, using acoustic_fusion's active_source when needed.
    return src


def _extract_kernel_dtptr(
    src: str,
    fn_name: str,
    sig_replacements: list[tuple[str, str]],
    body_inject: str,
) -> str:
    """Clone ``extern "C" __global__ void fn_name(...)`` into ``fn_name_dtptr(...)``.

    Uses a comment-aware balanced scanner so preprocessor conditionals inside the
    body are preserved verbatim, and injects ``body_inject`` right after the
    opening brace of the kernel body.
    """
    m = re.search(rf'extern\s+"C"\s+__global__[^{{;]*?\bvoid\s+{fn_name}\s*\(', src, flags=re.S)
    if not m:
        raise RuntimeError(f"rk3_graph: kernel {fn_name!r} not found")
    start = m.start()
    pos = m.end() - 1
    n = len(src)

    def _skip_comment(p: int) -> int:
        if p + 1 < n and src[p] == "/" and src[p + 1] == "/":
            nl = src.find("\n", p + 2)
            return n if nl == -1 else nl + 1
        if p + 1 < n and src[p] == "/" and src[p + 1] == "*":
            cl = src.find("*/", p + 2)
            return n if cl == -1 else cl + 2
        return p

    # Walk to the opening '{' of the function body. Because some kernels have
    # '#if GPUWM_WRF_EXACT ... ) #else ... ) #endif {', scan to the first '{'
    # outside comments starting after 'fn_name('.
    while pos < n:
        np_ = _skip_comment(pos)
        if np_ != pos:
            pos = np_
            continue
        if src[pos] == "{":
            break
        pos += 1
    body_open = pos
    if body_open >= n:
        raise RuntimeError(f"rk3_graph: opening brace not found for {fn_name!r}")

    depth = 0
    end = body_open
    while pos < n:
        np_ = _skip_comment(pos)
        if np_ != pos:
            pos = np_
            continue
        c = src[pos]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = pos + 1
                break
        pos += 1

    sig = src[start:body_open + 1]
    body = src[body_open + 1:end]
    sig = re.sub(rf"\bvoid\s+{fn_name}\s*\(", f"void {fn_name}_dtptr(", sig, count=1)
    for pattern, repl in sig_replacements:
        new_sig, nsub = re.subn(pattern, repl, sig, count=1)
        if nsub != 1:
            raise RuntimeError(f"rk3_graph: signature pattern {pattern!r} not found in {fn_name!r}")
        sig = new_sig
    return sig + "\n    " + body_inject + "\n" + body


def _get_helper_kernel():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    key = ("helper", dev)
    k = _KERNEL_CACHE.get(key)
    if k is None:
        from woof.certify.kernel_manifest import record_module
        mod = cp.RawModule(code=_HELPER_CU, options=("-std=c++17",))
        record_module("woof.core.rk3_graph:helper", source=_HELPER_CU, options=("-std=c++17",), module=mod)
        k = mod.get_function("rk3g_set_step_scalars")
        _KERNEL_CACHE[key] = k
    return k


def _compile_unit(unit_name: str, extra_code: str, defines: tuple = (), fast: bool = False):
    import hashlib
    import cupy as cp
    from woof import numerics, wrf_exact
    from woof.core import kernels as kmod
    dev = int(cp.cuda.Device().id)
    num_mode = numerics.mode()
    exact_on = bool(wrf_exact.ENABLED)
    extra_digest = hashlib.sha256(extra_code.encode("utf-8")).hexdigest()[:16]
    key = ("unit", unit_name, defines, fast, num_mode, exact_on, dev, extra_digest)
    mod = _KERNEL_CACHE.get(key)
    if mod is not None:
        return mod
    if unit_name == "lbc_nest":
        from woof.core import lbc_nest_units
        opts = lbc_nest_units.OPTIONS
        src = lbc_nest_units.unit_source() + "\n" + extra_code
        mod = kmod._load_module_preserving_subnormals(f"rk3g_{unit_name}", src, opts)
    elif fast:
        from woof.core import dycore_fast
        opts = dycore_fast.FAST_UNIT_OPTIONS
        src = dycore_fast.unit_source(unit_name) + "\n" + extra_code
        mod = kmod._load_module_preserving_subnormals(f"rk3g_{unit_name}", src, opts)
    else:
        base_src = (
            kmod.module_source_int_defines(unit_name, defines)
            if defines else kmod.module_source(unit_name)
        )
        opts = kmod.module_options(unit_name)
        src = base_src + "\n" + extra_code
        if "--ftz=false" in opts:
            mod = kmod._load_module_preserving_subnormals(f"rk3g_{unit_name}", src, opts)
        else:
            # Exact mirror of woof.core.kernels.load_module / load_module_int_defines:
            # CuPy RawModule appends -ftz=true and routes through numerics.effective_options.
            from woof.certify.kernel_manifest import record_module
            mod = cp.RawModule(code=src, options=opts, name_expressions=None)
            mod.compile()
            record_module(f"woof.core.rk3_graph:{unit_name}[{extra_digest}]", source=src, options=opts, module=mod)
    _KERNEL_CACHE[key] = mod
    return mod


def _get_dtptr_kernel(
    unit_name: str,
    fn_name: str,
    defines: tuple = (),
    fast: bool = False,
    shape: tuple[int, int, int] = (),
):
    import cupy as cp
    from woof import numerics, wrf_exact
    from woof.core import kernels as kmod
    from woof.core.kernel_shape import shape_defines, specialize_source
    dev = int(cp.cuda.Device().id)
    num_mode = numerics.mode()
    exact_on = bool(wrf_exact.ENABLED)
    sdefs = shape_defines(unit_name, fn_name, shape) if shape else ()
    ckey = ("fn", unit_name, fn_name, defines, sdefs, fast, num_mode, exact_on, dev)
    fn = _KERNEL_CACHE.get(ckey)
    if fn is not None:
        return fn

    if unit_name == "lbc_nest":
        from woof.core import lbc_nest_units
        base_src = lbc_nest_units.unit_source()
    elif fast:
        from woof.core import dycore_fast
        base_src = dycore_fast.unit_source(unit_name)
    else:
        base_src = (
            kmod.module_source_int_defines(unit_name, defines)
            if defines else kmod.module_source(unit_name)
        )

    # Exact regex parameter replacement rules for every dt-dependent package kernel
    specs = {
        ("acoustic", "calc_coefs"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_uv"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_mu_th_msf"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_mu_th"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_mu_th_msf_fast"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_w_phi_msf"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dtau_slot,"),
             (r"\breal\s+dampmag\s*,", "int damp_slot,")],
            "real dtau = dt_buf[dtau_slot]; real dampmag = dt_buf[damp_slot];",
        ),
        ("acoustic", "advance_w_phi"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dtau_slot,"),
             (r"\breal\s+dampmag\s*,", "int damp_slot,")],
            "real dtau = dt_buf[dtau_slot]; real dampmag = dt_buf[damp_slot];",
        ),
        ("acoustic", "advance_w_phi_msf_fast"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dtau_slot,"),
             (r"\breal\s+dampmag\s*,", "int damp_slot,")],
            "real dtau = dt_buf[dtau_slot]; real dampmag = dt_buf[damp_slot];",
        ),
        ("acoustic", "advance_frame_phi_w_ring"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_specified_phi_w"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("acoustic", "advance_nested_phi_w"): (
            [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dtau = dt_buf[dt_slot];",
        ),
        ("dycore", "small_step_finish_column"): (
            [(r"\breal\s+hdiab_dt\s*,", "const real* __restrict__ dt_buf, int hdiab_slot,")],
            "real hdiab_dt = remove_hdiab ? dt_buf[hdiab_slot] : 0.0f;",
        ),
        ("diff6", "diff6"): (
            [(r"\breal\s+coef\s*,", "const real* __restrict__ dt_buf, int coef_slot,")],
            "real coef = dt_buf[coef_slot];",
        ),
        ("diff6_seam", "diff6_seam_u"): (
            [(r"\breal\s+coef\s*,", "const real* __restrict__ dt_buf, int coef_slot,")],
            "real coef = dt_buf[coef_slot];",
        ),
        ("diff6_seam", "diff6_seam_v"): (
            [(r"\breal\s+coef\s*,", "const real* __restrict__ dt_buf, int coef_slot,")],
            "real coef = dt_buf[coef_slot];",
        ),
        ("openbc", "w_damp"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("openbc", "w_cfl_stat"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("lbc_state", "state_specified_relaxation"): (
            [(r"\breal\s+dtbc\s*,", "const real* __restrict__ dt_buf, int dtbc_slot,")],
            "real dtbc = dt_buf[dtbc_slot];",
        ),
        ("lbc_nest", "state_specified_relaxation_one_pass"): (
            [(r"\breal\s+dtbc\s*,", "const real* __restrict__ dt_buf, int dtbc_slot,")],
            "real dtbc = dt_buf[dtbc_slot];",
        ),
        ("lbc_state", "install_mu_boundary"): (
            [(r"\breal\s+dtbc\s*,", "const real* __restrict__ dt_buf, int dtbc_slot,")],
            "real dtbc = dt_buf[dtbc_slot];",
        ),
        ("lbc_state", "finalize_state_field"): (
            [(r"\breal\s+dtbc\s*,", "const real* __restrict__ dt_buf, int dtbc_slot,")],
            "real dtbc = dt_buf[dtbc_slot];",
        ),
        ("pd_advection", "pd_fluxes"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_advection", "pd_renorm_apply"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_advection", "pd_scale_field"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_vertical_sl", "pd_vertical_sl"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_advection_fast", "pd_fluxes_fast"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_advection_fast", "pd_scale_phlow_2d"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("pd_advection_fast", "pd_apply_divlow_2d"): (
            [(r"\breal\s+dt\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt = dt_buf[dt_slot];",
        ),
        ("advection", "flux_div_scalar_shfl"): (
            [(r"\breal\s+dt_eff\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
            "real dt_eff = dt_buf[dt_slot];",
        ),
    }
    repls, inject = specs[(unit_name, fn_name)]
    extra = _extract_kernel_dtptr(base_src, fn_name, repls, inject)
    if sdefs:
        extra = specialize_source(unit_name, extra, sdefs, functions=(f"{fn_name}_dtptr",))
    mod = _compile_unit(unit_name, extra, defines=defines, fast=fast)
    fn = mod.get_function(f"{fn_name}_dtptr")
    _KERNEL_CACHE[ckey] = fn
    return fn


@lru_cache(maxsize=None)
def _pd_fold_dtptr_kernel(count: int):
    import cupy as cp
    names = [f"s{index}" for index in range(count)]
    body = "float dt = dt_buf[dt_slot];\nfloat q = q0;\n" + "".join(
        f"q = __fadd_rn(q, __fdiv_rn(__fmul_rn(dt, {name}), chm0));\n"
        for name in names) + "out = q;"
    return cp.ElementwiseKernel(
        "float32 q0, " + "".join(f"float32 {name}, " for name in names)
        + "float32 chm0, raw float32 dt_buf, int32 dt_slot",
        "float32 out", body, f"rk3g_pd_fold_sources_{count}",
    )


@lru_cache(maxsize=None)
def _update_scalar_dtptr_kernel(has_msf: bool, has_physics: bool, has_fixed: bool, clamp: bool):
    import cupy as cp
    from woof.core.moist import _NAN_PREAMBLE
    params = ["T q0", "T tend", "raw T c1h", "raw T c2h", "raw T mu0", "raw T mu"]
    body = [
        "const int lev = static_cast<int>(i) / ncol;",
        "const int col = static_cast<int>(i) % ncol;",
        "const T dt_eff = dt_buf[dt_slot];",
        "T t = tend;",
    ]
    if has_msf:
        params.append("raw T msft")
        body.append("t = __fmul_rn(t, msft[col]);")
    if has_physics:
        params.append("T physics")
        body.append("t = __fadd_rn(t, physics);")
    if has_fixed:
        params.append("T fixed")
        body.append("t = __fadd_rn(t, fixed);")
    params += ["raw T dt_buf", "int32 dt_slot", "int32 ncol"]
    body += [
        "const T chm0 = __fadd_rn(__fmul_rn(c1h[lev], mu0[col]), c2h[lev]);",
        "const T chm = __fadd_rn(__fmul_rn(c1h[lev], mu[col]), c2h[lev]);",
        "T v = __fmul_rn(chm0, q0);",
        "t = __fmul_rn(dt_eff, t);",
        "v = __fadd_rn(v, t);",
        "v = __fdiv_rn(v, chm);",
    ]
    if clamp:
        body.append("v = isnan(v) ? T(NAN) : T(max(v, T(0)));")
    body.append("q = v;")
    return cp.ElementwiseKernel(
        ", ".join(params), "T q", "\n".join(body),
        "rk3g_update_scalar_dtptr", preamble=_NAN_PREAMBLE,
        options=("-fmad=false",),
    )


# ---------------------------------------------------------------------------
# Eligibility, LBC inspection, tendency stabilization, pointer fingerprinting
# ---------------------------------------------------------------------------
def _rk3_graph_eligible(state, cfg, acoustic: bool, mass_flux_observer, mass_flux_accumulator) -> bool:
    import cupy as cp
    from woof.core import dycore, launch_observer, ad_seams
    from woof import numerics
    if dycore.WRF_EXACT or numerics.mode() == "strict" or not acoustic:
        return False
    if float(cfg.dt) < 0:
        # The graph's pointer kernels are the forward advection tier; a
        # backward step (the digital filter's) needs WRF's sign(1,time_step)
        # on the upwind dissipation, which the ordinary launchers select.
        return False
    if launch_observer.OBSERVER is not None or ad_seams.HANDLER is not None:
        return False
    if mass_flux_observer is not None or mass_flux_accumulator is not None:
        return False
    if cfg.obs_nudge_opt or cfg.m_opt:
        return False
    if cfg.km_opt in (2, 3, 5) or getattr(cfg, "tke_budget", False) or getattr(cfg, "ieva_opt", 0):
        return False
    if getattr(cfg, "tc_horizontal_length_m", 0.0):
        return False
    if dycore._wrf_cfl_bank("_WRF_CFL_DOMAIN_STEP").get(int(cfg.grid_id)) is not None:
        return False
    if getattr(cfg, "zadvect_implicit", 0):
        return False
    if {int(getattr(cfg, name, 1)) for name in ("moist_adv_opt", "scalar_adv_opt", "tracer_adv_opt")} - {0, 1}:
        # The graph's pointer kernels carry the unlimited and the positive-definite last stage, not the
        # monotonic one (2) nor WRF's WENO fluxes (3, 4, which also move theta).
        return False
    if cfg.rk_ord != 3 or not state.has_msf:
        return False
    if cfg.open_x or cfg.open_y:
        # Open radiative boundaries use explicit scalar dtau host ufuncs; keep eager
        if not (cfg.specified or cfg.nested):
            return False
    if getattr(state, "chem", None) is not None:
        return False
    if getattr(cfg, "do_avgflx_em", 0):
        return False
    if getattr(state, "_spectral_nudging_graph", None) is not None:
        return False
    if getattr(state, "_tslist_output", None) is not None:
        return False
    if getattr(state, "_trajectory", None) is not None and getattr(state._trajectory, "count", 0):
        return False
    if getattr(state, "_dfi_diagnostics", None) is not None:
        return False
    if getattr(cfg, "umove", 0.0) or getattr(cfg, "vmove", 0.0) or getattr(state, "_moving_frame_velocity", None):
        return False
    if getattr(cfg, "damp_opt", 0) == 3 and getattr(cfg, "upper_wind_limiter_form", "wrf_461") == "noaa_wrf39":
        return False
    if getattr(cfg, "relax_w", False) and not cfg.nested:
        pass  # handled cleanly via advance_frame_phi_w_ring_dtptr
    stream = cp.cuda.get_current_stream()
    if stream.ptr and stream.is_capturing():
        return False
    return True


def _lbc_step_info(state, cfg):
    """Inspect specified or nested LBCs; return exact dtbc_start/end and host Davies weights."""
    from woof.ingest import lateral_bc as lbc_mod

    if not (cfg.specified or cfg.nested):
        return True, ("none",), np.float32(0.0), np.float32(0.0), 0, None, None, None

    boundaries = getattr(state, "lateral_boundaries", None)
    resident = getattr(state, "_lateral_boundary_device", None)
    if boundaries is None or resident is None:
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    if getattr(cfg, "dfi_constant_bc", False):
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    timescale_s = lbc_mod.relax_timescale_seconds(cfg)

    if cfg.nested:
        if not resident.rolling or not resident.valid or resident.clock is None:
            return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None
        reload_tables = getattr(resident, "nested_reload", None)
        if reload_tables is not None:
            reload_tables(state)
        dev_iv = resident.intervals[0]
        dtbc_val = np.float32(resident.clock.dtbc_launch_fp32)
        lbc_dt = float(resident.clock.dt_fp32)
        width = int(dev_iv.fields["u"].west.value.shape[-1])
        if width > _MAX_LBC_WEIGHTS:
            return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None
        fcx, gcx = lbc_mod._weights(
            width, cfg.spec_zone, cfg.relax_zone, lbc_dt, 0.0,
            wrf_real=True, timescale_s=timescale_s,
        )
        lbc_key = ("nested", width, int(cfg.spec_zone), int(cfg.relax_zone))
        return True, lbc_key, dtbc_val, dtbc_val, width, fcx, gcx, dev_iv

    # Specified external LBCs
    if resident.rolling:
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None
    from woof.ingest.handover_numbers import closure_active
    if closure_active(cfg) and lbc_mod._ring_at_record_end(state, cfg):
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    t_start = float(state.elapsed_seconds if resident.clock is None else resident.clock.elapsed_seconds)
    t_end = t_start + float(cfg.dt)
    try:
        iv_start = boundaries.interval_at(t_start)
        iv_end = iv_start if resident.clock is not None else boundaries.interval_at(t_end)
    except Exception:
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    if iv_end is not iv_start:
        # Seam step crossing two intervals -> run eager
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    for bnd in iv_start.fields.values():
        for side in (bnd.west, bnd.east, bnd.south, bnd.north):
            if side.time_law is not None:
                return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None

    dev_iv = lbc_mod._held_resident_interval(state, cfg, iv_start)
    if resident.clock is None:
        dtbc_start = np.float32(t_start - float(iv_start.start_seconds))
        dtbc_end = np.float32(t_end - float(iv_start.start_seconds))
    else:
        dtbc_val = np.float32(resident.clock.dtbc_launch_fp32)
        dtbc_start = dtbc_val
        dtbc_end = dtbc_val

    from woof.ingest import lateral_outflow
    if lateral_outflow.active(state, cfg):
        # The outflow rule reads the step's start state: its tables are
        # evaluated here, before the graph, which then reads them at rest.
        dev_iv = lateral_outflow.serve_step(state, cfg)
        dtbc_start = dtbc_end = np.float32(0.0)

    lbc_dt = lbc_mod.lateral_boundary_clock_dt(cfg)
    width = int(dev_iv.fields["u"].west.value.shape[-1])
    if width > _MAX_LBC_WEIGHTS:
        return False, None, np.float32(0.0), np.float32(0.0), 0, None, None, None
    fcx, gcx = lbc_mod._weights(
        width, cfg.spec_zone, cfg.relax_zone, lbc_dt, cfg.spec_exp,
        wrf_real=False, timescale_s=timescale_s,
    )
    lbc_key = (
        "specified", id(iv_start), int(resident.external_reload_count),
        width, int(cfg.spec_zone), int(cfg.relax_zone),
        getattr(cfg, "qv_relaxation_mass", "standard"),
    )
    return True, lbc_key, dtbc_start, dtbc_end, width, fcx, gcx, dev_iv


def _stabilize_physics_tendencies(state, pt):
    """Copy all physics tendencies (including extra_scalars) into persistent rk3g_ scratch."""
    if pt is None:
        return None
    import cupy as cp
    from woof.core.physics import PhysicsTendencies

    out = {}
    for attr in ("ru", "rv", "rtheta", "rqv", "rqc", "rqr", "rqi", "rqs", "rw"):
        arr = getattr(pt, attr, None)
        if arr is None:
            out[attr] = None
        else:
            dst = state.scratch(arr.shape, f"rk3g_phy_{attr}")
            if arr.data.ptr != dst.data.ptr:
                cp.copyto(dst, arr)
            out[attr] = dst
    res = PhysicsTendencies(**out)
    extra = getattr(pt, "extra_scalars", None)
    if extra:
        stab_extra = {}
        for ename, earr in extra.items():
            if earr is None:
                stab_extra[ename] = None
            else:
                edst = state.scratch(earr.shape, f"rk3g_phy_ex_{ename}")
                if earr.data.ptr != edst.data.ptr:
                    cp.copyto(edst, earr)
                stab_extra[ename] = edst
        res.extra_scalars = stab_extra
    return res


def _get_joined_uv_dtptr_kernel(state):
    """Build/cache a dt_ptr variant of acoustic_fusion's joined ``acoustic_uv_substep``."""
    import cupy as cp
    from woof import numerics, wrf_exact
    from woof.core import acoustic_fusion as fusion

    dev = int(cp.cuda.Device().id)
    has_msf = bool(state.has_msf)
    ckey = ("joined_uv_dtptr", has_msf, numerics.mode(), bool(wrf_exact.ENABLED), dev)
    cached = _KERNEL_CACHE.get(ckey)
    if cached is not None:
        return cached

    source = fusion.acoustic_source()
    options = fusion._audit_options()
    unit, uv_names, _, _ = fusion.joined_unit(source, has_msf, False, False, options)
    extra = _extract_kernel_dtptr(
        unit,
        fusion.UV_ENTRY,
        [(r"\breal\s+dtau\s*,", "const real* __restrict__ dt_buf, int dt_slot,")],
        "real dtau = dt_buf[dt_slot];",
    )
    # Match acoustic_fusion._module verbatim: cp.RawModule with ("-std=c++17",) (CuPy appends -ftz=true).
    from woof.certify.kernel_manifest import record_module
    joined_src = unit + "\n" + extra
    mod = cp.RawModule(code=joined_src, options=("-std=c++17",), name_expressions=None)
    mod.compile()
    record_module("woof.core.rk3_graph:acoustic_joined_uv", source=joined_src, options=("-std=c++17",), module=mod)
    fn = mod.get_function(f"{fusion.UV_ENTRY}_dtptr")
    # Build output parameter name tuple with dtau replaced by (dt_buf, dt_slot)
    dtptr_names = []
    for nm in uv_names:
        if nm == "dtau":
            dtptr_names.extend(("dt_buf", "dt_slot"))
        else:
            dtptr_names.append(nm)
    res = (fn, tuple(dtptr_names), source, options)
    _KERNEL_CACHE[ckey] = res
    return res


def _operand_pointer_signature(state, pt, dev_iv) -> tuple:
    """Capture the exact device address (data.ptr) of EVERY array an RK3 graph can read/write."""
    import cupy as cp

    parts = []
    # 1. Every CuPy array attribute on state (prognostics, time-t, *_pp, *_t, coords, msf, species, etc.)
    for name, val in state.__dict__.items():
        if isinstance(val, cp.ndarray):
            parts.append((name, int(val.data.ptr), val.shape))

    # 2. Every scratch buffer on state._scratch
    scratch_pool = getattr(state, "_scratch", None)
    if isinstance(scratch_pool, dict):
        for slot, arr in scratch_pool.items():
            if isinstance(arr, cp.ndarray):
                parts.append((slot, int(arr.data.ptr), arr.shape))

    # 3. Every stabilized physics tendency (core + extra_scalars)
    if pt is not None:
        for attr in ("ru", "rv", "rtheta", "rqv", "rqc", "rqr", "rqi", "rqs", "rw"):
            arr = getattr(pt, attr, None)
            if isinstance(arr, cp.ndarray):
                parts.append((attr, int(arr.data.ptr), arr.shape))
        extra = getattr(pt, "extra_scalars", None)
        if extra:
            for ename, earr in extra.items():
                if isinstance(earr, cp.ndarray):
                    parts.append((ename, int(earr.data.ptr), earr.shape))

    # 4. Every side (west, east, south, north) of every field in the active LBC interval
    if dev_iv is not None:
        for fname, bnd in dev_iv.fields.items():
            for sname in ("west", "east", "south", "north"):
                side = getattr(bnd, sname)
                parts.append((
                    fname, sname,
                    int(side.value.data.ptr), int(side.tendency.data.ptr),
                ))

    return tuple(parts)


def _compute_step_scalars(cfg, stages, dtbc_start, dtbc_end, fcx, gcx):
    from woof.core import dycore, acoustic as ac_mod
    f32 = np.float32
    dt = f32(cfg.dt)
    rk0 = f32(stages[0][0] * stages[0][1])
    rk1 = f32(stages[1][0] * stages[1][1])
    rk2 = f32(stages[2][0] * stages[2][1])
    dtau0 = f32(stages[0][1])
    dtau1 = f32(stages[1][1])
    dtau2 = f32(stages[2][1])
    dm0 = f32(ac_mod.damp_magnitude(cfg, stages[0][1]))
    dm1 = f32(ac_mod.damp_magnitude(cfg, stages[1][1]))
    dm2 = f32(ac_mod.damp_magnitude(cfg, stages[2][1]))
    if cfg.diff_6th_opt > 0:
        f_dry = dycore._diff6_factor(cfg, "smag_ru")
        dt_dry = dycore._diff6_dt(cfg, "smag_ru")
        f_mst = dycore._diff6_factor(cfg, "smag_rqv")
        dt_mst = dycore._diff6_dt(cfg, "smag_rqv")
        c_dry = f32(f32(f_dry) * f32(0.015625) / (f32(2.0) * f32(dt_dry)))
        c_mst = f32(f32(f_mst) * f32(0.015625) / (f32(2.0) * f32(dt_mst)))
    else:
        c_dry = f32(0.0)
        c_mst = f32(0.0)
    hdiab_dt = rk2 if cfg.mp_physics != 0 else f32(0.0)

    fv = [f32(0.0)] * 16
    gv = [f32(0.0)] * 16
    if fcx is not None:
        for i in range(min(len(fcx), 16)):
            fv[i] = f32(fcx[i])
            gv[i] = f32(gcx[i])
    return (
        dt, rk0, rk1, rk2, dtau0, dtau1, dtau2, dm0, dm1, dm2,
        c_dry, c_mst, hdiab_dt, f32(dtbc_start), f32(dtbc_end), f32(0.0),
        *fv, *gv,
    )


# ---------------------------------------------------------------------------
# Leaf dt_ptr hooks (active ONLY while _CTX.active is True!)
# ---------------------------------------------------------------------------
def _install_dtptr_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    with _HOOKS_LOCK:
        if _HOOKS_INSTALLED:
            return
        _do_install_hooks()
        _HOOKS_INSTALLED = True


def _do_install_hooks() -> None:
    import cupy as cp
    from woof.core import dycore, acoustic as ac_mod, moist as moist_mod, dycore_fast
    from woof.ingest import lateral_bc as lbc_mod

    # 1. acoustic.prepare_acoustic_coefficients
    orig_prep_coefs = ac_mod.prepare_acoustic_coefficients

    def dtptr_prepare_acoustic_coefficients(state, cfg, dtau, cq=None):
        if not _CTX.active:
            return orig_prep_coefs(state, cfg, dtau, cq=cq)
        nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
        ac_mod.wphi_level_tier(nz)
        c2a = state.scratch((nz, ny, nx), "acoustic_c2a")
        a = state.scratch((nz + 1, ny, nx), "acoustic_a")
        alpha = state.scratch((nz + 1, ny, nx), "acoustic_alpha")
        gam = state.scratch((nz + 1, ny, nx), "acoustic_gamma")
        if cq is None:
            cq = ac_mod.prepare_moist_cq(state, cfg)
        cqu, cqv, cqw, use_cq = cq
        blocks = (ny * nx + ac_mod._THREADS - 1) // ac_mod._THREADS
        kern = _get_dtptr_kernel("acoustic", "calc_coefs")
        kern(
            (blocks,), (ac_mod._THREADS,),
            (state.p, state.alt, state.mup, c2a, a, alpha, gam,
             state.rdn, state.rdnw, state.c1h, state.c2h, state.c1f, state.c2f,
             state.mub2d, cqw, np.int32(use_cq),
             _CTX.dt_buf, np.int32(4 + _CTX.stage),
             np.float32(cfg.epssm), np.int32(cfg.top_lid),
             np.int32(nz), np.int32(ny), np.int32(nx)),
        )
        base = (c2a, a, alpha, gam)
        return base + cq if use_cq else base

    ac_mod.prepare_acoustic_coefficients = dtptr_prepare_acoustic_coefficients
    dycore.prepare_acoustic_coefficients = dtptr_prepare_acoustic_coefficients

    # 2. acoustic.prepare_acoustic_substep_launch (exact package kernels, incl. nested & FAST_ACOUSTIC!)
    orig_prep_sub = ac_mod.prepare_acoustic_substep_launch

    def dtptr_prepare_acoustic_substep_launch(
        state, cfg, dtau, coefficients, *, mudf=None, emdiv_args=None, sumflux=None
    ):
        if not _CTX.active:
            return orig_prep_sub(
                state, cfg, dtau, coefficients,
                mudf=mudf, emdiv_args=emdiv_args, sumflux=sumflux,
            )
        stage = _CTX.stage
        _CTX.stage = (stage + 1) % 3
        dtau_slot = np.int32(4 + stage)
        damp_slot = np.int32(7 + stage)
        dt_buf = _CTX.dt_buf

        nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
        ac_mod.wphi_level_tier(nz)
        mu_old = state.scratch((ny, nx), "acoustic_mu_pp_old")
        th_old = state.scratch((nz, ny, nx), "acoustic_th_pp_old")
        c2a, a, alpha, gam = coefficients[:4]
        cq = (state.p, state.p, state.p, False) if len(coefficients) == 4 else coefficients[4:]
        cqu, cqv, cqw, use_cq = cq
        mudf_arg = state.mup if mudf is None else mudf
        write_mudf = np.int32(mudf is not None)

        block = (ac_mod._THREADS,)
        uv_n = nz * (ny + 1) * (nx + 1)
        uv_grid = ((uv_n + ac_mod._THREADS - 1) // ac_mod._THREADS,)
        col_grid = ((ny * nx + ac_mod._THREADS - 1) // ac_mod._THREADS,)
        rdx = np.float32(1.0 / cfg.dx)
        rdy = np.float32(1.0 / cfg.dy)
        base3d = ac_mod._base3d(state)
        nz_arg, ny_arg, nx_arg = np.int32(nz), np.int32(ny), np.int32(nx)
        spec_zone = np.int32(ac_mod._spec_zone(cfg))
        mass_w_zone = np.int32(ac_mod._mass_w_boundary_zone(cfg))
        boundary_x = np.int32(ac_mod._boundary_x(cfg))
        boundary_y = np.int32(ac_mod._boundary_y(cfg))

        # Restore default-ON fused apply_emdiv + advance_uv (acoustic_uv_substep_dtptr)
        # when emdiv_args is provided; otherwise fall back cleanly to advance_uv_dtptr.
        uv_suffix = ((spec_zone, base3d, nz_arg, ny_arg, nx_arg)
                     + ac_mod._uv_emdiv_args(state, cfg, mudf))
        uv_prefix = (
            state.u_pp, state.v_pp, state.ru_t, state.rv_t,
            state.p_pp, state.p_pp_old, state.ph_pp, state.php, state.phb,
            state.alt, state.al_pp, state.pb,
            state.mup, state.mu_pp, state.mub2d,
            state.c1h, state.c2h, state.fnm, state.fnp, state.rdnw,
            cqu, cqv, np.int32(use_cq),
            state.cf1, state.cf2, state.cf3, np.int32(cfg.top_lid),
            rdx, rdy, dt_buf, dtau_slot,
        )
        uv_first = uv_prefix + (np.float32(0.0),) + uv_suffix
        uv_later = uv_prefix + (np.float32(cfg.smdiv),) + uv_suffix

        joined_uv = None
        if emdiv_args is not None:
            try:
                from woof.core import acoustic_fusion as fusion
                if fusion.ENABLED:
                    jfn, jnames, jsrc, jopts = _get_joined_uv_dtptr_kernel(state)
                    emdiv_params = fusion.parameter_names(jsrc, "apply_emdiv", jopts)
                    adv_params = fusion.parameter_names(jsrc, "advance_uv", jopts)
                    adv_dtptr_params = []
                    for nm in adv_params:
                        if nm == "dtau":
                            adv_dtptr_params.extend(("dt_buf", "dt_slot"))
                        else:
                            adv_dtptr_params.append(nm)
                    adv_dtptr_params = tuple(adv_dtptr_params)
                    emdiv_item = (emdiv_params, emdiv_args, {"spec_zone": "emdiv_spec_zone"})
                    joined_uv = (
                        jfn,
                        fusion.bind(jnames, emdiv_item, (adv_dtptr_params, uv_first, {})),
                        fusion.bind(jnames, emdiv_item, (adv_dtptr_params, uv_later, {})),
                    )
            except Exception:
                joined_uv = None
        if joined_uv is not None:
            uv_kern, uv_first_call, uv_later_call = joined_uv
        else:
            uv_kern = _get_dtptr_kernel("acoustic", "advance_uv")
            uv_first_call, uv_later_call = uv_first, uv_later

        # Fast acoustic opt-in vs stock column kernels (both using exact package kernels!)
        use_fast_ac = bool(dycore_fast.acoustic_enabled() and state.has_msf)
        wphi_defs = ac_mod.wphi_module_defines(nz)

        if use_fast_ac:
            rf_cache = state.scratch((ny, nx), "acoustic_dmdt_rf_cache")
            mu_kern = _get_dtptr_kernel("acoustic", "advance_mu_th_msf_fast")
            mu_grid = ((ny * nx + ac_mod._FAST_COLUMN_THREADS - 1) // ac_mod._FAST_COLUMN_THREADS,)
            mu_block = (ac_mod._FAST_COLUMN_THREADS,)
            mu_head = (
                state.u_pp, state.v_pp, state.u, state.v,
                state.mup, state.mu_pp, mu_old, state.rmu_t,
                mudf_arg, write_mudf,
                state.thp, state.thb, state.th_pp, th_old, state.rth_t,
                state.ww_pp, state.p_pp, state.p_pp_old,
                state.dnw, state.rdnw, state.fnm, state.fnp,
                state.c1h, state.c2h, state.mub2d,
                state.msft, state.msfu, state.msfv,
            )
            mu_tail = (
                rdx, rdy, dt_buf, dtau_slot, base3d, nz_arg, ny_arg, nx_arg,
                boundary_x, boundary_y, mass_w_zone,
            )
            mu_first = mu_head + (rf_cache, np.int32(1)) + mu_tail
            mu_later = mu_head + (rf_cache, np.int32(0)) + mu_tail
            w_kern = _get_dtptr_kernel("acoustic", "advance_w_phi_msf_fast")
            w_grid = mu_grid
            w_block = mu_block
        else:
            mu_kern = _get_dtptr_kernel("acoustic", "advance_mu_th_msf", shape=(nz, ny, nx))
            mu_grid = col_grid
            mu_block = block
            mu_args = (
                state.u_pp, state.v_pp, state.u, state.v,
                state.mup, state.mu_pp, mu_old, state.rmu_t,
                mudf_arg, write_mudf,
                state.thp, state.thb, state.th_pp, th_old, state.rth_t,
                state.ww_pp, state.p_pp, state.p_pp_old,
                state.dnw, state.rdnw, state.fnm, state.fnp,
                state.c1h, state.c2h, state.mub2d,
                state.msft, state.msfu, state.msfv,
                rdx, rdy, dt_buf, dtau_slot, base3d, nz_arg, ny_arg, nx_arg,
                boundary_x, boundary_y, mass_w_zone,
            )
            mu_first = mu_later = mu_args
            w_kern = _get_dtptr_kernel("acoustic", "advance_w_phi_msf", defines=wphi_defs, shape=(nz, ny, nx))
            w_threads = ac_mod._W_PHI_MSF_THREADS
            w_grid = ((ny * nx + w_threads - 1) // w_threads,)
            w_block = (w_threads,)

        w_args = (
            state.w_pp, state.ph_pp, state.rw_t, state.rph_t, state.ww_pp,
            state.mu_pp, mu_old, state.th_pp, th_old,
            state.thp, state.thb, state.php, state.phb, state.alt, c2a,
            a, alpha, gam, state.mup,
            state.u_pp, state.v_pp, state.w, state.ht,
            state.rdn, state.rdnw, state.fnm, state.fnp,
            state.c1h, state.c2h, state.c1f, state.c2f, state.mub2d,
            cqw, np.int32(use_cq), state.msft,
            state.p_pp, state.al_pp, state.cf1, state.cf2, state.cf3,
            rdx, rdy, dt_buf, dtau_slot, np.float32(cfg.epssm), damp_slot,
            np.float32(cfg.zdamp), boundary_x, boundary_y, mass_w_zone, base3d,
            np.int32(cfg.top_lid), nz_arg, ny_arg, nx_arg,
        )

        # Frame phi/w update for BOTH specified AND nested (exact mirror of acoustic.py!)
        frame_launch = None
        takes_table_w = ac_mod._frame_takes_table_w(cfg)
        if cfg.specified or takes_table_w:
            zone = int(cfg.spec_zone)
            if 0 < 2 * zone < min(ny, nx):
                fcount = 2 * zone * nx + (ny - 2 * zone) * 2 * zone
                fblk = ac_mod._FRAME_RING_BLOCK
                fgrid = ((fcount + fblk[0] - 1) // fblk[0],)
                fk = _get_dtptr_kernel("acoustic", "advance_frame_phi_w_ring", shape=(nz, ny, nx))
                fargs = (
                    state.ph_pp, state.w_pp, state.p_pp, state.al_pp, state.rph_t,
                    state.rw_t, state.th_pp, state.mup, state.mu_pp, state.mub2d,
                    state.rmu_t, state.php, state.thp, state.thb, state.alt, c2a,
                    state.rdnw, state.c1h, state.c2h, state.c1f, state.c2f,
                    dt_buf, dtau_slot, np.int32(zone), base3d,
                    np.int32(takes_table_w), nz_arg, ny_arg, nx_arg,
                )
                def frame_launch():
                    fk(fgrid, fblk, fargs)
            elif takes_table_w:
                fk = _get_dtptr_kernel("acoustic", "advance_nested_phi_w", shape=(nz, ny, nx))
                fargs = (
                    state.ph_pp, state.w_pp, state.p_pp, state.al_pp, state.rph_t,
                    state.rw_t, state.th_pp, state.mup, state.mu_pp, state.mub2d,
                    state.rmu_t, state.php, state.thp, state.thb, state.alt, c2a,
                    state.rdnw, state.c1h, state.c2h, state.c1f, state.c2f,
                    dt_buf, dtau_slot, np.int32(zone), base3d, nz_arg, ny_arg, nx_arg,
                )
                def frame_launch():
                    fk(col_grid, block, fargs)
            else:
                fk = _get_dtptr_kernel("acoustic", "advance_specified_phi_w")
                fargs = (
                    state.ph_pp, state.w_pp, state.p_pp, state.al_pp, state.rph_t,
                    state.th_pp, state.mup, state.mu_pp, state.mub2d, state.rmu_t,
                    state.php, state.thp, state.thb, state.alt, c2a, state.rdnw,
                    state.c1h, state.c2h, state.c1f, state.c2f,
                    dt_buf, dtau_slot, np.int32(zone), base3d, nz_arg, ny_arg, nx_arg,
                )
                def frame_launch():
                    fk(col_grid, block, fargs)

        def launch(*, first: bool = False) -> None:
            uv_kern(uv_grid, block, uv_first_call if first else uv_later_call)
            mu_kern(mu_grid, mu_block, mu_first if first else mu_later)
            w_kern(w_grid, w_block, w_args)
            if frame_launch is not None:
                frame_launch()

        launch.absorbs = frozenset(("emdiv",)) if joined_uv is not None else frozenset()
        launch.graph_operands = None
        return launch

    ac_mod.prepare_acoustic_substep_launch = dtptr_prepare_acoustic_substep_launch
    dycore.prepare_acoustic_substep_launch = dtptr_prepare_acoustic_substep_launch

    # 3. dycore._prepare_small_step_finish_launch (hdiab_dt from dt_buf[12])
    orig_prep_finish = dycore._prepare_small_step_finish_launch

    def dtptr_prepare_small_step_finish_launch(state, cfg, hdiab_dt: float = 0.0):
        if not _CTX.active or hdiab_dt == 0.0:
            return orig_prep_finish(state, cfg, hdiab_dt)
        nz, ny, nx = state.p.shape
        threads = 256
        block = (threads,)
        uv_n = nz * (ny + 1) * (nx + 1)
        uv_grid = ((uv_n + threads - 1) // threads,)
        col_grid = ((ny * nx + threads - 1) // threads,)
        uv_kern = dycore.get_kernel("dycore", "small_step_finish_uv")
        col_kern = _get_dtptr_kernel("dycore", "small_step_finish_column")
        uv_args = (
            state.u, state.v, state.u_pp, state.v_pp, state.mup, state.mu_pp,
            state.mub2d, state.c1h, state.c2h, state.msfu, state.msfv,
            np.int32(state.has_msf),
            np.int32(dycore._boundary_x(cfg)), np.int32(dycore._boundary_y(cfg)),
            np.int32(nz), np.int32(ny), np.int32(nx),
        )
        col_args = (
            state.w, state.thp, state.php, state.mup, state.w_pp, state.th_pp,
            state.ph_pp, state.mu_pp, state.mub2d, state.thb, state.c1h,
            state.c2h, state.c1f, state.c2f, state.msft, state.h_diabatic,
            _CTX.dt_buf, np.int32(12), np.int32(1),
            np.int32(state.has_msf), np.int32(state.thb.ndim == 3),
            np.int32(nz), np.int32(ny), np.int32(nx),
        )
        def launch() -> None:
            uv_kern(uv_grid, block, uv_args)
            col_kern(col_grid, block, col_args)
        return launch

    dycore._prepare_small_step_finish_launch = dtptr_prepare_small_step_finish_launch

    # 4. dycore.launch_diff6 & _launch_diff6_seam
    orig_ld6 = dycore.launch_diff6
    orig_ld6_seam = dycore._launch_diff6_seam

    def _coef_slot(coef_val: float) -> int:
        c = float(np.float32(coef_val))
        if abs(c - _CTX.dt_moist_coef) < abs(c - _CTX.dt_dry_coef):
            return 11
        return 10

    def dtptr_launch_diff6(f, tend, mut, c1, c2, factor, dt, opt, stagger="", *,
                           phb=None, msfu=None, msfv=None, slopeopt=0, thresh=0.10,
                           dx=0.0, dy=0.0, bnd_x=False, bnd_y=False, msft=None, seam_base=None):
        if not _CTX.active:
            return orig_ld6(
                f, tend, mut, c1, c2, factor, dt, opt, stagger=stagger,
                phb=phb, msfu=msfu, msfv=msfv, slopeopt=slopeopt, thresh=thresh,
                dx=dx, dy=dy, bnd_x=bnd_x, bnd_y=bnd_y, msft=msft, seam_base=seam_base,
            )
        nlev, nys, nxs = f.shape
        nx = nxs - 1 if stagger == "x" else nxs
        ny = nys - 1 if stagger == "y" else nys
        variant = 1 if stagger == "x" else (2 if stagger == "y" else 0)
        bounds = dycore.diff6_loop_bounds(nx, ny, nxs, nys, bnd_x, bnd_y)
        coef = np.float32(factor) * np.float32(0.015625) / (np.float32(2.0) * np.float32(dt))
        slot = np.int32(_coef_slot(coef))
        slope = int(slopeopt) >= 1 and phb is not None and phb.ndim == 3
        phb_arg = phb if slope else mut
        msfu_arg = msfu if msfu is not None else dycore._cached_unit_msf((ny, nx + 1))
        msfv_arg = msfv if msfv is not None else dycore._cached_unit_msf((ny + 1, nx))
        msft_arg = msft if msft is not None else dycore._cached_unit_msf((ny, nx))
        dzthr_x = (np.float32(thresh) * np.float32(9.81) * (np.float32(1.0) / np.float32(1.0 / dx))) if slope else np.float32(0)
        dzthr_y = (np.float32(thresh) * np.float32(9.81) * (np.float32(1.0) / np.float32(1.0 / dy))) if slope else np.float32(0)
        kern = _get_dtptr_kernel("diff6", "diff6")
        grid = ((nxs + dycore._TPB - 1) // dycore._TPB, nys, nlev)
        kern(
            grid, (dycore._TPB, 1, 1),
            (f, tend, mut, c1, c2, phb_arg, msfu_arg, msfv_arg, msft_arg,
             _CTX.dt_buf, slot, np.int32(opt), np.int32(1 if slope else 0),
             dzthr_x, dzthr_y,
             np.int32(nlev), np.int32(ny), np.int32(nys),
             np.int32(nx), np.int32(nxs), np.int32(variant),
             np.int32(1 if stagger == "z" else 0),
             *(np.int32(b) for b in bounds)),
        )
        if bnd_x and stagger == "x":
            dtptr_launch_diff6_seam(
                "diff6_seam_u", f, tend, mut, c1, c2, phb_arg,
                msfu_arg, msfv_arg, msft_arg, coef, opt, slope,
                dzthr_x, dzthr_y, nlev, ny, nx, bnd_y, base=seam_base,
            )
        if bnd_y and stagger == "y":
            dtptr_launch_diff6_seam(
                "diff6_seam_v", f, tend, mut, c1, c2, phb_arg,
                msfu_arg, msfv_arg, msft_arg, coef, opt, slope,
                dzthr_x, dzthr_y, nlev, ny, nx, bnd_x, base=seam_base,
            )

    def dtptr_launch_diff6_seam(name, f, tend, mut, c1, c2, phb_arg, msfu_arg,
                                msfv_arg, msft_arg, coef, opt, slope, dzthr_x, dzthr_y,
                                nlev, ny, nx, bnd_cross, base=None):
        if not _CTX.active:
            return orig_ld6_seam(
                name, f, tend, mut, c1, c2, phb_arg, msfu_arg,
                msfv_arg, msft_arg, coef, opt, slope, dzthr_x, dzthr_y,
                nlev, ny, nx, bnd_cross, base=base,
            )
        seam_u = name == "diff6_seam_u"
        n_along, n_cross = (nx, ny) if seam_u else (ny, nx)
        if n_along < 6:
            return
        h0, h1 = (3, n_cross - 4) if bnd_cross else (0, n_cross - 1)
        if h1 < h0:
            return
        kern = _get_dtptr_kernel("diff6_seam", name)
        slot = np.int32(_coef_slot(coef))
        span = h1 - h0 + 1
        kern(
            ((span + dycore._TPB - 1) // dycore._TPB, 1, nlev), (dycore._TPB, 1, 1),
            (f, tend, mut, c1, c2, phb_arg, msfu_arg, msfv_arg, msft_arg,
             _CTX.dt_buf, slot, np.int32(opt), np.int32(1 if slope else 0),
             dzthr_x, dzthr_y, np.int32(nlev), np.int32(ny), np.int32(nx),
             np.int32(h0), np.int32(h1), np.int32(1 if bnd_cross else 0)),
        )

    dycore.launch_diff6 = dtptr_launch_diff6
    dycore._launch_diff6_seam = dtptr_launch_diff6_seam

    # 5. dycore.apply_w_damping & record_wrf_vertical_cfl
    orig_wdamp = dycore.apply_w_damping
    orig_wcfl = dycore.record_wrf_vertical_cfl

    def dtptr_apply_w_damping(state, cfg, ww):
        if not _CTX.active or cfg.w_damping != 1:
            return orig_wdamp(state, cfg, ww)
        nz, ny, nx = state.p.shape
        n = (nz - 1) * ny * nx
        kern = _get_dtptr_kernel("openbc", "w_damp")
        kern(
            ((n + dycore._BC_THREADS - 1) // dycore._BC_THREADS,), (dycore._BC_THREADS,),
            (state.rw_t, ww, state.w, state.mup, state.mub2d,
             state.c1f, state.c2f, state.rdnw,
             _CTX.dt_buf, np.int32(0),
             np.float32(dycore.w_damp_onset(cfg)), np.float32(cfg.w_crit_cfl),
             np.int32(nz), np.int32(ny), np.int32(nx)),
        )

    def dtptr_record_wrf_vertical_cfl(state, cfg, ww):
        if not _CTX.active or _CTX.cfl_row is None:
            return orig_wcfl(state, cfg, ww)
        if _CTX.stage == 0:
            _CTX.cfl_row.fill(0)
        nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
        blocks = ((nz - 1) * ny * nx + dycore._BC_THREADS - 1) // dycore._BC_THREADS
        kern = _get_dtptr_kernel("openbc", "w_cfl_stat")
        kern(
            (blocks,), (dycore._BC_THREADS,),
            (ww, state.mup, state.mub2d, state.c1f, state.c2f, state.rdnw,
             state.u, state.v, state.msfu, state.msfv,
             _CTX.cfl_row, _CTX.dt_buf, np.int32(0),
             np.float32(1.0 / cfg.dx), np.float32(1.0 / cfg.dy),
             np.float32(dycore.w_damp_onset(cfg)),
             np.int32(nz), np.int32(ny), np.int32(nx)),
        )

    dycore.apply_w_damping = dtptr_apply_w_damping
    dycore.record_wrf_vertical_cfl = dtptr_record_wrf_vertical_cfl

    # 6. lateral_bc.py leaf CUDA launchers (using exact device dtbc + exact host-computed fcx/gcx!)
    orig_lbc_relax = lbc_mod._launch_state_relaxation
    orig_lbc_mu = lbc_mod._launch_mu_boundary_values
    orig_lbc_fin = lbc_mod._launch_finalize_field

    def dtptr_lbc_relax(state, field_name, tendency, boundary, *,
                        dtbc, dt, spec_zone, relax_zone, spec_exp,
                        apply_relax, weights, clear_specified, add_held,
                        divide_msf, source_field, source_mup, timescale_s=0.0):
        if not _CTX.active or _CTX.lbc_fcx is None:
            return orig_lbc_relax(
                state, field_name, tendency, boundary,
                dtbc=dtbc, dt=dt, spec_zone=spec_zone, relax_zone=relax_zone, spec_exp=spec_exp,
                apply_relax=apply_relax, weights=weights, clear_specified=clear_specified,
                add_held=add_held, divide_msf=divide_msf,
                source_field=source_field, source_mup=source_mup, timescale_s=timescale_s,
            )
        nz, ny, nx = tendency.shape
        width = boundary.west.value.shape[-1]
        active_width = lbc_mod._frame_rings(ny, nx, max(spec_zone, relax_zone))
        relax_sides = lbc_mod._relax_side_mask(getattr(state, "lateral_boundaries", None))
        frame_count = lbc_mod._perimeter_count(ny, nx, active_width)
        count = nz * frame_count
        sides = []
        for side in (boundary.west, boundary.east, boundary.south, boundary.north):
            sides.extend((side.value, side.tendency))
        target_name = {"theta": "thp", "phi": "php"}.get(field_name, field_name)
        source = getattr(state, target_name, None) if source_field is None else source_field
        scalar = state.thp if source is None else source
        u = source if field_name == "u" else state.u
        v = source if field_name == "v" else state.v
        w = source if field_name == "w" else state.w
        thp = source if field_name == "theta" else state.thp
        php = source if field_name == "phi" else state.php
        held = tendency if add_held is None else add_held
        mass_p = state.mup if source_mup is None else source_mup
        kind = {"u": 0, "v": 1, "theta": 2, "phi": 3, "mu": 4, "qv": 5, "w": 6}.get(field_name, 7)
        if int(clear_specified) == 2:
            kern = _get_dtptr_kernel("lbc_nest", "state_specified_relaxation_one_pass")
        else:
            kern = _get_dtptr_kernel("lbc_state", "state_specified_relaxation", shape=(nz, ny, nx))
        kern(
            ((count + lbc_mod._THREADS - 1) // lbc_mod._THREADS,), (lbc_mod._THREADS,),
            (tendency, held, state.mub2d, mass_p, u, v, w,
             thp, state.thb, php, scalar,
             state.c1h, state.c2h, state.c1f, state.c2f,
             state.msft, state.msfu, state.msfv,
             *sides, _CTX.lbc_fcx, _CTX.lbc_gcx,
             _CTX.dt_buf, np.int32(13),
             np.int32(width), np.int32(spec_zone), np.int32(relax_zone),
             np.int32(apply_relax), np.int32(clear_specified),
             np.int32(add_held is not None), np.int32(divide_msf),
             np.int32(state.has_msf), np.int32(state.thb.ndim == 3),
             np.int32(kind), np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(frame_count), np.int32(relax_sides)),
        )
        if int(clear_specified) == 2:
            lbc_mod._add_interior_zero(tendency, active_width)
            return
        lbc_mod._apply_legacy_held_interior(
            tendency, held, state.msft, active_width,
            divide_msf=divide_msf, add_held=(add_held is not None),
        )

    def dtptr_lbc_mu(state, boundary, dtbc, spec_zone):
        if not _CTX.active:
            return orig_lbc_mu(state, boundary, dtbc, spec_zone)
        ny, nx = state.mup.shape
        frame_count = lbc_mod._perimeter_count(ny, nx, spec_zone)
        old_frame = state.scratch((frame_count,), f"lbc_old_mup_frame_{spec_zone}")
        sides = []
        for side in (boundary.west, boundary.east, boundary.south, boundary.north):
            sides.extend((side.value, side.tendency))
        kern = _get_dtptr_kernel("lbc_state", "install_mu_boundary")
        kern(
            ((frame_count + lbc_mod._THREADS - 1) // lbc_mod._THREADS,), (lbc_mod._THREADS,),
            (state.mup, old_frame, *sides, _CTX.dt_buf, np.int32(14),
             np.int32(boundary.west.value.shape[-1]), np.int32(spec_zone),
             np.int32(ny), np.int32(nx), np.int32(frame_count)),
        )
        return old_frame

    def dtptr_lbc_fin(state, name, boundary, old_mup_frame, dtbc, spec_zone):
        if not _CTX.active:
            return orig_lbc_fin(state, name, boundary, old_mup_frame, dtbc, spec_zone)
        target_name = {"theta": "thp", "phi": "php"}.get(name, name)
        target = getattr(state, target_name)
        nz, ny, nx = target.shape
        count = nz * ny * nx
        sides = []
        for side in (boundary.west, boundary.east, boundary.south, boundary.north):
            sides.extend((side.value, side.tendency))
        kind = {"u": 0, "v": 1, "theta": 2, "phi": 3, "qv": 5, "w": 6}.get(name, 7)
        kern = _get_dtptr_kernel("lbc_state", "finalize_state_field")
        kern(
            ((count + lbc_mod._THREADS - 1) // lbc_mod._THREADS,), (lbc_mod._THREADS,),
            (target, old_mup_frame, state.mub2d, state.mup,
             state.thb, target, state.c1h, state.c2h, state.c1f, state.c2f,
             state.msft, state.msfu, state.msfv, *sides,
             _CTX.dt_buf, np.int32(14),
             np.int32(boundary.west.value.shape[-1]), np.int32(spec_zone),
             np.int32(state.has_msf), np.int32(state.thb.ndim == 3),
             np.int32(kind), np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(state.mup.shape[0]), np.int32(state.mup.shape[1])),
        )

    lbc_mod._launch_state_relaxation = dtptr_lbc_relax
    lbc_mod._launch_mu_boundary_values = dtptr_lbc_mu
    lbc_mod._launch_finalize_field = dtptr_lbc_fin

    # 7. moist.py leaf dt launchers (_pd_fold_sources, launch_pd_fluxes, launch_pd_renorm_apply, _update_scalar_in_place, fast advection)
    orig_pd_fold = moist_mod._pd_fold_sources
    orig_pd_fluxes = moist_mod.launch_pd_fluxes
    orig_pd_renorm = moist_mod.launch_pd_renorm_apply
    orig_upd_scalar = moist_mod._update_scalar_in_place
    orig_fast_pd = moist_mod._fast_pd_stage
    orig_fast_sc = moist_mod._fast_scalar_stage

    def _stage_rk_dt_slot() -> int:
        # _CTX.stage was already incremented at the end of prepare_acoustic_substep_launch:
        # stage 0 -> _CTX.stage == 1 -> rk_dt[0] (slot 1)
        # stage 1 -> _CTX.stage == 2 -> rk_dt[1] (slot 2)
        # stage 2 -> _CTX.stage == 0 -> rk_dt[2] (slot 3)
        return 3 if _CTX.stage == 0 else _CTX.stage

    def dtptr_pd_fold_sources(state, cfg, name, q0, chm0, dt_eff, physics_tendencies,
                              fixed_tendency=None, lbc_held=None):
        if not _CTX.active:
            return orig_pd_fold(
                state, cfg, name, q0, chm0, dt_eff, physics_tendencies,
                fixed_tendency=fixed_tendency, lbc_held=lbc_held,
            )
        physics = physics_tendencies.scalar_for(name) if physics_tendencies is not None else None
        if physics is None and fixed_tendency is None and lbc_held is None:
            return q0
        nz, ny, nx = q0.shape
        q0_eff = state.scratch((nz, ny, nx), "moist_pd_q0")
        sources = tuple(s for s in (fixed_tendency, physics, lbc_held) if s is not None)
        _pd_fold_dtptr_kernel(len(sources))(
            q0, *sources, chm0, _CTX.dt_buf, np.int32(_stage_rk_dt_slot()), q0_eff,
        )
        return q0_eff

    def dtptr_launch_pd_fluxes(q, q0, ru, rv, rw, mut, coord, dx, dy, dt,
                               fxl, fxc, fyl, fyc, fzl, fzc,
                               msft=None, has_msf=None,
                               open_x=False, open_y=False, vorder=3, horder=5, weno=False):
        if not _CTX.active:         # a recorded stage never asks for weno (_rk3_graph_eligible)
            return orig_pd_fluxes(
                q, q0, ru, rv, rw, mut, coord, dx, dy, dt,
                fxl, fxc, fyl, fyc, fzl, fzc,
                msft=msft, has_msf=has_msf, open_x=open_x, open_y=open_y,
                vorder=vorder, horder=horder, weno=weno,
            )
        nz, ny, nx = q.shape
        if has_msf is None:
            has_msf = msft is not None
        if msft is None:
            msft = dycore._cached_unit_msf((ny, nx))
        defs = () if horder == 5 else (("GPUWM_HORDER", int(horder)),)
        kern = _get_dtptr_kernel("pd_advection", "pd_fluxes", defines=defs)
        grid = ((nx + 1 + moist_mod._TPB - 1) // moist_mod._TPB, ny + 1, nz + 1)
        args = (
            q, q0, ru, rv, rw, moist_mod._mut2d(mut, ny, nx),
            coord.c1h, coord.c2h, coord.rdnw, coord.fnm, coord.fnp, msft,
            np.float32(dx), np.float32(dy), _CTX.dt_buf, np.int32(_stage_rk_dt_slot()),
            fxl, fxc, fyl, fyc, fzl, fzc,
            np.int32(nz), np.int32(ny), np.int32(nx), np.int32(has_msf),
            np.int32(open_x), np.int32(open_y), np.int32(vorder),
        )
        kern(grid, (moist_mod._TPB, 1, 1), args)
        if vorder == 5 and not getattr(coord, "stock_pd_vertical", False):
            _get_dtptr_kernel("pd_vertical_sl", "pd_vertical_sl")(
                grid, (moist_mod._TPB, 1, 1), args,
            )

    def dtptr_launch_pd_renorm_apply(q0, mu_old, fxl, fxc, fyl, fyc, fzl, fzc,
                                     tend, coord, dx, dy, dt,
                                     msft=None, has_msf=None, open_x=False, open_y=False):
        if not _CTX.active:
            return orig_pd_renorm(
                q0, mu_old, fxl, fxc, fyl, fyc, fzl, fzc,
                tend, coord, dx, dy, dt,
                msft=msft, has_msf=has_msf, open_x=open_x, open_y=open_y,
            )
        nz, ny, nx = q0.shape
        if has_msf is None:
            has_msf = msft is not None
        if msft is None:
            msft = dycore._cached_unit_msf((ny, nx))
        dt_slot = np.int32(_stage_rk_dt_slot())
        dx_inv = np.float32(1.0 / dx)
        dy_inv = np.float32(1.0 / dy)
        if hasattr(coord, "scratch") and dycore_fast.advection_enabled():
            sc = coord.scratch((nz, ny, nx), "pd_scale")
            block2 = (32, 8, 1)
            grid2 = ((nx + 31) // 32, (ny + 7) // 8, nz)
            _get_dtptr_kernel("pd_advection", "pd_scale_field")(
                grid2, block2,
                (q0, moist_mod._mut2d(mu_old, ny, nx),
                 fxl, fxc, fyl, fyc, fzl, fzc,
                 coord.c1h, coord.c2h, coord.rdnw, msft,
                 dx_inv, dy_inv, _CTX.dt_buf, dt_slot,
                 sc, np.int32(nz), np.int32(ny), np.int32(nx),
                 np.int32(has_msf), np.int32(open_x), np.int32(open_y)),
            )
            dycore.get_kernel("pd_advection", "pd_renorm_apply_scaled")(
                grid2, block2,
                (sc, fxl, fxc, fyl, fyc, fzl, fzc, coord.rdnw, msft,
                 dx_inv, dy_inv, tend, np.int32(nz), np.int32(ny), np.int32(nx),
                 np.int32(has_msf), np.int32(open_x), np.int32(open_y)),
            )
            return
        kern = _get_dtptr_kernel("pd_advection", "pd_renorm_apply")
        grid = ((nx + moist_mod._TPB - 1) // moist_mod._TPB, ny, nz)
        kern(
            grid, (moist_mod._TPB, 1, 1),
            (q0, moist_mod._mut2d(mu_old, ny, nx),
             fxl, fxc, fyl, fyc, fzl, fzc,
             coord.c1h, coord.c2h, coord.rdnw, msft,
             dx_inv, dy_inv, _CTX.dt_buf, dt_slot,
             tend, np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(has_msf), np.int32(open_x), np.int32(open_y)),
        )

    def dtptr_update_scalar_in_place(q, q0, tend, c1h, c2h, mu0, mu, dt_eff, *,
                                     msft=None, physics=None, fixed=None, clamp):
        if not _CTX.active:
            return orig_upd_scalar(
                q, q0, tend, c1h, c2h, mu0, mu, dt_eff,
                msft=msft, physics=physics, fixed=fixed, clamp=clamp,
            )
        kern = _update_scalar_dtptr_kernel(
            msft is not None, physics is not None, fixed is not None, clamp,
        )
        args = [q0, tend, c1h, c2h, mu0, mu]
        for opt in (msft, physics, fixed):
            if opt is not None:
                args.append(opt)
        args += [_CTX.dt_buf, np.int32(_stage_rk_dt_slot()), np.int32(mu.size), q]
        kern(*args)

    def dtptr_fast_pd_stage(state, cfg, name, q, q0_eff, ru, rv, ww, mu0, mu, dt_eff, bufs, *,
                            implicit, boundary_x, boundary_y, boundary_forced, weno=False):
        if not _CTX.active:
            return orig_fast_pd(
                state, cfg, name, q, q0_eff, ru, rv, ww, mu0, mu, dt_eff, bufs,
                implicit=implicit, boundary_x=boundary_x, boundary_y=boundary_y,
                boundary_forced=boundary_forced, weno=weno,
            )
        nz, ny, nx = q.shape
        if (implicit is not None or (name == "qv" and cfg.cu_physics == 16)
                or moist_mod.scalar_horizontal_order(cfg) != 5
                or (boundary_x and nx < moist_mod.FIFTH_ORDER_STENCIL_AXIS)
                or (boundary_y and ny < moist_mod.FIFTH_ORDER_STENCIL_AXIS)
                or not dycore_fast.advection_enabled()):
            return False
        fxl, fxc, fyl, fyc, fzl, fzc = bufs
        sc = state.scratch((nz, ny, nx), "pd_scale")
        divlow = state.scratch((nz, ny, nx), "pd_divlow")
        mut, mu_old = moist_mod._mut2d(mu, ny, nx), moist_mod._mut2d(mu0, ny, nx)
        vorder = moist_mod.vertical_orders(cfg)[0]
        dt_slot = np.int32(_stage_rk_dt_slot())
        flags = (np.int32(nz), np.int32(ny), np.int32(nx), np.int32(state.has_msf),
                 np.int32(boundary_x), np.int32(boundary_y))
        fluxes = (
            q, q0_eff, ru, rv, ww, mut, state.c1h, state.c2h, state.rdnw,
            state.fnm, state.fnp, state.msft,
            np.float32(cfg.dx), np.float32(cfg.dy), _CTX.dt_buf, dt_slot,
            fxl, fxc, fyl, fyc, fzl, fzc,
        ) + flags + (np.int32(vorder),)
        block = (32, 8, 1)
        _get_dtptr_kernel("pd_advection_fast", "pd_fluxes_fast", fast=True)(
            ((nx + 1 + 31) // 32, (ny + 1 + 7) // 8, nz + 1), block, fluxes,
        )
        if vorder == 5 and not getattr(state, "stock_pd_vertical", False):
            _get_dtptr_kernel("pd_vertical_sl", "pd_vertical_sl")(
                ((nx + 1 + moist_mod._TPB - 1) // moist_mod._TPB, ny + 1, nz + 1),
                (moist_mod._TPB, 1, 1), fluxes,
            )
        grid = ((nx + 31) // 32, (ny + 7) // 8, nz)
        dx_inv, dy_inv = np.float32(1.0 / cfg.dx), np.float32(1.0 / cfg.dy)
        _get_dtptr_kernel("pd_advection_fast", "pd_scale_phlow_2d", fast=True)(
            grid, block,
            (q0_eff, mu_old, fxl, fxc, fyl, fyc, fzl, fzc,
             state.c1h, state.c2h, state.rdnw, state.msft,
             dx_inv, dy_inv, _CTX.dt_buf, dt_slot, sc, divlow) + flags,
        )
        _get_dtptr_kernel("pd_advection_fast", "pd_apply_divlow_2d", fast=True)(
            grid, block,
            (q0_eff, mu_old, mut, sc, divlow, fxc, fyc, fzc,
             state.c1h, state.c2h, state.rdnw, state.msft,
             dx_inv, dy_inv, _CTX.dt_buf, dt_slot, q) + flags
            + (np.int32(cfg.spec_zone if boundary_forced else 0),),
        )
        return True

    def dtptr_fast_scalar_stage(state, cfg, name, q, q0, ru, rv, ww, mu0, mu, dt_eff, *,
                                final, implicit, held, recompute, boundary, export,
                                physics_tendencies, fixed_tendencies):
        if not _CTX.active:
            return orig_fast_sc(
                state, cfg, name, q, q0, ru, rv, ww, mu0, mu, dt_eff,
                final=final, implicit=implicit, held=held, recompute=recompute,
                boundary=boundary, export=export,
                physics_tendencies=physics_tendencies, fixed_tendencies=fixed_tendencies,
            )
        from woof.core import advection as adv_mod
        nz, ny, nx = q.shape
        if (final or implicit is not None or name == "qv" or held is not None
                or recompute or cfg.nested or not boundary or export
                or moist_mod.scalar_horizontal_order(cfg) != 5
                or moist_mod.vertical_orders(cfg)[0] not in adv_mod.VERTICAL_ADV_ORDERS
                or nx < moist_mod.FIFTH_ORDER_STENCIL_AXIS
                or ny < moist_mod.FIFTH_ORDER_STENCIL_AXIS
                or not dycore_fast.advection_enabled()):
            return False
        out = state.scratch((nz, ny, nx), "moist_rq_t")
        phys = physics_tendencies.scalar_for(name) if physics_tendencies is not None else None
        fix = fixed_tendencies.get(name) if fixed_tendencies is not None else None
        dummy = q0
        msf = state.msft
        kern = _get_dtptr_kernel(
            "advection", "flux_div_scalar_shfl", defines=adv_mod._RECIPROCAL_TIER
        )
        kern(
            ((nx + 31) // 32, (ny + 7) // 8, nz), (32, 8, 1),
            (q, ru, rv, ww, out, dummy,
             dummy if phys is None else phys, dummy if fix is None else fix,
             state.rdnw, state.fnm, state.fnp, state.c1h, state.c2h,
             mu0, mu, msf,
             np.float32(1.0 / cfg.dx), np.float32(1.0 / cfg.dy),
             _CTX.dt_buf, np.int32(_stage_rk_dt_slot()),
             np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(state.has_msf), np.int32(moist_mod.vertical_orders(cfg)[0]),
             np.int32(1), np.int32(phys is not None), np.int32(fix is not None)),
        )
        q[...] = out
        return True

    moist_mod._pd_fold_sources = dtptr_pd_fold_sources
    moist_mod.launch_pd_fluxes = dtptr_launch_pd_fluxes
    moist_mod.launch_pd_renorm_apply = dtptr_launch_pd_renorm_apply
    moist_mod._update_scalar_in_place = dtptr_update_scalar_in_place
    moist_mod._fast_pd_stage = dtptr_fast_pd_stage
    moist_mod._fast_scalar_stage = dtptr_fast_scalar_stage


# ---------------------------------------------------------------------------
# Entry point called from dycore.step()
# ---------------------------------------------------------------------------
def run_rk3_core(
    state,
    cfg,
    physics_tendencies,
    *,
    acoustic: bool,
    mass_flux_observer,
    mass_flux_accumulator,
    run_eager_rk3,
) -> bool:
    """Execute the RK3 dynamics core via pointer-verified CUDA graph capture/replay.

    Returns True if the RK3 core was executed (captured, replayed, or warmed);
    returns False if ineligible so the caller runs its ordinary eager path.
    """
    import cupy as cp
    from woof.core import dycore, dycore_fast
    from woof.ingest import lateral_bc as lbc_mod

    if not _rk3_graph_eligible(state, cfg, acoustic, mass_flux_observer, mass_flux_accumulator):
        _STATS["fallbacks"] += 1
        return False

    lbc_ok, lbc_key, dtbc_start, dtbc_end, lbc_width, fcx, gcx, dev_iv = _lbc_step_info(state, cfg)
    if not lbc_ok:
        _STATS["fallbacks"] += 1
        return False

    _install_dtptr_hooks()

    stages = dycore._rk_acoustic_stages(cfg)
    nsubs = tuple(int(ns) for ns, _ in stages)
    stabilized_pt = _stabilize_physics_tendencies(state, physics_tendencies)

    cfl_enabled = bool(dycore._wrf_cfl_recording_enabled())
    struct_key = (
        cfg.nx, cfg.ny, cfg.nz, nsubs, cfg.diff_opt, cfg.km_opt,
        cfg.diff_6th_opt, cfg.damp_opt, cfg.specified, cfg.nested,
        cfg.moist_mix6_off, cfg.rain_mix6_off,
        cfg.w_damping, cfg.mp_physics, cfg.use_theta_m,
        lbc_key, cfl_enabled, lbc_mod.fused_relaxation_enabled(),
        dycore_fast.acoustic_enabled(), dycore_fast.advection_enabled(),
        dycore_fast.deformation_enabled(), dycore_fast.slow_enabled(),
        tuple(sorted(k for k in (getattr(stabilized_pt, "extra_scalars", None) or {})))
        if stabilized_pt is not None else (),
        tuple(
            attr for attr in ("ru", "rv", "rtheta", "rqv", "rqc", "rqr", "rqi", "rqs", "rw")
            if stabilized_pt is not None and getattr(stabilized_pt, attr, None) is not None
        ),
    )

    cache = _GRAPHS.get(state)
    if cache is None:
        cache = {}
        _GRAPHS[state] = cache

    entry = cache.get(struct_key)
    scalars = _compute_step_scalars(cfg, stages, dtbc_start, dtbc_end, fcx, gcx)
    set_k = _get_helper_kernel()
    cur_stream = cp.cuda.get_current_stream()

    # Phase 0: First sighting -> run 1 eager step on the normal pool so every
    # persistent state._scratch slot and kernel module initializes cleanly.
    if entry is None:
        run_eager_rk3(stabilized_pt)
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        dt_buf = cp.zeros((16,), dtype=cp.float32)
        lbc_fcx = cp.zeros((_MAX_LBC_WEIGHTS,), dtype=cp.float32)
        lbc_gcx = cp.zeros((_MAX_LBC_WEIGHTS,), dtype=cp.float32)
        cfl_row = (
            cp.zeros((dycore._WRF_CFL_WORDS,), dtype=cp.uint32)
            if cfl_enabled else None
        )
        cache[struct_key] = {
            "phase": 1,
            "graph": None,
            "private_pool": cp.cuda.MemoryPool(),
            "dt_buf": dt_buf,
            "lbc_fcx": lbc_fcx,
            "lbc_gcx": lbc_gcx,
            "lbc_width": lbc_width,
            "cfl_row": cfl_row,
            "ptr_sig": None,
        }
        return True

    ptr_sig = _operand_pointer_signature(state, stabilized_pt, dev_iv)

    # Phase 3: Steady-state pointer-verified replay!
    if entry["phase"] == 3 and entry["graph"] is not None:
        if ptr_sig == entry["ptr_sig"]:
            set_k(
                (1,), (1,),
                (entry["dt_buf"], entry["lbc_fcx"], entry["lbc_gcx"],
                 np.int32(entry["lbc_width"]), *scalars),
            )
            entry["graph"].launch(cur_stream)
            if entry["cfl_row"] is not None:
                _commit_cfl_row(cfg, entry["cfl_row"])
            _STATS["replays"] += 1
            return True
        # Pointer changed (e.g. after checkpoint, LBC reload, or pool resize) -> re-warm & re-capture!
        _STATS["pointer_invalidations"] += 1
        entry["graph"] = None
        entry["private_pool"] = cp.cuda.MemoryPool()
        entry["phase"] = 1
        entry["ptr_sig"] = None

    # Pre-load dt_buf and lbc_fcx/gcx for Phase 1 (private-pool warmup) or Phase 2 (capture)
    if entry["lbc_width"] > 0:
        lbc_mod.prepare_lateral_boundary_graph(state, cfg)
    set_k(
        (1,), (1,),
        (entry["dt_buf"], entry["lbc_fcx"], entry["lbc_gcx"],
         np.int32(entry["lbc_width"]), *scalars),
    )

    # Phase 1: Warm dt_ptr kernels AND pre-populate entry["private_pool"] with every
    # temporary allocation size used inside _run_rk3_body, while advancing the model legitimately.
    if entry["phase"] == 1 or ptr_sig != entry["ptr_sig"]:
        orig_alloc = cp.cuda.get_allocator()
        _CTX.active = True
        _CTX.dt_buf = entry["dt_buf"]
        _CTX.lbc_fcx = entry["lbc_fcx"] if entry["lbc_width"] > 0 else None
        _CTX.lbc_gcx = entry["lbc_gcx"] if entry["lbc_width"] > 0 else None
        _CTX.stage = 0
        _CTX.dt_dry_coef = float(scalars[10])
        _CTX.dt_moist_coef = float(scalars[11])
        _CTX.cfl_row = entry["cfl_row"]
        try:
            cp.cuda.set_allocator(entry["private_pool"].malloc)
            run_eager_rk3(stabilized_pt)
        finally:
            cp.cuda.set_allocator(orig_alloc)
            _CTX.active = False
            _CTX.dt_buf = None
            _CTX.lbc_fcx = None
            _CTX.lbc_gcx = None
            _CTX.stage = 0
            _CTX.cfl_row = None
        if entry["cfl_row"] is not None:
            _commit_cfl_row(cfg, entry["cfl_row"])
        entry["ptr_sig"] = _operand_pointer_signature(state, stabilized_pt, dev_iv)
        entry["phase"] = 2
        return True

    # Phase 2: Capture on a dedicated non-blocking stream using the pre-warmed private_pool!
    cur_stream.synchronize()
    cap_stream = cp.cuda.Stream(non_blocking=True)
    orig_alloc = cp.cuda.get_allocator()
    _CTX.active = True
    _CTX.dt_buf = entry["dt_buf"]
    _CTX.lbc_fcx = entry["lbc_fcx"] if entry["lbc_width"] > 0 else None
    _CTX.lbc_gcx = entry["lbc_gcx"] if entry["lbc_width"] > 0 else None
    _CTX.stage = 0
    _CTX.dt_dry_coef = float(scalars[10])
    _CTX.dt_moist_coef = float(scalars[11])
    _CTX.cfl_row = entry["cfl_row"]
    graph = None
    try:
        cp.cuda.set_allocator(entry["private_pool"].malloc)
        with cap_stream:
            cap_stream.begin_capture()
            try:
                run_eager_rk3(stabilized_pt)
            finally:
                graph = cap_stream.end_capture()
    except Exception:
        # Clean fallback if CUDA refuses capture on an unexpected configuration
        graph = None
    finally:
        cp.cuda.set_allocator(orig_alloc)
        _CTX.active = False
        _CTX.dt_buf = None
        _CTX.lbc_fcx = None
        _CTX.lbc_gcx = None
        _CTX.stage = 0
        _CTX.cfl_row = None

    if graph is None:
        _STATS["fallbacks"] += 1
        entry["phase"] = 1
        run_eager_rk3(stabilized_pt)
        return True

    entry["graph"] = graph
    entry["ptr_sig"] = _operand_pointer_signature(state, stabilized_pt, dev_iv)
    entry["phase"] = 3
    _STATS["captures"] += 1
    graph.launch(cur_stream)
    if entry["cfl_row"] is not None:
        _commit_cfl_row(cfg, entry["cfl_row"])
    _STATS["replays"] += 1
    return True


def _commit_cfl_row(cfg, cfl_row) -> None:
    from woof.core import dycore
    gid = int(cfg.grid_id)
    cbuf = dycore._wrf_cfl_buffer(cfg)
    ccalls = dycore._wrf_cfl_bank("_WRF_CFL_CALLS").get(gid, 0)
    cbuf[(ccalls // 3) % dycore._WRF_CFL_SLOTS][...] = cfl_row
    dycore._wrf_cfl_bank("_WRF_CFL_CALLS")[gid] = ccalls + 3
