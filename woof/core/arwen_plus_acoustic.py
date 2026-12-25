"""WOOF-ArWen+'s acoustic step and the binary32 math of the longwave and of HAILCAST (``ARWEN_PLUS=1``).

Experimental, opt-in, off by default.  Three things:

* acoustic.cu compiled with a wider register budget for ``advance_mu_th_msf`` and its constants and damping sine in
  binary32 (the arithmetic text is the unit's own);
* the mean mass fluxes of a stage copied, summed and finished inside the substeps' own launches instead of two more;
* the legacy RRTMG longwave's ``rlw_log``/``rlw_exp``/``rlw_pow`` and HAILCAST's math library in binary32.

Each rewritten source is the engine's own file with the named text replaced; text that moved is a refusal.
"""
from __future__ import annotations

import re
import threading

import cupy as cp
import numpy as np

from woof.core import arwen_plus

ACOUSTIC = "ARWEN_PLUS_ACOUSTIC"
RADIATION = "ARWEN_PLUS_RADIATION"

_CACHE_LOCK = threading.Lock()
_MOD_CACHE: dict = {}


def enabled(cfg=None) -> bool:
    return arwen_plus.on(ACOUSTIC, cfg)


def float_math() -> bool:
    """Whether the longwave and HAILCAST take their binary32 math library."""
    return arwen_plus.on(RADIATION)


def _kernel(unit: str, source, name: str):
    key = (unit, int(cp.cuda.Device().id))
    with _CACHE_LOCK:
        module = _MOD_CACHE.get(key)
        if module is None:
            text = source()
            module = cp.RawModule(code=text, options=("-std=c++17",))
            module.compile()
            from woof.certify.kernel_manifest import record_module
            record_module(f"woof.core.arwen_plus_acoustic:{unit}", source=text, options=("-std=c++17",), module=module)
            _MOD_CACHE[key] = module
    return module.get_function(name)


# ---------------------------------------------------------------------------
# acoustic.cu
# ---------------------------------------------------------------------------

def acoustic_source() -> str:
    """acoustic.cu with ``advance_mu_th_msf`` at two blocks a multiprocessor (its registers spilled at four) and
    its bare constants and the Rayleigh profile's sine in binary32."""
    from woof.core.kernels import module_source
    source, found = re.subn(
        r"__launch_bounds__\(\s*256\s*,\s*4\s*\)(\s*#endif\s*\n\s*void\s+advance_mu_th_msf\b)",
        r"__launch_bounds__(256, 2)\1", module_source("acoustic"), count=1)
    if found != 1:
        raise RuntimeError("WOOF-ArWen+: the launch bounds of advance_mu_th_msf in kernels/acoustic.cu moved")
    return re.sub(r"\bsinf\s*\(", "__sinf(", _promote_fp64_literals_to_f32(source))


def get_acoustic_kernel(name: str):
    return _kernel("acoustic", acoustic_source, name)


# ---------------------------------------------------------------------------
# The mean mass fluxes
# ---------------------------------------------------------------------------

_SUMFLUX = r"""
// The mean mass fluxes four words at a time.
static __device__ __forceinline__ void vec4_copy(
    float* __restrict__ dst, const float* __restrict__ src, size_t base, size_t n) {
    if (base + 3 < n) {
        reinterpret_cast<float4*>(dst)[base >> 2] = reinterpret_cast<const float4*>(src)[base >> 2];
    } else {
        for (size_t i = base; i < n && i < base + 4; ++i) dst[i] = src[i];
    }
}

static __device__ __forceinline__ void vec4_accum(
    float* __restrict__ dst, const float* __restrict__ src, size_t base, size_t n) {
    if (base + 3 < n) {
        float4 a = reinterpret_cast<float4*>(dst)[base >> 2];
        float4 b = reinterpret_cast<const float4*>(src)[base >> 2];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        reinterpret_cast<float4*>(dst)[base >> 2] = a;
    } else {
        for (size_t i = base; i < n && i < base + 4; ++i) dst[i] += src[i];
    }
}

static __device__ __forceinline__ void vec4_single_finish(
    float* __restrict__ dst, const float* __restrict__ pp, const float* __restrict__ ref,
    size_t base, size_t n) {
    if (base + 3 < n) {
        float4 a = reinterpret_cast<const float4*>(pp)[base >> 2];
        float4 r = reinterpret_cast<const float4*>(ref)[base >> 2];
        a.x += r.x; a.y += r.y; a.z += r.z; a.w += r.w;
        reinterpret_cast<float4*>(dst)[base >> 2] = a;
    } else {
        for (size_t i = base; i < n && i < base + 4; ++i) dst[i] = pp[i] + ref[i];
    }
}

static __device__ __forceinline__ void vec4_accum_finish(
    float* __restrict__ dst, const float* __restrict__ pp, const float* __restrict__ ref,
    float inv_nsub, size_t base, size_t n) {
    if (base + 3 < n) {
        float4 a = reinterpret_cast<float4*>(dst)[base >> 2];
        float4 b = reinterpret_cast<const float4*>(pp)[base >> 2];
        float4 r = reinterpret_cast<const float4*>(ref)[base >> 2];
        a.x = (a.x + b.x) * inv_nsub + r.x;
        a.y = (a.y + b.y) * inv_nsub + r.y;
        a.z = (a.z + b.z) * inv_nsub + r.z;
        a.w = (a.w + b.w) * inv_nsub + r.w;
        reinterpret_cast<float4*>(dst)[base >> 2] = a;
    } else {
        for (size_t i = base; i < n && i < base + 4; ++i)
            dst[i] = (dst[i] + pp[i]) * inv_nsub + ref[i];
    }
}

extern "C" __global__
void copy_sumflux_vec4(
    float* __restrict__ ru_m, float* __restrict__ rv_m, float* __restrict__ ww_m,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp, const float* __restrict__ ww_pp,
    size_t nu, size_t nv, size_t nw, size_t nmax)
{
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (base >= nmax) return;
    if (base < nu) vec4_copy(ru_m, u_pp, base, nu);
    if (base < nv) vec4_copy(rv_m, v_pp, base, nv);
    if (base < nw) vec4_copy(ww_m, ww_pp, base, nw);
}

extern "C" __global__
void accumulate_sumflux_vec4(
    float* __restrict__ ru_m, float* __restrict__ rv_m, float* __restrict__ ww_m,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp, const float* __restrict__ ww_pp,
    size_t nu, size_t nv, size_t nw, size_t nmax)
{
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (base >= nmax) return;
    if (base < nu) vec4_accum(ru_m, u_pp, base, nu);
    if (base < nv) vec4_accum(rv_m, v_pp, base, nv);
    if (base < nw) vec4_accum(ww_m, ww_pp, base, nw);
}

extern "C" __global__
void single_finish_sumflux_vec4(
    float* __restrict__ ru_m, float* __restrict__ rv_m, float* __restrict__ ww_m,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp, const float* __restrict__ ww_pp,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ ww,
    size_t nu, size_t nv, size_t nw, size_t nmax)
{
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (base >= nmax) return;
    if (base < nu) vec4_single_finish(ru_m, u_pp, ru, base, nu);
    if (base < nv) vec4_single_finish(rv_m, v_pp, rv, base, nv);
    if (base < nw) vec4_single_finish(ww_m, ww_pp, ww, base, nw);
}

extern "C" __global__
void accum_finish_sumflux_vec4(
    float* __restrict__ ru_m, float* __restrict__ rv_m, float* __restrict__ ww_m,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp, const float* __restrict__ ww_pp,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ ww,
    float inv_nsub, size_t nu, size_t nv, size_t nw, size_t nmax)
{
    size_t base = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (base >= nmax) return;
    if (base < nu) vec4_accum_finish(ru_m, u_pp, ru, inv_nsub, base, nu);
    if (base < nv) vec4_accum_finish(rv_m, v_pp, rv, inv_nsub, base, nv);
    if (base < nw) vec4_accum_finish(ww_m, ww_pp, ww, inv_nsub, base, nw);
}
"""


def get_sumflux_kernel(name: str):
    return _kernel("sumflux", lambda: _SUMFLUX, name)


def prepare_fused_sumflux_stage(targets: tuple, sources: tuple, ref_sources: tuple, nsub: int, *,
                                finish: bool = True):
    """``launch()`` once after each of the stage's ``nsub`` substeps, in order (the stage's acoustic loop and its
    graph capture both call it so): the first copies, the middle ones add, the last adds, averages and puts the
    stage's reference flux back, so no separate zero or finish launch is needed.  ``finish=False`` leaves the
    averaging to the caller: the stage fluxes are still to change."""
    sizes = tuple(np.uint64(a.size) for a in targets)
    nmax = max(int(s) for s in sizes)
    n_vec = (nmax + 3) // 4
    grid = ((n_vec + 255) // 256,)
    block = (256,)
    if nsub == 1 and finish:
        k_single = get_sumflux_kernel("single_finish_sumflux_vec4")
        a_single = (*targets, *sources, *ref_sources, *sizes, np.uint64(nmax))

        def launch_stage() -> None:
            k_single(grid, block, a_single)

        launch_stage.graph_operands = (k_single, grid, block, *a_single)
        return launch_stage

    k_copy = get_sumflux_kernel("copy_sumflux_vec4")
    k_accum = get_sumflux_kernel("accumulate_sumflux_vec4")
    k_afin = get_sumflux_kernel("accum_finish_sumflux_vec4")
    inv_nsub = np.float32(1.0 / float(nsub))
    a_copy = (*targets, *sources, *sizes, np.uint64(nmax))
    a_afin = (*targets, *sources, *ref_sources, inv_nsub, *sizes, np.uint64(nmax))

    calls = [0]

    def launch_stage() -> None:
        sub_idx = calls[0] % nsub
        calls[0] += 1
        if sub_idx == 0:
            k_copy(grid, block, a_copy)
        elif finish and sub_idx == nsub - 1:
            k_afin(grid, block, a_afin)
        else:
            k_accum(grid, block, a_copy)

    launch_stage.graph_operands = (k_copy, k_accum, k_afin, grid, block, *a_copy, *a_afin)
    return launch_stage


# ---------------------------------------------------------------------------
# Binary32 math for HAILCAST and the longwave
# ---------------------------------------------------------------------------

def _promote_fp64_literals_to_f32(src: str) -> str:
    """Suffix bare floating-point literals (not already f/F/l/L) with 'f'
    outside comments and preprocessor lines."""
    out_lines = []
    # Match floating literals like 1.e-6, .0005, 3.14159, 64., 1e-5
    float_lit = re.compile(
        r"(?<![A-Za-z0-9_])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fFlLuU0-9A-Za-z_])"
    )
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("//") or stripped.startswith("#"):
            out_lines.append(line)
            continue
        code_part, sep, comment_part = line.partition("//")
        code_part = float_lit.sub(r"\1f", code_part)
        out_lines.append(code_part + sep + comment_part)
    return "\n".join(out_lines) + "\n"


def hail_f32_source() -> str:
    """hail.cu with its working precision and math library in binary32.  The shared overloads before
    ``struct HailColumn`` are left as they are: they hold both precisions."""
    from woof.core.kernels import module_source
    src = module_source("hail")
    split_idx = src.find("struct HailColumn")
    if split_idx < 0:
        raise RuntimeError("WOOF-ArWen+: struct HailColumn of kernels/hail.cu moved")
    preamble, body = src[:split_idx], src[split_idx:]
    # Sentinels outside binary32's range
    body = body.replace("1.e300", "1.e30f").replace("1.e-300", "1.e-30f").replace("1.e-13", "1.e-6f")
    # Convert double type declarations and double math calls to FP32
    body = re.sub(r"\bdouble\b", "float", body)
    for fn in ("exp", "log", "log10", "lgamma", "cbrt", "pow", "fabs", "fmax", "fmin", "sqrt", "floor", "ceil"):
        body = re.sub(r"\b" + fn + r"\s*\(", fn + "f(", body)
    body = _promote_fp64_literals_to_f32(body)
    # The fall angle is small, so the sine needs no binary64 range reduction.
    body = re.sub(r"\blake_sin\s*\(", "__sinf(", body)
    body = re.sub(r"\bsinf\s*\(", "__sinf(", body)
    return preamble + body


def get_hail_f32_kernel(name: str):
    return _kernel("hail", hail_f32_source, name)


_RRTMG_LW_F32_BLOCK = r"""
// ArWen+: rlw_log, rlw_exp and rlw_pow in binary32
__device__ __forceinline__ float rlw_log(float x)
{
    return logf(x);
}
__device__ __forceinline__ float rlw_exp(float x)
{
    return expf(x);
}
__device__ __forceinline__ float rlw_pow(float x, float y)
{
    return powf(x, y);
}
"""


def scrub_rrtmg_lw_f64(source: str) -> str:
    """rrtmg_lw.cu with ``rlw_log``, ``rlw_exp`` and ``rlw_pow`` (binary64 tables) as logf, expf and powf."""
    start_marker = "__device__ const double RLW_LOGF_INVC[16]"
    s_idx = source.find(start_marker)
    pow_idx = source.find("__device__ float rlw_pow(", s_idx)
    brace_open = source.find("{", pow_idx)
    if min(s_idx, pow_idx, brace_open) < 0:
        raise RuntimeError("WOOF-ArWen+: the longwave's math library in kernels/rrtmg_lw.cu moved")
    depth = 0
    e_idx = -1
    for i in range(brace_open, len(source)):
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                e_idx = i + 1
                break
    out = source[:s_idx] + _RRTMG_LW_F32_BLOCK + source[e_idx:]
    # Remove unused FP64 macro definitions if present
    out = re.sub(r"#define\s+RLW_D(?:AD|SU|MU)\([^\n]+\n", "", out)
    return out
