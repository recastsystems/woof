"""RunConfig ``satmedmf_precision = "single"``: the CCPP SA-TKE-EDMF column in binary32.

Experimental and opt-in; it changes the forecast's values.  The default,
``"double"``, runs the pinned binary64 column (``kernels/satmedmf.cu``), the
only column strict numerics runs.  The developer word
``WOOF_SATMEDMF_FAST_FLOAT=1`` selects ``"single"`` when the run named
nothing; strict numerics ignores the word and refuses a run that names
``"single"``.

In this mode, a source transform of the exact same headers (no second
copy of the physics) narrows ``satmedmf_common.cuh``, ``satmedmf_column.cuh``,
and ``satmedmf.cu`` to binary32:
  * ``double`` -> ``float`` across the column state, workspace, and fpvs table;
  * ``sm_add/sub/mul/div`` use native CUDA float arithmetic (FMA allowed);
  * ``sm_exp/sm_log/sm_pow/sm_sqrt`` use CUDA binary32 intrinsics
    (``__expf``, ``__logf``, ``exp2f(y * __log2f(x))`` for positive bases,
    ``sqrtf``), matching ``woof.core.tempo_fast``;
  * the workspace halves in size (4 bytes/slot vs 8 bytes/slot) while keeping
    the warp-coalesced ``SM_TILE=32`` layout and fused zero-copy FP32 driver.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from woof.core.device_cache import cuda_cache
from woof.core.kernels import _KDIR

_FLOAT_LIT = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:"
    r"0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+"
    r"|\d+\.\d*(?:[eE][+-]?\d+)?"
    r"|\.\d+(?:[eE][+-]?\d+)?"
    r"|\d+[eE][+-]?\d+"
    r")"
    r"(?![A-Za-z0-9_fFlL])"
)

_FAST_COMMON = """// Fast numerics (gpuwm.core.satmedmf_fast): binary32 + CUDA intrinsics.
#pragma once
__device__ __forceinline__ float sm_add(float a, float b) { return a + b; }
__device__ __forceinline__ float sm_sub(float a, float b) { return a - b; }
__device__ __forceinline__ float sm_mul(float a, float b) { return a * b; }
__device__ __forceinline__ float sm_div(float a, float b) { return a / b; }
template<class T> __device__ __forceinline__ T sm_max(T a, T b) { return (a > b || a != a) ? a : b; }
template<class T> __device__ __forceinline__ T sm_min(T a, T b) { return (a < b || a != a) ? a : b; }
__device__ __forceinline__ float sm_abs(float a) { return fabsf(a); }
__device__ __forceinline__ float sm_sqrt(float a) { return sqrtf(a); }
__device__ __forceinline__ float sm_exp(float a) { return __expf(a); }
__device__ __forceinline__ float sm_log(float a) { return __logf(a); }
__device__ __noinline__ float sm_pow_slow(float x, float y) { return powf(x, y); }
__device__ __forceinline__ float sm_pow(float x, float y) {
    return x > 0.0f ? exp2f(y * __log2f(x)) : sm_pow_slow(x, y);
}
template<class T> __device__ __forceinline__ T sm_powi(T x, int m) {
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    T y = (n & 1u) ? x : (T)1;
    while (n >>= 1) { x = sm_mul(x, x); if (n & 1u) y = sm_mul(y, x); }
    return m < 0 ? sm_div((T)1, y) : y;
}
constexpr float sm_g     = (float)gfs_physcons::con_g;
constexpr float sm_rd    = (float)gfs_physcons::con_rd;
constexpr float sm_cp    = (float)gfs_physcons::con_cp;
constexpr float sm_rv    = (float)gfs_physcons::con_rv;
constexpr float sm_hvap  = (float)gfs_physcons::con_hvap;
constexpr float sm_hfus  = (float)gfs_physcons::con_hfus;
constexpr float sm_eps   = (float)gfs_physcons::con_eps;
constexpr float sm_epsm1 = (float)gfs_physcons::con_epsm1;
constexpr float sm_fvirt = (float)gfs_physcons::con_fvirt;
__device__ __forceinline__ float sm_fpvs(float t, const float* table) {
    float xj = sm_min(sm_max(-8999.0f + 50.0f * t, 1.0f), 7501.0f);
    int jx = (int)sm_min(xj, 7500.0f);
    return table[jx - 1] + (xj - (float)jx) * (table[jx] - table[jx - 1]);
}
#ifndef SM_TILE
#define SM_TILE 32
#endif
template<class T> __device__ __forceinline__ T& sm_at(T* p, int j) {
    return *(T*)((float*)p + (long long)j * SM_TILE);
}
struct SMWorkspace {
    float* base; const float* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(float* p, const float* t, int n) : base(p), table(t), capacity(n) {}
    template<class T> __device__ T* alloc(int n) {
        T* p = (T*)(base + (long long)offset * SM_TILE);
        offset += n;
        if (offset > highwater) highwater = offset;
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ ~SMFrame() { ws.offset = mark; }
};
template<class T> struct SMScalar {
    T v;
    __device__ __forceinline__ SMScalar() : v() {}
    __device__ __forceinline__ T& operator()(int) { return v; }
    __device__ __forceinline__ const T& operator()(int) const { return v; }
};
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ __forceinline__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i) const { return sm_at(p, i - l1); }
    __device__ __forceinline__ T& operator()(int i, int j) const { return sm_at(p, (i - l1) + n1 * (j - l2)); }
    __device__ __forceinline__ T& operator()(int i, int j, int k) const { return sm_at(p, (i - l1) + n1 * ((j - l2) + n2 * (k - l3))); }
};
__device__ __forceinline__ int sm_i(float x) { return (int)x; }
__device__ __forceinline__ int sm_k(int i) { return i; }
"""


#: RunConfig ``satmedmf_precision`` values.
PRECISIONS = ("double", "single")


def use_fast_float(precision=None) -> bool:
    """True when this call runs the binary32 column (see the module docstring)."""
    from woof.numerics import is_strict
    named = precision is not None and precision != "double"
    if precision is None or precision == "double":
        precision = ("single" if os.environ.get("WOOF_SATMEDMF_FAST_FLOAT", "0") == "1"
                     else "double")
    if precision not in PRECISIONS:
        raise ValueError(f"satmedmf_precision must be one of {list(PRECISIONS)}, got {precision!r}")
    if precision == "double":
        return False
    if is_strict():
        if named:
            raise ValueError(
                "satmedmf_precision = 'single' is a fast-numerics option; strict "
                "numerics runs the binary64 SA-TKE-EDMF column it proves")
        return False
    return True


def _narrow_source(text: str) -> str:
    # Convert double type / casts to float and unsuffixed float literals to f-suffixed.
    out = re.sub(r"\bdouble\b", "float", text)
    out = _FLOAT_LIT.sub(lambda m: m.group(0) + "f", out)
    # Fix any double->float artifacts in comments or pragmas? None needed;
    # keep __double2float_rn or double-specific intrinsics clean if any existed.
    out = out.replace("double2float_rn", "float")
    return out


_SCALAR_VIEW_RE = re.compile(
    r"SMView<(\w+)>\s+(\w+)\(ws\.alloc<\1>\(\(im\)\*\(1\)\*\(1\)\),\s*im,\s*1,\s*1,\s*1,\s*1,\s*1\);"
)


def _promote_im1_scalars(column_src: str) -> str:
    """Promote non-escaping im=1 scalar SMViews to 1-register C++ SMScalar locals (0 B diff)."""
    candidates = _SCALAR_VIEW_RE.findall(column_src)
    body_without_decl = _SCALAR_VIEW_RE.sub("", column_src)
    promotable: set[str] = set()
    for _ty, nm in candidates:
        # Promote only when every reference to `nm` outside its declaration is `nm(...)`
        # (never passed by pointer/reference or via `.p` to a callee).
        non_call = re.findall(rf"\b{re.escape(nm)}\b(?!\s*\()", body_without_decl)
        if not non_call:
            promotable.add(nm)
    if not promotable:
        return column_src

    def _sub(m: re.Match) -> str:
        ty, nm = m.group(1), m.group(2)
        if nm in promotable:
            return f"SMScalar<{ty}> {nm};"
        return m.group(0)

    out = _SCALAR_VIEW_RE.sub(_sub, column_src)
    # Mark internal device helpers static __forceinline__ so im=1 constant-propagates cleanly.
    out = out.replace("__device__ void sm_", "static __device__ __forceinline__ void sm_")
    return out


#: RunConfig.satmedmf_options -> (column header, prefix) of the binary32 source.
_OPTION_SOURCES = {"hr4": ("satmedmf_column.cuh", ""),
                   "gfs_v17": ("satmedmf_column_gfsv17.cuh", "#define SM_GFS_V17 1")}

#: gfs_v17's binary32 column calls CUDA's accurate binary32 exp/log/pow and compiles without
#: --use_fast_math.  Measured on 3,306 real 120 km columns (2 captures): with the intrinsics the
#: largest u-tendency error was 4.6 % of the field's largest value, 100 times GFS's own 32-bit
#: build (CCPP_32BIT) against its 64-bit build; the hr4 build keeps the intrinsics unchanged.
_ACCURATE_LIBM = {"gfs_v17"}
_ACCURATE_MATH = (
    ("__device__ __forceinline__ float sm_exp(float a) { return __expf(a); }",
     "__device__ __forceinline__ float sm_exp(float a) { return expf(a); }"),
    ("__device__ __forceinline__ float sm_log(float a) { return __logf(a); }",
     "__device__ __forceinline__ float sm_log(float a) { return logf(a); }"),
    ("    return x > 0.0f ? exp2f(y * __log2f(x)) : sm_pow_slow(x, y);",
     "    return powf(x, y);"),
)


def _common(options: str) -> str:
    text = _FAST_COMMON
    if options in _ACCURATE_LIBM:
        for old, new in _ACCURATE_MATH:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
    return text


def kernel_source(options: str = "hr4") -> str:
    if options not in _OPTION_SOURCES:
        raise ValueError(f"satmedmf_options must be one of {sorted(_OPTION_SOURCES)}, got {options!r}")
    header, option_prefix = _OPTION_SOURCES[options]
    physcons = (_KDIR / "gfs_physcons.cuh").read_text(encoding="utf-8")
    column = _narrow_source((_KDIR / header).read_text(encoding="utf-8"))
    if os.environ.get("WOOF_SATMEDMF_SCALAR_PROMOTE", "0").strip() == "1":
        column = _promote_im1_scalars(column)
    # Only keep satmedmf_column_physics_f32 and helpers from satmedmf.cu (avoid fpvs_table glibc dep)
    cu = (_KDIR / "satmedmf.cu").read_text(encoding="utf-8")
    # Strip the table/exner kernels if they use glibc_exp/pow, or replace with fast intrinsics
    idx = cu.index('extern "C" __global__ void satmedmf_column_physics_f32(')
    # Keep only the satmedmf_column_physics_f32 kernel (stop before trailing #endif of outer #ifdef GPUWM_SATMEDMF_HOST)
    tail = cu[idx:]
    # Strip any standalone preprocessor lines (#endif / #ifndef GPUWM_SATMEDMF_HOST) that belong to outer host guard
    lines = []
    depth = 0
    for line in tail.splitlines():
        s = line.strip()
        if s.startswith("#if"):
            depth += 1
            lines.append(line)
        elif s.startswith("#endif"):
            if depth > 0:
                depth -= 1
                lines.append(line)
            else:
                break
        else:
            lines.append(line)
    raw_entry = "\n".join(lines)
    # Narrow the entry body except keep the 12-line dry-air mixing ratio recovery in double to avoid FP32 cancellation
    marker = "  double old_qv = sm_at(q1, j);"
    assert marker in raw_entry, "recovery marker not found"
    head_part, rec_part = raw_entry.split(marker, 1)
    # Keep rec_part in double precision (cast sm_at float -> double, dt float -> double)
    rec_part_f64 = (marker + rec_part).replace("double dt", "double dt").replace("dt *", "(double)dt *").replace("/ dt;", "/ (double)dt;")
    physics_entry = _narrow_source(head_part) + rec_part_f64
    # Replace glibc_pow/glibc_exp in physics_entry if any
    physics_entry = physics_entry.replace("glibc_pow(", "sm_pow(").replace("glibc_exp(", "sm_exp(")
    # In satmedmf_column_physics_f32, replace (float)(float) casts cleanly (already valid C++)
    return "\n".join(((option_prefix,) if option_prefix else ()) + (
        "#define GPUWM_SATMEDMF_FAST_F32 1",
        physcons,
        _common(options),
        column,
        physics_entry,
    ))


@cuda_cache(maxsize=None, ready=True)
def _fast_module(options: str = "hr4"):
    import cupy as cp
    src = kernel_source(options)
    maxr = os.environ.get("WOOF_SATMEDMF_MAXRREG", "128")
    opts = ("-std=c++17",) + (() if options in _ACCURATE_LIBM else ("--use_fast_math",)) \
        + ((f"--maxrregcount={maxr}",) if maxr and maxr != "0" else ())
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    from woof.certify.kernel_manifest import record_module
    key = "woof.core.satmedmf_fast:satmedmf_column_physics_f32" + ("" if options == "hr4" else f"[{options}]")
    record_module(key, source=src, options=opts, module=mod)
    return mod


@cuda_cache(maxsize=None, ready=True)
def _table_f32():
    import cupy as cp
    from woof.core.satmedmf import _table
    return cp.ascontiguousarray(_table().astype(cp.float32))


def get_fast_physics_kernel(options: str = "hr4"):
    return (_fast_module() if options == "hr4" else _fast_module(options)).get_function("satmedmf_column_physics_f32")
