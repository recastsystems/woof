"""Opt-in pure-FP32 zero-copy fast forward kernels for GFS v17 physics (WOOF_GFS_V17_FAST_FORWARD=1).

Companion module ONLY: leaves every strict/pinned source file in ``woof/core/`` and
``woof/core/kernels/`` completely untouched (preserving 100% adjoint PINS.json and OFF-mode
byte-identity with fa1cc4dea9).

Activated ONLY when ``numerics != "strict"`` AND ``WOOF_GFS_V17_FP32_POOL=1`` AND
``WOOF_GFS_V17_FAST_FORWARD=1`` (OFF by default).

Design invariants:
  * ZERO binary64 (`.f64`) instructions on compute capability 12.0 class GPUs (1:64 FP64)
  * NO ``--use_fast_math`` (keeps IEEE-754 binary32 ``expf/logf/powf/sqrtf`` matching GFS CCPP_32BIT)
  * Dekker ``df32`` (error-free FP32 ``__fadd_rn``/``__fmaf_rn`` double-float, ~3.5e-15 precision, 0 .f64!)
    for tridiagonal diffusion solves & convective CAPE/closure/trigger invariants
  * ZERO per-step heap allocations, ZERO float64<->float32 copies, ZERO host syncs (CUDA-Graph-safe)
  * Land-column compaction for Noah-MP (~28.4% active) & sea-ice compaction for sfc_sice (~4.7% active)
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from woof.core.device_cache import cuda_cache

_KDIR = Path(__file__).resolve().parent / "kernels"

# ===================================================================================================
# 0. Dekker df32 (pure FP32 double-float, __align__(8), ~48-bit mantissa, 0 .f64 instructions!)
# ===================================================================================================
_DF32_CUH = r"""
#ifndef GPUWM_DF32_CUH
#define GPUWM_DF32_CUH
struct __align__(8) df32 {
    float hi, lo;
    __device__ __forceinline__ df32() : hi(0.0f), lo(0.0f) {}
    __device__ __forceinline__ df32(float x) : hi(x), lo(0.0f) {}
    __device__ __forceinline__ df32(int x) : hi((float)x), lo(0.0f) {}
    __device__ __forceinline__ df32(float h, float l) : hi(h), lo(l) {}
    __device__ __forceinline__ operator float() const { return __fadd_rn(hi, lo); }
    __device__ __forceinline__ explicit operator int() const { return (int)__fadd_rn(hi, lo); }
};
__device__ __forceinline__ df32 df_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float v = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return df32(s, e);
}
__device__ __forceinline__ df32 df_qts(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return df32(s, e);
}
__device__ __forceinline__ df32 df_two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return df32(p, e);
}
__device__ __forceinline__ df32 operator+(df32 a) { return a; }
__device__ __forceinline__ df32 operator-(df32 a) { return df32(-a.hi, -a.lo); }
__device__ __forceinline__ df32 operator+(df32 a, df32 b) {
    df32 s = df_two_sum(a.hi, b.hi);
    return df_qts(s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ df32 operator-(df32 a, df32 b) {
    df32 s = df_two_sum(a.hi, -b.hi);
    return df_qts(s.hi, __fadd_rn(s.lo, __fsub_rn(a.lo, b.lo)));
}
__device__ __forceinline__ df32 operator*(df32 a, df32 b) {
    df32 p = df_two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df_qts(p.hi, p.lo);
}
__device__ __forceinline__ df32 operator/(df32 a, df32 b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    df32 r = a - b * df32(q1);
    float q2 = __fdiv_rn(r.hi, b.hi);
    return df_qts(q1, q2);
}
__device__ __forceinline__ df32& operator+=(df32& a, df32 b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, df32 b) { a = a - b; return a; }
__device__ __forceinline__ df32& operator*=(df32& a, df32 b) { a = a * b; return a; }
__device__ __forceinline__ df32& operator/=(df32& a, df32 b) { a = a / b; return a; }
__device__ __forceinline__ bool operator<(df32 a, df32 b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }
__device__ __forceinline__ bool operator>(df32 a, df32 b) { return b < a; }
__device__ __forceinline__ bool operator<=(df32 a, df32 b) { return !(b < a); }
__device__ __forceinline__ bool operator>=(df32 a, df32 b) { return !(a < b); }
__device__ __forceinline__ bool operator==(df32 a, df32 b) { return a.hi == b.hi && a.lo == b.lo; }
__device__ __forceinline__ bool operator!=(df32 a, df32 b) { return !(a == b); }
__device__ __forceinline__ df32 operator+(df32 a, float b) { return a + df32(b); }
__device__ __forceinline__ df32 operator+(float a, df32 b) { return df32(a) + b; }
__device__ __forceinline__ df32 operator-(df32 a, float b) { return a - df32(b); }
__device__ __forceinline__ df32 operator-(float a, df32 b) { return df32(a) - b; }
__device__ __forceinline__ df32 operator*(df32 a, float b) { return a * df32(b); }
__device__ __forceinline__ df32 operator*(float a, df32 b) { return df32(a) * b; }
__device__ __forceinline__ df32 operator/(df32 a, float b) { return a / df32(b); }
__device__ __forceinline__ df32 operator/(float a, df32 b) { return df32(a) / b; }
__device__ __forceinline__ bool operator<(df32 a, float b) { return a < df32(b); }
__device__ __forceinline__ bool operator<(float a, df32 b) { return df32(a) < b; }
__device__ __forceinline__ bool operator>(df32 a, float b) { return a > df32(b); }
__device__ __forceinline__ bool operator>(float a, df32 b) { return df32(a) > b; }
__device__ __forceinline__ bool operator<=(df32 a, float b) { return a <= df32(b); }
__device__ __forceinline__ bool operator<=(float a, df32 b) { return df32(a) <= b; }
__device__ __forceinline__ bool operator>=(df32 a, float b) { return a >= df32(b); }
__device__ __forceinline__ bool operator>=(float a, df32 b) { return df32(a) >= b; }
__device__ __forceinline__ bool operator==(df32 a, float b) { return a == df32(b); }
__device__ __forceinline__ bool operator!=(df32 a, float b) { return a != df32(b); }
__device__ __forceinline__ df32 operator+(df32 a, int b) { return a + df32(b); }
__device__ __forceinline__ df32 operator+(int a, df32 b) { return df32(a) + b; }
__device__ __forceinline__ df32 operator-(df32 a, int b) { return a - df32(b); }
__device__ __forceinline__ df32 operator-(int a, df32 b) { return df32(a) - b; }
__device__ __forceinline__ df32 operator*(df32 a, int b) { return a * df32(b); }
__device__ __forceinline__ df32 operator*(int a, df32 b) { return df32(a) * b; }
__device__ __forceinline__ df32 operator/(df32 a, int b) { return a / df32(b); }
__device__ __forceinline__ df32 operator/(int a, df32 b) { return df32(a) / b; }
__device__ __forceinline__ df32 df_fabs(df32 a) { return (a.hi < 0.0f) ? -a : a; }
__device__ __forceinline__ df32 df_sqrt(df32 a) {
    if (a.hi <= 0.0f) return df32(0.0f);
    float x = __fsqrt_rn(a.hi);
    df32 r = a - df_two_prod(x, x);
    return df_qts(x, __fdiv_rn(r.hi, __fmul_rn(2.0f, x)));
}
__device__ __forceinline__ df32 df_exp_fast(df32 x) {
    float e = expf(x.hi);
    return df32(e, e * x.lo);
}
__device__ __forceinline__ df32 df_log_fast(df32 a) {
    if (a.hi <= 0.0f) return df32(logf(a.hi));
    float y = logf(a.hi);
    return df32(y, __fdiv_rn(a.lo, a.hi));
}
__device__ __forceinline__ df32 df_pow_fast(df32 x, df32 y) {
    if (y.hi == 0.0f && y.lo == 0.0f) return df32(1.0f);
    if (x.hi == 0.0f && x.lo == 0.0f) return df32(0.0f);
    return df32(powf(x.hi, y.hi));
}
__device__ __forceinline__ df32 df_max(df32 a, df32 b) { return (b > a || a.hi != a.hi) ? b : a; }
__device__ __forceinline__ df32 df_min(df32 a, df32 b) { return (b < a || a.hi != a.hi) ? b : a; }
#endif
"""

_F32_PTR_CUH = r"""
struct F32Ref {
    float* p;
    __device__ __forceinline__ F32Ref(float* ptr) : p(ptr) {}
    __device__ __forceinline__ operator df32() const { return df32(*p); }
    __device__ __forceinline__ operator float() const { return *p; }
    __device__ __forceinline__ F32Ref& operator=(df32 v) { *p = (float)v; return *this; }
    __device__ __forceinline__ F32Ref& operator=(float v) { *p = v; return *this; }
    __device__ __forceinline__ F32Ref& operator=(int v) { *p = (float)v; return *this; }
    __device__ __forceinline__ F32Ref& operator=(const F32Ref& o) { *p = *o.p; return *this; }
};
struct F32Ptr {
    float* p;
    __device__ __forceinline__ F32Ptr() : p(nullptr) {}
    __device__ __forceinline__ F32Ptr(float* ptr) : p(ptr) {}
    __device__ __forceinline__ F32Ref operator[](long long idx) const { return F32Ref(p + idx); }
    __device__ __forceinline__ bool operator!=(decltype(nullptr)) const { return p != nullptr; }
    __device__ __forceinline__ bool operator==(decltype(nullptr)) const { return p == nullptr; }
};
__device__ __forceinline__ df32 operator+(F32Ref a, df32 b) { return (df32)a + b; }
__device__ __forceinline__ df32 operator+(df32 a, F32Ref b) { return a + (df32)b; }
__device__ __forceinline__ df32 operator+(F32Ref a, F32Ref b) { return (df32)a + (df32)b; }
__device__ __forceinline__ df32 operator-(F32Ref a, df32 b) { return (df32)a - b; }
__device__ __forceinline__ df32 operator-(df32 a, F32Ref b) { return a - (df32)b; }
__device__ __forceinline__ df32 operator-(F32Ref a, F32Ref b) { return (df32)a - (df32)b; }
__device__ __forceinline__ df32 operator-(F32Ref a) { return -(df32)a; }
__device__ __forceinline__ df32 operator*(F32Ref a, df32 b) { return (df32)a * b; }
__device__ __forceinline__ df32 operator*(df32 a, F32Ref b) { return a * (df32)b; }
__device__ __forceinline__ df32 operator*(F32Ref a, F32Ref b) { return (df32)a * (df32)b; }
__device__ __forceinline__ df32 operator/(F32Ref a, df32 b) { return (df32)a / b; }
__device__ __forceinline__ df32 operator/(df32 a, F32Ref b) { return a / (df32)b; }
__device__ __forceinline__ df32 operator/(F32Ref a, F32Ref b) { return (df32)a / (df32)b; }
__device__ __forceinline__ bool operator<(F32Ref a, df32 b) { return (df32)a < b; }
__device__ __forceinline__ bool operator<(df32 a, F32Ref b) { return a < (df32)b; }
__device__ __forceinline__ bool operator<(F32Ref a, F32Ref b) { return (df32)a < (df32)b; }
__device__ __forceinline__ bool operator>(F32Ref a, df32 b) { return (df32)a > b; }
__device__ __forceinline__ bool operator>(df32 a, F32Ref b) { return a > (df32)b; }
__device__ __forceinline__ bool operator>(F32Ref a, F32Ref b) { return (df32)a > (df32)b; }
__device__ __forceinline__ bool operator<=(F32Ref a, df32 b) { return (df32)a <= b; }
__device__ __forceinline__ bool operator<=(df32 a, F32Ref b) { return a <= (df32)b; }
__device__ __forceinline__ bool operator<=(F32Ref a, F32Ref b) { return (df32)a <= (df32)b; }
__device__ __forceinline__ bool operator>=(F32Ref a, df32 b) { return (df32)a >= b; }
__device__ __forceinline__ bool operator>=(df32 a, F32Ref b) { return a >= (df32)b; }
__device__ __forceinline__ bool operator>=(F32Ref a, F32Ref b) { return (df32)a >= (df32)b; }
__device__ __forceinline__ bool operator==(F32Ref a, df32 b) { return (df32)a == b; }
__device__ __forceinline__ bool operator!=(F32Ref a, df32 b) { return (df32)a != b; }
__device__ __forceinline__ df32 samf_fmax(df32 a, df32 b) { return (b > a || a.hi != a.hi) ? b : a; }
__device__ __forceinline__ df32 samf_fmin(df32 a, df32 b) { return (b < a || a.hi != a.hi) ? b : a; }
"""

_FLOAT_LIT_RE = re.compile(
    r'(?<![0-9a-zA-Z_])(\d+\.\d*(?:[eEdD][+-]?\d+)?|\.\d+(?:[eEdD][+-]?\d+)?|\d+[eEdD][+-]?\d+)(?![0-9a-zA-Z_fF])'
)
_HEX_FLOAT_RE = re.compile(r'0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+')
_DF32_NP_DTYPE = np.dtype([("hi", np.float32), ("lo", np.float32)])


def _suffix_float_lits(code: str) -> str:
    def repl(m):
        return m.group(1).replace("d", "e").replace("D", "e") + "f"
    return _FLOAT_LIT_RE.sub(repl, code)


def _float_to_df32_lit(val_str: str) -> str:
    v = float(val_str.replace("d", "e").replace("D", "e"))
    hi = np.float32(v)
    lo = np.float32(v - float(hi))
    if lo == 0.0:
        return f"df32({float(hi)!r}f)"
    return f"df32({float(hi)!r}f,{float(lo)!r}f)"


def _hex_to_df32_lit(m) -> str:
    v = float.fromhex(m.group(0))
    hi = np.float32(v)
    lo = np.float32(v - float(hi))
    if lo == 0.0:
        return f"df32({float(hi)!r}f)"
    return f"df32({float(hi)!r}f,{float(lo)!r}f)"


def _to_df32_scalar(val: float):
    v = float(val)
    hi = np.float32(v)
    lo = np.float32(v - float(hi))
    arr = np.zeros(1, dtype=_DF32_NP_DTYPE)
    arr["hi"] = hi
    arr["lo"] = lo
    return arr[0]


def _f64_table_to_df32_dev(tb64: np.ndarray):
    import cupy as cp
    tb64 = np.asarray(tb64, dtype=np.float64)
    hi = tb64.astype(np.float32)
    lo = (tb64 - hi.astype(np.float64)).astype(np.float32)
    out = np.empty((tb64.size, 2), dtype=np.float32)
    out[:, 0] = hi
    out[:, 1] = lo
    return cp.asarray(np.ascontiguousarray(out))


class SharedScratchArena:
    """Single sequential uint8 GPU scratch arena shared across SATMEDMF, SAMF, and UGWP."""

    def __init__(self, cap_bytes: int | None = None):
        self._buf = None
        self._cap_bytes = None if cap_bytes is None else int(cap_bytes)
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def ptr(self) -> int:
        return 0 if self._buf is None else int(self._buf.data.ptr)

    @property
    def cap_bytes(self) -> int | None:
        return self._cap_bytes

    @property
    def nbytes(self) -> int:
        return 0 if self._buf is None else int(self._buf.nbytes)

    def ensure(self, nbytes: int):
        import cupy as cp
        nbytes = int(nbytes)
        if self._cap_bytes is not None and self._cap_bytes > 0 and nbytes > self._cap_bytes:
            raise MemoryError(
                f"SharedScratchArena request ({nbytes} B) exceeds configured cap ({self._cap_bytes} B)"
            )
        if self._buf is None or self._buf.nbytes < nbytes:
            self._buf = None
            self._buf = cp.zeros(nbytes, dtype=cp.uint8)
            self._generation += 1
        return self._buf

    def budget_bytes(self, max_fraction: float = 0.28, ceiling_bytes: int = 16 * 1024 ** 3,
                     floor_bytes: int = 512 * 1024 ** 2) -> int:
        import cupy as cp
        if self._cap_bytes is not None and self._cap_bytes > 0:
            ceiling_bytes = min(int(ceiling_bytes), self._cap_bytes)
            floor_bytes = min(int(floor_bytes), ceiling_bytes)
        free_b, _ = cp.cuda.runtime.memGetInfo()
        existing = self._buf.nbytes if self._buf is not None else 0
        avail = int((free_b + existing) * max_fraction)
        return max(floor_bytes, min(ceiling_bytes, avail))

    def release(self) -> None:
        if self._buf is not None:
            self._buf = None
            self._generation += 1


# ===================================================================================================
# 1. Full Dekker df32 Zero-Copy Direct-Pool SA-TKE-EDMF (satmedmf_gfsv17_tempo, 0 .f64, ~3e-7 err!)
# ===================================================================================================
_SATMEDMF_DF32_COMMON = r"""
#ifndef SM_TILE
#define SM_TILE 32
#endif
#define sm_at(p, idx) ((p)[(idx) * SM_TILE])
struct SMWorkspace {
    df32* base; const df32* table; int top; int capacity; int highwater;
    __device__ __forceinline__ SMWorkspace(df32* b, const df32* t, int cap)
        : base(b), table(t), top(0), capacity(cap), highwater(0) {}
    template<class T> __device__ __forceinline__ T* alloc(int n) {
        int words = (n * (int)sizeof(T) + (int)sizeof(df32) - 1) / (int)sizeof(df32);
        T* p = reinterpret_cast<T*>(base + (long long)top * SM_TILE);
        top += words;
        if (top > highwater) highwater = top;
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ __forceinline__ SMFrame(SMWorkspace& w) : ws(w), mark(w.top) {}
    __device__ __forceinline__ ~SMFrame() { ws.top = mark; }
};
template<class T> struct SMView {
    T* p; int d1, d2, d3, l1, l2, l3;
    __device__ __forceinline__ SMView(T* ptr, int a, int b, int c, int x, int y, int z)
        : p(ptr), d1(a), d2(b), d3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i) { return sm_at(p, i - l1); }
    __device__ __forceinline__ T& operator()(int i, int j) { return sm_at(p, (i - l1) + d1 * (j - l2)); }
    __device__ __forceinline__ T& operator()(int i, int j, int k) {
        return sm_at(p, (i - l1) + d1 * ((j - l2) + d2 * (k - l3)));
    }
};
template<class T> struct SMScalar {
    T v;
    __device__ __forceinline__ SMScalar() : v() {}
    __device__ __forceinline__ T& operator()(int) { return v; }
};
__device__ __forceinline__ df32 sm_add(df32 a, df32 b) { return a + b; }
__device__ __forceinline__ df32 sm_sub(df32 a, df32 b) { return a - b; }
__device__ __forceinline__ df32 sm_mul(df32 a, df32 b) { return a * b; }
__device__ __forceinline__ df32 sm_div(df32 a, df32 b) { return a / b; }
__device__ __forceinline__ df32 sm_sqrt(df32 a) { return df_sqrt(a); }
__device__ __forceinline__ df32 sm_abs(df32 a) { return df_fabs(a); }
__device__ __forceinline__ int sm_nint(df32 a) { return (int)rintf((float)a); }
__device__ __forceinline__ df32 sm_tanh(df32 a) { return df32(tanhf((float)a)); }
__device__ __forceinline__ df32 sm_exp(df32 a) { return df_exp_fast(a); }
__device__ __forceinline__ df32 sm_log(df32 a) { return df_log_fast(a); }
__device__ __forceinline__ df32 sm_pow(df32 a, df32 b) { return df_pow_fast(a, b); }
template<class T> __device__ __forceinline__ T sm_max(T a, T b) { return (b > a) ? b : a; }
template<class T> __device__ __forceinline__ T sm_min(T a, T b) { return (b < a) ? b : a; }
__device__ __forceinline__ df32 sm_powi(df32 x, int n) {
    df32 r(1.0f);
    if (n < 0) { x = df32(1.0f) / x; n = -n; }
    while (n) { if (n & 1) r = r * x; x = x * x; n >>= 1; }
    return r;
}
#define sm_g     df32(9.806650161743164f, -1.617431640625e-7f)
#define sm_rd    df32(287.04998779296875f, 1.220703125e-5f)
#define sm_cp    df32(1004.5999755859375f, 2.44140625e-5f)
#define sm_rv    df32(461.5f)
#define sm_hvap  df32(2500000.0f)
#define sm_hfus  df32(333580.0f)
#define sm_t0c   df32(273.1499938964844f, 6.103515625e-6f)
#define sm_fvirt (sm_rv / sm_rd - df32(1.0f))
#define sm_eps   (sm_rd / sm_rv)
#define sm_epsm1 (sm_eps - df32(1.0f))
__device__ __forceinline__ df32 sm_sign(df32 a, df32 b) { df32 r = df_fabs(a); return (b.hi < 0.0f) ? -r : r; }
__device__ __forceinline__ df32 sm_fpvs(df32 t, const df32* table) {
    df32 xj = sm_min(sm_max(df32(-8999.0f) + df32(50.0f) * t, df32(1.0f)), df32(7501.0f));
    int jx = (int)sm_min(xj, df32(7500.0f));
    df32 f = xj - df32(jx);
    return table[jx - 1] + f * (table[jx] - table[jx - 1]);
}
"""

_SATMEDMF_DF32_ENTRY = r"""
extern "C" __global__ void satmedmf_gfs_pool_df32(
    int ncol, int km, int ntrac, int ntke, int nthr, float dt_f,
    const float* __restrict__ u_in, const float* __restrict__ v_in,
    const float* __restrict__ t_in, const float* __restrict__ q_in,
    const float* __restrict__ swh_in, const float* __restrict__ hlw_in,
    const float* __restrict__ prsi_in, const float* __restrict__ prsl_in,
    const float* __restrict__ prslk_in, const float* __restrict__ phii_in,
    const float* __restrict__ phil_in,
    const float* __restrict__ psk_in, const float* __restrict__ rbsoil_in,
    const float* __restrict__ zorl_in, const float* __restrict__ tsea_in,
    const float* __restrict__ heat_in, const float* __restrict__ evap_in,
    const float* __restrict__ stress_in, const float* __restrict__ spd1_in,
    const float* __restrict__ u10m_in, const float* __restrict__ v10m_in,
    const float* __restrict__ fm_in, const float* __restrict__ fh_in,
    const float* __restrict__ xmu_in, const float* __restrict__ garea_in,
    const float* __restrict__ zvfun_in, const float* __restrict__ sigmaf_in,
    float* __restrict__ ten_u_out, float* __restrict__ ten_v_out,
    float* __restrict__ ten_t_out, float* __restrict__ ten_vd_out,
    float* __restrict__ hpbl_out, int* __restrict__ kpbl_out,
    float* __restrict__ dkt_out, float* __restrict__ dku_out,
    float* __restrict__ dusfc_out, float* __restrict__ dvsfc_out,
    float* __restrict__ dtsfc_out, float* __restrict__ dqsfc_out,
    float* __restrict__ tkeh_out,
    df32* __restrict__ scratch, int capacity, const df32* __restrict__ table)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    long long plane = (long long)km * ncol;
    df32* tile_base = scratch + (long long)(tid >> 5) * (long long)capacity * SM_TILE + (tid & 31);
    df32 dt(dt_f);

    for (int col = tid; col < ncol; col += nthr) {
        SMWorkspace ws(tile_base, table, capacity);
        df32* u1 = ws.alloc<df32>(km);
        df32* v1 = ws.alloc<df32>(km);
        df32* t1 = ws.alloc<df32>(km);
        df32* q1 = ws.alloc<df32>(ntrac * km);
        df32* swh = ws.alloc<df32>(km);
        df32* hlw = ws.alloc<df32>(km);
        df32* prsi = ws.alloc<df32>(km + 1);
        df32* prsl = ws.alloc<df32>(km);
        df32* prslk = ws.alloc<df32>(km);
        df32* phii = ws.alloc<df32>(km + 1);
        df32* phil = ws.alloc<df32>(km);
        for (int j = 0; j < km; ++j) {
            long long idx = (long long)j * ncol + col;
            sm_at(u1, j) = df32(u_in[idx]);
            sm_at(v1, j) = df32(v_in[idx]);
            sm_at(t1, j) = df32(t_in[idx]);
            sm_at(swh, j) = df32(swh_in[idx]);
            sm_at(hlw, j) = df32(hlw_in[idx]);
            sm_at(prsl, j) = df32(prsl_in[idx]);
            sm_at(prslk, j) = df32(prslk_in[idx]);
            sm_at(phil, j) = df32(phil_in[idx]);
            sm_at(prsi, j) = df32(prsi_in[idx]);
            sm_at(phii, j) = df32(phii_in[idx]);
        }
        sm_at(prsi, km) = df32(prsi_in[(long long)km * ncol + col]);
        sm_at(phii, km) = df32(phii_in[(long long)km * ncol + col]);
        for (int tr = 0; tr < ntrac; ++tr) {
            long long base = (long long)tr * plane + col;
            for (int j = 0; j < km; ++j) {
                sm_at(q1, tr * km + j) = df32(q_in[base + (long long)j * ncol]);
            }
        }
        if (tkeh_out != nullptr) {
            int tke_idx = ntke - 1;
            const float tkmin = 1.0e-9f;
            for (int j = 0; j < km - 1; ++j) {
                float a = fmaxf((float)sm_at(q1, tke_idx * km + j), tkmin);
                float b = fmaxf((float)sm_at(q1, tke_idx * km + j + 1), tkmin);
                tkeh_out[(long long)j * ncol + col] = 0.5f * (a + b);
            }
            tkeh_out[(long long)(km - 1) * ncol + col] = 0.0f;
        }
        df32* psk = ws.alloc<df32>(1); sm_at(psk, 0) = df32(psk_in[col]);
        df32* rbsoil = ws.alloc<df32>(1); sm_at(rbsoil, 0) = df32(rbsoil_in[col]);
        df32* zorl = ws.alloc<df32>(1); sm_at(zorl, 0) = df32(zorl_in[col]);
        df32* tsea = ws.alloc<df32>(1); sm_at(tsea, 0) = df32(tsea_in[col]);
        df32* heat = ws.alloc<df32>(1); sm_at(heat, 0) = df32(heat_in[col]);
        df32* evap = ws.alloc<df32>(1); sm_at(evap, 0) = df32(evap_in[col]);
        df32* stress = ws.alloc<df32>(1); sm_at(stress, 0) = df32(stress_in[col]);
        df32* spd1 = ws.alloc<df32>(1); sm_at(spd1, 0) = df32(spd1_in[col]);
        df32* u10m = ws.alloc<df32>(1); sm_at(u10m, 0) = df32(u10m_in[col]);
        df32* v10m = ws.alloc<df32>(1); sm_at(v10m, 0) = df32(v10m_in[col]);
        df32* fm = ws.alloc<df32>(1); sm_at(fm, 0) = df32(fm_in[col]);
        df32* fh = ws.alloc<df32>(1); sm_at(fh, 0) = df32(fh_in[col]);
        df32* xmu = ws.alloc<df32>(1); sm_at(xmu, 0) = df32(xmu_in[col]);
        df32* garea = ws.alloc<df32>(1); sm_at(garea, 0) = df32(garea_in[col]);
        df32* zvfun = ws.alloc<df32>(1); sm_at(zvfun, 0) = df32(zvfun_in[col]);
        df32* sigmaf = ws.alloc<df32>(1); sm_at(sigmaf, 0) = df32(sigmaf_in[col]);

        df32* du = ws.alloc<df32>(km);
        df32* dv = ws.alloc<df32>(km);
        df32* tdt = ws.alloc<df32>(km);
        df32* rtg = ws.alloc<df32>(ntrac * km);
        df32* hpbl = ws.alloc<df32>(1); sm_at(hpbl, 0) = df32(0.0f);
        df32* dkt = ws.alloc<df32>(km);
        df32* dku = ws.alloc<df32>(km);
        df32* del = ws.alloc<df32>(km);
        for (int j = 0; j < km; ++j) {
            sm_at(du, j) = df32(0.0f); sm_at(dv, j) = df32(0.0f); sm_at(tdt, j) = df32(0.0f);
            sm_at(dkt, j) = df32(0.0f); sm_at(dku, j) = df32(0.0f);
            sm_at(del, j) = sm_at(prsi, j) - sm_at(prsi, j + 1);
        }
        for (int j = 0; j < ntrac * km; ++j) sm_at(rtg, j) = df32(0.0f);
        df32* usfco = ws.alloc<df32>(1); sm_at(usfco, 0) = df32(0.0f);
        df32* vsfco = ws.alloc<df32>(1); sm_at(vsfco, 0) = df32(0.0f);
        df32* dusfc = ws.alloc<df32>(1); sm_at(dusfc, 0) = df32(0.0f);
        df32* dvsfc = ws.alloc<df32>(1); sm_at(dvsfc, 0) = df32(0.0f);
        df32* dtsfc = ws.alloc<df32>(1); sm_at(dtsfc, 0) = df32(0.0f);
        df32* dqsfc = ws.alloc<df32>(1); sm_at(dqsfc, 0) = df32(0.0f);
        int* kpbl = ws.alloc<int>(1); sm_at(kpbl, 0) = 0;
        int* kinver = ws.alloc<int>(1); sm_at(kinver, 0) = km;
        int* dtidx = (int*)nullptr;
        df32* dtend = (df32*)nullptr;
        char errmsg[1]; int errflg = 0;

        sm_satmedmfvdifq_run(
            1, km, ntrac, 2, 3, 4, ntke,
            sm_g, sm_rd, sm_cp, sm_rv, sm_hvap, sm_hfus, sm_fvirt, sm_eps, sm_epsm1,
            dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
            xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
            tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
            dt, true, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
            df32(1.0f), df32(1.0f), df32(1.0f), df32(1.0f),
            df32(0.12999999523162842f, 4.76837158203125e-9f),
            df32(0.10000000149011612f, -1.4901161193847656e-9f),
            df32(300.0f), df32(300.0f), 0, 0,
            1, dtend, dtidx, 1, 2, 3, 1, false, false, errmsg, errflg, ws);

        for (int j = 0; j < km; ++j) {
            long long idx = (long long)j * ncol + col;
            ten_u_out[idx] = (float)sm_at(du, j);
            ten_v_out[idx] = (float)sm_at(dv, j);
            ten_t_out[idx] = (float)sm_at(tdt, j);
            dkt_out[idx] = (float)sm_at(dkt, j);
            dku_out[idx] = (float)sm_at(dku, j);
        }
        for (int tr = 0; tr < ntrac; ++tr) {
            long long base = (long long)tr * plane + col;
            for (int j = 0; j < km; ++j) {
                ten_vd_out[base + (long long)j * ncol] = (float)sm_at(rtg, tr * km + j);
            }
        }
        hpbl_out[col] = (float)sm_at(hpbl, 0);
        kpbl_out[col] = sm_at(kpbl, 0);
        dusfc_out[col] = (float)sm_at(dusfc, 0);
        dvsfc_out[col] = (float)sm_at(dvsfc, 0);
        dtsfc_out[col] = (float)sm_at(dtsfc, 0);
        dqsfc_out[col] = (float)sm_at(dqsfc, 0);
    }
}
"""


def build_satmedmf_gfs_pool_df32_source() -> str:
    """Build full Dekker df32 direct-pool SA-TKE-EDMF (0 .f64 ops, ~3e-7 accuracy vs FP64)."""
    from woof.core import satmedmf_fast as smf
    col = (_KDIR / "satmedmf_column_gfsv17.cuh").read_text(encoding="utf-8")
    col = _HEX_FLOAT_RE.sub(_hex_to_df32_lit, col)
    col = re.sub(r'\bdouble\b', 'float', col)
    col = smf._promote_im1_scalars(col)
    col = re.sub(r'\bfloat\b', 'df32', col)
    col = _FLOAT_LIT_RE.sub(lambda m: _float_to_df32_lit(m.group(1)), col)
    return "\n".join((
        "#define SM_GFS_V17 1",
        _DF32_CUH,
        _SATMEDMF_DF32_COMMON,
        col,
        _SATMEDMF_DF32_ENTRY,
    ))


@cuda_cache(maxsize=None, ready=True)
def _satmedmf_gfs_pool_kernel():
    import cupy as cp
    src = build_satmedmf_gfs_pool_df32_source()
    # Uncapped ("0") eliminates all ~1.5 KB/thread local-memory spill loads on sm_120 & sm_103
    # (232-236 regs, 0 B stack, 0 B spills, still 256 thr/SM = 2x128 blocks/SM!). Override via env.
    maxr = os.environ.get("WOOF_SATMEDMF_MAXRREG", "0")
    opts = ("-std=c++17", "--fmad=true") + ((f"--maxrregcount={maxr}",) if maxr and maxr != "0" else ())
    from woof.certify.kernel_manifest import record_module
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_satmedmf_gfs_pool_kernel", source=src, options=opts, module=mod)
    return mod.get_function("satmedmf_gfs_pool_df32")


class SatmedmfGfsF32:
    """Zero-copy full Dekker df32 direct-pool SA-TKE-EDMF (gfs_v17_tempo, 0 .f64 ops, ~3e-7 vs FP64)."""

    def __init__(self, ncol: int, km: int, ntrac: int = 10, nthr: int | None = None,
                 arena: SharedScratchArena | None = None):
        import cupy as cp
        from woof.core import satmedmf
        self.cp = cp
        self.ncol = int(ncol)
        self.km = int(km)
        self.ntrac = int(ntrac)
        self._arena = arena if arena is not None else SharedScratchArena()
        self._t16_active = False
        from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
        if _t16.use_t16_satmedmf():
            _t16.init_satmedmf_t16(self, nthr=nthr)
            return
        # Peak is (78+8*nt)*k - 2*nt + 68 (lower with promoted scalars); +26*k+512 gives >20% headroom!
        self.capacity = min(satmedmf.workspace_capacity(self.km, self.ntrac),
                            (104 + 8 * self.ntrac) * self.km + 512)
        bytes_per_thr = self.capacity * 8  # df32 = 8 bytes
        ncol_r = ((self.ncol + 31) // 32) * 32
        if nthr is not None:
            want = ((int(nthr) + 31) // 32) * 32
        else:
            env_nthr = os.environ.get("WOOF_SATMEDMF_NTHR", "").strip()
            if env_nthr:
                want = ((int(env_nthr) + 31) // 32) * 32
            else:
                budget = self._arena.budget_bytes()
                fit_budget = max(32, (budget // bytes_per_thr) & ~31)
                if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
                    max_fit = fit_budget
                else:
                    max_fit = max(8192, fit_budget)
                want = min(ncol_r, max_fit)
        if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
            cap_fit = max(32, (self._arena.cap_bytes // bytes_per_thr) & ~31)
            want = min(want, cap_fit)
        self.nthr = max(32, min(ncol_r, want))
        self._ws_bytes = self.nthr * bytes_per_thr
        self._arena.ensure(self._ws_bytes)
        self._table = _f64_table_to_df32_dev(cp.asnumpy(satmedmf._table()))
        self._fn = _satmedmf_gfs_pool_kernel()

    def run_pool(self, f: dict, dt_phys: float, ntke: int) -> None:
        if getattr(self, "_t16_active", False):
            from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
            _t16.launch_satmedmf_t16(self, f, dt_phys, ntke)
            return
        from woof.core import gfs_v17_bind as _bind
        s = "satmedmfvdifq"
        tk_pool = _bind.get(f, "vertical_turbulent_kinetic_energy_at_interface")
        null = np.uint64(0)
        scratch = self._arena.ensure(self._ws_bytes)
        grid = ((self.nthr + 127) // 128,)
        self._fn(grid, (128,), (
            np.int32(self.ncol), np.int32(self.km), np.int32(self.ntrac), np.int32(ntke),
            np.int32(self.nthr), np.float32(dt_phys),
            _bind.need(f, "x_wind", s), _bind.need(f, "y_wind", s),
            _bind.need(f, "air_temperature", s), _bind.need(f, "vertically_diffused_tracer_concentration", s),
            _bind.need(f, "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", s),
            _bind.need(f, "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", s),
            _bind.need(f, "air_pressure_at_interface", s), _bind.need(f, "air_pressure", s),
            _bind.need(f, "dimensionless_exner_function", s),
            _bind.need(f, "geopotential_at_interface", s), _bind.need(f, "geopotential", s),
            _bind.need(f, "surface_dimensionless_exner_function", s),
            _bind.need(f, "bulk_richardson_number_at_lowest_model_level", s),
            _bind.need(f, "surface_roughness_length", s), _bind.need(f, "surface_skin_temperature", s),
            _bind.need(f, "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation", s),
            _bind.need(f, "surface_upward_specific_humidity_flux", s),
            _bind.need(f, "surface_wind_stress", s), _bind.need(f, "wind_speed_at_lowest_model_layer", s),
            _bind.need(f, "x_wind_at_10m", s), _bind.need(f, "y_wind_at_10m", s),
            _bind.need(f, "Monin_Obukhov_similarity_function_for_momentum", s),
            _bind.need(f, "Monin_Obukhov_similarity_function_for_heat", s),
            _bind.need(f, "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes", s),
            _bind.need(f, "cell_area", s),
            _bind.need(f, "function_of_surface_roughness_length_and_green_vegetation_fraction", s),
            _bind.need(f, "bounded_vegetation_area_fraction", s),
            _bind.need(f, "tendency_of_x_wind", s), _bind.need(f, "tendency_of_y_wind", s),
            _bind.need(f, "tendency_of_air_temperature", s),
            _bind.need(f, "tendency_of_vertically_diffused_tracer_concentration", s),
            _bind.need(f, "atmosphere_boundary_layer_thickness", s),
            _bind.need(f, "vertical_index_at_top_of_atmosphere_boundary_layer", s),
            _bind.need(f, "atmosphere_heat_diffusivity", s), _bind.need(f, "atmosphere_momentum_diffusivity", s),
            _bind.need(f, "instantaneous_surface_x_momentum_flux", s),
            _bind.need(f, "instantaneous_surface_y_momentum_flux", s),
            _bind.need(f, "instantaneous_surface_upward_sensible_heat_flux", s),
            _bind.need(f, "instantaneous_surface_upward_latent_heat_flux", s),
            tk_pool if tk_pool is not None else null,
            scratch, np.int32(self.capacity), self._table,
        ))


# ===================================================================================================
# 2. Warp-Tiled Full Dekker df32 Zero-Copy Direct-Pool SAMF Deep + Shallow + Post + cnvc90 (0 .f64!)
# ===================================================================================================
_SAMF_POST_EXTRA_SRC = r"""
// Fused SAMF post: updates ONLY active tracer rows (qv, ntiw, ntcw, trmap[0..ntrans-1]) directly
// from registers (skipping untouched qr/qs/qg/ni/nr passes) AND folds samf_cnv_post_col under idx < ncol.
extern "C" __global__ void samf_cnv_post_fused_f32(
    int ncol, int km, int ntrac, int nn, int ntrans, const int* __restrict__ trmap,
    int ntcw, int ntiw, int refill_clw12,
    float delt, float frain, float dtf,
    float* __restrict__ gt0, float* __restrict__ gu0, float* __restrict__ gv0, float* __restrict__ gq0,
    const float* __restrict__ ten_t, const float* __restrict__ ten_u, const float* __restrict__ ten_v,
    float* __restrict__ ten_q, const float* __restrict__ dclw, float* __restrict__ clw,
    float* __restrict__ cnvw, float* __restrict__ cnvw_phy_f3d,
    const float* __restrict__ rain1, const float* __restrict__ cld1d,
    float* __restrict__ rainc, float* __restrict__ cldwrk, int deep)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long plane = (long long)ncol * km;
    if (idx < plane) {
        gt0[idx] = gt0[idx] + delt * ten_t[idx];
        gu0[idx] = gu0[idx] + delt * ten_u[idx];
        gv0[idx] = gv0[idx] + delt * ten_v[idx];
        // Active tracer 1: water vapor (index 0)
        gq0[idx] = gq0[idx] + delt * ten_q[idx];
        // Active cloud tracers (ntiw, ntcw)
        if (ntcw > 0) {
            if (ntiw > 0) {
                float d0 = dclw[idx];
                float d1 = dclw[plane + idx];
                long long o_iw = (long long)(ntiw - 1) * plane + idx;
                long long o_cw = (long long)(ntcw - 1) * plane + idx;
                ten_q[o_iw] = d0;
                ten_q[o_cw] = d1;
                float g_iw = gq0[o_iw] + delt * d0;
                float g_cw = gq0[o_cw] + delt * d1;
                gq0[o_iw] = g_iw;
                gq0[o_cw] = g_cw;
                if (deep && refill_clw12) {
                    clw[idx] = g_iw;
                    clw[plane + idx] = g_cw;
                }
            } else {
                float dc = dclw[idx] + dclw[plane + idx];
                long long o_cw = (long long)(ntcw - 1) * plane + idx;
                ten_q[o_cw] = dc;
                gq0[o_cw] = gq0[o_cw] + delt * dc;
            }
        }
        // Active transported tracers (trmap[j], e.g. sgs_tke, o3mr)
        for (int j = 0; j < ntrans; ++j) {
            const int n = trmap[j];
            long long o_clw = (long long)(j + 2) * plane + idx;
            long long o_q = (long long)(n - 1) * plane + idx;
            float dtq = dclw[o_clw];
            ten_q[o_q] = dtq;
            float g_new = gq0[o_q] + delt * dtq;
            gq0[o_q] = g_new;
            if (deep) {
                clw[o_clw] = g_new;
            }
        }
        if (deep) {
            cnvw_phy_f3d[idx] = cnvw[idx];
            cnvw[idx] = 0.0f;
        } else {
            cnvw_phy_f3d[idx] = cnvw_phy_f3d[idx] + cnvw[idx];
        }
    }
    if (idx < (long long)ncol) {
        if (deep) {
            rainc[idx] = frain * rain1[idx];
            cldwrk[idx] = cldwrk[idx] + cld1d[idx] * dtf;
        } else {
            rainc[idx] = rainc[idx] + frain * rain1[idx];
        }
    }
}

extern "C" __global__ void samf_cnvc90_box_f32(
    int ncol, int km, const GfsStepParamsF32* __restrict__ params, const float* __restrict__ rn,
    const int* __restrict__ kbot, const int* __restrict__ ktop, const float* __restrict__ prsi,
    float* __restrict__ acv, float* __restrict__ acvb, float* __restrict__ acvt, float* __restrict__ cv,
    float* __restrict__ cvb, float* __restrict__ cvt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const float clstp = params->clstp;
    const float cc[9] = {0.f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    const float p[9] = {.14f, .31f, .70f, 1.6f, 3.4f, 7.7f, 17.f, 38.f, 85.f};
    const float cvb0 = 100.f;
    int lz = 0, lc = 0;
    if (clstp >= 1000.f) lz = 1;
    if (clstp >= 1100.f || (clstp < 1000.f && clstp >= 100.f)) lc = 1;
    const float ah = fmodf(clstp, 100.0f);
    if (lz != 0) { acv[i] = 0.f; acvb[i] = cvb0; acvt[i] = 0.f; }
    if (lc != 0) {
        if (rn[i] > 0.f) {
            acv[i] = acv[i] + rn[i];
            const float rb = (float)kbot[i];
            acvb[i] = (rb < acvb[i] || acvb[i] != acvb[i]) ? rb : acvb[i];
            const float rt = (float)ktop[i];
            acvt[i] = (rt > acvt[i] || acvt[i] != acvt[i]) ? rt : acvt[i];
        }
    }
    if (ah > 0.01f && ah < 99.99f) {
        if (acv[i] > 0.f) {
            const int itop = (int)roundf(acvt[i]);
            cvt[i] = prsi[(long long)itop * ncol + i];
            const int ibot = (int)roundf(acvb[i]);
            cvb[i] = prsi[(long long)(ibot - 1) * ncol + i];
        } else {
            cvb[i] = 0.f; cvt[i] = 0.f;
        }
        const float pmd = acv[i] * (24.e+3f / ah);
        int nmd = 0;
        for (int n = 1; n <= 9; ++n) if (pmd > p[n - 1]) nmd = n;
        if (nmd == 0) { cv[i] = 0.f; cvb[i] = 0.f; cvt[i] = 0.f; }
        else if (nmd == 9) { cv[i] = cc[8]; }
        else {
            const float cc1 = cc[nmd - 1], cc2 = cc[nmd], p1 = p[nmd - 1], p2 = p[nmd];
            cv[i] = cc1 + (cc2 - cc1) * (pmd - p1) / (p2 - p1);
        }
    }
}
"""


def _samf_to_pure_f32(src: str) -> str:
    """Eliminate EVERY double/f64 operation from samf_post.cu and append fused/box entries."""
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    src = src.replace("__longlong_as_double(0x7ff0000000000000LL)", "__int_as_float(0x7f800000)")
    src = src.replace("__longlong_as_double(0xfff0000000000000LL)", "__int_as_float(0xff800000)")
    macros = (
        "#define SAMF_EXP expf\n#define SAMF_LOG logf\n#define SAMF_POW powf\n#define SAMF_SQRT sqrtf\n"
        "#define SAMF_EXPF expf\n#define SAMF_LOGF logf\n#define SAMF_POWF powf\n#define SAMF_SQRTF sqrtf\n"
    )
    src = re.sub(r'\bdouble\b', 'float', src)
    for fn in ("fmod", "round", "fabs", "fmax", "fmin"):
        src = re.sub(rf'\b{fn}\s*\(', f'{fn}f(', src)
    out_lines = []
    for line in src.splitlines():
        st = line.lstrip()
        if st.startswith("#") or st.startswith("//"):
            out_lines.append(line)
        elif "//" in line:
            code_part, cmt = line.split("//", 1)
            out_lines.append(_suffix_float_lits(code_part) + "//" + cmt)
        else:
            out_lines.append(_suffix_float_lits(line))
    return STEP_PARAMS_CUH + "\n" + macros + "\n".join(out_lines) + "\n" + _SAMF_POST_EXTRA_SRC + "\n"


def build_samf_warptiled_df32_source(cuh_path: Path, side_path: Path, km: int, nn: int, ntr: int):
    """Build warp-tiled full Dekker df32 SAMF kernel (0 .f64 ops, ~3.2e-7 rain err, 0 trigger flips)."""
    from woof.core import samf_books, samf_ccpp as sc
    text = samf_books.close(cuh_path.read_text(encoding="utf-8"), deep="deep" in cuh_path.name)
    side = json.loads(side_path.read_text(encoding="utf-8"))
    env = dict(im=1, km=int(km), nn=int(nn), ntr=int(ntr), ntc=0)
    ws_per_warp = sc._ws_bytes(side, env, 32)

    idx_end_pre = text.index("#endif") + len("#endif")
    idx_glob = text.rindex('extern "C" __global__ void ')
    body = text[idx_end_pre:idx_glob]
    glob = text[idx_glob:]

    body = body.replace("__longlong_as_double(0x7ff0000000000000LL)", "df32(__int_as_float(0x7f800000))")
    body = body.replace("__longlong_as_double(0xfff0000000000000LL)", "df32(__int_as_float(0xff800000))")
    body = body.replace(
        "__device__ __noinline__ void progsigma_calc(int im, int km, bool flag_init, bool flag_restart, bool flag_shallow, bool flag_mid, double* __restrict__ del, double* __restrict__ tmf, double* __restrict__ qmicro,",
        "template<class P1, class P2, class P3, class P4, class P5> __device__ __noinline__ void progsigma_calc(int im, int km, bool flag_init, bool flag_restart, bool flag_shallow, bool flag_mid, P1 del, P2 tmf, P3 qmicro,"
    ).replace(
        "double* __restrict__ sigmain, double* __restrict__ sigmaout, double* __restrict__ sigmab,",
        "P4 sigmain, P5 sigmaout, double* __restrict__ sigmab,"
    )
    new_lines = []
    for line in body.splitlines():
        if "void samfdeepcnv_run(" in line or "void samfshalcnv_run(" in line:
            line = line.replace("const double* __restrict__ fpvs_tb", "CONST_DF32_PTR fpvs_tb")
            line = line.replace("double* __restrict__ ", "F32Ptr ")
            line = line.replace("CONST_DF32_PTR", "const df32* __restrict__")
            line = re.sub(r'\bdouble\b', 'df32', line)
            new_lines.append(line)
        else:
            st = line.lstrip()
            if st.startswith("#") or st.startswith("//"):
                new_lines.append(line)
            else:
                line = re.sub(r'\bfabs\s*\(', 'df_fabs(', line)
                line = re.sub(r'\bdouble\b', 'df32', line)
                line = _FLOAT_LIT_RE.sub(lambda m: _float_to_df32_lit(m.group(1)), line)
                new_lines.append(line)
    body = "\n".join(new_lines)

    glob = glob.replace("const double* __restrict__ fpvs_tb", "CONST_DF32_PTR fpvs_tb")
    glob = glob.replace("double* __restrict__ ", "float* __restrict__ ")
    glob = re.sub(r'\bdouble\b', 'df32', glob)
    glob = glob.replace("CONST_DF32_PTR", "const df32* __restrict__")
    glob = glob.replace(
        ", c, NC, ct, NT, ws);",
        f", c, NC, (ct & 31), 32, ws + (long long)(ct >> 5) * {ws_per_warp}LL);"
    )

    prelude = r"""
#define SAMF_EXP df_exp_fast
#define SAMF_LOG df_log_fast
#define SAMF_POW df_pow_fast
#define SAMF_SQRT df_sqrt
#define SAMF_EXPF expf
#define SAMF_LOGF logf
#define SAMF_POWF powf
#define SAMF_SQRTF sqrtf
__device__ __forceinline__ int samf_imax(int a, int b) { return b > a ? b : a; }
__device__ __forceinline__ int samf_imin(int a, int b) { return b < a ? b : a; }
__device__ __forceinline__ float samf_fmaxf(float a, float b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fminf(float a, float b) { return (b < a || a != a) ? b : a; }
__device__ __forceinline__ size_t samf_ws_round(size_t b) { return (b + 255u) & ~(size_t)255u; }
__device__ __noinline__ void samf_refused_call(const char*) { __trap(); }
__device__ __forceinline__ df32 samf_fpvs(df32 t, const df32* __restrict__ tb) {
    const df32 c1 = tb[0], c2 = tb[1];
    const df32 xj = samf_fmin(samf_fmax(c1 + c2 * t, df32(1.0f)), df32(7501.0f));
    const int jx = (int)samf_fmin(xj, df32(7500.0f));
    const df32* tbp = tb + 2;
    return tbp[jx - 1] + (xj - df32(jx)) * (tbp[jx] - tbp[jx - 1]);
}
"""
    return _DF32_CUH + _F32_PTR_CUH + prelude + "\n" + body + "\n" + glob + "\n", side, ws_per_warp


@cuda_cache(maxsize=None, ready=True)
def _samf_df32_modules(km: int, nn: int, ntr: int):
    import cupy as cp
    maxr = os.environ.get("WOOF_SAMF_MAXRREG", "128")
    opts = ("-std=c++17", "--fmad=true", "-diag-suppress=177,550,20012") + (
        (f"--maxrregcount={maxr}",) if maxr and maxr != "0" else ()
    )
    deep_src, sdeep, wpw_d = build_samf_warptiled_df32_source(
        _KDIR / "samf_deep_ccpp.cuh", _KDIR / "samf_deep_ccpp.json", km, nn, ntr
    )
    shal_src, sshal, wpw_s = build_samf_warptiled_df32_source(
        _KDIR / "samf_shal_ccpp.cuh", _KDIR / "samf_shal_ccpp.json", km, nn, ntr
    )
    post_src = _samf_to_pure_f32((_KDIR / "samf_post.cu").read_text(encoding="utf-8"))
    from woof.certify.kernel_manifest import record_module
    mdeep = cp.RawModule(code=deep_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_samf_fast_modules:deep", source=deep_src, options=opts, module=mdeep)
    mshal = cp.RawModule(code=shal_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_samf_fast_modules:shal", source=shal_src, options=opts, module=mshal)
    post_opts = ("-std=c++17", "--fmad=true", f"-I{_KDIR}")
    mpost = cp.RawModule(code=post_src, options=post_opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_samf_fast_modules:post", source=post_src, options=post_opts, module=mpost)
    return mdeep, sdeep, wpw_d, mshal, sshal, wpw_s, mpost


class SamfGfsF32:
    """Zero-copy warp-tiled full Dekker df32 SAMF deep + post + shallow + post + cnvc90 directly on FP32 pool."""

    def __init__(self, km: int, ncol: int, *, tile: int | None = None,
                 arena: SharedScratchArena | None = None):
        import cupy as cp
        from woof.core import samf_ccpp as sc
        self.cp = cp
        self.km = int(km)
        self.ncol = int(ncol)
        self.s = sc.SamfSettings()
        self.tr = sc.GFSV17_TEMPO
        self._arena = arena if arena is not None else SharedScratchArena()
        self._t16_active = False
        from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
        if _t16.use_t16_samf():
            _t16.init_samf_t16(self, tile=tile)
        else:
            self.mdeep, self.sdeep, wpw_d, self.mshal, self.sshal, wpw_s, self.mpost = _samf_df32_modules(
                self.km, self.tr.nn, len(self.tr.transported)
            )
            self.kdeep = self.mdeep.get_function(self.sdeep["kernel"])
            self.kshal = self.mshal.get_function(self.sshal["kernel"])
            self.kpost = self.mpost.get_function("samf_cnv_post")
            self.kpostc = self.mpost.get_function("samf_cnv_post_col")
            self.kcnvc90 = self.mpost.get_function("samf_cnvc90")
            self._wpw = max(wpw_d, wpw_s)
            ncol_r = ((self.ncol + 31) // 32) * 32
            if tile is not None:
                want = ((int(tile) + 31) // 32) * 32
            else:
                env_tile = os.environ.get("WOOF_SAMF_TILE", "").strip()
                if env_tile:
                    want = ((int(env_tile) + 31) // 32) * 32
                else:
                    budget = self._arena.budget_bytes()
                    fit_warps = max(1, budget // self._wpw)
                    if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
                        max_warps = fit_warps
                    else:
                        max_warps = max(512, fit_warps)
                    want = min(ncol_r, max_warps * 32)
            if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
                cap_warps = max(1, self._arena.cap_bytes // self._wpw)
                want = min(want, cap_warps * 32)
            self.nt = max(32, min(ncol_r, want))
            self._ws_bytes = (self.nt // 32) * self._wpw
            self._arena.ensure(self._ws_bytes)
            self.fpvs = _f64_table_to_df32_dev(sc.fpvs_table())
        self.kpost_fused = self.mpost.get_function("samf_cnv_post_fused_f32")
        self.kcnvc90_box = self.mpost.get_function("samf_cnvc90_box_f32")
        self._validate_tracer_ranges(self.tr)
        self._use_fused_post = self._can_use_fused_post(self.tr)
        self._scalar_arg_cache: dict[tuple, list] = {}
        self.trmap = cp.asarray(np.array(self.tr.transported, dtype=np.int32))
        z2 = lambda: cp.zeros((self.km, self.ncol), dtype=cp.float32)
        z1 = lambda: cp.zeros(self.ncol, dtype=cp.float32)
        self.buf = dict(
            omegain=z2(), omegaout=z2(), qlcn=z2(), qicn=z2(), w_upi=z2(), cf_upi=z2(),
            cnv_mfd=z2(), cnv_dqldt=z2(), clcn=z2(), cnv_fice=z2(), cnv_ndrop=z2(), cnv_nice=z2(),
            rainevap=z1(), maxmf=z1(), fscav=cp.zeros(1, dtype=cp.float32),
            ca_zero=z1(), sig_zero=z2(),
            ud_mf_deep=z2(), dt_mf_deep=z2(), dd_mf_shal=z2(), cldwrk_shal=z1(),
            kbot_deep=cp.zeros(self.ncol, dtype=cp.int32),
            ktop_deep=cp.zeros(self.ncol, dtype=cp.int32),
        )
        # Lazy fallback pads (allocated ONLY if pool clw/dqtr lack 9-row zero-copy backing; saves ~2.42 GiB at 15 km!)
        self._clw_pad = None
        self._dqtr_pad = None

    @staticmethod
    def _validate_tracer_ranges(tr) -> None:
        """Reject out-of-range tracer indices before any kernel can index gq0/ten_q out of bounds."""
        ntrac = int(tr.ntrac)
        if ntrac < 1:
            raise ValueError(f"SamfGfsF32: invalid ntrac={ntrac}")
        if int(tr.nn) < 2 + len(tr.transported):
            raise ValueError(f"SamfGfsF32: nn={tr.nn} < 2 + len(transported)={2 + len(tr.transported)}")
        if int(tr.ntcw) > 0 and not (1 <= int(tr.ntcw) <= ntrac):
            raise ValueError(f"SamfGfsF32: ntcw={tr.ntcw} out of range 1..{ntrac}")
        if int(tr.ntiw) > 0 and not (1 <= int(tr.ntiw) <= ntrac):
            raise ValueError(f"SamfGfsF32: ntiw={tr.ntiw} out of range 1..{ntrac}")
        for n in tr.transported:
            ni = int(n)
            if not (1 <= ni <= ntrac):
                raise ValueError(f"SamfGfsF32: transported tracer {ni} out of range 1..{ntrac}")

    @staticmethod
    def _can_use_fused_post(tr) -> bool:
        """Return True iff active tracer indices (qv=1, ntcw, ntiw, transported) are in-range and pairwise disjoint."""
        try:
            SamfGfsF32._validate_tracer_ranges(tr)
        except ValueError:
            return False
        active = [1]
        if int(tr.ntcw) > 0:
            active.append(int(tr.ntcw))
            if int(tr.ntiw) > 0:
                active.append(int(tr.ntiw))
        for n in tr.transported:
            active.append(int(n))
        return len(active) == len(set(active))

    def _scalars(self, deep: bool, delt: float, first_time_step: bool, restart: bool) -> dict:
        from woof.core import samf_ccpp as sc
        s, c, tr = self.s, sc.PHYSCONS, self.tr
        return dict(
            im=1, km=self.km, nn=tr.nn, first_time_step=bool(first_time_step), restart=bool(restart),
            itc=0, ntc=0, cliq=c["cliq"], cp=c["cp"], cvap=c["cvap"], eps=c["eps"], epsm1=c["epsm1"],
            fv=c["fvirt"], grav=c["g"], hvap=c["hvap"], rd=c["rd"], rv=c["rv"], t0c=c["t0c"],
            delt=float(delt), ntk=tr.ntk, ntr=len(tr.transported), hwrf_samfdeep=s.hwrf_samfdeep,
            hwrf_samfshal=s.hwrf_samfshal, progsigma=s.progsigma, progomega=s.progomega, ncloud=2,
            mp_phys=tr.imp_physics, mp_phys_mg=10,
            clam=s.clam_deep if deep else s.clam_shal, c0s=s.c0s_deep if deep else s.c0s_shal,
            c1=s.c1_deep if deep else s.c1_shal, betal=s.betal_deep, betas=s.betas_deep, evef=s.evef,
            pgcon=s.pgcon_deep if deep else s.pgcon_shal,
            asolfac=s.asolfac_deep if deep else s.asolfac_shal, cscale=s.cscale, do_ca=s.do_ca,
            ca_closure=s.ca_closure, ca_entr=s.ca_entr, ca_trigger=s.ca_trigger, nthresh=s.nthresh,
            betadcu=s.betadcu, betamcu=s.betamcu, betascu=s.betascu, lbb1=s.lbb1, lbb2=s.lbb2,
            lbb3=s.lbb3, do_mynnedmf=s.do_mynnedmf, sigmab_coldstart=s.sigmab_coldstart,
            cat_adj_deep=s.cat_adj_deep, cat_adj_shal=s.cat_adj_shal, dt_decay=s.dt_decay,
        )

    def _launch(self, kern, side, arrays, deep: bool, delt: float, first_time_step: bool, restart: bool, extents):
        if getattr(self, "_t16_active", False):
            from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
            scal = self._scalars(deep, delt, first_time_step, restart)
            _t16.launch_samf_t16(self, deep=(side is self.sdeep), arrays=arrays, scal=scal, extents=extents)
            return
        cache_key = (id(side), bool(deep), float(delt), bool(first_time_step), bool(restart))
        template = self._scalar_arg_cache.get(cache_key)
        if template is None:
            scal = self._scalars(deep, delt, first_time_step, restart)
            template = []
            for p in side["params"]:
                n = p["name"]
                if p["array"]:
                    template.append(("arr", n))
                elif "extent_of" in p:
                    template.append(("val", np.int32(extents.get(p["extent_of"], [None, self.km, None])[p["dim"] - 1])))
                elif p["ctype"] == "double":
                    template.append(("val", _to_df32_scalar(scal[n])))
                else:
                    template.append(("val", {"int": np.int32, "float": np.float32, "bool": np.bool_}[p["ctype"]](scal[n])))
            self._scalar_arg_cache[cache_key] = template
        args = [arrays[v] if kind == "arr" else v for kind, v in template]
        ws = self._arena.ensure(self._ws_bytes)
        block = 128
        for col0 in range(0, self.ncol, self.nt):
            nt_this = min(self.nt, ((self.ncol - col0 + 31) // 32) * 32)
            kern(((nt_this + block - 1) // block,), (block,),
                 tuple(args) + (self.fpvs, np.int32(self.ncol), np.int32(col0), np.int32(self.ncol),
                                np.int32(nt_this), ws))

    @staticmethod
    def _backed_full_array(arr, want_rows: int, km: int, ncol: int):
        """Return zero-copy full (want_rows, km, ncol) backing if ``arr`` is its prefix view."""
        base = getattr(arr, "base", None)
        if (base is not None and base.shape == (want_rows, km, ncol)
                and base.dtype == arr.dtype and base.flags.c_contiguous
                and int(base.data.ptr) == int(arr.data.ptr)):
            return base
        return None

    def run_pool(self, f: dict, *, delt: float, first_time_step: bool = False, restart: bool = False) -> None:
        from woof.core import gfs_v17_bind as _bind
        b, tr, km, ncol = self.buf, self.tr, self.km, self.ncol
        s = "samfdeepcnv"
        gt0 = _bind.need(f, "air_temperature", s)
        gu0 = _bind.need(f, "x_wind", s)
        gv0 = _bind.need(f, "y_wind", s)
        gq0 = _bind.need(f, "tracer_concentration", s)
        clw_pool = _bind.need(f, "convective_transportable_tracers", s)
        clw_backed = self._backed_full_array(clw_pool, tr.nn, km, ncol)
        clw_needs_copy = False
        if clw_pool.shape[0] >= tr.nn:
            clw = clw_pool
        elif clw_backed is not None:
            clw = clw_backed
        else:
            if self._clw_pad is None:
                self._clw_pad = self.cp.zeros((tr.nn, km, ncol), dtype=self.cp.float32)
            clw = self._clw_pad
            clw[:clw_pool.shape[0]] = clw_pool
            clw[clw_pool.shape[0]:].fill(0)
            clw_needs_copy = True
        prsl = _bind.need(f, "air_pressure", s)
        delp = _bind.need(f, "air_pressure_difference_between_midlayers", s)
        phil = _bind.need(f, "geopotential", s)
        dot = _bind.need(f, "lagrangian_tendency_of_air_pressure", s)
        q_init = _bind.get(f, "physics_timestep_initial_specific_humidity")
        if q_init is None:
            q_init = _bind.need(f, "physics_timestep_initial_tracer_concentration", s)[0]
        prevsq = _bind.get(f, "specific_humidity_on_previous_timestep")
        if prevsq is None:
            prevsq = b["sig_zero"]
        qmicro = _bind.get(f, "instantaneous_tendency_of_specific_humidity_due_to_microphysics")
        if qmicro is None:
            qmicro = b["sig_zero"]
        tkeh = _bind.need(f, "vertical_turbulent_kinetic_energy_at_interface", s)
        tmf = _bind.need(f, "tendency_of_vertically_diffused_tracer_concentration", s)
        psp = _bind.need(f, "surface_air_pressure", s)
        garea = _bind.need(f, "cell_area", s)
        hpbl = _bind.need(f, "atmosphere_boundary_layer_thickness", s)
        islimsk = _bind.need(f, "sea_land_ice_mask", s)
        kcnv = _bind.need(f, "flag_deep_convection", s)
        cnvw_phy = _bind.need(f, "convective_cloud_condensate_mixing_ratio", s)
        rainc = _bind.need(f, "lwe_thickness_of_convective_precipitation_amount_on_dynamics_timestep", s)
        cldwrk_acc = _bind.need(f, "cumulative_cloud_work_function", s)
        sig_in = _bind.get(f, "physics_timestep_initial_updraft_area_fraction")
        sig_out = _bind.get(f, "updraft_area_fraction")
        ca_deep = _bind.get(f, "cellular_automata_area_fraction_for_deep_convection_from_coupled_process")

        ten_t = _bind.need(f, "tendency_of_air_temperature", s)
        ten_u = _bind.need(f, "tendency_of_x_wind", s)
        ten_v = _bind.need(f, "tendency_of_y_wind", s)
        ten_q = _bind.need(f, "tendency_of_tracer_concentration", s)
        dqtr_pool = _bind.need(f, "tendency_of_convective_transportable_tracers", s)
        dqtr_backed = self._backed_full_array(dqtr_pool, tr.nn, km, ncol)
        dqtr_needs_copy = False
        if dqtr_pool.shape[0] >= tr.nn:
            dqtr = dqtr_pool
        elif dqtr_backed is not None:
            dqtr = dqtr_backed
        else:
            if self._dqtr_pad is None:
                self._dqtr_pad = self.cp.zeros((tr.nn, km, ncol), dtype=self.cp.float32)
            dqtr = self._dqtr_pad
            dqtr_needs_copy = True
        cnvc = _bind.need(f, "convective_cloud_cover", s)
        cnvw = _bind.need(f, "convective_cloud_water_mixing_ratio", s)
        dd_mf_pool = _bind.need(f, "instantaneous_atmosphere_downdraft_convective_mass_flux", s)
        ud_mf_pool = _bind.need(f, "instantaneous_atmosphere_updraft_convective_mass_flux", s)
        dt_mf_pool = _bind.need(f, "instantaneous_atmosphere_detrainment_convective_mass_flux", s)
        cldwrk_inst = _bind.need(f, "cloud_work_function", s)
        rn_deep = _bind.need(f, "lwe_thickness_of_deep_convective_precipitation_amount", s)
        rn_shal = _bind.need(f, "lwe_thickness_of_shallow_convective_precipitation_amount", s)
        kbot_pool = _bind.need(f, "vertical_index_at_cloud_base", s)
        ktop_pool = _bind.need(f, "vertical_index_at_cloud_top", s)

        ext = {"tkeh": [None, km + 1], "qtr": [None, km, tr.nn], "dqtr": [None, km, tr.nn],
               "tmf": [None, km, tr.ntrac], "ten_q": [None, km, tr.ntrac]}
        base_arrays = dict(
            b,
            tmf=tmf, qmicro=qmicro, delp=delp, prslp=prsl, psp=psp, phil=phil, tkeh=tkeh,
            qtr=clw, prevsq=prevsq, q=q_init, q1=gq0[0], t1=gt0, u1=gu0, v1=gv0,
            kcnv=kcnv, islimsk=islimsk, garea=garea, dot=dot, hpbl=hpbl,
            ca_deep=ca_deep if ca_deep is not None else b["ca_zero"],
            sigmain=sig_in if sig_in is not None else b["sig_zero"],
            sigmaout=sig_out if sig_out is not None else b["sig_zero"],
            ten_t=ten_t, ten_u=ten_u, ten_v=ten_v, ten_q=ten_q, dqtr=dqtr,
            cnvc=cnvc, cnvw=cnvw,
        )
        deep_arrays = dict(
            base_arrays,
            dd_mf=dd_mf_pool, ud_mf=b["ud_mf_deep"], dt_mf=b["dt_mf_deep"],
            cldwrk=cldwrk_inst, rn=rn_deep, kbot=b["kbot_deep"], ktop=b["ktop_deep"],
        )
        self._launch(self.kdeep, self.sdeep, deep_arrays, True, delt, first_time_step, restart, ext)

        plane = km * ncol
        block = 128
        if self._use_fused_post:
            self.kpost_fused(((plane + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(km), np.int32(tr.ntrac), np.int32(tr.nn),
                np.int32(len(tr.transported)), self.trmap, np.int32(tr.ntcw), np.int32(tr.ntiw),
                np.int32(1 if tr.imp_physics == 8 else 0), np.float32(delt), np.float32(1.0), np.float32(delt),
                gt0, gu0, gv0, gq0, ten_t, ten_u, ten_v, ten_q, dqtr, clw, cnvw, cnvw_phy,
                rn_deep, cldwrk_inst, rainc, cldwrk_acc, np.int32(1),
            ))
        else:
            self.kpost(((plane + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(km), np.int32(tr.ntrac), np.int32(tr.nn),
                np.int32(len(tr.transported)), self.trmap, np.int32(tr.ntcw), np.int32(tr.ntiw),
                np.int32(1 if tr.imp_physics == 8 else 0), np.float32(delt),
                gt0, gu0, gv0, gq0, ten_t, ten_u, ten_v, ten_q, dqtr, clw, cnvw, cnvw_phy, np.int32(1),
            ))
            self.kpostc(((ncol + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(1), np.float32(1.0), np.float32(delt),
                rn_deep, cldwrk_inst, rainc, cldwrk_acc,
            ))

        shal_arrays = dict(
            base_arrays,
            dd_mf=b["dd_mf_shal"], ud_mf=ud_mf_pool, dt_mf=dt_mf_pool,
            cldwrk=b["cldwrk_shal"], rn=rn_shal, kbot=kbot_pool, ktop=ktop_pool,
        )
        self._launch(self.kshal, self.sshal, shal_arrays, False, delt, first_time_step, restart, ext)

        if self._use_fused_post:
            self.kpost_fused(((plane + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(km), np.int32(tr.ntrac), np.int32(tr.nn),
                np.int32(len(tr.transported)), self.trmap, np.int32(tr.ntcw), np.int32(tr.ntiw),
                np.int32(1 if tr.imp_physics == 8 else 0), np.float32(delt), np.float32(1.0), np.float32(delt),
                gt0, gu0, gv0, gq0, ten_t, ten_u, ten_v, ten_q, dqtr, clw, cnvw, cnvw_phy,
                rn_shal, b["cldwrk_shal"], rainc, cldwrk_acc, np.int32(0),
            ))
        else:
            self.kpost(((plane + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(km), np.int32(tr.ntrac), np.int32(tr.nn),
                np.int32(len(tr.transported)), self.trmap, np.int32(tr.ntcw), np.int32(tr.ntiw),
                np.int32(1 if tr.imp_physics == 8 else 0), np.float32(delt),
                gt0, gu0, gv0, gq0, ten_t, ten_u, ten_v, ten_q, dqtr, clw, cnvw, cnvw_phy, np.int32(0),
            ))
            self.kpostc(((ncol + block - 1) // block,), (block,), (
                np.int32(ncol), np.int32(0), np.float32(1.0), np.float32(delt),
                rn_shal, b["cldwrk_shal"], rainc, cldwrk_acc,
            ))
        if clw_needs_copy:
            clw_pool[...] = clw[:clw_pool.shape[0]]
        if dqtr_needs_copy:
            dqtr_pool[...] = dqtr[:dqtr_pool.shape[0]]

    def run_cnvc90(self, f: dict, clstp: float, d_params=None) -> None:
        from woof.core import gfs_v17_bind as _bind
        s = "cnvc90"
        n = _bind.local_to_standard(s)
        block = 128
        if d_params is not None:
            self.kcnvc90_box(((self.ncol + block - 1) // block,), (block,), (
                np.int32(self.ncol), np.int32(self.km), d_params,
                _bind.need(f, n["rn"], s), _bind.need(f, n["kbot"], s), _bind.need(f, n["ktop"], s),
                _bind.need(f, n["prsi"], s),
                _bind.need(f, n["acv"], s), _bind.need(f, n["acvb"], s), _bind.need(f, n["acvt"], s),
                _bind.need(f, n["cv"], s), _bind.need(f, n["cvb"], s), _bind.need(f, n["cvt"], s),
            ))
        else:
            self.kcnvc90(((self.ncol + block - 1) // block,), (block,), (
                np.int32(self.ncol), np.int32(self.km), np.float32(clstp),
                _bind.need(f, n["rn"], s), _bind.need(f, n["kbot"], s), _bind.need(f, n["ktop"], s),
                _bind.need(f, n["prsi"], s),
                _bind.need(f, n["acv"], s), _bind.need(f, n["acvb"], s), _bind.need(f, n["acvt"], s),
                _bind.need(f, n["cv"], s), _bind.need(f, n["cvb"], s), _bind.need(f, n["cvt"], s),
            ))


# ===================================================================================================
# 3. Pure-FP32 Register/L1-Wave UGWP v1 + GSL Drag + Fused GWD Post (0 .f64, 0.00e+00 diff!)
# ===================================================================================================
_UGWP_FUSED_POST_SRC = r"""
extern "C" __global__ void gfs_ugwp_zmet_f32(
    long long plane, long long plane_i, float rgrav,
    const float* __restrict__ phil, const float* __restrict__ phii,
    float* __restrict__ zmet, float* __restrict__ zmeti)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < plane) zmet[idx] = phil[idx] * rgrav;
    if (idx < plane_i) zmeti[idx] = phii[idx] * rgrav;
}

extern "C" __global__ void gfs_ugwp_combine_and_post_f32(
    long long plane, int ntrac, float dtp,
    const float* __restrict__ du_oro, const float* __restrict__ dv_oro, const float* __restrict__ dt_oro,
    const float* __restrict__ du_ngw, const float* __restrict__ dv_ngw, const float* __restrict__ dt_ngw,
    const float* __restrict__ kdis_ngw, float* __restrict__ kdis_gw,
    float* __restrict__ u, float* __restrict__ v, float* __restrict__ t,
    float* __restrict__ acc_u, float* __restrict__ acc_v, float* __restrict__ acc_t,
    float* __restrict__ ten_u, float* __restrict__ ten_v, float* __restrict__ ten_t,
    float* __restrict__ gq, float* __restrict__ acc_q)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    float du = du_oro[idx] + du_ngw[idx];
    float dv = dv_oro[idx] + dv_ngw[idx];
    float dt = dt_oro[idx] + dt_ngw[idx];
    u[idx] = u[idx] + dtp * (acc_u[idx] + du);
    v[idx] = v[idx] + dtp * (acc_v[idx] + dv);
    t[idx] = t[idx] + dtp * (acc_t[idx] + dt);
    acc_u[idx] = 0.0f;
    acc_v[idx] = 0.0f;
    acc_t[idx] = 0.0f;
    ten_u[idx] = du;
    ten_v[idx] = dv;
    ten_t[idx] = dt;
    for (int tr = 0; tr < ntrac; ++tr) {
        long long o = (long long)tr * plane + idx;
        gq[o] = gq[o] + dtp * acc_q[o];
        acc_q[o] = 0.0f;
    }
    if (kdis_gw) kdis_gw[idx] = kdis_ngw[idx];
}

extern "C" __global__ void gfs_ugwp_combine_and_post_v2_f32(
    long long plane, int ntrac, int ncol, float dtp, float dtf, int do_diag,
    const float* __restrict__ du_oro, const float* __restrict__ dv_oro, const float* __restrict__ dt_oro,
    const float* __restrict__ du_ngw, const float* __restrict__ dv_ngw, const float* __restrict__ dt_ngw,
    const float* __restrict__ kdis_ngw, float* __restrict__ kdis_gw,
    float* __restrict__ u, float* __restrict__ v, float* __restrict__ t,
    float* __restrict__ acc_u, float* __restrict__ acc_v, float* __restrict__ acc_t,
    float* __restrict__ ten_u, float* __restrict__ ten_v, float* __restrict__ ten_t,
    float* __restrict__ gq, const float* __restrict__ ten_q_pbl,
    const float* __restrict__ dusfc, const float* __restrict__ dvsfc,
    float* __restrict__ int_x, float* __restrict__ int_y)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < plane) {
        float du = du_oro[idx] + du_ngw[idx];
        float dv = dv_oro[idx] + dv_ngw[idx];
        float dt = dt_oro[idx] + dt_ngw[idx];
        u[idx] = u[idx] + dtp * (acc_u[idx] + du);
        v[idx] = v[idx] + dtp * (acc_v[idx] + dv);
        t[idx] = t[idx] + dtp * (acc_t[idx] + dt);
        acc_u[idx] = 0.0f;
        acc_v[idx] = 0.0f;
        acc_t[idx] = 0.0f;
        ten_u[idx] = du;
        ten_v[idx] = dv;
        ten_t[idx] = dt;
        // Consume PBL tracer tendency directly (acc_q bypassed and stays 0.0f -> saves 5 full 10-tracer HBM passes!).
        for (int tr = 0; tr < ntrac; ++tr) {
            long long o = (long long)tr * plane + idx;
            gq[o] = gq[o] + dtp * ten_q_pbl[o];
        }
        if (kdis_gw) kdis_gw[idx] = kdis_ngw[idx];
    }
    if (do_diag && idx < (long long)ncol) {
        int_x[idx] += dusfc[idx] * dtf;
        int_y[idx] += dvsfc[idx] * dtf;
    }
}

extern "C" __global__ void gfs_ugwp_diag_stress_f32(
    int ncol, float dtf,
    const float* __restrict__ dusfc, const float* __restrict__ dvsfc,
    float* __restrict__ int_x, float* __restrict__ int_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    int_x[i] += dusfc[i] * dtf;
    int_y[i] += dvsfc[i] * dtf;
}
"""

_UGWP_NGW_FAST_HEAD = r"""
extern "C" __global__ void gfs_ugwpv1_ngw_fast(
    int nc, int L, int nthr, int nwav, int nazd,
    const real_t * __restrict__ um, const real_t * __restrict__ vm,
    const real_t * __restrict__ tm, const real_t * __restrict__ qm,
    const real_t * __restrict__ prsl, const real_t * __restrict__ prslk,
    const real_t * __restrict__ zmet, const real_t * __restrict__ prsi,
    const real_t * __restrict__ zmeti,
    const real_t * __restrict__ xlatd, const real_t * __restrict__ sinlat,
    const real_t * __restrict__ rain,
    const real_t * __restrict__ zci_g, const real_t * __restrict__ zdci_g,
    const real_t * __restrict__ zcosang_g, const real_t * __restrict__ zsinang_g,
    const real_t * __restrict__ kvg_g, const real_t * __restrict__ kion_g,
    real_t dtp, const real_t * __restrict__ kc,
    real_t * __restrict__ pdudt, real_t * __restrict__ pdvdt,
    real_t * __restrict__ pdtdt, real_t * __restrict__ dked,
    real_t * __restrict__ zngw, real_t * __restrict__ tau_out,
    real_t * __restrict__ scr)
{
    __shared__ float zci[64];
    __shared__ float zdci[64];
    __shared__ float zcosang[8];
    __shared__ float zsinang[8];
    __shared__ float kvg[160];
    __shared__ float kion[160];
    __shared__ float kc_s[48];
    for (int i = threadIdx.x; i < nwav; i += blockDim.x) { zci[i] = zci_g[i]; zdci[i] = zdci_g[i]; }
    for (int i = threadIdx.x; i < nazd; i += blockDim.x) { zcosang[i] = zcosang_g[i]; zsinang[i] = zsinang_g[i]; }
    for (int i = threadIdx.x; i <= L; i += blockDim.x) { kvg[i] = kvg_g[i]; kion[i] = kion_g[i]; }
    for (int i = threadIdx.x; i < 45; i += blockDim.x) { kc_s[i] = kc[i]; }
    __syncthreads();

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int levs = L;
    NgwConst k_;
    k_.grav = kc_s[0]; k_.rgrav = kc_s[1]; k_.cpd = kc_s[2]; k_.rd = kc_s[3];
    k_.fv = kc_s[4]; k_.rdi = kc_s[5]; k_.rcpd = kc_s[6]; k_.gor = kc_s[7];
    k_.rcpdl = kc_s[8]; k_.grav2cpd = kc_s[9]; k_.omega2 = kc_s[10]; k_.pi = kc_s[11];
    k_.deg_to_rad = kc_s[12]; k_.bnv2min = kc_s[13]; k_.bnv2max = kc_s[14]; k_.dw2min = kc_s[15];
    k_.rhp = kc_s[16]; k_.rh4 = kc_s[17]; k_.mkzmin = kc_s[18]; k_.mkz2min = kc_s[19];
    k_.v_kxw = kc_s[20]; k_.rv_kxw = kc_s[21]; k_.tau_min = kc_s[22]; k_.tamp_mpa = kc_s[23];
    k_.zms = kc_s[24]; k_.nslope = kc_s[25]; k_.gw_eff = kc_s[26]; k_.ucrit = kc_s[27];
    k_.psrc = kc_s[28]; k_.maxdudt = kc_s[29]; k_.maxdtdt = kc_s[30]; k_.max_eps = kc_s[31];
    k_.dked_min = kc_s[32]; k_.dked_max = kc_s[33]; k_.iPr_ktgw = kc_s[34]; k_.sc2 = kc_s[35];
    k_.rain_max = kc_s[36]; k_.rain_lat = kc_s[37]; k_.rain_lim = kc_s[38]; k_.w_merra = kc_s[39];
    k_.w_nomerra = kc_s[40]; k_.w_rain = kc_s[41]; k_.mtau_rain = kc_s[42]; k_.ft_min = kc_s[43];
    k_.ft_max = kc_s[44];
    const int LP = L + 2;
    const int ktop = levs + 1;
    const real_t zsp_gw = R(106.5e3);
    const real_t dturb_max = R(100.0);
    const real_t nslope3 = k_.nslope + R(3.0);
    const real_t iPr_max = fmaxr(R(1.0), k_.iPr_ktgw);
    const real_t gipr = k_.grav * k_.iPr_ktgw;
    const real_t rdtp = R(1.) / dtp;

    enum { A_BN, A_BN2, A_RHOINT, A_UINT, A_VINT, A_TINT, A_RHOMID, A_VZMET, A_VUEFF, A_FDENBN, A_WRK3, A_DZMET,
           A_DZMETI, A_AKT, A_TAUX, A_TAUY, A_DKTUR, A_KVINT, A_KTINT, A_UOLD, A_VOLD, A_TOLD, A_UNEW, A_VNEW,
           A_TNEW, A_ADIF, A_CDIF, A_ACDIF, A_QMID, A_N1 };
    const size_t wbase = (size_t)(tid >> 5) * ((size_t)A_N1 * LP) * 32u + (size_t)(tid & 31);
#define S1(a, k) scr[wbase + ((size_t)(a) * LP + (k)) * 32u]
#define BN(k) S1(A_BN, k)
#define BN2(k) S1(A_BN2, k)
#define RHOINT(k) S1(A_RHOINT, k)
#define UINT_(k) S1(A_UINT, k)
#define VINT_(k) S1(A_VINT, k)
#define TINT(k) S1(A_TINT, k)
#define RHOMID(k) S1(A_RHOMID, k)
#define V_ZMET(k) S1(A_VZMET, k)
#define VUEFF(k) S1(A_VUEFF, k)
#define FDEN_BN(k) S1(A_FDENBN, k)
#define WRK3(k) S1(A_WRK3, k)
#define DZ_MET(k) S1(A_DZMET, k)
#define DZ_METI(k) S1(A_DZMETI, k)
#define AKT(k) S1(A_AKT, k)
#define TAUX(k) S1(A_TAUX, k)
#define TAUY(k) S1(A_TAUY, k)
#define DKTUR(k) S1(A_DKTUR, k)
#define KVINT(k) S1(A_KVINT, k)
#define KTINT(k) S1(A_KTINT, k)
#define UOLD(k) S1(A_UOLD, k)
#define VOLD(k) S1(A_VOLD, k)
#define TOLD(k) S1(A_TOLD, k)
#define UNEW(k) S1(A_UNEW, k)
#define VNEW(k) S1(A_VNEW, k)
#define TNEW(k) S1(A_TNEW, k)
#define ADIF(k) S1(A_ADIF, k)
#define CDIF(k) S1(A_CDIF, k)
#define ACDIF(k) S1(A_ACDIF, k)
#define QMID(k) S1(A_QMID, k)

    real_t v_wdi = R(0.), v_wdp = R(0.), v_kzw = R(0.);
    float _flux[4][48];
    unsigned long long _wact[4];
    float _fpu_prev[4];

    for (int j = tid; j < nc; j += nthr) {
#define C(arr, k) arr[(size_t)((k) - 1) * nc + j]
        real_t tau_ngw;
        {
            const real_t fampqbo = R(1.25), famp60S = R(1.0), famp60N = R(1.0), famp30 = R(0.25);
            const real_t swid15 = R(12.5), swid60S = R(30.0), swid60N = R(25.0);
            const real_t xl = xlatd[j];
            const real_t latdeg = X_FABS(xl);
            real_t flat_gw = R(0.), tem;
            if (latdeg < R(15.3)) {
                tem = (latdeg - R(3.0)) / swid15;
                flat_gw = fampqbo * X_EXP(-tem * tem);
                if (latdeg <= R(3.0)) flat_gw = fampqbo;
            } else if (latdeg < R(31.0)) {
                flat_gw = famp30;
            } else if (latdeg < R(60.0)) {
                tem = (latdeg - R(60.0)) / R(23.0);
                flat_gw = famp60N * X_EXP(-tem * tem);
            } else {
                tem = (latdeg - R(60.0)) / swid60N;
                flat_gw = famp60N * X_EXP(-tem * tem);
            }
            if (xl <= R(-31.0)) {
                if (latdeg < R(60.0)) {
                    tem = (latdeg - R(60.0)) / R(23.0);
                    flat_gw = famp60S * X_EXP(-tem * tem);
                } else {
                    tem = (latdeg - R(60.0)) / swid60S;
                    flat_gw = famp60S * X_EXP(-tem * tem);
                }
            }
            real_t tau_3dt = k_.tamp_mpa * flat_gw;
            // ngwflux_update as ugwpv1_gsldrag.cu has it: rain is metres in the step, and its share grows to the equator.
            const real_t rn = rain[j];
            if (k_.w_rain > R(0.) && latdeg <= k_.rain_lat && rn > k_.rain_lim) {
                const real_t rw1 = R(0.75) * (latdeg / k_.rain_lat);
                const real_t rw2 = R(1.) - rw1;
                real_t tau_rain = tau_3dt * rw1 + rw2 * k_.mtau_rain * fminr(k_.rain_max, rn) / k_.rain_lim;
                tau_rain = tau_3dt * (R(1.) - k_.w_rain) + k_.w_rain * tau_rain;
                if (tau_rain < k_.ft_min * tau_3dt) tau_rain = k_.ft_min * tau_3dt;
                if (tau_rain > k_.ft_max * tau_3dt) tau_rain = k_.ft_max * tau_3dt;
                tau_3dt = tau_rain;
            }
            tau_ngw = tau_3dt;
            tau_out[j] = tau_ngw;
        }

        for (int k = 1; k <= levs; ++k) {
            C(pdvdt, k) = R(0.0); C(pdudt, k) = R(0.0);
            C(pdtdt, k) = R(0.0); C(dked, k) = R(0.0);
        }

        const real_t tx1s = k_.omega2 * sinlat[j] * k_.rv_kxw;
        const real_t cf1 = X_FABS(tx1s);
        const real_t c2f2 = tx1s * tx1s;
        const real_t ucrit_max = fmaxr(k_.ucrit, cf1);

        int k0;
        for (k0 = 1; k0 <= levs; ++k0)
            if (C(prsl, k0) < k_.psrc) break;
        const int ilaunch = (k0 - 1 > 3) ? k0 - 1 : 3;
        const int ksrc = (ilaunch > 3) ? ilaunch : 3;
        zngw[j] = C(zmet, ksrc);
        const int km2 = ksrc - 2, km1 = ksrc - 1;
        const real_t taub_src = fmaxr(tau_ngw, k_.tau_min);

        for (int jk = km2; jk <= levs; ++jk) {
            DZ_METI(jk) = C(zmeti, jk + 1) - C(zmeti, jk);
            DZ_MET(jk) = C(zmet, jk) - ((jk - 1 >= 1) ? C(zmeti, jk - 1) : R(0.));
        }
        for (int jk = km1; jk <= levs; ++jk) {
            const real_t tvc = C(tm, jk) * (R(1.) + k_.fv * C(qm, jk));
            const real_t tvm = C(tm, jk - 1) * (R(1.) + k_.fv * C(qm, jk - 1));
            const real_t zthm = R(2.0) / (tvc + tvm);
            UINT_(jk) = R(0.5) * (C(um, jk - 1) + C(um, jk));
            VINT_(jk) = R(0.5) * (C(vm, jk - 1) + C(vm, jk));
            TINT(jk) = R(0.5) * (tvc + tvm);
            RHOMID(jk) = C(prsl, jk) * k_.rdi / C(tm, jk);
            RHOINT(jk) = C(prsi, jk) * k_.rdi * zthm;
            const real_t zdelp = DZ_METI(jk);
            V_ZMET(jk) = R(2.) * zdelp;
            const real_t zdelm = R(1.) / DZ_MET(jk);
            real_t b2 = k_.grav2cpd * zthm * (R(1.0) + k_.rcpdl * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, k_.bnv2max), k_.bnv2min);
            BN2(jk) = b2;
            BN(jk) = X_SQRT(b2);
            WRK3(jk) = R(1.) / zdelp / RHOMID(jk);
            const real_t uz = C(um, jk) - C(um, jk - 1);
            const real_t vz = C(vm, jk) - C(vm, jk - 1);
            const real_t shr2 = (fmaxr(uz * uz + vz * vz, k_.dw2min)) * zdelm * zdelm;
            const real_t zgrow = X_EXP(C(zmet, jk) * k_.rh4);
            const real_t ritur = b2 / shr2;
            const real_t kamp = X_SQRT(shr2) * k_.sc2 * zgrow;
            const real_t ww = R(1.) / (R(1.) + R(5) * ritur);
            const real_t ktur = fminr(fmaxr(kamp * ww * ww, k_.dked_min), k_.dked_max);
            VUEFF(jk) = ktur + kvg[jk - 1];
            AKT(jk) = gipr / tvc;
        }
        {
            const int jk = levs;
            RHOINT(ktop) = R(0.5) * C(prsi, levs) * k_.rdi / C(tm, jk);
            TINT(ktop) = C(tm, jk) * (R(1.) + k_.fv * C(qm, jk));
            UINT_(ktop) = C(um, jk);
            VINT_(ktop) = C(vm, jk);
            V_ZMET(ktop) = V_ZMET(jk);
            VUEFF(ktop) = VUEFF(jk);
            BN2(ktop) = BN2(jk);
            BN(ktop) = BN(jk);
        }
        for (int jk = km1; jk <= levs; ++jk)
            AKT(jk) = -AKT(jk) * (k_.gor + (TINT(jk + 1) - TINT(jk)) / DZ_METI(jk));

        const real_t bvi = BN(ksrc);
        const real_t cstar_src = bvi / k_.zms;
        const real_t rstar = R(1.) / cstar_src;
        const real_t rstar2 = rstar * rstar;

        real_t fpu0 = R(0.);
        for (int inc = 0; inc < nwav; ++inc) {
            const real_t zcin = zci[inc] * rstar;
            const real_t f0 = rstar * (zcin * zcin) / (R(1.) + X_POW(zcin, nslope3));
            _flux[0][inc] = f0;
            fpu0 = fpu0 + f0 * zdci[inc];
        }
        const real_t flux_norm = taub_src / fpu0;
        {
            const real_t ze1 = flux_norm * bvi / RHOINT(ksrc) * rstar * rstar2;
            for (int jk = ksrc; jk <= ktop; ++jk) FDEN_BN(jk) = ze1 * RHOINT(jk) / BN(jk);
        }
        const unsigned long long all_act = (nwav == 64) ? ~0ULL : ((1ULL << nwav) - 1ULL);
        for (int inc = 0; inc < nwav; ++inc) {
            const float fn = flux_norm * _flux[0][inc];
            for (int ia = 0; ia < nazd; ++ia) _flux[ia][inc] = fn;
        }
        real_t taux_ksrc = R(0.), tauy_ksrc = R(0.);
        for (int ia = 0; ia < nazd; ++ia) {
            _fpu_prev[ia] = taub_src;
            _wact[ia] = all_act;
            taux_ksrc += taub_src * zcosang[ia];
            tauy_ksrc += taub_src * zsinang[ia];
        }
        TAUX(ksrc) = taux_ksrc;
        TAUY(ksrc) = tauy_ksrc;

        for (int jk = ksrc; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            const real_t bn2_jkp = BN2(jkp);
            const real_t fden_jkp = FDEN_BN(jkp);
            const real_t vueff_jk = VUEFF(jk);
            const real_t kion_jk = kion[jk - 1];
            const real_t vzmet_jk = V_ZMET(jk);
            const real_t wrk3_jk = WRK3(jk);
            const real_t uint_jkp = UINT_(jkp);
            const real_t vint_jkp = VINT_(jkp);
            const bool do_sponge = (C(zmeti, jkp) >= zsp_gw);
            const real_t mi_sponge = do_sponge ? (R(0.5) / DZ_METI(jk)) : R(0.0);

            real_t sabs = R(0.);
            real_t pdtdt_jk = R(0.);
            real_t taux_jkp = R(0.), tauy_jkp = R(0.);

            for (int ia = 0; ia < nazd; ++ia) {
                const real_t umfp = zcosang[ia] * uint_jkp + zsinang[ia] * vint_jkp;
                real_t fpu_jkp = R(0.0);
                real_t dfdz_ia = R(0.0);
                unsigned long long mask = _wact[ia];
                while (mask) {
                    const int inc = __ffsll(mask) - 1;
                    mask &= (mask - 1ULL);
                    const real_t fluxm = _flux[ia][inc];
                    const real_t zcin = zci[inc];
                    real_t v_cdp = zcin - umfp;
                    const real_t cdf2 = v_cdp * v_cdp - c2f2;
                    if (v_cdp <= ucrit_max || cdf2 <= R(0.0)) {
                        _wact[ia] &= ~(1ULL << inc);
                        _flux[ia][inc] = R(0.0);
                        continue;
                    }
                    v_wdp = k_.v_kxw * v_cdp;
                    const real_t kzw2 = (bn2_jkp - v_wdp * v_wdp) / cdf2;
                    if (kzw2 <= k_.mkz2min) {
                        _wact[ia] &= ~(1ULL << inc);
                        _flux[ia][inc] = R(0.0);
                        continue;
                    }
                    v_kzw = X_SQRT(kzw2);
                    v_cdp = X_SQRT(cdf2);
                    v_wdp = k_.v_kxw * v_cdp;
                    v_wdi = kzw2 * vueff_jk + kion_jk;
                    real_t v_wdpc = X_SQRT(v_wdp * v_wdp + v_wdi * v_wdi);
                    real_t ze1 = (v_kzw * v_wdi / v_wdpc) * vzmet_jk;
                    real_t expdis = (ze1 >= R(1.e-2)) ? fmaxr(X_EXP(-ze1), R(0.01)) : (R(1.) / (R(1.) + ze1));
                    real_t fdis = fluxm * expdis;
                    real_t fluxs = fden_jkp * cdf2;
                    real_t flx = (fdis > fluxs) ? fluxs : fdis;
                    if (fluxm - flx < R(0.0)) flx = fluxm;
                    if (do_sponge) {
                        const real_t ze2 = v_wdp / v_kzw * mi_sponge;
                        v_wdi = ze2 + v_wdi * R(0.25);
                        v_wdpc = X_SQRT(v_wdp * v_wdp + v_wdi * v_wdi);
                        const real_t ze1s = (v_kzw * v_wdi / v_wdpc) * vzmet_jk;
                        flx = flx * X_EXP(-ze1s);
                    }
                    _flux[ia][inc] = flx;
                    const real_t zcinc = zdci[inc];
                    real_t vc_zflx_mode = flx;
                    const real_t vmdiff = fmaxr(R(0.), fluxm - vc_zflx_mode);
                    if (vmdiff <= R(0.)) vc_zflx_mode = fluxm;
                    fpu_jkp = fpu_jkp + vc_zflx_mode * zcinc;
                    dfdz_ia = dfdz_ia + wrk3_jk * v_cdp * zcinc * vmdiff;
                }
                if (fpu_jkp > _fpu_prev[ia]) fpu_jkp = _fpu_prev[ia];
                _fpu_prev[ia] = fpu_jkp;
                taux_jkp += fpu_jkp * zcosang[ia];
                tauy_jkp += fpu_jkp * zsinang[ia];
                pdtdt_jk += dfdz_ia;
                sabs += X_FABS(dfdz_ia);
            }
            TAUX(jkp) = taux_jkp;
            TAUY(jkp) = tauy_jkp;
            C(pdtdt, jk) = pdtdt_jk;
            C(dked, jk) = pdtdt_jk;
            const real_t tx1 = sabs / BN2(jk);
            const real_t ze1 = fmaxr(k_.dked_min, tx1);
            const real_t ze2 = fminr(k_.dked_max, ze1);
            VUEFF(jkp) = ze2 + VUEFF(jkp);
        }

        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            const real_t zdelp = WRK3(jk) * k_.gw_eff;
            real_t ze1 = (TAUX(jkp) - TAUX(jk)) * zdelp;
            real_t ze2 = (TAUY(jkp) - TAUY(jk)) * zdelp;
            if (X_FABS(ze1) >= k_.maxdudt) ze1 = X_COPYSIGN(k_.maxdudt, ze1);
            if (X_FABS(ze2) >= k_.maxdudt) ze2 = X_COPYSIGN(k_.maxdudt, ze2);
            C(pdudt, jk) = -ze1;
            C(pdvdt, jk) = -ze2;
            C(pdtdt, jk) = C(pdtdt, jk) * k_.gw_eff;
            const real_t h2 = C(pdtdt, jk);
            if (X_FABS(h2) >= k_.max_eps) C(pdtdt, jk) = X_COPYSIGN(k_.max_eps, h2);
            C(dked, jk) = C(dked, jk) / BN2(jk);
            const real_t d1 = fmaxr(k_.dked_min, C(dked, jk));
            C(dked, jk) = fminr(k_.dked_max, d1);
            QMID(jk) = C(pdtdt, jk);
        }

        for (int k = 1; k <= levs; ++k) DKTUR(k) = C(dked, k);
        for (int jk = ksrc; jk <= levs - 1; ++jk)
            ADIF(jk) = R(.25) * (DKTUR(jk - 1) + DKTUR(jk + 1)) + R(.5) * DKTUR(jk);
        for (int jk = ksrc; jk <= levs - 1; ++jk) DKTUR(jk) = ADIF(jk);
        DKTUR(levs) = R(.5) * (C(dked, levs) + C(dked, levs - 1));
        DKTUR(levs + 1) = DKTUR(levs);
        for (int jk = ksrc; jk <= levs + 1; ++jk) {
            const real_t ze1 = R(.5) * (DKTUR(jk) + DKTUR(jk - 1));
            KVINT(jk) = ze1;
            KTINT(jk) = ze1 * k_.iPr_ktgw;
        }
        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const real_t ze2 = QMID(jk) + DKTUR(jk) * AKT(jk) + k_.grav * (KTINT(jk + 1) - KTINT(jk)) / DZ_METI(jk);
            QMID(jk) = ze2;
            if (X_FABS(ze2) >= k_.max_eps) QMID(jk) = X_COPYSIGN(k_.max_eps, ze2);
            C(pdtdt, jk) = QMID(jk) * k_.rcpd;
            C(dked, jk) = DKTUR(jk);
        }
        for (int k = km2; k <= levs; ++k) {
            UOLD(k) = C(um, k) + C(pdudt, k) * dtp;
            VOLD(k) = C(vm, k) + C(pdvdt, k) * dtp;
            TOLD(k) = C(tm, k) + C(pdtdt, k) * dtp;
        }
        for (int k = km2; k <= levs; ++k) DKTUR(k) = k_.dked_min;
        for (int jk = km1; jk <= levs; ++jk) {
            const real_t uz = UOLD(jk) - UOLD(jk - 1);
            const real_t vz = VOLD(jk) - VOLD(jk - 1);
            const real_t ze1 = DZ_MET(jk);
            const real_t zdelm = R(1.) / ze1;
            const real_t tvc = TOLD(jk) * (R(1.) + k_.fv * C(qm, jk));
            const real_t tvm = TOLD(jk - 1) * (R(1.) + k_.fv * C(qm, jk - 1));
            const real_t zt = R(2.0) / (tvc + tvm);
            const real_t shr2 = (fmaxr(uz * uz + vz * vz, k_.dw2min)) * zdelm * zdelm;
            real_t b2 = k_.grav2cpd * zt * (R(1.0) + k_.rcpdl * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, k_.bnv2max), k_.bnv2min);
            BN2(jk) = b2;
            const real_t zgrow = X_EXP(C(zmet, jk) * k_.rh4);
            const real_t ritur = b2 / shr2;
            const real_t ww = R(1.) / (R(1.) + R(5) * ritur);
            const real_t ze2 = fminr(k_.sc2 * zgrow, R(4.) * ze1 * ze1);
            const real_t kamp = X_SQRT(shr2) * ze2 * ww * ww;
            const real_t ktur = fminr(fmaxr(kamp, k_.dked_min), k_.dked_max);
            DKTUR(jk) = ktur;
            C(dked, jk) = C(dked, jk) + ktur;
        }
        for (int jk = ksrc; jk <= levs; ++jk) {
            const real_t ze1 = fminr(R(.5) * (DKTUR(jk) + DKTUR(jk - 1)), dturb_max);
            KVINT(jk) = KVINT(jk) + ze1;
        }
        KVINT(km1) = KVINT(ksrc);
        KVINT(ktop) = KVINT(levs);
        real_t dzmetm = R(1.) / DZ_MET(km1);
        for (int jk = km1; jk <= levs; ++jk) { ADIF(jk) = R(0.); CDIF(jk) = R(0.); }
        int nstab = 1;
        bool nstab_seen = false;
        for (int jk = km1; jk <= levs - 1; ++jk) {
            const real_t dzmetp = R(1.) / DZ_MET(jk + 1);
            const real_t dzmetf = R(1.) / (DZ_METI(jk) * RHOMID(jk));
            const real_t ktur = KVINT(jk) * RHOINT(jk) * dzmetf;
            const real_t kturp = KVINT(jk + 1) * RHOINT(jk + 1) * dzmetf;
            ADIF(jk) = ktur * dzmetm;
            CDIF(jk) = kturp * dzmetp;
            const real_t ApC = ADIF(jk) + CDIF(jk);
            ACDIF(jk) = ApC;
            const real_t ww = ApC * iPr_max;
            int an = (rdtp < ww) ? ((int)floorf(ww * dtp) + 1) : 1;
            if (jk >= ksrc) {
                if (!nstab_seen || an > nstab) nstab = an;
                nstab_seen = true;
            }
            dzmetm = dzmetp;
        }
        const real_t dtdif = dtp / R(nstab);
        const real_t ze1d = R(1.) / dtdif;
"""


#: The fast NGW kernel's own per-column edits (its head is not in ugwpv1_gsldrag.cu; see U.PER_COLUMN_EDITS).
_FAST_NGW_PER_COLUMN_EDITS = (
    ("real_t dtp, const real_t * __restrict__ kc,",
     "real_t dtp, const real_t * __restrict__ kc, const real_t * __restrict__ tamp_col,"),
    ("real_t tau_3dt = k_.tamp_mpa * flat_gw;", "real_t tau_3dt = tamp_col[j] * flat_gw;"),
)


def _ngw_increment_tail(tail: str) -> str:
    """ugwpv1_gsldrag's closing diffusion, in increments from the starting column.

    NOAA multiplies the whole temperature and wind by 1/dt and then by dt in every sub-step.  In binary32
    those two factors do not make one: 250 K come back 2.4e-8 of themselves too warm at 60, 90, 120, 240 and
    360 s and too cold at 400 s, in every column.  At 360 s that was 28 to 32 % of the mean heating
    by non-orographic waves (6e-4 K/day), at 90 s 6e-3 K/day.  The same solve for the increments carries no
    such factor; UOLD, VOLD and TOLD hold them."""
    i, j = tail.index("for (int ist = 1; ist <= nstab"), tail.index("            C(pdudt, k) = ze2;")
    old = tail[i:j]
    for need in ("TNEW(k) * dtdif", "TOLD(levs) = TOLD(levs - 1);", "rdtp * (TOLD(k) - C(tm, k))", "k_.maxdtdt", "k_.maxdudt"):
        if old.count(need) < 1:
            raise RuntimeError(f"non-orographic drag: {need!r} is not in the diffusion of ugwpv1_gsldrag.cu")
    lines, start, top = [], [], []
    for v, base, inc, wt in (("U", "um", "pdudt", ""), ("V", "vm", "pdvdt", ""), ("T", "tm", "pdtdt", " * k_.iPr_ktgw")):
        start.append(f"{v}OLD(k) = C({inc}, k) * dtp;")
        lines.append(f"                {v}NEW(k) = {v}OLD(k) + dtdif * (ADIF(k) * ((C({base}, k - 1) - C({base}, k)) + ({v}OLD(k - 1) - {v}OLD(k)))"
                     f" + CDIF(k) * ((C({base}, k + 1) - C({base}, k)) + ({v}OLD(k + 1) - {v}OLD(k)))){wt};\n")
        top.append(f"            {v}OLD(levs) = (C({base}, levs - 1) - C({base}, levs)) + {v}OLD(levs - 1);\n")
    rest = old[old.index("            if (X_FABS(C(pdtdt, k)) >= k_.maxdtdt)"):]
    new = ("for (int k = km2; k <= levs; ++k) { " + " ".join(start) + " }   // increments of the step\n"
           "        for (int ist = 1; ist <= nstab; ++ist) {\n            for (int k = ksrc; k <= levs - 1; ++k) {\n" + "".join(lines) +
           "            }\n            for (int k = ksrc; k <= levs - 1; ++k) { UOLD(k) = UNEW(k); VOLD(k) = VNEW(k); TOLD(k) = TNEW(k); }\n"
           + "".join(top) + "        }\n        for (int k = ksrc; k <= levs - 1; ++k) {\n"
           "            real_t ze2 = rdtp * UOLD(k);\n            real_t ze1 = rdtp * VOLD(k);\n            C(pdtdt, k) = rdtp * TOLD(k);\n" + rest)
    tail = tail[:i] + new + tail[j:]
    for v, base in (("U", "um"), ("V", "vm")):
        a = f"const real_t {v.lower()}z = {v}OLD(k + 1) - {v}OLD(k - 1);"
        if tail.count(a) != 1:
            raise RuntimeError(f"non-orographic drag: {a!r} is not in ugwpv1_gsldrag.cu once")
        tail = tail.replace(a, f"const real_t {v.lower()}z = (C({base}, k + 1) - C({base}, k - 1)) + ({v}OLD(k + 1) - {v}OLD(k - 1));")
    return tail


def _ugwp_fast_source(per_column: bool = False) -> str:
    from woof.core import ugwpv1_gsldrag as U
    src = U.module_source()
    head = _UGWP_NGW_FAST_HEAD
    if per_column:
        # One launch-flux and length-factor value per column (variable-resolution meshes, U.column_rows).
        src = U.per_column_source(src)
        head = U.per_column_source(head, _FAST_NGW_PER_COLUMN_EDITS)
    src = src.replace("floor(", "floorf(")
    tail_orig = src[src.index("for (int ist = 1; ist <= nstab"):]
    tail_orig = _ngw_increment_tail(tail_orig)
    tail_orig = re.sub(r"#undef\s+(?:S4|SW|FPU|UI|DFDZV|DFDZH|FLUX|FLUXM|WACT)\b[^\n]*", "", tail_orig)
    # 25-wave / 4-azimuth specialized NGW kernel: cuts private _flux frame 816 -> 400 B/thread on sm_120 & sm_103,
    # AND computes zmet/zmeti = __fmul_rn(phi, rgrav) directly on load (bit-identical 0-ULP FP32 height conversion
    # vs gfs_ugwp_zmet_f32 even under --fmad=true, eliminating gfs_ugwp_zmet_f32 + 2 full 3D arrays!).
    head25 = (head
              .replace("void gfs_ugwpv1_ngw_fast(", "void gfs_ugwpv1_ngw_fast25(")
              .replace("float _flux[4][48];", "float _flux[4][25];")
              .replace("const real_t * __restrict__ zmet, const real_t * __restrict__ prsi,\n    const real_t * __restrict__ zmeti,",
                       "const real_t * __restrict__ phil_in, const real_t * __restrict__ prsi,\n    const real_t * __restrict__ phii_in,")
              .replace("C(zmet, ksrc)", "__fmul_rn(C(phil_in, ksrc), k_.rgrav)")
              .replace("C(zmeti, jk + 1) - C(zmeti, jk)",
                       "(__fmul_rn(C(phii_in, jk + 1), k_.rgrav) - __fmul_rn(C(phii_in, jk), k_.rgrav))")
              .replace("C(zmet, jk) - ((jk - 1 >= 1) ? C(zmeti, jk - 1) : R(0.))",
                       "(__fmul_rn(C(phil_in, jk), k_.rgrav) - ((jk - 1 >= 1) ? __fmul_rn(C(phii_in, jk - 1), k_.rgrav) : R(0.)))")
              .replace("C(zmet, jk) * k_.rh4", "(__fmul_rn(C(phil_in, jk), k_.rgrav) * k_.rh4)")
              .replace("C(zmeti, jkp) >= zsp_gw", "(__fmul_rn(C(phii_in, jkp), k_.rgrav) >= zsp_gw)"))
    assert ("gfs_ugwpv1_ngw_fast25(" in head25 and "float _flux[4][25];" in head25
            and re.search(r"\bzmeti?\b", head25) is None)
    full_src = src + "\n" + head + tail_orig + "\n" + head25 + tail_orig
    out_lines = []
    for line in full_src.splitlines():
        st = line.lstrip()
        if st.startswith("#") or st.startswith("//"):
            out_lines.append(line)
        elif "//" in line:
            c, cm = line.split("//", 1)
            out_lines.append(_suffix_float_lits(c) + "//" + cm)
        else:
            out_lines.append(_suffix_float_lits(line))
    return "\n".join(out_lines) + "\n"


@cuda_cache(maxsize=None, ready=True)
def _ugwp_fast_modules():
    import cupy as cp
    full_src = _ugwp_fast_source()
    opts = ("-std=c++17", "--fmad=true", "-DREAL_T=float", "-DREAL_IS_DOUBLE=0")
    from woof.certify.kernel_manifest import record_module
    mod_main = cp.RawModule(code=full_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_ugwp_fast_modules:main", source=full_src, options=opts, module=mod_main)
    aux_opts = ("-std=c++17", "--fmad=true")
    mod_aux = cp.RawModule(code=_UGWP_FUSED_POST_SRC, options=aux_opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_ugwp_fast_modules:aux", source=_UGWP_FUSED_POST_SRC, options=aux_opts, module=mod_aux)
    return mod_main, mod_aux



@cuda_cache(maxsize=None, ready=True)
def _ugwp_fast_rows_module():
    """The main drag module with one launch-flux and length-factor value per column (U.column_rows)."""
    import cupy as cp
    full_src = _ugwp_fast_source(per_column=True)
    opts = ("-std=c++17", "--fmad=true", "-DREAL_T=float", "-DREAL_IS_DOUBLE=0")
    from woof.certify.kernel_manifest import record_module
    mod = cp.RawModule(code=full_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_ugwp_fast_rows_module:main", source=full_src, options=opts, module=mod)
    return mod


class UgwpGfsF32:
    """Persistent-buffer register/L1-wave pure-FP32 ugwpv1_gsldrag + fused GWD post (0 .f64, 0.00e+00 diff)."""

    def __init__(self, f: dict, ncol: int, nlev: int, drag_overrides: dict | None = None,
                 nthr: int | None = None, arena: SharedScratchArena | None = None):
        import cupy as cp
        from woof.core import ugwpv1_gsldrag as U, gfs_v17_bind as _bind, gfs_v17_whole_mesh
        self.cp = cp
        self.ncol = int(ncol)
        self.nlev = int(nlev)
        s = "ugwpv1_gsldrag"
        ak = cp.asnumpy(_bind.need(f, "sigma_pressure_hybrid_coordinate_a_coefficient", s))
        bk = cp.asnumpy(_bind.need(f, "sigma_pressure_hybrid_coordinate_b_coefficient", s))
        settings0 = U.GfsV17DragSettings()
        pmb = ak[: self.nlev] + settings0.pref * bk[: self.nlev]
        zu = -7000.0 * np.log(pmb / settings0.pref)
        own_area = cp.asnumpy(_bind.need(f, "cell_area", s))
        area = gfs_v17_whole_mesh.cell_area(own_area)
        self.settings = U.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())), **(drag_overrides or {}))
        # A variable-resolution mesh: each column's own ladder row (U.column_rows; None keeps the one row above).
        self.rows = U.column_rows(np.asarray(own_area).reshape(-1)[: self.ncol], area, drag_overrides)
        self.tables = U.ngw_tables(zu, self.settings)
        self._dev = {name: cp.asarray(getattr(self.tables, name).astype(np.float32)) for name in
                     ("constants", "zci", "zdci", "zcosang", "zsinang", "kvg", "kion")}
        mnt = _bind.get(f, "statistical_measures_of_subgrid_orography_collection_array")
        hprime = _bind.get(f, "standard_deviation_of_subgrid_orography")
        f32 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32)
        self.statics = {
            "var": f32(hprime if hprime is not None else mnt[0]),
            "oc1": f32(mnt[1]), "oa4": f32(mnt[2:6]), "ol4": f32(mnt[6:10]), "elvmax": f32(mnt[13]),
            "varss": f32(mnt[14]), "oc1ss": f32(mnt[15]), "oa4ss": f32(mnt[16:20]), "ol4ss": f32(mnt[20:24]),
        }
        self.geometry = {
            "dx": f32(_bind.need(f, "characteristic_grid_lengthscale", s)),
            "xlat_d": f32(_bind.need(f, "latitude_in_degree", s)),
            "sinlat": f32(_bind.need(f, "sine_of_latitude", s)),
        }
        nwav, nazd = len(self.tables.zci), len(self.tables.zcosang)
        self._use_fast25_ngw = (nwav <= 25 and nazd <= 4 and self.nlev <= 158)
        self._use_fast_ngw = (nwav <= 48 and nazd <= 4 and self.nlev <= 158)
        lp = self.nlev + 2
        if self._use_fast_ngw:
            per_thread = max(9 * lp, 29 * lp)
        else:
            per_thread = max(7 * lp, U.NGW_ARRAYS * lp + 4 * nazd * lp + 3 * nwav * nazd)
        self._arena = arena if arena is not None else SharedScratchArena()
        bytes_per_thr = per_thread * 4
        ncol_r = ((self.ncol + 31) // 32) * 32
        env_raw = os.environ.get("WOOF_UGWP_NTHR", "").strip()
        if nthr is not None:
            want = ((int(nthr) + 31) // 32) * 32
        elif env_raw:
            want = ((int(env_raw) + 31) // 32) * 32
        else:
            budget = self._arena.budget_bytes()
            fit_thr = max(32, (budget // bytes_per_thr) & ~31)
            if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
                want = min(131072, fit_thr)
            else:
                want = min(131072, max(8192, fit_thr))
        if self._arena.cap_bytes is not None and self._arena.cap_bytes > 0:
            cap_fit = max(32, (self._arena.cap_bytes // bytes_per_thr) & ~31)
            want = min(want, cap_fit)
        self.nthr = int(max(32, min(ncol_r, want)))
        self._ws_bytes = per_thread * self.nthr * 4
        self._arena.ensure(self._ws_bytes)
        self._du_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._dv_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._dt_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._zmet = None if self._use_fast25_ngw else cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._zmeti = None if self._use_fast25_ngw else cp.empty((self.nlev + 1, self.ncol), dtype=cp.float32)
        self._slmsk_f32 = None
        self._mod_main, self._mod_aux = _ugwp_fast_modules()
        self._row_args_psl = self._row_args_ngw = ()
        if self.rows is not None:
            self._mod_main = _ugwp_fast_rows_module()
            self._tamp_col = cp.asarray(np.ascontiguousarray(self.rows.tauamp, dtype=np.float32))
            self._dxf_col = cp.asarray(np.ascontiguousarray(self.rows.dx_factor, dtype=np.float32))
            self._row_args_psl, self._row_args_ngw = (self._dxf_col,), (self._tamp_col,)
        self._kpsl = self._mod_main.get_function("gfs_drag_suite_psl")
        if self._use_fast25_ngw:
            self._kngw = self._mod_main.get_function("gfs_ugwpv1_ngw_fast25")
        else:
            self._kngw = self._mod_main.get_function("gfs_ugwpv1_ngw_fast" if self._use_fast_ngw else "gfs_ugwpv1_ngw")
        self._kzmet = self._mod_aux.get_function("gfs_ugwp_zmet_f32")
        self._kpost = self._mod_aux.get_function("gfs_ugwp_combine_and_post_f32")
        self._kpost_v2 = self._mod_aux.get_function("gfs_ugwp_combine_and_post_v2_f32")
        self._kdiag = self._mod_aux.get_function("gfs_ugwp_diag_stress_f32")
        self._t16_psl_active = False
        from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
        # The compacted orographic kernel reads one length factor; with one per column the dense kernel runs.
        if _t16.use_t16_ugwp_psl() and not (self.rows is not None and self.rows.per_column_dx_factor):
            _t16.init_ugwp_psl_t16(self)

    def run_pool_and_post(self, f: dict, dtp: float, dtf: float, do_diag: bool) -> None:
        import cupy as cp
        from woof.core import ugwpv1_gsldrag as U, gfs_v17_bind as _bind
        s = "ugwpv1_gsldrag"
        nc, L, nthr = self.ncol, self.nlev, self.nthr
        u = _bind.need(f, "x_wind", s)
        v = _bind.need(f, "y_wind", s)
        t = _bind.need(f, "air_temperature", s)
        q = _bind.need(f, "specific_humidity", s)
        prsl = _bind.need(f, "air_pressure", s)
        prslk = _bind.need(f, "dimensionless_exner_function", s)
        phil = _bind.need(f, "geopotential", s)
        phii = _bind.need(f, "geopotential_at_interface", s)
        prsi = _bind.need(f, "air_pressure_at_interface", s)
        kpbl = _bind.need(f, "vertical_index_at_top_of_atmosphere_boundary_layer", s)
        hpbl = _bind.need(f, "atmosphere_boundary_layer_thickness", s)
        br1 = _bind.need(f, "bulk_richardson_number_at_lowest_model_level", s)
        slmsk = _bind.need(f, "area_type", s)
        vtype = _bind.need(f, "vegetation_type_classification", s)
        rain = _bind.need(f, "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep", s)
        if slmsk.dtype != cp.float32:
            if self._slmsk_f32 is None:
                self._slmsk_f32 = cp.empty(nc, dtype=cp.float32)
            self._slmsk_f32[...] = slmsk
            slmsk_f = self._slmsk_f32
        else:
            slmsk_f = slmsk
        du_ngw = _bind.need(f, "tendency_of_x_wind_due_to_nonorographic_gravity_wave_drag", s)
        dv_ngw = _bind.need(f, "tendency_of_y_wind_due_to_nonorographic_gravity_wave_drag", s)
        dt_ngw = _bind.need(f, "tendency_of_air_temperature_due_to_nonorographic_gravity_wave_drag", s)
        kdis_ngw = _bind.need(f, "atmosphere_momentum_diffusivity_due_to_nonorographic_gravity_wave_drag", s)
        kdis_gw = _bind.get(f, "atmosphere_momentum_diffusivity_due_to_gravity_wave_drag")
        dusfc = _bind.need(f, "instantaneous_x_stress_due_to_gravity_wave_drag", s)
        dvsfc = _bind.need(f, "instantaneous_y_stress_due_to_gravity_wave_drag", s)
        rdxzb = _bind.need(f, "level_of_dividing_streamline", s)
        tau_ngw = _bind.need(f, "instantaneous_momentum_flux_due_to_nonstationary_gravity_wave", s)
        zngw = _bind.need(f, "height_of_launch_level_of_nonorographic_gravity_waves", s)

        pc = U.GFS_PHYSCONS
        st = self.settings
        sc = self.statics
        gm = self.geometry
        null = np.uint64(0)
        scratch = self._arena.ensure(self._ws_bytes)
        grid = ((nthr + 127) // 128,)
        if getattr(self, "_t16_psl_active", False):
            from woof.core import gfs_v17_pbl_conv_gwd_fast as _t16
            _t16.launch_ugwp_psl_t16(
                self,
                u=u, v=v, t=t, q=q, prsl=prsl, prslk=prslk, phil=phil, prsi=prsi,
                kpbl=kpbl, slmsk_f=slmsk_f, br1=br1, hpbl=hpbl, vtype=vtype,
                dtp=dtp, dusfc=dusfc, dvsfc=dvsfc, rdxzb=rdxzb, scratch=scratch,
            )
        else:
            self._kpsl(grid, (128,), (
                np.int32(nc), np.int32(L), np.int32(nthr),
                u, v, t, q, prsl, prslk, phil, prsi,
                kpbl, sc["var"], sc["oc1"], sc["oa4"], sc["ol4"], sc["varss"], sc["oc1ss"], sc["oa4ss"], sc["ol4ss"],
                sc["elvmax"], slmsk_f, br1, hpbl, vtype, gm["dx"],
                np.float32(dtp), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
                np.float32(pc["fvirt"]), np.float32(pc["pi"]),
                np.float32(st.alpha_fd), np.float32(st.psl_gwd_dx_factor), *self._row_args_psl,
                np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
                self._du_oro, self._dv_oro, self._dt_oro, dusfc, dvsfc, rdxzb,
                null, null, scratch,
            ))
        plane = L * nc
        plane_i = (L + 1) * nc
        if st.do_ugwp_v1:
            d = self._dev
            if self._use_fast25_ngw:
                self._kngw(grid, (128,), (
                    np.int32(nc), np.int32(L), np.int32(nthr), np.int32(len(self.tables.zci)),
                    np.int32(len(self.tables.zcosang)),
                    u, v, t, q, prsl, prslk, phil, prsi, phii,
                    gm["xlat_d"], gm["sinlat"], rain, d["zci"], d["zdci"], d["zcosang"], d["zsinang"],
                    d["kvg"], d["kion"], np.float32(dtp), d["constants"], *self._row_args_ngw,
                    du_ngw, dv_ngw, dt_ngw, kdis_ngw, zngw, tau_ngw, scratch,
                ))
            else:
                rgrav = np.float32(self.tables.named["rgrav"])
                self._kzmet(((plane_i + 255) // 256,), (256,), (
                    np.int64(plane), np.int64(plane_i), rgrav, phil, phii, self._zmet, self._zmeti,
                ))
                self._kngw(grid, (128,), (
                    np.int32(nc), np.int32(L), np.int32(nthr), np.int32(len(self.tables.zci)),
                    np.int32(len(self.tables.zcosang)),
                    u, v, t, q, prsl, prslk, self._zmet, prsi, self._zmeti,
                    gm["xlat_d"], gm["sinlat"], rain, d["zci"], d["zdci"], d["zcosang"], d["zsinang"],
                    d["kvg"], d["kion"], np.float32(dtp), d["constants"], *self._row_args_ngw,
                    du_ngw, dv_ngw, dt_ngw, kdis_ngw, zngw, tau_ngw, scratch,
                ))
        else:
            du_ngw.fill(0); dv_ngw.fill(0); dt_ngw.fill(0); kdis_ngw.fill(0)
        gq = _bind.need(f, "tracer_concentration", s)
        ten_q_pbl = _bind.need(f, "tendency_of_tracer_concentration", s)
        self._kpost_v2(((plane + 255) // 256,), (256,), (
            np.int64(plane), np.int32(gq.shape[0]), np.int32(nc), np.float32(dtp),
            np.float32(dtf), np.int32(1 if do_diag else 0),
            self._du_oro, self._dv_oro, self._dt_oro,
            du_ngw, dv_ngw, dt_ngw,
            kdis_ngw, kdis_gw if kdis_gw is not None else null,
            u, v, t,
            _bind.need(f, "process_split_cumulative_tendency_of_x_wind", s),
            _bind.need(f, "process_split_cumulative_tendency_of_y_wind", s),
            _bind.need(f, "process_split_cumulative_tendency_of_air_temperature", s),
            _bind.need(f, "tendency_of_x_wind", s),
            _bind.need(f, "tendency_of_y_wind", s),
            _bind.need(f, "tendency_of_air_temperature", s),
            gq, ten_q_pbl,
            dusfc, dvsfc,
            f["time_integral_of_x_stress_due_to_gravity_wave_drag"],
            f["time_integral_of_y_stress_due_to_gravity_wave_drag"],
        ))


# ===================================================================================================
# 4. Pure-FP32 Land-Compacted Noah-MP GFS (46,562 / 163,842 = 28.4% -> 3.5x speedup, 0 f64!)
# ===================================================================================================
_NMP_HELPER_SRC = r"""
extern "C" __global__ void nmp_pack_bool_from_i32(const int* __restrict__ src, bool* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (src[i] != 0);
}
extern "C" __global__ void nmp_patch_scalars(
    char* __restrict__ args_bytes, int off_itime, int itime, int off_julian, float julian,
    int off_delt, float delt)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (off_itime >= 0) *(int*)(args_bytes + off_itime) = itime;
        if (off_julian >= 0) *(float*)(args_bytes + off_julian) = julian;
        if (off_delt >= 0) *(float*)(args_bytes + off_delt) = delt;
    }
}
extern "C" __global__ void nmp_prep_step_f32(
    char* __restrict__ args_bytes, int off_itime, int itime, int off_julian, float julian,
    int off_delt, float delt,
    const int* __restrict__ fiter_src, bool* __restrict__ fiter_dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        if (off_itime >= 0) *(int*)(args_bytes + off_itime) = itime;
        if (off_julian >= 0) *(float*)(args_bytes + off_julian) = julian;
        if (off_delt >= 0) *(float*)(args_bytes + off_delt) = delt;
    }
    if (fiter_src && fiter_dst && i < n) fiter_dst[i] = (fiter_src[i] != 0);
}
extern "C" __global__ void nmp_prep_step_box_f32(
    char* __restrict__ args_bytes, int off_itime, int off_julian, int off_delt,
    const GfsStepParamsF32* __restrict__ params,
    const int* __restrict__ fiter_src, bool* __restrict__ fiter_dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        if (off_itime >= 0) *(int*)(args_bytes + off_itime) = params->itime;
        if (off_julian >= 0) *(float*)(args_bytes + off_julian) = params->julian;
        if (off_delt >= 0) *(float*)(args_bytes + off_delt) = params->dt_dyn;
    }
    if (fiter_src && fiter_dst && i < n) fiter_dst[i] = (fiter_src[i] != 0);
}
"""


def narrow_noahmp_f32_source(src: str) -> str:
    """Eliminate residual FP64 statements in noahmp_gfs_gen.cuh for pure-FP32 builds (-DNMP_FP32).

    Keeps noahmp_gfs_gen.cuh and noahmp_gfs.py untouched on disk (preserving AD twin SHA256 pins
    and bit-identical strict/binary64 builds) while narrowing the groundwater `s_node` floor and
    all 13 surface-layer stability helpers (`psih_*`, `psim_*`, `zolrib`) from `double` to `real_t`.
    """
    s_node_old = "s_node = (real_t)(nmp_max<double>((double)(s_node),(double)((double)(RL(0.01)))));"
    s_node_new = "s_node = nmp_max<real_t>(s_node, RL(0.01));"
    if src.count(s_node_old) != 1:
        raise RuntimeError(f"noahmp_gfs f32: expected 1 s_node nmp_max<double>, found {src.count(s_node_old)}")
    src = src.replace(s_node_old, s_node_new, 1)

    for old, new, expected in (
        ("__device__ double ", "__device__ real_t ", 26),
        ("  double _result = 0;\n", "  real_t _result = RL(0.0);\n", 13),
        ("_result = (double)(", "_result = (real_t)(", 18),
    ):
        found = src.count(old)
        if found != expected:
            raise RuntimeError(f"noahmp_gfs f32: expected {expected} occurrence(s) of {old!r}, found {found}")
        src = src.replace(old, new)

    zolrib_max_pairs = (
        (
            "psit2 = (real_t)(nmp_max<double>((double)((logzt-(nmp_lsm::psih_unstable(ms, zol3, psi_opt)-nmp_lsm::psih_unstable(ms, zolt, psi_opt)))),(double)(RL(1.0))));",
            "psit2 = nmp_max<real_t>((real_t)(logzt-(nmp_lsm::psih_unstable(ms, zol3, psi_opt)-nmp_lsm::psih_unstable(ms, zolt, psi_opt))), RL(1.0));",
        ),
        (
            "psix2 = (real_t)(nmp_max<double>((double)((logz0-(nmp_lsm::psim_unstable(ms, zol3, psi_opt)-nmp_lsm::psim_unstable(ms, zol20, psi_opt)))),(double)(RL(1.0))));",
            "psix2 = nmp_max<real_t>((real_t)(logz0-(nmp_lsm::psim_unstable(ms, zol3, psi_opt)-nmp_lsm::psim_unstable(ms, zol20, psi_opt))), RL(1.0));",
        ),
        (
            "psit2 = (real_t)(nmp_max<double>((double)((logzt-(nmp_lsm::psih_stable(ms, zol3, psi_opt)-nmp_lsm::psih_stable(ms, zolt, psi_opt)))),(double)(RL(1.0))));",
            "psit2 = nmp_max<real_t>((real_t)(logzt-(nmp_lsm::psih_stable(ms, zol3, psi_opt)-nmp_lsm::psih_stable(ms, zolt, psi_opt))), RL(1.0));",
        ),
        (
            "psix2 = (real_t)(nmp_max<double>((double)((logz0-(nmp_lsm::psim_stable(ms, zol3, psi_opt)-nmp_lsm::psim_stable(ms, zol20, psi_opt)))),(double)(RL(1.0))));",
            "psix2 = nmp_max<real_t>((real_t)(logz0-(nmp_lsm::psim_stable(ms, zol3, psi_opt)-nmp_lsm::psim_stable(ms, zol20, psi_opt))), RL(1.0));",
        ),
    )
    for old, new in zolrib_max_pairs:
        if src.count(old) != 1:
            raise RuntimeError(f"noahmp_gfs f32: expected 1 zolrib nmp_max<double> line, found {src.count(old)}")
        src = src.replace(old, new, 1)

    for forbidden in ("nmp_max<double>", "double _result", "_result = (double)", "__device__ double "):
        if forbidden in src:
            raise RuntimeError(f"noahmp_gfs f32: residual FP64 token {forbidden!r} remained after narrowing")
    return src


def _build_noahmp_compact_f32_source() -> str:
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    src = (_KDIR / "noahmp_gfs" / "noahmp_gfs_gen.cuh").read_text(encoding="utf-8")
    old_libm = (
        "template <typename T> __device__ __forceinline__ T nmp_tanh(T x) { return ::tanh(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_atan(T x) { return ::atan(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_tan(T x) { return ::tan(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_acos(T x) { return ::acos(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_cos(T x) { return ::cos(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_sin(T x) { return ::sin(x); }\n"
        "template <typename T> __device__ __forceinline__ T nmp_asin(T x) { return ::asin(x); }"
    )
    new_libm = (
        "__device__ __forceinline__ float nmp_tanh(float x) { return ::tanhf(x); }\n"
        "__device__ __forceinline__ float nmp_atan(float x) { return ::atanf(x); }\n"
        "__device__ __forceinline__ float nmp_tan(float x) { return ::tanf(x); }\n"
        "__device__ __forceinline__ float nmp_acos(float x) { return ::acosf(x); }\n"
        "__device__ __forceinline__ float nmp_cos(float x) { return ::cosf(x); }\n"
        "__device__ __forceinline__ float nmp_sin(float x) { return ::sinf(x); }\n"
        "__device__ __forceinline__ float nmp_asin(float x) { return ::asinf(x); }"
    )
    assert old_libm in src, "noahmp_gfs_gen.cuh nmp_* libm block changed"
    src = src.replace(old_libm, new_libm)
    old_fpvs = "struct NmpFpvs { double c1xpvs, c2xpvs; double tbpvs[7501]; };"
    new_fpvs = "struct NmpFpvs { float c1xpvs, c2xpvs; float tbpvs[7501]; };"
    assert old_fpvs in src, "noahmp_gfs_gen.cuh NmpFpvs struct changed"
    src = src.replace(old_fpvs, new_fpvs)
    src = narrow_noahmp_f32_source(src)
    idx = src.rfind('extern "C" __global__ void noahmpdrv_run_kernel(')
    assert idx > 0, "noahmp_gfs_kernel not found"
    orig_entry = src[idx:]
    compact_entry = orig_entry.replace(
        "noahmpdrv_run_kernel(const NmpTables* tb, const NmpFpvs* fp, const NmpDrvArgs* A) {\n"
        "  int col = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (col >= A->im) return;",
        "noahmp_gfs_kernel_compact(const NmpTables* tb, const NmpFpvs* fp, const NmpDrvArgs* A, "
        "const int* __restrict__ active_idx, int n_active) {\n"
        "  int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "  if (tid >= n_active) return;\n"
        "  int col = active_idx[tid];"
    )
    assert "noahmp_gfs_kernel_compact" in compact_entry
    return STEP_PARAMS_CUH + "\n" + src + "\n" + compact_entry + "\n" + _NMP_HELPER_SRC


@cuda_cache(maxsize=None, ready=True)
def _noahmp_compact_f32_module(options: tuple):
    import cupy as cp
    src = _build_noahmp_compact_f32_source()
    flags = ["-std=c++17", "--fmad=true", "-DNMP_FP32", "-diag-suppress=177,550,549"]
    flags += [f"-DNMP_OPT_{k}={v}" for k, v in options]
    from woof.certify.kernel_manifest import record_module
    opts = tuple(flags)
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_noahmp_compact_module", source=src, options=opts, module=mod)
    return mod


class NoahmpGfsCompactF32:
    """Pure-FP32 land-compacted Noah-MP GFS with one-time pointer bind (CUDA-Graph-safe!)."""

    def __init__(self, ncol: int):
        import cupy as cp
        from woof.core import noahmp_gfs_tables as _tables
        self.cp = cp
        self.ncol = int(ncol)
        kdir = _KDIR / "noahmp_gfs"
        self.layout = json.loads((kdir / "noahmp_gfs_layout.json").read_text())
        tm = json.loads((kdir / "noahmp_gfs_table_map.json").read_text())
        tabs = _tables.build_tables(kdir / "noahmptable.tbl", self.layout, tm)
        from woof.core.noahmp_gfs import suite_options
        rec = _tables.pack_tables(_tables.land_tables(tabs, suite_options()), self.layout, fp32=True)
        self.d_tables = cp.asarray(rec.view(np.uint8))
        fp_f64 = _tables.fpvs_table()
        dt_f32 = np.dtype([("c1xpvs", np.float32), ("c2xpvs", np.float32), ("tbpvs", np.float32, (7501,))], align=True)
        fp_rec = np.zeros(1, dtype=dt_f32)
        fp_rec["c1xpvs"] = np.float32(fp_f64["c1"][0])
        fp_rec["c2xpvs"] = np.float32(fp_f64["c2"][0])
        fp_rec["tbpvs"] = fp_f64["tb"][0].astype(np.float32)
        self.d_fpvs = cp.asarray(fp_rec.view(np.uint8))
        from woof.core.noahmp_gfs import announce, suite_options
        opts = suite_options()
        announce(opts)
        self._mod = _noahmp_compact_f32_module(tuple(sorted(opts.items())))
        self._kcompact = self._mod.get_function("noahmp_gfs_kernel_compact")
        self._kbool = self._mod.get_function("nmp_pack_bool_from_i32")
        self._kpatch = self._mod.get_function("nmp_patch_scalars")
        self._kprep = self._mod.get_function("nmp_prep_step_f32")
        self._kprep_box = self._mod.get_function("nmp_prep_step_box_f32")
        self._specs = list(self.layout["drv_args"])
        self._bound = False
        self._d_args = None
        self._errflg = cp.zeros(1, dtype=cp.int32)
        self._bool_bufs: dict[str, object] = {}
        self._bool_src: list[tuple[object, object]] = []
        self._land_idx = None
        self._n_land = 0
        self._off_itime = -1
        self._off_julian = -1
        self._off_delt = -1
        self._keep = {}
        self._bound_sig: tuple = ()
        self._bind_generation = 0

    def invalidate(self) -> None:
        """Force rebind of pointers, dry bool buffer, and land compaction list on next pass."""
        self._bound = False
        self._bound_sig = ()

    def _current_pool_sig(self, f: dict, names: dict, get_fn) -> tuple:
        sig = []
        for spec in self._specs:
            if spec["kind"] != "array":
                continue
            std = names.get(spec["name"].lower())
            a = get_fn(f, std) if std else None
            if a is None:
                sig.append(None)
            else:
                sig.append((int(a.data.ptr), tuple(a.shape), tuple(a.strides), str(a.dtype), bool(a.flags.c_contiguous)))
        return tuple(sig)

    def prepare_for_graph(self, f: dict, names: dict, get_fn, scalar_fn) -> bool:
        """Pre-bind device args (refreshing on ANY live pointer/shape/stride/dtype change) and check contiguous int32 flags."""
        if not self._bound or self._current_pool_sig(f, names, get_fn) != self._bound_sig:
            self._bind_once(f, names, get_fn, scalar_fn)
        cp = self.cp
        for src, _ in self._bool_src:
            if src.dtype != cp.int32 or not src.flags.c_contiguous:
                return False
        return True

    def _bind_once(self, f: dict, names: dict, get_fn, scalar_fn) -> None:
        cp = self.cp
        if self._d_args is not None:
            # Rare live rebind: drain any pending graph/kernel before replacing _d_args/_bool_bufs/_land_idx.
            cp.cuda.Device().synchronize()
        from woof.core import noahmp_gfs as ng
        want = {"real_t": np.float32, "double": np.float32, "int": np.int32, "bool": np.bool_}
        fields = []
        for spec in self._specs:
            nm = spec["name"]
            if spec["kind"] in ("array", "scalar_ptr"):
                fields.append((nm, np.uint64))
            else:
                fields.append((nm, want[spec["ctype"]]))
        struct_dt = np.dtype(fields, align=True)
        rec = np.zeros(1, dtype=struct_dt)
        self._off_itime = struct_dt.fields["itime"][1] if "itime" in struct_dt.fields else -1
        self._off_julian = struct_dt.fields["julian"][1] if "julian" in struct_dt.fields else -1
        self._off_delt = struct_dt.fields["delt"][1] if "delt" in struct_dt.fields else -1

        dry_arr = None
        keep = {}
        bool_src = []
        for spec in self._specs:
            nm = spec["name"]
            std = names.get(nm.lower())
            if spec["kind"] == "array":
                a = get_fn(f, std) if std else None
                if a is None:
                    if spec.get("optional"):
                        continue
                    raise KeyError(f"noahmpdrv: the GFS state has no {std or nm}")
                dt = want[spec["ctype"]]
                if nm == "dry":
                    dry_arr = a
                if a.dtype == dt and a.flags.c_contiguous:
                    ptr_arr = a
                elif dt is np.bool_:
                    buf = cp.empty(a.shape, dtype=cp.bool_)
                    self._bool_bufs[nm] = buf
                    src_i32 = a if (a.dtype == cp.int32 and a.flags.c_contiguous) else cp.ascontiguousarray(a != 0, dtype=cp.int32)
                    self._kbool(((a.size + 255) // 256,), (256,), (src_i32, buf, np.int32(a.size)))
                    if nm != "dry":
                        bool_src.append((a, buf))
                    ptr_arr = buf
                else:
                    raise TypeError(f"NoahmpGfsCompactF32: unexpected non-contiguous/dtype array {nm}: {a.dtype}")
                rec[nm] = ptr_arr.data.ptr
                keep[nm] = ptr_arr
            elif spec["kind"] == "scalar_ptr":
                rec[nm] = self._errflg.data.ptr
            else:
                if nm == "im":
                    rec[nm] = self.ncol
                elif nm == "lsnowl":
                    rec[nm] = ng.LSNOWL
                elif nm == "km":
                    rec[nm] = ng.NSOIL
                else:
                    rec[nm] = scalar_fn(f, std)
        # Validate dry mask size and stage land compaction list BEFORE mutating ANY live binding state!
        land_idx_new = None
        n_land_new = None
        if dry_arr is not None:
            if int(dry_arr.size) != self.ncol:
                raise ValueError(
                    f"NoahmpGfsCompactF32 dry mask size {int(dry_arr.size)} != ncol {self.ncol}"
                )
            dry_np = cp.asnumpy(dry_arr).reshape(-1) != 0
            land_np = np.flatnonzero(dry_np).astype(np.int32)
            land_idx_new = cp.asarray(land_np)
            n_land_new = int(land_np.size)
        d_args_new = cp.asarray(rec.view(np.uint8))
        new_sig = self._current_pool_sig(f, names, get_fn)
        self._d_args = d_args_new
        self._keep = keep
        self._bool_src = bool_src
        self._bound_sig = new_sig
        self._bind_generation += 1
        if land_idx_new is not None:
            self._land_idx = land_idx_new
            self._n_land = n_land_new
        self._bound = True

    def run_pass(self, f: dict, names: dict, intents: dict, get_fn, scalar_fn, d_params=None) -> None:
        cp = self.cp
        if not self._bound or (d_params is None and self._current_pool_sig(f, names, get_fn) != self._bound_sig):
            self._bind_once(f, names, get_fn, scalar_fn)
        else:
            null = np.uint64(0)
            if len(self._bool_src) == 1:
                src, dst = self._bool_src[0]
                n = int(src.size)
                grid = ((n + 255) // 256,)
                if d_params is not None:
                    self._kprep_box(grid, (256,), (
                        self._d_args, np.int32(self._off_itime), np.int32(self._off_julian),
                        np.int32(self._off_delt), d_params, src, dst, np.int32(n),
                    ))
                else:
                    src_i32 = (src if (src.dtype == cp.int32 and src.flags.c_contiguous)
                               else cp.ascontiguousarray(src != 0, dtype=cp.int32))
                    itime = int(scalar_fn(f, names["itime"]))
                    julian = float(scalar_fn(f, names["julian"]))
                    delt = float(scalar_fn(f, names["delt"]))
                    self._kprep(grid, (256,), (
                        self._d_args, np.int32(self._off_itime), np.int32(itime),
                        np.int32(self._off_julian), np.float32(julian),
                        np.int32(self._off_delt), np.float32(delt), src_i32, dst, np.int32(n),
                    ))
            else:
                for src, dst in self._bool_src:
                    src_i32 = (src if (src.dtype == cp.int32 and src.flags.c_contiguous)
                               else cp.ascontiguousarray(src != 0, dtype=cp.int32))
                    self._kbool(((src_i32.size + 255) // 256,), (256,), (src_i32, dst, np.int32(src_i32.size)))
                if d_params is not None:
                    self._kprep_box((1,), (1,), (
                        self._d_args, np.int32(self._off_itime), np.int32(self._off_julian),
                        np.int32(self._off_delt), d_params, null, null, np.int32(0),
                    ))
                else:
                    itime = int(scalar_fn(f, names["itime"]))
                    julian = float(scalar_fn(f, names["julian"]))
                    delt = float(scalar_fn(f, names["delt"]))
                    self._kpatch((1,), (1,), (
                        self._d_args, np.int32(self._off_itime), np.int32(itime),
                        np.int32(self._off_julian), np.float32(julian),
                        np.int32(self._off_delt), np.float32(delt),
                    ))
        if self._n_land > 0:
            self._kcompact(((self._n_land + 127) // 128,), (128,),
                           (self.d_tables, self.d_fpvs, self._d_args, self._land_idx, np.int32(self._n_land)))


# ===================================================================================================
# 5. Active-Sea-Ice Compacted sfc_sice (7,664 / 163,842 = 4.7% -> 21x fewer threads, 0 f64!)
# ===================================================================================================
def _build_sice_compact_f32_source() -> str:
    src = (_KDIR / "gfs_sice_ocean.cu").read_text(encoding="utf-8")
    idx = src.index('extern "C" __global__ void gfs_sfc_sice(')
    end = src.find('extern "C" __global__ void gfs_sfc_ocean(', idx)
    if end < 0: end = len(src)
    sice_fn = src[idx:end]
    compact_fn = sice_fn.replace("void gfs_sfc_sice(", "void gfs_sfc_sice_compact(", 1)
    compact_fn = compact_fn.replace("long long im,", "const int* __restrict__ active_idx, int n_active,", 1)
    compact_fn = compact_fn.replace(
        "long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;",
        "int tid = blockIdx.x * blockDim.x + threadIdx.x; if (tid >= n_active) return; long long i = active_idx[tid]; long long im = 1LL<<60;",
        1,
    )
    compact_fn = compact_fn.replace("const unsigned char* flag_iter,", "const int* flag_iter,", 1)
    assert "gfs_sfc_sice_compact(" in compact_fn and "active_idx[tid]" in compact_fn
    return "#define SIO_T float\n" + src + "\n" + compact_fn


@cuda_cache(maxsize=None, ready=True)
def _sice_compact_f32_kernel():
    import cupy as cp
    src = _build_sice_compact_f32_source()
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true", f"-I{_KDIR}")
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_sice_compact_kernel", source=src, options=opts, module=mod)
    return mod.get_function("gfs_sfc_sice_compact")


class SiceCompactF32:
    """Zero-copy active-sea-ice compacted sfc_sice (runs only on sea-ice columns!)."""

    def __init__(self, f: dict):
        import cupy as cp
        from woof.core import gfs_sice_ocean as so, gfs_v17_bind as _bind
        self.cp = cp
        self._fn = _sice_compact_f32_kernel()
        dev = cp.cuda.Device().id
        self._tb, self._c1, self._c2 = so._table("float32", dev)
        self._const = so._const(np.dtype(np.float32))[()]
        slmsk = cp.asnumpy(_bind.need(f, "sea_land_ice_mask", "sfc_sice"))
        fice = cp.asnumpy(_bind.need(f, "sea_ice_area_fraction_of_sea_area_fraction", "sfc_sice"))
        ice_np = np.flatnonzero((slmsk == 2) | (fice > 0.0)).astype(np.int32)
        self._ice_idx = cp.asarray(ice_np)
        self._n_ice = int(ice_np.size)

    def invalidate(self, f: dict | None = None) -> None:
        """Rebuild active sea-ice column index list (e.g. after restore_state or coupled ocean update)."""
        if f is None:
            return
        from woof.core import gfs_v17_bind as _bind
        cp = self.cp
        slmsk = cp.asnumpy(_bind.need(f, "sea_land_ice_mask", "sfc_sice"))
        fice = cp.asnumpy(_bind.need(f, "sea_ice_area_fraction_of_sea_area_fraction", "sfc_sice"))
        ice_np = np.flatnonzero((slmsk == 2) | (fice > 0.0)).astype(np.int32)
        self._ice_idx = cp.asarray(ice_np)
        self._n_ice = int(ice_np.size)

    def prepare_for_graph(self, f: dict) -> bool:
        """Validate contiguous FP32/int32 SICE pool layouts before capture."""
        if self._n_ice == 0:
            return True
        from woof.core import gfs_sice_ocean as so, gfs_v17_bind as _bind
        cp = self.cp
        s = "sfc_sice"
        names = _bind.local_to_standard(s)
        for nm in so.SICE_IN:
            a = _bind.need(f, names[nm.lower()], s)
            if a.dtype != cp.float32 or not a.flags.c_contiguous:
                return False
        for k in ("flag_iter", "use_lake_model", "islmsk"):
            a = _bind.need(f, names[k], s)
            if a.dtype != cp.int32 or not a.flags.c_contiguous:
                return False
        tiice = _bind.need(f, names["tiice"], s)
        if tiice.dtype != cp.float32 or not tiice.flags.c_contiguous or tiice.shape[0] < 2:
            return False
        for nm in so.SICE_INOUT:
            if nm in ("tiice1", "tiice2"):
                continue
            a = _bind.need(f, names[nm.lower()], s)
            if a.dtype != cp.float32 or not a.flags.c_contiguous:
                return False
        return True

    def run_pass(self, f: dict) -> None:
        if self._n_ice == 0:
            return
        from woof.core import gfs_sice_ocean as so, gfs_v17_bind as _bind
        s = "sfc_sice"
        names = _bind.local_to_standard(s)
        ins = [_bind.need(f, names[nm.lower()], s) for nm in so.SICE_IN]
        fl = [_bind.need(f, names["flag_iter"], s),
              _bind.need(f, names["use_lake_model"], s),
              _bind.need(f, names["islmsk"], s)]
        tiice = _bind.need(f, names["tiice"], s)
        io = [tiice[0] if nm == "tiice1" else (tiice[1] if nm == "tiice2" else _bind.need(f, names[nm.lower()], s)) for nm in so.SICE_INOUT]
        delt = np.float32(_bind.scalar(f, names["delt"]))
        thsfc_loc = np.int32(bool(_bind.scalar(f, names["thsfc_loc"])))
        self._fn(((self._n_ice + 127) // 128,), (128,), (
            self._ice_idx, np.int32(self._n_ice), self._const, delt, thsfc_loc,
            self._tb, self._c1, self._c2, *ins, *fl, *io,
        ))


# ===================================================================================================
# 6. Pure-FP32 Direct-Pool GFS_MP_generic_post + maximum_hourly_diagnostics (0 f64, 0 copies!)
# ===================================================================================================
_MP_POST_F32_SRC = r"""
__device__ __forceinline__ float gfs_wet_bulb_f32(float t, float td, float p_sfc) {
    const float gamma_const = 0.00066f;
    float p_hpa = (p_sfc > 2000.0f) ? __fdiv_rn(p_sfc, 100.0f) : p_sfc;
    float e_actual = 6.112f * expf((17.67f * td) / (td + 243.5f));
    float tw = 0.5f * (t + td);
    for (int iter = 1; iter <= 5; ++iter) {
        float d = tw + 243.5f;
        float es_tw = 6.112f * expf((17.67f * tw) / d);
        float f = (es_tw - e_actual) + (gamma_const * p_hpa) * (tw - t);
        float f_prime = (es_tw * (17.67f * 243.5f)) / (d * d) + (gamma_const * p_hpa);
        float delta = f / f_prime;
        tw = tw - delta;
        tw = fminf(fmaxf(tw, td), t);
        if (fabsf(delta) < 0.001f) break;
    }
    return tw;
}

__device__ __forceinline__ float gfs_mp_generic_post_col_f32(
    int i, int ncol, int levs, int nncl, int ntcw_idx, int nbuckets,
    float dtp, float dtf, float frain, float rainmin, float con_g, float con_t0c, int do_diag,
    const float* __restrict__ rain_m_in, const float* __restrict__ sr_in,
    const float* __restrict__ snow_m_in, const float* __restrict__ graupel_m_in,
    const float* __restrict__ ice_m_in, const float* __restrict__ rain0_m_in,
    const float* __restrict__ rainc, const float* __restrict__ tsfc,
    const float* __restrict__ t2m, const float* __restrict__ dpt2m,
    const float* __restrict__ u10m, const float* __restrict__ v10m,
    const float* __restrict__ lsmask, const float* __restrict__ prsl,
    const float* __restrict__ del, const float* __restrict__ gq0,
    const float* __restrict__ phil, const float* __restrict__ gt0, const int* __restrict__ htop,
    float* __restrict__ refl_10cm,
    float* __restrict__ p_rain1, float* __restrict__ p_rain0, float* __restrict__ p_snow0,
    float* __restrict__ p_graupel0, float* __restrict__ p_ice0, float* __restrict__ p_sr,
    float* __restrict__ rain_out, float* __restrict__ tprcp_out, float* __restrict__ ice_out,
    float* __restrict__ snow_out, float* __restrict__ graupel_out, float* __restrict__ srflag_out,
    float* __restrict__ pwat_out,
    float* const* __restrict__ prv_ptrs,
    float* const* __restrict__ acc_ptrs,
    float* __restrict__ cnvprcpb, float* __restrict__ totprcpb)
{
    long long plane = (long long)levs * ncol;

    float rain1 = fmaxf(rain_m_in[i], 0.0f);
    float snow0 = snow_m_in ? fmaxf(snow_m_in[i], 0.0f) : 0.0f;
    float graupel0 = graupel_m_in ? fmaxf(graupel_m_in[i], 0.0f) : 0.0f;
    float ice0 = ice_m_in ? fmaxf(ice_m_in[i], 0.0f) : 0.0f;
    float rain0 = rain0_m_in ? fmaxf(rain0_m_in[i], 0.0f) : fmaxf(rain1 - snow0 - graupel0 - ice0, 0.0f);
    float sr_v = sr_in[i];
    p_rain1[i] = rain1; p_rain0[i] = rain0; p_snow0[i] = snow0;
    p_graupel0[i] = graupel0; p_ice0[i] = ice0; p_sr[i] = sr_v;

    // :204
    float rc = rainc[i];
    float r = rc + frain * rain1;
    rain_out[i] = r;

    // :209-251 convective reflectivity merged into TEMPO's (exact stock search direction & -20 dBZ floor)
    int ht = htop[i];
    if (refl_10cm != nullptr && rc > 0.0f && ht > 0 && ht <= levs) {
        float onebg = 1.0f / con_g;
        float zfrz = phil[i] * onebg;
        bool lfrz = true;
        for (int k = levs; k >= 1; --k) {
            long long ik = (long long)(k - 1) * ncol + i;
            if (gt0[ik] >= con_t0c && lfrz) { zfrz = phil[ik] * onebg; lfrz = false; }
        }
        float ztop = phil[(long long)(ht - 1) * ncol + i] * onebg;
        float factor = -2.0f / fmaxf(1000.0f, ztop - zfrz);
        float cuprate = (rc * 3.6e6f) / dtp;
        float ze_conv0 = 300.0f * powf(cuprate, 1.4f);
        for (int k = 1; k <= ht; ++k) {
            long long ik = (long long)(k - 1) * ncol + i;
            float delz = phil[ik] * onebg - zfrz;
            float fctz = (delz < 0.0f) ? 1.0f : powf(10.0f, factor * delz);
            float ze_conv = fctz * ze_conv0;
            float ze_mp = powf(10.0f, 0.1f * refl_10cm[ik]);
            refl_10cm[ik] = fmaxf(-20.0f, 10.0f * log10f(ze_mp + ze_conv));
        }
    }

    // :358-362 time-step precipitation for the land model
    float tp = fmaxf(0.0f, r);
    float gr = frain * graupel0;
    float ic = frain * ice0;
    float sn = frain * snow0;
    tprcp_out[i] = tp;
    graupel_out[i] = gr;
    ice_out[i] = ic;
    snow_out[i] = sn;

    // :368-384 Noah-MP: this step's amounts and rates (explicit total rain1; rate = 1/(dtp*0.001))
    float rcp = rc;
    float rnp = frain * rain1;
    prv_ptrs[0][i] = rcp;
    prv_ptrs[1][i] = rnp;
    prv_ptrs[2][i] = ic;
    prv_ptrs[3][i] = sn;
    prv_ptrs[4][i] = gr;
    float tem = 1.0f / (dtp * 0.001f);
    prv_ptrs[5][i] = tem * rcp;
    prv_ptrs[6][i] = tem * rnp;
    prv_ptrs[7][i] = tem * ic;
    prv_ptrs[8][i] = tem * sn;
    prv_ptrs[9][i] = tem * gr;

    // :497-517 snow ratio for the land model (lsm /= lsm_ruc).
    // Exact IEEE-754 float32 threshold for binary64 (double)tsfc >= 273.15:
    // float(273.15) == 273.149993896484375 < 273.15, so (double)x >= 273.15 <=> x >= 273.1500244140625f (0 .f64!).
    const float t0c_sr_ge = 273.1500244140625f;
    float sr_out = 0.0f;
    float csnow = (tsfc[i] >= t0c_sr_ge) ? 0.0f : rc;
    float total = (((snow0 + ice0) + graupel0) + rain0) + rc;
    if (total > rainmin) {
        sr_out = (((snow0 + ice0) + graupel0) + csnow) / total;
    }
    srflag_out[i] = sr_out;

    // :254-298 & :547-562 freezing rain (wet-bulb ILR), snow/graupel & diagnostic accumulations (lssav)
    if (do_diag) {
        // Exact 2-part float32 Dekker subtraction of 273.15 = 273.149993896484375f + 6.103515625e-6f (0 .f64!):
        // preserves sign at the exact float32(273.15) boundary (273.149993896484375 - 273.15 == -6.103515625e-6 < 0).
        const float t0c_hi = 273.149993896484375f;
        const float t0c_lo = 6.103515625e-6f;
        float t2_c = (t2m[i] - t0c_hi) - t0c_lo;
        float td_c = (dpt2m[i] - t0c_hi) - t0c_lo;
        float twet = gfs_wet_bulb_f32(t2_c, td_c, prsl[i]);
        if (twet < -7.0f) twet = -7.0f;
        float frampr = ((rain0 * 39.37f) * 3600.0f) / dtp;
        float u10 = u10m[i], v10 = v10m[i];
        float framv10m = sqrtf(u10 * u10 + v10 * v10) * 1.944f;
        if ((int)roundf(lsmask[i]) == 1 && twet < 0.0f && frampr > 0.01f) {
            float ILRp = 0.1395f * powf(frampr, -0.541f);
            float ILRt = (-0.0071f * (twet * twet * twet) - 0.1039f * (twet * twet) - 0.3904f * twet) + 0.5545f;
            float ILRv = (0.0014f * (framv10m * framv10m) + 0.0027f * framv10m) + 0.7574f;
            float ILR;
            if (twet > -0.35f)         ILR = (0.7f * ILRp + 0.29f * ILRt) + 0.01f * ILRv;
            else if (framv10m > 12.0f) ILR = (0.73f * ILRp + 0.01f * ILRt) + 0.26f * ILRv;
            else                       ILR = (0.79f * ILRp + 0.2f * ILRt) + 0.01f * ILRv;
            ILR = fmaxf(0.0f, fminf(ILR, 2.0f));
            float frzr_inc = ILR * rain0;
            acc_ptrs[0][i] += frzr_inc;
            acc_ptrs[1][i] += frzr_inc;
        }
        acc_ptrs[4][i] += snow0;
        acc_ptrs[5][i] += snow0;
        acc_ptrs[2][i] += graupel0;
        acc_ptrs[3][i] += graupel0;
        acc_ptrs[6][i] += rc;
        acc_ptrs[7][i] += r;
        acc_ptrs[8][i] += ic;
        acc_ptrs[9][i] += sn;
        acc_ptrs[10][i] += gr;
        acc_ptrs[11][i] += ic;
        acc_ptrs[12][i] += sn;
        acc_ptrs[13][i] += gr;
        for (int b = 0; b < nbuckets; ++b) {
            long long bi = (long long)b * ncol + i;
            cnvprcpb[bi] += rc;
            totprcpb[bi] += r;
        }
    }

    // :610-628 precipitable water
    float pw = 0.0f;
    for (int k = 0; k < levs; ++k) {
        long long ik = (long long)k * ncol + i;
        float w = 0.0f;
        for (int c = 0; c < nncl; ++c) {
            w += gq0[(long long)(ntcw_idx + c) * plane + ik];
        }
        pw += del[ik] * (gq0[ik] + w);
    }
    pwat_out[i] = pw * (1.0f / con_g);
    return r;
}

__device__ __forceinline__ void gfs_maximum_hourly_col_f32(
    int i, int reset, float dtp,
    float u, float v, float pgr_i, float gt0_0_i, float t2, float q2, float rain_i,
    float* __restrict__ spd10max, float* __restrict__ u10max, float* __restrict__ v10max,
    float* __restrict__ t02max, float* __restrict__ t02min,
    float* __restrict__ rh02max, float* __restrict__ rh02min, float* __restrict__ pratemax)
{
    const float PQ0 = 379.90516f, A2A = 17.2693882f, A3 = 273.16f, A4 = 35.86f, RHmin = 1.0e-6f;
    if (reset) {
        spd10max[i] = -999.0f; u10max[i] = -999.0f; v10max[i] = -999.0f;
        t02max[i] = -999.0f; t02min[i] = 999.0f;
        rh02max[i] = -999.0f; rh02min[i] = 999.0f;
        pratemax[i] = 0.0f;
    }
    float tem = sqrtf(u * u + v * v);
    if (tem > spd10max[i]) { spd10max[i] = tem; u10max[i] = u; v10max[i] = v; }
    float pshltr = pgr_i * expf(-0.068283f / gt0_0_i);
    float QCQ = (PQ0 / pshltr) * expf((A2A * (t2 - A3)) / (t2 - A4));
    float rh02 = q2 / QCQ;
    if (rh02 > 1.0f) rh02 = 1.0f;
    if (rh02 < RHmin) rh02 = RHmin;
    rh02max[i] = fmaxf(rh02max[i], rh02);
    rh02min[i] = fminf(rh02min[i], rh02);
    t02max[i] = fmaxf(t02max[i], t2);
    t02min[i] = fminf(t02min[i], t2);
    pratemax[i] = fmaxf(pratemax[i], (3.6e6f / dtp) * rain_i);
}

extern "C" __global__ void gfs_mp_generic_post_pool_f32(
    int ncol, int levs, int nncl, int ntcw_idx, int nbuckets,
    float dtp, float dtf, float frain, float rainmin, float con_g, float con_t0c, int do_diag,
    const float* __restrict__ rain_m_in, const float* __restrict__ sr_in,
    const float* __restrict__ snow_m_in, const float* __restrict__ graupel_m_in,
    const float* __restrict__ ice_m_in, const float* __restrict__ rain0_m_in,
    const float* __restrict__ rainc, const float* __restrict__ tsfc,
    const float* __restrict__ t2m, const float* __restrict__ dpt2m,
    const float* __restrict__ u10m, const float* __restrict__ v10m,
    const float* __restrict__ lsmask, const float* __restrict__ prsl,
    const float* __restrict__ del, const float* __restrict__ gq0,
    const float* __restrict__ phil, const float* __restrict__ gt0, const int* __restrict__ htop,
    float* __restrict__ refl_10cm,
    float* __restrict__ p_rain1, float* __restrict__ p_rain0, float* __restrict__ p_snow0,
    float* __restrict__ p_graupel0, float* __restrict__ p_ice0, float* __restrict__ p_sr,
    float* __restrict__ rain_out, float* __restrict__ tprcp_out, float* __restrict__ ice_out,
    float* __restrict__ snow_out, float* __restrict__ graupel_out, float* __restrict__ srflag_out,
    float* __restrict__ pwat_out,
    float* const* __restrict__ prv_ptrs,
    float* const* __restrict__ acc_ptrs,
    float* __restrict__ cnvprcpb, float* __restrict__ totprcpb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    gfs_mp_generic_post_col_f32(
        i, ncol, levs, nncl, ntcw_idx, nbuckets, dtp, dtf, frain, rainmin, con_g, con_t0c, do_diag,
        rain_m_in, sr_in, snow_m_in, graupel_m_in, ice_m_in, rain0_m_in,
        rainc, tsfc, t2m, dpt2m, u10m, v10m, lsmask, prsl, del, gq0, phil, gt0, htop, refl_10cm,
        p_rain1, p_rain0, p_snow0, p_graupel0, p_ice0, p_sr,
        rain_out, tprcp_out, ice_out, snow_out, graupel_out, srflag_out, pwat_out,
        prv_ptrs, acc_ptrs, cnvprcpb, totprcpb);
}

extern "C" __global__ void gfs_maximum_hourly_pool_f32(
    int ncol, int reset, float dtp,
    const float* __restrict__ u10m, const float* __restrict__ v10m,
    const float* __restrict__ pgr, const float* __restrict__ gt0_0,
    const float* __restrict__ t2m, const float* __restrict__ q2m,
    const float* __restrict__ rain,
    float* __restrict__ spd10max, float* __restrict__ u10max, float* __restrict__ v10max,
    float* __restrict__ t02max, float* __restrict__ t02min,
    float* __restrict__ rh02max, float* __restrict__ rh02min, float* __restrict__ pratemax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    gfs_maximum_hourly_col_f32(
        i, reset, dtp, u10m[i], v10m[i], pgr[i], gt0_0[i], t2m[i], q2m[i], rain[i],
        spd10max, u10max, v10max, t02max, t02min, rh02max, rh02min, pratemax);
}

extern "C" __global__ void gfs_mp_post_and_hourly_f32(
    int ncol, int levs, int nncl, int ntcw_idx, int nbuckets,
    float dtp, float dtf, float frain, float rainmin, float con_g, float con_t0c,
    int do_diag, int hourly_reset,
    const float* __restrict__ rain_m_in, const float* __restrict__ sr_in,
    const float* __restrict__ snow_m_in, const float* __restrict__ graupel_m_in,
    const float* __restrict__ ice_m_in, const float* __restrict__ rain0_m_in,
    const float* __restrict__ rainc, const float* __restrict__ tsfc,
    const float* __restrict__ t2m, const float* __restrict__ dpt2m,
    const float* __restrict__ q2m, const float* __restrict__ pgr,
    const float* __restrict__ u10m, const float* __restrict__ v10m,
    const float* __restrict__ lsmask, const float* __restrict__ prsl,
    const float* __restrict__ del, const float* __restrict__ gq0,
    const float* __restrict__ phil, const float* __restrict__ gt0, const int* __restrict__ htop,
    float* __restrict__ refl_10cm,
    float* __restrict__ p_rain1, float* __restrict__ p_rain0, float* __restrict__ p_snow0,
    float* __restrict__ p_graupel0, float* __restrict__ p_ice0, float* __restrict__ p_sr,
    float* __restrict__ rain_out, float* __restrict__ tprcp_out, float* __restrict__ ice_out,
    float* __restrict__ snow_out, float* __restrict__ graupel_out, float* __restrict__ srflag_out,
    float* __restrict__ pwat_out,
    float* const* __restrict__ prv_ptrs,
    float* const* __restrict__ acc_ptrs,
    float* __restrict__ cnvprcpb, float* __restrict__ totprcpb,
    float* __restrict__ spd10max, float* __restrict__ u10max, float* __restrict__ v10max,
    float* __restrict__ t02max, float* __restrict__ t02min,
    float* __restrict__ rh02max, float* __restrict__ rh02min, float* __restrict__ pratemax)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    float r = gfs_mp_generic_post_col_f32(
        i, ncol, levs, nncl, ntcw_idx, nbuckets, dtp, dtf, frain, rainmin, con_g, con_t0c, do_diag,
        rain_m_in, sr_in, snow_m_in, graupel_m_in, ice_m_in, rain0_m_in,
        rainc, tsfc, t2m, dpt2m, u10m, v10m, lsmask, prsl, del, gq0, phil, gt0, htop, refl_10cm,
        p_rain1, p_rain0, p_snow0, p_graupel0, p_ice0, p_sr,
        rain_out, tprcp_out, ice_out, snow_out, graupel_out, srflag_out, pwat_out,
        prv_ptrs, acc_ptrs, cnvprcpb, totprcpb);
    gfs_maximum_hourly_col_f32(
        i, hourly_reset, dtp, u10m[i], v10m[i], pgr[i], gt0[i], t2m[i], q2m[i], r,
        spd10max, u10max, v10max, t02max, t02min, rh02max, rh02min, pratemax);
}
"""


@cuda_cache(maxsize=None, ready=True)
def _mp_post_f32_module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true")
    mod = cp.RawModule(code=_MP_POST_F32_SRC, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_mp_post_f32_module", source=_MP_POST_F32_SRC, options=opts, module=mod)
    return mod


def _f32_ge_threshold(val_f64: float) -> np.float32:
    """Exact float32 threshold T_f32 such that ``x_f32 >= T_f32`` iff ``float64(x_f32) >= val_f64`` (0 .f64 ops!)."""
    lo = np.float32(val_f64)
    if float(lo) < float(val_f64):
        return np.nextafter(lo, np.float32(np.inf))
    return lo


class MpPostGfsF32:
    """Zero-copy pure-FP32 after_microphysics (GFS_MP_generic_post + maximum_hourly_diagnostics)."""

    def __init__(self, f: dict, ncol: int, nlev: int):
        import cupy as cp
        from woof.core import gfs_mp_post as mp_post, gfs_v17_bind as _bind
        self.cp = cp
        self.ncol = int(ncol)
        self.nlev = int(nlev)
        mod = _mp_post_f32_module()
        self._kpost = mod.get_function("gfs_mp_generic_post_pool_f32")
        self._kmax = mod.get_function("gfs_maximum_hourly_pool_f32")
        self._kfused = mod.get_function("gfs_mp_post_and_hourly_f32")
        self._prv_ptrs = None
        self._acc_ptrs = None
        self._ptrs_key = None
        self._last_done = cp.cuda.Event(disable_timing=True)
        self._has_pending = False
        self._ensure_ptr_tables(f)

    def _ensure_ptr_tables(self, f: dict) -> None:
        from woof.core import gfs_mp_post as mp_post, gfs_v17_bind as _bind
        cp = self.cp
        n = _bind.local_to_standard("GFS_MP_generic_post")
        s = "GFS_MP_generic_post"
        prv = tuple(int(_bind.need(f, n[k], s).data.ptr) for k in mp_post.PRV)
        acc = tuple(int(_bind.need(f, n[k], s).data.ptr) for k in mp_post.ACC)
        key = (prv, acc)
        if key != self._ptrs_key:
            # Drain any pending MP kernel launch BEFORE releasing the previous pointer tables!
            if self._has_pending:
                self._last_done.synchronize()
                self._has_pending = False
            self._prv_ptrs = cp.asarray(np.array(prv, dtype=np.uint64))
            self._acc_ptrs = cp.asarray(np.array(acc, dtype=np.uint64))
            self._ptrs_key = key

    def run(self, host, *, rain_m, frozen_fraction, snow_m=None, graupel_m=None, ice_m=None,
            rain0_m=None, refl_10cm=None) -> None:
        from woof.core import gfs_mp_post as mp_post, gfs_v17_bind as _bind
        cp = self.cp
        f = host.f
        self._ensure_ptr_tables(f)
        n = _bind.local_to_standard("GFS_MP_generic_post")
        s = "GFS_MP_generic_post"
        nm = _bind.local_to_standard("maximum_hourly_diagnostics")
        sm = "maximum_hourly_diagnostics"
        null = np.uint64(0)
        f32c = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32)).reshape(-1)
        rain_a = f32c(rain_m)
        sr_a = f32c(frozen_fraction)
        snow_a = f32c(snow_m) if snow_m is not None else null
        graupel_a = f32c(graupel_m) if graupel_m is not None else null
        ice_a = f32c(ice_m) if ice_m is not None else null
        rain0_a = f32c(rain0_m) if rain0_m is not None else null
        refl_a = cp.ascontiguousarray(cp.asarray(refl_10cm, dtype=cp.float32)) if refl_10cm is not None else null
        ntcw = int(_bind.scalar(f, "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array", 2))
        nncl = int(_bind.scalar(f, "number_of_condensate_species", 5))
        cnv_b = _bind.need(f, n["cnvprcpb"], s)
        tot_b = _bind.need(f, n["totprcpb"], s)
        nbuckets = int(cnv_b.shape[0]) if cnv_b.ndim == 2 else 1
        do_diag = 1 if bool(_bind.scalar(f, "flag_for_diagnostics", True)) else 0
        reset = 1 if mp_post.hourly_reset_due(host.kdt, host.dt) else 0
        f["flag_reset_maximum_hourly_fields"] = 1 if reset else 0
        grid = ((self.ncol + 127) // 128,)
        self._kfused(grid, (128,), (
            np.int32(self.ncol), np.int32(self.nlev), np.int32(nncl), np.int32(ntcw - 1), np.int32(nbuckets),
            np.float32(host.dt), np.float32(host.dt), np.float32(1.0),
            np.float32(_bind.scalar(f, "lwe_thickness_of_minimum_rain_amount", 1.0e-13)),
            np.float32(_bind.scalar(f, "gravitational_acceleration", 9.80665)),
            _f32_ge_threshold(float(_bind.scalar(f, "temperature_at_zero_celsius", 273.15))),
            np.int32(do_diag), np.int32(reset),
            rain_a, sr_a, snow_a, graupel_a, ice_a, rain0_a,
            _bind.need(f, n["rainc"], s), _bind.need(f, n["tsfc"], s),
            _bind.need(f, n["t2m"], s), _bind.need(f, n["dpt2m"], s),
            _bind.need(f, nm["q2m"], sm), _bind.need(f, nm["pgr"], sm),
            _bind.need(f, n["u10m"], s), _bind.need(f, n["v10m"], s),
            _bind.need(f, n["lsmask"], s), _bind.need(f, n["prsl"], s),
            _bind.need(f, n["del"], s), _bind.need(f, "tracer_concentration", s),
            _bind.need(f, n["phil"], s), _bind.need(f, n["gt0"], s), _bind.need(f, n["htop"], s),
            refl_a,
            _bind.need(f, "lwe_thickness_of_explicit_precipitation_amount", s),
            _bind.need(f, "lwe_thickness_of_explicit_rain_amount", s),
            _bind.need(f, "lwe_thickness_of_snow_amount", s),
            _bind.need(f, "lwe_thickness_of_graupel_amount", s),
            _bind.need(f, "lwe_thickness_of_ice_amount", s),
            _bind.need(f, "ratio_of_snowfall_to_rainfall", s),
            _bind.need(f, n["rain"], s), _bind.need(f, n["tprcp"], s),
            _bind.need(f, n["ice"], s), _bind.need(f, n["snow"], s),
            _bind.need(f, n["graupel"], s), _bind.need(f, n["srflag"], s),
            _bind.need(f, n["pwat"], s),
            self._prv_ptrs, self._acc_ptrs, cnv_b, tot_b,
            *(_bind.need(f, nm[k], sm) for k in mp_post.MAX),
        ))
        self._last_done.record(cp.cuda.get_current_stream())
        self._has_pending = True


# ===================================================================================================
# 7. Fused Interstitial / Photochem-Only-F32 / Bookkeeping Kernels (0 f64, minimal HBM traffic!)
# ===================================================================================================
_FUSED_INTER_SRC = r"""
extern "C" __global__ void gfs_pbl_post_fused_f32(
    long long plane, int ntrac, int ncol, float dtf, int do_diag,
    float* __restrict__ acc_t, const float* __restrict__ ten_t, float* __restrict__ t_pbl_out,
    float* __restrict__ acc_u, const float* __restrict__ ten_u,
    float* __restrict__ acc_v, const float* __restrict__ ten_v,
    float* __restrict__ acc_q, const float* __restrict__ ten_q, float* __restrict__ q_pbl_out,
    const float* __restrict__ hffac, const float* __restrict__ du, const float* __restrict__ dv,
    const float* __restrict__ dts, const float* __restrict__ dqs,
    float* __restrict__ cum_du, float* __restrict__ cum_dv,
    float* __restrict__ inst_du, float* __restrict__ inst_dv,
    float* __restrict__ inst_sh, float* __restrict__ inst_lh,
    float* __restrict__ cum_sh, float* __restrict__ cum_lh)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < plane) {
        float tt = ten_t[idx];
        acc_t[idx] += tt;
        t_pbl_out[idx] = tt;
        acc_u[idx] += ten_u[idx];
        acc_v[idx] += ten_v[idx];
        float tq0 = ten_q[idx];
        acc_q[idx] += tq0;
        q_pbl_out[idx] = tq0;
        for (int n = 1; n < ntrac; ++n) {
            long long o = (long long)n * plane + idx;
            acc_q[o] += ten_q[o];
        }
    }
    if (do_diag && idx < ncol) {
        float u = du[idx], v = dv[idx], ti = dts[idx] * hffac[idx], lh = dqs[idx];
        cum_du[idx] += u * dtf;
        cum_dv[idx] += v * dtf;
        inst_du[idx] = u;
        inst_dv[idx] = v;
        inst_sh[idx] = ti;
        inst_lh[idx] = lh;
        cum_sh[idx] += ti * dtf;
        cum_lh[idx] += lh * dtf;
    }
}

extern "C" __global__ void gfs_photochem_post_2tr_f32(
    long long plane, float dtp, int ntoz, int ntqv,
    float* __restrict__ gq0, float* __restrict__ ten_q)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    long long ooz = (long long)ntoz * plane + idx;
    long long oqv = (long long)ntqv * plane + idx;
    gq0[ooz] += dtp * ten_q[ooz];
    gq0[oqv] += dtp * ten_q[oqv];
    ten_q[ooz] = 0.0f;
    ten_q[oqv] = 0.0f;
}

extern "C" __global__ void gfs_interstitial_2_fused_f32(
    int ncol, float dtf, int do_diag,
    const float* __restrict__ xcosz, const float* __restrict__ dsw,
    float* __restrict__ sun,
    const float* __restrict__ frland, const float* __restrict__ cice,
    const float* __restrict__ ulw_lnd, const float* __restrict__ ulw_ice, const float* __restrict__ ulw_wat,
    const float* __restrict__ dlw, const float* __restrict__ ps,
    float* __restrict__ ulw_out, float* __restrict__ cum_dlw, float* __restrict__ cum_ulw,
    float* __restrict__ cum_ps, float* __restrict__ ctei)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    if (do_diag) {
        float cz = xcosz[i];
        if (cz >= 0.0001f && (dsw[i] / cz) >= 120.0f) sun[i] += dtf;
        float fl = frland[i];
        float om = 1.0f - fl;
        float tm = om * cice[i];
        float ulw = ulw_lnd[i] * fl + ulw_ice[i] * tm + ulw_wat[i] * (om - tm);
        ulw_out[i] = ulw;
        cum_dlw[i] += dlw[i] * dtf;
        cum_ulw[i] += ulw * dtf;
        cum_ps[i] += ps[i] * dtf;
    }
    ctei[i] = 10.0f;
}

extern "C" __global__ void gfs_interstitial_3_fused_f32(
    int ncol, int nlev, int ntcw_idx, int ntiw_idx, int ntrans,
    const int* __restrict__ trmap,
    float rb, float rp, float rt, float rm,
    const float* __restrict__ gq0, const float* __restrict__ gt0,
    const int* __restrict__ kpbl, const float* __restrict__ prslk,
    const float* __restrict__ w1, const float* __restrict__ w2,
    float* __restrict__ clw, float* __restrict__ rhc,
    float* __restrict__ t_save, float* __restrict__ qi_save)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    long long plane = (long long)nlev * ncol;
    int kk = kpbl[i] > 10 ? kpbl[i] - 1 : 9;
    if (kk >= nlev) kk = nlev - 1;
    float pk = prslk[(long long)kk * ncol + i];
    float inv_1mpk = 1.0f / (1.0f - pk);
    float inv_pk = 1.0f / pk;
    float ww1 = w1[i], ww2 = w2[i];
    for (int k = 0; k < nlev; ++k) {
        long long idx = (long long)k * ncol + i;
        float qi = gq0[(long long)ntiw_idx * plane + idx];
        float qc = gq0[(long long)ntcw_idx * plane + idx];
        clw[idx] = qi;
        clw[plane + idx] = qc;
        t_save[idx] = gt0[idx];
        qi_save[idx] = qi;
        for (int j = 0; j < ntrans; ++j) {
            clw[(long long)(j + 2) * plane + idx] = gq0[(long long)(trmap[j] - 1) * plane + idx];
        }
        float pr = prslk[idx];
        float tem = (k < kk)
            ? (rb - (rb - rp) * (1.0f - pr) * inv_1mpk)
            : (rp - (rp - rt) * (pk - pr) * inv_pk);
        tem = rm * ww1 + tem * ww2;
        rhc[idx] = fminf(1.0f, fmaxf(0.0f, tem));
    }
}

extern "C" __global__ void gfs_dcyc_surf_pack_f32(
    int ncol, const int* __restrict__ dry, const int* __restrict__ icy, const int* __restrict__ wet,
    int* __restrict__ surf_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ncol) surf_out[i] = (dry[i] != 0 ? 1 : 0) + (icy[i] != 0 ? 2 : 0) + (wet[i] != 0 ? 4 : 0);
}

// V2 PBL post: skips acc_q completely (UGWP V2 consumes ten_q directly; acc_q stays 0.0f!).
extern "C" __global__ void gfs_pbl_post_fused_v2_f32(
    long long plane, int ncol, float dtf, int do_diag,
    float* __restrict__ acc_t, const float* __restrict__ ten_t, float* __restrict__ t_pbl_out,
    float* __restrict__ acc_u, const float* __restrict__ ten_u,
    float* __restrict__ acc_v, const float* __restrict__ ten_v,
    const float* __restrict__ ten_q0, float* __restrict__ q_pbl_out,
    const float* __restrict__ hffac, const float* __restrict__ du, const float* __restrict__ dv,
    const float* __restrict__ dts, const float* __restrict__ dqs,
    float* __restrict__ cum_du, float* __restrict__ cum_dv,
    float* __restrict__ inst_du, float* __restrict__ inst_dv,
    float* __restrict__ inst_sh, float* __restrict__ inst_lh,
    float* __restrict__ cum_sh, float* __restrict__ cum_lh)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < plane) {
        float tt = ten_t[idx];
        acc_t[idx] += tt;
        t_pbl_out[idx] = tt;
        acc_u[idx] += ten_u[idx];
        acc_v[idx] += ten_v[idx];
        q_pbl_out[idx] = ten_q0[idx];
    }
    if (do_diag && idx < (long long)ncol) {
        float u = du[idx], v = dv[idx], ti = dts[idx] * hffac[idx], lh = dqs[idx];
        cum_du[idx] += u * dtf;
        cum_dv[idx] += v * dtf;
        inst_du[idx] = u;
        inst_dv[idx] = v;
        inst_sh[idx] = ti;
        inst_lh[idx] = lh;
        cum_sh[idx] += ti * dtf;
        cum_lh[idx] += lh * dtf;
    }
}

// Fused GFS_suite_interstitial_1: replaces 15 CuPy ops with 1 launch (skips acc_q zeroing!).
extern "C" __global__ void gfs_interstitial_1_fused_f32(
    long long plane, int ncol, int init_w, float dxmin, float dxinv,
    const float* __restrict__ slmsk, const float* __restrict__ area, const float* __restrict__ ps,
    int* __restrict__ islimsk, float* __restrict__ w1_out, float* __restrict__ w2_out,
    float* __restrict__ ps_diag,
    float* __restrict__ acc_u, float* __restrict__ acc_v, float* __restrict__ acc_t)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < plane) {
        acc_u[idx] = 0.0f;
        acc_v[idx] = 0.0f;
        acc_t[idx] = 0.0f;
    }
    if (idx < (long long)ncol) {
        islimsk[idx] = (int)rintf(slmsk[idx]);
        ps_diag[idx] = ps[idx];
        if (init_w) {
            float w = fminf(1.0f, fmaxf(0.0f, (logf(area[idx]) - dxmin) * dxinv));
            w1_out[idx] = w;
            w2_out[idx] = 1.0f - w;
        }
    }
}

// Fused extra-reset kernel: replaces Python loop of f[std].fill(val) with 1 launch.
// kinds: 0=float32, 1=int32
extern "C" __global__ void gfs_reset_extra_ptrs_f32(
    int ncol, int nfields,
    const unsigned long long* __restrict__ ptrs,
    const float* __restrict__ vals,
    const int* __restrict__ kinds)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    for (int f = 0; f < nfields; ++f) {
        if (kinds[f] == 0) {
            ((float*)ptrs[f])[i] = vals[f];
        } else {
            ((int*)ptrs[f])[i] = (int)vals[f];
        }
    }
}

// Batch surface non-aliased gather (pool -> S[row]): kinds 0=float32, 1=int32
extern "C" __global__ void gfs_sfc_batch_gather_f32(
    float* __restrict__ S, long long ncol, int nfields,
    const int* __restrict__ rows,
    const unsigned long long* __restrict__ src_ptrs,
    const int* __restrict__ src_kinds)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    for (int f = 0; f < nfields; ++f) {
        float val = (src_kinds[f] == 0)
            ? ((const float*)src_ptrs[f])[i]
            : (float)(((const int*)src_ptrs[f])[i]);
        S[(long long)rows[f] * ncol + i] = val;
    }
}

// Batch surface non-aliased scatter (S[row] -> pool): kinds 0=float32, 1=int32(rint), 2=logical(int32 !=0)
extern "C" __global__ void gfs_sfc_batch_scatter_f32(
    const float* __restrict__ S, long long ncol, int nfields,
    const int* __restrict__ rows,
    const unsigned long long* __restrict__ dst_ptrs,
    const int* __restrict__ dst_kinds)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    for (int f = 0; f < nfields; ++f) {
        float val = S[(long long)rows[f] * ncol + i];
        int k = dst_kinds[f];
        if (k == 0) {
            ((float*)dst_ptrs[f])[i] = val;
        } else if (k == 2) {
            ((int*)dst_ptrs[f])[i] = (val != 0.0f) ? 1 : 0;
        } else {
            ((int*)dst_ptrs[f])[i] = (int)rintf(val);
        }
    }
}

// Fused GFS_surface_generic_post diagnostics + land accumulators (replaces ~29 CuPy launches with 1!).
extern "C" __global__ void gfs_surface_generic_post_land_fused_f32(
    int ncol, float dtf, int do_diag,
    const float* __restrict__ s_t1, const float* __restrict__ s_q1,
    const float* __restrict__ s_u1, const float* __restrict__ s_v1,
    float* __restrict__ diag_t1, float* __restrict__ diag_q1,
    float* __restrict__ diag_u1, float* __restrict__ diag_v1,
    int npairs,
    const unsigned long long* __restrict__ acc_ptrs,
    const unsigned long long* __restrict__ rate_ptrs,
    float* __restrict__ runoff_acc, const float* __restrict__ drain_r, const float* __restrict__ runof_r,
    float* __restrict__ twa_dst, const float* __restrict__ waxy_src)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    diag_t1[i] = s_t1[i];
    diag_q1[i] = s_q1[i];
    diag_u1[i] = s_u1[i];
    diag_v1[i] = s_v1[i];
    if (!do_diag) return;
    for (int p = 0; p < npairs; ++p) {
        ((float*)acc_ptrs[p])[i] += ((const float*)rate_ptrs[p])[i] * dtf;
    }
    if (runoff_acc && drain_r && runof_r) {
        runoff_acc[i] += (drain_r[i] + runof_r[i]) * dtf;
    }
    if (twa_dst && waxy_src) {
        twa_dst[i] = waxy_src[i];
    }
}
"""


@cuda_cache(maxsize=None, ready=True)
def _fused_inter_module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true")
    mod = cp.RawModule(code=_FUSED_INTER_SRC, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_fused_inter_module", source=_FUSED_INTER_SRC, options=opts, module=mod)
    return mod


@cuda_cache(maxsize=None, ready=True)
def _photochem_f32_only_kernel():
    """Compile ONLY gfs_photochem_f32 (stripping f64/d64 entries for 0 f64 ops in PTX)."""
    import cupy as cp
    src = (_KDIR / "gfs_photochem.cu").read_text(encoding="utf-8")
    src = src.replace("GP_ENTRY(gfs_photochem_d64, double, double)", "// d64 omitted")
    src = src.replace("GP_ENTRY(gfs_photochem_f64, float, double)", "// f64 omitted")
    src = src.replace("GP_ENGINE(gfs_photochem_engine_f64, double)", "// engine_f64 omitted")
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true", f"-I{_KDIR}")
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_photochem_f32_kernel", source=src, options=opts, module=mod)
    return mod.get_function("gfs_photochem_f32")


# ===================================================================================================
# 8. V2 Zero-Sync Direct-Pool dcyc2t3, Fused Pre-Bracketed Photochem, and Batch Surface Sync
# ===================================================================================================
_DCYC_POOL_F32_SRC = r"""
struct DcycPoolPtrs {
    const float* coszen; const float* lon; const float* lat;
    const float* tf; const float* tsflw; const float* sfcdlw;
    const float* tsfc_lnd; const float* tsfc_ice; const float* tsfc_wat;
    const float* emis_lnd; const float* emis_ice; const float* emis_wat;
    const int* dry; const int* icy; const int* wet;
    const float* sfcnsw; const float* sfcdsw; const float* sfcdswc;
    const float* nirbmu; const float* nirdfu; const float* visbmu; const float* visdfu;
    const float* nirbmd; const float* nirdfd; const float* visbmd; const float* visdfd;
    const float* swh; const float* hlw;
    float* xcosz; float* xmu; float* adjsfcdlw;
    float* adjulw_lnd; float* adjulw_ice; float* adjulw_wat;
    float* adjsfcnsw; float* adjsfcdsw; float* adjsfcdswc;
    float* adjnirbmu; float* adjnirdfu; float* adjvisbmu; float* adjvisdfu;
    float* adjnirbmd; float* adjnirdfd; float* adjvisbmd; float* adjvisdfd;
    float* ten_t; float* dtdt_acc;
};

__device__ __forceinline__ void gfs_dcyc2t3_pool_impl(
    int i, int nc, int nlay,
    float solhr, float slag, float sdec, float cdec, float deltim, float fhswr,
    float con_pi, float con_sbc, const DcycPoolPtrs& p)
{
    const float f_eps = 0.0001f, hour12 = 12.0f;
    const float f3600 = __fdiv_rn(1.0f, 3600.0f);
    const float f7200 = __fdiv_rn(1.0f, 7200.0f);
    const float tem1r = fhswr / deltim;
    int nstp = (int)roundf(tem1r); if (nstp < 6) nstp = 6;
    int nstl = (int)roundf((float)nstp / tem1r); if (nstl < 1) nstl = 1;
    const float pid12 = __fdiv_rn(con_pi, hour12);
    float sinl, cosl;
    __sincosf(p.lat[i], &sinl, &cosl);
    float xcosz;
    if (nstl == 1) {
        const float cns = pid12 * (solhr + deltim * f7200 - hour12) + slag;
        xcosz = sdec * sinl + cdec * cosl * __cosf(cns + p.lon[i]);
    } else if (nstl == nstp) {
        xcosz = p.coszen[i];
    } else {
        const float rstl = 1.0f / (float)nstl;
        const float solang = pid12 * (solhr - hour12);
        const float anginc = pid12 * deltim * f3600 * rstl;
        xcosz = 0.0f; int ist = 0;
        for (int it = 1; it <= nstl; ++it) {
            const float cns = solang + ((float)it - 0.5f) * anginc + slag;
            const float czn = sdec * sinl + cdec * cosl * __cosf(cns + p.lon[i]);
            xcosz += fmaxf(0.0f, czn);
            if (czn > 0.0001f) ist += 1;
        }
        if (ist > 0) xcosz /= (float)ist;
    }
    p.xcosz[i] = xcosz;
    const float t1 = p.tf[i] / p.tsflw[i];
    float t2 = t1 * t1;
    const float adl = p.sfcdlw[i] * t2 * t2;
    p.adjsfcdlw[i] = adl;
    const int has_lnd = (p.dry[i] != 0);
    const int has_ice = (p.icy[i] != 0);
    const int has_wat = (p.wet[i] != 0);
    if (has_lnd) {
        t2 = p.tsfc_lnd[i] * p.tsfc_lnd[i];
        p.adjulw_lnd[i] = p.emis_lnd[i] * con_sbc * t2 * t2 + (1.0f - p.emis_lnd[i]) * adl;
    } else {
        p.adjulw_lnd[i] = 0.0f;
    }
    if (has_ice) {
        t2 = p.tsfc_ice[i] * p.tsfc_ice[i];
        p.adjulw_ice[i] = p.emis_ice[i] * con_sbc * t2 * t2 + (1.0f - p.emis_ice[i]) * adl;
    } else {
        p.adjulw_ice[i] = 0.0f;
    }
    if (has_wat) {
        t2 = p.tsfc_wat[i] * p.tsfc_wat[i];
        p.adjulw_wat[i] = p.emis_wat[i] * con_sbc * t2 * t2 + (1.0f - p.emis_wat[i]) * adl;
    } else {
        p.adjulw_wat[i] = 0.0f;
    }
    const float xmu = (xcosz > f_eps && p.coszen[i] > f_eps) ? (xcosz / p.coszen[i]) : 0.0f;
    p.xmu[i] = xmu;
    p.adjsfcnsw[i] = p.sfcnsw[i] * xmu;
    p.adjsfcdsw[i] = p.sfcdsw[i] * xmu;
    p.adjsfcdswc[i] = p.sfcdswc[i] * xmu;
    p.adjnirbmu[i] = p.nirbmu[i] * xmu;
    p.adjnirdfu[i] = p.nirdfu[i] * xmu;
    p.adjvisbmu[i] = p.visbmu[i] * xmu;
    p.adjvisdfu[i] = p.visdfu[i] * xmu;
    p.adjnirbmd[i] = p.nirbmd[i] * xmu;
    p.adjnirdfd[i] = p.nirdfd[i] * xmu;
    p.adjvisbmd[i] = p.visbmd[i] * xmu;
    p.adjvisdfd[i] = p.visdfd[i] * xmu;
    for (int k = 0; k < nlay; ++k) {
        long long idx = (long long)k * nc + i;
        float tt = p.swh[idx] * xmu + p.hlw[idx];
        p.ten_t[idx] = tt;
        p.dtdt_acc[idx] += tt;
    }
}

extern "C" __global__ void gfs_dcyc2t3_pool_f32(
    int nc, int nlay, float solhr, float slag, float sdec, float cdec,
    float deltim, float fhswr, float con_pi, float con_sbc, const DcycPoolPtrs* __restrict__ pp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nc) return;
    const DcycPoolPtrs p = *pp;
    gfs_dcyc2t3_pool_impl(i, nc, nlay, solhr, slag, sdec, cdec, deltim, fhswr, con_pi, con_sbc, p);
}

extern "C" __global__ void gfs_dcyc2t3_pool_box_f32(
    int nc, int nlay, const GfsStepParamsF32* __restrict__ params,
    float con_pi, float con_sbc, const DcycPoolPtrs* __restrict__ pp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nc) return;
    const DcycPoolPtrs p = *pp;
    gfs_dcyc2t3_pool_impl(
        i, nc, nlay, params->solhr, params->slag, params->sdec, params->cdec,
        params->dt_dyn, params->fhswr, con_pi, con_sbc, p);
}
"""


def _build_dcyc_pool_f32_source() -> str:
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    return STEP_PARAMS_CUH + "\n" + _DCYC_POOL_F32_SRC


@cuda_cache(maxsize=None, ready=True)
def _dcyc_pool_f32_module():
    import cupy as cp
    src = _build_dcyc_pool_f32_source()
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true")
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_dcyc_pool_f32_module", source=src, options=opts, module=mod)
    return mod


_DCYC_POOL_FIELD_ORDER: tuple[str, ...] = (
    # inputs (28)
    "cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep",
    "longitude",
    "__lat__",
    "physics_timestep_initial_air_temperature_at_surface_adjacent_layer",
    "air_temperature_at_surface_adjacent_layer_on_radiation_timestep",
    "surface_downwelling_longwave_flux_on_radiation_timestep",
    "surface_skin_temperature_over_land",
    "surface_skin_temperature_over_ice",
    "surface_skin_temperature_over_water",
    "surface_longwave_emissivity_over_land",
    "surface_longwave_emissivity_over_ice",
    "surface_longwave_emissivity_over_water",
    "flag_nonzero_land_surface_fraction",
    "flag_nonzero_sea_ice_surface_fraction",
    "flag_nonzero_wet_surface_fraction",
    "surface_net_downwelling_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky",
    "surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep",
    "surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep",
    "surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep",
    "surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep",
    "surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep",
    "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep",
    "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep",
    # outputs (19)
    "instantaneous_cosine_of_zenith_angle",
    "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes",
    "surface_downwelling_longwave_flux",
    "surface_upwelling_longwave_flux_over_land",
    "surface_upwelling_longwave_flux_over_ice",
    "surface_upwelling_longwave_flux_over_water",
    "surface_net_downwelling_shortwave_flux",
    "surface_downwelling_shortwave_flux",
    "surface_downwelling_shortwave_flux_assuming_clear_sky",
    "surface_upwelling_direct_near_infrared_shortwave_flux",
    "surface_upwelling_diffuse_near_infrared_shortwave_flux",
    "surface_upwelling_direct_ultraviolet_and_visible_shortwave_flux",
    "surface_upwelling_diffuse_ultraviolet_and_visible_shortwave_flux",
    "surface_downwelling_direct_near_infrared_shortwave_flux",
    "surface_downwelling_diffuse_near_infrared_shortwave_flux",
    "surface_downwelling_direct_ultraviolet_and_visible_shortwave_flux",
    "surface_downwelling_diffuse_ultraviolet_and_visible_shortwave_flux",
    "tendency_of_air_temperature",
    "process_split_cumulative_tendency_of_air_temperature",
)


class Dcyc2t3PoolF32:
    """Zero-copy, zero-sync, zero-alloc direct-pool dcyc2t3 (replaces 20+ allocs/copies + stream.synchronize())."""

    def __init__(self, ncol: int, nlev: int):
        import cupy as cp
        self.cp = cp
        self.ncol = int(ncol)
        self.nlev = int(nlev)
        mod = _dcyc_pool_f32_module()
        self._keager = mod.get_function("gfs_dcyc2t3_pool_f32")
        self._kbox = mod.get_function("gfs_dcyc2t3_pool_box_f32")
        self._d_ptrs = None
        self._ptrs_key = None
        self._lat_buf = None

    def invalidate(self) -> None:
        self._ptrs_key = None
        self._lat_buf = None

    def prepare_for_graph(self, f: dict) -> bool:
        """Pre-populate pointer table and verify zero-alloc contiguous layouts before capture."""
        from woof.core import gfs_v17_bind as _bind
        cp = self.cp
        s = "dcyc2t3"
        lat = _bind.get(f, "latitude")
        if lat is None:
            sinl = _bind.get(f, "sine_of_latitude")
            if sinl is None:
                return False
            if self._lat_buf is None:
                self._lat_buf = cp.arcsin(sinl).astype(cp.float32)
            lat = self._lat_buf
        int_fields = {
            "flag_nonzero_land_surface_fraction",
            "flag_nonzero_sea_ice_surface_fraction",
            "flag_nonzero_wet_surface_fraction",
        }
        fields_2d = {
            "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep",
            "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep",
            "tendency_of_air_temperature",
            "process_split_cumulative_tendency_of_air_temperature",
        }
        exp_1d = (self.ncol,)
        exp_2d = (self.nlev, self.ncol)
        for std in _DCYC_POOL_FIELD_ORDER:
            arr = lat if std == "__lat__" else _bind.get(f, std)
            if arr is None or not isinstance(arr, cp.ndarray) or not arr.flags.c_contiguous:
                return False
            want_dt = cp.int32 if std in int_fields else cp.float32
            want_sh = exp_2d if std in fields_2d else exp_1d
            if arr.dtype != want_dt or arr.shape != want_sh:
                return False
        ten_a = _bind.get(f, "tendency_of_air_temperature")
        dtdt_a = _bind.get(f, "process_split_cumulative_tendency_of_air_temperature")
        p1, p2 = int(ten_a.data.ptr), int(dtdt_a.data.ptr)
        if p1 != p2 and max(p1, p2) < min(p1 + int(ten_a.nbytes), p2 + int(dtdt_a.nbytes)):
            return False
        self._ensure_ptrs(f)
        return True

    def _ensure_ptrs(self, f: dict) -> None:
        from woof.core import gfs_v17_bind as _bind
        cp = self.cp
        s = "dcyc2t3"
        lat = _bind.get(f, "latitude")
        if lat is None:
            if self._lat_buf is None:
                self._lat_buf = cp.arcsin(_bind.need(f, "sine_of_latitude", s))
            lat = self._lat_buf
        ptrs = []
        for std in _DCYC_POOL_FIELD_ORDER:
            arr = lat if std == "__lat__" else _bind.need(f, std, s)
            ptrs.append(int(arr.data.ptr))
        key = tuple(ptrs)
        if key != self._ptrs_key:
            self._d_ptrs = cp.asarray(np.asarray(ptrs, dtype=np.uint64))
            self._ptrs_key = key

    def run_pool(self, f: dict, *, solhr: float, slag: float, sdec: float, cdec: float,
                 deltim: float, fhswr: float, d_params=None) -> None:
        from woof.core import gfs_radiation as gr
        self._ensure_ptrs(f)
        grid = ((self.ncol + 127) // 128,)
        if d_params is not None:
            self._kbox(grid, (128,), (
                np.int32(self.ncol), np.int32(self.nlev), d_params,
                np.float32(gr.CON_PI), np.float32(gr.CON_SBC), self._d_ptrs,
            ))
        else:
            self._keager(grid, (128,), (
                np.int32(self.ncol), np.int32(self.nlev),
                np.float32(solhr), np.float32(slag), np.float32(sdec), np.float32(cdec),
                np.float32(deltim), np.float32(fhswr),
                np.float32(gr.CON_PI), np.float32(gr.CON_SBC), self._d_ptrs,
            ))


# --- Fused pre-bracketed Photochem (eliminates lat scan, 469 MB zeroing, and 2 post AXPY launches!) ---
_PHOTOCHEM_FUSED_EXTRA_SRC = r"""
extern "C" __global__ void gfs_photochem_precompute_lat_f32(
    int ncol, const float* __restrict__ lat_deg,
    const float* __restrict__ table_lat, int nlat,
    int* __restrict__ j1_out, int* __restrict__ j2_out, float* __restrict__ ddy_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    int j1, j2; float ddy;
    gp_lat_index<float>(lat_deg[i], table_lat, nlat, &j1, &j2, &ddy);
    j1_out[i] = j1;
    j2_out[i] = j2;
    ddy_out[i] = ddy;
}

__device__ __forceinline__ void gp_column_apply_f32_impl(
    int i, int ncol, int nlev, float dt, float con_1ovg, float pmaxl, float prsmax,
    const float* __restrict__ p, const float* __restrict__ dp, const float* __restrict__ t,
    float* __restrict__ oz, float* __restrict__ qv,
    float* __restrict__ ten_oz, float* __restrict__ ten_q,
    int do_oz, const int* __restrict__ oz_j1, const int* __restrict__ oz_j2, const float* __restrict__ oz_ddy,
    const float* __restrict__ oz_plog, const float* __restrict__ oz_data,
    int oz_nlat, int oz_nlev, int oz_ncf, int oz_n1, int oz_n2, float oz_tx1, float oz_tx2,
    int do_h2o, const int* __restrict__ h_j1, const int* __restrict__ h_j2, const float* __restrict__ h_ddy,
    const float* __restrict__ h_plog, const float* __restrict__ h_data,
    int h_nlat, int h_nlev, int h_ncf, int h_n1, int h_n2, float h_tx1, float h_tx2)
{
    if (do_oz) {
        int j1 = oz_j1[i], j2 = oz_j2[i];
        float ddy = oz_ddy[i];
        float colo3 = 0.0f, coloz = 0.0f;
        float prod[6];
        for (int k = nlev - 1; k >= 0; --k) {
            const long ik = (long)k * ncol + i;
            const float wk1 = logf(p[ik]);
            gp_vertical<float, 6>(wk1, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, j1, j2, ddy,
                                  oz_n1, oz_n2, oz_tx1, oz_tx2, prod);
            const float ozi = oz[ik];
            const float dpk = dp[ik];
            colo3 = colo3 + ozi * dpk * con_1ovg;
            coloz = coloz + prod[5] * dpk * con_1ovg;
            prod[1] = prod[1] < 0.0f ? prod[1] : 0.0f;
            const float tk = t[ik];
            const float tem = prod[0] - prod[1] * prod[5] + prod[2] * (tk - prod[4]) + prod[3] * (colo3 - coloz);
            const float oznew = (ozi + tem * dt) / (1.0f - prod[1] * dt);
            const float rate = (oznew - ozi) / dt;
            ten_oz[ik] = rate;
            oz[ik] = ozi + dt * rate;
        }
    }
    if (do_h2o) {
        int j1 = h_j1[i], j2 = h_j2[i];
        float ddy = h_ddy[i];
        float pltc[3];
        for (int k = 0; k < nlev; ++k) {
            const long ik = (long)k * ncol + i;
            const float pk = p[ik];
            const float wk1 = logf(pk);
            if (wk1 < pmaxl) {
                gp_vertical<float, 3>(wk1, h_plog, h_data, h_nlat, h_nlev, h_ncf, j1, j2, ddy,
                                      h_n1, h_n2, h_tx1, h_tx2, pltc);
            } else {
                pltc[0] = pltc[1] = pltc[2] = 0.0f;
            }
            const float h2oi = qv[ik];
            float h2o = h2oi;
            if (pk < prsmax && pltc[1] != 0.0f) {
                const float temp = 1.0f / pltc[1];
                h2o = (h2oi + (pltc[0] + pltc[2] * temp) * dt) / (1.0f + temp * dt);
            }
            const float rate = (h2o - h2oi) / dt;
            ten_q[ik] = rate;
            qv[ik] = h2oi + dt * rate;
        }
    }
}

extern "C" __global__ void gfs_photochem_apply_f32(
    int ncol, int nlev, float dt, float con_1ovg, float pmaxl, float prsmax,
    const float* __restrict__ p, const float* __restrict__ dp, const float* __restrict__ t,
    float* __restrict__ oz, float* __restrict__ qv,
    float* __restrict__ ten_oz, float* __restrict__ ten_q,
    int do_oz, const int* __restrict__ oz_j1, const int* __restrict__ oz_j2, const float* __restrict__ oz_ddy,
    const float* __restrict__ oz_plog, const float* __restrict__ oz_data,
    int oz_nlat, int oz_nlev, int oz_ncf, int oz_n1, int oz_n2, float oz_tx1, float oz_tx2,
    int do_h2o, const int* __restrict__ h_j1, const int* __restrict__ h_j2, const float* __restrict__ h_ddy,
    const float* __restrict__ h_plog, const float* __restrict__ h_data,
    int h_nlat, int h_nlev, int h_ncf, int h_n1, int h_n2, float h_tx1, float h_tx2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    gp_column_apply_f32_impl(
        i, ncol, nlev, dt, con_1ovg, pmaxl, prsmax, p, dp, t, oz, qv, ten_oz, ten_q,
        do_oz, oz_j1, oz_j2, oz_ddy, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, oz_n1, oz_n2, oz_tx1, oz_tx2,
        do_h2o, h_j1, h_j2, h_ddy, h_plog, h_data, h_nlat, h_nlev, h_ncf, h_n1, h_n2, h_tx1, h_tx2);
}

extern "C" __global__ void gfs_photochem_apply_box_f32(
    int ncol, int nlev, const GfsStepParamsF32* __restrict__ params, float con_1ovg, float pmaxl, float prsmax,
    const float* __restrict__ p, const float* __restrict__ dp, const float* __restrict__ t,
    float* __restrict__ oz, float* __restrict__ qv,
    float* __restrict__ ten_oz, float* __restrict__ ten_q,
    int do_oz, const int* __restrict__ oz_j1, const int* __restrict__ oz_j2, const float* __restrict__ oz_ddy,
    const float* __restrict__ oz_plog, const float* __restrict__ oz_data,
    int oz_nlat, int oz_nlev, int oz_ncf,
    int do_h2o, const int* __restrict__ h_j1, const int* __restrict__ h_j2, const float* __restrict__ h_ddy,
    const float* __restrict__ h_plog, const float* __restrict__ h_data,
    int h_nlat, int h_nlev, int h_ncf)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    gp_column_apply_f32_impl(
        i, ncol, nlev, params->dt_phys, con_1ovg, pmaxl, prsmax, p, dp, t, oz, qv, ten_oz, ten_q,
        do_oz, oz_j1, oz_j2, oz_ddy, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf,
        params->oz_n1, params->oz_n2, params->oz_tx1, params->oz_tx2,
        do_h2o, h_j1, h_j2, h_ddy, h_plog, h_data, h_nlat, h_nlev, h_ncf,
        params->h_n1, params->h_n2, params->h_tx1, params->h_tx2);
}
"""


def _build_photochem_fused_f32_source() -> str:
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    src = (_KDIR / "gfs_photochem.cu").read_text(encoding="utf-8")
    src = src.replace("GP_ENTRY(gfs_photochem_d64, double, double)", "// d64 omitted")
    src = src.replace("GP_ENTRY(gfs_photochem_f64, float, double)", "// f64 omitted")
    src = src.replace("GP_ENGINE(gfs_photochem_engine_f64, double)", "// engine_f64 omitted")
    return STEP_PARAMS_CUH + "\n" + src + "\n" + _PHOTOCHEM_FUSED_EXTRA_SRC


@cuda_cache(maxsize=None, ready=True)
def _photochem_fused_f32_module():
    import cupy as cp
    src = _build_photochem_fused_f32_source()
    from woof.certify.kernel_manifest import record_module
    opts = ("-std=c++17", "--fmad=true", f"-I{_KDIR}")
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_fast_kernels:_photochem_fused_f32_module", source=src, options=opts, module=mod)
    return mod


class PhotochemF32:
    """Pre-bracketed, fused pure-FP32 photochemistry + post update (1 launch, 0 full-pool clears)."""

    def __init__(self, pc, ncol: int, nlev: int):
        import cupy as cp
        self.cp = cp
        self.pc = pc
        self.ncol = int(ncol)
        self.nlev = int(nlev)
        mod = _photochem_fused_f32_module()
        self._kpre = mod.get_function("gfs_photochem_precompute_lat_f32")
        self._keager = mod.get_function("gfs_photochem_apply_f32")
        self._kbox = mod.get_function("gfs_photochem_apply_box_f32")
        d = pc._dev
        grid = ((self.ncol + 127) // 128,)
        self._oz_j1 = cp.empty(self.ncol, dtype=cp.int32)
        self._oz_j2 = cp.empty(self.ncol, dtype=cp.int32)
        self._oz_ddy = cp.empty(self.ncol, dtype=cp.float32)
        self._kpre(grid, (128,), (
            np.int32(self.ncol), d["lat"], d["oz_lat"], np.int32(pc.oz.nlat),
            self._oz_j1, self._oz_j2, self._oz_ddy,
        ))
        if pc.h2of is not None:
            self._h_j1 = cp.empty(self.ncol, dtype=cp.int32)
            self._h_j2 = cp.empty(self.ncol, dtype=cp.int32)
            self._h_ddy = cp.empty(self.ncol, dtype=cp.float32)
            self._kpre(grid, (128,), (
                np.int32(self.ncol), d["lat"], d["h_lat"], np.int32(pc.h2of.nlat),
                self._h_j1, self._h_j2, self._h_ddy,
            ))
        else:
            self._h_j1 = self._h_j2 = self._h_ddy = None

    def run_and_apply(self, f: dict, *, oz_on: bool, h2o_on: bool, dtp: float,
                      n1: int, n2: int, tx1: float, tx2: float,
                      m1: int, m2: int, hx1: float, hx2: float, d_params=None) -> None:
        from woof.core import gfs_photochem as G, gfs_v17_bind as _bind
        s = "GFS_photochemistry"
        pc = self.pc
        d = pc._dev
        h = pc.h2of
        null = np.uint64(0)
        q = _bind.need(f, "tracer_concentration", s)
        tq = _bind.need(f, "tendency_of_tracer_concentration", s)
        ntoz = int(_bind.scalar(f, "index_of_ozone_mixing_ratio_in_tracer_concentration_array")) - 1
        ntqv = int(_bind.scalar(f, "index_of_specific_humidity_in_tracer_concentration_array")) - 1
        prsl = _bind.need(f, "air_pressure", s)
        dp = _bind.need(f, "air_pressure_difference_between_midlayers", s)
        t = _bind.need(f, "air_temperature", s)
        grid = ((self.ncol + 127) // 128,)
        h_flag = 1 if (h2o_on and h is not None) else 0
        if d_params is not None:
            self._kbox(grid, (128,), (
                np.int32(self.ncol), np.int32(self.nlev), d_params,
                np.float32(1.0 / G.CON_G), np.float32(G.H2O_PMAXL), np.float32(G.H2O_PRSMAX),
                prsl, dp, t, q[ntoz], q[ntqv], tq[ntoz], tq[ntqv],
                np.int32(1 if oz_on else 0), self._oz_j1, self._oz_j2, self._oz_ddy,
                d["oz_plog"], d["oz_data"], np.int32(pc.oz.nlat), np.int32(pc.oz.nlev), np.int32(pc.oz.ncf),
                np.int32(h_flag),
                self._h_j1 if h_flag else null, self._h_j2 if h_flag else null, self._h_ddy if h_flag else null,
                d.get("h_plog", null), d.get("h_data", null),
                np.int32(h.nlat if h else 0), np.int32(h.nlev if h else 0), np.int32(h.ncf if h else 0),
            ))
        else:
            self._keager(grid, (128,), (
                np.int32(self.ncol), np.int32(self.nlev), np.float32(dtp),
                np.float32(1.0 / G.CON_G), np.float32(G.H2O_PMAXL), np.float32(G.H2O_PRSMAX),
                prsl, dp, t, q[ntoz], q[ntqv], tq[ntoz], tq[ntqv],
                np.int32(1 if oz_on else 0), self._oz_j1, self._oz_j2, self._oz_ddy,
                d["oz_plog"], d["oz_data"], np.int32(pc.oz.nlat), np.int32(pc.oz.nlev), np.int32(pc.oz.ncf),
                np.int32(n1), np.int32(n2), np.float32(tx1), np.float32(tx2),
                np.int32(h_flag),
                self._h_j1 if h_flag else null, self._h_j2 if h_flag else null, self._h_ddy if h_flag else null,
                d.get("h_plog", null), d.get("h_data", null),
                np.int32(h.nlat if h else 0), np.int32(h.nlev if h else 0), np.int32(h.ncf if h else 0),
                np.int32(m1), np.int32(m2), np.float32(hx1), np.float32(hx2),
            ))


class SurfaceSyncF32:
    """Batch gather/scatter and fused land-diag launcher replacing ~160 CuPy launches/step in _sfc."""

    _POST_LAND_PAIRS: tuple[tuple[str, str], ...] = (
        ("evbsa", "evbs"), ("evcwa", "evcw"), ("transa", "trans"), ("sbsnoa", "sbsno"),
        ("snowca", "snowc"), ("snohfa", "snohf"), ("srunoff", "runof"), ("tecan", "ecan"),
        ("tetran", "etran"), ("tedir", "edir"), ("paha", "pah"),
    )

    def __init__(self, ncol: int):
        import cupy as cp
        self.cp = cp
        self.ncol = int(ncol)
        mod = _fused_inter_module()
        self._kgather = mod.get_function("gfs_sfc_batch_gather_f32")
        self._kscatter = mod.get_function("gfs_sfc_batch_scatter_f32")
        self._kpost_land = mod.get_function("gfs_surface_generic_post_land_fused_f32")
        self._gather_cache: dict[str, tuple[tuple, object, object, object, int]] = {}
        self._scatter_cache: dict[str, tuple[tuple, object, object, object, int]] = {}
        self._post_land_cache = None

    def invalidate(self) -> None:
        self._gather_cache.clear()
        self._scatter_cache.clear()
        self._post_land_cache = None

    def prepare_for_graph(self, g, f: dict, ins_by_scheme: dict, outs_by_scheme: dict) -> bool:
        """Pre-populate all gather/scatter/post_land pointer tables outside capture and reject non-contiguous layouts."""
        from woof.core import gfs_surface as _gs, gfs_v17_bind as _bind
        cp = self.cp
        for scheme, ins in ins_by_scheme.items():
            rows, ptrs, kinds = [], [], []
            for idx, std in ins:
                v = _bind.get(f, std)
                if v is None:
                    continue
                if not v.flags.c_contiguous or v.dtype not in (cp.float32, cp.int32):
                    return False
                rows.append(int(idx))
                ptrs.append(int(v.data.ptr))
                kinds.append(0 if v.dtype == cp.float32 else 1)
            if scheme == "GFS_surface_generic_pre":
                phil1 = _bind.get(f, "geopotential")
                vt = _bind.get(f, "vegetation_type_classification")
                if phil1 is None or vt is None:
                    return False
                for idx_e, arr_e in ((_gs.INDEX["phil1"], phil1[0]), (_gs.INDEX["vegtype"], vt)):
                    if not arr_e.flags.c_contiguous or arr_e.dtype not in (cp.float32, cp.int32):
                        return False
                    rows.append(int(idx_e))
                    ptrs.append(int(arr_e.data.ptr))
                    kinds.append(0 if arr_e.dtype == cp.float32 else 1)
            if rows:
                key = (tuple(rows), tuple(ptrs), tuple(kinds))
                cached = self._gather_cache.get(scheme)
                if cached is None or cached[0] != key:
                    d_rows = cp.asarray(np.asarray(rows, dtype=np.int32))
                    d_ptrs = cp.asarray(np.asarray(ptrs, dtype=np.uint64))
                    d_kinds = cp.asarray(np.asarray(kinds, dtype=np.int32))
                    self._gather_cache[scheme] = (key, d_rows, d_ptrs, d_kinds, len(rows))
        for scheme, outs in outs_by_scheme.items():
            rows, ptrs, kinds = [], [], []
            for idx, std, ftype in outs:
                cur = _bind.get(f, std)
                if cur is None or not cur.flags.c_contiguous or cur.dtype not in (cp.float32, cp.int32):
                    return False
                rows.append(int(idx))
                ptrs.append(int(cur.data.ptr))
                if cur.dtype == cp.float32:
                    kinds.append(0)
                elif ftype == "logical":
                    kinds.append(2)
                else:
                    kinds.append(1)
            if rows:
                key = (tuple(rows), tuple(ptrs), tuple(kinds))
                cached = self._scatter_cache.get(scheme)
                if cached is None or cached[0] != key:
                    d_rows = cp.asarray(np.asarray(rows, dtype=np.int32))
                    d_ptrs = cp.asarray(np.asarray(ptrs, dtype=np.uint64))
                    d_kinds = cp.asarray(np.asarray(kinds, dtype=np.int32))
                    self._scatter_cache[scheme] = (key, d_rows, d_ptrs, d_kinds, len(rows))
        # Pre-populate generic_post_land tables & allocate twa outside capture if waxy is present
        s = "GFS_surface_generic_post"
        n = _bind.local_to_standard(s)
        acc_ptrs, rate_ptrs = [], []
        for acc, rate in self._POST_LAND_PAIRS:
            a, r = _bind.get(f, n[acc]), _bind.get(f, n[rate])
            if a is not None and r is not None:
                if (a.dtype != cp.float32 or not a.flags.c_contiguous
                        or r.dtype != cp.float32 or not r.flags.c_contiguous):
                    return False
                acc_ptrs.append(int(a.data.ptr))
                rate_ptrs.append(int(r.data.ptr))
        key_pl = (tuple(acc_ptrs), tuple(rate_ptrs))
        if self._post_land_cache is None or self._post_land_cache[0] != key_pl:
            d_acc = cp.asarray(np.asarray(acc_ptrs or [0], dtype=np.uint64))
            d_rate = cp.asarray(np.asarray(rate_ptrs or [0], dtype=np.uint64))
            self._post_land_cache = (key_pl, d_acc, d_rate, len(acc_ptrs))
        for k_diag in (
            "air_temperature_at_lowest_model_layer_for_diag",
            "water_vapor_specific_humidity_at_lowest_model_layer_for_diag",
            "x_wind_at_lowest_model_layer_for_diag",
            "y_wind_at_lowest_model_layer_for_diag",
        ):
            a = f.get(k_diag)
            if a is None or a.dtype != cp.float32 or not a.flags.c_contiguous:
                return False
        runoff_acc = _bind.get(f, n["runoff"])
        if runoff_acc is not None:
            for a in (runoff_acc, _bind.get(f, n["drain"]), _bind.get(f, n["runof"])):
                if a is None or a.dtype != cp.float32 or not a.flags.c_contiguous:
                    return False
        waxy_src = _bind.get(f, n["waxy"])
        if waxy_src is not None:
            if waxy_src.dtype != cp.float32 or not waxy_src.flags.c_contiguous:
                return False
            twa_dst = _bind.get(f, n["twa"])
            if twa_dst is None:
                f[n["twa"]] = cp.empty_like(waxy_src)
                twa_dst = f[n["twa"]]
            elif twa_dst.dtype != cp.float32 or not twa_dst.flags.c_contiguous:
                return False
        return True

    def gather(self, scheme: str, g, f: dict, ins: list) -> None:
        from woof.core import gfs_surface as _gs, gfs_v17_bind as _bind
        cp = self.cp
        rows, ptrs, kinds = [], [], []
        for idx, std in ins:
            v = _bind.get(f, std)
            if v is not None and v.flags.c_contiguous and v.dtype in (cp.float32, cp.int32):
                rows.append(int(idx))
                ptrs.append(int(v.data.ptr))
                kinds.append(0 if v.dtype == cp.float32 else 1)
            elif v is not None:
                g.S[idx] = v.astype(cp.float32)
        if scheme == "GFS_surface_generic_pre":
            phil1 = _bind.need(f, "geopotential", scheme)[0]
            vt = _bind.need(f, "vegetation_type_classification", scheme)
            for idx_e, arr_e in ((_gs.INDEX["phil1"], phil1), (_gs.INDEX["vegtype"], vt)):
                if arr_e.flags.c_contiguous and arr_e.dtype in (cp.float32, cp.int32):
                    rows.append(int(idx_e))
                    ptrs.append(int(arr_e.data.ptr))
                    kinds.append(0 if arr_e.dtype == cp.float32 else 1)
                else:
                    g.S[idx_e] = arr_e.astype(cp.float32)
        if not rows:
            return
        key = (tuple(rows), tuple(ptrs), tuple(kinds))
        cached = self._gather_cache.get(scheme)
        if cached is None or cached[0] != key:
            d_rows = cp.asarray(np.asarray(rows, dtype=np.int32))
            d_ptrs = cp.asarray(np.asarray(ptrs, dtype=np.uint64))
            d_kinds = cp.asarray(np.asarray(kinds, dtype=np.int32))
            cached = (key, d_rows, d_ptrs, d_kinds, len(rows))
            self._gather_cache[scheme] = cached
        _, d_rows, d_ptrs, d_kinds, nf = cached
        self._kgather(((self.ncol + 255) // 256,), (256,), (
            g.S, np.int64(self.ncol), np.int32(nf), d_rows, d_ptrs, d_kinds,
        ))

    def scatter(self, scheme: str, g, f: dict, outs: list, fallback_put) -> None:
        from woof.core import gfs_v17_bind as _bind
        cp = self.cp
        rows, ptrs, kinds = [], [], []
        for idx, std, ftype in outs:
            cur = _bind.get(f, std)
            if cur is not None and cur.flags.c_contiguous and cur.dtype in (cp.float32, cp.int32):
                rows.append(int(idx))
                ptrs.append(int(cur.data.ptr))
                if cur.dtype == cp.float32:
                    kinds.append(0)
                elif ftype == "logical":
                    kinds.append(2)
                else:
                    kinds.append(1)
            else:
                fallback_put(f, std, g.S[idx], ftype)
        if not rows:
            return
        key = (tuple(rows), tuple(ptrs), tuple(kinds))
        cached = self._scatter_cache.get(scheme)
        if cached is None or cached[0] != key:
            d_rows = cp.asarray(np.asarray(rows, dtype=np.int32))
            d_ptrs = cp.asarray(np.asarray(ptrs, dtype=np.uint64))
            d_kinds = cp.asarray(np.asarray(kinds, dtype=np.int32))
            cached = (key, d_rows, d_ptrs, d_kinds, len(rows))
            self._scatter_cache[scheme] = cached
        _, d_rows, d_ptrs, d_kinds, nf = cached
        self._kscatter(((self.ncol + 255) // 256,), (256,), (
            g.S, np.int64(self.ncol), np.int32(nf), d_rows, d_ptrs, d_kinds,
        ))

    def generic_post_land(self, g, f: dict, dtf: float, do_diag: bool) -> None:
        from woof.core import gfs_surface as _gs, gfs_v17_bind as _bind
        cp = self.cp
        s = "GFS_surface_generic_post"
        n = _bind.local_to_standard(s)
        acc_ptrs, rate_ptrs = [], []
        for acc, rate in self._POST_LAND_PAIRS:
            a, r = _bind.get(f, n[acc]), _bind.get(f, n[rate])
            if a is not None and r is not None:
                acc_ptrs.append(int(a.data.ptr))
                rate_ptrs.append(int(r.data.ptr))
        key = (tuple(acc_ptrs), tuple(rate_ptrs))
        if self._post_land_cache is None or self._post_land_cache[0] != key:
            d_acc = cp.asarray(np.asarray(acc_ptrs or [0], dtype=np.uint64))
            d_rate = cp.asarray(np.asarray(rate_ptrs or [0], dtype=np.uint64))
            self._post_land_cache = (key, d_acc, d_rate, len(acc_ptrs))
        _, d_acc, d_rate, npairs = self._post_land_cache
        null = np.uint64(0)
        runoff_acc = _bind.get(f, n["runoff"])
        drain_r = _bind.need(f, n["drain"], s) if runoff_acc is not None else null
        runof_r = _bind.need(f, n["runof"], s) if runoff_acc is not None else null
        waxy_src = _bind.get(f, n["waxy"])
        twa_dst = _bind.get(f, n["twa"]) if waxy_src is not None else None
        if waxy_src is not None and twa_dst is None:
            f[n["twa"]] = cp.empty_like(waxy_src)
            twa_dst = f[n["twa"]]
        self._kpost_land(((self.ncol + 255) // 256,), (256,), (
            np.int32(self.ncol), np.float32(dtf), np.int32(1 if do_diag else 0),
            g.S[_gs.INDEX["t1"]], g.S[_gs.INDEX["q1"]], g.S[_gs.INDEX["u1"]], g.S[_gs.INDEX["v1"]],
            f["air_temperature_at_lowest_model_layer_for_diag"],
            f["water_vapor_specific_humidity_at_lowest_model_layer_for_diag"],
            f["x_wind_at_lowest_model_layer_for_diag"],
            f["y_wind_at_lowest_model_layer_for_diag"],
            np.int32(npairs), d_acc, d_rate,
            runoff_acc if runoff_acc is not None else null, drain_r, runof_r,
            twa_dst if twa_dst is not None else null, waxy_src if waxy_src is not None else null,
        ))
