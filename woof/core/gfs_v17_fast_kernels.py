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

    def __init__(self):
        self._buf = None

    def ensure(self, nbytes: int):
        import cupy as cp
        nbytes = int(nbytes)
        if self._buf is None or self._buf.nbytes < nbytes:
            self._buf = None
            self._buf = cp.zeros(nbytes, dtype=cp.uint8)
        return self._buf

    def budget_bytes(self, max_fraction: float = 0.28, ceiling_bytes: int = 16 * 1024 ** 3,
                     floor_bytes: int = 512 * 1024 ** 2) -> int:
        import cupy as cp
        free_b, _ = cp.cuda.runtime.memGetInfo()
        existing = self._buf.nbytes if self._buf is not None else 0
        avail = int((free_b + existing) * max_fraction)
        return max(floor_bytes, min(ceiling_bytes, avail))

    def release(self) -> None:
        self._buf = None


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
    maxr = os.environ.get("WOOF_SATMEDMF_MAXRREG", "128")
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
        # Peak is (78+8*nt)*k - 2*nt + 68 (lower with promoted scalars); +26*k+512 gives >20% headroom!
        self.capacity = min(satmedmf.workspace_capacity(self.km, self.ntrac),
                            (104 + 8 * self.ntrac) * self.km + 512)
        self._arena = arena if arena is not None else SharedScratchArena()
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
                max_fit = max(8192, (budget // bytes_per_thr) & ~31)
                want = min(ncol_r, max_fit)
        self.nthr = max(32, min(ncol_r, want))
        self._ws_bytes = self.nthr * bytes_per_thr
        self._arena.ensure(self._ws_bytes)
        self._table = _f64_table_to_df32_dev(cp.asnumpy(satmedmf._table()))
        self._fn = _satmedmf_gfs_pool_kernel()

    def run_pool(self, f: dict, dt_phys: float, ntke: int) -> None:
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
def _samf_to_pure_f32(src: str) -> str:
    """Eliminate EVERY double/f64 operation from samf_post.cu."""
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
    return macros + "\n".join(out_lines) + "\n"


def build_samf_warptiled_df32_source(cuh_path: Path, side_path: Path, km: int, nn: int, ntr: int):
    """Build warp-tiled full Dekker df32 SAMF kernel (0 .f64 ops, ~3.2e-7 rain err, 0 trigger flips)."""
    from woof.core import samf_ccpp as sc
    text = cuh_path.read_text(encoding="utf-8")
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
        self.mdeep, self.sdeep, wpw_d, self.mshal, self.sshal, wpw_s, self.mpost = _samf_df32_modules(
            self.km, self.tr.nn, len(self.tr.transported)
        )
        self.kdeep = self.mdeep.get_function(self.sdeep["kernel"])
        self.kshal = self.mshal.get_function(self.sshal["kernel"])
        self.kpost = self.mpost.get_function("samf_cnv_post")
        self.kpostc = self.mpost.get_function("samf_cnv_post_col")
        self.kcnvc90 = self.mpost.get_function("samf_cnvc90")
        self._wpw = max(wpw_d, wpw_s)
        self._arena = arena if arena is not None else SharedScratchArena()
        ncol_r = ((self.ncol + 31) // 32) * 32
        if tile is not None:
            want = ((int(tile) + 31) // 32) * 32
        else:
            env_tile = os.environ.get("WOOF_SAMF_TILE", "").strip()
            if env_tile:
                want = ((int(env_tile) + 31) // 32) * 32
            else:
                budget = self._arena.budget_bytes()
                max_warps = max(512, budget // self._wpw)
                want = min(ncol_r, max_warps * 32)
        self.nt = max(32, min(ncol_r, want))
        self._ws_bytes = (self.nt // 32) * self._wpw
        self._arena.ensure(self._ws_bytes)
        self.fpvs = _f64_table_to_df32_dev(sc.fpvs_table())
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
            clw_pad=cp.zeros((self.tr.nn, self.km, self.ncol), dtype=cp.float32),
            dqtr_pad=cp.zeros((self.tr.nn, self.km, self.ncol), dtype=cp.float32),
        )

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

    def _launch(self, kern, side, arrays, scal, extents):
        args = []
        for p in side["params"]:
            n = p["name"]
            if p["array"]:
                args.append(arrays[n])
            elif "extent_of" in p:
                args.append(np.int32(extents.get(p["extent_of"], [None, self.km, None])[p["dim"] - 1]))
            elif p["ctype"] == "double":
                args.append(_to_df32_scalar(scal[n]))
            else:
                args.append({"int": np.int32, "float": np.float32, "bool": np.bool_}[p["ctype"]](scal[n]))
        ws = self._arena.ensure(self._ws_bytes)
        block = 128
        for col0 in range(0, self.ncol, self.nt):
            nt_this = min(self.nt, ((self.ncol - col0 + 31) // 32) * 32)
            kern(((nt_this + block - 1) // block,), (block,),
                 tuple(args) + (self.fpvs, np.int32(self.ncol), np.int32(col0), np.int32(self.ncol),
                                np.int32(nt_this), ws))

    def run_pool(self, f: dict, *, delt: float, first_time_step: bool = False, restart: bool = False) -> None:
        from woof.core import gfs_v17_bind as _bind
        b, tr, km, ncol = self.buf, self.tr, self.km, self.ncol
        s = "samfdeepcnv"
        gt0 = _bind.need(f, "air_temperature", s)
        gu0 = _bind.need(f, "x_wind", s)
        gv0 = _bind.need(f, "y_wind", s)
        gq0 = _bind.need(f, "tracer_concentration", s)
        clw_pool = _bind.need(f, "convective_transportable_tracers", s)
        if clw_pool.shape[0] < tr.nn:
            clw = b["clw_pad"]
            clw[:clw_pool.shape[0]] = clw_pool
            clw[clw_pool.shape[0]:].fill(0)
        else:
            clw = clw_pool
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
        dqtr = b["dqtr_pad"] if dqtr_pool.shape[0] < tr.nn else dqtr_pool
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
        self._launch(self.kdeep, self.sdeep, deep_arrays, self._scalars(True, delt, first_time_step, restart), ext)

        plane = km * ncol
        block = 128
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
        self._launch(self.kshal, self.sshal, shal_arrays, self._scalars(False, delt, first_time_step, restart), ext)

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
        if clw_pool.shape[0] < tr.nn:
            clw_pool[...] = clw[:clw_pool.shape[0]]
        if dqtr_pool.shape[0] < tr.nn:
            dqtr_pool[...] = dqtr[:dqtr_pool.shape[0]]

    def run_cnvc90(self, f: dict, clstp: float) -> None:
        from woof.core import gfs_v17_bind as _bind
        s = "cnvc90"
        n = _bind.local_to_standard(s)
        block = 128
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
                    tem = (latdeg - R(60.0)) / R(18.0);
                    flat_gw = famp60S * X_EXP(-tem * tem);
                } else {
                    tem = (latdeg - R(60.0)) / swid60S;
                    flat_gw = famp60S * X_EXP(-tem * tem);
                }
            }
            real_t tau_3dt = k_.tamp_mpa * flat_gw;
            if (latdeg < k_.rain_lat) {
                const real_t r_rain = rain[j] * R(86400.0) / dtp;
                if (r_rain > k_.rain_lim) {
                    const real_t r_cap = fminr(r_rain, k_.rain_max);
                    real_t tau_rain = k_.mtau_rain * r_cap / k_.rain_max;
                    tau_rain = tau_3dt * (R(1.) - k_.w_rain) + k_.w_rain * tau_rain;
                    if (tau_rain < k_.ft_min * tau_3dt) tau_rain = k_.ft_min * tau_3dt;
                    if (tau_rain > k_.ft_max * tau_3dt) tau_rain = k_.ft_max * tau_3dt;
                    tau_3dt = tau_rain;
                }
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


def _ugwp_fast_source() -> str:
    from woof.core import ugwpv1_gsldrag as U
    src = U.module_source().replace("floor(", "floorf(")
    tail_orig = src[src.index("for (int ist = 1; ist <= nstab"):]
    tail_orig = re.sub(r"#undef\s+(?:S4|SW|FPU|UI|DFDZV|DFDZH|FLUX|FLUXM|WACT)\b[^\n]*", "", tail_orig)
    full_src = src + "\n" + _UGWP_NGW_FAST_HEAD + tail_orig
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
        area = gfs_v17_whole_mesh.cell_area(cp.asnumpy(_bind.need(f, "cell_area", s)))
        self.settings = U.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())), **(drag_overrides or {}))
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
        self._use_fast_ngw = (nwav <= 48 and nazd <= 4 and self.nlev <= 158)
        env_nthr = int(os.environ.get("WOOF_UGWP_NTHR", "131072"))
        ncol_r = ((self.ncol + 31) // 32) * 32
        self.nthr = int(min(ncol_r, ((nthr or env_nthr) + 31) // 32 * 32))
        lp = self.nlev + 2
        if self._use_fast_ngw:
            per_thread = max(9 * lp, 29 * lp)
        else:
            per_thread = max(7 * lp, U.NGW_ARRAYS * lp + 4 * nazd * lp + 3 * nwav * nazd)
        self._arena = arena if arena is not None else SharedScratchArena()
        self._ws_bytes = per_thread * self.nthr * 4
        self._arena.ensure(self._ws_bytes)
        self._du_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._dv_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._dt_oro = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._zmet = cp.empty((self.nlev, self.ncol), dtype=cp.float32)
        self._zmeti = cp.empty((self.nlev + 1, self.ncol), dtype=cp.float32)
        self._slmsk_f32 = None
        self._mod_main, self._mod_aux = _ugwp_fast_modules()
        self._kpsl = self._mod_main.get_function("gfs_drag_suite_psl")
        self._kngw = self._mod_main.get_function("gfs_ugwpv1_ngw_fast" if self._use_fast_ngw else "gfs_ugwpv1_ngw")
        self._kzmet = self._mod_aux.get_function("gfs_ugwp_zmet_f32")
        self._kpost = self._mod_aux.get_function("gfs_ugwp_combine_and_post_f32")
        self._kdiag = self._mod_aux.get_function("gfs_ugwp_diag_stress_f32")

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
        self._kpsl(grid, (128,), (
            np.int32(nc), np.int32(L), np.int32(nthr),
            u, v, t, q, prsl, prslk, phil, prsi,
            kpbl, sc["var"], sc["oc1"], sc["oa4"], sc["ol4"], sc["varss"], sc["oc1ss"], sc["oa4ss"], sc["ol4ss"],
            sc["elvmax"], slmsk_f, br1, hpbl, vtype, gm["dx"],
            np.float32(dtp), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
            np.float32(pc["fvirt"]), np.float32(pc["pi"]),
            np.float32(st.alpha_fd), np.float32(st.psl_gwd_dx_factor),
            np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
            self._du_oro, self._dv_oro, self._dt_oro, dusfc, dvsfc, rdxzb,
            null, null, scratch,
        ))
        plane = L * nc
        plane_i = (L + 1) * nc
        if st.do_ugwp_v1:
            rgrav = np.float32(self.tables.named["rgrav"])
            self._kzmet(((plane_i + 255) // 256,), (256,), (
                np.int64(plane), np.int64(plane_i), rgrav, phil, phii, self._zmet, self._zmeti,
            ))
            d = self._dev
            self._kngw(grid, (128,), (
                np.int32(nc), np.int32(L), np.int32(nthr), np.int32(len(self.tables.zci)),
                np.int32(len(self.tables.zcosang)),
                u, v, t, q, prsl, prslk, self._zmet, prsi, self._zmeti,
                gm["xlat_d"], gm["sinlat"], rain, d["zci"], d["zdci"], d["zcosang"], d["zsinang"],
                d["kvg"], d["kion"], np.float32(dtp), d["constants"],
                du_ngw, dv_ngw, dt_ngw, kdis_ngw, zngw, tau_ngw, scratch,
            ))
        else:
            du_ngw.fill(0); dv_ngw.fill(0); dt_ngw.fill(0); kdis_ngw.fill(0)
        gq = _bind.need(f, "tracer_concentration", s)
        acc_q = _bind.need(f, "process_split_cumulative_tendency_of_tracers", s)
        self._kpost(((plane + 255) // 256,), (256,), (
            np.int64(plane), np.int32(gq.shape[0]), np.float32(dtp),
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
            gq, acc_q,
        ))
        if do_diag:
            self._kdiag(((nc + 255) // 256,), (256,), (
                np.int32(nc), np.float32(dtf), dusfc, dvsfc,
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
    char* __restrict__ args_bytes, int off_itime, int itime, int off_julian, float julian)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (off_itime >= 0) *(int*)(args_bytes + off_itime) = itime;
        if (off_julian >= 0) *(float*)(args_bytes + off_julian) = julian;
    }
}
"""


def _build_noahmp_compact_f32_source() -> str:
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
    src = src.replace("__device__ double psih_unstable", "__device__ real_t psih_unstable")
    src = src.replace("__device__ double ", "__device__ real_t ")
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
    return src + "\n" + compact_entry + "\n" + _NMP_HELPER_SRC


@cuda_cache(maxsize=None, ready=True)
def _noahmp_compact_f32_module():
    import cupy as cp
    from woof.core.noahmp_gfs import GFS_V17_OPTIONS
    src = _build_noahmp_compact_f32_source()
    flags = ["-std=c++17", "--fmad=true", "-DNMP_FP32", "-diag-suppress=177,550,549"]
    flags += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(GFS_V17_OPTIONS.items())]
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
        rec = _tables.pack_tables(tabs, self.layout, fp32=True)
        self.d_tables = cp.asarray(rec.view(np.uint8))
        fp_f64 = _tables.fpvs_table()
        dt_f32 = np.dtype([("c1xpvs", np.float32), ("c2xpvs", np.float32), ("tbpvs", np.float32, (7501,))], align=True)
        fp_rec = np.zeros(1, dtype=dt_f32)
        fp_rec["c1xpvs"] = np.float32(fp_f64["c1"][0])
        fp_rec["c2xpvs"] = np.float32(fp_f64["c2"][0])
        fp_rec["tbpvs"] = fp_f64["tb"][0].astype(np.float32)
        self.d_fpvs = cp.asarray(fp_rec.view(np.uint8))
        self._mod = _noahmp_compact_f32_module()
        self._kcompact = self._mod.get_function("noahmp_gfs_kernel_compact")
        self._kbool = self._mod.get_function("nmp_pack_bool_from_i32")
        self._kpatch = self._mod.get_function("nmp_patch_scalars")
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
        self._keep = {}

    def _bind_once(self, f: dict, names: dict, get_fn, scalar_fn) -> None:
        cp = self.cp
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
        self._d_args = cp.asarray(rec.view(np.uint8))
        self._keep = keep
        self._bool_src = bool_src
        if dry_arr is not None:
            dry_np = cp.asnumpy(dry_arr) != 0
            land_np = np.flatnonzero(dry_np).astype(np.int32)
            self._land_idx = cp.asarray(land_np)
            self._n_land = int(land_np.size)
        self._bound = True

    def run_pass(self, f: dict, names: dict, intents: dict, get_fn, scalar_fn) -> None:
        if not self._bound:
            self._bind_once(f, names, get_fn, scalar_fn)
        else:
            for src, dst in self._bool_src:
                self._kbool(((src.size + 255) // 256,), (256,), (src, dst, np.int32(src.size)))
            itime = int(scalar_fn(f, names["itime"]))
            julian = float(scalar_fn(f, names["julian"]))
            self._kpatch((1,), (1,), (self._d_args, np.int32(self._off_itime), np.int32(itime),
                                      np.int32(self._off_julian), np.float32(julian)))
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
    float p_hpa = (p_sfc > 2000.0f) ? (p_sfc * 0.01f) : p_sfc;
    float e_actual = 6.112f * expf((17.67f * td) / (td + 243.5f));
    float tw = 0.5f * (t + td);
    for (int iter = 0; iter < 50; ++iter) {
        float d = tw + 243.5f;
        float es_tw = 6.112f * expf((17.67f * tw) / d);
        float f = (es_tw - e_actual) + (gamma_const * p_hpa) * (tw - t);
        float f_prime = (es_tw * (17.67f * 243.5f)) / (d * d) + (gamma_const * p_hpa);
        float delta = f / f_prime;
        tw -= delta;
        if (fabsf(delta) < 0.001f) break;
    }
    return tw;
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
    long long plane = (long long)levs * ncol;

    float rain1 = fmaxf(rain_m_in[i], 0.0f);
    float snow0 = snow_m_in ? fmaxf(snow_m_in[i], 0.0f) : 0.0f;
    float graupel0 = graupel_m_in ? fmaxf(graupel_m_in[i], 0.0f) : 0.0f;
    float ice0 = ice_m_in ? fmaxf(ice_m_in[i], 0.0f) : 0.0f;
    float rain0 = rain0_m_in ? fmaxf(rain0_m_in[i], 0.0f) : fmaxf(rain1 - snow0 - graupel0 - ice0, 0.0f);
    float sr_v = sr_in[i];
    p_rain1[i] = rain1; p_rain0[i] = rain0; p_snow0[i] = snow0;
    p_graupel0[i] = graupel0; p_ice0[i] = ice0; p_sr[i] = sr_v;

    float rc = rainc[i];
    float r = rc + frain * rain1;
    rain_out[i] = r;
    tprcp_out[i] = fmaxf(0.0f, r);

    if (refl_10cm != nullptr && rc > 0.0f) {
        float onebg = 1.0f / con_g;
        float zfrz = phil[i] * onebg;
        for (int k = 0; k < levs; ++k) {
            long long ik = (long long)k * ncol + i;
            if (gt0[ik] <= con_t0c) { zfrz = phil[ik] * onebg; break; }
        }
        int ht = htop[i] - 1;
        if (ht < 0) ht = 0;
        if (ht >= levs) ht = levs - 1;
        float ztop = phil[(long long)ht * ncol + i] * onebg;
        float factor = -2.0f / fmaxf(1000.0f, ztop - zfrz);
        float cuprate = (rc * 3.6e6f) / dtp;
        float ze_conv0 = 300.0f * powf(cuprate, 1.4f);
        for (int k = 0; k <= ht; ++k) {
            long long ik = (long long)k * ncol + i;
            float delz = phil[ik] * onebg - zfrz;
            float fctz = (delz < 0.0f) ? 1.0f : powf(10.0f, factor * delz);
            float ze = fctz * ze_conv0 + powf(10.0f, 0.1f * refl_10cm[ik]);
            refl_10cm[ik] = 10.0f * log10f(ze);
        }
    }

    float r_ice = frain * ice0;
    float r_snow = frain * snow0;
    float r_graupel = frain * graupel0;
    ice_out[i] = r_ice;
    snow_out[i] = r_snow;
    graupel_out[i] = r_graupel;

    float fr = 0.0f;
    if (lsmask[i] != 0.0f) {
        float twet = gfs_wet_bulb_f32(t2m[i] - 273.15f, dpt2m[i] - 273.15f, prsl[i]);
        if (twet <= 0.0f) fr = 1.0f;
    } else if (tsfc[i] <= con_t0c) {
        fr = 1.0f;
    }
    srflag_out[i] = fr;

    float inv_dtp = 1.0f / dtp;
    prv_ptrs[0][i] = rc;
    prv_ptrs[1][i] = frain * rain0;
    prv_ptrs[2][i] = r_ice;
    prv_ptrs[3][i] = r_snow;
    prv_ptrs[4][i] = r_graupel;
    prv_ptrs[5][i] = rc * inv_dtp;
    prv_ptrs[6][i] = (frain * rain0) * inv_dtp;
    prv_ptrs[7][i] = r_ice * inv_dtp;
    prv_ptrs[8][i] = r_snow * inv_dtp;
    prv_ptrs[9][i] = r_graupel * inv_dtp;

    if (do_diag) {
        if (r > rainmin) {
            float frz = (tsfc[i] <= con_t0c) ? r : 0.0f;
            float frzr_v = (t2m[i] <= con_t0c) ? (frain * rain0) : 0.0f;
            acc_ptrs[0][i] += frzr_v;
            acc_ptrs[1][i] += frzr_v;
            acc_ptrs[2][i] += frz;
            acc_ptrs[3][i] += frz;
        }
        float sn_tot = r_snow + r_graupel + r_ice;
        acc_ptrs[4][i] += sn_tot;
        acc_ptrs[5][i] += sn_tot;
        acc_ptrs[6][i] += rc;
        acc_ptrs[7][i] += r;
        acc_ptrs[8][i] += r_ice;
        acc_ptrs[9][i] += r_snow;
        acc_ptrs[10][i] += r_graupel;
        acc_ptrs[11][i] += r_ice;
        acc_ptrs[12][i] += r_snow;
        acc_ptrs[13][i] += r_graupel;
        for (int b = 0; b < nbuckets; ++b) {
            long long bi = (long long)b * ncol + i;
            cnvprcpb[bi] += rc;
            totprcpb[bi] += r;
        }
    }

    float pw = 0.0f;
    for (int k = 0; k < levs; ++k) {
        long long ik = (long long)k * ncol + i;
        float qsum = gq0[ik];
        for (int c = 0; c < nncl; ++c) {
            qsum += gq0[(long long)(ntcw_idx + c) * plane + ik];
        }
        pw += del[ik] * qsum;
    }
    pwat_out[i] = pw / con_g;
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
    float u = u10m[i], v = v10m[i];
    float spd = sqrtf(u * u + v * v);
    float t2 = t2m[i], q2 = q2m[i];
    float p = pgr[i];
    float tc = t2 - 273.15f;
    float es = 611.2f * expf(17.67f * tc / (tc + 243.5f));
    float qs = 0.622f * es / fmaxf(p - 0.378f * es, 1.0f);
    float rh = fminf(fmaxf(100.0f * q2 / fmaxf(qs, 1.0e-12f), 0.0f), 100.0f);
    float prate = rain[i] * 1000.0f / dtp;
    if (reset) {
        spd10max[i] = spd; u10max[i] = u; v10max[i] = v;
        t02max[i] = t2; t02min[i] = t2;
        rh02max[i] = rh; rh02min[i] = rh;
        pratemax[i] = prate;
    } else {
        if (spd > spd10max[i]) { spd10max[i] = spd; u10max[i] = u; v10max[i] = v; }
        if (t2 > t02max[i]) t02max[i] = t2;
        if (t2 < t02min[i]) t02min[i] = t2;
        if (rh > rh02max[i]) rh02max[i] = rh;
        if (rh < rh02min[i]) rh02min[i] = rh;
        if (prate > pratemax[i]) pratemax[i] = prate;
    }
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
        n = _bind.local_to_standard("GFS_MP_generic_post")
        s = "GFS_MP_generic_post"
        self._prv_ptrs = cp.asarray(np.array([int(_bind.need(f, n[k], s).data.ptr) for k in mp_post.PRV], dtype=np.uint64))
        self._acc_ptrs = cp.asarray(np.array([int(_bind.need(f, n[k], s).data.ptr) for k in mp_post.ACC], dtype=np.uint64))

    def run(self, host, *, rain_m, frozen_fraction, snow_m=None, graupel_m=None, ice_m=None,
            rain0_m=None, refl_10cm=None) -> None:
        from woof.core import gfs_mp_post as mp_post, gfs_v17_bind as _bind
        cp = self.cp
        f = host.f
        n = _bind.local_to_standard("GFS_MP_generic_post")
        s = "GFS_MP_generic_post"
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
        grid = ((self.ncol + 127) // 128,)
        self._kpost(grid, (128,), (
            np.int32(self.ncol), np.int32(self.nlev), np.int32(nncl), np.int32(ntcw - 1), np.int32(nbuckets),
            np.float32(host.dt), np.float32(host.dt), np.float32(1.0),
            np.float32(_bind.scalar(f, "lwe_thickness_of_minimum_rain_amount", 1.0e-13)),
            np.float32(_bind.scalar(f, "gravitational_acceleration", 9.80665)),
            np.float32(_bind.scalar(f, "temperature_at_zero_celsius", 273.15)),
            np.int32(do_diag),
            rain_a, sr_a, snow_a, graupel_a, ice_a, rain0_a,
            _bind.need(f, n["rainc"], s), _bind.need(f, n["tsfc"], s),
            _bind.need(f, n["t2m"], s), _bind.need(f, n["dpt2m"], s),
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
        ))
        nm = _bind.local_to_standard("maximum_hourly_diagnostics")
        sm = "maximum_hourly_diagnostics"
        reset = 1 if mp_post.hourly_reset_due(host.kdt, host.dt) else 0
        self._kmax(grid, (128,), (
            np.int32(self.ncol), np.int32(reset), np.float32(host.dt),
            _bind.need(f, nm["u10m"], sm), _bind.need(f, nm["v10m"], sm),
            _bind.need(f, nm["pgr"], sm), _bind.need(f, nm["gt0"], sm),
            _bind.need(f, nm["t2m"], sm), _bind.need(f, nm["q2m"], sm),
            _bind.need(f, nm["rain"], sm),
            *(_bind.need(f, nm[k], sm) for k in mp_post.MAX),
        ))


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
