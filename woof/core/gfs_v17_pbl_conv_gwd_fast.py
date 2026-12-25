"""Fast PBL, convection and drag: Blackwell sm_120/sm_103 Pure-FP32 Zero-Spill & Active-Column Compaction for
GFS v17 SATMEDMF (PBL), SAMF (Deep/Shallow Convection), and UGWP v1 (GSL Orographic Drag).

Companion module ONLY:
  * ZERO modifications to any SHA-256 frozen .cu/.cuh file or any PINS.json pinned file.
  * Guarded strictly under ``GPUWM_FWD_SPEED=1`` (0 impact when OFF; refused under strict numerics).
  * ZERO binary64 (``.f64``) instructions on compute capability 12.0 / 10.3 GPUs (1:64 FP64 rate).
  * NO ``--use_fast_math`` (preserves IEEE-754 binary32 ``expf/logf/powf/sqrtf``).
  * 100% CUDA-Graph capture-safe: ZERO host syncs, ZERO D2H copies, ZERO per-step heap allocations.

Three surgical speedups composed with the fast GFS v17 physics:
  1. **SATMEDMF (`SatmedmfPoolF32Fast`)**: Pure hardware FP32 direct-pool zero-copy kernel
     (eliminates 34*km scratch staging copies + 23 1-D scalar allocs + multi-tracer qh/q_diff
     arrays, guards TVD under ``pcnvflg || scuflg``, skips identically-zero passive tracers
     bit-identically, exact tight workspace capacity = ~3.7x smaller scratch per worker, 0 B spills).
  2. **SAMF (`SamfCompactF32Fast`)**: Pure hardware FP32 (halves warp workspace + 0 B spills) +
     2-stage CUDA-Graph-safe active-column compaction (same-stream counter reset -> coalesced
     output clear + exact FP32 prescreen through deep:1047 / shallow:540+960 with warp-aggregated
     ``__ballot_sync``/``atomicAdd`` -> persistent grid-stride compacted heavy kernel reading
     ``*d_nactive`` on device; bitwise 0-diff vs dense pure-FP32 SAMF).
  3. **UGWP v1 GSL Drag (`UgwpPslCompactF32Fast`)**: Device-built static orography compaction
     list (exact FP32 ``ls_taper`` + ``var/varss/alpha_fd`` predicate independent of dynamic
     ``slmsk`` sea-ice transitions) + exact IEEE-754 signed-zero pool stress init (``-0.0f``
     when LS active, ``+0.0f`` otherwise) + warp-coalesced L1-friendly scratch + explicit
     ``roundf()`` (bitwise 0-diff vs dense FP32 ``gfs_drag_suite_psl`` on finite physical states).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from woof.core.device_cache import cuda_cache

_KDIR = Path(__file__).resolve().parent / "kernels"

_FLOAT_LIT_RE = re.compile(
    r"(?<![0-9a-zA-Z_])(\d+\.\d*(?:[eEdD][+-]?\d+)?|\.\d+(?:[eEdD][+-]?\d+)?|\d+[eEdD][+-]?\d+)(?![0-9a-zA-Z_fF])"
)
_HEX_FLOAT_RE = re.compile(r"0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+")


def _suffix_f32_lits(code: str) -> str:
    code = _HEX_FLOAT_RE.sub(lambda m: f"{float(np.float32(float.fromhex(m.group(0))))!r}f", code)

    def _repl(m: re.Match) -> str:
        s = m.group(1).replace("d", "e").replace("D", "e")
        return s + "f"

    return _FLOAT_LIT_RE.sub(_repl, code)


def use_fwd_speed_pbl_conv_gwd(numerics_mode: str | None = None) -> bool:
    """Return True iff the fast PBL, convection and drag optimizations are enabled (literal GPUWM_FWD_SPEED=1; refused in strict)."""
    from woof.numerics import is_strict

    strict = (numerics_mode == "strict") if numerics_mode is not None else is_strict()
    raw = os.environ.get("GPUWM_FWD_SPEED", "")
    if raw == "1":
        if strict:
            raise ValueError("GPUWM_FWD_SPEED=1 is refused under strict numerics (--numerics strict)")
        ff = os.environ.get("WOOF_GFS_V17_FAST_FORWARD", "").strip().lower()
        if ff in ("0", "false", "no", "off"):
            return False
        return True
    return False


def _t16_sub_enabled(disable_env: str, numerics_mode: str | None = None) -> bool:
    if not use_fwd_speed_pbl_conv_gwd(numerics_mode):
        return False
    return os.environ.get(disable_env, "").strip().lower() not in ("1", "true", "yes", "on")


def use_t16_satmedmf(numerics_mode: str | None = None) -> bool:
    return _t16_sub_enabled("WOOF_T16_DISABLE_PBL", numerics_mode)


def use_t16_samf(numerics_mode: str | None = None) -> bool:
    return _t16_sub_enabled("WOOF_T16_DISABLE_SAMF", numerics_mode)


def use_t16_ugwp_psl(numerics_mode: str | None = None) -> bool:
    return _t16_sub_enabled("WOOF_T16_DISABLE_UGWP", numerics_mode)


# ===================================================================================================
# 1. Pure Hardware FP32 Zero-Copy Direct-Pool SATMEDMF (0 .f64, 0 B spills, ~3.7x smaller scratch)
# ===================================================================================================

def satmedmf_f32_fast_capacity(km: int, ntrac: int) -> int:
    """Exact 4-byte float workspace slots/worker for satmedmf_gfs_pool_f32_t16 (+128 safety headroom).

    Exact live-frame accounting (verified line-by-line against satmedmf_column_gfsv17.cuh):
      * Entry frame (`dkt(K) + dku(K)`):                          2*K
      * Promoted main frame (incl. 1-D `q_diff_1(K+1)`):          (59 + 4*N)*K - N - 7
      * Max active child frame (`mfpbltq` / `mfscuq`):            6*K - 2
      * Peak live allocation (`entry + main + max_plume`):        (67 + 4*N)*K - N - 9
      * At (K=55, N=10): peak = 5,866 floats -> capacity = 5,994 floats (23,976 B/worker,
        3.55x smaller than incumbent df32 85,120 B/worker).
    """
    km = int(km)
    ntrac = int(ntrac)
    if km < 1:
        raise ValueError(f"satmedmf_f32_fast_capacity: km={km} must be >= 1")
    if ntrac < 1:
        raise ValueError(f"satmedmf_f32_fast_capacity: ntrac={ntrac} must be >= 1")
    exact_peak = (67 + 4 * ntrac) * km - ntrac - 9
    return max(512, exact_peak + 128)


_SATMEDMF_T16_COMMON = r"""
#ifndef SM_TILE
#define SM_TILE 32
#endif
#define sm_at(p, idx) ((p)[(idx) * SM_TILE])

struct SMWorkspace {
    float* base; const float* table; int top; int capacity; int highwater;
    __device__ __forceinline__ SMWorkspace(float* b, const float* t, int cap)
        : base(b), table(t), top(0), capacity(cap), highwater(0) {}
    template<class T> __device__ __forceinline__ T* alloc(int n) {
        int words = (n * (int)sizeof(T) + (int)sizeof(float) - 1) / (int)sizeof(float);
        if (top + words > capacity) __trap();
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
    __device__ __forceinline__ T& operator()(int i) const { return sm_at(p, i - l1); }
    __device__ __forceinline__ T& operator()(int i, int j) const { return sm_at(p, (i - l1) + d1 * (j - l2)); }
    __device__ __forceinline__ T& operator()(int i, int j, int k) const {
        return sm_at(p, (i - l1) + d1 * ((j - l2) + d2 * (k - l3)));
    }
};
template<class T> struct SMScalar {
    T v;
    __device__ __forceinline__ SMScalar() : v() {}
    __device__ __forceinline__ explicit SMScalar(T init) : v(init) {}
    __device__ __forceinline__ T& operator()(int) { return v; }
    __device__ __forceinline__ const T& operator()(int) const { return v; }
};
struct SMConstPool2D {
    const float* __restrict__ p; int ncol; int col;
    __device__ __forceinline__ SMConstPool2D(const float* ptr, int nc, int c) : p(ptr), ncol(nc), col(c) {}
    __device__ __forceinline__ float operator()(int, int k) const {
        return p[(long long)(k - 1) * ncol + col];
    }
};
struct SMDelPool2D {
    const float* __restrict__ p; int ncol; int col;
    __device__ __forceinline__ SMDelPool2D(const float* prsi_ptr, int nc, int c) : p(prsi_ptr), ncol(nc), col(c) {}
    __device__ __forceinline__ float operator()(int, int k) const {
        return p[(long long)(k - 1) * ncol + col] - p[(long long)k * ncol + col];
    }
};
struct SMConstPool3D {
    const float* __restrict__ p; long long plane; int ncol; int col;
    __device__ __forceinline__ SMConstPool3D(const float* ptr, int km, int nc, int c)
        : p(ptr), plane((long long)km * nc), ncol(nc), col(c) {}
    __device__ __forceinline__ float operator()(int, int k, int n) const {
        return p[(long long)(n - 1) * plane + (long long)(k - 1) * ncol + col];
    }
};
struct SMOutPool2D {
    float* __restrict__ p; int ncol; int col;
    __device__ __forceinline__ SMOutPool2D(float* ptr, int nc, int c) : p(ptr), ncol(nc), col(c) {}
    __device__ __forceinline__ float& operator()(int, int k) const {
        return p[(long long)(k - 1) * ncol + col];
    }
};
struct SMOutPool3D {
    float* __restrict__ p; long long plane; int ncol; int col;
    __device__ __forceinline__ SMOutPool3D(float* ptr, int km, int nc, int c)
        : p(ptr), plane((long long)km * nc), ncol(nc), col(c) {}
    __device__ __forceinline__ float& operator()(int, int k, int n) const {
        return p[(long long)(n - 1) * plane + (long long)(k - 1) * ncol + col];
    }
};

__device__ __forceinline__ float sm_add(float a, float b) { return a + b; }
__device__ __forceinline__ float sm_sub(float a, float b) { return a - b; }
__device__ __forceinline__ float sm_mul(float a, float b) { return a * b; }
__device__ __forceinline__ float sm_div(float a, float b) { return a / b; }
__device__ __forceinline__ float sm_sqrt(float a) { return a > 0.0f ? sqrtf(a) : 0.0f; }
__device__ __forceinline__ float sm_abs(float a) { return fabsf(a); }
__device__ __forceinline__ int sm_nint(float a) { return (int)rintf(a); }
__device__ __forceinline__ float sm_tanh(float a) { return tanhf(a); }
__device__ __forceinline__ float sm_exp(float a) { return expf(a); }
__device__ __forceinline__ float sm_log(float a) { return logf(a); }
__device__ __forceinline__ float sm_pow(float a, float b) { return powf(a, b); }
template<class T> __device__ __forceinline__ T sm_max(T a, T b) { return (b > a) ? b : a; }
template<class T> __device__ __forceinline__ T sm_min(T a, T b) { return (b < a) ? b : a; }
__device__ __forceinline__ float sm_powi(float x, int n) {
    float r = 1.0f;
    if (n < 0) { x = 1.0f / x; n = -n; }
    while (n) { if (n & 1) r = r * x; x = x * x; n >>= 1; }
    return r;
}
#define sm_g     9.80665f
#define sm_rd    287.05f
#define sm_cp    1004.6f
#define sm_rv    461.5f
#define sm_hvap  2500000.0f
#define sm_hfus  333580.0f
#define sm_t0c   273.15f
#define sm_fvirt (sm_rv / sm_rd - 1.0f)
#define sm_eps   (sm_rd / sm_rv)
#define sm_epsm1 (sm_eps - 1.0f)
__device__ __forceinline__ float sm_sign(float a, float b) { float r = fabsf(a); return (b < 0.0f) ? -r : r; }
__device__ __forceinline__ float sm_fpvs(float t, const float* __restrict__ table) {
    float xj = sm_min(sm_max(-8999.0f + 50.0f * t, 1.0f), 7501.0f);
    int jx = (int)sm_min(xj, 7500.0f);
    float f = xj - (float)jx;
    return table[jx - 1] + f * (table[jx] - table[jx - 1]);
}
"""

_SATMEDMF_T16_ENTRY = r"""
extern "C" __global__ void satmedmf_gfs_pool_f32_t16(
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
    float* __restrict__ scratch, int capacity, const float* __restrict__ table,
    int* __restrict__ highwater_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    long long plane = (long long)km * ncol;
    float* tile_base = scratch + (long long)(tid >> 5) * (long long)capacity * SM_TILE + (tid & 31);
    int max_hw = 0;

    for (int col = tid; col < ncol; col += nthr) {
        SMWorkspace ws(tile_base, table, capacity);

        if (tkeh_out != nullptr) {
            int tke_idx = ntke - 1;
            long long tbase = (long long)tke_idx * plane + col;
            const float tkmin = 1.0e-9f;
            float prev = fmaxf(q_in[tbase], tkmin);
            for (int j = 0; j < km - 1; ++j) {
                float nxt = fmaxf(q_in[tbase + (long long)(j + 1) * ncol], tkmin);
                tkeh_out[(long long)j * ncol + col] = 0.5f * (prev + nxt);
                prev = nxt;
            }
            tkeh_out[(long long)(km - 1) * ncol + col] = 0.0f;
        }

        // Compute passive-tracer non-zero bitmask once per column (bit n = 1 iff q_in[n-1] has any nonzero).
        // Tracers n=1 (qv), n=2 (ntcw), n=ntke are always active; n > ntcw && n != ntke are purely linear passive.
        unsigned int nz_tr_mask = 0x7u; // bits 0,1,2 (1-based n=1,2 always active)
        if (ntke < 32) nz_tr_mask |= (1u << ntke);
        int ntrac1 = ntrac - 1;
        for (int n = 3; n <= ntrac1 && n < 32; ++n) {
            if (n == ntke) continue;
            long long qbase = (long long)(n - 1) * plane + col;
            bool any_nz = false;
            for (int j = 0; j < km; ++j) {
                if (q_in[qbase + (long long)j * ncol] != 0.0f) { any_nz = true; break; }
            }
            if (any_nz) nz_tr_mask |= (1u << n);
        }

        // Only dkt and dku stay in SMWorkspace (read back during matrix assembly); all pool I/O is zero-copy!
        float* dkt = ws.alloc<float>(km);
        float* dku = ws.alloc<float>(km);
        for (int j = 0; j < km; ++j) {
            sm_at(dkt, j) = 0.0f;
            sm_at(dku, j) = 0.0f;
        }
        float usfco_v = 0.0f, vsfco_v = 0.0f;
        float dusfc_v = 0.0f, dvsfc_v = 0.0f, dtsfc_v = 0.0f, dqsfc_v = 0.0f;
        float hpbl_v = 0.0f;
        int kpbl_v = 0, kinver_v = km;
        float psk_v = psk_in[col], rbsoil_v = rbsoil_in[col], zorl_v = zorl_in[col];
        float tsea_v = tsea_in[col], heat_v = heat_in[col], evap_v = evap_in[col];
        float stress_v = stress_in[col], spd1_v = spd1_in[col];
        float u10m_v = u10m_in[col], v10m_v = v10m_in[col];
        float fm_v = fm_in[col], fh_v = fh_in[col], xmu_v = xmu_in[col];
        float garea_v = garea_in[col], zvfun_v = zvfun_in[col], sigmaf_v = sigmaf_in[col];
        int* dtidx = (int*)nullptr;
        float* dtend = (float*)nullptr;
        char errmsg[1]; int errflg = 0;

        sm_satmedmfvdifq_run_t16(
            1, km, ntrac, 2, 3, 4, ntke,
            sm_g, sm_rd, sm_cp, sm_rv, sm_hvap, sm_hfus, sm_fvirt, sm_eps, sm_epsm1,
            ten_v_out, ten_u_out, ten_t_out, ten_vd_out,
            u_in, v_in, t_in, q_in,
            usfco_v, vsfco_v, 0, swh_in, hlw_in,
            xmu_v, garea_v, zvfun_v, sigmaf_v, psk_v, rbsoil_v, zorl_v, u10m_v, v10m_v, fm_v, fh_v,
            tsea_v, heat_v, evap_v, stress_v, spd1_v, kpbl_v,
            prsi_in, prsl_in, prslk_in, phii_in, phil_in,
            dt_f, true, dusfc_v, dvsfc_v, dtsfc_v, dqsfc_v, hpbl_v, dkt, dku, kinver_v,
            1.0f, 1.0f, 1.0f, 1.0f, 0.13f, 0.10f, 300.0f, 300.0f, 0, 0,
            1, dtend, dtidx, 1, 2, 3, 1, false, false, errmsg, errflg,
            ncol, col, nz_tr_mask, ws);

        for (int j = 0; j < km; ++j) {
            long long idx = (long long)j * ncol + col;
            dkt_out[idx] = sm_at(dkt, j);
            dku_out[idx] = sm_at(dku, j);
        }
        hpbl_out[col] = hpbl_v;
        kpbl_out[col] = kpbl_v;
        dusfc_out[col] = dusfc_v;
        dvsfc_out[col] = dvsfc_v;
        dtsfc_out[col] = dtsfc_v;
        dqsfc_out[col] = dqsfc_v;
        if (ws.highwater > max_hw) max_hw = ws.highwater;
    }
    if (highwater_out != nullptr && max_hw > 0) {
        atomicMax(highwater_out, max_hw);
    }
}
"""


def _must_replace(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"fast source-transform anchor mismatch ({n}): {label}")
    return src.replace(old, new, 1)


def _must_sub(src: str, pattern: str, repl: str, label: str) -> str:
    matches = re.findall(pattern, src, flags=re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"fast regex anchor mismatch ({len(matches)}): {label}")
    return re.sub(pattern, repl, src, count=1, flags=re.MULTILINE)


def build_satmedmf_gfs_pool_f32_fast_source() -> str:
    """Build fast pure-FP32 zero-copy direct-pool SATMEDMF kernel (0 .f64, 0 B spills)."""
    from woof.core import satmedmf_fast as smf

    col = (_KDIR / "satmedmf_column_gfsv17.cuh").read_text(encoding="utf-8")
    col = re.sub(r"\bdouble\b", "float", col)
    col = smf._promote_im1_scalars(col)
    col = _suffix_f32_lits(col)

    # Keep forward declarations consistent and specialize sm_tridin, sm_mfpbltq, sm_mfscuq, sm_satmedmfvdifq_run
    # Split off forward declarations (lines 1-8) and reconstruct cleanly.
    idx_tr1 = col.rindex("static __device__ __forceinline__ void sm_tridi1(")
    idx_tr2 = col.rindex("static __device__ __forceinline__ void sm_tridi2(")
    idx_trn = col.rindex("static __device__ __forceinline__ void sm_tridin(")
    idx_trt = col.rindex("static __device__ __forceinline__ void sm_tridit(")
    idx_pbl = col.rindex("static __device__ __forceinline__ void sm_mfpbltq(")
    idx_scu = col.rindex("static __device__ __forceinline__ void sm_mfscuq(")
    idx_run = col.rindex("static __device__ __forceinline__ void sm_satmedmfvdifq_run(")

    tr1_body = col[idx_tr1:idx_tr2]
    tr2_body = col[idx_tr2:idx_trn]
    trn_body = col[idx_trn:idx_trt]
    trt_body = col[idx_trt:idx_pbl]
    pbl_body = col[idx_pbl:idx_scu]
    scu_body = col[idx_scu:idx_run]
    run_body = col[idx_run:]

    # 1. Specialize sm_tridin to accept nz_tr_mask and skip zero passive tracers (n > 2 && !(mask & (1<<n)))
    trn_body = _must_replace(
        trn_body,
        "float* raw_au, float* raw_a1, float* raw_a2, SMWorkspace& ws) {",
        "float* raw_au, float* raw_a1, float* raw_a2, unsigned int nz_tr_mask, SMWorkspace& ws) {",
        "sm_tridin_sig",
    )
    trn_body = _must_sub(
        trn_body,
        r"(for\(k=1; k<=nt; k\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(k - 1\) \* n\);\s*(?://[^\n]*\n\s*)?for\(i=1; i<=l; i\+=1\) \{\s*(?://[^\n]*\n\s*)?a2\(i,\(1 \+ is\)\))",
        lambda m: m.group(1).replace("for(k=1; k<=nt; k+=1) {", "for(k=1; k<=nt; k+=1) {\nif (k > 2 && k < 32 && !((nz_tr_mask >> k) & 1u)) continue;", 1),
        "sm_tridin_init_skip",
    )
    trn_body = _must_sub(
        trn_body,
        r"(for\(kk=1; kk<=nt; kk\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(kk - 1\) \* n\);\s*(?://[^\n]*\n\s*)?for\(k=2; k<=\(n - 1\); k\+=1\))",
        lambda m: m.group(1).replace("for(kk=1; kk<=nt; kk+=1) {", "for(kk=1; kk<=nt; kk+=1) {\nif (kk > 2 && kk < 32 && !((nz_tr_mask >> kk) & 1u)) continue;", 1),
        "sm_tridin_fwd_skip",
    )
    trn_body = _must_sub(
        trn_body,
        r"(for\(k=1; k<=nt; k\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(k - 1\) \* n\);\s*(?://[^\n]*\n\s*)?for\(i=1; i<=l; i\+=1\) \{\s*(?://[^\n]*\n\s*)?a2\(i,\(n \+ is\)\))",
        lambda m: m.group(1).replace("for(k=1; k<=nt; k+=1) {", "for(k=1; k<=nt; k+=1) {\nif (k > 2 && k < 32 && !((nz_tr_mask >> k) & 1u)) continue;", 1),
        "sm_tridin_top_skip",
    )
    trn_body = _must_sub(
        trn_body,
        r"(for\(kk=1; kk<=nt; kk\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(kk - 1\) \* n\);\s*(?://[^\n]*\n\s*)?for\(k=\(n - 1\); k>=1; k\+=\(-1\)\))",
        lambda m: m.group(1).replace("for(kk=1; kk<=nt; kk+=1) {", "for(kk=1; kk<=nt; kk+=1) {\nif (kk > 2 && kk < 32 && !((nz_tr_mask >> kk) & 1u)) continue;", 1),
        "sm_tridin_back_skip",
    )

    # 2. Specialize sm_mfpbltq: zero-copy direct pool reads for q1/t1/u1/v1 + skip zero passive tracers
    pbl_body = _must_replace(
        pbl_body,
        "float* raw_q1, float* raw_t1, float* raw_u1, float* raw_v1,",
        "const float* __restrict__ raw_q1, const float* __restrict__ raw_t1, const float* __restrict__ raw_u1, const float* __restrict__ raw_v1,",
        "mfpbltq_const_ptrs",
    )
    pbl_body = _must_replace(
        pbl_body,
        "float a1, SMWorkspace& ws) {",
        "float a1, int ncol, int col, unsigned int nz_tr_mask, SMWorkspace& ws) {",
        "mfpbltq_tail_sig",
    )
    pbl_body = _must_replace(pbl_body, "SMView<float> q1(raw_q1, ix, km, ntrac1, 1, 1, 1);", "SMConstPool3D q1(raw_q1, km, ncol, col);", "mfpbltq_q1")
    pbl_body = _must_replace(pbl_body, "SMView<float> t1(raw_t1, ix, km, 1, 1, 1, 1);", "SMConstPool2D t1(raw_t1, ncol, col);", "mfpbltq_t1")
    pbl_body = _must_replace(pbl_body, "SMView<float> u1(raw_u1, ix, km, 1, 1, 1, 1);", "SMConstPool2D u1(raw_u1, ncol, col);", "mfpbltq_u1")
    pbl_body = _must_replace(pbl_body, "SMView<float> v1(raw_v1, ix, km, 1, 1, 1, 1);", "SMConstPool2D v1(raw_v1, ncol, col);", "mfpbltq_v1")
    pbl_body = _must_replace(
        pbl_body,
        "for(n=(ntcw + 1); n<=ntrac1; n+=1) {",
        "for(n=(ntcw + 1); n<=ntrac1; n+=1) {\nif (n < 32 && !((nz_tr_mask >> n) & 1u)) continue;",
        "mfpbltq_passive_skip",
    )

    # 3. Specialize sm_mfscuq: zero-copy direct pool reads for q1/t1/u1/v1 + skip zero passive tracers
    scu_body = _must_replace(
        scu_body,
        "float* raw_q1, float* raw_t1, float* raw_u1, float* raw_v1,",
        "const float* __restrict__ raw_q1, const float* __restrict__ raw_t1, const float* __restrict__ raw_u1, const float* __restrict__ raw_v1,",
        "mfscuq_const_ptrs",
    )
    scu_body = _must_replace(
        scu_body,
        "float a1, SMWorkspace& ws) {",
        "float a1, int ncol, int col, unsigned int nz_tr_mask, SMWorkspace& ws) {",
        "mfscuq_tail_sig",
    )
    scu_body = _must_replace(scu_body, "SMView<float> q1(raw_q1, ix, km, ntrac1, 1, 1, 1);", "SMConstPool3D q1(raw_q1, km, ncol, col);", "mfscuq_q1")
    scu_body = _must_replace(scu_body, "SMView<float> t1(raw_t1, ix, km, 1, 1, 1, 1);", "SMConstPool2D t1(raw_t1, ncol, col);", "mfscuq_t1")
    scu_body = _must_replace(scu_body, "SMView<float> u1(raw_u1, ix, km, 1, 1, 1, 1);", "SMConstPool2D u1(raw_u1, ncol, col);", "mfscuq_u1")
    scu_body = _must_replace(scu_body, "SMView<float> v1(raw_v1, ix, km, 1, 1, 1, 1);", "SMConstPool2D v1(raw_v1, ncol, col);", "mfscuq_v1")
    scu_body = _must_replace(
        scu_body,
        "for(n=(ntcw + 1); n<=ntrac1; n+=1) {",
        "for(n=(ntcw + 1); n<=ntrac1; n+=1) {\nif (n < 32 && !((nz_tr_mask >> n) & 1u)) continue;",
        "mfscuq_passive_skip",
    )

    # 4. Specialize sm_satmedmfvdifq_run -> sm_satmedmfvdifq_run_t16:
    #    - Zero-copy pool reads (u1,v1,t1,q1,swh,hlw,prsi,prsl,prslk,phii,phil,del)
    #    - Zero-copy pool writes (du,dv,tdt,rtg) with direct assignment instead of read-add-write
    #    - Register scalars for all 23 1-D surface inputs/outputs (no ws.alloc(1)!)
    #    - Eliminate multi-tracer qh & q_diff arrays; guard TVD under (pcnvflg(i) || scuflg(i))
    #    - Skip zero passive tracers (n > 2 && n != ntke) across qcko/qcdo/TVD/f2/tridin/posdef/rtg
    old_run_sig = (
        "static __device__ __forceinline__ void sm_satmedmfvdifq_run("
        "int im, int km, int ntrac, int ntcw, int ntrw, int ntiw, int ntke, "
        "float grav, float rd, float cp, float rv, float hvap, float hfus, float fv, float eps, float epsm1, "
        "float* raw_dv, float* raw_du, float* raw_tdt, float* raw_rtg, "
        "float* raw_u1, float* raw_v1, float* raw_t1, float* raw_q1, "
        "float* raw_usfco, float* raw_vsfco, int icplocn2atm, float* raw_swh, float* raw_hlw, "
        "float* raw_xmu, float* raw_garea, float* raw_zvfun, float* raw_sigmaf, float* raw_psk, "
        "float* raw_rbsoil, float* raw_zorl, float* raw_u10m, float* raw_v10m, float* raw_fm, float* raw_fh, "
        "float* raw_tsea, float* raw_heat, float* raw_evap, float* raw_stress, float* raw_spd1, int* raw_kpbl, "
        "float* raw_prsi, float* raw_del, float* raw_prsl, float* raw_prslk, float* raw_phii, float* raw_phil, "
        "float delt, bool dspheat, float* raw_dusfc, float* raw_dvsfc, float* raw_dtsfc, float* raw_dqsfc, "
        "float* raw_hpbl, float* raw_dkt, float* raw_dku, int* raw_kinver, "
        "float xkzm_m, float xkzm_h, float xkzm_s, float dspfac, float bl_upfr, float bl_dnfr, "
        "float rlmx, float elmx, int sfc_rlm, int tc_pbl, int ntqv, "
        "float* raw_dtend, int* raw_dtidx, int index_of_temperature, int index_of_x_wind, "
        "int index_of_y_wind, int index_of_process_pbl, bool gen_tend, bool ldiag3d, "
        "char* errmsg, int& errflg, SMWorkspace& ws) {"
    )
    new_run_sig = (
        "static __device__ __forceinline__ void sm_satmedmfvdifq_run_t16("
        "int im, int km, int ntrac, int ntcw, int ntrw, int ntiw, int ntke, "
        "float grav, float rd, float cp, float rv, float hvap, float hfus, float fv, float eps, float epsm1, "
        "float* __restrict__ raw_dv, float* __restrict__ raw_du, float* __restrict__ raw_tdt, float* __restrict__ raw_rtg, "
        "const float* __restrict__ raw_u1, const float* __restrict__ raw_v1, const float* __restrict__ raw_t1, const float* __restrict__ raw_q1, "
        "float raw_usfco, float raw_vsfco, int icplocn2atm, const float* __restrict__ raw_swh, const float* __restrict__ raw_hlw, "
        "float raw_xmu, float raw_garea, float raw_zvfun, float raw_sigmaf, float raw_psk, "
        "float raw_rbsoil, float raw_zorl, float raw_u10m, float raw_v10m, float raw_fm, float raw_fh, "
        "float raw_tsea, float raw_heat, float raw_evap, float raw_stress, float raw_spd1, int& raw_kpbl, "
        "const float* __restrict__ raw_prsi, const float* __restrict__ raw_prsl, const float* __restrict__ raw_prslk, "
        "const float* __restrict__ raw_phii, const float* __restrict__ raw_phil, "
        "float delt, bool dspheat, float& raw_dusfc, float& raw_dvsfc, float& raw_dtsfc, float& raw_dqsfc, "
        "float& raw_hpbl, float* raw_dkt, float* raw_dku, int& raw_kinver, "
        "float xkzm_m, float xkzm_h, float xkzm_s, float dspfac, float bl_upfr, float bl_dnfr, "
        "float rlmx, float elmx, int sfc_rlm, int tc_pbl, int ntqv, "
        "float* raw_dtend, int* raw_dtidx, int index_of_temperature, int index_of_x_wind, "
        "int index_of_y_wind, int index_of_process_pbl, bool gen_tend, bool ldiag3d, "
        "char* errmsg, int& errflg, int ncol, int col, unsigned int nz_tr_mask, SMWorkspace& ws) {"
    )
    run_body = _must_replace(run_body, old_run_sig, new_run_sig, "run_sig")

    # Replace pool views (2D/3D)
    view_repls = [
        ("SMView<float> dv(raw_dv, im, km, 1, 1, 1, 1);", "SMOutPool2D dv(raw_dv, ncol, col);"),
        ("SMView<float> du(raw_du, im, km, 1, 1, 1, 1);", "SMOutPool2D du(raw_du, ncol, col);"),
        ("SMView<float> tdt(raw_tdt, im, km, 1, 1, 1, 1);", "SMOutPool2D tdt(raw_tdt, ncol, col);"),
        ("SMView<float> rtg(raw_rtg, im, km, ntrac, 1, 1, 1);", "SMOutPool3D rtg(raw_rtg, km, ncol, col);"),
        ("SMView<float> u1(raw_u1, im, km, 1, 1, 1, 1);", "SMConstPool2D u1(raw_u1, ncol, col);"),
        ("SMView<float> v1(raw_v1, im, km, 1, 1, 1, 1);", "SMConstPool2D v1(raw_v1, ncol, col);"),
        ("SMView<float> t1(raw_t1, im, km, 1, 1, 1, 1);", "SMConstPool2D t1(raw_t1, ncol, col);"),
        ("SMView<float> q1(raw_q1, im, km, ntrac, 1, 1, 1);", "SMConstPool3D q1(raw_q1, km, ncol, col);"),
        ("SMView<float> swh(raw_swh, im, km, 1, 1, 1, 1);", "SMConstPool2D swh(raw_swh, ncol, col);"),
        ("SMView<float> hlw(raw_hlw, im, km, 1, 1, 1, 1);", "SMConstPool2D hlw(raw_hlw, ncol, col);"),
        ("SMView<float> prsi(raw_prsi, im, km+1, 1, 1, 1, 1);", "SMConstPool2D prsi(raw_prsi, ncol, col);"),
        ("SMView<float> del(raw_del, im, km, 1, 1, 1, 1);", "SMDelPool2D del(raw_prsi, ncol, col);"),
        ("SMView<float> prsl(raw_prsl, im, km, 1, 1, 1, 1);", "SMConstPool2D prsl(raw_prsl, ncol, col);"),
        ("SMView<float> prslk(raw_prslk, im, km, 1, 1, 1, 1);", "SMConstPool2D prslk(raw_prslk, ncol, col);"),
        ("SMView<float> phii(raw_phii, im, km+1, 1, 1, 1, 1);", "SMConstPool2D phii(raw_phii, ncol, col);"),
        ("SMView<float> phil(raw_phil, im, km, 1, 1, 1, 1);", "SMConstPool2D phil(raw_phil, ncol, col);"),
    ]
    for old_v, new_v in view_repls:
        run_body = _must_replace(run_body, old_v, new_v, old_v)

    # Replace 1-D input scalar SMViews with SMScalar<float>
    for nm in ("usfco", "vsfco", "xmu", "garea", "zvfun", "sigmaf", "psk", "rbsoil", "zorl",
               "tsea", "u10m", "v10m", "fm", "fh", "evap", "heat", "stress", "spd1"):
        run_body = _must_replace(
            run_body,
            f"SMView<float> {nm}(raw_{nm}, im, 1, 1, 1, 1, 1);",
            f"SMScalar<float> {nm}(raw_{nm});",
            f"scalar_{nm}",
        )
    # Replace 1-D output scalar SMViews with SMScalar<T> and write back before return
    for ty, nm in (("int", "kinver"), ("int", "kpbl"), ("float", "dusfc"), ("float", "dvsfc"),
                   ("float", "dtsfc"), ("float", "dqsfc"), ("float", "hpbl")):
        # Note kpbl and hpbl are passed to sm_mfpbltq by pointer (.p)! Keep kpbl & hpbl in 1-elem SMView or pass &kpbl.v!
        if nm in ("kpbl", "hpbl"):
            continue
        run_body = _must_replace(
            run_body,
            f"SMView<{ty}> {nm}(raw_{nm}, im, 1, 1, 1, 1, 1);",
            f"SMScalar<{ty}> {nm}(raw_{nm});",
            f"out_scalar_{nm}",
        )
    # Keep kpbl and hpbl as 1-element local buffers so .p works for sm_mfpbltq (note sm_mfpbltq uses sm_at(p, 0) = p[0]!)
    run_body = _must_replace(
        run_body,
        "SMView<int> kpbl(raw_kpbl, im, 1, 1, 1, 1, 1);",
        "SMView<int> kpbl(&raw_kpbl, im, 1, 1, 1, 1, 1);",
        "kpbl_ref",
    )
    run_body = _must_replace(
        run_body,
        "SMView<float> hpbl(raw_hpbl, im, 1, 1, 1, 1, 1);",
        "SMView<float> hpbl(&raw_hpbl, im, 1, 1, 1, 1, 1);",
        "hpbl_ref",
    )
    # Write back scalar outputs at return (comment-line-number-independent anchor)
    run_body = _must_sub(
        run_body,
        r"(hpbl\(i\)\s*=\s*hpblx\(i\);\s*(?://[^\n]*\n\s*)?kpbl\(i\)\s*=\s*kpblx\(i\);\s*(?://[^\n]*\n\s*)?\}\s*(?://[^\n]*\n\s*)?)return;",
        r"\1for (int tr_z = ntrac1 + 1; tr_z <= ntrac; ++tr_z) { if (tr_z != ntke) { for (int kz = 1; kz <= km; ++kz) rtg(1, kz, tr_z) = 0.0f; } }\nraw_dusfc = dusfc.v; raw_dvsfc = dvsfc.v; raw_dtsfc = dtsfc.v; raw_dqsfc = dqsfc.v; raw_kinver = kinver.v;\nreturn;",
        "run_return_wb",
    )

    # Update mfpbltq & mfscuq call sites + skip zero passive tracers in qcko/qcdo init
    run_body = _must_sub(
        run_body,
        r"for\(n=1; n<=ntrac1; n\+=1\) \{\s*(?://[^\n]*\n\s*)?for\(k=1; k<=km; k\+=1\) \{\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?if\(pcnvflg\(i\)\) \{\s*(?://[^\n]*\n\s*)?qcko\(i,k,n\)",
        lambda m: m.group(0).replace("for(n=1; n<=ntrac1; n+=1) {", "for(n=1; n<=ntrac1; n+=1) {\nif (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) continue;", 1),
        "qcko_init_skip",
    )
    run_body = _must_replace(
        run_body,
        "sm_mfpbltq(im, im, km, kmpbl, ntcw, ntrac1, dt2, pcnvflg.p, zl.p, zm.p, q1.p, t1.p, u1.p, v1.p, plyr.p, pix.p, thlx.p, thvx.p, gdx.p, hpbl.p, kpbl.p, vpert.p, buou.p, wush.p, tkemean.p, vez0fun.p, xmf.p, tcko.p, qcko.p, ucko.p, vcko.p, xlamue.p, bl_upfr, ws);",
        "if (pcnvflg(1)) sm_mfpbltq(im, im, km, kmpbl, ntcw, ntrac1, dt2, pcnvflg.p, zl.p, zm.p, q1.p, t1.p, u1.p, v1.p, plyr.p, pix.p, thlx.p, thvx.p, gdx.p, hpbl.p, kpbl.p, vpert.p, buou.p, wush.p, tkemean.p, vez0fun.p, xmf.p, tcko.p, qcko.p, ucko.p, vcko.p, xlamue.p, bl_upfr, ncol, col, nz_tr_mask, ws);",
        "call_mfpbltq",
    )
    run_body = _must_replace(
        run_body,
        "sm_mfscuq(im, im, km, kmscu, ntcw, ntrac1, dt2, scuflg.p, zl.p, zm.p, q1.p, t1.p, u1.p, v1.p, plyr.p, pix.p, thlx.p, thvx.p, thlvx.p, gdx.p, thetae.p, krad.p, mrad.p, radmin.p, buod.p, wush.p, tkemean.p, vez0fun.p, xmfd.p, tcdo.p, qcdo.p, ucdo.p, vcdo.p, xlamde.p, bl_dnfr, ws);",
        "if (scuflg(1)) sm_mfscuq(im, im, km, kmscu, ntcw, ntrac1, dt2, scuflg.p, zl.p, zm.p, q1.p, t1.p, u1.p, v1.p, plyr.p, pix.p, thlx.p, thvx.p, thlvx.p, gdx.p, thetae.p, krad.p, mrad.p, radmin.p, buod.p, wush.p, tkemean.p, vez0fun.p, xmfd.p, tcdo.p, qcdo.p, ucdo.p, vcdo.p, xlamde.p, bl_dnfr, ncol, col, nz_tr_mask, ws);",
        "call_mfscuq",
    )

    # Eliminate multi-tracer qh & q_diff allocations -> single 1-D q_diff_1(km+1)
    run_body = _must_replace(
        run_body,
        "SMView<float> qh(ws.alloc<float>((im)*(km-1)*(ntrac-1)), im, km-1, ntrac-1, 1, 1, 1);",
        "// qh computed in register per tracer",
        "elim_qh_alloc",
    )
    run_body = _must_replace(
        run_body,
        "SMView<float> q_diff(ws.alloc<float>((im)*(((km-1)-(0)+1))*(ntrac-1)), im, ((km-1)-(0)+1), ntrac-1, 1, 0, 1);",
        "SMView<float> q_diff_1(ws.alloc<float>((km)+(1)), 1, km+1, 1, 1, 0, 1);",
        "elim_qdiff_alloc",
    )

    # Replace the entire multi-tracer TVD block (comment-line-number-independent!) with guarded, single-tracer, zero-skip TVD
    m_tvd = re.search(
        r"(kps\s*=\s*sm_max<int>\(kmpbl,kmscu\);\s*)(?://[^\n]*\n\s*)?for\(n=1; n<=ntrac1; n\+=1\) \{.*?for\(k=1; k<=kps; k\+=1\) \{\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?tkeh\(i,k\)",
        run_body,
        flags=re.DOTALL,
    )
    if m_tvd is None:
        raise RuntimeError("fast source-transform anchor missing: tvd_block")
    tvd_start = m_tvd.start(0) + len(m_tvd.group(1))
    tkeh_idx = run_body.index("tkeh(i,k)", tvd_start)
    tvd_end = run_body.rindex("for(k=1; k<=kps; k+=1) {", tvd_start, tkeh_idx)
    fast_tvd = r"""// guarded + zero-tracer-skip + register qh/q_diff_1 TVD
if (pcnvflg(1) || scuflg(1)) {
    kmx = sm_max<int>(kpbl(1), krad(1));
    int ktop_tvd = sm_min<int>(kps, kmx - 1);
    for (n = 1; n <= ntrac1; n += 1) {
        if (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) continue;
        if (ktop_tvd >= 1) {
            float q_k1 = q1(1, 1, n);
            float q_k2 = q1(1, 2, n);
            if (q_k1 >= 0.0f) {
                q_diff_1(1, 0) = sm_max<float>(0.0f, 2.0f * q_k1 - q_k2) - q_k1;
            } else {
                q_diff_1(1, 0) = sm_min<float>(0.0f, 2.0f * q_k1 - q_k2) - q_k1;
            }
            int kdiff_end = sm_min<int>(kps, ktop_tvd + 1);
            for (k = 1; k <= kdiff_end; k += 1) {
                q_diff_1(1, k) = q1(1, k, n) - q1(1, k + 1, n);
            }
            for (k = 1; k <= ktop_tvd; k += 1) {
                float qk = q1(1, k, n);
                float qkp = q1(1, k + 1, n);
                float qh_v = 0.5f * (qk + qkp);
                float qh_out = qh_v;
                tem = 0.0f;
                if (pcnvflg(1) && (k < kpbl(1))) tem = xmf(1, k);
                if (scuflg(1) && (k >= mrad(1)) && (k < krad(1))) tem = tem - xmfd(1, k);
                if (tem > 0.0f) {
                    float qdk = q_diff_1(1, k);
                    rrkp = 0.0f;
                    if (sm_abs(qdk) > 1.0e-22f) rrkp = q_diff_1(1, k + 1) / qdk;
                    phkp = (rrkp + sm_abs(rrkp)) / (1.0f + sm_abs(rrkp));
                    qh_out = qkp + phkp * (qh_v - qkp);
                } else if (tem < 0.0f) {
                    float qdk = q_diff_1(1, k);
                    rrkp = 0.0f;
                    if (sm_abs(qdk) > 1.0e-22f) rrkp = q_diff_1(1, k - 1) / qdk;
                    phkp = (rrkp + sm_abs(rrkp)) / (1.0f + sm_abs(rrkp));
                    qh_out = qk + phkp * (qh_v - qk);
                }
                q_half(1, k, n) = qh_out;
            }
        }
    }
}
"""
    run_body = run_body[:tvd_start] + fast_tvd + run_body[tvd_end:]

    # Skip zero passive tracers in f2 init, f2 assembly, tridin call, ntrw negative check, posdef limiter, and rtg write
    # All comment-line-number-independent!
    run_body = _must_sub(
        run_body,
        r"(for\(n=2; n<=ntrac1; n\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(n - 1\) \* km\);\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?f2\(i,\(1 \+ is\)\))",
        lambda m: m.group(1).replace("for(n=2; n<=ntrac1; n+=1) {", "for(n=2; n<=ntrac1; n+=1) {\nif (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) continue;", 1),
        "f2_init_skip",
    )
    run_body = _must_sub(
        run_body,
        r"(for\(n=2; n<=ntrac1; n\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(n - 1\) \* km\);\s*(?://[^\n]*\n\s*)?for\(k=1; k<=km1; k\+=1\) \{\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?dtodsd)",
        lambda m: m.group(1).replace("for(n=2; n<=ntrac1; n+=1) {", "for(n=2; n<=ntrac1; n+=1) {\nif (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) continue;", 1),
        "f2_asm_skip",
    )
    run_body = _must_replace(
        run_body,
        "sm_tridin(im, km, ntrac1, al.p, ad.p, au.p, f1.p, f2.p, au.p, f1.p, f2.p, ws);",
        "sm_tridin(im, km, ntrac1, al.p, ad.p, au.p, f1.p, f2.p, au.p, f1.p, f2.p, nz_tr_mask, ws);",
        "call_tridin",
    )
    run_body = _must_replace(
        run_body,
        "if(((ntrac1 >= 2) && (ntrw > 0))) {",
        "if(((ntrac1 >= 2) && (ntrw > 0) && ((ntrw <= 2) || (ntrw >= 32) || ((nz_tr_mask >> ntrw) & 1u)))) {",
        "ntrw_skip",
    )
    run_body = _must_sub(
        run_body,
        r"(for\(n=2; n<=ntrac1; n\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(n - 1\) \* km\);\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?tsumn\(i\))",
        lambda m: m.group(1).replace("for(n=2; n<=ntrac1; n+=1) {", "for(n=2; n<=ntrac1; n+=1) {\nif (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) continue;", 1),
        "posdef_skip",
    )

    # Direct pool output writes (avoid reading stale ten_*_out before writing; baseline starts with 0.0f)
    run_body = _must_replace(
        run_body,
        "rtg(i,k,ntke) = sm_add((float)(rtg(i,k,ntke)),(float)(qtend));",
        "rtg(i,k,ntke) = qtend;",
        "rtg_ntke_direct",
    )
    run_body = _must_replace(
        run_body,
        "tdt(i,k) = sm_add((float)(tdt(i,k)),(float)(ttend));",
        "tdt(i,k) = ttend;",
        "tdt_direct",
    )
    run_body = _must_replace(
        run_body,
        "rtg(i,k,1) = sm_add((float)(rtg(i,k,1)),(float)(qtend));",
        "rtg(i,k,1) = qtend;",
        "rtg_1_direct",
    )
    run_body = _must_sub(
        run_body,
        r"for\(n=2; n<=ntrac1; n\+=1\) \{\s*(?://[^\n]*\n\s*)?is = \(\(n - 1\) \* km\);\s*(?://[^\n]*\n\s*)?for\(k=1; k<=km; k\+=1\) \{\s*(?://[^\n]*\n\s*)?for\(i=1; i<=im; i\+=1\) \{\s*(?://[^\n]*\n\s*)?qtend = sm_mul\(\(float\)\(sm_sub\(\(float\)\(f2\(i,\(k \+ is\)\)\),\(float\)\(q1\(i,k,n\)\)\)\),\(float\)\(rdt\)\);\s*(?://[^\n]*\n\s*)?rtg\(i,k,n\) = sm_add\(\(float\)\(rtg\(i,k,n\)\),\(float\)\(qtend\)\);",
        lambda m: (
            m.group(0)
            .replace("for(n=2; n<=ntrac1; n+=1) {", "for(n=2; n<=ntrac1; n+=1) {\nif (n > 2 && n < 32 && !((nz_tr_mask >> n) & 1u)) { for(k=1; k<=km; k+=1) rtg(1,k,n) = 0.0f; continue; }", 1)
            .replace("rtg(i,k,n) = sm_add((float)(rtg(i,k,n)),(float)(qtend));", "rtg(i,k,n) = (n == ntke) ? (rtg(i,k,n) + qtend) : qtend;", 1)
        ),
        "rtg_n_direct_skip",
    )
    run_body = _must_replace(
        run_body,
        "du(i,k) = sm_add((float)(du(i,k)),(float)(utend));",
        "du(i,k) = utend;",
        "du_direct",
    )
    run_body = _must_replace(
        run_body,
        "dv(i,k) = sm_add((float)(dv(i,k)),(float)(vtend));",
        "dv(i,k) = vtend;",
        "dv_direct",
    )

    return "\n".join((
        "#define SM_GFS_V17 1",
        _SATMEDMF_T16_COMMON,
        tr1_body,
        tr2_body,
        trn_body,
        trt_body,
        pbl_body,
        scu_body,
        run_body,
        _SATMEDMF_T16_ENTRY,
    ))


@cuda_cache(maxsize=None, ready=True)
def _satmedmf_f32_t16_kernel():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module

    src = build_satmedmf_gfs_pool_f32_fast_source()
    # Default maxrregcount=128 doubles sm_120 occupancy (256 -> 512 thr/SM, only 16B stack)
    # and cuts 163,842-col SATMEDMF to 11.49 ms (3.13x vs df32 baseline); override to "0" for 0B stack.
    maxr = os.environ.get("WOOF_T16_SATMEDMF_MAXRREG", "128").strip()
    opts = ("-std=c++17", "--fmad=true", "-diag-suppress=177,550") + (
        (f"--maxrregcount={maxr}",) if maxr and maxr != "0" else ()
    )
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_satmedmf_f32_t16_kernel", source=src, options=opts, module=mod)
    return mod.get_function("satmedmf_gfs_pool_f32_t16")


def init_satmedmf_t16(host_obj, nthr: int | None = None) -> None:
    """Configure SatmedmfGfsF32 instance in-place for fast pure-FP32 zero-copy execution."""
    import cupy as cp
    from woof.core import satmedmf

    if int(host_obj.ntrac) < 4:
        raise ValueError(
            f"fast SATMEDMF GFS v17 TEMPO specialization requires ntrac >= 4 (got {host_obj.ntrac})"
        )
    host_obj._t16_active = True
    host_obj.capacity = satmedmf_f32_fast_capacity(host_obj.km, host_obj.ntrac)
    bytes_per_thr = host_obj.capacity * 4  # 4-byte float (half of df32)
    ncol_r = ((host_obj.ncol + 31) // 32) * 32
    cap_bytes = getattr(host_obj._arena, "cap_bytes", None)
    if nthr is not None:
        want = ((int(nthr) + 31) // 32) * 32
    else:
        env_nthr = os.environ.get("WOOF_SATMEDMF_NTHR", "").strip()
        if env_nthr:
            want = ((int(env_nthr) + 31) // 32) * 32
        else:
            budget = host_obj._arena.budget_bytes()
            fit_budget = max(32, (budget // bytes_per_thr) & ~31)
            if cap_bytes is not None and cap_bytes > 0:
                max_fit = fit_budget
            else:
                max_fit = max(8192, fit_budget)
            want = min(ncol_r, max_fit)
    if cap_bytes is not None and cap_bytes > 0:
        cap_fit = max(32, (cap_bytes // bytes_per_thr) & ~31)
        want = min(want, cap_fit)
    host_obj.nthr = max(32, min(ncol_r, want))
    host_obj._ws_bytes = host_obj.nthr * bytes_per_thr
    host_obj._arena.ensure(host_obj._ws_bytes)
    host_obj._table = cp.ascontiguousarray(cp.asarray(satmedmf._table(), dtype=cp.float32))
    host_obj._fn = _satmedmf_f32_t16_kernel()
    # Pre-allocated outside capture so even record_highwater=True never heap-allocates on launch
    host_obj._t16_hw_dev = cp.zeros(1, dtype=cp.int32)


def launch_satmedmf_t16(host_obj, f: dict, dt_phys: float, ntke: int, *, record_highwater: bool = False) -> None:
    """Launch fast pure-FP32 zero-copy SATMEDMF kernel (0 host sync; graph-safe under stable arena/exclusive stream)."""
    from woof.core import gfs_v17_bind as _bind

    ntke_i = int(ntke)
    if host_obj.ntrac < 4:
        raise ValueError(f"fast SATMEDMF requires ntrac >= 4 (got {host_obj.ntrac})")
    if not (2 <= ntke_i <= host_obj.ntrac):
        raise ValueError(
            f"fast SATMEDMF requires 2 <= ntke <= ntrac ({host_obj.ntrac}), got ntke={ntke_i}"
        )
    s = "satmedmfvdifq"
    tk_pool = _bind.get(f, "vertical_turbulent_kinetic_energy_at_interface")
    null = np.uint64(0)
    scratch = host_obj._arena.ensure(host_obj._ws_bytes)
    block = int(os.environ.get("WOOF_T16_SATMEDMF_BLOCK", "128"))
    grid = ((host_obj.nthr + block - 1) // block,)
    hw_arg = null
    if record_highwater:
        host_obj._t16_hw_dev.fill(0)
        hw_arg = host_obj._t16_hw_dev
    host_obj._fn(grid, (block,), (
        np.int32(host_obj.ncol), np.int32(host_obj.km), np.int32(host_obj.ntrac), np.int32(ntke_i),
        np.int32(host_obj.nthr), np.float32(dt_phys),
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
        scratch, np.int32(host_obj.capacity), host_obj._table, hw_arg,
    ))


# ===================================================================================================
# 2. Pure Hardware FP32 SAMF Deep + Shallow with 2-Stage CUDA-Graph-Safe Active-Column Compaction
# ===================================================================================================

def _samf_ws_bytes_f32(side: dict, env: dict, nt: int) -> int:
    """Exact 256-byte-aligned warp workspace size when double -> float (sizeof(float)=4, sizeof(int)=4)."""
    tot = 0
    for locs in side["locals"].values():
        for loc in locs:
            cnt = 1
            for lo, hi in loc["dims"]:
                cnt *= eval(hi, {"__builtins__": {}}, env) - eval(lo, {"__builtins__": {}}, env) + 1
            b = max(cnt, 0) * int(nt) * 4
            tot += (b + 255) & ~255
    return tot


_SAMF_F32_PRELUDE = r"""
#define SAMF_EXP expf
#define SAMF_LOG logf
#define SAMF_POW powf
#define SAMF_SQRT sqrtf
#define SAMF_EXPF expf
#define SAMF_LOGF logf
#define SAMF_POWF powf
#define SAMF_SQRTF sqrtf
__device__ __forceinline__ int samf_imax(int a, int b) { return b > a ? b : a; }
__device__ __forceinline__ int samf_imin(int a, int b) { return b < a ? b : a; }
__device__ __forceinline__ float samf_fmax(float a, float b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fmin(float a, float b) { return (b < a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fmaxf(float a, float b) { return (b > a || a != a) ? b : a; }
__device__ __forceinline__ float samf_fminf(float a, float b) { return (b < a || a != a) ? b : a; }
__device__ __forceinline__ size_t samf_ws_round(size_t b) { return (b + 255u) & ~(size_t)255u; }
__device__ __noinline__ void samf_refused_call(const char*) { __trap(); }
__device__ __forceinline__ float samf_fpvs(float t, const float* __restrict__ tb) {
    const float c1 = tb[0], c2 = tb[1];
    const float xj = samf_fmin(samf_fmax(c1 + c2 * t, 1.0f), 7501.0f);
    const int jx = (int)samf_fmin(xj, 7500.0f);
    const float* tbp = tb + 2;
    return tbp[jx - 1] + (xj - (float)jx) * (tbp[jx] - tbp[jx - 1]);
}
"""

_SAMF_COMPACT_HELPERS_SRC = _SAMF_F32_PRELUDE + r"""
extern "C" __global__ void samf_reset_count_i32(int* __restrict__ d_count) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_count = 0;
}

// Coalesced zero-init for deep convection outputs (replaces per-column strided loops 486-490 & 600-612).
extern "C" __global__ void samf_deep_zero_outputs_f32(
    int ncol, int km, int ntrac, int nn,
    float* __restrict__ ten_t, float* __restrict__ ten_u, float* __restrict__ ten_v,
    float* __restrict__ ten_q, float* __restrict__ dqtr,
    float* __restrict__ cnvw, float* __restrict__ cnvc,
    float* __restrict__ ud_mf, float* __restrict__ dd_mf, float* __restrict__ dt_mf,
    float* __restrict__ rn, int* __restrict__ kbot, int* __restrict__ ktop,
    float* __restrict__ cldwrk, float* __restrict__ rainevap)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long plane = (long long)km * ncol;
    if (idx < plane) {
        ten_t[idx] = 0.0f;
        ten_u[idx] = 0.0f;
        ten_v[idx] = 0.0f;
        cnvw[idx] = 0.0f;
        cnvc[idx] = 0.0f;
        ud_mf[idx] = 0.0f;
        dd_mf[idx] = 0.0f;
        dt_mf[idx] = 0.0f;
        for (int tr = 0; tr < ntrac; ++tr) ten_q[(long long)tr * plane + idx] = 0.0f;
        for (int n = 0; n < nn; ++n) dqtr[(long long)n * plane + idx] = 0.0f;
    }
    if (idx < (long long)ncol) {
        rn[idx] = 0.0f;
        kbot[idx] = km + 1;
        ktop[idx] = 0;
        cldwrk[idx] = 0.0f;
        rainevap[idx] = 0.0f;
    }
}

// Coalesced zero-init for shallow convection outputs.
// CRITICAL P0 INVARIANT (samf_shal_ccpp.cuh lines 434-575):
//   - ten_t/u/v/q, dqtr, and rn are ALWAYS cleared for all columns (including kcnv==1).
//   - kbot, ktop, cnvw, cnvc, ud_mf, dt_mf are cleared ONLY when kcnv[c] != 1 (preserving deep values!).
extern "C" __global__ void samf_shal_zero_outputs_f32(
    int ncol, int km, int ntrac, int nn,
    const int* __restrict__ kcnv,
    float* __restrict__ ten_t, float* __restrict__ ten_u, float* __restrict__ ten_v,
    float* __restrict__ ten_q, float* __restrict__ dqtr,
    float* __restrict__ cnvw, float* __restrict__ cnvc,
    float* __restrict__ ud_mf, float* __restrict__ dt_mf,
    float* __restrict__ rn, int* __restrict__ kbot, int* __restrict__ ktop)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long plane = (long long)km * ncol;
    if (idx < plane) {
        const int c = (int)(idx % ncol);
        const bool not_deep = (kcnv[c] != 1);
        ten_t[idx] = 0.0f;
        ten_u[idx] = 0.0f;
        ten_v[idx] = 0.0f;
        for (int tr = 0; tr < ntrac; ++tr) ten_q[(long long)tr * plane + idx] = 0.0f;
        for (int n = 0; n < nn; ++n) dqtr[(long long)n * plane + idx] = 0.0f;
        if (not_deep) {
            cnvw[idx] = 0.0f;
            cnvc[idx] = 0.0f;
            ud_mf[idx] = 0.0f;
            dt_mf[idx] = 0.0f;
        }
    }
    if (idx < (long long)ncol) {
        rn[idx] = 0.0f;
        if (kcnv[idx] != 1) {
            kbot[idx] = km + 1;
            ktop[idx] = 0;
        }
    }
}

// Exact FP32 prescreen for samfdeepcnv through line 1047 (default GFS v17: !progomega, !do_ca, !do_mynnedmf).
// Uses tiny warp-tiled FP32 scratch (11 arrays * km * 4B * 32 = 77 KB/warp at L55, 16x smaller than heavy SAMF).
// Every thread in each 32-lane warp executes __ballot_sync safely (no early return before ballot!).
extern "C" __global__ void samf_deep_prescreen_f32(
    int ncol, int km, int nthr,
    float cliq, float cp, float cvap, float eps, float epsm1, float grav, float hvap, float rv, float t0c,
    const float* __restrict__ prslp, const float* __restrict__ psp, const float* __restrict__ phil,
    const float* __restrict__ t1, const float* __restrict__ q1,
    const float* __restrict__ dot, const float* __restrict__ hpbl, const int* __restrict__ islimsk,
    const float* __restrict__ fpvs_tb,
    float* __restrict__ scr,
    int* __restrict__ active_idx, int* __restrict__ d_nactive)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // 11 arrays of length km per lane: prsl, pfld, zo, zi, to, qo, po, qeso, rh, heo, heso
    float* wbase = scr + (size_t)warp * (size_t)(11 * km) * 32u + lane;
#define PS(a, k) wbase[((size_t)(a) * km + ((k) - 1)) * 32u]
    const int km1 = km - 1;
    const float el2orc = (hvap * hvap) / (rv * cp);
    const float fact1 = (cvap - cliq) / rv;
    const float fact2 = (hvap / rv) - (fact1 * t0c);
    const float sfclfac = 0.2f;
    const float cinpcrmx = 180.0f, cinpcrmn = 120.0f, rhcrt = 0.75f;
    const float w3l = -5.0e-3f, w4l = -5.0e-4f, w3s = -1.0e-3f, w4s = -2.0e-5f;

    // Loop over warp-aligned column chunks so all 32 lanes stay converged at __ballot_sync!
    const int ncol_r = ((ncol + 31) / 32) * 32;
    for (int c = tid; c < ncol_r; c += nthr) {
        bool cnvflg = false;
        if (c < ncol) {
            cnvflg = true;
            const float ps = psp[c] * 0.001f;
            const float tx1 = 1.0f / ps;
            int kmax = km, kbmax = km, kbm = km;
            for (int k = 1; k <= km; ++k) {
                const float pk = prslp[(size_t)(k - 1) * ncol + c] * 0.001f;
                PS(0, k) = pk;
                if ((pk * tx1) > 0.04f) kmax = k + 1;
                if ((pk * tx1) > 0.45f) kbmax = k + 1;
                if ((pk * tx1) > 0.70f) kbm = k + 1;
            }
            kmax = samf_imin(km, kmax);
            kbmax = samf_imin(kbmax, kmax);
            kbm = samf_imin(samf_imin(kbm, kmax), km);

            for (int k = 1; k <= km; ++k) {
                PS(2, k) = phil[(size_t)(k - 1) * ncol + c] / grav; // zo
            }
            for (int k = 1; k <= km1; ++k) {
                PS(3, k) = 0.5f * (PS(2, k) + PS(2, k + 1)); // zi
            }
            const int k_top = samf_imin(kmax, km);
            const int k_top1 = samf_imin(kmax - 1, km1);
            for (int k = 1; k <= k_top; ++k) {
                const float pf = PS(0, k) * 10.0f;
                PS(1, k) = pf; // pfld
                const float tk = t1[(size_t)(k - 1) * ncol + c];
                float qk = q1[(size_t)(k - 1) * ncol + c];
                PS(4, k) = tk; // to
                float qes = 0.01f * samf_fpvs(tk, fpvs_tb);
                qes = (eps * qes) / (pf + epsm1 * qes);
                qes = samf_fmax(qes, 1.0e-8f);
                qk = samf_fmax(qk, 1.0e-10f);
                PS(5, k) = qk; // qo
                PS(7, k) = qes; // qeso
                const float tem = phil[(size_t)(k - 1) * ncol + c] + cp * tk;
                PS(9, k) = tem + hvap * qk; // heo
                PS(10, k) = tem + hvap * qes; // heso
            }
            const float sfcpbl = sfclfac * hpbl[c];
            int kb1 = 1;
            bool flg = true;
            for (int k = 2; k <= km1; ++k) {
                if (flg && (PS(2, k) <= sfcpbl)) kb1 = k;
                else flg = false;
            }
            kb1 = samf_imin(kb1, kbm);
            float hmax = PS(9, kb1);
            int kb = kb1;
            for (int k = 2; k <= km; ++k) {
                if (k > kb1 && k <= kbm) {
                    if (PS(9, k) > hmax) { kb = k; hmax = PS(9, k); }
                }
            }
            for (int k = 1; k <= k_top1; ++k) {
                const float dz = 0.5f * (PS(2, k + 1) - PS(2, k));
                const float dp = 0.5f * (PS(1, k + 1) - PS(1, k));
                const float tp1 = PS(4, k + 1);
                const float pfp1 = PS(1, k + 1);
                const float es = 0.01f * samf_fpvs(tp1, fpvs_tb);
                const float pprime = pfp1 + epsm1 * es;
                const float qs = (eps * es) / pprime;
                const float dqsdp = -(qs / pprime);
                const float desdt = es * ((fact1 / tp1) + (fact2 / (tp1 * tp1)));
                const float dqsdt = ((qs * pfp1) * desdt) / (es * pprime);
                const float gamma = (el2orc * PS(7, k + 1)) / (tp1 * tp1);
                const float dt = (grav * dz + (hvap * dqsdp) * dp) / (cp * (1.0f + gamma));
                const float dq = dqsdt * dt + dqsdp * dp;
                PS(4, k) = tp1 + dt;
                PS(5, k) = PS(5, k + 1) + dq;
                PS(6, k) = 0.5f * (PS(1, k) + pfp1);
            }
            for (int k = 1; k <= k_top1; ++k) {
                const float tk = PS(4, k);
                const float pok = PS(6, k);
                float qes = 0.01f * samf_fpvs(tk, fpvs_tb);
                qes = (eps * qes) / (pok + epsm1 * qes);
                qes = samf_fmax(qes, 1.0e-8f);
                const float qk = samf_fmax(PS(5, k), 1.0e-10f);
                PS(5, k) = qk;
                PS(7, k) = qes;
                PS(8, k) = samf_fmin(qk / qes, 1.0f); // rh
                const float gzm = (0.5f * grav) * (PS(2, k) + PS(2, k + 1)) + cp * tk;
                PS(9, k) = gzm + hvap * qk; // heo
                PS(10, k) = gzm + hvap * qes; // heso
            }
            // Cut 1 (line 887): first cloud base search
            flg = true;
            int kbcon = kmax;
            for (int k = 1; k <= km1; ++k) {
                if (flg && (k <= kbmax)) {
                    if ((k > kb) && (PS(9, kb) > PS(10, k))) { kbcon = k; flg = false; }
                }
            }
            if (kbcon == kmax) cnvflg = false;
            // Cut 2 (line 944): CIN / vertical velocity trigger
            if (cnvflg) {
                const float pdot = 0.01f * dot[(size_t)(kbcon - 1) * ncol + c];
                const float w3 = (islimsk[c] == 1) ? w3l : w3s;
                const float w4 = (islimsk[c] == 1) ? w4l : w4s;
                float tem;
                if (pdot <= w4) tem = (pdot - w4) / (w3 - w4);
                else if (pdot >= (-w4)) tem = -((pdot + w4) / (w4 - w3));
                else tem = 0.0f;
                tem = samf_fmin(samf_fmax(tem, -1.0f), 1.0f);
                const float cinpcr = cinpcrmx - (1.0f - tem) * (0.5f * (cinpcrmx - cinpcrmn));
                const float tem1 = PS(1, kb) - PS(1, kbcon);
                if ((tem1 > cinpcr) && (PS(3, kbcon) > hpbl[c])) cnvflg = false;
            }
            // Cut 3 (line 1000): second cloud base search from k=1..kbm
            if (cnvflg) {
                hmax = PS(9, 1);
                kb = 1;
                for (int k = 2; k <= kbm; ++k) {
                    if (PS(9, k) > hmax) { kb = k; hmax = PS(9, k); }
                }
                flg = true;
                kbcon = kmax;
                for (int k = 1; k <= km1; ++k) {
                    if (flg && (k <= kbmax)) {
                        if ((k > kb) && (PS(9, kb) > PS(10, k))) { kbcon = k; flg = false; }
                    }
                }
                if (kbcon == kmax) cnvflg = false;
            }
            // Cut 4 (line 1047): sub-cloud mean RH threshold
            if (cnvflg) {
                float rhbar = 0.0f, sumx = 0.0f;
                for (int k = kb; k < kbcon; ++k) {
                    const float dz = PS(2, k + 1) - PS(2, k);
                    rhbar += PS(8, k) * dz;
                    sumx += dz;
                }
                rhbar /= sumx;
                if (rhbar < rhcrt) cnvflg = false;
            }
        }
        // Warp-aggregated compaction (0 host sync, 100% CUDA-Graph-safe)
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, cnvflg);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(d_nactive, __popc(mask));
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (cnvflg) {
                const int offset = __popc(mask & ((1u << lane) - 1u));
                active_idx[base + offset] = c;
            }
        }
    }
#undef PS
}

// Exact FP32 prescreen for samfshalcnv through lines 540 (kcnv==1 veto) and 960 (!progomega).
extern "C" __global__ void samf_shal_prescreen_f32(
    int ncol, int km, int nthr,
    float cliq, float cp, float cvap, float eps, float epsm1, float grav, float hvap, float rv, float t0c,
    const float* __restrict__ prslp, const float* __restrict__ psp, const float* __restrict__ phil,
    const float* __restrict__ t1, const float* __restrict__ q1,
    const float* __restrict__ dot, const float* __restrict__ hpbl,
    const int* __restrict__ islimsk, const int* __restrict__ kcnv,
    const float* __restrict__ fpvs_tb,
    float* __restrict__ scr,
    int* __restrict__ active_idx, int* __restrict__ d_nactive)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* wbase = scr + (size_t)warp * (size_t)(11 * km) * 32u + lane;
#define PS(a, k) wbase[((size_t)(a) * km + ((k) - 1)) * 32u]
    const int km1 = km - 1;
    const float el2orc = (hvap * hvap) / (rv * cp);
    const float fact1 = (cvap - cliq) / rv;
    const float fact2 = (hvap / rv) - (fact1 * t0c);
    const float sfclfac = 0.2f;
    const float cinpcrmx = 180.0f, cinpcrmn = 120.0f, rhcrt = 0.75f;
    const float w3l = -5.0e-3f, w4l = -5.0e-4f, w3s = -1.0e-3f, w4s = -2.0e-5f;

    const int ncol_r = ((ncol + 31) / 32) * 32;
    for (int c = tid; c < ncol_r; c += nthr) {
        bool cnvflg = false;
        if (c < ncol && kcnv[c] != 1) {
            cnvflg = true;
            const float ps = psp[c] * 0.001f;
            const float tx1 = 1.0f / ps;
            int kbm = km, kmax = km;
            for (int k = 1; k <= km; ++k) {
                const float pk = prslp[(size_t)(k - 1) * ncol + c] * 0.001f;
                PS(0, k) = pk;
                if ((pk * tx1) > 0.70f) kbm = k + 1;
                if ((pk * tx1) > 0.60f) kmax = k + 1;
            }
            kbm = samf_imin(samf_imin(kbm, kmax), km);
            for (int k = 1; k <= km; ++k) {
                PS(2, k) = phil[(size_t)(k - 1) * ncol + c] / grav; // zo
            }
            for (int k = 1; k <= km1; ++k) {
                PS(3, k) = 0.5f * (PS(2, k) + PS(2, k + 1)); // zi
            }
            int kpbl = 1;
            bool flg = true;
            for (int k = 2; k <= km1; ++k) {
                if (flg && (PS(2, k) <= hpbl[c])) kpbl = k;
                else flg = false;
            }
            kpbl = samf_imin(kpbl, kbm);
            // Clamp mass-level & interface loop bounds to km / km1 even when kmax == km + 1
            // (matches dense samf_shal_ccpp.cuh outer loops k=1..km and k=1..km1).
            const int k_top = samf_imin(kmax, km);
            const int k_top1 = samf_imin(kmax - 1, km1);
            for (int k = 1; k <= k_top; ++k) {
                const float pf = PS(0, k) * 10.0f;
                PS(1, k) = pf;
                const float tk = t1[(size_t)(k - 1) * ncol + c];
                float qk = q1[(size_t)(k - 1) * ncol + c];
                PS(4, k) = tk;
                float qes = 0.01f * samf_fpvs(tk, fpvs_tb);
                qes = (eps * qes) / (pf + epsm1 * qes);
                qes = samf_fmax(qes, 1.0e-8f);
                qk = samf_fmax(qk, 1.0e-10f);
                PS(5, k) = qk;
                PS(7, k) = qes;
                const float tem = phil[(size_t)(k - 1) * ncol + c] + cp * tk;
                PS(9, k) = tem + hvap * qk;
                PS(10, k) = tem + hvap * qes;
            }
            const float sfcpbl = sfclfac * hpbl[c];
            int kb1 = 1;
            flg = true;
            for (int k = 1; k <= km1; ++k) {
                if (flg && (PS(2, k) <= sfcpbl)) kb1 = k;
                else flg = false;
            }
            kb1 = samf_imin(kb1, kpbl);
            float hmax = PS(9, kb1);
            int kb = kb1;
            for (int k = 2; k <= km; ++k) {
                if (k > kb1 && k <= kpbl) {
                    if (PS(9, k) > hmax) { kb = k; hmax = PS(9, k); }
                }
            }
            for (int k = 1; k <= k_top1; ++k) {
                const float dz = 0.5f * (PS(2, k + 1) - PS(2, k));
                const float dp = 0.5f * (PS(1, k + 1) - PS(1, k));
                const float tp1 = PS(4, k + 1);
                const float pfp1 = PS(1, k + 1);
                const float es = 0.01f * samf_fpvs(tp1, fpvs_tb);
                const float pprime = pfp1 + epsm1 * es;
                const float qs = (eps * es) / pprime;
                const float dqsdp = -(qs / pprime);
                const float desdt = es * ((fact1 / tp1) + (fact2 / (tp1 * tp1)));
                const float dqsdt = ((qs * pfp1) * desdt) / (es * pprime);
                const float gamma = (el2orc * PS(7, k + 1)) / (tp1 * tp1);
                const float dt = (grav * dz + (hvap * dqsdp) * dp) / (cp * (1.0f + gamma));
                const float dq = dqsdt * dt + dqsdp * dp;
                PS(4, k) = tp1 + dt;
                PS(5, k) = PS(5, k + 1) + dq;
                PS(6, k) = 0.5f * (PS(1, k) + pfp1);
            }
            for (int k = 1; k <= k_top1; ++k) {
                const float tk = PS(4, k);
                const float pok = PS(6, k);
                float qes = 0.01f * samf_fpvs(tk, fpvs_tb);
                qes = (eps * qes) / (pok + epsm1 * qes);
                qes = samf_fmax(qes, 1.0e-8f);
                const float qk = samf_fmax(PS(5, k), 1.0e-10f);
                PS(5, k) = qk;
                PS(7, k) = qes;
                PS(8, k) = samf_fmin(qk / qes, 1.0f);
                const float gzm = (0.5f * grav) * (PS(2, k) + PS(2, k + 1)) + cp * tk;
                PS(9, k) = gzm + hvap * qk;
                PS(10, k) = gzm + hvap * qes;
            }
            // Cut 1 (line 828): shallow cloud base search (k < kbm)
            flg = true;
            int kbcon = kmax;
            for (int k = 2; k <= km1; ++k) {
                if (flg && (k < kbm)) {
                    if ((k > kb) && (PS(9, kb) > PS(10, k))) { kbcon = k; flg = false; }
                }
            }
            if (kbcon == kmax) cnvflg = false;
            // Cut 2 (line 875): CIN / vertical velocity trigger
            if (cnvflg) {
                const float pdot = 0.01f * dot[(size_t)(kbcon - 1) * ncol + c];
                const float w3 = (islimsk[c] == 1) ? w3l : w3s;
                const float w4 = (islimsk[c] == 1) ? w4l : w4s;
                float tem;
                if (pdot <= w4) tem = (pdot - w4) / (w3 - w4);
                else if (pdot >= (-w4)) tem = -((pdot + w4) / (w4 - w3));
                else tem = 0.0f;
                tem = samf_fmin(samf_fmax(tem, -1.0f), 1.0f);
                const float cinpcr = cinpcrmx - (1.0f - tem) * (0.5f * (cinpcrmx - cinpcrmn));
                const float tem1 = PS(1, kb) - PS(1, kbcon);
                if ((tem1 > cinpcr) && (PS(3, kbcon) > hpbl[c])) cnvflg = false;
            }
            // Cut 3 (line 923): second cloud base search from k=1..kpbl
            if (cnvflg) {
                hmax = PS(9, 1);
                kb = 1;
                for (int k = 2; k <= kpbl; ++k) {
                    if (PS(9, k) > hmax) { kb = k; hmax = PS(9, k); }
                }
                flg = true;
                kbcon = kmax;
                for (int k = 2; k <= km1; ++k) {
                    if (flg && (k < kbm)) {
                        if ((k > kb) && (PS(9, kb) > PS(10, k))) { kbcon = k; flg = false; }
                    }
                }
                if (kbcon == kmax) cnvflg = false;
            }
            // Cut 4 (line 960): sub-cloud mean RH threshold
            if (cnvflg) {
                float rhbar = 0.0f, sumx = 0.0f;
                for (int k = kb; k < kbcon; ++k) {
                    const float dz = PS(2, k + 1) - PS(2, k);
                    rhbar += PS(8, k) * dz;
                    sumx += dz;
                }
                rhbar /= sumx;
                if (rhbar < rhcrt) cnvflg = false;
            }
        }
        const unsigned int mask = __ballot_sync(0xFFFFFFFFu, cnvflg);
        if (mask != 0u) {
            const int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(d_nactive, __popc(mask));
            base = __shfl_sync(0xFFFFFFFFu, base, leader);
            if (cnvflg) {
                const int offset = __popc(mask & ((1u << lane) - 1u));
                active_idx[base + offset] = c;
            }
        }
    }
#undef PS
}
"""


def build_samf_compact_f32_source(cuh_path: Path, side_path: Path, km: int, nn: int, ntr: int, *, deep: bool):
    """Build pure-FP32 warp-tiled SAMF heavy kernel with BOTH dense and persistent-compact entry points."""
    from woof.core import samf_books
    text = samf_books.close(cuh_path.read_text(encoding="utf-8"), deep=deep)
    side = json.loads(side_path.read_text(encoding="utf-8"))
    env = dict(im=1, km=int(km), nn=int(nn), ntr=int(ntr), ntc=0)
    wpw = _samf_ws_bytes_f32(side, env, 32)

    idx_end_pre = text.index("#endif") + len("#endif")
    idx_glob = text.rindex('extern "C" __global__ void ')
    body = text[idx_end_pre:idx_glob]
    glob = text[idx_glob:]

    def _to_pure_f32_block(block: str) -> str:
        block = block.replace("__longlong_as_double(0x7ff0000000000000LL)", "__int_as_float(0x7f800000)")
        block = block.replace("__longlong_as_double(0xfff0000000000000LL)", "__int_as_float(0xff800000)")
        block = re.sub(r"\bdouble\b", "float", block)
        for fn in ("fabs", "fmod", "round", "fmax", "fmin"):
            block = re.sub(rf"\b{fn}\s*\(", f"{fn}f(", block)
        out_lines = []
        for line in block.splitlines():
            st = line.lstrip()
            if st.startswith("#") or st.startswith("//"):
                out_lines.append(line)
            elif "//" in line:
                c_part, cm = line.split("//", 1)
                out_lines.append(_suffix_f32_lits(c_part) + "//" + cm)
            else:
                out_lines.append(_suffix_f32_lits(line))
        return "\n".join(out_lines)

    body_f32 = _to_pure_f32_block(body)
    glob_f32 = _to_pure_f32_block(glob)
    if not deep:
        # Harden inherited shallow SAMF top-level kbm clamp so truncated domains (prsl(km)/ps > 0.70)
        # can never propagate kbm = km+1 into ktcon1/ktcon -> del[km+1] OOB.
        body_f32 = _must_replace(
            body_f32,
            "    { const int __hi50 = im; for (i = 1; i <= __hi50; i += 1) {\n"
            "        kbm[0] = samf_imin(kbm[0], kmax[0]);\n"
            "    } }",
            "    { const int __hi50 = im; for (i = 1; i <= __hi50; i += 1) {\n"
            "        kbm[0] = samf_imin(samf_imin(kbm[0], kmax[0]), km);\n"
            "    } }",
            "shal_kbm_clamp_km",
        )

    # Dense fallback entry (warp-tiled, pure FP32, 0 .f64)
    dense_glob = _must_replace(
        glob_f32,
        ", c, NC, ct, NT, ws);",
        f", c, NC, (ct & 31), 32, ws + (long long)(ct >> 5) * {wpw}LL);",
        "dense_glob_warp_ws",
    )

    # Compact persistent grid-stride entry reading *d_nactive on device (0 host sync, CUDA-Graph-safe!)
    # Also create a compact body that skips the redundant initial zero-init already done by Stage 1A!
    run_name = "samfdeepcnv_run" if deep else "samfshalcnv_run"
    compact_body = body_f32.replace(f"void {run_name}(", f"void {run_name}_prezeroed(", 1)
    if deep:
        # Lines 486-490 (ten_t/u/v/q, dqtr) and 600-612 (cnvw/cnvc/ud/dd/dt_mf) already zeroed by Stage 1A
        for ln_pat in (
            "for (int __a1 = 1; __a1 <= 1; ++__a1) { for (int __a2 = 1; __a2 <= (1)+(ten_t__e2)-1; ++__a2) { ten_t[(((__a2)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a3 = 1; __a3 <= 1; ++__a3) { for (int __a4 = 1; __a4 <= (1)+(ten_u__e2)-1; ++__a4) { ten_u[(((__a4)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a5 = 1; __a5 <= 1; ++__a5) { for (int __a6 = 1; __a6 <= (1)+(ten_v__e2)-1; ++__a6) { ten_v[(((__a6)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a7 = 1; __a7 <= 1; ++__a7) { for (int __a8 = 1; __a8 <= (1)+(ten_q__e2)-1; ++__a8) { for (int __a9 = 1; __a9 <= (1)+(ten_q__e3)-1; ++__a9) { ten_q[(((__a8)-(1))+((__a9)-(1))*(ten_q__e2))*NC+c] = 0.0f; } } }",
            "for (int __a10 = 1; __a10 <= 1; ++__a10) { for (int __a11 = 1; __a11 <= (1)+(dqtr__e2)-1; ++__a11) { for (int __a12 = 1; __a12 <= (1)+(dqtr__e3)-1; ++__a12) { dqtr[(((__a11)-(1))+((__a12)-(1))*(dqtr__e2))*NC+c] = 0.0f; } } }",
        ):
            compact_body = _must_replace(compact_body, ln_pat, "/* Stage 1A prezeroed */", f"deep_prezero_{ln_pat[:20]}")
        # Skip 600-612 cnvw/cnvc/ud/dd/dt_mf clears
        deep_cld_clr = (
            "    { const int __hi45 = km; for (k = 1; k <= __hi45; k += 1) {\n"
            "        { const int __hi46 = im; for (i = 1; i <= __hi46; i += 1) {\n"
            "            cnvw[(((k)-(1)))*NC+c] = 0.0f;\n"
            "            cnvc[(((k)-(1)))*NC+c] = 0.0f;\n"
            "        } }\n"
            "    } }\n"
            "    { const int __hi47 = km; for (k = 1; k <= __hi47; k += 1) {\n"
            "        { const int __hi48 = im; for (i = 1; i <= __hi48; i += 1) {\n"
            "            ud_mf[(((k)-(1)))*NC+c] = 0.0f;\n"
            "            dd_mf[(((k)-(1)))*NC+c] = 0.0f;\n"
            "            dt_mf[(((k)-(1)))*NC+c] = 0.0f;\n"
            "        } }\n"
            "    } }"
        )
        compact_body = _must_replace(compact_body, deep_cld_clr, "    /* Stage 1A prezeroed cnvw/cnvc/mf */", "deep_cld_clr")
    else:
        for ln_pat in (
            "for (int __a1 = 1; __a1 <= 1; ++__a1) { for (int __a2 = 1; __a2 <= (1)+(ten_t__e2)-1; ++__a2) { ten_t[(((__a2)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a3 = 1; __a3 <= 1; ++__a3) { for (int __a4 = 1; __a4 <= (1)+(ten_u__e2)-1; ++__a4) { ten_u[(((__a4)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a5 = 1; __a5 <= 1; ++__a5) { for (int __a6 = 1; __a6 <= (1)+(ten_v__e2)-1; ++__a6) { ten_v[(((__a6)-(1)))*NC+c] = 0.0f; } }",
            "for (int __a7 = 1; __a7 <= 1; ++__a7) { for (int __a8 = 1; __a8 <= (1)+(ten_q__e2)-1; ++__a8) { for (int __a9 = 1; __a9 <= (1)+(ten_q__e3)-1; ++__a9) { ten_q[(((__a8)-(1))+((__a9)-(1))*(ten_q__e2))*NC+c] = 0.0f; } } }",
            "for (int __a10 = 1; __a10 <= 1; ++__a10) { for (int __a11 = 1; __a11 <= (1)+(dqtr__e2)-1; ++__a11) { for (int __a12 = 1; __a12 <= (1)+(dqtr__e3)-1; ++__a12) { dqtr[(((__a11)-(1))+((__a12)-(1))*(dqtr__e2))*NC+c] = 0.0f; } } }",
        ):
            compact_body = _must_replace(compact_body, ln_pat, "/* Stage 1A prezeroed */", f"shal_prezero_{ln_pat[:20]}")
        shal_cld_clr = (
            "    { const int __hi45 = km; for (k = 1; k <= __hi45; k += 1) {\n"
            "        { const int __hi46 = im; for (i = 1; i <= __hi46; i += 1) {\n"
            "            if (cnvflg[ct]) {\n"
            "                cnvw[(((k)-(1)))*NC+c] = 0.0f;\n"
            "                cnvc[(((k)-(1)))*NC+c] = 0.0f;\n"
            "                ud_mf[(((k)-(1)))*NC+c] = 0.0f;\n"
            "                dt_mf[(((k)-(1)))*NC+c] = 0.0f;\n"
            "            }\n"
            "        } }\n"
            "    } }"
        )
        compact_body = _must_replace(compact_body, shal_cld_clr, "    /* Stage 1A prezeroed cnvw/cnvc/mf for kcnv!=1 */", "shal_cld_clr")

    # Note: remove duplicate progsigma_calc in compact_body if present
    idx_run_in_cbody = compact_body.rindex(f"void {run_name}_prezeroed(")
    # Keep only the prezeroed function definition (progsigma_calc is already defined in body_f32!)
    compact_fn_only = compact_body[compact_body.rindex("__device__", 0, idx_run_in_cbody):]

    # Build persistent compact global kernel
    kname = side["kernel"]
    compact_glob = glob_f32.replace(f"void {kname}(", f"void {kname}_compact(", 1)
    compact_glob = _must_replace(
        compact_glob,
        "int ncol, int col0, int NC, int NT, char* ws) {",
        "int ncol, int NC, int NT, const int* __restrict__ active_idx, const int* __restrict__ d_nactive, char* ws) {",
        "compact_glob_sig",
    )
    compact_loop_old = (
        "    const int ct = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (ct >= NT) return;\n"
        "    const int c = col0 + ct;\n"
        "    if (c >= ncol) return;\n"
        f"    {run_name}("
    )
    compact_loop_new = (
        "    const int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (tid >= NT) return;\n"
        "    const int n_act = *d_nactive;\n"
        "    if (tid >= n_act) return;\n"
        "    const int lane = tid & 31;\n"
        f"    char* warp_ws = ws + (long long)(tid >> 5) * {wpw}LL;\n"
        "    for (int ai = tid; ai < n_act; ai += NT) {\n"
        "        const int c = active_idx[ai];\n"
        f"        {run_name}_prezeroed("
    )
    compact_glob = _must_replace(compact_glob, compact_loop_old, compact_loop_new, "compact_glob_loop")
    compact_glob = _must_replace(
        compact_glob,
        ", c, NC, ct, NT, ws);\n}",
        ", c, NC, lane, 32, warp_ws);\n    }\n}",
        "compact_glob_call",
    )

    full_src = "\n".join((_SAMF_F32_PRELUDE, body_f32, compact_fn_only, dense_glob, compact_glob))
    return full_src, side, wpw


@cuda_cache(maxsize=None, ready=True)
def _samf_post_f32_module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module

    raw = (_KDIR / "samf_post.cu").read_text(encoding="utf-8")
    raw = re.sub(r"\bdouble\b", "float", raw)
    for fn in ("fabs", "fmod", "round", "fmax", "fmin"):
        raw = re.sub(rf"\b{fn}\s*\(", f"{fn}f(", raw)
    out_lines = []
    for line in raw.splitlines():
        st = line.lstrip()
        if st.startswith("#") or st.startswith("//"):
            out_lines.append(line)
        elif "//" in line:
            c_part, cm = line.split("//", 1)
            out_lines.append(_suffix_f32_lits(c_part) + "//" + cm)
        else:
            out_lines.append(_suffix_f32_lits(line))
    from woof.core import gfs_v17_fast_kernels as _fk
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    post_src = (
        STEP_PARAMS_CUH + "\n"
        + "\n".join(out_lines) + "\n"
        + _fk._SAMF_POST_EXTRA_SRC + "\n"
    )
    opts = ("-std=c++17", "--fmad=true", f"-I{_KDIR}")
    mod = cp.RawModule(code=post_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_samf_post_f32_module", source=post_src, options=opts, module=mod)
    return mod


@cuda_cache(maxsize=None, ready=True)
def _samf_t16_modules(km: int, nn: int, ntr: int):
    import cupy as cp
    from woof.certify.kernel_manifest import record_module

    maxr = os.environ.get("WOOF_T16_SAMF_MAXRREG", "0").strip()
    opts = ("-std=c++17", "--fmad=true", "-diag-suppress=177,550,20012") + (
        (f"--maxrregcount={maxr}",) if maxr and maxr != "0" else ()
    )
    deep_src, sdeep, wpw_d = build_samf_compact_f32_source(
        _KDIR / "samf_deep_ccpp.cuh", _KDIR / "samf_deep_ccpp.json", km, nn, ntr, deep=True
    )
    shal_src, sshal, wpw_s = build_samf_compact_f32_source(
        _KDIR / "samf_shal_ccpp.cuh", _KDIR / "samf_shal_ccpp.json", km, nn, ntr, deep=False
    )
    h_opts = ("-std=c++17", "--fmad=true")
    mhelp = cp.RawModule(code=_SAMF_COMPACT_HELPERS_SRC, options=h_opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_samf_t16_modules:helpers", source=_SAMF_COMPACT_HELPERS_SRC, options=h_opts, module=mhelp)
    mdeep = cp.RawModule(code=deep_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_samf_t16_modules:deep", source=deep_src, options=opts, module=mdeep)
    mshal = cp.RawModule(code=shal_src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_samf_t16_modules:shal", source=shal_src, options=opts, module=mshal)
    mpost = _samf_post_f32_module()
    return mdeep, sdeep, wpw_d, mshal, sshal, wpw_s, mhelp, mpost


def init_samf_t16(host_obj, tile: int | None = None) -> None:
    """Configure SamfGfsF32 instance in-place for fast pure-FP32 2-stage compaction."""
    import cupy as cp
    from woof.core import samf_ccpp as sc

    host_obj._t16_active = True
    mdeep, sdeep, wpw_d, mshal, sshal, wpw_s, mhelp, mpost = _samf_t16_modules(
        host_obj.km, host_obj.tr.nn, len(host_obj.tr.transported)
    )
    host_obj.mdeep = mdeep
    host_obj.sdeep = sdeep
    host_obj.mshal = mshal
    host_obj.sshal = sshal
    host_obj.mpost = mpost
    host_obj._t16_mhelp = mhelp
    host_obj.kdeep = mdeep.get_function(sdeep["kernel"])
    host_obj.kshal = mshal.get_function(sshal["kernel"])
    host_obj.kpost = mpost.get_function("samf_cnv_post")
    host_obj.kpostc = mpost.get_function("samf_cnv_post_col")
    host_obj.kcnvc90 = mpost.get_function("samf_cnvc90")
    host_obj._t16_kdeep_compact = mdeep.get_function(sdeep["kernel"] + "_compact")
    host_obj._t16_kshal_compact = mshal.get_function(sshal["kernel"] + "_compact")
    host_obj._t16_kreset = mhelp.get_function("samf_reset_count_i32")
    host_obj._t16_kzero_deep = mhelp.get_function("samf_deep_zero_outputs_f32")
    host_obj._t16_kzero_shal = mhelp.get_function("samf_shal_zero_outputs_f32")
    host_obj._t16_kscreen_deep = mhelp.get_function("samf_deep_prescreen_f32")
    host_obj._t16_kscreen_shal = mhelp.get_function("samf_shal_prescreen_f32")

    host_obj._wpw_deep = int(wpw_d)
    host_obj._wpw_shal = int(wpw_s)
    host_obj._wpw = max(int(wpw_d), int(wpw_s))
    ncol_r = ((host_obj.ncol + 31) // 32) * 32
    cap_bytes = getattr(host_obj._arena, "cap_bytes", None)
    if tile is not None:
        want = ((int(tile) + 31) // 32) * 32
    else:
        env_tile = os.environ.get("WOOF_SAMF_TILE", "").strip()
        if env_tile:
            want = ((int(env_tile) + 31) // 32) * 32
        else:
            budget = host_obj._arena.budget_bytes()
            fit_warps = max(1, budget // host_obj._wpw)
            if cap_bytes is not None and cap_bytes > 0:
                max_warps = fit_warps
            else:
                max_warps = max(512, fit_warps)
            want = min(ncol_r, max_warps * 32)
    if cap_bytes is not None and cap_bytes > 0:
        cap_warps = max(1, cap_bytes // host_obj._wpw)
        want = min(want, cap_warps * 32)
    host_obj.nt = max(32, min(ncol_r, want))
    host_obj._ws_bytes = (host_obj.nt // 32) * host_obj._wpw
    # Prescreen worker count: tiny 11*km*4B/lane fits in the SAME _ws_bytes!
    ps_wpw = 11 * host_obj.km * 4 * 32
    host_obj._t16_ps_nthr = max(32, min(ncol_r, (host_obj._ws_bytes // ps_wpw) * 32))
    host_obj._arena.ensure(host_obj._ws_bytes)
    host_obj.fpvs = cp.ascontiguousarray(cp.asarray(sc.fpvs_table(), dtype=cp.float32))
    # Persistent CUDA-Graph-safe compaction buffers (allocated once outside capture!)
    host_obj._t16_active_idx = cp.empty(host_obj.ncol, dtype=cp.int32)
    host_obj._t16_nactive = cp.zeros(1, dtype=cp.int32)
    host_obj._t16_arg_cache = {}


def _samf_can_compact_from_scal(
    scal: dict, deep: bool, *, km: int | None = None, extents: dict | None = None
) -> bool:
    """Decide compaction eligibility from the exact launch scalar dict & extents (zero divergence vs kernel args)."""
    if (
        bool(scal.get("progomega", False))
        or bool(scal.get("progsigma", False))
        or bool(scal.get("do_ca", False))
        or bool(scal.get("do_mynnedmf", False))
    ):
        return False
    if deep and bool(scal.get("hwrf_samfdeep", False)):
        return False
    if (not deep) and bool(scal.get("hwrf_samfshal", False)):
        return False
    if int(scal.get("mp_phys", 0)) == int(scal.get("mp_phys_mg", 10)):
        return False
    if km is not None and extents is not None:
        # Prezero assumes vertical extent == km on cleared 2-D/3-D tendency outputs; fall back to dense if padded
        for k_ext in ("ten_t", "ten_u", "ten_v", "ten_q", "dqtr"):
            ext_v = extents.get(k_ext)
            if ext_v is not None and len(ext_v) >= 2 and ext_v[1] is not None and int(ext_v[1]) != int(km):
                return False
    return True


def _samf_can_compact(host_obj, deep: bool) -> bool:
    s = host_obj.s
    tr = host_obj.tr
    return _samf_can_compact_from_scal(
        {
            "progomega": s.progomega,
            "progsigma": s.progsigma,
            "do_ca": s.do_ca,
            "do_mynnedmf": s.do_mynnedmf,
            "hwrf_samfdeep": s.hwrf_samfdeep,
            "hwrf_samfshal": s.hwrf_samfshal,
            "mp_phys": int(tr.imp_physics),
            "mp_phys_mg": 10,
        },
        deep=deep,
    )


def launch_samf_t16(
    host_obj, *, deep: bool, arrays: dict, scal: dict | None = None, extents: dict,
    delt: float | None = None, first_time_step: bool = False, restart: bool = False,
) -> None:
    """Launch fast pure-FP32 SAMF (2-stage active-column compaction when eligible, dense fallback otherwise).

    Caches only the static sidecar parameter schema keyed by ``id(side)`` and binds live ``scal``
    and ``extents`` on every launch so settings/extent changes can never serve stale values.
    """
    if scal is None:
        if delt is None:
            raise ValueError("launch_samf_t16 requires either scal or delt")
        scal = host_obj._scalars(deep, delt, first_time_step, restart)
    side = host_obj.sdeep if deep else host_obj.sshal
    schema = host_obj._t16_arg_cache.get(id(side))
    if schema is None:
        schema = []
        for p in side["params"]:
            n = p["name"]
            if p["array"]:
                schema.append(("arr", n, 0, None))
            elif "extent_of" in p:
                schema.append(("ext", p["extent_of"], int(p["dim"]) - 1, None))
            elif p["ctype"] == "double":
                schema.append(("scal", n, 0, np.float32))
            else:
                schema.append(("scal", n, 0, {"int": np.int32, "float": np.float32, "bool": np.bool_}[p["ctype"]]))
        host_obj._t16_arg_cache[id(side)] = schema
    km = host_obj.km
    args = []
    for kind, name, dim_idx, caster in schema:
        if kind == "arr":
            args.append(arrays[name])
        elif kind == "ext":
            args.append(np.int32(extents.get(name, [None, km, None])[dim_idx]))
        else:
            args.append(caster(scal[name]))
    ws = host_obj._arena.ensure(host_obj._ws_bytes)
    block = 128

    if not _samf_can_compact_from_scal(scal, deep, km=km, extents=extents):
        kern = host_obj.kdeep if deep else host_obj.kshal
        for col0 in range(0, host_obj.ncol, host_obj.nt):
            nt_this = min(host_obj.nt, ((host_obj.ncol - col0 + 31) // 32) * 32)
            kern(((nt_this + block - 1) // block,), (block,),
                 tuple(args) + (host_obj.fpvs, np.int32(host_obj.ncol), np.int32(col0), np.int32(host_obj.ncol),
                                np.int32(nt_this), ws))
        return

    ncol = host_obj.ncol
    plane = km * ncol
    ntrac_ext = int(extents.get("ten_q", (1, km, host_obj.tr.ntrac))[2])
    nn_ext = int(extents.get("dqtr", (1, km, host_obj.tr.nn))[2])
    # Stage 0: same-stream reset of active counter (graph-safe under exclusive stream/instance ownership)
    host_obj._t16_kreset((1,), (1,), (host_obj._t16_nactive,))
    # Stage 1A: coalesced output zero-init
    zblock = 256
    zgrid = ((plane + zblock - 1) // zblock,)
    if deep:
        host_obj._t16_kzero_deep(zgrid, (zblock,), (
            np.int32(ncol), np.int32(km), np.int32(ntrac_ext), np.int32(nn_ext),
            arrays["ten_t"], arrays["ten_u"], arrays["ten_v"], arrays["ten_q"], arrays["dqtr"],
            arrays["cnvw"], arrays["cnvc"], arrays["ud_mf"], arrays["dd_mf"], arrays["dt_mf"],
            arrays["rn"], arrays["kbot"], arrays["ktop"], arrays["cldwrk"], arrays["rainevap"],
        ))
        # Stage 1B: exact FP32 prescreen through deep line 1047 + warp-aggregated compaction
        ps_nthr = host_obj._t16_ps_nthr
        host_obj._t16_kscreen_deep(((ps_nthr + block - 1) // block,), (block,), (
            np.int32(ncol), np.int32(km), np.int32(ps_nthr),
            np.float32(scal["cliq"]), np.float32(scal["cp"]), np.float32(scal["cvap"]),
            np.float32(scal["eps"]), np.float32(scal["epsm1"]), np.float32(scal["grav"]),
            np.float32(scal["hvap"]), np.float32(scal["rv"]), np.float32(scal["t0c"]),
            arrays["prslp"], arrays["psp"], arrays["phil"], arrays["t1"], arrays["q1"],
            arrays["dot"], arrays["hpbl"], arrays["islimsk"], host_obj.fpvs,
            ws, host_obj._t16_active_idx, host_obj._t16_nactive,
        ))
        # Stage 2: persistent grid-stride compacted heavy deep kernel
        host_obj._t16_kdeep_compact(((host_obj.nt + block - 1) // block,), (block,),
            tuple(args) + (host_obj.fpvs, np.int32(ncol), np.int32(ncol), np.int32(host_obj.nt),
                           host_obj._t16_active_idx, host_obj._t16_nactive, ws))
    else:
        host_obj._t16_kzero_shal(zgrid, (zblock,), (
            np.int32(ncol), np.int32(km), np.int32(ntrac_ext), np.int32(nn_ext),
            arrays["kcnv"],
            arrays["ten_t"], arrays["ten_u"], arrays["ten_v"], arrays["ten_q"], arrays["dqtr"],
            arrays["cnvw"], arrays["cnvc"], arrays["ud_mf"], arrays["dt_mf"],
            arrays["rn"], arrays["kbot"], arrays["ktop"],
        ))
        ps_nthr = host_obj._t16_ps_nthr
        host_obj._t16_kscreen_shal(((ps_nthr + block - 1) // block,), (block,), (
            np.int32(ncol), np.int32(km), np.int32(ps_nthr),
            np.float32(scal["cliq"]), np.float32(scal["cp"]), np.float32(scal["cvap"]),
            np.float32(scal["eps"]), np.float32(scal["epsm1"]), np.float32(scal["grav"]),
            np.float32(scal["hvap"]), np.float32(scal["rv"]), np.float32(scal["t0c"]),
            arrays["prslp"], arrays["psp"], arrays["phil"], arrays["t1"], arrays["q1"],
            arrays["dot"], arrays["hpbl"], arrays["islimsk"], arrays["kcnv"], host_obj.fpvs,
            ws, host_obj._t16_active_idx, host_obj._t16_nactive,
        ))
        host_obj._t16_kshal_compact(((host_obj.nt + block - 1) // block,), (block,),
            tuple(args) + (host_obj.fpvs, np.int32(ncol), np.int32(ncol), np.int32(host_obj.nt),
                           host_obj._t16_active_idx, host_obj._t16_nactive, ws))


# ===================================================================================================
# 3. UGWP v1 (gfs_drag_suite_psl) Static Orography-Only Compaction + Warp-Tiled Scratch (BIT-EXACT)
# ===================================================================================================

_UGWP_PSL_HELPER_SRC = r"""
extern "C" __global__ void gfs_ugwp_reset_i32(int* __restrict__ d_cnt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_cnt = 0;
}

extern "C" __global__ void gfs_ugwp_build_oro_list_f32(
    int nc, float cst_pi, float alpha_fd,
    int do_ls_bl, int do_ss, int do_tofd,
    const float* __restrict__ var, const float* __restrict__ varss, const float* __restrict__ dx,
    int* __restrict__ oro_idx, int* __restrict__ d_n_oro,
    unsigned char* __restrict__ ls_active_mask, unsigned char* __restrict__ active_mask)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const float dxmin_ls = 3000.0f, dxmax_ls = 13000.0f;
    bool active = false;
    if (tid < nc) {
        const float dxc = dx[tid];
        float ls_taper;
        if (dxc >= dxmax_ls) {
            ls_taper = 1.0f;
        } else if (dxc <= dxmin_ls) {
            ls_taper = 0.0f;
        } else {
            ls_taper = 0.5f * (sinf(cst_pi * (dxc - 0.5f * (dxmax_ls + dxmin_ls)) / (dxmax_ls - dxmin_ls)) + 1.0f);
        }
        const bool L = (do_ls_bl != 0) && (ls_taper > 1.0e-2f);
        const bool S = (do_ss != 0);
        const bool F = (do_tofd != 0);
        ls_active_mask[tid] = L ? (unsigned char)1u : (unsigned char)0u;
        const float v = var[tid];
        const float vs = varss[tid];
        const bool fin_ok = isfinite(dxc) && isfinite(v) && isfinite(vs);
        const bool skip = fin_ok
                       && ((!L) || (v <= 0.0f))
                       && ((!S) || (vs == 0.0f))
                       && ((!F) || (vs == 0.0f) || (alpha_fd == 0.0f));
        active = !skip;
        active_mask[tid] = active ? (unsigned char)1u : (unsigned char)0u;
    }
    const unsigned int mask = __ballot_sync(0xFFFFFFFFu, active);
    if (mask != 0u) {
        const int leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(d_n_oro, __popc(mask));
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (active) {
            const int off = __popc(mask & ((1u << lane) - 1u));
            oro_idx[base + off] = tid;
        }
    }
}

// Per-invocation skipped-column pool output initializer + runtime singular-state guard:
//   * Writes exact IEEE signed-zero stress (L ? -0.0f : +0.0f) and rdxzb = +0.0f every step.
//   * Verifies skipped flat columns satisfy phil(1) > 0 and (when LS active) prsi(k) - prsi(k+1) > 0;
//     any singular flat column is routed to fallback_idx for exact dense PSL evaluation so even
//     0*powf(0,-1.2f) or 0/0 NaN behavior matches dense gfs_drag_suite_psl bit-for-bit!
//   * Tracks dirty_oro_mask so any previously-singular column returning to normal cleanly re-zeros
//     private _du_oro/_dv_oro/_dt_oro with 1-byte overhead on regular steps.
// Launched on warp-aligned nc_r so all 32 lanes converge at __ballot_sync!
extern "C" __global__ void gfs_ugwp_psl_init_pool_out_f32(
    int nc, int L,
    const unsigned char* __restrict__ ls_active_mask,
    const unsigned char* __restrict__ active_mask,
    unsigned char* __restrict__ dirty_oro_mask,
    const float* __restrict__ phil,
    const float* __restrict__ prsi,
    float* __restrict__ du_oro, float* __restrict__ dv_oro, float* __restrict__ dt_oro,
    float* __restrict__ dusfc, float* __restrict__ dvsfc, float* __restrict__ rdxzb,
    int* __restrict__ fallback_idx, int* __restrict__ d_n_fallback)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = c & 31;
    bool need_fallback = false;
    if (c < nc) {
        const unsigned char ls_on = ls_active_mask[c];
        const float z_sfc = ls_on ? -0.0f : 0.0f;
        dusfc[c] = z_sfc;
        dvsfc[c] = z_sfc;
        rdxzb[c] = 0.0f;
        if (active_mask[c] == 0u) {
            bool sing = false;
            for (int k = 0; k < L; ++k) {
                const float ph = phil[(size_t)k * nc + c];
                if (!isfinite(ph) || (ph <= 0.0f)) {
                    sing = true;
                    break;
                }
                if (ls_on != 0u) {
                    const float dp = prsi[(size_t)k * nc + c] - prsi[(size_t)(k + 1) * nc + c];
                    if (!(dp > 0.0f) || !isfinite(dp)) {
                        sing = true;
                        break;
                    }
                }
            }
            if (sing) {
                dirty_oro_mask[c] = (unsigned char)1u;
                need_fallback = true;
            } else if (dirty_oro_mask[c] != 0u) {
                for (int k = 0; k < L; ++k) {
                    const size_t idx = (size_t)k * nc + c;
                    du_oro[idx] = 0.0f;
                    dv_oro[idx] = 0.0f;
                    dt_oro[idx] = 0.0f;
                }
                dirty_oro_mask[c] = (unsigned char)0u;
            }
        }
    }
    const unsigned int mask = __ballot_sync(0xFFFFFFFFu, need_fallback);
    if (mask != 0u) {
        const int leader = __ffs(mask) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(d_n_fallback, __popc(mask));
        base = __shfl_sync(0xFFFFFFFFu, base, leader);
        if (need_fallback) {
            const int off = __popc(mask & ((1u << lane) - 1u));
            fallback_idx[base + off] = c;
        }
    }
}
"""


def _ugwp_psl_compact_source() -> str:
    """Build compacted, warp-tiled FP32 gfs_drag_suite_psl_compact + static list helpers from frozen .cu."""
    from woof.core import ugwpv1_gsldrag as U

    src = U.module_source()
    # Extract prelude + gfs_drag_suite_psl up to the closing brace before NgwConst
    idx_ngw = src.index("struct NgwConst")
    psl_src = src[:idx_ngw]
    psl_src = psl_src.replace("round(", "roundf(")

    # Transform signature & loop into persistent compact kernel reading *d_n_oro on device
    psl_src = _must_replace(
        psl_src,
        "extern \"C\" __global__ void gfs_drag_suite_psl(",
        "extern \"C\" __global__ void gfs_drag_suite_psl_compact(\n    const int * __restrict__ oro_idx, const int * __restrict__ d_n_oro,",
        "psl_sig",
    )
    # Warp-coalesced L1-friendly scratch layout (stride 32 instead of stride nthr!)
    psl_src = _must_replace(
        psl_src,
        "#define SA(a, k) scr[((size_t)(a) * LP + (k)) * nthr + tid]",
        "const size_t psl_wbase = (size_t)(tid >> 5) * (7u * (size_t)LP) * 32u + (size_t)(tid & 31);\n"
        "#define SA(a, k) scr[psl_wbase + ((size_t)(a) * LP + (k)) * 32u]",
        "psl_warp_scratch",
    )
    psl_src = _must_replace(
        psl_src,
        "    for (int c = tid; c < nc; c += nthr) {",
        "    const int n_oro = *d_n_oro;\n"
        "    if (tid >= n_oro) return;\n"
        "    for (int j_oro = tid; j_oro < n_oro; j_oro += nthr) {\n"
        "        const int c = oro_idx[j_oro];",
        "psl_compact_loop",
    )
    # Harden inherited kbmax = k + 1 search so reaching elvmax + zlowtop at k == km never reads ZL(km+1) OOB
    psl_src = _must_replace(
        psl_src,
        "        {\n"
        "            bool flag = true;\n"
        "            for (int k = kts + 1; k <= km; ++k)\n"
        "                if (flag && ZL(k) >= elvmax[c] + zlowtop) { kbmax = k + 1; flag = false; }\n"
        "        }",
        "        {\n"
        "            bool flag = true;\n"
        "            for (int k = kts + 1; k <= km; ++k)\n"
        "                if (flag && ZL(k) >= elvmax[c] + zlowtop) { kbmax = k + 1; flag = false; }\n"
        "            if (kbmax > km) kbmax = km;\n"
        "        }",
        "psl_kbmax_clamp_km",
    )

    out_lines = []
    for line in psl_src.splitlines():
        st = line.lstrip()
        if st.startswith("#") or st.startswith("//"):
            out_lines.append(line)
        elif "//" in line:
            c_part, cm = line.split("//", 1)
            out_lines.append(_suffix_f32_lits(c_part) + "//" + cm)
        else:
            out_lines.append(_suffix_f32_lits(line))
    return "\n".join(out_lines) + "\n" + _UGWP_PSL_HELPER_SRC + "\n"


@cuda_cache(maxsize=None, ready=True)
def _ugwp_psl_t16_module():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module

    src = _ugwp_psl_compact_source()
    opts = ("-std=c++17", "--fmad=true", "-DREAL_T=float", "-DREAL_IS_DOUBLE=0")
    mod = cp.RawModule(code=src, options=opts, backend="nvrtc")
    record_module("gfs_v17:gfs_v17_pbl_conv_gwd_fast:_ugwp_psl_t16_module", source=src, options=opts, module=mod)
    return mod


def _ugwp_psl_signature(host_obj) -> tuple:
    st = host_obj.settings
    sc = host_obj.statics
    gm = host_obj.geometry
    return (
        int(sc["var"].data.ptr),
        int(sc["varss"].data.ptr),
        int(gm["dx"].data.ptr),
        float(st.alpha_fd),
        bool(st.do_gsl_drag_ls_bl),
        bool(st.do_gsl_drag_ss),
        bool(st.do_gsl_drag_tofd),
    )


def refresh_ugwp_psl_t16(host_obj) -> None:
    """Rebuild static orography compaction list on device and clear private 3-D oro buffers.

    Call after any in-place checkpoint restore that modifies static orography (``var/varss/dx``)
    or drag flags; ``launch_ugwp_psl_t16`` also triggers this automatically if array pointers or
    settings flags change.
    """
    from woof.core import ugwpv1_gsldrag as U

    host_obj._du_oro.fill(0.0)
    host_obj._dv_oro.fill(0.0)
    host_obj._dt_oro.fill(0.0)
    host_obj._t16_n_oro.fill(0)
    host_obj._t16_dirty_oro.fill(0)

    nc = host_obj.ncol
    st = host_obj.settings
    sc = host_obj.statics
    gm = host_obj.geometry
    pc = U.GFS_PHYSCONS
    block = 128
    nc_r = ((nc + 31) // 32) * 32
    host_obj._t16_kbuild_oro(((nc_r + block - 1) // block,), (block,), (
        np.int32(nc), np.float32(pc["pi"]), np.float32(st.alpha_fd),
        np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
        sc["var"], sc["varss"], gm["dx"],
        host_obj._t16_oro_idx, host_obj._t16_n_oro,
        host_obj._t16_ls_mask, host_obj._t16_active_mask,
    ))
    host_obj._t16_psl_sig = _ugwp_psl_signature(host_obj)


def init_ugwp_psl_t16(host_obj) -> None:
    """Build static orography compaction list on device (0 D2H copy) and zero private oro buffers.

    Runtime singular-state guard in ``gfs_ugwp_psl_init_pool_out_f32`` enforces bitwise parity
    even on singular flat columns (``phil(1) <= 0`` or ``prsi(k) <= prsi(k+1)``) by dynamically
    routing them to the exact dense PSL kernel on device (0 host sync, Graph-safe).
    """
    import cupy as cp

    host_obj._t16_psl_active = True
    mod = _ugwp_psl_t16_module()
    host_obj._t16_kreset_oro = mod.get_function("gfs_ugwp_reset_i32")
    host_obj._t16_kbuild_oro = mod.get_function("gfs_ugwp_build_oro_list_f32")
    host_obj._t16_kinit_pool = mod.get_function("gfs_ugwp_psl_init_pool_out_f32")
    host_obj._t16_kpsl_compact = mod.get_function("gfs_drag_suite_psl_compact")

    nthr_r = ((int(host_obj.nthr) + 31) // 32) * 32
    host_obj._t16_psl_ws_bytes = 7 * (int(host_obj.nlev) + 2) * nthr_r * 4
    host_obj._arena.ensure(max(int(host_obj._ws_bytes), host_obj._t16_psl_ws_bytes))

    nc = host_obj.ncol
    host_obj._t16_oro_idx = cp.empty(nc, dtype=cp.int32)
    host_obj._t16_n_oro = cp.zeros(1, dtype=cp.int32)
    host_obj._t16_ls_mask = cp.empty(nc, dtype=cp.uint8)
    host_obj._t16_active_mask = cp.empty(nc, dtype=cp.uint8)
    host_obj._t16_dirty_oro = cp.zeros(nc, dtype=cp.uint8)
    host_obj._t16_fallback_idx = cp.empty(nc, dtype=cp.int32)
    host_obj._t16_n_fallback = cp.zeros(1, dtype=cp.int32)
    refresh_ugwp_psl_t16(host_obj)


def launch_ugwp_psl_t16(
    host_obj, *,
    u, v, t, q, prsl, prslk, phil, prsi, kpbl, slmsk_f, br1, hpbl, vtype,
    dtp: float, dusfc, dvsfc, rdxzb, scratch,
) -> None:
    """Launch fast compacted GSL orographic drag (0 host sync, universal bitwise 0-diff).

    Graph-safe under stable arena/static bindings and exclusive stream ownership. Automatically
    refreshes static compaction membership if static array pointers or drag settings change, and
    routes any runtime-singular flat column (``phil(1) <= 0`` or ``delp <= 0``) through exact PSL.
    """
    from woof.core import ugwpv1_gsldrag as U

    if _ugwp_psl_signature(host_obj) != getattr(host_obj, "_t16_psl_sig", None):
        refresh_ugwp_psl_t16(host_obj)

    nc, L, nthr = host_obj.ncol, host_obj.nlev, host_obj.nthr
    pc = U.GFS_PHYSCONS
    st = host_obj.settings
    sc = host_obj.statics
    gm = host_obj.geometry
    null = np.uint64(0)

    # 0. Reset per-step singular fallback counter on same stream (0 host sync, Graph-safe)
    host_obj._t16_kreset_oro((1,), (1,), (host_obj._t16_n_fallback,))
    # 1. Exact IEEE signed-zero init for pool 1-D outputs + singular-flat detection (warp-aligned!)
    nc_r = ((nc + 31) // 32) * 32
    host_obj._t16_kinit_pool(((nc_r + 255) // 256,), (256,), (
        np.int32(nc), np.int32(L),
        host_obj._t16_ls_mask, host_obj._t16_active_mask, host_obj._t16_dirty_oro,
        phil, prsi,
        host_obj._du_oro, host_obj._dv_oro, host_obj._dt_oro,
        dusfc, dvsfc, rdxzb,
        host_obj._t16_fallback_idx, host_obj._t16_n_fallback,
    ))
    # 2. Compacted PSL kernel over static orography columns ONLY (warp-coalesced L1 scratch)
    ws_psl = host_obj._arena.ensure(max(int(host_obj._ws_bytes), int(host_obj._t16_psl_ws_bytes)))
    grid = ((nthr + 127) // 128,)
    common_tail = (
        np.int32(nc), np.int32(L), np.int32(nthr),
        u, v, t, q, prsl, prslk, phil, prsi,
        kpbl, sc["var"], sc["oc1"], sc["oa4"], sc["ol4"], sc["varss"], sc["oc1ss"], sc["oa4ss"], sc["ol4ss"],
        sc["elvmax"], slmsk_f, br1, hpbl, vtype, gm["dx"],
        np.float32(dtp), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
        np.float32(pc["fvirt"]), np.float32(pc["pi"]),
        np.float32(st.alpha_fd), np.float32(st.psl_gwd_dx_factor),
        np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
        host_obj._du_oro, host_obj._dv_oro, host_obj._dt_oro, dusfc, dvsfc, rdxzb,
        null, null, ws_psl,
    )
    host_obj._t16_kpsl_compact(grid, (128,), (host_obj._t16_oro_idx, host_obj._t16_n_oro) + common_tail)
    # 3. Runtime singular-flat fallback (exits in 1 instruction when *d_n_fallback == 0)
    host_obj._t16_kpsl_compact(grid, (128,), (host_obj._t16_fallback_idx, host_obj._t16_n_fallback) + common_tail)
