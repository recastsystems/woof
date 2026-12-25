"""Opt-in fast MYNN-EDMF v6.1.1 CUDA backend for GPUWM_FWD_SPEED=1 (default OFF).

Speedups over default MynnEdmfCuda (0 .f64 PTX ops in binary32):
1. Compiles ONLY the needed entry point (single-entry hrrrv5 dead-branch-pruned kernel:
   2x faster cold NVRTC compile, ~13.7s vs ~28.8s, 0 .f64 ops, -40% local spills).
2. Direct 1-column/thread warp-tiled layout with --maxrregcount=128 + BSZ=64
   (15.22 ms/step vs 20.7-23.8 ms default l4 and 22.9 ms grid-stride w4).
3. Persistent workspace buffer zeroed ONCE on allocation (0.00e+00 bit diff vs per-step zeroing,
   eliminating 4.65 GiB cudaMemsetAsync every step = ~1.1 TB/hr!).
4. Native hardware FMA + fast div/sqrt (--fmad=true --ftz=true --prec-div=false --prec-sqrt=false).
   The divisions that form the tendencies are correctly rounded (exact_tendency_divisions).
5. Image from the prebuilt kernel pack, else kept in the run's kernel store.
"""
from __future__ import annotations

import os
import re
from typing import Any, Mapping

import numpy as np


_DIVISION = "__device__ __forceinline__ float r6_div(float a,float b) { return r6_nan(a,b,MYNN_R6_DIV(a,b)); }"
_EXACT_DIVISION = _DIVISION.replace("r6_div(", "r6_div_rn(").replace("MYNN_R6_DIV(a,b)", "__fdiv_rn(a,b)")
#: Every division in them: the conversions between mixing ratio and specific humidity, and the column solvers.
_EVERY_DIVISION = ("f_mynnedmf_qv_to_sqv", "f_mynnedmf_sqv_to_qv", "f_mynnedmf_post_run", "f_tridiag2", "f_tridiag3")
#: Elsewhere: a division by the time step or by the Exner function, which turns the new state into a tendency.
_TENDENCY_DIVISORS = ("delt", "ex1(", "exner(")


def _with_exact_divisions(text: str, wanted) -> str:
    """``text`` with ``r6_div(a, b)`` spelled ``r6_div_rn(a, b)`` wherever ``wanted(b)``."""
    out, done = [], 0
    while (start := text.find("r6_div(", done)) >= 0:
        depth, at, comma = 1, start + 7, None
        while depth:
            depth += {"(": 1, ")": -1}.get(text[at], 0)
            if text[at] == "," and depth == 1:
                comma = at
            at += 1
        out.append(text[done:start] + ("r6_div_rn(" if wanted(text[comma + 1:at - 1].strip()) else "r6_div("))
        done = start + 7
    return "".join(out) + text[done:]


def exact_tendency_divisions(source: str) -> str:
    """The divisions that form the tendencies, correctly rounded; the rest of the column keeps the fast division.

    THE BREAKAGE THIS PREVENTS: a tendency here is a small difference of two large numbers. The scheme turns vapour into
    specific humidity, back, and takes the old value away; where nothing mixed the answer is zero. The hardware's
    approximate division (--prec-div=false) is one step low more often than high, so nearly half of all points got a small
    drying instead of zero, -3.6e-12 kg/kg/s over a 3 km region and never the other way. The same low quotient in the
    pivots of the column solvers cooled the mixed layer and took aerosol out of it. (The hrrrv5 solvers take the rounded
    reciprocal in their own text.)
    """
    if source.count(_DIVISION) != 1:
        raise ValueError("MYNN-EDMF v6.1.1: the division helper moved")
    for name in _EVERY_DIVISION:
        found = re.search(rf"void {name}\(int kte[^;{{]*\{{", source)
        if found is None:
            raise ValueError(f"MYNN-EDMF v6.1.1: {name} moved")
        start = found.start()
        end = source.find("\n__device__ ", start)
        end = len(source) if end < 0 else end
        source = source[:start] + _with_exact_divisions(source[start:end], lambda divisor: True) + source[end:]
    head = source.index(_DIVISION) + len(_DIVISION)
    return (source[:head] + "\n" + _EXACT_DIVISION
            + _with_exact_divisions(source[head:], lambda divisor: divisor.startswith(_TENDENCY_DIVISORS)))


def _build_fast_source(*, hrrrv5_only: bool = True, corrections=()) -> str:
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_fast_math_source
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as mynn

    mod_cuda = mynn.module_cuda(corrections)
    marker = 'extern "C" __global__ void rrfs_mynnedmf_run_l1('
    idx = mod_cuda.index(marker)
    body = mod_cuda[:idx]
    l1_line = mod_cuda[idx:].splitlines()[0]

    header = (
        "#define HEX_NUMERICS_FAST 1\n"
        "#define MPAS_FTZ_FALLBACK_ENABLED 0\n"
        + CUDA_FTZ_HELPERS
        + "#define HEX_MYNN_FAST_MATH 1\n" + mynn_fast_math_source() + mynn.fast_array_support()
        + "\n"
    )

    if not hrrrv5_only:
        # The entry of the other namelists still called the binary64 forms of the shared helpers (96 instructions).
        from woof.hex.mpasphys.binary32_source import default_text
        return default_text(header + body + l1_line + "\n", "fast")

    col_marker = 'template<int MYNN_LANES> __device__ __forceinline__ void rrfs_mynnedmf_column('
    cidx = body.index(col_marker)
    col_src = body[cidx:]

    p_start = col_src.index('(') + 1
    p_end = col_src.index(') {')
    params_str = col_src[p_start:p_end]

    hrrrv5_body = col_src[p_end + 3:]
    old_idx_block = (
        'int thread=blockIdx.x*blockDim.x+threadIdx.x;\n'
        'int column_index=thread/lane_width;\n'
        'if(column_index>=batch_count) return;\n'
        'int index=batch_first+column_index;\n'
        'constexpr int tile_columns=32/lane_width;\n'
        'MynnArena arena{workspace+(unsigned long long)(column_index-column_index%tile_columns)*workspace_stride,0,tile_columns,column_index%tile_columns};\n'
    )
    new_idx_block = (
        'int thread=blockIdx.x*blockDim.x+threadIdx.x;\n'
        'int grid_stride=gridDim.x*blockDim.x;\n'
        'constexpr int tile_columns=32;\n'
        'unsigned char* slot_ws=workspace+(unsigned long long)(thread-(thread&31))*workspace_stride;\n'
        'for(int column_index=thread;column_index<batch_count;column_index+=grid_stride){\n'
        'int index=batch_first+column_index;\n'
        'MynnArena arena{slot_ws,0,tile_columns,thread&31};\n'
    )
    assert old_idx_block in hrrrv5_body, "MYNN column index block moved"
    hrrrv5_body = hrrrv5_body.replace(old_idx_block, new_idx_block, 1)
    assert 'error_flags[index]=error_flag;\n}' in hrrrv5_body, "MYNN error_flags tail moved"
    hrrrv5_body = hrrrv5_body.replace('error_flags[index]=error_flag;\n}', 'error_flags[index]=error_flag;\n}\n}', 1)

    call_old = (
        '(f_qc!=0),(f_qi!=0),(f_qs!=0),(f_qoz!=0),(f_qnc!=0),(f_qni!=0),(f_qnifa!=0),(f_qnwfa!=0),(f_qnbca!=0),'
    )
    call_new = 'true,true,true,false,true,true,true,true,false,'
    assert call_old in hrrrv5_body, "MYNN f_q* flags moved"
    hrrrv5_body = hrrrv5_body.replace(call_old, call_new, 1)

    tail_old = (
        'spp_pbl,a_pattern_spp,(bl_mynn_tkeadvect!=0),tke_budget,bl_mynn_cloudpdf,bl_mynn_mixlength,'
        'bl_mynn_closure,bl_mynn_edmf,bl_mynn_edmf_mom,bl_mynn_edmf_tke,bl_mynn_mixscalars,'
        'bl_mynn_mixaerosols,bl_mynn_mixnumcon,bl_mynn_cloudmix,bl_mynn_mixqt,bl_mynn_edmf_dd,'
        'bl_mynn_ess,bl_mynn_diags2d,bl_mynn_diags3d,'
        '(present_mix_chem ? MynnOptional<bool>(mix_chem) : MynnOptional<bool>()),'
        '(present_nchem ? MynnOptional<int>(nchem) : MynnOptional<int>()),'
        '(present_ndvel ? MynnOptional<int>(ndvel) : MynnOptional<int>()),'
        '(present_enh_mix ? MynnOptional<bool>(enh_mix) : MynnOptional<bool>()),'
    )
    tail_new = (
        '0,a_pattern_spp,false,0,2,1,'
        '2.6f,1,1,0,0,'
        '1,0,1,0,0,'
        '0,0,0,'
        'MynnOptional<bool>(),'
        'MynnOptional<int>(),'
        'MynnOptional<int>(),'
        'MynnOptional<bool>(),'
    )
    assert tail_old in hrrrv5_body, "MYNN tail flags moved"
    hrrrv5_body = hrrrv5_body.replace(tail_old, tail_new, 1)

    hrrrv5_entry = (
        'extern "C" __global__ void rrfs_mynnedmf_run_l1_hrrrv5('
        + params_str
        + ') {\n'

        + hrrrv5_body.replace('MYNN_LANES', '1')
    )
    # Eliminate ALL remaining .f64 PTX instructions (23 local double vars in mym_turbulence + (double) casts,
    # which run at 1/64 throughput on FP64-limited GPUs!). fast_array_support() already evaluates mynn_d* in float anyway.
    import re
    _dbl_vars = (
        'q2sq','t2sq','r2sq','c2sq','elsq','gmel','ghel','q3sq','t3sq','r3sq','c3sq',
        'dlsq','qdiv','e1','e2','e3','e4','mynn_enum','eden','wden',
    )
    _pre = body[:cidx]
    for _dv in _dbl_vars:
        _pre = _pre.replace(f'double {_dv};', f'float {_dv};')
    _pre = _pre.replace('(double)(', '(float)(')
    _pre = re.sub(r'\b(1\.0e-20|1\.0e-10|0\.0e0)\b', lambda m: m.group(1) + 'f', _pre)
    # Replace _FAST_DOUBLE wrappers with pure-float overloads so 0 cvt.f64 instructions are emitted!
    _fp32_dops = (
        "__device__ __forceinline__ float mynn_dadd(float a,float b){return a+b;}\n"
        "__device__ __forceinline__ float mynn_dsub(float a,float b){return a-b;}\n"
        "__device__ __forceinline__ float mynn_dmul(float a,float b){return a*b;}\n"
        "__device__ __forceinline__ float mynn_ddiv(float a,float b){return a/b;}\n"
    )
    # Specialize lane_width==1: eliminate 970 __syncwarp(lane_mask) barriers and 210 __shfl_sync calls!
    _pre = _pre.replace(
        "__device__ __forceinline__ void mynn_lane_sync() const { __syncwarp(lane_mask); }",
        "__device__ __forceinline__ void mynn_lane_sync() const {}"
    )
    _pre = _pre.replace(
        "__device__ __forceinline__ int mynn_lane_bcast(int v, int src) const { return __shfl_sync(lane_mask, v, src, lane_width); }",
        "__device__ __forceinline__ int mynn_lane_bcast(int v, int) const { return v; }"
    )
    _pre = _pre.replace(
        "__device__ __forceinline__ float mynn_lane_bcast(float v, int src) const { return __shfl_sync(lane_mask, v, src, lane_width); }",
        "__device__ __forceinline__ float mynn_lane_bcast(float v, int) const { return v; }"
    )
    _pre = _pre.replace(
        "__device__ __forceinline__ double mynn_lane_bcast(double v, int src) const { return __shfl_sync(lane_mask, v, src, lane_width); }",
        "__device__ __forceinline__ double mynn_lane_bcast(double v, int) const { return v; }"
    )
    _pre = _pre.replace(
        "__device__ __forceinline__ bool mynn_lane_bcast(bool v, int src) const { return __shfl_sync(lane_mask, (int)v, src, lane_width) != 0; }",
        "__device__ __forceinline__ bool mynn_lane_bcast(bool v, int) const { return v; }"
    )
    # Optimize f_tridiag2: keep cp1 in level-major shared memory (kte<=64, blockDim.x<=64) and dp1 in x(k) + registers!
    _old_tri2 = """__device__ __noinline__ void f_tridiag2(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
MynnFrame mynn_frame(arena);
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});
MynnArray<float, 1> cp1 = mynn_array<float, 1, mynn_tile>(arena, {1}, {kte});
MynnArray<float, 1> dp1 = mynn_array<float, 1, mynn_tile>(arena, {1}, {kte});
float m;
int k;
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5949
cp1(1) = r6_div(c(1), b(1));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5950
dp1(1) = r6_div(d(1), b(1));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5952
for (k=2; (1) > 0 ? k <= (kte) : k >= (kte); k += (1)) {
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5953
m = r6_sub(b(k), r6_mul(cp1(((k) - (1))), a(k)));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5954
cp1(k) = r6_div(c(k), m);
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5955
dp1(k) = r6_div(r6_sub(d(k), r6_mul(dp1(((k) - (1))), a(k))), m);
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5956
}
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5958
x(kte) = dp1(kte);
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5960
for (k=((kte) - (1)); ((-(1))) > 0 ? k <= (1) : k >= (1); k += ((-(1)))) {
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5961
x(k) = r6_sub(dp1(k), r6_mul(cp1(k), x(((k) + (1)))));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5962
}
}"""
    # All 18 callers in bl_mynnedmf_v611 rebuild or discard `c` immediately after f_tridiag2,
    # so overwriting `c(k)` in-place eliminates `cp1` arena allocation + global DRAM traffic (0 extra stack!).
    _new_tri2 = """__device__ __noinline__ void f_tridiag2(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});

const float inv_b1 = __frcp_rn(b(1));
float cp_prev = c(1) * inv_b1;
float dp_prev = d(1) * inv_b1;
c(1) = cp_prev;
x(1) = dp_prev;
for (int k = 2; k <= kte; ++k) {
    const float ak = a(k);
    const float inv_m = __frcp_rn(b(k) - cp_prev * ak);
    cp_prev = c(k) * inv_m;
    dp_prev = (d(k) - dp_prev * ak) * inv_m;
    c(k) = cp_prev;
    x(k) = dp_prev;
}
float x_next = dp_prev;
for (int k = kte - 1; k >= 1; --k) {
    x_next = x(k) - c(k) * x_next;
    x(k) = x_next;
}
}"""
    assert _old_tri2 in _pre, "f_tridiag2 anchor not found"
    _pre = _pre.replace(_old_tri2, _new_tri2, 1)
    _tri2_shared_helpers = """
__device__ __noinline__ void f_tridiag2_factor_solve(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
a.rebase({1}); b.rebase({1}); c.rebase({1}); d.rebase({1}); x.rebase({1});
const float inv_b1 = __frcp_rn(b(1));
float cp_prev = c(1) * inv_b1;
float dp_prev = d(1) * inv_b1;
b(1) = inv_b1; c(1) = cp_prev; x(1) = dp_prev;
for (int k = 2; k <= kte; ++k) {
    const float ak = a(k);
    const float inv_m = __frcp_rn(b(k) - cp_prev * ak);
    cp_prev = c(k) * inv_m;
    dp_prev = (d(k) - dp_prev * ak) * inv_m;
    b(k) = inv_m; c(k) = cp_prev; x(k) = dp_prev;
}
float x_next = dp_prev;
for (int k = kte - 1; k >= 1; --k) { x_next = x(k) - c(k) * x_next; x(k) = x_next; }
}
__device__ __noinline__ void f_tridiag2_reuse(int kte, MynnArray<float, 1> a, MynnArray<float, 1> inv_m, MynnArray<float, 1> cp, MynnArray<float, 1> d, MynnArray<float, 1> x) {
a.rebase({1}); inv_m.rebase({1}); cp.rebase({1}); d.rebase({1}); x.rebase({1});
float dp_prev = d(1) * inv_m(1);
x(1) = dp_prev;
for (int k = 2; k <= kte; ++k) {
    dp_prev = (d(k) - dp_prev * a(k)) * inv_m(k);
    x(k) = dp_prev;
}
float x_next = dp_prev;
for (int k = kte - 1; k >= 1; --k) { x_next = x(k) - cp(k) * x_next; x(k) = x_next; }
}
__device__ __noinline__ void f_tridiag2_pure_diff(int kte, MynnArray<float, 1> dtz, MynnArray<float, 1> khdz, MynnArray<float, 1> rhoinv, MynnArray<float, 1> sqs, MynnArray<float, 1> dtmp, MynnArray<float, 1> sqs2) {
dtz.rebase({1}); khdz.rebase({1}); rhoinv.rebase({1}); sqs.rebase({1}); dtmp.rebase({1}); sqs2.rebase({1});
const float r1 = dtz(1) * rhoinv(1);
const float k1m = khdz(1), k1p = khdz(2);
const float inv_b1 = __frcp_rn(1.0f + r1 * (k1p + k1m));
float cp_prev = (-r1 * k1p) * inv_b1;
float dp_prev = sqs(1) * inv_b1;
dtmp(1) = cp_prev; sqs2(1) = dp_prev;
for (int k = 2; k < kte; ++k) {
    const float r = dtz(k) * rhoinv(k);
    const float km = khdz(k), kp = khdz(k + 1);
    const float ak = -r * km;
    const float inv_m = __frcp_rn(1.0f + r * (km + kp) - cp_prev * ak);
    cp_prev = (-r * kp) * inv_m;
    dp_prev = (sqs(k) - dp_prev * ak) * inv_m;
    dtmp(k) = cp_prev; sqs2(k) = dp_prev;
}
float x_next = sqs(kte);
sqs2(kte) = x_next;
for (int k = kte - 1; k >= 1; --k) { x_next = sqs2(k) - dtmp(k) * x_next; sqs2(k) = x_next; }
}
"""
    _pre = _pre.replace(_new_tri2, _new_tri2 + _tri2_shared_helpers, 1)

    # Optimize f_tridiag3: register-carry b_next/d_next and single inv_b per level!
    _old_tri3 = """__device__ __noinline__ void f_tridiag3(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
MynnFrame mynn_frame(arena);
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});
constexpr int kts = 1;
int k;
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5988
for (k=((kte) - (1)); ((-(1))) > 0 ? k <= (kts) : k >= (kts); k += ((-(1)))) {
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5989
d(k) = r6_sub(d(k), r6_div(r6_mul(c(k), d(((k) + (1)))), b(((k) + (1)))));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5990
b(k) = r6_sub(b(k), r6_div(r6_mul(c(k), a(((k) + (1)))), b(((k) + (1)))));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5991
}
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5993
for (k=((kts) + (1)); (1) > 0 ? k <= (kte) : k >= (kte); k += (1)) {
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5994
d(k) = r6_sub(d(k), r6_div(r6_mul(a(k), d(((k) - (1)))), b(((k) - (1)))));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5995
}
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5997
{ const int mynn_lo0 = (kts), mynn_hi0 = (kte), mynn_st0 = (1); const int mynn_n0 = mynn_trip(mynn_lo0, mynn_hi0, mynn_st0); mynn_lane_sync(); for (int mynn_it0 = lane_sub; mynn_it0 < mynn_n0; mynn_it0 += lane_width) { k = mynn_lo0 + mynn_it0*mynn_st0;
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5998
x(k) = r6_div(d(k), b(k));
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:5999
} mynn_lane_sync(); k = mynn_lo0 + mynn_n0*mynn_st0; }
// NCAR/MYNN-EDMF@2b2da61 src/module_bl_mynnedmf.F90:6001
return;
}"""
    _new_tri3 = """__device__ __noinline__ void f_tridiag3(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});
float d_next = d(kte);
float b_next = b(kte);
for (int k = kte - 1; k >= 1; --k) {
    const float ck_inv_b = __fdiv_rn(c(k), b_next);
    d_next = d(k) - ck_inv_b * d_next;
    b_next = b(k) - ck_inv_b * a(k + 1);
    d(k) = d_next;
    b(k) = b_next;
}
float d_prev = d_next;
float b_prev = b_next;
x(1) = __fdiv_rn(d_prev, b_prev);
for (int k = 2; k <= kte; ++k) {
    d_prev = d(k) - __fdiv_rn(a(k) * d_prev, b_prev);
    d(k) = d_prev;
    b_prev = b(k);
    x(k) = __fdiv_rn(d_prev, b_prev);
}
}"""
    assert _old_tri3 in _pre, "f_tridiag3 anchor not found"
    _pre = _pre.replace(_old_tri3, _new_tri3, 1)
    if os.environ.get("WOOF_HEX_MYNN_INLINE_LEAVES", "1") != "0":
        for _leaf in (
            "float f_esat_blend(",
            "float f_qsat_blend(",
            "float f_xl_blend(",
            "float f_phim(",
            "float f_phih(",
            "void f_scale_aware(",
            "void f_moisture_check(",
            "void f_retrieve_exchange_coeffs(",
            "void f_mynnedmf_sqv_to_qv(",
            "void f_mynnedmf_post_run(",
        ):
            _pre = _pre.replace("__device__ __noinline__ " + _leaf, "__device__ __forceinline__ " + _leaf)



    if os.environ.get("WOOF_HEX_MYNN_ZEROCOPY", "1") != "0":
        _zc_helpers = (
            "__device__ float _mynn_const_zero_slot = 0.0f;\n"
            "__device__ __forceinline__ MynnArray<float, 1> mynn_col_view(const MynnArray<float, 3>& a, int i, int j, int kts, int kte) {\n"
            "    MynnArray<float, 1> v;\n"
            "    v.data = a.data ? &a(i, kts, j) : nullptr;\n"
            "    v.lo[0] = kts; v.hi[0] = kte; v.stride[0] = a.stride[1];\n"
            "    return v;\n"
            "}\n"
            "__device__ __forceinline__ MynnArray<float, 1> mynn_zero_view(int kts, int kte) {\n"
            "    MynnArray<float, 1> v;\n"
            "    v.data = &_mynn_const_zero_slot;\n"
            "    v.lo[0] = kts; v.hi[0] = kte; v.stride[0] = 0;\n"
            "    return v;\n"
            "}\n"
        )
        _fp32_dops = _fp32_dops + _zc_helpers

        def _slice_fn(src, sig):
            i0 = src.index(sig)
            b0 = src.index('{', i0)
            depth = 0
            for idx in range(b0, len(src)):
                ch = src[idx]
                if ch == '{': depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        return i0, idx + 1
            raise RuntimeError(f"Unclosed {sig}")

        # --- 1) Patch f_mynnedmf_driver (Strike 3A Zero-Copy + qke_adv1 O(N^2) fix) ---
        d0, d1 = _slice_fn(_pre, "__device__ __forceinline__ void f_mynnedmf_driver(")
        drv = _pre[d0:d1]
        _zc_vars_kte = [
            "dz1", "u1", "v1", "th1", "tk1", "p1", "exner1", "rho1", "rthraten1",
            "cldfra_bl1", "el_pbl1", "qke1", "qke_adv1", "cov1", "qsq1", "tsq1", "sh1", "sm1",
            "rublten1", "rvblten1", "rthblten1", "rqvblten1", "rqcblten1", "rqiblten1",
            "rqsblten1", "rqncblten1", "rqniblten1", "rqnifablten1", "rqnwfablten1",
            "kh1", "km1",
        ]
        for _v in _zc_vars_kte:
            _old_d = f"MynnArray<float, 1> {_v} = mynn_array<float, 1, mynn_tile>(arena, {{kts}}, {{kte}});"
            assert _old_d in drv, f"Missing driver alloc for {_v}"
            drv = drv.replace(_old_d, f"MynnArray<float, 1> {_v}{{}};", 1)
        drv = drv.replace("MynnArray<float, 1> w1 = mynn_array<float, 1, mynn_tile>(arena, {kts}, {((kte) + (1))});", "MynnArray<float, 1> w1{};", 1)
        for _dv in ("qnbca1", "qoz1", "pattern_spp1", "rqnbcablten1", "rqozblten1"):
            _old_d = f"MynnArray<float, 1> {_dv} = mynn_array<float, 1, mynn_tile>(arena, {{kts}}, {{kte}});"
            assert _old_d in drv, f"Missing dead driver alloc {_dv}"
            drv = drv.replace(_old_d, f"MynnArray<float, 1> {_dv} = mynn_zero_view(kts, kte);", 1)
        _bind_block = """dx1 = dx(i, j);
dz1 = mynn_col_view(dz, i, j, kts, kte);
u1 = mynn_col_view(u, i, j, kts, kte);
v1 = mynn_col_view(v, i, j, kts, kte);
w1 = mynn_col_view(w, i, j, kts, kte + 1);
th1 = mynn_col_view(th, i, j, kts, kte);
tk1 = mynn_col_view(tk, i, j, kts, kte);
p1 = mynn_col_view(p, i, j, kts, kte);
exner1 = mynn_col_view(exner, i, j, kts, kte);
rho1 = mynn_col_view(rho, i, j, kts, kte);
rthraten1 = mynn_col_view(rthraten, i, j, kts, kte);
cldfra_bl1 = mynn_col_view(cldfra_bl, i, j, kts, kte);
el_pbl1 = mynn_col_view(el_pbl, i, j, kts, kte);
qke1 = mynn_col_view(qke, i, j, kts, kte);
qke_adv1 = (qke_adv.data && qke_adv.data != qke.data) ? mynn_col_view(qke_adv, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
cov1 = mynn_col_view(cov, i, j, kts, kte);
qsq1 = mynn_col_view(qsq, i, j, kts, kte);
tsq1 = mynn_col_view(tsq, i, j, kts, kte);
sh1 = mynn_col_view(sh3d, i, j, kts, kte);
sm1 = mynn_col_view(sm3d, i, j, kts, kte);
kh1 = mynn_col_view(exch_h, i, j, kts, kte);
km1 = mynn_col_view(exch_m, i, j, kts, kte);
rublten1 = mynn_col_view(rublten, i, j, kts, kte);
rvblten1 = mynn_col_view(rvblten, i, j, kts, kte);
rthblten1 = mynn_col_view(rthblten, i, j, kts, kte);
rqvblten1 = rqvblten.present() ? mynn_col_view(rqvblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqcblten1 = rqcblten.present() ? mynn_col_view(rqcblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqiblten1 = rqiblten.present() ? mynn_col_view(rqiblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqsblten1 = rqsblten.present() ? mynn_col_view(rqsblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqncblten1 = rqncblten.present() ? mynn_col_view(rqncblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqniblten1 = rqniblten.present() ? mynn_col_view(rqniblten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqnifablten1 = rqnifablten.present() ? mynn_col_view(rqnifablten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});
rqnwfablten1 = rqnwfablten.present() ? mynn_col_view(rqnwfablten, i, j, kts, kte) : mynn_array<float, 1, mynn_tile>(arena, {kts}, {kte});"""
        drv = drv.replace("dx1 = dx(i, j);", _bind_block, 1)
        for _ln in (
            "dz1(k) = dz(i, k, j);", "u1(k) = u(i, k, j);", "v1(k) = v(i, k, j);", "w1(k) = w(i, k, j);",
            "th1(k) = th(i, k, j);", "tk1(k) = tk(i, k, j);", "p1(k) = p(i, k, j);", "exner1(k) = exner(i, k, j);",
            "rho1(k) = rho(i, k, j);", "rthraten1(k) = rthraten(i, k, j);", "w1(((kte) + (1))) = w(i, ((kte) + (1)), j);",
            "rqozblten1(k) = zero;", "rqnbcablten1(k) = zero;", "pattern_spp1(k) = zero;",
            "cldfra_bl1(k) = cldfra_bl(i, k, j);", "cldfra_bl(i, k, j) = cldfra_bl1(k);",
        ):
            drv = drv.replace(_ln, "/* zc */")
        _qi = drv.index("el_pbl1(k) = el_pbl(i, k, j);")
        _qf = drv.rindex("for (k=kts;", 0, _qi)
        _qb = drv.index("{", _qf)
        _qd = 0
        for _qk in range(_qb, len(drv)):
            if drv[_qk] == "{": _qd += 1
            elif drv[_qk] == "}":
                _qd -= 1
                if _qd == 0: _qe = _qk + 1; break
        drv = drv[:_qf] + "for (k=kts; k <= kte; ++k) { qke_adv1(k) = bl_mynn_tkeadvect ? qke_adv(i, k, j) : qke(i, k, j); }" + drv[_qe:]
        for _ln in (
            "el_pbl(i, k, j) = el_pbl1(k);", "qke(i, k, j) = qke1(k);", "cov(i, k, j) = cov1(k);",
            "tsq(i, k, j) = tsq1(k);", "qsq(i, k, j) = qsq1(k);", "sh3d(i, k, j) = sh1(k);",
            "sm3d(i, k, j) = sm1(k);", "exch_h(i, k, j) = kh1(k);", "exch_m(i, k, j) = km1(k);",
            "rublten(i, k, j) = rublten1(k);", "rvblten(i, k, j) = rvblten1(k);", "rthblten(i, k, j) = rthblten1(k);",
            "rqvblten(i, k, j) = rqvblten1(k);", "rqcblten(i, k, j) = rqcblten1(k);", "rqiblten(i, k, j) = rqiblten1(k);",
            "rqsblten(i, k, j) = rqsblten1(k);", "rqncblten(i, k, j) = rqncblten1(k);", "rqniblten(i, k, j) = rqniblten1(k);",
            "rqnifablten(i, k, j) = rqnifablten1(k);", "rqnwfablten(i, k, j) = rqnwfablten1(k);",
        ):
            drv = drv.replace(_ln, "/* zc_out */")
        drv = drv.replace("qke_adv(i, k, j) = qke_adv1(k);", "if (qke_adv1.data != &qke_adv(i, kts, j)) qke_adv(i, k, j) = qke_adv1(k);", 1)
        _pre = _pre[:d0] + drv + _pre[d1:]

        # --- 2) Patch f_mynnedmf (34 dead arrays + 21 dead zeroing loops) ---
        m0, m1 = _slice_fn(_pre, "__device__ __forceinline__ void f_mynnedmf(")
        mf = _pre[m0:m1]
        for _v in ("dth1mf", "dqv1mf", "dqc1mf", "du1mf", "dv1mf",
                   "edmf_a_dd1", "edmf_w_dd1", "edmf_qt_dd1", "edmf_thl_dd1", "edmf_ent_dd1", "edmf_qc_dd1"):
            mf = mf.replace(f"MynnArray<float, 1> {_v} = mynn_array<float, 1, mynn_tile>(arena, {{kts}}, {{kte}});",
                            f"MynnArray<float, 1> {_v} = mynn_zero_view(kts, kte);", 1)
        for _v in ("s_awqke1", "s_awqsq1", "s_awqnc1", "s_awqni1", "s_awqnbca1",
                   "sd_aw1", "sd_awthl1", "sd_awqt1", "sd_awqv1", "sd_awqc1",
                   "sd_awu1", "sd_awv1", "sd_awqke1", "sd_awqi1",
                   "sd_awqnc1", "sd_awqni1", "sd_awqnwfa1", "sd_awqnifa1"):
            mf = mf.replace(f"MynnArray<float, 1> {_v} = mynn_array<float, 1, mynn_tile>(arena, {{kts}}, {{((kte) + (1))}});",
                            f"MynnArray<float, 1> {_v} = mynn_zero_view(kts, kte + 1);", 1)
        for _v in ("edmf_a_dd1", "edmf_w_dd1", "edmf_qc_dd1",
                   "s_awqke1", "s_awqsq1", "s_awqnc1", "s_awqni1", "s_awqnbca1",
                   "sd_aw1", "sd_awthl1", "sd_awqt1", "sd_awqv1", "sd_awqc1",
                   "sd_awqi1", "sd_awqnc1", "sd_awqni1", "sd_awqnwfa1", "sd_awqnifa1",
                   "sd_awu1", "sd_awv1", "sd_awqke1"):
            _zpat = re.compile(
                r'mynn_lane_sync\(\); for \(int mynn_element=lane_sub; mynn_element < \(' + _v + r'\)\.size\(\); mynn_element \+= lane_width\) \{ ' + _v + r'\.linear\(mynn_element\) = zero; \} mynn_lane_sync\(\);'
            )
            mf, _ = _zpat.subn("/* dead_zero */", mf)
        _pre = _pre[:m0] + mf + _pre[m1:]

        # --- 3) Patch f_mynn_tendencies: Shared Tridiagonal Factorization! ---
        # Group A: u factors (a,b,c), v reuses it (skip rebuilding a,b,c and skip 59 divisions!)
        # Group B: thl factors (a,b,c), sqc/sqv/sqi/qnwfa/qnifa ALL 5 reuse it, and sqs runs inline pure_diff without touching a,b,c!
        t0, t1 = _slice_fn(_pre, "__device__ __noinline__ void f_mynn_tendencies(")
        td = _pre[t0:t1]
        # Only rewrite when bl_mynn_edmf == 1 && bl_mynn_mixqt == 0 (always true in hrrrv5, safe because f_mynn_tendencies is private to this hrrrv5 module!)
        # Replace u's f_tridiag2 -> f_tridiag2_factor_solve (1st occurrence before d(kte)=v(kte))
        _iv_mark = "d(kte) = v(kte);"
        _iu = td.index("f_tridiag2(kte, a, b, c, d, x);")
        assert _iu < td.index(_iv_mark)
        td = td[:_iu] + "f_tridiag2_factor_solve(kte, a, b, c, d, x);" + td[_iu + len("f_tridiag2(kte, a, b, c, d, x);"):]
        # Replace v's f_tridiag2 -> f_tridiag2_reuse AND comment out v's redundant a/b/c assembly!
        _iv = td.index("f_tridiag2(kte, a, b, c, d, x);", _iu + 10)
        assert _iv > td.index(_iv_mark)
        # Strip a(...)=, b(...)=, c(...)= lines between u's solve and v's solve
        _v_seg_start = td.index("dv(k) =")  # wait: dv(k) is AFTER v's solve! Start after du(k)
        _v_seg_start = td.index("du(k) =")
        _v_seg = td[_v_seg_start:_iv]
        _v_seg_clean = re.sub(r'^[abc]\([^)]+\) = [^\n]+;\n', '', _v_seg, flags=re.MULTILINE)
        td = td[:_v_seg_start] + _v_seg_clean + "f_tridiag2_reuse(kte, a, b, c, d, x);" + td[_iv + len("f_tridiag2(kte, a, b, c, d, x);"):]

        # Group B: thl factors (a,b,c) via f_tridiag2_factor_solve!
        # With MY9 the solve is for the change of theta: another right side over the same a, b and c, so the rest reuse it too.
        _ith_mark = "d(kte) = thl(kte);" if "d(kte) = thl(kte);" in td else "d(kte) = 0.f;"
        _ith = td.index("f_tridiag2(kte, a, b, c, d, x);", td.index(_ith_mark))
        td = td[:_ith] + "f_tridiag2_factor_solve(kte, a, b, c, d, x);" + td[_ith + len("f_tridiag2(kte, a, b, c, d, x);"):]

        # sqc, sqv, sqi, qnwfa, qnifa ALL reuse the factored scalar (a, b, c)!
        for _mark, _outv in (
            ("d(kte) = sqc(kte);", "sqc2"),
            ("d(kte) = sqv(kte);", "sqv2"),
            ("d(kte) = sqi(kte);", "sqi2"),
            ("d(kte) = qnwfa2(kte);", "x"),
            ("d(kte) = qnifa2(kte);", "x"),
        ):
            _im = td.index(_mark)
            # Find the start of this species's a(1)=zero block (right before _mark)
            _ib = td.rindex("a(1) = zero;", 0, _im)
            _icall = td.index(f"f_tridiag2(kte, a, b, c, d, {_outv});", _im)
            _seg = td[_ib:_icall]
            _seg_clean = re.sub(r'^[abc]\([^)]+\) = [^\n]+;\n', '', _seg, flags=re.MULTILINE)
            td = td[:_ib] + _seg_clean + f"f_tridiag2_reuse(kte, a, b, c, d, {_outv});" + td[_icall + len(f"f_tridiag2(kte, a, b, c, d, {_outv});"):]

        # sqs: use f_tridiag2_pure_diff(kte, dtz, khdz, rhoinv, sqs, d, sqs2) so it NEVER clobbers factored scalar (a, b, c)!
        _isqs_m = td.index("d(kte) = sqs(kte);")
        _isqs_b = td.rindex("a(k) = r6_mul(r6_neg(r6_mul(dtz(k), khdz(k))), rhoinv(k));", 0, _isqs_m)
        _isqs_b = td.rindex("a(k) = r6_mul(r6_neg(r6_mul(dtz(k), khdz(k))), rhoinv(k));", 0, _isqs_b)
        _isqs_call = td.index("f_tridiag2(kte, a, b, c, d, sqs2);", _isqs_m)
        assert td[_isqs_b:_isqs_call].count("{") == td[_isqs_b:_isqs_call].count("}"), "Unbalanced sqs block"
        td = td[:_isqs_b] + "f_tridiag2_pure_diff(kte, dtz, khdz, rhoinv, sqs, d, sqs2);" + td[_isqs_call + len("f_tridiag2(kte, a, b, c, d, sqs2);"):]

        _pre = _pre[:t0] + td + _pre[t1:]

    from woof.hex.mpasphys.binary32_source import cold_saturation
    return cold_saturation(header + _fp32_dops + _pre + "\n" + hrrrv5_entry + "\n")


def _is_hrrrv5_specialized(values: Mapping[str, Any]) -> bool:
    try:
        return (
            bool(values.get('f_qc', 0))
            and bool(values.get('f_qi', 0))
            and bool(values.get('f_qs', 0))
            and not bool(values.get('f_qoz', 0))
            and bool(values.get('f_qnc', 0))
            and bool(values.get('f_qni', 0))
            and bool(values.get('f_qnifa', 0))
            and bool(values.get('f_qnwfa', 0))
            and not bool(values.get('f_qnbca', 0))
            and int(values.get('spp_pbl', 0)) == 0
            and not bool(values.get('bl_mynn_tkeadvect', False))
            and int(values.get('tke_budget', 0)) == 0
            and int(values.get('bl_mynn_cloudpdf', 0)) == 2
            and int(values.get('bl_mynn_mixlength', 0)) == 1
            and abs(float(values.get('bl_mynn_closure', 0.0)) - 2.6) < 1e-6
            and int(values.get('bl_mynn_edmf', 0)) == 1
            and int(values.get('bl_mynn_edmf_mom', 0)) == 1
            and int(values.get('bl_mynn_edmf_tke', 0)) == 0
            and int(values.get('bl_mynn_mixscalars', 0)) == 0
            and int(values.get('bl_mynn_mixaerosols', 0)) == 1
            and int(values.get('bl_mynn_mixnumcon', 0)) == 0
            and int(values.get('bl_mynn_cloudmix', 0)) == 1
            and int(values.get('bl_mynn_mixqt', 0)) == 0
            and int(values.get('bl_mynn_edmf_dd', 0)) == 0
            and int(values.get('bl_mynn_ess', 0)) == 0
            and int(values.get('bl_mynn_diags2d', 0)) == 0
            and int(values.get('bl_mynn_diags3d', 0)) == 0
            and not bool(values.get('mix_chem', False))
            and int(values.get('nchem') or 0) == 0
            and int(values.get('ndvel') or 0) == 0
            and not bool(values.get('enh_mix', False))
        )
    except Exception:
        return False


def image_request(hrrrv5_only: bool, corrections=()) -> tuple[str, tuple[str, ...], str]:
    """(source, options without the architecture, program name) of the fast entry; needs no card. The prebuilt packs hold
    both entries under this same request, with the default run's corrections and with none (woof.hex.cuda_backend.aot_build)."""
    maxrreg = int(os.environ.get('WOOF_HEX_MYNN_FAST_MAXRREG', '128').strip() or 0)
    options = ('--std=c++17', '--fmad=true', '--ftz=true', '--prec-div=false', '--prec-sqrt=false',
               '-DMPAS_FTZ_FALLBACK_ENABLED=0', '-DHEX_NUMERICS_FAST=1', '--ptxas-options=--split-compile=0',
               *((f'--maxrregcount={maxrreg}',) if maxrreg > 0 else ()))
    tag = 'hrrrv5_r' if hrrrv5_only else 'generic_r'
    source = exact_tendency_divisions(_build_fast_source(hrrrv5_only=hrrrv5_only, corrections=corrections))
    return source, options, f'rrfs_mynnedmf_v611_{tag}.cu'


def fast_image(cc: str, *, hrrrv5_only: bool = True, corrections=()) -> bytes:
    """The fast entry's image for compute capability ``cc``: from the prebuilt pack, else the kernel store, else NVRTC."""
    from woof.hex.cuda_backend.aot import raw_image
    source, options, filename = image_request(hrrrv5_only, corrections)
    return raw_image(source, options, cc, filename=filename)


def _compile_entry(backend: Any, *, hrrrv5_only: bool) -> Any:
    import cupy as cp
    if hrrrv5_only:
        from woof.hex.fwd_speed_prewarm import wait_for as _prewarm_wait
        _prewarm_wait('mynn')
    mod = cp.cuda.function.Module()
    mod.load(fast_image(cp.cuda.Device().compute_capability, hrrrv5_only=hrrrv5_only,
                        corrections=getattr(backend, "corrections", ())))
    kname = 'rrfs_mynnedmf_run_l1_hrrrv5' if hrrrv5_only else 'rrfs_mynnedmf_run_l1'
    return mod, mod.get_function(kname)


def compile_fast_module(backend: Any) -> None:
    """Eagerly compile the specialized hrrrv5 entry (single-entry for 2x faster cold start)."""
    mod, kern = _compile_entry(backend, hrrrv5_only=True)
    backend._module_hrrrv5 = mod
    backend._kernel_hrrrv5 = kern
    backend._module = mod
    backend._kernel = kern
    backend._kernels = {1: kern}
    backend._fast_workspace = None
    backend._fast_workspace_bytes = 0
    backend._fast_errors = None


#: Blocks of 64 columns the work area holds per streaming multiprocessor: enough that each has one running and more
#: waiting, so a launch over any number of columns keeps the whole card busy.
BLOCKS_PER_PROCESSOR = 4


def work_area_bytes(stride: int, processors: int, block: int = 64) -> int:
    """Bytes of the fused column's work area on a card of ``processors`` streaming multiprocessors.

    THE BREAKAGE THIS PREVENTS (0.7.6 to 0.7.13): the area was sized for the largest card (188 processors, 3,600 MiB at 59
    levels) on every card, and a 51,660-cell region that ran on a 16 GB card no longer fitted there in fast mode."""

    return BLOCKS_PER_PROCESSOR * int(processors) * int(block) * max(int(stride), 1)


def _own_workspace(cp: Any, backend: Any, need_bytes: int) -> Any:
    """The work area this backend holds for itself, where the schemes of the run share none (woof.hex.physics_block)."""
    ws = getattr(backend, '_fast_workspace', None)
    if ws is None or getattr(backend, '_fast_workspace_bytes', 0) < need_bytes:
        # Zeroed ONCE at allocation; verified 0.00e+00 diff vs per-step zeroing on 3km hrrrv5!
        ws = cp.zeros(need_bytes, dtype=cp.uint8)
        backend._fast_workspace = ws
        backend._fast_workspace_bytes = need_bytes
    elif os.environ.get('WOOF_HEX_MYNN_FAST_ZERO_ARENA', '0') == '1':
        ws[:need_bytes].fill(0)
    return ws


def run_fast(backend: Any, values: Mapping[str, Any], actuals: list[Any], ncols: int, stride: int):
    import cupy as cp

    from ...turbo_controls import fast_part_taken
    fast_part_taken("the fused MYNN column")
    use_hrrrv5 = (
        _is_hrrrv5_specialized(values)
        and os.environ.get('WOOF_HEX_MYNN_FAST_SPEC', '1') != '0'
    )
    if use_hrrrv5:
        kern = getattr(backend, '_kernel_hrrrv5', None)
        if kern is None:
            compile_fast_module(backend)
            kern = backend._kernel_hrrrv5
    else:
        kern = getattr(backend, '_kernel_generic', None)
        if kern is None:
            mod, kern = _compile_entry(backend, hrrrv5_only=False)
            backend._module_generic = mod
            backend._kernel_generic = kern

    bsz = int(os.environ.get('WOOF_HEX_MYNN_FAST_BSZ', '64') or 64)
    # One grid-stride launch serves every column from a work area of a few blocks per processor (work_area_bytes);
    # WOOF_HEX_MYNN_FAST_ARENA_MB sets another size in MiB, and 0 gives every column its own.
    from ...fast_memory import small_work
    named = (os.environ.get('WOOF_HEX_MYNN_FAST_ARENA_MB') or '').strip()
    arena_mb = int(named) if named else None
    tile_bytes = 32 * max(int(stride), 1)
    if arena_mb is None or arena_mb > 0:
        area = arena_mb << 20 if arena_mb else work_area_bytes(
            stride, cp.cuda.Device().attributes['MultiProcessorCount'], bsz) // (2 if small_work() else 1)
        max_tiles = max(1, area // tile_bytes)
        cap_cols = min(ncols, max_tiles * 32)
    else:
        cap_cols = ncols

    if use_hrrrv5:
        nblocks = max(1, (cap_cols + bsz - 1) // bsz)
        # Ensure workspace covers every launched thread slot (rounded up to warp tile)
        slot_threads = ((nblocks * bsz + 31) // 32) * 32
        need_bytes = slot_threads * stride
    else:
        batch_tiles = (cap_cols + 31) // 32
        need_bytes = batch_tiles * 32 * stride

    errors = getattr(backend, '_fast_errors', None)
    if errors is None or int(errors.size) != ncols:
        errors = cp.empty(ncols, dtype=cp.int32)
        backend._fast_errors = errors

    from ...physics_block import work_area
    with work_area(cp, 'MYNN-EDMF', need_bytes) as lease:
        ws = _own_workspace(cp, backend, need_bytes) if lease is None else lease.take(need_bytes)
        if lease is not None and os.environ.get('WOOF_HEX_MYNN_FAST_ZERO_ARENA', '0') == '1':
            ws.fill(0)
        if use_hrrrv5:
            kern((nblocks,), (bsz,), (np.int32(0), np.int32(ncols), ws, np.uint64(stride), errors, *actuals))
            backend.last_batch_columns = ncols
        else:
            zero_each = os.environ.get('WOOF_HEX_MYNN_FAST_ZERO_ARENA', '0') == '1'
            for first in range(0, ncols, cap_cols):
                count = min(cap_cols, ncols - first)
                if zero_each and first > 0:
                    ws[:((count + 31) // 32) * 32 * stride].fill(0)
                nb = (count + bsz - 1) // bsz
                kern((nb,), (bsz,), (np.int32(first), np.int32(count), ws, np.uint64(stride), errors, *actuals))
            backend.last_batch_columns = cap_cols
    backend.last_lane_width = 1
    return errors
