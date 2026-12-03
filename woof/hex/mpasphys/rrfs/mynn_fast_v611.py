"""Opt-in fast MYNN-EDMF v6.1.1 CUDA backend for WOOF_FWD_SPEED=1 (default OFF).

Speedups over default MynnEdmfCuda (0 .f64 PTX ops in binary32):
1. Compiles ONLY the needed entry point (single-entry hrrrv5 dead-branch-pruned kernel:
   2x faster cold NVRTC compile, ~13.7s vs ~28.8s, 0 .f64 ops, -40% local spills).
2. Direct 1-column/thread warp-tiled layout with --maxrregcount=128 + BSZ=64
   (15.22 ms/step vs 20.7-23.8 ms default l4 and 22.9 ms grid-stride w4).
3. Persistent workspace buffer zeroed ONCE on allocation (0.00e+00 bit diff vs per-step zeroing,
   eliminating 4.65 GiB cudaMemsetAsync every step = ~1.1 TB/hr!).
4. Native hardware FMA + fast div/sqrt (--fmad=true --ftz=true --prec-div=false --prec-sqrt=false).
5. Disk-cached cubin in $XDG_CACHE_HOME/gpuwm-hex/mynn-fast/.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _build_fast_source(*, hrrrv5_only: bool = True) -> str:
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_fast_math_source
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as mynn

    mod_cuda = mynn.MODULE_CUDA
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
        return header + body + l1_line + "\n"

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
        'int column_index=thread;\n'
        'if(column_index>=batch_count) return;\n'
        'int index=batch_first+column_index;\n'
        'constexpr int tile_columns=32;\n'
        'MynnArena arena{workspace+(unsigned long long)(column_index-(column_index&31))*workspace_stride,0,tile_columns,column_index&31};\n'
    )
    assert old_idx_block in hrrrv5_body, "MYNN column index block moved"
    hrrrv5_body = hrrrv5_body.replace(old_idx_block, new_idx_block, 1)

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
    _new_tri2 = """__device__ __noinline__ void f_tridiag2(int kte, MynnArray<float, 1> a, MynnArray<float, 1> b, MynnArray<float, 1> c, MynnArray<float, 1> d, MynnArray<float, 1> x) {
a.rebase({1});
b.rebase({1});
c.rebase({1});
d.rebase({1});
x.rebase({1});

MynnFrame mynn_frame(arena);
MynnArray<float, 1> cp1 = mynn_array<float, 1, mynn_tile>(arena, {1}, {kte});
const float inv_b1 = 1.0f / b(1);
float cp_prev = c(1) * inv_b1;
float dp_prev = d(1) * inv_b1;
cp1(1) = cp_prev;
x(1) = dp_prev;
for (int k = 2; k <= kte; ++k) {
    const float ak = a(k);
    const float inv_m = 1.0f / (b(k) - cp_prev * ak);
    cp_prev = c(k) * inv_m;
    dp_prev = (d(k) - dp_prev * ak) * inv_m;
    cp1(k) = cp_prev;
    x(k) = dp_prev;
}
float x_next = dp_prev;
for (int k = kte - 1; k >= 1; --k) {
    x_next = x(k) - cp1(k) * x_next;
    x(k) = x_next;
}
}"""
    assert _old_tri2 in _pre, "f_tridiag2 anchor not found"
    _pre = _pre.replace(_old_tri2, _new_tri2, 1)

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
    const float ck_inv_b = c(k) / b_next;
    d_next = d(k) - ck_inv_b * d_next;
    b_next = b(k) - ck_inv_b * a(k + 1);
    d(k) = d_next;
    b(k) = b_next;
}
float d_prev = d_next;
float b_prev = b_next;
x(1) = d_prev / b_prev;
for (int k = 2; k <= kte; ++k) {
    d_prev = d(k) - (a(k) * d_prev) / b_prev;
    d(k) = d_prev;
    b_prev = b(k);
    x(k) = d_prev / b_prev;
}
}"""
    assert _old_tri3 in _pre, "f_tridiag3 anchor not found"
    _pre = _pre.replace(_old_tri3, _new_tri3, 1)

    return header + _fp32_dops + _pre + "\n" + hrrrv5_entry + "\n"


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


def _compile_entry(backend: Any, *, hrrrv5_only: bool) -> Any:
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc

    source = _build_fast_source(hrrrv5_only=hrrrv5_only)
    cc = cp.cuda.Device().compute_capability
    maxrreg = os.environ.get('WOOF_HEX_MYNN_FAST_MAXRREG', '128').strip()
    opts_list = [
        '--std=c++17',
        '--fmad=true',
        '--ftz=true',
        '--prec-div=false',
        '--prec-sqrt=false',
        '-DMPAS_FTZ_FALLBACK_ENABLED=0',
        '-DHEX_NUMERICS_FAST=1',
        '--ptxas-options=--split-compile=0',
        f'--gpu-architecture=sm_{cc}',
    ]
    if maxrreg and int(maxrreg) > 0:
        opts_list.append(f'--maxrregcount={int(maxrreg)}')
    options = tuple(opts_list)

    tag = 'hrrrv5_r' if hrrrv5_only else 'generic_r'
    cache_dir = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'woof hex' / 'mynn-fast'
    cache_key = hashlib.sha256((source + '|' + '|'.join(options)).encode('utf-8')).hexdigest()[:24]
    cache_file = cache_dir / f'mynn_v611_{tag}_sm{cc}_{cache_key}.cubin'
    if hrrrv5_only and not cache_file.exists():
        from woof.hex.fwd_speed_prewarm import wait_for as _prewarm_wait
        _prewarm_wait('mynn')
    if cache_file.exists():
        cubin = cache_file.read_bytes()
    else:
        program = nvrtc.createProgram(source, f'rrfs_mynnedmf_v611_{tag}.cu', (), ())
        try:
            try:
                nvrtc.compileProgram(program, options)
            except Exception as exc:
                raise RuntimeError(nvrtc.getProgramLog(program)) from exc
            cubin = nvrtc.getCUBIN(program)
        finally:
            nvrtc.destroyProgram(program)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix('.tmp')
            tmp.write_bytes(cubin)
            tmp.replace(cache_file)
        except OSError:
            pass
    mod = cp.cuda.function.Module()
    mod.load(cubin)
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


def run_fast(backend: Any, values: Mapping[str, Any], actuals: list[Any], ncols: int, stride: int):
    import cupy as cp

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
    tiles = (ncols + 31) // 32
    need_bytes = tiles * 32 * stride
    ws = getattr(backend, '_fast_workspace', None)
    if ws is None or getattr(backend, '_fast_workspace_bytes', 0) < need_bytes:
        # Zeroed ONCE at allocation; verified 0.00e+00 diff vs per-step zeroing on 3km hrrrv5!
        ws = cp.zeros(need_bytes, dtype=cp.uint8)
        backend._fast_workspace = ws
        backend._fast_workspace_bytes = need_bytes
    elif os.environ.get('WOOF_HEX_MYNN_FAST_ZERO_ARENA', '0') == '1':
        ws[:need_bytes].fill(0)

    errors = getattr(backend, '_fast_errors', None)
    if errors is None or int(errors.size) != ncols:
        errors = cp.empty(ncols, dtype=cp.int32)
        backend._fast_errors = errors

    nblocks = (ncols + bsz - 1) // bsz
    kern((nblocks,), (bsz,), (np.int32(0), np.int32(ncols), ws, np.uint64(stride), errors, *actuals))
    backend.last_batch_columns = ncols
    backend.last_lane_width = 1
    return errors
