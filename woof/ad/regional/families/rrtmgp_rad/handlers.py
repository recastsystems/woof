# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's RTE+RRTMGP radiation kernels (rrtmgp_gas.cu, rrtmgp_cloud.cu, rrtmgp_rte.cu) and solar geometry.
# Lineage of the forward code: port of RTE+RRTMGP (BSD 3-Clause); the notice ships with this package as licenses/LICENSE-RTE-RRTMGP-BSD-3-Clause.txt.
"""Reverse-Mode Adjoint & JVP Module for WOOF-ArWen Regional
(woof) Family 6: RTE+RRTMGP Radiation & Solar Geometry (16 Kernels).

Exports:
  HANDLERS: dict[str, Callable]
      func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
  JVP_HANDLERS: dict[str, Callable]
      func_name -> jvp_handler(meta_launch, pre_args, tangents_in) -> dict[int, cp.ndarray]

All reductions use deterministic gather-transpose in FP64 (ZERO atomicAdd).
"""
from __future__ import annotations

import contextvars
import functools
import pathlib
from typing import Any, Callable

import cupy as cp
import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
_MOD_CACHE: dict[str, cp.RawModule] = {}


def _get_mod(filename: str, defines: tuple[tuple[str, int], ...] = ()) -> cp.RawModule:
    key = f"{filename}:{defines}"
    if key not in _MOD_CACHE:
        src = (_HERE / filename).read_text(encoding="utf-8")
        opts = ["-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"]
        for k, v in defines:
            opts.append(f"-D{k}={int(v)}")
        mod = cp.RawModule(code=src, options=tuple(opts))
        mod.compile()
        from woof.certify.kernel_manifest import record_module
        record_module(f"woof.ad.regional:{key}", source=src, options=tuple(opts), module=mod)
        _MOD_CACHE[key] = mod
    return _MOD_CACHE[key]


def _rte_max_layers(nlay) -> int:
    """Layers the RTE adjoint's per-thread arrays are sized for: 128 (or more if a launch has more).

    Each thread keeps about thirty float64 arrays of this length in local memory, and the
    driver reserves local memory for every thread the card can hold at once, whatever the
    domain.  ``WOOF_AD_REGIONAL_RTE_LAYERS_EXACT=1`` sizes them by the launch's own layer
    count, which needs less of that reservation, but the module compiled that way does not
    give the same bytes (a 200 x 200 storm gradient differed in its last digits), so it is
    an option, not the default.
    """
    import os
    if os.environ.get("WOOF_AD_REGIONAL_RTE_LAYERS_EXACT", "0") == "1":
        return int(nlay)
    return max(128, int(nlay))


#: (grads_in of the adjoint handler running now, [(caller's gradient view, accumulator handed to a kernel)])
_GRADS: contextvars.ContextVar = contextvars.ContextVar("gpuwm_ad_rrtmgp_grads", default=None)


def _ptr_or_null(d: dict[int, cp.ndarray], idx: int, *, cast_f64: bool = False):
    """The array a kernel is handed for ``d[idx]``: the array itself when it is C-contiguous (and binary64 when
    ``cast_f64``), else a contiguous one.  THE BREAKAGE THIS PREVENTS: for a strided or binary32 gradient
    destination the kernel added into a temporary copy that nobody read, so the caller's gradient stayed as it
    was.  A gradient of the adjoint handler running now (see :func:`_with_gradient_writeback`) is handed a zeroed
    accumulator that is added back into the caller's view when the handler ends; any other array (an input) is
    handed a contiguous copy of its values."""
    arr = d.get(idx)
    if arr is None:
        return np.uint64(0)
    cast = cast_f64 and arr.dtype != cp.float64
    if not cast and arr.flags.c_contiguous:
        return arr
    ctx = _GRADS.get()
    if ctx is not None and d is ctx[0]:
        acc = cp.zeros(arr.shape, dtype=cp.float64 if cast_f64 else arr.dtype)
        ctx[1].append((arr, acc))
        return acc
    return cp.ascontiguousarray(arr, dtype=cp.float64) if cast else cp.ascontiguousarray(arr)


def _with_gradient_writeback(fn: Callable) -> Callable:
    """An adjoint handler whose strided or binary32 gradient destinations get their kernels' increments."""
    @functools.wraps(fn)
    def _bwd(meta_launch, pre_args, cotangents_out, grads_in):
        pending: list = []
        token = _GRADS.set((grads_in, pending))
        try:
            return fn(meta_launch, pre_args, cotangents_out, grads_in)
        finally:
            _GRADS.reset(token)
            for view, acc in pending:
                view += acc.astype(view.dtype, copy=False)
    return _bwd


def _same_memory(a, b) -> bool:
    return (isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray) and a.size > 0
            and a.data.ptr == b.data.ptr)


def _seeds(cotangents_out: dict, grads_in: dict, outs) -> dict:
    """The output seeds, each one that is the same memory as its own input gradient copied first (the kernels
    then add into that buffer while reading the seed)."""
    seeds = dict(cotangents_out)
    for oi in outs:
        c, g = cotangents_out.get(oi), grads_in.get(oi)
        if c is not None and g is not None and _same_memory(c, g):
            seeds[oi] = cp.array(c, dtype=cp.float64, copy=True)
    return seeds


def _flux_pass_through(cotangents_out: dict, grads_in: dict, outs, interior, gpt0: int, nlay: int) -> None:
    """What the flux outputs pass back to their own old values: everything on a later g-point tile (the forward
    adds into them), only the interior levels ``[:, 1:nlay]`` of ``interior`` on the first tile (the forward writes
    the rest).  THE BREAKAGE THIS PREVENTS: a gradient buffer that is the seed's own memory was skipped, so the
    words the forward overwrites kept their whole seed."""
    for oi in outs:
        c, g = cotangents_out.get(oi), grads_in.get(oi)
        if c is None or g is None:
            continue
        keep_inner = oi in interior and nlay > 1
        if _same_memory(c, g):
            if gpt0 > 0:
                continue
            if keep_inner:
                g[:, :1] = 0.0
                g[:, nlay:] = 0.0
            else:
                g[...] = 0.0
            continue
        c64 = c.astype(cp.float64, copy=False)
        if gpt0 > 0:
            g += c64
        elif keep_inner:
            g[:, 1:nlay] += c64[:, 1:nlay]


def _cot_f64(cotangents_out: dict[int, cp.ndarray], idx: int):
    arr = cotangents_out.get(idx)
    if arr is None:
        return None
    if arr.dtype != cp.float64 or not arr.flags.c_contiguous:
        return cp.ascontiguousarray(arr, dtype=cp.float64)
    return arr


def _add_grad(grads_in: dict[int, cp.ndarray], idx: int, contrib: cp.ndarray) -> None:
    if idx in grads_in and grads_in[idx] is not None:
        grads_in[idx] += contrib.astype(cp.float64, copy=False)


# ============================================================================
# 1. rrtmgp_validate_call (read-only validation bitset -> exact no-op)
# ============================================================================
def bwd_rrtmgp_validate_call(meta_launch, pre_args, cotangents_out, grads_in):
    return


def jvp_rrtmgp_validate_call(meta_launch, pre_args, tangents_in):
    return {}


# ============================================================================
# 2. rrtmgp_mcica_maxran (fixed binary subcolumn mask -> exact zero derivative)
# ============================================================================
def bwd_rrtmgp_mcica_maxran(meta_launch, pre_args, cotangents_out, grads_in):
    return


def jvp_rrtmgp_mcica_maxran(meta_launch, pre_args, tangents_in):
    return {}


# ============================================================================
# 3. rls_radconst (scalar-only time constants -> no ndarray inputs)
# ============================================================================
def bwd_rls_radconst(meta_launch, pre_args, cotangents_out, grads_in):
    return


def jvp_rls_radconst(meta_launch, pre_args, tangents_in):
    return {3: cp.zeros_like(pre_args[3], dtype=cp.float64)}


# ============================================================================
# 4. rls_calc_coszen_hrang
# ============================================================================
def bwd_rls_calc_coszen_hrang(meta_launch, pre_args, cotangents_out, grads_in):
    n = int(pre_args[0])
    xlat, xlon = pre_args[1], pre_args[2]
    julian, xtime, gmt, degrad = (
        np.float32(pre_args[3]), np.float32(pre_args[4]),
        np.float32(pre_args[5]), np.float32(pre_args[6]),
    )
    solar_480 = np.int32(pre_args[7])
    declin_solcon = pre_args[8]
    c_cos = _cot_f64(cotangents_out, 9)
    c_hr = _cot_f64(cotangents_out, 10)
    if c_cos is None and c_hr is None:
        return

    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rls_calc_coszen_hrang_bwd")
    need_declin = (8 in grads_in and grads_in[8] is not None)
    tmp_dec = cp.empty((n,), dtype=cp.float64) if need_declin else np.uint64(0)
    threads = 256
    blocks = (n + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            np.int64(n), xlat, xlon, julian, xtime, gmt, degrad, solar_480,
            declin_solcon,
            c_cos if c_cos is not None else np.uint64(0),
            c_hr if c_hr is not None else np.uint64(0),
            _ptr_or_null(grads_in, 1),
            _ptr_or_null(grads_in, 2),
            tmp_dec,
        ),
    )
    if need_declin:
        fn_red = mod.get_function("rls_calc_coszen_hrang_reduce_declin")
        fn_red((1,), (1,), (np.int64(n), tmp_dec, grads_in[8]))


def jvp_rls_calc_coszen_hrang(meta_launch, pre_args, tangents_in):
    n = int(pre_args[0])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rls_calc_coszen_hrang_jvp")
    j_cos = cp.empty(pre_args[9].shape, dtype=cp.float64)
    j_hr = cp.empty(pre_args[10].shape, dtype=cp.float64)
    threads = 256
    blocks = (n + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            np.int64(n), pre_args[1], pre_args[2],
            np.float32(pre_args[3]), np.float32(pre_args[4]),
            np.float32(pre_args[5]), np.float32(pre_args[6]),
            np.int32(pre_args[7]), pre_args[8],
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            _ptr_or_null(tangents_in, 2, cast_f64=True),
            _ptr_or_null(tangents_in, 8, cast_f64=True),
            j_cos, j_hr,
        ),
    )
    return {9: j_cos, 10: j_hr}


# ============================================================================
# 5. rrtmgp_clear_upper_layers
# ============================================================================
def bwd_rrtmgp_clear_upper_layers(meta_launch, pre_args, cotangents_out, grads_in):
    model_nlay = int(pre_args[11])
    for k in range(5):
        c = _cot_f64(cotangents_out, 5 + k)
        if c is not None and k in grads_in and grads_in[k] is not None:
            grads_in[k] += c[:, :model_nlay]


def jvp_rrtmgp_clear_upper_layers(meta_launch, pre_args, tangents_in):
    ncol, model_nlay, nlay = int(pre_args[10]), int(pre_args[11]), int(pre_args[12])
    out = {}
    for k in range(5):
        arr = cp.zeros((ncol, nlay), dtype=cp.float64)
        if k in tangents_in and tangents_in[k] is not None:
            arr[:, :model_nlay] = tangents_in[k].astype(cp.float64, copy=False)
        out[5 + k] = arr
    return out


# ============================================================================
# 6. rrtmgp_store_model_flux_pair
# ============================================================================
def bwd_rrtmgp_store_model_flux_pair(meta_launch, pre_args, cotangents_out, grads_in):
    ncol = int(pre_args[5])
    model_nlev = int(pre_args[7])
    apply_daylight = int(pre_args[8])
    mask = None
    if apply_daylight:
        mask = pre_args[2].astype(cp.bool_).reshape(ncol, 1)
    for in_i, out_i in ((0, 3), (1, 4)):
        c = _cot_f64(cotangents_out, out_i)
        if c is not None and in_i in grads_in and grads_in[in_i] is not None:
            if mask is not None:
                grads_in[in_i][:, :model_nlev] += cp.where(mask, c, 0.0)
            else:
                grads_in[in_i][:, :model_nlev] += c


def jvp_rrtmgp_store_model_flux_pair(meta_launch, pre_args, tangents_in):
    ncol = int(pre_args[5])
    model_nlev = int(pre_args[7])
    apply_daylight = int(pre_args[8])
    mask = pre_args[2].astype(cp.bool_).reshape(ncol, 1) if apply_daylight else None
    out = {}
    for in_i, out_i in ((0, 3), (1, 4)):
        if in_i in tangents_in and tangents_in[in_i] is not None:
            v = tangents_in[in_i][:, :model_nlev].astype(cp.float64, copy=False)
            out[out_i] = cp.where(mask, v, 0.0) if mask is not None else v.copy()
        else:
            out[out_i] = cp.zeros((ncol, model_nlev), dtype=cp.float64)
    return out


# ============================================================================
# 7. rrtmgp_solver_temperatures (FP64 -> FP32 narrowing cast)
# ============================================================================
def bwd_rrtmgp_solver_temperatures(meta_launch, pre_args, cotangents_out, grads_in):
    c0 = _cot_f64(cotangents_out, 2)
    c1 = _cot_f64(cotangents_out, 3)
    if c0 is not None:
        _add_grad(grads_in, 0, c0)
    if c1 is not None:
        _add_grad(grads_in, 1, c1)


def jvp_rrtmgp_solver_temperatures(meta_launch, pre_args, tangents_in):
    out = {}
    for in_i, out_i in ((0, 2), (1, 3)):
        if in_i in tangents_in and tangents_in[in_i] is not None:
            out[out_i] = tangents_in[in_i].astype(cp.float64, copy=True)
        else:
            out[out_i] = cp.zeros_like(pre_args[out_i], dtype=cp.float64)
    return out


# ============================================================================
# 8. rrtmgp_prepare_sw_inputs & rrtmgp_prepare_sw_inputs_fp64
#    Derived from woof/core/kernels/rrtmgp_cloud.cu
#    Source SHA-256: 512157c75edf4637d99a1cad490e8db71e51cd2c3643ff129adebefa81557560
# ============================================================================
def bwd_rrtmgp_prepare_sw_inputs(meta_launch, pre_args, cotangents_out, grads_in):
    ncol, ngpt, nlay = int(pre_args[6]), int(pre_args[7]), int(pre_args[8])
    c3 = _cot_f64(cotangents_out, 3)
    c4 = _cot_f64(cotangents_out, 4)
    c5 = _cot_f64(cotangents_out, 5)
    if c3 is None and c4 is None and c5 is None:
        return
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_prepare_sw_inputs_bwd")
    nmax = max(ncol, ngpt)
    threads = 256
    blocks = (nmax + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            c3 if c3 is not None else np.uint64(0),
            c4 if c4 is not None else np.uint64(0),
            c5 if c5 is not None else np.uint64(0),
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            _ptr_or_null(grads_in, 2),
            np.int32(ncol), np.int32(ngpt), np.int32(nlay),
        ),
    )


def jvp_rrtmgp_prepare_sw_inputs(meta_launch, pre_args, tangents_in):
    ncol, ngpt, nlay = int(pre_args[6]), int(pre_args[7]), int(pre_args[8])
    d0 = tangents_in.get(0)
    d1 = tangents_in.get(1)
    d2 = tangents_in.get(2)
    j3 = cp.broadcast_to(d0.astype(cp.float64)[:, None], (ncol, ngpt)).copy() if d0 is not None else cp.zeros((ncol, ngpt), dtype=cp.float64)
    j4 = cp.broadcast_to(d1.astype(cp.float64)[None, :], (ncol, ngpt)).copy() if d1 is not None else cp.zeros((ncol, ngpt), dtype=cp.float64)
    j5 = cp.broadcast_to(d2.astype(cp.float64)[:, None], (ncol, nlay)).copy() if d2 is not None else cp.zeros((ncol, nlay), dtype=cp.float64)
    return {3: j3, 4: j4, 5: j5}


# ============================================================================
# 9. rrtmgp_append_profile_fp32
# ============================================================================
def bwd_rrtmgp_append_profile_fp32(meta_launch, pre_args, cotangents_out, grads_in):
    model_nlay = int(pre_args[16])
    # (0,5)->10 (lay), (1,6)->11 (lev), (2,7)->12 (lay), (3,8)->13 (lev), (4,9)->14 (lay)
    pairs = [
        (0, 5, 10, model_nlay),
        (1, 6, 11, model_nlay + 1),
        (2, 7, 12, model_nlay),
        (3, 8, 13, model_nlay + 1),
        (4, 9, 14, model_nlay),
    ]
    for m_i, u_i, o_i, split in pairs:
        c = _cot_f64(cotangents_out, o_i)
        if c is None:
            continue
        _add_grad(grads_in, m_i, c[:, :split])
        _add_grad(grads_in, u_i, c[:, split:])


def jvp_rrtmgp_append_profile_fp32(meta_launch, pre_args, tangents_in):
    ncol, model_nlay, upper_nlay = int(pre_args[15]), int(pre_args[16]), int(pre_args[17])
    nlay = model_nlay + upper_nlay
    pairs = [
        (0, 5, 10, model_nlay, nlay),
        (1, 6, 11, model_nlay + 1, nlay + 1),
        (2, 7, 12, model_nlay, nlay),
        (3, 8, 13, model_nlay + 1, nlay + 1),
        (4, 9, 14, model_nlay, nlay),
    ]
    out = {}
    for m_i, u_i, o_i, split, tot in pairs:
        arr = cp.zeros((ncol, tot), dtype=cp.float64)
        if m_i in tangents_in and tangents_in[m_i] is not None:
            arr[:, :split] = tangents_in[m_i].astype(cp.float64, copy=False)
        if u_i in tangents_in and tangents_in[u_i] is not None:
            arr[:, split:] = tangents_in[u_i].astype(cp.float64, copy=False)
        out[o_i] = arr
    return out


# ============================================================================
# 10. rrtmgp_append_lw_profile (DERIVE_TEMPERATURE = True, FP64 temperatures!)
# ============================================================================
def bwd_rrtmgp_append_lw_profile(meta_launch, pre_args, cotangents_out, grads_in):
    model_nlay = int(pre_args[16])
    upper_nlay = int(pre_args[17])

    # play(0,5)->10, plev(1,6)->11, qv(4,9)->14
    for m_i, u_i, o_i, split in (
        (0, 5, 10, model_nlay),
        (1, 6, 11, model_nlay + 1),
        (4, 9, 14, model_nlay),
    ):
        c = _cot_f64(cotangents_out, o_i)
        if c is None:
            continue
        _add_grad(grads_in, m_i, c[:, :split])
        _add_grad(grads_in, u_i, c[:, split:])

    c12 = _cot_f64(cotangents_out, 12)  # out_tlay (ncol, nlay)
    c13 = _cot_f64(cotangents_out, 13)  # out_tlev (ncol, nlay + 1)

    if c12 is not None:
        _add_grad(grads_in, 2, c12[:, :model_nlay])
    if c13 is not None:
        _add_grad(grads_in, 3, c13[:, :model_nlay + 1])

    # Derived upper temperature adjoints (deterministic ascending loop over upper_nlay)
    c12u = c12[:, model_nlay:] if c12 is not None else None
    c13u = c13[:, model_nlay + 1:] if c13 is not None else None

    if 3 in grads_in and grads_in[3] is not None:
        acc_top = cp.zeros((pre_args[3].shape[0],), dtype=cp.float64)
        for j in range(upper_nlay):
            if c13u is not None:
                acc_top += c13u[:, j]
            if c12u is not None:
                acc_top += c12u[:, j]
        grads_in[3][:, model_nlay] += acc_top

    if 7 in grads_in and grads_in[7] is not None:
        acc_utlay = cp.zeros((pre_args[7].shape[0],), dtype=cp.float64)
        for j in range(upper_nlay):
            if c13u is not None:
                acc_utlay -= c13u[:, j]
            if c12u is not None:
                acc_utlay -= (0.5 if j == 0 else 1.0) * c12u[:, j]
        grads_in[7][:, 0] += acc_utlay

    if 8 in grads_in and grads_in[8] is not None:
        if c13u is not None:
            grads_in[8] += c13u
        if c12u is not None:
            grads_in[8] += 0.5 * c12u
            if upper_nlay > 1:
                grads_in[8][:, :-1] += 0.5 * c12u[:, 1:]


def jvp_rrtmgp_append_lw_profile(meta_launch, pre_args, tangents_in):
    ncol, model_nlay, upper_nlay = int(pre_args[15]), int(pre_args[16]), int(pre_args[17])
    nlay = model_nlay + upper_nlay
    out = {}
    for m_i, u_i, o_i, split, tot in (
        (0, 5, 10, model_nlay, nlay),
        (1, 6, 11, model_nlay + 1, nlay + 1),
        (4, 9, 14, model_nlay, nlay),
    ):
        arr = cp.zeros((ncol, tot), dtype=cp.float64)
        if m_i in tangents_in and tangents_in[m_i] is not None:
            arr[:, :split] = tangents_in[m_i].astype(cp.float64, copy=False)
        if u_i in tangents_in and tangents_in[u_i] is not None:
            arr[:, split:] = tangents_in[u_i].astype(cp.float64, copy=False)
        out[o_i] = arr

    j12 = cp.zeros((ncol, nlay), dtype=cp.float64)
    j13 = cp.zeros((ncol, nlay + 1), dtype=cp.float64)
    if 2 in tangents_in and tangents_in[2] is not None:
        j12[:, :model_nlay] = tangents_in[2].astype(cp.float64, copy=False)
    if 3 in tangents_in and tangents_in[3] is not None:
        d3 = tangents_in[3].astype(cp.float64, copy=False)
        j13[:, :model_nlay + 1] = d3
        d_top = d3[:, model_nlay]
    else:
        d_top = cp.zeros((ncol,), dtype=cp.float64)
    d_utlay = tangents_in[7][:, 0].astype(cp.float64, copy=False) if (7 in tangents_in and tangents_in[7] is not None) else cp.zeros((ncol,), dtype=cp.float64)
    d_utlev = tangents_in[8].astype(cp.float64, copy=False) if (8 in tangents_in and tangents_in[8] is not None) else cp.zeros((ncol, upper_nlay), dtype=cp.float64)
    d_offset = d_top - d_utlay
    for j in range(upper_nlay):
        d_next = d_utlev[:, j] + d_offset
        d_prev = d_top if j == 0 else (d_utlev[:, j - 1] + d_offset)
        j13[:, model_nlay + 1 + j] = d_next
        j12[:, model_nlay + j] = 0.5 * (d_prev + d_next)
    out[12] = j12
    out[13] = j13
    return out


# ============================================================================
# 11. rrtmgp_cloud_optics
# ============================================================================
def bwd_rrtmgp_cloud_optics(meta_launch, pre_args, cotangents_out, grads_in):
    ncell = int(pre_args[13])
    c10 = _cot_f64(cotangents_out, 10)
    c11 = _cot_f64(cotangents_out, 11)
    c12 = _cot_f64(cotangents_out, 12)
    if c10 is None and c11 is None and c12 is None:
        return
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_cloud_optics_bwd")
    threads = 256
    blocks = (ncell + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6], pre_args[7],
            pre_args[8], pre_args[9],
            c10 if c10 is not None else np.uint64(0),
            c11 if c11 is not None else np.uint64(0),
            c12 if c12 is not None else np.uint64(0),
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            _ptr_or_null(grads_in, 2),
            _ptr_or_null(grads_in, 3),
            np.int32(pre_args[13]), np.int32(pre_args[14]),
            np.int32(pre_args[15]), np.int32(pre_args[16]),
            np.int32(pre_args[17]),
            np.float32(pre_args[18]), np.float32(pre_args[19]),
            np.float32(pre_args[20]), np.float32(pre_args[21]),
        ),
    )


def jvp_rrtmgp_cloud_optics(meta_launch, pre_args, tangents_in):
    ncell, nband = int(pre_args[13]), int(pre_args[14])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_cloud_optics_jvp")
    j10 = cp.empty(pre_args[10].shape, dtype=cp.float64)
    j11 = cp.empty(pre_args[11].shape, dtype=cp.float64)
    j12 = cp.empty(pre_args[12].shape, dtype=cp.float64)
    threads = 256
    blocks = (ncell * nband + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6], pre_args[7],
            pre_args[8], pre_args[9],
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            _ptr_or_null(tangents_in, 2, cast_f64=True),
            _ptr_or_null(tangents_in, 3, cast_f64=True),
            j10, j11, j12,
            np.int32(pre_args[13]), np.int32(pre_args[14]),
            np.int32(pre_args[15]), np.int32(pre_args[16]),
            np.int32(pre_args[17]),
            np.float32(pre_args[18]), np.float32(pre_args[19]),
            np.float32(pre_args[20]), np.float32(pre_args[21]),
        ),
    )
    return {10: j10, 11: j11, 12: j12}


# ============================================================================
# 12. rrtmgp_interpolation_prepass
# ============================================================================
def bwd_rrtmgp_interpolation_prepass(meta_launch, pre_args, cotangents_out, grads_in):
    ncell = int(pre_args[10])
    c8 = _cot_f64(cotangents_out, 8)
    c9 = _cot_f64(cotangents_out, 9)
    if c8 is None and c9 is None:
        return
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_interpolation_prepass_bwd")
    threads = 256
    blocks = (ncell + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[0], pre_args[2], pre_args[3],
            c8 if c8 is not None else np.uint64(0),
            c9 if c9 is not None else np.uint64(0),
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            np.int32(ncell), np.int32(pre_args[11]), np.int32(pre_args[12]),
        ),
    )


def jvp_rrtmgp_interpolation_prepass(meta_launch, pre_args, tangents_in):
    ncell = int(pre_args[10])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_interpolation_prepass_jvp")
    j8 = cp.empty(pre_args[8].shape, dtype=cp.float64)
    j9 = cp.empty(pre_args[9].shape, dtype=cp.float64)
    threads = 256
    blocks = (ncell + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[0], pre_args[2], pre_args[3],
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            j8, j9,
            np.int32(ncell), np.int32(pre_args[11]), np.int32(pre_args[12]),
        ),
    )
    return {8: j8, 9: j9}


# ============================================================================
# 13. rrtmgp_gas_vmr_fill
# ============================================================================
def bwd_rrtmgp_gas_vmr_fill(meta_launch, pre_args, cotangents_out, grads_in):
    c4 = _cot_f64(cotangents_out, 4)
    if c4 is None:
        return
    ncells = int(pre_args[9])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_gas_vmr_fill_bwd")
    threads = 256
    blocks = (ncells + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[2], c4,
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            np.float32(pre_args[5]),
            np.int32(pre_args[6]), np.int32(pre_args[7]),
            np.int32(pre_args[8]), np.int32(ncells), np.int32(pre_args[10]),
        ),
    )


def jvp_rrtmgp_gas_vmr_fill(meta_launch, pre_args, tangents_in):
    ncells, nslot = int(pre_args[9]), int(pre_args[10])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_gas_vmr_fill_jvp")
    j4 = cp.empty(pre_args[4].shape, dtype=cp.float64)
    threads = 256
    blocks = (ncells * nslot + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            pre_args[2],
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            j4,
            np.float32(pre_args[5]),
            np.int32(pre_args[6]), np.int32(pre_args[7]),
            np.int32(pre_args[8]), np.int32(ncells), np.int32(nslot),
        ),
    )
    return {4: j4}


# ============================================================================
# 14. rrtmgp_gas_optics
# ============================================================================
def bwd_rrtmgp_gas_optics(meta_launch, pre_args, cotangents_out, grads_in):
    ncol, nlay = int(pre_args[34]), int(pre_args[35])
    is_sw = int(pre_args[45])
    c_tau = _cot_f64(cotangents_out, 32)
    c_ssa = _cot_f64(cotangents_out, 33) if is_sw else None
    if c_tau is None and c_ssa is None:
        return

    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn_cells = mod.get_function("rrtmgp_gas_optics_bwd_cells")
    need_plev = (1 in grads_in and grads_in[1] is not None)
    tmp_gdp = cp.empty((ncol, nlay), dtype=cp.float64) if need_plev else np.uint64(0)
    ncell = ncol * nlay
    threads = 128
    blocks = (ncell + threads - 1) // threads
    fn_cells(
        (blocks,), (threads,),
        (
            *pre_args[:32],
            c_tau if c_tau is not None else np.uint64(0),
            c_ssa if c_ssa is not None else np.uint64(0),
            _ptr_or_null(grads_in, 0),
            tmp_gdp,
            _ptr_or_null(grads_in, 2),
            _ptr_or_null(grads_in, 3),
            _ptr_or_null(grads_in, 7),
            _ptr_or_null(grads_in, 8),
            *(np.int32(x) for x in pre_args[34:48]),
        ),
    )
    if need_plev:
        fn_plev = mod.get_function("rrtmgp_gas_optics_bwd_plev")
        nlev_tot = ncol * (nlay + 1)
        fn_plev(((nlev_tot + 255) // 256,), (256,), (tmp_gdp, grads_in[1], np.int32(ncol), np.int32(nlay)))


def jvp_rrtmgp_gas_optics(meta_launch, pre_args, tangents_in):
    ncol, nlay = int(pre_args[34]), int(pre_args[35])
    is_sw = int(pre_args[45])
    mod = _get_mod("rrtmgp_ad_kernels.cu")
    fn = mod.get_function("rrtmgp_gas_optics_jvp")
    j_tau = cp.empty(pre_args[32].shape, dtype=cp.float64)
    j_ssa = cp.empty(pre_args[33].shape, dtype=cp.float64) if is_sw else np.uint64(0)
    ncell = ncol * nlay
    threads = 128
    blocks = (ncell + threads - 1) // threads
    fn(
        (blocks,), (threads,),
        (
            *pre_args[:32],
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            _ptr_or_null(tangents_in, 2, cast_f64=True),
            _ptr_or_null(tangents_in, 3, cast_f64=True),
            _ptr_or_null(tangents_in, 7, cast_f64=True),
            _ptr_or_null(tangents_in, 8, cast_f64=True),
            j_tau, j_ssa,
            *(np.int32(x) for x in pre_args[34:48]),
        ),
    )
    out = {32: j_tau}
    if is_sw:
        out[33] = j_ssa
    return out


# ============================================================================
# 15. rrtmgp_lw_noscat_pair
# ============================================================================
def bwd_rrtmgp_lw_noscat_pair(meta_launch, pre_args, cotangents_out, grads_in):
    ncol = int(pre_args[10])
    nlay = int(pre_args[11])
    ngpt = int(pre_args[12])
    gpt0 = int(pre_args[13])
    gpt_tile = int(pre_args[14])
    top_at_1 = int(pre_args[15])
    fz_nband = int(pre_args[21])
    fz_have_mask = int(pre_args[22])
    fz_on = int(pre_args[23])
    pk_on = int(pre_args[47])

    seeds = _seeds(cotangents_out, grads_in, (6, 7, 8, 9))
    c6 = _cot_f64(seeds, 6)
    c7 = _cot_f64(seeds, 7)
    c8 = _cot_f64(seeds, 8)
    c9 = _cot_f64(seeds, 9)

    # Pass-through for tile accumulation (gpt0 > 0) or untouched interior clear levels (gpt0 == 0)
    _flux_pass_through(cotangents_out, grads_in, (6, 7, 8, 9), (8, 9), gpt0, nlay)

    if c6 is None and c7 is None and c8 is None and c9 is None:
        return

    max_lay = _rte_max_layers(nlay)
    mod = _get_mod("rrtmgp_rte_ad.cu", (("RRTMGP_MAX_LAYERS", max_lay),))
    fn_gpt = mod.get_function("rrtmgp_lw_noscat_pair_bwd_gpt")

    need_fz_tau = fz_on != 0 and (16 in grads_in and grads_in[16] is not None)
    need_fz_ssa = fz_on != 0 and (17 in grads_in and grads_in[17] is not None)
    need_tlay = pk_on != 0 and (25 in grads_in and grads_in[25] is not None)
    need_tlev = pk_on != 0 and (26 in grads_in and grads_in[26] is not None)
    need_tsfc = pk_on != 0 and (27 in grads_in and grads_in[27] is not None)
    need_pfrac = pk_on != 0 and any(
        (k in grads_in and grads_in[k] is not None) for k in (28, 32, 33)
    )

    tmp_fz_tau = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_fz_tau else np.uint64(0)
    tmp_fz_ssa = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_fz_ssa else np.uint64(0)
    tmp_tlay = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_tlay else np.uint64(0)
    tmp_tlev = cp.zeros((ncol, nlay + 1, gpt_tile), dtype=cp.float64) if need_tlev else np.uint64(0)
    tmp_tsfc = cp.zeros((ncol, gpt_tile), dtype=cp.float64) if need_tsfc else np.uint64(0)
    tmp_pfrac = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_pfrac else np.uint64(0)

    n_threads_gpt = ncol * gpt_tile
    fn_gpt(
        ((n_threads_gpt + 127) // 128,), (128,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            c6 if c6 is not None else np.uint64(0),
            c7 if c7 is not None else np.uint64(0),
            c8 if c8 is not None else np.uint64(0),
            c9 if c9 is not None else np.uint64(0),
            np.int32(ncol), np.int32(nlay), np.int32(ngpt),
            np.int32(gpt0), np.int32(gpt_tile), np.int32(top_at_1),
            pre_args[16], pre_args[17], pre_args[19], pre_args[20],
            np.int32(fz_nband), np.int32(fz_have_mask), np.int32(fz_on),
            *pre_args[24:41],
            *(np.int32(x) for x in pre_args[41:48]),
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            _ptr_or_null(grads_in, 2),
            _ptr_or_null(grads_in, 3),
            _ptr_or_null(grads_in, 4),
            _ptr_or_null(grads_in, 5),
            tmp_fz_tau, tmp_fz_ssa, tmp_tlay, tmp_tlev, tmp_tsfc, tmp_pfrac,
        ),
    )

    if need_fz_tau or need_fz_ssa or need_tlay or need_pfrac:
        fn_lay = mod.get_function("rrtmgp_lw_noscat_pair_bwd_gather_lay")
        ncell = ncol * nlay
        fn_lay(
            ((ncell + 127) // 128,), (128,),
            (
                np.int32(ncol), np.int32(nlay), np.int32(ngpt),
                np.int32(gpt0), np.int32(gpt_tile),
                pre_args[19], np.int32(fz_nband), np.int32(fz_on),
                pre_args[28], pre_args[29], pre_args[30], pre_args[31],
                pre_args[32], pre_args[33], pre_args[35], pre_args[36],
                pre_args[37], pre_args[39],
                np.int32(pre_args[41]), np.int32(pre_args[42]),
                np.int32(pre_args[43]), np.int32(pre_args[44]), np.int32(pk_on),
                tmp_fz_tau, tmp_fz_ssa, tmp_tlay, tmp_pfrac,
                _ptr_or_null(grads_in, 16),
                _ptr_or_null(grads_in, 17),
                _ptr_or_null(grads_in, 25),
                _ptr_or_null(grads_in, 28),
                _ptr_or_null(grads_in, 32),
                _ptr_or_null(grads_in, 33),
            ),
        )

    if need_tlev or need_tsfc:
        fn_lev = mod.get_function("rrtmgp_lw_noscat_pair_bwd_gather_lev")
        nlev_tot = ncol * (nlay + 1)
        fn_lev(
            ((nlev_tot + 255) // 256,), (256,),
            (
                np.int32(ncol), np.int32(nlay), np.int32(ngpt),
                np.int32(gpt0), np.int32(gpt_tile),
                tmp_tlev, tmp_tsfc,
                _ptr_or_null(grads_in, 26),
                _ptr_or_null(grads_in, 27),
            ),
        )


def _carry_accumulated(out, tangents_in, gpt0, nlay, interface_outputs):
    """A later g-point slab adds to what earlier slabs wrote: its outputs' input tangents carry.

    The first slab (gpt0 == 0) overwrites, except the interface levels above the
    surface of the two flux outputs, which it adds to.
    """
    for oi, j_arr in out.items():
        t_prev = tangents_in.get(oi)
        if t_prev is None:
            continue
        t64 = t_prev.astype(cp.float64, copy=False)
        if gpt0 > 0:
            j_arr += t64
        elif oi in interface_outputs and nlay > 1:
            j_arr[:, 1:nlay] += t64[:, 1:nlay]


def jvp_rrtmgp_lw_noscat_pair(meta_launch, pre_args, tangents_in):
    ncol, nlay = int(pre_args[10]), int(pre_args[11])
    max_lay = _rte_max_layers(nlay)
    mod = _get_mod("rrtmgp_rte_ad.cu", (("RRTMGP_MAX_LAYERS", max_lay),))
    fn = mod.get_function("rrtmgp_lw_noscat_pair_jvp")
    j6 = cp.empty(pre_args[6].shape, dtype=cp.float64)
    j7 = cp.empty(pre_args[7].shape, dtype=cp.float64)
    j8 = cp.empty(pre_args[8].shape, dtype=cp.float64)
    j9 = cp.empty(pre_args[9].shape, dtype=cp.float64)
    fn(
        ((ncol + 63) // 64,), (64,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            np.int32(pre_args[10]), np.int32(pre_args[11]), np.int32(pre_args[12]),
            np.int32(pre_args[13]), np.int32(pre_args[14]), np.int32(pre_args[15]),
            pre_args[16], pre_args[17], pre_args[19], pre_args[20],
            np.int32(pre_args[21]), np.int32(pre_args[22]), np.int32(pre_args[23]),
            *pre_args[24:41],
            *(np.int32(x) for x in pre_args[41:48]),
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            _ptr_or_null(tangents_in, 2, cast_f64=True),
            _ptr_or_null(tangents_in, 3, cast_f64=True),
            _ptr_or_null(tangents_in, 4, cast_f64=True),
            _ptr_or_null(tangents_in, 5, cast_f64=True),
            _ptr_or_null(tangents_in, 16, cast_f64=True),
            _ptr_or_null(tangents_in, 17, cast_f64=True),
            _ptr_or_null(tangents_in, 25, cast_f64=True),
            _ptr_or_null(tangents_in, 26, cast_f64=True),
            _ptr_or_null(tangents_in, 27, cast_f64=True),
            _ptr_or_null(tangents_in, 28, cast_f64=True),
            _ptr_or_null(tangents_in, 32, cast_f64=True),
            _ptr_or_null(tangents_in, 33, cast_f64=True),
            j6, j7, j8, j9,
        ),
    )
    out = {6: j6, 7: j7, 8: j8, 9: j9}
    _carry_accumulated(out, tangents_in, int(pre_args[13]), nlay, (8, 9))
    return out


# ============================================================================
# 16. rrtmgp_sw_2stream_pair
# ============================================================================
def bwd_rrtmgp_sw_2stream_pair(meta_launch, pre_args, cotangents_out, grads_in):
    ncol = int(pre_args[11])
    nlay = int(pre_args[12])
    ngpt = int(pre_args[13])
    gpt0 = int(pre_args[14])
    gpt_tile = int(pre_args[15])
    fz_nband = int(pre_args[21])
    fz_have_mask = int(pre_args[22])
    zero_val = np.float32(pre_args[23])

    seeds = _seeds(cotangents_out, grads_in, (6, 7, 8, 9, 10))
    c6 = _cot_f64(seeds, 6)
    c7 = _cot_f64(seeds, 7)
    c8 = _cot_f64(seeds, 8)
    c9 = _cot_f64(seeds, 9)
    c10 = _cot_f64(seeds, 10)

    # Pass-through for tile accumulation (gpt0 > 0) or untouched interior clear levels (gpt0 == 0)
    _flux_pass_through(cotangents_out, grads_in, (6, 7, 8, 9, 10), (9, 10), gpt0, nlay)

    if c6 is None and c7 is None and c8 is None and c9 is None and c10 is None:
        return

    max_lay = _rte_max_layers(nlay)
    mod = _get_mod("rrtmgp_rte_ad.cu", (("RRTMGP_MAX_LAYERS", max_lay),))
    fn_gpt = mod.get_function("rrtmgp_sw_2stream_pair_bwd_gpt")

    need_mu0 = (2 in grads_in and grads_in[2] is not None)
    need_fz_tau = (16 in grads_in and grads_in[16] is not None)
    need_fz_ssa = (17 in grads_in and grads_in[17] is not None)
    need_fz_asy = (18 in grads_in and grads_in[18] is not None)

    tmp_mu0 = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_mu0 else np.uint64(0)
    tmp_fz_tau = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_fz_tau else np.uint64(0)
    tmp_fz_ssa = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_fz_ssa else np.uint64(0)
    tmp_fz_asy = cp.zeros((ncol, nlay, gpt_tile), dtype=cp.float64) if need_fz_asy else np.uint64(0)

    n_threads_gpt = ncol * gpt_tile
    fn_gpt(
        ((n_threads_gpt + 127) // 128,), (128,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            c6 if c6 is not None else np.uint64(0),
            c7 if c7 is not None else np.uint64(0),
            c8 if c8 is not None else np.uint64(0),
            c9 if c9 is not None else np.uint64(0),
            c10 if c10 is not None else np.uint64(0),
            np.int32(ncol), np.int32(nlay), np.int32(ngpt),
            np.int32(gpt0), np.int32(gpt_tile),
            pre_args[16], pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            np.int32(fz_nband), np.int32(fz_have_mask), zero_val,
            _ptr_or_null(grads_in, 0),
            _ptr_or_null(grads_in, 1),
            _ptr_or_null(grads_in, 3),
            _ptr_or_null(grads_in, 4),
            _ptr_or_null(grads_in, 5),
            tmp_mu0, tmp_fz_tau, tmp_fz_ssa, tmp_fz_asy,
        ),
    )

    if need_mu0 or need_fz_tau or need_fz_ssa or need_fz_asy:
        fn_lay = mod.get_function("rrtmgp_sw_2stream_pair_bwd_gather_lay")
        ncell = ncol * nlay
        fn_lay(
            ((ncell + 127) // 128,), (128,),
            (
                np.int32(ncol), np.int32(nlay), np.int32(ngpt),
                np.int32(gpt0), np.int32(gpt_tile),
                pre_args[19], np.int32(fz_nband),
                tmp_mu0, tmp_fz_tau, tmp_fz_ssa, tmp_fz_asy,
                _ptr_or_null(grads_in, 2),
                _ptr_or_null(grads_in, 16),
                _ptr_or_null(grads_in, 17),
                _ptr_or_null(grads_in, 18),
            ),
        )


def jvp_rrtmgp_sw_2stream_pair(meta_launch, pre_args, tangents_in):
    ncol, nlay = int(pre_args[11]), int(pre_args[12])
    max_lay = _rte_max_layers(nlay)
    mod = _get_mod("rrtmgp_rte_ad.cu", (("RRTMGP_MAX_LAYERS", max_lay),))
    fn = mod.get_function("rrtmgp_sw_2stream_pair_jvp")
    j6 = cp.empty(pre_args[6].shape, dtype=cp.float64)
    j7 = cp.empty(pre_args[7].shape, dtype=cp.float64)
    j8 = cp.empty(pre_args[8].shape, dtype=cp.float64)
    j9 = cp.empty(pre_args[9].shape, dtype=cp.float64)
    j10 = cp.empty(pre_args[10].shape, dtype=cp.float64)
    fn(
        ((ncol + 63) // 64,), (64,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            np.int32(pre_args[11]), np.int32(pre_args[12]), np.int32(pre_args[13]),
            np.int32(pre_args[14]), np.int32(pre_args[15]),
            pre_args[16], pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            np.int32(pre_args[21]), np.int32(pre_args[22]), np.float32(pre_args[23]),
            _ptr_or_null(tangents_in, 0, cast_f64=True),
            _ptr_or_null(tangents_in, 1, cast_f64=True),
            _ptr_or_null(tangents_in, 2, cast_f64=True),
            _ptr_or_null(tangents_in, 3, cast_f64=True),
            _ptr_or_null(tangents_in, 4, cast_f64=True),
            _ptr_or_null(tangents_in, 5, cast_f64=True),
            _ptr_or_null(tangents_in, 16, cast_f64=True),
            _ptr_or_null(tangents_in, 17, cast_f64=True),
            _ptr_or_null(tangents_in, 18, cast_f64=True),
            j6, j7, j8, j9, j10,
        ),
    )
    out = {6: j6, 7: j7, 8: j8, 9: j9, 10: j10}
    _carry_accumulated(out, tangents_in, int(pre_args[14]), nlay, (9, 10))
    return out


# ============================================================================
# Exported Handler Registries (ALL 16 unique kernels in Family 6: rrtmgp_rad)
# ============================================================================
HANDLERS: dict[str, Callable[..., Any]] = {
    "rrtmgp_validate_call": bwd_rrtmgp_validate_call,
    "rrtmgp_append_lw_profile": bwd_rrtmgp_append_lw_profile,
    "rrtmgp_clear_upper_layers": bwd_rrtmgp_clear_upper_layers,
    "rrtmgp_solver_temperatures": bwd_rrtmgp_solver_temperatures,
    "rrtmgp_cloud_optics": bwd_rrtmgp_cloud_optics,
    "rrtmgp_store_model_flux_pair": bwd_rrtmgp_store_model_flux_pair,
    "rrtmgp_append_profile_fp32": bwd_rrtmgp_append_profile_fp32,
    "rrtmgp_prepare_sw_inputs": bwd_rrtmgp_prepare_sw_inputs,
    "rrtmgp_prepare_sw_inputs_fp64": bwd_rrtmgp_prepare_sw_inputs,
    "rrtmgp_interpolation_prepass": bwd_rrtmgp_interpolation_prepass,
    "rrtmgp_gas_vmr_fill": bwd_rrtmgp_gas_vmr_fill,
    "rrtmgp_gas_optics": bwd_rrtmgp_gas_optics,
    "rrtmgp_mcica_maxran": bwd_rrtmgp_mcica_maxran,
    "rrtmgp_lw_noscat_pair": bwd_rrtmgp_lw_noscat_pair,
    "rrtmgp_sw_2stream_pair": bwd_rrtmgp_sw_2stream_pair,
    "rls_radconst": bwd_rls_radconst,
    "rls_calc_coszen_hrang": bwd_rls_calc_coszen_hrang,
}

JVP_HANDLERS: dict[str, Callable[..., Any]] = {
    "rrtmgp_validate_call": jvp_rrtmgp_validate_call,
    "rrtmgp_append_lw_profile": jvp_rrtmgp_append_lw_profile,
    "rrtmgp_clear_upper_layers": jvp_rrtmgp_clear_upper_layers,
    "rrtmgp_solver_temperatures": jvp_rrtmgp_solver_temperatures,
    "rrtmgp_cloud_optics": jvp_rrtmgp_cloud_optics,
    "rrtmgp_store_model_flux_pair": jvp_rrtmgp_store_model_flux_pair,
    "rrtmgp_append_profile_fp32": jvp_rrtmgp_append_profile_fp32,
    "rrtmgp_prepare_sw_inputs": jvp_rrtmgp_prepare_sw_inputs,
    "rrtmgp_prepare_sw_inputs_fp64": jvp_rrtmgp_prepare_sw_inputs,
    "rrtmgp_interpolation_prepass": jvp_rrtmgp_interpolation_prepass,
    "rrtmgp_gas_vmr_fill": jvp_rrtmgp_gas_vmr_fill,
    "rrtmgp_gas_optics": jvp_rrtmgp_gas_optics,
    "rrtmgp_mcica_maxran": jvp_rrtmgp_mcica_maxran,
    "rrtmgp_lw_noscat_pair": jvp_rrtmgp_lw_noscat_pair,
    "rrtmgp_sw_2stream_pair": jvp_rrtmgp_sw_2stream_pair,
    "rls_radconst": jvp_rls_radconst,
    "rls_calc_coszen_hrang": jvp_rls_calc_coszen_hrang,
}

#: every adjoint handler hands its kernels gradient destinations they can add into (_ptr_or_null)
HANDLERS = {name: _with_gradient_writeback(fn) for name, fn in HANDLERS.items()}
