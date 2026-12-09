# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's 6th-order filter, 2-D Smagorinsky and specified-boundary kernels (diff6.cu, diff6_seam.cu, smag2d.cu, lbc_state.cu, lbc_flow.cu).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Reverse-Mode Adjoint & Exact JVP Module for WOOF-ArWen Regional (woof)
Family 3: diff_lbc (smag2d.cu, diff6.cu, diff6_seam.cu, lbc_state.cu, lbc_flow.cu).

Exports:
  - HANDLERS: dict[str, Callable] mapping func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
  - JVP_HANDLERS: dict[str, Callable] mapping func_name -> jvp_handler(meta_launch, pre_args, tangents_in) -> dict[int, cp.ndarray]

ZERO floating-point atomicAdd: bitwise repeatable (Gate 4 = 0 differing bytes).
"""
from __future__ import annotations

import pathlib
from functools import lru_cache
import numpy as np
import cupy as cp

_HERE = pathlib.Path(__file__).resolve().parent
_NULL = np.uint64(0)

LBC_U = 0
LBC_V = 1
LBC_THETA = 2
LBC_PHI = 3
LBC_MU = 4
LBC_QV = 5
LBC_W = 6
LBC_SCALAR = 7

_LBC_KIND_TO_ARG = {
    LBC_U: 4,
    LBC_V: 5,
    LBC_W: 6,
    LBC_THETA: 7,
    LBC_PHI: 9,
    LBC_QV: 10,
    LBC_SCALAR: 10,
    LBC_MU: None,
}


@lru_cache(maxsize=4)
def _load_mod(filename: str) -> cp.RawModule:
    # CuPy appends -ftz=true to RawModule options, and NVRTC 12 refuses that beside --ftz=false ("--ftz (-ftz)
    # defined more than once"): on recast-woof[gpu-cu12] the adjoint stopped at its first backward pass.  The units
    # carry woof.cuda_subnormals' marker instead, whose hook leaves one --ftz=false, as asked.  NVRTC 13 took
    # the pair, and its cubins for both units are the same bytes with --ftz=false, -ftz=true or both (13.2.86
    # and 13.4.92, sm_120, 2026-11-26).
    from woof.cuda_subnormals import MARKER, install
    install()
    src = MARKER + (_HERE / filename).read_text(encoding="utf-8")
    opts = ("-std=c++17", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1")
    mod = cp.RawModule(code=src, options=opts)
    mod.compile()
    from woof.certify.kernel_manifest import record_module
    record_module(f"woof.ad.regional:{filename}", source=src, options=opts, module=mod)
    return mod


def _diff6_lbc_fn(name: str):
    return _load_mod("diff6_lbc_ad.cu").get_function(name)


def _diff6_width() -> float:
    """The derivative-only limiter smoothing width in force (0.0: the exact derivative)."""
    from woof.ad.regional.options import current
    return float(current().diff6_limiter_width)


def _smag_fn(name: str):
    return _load_mod("smag2d_ad.cu").get_function(name)


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _grid3(nx: int, ny: int, nz: int, bx: int = 16, by: int = 8, bz: int = 1):
    return (_cdiv(nx, bx), _cdiv(ny, by), _cdiv(nz, bz)), (bx, by, bz)


def _grid2(nx: int, ny: int, bx: int = 16, by: int = 16):
    return (_cdiv(nx, bx), _cdiv(ny, by)), (bx, by)


def _as_cot_f64(cotangents_out: dict, idx: int, shape: tuple):
    arr = cotangents_out.get(idx, None)
    if arr is None:
        return None
    return cp.ascontiguousarray(arr, dtype=cp.float64)


def _as_tan_f64(tangents_in: dict, idx: int, shape: tuple):
    arr = tangents_in.get(idx, None)
    if arr is None:
        return cp.zeros(shape, dtype=cp.float64)
    return cp.ascontiguousarray(arr, dtype=cp.float64)


def _get_grad_target(grads_in: dict, idx: int, shape: tuple):
    """Return a contiguous float64 buffer for direct kernel += accumulation.
    If grads_in[idx] already exists and is contiguous float64, returns it directly (in-place).
    """
    existing = grads_in.get(idx, None)
    if existing is None:
        buf = cp.zeros(shape, dtype=cp.float64)
        grads_in[idx] = buf
        return buf
    if existing.dtype == cp.float64 and existing.flags.c_contiguous and existing.shape == tuple(shape):
        return existing
    buf = cp.ascontiguousarray(existing, dtype=cp.float64)
    grads_in[idx] = buf
    return buf


def _smag_grid_args(pre_args):
    """Extract the 22 WRF_SMAG_GRID_ARGS (args 0..21) with proper dtypes."""
    return (
        pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
        pre_args[5], pre_args[6], pre_args[7], pre_args[8], pre_args[9],
        pre_args[10], pre_args[11], pre_args[12], pre_args[13],
        np.float32(pre_args[14]), np.float32(pre_args[15]),
        np.float32(pre_args[16]), np.float32(pre_args[17]),
        np.float32(pre_args[18]), np.float32(pre_args[19]), np.float32(pre_args[20]),
        np.int32(pre_args[21]),
    )


def _refuse_narrow_smag(nx: int, ny: int, bx: int, by: int) -> None:
    """THE BREAKAGE THIS PREVENTS: the Smagorinsky reverses gather each face's slope contributions back to the
    geopotential assuming at least three columns between closed edges (two when periodic): at closed width two
    face 2 maps onto face 1 and overwrote face 0's share, at periodic width one the same output was visited twice
    and counted twice, and at closed width one the end-face slope phi[0] - phi[0] kept its positive term.  No real
    domain is that narrow; such a launch is refused by name instead of returning a wrong gradient."""
    for name, n, closed in (("x", nx, bx), ("y", ny, by)):
        if (closed and n <= 2) or (not closed and n <= 1):
            from woof.ad.regional.recorder import RefusedKernel
            raise RefusedKernel(
                f"the regional adjoint's Smagorinsky reverse (woof.ad.regional diff_lbc) refuses a grid {n} "
                f"column{'s' if n != 1 else ''} wide in {name} with {'closed' if closed else 'periodic'} edges: its "
                "slope gathers need at least 3 columns between closed edges (2 when periodic)")


def _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, adj_rdz, grad_php,
                           nz: int, ny: int, nx: int, phb3d: int, bx: int, by: int):
    _refuse_narrow_smag(nx, ny, bx, by)
    grid, block = _grid3(nx, ny, nz + 1)
    _smag_fn("smag_bwd_metrics_to_php")(
        grid, block,
        gargs + (
            adj_zx if adj_zx is not None else _NULL,
            adj_zy if adj_zy is not None else _NULL,
            adj_rdzw if adj_rdzw is not None else _NULL,
            adj_rdz if adj_rdz is not None else _NULL,
            grad_php,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )


def _smag_backprop_rho(pre_args, adj_rho, grads_in, moist: int, nz: int, ny: int, nx: int):
    g_alt = _get_grad_target(grads_in, 5, (nz, ny, nx))
    g_qv = _get_grad_target(grads_in, 6, (nz, ny, nx)) if moist else _NULL
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("smag_bwd_rho_to_alt_qv")(
        grid, block,
        (
            pre_args[5], pre_args[6], adj_rho, g_alt, g_qv,
            np.int32(moist), np.int32(nz), np.int32(ny), np.int32(nx),
        ),
    )


# ============================================================================
# 1. smag2d.cu HANDLERS (8 kernels)
# ============================================================================

def bwd_wrf_smag_km_bc(meta_launch, pre_args, cotangents_out, grads_in):
    nz, ny, nx = int(pre_args[2]), int(pre_args[3]), int(pre_args[4])
    bx, by = int(pre_args[5]), int(pre_args[6])
    cot0 = _as_cot_f64(cotangents_out, 0, (nz, ny, nx))
    cot1 = _as_cot_f64(cotangents_out, 1, (nz, ny, nx))
    g0 = _get_grad_target(grads_in, 0, (nz, ny, nx))
    g1 = _get_grad_target(grads_in, 1, (nz, ny, nx))
    if cot0 is None and cot1 is None:
        return
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_km_bc_bwd")(
        grid, block,
        (
            cot0 if cot0 is not None else _NULL,
            cot1 if cot1 is not None else _NULL,
            g0, g1,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(bx), np.int32(by),
        ),
    )


def jvp_wrf_smag_km_bc(meta_launch, pre_args, tangents_in):
    nz, ny, nx = int(pre_args[2]), int(pre_args[3]), int(pre_args[4])
    bx, by = int(pre_args[5]), int(pre_args[6])
    d0 = _as_tan_f64(tangents_in, 0, (nz, ny, nx))
    d1 = _as_tan_f64(tangents_in, 1, (nz, ny, nx))
    o0 = cp.empty((nz, ny, nx), dtype=cp.float64)
    o1 = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_km_bc_jvp")(
        grid, block,
        (d0, d1, o0, o1, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )
    return {0: o0, 1: o1}


def bwd_wrf_smag2d_km(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    c_s, prandtl = np.float32(pre_args[22]), np.float32(pre_args[23])
    d11a, d22a, d12a = pre_args[24], pre_args[25], pre_args[26]
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    phb3d, bx, by = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])

    cot_km = _as_cot_f64(cotangents_out, 27, (nz, ny, nx))
    cot_kh = _as_cot_f64(cotangents_out, 28, (nz, ny, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_d11 = _get_grad_target(grads_in, 24, (nz, ny, nx))
    g_d22 = _get_grad_target(grads_in, 25, (nz, ny, nx))
    g_d12 = _get_grad_target(grads_in, 26, (nz, ny, nx))
    if cot_km is None and cot_kh is None:
        return

    from woof.ad.regional.smag_branches import smag2d_km_branches
    branches = smag2d_km_branches(pre_args)
    adj_d12_cell = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_rdzw = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_sx = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_sy = cp.empty((nz, ny, nx), dtype=cp.float64)

    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag2d_km_bwd_stage1")(
        grid, block,
        gargs + (
            c_s, prandtl, d11a, d22a, d12a, branches,
            cot_km if cot_km is not None else _NULL,
            cot_kh if cot_kh is not None else _NULL,
            g_d11, g_d22, adj_d12_cell, adj_rdzw, adj_sx, adj_sy,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag2d_km_bwd_gather")(
        grid2, block2,
        gargs + (
            adj_d12_cell, adj_sx, adj_sy, g_d12, adj_zx, adj_zy,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag2d_km(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    c_s, prandtl = np.float32(pre_args[22]), np.float32(pre_args[23])
    d11a, d22a, d12a = pre_args[24], pre_args[25], pre_args[26]
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    phb3d, bx, by = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])

    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dd11 = _as_tan_f64(tangents_in, 24, (nz, ny, nx))
    dd22 = _as_tan_f64(tangents_in, 25, (nz, ny, nx))
    dd12 = _as_tan_f64(tangents_in, 26, (nz, ny, nx))
    from woof.ad.regional.smag_branches import smag2d_km_branches
    branches = smag2d_km_branches(pre_args)
    o_km = cp.empty((nz, ny, nx), dtype=cp.float64)
    o_kh = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag2d_km_jvp")(
        grid, block,
        gargs + (
            dphp, c_s, prandtl, d11a, dd11, d22a, dd22, d12a, dd12, branches, o_km, o_kh,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {27: o_km, 28: o_kh}


def bwd_wrf_smag_deform(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    phb3d, bx, by = int(pre_args[28]), int(pre_args[29]), int(pre_args[30])

    c11 = _as_cot_f64(cotangents_out, 22, (nz, ny, nx))
    c22 = _as_cot_f64(cotangents_out, 23, (nz, ny, nx))
    c12 = _as_cot_f64(cotangents_out, 24, (nz, ny, nx))
    g_u = _get_grad_target(grads_in, 0, (nz, ny, nx + 1))
    g_v = _get_grad_target(grads_in, 1, (nz, ny + 1, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    if c11 is None and c22 is None and c12 is None:
        return

    sh = (nz, ny, nx)
    au11, av22, au12, av12 = [cp.empty(sh, dtype=cp.float64) for _ in range(4)]
    auw_xc, avw_yc, auw_co, avw_co = [cp.empty(sh, dtype=cp.float64) for _ in range(4)]
    atzx11, atzy22, atzy12, atzx12 = [cp.empty(sh, dtype=cp.float64) for _ in range(4)]
    ardzw1122, arr12 = cp.empty(sh, dtype=cp.float64), cp.empty(sh, dtype=cp.float64)

    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_deform_bwd_stage1")(
        grid, block,
        gargs + (
            c11 if c11 is not None else _NULL,
            c22 if c22 is not None else _NULL,
            c12 if c12 is not None else _NULL,
            au11, av22, au12, av12,
            auw_xc, avw_yc, auw_co, avw_co,
            atzx11, atzy22, atzy12, atzx12, ardzw1122, arr12,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    grid_uv, block_uv = _grid3(nx + 1, ny + 1, nz)
    _smag_fn("wrf_smag_deform_bwd_gather_uv")(
        grid_uv, block_uv,
        gargs + (
            au11, av22, au12, av12,
            auw_xc, avw_yc, auw_co, avw_co,
            g_u, g_v,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    adj_rdzw = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid_m, block_m = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_deform_bwd_gather_metrics")(
        grid_m, block_m,
        (
            atzx11, atzy22, atzy12, atzx12, ardzw1122, arr12,
            adj_zx, adj_zy, adj_rdzw,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_deform(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    phb3d, bx, by = int(pre_args[28]), int(pre_args[29]), int(pre_args[30])
    du = _as_tan_f64(tangents_in, 0, (nz, ny, nx + 1))
    dv = _as_tan_f64(tangents_in, 1, (nz, ny + 1, nx))
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    o11 = cp.empty((nz, ny, nx), dtype=cp.float64)
    o22 = cp.empty((nz, ny, nx), dtype=cp.float64)
    o12 = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_deform_jvp")(
        grid, block,
        gargs + (
            du, dv, dphp, o11, o22, o12,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {22: o11, 23: o22, 24: o12}


def bwd_wrf_smag_hd_u(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    moist = int(pre_args[21])
    km, d11, d12 = pre_args[22], pre_args[23], pre_args[24]
    nz, ny, nx = int(pre_args[26]), int(pre_args[27]), int(pre_args[28])
    phb3d, bx, by = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])

    cot_t = _as_cot_f64(cotangents_out, 25, (nz, ny, nx + 1))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_km = _get_grad_target(grads_in, 22, (nz, ny, nx))
    g_d11 = _get_grad_target(grads_in, 23, (nz, ny, nx))
    g_d12 = _get_grad_target(grads_in, 24, (nz, ny, nx))
    g_tend = _get_grad_target(grads_in, 25, (nz, ny, nx + 1))
    _get_grad_target(grads_in, 5, (nz, ny, nx))
    if moist:
        _get_grad_target(grads_in, 6, (nz, ny, nx))
    if cot_t is None:
        return
    # Pass-through for tend += ...
    g_tend += cot_t

    su = (nz, ny, nx + 1)
    c_divh, c_t11u, c_t12u, c_zxu, c_zyu, c_tdz = [cp.empty(su, dtype=cp.float64) for _ in range(6)]
    grid1, block1 = _grid3(nx + 1, ny, nz)
    _smag_fn("wrf_smag_hd_u_bwd_stage1")(
        grid1, block1,
        gargs + (
            km, d11, d12, cot_t,
            c_divh, c_t11u, c_t12u, c_zxu, c_zyu, c_tdz,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_t11 = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_t12 = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    adj_rdzw = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_hd_u_bwd_stage2")(
        grid2, block2,
        gargs + (
            c_divh, c_t11u, c_t12u, c_zxu, c_zyu, c_tdz,
            adj_t11, adj_t12, adj_zx, adj_zy, adj_rdzw,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_d12_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_ra_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_ka_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    grid3, block3 = _grid3(nx + 1, ny + 1, nz)
    _smag_fn("smag_bwd_tau12_slot_to_fields")(
        grid3, block3,
        gargs + (
            km, d12, adj_t12, adj_d12_s, adj_ra_s, adj_ka_s,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_rho = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid4, block4 = _grid3(nx, ny, nz)
    _smag_fn("smag_bwd_gather_tau_normal_and_12")(
        grid4, block4,
        gargs + (
            km, d11, adj_t11, adj_d12_s, adj_ra_s, adj_ka_s,
            g_d11, g_d12, g_km, adj_rho,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_rho(pre_args, adj_rho, grads_in, moist, nz, ny, nx)
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_hd_u(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    km, d11, d12 = pre_args[22], pre_args[23], pre_args[24]
    nz, ny, nx = int(pre_args[26]), int(pre_args[27]), int(pre_args[28])
    phb3d, bx, by = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dalt = _as_tan_f64(tangents_in, 5, (nz, ny, nx))
    dqv = _as_tan_f64(tangents_in, 6, (nz, ny, nx))
    dkm = _as_tan_f64(tangents_in, 22, (nz, ny, nx))
    dd11 = _as_tan_f64(tangents_in, 23, (nz, ny, nx))
    dd12 = _as_tan_f64(tangents_in, 24, (nz, ny, nx))
    dt_in = _as_tan_f64(tangents_in, 25, (nz, ny, nx + 1))
    dt_out = cp.empty((nz, ny, nx + 1), dtype=cp.float64)
    grid, block = _grid3(nx + 1, ny, nz)
    _smag_fn("wrf_smag_hd_u_jvp")(
        grid, block,
        gargs + (
            dphp, dalt, dqv, km, dkm, d11, dd11, d12, dd12, dt_in, dt_out,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {25: dt_out}


def bwd_wrf_smag_hd_v(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    moist = int(pre_args[21])
    km, d22, d12 = pre_args[22], pre_args[23], pre_args[24]
    nz, ny, nx = int(pre_args[26]), int(pre_args[27]), int(pre_args[28])
    phb3d, bx, by = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])

    cot_t = _as_cot_f64(cotangents_out, 25, (nz, ny + 1, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_km = _get_grad_target(grads_in, 22, (nz, ny, nx))
    g_d22 = _get_grad_target(grads_in, 23, (nz, ny, nx))
    g_d12 = _get_grad_target(grads_in, 24, (nz, ny, nx))
    g_tend = _get_grad_target(grads_in, 25, (nz, ny + 1, nx))
    _get_grad_target(grads_in, 5, (nz, ny, nx))
    if moist:
        _get_grad_target(grads_in, 6, (nz, ny, nx))
    if cot_t is None:
        return
    g_tend += cot_t

    sv = (nz, ny + 1, nx)
    c_divh, c_t22v, c_t12v, c_zxv, c_zyv, c_tdz = [cp.empty(sv, dtype=cp.float64) for _ in range(6)]
    grid1, block1 = _grid3(nx, ny + 1, nz)
    _smag_fn("wrf_smag_hd_v_bwd_stage1")(
        grid1, block1,
        gargs + (
            km, d22, d12, cot_t,
            c_divh, c_t22v, c_t12v, c_zxv, c_zyv, c_tdz,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_t22 = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_t12 = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    adj_rdzw = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_hd_v_bwd_stage2")(
        grid2, block2,
        gargs + (
            c_divh, c_t22v, c_t12v, c_zxv, c_zyv, c_tdz,
            adj_t22, adj_t12, adj_zx, adj_zy, adj_rdzw,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_d12_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_ra_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    adj_ka_s = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    grid3, block3 = _grid3(nx + 1, ny + 1, nz)
    _smag_fn("smag_bwd_tau12_slot_to_fields")(
        grid3, block3,
        gargs + (
            km, d12, adj_t12, adj_d12_s, adj_ra_s, adj_ka_s,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_rho = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid4, block4 = _grid3(nx, ny, nz)
    _smag_fn("smag_bwd_gather_tau_normal_and_12")(
        grid4, block4,
        gargs + (
            km, d22, adj_t22, adj_d12_s, adj_ra_s, adj_ka_s,
            g_d22, g_d12, g_km, adj_rho,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_rho(pre_args, adj_rho, grads_in, moist, nz, ny, nx)
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_hd_v(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    km, d22, d12 = pre_args[22], pre_args[23], pre_args[24]
    nz, ny, nx = int(pre_args[26]), int(pre_args[27]), int(pre_args[28])
    phb3d, bx, by = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dalt = _as_tan_f64(tangents_in, 5, (nz, ny, nx))
    dqv = _as_tan_f64(tangents_in, 6, (nz, ny, nx))
    dkm = _as_tan_f64(tangents_in, 22, (nz, ny, nx))
    dd22 = _as_tan_f64(tangents_in, 23, (nz, ny, nx))
    dd12 = _as_tan_f64(tangents_in, 24, (nz, ny, nx))
    dt_in = _as_tan_f64(tangents_in, 25, (nz, ny + 1, nx))
    dt_out = cp.empty((nz, ny + 1, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny + 1, nz)
    _smag_fn("wrf_smag_hd_v_jvp")(
        grid, block,
        gargs + (
            dphp, dalt, dqv, km, dkm, d22, dd22, d12, dd12, dt_in, dt_out,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {25: dt_out}


def bwd_wrf_smag_hd_w(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    moist = int(pre_args[21])
    km = pre_args[22]
    nz, ny, nx = int(pre_args[24]), int(pre_args[25]), int(pre_args[26])
    phb3d, bx, by = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])

    cot_t = _as_cot_f64(cotangents_out, 23, (nz + 1, ny, nx))
    g_u = _get_grad_target(grads_in, 0, (nz, ny, nx + 1))
    g_v = _get_grad_target(grads_in, 1, (nz, ny + 1, nx))
    g_w = _get_grad_target(grads_in, 2, (nz + 1, ny, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_km = _get_grad_target(grads_in, 22, (nz, ny, nx))
    g_tend = _get_grad_target(grads_in, 23, (nz + 1, ny, nx))
    _get_grad_target(grads_in, 5, (nz, ny, nx))
    if moist:
        _get_grad_target(grads_in, 6, (nz, ny, nx))
    if cot_t is None:
        return
    g_tend += cot_t

    s13 = (nz + 1, ny, nx + 1)
    s23 = (nz + 1, ny + 1, nx)
    tau13_buf = cp.empty(s13, dtype=cp.float64)
    tau23_buf = cp.empty(s23, dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_hd_w_pre_tau")(
        grid2, block2,
        gargs + (
            km, tau13_buf, tau23_buf,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    sw = (nz + 1, ny, nx)
    c_divh, c_t13m, c_t23m, c_zxw, c_zyw, ardz_dir = [cp.empty(sw, dtype=cp.float64) for _ in range(6)]
    grid1, block1 = _grid3(nx, ny, nz + 1)
    _smag_fn("wrf_smag_hd_w_bwd_stage1_pretau")(
        grid1, block1,
        gargs + (
            tau13_buf, tau23_buf, cot_t, c_divh, c_t13m, c_t23m, c_zxw, c_zyw, ardz_dir,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    del tau13_buf, tau23_buf

    adef13, aravg13, akavg13 = [cp.empty(s13, dtype=cp.float64) for _ in range(3)]
    adef23, aravg23, akavg23 = [cp.empty(s23, dtype=cp.float64) for _ in range(3)]
    _smag_fn("wrf_smag_hd_w_bwd_stage2")(
        grid2, block2,
        gargs + (
            km, c_divh, c_t13m, c_t23m,
            adef13, aravg13, akavg13, adef23, aravg23, akavg23,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    c13_eff, c13_rz, c13_zx, c13_wavg, c13_what = [cp.empty(s13, dtype=cp.float64) for _ in range(5)]
    c23_eff, c23_rz, c23_zy, c23_wavg, c23_what = [cp.empty(s23, dtype=cp.float64) for _ in range(5)]
    _smag_fn("wrf_smag_hd_w_bwd_stage3_def")(
        grid2, block2,
        gargs + (
            adef13, adef23,
            c13_eff, c13_rz, c13_zx, c13_wavg, c13_what,
            c23_eff, c23_rz, c23_zy, c23_wavg, c23_what,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_rho = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_zx = cp.empty(s13, dtype=cp.float64)
    adj_zy = cp.empty(s23, dtype=cp.float64)
    adj_rdz = cp.empty(sw, dtype=cp.float64)
    _smag_fn("wrf_smag_hd_w_bwd_stage4_gather")(
        grid2, block2,
        gargs + (
            c_zxw, c_zyw, ardz_dir,
            aravg13, akavg13, aravg23, akavg23,
            c13_eff, c13_rz, c13_zx, c13_wavg, c13_what,
            c23_eff, c23_rz, c23_zy, c23_wavg, c23_what,
            g_u, g_v, g_w, g_km, adj_rho, adj_zx, adj_zy, adj_rdz,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_rho(pre_args, adj_rho, grads_in, moist, nz, ny, nx)
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, None, adj_rdz, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_hd_w(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    km = pre_args[22]
    nz, ny, nx = int(pre_args[24]), int(pre_args[25]), int(pre_args[26])
    phb3d, bx, by = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])
    du = _as_tan_f64(tangents_in, 0, (nz, ny, nx + 1))
    dv = _as_tan_f64(tangents_in, 1, (nz, ny + 1, nx))
    dw = _as_tan_f64(tangents_in, 2, (nz + 1, ny, nx))
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dalt = _as_tan_f64(tangents_in, 5, (nz, ny, nx))
    dqv = _as_tan_f64(tangents_in, 6, (nz, ny, nx))
    dkm = _as_tan_f64(tangents_in, 22, (nz, ny, nx))
    dt_in = _as_tan_f64(tangents_in, 23, (nz + 1, ny, nx))
    dt_out = cp.empty((nz + 1, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz + 1)
    _smag_fn("wrf_smag_hd_w_jvp")(
        grid, block,
        gargs + (
            du, dv, dw, dphp, dalt, dqv, km, dkm, dt_in, dt_out,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {23: dt_out}


def bwd_wrf_smag_flux_s(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    moist = int(pre_args[21])
    f, kh, thb = pre_args[22], pre_args[23], pre_args[24]
    full_theta, thb3d = int(pre_args[25]), int(pre_args[26])
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    phb3d, bx, by = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])

    cot_fx = _as_cot_f64(cotangents_out, 27, (nz, ny, nx + 1))
    cot_fy = _as_cot_f64(cotangents_out, 28, (nz, ny + 1, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_f = _get_grad_target(grads_in, 22, (nz, ny, nx))
    g_kh = _get_grad_target(grads_in, 23, (nz, ny, nx))
    _get_grad_target(grads_in, 5, (nz, ny, nx))
    if moist:
        _get_grad_target(grads_in, 6, (nz, ny, nx))
    if cot_fx is None and cot_fy is None:
        return

    sx = (nz, ny, nx + 1)
    sy = (nz, ny + 1, nx)
    ax_ravg, ax_kavg, ax_tzx, ax_rdzu, ax_sd, ax_swd = [cp.empty(sx, dtype=cp.float64) for _ in range(6)]
    ay_ravg, ay_kavg, ay_tzy, ay_rdzv, ay_sd, ay_swd = [cp.empty(sy, dtype=cp.float64) for _ in range(6)]
    grid1, block1 = _grid3(nx + 1, ny + 1, nz)
    _smag_fn("wrf_smag_flux_s_bwd_stage1")(
        grid1, block1,
        gargs + (
            f, kh, thb, np.int32(full_theta), np.int32(thb3d),
            cot_fx if cot_fx is not None else _NULL,
            cot_fy if cot_fy is not None else _NULL,
            ax_ravg, ax_kavg, ax_tzx, ax_rdzu, ax_sd, ax_swd,
            ay_ravg, ay_kavg, ay_tzy, ay_rdzv, ay_sd, ay_swd,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_rho = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_rdzw = cp.empty((nz, ny, nx), dtype=cp.float64)
    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_flux_s_bwd_stage2")(
        grid2, block2,
        gargs + (
            ax_ravg, ax_kavg, ax_tzx, ax_rdzu, ax_sd, ax_swd,
            ay_ravg, ay_kavg, ay_tzy, ay_rdzv, ay_sd, ay_swd,
            g_f, g_kh, adj_rho, adj_rdzw, adj_zx, adj_zy,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_rho(pre_args, adj_rho, grads_in, moist, nz, ny, nx)
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_flux_s(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    f, kh, thb = pre_args[22], pre_args[23], pre_args[24]
    full_theta, thb3d = int(pre_args[25]), int(pre_args[26])
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    phb3d, bx, by = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dalt = _as_tan_f64(tangents_in, 5, (nz, ny, nx))
    dqv = _as_tan_f64(tangents_in, 6, (nz, ny, nx))
    df = _as_tan_f64(tangents_in, 22, (nz, ny, nx))
    dkh = _as_tan_f64(tangents_in, 23, (nz, ny, nx))
    dfx = cp.empty((nz, ny, nx + 1), dtype=cp.float64)
    dfy = cp.empty((nz, ny + 1, nx), dtype=cp.float64)
    grid, block = _grid3(nx + 1, ny + 1, nz)
    _smag_fn("wrf_smag_flux_s_jvp")(
        grid, block,
        gargs + (
            dphp, dalt, dqv, f, df, kh, dkh, thb,
            np.int32(full_theta), np.int32(thb3d), dfx, dfy,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {27: dfx, 28: dfy}


def bwd_wrf_smag_hd_s(meta_launch, pre_args, cotangents_out, grads_in):
    gargs = _smag_grid_args(pre_args)
    fx, fy = pre_args[22], pre_args[23]
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    phb3d, bx, by = int(pre_args[28]), int(pre_args[29]), int(pre_args[30])

    cot_t = _as_cot_f64(cotangents_out, 24, (nz, ny, nx))
    g_php = _get_grad_target(grads_in, 3, (nz + 1, ny, nx))
    g_fx = _get_grad_target(grads_in, 22, (nz, ny, nx + 1))
    g_fy = _get_grad_target(grads_in, 23, (nz, ny + 1, nx))
    g_tend = _get_grad_target(grads_in, 24, (nz, ny, nx))
    if cot_t is None:
        return
    g_tend += cot_t

    sh = (nz, ny, nx)
    c_divh, c_h1, c_h2, c_zxm, c_zym, adj_rdzw = [cp.empty(sh, dtype=cp.float64) for _ in range(6)]
    grid1, block1 = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_hd_s_bwd_stage1")(
        grid1, block1,
        gargs + (
            fx, fy, cot_t, c_divh, c_h1, c_h2, c_zxm, c_zym, adj_rdzw,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )

    adj_zx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    adj_zy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    grid2, block2 = _grid3(nx + 1, ny + 1, nz + 1)
    _smag_fn("wrf_smag_hd_s_bwd_stage2")(
        grid2, block2,
        gargs + (
            c_divh, c_h1, c_h2, c_zxm, c_zym, g_fx, g_fy, adj_zx, adj_zy,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    _smag_backprop_metrics(gargs, adj_zx, adj_zy, adj_rdzw, None, g_php, nz, ny, nx, phb3d, bx, by)


def jvp_wrf_smag_hd_s(meta_launch, pre_args, tangents_in):
    gargs = _smag_grid_args(pre_args)
    fx, fy = pre_args[22], pre_args[23]
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    phb3d, bx, by = int(pre_args[28]), int(pre_args[29]), int(pre_args[30])
    dphp = _as_tan_f64(tangents_in, 3, (nz + 1, ny, nx))
    dfx = _as_tan_f64(tangents_in, 22, (nz, ny, nx + 1))
    dfy = _as_tan_f64(tangents_in, 23, (nz, ny + 1, nx))
    dt_in = _as_tan_f64(tangents_in, 24, (nz, ny, nx))
    dt_out = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz)
    _smag_fn("wrf_smag_hd_s_jvp")(
        grid, block,
        gargs + (
            dphp, fx, dfx, fy, dfy, dt_in, dt_out,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(phb3d), np.int32(bx), np.int32(by),
        ),
    )
    return {24: dt_out}


# ============================================================================
# 2. diff6.cu & diff6_seam.cu HANDLERS (3 kernels)
# ============================================================================

def bwd_diff6(meta_launch, pre_args, cotangents_out, grads_in):
    f, tend, mut = pre_args[0], pre_args[1], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv, msft = pre_args[6], pre_args[7], pre_args[8]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nys, nx, nxs = int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    variant, wstag = int(pre_args[19]), int(pre_args[20])
    i_lo, i_hi, j_lo, j_hi = int(pre_args[21]), int(pre_args[22]), int(pre_args[23]), int(pre_args[24])

    cot_t = _as_cot_f64(cotangents_out, 1, (nlev, nys, nxs))
    g_f = _get_grad_target(grads_in, 0, (nlev, nys, nxs))
    g_tend = _get_grad_target(grads_in, 1, (nlev, nys, nxs))
    g_mut = _get_grad_target(grads_in, 2, (ny, nx))
    if cot_t is None:
        return
    # Pass-through for tend += ...
    g_tend += cot_t

    sh = (nlev, nys, nxs)
    wx0, wx1, wy0, wy1 = [cp.empty(sh, dtype=cp.float64) for _ in range(4)]
    amx0, amx1, amy0, amy1 = [cp.empty(sh, dtype=cp.float64) for _ in range(4)]

    grid, block = _grid3(nxs, nys, nlev)
    _diff6_lbc_fn("diff6_bwd_stage1")(
        grid, block,
        (
            f, mut, c1, c2, phb, msfu, msfv, msft, cot_t,
            wx0, wx1, wy0, wy1, amx0, amx1, amy0, amy1,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs),
            np.int32(variant), np.int32(wstag),
            np.int32(i_lo), np.int32(i_hi), np.int32(j_lo), np.int32(j_hi),
            np.float64(_diff6_width()),
        ),
    )
    _diff6_lbc_fn("diff6_bwd_gather_f")(
        grid, block,
        (
            wx0, wx1, wy0, wy1, g_f,
            np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs),
        ),
    )
    grid2, block2 = _grid2(nx, ny)
    _diff6_lbc_fn("diff6_bwd_gather_mut")(
        grid2, block2,
        (
            amx0, amx1, amy0, amy1, c1, g_mut,
            np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs),
            np.int32(variant),
        ),
    )


def jvp_diff6(meta_launch, pre_args, tangents_in):
    f, mut = pre_args[0], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv, msft = pre_args[6], pre_args[7], pre_args[8]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nys, nx, nxs = int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    variant, wstag = int(pre_args[19]), int(pre_args[20])
    i_lo, i_hi, j_lo, j_hi = int(pre_args[21]), int(pre_args[22]), int(pre_args[23]), int(pre_args[24])

    df = _as_tan_f64(tangents_in, 0, (nlev, nys, nxs))
    dt_in = _as_tan_f64(tangents_in, 1, (nlev, nys, nxs))
    dmut = _as_tan_f64(tangents_in, 2, (ny, nx))
    dt_out = cp.empty((nlev, nys, nxs), dtype=cp.float64)
    grid, block = _grid3(nxs, nys, nlev)
    _diff6_lbc_fn("diff6_jvp")(
        grid, block,
        (
            f, df, dt_in, mut, dmut, c1, c2, phb, msfu, msfv, msft, dt_out,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs),
            np.int32(variant), np.int32(wstag),
            np.int32(i_lo), np.int32(i_hi), np.int32(j_lo), np.int32(j_hi),
            np.float64(_diff6_width()),
        ),
    )
    return {1: dt_out}


def bwd_diff6_seam_u(meta_launch, pre_args, cotangents_out, grads_in):
    f, mut = pre_args[0], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv = pre_args[6], pre_args[7]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nx = int(pre_args[14]), int(pre_args[15]), int(pre_args[16])
    h0, h1, bndc = int(pre_args[17]), int(pre_args[18]), int(pre_args[19])

    cot_t = _as_cot_f64(cotangents_out, 1, (nlev, ny, nx + 1))
    g_f = _get_grad_target(grads_in, 0, (nlev, ny, nx + 1))
    g_tend = _get_grad_target(grads_in, 1, (nlev, ny, nx + 1))
    g_mut = _get_grad_target(grads_in, 2, (ny, nx))
    if cot_t is None:
        return
    g_tend += cot_t

    nh = h1 - h0 + 1
    if nh <= 0:
        return
    wx0, wx1, wy0, wy1 = [cp.empty((nlev, nh), dtype=cp.float64) for _ in range(4)]
    amx0, amx1, amy0, amy1 = [cp.empty((nlev, nh), dtype=cp.float64) for _ in range(4)]
    grid1, block1 = (_cdiv(nh, 64), 1, nlev), (64, 1, 1)
    _diff6_lbc_fn("diff6_seam_u_bwd_stage1")(
        grid1, block1,
        (
            f, mut, c1, c2, phb, msfu, msfv, cot_t,
            wx0, wx1, wy0, wy1, amx0, amx1, amy0, amy1,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
            np.float64(_diff6_width()),
        ),
    )
    grid_f, block_f = _grid3(nx + 1, ny, nlev)
    _diff6_lbc_fn("diff6_seam_u_bwd_gather_f")(
        grid_f, block_f,
        (
            wx0, wx1, wy0, wy1, g_f,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
        ),
    )
    grid_m, block_m = _grid2(nx, ny)
    _diff6_lbc_fn("diff6_seam_u_bwd_gather_mut")(
        grid_m, block_m,
        (
            amx0, amx1, amy0, amy1, c1, g_mut,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
        ),
    )


def jvp_diff6_seam_u(meta_launch, pre_args, tangents_in):
    f, mut = pre_args[0], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv = pre_args[6], pre_args[7]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nx = int(pre_args[14]), int(pre_args[15]), int(pre_args[16])
    h0, h1, bndc = int(pre_args[17]), int(pre_args[18]), int(pre_args[19])
    df = _as_tan_f64(tangents_in, 0, (nlev, ny, nx + 1))
    dt_in = _as_tan_f64(tangents_in, 1, (nlev, ny, nx + 1))
    dmut = _as_tan_f64(tangents_in, 2, (ny, nx))
    dt_out = cp.empty((nlev, ny, nx + 1), dtype=cp.float64)
    grid, block = _grid3(nx + 1, ny, nlev)
    _diff6_lbc_fn("diff6_seam_u_jvp")(
        grid, block,
        (
            f, df, dt_in, mut, dmut, c1, c2, phb, msfu, msfv, dt_out,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
            np.float64(_diff6_width()),
        ),
    )
    return {1: dt_out}


def bwd_diff6_seam_v(meta_launch, pre_args, cotangents_out, grads_in):
    f, mut = pre_args[0], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv = pre_args[6], pre_args[7]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nx = int(pre_args[14]), int(pre_args[15]), int(pre_args[16])
    h0, h1, bndc = int(pre_args[17]), int(pre_args[18]), int(pre_args[19])

    cot_t = _as_cot_f64(cotangents_out, 1, (nlev, ny + 1, nx))
    g_f = _get_grad_target(grads_in, 0, (nlev, ny + 1, nx))
    g_tend = _get_grad_target(grads_in, 1, (nlev, ny + 1, nx))
    g_mut = _get_grad_target(grads_in, 2, (ny, nx))
    if cot_t is None:
        return
    g_tend += cot_t

    nh = h1 - h0 + 1
    if nh <= 0:
        return
    wx0, wx1, wy0, wy1 = [cp.empty((nlev, nh), dtype=cp.float64) for _ in range(4)]
    amx0, amx1, amy0, amy1 = [cp.empty((nlev, nh), dtype=cp.float64) for _ in range(4)]
    grid1, block1 = (_cdiv(nh, 64), 1, nlev), (64, 1, 1)
    _diff6_lbc_fn("diff6_seam_v_bwd_stage1")(
        grid1, block1,
        (
            f, mut, c1, c2, phb, msfu, msfv, cot_t,
            wx0, wx1, wy0, wy1, amx0, amx1, amy0, amy1,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
            np.float64(_diff6_width()),
        ),
    )
    grid_f, block_f = _grid3(nx, ny + 1, nlev)
    _diff6_lbc_fn("diff6_seam_v_bwd_gather_f")(
        grid_f, block_f,
        (
            wx0, wx1, wy0, wy1, g_f,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
        ),
    )
    grid_m, block_m = _grid2(nx, ny)
    _diff6_lbc_fn("diff6_seam_v_bwd_gather_mut")(
        grid_m, block_m,
        (
            amx0, amx1, amy0, amy1, c1, g_mut,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
        ),
    )


def jvp_diff6_seam_v(meta_launch, pre_args, tangents_in):
    f, mut = pre_args[0], pre_args[2]
    c1, c2, phb = pre_args[3], pre_args[4], pre_args[5]
    msfu, msfv = pre_args[6], pre_args[7]
    coef = np.float32(pre_args[9])
    mono, slopeopt = int(pre_args[10]), int(pre_args[11])
    dzthr_x, dzthr_y = np.float32(pre_args[12]), np.float32(pre_args[13])
    nlev, ny, nx = int(pre_args[14]), int(pre_args[15]), int(pre_args[16])
    h0, h1, bndc = int(pre_args[17]), int(pre_args[18]), int(pre_args[19])
    df = _as_tan_f64(tangents_in, 0, (nlev, ny + 1, nx))
    dt_in = _as_tan_f64(tangents_in, 1, (nlev, ny + 1, nx))
    dmut = _as_tan_f64(tangents_in, 2, (ny, nx))
    dt_out = cp.empty((nlev, ny + 1, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny + 1, nlev)
    _diff6_lbc_fn("diff6_seam_v_jvp")(
        grid, block,
        (
            f, df, dt_in, mut, dmut, c1, c2, phb, msfu, msfv, dt_out,
            coef, np.int32(mono), np.int32(slopeopt), dzthr_x, dzthr_y,
            np.int32(nlev), np.int32(ny), np.int32(nx),
            np.int32(h0), np.int32(h1), np.int32(bndc),
            np.float64(_diff6_width()),
        ),
    )
    return {1: dt_out}


# ============================================================================
# 3. lbc_state.cu & lbc_flow.cu HANDLERS (4 distinct functions = 8 census entries)
# ============================================================================

def bwd_install_mu_boundary(meta_launch, pre_args, cotangents_out, grads_in):
    dtbc = np.float32(pre_args[10])
    width, spec_zone = int(pre_args[11]), int(pre_args[12])
    ny, nx, frame_count = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])

    cot_mup = _as_cot_f64(cotangents_out, 0, (ny, nx))
    cot_old = _as_cot_f64(cotangents_out, 1, (frame_count,))
    g_mup = _get_grad_target(grads_in, 0, (ny, nx))
    g_w = _get_grad_target(grads_in, 2, pre_args[2].shape)
    g_wt = _get_grad_target(grads_in, 3, pre_args[3].shape)
    g_e = _get_grad_target(grads_in, 4, pre_args[4].shape)
    g_et = _get_grad_target(grads_in, 5, pre_args[5].shape)
    g_s = _get_grad_target(grads_in, 6, pre_args[6].shape)
    g_st = _get_grad_target(grads_in, 7, pre_args[7].shape)
    g_n = _get_grad_target(grads_in, 8, pre_args[8].shape)
    g_nt = _get_grad_target(grads_in, 9, pre_args[9].shape)
    if cot_mup is None and cot_old is None:
        return
    if cot_mup is None:
        cot_mup = cp.zeros((ny, nx), dtype=cp.float64)
    if cot_old is None:
        cot_old = cp.zeros((frame_count,), dtype=cp.float64)

    grid, block = _grid2(nx, ny)
    _diff6_lbc_fn("install_mu_boundary_bwd")(
        grid, block,
        (
            cot_mup, cot_old, g_mup,
            g_w, g_wt, g_e, g_et, g_s, g_st, g_n, g_nt,
            dtbc, np.int32(width), np.int32(spec_zone),
            np.int32(ny), np.int32(nx), np.int32(frame_count),
        ),
    )


def jvp_install_mu_boundary(meta_launch, pre_args, tangents_in):
    dtbc = np.float32(pre_args[10])
    width, spec_zone = int(pre_args[11]), int(pre_args[12])
    ny, nx, frame_count = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])
    dmup = _as_tan_f64(tangents_in, 0, (ny, nx))
    dw = _as_tan_f64(tangents_in, 2, pre_args[2].shape)
    dwt = _as_tan_f64(tangents_in, 3, pre_args[3].shape)
    de = _as_tan_f64(tangents_in, 4, pre_args[4].shape)
    det = _as_tan_f64(tangents_in, 5, pre_args[5].shape)
    ds = _as_tan_f64(tangents_in, 6, pre_args[6].shape)
    dst = _as_tan_f64(tangents_in, 7, pre_args[7].shape)
    dn = _as_tan_f64(tangents_in, 8, pre_args[8].shape)
    dnt = _as_tan_f64(tangents_in, 9, pre_args[9].shape)
    o_mup = cp.empty((ny, nx), dtype=cp.float64)
    o_old = cp.zeros((frame_count,), dtype=cp.float64)
    grid, block = _grid2(nx, ny)
    _diff6_lbc_fn("install_mu_boundary_jvp")(
        grid, block,
        (
            dmup, dw, dwt, de, det, ds, dst, dn, dnt, o_mup, o_old,
            dtbc, np.int32(width), np.int32(spec_zone),
            np.int32(ny), np.int32(nx), np.int32(frame_count),
        ),
    )
    return {0: o_mup, 1: o_old}


def bwd_finalize_state_field(meta_launch, pre_args, cotangents_out, grads_in):
    dtbc = np.float32(pre_args[21])
    width, spec_zone = int(pre_args[22]), int(pre_args[23])
    has_msf, thb_3d, kind = int(pre_args[24]), int(pre_args[25]), int(pre_args[26])
    nz, ny, nx = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])
    mny, mnx = int(pre_args[30]), int(pre_args[31])

    cot_t = _as_cot_f64(cotangents_out, 0, (nz, ny, nx))
    g_t = _get_grad_target(grads_in, 0, (nz, ny, nx))
    g_old = _get_grad_target(grads_in, 1, pre_args[1].shape)
    g_mup = _get_grad_target(grads_in, 3, (mny, mnx))
    g_w = _get_grad_target(grads_in, 13, pre_args[13].shape)
    g_wt = _get_grad_target(grads_in, 14, pre_args[14].shape)
    g_e = _get_grad_target(grads_in, 15, pre_args[15].shape)
    g_et = _get_grad_target(grads_in, 16, pre_args[16].shape)
    g_s = _get_grad_target(grads_in, 17, pre_args[17].shape)
    g_st = _get_grad_target(grads_in, 18, pre_args[18].shape)
    g_n = _get_grad_target(grads_in, 19, pre_args[19].shape)
    g_nt = _get_grad_target(grads_in, 20, pre_args[20].shape)
    if cot_t is None:
        return

    cot_m_new = cp.empty((nz, ny, nx), dtype=cp.float64)
    cot_m_old = cp.empty((nz, ny, nx), dtype=cp.float64)
    n_tot = nz * ny * nx
    _diff6_lbc_fn("finalize_state_field_bwd_stage1")(
        (_cdiv(n_tot, 256),), (256,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[6], pre_args[7], pre_args[8], pre_args[9],
            pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16],
            pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            cot_t, g_t, cot_m_new, cot_m_old,
            g_w, g_wt, g_e, g_et, g_s, g_st, g_n, g_nt,
            dtbc, np.int32(width), np.int32(spec_zone),
            np.int32(has_msf), np.int32(thb_3d), np.int32(kind),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(mny), np.int32(mnx),
        ),
    )

    grid2, block2 = _grid2(mnx, mny)
    _diff6_lbc_fn("lbc_gather_mup_and_old")(
        grid2, block2,
        (
            cot_m_new, cot_m_old, g_mup, g_old,
            np.int32(kind), np.int32(spec_zone),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(mny), np.int32(mnx),
        ),
    )


def jvp_finalize_state_field(meta_launch, pre_args, tangents_in):
    dtbc = np.float32(pre_args[21])
    width, spec_zone = int(pre_args[22]), int(pre_args[23])
    has_msf, thb_3d, kind = int(pre_args[24]), int(pre_args[25]), int(pre_args[26])
    nz, ny, nx = int(pre_args[27]), int(pre_args[28]), int(pre_args[29])
    mny, mnx = int(pre_args[30]), int(pre_args[31])
    dt = _as_tan_f64(tangents_in, 0, (nz, ny, nx))
    dold = _as_tan_f64(tangents_in, 1, pre_args[1].shape)
    dmup = _as_tan_f64(tangents_in, 3, (mny, mnx))
    dw = _as_tan_f64(tangents_in, 13, pre_args[13].shape)
    dwt = _as_tan_f64(tangents_in, 14, pre_args[14].shape)
    de = _as_tan_f64(tangents_in, 15, pre_args[15].shape)
    det = _as_tan_f64(tangents_in, 16, pre_args[16].shape)
    ds = _as_tan_f64(tangents_in, 17, pre_args[17].shape)
    dst = _as_tan_f64(tangents_in, 18, pre_args[18].shape)
    dn = _as_tan_f64(tangents_in, 19, pre_args[19].shape)
    dnt = _as_tan_f64(tangents_in, 20, pre_args[20].shape)
    out = cp.empty((nz, ny, nx), dtype=cp.float64)
    n_tot = nz * ny * nx
    _diff6_lbc_fn("finalize_state_field_jvp")(
        (_cdiv(n_tot, 256),), (256,),
        (
            pre_args[0], dt, pre_args[1], dold, pre_args[2], pre_args[3], dmup, pre_args[4],
            pre_args[6], pre_args[7], pre_args[8], pre_args[9],
            pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16],
            pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            dw, dwt, de, det, ds, dst, dn, dnt, out,
            dtbc, np.int32(width), np.int32(spec_zone),
            np.int32(has_msf), np.int32(thb_3d), np.int32(kind),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(mny), np.int32(mnx),
        ),
    )
    return {0: out}


def bwd_state_specified_relaxation(meta_launch, pre_args, cotangents_out, grads_in):
    """General handler covering ALL 5 shape-defined variants of state_specified_relaxation."""
    dtbc = np.float32(pre_args[28])
    width, spec_zone, relax_zone = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    apply_relax, clear_specified = int(pre_args[32]), int(pre_args[33])
    add_held, divide_msf = int(pre_args[34]), int(pre_args[35])
    has_msf, thb_3d, kind = int(pre_args[36]), int(pre_args[37]), int(pre_args[38])
    nz, ny, nx = int(pre_args[39]), int(pre_args[40]), int(pre_args[41])
    frame_count, relax_sides = int(pre_args[42]), int(pre_args[43])
    mny = ny - (1 if kind == LBC_V else 0)
    mnx = nx - (1 if kind == LBC_U else 0)

    cot_t = _as_cot_f64(cotangents_out, 0, (nz, ny, nx))
    g_t = _get_grad_target(grads_in, 0, (nz, ny, nx))
    g_held = _get_grad_target(grads_in, 1, (nz, ny, nx)) if add_held else _NULL
    g_mup = _get_grad_target(grads_in, 3, (mny, mnx))
    active_idx = _LBC_KIND_TO_ARG[kind]
    if active_idx is not None:
        active_field = pre_args[active_idx]
        g_active = _get_grad_target(grads_in, active_idx, (nz, ny, nx))
    else:
        active_field = _NULL
        g_active = _NULL
    g_w = _get_grad_target(grads_in, 18, pre_args[18].shape)
    g_wt = _get_grad_target(grads_in, 19, pre_args[19].shape)
    g_e = _get_grad_target(grads_in, 20, pre_args[20].shape)
    g_et = _get_grad_target(grads_in, 21, pre_args[21].shape)
    g_s = _get_grad_target(grads_in, 22, pre_args[22].shape)
    g_st = _get_grad_target(grads_in, 23, pre_args[23].shape)
    g_n = _get_grad_target(grads_in, 24, pre_args[24].shape)
    g_nt = _get_grad_target(grads_in, 25, pre_args[25].shape)
    if cot_t is None:
        return

    cot_mass = cp.empty((nz, ny, nx), dtype=cp.float64)
    grid, block = _grid3(nx, ny, nz)
    _diff6_lbc_fn("state_relax_bwd_field_and_mass")(
        grid, block,
        (
            pre_args[2], pre_args[3], active_field, pre_args[8],
            pre_args[11], pre_args[12], pre_args[13], pre_args[14],
            pre_args[15], pre_args[16], pre_args[17],
            pre_args[26], pre_args[27],
            cot_t, g_t, g_held, g_active, cot_mass,
            np.int32(width), np.int32(spec_zone), np.int32(relax_zone),
            np.int32(apply_relax), np.int32(clear_specified),
            np.int32(add_held), np.int32(divide_msf),
            np.int32(has_msf), np.int32(thb_3d), np.int32(kind),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(frame_count), np.int32(relax_sides),
        ),
    )

    if g_mup is not _NULL:
        grid_m, block_m = _grid2(mnx, mny)
        _diff6_lbc_fn("lbc_gather_mup_strip")(
            grid_m, block_m,
            (
                cot_mass, g_mup,
                np.int32(kind), np.int32(max(spec_zone, relax_zone)),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(mny), np.int32(mnx),
            ),
        )

    grid_sn, block_sn = _grid3(nx, width, nz)
    for target_side, gb, gbt in ((1, g_s, g_st), (2, g_n, g_nt)):
        _diff6_lbc_fn("state_relax_bwd_gather_sn")(
            grid_sn, block_sn,
            (
                pre_args[15], pre_args[26], pre_args[27], cot_t, gb, gbt,
                dtbc, np.int32(width), np.int32(spec_zone), np.int32(relax_zone),
                np.int32(apply_relax), np.int32(clear_specified), np.int32(divide_msf),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(frame_count), np.int32(relax_sides), np.int32(target_side),
            ),
        )

    grid_we, block_we = _grid3(width, ny, nz)
    for target_side, gb, gbt in ((3, g_w, g_wt), (4, g_e, g_et)):
        _diff6_lbc_fn("state_relax_bwd_gather_we")(
            grid_we, block_we,
            (
                pre_args[15], pre_args[26], pre_args[27], cot_t, gb, gbt,
                dtbc, np.int32(width), np.int32(spec_zone), np.int32(relax_zone),
                np.int32(apply_relax), np.int32(clear_specified), np.int32(divide_msf),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(frame_count), np.int32(relax_sides), np.int32(target_side),
            ),
        )


def jvp_state_specified_relaxation(meta_launch, pre_args, tangents_in):
    dtbc = np.float32(pre_args[28])
    width, spec_zone, relax_zone = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    apply_relax, clear_specified = int(pre_args[32]), int(pre_args[33])
    add_held, divide_msf = int(pre_args[34]), int(pre_args[35])
    has_msf, thb_3d, kind = int(pre_args[36]), int(pre_args[37]), int(pre_args[38])
    nz, ny, nx = int(pre_args[39]), int(pre_args[40]), int(pre_args[41])
    frame_count, relax_sides = int(pre_args[42]), int(pre_args[43])
    mny = ny - (1 if kind == LBC_V else 0)
    mnx = nx - (1 if kind == LBC_U else 0)

    dt_in = _as_tan_f64(tangents_in, 0, (nz, ny, nx))
    dheld = _as_tan_f64(tangents_in, 1, (nz, ny, nx)) if add_held else _NULL
    dmup = _as_tan_f64(tangents_in, 3, (mny, mnx))
    active_idx = _LBC_KIND_TO_ARG[kind]
    if active_idx is not None:
        active_field = pre_args[active_idx]
        dactive = _as_tan_f64(tangents_in, active_idx, (nz, ny, nx))
    else:
        active_field = _NULL
        dactive = _NULL
    dw = _as_tan_f64(tangents_in, 18, pre_args[18].shape)
    dwt = _as_tan_f64(tangents_in, 19, pre_args[19].shape)
    de = _as_tan_f64(tangents_in, 20, pre_args[20].shape)
    det = _as_tan_f64(tangents_in, 21, pre_args[21].shape)
    ds = _as_tan_f64(tangents_in, 22, pre_args[22].shape)
    dst = _as_tan_f64(tangents_in, 23, pre_args[23].shape)
    dn = _as_tan_f64(tangents_in, 24, pre_args[24].shape)
    dnt = _as_tan_f64(tangents_in, 25, pre_args[25].shape)
    out = cp.empty((nz, ny, nx), dtype=cp.float64)

    grid, block = _grid3(nx, ny, nz)
    _diff6_lbc_fn("state_relax_jvp")(
        grid, block,
        (
            dt_in, dheld, pre_args[2], pre_args[3], dmup,
            active_field, dactive, pre_args[8],
            pre_args[11], pre_args[12], pre_args[13], pre_args[14],
            pre_args[15], pre_args[16], pre_args[17],
            dw, dwt, de, det, ds, dst, dn, dnt,
            pre_args[26], pre_args[27], out,
            dtbc, np.int32(width), np.int32(spec_zone), np.int32(relax_zone),
            np.int32(apply_relax), np.int32(clear_specified),
            np.int32(add_held), np.int32(divide_msf),
            np.int32(has_msf), np.int32(thb_3d), np.int32(kind),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(frame_count), np.int32(relax_sides),
        ),
    )
    return {0: out}


def bwd_flow_dependent_batch(meta_launch, pre_args, cotangents_out, grads_in):
    u_flux, v_flux = pre_args[9], pre_args[10]
    nfield, spec_zone = int(pre_args[11]), int(pre_args[12])
    nz, ny, nx = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])

    grid, block = _grid3(nx, ny, nz)
    fn = _diff6_lbc_fn("flow_dependent_batch_bwd")
    for n in range(nfield):
        cot_n = _as_cot_f64(cotangents_out, n, (nz, ny, nx))
        g_n = _get_grad_target(grads_in, n, (nz, ny, nx))
        if cot_n is None:
            continue
        fn(
            grid, block,
            (cot_n, g_n, u_flux, v_flux, np.int32(spec_zone), np.int32(nz), np.int32(ny), np.int32(nx)),
        )


def jvp_flow_dependent_batch(meta_launch, pre_args, tangents_in):
    u_flux, v_flux = pre_args[9], pre_args[10]
    nfield, spec_zone = int(pre_args[11]), int(pre_args[12])
    nz, ny, nx = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])
    grid, block = _grid3(nx, ny, nz)
    fn = _diff6_lbc_fn("flow_dependent_batch_jvp")
    out = {}
    for n in range(nfield):
        dn = _as_tan_f64(tangents_in, n, (nz, ny, nx))
        on = cp.empty((nz, ny, nx), dtype=cp.float64)
        fn(grid, block, (dn, on, u_flux, v_flux, np.int32(spec_zone), np.int32(nz), np.int32(ny), np.int32(nx)))
        out[n] = on
    return out


# ============================================================================
# PUBLIC EXPORT REGISTRY
# ============================================================================
HANDLERS = {
    # smag2d.cu (8)
    "wrf_smag_deform": bwd_wrf_smag_deform,
    "wrf_smag2d_km": bwd_wrf_smag2d_km,
    "wrf_smag_km_bc": bwd_wrf_smag_km_bc,
    "wrf_smag_hd_u": bwd_wrf_smag_hd_u,
    "wrf_smag_hd_v": bwd_wrf_smag_hd_v,
    "wrf_smag_hd_w": bwd_wrf_smag_hd_w,
    "wrf_smag_flux_s": bwd_wrf_smag_flux_s,
    "wrf_smag_hd_s": bwd_wrf_smag_hd_s,
    # diff6.cu & diff6_seam.cu (3)
    "diff6": bwd_diff6,
    "diff6_seam_u": bwd_diff6_seam_u,
    "diff6_seam_v": bwd_diff6_seam_v,
    # lbc_state.cu & lbc_flow.cu (4 distinct functions = 8 census entries)
    "state_specified_relaxation": bwd_state_specified_relaxation,
    "install_mu_boundary": bwd_install_mu_boundary,
    "finalize_state_field": bwd_finalize_state_field,
    "flow_dependent_batch": bwd_flow_dependent_batch,
}

JVP_HANDLERS = {
    "wrf_smag_deform": jvp_wrf_smag_deform,
    "wrf_smag2d_km": jvp_wrf_smag2d_km,
    "wrf_smag_km_bc": jvp_wrf_smag_km_bc,
    "wrf_smag_hd_u": jvp_wrf_smag_hd_u,
    "wrf_smag_hd_v": jvp_wrf_smag_hd_v,
    "wrf_smag_hd_w": jvp_wrf_smag_hd_w,
    "wrf_smag_flux_s": jvp_wrf_smag_flux_s,
    "wrf_smag_hd_s": jvp_wrf_smag_hd_s,
    "diff6": jvp_diff6,
    "diff6_seam_u": jvp_diff6_seam_u,
    "diff6_seam_v": jvp_diff6_seam_v,
    "state_specified_relaxation": jvp_state_specified_relaxation,
    "install_mu_boundary": jvp_install_mu_boundary,
    "finalize_state_field": jvp_finalize_state_field,
    "flow_dependent_batch": jvp_flow_dependent_batch,
}
