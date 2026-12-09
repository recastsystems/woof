# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL, opt-in (``--compiled-dycore-kernels hoisted``; engine ``dycore_kernels="hoisted"``), off by default:
level-hoisted binary32 reverses of ten kernels of the v8.4.1 dry dynamical-core step, and the table of the
primal inputs each reverse reads (``PRIMAL_READ_INDICES``), with which host offload keeps only those inputs.

What it is: the same derivative as the gather reverses of ``mpas_v841_fast_gather`` for these kernels (the transpose
of hex's own forward kernel), laid out for speed: each thread holds 4 or 8 levels of one edge or cell, the mesh
tables are read once for those levels from edge-major copies, and the scatter to neighbours adds with atomicAdd.

What it is not:
  - not binary64: the gradient type must be f32 (``grad_dtype`` float32) and the primal arithmetic f32; with any other
    gradient type ``dispatch`` declines every kernel, and the engine refuses the option before it records;
  - not bit-repeatable: atomicAdd's order is not fixed, so two runs of the same reverse differ in their last bits;
  - not byte-equal to the gather reverses: the sums are formed in another order and in binary32.

Not here: theta_finish_corrected_chunk_v841_f32. Its hoisted reverse ran slower than its gather reverse (1.315 against
1.019 ms a call, 120 km, 45 levels, sm_120, 7 Dec 2026), so the gather reverse runs it.

A launch the hoisted kernels do not cover (another kernel; more than 8 tracers in a transport edge-value launch; more
than 64 levels in the column sweep; more than 10 edges a cell in the standard transport finish) returns False and
runs the gather reverse as before.
"""
from __future__ import annotations

import pathlib
from typing import Any, Callable

import cupy as cp
import numpy as np

from . import mpas_v841_fast_gather as fast_gather

AD_DIR = pathlib.Path(__file__).resolve().parent
SOURCE = AD_DIR / "mpas_v841_hoisted_ad.cu"
#: NVRTC options: binary32 with contraction, as the gather reverses' f32 build (``mpas_v841_fast_gather._compile_opts``)
COMPILE_OPTIONS = ("--std=c++17", "--fmad=true")

#: the forward kernels that have a hoisted reverse -> the name of that reverse in ``mpas_v841_hoisted_ad.cu``
HOISTED_KERNELS: dict[str, str] = {
    "theta_edge_flux_hoist_f32": "hoist_theta_edge_flux_ad",
    "w_edge_flux_hoist_f32": "hoist_w_edge_flux_ad",
    "vector_momentum_hoist_v841_f32": "hoist_vector_momentum_ad",
    "transport_edge_values_hoist_v841": "hoist_transport_edge_values_ad",
    "transport_edge_values_mono_hoist_v841": "hoist_transport_edge_values_mono_ad",
    "acoustic_column_post_w_v841": "hoist_acoustic_column_post_w_ad",
    "acoustic_column_sweep_v841": "hoist_acoustic_column_sweep_ad",
    "pv_apvm_v841_f32": "hoist_pv_apvm_ad",
    "recover_terrain_w_f32": "hoist_recover_terrain_w_ad",
    "transport_standard_finish_elem_v841": "hoist_transport_std_finish_ad",
}

#: kernel -> the argument indices whose PRIMAL VALUES its reverse reads, the hoisted reverse and the gather reverse it
#: falls back to alike. With ``dycore_kernels="hoisted"`` and host offload, an input of a listed kernel that a recorded
#: kernel wrote (a dynamic input) is copied to the host only when its index is listed; every other dynamic input is
#: kept as its identity alone (the gradient is still accumulated into it). Static geometry is kept on the card as
#: before, and a kernel that is not listed keeps every input as before.
#: THE BREAKAGE A WRONG ROW WOULD CAUSE: a reverse that reads an input this table leaves out gets the input's identity
#: instead of its values. That is caught, never read stale: a launch raises (an identity is not an array), and
#: ``tests/test_ad_compiled_hoisted_gpu.py`` runs the real step with every left-out input replaced by NaN
#: (``prune_poison``) and fails on any NaN in the gradient, and compares the pruned gradient with the unpruned one.
PRIMAL_READ_INDICES: dict[str, frozenset[int]] = {
    # linear in their dynamic inputs: the reverse reads none of them
    "add_pair_inplace_f32": frozenset(),
    "acoustic_prepare_v841": frozenset(),
    "finish_chunk_v841_f32": frozenset(),
    "vertical_u_finish_f32": frozenset(),
    "split_flux_first_v841_f32": frozenset(),
    "split_flux_add_v841_f32": frozenset(),
    "enforce_rw_endpoints_v841_f32": frozenset(),
    "tendency_w_to_omega": frozenset({7}),
    # (nlev, nedges, ncells, sstep, dts, grav, rgas, cp, coe, inv_dc, zz, exner[11], cqu[12], zxu[13], tend_ru,
    #  rho_pp, rtheta_pp[16], ru_p, ru_avg)
    "acoustic_ru_v841": frozenset({11, 12, 13, 16}),
    # (..., theta_m[11], rdzw, cofrz[13], coftz[14], ewm, ru_p[16], rw_p[17], rho_pp, rtheta_pp, tend_rho, tend_rt, ...)
    "acoustic_rs_ts_chunk_v841": frozenset({11, 13, 14, 16, 17}),
    # (..., zz, tend_rw, rs[5], ts[6], cofwr[7], cofwz[8], cofwt[9], etp, etm, ewm, rw_p, rho_pp[14], rtheta_pp[15], ww_avg)
    "acoustic_column_pre_v841": frozenset({5, 6, 7, 8, 9, 14, 15}),
    # (..., zz, rho_zz[4], fzm, fzp, dss, w[8], rw, rw_save, ewp, rw_p, ww_avg)
    "acoustic_column_post_w_v841": frozenset({4, 8}),
    # (theta_m[0], rtheta_pp[1], rtheta_pp_old[2], coe, spec_mask, ..., ru_p)
    "divergence_damping_f32": frozenset({0, 1, 2}),
    # (..., u[4], rho_edge[5], pv_edge[6], kinetic[7], mass_div[8], ..., initial_tendency, ...)
    "vector_momentum_hoist_v841_f32": frozenset({4, 5, 6, 7, 8}),
    # (..., stage, velocity[7], adv, adv3, ...)
    "transport_edge_values_hoist_v841": frozenset({7}),
    # (u[0], v[1], pv_v[2], pv_c[3], ..., pv_edge, ...)
    "pv_apvm_v841_f32": frozenset({0, 1, 2, 3}),
    # (..., edge_flux, vflux, ru[11], ru_saved[12], theta_saved[13], ...)
    "theta_finish_corrected_chunk_v841_f32": frozenset({11, 12, 13}),
    # (..., w[5], ru[6], ...)
    "w_edge_flux_hoist_f32": frozenset({5, 6}),
    # (..., theta[6], theta_saved[7], ru[8], ru_saved[9], ...)
    "theta_edge_flux_hoist_f32": frozenset({6, 7, 8, 9}),
}

_MODS: dict[int, cp.RawModule] = {}
_FNS: dict[tuple[int, str], Any] = {}


def _fn(name: str):
    dev = int(cp.cuda.Device().id)
    fn = _FNS.get((dev, name))
    if fn is None:
        mod = _MODS.get(dev)
        if mod is None:
            mod = cp.RawModule(code=SOURCE.read_text(encoding="utf-8"), options=COMPILE_OPTIONS, backend="nvrtc")
            _MODS[dev] = mod
        fn = mod.get_function(name)
        _FNS[(dev, name)] = fn
    return fn


def release_module_state() -> None:
    """Drop the compiled module and its functions (the engine calls this when it closes)."""
    _FNS.clear()
    _MODS.clear()


def _g1d(n: int, b: int = 256):
    return (((int(n) + b - 1) // b),), (b,)


class HoistedDycoreKernels:
    """The hoisted reverses of one engine, with the edge-major copies of the static tables they read.

    ``is_temporary(arr)`` says whether an argument is a temporary the reverse made (a host-offloaded input brought
    back for this launch): its edge-major copy is made for the launch and not kept. Every other table argument is
    the engine's own static mesh array; its copy is kept, holding the array itself, so its pointer cannot be reused
    while the copy is kept, until ``close``."""

    def __init__(self, is_temporary: Callable[[Any], bool] | None = None) -> None:
        self._is_temporary = is_temporary or (lambda _a: False)
        self._t: dict[tuple[int, int, tuple[int, ...], tuple[int, ...]], tuple[cp.ndarray, cp.ndarray]] = {}
        self.hits: dict[str, int] = {}

    def close(self) -> None:
        self._t.clear()
        self.hits.clear()

    def _edge_major(self, arr: cp.ndarray) -> cp.ndarray:
        """A contiguous (W, N) copy of a (N, W) table."""
        if self._is_temporary(arr):
            return cp.ascontiguousarray(arr.T)
        key = (int(arr.device.id), int(arr.data.ptr), tuple(arr.shape), tuple(arr.strides))
        hit = self._t.get(key)
        if hit is None or hit[0] is not arr:
            hit = (arr, cp.ascontiguousarray(arr.T))
            self._t[key] = hit
        return hit[1]

    def dispatch(self, kname: str, kargs: list[Any], cots: dict[int, cp.ndarray], add_grad_fn, grad_view_fn, *,
                 grad_dtype=cp.float32) -> bool:
        """Run the hoisted reverse of one recorded launch; False when it does not cover the launch."""
        if kname not in HOISTED_KERNELS or cp.dtype(grad_dtype) != cp.float32:
            return False
        ran = self._run(kname, kargs, cots, add_grad_fn, grad_view_fn)
        if ran:
            self.hits[kname] = self.hits.get(kname, 0) + 1
        return ran

    def _run(self, kname, kargs, cots, add_grad_fn, grad_view_fn) -> bool:   # noqa: C901 (one branch a kernel)
        f32 = cp.float32
        dg = fast_gather._DirectGradCtx(grad_view_fn, add_grad_fn, f32)

        def cot(idx: int, shape: tuple[int, ...]) -> cp.ndarray:
            return fast_gather._cot_g(cots, idx, shape, f32)

        fn = _fn(HOISTED_KERNELS[kname])
        i32 = np.int32
        null = np.uint64(0)

        if kname == "theta_edge_flux_hoist_f32":
            nlev, ncells, nedges, width, rk_step = (int(kargs[i]) for i in range(5))
            gy = cot(16, (nlev, nedges))
            g_th = dg.buf(kargs[6])
            g_ths = dg.buf(kargs[7]) if rk_step > 1 else null
            g_ru = dg.buf(kargs[8])
            g_rus = dg.buf(kargs[9]) if rk_step > 1 else null
            g, b = _g1d(((nlev + 7) // 8) * nedges)
            fn(g, b, (i32(nlev), i32(ncells), i32(nedges), i32(width), i32(rk_step), np.float32(kargs[5]),
                      kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11],
                      self._edge_major(kargs[12]), self._edge_major(kargs[13]), kargs[14],
                      self._edge_major(kargs[15]), gy, g_th, g_ths, g_ru, g_rus))
            dg.flush()
            return True

        if kname == "w_edge_flux_hoist_f32":
            nlev, ncells, nedges, width = (int(kargs[i]) for i in range(4))
            gy = cot(13, (nlev + 1, nedges))
            g_w = dg.buf(kargs[5])
            g_ru = dg.buf(kargs[6])
            g, b = _g1d(((nlev - 1 + 7) // 8) * nedges)
            fn(g, b, (i32(nlev), i32(ncells), i32(nedges), i32(width), np.float32(kargs[4]),
                      kargs[5], kargs[6], kargs[7], kargs[8], self._edge_major(kargs[9]), self._edge_major(kargs[10]),
                      kargs[11], self._edge_major(kargs[12]), gy, g_w, g_ru))
            dg.flush()
            return True

        if kname == "vector_momentum_hoist_v841_f32":
            nlev, ncells, nedges, max_edges2 = (int(kargs[i]) for i in range(4))
            has_init = int(kargs[17])
            gy = cot(18, (nlev, nedges))
            g_u, g_re, g_pv, g_ke, g_md = (dg.buf(kargs[i]) for i in (4, 5, 6, 7, 8))
            g_init = dg.buf(kargs[16]) if (has_init and hasattr(kargs[16], "shape")) else null
            g, b = _g1d(((nlev + 3) // 4) * nedges)
            fn(g, b, (i32(nlev), i32(ncells), i32(nedges), i32(max_edges2), i32(has_init),
                      kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], self._edge_major(kargs[10]),
                      kargs[11], self._edge_major(kargs[12]), kargs[13], kargs[14], kargs[15],
                      gy, g_u, g_re, g_pv, g_ke, g_md, g_init))
            dg.flush()
            return True

        if kname in ("transport_edge_values_hoist_v841", "transport_edge_values_mono_hoist_v841"):
            ntr, nlev, ncells, nedges = (int(kargs[i]) for i in range(4))
            if ntr > 8:   # the kernel holds at most 8 tracers' cotangents in registers
                return False
            gy = cot(12, (ntr, nlev, nedges))
            g_st = dg.buf(kargs[6])
            g, b = _g1d(((nlev + 3) // 4) * nedges)
            if kname == "transport_edge_values_hoist_v841":
                fn(g, b, (i32(ntr), i32(nlev), i32(ncells), i32(nedges), np.float32(kargs[5]),
                          kargs[10], kargs[11], kargs[7], kargs[8], kargs[9], gy, g_st))
            else:
                g_vel = dg.buf(kargs[7])
                fn(g, b, (i32(ntr), i32(nlev), i32(ncells), i32(nedges), np.float32(kargs[5]),
                          kargs[10], kargs[11], kargs[6], kargs[7], kargs[8], kargs[9], gy, g_st, g_vel))
            dg.flush()
            return True

        if kname == "acoustic_column_post_w_v841":
            nlev, ncells = int(kargs[0]), int(kargs[1])
            zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp = kargs[3:12]
            gy_rw = cot(12, (nlev + 1, ncells))
            gy_ww = cot(13, (nlev + 1, ncells))
            g_rho, g_w, g_rw, g_rws, g_rwp, g_ww = (dg.buf(a) for a in (rho_zz, w, rw, rw_save, kargs[12], kargs[13]))
            g, b = _g1d((nlev + 1) * ncells)
            fn(g, b, (i32(nlev), i32(ncells), np.float32(kargs[2]), zz, rho_zz, fzm, fzp, dss, w, ewp,
                      gy_rw, gy_ww, g_rho, g_w, g_rw, g_rws, g_rwp, g_ww))
            dg.flush()
            return True

        if kname == "acoustic_column_sweep_v841":
            nlev, ncells = int(kargs[0]), int(kargs[1])
            if nlev > 64:   # the kernel keeps a column of at most 65 interfaces in registers
                return False
            a_tri, alpha_tri, gamma_tri, rw_p = kargs[3:7]
            gy = cot(6, (nlev + 1, ncells))
            g_a, g_al, g_gm, g_rw = (dg.buf(a) for a in (a_tri, alpha_tri, gamma_tri, rw_p))
            g, b = _g1d(ncells)
            fn(g, b, (i32(nlev), i32(ncells), np.float32(kargs[2]), a_tri, alpha_tri, gamma_tri, rw_p, gy,
                      g_a, g_al, g_gm, g_rw))
            dg.flush()
            return True

        if kname == "pv_apvm_v841_f32":
            nlev, ncells, nedges, nverts = (int(kargs[i]) for i in (9, 10, 11, 12))
            gy_pve = cot(13, (nlev, nedges))
            gy_gn = cot(14, (nlev, nedges)) if 14 in cots else null
            gy_gt = cot(15, (nlev, nedges)) if 15 in cots else null
            g_u, g_v, g_pvv, g_pvc, g_pve = (dg.buf(kargs[i]) for i in (0, 1, 2, 3, 13))
            g, b = _g1d(((nlev + 7) // 8) * nedges)
            fn(g, b, (i32(nlev), i32(ncells), i32(nedges), i32(nverts), np.float32(kargs[8]),
                      kargs[0], kargs[1], kargs[2], kargs[3], kargs[4], kargs[5], kargs[6], kargs[7],
                      gy_pve, gy_gn, gy_gt, g_u, g_v, g_pvv, g_pvc, g_pve))
            dg.flush()
            return True

        if kname == "recover_terrain_w_f32":
            nlev, ncells, nedges, max_edges = (int(kargs[i]) for i in (12, 13, 14, 15))
            gy = cot(11, (nlev + 1, ncells))
            g_rho, g_ru, g_rw = (dg.buf(kargs[i]) for i in (0, 1, 2))
            g, b = _g1d(nlev * ncells)
            fn(g, b, (i32(nlev), i32(ncells), i32(nedges), i32(max_edges),
                      np.float32(kargs[16]), np.float32(kargs[17]), np.float32(kargs[18]),
                      kargs[0], kargs[1], kargs[2], kargs[3], kargs[4], kargs[5],
                      self._edge_major(kargs[6]), kargs[7], self._edge_major(kargs[8]), kargs[9], kargs[10], gy,
                      g_rho, g_ru, g_rw))
            dg.flush()
            return True

        if kname == "transport_standard_finish_elem_v841":
            ntr, nlev, ncells, nedges, max_edges = (int(kargs[i]) for i in range(5))
            if max_edges > 10:   # the kernel holds at most 10 edges of a cell
                return False
            gy = cot(18, (ntr, nlev, ncells))
            g_old, g_ro, g_td, g_src, g_vf, g_vel, g_ev = (dg.buf(kargs[i]) for i in (14, 15, 16, 17, 12, 10, 11))
            g, b = _g1d(nlev * ncells)
            fn(g, b, (i32(ntr), i32(nlev), i32(ncells), i32(nedges), np.float32(kargs[5]),
                      kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13],
                      kargs[14], kargs[15], kargs[16], kargs[17], gy,
                      g_old, g_ro, g_td, g_src, g_vf, g_vel, g_ev))
            dg.flush()
            return True

        return False
