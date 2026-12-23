#!/usr/bin/env python3
"""Tuned Pure-FP32 Zero-Atomic SOA Gather + Fused Acoustic Column + Dead-Tape-Pruned Dycore AD.

Verified invariants for Blackwell sm_120 (RTX PRO 6000) / sm_103 (B300):
  - 0 .f64 PTX instructions (ptx_zero_f64_verified == True)
  - 0 atomicAdd sites in active gather kernels (100% bitwise deterministic)
  - 0 wengert_hits, 0 host_snap_spills (complete 77-kernel PRIMAL_READ_INDICES + frozen-FCT pruning)

A/B Environment Toggles (default ON = "1", the fused acoustic column OFF):
  - WOOF_ZERO_ATOMIC_GATHER=1 : Use 36 pure-FP32 zero-atomic SOA gather kernels (all 11 former scatter
                                kernels + 3 live-profiled bonus kernels: vertical_u_flux, tendency_w_to_omega,
                                recover_edge_velocity + exact zero-primal FCT kernels).
  - WOOF_FUSED_ACOUSTIC_COL=1 : Peephole-fuse consecutive acoustic_column_{pre,sweep,post_w,post_rt}
                                into 1 column-resident kernel (48 -> 12 launches/step). Default "0": its gradient
                                is not word for word that of the four kernels, and it cannot run in a step
                                taped in windows, so with it on the analysis depends on the free card memory.
  - WOOF_DEAD_TAPE_PRUNE=1    : Complete 77-kernel PRIMAL_READ_INDICES + acoustic_ru sstep==1 frozenset()
                                + frozen-FCT dead-tape & branch-output pruning + exact fct_finish identity.
"""
from __future__ import annotations

import os
import pathlib
import time
from typing import Any, Callable, Dict, FrozenSet, Optional, Tuple

import cupy as cp
import numpy as np

from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fast_gather
from woof.hex.ad.compiled.engine import (
    NOOP_KERNELS,
    _BufToken,
    _FWD_BRANCH_OUT_INDICES,
    canonical_kernel,
)
from .hbm_adjoint_engine import (
    HbmFirstCompiledAdjointEngine, _HbmSnap, _Recompute, _RecomputedSnap, _TW_SKIPPED, tape_dedup_on,
    tape_recompute_on, zero_snapshot,
)
from .soa_gather_tables import (
    COMPLETE_PRIMAL_READ_INDICES,
    FROZEN_FCT_SKIP_BRANCH_OUTS,
    LEGACY_PRIMAL_READ_INDICES,
    PRIMAL_READ_INDICES_FROZEN_FCT,
    SoaGatherMeshCache,
    WorkspaceArena,
)

# Public export (complete 77-kernel table by default)
PRIMAL_READ_INDICES: Dict[str, FrozenSet[int]] = COMPLETE_PRIMAL_READ_INDICES

#: The five FCT kernels of the monotonic scalar transport whose reverse can hold the flux limiter fixed.
FCT_LIMITER_KERNELS: FrozenSet[str] = frozenset({
    "fct_minmax_source_elem_v841", "fct_vertical_low_order_v841", "fct_horizontal_low_order_scale_elem_v841",
    "fct_limit_horizontal_elem_v841", "fct_limit_vertical_elem_v841",
})
#: The kernel that forms the limiter's bounds: each cell's least and greatest value over itself and its neighbours.
FCT_BOUNDS_KERNELS: FrozenSet[str] = frozenset({"fct_minmax_source_elem_v841"})


def fct_held_kernels(freeze_weights: bool, hold_bounds: bool) -> FrozenSet[str]:
    """The FCT kernels whose reverse holds the limiter along the trajectory: all five when its weights are held
    (``freeze_fct_limiter_ad``), the bounds kernel alone when only its bounds are (``hold_fct_bounds_ad``).

    With the bounds held, the reverse leaves out the derivative of each cell's least and greatest neighbouring
    value, which it gives whole to the one neighbour that holds it. THE BREAKAGE THIS PREVENTS (a 15-minute
    window of a summer storm, 129,042 cells, surface stations only): the first gradient read 181,345 along its own
    direction against centred differences of 78,600 to 81,500 at steps 0.1 to 3, one rain-shaft column's vapour
    gradient 7.2e8 against 6.3e5 elsewhere; with the bounds held 118,911 against 119,269 at step 0.3 (3.0e-3)."""
    if freeze_weights:
        return FCT_LIMITER_KERNELS
    return FCT_BOUNDS_KERNELS if hold_bounds else frozenset()

_CU_PATH = pathlib.Path(__file__).resolve().parent / "uf_zero_atomic_gather_ad.cu"


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def _exact_on(name: str) -> bool:
    """An exact speed change of the dynamics reverse (its gradients word for word those without it): on unless its own
    switch or WOOF_RDA_DYN_EXACT is 0. Read at each use, so a run can compare both on the same inputs."""
    return _env_flag("WOOF_RDA_DYN_EXACT", True) and _env_flag(name, True)


def _g1d(n: int, b: int = 256) -> Tuple[Tuple[int], Tuple[int]]:
    return (((int(n) + b - 1) // b,), (b,))


def _c_strides(shape: Tuple[int, ...], itemsize: int) -> Tuple[int, ...]:
    """The strides of a C-ordered array of this shape (bytes)."""
    st, acc = [], int(itemsize)
    for d in reversed(tuple(shape)):
        st.append(acc)
        acc *= max(int(d), 1)
    return tuple(reversed(st))


class _FastGradCtx(fast_gather._DirectGradCtx):
    """_DirectGradCtx with first-write overwrite (`cp.empty` + `accum=0`) support for zero-atomic gather."""

    __slots__ = ("_fast_empty_fn", "overwrite_hits")

    def __init__(
        self,
        grad_view_fn,
        add_grad_fn,
        grad_dtype=cp.float32,
        fast_empty_fn: Optional[Callable[[Any], Optional[Tuple[cp.ndarray, bool]]]] = None,
    ) -> None:
        super().__init__(grad_view_fn, add_grad_fn, grad_dtype)
        self._fast_empty_fn = fast_empty_fn
        self.overwrite_hits = 0

    def buf_mode(self, arr: Any, *, allow_overwrite: bool = True) -> Tuple[cp.ndarray, int]:
        """Return `(buf, accum_flag)` where `accum_flag == 0` enables direct `=` overwrite (0 memset, 0 zero-read)."""
        if allow_overwrite and self._fast_empty_fn is not None:
            res = self._fast_empty_fn(arr)
            if res is not None:
                gv, is_fresh = res
                if (
                    isinstance(gv, cp.ndarray)
                    and gv.flags.c_contiguous
                    and gv.dtype == self._dtype
                    and gv.shape == arr.shape
                    and int(gv.data.ptr) % int(self._dtype.itemsize) == 0
                    and int(gv.device.id) == fast_gather._device_of(arr)
                ):
                    s, e = self._byte_span(gv)
                    if not self._overlaps(s, e):
                        self._reserved.append((s, e))
                        if is_fresh:
                            self.overwrite_hits += 1
                            return gv, 0
                        return gv, 1
                if is_fresh and isinstance(gv, cp.ndarray):
                    gv[...] = 0.0
        return self.buf(arr), 1


class LevelHoistedDycoreKernelSuite:
    """Pure-FP32 Zero-Atomic SOA Gather + Fused Acoustic Column + Pruned-FCT CUDA Kernel Suite."""

    def __init__(
        self,
        *,
        zero_atomic_gather: Optional[bool] = None,
        fused_acoustic_col: Optional[bool] = None,
        dead_tape_prune: Optional[bool] = None,
    ) -> None:
        self.zero_atomic_gather = (
            _env_flag("WOOF_ZERO_ATOMIC_GATHER", True) if zero_atomic_gather is None else bool(zero_atomic_gather)
        )
        self.fused_acoustic_col = (
            _env_flag("WOOF_FUSED_ACOUSTIC_COL", False) if fused_acoustic_col is None else bool(fused_acoustic_col)
        )
        self.dead_tape_prune = (
            _env_flag("WOOF_DEAD_TAPE_PRUNE", True) if dead_tape_prune is None else bool(dead_tape_prune)
        )

        self.source = _CU_PATH.read_text(encoding="utf-8")
        self.mod = cp.RawModule(code=self.source, options=("-std=c++17",))
        self.fns: Dict[str, Any] = {
            # Acoustic substep (previously DEAD CODE -> fell back to LPT=1 atomic scatter!)
            "acoustic_ru_edge":       self.mod.get_function("uf_acoustic_ru_gather_edge_ad"),
            "acoustic_ru_cell":       self.mod.get_function("uf_acoustic_ru_gather_cell_ad"),
            "divergence_damping":     self.mod.get_function("uf_divergence_damping_gather_cell_ad"),
            "acoustic_rs_ts_edge":    self.mod.get_function("uf_acoustic_rs_ts_gather_edge_ad"),
            "acoustic_rs_ts_cell":    self.mod.get_function("uf_acoustic_rs_ts_gather_cell_ad"),
            # Fused 4-kernel acoustic column AD + standalone fallbacks
            "acoustic_col_fused":     self.mod.get_function("uf_acoustic_column_fused_ad"),
            "acoustic_post_w":        self.mod.get_function("uf_acoustic_column_post_w_ad"),
            "acoustic_sweep":         self.mod.get_function("uf_acoustic_column_sweep_ad"),
            "acoustic_sweep2":        self.mod.get_function("uf_acoustic_column_sweep2_ad"),
            "acoustic_col_chain":     self.mod.get_function("uf_acoustic_column_chain_ad"),
            "acoustic_coef_col":      self.mod.get_function("uf_acoustic_coefficients_col_ad"),
            "acoustic_coef_lev":      self.mod.get_function("uf_acoustic_coefficients_lev_ad"),
            # RK3 momentum / theta / w / pv / terrain
            "vector_mom_edge":        self.mod.get_function("uf_vector_momentum_gather_edge_ad"),
            "vector_mom_cell":        self.mod.get_function("uf_vector_momentum_gather_cell_ad"),
            "theta_ef_edge":          self.mod.get_function("uf_theta_edge_flux_gather_edge_ad"),
            "theta_ef_cell":          self.mod.get_function("uf_theta_edge_flux_gather_cell_ad"),
            "w_ef_edge":              self.mod.get_function("uf_w_edge_flux_gather_edge_ad"),
            "w_ef_cell":              self.mod.get_function("uf_w_edge_flux_gather_cell_ad"),
            "pv_apvm_edge":           self.mod.get_function("uf_pv_apvm_gather_edge_ad"),
            "pv_apvm_cell":           self.mod.get_function("uf_pv_apvm_gather_cell_ad"),
            "pv_apvm_vert":           self.mod.get_function("uf_pv_apvm_gather_vert_ad"),
            "theta_fc_edge":          self.mod.get_function("uf_theta_finish_corr_gather_edge_ad"),
            "theta_fc_cell":          self.mod.get_function("uf_theta_finish_corr_gather_cell_ad"),
            "recover_tw_cell":        self.mod.get_function("uf_recover_terrain_w_gather_cell_ad"),
            "recover_tw_edge":        self.mod.get_function("uf_recover_terrain_w_gather_edge_ad"),
            # Scalar transport & exact pruned-primal / frozen-FCT kernels
            "transport_ev_cell":      self.mod.get_function("uf_transport_edge_values_gather_cell_ad"),
            "transport_mono_vel":     self.mod.get_function("uf_transport_mono_vel_gather_edge_ad"),
            "transport_std_cell":     self.mod.get_function("uf_transport_std_finish_gather_cell_vflux_ad"),
            "transport_std_edge":     self.mod.get_function("uf_transport_std_finish_gather_edge_ad"),
            "fct_horiz_linear":       self.mod.get_function("uf_fct_horiz_mass_linear_ad"),
            "fct_source_only":        self.mod.get_function("uf_fct_source_only_ad"),
            "fct_vert_frozen":        self.mod.get_function("uf_fct_vertical_low_order_frozen_ad"),
            "fct_finish_cell":        self.mod.get_function("uf_fct_finish_fast_cell_vflux_ad"),
            "fct_finish_edge":        self.mod.get_function("uf_fct_finish_fast_edge_ad"),
            # 3 Live-profiled bonus LPT=8 SOA kernels (175.9 ms/step -> ~45 ms/step!)
            "vert_u_flux_u":          self.mod.get_function("uf_vertical_u_flux_gather_u_ad"),
            "vert_u_flux_rw":         self.mod.get_function("uf_vertical_u_flux_gather_rw_ad"),
            "tend_w_omega_cell":      self.mod.get_function("uf_tendency_w_to_omega_gather_cell_ad"),
            "tend_w_omega_edge":      self.mod.get_function("uf_tendency_w_to_omega_gather_edge_ad"),
            "recover_evel_edge":      self.mod.get_function("uf_recover_edge_vel_gather_edge_ad"),
            "recover_evel_cell":      self.mod.get_function("uf_recover_edge_vel_gather_cell_ad"),
            # 21 Pure-FP32 zero-atomic CSR-overflow tails (bit-exact for clamped halo nodes e.g. cell 0)
            "theta_ef_adv_ovf":       self.mod.get_function("uf_theta_ef_adv_ovf_ad"),
            "w_ef_adv_ovf":           self.mod.get_function("uf_w_ef_adv_ovf_ad"),
            "transport_ev_adv_ovf":   self.mod.get_function("uf_transport_ev_adv_ovf_ad"),
            "acoustic_ru_coe_ovf":    self.mod.get_function("uf_acoustic_ru_coe_ovf_ad"),
            "div_damp_coe_ovf":       self.mod.get_function("uf_divergence_damping_coe_ovf_ad"),
            "vector_mom_coe_ovf":     self.mod.get_function("uf_vector_mom_coe_ovf_ad"),
            "theta_ef_coe_ovf":       self.mod.get_function("uf_theta_ef_coe_ovf_ad"),
            "pv_apvm_coe_ovf":        self.mod.get_function("uf_pv_apvm_coe_ovf_ad"),
            "vert_u_flux_coe_ovf":    self.mod.get_function("uf_vert_u_flux_coe_ovf_ad"),
            "recover_evel_coe_ovf":   self.mod.get_function("uf_recover_evel_coe_ovf_ad"),
            "pv_apvm_voe_ovf":        self.mod.get_function("uf_pv_apvm_voe_ovf_ad"),
            "vector_mom_eoe_ovf":     self.mod.get_function("uf_vector_mom_eoe_ovf_ad"),
            "acoustic_rs_ts_ovf":     self.mod.get_function("uf_acoustic_rs_ts_ovf_ad"),
            "theta_fc_ovf":           self.mod.get_function("uf_theta_fc_ovf_ad"),
            "acoustic_rs_ts_eoc_ovf": self.mod.get_function("uf_acoustic_rs_ts_eoc_ovf_ad"),
            "theta_fc_eoc_ovf":       self.mod.get_function("uf_theta_fc_eoc_ovf_ad"),
            "recover_tw_eoc_ovf":     self.mod.get_function("uf_recover_tw_eoc_ovf_ad"),
            "transport_std_eoc_ovf":  self.mod.get_function("uf_transport_std_eoc_ovf_ad"),
            "fct_horiz_eoc_ovf":      self.mod.get_function("uf_fct_horiz_eoc_ovf_ad"),
            "fct_finish_eoc_ovf":     self.mod.get_function("uf_fct_finish_eoc_ovf_ad"),
            "tend_w_omega_eoc_ovf":   self.mod.get_function("uf_tend_w_omega_eoc_ovf_ad"),
        }
        self.soa_cache = SoaGatherMeshCache()
        #: kernel -> its arguments that mesh tables are built from; kept here because the engine is made anew
        #: for each reverse step and this suite is not
        self.mesh_args: dict[str, set[int]] = {}
        self.arena = WorkspaceArena()
        self.overwrite_grad_hits = 0
        #: set by the engine before each dispatch: acoustic_ru's edge pass is to write ru_p's gradient with 0 added
        #: (the next reverse operation, the divergence damping, adds 0 to it and reads it only where not 0)
        self.ru_p_grad_p0_ok = False
        #: set by the dispatch: it did
        self.ru_p_grad_p0 = False

    def _get_soa_t(self, arr: cp.ndarray) -> cp.ndarray:
        return self.soa_cache.get_soa_t(arr)

    def dispatch(
        self,
        kname: str,
        kargs: list[Any],
        cots: dict[int, cp.ndarray],
        add_grad_fn,
        grad_view_fn,
        *,
        grad_dtype=cp.float32,
        static_ptrs: Optional[set[int]] = None,
        fwd_outputs: Optional[dict[int, cp.ndarray]] = None,
        freeze_fct_limiter_ad: bool = False,
        fast_empty_fn: Optional[Callable[[Any], Optional[Tuple[cp.ndarray, bool]]]] = None,
    ) -> bool:
        p0_ok, self.ru_p_grad_p0_ok, self.ru_p_grad_p0 = self.ru_p_grad_p0_ok, False, False
        if grad_dtype != cp.float32:
            return False

        dg = _FastGradCtx(grad_view_fn, add_grad_fn, cp.float32, fast_empty_fn=fast_empty_fn)

        def _cot_opt(idx: int):
            return fast_gather._cot_opt_g(cots, idx, cp.float32)

        def _cot_req(idx: int, shape: tuple[int, ...]) -> cp.ndarray:
            return fast_gather._cot_g(cots, idx, shape, cp.float32)

        def _finish() -> bool:
            dg.flush()
            self.overwrite_grad_hits += dg.overwrite_hits
            return True

        # =====================================================================
        # A. EXACT PRUNED-PRIMAL & FROZEN-FCT KERNELS (active whenever dead_tape_prune=True)
        # =====================================================================
        if self.dead_tape_prune and kname == "fct_finish_elem_v841":
            if fwd_outputs is None or 14 not in fwd_outputs:
                return False
            ntr, nlev, ncells, nedges, max_edges = (
                int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
            )
            gy_out = _cot_opt(14)
            if not isinstance(gy_out, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[6], kargs[5], kargs[7], None, kargs[8],
                ncells, nedges, max_edges, transposed_eoc=True, negate_sign=True, mult_dv=False,
            )
            if eoc2 is None:
                return False
            fwd_out = fwd_outputs[14].astype(cp.float32, copy=False)
            dg.reserve_reads(gy_out, fwd_out, kargs[12])
            g_mass, acc_m = dg.buf_mode(kargs[13])
            g_td, acc_td  = dg.buf_mode(kargs[12])
            g_vr, acc_vr  = dg.buf_mode(kargs[11])
            g_hr, acc_hr  = dg.buf_mode(kargs[10])
            mask_c = acc_m | (acc_td << 1) | (acc_vr << 2)
            gc, bc = _g1d((nlev + 1) * ncells)
            self.fns["fct_finish_cell"](gc, bc, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(mask_c),
                kargs[9], kargs[12], fwd_out, gy_out,
                g_mass, g_td, g_vr,
            ))
            nchunks = (nlev + 3) // 4
            ge, be = _g1d(nchunks * nedges)
            self.fns["fct_finish_edge"](ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_hr),
                eoc2[0], eoc2[1], eoc2[4], eoc2[5],
                kargs[12], fwd_out, gy_out, g_hr,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (_o_slot, o_w, _o_sg) = eoc2[8]
                self.fns["fct_finish_eoc_ovf"]((ovf_n * nlev * ntr,), (128,), (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_cell, o_w, kargs[12], fwd_out, gy_out, g_hr,
                ))
            return _finish()

        if self.dead_tape_prune and freeze_fct_limiter_ad:
            if kname == "fct_horizontal_low_order_scale_elem_v841":
                gy_m = _cot_opt(11)
                if not isinstance(gy_m, cp.ndarray):
                    return True
                ntr, nlev, ncells, nedges, max_edges = (
                    int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
                )
                eoc2 = self.soa_cache.get_eoc_2cell_soa(
                    kargs[6], kargs[5], kargs[7], None, kargs[8],
                    ncells, nedges, max_edges, transposed_eoc=True, negate_sign=True, mult_dv=False,
                )
                if eoc2 is None:
                    return False
                dg.reserve_reads(gy_m)
                g_upw, acc_u = dg.buf_mode(kargs[9])
                nchunks = (nlev + 3) // 4
                ge, be = _g1d(nchunks * nedges)
                self.fns["fct_horiz_linear"](ge, be, (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_u),
                    eoc2[0], eoc2[1], eoc2[4], eoc2[5], gy_m, g_upw,
                ))
                if eoc2[8] is not None:
                    ovf_n, o_ids, o_ptr, o_cell, (_o_slot, o_w, _o_sg) = eoc2[8]
                    self.fns["fct_horiz_eoc_ovf"]((ovf_n * nlev * ntr,), (128,), (
                        np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                        o_ids, o_ptr, o_cell, o_w, gy_m, g_upw,
                    ))
                dg.flush()
                self.overwrite_grad_hits += dg.overwrite_hits
                add_grad_fn(kargs[11], gy_m)
                return True

            if kname == "fct_minmax_source_elem_v841":
                gy_so = _cot_opt(10)
                if not isinstance(gy_so, cp.ndarray):
                    return True
                ntr, nlev, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
                dt = np.float32(kargs[4])
                dg.reserve_reads(gy_so, kargs[8], kargs[9])
                g_old, acc_o = dg.buf_mode(kargs[7])
                g_src, acc_s = dg.buf_mode(kargs[8])
                g_ro,  acc_r = dg.buf_mode(kargs[9])
                mask = acc_o | (acc_s << 1) | (acc_r << 2)
                gc, bc = _g1d(nlev * ncells)
                self.fns["fct_source_only"](gc, bc, (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(mask), dt,
                    kargs[8], kargs[9], gy_so, g_old, g_src, g_ro,
                ))
                return _finish()

            if kname == "fct_vertical_low_order_v841":
                ntr, nlev, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
                if nlev > 64:
                    return False
                gy_m = _cot_opt(9)
                gy_vr = _cot_opt(10)
                if not isinstance(gy_m, cp.ndarray) and not isinstance(gy_vr, cp.ndarray):
                    return True
                dt = np.float32(kargs[3])
                g_so = dg.buf(kargs[4])
                g_ro = dg.buf(kargs[5])
                g_vv = dg.buf(kargs[6])
                g_hv = dg.buf(kargs[8]) if isinstance(gy_vr, cp.ndarray) else np.uint64(0)
                gc, bc = _g1d(ncells)
                self.fns["fct_vert_frozen"](gc, bc, (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
                    kargs[4], kargs[5], kargs[6], kargs[7],
                    gy_m, gy_vr, g_so, g_ro, g_vv, g_hv,
                ))
                return _finish()

        # =====================================================================
        # B. STANDALONE NON-ATOMIC ACOUSTIC COLUMN KERNELS (always available)
        # =====================================================================
        if kname == "acoustic_column_post_w_v841":
            nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
            zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp = kargs[3:12]
            gy_rw = _cot_opt(12)
            gy_ww = _cot_opt(13)
            if not isinstance(gy_rw, cp.ndarray) and not isinstance(gy_ww, cp.ndarray):
                return True
            g_rho = dg.buf(rho_zz)
            g_w   = dg.buf(w)
            g_rw  = dg.buf(rw)
            g_rws = dg.buf(rw_save)
            g_rwp = dg.buf(kargs[12])
            g_ww  = dg.buf(kargs[13])
            g, b = _g1d((nlev + 1) * ncells)
            self.fns["acoustic_post_w"](g, b, (
                np.int32(nlev), np.int32(ncells), dts,
                zz, rho_zz, fzm, fzp, dss, w, ewp,
                gy_rw, gy_ww, g_rho, g_w, g_rw, g_rws, g_rwp, g_ww,
            ))
            return _finish()

        if kname == "acoustic_column_sweep_v841":
            nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
            if nlev > 64:
                return False
            a_tri, alpha_tri, gamma_tri, rw_p = kargs[3:7]
            gy_rw = _cot_opt(6)
            if not isinstance(gy_rw, cp.ndarray):
                return True
            g_a  = dg.buf(a_tri)
            g_al = dg.buf(alpha_tri)
            g_gm = dg.buf(gamma_tri)
            g, b = _g1d(ncells)
            if _exact_on("WOOF_RDA_DYN_SWEEP2"):
                # WOOF_RDA_DYN_SWEEP2=0: the reverse below, with rw_p's gradient zeroed, read and added in a pass of
                # its own; sweep2 gives the same words
                g_rw, acc_rw = dg.buf_mode(rw_p)
                self.fns["acoustic_sweep2"](g, b, (
                    np.int32(nlev), np.int32(ncells), dts,
                    a_tri, alpha_tri, gamma_tri, rw_p, gy_rw,
                    g_a, g_al, g_gm, g_rw, np.int32(acc_rw),
                ))
                return _finish()
            g_rw = dg.buf(rw_p)
            self.fns["acoustic_sweep"](g, b, (
                np.int32(nlev), np.int32(ncells), dts,
                a_tri, alpha_tri, gamma_tri, rw_p, gy_rw,
                g_a, g_al, g_gm, g_rw,
            ))
            return _finish()

        if kname == "acoustic_coefficients_v841" and _env_flag("WOOF_RDA_DYN_COEF_AD", False):
            # EXPERIMENTAL, off by default: WOOF_RDA_DYN_COEF_AD=1 runs this reverse in two passes (1.0 ms a launch at
            # 129,042 columns, against 3.3 ms for fast_acoustic_coefficients_ad, one thread a column holding twenty-odd
            # columns in local memory). Same formulas and order, but the compiler contracts some products into other
            # sums than there, so the words differ at single-precision rounding (largest relative difference 2.4e-8 in
            # a step's gradient on the 129,042-column mesh); without it the gradients are those of before.
            nlev, ncells = int(kargs[0]), int(kargs[1])
            if nlev > 64:
                return False
            # cotangents of cofwz, coftz, cofwt, a, b, c, alpha, gamma (cofwr's is not used, as there)
            gys = [_cot_opt(i) for i in (22, 23, 24, 26, 27, 28, 29, 30)]
            g_cqw, a0 = dg.buf_mode(kargs[7])
            g_ex, a1 = dg.buf_mode(kargs[8])
            g_th, a2 = dg.buf_mode(kargs[9])
            g_rtp, a3 = dg.buf_mode(kargs[13])
            g_qt, a4 = dg.buf_mode(kargs[14])
            s_ga = cp.empty((nlev, ncells), dtype=cp.float32)
            s_gb = cp.empty((nlev, ncells), dtype=cp.float32)
            s_gc = cp.empty((nlev, ncells), dtype=cp.float32)
            nl, nc = np.int32(nlev), np.int32(ncells)
            dts, grav, rgas, cpv = (np.float32(kargs[i]) for i in (2, 3, 4, 5))
            col_in = tuple(kargs[6:21]) + (kargs[25],)
            g, b = _g1d(ncells)
            self.fns["acoustic_coef_col"](g, b, (nl, nc, dts, grav, rgas, cpv) + col_in + (
                gys[3], gys[4], gys[5], gys[6], gys[7], s_ga, s_gb, s_gc))
            acc = int(a0) | (int(a1) << 1) | (int(a2) << 2) | (int(a3) << 3) | (int(a4) << 4)
            g, b = _g1d(nlev * ncells)
            self.fns["acoustic_coef_lev"](g, b, (nl, nc, grav, rgas, cpv, np.int32(acc)) + col_in + (
                gys[0], gys[1], gys[2], s_ga, s_gb, s_gc, g_cqw, g_ex, g_th, g_rtp, g_qt))
            return _finish()

        # If acoustic_ru_v841 sstep==1 with dead_tape_prune=True, handle directly even if gather=0
        if kname == "acoustic_ru_v841" and int(kargs[3]) == 1 and (self.zero_atomic_gather or self.dead_tape_prune):
            nlev, nedges, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
            dts, rgas, cp_v = np.float32(kargs[4]), np.float32(kargs[6]), np.float32(kargs[7])
            gy_rup = _cot_opt(17)
            gy_ravg = _cot_opt(18)
            if not isinstance(gy_rup, cp.ndarray) and not isinstance(gy_ravg, cp.ndarray):
                return True
            dg.reserve_reads(gy_rup, gy_ravg)
            g_tru, acc_tru = dg.buf_mode(kargs[14])
            nchunks = (nlev + 7) // 8
            ge, be = _g1d(nchunks * nedges)
            z0 = np.uint64(0)
            self.fns["acoustic_ru_edge"](ge, be, (
                np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(1), np.int32(acc_tru << 1),
                dts, rgas, cp_v,
                kargs[8], kargs[9], kargs[10], z0, z0,
                gy_rup, gy_ravg, z0, g_tru, z0, z0,
            ))
            return _finish()

        # If zero_atomic_gather is explicitly disabled (WOOF_ZERO_ATOMIC_GATHER=0), fall back to fast_gather
        if not self.zero_atomic_gather:
            return False

        # =====================================================================
        # C. ALL 11 ZERO-ATOMIC SOA GATHER KERNELS (0 atomicAdd, 0 double)
        # =====================================================================

        # 1. acoustic_ru_v841 (small_step > 1; sstep==1 handled above)
        if kname == "acoustic_ru_v841":
            nlev, nedges, ncells, sstep = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            dts, grav, rgas, cp_v = (
                np.float32(kargs[4]), np.float32(kargs[5]), np.float32(kargs[6]), np.float32(kargs[7])
            )
            gy_rup = _cot_opt(17)
            gy_ravg = _cot_opt(18)
            if not isinstance(gy_rup, cp.ndarray) and not isinstance(gy_ravg, cp.ndarray):
                return True
            coe_cnt, coe_edge_t, coe_other_t, coe_sidc_t, coe_ovf = self.soa_cache.get_coe_soa(
                kargs[8], kargs[9], ncells, nedges
            )
            dg.reserve_reads(gy_rup, gy_ravg, kargs[11], kargs[12], kargs[13], kargs[16])
            g_cqu,  acc_cqu  = dg.buf_mode(kargs[12])
            g_tru,  acc_tru  = dg.buf_mode(kargs[14])
            g_rup,  acc_rup  = dg.buf_mode(kargs[17])
            # ru_avg's gradient, new: the edge pass would write it as a copy of its cotangent (gy_ravg, -0 kept);
            # that cotangent, this operation's own buffer, becomes it instead (WOOF_RDA_DYN_RU_RAVG_ADOPT)
            take = getattr(getattr(add_grad_fn, "__self__", None), "take_over_grad", None)
            if (
                fast_empty_fn is not None
                and take is not None
                and isinstance(gy_ravg, cp.ndarray)
                and gy_ravg is cots.get(18)
                and _exact_on("WOOF_RDA_DYN_RU_RAVG_ADOPT")
                and take(kargs[18], gy_ravg)
            ):
                g_ravg, acc_ravg = np.uint64(0), 0
            else:
                g_ravg, acc_ravg = dg.buf_mode(kargs[18])
            p0 = bool(p0_ok and isinstance(g_rup, cp.ndarray))
            mask_e = acc_cqu | (acc_tru << 1) | (acc_rup << 2) | (acc_ravg << 3) | (int(p0) << 4)
            nchunks = (nlev + 7) // 8
            ge, be = _g1d(nchunks * nedges)
            self.fns["acoustic_ru_edge"](ge, be, (
                np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(sstep), np.int32(mask_e),
                dts, rgas, cp_v,
                kargs[8], kargs[9], kargs[10], kargs[11], kargs[16],
                gy_rup, gy_ravg, g_cqu, g_tru, g_rup, g_ravg,
            ))
            g_ex,   acc_ex = dg.buf_mode(kargs[11])
            g_rpp,  acc_rp = dg.buf_mode(kargs[15])
            g_rtpp, acc_rt = dg.buf_mode(kargs[16])
            mask_c = acc_ex | (acc_rp << 1) | (acc_rt << 2)
            # The cell pass reads gy_rup + gy_ravg at each edge of a cell, and uses it only where it is not 0: the
            # words the edge pass has just written whole as ru_p's new gradient (acc_rup 0). It reads that one field
            # in place of the two (each word + 0: the same where not 0) (WOOF_RDA_DYN_RU_CELL_EFF)
            if acc_rup == 0 and isinstance(g_rup, cp.ndarray) and _exact_on("WOOF_RDA_DYN_RU_CELL_EFF"):
                c_rup, c_ravg = g_rup, np.uint64(0)
            else:
                c_rup, c_ravg = gy_rup, gy_ravg
            gc, bc = _g1d(nchunks * ncells)
            self.fns["acoustic_ru_cell"](gc, bc, (
                np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(mask_c),
                dts, grav, rgas, cp_v,
                coe_cnt, coe_edge_t, coe_other_t, coe_sidc_t,
                kargs[10], kargs[11], kargs[12], kargs[13], kargs[16],
                c_rup, c_ravg, g_ex, g_rpp, g_rtpp,
            ))
            if coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth, o_sidc) = coe_ovf
                self.fns["acoustic_ru_coe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(ovf_n),
                    dts, grav, rgas, cp_v,
                    o_ids, o_ptr, o_edge, o_oth, o_sidc,
                    kargs[10], kargs[11], kargs[12], kargs[13], kargs[16],
                    c_rup, c_ravg, g_ex, g_rpp, g_rtpp,
                ))
            self.ru_p_grad_p0 = p0
            return _finish()

        # 2. divergence_damping_f32 (12x-24x/step!)
        if kname == "divergence_damping_f32":
            coeff = np.float32(kargs[5])
            n_solve, nlev, ncells, nedges = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9])
            gy_rup = _cot_opt(10)
            if not isinstance(gy_rup, cp.ndarray):
                return True
            coe_cnt, coe_edge_t, coe_other_t, coe_dsgn_t, coe_ovf = self.soa_cache.get_coe_damp_soa(
                kargs[3], kargs[4], n_solve, ncells, nedges
            )
            dg.reserve_reads(gy_rup, kargs[0], kargs[1], kargs[2])
            g_th,  acc_th  = dg.buf_mode(kargs[0])
            g_rt,  acc_rt  = dg.buf_mode(kargs[1])
            g_rto, acc_rto = dg.buf_mode(kargs[2])
            mask = acc_th | (acc_rt << 1) | (acc_rto << 2)
            nchunks = (nlev + 7) // 8
            gc, bc = _g1d(nchunks * ncells)
            self.fns["divergence_damping"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask), coeff,
                coe_cnt, coe_edge_t, coe_other_t, coe_dsgn_t,
                kargs[0], kargs[1], kargs[2], gy_rup,
                g_th, g_rt, g_rto,
            ))
            if coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth, o_dsgn) = coe_ovf
                self.fns["div_damp_coe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), coeff,
                    o_ids, o_ptr, o_edge, o_oth, o_dsgn,
                    kargs[0], kargs[1], kargs[2], gy_rup,
                    g_th, g_rt, g_rto,
                ))
            dg.flush()
            self.overwrite_grad_hits += dg.overwrite_hits
            # In-place ru_p += damp -> identity pass-through on ru_p[10]!
            adopt = getattr(getattr(add_grad_fn, "__self__", None), "adopt_grad", None)
            if adopt is not None and gy_rup is cots.get(10):
                adopt(kargs[10], gy_rup)
            else:
                add_grad_fn(kargs[10], gy_rup)
            return True

        # 3. acoustic_rs_ts_chunk_v841 (12x/step!)
        if kname == "acoustic_rs_ts_chunk_v841":
            nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            dts = np.float32(kargs[4])
            gy_rs = _cot_opt(22)
            gy_ts = _cot_opt(23)
            if not isinstance(gy_rs, cp.ndarray) and not isinstance(gy_ts, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[6], kargs[5], kargs[8], kargs[9], kargs[10],
                ncells, nedges, max_edges, transposed_eoc=False, negate_sign=False, mult_dv=True,
            )
            rs_soa = self.soa_cache.get_rs_ts_soa(
                kargs[7], kargs[6], kargs[5], kargs[8], kargs[9], kargs[10],
                ncells, nedges, max_edges, negate_sign=False,
            )
            if eoc2 is None or rs_soa is None:
                return False
            dg.reserve_reads(gy_rs, gy_ts, kargs[11], kargs[14], kargs[16], kargs[17])
            g_rup, acc_rup = dg.buf_mode(kargs[16])
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["acoustic_rs_ts_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_rup), dts,
                kargs[7], eoc2[0], eoc2[1], eoc2[4], eoc2[5],
                kargs[11], gy_rs, gy_ts, g_rup,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (_o_slot, o_w, _o_sg) = eoc2[8]
                self.fns["acoustic_rs_ts_eoc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), dts,
                    o_ids, o_ptr, o_cell, o_w, kargs[7], kargs[11], gy_rs, gy_ts, g_rup,
                ))
            g_thm,  acc_thm = dg.buf_mode(kargs[11])
            g_ct,   acc_ct  = dg.buf_mode(kargs[14])
            g_rwp,  acc_rw  = dg.buf_mode(kargs[17])
            g_rpp,  acc_rpp = dg.buf_mode(kargs[18])
            g_rtpp, acc_rt  = dg.buf_mode(kargs[19])
            g_trho, acc_tr  = dg.buf_mode(kargs[20])
            g_trt,  acc_trt = dg.buf_mode(kargs[21])
            mask_c = (
                acc_thm | (acc_ct << 1) | (acc_rw << 2) | (acc_rpp << 3)
                | (acc_rt << 4) | (acc_tr << 5) | (acc_trt << 6)
            )
            nchunks_c = ((nlev + 1) + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["acoustic_rs_ts_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_c), dts,
                rs_soa[0], rs_soa[1], rs_soa[2], rs_soa[3], rs_soa[4],
                kargs[12], kargs[13], kargs[14], kargs[15], kargs[16], kargs[17],
                gy_rs, gy_ts,
                g_thm, g_ct, g_rwp, g_rpp, g_rtpp, g_trho, g_trt,
            ))
            if rs_soa[5] is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth, o_ws, o_wo) = rs_soa[5]
                self.fns["acoustic_rs_ts_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), dts,
                    o_ids, o_ptr, o_edge, o_oth, o_ws, o_wo, kargs[16], gy_ts, g_thm,
                ))
            return _finish()

        # 4. vector_momentum_hoist_v841_f32 (9x/step, 168.3 ms/step live!)
        if kname == "vector_momentum_hoist_v841_f32":
            nlev, ncells, nedges, max_edges2 = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            has_init = int(kargs[17])
            gy_res = _cot_opt(18)
            if not isinstance(gy_res, cp.ndarray):
                return True
            eoe_t = self._get_soa_t(kargs[10])
            woe_t = self._get_soa_t(kargs[12])
            eoe_in_cnt, eoe_in_edge_t, eoe_in_hwt_t, eoe_ovf = self.soa_cache.get_eoe_in_soa(
                kargs[10], kargs[11], kargs[12], nedges, max_edges2
            )
            coe_cnt, coe_edge_t, _coe_other_t, coe_sidc_t, coe_ovf = self.soa_cache.get_coe_soa(
                kargs[9], kargs[13], ncells, nedges
            )
            dg.reserve_reads(gy_res, kargs[4], kargs[5], kargs[6], kargs[7], kargs[8])
            g_u,  acc_u  = dg.buf_mode(kargs[4])
            g_re, acc_re = dg.buf_mode(kargs[5])
            g_pv, acc_pv = dg.buf_mode(kargs[6])
            if has_init and isinstance(kargs[16], (cp.ndarray, _BufToken)):
                g_init, acc_init = dg.buf_mode(kargs[16])
            else:
                g_init, acc_init = np.uint64(0), 1
            mask_e = acc_u | (acc_re << 1) | (acc_pv << 2) | (acc_init << 3)
            nchunks_e = (nlev + 3) // 4
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["vector_mom_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(has_init), np.int32(mask_e),
                kargs[4], kargs[5], kargs[6], kargs[7], kargs[8],
                kargs[9], eoe_t, kargs[11], woe_t,
                eoe_in_cnt, eoe_in_edge_t, eoe_in_hwt_t,
                kargs[13], kargs[14], kargs[15], gy_res,
                g_u, g_re, g_pv, g_init,
            ))
            if eoe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_src, (o_hwt,) = eoe_ovf
                self.fns["vector_mom_eoe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_src, o_hwt,
                    kargs[4], kargs[5], kargs[6], gy_res, g_u, g_pv,
                ))
            g_ke, acc_ke = dg.buf_mode(kargs[7])
            g_md, acc_md = dg.buf_mode(kargs[8])
            mask_c = acc_ke | (acc_md << 1)
            nchunks_c = (nlev + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["vector_mom_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_c),
                coe_cnt, coe_edge_t, coe_sidc_t,
                kargs[4], kargs[5], gy_res, g_ke, g_md,
            ))
            if coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (_o_oth, o_sidc) = coe_ovf
                self.fns["vector_mom_coe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_edge, o_sidc, kargs[4], kargs[5], gy_res, g_ke, g_md,
                ))
            return _finish()

        # 5. theta_edge_flux_hoist_f32 (9x/step, 69.8 ms/step live!)
        if kname == "theta_edge_flux_hoist_f32":
            nlev, ncells, nedges, width, rk_step = (
                int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
            )
            coeff = np.float32(kargs[5])
            gy_fl = _cot_opt(16)
            if not isinstance(gy_fl, cp.ndarray):
                return True
            adv_t  = self._get_soa_t(kargs[12])
            adv3_t = self._get_soa_t(kargs[13])
            advc_t = self._get_soa_t(kargs[15])
            adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t, adv_ovf = self.soa_cache.get_adv_in_soa(
                kargs[15], kargs[14], kargs[12], kargs[13], ncells, nedges, width, transposed_adv=False
            )
            dg.reserve_reads(gy_fl, kargs[6], kargs[7], kargs[8], kargs[9])
            g_ru, acc_ru = dg.buf_mode(kargs[8])
            if rk_step > 1:
                g_rus, acc_rus = dg.buf_mode(kargs[9])
                coe_cnt, coe_edge_t, _coe_oth, coe_ovf = self.soa_cache.get_coe_topo_soa(kargs[11], ncells, nedges)
                g_ths, acc_ths = dg.buf_mode(kargs[7])
            else:
                g_rus, acc_rus = np.uint64(0), 1
                coe_cnt = coe_edge_t = g_ths = np.uint64(0)
                coe_ovf = None
                acc_ths = 1
            mask_e = acc_ru | (acc_rus << 1)
            nchunks = (nlev + 7) // 8
            ge, be = _g1d(nchunks * nedges)
            self.fns["theta_ef_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(rk_step), np.int32(mask_e), coeff,
                kargs[6], kargs[7], kargs[8], kargs[10], kargs[11],
                adv_t, adv3_t, kargs[14], advc_t, gy_fl, g_ru, g_rus,
            ))
            g_th, acc_th = dg.buf_mode(kargs[6])
            mask_c = acc_th | (acc_ths << 1)
            gc, bc = _g1d(nchunks * ncells)
            self.fns["theta_ef_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(rk_step), np.int32(mask_c), coeff,
                adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t,
                coe_cnt, coe_edge_t, kargs[10], kargs[8], kargs[9], gy_fl,
                g_th, g_ths,
            ))
            if adv_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_a0, o_a3) = adv_ovf
                self.fns["theta_ef_adv_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), coeff,
                    o_ids, o_ptr, o_edge, o_a0, o_a3, kargs[8], gy_fl, g_th,
                ))
            if rk_step > 1 and coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (_o_oth,) = coe_ovf
                self.fns["theta_ef_coe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_edge, kargs[10], kargs[8], kargs[9], gy_fl, g_ths,
                ))
            return _finish()

        # 6. w_edge_flux_hoist_f32 (9x/step, 70.5 ms/step live!)
        if kname == "w_edge_flux_hoist_f32":
            nlev, ncells, nedges, width = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            coeff = np.float32(kargs[4])
            gy_fl = _cot_opt(13)
            if not isinstance(gy_fl, cp.ndarray):
                return True
            adv_t  = self._get_soa_t(kargs[9])
            adv3_t = self._get_soa_t(kargs[10])
            advc_t = self._get_soa_t(kargs[12])
            adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t, adv_ovf = self.soa_cache.get_adv_in_soa(
                kargs[12], kargs[11], kargs[9], kargs[10], ncells, nedges, width, transposed_adv=False
            )
            dg.reserve_reads(gy_fl, kargs[5], kargs[6])
            g_ru, acc_ru = dg.buf_mode(kargs[6])
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["w_ef_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_ru), coeff,
                kargs[5], kargs[6], kargs[7], kargs[8], adv_t, adv3_t, kargs[11], advc_t,
                gy_fl, g_ru,
            ))
            # Note: g_w has shape (nlev+1, ncells) and kernel updates k=1..nlev-1 -> always += (dg.buf)
            g_w = dg.buf(kargs[5])
            nchunks_c = ((nlev - 1) + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["w_ef_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
                adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t,
                kargs[6], kargs[7], kargs[8], gy_fl, g_w,
            ))
            if adv_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_a0, o_a3) = adv_ovf
                self.fns["w_ef_adv_ovf"]((ovf_n * (nlev - 1),), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), coeff,
                    o_ids, o_ptr, o_edge, o_a0, o_a3, kargs[6], kargs[7], kargs[8], gy_fl, g_w,
                ))
            return _finish()

        # 7. transport_edge_values_hoist_v841 (ANY ntracers!)
        if kname == "transport_edge_values_hoist_v841":
            ntr, nlev, ncells, nedges, width = (
                int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
            )
            coeff = np.float32(kargs[5])
            gy_ev = _cot_opt(12)
            if not isinstance(gy_ev, cp.ndarray):
                return True
            adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t, adv_ovf = self.soa_cache.get_adv_in_soa(
                kargs[11], kargs[10], kargs[8], kargs[9], ncells, nedges, width, transposed_adv=True
            )
            dg.reserve_reads(gy_ev, kargs[7])
            g_st, acc_st = dg.buf_mode(kargs[6])
            nchunks = (nlev + 3) // 4
            ntr_blk = (ntr + 7) // 8
            gc, bc = _g1d(ntr_blk * nchunks * ncells)
            self.fns["transport_ev_cell"](gc, bc, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                np.int32(0), np.int32(acc_st), coeff,
                adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t,
                kargs[7], gy_ev, g_st,
            ))
            if adv_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_a0, o_a3) = adv_ovf
                self.fns["transport_ev_adv_ovf"]((ovf_n * nlev * ntr,), (128,), (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    np.int32(0), np.int32(ovf_n), coeff,
                    o_ids, o_ptr, o_edge, o_a0, o_a3, kargs[7], gy_ev, g_st,
                ))
            return _finish()

        # 8. transport_edge_values_mono_hoist_v841 (ANY ntracers!)
        if kname == "transport_edge_values_mono_hoist_v841":
            ntr, nlev, ncells, nedges, width = (
                int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
            )
            coeff = np.float32(kargs[5])
            gy_ev = _cot_opt(12)
            if not isinstance(gy_ev, cp.ndarray):
                return True
            adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t, adv_ovf = self.soa_cache.get_adv_in_soa(
                kargs[11], kargs[10], kargs[8], kargs[9], ncells, nedges, width, transposed_adv=True
            )
            dg.reserve_reads(gy_ev, kargs[6], kargs[7])
            g_st,  acc_st  = dg.buf_mode(kargs[6])
            g_vel, acc_vel = dg.buf_mode(kargs[7])
            nchunks = (nlev + 3) // 4
            ntr_blk = (ntr + 7) // 8
            gc, bc = _g1d(ntr_blk * nchunks * ncells)
            self.fns["transport_ev_cell"](gc, bc, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                np.int32(1), np.int32(acc_st), coeff,
                adv_in_cnt, adv_in_edge_t, adv_in_a0_t, adv_in_a3_t,
                kargs[7], gy_ev, g_st,
            ))
            if adv_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_a0, o_a3) = adv_ovf
                self.fns["transport_ev_adv_ovf"]((ovf_n * nlev * ntr,), (128,), (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    np.int32(1), np.int32(ovf_n), coeff,
                    o_ids, o_ptr, o_edge, o_a0, o_a3, kargs[7], gy_ev, g_st,
                ))
            ge, be = _g1d(nchunks * nedges)
            self.fns["transport_mono_vel"](ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                np.int32(acc_vel), coeff,
                kargs[10], kargs[11], kargs[6], kargs[7], kargs[8], kargs[9], gy_ev, g_vel,
            ))
            return _finish()

        # 9. pv_apvm_v841_f32 (9x/step!)
        if kname == "pv_apvm_v841_f32":
            scale = np.float32(kargs[8])
            nlev, ncells, nedges, nverts = int(kargs[9]), int(kargs[10]), int(kargs[11]), int(kargs[12])
            gy_pve = _cot_opt(13)
            gy_gn  = _cot_opt(14)
            gy_gt  = _cot_opt(15)
            has_pve = isinstance(gy_pve, cp.ndarray)
            has_gn  = isinstance(gy_gn, cp.ndarray)
            has_gt  = isinstance(gy_gt, cp.ndarray)
            if not (has_pve or has_gn or has_gt):
                return True
            dg.reserve_reads(gy_pve, gy_gn, gy_gt, kargs[0], kargs[1], kargs[2], kargs[3])
            nchunks = (nlev + 7) // 8
            if has_pve:
                g_u,   acc_u = dg.buf_mode(kargs[0])
                g_v,   acc_v = dg.buf_mode(kargs[1])
                g_pve, acc_p = dg.buf_mode(kargs[13])
                mask_e = acc_u | (acc_v << 1) | (acc_p << 2)
                ge, be = _g1d(nchunks * nedges)
                self.fns["pv_apvm_edge"](ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nverts),
                    np.int32(mask_e), scale,
                    kargs[2], kargs[3], kargs[4], kargs[5], kargs[6], kargs[7],
                    gy_pve, g_u, g_v, g_pve,
                ))
            if has_pve or has_gn:
                coe_cnt, coe_edge_t, _coe_oth, coe_sidc_t, coe_ovf = self.soa_cache.get_coe_soa(
                    kargs[5], kargs[6], ncells, nedges
                )
                g_pvc, acc_c = dg.buf_mode(kargs[3])
                gc, bc = _g1d(nchunks * ncells)
                self.fns["pv_apvm_cell"](gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_c), scale,
                    coe_cnt, coe_edge_t, coe_sidc_t, kargs[0], gy_pve, gy_gn, g_pvc,
                ))
                if coe_ovf is not None:
                    ovf_n, o_ids, o_ptr, o_edge, (_o_oth, o_sidc) = coe_ovf
                    self.fns["pv_apvm_coe_ovf"]((ovf_n * nlev,), (128,), (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), scale,
                        o_ids, o_ptr, o_edge, o_sidc, kargs[0], gy_pve, gy_gn, g_pvc,
                    ))
            if has_pve or has_gt:
                voe_cnt, voe_edge_t, voe_sidv_t, voe_ovf = self.soa_cache.get_voe_soa(
                    kargs[4], kargs[7], nverts, nedges
                )
                g_pvv, acc_vv = dg.buf_mode(kargs[2])
                gv, bv = _g1d(nchunks * nverts)
                self.fns["pv_apvm_vert"](gv, bv, (
                    np.int32(nlev), np.int32(nedges), np.int32(nverts), np.int32(acc_vv), scale,
                    voe_cnt, voe_edge_t, voe_sidv_t, kargs[1], gy_pve, gy_gt, g_pvv,
                ))
                if voe_ovf is not None:
                    ovf_n, o_ids, o_ptr, o_edge, (o_sidv,) = voe_ovf
                    self.fns["pv_apvm_voe_ovf"]((ovf_n * nlev,), (128,), (
                        np.int32(nlev), np.int32(nedges), np.int32(nverts), np.int32(ovf_n), scale,
                        o_ids, o_ptr, o_edge, o_sidv, kargs[1], gy_pve, gy_gt, g_pvv,
                    ))
            return _finish()

        # 10. theta_finish_corrected_chunk_v841_f32 (6x/step, the costliest kernel of the step)
        if kname == "theta_finish_corrected_chunk_v841_f32":
            nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            gy_res = _cot_opt(16)
            if not isinstance(gy_res, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[5], kargs[4], kargs[6], None, kargs[7],
                ncells, nedges, max_edges, transposed_eoc=False, negate_sign=True, mult_dv=False,
            )
            thc_soa = self.soa_cache.get_rs_ts_soa(
                kargs[15], kargs[5], kargs[4], kargs[6], kargs[14], kargs[7],
                ncells, nedges, max_edges, negate_sign=True,
            )
            if eoc2 is None or thc_soa is None:
                return False
            dg.reserve_reads(gy_res, kargs[11], kargs[12], kargs[13])
            g_ef,  acc_ef  = dg.buf_mode(kargs[9])
            g_ru,  acc_ru  = dg.buf_mode(kargs[11])
            g_rus, acc_rus = dg.buf_mode(kargs[12])
            mask_e = acc_ef | (acc_ru << 1) | (acc_rus << 2)
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["theta_fc_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_e),
                kargs[15], eoc2[0], eoc2[1], eoc2[4], eoc2[5],
                kargs[14], kargs[13], gy_res, g_ef, g_ru, g_rus,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (_o_slot, o_w, _o_sg) = eoc2[8]
                self.fns["theta_fc_eoc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_cell, o_w, kargs[15], kargs[14], kargs[13], gy_res,
                    g_ef, g_ru, g_rus,
                ))
            g_ths, acc_ths = dg.buf_mode(kargs[13])
            g_vf,  acc_vf  = dg.buf_mode(kargs[10])
            mask_c = acc_ths | (acc_vf << 1)
            nchunks_c = ((nlev + 1) + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["theta_fc_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_c),
                thc_soa[0], thc_soa[1], thc_soa[2], thc_soa[3], thc_soa[4],
                kargs[8], kargs[11], kargs[12], gy_res, g_ths, g_vf,
            ))
            if thc_soa[5] is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth, o_ws, o_wo) = thc_soa[5]
                self.fns["theta_fc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_edge, o_oth, o_ws, o_wo, kargs[11], kargs[12], gy_res, g_ths,
                ))
            return _finish()

        # 11. recover_terrain_w_f32 (9x/step!)
        if kname == "recover_terrain_w_f32":
            nlev, ncells, nedges, max_edges = int(kargs[12]), int(kargs[13]), int(kargs[14]), int(kargs[15])
            if max_edges > 10:
                return False
            cf1, cf2, cf3 = np.float32(kargs[16]), np.float32(kargs[17]), np.float32(kargs[18])
            gy_w = _cot_opt(11)
            if not isinstance(gy_w, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[6], kargs[7], kargs[8], None, None,
                ncells, nedges, max_edges, transposed_eoc=False, negate_sign=False, mult_dv=False,
            )
            if eoc2 is None:
                return False
            eoc_t = self._get_soa_t(kargs[6])
            esg_t = self._get_soa_t(kargs[8])
            g_inv_den = self.arena.get("recover_tw_inv_den", (nlev, ncells), cp.float32)
            dg.reserve_reads(gy_w, kargs[0], kargs[1], kargs[2])
            g_rho, acc_rho = dg.buf_mode(kargs[0])
            # g_rw has shape (nlev+1, ncells), kernel updates 1..nlev-1 -> always += (dg.buf)
            g_rw = dg.buf(kargs[2])
            gc, bc = _g1d(ncells)
            self.fns["recover_tw_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(acc_rho),
                cf1, cf2, cf3,
                kargs[0], kargs[1], kargs[2], kargs[3], kargs[4], kargs[5],
                eoc_t, kargs[7], esg_t, kargs[9], kargs[10], gy_w,
                g_rho, g_rw, g_inv_den,
            ))
            g_ru, acc_ru = dg.buf_mode(kargs[1])
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["recover_tw_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(acc_ru),
                cf1, cf2, cf3, kargs[4], kargs[5],
                eoc2[0], eoc2[1], eoc2[2], eoc2[3], eoc2[6], eoc2[7],
                kargs[9], kargs[10], kargs[1], g_inv_den, g_ru,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (o_slot, _o_w, o_sg) = eoc2[8]
                self.fns["recover_tw_eoc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(ovf_n),
                    cf1, cf2, cf3, o_ids, o_ptr, o_cell, o_slot, o_sg,
                    kargs[4], kargs[5], kargs[9], kargs[10], kargs[1], g_inv_den, g_ru,
                ))
            return _finish()

        # 12. transport_standard_finish_elem_v841 (2x/step x ntracers!)
        if kname == "transport_standard_finish_elem_v841":
            ntr, nlev, ncells, nedges, max_edges = (
                int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
            )
            if max_edges > 10:
                return False
            dt = np.float32(kargs[5])
            gy_out = _cot_opt(18)
            if not isinstance(gy_out, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[7], kargs[6], kargs[8], None, kargs[9],
                ncells, nedges, max_edges, transposed_eoc=True, negate_sign=True, mult_dv=False,
            )
            if eoc2 is None:
                return False
            dg.reserve_reads(gy_out, kargs[10], kargs[11], kargs[12], kargs[14], kargs[15], kargs[16], kargs[17])
            g_old, acc_old = dg.buf_mode(kargs[14])
            g_ro,  acc_ro  = dg.buf_mode(kargs[15])
            g_td,  acc_td  = dg.buf_mode(kargs[16])
            g_src, acc_src = dg.buf_mode(kargs[17])
            g_vf,  acc_vf  = dg.buf_mode(kargs[12])
            mask_c = acc_old | (acc_ro << 1) | (acc_td << 2) | (acc_src << 3) | (acc_vf << 4)
            gc, bc = _g1d((nlev + 1) * ncells)
            self.fns["transport_std_cell"](gc, bc, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_c), dt,
                kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13],
                kargs[14], kargs[15], kargs[16], kargs[17], gy_out,
                g_old, g_ro, g_td, g_src, g_vf,
            ))
            g_vel, acc_vel = dg.buf_mode(kargs[10])
            g_ev,  acc_ev  = dg.buf_mode(kargs[11])
            mask_e = acc_vel | (acc_ev << 1)
            nchunks_e = (nlev + 3) // 4
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["transport_std_edge"](ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(mask_e), dt,
                eoc2[0], eoc2[1], eoc2[4], eoc2[5],
                kargs[10], kargs[11], kargs[16], gy_out,
                g_vel, g_ev,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (_o_slot, o_w, _o_sg) = eoc2[8]
                self.fns["transport_std_eoc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n), dt,
                    o_ids, o_ptr, o_cell, o_w, kargs[10], kargs[11], kargs[16], gy_out, g_vel, g_ev,
                ))
            return _finish()

        # =====================================================================
        # D. Three LPT=8 SoA gather kernels
        # =====================================================================

        # vertical_u_flux_f32
        if kname == "vertical_u_flux_f32":
            nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2])
            gy_fl = _cot_opt(8)
            if not isinstance(gy_fl, cp.ndarray):
                return True
            coe_cnt, coe_edge_t, coe_other_t, coe_ovf = self.soa_cache.get_coe_topo_soa(kargs[5], ncells, nedges)
            dg.reserve_reads(gy_fl, kargs[3], kargs[4])
            g_u, acc_u = dg.buf_mode(kargs[3])
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["vert_u_flux_u"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_u),
                kargs[4], kargs[5], kargs[6], kargs[7], gy_fl, g_u,
            ))
            # g_rw has shape (nlev+1, ncells), kernel updates 1..nlev-1 -> always += (dg.buf)
            g_rw = dg.buf(kargs[4])
            nchunks_c = ((nlev - 1) + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["vert_u_flux_rw"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges),
                coe_cnt, coe_edge_t, coe_other_t,
                kargs[3], kargs[4], kargs[6], kargs[7], gy_fl, g_rw,
            ))
            if coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth,) = coe_ovf
                self.fns["vert_u_flux_coe_ovf"]((ovf_n * (nlev - 1),), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_edge, o_oth, kargs[3], kargs[4], kargs[6], kargs[7], gy_fl, g_rw,
                ))
            return _finish()

        # tendency_w_to_omega
        if kname == "tendency_w_to_omega":
            nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
            gy_om = _cot_opt(13)
            if not isinstance(gy_om, cp.ndarray):
                return True
            eoc2 = self.soa_cache.get_eoc_2cell_soa(
                kargs[5], kargs[4], kargs[6], None, None,
                ncells, nedges, max_edges, transposed_eoc=False, negate_sign=False, mult_dv=False,
            )
            if eoc2 is None:
                return False
            dg.reserve_reads(gy_om, kargs[7])
            g_om, acc_om = dg.buf_mode(kargs[13])
            nchunks_c = ((nlev + 1) + 7) // 8
            gc, bc = _g1d(nchunks_c * ncells)
            self.fns["tend_w_omega_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(acc_om),
                kargs[8], kargs[9], kargs[10], gy_om, g_om,
            ))
            g_ut, acc_ut = dg.buf_mode(kargs[7])
            nchunks_e = (nlev + 7) // 8
            ge, be = _g1d(nchunks_e * nedges)
            self.fns["tend_w_omega_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(acc_ut),
                eoc2[0], eoc2[1], eoc2[2], eoc2[3], eoc2[6], eoc2[7],
                kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], gy_om, g_ut,
            ))
            if eoc2[8] is not None:
                ovf_n, o_ids, o_ptr, o_cell, (o_slot, _o_w, o_sg) = eoc2[8]
                self.fns["tend_w_omega_eoc_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(ovf_n),
                    o_ids, o_ptr, o_cell, o_slot, o_sg,
                    kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], gy_om, g_ut,
                ))
            return _finish()

        # recover_edge_velocity_f32
        if kname == "recover_edge_velocity_f32":
            nlev, ncells, nedges = int(kargs[4]), int(kargs[5]), int(kargs[6])
            gy_u = _cot_opt(3)
            if not isinstance(gy_u, cp.ndarray):
                return True
            coe_cnt, coe_edge_t, coe_other_t, coe_ovf = self.soa_cache.get_coe_topo_soa(kargs[2], ncells, nedges)
            dg.reserve_reads(gy_u, kargs[0], kargs[1])
            g_ru, acc_ru = dg.buf_mode(kargs[1])
            nchunks = (nlev + 7) // 8
            ge, be = _g1d(nchunks * nedges)
            self.fns["recover_evel_edge"](ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_ru),
                kargs[0], kargs[2], gy_u, g_ru,
            ))
            g_rho, acc_rho = dg.buf_mode(kargs[0])
            gc, bc = _g1d(nchunks * ncells)
            self.fns["recover_evel_cell"](gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(acc_rho),
                coe_cnt, coe_edge_t, coe_other_t,
                kargs[0], kargs[1], gy_u, g_rho,
            ))
            if coe_ovf is not None:
                ovf_n, o_ids, o_ptr, o_edge, (o_oth,) = coe_ovf
                self.fns["recover_evel_coe_ovf"]((ovf_n * nlev,), (128,), (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(ovf_n),
                    o_ids, o_ptr, o_edge, o_oth, kargs[0], kargs[1], gy_u, g_rho,
                ))
            return _finish()

        return False


class _IntArgs:
    """A launch's scalar arguments read as integers (sizes)."""

    __slots__ = ("a",)

    def __init__(self, a: list) -> None:
        self.a = a

    def __getitem__(self, i: int) -> int:
        return int(self.a[i])


class PrunedSnapshotHbmAdjointEngine(HbmFirstCompiledAdjointEngine):
    """HbmFirstCompiledAdjointEngine with 77-kernel PRIMAL_READ_INDICES, Frozen-FCT dead-tape pruning,
    4-kernel fused acoustic column AD, and Pure-FP32 Zero-Atomic SOA Gather Kernel Suite.
    """

    def __init__(
        self,
        *args: Any,
        tuned_suite: Optional[LevelHoistedDycoreKernelSuite] = None,
        freeze_fct_limiter_ad: bool = False,
        hold_fct_bounds_ad: bool = False,
        zero_atomic_gather: Optional[bool] = None,
        fused_acoustic_col: Optional[bool] = None,
        dead_tape_prune: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.tuned_suite = (
            tuned_suite
            if tuned_suite is not None
            else LevelHoistedDycoreKernelSuite(
                zero_atomic_gather=zero_atomic_gather,
                fused_acoustic_col=fused_acoustic_col,
                dead_tape_prune=dead_tape_prune,
            )
        )
        self.freeze_fct_limiter_ad = bool(freeze_fct_limiter_ad)
        self.hold_fct_bounds_ad = bool(hold_fct_bounds_ad)
        self.dead_tape_prune = (
            self.tuned_suite.dead_tape_prune if dead_tape_prune is None else bool(dead_tape_prune)
        )
        self.fused_acoustic_col = (
            self.tuned_suite.fused_acoustic_col if fused_acoustic_col is None else bool(fused_acoustic_col)
        )
        self.tuned_hits = 0
        self.fused_acoustic_col_hits = 0
        self.chain_acoustic_col_hits = 0
        self._ac_col_seq: list[dict[str, Any]] = []
        self._ac_col_op_len: int = -1
        self._rev_idx = -1                 # the running reverse operation's place on the tape
        self._p0_mark: Optional[Tuple[int, int, int]] = None

    def reverse_all(self) -> None:
        self._p0_mark = None
        super().reverse_all()

    def _mark_p0(self, tok: Any) -> None:
        """acoustic_ru's reverse wrote ru_p's gradient, a whole buffer of its own, with 0 added (DAMP_P0): no word
        there is -0. Good for the next reverse operation only (adopt_grad)."""
        self._p0_mark = None
        g = self._grad_by_root.get(tok.bid) if tok is not None else None
        if g is not None and tok.elem_off == 0 and tok.size == tok.root_size == int(g.size):
            self._p0_mark = (self._rev_idx, int(g.data.ptr), int(g.size))

    def reset_step(self) -> None:
        super().reset_step()
        self.tuned_hits = 0
        self.fused_acoustic_col_hits = 0
        self.chain_acoustic_col_hits = 0
        self._ac_col_seq.clear()
        self._ac_col_op_len = -1

    def adopt_grad(self, arr: Any, cot: cp.ndarray) -> None:
        """add_grad(arr, cot) for a cotangent this reverse operation took from arr's own gradient and passes through
        unchanged (an in-place update). When arr has no gradient now and covers its whole buffer, cot becomes its
        gradient with 0 added in place: the words add_grad gives (0 + cot) without a zeroed buffer and a second pass.
        WOOF_RDA_DYN_ADOPT=0: add_grad."""
        if self.offload_intermediates and _exact_on("WOOF_RDA_DYN_ADOPT") and isinstance(cot, cp.ndarray) \
                and cot.dtype == self._grad_dtype and cot.flags.c_contiguous:
            tok = self._tok(arr)
            if (
                tok.bid not in self._grad_by_root
                and tok.elem_off == 0
                and tok.size == tok.root_size == cot.size
                and tuple(cot.shape) == tuple(tok.shape)
                and tuple(cot.strides) == tuple((st // tok.dtype.itemsize) * self._grad_itemsize for st in tok.strides)
            ):
                # 0 + x is x but for -0. The momentum update's reverse just before (the operation after this one on
                # the tape) wrote this very buffer whole with 0 added (_mark_p0): adding it again changes no word.
                # WOOF_RDA_DYN_DAMP_P0=0: added.
                m, self._p0_mark = self._p0_mark, None
                if not (
                    m is not None
                    and m[0] == self._rev_idx + 1
                    and m[1] == int(cot.data.ptr)
                    and m[2] == int(cot.size)
                    and _exact_on("WOOF_RDA_DYN_DAMP_P0")
                ):
                    cot += cot.dtype.type(0)
                self._grad_by_root[tok.bid] = cot.reshape(-1)
                return
        self._p0_mark = None
        self.add_grad(arr, cot)

    def take_over_grad(self, arr: Any, cot: Any) -> bool:
        """A cotangent this reverse operation took (its own buffer) becomes arr's new gradient as it is, -0 kept: for
        a kernel that would write that gradient as a copy of it (acoustic_ru's edge pass with ru_avg's gradient new:
        g_ruavg = gy_ruavg). Only where the copy would go to a new gradient of its own (_fast_grad_empty: arr has no
        gradient now and covers its whole buffer, C-ordered, the cotangent in that layout). True: taken over, the
        kernel is to write nothing there. THE BREAKAGE THIS PREVENTS: a pass over the field writing a copy of a buffer
        that is dropped once written. WOOF_RDA_DYN_RU_RAVG_ADOPT=0 (read by the caller): the copy."""
        if not (self.offload_intermediates and isinstance(cot, cp.ndarray) and cot.dtype == self._grad_dtype
                and cot.flags.c_contiguous and isinstance(arr, (_BufToken, cp.ndarray))):
            return False
        tok = self._tok(arr)
        if (
            tok.bid in self._grad_by_root
            or tok.dtype not in (cp.float32, cp.float64)
            or tok.elem_off != 0
            or not (tok.size == tok.root_size == int(cot.size))
            or tuple(cot.shape) != tuple(tok.shape)
            or tuple(cot.strides) != tuple((st // tok.dtype.itemsize) * self._grad_itemsize for st in tok.strides)
        ):
            return False
        self._grad_by_root[tok.bid] = cot.reshape(-1)
        return True

    def add_grad(self, arr: Any, delta: cp.ndarray) -> None:
        """add_grad, with a gradient that is new and covers its whole buffer written in one pass: 0 + delta, the words
        the zero fill and the add in place give (0 + x is x but for -0, which becomes 0, in both), without the fill and
        its read. THE BREAKAGE THIS PREVENTS: each new gradient that an in-place update's reverse hands on (add_pair,
        acoustic_prepare, the split fluxes) was a zeroed buffer read again to add to: two passes over the field where
        one does. WOOF_RDA_DYN_GRAD_ONE_PASS=0: the fill and the add."""
        if (
            self.offload_intermediates
            and isinstance(delta, cp.ndarray)
            and isinstance(arr, (_BufToken, cp.ndarray))
            and _exact_on("WOOF_RDA_DYN_GRAD_ONE_PASS")
        ):
            tok = self._tok(arr)
            if (
                tok.bid not in self._grad_by_root
                and tok.dtype in (cp.float32, cp.float64)
                and tok.elem_off == 0
                and tok.size == tok.root_size
                and int(delta.size) == int(tok.size)
                and _c_strides(tok.shape, int(tok.dtype.itemsize)) == tuple(int(s) for s in tok.strides)
            ):
                gd = np.dtype(self._grad_dtype)
                g_flat = cp.empty(tok.root_size, dtype=gd)
                cp.add(gd.type(0), delta.astype(gd, copy=False).reshape(tok.shape), out=g_flat.reshape(tok.shape))
                self._grad_by_root[tok.bid] = g_flat
                return
        super().add_grad(arr, delta)

    def _capture_host_snapshot(self, arr: Any, tok: _BufToken) -> Any:
        """EXPERIMENTAL, off by default, not exact: WOOF_RDA_TAPE_BF16=1 keeps the tape's float32 fields as bfloat16
        (8 bits of significand), half the bytes, so a step's tape fits the card in fewer windows; the reverse then
        linearises about the rounded fields and its gradients differ from the exact ones (4 steps on the 129,042-column
        mesh: relative L2 difference 3-10% by field, against 3e-7 to 4e-4 between two exact runs). Read at each
        snapshot."""
        if (
            getattr(arr, "dtype", None) == cp.float32
            and getattr(arr, "ndim", 0) >= 2
            and _env_flag("WOOF_RDA_TAPE_BF16", False)
        ):
            return self.capture_arena_snapshot(arr, tok, mode="bf16")
        return self.capture_arena_snapshot(arr, tok, mode="f32")

    # ---- Exact tape savings: words the tape already holds are not copied again (WOOF_RDA_TAPE_DEDUP=0: copied) ----
    # THE BREAKAGE THIS PREVENTS: 4.7 of the 25.5 GiB a dynamics step taped at 129,042 cells were copies of words the
    # tape held already (acoustic_prepare_v841 at small step > 1 is declared to write five buffers and writes one, so
    # the next readers copied four unchanged buffers again; at small step 1 it zeroes five buffers, each then copied as
    # a snapshot of zeros), and the step needed two tape windows, so its forward ran 1.4 times.

    def _unread_args(self, kname: str, kargs_list: list[Any]) -> Tuple[int, ...]:
        """Arguments this launch's reverse never reads, kept as tokens instead of copies."""
        if (
            kname in ("acoustic_ru_v841", "acoustic_ru_chunk_v841")
            and len(kargs_list) > 16
            and int(kargs_list[3]) == 1
            and (self.tuned_suite.zero_atomic_gather or self.dead_tape_prune)
            and self.use_fast_gather
            and tape_dedup_on()
        ):
            # small step 1: ru_p = dts * tend_ru; the reverse (LevelHoistedDycoreKernelSuite.dispatch, small step 1)
            # reads neither rho_pp (15) nor rtheta_pp (16)
            return (15, 16)
        return ()

    def _outs_kept(self, kname: str, kargs_list: list[Any], toks: Dict[int, Any]) -> Tuple[int, ...]:
        """Declared outputs of this launch whose words it leaves as they were: their snapshots stay current."""
        if kname == "acoustic_prepare_v841" and len(kargs_list) > 7 and tape_dedup_on():
            if int(kargs_list[2]) > 1:
                return (3, 4, 6, 7)      # small step > 1 writes rtheta_pp_old (5) only, as a copy of rtheta_pp (4)
            return (3, 4, 5, 6, 7)       # small step 1 writes zeros into all five (below)
        return ()

    def _note_written_words(self, kname: str, kargs_list: list[Any], toks: Dict[int, Any]) -> None:
        """What the tape knows of the words a kept-output launch wrote (acoustic_prepare_v841)."""
        nlev, ncells = int(kargs_list[0]), int(kargs_list[1])
        full = {
            oi: (toks.get(oi) is not None and toks[oi].elem_off == 0 and toks[oi].size == toks[oi].root_size
                 and toks[oi].dtype == cp.float32 and kargs_list[oi].flags.c_contiguous
                 and tuple(toks[oi].shape) == ((nlev + 1, ncells) if oi in (3, 7) else (nlev, ncells)))
            for oi in (3, 4, 5, 6, 7)
        }
        if int(kargs_list[2]) == 1:
            # every word of the five buffers is now 0
            for oi in (3, 4, 5, 6, 7):
                if oi in toks:
                    if full[oi]:
                        self._host_val_by_bid[toks[oi].bid] = zero_snapshot(toks[oi])
                    else:
                        self._host_val_by_bid.pop(toks[oi].bid, None)
            return
        # rtheta_pp_old (5) now holds the words of rtheta_pp (4): the snapshot of those words serves both
        self._host_val_by_bid.pop(toks[5].bid, None)
        src = self._host_val_by_bid.get(toks[4].bid)
        if (
            full[4] and full[5]
            and isinstance(src, _HbmSnap)
            and src.flat_root
            and getattr(src, "mode", "f32") in ("f32", "zero")
            and tuple(src.shape) == tuple(toks[5].shape)
        ):
            self._host_val_by_bid[toks[5].bid] = src

    # ---- Exact tape savings: outputs the reverse can compute again (WOOF_RDA_TAPE_RECOMPUTE=0: copied) ------------
    #: kernel -> (outputs written whole, outputs updated in place, outputs not kept) for the launches whose outputs the
    #: tape keeps as a recipe (the launch and the snapshots of its inputs) instead of a copy. Each is a forward kernel
    #: without atomics: the same launch on the same words writes the same words. Only an output the launch writes in
    #: every word of the buffer is kept so (written whole, or updated in place from a snapshot of its input words);
    #: the outputs not kept are scratch at the rerun (no output kept reads them).
    RECOMPUTE = {
        # rs, ts from the momentum, w and perturbation fields at the substep's start
        "acoustic_rs_ts_chunk_v841": ((22, 23), (), ()),
        # rw_p after the explicit right-hand side; ww_avg (16) is scratch
        "acoustic_column_pre_v841": ((), (13,), (16,)),
        # ru_p after the momentum update (ru_avg, 18, scratch); at small step 1 ru_p = dts * tend_ru, nothing else read
        "acoustic_ru_v841": ((), (17,), (18,)),
        # ru_p after the divergence damping
        "divergence_damping_f32": ((), (10,), ()),
        # the scalar transport's high-order edge values and vertical fluxes, and the limiter's low-order parts
        "transport_edge_values_hoist_v841": ((12,), (), ()),
        "transport_edge_values_mono_hoist_v841": ((12,), (), ()),
        "transport_vertical_flux": ((8,), (), ()),
        "fct_minmax_source_elem_v841": ((10, 11, 12), (), ()),
        "fct_vertical_low_order_v841": ((9, 10, 11, 12), (), ()),
        "fct_edge_residual_elem_v841": ((10, 11), (), ()),
        # the large step's diagnostics from the recovered momentum: ru (recover_edges; flux_u, 7, aliases ru_avg_p,
        # 5, neither read for ru), u, rho_edge and ke_edge, the vertex and cell diagnostics, pv and its gradients, and
        # the mass flux divergence
        "recover_edges_f32": ((6,), (), (5, 7)),
        "recover_edge_velocity_f32": ((3,), (), ()),
        "edge_fields_from_saved_u_f32": ((8, 9), (), ()),
        "vertex_diagnostics_v841_f32": ((11, 12, 13), (), ()),
        "cell_diagnostics_chunk_v841_f32": ((17, 18), (), ()),
        "pv_edge_base_f32": ((5,), (), ()),
        "pv_cell_chunk_v841_f32": ((11,), (), ()),
        "pv_apvm_v841_f32": ((14, 15), (13,), ()),
        "mass_flux_divergence_chunk_v841_f32": ((10,), (), ()),
    }

    #: kernel -> the words each output written whole holds, from the launch's sizes: a recipe is made only when the
    #: buffer is exactly that size (a launch writing part of a larger buffer keeps its copy: the rest is not its words)
    RECOMPUTE_WORDS = {
        "acoustic_rs_ts_chunk_v841": lambda a: {22: a[0] * a[1], 23: a[0] * a[1]},
        "acoustic_ru_v841": lambda a: {17: a[0] * a[1]},
        "transport_edge_values_hoist_v841": lambda a: {12: a[0] * a[1] * a[3]},
        "transport_edge_values_mono_hoist_v841": lambda a: {12: a[0] * a[1] * a[3]},
        "transport_vertical_flux": lambda a: {8: a[0] * (a[1] + 1) * a[2]},
        "fct_minmax_source_elem_v841": lambda a: {10: a[0] * a[1] * a[2], 11: a[0] * a[1] * a[2],
                                                  12: a[0] * a[1] * a[2]},
        "fct_vertical_low_order_v841": lambda a: {9: a[0] * a[1] * a[2], 10: a[0] * (a[1] + 1) * a[2],
                                                  11: a[0] * a[1] * a[2], 12: a[0] * a[1] * a[2]},
        "fct_edge_residual_elem_v841": lambda a: {10: a[0] * a[1] * a[3], 11: a[0] * a[1] * a[3]},
        "recover_edges_f32": lambda a: {6: a[0] * a[1]},
        "recover_edge_velocity_f32": lambda a: {3: a[4] * a[6]},
        "edge_fields_from_saved_u_f32": lambda a: {8: a[5] * a[7], 9: a[5] * a[7]},
        "vertex_diagnostics_v841_f32": lambda a: {11: a[7] * a[9], 12: a[7] * a[9], 13: a[7] * a[9]},
        "cell_diagnostics_chunk_v841_f32": lambda a: {17: a[11] * a[12], 18: a[11] * a[12]},
        "pv_edge_base_f32": lambda a: {5: a[2] * a[3]},
        "pv_cell_chunk_v841_f32": lambda a: {11: a[6] * a[7]},
        "pv_apvm_v841_f32": lambda a: {14: a[9] * a[11], 15: a[9] * a[11]},
        "mass_flux_divergence_chunk_v841_f32": lambda a: {10: a[6] * a[7]},
    }

    #: recipes left off unless asked for (WOOF_RDA_TAPE_RECOMPUTE_<KERNEL>=1, for a tape that does not fit one window
    #: without them): exact, but ru_p's recipes chain through every substep of a large step (the large step's
    #: recovered momentum reads the last ru_p), so the reverse runs all of that step's momentum updates and dampings
    #: again at once and keeps them. At 129,042 columns, --max-vram-gib 27.8: with them the tape is 8.78 GiB, the pool
    #: beside it 9.88 GiB and the dynamics reverse 557 ms a step; without them 11.60 GiB, 7.48 GiB and 535 ms, still
    #: one window. The column's rw_p after the explicit right-hand side (acoustic_column_pre_v841) is copied too: its
    #: recipe reran the forward launch for each substep's sweep reverse, 0.3 ms of each 2.0 ms column reverse; copied,
    #: the tape is 12.03 GiB (0.43 GiB more) and the dynamics 7.8 ms a step less (bench, 4 steps).
    RECOMPUTE_OPT_IN = frozenset({"acoustic_ru_v841", "divergence_damping_f32", "acoustic_column_pre_v841"})

    def _recipe_switch(self, kname: str) -> bool:
        return tape_recompute_on() and _env_flag("WOOF_RDA_TAPE_RECOMPUTE_" + kname.upper(),
                                                 kname not in self.RECOMPUTE_OPT_IN)

    def _recipe_spec(self, kname: str, kargs_list: list[Any]):
        spec = self.RECOMPUTE.get(kname)
        if spec is not None and kname == "acoustic_ru_v841" and int(kargs_list[3]) == 1:
            # small step 1 reads tend_ru (14) only: ru_p written whole, every other array argument unread
            return ((17,), (), (18, 10, 11, 12, 13, 15, 16))
        return spec

    def _recipe_before(self, kname, kernel_fn, grid, block, kwargs, kargs_list, toks):
        """Before a launch: its recipe (the snapshots of the words it reads), or None."""
        spec = self._recipe_spec(kname, kargs_list)
        if spec is None or not self._recipe_switch(kname):
            return None
        outs, inout, scratch = spec
        provides = tuple(outs) + tuple(inout)
        for j in provides:
            tk = toks.get(j)
            if tk is None or not (tk.elem_off == 0 and tk.size == tk.root_size and kargs_list[j].flags.c_contiguous):
                return None
        if outs:
            words = self.RECOMPUTE_WORDS.get(kname)
            try:
                want = words(_IntArgs(kargs_list)) if words else {}
            except (TypeError, ValueError, IndexError):
                return None
            if any(int(kargs_list[j].size) != want.get(j, -1) for j in outs):
                return None
        args: list = []
        fresh: dict = {}
        for j, a in enumerate(kargs_list):
            if not isinstance(a, cp.ndarray):
                args.append(a)
                continue
            if not a.flags.c_contiguous:
                return None
            tk = toks[j]
            if tk.bid in self._static_bids and j not in outs and j not in inout:
                args.append(a)
                continue
            if j in outs or j in scratch:
                fresh[j] = (tuple(a.shape), a.dtype, None)
                args.append(None)
                continue
            sn = self._capture_host_snapshot(a, tk)
            if sn is _TW_SKIPPED or sn is None:
                return None
            if j in inout:
                fresh[j] = (tuple(a.shape), a.dtype, sn)
                args.append(None)
            else:
                args.append(sn)
        return _Recompute(kernel_fn, grid, block, dict(kwargs), args, fresh), provides

    def _fast_grad_empty(self, arr: Any) -> Optional[Tuple[cp.ndarray, bool]]:
        """Allocate uninitialized `cp.empty` grad buffer on first write (full-root contiguous only)."""
        if not self.offload_intermediates:
            return None
        if not isinstance(arr, (_BufToken, cp.ndarray)):
            return None
        tok = self._tok(arr)
        if tok.dtype not in (cp.float32, cp.float64):
            return None
        g_flat = self._grad_by_root.get(tok.bid)
        if g_flat is None:
            if tok.size == tok.root_size and tok.elem_off == 0:
                g_flat = cp.empty(tok.root_size, dtype=self._grad_dtype)
                self._grad_by_root[tok.bid] = g_flat
                itemsize = tok.dtype.itemsize
                g_item = self._grad_itemsize
                g_strides = tuple((s // itemsize) * g_item for s in tok.strides)
                view = cp.ndarray(shape=tok.shape, dtype=self._grad_dtype, memptr=g_flat.data, strides=g_strides)
                return view, True
            return None
        itemsize = tok.dtype.itemsize
        g_item = self._grad_itemsize
        g_strides = tuple((s // itemsize) * g_item for s in tok.strides)
        memptr = g_flat.data + tok.elem_off * g_item
        view = cp.ndarray(shape=tok.shape, dtype=self._grad_dtype, memptr=memptr, strides=g_strides)
        return view, False

    def _frz(self, kname: str) -> bool:
        """Whether this kernel's reverse holds the limiter (fct_held_kernels), read at each launch."""
        return kname in fct_held_kernels(self.freeze_fct_limiter_ad, self.hold_fct_bounds_ad)

    def _resolve_primal_reads(self, kname: str, kargs_list: list[Any]) -> Optional[FrozenSet[int]]:
        if not self.use_fast_gather:
            return None
        if not self.dead_tape_prune:
            return LEGACY_PRIMAL_READ_INDICES.get(kname)
        # Dynamic sstep==1 optimization: acoustic_ru_v841 reads ZERO primal arrays on small_step==1!
        if kname == "acoustic_ru_v841" and len(kargs_list) > 3 and int(kargs_list[3]) == 1:
            return frozenset()
        if self._frz(kname) and kname in PRIMAL_READ_INDICES_FROZEN_FCT:
            return PRIMAL_READ_INDICES_FROZEN_FCT[kname]
        return COMPLETE_PRIMAL_READ_INDICES.get(kname)

    def _resolve_saved_list(
        self,
        saved_args: list[Any],
        toks: dict[int, _BufToken],
    ) -> list[Any]:
        rev_args: list[Any] = []
        for i, sa in enumerate(saved_args):
            if isinstance(sa, _HbmSnap):
                tmp = sa.arr if getattr(sa, "mode", "f32") == "f32" else self.unpack_arena_snapshot(sa)
                self._temp_arr_to_tok[id(tmp)] = toks[i]
                rev_args.append(tmp)
            elif isinstance(sa, _RecomputedSnap):
                tmp = sa.words(self)
                self._temp_arr_to_tok[id(tmp)] = toks[i]
                rev_args.append(tmp)
            elif isinstance(sa, np.ndarray) and sa.ndim > 0:
                tmp = self._from_host(sa)
                self._temp_arr_to_tok[id(tmp)] = toks[i]
                rev_args.append(tmp)
            else:
                rev_args.append(sa)
        return rev_args

    #: the gradients uf_acoustic_column_chain_ad writes: (op, argument, accumulate bit, rows it writes whole: "lev"
    #: nlev, "ifc" nlev + 1). rs and ts are post_rt's and pre's both (the peephole checks they are the same buffers).
    CHAIN_GRADS = (
        ("pre", 5, 0, "lev"), ("pre", 6, 1, "lev"), ("rt", 6, 2, "ifc"),
        ("pw", 4, 3, "lev"), ("pw", 8, 4, "ifc"), ("pw", 9, 5, "ifc"), ("pw", 10, 6, "ifc"),
        ("sw", 3, 7, "ifc"), ("sw", 4, 8, "ifc"), ("sw", 5, 9, "ifc"),
        ("pre", 4, 10, "ifc"), ("pre", 7, 11, "ifc"), ("pre", 8, 12, "ifc"), ("pre", 9, 13, "lev"),
        ("pre", 13, 14, "ifc"), ("pre", 14, 15, "lev"), ("pre", 15, 16, "lev"), ("pre", 16, 17, "ifc"),
    )

    def _chain_col_ok(self, rec_pre, rec_sw, rec_pw, toks_rt) -> bool:
        """The column's four launches can be reversed as one (uf_acoustic_column_chain_ad): every gradient it writes is
        a buffer of its own. THE BREAKAGE THIS PREVENTS: two of them on one buffer would be added to in another order
        than the four kernels add (the one kernel holds each column's words of a buffer in one thread, in its order)."""
        by_op = {"pre": rec_pre["toks"], "sw": rec_sw["toks"], "pw": rec_pw["toks"], "rt": toks_rt}
        bids = []
        for op, ai, _bit, _rows in self.CHAIN_GRADS:
            tk = by_op[op].get(ai)
            if tk is None:
                return False
            bids.append(tk.bid)
        return len(set(bids)) == len(bids)

    def _make_chain_acoustic_col_rev(
        self,
        rec_pre: dict[str, Any],
        rec_sw: dict[str, Any],
        rec_pw: dict[str, Any],
        rec_rt: dict[str, Any],
    ) -> Callable[[], None]:
        """One reverse closure for acoustic_column_{post_rt -> post_w -> sweep -> pre}: uf_acoustic_column_chain_ad, the
        four reverse kernels' arithmetic in one launch, word for word (WOOF_RDA_DYN_COL_CHAIN=0: the four launches).
        It takes the cotangents the four would take (post_rt's rho_pp and rtheta_pp, then post_w's rw_p, which holds
        what post_rt adds to it, and ww_avg); what one kernel would hand the next through a fresh gradient buffer stays
        in the kernel; the gradients are resolved as the four resolve them, a fresh one written whole."""
        def _rev_chain() -> None:
            rt_toks = rec_rt["toks"]
            pw_toks = rec_pw["toks"]
            sw_toks = rec_sw["toks"]
            pre_toks = rec_pre["toks"]
            gy_rpp = self.take_and_zero_grad(rt_toks[10]) if 10 in rt_toks else None
            gy_rtpp = self.take_and_zero_grad(rt_toks[11]) if 11 in rt_toks else None
            gy_rwp = self.take_and_zero_grad(pw_toks[12]) if 12 in pw_toks else None
            gy_ww = self.take_and_zero_grad(pw_toks[13]) if 13 in pw_toks else None
            if gy_rpp is None and gy_rtpp is None and gy_rwp is None and gy_ww is None:
                for rec in (rec_pre, rec_sw, rec_pw, rec_rt):
                    rec["saved"].clear()
                return
            t_k0 = time.perf_counter() if self.profile_kernels else 0.0
            try:
                args = {
                    "pre": self._resolve_saved_list(rec_pre["saved"], pre_toks),
                    "sw": self._resolve_saved_list(rec_sw["saved"], sw_toks),
                    "pw": self._resolve_saved_list(rec_pw["saved"], pw_toks),
                    "rt": self._resolve_saved_list(rec_rt["saved"], rt_toks),
                }
                a_pre, a_sw, a_pw, a_rt = args["pre"], args["sw"], args["pw"], args["rt"]
                nlev, ncells = int(a_pre[0]), int(a_pre[1])
                dts = np.float32(a_pre[2])
                # post_rt runs where one of its cotangents is there (its reverse is skipped without either)
                rt_on = gy_rpp is not None or gy_rtpp is not None

                def _c(arr):
                    if arr is None:
                        return np.uint64(0)
                    if arr.dtype == cp.float32 and arr.flags.c_contiguous:
                        return arr
                    return cp.ascontiguousarray(arr, dtype=cp.float32)

                c_rpp, c_rtpp, c_rwp, c_ww = _c(gy_rpp), _c(gy_rtpp), _c(gy_rwp), _c(gy_ww)
                dg = _FastGradCtx(self.grad_view, self.add_grad, cp.float32, fast_empty_fn=self._fast_grad_empty)
                dg.reserve_reads(*(a for a in (c_rpp, c_rtpp, c_rwp, c_ww) if isinstance(a, cp.ndarray)))
                rows = {"lev": nlev, "ifc": nlev + 1}
                acc = 0
                grads = []
                for op, ai, bit, rk in self.CHAIN_GRADS:
                    if op == "rt" and not rt_on:
                        grads.append(np.uint64(0))
                        continue
                    arr = args[op][ai]
                    whole = tuple(getattr(arr, "shape", ())) == (rows[rk], ncells)
                    g, a = dg.buf_mode(arr, allow_overwrite=whole)
                    acc |= int(a) << bit
                    grads.append(g)
                gc, bc = _g1d(ncells)
                self.tuned_suite.fns["acoustic_col_chain"](gc, bc, (
                    np.int32(nlev), np.int32(ncells), dts, np.int32(acc), np.int32(1 if rt_on else 0),
                    a_rt[3], a_rt[6], a_rt[7], a_rt[8], a_rt[9], c_rpp, c_rtpp,
                    a_pw[3], a_pw[4], a_pw[5], a_pw[6], a_pw[7], a_pw[8], a_pw[11], c_rwp, c_ww,
                    a_sw[3], a_sw[4], a_sw[5], a_sw[6],
                    a_pre[3], a_pre[5], a_pre[6], a_pre[7], a_pre[8], a_pre[9], a_pre[10], a_pre[11], a_pre[12],
                    a_pre[14], a_pre[15],
                    *grads,
                ))
                dg.flush()
                self.tuned_suite.overwrite_grad_hits += dg.overwrite_hits
                self.fast_gather_hits += 4
                self.tuned_hits += 2
                self.chain_acoustic_col_hits += 1
                if self.profile_kernels:
                    cp.cuda.Stream.null.synchronize()
                    self.kernel_bwd_ms["uf::acoustic_column_chain_4x"] += (time.perf_counter() - t_k0) * 1000.0
                    self.kernel_bwd_calls["uf::acoustic_column_chain_4x"] += 1
            finally:
                self._temp_arr_to_tok.clear()
                for rec in (rec_pre, rec_sw, rec_pw, rec_rt):
                    rec["saved"].clear()

        return _rev_chain

    def _make_fused_acoustic_col_rev(
        self,
        rec_pre: dict[str, Any],
        rec_sw: dict[str, Any],
        rec_pw: dict[str, Any],
        rec_rt: dict[str, Any],
    ) -> Callable[[], None]:
        """Build 1 reverse closure fusing acoustic_column_{post_rt -> post_w -> sweep -> pre}."""
        def _rev_fused() -> None:
            rt_toks = rec_rt["toks"]
            pw_toks = rec_pw["toks"]
            sw_toks = rec_sw["toks"]
            pre_toks = rec_pre["toks"]

            gy_rpp_out  = self.take_and_zero_grad(rt_toks[10]) if 10 in rt_toks else None
            gy_rtpp_out = self.take_and_zero_grad(rt_toks[11]) if 11 in rt_toks else None
            gy_rwp_out  = self.take_and_zero_grad(pw_toks[12]) if 12 in pw_toks else None
            gy_ww_out   = self.take_and_zero_grad(pw_toks[13]) if 13 in pw_toks else None

            if (gy_rpp_out is None) and (gy_rtpp_out is None) and (gy_rwp_out is None) and (gy_ww_out is None):
                for rec in (rec_pre, rec_sw, rec_pw, rec_rt):
                    rec["saved"].clear()
                return

            t_k0 = time.perf_counter() if self.profile_kernels else 0.0
            try:
                a_pre = self._resolve_saved_list(rec_pre["saved"], pre_toks)
                a_sw  = self._resolve_saved_list(rec_sw["saved"],  sw_toks)
                a_pw  = self._resolve_saved_list(rec_pw["saved"],  pw_toks)
                a_rt  = self._resolve_saved_list(rec_rt["saved"],  rt_toks)

                nlev = int(a_pre[0])
                ncells = int(a_pre[1])
                dts = np.float32(a_pre[2])

                def _norm_opt(arr):
                    if arr is None:
                        return np.uint64(0)
                    if arr.dtype == cp.float32 and arr.flags.c_contiguous:
                        return arr
                    return cp.ascontiguousarray(arr, dtype=cp.float32)

                c_rpp  = _norm_opt(gy_rpp_out)
                c_rtpp = _norm_opt(gy_rtpp_out)
                c_rwp  = _norm_opt(gy_rwp_out)
                c_ww   = _norm_opt(gy_ww_out)

                dg = fast_gather._DirectGradCtx(self.grad_view, self.add_grad, cp.float32)
                dg.reserve_reads(c_rpp, c_rtpp, c_rwp, c_ww)

                g_rs       = dg.buf(pre_toks[5])
                g_ts       = dg.buf(pre_toks[6])
                g_coftz    = dg.buf(rt_toks[6])
                g_rho_zz   = dg.buf(pw_toks[4])
                g_w        = dg.buf(pw_toks[8])
                g_rw       = dg.buf(pw_toks[9])
                g_rw_save  = dg.buf(pw_toks[10])
                g_a_tri    = dg.buf(sw_toks[3])
                g_al_tri   = dg.buf(sw_toks[4])
                g_gm_tri   = dg.buf(sw_toks[5])
                g_tend_rw  = dg.buf(pre_toks[4])
                g_cofwr    = dg.buf(pre_toks[7])
                g_cofwz    = dg.buf(pre_toks[8])
                g_cofwt    = dg.buf(pre_toks[9])
                g_rwp_in   = dg.buf(pre_toks[13])
                g_rpp_in   = dg.buf(pre_toks[14])
                g_rtpp_in  = dg.buf(pre_toks[15])
                g_ww_in    = dg.buf(pre_toks[16])

                gc, bc = _g1d(ncells)
                self.tuned_suite.fns["acoustic_col_fused"](gc, bc, (
                    np.int32(nlev), np.int32(ncells), dts,
                    a_pre[3], a_rt[3], a_pw[5], a_pw[6], a_pw[7],
                    a_pre[10], a_pre[11], a_pre[12], a_pw[11], a_rt[7],
                    a_pw[4], a_pw[8], a_pre[5], a_pre[6],
                    a_pre[7], a_pre[8], a_pre[9], a_rt[6],
                    a_sw[3], a_sw[4], a_sw[5],
                    a_sw[6], a_rt[9], a_pre[14], a_pre[15],
                    c_rpp, c_rtpp, c_rwp, c_ww,
                    g_rs, g_ts, g_coftz,
                    g_rho_zz, g_w, g_rw, g_rw_save,
                    g_a_tri, g_al_tri, g_gm_tri,
                    g_tend_rw, g_cofwr, g_cofwz, g_cofwt,
                    g_rwp_in, g_rpp_in, g_rtpp_in, g_ww_in,
                ))
                dg.flush()
                self.fast_gather_hits += 4
                self.tuned_hits += 4
                self.fused_acoustic_col_hits += 1
                if self.profile_kernels:
                    cp.cuda.Stream.null.synchronize()
                    self.kernel_bwd_ms["uf::acoustic_column_fused_4x"] += (time.perf_counter() - t_k0) * 1000.0
                    self.kernel_bwd_calls["uf::acoustic_column_fused_4x"] += 1
            finally:
                self._temp_arr_to_tok.clear()
                for rec in (rec_pre, rec_sw, rec_pw, rec_rt):
                    rec["saved"].clear()

        return _rev_fused

    def record_cuda_launch(self, kernel_fn, kname: str, grid, block, kargs, kwargs: dict[str, Any]):
        if kname == "solve_region_validate_v841":
            return kernel_fn(grid, block, kargs, **kwargs)
        if not self.offload_intermediates:
            return super().record_cuda_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if self.tl_active and not self._in_hook:
            return self.run_cuda_tl_launch(kernel_fn, kname, grid, block, kargs, kwargs)
        if not self.active or self._in_hook:
            return kernel_fn(grid, block, kargs, **kwargs)
        self._in_hook = True
        try:
            if kname in NOOP_KERNELS:
                return kernel_fn(grid, block, kargs, **kwargs)
            kname = canonical_kernel(kname)

            entry = self.registry.get(kname)
            if entry is None:
                self.unhandled_kernels.append(kname)
                self._ac_col_seq.clear()
                return kernel_fn(grid, block, kargs, **kwargs)

            kargs_list = list(kargs)
            if kname == "tendency_w_to_omega" and len(kargs_list) > 13 and isinstance(kargs_list[13], cp.ndarray):
                out_tok = self._tok(kargs_list[13])
                if out_tok.bid not in self._written_ptrs:
                    src_tok = self._last_2d_written.get(out_tok.shape)
                    if isinstance(src_tok, _BufToken) and src_tok.bid != out_tok.bid:
                        self.record_copy_edge(src_tok, out_tok)

            in_set = set(entry.active_in_indices)
            out_idxs = list(entry.active_out_indices)
            out_set = set(out_idxs)
            primal_reads = self._resolve_primal_reads(kname, kargs_list)

            for at in self.tuned_suite.mesh_args.get(kname, ()):
                if isinstance(kargs_list[at], cp.ndarray):
                    bid = self._tok(kargs_list[at]).bid
                    if bid not in self._written_ptrs and bid not in self._protected_grad_roots:
                        self.mark_static(kargs_list[at])

            toks: dict[int, _BufToken] = {}
            saved_args: list[Any] = []
            unread = self._unread_args(kname, kargs_list)
            for i, a in enumerate(kargs_list):
                if isinstance(a, cp.ndarray):
                    tk = self._tok(a)
                    toks[i] = tk
                    is_dynamic = (tk.bid in self._written_ptrs) or (tk.bid in self._protected_grad_roots)
                    if tk.bid in self._static_bids:
                        saved_args.append(a)
                    elif i in unread:
                        saved_args.append(tk)
                    elif (not is_dynamic) and (i not in out_set):
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    elif primal_reads is not None:
                        if i in primal_reads:
                            saved_args.append(self._capture_host_snapshot(a, tk))
                        else:
                            saved_args.append(tk)
                    elif i in in_set:
                        saved_args.append(self._capture_host_snapshot(a, tk))
                    else:
                        saved_args.append(tk)
                else:
                    saved_args.append(a)

            recipe = self._recipe_before(kname, kernel_fn, grid, block, kwargs, kargs_list, toks)

            ptr_rows_off = self._capture_ptr_table_rows(kname, kargs_list)
            out_rows_off = (
                [(ii, ptrs, shape) for ii, ptrs, shape, _t in self._pointer_out_tables_of(kname, kargs_list)]
                if (getattr(self, "pointer_tables", False) and hasattr(self, "_pointer_out_tables_of"))
                else []
            )

            res = kernel_fn(grid, block, tuple(kargs_list), **kwargs)
            kept = self._outs_kept(kname, kargs_list, toks)
            for oi in out_idxs:
                if oi in toks:
                    tk = toks[oi]
                    self._written_ptrs.add(tk.bid)
                    if oi not in kept:
                        self._host_val_by_bid.pop(tk.bid, None)
                    if len(tk.shape) == 2:
                        self._last_2d_written[tk.shape] = tk
            if kept:
                self._note_written_words(kname, kargs_list, toks)
            if recipe is not None:
                rc, provides = recipe
                for j in provides:
                    self._host_val_by_bid[toks[j].bid] = _RecomputedSnap(rc, j, toks[j])

            # Skip dead _FWD_BRANCH_OUT_INDICES on frozen-FCT kernels when dead_tape_prune=True
            skip_branch = (
                self.dead_tape_prune
                and self._frz(kname)
                and (kname in FROZEN_FCT_SKIP_BRANCH_OUTS)
            )
            branch_outs_off = None if skip_branch else _FWD_BRANCH_OUT_INDICES.get(kname)
            fwd_out_snaps_off: dict[int, Any] = {}
            if branch_outs_off is not None:
                for oi in branch_outs_off:
                    if oi in toks:
                        fwd_out_snaps_off[oi] = self._capture_host_snapshot(kargs_list[oi], toks[oi])

            self.recorded_kernels.append(kname)
            self._budget_check_counter += 1
            if (self._budget_check_counter & 3) == 0 and self._over_budget():
                self._enforce_vram_budget()

            gdtype = getattr(self, "_grad_dtype", cp.float32)

            # Peephole check for the 4-kernel acoustic column [pre, sweep, post_w, post_rt]: the exact one-launch reverse
            # (WOOF_RDA_DYN_COL_CHAIN=0: the four launches, the same words). The fused kernel, which is not word for
            # word the four, only where WOOF_FUSED_ACOUSTIC_COL=1 asks for it.
            can_group_col = (
                self._tw is None          # a windowed run keeps its operations one for one
                and self.use_fast_gather
                and gdtype == cp.float32
                and not ptr_rows_off
                and not out_rows_off
            )
            can_fuse_col = (
                can_group_col
                and self.fused_acoustic_col
                and getattr(self, "fuse_acoustic_col_ok", True)   # tuned_compiled_model.tape_fits_as_stored
            )
            can_chain_col = can_group_col and not can_fuse_col and _exact_on("WOOF_RDA_DYN_COL_CHAIN")
            if (can_fuse_col or can_chain_col) and kname == "acoustic_column_post_rt_v841" and len(self._ac_col_seq) == 3:
                if self._ac_col_op_len == len(self._offload_ops) and len(self._offload_ops) >= 3:
                    rec_pre, rec_sw, rec_pw = self._ac_col_seq
                    pre_t, sw_t, pw_t = rec_pre["toks"], rec_sw["toks"], rec_pw["toks"]
                    if (
                        int(kargs_list[0]) == rec_pre["nlev"]
                        and int(kargs_list[1]) == rec_pre["ncells"]
                        and float(kargs_list[2]) == rec_pre["dts"]
                        and 9 in toks and toks[9].bid == pw_t[12].bid
                        and 4 in toks and toks[4].bid == pre_t[5].bid
                        and 5 in toks and toks[5].bid == pre_t[6].bid
                        and 10 in toks and toks[10].bid == pre_t[14].bid
                        and 11 in toks and toks[11].bid == pre_t[15].bid
                        and (can_fuse_col or self._chain_col_ok(rec_pre, rec_sw, rec_pw, toks))
                    ):
                        rec_rt = {
                            "nlev": int(kargs_list[0]),
                            "ncells": int(kargs_list[1]),
                            "dts": float(kargs_list[2]),
                            "toks": toks,
                            "saved": saved_args,
                        }
                        # Pop the 3 individual closures and push 1 fused closure!
                        self._offload_ops.pop()
                        self._offload_ops.pop()
                        self._offload_ops.pop()
                        self._ac_col_seq.clear()
                        self._ac_col_op_len = -1
                        if can_fuse_col:
                            fused_fn = self._make_fused_acoustic_col_rev(rec_pre, rec_sw, rec_pw, rec_rt)
                            self.record_custom_op("cuda::acoustic_column_fused_4x", fused_fn, snapshot_ids=(), auto_restore=False)
                        else:
                            chain_fn = self._make_chain_acoustic_col_rev(rec_pre, rec_sw, rec_pw, rec_rt)
                            self.record_custom_op("cuda::acoustic_column_chain_4x", chain_fn, snapshot_ids=(), auto_restore=False)
                        return res
                self._ac_col_seq.clear()
                self._ac_col_op_len = -1

            # The divergence damping recorded just before a momentum update at small step > 1, on the same ru_p:
            # its reverse runs next after this one's, takes the gradient of ru_p this one writes and adds 0 to it,
            # and reads it only where it is not 0 (uf_divergence_damping_gather_cell_ad, _coe_ovf_ad: gy == 0
            # skipped). This one's reverse writes it with 0 added; the damping then leaves the add out
            # (WOOF_RDA_DYN_DAMP_P0).
            damp_next = None
            if (
                kname == "acoustic_ru_v841"
                and self.offload_intermediates
                and self._offload_ops
                and int(kargs_list[3]) > 1
                and 17 in toks
                and toks[17].elem_off == 0
                and toks[17].size == toks[17].root_size
                and getattr(self._offload_ops[-1], "woof_damp_rup_bid", None) == toks[17].bid
            ):
                damp_next = self._offload_ops[-1]

            def _rev_offload():
                self._rev_idx = len(self._offload_ops)     # this operation's place on the tape (reverse_all pops)
                cots: dict[int, cp.ndarray] = {}
                for oi in out_idxs:
                    if oi in toks:
                        c_arr = self.take_and_zero_grad(toks[oi])
                        if c_arr is not None:
                            cots[oi] = c_arr
                for ii, ptrs, shape in out_rows_off:
                    stacked = self._take_row_grads(ptrs, shape)
                    if stacked is not None:
                        cots[ii] = stacked
                if not cots:
                    saved_args.clear()
                    fwd_out_snaps_off.clear()
                    ptr_rows_off.clear()
                    return
                t_k0 = time.perf_counter() if self.profile_kernels else 0.0
                rev_args: list[Any] = []
                fwd_outs_dev: dict[int, cp.ndarray] | None = None
                try:
                    rev_args = self._resolve_saved_list(saved_args, toks)
                    for ii, (vals, _targets) in ptr_rows_off.items():
                        rev_args[ii] = self._from_host(vals) if (isinstance(vals, np.ndarray) and vals.ndim > 0) else vals
                    if fwd_out_snaps_off:
                        fwd_outs_dev = {
                            oi: (
                                (fsa.arr if getattr(fsa, "mode", "f32") == "f32" else self.unpack_arena_snapshot(fsa))
                                if isinstance(fsa, _HbmSnap)
                                else fsa.words(self) if isinstance(fsa, _RecomputedSnap)
                                else (self._from_host(fsa) if (isinstance(fsa, np.ndarray) and fsa.ndim > 0) else fsa)
                            )
                            for oi, fsa in fwd_out_snaps_off.items()
                        }

                    # 0. Trajectory-frozen FCT limiter AD
                    if self._frz(kname):
                        if kname == "fct_limit_horizontal_elem_v841":
                            gy_res = cots.get(7)
                            if gy_res is not None:
                                ntr, nlev, ncells, nedges = int(rev_args[0]), int(rev_args[1]), int(rev_args[2]), int(rev_args[3])
                                gy_r = cp.ascontiguousarray(gy_res, dtype=gdtype)
                                dg = fast_gather._DirectGradCtx(self.grad_view, self.add_grad, gdtype)
                                try:
                                    g_res = dg.buf(rev_args[7])
                                    ge, be = _g1d(ntr * nlev * nedges)
                                    fast_gather._fn1_for("fast_fct_limit_horiz_edge_ad", gdtype)(ge, be, (
                                        np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                                        rev_args[4], rev_args[5], rev_args[6], rev_args[7], gy_r, g_res,
                                    ))
                                finally:
                                    dg.flush()
                            self.fast_gather_hits += 1
                            return
                        if kname == "fct_limit_vertical_elem_v841":
                            gy_res = cots.get(5)
                            if gy_res is not None:
                                ntr, nlev, ncells = int(rev_args[0]), int(rev_args[1]), int(rev_args[2])
                                gy_r = cp.ascontiguousarray(gy_res, dtype=gdtype)
                                dg = fast_gather._DirectGradCtx(self.grad_view, self.add_grad, gdtype)
                                try:
                                    g_res = dg.buf(rev_args[5])
                                    gi, bi = _g1d(ntr * (nlev + 1) * ncells)
                                    fast_gather._fn1_for("fast_fct_limit_vert_iface_ad", gdtype)(gi, bi, (
                                        np.int32(ntr), np.int32(nlev), np.int32(ncells),
                                        rev_args[3], rev_args[4], rev_args[5], gy_r, g_res,
                                    ))
                                finally:
                                    dg.flush()
                            self.fast_gather_hits += 1
                            return
                        if kname == "fct_horizontal_low_order_scale_elem_v841":
                            cots.pop(12, None)
                            cots.pop(13, None)
                            if not cots:
                                self.fast_gather_hits += 1
                                return
                        elif kname == "fct_vertical_low_order_v841":
                            cots.pop(11, None)
                            cots.pop(12, None)
                            if not cots:
                                self.fast_gather_hits += 1
                                return
                        elif kname == "fct_minmax_source_elem_v841":
                            cots.pop(11, None)
                            cots.pop(12, None)
                            if not cots:
                                self.fast_gather_hits += 1
                                return

                    # 1. Try Tuned Pure-FP32 Zero-Atomic SOA Gather Kernel Suite first!
                    # An argument a mesh table is built from is a mesh constant: from the next launch of this kernel on,
                    # the tape holds it by reference. THE BREAKAGE THIS PREVENTS: the edge signs and the transport
                    # coefficients were copied to host memory and back at every launch, and the tables then had to
                    # compare the content of each copy: two thirds of the deterministic sweep.
                    tables = self.tuned_suite.soa_cache
                    tables.table_args.clear()
                    self.tuned_suite.ru_p_grad_p0_ok = bool(
                        damp_next is not None
                        and self._offload_ops
                        and self._offload_ops[-1] is damp_next
                        and _exact_on("WOOF_RDA_DYN_DAMP_P0")
                    )
                    tuned = self.use_fast_gather and self.tuned_suite.dispatch(
                        kname,
                        rev_args,
                        cots,
                        self.add_grad,
                        self.grad_view,
                        grad_dtype=gdtype,
                        fwd_outputs=fwd_outs_dev,
                        freeze_fct_limiter_ad=self._frz(kname),
                        fast_empty_fn=self._fast_grad_empty,
                    )
                    if tables.table_args:
                        self.tuned_suite.mesh_args.setdefault(kname, set()).update(
                            at for at, a in enumerate(rev_args) if id(a) in tables.table_args
                        )
                    if tuned:
                        if self.tuned_suite.ru_p_grad_p0:
                            self._mark_p0(toks.get(17))
                        self.fast_gather_hits += 1
                        self.tuned_hits += 1
                        if self.profile_kernels:
                            cp.cuda.Stream.null.synchronize()
                            self.kernel_bwd_ms[f"uf::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                            self.kernel_bwd_calls[f"uf::{kname}"] += 1
                        return

                    # 2. Fallback to standard fast_gather (zero wengert hits!)
                    fg_kwargs: dict[str, Any] = {
                        "fwd_outputs": fwd_outs_dev,
                        "mesh_cache": self.mesh_cache,
                        "grad_dtype": gdtype,
                        "ptr_rows": (
                            {ii: (rev_args[ii], tgts) for ii, (_v, tgts) in ptr_rows_off.items()}
                            if ptr_rows_off
                            else None
                        ),
                        "primal_precision": getattr(self, "precision", "f32"),
                        "assume_geometry_static": True,
                        "freeze_fct_limiter_ad": self._frz(kname),
                    }
                    if self.use_fast_gather and fast_gather.dispatch_fast_gather_bwd(
                        kname, rev_args, cots, self.add_grad, self.grad_view, **fg_kwargs
                    ):
                        self.fast_gather_hits += 1
                        if self.profile_kernels:
                            cp.cuda.Stream.null.synchronize()
                            self.kernel_bwd_ms[f"fast::{kname}"] += (time.perf_counter() - t_k0) * 1000.0
                            self.kernel_bwd_calls[f"fast::{kname}"] += 1
                        return

                    raise RuntimeError(f"PrunedSnapshotHbmAdjointEngine unexpected wengert fallback on {kname}")
                finally:
                    self._temp_arr_to_tok.clear()
                    rev_args.clear()
                    fwd_outs_dev = None
                    saved_args.clear()
                    fwd_out_snaps_off.clear()
                    ptr_rows_off.clear()

            n_ops = len(self._offload_ops)
            self.record_custom_op(f"cuda::{kname}", _rev_offload, snapshot_ids=(), auto_restore=False)
            # (a tape window records only its own operations: tagged only when this one went on the tape)
            if (
                kname == "divergence_damping_f32"
                and self.offload_intermediates
                and 10 in toks
                and len(self._offload_ops) == n_ops + 1
            ):
                self._offload_ops[-1].woof_damp_rup_bid = toks[10].bid

            # Advance peephole acoustic column state machine after pushing _rev_offload
            if can_fuse_col or can_chain_col:
                if kname == "acoustic_column_pre_v841" and int(kargs_list[0]) <= 64 and 13 in toks and 16 in toks:
                    self._ac_col_seq = [{
                        "nlev": int(kargs_list[0]),
                        "ncells": int(kargs_list[1]),
                        "dts": float(kargs_list[2]),
                        "toks": toks,
                        "saved": saved_args,
                    }]
                    self._ac_col_op_len = len(self._offload_ops)
                elif (
                    kname == "acoustic_column_sweep_v841"
                    and len(self._ac_col_seq) == 1
                    and self._ac_col_op_len == len(self._offload_ops) - 1
                    and int(kargs_list[0]) == self._ac_col_seq[0]["nlev"]
                    and int(kargs_list[1]) == self._ac_col_seq[0]["ncells"]
                    and float(kargs_list[2]) == self._ac_col_seq[0]["dts"]
                    and 6 in toks and toks[6].bid == self._ac_col_seq[0]["toks"][13].bid
                ):
                    self._ac_col_seq.append({
                        "nlev": int(kargs_list[0]),
                        "ncells": int(kargs_list[1]),
                        "dts": float(kargs_list[2]),
                        "toks": toks,
                        "saved": saved_args,
                    })
                    self._ac_col_op_len = len(self._offload_ops)
                elif (
                    kname == "acoustic_column_post_w_v841"
                    and len(self._ac_col_seq) == 2
                    and self._ac_col_op_len == len(self._offload_ops) - 1
                    and int(kargs_list[0]) == self._ac_col_seq[0]["nlev"]
                    and int(kargs_list[1]) == self._ac_col_seq[0]["ncells"]
                    and float(kargs_list[2]) == self._ac_col_seq[0]["dts"]
                    and 12 in toks and toks[12].bid == self._ac_col_seq[0]["toks"][13].bid
                    and 13 in toks and toks[13].bid == self._ac_col_seq[0]["toks"][16].bid
                ):
                    self._ac_col_seq.append({
                        "nlev": int(kargs_list[0]),
                        "ncells": int(kargs_list[1]),
                        "dts": float(kargs_list[2]),
                        "toks": toks,
                        "saved": saved_args,
                    })
                    self._ac_col_op_len = len(self._offload_ops)
                else:
                    self._ac_col_seq.clear()
                    self._ac_col_op_len = -1
            else:
                self._ac_col_seq.clear()
                self._ac_col_op_len = -1

            return res
        finally:
            self._in_hook = False
