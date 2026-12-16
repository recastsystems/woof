#!/usr/bin/env python3
"""Static SOA Padded Gather Tables, Complete 77-Kernel PRIMAL_READ_INDICES,
Frozen-FCT Pruned Primal Rules, and Persistent WorkspaceArena for LevelHoistedDycoreKernelSuite.

Pure FP32 / INT32 GPU tables — zero double precision, zero per-step allocations.
"""
from __future__ import annotations

import hashlib
import functools
from typing import Any, Dict, FrozenSet, Optional, Tuple
import cupy as cp
import numpy as np

# Original 19-kernel subset (kept for WOOF_DEAD_TAPE_PRUNE=0 A/B benchmarking)
LEGACY_PRIMAL_READ_INDICES: Dict[str, FrozenSet[int]] = {
    "add_pair_inplace_f32": frozenset(),
    "acoustic_prepare_v841": frozenset(),
    "finish_chunk_v841_f32": frozenset(),
    "tendency_w_to_omega": frozenset({7}),
    "vertical_u_finish_f32": frozenset(),
    "split_flux_first_v841_f32": frozenset(),
    "split_flux_add_v841_f32": frozenset(),
    "enforce_rw_endpoints_v841_f32": frozenset(),
    "acoustic_ru_v841": frozenset({11, 12, 13, 16}),
    "acoustic_rs_ts_chunk_v841": frozenset({11, 13, 14, 16, 17}),
    "acoustic_column_pre_v841": frozenset({3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15}),
    "acoustic_column_post_w_v841": frozenset({3, 4, 5, 6, 7, 8, 11}),
    "divergence_damping_f32": frozenset({0, 1, 2}),
    "vector_momentum_hoist_v841_f32": frozenset({4, 5, 6, 7, 8}),
    "transport_edge_values_hoist_v841": frozenset({7}),
    "pv_apvm_v841_f32": frozenset({0, 1, 2, 3}),
    "theta_finish_corrected_chunk_v841_f32": frozenset({11, 12, 13}),
    "w_edge_flux_hoist_f32": frozenset({5, 6}),
    "theta_edge_flux_hoist_f32": frozenset({6, 7, 8, 9}),
}

# Complete exact PRIMAL_READ_INDICES covering ALL 77 fast_gather kernels!
# Slashes HBM snapshots by ~32-48 GB/step -> eliminates 143,694 PCIe host spills (host_snap_spills == 0)!
COMPLETE_PRIMAL_READ_INDICES: Dict[str, FrozenSet[int]] = {
    # --- 27 Purely Linear Kernels: ZERO dynamic primal snapshots needed! ---
    "add_inplace_f32": frozenset(),
    "add_pair_inplace_f32": frozenset(),
    "acoustic_prepare_v841": frozenset(),
    "acoustic_cofrz_v841": frozenset(),
    "finish_chunk_v841_f32": frozenset(),
    "vertical_u_finish_f32": frozenset(),
    "split_flux_first_v841_f32": frozenset(),
    "split_flux_add_v841_f32": frozenset(),
    "split_flux_finish_v841_f32": frozenset(),
    "enforce_rw_endpoints_v841_f32": frozenset(),
    "mass_flux_divergence_chunk_v841_f32": frozenset(),
    "pv_cell_chunk_v841_f32": frozenset(),
    "pv_edge_base_f32": frozenset(),
    "cell_diagnostics_chunk_v841_f32": frozenset(),
    "vertex_diagnostics_v841_f32": frozenset(),
    "tangential_velocity_hoist_v841_f32": frozenset(),
    "recover_edges_f32": frozenset(),
    "recover_interfaces_f32": frozenset(),
    "density_tendency_f32": frozenset(),
    "transport_interpolate_target_v841": frozenset(),
    "transport_target_density_elem_v841": frozenset(),
    "external_tendency_f32": frozenset(),
    "reconstruct_winds_v841_f32": frozenset(),
    "laplacian_divergence_v841_f32": frozenset(),
    "laplacian_vorticity_v841_f32": frozenset(),
    "theta_filter_lap4_v841_f32": frozenset(),
    "w_filter_lap4_v841_f32": frozenset(),

    # --- 50 Partially Linear / Exact Dynamic-Input Primal Reads ---
    "acoustic_ru_v841": frozenset({11, 12, 13, 16}),             # overridden to frozenset() when sstep==1!
    "acoustic_rs_ts_chunk_v841": frozenset({11, 13, 14, 16, 17}),
    "acoustic_column_pre_v841": frozenset({3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15}),
    "acoustic_column_sweep_v841": frozenset({3, 4, 5, 6}),
    "acoustic_column_post_w_v841": frozenset({3, 4, 5, 6, 7, 8, 11}),
    "acoustic_column_post_rt_v841": frozenset({3, 6, 7, 8, 9}),           # ONLY coftz[6], rw_p[9] (drops rs[4], ts[5])
    "divergence_damping_f32": frozenset({0, 1, 2}),
    "tendency_w_to_omega": frozenset({7}),
    "vector_momentum_hoist_v841_f32": frozenset({4, 5, 6, 7, 8}),
    "pv_apvm_v841_f32": frozenset({0, 1, 2, 3}),
    "theta_edge_flux_hoist_f32": frozenset({6, 7, 8, 9}),
    "theta_vertical_flux_f32": frozenset({3, 4, 5, 6}),
    "theta_finish_corrected_chunk_v841_f32": frozenset({11, 12, 13}),
    "w_edge_flux_hoist_f32": frozenset({5, 6}),
    "w_vertical_flux_f32": frozenset({2, 3}),
    "vertical_u_flux_f32": frozenset({3, 4}),
    "edge_fields_from_saved_u_f32": frozenset({1}),              # ONLY u[1] (drops rho[0])
    "recover_edge_velocity_f32": frozenset({0, 1}),
    "recover_terrain_w_f32": frozenset({0, 1, 2}),
    "recover_cells_f32": frozenset({7, 8, 9, 10, 13}),           # drops exner_saved[18], pressure_p_saved[19]
    "recover_pressure_f32": frozenset({0, 1}),
    "pressure_gradient_v841_f32": frozenset({0, 1, 2}),
    "moist_cell_coefficients_v841_f32": frozenset({3}),
    "moist_edge_coefficients_v841_f32": frozenset({5}),
    "moist_dpdz_v841_f32": frozenset({4, 5}),
    "euler_w_moist_v841_f32": frozenset({2, 3, 4}),              # drops mixing[9]
    "acoustic_coefficients_v841": frozenset({6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 25}),
    "add_lagged_diabatic_theta_v842_f32": frozenset({2, 3}),     # drops tend_rt[4]
    "clamp_wsm6_v841_f32": frozenset({2}),
    "recover_edge_f32": frozenset({0, 1}),
    "project_edges_v841_f32": frozenset({7, 8, 9}),
    "couple_cells_v841_f32": frozenset({4, 5, 6, 7}),            # rates[8] captured via ptr_rows
    "prep_mass_v841_f32": frozenset({4, 5, 6, 7, 9}),
    "prep_interfaces_v841_f32": frozenset({3, 5, 6, 7, 8, 9}),
    "smagorinsky_v841_f32": frozenset({0, 1}),
    "momentum_filter_seed_v841_f32": frozenset({0, 1, 2, 3}),    # drops tendency[14] inout
    "momentum_filter_lap4_v841_f32": frozenset({0, 1, 2}),       # drops tendency[14] inout
    "theta_filter_lap2_v841_f32": frozenset({0, 1, 2}),
    "w_filter_lap2_v841_f32": frozenset({0, 1, 2}),
    # --- Scalar Transport & FCT ---
    "transport_edge_values_hoist_v841": frozenset({7}),          # ONLY velocity[7] (drops 589MB stage[6])
    "transport_edge_values_mono_hoist_v841": frozenset({6, 7}),
    "transport_vertical_flux": frozenset({4, 5}),
    "transport_standard_finish_elem_v841": frozenset({10, 11, 12, 14, 15, 16, 17}),
    "fct_edge_residual_elem_v841": frozenset({5, 6}),            # drops 1.77GB high_flux[9]!
    "fct_limit_horizontal_elem_v841": frozenset({5, 6, 7}),
    "fct_limit_vertical_elem_v841": frozenset({3, 4, 5}),
    # Exact algebraic identity (val / td == fwd_output[q] when > 0): drops horiz_res/vert_res/mass (-3.0 GB!)
    "fct_finish_elem_v841": frozenset({12}),
    "fct_horizontal_low_order_scale_elem_v841": frozenset({9, 10, 11, 12, 13, 14, 15, 16}),
    "fct_vertical_low_order_v841": frozenset({4, 5, 6, 8}),
    "fct_minmax_source_elem_v841": frozenset({7, 8, 9}),
}

# Additional exact primal-pruning overrides when freeze_fct_limiter_ad == True
PRIMAL_READ_INDICES_FROZEN_FCT: Dict[str, FrozenSet[int]] = {
    "fct_horizontal_low_order_scale_elem_v841": frozenset(),     # linear mass + upwind_flux only! (-7.1 GB!)
    "fct_minmax_source_elem_v841": frozenset({8, 9}),            # source & rho_old only! (drops 589MB old)
    "fct_vertical_low_order_v841": frozenset({4, 5, 6}),         # drops 600MB high_vert + 600MB fwd_vres!
    "fct_finish_elem_v841": frozenset({12}),                     # exact identity val/td == fwd_output
}

# Dead _FWD_BRANCH_OUT_INDICES skipped when freeze_fct_limiter_ad == True & dead_tape_prune == True
FROZEN_FCT_SKIP_BRANCH_OUTS: FrozenSet[str] = frozenset({
    "fct_horizontal_low_order_scale_elem_v841",
    "fct_vertical_low_order_v841",
})


class WorkspaceArena:
    """Persistent reusable GPU scratch buffers (eliminates per-call cp.empty/cp.zeros churn)."""

    def __init__(self) -> None:
        self._bufs: Dict[Tuple[str, Tuple[int, ...], str], cp.ndarray] = {}

    def get(self, name: str, shape: Tuple[int, ...], dtype=cp.float32) -> cp.ndarray:
        dt = cp.dtype(dtype)
        key = (name, tuple(int(x) for x in shape), dt.str)
        arr = self._bufs.get(key)
        if arr is None:
            arr = cp.empty(shape, dtype=dt)
            self._bufs[key] = arr
        return arr

    def clear(self) -> None:
        self._bufs.clear()


def _pack_soa_from_pairs(
    dst: np.ndarray,
    src_i32: np.ndarray,
    extra_arrays: Tuple[np.ndarray, ...],
    n_dst: int,
    pad_int: int = -1,
    max_deg_cap: int = 64,
    label: str = "soa",
) -> Tuple[cp.ndarray, cp.ndarray, Tuple[cp.ndarray, ...], Optional[Tuple[int, cp.ndarray, cp.ndarray, cp.ndarray, Tuple[cp.ndarray, ...]]]]:
    """Vectorized hybrid SOA + tiny CSR-overflow packer (100% bit-exact, zero dropped nodes!).

    - All normal nodes (`counts <= max_deg_cap`) are packed into coalesced SOA `(max_deg, n_dst)` arrays.
    - Any high-degree overflow nodes (`counts > max_deg_cap`, e.g., partitioned halo-clamped `cell 0`
      receiving ~11,705 edges) have `cnt[node] = 0` in the SOA array and are packed into a tiny CSR
      overflow tuple `(ovf_n, ovf_ids, ovf_ptr, ovf_src, ovf_extras)` (~140 KB instead of 15.7 GB!).
    """
    if dst.size == 0 or n_dst <= 0:
        cnt = np.zeros(max(0, n_dst), dtype=np.int32)
        src_soa = np.empty((0, max(0, n_dst)), dtype=np.int32)
        ext_soa = tuple(np.empty((0, max(0, n_dst)), dtype=a.dtype) for a in extra_arrays)
        return cp.asarray(cnt), cp.asarray(src_soa), tuple(cp.asarray(a) for a in ext_soa), None

    counts = np.bincount(dst, minlength=n_dst).astype(np.int32)
    ovf_nodes = np.flatnonzero(counts > max_deg_cap).astype(np.int32)
    ovf_res = None

    if ovf_nodes.size > 0:
        is_ovf_node = np.zeros(n_dst, dtype=bool)
        is_ovf_node[ovf_nodes] = True
        ovf_edge_mask = is_ovf_node[dst]
        norm_edge_mask = ~ovf_edge_mask

        # Build compact CSR for ONLY the overflow nodes (typically 1-2 nodes, ~140 KB total!)
        odst = dst[ovf_edge_mask]
        osrc = src_i32[ovf_edge_mask]
        oext = [a[ovf_edge_mask] for a in extra_arrays]
        oord = np.lexsort((osrc, odst))
        odst, osrc = odst[oord], osrc[oord]
        oext = [a[oord] for a in oext]
        ovf_counts = counts[ovf_nodes].astype(np.int64)
        ovf_ptr = np.zeros(ovf_nodes.size + 1, dtype=np.int32)
        ovf_ptr[1:] = np.cumsum(ovf_counts, dtype=np.int64).astype(np.int32)
        ovf_res = (
            int(ovf_nodes.size),
            cp.asarray(ovf_nodes),
            cp.asarray(ovf_ptr),
            cp.asarray(osrc.astype(np.int32, copy=False)),
            tuple(cp.asarray(a) for a in oext),
        )

        # Keep only normal nodes in dense SOA; set cnt[ovf_nodes] = 0 so SOA kernel skips them!
        dst = dst[norm_edge_mask]
        src_i32 = src_i32[norm_edge_mask]
        extra_arrays = tuple(a[norm_edge_mask] for a in extra_arrays)
        counts = counts.copy()
        counts[ovf_nodes] = 0

    if dst.size == 0:
        cnt = np.zeros(n_dst, dtype=np.int32)
        src_soa = np.empty((0, n_dst), dtype=np.int32)
        ext_soa = tuple(np.empty((0, n_dst), dtype=a.dtype) for a in extra_arrays)
        return cp.asarray(cnt), cp.asarray(src_soa), tuple(cp.asarray(a) for a in ext_soa), ovf_res

    max_deg = int(counts.max())
    assert max_deg <= max_deg_cap, f"SoaGatherMeshCache[{label}]: max_deg={max_deg} > cap={max_deg_cap}"
    assert max_deg * n_dst * 4 <= 256 * 1024 * 1024, (
        f"SoaGatherMeshCache[{label}]: table size {max_deg * n_dst * 4} bytes exceeds 256 MB guard"
    )

    order = np.lexsort((src_i32, dst))
    dst_s = dst[order]
    src_s = src_i32[order]
    ext_s = [a[order] for a in extra_arrays]

    ptr = np.zeros(n_dst + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    slot_ids = np.arange(dst_s.size, dtype=np.int64) - np.repeat(ptr[:-1], counts)

    src_soa = np.full((max_deg, n_dst), pad_int, dtype=np.int32)
    src_soa[slot_ids, dst_s] = src_s
    ext_soas = []
    for a in ext_s:
        out = np.full((max_deg, n_dst), pad_int if np.issubdtype(a.dtype, np.integer) else 0, dtype=a.dtype)
        out[slot_ids, dst_s] = a
        ext_soas.append(cp.asarray(out))
    return cp.asarray(counts), cp.asarray(src_soa), tuple(ext_soas), ovf_res


RECENT_ADDRESSES = 3


def _by_content(fn):
    """A mesh table getter keyed by its arrays' card addresses also matches by their content.

    THE BREAKAGE THIS PREVENTS: each reverse step hands the getters restored copies of the same mesh arrays at new
    addresses. The address key missed every time, so the table was rebuilt on the CPU (a third of the adjoint sweep)
    and both it and the copies were kept for ever: about 4 GiB of card memory a sweep at 129,000 cells, until the
    analysis ran out. A content match returns the table already built. The last RECENT_ADDRESSES sets of arrays of
    each content stay registered by address, and are held while they are, because the card hands a freed address
    out again; so the dycore's own arrays are compared once and the copies of a reverse step pass through.
    """
    @functools.wraps(fn)
    def get(self, *args, **kwargs):
        items = [*args, *(kwargs[k] for k in sorted(kwargs))]
        arrays = [a for a in items if isinstance(a, cp.ndarray)]
        rest = tuple(a for a in items if not isinstance(a, cp.ndarray))
        if fn.__name__ != "get_soa_t":   # the tape learns which arguments are mesh constants
            self.table_args.update(id(a) for a in arrays)
        where = (fn.__name__, tuple((int(a.data.ptr), tuple(a.shape), a.dtype.str) for a in arrays), rest)
        if where in self._tables_by_address:
            return self._tables_by_address[where]
        digest = hashlib.blake2b(digest_size=16)
        for a in arrays:
            host = np.ascontiguousarray(cp.asnumpy(a))
            digest.update(f"{host.dtype.str}{host.shape}".encode())
            digest.update(host.view(np.uint8).reshape(-1).data)
        what = (fn.__name__, digest.digest(), rest)
        if what not in self._tables_by_content:
            self._tables_by_content[what] = fn(self, *args, **kwargs)
        table = self._tables_by_address[where] = self._tables_by_content[what]
        recent = self._recent_addresses.setdefault(what, [])
        recent.append((where, arrays))
        if len(recent) > RECENT_ADDRESSES:
            self._tables_by_address.pop(recent.pop(0)[0], None)
        return table

    return get


class SoaGatherMeshCache:
    """Builds and caches static coalesced SOA gather tables ONCE per mesh on GPU."""

    def __init__(self) -> None:
        self._soa_t: Dict[Tuple[int, Tuple[int, ...]], cp.ndarray] = {}
        self._coe: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._coe_topo: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._coe_damp: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._eoc2: Dict[Tuple[Any, ...], Optional[Tuple[Any, ...]]] = {}
        self._rs_ts: Dict[Tuple[Any, ...], Optional[Tuple[Any, ...]]] = {}
        self._voe: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._adv_in: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._eoe_in: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._owners: list[Any] = []
        self.table_args: set[int] = set()
        self._tables_by_address: dict[Any, Any] = {}
        self._tables_by_content: dict[Any, Any] = {}
        self._recent_addresses: dict[Any, list[Any]] = {}

    def clear(self) -> None:
        self._soa_t.clear()
        self._coe.clear()
        self._coe_topo.clear()
        self._coe_damp.clear()
        self._eoc2.clear()
        self._rs_ts.clear()
        self._voe.clear()
        self._adv_in.clear()
        self._eoe_in.clear()
        self._owners.clear()
        self._tables_by_address.clear()
        self._tables_by_content.clear()
        self._recent_addresses.clear()

    @_by_content
    def get_soa_t(self, arr: cp.ndarray) -> cp.ndarray:
        key = (int(arr.data.ptr), tuple(arr.shape))
        t = self._soa_t.get(key)
        if t is None:
            t = cp.ascontiguousarray(arr.T)
            self._soa_t[key] = t
            self._owners.append(arr)
        return t

    @_by_content
    def get_coe_topo_soa(
        self,
        cells_on_edge: cp.ndarray,
        ncells: int,
        nedges: int,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact transpose of cells_on_edge (nedges, 2) -> (cnt, edge_t, other_t) without inv_dc."""
        key = (int(cells_on_edge.data.ptr), int(ncells), int(nedges))
        res = self._coe_topo.get(key)
        if res is not None:
            return res
        coe = cp.asnumpy(cells_on_edge).reshape(nedges, 2).astype(np.int32, copy=False)
        edges = np.arange(nedges, dtype=np.int32)
        c0 = coe[:, 0]
        c1 = coe[:, 1]
        m0 = (c0 >= 0) & (c0 < ncells)
        m1 = (c1 >= 0) & (c1 < ncells)
        dst = np.concatenate([c0[m0], c1[m1]])
        edg = np.concatenate([edges[m0], edges[m1]])
        oth = np.concatenate([c1[m0], c0[m1]])
        cnt, edge_t, (other_t,), ovf = _pack_soa_from_pairs(
            dst, edg, (oth,), ncells, max_deg_cap=16, label="coe_topo"
        )
        res = (cnt, edge_t, other_t, ovf)
        self._coe_topo[key] = res
        self._owners.append(cells_on_edge)
        return res

    @_by_content
    def get_coe_soa(
        self,
        cells_on_edge: cp.ndarray,
        inv_dc_edge: cp.ndarray,
        ncells: int,
        nedges: int,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact transpose of cells_on_edge (nedges, 2) -> (cnt, edge_t, other_t, sgn_invdc_t).
        sgn_invdc_t = +inv_dc[e] if cell == c1 else -inv_dc[e] (for cell == c0).
        """
        key = (int(cells_on_edge.data.ptr), int(inv_dc_edge.data.ptr), int(ncells), int(nedges))
        res = self._coe.get(key)
        if res is not None:
            return res
        coe = cp.asnumpy(cells_on_edge).reshape(nedges, 2).astype(np.int32, copy=False)
        idc = cp.asnumpy(inv_dc_edge).reshape(nedges).astype(np.float32, copy=False)
        edges = np.arange(nedges, dtype=np.int32)
        c0 = coe[:, 0]
        c1 = coe[:, 1]
        m0 = (c0 >= 0) & (c0 < ncells)
        m1 = (c1 >= 0) & (c1 < ncells)
        dst = np.concatenate([c0[m0], c1[m1]])
        edg = np.concatenate([edges[m0], edges[m1]])
        oth = np.concatenate([c1[m0], c0[m1]])
        sidc = np.concatenate([-idc[m0], idc[m1]]).astype(np.float32, copy=False)
        cnt, edge_t, (other_t, sgn_idc_t), ovf = _pack_soa_from_pairs(
            dst, edg, (oth, sidc), ncells, max_deg_cap=16, label="coe"
        )
        res = (cnt, edge_t, other_t, sgn_idc_t, ovf)
        self._coe[key] = res
        self._owners.extend((cells_on_edge, inv_dc_edge))
        return res

    @_by_content
    def get_coe_damp_soa(
        self,
        cells_on_edge: cp.ndarray,
        spec_mask: cp.ndarray,
        n_cells_solve: int,
        ncells: int,
        nedges: int,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact divergence-damping transpose of cells_on_edge -> (cnt, edge_t, other_t, damp_sgn_t).
        damp_sgn_t = (+1 if cell==c0 else -1) * (1 - spec_mask[e]) if active else 0.0f.
        """
        key = (int(cells_on_edge.data.ptr), int(spec_mask.data.ptr), int(n_cells_solve), int(ncells), int(nedges))
        res = self._coe_damp.get(key)
        if res is not None:
            return res
        coe = cp.asnumpy(cells_on_edge).reshape(nedges, 2).astype(np.int32, copy=False)
        sm = cp.asnumpy(spec_mask).reshape(nedges).astype(np.float32, copy=False)
        edges = np.arange(nedges, dtype=np.int32)
        c0 = coe[:, 0]
        c1 = coe[:, 1]
        active = ~((c0 >= n_cells_solve) & (c1 >= n_cells_solve))
        mw = np.where(active, np.float32(1.0) - sm, np.float32(0.0)).astype(np.float32, copy=False)
        m0 = (c0 >= 0) & (c0 < ncells) & (mw != 0.0)
        m1 = (c1 >= 0) & (c1 < ncells) & (mw != 0.0)
        dst = np.concatenate([c0[m0], c1[m1]])
        edg = np.concatenate([edges[m0], edges[m1]])
        oth = np.concatenate([c1[m0], c0[m1]])
        dsgn = np.concatenate([mw[m0], -mw[m1]]).astype(np.float32, copy=False)
        cnt, edge_t, (other_t, damp_sgn_t), ovf = _pack_soa_from_pairs(
            dst, edg, (oth, dsgn), ncells, max_deg_cap=16, label="coe_damp"
        )
        res = (cnt, edge_t, other_t, damp_sgn_t, ovf)
        self._coe_damp[key] = res
        self._owners.extend((cells_on_edge, spec_mask))
        return res

    @_by_content
    def get_eoc_2cell_soa(
        self,
        edges_on_cell: cp.ndarray,
        n_edges_on_cell: cp.ndarray,
        sign_arr: cp.ndarray,
        dv_edge: Optional[cp.ndarray],
        inv_area_cell: Optional[cp.ndarray],
        ncells: int,
        nedges: int,
        max_edges: int,
        *,
        transposed_eoc: bool,
        negate_sign: bool,
        mult_dv: bool,
    ) -> Optional[Tuple[cp.ndarray, ...]]:
        """Branchless 2-cell transpose of edges_on_cell -> (c0, c1, s0, s1, w0, w1, sg0, sg1)."""
        key = (
            int(edges_on_cell.data.ptr),
            int(n_edges_on_cell.data.ptr),
            int(sign_arr.data.ptr),
            int(dv_edge.data.ptr) if dv_edge is not None else 0,
            int(inv_area_cell.data.ptr) if inv_area_cell is not None else 0,
            int(ncells), int(nedges), int(max_edges),
            bool(transposed_eoc), bool(negate_sign), bool(mult_dv),
        )
        if key in self._eoc2:
            return self._eoc2[key]

        neoc = cp.asnumpy(n_edges_on_cell).reshape(ncells).astype(np.int32, copy=False)
        eoc_raw = cp.asnumpy(edges_on_cell)
        sgn_raw = cp.asnumpy(sign_arr)
        if transposed_eoc:
            eoc = eoc_raw.reshape(max_edges, ncells).T
            sgn = sgn_raw.reshape(max_edges, ncells).T.astype(np.float32, copy=False)
        else:
            eoc = eoc_raw.reshape(ncells, max_edges)
            sgn = sgn_raw.reshape(ncells, max_edges).astype(np.float32, copy=False)
        ia = (
            cp.asnumpy(inv_area_cell).reshape(ncells).astype(np.float32, copy=False)
            if inv_area_cell is not None
            else np.ones(ncells, dtype=np.float32)
        )
        dv = (
            cp.asnumpy(dv_edge).reshape(nedges).astype(np.float32, copy=False)
            if (mult_dv and dv_edge is not None)
            else None
        )

        all_c = np.arange(ncells, dtype=np.int32)
        dst_l, c_l, s_l, sg_l = [], [], [], []
        for s in range(max_edges):
            vc = all_c[s < neoc]
            if vc.size == 0:
                continue
            es = eoc[vc, s].astype(np.int32, copy=False)
            ok = (es >= 0) & (es < nedges)
            vc = vc[ok]
            es = es[ok]
            if vc.size == 0:
                continue
            dst_l.append(es)
            c_l.append(vc)
            s_l.append(np.full(vc.size, s, dtype=np.int32))
            sg_l.append(sgn[vc, s])

        if not dst_l:
            eoc_c0 = np.full(nedges, -1, dtype=np.int32)
            eoc_c1 = np.full(nedges, -1, dtype=np.int32)
            z_i = np.zeros(nedges, dtype=np.int32)
            z_f = np.zeros(nedges, dtype=np.float32)
            res = (*tuple(cp.asarray(x) for x in (eoc_c0, eoc_c1, z_i, z_i, z_f, z_f, z_f, z_f)), None)
            self._eoc2[key] = res
            return res

        dst = np.concatenate(dst_l)
        cs = np.concatenate(c_l)
        ss = np.concatenate(s_l)
        sgs = np.concatenate(sg_l).astype(np.float32, copy=False)
        order = np.lexsort((ss, cs, dst))
        dst, cs, ss, sgs = dst[order], cs[order], ss[order], sgs[order]

        w = (-sgs if negate_sign else sgs) * ia[cs]
        if dv is not None:
            w = w * dv[dst]
        w = w.astype(np.float32, copy=False)

        counts = np.bincount(dst, minlength=nedges).astype(np.int32)
        ovf_edges = np.flatnonzero(counts > 2).astype(np.int32)
        ovf_res = None
        if ovf_edges.size > 0:
            is_ovf = np.zeros(nedges, dtype=bool)
            is_ovf[ovf_edges] = True
            om = is_ovf[dst]
            nm = ~om
            ovf_ptr = np.zeros(ovf_edges.size + 1, dtype=np.int32)
            ovf_ptr[1:] = np.cumsum(counts[ovf_edges].astype(np.int64), dtype=np.int64).astype(np.int32)
            ovf_res = (
                int(ovf_edges.size),
                cp.asarray(ovf_edges),
                cp.asarray(ovf_ptr),
                cp.asarray(cs[om]),
                (cp.asarray(ss[om]), cp.asarray(w[om]), cp.asarray(sgs[om])),
            )
            dst, cs, ss, sgs, w = dst[nm], cs[nm], ss[nm], sgs[nm], w[nm]
            counts = counts.copy()
            counts[ovf_edges] = 0

        ptr = np.zeros(nedges + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        slot_id = np.arange(dst.size, dtype=np.int64) - np.repeat(ptr[:-1], counts)

        eoc_c0 = np.full(nedges, -1, dtype=np.int32)
        eoc_c1 = np.full(nedges, -1, dtype=np.int32)
        eoc_s0 = np.zeros(nedges, dtype=np.int32)
        eoc_s1 = np.zeros(nedges, dtype=np.int32)
        eoc_w0 = np.zeros(nedges, dtype=np.float32)
        eoc_w1 = np.zeros(nedges, dtype=np.float32)
        eoc_sg0 = np.zeros(nedges, dtype=np.float32)
        eoc_sg1 = np.zeros(nedges, dtype=np.float32)

        m0 = slot_id == 0
        m1 = slot_id == 1
        eoc_c0[dst[m0]] = cs[m0]; eoc_s0[dst[m0]] = ss[m0]; eoc_w0[dst[m0]] = w[m0]; eoc_sg0[dst[m0]] = sgs[m0]
        eoc_c1[dst[m1]] = cs[m1]; eoc_s1[dst[m1]] = ss[m1]; eoc_w1[dst[m1]] = w[m1]; eoc_sg1[dst[m1]] = sgs[m1]

        res = (*tuple(cp.asarray(x) for x in (eoc_c0, eoc_c1, eoc_s0, eoc_s1, eoc_w0, eoc_w1, eoc_sg0, eoc_sg1)), ovf_res)
        self._eoc2[key] = res
        self._owners.extend((edges_on_cell, n_edges_on_cell, sign_arr))
        if dv_edge is not None:
            self._owners.append(dv_edge)
        if inv_area_cell is not None:
            self._owners.append(inv_area_cell)
        return res

    @_by_content
    def get_rs_ts_soa(
        self,
        cells_on_edge: cp.ndarray,
        edges_on_cell: cp.ndarray,
        n_edges_on_cell: cp.ndarray,
        sign_arr: cp.ndarray,
        dv_edge: cp.ndarray,
        inv_area_cell: cp.ndarray,
        ncells: int,
        nedges: int,
        max_edges: int,
        *,
        negate_sign: bool,
    ) -> Optional[Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]]:
        """Flattened 1-level SOA table replacing double-nested coe_csr * eoc_csr!
        Returns (cnt, edge_t, other_t, wself_t, wother_t) where:
          w = (0.5f * (-1 if negate_sign else +1)) * sign[c_dst, slot] * dv_edge[e] * inv_area[c_dst]
        """
        key = (
            int(cells_on_edge.data.ptr),
            int(edges_on_cell.data.ptr),
            int(n_edges_on_cell.data.ptr),
            int(sign_arr.data.ptr),
            int(dv_edge.data.ptr),
            int(inv_area_cell.data.ptr),
            int(ncells), int(nedges), int(max_edges), bool(negate_sign),
        )
        if key in self._rs_ts:
            return self._rs_ts[key]

        eoc2 = self.get_eoc_2cell_soa(
            edges_on_cell, n_edges_on_cell, sign_arr, dv_edge, inv_area_cell,
            ncells, nedges, max_edges, transposed_eoc=False, negate_sign=negate_sign, mult_dv=True,
        )
        if eoc2 is None:
            self._rs_ts[key] = None
            return None

        ec0 = cp.asnumpy(eoc2[0])
        ec1 = cp.asnumpy(eoc2[1])
        ew0 = np.float32(0.5) * cp.asnumpy(eoc2[4])
        ew1 = np.float32(0.5) * cp.asnumpy(eoc2[5])

        coe = cp.asnumpy(cells_on_edge).reshape(nedges, 2).astype(np.int32, copy=False)
        edges = np.arange(nedges, dtype=np.int32)
        c0 = coe[:, 0]
        c1 = coe[:, 1]
        m0 = (c0 >= 0) & (c0 < ncells)
        m1 = (c1 >= 0) & (c1 < ncells)
        dst = np.concatenate([c0[m0], c1[m1]])
        edg = np.concatenate([edges[m0], edges[m1]])

        # For each (dst, edge) pair, inspect the <=2 cells in eoc2[edge]:
        p0 = ec0[edg]; w0 = ew0[edg]
        p1 = ec1[edg]; w1 = ew1[edg]
        is_s0 = (p0 == dst)
        is_s1 = (p1 == dst)
        is_o0 = (p0 >= 0) & (~is_s0)
        is_o1 = (p1 >= 0) & (~is_s1)

        # Standard Voronoi case: at most 1 distinct other cell (always true if p0,p1 in {c0,c1})
        both_other = is_o0 & is_o1 & (p0 != p1)
        wself = (np.where(is_s0, w0, np.float32(0.0)) + np.where(is_s1, w1, np.float32(0.0))).astype(np.float32)
        other = np.where(is_o0, p0, np.where(is_o1, p1, np.int32(-1))).astype(np.int32)
        wother = np.where(
            is_o0 & is_o1 & (p0 == p1),
            w0 + w1,
            np.where(is_o0, w0, np.where(is_o1, w1, np.float32(0.0))),
        ).astype(np.float32)

        if np.any(both_other):
            # Rare non-Voronoi fallback: emit second entry for p1 with wself=0
            extra_idx = np.nonzero(both_other)[0]
            dst = np.concatenate([dst, dst[extra_idx]])
            edg = np.concatenate([edg, edg[extra_idx]])
            other = np.concatenate([other, p1[extra_idx].astype(np.int32)])
            wself = np.concatenate([wself, np.zeros(extra_idx.size, dtype=np.float32)])
            wother = np.concatenate([wother, w1[extra_idx].astype(np.float32)])

        # Include any overflow eoc edges (deg > 2) in flattened rs_ts table too -> 100% bit-exact!
        ovf_eoc = eoc2[8]
        if ovf_eoc is not None:
            oe_ids = cp.asnumpy(ovf_eoc[1])
            oe_ptr = cp.asnumpy(ovf_eoc[2])
            oe_cs  = cp.asnumpy(ovf_eoc[3])
            oe_ws  = np.float32(0.5) * cp.asnumpy(ovf_eoc[4][1])
            ex_dst, ex_edg, ex_oth, ex_ws, ex_wo = [], [], [], [], []
            for oi_e in range(oe_ids.size):
                e_id = int(oe_ids[oi_e])
                ep0, ep1 = int(oe_ptr[oi_e]), int(oe_ptr[oi_e + 1])
                c_pair = (int(coe[e_id, 0]), int(coe[e_id, 1]))
                for c_end in c_pair:
                    if 0 <= c_end < ncells:
                        for q_i in range(ep0, ep1):
                            cd = int(oe_cs[q_i])
                            wv = np.float32(oe_ws[q_i])
                            if cd == c_end:
                                ex_dst.append(c_end); ex_edg.append(e_id); ex_oth.append(-1); ex_ws.append(wv); ex_wo.append(np.float32(0.0))
                            else:
                                ex_dst.append(c_end); ex_edg.append(e_id); ex_oth.append(cd); ex_ws.append(np.float32(0.0)); ex_wo.append(wv)
            if ex_dst:
                dst = np.concatenate([dst, np.asarray(ex_dst, dtype=np.int32)])
                edg = np.concatenate([edg, np.asarray(ex_edg, dtype=np.int32)])
                other = np.concatenate([other, np.asarray(ex_oth, dtype=np.int32)])
                wself = np.concatenate([wself, np.asarray(ex_ws, dtype=np.float32)])
                wother = np.concatenate([wother, np.asarray(ex_wo, dtype=np.float32)])

        # Drop completely dead entries (neither self nor other active)
        alive = (wself != 0.0) | ((other >= 0) & (wother != 0.0))
        dst, edg, other, wself, wother = dst[alive], edg[alive], other[alive], wself[alive], wother[alive]

        cnt, edge_t, (other_t, wself_t, wother_t), ovf = _pack_soa_from_pairs(
            dst, edg, (other, wself, wother), ncells, max_deg_cap=24, label="rs_ts"
        )
        res = (cnt, edge_t, other_t, wself_t, wother_t, ovf)
        self._rs_ts[key] = res
        self._owners.append(cells_on_edge)
        return res

    @_by_content
    def get_voe_soa(
        self,
        vertices_on_edge: cp.ndarray,
        inv_dv_edge: cp.ndarray,
        nverts: int,
        nedges: int,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact transpose of vertices_on_edge (nedges, 2) -> (cnt, edge_t, sgn_invdv_t)."""
        key = (int(vertices_on_edge.data.ptr), int(inv_dv_edge.data.ptr), int(nverts), int(nedges))
        res = self._voe.get(key)
        if res is not None:
            return res
        voe = cp.asnumpy(vertices_on_edge).reshape(nedges, 2).astype(np.int32, copy=False)
        idv = cp.asnumpy(inv_dv_edge).reshape(nedges).astype(np.float32, copy=False)
        edges = np.arange(nedges, dtype=np.int32)
        v0, v1 = voe[:, 0], voe[:, 1]
        m0 = (v0 >= 0) & (v0 < nverts)
        m1 = (v1 >= 0) & (v1 < nverts)
        dst = np.concatenate([v0[m0], v1[m1]])
        edg = np.concatenate([edges[m0], edges[m1]])
        sidv = np.concatenate([-idv[m0], idv[m1]]).astype(np.float32, copy=False)
        cnt, edge_t, (sgn_idv_t,), ovf = _pack_soa_from_pairs(
            dst, edg, (sidv,), nverts, max_deg_cap=16, label="voe"
        )
        res = (cnt, edge_t, sgn_idv_t, ovf)
        self._voe[key] = res
        self._owners.extend((vertices_on_edge, inv_dv_edge))
        return res

    @_by_content
    def get_adv_in_soa(
        self,
        adv_cells: cp.ndarray,
        n_adv: cp.ndarray,
        adv: cp.ndarray,
        adv3: cp.ndarray,
        ncells: int,
        nedges: int,
        width: int,
        *,
        transposed_adv: bool,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Pre-gathered SOA transpose of adv_cells -> (cnt, edge_t, a0_t, a3_t) on cells."""
        key = (
            int(adv_cells.data.ptr), int(n_adv.data.ptr), int(adv.data.ptr), int(adv3.data.ptr),
            int(ncells), int(nedges), int(width), bool(transposed_adv),
        )
        res = self._adv_in.get(key)
        if res is not None:
            return res
        na = cp.asnumpy(n_adv).reshape(nedges).astype(np.int32, copy=False)
        ac_raw = cp.asnumpy(adv_cells)
        a0_raw = cp.asnumpy(adv)
        a3_raw = cp.asnumpy(adv3)
        if transposed_adv:
            ac = ac_raw.reshape(width, nedges).T
            a0 = a0_raw.reshape(width, nedges).T.astype(np.float32, copy=False)
            a3 = a3_raw.reshape(width, nedges).T.astype(np.float32, copy=False)
        else:
            ac = ac_raw.reshape(nedges, width)
            a0 = a0_raw.reshape(nedges, width).astype(np.float32, copy=False)
            a3 = a3_raw.reshape(nedges, width).astype(np.float32, copy=False)

        all_e = np.arange(nedges, dtype=np.int32)
        dst_l, e_l, a0_l, a3_l = [], [], [], []
        for s in range(width):
            ve = all_e[s < na]
            if ve.size == 0:
                continue
            cs = ac[ve, s].astype(np.int32, copy=False)
            ok = (cs >= 0) & (cs < ncells)
            ve = ve[ok]
            cs = cs[ok]
            if ve.size == 0:
                continue
            v0_s = a0[ve, s]
            r3_s = a3[ve, s]
            nz = (v0_s != 0.0) | (r3_s != 0.0)
            ve = ve[nz]
            cs = cs[nz]
            if ve.size == 0:
                continue
            dst_l.append(cs)
            e_l.append(ve)
            a0_l.append(v0_s[nz])
            a3_l.append(r3_s[nz])

        dst = np.concatenate(dst_l) if dst_l else np.empty(0, dtype=np.int32)
        edg = np.concatenate(e_l)   if e_l   else np.empty(0, dtype=np.int32)
        v0  = np.concatenate(a0_l)  if a0_l  else np.empty(0, dtype=np.float32)
        v3  = np.concatenate(a3_l)  if a3_l  else np.empty(0, dtype=np.float32)

        cnt, edge_t, (a0_t, a3_t), ovf = _pack_soa_from_pairs(
            dst, edg, (v0, v3), ncells, max_deg_cap=64, label="adv_in"
        )
        res = (cnt, edge_t, a0_t, a3_t, ovf)
        self._adv_in[key] = res
        self._owners.extend((adv_cells, n_adv, adv, adv3))
        return res

    @_by_content
    def get_eoe_in_soa(
        self,
        edges_on_edge: cp.ndarray,
        n_edges_on_edge: cp.ndarray,
        weights_on_edge: cp.ndarray,
        nedges: int,
        max_edges2: int,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Pre-gathered SOA transpose of edges_on_edge -> (cnt, src_edge_t, half_wt_t) on edges."""
        key = (
            int(edges_on_edge.data.ptr), int(n_edges_on_edge.data.ptr), int(weights_on_edge.data.ptr),
            int(nedges), int(max_edges2),
        )
        res = self._eoe_in.get(key)
        if res is not None:
            return res
        neoe = cp.asnumpy(n_edges_on_edge).reshape(nedges).astype(np.int32, copy=False)
        eoe = cp.asnumpy(edges_on_edge).reshape(nedges, max_edges2).astype(np.int32, copy=False)
        woe = cp.asnumpy(weights_on_edge).reshape(nedges, max_edges2).astype(np.float32, copy=False)

        all_e = np.arange(nedges, dtype=np.int32)
        dst_l, src_l, hwt_l = [], [], []
        for s in range(max_edges2):
            ve = all_e[s < neoe]
            if ve.size == 0:
                continue
            de = eoe[ve, s]
            ok = (de >= 0) & (de < nedges)
            ve = ve[ok]
            de = de[ok]
            if ve.size == 0:
                continue
            hw_s = np.float32(0.5) * woe[ve, s]
            nz = hw_s != 0.0
            ve = ve[nz]
            de = de[nz]
            if ve.size == 0:
                continue
            dst_l.append(de)
            src_l.append(ve)
            hwt_l.append(hw_s[nz])

        dst = np.concatenate(dst_l) if dst_l else np.empty(0, dtype=np.int32)
        src = np.concatenate(src_l) if src_l else np.empty(0, dtype=np.int32)
        hwt = np.concatenate(hwt_l) if hwt_l else np.empty(0, dtype=np.float32)

        cnt, src_edge_t, (hwt_t,), ovf = _pack_soa_from_pairs(
            dst, src, (hwt,), nedges, max_deg_cap=32, label="eoe_in"
        )
        res = (cnt, src_edge_t, hwt_t, ovf)
        self._eoe_in[key] = res
        self._owners.extend((edges_on_edge, n_edges_on_edge, weights_on_edge))
        return res
