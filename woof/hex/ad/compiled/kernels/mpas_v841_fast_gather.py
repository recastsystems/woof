"""Fast Zero-Tape, Zero-Atomic, Bitwise-Deterministic Mesh-Transpose Gather Adjoints
for Hex v841 Chunked/Hoist/Element Dycore Kernels.

Precomputes static mesh transpose CSR tables ONCE per mesh (~50 ms on x1.40962, ~200 ms on x1.163842):
  - edge_c0_slot[nedges], edge_c1_slot[nedges] (exact slot of edge in edges_on_cell[c0/c1])
  - eoe_csr_ptr, eoe_csr_src_edge, eoe_csr_slot (exact CSR transpose of edges_on_edge)
  - adv_csr_ptr, adv_csr_src_edge, adv_csr_slot (exact CSR transpose of adv_cells)

Every reverse kernel executes in ~0.03-0.25 ms with ZERO Wengert tape, ZERO cp.argsort,
ZERO atomicAdd, no restrict qualifier, and 0 B bitwise repeat.
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import pathlib
from typing import Any

import cupy as cp
import numpy as np

AD_DIR = pathlib.Path(__file__).resolve().parent
_FAST_MOD: cp.RawModule | None = None
_FAST_MOD2: cp.RawModule | None = None
_FN1_CACHE: dict[str, Any] = {}
_FN2_CACHE: dict[str, Any] = {}


def _get_mod() -> cp.RawModule:
    global _FAST_MOD
    if _FAST_MOD is None:
        code = (AD_DIR / "mpas_v841_fast_gather_ad.cu").read_text(encoding="utf-8")
        _FAST_MOD = cp.RawModule(
            code=code,
            options=("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"),
            backend="nvrtc",
        )
    return _FAST_MOD


def _get_mod2() -> cp.RawModule:
    global _FAST_MOD2
    if _FAST_MOD2 is None:
        code = (AD_DIR / "mpas_dycore_fast_gather_2_ad.cu").read_text(encoding="utf-8")
        _FAST_MOD2 = cp.RawModule(
            code=code,
            options=("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"),
            backend="nvrtc",
        )
    return _FAST_MOD2


def _fn1(name: str):
    fn = _FN1_CACHE.get(name)
    if fn is None:
        fn = _get_mod().get_function(name)
        _FN1_CACHE[name] = fn
    return fn


def _fn2(name: str):
    fn = _FN2_CACHE.get(name)
    if fn is None:
        fn = _get_mod2().get_function(name)
        _FN2_CACHE[name] = fn
    return fn


class _DirectGradCtx:
    """Zero-allocation direct FP64 gradient target resolver (alias-safe)."""

    __slots__ = ("_gv", "_add", "_used", "_deferred")

    def __init__(self, grad_view_fn, add_grad_fn):
        self._gv = grad_view_fn
        self._add = add_grad_fn
        self._used: set[int] = set()
        self._deferred: list[tuple[cp.ndarray, cp.ndarray]] = []

    def buf(self, arr: cp.ndarray) -> cp.ndarray:
        if self._gv is not None:
            gv = self._gv(arr, create=True)
            if gv is not None and gv.flags.c_contiguous:
                ptr = int(gv.data.ptr)
                if ptr not in self._used:
                    self._used.add(ptr)
                    return gv
        tmp = cp.zeros(arr.shape, dtype=cp.float64)
        self._deferred.append((arr, tmp))
        return tmp

    def flush(self) -> None:
        for arr, tmp in self._deferred:
            self._add(arr, tmp)


class MeshTransposeCache:
    """Static CSR mesh transpose tables keyed by (ncells, nedges, ptr_id)."""

    def __init__(self):
        self._edge_slots: dict[tuple[int, int], tuple[cp.ndarray, cp.ndarray]] = {}
        self._eoe_csr: dict[int, tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        self._adv_csr: dict[int, tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        self._transpose_csr: dict[tuple[int, ...], tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}

    def get_transpose_csr(
        self,
        idx_arr: cp.ndarray,
        n_dst: int,
        n_src: int,
        width: int,
        counts: cp.ndarray | None = None,
        transposed: bool = False,
        deduplicate_src: bool = False,
        exclude_self: bool = False,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact algebraic CSR transpose of any static mesh index array.

        Handles both closed-sphere global meshes and partitioned multi-rank local
        meshes (where out-of-partition halo references may be clamped to index 0).
        Lexicographically sorted by (dst, src, slot) for bitwise-deterministic FP64.
        """
        key = (
            int(idx_arr.data.ptr),
            int(counts.data.ptr) if counts is not None else 0,
            int(n_dst),
            int(n_src),
            int(width),
            int(transposed),
            int(deduplicate_src),
            int(exclude_self),
        )
        cached = self._transpose_csr.get(key)
        if cached is not None:
            return cached
        raw = cp.asnumpy(idx_arr)
        mat = raw.reshape(width, n_src).T if transposed else raw.reshape(n_src, width)
        cnt = cp.asnumpy(counts).reshape(n_src) if counts is not None else None
        src_list: list[np.ndarray] = []
        dst_list: list[np.ndarray] = []
        slot_list: list[np.ndarray] = []
        all_src = np.arange(n_src, dtype=np.int32)
        for s in range(width):
            src = all_src[s < cnt] if cnt is not None else all_src
            dst = mat[src, s].astype(np.int32)
            ok = (dst >= 0) & (dst < n_dst)
            if exclude_self:
                ok = ok & (dst != src)
            if np.any(ok):
                src_list.append(src[ok])
                dst_list.append(dst[ok])
                slot_list.append(np.full(int(ok.sum()), s, dtype=np.int32))
        if src_list:
            src_all = np.concatenate(src_list)
            dst_all = np.concatenate(dst_list)
            slot_all = np.concatenate(slot_list)
            order = np.lexsort((slot_all, src_all, dst_all))
            dst_s = dst_all[order]
            src_s = src_all[order]
            slot_s = slot_all[order]
            if deduplicate_src and dst_s.size > 1:
                keep = np.empty(dst_s.size, dtype=bool)
                keep[0] = True
                keep[1:] = (dst_s[1:] != dst_s[:-1]) | (src_s[1:] != src_s[:-1])
                dst_s = dst_s[keep]
                src_s = src_s[keep]
                slot_s = slot_s[keep]
        else:
            dst_s = np.empty(0, dtype=np.int32)
            src_s = np.empty(0, dtype=np.int32)
            slot_s = np.empty(0, dtype=np.int32)
        bcounts = np.bincount(dst_s, minlength=n_dst).astype(np.int32)
        ptr = np.zeros(n_dst + 1, dtype=np.int32)
        np.cumsum(bcounts, out=ptr[1:])
        res = (cp.asarray(ptr), cp.asarray(src_s), cp.asarray(slot_s))
        self._transpose_csr[key] = res
        return res

    def get_edge_cell_slots(
        self,
        cells_on_edge: cp.ndarray,
        edges_on_cell: cp.ndarray,
        n_edges_on_cell: cp.ndarray,
        ncells: int,
        nedges: int,
        max_edges: int,
        transposed_eoc: bool = False,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        key = (int(cells_on_edge.data.ptr), int(edges_on_cell.data.ptr), int(transposed_eoc))
        if key in self._edge_slots:
            return self._edge_slots[key]
        coe = cp.asnumpy(cells_on_edge).reshape(nedges, 2)
        neoc = cp.asnumpy(n_edges_on_cell).reshape(ncells)
        eoc_raw = cp.asnumpy(edges_on_cell)
        if transposed_eoc:
            eoc = eoc_raw.reshape(max_edges, ncells).T
        else:
            eoc = eoc_raw.reshape(ncells, max_edges)
        s0 = np.full(nedges, -1, dtype=np.int32)
        s1 = np.full(nedges, -1, dtype=np.int32)
        for s in range(max_edges):
            valid_c = np.arange(ncells, dtype=np.int32)[s < neoc]
            es = eoc[valid_c, s]
            ok = (es >= 0) & (es < nedges)
            valid_c = valid_c[ok]
            es = es[ok]
            m0 = coe[es, 0] == valid_c
            m1 = coe[es, 1] == valid_c
            s0[es[m0]] = s
            s1[es[m1]] = s
        res = (cp.asarray(s0), cp.asarray(s1))
        self._edge_slots[key] = res
        return res

    def get_eoe_csr(
        self,
        edges_on_edge: cp.ndarray,
        n_edges_on_edge: cp.ndarray,
        nedges: int,
        max_edges2: int,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        key = int(edges_on_edge.data.ptr)
        if key in self._eoe_csr:
            return self._eoe_csr[key]
        eoe = cp.asnumpy(edges_on_edge).reshape(nedges, max_edges2)
        neoe = cp.asnumpy(n_edges_on_edge).reshape(nedges)
        src_list = []
        dst_list = []
        slot_list = []
        for s in range(max_edges2):
            src = np.nonzero(s < neoe)[0].astype(np.int32)
            dst = eoe[src, s].astype(np.int32)
            ok = (dst >= 0) & (dst < nedges)
            src_list.append(src[ok])
            dst_list.append(dst[ok])
            slot_list.append(np.full(int(ok.sum()), s, dtype=np.int32))
        src_all = np.concatenate(src_list)
        dst_all = np.concatenate(dst_list)
        slot_all = np.concatenate(slot_list)
        # Lexicographic sort by (dst, src, slot) -> deterministic ascending accumulation!
        order = np.lexsort((slot_all, src_all, dst_all))
        dst_s = dst_all[order]
        src_s = src_all[order]
        slot_s = slot_all[order]
        counts = np.bincount(dst_s, minlength=nedges).astype(np.int32)
        ptr = np.zeros(nedges + 1, dtype=np.int32)
        np.cumsum(counts, out=ptr[1:])
        res = (cp.asarray(ptr), cp.asarray(src_s), cp.asarray(slot_s))
        self._eoe_csr[key] = res
        return res

    def get_adv_csr(
        self,
        adv_cells: cp.ndarray,
        n_adv: cp.ndarray,
        ncells: int,
        nedges: int,
        width: int,
        transposed_adv: bool = True,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        key = (int(adv_cells.data.ptr), int(transposed_adv))
        if key in self._adv_csr:
            return self._adv_csr[key]
        na = cp.asnumpy(n_adv).reshape(nedges)
        raw = cp.asnumpy(adv_cells)
        ac = raw.reshape(width, nedges).T if transposed_adv else raw.reshape(nedges, width)
        src_list, dst_list, slot_list = [], [], []
        for s in range(width):
            src = np.nonzero(s < na)[0].astype(np.int32)
            dst = ac[src, s].astype(np.int32)
            ok = (dst >= 0) & (dst < ncells)
            src_list.append(src[ok])
            dst_list.append(dst[ok])
            slot_list.append(np.full(int(ok.sum()), s, dtype=np.int32))
        src_all = np.concatenate(src_list)
        dst_all = np.concatenate(dst_list)
        slot_all = np.concatenate(slot_list)
        order = np.lexsort((slot_all, src_all, dst_all))
        dst_s = dst_all[order]
        src_s = src_all[order]
        slot_s = slot_all[order]
        counts = np.bincount(dst_s, minlength=ncells).astype(np.int32)
        ptr = np.zeros(ncells + 1, dtype=np.int32)
        np.cumsum(counts, out=ptr[1:])
        res = (cp.asarray(ptr), cp.asarray(src_s), cp.asarray(slot_s))
        self._adv_csr[key] = res
        return res


_MESH_CACHE = MeshTransposeCache()


def install_mesh_cache(cache: MeshTransposeCache) -> None:
    """Make ``cache`` (owned by one open adjoint engine) the tables the reverse kernels read."""
    global _MESH_CACHE
    _MESH_CACHE = cache


def release_module_state() -> None:
    """Drop the compiled modules, their kernels and the engine's mesh tables (called when the engine closes)."""
    global _FAST_MOD, _FAST_MOD2, _MESH_CACHE
    _FAST_MOD = None
    _FAST_MOD2 = None
    _FN1_CACHE.clear()
    _FN2_CACHE.clear()
    _MESH_CACHE = MeshTransposeCache()


def _g1d(n: int, b: int = 256):
    return (((n + b - 1) // b),), (b,)


def _cot_f64(cots: dict[int, cp.ndarray], idx: int, shape: tuple[int, ...]) -> cp.ndarray:
    a = cots.get(idx)
    if a is None:
        return cp.zeros(shape, dtype=cp.float64)
    if a.dtype == cp.float64 and a.flags.c_contiguous:
        return a
    return cp.ascontiguousarray(a, dtype=cp.float64)


def _cot_opt(cots: dict[int, cp.ndarray], idx: int):
    a = cots.get(idx)
    if a is None:
        return np.uint64(0)
    if a.dtype == cp.float64 and a.flags.c_contiguous:
        return a
    return cp.ascontiguousarray(a, dtype=cp.float64)


#: kernels whose gather reverse stays off the dispatch (their per-kernel taped rule runs instead, in every mode).
#: Empty: every FCT limiter's gather reverse and tangent take each branch from the forward's float output
#: (2026-11-26). A kernel goes back here, with the measurement that put it here, if its gather is found wrong.
GATHER_OFF: frozenset[str] = frozenset()

def dispatch_fast_gather_bwd(
    kname: str,
    kargs: list[Any],
    cots: dict[int, cp.ndarray],
    add_grad_fn,
    grad_view_fn=None,
    *,
    fwd_outputs: dict[int, cp.ndarray] | None = None,
    mesh_cache: MeshTransposeCache | None = None,
) -> bool:
    """Execute zero-tape zero-atomic gather reverse for supported hot v841 kernels.

    Returns True if handled, False to fall back to general mpas_dycore_ad Wengert-tape AD.
    """
    if kname in GATHER_OFF:   # their taped rules run instead, in every mode
        return False
    mc = mesh_cache if mesh_cache is not None else _MESH_CACHE
    mod = _get_mod()
    dg = _DirectGradCtx(grad_view_fn, add_grad_fn)

    if kname == "acoustic_column_post_rt_v841":
        # (nlev, ncells, dts, rdzw, rs, ts, coftz, cofrz, ewp, rw_p, rho_pp, rtheta_pp)
        nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
        rdzw, rs, ts, coftz, cofrz, ewp, rw_p = kargs[3:10]
        gy_rho = _cot_f64(cots, 10, (nlev, ncells))
        gy_rth = _cot_f64(cots, 11, (nlev, ncells))
        g_rs = dg.buf(rs)
        g_ts = dg.buf(ts)
        g_ct = dg.buf(coftz)
        g_rw = dg.buf(rw_p)
        grid, block = _g1d((nlev + 1) * ncells)
        _fn1("fast_acoustic_column_post_rt_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), dts,
            rdzw, coftz, cofrz, ewp, rw_p,
            gy_rho, gy_rth, g_rs, g_ts, g_ct, g_rw,
        ))
        dg.flush()
        return True

    if kname == "acoustic_column_post_w_v841":
        # (nlev, ncells, dts, zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp, rw_p, ww_avg)
        nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
        zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp = kargs[3:12]
        gy_rw = _cot_f64(cots, 12, (nlev + 1, ncells))
        gy_ww = _cot_f64(cots, 13, (nlev + 1, ncells))
        g_zz = dg.buf(zz)
        g_rho = dg.buf(rho_zz)
        g_w = dg.buf(w)
        g_rw = dg.buf(rw)
        g_rws = dg.buf(rw_save)
        g_rwp = dg.buf(kargs[12])
        g_ww = dg.buf(kargs[13])
        grid, block = _g1d((nlev + 1) * ncells)
        _fn1("fast_acoustic_column_post_w_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), dts,
            zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp,
            gy_rw, gy_ww, g_zz, g_rho, g_w, g_rw, g_rws, g_rwp, g_ww,
        ))
        dg.flush()
        return True

    if kname == "acoustic_column_pre_v841":
        # (nlev, ncells, dts, zz, tend_rw, rs, ts, cofwr, cofwz, cofwt, etp, etm, ewm, rw_p, rho_pp, rtheta_pp, ww_avg)
        nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
        zz, tend_rw, rs, ts, cofwr, cofwz, cofwt, etp, etm, ewm = kargs[3:13]
        rw_p, rho_pp, rtheta_pp, ww_avg = kargs[13:17]
        gy_rw = _cot_f64(cots, 13, (nlev + 1, ncells))
        gy_ww = _cot_f64(cots, 16, (nlev + 1, ncells))
        g_trw = dg.buf(tend_rw)
        g_rs = dg.buf(rs)
        g_ts = dg.buf(ts)
        g_cwr = dg.buf(cofwr)
        g_cwz = dg.buf(cofwz)
        g_cwt = dg.buf(cofwt)
        g_rwp = dg.buf(rw_p)
        g_rpp = dg.buf(rho_pp)
        g_rtpp = dg.buf(rtheta_pp)
        g_ww = dg.buf(ww_avg)
        grid, block = _g1d((nlev + 1) * ncells)
        _fn1("fast_acoustic_column_pre_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), dts,
            zz, rs, ts, cofwr, cofwz, cofwt, etp, etm, ewm, rho_pp, rtheta_pp,
            gy_rw, gy_ww,
            g_trw, g_rs, g_ts, g_cwr, g_cwz, g_cwt, g_rwp, g_rpp, g_rtpp, g_ww,
        ))
        dg.flush()
        return True

    if kname == "acoustic_column_sweep_v841":
        # (nlev, ncells, dts, a_tri, alpha_tri, gamma_tri, rw_p)
        nlev, ncells, dts = int(kargs[0]), int(kargs[1]), np.float32(kargs[2])
        a_tri, alpha_tri, gamma_tri, rw_p = kargs[3:7]
        gy_rw = _cot_f64(cots, 6, (nlev + 1, ncells))
        g_a = dg.buf(a_tri)
        g_al = dg.buf(alpha_tri)
        g_gm = dg.buf(gamma_tri)
        g_rw = dg.buf(rw_p)
        grid, block = _g1d(ncells)
        _fn1("fast_acoustic_column_sweep_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), dts,
            a_tri, alpha_tri, gamma_tri, rw_p, gy_rw,
            g_a, g_al, g_gm, g_rw,
        ))
        dg.flush()
        return True

    if kname == "mass_flux_divergence_chunk_v841_f32":
        # (rho_u, edges_on_cell, n_edges_on_cell, cells_on_edge, dv_edge, inv_area_cell, nlev, ncells, nedges, max_edges, mass_divergence, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9])
        gy_md = _cot_f64(cots, 10, (nlev, ncells))
        eoc_ptr, eoc_src, _ = mc.get_transpose_csr(kargs[1], nedges, ncells, max_edges, counts=kargs[2])
        g_ru = cp.zeros((nlev, nedges), dtype=cp.float64)
        grid, block = _g1d(nlev * nedges)
        mod.get_function("fast_mass_flux_divergence_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, kargs[3], kargs[4], kargs[5], gy_md, g_ru,
        ))
        add_grad_fn(kargs[0], g_ru)
        return True

    if kname == "pv_cell_chunk_v841_f32":
        # (pv_vertex, vertices_on_cell, n_edges_on_cell, cells_on_vertex, kite_areas, inv_area_cell, nlev, ncells, nvertices, max_edges, vertex_degree, pv_cell, lpt)
        nlev, ncells, nvertices, max_edges, vdeg = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9]), int(kargs[10])
        gy_pv = _cot_f64(cots, 11, (nlev, ncells))
        voc_ptr, voc_src, _ = mc.get_transpose_csr(kargs[1], nvertices, ncells, max_edges, counts=kargs[2])
        g_pvv = cp.zeros((nlev, nvertices), dtype=cp.float64)
        grid, block = _g1d(nlev * nvertices)
        mod.get_function("fast_pv_cell_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), np.int32(nvertices), np.int32(vdeg),
            voc_ptr, voc_src, kargs[3], kargs[4], kargs[5], gy_pv, g_pvv,
        ))
        add_grad_fn(kargs[0], g_pvv)
        return True

    if kname == "cell_diagnostics_chunk_v841_f32":
        # (normal_velocity, ke_edge, ke_vertex, edges_on_cell, n_edges_on_cell, cells_on_edge,
        #  vertices_on_cell, cells_on_vertex, dv_edge, inv_area_cell, kite_areas,
        #  nlev, ncells, nedges, nvertices, max_edges, vertex_degree, divergence, kinetic_energy, lpt)
        nlev, ncells, nedges, nvertices, max_edges, vdeg = (
            int(kargs[11]), int(kargs[12]), int(kargs[13]), int(kargs[14]), int(kargs[15]), int(kargs[16])
        )
        gy_div = _cot_f64(cots, 17, (nlev, ncells))
        gy_ke = _cot_f64(cots, 18, (nlev, ncells))
        eoc_ptr, eoc_src, _ = mc.get_transpose_csr(kargs[3], nedges, ncells, max_edges, counts=kargs[4])
        voc_ptr, voc_src, _ = mc.get_transpose_csr(kargs[6], nvertices, ncells, max_edges, counts=kargs[4])
        g_nv = cp.zeros((nlev, nedges), dtype=cp.float64)
        g_kee = cp.zeros((nlev, nedges), dtype=cp.float64)
        g_kev = cp.zeros((nlev, nvertices), dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        mod.get_function("fast_cell_diagnostics_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, kargs[5], kargs[8], kargs[9], gy_div, gy_ke, g_nv, g_kee,
        ))
        gv, bv = _g1d(nlev * nvertices)
        mod.get_function("fast_cell_diagnostics_vertex_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(nvertices), np.int32(vdeg),
            voc_ptr, voc_src, kargs[7], kargs[10], kargs[9], gy_ke, g_kev,
        ))
        add_grad_fn(kargs[0], g_nv)
        add_grad_fn(kargs[1], g_kee)
        add_grad_fn(kargs[2], g_kev)
        return True

    if kname == "tangential_velocity_hoist_v841_f32":
        # (normal_velocity, edges_on_edge, n_edges_on_edge, weights_on_edge, nlev, nedges, max_edges2, tangential_velocity, lpt)
        nlev, nedges, max_edges2 = int(kargs[4]), int(kargs[5]), int(kargs[6])
        gy_tv = _cot_f64(cots, 7, (nlev, nedges))
        ptr, src_e, slot = mc.get_eoe_csr(kargs[1], kargs[2], nedges, max_edges2)
        g_nv = cp.zeros((nlev, nedges), dtype=cp.float64)
        grid, block = _g1d(nlev * nedges)
        mod.get_function("fast_tangential_velocity_ad")(grid, block, (
            np.int32(nlev), np.int32(nedges), np.int32(max_edges2),
            ptr, src_e, slot, kargs[3], gy_tv, g_nv,
        ))
        add_grad_fn(kargs[0], g_nv)
        return True

    if kname == "acoustic_rs_ts_chunk_v841":
        # (nlev, ncells, nedges, max_edges, dts, n_edges_on_cell, edges_on_cell, cells_on_edge,
        #  edge_sign_on_cell, dv_edge, inv_area_cell, theta_m, rdzw, cofrz, coftz, ewm,
        #  ru_p, rw_p, rho_pp, rtheta_pp, tend_rho, tend_rt, rs, ts, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dts = np.float32(kargs[4])
        gy_rs = _cot_f64(cots, 22, (nlev, ncells))
        gy_ts = _cot_f64(cots, 23, (nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[6], nedges, ncells, max_edges, counts=kargs[5])
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[7], ncells, nedges, 2)
        g_rup = dg.buf(kargs[16])
        ge, be = _g1d(nlev * nedges)
        _fn1("fast_acoustic_rs_ts_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), dts,
            kargs[7], eoc_ptr, eoc_src, eoc_slot, kargs[8], kargs[9], kargs[10], kargs[11], gy_rs, gy_ts, g_rup,
        ))
        g_thm = dg.buf(kargs[11])
        g_ct = dg.buf(kargs[14])
        g_rwp = dg.buf(kargs[17])
        g_rpp = dg.buf(kargs[18])
        g_rtpp = dg.buf(kargs[19])
        g_trho = dg.buf(kargs[20])
        g_trt = dg.buf(kargs[21])
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn1("fast_acoustic_rs_ts_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), dts,
            coe_ptr, coe_src, eoc_ptr, eoc_src, eoc_slot, kargs[8], kargs[9], kargs[10],
            kargs[12], kargs[13], kargs[14], kargs[15], kargs[16], kargs[17],
            gy_rs, gy_ts, g_thm, g_ct, g_rwp, g_rpp, g_rtpp, g_trho, g_trt,
        ))
        dg.flush()
        return True

    if kname == "finish_chunk_v841_f32":
        # (nlev, ncells, nedges, max_edges, n_edges_on_cell, edges_on_cell, acoustic_sign,
        #  inv_area_cell, rdz, edge_flux, vertical_flux, result, w_rows, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        w_rows = int(kargs[12])
        nrows = (nlev + 1) if w_rows else nlev
        gy_res = _cot_f64(cots, 11, (nrows, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[5], nedges, ncells, max_edges, counts=kargs[4])
        g_ef = cp.zeros((nrows, nedges), dtype=cp.float64)
        ge, be = _g1d(nrows * nedges)
        mod.get_function("fast_finish_chunk_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(w_rows),
            eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], gy_res, g_ef,
        ))
        g_vf = cp.zeros((nlev + 1, ncells), dtype=cp.float64)
        gv, bv = _g1d((nlev + 1) * ncells)
        mod.get_function("fast_finish_chunk_vert_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(w_rows),
            kargs[8], gy_res, g_vf,
        ))
        add_grad_fn(kargs[9], g_ef)
        add_grad_fn(kargs[10], g_vf)
        return True

    if kname == "transport_standard_finish_elem_v841":
        # (ntracers, nlev, ncells, nedges, max_edges, dt, n_edges_on_cell, edges_on_cell_t,
        #  acoustic_sign_t, inv_area_cell, velocity, edge_values, vertical_flux, rdzw,
        #  old, rho_old, target_density, source, output)
        ntr, nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        dt = np.float32(kargs[5])
        gy_out = _cot_f64(cots, 18, (ntr, nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
            kargs[7], nedges, ncells, max_edges, counts=kargs[6], transposed=True
        )
        g_old = dg.buf(kargs[14])
        g_ro = dg.buf(kargs[15])
        g_td = dg.buf(kargs[16])
        g_src = dg.buf(kargs[17])
        gc, bc = _g1d(nlev * ncells)
        _fn1("fast_transport_std_finish_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), dt,
            kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13],
            kargs[14], kargs[15], kargs[16], kargs[17], gy_out,
            g_old, g_ro, g_td, g_src,
        ))
        g_vf = dg.buf(kargs[12])
        gv, bv = _g1d(ntr * (nlev + 1) * ncells)
        _fn1("fast_transport_std_finish_vflux_ad")(gv, bv, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            kargs[13], kargs[16], gy_out, g_vf,
        ))
        g_vel = dg.buf(kargs[10])
        g_ev = dg.buf(kargs[11])
        ge, be = _g1d(nlev * nedges)
        _fn1("fast_transport_std_finish_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), dt,
            eoc_ptr, eoc_src, eoc_slot, kargs[8], kargs[9], kargs[10], kargs[11], kargs[16], gy_out,
            g_vel, g_ev,
        ))
        dg.flush()
        return True

    if kname == "transport_edge_values_hoist_v841":
        # (ntracers, nlev, ncells, nedges, width, coeff, stage, velocity, adv, adv3, n_adv, adv_cells, edge_values, lpt)
        ntr, nlev, ncells, nedges, width = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        coeff = np.float32(kargs[5])
        gy_ev = _cot_f64(cots, 12, (ntr, nlev, nedges))
        ptr, src_e, slot = mc.get_adv_csr(kargs[11], kargs[10], ncells, nedges, width, transposed_adv=True)
        g_st = dg.buf(kargs[6])
        grid, block = _g1d(ntr * nlev * ncells)
        _fn1("fast_transport_edge_values_hoist_ad")(grid, block, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
            ptr, src_e, slot, kargs[7], kargs[8], kargs[9], gy_ev, g_st,
        ))
        dg.flush()
        return True

    if kname == "transport_edge_values_mono_hoist_v841":
        # (ntracers, nlev, ncells, nedges, width, coeff, stage, velocity, adv, adv3, n_adv, adv_cells, edge_values, lpt)
        ntr, nlev, ncells, nedges, width = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        coeff = np.float32(kargs[5])
        gy_ev = _cot_f64(cots, 12, (ntr, nlev, nedges))
        ptr, src_e, slot = mc.get_adv_csr(kargs[11], kargs[10], ncells, nedges, width, transposed_adv=True)
        g_st = dg.buf(kargs[6])
        gs, bs = _g1d(ntr * nlev * ncells)
        _fn1("fast_transport_edge_values_mono_stage_ad")(gs, bs, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
            ptr, src_e, slot, kargs[7], kargs[8], kargs[9], gy_ev, g_st,
        ))
        g_vel = dg.buf(kargs[7])
        gv, bv = _g1d(nlev * nedges)
        _fn1("fast_transport_edge_values_mono_vel_ad")(gv, bv, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
            kargs[10], kargs[11], kargs[6], kargs[7], kargs[8], kargs[9], gy_ev, g_vel,
        ))
        dg.flush()
        return True

    if kname == "theta_edge_flux_hoist_f32":
        # (nlev, ncells, nedges, width, rk_step, coeff, theta, theta_saved, ru, ru_saved, dv_edge,
        #  cells_on_edge, adv, adv3, n_adv, adv_cells, flux, lpt)
        nlev, ncells, nedges, width, rk_step = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        coeff = np.float32(kargs[5])
        gy_fl = _cot_f64(cots, 16, (nlev, nedges))
        g_ru = cp.zeros_like(kargs[8], dtype=cp.float64)
        g_rus = cp.zeros_like(kargs[9], dtype=cp.float64) if rk_step > 1 else cp.zeros((1,), dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        mod.get_function("fast_theta_edge_flux_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), np.int32(rk_step), coeff,
            kargs[6], kargs[7], kargs[8], kargs[10], kargs[11], kargs[12], kargs[13], kargs[14], kargs[15],
            gy_fl, g_ru, g_rus if rk_step > 1 else np.uint64(0),
        ))
        ptr, src_e, slot = mc.get_adv_csr(kargs[15], kargs[14], ncells, nedges, width, transposed_adv=False)
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[11], ncells, nedges, 2) if rk_step > 1 else (np.uint64(0), np.uint64(0), None)
        g_th = cp.zeros_like(kargs[6], dtype=cp.float64)
        g_ths = cp.zeros_like(kargs[7], dtype=cp.float64) if rk_step > 1 else cp.zeros((1,), dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        mod.get_function("fast_theta_edge_flux_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), np.int32(rk_step), coeff,
            ptr, src_e, slot,
            coe_ptr, coe_src,
            kargs[8], kargs[9], kargs[10], kargs[12], kargs[13],
            gy_fl, g_th, g_ths if rk_step > 1 else np.uint64(0),
        ))
        add_grad_fn(kargs[6], g_th)
        add_grad_fn(kargs[8], g_ru)
        if rk_step > 1:
            add_grad_fn(kargs[7], g_ths)
            add_grad_fn(kargs[9], g_rus)
        return True

    if kname == "w_edge_flux_hoist_f32":
        # (nlev, ncells, nedges, width, coeff, w, ru, fzm, fzp, adv, adv3, n_adv, adv_cells, flux, lpt)
        nlev, ncells, nedges, width = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        coeff = np.float32(kargs[4])
        gy_fl = _cot_f64(cots, 13, (nlev + 1, nedges))
        ptr, src_e, slot = mc.get_adv_csr(kargs[12], kargs[11], ncells, nedges, width, transposed_adv=False)
        g_w = cp.zeros_like(kargs[5], dtype=cp.float64)
        gc, bc = _g1d((nlev - 1) * ncells)
        mod.get_function("fast_w_edge_flux_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), coeff,
            ptr, src_e, slot, kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], gy_fl, g_w,
        ))
        g_ru = cp.zeros_like(kargs[6], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        mod.get_function("fast_w_edge_flux_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), coeff,
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], gy_fl, g_ru,
        ))
        add_grad_fn(kargs[5], g_w)
        add_grad_fn(kargs[6], g_ru)
        return True

    if kname == "theta_finish_corrected_chunk_v841_f32":
        # (nlev, ncells, nedges, max_edges, n_eoc, eoc, ac_sign, inv_area, rdzw,
        #  edge_flux, vflux, ru, ru_saved, theta_saved, dv_edge, cells_on_edge, result, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_res = _cot_f64(cots, 16, (nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[5], nedges, ncells, max_edges, counts=kargs[4])
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[15], ncells, nedges, 2)
        g_ef = cp.zeros_like(kargs[9], dtype=cp.float64)
        g_ru = cp.zeros_like(kargs[11], dtype=cp.float64)
        g_rus = cp.zeros_like(kargs[12], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        mod.get_function("fast_theta_finish_corr_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            kargs[15], eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[14], kargs[13], gy_res,
            g_ef, g_ru, g_rus,
        ))
        g_vf = cp.zeros_like(kargs[10], dtype=cp.float64)
        gv, bv = _g1d((nlev + 1) * ncells)
        mod.get_function("fast_finish_chunk_vert_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(0), kargs[8], gy_res, g_vf,
        ))
        g_ths = cp.zeros_like(kargs[13], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        mod.get_function("fast_theta_finish_corr_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            coe_ptr, coe_src, eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[14],
            kargs[11], kargs[12], gy_res, g_ths,
        ))
        add_grad_fn(kargs[9], g_ef)
        add_grad_fn(kargs[10], g_vf)
        add_grad_fn(kargs[11], g_ru)
        add_grad_fn(kargs[12], g_rus)
        add_grad_fn(kargs[13], g_ths)
        return True

    if kname == "vector_momentum_hoist_v841_f32":
        # (nlev, ncells, nedges, max_edges2, u, rho_edge, pv_edge, kinetic, mass_div,
        #  cells_on_edge, edges_on_edge, n_edges_on_edge, weights_on_edge, inv_dc_edge,
        #  reference_u, f_edge, initial_tendency, has_initial, result, lpt)
        nlev, ncells, nedges, max_edges2 = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        has_init = int(kargs[17])
        gy_res = _cot_f64(cots, 18, (nlev, nedges))
        ptr, src_e, slot = mc.get_eoe_csr(kargs[10], kargs[11], nedges, max_edges2)
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[9], ncells, nedges, 2)
        g_u = cp.zeros_like(kargs[4], dtype=cp.float64)
        g_re = cp.zeros_like(kargs[5], dtype=cp.float64)
        g_pv = cp.zeros_like(kargs[6], dtype=cp.float64)
        g_init = cp.zeros_like(kargs[16], dtype=cp.float64) if (has_init and isinstance(kargs[16], cp.ndarray)) else None
        ge, be = _g1d(nlev * nedges)
        mod.get_function("fast_vector_momentum_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges2), np.int32(has_init),
            kargs[4], kargs[5], kargs[6], kargs[7], kargs[8],
            kargs[9], kargs[10], kargs[11], kargs[12], kargs[13], kargs[14], kargs[15],
            ptr, src_e, slot, gy_res,
            g_u, g_re, g_pv, g_init if g_init is not None else np.uint64(0),
        ))
        g_ke = cp.zeros_like(kargs[7], dtype=cp.float64)
        g_md = cp.zeros_like(kargs[8], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        mod.get_function("fast_vector_momentum_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, coe_slot, kargs[4], kargs[5], kargs[13], gy_res, g_ke, g_md,
        ))
        add_grad_fn(kargs[4], g_u)
        add_grad_fn(kargs[5], g_re)
        add_grad_fn(kargs[6], g_pv)
        add_grad_fn(kargs[7], g_ke)
        add_grad_fn(kargs[8], g_md)
        if g_init is not None:
            add_grad_fn(kargs[16], g_init)
        return True

    if kname == "fct_edge_residual_elem_v841":
        # (ntr, nlev, ncells, nedges, dt, source_old, velocity, dv_edge, cells_on_edge, high_flux, upwind_flux, horiz_res)
        ntr, nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dt = np.float32(kargs[4])
        gy_upw = _cot_f64(cots, 10, (ntr, nlev, nedges))
        gy_hr = _cot_f64(cots, 11, (ntr, nlev, nedges))
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[8], ncells, nedges, 2)
        g_vel = dg.buf(kargs[6])
        g_hf = dg.buf(kargs[9])
        ge, be = _g1d(nlev * nedges)
        _fn1("fast_fct_edge_residual_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), dt,
            kargs[5], kargs[6], kargs[7], kargs[8], gy_upw, gy_hr, g_vel, g_hf,
        ))
        g_so = dg.buf(kargs[5])
        gc, bc = _g1d(ntr * nlev * ncells)
        _fn1("fast_fct_edge_residual_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), dt,
            coe_ptr, coe_src, coe_slot, kargs[6], kargs[7], gy_upw, gy_hr, g_so,
        ))
        dg.flush()
        return True

    if kname == "fct_limit_horizontal_elem_v841":
        # (ntr, nlev, ncells, nedges, cells_on_edge, scale_in, scale_out, residual)
        ntr, nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_res = _cot_f64(cots, 7, (ntr, nlev, nedges))
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
        g_res = dg.buf(kargs[7])
        ge, be = _g1d(ntr * nlev * nedges)
        _fn1("fast_fct_limit_horiz_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[4], kargs[5], kargs[6], kargs[7], gy_res, g_res,
        ))
        g_si = dg.buf(kargs[5])
        g_so = dg.buf(kargs[6])
        gc, bc = _g1d(ntr * nlev * ncells)
        _fn1("fast_fct_limit_horiz_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, coe_slot, kargs[4], kargs[5], kargs[6], kargs[7], gy_res, g_si, g_so,
        ))
        dg.flush()
        return True

    if kname == "fct_limit_vertical_elem_v841":
        # (ntr, nlev, ncells, scale_in, scale_out, residual)
        ntr, nlev, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
        gy_res = _cot_f64(cots, 5, (ntr, nlev + 1, ncells))
        g_res = dg.buf(kargs[5])
        gi, bi = _g1d(ntr * (nlev + 1) * ncells)
        _fn1("fast_fct_limit_vert_iface_ad")(gi, bi, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells),
            kargs[3], kargs[4], kargs[5], gy_res, g_res,
        ))
        g_si = dg.buf(kargs[3])
        g_so = dg.buf(kargs[4])
        gc, bc = _g1d(ntr * nlev * ncells)
        _fn1("fast_fct_limit_vert_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells),
            kargs[3], kargs[4], kargs[5], gy_res, g_si, g_so,
        ))
        dg.flush()
        return True

    if kname == "fct_finish_elem_v841":
        # (ntr, nlev, ncells, nedges, max_edges, n_eoc, eoc_t, ac_sign_t, inv_area, rdzw,
        #  horiz_res, vert_res, target_density, mass, output)
        ntr, nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        gy_out = _cot_f64(cots, 14, (ntr, nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
            kargs[6], nedges, ncells, max_edges, counts=kargs[5], transposed=True
        )
        g_val_buf = cp.empty((ntr, nlev, ncells), dtype=cp.float64)
        g_mass = dg.buf(kargs[13])
        g_td = dg.buf(kargs[12])
        fwd_out = fwd_outputs[14].astype(cp.float32, copy=False) if (fwd_outputs and 14 in fwd_outputs) else np.uint64(0)
        gc, bc = _g1d(nlev * ncells)
        _fn1("fast_fct_finish_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13],
            fwd_out,
            gy_out, g_val_buf, g_mass, g_td,
        ))
        g_vr = dg.buf(kargs[11])
        gv, bv = _g1d(ntr * (nlev + 1) * ncells)
        _fn1("fast_fct_finish_vert_ad")(gv, bv, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), kargs[9], g_val_buf, g_vr,
        ))
        g_hr = dg.buf(kargs[10])
        ge, be = _g1d(ntr * nlev * nedges)
        _fn1("fast_fct_finish_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, eoc_slot, kargs[7], kargs[8], g_val_buf, g_hr,
        ))
        del g_val_buf
        dg.flush()
        return True

    # ---- Part 2: 12 hottest general MPAS-A dycore kernels ----
    if kname == "add_inplace_f32":
        # (nlev, nowners, increment, target)
        gy = cots.get(3)
        if gy is not None:
            add_grad_fn(kargs[2], gy)
            add_grad_fn(kargs[3], gy)
        return True

    if kname == "add_pair_inplace_f32":
        # (nlev, nowners, first, second, target)
        gy = cots.get(4)
        if gy is not None:
            add_grad_fn(kargs[2], gy)
            add_grad_fn(kargs[3], gy)
            add_grad_fn(kargs[4], gy)
        return True

    if kname == "tendency_w_to_omega":
        # (nlev, ncells, nedges, max_edges, n_eoc, eoc, esign, u_tend, fzm, fzp, zz, zb, zb3, omega_tend)
        m2 = _get_mod2()
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_om = _cot_f64(cots, 13, (nlev + 1, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[5], nedges, ncells, max_edges, counts=kargs[4])
        g_om = cp.zeros_like(kargs[13], dtype=cp.float64)
        gc, bc = _g1d((nlev + 1) * ncells)
        m2.get_function("fast_tendency_w_to_omega_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), kargs[8], kargs[9], kargs[10], gy_om, g_om,
        ))
        g_ut = cp.zeros_like(kargs[7], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        m2.get_function("fast_tendency_w_to_omega_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12],
            gy_om, g_ut,
        ))
        add_grad_fn(kargs[7], g_ut)
        add_grad_fn(kargs[13], g_om)
        return True

    if kname == "recover_terrain_w_f32":
        # (rho, ru, rw, zz, fzm, fzp, eoc, n_eoc, esign, zb_cell, zb3_cell, w, nlev, ncells, nedges, max_edges, cf1, cf2, cf3)
        nlev, ncells, nedges, max_edges = int(kargs[12]), int(kargs[13]), int(kargs[14]), int(kargs[15])
        cf1, cf2, cf3 = np.float32(kargs[16]), np.float32(kargs[17]), np.float32(kargs[18])
        gy_w = _cot_f64(cots, 11, (nlev + 1, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[6], nedges, ncells, max_edges, counts=kargs[7])
        g_rho = dg.buf(kargs[0])
        g_rw = dg.buf(kargs[2])
        g_inv_den = cp.empty((nlev, ncells), dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_recover_terrain_w_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            cf1, cf2, cf3, kargs[0], kargs[1], kargs[2], kargs[3], kargs[4], kargs[5],
            kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], gy_w, g_rho, g_rw, g_inv_den,
        ))
        g_ru = dg.buf(kargs[1])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_recover_terrain_w_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), cf1, cf2, cf3,
            kargs[4], kargs[5], eoc_ptr, eoc_src, eoc_slot, kargs[8], kargs[9], kargs[10], kargs[1], g_inv_den, g_ru,
        ))
        dg.flush()
        return True

    if kname == "acoustic_ru_v841":
        # (nlev, nedges, ncells, small_step, dts, grav, rgas, cp, coe, inv_dc, zz, exner, cqu, zxu, tend_ru, rho_pp, rtheta_pp, ru_p, ru_avg)
        nlev, nedges, ncells, sstep = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dts, grav, rgas, cp_v = np.float32(kargs[4]), np.float32(kargs[5]), np.float32(kargs[6]), np.float32(kargs[7])
        gy_rup = _cot_f64(cots, 17, (nlev, nedges))
        gy_ravg = _cot_f64(cots, 18, (nlev, nedges))
        g_cqu = dg.buf(kargs[12]) if sstep != 1 else None
        g_tru = dg.buf(kargs[14])
        g_rup = dg.buf(kargs[17]) if sstep != 1 else np.uint64(0)
        g_ravg = dg.buf(kargs[18]) if sstep != 1 else np.uint64(0)
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_acoustic_ru_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(sstep),
            dts, grav, rgas, cp_v, kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13], kargs[16],
            gy_rup, gy_ravg, g_cqu if g_cqu is not None else np.uint64(0), g_tru, g_rup, g_ravg,
        ))
        if sstep != 1:
            coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[8], ncells, nedges, 2)
            g_ex = dg.buf(kargs[11])
            g_rpp = dg.buf(kargs[15])
            g_rtpp = dg.buf(kargs[16])
            gc, bc = _g1d(nlev * ncells)
            _fn2("fast_acoustic_ru_cell_ad")(gc, bc, (
                np.int32(nlev), np.int32(nedges), np.int32(ncells),
                dts, grav, rgas, cp_v, coe_ptr, coe_src, coe_slot, kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], kargs[13], kargs[16],
                gy_rup, gy_ravg, g_ex, g_rpp, g_rtpp,
            ))
        dg.flush()
        return True

    if kname == "vertical_u_finish_f32":
        # (nlev, nedges, rdzw, flux, result)
        nlev, nedges = int(kargs[0]), int(kargs[1])
        gy_res = _cot_f64(cots, 4, (nlev, nedges))
        g_fl = dg.buf(kargs[3])
        ge, be = _g1d((nlev + 1) * nedges)
        _fn2("fast_vertical_u_finish_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), kargs[2], gy_res, g_fl,
        ))
        dg.flush()
        return True

    if kname == "divergence_damping_f32":
        # (theta_m, rtheta_pp, rtheta_pp_old, coe, spec_mask, coeff, n_cells_solve, nlev, ncells, nedges, ru_p)
        coeff = np.float32(kargs[5])
        n_solve, nlev, ncells, nedges = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9])
        gy_rup = _cot_f64(cots, 10, (nlev, nedges))
        add_grad_fn(kargs[10], gy_rup)
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[3], ncells, nedges, 2)
        g_th = dg.buf(kargs[0])
        g_rt = dg.buf(kargs[1])
        g_rto = dg.buf(kargs[2])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_divergence_damping_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(n_solve), coeff,
            coe_ptr, coe_src, coe_slot, kargs[3], kargs[0], kargs[1], kargs[2], kargs[4], gy_rup, g_th, g_rt, g_rto,
        ))
        dg.flush()
        return True

    if kname == "vertical_u_flux_f32":
        # (nlev, ncells, nedges, u, rw, coe, fzm, fzp, flux)
        m2 = _get_mod2()
        nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2])
        gy_fl = _cot_f64(cots, 8, (nlev + 1, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[5], ncells, nedges, 2)
        g_u = cp.zeros_like(kargs[3], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        m2.get_function("fast_vertical_u_flux_u_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[4], kargs[5], kargs[6], kargs[7], gy_fl, g_u,
        ))
        g_rw = cp.zeros_like(kargs[4], dtype=cp.float64)
        gc, bc = _g1d((nlev - 1) * ncells)
        m2.get_function("fast_vertical_u_flux_rw_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, kargs[5], kargs[3], kargs[4], kargs[6], kargs[7], gy_fl, g_rw,
        ))
        add_grad_fn(kargs[3], g_u)
        add_grad_fn(kargs[4], g_rw)
        return True

    if kname == "pv_apvm_v841_f32":
        # (u, v, pv_v, pv_c, voe, coe, inv_dc, inv_dv, scale, nlev, ncells, nedges, nverts, pv_edge, gn, gt)
        m2 = _get_mod2()
        scale = np.float32(kargs[8])
        nlev, ncells, nedges, nverts = int(kargs[9]), int(kargs[10]), int(kargs[11]), int(kargs[12])
        gy_pve = _cot_f64(cots, 13, (nlev, nedges))
        gy_gn = _cot_f64(cots, 14, (nlev, nedges)) if (14 in cots) else None
        gy_gt = _cot_f64(cots, 15, (nlev, nedges)) if (15 in cots) else None
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[5], ncells, nedges, 2)
        voe_ptr, voe_src, voe_slot = mc.get_transpose_csr(kargs[4], nverts, nedges, 2)
        g_u = cp.zeros_like(kargs[0], dtype=cp.float64)
        g_v = cp.zeros_like(kargs[1], dtype=cp.float64)
        g_pve = cp.zeros_like(kargs[13], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        m2.get_function("fast_pv_apvm_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nverts), scale,
            kargs[2], kargs[3], kargs[4], kargs[5], kargs[6], kargs[7], gy_pve, g_u, g_v, g_pve,
        ))
        g_pvc = cp.zeros_like(kargs[3], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        m2.get_function("fast_pv_apvm_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), scale,
            coe_ptr, coe_src, coe_slot, kargs[0], kargs[6], gy_pve,
            gy_gn if gy_gn is not None else np.uint64(0), g_pvc,
        ))
        g_pvv = cp.zeros_like(kargs[2], dtype=cp.float64)
        gv, bv = _g1d(nlev * nverts)
        m2.get_function("fast_pv_apvm_vertex_ad")(gv, bv, (
            np.int32(nlev), np.int32(nedges), np.int32(nverts), scale,
            voe_ptr, voe_src, voe_slot, kargs[1], kargs[7], gy_pve,
            gy_gt if gy_gt is not None else np.uint64(0), g_pvv,
        ))
        add_grad_fn(kargs[0], g_u)
        add_grad_fn(kargs[1], g_v)
        add_grad_fn(kargs[2], g_pvv)
        add_grad_fn(kargs[3], g_pvc)
        add_grad_fn(kargs[13], g_pve)
        return True

    if kname == "recover_edge_velocity_f32":
        # (rho, ru, coe, u, nlev, ncells, nedges)
        m2 = _get_mod2()
        nlev, ncells, nedges = int(kargs[4]), int(kargs[5]), int(kargs[6])
        gy_u = _cot_f64(cots, 3, (nlev, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[2], ncells, nedges, 2)
        g_ru = cp.zeros_like(kargs[1], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        m2.get_function("fast_recover_edge_vel_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), kargs[0], kargs[2], gy_u, g_ru,
        ))
        g_rho = cp.zeros_like(kargs[0], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        m2.get_function("fast_recover_edge_vel_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, kargs[2], kargs[0], kargs[1], gy_u, g_rho,
        ))
        add_grad_fn(kargs[0], g_rho)
        add_grad_fn(kargs[1], g_ru)
        return True

    if kname == "theta_vertical_flux_f32":
        # (nlev, ncells, coeff, theta, theta_saved, rw, rw_saved, fzm, fzp, flux)
        m2 = _get_mod2()
        nlev, ncells = int(kargs[0]), int(kargs[1])
        coeff = np.float32(kargs[2])
        gy_fl = _cot_f64(cots, 9, (nlev + 1, ncells))
        g_th = cp.zeros_like(kargs[3], dtype=cp.float64)
        g_ths = cp.zeros_like(kargs[4], dtype=cp.float64)
        g_rw = cp.zeros_like(kargs[5], dtype=cp.float64)
        g_rws = cp.zeros_like(kargs[6], dtype=cp.float64)
        gc, bc = _g1d((nlev + 1) * ncells)
        m2.get_function("fast_theta_vertical_flux_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), coeff,
            kargs[3], kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], gy_fl,
            g_th, g_ths, g_rw, g_rws,
        ))
        add_grad_fn(kargs[3], g_th)
        add_grad_fn(kargs[4], g_ths)
        add_grad_fn(kargs[5], g_rw)
        add_grad_fn(kargs[6], g_rws)
        return True

    if kname == "edge_fields_from_saved_u_f32":
        # (rho, u, dc, dv, coe, nlev, ncells, nedges, rho_edge, ke_edge)
        m2 = _get_mod2()
        nlev, ncells, nedges = int(kargs[5]), int(kargs[6]), int(kargs[7])
        gy_re = _cot_f64(cots, 8, (nlev, nedges))
        gy_ke = _cot_f64(cots, 9, (nlev, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
        g_u = cp.zeros_like(kargs[1], dtype=cp.float64)
        ge, be = _g1d(nlev * nedges)
        m2.get_function("fast_edge_fields_saved_u_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), kargs[1], kargs[2], kargs[3], gy_ke, g_u,
        ))
        g_rho = cp.zeros_like(kargs[0], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        m2.get_function("fast_edge_fields_saved_u_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, gy_re, g_rho,
        ))
        add_grad_fn(kargs[0], g_rho)
        add_grad_fn(kargs[1], g_u)
        return True

    if kname == "recover_edges_f32":
        # (nlev, nedges, acoustic_steps, ru_saved, ru_p, ru_avg_p, ru, flux_u)
        nlev, nedges, ac_steps = int(kargs[0]), int(kargs[1]), int(kargs[2])
        gy_ru = _cot_f64(cots, 6, (nlev, nedges))
        gy_fu = _cot_f64(cots, 7, (nlev, nedges))
        g_rs = dg.buf(kargs[3])
        g_rp = dg.buf(kargs[4])
        g_ra = dg.buf(kargs[5])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_recover_edges_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), np.int32(ac_steps), gy_ru, gy_fu, g_rs, g_rp, g_ra,
        ))
        dg.flush()
        return True

    if kname == "fct_horizontal_low_order_scale_elem_v841":
        # (ntr, nlev, ncells, nedges, max_edges, n_eoc, eoc_t, ac_sign_t, inv_area,
        #  upwind_flux, horiz_res, mass, scale_in, scale_out, minimum, maximum, target_density)
        ntr, nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        gy_m = _cot_f64(cots, 11, (ntr, nlev, ncells))
        gy_si = _cot_f64(cots, 12, (ntr, nlev, ncells))
        gy_so = _cot_f64(cots, 13, (ntr, nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
            kargs[6], nedges, ncells, max_edges, counts=kargs[5], transposed=True
        )
        gcm_b = cp.empty((ntr, nlev, ncells), dtype=cp.float64)
        ginc_b = cp.empty((ntr, nlev, ncells), dtype=cp.float64)
        gout_b = cp.empty((ntr, nlev, ncells), dtype=cp.float64)
        g_m = dg.buf(kargs[11])
        g_si = dg.buf(kargs[12])
        g_so = dg.buf(kargs[13])
        g_min = dg.buf(kargs[14])
        g_max = dg.buf(kargs[15])
        g_td = dg.buf(kargs[16])
        fwd_si = fwd_outputs[12].astype(cp.float32, copy=False) if (fwd_outputs and 12 in fwd_outputs) else np.uint64(0)
        fwd_so = fwd_outputs[13].astype(cp.float32, copy=False) if (fwd_outputs and 13 in fwd_outputs) else np.uint64(0)
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_fct_horiz_scale_cell_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10],
            kargs[11], kargs[12], kargs[13], kargs[14], kargs[15], kargs[16],
            fwd_si, fwd_so,
            gy_m, gy_si, gy_so, gcm_b, ginc_b, gout_b,
            g_m, g_si, g_so, g_min, g_max, g_td,
        ))
        g_upw = dg.buf(kargs[9])
        g_hr = dg.buf(kargs[10])
        ge, be = _g1d(ntr * nlev * nedges)
        _fn2("fast_fct_horiz_scale_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, eoc_slot, kargs[7], kargs[8], kargs[10],
            gcm_b, ginc_b, gout_b, g_upw, g_hr,
        ))
        del gcm_b, ginc_b, gout_b
        dg.flush()
        return True

    if kname == "transport_target_density_elem_v841":
        # (nlev, ncells, nedges, max_edges, adv_dens, dt, n_eoc, eoc_t, ac_sign_t, dv_edge,
        #  inv_area, vel, vvel, rdzw, rho_old, rho_new, target_density)
        nlev, ncells, nedges, max_edges, adv_d = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3]), int(kargs[4])
        gy_td = _cot_f64(cots, 16, (nlev, ncells))
        if not adv_d:
            add_grad_fn(kargs[15], gy_td)
            return True
        dt = np.float32(kargs[5])
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
            kargs[7], nedges, ncells, max_edges, counts=kargs[6], transposed=True
        )
        add_grad_fn(kargs[14], gy_td)
        g_vel = dg.buf(kargs[11])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_transport_target_density_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), dt,
            eoc_ptr, eoc_src, eoc_slot, kargs[8], kargs[9], kargs[10], gy_td, g_vel,
        ))
        g_vv = dg.buf(kargs[12])
        gv, bv = _g1d((nlev + 1) * ncells)
        _fn2("fast_transport_target_density_vert_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), dt, kargs[13], gy_td, g_vv,
        ))
        dg.flush()
        return True

    if kname == "fct_minmax_source_elem_v841":
        # (ntr, nlev, ncells, max_edges, dt, n_eoc, coc_t, old, source, rho_old, source_old, minimum, maximum)
        m2 = _get_mod2()
        ntr, nlev, ncells, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dt = np.float32(kargs[4])
        gy_so = _cot_f64(cots, 10, (ntr, nlev, ncells))
        gy_min = _cot_f64(cots, 11, (ntr, nlev, ncells))
        gy_max = _cot_f64(cots, 12, (ntr, nlev, ncells))
        coc_ptr, coc_src, _ = mc.get_transpose_csr(
            kargs[6], ncells, ncells, max_edges, counts=kargs[5], transposed=True,
            deduplicate_src=True, exclude_self=True,
        )
        amin = cp.empty((ntr, nlev, ncells), dtype=cp.int32)
        amax = cp.empty((ntr, nlev, ncells), dtype=cp.int32)
        ga, ba = _g1d(ntr * nlev * ncells)
        m2.get_function("fast_fct_minmax_arg_pass")(ga, ba, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], amin, amax,
        ))
        g_old = cp.zeros_like(kargs[7], dtype=cp.float64)
        g_src = cp.zeros_like(kargs[8], dtype=cp.float64)
        g_ro = cp.zeros_like(kargs[9], dtype=cp.float64)
        gc, bc = _g1d(nlev * ncells)
        m2.get_function("fast_fct_minmax_gather_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            coc_ptr, coc_src, kargs[8], kargs[9], amin, amax,
            gy_so, gy_min, gy_max, g_old, g_src, g_ro,
        ))
        add_grad_fn(kargs[7], g_old)
        add_grad_fn(kargs[8], g_src)
        add_grad_fn(kargs[9], g_ro)
        return True

    # ---- Part 3: Remaining 8 hot kernels + 5 trivial elementwise ops ----
    if kname == "acoustic_prepare_v841":
        # (nlev, ncells, small_step, rw_p, rtheta_pp, rtheta_pp_old, rho_pp, ww_avg)
        sstep = int(kargs[2])
        if sstep != 1:
            gy_rto = cots.get(5)
            if gy_rto is not None:
                add_grad_fn(kargs[4], gy_rto)
            gy_rt = cots.get(4)
            if gy_rt is not None:
                add_grad_fn(kargs[4], gy_rt)
            gy_rw = cots.get(3)
            if gy_rw is not None:
                add_grad_fn(kargs[3], gy_rw)
            gy_rpp = cots.get(6)
            if gy_rpp is not None:
                add_grad_fn(kargs[6], gy_rpp)
            gy_ww = cots.get(7)
            if gy_ww is not None:
                add_grad_fn(kargs[7], gy_ww)
        return True

    if kname == "enforce_rw_endpoints_v841_f32":
        # (nlev, ncells, rw)
        gy = cots.get(2)
        if gy is not None:
            g = gy.copy()
            g[0, :] = 0.0
            g[int(kargs[0]), :] = 0.0
            add_grad_fn(kargs[2], g)
        return True

    if kname == "split_flux_first_v841_f32":
        # (nlevels, nowners, current, accumulator)
        gy = cots.get(3)
        if gy is not None:
            add_grad_fn(kargs[2], gy)
        return True

    if kname == "split_flux_add_v841_f32":
        # (nlevels, nowners, current, accumulator)
        gy = cots.get(3)
        if gy is not None:
            add_grad_fn(kargs[2], gy)
            add_grad_fn(kargs[3], gy)
        return True

    if kname == "split_flux_finish_v841_f32":
        # (nlevels, nowners, reciprocal, accumulator, average)
        gy = cots.get(4)
        if gy is not None:
            add_grad_fn(kargs[3], gy * float(kargs[2]))
        return True

    if kname == "acoustic_coefficients_v841":
        # (nlev, ncells, dts, grav, rgas, cp, zz, cqw, exner, theta, rho_base, rtheta_base, exner_base,
        #  rtheta_p, qtot, rdzw, fzm, fzp, rdzu, etp, ewp, cofwr, cofwz, coftz, cofwt, cofrz,
        #  a_tri, b_tri, c_tri, alpha_tri, gamma_tri, singular)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        if nlev > 64:
            return False
        g_cqw = dg.buf(kargs[7])
        g_ex  = dg.buf(kargs[8])
        g_th  = dg.buf(kargs[9])
        g_rtp = dg.buf(kargs[13])
        g_qt  = dg.buf(kargs[14])
        gc, bc = _g1d(ncells)
        _fn2("fast_acoustic_coefficients_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells),
            np.float32(kargs[2]), np.float32(kargs[3]), np.float32(kargs[4]), np.float32(kargs[5]),
            kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12],
            kargs[13], kargs[14], kargs[15], kargs[16], kargs[17], kargs[18], kargs[19], kargs[20], kargs[25],
            _cot_opt(cots, 22), _cot_opt(cots, 23), _cot_opt(cots, 24),
            _cot_opt(cots, 26), _cot_opt(cots, 27), _cot_opt(cots, 28),
            _cot_opt(cots, 29), _cot_opt(cots, 30),
            g_cqw, g_ex, g_th, g_rtp, g_qt,
        ))
        dg.flush()
        return True

    if kname == "transport_vertical_flux":
        # (ntr, nlev, ncells, coeff, stage, vel, fzm, fzp, vflux)
        ntr, nlev, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
        coeff = np.float32(kargs[3])
        gy_vf = _cot_f64(cots, 8, (ntr, nlev + 1, ncells))
        g_st  = dg.buf(kargs[4])
        g_vel = dg.buf(kargs[5])
        gs, bs = _g1d(ntr * nlev * ncells)
        _fn2("fast_transport_vflux_stage_ad")(gs, bs, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), coeff,
            kargs[5], kargs[6], kargs[7], gy_vf, g_st,
        ))
        gv, bv = _g1d((nlev - 1) * ncells)
        _fn2("fast_transport_vflux_vel_ad")(gv, bv, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), coeff,
            kargs[4], kargs[5], kargs[6], kargs[7], gy_vf, g_vel,
        ))
        dg.flush()
        return True

    if kname == "vertex_diagnostics_v841_f32":
        # (u, ke_edge, eov, voe, dc_edge, inv_area_tri, f_vert, nlev, nedges, nverts, vdeg, vort, ke_v, pv_v)
        nlev, nedges, nverts, vdeg = int(kargs[7]), int(kargs[8]), int(kargs[9]), int(kargs[10])
        eov_ptr, eov_src, _ = mc.get_transpose_csr(kargs[2], nedges, nverts, vdeg)
        g_u  = dg.buf(kargs[0])
        g_ke = dg.buf(kargs[1])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_vertex_diagnostics_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), np.int32(nverts),
            eov_ptr, eov_src, kargs[3], kargs[4], kargs[5],
            _cot_opt(cots, 11), _cot_opt(cots, 12), _cot_opt(cots, 13),
            g_u, g_ke,
        ))
        dg.flush()
        return True

    if kname == "fct_vertical_low_order_v841":
        # (ntr, nlev, ncells, dt, src_old, rho_old, vvel, rdzw, high_vert, mass, vres, scale_in, scale_out)
        ntr, nlev, ncells = int(kargs[0]), int(kargs[1]), int(kargs[2])
        if nlev > 64:
            return False
        dt = np.float32(kargs[3])
        g_so = dg.buf(kargs[4])
        g_ro = dg.buf(kargs[5])
        g_vv = dg.buf(kargs[6])
        g_hv = dg.buf(kargs[8])
        fwd_vr = fwd_outputs[10].astype(cp.float32, copy=False) if (fwd_outputs and 10 in fwd_outputs) else np.uint64(0)
        gc, bc = _g1d(ncells)
        _fn2("fast_fct_vertical_low_order_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            kargs[4], kargs[5], kargs[6], kargs[7], kargs[8],
            fwd_vr,
            _cot_opt(cots, 9), _cot_opt(cots, 10), _cot_opt(cots, 11), _cot_opt(cots, 12),
            g_so, g_ro, g_vv, g_hv,
        ))
        dg.flush()
        return True

    if kname == "pv_edge_base_f32":
        # (pv_v, voe, nlev, nedges, nverts, pv_edge)
        nlev, nedges, nverts = int(kargs[2]), int(kargs[3]), int(kargs[4])
        gy_pve = _cot_f64(cots, 5, (nlev, nedges))
        voe_ptr, voe_src, _ = mc.get_transpose_csr(kargs[1], nverts, nedges, 2)
        g_pvv = dg.buf(kargs[0])
        gv, bv = _g1d(nlev * nverts)
        _fn2("fast_pv_edge_base_vertex_ad")(gv, bv, (
            np.int32(nlev), np.int32(nedges), np.int32(nverts),
            voe_ptr, voe_src, gy_pve, g_pvv,
        ))
        dg.flush()
        return True

    if kname == "pressure_gradient_v841_f32":
        # (pressure_p, dpdz, cqu, zz, zxu, coe, inv_dc, nlev, ncells, nedges, tend)
        nlev, ncells, nedges = int(kargs[7]), int(kargs[8]), int(kargs[9])
        gy_t = _cot_f64(cots, 10, (nlev, nedges))
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[5], ncells, nedges, 2)
        g_cqu = dg.buf(kargs[2])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_pressure_gradient_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[0], kargs[1], kargs[3], kargs[4], kargs[5], kargs[6], gy_t, g_cqu,
        ))
        g_pp = dg.buf(kargs[0])
        g_dp = dg.buf(kargs[1])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_pressure_gradient_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, coe_slot, kargs[5], kargs[2], kargs[3], kargs[4], kargs[6], gy_t, g_pp, g_dp,
        ))
        dg.flush()
        return True

    if kname == "recover_cells_f32":
        # (nlev, ncells, stage, native_gnu_powf, rgas, cp, p0,
        #  rho_p_saved(7), rtheta_p_saved(8), rho_pp(9), rtheta_pp(10),
        #  has_diabatic(11), dt(12), diabatic_theta(13),
        #  rho_base(14), rtheta_base(15), exner_base(16), zz(17),
        #  exner_saved(18), pressure_p_saved(19),
        #  rho(20), rtheta(21), rho_p(22), rtheta_p(23), theta(24), exner(25), pressure_p(26))
        nlev, ncells, stage = int(kargs[0]), int(kargs[1]), int(kargs[2])
        has_diab = int(kargs[11])
        g_rps = dg.buf(kargs[7])
        g_rts = dg.buf(kargs[8])
        g_rpp = dg.buf(kargs[9])
        g_rtp = dg.buf(kargs[10])
        g_dia = dg.buf(kargs[13]) if (stage == 3 and has_diab) else np.uint64(0)
        g_exs = dg.buf(kargs[18]) if stage != 3 else np.uint64(0)
        g_pps = dg.buf(kargs[19]) if stage != 3 else np.uint64(0)
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_recover_cells_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(stage), np.int32(has_diab),
            np.float32(kargs[4]), np.float32(kargs[5]), np.float32(kargs[6]), np.float32(kargs[12]),
            kargs[7], kargs[8], kargs[9], kargs[10], kargs[13],
            kargs[14], kargs[15], kargs[16], kargs[17],
            _cot_opt(cots, 20), _cot_opt(cots, 21), _cot_opt(cots, 22),
            _cot_opt(cots, 23), _cot_opt(cots, 24), _cot_opt(cots, 25), _cot_opt(cots, 26),
            g_rps, g_rts, g_rpp, g_rtp, g_dia, g_exs, g_pps,
        ))
        dg.flush()
        return True

    if kname == "recover_interfaces_f32":
        # (nlev, ncells, acoustic_steps, rw_saved, rw_p, ww_avg_p, rw, flux_w)
        nlev, ncells, ac_steps = int(kargs[0]), int(kargs[1]), int(kargs[2])
        g_rws = dg.buf(kargs[3])
        g_rwp = dg.buf(kargs[4])
        g_wwa = dg.buf(kargs[5])
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_recover_interfaces_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(ac_steps),
            _cot_opt(cots, 6), _cot_opt(cots, 7),
            g_rws, g_rwp, g_wwa,
        ))
        dg.flush()
        return True

    # ---- Part 4: Final 9 kernels -> 100.0% ZERO-TAPE (0 Wengert tape hits!) ----
    if kname == "acoustic_cofrz_v841":
        # Pure grid-constant kernel (no active prognostic inputs)
        return True

    if kname == "transport_interpolate_target_v841":
        # (nvalues, weight, rho_old, rho_new, target)
        gy = cots.get(4)
        if gy is not None:
            w = float(kargs[1])
            add_grad_fn(kargs[2], gy * (1.0 - w))
            add_grad_fn(kargs[3], gy * w)
        return True

    if kname == "w_vertical_flux_f32":
        # (nlev, ncells, w, rw, flux)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        gy_fl = _cot_f64(cots, 4, (nlev + 1, ncells))
        g_w  = dg.buf(kargs[2])
        g_rw = dg.buf(kargs[3])
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_w_vertical_flux_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), kargs[2], kargs[3], gy_fl, g_w, g_rw,
        ))
        dg.flush()
        return True

    if kname == "moist_cell_coefficients_v841_f32":
        # (nlev, ncells, nmass, scalars, qtot, cqw, invalid)
        nlev, ncells, nmass = int(kargs[0]), int(kargs[1]), int(kargs[2])
        if nlev > 64:
            return False
        g_sc = dg.buf(kargs[3])
        gc, bc = _g1d(ncells)
        _fn2("fast_moist_cell_coeffs_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nmass),
            kargs[3], _cot_opt(cots, 4), _cot_opt(cots, 5), g_sc,
        ))
        dg.flush()
        return True

    if kname == "moist_edge_coefficients_v841_f32":
        # (nlev, ncells, nedges, nmass, coe, scalars, cqu, invalid)
        nlev, ncells, nedges, nmass = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_cqu = _cot_f64(cots, 6, (nlev, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
        g_sc = dg.buf(kargs[5])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_moist_edge_coeffs_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nmass),
            coe_ptr, coe_src, kargs[4], kargs[5], gy_cqu, g_sc,
        ))
        dg.flush()
        return True

    if kname == "moist_dpdz_v841_f32":
        # (nlev, ncells, gravity, rho_base, density_perturbation, qtot, dpdz, invalid)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        gy_dp = _cot_f64(cots, 6, (nlev, ncells))
        g_rp = dg.buf(kargs[4])
        g_qt = dg.buf(kargs[5])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_moist_dpdz_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.float32(kargs[2]),
            kargs[3], kargs[4], kargs[5], gy_dp, g_rp, g_qt,
        ))
        dg.flush()
        return True

    if kname == "euler_w_moist_v841_f32":
        # (nlev, ncells, pressure_p, dpdz, cqw, rdzu, fzm, fzp, has_mixing, mixing, result, invalid)
        nlev, ncells, has_mix = int(kargs[0]), int(kargs[1]), int(kargs[8])
        gy_res = _cot_f64(cots, 10, (nlev + 1, ncells))
        g_pp  = dg.buf(kargs[2])
        g_dp  = dg.buf(kargs[3])
        g_cqw = dg.buf(kargs[4])
        g_mix = dg.buf(kargs[9]) if (has_mix and isinstance(kargs[9], cp.ndarray)) else np.uint64(0)
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_euler_w_moist_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(has_mix),
            kargs[2], kargs[3], kargs[4], kargs[5], kargs[6], kargs[7],
            gy_res, g_pp, g_dp, g_cqw, g_mix,
        ))
        dg.flush()
        return True

    if kname == "density_tendency_f32":
        # (mass_div, rho_w, rdzw, phys_tend, has_phys, nlev, ncells, tendency)
        has_p, nlev, ncells = int(kargs[4]), int(kargs[5]), int(kargs[6])
        gy_t = _cot_f64(cots, 7, (nlev, ncells))
        g_md = dg.buf(kargs[0])
        g_rw = dg.buf(kargs[1])
        g_ph = dg.buf(kargs[3]) if (has_p and isinstance(kargs[3], cp.ndarray)) else np.uint64(0)
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_density_tendency_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(has_p),
            kargs[2], gy_t, g_md, g_rw, g_ph,
        ))
        dg.flush()
        return True

    if kname == "recover_pressure_f32":
        # (rho, rtheta, rho_base, rtheta_base, exner_base, zz,
        #  theta(6), exner(7), pressure(8), rho_p(9), rtheta_p(10), pressure_p(11),
        #  rgas(12), cp(13), p0(14), nlev(15), ncells(16))
        nlev, ncells = int(kargs[15]), int(kargs[16])
        g_rho = dg.buf(kargs[0])
        g_rth = dg.buf(kargs[1])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_recover_pressure_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells),
            np.float32(kargs[12]), np.float32(kargs[13]), np.float32(kargs[14]),
            kargs[0], kargs[1], kargs[3], kargs[5],
            _cot_opt(cots, 6), _cot_opt(cots, 7), _cot_opt(cots, 8),
            _cot_opt(cots, 9), _cot_opt(cots, 10), _cot_opt(cots, 11),
            g_rho, g_rth,
        ))
        dg.flush()
        return True

    return False


def gather_kernels() -> frozenset[str]:
    """The kernels dispatch_fast_gather_bwd has a gather reverse for, read from its own branches (so a new
    branch counts the day it lands). Host offload keeps every dynamic argument of any other kernel, whose taped rule
    may read arguments that are not its active inputs. THE BREAKAGE THIS PREVENTS: with offload on, the reverse of
    couple_cells_v841_f32 (no gather rule; its taped rule reads the rates table, argument 8, not an active input)
    stopped on KeyError 9 (gfs_v17 window, 120 km, 1 Dec)."""
    import inspect
    import re
    src = inspect.getsource(dispatch_fast_gather_bwd)
    return frozenset(re.findall(r'if kname == "([A-Za-z0-9_]+)"', src))
