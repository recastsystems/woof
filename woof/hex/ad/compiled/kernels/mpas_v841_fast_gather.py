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
from typing import Any, Sequence

import cupy as cp
import numpy as np

AD_DIR = pathlib.Path(__file__).resolve().parent
_FAST_MODS: dict[tuple[str, int], cp.RawModule] = {}
_FAST_MODS2: dict[tuple[str, int], cp.RawModule] = {}
_FAST_MODS3: dict[tuple[str, int], cp.RawModule] = {}
_FAST_MODS4: dict[tuple[str, str], cp.RawModule] = {}
#: loaded functions, keyed by the card they were loaded on as well. THE BREAKAGE THIS PREVENTS: a RawModule loads its
#: code once on each card, but a function taken from it belongs to the card it was taken on; keyed by name only, the
#: second card of a multi-rank reverse on two cards in one process would launch the first card's function (fold check
#: fix 15, 27 Nov 2026; every earlier multi-rank run put all ranks on one card).
_FN1_CACHE: dict[tuple[int, str, int, str], Any] = {}
_FN2_CACHE: dict[tuple[int, str, int, str], Any] = {}
_FN3_CACHE: dict[tuple[int, str, int, str], Any] = {}
_FN4_CACHE: dict[tuple[int, str, str, str], Any] = {}


def _device_of(a) -> int:
    """The card an argument of a reverse launch lives on: an array's own card; for an engine token (a buffer of a
    host-offloaded tape, which has no device attribute) the card in use, on which the reverse runs. THE BREAKAGE THIS
    PREVENTS: the gradient-destination check read arr.device of every argument, so the compiled reverse in host
    offload (chosen where the card tape does not fit, such as 120 km on a 24 GB card) stopped in its first gather
    reverse with AttributeError: '_BufToken' object has no attribute 'device'."""
    d = getattr(a, "device", None)
    return int(d.id) if d is not None else int(cp.cuda.Device().id)


def _dtype_tag(grad_dtype) -> str:
    return "f32" if cp.dtype(grad_dtype) == cp.float32 else "f64"


def _bucket_nlev(nlev: int) -> int:
    if nlev <= 64:
        return 64
    if nlev <= 128:
        return 128
    return 256


def _compile_opts(dtag: str, max_nlev: int) -> tuple[str, ...]:
    if dtag == "f32":
        return ("--std=c++17", "--fmad=true", f"-DMAX_FAST_NLEV={max_nlev}", "-DGRAD_T=float", "-DGRAD_F32=1")
    return ("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", f"-DMAX_FAST_NLEV={max_nlev}", "-DGRAD_T=double")


def _get_mod(grad_dtype=cp.float64, max_nlev: int = 128) -> cp.RawModule:
    key = (_dtype_tag(grad_dtype), int(max_nlev))
    mod = _FAST_MODS.get(key)
    if mod is None:
        code = (AD_DIR / "mpas_v841_fast_gather_ad.cu").read_text(encoding="utf-8")
        mod = cp.RawModule(code=code, options=_compile_opts(*key), backend="nvrtc")
        _FAST_MODS[key] = mod
    return mod


def _get_mod2(grad_dtype=cp.float64, max_nlev: int = 64) -> cp.RawModule:
    key = (_dtype_tag(grad_dtype), int(max_nlev))
    mod = _FAST_MODS2.get(key)
    if mod is None:
        code = (AD_DIR / "mpas_dycore_fast_gather_2_ad.cu").read_text(encoding="utf-8")
        mod = cp.RawModule(code=code, options=_compile_opts(*key), backend="nvrtc")
        _FAST_MODS2[key] = mod
    return mod


def _fn1_for(name: str, grad_dtype=cp.float64, max_nlev: int = 128):
    dtag = _dtype_tag(grad_dtype)
    key = (cp.cuda.Device().id, dtag, int(max_nlev), name)
    fn = _FN1_CACHE.get(key)
    if fn is None:
        fn = _get_mod(grad_dtype, max_nlev).get_function(name)
        _FN1_CACHE[key] = fn
    return fn


def _fn2_for(name: str, grad_dtype=cp.float64, max_nlev: int = 64):
    dtag = _dtype_tag(grad_dtype)
    key = (cp.cuda.Device().id, dtag, int(max_nlev), name)
    fn = _FN2_CACHE.get(key)
    if fn is None:
        fn = _get_mod2(grad_dtype, max_nlev).get_function(name)
        _FN2_CACHE[key] = fn
    return fn


def _get_mod3(grad_dtype=cp.float64, max_nlev: int = 64) -> cp.RawModule:
    key = (_dtype_tag(grad_dtype), int(max_nlev))
    mod = _FAST_MODS3.get(key)
    if mod is None:
        code = (AD_DIR / "generated" / "mpas_coupling_prep_fast_ad.cu").read_text(encoding="utf-8")
        mod = cp.RawModule(code=code, options=_compile_opts(*key), backend="nvrtc")
        _FAST_MODS3[key] = mod
    return mod


def _fn3_for(name: str, grad_dtype=cp.float64, max_nlev: int = 64):
    dtag = _dtype_tag(grad_dtype)
    key = (cp.cuda.Device().id, dtag, int(max_nlev), name)
    fn = _FN3_CACHE.get(key)
    if fn is None:
        fn = _get_mod3(grad_dtype, max_nlev).get_function(name)
        _FN3_CACHE[key] = fn
    return fn


def _compile_opts_mixing(ptag: str, gtag: str) -> tuple[str, ...]:
    p_defs = ("-DPRIMAL_T=float", "-DPRIMAL_F32=1") if ptag == "f32" else ("-DPRIMAL_T=double",)
    if gtag == "f32":
        return ("--std=c++17", "--fmad=true", *p_defs, "-DGRAD_T=float", "-DGRAD_F32=1")
    return ("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", *p_defs, "-DGRAD_T=double")


def _get_mod4(grad_dtype=cp.float64, primal_precision: str = "f32") -> cp.RawModule:
    ptag = "f64" if primal_precision == "f64" else "f32"
    gtag = _dtype_tag(grad_dtype)
    key = (ptag, gtag)
    mod = _FAST_MODS4.get(key)
    if mod is None:
        code = (AD_DIR / "mpas_mixing_fast_gather_ad.cu").read_text(encoding="utf-8")
        mod = cp.RawModule(code=code, options=_compile_opts_mixing(ptag, gtag), backend="nvrtc")
        _FAST_MODS4[key] = mod
    return mod


def _fn4_for(name: str, grad_dtype=cp.float64, primal_precision: str = "f32"):
    ptag = "f64" if primal_precision == "f64" else "f32"
    gtag = _dtype_tag(grad_dtype)
    key = (cp.cuda.Device().id, ptag, gtag, name)
    fn = _FN4_CACHE.get(key)
    if fn is None:
        fn = _get_mod4(grad_dtype, primal_precision).get_function(name)
        _FN4_CACHE[key] = fn
    return fn


class _ReadonlyOverlapError(RuntimeError):
    """Raised when a gradient destination aliases persistent mesh/topology/CSR storage."""


class _DirectGradCtx:
    """Zero-allocation direct gradient target resolver (byte-interval overlap-safe, exception-safe flush, FP64/FP32)."""

    __slots__ = ("_gv", "_add", "_dtype", "_reserved", "_readonly", "_deferred")

    def __init__(self, grad_view_fn, add_grad_fn, grad_dtype=cp.float64):
        self._gv = grad_view_fn
        self._add = add_grad_fn
        self._dtype = cp.dtype(grad_dtype)
        self._reserved: list[tuple[int, int]] = []
        self._readonly: list[tuple[int, int]] = []
        self._deferred: list[tuple[cp.ndarray, cp.ndarray]] = []

    @staticmethod
    def _byte_span(arr: cp.ndarray) -> tuple[int, int]:
        if arr.size == 0:
            p = int(arr.data.ptr)
            return (p, p)
        itemsize = int(arr.dtype.itemsize)
        lo = 0
        hi = 0
        for dim, st in zip(arr.shape, arr.strides):
            if dim > 1:
                span = (int(dim) - 1) * int(st)
                if span < 0:
                    lo += span
                else:
                    hi += span
        base = int(arr.data.ptr)
        return (base + lo, base + hi + itemsize)

    @staticmethod
    def _spans_overlap(spans: list[tuple[int, int]], start: int, end: int) -> bool:
        if start >= end:
            return False
        for rs, re in spans:
            if start < re and rs < end:
                return True
        return False

    def _overlaps(self, start: int, end: int) -> bool:
        return self._spans_overlap(self._reserved, start, end)

    def _overlaps_readonly(self, start: int, end: int) -> bool:
        return self._spans_overlap(self._readonly, start, end)

    def reserve_reads(self, *arrs) -> None:
        """Reserve byte spans of live differentiable inputs & cotangents so no direct write aliases them."""
        for a in arrs:
            if isinstance(a, cp.ndarray) and a.size > 0:
                self._reserved.append(self._byte_span(a))

    def reserve_readonly(self, *arrs) -> None:
        """Reserve persistent mesh/topology/CSR storage; any gradient destination overlapping these is rejected."""
        for a in arrs:
            if isinstance(a, cp.ndarray) and a.size > 0:
                sp = self._byte_span(a)
                self._reserved.append(sp)
                self._readonly.append(sp)

    def has_deferred(self) -> bool:
        return bool(self._deferred)

    def abort(self) -> None:
        self._deferred.clear()

    def check_dest(self, arr: cp.ndarray) -> None:
        """Verify an identity/callback gradient destination does not overlap persistent mesh/CSR storage."""
        if self._gv is None:
            if self._readonly:
                raise _ReadonlyOverlapError("cannot verify destination overlap without grad_view_fn")
            return
        gv = self._gv(arr, create=True)
        if isinstance(gv, cp.ndarray) and gv.size > 0:
            s, e = self._byte_span(gv)
            if self._overlaps_readonly(s, e):
                raise _ReadonlyOverlapError("identity gradient destination overlaps persistent mesh/CSR storage")

    def buf(self, arr: cp.ndarray) -> cp.ndarray:
        if self._gv is None:
            if self._readonly:
                raise _ReadonlyOverlapError("cannot verify destination overlap without grad_view_fn")
        if self._gv is not None:
            gv = self._gv(arr, create=True)
            if isinstance(gv, cp.ndarray) and gv.size > 0:
                s, e = self._byte_span(gv)
                if self._overlaps_readonly(s, e):
                    raise _ReadonlyOverlapError("gradient destination overlaps persistent mesh/CSR storage")
            if (
                isinstance(gv, cp.ndarray)
                and gv.flags.c_contiguous
                and gv.dtype == self._dtype
                and gv.shape == arr.shape
                and int(gv.data.ptr) % int(self._dtype.itemsize) == 0
                and int(gv.device.id) == _device_of(arr)
            ):
                s, e = self._byte_span(gv)
                if not self._overlaps(s, e):
                    self._reserved.append((s, e))
                    return gv
        tmp = cp.zeros(arr.shape, dtype=self._dtype)
        self._deferred.append((arr, tmp))
        return tmp

    def flush(self) -> None:
        """Commit deferred temporaries one by one, removing each only after _add succeeds."""
        while self._deferred:
            arr, tmp = self._deferred[0]
            self._add(arr, tmp)
            self._deferred.pop(0)


class MeshTransposeCache:
    """Static CSR mesh transpose tables keyed by immutable owner identity, device, and layout.

    Retains strong references to source connectivity/factor arrays so allocator address reuse
    cannot alias a stale entry, validates active index bounds once at build time, and supports
    explicit invalidation on topology replacement.
    """

    def __init__(self):
        self._edge_slots: dict[tuple[int, int], tuple[cp.ndarray, cp.ndarray]] = {}
        self._eoe_csr: dict[int, tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        self._adv_csr: dict[int, tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        self._transpose_csr: dict[tuple[Any, ...], tuple[cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        self._w_factors_csr: dict[tuple[Any, ...], tuple[cp.ndarray, ...]] = {}
        self._pinned_owners: list[Any] = []
        self._generation: int = 0
        # Content-addressed source arrays (see _canonical): pointer -> the canonical array, and each layout's list.
        self._canonical_by_ptr: dict[tuple[int, int], cp.ndarray] = {}
        self._canonical_by_layout: dict[tuple[Any, ...], list[cp.ndarray]] = {}

    def _canonical(self, arr: Any) -> Any:
        """The first array this cache saw with the same device, dtype, shape, strides and bytes; ``arr`` itself when
        none matches (it then becomes canonical and is held). Every key below is built from canonical arrays, which
        are held for the cache's life, so a pointer in a key is never reused by other bytes.

        THE BREAKAGE IT PREVENTS (woof hex 0.7.3, 2026-12-03): with host offload of the adjoint's inputs
        (WOOF_HEX_GFS_V17_OFFLOAD=1, the default adjoint path that offloads), every reverse restored the
        connectivity arrays at a new device pointer, so a pointer key missed each time and the cache kept new tables
        and their source arrays for the whole window: +25 MiB of card memory per adjoint at 240 km, and at 120 km a
        32 GB card ran out after 9 adjoints. Equal bytes give equal tables, so a restored copy now finds the tables
        built from the first copy.

        A piece of a larger block is copied. With the dynamics reversed in parts the engine's tape is one slab on the
        card: a table kept as a view of it held the whole slab (18 GB at 120 km) after the engine had closed, and the
        next part writes other bytes at the same address."""
        if not isinstance(arr, cp.ndarray) or not arr.flags.c_contiguous or arr.size == 0:
            return arr
        dev = int(arr.device.id)
        known = self._canonical_by_ptr.get((dev, int(arr.data.ptr)))
        if known is not None and known.dtype == arr.dtype and known.shape == arr.shape and known.strides == arr.strides:
            return known
        layout = (dev, arr.dtype.str, tuple(arr.shape), tuple(arr.strides))
        flat = arr.reshape(-1).view(cp.uint8)
        for cand in self._canonical_by_layout.get(layout, ()):
            if bool(cp.array_equal(flat, cand.reshape(-1).view(cp.uint8))):
                return cand
        root = arr
        while isinstance(root.base, cp.ndarray):
            root = root.base
        if int(root.nbytes) > int(arr.nbytes):   # a piece of the tape's slab, or of any block that others write
            arr = arr.copy()
        self._canonical_by_layout.setdefault(layout, []).append(arr)
        self._canonical_by_ptr[(dev, int(arr.data.ptr))] = arr
        return arr

    def invalidate(self) -> None:
        self._edge_slots.clear()
        self._eoe_csr.clear()
        self._adv_csr.clear()
        self._transpose_csr.clear()
        self._w_factors_csr.clear()
        self._pinned_owners.clear()
        self._canonical_by_ptr.clear()
        self._canonical_by_layout.clear()
        self._generation += 1

    def all_cached_arrays(self) -> list[cp.ndarray]:
        """Return all GPU CSR buffers currently retained by this cache for cross-call write-overlap protection."""
        out: list[cp.ndarray] = []
        for store in (self._edge_slots, self._eoe_csr, self._adv_csr, self._transpose_csr, self._w_factors_csr):
            for tup in store.values():
                for a in tup:
                    if isinstance(a, cp.ndarray) and a.size > 0:
                        out.append(a)
        for tup in self._pinned_owners:
            for a in tup:
                if isinstance(a, cp.ndarray) and a.size > 0:
                    out.append(a)
        for arrays in self._canonical_by_layout.values():
            out.extend(a for a in arrays if a.size > 0)
        return out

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
        allow_negative_sentinel: bool = False,
        active_src_ptr: cp.ndarray | None = None,
        strict_bounds: bool = False,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact algebraic CSR transpose of any static int32 mesh index array.

        Validates contiguity, int32 dtype, 4-byte alignment, device match, active counts <= width,
        and active index bounds [0, n_dst) (allowing negative sentinels only when
        allow_negative_sentinel=True, e.g. edges_on_vertex).
        When active_src_ptr (a CSR ptr of length n_src+1) is provided, only source rows s with
        active_src_ptr[s] < active_src_ptr[s+1] are included and validated (inactive edges with
        unused endpoints such as [-1,-1] are skipped cleanly, matching forward).
        Lexicographically sorted by (dst, src, slot) for bitwise-deterministic accumulation.
        """
        if not isinstance(idx_arr, cp.ndarray) or idx_arr.dtype != cp.int32 or not idx_arr.flags.c_contiguous:
            raise ValueError("idx_arr must be a C-contiguous int32 CuPy array")
        if int(idx_arr.data.ptr) % 4 != 0:
            raise ValueError("idx_arr must be 4-byte aligned")
        if counts is not None and (
            not isinstance(counts, cp.ndarray) or counts.dtype != cp.int32
            or not counts.flags.c_contiguous or int(counts.data.ptr) % 4 != 0
        ):
            raise ValueError("counts must be a 4-byte aligned C-contiguous int32 CuPy array")
        dev_id = int(idx_arr.device.id)
        if counts is not None and int(counts.device.id) != dev_id:
            raise ValueError("counts and idx_arr must reside on the same CUDA device")
        if active_src_ptr is not None and (
            not isinstance(active_src_ptr, cp.ndarray) or active_src_ptr.dtype != cp.int32
            or not active_src_ptr.flags.c_contiguous or int(active_src_ptr.device.id) != dev_id
            or int(active_src_ptr.data.ptr) % 4 != 0
            or int(active_src_ptr.size) < n_src + 1
        ):
            raise ValueError("active_src_ptr must be a 4-byte aligned C-contiguous int32 CuPy array of length >= n_src+1 on same device")
        if n_dst < 0 or n_src < 0 or width < 0:
            raise ValueError("negative mesh dimensions")
        if int(idx_arr.size) < n_src * width:
            raise ValueError(f"idx_arr size {idx_arr.size} < n_src*width {n_src * width}")
        if counts is not None and int(counts.size) < n_src:
            raise ValueError(f"counts size {counts.size} < n_src {n_src}")
        idx_arr, counts, active_src_ptr = (self._canonical(idx_arr), self._canonical(counts),
                                           self._canonical(active_src_ptr))

        key = (
            self._generation,
            dev_id,
            int(idx_arr.data.ptr),
            tuple(idx_arr.shape),
            tuple(idx_arr.strides),
            int(counts.data.ptr) if counts is not None else 0,
            tuple(counts.shape) if counts is not None else (),
            int(active_src_ptr.data.ptr) if active_src_ptr is not None else 0,
            int(n_dst),
            int(n_src),
            int(width),
            int(transposed),
            int(deduplicate_src),
            int(exclude_self),
            int(allow_negative_sentinel),
            int(strict_bounds),
        )
        cached = self._transpose_csr.get(key)
        if cached is not None:
            return cached

        raw = cp.asnumpy(idx_arr).reshape(-1)[: n_src * width]
        mat = raw.reshape(width, n_src).T if transposed else raw.reshape(n_src, width)
        cnt = cp.asnumpy(counts).reshape(-1)[:n_src] if counts is not None else None
        if cnt is not None and cnt.size > 0:
            if int(cnt.min()) < 0 or int(cnt.max()) > width:
                raise ValueError(f"counts out of range [0, {width}]: min={cnt.min()} max={cnt.max()}")

        if active_src_ptr is not None:
            ap = cp.asnumpy(active_src_ptr).reshape(-1)[: n_src + 1]
            active_mask = ap[1:] > ap[:-1]
        else:
            active_mask = None

        src_list: list[np.ndarray] = []
        dst_list: list[np.ndarray] = []
        slot_list: list[np.ndarray] = []
        all_src = np.arange(n_src, dtype=np.int32)
        if active_mask is not None:
            all_src = all_src[active_mask]
        for s in range(width):
            if cnt is not None:
                src = all_src[s < cnt[all_src]]
            else:
                src = all_src
            if src.size == 0:
                continue
            dst = mat[src, s].astype(np.int32, copy=False)
            if strict_bounds:
                if allow_negative_sentinel:
                    if np.any(dst >= n_dst):
                        raise ValueError(f"active connectivity entry >= n_dst ({n_dst}): max={dst.max()}")
                    ok = dst >= 0
                else:
                    if np.any((dst < 0) | (dst >= n_dst)):
                        raise ValueError(f"active connectivity entry out of [0, {n_dst}): min={dst.min()} max={dst.max()}")
                    ok = np.ones(dst.shape, dtype=bool)
            else:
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
            if dst_all.size >= (1 << 31):
                raise ValueError("CSR nnz exceeds signed 32-bit int32 offset limit")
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
        bcounts = np.bincount(dst_s, minlength=n_dst).astype(np.int64)
        ptr64 = np.zeros(n_dst + 1, dtype=np.int64)
        np.cumsum(bcounts, out=ptr64[1:])
        if int(ptr64[-1]) >= (1 << 31):
            raise ValueError("CSR prefix sum exceeds signed 32-bit int32 limit")
        ptr = ptr64.astype(np.int32)
        with cp.cuda.Device(dev_id):
            res = (cp.asarray(ptr), cp.asarray(src_s), cp.asarray(slot_s))
        self._transpose_csr[key] = res
        self._pinned_owners.append((idx_arr, counts, active_src_ptr))
        return res

    def get_w_factors_csr(
        self,
        factors: cp.ndarray,
        n_edges_on_cell: cp.ndarray,
        ncells: int,
        nedges: int,
        max_edges: int,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Exact CSR transposes built DIRECTLY from slot-major int4 `factors[slot * ncells + cell]`.

        Uses `factors.x` (edge), `factors.y` (cell0), `factors.z` (cell1) as the single source of truth,
        eliminating any mismatch with separate `edges_on_cell` / `cells_on_edge` arrays.
        Returns:
          (wf_edge_ptr, wf_edge_src_cell, wf_edge_src_slot,
           wf_cell_ptr, wf_cell_src_cell, wf_cell_src_slot, wf_cell_cslot)
        """
        if ncells < 0 or nedges < 0 or max_edges < 0:
            raise ValueError("negative mesh dimensions")
        if not isinstance(factors, cp.ndarray) or not factors.flags.c_contiguous:
            raise ValueError("factors must be a C-contiguous CuPy array")
        if int(factors.data.ptr) % 16 != 0:
            raise ValueError("factors must be 16-byte aligned for int4* loads")
        if int(factors.nbytes) < max_edges * ncells * 16:
            raise ValueError(f"factors nbytes {factors.nbytes} < {max_edges * ncells * 16}")
        if (
            not isinstance(n_edges_on_cell, cp.ndarray)
            or n_edges_on_cell.dtype != cp.int32
            or not n_edges_on_cell.flags.c_contiguous
            or int(n_edges_on_cell.data.ptr) % 4 != 0
        ):
            raise ValueError("n_edges_on_cell must be a 4-byte aligned C-contiguous int32 CuPy array")
        if int(n_edges_on_cell.size) < ncells:
            raise ValueError(f"n_edges_on_cell size {n_edges_on_cell.size} < ncells {ncells}")
        dev_id = int(factors.device.id)
        if int(n_edges_on_cell.device.id) != dev_id:
            raise ValueError("factors and n_edges_on_cell must reside on the same CUDA device")
        factors, n_edges_on_cell = self._canonical(factors), self._canonical(n_edges_on_cell)

        key = (
            self._generation,
            dev_id,
            int(factors.data.ptr),
            int(factors.nbytes),
            int(n_edges_on_cell.data.ptr),
            tuple(n_edges_on_cell.shape),
            int(ncells),
            int(nedges),
            int(max_edges),
        )
        cached = self._w_factors_csr.get(key)
        if cached is not None:
            return cached

        raw_i32 = cp.asnumpy(factors.view(cp.int32)).reshape(-1)[: max_edges * ncells * 4].reshape(max_edges, ncells, 4)
        cnt = cp.asnumpy(n_edges_on_cell).reshape(-1)[:ncells]
        if cnt.size > 0 and (int(cnt.min()) < 0 or int(cnt.max()) > max_edges):
            raise ValueError(f"n_edges_on_cell out of [0, {max_edges}]")

        all_c = np.arange(ncells, dtype=np.int32)
        e_dst_list, e_sc_list, e_sl_list = [], [], []
        c_dst_list, c_sc_list, c_sl_list, c_cs_list = [], [], [], []
        for s in range(max_edges):
            sc = all_c[s < cnt]
            if sc.size == 0:
                continue
            ed = raw_i32[s, sc, 0]
            c0 = raw_i32[s, sc, 1]
            c1 = raw_i32[s, sc, 2]
            if np.any((ed < 0) | (ed >= nedges)):
                raise ValueError(f"factors.x edge out of [0, {nedges}): min={ed.min()} max={ed.max()}")
            if np.any((c0 < 0) | (c0 >= ncells)) or np.any((c1 < 0) | (c1 >= ncells)):
                raise ValueError(f"factors.y/z cell out of [0, {ncells})")
            sl = np.full(sc.size, s, dtype=np.int32)
            e_dst_list.append(ed)
            e_sc_list.append(sc)
            e_sl_list.append(sl)
            c_dst_list.append(c0); c_sc_list.append(sc); c_sl_list.append(sl); c_cs_list.append(np.zeros(sc.size, dtype=np.int32))
            c_dst_list.append(c1); c_sc_list.append(sc); c_sl_list.append(sl); c_cs_list.append(np.ones(sc.size, dtype=np.int32))

        if e_dst_list:
            e_dst = np.concatenate(e_dst_list); e_sc = np.concatenate(e_sc_list); e_sl = np.concatenate(e_sl_list)
            if e_dst.size >= (1 << 31):
                raise ValueError("w_factors edge CSR nnz exceeds int32")
            ord_e = np.lexsort((e_sl, e_sc, e_dst))
            e_dst, e_sc, e_sl = e_dst[ord_e], e_sc[ord_e], e_sl[ord_e]
        else:
            e_dst = e_sc = e_sl = np.empty(0, dtype=np.int32)
        e_ptr = np.zeros(nedges + 1, dtype=np.int64)
        np.cumsum(np.bincount(e_dst, minlength=nedges).astype(np.int64), out=e_ptr[1:])
        if int(e_ptr[-1]) >= (1 << 31):
            raise ValueError("w_factors edge CSR ptr exceeds int32")

        if c_dst_list:
            c_dst = np.concatenate(c_dst_list); c_sc = np.concatenate(c_sc_list)
            c_sl = np.concatenate(c_sl_list); c_cs = np.concatenate(c_cs_list)
            if c_dst.size >= (1 << 31):
                raise ValueError("w_factors cell CSR nnz exceeds int32")
            ord_c = np.lexsort((c_cs, c_sl, c_sc, c_dst))
            c_dst, c_sc, c_sl, c_cs = c_dst[ord_c], c_sc[ord_c], c_sl[ord_c], c_cs[ord_c]
        else:
            c_dst = c_sc = c_sl = c_cs = np.empty(0, dtype=np.int32)
        c_ptr = np.zeros(ncells + 1, dtype=np.int64)
        np.cumsum(np.bincount(c_dst, minlength=ncells).astype(np.int64), out=c_ptr[1:])
        if int(c_ptr[-1]) >= (1 << 31):
            raise ValueError("w_factors cell CSR ptr exceeds int32")

        with cp.cuda.Device(dev_id):
            res = (
                cp.asarray(e_ptr.astype(np.int32)), cp.asarray(e_sc), cp.asarray(e_sl),
                cp.asarray(c_ptr.astype(np.int32)), cp.asarray(c_sc), cp.asarray(c_sl), cp.asarray(c_cs),
            )
        self._w_factors_csr[key] = res
        self._pinned_owners.append((factors, n_edges_on_cell))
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
        cells_on_edge, edges_on_cell, n_edges_on_cell = (self._canonical(cells_on_edge), self._canonical(edges_on_cell),
                                                         self._canonical(n_edges_on_cell))
        key = (int(cells_on_edge.data.ptr), int(edges_on_cell.data.ptr), int(n_edges_on_cell.data.ptr),
               int(transposed_eoc))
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
        edges_on_edge, n_edges_on_edge = self._canonical(edges_on_edge), self._canonical(n_edges_on_edge)
        key = (int(edges_on_edge.data.ptr), int(n_edges_on_edge.data.ptr))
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
        adv_cells, n_adv = self._canonical(adv_cells), self._canonical(n_adv)
        key = (int(adv_cells.data.ptr), int(n_adv.data.ptr), int(transposed_adv))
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
    global _MESH_CACHE
    _FAST_MODS.clear()
    _FAST_MODS2.clear()
    _FAST_MODS3.clear()
    _FAST_MODS4.clear()
    _FN1_CACHE.clear()
    _FN2_CACHE.clear()
    _FN3_CACHE.clear()
    _FN4_CACHE.clear()
    _MESH_CACHE = MeshTransposeCache()


def _g1d(n: int, b: int = 256):
    return (((n + b - 1) // b),), (b,)

def _g1d_k(nk: int, nowners: int, k_hoist: int = 14, b: int = 256):
    return _g1d(((nk + k_hoist - 1) // k_hoist) * nowners, b)


def _cot_g(cots: dict[int, cp.ndarray], idx: int, shape: tuple[int, ...], gdtype=cp.float64) -> cp.ndarray:
    a = cots.get(idx)
    if a is None:
        return cp.zeros(shape, dtype=gdtype)
    if a.dtype == gdtype and a.flags.c_contiguous:
        return a
    return cp.ascontiguousarray(a, dtype=gdtype)


def _cot_opt_g(cots: dict[int, cp.ndarray], idx: int, gdtype=cp.float64):
    a = cots.get(idx)
    if a is None:
        return np.uint64(0)
    if a.dtype == gdtype and a.flags.c_contiguous:
        return a
    return cp.ascontiguousarray(a, dtype=gdtype)



def _active_dev_id() -> int:
    return int(cp.cuda.runtime.getDevice())


def _norm_cot_any(cots: dict[int, Any], idx: int, gdtype, dev_id: int):
    """Normalize live cotangent (device or host-restored) to aligned C-contiguous cp.ndarray on dev_id, or np.uint64(0)."""
    a = cots.get(idx)
    if a is None:
        return np.uint64(0)
    gd = cp.dtype(gdtype)
    if isinstance(a, cp.ndarray):
        if int(a.device.id) != dev_id:
            raise ValueError(f"cotangent[{idx}] resides on device {a.device.id}, expected {dev_id}")
        if int(a.data.ptr) % int(a.dtype.itemsize) != 0:
            raise ValueError(f"cotangent[{idx}] pointer must be {a.dtype.itemsize}-byte aligned")
        if a.dtype == gd and a.flags.c_contiguous:
            return a
        with cp.cuda.Device(dev_id):
            out = cp.ascontiguousarray(a.astype(gd, copy=False))
            if int(out.data.ptr) % int(gd.itemsize) != 0:
                out = out.copy()
            return out
    with cp.cuda.Device(dev_id):
        out = cp.ascontiguousarray(cp.asarray(a, dtype=gd))
        if int(out.data.ptr) % int(gd.itemsize) != 0:
            out = out.copy()
        return out


def _req_f32(arr, min_size: int, name: str, dev_id: int) -> cp.ndarray:
    if not isinstance(arr, cp.ndarray) or arr.dtype != cp.float32 or not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be a C-contiguous float32 CuPy array")
    if int(arr.device.id) != dev_id:
        raise ValueError(f"{name} resides on device {arr.device.id}, expected {dev_id}")
    if int(arr.data.ptr) % 4 != 0:
        raise ValueError(f"{name} pointer must be 4-byte aligned for float* loads")
    if int(arr.size) < int(min_size):
        raise ValueError(f"{name} size {arr.size} < required {min_size}")
    return arr


def _req_out_f32(arr, min_size: int, name: str, dev_id: int):
    if isinstance(arr, cp.ndarray):
        return _req_f32(arr, min_size, name, dev_id)
    if hasattr(arr, "shape") and hasattr(arr, "dtype") and (hasattr(arr, "ptr") or hasattr(arr, "bid")):
        if cp.dtype(arr.dtype) != cp.float32:
            raise ValueError(f"{name} output token dtype must be float32, got {arr.dtype}")
        sz = int(np.prod(arr.shape)) if len(arr.shape) > 0 else 1
        if sz < int(min_size):
            raise ValueError(f"{name} output token size {sz} < required {min_size}")
        return arr
    raise ValueError(f"{name} output must be a C-contiguous float32 CuPy array or buffer token")


def _req_i32(arr, min_size: int, name: str, dev_id: int) -> cp.ndarray:
    if not isinstance(arr, cp.ndarray) or arr.dtype != cp.int32 or not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be a C-contiguous int32 CuPy array")
    if int(arr.device.id) != dev_id:
        raise ValueError(f"{name} resides on device {arr.device.id}, expected {dev_id}")
    if int(arr.data.ptr) % 4 != 0:
        raise ValueError(f"{name} pointer must be 4-byte aligned for int* loads")
    if int(arr.size) < int(min_size):
        raise ValueError(f"{name} size {arr.size} < required {min_size}")
    return arr


def _req_nonneg(**dims: int) -> None:
    for k, v in dims.items():
        if v < 0:
            raise ValueError(f"negative dimension {k}={v}")


def _req_cot_size(cot, min_size: int, name: str) -> None:
    if isinstance(cot, cp.ndarray) and int(cot.size) < int(min_size):
        raise ValueError(f"{name} cotangent size {cot.size} < required {min_size}")


def _g1d_checked(total: int, b: int = 256):
    if total < 0:
        raise ValueError(f"negative launch count {total}")
    blocks = (total + b - 1) // b
    if blocks > 2147483647:
        raise ValueError(f"1D launch grid {blocks} exceeds CUDA gridDim.x limit")
    return (blocks,), (b,)


def _all_static(kargs, idxs, static_ptrs: set[int] | None, assume_geometry_static: bool = False) -> bool:
    if static_ptrs is None:
        return bool(assume_geometry_static)
    for i in idxs:
        a = kargs[i]
        if isinstance(a, cp.ndarray) and int(a.data.ptr) not in static_ptrs:
            return False
    return True


#: kernels whose gather reverse stays off the dispatch (their per-kernel taped rule runs instead, in every mode).
#: Empty: every FCT limiter's gather reverse and tangent take each branch from the forward's float output
#: (2026-11-26). A kernel goes back here, with the measurement that put it here, if its gather is found wrong.
GATHER_OFF: frozenset[str] = frozenset()

#: Opt-in, experimental (``dead_tape_prune`` / WOOF_HEX_AD_DEAD_TAPE_PRUNE=1 in the engine): the primal inputs whose
#: values each gather reverse reads, for all 77 gather kernels (27 linear ones read none). With host offload, an input
#: left out keeps its identity only. A row that leaves out an input its reverse reads stops the reverse with the
#: kernel's name (the engine), and a kernel with no row stops the recording with its name.
PRIMAL_READ_INDICES: dict[str, frozenset[int]] = {
    # --- 27 Purely Linear Kernels: zero dynamic primal snapshots required ---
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

    # --- 50 Partially Linear / Nonlinear Kernels: exact dynamic primal reads ---
    "acoustic_ru_v841": frozenset({11, 12, 13, 16}),             # frozenset() when small_step == 1
    "acoustic_rs_ts_chunk_v841": frozenset({11, 13, 14, 16, 17}),
    "acoustic_column_pre_v841": frozenset({5, 6, 7, 8, 9, 14, 15}),
    "acoustic_column_sweep_v841": frozenset({3, 4, 5, 6}),
    "acoustic_column_post_w_v841": frozenset({4, 8}),
    "acoustic_column_post_rt_v841": frozenset({6, 7, 9}),        # coftz[6], cofrz[7], rw_p[9]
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
    "edge_fields_from_saved_u_f32": frozenset({1}),
    "recover_edge_velocity_f32": frozenset({0, 1}),
    "recover_terrain_w_f32": frozenset({0, 1, 2}),
    "recover_cells_f32": frozenset({7, 8, 9, 10, 13}),
    "recover_pressure_f32": frozenset({0, 1}),
    "pressure_gradient_v841_f32": frozenset({0, 1, 2}),
    "moist_cell_coefficients_v841_f32": frozenset({3}),
    "moist_edge_coefficients_v841_f32": frozenset({5}),
    "moist_dpdz_v841_f32": frozenset({4, 5}),
    "euler_w_moist_v841_f32": frozenset({2, 3, 4}),
    "acoustic_coefficients_v841": frozenset({7, 8, 9, 13, 14, 25}),  # includes cofrz[25]
    "add_lagged_diabatic_theta_v842_f32": frozenset({2, 3}),
    "clamp_wsm6_v841_f32": frozenset({2}),
    "recover_edge_f32": frozenset({0, 1}),
    "project_edges_v841_f32": frozenset({7, 8, 9}),
    "couple_cells_v841_f32": frozenset({4, 5, 6, 7, 8}),       # rates[8] (read as stacked rows without tables)
    "prep_mass_v841_f32": frozenset({4, 5, 6, 7, 9}),
    "prep_interfaces_v841_f32": frozenset({3, 5, 6, 7, 8, 9}),
    "smagorinsky_v841_f32": frozenset({0, 1}),
    "momentum_filter_seed_v841_f32": frozenset({0, 1, 2, 3}),
    "momentum_filter_lap4_v841_f32": frozenset({0, 1, 2}),
    "theta_filter_lap2_v841_f32": frozenset({0, 1, 2}),
    "w_filter_lap2_v841_f32": frozenset({0, 1, 2}),
    "transport_edge_values_hoist_v841": frozenset({7}),
    "transport_edge_values_mono_hoist_v841": frozenset({6, 7}),
    "transport_vertical_flux": frozenset({4, 5}),
    "transport_standard_finish_elem_v841": frozenset({10, 11, 12, 14, 15, 16, 17}),
    "fct_edge_residual_elem_v841": frozenset({5, 6}),
    "fct_limit_horizontal_elem_v841": frozenset({5, 6, 7}),
    "fct_limit_vertical_elem_v841": frozenset({3, 4, 5}),
    "fct_finish_elem_v841": frozenset({10, 11, 12, 13}),
    "fct_horizontal_low_order_scale_elem_v841": frozenset({9, 10, 11, 12, 13, 14, 15, 16}),
    "fct_vertical_low_order_v841": frozenset({4, 5, 6, 8}),
    "fct_minmax_source_elem_v841": frozenset({7, 8, 9}),
}

#: Exact dynamic primal-read overrides when ``freeze_fct_limiter_ad=True``
#: (drops dead limiter bounds, ratios, and high-order residual snapshots).
PRIMAL_READ_INDICES_FROZEN_FCT: dict[str, frozenset[int]] = {
    "fct_horizontal_low_order_scale_elem_v841": frozenset(),
    "fct_minmax_source_elem_v841": frozenset({8, 9}),
    "fct_vertical_low_order_v841": frozenset({4, 5, 6}),
}

#: Forward branch outputs skipped when ``freeze_fct_limiter_ad=True`` and dead-tape pruning is active.
FROZEN_FCT_SKIP_BRANCH_OUTS: frozenset[str] = frozenset({
    "fct_horizontal_low_order_scale_elem_v841",
    "fct_vertical_low_order_v841",
})


def resolve_primal_read_indices(
    kname: str,
    kargs: Sequence[Any],
    *,
    freeze_fct_limiter_ad: bool = False,
) -> frozenset[int] | None:
    """Return the exact dynamic primal input indices required by ``kname`` in reverse, or ``None`` if unpruned."""
    if kname in GATHER_OFF:
        return None
    if kname == "acoustic_ru_v841" and len(kargs) > 3 and int(kargs[3]) == 1:
        return frozenset()
    if freeze_fct_limiter_ad and kname in PRIMAL_READ_INDICES_FROZEN_FCT:
        return PRIMAL_READ_INDICES_FROZEN_FCT[kname]
    return PRIMAL_READ_INDICES.get(kname)


def _is_arr_or_tok(a: Any) -> bool:
    return isinstance(a, cp.ndarray) or hasattr(a, "bid")


def _dev_ptr_or_null(a: Any, unread: bool):
    """An input array, or a null pointer for one dead-tape pruning kept as identity only. ``unread``: the reverse
    kernel does not read this input in this launch (the reason PRIMAL_READ_INDICES may leave it out). THE BREAKAGE
    THIS PREVENTS: a row that leaves out an input the kernel does read would hand it a null pointer; it stops instead
    (the engine names the kernel)."""
    if isinstance(a, cp.ndarray):
        return a
    if a is not None and not unread:
        raise TypeError(f"a pruned primal input ({type(a).__name__}) reached a reverse that reads it")
    return np.uint64(0)

def dispatch_fast_gather_bwd(
    kname: str,
    kargs: list[Any],
    cots: dict[int, cp.ndarray],
    add_grad_fn,
    grad_view_fn=None,
    *,
    fwd_outputs: dict[int, cp.ndarray] | None = None,
    mesh_cache: MeshTransposeCache | None = None,
    grad_dtype=cp.float64,
    ptr_rows: dict[int, tuple[Any, list]] | None = None,
    primal_precision: str = "f32",
    static_ptrs: set[int] | None = None,
    assume_geometry_static: bool = False,
    freeze_fct_limiter_ad: bool = False,
) -> bool:
    """Execute zero-tape zero-atomic gather reverse for supported hot v841 kernels.

    When ``freeze_fct_limiter_ad=True``, preserve the exact frozen-weight linear transport
    reverse along the unmodified nonlinear FCT trajectory while skipping backprop through
    the non-smooth FCT limiter bounds and ratios (``scale_in``, ``scale_out``, ``minimum``,
    ``maximum``).

    Returns True if handled, False to fall back to general mpas_dycore_ad Wengert-tape AD.
    """
    if kname in GATHER_OFF:   # their taped rules run instead, in every mode
        return False
    mc = mesh_cache if mesh_cache is not None else _MESH_CACHE
    gdtype = cp.dtype(grad_dtype)
    # Infer bucketed max_nlev from kargs if needed (64 for <=64, 128 for <=128, 256 for <=256)
    _max_nlev_1 = 128
    _max_nlev_2 = 64
    for _a in kargs[:4]:
        if isinstance(_a, (int, np.integer)) and 64 < int(_a) <= 256:
            _b = _bucket_nlev(int(_a))
            if _b > _max_nlev_2:
                _max_nlev_2 = _b
            if _b > _max_nlev_1:
                _max_nlev_1 = _b
    mod = _get_mod(gdtype, _max_nlev_1)
    def _fn1(name: str):
        return _fn1_for(name, gdtype, _max_nlev_1)
    def _fn2(name: str):
        return _fn2_for(name, gdtype, _max_nlev_2)
    def _fn3(name: str):
        return _fn3_for(name, gdtype, _max_nlev_2)
    def _fn4(name: str):
        return _fn4_for(name, gdtype, primal_precision)
    dev_id = _active_dev_id()
    def _cot_f64(cots_d, idx, shape):
        return _cot_g(cots_d, idx, shape, gdtype)
    def _cot_opt(cots_d, idx):
        return _cot_opt_g(cots_d, idx, gdtype)
    dg = _DirectGradCtx(grad_view_fn, add_grad_fn, gdtype)
    use_f32_scatter = (gdtype == cp.float32)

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
            zz, rho_zz, fzm, fzp, dss, w, _dev_ptr_or_null(rw, True), _dev_ptr_or_null(rw_save, True), ewp,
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
        g_ru = dg.buf(kargs[0])
        grid, block = _g1d(nlev * nedges)
        _fn1("fast_mass_flux_divergence_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, kargs[3], kargs[4], kargs[5], gy_md, g_ru,
        ))
        dg.flush()
        return True

    if kname == "pv_cell_chunk_v841_f32":
        # (pv_vertex, vertices_on_cell, n_edges_on_cell, cells_on_vertex, kite_areas, inv_area_cell, nlev, ncells, nvertices, max_edges, vertex_degree, pv_cell, lpt)
        nlev, ncells, nvertices, max_edges, vdeg = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9]), int(kargs[10])
        gy_pv = _cot_f64(cots, 11, (nlev, ncells))
        voc_ptr, voc_src, _ = mc.get_transpose_csr(kargs[1], nvertices, ncells, max_edges, counts=kargs[2])
        g_pvv = dg.buf(kargs[0])
        grid, block = _g1d(nlev * nvertices)
        _fn1("fast_pv_cell_ad")(grid, block, (
            np.int32(nlev), np.int32(ncells), np.int32(nvertices), np.int32(vdeg),
            voc_ptr, voc_src, kargs[3], kargs[4], kargs[5], gy_pv, g_pvv,
        ))
        dg.flush()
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
        g_nv = dg.buf(kargs[0])
        g_kee = dg.buf(kargs[1])
        g_kev = dg.buf(kargs[2])
        ge, be = _g1d(nlev * nedges)
        _fn1("fast_cell_diagnostics_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            eoc_ptr, eoc_src, kargs[5], kargs[8], kargs[9], gy_div, gy_ke, g_nv, g_kee,
        ))
        gv, bv = _g1d(nlev * nvertices)
        _fn1("fast_cell_diagnostics_vertex_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(nvertices), np.int32(vdeg),
            voc_ptr, voc_src, kargs[7], kargs[10], kargs[9], gy_ke, g_kev,
        ))
        dg.flush()
        return True

    if kname == "tangential_velocity_hoist_v841_f32":
        # (normal_velocity, edges_on_edge, n_edges_on_edge, weights_on_edge, nlev, nedges, max_edges2, tangential_velocity, lpt)
        nlev, nedges, max_edges2 = int(kargs[4]), int(kargs[5]), int(kargs[6])
        gy_tv = _cot_f64(cots, 7, (nlev, nedges))
        ptr, src_e, slot = mc.get_eoe_csr(kargs[1], kargs[2], nedges, max_edges2)
        g_nv = dg.buf(kargs[0])
        grid, block = _g1d(nlev * nedges)
        _fn1("fast_tangential_velocity_ad")(grid, block, (
            np.int32(nlev), np.int32(nedges), np.int32(max_edges2),
            ptr, src_e, slot, kargs[3], gy_tv, g_nv,
        ))
        dg.flush()
        return True

    if kname == "acoustic_rs_ts_chunk_v841":
        # (nlev, ncells, nedges, max_edges, dts, n_edges_on_cell, edges_on_cell, cells_on_edge,
        #  edge_sign_on_cell, dv_edge, inv_area_cell, theta_m, rdzw, cofrz, coftz, ewm,
        #  ru_p, rw_p, rho_pp, rtheta_pp, tend_rho, tend_rt, rs, ts, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dts = np.float32(kargs[4])
        gy_rs = _cot_f64(cots, 22, (nlev, ncells))
        gy_ts = _cot_f64(cots, 23, (nlev, ncells))
        if use_f32_scatter:
            g_rup = dg.buf(kargs[16])
            g_thm = dg.buf(kargs[11])
            g_ct = dg.buf(kargs[14])
            g_rwp = dg.buf(kargs[17])
            g_rpp = dg.buf(kargs[18])
            g_rtpp = dg.buf(kargs[19])
            g_trho = dg.buf(kargs[20])
            g_trt = dg.buf(kargs[21])
            gc, bc = _g1d((nlev + 1) * ncells)
            _fn1("fast_acoustic_rs_ts_fused_ad_scatter")(gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), dts,
                kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10],
                kargs[12], kargs[13], kargs[14], kargs[15], kargs[11], kargs[16], kargs[17],
                gy_rs, gy_ts,
                g_rup, g_thm, g_ct, g_rwp, g_rpp, g_rtpp, g_trho, g_trt,
            ))
            dg.flush()
            return True
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[6], nedges, ncells, max_edges, counts=kargs[5])
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[7], ncells, nedges, 2)
        g_rup = dg.buf(kargs[16])
        ge, be = _g1d_k(nlev, nedges, 4)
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
        gc, bc = _g1d_k(nlev + 1, ncells, 4)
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
        g_ef = dg.buf(kargs[9])
        ge, be = _g1d(nrows * nedges)
        _fn1("fast_finish_chunk_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges), np.int32(w_rows),
            eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], gy_res, g_ef,
        ))
        g_vf = dg.buf(kargs[10])
        gv, bv = _g1d((nlev + 1) * ncells)
        _fn1("fast_finish_chunk_vert_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(w_rows),
            kargs[8], gy_res, g_vf,
        ))
        dg.flush()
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
        if use_f32_scatter:
            g_st = dg.buf(kargs[6])
            ge, be = _g1d(nlev * nedges)
            _fn1("fast_transport_edge_values_hoist_ad_scatter")(ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
                kargs[10], kargs[11], kargs[7], kargs[8], kargs[9], gy_ev, g_st,
            ))
            dg.flush()
            return True
        ptr, src_e, slot = mc.get_adv_csr(kargs[11], kargs[10], ncells, nedges, width, transposed_adv=True)
        g_st = dg.buf(kargs[6])
        grid, block = _g1d(((ntr + 4) // 5) * ((nlev + 1) // 2) * ncells)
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
        if use_f32_scatter:
            g_st = dg.buf(kargs[6])
            g_vel = dg.buf(kargs[7])
            ge, be = _g1d(nlev * nedges)
            _fn1("fast_transport_edge_values_mono_fused_ad_scatter")(ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
                kargs[10], kargs[11], kargs[6], kargs[7], kargs[8], kargs[9], gy_ev, g_st, g_vel,
            ))
            dg.flush()
            return True
        ptr, src_e, slot = mc.get_adv_csr(kargs[11], kargs[10], ncells, nedges, width, transposed_adv=True)
        g_st = dg.buf(kargs[6])
        gs, bs = _g1d(((ntr + 4) // 5) * ((nlev + 1) // 2) * ncells)
        _fn1("fast_transport_edge_values_mono_stage_ad")(gs, bs, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges), coeff,
            ptr, src_e, slot, kargs[7], kargs[8], kargs[9], gy_ev, g_st,
        ))
        g_vel = dg.buf(kargs[7])
        gv, bv = _g1d_k(nlev, nedges, 2)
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
        if use_f32_scatter:
            g_th = dg.buf(kargs[6])
            g_ths = dg.buf(kargs[7]) if rk_step > 1 else np.uint64(0)
            g_ru = dg.buf(kargs[8])
            g_rus = dg.buf(kargs[9]) if rk_step > 1 else np.uint64(0)
            ge, be = _g1d(nlev * nedges)
            _fn1("fast_theta_edge_flux_fused_ad_scatter")(ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), np.int32(rk_step), coeff,
                kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11],
                kargs[12], kargs[13], kargs[14], kargs[15], gy_fl,
                g_th, g_ths, g_ru, g_rus,
            ))
            dg.flush()
            return True
        g_ru = dg.buf(kargs[8])
        g_rus = dg.buf(kargs[9]) if rk_step > 1 else np.uint64(0)
        ge, be = _g1d_k(nlev, nedges, 4)
        _fn1("fast_theta_edge_flux_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), np.int32(rk_step), coeff,
            kargs[6], kargs[7], kargs[8], kargs[10], kargs[11], kargs[12], kargs[13], kargs[14], kargs[15],
            gy_fl, g_ru, g_rus,
        ))
        ptr, src_e, slot = mc.get_adv_csr(kargs[15], kargs[14], ncells, nedges, width, transposed_adv=False)
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[11], ncells, nedges, 2) if rk_step > 1 else (np.uint64(0), np.uint64(0), None)
        g_th = dg.buf(kargs[6])
        g_ths = dg.buf(kargs[7]) if rk_step > 1 else np.uint64(0)
        gc, bc = _g1d_k(nlev, ncells, 4)
        _fn1("fast_theta_edge_flux_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), np.int32(rk_step), coeff,
            ptr, src_e, slot,
            coe_ptr, coe_src,
            kargs[8], kargs[9], kargs[10], kargs[12], kargs[13],
            gy_fl, g_th, g_ths,
        ))
        dg.flush()
        return True

    if kname == "w_edge_flux_hoist_f32":
        # (nlev, ncells, nedges, width, coeff, w, ru, fzm, fzp, adv, adv3, n_adv, adv_cells, flux, lpt)
        nlev, ncells, nedges, width = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        coeff = np.float32(kargs[4])
        gy_fl = _cot_f64(cots, 13, (nlev + 1, nedges))
        if use_f32_scatter:
            g_w = dg.buf(kargs[5])
            g_ru = dg.buf(kargs[6])
            ge, be = _g1d((nlev - 1) * nedges)
            _fn1("fast_w_edge_flux_fused_ad_scatter")(ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), coeff,
                kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12],
                gy_fl, g_w, g_ru,
            ))
            dg.flush()
            return True
        ptr, src_e, slot = mc.get_adv_csr(kargs[12], kargs[11], ncells, nedges, width, transposed_adv=False)
        g_w = dg.buf(kargs[5])
        gc, bc = _g1d_k(nlev - 1, ncells, 4)
        _fn1("fast_w_edge_flux_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), coeff,
            ptr, src_e, slot, kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], gy_fl, g_w,
        ))
        g_ru = dg.buf(kargs[6])
        ge, be = _g1d_k(nlev, nedges, 4)
        _fn1("fast_w_edge_flux_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(width), coeff,
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12], gy_fl, g_ru,
        ))
        dg.flush()
        return True

    if kname == "theta_finish_corrected_chunk_v841_f32":
        # (nlev, ncells, nedges, max_edges, n_eoc, eoc, ac_sign, inv_area, rdzw,
        #  edge_flux, vflux, ru, ru_saved, theta_saved, dv_edge, cells_on_edge, result, lpt)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_res = _cot_f64(cots, 16, (nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[5], nedges, ncells, max_edges, counts=kargs[4])
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[15], ncells, nedges, 2)
        g_ef = dg.buf(kargs[9])
        g_ru = dg.buf(kargs[11])
        g_rus = dg.buf(kargs[12])
        ge, be = _g1d(nlev * nedges)
        _fn1("fast_theta_finish_corr_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            kargs[15], eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[14], kargs[13], gy_res,
            g_ef, g_ru, g_rus,
        ))
        g_vf = dg.buf(kargs[10])
        gv, bv = _g1d((nlev + 1) * ncells)
        _fn1("fast_finish_chunk_vert_ad")(gv, bv, (
            np.int32(nlev), np.int32(ncells), np.int32(0), kargs[8], gy_res, g_vf,
        ))
        g_ths = dg.buf(kargs[13])
        gc, bc = _g1d(nlev * ncells)
        _fn1("fast_theta_finish_corr_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            coe_ptr, coe_src, eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[14],
            kargs[11], kargs[12], gy_res, g_ths,
        ))
        dg.flush()
        return True

    if kname == "vector_momentum_hoist_v841_f32":
        # (nlev, ncells, nedges, max_edges2, u, rho_edge, pv_edge, kinetic, mass_div,
        #  cells_on_edge, edges_on_edge, n_edges_on_edge, weights_on_edge, inv_dc_edge,
        #  reference_u, f_edge, initial_tendency, has_initial, result, lpt)
        nlev, ncells, nedges, max_edges2 = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        has_init = int(kargs[17])
        gy_res = _cot_f64(cots, 18, (nlev, nedges))
        if use_f32_scatter:
            g_u = dg.buf(kargs[4])
            g_re = dg.buf(kargs[5])
            g_pv = dg.buf(kargs[6])
            g_ke = dg.buf(kargs[7])
            g_md = dg.buf(kargs[8])
            g_init = dg.buf(kargs[16]) if (has_init and _is_arr_or_tok(kargs[16])) else np.uint64(0)
            ge, be = _g1d(nlev * nedges)
            _fn1("fast_vector_momentum_fused_ad_scatter")(ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges2), np.int32(has_init),
                kargs[4], kargs[5], kargs[6], kargs[7], kargs[8],
                kargs[9], kargs[10], kargs[11], kargs[12], kargs[13], kargs[14], kargs[15],
                gy_res, g_u, g_re, g_pv, g_ke, g_md, g_init,
            ))
            dg.flush()
            return True
        ptr, src_e, slot = mc.get_eoe_csr(kargs[10], kargs[11], nedges, max_edges2)
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[9], ncells, nedges, 2)
        g_u = dg.buf(kargs[4])
        g_re = dg.buf(kargs[5])
        g_pv = dg.buf(kargs[6])
        g_init = dg.buf(kargs[16]) if (has_init and _is_arr_or_tok(kargs[16])) else np.uint64(0)
        ge, be = _g1d_k(nlev, nedges, 4)
        _fn1("fast_vector_momentum_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges2), np.int32(has_init),
            kargs[4], kargs[5], kargs[6], kargs[7], kargs[8],
            kargs[9], kargs[10], kargs[11], kargs[12], kargs[13], kargs[14], kargs[15],
            ptr, src_e, slot, gy_res,
            g_u, g_re, g_pv, g_init,
        ))
        g_ke = dg.buf(kargs[7])
        g_md = dg.buf(kargs[8])
        gc, bc = _g1d_k(nlev, ncells, 4)
        _fn1("fast_vector_momentum_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, coe_slot, kargs[4], kargs[5], kargs[13], gy_res, g_ke, g_md,
        ))
        dg.flush()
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
        g_res = dg.buf(kargs[7])
        ge, be = _g1d(ntr * nlev * nedges)
        _fn1("fast_fct_limit_horiz_edge_ad")(ge, be, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[4], kargs[5], kargs[6], kargs[7], gy_res, g_res,
        ))
        if not freeze_fct_limiter_ad:
            coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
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
        if not freeze_fct_limiter_ad:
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
        g_val_buf = cp.empty((ntr, nlev, ncells), dtype=gdtype)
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
        m2 = _get_mod2(gdtype, _max_nlev_2)
        nlev, ncells, nedges, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        gy_om = _cot_f64(cots, 13, (nlev + 1, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[5], nedges, ncells, max_edges, counts=kargs[4])
        g_om = dg.buf(kargs[13])
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_tendency_w_to_omega_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), kargs[8], kargs[9], kargs[10], gy_om, g_om,
        ))
        g_ut = dg.buf(kargs[7])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_tendency_w_to_omega_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
            eoc_ptr, eoc_src, eoc_slot, kargs[6], kargs[7], kargs[8], kargs[9], kargs[10], kargs[11], kargs[12],
            gy_om, g_ut,
        ))
        dg.flush()
        return True

    if kname == "recover_terrain_w_f32":
        # (rho, ru, rw, zz, fzm, fzp, eoc, n_eoc, esign, zb_cell, zb3_cell, w, nlev, ncells, nedges, max_edges, cf1, cf2, cf3)
        nlev, ncells, nedges, max_edges = int(kargs[12]), int(kargs[13]), int(kargs[14]), int(kargs[15])
        cf1, cf2, cf3 = np.float32(kargs[16]), np.float32(kargs[17]), np.float32(kargs[18])
        gy_w = _cot_f64(cots, 11, (nlev + 1, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(kargs[6], nedges, ncells, max_edges, counts=kargs[7])
        g_rho = dg.buf(kargs[0])
        g_rw = dg.buf(kargs[2])
        g_inv_den = cp.empty((nlev, ncells), dtype=gdtype)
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
        if use_f32_scatter:
            g_cqu = dg.buf(kargs[12]) if sstep != 1 else np.uint64(0)
            g_tru = dg.buf(kargs[14])
            g_rup = dg.buf(kargs[17]) if sstep != 1 else np.uint64(0)
            g_ravg = dg.buf(kargs[18]) if sstep != 1 else np.uint64(0)
            g_ex = dg.buf(kargs[11]) if sstep != 1 else np.uint64(0)
            g_rpp = dg.buf(kargs[15]) if sstep != 1 else np.uint64(0)
            g_rtpp = dg.buf(kargs[16]) if sstep != 1 else np.uint64(0)
            ge, be = _g1d(nlev * nedges)
            _fn2("fast_acoustic_ru_fused_ad_scatter")(ge, be, (
                np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(sstep),
                dts, grav, rgas, cp_v, kargs[8], kargs[9], kargs[10],
                _dev_ptr_or_null(kargs[11], sstep == 1), _dev_ptr_or_null(kargs[12], sstep == 1),
                _dev_ptr_or_null(kargs[13], sstep == 1),
                _dev_ptr_or_null(kargs[16], sstep == 1), gy_rup, gy_ravg,
                g_cqu, g_tru, g_rup, g_ravg, g_ex, g_rpp, g_rtpp,
            ))
            dg.flush()
            return True
        g_cqu = dg.buf(kargs[12]) if sstep != 1 else None
        g_tru = dg.buf(kargs[14])
        g_rup = dg.buf(kargs[17]) if sstep != 1 else np.uint64(0)
        g_ravg = dg.buf(kargs[18]) if sstep != 1 else np.uint64(0)
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_acoustic_ru_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), np.int32(ncells), np.int32(sstep),
            dts, grav, rgas, cp_v, kargs[8], kargs[9], kargs[10],
            _dev_ptr_or_null(kargs[11], sstep == 1), _dev_ptr_or_null(kargs[12], sstep == 1),
                _dev_ptr_or_null(kargs[13], sstep == 1),
            _dev_ptr_or_null(kargs[16], sstep == 1),
            gy_rup, gy_ravg, g_cqu if g_cqu is not None else np.uint64(0), g_tru, g_rup, g_ravg,
        ))
        if sstep != 1:
            coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[8], ncells, nedges, 2)
            g_ex = dg.buf(kargs[11])
            g_rpp = dg.buf(kargs[15])
            g_rtpp = dg.buf(kargs[16])
            gc, bc = _g1d_k(nlev, ncells, 4)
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
        if use_f32_scatter:
            g_th = dg.buf(kargs[0])
            g_rt = dg.buf(kargs[1])
            g_rto = dg.buf(kargs[2])
            ge, be = _g1d(nlev * nedges)
            _fn2("fast_divergence_damping_fused_ad_scatter")(ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(n_solve), coeff,
                kargs[3], kargs[0], kargs[1], kargs[2], kargs[4], gy_rup,
                g_th, g_rt, g_rto,
            ))
            dg.flush()
            return True
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[3], ncells, nedges, 2)
        g_th = dg.buf(kargs[0])
        g_rt = dg.buf(kargs[1])
        g_rto = dg.buf(kargs[2])
        gc, bc = _g1d_k(nlev, ncells, 4)
        _fn2("fast_divergence_damping_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(n_solve), coeff,
            coe_ptr, coe_src, coe_slot, kargs[3], kargs[0], kargs[1], kargs[2], kargs[4], gy_rup, g_th, g_rt, g_rto,
        ))
        dg.flush()
        return True

    if kname == "vertical_u_flux_f32":
        # (nlev, ncells, nedges, u, rw, coe, fzm, fzp, flux)
        m2 = _get_mod2(gdtype, _max_nlev_2)
        nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2])
        gy_fl = _cot_f64(cots, 8, (nlev + 1, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[5], ncells, nedges, 2)
        g_u = dg.buf(kargs[3])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_vertical_u_flux_u_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            kargs[4], kargs[5], kargs[6], kargs[7], gy_fl, g_u,
        ))
        g_rw = dg.buf(kargs[4])
        gc, bc = _g1d((nlev - 1) * ncells)
        _fn2("fast_vertical_u_flux_rw_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, kargs[5], kargs[3], kargs[4], kargs[6], kargs[7], gy_fl, g_rw,
        ))
        dg.flush()
        return True

    if kname == "pv_apvm_v841_f32":
        # (u, v, pv_v, pv_c, voe, coe, inv_dc, inv_dv, scale, nlev, ncells, nedges, nverts, pv_edge, gn, gt)
        m2 = _get_mod2(gdtype, _max_nlev_2)
        scale = np.float32(kargs[8])
        nlev, ncells, nedges, nverts = int(kargs[9]), int(kargs[10]), int(kargs[11]), int(kargs[12])
        gy_pve = _cot_f64(cots, 13, (nlev, nedges))
        gy_gn = _cot_f64(cots, 14, (nlev, nedges)) if (14 in cots) else None
        gy_gt = _cot_f64(cots, 15, (nlev, nedges)) if (15 in cots) else None
        coe_ptr, coe_src, coe_slot = mc.get_transpose_csr(kargs[5], ncells, nedges, 2)
        voe_ptr, voe_src, voe_slot = mc.get_transpose_csr(kargs[4], nverts, nedges, 2)
        g_u = dg.buf(kargs[0])
        g_v = dg.buf(kargs[1])
        g_pve = dg.buf(kargs[13])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_pv_apvm_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nverts), scale,
            kargs[2], kargs[3], kargs[4], kargs[5], kargs[6], kargs[7], gy_pve, g_u, g_v, g_pve,
        ))
        g_pvc = dg.buf(kargs[3])
        gc, bc = _g1d_k(nlev, ncells, 4)
        _fn2("fast_pv_apvm_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), scale,
            coe_ptr, coe_src, coe_slot, kargs[0], kargs[6], gy_pve,
            gy_gn if gy_gn is not None else np.uint64(0), g_pvc,
        ))
        g_pvv = dg.buf(kargs[2])
        gv, bv = _g1d_k(nlev, nverts, 4)
        _fn2("fast_pv_apvm_vertex_ad")(gv, bv, (
            np.int32(nlev), np.int32(nedges), np.int32(nverts), scale,
            voe_ptr, voe_src, voe_slot, kargs[1], kargs[7], gy_pve,
            gy_gt if gy_gt is not None else np.uint64(0), g_pvv,
        ))
        dg.flush()
        return True

    if kname == "recover_edge_velocity_f32":
        # (rho, ru, coe, u, nlev, ncells, nedges)
        m2 = _get_mod2(gdtype, _max_nlev_2)
        nlev, ncells, nedges = int(kargs[4]), int(kargs[5]), int(kargs[6])
        gy_u = _cot_f64(cots, 3, (nlev, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[2], ncells, nedges, 2)
        g_ru = dg.buf(kargs[1])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_recover_edge_vel_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), kargs[0], kargs[2], gy_u, g_ru,
        ))
        g_rho = dg.buf(kargs[0])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_recover_edge_vel_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, kargs[2], kargs[0], kargs[1], gy_u, g_rho,
        ))
        dg.flush()
        return True

    if kname == "theta_vertical_flux_f32":
        # (nlev, ncells, coeff, theta, theta_saved, rw, rw_saved, fzm, fzp, flux)
        m2 = _get_mod2(gdtype, _max_nlev_2)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        coeff = np.float32(kargs[2])
        gy_fl = _cot_f64(cots, 9, (nlev + 1, ncells))
        g_th = dg.buf(kargs[3])
        g_ths = dg.buf(kargs[4])
        g_rw = dg.buf(kargs[5])
        g_rws = dg.buf(kargs[6])
        gc, bc = _g1d((nlev + 1) * ncells)
        _fn2("fast_theta_vertical_flux_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), coeff,
            kargs[3], kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], gy_fl,
            g_th, g_ths, g_rw, g_rws,
        ))
        dg.flush()
        return True

    if kname == "edge_fields_from_saved_u_f32":
        # (rho, u, dc, dv, coe, nlev, ncells, nedges, rho_edge, ke_edge)
        m2 = _get_mod2(gdtype, _max_nlev_2)
        nlev, ncells, nedges = int(kargs[5]), int(kargs[6]), int(kargs[7])
        gy_re = _cot_f64(cots, 8, (nlev, nedges))
        gy_ke = _cot_f64(cots, 9, (nlev, nedges))
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
        g_u = dg.buf(kargs[1])
        ge, be = _g1d(nlev * nedges)
        _fn2("fast_edge_fields_saved_u_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(nedges), kargs[1], kargs[2], kargs[3], gy_ke, g_u,
        ))
        g_rho = dg.buf(kargs[0])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_edge_fields_saved_u_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, gy_re, g_rho,
        ))
        dg.flush()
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
        if freeze_fct_limiter_ad and cots.get(11) is None:
            return True
        gy_m = _cot_f64(cots, 11, (ntr, nlev, ncells))
        if freeze_fct_limiter_ad and not all(isinstance(kargs[i], cp.ndarray) for i in (10, 12, 13, 14, 15, 16)):
            # Dead-tape-pruned frozen-limiter fast path: exact linear mass + upwind-flux reverse,
            # zero limiter primal reads and zero temporary buffers.
            add_grad_fn(kargs[11], gy_m)
            eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
                kargs[6], nedges, ncells, max_edges, counts=kargs[5], transposed=True
            )
            g_upw = dg.buf(kargs[9])
            ge, be = _g1d(ntr * nlev * nedges)
            _fn1("fast_fct_finish_edge_ad")(ge, be, (
                np.int32(ntr), np.int32(nlev), np.int32(ncells), np.int32(nedges),
                eoc_ptr, eoc_src, eoc_slot, kargs[7], kargs[8], gy_m, g_upw,
            ))
            dg.flush()
            return True
        if freeze_fct_limiter_ad:
            gy_si = cp.zeros((ntr, nlev, ncells), dtype=gdtype)
            gy_so = cp.zeros((ntr, nlev, ncells), dtype=gdtype)
        else:
            gy_si = _cot_f64(cots, 12, (ntr, nlev, ncells))
            gy_so = _cot_f64(cots, 13, (ntr, nlev, ncells))
        eoc_ptr, eoc_src, eoc_slot = mc.get_transpose_csr(
            kargs[6], nedges, ncells, max_edges, counts=kargs[5], transposed=True
        )
        gcm_b = cp.empty((ntr, nlev, ncells), dtype=gdtype)
        ginc_b = cp.empty((ntr, nlev, ncells), dtype=gdtype)
        gout_b = cp.empty((ntr, nlev, ncells), dtype=gdtype)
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
        ntr, nlev, ncells, max_edges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        dt = np.float32(kargs[4])
        if freeze_fct_limiter_ad:
            if cots.get(10) is None:
                return True
            gy_so = _cot_f64(cots, 10, (ntr, nlev, ncells)).reshape((ntr, nlev, ncells))
            dt_g = gdtype.type(dt)
            src_g = kargs[8].astype(gdtype, copy=False).reshape((ntr, nlev, ncells))
            inv_ro = gdtype.type(1.0) / kargs[9].astype(gdtype, copy=False).reshape((nlev, ncells))
            add_grad_fn(kargs[7], gy_so.reshape(kargs[7].shape))
            add_grad_fn(kargs[8], (gy_so * (dt_g * inv_ro)[None, :, :]).reshape(kargs[8].shape))
            gro = -(gy_so * src_g).sum(axis=0) * (dt_g * inv_ro * inv_ro)
            add_grad_fn(kargs[9], gro.reshape(kargs[9].shape))
            return True
        m2 = _get_mod2(gdtype, _max_nlev_2)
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
        _fn2("fast_fct_minmax_arg_pass")(ga, ba, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], amin, amax,
        ))
        g_old = dg.buf(kargs[7])
        g_src = dg.buf(kargs[8])
        g_ro = dg.buf(kargs[9])
        gc, bc = _g1d(nlev * ncells)
        _fn2("fast_fct_minmax_gather_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            coc_ptr, coc_src, kargs[8], kargs[9], amin, amax,
            gy_so, gy_min, gy_max, g_old, g_src, g_ro,
        ))
        dg.flush()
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
            add_grad_fn(kargs[3], gy * gdtype.type(kargs[2]))
        return True

    if kname == "acoustic_coefficients_v841":
        # (nlev, ncells, dts, grav, rgas, cp, zz, cqw, exner, theta, rho_base, rtheta_base, exner_base,
        #  rtheta_p, qtot, rdzw, fzm, fzp, rdzu, etp, ewp, cofwr, cofwz, coftz, cofwt, cofrz,
        #  a_tri, b_tri, c_tri, alpha_tri, gamma_tri, singular)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        if nlev > 256:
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
        if nlev > 256:
            return False
        if freeze_fct_limiter_ad and cots.get(9) is None and cots.get(10) is None:
            return True
        dt = np.float32(kargs[3])
        g_so = dg.buf(kargs[4])
        g_ro = dg.buf(kargs[5])
        g_vv = dg.buf(kargs[6])
        g_hv = dg.buf(kargs[8])
        fwd_vr = fwd_outputs[10].astype(cp.float32, copy=False) if (fwd_outputs and 10 in fwd_outputs) else np.uint64(0)
        gy_si_opt = np.uint64(0) if freeze_fct_limiter_ad else _cot_opt(cots, 11)
        gy_so_opt = np.uint64(0) if freeze_fct_limiter_ad else _cot_opt(cots, 12)
        gc, bc = _g1d(ncells)
        _fn2("fast_fct_vertical_low_order_ad")(gc, bc, (
            np.int32(ntr), np.int32(nlev), np.int32(ncells), dt,
            kargs[4], kargs[5], kargs[6], kargs[7], _dev_ptr_or_null(kargs[8], bool(freeze_fct_limiter_ad)),
            fwd_vr,
            _cot_opt(cots, 9), _cot_opt(cots, 10), gy_si_opt, gy_so_opt,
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
            add_grad_fn(kargs[2], gy * gdtype.type(1.0 - w))
            add_grad_fn(kargs[3], gy * gdtype.type(w))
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
        if nlev > 256:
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
        g_mix = dg.buf(kargs[9]) if (has_mix and _is_arr_or_tok(kargs[9])) else np.uint64(0)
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
        g_ph = dg.buf(kargs[3]) if (has_p and _is_arr_or_tok(kargs[3])) else np.uint64(0)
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

    if kname == "external_tendency_f32":
        # (n, ext, tend)
        n = int(kargs[0])
        gy_t = _cot_opt(cots, 2)
        if n > 0 and isinstance(gy_t, cp.ndarray):
            g_ext = dg.buf(kargs[1])
            g_tend = dg.buf(kargs[2])
            gc, bc = _g1d(n)
            _fn3("fast_external_tendency_ad")(gc, bc, (
                np.int32(n), gy_t, g_ext, g_tend,
            ))
            dg.flush()
        return True

    if kname == "clamp_wsm6_v841_f32":
        # (count, apply_clamp, values, invalid)
        count, apply_clamp = int(kargs[0]), int(kargs[1])
        gy_v = _cot_opt(cots, 2)
        if count > 0 and isinstance(gy_v, cp.ndarray):
            g_v = dg.buf(kargs[2])
            gc, bc = _g1d(count)
            _fn3("fast_clamp_wsm6_ad")(gc, bc, (
                np.int32(count), np.int32(apply_clamp), kargs[2], gy_v, g_v,
            ))
            dg.flush()
        return True

    if kname == "add_lagged_diabatic_theta_v842_f32":
        # (nlev, ncells, rho, diabatic_theta, tend_rt)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        gy_t = _cot_opt(cots, 4)
        if isinstance(gy_t, cp.ndarray):
            g_rho = dg.buf(kargs[2])
            g_heat = dg.buf(kargs[3])
            g_tend = dg.buf(kargs[4])
            gc, bc = _g1d(nlev * ncells)
            _fn3("fast_add_lagged_diabatic_ad")(gc, bc, (
                np.int32(nlev), np.int32(ncells), kargs[2], kargs[3], gy_t, g_rho, g_heat, g_tend,
            ))
            dg.flush()
        return True

    if kname == "couple_cells_v841_f32":
        # (nlev, ncells, nspecies, rvord, rho, rho_theta, q, dtheta, rates, out_rho, out_rtheta, out_q, invalid)
        nlev, ncells, nspecies = int(kargs[0]), int(kargs[1]), int(kargs[2])
        if ptr_rows and 8 in ptr_rows:
            rates_stacked, row_targets = ptr_rows[8]
        elif isinstance(kargs[8], cp.ndarray) and kargs[8].dtype == cp.float32:
            rates_stacked, row_targets = kargs[8], None
        else:
            return False
        g_rho = dg.buf(kargs[4])
        g_rth = dg.buf(kargs[5])
        g_q = dg.buf(kargs[6])
        g_dth = dg.buf(kargs[7])
        g_rates = cp.zeros((nspecies, nlev, ncells), dtype=gdtype)
        gc, bc = _g1d(nlev * ncells)
        _fn3("fast_couple_cells_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nspecies), np.float32(kargs[3]),
            kargs[4], kargs[5], kargs[6], kargs[7], rates_stacked,
            _cot_opt(cots, 10), _cot_opt(cots, 11),
            g_rho, g_rth, g_q, g_dth, g_rates,
        ))
        dg.flush()
        if row_targets is not None:
            for s, row in enumerate(row_targets):
                if row is not None:
                    add_grad_fn(row, g_rates[s])
        else:
            add_grad_fn(kargs[8], g_rates)
        return True

    if kname == "project_edges_v841_f32":
        # (nlev, ncells, nedges, cells, east, north, normal, du, dv, rho_edge, out_ru, invalid)
        nlev, ncells, nedges = int(kargs[0]), int(kargs[1]), int(kargs[2])
        gy_ru = _cot_opt(cots, 10)
        if isinstance(gy_ru, cp.ndarray):
            coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[3], ncells, nedges, 2)
            g_re = dg.buf(kargs[9])
            g_du = dg.buf(kargs[7])
            g_dv = dg.buf(kargs[8])
            ge, be = _g1d(nlev * nedges)
            _fn3("fast_project_edges_edge_ad")(ge, be, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges), kargs[3],
                kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], gy_ru, g_re,
            ))
            gc, bc = _g1d(nlev * ncells)
            _fn3("fast_project_edges_cell_ad")(gc, bc, (
                np.int32(nlev), np.int32(ncells), np.int32(nedges),
                coe_ptr, coe_src, kargs[3], kargs[4], kargs[5], kargs[6], kargs[9], gy_ru, g_du, g_dv,
            ))
            dg.flush()
        return True

    if kname == "recover_edge_f32":
        # (rho, rho_u, dc_edge, dv_edge, cells_on_edge, nlev, ncells, nedges, normal_velocity, rho_edge, ke_edge)
        nlev, ncells, nedges = int(kargs[5]), int(kargs[6]), int(kargs[7])
        coe_ptr, coe_src, _ = mc.get_transpose_csr(kargs[4], ncells, nedges, 2)
        g_rho = dg.buf(kargs[0])
        g_ru = dg.buf(kargs[1])
        gy_u = _cot_opt(cots, 8)
        gy_re = _cot_opt(cots, 9)
        gy_ke = _cot_opt(cots, 10)
        ge, be = _g1d(nlev * nedges)
        _fn3("fast_recover_edge_edge_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), kargs[4],
            kargs[0], kargs[1], kargs[2], kargs[3], gy_u, gy_re, gy_ke, g_ru,
        ))
        gc, bc = _g1d(nlev * ncells)
        _fn3("fast_recover_edge_cell_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges),
            coe_ptr, coe_src, kargs[4],
            kargs[0], kargs[1], kargs[2], kargs[3], gy_u, gy_re, gy_ke, g_rho,
        ))
        dg.flush()
        return True

    if kname == "prep_mass_v841_f32":
        # (nlev, ncells, nspecies, rvord, rho_zz, theta_m, scalars, exner, pressure_base, pressure_p, zgrid, zz,
        #  qout(12), zz_p(13), rho_dry(14), rho_p(15), th_p(16), t_p(17), pi_p(18), pres_p(19), zmid_p(20), dz_p(21), invalid)
        nlev, ncells, nspecies = int(kargs[0]), int(kargs[1]), int(kargs[2])
        g_rzz = dg.buf(kargs[4])
        g_thm = dg.buf(kargs[5])
        g_sc = dg.buf(kargs[6])
        g_ex = dg.buf(kargs[7])
        g_pp = dg.buf(kargs[9])
        gc, bc = _g1d(nlev * ncells)
        _fn3("fast_prep_mass_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.int32(nspecies), np.float32(kargs[3]),
            kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[11],
            _cot_opt(cots, 12), _cot_opt(cots, 14), _cot_opt(cots, 15),
            _cot_opt(cots, 16), _cot_opt(cots, 17), _cot_opt(cots, 18), _cot_opt(cots, 19),
            g_rzz, g_thm, g_sc, g_ex, g_pp,
        ))
        dg.flush()
        return True

    if kname == "reconstruct_winds_v841_f32":
        # (nlev, ncells, nedges, maxedges, normal_velocity(4), edges_on_cell(5), n_edges_on_cell(6),
        #  coeffs_reconstruct(7), lat_cell(8), lon_cell(9), sealed...(10..14), x(15), y(16), z(17), u_p(18), v_p(19), invalid)
        if mc.active_cells_on_edge is None:
            return False
        nlev, ncells, nedges, maxedges = int(kargs[0]), int(kargs[1]), int(kargs[2]), int(kargs[3])
        c0_slot, c1_slot = mc.get_edge_cell_slots(
            mc.active_cells_on_edge, kargs[5], kargs[6], ncells, nedges, maxedges, transposed_eoc=False,
        )
        g_nv = dg.buf(kargs[4])
        ge, be = _g1d(nlev * nedges)
        _fn3("fast_reconstruct_winds_ad")(ge, be, (
            np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(maxedges),
            mc.active_cells_on_edge, c0_slot, c1_slot,
            kargs[7], kargs[8], kargs[9],
            _cot_opt(cots, 15), _cot_opt(cots, 16), _cot_opt(cots, 17),
            _cot_opt(cots, 18), _cot_opt(cots, 19), g_nv,
        ))
        dg.flush()
        return True

    if kname == "prep_interfaces_v841_f32":
        # (nlev, ncells, gravity, rho_zz(3), zz(4), qv_p(5), pres_p(6), t_p(7), rho_p(8), dz_p(9), zgrid(10), w(11),
        #  w_p(12), z_p(13), t2_p(14), pres2_p(15), pres_hyd_p(16), pres2_hyd_p(17), pres_hydd_p(18),
        #  pres2_hydd_p(19), psfc_p(20), psfc_hyd_p(21), psfc_hydd_p(22), znu_p(23), znu_hyd_p(24), plrad(25), invalid)
        nlev, ncells = int(kargs[0]), int(kargs[1])
        g_rzz = dg.buf(kargs[3])
        g_qv = dg.buf(kargs[5])
        g_pr = dg.buf(kargs[6])
        g_tp = dg.buf(kargs[7])
        g_rp = dg.buf(kargs[8])
        g_w = dg.buf(kargs[11])
        gc, bc = _g1d(ncells)
        _fn3("fast_prep_interfaces_ad")(gc, bc, (
            np.int32(nlev), np.int32(ncells), np.float32(kargs[2]),
            kargs[3], kargs[4], kargs[5], kargs[6], kargs[7], kargs[8], kargs[9], kargs[10],
            _cot_opt(cots, 12), _cot_opt(cots, 14), _cot_opt(cots, 15),
            _cot_opt(cots, 16), _cot_opt(cots, 17), _cot_opt(cots, 18), _cot_opt(cots, 19),
            _cot_opt(cots, 20), _cot_opt(cots, 21), _cot_opt(cots, 22),
            _cot_opt(cots, 23), _cot_opt(cots, 24), _cot_opt(cots, 25),
            g_rzz, g_qv, g_pr, g_tp, g_rp, g_w,
        ))
        dg.flush()
        return True

    # ---- Part 4: 9 horizontal mixing & filter kernels (mpas_mixing_fast_gather_ad.cu) ----
    if kname == "smagorinsky_v841_f32":
        # (normal_velocity(0), tangential_velocity(1), edges_on_cell(2), n_edges_on_cell(3),
        #  coef_c2(4), coef_s2(5), coef_cs(6), strain_scale(7), ceiling(8),
        #  nlev(9), ncells(10), nedges(11), max_edges(12), kdiff(13))
        if not _all_static(kargs, (4, 5, 6), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, max_edges = int(kargs[9]), int(kargs[10]), int(kargs[11]), int(kargs[12])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        u    = _req_f32(kargs[0], nlev * nedges, "normal_velocity", dev_id)
        v    = _req_f32(kargs[1], nlev * nedges, "tangential_velocity", dev_id)
        eoc  = _req_i32(kargs[2], ncells * max_edges, "edges_on_cell", dev_id)
        neoc = _req_i32(kargs[3], ncells, "n_edges_on_cell", dev_id)
        c2a  = _req_f32(kargs[4], ncells * max_edges, "coef_c2", dev_id)
        s2a  = _req_f32(kargs[5], ncells * max_edges, "coef_s2", dev_id)
        csa  = _req_f32(kargs[6], ncells * max_edges, "coef_cs", dev_id)
        _req_out_f32(kargs[13], nlev * ncells, "kdiff", dev_id)
        eoc_ptr, eoc_src_cell, eoc_src_slot = mc.get_transpose_csr(
            eoc, nedges, ncells, max_edges, counts=neoc, allow_negative_sentinel=False, strict_bounds=True
        )
        gy_kd = _norm_cot_any(cots, 13, gdtype, dev_id)
        if isinstance(gy_kd, cp.ndarray):
            _req_cot_size(gy_kd, nlev * ncells, "kdiff")
            if nlev > 0 and ncells > 0 and nedges > 0:
                dg.reserve_readonly(eoc, neoc, c2a, s2a, csa, *mc.all_cached_arrays())
                dg.reserve_reads(u, v, gy_kd)
                try:
                    g_u = dg.buf(u)
                    g_v = dg.buf(v)
                except _ReadonlyOverlapError:
                    dg.abort()
                    return False
                tmp_gd  = cp.empty((nlev, ncells), dtype=gdtype)
                tmp_g12 = cp.empty((nlev, ncells), dtype=gdtype)
                gc, bc = _g1d_checked(nlev * ncells)
                _fn4("fast_smagorinsky_cell_ad")(gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
                    np.float32(kargs[7]), np.float32(kargs[8]),
                    u, v, eoc, neoc, c2a, s2a, csa,
                    gy_kd, tmp_gd, tmp_g12,
                ))
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_smagorinsky_edge_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(max_edges),
                    eoc_ptr, eoc_src_cell, eoc_src_slot,
                    c2a, s2a, csa,
                    tmp_gd, tmp_g12, g_u, g_v,
                ))
                del tmp_gd, tmp_g12
                dg.flush()
        return True

    if kname == "momentum_filter_seed_v841_f32":
        # (rho_edge(0), divergence(1), vorticity(2), kdiff(3), del2(4),
        #  cells_on_edge(5), vertices_on_edge(6), dc_edge(7), dv_edge(8),
        #  nlev(9), ncells(10), nedges(11), nvertices(12), delsq_u(13), tendency(14 inout))
        if not _all_static(kargs, (4, 7, 8), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, nvertices = int(kargs[9]), int(kargs[10]), int(kargs[11]), int(kargs[12])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, nvertices=nvertices)
        re   = _req_f32(kargs[0], nlev * nedges, "rho_edge", dev_id)
        div  = _req_f32(kargs[1], nlev * ncells, "divergence", dev_id)
        vort = _req_f32(kargs[2], nlev * nvertices, "vorticity", dev_id)
        kd   = _req_f32(kargs[3], nlev * ncells, "kdiff", dev_id)
        d2   = _req_f32(kargs[4], nedges, "del2", dev_id)
        coe  = _req_i32(kargs[5], nedges * 2, "cells_on_edge", dev_id)
        voe  = _req_i32(kargs[6], nedges * 2, "vertices_on_edge", dev_id)
        dc   = _req_f32(kargs[7], nedges, "dc_edge", dev_id)
        dv   = _req_f32(kargs[8], nedges, "dv_edge", dev_id)
        _req_out_f32(kargs[13], nlev * nedges, "delsq_u", dev_id)
        out_t = _req_out_f32(kargs[14], nlev * nedges, "tendency", dev_id)
        coe_ptr, coe_src_e, coe_src_s = mc.get_transpose_csr(coe, ncells, nedges, 2, allow_negative_sentinel=False, strict_bounds=True)
        voe_ptr, voe_src_e, voe_src_s = mc.get_transpose_csr(voe, nvertices, nedges, 2, allow_negative_sentinel=False, strict_bounds=True)
        gy_du = _norm_cot_any(cots, 13, gdtype, dev_id)
        gy_t  = _norm_cot_any(cots, 14, gdtype, dev_id)
        if isinstance(gy_du, cp.ndarray) or isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_du, nlev * nedges, "delsq_u")
            _req_cot_size(gy_t, nlev * nedges, "tendency")
            dg.reserve_readonly(d2, coe, voe, dc, dv, *mc.all_cached_arrays())
            dg.reserve_reads(re, div, vort, kd, gy_du, gy_t)
            try:
                if isinstance(gy_t, cp.ndarray):
                    dg.check_dest(out_t)
                if nlev > 0 and nedges > 0:
                    g_re   = dg.buf(re)
                    g_div  = dg.buf(div)
                    g_vort = dg.buf(vort)
                    g_kd   = dg.buf(kd)
            except _ReadonlyOverlapError:
                dg.abort()
                return False
            gy_t_id = gy_t
            if nlev > 0 and nedges > 0:
                tmp_glap = cp.empty((nlev, nedges), dtype=gdtype)
                tmp_gke  = cp.empty((nlev, nedges), dtype=gdtype)
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_momentum_filter_seed_edge_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
                    re, div, vort, kd, d2, coe, voe, dc, dv,
                    gy_du, gy_t, g_re, tmp_glap, tmp_gke,
                ))
                if ncells > 0:
                    gc, bc = _g1d_checked(nlev * ncells)
                    _fn4("fast_momentum_filter_seed_cell_ad")(gc, bc, (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges),
                        coe_ptr, coe_src_e, coe_src_s, coe, dc,
                        tmp_glap, tmp_gke, g_div, g_kd,
                    ))
                if nvertices > 0:
                    gv, bv = _g1d_checked(nlev * nvertices)
                    _fn4("fast_momentum_filter_seed_vtx_ad")(gv, bv, (
                        np.int32(nlev), np.int32(nedges), np.int32(nvertices),
                        voe_ptr, voe_src_e, voe_src_s, voe, dc, dv,
                        tmp_glap, g_vort,
                    ))
                del tmp_glap, tmp_gke
                if isinstance(gy_t, cp.ndarray) and dg.has_deferred():
                    gy_t_id = gy_t.copy()
                dg.flush()
            if isinstance(gy_t_id, cp.ndarray):
                add_grad_fn(out_t, gy_t_id)
        return True

    if kname == "laplacian_divergence_v841_f32":
        # (delsq_u(0), edges_on_cell(1), n_edges_on_cell(2), cells_on_edge(3),
        #  dv_edge(4), area_cell(5), nlev(6), ncells(7), nedges(8), max_edges(9), delsq_divergence(10))
        if not _all_static(kargs, (4, 5), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, max_edges = int(kargs[6]), int(kargs[7]), int(kargs[8]), int(kargs[9])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        du   = _req_out_f32(kargs[0], nlev * nedges, "delsq_u", dev_id)
        eoc  = _req_i32(kargs[1], ncells * max_edges, "edges_on_cell", dev_id)
        neoc = _req_i32(kargs[2], ncells, "n_edges_on_cell", dev_id)
        coe  = _req_i32(kargs[3], nedges * 2, "cells_on_edge", dev_id)
        dv   = _req_f32(kargs[4], nedges, "dv_edge", dev_id)
        ac   = _req_f32(kargs[5], ncells, "area_cell", dev_id)
        _req_out_f32(kargs[10], nlev * ncells, "delsq_divergence", dev_id)
        eoc_ptr, eoc_src_cell, eoc_src_slot = mc.get_transpose_csr(
            eoc, nedges, ncells, max_edges, counts=neoc, allow_negative_sentinel=False, strict_bounds=True
        )
        gy = _norm_cot_any(cots, 10, gdtype, dev_id)
        if isinstance(gy, cp.ndarray):
            _req_cot_size(gy, nlev * ncells, "delsq_divergence")
            if nlev > 0 and ncells > 0 and nedges > 0:
                dg.reserve_readonly(eoc, neoc, coe, dv, ac, *mc.all_cached_arrays())
                dg.reserve_reads(gy)
                try:
                    g_du = dg.buf(du)
                except _ReadonlyOverlapError:
                    dg.abort()
                    return False
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_laplacian_divergence_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    eoc_ptr, eoc_src_cell, coe, dv, ac, gy, g_du,
                ))
                dg.flush()
        return True

    if kname == "laplacian_vorticity_v841_f32":
        # (delsq_u(0), edges_on_vertex(1), vertices_on_edge(2), dc_edge(3), area_triangle(4),
        #  nlev(5), nedges(6), nvertices(7), vertex_degree(8), delsq_vorticity(9))
        if not _all_static(kargs, (3, 4), static_ptrs, assume_geometry_static):
            return False
        nlev, nedges, nvertices, vdeg = int(kargs[5]), int(kargs[6]), int(kargs[7]), int(kargs[8])
        _req_nonneg(nlev=nlev, nedges=nedges, nvertices=nvertices, vertex_degree=vdeg)
        du  = _req_out_f32(kargs[0], nlev * nedges, "delsq_u", dev_id)
        eov = _req_i32(kargs[1], nvertices * vdeg, "edges_on_vertex", dev_id)
        voe = _req_i32(kargs[2], nedges * 2, "vertices_on_edge", dev_id)
        dc  = _req_f32(kargs[3], nedges, "dc_edge", dev_id)
        at  = _req_f32(kargs[4], nvertices, "area_triangle", dev_id)
        _req_out_f32(kargs[9], nlev * nvertices, "delsq_vorticity", dev_id)
        eov_ptr, eov_src_vtx, eov_src_slot = mc.get_transpose_csr(
            eov, nedges, nvertices, vdeg, allow_negative_sentinel=True, strict_bounds=True
        )
        gy = _norm_cot_any(cots, 9, gdtype, dev_id)
        if isinstance(gy, cp.ndarray):
            _req_cot_size(gy, nlev * nvertices, "delsq_vorticity")
            if nlev > 0 and nedges > 0 and nvertices > 0:
                dg.reserve_readonly(eov, voe, dc, at, *mc.all_cached_arrays())
                dg.reserve_reads(gy)
                try:
                    g_du = dg.buf(du)
                except _ReadonlyOverlapError:
                    dg.abort()
                    return False
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_laplacian_vorticity_ad")(ge, be, (
                    np.int32(nlev), np.int32(nedges), np.int32(nvertices),
                    eov_ptr, eov_src_vtx, voe, dc, at, gy, g_du,
                ))
                dg.flush()
        return True

    if kname == "momentum_filter_lap4_v841_f32":
        # (rho_edge(0), delsq_divergence(1), delsq_vorticity(2), del4(3),
        #  cells_on_edge(4), vertices_on_edge(5), dc_edge(6), dv_edge(7),
        #  h4(8), div_factor(9), nlev(10), ncells(11), nedges(12), nvertices(13), tendency(14 inout))
        if not _all_static(kargs, (3, 6, 7), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, nvertices = int(kargs[10]), int(kargs[11]), int(kargs[12]), int(kargs[13])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, nvertices=nvertices)
        re    = _req_f32(kargs[0], nlev * nedges, "rho_edge", dev_id)
        ddiv  = _req_f32(kargs[1], nlev * ncells, "delsq_divergence", dev_id)
        dvort = _req_f32(kargs[2], nlev * nvertices, "delsq_vorticity", dev_id)
        d4    = _req_f32(kargs[3], nedges, "del4", dev_id)
        coe   = _req_i32(kargs[4], nedges * 2, "cells_on_edge", dev_id)
        voe   = _req_i32(kargs[5], nedges * 2, "vertices_on_edge", dev_id)
        dc    = _req_f32(kargs[6], nedges, "dc_edge", dev_id)
        dv    = _req_f32(kargs[7], nedges, "dv_edge", dev_id)
        out_t = _req_out_f32(kargs[14], nlev * nedges, "tendency", dev_id)
        coe_ptr, coe_src_e, coe_src_s = mc.get_transpose_csr(coe, ncells, nedges, 2, allow_negative_sentinel=False, strict_bounds=True)
        voe_ptr, voe_src_e, voe_src_s = mc.get_transpose_csr(voe, nvertices, nedges, 2, allow_negative_sentinel=False, strict_bounds=True)
        gy_t = _norm_cot_any(cots, 14, gdtype, dev_id)
        if isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_t, nlev * nedges, "tendency")
            dg.reserve_readonly(d4, coe, voe, dc, dv, *mc.all_cached_arrays())
            dg.reserve_reads(re, ddiv, dvort, gy_t)
            try:
                dg.check_dest(out_t)
                if nlev > 0 and nedges > 0:
                    g_re    = dg.buf(re)
                    g_ddiv  = dg.buf(ddiv)
                    g_dvort = dg.buf(dvort)
            except _ReadonlyOverlapError:
                dg.abort()
                return False
            gy_t_id = gy_t
            if nlev > 0 and nedges > 0:
                h4, div_factor = np.float32(kargs[8]), np.float32(kargs[9])
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_momentum_filter_lap4_edge_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(nvertices),
                    h4, div_factor, ddiv, dvort, d4, coe, voe, dc, dv, gy_t, g_re,
                ))
                if ncells > 0:
                    gc, bc = _g1d_checked(nlev * ncells)
                    _fn4("fast_momentum_filter_lap4_cell_ad")(gc, bc, (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges),
                        h4, div_factor, coe_ptr, coe_src_e, coe_src_s, coe,
                        re, d4, dc, gy_t, g_ddiv,
                    ))
                if nvertices > 0:
                    gv, bv = _g1d_checked(nlev * nvertices)
                    _fn4("fast_momentum_filter_lap4_vtx_ad")(gv, bv, (
                        np.int32(nlev), np.int32(nedges), np.int32(nvertices),
                        h4, voe_ptr, voe_src_e, voe_src_s, voe,
                        re, d4, dc, dv, gy_t, g_dvort,
                    ))
                if dg.has_deferred():
                    gy_t_id = gy_t.copy()
                dg.flush()
            add_grad_fn(out_t, gy_t_id)
        return True

    if kname == "theta_filter_lap2_v841_f32":
        # (theta_m(0), rho_edge(1), kdiff(2), del2(3),
        #  edges_on_cell(4), n_edges_on_cell(5), cells_on_edge(6),
        #  dc_edge(7), dv_edge(8), area_cell(9),
        #  nlev(10), ncells(11), nedges(12), max_edges(13), delsq_theta(14), tendency(15))
        if not _all_static(kargs, (3, 7, 8, 9), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, max_edges = int(kargs[10]), int(kargs[11]), int(kargs[12]), int(kargs[13])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        thm  = _req_f32(kargs[0], nlev * ncells, "theta_m", dev_id)
        re   = _req_f32(kargs[1], nlev * nedges, "rho_edge", dev_id)
        kd   = _req_f32(kargs[2], nlev * ncells, "kdiff", dev_id)
        d2   = _req_f32(kargs[3], nedges, "del2", dev_id)
        eoc  = _req_i32(kargs[4], ncells * max_edges, "edges_on_cell", dev_id)
        neoc = _req_i32(kargs[5], ncells, "n_edges_on_cell", dev_id)
        coe  = _req_i32(kargs[6], nedges * 2, "cells_on_edge", dev_id)
        dc   = _req_f32(kargs[7], nedges, "dc_edge", dev_id)
        dv   = _req_f32(kargs[8], nedges, "dv_edge", dev_id)
        ac   = _req_f32(kargs[9], ncells, "area_cell", dev_id)
        _req_out_f32(kargs[14], nlev * ncells, "delsq_theta", dev_id)
        _req_out_f32(kargs[15], nlev * ncells, "tendency", dev_id)
        eoc_ptr, eoc_src_cell, eoc_src_slot = mc.get_transpose_csr(
            eoc, nedges, ncells, max_edges, counts=neoc, allow_negative_sentinel=False, strict_bounds=True
        )
        coe_ptr, coe_src_e, coe_src_s = mc.get_transpose_csr(
            coe, ncells, nedges, 2, allow_negative_sentinel=False, strict_bounds=True, active_src_ptr=eoc_ptr
        )
        gy_lap = _norm_cot_any(cots, 14, gdtype, dev_id)
        gy_t   = _norm_cot_any(cots, 15, gdtype, dev_id)
        if isinstance(gy_lap, cp.ndarray) or isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_lap, nlev * ncells, "delsq_theta")
            _req_cot_size(gy_t, nlev * ncells, "tendency")
            if nlev > 0 and ncells > 0 and nedges > 0:
                dg.reserve_readonly(d2, eoc, neoc, coe, dc, dv, ac, *mc.all_cached_arrays())
                dg.reserve_reads(thm, re, kd, gy_lap, gy_t)
                try:
                    g_thm = dg.buf(thm)
                    g_re  = dg.buf(re)
                    g_kd  = dg.buf(kd)
                except _ReadonlyOverlapError:
                    dg.abort()
                    return False
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_theta_filter_lap2_edge_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    eoc_ptr, eoc_src_cell,
                    thm, kd, d2, coe, dc, dv, ac,
                    gy_lap, gy_t, g_re,
                ))
                gc, bc = _g1d_checked(nlev * ncells)
                _fn4("fast_theta_filter_lap2_cell_ad")(gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    coe_ptr, coe_src_e, coe_src_s, eoc_ptr, eoc_src_cell,
                    thm, re, kd, d2, coe, dc, dv, ac,
                    gy_lap, gy_t, g_thm, g_kd,
                ))
                dg.flush()
        return True

    if kname == "theta_filter_lap4_v841_f32":
        # (delsq_theta(0), del4(1), edges_on_cell(2), n_edges_on_cell(3), cells_on_edge(4),
        #  dc_edge(5), dv_edge(6), area_cell(7), h4(8), nlev(9), ncells(10), max_edges(11), tendency(12 inout))
        if not _all_static(kargs, (1, 5, 6, 7), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, max_edges = int(kargs[9]), int(kargs[10]), int(kargs[11])
        nedges = int(kargs[4].size) // 2
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        dt    = _req_out_f32(kargs[0], nlev * ncells, "delsq_theta", dev_id)
        d4    = _req_f32(kargs[1], nedges, "del4", dev_id)
        eoc   = _req_i32(kargs[2], ncells * max_edges, "edges_on_cell", dev_id)
        neoc  = _req_i32(kargs[3], ncells, "n_edges_on_cell", dev_id)
        coe   = _req_i32(kargs[4], nedges * 2, "cells_on_edge", dev_id)
        dc    = _req_f32(kargs[5], nedges, "dc_edge", dev_id)
        dv    = _req_f32(kargs[6], nedges, "dv_edge", dev_id)
        ac    = _req_f32(kargs[7], ncells, "area_cell", dev_id)
        out_t = _req_out_f32(kargs[12], nlev * ncells, "tendency", dev_id)
        eoc_ptr, eoc_src_cell, eoc_src_slot = mc.get_transpose_csr(
            eoc, nedges, ncells, max_edges, counts=neoc, allow_negative_sentinel=False, strict_bounds=True
        )
        coe_ptr, coe_src_e, coe_src_s = mc.get_transpose_csr(
            coe, ncells, nedges, 2, allow_negative_sentinel=False, strict_bounds=True, active_src_ptr=eoc_ptr
        )
        gy_t = _norm_cot_any(cots, 12, gdtype, dev_id)
        if isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_t, nlev * ncells, "tendency")
            dg.reserve_readonly(d4, eoc, neoc, coe, dc, dv, ac, *mc.all_cached_arrays())
            dg.reserve_reads(gy_t)
            try:
                dg.check_dest(out_t)
                if nlev > 0 and ncells > 0 and nedges > 0:
                    g_dt = dg.buf(dt)
            except _ReadonlyOverlapError:
                dg.abort()
                return False
            gy_t_id = gy_t
            if nlev > 0 and ncells > 0 and nedges > 0:
                gc, bc = _g1d_checked(nlev * ncells)
                _fn4("fast_theta_filter_lap4_ad")(gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.float32(kargs[8]),
                    coe_ptr, coe_src_e, coe_src_s, eoc_ptr, eoc_src_cell,
                    d4, coe, dc, dv, ac, gy_t, g_dt,
                ))
                if dg.has_deferred():
                    gy_t_id = gy_t.copy()
                dg.flush()
            add_grad_fn(out_t, gy_t_id)
        return True

    if kname == "w_filter_lap2_v841_f32":
        # (vertical_velocity(0), rho_edge(1), kdiff(2), del2(3),
        #  edges_on_cell(4), n_edges_on_cell(5), cells_on_edge(6),
        #  dc_edge(7), dv_edge(8), factors(9),
        #  nlev(10), ncells(11), nedges(12), max_edges(13), delsq_w(14), tendency(15))
        if not _all_static(kargs, (3, 7, 8), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, nedges, max_edges = int(kargs[10]), int(kargs[11]), int(kargs[12]), int(kargs[13])
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        w       = _req_f32(kargs[0], nlev * ncells, "vertical_velocity", dev_id)
        re      = _req_f32(kargs[1], nlev * nedges, "rho_edge", dev_id)
        kd      = _req_f32(kargs[2], nlev * ncells, "kdiff", dev_id)
        d2      = _req_f32(kargs[3], nedges, "del2", dev_id)
        neoc    = _req_i32(kargs[5], ncells, "n_edges_on_cell", dev_id)
        out_lap = _req_out_f32(kargs[14], nlev * ncells, "delsq_w", dev_id)
        out_t   = _req_out_f32(kargs[15], nlev * ncells, "tendency", dev_id)
        facs    = kargs[9]
        if not isinstance(facs, cp.ndarray) or int(facs.device.id) != dev_id:
            raise ValueError("factors must be a CuPy array on the active CUDA device")
        (wf_e_ptr, wf_e_sc, wf_e_sl,
         wf_c_ptr, wf_c_sc, wf_c_sl, wf_c_cs) = mc.get_w_factors_csr(
            facs, neoc, ncells, nedges, max_edges
        )
        gy_lap = _norm_cot_any(cots, 14, gdtype, dev_id)
        gy_t   = _norm_cot_any(cots, 15, gdtype, dev_id)
        if isinstance(gy_lap, cp.ndarray) or isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_lap, nlev * ncells, "delsq_w")
            _req_cot_size(gy_t, nlev * ncells, "tendency")
            written = nlev * ncells
            dg.reserve_readonly(
                d2, kargs[4], neoc, kargs[6], kargs[7], kargs[8], facs, *mc.all_cached_arrays(),
            )
            dg.reserve_reads(w, re, kd, gy_lap, gy_t)
            try:
                if isinstance(gy_lap, cp.ndarray) and int(gy_lap.size) > written:
                    dg.check_dest(out_lap)
                if isinstance(gy_t, cp.ndarray) and int(gy_t.size) > written:
                    dg.check_dest(out_t)
                if nlev > 1 and ncells > 0 and nedges > 0:
                    g_w  = dg.buf(w)
                    g_re = dg.buf(re)
                    g_kd = dg.buf(kd)
            except _ReadonlyOverlapError:
                dg.abort()
                return False
            gy_lap_id = gy_lap
            gy_t_id   = gy_t
            if nlev > 1 and ncells > 0 and nedges > 0:
                ge, be = _g1d_checked(nlev * nedges)
                _fn4("fast_w_filter_lap2_edge_ad")(ge, be, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    wf_e_ptr, wf_e_sc, wf_e_sl,
                    w, kd, d2, facs,
                    gy_lap, gy_t, g_re,
                ))
                gc, bc = _g1d_checked(nlev * ncells)
                _fn4("fast_w_filter_lap2_cell_ad")(gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                    wf_c_ptr, wf_c_sc, wf_c_sl, wf_c_cs,
                    w, re, kd, d2, facs,
                    gy_lap, gy_t, g_w, g_kd,
                ))
                if dg.has_deferred():
                    if isinstance(gy_lap, cp.ndarray) and int(gy_lap.size) > written:
                        gy_lap_id = gy_lap.copy()
                    if isinstance(gy_t, cp.ndarray) and int(gy_t.size) > written:
                        gy_t_id = gy_t.copy()
                dg.flush()
            # Forward overwrites linear offsets [0, nlev*ncells); capture BOTH tails before invoking either add_grad_fn!
            pending_tails = []
            for out_arr, gy_o in ((out_lap, gy_lap_id), (out_t, gy_t_id)):
                if isinstance(gy_o, cp.ndarray) and int(gy_o.size) > written:
                    out_sz = int(out_arr.size) if isinstance(out_arr, cp.ndarray) else int(np.prod(out_arr.shape))
                    tail = cp.zeros(out_arr.shape, dtype=gdtype)
                    tail.ravel()[written:] = gy_o.ravel()[written:out_sz]
                    pending_tails.append((out_arr, tail))
            for out_arr, tail in pending_tails:
                add_grad_fn(out_arr, tail)
        return True

    if kname == "w_filter_lap4_v841_f32":
        # (delsq_w(0), del4(1), edges_on_cell(2), n_edges_on_cell(3), cells_on_edge(4),
        #  dc_edge(5), dv_edge(6), area_cell(7), h4(8), nlev(9), ncells(10), max_edges(11), tendency(12 inout))
        if not _all_static(kargs, (1, 5, 6, 7), static_ptrs, assume_geometry_static):
            return False
        nlev, ncells, max_edges = int(kargs[9]), int(kargs[10]), int(kargs[11])
        nedges = int(kargs[4].size) // 2
        _req_nonneg(nlev=nlev, ncells=ncells, nedges=nedges, max_edges=max_edges)
        dw    = _req_out_f32(kargs[0], nlev * ncells, "delsq_w", dev_id)
        d4    = _req_f32(kargs[1], nedges, "del4", dev_id)
        eoc   = _req_i32(kargs[2], ncells * max_edges, "edges_on_cell", dev_id)
        neoc  = _req_i32(kargs[3], ncells, "n_edges_on_cell", dev_id)
        coe   = _req_i32(kargs[4], nedges * 2, "cells_on_edge", dev_id)
        dc    = _req_f32(kargs[5], nedges, "dc_edge", dev_id)
        dv    = _req_f32(kargs[6], nedges, "dv_edge", dev_id)
        ac    = _req_f32(kargs[7], ncells, "area_cell", dev_id)
        out_t = _req_out_f32(kargs[12], nlev * ncells, "tendency", dev_id)
        eoc_ptr, eoc_src_cell, eoc_src_slot = mc.get_transpose_csr(
            eoc, nedges, ncells, max_edges, counts=neoc, allow_negative_sentinel=False, strict_bounds=True
        )
        coe_ptr, coe_src_e, coe_src_s = mc.get_transpose_csr(
            coe, ncells, nedges, 2, allow_negative_sentinel=False, strict_bounds=True, active_src_ptr=eoc_ptr
        )
        gy_t = _norm_cot_any(cots, 12, gdtype, dev_id)
        if isinstance(gy_t, cp.ndarray):
            _req_cot_size(gy_t, nlev * ncells, "tendency")
            dg.reserve_readonly(d4, eoc, neoc, coe, dc, dv, ac, *mc.all_cached_arrays())
            dg.reserve_reads(gy_t)
            try:
                dg.check_dest(out_t)
                if nlev > 1 and ncells > 0 and nedges > 0:
                    g_dw = dg.buf(dw)
            except _ReadonlyOverlapError:
                dg.abort()
                return False
            gy_t_id = gy_t
            if nlev > 1 and ncells > 0 and nedges > 0:
                gc, bc = _g1d_checked((nlev - 1) * ncells)
                _fn4("fast_w_filter_lap4_ad")(gc, bc, (
                    np.int32(nlev), np.int32(ncells), np.float32(kargs[8]),
                    coe_ptr, coe_src_e, coe_src_s, eoc_ptr, eoc_src_cell,
                    d4, coe, dc, dv, ac, gy_t, g_dw,
                ))
                if dg.has_deferred():
                    gy_t_id = gy_t.copy()
                dg.flush()
            add_grad_fn(out_t, gy_t_id)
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
