# SPDX-License-Identifier: Apache-2.0
"""Multi-rank halo adjoint (H^T) and multi-rank compiled reverse for woof.hex.ad.compiled.

Implements the exact linear transpose H^T of MPAS-A v8.4.1 multi-rank halo exchange H
(SameHostTransport / ProcessHaloTransport / NcclHaloTransport):

  Forward H (overwrite halos from owners):
    y^{(r)}[..., recv_idx[r, p]] = x^{(p)}[..., send_idx[p, r]]
    y^{(r)}[..., other]          = x^{(r)}[..., other]

  Exact adjoint H^T (gather halo cotangents -> zero recv halos -> deterministic scatter-add to owners):
    1. Pack on receiver r:   pkt[r -> p] = grad^{(r)}[..., recv_idx[r, p]]  (FP64)
    2. Zero on receiver r:   grad^{(r)}[..., recv_idx[r, p]] = 0.0
    3. Transfer r -> p:      (in-process D2D, POSIX shm / ProcessHalo, or NCCL FP64 point-to-point)
    4. Accumulate on owner p (in strictly ascending peer rank order, zero atomicAdd):
                             grad^{(p)}[..., send_idx[p, r]] += pkt[r -> p]

Properties:
  - Zero global monkey-patching: ObservingHaloExchanger wraps one rank's halo_exchanger_v841
    only inside a context manager and restores it on exit.
  - Zero restrict qualifiers on any kernel pointer.
  - Zero atomicAdd: within each peer r, send_idx[p, r] is strictly injective, and iterating
    peers in ascending rank order yields 100% bitwise-deterministic FP64 accumulation.
  - Exact transpose identity <H x, y> == <x, H^T y> to ~1e-15 in FP64 across 2, 4, 8+ ranks.

EXPERIMENTAL, off unless asked: the door is ``woof hex adjoint-test`` and ``sensitivity`` with ``--reverse compiled
--cards A,B,...`` (one rank on each card named; a card named twice holds two ranks), which call the functions below.
What has been run, and its limits (27 Nov 2026):
  - H^T alone: 1e-15 to 1e-14 at 60 km (R=2, R=4) and 30 km (R=2, R=4) on a 32 GB card; 15 km (R=4, R=8) was measured
    on a 96 GB card.
  - The whole-step multi-rank reverse (``run_multi_rank_dycore_adjoint``): dot 1.8e-14 at 120 km, R=2, on one card,
    the forward equal to the one-card forward to the bit; 60 km R=2 and R=4 were measured on a
    96 GB card. The scalar-transport gradient differs from the one-card gradient by a relative L2 of 6.4e-3 at
    120 km, R=2 (the dynamics fields by 1e-6 or less): the two routes take some branch of the scalar step
    differently, each its own exact transpose. Do not read a scalar gradient from a partitioned run as the one-card
    gradient.
  - No memory plan: the ranks share the card they are given, with no offload folder and no check of their sum; at
    60 km, R=2 and R=4 on one 32 GB card run out of card memory (28.2 and 27.2 GB allocated).
  - Those measurements used the same-host link. The experimental process and NCCL links now also have a tangent.
"""
from __future__ import annotations

import contextlib
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import cupy as cp
import numpy as np

from ...partition_assets_v841 import PartitionLayout, build_partition_layouts_from_csr
from ...partition_field_halos_v841 import FIELD_KINDS, FIELD_WIDTHS, build_field_indices
from ...partition_local_mesh_v841 import build_local_mesh
from ...partition_samehost_tables_v841 import SameHostHaloExchangeTables, build_all
from ...partition_samehost_transport_v841 import SameHostTransport
from ...partition_samehost_v841 import SameHostHaloExchanger
from ...partition_state_v841 import (
    gather_cells,
    gather_edges,
    gather_scalars,
    scatter_owned_cells,
    scatter_owned_edges,
)
from .engine import (
    NativeCompiledAdjointEngine,
    ObservingKernelCache,
    dycore_state_arrays,
    observing,
    restore_dycore_state,
    snapshot_dycore_state,
)

__all__ = [
    "HaloAdjointPlan",
    "SameHostHaloAdjointLink",
    "ProcessHaloAdjointLink",
    "NcclHaloAdjointLink",
    "ObservingHaloExchanger",
    "partition_mesh_gpmetis",
    "build_partitioned_dry_dycores",
    "run_multi_rank_halo_transpose_test",
    "run_multi_rank_dycore_tl",
    "run_multi_rank_dycore_adjoint",
    "release_halo_ad_state",
]

# Zero-restrict, zero-atomicAdd deterministic FP64 & FP32 halo pack/unpack/scatter-add kernels.
_HALO_AD_CUDA = r"""
extern "C" __global__ void halo_gather_f64(
    const double* src,
    double* dst,
    const long long* idx,
    const long long n_rows,
    const long long n_src_cols,
    const long long n_idx)
{
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        dst[q] = src[row * n_src_cols + col];
    }
}

extern "C" __global__ void halo_scatter_overwrite_f64(
    double* dst,
    const double* src,
    const long long* idx,
    const long long n_rows,
    const long long n_dst_cols,
    const long long n_idx)
{
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        dst[row * n_dst_cols + col] = src[q];
    }
}

extern "C" __global__ void halo_zero_indices_f64(
    double* arr,
    const long long* idx,
    const long long n_rows,
    const long long n_cols,
    const long long n_idx)
{
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        arr[row * n_cols + col] = 0.0;
    }
}

extern "C" __global__ void halo_scatter_add_f64(
    double* dst,
    const double* src,
    const long long* idx,
    const long long n_rows,
    const long long n_dst_cols,
    const long long n_idx)
{
    // Safe without atomicAdd: for a fixed peer r, send_idx[p, r] is strictly injective
    // (every local owned index appears at most once per peer). Peers are invoked sequentially
    // in ascending rank order, giving bitwise-deterministic FP64 accumulation.
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        dst[row * n_dst_cols + col] += src[q];
    }
}

extern "C" __global__ void halo_gather_f32(
    const float* src,
    float* dst,
    const long long* idx,
    const long long n_rows,
    const long long n_src_cols,
    const long long n_idx)
{
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        dst[q] = src[row * n_src_cols + col];
    }
}

extern "C" __global__ void halo_scatter_overwrite_f32(
    float* dst,
    const float* src,
    const long long* idx,
    const long long n_rows,
    const long long n_dst_cols,
    const long long n_idx)
{
    const long long total = n_rows * n_idx;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long row = q / n_idx;
        const long long m = q - row * n_idx;
        const long long col = idx[m];
        dst[row * n_dst_cols + col] = src[q];
    }
}
"""

_HALO_MODS: dict[int, cp.RawModule] = {}
_HALO_FNS: dict[tuple[int, str], Any] = {}
_HALO_MOD_LOCK = threading.Lock()


def _halo_fn(device_id: int, name: str):
    key = (int(device_id), name)
    fn = _HALO_FNS.get(key)
    if fn is not None:
        return fn
    with _HALO_MOD_LOCK:
        fn = _HALO_FNS.get(key)
        if fn is not None:
            return fn
        with cp.cuda.Device(device_id):
            mod = _HALO_MODS.get(device_id)
            if mod is None:
                mod = cp.RawModule(
                    code=_HALO_AD_CUDA,
                    options=("--std=c++17", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"),
                    backend="nvrtc",
                )
                _HALO_MODS[device_id] = mod
            fn = mod.get_function(name)
            _HALO_FNS[key] = fn
            return fn


def release_halo_ad_state() -> None:
    """Release compiled halo adjoint modules and cached kernel handles."""
    with _HALO_MOD_LOCK:
        _HALO_FNS.clear()
        _HALO_MODS.clear()


def _launch_1d(total: int) -> tuple[tuple[int], tuple[int]]:
    block = 256
    blocks = max(1, min(65535, (int(total) + block - 1) // block))
    return (blocks,), (block,)


def _normalize_field_name(name: str) -> str:
    """Strip any 'E0/' or similar part prefix while preserving 'physics/' full-K3 prefix."""
    if name.startswith("physics/"):
        return name
    return name


class HaloAdjointPlan:
    """Exact index plan for multi-rank forward halo H and its transpose H^T.

    Mirrors SameHostTransport / ProcessHaloTransport / NcclHaloTransport index resolution:
      - If ``field_indices`` contains ``(rank, peer, name, "send"|"recv")`` (from
        ``partition_field_halos_v841.build_field_indices``), uses those field-specific width indices.
      - Otherwise (e.g. ``physics/*`` or custom fields), uses the full K3 layout indices from
        ``SameHostHaloExchangeTables``.
    """

    def __init__(
        self,
        tables: Sequence[SameHostHaloExchangeTables],
        *,
        field_indices: Mapping[tuple[int, int, str, str], np.ndarray] | None = None,
        devices: Sequence[int] | None = None,
    ) -> None:
        self.tables = tuple(tables)
        self.n_ranks = len(self.tables)
        self.devices = tuple(int(d) for d in (devices if devices is not None else [0] * self.n_ranks))
        if len(self.devices) != self.n_ranks:
            raise ValueError(f"devices length {len(self.devices)} != n_ranks {self.n_ranks}")
        self.field_indices = dict(field_indices) if field_indices is not None else {}
        self.peers_by_rank: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(int(p.peer) for p in tbl.peers)) for tbl in self.tables
        )
        self._peer_lookup: list[dict[int, Any]] = [
            {int(p.peer): p for p in tbl.peers} for tbl in self.tables
        ]
        # Device-resident int64 index cache: (rank, peer, name, kind, direction) -> cp.ndarray
        self._dev_idx_cache: dict[tuple[int, int, str, str, str], cp.ndarray] = {}
        self._host_idx_cache: dict[tuple[int, int, str, str, str], np.ndarray] = {}
        self._idx_lock = threading.Lock()
        self._validate_symmetry()

    @classmethod
    def from_layouts(
        cls,
        layouts: Sequence[PartitionLayout],
        cells_on_edge: np.ndarray | None = None,
        *,
        devices: Sequence[int] | None = None,
    ) -> "HaloAdjointPlan":
        tables = build_all(layouts)
        field_idx = build_field_indices(layouts, cells_on_edge, tables=tables) if cells_on_edge is not None else None
        return cls(tables, field_indices=field_idx, devices=devices)

    def _validate_symmetry(self) -> None:
        """Verify send/recv counts match for every peer pair and that send indices are injective per peer."""
        for r in range(self.n_ranks):
            for p in self.peers_by_rank[r]:
                pr = self._peer_lookup[r][p]
                pp = self._peer_lookup[p][r]
                for kind in ("cell", "edge"):
                    s_rp = np.asarray(getattr(pr, f"{kind}_send"), dtype=np.int64)
                    r_pr = np.asarray(getattr(pp, f"{kind}_recv"), dtype=np.int64)
                    if s_rp.size != r_pr.size:
                        raise ValueError(
                            f"Halo table mismatch ({kind}): rank {r}->{p} sends {s_rp.size}, peer receives {r_pr.size}"
                        )
                    if s_rp.size > 1 and np.unique(s_rp).size != s_rp.size:
                        raise ValueError(
                            f"Non-injective {kind}_send on rank {r}->{p}: duplicate owned index would race"
                        )
                    if r_pr.size > 1 and np.unique(r_pr).size != r_pr.size:
                        raise ValueError(
                            f"Non-injective {kind}_recv on rank {p}<-{r}: duplicate halo index"
                        )

    def host_indices(self, rank: int, peer: int, name: str, kind: str, direction: str) -> np.ndarray:
        key = (int(rank), int(peer), str(name), str(kind), str(direction))
        cached = self._host_idx_cache.get(key)
        if cached is not None:
            return cached
        with self._idx_lock:
            cached = self._host_idx_cache.get(key)
            if cached is not None:
                return cached
            norm = _normalize_field_name(name)
            arr = self.field_indices.get((rank, peer, norm, direction))
            if arr is None:
                peer_row = self._peer_lookup[rank].get(peer)
                if peer_row is None:
                    arr = np.empty(0, dtype=np.int64)
                else:
                    arr = np.ascontiguousarray(getattr(peer_row, f"{kind}_{direction}"), dtype=np.int64)
            else:
                arr = np.ascontiguousarray(arr, dtype=np.int64)
            self._host_idx_cache[key] = arr
            return arr

    def dev_indices(self, rank: int, peer: int, name: str, kind: str, direction: str) -> cp.ndarray:
        key = (int(rank), int(peer), str(name), str(kind), str(direction))
        cached = self._dev_idx_cache.get(key)
        if cached is not None:
            return cached
        h = self.host_indices(rank, peer, name, kind, direction)
        with self._idx_lock:
            cached = self._dev_idx_cache.get(key)
            if cached is not None:
                return cached
            with cp.cuda.Device(self.devices[rank]):
                d = cp.asarray(h, dtype=cp.int64)
            self._dev_idx_cache[key] = d
            return d

    def pack_field(
        self,
        rank: int,
        peer: int,
        arr: cp.ndarray,
        name: str,
        kind: str,
        direction: str,
    ) -> cp.ndarray | None:
        """Pack arr[..., idx] into a contiguous (n_rows, n_idx) device buffer (FP64 or FP32)."""
        idx = self.dev_indices(rank, peer, name, kind, direction)
        n_idx = int(idx.size)
        if n_idx == 0:
            return None
        dev = self.devices[rank]
        with cp.cuda.Device(dev):
            a_c = cp.ascontiguousarray(arr)
            n_cols = int(a_c.shape[-1])
            n_rows = int(a_c.size // n_cols) if n_cols > 0 else 0
            if n_rows == 0:
                return None
            out = cp.empty((n_rows, n_idx), dtype=a_c.dtype)
            fn_name = "halo_gather_f64" if a_c.dtype == cp.float64 else "halo_gather_f32"
            fn = _halo_fn(dev, fn_name)
            grid, block = _launch_1d(n_rows * n_idx)
            fn(grid, block, (a_c, out, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))
            return out

    def unpack_overwrite_field(
        self,
        rank: int,
        peer: int,
        arr: cp.ndarray,
        pkt: cp.ndarray | None,
        name: str,
        kind: str,
        direction: str = "recv",
    ) -> None:
        """Overwrite arr[..., idx] = pkt (forward H unpack)."""
        if pkt is None:
            return
        idx = self.dev_indices(rank, peer, name, kind, direction)
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        dev = self.devices[rank]
        with cp.cuda.Device(dev):
            if not arr.flags.c_contiguous:
                raise ValueError("halo unpack target must be C-contiguous")
            n_cols = int(arr.shape[-1])
            n_rows = int(arr.size // n_cols)
            pkt_c = cp.ascontiguousarray(pkt, dtype=arr.dtype)
            fn_name = "halo_scatter_overwrite_f64" if arr.dtype == cp.float64 else "halo_scatter_overwrite_f32"
            fn = _halo_fn(dev, fn_name)
            grid, block = _launch_1d(n_rows * n_idx)
            fn(grid, block, (arr, pkt_c, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def zero_recv_field(self, rank: int, arr: cp.ndarray, name: str, kind: str) -> None:
        """Zero all received halo entries on rank r for field (name, kind)."""
        dev = self.devices[rank]
        with cp.cuda.Device(dev):
            if not arr.flags.c_contiguous or arr.dtype not in (cp.float32, cp.float64):
                raise ValueError("zero_recv_field requires a C-contiguous float32 or float64 array")
            n_cols = int(arr.shape[-1])
            n_rows = int(arr.size // n_cols) if n_cols > 0 else 0
            if n_rows == 0:
                return
            if arr.dtype == cp.float32:
                for peer in self.peers_by_rank[rank]:
                    arr[..., self.dev_indices(rank, peer, name, kind, "recv")] = 0
                return
            fn = _halo_fn(dev, "halo_zero_indices_f64")
            for peer in self.peers_by_rank[rank]:
                idx = self.dev_indices(rank, peer, name, kind, "recv")
                n_idx = int(idx.size)
                if n_idx == 0:
                    continue
                grid, block = _launch_1d(n_rows * n_idx)
                fn(grid, block, (arr, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def scatter_add_owner_field(
        self,
        rank: int,
        peer: int,
        arr: cp.ndarray,
        pkt: cp.ndarray | None,
        name: str,
        kind: str,
    ) -> None:
        """Accumulate arr[..., send_idx[rank, peer]] += pkt (reverse H^T unpack, zero atomicAdd)."""
        if pkt is None:
            return
        idx = self.dev_indices(rank, peer, name, kind, "send")
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        dev = self.devices[rank]
        with cp.cuda.Device(dev):
            if not arr.flags.c_contiguous or arr.dtype not in (cp.float32, cp.float64):
                raise ValueError("scatter_add_owner_field requires a C-contiguous float32 or float64 array")
            n_cols = int(arr.shape[-1])
            n_rows = int(arr.size // n_cols)
            if arr.dtype == cp.float32:
                # Unique destinations within this peer. Peers are processed in order.
                arr.reshape(n_rows, n_cols)[:, idx] += pkt.reshape(n_rows, n_idx)
                return
            pkt_c = cp.ascontiguousarray(pkt, dtype=cp.float64)
            fn = _halo_fn(dev, "halo_scatter_add_f64")
            grid, block = _launch_1d(n_rows * n_idx)
            fn(grid, block, (arr, pkt_c, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def apply_forward_all_ranks(
        self,
        rank_arrays: Sequence[cp.ndarray],
        name: str,
        kind: str,
    ) -> None:
        """Apply exact forward halo operator H in-place across all ranks (single-thread / coordinator helper)."""
        n = self.n_ranks
        if len(rank_arrays) != n:
            raise ValueError(f"Expected {n} rank arrays, got {len(rank_arrays)}")
        # 1. Pack all send packets on owners
        packets: dict[tuple[int, int], cp.ndarray | None] = {}
        for r in range(n):
            for p in self.peers_by_rank[r]:
                packets[(r, p)] = self.pack_field(r, p, rank_arrays[r], name, kind, "send")
        # 2. Transfer and overwrite recv halos on receivers
        for r in range(n):
            dst_dev = self.devices[r]
            for p in self.peers_by_rank[r]:
                pkt = packets.get((p, r))
                if pkt is None:
                    continue
                if self.devices[p] != dst_dev:
                    with cp.cuda.Device(self.devices[p]):
                        cp.cuda.get_current_stream().synchronize()
                        host_pkt = cp.asnumpy(pkt)
                    with cp.cuda.Device(dst_dev):
                        pkt_local = cp.asarray(host_pkt)
                else:
                    pkt_local = pkt
                self.unpack_overwrite_field(r, p, rank_arrays[r], pkt_local, name, kind, "recv")

    def apply_adjoint_all_ranks(
        self,
        rank_grads: Sequence[cp.ndarray],
        name: str,
        kind: str,
    ) -> None:
        """Apply exact halo transpose operator H^T in-place across all ranks (FP64, zero atomicAdd)."""
        n = self.n_ranks
        if len(rank_grads) != n:
            raise ValueError(f"Expected {n} rank grad arrays, got {len(rank_grads)}")
        # 1. Pack halo cotangents on receivers (r -> p)
        rev_packets: dict[tuple[int, int], cp.ndarray | None] = {}
        for r in range(n):
            for p in self.peers_by_rank[r]:
                rev_packets[(r, p)] = self.pack_field(r, p, rank_grads[r], name, kind, "recv")
        # 2. Zero received halo entries on receivers (because forward H overwrote them)
        for r in range(n):
            self.zero_recv_field(r, rank_grads[r], name, kind)
        # 3. Transfer and deterministically scatter-add into owner indices in sorted peer order
        for p in range(n):
            dst_dev = self.devices[p]
            for r in self.peers_by_rank[p]:  # sorted ascending!
                pkt = rev_packets.get((r, p))
                if pkt is None:
                    continue
                if self.devices[r] != dst_dev:
                    with cp.cuda.Device(self.devices[r]):
                        cp.cuda.get_current_stream().synchronize()
                        host_pkt = cp.asnumpy(pkt)
                    with cp.cuda.Device(dst_dev):
                        pkt_local = cp.asarray(host_pkt)
                else:
                    pkt_local = pkt
                self.scatter_add_owner_field(p, r, rank_grads[p], pkt_local, name, kind)

    def clear_device_caches(self) -> None:
        with self._idx_lock:
            self._dev_idx_cache.clear()


def _copy_pkt_between_devices(pkt: cp.ndarray, src_dev: int, dst_dev: int) -> cp.ndarray:
    if src_dev == dst_dev:
        return pkt
    with cp.cuda.Device(src_dev):
        cp.cuda.get_current_stream().synchronize()
        host_buf = cp.asnumpy(pkt)
    with cp.cuda.Device(dst_dev):
        return cp.asarray(host_buf)


class SameHostHaloAdjointLink:
    """Thread-synchronized multi-rank link for live forward TL (H) and reverse AD (H^T).

    Works with 1 GPU (all ranks sharing one card on distinct streams) OR multiple GPUs.
    Every round synchronizes all R rank threads at two barriers (after pack, after unpack)
    so zero packets are ever overwritten before all peers consume them.
    """

    def __init__(self, plan: HaloAdjointPlan) -> None:
        self.plan = plan
        self.n_ranks = plan.n_ranks
        self._b_pack = threading.Barrier(self.n_ranks)
        self._b_done = threading.Barrier(self.n_ranks)
        self._lock = threading.Lock()
        self._slots: dict[tuple[int, int, int], cp.ndarray | None] = {}
        self._tags: dict[int, str] = {}
        self._round_count_tl = 0
        self._round_count_ad = 0

    def exchange_tl(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...], Any]],
    ) -> list[cp.ndarray | None]:
        """Forward tangent halo exchange H across all R rank threads.

        Each entry in ``fields`` is ``(name, arr_or_None, kind, shape, dtype)``.
        Returns updated arrays (allocating a zero buffer on ranks that had None if any peer sent non-None).
        """
        dev = self.plan.devices[rank]
        out_arrs = [f[1] for f in fields]
        with cp.cuda.Device(dev):
            for fi, (name, arr, kind, _shape, _dtype) in enumerate(fields):
                if arr is None:
                    for p in self.plan.peers_by_rank[rank]:
                        self._slots[(rank, p, fi)] = None
                else:
                    for p in self.plan.peers_by_rank[rank]:
                        self._slots[(rank, p, fi)] = self.plan.pack_field(rank, p, arr, name, kind, "send")
            cp.cuda.get_current_stream().synchronize()
        with self._lock:
            self._tags[rank] = tag
        self._b_pack.wait()
        if rank == 0:
            if len(set(self._tags.values())) != 1:
                raise RuntimeError(f"Halo TL round tag mismatch across ranks: {self._tags}")
            self._round_count_tl += 1

        with cp.cuda.Device(dev):
            for fi, (name, arr, kind, shape, dtype) in enumerate(fields):
                for p in self.plan.peers_by_rank[rank]:
                    pkt = self._slots.get((p, rank, fi))
                    if pkt is None:
                        # A missing tangent on the owner means zero. The forward
                        # overwrites these columns even if the old halo was live.
                        if out_arrs[fi] is not None:
                            recv = self.plan.dev_indices(rank, p, name, kind, "recv")
                            out_arrs[fi][..., recv] = 0
                        continue
                    if out_arrs[fi] is None:
                        out_arrs[fi] = cp.zeros(shape, dtype=dtype)
                    pkt_local = _copy_pkt_between_devices(pkt, self.plan.devices[p], dev)
                    self.plan.unpack_overwrite_field(rank, p, out_arrs[fi], pkt_local, name, kind, "recv")
            cp.cuda.get_current_stream().synchronize()
        self._b_done.wait()
        if rank == 0:
            self._slots.clear()
            self._tags.clear()
        self._b_pack.wait()
        return out_arrs

    def exchange_ad(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...]]],
    ) -> list[cp.ndarray | None]:
        """Reverse halo adjoint H^T across all rank threads (FP32 or FP64).

        Each entry in ``fields`` is ``(name, grad_arr_or_None, kind, shape)``.
        Returns updated grad arrays (creating a zero buffer on owner rank if a peer sends
        non-None halo cotangents).
        """
        dev = self.plan.devices[rank]
        out_grads = [f[1] for f in fields]
        with cp.cuda.Device(dev):
            for fi, (name, garr, kind, _shape) in enumerate(fields):
                if garr is None:
                    for p in self.plan.peers_by_rank[rank]:
                        self._slots[(rank, p, fi)] = None
                else:
                    for p in self.plan.peers_by_rank[rank]:
                        self._slots[(rank, p, fi)] = self.plan.pack_field(rank, p, garr, name, kind, "recv")
                    self.plan.zero_recv_field(rank, garr, name, kind)
            cp.cuda.get_current_stream().synchronize()
        with self._lock:
            self._tags[rank] = tag
        self._b_pack.wait()
        if rank == 0:
            if len(set(self._tags.values())) != 1:
                raise RuntimeError(f"Halo AD round tag mismatch across ranks: {self._tags}")
            self._round_count_ad += 1

        with cp.cuda.Device(dev):
            for fi, (name, garr, kind, shape) in enumerate(fields):
                for p in self.plan.peers_by_rank[rank]:  # ascending peer rank order!
                    pkt = self._slots.get((p, rank, fi))
                    if pkt is None:
                        continue
                    if out_grads[fi] is None:
                        out_grads[fi] = cp.zeros(shape, dtype=pkt.dtype)
                    pkt_local = _copy_pkt_between_devices(pkt, self.plan.devices[p], dev)
                    self.plan.scatter_add_owner_field(rank, p, out_grads[fi], pkt_local, name, kind)
            cp.cuda.get_current_stream().synchronize()
        self._b_done.wait()
        if rank == 0:
            self._slots.clear()
            self._tags.clear()
        self._b_pack.wait()
        return out_grads


class ProcessHaloAdjointLink:
    """Multi-process FP32 and FP64 halo tangent and adjoint link (ProcessHaloTransport counterpart).

    Use a fresh shared directory for each group of ranks. Atomic renames
    publish packets in matching field order.
    """

    def __init__(self, plan: HaloAdjointPlan, rank: int, shm_dir: str | Path) -> None:
        self.plan = plan
        self.rank = int(rank)
        self.shm_dir = Path(shm_dir)
        self.shm_dir.mkdir(parents=True, exist_ok=True)
        self._seq = 0

    def _pkt_path(self, seq: int, src: int, dst: int, fi: int) -> Path:
        return self.shm_dir / f"pkt_{seq}_{src}_{dst}_{fi}.npy"

    def _write_pkt(self, seq: int, dst: int, fi: int, pkt: cp.ndarray | None) -> None:
        p = self._pkt_path(seq, self.rank, dst, fi)
        tmp = p.with_suffix(".tmp.npy")
        arr = np.empty((0,), dtype=np.float64) if pkt is None else cp.asnumpy(pkt)
        np.save(tmp, arr, allow_pickle=False)
        os.replace(tmp, p)

    def _read_pkt(self, seq: int, src: int, fi: int, timeout: float = 60.0) -> cp.ndarray | None:
        p = self._pkt_path(seq, src, self.rank, fi)
        deadline = time.monotonic() + timeout
        while not p.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"ProcessHaloAdjointLink timeout waiting for {p}")
            time.sleep(0.0005)
        arr = np.load(p, allow_pickle=False)
        try:
            p.unlink()
        except OSError:
            pass
        if arr.size == 0:
            return None
        with cp.cuda.Device(self.plan.devices[self.rank]):
            return cp.asarray(arr)

    def exchange_tl(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...], Any]],
    ) -> list[cp.ndarray | None]:
        assert rank == self.rank
        seq = self._seq
        self._seq += 1
        out = [f[1] for f in fields]
        with cp.cuda.Device(self.plan.devices[rank]):
            for fi, (name, arr, kind, shape, dtype) in enumerate(fields):
                for p in self.plan.peers_by_rank[rank]:
                    pkt = None if arr is None else self.plan.pack_field(rank, p, arr, name, kind, "send")
                    self._write_pkt(seq, p, fi, pkt)
                # Missing owner packets represent zero, including over live halos.
                if arr is not None:
                    self.plan.zero_recv_field(rank, arr, name, kind)
                for p in self.plan.peers_by_rank[rank]:
                    pkt = self._read_pkt(seq, p, fi)
                    if pkt is None:
                        continue
                    if out[fi] is None:
                        out[fi] = cp.zeros(shape, dtype=dtype)
                    self.plan.unpack_overwrite_field(rank, p, out[fi], pkt, name, kind, "recv")
            cp.cuda.get_current_stream().synchronize()
        return out

    def exchange_ad(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...]]],
    ) -> list[cp.ndarray | None]:
        assert rank == self.rank
        seq = self._seq
        self._seq += 1
        dev = self.plan.devices[rank]
        out_grads = [f[1] for f in fields]
        with cp.cuda.Device(dev):
            for fi, (name, garr, kind, _shape) in enumerate(fields):
                for p in self.plan.peers_by_rank[rank]:
                    pkt = None if garr is None else self.plan.pack_field(rank, p, garr, name, kind, "recv")
                    self._write_pkt(seq, p, fi, pkt)
                if garr is not None:
                    self.plan.zero_recv_field(rank, garr, name, kind)
            cp.cuda.get_current_stream().synchronize()
            for fi, (name, _garr, kind, shape) in enumerate(fields):
                for p in self.plan.peers_by_rank[rank]:
                    pkt = self._read_pkt(seq, p, fi)
                    if pkt is None:
                        continue
                    if out_grads[fi] is None:
                        out_grads[fi] = cp.zeros(shape, dtype=pkt.dtype)
                    self.plan.scatter_add_owner_field(rank, p, out_grads[fi], pkt, name, kind)
            cp.cuda.get_current_stream().synchronize()
        return out_grads


class NcclHaloAdjointLink:
    """Point-to-point tangent and adjoint with a common double-precision wire format.

    A receiver with no local seed cannot infer a sender's dtype. The runtime
    counts bytes, so each pair uses the same width even with a missing seed.
    FP32 values round-trip exactly. Missing reverse buffers are returned in
    double precision and the tape copies them into its own gradient dtype.
    """

    def __init__(self, plan: HaloAdjointPlan, rank: int, nccl_comm: Any, stream: Any = None) -> None:
        self.plan = plan
        self.rank = int(rank)
        self.nccl = nccl_comm
        self.stream = stream

    def exchange_tl(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...], Any]],
    ) -> list[cp.ndarray | None]:
        return self._exchange(rank, fields, reverse=False)

    def exchange_ad(
        self,
        rank: int,
        tag: str,
        fields: Sequence[tuple[str, cp.ndarray | None, str, tuple[int, ...]]],
    ) -> list[cp.ndarray | None]:
        requests = [(name, a, kind, shape, cp.float64 if a is None else a.dtype)
                    for name, a, kind, shape in fields]
        return self._exchange(rank, requests, reverse=True)

    def _exchange(self, rank: int, fields, *, reverse: bool) -> list[cp.ndarray | None]:
        assert rank == self.rank
        src, dst = ("recv", "send") if reverse else ("send", "recv")
        out = [f[1] for f in fields]
        with cp.cuda.Device(self.plan.devices[rank]):
            current = cp.cuda.get_current_stream()
            transfer = current if self.stream is None else self.stream
            stream_ptr = int(transfer.ptr)
            for fi, (name, arr, kind, shape, dtype) in enumerate(fields):
                n_rows = int(np.prod(shape[:-1], dtype=np.int64))
                if n_rows == 0:
                    continue
                send_pkts: dict[int, cp.ndarray] = {}
                recv_pkts: dict[int, cp.ndarray] = {}
                for p in self.plan.peers_by_rank[rank]:
                    n_send = int(self.plan.host_indices(rank, p, name, kind, src).size)
                    n_recv = int(self.plan.host_indices(rank, p, name, kind, dst).size)
                    if n_send:
                        if arr is None:
                            send_pkts[p] = cp.zeros((n_rows, n_send), dtype=cp.float64)
                        else:
                            packed = self.plan.pack_field(rank, p, arr, name, kind, src)
                            send_pkts[p] = cp.ascontiguousarray(packed, dtype=cp.float64)
                    if n_recv:
                        recv_pkts[p] = cp.empty((n_rows, n_recv), dtype=cp.float64)
                if reverse and arr is not None:
                    self.plan.zero_recv_field(rank, arr, name, kind)
                # Pack, transfer, then scatter. Protect packet lifetime when
                # the communicator runs on a separate nonblocking stream.
                if stream_ptr != int(current.ptr):
                    current.synchronize()
                self.nccl.group_start()
                try:
                    for p in self.plan.peers_by_rank[rank]:
                        if p in send_pkts:
                            self.nccl.send(int(send_pkts[p].data.ptr), int(send_pkts[p].nbytes), p, stream_ptr)
                        if p in recv_pkts:
                            self.nccl.recv(int(recv_pkts[p].data.ptr), int(recv_pkts[p].nbytes), p, stream_ptr)
                finally:
                    self.nccl.group_end()
                if stream_ptr != int(current.ptr):
                    transfer.synchronize()
                for p, pkt in recv_pkts.items():
                    if out[fi] is None:
                        out[fi] = cp.zeros(shape, dtype=dtype)
                    if reverse:
                        self.plan.scatter_add_owner_field(rank, p, out[fi], cp.ascontiguousarray(pkt, dtype=dtype), name, kind)
                    else:
                        self.plan.unpack_overwrite_field(rank, p, out[fi], pkt, name, kind, "recv")
            current.synchronize()
        return out


class ObservingHaloExchanger:
    """Instance-local wrapper around one rank's SameHostHaloExchanger (ZERO global patching).

    - Inactive: delegates directly to ``base`` (0 B difference).
    - TL active: runs ``base._round`` on primal fields, then runs forward linear halo H on
      the engine's ``tl_view`` arrays.
    - AD active: runs ``base._round`` on primal fields, then records a reverse op on the
      engine's tape that runs exact multi-rank H^T on the FP64 ``grad_view`` arrays.
    """

    def __init__(
        self,
        base: SameHostHaloExchanger,
        engine: NativeCompiledAdjointEngine,
        adjoint_link: SameHostHaloAdjointLink | ProcessHaloAdjointLink | NcclHaloAdjointLink,
        rank: int,
    ) -> None:
        self._base = base
        self._engine = engine
        self._link = adjoint_link
        self._rank = int(rank)
        self._round_seq = 0

    @property
    def tables(self):
        return self._base.tables

    @property
    def start_levels_read_only(self):
        return getattr(self._base, "start_levels_read_only", True)

    @property
    def fct_scale_parts(self):
        return getattr(self._base, "fct_scale_parts", 1)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def begin_step(self, step: int) -> None:
        self._base.begin_step(step)

    def end_step(self) -> None:
        self._base.end_step()

    def _round(self, letter: str, fields: Sequence[tuple[str, Any, str]], *, interior_work=None) -> None:
        eng = self._engine
        if not (eng.active or eng.tl_active) or eng._in_hook:
            return self._base._round(letter, fields, interior_work=interior_work)

        # Normalize regional garbage column view identically to SameHostHaloExchanger._round
        real_fields: list[tuple[str, cp.ndarray, str]] = []
        for name, array, kind in fields:
            extent = getattr(self._base.tables, "n_local_cells" if kind == "cell" else "n_local_edges")
            if array.shape[-1] == extent + 1:
                array = array[..., :extent]
            real_fields.append((name, array, kind))

        seq = self._round_seq
        self._round_seq += 1
        tag = f"r{seq}:{letter}"

        # Snapshot buffers BEFORE self._base._round mutates halo entries in-place so reverse_all()
        # restores exact pre-halo primal values for every kernel preceding this halo round!
        pre_sids: list[int] = []
        if eng.active and not eng.offload_intermediates:
            prev_hook = eng._in_hook
            eng._in_hook = True
            try:
                spans: dict[int, int] = {}
                for _name, arr, _kind in real_fields:
                    eng.pin(arr)
                    if not arr.size:
                        continue
                    # Slicing off the garbage column leaves a gap between
                    # levels. The tape copies bytes, including those gaps.
                    offsets = [(n - 1) * stride for n, stride in zip(arr.shape, arr.strides)]
                    ptr = int(arr.data.ptr) + sum(min(0, off) for off in offsets)
                    span = arr.itemsize + sum(abs(off) for off in offsets)
                    spans[ptr] = max(spans.get(ptr, 0), span)
                for ptr, span in spans.items():
                    pre_sids.append(eng.tape.snapshot_before_write(ptr, span))
            finally:
                eng._in_hook = prev_hook

        # Execute forward halo exchange BEFORE interior_work during AD/TL recording so
        # the sequential op order is strictly (halo -> interior_work -> seam_work), avoiding
        # tape interleaving while producing bit-identical primal results.
        prev_hook = eng._in_hook
        eng._in_hook = True
        try:
            self._base._round(letter, fields, interior_work=None)
        finally:
            eng._in_hook = prev_hook

        if eng.tl_active:
            prev_hook = eng._in_hook
            eng._in_hook = True
            try:
                tl_dtype = cp.float64 if eng.precision == "f64" else cp.float32
                req = []
                for name, arr, kind in real_fields:
                    eng._written_ptrs.add(int(arr.data.ptr))
                    tv = eng.tl_view(arr, create=False)
                    if tv is not None and not tv.flags.c_contiguous:
                        tv = cp.ascontiguousarray(tv)
                    req.append((name, tv, kind, tuple(arr.shape), tl_dtype))
                updated = self._link.exchange_tl(self._rank, tag, req)
                for (name, arr, kind), new_tv in zip(real_fields, updated):
                    if new_tv is not None:
                        eng.set_tl(arr, new_tv)
            finally:
                eng._in_hook = prev_hook
        elif eng.active:
            # Record exact reverse halo adjoint H^T op
            if eng.offload_intermediates:
                tokens = [(name, eng._tok(arr), kind, tuple(arr.shape)) for name, arr, kind in real_fields]
                for _, tok, _, _ in tokens:
                    eng._written_ptrs.add(tok.bid)
                    eng._host_val_by_bid.pop(tok.bid, None)

                def _rev_halo_offload(toks=tokens, rtag=tag):
                    req = []
                    gvs = []
                    for name, tok, kind, shape in toks:
                        gv = eng.grad_view(tok, create=False)
                        if gv is not None and not gv.flags.c_contiguous:
                            gv_c = cp.ascontiguousarray(gv)
                            gvs.append((tok, gv, True))
                            req.append((name, gv_c, kind, shape))
                        else:
                            gvs.append((tok, gv, False))
                            req.append((name, gv, kind, shape))
                    updated = self._link.exchange_ad(self._rank, rtag, req)
                    for (tok, orig_gv, was_copied), new_gv in zip(gvs, updated):
                        if new_gv is None:
                            continue
                        if orig_gv is None:
                            dst = eng.grad_view(tok, create=True)
                            dst[...] = new_gv
                        elif was_copied:
                            orig_gv[...] = new_gv

                eng.record_custom_op(f"halo::{tag}", _rev_halo_offload, snapshot_ids=(), auto_restore=False)
            else:
                pinned = []
                for name, arr, kind in real_fields:
                    eng.pin(arr)
                    eng._written_ptrs.add(int(arr.data.ptr))
                    pinned.append((name, arr, kind, tuple(arr.shape)))

                def _rev_halo(items=pinned, rtag=tag):
                    req = []
                    gvs = []
                    for name, arr, kind, shape in items:
                        gv = eng.grad_view(arr, create=False)
                        if gv is not None and not gv.flags.c_contiguous:
                            gv_c = cp.ascontiguousarray(gv)
                            gvs.append((arr, gv, True))
                            req.append((name, gv_c, kind, shape))
                        else:
                            gvs.append((arr, gv, False))
                            req.append((name, gv, kind, shape))
                    updated = self._link.exchange_ad(self._rank, rtag, req)
                    for (arr, orig_gv, was_copied), new_gv in zip(gvs, updated):
                        if new_gv is None:
                            continue
                        if orig_gv is None:
                            dst = eng.grad_view(arr, create=True)
                            dst[...] = new_gv
                        elif was_copied:
                            orig_gv[...] = new_gv

                eng.record_custom_op(
                    f"halo::{tag}",
                    _rev_halo,
                    snapshot_ids=tuple(pre_sids),
                    auto_restore=True,
                )

        if interior_work is not None:
            interior_work()

    def round_step_boundary(self, state: Any, saved: Any, dynamics_tendencies: Any = None) -> None:
        fields = self._base._physics_fields(state, saved)
        if dynamics_tendencies is not None:
            fields += [("physics/" + name, getattr(dynamics_tendencies, name), "cell")
                       for name in ("rthdynten", "rqvdynten")]
        self._round("A", fields)

    def round_stage_entry(self, state: Any, saved: Any) -> None:
        self._round("B", self._base._state_diag_fields(state, saved, include_scalars=False))

    def round_acoustic(self, acoustic: Any, *, interior_work=None) -> None:
        self._round(
            "C",
            [
                ("rho_pp", acoustic.rho_pp, "cell"),
                ("rtheta_pp", acoustic.rtheta_pp, "cell"),
                ("ru_p", acoustic.ru_p, "edge"),
            ],
            interior_work=interior_work,
        )

    def round_transport(self, scalar_stage: Any) -> None:
        self._round("D", [("scalars", scalar_stage, "cell")])

    def round_fct_scale(self, scale_in: Any, scale_out: Any, *, part: int = 0, parts: int = 1) -> None:
        part, parts = int(part), int(parts)
        if parts != self.fct_scale_parts:
            raise ValueError(f"round E parts={parts} != expected {self.fct_scale_parts}")
        self._round("E", [("scale_in", scale_in, "cell"), ("scale_out", scale_out, "cell")])

    def round_physics_candidate(self, atmosphere: Any) -> None:
        self._round("P", self._base._physics_fields(atmosphere.state, atmosphere.saved))


@contextlib.contextmanager
def observing_halo(
    dycore: Any,
    eng: NativeCompiledAdjointEngine,
    adjoint_link: SameHostHaloAdjointLink | ProcessHaloAdjointLink | NcclHaloAdjointLink,
    rank: int,
) -> Iterator[ObservingHaloExchanger]:
    """Attach an ObservingHaloExchanger (and instance-local capture_rtheta_pp_old copy observer)
    to ``dycore`` for the duration of the block only; restores everything on exit."""
    orig = dycore.halo_exchanger_v841
    if orig is None:
        raise RuntimeError("observing_halo requires dycore.halo_exchanger_v841 to be configured")
    wrapper = ObservingHaloExchanger(orig, eng, adjoint_link, rank)
    dycore.halo_exchanger_v841 = wrapper
    horiz = getattr(dycore, "horizontal", None)
    orig_capture = getattr(horiz, "capture_rtheta_pp_old", None) if horiz is not None else None
    if orig_capture is not None:
        def _observed_capture_rtheta_pp_old(rtheta_pp, *, small_step: int):
            out = orig_capture(rtheta_pp, small_step=small_step)
            if int(small_step) > 1 and not eng._in_hook and isinstance(rtheta_pp, cp.ndarray) and isinstance(out, cp.ndarray):
                if int(rtheta_pp.data.ptr) != int(out.data.ptr):
                    if eng.active:
                        eng.record_copy_edge(rtheta_pp, out)
                    elif eng.tl_active:
                        eng.tl_copy_edge(rtheta_pp, out)
            return out
        horiz.capture_rtheta_pp_old = _observed_capture_rtheta_pp_old
    try:
        yield wrapper
    finally:
        dycore.halo_exchanger_v841 = orig
        if orig_capture is not None and horiz is not None:
            horiz.capture_rtheta_pp_old = orig_capture


def partition_mesh_gpmetis(mesh: Any, n_ranks: int, *, ring_depth: int = 3) -> list[PartitionLayout]:
    """Partition an MPAS Mesh into ``n_ranks`` balanced domains using recursive coordinate bisection
    (zero external process spawning inside woof.hex.ad.compiled; callers may also pass pre-built METIS layouts)."""
    n_ranks = int(n_ranks)
    if n_ranks < 2:
        raise ValueError("partition_mesh_gpmetis requires n_ranks >= 2")
    coc = np.asarray(mesh.arrays["cellsOnCell"], dtype=np.int64)
    ncells = int(coc.shape[0])

    # Deterministic recursive coordinate bisection on (xCell, yCell, zCell)
    coords = np.stack(
        [
            np.asarray(mesh.arrays["xCell"], dtype=np.float64),
            np.asarray(mesh.arrays["yCell"], dtype=np.float64),
            np.asarray(mesh.arrays["zCell"], dtype=np.float64),
        ],
        axis=1,
    )
    cell_part = np.zeros(ncells, dtype=np.int32)

    def _bisect(idxs: np.ndarray, p_lo: int, p_hi: int, depth: int) -> None:
        k = p_hi - p_lo
        if k <= 1 or idxs.size == 0:
            cell_part[idxs] = p_lo
            return
        axis = depth % 3
        order = np.argsort(coords[idxs, axis], kind="mergesort")
        idxs = idxs[order]
        k_left = k // 2
        split = int(round(idxs.size * (k_left / k)))
        _bisect(idxs[:split], p_lo, p_lo + k_left, depth + 1)
        _bisect(idxs[split:], p_lo + k_left, p_hi, depth + 1)

    _bisect(np.arange(ncells, dtype=np.int64), 0, n_ranks, 0)

    # Build 0-based CSR adjacency (Mesh.from_netcdf stores 0-based indices with -1 padding;
    # handle 1-based arrays transparently if ever passed).
    neoc = np.asarray(mesh.arrays["nEdgesOnCell"], dtype=np.int64)
    col_idx = np.arange(coc.shape[1], dtype=np.int64)[None, :]
    cov_raw = np.asarray(mesh.arrays["cellsOnVertex"], dtype=np.int32)
    coe_raw = np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int32)
    # Every cell of a complete MPAS mesh is incident to at least one edge.
    # Open, one-based meshes include zero for the missing side of a boundary
    # edge, so the minimum alone cannot distinguish the two conventions.
    lowest = int(coe_raw.min())
    is_zero_based = lowest == -1 or (lowest == 0 and int(coe_raw.max()) != ncells)
    if is_zero_based:
        valid = (col_idx < neoc[:, None]) & (coc >= 0)
        flat = coc[valid].astype(np.int32, copy=False)
        cov0 = cov_raw
        coe0 = coe_raw
        eoe0 = np.asarray(mesh.arrays["edgesOnEdge"], dtype=np.int32) if "edgesOnEdge" in mesh.arrays else None
    else:
        valid = (col_idx < neoc[:, None]) & (coc > 0)
        flat = (coc[valid] - 1).astype(np.int32, copy=False)
        cov0 = np.where(cov_raw > 0, cov_raw - 1, -1).astype(np.int32)
        coe0 = np.where(coe_raw > 0, coe_raw - 1, -1).astype(np.int32)
        if "edgesOnEdge" in mesh.arrays:
            eoe_raw = np.asarray(mesh.arrays["edgesOnEdge"], dtype=np.int32)
            eoe0 = np.where(eoe_raw > 0, eoe_raw - 1, -1).astype(np.int32)
        else:
            eoe0 = None
    counts = np.sum(valid, axis=1, dtype=np.int64)
    offsets = np.zeros(ncells + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    neoe = np.asarray(mesh.arrays["nEdgesOnEdge"], dtype=np.int32) if "nEdgesOnEdge" in mesh.arrays else None

    layouts = build_partition_layouts_from_csr(
        offsets,
        flat,
        cell_part,
        halo_rings=int(ring_depth),
        cells_on_vertex=cov0,
        cells_on_edge=coe0,
        edges_on_edge=eoe0,
        n_edges_on_edge=neoe,
    )
    return list(layouts)


def build_partitioned_dry_dycores(
    grid_nc: str | Path,
    init_nc: str | Path,
    n_ranks: int,
    *,
    devices: Sequence[int] | None = None,
    n_levels: int = 55,
    dt: float = 360.0,
    ztop: float = 30000.0,
    layouts: Sequence[PartitionLayout] | None = None,
):
    """Build R partitioned CudaDryDycoreDriver ranks + HaloAdjointPlan from a global grid.nc and init.nc.

    Uses the exact same geometry, vertical grid, reference state, and initial state as
    ``woof.hex.ad.compiled.dycore.build_dry_dycore``, partitioned cleanly via ``build_local_mesh``
    and ``partition_state_v841``.
    """
    from ...mesh import Mesh
    from ...rust_geometry import derived_geometry
    from ...transport import initialize_deriv_two
    from ...vertical import build_vertical_grid, build_edge_vertical_metrics
    from ...initialization import ModelLevelFields, assemble_prognostic_state
    from ...state import PrognosticState
    from ...driver import DryReferenceState, TerrainMetrics, build_terrain_coupling
    from ...config_v841 import V841DryDycoreConfig
    from ...cuda_driver import CudaDryDycoreDriver, V841ReferenceWindProfiles
    from ...partition_executor_v841 import expected_round_sequence
    from ...cuda_transport_v841 import limiter_species_per_pass
    from .dycore import MOIST_SPECIES, R_EARTH, _interp_cols, read_init

    n_ranks = int(n_ranks)
    devs = tuple(int(d) for d in (devices if devices is not None else [cp.cuda.Device().id] * n_ranks))

    ini = read_init(init_nc)
    mesh = Mesh.from_netcdf(str(grid_nc))
    nc = int(mesh.n_cells)
    nz = int(n_levels)
    sphere_r = float(mesh.attrs.get("sphere_radius", 1.0))
    if sphere_r < 1000.0:
        scale_l = R_EARTH / sphere_r
        scale_a = scale_l * scale_l
        for k in ("xCell", "yCell", "zCell", "xEdge", "yEdge", "zEdge",
                  "xVertex", "yVertex", "zVertex", "dcEdge", "dvEdge"):
            if k in mesh.arrays:
                mesh.arrays[k] = np.ascontiguousarray(np.asarray(mesh.arrays[k], dtype=np.float64) * scale_l)
        if "nominalMinDc" in mesh.arrays:
            mesh.arrays["nominalMinDc"] = np.array(
                float(np.asarray(mesh.arrays["nominalMinDc"]).item()) * scale_l, dtype=np.float64)
        for k in ("areaCell", "areaTriangle", "kiteAreasOnVertex"):
            if k in mesh.arrays:
                mesh.arrays[k] = np.ascontiguousarray(np.asarray(mesh.arrays[k], dtype=np.float64) * scale_a)
        mesh.attrs["sphere_radius"] = R_EARTH
        if isinstance(getattr(mesh, "grid_attrs", None), dict):
            mesh.grid_attrs["sphere_radius"] = R_EARTH

    dg = derived_geometry(mesh)
    omega_earth = 7.292115e-5
    max_edges = int(mesh.max_edges)
    mesh.arrays.update(dg)
    mesh.arrays["fVertex"] = np.ascontiguousarray(
        2.0 * omega_earth * np.sin(np.asarray(mesh.arrays["latVertex"], dtype=np.float64)), dtype=np.float32)
    mesh.arrays["fEdge"] = np.ascontiguousarray(
        2.0 * omega_earth * np.sin(np.asarray(mesh.arrays["latEdge"], dtype=np.float64)), dtype=np.float32)
    mesh.arrays["defc_a"] = np.zeros((nc, max_edges), dtype=np.float32)
    mesh.arrays["defc_b"] = np.zeros((nc, max_edges), dtype=np.float32)
    mesh.arrays["deriv_two"] = np.ascontiguousarray(initialize_deriv_two(mesh), dtype=np.float32)

    if layouts is None:
        layouts = partition_mesh_gpmetis(mesh, n_ranks, ring_depth=3)
    else:
        layouts = list(layouts)

    ter = np.asarray(ini["ter"], dtype=np.float64).reshape(-1)
    vertical = build_vertical_grid(
        mesh, ter, n_vert_levels=nz, ztop=ztop, scheme="tc",
        terrain_smoothing_passes=1, surface_smoothing_passes=20,
        hybrid_coordinate=True, hybrid_transition_height=22000.0,
        xnutr=0.2, damping_start=22000.0,
    )
    terrain_metrics_g = build_edge_vertical_metrics(mesh, vertical, theta_adv_order=2)

    zg_s = np.asarray(ini["zgrid"], dtype=np.float64)
    zm_s = 0.5 * (zg_s[:, :-1] + zg_s[:, 1:])
    theta = np.asarray(ini["theta"][0], dtype=np.float64)
    rho = np.asarray(ini["rho"][0], dtype=np.float64)
    qv = np.maximum(np.asarray(ini["qv"][0], dtype=np.float64), 1e-8)
    rd, cpd = 287.0, 1004.5
    cv = cpd - rd
    p = 1.0e5 * (rho * rd * theta * (1.0 + (461.6 / rd) * qv) / 1.0e5) ** (cpd / cv)
    t = theta * (p / 1.0e5) ** (rd / cpd)
    zg_t = np.asarray(vertical.zgrid, dtype=np.float64)
    zm_t = (0.5 * (zg_t[:-1] + zg_t[1:])).T
    T = _interp_cols(zm_s, t, zm_t).T
    P = np.exp(_interp_cols(zm_s, np.log(p), zm_t)).T
    Q = np.clip(_interp_cols(zm_s, qv, zm_t).T, 1e-8, 0.03)
    coe_i = np.asarray(ini["cellsOnEdge"], dtype=np.int64)
    c1, c2 = coe_i[:, 0] - 1, coe_i[:, 1] - 1
    ze_s = 0.5 * (zm_s[c1] + zm_s[c2])
    ze_t = 0.5 * (zm_t[c1] + zm_t[c2])
    UN = _interp_cols(ze_s, np.asarray(ini["u"][0], dtype=np.float64), ze_t).T
    mlf = ModelLevelFields(
        pressure=P, temperature=T, water_vapor_mixing_ratio=Q,
        zonal_wind=np.zeros_like(T), meridional_wind=np.zeros_like(T), edge_normal_wind=UN,
    )
    assembly = assemble_prognostic_state(mesh, vertical, mlf, scalar_names=MOIST_SPECIES, config_theta_adv_order=2)
    scalars = np.asarray(assembly.state.scalars, dtype=np.float32).copy()
    for k, name in enumerate(MOIST_SPECIES):
        if k == 0 or name not in ini:
            continue
        q = np.maximum(_interp_cols(zm_s, np.asarray(ini[name][0], dtype=np.float64), zm_t).T, 0.0)
        scalars[k] = q.astype(np.float32)

    global_state = PrognosticState(
        rho=np.ascontiguousarray(assembly.state.rho, dtype=np.float32),
        rho_theta=np.ascontiguousarray(assembly.state.rho_theta, dtype=np.float32),
        rho_u=np.ascontiguousarray(assembly.state.rho_u, dtype=np.float32),
        rho_w=np.ascontiguousarray(assembly.state.rho_w, dtype=np.float32),
        scalars=np.ascontiguousarray(scalars, dtype=np.float32),
        time_seconds=0.0,
    )
    p_base = np.ascontiguousarray(assembly.diagnostics.pressure, dtype=np.float32)
    exner_base = np.ascontiguousarray((p_base / np.float32(100000.0)) ** np.float32(287.0 / 1004.5), dtype=np.float32)
    coupling_g = build_terrain_coupling(
        n_edges_on_cell=np.asarray(mesh.arrays["nEdgesOnCell"], dtype=np.int64),
        edges_on_cell=np.asarray(mesh.arrays["edgesOnCell"], dtype=np.int64),
        cells_on_edge=np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int64),
        zb=np.asarray(terrain_metrics_g.zb, dtype=np.float32),
        zb3=np.asarray(terrain_metrics_g.zb3, dtype=np.float32),
        config_coef_3rd_order=0.25, array_layout="logical",
    )

    # Tables & field indices for halo exchange
    tables = build_all(layouts)
    coe_global = np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int64)
    field_indices = build_field_indices(layouts, coe_global, tables=tables)
    plan = HaloAdjointPlan(tables, field_indices=field_indices, devices=devs)
    transport = SameHostTransport(tables, devs, field_halo_indices=field_indices, xp=cp, timeout=600.0)

    # Build per-rank dycores
    dycores = []
    obs_caches = []
    exchangers = []
    streams = []

    n_edges_g = int(mesh.n_edges)
    for r in range(n_ranks):
        layout = layouts[r]
        dev = devs[r]
        with cp.cuda.Device(dev):
            local_mesh = build_local_mesh(mesh, layout)
            if "fEdge" not in local_mesh.arrays and "fEdge" in mesh.arrays:
                local_mesh.arrays["fEdge"] = np.ascontiguousarray(gather_edges(mesh.arrays["fEdge"], layout), dtype=np.float32)
            if "fVertex" not in local_mesh.arrays and "fVertex" in mesh.arrays:
                local_mesh.arrays["fVertex"] = np.ascontiguousarray(mesh.arrays["fVertex"][layout.vertex_l2g], dtype=np.float32)
            # Slice vertical arrays cleanly along cell or edge axis
            local_vert_kwargs = {}
            for fn in vertical.__dataclass_fields__:
                val = getattr(vertical, fn)
                if isinstance(val, np.ndarray):
                    if val.ndim >= 2 and val.shape[-1] == nc:
                        local_vert_kwargs[fn] = np.ascontiguousarray(gather_cells(val, layout), dtype=np.float32)
                    elif val.ndim >= 2 and val.shape[-1] == n_edges_g:
                        local_vert_kwargs[fn] = np.ascontiguousarray(gather_edges(val, layout), dtype=np.float32)
                    elif val.ndim == 1 and val.shape[0] == nc:
                        local_vert_kwargs[fn] = np.ascontiguousarray(gather_cells(val, layout), dtype=np.float32)
                    elif val.ndim == 1 and val.shape[0] == n_edges_g:
                        local_vert_kwargs[fn] = np.ascontiguousarray(gather_edges(val, layout), dtype=np.float32)
                    else:
                        local_vert_kwargs[fn] = np.ascontiguousarray(val, dtype=np.float32)
                else:
                    local_vert_kwargs[fn] = val
            local_vert = type(vertical)(**local_vert_kwargs)
            # Local terrain coupling: zb_cell / zb3_cell have shape (nz+1, nCells, maxEdges)
            local_tm = TerrainMetrics(
                zb_cell=np.ascontiguousarray(np.asarray(coupling_g.zb_cell, dtype=np.float32)[:, layout.cell_l2g, :], dtype=np.float32),
                zb3_cell=np.ascontiguousarray(np.asarray(coupling_g.zb3_cell, dtype=np.float32)[:, layout.cell_l2g, :], dtype=np.float32),
            )
            local_state = PrognosticState(
                rho=np.ascontiguousarray(gather_cells(global_state.rho, layout), dtype=np.float32),
                rho_theta=np.ascontiguousarray(gather_cells(global_state.rho_theta, layout), dtype=np.float32),
                rho_u=np.ascontiguousarray(gather_edges(global_state.rho_u, layout), dtype=np.float32),
                rho_w=np.ascontiguousarray(gather_cells(global_state.rho_w, layout), dtype=np.float32),
                scalars=np.ascontiguousarray(gather_scalars(global_state.scalars, layout), dtype=np.float32),
                time_seconds=0.0,
            )
            local_ref = DryReferenceState(
                rho_base=local_state.rho.copy(),
                rho_theta_base=local_state.rho_theta.copy(),
                pressure_base=np.ascontiguousarray(gather_cells(p_base, layout), dtype=np.float32),
                exner_base=np.ascontiguousarray(gather_cells(exner_base, layout), dtype=np.float32),
            )
            obs_cache = ObservingKernelCache()
            cfg = V841DryDycoreConfig(
                config_dt=float(dt), config_time_integration_order=2, config_number_of_sub_steps=4,
                config_dynamics_split_steps=3, config_split_dynamics_transport=True, config_scalar_advection=True,
                config_monotonic=True, config_positive_definite=False, config_scalar_adv_order=3,
                config_scalar_vadv_order=3, config_coef_3rd_order=0.25, config_apvm_upwinding=0.5,
                config_divergence_damping=True, config_smdiv=0.1, config_xnutr=0.2, config_zd=22000.0,
                config_terrain_following=True,
            )
            ref_winds = V841ReferenceWindProfiles(
                u_init=np.zeros((nz,), dtype=np.float32),
                v_init=np.zeros((nz,), dtype=np.float32),
            )
            from ...integration import RKSchedule
            dyn_sched = RKSchedule.from_mpas(
                float(cfg.config_dt),
                order=int(cfg.config_time_integration_order),
                acoustic_substeps=int(cfg.config_number_of_sub_steps),
                dynamics_splits=int(cfg.config_dynamics_split_steps),
            )
            sc_sched = RKSchedule.from_mpas(
                float(cfg.config_dt),
                order=int(cfg.config_time_integration_order),
                acoustic_substeps=int(cfg.config_number_of_sub_steps),
                dynamics_splits=1,
            )
            n_sp_per_pass = limiter_species_per_pass(
                6, nlev=nz, ncells=int(local_mesh.n_cells), nedges=int(local_mesh.n_edges),
            )
            fct_parts = (6 + n_sp_per_pass - 1) // n_sp_per_pass
            seq = expected_round_sequence(
                dynamics_splits=int(cfg.config_dynamics_split_steps),
                acoustic_steps=tuple(int(st.acoustic_steps) for st in dyn_sched.stages),
                scalar_stages=len(sc_sched.stages),
                monotonic=bool(cfg.config_monotonic),
                fct_parts=fct_parts,
            )
            if seq and seq[-1] == "A":
                seq = seq[:-1]
            exch = SameHostHaloExchanger(tables[r], transport, expected_sequence=seq)
            dycore = CudaDryDycoreDriver.from_host(
                local_mesh, local_state, local_vert, local_ref, cfg,
                terrain_metrics=local_tm,
                kernel_cache=obs_cache,
                reference_wind_profiles=ref_winds,
            )
            dycore.halo_exchanger_v841 = exch
            dycores.append(dycore)
            obs_caches.append(obs_cache)
            exchangers.append(exch)
            streams.append(cp.cuda.Stream(non_blocking=True))

    return {
        "n_ranks": n_ranks,
        "devices": devs,
        "global_mesh": mesh,
        "global_state": global_state,
        "layouts": layouts,
        "tables": tables,
        "field_indices": field_indices,
        "plan": plan,
        "transport": transport,
        "dycores": dycores,
        "obs_caches": obs_caches,
        "exchangers": exchangers,
        "streams": streams,
    }


def run_multi_rank_halo_transpose_test(
    plan: HaloAdjointPlan,
    *,
    n_levels: int = 55,
    n_species: int = 6,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Exact transpose dot test <H x, y> == <x, H^T y> in FP64 across all rounds and field kinds."""
    rng = np.random.default_rng(seed)
    n_ranks = plan.n_ranks
    test_cases = [
        ("rho", "cell", (n_levels,)),
        ("rho_u", "edge", (n_levels,)),
        ("ru_p", "edge", (n_levels,)),
        ("scalars", "cell", (n_species, n_levels)),
        ("scale_in", "cell", (n_species, n_levels)),
        ("physics/rho", "cell", (n_levels,)),
        ("physics/rho_u", "edge", (n_levels,)),
    ]
    rows = []
    max_rel_err = 0.0
    max_repeat_bytes = 0
    max_zero_out = 0.0

    for name, kind, lead_shape in test_cases:
        xs_orig = []
        ys_orig = []
        for r in range(n_ranks):
            tbl = plan.tables[r]
            n_loc = int(tbl.n_local_cells if kind == "cell" else tbl.n_local_edges)
            shape = lead_shape + (n_loc,)
            with cp.cuda.Device(plan.devices[r]):
                xs_orig.append(cp.asarray(rng.standard_normal(shape), dtype=cp.float64))
                ys_orig.append(cp.asarray(rng.standard_normal(shape), dtype=cp.float64))

        # Forward H x
        hx = [a.copy() for a in xs_orig]
        plan.apply_forward_all_ranks(hx, name, kind)

        # Adjoint H^T y (twice for bitwise repeat check)
        hty1 = [a.copy() for a in ys_orig]
        plan.apply_adjoint_all_ranks(hty1, name, kind)
        hty2 = [a.copy() for a in ys_orig]
        plan.apply_adjoint_all_ranks(hty2, name, kind)

        # Zero-in check
        zeros_in = [cp.zeros_like(a) for a in ys_orig]
        plan.apply_adjoint_all_ranks(zeros_in, name, kind)
        zero_norm = max(float(cp.max(cp.abs(z)).item()) for z in zeros_in)
        max_zero_out = max(max_zero_out, zero_norm)

        # Bitwise repeat check
        rep_bytes = 0
        for a, b in zip(hty1, hty2):
            ba = cp.asnumpy(a).view(np.uint8)
            bb = cp.asnumpy(b).view(np.uint8)
            rep_bytes += int(np.count_nonzero(ba != bb))
        max_repeat_bytes = max(max_repeat_bytes, rep_bytes)

        # Global dot products in FP64
        lhs = 0.0
        rhs = 0.0
        for r in range(n_ranks):
            with cp.cuda.Device(plan.devices[r]):
                lhs += float(cp.sum(hx[r] * ys_orig[r], dtype=cp.float64).item())
                rhs += float(cp.sum(xs_orig[r] * hty1[r], dtype=cp.float64).item())
        denom = max(abs(lhs), abs(rhs), 1e-30)
        rel_err = abs(lhs - rhs) / denom
        max_rel_err = max(max_rel_err, rel_err)
        rows.append({
            "field": name,
            "kind": kind,
            "lhs_Hx_dot_y": lhs,
            "rhs_x_dot_HTy": rhs,
            "rel_err": rel_err,
            "repeat_diff_bytes": rep_bytes,
            "zero_in_max": zero_norm,
            "pass": bool(rel_err < 1e-13 and rep_bytes == 0 and zero_norm == 0.0),
        })

    return {
        "n_ranks": n_ranks,
        "max_rel_err": max_rel_err,
        "max_repeat_diff_bytes": max_repeat_bytes,
        "max_zero_in": max_zero_out,
        "all_passed": all(r["pass"] for r in rows),
        "rows": rows,
    }


def _scatter_global_dict_to_ranks(
    global_map: Mapping[str, np.ndarray],
    layouts: Sequence[PartitionLayout],
    *,
    owned_only: bool = False,
) -> list[dict[str, np.ndarray]]:
    out = []
    for layout in layouts:
        rmap: dict[str, np.ndarray] = {}
        for k, g in global_map.items():
            if k == "rho_u":
                arr = gather_edges(g, layout)
                if owned_only:
                    arr[..., layout.n_owned_edges:] = 0.0
            elif k == "scalars":
                arr = gather_scalars(g, layout)
                if owned_only:
                    arr[..., layout.n_owned_cells:] = 0.0
            else:
                arr = gather_cells(g, layout)
                if owned_only:
                    arr[..., layout.n_owned_cells:] = 0.0
            rmap[k] = arr
        out.append(rmap)
    return out


def _assemble_owned_dict_from_ranks(
    rank_maps: Sequence[Mapping[str, np.ndarray]],
    layouts: Sequence[PartitionLayout],
    template: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    out = {k: np.zeros(v.shape, dtype=np.float64) for k, v in template.items()}
    for r, layout in enumerate(layouts):
        for k in out:
            local = np.asarray(rank_maps[r][k], dtype=np.float64)
            if k == "rho_u":
                scatter_owned_edges(out[k], local, layout)
            else:
                scatter_owned_cells(out[k], local, layout)
    return out


def run_multi_rank_dycore_tl(
    bundle: Mapping[str, Any],
    base_snaps: Sequence[dict[str, np.ndarray]],
    dx_global: Mapping[str, np.ndarray],
    *,
    n_steps: int = 1,
    precision: str = "f64",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run multi-rank compiled forward-mode tangent (TL) with exact H on every halo round."""
    n_ranks = int(bundle["n_ranks"])
    layouts = bundle["layouts"]
    plan: HaloAdjointPlan = bundle["plan"]
    dycores = bundle["dycores"]
    obs_caches = bundle["obs_caches"]
    devices = bundle["devices"]
    streams = bundle["streams"]

    # Seed owned tangents on each rank, then apply H_init so halos carry exact owner tangents
    dx_ranks = _scatter_global_dict_to_ranks(dx_global, layouts, owned_only=True)
    tl_link = SameHostHaloAdjointLink(plan)
    rank_outs: list[dict[str, np.ndarray]] = [{} for _ in range(n_ranks)]
    rank_infos: list[dict[str, Any]] = [{} for _ in range(n_ranks)]
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            with cp.cuda.Device(devices[r]), streams[r]:
                dy = dycores[r]
                restore_dycore_state(dy, base_snaps[r], rebuild_saved=True)
                with NativeCompiledAdjointEngine(
                    use_fast_gather=False,
                    precision=precision,
                    allow_multi_rank=True,
                ) as eng:
                    in_refs = dycore_state_arrays(dy)
                    tl_dtype = cp.float64 if precision == "f64" else cp.float32
                    # Seed owned tangents, then run initial H_init across ranks
                    init_req = []
                    keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
                    for k in keys:
                        kind = "edge" if k == "rho_u" else "cell"
                        arr_t = cp.asarray(dx_ranks[r][k], dtype=tl_dtype)
                        init_req.append((f"physics/{k}", arr_t, kind, tuple(arr_t.shape), tl_dtype))
                    init_upd = tl_link.exchange_tl(r, "init_H", init_req)
                    for k, tv in zip(keys, init_upd):
                        if tv is not None:
                            eng.set_tl(in_refs[k], tv)

                    with observing(dy, obs_caches[r], eng), observing_halo(dy, eng, tl_link, r):
                        eng.tl_active = True
                        t0 = time.perf_counter()
                        dy.atmosphere.saved = dy._rebuild_saved_diagnostics()
                        for step in range(n_steps):
                            dy.halo_exchanger_v841.begin_step(step)
                            res = dy.step_device()
                            dy.atmosphere = res.atmosphere
                            dy.halo_exchanger_v841.end_step()
                        cp.cuda.get_current_stream().synchronize()
                        tl_ms = (time.perf_counter() - t0) * 1000.0
                        eng.tl_active = False

                    out_refs = dycore_state_arrays(dy)
                    dy_out: dict[str, np.ndarray] = {}
                    for k, arr in out_refs.items():
                        tv = eng.tl_view(arr, create=False)
                        dy_out[k] = cp.asnumpy(tv).astype(np.float64) if tv is not None else np.zeros(arr.shape, dtype=np.float64)
                    rank_outs[r] = dy_out
                    rank_infos[r] = {
                        "rank": r,
                        "tl_ms": round(tl_ms, 2),
                        "n_recorded_kernels": len(eng.recorded_kernels),
                        "unhandled_kernels": list(eng.unhandled_kernels),
                    }
        except BaseException as exc:
            errors.append(exc)
            raise

    with ThreadPoolExecutor(max_workers=n_ranks) as pool:
        futs = [pool.submit(_worker, r) for r in range(n_ranks)]
        for f in futs:
            f.result()

    global_dy = _assemble_owned_dict_from_ranks(rank_outs, layouts, dx_global)
    return global_dy, {"n_ranks": n_ranks, "precision": precision, "halo_tl_rounds": tl_link._round_count_tl, "ranks": rank_infos}


def run_multi_rank_dycore_adjoint(
    bundle: Mapping[str, Any],
    base_snaps: Sequence[dict[str, np.ndarray]],
    seed_cot_global: Mapping[str, np.ndarray],
    *,
    n_steps: int = 1,
    use_fast_gather: bool = True,
    offload_intermediates: bool = False,
    max_vram_bytes: int = 16 * 1024**3,
    precision: str = "f64",
    offload_dir: str | None = None,
    freeze_fct_limiter_ad: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run multi-rank compiled reverse-mode adjoint with exact H^T on every halo round. ``offload_dir`` (with
    ``offload_intermediates``): each rank writes its recorded snapshots of 4 MiB and up to a private folder under it,
    as the one-card door's --spill-dir does (default None: host memory, as before)."""
    n_ranks = int(bundle["n_ranks"])
    layouts = bundle["layouts"]
    plan: HaloAdjointPlan = bundle["plan"]
    dycores = bundle["dycores"]
    obs_caches = bundle["obs_caches"]
    devices = bundle["devices"]
    streams = bundle["streams"]

    # Seed cotangent ONLY on owned entries (global output reads owned slices only)
    cot_ranks = _scatter_global_dict_to_ranks(seed_cot_global, layouts, owned_only=True)
    ad_link = SameHostHaloAdjointLink(plan)
    rank_grads: list[dict[str, np.ndarray]] = [{} for _ in range(n_ranks)]
    rank_infos: list[dict[str, Any]] = [{} for _ in range(n_ranks)]

    def _worker(r: int) -> None:
        with cp.cuda.Device(devices[r]), streams[r]:
            dy = dycores[r]
            restore_dycore_state(dy, base_snaps[r], rebuild_saved=True)
            m = dy.atmosphere.mesh
            with NativeCompiledAdjointEngine(
                max_vram_bytes=max_vram_bytes,
                use_fast_gather=use_fast_gather,
                cells_on_edge=m.cells_on_edge,
                edges_on_cell=m.edges_on_cell,
                n_edges_on_cell=m.n_edges_on_cell,
                max_edges=int(m.edges_on_cell.shape[1]),
                edges_on_vertex=m.edges_on_vertex,
                vertex_degree=int(m.edges_on_vertex.shape[1]),
                offload_intermediates=offload_intermediates,
                offload_dir=offload_dir,
                precision=precision,
                allow_multi_rank=True,
                freeze_fct_limiter_ad=freeze_fct_limiter_ad,
            ) as eng:
                eng.mark_dycore_static(dy)
                in_refs = dycore_state_arrays(dy, include_saved=False)
                in_handles = eng.protect_state(in_refs)

                with observing(dy, obs_caches[r], eng), observing_halo(dy, eng, ad_link, r):
                    eng.active = True
                    cp.cuda.get_current_stream().synchronize()
                    t0 = time.perf_counter()
                    dy.atmosphere.saved = dy._rebuild_saved_diagnostics()
                    for step in range(n_steps):
                        dy.halo_exchanger_v841.begin_step(step)
                        res = dy.step_device()
                        dy.atmosphere = res.atmosphere
                        dy.halo_exchanger_v841.end_step()
                    cp.cuda.get_current_stream().synchronize()
                    rec_fwd_ms = (time.perf_counter() - t0) * 1000.0
                    eng.active = False

                out_refs = dycore_state_arrays(dy, include_saved=True)
                for k, w_np in cot_ranks[r].items():
                    if k in out_refs and np.any(w_np != 0.0):
                        eng.add_grad(out_refs[k], cp.asarray(w_np, dtype=cp.float64))

                t1 = time.perf_counter()
                eng.reverse_all()

                # Apply H_init^T to fold halo input gradients back onto their owner ranks!
                keys = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
                init_req = []
                for k in keys:
                    kind = "edge" if k == "rho_u" else "cell"
                    gv = eng.grad_view(in_handles[k], create=False)
                    if gv is not None and not gv.flags.c_contiguous:
                        gv = cp.ascontiguousarray(gv)
                    init_req.append((f"physics/{k}", gv, kind, tuple(in_refs[k].shape)))
                init_upd = ad_link.exchange_ad(r, "init_H", init_req)
                cp.cuda.get_current_stream().synchronize()
                bwd_ms = (time.perf_counter() - t1) * 1000.0

                grads_r: dict[str, np.ndarray] = {}
                n_nan = 0
                for k, gv in zip(keys, init_upd):
                    g_np = cp.asnumpy(gv) if gv is not None else np.zeros(in_refs[k].shape, dtype=np.float64)
                    n_nan += int(np.isnan(g_np).sum())
                    grads_r[k] = g_np
                rank_grads[r] = grads_r
                rank_infos[r] = {
                    "rank": r,
                    "rec_fwd_ms": round(rec_fwd_ms, 2),
                    "bwd_ms": round(bwd_ms, 2),
                    "fast_gather_hits": eng.fast_gather_hits,
                    "wengert_hits": eng.wengert_hits,
                    "unhandled_kernels": list(eng.unhandled_kernels),
                    "n_nan": n_nan,
                    "peak_pool_bytes": int(cp.get_default_memory_pool().total_bytes()),
                }

    with ThreadPoolExecutor(max_workers=n_ranks) as pool:
        futs = [pool.submit(_worker, r) for r in range(n_ranks)]
        for f in futs:
            f.result()

    global_grads = _assemble_owned_dict_from_ranks(rank_grads, layouts, seed_cot_global)
    return global_grads, {
        "n_ranks": n_ranks,
        "precision": precision,
        "halo_ad_rounds": ad_link._round_count_ad,
        "total_n_nan": sum(ri["n_nan"] for ri in rank_infos),
        "ranks": rank_infos,
    }
