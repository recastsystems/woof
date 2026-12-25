#!/usr/bin/env python3
"""WOOF-RDA Multi-GPU Domain-Decomposed Inner-Physics Compiled-Adjoint 4D-Var Engine.

Splits ONE 4D-Var member across P GPUs (e.g. 4 or 8 GPUs) so every GPU holds ONLY its
owned + halo MPAS Voronoi slice (nCells_local, nEdges_local, nVertices_local):
  - Per-card memory scales down about 1/P. Measured on the builder's 8 Dec build: 531,579 cells on
    4x 96 GB cards at 58.51 GiB per card (one 15-minute window); fitted from that run: about 1.63M cells
    on 8x 96 GB cards with the tape on the cards (1.50M-cell 3 km CONUS at about 80 GiB per card).
  - Multi-process architecture (1 worker process per GPU, zero Python GIL contention,
    zero cross-device CuPy/TEMPO cache collisions).
  - Pure-FP32 (0 .f64 PTX on sm_120/sm_103) pinned-DMA /dev/shm halo transport (H) and
    exact deterministic linear transpose (H^T: gather halo cotangents -> zero halos ->
    ascending-peer scatter-add onto owners, zero atomicAdd).
  - Exact distributed MultiScaleMpasB (halo-exchanged symmetric Voronoi graph diffusion
    per pass -> bitwise identical to single-GPU B^{1/2}, strictly self-adjoint, ZERO seams).
  - Exact distributed Spherical/Regional SynopticCoarseB & Surface2DCoarseB (replicated
    compact global coarse control + allreduce_sum adjoint -> ZERO seams).
  - Owned-cell observation partitioning (each global obs owned by exactly 1 rank, global
    Jo summed via allreduce_sum_f64, halo obs cotangents folded back onto owners by H^T).
  - Exact distributed preconditioned L-BFGS (lockstep identical across all P ranks).
  - Rank-0 owned-cell/owned-edge gather + seam-free global analysis NetCDF write-back.
"""
from __future__ import annotations

import contextlib
import ctypes
import datetime as dt
import json
import math
import mmap
import multiprocessing as mp
import os
import pickle
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import cupy as cp
import netCDF4 as nc
import numpy as np

from ..det_scatter import BilinearCoarseTranspose, add_at
from .compiled_hrrrv5_model import CP, CV, GAMMA, P0, PROG_KEYS, RCP, RD, RVORD
from .inner_physics_model import FULL_PROG_KEYS
from ..window_steps import (
    WindowUnstableError, at_step, plan_window_steps, regional_slot_steps, run_stepping_down, validate_observation_steps,
)
from .inner_physics_control_and_obs import eval_all7_inner_physics_extra_obs
from .column_guard import guard_name, install as install_guards, receipt as guard_receipt
from .step_limits import StepLayout, block_preconditioner, cap_step, clip_gradient, step_lengths
from .global_vr_support import (
    EARTH_RADIUS_KM,
    _build_active_fibonacci_nodes,
    _build_focus_box_fibonacci_nodes,
    _build_symmetric_spherical_kernel,
    apply_radar_taper_weights,
    compute_cell_dx_km,
    compute_storm_scale_taper,
    detect_mesh_topology,
    latlon_to_unit_xyz,
    spans_dateline_or_high_lat,
    named_spread_weights,
    smooth_interp_weights,
    surface_smoother,
    unit_xyz_to_latlon,
)
from .obs_and_b_gpu import (
    ControlConfig,
    EchoKinds,
    NexradCloudRhSlotObs,
    coupled_rain_number,
    eval_prog_state_obs_and_cotangent,
)
from .lbfgs_solver import first_pass_control, start_vector
from .obs_norm import compute_obs_count_norm_factors, resolve_obs_norm_scales
from .storm_rules import storm_rules
from .analysis_writer import WholeMeshWriter, write_analysis, write_corrected_boundaries


# =============================================================================
# 1. PURE-FP32 (0 .f64 PTX) HALO & DISTRIBUTED GRAPH DIFFUSION CUDA KERNELS
# =============================================================================

_HALO_F32_CUDA = r"""
// Pure FP32 halo gather / scatter-overwrite / zero / scatter-add kernels (0 .f64 PTX).
// Supports both padded (extent + 1) and unpadded (extent) trailing dimensions natively!

extern "C" __global__ void halo_gather_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const long long* __restrict__ idx,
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
    float* __restrict__ dst,
    const float* __restrict__ src,
    const long long* __restrict__ idx,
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

extern "C" __global__ void halo_zero_f32(
    float* __restrict__ arr,
    const long long* __restrict__ idx,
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
        arr[row * n_cols + col] = 0.0f;
    }
}

extern "C" __global__ void halo_scatter_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const long long* __restrict__ idx,
    const long long n_rows,
    const long long n_dst_cols,
    const long long n_idx)
{
    // Safe without atomicAdd: send_idx[p, r] is strictly injective per peer r,
    // and peers are accumulated sequentially in strictly ascending rank order.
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

// Row-major (nCells, nVert) leading-dimension halo kernels for DistributedMultiScaleMpasB:
extern "C" __global__ void halo_gather_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const long long* __restrict__ idx,
    const long long n_idx,
    const long long n_cols)
{
    const long long total = n_idx * n_cols;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long m = q / n_cols;
        const long long k = q - m * n_cols;
        const long long row = idx[m];
        dst[q] = src[row * n_cols + k];
    }
}

extern "C" __global__ void halo_scatter_rows_overwrite_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const long long* __restrict__ idx,
    const long long n_idx,
    const long long n_cols)
{
    const long long total = n_idx * n_cols;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long m = q / n_cols;
        const long long k = q - m * n_cols;
        const long long row = idx[m];
        dst[row * n_cols + k] = src[q];
    }
}

extern "C" __global__ void halo_zero_rows_f32(
    float* __restrict__ arr,
    const long long* __restrict__ idx,
    const long long n_idx,
    const long long n_cols)
{
    const long long total = n_idx * n_cols;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long m = q / n_cols;
        const long long k = q - m * n_cols;
        const long long row = idx[m];
        arr[row * n_cols + k] = 0.0f;
    }
}

extern "C" __global__ void halo_scatter_rows_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const long long* __restrict__ idx,
    const long long n_idx,
    const long long n_cols)
{
    const long long total = n_idx * n_cols;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long q = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
         q < total; q += stride) {
        const long long m = q / n_cols;
        const long long k = q - m * n_cols;
        const long long row = idx[m];
        dst[row * n_cols + k] += src[q];
    }
}

// Symmetric normalized graph diffusion on OWNED cells ONLY (reads owned + ring-1 halo cells!).
// Bitwise identical to global mpas_sym_diffuse_h_f32 on owned cells -> ZERO partition seams!
extern "C" __global__ void mpas_sym_diffuse_h_owned_f32(
    const int nOwnedCells,
    const int nLocalCells,
    const int nVert,
    const int maxEdges,
    const int* __restrict__ cellsOnCell,     // 0-based local ids, -1 for open boundary
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ invSqrtDeg,    // GLOBAL 1/sqrt(deg) sliced to local cells
    const float* __restrict__ bdyWeight,     // GLOBAL bdyWeight sliced to local cells
    const float alpha,
    const float* __restrict__ x_in,          // (nLocalCells, nVert) with fresh ring-1 halo!
    float* __restrict__ x_out                // (nLocalCells, nVert) written on 0..nOwnedCells-1
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int total = nOwnedCells * nVert;
    if (tid >= total) return;
    int i = tid / nVert;
    int k = tid - i * nVert;

    float wi = bdyWeight[i];
    if (wi <= 0.0f) {
        x_out[tid] = 0.0f;
        return;
    }
    float xi = x_in[tid] * wi;
    float isdi = invSqrtDeg[i];
    int ne = nEdgesOnCell[i];
    float acc = 0.0f;
    int base = i * maxEdges;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb >= 0 && nb < nLocalCells) {
            float wnb = bdyWeight[nb];
            if (wnb > 0.0f) {
                acc += (x_in[nb * nVert + k] * wnb) * (isdi * invSqrtDeg[nb]);
            }
        }
    }
    x_out[tid] = wi * ((1.0f - alpha) * xi + alpha * acc);
}
"""

_HALO_F32_MOD: Optional[cp.RawModule] = None


def get_halo_f32_mod() -> cp.RawModule:
    global _HALO_F32_MOD
    if _HALO_F32_MOD is None:
        _HALO_F32_MOD = cp.RawModule(
            code=_HALO_F32_CUDA,
            options=("--std=c++17",),
            backend="nvrtc",
        )
    return _HALO_F32_MOD


def _grid_1d(total: int, block: int = 256) -> Tuple[Tuple[int], Tuple[int]]:
    blocks = max(1, min(65535, (int(total) + block - 1) // block))
    return (blocks,), (block,)


# =============================================================================
# 2. LOCK-FREE /dev/shm PINNED-DMA HALO & COLLECTIVE COMMUNICATOR
# =============================================================================

_CTRL_PAGE_BYTES = 4096
_PEER_HDR_BYTES = 64
_PEER_HDR_STRUCT = struct.Struct("=QQ")  # (n_bytes, has_data_or_mask)
_COLL_HDR_BYTES = 64
_COLL_HDR_STRUCT = struct.Struct("=Q")   # n_bytes
_GPU_FLAG_SPACING = 128                  # cacheline-isolated uint32 GPU flags
_CUDA_WAIT_GEQ = 0x0                     # CU_STREAM_WAIT_VALUE_GEQ
_MIN_PEER_BYTES = 64 * 1024 * 1024       # >= 64 MiB/slot for batched multi-field rounds


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


class _CudaStreamMemOps:
    """Minimal libcuda.so.1 driver wrapper for GPU-side cuStreamWaitValue32/cuStreamWriteValue32."""

    def __init__(self) -> None:
        cuda = ctypes.CDLL("libcuda.so.1")

        def _sym(*names: str):
            for nm in names:
                fn = getattr(cuda, nm, None)
                if fn is not None:
                    return fn
            raise OSError(f"libcuda.so.1 missing {names}")

        self._wait = _sym("cuStreamWaitValue32_v2", "cuStreamWaitValue32")
        self._wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self._write = _sym("cuStreamWriteValue32_v2", "cuStreamWriteValue32")
        self._write.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        # The unversioned legacy entry writes a 32-bit device address.
        self._dev_ptr = _sym("cuMemHostGetDevicePointer_v2")
        self._dev_ptr.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]

    def wait_geq(self, stream: Any, dev_addr: int, value: int) -> None:
        code = self._wait(
            ctypes.c_void_p(int(stream.ptr)),
            ctypes.c_uint64(int(dev_addr)),
            ctypes.c_uint32(int(value)),
            ctypes.c_uint(_CUDA_WAIT_GEQ),
        )
        if code:
            raise RuntimeError(f"cuStreamWaitValue32 failed with CUDA driver error {code}")

    def write_value(self, stream: Any, dev_addr: int, value: int) -> None:
        code = self._write(
            ctypes.c_void_p(int(stream.ptr)),
            ctypes.c_uint64(int(dev_addr)),
            ctypes.c_uint32(int(value)),
            ctypes.c_uint(0),
        )
        if code:
            raise RuntimeError(f"cuStreamWriteValue32 failed with CUDA driver error {code}")

    def mapped_device_ptr(self, host_addr: int) -> int:
        ptr = ctypes.c_uint64()
        code = self._dev_ptr(ctypes.byref(ptr), ctypes.c_void_p(int(host_addr)), ctypes.c_uint(0))
        if code:
            raise RuntimeError(f"cuMemHostGetDevicePointer failed with CUDA driver error {code}")
        return int(ptr.value)


def _mmap_file(path: Path, nbytes: int, *, create: bool = False) -> Tuple[int, mmap.mmap, int]:
    flags = (os.O_RDWR | os.O_CREAT | os.O_TRUNC) if create else os.O_RDWR
    fd = os.open(str(path), flags, 0o600)
    if create:
        os.ftruncate(fd, nbytes)
    mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    buf = (ctypes.c_char * nbytes).from_buffer(mm)
    addr = ctypes.addressof(buf)
    return fd, mm, addr


def init_shm_comm_dir(
    shm_dir: Path,
    n_ranks: int,
    peers_by_rank: Sequence[Sequence[int]],
    *,
    max_peer_bytes: int = 64 * 1024 * 1024,
    max_coll_slot_bytes: int = 8 * 1024 * 1024,
) -> Dict[str, Any]:
    """Pre-create all shared-memory backing files before worker processes spawn."""
    shm_dir.mkdir(parents=True, exist_ok=True)
    n_ranks_i = int(n_ranks)
    eff_peer_bytes = max(int(max_peer_bytes), _MIN_PEER_BYTES)

    # Control page (abort + per-rank arrival + release)
    fd, mm, _ = _mmap_file(shm_dir / "ctrl.bin", _CTRL_PAGE_BYTES, create=True)
    mm[:_CTRL_PAGE_BYTES] = b"\x00" * _CTRL_PAGE_BYTES
    mm.close()
    os.close(fd)

    # GPU-side flag page for zero-CPU-barrier cuStreamWriteValue32 / cuStreamWaitValue32 signaling
    raw_flag_bytes = 2 * n_ranks_i * n_ranks_i * _GPU_FLAG_SPACING
    gpu_flags_bytes = max(4096, ((raw_flag_bytes + 4095) // 4096) * 4096)
    fd, mm, _ = _mmap_file(shm_dir / "gpu_flags.bin", gpu_flags_bytes, create=True)
    mm[:gpu_flags_bytes] = b"\x00" * gpu_flags_bytes
    mm.close()
    os.close(fd)

    # Collective ring (2 slots x n_ranks x (hdr + max_coll_slot_bytes))
    coll_slot_stride = _COLL_HDR_BYTES + int(max_coll_slot_bytes)
    coll_total = 2 * n_ranks_i * coll_slot_stride
    fd, mm, _ = _mmap_file(shm_dir / "coll.bin", coll_total, create=True)
    mm.close()
    os.close(fd)

    # Peer halo buffers (2 slots per directed peer pair for double-buffered flip-flop!)
    peer_slot_stride = _PEER_HDR_BYTES + eff_peer_bytes
    peer_total = 2 * peer_slot_stride
    for r in range(n_ranks_i):
        for p in peers_by_rank[r]:
            fd, mm, _ = _mmap_file(shm_dir / f"peer_{r}_{int(p)}.bin", peer_total, create=True)
            mm.close()
            os.close(fd)

    return {
        "shm_dir": str(shm_dir),
        "n_ranks": n_ranks_i,
        "peers_by_rank": [list(int(p) for p in ps) for ps in peers_by_rank],
        "max_peer_bytes": eff_peer_bytes,
        "max_coll_slot_bytes": int(max_coll_slot_bytes),
        "gpu_flags_bytes": int(gpu_flags_bytes),
    }


def abort_shm_comm_dir(shm_dir: Path | str) -> None:
    """Raise the abort flag of the ShmComm in shm_dir from outside its ranks (the driver, when a rank failed): every
    rank waiting in a host-side barrier stops at once with "Peer rank signaled abort". Ranks waiting on the card (a
    stream on a flag of the failed rank) do not see it; the driver ends those (woof_rda.ranks.run_ranks)."""
    p = Path(shm_dir) / "ctrl.bin"
    try:
        fd = os.open(str(p), os.O_RDWR)
    except OSError:
        return
    try:
        with mmap.mmap(fd, _CTRL_PAGE_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE) as mm:
            struct.pack_into("=Q", mm, 0, 1)   # ShmComm._abort_addr is the first word of the control page
            mm.flush()
    finally:
        os.close(fd)


class ShmComm:
    """Fast multi-process /dev/shm pinned-DMA halo + collective communicator.

    Supports both:
      - Zero-CPU-barrier GPU-side signaling (`cuStreamWriteValue32` / `cuStreamWaitValue32`
        on mapped pinned `gpu_flags.bin`), controlled by `WOOF_HALO_GPU_FLAGS=1` (default ON).
      - Lock-free CPU atomic barrier fallback (`WOOF_HALO_GPU_FLAGS=0` or driver fallback).
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        rank: int,
        *,
        register_cuda_pinned: bool = True,
        timeout_s: float = 300.0,
    ) -> None:
        from woof.hex.partition_p2p_ipc_v841 import AtomicU64Ops

        self.shm_dir = Path(spec["shm_dir"])
        self.rank = int(rank)
        self.n_ranks = int(spec["n_ranks"])
        self.peers_by_rank: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(sorted(int(p) for p in ps)) for ps in spec["peers_by_rank"]
        )
        self.peers: Tuple[int, ...] = self.peers_by_rank[self.rank]
        self.max_peer_bytes = int(spec["max_peer_bytes"])
        self.max_coll_slot_bytes = int(spec["max_coll_slot_bytes"])
        self.timeout_s = float(timeout_s)
        self._ops = AtomicU64Ops()
        self._closed = False
        self._barrier_seq = 0
        self._peer_slot = 0
        self._coll_slot = 0
        self._fds: List[int] = []
        self._mmaps: List[mmap.mmap] = []
        self._pinned_ptrs: List[int] = []

        # Map control page
        fd, mm, addr = _mmap_file(self.shm_dir / "ctrl.bin", _CTRL_PAGE_BYTES, create=False)
        self._fds.append(fd)
        self._mmaps.append(mm)
        self._ctrl_mm = mm
        self._ctrl_addr = addr
        self._abort_addr = addr
        self._arrived_addrs = [addr + 64 * (1 + r) for r in range(self.n_ranks)]
        self._release_addr = addr + 64 * (1 + self.n_ranks)

        # Map collective buffer
        self._coll_stride = _COLL_HDR_BYTES + self.max_coll_slot_bytes
        coll_total = 2 * self.n_ranks * self._coll_stride
        fd, mm, addr = _mmap_file(self.shm_dir / "coll.bin", coll_total, create=False)
        self._fds.append(fd)
        self._mmaps.append(mm)
        self._coll_mm = mm
        self._coll_addr = addr

        # Map peer send/recv buffers (with optional cudaHostRegister for pinned PCIe DMA!)
        self._peer_stride = _PEER_HDR_BYTES + self.max_peer_bytes
        peer_total = 2 * self._peer_stride
        self._send_mm: Dict[int, mmap.mmap] = {}
        self._send_addr: Dict[int, int] = {}
        self._recv_mm: Dict[int, mmap.mmap] = {}
        self._recv_addr: Dict[int, int] = {}

        for p in self.peers:
            fd_s, mm_s, addr_s = _mmap_file(self.shm_dir / f"peer_{self.rank}_{p}.bin", peer_total, create=False)
            self._fds.append(fd_s)
            self._mmaps.append(mm_s)
            self._send_mm[p] = mm_s
            self._send_addr[p] = addr_s
            if register_cuda_pinned:
                self._try_host_register(addr_s, peer_total, flags=1)

            fd_r, mm_r, addr_r = _mmap_file(self.shm_dir / f"peer_{p}_{self.rank}.bin", peer_total, create=False)
            self._fds.append(fd_r)
            self._mmaps.append(mm_r)
            self._recv_mm[p] = mm_r
            self._recv_addr[p] = addr_r
            if register_cuda_pinned:
                self._try_host_register(addr_r, peer_total, flags=1)

        # Map GPU-side stream memory-op flag page (optional, default ON when WOOF_HALO_GPU_FLAGS=1)
        self.gpu_flags_ready: bool = False
        self._cuda_memops: Optional[_CudaStreamMemOps] = None
        self._ready_out_dev: Dict[int, int] = {}
        self._consumed_out_dev: Dict[int, int] = {}
        self._ready_in_dev: Dict[int, int] = {}
        self._consumed_in_dev: Dict[int, int] = {}
        flags_path = self.shm_dir / "gpu_flags.bin"
        if register_cuda_pinned and _env_flag("WOOF_HALO_GPU_FLAGS", True) and flags_path.is_file():
            try:
                raw_flag_bytes = 2 * self.n_ranks * self.n_ranks * _GPU_FLAG_SPACING
                gpu_flags_bytes = int(spec.get("gpu_flags_bytes", max(4096, ((raw_flag_bytes + 4095) // 4096) * 4096)))
                fd_f, mm_f, addr_f = _mmap_file(flags_path, gpu_flags_bytes, create=False)
                self._fds.append(fd_f)
                self._mmaps.append(mm_f)
                # Portable (1) | Mapped (2) so GPU streams read/write directly over PCIe/host-mapped memory
                cp.cuda.runtime.hostRegister(int(addr_f), int(gpu_flags_bytes), 1 | 2)
                self._pinned_ptrs.append(int(addr_f))
                memops = _CudaStreamMemOps()
                dev_base = memops.mapped_device_ptr(int(addr_f))
                for p in self.peers:
                    e_out = self.rank * self.n_ranks + p
                    e_in = p * self.n_ranks + self.rank
                    self._ready_out_dev[p] = dev_base + (2 * e_out + 0) * _GPU_FLAG_SPACING
                    self._consumed_out_dev[p] = dev_base + (2 * e_out + 1) * _GPU_FLAG_SPACING
                    self._ready_in_dev[p] = dev_base + (2 * e_in + 0) * _GPU_FLAG_SPACING
                    self._consumed_in_dev[p] = dev_base + (2 * e_in + 1) * _GPU_FLAG_SPACING
                self._cuda_memops = memops
                self.gpu_flags_ready = True
            except Exception as exc:
                self.gpu_flags_ready = False
                self._cuda_memops = None
                if self.rank == 0:
                    print(
                        f"[ShmComm] GPU stream mem-ops unavailable ({exc}); falling back to batched CPU barrier",
                        flush=True,
                    )

        self.comm_wall_s = 0.0
        self.barrier_count = 0

    def _try_host_register(self, ptr: int, nbytes: int, *, flags: int = 1) -> None:
        try:
            cp.cuda.runtime.hostRegister(int(ptr), int(nbytes), int(flags))
            self._pinned_ptrs.append(int(ptr))
        except Exception:
            if flags != 0:
                try:
                    cp.cuda.runtime.hostRegister(int(ptr), int(nbytes), 0)
                    self._pinned_ptrs.append(int(ptr))
                except Exception:
                    pass

    def signal_abort(self) -> None:
        try:
            self._ops.store_release(self._abort_addr, 1)
        except Exception:
            pass

    def _check_abort(self) -> None:
        if self._ops.load_acquire(self._abort_addr) != 0:
            raise RuntimeError(f"[rank {self.rank}] Peer rank signaled abort on ShmComm")

    def barrier(self) -> None:
        """Sense-reversing lock-free atomic barrier with abort detection."""
        t0 = time.perf_counter()
        self._barrier_seq += 1
        seq = self._barrier_seq
        self._ops.store_release(self._arrived_addrs[self.rank], seq)
        deadline = time.monotonic() + self.timeout_s
        spins = 0
        if self.rank == 0:
            for r in range(1, self.n_ranks):
                a_addr = self._arrived_addrs[r]
                while self._ops.load_acquire(a_addr) < seq:
                    spins += 1
                    if (spins & 1023) == 0:
                        self._check_abort()
                        if time.monotonic() > deadline:
                            self.signal_abort()
                            raise TimeoutError(f"[rank 0] ShmComm barrier timeout waiting for rank {r} at seq={seq}")
                        time.sleep(0.0001)
            self._ops.store_release(self._release_addr, seq)
        else:
            rel_addr = self._release_addr
            while self._ops.load_acquire(rel_addr) < seq:
                spins += 1
                if (spins & 1023) == 0:
                    self._check_abort()
                    if time.monotonic() > deadline:
                        self.signal_abort()
                        raise TimeoutError(f"[rank {self.rank}] ShmComm barrier timeout waiting for release at seq={seq}")
                    time.sleep(0.0001)
        self.barrier_count += 1
        self.comm_wall_s += time.perf_counter() - t0

    def next_peer_slot(self) -> int:
        s = self._peer_slot
        self._peer_slot ^= 1
        return s

    # --- GPU-side stream memory-op signaling helpers (ZERO host sync / ZERO CPU barrier!) ---

    def gpu_wait_consumed(self, peer: int, stream: Any, target_gen: int) -> None:
        self._cuda_memops.wait_geq(stream, self._consumed_out_dev[peer], target_gen)

    def gpu_signal_ready(self, peer: int, stream: Any, gen: int) -> None:
        self._cuda_memops.write_value(stream, self._ready_out_dev[peer], gen)

    def gpu_wait_ready(self, peer: int, stream: Any, gen: int) -> None:
        self._cuda_memops.wait_geq(stream, self._ready_in_dev[peer], gen)

    def gpu_signal_consumed(self, peer: int, stream: Any, gen: int) -> None:
        self._cuda_memops.write_value(stream, self._consumed_in_dev[peer], gen)

    def send_peer_ptr_to_shm(self, peer: int, slot: int, dev_ptr: int, nbytes: int, stream: Any) -> None:
        if nbytes <= 0:
            return
        if nbytes > self.max_peer_bytes:
            raise ValueError(f"Halo packet {nbytes} B exceeds max_peer_bytes={self.max_peer_bytes} B")
        dst_ptr = self._send_addr[peer] + slot * self._peer_stride + _PEER_HDR_BYTES
        cp.cuda.runtime.memcpyAsync(
            dst_ptr, int(dev_ptr), int(nbytes), cp.cuda.runtime.memcpyDeviceToHost, int(stream.ptr)
        )

    def recv_peer_shm_to_ptr(self, peer: int, slot: int, dev_ptr: int, nbytes: int, stream: Any) -> None:
        if nbytes <= 0:
            return
        if nbytes > self.max_peer_bytes:
            raise ValueError(f"Recv halo packet {nbytes} B exceeds max_peer_bytes={self.max_peer_bytes} B")
        src_ptr = self._recv_addr[peer] + slot * self._peer_stride + _PEER_HDR_BYTES
        cp.cuda.runtime.memcpyAsync(
            int(dev_ptr), src_ptr, int(nbytes), cp.cuda.runtime.memcpyHostToDevice, int(stream.ptr)
        )

    def send_peer_gpu_to_shm(
        self,
        peer: int,
        slot: int,
        arr: Optional[cp.ndarray],
        stream: Any = None,
        *,
        hdr_flag: Optional[int] = None,
    ) -> None:
        base_off = slot * self._peer_stride
        mm = self._send_mm[peer]
        if arr is None or arr.nbytes == 0:
            _PEER_HDR_STRUCT.pack_into(mm, base_off, 0, 0 if hdr_flag is None else int(hdr_flag))
            return
        nbytes = int(arr.nbytes)
        if nbytes > self.max_peer_bytes:
            raise ValueError(f"Halo packet {nbytes} B exceeds max_peer_bytes={self.max_peer_bytes} B")
        _PEER_HDR_STRUCT.pack_into(mm, base_off, nbytes, 1 if hdr_flag is None else int(hdr_flag))
        dst_ptr = self._send_addr[peer] + base_off + _PEER_HDR_BYTES
        if stream is None:
            cp.cuda.runtime.memcpy(
                dst_ptr, int(arr.data.ptr), nbytes, cp.cuda.runtime.memcpyDeviceToHost
            )
        else:
            cp.cuda.runtime.memcpyAsync(
                dst_ptr, int(arr.data.ptr), nbytes, cp.cuda.runtime.memcpyDeviceToHost, int(stream.ptr)
            )

    def recv_peer_shm_to_gpu(
        self,
        peer: int,
        slot: int,
        dst_gpu: cp.ndarray,
        stream: Any = None,
    ) -> Tuple[bool, int]:
        base_off = slot * self._peer_stride
        mm = self._recv_mm[peer]
        nbytes, has_data = _PEER_HDR_STRUCT.unpack_from(mm, base_off)
        if not has_data or nbytes == 0:
            return False, 0
        if nbytes > int(dst_gpu.nbytes):
            raise ValueError(f"Recv halo packet {nbytes} B > dst buffer {dst_gpu.nbytes} B")
        src_ptr = self._recv_addr[peer] + base_off + _PEER_HDR_BYTES
        if stream is None:
            cp.cuda.runtime.memcpy(
                int(dst_gpu.data.ptr), src_ptr, nbytes, cp.cuda.runtime.memcpyHostToDevice
            )
        else:
            cp.cuda.runtime.memcpyAsync(
                int(dst_gpu.data.ptr), src_ptr, nbytes, cp.cuda.runtime.memcpyHostToDevice, int(stream.ptr)
            )
        return True, int(nbytes)

    def recv_peer_shm_header(self, peer: int, slot: int) -> Tuple[int, int]:
        base_off = slot * self._peer_stride
        return _PEER_HDR_STRUCT.unpack_from(self._recv_mm[peer], base_off)

    def _coll_offset(self, slot: int, r: int) -> int:
        return (slot * self.n_ranks + r) * self._coll_stride

    def allreduce_sum_f64(self, val: Any) -> Any:
        """Exact FP64 allreduce SUM across all ranks (scalar float or 1D/ND numpy/cupy array)."""
        is_scalar = isinstance(val, (int, float, np.floating, np.integer))
        is_cp = hasattr(val, "get") and callable(val.get)
        arr = np.asarray([float(val)], dtype=np.float64) if is_scalar else np.ascontiguousarray(
            val.get() if is_cp else val, dtype=np.float64
        )
        nbytes = int(arr.nbytes)
        if nbytes > self.max_coll_slot_bytes:
            raise ValueError(f"allreduce_sum_f64 payload {nbytes} > max_coll_slot_bytes={self.max_coll_slot_bytes}")
        slot = self._coll_slot
        self._coll_slot ^= 1
        off = self._coll_offset(slot, self.rank)
        _COLL_HDR_STRUCT.pack_into(self._coll_mm, off, nbytes)
        self._coll_mm[off + _COLL_HDR_BYTES : off + _COLL_HDR_BYTES + nbytes] = arr.tobytes()
        self.barrier()
        acc = np.zeros_like(arr, dtype=np.float64)
        for r in range(self.n_ranks):
            ro = self._coll_offset(slot, r)
            raw = memoryview(self._coll_mm)[ro + _COLL_HDR_BYTES : ro + _COLL_HDR_BYTES + nbytes]
            acc += np.frombuffer(raw, dtype=np.float64).reshape(arr.shape)
        self.barrier()
        if is_scalar:
            return float(acc[0])
        return cp.asarray(acc) if is_cp else acc

    def allreduce_sum_f32(self, arr: cp.ndarray) -> cp.ndarray:
        """Exact allreduce SUM of a CuPy FP32 array (accumulated in FP64 for determinism)."""
        np_in = np.ascontiguousarray(cp.asnumpy(arr), dtype=np.float32)
        nbytes = int(np_in.nbytes)
        if nbytes > self.max_coll_slot_bytes:
            # Chunk cleanly if ever larger than max_coll_slot_bytes
            flat = np_in.ravel()
            chunk_n = self.max_coll_slot_bytes // 4
            out_flat = np.empty_like(flat)
            for s0 in range(0, flat.size, chunk_n):
                s1 = min(flat.size, s0 + chunk_n)
                out_flat[s0:s1] = cp.asnumpy(self.allreduce_sum_f32(cp.asarray(flat[s0:s1])))
            return cp.asarray(out_flat.reshape(arr.shape), dtype=cp.float32)
        slot = self._coll_slot
        self._coll_slot ^= 1
        off = self._coll_offset(slot, self.rank)
        _COLL_HDR_STRUCT.pack_into(self._coll_mm, off, nbytes)
        self._coll_mm[off + _COLL_HDR_BYTES : off + _COLL_HDR_BYTES + nbytes] = np_in.tobytes()
        self.barrier()
        acc = np.zeros(np_in.shape, dtype=np.float64)
        for r in range(self.n_ranks):
            ro = self._coll_offset(slot, r)
            raw = memoryview(self._coll_mm)[ro + _COLL_HDR_BYTES : ro + _COLL_HDR_BYTES + nbytes]
            acc += np.frombuffer(raw, dtype=np.float32).reshape(np_in.shape)
        self.barrier()
        return cp.asarray(acc.astype(np.float32))

    def allgather_1d_f32(self, arr: cp.ndarray) -> np.ndarray:
        """Gather variable-length 1D FP32 arrays from all ranks onto all ranks (returns NumPy float32)."""
        np_in = np.ascontiguousarray(cp.asnumpy(arr).ravel(), dtype=np.float32)
        nbytes = int(np_in.nbytes)
        if nbytes > self.max_coll_slot_bytes:
            raise ValueError(f"allgather_1d_f32 payload {nbytes} > {self.max_coll_slot_bytes}")
        slot = self._coll_slot
        self._coll_slot ^= 1
        off = self._coll_offset(slot, self.rank)
        _COLL_HDR_STRUCT.pack_into(self._coll_mm, off, nbytes)
        if nbytes > 0:
            self._coll_mm[off + _COLL_HDR_BYTES : off + _COLL_HDR_BYTES + nbytes] = np_in.tobytes()
        self.barrier()
        parts = []
        for r in range(self.n_ranks):
            ro = self._coll_offset(slot, r)
            (nb,) = _COLL_HDR_STRUCT.unpack_from(self._coll_mm, ro)
            if nb > 0:
                raw = memoryview(self._coll_mm)[ro + _COLL_HDR_BYTES : ro + _COLL_HDR_BYTES + nb]
                parts.append(np.frombuffer(raw, dtype=np.float32).copy())
        self.barrier()
        return np.concatenate(parts) if parts else np.empty((0,), dtype=np.float32)

    def broadcast_obj(self, obj: Any, *, src: int = 0) -> Any:
        p = self.shm_dir / f"bcast_{self._barrier_seq}.pkl"
        if self.rank == src:
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, p)
        self.barrier()
        out = pickle.loads(p.read_bytes())
        self.barrier()
        if self.rank == src:
            try:
                p.unlink()
            except OSError:
                pass
        return out

    def gather_obj(self, obj: Any, *, dst: int = 0) -> Optional[List[Any]]:
        seq = self._barrier_seq
        p = self.shm_dir / f"gather_{seq}_{self.rank}.pkl"
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, p)
        self.barrier()
        out: Optional[List[Any]] = None
        if self.rank == dst:
            out = []
            for r in range(self.n_ranks):
                pr = self.shm_dir / f"gather_{seq}_{r}.pkl"
                out.append(pickle.loads(pr.read_bytes()))
        self.barrier()
        try:
            p.unlink()
        except OSError:
            pass
        return out

    def close(self, *, drain: bool = True) -> None:
        """drain=False, in a rank's error path: nothing is waited on or unmapped. A stream of this rank may be waiting
        for a flag a failed peer will never write, so waiting on the card could hold the rank (and its card) for ever;
        the process is ending, and its mappings and card memory go with it."""
        if self._closed:
            return
        self._closed = True
        if not drain:
            return
        # Drain all async CUDA DMA / stream memory ops before unregistering & unmapping /dev/shm!
        try:
            cp.cuda.Device().synchronize()
        except Exception:
            pass
        for ptr in self._pinned_ptrs:
            try:
                cp.cuda.runtime.hostUnregister(ptr)
            except Exception:
                pass
        self._pinned_ptrs.clear()
        for mm in self._mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
        for fd in self._fds:
            try:
                os.close(fd)
            except Exception:
                pass
        self._fds.clear()


# =============================================================================
# 3. PURE-FP32 HALO EXCHANGER + EXACT COMPILED-REVERSE HALO ADJOINT OBSERVER
# =============================================================================

class ShmHaloExchanger:
    """Multi-process pure-FP32 HaloExchanger implementing BOTH:
      1. Forward halo H for CudaDryDycoreDriver (B, C, D, E, A, P rounds) + full state + 1-ring B-matrix
      2. Exact transpose H^T for PrunedSnapshotHbmAdjointEngine (via observing_halo_f32) + state + 1-ring B-matrix!

    Turbo transport controls (all default ON; A/B testable via env vars):
      - WOOF_HALO_BATCH=1     : pack all fields of a round into 1 contiguous buffer per peer (3.5x fewer rounds)
      - WOOF_HALO_GPU_FLAGS=1 : zero-CPU-barrier cuStreamWriteValue32/cuStreamWaitValue32 + per-peer async streams
      - WOOF_HALO_OVERLAP=1   : Round C interior_edge_mask overlap on forward passes (never on taped AD replay)
    """

    start_levels_read_only = True

    def __init__(
        self,
        rank: int,
        layouts: Sequence[Any],
        tables: Sequence[Any],
        field_indices: Mapping[Tuple[int, int, str, str], np.ndarray],
        comm: ShmComm,
        *,
        fct_scale_parts: int = 1,
    ) -> None:
        self.rank = int(rank)
        self.layouts = tuple(layouts)
        self.layout = self.layouts[self.rank]
        self.all_tables = tuple(tables)
        self.tables = self.all_tables[self.rank]
        self.field_indices = dict(field_indices)
        self.comm = comm
        self.peers = comm.peers
        self.fct_scale_parts = int(fct_scale_parts)
        self._peer_lookup = {int(p.peer): p for p in self.tables.peers}
        self._mod = get_halo_f32_mod()
        self._k_gather = self._mod.get_function("halo_gather_f32")
        self._k_scatter_ow = self._mod.get_function("halo_scatter_overwrite_f32")
        self._k_zero = self._mod.get_function("halo_zero_f32")
        self._k_scatter_add = self._mod.get_function("halo_scatter_add_f32")
        self._k_gather_rows = self._mod.get_function("halo_gather_rows_f32")
        self._k_scatter_rows_ow = self._mod.get_function("halo_scatter_rows_overwrite_f32")
        self._k_zero_rows = self._mod.get_function("halo_zero_rows_f32")
        self._k_scatter_rows_add = self._mod.get_function("halo_scatter_rows_add_f32")

        self._dev_idx_cache: Dict[Tuple[int, str, str, str], cp.ndarray] = {}
        self._dev_recv_union_cache: Dict[Tuple[str, str], cp.ndarray] = {}
        self._global_max_idx_cache: Dict[Tuple[str, str], int] = {}
        self._pkt_buf_cache: Dict[Tuple[Any, ...], cp.ndarray] = {}

        # Negotiation is collective. A failed host mapping on one rank
        # must move *every* rank to the same barrier and packet protocol.
        batch = _env_flag("WOOF_HALO_BATCH", True)
        flags = batch and comm.gpu_flags_ready and _env_flag("WOOF_HALO_GPU_FLAGS", True)
        votes = comm.allreduce_sum_f64(np.array([batch, flags], dtype=np.float64))
        self.batch_enabled = bool(votes[0] == comm.n_ranks)
        self.gpu_flags_enabled = bool(votes[1] == comm.n_ranks)
        self.overlap_enabled: bool = self.gpu_flags_enabled and _env_flag("WOOF_HALO_OVERLAP", True)
        self.interior_edge_mask: Optional[cp.ndarray] = None

        # Dedicated non-blocking streams & double-buffered GPU events (zero per-round allocation!)
        self._copy_stream: cp.cuda.Stream = cp.cuda.Stream(non_blocking=True)
        self._stage_streams: Dict[int, cp.cuda.Stream] = {
            p: cp.cuda.Stream(non_blocking=True) for p in self.peers
        }
        self._recv_streams: Dict[int, cp.cuda.Stream] = {
            p: cp.cuda.Stream(non_blocking=True) for p in self.peers
        }
        self._gpu_gen: int = 0
        self._produced_ev: List[cp.cuda.Event] = [
            cp.cuda.Event(disable_timing=True),
            cp.cuda.Event(disable_timing=True),
        ]
        self._unpacked_ev: List[cp.cuda.Event] = [
            cp.cuda.Event(disable_timing=True),
            cp.cuda.Event(disable_timing=True),
        ]
        self._unpacked_recorded: List[bool] = [False, False]
        self._send_done_ev: Dict[Tuple[int, int], cp.cuda.Event] = {
            (p, s): cp.cuda.Event(disable_timing=True) for p in self.peers for s in (0, 1)
        }
        self._send_done_recorded: Dict[Tuple[int, int], bool] = {
            (p, s): False for p in self.peers for s in (0, 1)
        }
        self._recv_done_ev: Dict[Tuple[int, int], cp.cuda.Event] = {
            (p, s): cp.cuda.Event(disable_timing=True) for p in self.peers for s in (0, 1)
        }

        # Precompute exact 1-ring cell send/recv indices for fast DistributedMultiScaleMpasB & wind proj!
        self._ring1_send: Dict[int, cp.ndarray] = {}
        self._ring1_recv: Dict[int, cp.ndarray] = {}
        self._ring1_recv_union: cp.ndarray = cp.empty((0,), dtype=cp.int64)
        self._build_ring1_cell_indices()

        self._step = None
        self.fwd_rounds = 0
        self.ad_rounds = 0
        self.gpu_flag_rounds = 0
        self.skipped_frozen_e_ad_rounds = 0
        self.fwd_halo_s = 0.0
        self.ad_halo_s = 0.0

        if self.rank == 0:
            mode_s = (
                "gpu_flags_batched"
                if self.gpu_flags_enabled
                else ("cpu_barrier_batched" if self.batch_enabled else "legacy_per_field")
            )
            print(
                f"[ShmHaloExchanger] mode={mode_s} peers={len(self.peers)} "
                f"max_peer_mib={self.comm.max_peer_bytes / (1024 * 1024):.1f} "
                f"fct_parts={self.fct_scale_parts} overlap={self.overlap_enabled}",
                flush=True,
            )

    def attach_interior_mask(self, cells_on_edge: Any, *, nedges: Optional[int] = None) -> None:
        """Build uint8 interior_edge_mask for forward Round C interior/halo overlap."""
        if not self.overlap_enabled:
            self.interior_edge_mask = None
            return
        try:
            from woof.hex.partition_overlap_v841 import interior_edges

            coe_np = cp.asnumpy(cells_on_edge) if isinstance(cells_on_edge, cp.ndarray) else np.asarray(cells_on_edge)
            n_loc_e = int(self.layout.n_local_edges)
            mask = interior_edges(
                coe_np[:n_loc_e],
                n_owned_cells=int(self.layout.n_owned_cells),
                n_owned_edges=int(self.layout.n_owned_edges),
            )
            target_e = int(nedges) if nedges is not None else int(coe_np.shape[0])
            if target_e > mask.size:
                mask = np.pad(mask, (0, target_e - mask.size), mode="constant", constant_values=0)
            elif target_e < mask.size:
                mask = mask[:target_e]
            self.interior_edge_mask = cp.asarray(np.ascontiguousarray(mask, dtype=np.uint8))
        except Exception as exc:
            self.interior_edge_mask = None
            if self.rank == 0:
                print(f"[ShmHaloExchanger] interior_edge_mask disabled ({exc})", flush=True)

    def _drain_async_streams(self) -> None:
        """Drain all non-blocking halo streams before any CPU-barrier fallback touches shared slots."""
        if self._gpu_gen == 0:
            return
        for st in self._stage_streams.values():
            st.synchronize()
        for st in self._recv_streams.values():
            st.synchronize()
        self._copy_stream.synchronize()

    def _build_ring1_cell_indices(self) -> None:
        recv_parts = []
        for p in self.peers:
            # Our send to p corresponds 1-to-1 with p's recv from us!
            pr = self._peer_lookup[p]
            p_tbl = self.all_tables[p]
            p_from_r = next(x for x in p_tbl.peers if int(x.peer) == self.rank)
            r_send_full = np.asarray(pr.cell_send, dtype=np.int64)
            p_recv_full = np.asarray(p_from_r.cell_recv, dtype=np.int64)
            m_send = (np.asarray(self.layouts[p].cell_ring)[p_recv_full] == 1)
            self._ring1_send[p] = cp.asarray(np.ascontiguousarray(r_send_full[m_send], dtype=np.int64))

            r_recv_full = np.asarray(pr.cell_recv, dtype=np.int64)
            m_recv = (np.asarray(self.layout.cell_ring)[r_recv_full] == 1)
            recv_1 = np.ascontiguousarray(r_recv_full[m_recv], dtype=np.int64)
            self._ring1_recv[p] = cp.asarray(recv_1)
            if recv_1.size > 0:
                recv_parts.append(recv_1)
        if recv_parts:
            self._ring1_recv_union = cp.asarray(np.unique(np.concatenate(recv_parts)).astype(np.int64))

    def _dev_idx(self, peer: int, name: str, kind: str, direction: str) -> cp.ndarray:
        key = (int(peer), str(name), str(kind), str(direction))
        cached = self._dev_idx_cache.get(key)
        if cached is not None:
            return cached
        arr = self.field_indices.get((self.rank, int(peer), str(name), str(direction)))
        if arr is None:
            pr = self._peer_lookup.get(int(peer))
            if pr is None:
                arr = np.empty((0,), dtype=np.int64)
            else:
                arr = np.asarray(getattr(pr, f"{kind}_{direction}"), dtype=np.int64)
        else:
            arr = np.asarray(arr, dtype=np.int64)
        dev = cp.asarray(np.ascontiguousarray(arr, dtype=np.int64))
        self._dev_idx_cache[key] = dev
        return dev

    def _dev_recv_union(self, name: str, kind: str) -> cp.ndarray:
        key = (str(name), str(kind))
        cached = self._dev_recv_union_cache.get(key)
        if cached is not None:
            return cached
        parts = []
        for p in self.peers:
            idx = cp.asnumpy(self._dev_idx(p, name, kind, "recv"))
            if idx.size > 0:
                parts.append(idx)
        u = np.unique(np.concatenate(parts)).astype(np.int64) if parts else np.empty((0,), dtype=np.int64)
        dev = cp.asarray(u)
        self._dev_recv_union_cache[key] = dev
        return dev

    def _global_max_peer_idx_count(self, name: str, kind: str) -> int:
        """Deterministic global max peer packet length across ALL (rank, peer) pairs.

        Identical on every rank so multi-field sub-batch splitting never diverges across ranks.
        """
        key = (str(name), str(kind))
        cached = self._global_max_idx_cache.get(key)
        if cached is not None:
            return cached
        mx = 0
        for r_idx, tbl in enumerate(self.all_tables):
            for pr in tbl.peers:
                p_idx = int(pr.peer)
                for direction in ("send", "recv"):
                    arr = self.field_indices.get((r_idx, p_idx, str(name), direction))
                    if arr is None:
                        n_i = int(len(getattr(pr, f"{kind}_{direction}")))
                    else:
                        n_i = int(len(arr))
                    if n_i > mx:
                        mx = n_i
        self._global_max_idx_cache[key] = mx
        return mx

    def _split_batches(
        self,
        items: Sequence[Any],
        item_bytes_fn: Callable[[Any], int],
    ) -> List[List[Any]]:
        """Deterministically group fields into contiguous batches fitting within comm.max_peer_bytes."""
        limit = int(self.comm.max_peer_bytes)
        batches: List[List[Any]] = []
        cur: List[Any] = []
        cur_b = 0
        for item in items:
            ib = int(item_bytes_fn(item))
            if cur and (cur_b + ib > limit):
                batches.append(cur)
                cur = [item]
                cur_b = ib
            else:
                cur.append(item)
                cur_b += ib
        if cur:
            batches.append(cur)
        return batches

    def _get_pkt_buf(self, tag: str, peer: int, n_elems: int) -> cp.ndarray:
        key = (tag, int(peer))
        buf = self._pkt_buf_cache.get(key)
        if buf is None or buf.size < n_elems:
            buf = cp.empty((max(1, n_elems),), dtype=cp.float32)
            self._pkt_buf_cache[key] = buf
        return buf[:n_elems]

    def _get_slot_pkt_buf(
        self, tag: str, peer: int, slot: int, n_elems: int, *, is_send: bool
    ) -> Tuple[cp.ndarray, bool]:
        key = (tag, int(peer), int(slot))
        buf = self._pkt_buf_cache.get(key)
        was_allocated = False
        if buf is None or buf.size < n_elems:
            if buf is not None and self._gpu_gen > 0:
                if is_send:
                    self._stage_streams[peer].synchronize()
                else:
                    self._recv_streams[peer].synchronize()
                    self._copy_stream.synchronize()
            alloc_n = max(1, int(n_elems), int(n_elems * 5 // 4))
            buf = cp.empty((alloc_n,), dtype=cp.float32)
            self._pkt_buf_cache[key] = buf
            was_allocated = True
        return buf[:n_elems], was_allocated

    def _pack_trailing_into(self, arr: cp.ndarray, dst_slice: cp.ndarray, idx: cp.ndarray) -> None:
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        n_cols = int(arr.shape[-1])
        n_rows = int(arr.size // n_cols)
        total = n_rows * n_idx
        arr_c = arr if (arr.dtype == cp.float32 and arr.flags.c_contiguous) else cp.ascontiguousarray(arr, dtype=cp.float32)
        g, b = _grid_1d(total)
        self._k_gather(g, b, (arr_c, dst_slice, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def _pack_trailing(self, arr: cp.ndarray, idx: cp.ndarray, buf_tag: str, peer: int) -> cp.ndarray:
        n_idx = int(idx.size)
        if n_idx == 0:
            return cp.empty((0,), dtype=cp.float32)
        n_cols = int(arr.shape[-1])
        n_rows = int(arr.size // n_cols)
        total = n_rows * n_idx
        dst = self._get_pkt_buf(buf_tag, peer, total)
        self._pack_trailing_into(arr, dst, idx)
        return dst

    def _unpack_overwrite_trailing(self, arr: cp.ndarray, pkt: cp.ndarray, idx: cp.ndarray) -> None:
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        n_cols = int(arr.shape[-1])
        n_rows = int(arr.size // n_cols)
        total = n_rows * n_idx
        g, b = _grid_1d(total)
        self._k_scatter_ow(g, b, (arr, pkt, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def _zero_trailing(self, arr: cp.ndarray, idx: cp.ndarray) -> None:
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        n_cols = int(arr.shape[-1])
        n_rows = int(arr.size // n_cols)
        total = n_rows * n_idx
        g, b = _grid_1d(total)
        self._k_zero(g, b, (arr, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    def _scatter_add_trailing(self, arr: cp.ndarray, pkt: cp.ndarray, idx: cp.ndarray) -> None:
        n_idx = int(idx.size)
        if n_idx == 0:
            return
        n_cols = int(arr.shape[-1])
        n_rows = int(arr.size // n_cols)
        total = n_rows * n_idx
        g, b = _grid_1d(total)
        self._k_scatter_add(g, b, (arr, pkt, idx, np.int64(n_rows), np.int64(n_cols), np.int64(n_idx)))

    # --- Forward Halo H (in-place overwrite of halo entries) ---

    def _exchange_fwd_legacy(
        self,
        fields: Sequence[Tuple[str, cp.ndarray, str]],
        *,
        interior_work: Optional[Callable[[], None]] = None,
    ) -> None:
        stream = cp.cuda.get_current_stream()
        for name, arr, kind in fields:
            slot = self.comm.next_peer_slot()
            for p in self.peers:
                s_idx = self._dev_idx(p, name, kind, "send")
                if s_idx.size > 0:
                    pkt = self._pack_trailing(arr, s_idx, "fwd_s", p)
                    self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=stream)
                else:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=stream)
            stream.synchronize()
            self.comm.barrier()
            for p in self.peers:
                r_idx = self._dev_idx(p, name, kind, "recv")
                if r_idx.size == 0:
                    continue
                n_cols = int(arr.shape[-1])
                n_rows = int(arr.size // n_cols)
                rbuf = self._get_pkt_buf("fwd_r", p, n_rows * int(r_idx.size))
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=stream)
                if ok:
                    self._unpack_overwrite_trailing(arr, rbuf, r_idx)
            stream.synchronize()
        if interior_work is not None:
            interior_work()

    def _exchange_fwd_batched_gpu_flags(
        self,
        batch: Sequence[Tuple[str, cp.ndarray, str]],
        *,
        interior_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Zero-CPU-barrier, zero-host-sync batched forward halo round via GPU stream mem-ops."""
        compute_stream = cp.cuda.get_current_stream()
        self._gpu_gen += 1
        gen = self._gpu_gen
        if gen >= 0x7FFFFFF0:
            raise RuntimeError("ShmHaloExchanger 32-bit GPU flag generation overflow")
        slot = (gen - 1) & 1

        # Precompute per-field row counts
        field_meta = []
        for name, arr, kind in batch:
            n_cols = int(arr.shape[-1])
            n_rows = int(arr.size // n_cols)
            field_meta.append((name, arr, kind, n_rows))

        # 1. Pack send buffers AND pre-resolve ALL recv indices + recv buffers BEFORE prod_ev.record()!
        #    Ensures every newly uploaded int64 r_idx and recycled CuPy rbuf pool block is strictly
        #    ordered on compute_stream before prod_ev is signaled to stage/recv/copy streams.
        send_bufs: Dict[int, Optional[cp.ndarray]] = {}
        send_bytes: Dict[int, int] = {}
        for p in self.peers:
            if self._send_done_recorded[(p, slot)]:
                compute_stream.wait_event(self._send_done_ev[(p, slot)])
            tot_s = 0
            per_field_s = []
            for name, arr, kind, n_rows in field_meta:
                s_idx = self._dev_idx(p, name, kind, "send")
                sz = n_rows * int(s_idx.size)
                per_field_s.append((arr, s_idx, tot_s, sz))
                tot_s += sz
            if tot_s > 0:
                sbuf, _ = self._get_slot_pkt_buf("batch_s", p, slot, tot_s, is_send=True)
                for arr, s_idx, off, sz in per_field_s:
                    if sz > 0:
                        self._pack_trailing_into(arr, sbuf[off : off + sz], s_idx)
                send_bufs[p] = sbuf
                send_bytes[p] = tot_s * 4
            else:
                send_bufs[p] = None
                send_bytes[p] = 0

        recv_plans: List[Tuple[int, Optional[cp.ndarray], bool, int, List[Tuple[cp.ndarray, cp.ndarray, int, int]]]] = []
        for p in self.peers:
            tot_r = 0
            per_field_r = []
            for name, arr, kind, n_rows in field_meta:
                r_idx = self._dev_idx(p, name, kind, "recv")
                sz = n_rows * int(r_idx.size)
                per_field_r.append((arr, r_idx, tot_r, sz))
                tot_r += sz
            if tot_r > 0:
                rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, tot_r, is_send=False)
            else:
                rbuf, rbuf_new = None, False
            recv_plans.append((p, rbuf, rbuf_new, tot_r, per_field_r))

        prod_ev = self._produced_ev[slot]
        prod_ev.record(compute_stream)

        # 2. Async per-peer D2H + GPU ready flag write on dedicated stage streams
        for p in self.peers:
            st_s = self._stage_streams[p]
            st_s.wait_event(prod_ev)
            if gen > 2:
                self.comm.gpu_wait_consumed(p, st_s, gen - 2)
            nb = send_bytes[p]
            if nb > 0:
                self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), nb, st_s)
            self.comm.gpu_signal_ready(p, st_s, gen)
            self._send_done_ev[(p, slot)].record(st_s)
            self._send_done_recorded[(p, slot)] = True

        # 3. Async per-peer GPU ready wait + H2D + GPU consumed flag write on dedicated recv streams
        prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
        for p, rbuf, rbuf_new, tot_r, _per_field_r in recv_plans:
            st_r = self._recv_streams[p]
            if prev_unpacked is not None:
                st_r.wait_event(prev_unpacked)
            if rbuf_new or prev_unpacked is None:
                st_r.wait_event(prod_ev)
            self.comm.gpu_wait_ready(p, st_r, gen)
            if rbuf is not None:
                self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), tot_r * 4, st_r)
            self.comm.gpu_signal_consumed(p, st_r, gen)
            self._recv_done_ev[(p, slot)].record(st_r)

        # 4. Unpack on dedicated copy stream after own pack, r_idx H2Ds, AND peer H2Ds complete
        copy_s = self._copy_stream
        copy_s.wait_event(prod_ev)
        for p in self.peers:
            copy_s.wait_event(self._recv_done_ev[(p, slot)])
        with copy_s:
            for _p, rbuf, _rbuf_new, _tot_r, per_field_r in recv_plans:
                if rbuf is None:
                    continue
                for arr, r_idx, off, sz in per_field_r:
                    if sz > 0:
                        self._unpack_overwrite_trailing(arr, rbuf[off : off + sz], r_idx)
        unp_ev = self._unpacked_ev[slot]
        unp_ev.record(copy_s)
        self._unpacked_recorded[slot] = True

        # 5. Overlap interior compute on compute_stream while DMA + unpack run on copy/stage/recv streams!
        if interior_work is not None:
            interior_work()

        compute_stream.wait_event(unp_ev)
        self.gpu_flag_rounds += 1

    def _exchange_fwd_batched_cpu_barrier(
        self,
        batch: Sequence[Tuple[str, cp.ndarray, str]],
        *,
        interior_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Batched multi-field forward halo round with 1 CPU barrier per round (WOOF_HALO_GPU_FLAGS=0)."""
        self._drain_async_streams()
        compute_stream = cp.cuda.get_current_stream()
        slot = self.comm.next_peer_slot()

        field_meta = []
        for name, arr, kind in batch:
            n_cols = int(arr.shape[-1])
            n_rows = int(arr.size // n_cols)
            field_meta.append((name, arr, kind, n_rows))

        send_bufs: Dict[int, Optional[cp.ndarray]] = {}
        for p in self.peers:
            tot_s = 0
            per_field_s = []
            for name, arr, kind, n_rows in field_meta:
                s_idx = self._dev_idx(p, name, kind, "send")
                sz = n_rows * int(s_idx.size)
                per_field_s.append((arr, s_idx, tot_s, sz))
                tot_s += sz
            if tot_s > 0:
                sbuf = self._get_pkt_buf("bfwd_s", p, tot_s)
                for arr, s_idx, off, sz in per_field_s:
                    if sz > 0:
                        self._pack_trailing_into(arr, sbuf[off : off + sz], s_idx)
                send_bufs[p] = sbuf
            else:
                send_bufs[p] = None

        # Pre-resolve ALL r_idx and rbuf on compute_stream BEFORE prod_ev.record()!
        pre_recv = []
        for p in self.peers:
            tot_r = 0
            per_field_r = []
            for name, arr, kind, n_rows in field_meta:
                r_idx = self._dev_idx(p, name, kind, "recv")
                sz = n_rows * int(r_idx.size)
                per_field_r.append((arr, r_idx, tot_r, sz))
                tot_r += sz
            rbuf = self._get_pkt_buf("bfwd_r", p, tot_r) if tot_r > 0 else None
            pre_recv.append((p, rbuf, per_field_r))

        prod_ev = self._produced_ev[slot]
        prod_ev.record(compute_stream)
        for p in self.peers:
            st_s = self._stage_streams[p]
            st_s.wait_event(prod_ev)
            self.comm.send_peer_gpu_to_shm(p, slot, send_bufs[p], stream=st_s)
        for p in self.peers:
            self._stage_streams[p].synchronize()

        self.comm.barrier()

        recv_plans = []
        for p, rbuf, per_field_r in pre_recv:
            if rbuf is not None:
                st_r = self._recv_streams[p]
                st_r.wait_event(prod_ev)
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=st_r)
                if ok:
                    self._recv_done_ev[(p, slot)].record(st_r)
                    recv_plans.append((p, rbuf, per_field_r))

        copy_s = self._copy_stream
        copy_s.wait_event(prod_ev)
        for p, _rbuf, _pf in recv_plans:
            copy_s.wait_event(self._recv_done_ev[(p, slot)])
        with copy_s:
            for _p, rbuf, per_field_r in recv_plans:
                for arr, r_idx, off, sz in per_field_r:
                    if sz > 0:
                        self._unpack_overwrite_trailing(arr, rbuf[off : off + sz], r_idx)
        copy_s.synchronize()
        if interior_work is not None:
            interior_work()

    def exchange_fwd(
        self,
        fields: Sequence[Tuple[str, cp.ndarray, str]],
        *,
        tag: str = "H",
        interior_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Forward halo exchange H on trailing-dimension arrays (supports padded extent+1 natively!)."""
        t0 = time.perf_counter()
        if not fields:
            if interior_work is not None:
                interior_work()
            return
        if not self.batch_enabled:
            self._exchange_fwd_legacy(fields, interior_work=interior_work)
        else:
            batches = self._split_batches(
                fields,
                lambda f: int(f[1].size // int(f[1].shape[-1])) * self._global_max_peer_idx_count(f[0], f[2]) * 4,
            )
            last_i = len(batches) - 1
            for bi, batch in enumerate(batches):
                iw = interior_work if (bi == last_i) else None
                if self.gpu_flags_enabled:
                    self._exchange_fwd_batched_gpu_flags(batch, interior_work=iw)
                else:
                    self._exchange_fwd_batched_cpu_barrier(batch, interior_work=iw)
        self.fwd_rounds += 1
        self.fwd_halo_s += time.perf_counter() - t0

    # --- Exact Adjoint H^T (gather halo -> zero halo -> ascending-peer scatter-add to owner!) ---

    def _exchange_ad_legacy(
        self,
        fields: Sequence[Tuple[str, Optional[cp.ndarray], str, Tuple[int, ...]]],
    ) -> List[Optional[cp.ndarray]]:
        stream = cp.cuda.get_current_stream()
        out_grads: List[Optional[cp.ndarray]] = [f[1] for f in fields]
        for fi, (name, garr, kind, shape) in enumerate(fields):
            slot = self.comm.next_peer_slot()
            if garr is None:
                for p in self.peers:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=stream)
            else:
                for p in self.peers:
                    r_idx = self._dev_idx(p, name, kind, "recv")
                    if r_idx.size > 0:
                        pkt = self._pack_trailing(garr, r_idx, "ad_s", p)
                        self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=stream)
                    else:
                        self.comm.send_peer_gpu_to_shm(p, slot, None, stream=stream)
                # Zero all received halo cotangents AFTER packing all peer packets!
                u_idx = self._dev_recv_union(name, kind)
                if u_idx.size > 0:
                    self._zero_trailing(garr, u_idx)
            stream.synchronize()
            self.comm.barrier()
            n_cols = int(shape[-1])
            n_rows = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
            for p in self.peers:  # strictly ascending peer rank order!
                s_idx = self._dev_idx(p, name, kind, "send")
                if s_idx.size == 0:
                    continue
                rbuf = self._get_pkt_buf("ad_r", p, n_rows * int(s_idx.size))
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=stream)
                if not ok:
                    continue
                if out_grads[fi] is None:
                    out_grads[fi] = cp.zeros(shape, dtype=cp.float32)
                self._scatter_add_trailing(out_grads[fi], rbuf, s_idx)
            stream.synchronize()
        return out_grads

    def _exchange_ad_batched_gpu_flags(
        self,
        active_batch: Sequence[Tuple[int, str, cp.ndarray, str, Tuple[int, ...]]],
        out_grads: List[Optional[cp.ndarray]],
    ) -> None:
        """Zero-CPU-barrier, zero-host-sync deterministic H^T via GPU stream mem-ops."""
        compute_stream = cp.cuda.get_current_stream()
        self._gpu_gen += 1
        gen = self._gpu_gen
        if gen >= 0x7FFFFFF0:
            raise RuntimeError("ShmHaloExchanger 32-bit GPU flag generation overflow")
        slot = (gen - 1) & 1

        field_meta = []
        for fi, name, garr, kind, shape in active_batch:
            n_rows = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
            field_meta.append((fi, name, garr, kind, shape, n_rows))

        # 1. Pack received halo cotangents for all peers & all active fields into 1 contiguous buffer/peer
        send_bufs: Dict[int, Optional[cp.ndarray]] = {}
        send_bytes: Dict[int, int] = {}
        for p in self.peers:
            if self._send_done_recorded[(p, slot)]:
                compute_stream.wait_event(self._send_done_ev[(p, slot)])
            tot_s = 0
            per_field_s = []
            for _fi, name, garr, kind, _shape, n_rows in field_meta:
                r_idx = self._dev_idx(p, name, kind, "recv")
                sz = n_rows * int(r_idx.size)
                per_field_s.append((garr, r_idx, tot_s, sz))
                tot_s += sz
            if tot_s > 0:
                sbuf, _ = self._get_slot_pkt_buf("batch_s", p, slot, tot_s, is_send=True)
                for garr, r_idx, off, sz in per_field_s:
                    if sz > 0:
                        packet = sbuf[off : off + sz]
                        if garr is None:
                            packet.fill(0)
                        else:
                            self._pack_trailing_into(garr, packet, r_idx)
                send_bufs[p] = sbuf
                send_bytes[p] = tot_s * 4
            else:
                send_bufs[p] = None
                send_bytes[p] = 0

        # 2. Zero all received halo cotangents AFTER packing all peer packets!
        for _fi, name, garr, kind, _shape, _n_rows in field_meta:
            u_idx = self._dev_recv_union(name, kind)
            if garr is not None and u_idx.size > 0:
                self._zero_trailing(garr, u_idx)

        # 3. Pre-resolve ALL s_idx AND allocate ALL rbuf on compute_stream BEFORE prod_ev.record()!
        recv_plans: List[Tuple[int, Optional[cp.ndarray], bool, int, List[Tuple[int, cp.ndarray, int, int]]]] = []
        for p in self.peers:
            tot_r = 0
            per_field_r = []
            for fi, name, _garr, kind, _shape, n_rows in field_meta:
                s_idx = self._dev_idx(p, name, kind, "send")
                sz = n_rows * int(s_idx.size)
                if sz and out_grads[fi] is None:
                    # A peer can send a nonzero seed to an unseeded owner.
                    # Allocate on the compute stream before recording prod_ev.
                    out_grads[fi] = cp.zeros(_shape, dtype=cp.float32)
                per_field_r.append((fi, s_idx, tot_r, sz))
                tot_r += sz
            if tot_r > 0:
                rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, tot_r, is_send=False)
            else:
                rbuf, rbuf_new = None, False
            recv_plans.append((p, rbuf, rbuf_new, tot_r, per_field_r))

        prod_ev = self._produced_ev[slot]
        prod_ev.record(compute_stream)

        # 4. Async per-peer D2H + GPU ready flag write
        for p in self.peers:
            st_s = self._stage_streams[p]
            st_s.wait_event(prod_ev)
            if gen > 2:
                self.comm.gpu_wait_consumed(p, st_s, gen - 2)
            nb = send_bytes[p]
            if nb > 0:
                self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), nb, st_s)
            self.comm.gpu_signal_ready(p, st_s, gen)
            self._send_done_ev[(p, slot)].record(st_s)
            self._send_done_recorded[(p, slot)] = True

        # 5. Async per-peer GPU ready wait + H2D + GPU consumed flag write
        prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
        for p, rbuf, rbuf_new, tot_r, _per_field_r in recv_plans:
            st_r = self._recv_streams[p]
            if prev_unpacked is not None:
                st_r.wait_event(prev_unpacked)
            if rbuf_new or prev_unpacked is None:
                st_r.wait_event(prod_ev)
            self.comm.gpu_wait_ready(p, st_r, gen)
            if rbuf is not None:
                self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), tot_r * 4, st_r)
            self.comm.gpu_signal_consumed(p, st_r, gen)
            self._recv_done_ev[(p, slot)].record(st_r)

        # 6. Strictly ascending peer scatter-add on copy stream (0 atomicAdd, 100% deterministic!)
        copy_s = self._copy_stream
        copy_s.wait_event(prod_ev)  # guarantees halo zeroing + s_idx H2Ds finished before scatter_add!
        for p in self.peers:
            copy_s.wait_event(self._recv_done_ev[(p, slot)])
        with copy_s:
            for _p, rbuf, _rbuf_new, _tot_r, per_field_r in recv_plans:
                if rbuf is None:
                    continue
                for fi, s_idx, off, sz in per_field_r:
                    if sz > 0:
                        self._scatter_add_trailing(out_grads[fi], rbuf[off : off + sz], s_idx)
        unp_ev = self._unpacked_ev[slot]
        unp_ev.record(copy_s)
        self._unpacked_recorded[slot] = True

        compute_stream.wait_event(unp_ev)
        self.gpu_flag_rounds += 1

    def _exchange_ad_batched_cpu_barrier(
        self,
        batch: Sequence[Tuple[int, str, Optional[cp.ndarray], str, Tuple[int, ...]]],
        out_grads: List[Optional[cp.ndarray]],
    ) -> None:
        """Batched multi-field H^T with 1 CPU barrier per round (handles asymmetric None across ranks!)."""
        if len(batch) > 63:
            for s0 in range(0, len(batch), 63):
                self._exchange_ad_batched_cpu_barrier(batch[s0 : s0 + 63], out_grads)
            return
        self._drain_async_streams()
        compute_stream = cp.cuda.get_current_stream()
        slot = self.comm.next_peer_slot()

        field_meta = []
        active_mask = 0
        for bi, (fi, name, garr, kind, shape) in enumerate(batch):
            n_rows = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
            if garr is not None:
                active_mask |= (1 << bi)
            field_meta.append((bi, fi, name, garr, kind, shape, n_rows))

        send_bufs: Dict[int, Optional[cp.ndarray]] = {}
        for p in self.peers:
            tot_s = 0
            per_field_s = []
            for _bi, _fi, name, garr, kind, _shape, n_rows in field_meta:
                if garr is None:
                    continue
                r_idx = self._dev_idx(p, name, kind, "recv")
                sz = n_rows * int(r_idx.size)
                per_field_s.append((garr, r_idx, tot_s, sz))
                tot_s += sz
            if tot_s > 0:
                sbuf = self._get_pkt_buf("bad_s", p, tot_s)
                for garr, r_idx, off, sz in per_field_s:
                    if sz > 0:
                        self._pack_trailing_into(garr, sbuf[off : off + sz], r_idx)
                send_bufs[p] = sbuf
            else:
                send_bufs[p] = None

        for _bi, _fi, name, garr, kind, _shape, _n_rows in field_meta:
            if garr is not None:
                u_idx = self._dev_recv_union(name, kind)
                if u_idx.size > 0:
                    self._zero_trailing(garr, u_idx)

        # Pre-resolve ALL s_idx and max recv buffers on compute_stream BEFORE prod_ev.record()!
        pre_s_idx: Dict[Tuple[int, int], cp.ndarray] = {}
        for p in self.peers:
            max_r = 0
            for bi, _fi, name, _garr, kind, _shape, n_rows in field_meta:
                s_idx = self._dev_idx(p, name, kind, "send")
                pre_s_idx[(p, bi)] = s_idx
                max_r += n_rows * int(s_idx.size)
            if max_r > 0:
                self._get_pkt_buf("bad_r", p, max_r)

        prod_ev = self._produced_ev[slot]
        prod_ev.record(compute_stream)
        for p in self.peers:
            st_s = self._stage_streams[p]
            st_s.wait_event(prod_ev)
            self.comm.send_peer_gpu_to_shm(p, slot, send_bufs[p], stream=st_s, hdr_flag=active_mask)
        for p in self.peers:
            self._stage_streams[p].synchronize()

        self.comm.barrier()

        # Receive in strictly ascending peer rank order (0 atomicAdd, 100% deterministic!)
        recv_plans = []
        created_new_grad = False
        for p in self.peers:
            nbytes_p, mask_p = self.comm.recv_peer_shm_header(p, slot)
            if nbytes_p == 0 or mask_p == 0:
                continue
            tot_r = 0
            per_field_r = []
            for bi, fi, _name, _garr, _kind, shape, n_rows in field_meta:
                if not (mask_p & (1 << bi)):
                    continue
                s_idx = pre_s_idx[(p, bi)]
                sz = n_rows * int(s_idx.size)
                if sz > 0 and out_grads[fi] is None:
                    out_grads[fi] = cp.zeros(shape, dtype=cp.float32)
                    created_new_grad = True
                per_field_r.append((fi, s_idx, tot_r, sz))
                tot_r += sz
            if tot_r > 0:
                rbuf = self._get_pkt_buf("bad_r", p, tot_r)
                st_r = self._recv_streams[p]
                st_r.wait_event(prod_ev)
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=st_r)
                if ok:
                    self._recv_done_ev[(p, slot)].record(st_r)
                    recv_plans.append((p, rbuf, per_field_r))

        copy_s = self._copy_stream
        if created_new_grad:
            alloc_ev = cp.cuda.Event(disable_timing=True)
            alloc_ev.record(compute_stream)
            copy_s.wait_event(alloc_ev)
        else:
            copy_s.wait_event(prod_ev)
        for p, _rbuf, _pf in recv_plans:
            copy_s.wait_event(self._recv_done_ev[(p, slot)])
        with copy_s:
            for _p, rbuf, per_field_r in recv_plans:
                for fi, s_idx, off, sz in per_field_r:
                    if sz > 0:
                        self._scatter_add_trailing(out_grads[fi], rbuf[off : off + sz], s_idx)
        copy_s.synchronize()

    def exchange_ad(
        self,
        fields: Sequence[Tuple[str, Optional[cp.ndarray], str, Tuple[int, ...]]],
        *,
        tag: str = "HT",
        uniform_active: bool = False,
    ) -> List[Optional[cp.ndarray]]:
        """Exact mathematical transpose H^T in pure FP32 (0 atomicAdd, deterministic ascending peer order)."""
        t0 = time.perf_counter()
        if not fields:
            return []
        if not self.batch_enabled:
            out_grads = self._exchange_ad_legacy(fields)
            self.ad_rounds += 1
            self.ad_halo_s += time.perf_counter() - t0
            return out_grads

        out_grads: List[Optional[cp.ndarray]] = [f[1] for f in fields]
        # Peer offsets, batch boundaries and flag generations must match
        # even if a rank has no local cotangent. Keep uniform_active for API
        # compatibility, but never infer a global mask from local gradients.
        indexed_items = [(fi, name, garr, kind, shape) for fi, (name, garr, kind, shape) in enumerate(fields)]
        batches = self._split_batches(
            indexed_items,
            lambda it: (
                (int(np.prod(it[4][:-1], dtype=np.int64)) if len(it[4]) > 1 else 1)
                * self._global_max_peer_idx_count(it[1], it[3])
                * 4
            ),
        )
        for batch in batches:
            if self.gpu_flags_enabled:
                self._exchange_ad_batched_gpu_flags(batch, out_grads)
            else:
                self._exchange_ad_batched_cpu_barrier(batch, out_grads)

        self.ad_rounds += 1
        self.ad_halo_s += time.perf_counter() - t0
        return out_grads

    # --- State-level convenience wrappers (full K3 physics/* width) ---

    def _remember_state_layout(self, phase, tag, fields):
        # Retain only metadata. A caller may supply a sparse state seed on
        # one rank while another has an active seed for the same field.
        if not hasattr(self, "_state_layouts"):
            self._state_layouts = {}
        self._state_layouts[phase, tag] = tuple(
            (name, kind, tuple(arr.shape)) for name, arr, kind in fields
        )

    def _exchange_state_ad(self, phase, tag, keys, xbar):
        # H_init_T, H_A_T_k and H_end_T_k correspond to the named forward
        # exchanges. Replaying a segment records the same layouts again.
        forward_tag = tag.removesuffix("_T").replace("_T_", "_", 1)
        specs = getattr(self, "_state_layouts", {}).get((phase, forward_tag))
        if specs is None:
            # Standalone reverse calls have no forward shapes to consult.
            # As before they require the same ordered fields on every rank.
            specs = [(f"physics/{k}", "edge" if k == "rho_u" else "cell", tuple(xbar[k].shape))
                     for k in keys if phase == "atm" or k in xbar]
        req = []
        for name, kind, shape in specs:
            seed = xbar.get(name.split("/", 1)[1])
            if seed is not None and tuple(seed.shape) != shape:
                raise ValueError(f"{name} seed shape {seed.shape} differs from forward shape {shape}")
            req.append((name, seed, kind, shape))
        out = dict(xbar)
        for (name, _, _), seed in zip(specs, self.exchange_ad(req, tag=tag, uniform_active=True)):
            if seed is not None:
                out[name.split("/", 1)[1]] = seed
        return out

    def exchange_atm_state_fwd(self, state: Any, *, tag: str = "H_A") -> None:
        if isinstance(state, Mapping):
            fields = [
                ("physics/rho", state["rho"], "cell"),
                ("physics/rho_theta", state["rho_theta"], "cell"),
                ("physics/rho_u", state["rho_u"], "edge"),
                ("physics/rho_w", state["rho_w"], "cell"),
                ("physics/scalars", state["scalars"], "cell"),
            ]
        else:
            fields = [
                ("physics/rho", state.rho, "cell"),
                ("physics/rho_theta", state.rho_theta, "cell"),
                ("physics/rho_u", state.rho_u, "edge"),
                ("physics/rho_w", state.rho_w, "cell"),
                ("physics/scalars", state.scalars, "cell"),
            ]
        self.exchange_fwd(fields, tag=tag)
        self._remember_state_layout("atm", tag, fields)

    def exchange_atm_state_ad(self, xbar: Dict[str, cp.ndarray], *, tag: str = "H_A_T") -> Dict[str, cp.ndarray]:
        return self._exchange_state_ad("atm", tag, PROG_KEYS, xbar)

    def exchange_full_state_fwd(self, state: Mapping[str, cp.ndarray], *, tag: str = "H_full") -> None:
        fields = [
            ("physics/rho", state["rho"], "cell"),
            ("physics/rho_theta", state["rho_theta"], "cell"),
            ("physics/rho_u", state["rho_u"], "edge"),
            ("physics/rho_w", state["rho_w"], "cell"),
            ("physics/scalars", state["scalars"], "cell"),
        ]
        if "tskin" in state:
            fields.append(("physics/tskin", state["tskin"], "cell"))
        if "tsoil" in state:
            fields.append(("physics/tsoil", state["tsoil"], "cell"))
        self.exchange_fwd(fields, tag=tag)
        self._remember_state_layout("full", tag, fields)

    def exchange_full_state_ad(self, xbar: Dict[str, cp.ndarray], *, tag: str = "H_full_T") -> Dict[str, cp.ndarray]:
        return self._exchange_state_ad("full", tag, FULL_PROG_KEYS, xbar)

    # --- Fast 1-Ring Cell Halo Forward & Exact Adjoint (for B-matrix and cell_uv_to_edge!) ---

    def exchange_cell_1ring_cnz_fwd(self, arr_cnz: cp.ndarray) -> None:
        """In-place 1-ring cell halo exchange for row-major (n_local_cells, nz) FP32 array."""
        t0 = time.perf_counter()
        compute_stream = cp.cuda.get_current_stream()
        n_cols = int(arr_cnz.shape[1])
        if self.gpu_flags_enabled:
            self._gpu_gen += 1
            gen = self._gpu_gen
            slot = (gen - 1) & 1
            send_bufs: Dict[int, Optional[cp.ndarray]] = {}
            send_bytes: Dict[int, int] = {}
            for p in self.peers:
                if self._send_done_recorded[(p, slot)]:
                    compute_stream.wait_event(self._send_done_ev[(p, slot)])
                s_idx = self._ring1_send[p]
                n_idx = int(s_idx.size)
                if n_idx > 0:
                    total = n_idx * n_cols
                    pkt, _ = self._get_slot_pkt_buf("batch_s", p, slot, total, is_send=True)
                    g, b = _grid_1d(total)
                    self._k_gather_rows(g, b, (arr_cnz, pkt, s_idx, np.int64(n_idx), np.int64(n_cols)))
                    send_bufs[p] = pkt
                    send_bytes[p] = total * 4
                else:
                    send_bufs[p] = None
                    send_bytes[p] = 0
            # Pre-allocate ALL rbuf BEFORE prod_ev.record()!
            recv_plans = []
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                n_idx = int(r_idx.size)
                total = n_idx * n_cols
                if n_idx > 0:
                    rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, total, is_send=False)
                else:
                    rbuf, rbuf_new = None, False
                recv_plans.append((p, rbuf, rbuf_new, r_idx, n_idx, total))
            prod_ev = self._produced_ev[slot]
            prod_ev.record(compute_stream)
            for p in self.peers:
                st_s = self._stage_streams[p]
                st_s.wait_event(prod_ev)
                if gen > 2:
                    self.comm.gpu_wait_consumed(p, st_s, gen - 2)
                if send_bytes[p] > 0:
                    self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), send_bytes[p], st_s)
                self.comm.gpu_signal_ready(p, st_s, gen)
                self._send_done_ev[(p, slot)].record(st_s)
                self._send_done_recorded[(p, slot)] = True
            prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
            for p, rbuf, rbuf_new, _r_idx, _n_idx, total in recv_plans:
                st_r = self._recv_streams[p]
                if prev_unpacked is not None:
                    st_r.wait_event(prev_unpacked)
                if rbuf_new or prev_unpacked is None:
                    st_r.wait_event(prod_ev)
                self.comm.gpu_wait_ready(p, st_r, gen)
                if rbuf is not None:
                    self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), total * 4, st_r)
                self.comm.gpu_signal_consumed(p, st_r, gen)
                self._recv_done_ev[(p, slot)].record(st_r)
            copy_s = self._copy_stream
            copy_s.wait_event(prod_ev)
            for p in self.peers:
                copy_s.wait_event(self._recv_done_ev[(p, slot)])
            with copy_s:
                for _p, rbuf, _rbuf_new, r_idx, n_idx, total in recv_plans:
                    if rbuf is not None:
                        g, b = _grid_1d(total)
                        self._k_scatter_rows_ow(g, b, (arr_cnz, rbuf, r_idx, np.int64(n_idx), np.int64(n_cols)))
            unp_ev = self._unpacked_ev[slot]
            unp_ev.record(copy_s)
            self._unpacked_recorded[slot] = True
            compute_stream.wait_event(unp_ev)
            self.gpu_flag_rounds += 1
        else:
            self._drain_async_streams()
            slot = self.comm.next_peer_slot()
            for p in self.peers:
                s_idx = self._ring1_send[p]
                n_idx = int(s_idx.size)
                if n_idx > 0:
                    total = n_idx * n_cols
                    pkt = self._get_pkt_buf("r1c_s", p, total)
                    g, b = _grid_1d(total)
                    self._k_gather_rows(g, b, (arr_cnz, pkt, s_idx, np.int64(n_idx), np.int64(n_cols)))
                    self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=compute_stream)
                else:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=compute_stream)
            compute_stream.synchronize()
            self.comm.barrier()
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                n_idx = int(r_idx.size)
                if n_idx == 0:
                    continue
                total = n_idx * n_cols
                rbuf = self._get_pkt_buf("r1c_r", p, total)
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=compute_stream)
                if ok:
                    g, b = _grid_1d(total)
                    self._k_scatter_rows_ow(g, b, (arr_cnz, rbuf, r_idx, np.int64(n_idx), np.int64(n_cols)))
            compute_stream.synchronize()
        self.fwd_rounds += 1
        self.fwd_halo_s += time.perf_counter() - t0

    def exchange_cell_1ring_cnz_ad(self, garr_cnz: cp.ndarray) -> None:
        """In-place exact transpose H_1ring^T for row-major (n_local_cells, nz) FP32 array."""
        t0 = time.perf_counter()
        compute_stream = cp.cuda.get_current_stream()
        n_cols = int(garr_cnz.shape[1])
        if self.gpu_flags_enabled:
            self._gpu_gen += 1
            gen = self._gpu_gen
            slot = (gen - 1) & 1
            send_bufs: Dict[int, Optional[cp.ndarray]] = {}
            send_bytes: Dict[int, int] = {}
            for p in self.peers:
                if self._send_done_recorded[(p, slot)]:
                    compute_stream.wait_event(self._send_done_ev[(p, slot)])
                r_idx = self._ring1_recv[p]
                n_idx = int(r_idx.size)
                if n_idx > 0:
                    total = n_idx * n_cols
                    pkt, _ = self._get_slot_pkt_buf("batch_s", p, slot, total, is_send=True)
                    g, b = _grid_1d(total)
                    self._k_gather_rows(g, b, (garr_cnz, pkt, r_idx, np.int64(n_idx), np.int64(n_cols)))
                    send_bufs[p] = pkt
                    send_bytes[p] = total * 4
                else:
                    send_bufs[p] = None
                    send_bytes[p] = 0
            if self._ring1_recv_union.size > 0:
                total_z = int(self._ring1_recv_union.size) * n_cols
                g, b = _grid_1d(total_z)
                self._k_zero_rows(
                    g, b, (garr_cnz, self._ring1_recv_union, np.int64(self._ring1_recv_union.size), np.int64(n_cols))
                )
            # Pre-allocate ALL rbuf BEFORE prod_ev.record()!
            recv_plans = []
            for p in self.peers:
                s_idx = self._ring1_send[p]
                n_idx = int(s_idx.size)
                total = n_idx * n_cols
                if n_idx > 0:
                    rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, total, is_send=False)
                else:
                    rbuf, rbuf_new = None, False
                recv_plans.append((p, rbuf, rbuf_new, s_idx, n_idx, total))
            prod_ev = self._produced_ev[slot]
            prod_ev.record(compute_stream)
            for p in self.peers:
                st_s = self._stage_streams[p]
                st_s.wait_event(prod_ev)
                if gen > 2:
                    self.comm.gpu_wait_consumed(p, st_s, gen - 2)
                if send_bytes[p] > 0:
                    self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), send_bytes[p], st_s)
                self.comm.gpu_signal_ready(p, st_s, gen)
                self._send_done_ev[(p, slot)].record(st_s)
                self._send_done_recorded[(p, slot)] = True
            prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
            for p, rbuf, rbuf_new, _s_idx, _n_idx, total in recv_plans:
                st_r = self._recv_streams[p]
                if prev_unpacked is not None:
                    st_r.wait_event(prev_unpacked)
                if rbuf_new or prev_unpacked is None:
                    st_r.wait_event(prod_ev)
                self.comm.gpu_wait_ready(p, st_r, gen)
                if rbuf is not None:
                    self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), total * 4, st_r)
                self.comm.gpu_signal_consumed(p, st_r, gen)
                self._recv_done_ev[(p, slot)].record(st_r)
            copy_s = self._copy_stream
            copy_s.wait_event(prod_ev)
            for p in self.peers:
                copy_s.wait_event(self._recv_done_ev[(p, slot)])
            with copy_s:
                for _p, rbuf, _rbuf_new, s_idx, n_idx, total in recv_plans:
                    if rbuf is not None:
                        g, b = _grid_1d(total)
                        self._k_scatter_rows_add(g, b, (garr_cnz, rbuf, s_idx, np.int64(n_idx), np.int64(n_cols)))
            unp_ev = self._unpacked_ev[slot]
            unp_ev.record(copy_s)
            self._unpacked_recorded[slot] = True
            compute_stream.wait_event(unp_ev)
            self.gpu_flag_rounds += 1
        else:
            self._drain_async_streams()
            slot = self.comm.next_peer_slot()
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                n_idx = int(r_idx.size)
                if n_idx > 0:
                    total = n_idx * n_cols
                    pkt = self._get_pkt_buf("r1ca_s", p, total)
                    g, b = _grid_1d(total)
                    self._k_gather_rows(g, b, (garr_cnz, pkt, r_idx, np.int64(n_idx), np.int64(n_cols)))
                    self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=compute_stream)
                else:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=compute_stream)
            if self._ring1_recv_union.size > 0:
                total_z = int(self._ring1_recv_union.size) * n_cols
                g, b = _grid_1d(total_z)
                self._k_zero_rows(
                    g, b, (garr_cnz, self._ring1_recv_union, np.int64(self._ring1_recv_union.size), np.int64(n_cols))
                )
            compute_stream.synchronize()
            self.comm.barrier()
            for p in self.peers:
                s_idx = self._ring1_send[p]
                n_idx = int(s_idx.size)
                if n_idx == 0:
                    continue
                total = n_idx * n_cols
                rbuf = self._get_pkt_buf("r1ca_r", p, total)
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=compute_stream)
                if ok:
                    g, b = _grid_1d(total)
                    self._k_scatter_rows_add(g, b, (garr_cnz, rbuf, s_idx, np.int64(n_idx), np.int64(n_cols)))
            compute_stream.synchronize()
        self.ad_rounds += 1
        self.ad_halo_s += time.perf_counter() - t0

    def exchange_cell_1ring_nzc_fwd(self, arr_nzc: cp.ndarray) -> None:
        """In-place 1-ring cell halo exchange for (nz, n_local_cells) FP32 array."""
        t0 = time.perf_counter()
        compute_stream = cp.cuda.get_current_stream()
        n_rows = int(arr_nzc.shape[0])
        if self.gpu_flags_enabled:
            self._gpu_gen += 1
            gen = self._gpu_gen
            slot = (gen - 1) & 1
            send_bufs: Dict[int, Optional[cp.ndarray]] = {}
            send_bytes: Dict[int, int] = {}
            for p in self.peers:
                if self._send_done_recorded[(p, slot)]:
                    compute_stream.wait_event(self._send_done_ev[(p, slot)])
                s_idx = self._ring1_send[p]
                if s_idx.size > 0:
                    tot = n_rows * int(s_idx.size)
                    pkt, _ = self._get_slot_pkt_buf("batch_s", p, slot, tot, is_send=True)
                    self._pack_trailing_into(arr_nzc, pkt, s_idx)
                    send_bufs[p] = pkt
                    send_bytes[p] = tot * 4
                else:
                    send_bufs[p] = None
                    send_bytes[p] = 0
            # Pre-allocate ALL rbuf BEFORE prod_ev.record()!
            recv_plans = []
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                tot = n_rows * int(r_idx.size)
                if tot > 0:
                    rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, tot, is_send=False)
                else:
                    rbuf, rbuf_new = None, False
                recv_plans.append((p, rbuf, rbuf_new, r_idx, tot))
            prod_ev = self._produced_ev[slot]
            prod_ev.record(compute_stream)
            for p in self.peers:
                st_s = self._stage_streams[p]
                st_s.wait_event(prod_ev)
                if gen > 2:
                    self.comm.gpu_wait_consumed(p, st_s, gen - 2)
                if send_bytes[p] > 0:
                    self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), send_bytes[p], st_s)
                self.comm.gpu_signal_ready(p, st_s, gen)
                self._send_done_ev[(p, slot)].record(st_s)
                self._send_done_recorded[(p, slot)] = True
            prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
            for p, rbuf, rbuf_new, _r_idx, tot in recv_plans:
                st_r = self._recv_streams[p]
                if prev_unpacked is not None:
                    st_r.wait_event(prev_unpacked)
                if rbuf_new or prev_unpacked is None:
                    st_r.wait_event(prod_ev)
                self.comm.gpu_wait_ready(p, st_r, gen)
                if rbuf is not None:
                    self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), tot * 4, st_r)
                self.comm.gpu_signal_consumed(p, st_r, gen)
                self._recv_done_ev[(p, slot)].record(st_r)
            copy_s = self._copy_stream
            copy_s.wait_event(prod_ev)
            for p in self.peers:
                copy_s.wait_event(self._recv_done_ev[(p, slot)])
            with copy_s:
                for _p, rbuf, _rbuf_new, r_idx, _tot in recv_plans:
                    if rbuf is not None:
                        self._unpack_overwrite_trailing(arr_nzc, rbuf, r_idx)
            unp_ev = self._unpacked_ev[slot]
            unp_ev.record(copy_s)
            self._unpacked_recorded[slot] = True
            compute_stream.wait_event(unp_ev)
            self.gpu_flag_rounds += 1
        else:
            self._drain_async_streams()
            slot = self.comm.next_peer_slot()
            for p in self.peers:
                s_idx = self._ring1_send[p]
                if s_idx.size > 0:
                    pkt = self._pack_trailing(arr_nzc, s_idx, "r1n_s", p)
                    self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=compute_stream)
                else:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=compute_stream)
            compute_stream.synchronize()
            self.comm.barrier()
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                if r_idx.size == 0:
                    continue
                rbuf = self._get_pkt_buf("r1n_r", p, n_rows * int(r_idx.size))
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=compute_stream)
                if ok:
                    self._unpack_overwrite_trailing(arr_nzc, rbuf, r_idx)
            compute_stream.synchronize()
        self.fwd_rounds += 1
        self.fwd_halo_s += time.perf_counter() - t0

    def exchange_cell_1ring_nzc_ad(self, garr_nzc: cp.ndarray) -> None:
        """In-place exact transpose H_1ring^T for (nz, n_local_cells) FP32 array."""
        t0 = time.perf_counter()
        compute_stream = cp.cuda.get_current_stream()
        n_rows = int(garr_nzc.shape[0])
        if self.gpu_flags_enabled:
            self._gpu_gen += 1
            gen = self._gpu_gen
            slot = (gen - 1) & 1
            send_bufs: Dict[int, Optional[cp.ndarray]] = {}
            send_bytes: Dict[int, int] = {}
            for p in self.peers:
                if self._send_done_recorded[(p, slot)]:
                    compute_stream.wait_event(self._send_done_ev[(p, slot)])
                r_idx = self._ring1_recv[p]
                if r_idx.size > 0:
                    tot = n_rows * int(r_idx.size)
                    pkt, _ = self._get_slot_pkt_buf("batch_s", p, slot, tot, is_send=True)
                    self._pack_trailing_into(garr_nzc, pkt, r_idx)
                    send_bufs[p] = pkt
                    send_bytes[p] = tot * 4
                else:
                    send_bufs[p] = None
                    send_bytes[p] = 0
            if self._ring1_recv_union.size > 0:
                self._zero_trailing(garr_nzc, self._ring1_recv_union)
            # Pre-allocate ALL rbuf BEFORE prod_ev.record()!
            recv_plans = []
            for p in self.peers:
                s_idx = self._ring1_send[p]
                tot = n_rows * int(s_idx.size)
                if tot > 0:
                    rbuf, rbuf_new = self._get_slot_pkt_buf("batch_r", p, slot, tot, is_send=False)
                else:
                    rbuf, rbuf_new = None, False
                recv_plans.append((p, rbuf, rbuf_new, s_idx, tot))
            prod_ev = self._produced_ev[slot]
            prod_ev.record(compute_stream)
            for p in self.peers:
                st_s = self._stage_streams[p]
                st_s.wait_event(prod_ev)
                if gen > 2:
                    self.comm.gpu_wait_consumed(p, st_s, gen - 2)
                if send_bytes[p] > 0:
                    self.comm.send_peer_ptr_to_shm(p, slot, int(send_bufs[p].data.ptr), send_bytes[p], st_s)
                self.comm.gpu_signal_ready(p, st_s, gen)
                self._send_done_ev[(p, slot)].record(st_s)
                self._send_done_recorded[(p, slot)] = True
            prev_unpacked = self._unpacked_ev[slot] if self._unpacked_recorded[slot] else None
            for p, rbuf, rbuf_new, _s_idx, tot in recv_plans:
                st_r = self._recv_streams[p]
                if prev_unpacked is not None:
                    st_r.wait_event(prev_unpacked)
                if rbuf_new or prev_unpacked is None:
                    st_r.wait_event(prod_ev)
                self.comm.gpu_wait_ready(p, st_r, gen)
                if rbuf is not None:
                    self.comm.recv_peer_shm_to_ptr(p, slot, int(rbuf.data.ptr), tot * 4, st_r)
                self.comm.gpu_signal_consumed(p, st_r, gen)
                self._recv_done_ev[(p, slot)].record(st_r)
            copy_s = self._copy_stream
            copy_s.wait_event(prod_ev)
            for p in self.peers:
                copy_s.wait_event(self._recv_done_ev[(p, slot)])
            with copy_s:
                for _p, rbuf, _rbuf_new, s_idx, _tot in recv_plans:
                    if rbuf is not None:
                        self._scatter_add_trailing(garr_nzc, rbuf, s_idx)
            unp_ev = self._unpacked_ev[slot]
            unp_ev.record(copy_s)
            self._unpacked_recorded[slot] = True
            compute_stream.wait_event(unp_ev)
            self.gpu_flag_rounds += 1
        else:
            self._drain_async_streams()
            slot = self.comm.next_peer_slot()
            for p in self.peers:
                r_idx = self._ring1_recv[p]
                if r_idx.size > 0:
                    pkt = self._pack_trailing(garr_nzc, r_idx, "r1na_s", p)
                    self.comm.send_peer_gpu_to_shm(p, slot, pkt, stream=compute_stream)
                else:
                    self.comm.send_peer_gpu_to_shm(p, slot, None, stream=compute_stream)
            if self._ring1_recv_union.size > 0:
                self._zero_trailing(garr_nzc, self._ring1_recv_union)
            compute_stream.synchronize()
            self.comm.barrier()
            for p in self.peers:
                s_idx = self._ring1_send[p]
                if s_idx.size == 0:
                    continue
                rbuf = self._get_pkt_buf("r1na_r", p, n_rows * int(s_idx.size))
                ok, _ = self.comm.recv_peer_shm_to_gpu(p, slot, rbuf, stream=compute_stream)
                if ok:
                    self._scatter_add_trailing(garr_nzc, rbuf, s_idx)
            compute_stream.synchronize()
        self.ad_rounds += 1
        self.ad_halo_s += time.perf_counter() - t0

    # --- CudaDryDycoreDriver HaloExchanger protocol ---

    def begin_step(self, step: int) -> None:
        self._step = int(step)

    def end_step(self) -> None:
        self._step = None

    def _state_diag_fields(self, state: Any, saved: Any, *, include_scalars: bool) -> List[Tuple[str, cp.ndarray, str]]:
        fields: List[Tuple[str, cp.ndarray, str]] = [
            ("rho", state.rho, "cell"),
            ("rho_theta", state.rho_theta, "cell"),
            ("rho_u", state.rho_u, "edge"),
            ("rho_w", state.rho_w, "cell"),
        ]
        if include_scalars:
            fields.append(("scalars", state.scalars, "cell"))
        for attr, kind in (
            ("u", "edge"),
            ("w", "cell"),
            ("rho_edge", "edge"),
            ("pressure_p", "cell"),
            ("rtheta_p", "cell"),
            ("exner", "cell"),
            ("theta_m", "cell"),
            ("rho_p", "cell"),
            ("ru_avg", "edge"),
            ("ww_avg", "cell"),
        ):
            arr = getattr(saved, attr, None)
            if isinstance(arr, cp.ndarray):
                fields.append((attr, arr, kind))
        return fields

    def _physics_fields(self, state: Any, saved: Any) -> List[Tuple[str, cp.ndarray, str]]:
        return [("physics/" + n, a, k) for n, a, k in self._state_diag_fields(state, saved, include_scalars=True)]

    def _round(self, letter: str, fields: Sequence[Tuple[str, Any, str]], *, interior_work=None) -> None:
        self.exchange_fwd(fields, tag=letter, interior_work=interior_work)

    def round_step_boundary(self, state: Any, saved: Any, dynamics_tendencies: Any = None) -> None:
        fields = self._physics_fields(state, saved)
        if dynamics_tendencies is not None:
            for name in ("rthdynten", "rqvdynten"):
                arr = getattr(dynamics_tendencies, name, None)
                if isinstance(arr, cp.ndarray):
                    fields.append(("physics/" + name, arr, "cell"))
        self._round("A", fields)

    def round_stage_entry(self, state: Any, saved: Any) -> None:
        self._round("B", self._state_diag_fields(state, saved, include_scalars=False))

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
        self._round("E", [("scale_in", scale_in, "cell"), ("scale_out", scale_out, "cell")])

    def round_physics_candidate(self, atmosphere: Any) -> None:
        self._round("P", self._physics_fields(atmosphere.state, atmosphere.saved))

    @contextlib.contextmanager
    def observing_halo_f32(self, dycore: Any, eng: Any) -> Iterator["_FastObservingHaloExchangerF32"]:
        """Attach pure-FP32 exact halo AD observer to dycore for one taped dynamics step."""
        # Lazily enable forward Round C interior/halo overlap for subsequent non-taped forward passes
        if self.overlap_enabled and self.interior_edge_mask is None:
            mesh = getattr(getattr(dycore, "atmosphere", None), "mesh", None)
            horiz = getattr(dycore, "horizontal", None)
            if mesh is not None and hasattr(mesh, "cells_on_edge"):
                self.attach_interior_mask(
                    mesh.cells_on_edge,
                    nedges=(int(horiz.nedges) if horiz is not None and hasattr(horiz, "nedges") else None),
                )
        orig = dycore.halo_exchanger_v841
        wrapper = _FastObservingHaloExchangerF32(self, eng)
        dycore.halo_exchanger_v841 = wrapper
        horiz = getattr(dycore, "horizontal", None)
        orig_capture = getattr(horiz, "capture_rtheta_pp_old", None) if horiz is not None else None
        if orig_capture is not None:
            def _observed_capture_rtheta_pp_old(rtheta_pp, *, small_step: int):
                out = orig_capture(rtheta_pp, small_step=small_step)
                if (
                    int(small_step) > 1
                    and not eng._in_hook
                    and isinstance(rtheta_pp, cp.ndarray)
                    and isinstance(out, cp.ndarray)
                    and int(rtheta_pp.data.ptr) != int(out.data.ptr)
                ):
                    if eng.active:
                        eng.record_copy_edge(rtheta_pp, out)
                return out
            horiz.capture_rtheta_pp_old = _observed_capture_rtheta_pp_old
        try:
            yield wrapper
        finally:
            dycore.halo_exchanger_v841 = orig
            if orig_capture is not None and horiz is not None:
                horiz.capture_rtheta_pp_old = orig_capture


class _FastObservingHaloExchangerF32:
    """Zero-copy pure-FP32 wrapper recording exact H^T custom ops onto PrunedSnapshotHbmAdjointEngine."""

    def __init__(self, base: ShmHaloExchanger, engine: Any) -> None:
        self._base = base
        self._engine = engine
        self._round_seq = 0

    @property
    def tables(self):
        return self._base.tables

    @property
    def start_levels_read_only(self) -> bool:
        return True

    @property
    def fct_scale_parts(self) -> int:
        return self._base.fct_scale_parts

    @property
    def interior_edge_mask(self) -> None:
        # Taped AD replay MUST use standard divergence_damping_f32 (not divergence_damping_selected_f32,
        # which has no fast_gather AD row) to keep wengert_hits=0 and unhandled_kernels=0!
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def begin_step(self, step: int) -> None:
        self._base.begin_step(step)

    def end_step(self) -> None:
        self._base.end_step()

    def _round(self, letter: str, fields: Sequence[Tuple[str, Any, str]], *, interior_work=None) -> None:
        eng = self._engine
        if (not eng.active) or eng._in_hook:
            return self._base._round(letter, fields, interior_work=interior_work)

        seq = self._round_seq
        self._round_seq += 1
        tag = f"r{seq}:{letter}"

        # Forward halo exchange executes directly on the FULL contiguous (padded or unpadded) arrays!
        prev_hook = eng._in_hook
        eng._in_hook = True
        try:
            self._base.exchange_fwd(fields, tag=tag)
        finally:
            eng._in_hook = prev_hook

        # Record exact reverse H^T custom op on eng's HBM tape (offload_intermediates=True in Tuned!)
        if eng.offload_intermediates:
            tokens = [(name, eng._tok(arr), kind, tuple(arr.shape)) for name, arr, kind in fields]
            for _, tok, _, _ in tokens:
                eng._written_ptrs.add(tok.bid)
                eng._host_val_by_bid.pop(tok.bid, None)

            def _rev_halo_offload(toks=tokens, rtag=tag):
                req = []
                gvs = []
                for name, tok, kind, shape in toks:
                    gv = eng.grad_view(tok, create=False)
                    if gv is not None and not gv.flags.c_contiguous:
                        gv_c = cp.ascontiguousarray(gv, dtype=cp.float32)
                        gvs.append((tok, gv, True))
                        req.append((name, gv_c, kind, shape))
                    else:
                        gvs.append((tok, gv, False))
                        req.append((name, gv, kind, shape))
                updated = self._base.exchange_ad(req, tag=rtag, uniform_active=True)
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
            for name, arr, kind in fields:
                eng.pin(arr)
                eng._written_ptrs.add(int(arr.data.ptr))
                pinned.append((name, arr, kind, tuple(arr.shape)))

            def _rev_halo(items=pinned, rtag=tag):
                req = []
                gvs = []
                for name, arr, kind, shape in items:
                    gv = eng.grad_view(arr, create=False)
                    if gv is not None and not gv.flags.c_contiguous:
                        gv_c = cp.ascontiguousarray(gv, dtype=cp.float32)
                        gvs.append((arr, gv, True))
                        req.append((name, gv_c, kind, shape))
                    else:
                        gvs.append((arr, gv, False))
                        req.append((name, gv, kind, shape))
                updated = self._base.exchange_ad(req, tag=rtag, uniform_active=True)
                for (arr, orig_gv, was_copied), new_gv in zip(gvs, updated):
                    if new_gv is None:
                        continue
                    if orig_gv is None:
                        dst = eng.grad_view(arr, create=True)
                        dst[...] = new_gv
                    elif was_copied:
                        orig_gv[...] = new_gv

            eng.record_custom_op(f"halo::{tag}", _rev_halo, snapshot_ids=(), auto_restore=False)

        if interior_work is not None:
            interior_work()

    def round_step_boundary(self, state: Any, saved: Any, dynamics_tendencies: Any = None) -> None:
        fields = self._base._physics_fields(state, saved)
        if dynamics_tendencies is not None:
            for name in ("rthdynten", "rqvdynten"):
                arr = getattr(dynamics_tendencies, name, None)
                if isinstance(arr, cp.ndarray):
                    fields.append(("physics/" + name, arr, "cell"))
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
        fields = [("scale_in", scale_in, "cell"), ("scale_out", scale_out, "cell")]
        eng = self._engine
        if bool(getattr(eng, "freeze_fct_limiter_ad", False)) and eng.active and (not eng._in_hook):
            # Frozen FCT limiter AD: d(scale_in, scale_out)/dq == 0 identically across all ranks.
            # Run exact nonlinear forward Round E, invalidate primal snapshot cache for scale_in/out
            # so fct_limit_horizontal_elem_v841 captures post-halo scales, and SKIP empty reverse op!
            prev_hook = eng._in_hook
            eng._in_hook = True
            try:
                self._base.exchange_fwd(fields, tag=f"E_frozen_p{part}")
            finally:
                eng._in_hook = prev_hook
            if eng.offload_intermediates:
                for _, arr, _ in fields:
                    tok = eng._tok(arr)
                    eng._written_ptrs.add(tok.bid)
                    eng._host_val_by_bid.pop(tok.bid, None)
            else:
                for _, arr, _ in fields:
                    eng._written_ptrs.add(int(arr.data.ptr))
            self._base.skipped_frozen_e_ad_rounds += 1
            return
        self._round("E", fields)

    def round_physics_candidate(self, atmosphere: Any) -> None:
        self._round("P", self._base._physics_fields(atmosphere.state, atmosphere.saved))


# =============================================================================
# 4. DISTRIBUTED GEOMETRY, ZERO-SEAM B^{1/2}, AND CONTROL TRANSFORM
# =============================================================================

@dataclass
class LocalMpasGpuGeometry:
    """Partition-local MPAS GPU geometry carrying EXACT global degrees/weights & global coarse-grid metadata."""
    nCells: int
    nOwnedCells: int
    nVert: int
    maxEdges: int
    cellsOnCell: cp.ndarray          # (nLocalCells, maxEdges) 0-based local ids, -1 for absent
    nEdgesOnCell: cp.ndarray         # (nLocalCells,)
    invSqrtDeg: cp.ndarray           # (nLocalCells,) sliced from EXACT global invSqrtDeg!
    areaCell: cp.ndarray             # (nLocalCells,)
    bdyWeight: cp.ndarray            # (nLocalCells,) sliced from EXACT global bdyWeight!
    dz: cp.ndarray
    z_mid: cp.ndarray
    z_agl: cp.ndarray
    lat_deg: np.ndarray              # (nLocalCells,)
    lon_deg: np.ndarray              # (nLocalCells,)
    z_mid_np: np.ndarray
    z_agl_np: np.ndarray
    dx_cell_km: np.ndarray           # (nLocalCells,) sliced from global dx_cell_km
    global_lat_deg: np.ndarray       # kept on CPU for exact global coarse-grid construction
    global_lon_deg: np.ndarray
    global_n_cells: int
    on_a_sphere: bool
    mesh_topology: str
    cell_l2g: Optional[np.ndarray] = None  # (nLocalCells,) global numbers, the owned cells first


def build_local_mpas_gpu_geometry(
    init_nc_path: Path | str,
    layout: Any,
    *,
    mesh_topology: str = "auto",
) -> LocalMpasGpuGeometry:
    """Build exact partition-local geometry from init_nc + PartitionLayout (preserving global degrees & weights)."""
    c_l2g = np.asarray(layout.cell_l2g, dtype=np.int64)
    n_local = int(layout.n_local_cells)
    n_owned = int(layout.n_owned_cells)
    with nc.Dataset(str(init_nc_path), "r") as ds:
        nCells_g = int(len(ds.dimensions["nCells"]))
        nVert = int(len(ds.dimensions["nVertLevels"]))
        coc_g = np.asarray(ds["cellsOnCell"][:], dtype=np.int32) - 1
        eoc_g = np.asarray(ds["edgesOnCell"][:], dtype=np.int32) - 1
        neoc_g = np.asarray(ds["nEdgesOnCell"][:], dtype=np.int32)
        area_g = np.asarray(ds["areaCell"][:], dtype=np.float64)
        lat_g = np.asarray(ds["latCell"][:], dtype=np.float64)
        lon_g = np.asarray(ds["lonCell"][:], dtype=np.float64)
        zgrid_loc = np.asarray(ds["zgrid"][c_l2g], dtype=np.float64)
        if zgrid_loc.ndim == 3:
            zgrid_loc = zgrid_loc[0]
        bdy_g = np.asarray(ds["bdyMaskCell"][:], dtype=np.int32) if "bdyMaskCell" in ds.variables else np.zeros(nCells_g, dtype=np.int32)
        topo_info = detect_mesh_topology(ds, requested_mode=mesh_topology)
        dx_g = compute_cell_dx_km(ds)

    lat_deg_g = np.degrees(lat_g) if np.max(np.abs(lat_g)) <= 3.2 else lat_g
    lon_deg_g = np.degrees(lon_g) if np.max(np.abs(lon_g)) <= 6.5 else lon_g
    lon_deg_g = np.where(lon_deg_g > 180.0, lon_deg_g - 360.0, lon_deg_g)

    maxEdges = int(coc_g.shape[1])
    valid_g = np.zeros_like(coc_g, dtype=bool)
    for j in range(maxEdges):
        valid_g[:, j] = (j < neoc_g) & (coc_g[:, j] >= 0) & (coc_g[:, j] < nCells_g) & (eoc_g[:, j] >= 0)
    coc_clean_g = np.where(valid_g, coc_g, -1).astype(np.int32)

    has_open_g = np.any((np.arange(maxEdges)[None, :] < neoc_g[:, None]) & (~valid_g), axis=1)
    bdy_w_g = np.where(bdy_g == 0, 1.0, np.clip((5.0 - bdy_g) / 5.0, 0.0, 1.0)).astype(np.float32)
    bdy_w_g = np.where(has_open_g | (bdy_g >= 5), 0.0, bdy_w_g).astype(np.float32)

    deg_g = np.zeros(nCells_g, dtype=np.float64)
    for j in range(maxEdges):
        m = valid_g[:, j]
        nb = np.where(m, coc_clean_g[:, j], 0)
        deg_g += np.where(m & (bdy_w_g[nb] > 0.0), 1.0, 0.0)
    inv_sqrt_deg_g = (1.0 / np.sqrt(np.maximum(1.0, deg_g))).astype(np.float32)

    # Remap cellsOnCell for local cells into local 0-based indices (-1 if outside local domain)
    g2l = np.full((nCells_g,), -1, dtype=np.int32)
    g2l[c_l2g] = np.arange(n_local, dtype=np.int32)
    coc_loc_g = coc_clean_g[c_l2g]
    coc_loc = np.where(coc_loc_g >= 0, g2l[np.maximum(0, coc_loc_g)], -1).astype(np.int32)

    dz_loc = np.maximum(10.0, zgrid_loc[:, 1:] - zgrid_loc[:, :-1]).astype(np.float32)
    z_mid_loc = (0.5 * (zgrid_loc[:, 1:] + zgrid_loc[:, :-1])).astype(np.float32)
    z_agl_loc = np.maximum(0.0, z_mid_loc - zgrid_loc[:, 0:1].astype(np.float32)).astype(np.float32)

    return LocalMpasGpuGeometry(
        nCells=n_local,
        nOwnedCells=n_owned,
        nVert=nVert,
        maxEdges=maxEdges,
        cellsOnCell=cp.asarray(np.ascontiguousarray(coc_loc)),
        nEdgesOnCell=cp.asarray(np.ascontiguousarray(neoc_g[c_l2g])),
        invSqrtDeg=cp.asarray(np.ascontiguousarray(inv_sqrt_deg_g[c_l2g])),
        areaCell=cp.asarray(np.ascontiguousarray(area_g[c_l2g].astype(np.float32))),
        bdyWeight=cp.asarray(np.ascontiguousarray(bdy_w_g[c_l2g])),
        dz=cp.asarray(dz_loc),
        z_mid=cp.asarray(z_mid_loc),
        z_agl=cp.asarray(z_agl_loc),
        lat_deg=np.ascontiguousarray(lat_deg_g[c_l2g]),
        lon_deg=np.ascontiguousarray(lon_deg_g[c_l2g]),
        z_mid_np=z_mid_loc,
        z_agl_np=z_agl_loc,
        dx_cell_km=np.ascontiguousarray(dx_g[c_l2g]),
        global_lat_deg=lat_deg_g,
        global_lon_deg=lon_deg_g,
        global_n_cells=nCells_g,
        on_a_sphere=bool(topo_info.on_a_sphere),
        mesh_topology=str(topo_info.topology),
        cell_l2g=np.ascontiguousarray(c_l2g),
    )


class DistributedMultiScaleMpasB:
    """Exact distributed self-adjoint Multi-Scale 3D Voronoi B^{1/2} (ZERO partition seams!).

    Input/output shape: (nOwnedCells, nVert) FP32.
    Before every horizontal diffusion pass, exchanges 1-ring cell halos across ranks so
    mpas_sym_diffuse_h_owned_f32 matches global MultiScaleMpasB BITWISE on owned cells!
    """

    def __init__(
        self,
        geom: LocalMpasGpuGeometry,
        halo_exch: ShmHaloExchanger,
        scales: Tuple[Tuple[float, int, int], ...] = (
            (0.35, 3, 1),
            (0.35, 10, 2),
            (0.30, 36, 3),
        ),
        alpha_h: float = 0.45,
        beta_v: float = 0.25,
        passes_as_given: bool = False,
    ) -> None:
        from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import _get_dyn_mod, fine_cell_km, passes_for_cells

        self.geom = geom
        self.halo_exch = halo_exch
        self.scales = scales if passes_as_given else passes_for_cells(
            scales, fine_cell_km(geom.areaCell[: geom.nOwnedCells], total=halo_exch.comm.allreduce_sum_f64))
        self.alpha_h = float(alpha_h)
        self.beta_v = float(beta_v)
        self._k_h_owned = get_halo_f32_mod().get_function("mpas_sym_diffuse_h_owned_f32")
        self._k_v = _get_dyn_mod().get_function("mpas_sym_diffuse_v_f32")
        self._buf_a = cp.zeros((geom.nCells, geom.nVert), dtype=cp.float32)
        self._buf_b = cp.zeros((geom.nCells, geom.nVert), dtype=cp.float32)
        self._buf_acc = cp.empty((geom.nOwnedCells, geom.nVert), dtype=cp.float32)

    def apply_sqrt(self, x_owned: cp.ndarray, out: Optional[cp.ndarray] = None) -> cp.ndarray:
        """Apply strictly self-adjoint distributed B^{1/2}: (nOwnedCells, nz) -> (nOwnedCells, nz)."""
        g = self.geom
        n_own = g.nOwnedCells
        nz = g.nVert
        n_tot_own = n_own * nz
        tpb = 256
        blocks = (n_tot_own + tpb - 1) // tpb
        acc = self._buf_acc if out is None else out
        acc.fill(0.0)

        for w, kh, kv in self.scales:
            if w == 0.0:
                continue
            cur = self._buf_a
            nxt = self._buf_b
            cur[:n_own] = x_owned
            for _ in range(kv):
                self._k_v((blocks,), (tpb,), (n_own, nz, np.float32(self.beta_v), cur, nxt))
                cur, nxt = nxt, cur
            for _ in range(kh):
                self.halo_exch.exchange_cell_1ring_cnz_fwd(cur)
                self._k_h_owned(
                    (blocks,), (tpb,),
                    (n_own, g.nCells, nz, g.maxEdges, g.cellsOnCell, g.nEdgesOnCell,
                     g.invSqrtDeg, g.bdyWeight, np.float32(self.alpha_h), cur, nxt),
                )
                cur, nxt = nxt, cur
            for _ in range(kv):
                self._k_v((blocks,), (tpb,), (n_own, nz, np.float32(self.beta_v), cur, nxt))
                cur, nxt = nxt, cur
            acc += np.float32(w) * cur[:n_own]
        return acc.copy() if out is None else acc

    def apply_sqrt_t(self, x_owned: cp.ndarray) -> cp.ndarray:
        """The transpose: the filter is self-adjoint over all ranks."""
        return self.apply_sqrt(x_owned)

    def like(self, scales: Tuple[Tuple[float, int, int], ...]) -> "DistributedMultiScaleMpasB":
        return DistributedMultiScaleMpasB(self.geom, self.halo_exch, scales, self.alpha_h, self.beta_v, passes_as_given=True)


class DistributedSphericalSynopticCoarseB:
    """Exact-transpose distributed 3D Spherical Synoptic B_syn^{1/2} (ZERO seams!).

    Builds identical global Fibonacci coarse nodes on all ranks, interpolates onto owned
    cells in fwd, and allreduces coarse-node cotangents in adj.
    """

    def __init__(
        self,
        geom: LocalMpasGpuGeometry,
        comm: ShmComm,
        *,
        dx_km: float = 25.0,
        corr_km: float = 240.0,
        vert_corr_levels: float = 4.5,
        max_nodes: int = 1600,
        focus_bounds_snwe: Optional[Sequence[float]] = None,
        focus_node_fraction: float = 0.75,
    ) -> None:
        self.comm = comm
        self.nOwned = int(geom.nOwnedCells)
        self.nz = int(geom.nVert)
        xyz_g = latlon_to_unit_xyz(geom.global_lat_deg, geom.global_lon_deg)
        xyz_own = latlon_to_unit_xyz(geom.lat_deg[:self.nOwned], geom.lon_deg[:self.nOwned])
        fb_res = (
            _build_focus_box_fibonacci_nodes(
                geom.global_lat_deg, geom.global_lon_deg, focus_bounds_snwe,
                max_nodes=max_nodes, focus_node_fraction=focus_node_fraction,
            )
            if focus_bounds_snwe is not None
            else None
        )
        if fb_res is not None:
            nodes_xyz, cap_dx, shell_dx, n_cap, _n_sh = fb_res
            self.eff_dx_km = float(cap_dx)
            self.n_nodes = int(nodes_xyz.shape[0])
            self.coarse_size = self.n_nodes * self.nz
            eff_corr_cap = max(float(corr_km), 0.85 * float(cap_dx))
            eff_corr_sh = max(float(corr_km), 0.85 * float(shell_dx))
            node_corr = np.empty((self.n_nodes,), dtype=np.float64)
            node_corr[:n_cap] = eff_corr_cap
            node_corr[n_cap:] = eff_corr_sh
            Sh_np = _build_symmetric_spherical_kernel(
                nodes_xyz, corr_km=eff_corr_cap, l1_norm=True, node_corr_km=node_corr
            )
        else:
            nodes_xyz, self.eff_dx_km = _build_active_fibonacci_nodes(
                xyz_g, dx_km=max(float(dx_km), float(corr_km) / 4.0), corr_km=float(corr_km), max_nodes=max_nodes
            )
            self.n_nodes = int(nodes_xyz.shape[0])
            self.coarse_size = self.n_nodes * self.nz
            eff_corr = max(float(corr_km), 0.85 * self.eff_dx_km)
            Sh_np = _build_symmetric_spherical_kernel(nodes_xyz, corr_km=eff_corr, l1_norm=True)

        z_idx = np.arange(self.nz, dtype=np.float64)
        sig_v = max(0.5, float(vert_corr_levels) / math.sqrt(2.0))
        Kz = np.exp(-0.5 * ((z_idx[:, None] - z_idx[None, :]) ** 2) / (sig_v * sig_v))
        rz = np.sqrt(np.maximum(1e-12, np.sum(Kz, axis=1)))
        Sz = Kz / (rz[:, None] * rz[None, :])
        Sz = Sz / max(1e-12, float(np.mean(np.sum(Sz, axis=1))))
        Gz_np = (0.5 * (Sz + Sz.T)).astype(np.float32)

        idx_np, w_np = smooth_interp_weights(xyz_own, nodes_xyz)
        self.k_nn = int(idx_np.shape[1])
        self._Sh = cp.asarray(Sh_np, dtype=cp.float32)
        self._Gz = cp.asarray(Gz_np, dtype=cp.float32)
        self._idx = cp.asarray(idx_np, dtype=cp.int32)
        self._w = cp.asarray(w_np, dtype=cp.float32)

    def fwd(self, v_syn_flat: cp.ndarray) -> cp.ndarray:
        v2d = v_syn_flat.astype(cp.float32).reshape(self.n_nodes, self.nz)
        sm = (self._Sh @ v2d) @ self._Gz.T
        out = cp.zeros((self.nOwned, self.nz), dtype=cp.float32)
        for j in range(self.k_nn):
            out += self._w[:, j : j + 1] * sm[self._idx[:, j]]
        return out

    def adj(self, adj_owned_cnz: cp.ndarray) -> cp.ndarray:
        adj_sm_loc = cp.zeros((self.n_nodes, self.nz), dtype=cp.float32)
        for j in range(self.k_nn):
            add_at(adj_sm_loc, self._idx[:, j], adj_owned_cnz * self._w[:, j : j + 1])
        adj_sm = self.comm.allreduce_sum_f32(adj_sm_loc)
        return ((self._Sh.T @ adj_sm) @ self._Gz).ravel().astype(cp.float32)


class DistributedRegionalSynopticCoarseB:
    """Exact-transpose distributed regional 3D SynopticCoarseB using global lat/lon bounding box."""

    def __init__(self, geom: LocalMpasGpuGeometry, comm: ShmComm, *, dx_km: float = 25.0, corr_km: float = 240.0) -> None:
        from .all7_obs_operators_gpu import _get_syn_mod

        self.comm = comm
        self.nOwned = int(geom.nOwnedCells)
        self.nz = int(geom.nVert)
        self._mod = _get_syn_mod()
        lat_min = float(np.min(geom.global_lat_deg)) - 0.3
        lat_max = float(np.max(geom.global_lat_deg)) + 0.3
        lon_min = float(np.min(geom.global_lon_deg)) - 0.3
        lon_max = float(np.max(geom.global_lon_deg)) + 0.3
        dlat = dx_km / 111.32
        dlon = dx_km / (111.32 * max(0.2, math.cos(math.radians(float(np.mean(geom.global_lat_deg))))))
        self.ny = int(math.ceil((lat_max - lat_min) / dlat)) + 1
        self.nx = int(math.ceil((lon_max - lon_min) / dlon)) + 1
        self.coarse_size = self.ny * self.nx * self.nz

        def _gauss_mat(n: int, sigma_pts: float) -> cp.ndarray:
            idx = np.arange(n, dtype=np.float64)
            K = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) ** 2) / max(1e-6, sigma_pts ** 2))
            row_sum = np.sqrt(np.sum(K, axis=1))
            S = K / (row_sum[:, None] * row_sum[None, :])
            mean_l1 = float(np.mean(np.sum(S, axis=1)))
            return cp.asarray((S / max(1e-12, mean_l1)).astype(np.float32))

        self.Gy = _gauss_mat(self.ny, corr_km / dx_km / math.sqrt(2.0))
        self.Gx = _gauss_mat(self.nx, corr_km / dx_km / math.sqrt(2.0))
        self.Gz = _gauss_mat(self.nz, 4.5 / math.sqrt(2.0))

        fy = (geom.lat_deg[:self.nOwned] - lat_min) / dlat
        fx = (geom.lon_deg[:self.nOwned] - lon_min) / dlon
        iy0 = np.clip(np.floor(fy).astype(np.int32), 0, self.ny - 2)
        ix0 = np.clip(np.floor(fx).astype(np.int32), 0, self.nx - 2)
        self.iy0_d = cp.asarray(iy0)
        self.ix0_d = cp.asarray(ix0)
        self.wy1_d = cp.asarray(np.clip(fy - iy0, 0.0, 1.0).astype(np.float32))
        self.wx1_d = cp.asarray(np.clip(fx - ix0, 0.0, 1.0).astype(np.float32))

    def _smooth_sym(self, v3d: cp.ndarray) -> cp.ndarray:
        a = cp.einsum("ab,bxk->axk", self.Gy, v3d)
        b = cp.einsum("xy,ayk->axk", self.Gx, a)
        c = cp.einsum("kl,axl->axk", self.Gz, b)
        return cp.ascontiguousarray(c, dtype=cp.float32)

    def fwd(self, v_syn_flat: cp.ndarray) -> cp.ndarray:
        sm = self._smooth_sym(v_syn_flat.reshape(self.ny, self.nx, self.nz))
        out = cp.empty((self.nOwned, self.nz), dtype=cp.float32)
        tot = self.nOwned * self.nz
        tpb = 256
        self._mod.get_function("syn_c2m_fwd_f32")(
            ((tot + tpb - 1) // tpb,), (tpb,),
            (self.nOwned, self.nz, self.ny, self.nx, self.iy0_d, self.ix0_d, self.wy1_d, self.wx1_d, sm, out),
        )
        return out

    def adj(self, adj_owned_cnz: cp.ndarray) -> cp.ndarray:
        adj_c = cp.zeros((self.ny, self.nx, self.nz), dtype=cp.float32)
        t = self.__dict__.get("_c2m_t")
        if t is None:
            t = self._c2m_t = BilinearCoarseTranspose(self.iy0_d, self.ix0_d, self.wy1_d, self.wx1_d, self.ny, self.nx)
        t.apply(adj_owned_cnz, adj_c)
        adj_c = self.comm.allreduce_sum_f32(adj_c)
        return self._smooth_sym(adj_c).ravel()


class DistributedSurface2DCoarseB:
    """Exact-transpose distributed 2D Surface B^{1/2} (spherical for global_vr, global box for regional)."""

    def __init__(
        self,
        geom: LocalMpasGpuGeometry,
        comm: ShmComm,
        *,
        dx_km: float = 18.0,
        corr_km: float = 45.0,
        max_nodes: int = 1600,
        focus_bounds_snwe: Optional[Sequence[float]] = None,
        focus_node_fraction: float = 0.80,
    ) -> None:
        self.comm = comm
        self.nOwned = int(geom.nOwnedCells)
        self._spherical = (geom.mesh_topology == "global_vr") or spans_dateline_or_high_lat(
            geom.global_lat_deg, geom.global_lon_deg
        )
        if self._spherical:
            xyz_g = latlon_to_unit_xyz(geom.global_lat_deg, geom.global_lon_deg)
            xyz_own = latlon_to_unit_xyz(geom.lat_deg[:self.nOwned], geom.lon_deg[:self.nOwned])
            fb_res = (
                _build_focus_box_fibonacci_nodes(
                    geom.global_lat_deg, geom.global_lon_deg, focus_bounds_snwe,
                    max_nodes=max_nodes, focus_node_fraction=focus_node_fraction,
                )
                if focus_bounds_snwe is not None
                else None
            )
            if fb_res is not None:
                nodes_xyz, cap_dx, shell_dx, n_cap, _n_sh = fb_res
                self.eff_dx_km = float(cap_dx)
                self.n_nodes = int(nodes_xyz.shape[0])
                self.coarse_size = self.n_nodes
                eff_corr_cap = max(float(corr_km), 0.85 * float(cap_dx))
                eff_corr_sh = max(float(corr_km), 0.85 * float(shell_dx))
                node_corr = np.empty((self.n_nodes,), dtype=np.float64)
                node_corr[:n_cap] = eff_corr_cap
                node_corr[n_cap:] = eff_corr_sh
                self._S = cp.asarray(
                    _build_symmetric_spherical_kernel(
                        nodes_xyz, corr_km=eff_corr_cap, l1_norm=False, node_corr_km=node_corr
                    )
                )
            else:
                nodes_xyz, eff_dx = _build_active_fibonacci_nodes(
                    xyz_g, dx_km=float(dx_km), corr_km=float(corr_km), max_nodes=max_nodes
                )
                self.eff_dx_km = float(eff_dx)
                self.n_nodes = int(nodes_xyz.shape[0])
                self.coarse_size = self.n_nodes
                eff_corr = max(float(corr_km), 0.85 * eff_dx)
                self._S = cp.asarray(_build_symmetric_spherical_kernel(nodes_xyz, corr_km=eff_corr, l1_norm=False))
            idx_np, w_np = smooth_interp_weights(xyz_own, nodes_xyz)
            w_np = named_spread_weights(idx_np, w_np, cp.asnumpy(self._S))
            self.k_nn = int(idx_np.shape[1])
            self._idx = cp.asarray(idx_np, dtype=cp.int32)
            self._w = cp.asarray(w_np, dtype=cp.float32)
        else:
            lat_min = float(np.min(geom.global_lat_deg)) - 0.3
            lat_max = float(np.max(geom.global_lat_deg)) + 0.3
            lon_min = float(np.min(geom.global_lon_deg)) - 0.3
            lon_max = float(np.max(geom.global_lon_deg)) + 0.3
            dlat = dx_km / 111.32
            dlon = dx_km / (111.32 * max(0.2, math.cos(math.radians(float(np.mean(geom.global_lat_deg))))))
            self.ny = int(math.ceil((lat_max - lat_min) / dlat)) + 1
            self.nx = int(math.ceil((lon_max - lon_min) / dlon)) + 1
            self.coarse_size = self.ny * self.nx

            self.Gy = cp.asarray(surface_smoother(self.ny, corr_km, dx_km))
            self.Gx = cp.asarray(surface_smoother(self.nx, corr_km, dx_km))
            fy = (geom.lat_deg[:self.nOwned] - lat_min) / dlat
            fx = (geom.lon_deg[:self.nOwned] - lon_min) / dlon
            iy0 = np.clip(np.floor(fy).astype(np.int32), 0, self.ny - 2)
            ix0 = np.clip(np.floor(fx).astype(np.int32), 0, self.nx - 2)
            wy1 = np.clip(fy - iy0, 0.0, 1.0).astype(np.float32)
            wx1 = np.clip(fx - ix0, 0.0, 1.0).astype(np.float32)
            wy0 = (1.0 - wy1).astype(np.float32)
            wx0 = (1.0 - wx1).astype(np.float32)
            self.idx00 = cp.asarray((iy0 * self.nx + ix0).astype(np.int32))
            self.idx01 = cp.asarray((iy0 * self.nx + (ix0 + 1)).astype(np.int32))
            self.idx10 = cp.asarray(((iy0 + 1) * self.nx + ix0).astype(np.int32))
            self.idx11 = cp.asarray(((iy0 + 1) * self.nx + (ix0 + 1)).astype(np.int32))
            self.w00 = cp.asarray(wy0 * wx0)
            self.w01 = cp.asarray(wy0 * wx1)
            self.w10 = cp.asarray(wy1 * wx0)
            self.w11 = cp.asarray(wy1 * wx1)

    def fwd(self, v_flat: cp.ndarray) -> cp.ndarray:
        if self._spherical:
            s = self._S @ v_flat.astype(cp.float32)
            return cp.sum(self._w * s[self._idx], axis=1).astype(cp.float32)
        cf = (self.Gy @ v_flat.reshape(self.ny, self.nx) @ self.Gx.T).ravel()
        return self.w00 * cf[self.idx00] + self.w01 * cf[self.idx01] + self.w10 * cf[self.idx10] + self.w11 * cf[self.idx11]

    def adj(self, adj_owned: cp.ndarray) -> cp.ndarray:
        if self._spherical:
            adj_s = cp.zeros((self.n_nodes,), dtype=cp.float32)
            for j in range(self.k_nn):
                add_at(adj_s, self._idx[:, j], adj_owned * self._w[:, j])
            adj_s = self.comm.allreduce_sum_f32(adj_s)
            return (self._S.T @ adj_s).astype(cp.float32)
        cf = cp.zeros((self.coarse_size,), dtype=cp.float32)
        add_at(cf, cp.concatenate([self.idx00, self.idx01, self.idx10, self.idx11]),
               cp.concatenate([adj_owned * self.w00, adj_owned * self.w01, adj_owned * self.w10, adj_owned * self.w11]))
        cf = self.comm.allreduce_sum_f32(cf)
        return (self.Gy.T @ cf.reshape(self.ny, self.nx) @ self.Gx).ravel()


class DistributedInnerPhysicsControlTransform:
    """Exact distributed control transform v -> x0_local_pad + exact analytical adjoint!

    Control vector v on rank r has 13 blocks:
      - Blocks 0..7  (PARTITIONED, owned cells only): u, v, w, th, qv, sr, ss, sg (each nOwnedCells * nz)
      - Blocks 8..11 (REPLICATED, global coarse):     syn_u, syn_v, syn_th, syn_qv
      - Block  12    (REPLICATED, global coarse):     sfc_tskin
    Zero-shock at v == 0 (0.000e+00 increment bitwise) and exact <fwd(v), y> == <v, adj(y)> across P GPUs!
    """

    def __init__(
        self,
        model: Any,
        geom: LocalMpasGpuGeometry,
        halo_exch: ShmHaloExchanger,
        cfg: ControlConfig,
        *,
        sigma_tskin: float = 2.0,
        soil_couple: float = 0.45,
        sfc_grid_km: float = 18.0,
        sfc_corr_km: float = 45.0,
        w_syn_uv: float = 0.65,
        w_syn_tq: float = 0.55,
        sigma_syn_u: float = 3.5,
        sigma_syn_th: float = 1.5,
        sigma_syn_qv: float = 0.0020,
        mesh_topology: str = "auto",
        dx_storm_cutoff_km: float = 6.5,
        dx_storm_width_km: float = 1.2,
        syn_corr_km: float = 240.0,
        syn_dx_km: float = 25.0,
        syn_max_nodes: int = 1600,
        sfc_max_nodes: int = 1600,
        focus_bounds_snwe: Optional[Sequence[float]] = None,
        large_parts: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        from woof_rda.engines.fast.tempo_refl_gpu import (
            Q_EPS_G,
            Q_EPS_R,
            Q_EPS_S,
        )

        self.model = model
        self.geom = geom
        self.halo_exch = halo_exch
        self.comm = halo_exch.comm
        self.cfg = cfg
        self.nC_local = int(model.n_cells)
        self.nC_own = int(model.n_owned_cells)
        self.nE_local = int(model.n_edges)
        self.nE_own = int(model.n_owned_edges)
        self.nz = int(model.nz)
        self.mesh_topology = geom.mesh_topology if mesh_topology == "auto" else str(mesh_topology)

        self.B_dyn = DistributedMultiScaleMpasB(geom, halo_exch, cfg.scales_dyn)
        self.B_hyd = DistributedMultiScaleMpasB(geom, halo_exch, cfg.scales_hyd)
        use_sph = (self.mesh_topology == "global_vr") or spans_dateline_or_high_lat(
            geom.global_lat_deg, geom.global_lon_deg
        )
        if (large_parts is not None) != bool(cfg.true_spread):
            raise ValueError("true_spread is one choice for the storm part and the larger parts")
        self.large: Any = None
        if large_parts is not None:
            from .true_spread import LargeParts, ScaledAverages, column_of_all_ranks, refuse_global_mesh

            if use_sph:
                refuse_global_mesh()
            own = np.asarray(geom.cell_l2g, dtype=np.int64)[: self.nC_own]
            self.B_dyn, self.B_hyd = ScaledAverages(self.B_dyn, own), ScaledAverages(self.B_hyd, own)
            self.large = LargeParts(
                lambda dx, corr: DistributedRegionalSynopticCoarseB(geom, self.comm, dx_km=dx, corr_km=corr),
                large_parts, column_of_all_ranks(self.comm, geom.z_agl_np, own), np.asarray(geom.z_agl_np)[: self.nC_own],
            )
        self.syn_B: Any = self.large if self.large is not None else (
            DistributedSphericalSynopticCoarseB(
                geom, self.comm, dx_km=float(syn_dx_km), corr_km=float(syn_corr_km),
                max_nodes=int(syn_max_nodes), focus_bounds_snwe=focus_bounds_snwe,
            )
            if use_sph
            else DistributedRegionalSynopticCoarseB(geom, self.comm, dx_km=float(syn_dx_km))
        )
        self.sfc_B = DistributedSurface2DCoarseB(
            geom, self.comm, dx_km=float(sfc_grid_km), corr_km=float(sfc_corr_km),
            max_nodes=int(sfc_max_nodes), focus_bounds_snwe=focus_bounds_snwe,
        )

        # Background padded state on local slice
        self.bg_pad = model.get_bg_padded_gpu()
        rho_zz0_loc = self.bg_pad["rho"][:, :self.nC_local]
        rt0_loc = self.bg_pad["rho_theta"][:, :self.nC_local]
        sc0_loc = self.bg_pad["scalars"][:, :, :self.nC_local]

        # Owned-cell background views for control transform
        self.rho_zz0 = rho_zz0_loc[:, :self.nC_own].copy()
        self.qv0 = cp.maximum(np.float32(1e-7), sc0_loc[0, :, :self.nC_own]).copy()
        self.th0 = (
            (rt0_loc[:, :self.nC_own] / cp.maximum(np.float32(1e-5), self.rho_zz0))
            / (np.float32(1.0) + np.float32(RVORD) * self.qv0)
        )
        self.qr0 = cp.maximum(np.float32(0.0), sc0_loc[2, :, :self.nC_own]).copy()
        self.qs0 = cp.maximum(np.float32(0.0), sc0_loc[4, :, :self.nC_own]).copy()
        self.qg0 = cp.maximum(np.float32(0.0), sc0_loc[5, :, :self.nC_own]).copy()
        self.sr0 = cp.sqrt(self.qr0 + np.float32(Q_EPS_R))
        self.ss0 = cp.sqrt(self.qs0 + np.float32(Q_EPS_S))
        self.sg0 = cp.sqrt(self.qg0 + np.float32(Q_EPS_G))

        # 2-moment TEMPO closure parameters (N0r, N0g, rhog) on ALL local cells (for radar Z obs op!)
        rho_dry_loc_np = cp.asnumpy((rho_zz0_loc * model.zz_d).T)
        qr_loc_np = cp.asnumpy(cp.maximum(np.float32(0.0), sc0_loc[2]).T)
        qg_loc_np = cp.asnumpy(cp.maximum(np.float32(0.0), sc0_loc[5]).T)
        nr_loc_np = cp.asnumpy(cp.maximum(np.float32(0.0), sc0_loc[7]).T)
        self.echo_kinds = EchoKinds(model, qr_loc_np, nr_loc_np, qg_loc_np, rho_dry_loc_np)
        self.n0r_cnz, self.n0g_cnz, self.rhog_cnz, self.hail_cnz = self.echo_kinds.start
        self.n0r_nzc_own = cp.ascontiguousarray(self.n0r_cnz[:self.nC_own].T)
        self.rho_dry0_own = cp.maximum(np.float32(0.02), self.rho_zz0 * model.zz_d[:, :self.nC_own])
        from .obs_and_b_gpu import moisture_spread_shape, rain_spread_shape, storm_rules_of
        self.qv_shape = moisture_spread_shape(self.rho_dry0_own, self.th0, self.qv0, cp.asarray(geom.z_agl)[:self.nC_own].T)
        near_freezing = storm_rules_of(model).rain_added_near_freezing_or_warmer_only
        self.qr_shape = rain_spread_shape(self.rho_dry0_own, self.th0, self.qv0, self.qr0) if near_freezing else cp.ones_like(self.qr0)
        self.base = self  # expose n0r_cnz/n0g_cnz/rhog_cnz/bg_pad like InnerPhysicsControlTransform.base

        # Interior & resolution-aware storm-taper masks on owned cells
        self.int_mask_nzc = model.cell_keep_d[:self.nC_own][None, :].astype(cp.float32)
        if self.mesh_topology == "global_vr":
            w_st = compute_storm_scale_taper(
                geom.dx_cell_km[:self.nC_own],
                dx_cutoff_km=float(dx_storm_cutoff_km),
                width_km=float(dx_storm_width_km),
            )
            self.storm_taper_nzc: Optional[cp.ndarray] = cp.asarray(w_st[None, :], dtype=cp.float32)
        else:
            self.storm_taper_nzc = None
        self.land_keep_own = (model.landmask_d[:self.nC_own] * model.cell_keep_d[:self.nC_own]).astype(cp.float32)

        # Edge mask: 1 on owned interior edges, 0 on halo or boundary edges
        edge_own_keep = model.edge_keep_d[:self.nE_local].copy()
        edge_own_keep[self.nE_own:] = np.float32(0.0)
        self.edge_own_keep_d = edge_own_keep

        self.w_syn_uv = float(w_syn_uv)
        self.w_syn_tq = float(w_syn_tq)
        self.sigma_syn = (float(sigma_syn_u), float(sigma_syn_u), float(sigma_syn_th), float(sigma_syn_qv))
        self.sigma_tskin = float(sigma_tskin)
        self.soil_couple = float(soil_couple)

        # Block layout metadata (8 partitioned + 4 replicated syn + 1 replicated sfc = 13 blocks)
        self.field_size = self.nC_own * self.nz
        self.n_base = 8 * self.field_size
        self.syn_field_size = int(self.syn_B.coarse_size)
        self.n_atm = self.n_base + 4 * self.syn_field_size
        self.n_sfc = int(self.sfc_B.coarse_size)
        self.total_size = self.n_atm + self.n_sfc

        self.block_slices: List[Tuple[int, int]] = (
            [(i * self.field_size, (i + 1) * self.field_size) for i in range(8)]
            + [(self.n_base + j * self.syn_field_size, self.n_base + (j + 1) * self.syn_field_size) for j in range(4)]
            + [(self.n_atm, self.total_size)]
        )
        self.block_is_replicated: Tuple[bool, ...] = (False,) * 8 + (True,) * 4 + (True,)
        self.block_scale_rel: Tuple[float, ...] = (
            1.0, 1.0, 0.80, 0.80, 0.90, 0.55, 0.55, 0.55, 0.65, 0.65, 0.50, 0.50, 0.75
        )
        # Global element counts per block (for exact distributed RMS preconditioning & d_rms!)
        self.global_block_sizes: Tuple[int, ...] = tuple(
            (int(geom.global_n_cells) * self.nz if not rep else (s1 - s0))
            for (s0, s1), rep in zip(self.block_slices, self.block_is_replicated)
        )
        self.global_total_size = int(sum(self.global_block_sizes))

    def forward(self, v_flat: cp.ndarray) -> Tuple[Dict[str, cp.ndarray], Dict[str, Any]]:
        from woof_rda.engines.fast.tempo_refl_gpu import Q_EPS_G, Q_EPS_R, Q_EPS_S

        c = self.cfg
        nC_own = self.nC_own
        nC_loc = self.nC_local
        nE_loc = self.nE_local
        nz = self.nz

        vs_base = [
            v_flat[i * self.field_size : (i + 1) * self.field_size].reshape(nC_own, nz)
            for i in range(8)
        ]
        vs_syn = [
            v_flat[self.n_base + j * self.syn_field_size : self.n_base + (j + 1) * self.syn_field_size]
            for j in range(4)
        ]
        v_sfc = v_flat[self.n_atm : self.total_size]

        du_syn = self.large_increment(vs_syn[0], 0)
        dv_syn = self.large_increment(vs_syn[1], 1)
        dth_syn = self.large_increment(vs_syn[2], 2)
        dqv_syn = self.large_increment(vs_syn[3], 3)

        st_mask = self.int_mask_nzc if self.storm_taper_nzc is None else (self.int_mask_nzc * self.storm_taper_nzc)
        du = self.B_dyn.apply_sqrt(vs_base[0]).T * np.float32(c.sigma_u) * st_mask + du_syn * self.int_mask_nzc
        dv = self.B_dyn.apply_sqrt(vs_base[1]).T * np.float32(c.sigma_v) * st_mask + dv_syn * self.int_mask_nzc
        dw = self.B_dyn.apply_sqrt(vs_base[2]).T * np.float32(c.sigma_w) * st_mask
        dth = self.B_dyn.apply_sqrt(vs_base[3]).T * np.float32(c.sigma_th) * st_mask + dth_syn * self.int_mask_nzc
        dqv = (self.B_dyn.apply_sqrt(vs_base[4]).T * np.float32(c.sigma_qv) * st_mask + dqv_syn * self.int_mask_nzc) * self.qv_shape
        dsr = self.B_hyd.apply_sqrt(vs_base[5]).T * np.float32(c.sigma_sr) * st_mask * self.qr_shape
        dss = self.B_hyd.apply_sqrt(vs_base[6]).T * np.float32(c.sigma_ss) * st_mask
        dsg = self.B_hyd.apply_sqrt(vs_base[7]).T * np.float32(c.sigma_sg) * st_mask

        # Embed (du, dv) into (nz, nLocalCells) and exchange 1-ring cell halos before cell_uv_to_edge!
        du_full = cp.zeros((nz, nC_loc), dtype=cp.float32)
        dv_full = cp.zeros((nz, nC_loc), dtype=cp.float32)
        du_full[:, :nC_own] = du
        dv_full[:, :nC_own] = dv
        self.halo_exch.exchange_cell_1ring_nzc_fwd(du_full)
        self.halo_exch.exchange_cell_1ring_nzc_fwd(dv_full)

        x0 = {k: self.bg_pad[k].copy() for k in PROG_KEYS}
        du_edge_pad = self.model.cell_uv_to_edge(du_full, dv_full)
        x0["rho_u"][:, :nE_loc] += (
            du_edge_pad[:, :nE_loc] * self.model.rho_edge0_d * self.edge_own_keep_d[None, :]
        )

        dw_if = cp.zeros((nz + 1, nC_own), dtype=cp.float32)
        dw_if[1:nz] = np.float32(0.5) * (dw[0 : nz - 1] + dw[1:nz])
        x0["rho_w"][:, :nC_own] += dw_if * self.model.rho_if0_d[:, :nC_own]

        qv_raw = self.qv0 + dqv
        qv_mask = (qv_raw >= np.float32(1e-7)) & (qv_raw <= np.float32(0.035))
        qv_new = cp.clip(qv_raw, np.float32(1e-7), np.float32(0.035))
        th_new = self.th0 + dth
        d_thm = (
            th_new * (np.float32(1.0) + np.float32(RVORD) * qv_new)
            - self.th0 * (np.float32(1.0) + np.float32(RVORD) * self.qv0)
        )
        x0["rho_theta"][:, :nC_own] += self.rho_zz0 * d_thm
        x0["scalars"][0, :, :nC_own] = qv_new

        s_min_r = np.float32(math.sqrt(Q_EPS_R))
        s_min_s = np.float32(math.sqrt(Q_EPS_S))
        s_min_g = np.float32(math.sqrt(Q_EPS_G))
        sr_raw = self.sr0 + dsr
        ss_raw = self.ss0 + dss
        sg_raw = self.sg0 + dsg
        sr_pos = (sr_raw > s_min_r).astype(np.float32)
        ss_pos = (ss_raw > s_min_s).astype(np.float32)
        sg_pos = (sg_raw > s_min_g).astype(np.float32)
        sr_new = cp.maximum(s_min_r, sr_raw)
        ss_new = cp.maximum(s_min_s, ss_raw)
        sg_new = cp.maximum(s_min_g, sg_raw)
        qr_new = cp.maximum(np.float32(0.0), sr_new * sr_new - np.float32(Q_EPS_R))
        qs_new = cp.maximum(np.float32(0.0), ss_new * ss_new - np.float32(Q_EPS_S))
        qg_new = cp.maximum(np.float32(0.0), sg_new * sg_new - np.float32(Q_EPS_G))
        x0["scalars"][2, :, :nC_own] = cp.where(dsr != np.float32(0.0), qr_new, x0["scalars"][2, :, :nC_own])
        x0["scalars"][4, :, :nC_own] = cp.where(dss != np.float32(0.0), qs_new, x0["scalars"][4, :, :nC_own])
        x0["scalars"][5, :, :nC_own] = cp.where(dsg != np.float32(0.0), qg_new, x0["scalars"][5, :, :nC_own])

        dnr_dqr = cp.zeros_like(qr_new)
        if c.couple_nr_to_qr:
            nr_new, dnr_dqr = coupled_rain_number(qr_new, self.qr0, self.bg_pad["scalars"][7, :, :nC_own], self.n0r_nzc_own, self.rho_dry0_own)
            x0["scalars"][7, :, :nC_own] = cp.where(dsr != np.float32(0.0), nr_new, x0["scalars"][7, :, :nC_own])

        # Coupled 2D land skin/soil control on owned cells
        dts_own = self.sfc_B.fwd(v_sfc) * np.float32(self.sigma_tskin) * self.land_keep_own
        ts_new = self.model.tskin0_d.copy()
        t1_new = self.model.tsoil0_d.copy()
        ts_new[:nC_own] = ts_new[:nC_own] + dts_own
        t1_new[:nC_own] = t1_new[:nC_own] + np.float32(self.soil_couple) * dts_own
        x0["tskin"] = ts_new
        x0["tsoil"] = t1_new

        cache = {
            "th_new": th_new,
            "qv_new": qv_new,
            "qv_mask": qv_mask.astype(np.float32),
            "sr_new": sr_new,
            "ss_new": ss_new,
            "sg_new": sg_new,
            "sr_pos": sr_pos,
            "ss_pos": ss_pos,
            "sg_pos": sg_pos,
            "dnr_dqr": dnr_dqr,
        }
        return x0, cache

    def _large_sigma(self, j: int) -> np.float32:
        return np.float32((self.w_syn_uv if j < 2 else self.w_syn_tq) * self.sigma_syn[j])

    def large_increment(self, v: cp.ndarray, j: int) -> cp.ndarray:
        """(nz, nOwnedCells) increment of the larger parts in field j: 0 u, 1 v, 2 theta, 3 vapour."""
        return self.large.fwd(v, j).T if self.large is not None else self.syn_B.fwd(v).T * self._large_sigma(j)

    def large_increment_adj(self, x: cp.ndarray, j: int) -> cp.ndarray:
        return self.large.adj(x, j) if self.large is not None else self.syn_B.adj(x) * self._large_sigma(j)

    def synoptic_increment(self, v_flat: cp.ndarray) -> Dict[str, np.ndarray]:
        """The synoptic part of the increment on this rank's owned edges and cells. Every rank must call it."""
        parts = [
            self.large_increment(v_flat[self.n_base + j * self.syn_field_size : self.n_base + (j + 1) * self.syn_field_size], j)
            for j in range(4)
        ]
        winds = []
        for owned in parts[:2]:
            full = cp.zeros((self.nz, self.nC_local), dtype=cp.float32)
            full[:, : self.nC_own] = owned
            self.halo_exch.exchange_cell_1ring_nzc_fwd(full)
            winds.append(full)
        return {
            "u_edge": cp.asnumpy(self.model.cell_uv_to_edge(*winds)[:, : self.nE_own]),
            "theta": cp.asnumpy(parts[2]),
            # with true spreads the boundary files get the vapour change the analysis gets
            "qv": cp.asnumpy(parts[3] if self.large is None else parts[3] * self.qv_shape),
        }

    def adjoint(self, xbar_pad: Mapping[str, cp.ndarray], cache: Mapping[str, Any]) -> cp.ndarray:
        """Exact analytical adjoint of forward() (expects xbar_pad already folded by H_init^T!)."""
        c = self.cfg
        nC_own = self.nC_own
        nE_loc = self.nE_local
        nz = self.nz

        adj_ue_pad = cp.zeros((nz, self.model.n_edges_pad), dtype=cp.float32)
        adj_ue_pad[:, :nE_loc] = (
            xbar_pad["rho_u"][:, :nE_loc] * self.model.rho_edge0_d * self.edge_own_keep_d[None, :]
        )
        adj_du_full, adj_dv_full = self.model.cell_uv_to_edge_adj(adj_ue_pad)
        # Exact transpose H_1ring^T folds ring-1 cell cotangents back onto their owning ranks!
        self.halo_exch.exchange_cell_1ring_nzc_ad(adj_du_full)
        self.halo_exch.exchange_cell_1ring_nzc_ad(adj_dv_full)
        adj_du = adj_du_full[:, :nC_own]
        adj_dv = adj_dv_full[:, :nC_own]

        adj_dw_if = xbar_pad["rho_w"][:, :nC_own] * self.model.rho_if0_d[:, :nC_own]
        adj_dw = cp.zeros((nz, nC_own), dtype=cp.float32)
        adj_dw[0 : nz - 1] += np.float32(0.5) * adj_dw_if[1:nz]
        adj_dw[1:nz] += np.float32(0.5) * adj_dw_if[1:nz]

        adj_rt = xbar_pad["rho_theta"][:, :nC_own]
        th_new = cache["th_new"]
        qv_new = cache["qv_new"]
        adj_dth = adj_rt * self.rho_zz0 * (np.float32(1.0) + np.float32(RVORD) * qv_new)
        adj_dqv = (
            xbar_pad["scalars"][0, :, :nC_own] + adj_rt * self.rho_zz0 * th_new * np.float32(RVORD)
        ) * cache["qv_mask"] * self.qv_shape

        adj_qr = xbar_pad["scalars"][2, :, :nC_own] + xbar_pad["scalars"][7, :, :nC_own] * cache["dnr_dqr"]
        adj_qs = xbar_pad["scalars"][4, :, :nC_own]
        adj_qg = xbar_pad["scalars"][5, :, :nC_own]
        adj_dsr = adj_qr * (np.float32(2.0) * cache["sr_new"]) * cache["sr_pos"]
        adj_dss = adj_qs * (np.float32(2.0) * cache["ss_new"]) * cache["ss_pos"]
        adj_dsg = adj_qg * (np.float32(2.0) * cache["sg_new"]) * cache["sg_pos"]

        guard = getattr(self, "column_guard", None)
        if guard is not None:          # single columns that ran away, cut before the smoothing spreads them (column_guard)
            m = self.int_mask_nzc; f = np.float32
            adj_du, adj_dv, adj_dw, adj_dth, adj_dqv, adj_dsr, adj_dss, adj_dsg = guard(
                [adj_du, adj_dv, adj_dw, adj_dth, adj_dqv, adj_dsr, adj_dss, adj_dsg],
                [m * f(c.sigma_u), m * f(c.sigma_v), m * f(c.sigma_w), m * f(c.sigma_th), m * f(c.sigma_qv),
                 m * self.qr_shape * f(c.sigma_sr), m * f(c.sigma_ss), m * f(c.sigma_sg)])

        st_mask = self.int_mask_nzc if self.storm_taper_nzc is None else (self.int_mask_nzc * self.storm_taper_nzc)
        au_syn_cnz = cp.ascontiguousarray((adj_du * self.int_mask_nzc).T)
        av_syn_cnz = cp.ascontiguousarray((adj_dv * self.int_mask_nzc).T)
        ath_syn_cnz = cp.ascontiguousarray((adj_dth * self.int_mask_nzc).T)
        aqv_syn_cnz = cp.ascontiguousarray((adj_dqv * self.int_mask_nzc).T)

        au_st_cnz = au_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_du * st_mask).T)
        av_st_cnz = av_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dv * st_mask).T)
        aw_st_cnz = cp.ascontiguousarray((adj_dw * st_mask).T)
        ath_st_cnz = ath_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dth * st_mask).T)
        aqv_st_cnz = aqv_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dqv * st_mask).T)

        g_base = [
            self.B_dyn.apply_sqrt_t(au_st_cnz) * np.float32(c.sigma_u),
            self.B_dyn.apply_sqrt_t(av_st_cnz) * np.float32(c.sigma_v),
            self.B_dyn.apply_sqrt_t(aw_st_cnz) * np.float32(c.sigma_w),
            self.B_dyn.apply_sqrt_t(ath_st_cnz) * np.float32(c.sigma_th),
            self.B_dyn.apply_sqrt_t(aqv_st_cnz) * np.float32(c.sigma_qv),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsr * st_mask * self.qr_shape).T)) * np.float32(c.sigma_sr),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dss * st_mask).T)) * np.float32(c.sigma_ss),
            self.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsg * st_mask).T)) * np.float32(c.sigma_sg),
        ]
        g_syn = [
            self.large_increment_adj(au_syn_cnz, 0),
            self.large_increment_adj(av_syn_cnz, 1),
            self.large_increment_adj(ath_syn_cnz, 2),
            self.large_increment_adj(aqv_syn_cnz, 3),
        ]
        a_ts = cp.asarray(xbar_pad.get("tskin", cp.zeros((self.model.n_cells_pad,), dtype=cp.float32)), dtype=cp.float32)[:nC_own]
        a_t1 = cp.asarray(xbar_pad.get("tsoil", cp.zeros((self.model.n_cells_pad,), dtype=cp.float32)), dtype=cp.float32)[:nC_own]
        a_dts = (a_ts + np.float32(self.soil_couple) * a_t1) * self.land_keep_own * np.float32(self.sigma_tskin)
        g_sfc = self.sfc_B.adj(a_dts)
        return cp.concatenate([g.ravel() for g in g_base] + [g.ravel() for g in g_syn] + [g_sfc.ravel()]).astype(cp.float32)


# =============================================================================
# 5. OWNED-CELL OBSERVATION PARTITIONING (ZERO DUPLICATION, ZERO DROPPED OBS!)
# =============================================================================

def _build_g2l_cell_map(layout: Any, n_global_cells: int) -> np.ndarray:
    g2l = np.full((int(n_global_cells),), -1, dtype=np.int32)
    c_l2g = np.asarray(layout.cell_l2g, dtype=np.int64)
    g2l[c_l2g] = np.arange(c_l2g.size, dtype=np.int32)
    return g2l


def _slice_interp3d_for_rank(interp: Any, g2l: np.ndarray, n_owned: int) -> Tuple[Any, np.ndarray]:
    from woof_rda.engines.fast.multi_radar_obs_gpu import BeamInterp3D, GpuObsInterp3D

    if isinstance(interp, BeamInterp3D):                       # a report's reads share their cells: all stay or all go
        points, keep = _slice_interp3d_for_rank(interp.points, g2l, n_owned)
        keep = keep.reshape(interp.nObs, -1)[:, 0]
        return BeamInterp3D(points, cp.asnumpy(interp.node_weights)[keep]), keep
    c0_g = cp.asnumpy(interp.c0)
    if np.any((c0_g < 0) | (c0_g >= g2l.size)):
        raise ValueError("Observation primary cell lies outside the global mesh")
    c0_loc = g2l[c0_g]
    keep = (c0_loc >= 0) & (c0_loc < n_owned)
    if not np.any(keep):
        ei = cp.empty((0,), dtype=cp.int32)
        ef = cp.empty((0,), dtype=cp.float32)
        return GpuObsInterp3D(0, interp.nVert, ei, ei, ei, ef, ef, ef, ei, ei, ef, ef), keep
    c0_k = c0_loc[keep]
    def donor(indices, weights, label):
        # Nearest by distance does not imply reachable within a fixed
        # number of mesh rings. Substitution changes both H(x) and H^T.
        cells = cp.asnumpy(indices)[keep]
        w = cp.asnumpy(weights)[keep]
        valid = (cells >= 0) & (cells < g2l.size)
        local = g2l[np.where(valid, cells, 0)]
        missing = ~valid | (local < 0)
        active = np.flatnonzero(missing & (w != 0))
        if active.size:
            i = active[0]
            raise ValueError(
                f"Observation halo lacks {active.size} weighted {label} entries. "
                f"First missing global cell {cells[i]} for primary cell {c0_g[keep][i]}. "
                "Include every interpolation cell in the halo or use a single rank."
            )
        # A zero weight contributes nothing. Supply an in-range address
        # for the unconditional read and scatter in the CUDA kernels.
        return np.where(missing, c0_k, local).astype(np.int32), cp.asarray(w, dtype=cp.float32)

    c1_k, w1_k = donor(interp.c1, interp.w1, "c1")
    c2_k, w2_k = donor(interp.c2, interp.w2, "c2")
    return GpuObsInterp3D(
        nObs=int(c0_k.size),
        nVert=int(interp.nVert),
        c0=cp.asarray(c0_k, dtype=cp.int32),
        c1=cp.asarray(c1_k, dtype=cp.int32),
        c2=cp.asarray(c2_k, dtype=cp.int32),
        w0=cp.asarray(cp.asnumpy(interp.w0)[keep], dtype=cp.float32),
        w1=w1_k,
        w2=w2_k,
        k0=cp.asarray(cp.asnumpy(interp.k0)[keep], dtype=cp.int32),
        k1=cp.asarray(cp.asnumpy(interp.k1)[keep], dtype=cp.int32),
        wz0=cp.asarray(cp.asnumpy(interp.wz0)[keep], dtype=cp.float32),
        wz1=cp.asarray(cp.asnumpy(interp.wz1)[keep], dtype=cp.float32),
    ), keep


def partition_obs_slot_for_rank(ob: Mapping[str, Any], g2l: np.ndarray, n_owned: int) -> Dict[str, Any]:
    """Filter an observation slot dict so rank r owns ONLY obs whose primary cell is in 0..n_owned-1."""
    from woof_rda.engines.fast.multi_radar_obs_gpu import RadarVrSlotObs, RadarZSlotObs
    from woof_rda.engines.fourdvar.obs_norm import ECHO_MIN_DBZ
    from .all7_obs_operators_gpu import DenseSurfaceObs, GoesAbiClearWvObs, GoesGlmSlotObs, UpperAir3DObs

    out: Dict[str, Any] = {}

    if "asos" in ob:
        from woof_rda.engines.fast.multi_radar_obs_gpu import AsosSlotObs

        station = ob["asos"]
        out["asos"] = None
        if station is not None and station.n_obs > 0:
            cells = cp.asnumpy(station.cell_idx)
            if np.any((cells < 0) | (cells >= g2l.size)):
                raise ValueError("station cell outside the global mesh")
            local = g2l[cells]
            keep = (local >= 0) & (local < n_owned)
            if np.any(keep):
                out["asos"] = AsosSlotObs(
                    cell_idx=cp.asarray(local[keep], dtype=cp.int32),
                    n_obs=int(keep.sum()),
                    **{
                        field: cp.asarray(cp.asnumpy(getattr(station, field))[keep])
                        for field in (
                            "t_obs", "qv_obs", "u_obs", "v_obs",
                            "valid_t", "valid_qv", "valid_uv",
                        )
                    },
                )

    zs = ob.get("z")
    if zs is not None and zs.interp.nObs > 0:
        interp_l, m = _slice_interp3d_for_rank(zs.interp, g2l, n_owned)
        if interp_l.nObs > 0:
            is_ca = cp.asnumpy(zs.is_clear_air)[m]
            out["z"] = RadarZSlotObs(
                interp=interp_l,
                z_obs=cp.asarray(cp.asnumpy(zs.z_obs)[m]),
                inv_sigma=cp.asarray(cp.asnumpy(zs.inv_sigma)[m]),
                weight=cp.asarray(cp.asnumpy(zs.weight)[m]),
                is_clear_air=cp.asarray(is_ca),
                n_echo=int(np.sum(~is_ca & (cp.asnumpy(zs.z_obs)[m] >= zs.counts_from_dbz))),
                n_clear=int(np.sum(is_ca)),
                counts_from_dbz=zs.counts_from_dbz,
            )
            if getattr(zs, "z_target", None) is not None:
                out["z"].z_target = cp.asarray(cp.asnumpy(zs.z_target)[m])
            if getattr(zs, "in_band", None) is not None:
                out["z"].in_band = cp.asarray(cp.asnumpy(zs.in_band)[m])
        else:
            out["z"] = None
    else:
        out["z"] = None

    vrs = ob.get("vr")
    if vrs is not None and vrs.interp.nObs > 0:
        interp_l, m = _slice_interp3d_for_rank(vrs.interp, g2l, n_owned)
        if interp_l.nObs > 0:
            out["vr"] = RadarVrSlotObs(
                interp=interp_l,
                vr_obs=cp.asarray(cp.asnumpy(vrs.vr_obs)[m]),
                inv_sigma=cp.asarray(cp.asnumpy(vrs.inv_sigma)[m]),
                weight=cp.asarray(cp.asnumpy(vrs.weight)[m]),
                sin_az_cos_el=cp.asarray(cp.asnumpy(vrs.sin_az_cos_el)[m]),
                cos_az_cos_el=cp.asarray(cp.asnumpy(vrs.cos_az_cos_el)[m]),
                sin_el=cp.asarray(cp.asnumpy(vrs.sin_el)[m]),
            )
        else:
            out["vr"] = None
    else:
        out["vr"] = None

    rhs = ob.get("rh")
    if rhs is not None and rhs.n_obs > 0:
        ci_loc = g2l[cp.asnumpy(rhs.cell_idx)]
        m = (ci_loc >= 0) & (ci_loc < n_owned)
        if np.any(m):
            out["rh"] = NexradCloudRhSlotObs(
                cell_idx=cp.asarray(ci_loc[m], dtype=cp.int32),
                lev_idx=cp.asarray(cp.asnumpy(rhs.lev_idx)[m], dtype=cp.int32),
                rh_target=cp.asarray(cp.asnumpy(rhs.rh_target)[m], dtype=cp.float32),
                inv_sigma=cp.asarray(cp.asnumpy(rhs.inv_sigma)[m], dtype=cp.float32),
                weight=cp.asarray(cp.asnumpy(rhs.weight)[m], dtype=cp.float32),
                n_obs=int(np.sum(m)),
            )
        else:
            out["rh"] = None
    else:
        out["rh"] = None

    up = ob.get("upper")
    if up is not None and up.interp.nObs > 0:
        interp_l, m = _slice_interp3d_for_rank(up.interp, g2l, n_owned)
        if interp_l.nObs > 0:
            out["upper"] = UpperAir3DObs(
                interp=interp_l,
                u_obs=cp.asarray(cp.asnumpy(up.u_obs)[m]),
                v_obs=cp.asarray(cp.asnumpy(up.v_obs)[m]),
                t_obs=cp.asarray(cp.asnumpy(up.t_obs)[m]),
                qv_obs=cp.asarray(cp.asnumpy(up.qv_obs)[m]),
                inv_sig_uv=cp.asarray(cp.asnumpy(up.inv_sig_uv)[m]),
                inv_sig_t=cp.asarray(cp.asnumpy(up.inv_sig_t)[m]),
                inv_sig_qv=cp.asarray(cp.asnumpy(up.inv_sig_qv)[m]),
                w_uv=cp.asarray(cp.asnumpy(up.w_uv)[m]),
                w_t=cp.asarray(cp.asnumpy(up.w_t)[m]),
                w_qv=cp.asarray(cp.asnumpy(up.w_qv)[m]),
                counts=dict(getattr(up, "counts", {})),
            )
        else:
            out["upper"] = None
    else:
        out["upper"] = None

    sfc = ob.get("sfc")
    if sfc is not None and sfc.n_obs > 0:
        ci_loc = g2l[cp.asnumpy(sfc.cell_idx)]
        m = (ci_loc >= 0) & (ci_loc < n_owned)
        if np.any(m):
            def _opt(a):
                return cp.asarray(cp.asnumpy(a)[m]) if a is not None else None
            out["sfc"] = DenseSurfaceObs(
                cell_idx=cp.asarray(ci_loc[m], dtype=cp.int32),
                t_obs=cp.asarray(cp.asnumpy(sfc.t_obs)[m]),
                qv_obs=cp.asarray(cp.asnumpy(sfc.qv_obs)[m]),
                u_obs=cp.asarray(cp.asnumpy(sfc.u_obs)[m]),
                v_obs=cp.asarray(cp.asnumpy(sfc.v_obs)[m]),
                valid_t=cp.asarray(cp.asnumpy(sfc.valid_t)[m]),
                valid_qv=cp.asarray(cp.asnumpy(sfc.valid_qv)[m]),
                valid_uv=cp.asarray(cp.asnumpy(sfc.valid_uv)[m]),
                n_obs=int(np.sum(m)),
                n_train_stations=int(getattr(sfc, "n_train_stations", int(np.sum(m)))),
                sigma_qv=_opt(getattr(sfc, "sigma_qv", None)),
                bg_t_outer=_opt(getattr(sfc, "bg_t_outer", None)),
                bg_qv_outer=_opt(getattr(sfc, "bg_qv_outer", None)),
                bg_u_outer=_opt(getattr(sfc, "bg_u_outer", None)),
                bg_v_outer=_opt(getattr(sfc, "bg_v_outer", None)),
                bias_t=_opt(getattr(sfc, "bias_t", None)),
                bias_qv=_opt(getattr(sfc, "bias_qv", None)),
                bias_u=_opt(getattr(sfc, "bias_u", None)),
                bias_v=_opt(getattr(sfc, "bias_v", None)),
            )
        else:
            out["sfc"] = None
    else:
        out["sfc"] = None

    abi = ob.get("abi")
    if abi is not None and abi.n_obs > 0:
        ci_loc = g2l[cp.asnumpy(abi.cell_idx)]
        m = (ci_loc >= 0) & (ci_loc < n_owned)
        if np.any(m):
            out["abi"] = GoesAbiClearWvObs(
                cell_idx=cp.asarray(ci_loc[m], dtype=cp.int32),
                tb_c08=cp.asarray(cp.asnumpy(abi.tb_c08)[m]),
                tb_c09=cp.asarray(cp.asnumpy(abi.tb_c09)[m]),
                tb_c10=cp.asarray(cp.asnumpy(abi.tb_c10)[m]),
                path=cp.asarray(cp.asnumpy(abi.path)[:, m]),
                bias_c08=float(abi.bias_c08),
                bias_c09=float(abi.bias_c09),
                bias_c10=float(abi.bias_c10),
                n_obs=int(np.sum(m)),
            )
        else:
            out["abi"] = None
    else:
        out["abi"] = None

    glm = ob.get("glm")
    if glm is not None and glm.n_obs > 0:
        ci_loc = g2l[cp.asnumpy(glm.cell_idx)]
        m = (ci_loc >= 0) & (ci_loc < n_owned)
        if np.any(m):
            out["glm"] = GoesGlmSlotObs(
                cell_idx=cp.asarray(ci_loc[m], dtype=cp.int32),
                fed=cp.asarray(cp.asnumpy(glm.fed)[m]),
                level_w=cp.asarray(cp.asnumpy(glm.level_w)[:, m]),
                n_obs=int(np.sum(m)),
            )
        else:
            out["glm"] = None
    else:
        out["glm"] = None

    return out


# =============================================================================
# 6. DISTRIBUTED PRECONDITIONED L-BFGS SOLVER (EXACT LOCKSTEP ACROSS P GPUs!)
# =============================================================================

def run_distributed_r2_lbfgs_window(
    model: Any,
    xform: DistributedInnerPhysicsControlTransform,
    obs_map: Mapping[int, Mapping[str, Any]],
    n_steps: int,
    segment_steps: int = 0,
    *,
    comm: ShmComm,
    max_iters: int = 8,
    lbfgs_m: int = 6,
    w_z: float = 0.70,
    w_clear: float = 32.0,
    w_vr: float = 1.60,
    w_rh: float = 0.65,
    w_upper_uv: float = 45.0,
    w_upper_tq: float = 0.0,
    w_dense_sfc: float = 40.0,
    sigma_t2m: float = 1.15,
    sigma_uv10: float = 2.0,
    use_mo_surface: bool = True,
    sfc_bg_inner_out: Optional[Dict[int, Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]]] = None,
    sfc_bg_inner_ref: Optional[Mapping[int, Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]]] = None,
    w_abi_wv: float = 8.0,
    w_glm: float = 70.0,
    pos_z_mult: float = 1.65,
    neg_z_mult: float = 0.80,
    max_step_rms: float = 0.45,
    init_step_scale: float = 0.07,
    obs_norm: Optional[Mapping[str, Any]] = None,
    max_clear_to_z_ratio: float = 0.75,
    min_iters_required: int = 3,
    min_cost_drop_pct: float = 15.0,
    relinearize_at_iter: int = 0,
    tag: str = "mgpu_4dvar_lbfgs",
    w_asos: float = 0.0,
    gradient_guard: Optional[str] = None,
    v_start: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, cp.ndarray], cp.ndarray, Dict[str, Any], Dict[str, cp.ndarray]]:
    """Distributed preconditioned L-BFGS. ``v_start``: as on one card (lbfgs_solver.start_vector), each rank's own part.

    gradient_guard: "steps", "ends" or "columns" cut single columns that ran away in the backward run (column_guard); "block"
    or None is the clip after the smoothing alone, as before.

    Experimental. Use the same positive w_asos on every rank to include
    separate level-zero stations from partition_obs_slot_for_rank.
    """
    validate_observation_steps(obs_map, n_steps)
    if not math.isfinite(w_asos) or w_asos < 0.0:
        raise ValueError("w_asos must be finite and nonnegative")
    t_wall0 = time.perf_counter()
    rank = comm.rank
    v = cp.zeros((xform.total_size,), dtype=cp.float32)

    _scales = resolve_obs_norm_scales(obs_norm)
    eff_w_z = float(w_z) * _scales["scale_z"]
    eff_w_clear = float(w_clear) * _scales["scale_clear"]
    eff_w_vr = float(w_vr) * _scales["scale_vr"]

    guard = guard_name(gradient_guard)
    guards = install_guards(guard, model, xform, xform, getattr(xform, "nC_own", 0), comm=comm, tag=tag)

    n_part = xform.n_base  # [0:n_part] is partitioned; [n_part:] is replicated identically on all ranks!

    def _dist_dot(a: cp.ndarray, b: cp.ndarray) -> float:
        loc_part = float(cp.dot(a[:n_part].astype(cp.float64), b[:n_part].astype(cp.float64)).get())
        loc_rep = (
            float(cp.dot(a[n_part:].astype(cp.float64), b[n_part:].astype(cp.float64)).get())
            if (rank == 0 and n_part < a.size)
            else 0.0
        )
        return float(comm.allreduce_sum_f64(loc_part + loc_rep))

    def _dist_norm(a: cp.ndarray) -> float:
        return math.sqrt(max(0.0, _dist_dot(a, a)))

    prof_tot: Dict[str, Any] = {
        "b_fwd_s": 0.0,
        "b_adj_s": 0.0,
        "obs_op_s": 0.0,
        "fwd_traj_s": 0.0,
        "ad_traj_s": 0.0,
        "lbfgs_overhead_s": 0.0,
        "n_fwd_evals": 0,
        "n_ad_evals": 0,
        "n_reused_fwd_passes": 0,
        "n_lbfgs_resets": 0,
    }

    jo_keys = (
        "Jo_nexrad_z", "Jo_nexrad_clear", "Jo_nexrad_vr", "Jo_nexrad_rh",
        "Jo_upper_uv", "Jo_upper_tq", "Jo_dense_sfc", "Jo_abi_wv", "Jo_glm", "Jo_mrms_z",
    )
    if w_asos > 0.0:
        jo_keys += ("Jo_asos",)

    def _eval_forward(
        v_vec: cp.ndarray,
        *,
        store_for_ad: bool = True,
        cur_w_clear: Optional[float] = None,
        is_v0_bg: bool = False,
    ):
        wc = eff_w_clear if cur_w_clear is None else float(cur_w_clear)
        t_b = time.perf_counter()
        x0_pad, cache = xform.forward(v_vec)
        cp.cuda.Stream.null.synchronize()
        prof_tot["b_fwd_s"] += time.perf_counter() - t_b

        cot_by_step: Dict[int, Dict[str, cp.ndarray]] = {}
        jo_parts_loc = {k: 0.0 for k in jo_keys}
        obs_s_local = 0.0

        def _on_step(s_idx: int, st_pad: Dict[str, cp.ndarray]) -> None:
            nonlocal obs_s_local
            if s_idx in obs_map:
                t_o = time.perf_counter()
                ob = obs_map[s_idx]
                c_rad, cot = eval_prog_state_obs_and_cotangent(
                    model, st_pad,
                    z_slot=ob.get("z"), vr_slot=ob.get("vr"), rh_slot=ob.get("rh"),
                    asos_slot=ob.get("asos") if w_asos > 0.0 else None,
                    **xform.echo_kinds.at(s_idx, n_steps),
                    w_z=eff_w_z, w_clear=wc, w_vr=eff_w_vr, w_rh=w_rh, w_asos=w_asos,
                    pos_z_mult=pos_z_mult, neg_z_mult=neg_z_mult,
                )
                for kk, vv in c_rad.items():
                    if kk in jo_parts_loc:
                        jo_parts_loc[kk] += vv
                if use_mo_surface:
                    if is_v0_bg and (sfc_bg_inner_out is not None):
                        _t2b, _q2b, _u10b, _v10b, _ = model.diagnose_surface_2m10m(st_pad)
                        sfc_bg_inner_out[s_idx] = (_t2b.copy(), _q2b.copy(), _u10b.copy(), _v10b.copy())
                    _sfc_ob = ob.get("sfc")
                    if is_v0_bg and (_sfc_ob is not None) and (getattr(_sfc_ob, "bg_t_outer", None) is not None):
                        if sfc_bg_inner_ref is not None and s_idx in sfc_bg_inner_ref:
                            _t2b, _q2b, _u10b, _v10b = sfc_bg_inner_ref[s_idx]
                        else:
                            _t2b, _q2b, _u10b, _v10b, _ = model.diagnose_surface_2m10m(st_pad)
                        from .all7_obs_operators_gpu import anchor_station_values
                        anchor_station_values(_sfc_ob, _t2b, _q2b, _u10b, _v10b)
                    c_ext = eval_all7_inner_physics_extra_obs(
                        model, st_pad, cot,
                        upper_air=ob.get("upper"), dense_sfc=_sfc_ob,
                        abi_wv=ob.get("abi"), glm_slot=ob.get("glm"),
                        w_upper_uv=w_upper_uv, w_upper_tq=w_upper_tq,
                        w_dense_sfc=w_dense_sfc, sigma_t2m=sigma_t2m, sigma_uv10=sigma_uv10,
                        w_abi_wv=w_abi_wv, w_glm=w_glm,
                    )
                else:
                    from .all7_obs_operators_gpu import eval_all7_extra_obs_and_cotangent
                    c_ext = eval_all7_extra_obs_and_cotangent(
                        model, st_pad, cot,
                        upper_air=ob.get("upper"), dense_sfc=ob.get("sfc"),
                        abi_wv=ob.get("abi"), glm_slot=ob.get("glm"),
                        w_upper_uv=w_upper_uv, w_upper_tq=w_upper_tq,
                        w_dense_sfc=w_dense_sfc, w_abi_wv=w_abi_wv, w_glm=w_glm,
                    )
                for kk, vv in c_ext.items():
                    if kk in jo_parts_loc:
                        jo_parts_loc[kk] += vv
                if store_for_ad:
                    cot_by_step[s_idx] = cot
                cp.cuda.Stream.null.synchronize()
                obs_s_local += time.perf_counter() - t_o

        t_f = time.perf_counter()
        if int(segment_steps) > 0:
            traj = model.forward_trajectory_segmented(x0_pad, n_steps, int(segment_steps), on_step=_on_step, save_checkpoints=store_for_ad)
        else:
            traj = model.forward_trajectory(x0_pad, n_steps, on_step=_on_step, store_for_adjoint=store_for_ad)
        fwd_w = (time.perf_counter() - t_f) - obs_s_local
        prof_tot["obs_op_s"] += obs_s_local
        prof_tot["fwd_traj_s"] += max(0.0, fwd_w)
        prof_tot["n_fwd_evals"] += 1

        # Allreduce all Jo components + Jb in ONE exact FP64 vector reduction!
        r2_part = float(cp.sum(v_vec[:n_part].astype(cp.float64) ** 2).get())
        r2_rep = float(cp.sum(v_vec[n_part:].astype(cp.float64) ** 2).get()) if rank == 0 else 0.0
        vec_loc = np.asarray([jo_parts_loc[k] for k in jo_keys] + [0.5 * xform.cfg.jb_weight * (r2_part + r2_rep)], dtype=np.float64)
        vec_glob = comm.allreduce_sum_f64(vec_loc)
        jo_parts = {k: float(vec_glob[i]) for i, k in enumerate(jo_keys)}
        jb = float(vec_glob[-1])
        J_val = jb + sum(jo_parts.values())
        bd = {"J": J_val, "Jb": jb, **jo_parts}
        return J_val, traj, cache, cot_by_step, bd, {"fwd_s": max(0.0, fwd_w), "obs_s": obs_s_local}

    def _eval_adjoint(v_vec: cp.ndarray, traj: Dict[str, Any], cache: Any, cot_by_step: Dict[int, Dict[str, cp.ndarray]]):
        t_a = time.perf_counter()
        if guards["steps"] is not None:
            guards["steps"].begin_round()
        if int(segment_steps) > 0:
            xbar0 = model.adjoint_trajectory_segmented(traj, lambda _s, _st: cot_by_step.get(_s))
        else:
            xbar0 = model.adjoint_trajectory(traj, cot_by_step)
        if guards["steps"] is not None:
            guards["steps"].end_round()
        cp.cuda.Stream.null.synchronize()
        ad_w = time.perf_counter() - t_a
        prof_tot["ad_traj_s"] += ad_w
        prof_tot["n_ad_evals"] += 1

        t_ba = time.perf_counter()
        g_obs = xform.adjoint(xbar0, cache)
        g_tot = g_obs + np.float32(xform.cfg.jb_weight) * v_vec
        cp.cuda.Stream.null.synchronize()
        ba_w = time.perf_counter() - t_ba
        prof_tot["b_adj_s"] += ba_w
        return g_tot, {"ad_s": ad_w, "b_adj_s": ba_w}

    # Initial forward at v == 0
    clear_guard_applied = False
    J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=v_start is None, is_v0_bg=True)
    endpoint_bg = {k: arr.copy() for k, arr in traj0["endpoint"].items()}
    if eff_w_z > 0.0 and eff_w_clear > 0.0 and bd["Jo_nexrad_z"] > 1e4:
        cap_clear = max_clear_to_z_ratio * bd["Jo_nexrad_z"]
        if bd["Jo_nexrad_clear"] > cap_clear:
            guard_fac = cap_clear / max(1.0, bd["Jo_nexrad_clear"])
            eff_w_clear *= guard_fac
            clear_guard_applied = True
            if rank == 0:
                print(
                    f"[{tag}] CLEAR-AIR SAFETY GUARD triggered: Jo_clear={bd['Jo_nexrad_clear']:,.0f} > {cap_clear:,.0f} "
                    f"-> scaling eff_w_clear by {guard_fac:.3f} to {eff_w_clear:.2f}",
                    flush=True,
                )
            if v_start is None:
                del traj0, cache0, cot0
                J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)

    if v_start is not None:
        del traj0, cache0, cot0
        J_forecast, v = J, cp.asarray(v_start, dtype=cp.float32)
        J, traj0, cache0, cot0, bd, t0_f = _eval_forward(v, store_for_ad=True)
        if rank == 0:
            print(f"[{tag}] starts from the first pass: J={J:,.1f} there (Jb={bd['Jb']:,.0f}), {J_forecast:,.1f} at the forecast", flush=True)

    endpoint = {k: arr.copy() for k, arr in traj0["endpoint"].items()}
    g_raw, t0_a = _eval_adjoint(v, traj0, cache0, cot0)
    t0_p = {**t0_f, **t0_a}
    del traj0, cache0, cot0
    J0 = J
    bd0 = dict(bd)

    # The same clip, scaling and step cap as on one card, with the statistics combined over the ranks.
    layout = StepLayout(
        xform.block_slices,
        xform.block_scale_rel,
        comm=comm,
        block_is_replicated=xform.block_is_replicated,
        global_block_sizes=xform.global_block_sizes,
    )

    t_lb0 = time.perf_counter()
    g_safe = clip_gradient(g_raw, layout)
    P_diag = block_preconditioner(g_safe, layout)
    g_norm0 = _dist_norm(g_safe)
    prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_lb0

    hist: List[Dict[str, Any]] = [{
        "iter": 0, "J": round(J, 2), "Jb": round(bd["Jb"], 2),
        "Jo_z": round(bd["Jo_nexrad_z"], 1), "Jo_clear": round(bd["Jo_nexrad_clear"], 1),
        "Jo_vr": round(bd["Jo_nexrad_vr"], 1), "Jo_rh": round(bd["Jo_nexrad_rh"], 1),
        **({"Jo_asos": round(bd["Jo_asos"], 1)} if w_asos > 0.0 else {}),
        "Jo_upper_uv": round(bd["Jo_upper_uv"], 1), "Jo_upper_tq": round(bd["Jo_upper_tq"], 1),
        "Jo_dense_sfc": round(bd["Jo_dense_sfc"], 1), "Jo_abi_wv": round(bd["Jo_abi_wv"], 1),
        "Jo_glm": round(bd["Jo_glm"], 1), "Jo_mrms_z": 0.0,
        "g_norm": round(g_norm0, 3), "alpha": 0.0,
        "fwd_s": round(t0_p["fwd_s"], 2), "ad_s": round(t0_p["ad_s"], 2),
    }]
    if rank == 0:
        print(
            f"[{tag}] (P={comm.n_ranks}) eff_w=(Z={eff_w_z:.3f} Clr={eff_w_clear:.2f} Vr={eff_w_vr:.3f}) "
            f"it=0 J={J:,.1f} (Z={bd['Jo_nexrad_z']:,.0f} clr={bd['Jo_nexrad_clear']:,.0f} "
            f"Vr={bd['Jo_nexrad_vr']:,.0f} RH={bd['Jo_nexrad_rh']:,.0f} upUV={bd['Jo_upper_uv']:,.0f} "
            f"sfc={bd['Jo_dense_sfc']:,.0f} abi={bd['Jo_abi_wv']:,.0f} glm={bd['Jo_glm']:,.0f}) "
            f"|g|={g_norm0:.1f} [fwd={t0_p['fwd_s']:.1f}s ad={t0_p['ad_s']:.1f}s]",
            flush=True,
        )

    s_hist: List[cp.ndarray] = []
    y_hist: List[cp.ndarray] = []
    rho_hist: List[float] = []
    iters_completed = 0

    for it in range(1, max_iters + 1):
        if relinearize_at_iter > 0 and it == relinearize_at_iter + 1:
            P_diag = block_preconditioner(g_safe, layout)
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            if rank == 0:
                print(f"[{tag}] it={it} relinearized P_diag & reset L-BFGS history", flush=True)

        t_ov0 = time.perf_counter()

        def _compute_dir(use_hist: bool) -> cp.ndarray:
            if (not use_hist) or len(s_hist) == 0:
                d_loc = -(g_safe * P_diag) * np.float32(init_step_scale)
            else:
                q = g_safe.copy()
                m_cur = len(s_hist)
                alphas_l = [0.0] * m_cur
                for i in range(m_cur - 1, -1, -1):
                    al = rho_hist[i] * _dist_dot(s_hist[i], q)
                    alphas_l[i] = al
                    q = q - np.float32(al) * y_hist[i]
                sl, yl = s_hist[-1], y_hist[-1]
                yy = _dist_dot(yl * P_diag, yl)
                sy = _dist_dot(sl, yl)
                gamma = (sy / yy) if (yy > 1e-30 and sy > 0.0 and math.isfinite(sy / yy)) else float(init_step_scale)
                gamma = min(1.0e6, max(1.0e-6, gamma))
                r_vec = (q * P_diag) * np.float32(gamma)
                for i in range(m_cur):
                    be = rho_hist[i] * _dist_dot(y_hist[i], r_vec)
                    r_vec = r_vec + s_hist[i] * np.float32(alphas_l[i] - be)
                d_loc = -r_vec
                gd = _dist_dot(g_safe, d_loc)
                if (not math.isfinite(gd)) or gd >= 0.0:
                    s_hist.clear(); y_hist.clear(); rho_hist.clear()
                    prof_tot["n_lbfgs_resets"] += 1
                    d_loc = -(g_safe * P_diag) * np.float32(init_step_scale * 0.85)
            d_rms = math.sqrt(max(0.0, _dist_dot(d_loc, d_loc)) / max(1, xform.global_total_size))
            return cap_step(d_loc, d_rms, max_step_rms, layout)

        d = _compute_dir(use_hist=True)
        prof_tot["lbfgs_overhead_s"] += time.perf_counter() - t_ov0

        alpha_ok = 0.0
        v_best = v
        J_best = J
        bd_best = bd
        traj_best = None
        cache_best = None
        cot_best = None
        t_fwd_best = {"fwd_s": 0.0, "obs_s": 0.0}
        need_ad = (it < max_iters)

        for attempt in range(2):
            alphas_try = step_lengths(attempt, bool(s_hist))
            for alpha_try in alphas_try:
                v_try = cp.clip(v + np.float32(alpha_try) * d, np.float32(-6.0), np.float32(6.0))
                store_this = need_ad and (attempt == 0) and (alpha_try == 1.0)
                ok_loc = 1.0
                err_msg = ""
                J_try = float("inf")
                traj_try = cache_try = cot_try = bd_try = tf_try = None
                try:
                    J_try, traj_try, cache_try, cot_try, bd_try, tf_try = _eval_forward(
                        v_try, store_for_ad=store_this
                    )
                except Exception as e:
                    ok_loc = 0.0
                    err_msg = str(e)
                # Lockstep check across ranks (if any rank fails, all ranks halve!)
                n_ok = comm.allreduce_sum_f64(ok_loc)
                if n_ok < comm.n_ranks - 0.5:
                    if rank == 0:
                        print(f"[{tag}] it={it} alpha={alpha_try:.3f} FAILED ({err_msg}) -> halving", flush=True)
                    del traj_try, cache_try, cot_try
                    continue
                if math.isfinite(J_try) and J_try < J:
                    alpha_ok = alpha_try
                    v_best = v_try
                    J_best = J_try
                    bd_best = bd_try
                    traj_best = traj_try
                    cache_best = cache_try
                    cot_best = cot_try
                    t_fwd_best = tf_try
                    break
                del traj_try, cache_try, cot_try
            if alpha_ok > 0.0 or len(s_hist) == 0:
                break
            s_hist.clear(); y_hist.clear(); rho_hist.clear()
            prof_tot["n_lbfgs_resets"] += 1
            d = _compute_dir(use_hist=False)
            if rank == 0:
                print(f"[{tag}] it={it} L-BFGS secant stall -> reset history to preconditioned SD", flush=True)

        if alpha_ok == 0.0:
            if rank == 0:
                print(f"[{tag}] it={it} line search converged/stalled -> stopping", flush=True)
            break

        iters_completed = it
        endpoint = {k: arr.copy() for k, arr in traj_best["endpoint"].items()}
        t_ad_it = {"ad_s": 0.0, "b_adj_s": 0.0}
        if need_ad:
            if not (traj_best.get("pre_snaps") or traj_best.get("segments") or traj_best.get("k_hbm_start", 999999) < traj_best.get("n_steps", 0)):
                del traj_best, cache_best, cot_best
                J_best, traj_best, cache_best, cot_best, bd_best, tf_re = _eval_forward(v_best, store_for_ad=True)
                t_fwd_best["fwd_s"] += tf_re["fwd_s"]
                endpoint = {k: arr.copy() for k, arr in traj_best["endpoint"].items()}
            else:
                prof_tot["n_reused_fwd_passes"] += 1
            g_new_raw, t_ad_it = _eval_adjoint(v_best, traj_best, cache_best, cot_best)
            g_new = clip_gradient(g_new_raw, layout)
        else:
            g_new = g_safe

        del traj_best, cache_best, cot_best
        cp.get_default_memory_pool().free_all_blocks()
        s_k = v_best - v
        y_k = g_new - g_safe
        sy = _dist_dot(s_k, y_k)
        if sy > 1e-12:
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
            s_hist.append(s_k); y_hist.append(y_k); rho_hist.append(1.0 / sy)

        v, J, g_safe, bd = v_best, J_best, g_new, bd_best
        gn = _dist_norm(g_safe)
        red = 100.0 * (1.0 - J / max(1e-12, J0))
        hist.append({
            "iter": it, "J": round(J, 2), "Jb": round(bd["Jb"], 2),
            "Jo_z": round(bd["Jo_nexrad_z"], 1), "Jo_clear": round(bd["Jo_nexrad_clear"], 1),
            "Jo_vr": round(bd["Jo_nexrad_vr"], 1), "Jo_rh": round(bd["Jo_nexrad_rh"], 1),
            **({"Jo_asos": round(bd["Jo_asos"], 1)} if w_asos > 0.0 else {}),
            "Jo_upper_uv": round(bd["Jo_upper_uv"], 1), "Jo_upper_tq": round(bd["Jo_upper_tq"], 1),
            "Jo_dense_sfc": round(bd["Jo_dense_sfc"], 1), "Jo_abi_wv": round(bd["Jo_abi_wv"], 1),
            "Jo_glm": round(bd["Jo_glm"], 1), "Jo_mrms_z": 0.0,
            "g_norm": round(gn, 3), "alpha": alpha_ok, "J_reduction_pct": round(red, 2),
            "fwd_s": round(t_fwd_best["fwd_s"], 2), "ad_s": round(t_ad_it["ad_s"], 2),
        })
        if rank == 0:
            print(
                f"[{tag}] (P={comm.n_ranks}) it={it} alpha={alpha_ok:.3f} J={J:,.1f} (-{red:.1f}%) "
                f"(Z={bd['Jo_nexrad_z']:,.0f} clr={bd['Jo_nexrad_clear']:,.0f} Vr={bd['Jo_nexrad_vr']:,.0f} "
                f"RH={bd['Jo_nexrad_rh']:,.0f} upUV={bd['Jo_upper_uv']:,.0f} sfc={bd['Jo_dense_sfc']:,.0f} "
                f"abi={bd['Jo_abi_wv']:,.0f} glm={bd['Jo_glm']:,.0f}) [fwd={t_fwd_best['fwd_s']:.1f}s ad={t_ad_it['ad_s']:.1f}s]",
                flush=True,
            )

    wall = time.perf_counter() - t_wall0
    red_tot = 100.0 * (1.0 - J / max(1e-12, J0))
    degraded = (iters_completed < int(min_iters_required)) or (red_tot < float(min_cost_drop_pct))
    summary = {
        "tag": tag,
        "engine": "InnerLoopModel",
        "solver": "distributed_r2_preconditioned_lbfgs",
        "n_ranks": int(comm.n_ranks),
        "inner_window_differentiated_physics": list(model.inner_window_differentiated_physics),
        "inner_window_omitted_physics": list(model.inner_window_omitted_physics),
        "wall_s": round(wall, 2),
        "iters_completed": iters_completed,
        "J0": round(J0, 2),
        "J_final": round(J, 2),
        "J_reduction_pct": round(red_tot, 2),
        "degraded": bool(degraded),
        "degraded_reason": (
            f"iters={iters_completed}<{min_iters_required} or drop={red_tot:.1f}%<{min_cost_drop_pct}%"
            if degraded else None
        ),
        "clear_guard_applied": bool(clear_guard_applied),
        "obs_norm_factors": dict(obs_norm) if obs_norm else None,
        "eff_weights": {"w_z": round(eff_w_z, 4), "w_clear": round(eff_w_clear, 4), "w_vr": round(eff_w_vr, 4)},
        "Jo_mrms_z": 0.0,
        "breakdown_0": {k: round(val, 2) for k, val in bd0.items()},
        "breakdown_final": {k: round(val, 2) for k, val in bd.items()},
        "v_l2": round(_dist_norm(v), 3),
        "gradient_spikes_limited": list(layout.spikes),
        **guard_receipt(guard, guards),
        "history": hist,
        "wengert_hits": int(model.metrics.get("wengert_hits", 0)),
        "host_snap_spills": int(model.metrics.get("host_snap_spills", 0)),
        "peak_vram_gib_cupy": round(float(model.prof.get("peak_pool_gib", 0.0)), 3),
        "peak_gpu_used_gib_rank": round(float(model.prof.get("peak_gpu_used_gib", 0.0)), 3),
        "halo_fwd_rounds": int(model.halo_exchanger.fwd_rounds),
        "halo_ad_rounds": int(model.halo_exchanger.ad_rounds),
        "halo_fwd_s": round(float(model.halo_exchanger.fwd_halo_s), 3),
        "halo_ad_s": round(float(model.halo_exchanger.ad_halo_s), 3),
        "comm_wall_s": round(float(comm.comm_wall_s), 3),
        "stage_profile_s": {k: (round(vv, 3) if isinstance(vv, float) else vv) for k, vv in prof_tot.items()},
        "model_profile_s": {k: round(vv, 3) for k, vv in model.prof.items()},
    }
    return endpoint, v, summary, endpoint_bg


# =============================================================================
# 7. GLOBAL MESH PARTITIONING, MULTI-GPU MONITOR, GATHER & SEAM-FREE WRITE-BACK
# =============================================================================

def partition_mpas_mesh_for_da(
    grid_nc: Path | str,
    init_nc: Path | str,
    n_ranks: int,
    *,
    ring_depth: int = 3,
) -> Dict[str, Any]:
    """Partition an MPAS mesh into n_ranks balanced contiguous domains + halo tables.

    Includes the canonical regional garbage donor cell in replicated_cells so PaddedRegionalHostMesh
    works identically on both global_vr and regional meshes across all P ranks.
    """
    from woof.hex.cuda_regional_forecast_v841 import regional_garbage_donor
    from woof.hex.mesh import Mesh
    from woof.hex.partition_assets_v841 import build_partition_layouts_from_csr
    from woof.hex.partition_field_halos_v841 import build_field_indices
    from woof.hex.partition_samehost_tables_v841 import build_all

    n_ranks = int(n_ranks)
    if n_ranks < 2:
        raise ValueError("partition_mpas_mesh_for_da requires n_ranks >= 2")

    with nc.Dataset(str(grid_nc), "r") as ds_g, nc.Dataset(str(init_nc), "r") as ds_i:
        required = {"fEdge", "fVertex", "deriv_two", "coeffs_reconstruct", "cellTangentPlane"}
        keep = set(ds_g.variables) | required
        mesh = Mesh.from_netcdf(Path(init_nc), exclude_variables=frozenset(set(ds_i.variables) - keep))

    coc = np.asarray(mesh.arrays["cellsOnCell"], dtype=np.int64)
    ncells = int(coc.shape[0])

    # Deterministic 3D recursive coordinate bisection on (xCell, yCell, zCell) -> balanced compact domains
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

    neoc = np.asarray(mesh.arrays["nEdgesOnCell"], dtype=np.int64)
    col_idx = np.arange(coc.shape[1], dtype=np.int64)[None, :]
    cov_raw = np.asarray(mesh.arrays["cellsOnVertex"], dtype=np.int32)
    coe_raw = np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int32)
    is_zero_based = bool(int(coe_raw.min()) == 0 or int(coe_raw.min()) == -1)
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

    donor_global = regional_garbage_donor(getattr(mesh, "attrs", {}), ncells)
    layouts = list(
        build_partition_layouts_from_csr(
            offsets,
            flat,
            cell_part,
            halo_rings=int(ring_depth),
            cells_on_vertex=cov0,
            cells_on_edge=coe0,
            edges_on_edge=eoe0,
            n_edges_on_edge=neoe,
            replicated_cells=(donor_global,),
        )
    )
    tables = build_all(layouts)
    coe_global = np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int64)
    field_indices = build_field_indices(layouts, coe_global, tables=tables)
    peers_by_rank = [sorted(int(p.peer) for p in tbl.peers) for tbl in tables]
    return {
        "n_ranks": int(n_ranks),
        "n_global_cells": int(mesh.n_cells),
        "n_global_edges": int(mesh.n_edges),
        "n_global_vertices": int(mesh.n_vertices),
        "layouts": layouts,
        "tables": tables,
        "field_indices": field_indices,
        "peers_by_rank": peers_by_rank,
    }


def gather_owned_state_to_rank0(
    local_state: Mapping[str, cp.ndarray],
    layout: Any,
    layouts: Sequence[Any],
    n_global_cells: int,
    n_global_edges: int,
    comm: ShmComm,
    *,
    extra_cell_1d_keys: Sequence[str] = ("tskin", "tsoil"),
) -> Optional[Dict[str, np.ndarray]]:
    """Gather owned cells & owned edges from all P ranks onto rank 0 into exact global arrays!"""
    nC_own = int(layout.n_owned_cells)
    nE_own = int(layout.n_owned_edges)
    payload: Dict[str, np.ndarray] = {
        "rho": cp.asnumpy(local_state["rho"][:, :nC_own]).astype(np.float32),
        "rho_theta": cp.asnumpy(local_state["rho_theta"][:, :nC_own]).astype(np.float32),
        "rho_u": cp.asnumpy(local_state["rho_u"][:, :nE_own]).astype(np.float32),
        "rho_w": cp.asnumpy(local_state["rho_w"][:, :nC_own]).astype(np.float32),
        "scalars": cp.asnumpy(local_state["scalars"][:, :, :nC_own]).astype(np.float32),
    }
    for k in extra_cell_1d_keys:
        if k in local_state:
            payload[k] = cp.asnumpy(local_state[k][:nC_own]).astype(np.float32)

    all_parts = comm.gather_obj(payload, dst=0)
    if comm.rank != 0 or all_parts is None:
        return None

    nz = int(all_parts[0]["rho"].shape[0])
    n_sc = int(all_parts[0]["scalars"].shape[0])
    glob: Dict[str, np.ndarray] = {
        "rho": np.empty((nz, n_global_cells), dtype=np.float32),
        "rho_theta": np.empty((nz, n_global_cells), dtype=np.float32),
        "rho_u": np.empty((nz, n_global_edges), dtype=np.float32),
        "rho_w": np.empty((nz + 1, n_global_cells), dtype=np.float32),
        "scalars": np.empty((n_sc, nz, n_global_cells), dtype=np.float32),
    }
    for k in extra_cell_1d_keys:
        if k in all_parts[0]:
            glob[k] = np.empty((n_global_cells,), dtype=np.float32)

    for r, part in enumerate(all_parts):
        lay_r = layouts[r]
        c_ids = np.asarray(lay_r.cell_l2g[: lay_r.n_owned_cells], dtype=np.int64)
        e_ids = np.asarray(lay_r.edge_l2g[: lay_r.n_owned_edges], dtype=np.int64)
        glob["rho"][:, c_ids] = part["rho"]
        glob["rho_theta"][:, c_ids] = part["rho_theta"]
        glob["rho_u"][:, e_ids] = part["rho_u"]
        glob["rho_w"][:, c_ids] = part["rho_w"]
        glob["scalars"][:, :, c_ids] = part["scalars"]
        for k in extra_cell_1d_keys:
            if k in part:
                glob[k][c_ids] = part[k]
    return glob


def write_global_incremental_analysis_nc(
    ep_opt_g: Mapping[str, np.ndarray],
    ep_bg_g: Mapping[str, np.ndarray],
    init_nc: Path | str,
    bg_end_nc: Path | str,
    out_nc: Path | str,
    xtime_str: str,
    *,
    grid_nc: Optional[Path | str] = None,
    write_mode: str = "direct",
    use_mo_surface: bool = True,
    diag_opt_g: Optional[Mapping[str, np.ndarray]] = None,
    diag_bg_g: Optional[Mapping[str, np.ndarray]] = None,
    update_diagnostics: bool = True,
    apply_lbcs: bool = False,
    bg_beg_nc: Optional[Path] = None,
    graupel_closure: Any = None,
    rules: Any = None,
) -> Dict[str, Any]:
    """Write the endpoint gathered on rank 0 with the one-card analysis writer, so both routes write the same file."""
    out_p = Path(out_nc)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # A background written under the history names still fills the analysis template.
    template = out_p.with_name(f"._tmp_whole_{out_p.name}")
    shutil.copy2(init_nc, template)
    with nc.Dataset(str(bg_end_nc), "r") as dh, nc.Dataset(str(template), "r+") as di:
        for src_v, dst_v in (("normal_u", "u"), ("tsk", "skintemp"), ("t2", "t2m")):
            if src_v in dh.variables and src_v not in di.variables and dst_v in di.variables and dh[src_v].shape == di[dst_v].shape:
                di[dst_v][:] = dh[src_v][:]
        for extra_v in ("tke_edmf", "o3mr"):
            if extra_v in dh.variables and extra_v not in di.variables:
                src_var = dh[extra_v]
                if all(dim in di.dimensions for dim in src_var.dimensions):
                    di.createVariable(extra_v, src_var.dtype, src_var.dimensions)[:] = src_var[:]

    writer = WholeMeshWriter(Path(grid_nc or init_nc), Path(init_nc), apply_lbcs=apply_lbcs)
    if bg_beg_nc is not None:
        from woof_rda.engines.fast.tempo_refl_gpu import particle_kinds_of_files

        writer.echo_kinds = particle_kinds_of_files(bg_beg_nc, bg_end_nc)      # as the ranks read them
    writer.graupel_closure = graupel_closure             # added graupel is written as the solver fitted it
    writer.storm_rules = rules
    update_diagnostics = bool(update_diagnostics and diag_opt_g is not None and diag_bg_g is not None)
    stats: Dict[str, Any] = {"write_mode": write_mode}
    stats.update(
        write_analysis(
            writer,
            writer.state(ep_opt_g, diag_opt_g),
            writer.state(ep_bg_g, diag_bg_g),
            init_nc=template,
            bg_end_nc=Path(bg_end_nc),
            out_nc=out_p,
            stamp=xtime_str,
            write_mode=write_mode,
            use_mo_surface=use_mo_surface,
            update_surface_diags=update_diagnostics,
        )
    )
    template.unlink(missing_ok=True)
    with nc.Dataset(str(out_p), "r") as da:
        for name, key in (("theta", "n_nan_theta"), ("u", "n_nan_u"), ("qv", "n_nan_qv")):
            stats[key] = int(np.isnan(np.asarray(da[name][0], np.float32)).sum())
        for name in ("qr", "qs", "qg"):
            if name in da.variables:
                stats[f"{name}_max_gkg"] = round(float(np.max(np.asarray(da[name][0], np.float32))) * 1000.0, 4)
    return stats


def audit_partition_seams(
    field_global: np.ndarray,
    layouts: Sequence[Any],
    cells_on_edge_0b: np.ndarray,
) -> Dict[str, float]:
    """Compare mean |grad| across partition-boundary edges vs interior edges to verify ZERO seam jump!"""
    n_cells = int(field_global.shape[-1])
    owner = np.full((n_cells,), -1, dtype=np.int32)
    for r, lay in enumerate(layouts):
        owner[np.asarray(lay.cell_l2g[: lay.n_owned_cells], dtype=np.int64)] = r
    c0 = cells_on_edge_0b[:, 0]
    c1 = cells_on_edge_0b[:, 1]
    valid = (c0 >= 0) & (c0 < n_cells) & (c1 >= 0) & (c1 < n_cells)
    c0v, c1v = c0[valid], c1[valid]
    is_seam = owner[c0v] != owner[c1v]
    diff = np.abs(field_global[..., c0v] - field_global[..., c1v])
    seam_mean = float(np.mean(diff[..., is_seam])) if np.any(is_seam) else 0.0
    intr_mean = float(np.mean(diff[..., ~is_seam])) if np.any(~is_seam) else 0.0
    seam_max = float(np.max(diff[..., is_seam])) if np.any(is_seam) else 0.0
    intr_max = float(np.max(diff[..., ~is_seam])) if np.any(~is_seam) else 0.0
    return {
        "n_seam_edges": int(np.sum(is_seam)),
        "n_interior_edges": int(np.sum(~is_seam)),
        "seam_mean_abs_jump": round(seam_mean, 6),
        "interior_mean_abs_jump": round(intr_mean, 6),
        "seam_to_interior_ratio": round(seam_mean / max(1e-12, intr_mean), 4),
        "seam_max_abs_jump": round(seam_max, 6),
        "interior_max_abs_jump": round(intr_max, 6),
    }


class NvidiaSmiMultiMonitor:
    """Polls nvidia-smi every 0.5 s for physical GPU memory.used across multiple GPU IDs."""

    def __init__(self, gpu_ids: Sequence[int], interval_s: float = 0.5) -> None:
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.peak_mib_by_gpu: Dict[int, float] = {g: 0.0 for g in self.gpu_ids}
        self.n_samples = 0
        self._thr = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thr.start()

    def _run(self) -> None:
        from woof_rda.devices import card_numbers_by_smi_index, smi_values_by_card

        by_smi = card_numbers_by_smi_index(self.gpu_ids)
        id_arg = ",".join(by_smi)
        # index and uuid both: a card the caller named by its UUID (CUDA_VISIBLE_DEVICES=GPU-..., as card schedulers
        # may) is answered under its index. THE BREAKAGE THIS PREVENTS: matched by index alone, such a card never matched and
        # the receipt said 0 GiB for a card holding 24,994 MiB (two ranks on one 32 GB card, 18 Dec 2026).
        cmd = [
            "nvidia-smi",
            f"--id={id_arg}",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=30.0).strip()
                with self._lock:
                    self.n_samples += 1
                    for gid, mib in smi_values_by_card(out, by_smi):
                        if gid in self.peak_mib_by_gpu and mib > self.peak_mib_by_gpu[gid]:
                            self.peak_mib_by_gpu[gid] = mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thr.join(timeout=3.0)
        with self._lock:
            per_gpu = {str(g): round(v / 1024.0, 3) for g, v in self.peak_mib_by_gpu.items()}
            return {
                "gpu_ids": list(self.gpu_ids),
                "n_samples": self.n_samples,
                "per_gpu_peak_gib": per_gpu,
                "max_gpu_peak_gib": round(max(self.peak_mib_by_gpu.values(), default=0.0) / 1024.0, 3),
                "mean_gpu_peak_gib": round(
                    sum(self.peak_mib_by_gpu.values()) / max(1, len(self.gpu_ids)) / 1024.0, 3
                ),
                "sum_gpu_peak_gib": round(sum(self.peak_mib_by_gpu.values()) / 1024.0, 3),
            }


# =============================================================================
# 8. MULTI-PROCESS WORKER & PRODUCTION PHASE-DA ORCHESTRATOR
# =============================================================================

def _phase_da_worker_main(
    rank: int,
    gpu_id: int,
    comm_spec: Dict[str, Any],
    part_info_path: str,
    routing: Dict[str, Any],
    obs_win_dir: str,
    aux_obs_root: Optional[str],
    cfg: Dict[str, Any],
    run_dir: str,
    warm_start: bool,
    max_vram_gib: Optional[float],
) -> None:
    """Dedicated per-GPU worker process (isolated CUDA context, 1/P VRAM!)."""
    from woof_rda.devices import card_id
    from woof_rda.ranks import die_with_parent, report_rank_failure

    die_with_parent()
    os.environ["CUDA_VISIBLE_DEVICES"] = card_id(gpu_id)
    os.environ["WOOF_SATMEDMF_FAST_FLOAT"] = "1"
    os.environ["WOOF_SATMEDMF_SCALAR_PROMOTE"] = "1"
    os.environ["WOOF_SAS_FAST_FLOAT"] = "1"
    os.environ["WOOF_HEX_NUMERICS"] = "fast"

    comm = ShmComm(comm_spec, rank, register_cuda_pinned=True)
    failed = False
    try:
        from woof.hex.cuda_transport_v841 import limiter_species_per_pass
        from woof_rda.engines.fast.cycle_driver import FileAccessTracker
        from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
        from woof_rda.engines.fast.multi_radar_obs_gpu import build_mpas_kdtree, load_nexrad_window_slots
        from .runner import _load_goes_abi_closest, _load_optional_aux_obs
        from .inner_loop_model import InnerLoopModel

        _mrms_tracker = FileAccessTracker()
        _mrms_tracker.install_audit_hook()
        _mrms_tracker.set_phase("analysis")

        t_wall0 = time.perf_counter()
        part_info = pickle.loads(Path(part_info_path).read_bytes())
        layouts = part_info["layouts"]
        tables = part_info["tables"]
        field_indices = part_info["field_indices"]
        layout = layouts[rank]
        n_global_cells = int(part_info["n_global_cells"])
        n_global_edges = int(part_info["n_global_edges"])

        m_cfg = cfg["model"]
        o_cfg = cfg["observations"]
        g_cfg = cfg["guardrails"]
        s1_cfg = cfg["stage1_synoptic"]
        s2_cfg = cfg["stage2_storm"]

        dt_s = float(m_cfg["dt_s"])
        n_steps = int(round(float(m_cfg["window_minutes"]) * 60.0 / dt_s))
        n_sub = int(m_cfg["n_acoustic_sub_steps"])
        write_mode = str(m_cfg.get("write_mode", "incremental"))
        update_surface_diags = bool(m_cfg.get("update_surface_diagnostics", True))
        use_mo_surface = bool(o_cfg.get("dense_surface_monin_obukhov_coupled_tskin", True))

        t_beg_dt: dt.datetime = routing["t_beg_dt"]
        t0_dt: dt.datetime = routing["t0_dt"]
        t_beg_ep = t_beg_dt.timestamp()
        h_beg = Path(routing["bg_beg_nc"])
        h_end = Path(routing["bg_end_nc"])
        grid_nc = Path(routing["grid_nc"])
        init_nc = Path(routing["init_nc"])
        mesh_topology = str(routing.get("mesh_topology", m_cfg.get("mesh_topology", "regional")))
        apply_lbcs = bool(routing.get("apply_lbcs", m_cfg.get("apply_lbcs", mesh_topology != "global_vr")))
        dx_cut_km = float(m_cfg.get("dx_storm_cutoff_km", 6.5))
        dx_w_km = float(m_cfg.get("dx_storm_width_km", 1.2))

        stage_times: Dict[str, float] = {}

        # 1. Build ShmHaloExchanger + local geometry + partitioned InnerLoopModel
        t_b0 = time.perf_counter()
        max_loc_c = max(int(l.n_local_cells) for l in layouts)
        max_loc_e = max(int(l.n_local_edges) for l in layouts)
        with nc.Dataset(str(init_nc), "r") as ds_tmp:
            nz_tmp = int(len(ds_tmp.dimensions["nVertLevels"]))
        n_sp_per_pass = limiter_species_per_pass(8, nlev=nz_tmp, ncells=max_loc_c, nedges=max_loc_e)
        fct_parts = (8 + n_sp_per_pass - 1) // n_sp_per_pass
        halo_exch = ShmHaloExchanger(rank, layouts, tables, field_indices, comm, fct_scale_parts=fct_parts)

        local_geom = build_local_mpas_gpu_geometry(init_nc, layout, mesh_topology=mesh_topology)
        bdy_targets = (
            [(0.0, h_beg), (float(m_cfg["window_minutes"]) * 60.0, h_end)] if apply_lbcs else None
        )
        model = InnerLoopModel(
            grid_nc,
            init_nc,
            h_beg,
            dt=dt_s,
            n_acoustic_sub_steps=n_sub,
            use_tempo=bool(m_cfg["use_tempo"]),
            use_lagged_heating=bool(m_cfg["use_lagged_heating"]),
            hold_fct_bounds_ad=m_cfg.get("hold_fct_bounds_ad"),
            enable_pbl=bool(m_cfg["enable_pbl"]),
            enable_lsm=bool(m_cfg["enable_lsm"]),
            enable_rad=bool(m_cfg["enable_rad"]),
            freeze_pbl_mom_diff_coeff_ad=bool(m_cfg.get("freeze_pbl_mom_diff_coeff_ad", False)),
            smooth_switches=bool(m_cfg["smooth_switches"]),
            smooth_tempo_q_scale=float(m_cfg["smooth_tempo_q_scale"]),
            t0_utc_epoch=t_beg_ep,
            max_vram_gib=float(max_vram_gib) if max_vram_gib is not None else 88.0,
            bdy_target_ncs=bdy_targets,
            bg_end_nc=h_end,
            config_apply_lbcs=apply_lbcs,
            mesh_topology=mesh_topology,
            use_pinned_snaps=bool(m_cfg.get("use_pinned_snaps", True)),
            mixed_precision_tape=bool(m_cfg.get("mixed_precision_tape", False)),
            partition_layout=layout,
            halo_exchanger=halo_exch,
        )
        from woof_rda.engines.fast.tempo_refl_gpu import graupel_closure_of_file, particle_kinds_of_files

        model.graupel_closure = graupel_closure_of_file(h_beg)
        rules = model.storm_rules = storm_rules(o_cfg)
        whole_kinds = particle_kinds_of_files(h_beg, h_end)
        model.echo_kinds = whole_kinds and [k.of_cells(np.asarray(layout.cell_l2g, dtype=np.int64)) for k in whole_kinds]
        stage_times["model_build_s"] = round(time.perf_counter() - t_b0, 2)

        # 2. Load global obs on CPU/temporary GPU, compute exact global obs_norm, then partition to owned cells!
        t_obs0 = time.perf_counter()
        g2l = _build_g2l_cell_map(layout, n_global_cells)
        n_own = int(layout.n_owned_cells)

        win_min = int(round(float(m_cfg.get("window_minutes", 15))))
        slot_step = max(1, int(round(float(m_cfg.get("slot_interval_minutes", 5)))))
        slot_mins = list(range(0, win_min + 1, slot_step))
        if slot_mins[-1] != win_min:
            slot_mins.append(win_min)
        slot_steps = regional_slot_steps(slot_mins, dt_s, n_steps)
        slot_eps = [t_beg_ep + m * 60.0 for m in slot_mins]

        # Build temporary global geometry purely for exact identical KDTree obs mapping, then immediately free it!
        geom_g = MpasGpuGeometry.from_mpas_nc(str(init_nc))
        tree_g = build_mpas_kdtree(geom_g)
        from .runner import resolve_radar_window_dir

        obs_win_dir = resolve_radar_window_dir(Path(obs_win_dir), t0_dt, int(m_cfg.get("window_minutes", 15)))
        z_slots_g, vr_slots_g = load_nexrad_window_slots(
            Path(obs_win_dir),
            geom_g,
            tree_g,
            slot_eps,
            half_slot_sec=float(o_cfg["half_slot_sec"]),
            sigma_z_echo=float(o_cfg["sigma_z_echo"]),
            sigma_z_clear=float(o_cfg["sigma_z_clear"]),
            sigma_vr=float(o_cfg["sigma_vr"]),
            start_nc=init_nc,
            echo_weight_from_reports_read=rules.echo_weight_from_reports_read,
            radial_wind_over_beam=rules.radial_wind_over_beam_without_fall,
        )
        if not bool(o_cfg.get("nexrad_3d_z", True)):
            z_slots_g = [None] * len(slot_mins)
        if not bool(o_cfg.get("nexrad_3d_vr", True)):
            vr_slots_g = [None] * len(slot_mins)
        if mesh_topology == "global_vr":
            st_g = compute_storm_scale_taper(
                compute_cell_dx_km(geom_g), dx_cutoff_km=dx_cut_km, width_km=dx_w_km
            )
            for zs in z_slots_g:
                if zs is not None and getattr(zs, "weight", None) is not None:
                    zs.weight = apply_radar_taper_weights(zs.weight, zs.interp.c0, st_g)
            for vrs in vr_slots_g:
                if vrs is not None and getattr(vrs, "weight", None) is not None:
                    vrs.weight = apply_radar_taper_weights(vrs.weight, vrs.interp.c0, st_g)

        from .obs_and_b_gpu import build_nexrad_cloud_rh_slot, lifting_level_agl
        cloud_base_g = lifting_level_agl(init_nc) if rules.moist_air_above_cloud_base_only else None
        rh_slots_g = [
            build_nexrad_cloud_rh_slot(z_slots_g[i], geom_g, z_thresh_dbz=25.0, cloud_base_agl=cloud_base_g)
            if (bool(o_cfg.get("nexrad_incloud_rh", True)) and z_slots_g[i] is not None)
            else None
            for i in range(len(slot_mins))
        ]
        use_obs_norm = bool(g_cfg.get("obs_count_normalization", True))
        norm_kw = dict(
            n_ref_echo=float(g_cfg.get("n_ref_z_echo", 1_400_000.0)),
            n_ref_clear=float(g_cfg.get("n_ref_z_clear", 40_000.0)),
            n_ref_vr=float(g_cfg.get("n_ref_vr", 1_400_000.0)),
            clamp_min=float(g_cfg["norm_clamp_min"]),
            clamp_max=float(g_cfg["norm_clamp_max"]),
        )
        norm_f = compute_obs_count_norm_factors(z_slots_g, vr_slots_g, **norm_kw) if use_obs_norm else None
        norm_s1 = compute_obs_count_norm_factors([], vr_slots_g, **norm_kw) if use_obs_norm else None
        aux_g = _load_optional_aux_obs(
            Path(aux_obs_root) if aux_obs_root else None,
            geom_g,
            tree_g,
            t_beg_ep,
            t0_dt,
            slot_eps,
            o_cfg,
            float(s1_cfg["weights"]["w_vad"]),
            float(s2_cfg["weights"]["w_vad"]),
            station_dirs=[d for d in (Path(aux_obs_root) if aux_obs_root else None, Path(obs_win_dir), Path(obs_win_dir).parent) if d is not None],
            start_nc=init_nc,
        )
        from .obs_and_b_gpu import read_reports_as_the_operator_does
        echo_reports = read_reports_as_the_operator_does(z_slots_g, slot_mins, win_min, (h_beg, h_end), whole_kinds)
        del whole_kinds
        if bool(o_cfg.get("leave_out_bright_band", False)):       # experimental, off by default
            from .obs_and_b_gpu import mark_bright_band

            echo_reports["bright_band"] = mark_bright_band(z_slots_g, slot_mins, win_min, (h_beg, h_end), geom_g)
        from .runner import attach_forecast_station_values, refuse_without_reports, station_notes
        refuse_without_reports(z_slots_g, vr_slots_g, aux_g, o_cfg, Path(aux_obs_root) if aux_obs_root else None,
                               Path(obs_win_dir), t_beg_dt, t0_dt)
        aux_g["sfc_info"]["operator"] = attach_forecast_station_values(aux_g["sfc_slots"], h_beg, h_end, slot_mins, win_min)
        from .runner import _find_all
        from .station_check import check_station_reports
        aux_g["sfc_info"]["check"] = check_station_reports(aux_g["sfc_slots"], geom_g)      # before the networks: a broken airport would shift them all
        from .station_networks import station_network_settings, treat_station_networks
        aux_g["sfc_info"]["networks"] = treat_station_networks(
            aux_g["sfc_slots"], geom_g, station_network_settings(o_cfg), t0_epoch=t0_dt.timestamp(),
            table_files=_find_all(Path(aux_obs_root) if aux_obs_root else None, ("station_offsets_*.csv",)))
        station_set, notes = dict(aux_g["sfc_info"]), station_notes(aux_g)

        # Load ABI using the EXACT global KDTree (so every pixel maps to the identical
        # owning cell as 1-GPU, with zero partition-boundary bleed), then slice to owned
        # cells and synchronize the exact global mean ABI bias across all ranks!
        abi_obs_loc = None
        if bool(o_cfg.get("goes_abi_clear_wv", True)) and aux_obs_root:
            from .runner import _goes_abi_closest
            from .all7_obs_operators_gpu import GoesAbiClearWvObs, calibrate_abi, goes_longitude, wv_path

            nC_loc = model.n_cells
            bg_pad = model.get_bg_padded_gpu()
            rho_zz = cp.maximum(np.float32(1e-4), bg_pad["rho"][:, :nC_loc])
            rt = bg_pad["rho_theta"][:, :nC_loc]
            qv = cp.clip(bg_pad["scalars"][0, :, :nC_loc], np.float32(1e-7), np.float32(0.035))
            thm = rt / rho_zz
            th = thm / (np.float32(1.0) + np.float32(RVORD) * qv)
            p_loc = np.float32(P0) * cp.power(
                cp.maximum(np.float32(1e-6), np.float32(RD) * rho_zz * model.zz_d * thm / np.float32(P0)),
                np.float32(GAMMA),
            )
            t_loc = th * cp.power(cp.maximum(np.float32(100.0), p_loc) / np.float32(P0), np.float32(RCP))
            hit_abi = _goes_abi_closest(Path(aux_obs_root), t0_dt)
            if hit_abi is not None:
                d_abi = np.load(hit_abi[0], allow_pickle=True)
                best_i = hit_abi[1]
                st_a = int(o_cfg["goes_abi_stride"])
                lat_a = d_abi["lat"][::st_a, ::st_a].ravel().astype(np.float64)
                lon_a = d_abi["lon"][::st_a, ::st_a].ravel().astype(np.float64)
                clr_a = (
                    (d_abi["clear_sky_mask"][best_i, ::st_a, ::st_a].ravel() > 0)
                    & (d_abi["box_mask"][::st_a, ::st_a].ravel() > 0)
                )
                c08_a = d_abi["tb_C08"][best_i, ::st_a, ::st_a].ravel().astype(np.float32)
                c09_a = d_abi["tb_C09"][best_i, ::st_a, ::st_a].ravel().astype(np.float32)
                c10_a = d_abi["tb_C10"][best_i, ::st_a, ::st_a].ravel().astype(np.float32)
                m_a = clr_a & np.isfinite(c08_a) & np.isfinite(c09_a) & np.isfinite(c10_a) & (c08_a > 210.0) & (c10_a > 220.0)
                if np.any(m_a):
                    cos_ref_a = max(0.2, math.cos(math.radians(float(aux_g["center_lat"]))))
                    dists_a, idx_g_a = tree_g.query(np.column_stack([lat_a[m_a], lon_a[m_a] * cos_ref_a]), k=1)
                    bdy_g_a = geom_g.bdyWeight.get()
                    ok_g_a = (dists_a < 0.08) & (bdy_g_a[idx_g_a] > 0.15)
                    if np.any(ok_g_a):
                        ci_l_a = g2l[idx_g_a[ok_g_a]]
                        m_own = (ci_l_a >= 0) & (ci_l_a < n_own)
                        if np.any(m_own):
                            abi_obs_loc = GoesAbiClearWvObs(
                                cell_idx=cp.asarray(ci_l_a[m_own], dtype=cp.int32),
                                tb_c08=cp.asarray(c08_a[m_a][ok_g_a][m_own]),
                                tb_c09=cp.asarray(c09_a[m_a][ok_g_a][m_own]),
                                tb_c10=cp.asarray(c10_a[m_a][ok_g_a][m_own]),
                                path=cp.asarray(wv_path(geom_g, idx_g_a[ok_g_a][m_own], goes_longitude(
                                    Path(hit_abi[0]).name, float(np.mean(geom_g.lon_deg))))),
                                bias_c08=0.0,
                                bias_c09=0.0,
                                bias_c10=0.0,
                                n_obs=int(np.sum(m_own)),
                            )
            # Synchronize global mean ABI bias across all ranks!
            b_vec = np.zeros((4,), dtype=np.float64)
            if abi_obs_loc is not None and abi_obs_loc.n_obs > 0:
                b_vec[:3] = calibrate_abi(abi_obs_loc, t_loc, qv, p_loc)
                b_vec[3] = float(abi_obs_loc.n_obs)
            b_glob = comm.allreduce_sum_f64(b_vec)
            if abi_obs_loc is not None and b_glob[3] > 0:
                abi_obs_loc.bias_c08 = float(b_glob[0] / b_glob[3])
                abi_obs_loc.bias_c09 = float(b_glob[1] / b_glob[3])
                abi_obs_loc.bias_c10 = float(b_glob[2] / b_glob[3])

        # Partition every slot to strictly owned cells, then FREE all global obs & global geom GPU memory!
        obs_s1_loc: Dict[int, Dict[str, Any]] = {}
        obs_s2_loc: Dict[int, Dict[str, Any]] = {}
        for i, m in enumerate(slot_mins):
            s_idx = slot_steps[i]
            raw_s1 = {
                "z": None, "vr": vr_slots_g[i], "rh": None, "glm": None,
                "sfc": aux_g["sfc_slots"][i] if float(s1_cfg["weights"].get("w_dense_sfc", 0.0)) > 0.0 else None,
                "upper": aux_g["upper_s1"][i],
                "abi": None,
            }
            raw_s2 = {
                "z": z_slots_g[i], "vr": vr_slots_g[i], "rh": rh_slots_g[i],
                "glm": aux_g["glm_slots"][i] if bool(o_cfg.get("goes_glm_lightning", True)) else None,
                "sfc": aux_g["sfc_slots"][i],
                "upper": aux_g["upper_s2"][i],
                "abi": None,
            }
            p_s1 = partition_obs_slot_for_rank(raw_s1, g2l, n_own)
            p_s2 = partition_obs_slot_for_rank(raw_s2, g2l, n_own)
            if m == win_min:
                p_s1["abi"] = abi_obs_loc
                p_s2["abi"] = abi_obs_loc
            obs_s1_loc[s_idx] = p_s1
            obs_s2_loc[s_idx] = p_s2

        del geom_g, tree_g, z_slots_g, vr_slots_g, rh_slots_g, aux_g
        cp.get_default_memory_pool().free_all_blocks()
        stage_times["obs_load_s"] = round(time.perf_counter() - t_obs0, 2)

        # 3. STAGE 1: SYNOPTIC INNER-PHYSICS 4D-VAR
        sum_s1 = None
        endpoint_bg = None
        fc_lbc_dir = Path(routing["lbc_dir"]) if (apply_lbcs and routing.get("lbc_dir")) else None
        sfc_bg_inner_s1: Dict[int, Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]] = {}
        from .true_spread import true_spread_pair

        parts1, parts2 = true_spread_pair(s1_cfg, s2_cfg)
        v_kept: Optional[List[np.ndarray]] = None
        run_s1 = bool(s1_cfg.get("enabled", True)) and (not warm_start)
        if run_s1:
            ts1 = time.perf_counter()
            cs1 = s1_cfg["ctrl_sigma"]
            cfg1 = ControlConfig(
                sigma_u=cs1["u"], sigma_v=cs1["v"], sigma_w=cs1["w"],
                sigma_th=cs1["th"], sigma_qv=cs1["qv"],
                sigma_sr=cs1["sr"], sigma_ss=cs1["ss"], sigma_sg=cs1["sg"],
                jb_weight=float(s1_cfg.get("jb_weight", 1.0)),
                true_spread=parts1 is not None,
            )
            xform1 = DistributedInnerPhysicsControlTransform(
                model, local_geom, halo_exch, cfg1,
                large_parts=parts1,
                sigma_tskin=0.0, soil_couple=0.0,
                w_syn_uv=float(s1_cfg["w_syn_uv"]), w_syn_tq=float(s1_cfg["w_syn_tq"]),
                sigma_syn_u=float(s1_cfg["sigma_syn_u"]), sigma_syn_th=float(s1_cfg["sigma_syn_th"]),
                sigma_syn_qv=float(s1_cfg["sigma_syn_qv"]),
                mesh_topology=mesh_topology, dx_storm_cutoff_km=dx_cut_km, dx_storm_width_km=dx_w_km,
                syn_corr_km=float(s1_cfg.get("synoptic_B_scale_km", 240.0)),
                syn_dx_km=float(s1_cfg.get("synoptic_B_dx_km", 25.0)),
                syn_max_nodes=int(s1_cfg.get("syn_max_nodes", 1600)),
                sfc_max_nodes=int(s2_cfg.get("sfc_max_nodes", 1600)),
                focus_bounds_snwe=cfg.get("global_vr", {}).get("focus_bounds_snwe"),
            )
            xform1.block_scale_rel = tuple(float(x) for x in s1_cfg["block_scale_rel"])
            w1 = s1_cfg["weights"]
            _, v_s1, sum_s1, endpoint_bg = run_distributed_r2_lbfgs_window(
                model, xform1, obs_s1_loc, n_steps, comm=comm,
                max_iters=int(s1_cfg["max_iters"]), lbfgs_m=int(s1_cfg["lbfgs_m"]),
                w_z=0.0, w_clear=0.0, w_vr=float(w1["w_vr"]), w_rh=0.0,
                w_upper_uv=float(w1["w_upper_uv"]), w_upper_tq=0.0,
                w_dense_sfc=float(w1.get("w_dense_sfc", 0.0)),
                **({"sigma_t2m": float(o_cfg["sigma_t2m"]), "sigma_uv10": float(o_cfg.get("sigma_uv10", 2.0))}
                   if float(w1.get("w_dense_sfc", 0.0)) > 0.0 else {}),
                use_mo_surface=use_mo_surface,
                sfc_bg_inner_out=sfc_bg_inner_s1 if use_mo_surface else None,
                w_abi_wv=float(w1["w_abi_wv"]), w_glm=0.0,
                max_step_rms=float(s1_cfg["max_step_rms"]),
                init_step_scale=float(s1_cfg.get("init_step_scale", 0.07)),
                obs_norm=norm_s1,
                min_iters_required=int(g_cfg["min_iters_required"]),
                min_cost_drop_pct=float(g_cfg["min_cost_drop_pct"]), gradient_guard=g_cfg.get("gradient_guard"),
                tag=f"{routing['label_prefix']}_mgpu_s1_syn",
                segment_steps=int(m_cfg.get("segment_steps", 0)),
            )
            if apply_lbcs and routing.get("lbc_dir") and bool(s1_cfg.get("debiased_lbc", True)):
                syn_parts = comm.gather_obj(xform1.synoptic_increment(v_s1), dst=0)
                if rank == 0:
                    whole = {
                        k: np.empty((n, width), dtype=np.float32)
                        for k, n, width in (
                            ("u_edge", model.nz, n_global_edges),
                            ("theta", model.nz, n_global_cells),
                            ("qv", model.nz, n_global_cells),
                        )
                    }
                    for lay_r, part in zip(layouts, syn_parts):
                        whole["u_edge"][:, np.asarray(lay_r.edge_l2g[: lay_r.n_owned_edges])] = part["u_edge"]
                        for k in ("theta", "qv"):
                            whole[k][:, np.asarray(lay_r.cell_l2g[: lay_r.n_owned_cells])] = part[k]
                    fc_lbc_dir = write_corrected_boundaries(
                        Path(routing["lbc_dir"]), Path(run_dir) / "lbc_debiased",
                        whole["u_edge"], whole["theta"], whole["qv"], s1_cfg,
                    )
                    del whole
                del syn_parts
            # the second pass goes on from here with the forecast still as its background (first_pass_control)
            v_kept = first_pass_control(v_s1, xform1, s1_cfg, s2_cfg)
            if v_kept is None:
                x0_syn_pad, _ = xform1.forward(v_s1)
                halo_exch.exchange_full_state_fwd(x0_syn_pad, tag="H_s1_to_s2")
                nC_l, nE_l = model.n_cells, model.n_edges
                model.state0_host["rho"] = cp.asnumpy(x0_syn_pad["rho"][:, :nC_l]).astype(np.float32)
                model.state0_host["rho_theta"] = cp.asnumpy(x0_syn_pad["rho_theta"][:, :nC_l]).astype(np.float32)
                model.state0_host["rho_u"] = cp.asnumpy(x0_syn_pad["rho_u"][:, :nE_l]).astype(np.float32)
                model.state0_host["rho_w"] = cp.asnumpy(x0_syn_pad["rho_w"][:, :nC_l]).astype(np.float32)
                model.state0_host["scalars"] = cp.asnumpy(x0_syn_pad["scalars"][:, :, :nC_l]).astype(np.float32)
                model.tskin0_d = x0_syn_pad["tskin"].copy()
                model.tsoil0_d = x0_syn_pad["tsoil"].copy()
                del x0_syn_pad
            del xform1, v_s1
            stage_times["stage1_synoptic_s"] = round(time.perf_counter() - ts1, 2)
        else:
            stage_times["stage1_synoptic_s"] = 0.0

        cp.get_default_memory_pool().free_all_blocks()
        # 4. STAGE 2: STORM-SCALE INNER-PHYSICS 4D-VAR
        ts2 = time.perf_counter()
        cs2 = s2_cfg["ctrl_sigma"]
        cfg2 = ControlConfig(
            sigma_u=cs2["u"], sigma_v=cs2["v"], sigma_w=cs2["w"],
            sigma_th=cs2["th"], sigma_qv=cs2["qv"],
            sigma_sr=cs2["sr"], sigma_ss=cs2["ss"], sigma_sg=cs2["sg"],
            jb_weight=float(s2_cfg.get("jb_weight", 1.0)),
            true_spread=parts2 is not None,
        )
        xform2 = DistributedInnerPhysicsControlTransform(
            model, local_geom, halo_exch, cfg2,
            large_parts=parts2,
            sigma_tskin=float(s2_cfg["sigma_tskin"]) if use_mo_surface else 0.0,
            soil_couple=float(s2_cfg["soil_couple"]) if use_mo_surface else 0.0,
            sfc_grid_km=float(s2_cfg["sfc_grid_km"]), sfc_corr_km=float(s2_cfg["sfc_corr_km"]),
            w_syn_uv=float(s2_cfg["w_syn_uv"]), w_syn_tq=float(s2_cfg["w_syn_tq"]),
            sigma_syn_u=float(s2_cfg["sigma_syn_u"]), sigma_syn_th=float(s2_cfg["sigma_syn_th"]),
            sigma_syn_qv=float(s2_cfg["sigma_syn_qv"]),
            mesh_topology=mesh_topology, dx_storm_cutoff_km=dx_cut_km, dx_storm_width_km=dx_w_km,
            syn_corr_km=float(s1_cfg.get("synoptic_B_scale_km", 240.0)),
            syn_dx_km=float(s1_cfg.get("synoptic_B_dx_km", 25.0)),
            syn_max_nodes=int(s1_cfg.get("syn_max_nodes", 1600)),
            sfc_max_nodes=int(s2_cfg.get("sfc_max_nodes", 1600)),
            focus_bounds_snwe=cfg.get("global_vr", {}).get("focus_bounds_snwe"),
        )
        bs2 = [float(x) for x in s2_cfg["block_scale_rel"]]
        if not use_mo_surface and len(bs2) >= 13:
            bs2[12] = 0.0
        xform2.block_scale_rel = tuple(bs2)
        w2 = s2_cfg["weights"]
        endpoint_opt, v_s2, sum_s2, ep_bg_s2 = run_distributed_r2_lbfgs_window(
            model, xform2, obs_s2_loc, n_steps, comm=comm,
            max_iters=int(s2_cfg["max_iters"]), lbfgs_m=int(s2_cfg["lbfgs_m"]),
            w_z=float(w2["w_z"]), w_clear=float(w2["w_clear"]), w_vr=float(w2["w_vr"]), w_rh=float(w2["w_rh"]),
            w_upper_uv=float(w2["w_upper_uv"]), w_upper_tq=0.0, w_dense_sfc=float(w2["w_dense_sfc"]),
            sigma_t2m=float(o_cfg["sigma_t2m"]), sigma_uv10=float(o_cfg.get("sigma_uv10", 2.0)),
            use_mo_surface=use_mo_surface,
            sfc_bg_inner_ref=sfc_bg_inner_s1 if sfc_bg_inner_s1 else None,
            w_abi_wv=float(w2["w_abi_wv"]), w_glm=float(w2["w_glm"]),
            pos_z_mult=float(w2["pos_z_mult"]), neg_z_mult=float(w2["neg_z_mult"]),
            max_step_rms=float(s2_cfg["max_step_rms"]),
            init_step_scale=float(s2_cfg.get("init_step_scale", 0.07)),
            obs_norm=norm_f,
            max_clear_to_z_ratio=float(g_cfg["max_clear_to_z_ratio"]),
            min_iters_required=int(g_cfg["min_iters_required"]),
            min_cost_drop_pct=float(g_cfg["min_cost_drop_pct"]), gradient_guard=g_cfg.get("gradient_guard"),
            relinearize_at_iter=int(s2_cfg.get("relinearize_at_iter", 0)),
            v_start=start_vector(v_kept, xform2),
            tag=f"{routing['label_prefix']}_mgpu_s2_storm",
                segment_steps=int(m_cfg.get("segment_steps", 0)),
        )
        if endpoint_bg is None:
            endpoint_bg = ep_bg_s2
        stage_times["stage2_storm_s"] = round(time.perf_counter() - ts2, 2)

        # 5. Diagnose surface 2m/10m on owned cells + gather full global state onto rank 0!
        t_wr0 = time.perf_counter()
        diag_opt_loc = diag_bg_loc = None
        if update_surface_diags:
            t2o, q2o, u10o, v10o, _ = model.diagnose_surface_2m10m(endpoint_opt)
            t2b, q2b, u10b, v10b, _ = model.diagnose_surface_2m10m(endpoint_bg)
            diag_opt_loc = {
                "t2m": cp.asnumpy(t2o[:n_own]).astype(np.float32),
                "q2m": cp.asnumpy(q2o[:n_own]).astype(np.float32),
                "u10": cp.asnumpy(u10o[:n_own]).astype(np.float32),
                "v10": cp.asnumpy(v10o[:n_own]).astype(np.float32),
            }
            diag_bg_loc = {
                "t2m": cp.asnumpy(t2b[:n_own]).astype(np.float32),
                "q2m": cp.asnumpy(q2b[:n_own]).astype(np.float32),
                "u10": cp.asnumpy(u10b[:n_own]).astype(np.float32),
                "v10": cp.asnumpy(v10b[:n_own]).astype(np.float32),
            }

        ep_opt_g = gather_owned_state_to_rank0(endpoint_opt, layout, layouts, n_global_cells, n_global_edges, comm)
        ep_bg_g = gather_owned_state_to_rank0(endpoint_bg, layout, layouts, n_global_cells, n_global_edges, comm)
        all_diag_opt = comm.gather_obj(diag_opt_loc, dst=0) if update_surface_diags else None
        all_diag_bg = comm.gather_obj(diag_bg_loc, dst=0) if update_surface_diags else None

        # Gather per-rank telemetry
        rank_tel = {
            "rank": rank,
            "gpu_id": int(gpu_id),
            "n_owned_cells": int(layout.n_owned_cells),
            "n_local_cells": int(layout.n_local_cells),
            "n_owned_edges": int(layout.n_owned_edges),
            "n_local_edges": int(layout.n_local_edges),
            "peak_pool_gib": round(float(model.prof.get("peak_pool_gib", 0.0)), 3),
            "peak_gpu_used_gib": round(float(model.prof.get("peak_gpu_used_gib", 0.0)), 3),
            "wengert_hits": int(model.metrics.get("wengert_hits", 0)),
            "host_snap_spills": int(model.metrics.get("host_snap_spills", 0)),
            "halo_fwd_rounds": int(halo_exch.fwd_rounds),
            "halo_ad_rounds": int(halo_exch.ad_rounds),
            "halo_fwd_s": round(float(halo_exch.fwd_halo_s), 3),
            "halo_ad_s": round(float(halo_exch.ad_halo_s), 3),
            "comm_wall_s": round(float(comm.comm_wall_s), 3),
        }
        all_tel = comm.gather_obj(rank_tel, dst=0)

        diff_phys = list(model.inner_window_differentiated_physics)
        omit_phys = list(model.inner_window_omitted_physics)
        ptx_verif = dict(model.ptx_verification)
        mrms_opened = _mrms_tracker.mrms_files_analysis()
        added_graupel = getattr(model, "graupel_closure", None)
        model.close()
        roughness_from = model.roughness_from          # the receipt is written after the model is gone
        del model, xform2, endpoint_opt, endpoint_bg, v_s2
        cp.get_default_memory_pool().free_all_blocks()

        if rank == 0:
            diag_opt_g = diag_bg_g = None
            if update_surface_diags and all_diag_opt and all_diag_bg:
                diag_opt_g = {k: np.empty((n_global_cells,), dtype=np.float32) for k in ("t2m", "q2m", "u10", "v10")}
                diag_bg_g = {k: np.empty((n_global_cells,), dtype=np.float32) for k in ("t2m", "q2m", "u10", "v10")}
                for r, (do, db) in enumerate(zip(all_diag_opt, all_diag_bg)):
                    c_ids = np.asarray(layouts[r].cell_l2g[: layouts[r].n_owned_cells], dtype=np.int64)
                    for k in ("t2m", "q2m", "u10", "v10"):
                        diag_opt_g[k][c_ids] = do[k]
                        diag_bg_g[k][c_ids] = db[k]

            out_an = Path(run_dir) / f"an_{t0_dt.strftime('%H%M')}.nc"
            wb_stats = write_global_incremental_analysis_nc(
                ep_opt_g, ep_bg_g, init_nc, h_end, out_an,
                t0_dt.strftime("%Y-%m-%d_%H:%M:%S"),
                grid_nc=grid_nc,
                write_mode=write_mode,
                use_mo_surface=use_mo_surface,
                diag_opt_g=diag_opt_g,
                diag_bg_g=diag_bg_g,
                update_diagnostics=update_surface_diags,
                apply_lbcs=apply_lbcs,
                bg_beg_nc=h_beg,
                graupel_closure=added_graupel,
                rules=storm_rules(o_cfg),
            )
            # Seam continuity audit on global theta increment & qr
            with nc.Dataset(str(init_nc), "r") as di:
                coe_0b = np.asarray(di["cellsOnEdge"][:], dtype=np.int64) - 1
            th_inc = (ep_opt_g["rho_theta"] / np.maximum(1e-5, ep_opt_g["rho"])) - (
                ep_bg_g["rho_theta"] / np.maximum(1e-5, ep_bg_g["rho"])
            )
            seam_audit = {
                "theta_m_inc_k10": audit_partition_seams(th_inc[10], layouts, coe_0b),
                "qr_k10": audit_partition_seams(ep_opt_g["scalars"][2, 10], layouts, coe_0b),
            }
            stage_times["write_analysis_s"] = round(time.perf_counter() - t_wr0, 2)

            for line in notes:
                print(f"[4dvar] note: {line}", flush=True)
            da_out = {
                "background": routing["background"],
                "lbc_source": routing["lbc_source"],
                "mesh_topology": mesh_topology,
                "apply_lbcs": bool(apply_lbcs),
                "distributed_domain_split": True,
                "n_gpus": int(comm.n_ranks),
                "gpu_ids": [int(t["gpu_id"]) for t in all_tel],
                "warm_start": bool(warm_start),
                "dt_s": dt_s,
                "n_steps": n_steps,
                "n_acoustic_sub_steps": n_sub,
                "smooth_switches": bool(m_cfg["smooth_switches"]),
                "write_mode": write_mode,
                "update_surface_diagnostics": update_surface_diags,
                "inner_window_differentiated_physics": diff_phys,
                "inner_window_omitted_physics": omit_phys,
                "roughness_length_from": roughness_from,
                "ptx_verification": ptx_verif,
                "wengert_hits": sum(int(t["wengert_hits"]) for t in all_tel),
                "host_snap_spills": sum(int(t["host_snap_spills"]) for t in all_tel),
                "per_rank_telemetry": all_tel,
                "seam_audit": seam_audit,
                "stage_times_s": stage_times,
                "da_total_wall_s": round(time.perf_counter() - t_wall0, 2),
                "stage1_summary": sum_s1,
                "stage2_summary": sum_s2,
                "true_spread": {"stage1_synoptic": parts1, "stage2_storm": parts2},
                "incremental_writeback_stats": wb_stats,
                "mrms_files_opened": mrms_opened,
                "surface_stations": station_set,
                "notes": notes,
                "echo_reports": echo_reports,
                "out_an_nc": str(out_an),
                "lbc_dir": str(fc_lbc_dir) if fc_lbc_dir is not None else None,
            }
            (Path(run_dir) / "da_receipt.json").write_text(json.dumps(da_out, indent=2) + "\n", encoding="utf-8")
    except Exception:
        failed = True
        report_rank_failure(str(Path(run_dir) / "rank-failures"), rank)
        comm.signal_abort()
        raise
    finally:
        comm.close(drain=not failed)


def run_distributed_phase_da(
    *,
    routing: Dict[str, Any],
    obs_win_dir: Path,
    aux_obs_root: Optional[Path],
    gpu_ids: Sequence[int],
    cfg: Dict[str, Any],
    run_dir: Path,
    warm_start: bool = False,
    max_vram_gib: Optional[float] = None,
) -> Dict[str, Any]:
    """Driver entry point (rank 0): partitions mesh, launches P GPU workers, monitors per-card VRAM, returns receipt.
    The window runs at a step the mesh admits, and again at a shorter one when it is unstable (window_steps)."""
    gpu_list = [int(g) for g in gpu_ids]
    n_ranks = len(gpu_list)
    if n_ranks < 2:
        raise ValueError(f"run_distributed_phase_da requires >= 2 GPUs, got {gpu_list}")

    from .runner import check_window_host_memory, program_of_this_run

    program = program_of_this_run()                       # before the run: the files may be changed while it works
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    part_info = partition_mpas_mesh_for_da(routing["grid_nc"], routing["init_nc"], n_ranks, ring_depth=3)
    part_wall = time.perf_counter() - t0

    # Size peer buffer generously for worst-case 8-scalar x 64-level x max_halo_cells FP32 packet
    max_halo_c = max(int(l.n_local_cells - l.n_owned_cells) for l in part_info["layouts"])
    max_halo_e = max(int(l.n_local_edges - l.n_owned_edges) for l in part_info["layouts"])
    max_peer_bytes = max(32 * 1024 * 1024, 10 * 64 * max(max_halo_c, max_halo_e) * 4)

    from woof_rda.ranks import RankFailure, run_ranks

    step_plan = plan_window_steps(cfg["model"], routing["init_nc"])
    reports = run_dir / "rank-failures"
    with nc.Dataset(str(routing["init_nc"])) as ds:
        n_levels = len(ds.dimensions["nVertLevels"])

    def _analyse(step_s: float) -> Dict[str, Any]:
        step_cfg = at_step(cfg, step_s)
        if int(cfg["model"].get("segment_steps", 0)) <= 0:   # with it the window keeps some steps and works out the others again
            check_window_host_memory(sum(int(l.n_local_cells) for l in part_info["layouts"]), n_levels, step_s, cfg["model"],
                                     sum(int(l.n_local_edges) for l in part_info["layouts"]))
        shutil.rmtree(reports, ignore_errors=True)   # an earlier step's reports would stop this one
        shm_dir = Path("/dev/shm") / f"woof_mgpu_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        part_pkl = shm_dir / "part_info.pkl"
        comm_spec = init_shm_comm_dir(
            shm_dir, n_ranks, part_info["peers_by_rank"], max_peer_bytes=max_peer_bytes
        )
        part_pkl.write_bytes(pickle.dumps(part_info, protocol=pickle.HIGHEST_PROTOCOL))

        mon = NvidiaSmiMultiMonitor(gpu_list, interval_s=0.5)
        mon.start()
        ctx = mp.get_context("spawn")
        procs: List[mp.Process] = [
            ctx.Process(
                target=_phase_da_worker_main,
                args=(
                    r, gid, comm_spec, str(part_pkl), routing,
                    str(obs_win_dir), str(aux_obs_root) if aux_obs_root is not None else None,
                    step_cfg, str(run_dir), bool(warm_start), max_vram_gib,
                ),
            )
            for r, gid in enumerate(gpu_list)
        ]
        try:
            # every rank is waited on at once; one that fails stops the others (woof_rda.ranks)
            run_ranks(procs, report_dir=str(reports), abort=lambda: abort_shm_comm_dir(shm_dir),
                      label="WOOF-RDA multi-card 4D-Var")
        except RankFailure as exc:
            if str(exc.reports.get(exc.first_rank, {}).get("error", "")).startswith("FloatingPointError"):
                raise WindowUnstableError(str(exc)) from exc
            raise
        finally:
            vram = mon.stop()
            shutil.rmtree(shm_dir, ignore_errors=True)
        return vram

    vram_report, unstable_steps = run_stepping_down(step_plan.steps, _analyse)

    rec_path = run_dir / "da_receipt.json"
    da_rec = json.loads(rec_path.read_text(encoding="utf-8"))
    da_rec["program"] = program
    da_rec["partition_wall_s"] = round(part_wall, 3)
    da_rec["recipe_dt_s"] = step_plan.wanted_s
    da_rec["mesh_dt_limit_s"] = round(step_plan.limit_s, 3)
    da_rec["unstable_steps_s"] = unstable_steps
    da_rec["nvidia_smi_multi_vram"] = vram_report
    da_rec["coordinator_wall_s"] = round(time.perf_counter() - t0, 2)
    rec_path.write_text(json.dumps(da_rec, indent=2) + "\n", encoding="utf-8")
    return da_rec
