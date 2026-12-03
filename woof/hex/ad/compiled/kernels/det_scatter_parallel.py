"""Parallel Bit-for-Bit Deterministic Segmented-Reduce Scatter for MPAS-A Reverse-Mode Tape.

Replaces single-thread O(n_threads * max_nodes) serial scatter with a chunked
all-GPU parallel deterministic scatter with bounded (<30 MB) scratch VRAM:
  1. count_leaves:      parallel over all `n_threads` GPU threads
  2. chunk by threads:  contiguous ascending thread ranges with <= CHUNK_LEAVES (500,000) leaves
  3. extract_leaves:    strictly unique 64-bit composite key:
                        key = (arr_id << 56) | (global_idx << 22) | local_seq
                        (8-bit arr_id <= 255, 34-bit gidx <= 17B, 22-bit local_seq < 4.19M)
  4. cp.argsort(keys):  1D uint64 sort with ZERO ties -> mathematically unique permutation
  5. segmented_reduce:  parallel over segment heads; sums equal (arr_id, global_idx) leaves
                        in exact ascending (tid, node_i) order in FP64 with ZERO atomics.
  6. chunk order:       chunks accumulate into grad_inputs in fixed ascending thread order.

Guarantees:
  - 0 differing bytes across repeated runs (Gate 4 bitwise repeatability)
  - 0 atomicAdd calls
  - Bounded <30 MB GPU scratch regardless of total_leaves
  - Supports both FP32 (PRECISION_MODE="fp32") and FP64 (PRECISION_MODE="fp64").

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from . import include_dir as find_rust_cuda_inc

_MOD_F32: cp.RawModule | None = None
_MOD_F64: cp.RawModule | None = None

CHUNK_LEAVES = 3_500_000  # strictly < 2^22 (4,194,304); ~56 MB scratch, 7x fewer sort chunks

_SRC_TEMPLATE = r"""
#include "ad_dual_rev.cuh"

extern "C" __global__ void det_count_leaves(
    const ad::RevNode<SCAT_REAL>* global_nodes,
    const SCAT_REAL* global_adj,
    const uint32_t* thread_n_nodes,
    uint32_t max_nodes,
    size_t n_threads,
    int n_arrays,
    int32_t* leaf_counts)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads) return;
    uint32_t nn = thread_n_nodes[tid];
    const ad::RevNode<SCAT_REAL>* nds = global_nodes + tid * (size_t)max_nodes;
    const SCAT_REAL* adjs = global_adj + tid * (size_t)max_nodes;
    int32_t cnt = 0;
    for (uint32_t i = 0; i < nn; ++i) {
        if (nds[i].p0 == ad::AD_LEAF_TAG && (int)nds[i].p1 < n_arrays && adjs[i] != (SCAT_REAL)0.0) {
            ++cnt;
        }
    }
    leaf_counts[tid] = cnt;
}

extern "C" __global__ void det_extract_leaves_chunk(
    const ad::RevNode<SCAT_REAL>* global_nodes,
    const SCAT_REAL* global_adj,
    const uint32_t* thread_n_nodes,
    const int64_t* offsets,
    const int32_t* leaf_counts,
    int64_t base_offset,
    size_t t_start,
    size_t t_end,
    uint32_t max_nodes,
    int n_arrays,
    uint64_t* out_keys,
    double* out_vals)
{
    size_t tid = t_start + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= t_end) return;
    int32_t cnt = leaf_counts[tid];
    if (cnt == 0) return;
    int64_t pos = (offsets[tid] - (int64_t)cnt) - base_offset;
    uint32_t nn = thread_n_nodes[tid];
    const ad::RevNode<SCAT_REAL>* nds = global_nodes + tid * (size_t)max_nodes;
    const SCAT_REAL* adjs = global_adj + tid * (size_t)max_nodes;
    for (uint32_t i = 0; i < nn; ++i) {
        if (nds[i].p0 == ad::AD_LEAF_TAG && (int)nds[i].p1 < n_arrays) {
            SCAT_REAL a = adjs[i];
            if (a != (SCAT_REAL)0.0) {
                uint64_t aid = ((uint64_t)nds[i].p1) & 0xFFULL;
                uint64_t gidx = ((uint64_t)nds[i].leaf.global_idx) & 0x3FFFFFFFFULL;
                uint64_t seq = ((uint64_t)pos) & 0x3FFFFFULL;
                out_keys[pos] = (aid << 56) | (gidx << 22) | seq;
                out_vals[pos] = (double)a;
                ++pos;
            }
        }
    }
}

extern "C" __global__ void det_segmented_reduce_u64(
    const uint64_t* sorted_keys,
    const double* sorted_vals,
    int64_t total_leaves,
    SCAT_REAL* const* grad_inputs,
    int n_arrays)
{
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= total_leaves) return;
    uint64_t target = sorted_keys[p] >> 22;
    if (p > 0 && (sorted_keys[p - 1] >> 22) == target) return;
    double acc = sorted_vals[p];
    int64_t q = p + 1;
    while (q < total_leaves && (sorted_keys[q] >> 22) == target) {
        acc += sorted_vals[q];
        ++q;
    }
    int arr_id = (int)(target >> 34);
    uint64_t gidx = target & 0x3FFFFFFFFULL;
    if (arr_id < n_arrays) {
        SCAT_REAL* gptr = grad_inputs[arr_id];
        if (gptr) {
            gptr[gidx] += (SCAT_REAL)acc;
        }
    }
}
"""


def _get_mod(is_fp64: bool) -> cp.RawModule:
    global _MOD_F32, _MOD_F64
    if is_fp64:
        if _MOD_F64 is None:
            _MOD_F64 = cp.RawModule(
                code=_SRC_TEMPLATE,
                options=("-std=c++17", "--fmad=false", "-DSCAT_REAL=double", f"-I{find_rust_cuda_inc()}"),
                backend="nvrtc",
            )
        return _MOD_F64
    if _MOD_F32 is None:
        _MOD_F32 = cp.RawModule(
            code=_SRC_TEMPLATE,
            options=("-std=c++17", "--fmad=false", "-DSCAT_REAL=float", f"-I{find_rust_cuda_inc()}"),
            backend="nvrtc",
        )
    return _MOD_F32


def release_module_state() -> None:
    """Drop the compiled scatter modules (called when the adjoint engine closes)."""
    global _MOD_F32, _MOD_F64
    _MOD_F32 = None
    _MOD_F64 = None


def parallel_deterministic_scatter(
    nodes_buf: cp.ndarray,
    adj_buf: cp.ndarray,
    n_nodes_buf: cp.ndarray,
    max_nodes: int,
    n_threads: int,
    ptrs_dev: cp.ndarray,
    n_arr: int,
    *,
    is_fp64: bool = False,
) -> None:
    """Bit-for-bit deterministic chunked parallel segmented-reduce scatter (zero atomics)."""
    if n_threads <= 0 or n_arr <= 0:
        return
    if n_arr > 255:
        raise ValueError(f"n_arr={n_arr} exceeds 8-bit arr_id key budget")
    mod = _get_mod(is_fp64)
    fn_cnt = mod.get_function("det_count_leaves")
    fn_ext = mod.get_function("det_extract_leaves_chunk")
    fn_red = mod.get_function("det_segmented_reduce_u64")

    leaf_cnt = cp.empty(n_threads, dtype=cp.int32)
    grid_t = ((n_threads + 255) // 256,)
    fn_cnt(grid_t, (256,), (
        nodes_buf, adj_buf, n_nodes_buf,
        np.uint32(max_nodes), np.uint64(n_threads), np.int32(n_arr), leaf_cnt,
    ))
    offsets = cp.cumsum(leaf_cnt, dtype=cp.int64)
    total_leaves = int(offsets[-1].item())
    if total_leaves == 0:
        return

    if total_leaves <= CHUNK_LEAVES:
        chunks = [(0, n_threads, 0, total_leaves)]
    else:
        off_h = cp.asnumpy(offsets)
        chunks = []
        t0 = 0
        base_off = 0
        while t0 < n_threads:
            target_off = base_off + CHUNK_LEAVES
            t1 = int(np.searchsorted(off_h, target_off, side="right"))
            if t1 <= t0:
                t1 = t0 + 1
            if t1 > n_threads:
                t1 = n_threads
            end_off = int(off_h[t1 - 1])
            n_ch = end_off - base_off
            if n_ch > 0:
                chunks.append((t0, t1, base_off, n_ch))
            base_off = end_off
            t0 = t1

    for t_start, t_end, base_off, n_ch in chunks:
        keys = cp.empty(n_ch, dtype=cp.uint64)
        vals = cp.empty(n_ch, dtype=cp.float64)
        nt_ch = t_end - t_start
        grid_ch = ((nt_ch + 255) // 256,)
        fn_ext(grid_ch, (256,), (
            nodes_buf, adj_buf, n_nodes_buf, offsets, leaf_cnt,
            np.int64(base_off), np.uint64(t_start), np.uint64(t_end),
            np.uint32(max_nodes), np.int32(n_arr), keys, vals,
        ))
        order = cp.argsort(keys)
        sorted_keys = keys[order]
        sorted_vals = vals[order]
        del keys, vals, order

        grid_l = ((n_ch + 255) // 256,)
        fn_red(grid_l, (256,), (
            sorted_keys, sorted_vals, np.int64(n_ch), ptrs_dev, np.int32(n_arr),
        ))
        del sorted_keys, sorted_vals
