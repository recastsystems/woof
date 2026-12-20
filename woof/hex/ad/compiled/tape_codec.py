# SPDX-License-Identifier: Apache-2.0
"""GPU block codecs for opt-in compressed StepTape snapshots (NVRTC via CuPy, no external compiler).

Compresses saved forward trajectory buffers on the GPU before storing them in StepTape VRAM or
spilled pinned host memory, and decompresses them back on the GPU right before each reverse
callback runs. Forward integration and adjoint/cotangent arithmetic remain untouched.

Supported modes (via ``HEX_AD_TAPE_COMPRESSION`` or ``StepTape(compression=...)``):
  - ``"none"`` (default): raw lossless byte copy, bit-for-bit identical to stock StepTape.
  - ``"fp16_scaled"``: per-block (B=256) absmax-scaled IEEE binary16 + FP32 scale (~1.98x vs FP32, ~3.97x vs FP64).
  - ``"int8_block"``: per-block (B=256) affine [min, max] quantized int8 + FP32 midpoint/scale (~3.88x vs FP32, ~7.76x vs FP64).
"""
from __future__ import annotations

import os
import threading
from typing import Any

import cupy as cp
import numpy as np

BLOCK_SIZE = 256
VALID_MODES = ("none", "fp16_scaled", "int8_block")

_MOD_LOCK = threading.Lock()
_MOD_CACHE: dict[int, tuple[cp.RawModule, dict[str, Any]]] = {}

_CUDA_SRC = r"""
extern "C" {

__device__ __forceinline__ unsigned short f32_to_f16_rn(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

// ---------------- FP16_SCALED (B = 256, packed [uint16 payload | pad4 | float32 scales]) ----------------
__global__ void pack_f32_to_fp16_scaled(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long scale_byte_off)
{
    __shared__ float s_abs[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long blk = (long long)blockIdx.x;
    const long long idx = blk * 256LL + tid;

    const float* x = (const float*)src_ptr;
    unsigned short* h_out = (unsigned short*)dst_ptr;
    float* scales = (float*)((unsigned char*)dst_ptr + scale_byte_off);

    bool valid = (idx < n);
    float v = valid ? x[idx] : 0.0f;
    float av = (valid && isfinite(v)) ? fabsf(v) : 0.0f;

    av = warp_max(av);
    if (lane == 0) s_abs[warp] = av;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_abs[lane] : 0.0f;
        w = warp_max(w);
        if (lane == 0) s_abs[0] = w;
    }
    __syncthreads();

    float amax = s_abs[0];
    float sc = (amax > 1.0e-30f) ? (amax * (1.0f / 32768.0f)) : ((amax > 0.0f) ? amax : 0.0f);
    if (tid == 0) scales[blk] = sc;
    if (valid) {
        if (!isfinite(v)) {
            h_out[idx] = f32_to_f16_rn(v);
        } else if (sc > 0.0f) {
            h_out[idx] = f32_to_f16_rn(v / sc);
        } else {
            h_out[idx] = 0u;
        }
    }
}

__global__ void pack_f64_to_fp16_scaled(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long scale_byte_off)
{
    __shared__ float s_abs[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long blk = (long long)blockIdx.x;
    const long long idx = blk * 256LL + tid;

    const double* x = (const double*)src_ptr;
    unsigned short* h_out = (unsigned short*)dst_ptr;
    float* scales = (float*)((unsigned char*)dst_ptr + scale_byte_off);

    bool valid = (idx < n);
    float v = valid ? (float)x[idx] : 0.0f;
    float av = (valid && isfinite(v)) ? fabsf(v) : 0.0f;

    av = warp_max(av);
    if (lane == 0) s_abs[warp] = av;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_abs[lane] : 0.0f;
        w = warp_max(w);
        if (lane == 0) s_abs[0] = w;
    }
    __syncthreads();

    float amax = s_abs[0];
    float sc = (amax > 1.0e-30f) ? (amax * (1.0f / 32768.0f)) : ((amax > 0.0f) ? amax : 0.0f);
    if (tid == 0) scales[blk] = sc;
    if (valid) {
        if (!isfinite(v)) {
            h_out[idx] = f32_to_f16_rn(v);
        } else if (sc > 0.0f) {
            h_out[idx] = f32_to_f16_rn(v / sc);
        } else {
            h_out[idx] = 0u;
        }
    }
}

__global__ void unpack_fp16_scaled_to_f32(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long scale_byte_off)
{
    const long long idx = (long long)blockIdx.x * 256LL + threadIdx.x;
    if (idx >= n) return;
    const unsigned short* h_in = (const unsigned short*)src_ptr;
    const float* scales = (const float*)((const unsigned char*)src_ptr + scale_byte_off);
    float* out = (float*)dst_ptr;
    float h = f16_to_f32(h_in[idx]);
    float sc = scales[idx >> 8];
    out[idx] = isfinite(h) ? (h * sc) : h;
}

__global__ void unpack_fp16_scaled_to_f64(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long scale_byte_off)
{
    const long long idx = (long long)blockIdx.x * 256LL + threadIdx.x;
    if (idx >= n) return;
    const unsigned short* h_in = (const unsigned short*)src_ptr;
    const float* scales = (const float*)((const unsigned char*)src_ptr + scale_byte_off);
    double* out = (double*)dst_ptr;
    float h = f16_to_f32(h_in[idx]);
    float sc = scales[idx >> 8];
    out[idx] = isfinite(h) ? ((double)h * (double)sc) : (double)h;
}

// ---------------- INT8_BLOCK (B = 256, packed [int8 payload | pad4 | float32 mid[nblk] | float32 scale[nblk]]) ----------------
__global__ void pack_f32_to_int8_block(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long meta_byte_off,
    long long nblk)
{
    __shared__ float s_min[8];
    __shared__ float s_max[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long blk = (long long)blockIdx.x;
    const long long idx = blk * 256LL + tid;

    const float* x = (const float*)src_ptr;
    signed char* q = (signed char*)dst_ptr;
    float* offsets = (float*)((unsigned char*)dst_ptr + meta_byte_off);
    float* scales = offsets + nblk;

    bool valid = (idx < n);
    float v = valid ? x[idx] : 0.0f;
    bool ok = valid && isfinite(v);
    float vmin = ok ? v : 3.402823466e38f;
    float vmax = ok ? v : -3.402823466e38f;

    vmin = warp_min(vmin);
    vmax = warp_max(vmax);
    if (lane == 0) {
        s_min[warp] = vmin;
        s_max[warp] = vmax;
    }
    __syncthreads();
    if (warp == 0) {
        float wn = (lane < 8) ? s_min[lane] : 3.402823466e38f;
        float wx = (lane < 8) ? s_max[lane] : -3.402823466e38f;
        wn = warp_min(wn);
        wx = warp_max(wx);
        if (lane == 0) {
            s_min[0] = wn;
            s_max[0] = wx;
        }
    }
    __syncthreads();

    float mn = s_min[0];
    float mx = s_max[0];
    if (mn > mx) {
        mn = 0.0f;
        mx = 0.0f;
    }
    float mid = 0.5f * mn + 0.5f * mx;
    float half_span = 0.5f * mx - 0.5f * mn;
    float sc = half_span * (1.0f / 127.0f);
    if (!(sc > 1.18e-38f)) sc = 0.0f;
    if (tid == 0) {
        offsets[blk] = mid;
        scales[blk] = sc;
    }
    if (valid) {
        int qi = (sc > 0.0f && isfinite(v)) ? __float2int_rn((v - mid) / sc) : 0;
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        q[idx] = (signed char)qi;
    }
}

__global__ void pack_f64_to_int8_block(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long meta_byte_off,
    long long nblk)
{
    __shared__ float s_min[8];
    __shared__ float s_max[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long blk = (long long)blockIdx.x;
    const long long idx = blk * 256LL + tid;

    const double* x = (const double*)src_ptr;
    signed char* q = (signed char*)dst_ptr;
    float* offsets = (float*)((unsigned char*)dst_ptr + meta_byte_off);
    float* scales = offsets + nblk;

    bool valid = (idx < n);
    float v = valid ? (float)x[idx] : 0.0f;
    bool ok = valid && isfinite(v);
    float vmin = ok ? v : 3.402823466e38f;
    float vmax = ok ? v : -3.402823466e38f;

    vmin = warp_min(vmin);
    vmax = warp_max(vmax);
    if (lane == 0) {
        s_min[warp] = vmin;
        s_max[warp] = vmax;
    }
    __syncthreads();
    if (warp == 0) {
        float wn = (lane < 8) ? s_min[lane] : 3.402823466e38f;
        float wx = (lane < 8) ? s_max[lane] : -3.402823466e38f;
        wn = warp_min(wn);
        wx = warp_max(wx);
        if (lane == 0) {
            s_min[0] = wn;
            s_max[0] = wx;
        }
    }
    __syncthreads();

    float mn = s_min[0];
    float mx = s_max[0];
    if (mn > mx) {
        mn = 0.0f;
        mx = 0.0f;
    }
    float mid = 0.5f * mn + 0.5f * mx;
    float half_span = 0.5f * mx - 0.5f * mn;
    float sc = half_span * (1.0f / 127.0f);
    if (!(sc > 1.18e-38f)) sc = 0.0f;
    if (tid == 0) {
        offsets[blk] = mid;
        scales[blk] = sc;
    }
    if (valid) {
        int qi = (sc > 0.0f && isfinite(v)) ? __float2int_rn((v - mid) / sc) : 0;
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        q[idx] = (signed char)qi;
    }
}

__global__ void unpack_int8_block_to_f32(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long meta_byte_off,
    long long nblk)
{
    const long long idx = (long long)blockIdx.x * 256LL + threadIdx.x;
    if (idx >= n) return;
    const signed char* q = (const signed char*)src_ptr;
    const float* offsets = (const float*)((const unsigned char*)src_ptr + meta_byte_off);
    const float* scales = offsets + nblk;
    float* out = (float*)dst_ptr;
    const long long blk = idx >> 8;
    out[idx] = offsets[blk] + (float)q[idx] * scales[blk];
}

__global__ void unpack_int8_block_to_f64(
    unsigned long long src_ptr,
    unsigned long long dst_ptr,
    long long n,
    long long meta_byte_off,
    long long nblk)
{
    const long long idx = (long long)blockIdx.x * 256LL + threadIdx.x;
    if (idx >= n) return;
    const signed char* q = (const signed char*)src_ptr;
    const float* offsets = (const float*)((const unsigned char*)src_ptr + meta_byte_off);
    const float* scales = offsets + nblk;
    double* out = (double*)dst_ptr;
    const long long blk = idx >> 8;
    out[idx] = (double)offsets[blk] + (double)q[idx] * (double)scales[blk];
}

}
"""

_KERNEL_NAMES = (
    "pack_f32_to_fp16_scaled",
    "pack_f64_to_fp16_scaled",
    "unpack_fp16_scaled_to_f32",
    "unpack_fp16_scaled_to_f64",
    "pack_f32_to_int8_block",
    "pack_f64_to_int8_block",
    "unpack_int8_block_to_f32",
    "unpack_int8_block_to_f64",
)


def normalize_mode(mode: str | None = None) -> str:
    """Resolve and validate the StepTape compression mode."""
    raw = os.environ.get("HEX_AD_TAPE_COMPRESSION", "") if mode is None else str(mode)
    norm = raw.strip().lower() or "none"
    if norm not in VALID_MODES:
        raise ValueError(
            f"Unsupported HEX_AD_TAPE_COMPRESSION={raw!r}; expected one of {', '.join(VALID_MODES)}"
        )
    return norm


def packed_layout(mode: str, n_elems: int) -> tuple[int, int, int]:
    """Return ``(total_nbytes, meta_byte_off, nblk)`` for ``mode`` and ``n_elems``."""
    n = int(n_elems)
    if n <= 0:
        raise ValueError(f"packed_layout: n_elems must be positive, got {n}")
    nblk = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    if mode == "fp16_scaled":
        meta_off = ((n * 2 + 3) // 4) * 4
        return meta_off + nblk * 4, meta_off, nblk
    if mode == "int8_block":
        meta_off = ((n + 3) // 4) * 4
        return meta_off + nblk * 8, meta_off, nblk
    raise ValueError(f"packed_layout: unsupported compressed mode {mode!r}")


def _kernels_for_device() -> dict[str, Any]:
    dev_id = int(cp.cuda.Device().id)
    entry = _MOD_CACHE.get(dev_id)
    if entry is not None:
        return entry[1]
    with _MOD_LOCK:
        entry = _MOD_CACHE.get(dev_id)
        if entry is not None:
            return entry[1]
        mod = cp.RawModule(code=_CUDA_SRC, backend="nvrtc")
        fns = {name: mod.get_function(name) for name in _KERNEL_NAMES}
        _MOD_CACHE[dev_id] = (mod, fns)
        return fns


def release_module_state() -> None:
    """Clear per-device compiled codec modules so nothing outlives the engine."""
    with _MOD_LOCK:
        _MOD_CACHE.clear()


def pack_device_ptr(mode: str, src_ptr: int, dst_ptr: int, n_elems: int, elem_dtype: str) -> None:
    """Compress ``n_elems`` floats from ``src_ptr`` into packed buffer ``dst_ptr`` on the current stream."""
    _, meta_off, nblk = packed_layout(mode, n_elems)
    fns = _kernels_for_device()
    if mode == "fp16_scaled":
        k = fns["pack_f64_to_fp16_scaled" if elem_dtype == "f64" else "pack_f32_to_fp16_scaled"]
        k((nblk,), (BLOCK_SIZE,), (np.uint64(src_ptr), np.uint64(dst_ptr), np.int64(n_elems), np.int64(meta_off)))
    elif mode == "int8_block":
        k = fns["pack_f64_to_int8_block" if elem_dtype == "f64" else "pack_f32_to_int8_block"]
        k(
            (nblk,),
            (BLOCK_SIZE,),
            (np.uint64(src_ptr), np.uint64(dst_ptr), np.int64(n_elems), np.int64(meta_off), np.int64(nblk)),
        )
    else:
        raise ValueError(f"pack_device_ptr: unsupported mode {mode!r}")


def unpack_device_ptr(mode: str, src_ptr: int, dst_ptr: int, n_elems: int, elem_dtype: str) -> None:
    """Decompress packed buffer ``src_ptr`` back into ``n_elems`` floats at ``dst_ptr`` on the current stream."""
    _, meta_off, nblk = packed_layout(mode, n_elems)
    fns = _kernels_for_device()
    if mode == "fp16_scaled":
        k = fns["unpack_fp16_scaled_to_f64" if elem_dtype == "f64" else "unpack_fp16_scaled_to_f32"]
        k((nblk,), (BLOCK_SIZE,), (np.uint64(src_ptr), np.uint64(dst_ptr), np.int64(n_elems), np.int64(meta_off)))
    elif mode == "int8_block":
        k = fns["unpack_int8_block_to_f64" if elem_dtype == "f64" else "unpack_int8_block_to_f32"]
        k(
            (nblk,),
            (BLOCK_SIZE,),
            (np.uint64(src_ptr), np.uint64(dst_ptr), np.int64(n_elems), np.int64(meta_off), np.int64(nblk)),
        )
    else:
        raise ValueError(f"unpack_device_ptr: unsupported mode {mode!r}")
