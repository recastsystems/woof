# SPDX-License-Identifier: Apache-2.0
"""Pure-FP32 stage-checkpointed generated tangent-linear and adjoint for REAL UNREGULARIZED TEMPO v3.2.5.

Zero hand-written adjoint equations. Zero ``regularized=True`` / ``held_precip=True`` shortcuts.
Zero ``.f64`` PTX instructions (verified via ``nvcc --ptx -arch=sm_120``).

Generated directly from the unmodified engine ``core/kernels/tempo325/*.cuh`` headers (SHA-256 pinned
against ``woof.ad.tempo_gfs.PINS.json``):
- Exact IEEE FP32 primal division ``a.v / b.v`` with hardware ``__frcp_rn`` + SFU FP32 transcendentals
  (``__expf``, ``__logf``, ``__log10f``, ``__exp2f(y * __log2f(x))``) used identically in primal, TL,
  and AD so branch decisions match bitwise across forward, tangent-linear, and adjoint.
- Non-cancelling post-Stage-A/B mixing-ratio state interface (eliminates ``q0 + qten*dt`` cancellation).
- Stage A (Pointwise microphysics): split zero-tape generated ``DF32<3>`` / ``DF32<5>`` kernels
  (1 thread per ``(k, col)``, stripped ``TempoWork``, hoisted dry guards, separate Pass 0/1 kernels).
- Stage B (Vertical sedimentation): 5 per-species blocks;
  * TL via generated ``DF32<1>`` (0 tape).
  * AD for Eulerian species (cloud, ice, snow) + ALL 5 fallspeeds + rain/graupel check_and_update:
    100% ZERO-TAPE via inlined 2-color Curtis-Powell-Reid ``DF32<7>`` and pointwise ``DF32<3>/<5>/<7>``
    on the exact generated forward routines!
  * AD for semi-Lagrangian sedimentation (rain, graupel): dedicated SL-only kernels, stripped 10-array
    ``TempoWork``, ``substeps == 1`` zero-checkpoint fast path, 1-word packed ``uint32`` ``MiniTapeCtx``
    (zero ``b_buf``, 32-bit offsets), compacted active-rain/cloud column lists -> all 188 SMs saturated!
- Stage C (Pointwise freeze/melt + final update + surface diagnostics): split-species generated
  ``DF32<K>`` (0 tape).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import numpy as np

from woof.ad.tempo_gfs import runtime as R
from woof.ad.tempo_gfs.generate import (
    START_MARKER,
    VERSION,
    check_pins,
    forward_digests,
    kernel_dir,
)

# ---------------------------------------------------------------------------
# Checked anchors inside unmodified tempo325 headers
# ---------------------------------------------------------------------------
_MATH_START = "// Elementary functions.  TEMPO's Fortran calls"
_MATH_END = "#ifndef TEMPO_NZ_MAX"
_ANCHOR_MAIN_START = "TEMPO_HDN inline void tempo_main_column("

_MATH_F32_SFU = r"""// Pure-FP32 hardware SFU math (zero .f64 PTX ops; identical in primal, TL, and AD)
__device__ __forceinline__ float tempo_exp(float x) { return __expf(x); }
__device__ __forceinline__ float tempo_log(float x) { return __logf(x); }
__device__ __forceinline__ float tempo_log10(float x) { return __log10f(x); }
__device__ __forceinline__ float tempo_pow(float x, float y) {
  if (x > 0.0f) return __powf(x, y);
  return (x == 0.0f) ? (y == 0.0f ? 1.0f : 0.0f) : ::powf(x, y);
}
"""

_SUPPORT_CUH = r"""
// =========================================================================
// Pure-FP32 Generated AD Support: DF32<K> (zero-tape vector duals) and
// packed 1-word uint32 ARf mini-tape (zero b_buf, 32-bit offsets) for Stage B SL!
// ZERO .f64 PTX ops!
// =========================================================================
namespace adp_rt {

template<int K>
struct DF32 {
  float v;
  float d[K];
  DF32() = default;
  __device__ __forceinline__ DF32(float x) : v(x) {
    #pragma unroll
    for (int m = 0; m < K; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ DF32(int x) : v((float)x) {
    #pragma unroll
    for (int m = 0; m < K; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
};

template<int K>
__device__ __forceinline__ DF32<K> df_seed(float x, int idx) {
  DF32<K> r(x);
  if (idx >= 0 && idx < K) r.d[idx] = 1.0f;
  return r;
}

template<int K>
__device__ __forceinline__ DF32<K> df_tan(float x, float dx) {
  DF32<K> r(x);
  r.d[0] = dx;
  return r;
}

template<int K>
__device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v + b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] + b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, float b) { DF32<K> r = a; r.v += b; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator+(float a, const DF32<K>& b) { DF32<K> r = b; r.v += a; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a, int b) { return a + (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator+(int a, const DF32<K>& b) { return (float)a + b; }

template<int K>
__device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v - b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] - b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, float b) { DF32<K> r = a; r.v -= b; return r; }
template<int K> __device__ __forceinline__ DF32<K> operator-(float a, const DF32<K>& b) {
  DF32<K> r; r.v = a - b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = -b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a, int b) { return a - (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator-(int a, const DF32<K>& b) { return (float)a - b; }
template<int K> __device__ __forceinline__ DF32<K> operator-(const DF32<K>& a) {
  DF32<K> r; r.v = -a.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = -a.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator+(const DF32<K>& a) { return a; }

template<int K>
__device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, const DF32<K>& b) {
  DF32<K> r; r.v = a.v * b.v;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * b.v + a.v * b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, float b) {
  DF32<K> r; r.v = a.v * b;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * b;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator*(float a, const DF32<K>& b) { return b * a; }
template<int K> __device__ __forceinline__ DF32<K> operator*(const DF32<K>& a, int b) { return a * (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator*(int a, const DF32<K>& b) { return (float)a * b; }

template<int K>
__device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, const DF32<K>& b) {
  const float inv = __frcp_rn(b.v);
  const float q = a.v / b.v;
  DF32<K> r; r.v = q;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = (a.d[m] - q * b.d[m]) * inv;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, float b) {
  const float inv = __frcp_rn(b);
  DF32<K> r; r.v = a.v / b;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = a.d[m] * inv;
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(float a, const DF32<K>& b) {
  const float inv = __frcp_rn(b.v);
  const float q = (a == 1.0f) ? inv : (a / b.v);
  const float c = -q * inv;
  DF32<K> r; r.v = q;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = c * b.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> operator/(const DF32<K>& a, int b) { return a / (float)b; }
template<int K> __device__ __forceinline__ DF32<K> operator/(int a, const DF32<K>& b) { return (float)a / b; }

template<int K> __device__ __forceinline__ DF32<K>& operator+=(DF32<K>& a, const DF32<K>& b) { a = a + b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator-=(DF32<K>& a, const DF32<K>& b) { a = a - b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator*=(DF32<K>& a, const DF32<K>& b) { a = a * b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator/=(DF32<K>& a, const DF32<K>& b) { a = a / b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator+=(DF32<K>& a, float b) { a.v += b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator-=(DF32<K>& a, float b) { a.v -= b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator*=(DF32<K>& a, float b) { a = a * b; return a; }
template<int K> __device__ __forceinline__ DF32<K>& operator/=(DF32<K>& a, float b) { a = a / b; return a; }

#define DF_CMP(OP) \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, const DF32<K>& b) { return a.v OP b.v; } \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, float b) { return a.v OP b; } \
template<int K> __device__ __forceinline__ bool operator OP(float a, const DF32<K>& b) { return a OP b.v; } \
template<int K> __device__ __forceinline__ bool operator OP(const DF32<K>& a, int b) { return a.v OP (float)b; } \
template<int K> __device__ __forceinline__ bool operator OP(int a, const DF32<K>& b) { return (float)a OP b.v; }
DF_CMP(<) DF_CMP(>) DF_CMP(<=) DF_CMP(>=) DF_CMP(==) DF_CMP(!=)
#undef DF_CMP

template<int K> __device__ __forceinline__ DF32<K> tempo_exp(const DF32<K>& x) {
  const float z = __expf(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = z * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_log(const DF32<K>& x) {
  const float z = __logf(x.v);
  const float inv = __frcp_rn(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = inv * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_log10(const DF32<K>& x) {
  const float z = __log10f(x.v);
  const float inv = 0.43429448190325182765f * __frcp_rn(x.v);
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = inv * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(const DF32<K>& x, const DF32<K>& y) {
  const float z = ::tempo_pow(x.v, y.v);
  const float px = (y.v == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y.v * (z / x.v) : y.v * ::tempo_pow(x.v, y.v - 1.0f)) : (y.v == 1.0f ? 1.0f : 0.0f));
  const float py = (x.v > 0.0f) ? z * __logf(x.v) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m] + py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(const DF32<K>& x, float y) {
  const float z = ::tempo_pow(x.v, y);
  const float px = (y == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y * (z / x.v) : y * ::tempo_pow(x.v, y - 1.0f)) : (y == 1.0f ? 1.0f : 0.0f));
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tempo_pow(float x, const DF32<K>& y) {
  const float z = ::tempo_pow(x, y.v);
  const float py = (x > 0.0f) ? z * __logf(x) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> sqrt(const DF32<K>& x) {
  const float z = ::sqrtf(x.v);
  const float p = (x.v > 0.0f) ? (0.5f * __frcp_rn(z)) : 0.0f;
  DF32<K> r; r.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = p * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> fabs(const DF32<K>& x) {
  const float s = ::signbit(x.v) ? -1.0f : 1.0f;
  DF32<K> r; r.v = ::fabsf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> trunc(const DF32<K>& x) { return DF32<K>(::truncf(x.v)); }
template<int K> __device__ __forceinline__ DF32<K> copysign(const DF32<K>& a, const DF32<K>& b) {
  const float s = (::signbit(a.v) != ::signbit(b.v)) ? -1.0f : 1.0f;
  DF32<K> r; r.v = ::copysignf(a.v, b.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * a.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> cos(const DF32<K>& x) {
  const float s = -::sinf(x.v);
  DF32<K> r; r.v = ::cosf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = s * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> sin(const DF32<K>& x) {
  const float c = ::cosf(x.v);
  DF32<K> r; r.v = ::sinf(x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = c * x.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> tgamma(const DF32<K>& x) {
  float xv = x.v, r = 0.0f;
  while (xv < 6.0f && xv > 0.0f) { r -= 1.0f / xv; xv += 1.0f; }
  const float f = 1.0f / (xv * xv);
  const float dg = r + __logf(xv) - 0.5f / xv - f * (1.0f / 12.0f - f * (1.0f / 120.0f - __fdiv_rn(f, 252.0f)));
  const float z = ::tgammaf(x.v);
  const float p = z * dg;
  DF32<K> out; out.v = z;
  #pragma unroll
  for (int m = 0; m < K; ++m) out.d[m] = p * x.d[m];
  return out;
}
template<int K> __device__ __forceinline__ DF32<K> hypot(const DF32<K>& x, const DF32<K>& y) {
  const float h = ::hypotf(x.v, y.v);
  const float inv = h > 0.0f ? __frcp_rn(h) : 0.0f;
  const float px = x.v * inv, py = y.v * inv;
  DF32<K> r; r.v = h;
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = px * x.d[m] + py * y.d[m];
  return r;
}
template<int K> __device__ __forceinline__ DF32<K> atan2(const DF32<K>& y, const DF32<K>& x) {
  const float den = x.v * x.v + y.v * y.v;
  const float inv = den > 0.0f ? __frcp_rn(den) : 0.0f;
  const float py = x.v * inv, px = -y.v * inv;
  DF32<K> r; r.v = ::atan2f(y.v, x.v);
  #pragma unroll
  for (int m = 0; m < K; ++m) r.d[m] = py * y.d[m] + px * x.d[m];
  return r;
}

} // namespace adp_rt

// -------------------------------------------------------------------------
// PACKED 1-WORD uint32 MiniTapeCtx (op:3 | a:14 | b:14 -> ZERO b_buf!)
// 32-bit offsets, tiny shared memory, minimal HBM bandwidth!
// Supports up to 16,383 active nodes per SL substep (actual max ~3,000!).
// -------------------------------------------------------------------------
enum : unsigned {
  ARF_OP_NEG      = 0u,
  ARF_OP_ADD      = 1u,
  ARF_OP_SUB      = 2u,
  ARF_OP_UNARY    = 3u,
  ARF_OP_BIN_PA1  = 4u,
  ARF_OP_BIN_PAM1 = 5u,
  ARF_OP_BIN      = 6u,
};

struct MiniTapeCtx {
  unsigned* tag;
  float*    p_buf;
  float*    av;
  int slab_ops, slab_p, slab_av;
  int nin, n, np, ovf;

  __device__ __forceinline__ void bind(
      unsigned* tg, float* pb, float* avb,
      int s_ops, int s_p, int s_av, int tid) {
    const unsigned warp = (unsigned)(tid >> 5);
    const unsigned lane = (unsigned)(tid & 31);
    tag   = tg  + ((long long)warp * (long long)s_ops * 32LL + lane);
    p_buf = pb  + ((long long)warp * (long long)s_p   * 32LL + lane);
    av    = avb + ((long long)warp * (long long)s_av  * 32LL + lane);
    slab_ops = s_ops; slab_p = s_p; slab_av = s_av;
    ovf = 0;
  }

  __device__ __forceinline__ void reset(int n_in) {
    nin = n_in;
    n = n_in + 1;
    np = 0;
  }

  __device__ __forceinline__ void put_tag(int k, unsigned v) { tag[(unsigned)k << 5] = v; }
  __device__ __forceinline__ unsigned get_tag(int k) const   { return tag[(unsigned)k << 5]; }
  __device__ __forceinline__ void put_p(int ip, float v)     { p_buf[(unsigned)ip << 5] = v; }
  __device__ __forceinline__ float get_p(int ip) const       { return p_buf[(unsigned)ip << 5]; }
  __device__ __forceinline__ float& av_at(unsigned idx)      { return av[idx << 5]; }

  __device__ __forceinline__ int push1(int a, float pa) {
    if (!a || pa == 0.0f) return 0;
    if (pa == 1.0f) return a;
    const int id = n++;
    const int k = id - nin - 1;
    if (pa == -1.0f) {
      if (k < slab_ops && id < slab_av && id < 16384) put_tag(k, (ARF_OP_NEG << 29) | (unsigned)a);
      else ovf = 1;
      return id;
    }
    const int ip = np++;
    if (k < slab_ops && ip < slab_p && id < slab_av && id < 16384) {
      put_tag(k, (ARF_OP_UNARY << 29) | (unsigned)a);
      put_p(ip, pa);
    } else ovf = 1;
    return id;
  }

  __device__ __forceinline__ int push2(int a, float pa, int b, float pb) {
    const bool ha = (a != 0) && (pa != 0.0f);
    const bool hb = (b != 0) && (pb != 0.0f);
    if (!ha) return hb ? push1(b, pb) : 0;
    if (!hb) return push1(a, pa);
    if (a == b) return push1(a, pa + pb);
    const int id = n++;
    const int k = id - nin - 1;
    if (id >= 16384 || k >= slab_ops || id >= slab_av) { ovf = 1; return id; }
    if (pa == 1.0f && pb == 1.0f) {
      put_tag(k, (ARF_OP_ADD << 29) | ((unsigned)b << 14) | (unsigned)a);
      return id;
    }
    if (pa == 1.0f && pb == -1.0f) {
      put_tag(k, (ARF_OP_SUB << 29) | ((unsigned)b << 14) | (unsigned)a);
      return id;
    }
    if (pa == -1.0f && pb == 1.0f) {
      put_tag(k, (ARF_OP_SUB << 29) | ((unsigned)a << 14) | (unsigned)b);
      return id;
    }
    if (pa == 1.0f || pb == 1.0f) {
      const int ip = np++;
      if (ip < slab_p) {
        if (pa == 1.0f) { put_tag(k, (ARF_OP_BIN_PA1 << 29) | ((unsigned)b << 14) | (unsigned)a); put_p(ip, pb); }
        else            { put_tag(k, (ARF_OP_BIN_PA1 << 29) | ((unsigned)a << 14) | (unsigned)b); put_p(ip, pa); }
      } else ovf = 1;
      return id;
    }
    if (pa == -1.0f || pb == -1.0f) {
      const int ip = np++;
      if (ip < slab_p) {
        if (pa == -1.0f) { put_tag(k, (ARF_OP_BIN_PAM1 << 29) | ((unsigned)b << 14) | (unsigned)a); put_p(ip, pb); }
        else             { put_tag(k, (ARF_OP_BIN_PAM1 << 29) | ((unsigned)a << 14) | (unsigned)b); put_p(ip, pa); }
      } else ovf = 1;
      return id;
    }
    const int ip = np;
    np = ip + 2;
    if (ip + 1 < slab_p) {
      put_tag(k, (ARF_OP_BIN << 29) | ((unsigned)b << 14) | (unsigned)a);
      put_p(ip, pa);
      put_p(ip + 1, pb);
    } else ovf = 1;
    return id;
  }

  __device__ __forceinline__ void zero_av() {
    for (int i = 0; i < n; ++i) av_at((unsigned)i) = 0.0f;
  }

  __device__ __forceinline__ void sweep_reverse() {
    const int n_ops = n - (nin + 1);
    int ip = np;
    for (int k = n_ops - 1; k >= 0; --k) {
      const unsigned tg = get_tag(k);
      const unsigned op = tg >> 29;
      const float g = av_at((unsigned)(nin + 1 + k));
      if (g == 0.0f) {
        if (op == ARF_OP_UNARY || op == ARF_OP_BIN_PA1 || op == ARF_OP_BIN_PAM1) ip -= 1;
        else if (op == ARF_OP_BIN) ip -= 2;
        continue;
      }
      const unsigned a = tg & 0x3FFFu;
      const unsigned b = (tg >> 14) & 0x3FFFu;
      if (op == ARF_OP_UNARY) {
        av_at(a) += get_p(--ip) * g;
      } else if (op == ARF_OP_BIN) {
        const float pb = get_p(--ip);
        const float pa = get_p(--ip);
        av_at(a) += pa * g;
        av_at(b) += pb * g;
      } else if (op == ARF_OP_ADD) {
        av_at(a) += g;
        av_at(b) += g;
      } else if (op == ARF_OP_SUB) {
        av_at(a) += g;
        av_at(b) -= g;
      } else if (op == ARF_OP_BIN_PA1) {
        av_at(a) += g;
        av_at(b) += get_p(--ip) * g;
      } else if (op == ARF_OP_BIN_PAM1) {
        av_at(a) -= g;
        av_at(b) += get_p(--ip) * g;
      } else {
        av_at(a) -= g;
      }
    }
  }
};

#ifndef SEDI_BLOCK
#define SEDI_BLOCK 64
#endif
__shared__ MiniTapeCtx g_mt[SEDI_BLOCK];

namespace ads_rt {

struct ARf {
  float v;
  int i;
  ARf() = default;
  __device__ __forceinline__ ARf(float x) : v(x), i(0) {}
  __device__ __forceinline__ ARf(int x) : v((float)x), i(0) {}
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
};

__device__ __forceinline__ ARf ar_mk(float v, int i) { ARf z; z.v = v; z.i = i; return z; }
__device__ __forceinline__ MiniTapeCtx& mt() { return g_mt[threadIdx.x]; }

__device__ __forceinline__ ARf operator+(const ARf& a, const ARf& b) { return ar_mk(a.v + b.v, mt().push2(a.i, 1.0f, b.i, 1.0f)); }
__device__ __forceinline__ ARf operator+(const ARf& a, float b)      { return ar_mk(a.v + b, a.i); }
__device__ __forceinline__ ARf operator+(float a, const ARf& b)      { return ar_mk(a + b.v, b.i); }
__device__ __forceinline__ ARf operator+(const ARf& a, int b)        { return ar_mk(a.v + (float)b, a.i); }
__device__ __forceinline__ ARf operator+(int a, const ARf& b)        { return ar_mk((float)a + b.v, b.i); }

__device__ __forceinline__ ARf operator-(const ARf& a, const ARf& b) { return ar_mk(a.v - b.v, mt().push2(a.i, 1.0f, b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a, float b)      { return ar_mk(a.v - b, a.i); }
__device__ __forceinline__ ARf operator-(float a, const ARf& b)      { return ar_mk(a - b.v, mt().push1(b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a, int b)        { return ar_mk(a.v - (float)b, a.i); }
__device__ __forceinline__ ARf operator-(int a, const ARf& b)        { return ar_mk((float)a - b.v, mt().push1(b.i, -1.0f)); }
__device__ __forceinline__ ARf operator-(const ARf& a)               { return ar_mk(-a.v, mt().push1(a.i, -1.0f)); }
__device__ __forceinline__ ARf operator+(const ARf& a)               { return a; }

__device__ __forceinline__ ARf operator*(const ARf& a, const ARf& b) { return ar_mk(a.v * b.v, mt().push2(a.i, b.v, b.i, a.v)); }
__device__ __forceinline__ ARf operator*(const ARf& a, float b)      { return ar_mk(a.v * b, mt().push1(a.i, b)); }
__device__ __forceinline__ ARf operator*(float a, const ARf& b)      { return ar_mk(a * b.v, mt().push1(b.i, a)); }
__device__ __forceinline__ ARf operator*(const ARf& a, int b)        { return a * (float)b; }
__device__ __forceinline__ ARf operator*(int a, const ARf& b)        { return (float)a * b; }

__device__ __forceinline__ ARf operator/(const ARf& a, const ARf& b) {
  const float inv = __frcp_rn(b.v);
  const float q = a.v / b.v;
  return ar_mk(q, mt().push2(a.i, inv, b.i, -q * inv));
}
__device__ __forceinline__ ARf operator/(const ARf& a, float b) {
  const float inv = __frcp_rn(b);
  return ar_mk(a.v / b, mt().push1(a.i, inv));
}
__device__ __forceinline__ ARf operator/(float a, const ARf& b) {
  const float inv = __frcp_rn(b.v);
  const float q = (a == 1.0f) ? inv : (a / b.v);
  return ar_mk(q, mt().push1(b.i, -q * inv));
}
__device__ __forceinline__ ARf operator/(const ARf& a, int b) { return a / (float)b; }
__device__ __forceinline__ ARf operator/(int a, const ARf& b) { return (float)a / b; }

__device__ __forceinline__ ARf& operator+=(ARf& a, const ARf& b) { a = a + b; return a; }
__device__ __forceinline__ ARf& operator-=(ARf& a, const ARf& b) { a = a - b; return a; }
__device__ __forceinline__ ARf& operator*=(ARf& a, const ARf& b) { a = a * b; return a; }
__device__ __forceinline__ ARf& operator/=(ARf& a, const ARf& b) { a = a / b; return a; }
__device__ __forceinline__ ARf& operator+=(ARf& a, float b) { a = a + b; return a; }
__device__ __forceinline__ ARf& operator-=(ARf& a, float b) { a = a - b; return a; }
__device__ __forceinline__ ARf& operator*=(ARf& a, float b) { a = a * b; return a; }
__device__ __forceinline__ ARf& operator/=(ARf& a, float b) { a = a / b; return a; }

#define ARF_CMP(OP) \
__device__ __forceinline__ bool operator OP(const ARf& a, const ARf& b) { return a.v OP b.v; } \
__device__ __forceinline__ bool operator OP(const ARf& a, float b) { return a.v OP b; } \
__device__ __forceinline__ bool operator OP(float a, const ARf& b) { return a OP b.v; } \
__device__ __forceinline__ bool operator OP(const ARf& a, int b) { return a.v OP (float)b; } \
__device__ __forceinline__ bool operator OP(int a, const ARf& b) { return (float)a OP b.v; }
ARF_CMP(<) ARF_CMP(>) ARF_CMP(<=) ARF_CMP(>=) ARF_CMP(==) ARF_CMP(!=)
#undef ARF_CMP

__device__ __forceinline__ ARf tempo_exp(const ARf& x) {
  const float z = __expf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, z) : 0);
}
__device__ __forceinline__ ARf tempo_log(const ARf& x) {
  const float z = __logf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, __frcp_rn(x.v)) : 0);
}
__device__ __forceinline__ ARf tempo_log10(const ARf& x) {
  const float z = __log10f(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, 0.43429448190325182765f * __frcp_rn(x.v)) : 0);
}
__device__ __forceinline__ ARf tempo_pow(const ARf& x, const ARf& y) {
  const float z = ::tempo_pow(x.v, y.v);
  if (!x.i && !y.i) return ar_mk(z, 0);
  const float px = x.i ? ((y.v == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y.v * (z / x.v) : y.v * ::tempo_pow(x.v, y.v - 1.0f)) : (y.v == 1.0f ? 1.0f : 0.0f))) : 0.0f;
  const float py = y.i ? ((x.v > 0.0f) ? z * __logf(x.v) : 0.0f) : 0.0f;
  return ar_mk(z, mt().push2(x.i, px, y.i, py));
}
__device__ __forceinline__ ARf tempo_pow(const ARf& x, float y) {
  const float z = ::tempo_pow(x.v, y);
  if (!x.i) return ar_mk(z, 0);
  const float px = (y == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y * (z / x.v) : y * ::tempo_pow(x.v, y - 1.0f)) : (y == 1.0f ? 1.0f : 0.0f));
  return ar_mk(z, mt().push1(x.i, px));
}
__device__ __forceinline__ ARf tempo_pow(float x, const ARf& y) {
  const float z = ::tempo_pow(x, y.v);
  if (!y.i) return ar_mk(z, 0);
  const float py = (x > 0.0f) ? z * __logf(x) : 0.0f;
  return ar_mk(z, mt().push1(y.i, py));
}
__device__ __forceinline__ ARf sqrt(const ARf& x) {
  const float z = ::sqrtf(x.v);
  return ar_mk(z, x.i ? mt().push1(x.i, x.v > 0.0f ? (0.5f * __frcp_rn(z)) : 0.0f) : 0);
}
__device__ __forceinline__ ARf fabs(const ARf& x) {
  return ar_mk(::fabsf(x.v), x.i ? mt().push1(x.i, ::signbit(x.v) ? -1.0f : 1.0f) : 0);
}
__device__ __forceinline__ ARf trunc(const ARf& x) { return ar_mk(::truncf(x.v), 0); }
__device__ __forceinline__ ARf copysign(const ARf& a, const ARf& b) {
  const float s = (::signbit(a.v) != ::signbit(b.v)) ? -1.0f : 1.0f;
  return ar_mk(::copysignf(a.v, b.v), a.i ? mt().push1(a.i, s) : 0);
}
__device__ __forceinline__ ARf cos(const ARf& x) { return ar_mk(::cosf(x.v), x.i ? mt().push1(x.i, -::sinf(x.v)) : 0); }
__device__ __forceinline__ ARf sin(const ARf& x) { return ar_mk(::sinf(x.v), x.i ? mt().push1(x.i, ::cosf(x.v)) : 0); }
__device__ __forceinline__ ARf tgamma(const ARf& x) {
  const float z = ::tgammaf(x.v);
  if (!x.i) return ar_mk(z, 0);
  float xv = x.v, r = 0.0f;
  while (xv < 6.0f && xv > 0.0f) { r -= 1.0f / xv; xv += 1.0f; }
  const float f = 1.0f / (xv * xv);
  const float dg = r + __logf(xv) - 0.5f / xv - f * (1.0f / 12.0f - f * (1.0f / 120.0f - __fdiv_rn(f, 252.0f)));
  return ar_mk(z, mt().push1(x.i, z * dg));
}
__device__ __forceinline__ ARf hypot(const ARf& x, const ARf& y) {
  const float h = ::hypotf(x.v, y.v);
  const float inv = h > 0.0f ? __frcp_rn(h) : 0.0f;
  return ar_mk(h, mt().push2(x.i, x.v * inv, y.i, y.v * inv));
}
__device__ __forceinline__ ARf atan2(const ARf& y, const ARf& x) {
  const float den = x.v * x.v + y.v * y.v;
  const float inv = den > 0.0f ? __frcp_rn(den) : 0.0f;
  return ar_mk(::atan2f(y.v, x.v), mt().push2(y.i, x.v * inv, x.i, -y.v * inv));
}

} // namespace ads_rt
"""

# ---------------------------------------------------------------------------
# Non-cancelling stage drivers + Split Stage A AD + Inlined Zero-Tape Eulerian +
# Packed 1-word ARf + substeps==1 zero-sl_ck fast path!
# ---------------------------------------------------------------------------
_DRIVERS_CUH = r"""
enum : int {
  YA_TEMP = 0, YA_QV = 1, YA_RHO = 2, YA_RHOF = 3, YA_OCP = 4, YA_LVAP = 5,
  YA_QC_A = 6, YA_NCTEN = 7, YA_QR_A = 8, YA_NR_AQ = 9,
  YA_QI_A = 10, YA_NI_AQ = 11, YA_QS_A = 12, YA_QG_A = 13,
  YA_RC = 14, YA_ILAMC = 15,
  YA_RR = 16, YA_NR = 17, YA_ILAMR = 18,
  YA_RI = 19, YA_NI = 20, YA_ILAMI = 21,
  YA_RS = 22, YA_SMOB = 23, YA_SMOC = 24, YA_VTBOOST = 25,
  YA_RG = 26, YA_ILAMG = 27,
  YA_NVAR = 28
};

enum : int {
  YB_QC_B = 0, YB_NCTEN_B = 1,
  YB_QI_B = 2, YB_NI_B = 3,
  YB_QR_B = 4, YB_NR_B = 5,
  YB_QS_B = 6, YB_QG_B = 7,
  YB_RR_B = 8, YB_VTRR_B = 9,
  YB_NVAR = 10
};

enum : int {
  SFC_RAIN = 0, SFC_ICE = 1, SFC_SNOW = 2, SFC_GRAUPEL = 3, SFC_CLOUD = 4,
  SFC_NRAW = 5
};

enum : unsigned short {
  FL_LQC0 = 1u << 0, FL_LQR0 = 1u << 1, FL_LQI0 = 1u << 2, FL_LQS0 = 1u << 3, FL_LQG0 = 1u << 4,
  FL_LQCA = 1u << 5, FL_LQRA = 1u << 6, FL_LQIA = 1u << 7, FL_LQSA = 1u << 8, FL_LQGA = 1u << 9,
  FL_SMLPOS = 1u << 10
};

extern "C" __global__ void tempo_f32_check_micro(
    const float* __restrict__ blob, int nz, int ncol,
    const float* __restrict__ x_in,
    unsigned char* __restrict__ did_micro_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long stride = (long long)nz * ncol;
  const float* t_in  = x_in + 0 * stride;
  const float* p_in  = x_in + 1 * stride;
  const float* qv_in = x_in + 4 * stride;
  const float* qc_in = x_in + 5 * stride;
  const float* qr_in = x_in + 6 * stride;
  const float* qi_in = x_in + 7 * stride;
  const float* qs_in = x_in + 8 * stride;
  const float* qg_in = x_in + 9 * stride;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float r1 = PS(r1), t0 = PS(t0), eps = PS(eps), min_qv = PS(min_qv);
  unsigned char active = 0;
  for (int k = 0; k < nz; ++k) {
    const long long idx = (long long)k * ncol + c;
    if (qc_in[idx] > r1 || qr_in[idx] > r1 || qi_in[idx] > r1 || qs_in[idx] > r1 || qg_in[idx] > r1) {
      active = 1; break;
    }
    const float temp = t_in[idx], pres = p_in[idx], qv = fmaxf(min_qv, qv_in[idx]);
    const float qvsi = (temp - t0 <= 0.0f) ? adp_f::calc_rsif(pres, temp) : adp_f::calc_rslf(pres, temp);
    float ssati = qv / qvsi - 1.0f;
    if (fabsf(ssati) < eps) ssati = 0.0f;
    if (ssati > 0.0f) { active = 1; break; }
  }
  did_micro_out[c] = active;
}

// =========================================================================
// STAGE A: Pointwise Microphysics (generated from tempo_column.cuh 1153..1426)
// =========================================================================
#define _TEMPO_Z1_ITEM(name) T.name[1] = _RT_Z(0.0f);
#define _TEMPO_ZERO_TEND_1(T) TEMPO_TEND_FIELDS(_TEMPO_Z1_ITEM)
#define _VAL_FLOAT(x) (x)
#define _VAL_DF(x) ((x).v)

#define DEFINE_STAGE_A_CELL(FN_NAME, NS, RT, VAL_OF) \
__device__ __noinline__ void FN_NAME( \
    const TempoParams& P, const TempoCtx& C, \
    const RT& t_in, const RT& p_in, const RT& qv_in, const RT& qc_in, \
    const RT& qr_in, const RT& qi_in, const RT& qs_in, const RT& qg_in, \
    const RT& ni_in, const RT& nr_in, \
    RT* ya_out, unsigned short* flags_out) { \
  const int nz = 1; \
  using _RT_Z = RT; \
  const RT t0 = RT(PS(t0)); \
  RT t1d[2], p1d[2], w1d[2], qv1d[2], qc1d[2], qi1d[2], qr1d[2], qs1d[2], qg1d[2], ni1d[2], nr1d[2]; \
  t1d[1] = t_in; p1d[1] = p_in; w1d[1] = RT(0.0f); \
  qv1d[1] = qv_in; qc1d[1] = qc_in; qi1d[1] = qi_in; qr1d[1] = qr_in; \
  qs1d[1] = qs_in; qg1d[1] = qg_in; ni1d[1] = ni_in; nr1d[1] = nr_in; \
  NS::TempoWork W; \
  NS::TempoTend& T = W.T; \
  _TEMPO_ZERO_TEND_1(T); \
  W.tten[1] = RT(0.0f); W.qvten[1] = RT(0.0f); W.qcten[1] = RT(0.0f); W.qiten[1] = RT(0.0f); W.qrten[1] = RT(0.0f); \
  W.qsten[1] = RT(0.0f); W.qgten[1] = RT(0.0f); W.qhten[1] = RT(0.0f); W.ngten[1] = RT(0.0f); W.qbten[1] = RT(0.0f); \
  W.niten[1] = RT(0.0f); W.nrten[1] = RT(0.0f); W.ncten[1] = RT(0.0f); W.nwfaten[1] = RT(0.0f); W.nifaten[1] = RT(0.0f); \
  W.smo0[1] = RT(0.0f); W.smo1[1] = RT(0.0f); W.smo2[1] = RT(0.0f); W.smob[1] = RT(0.0f); W.smoc[1] = RT(0.0f); \
  W.smoe[1] = RT(0.0f); W.smof[1] = RT(0.0f); W.smog[1] = RT(0.0f); W.smoz[1] = RT(0.0f); W.ns[1] = RT(0.0f); \
  W.vtboost[1] = RT(1.0f); \
  W.nwfa[1] = RT(PS(nwfa_default)); W.nifa[1] = RT(PS(nifa_default)); \
  W.temp[1] = t1d[1]; \
  W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1]); \
  W.pres[1] = p1d[1]; \
  W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
  NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
  NS::ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami); \
  NS::snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten); \
  if (W.l_qs[1]) { \
    RT tc0 = NS::tmin(RT(-0.1f), W.temp[1] - t0); \
    NS::snow_moments(P, W.rs[1], tc0, &W.smob[1], &W.smoc[1], &W.ns[1], &W.smo0[1], &W.smo1[1], \
                     &W.smo2[1], &W.smoe[1], &W.smof[1], &W.smog[1], nullptr); \
  } \
  W.nc[1] = RT(PS(nt_c_l)); W.ncsave[1] = W.nc[1]; \
  const RT* ncsave = W.ncsave; \
  NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                             W.ncten, W.ilamc, W.mvd_c); \
  NS::graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, nullptr, nullptr, W.rg, W.ng, W.rb, W.idx_bg, \
                               W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g); \
  unsigned short fl = 0; \
  if (W.l_qc[1]) fl |= FL_LQC0; if (W.l_qr[1]) fl |= FL_LQR0; if (W.l_qi[1]) fl |= FL_LQI0; \
  if (W.l_qs[1]) fl |= FL_LQS0; if (W.l_qg[1]) fl |= FL_LQG0; \
  bool supersaturated = false; \
  NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                  W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                  W.tcond, W.lvt2, &supersaturated); \
  W.qh1d[1] = RT(0.0f); W.hail_fraction[1] = RT(0.0f); W.l_qh[1] = false; \
  W.rh[1] = RT(PS(r1)); W.nh[1] = RT(PS(r2)); W.ilamh[1] = RT(0.0f); \
  W.qcten[1] = RT(0.0f); W.qiten[1] = RT(0.0f); W.qrten[1] = RT(0.0f); W.qsten[1] = RT(0.0f); W.qgten[1] = RT(0.0f); \
  W.qhten[1] = RT(0.0f); W.ngten[1] = RT(0.0f); W.qbten[1] = RT(0.0f); W.niten[1] = RT(0.0f); W.nrten[1] = RT(0.0f); \
  W.ncten[1] = RT(0.0f); \
  if (!C.turn_off_micro_flag) { \
    if (W.l_qc[1] || W.l_qr[1]) { \
      NS::warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T); \
    } \
    if (W.l_qr[1] && (W.l_qs[1] || W.l_qg[1])) { \
      NS::rain_snow_rain_graupel(P, C, nz, W.temp, W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.l_qg, \
                                 W.rg, W.ng, W.ilamg, W.idx_bg, W.l_qh, W.rh, W.ilamh, T); \
    } \
    NS::ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nullptr, nullptr, \
                       W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T); \
    if (W.l_qi[1] || W.l_qs[1] || W.l_qg[1] || W.l_qr[1]) { \
      NS::ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu, \
                        W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof, \
                        W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                        W.l_qh, W.rh, W.nh, W.ilamh, T); \
    } \
    if (W.l_qc[1] && (W.l_qs[1] || W.l_qg[1])) { \
      NS::riming(P, C, nz, W.temp, W.rhof, W.visco, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qs, W.rs, \
                 W.smo0, W.smob, W.smoc, W.smoe, W.vtboost, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                 W.l_qh, W.rh, W.nh, W.ilamh, T); \
    } \
    if (W.l_qs[1] || W.l_qg[1]) { \
      NS::melting(P, C, nz, W.rhof2, W.rho, W.temp, W.qvsi, W.tcond, W.diffu, W.vsc2, W.ssati, W.delqvs, \
                  W.l_qs, W.rs, W.smof, W.smo0, W.smo1, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg, \
                  W.l_qh, W.rh, W.nh, W.ilamh, W.hail_fraction, false, T); \
    } \
  } \
  NS::check_over_depletion(P, C, nz, W.rho, W.temp, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, W.l_qr, \
                           W.rr, W.l_qs, W.rs, W.l_qg, W.rg, W.l_qh, W.rh, T); \
  if (VAL_OF(T.prr_sml[1]) > 0.0f) fl |= FL_SMLPOS; \
  NS::sum_tendencies(P, C, nz, W.rho, W.temp, W.idx_bg, W.lvap, W.ocp, T, W.tten, W.qvten, W.qcten, \
                     W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten, W.qgten, W.ngten, W.qbten, W.qhten); \
  W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
  W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
  W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
  RT qc_post, qr_post, nr_post, qi_post, ni_post, qs_post, qg_post; \
  W.xrx[1] = qc1d[1]; \
  NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                             W.ncten, W.ilamc, W.mvd_c); \
  qc_post = W.xrx[1]; \
  W.xrx[1] = qr1d[1]; W.xnx[1] = nr1d[1]; \
  NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
  qr_post = W.xrx[1]; nr_post = W.xnx[1]; \
  W.xrx[1] = qi1d[1]; W.xnx[1] = ni1d[1]; \
  NS::ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.xrx, W.xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami); \
  qi_post = W.xrx[1]; ni_post = W.xnx[1]; \
  W.xrx[1] = qs1d[1]; \
  NS::snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.xrx, W.rs, W.qsten); \
  qs_post = W.xrx[1]; \
  W.smob[1] = RT(0.0f); W.smoc[1] = RT(0.0f); W.smo2[1] = RT(0.0f); \
  if (W.l_qs[1]) { \
    RT tc0 = NS::tmin(RT(-0.1f), W.temp[1] - t0); \
    NS::snow_moments(P, W.rs[1], tc0, &W.smob[1], &W.smoc[1], nullptr, nullptr, nullptr, \
                     &W.smo2[1], nullptr, nullptr, nullptr, nullptr); \
  } \
  W.xrx[1] = qg1d[1]; \
  NS::graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.xrx, nullptr, nullptr, W.rg, W.ng, W.rb, W.idx_bg, \
                               W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g); \
  qg_post = W.xrx[1]; \
  NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                  W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                  W.tcond, W.lvt2, &supersaturated); \
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) { \
    NS::cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2, \
                           nullptr, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T); \
    W.qvten[1] = W.qvten[1] - T.prw_vcd[1]; \
    W.qcten[1] = W.qcten[1] + T.prw_vcd[1]; \
    W.ncten[1] = W.ncten[1] + T.pnc_wcd[1]; \
    W.tten[1]  = W.tten[1]  + W.lvap[1] * W.ocp[1] * T.prw_vcd[1]; \
    W.xrx[1] = qc1d[1]; \
    NS::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.xrx, nullptr, ncsave, W.rc, W.nc, W.qcten, \
                               W.ncten, W.ilamc, W.mvd_c); \
    qc_post = W.xrx[1]; \
    W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
    W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
    W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
    NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                    W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                    W.tcond, W.lvt2, &supersaturated); \
  } \
  if (!C.turn_off_micro_flag && W.l_qr[1]) { \
    NS::rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2, \
                         W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T); \
    W.qrten[1] = W.qrten[1] - T.prv_rev[1]; \
    W.qvten[1] = W.qvten[1] + T.prv_rev[1]; \
    W.nrten[1] = W.nrten[1] - T.pnr_rev[1]; \
    W.tten[1]  = W.tten[1]  - W.lvap[1] * W.ocp[1] * T.prv_rev[1]; \
    W.xrx[1] = qr1d[1]; W.xnx[1] = nr1d[1]; \
    NS::rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.xrx, W.xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r); \
    qr_post = W.xrx[1]; nr_post = W.xnx[1]; \
    W.qv[1] = NS::tmax(RT(PS(min_qv)), qv1d[1] + W.qvten[1] * C.global_dt); \
    W.temp[1] = t1d[1] + W.tten[1] * C.global_dt; \
    W.rho[1] = RT(PS(roverrv)) * W.pres[1] / (RT(PS(rdry)) * W.temp[1] * (W.qv[1] + RT(PS(roverrv)))); \
    NS::thermo_vars(P, C, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.delqvs, W.qvsi, \
                    W.satw, W.sati, W.ssatw, W.ssati, W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, \
                    W.tcond, W.lvt2, &supersaturated); \
  } \
  NS::fall_on_host_mass(P, C, nz, W, t1d, qv1d, qc1d, qi1d, qs1d, qg1d); \
  if (W.l_qc[1]) fl |= FL_LQCA; if (W.l_qr[1]) fl |= FL_LQRA; if (W.l_qi[1]) fl |= FL_LQIA; \
  if (W.l_qs[1]) fl |= FL_LQSA; if (W.l_qg[1]) fl |= FL_LQGA; \
  ya_out[YA_TEMP]    = W.temp[1];  ya_out[YA_QV]    = W.qv[1]; \
  ya_out[YA_RHO]     = W.rho[1];   ya_out[YA_RHOF]  = W.rhof[1]; \
  ya_out[YA_OCP]     = W.ocp[1];   ya_out[YA_LVAP]  = W.lvap[1]; \
  ya_out[YA_QC_A]    = qc_post;    ya_out[YA_NCTEN] = W.ncten[1]; \
  ya_out[YA_QR_A]    = qr_post;    ya_out[YA_NR_AQ] = nr_post; \
  ya_out[YA_QI_A]    = qi_post;    ya_out[YA_NI_AQ] = ni_post; \
  ya_out[YA_QS_A]    = qs_post;    ya_out[YA_QG_A]  = qg_post; \
  ya_out[YA_RC]      = W.rc[1];    ya_out[YA_ILAMC] = W.ilamc[1]; \
  ya_out[YA_RR]      = W.rr[1];    ya_out[YA_NR]    = W.nr[1];   ya_out[YA_ILAMR] = W.ilamr[1]; \
  ya_out[YA_RI]      = W.ri[1];    ya_out[YA_NI]    = W.ni[1];   ya_out[YA_ILAMI] = W.ilami[1]; \
  ya_out[YA_RS]      = W.rs[1];    ya_out[YA_SMOB]  = W.smob[1]; ya_out[YA_SMOC]  = W.smoc[1]; ya_out[YA_VTBOOST] = W.vtboost[1]; \
  ya_out[YA_RG]      = W.rg[1];    ya_out[YA_ILAMG] = W.ilamg[1]; \
  if (flags_out) *flags_out = fl; \
}

DEFINE_STAGE_A_CELL(tempo_stage_a_f32, adp_f, float, _VAL_FLOAT)
DEFINE_STAGE_A_CELL(tempo_stage_a_df1, adp1, adp_rt::DF32<1>, _VAL_DF)
DEFINE_STAGE_A_CELL(tempo_stage_a_df3, adp3, adp_rt::DF32<3>, _VAL_DF)
DEFINE_STAGE_A_CELL(tempo_stage_a_df5, adp5, adp_rt::DF32<5>, _VAL_DF)

extern "C" __global__ void tempo_f32_stage_a_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    float* __restrict__ ya_buf, unsigned short* __restrict__ flags_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) { flags_buf[idx] = 0; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float ya[YA_NVAR];
  unsigned short fl = 0;
  tempo_stage_a_f32(P, C,
      x_in[0 * ntot + idx], x_in[1 * ntot + idx], x_in[4 * ntot + idx], x_in[5 * ntot + idx],
      x_in[6 * ntot + idx], x_in[7 * ntot + idx], x_in[8 * ntot + idx], x_in[9 * ntot + idx],
      x_in[10 * ntot + idx], x_in[11 * ntot + idx], ya, &fl);
  for (int m = 0; m < YA_NVAR; ++m) ya_buf[(long long)m * ntot + idx] = ya[m];
  flags_buf[idx] = fl;
}

extern "C" __global__ void tempo_f32_stage_a_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const float* __restrict__ xdot_in,
    const unsigned char* __restrict__ did_micro,
    float* __restrict__ yadot_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D1 = adp_rt::DF32<1>;
  D1 ya[YA_NVAR];
  tempo_stage_a_df1(P, C,
      adp_rt::df_tan<1>(x_in[0 * ntot + idx],  xdot_in[0 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[1 * ntot + idx],  xdot_in[1 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[4 * ntot + idx],  xdot_in[4 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[5 * ntot + idx],  xdot_in[5 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[6 * ntot + idx],  xdot_in[6 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[7 * ntot + idx],  xdot_in[7 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[8 * ntot + idx],  xdot_in[8 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[9 * ntot + idx],  xdot_in[9 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[10 * ntot + idx], xdot_in[10 * ntot + idx]),
      adp_rt::df_tan<1>(x_in[11 * ntot + idx], xdot_in[11 * ntot + idx]),
      ya, nullptr);
  for (int m = 0; m < YA_NVAR; ++m) yadot_buf[(long long)m * ntot + idx] = ya[m].d[0];
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p0_df3(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D3 = adp_rt::DF32<3>;
  D3 ya[YA_NVAR];
  tempo_stage_a_df3(P, C,
      adp_rt::df_seed<3>(x_in[0 * ntot + idx], 0),
      adp_rt::df_seed<3>(x_in[1 * ntot + idx], 1),
      adp_rt::df_seed<3>(x_in[4 * ntot + idx], 2),
      D3(x_in[5 * ntot + idx]), D3(x_in[6 * ntot + idx]), D3(x_in[7 * ntot + idx]),
      D3(x_in[8 * ntot + idx]), D3(x_in[9 * ntot + idx]), D3(x_in[10 * ntot + idx]),
      D3(x_in[11 * ntot + idx]), ya, nullptr);
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    g0 += w * ya[m].d[0]; g1 += w * ya[m].d[1]; g2 += w * ya[m].d[2];
  }
  xbar_out[0 * ntot + idx] += g0;
  xbar_out[1 * ntot + idx] += g1;
  xbar_out[4 * ntot + idx] += g2;
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p0_df5(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D5 = adp_rt::DF32<5>;
  D5 ya[YA_NVAR];
  tempo_stage_a_df5(P, C,
      adp_rt::df_seed<5>(x_in[0 * ntot + idx], 0),
      adp_rt::df_seed<5>(x_in[1 * ntot + idx], 1),
      adp_rt::df_seed<5>(x_in[4 * ntot + idx], 2),
      D5(x_in[5 * ntot + idx]),
      adp_rt::df_seed<5>(x_in[6 * ntot + idx], 3),
      D5(x_in[7 * ntot + idx]), D5(x_in[8 * ntot + idx]),
      D5(x_in[9 * ntot + idx]), D5(x_in[10 * ntot + idx]),
      adp_rt::df_seed<5>(x_in[11 * ntot + idx], 4), ya, nullptr);
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    g0 += w * ya[m].d[0]; g1 += w * ya[m].d[1]; g2 += w * ya[m].d[2];
    g3 += w * ya[m].d[3]; g4 += w * ya[m].d[4];
  }
  xbar_out[0 * ntot + idx]  += g0;
  xbar_out[1 * ntot + idx]  += g1;
  xbar_out[4 * ntot + idx]  += g2;
  xbar_out[6 * ntot + idx]  += g3;
  xbar_out[11 * ntot + idx] += g4;
}

extern "C" __global__ void __launch_bounds__(128, 2) tempo_f32_stage_a_ad_p1_df5(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cells, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const long long idx = (long long)active_cells[tid];
  const long long ntot = (long long)nz * ncol;
  float yb[YA_NVAR];
  bool any_yb = false;
  for (int m = 0; m < YA_NVAR; ++m) {
    float g = yabar_buf[(long long)m * ntot + idx];
    yb[m] = g;
    if (g != 0.0f) any_yb = true;
  }
  if (!any_yb) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D5 = adp_rt::DF32<5>;
  D5 ya[YA_NVAR];
  tempo_stage_a_df5(P, C,
      D5(x_in[0 * ntot + idx]), D5(x_in[1 * ntot + idx]), D5(x_in[4 * ntot + idx]),
      adp_rt::df_seed<5>(x_in[5 * ntot + idx], 0),
      D5(x_in[6 * ntot + idx]),
      adp_rt::df_seed<5>(x_in[7 * ntot + idx], 1),
      adp_rt::df_seed<5>(x_in[8 * ntot + idx], 2),
      adp_rt::df_seed<5>(x_in[9 * ntot + idx], 3),
      adp_rt::df_seed<5>(x_in[10 * ntot + idx], 4),
      D5(x_in[11 * ntot + idx]), ya, nullptr);
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f;
  for (int m = 0; m < YA_NVAR; ++m) {
    const float w = yb[m];
    h0 += w * ya[m].d[0]; h1 += w * ya[m].d[1]; h2 += w * ya[m].d[2];
    h3 += w * ya[m].d[3]; h4 += w * ya[m].d[4];
  }
  xbar_out[5 * ntot + idx]  += h0;
  xbar_out[7 * ntot + idx]  += h1;
  xbar_out[8 * ntot + idx]  += h2;
  xbar_out[9 * ntot + idx]  += h3;
  xbar_out[10 * ntot + idx] += h4;
}

// =========================================================================
// STAGE B: Forward & TL
// =========================================================================
#define DEFINE_SEDI_BLOCKS_FWD(PFX, NS, RT) \
__device__ __noinline__ void PFX##_rain( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qr_cur, RT* nr_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qr, RT* rr, RT* nr, RT* ilamr, RT* vtrr, RT* rain_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtnr[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = RT(0.0f); vtnr[k] = RT(0.0f); } \
  *rain_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
  if (NS::tempo_any(l_qr, nz)) { \
    substeps_sedi = 1; \
    NS::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, &substeps_sedi, &ktop_sedi); \
    if (C.semi_sedi_flag) { \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      RT mvd_r[TEMPO_NZP], dqrten[TEMPO_NZP], dnrten[TEMPO_NZP]; \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) { dqrten[k] = RT(0.0f); dnrten[k] = RT(0.0f); } \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, rr, dqrten, vtrr, substeps_sedi, RT(PS(r1)), rain_precip); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, nr, dnrten, vtnr, substeps_sedi, RT(PS(r2)), nullptr); \
        for (int k = 1; k <= nz1; ++k) { vtrr[k] = RT(0.0f); vtnr[k] = RT(0.0f); } \
        NS::rain_check_and_update(P, C, nz, rho, l_qr, qr_cur, nr_cur, rr, nr, dqrten, dnrten, ilamr, mvd_r); \
        NS::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz1d, vtrr, vtnr, nullptr, nullptr); \
      } \
    } else { \
      RT sed_r[TEMPO_NZP], dqrten[TEMPO_NZP], dnrten[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) { dqrten[k] = RT(0.0f); dnrten[k] = RT(0.0f); } \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rr, vtrr, dz1d, rho, dqrten, RT(PS(r1)), substeps_sedi, ktop_sedi, rain_precip, sed_r); \
        NS::sedimentation(P, C, nz, nr, vtnr, dz1d, rho, dnrten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) { qr_cur[k] = qr_cur[k] + dqrten[k] * C.global_dt; nr_cur[k] = nr_cur[k] + dnrten[k] * C.global_dt; } \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_graupel( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qg_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qg, RT* rg, RT* ilamg, RT* graupel_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtrg[TEMPO_NZP], vtng[TEMPO_NZP]; \
  int idx_bg[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = RT(0.0f); vtng[k] = RT(0.0f); idx_bg[k] = PI(idx_bg1); } \
  *graupel_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
  if (NS::tempo_any(l_qg, nz)) { \
    substeps_sedi = 1; \
    RT ng[TEMPO_NZP], rb[TEMPO_NZP], ngten[TEMPO_NZP], qbten[TEMPO_NZP], mvd_g[TEMPO_NZP], dqgten[TEMPO_NZP]; \
    NS::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz1d, vtrg, vtng, &substeps_sedi, &ktop_sedi); \
    if (C.semi_sedi_flag) { \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) dqgten[k] = RT(0.0f); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, rg, dqgten, vtrg, substeps_sedi, RT(PS(r1)), graupel_precip); \
        NS::graupel_check_and_update(P, C, nz, rho, l_qg, qg_cur, nullptr, nullptr, rg, ng, rb, idx_bg, dqgten, ngten, qbten, ilamg, mvd_g); \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) { vtrg[k] = RT(0.0f); vtng[k] = RT(0.0f); } \
          NS::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz1d, vtrg, vtng, nullptr, nullptr); \
        } \
      } \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) dqgten[k] = RT(0.0f); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rg, vtrg, dz1d, rho, dqgten, RT(PS(r1)), substeps_sedi, ktop_sedi, graupel_precip, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) qg_cur[k] = qg_cur[k] + dqgten[k] * C.global_dt; \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_snow( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qs_cur, const RT* dz1d, const RT* rho, const RT* rhof, const RT* temp, \
    bool* l_qs, RT* rs, RT* smob, RT* smoc, const RT* vtboost, const RT* prr_sml_flag, \
    const RT* rr_b, const RT* vtrr_b, RT* snow_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtrs[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) vtrs[k] = RT(0.0f); \
  *snow_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  if (NS::tempo_any(l_qs, nz)) { \
    substeps_sedi = 1; \
    NS::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_flag, smob, smoc, rr_b, vtrr_b, dz1d, vtrs, vtboost, &substeps_sedi, &ktop_sedi); \
    RT dqsten[TEMPO_NZP]; \
    if (C.semi_sedi_flag >= 2) { \
      float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      RT smo2[TEMPO_NZP]; const RT t0 = RT(PS(t0)); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) dqsten[k] = RT(0.0f); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, rs, dqsten, vtrs, substeps_sedi, RT(PS(r1)), snow_precip); \
        NS::snow_check_and_update(P, C, nz, rho, l_qs, qs_cur, rs, dqsten); \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) vtrs[k] = RT(0.0f); \
          for (int k = 1; k <= nz; ++k) { \
            smob[k] = RT(0.0f); smoc[k] = RT(0.0f); smo2[k] = RT(0.0f); \
            if (l_qs[k]) { \
              RT tc0 = NS::tmin(RT(-0.1f), temp[k] - t0); \
              NS::snow_moments(P, rs[k], tc0, &smob[k], &smoc[k], nullptr, nullptr, nullptr, &smo2[k], nullptr, nullptr, nullptr, nullptr); \
            } \
          } \
          NS::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_flag, smob, smoc, rr_b, vtrr_b, dz1d, vtrs, vtboost, nullptr, nullptr); \
        } \
      } \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) dqsten[k] = RT(0.0f); \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, rs, vtrs, dz1d, rho, dqsten, RT(PS(r1)), substeps_sedi, ktop_sedi, snow_precip, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) qs_cur[k] = qs_cur[k] + dqsten[k] * C.global_dt; \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_ice( \
    const TempoParams& P, const TempoCtx& C, int nz, NS::TempoWork& W, \
    RT* qi_cur, RT* ni_cur, const RT* dz1d, const RT* rho, const RT* rhof, \
    bool* l_qi, RT* ri, RT* ni, RT* ilami, RT* ice_precip, unsigned char* sub_out = nullptr) { \
  const int nz1 = nz + 1; \
  RT vtri[TEMPO_NZP], vtni[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtri[k] = RT(0.0f); vtni[k] = RT(0.0f); } \
  *ice_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 0; \
  if (NS::tempo_any(l_qi, nz)) { \
    substeps_sedi = 1; \
    NS::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz1d, vtri, vtni, &substeps_sedi, &ktop_sedi); \
    RT dqiten[TEMPO_NZP], dniten[TEMPO_NZP]; \
    if (C.semi_sedi_flag >= 2) { \
      float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f; \
      substeps_sedi = NS::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1); \
      int su = 1, ku = 1; \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        for (int k = 1; k <= nz; ++k) { dqiten[k] = RT(0.0f); dniten[k] = RT(0.0f); } \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, ri, dqiten, vtri, substeps_sedi, RT(PS(r1)), ice_precip); \
        NS::semilagrangian_sedimentation(P, C, nz, W, dz1d, rho, ni, dniten, vtni, substeps_sedi, RT(PS(r2)), nullptr); \
        NS::ice_check_and_update(P, C, nz, rho, l_qi, qi_cur, ni_cur, ri, ni, dqiten, dniten, ilami); \
        if (n < substeps_sedi) { \
          for (int k = 1; k <= nz1; ++k) { vtri[k] = RT(0.0f); vtni[k] = RT(0.0f); } \
          NS::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz1d, vtri, vtni, &su, &ku); \
        } \
      } \
    } else { \
      RT sed_r[TEMPO_NZP]; \
      for (int k = 1; k <= nz; ++k) { dqiten[k] = RT(0.0f); dniten[k] = RT(0.0f); } \
      for (int n = 1; n <= substeps_sedi; ++n) { \
        NS::sedimentation(P, C, nz, ri, vtri, dz1d, rho, dqiten, RT(PS(r1)), substeps_sedi, ktop_sedi, ice_precip, sed_r); \
        NS::sedimentation(P, C, nz, ni, vtni, dz1d, rho, dniten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
      } \
      for (int k = 1; k <= nz; ++k) { qi_cur[k] = qi_cur[k] + dqiten[k] * C.global_dt; ni_cur[k] = ni_cur[k] + dniten[k] * C.global_dt; } \
    } \
  } \
  if (sub_out) *sub_out = (unsigned char)(substeps_sedi > 255 ? 255 : substeps_sedi); \
} \
__device__ __noinline__ void PFX##_cloud( \
    const TempoParams& P, const TempoCtx& C, int nz, \
    RT* qc_cur, RT* ncten, const RT* dz1d, const RT* rho, const RT* rhof, const RT* w1d, \
    bool* l_qc, RT* rc, RT* nc, RT* ilamc, RT* cloud_precip) { \
  const int nz1 = nz + 1; \
  RT vtrc[TEMPO_NZP], vtnc[TEMPO_NZP]; \
  for (int k = 1; k <= nz1; ++k) { vtrc[k] = RT(0.0f); vtnc[k] = RT(0.0f); } \
  *cloud_precip = RT(0.0f); \
  int ktop_sedi = 1, substeps_sedi = 1; \
  if (NS::tempo_any(l_qc, nz)) { \
    RT sed_r[TEMPO_NZP], dqcten[TEMPO_NZP]; \
    for (int k = 1; k <= nz; ++k) dqcten[k] = RT(0.0f); \
    NS::cloud_fallspeed(P, C, nz, rhof, w1d, l_qc, rc, nc, ilamc, dz1d, vtrc, vtnc, &ktop_sedi); \
    NS::sedimentation(P, C, nz, rc, vtrc, dz1d, rho, dqcten, RT(PS(r1)), substeps_sedi, ktop_sedi, cloud_precip, sed_r); \
    NS::sedimentation(P, C, nz, nc, vtnc, dz1d, rho, ncten, RT(PS(r2)), substeps_sedi, ktop_sedi, nullptr, sed_r); \
    for (int k = 1; k <= nz; ++k) qc_cur[k] = qc_cur[k] + dqcten[k] * C.global_dt; \
  } \
}

DEFINE_SEDI_BLOCKS_FWD(sedi_f32, ads_f, float)
DEFINE_SEDI_BLOCKS_FWD(sedi_tl,  ads_tl, adp_rt::DF32<1>)

extern "C" __global__ void tempo_f32_stage_b_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    float* __restrict__ yb_buf, float* __restrict__ sfc_raw_buf,
    unsigned char* __restrict__ col_any_qr, unsigned char* __restrict__ col_any_qc,
    unsigned char* __restrict__ col_sub_r, unsigned char* __restrict__ col_sub_g,
    unsigned char* __restrict__ col_sub_s, unsigned char* __restrict__ col_sub_i) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long ntot = (long long)nz * ncol;
  if (!did_micro[c]) {
    for (int m = 0; m < SFC_NRAW; ++m) sfc_raw_buf[(long long)m * ncol + c] = 0.0f;
    col_any_qr[c] = 0; col_any_qc[c] = 0;
    col_sub_r[c] = 0; col_sub_g[c] = 0; col_sub_s[c] = 0; col_sub_i[c] = 0;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  ads_f::TempoWork W;
  float dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], temp[TEMPO_NZP];
  float qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP];
  float qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP];
  float qs_c[TEMPO_NZP], rs[TEMPO_NZP], smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP];
  float qi_c[TEMPO_NZP], ni_c[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  float qc_c[TEMPO_NZP], ncten[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  bool l_qr[TEMPO_NZP], l_qg[TEMPO_NZP], l_qs[TEMPO_NZP], l_qi[TEMPO_NZP], l_qc[TEMPO_NZP];
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min);
  unsigned char any_r = 0, any_c = 0;

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k]    = x_in[3 * ntot + idx];
    w1d[k]   = x_in[2 * ntot + idx];
    rho[k]   = ya_buf[(long long)YA_RHO     * ntot + idx];
    rhof[k]  = ya_buf[(long long)YA_RHOF    * ntot + idx];
    temp[k]  = ya_buf[(long long)YA_TEMP    * ntot + idx];
    qr_c[k]  = ya_buf[(long long)YA_QR_A    * ntot + idx];
    nr_c[k]  = ya_buf[(long long)YA_NR_AQ   * ntot + idx];
    rr[k]    = ya_buf[(long long)YA_RR      * ntot + idx];
    nr[k]    = ya_buf[(long long)YA_NR      * ntot + idx];
    ilamr[k] = ya_buf[(long long)YA_ILAMR   * ntot + idx];
    qg_c[k]  = ya_buf[(long long)YA_QG_A    * ntot + idx];
    rg[k]    = ya_buf[(long long)YA_RG      * ntot + idx];
    ilamg[k] = ya_buf[(long long)YA_ILAMG   * ntot + idx];
    qs_c[k]  = ya_buf[(long long)YA_QS_A    * ntot + idx];
    rs[k]    = ya_buf[(long long)YA_RS      * ntot + idx];
    smob[k]  = ya_buf[(long long)YA_SMOB    * ntot + idx];
    smoc[k]  = ya_buf[(long long)YA_SMOC    * ntot + idx];
    vtboost[k] = ya_buf[(long long)YA_VTBOOST * ntot + idx];
    prr_sml_f[k] = (fl & FL_SMLPOS) ? 1.0f : 0.0f;
    qi_c[k]  = ya_buf[(long long)YA_QI_A    * ntot + idx];
    ni_c[k]  = ya_buf[(long long)YA_NI_AQ   * ntot + idx];
    ri[k]    = ya_buf[(long long)YA_RI      * ntot + idx];
    ni[k]    = ya_buf[(long long)YA_NI      * ntot + idx];
    ilami[k] = ya_buf[(long long)YA_ILAMI   * ntot + idx];
    qc_c[k]  = ya_buf[(long long)YA_QC_A    * ntot + idx];
    ncten[k] = ya_buf[(long long)YA_NCTEN   * ntot + idx];
    rc[k]    = ya_buf[(long long)YA_RC      * ntot + idx];
    nc[k]    = (fl & FL_LQCA) ? nt_c_l : nt_c_min;
    ilamc[k] = ya_buf[(long long)YA_ILAMC   * ntot + idx];
    l_qr[k] = (fl & FL_LQRA) != 0; l_qg[k] = (fl & FL_LQGA) != 0;
    l_qs[k] = (fl & FL_LQSA) != 0; l_qi[k] = (fl & FL_LQIA) != 0; l_qc[k] = (fl & FL_LQCA) != 0;
    if (l_qr[k]) any_r = 1;
    if (l_qc[k]) any_c = 1;
  }
  col_any_qr[c] = any_r;
  col_any_qc[c] = any_c;

  float rain_p = 0.0f, graupel_p = 0.0f, snow_p = 0.0f, ice_p = 0.0f, cloud_p = 0.0f;
  unsigned char sub_r = 0, sub_g = 0, sub_s = 0, sub_i = 0;
  sedi_f32_rain(P, C, nz, W, qr_c, nr_c, dz, rho, rhof, l_qr, rr, nr, ilamr, vtrr, &rain_p, &sub_r);
  sedi_f32_graupel(P, C, nz, W, qg_c, dz, rho, rhof, l_qg, rg, ilamg, &graupel_p, &sub_g);
  sedi_f32_snow(P, C, nz, W, qs_c, dz, rho, rhof, temp, l_qs, rs, smob, smoc, vtboost, prr_sml_f, rr, vtrr, &snow_p, &sub_s);
  sedi_f32_ice(P, C, nz, W, qi_c, ni_c, dz, rho, rhof, l_qi, ri, ni, ilami, &ice_p, &sub_i);
  sedi_f32_cloud(P, C, nz, qc_c, ncten, dz, rho, rhof, w1d, l_qc, rc, nc, ilamc, &cloud_p);
  col_sub_r[c] = sub_r; col_sub_g[c] = sub_g; col_sub_s[c] = sub_s; col_sub_i[c] = sub_i;

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    yb_buf[(long long)YB_QC_B    * ntot + idx] = qc_c[k];
    yb_buf[(long long)YB_NCTEN_B * ntot + idx] = ncten[k];
    yb_buf[(long long)YB_QI_B    * ntot + idx] = qi_c[k];
    yb_buf[(long long)YB_NI_B    * ntot + idx] = ni_c[k];
    yb_buf[(long long)YB_QR_B    * ntot + idx] = qr_c[k];
    yb_buf[(long long)YB_NR_B    * ntot + idx] = nr_c[k];
    yb_buf[(long long)YB_QS_B    * ntot + idx] = qs_c[k];
    yb_buf[(long long)YB_QG_B    * ntot + idx] = qg_c[k];
    yb_buf[(long long)YB_RR_B    * ntot + idx] = rr[k];
    yb_buf[(long long)YB_VTRR_B  * ntot + idx] = vtrr[k];
  }
  sfc_raw_buf[(long long)SFC_RAIN    * ncol + c] = rain_p;
  sfc_raw_buf[(long long)SFC_ICE     * ncol + c] = ice_p;
  sfc_raw_buf[(long long)SFC_SNOW    * ncol + c] = snow_p;
  sfc_raw_buf[(long long)SFC_GRAUPEL * ncol + c] = graupel_p;
  sfc_raw_buf[(long long)SFC_CLOUD   * ncol + c] = cloud_p;
}

extern "C" __global__ void tempo_f32_stage_b_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const float* __restrict__ xdot_in,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const unsigned short* __restrict__ flags_buf,
    float* __restrict__ ybdot_buf, float* __restrict__ sfcdot_raw_buf) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  const long long ntot = (long long)nz * ncol;
  if (!did_micro[c]) {
    for (int m = 0; m < SFC_NRAW; ++m) sfcdot_raw_buf[(long long)m * ncol + c] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D1 = adp_rt::DF32<1>;
  ads_tl::TempoWork W;
  D1 dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], temp[TEMPO_NZP];
  D1 qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP];
  D1 qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP];
  D1 qs_c[TEMPO_NZP], rs[TEMPO_NZP], smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP];
  D1 qi_c[TEMPO_NZP], ni_c[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  D1 qc_c[TEMPO_NZP], ncten[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  bool l_qr[TEMPO_NZP], l_qg[TEMPO_NZP], l_qs[TEMPO_NZP], l_qi[TEMPO_NZP], l_qc[TEMPO_NZP];
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min);

  #define LD_YA(slot) adp_rt::df_tan<1>(ya_buf[(long long)(slot) * ntot + idx], yadot_buf[(long long)(slot) * ntot + idx])
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k]    = adp_rt::df_tan<1>(x_in[3 * ntot + idx], xdot_in[3 * ntot + idx]);
    w1d[k]   = D1(x_in[2 * ntot + idx]);
    rho[k]   = LD_YA(YA_RHO);   rhof[k]  = LD_YA(YA_RHOF); temp[k]  = LD_YA(YA_TEMP);
    qr_c[k]  = LD_YA(YA_QR_A);  nr_c[k]  = LD_YA(YA_NR_AQ);
    rr[k]    = LD_YA(YA_RR);    nr[k]    = LD_YA(YA_NR);   ilamr[k] = LD_YA(YA_ILAMR);
    qg_c[k]  = LD_YA(YA_QG_A);  rg[k]    = LD_YA(YA_RG);   ilamg[k] = LD_YA(YA_ILAMG);
    qs_c[k]  = LD_YA(YA_QS_A);  rs[k]    = LD_YA(YA_RS);
    smob[k]  = LD_YA(YA_SMOB);  smoc[k]  = LD_YA(YA_SMOC); vtboost[k] = LD_YA(YA_VTBOOST);
    prr_sml_f[k] = D1((fl & FL_SMLPOS) ? 1.0f : 0.0f);
    qi_c[k]  = LD_YA(YA_QI_A);  ni_c[k]  = LD_YA(YA_NI_AQ);
    ri[k]    = LD_YA(YA_RI);    ni[k]    = LD_YA(YA_NI);   ilami[k] = LD_YA(YA_ILAMI);
    qc_c[k]  = LD_YA(YA_QC_A);  ncten[k] = LD_YA(YA_NCTEN);
    rc[k]    = LD_YA(YA_RC);    nc[k]    = D1((fl & FL_LQCA) ? nt_c_l : nt_c_min); ilamc[k] = LD_YA(YA_ILAMC);
    l_qr[k] = (fl & FL_LQRA) != 0; l_qg[k] = (fl & FL_LQGA) != 0;
    l_qs[k] = (fl & FL_LQSA) != 0; l_qi[k] = (fl & FL_LQIA) != 0; l_qc[k] = (fl & FL_LQCA) != 0;
  }
  #undef LD_YA

  D1 rain_p(0.0f), graupel_p(0.0f), snow_p(0.0f), ice_p(0.0f), cloud_p(0.0f);
  sedi_tl_rain(P, C, nz, W, qr_c, nr_c, dz, rho, rhof, l_qr, rr, nr, ilamr, vtrr, &rain_p);
  sedi_tl_graupel(P, C, nz, W, qg_c, dz, rho, rhof, l_qg, rg, ilamg, &graupel_p);
  sedi_tl_snow(P, C, nz, W, qs_c, dz, rho, rhof, temp, l_qs, rs, smob, smoc, vtboost, prr_sml_f, rr, vtrr, &snow_p);
  sedi_tl_ice(P, C, nz, W, qi_c, ni_c, dz, rho, rhof, l_qi, ri, ni, ilami, &ice_p);
  sedi_tl_cloud(P, C, nz, qc_c, ncten, dz, rho, rhof, w1d, l_qc, rc, nc, ilamc, &cloud_p);

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    ybdot_buf[(long long)YB_QC_B    * ntot + idx] = qc_c[k].d[0];
    ybdot_buf[(long long)YB_NCTEN_B * ntot + idx] = ncten[k].d[0];
    ybdot_buf[(long long)YB_QI_B    * ntot + idx] = qi_c[k].d[0];
    ybdot_buf[(long long)YB_NI_B    * ntot + idx] = ni_c[k].d[0];
    ybdot_buf[(long long)YB_QR_B    * ntot + idx] = qr_c[k].d[0];
    ybdot_buf[(long long)YB_NR_B    * ntot + idx] = nr_c[k].d[0];
    ybdot_buf[(long long)YB_QS_B    * ntot + idx] = qs_c[k].d[0];
    ybdot_buf[(long long)YB_QG_B    * ntot + idx] = qg_c[k].d[0];
    ybdot_buf[(long long)YB_RR_B    * ntot + idx] = rr[k].d[0];
    ybdot_buf[(long long)YB_VTRR_B  * ntot + idx] = vtrr[k].d[0];
  }
  sfcdot_raw_buf[(long long)SFC_RAIN    * ncol + c] = rain_p.d[0];
  sfcdot_raw_buf[(long long)SFC_ICE     * ncol + c] = ice_p.d[0];
  sfcdot_raw_buf[(long long)SFC_SNOW    * ncol + c] = snow_p.d[0];
  sfcdot_raw_buf[(long long)SFC_GRAUPEL * ncol + c] = graupel_p.d[0];
  sfcdot_raw_buf[(long long)SFC_CLOUD   * ncol + c] = cloud_p.d[0];
}

// =========================================================================
// STAGE B AD HELPERS (100% GENERATED — __forceinline__ for zero call overhead!)
// =========================================================================
#define MK_LEAF(val, id) ads_rt::ar_mk((val), (id))

__device__ __forceinline__ void rev_euler_sedi_df7(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, int ktop_sedi, bool has_precip, float xten_scale,
    float* xr_bar, const float* dq_bar, float precip_bar,
    float* vt_bar, float* dz_bar, float* rho_bar) {
  using D7 = adp_rt::DF32<7>;
  D7 xr[TEMPO_NZP], vt[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], xten[TEMPO_NZP], sed_r[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const int p = k & 1;
    xr[k]   = adp_rt::df_seed<7>(xr_in[k], p);
    vt[k]   = adp_rt::df_seed<7>(vt_in[k], 2 + p);
    dz[k]   = adp_rt::df_seed<7>(dz_in[k], 4 + p);
    rho[k]  = adp_rt::df_seed<7>(rho_in[k], 6);
    xten[k] = D7(0.0f);
  }
  D7 p_inc(0.0f);
  ads_df7::sedimentation(P, C, nz, xr, vt, dz, rho, xten, D7(limit), steps, ktop_sedi, has_precip ? &p_inc : nullptr, sed_r);
  float new_xr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) new_xr_bar[k] = 0.0f;
  for (int k = 1; k <= nz; ++k) {
    const int p = k & 1, q = p ^ 1;
    const float gx = xr_bar[k];
    const float gt = dq_bar[k] * xten_scale;
    new_xr_bar[k] += gx * xr[k].d[p]     + gt * xten[k].d[p];
    vt_bar[k]     += gx * xr[k].d[2 + p] + gt * xten[k].d[2 + p];
    dz_bar[k]     += gx * xr[k].d[4 + p] + gt * xten[k].d[4 + p];
    rho_bar[k]    += gx * xr[k].d[6]     + gt * xten[k].d[6];
    if (k < nz) {
      new_xr_bar[k + 1] += gx * xr[k].d[q]     + gt * xten[k].d[q];
      vt_bar[k + 1]     += gx * xr[k].d[2 + q] + gt * xten[k].d[2 + q];
      dz_bar[k + 1]     += gx * xr[k].d[4 + q] + gt * xten[k].d[4 + q];
    }
  }
  if (has_precip && precip_bar != 0.0f) {
    new_xr_bar[1] += precip_bar * p_inc.d[1];
    vt_bar[1]     += precip_bar * p_inc.d[3];
    dz_bar[1]     += precip_bar * p_inc.d[5];
  }
  for (int k = 1; k <= nz; ++k) xr_bar[k] = new_xr_bar[k];
}

__device__ __forceinline__ void rev_ice_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* ri, const float* ilami, const float* dz,
    float* vtri_bar, float* vtni_bar, float* rhof_bar, float* ilami_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(ri[k] > r1)) {
      vtri_bar[k + 1] += vtri_bar[k]; vtri_bar[k] = 0.0f;
      vtni_bar[k + 1] += vtni_bar[k]; vtni_bar[k] = 0.0f;
    }
  }
  using D3 = adp_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    if (ri[k] > r1 && (vtri_bar[k] != 0.0f || vtni_bar[k] != 0.0f)) {
      D3 rhof_d[2], ri_d[2], ilami_d[2], dz_d[2], vtri_d[2], vtni_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1] = adp_rt::df_seed<3>(rhof[k], 0);
      ilami_d[1] = adp_rt::df_seed<3>(ilami[k], 1);
      ri_d[1] = D3(ri[k]); dz_d[1] = D3(dz[k]);
      vtri_d[1] = D3(0.0f); vtni_d[1] = D3(0.0f);
      int su = 1, ku = 1;
      adp3::ice_fallspeed(P, C, 1, rhof_d, lq, ri_d, ilami_d, dz_d, vtri_d, vtni_d, &su, &ku);
      rhof_bar[k]  += vtri_bar[k] * vtri_d[1].d[0] + vtni_bar[k] * vtni_d[1].d[0];
      ilami_bar[k] += vtri_bar[k] * vtri_d[1].d[1] + vtni_bar[k] * vtni_d[1].d[1];
    }
  }
}

__device__ __forceinline__ void rev_graupel_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* rho, const float* rg, const int* idx_bg, const float* ilamg, const float* dz,
    float* vtrg_bar, float* rhof_bar, float* ilamg_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rg[k] > r1)) {
      vtrg_bar[k + 1] += vtrg_bar[k]; vtrg_bar[k] = 0.0f;
    }
  }
  using D3 = adp_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    if (rg[k] > r1 && vtrg_bar[k] != 0.0f) {
      D3 rhof_d[2], rho_d[2], rg_d[2], rb_d[2], ilamg_d[2], dz_d[2], vtrg_d[2], vtng_d[2];
      bool lq[2]; lq[1] = true; int ib[2]; ib[1] = idx_bg[k];
      rhof_d[1] = adp_rt::df_seed<3>(rhof[k], 0);
      ilamg_d[1] = adp_rt::df_seed<3>(ilamg[k], 1);
      rho_d[1] = D3(rho[k]); rg_d[1] = D3(rg[k]); rb_d[1] = D3(0.0f); dz_d[1] = D3(dz[k]);
      vtrg_d[1] = D3(0.0f); vtng_d[1] = D3(0.0f);
      adp3::graupel_fallspeed(P, C, 1, rhof_d, rho_d, nullptr, lq, rg_d, rb_d, false, ib, ilamg_d, dz_d, vtrg_d, vtng_d, nullptr, nullptr);
      rhof_bar[k]  += vtrg_bar[k] * vtrg_d[1].d[0];
      ilamg_bar[k] += vtrg_bar[k] * vtrg_d[1].d[1];
    }
  }
}

__device__ __forceinline__ void rev_rain_fallspeed_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rhof, const float* rr, const float* ilamr, const float* dz,
    float* vtrr_bar, float* vtnr_bar, float* rhof_bar, float* ilamr_bar) {
  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rr[k] > r1)) {
      vtrr_bar[k + 1] += vtrr_bar[k]; vtrr_bar[k] = 0.0f;
      vtnr_bar[k + 1] += vtnr_bar[k]; vtnr_bar[k] = 0.0f;
    }
  }
  using D3 = adp_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    if (rr[k] > r1 && (vtrr_bar[k] != 0.0f || vtnr_bar[k] != 0.0f)) {
      D3 rhof_d[2], rr_d[2], ilamr_d[2], dz_d[2], vtrr_d[2], vtnr_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1] = adp_rt::df_seed<3>(rhof[k], 0);
      ilamr_d[1] = adp_rt::df_seed<3>(ilamr[k], 1);
      rr_d[1] = D3(rr[k]); dz_d[1] = D3(dz[k]);
      vtrr_d[1] = D3(0.0f); vtnr_d[1] = D3(0.0f);
      adp3::rain_fallspeed(P, C, 1, rhof_d, lq, rr_d, ilamr_d, dz_d, vtrr_d, vtnr_d, nullptr, nullptr);
      rhof_bar[k]  += vtrr_bar[k] * vtrr_d[1].d[0] + vtnr_bar[k] * vtnr_d[1].d[0];
      ilamr_bar[k] += vtrr_bar[k] * vtrr_d[1].d[1] + vtnr_bar[k] * vtnr_d[1].d[1];
    }
  }
}

__device__ __forceinline__ void rev_graupel_check_df3(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rho, const float* qg_in, const float* dqg_in,
    float* rho_bar, float* qg_bar, float* rg_bar, float* ilamg_bar, float* dqg_bar) {
  const float r1 = PS(r1);
  using D3 = adp_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    const float gq = qg_bar[k], gr = rg_bar[k], gi = ilamg_bar[k];
    rg_bar[k] = 0.0f; ilamg_bar[k] = 0.0f;
    if ((gq == 0.0f && gr == 0.0f && gi == 0.0f) || !(qg_in[k] + dqg_in[k] * C.global_dt > r1)) {
      qg_bar[k] = 0.0f; dqg_bar[k] = 0.0f;
      continue;
    }
    D3 rho_d[2], qg_d[2], dqg_d[2], rg_d[2], ng_d[2], rb_d[2], ngt_d[2], qbt_d[2], ilamg_d[2], mvd_d[2];
    bool lq[2]; int ib[2]; lq[1] = false; ib[1] = PI(idx_bg1);
    rho_d[1] = adp_rt::df_seed<3>(rho[k], 0);
    qg_d[1]  = adp_rt::df_seed<3>(qg_in[k], 1);
    dqg_d[1] = adp_rt::df_seed<3>(dqg_in[k], 2);
    adp3::graupel_check_and_update(P, C, 1, rho_d, lq, qg_d, nullptr, nullptr, rg_d, ng_d, rb_d, ib, dqg_d, ngt_d, qbt_d, ilamg_d, mvd_d);
    rho_bar[k] += gq * qg_d[1].d[0] + gr * rg_d[1].d[0] + gi * ilamg_d[1].d[0];
    qg_bar[k]   = gq * qg_d[1].d[1] + gr * rg_d[1].d[1] + gi * ilamg_d[1].d[1];
    dqg_bar[k]  = gq * qg_d[1].d[2] + gr * rg_d[1].d[2] + gi * ilamg_d[1].d[2];
  }
}

__device__ __forceinline__ void rev_rain_check_df5(
    const TempoParams& P, const TempoCtx& C, int nz,
    const float* rho, const float* qr_in, const float* nrq_in, const float* dqr_in, const float* dnr_in,
    float* rho_bar, float* qr_bar, float* nrq_bar, float* rr_bar, float* nr_bar, float* ilamr_bar,
    float* dqr_bar, float* dnr_bar) {
  const float r1 = PS(r1);
  using D5 = adp_rt::DF32<5>;
  for (int k = 1; k <= nz; ++k) {
    const float gq = qr_bar[k], gnq = nrq_bar[k], gr = rr_bar[k], gn = nr_bar[k], gi = ilamr_bar[k];
    rr_bar[k] = 0.0f; nr_bar[k] = 0.0f; ilamr_bar[k] = 0.0f;
    if ((gq == 0.0f && gnq == 0.0f && gr == 0.0f && gn == 0.0f && gi == 0.0f) || !(qr_in[k] + dqr_in[k] * C.global_dt > r1)) {
      qr_bar[k] = 0.0f; nrq_bar[k] = 0.0f; dqr_bar[k] = 0.0f; dnr_bar[k] = 0.0f;
      continue;
    }
    D5 rho_d[2], qr_d[2], nrq_d[2], dqr_d[2], dnr_d[2], rr_d[2], nr_d[2], ilamr_d[2], mvd_d[2];
    bool lq[2]; lq[1] = false;
    rho_d[1] = adp_rt::df_seed<5>(rho[k], 0);
    qr_d[1]  = adp_rt::df_seed<5>(qr_in[k], 1);
    nrq_d[1] = adp_rt::df_seed<5>(nrq_in[k], 2);
    dqr_d[1] = adp_rt::df_seed<5>(dqr_in[k], 3);
    dnr_d[1] = adp_rt::df_seed<5>(dnr_in[k], 4);
    adp5::rain_check_and_update(P, C, 1, rho_d, lq, qr_d, nrq_d, rr_d, nr_d, dqr_d, dnr_d, ilamr_d, mvd_d);
    rho_bar[k] += gq * qr_d[1].d[0] + gnq * nrq_d[1].d[0] + gr * rr_d[1].d[0] + gn * nr_d[1].d[0] + gi * ilamr_d[1].d[0];
    qr_bar[k]   = gq * qr_d[1].d[1] + gnq * nrq_d[1].d[1] + gr * rr_d[1].d[1] + gn * nr_d[1].d[1] + gi * ilamr_d[1].d[1];
    nrq_bar[k]  = gq * qr_d[1].d[2] + gnq * nrq_d[1].d[2] + gr * rr_d[1].d[2] + gn * nr_d[1].d[2] + gi * ilamr_d[1].d[2];
    dqr_bar[k]  = gq * qr_d[1].d[3] + gnq * nrq_d[1].d[3] + gr * rr_d[1].d[3] + gn * nr_d[1].d[3] + gi * ilamr_d[1].d[3];
    dnr_bar[k]  = gq * qr_d[1].d[4] + gnq * nrq_d[1].d[4] + gr * rr_d[1].d[4] + gn * nr_d[1].d[4] + gi * ilamr_d[1].d[4];
  }
}

__device__ __forceinline__ void rev_sl_sedi_step(
    const TempoParams& P, const TempoCtx& C, int nz, ads_ad::TempoWork& W,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, bool has_precip,
    float* xr_bar, const float* dq_bar, float precip_bar,
    float* vt_bar, float* dz_bar, float* rho_bar) {
  MiniTapeCtx& M = g_mt[threadIdx.x];
  M.reset(4 * nz);
  using ARf = ads_rt::ARf;
  ARf xr[TEMPO_NZP], vt[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], xten[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    xr[k]   = MK_LEAF(xr_in[k],  0 * nz + k);
    dz[k]   = MK_LEAF(dz_in[k],  1 * nz + k);
    rho[k]  = MK_LEAF(rho_in[k], 2 * nz + k);
    vt[k]   = MK_LEAF(vt_in[k],  3 * nz + k);
    xten[k] = ARf(0.0f);
  }
  vt[nz + 1] = ARf(0.0f);
  ARf p_inc(0.0f);
  ads_ad::semilagrangian_sedimentation(P, C, nz, W, dz, rho, xr, xten, vt, steps, ARf(limit), has_precip ? &p_inc : nullptr);
  if (M.ovf) return;
  M.zero_av();
  for (int k = 1; k <= nz; ++k) {
    if (xr[k].i)   M.av_at((unsigned)xr[k].i)   += xr_bar[k];
    if (xten[k].i) M.av_at((unsigned)xten[k].i) += dq_bar[k];
  }
  if (has_precip && p_inc.i) M.av_at((unsigned)p_inc.i) += precip_bar;
  M.sweep_reverse();
  for (int k = 1; k <= nz; ++k) {
    xr_bar[k]   = M.av_at((unsigned)(0 * nz + k));
    dz_bar[k]  += M.av_at((unsigned)(1 * nz + k));
    rho_bar[k] += M.av_at((unsigned)(2 * nz + k));
    vt_bar[k]  += M.av_at((unsigned)(3 * nz + k));
  }
}

#define EUL_CKPT_STRIDE 8
#define EUL_MAX_CKPT 8

// 1a) Cloud passthrough
extern "C" __global__ void tempo_f32_sedi_cloud_pass_ad(
    int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ybbar_buf, float* __restrict__ yabar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) return;
  yabar_buf[(long long)YA_QC_A  * ntot + idx] += ybbar_buf[(long long)YB_QC_B    * ntot + idx];
  yabar_buf[(long long)YA_NCTEN * ntot + idx] += ybbar_buf[(long long)YB_NCTEN_B * ntot + idx];
}

// 1b) Compact Active-Cloud sedimentation AD: ZERO-TAPE!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_cloud_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  const long long ntot = (long long)nz * ncol;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float nt_c_l = PS(nt_c_l), nt_c_min = PS(nt_c_min), r1 = PS(r1);
  bool l_qc[TEMPO_NZP];
  float dz[TEMPO_NZP], w1d[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rc[TEMPO_NZP], nc[TEMPO_NZP], ilamc[TEMPO_NZP];
  float vtrc[TEMPO_NZP], vtnc[TEMPO_NZP], qc_bar[TEMPO_NZP], ncten_bar[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rc_bar[TEMPO_NZP], nc_bar[TEMPO_NZP], vtrc_bar[TEMPO_NZP], vtnc_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtrc[k] = vtnc[k] = vtrc_bar[k] = vtnc_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qc[k] = (flags_buf[idx] & FL_LQCA) != 0;
    dz[k] = x_in[3 * ntot + idx]; w1d[k] = x_in[2 * ntot + idx];
    rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rc[k] = ya_buf[(long long)YA_RC * ntot + idx]; nc[k] = l_qc[k] ? nt_c_l : nt_c_min;
    ilamc[k] = ya_buf[(long long)YA_ILAMC * ntot + idx];
    qc_bar[k] = ybbar_buf[(long long)YB_QC_B * ntot + idx];
    ncten_bar[k] = ybbar_buf[(long long)YB_NCTEN_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rc_bar[k] = nc_bar[k] = 0.0f;
  }
  int ktop_sedi = 1;
  ads_f::cloud_fallspeed(P, C, nz, rhof, w1d, l_qc, rc, nc, ilamc, dz, vtrc, vtnc, &ktop_sedi);
  rev_euler_sedi_df7(P, C, nz, nc, vtnc, dz, rho, PS(r2), 1, ktop_sedi, false, 1.0f, nc_bar, ncten_bar, 0.0f, vtnc_bar, dz_bar, rho_bar);
  rev_euler_sedi_df7(P, C, nz, rc, vtrc, dz, rho, r1, 1, ktop_sedi, true, C.global_dt, rc_bar, qc_bar, sfcbar_raw_buf[(long long)SFC_CLOUD * ncol + c], vtrc_bar, dz_bar, rho_bar);

  using D3 = adp_rt::DF32<3>;
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO * ntot + idx]   += rho_bar[k];
    yabar_buf[(long long)YA_RC  * ntot + idx]   += rc_bar[k];
    if (k <= ktop_sedi && rc[k] > r1 && w1d[k] < 0.1f && (vtrc_bar[k] != 0.0f || vtnc_bar[k] != 0.0f)) {
      D3 rhof_d[2], w_d[2], rc_d[2], nc_d[2], ilamc_d[2], dz_d[2], vtrc_d[2], vtnc_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1] = adp_rt::df_seed<3>(rhof[k], 0);
      ilamc_d[1] = adp_rt::df_seed<3>(ilamc[k], 1);
      w_d[1] = D3(w1d[k]); rc_d[1] = D3(rc[k]); nc_d[1] = D3(nc[k]); dz_d[1] = D3(dz[k]);
      vtrc_d[1] = D3(0.0f); vtnc_d[1] = D3(0.0f);
      int ku = 1;
      adp3::cloud_fallspeed(P, C, 1, rhof_d, w_d, lq, rc_d, nc_d, ilamc_d, dz_d, vtrc_d, vtnc_d, &ku);
      yabar_buf[(long long)YA_RHOF  * ntot + idx] += vtrc_bar[k] * vtrc_d[1].d[0] + vtnc_bar[k] * vtnc_d[1].d[0];
      yabar_buf[(long long)YA_ILAMC * ntot + idx] += vtrc_bar[k] * vtrc_d[1].d[1] + vtnc_bar[k] * vtnc_d[1].d[1];
    }
  }
}

// 2) Ice sedimentation AD: 100% ZERO-TAPE inlined 2-color DF32<7> (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_ice_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qi = false;
  bool l_qi[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qi[k] = (flags_buf[idx] & FL_LQIA) != 0;
    if (l_qi[k]) any_qi = true;
    yabar_buf[(long long)YA_QI_A  * ntot + idx] += ybbar_buf[(long long)YB_QI_B * ntot + idx];
    yabar_buf[(long long)YA_NI_AQ * ntot + idx] += ybbar_buf[(long long)YB_NI_B * ntot + idx];
  }
  if (!any_qi) return;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], ri[TEMPO_NZP], ni[TEMPO_NZP], ilami[TEMPO_NZP];
  float vtri[TEMPO_NZP], vtni[TEMPO_NZP], qi_bar[TEMPO_NZP], ni_bar_q[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], ilami_bar[TEMPO_NZP];
  float ri_bar[TEMPO_NZP], ni_bar[TEMPO_NZP], vtri_bar[TEMPO_NZP], vtni_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtri[k] = vtni[k] = vtri_bar[k] = vtni_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    ri[k] = ya_buf[(long long)YA_RI * ntot + idx]; ni[k] = ya_buf[(long long)YA_NI * ntot + idx];
    ilami[k] = ya_buf[(long long)YA_ILAMI * ntot + idx];
    qi_bar[k] = ybbar_buf[(long long)YB_QI_B * ntot + idx];
    ni_bar_q[k] = ybbar_buf[(long long)YB_NI_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = ilami_bar[k] = ri_bar[k] = ni_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::ice_fallspeed(P, C, nz, rhof, l_qi, ri, ilami, dz, vtri, vtni, &substeps_sedi, &ktop_sedi);

  float ri_ck[EUL_MAX_CKPT][TEMPO_NZP], ni_ck[EUL_MAX_CKPT][TEMPO_NZP];
  float ri_w[TEMPO_NZP], ni_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_unused[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { ri_w[k] = ri[k]; ni_w[k] = ni[k]; d_unused[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT) {
      int bi = n / EUL_CKPT_STRIDE;
      for (int k = 1; k <= nz; ++k) { ri_ck[bi][k] = ri_w[k]; ni_ck[bi][k] = ni_w[k]; }
    }
    ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
  }
  const float ice_pbar = sfcbar_raw_buf[(long long)SFC_ICE * ncol + c];
  float ri_seg[EUL_CKPT_STRIDE][TEMPO_NZP], ni_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) { ri_w[k] = ri_ck[use_bi][k]; ni_w[k] = ni_ck[use_bi][k]; }
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) { ri_seg[s][k] = ri_w[k]; ni_seg[s][k] = ni_w[k]; }
      ads_f::sedimentation(P, C, nz, ri_w, vtri, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, ni_w, vtni, dz, rho, d_unused, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, ni_seg[s], vtni, dz, rho, PS(r2), substeps_sedi, ktop_sedi, false, C.global_dt, ni_bar, ni_bar_q, 0.0f, vtni_bar, dz_bar, rho_bar);
      rev_euler_sedi_df7(P, C, nz, ri_seg[s], vtri, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true,  C.global_dt, ri_bar, qi_bar, ice_pbar, vtri_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_ice_fallspeed_df3(P, C, nz, rhof, ri, ilami, dz, vtri_bar, vtni_bar, rhof_bar, ilami_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_RI    * ntot + idx] += ri_bar[k];
    yabar_buf[(long long)YA_NI    * ntot + idx] += ni_bar[k];
    yabar_buf[(long long)YA_ILAMI * ntot + idx] += ilami_bar[k];
  }
}

// 3) Snow sedimentation AD: 100% ZERO-TAPE inlined 2-color DF32<7> + pointwise snow_fallspeed (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_snow_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yb_buf,
    const unsigned short* __restrict__ flags_buf,
    float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qs = false;
  bool l_qs[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qs[k] = (flags_buf[idx] & FL_LQSA) != 0;
    if (l_qs[k]) any_qs = true;
    yabar_buf[(long long)YA_QS_A * ntot + idx] += ybbar_buf[(long long)YB_QS_B * ntot + idx];
    ybbar_buf[(long long)YB_RR_B   * ntot + idx] = 0.0f;
    ybbar_buf[(long long)YB_VTRR_B * ntot + idx] = 0.0f;
  }
  if (!any_qs) return;

  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rs[TEMPO_NZP];
  float smob[TEMPO_NZP], smoc[TEMPO_NZP], vtboost[TEMPO_NZP], prr_sml_f[TEMPO_NZP], rr_b[TEMPO_NZP], vtrr_b[TEMPO_NZP];
  float vtrs[TEMPO_NZP], qs_bar[TEMPO_NZP], dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rs_bar[TEMPO_NZP], vtrs_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 1; ++k) { vtrs[k] = vtrs_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    const unsigned short fl = flags_buf[idx];
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx]; rs[k] = ya_buf[(long long)YA_RS * ntot + idx];
    smob[k] = ya_buf[(long long)YA_SMOB * ntot + idx]; smoc[k] = ya_buf[(long long)YA_SMOC * ntot + idx];
    vtboost[k] = ya_buf[(long long)YA_VTBOOST * ntot + idx];
    prr_sml_f[k] = (fl & FL_SMLPOS) ? 1.0f : 0.0f;
    rr_b[k] = yb_buf[(long long)YB_RR_B * ntot + idx];
    vtrr_b[k] = yb_buf[(long long)YB_VTRR_B * ntot + idx];
    qs_bar[k] = ybbar_buf[(long long)YB_QS_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rs_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::snow_fallspeed(P, C, nz, rhof, l_qs, rs, prr_sml_f, smob, smoc, rr_b, vtrr_b, dz, vtrs, vtboost, &substeps_sedi, &ktop_sedi);

  float rs_ck[EUL_MAX_CKPT][TEMPO_NZP], rs_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_unused[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rs_w[k] = rs[k]; d_unused[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT) {
      int bi = n / EUL_CKPT_STRIDE;
      for (int k = 1; k <= nz; ++k) rs_ck[bi][k] = rs_w[k];
    }
    ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
  }
  const float snow_pbar = sfcbar_raw_buf[(long long)SFC_SNOW * ncol + c];
  float rs_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) rs_w[k] = rs_ck[use_bi][k];
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) rs_seg[s][k] = rs_w[k];
      ads_f::sedimentation(P, C, nz, rs_w, vtrs, dz, rho, d_unused, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, rs_seg[s], vtrs, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true, C.global_dt, rs_bar, qs_bar, snow_pbar, vtrs_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }

  const float r1 = PS(r1);
  for (int k = 1; k <= nz; ++k) {
    if (!(rs[k] > r1)) {
      vtrs_bar[k + 1] += vtrs_bar[k];
      vtrs_bar[k] = 0.0f;
    }
  }
  using D7 = adp_rt::DF32<7>;
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO * ntot + idx]   += rho_bar[k];
    yabar_buf[(long long)YA_RS  * ntot + idx]   += rs_bar[k];
    const float gv = vtrs_bar[k];
    if (rs[k] > r1 && gv != 0.0f) {
      D7 rhof_d[2], rs_d[2], smob_d[2], smoc_d[2], vtb_d[2], rrb_d[2], vtrrb_d[2], psml_d[2], dz_d[2], vtrs_d[2];
      bool lq[2]; lq[1] = true;
      rhof_d[1]  = adp_rt::df_seed<7>(rhof[k],    0);
      rs_d[1]    = adp_rt::df_seed<7>(rs[k],      1);
      smob_d[1]  = adp_rt::df_seed<7>(smob[k],    2);
      smoc_d[1]  = adp_rt::df_seed<7>(smoc[k],    3);
      vtb_d[1]   = adp_rt::df_seed<7>(vtboost[k], 4);
      rrb_d[1]   = adp_rt::df_seed<7>(rr_b[k],    5);
      vtrrb_d[1] = adp_rt::df_seed<7>(vtrr_b[k],  6);
      psml_d[1]  = D7(prr_sml_f[k]); dz_d[1] = D7(dz[k]); vtrs_d[1] = D7(0.0f);
      ads_df7::snow_fallspeed(P, C, 1, rhof_d, lq, rs_d, psml_d, smob_d, smoc_d, rrb_d, vtrrb_d, dz_d, vtrs_d, vtb_d, nullptr, nullptr);
      yabar_buf[(long long)YA_RHOF    * ntot + idx] += gv * vtrs_d[1].d[0];
      yabar_buf[(long long)YA_RS      * ntot + idx] += gv * vtrs_d[1].d[1];
      yabar_buf[(long long)YA_SMOB    * ntot + idx] += gv * vtrs_d[1].d[2];
      yabar_buf[(long long)YA_SMOC    * ntot + idx] += gv * vtrs_d[1].d[3];
      yabar_buf[(long long)YA_VTBOOST * ntot + idx] += gv * vtrs_d[1].d[4];
      ybbar_buf[(long long)YB_RR_B    * ntot + idx]  = gv * vtrs_d[1].d[5];
      ybbar_buf[(long long)YB_VTRR_B  * ntot + idx]  = gv * vtrs_d[1].d[6];
    }
  }
}

// The sub-step depth of the scratch (max_sub) is sized by the launcher from the deepest column
// the forward run recorded (col_sub_g / col_sub_r). A column whose tape or depth still does not
// fit returns before any global write and is marked in col_retry; the launcher reruns only those
// columns with a larger tape, so every column is completed.
__device__ __forceinline__ long long sl_ck_idx(int max_sub, int tid, int nslots, int nz1, int slot, int s, int k) {
  const long long warp = (long long)(tid >> 5);
  const int lane = tid & 31;
  return (((warp * (long long)nslots + slot) * max_sub + s) * nz1 + (k - 1)) * 32LL + lane;
}

// 4a) Dedicated Graupel SL AD kernel: substeps==1 ZERO-sl_ck fast path + packed 1-word ARf (sorted by substeps)!
extern "C" __global__ void __launch_bounds__(SEDI_BLOCK) tempo_f32_sedi_graupel_sl_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int i0, int nchunk,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out,
    float* __restrict__ sl_ck,
    unsigned* __restrict__ tag_buf, float* __restrict__ p_buf, float* __restrict__ av_buf,
    int slab_ops, int slab_p, int slab_av, int sl_max_sub,
    int* __restrict__ col_retry, int* __restrict__ ovf_flag) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nchunk) return;
  const int c = active_cols[i0 + tid];
  if (!did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qg = false;
  bool l_qg[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qg[k] = (flags_buf[idx] & FL_LQGA) != 0;
    if (l_qg[k]) any_qg = true;
  }
  if (!any_qg) {
    for (int k = 1; k <= nz; ++k) {
      const long long idx = (long long)(k - 1) * ncol + c;
      yabar_buf[(long long)YA_QG_A * ntot + idx] += ybbar_buf[(long long)YB_QG_B * ntot + idx];
    }
    return;
  }

  g_mt[threadIdx.x].bind(tag_buf, p_buf, av_buf, slab_ops, slab_p, slab_av, tid);
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP];
  float qg_c[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP], vtrg[TEMPO_NZP], vtng[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP];
  float qg_bar[TEMPO_NZP], rg_bar[TEMPO_NZP], ilamg_bar[TEMPO_NZP], vtrg_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = vtng[k] = vtrg_bar[k] = 0.0f; idx_bg[k] = PI(idx_bg1); }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    qg_c[k] = ya_buf[(long long)YA_QG_A * ntot + idx];
    rg[k] = ya_buf[(long long)YA_RG * ntot + idx]; ilamg[k] = ya_buf[(long long)YA_ILAMG * ntot + idx];
    qg_bar[k] = ybbar_buf[(long long)YB_QG_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = rg_bar[k] = ilamg_bar[k] = 0.0f;
  }

  float rb[TEMPO_NZP];
  int ktop_sedi = 1, substeps_sedi = 1;
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  ads_f::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz, vtrg, vtng, &substeps_sedi, &ktop_sedi);
  substeps_sedi = ads_f::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
  if (substeps_sedi > sl_max_sub) { atomicMax(ovf_flag, 1000000 + substeps_sedi); col_retry[c] = 1; return; }

  const float gp_bar = sfcbar_raw_buf[(long long)SFC_GRAUPEL * ncol + c];
  ads_ad::TempoWork Wa;

  if (substeps_sedi == 1) {
    // ZERO-sl_ck fast path!
    float rg_w[TEMPO_NZP], dqg_s[TEMPO_NZP], dqg_bar[TEMPO_NZP];
    {
      ads_f::TempoWork Wf;
      for (int k = 1; k <= nz; ++k) { rg_w[k] = rg[k]; dqg_s[k] = 0.0f; }
      float p_un = 0.0f;
      ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, rg_w, dqg_s, vtrg, 1, PS(r1), &p_un);
    }
    rev_graupel_check_df3(P, C, nz, rho, qg_c, dqg_s, rho_bar, qg_bar, rg_bar, ilamg_bar, dqg_bar);
    rev_sl_sedi_step(P, C, nz, Wa, rg, vtrg, dz, rho, PS(r1), 1, true, rg_bar, dqg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
  } else {
    float rg_init[TEMPO_NZP], ilamg_init[TEMPO_NZP];
    for (int k = 1; k <= nz; ++k) { rg_init[k] = rg[k]; ilamg_init[k] = ilamg[k]; }
    {
      ads_f::TempoWork Wf;
      float ng[TEMPO_NZP], ngten[TEMPO_NZP], qbten[TEMPO_NZP], mvd_g[TEMPO_NZP], dqg_s[TEMPO_NZP], dqg_tmp[TEMPO_NZP];
      float p_un = 0.0f;
      for (int s = 0; s < substeps_sedi; ++s) {
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 0, s, k)] = qg_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 1, s, k)] = rg[k];
          dqg_s[k] = 0.0f;
        }
        for (int k = 1; k <= nz1; ++k) sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 3, s, k)] = vtrg[k];
        ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, rg, dqg_s, vtrg, substeps_sedi, PS(r1), &p_un);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 2, s, k)] = dqg_s[k];
          dqg_tmp[k] = dqg_s[k];
        }
        ads_f::graupel_check_and_update(P, C, nz, rho, l_qg, qg_c, nullptr, nullptr, rg, ng, rb, idx_bg, dqg_tmp, ngten, qbten, ilamg, mvd_g);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 4, s, k)] = rg[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 5, s, k)] = ilamg[k];
        }
        if (s + 1 < substeps_sedi) {
          for (int k = 1; k <= nz1; ++k) { vtrg[k] = 0.0f; vtng[k] = 0.0f; }
          ads_f::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz, vtrg, vtng, nullptr, nullptr);
        }
      }
    }
    float qg_s[TEMPO_NZP], rg_s[TEMPO_NZP], dqg_s[TEMPO_NZP], vtrg_s[TEMPO_NZP], dqg_bar[TEMPO_NZP];
    for (int s = substeps_sedi - 1; s >= 0; --s) {
      if (s + 1 < substeps_sedi) {
        for (int k = 1; k <= nz; ++k) {
          rg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 4, s, k)];
          ilamg[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 5, s, k)];
        }
        rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg_s, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
        for (int k = 1; k <= nz1; ++k) vtrg_bar[k] = 0.0f;
      }
      for (int k = 1; k <= nz; ++k) {
        qg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 0, s, k)];
        rg_s[k]  = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 1, s, k)];
        dqg_s[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 2, s, k)];
      }
      for (int k = 1; k <= nz1; ++k) vtrg_s[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 6, nz1, 3, s, k)];
      rev_graupel_check_df3(P, C, nz, rho, qg_s, dqg_s, rho_bar, qg_bar, rg_bar, ilamg_bar, dqg_bar);
      rev_sl_sedi_step(P, C, nz, Wa, rg_s, vtrg_s, dz, rho, PS(r1), substeps_sedi, true, rg_bar, dqg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    }
    rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg_init, idx_bg, ilamg_init, dz, vtrg_bar, rhof_bar, ilamg_bar);
  }

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_QG_A  * ntot + idx] += qg_bar[k];
    yabar_buf[(long long)YA_RG    * ntot + idx] += rg_bar[k];
    yabar_buf[(long long)YA_ILAMG * ntot + idx] += ilamg_bar[k];
  }
}

// 4b) Graupel Eulerian fallback AD (zero-tape!)
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_graupel_eul_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol || !did_micro[c]) return;
  const long long ntot = (long long)nz * ncol;
  bool any_qg = false; bool l_qg[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qg[k] = (flags_buf[idx] & FL_LQGA) != 0;
    if (l_qg[k]) any_qg = true;
    yabar_buf[(long long)YA_QG_A * ntot + idx] += ybbar_buf[(long long)YB_QG_B * ntot + idx];
  }
  if (!any_qg) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rg[TEMPO_NZP], ilamg[TEMPO_NZP], vtrg[TEMPO_NZP], vtng[TEMPO_NZP], rb[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], qg_bar[TEMPO_NZP], rg_bar[TEMPO_NZP], ilamg_bar[TEMPO_NZP], vtrg_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrg[k] = vtng[k] = vtrg_bar[k] = 0.0f; idx_bg[k] = PI(idx_bg1); }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rg[k] = ya_buf[(long long)YA_RG * ntot + idx]; ilamg[k] = ya_buf[(long long)YA_ILAMG * ntot + idx];
    qg_bar[k] = ybbar_buf[(long long)YB_QG_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = rg_bar[k] = ilamg_bar[k] = 0.0f;
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::graupel_fallspeed(P, C, nz, rhof, rho, nullptr, l_qg, rg, rb, false, idx_bg, ilamg, dz, vtrg, vtng, &substeps_sedi, &ktop_sedi);
  float rg_ck[EUL_MAX_CKPT][TEMPO_NZP], rg_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_un[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rg_w[k] = rg[k]; d_un[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT)
      for (int k = 1; k <= nz; ++k) rg_ck[n / EUL_CKPT_STRIDE][k] = rg_w[k];
    ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
  }
  const float gp_bar = sfcbar_raw_buf[(long long)SFC_GRAUPEL * ncol + c];
  float rg_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) rg_w[k] = rg_ck[use_bi][k];
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) rg_seg[s][k] = rg_w[k];
      ads_f::sedimentation(P, C, nz, rg_w, vtrg, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, rg_seg[s], vtrg, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true, C.global_dt, rg_bar, qg_bar, gp_bar, vtrg_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_graupel_fallspeed_df3(P, C, nz, rhof, rho, rg, idx_bg, ilamg, dz, vtrg_bar, rhof_bar, ilamg_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_RG    * ntot + idx] += rg_bar[k];
    yabar_buf[(long long)YA_ILAMG * ntot + idx] += ilamg_bar[k];
  }
}

// 5a) Dry-rain passthrough
extern "C" __global__ void tempo_f32_sedi_rain_dry_ad(
    int nz, int ncol,
    const unsigned char* __restrict__ did_micro, const unsigned char* __restrict__ col_any_qr,
    const float* __restrict__ ybbar_buf, float* __restrict__ yabar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c] || col_any_qr[c]) return;
  yabar_buf[(long long)YA_QR_A  * ntot + idx] += ybbar_buf[(long long)YB_QR_B * ntot + idx];
  yabar_buf[(long long)YA_NR_AQ * ntot + idx] += ybbar_buf[(long long)YB_NR_B * ntot + idx];
  yabar_buf[(long long)YA_RR    * ntot + idx] += ybbar_buf[(long long)YB_RR_B * ntot + idx];
}

// 5b) Dedicated Compact Active-Rain SL AD kernel: substeps==1 ZERO-sl_ck + packed 1-word ARf!
extern "C" __global__ void __launch_bounds__(SEDI_BLOCK) tempo_f32_sedi_rain_sl_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int i0, int nchunk,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out,
    float* __restrict__ sl_ck,
    unsigned* __restrict__ tag_buf, float* __restrict__ p_buf, float* __restrict__ av_buf,
    int slab_ops, int slab_p, int slab_av, int sl_max_sub,
    int* __restrict__ col_retry, int* __restrict__ ovf_flag) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= nchunk) return;
  const int c = active_cols[i0 + tid];
  const long long ntot = (long long)nz * ncol;

  g_mt[threadIdx.x].bind(tag_buf, p_buf, av_buf, slab_ops, slab_p, slab_av, tid);
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  bool l_qr[TEMPO_NZP];
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP];
  float qr_c[TEMPO_NZP], nr_c[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP];
  float vtrr[TEMPO_NZP], vtnr[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP];
  float qr_bar[TEMPO_NZP], nr_q_bar[TEMPO_NZP], rr_bar[TEMPO_NZP], nr_bar[TEMPO_NZP], ilamr_bar[TEMPO_NZP];
  float vtrr_bar[TEMPO_NZP], vtnr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = vtnr[k] = vtrr_bar[k] = vtnr_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qr[k] = (flags_buf[idx] & FL_LQRA) != 0;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx];
    rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    qr_c[k] = ya_buf[(long long)YA_QR_A * ntot + idx]; nr_c[k] = ya_buf[(long long)YA_NR_AQ * ntot + idx];
    rr[k] = ya_buf[(long long)YA_RR * ntot + idx]; nr[k] = ya_buf[(long long)YA_NR * ntot + idx];
    ilamr[k] = ya_buf[(long long)YA_ILAMR * ntot + idx];
    qr_bar[k]   = ybbar_buf[(long long)YB_QR_B   * ntot + idx];
    nr_q_bar[k] = ybbar_buf[(long long)YB_NR_B   * ntot + idx];
    rr_bar[k]   = ybbar_buf[(long long)YB_RR_B   * ntot + idx];
    vtrr_bar[k] = ybbar_buf[(long long)YB_VTRR_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = nr_bar[k] = ilamr_bar[k] = 0.0f;
  }

  int ktop_sedi = 1, substeps_sedi = 1;
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  ads_f::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, &substeps_sedi, &ktop_sedi);
  substeps_sedi = ads_f::imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
  if (substeps_sedi > sl_max_sub) { atomicMax(ovf_flag, 1000000 + substeps_sedi); col_retry[c] = 1; return; }

  const float rp_bar = sfcbar_raw_buf[(long long)SFC_RAIN * ncol + c];
  ads_ad::TempoWork Wa;

  if (substeps_sedi == 1) {
    // ZERO-sl_ck fast path!
    float rr_w[TEMPO_NZP], nr_w[TEMPO_NZP], dqr_s[TEMPO_NZP], dnr_s[TEMPO_NZP];
    float rr_post[TEMPO_NZP], ilamr_post[TEMPO_NZP], dqr_bar[TEMPO_NZP], dnr_bar[TEMPO_NZP];
    {
      ads_f::TempoWork Wf;
      float qr_t[TEMPO_NZP], nrq_t[TEMPO_NZP], dqr_t[TEMPO_NZP], dnr_t[TEMPO_NZP], nr_p[TEMPO_NZP], mvd_r[TEMPO_NZP];
      for (int k = 1; k <= nz; ++k) {
        rr_w[k] = rr[k]; nr_w[k] = nr[k]; dqr_s[k] = 0.0f; dnr_s[k] = 0.0f;
        qr_t[k] = qr_c[k]; nrq_t[k] = nr_c[k];
      }
      float p_un = 0.0f;
      ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, rr_w, dqr_s, vtrr, 1, PS(r1), &p_un);
      ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, nr_w, dnr_s, vtnr, 1, PS(r2), nullptr);
      for (int k = 1; k <= nz; ++k) { dqr_t[k] = dqr_s[k]; dnr_t[k] = dnr_s[k]; }
      ads_f::rain_check_and_update(P, C, nz, rho, l_qr, qr_t, nrq_t, rr_post, nr_p, dqr_t, dnr_t, ilamr_post, mvd_r);
    }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr_post, ilamr_post, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
    for (int k = 1; k <= nz1; ++k) { vtrr_bar[k] = 0.0f; vtnr_bar[k] = 0.0f; }
    rev_rain_check_df5(P, C, nz, rho, qr_c, nr_c, dqr_s, dnr_s, rho_bar, qr_bar, nr_q_bar, rr_bar, nr_bar, ilamr_bar, dqr_bar, dnr_bar);
    rev_sl_sedi_step(P, C, nz, Wa, nr, vtnr, dz, rho, PS(r2), 1, false, nr_bar, dnr_bar, 0.0f, vtnr_bar, dz_bar, rho_bar);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_sl_sedi_step(P, C, nz, Wa, rr, vtrr, dz, rho, PS(r1), 1, true,  rr_bar, dqr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar);
    if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr, ilamr, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  } else {
    float rr_init[TEMPO_NZP], ilamr_init[TEMPO_NZP];
    for (int k = 1; k <= nz; ++k) { rr_init[k] = rr[k]; ilamr_init[k] = ilamr[k]; }
    {
      ads_f::TempoWork Wf;
      float mvd_r[TEMPO_NZP], dqr_s[TEMPO_NZP], dnr_s[TEMPO_NZP], dqr_tmp[TEMPO_NZP], dnr_tmp[TEMPO_NZP];
      float p_un = 0.0f;
      for (int s = 0; s < substeps_sedi; ++s) {
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 0, s, k)] = qr_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 1, s, k)] = nr_c[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 2, s, k)] = rr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 3, s, k)] = nr[k];
          dqr_s[k] = 0.0f; dnr_s[k] = 0.0f;
        }
        for (int k = 1; k <= nz1; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 6, s, k)] = vtrr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 7, s, k)] = vtnr[k];
        }
        ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, rr, dqr_s, vtrr, substeps_sedi, PS(r1), &p_un);
        ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz, rho, nr, dnr_s, vtnr, substeps_sedi, PS(r2), nullptr);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 4, s, k)] = dqr_s[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 5, s, k)] = dnr_s[k];
          dqr_tmp[k] = dqr_s[k]; dnr_tmp[k] = dnr_s[k];
        }
        for (int k = 1; k <= nz1; ++k) { vtrr[k] = 0.0f; vtnr[k] = 0.0f; }
        ads_f::rain_check_and_update(P, C, nz, rho, l_qr, qr_c, nr_c, rr, nr, dqr_tmp, dnr_tmp, ilamr, mvd_r);
        for (int k = 1; k <= nz; ++k) {
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 8, s, k)] = rr[k];
          sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 9, s, k)] = ilamr[k];
        }
        ads_f::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, nullptr, nullptr);
      }
    }
    float a0[TEMPO_NZP], a1[TEMPO_NZP], a2[TEMPO_NZP], a3[TEMPO_NZP], dqr_bar[TEMPO_NZP], dnr_bar[TEMPO_NZP];
    for (int s = substeps_sedi - 1; s >= 0; --s) {
      for (int k = 1; k <= nz; ++k) {
        a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 8, s, k)];
        a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 9, s, k)];
      }
      rev_rain_fallspeed_df3(P, C, nz, rhof, a0, a1, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
      for (int k = 1; k <= nz1; ++k) { vtrr_bar[k] = 0.0f; vtnr_bar[k] = 0.0f; }

      for (int k = 1; k <= nz; ++k) {
        a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 0, s, k)];
        a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 1, s, k)];
        a2[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 4, s, k)];
        a3[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 5, s, k)];
      }
      rev_rain_check_df5(P, C, nz, rho, a0, a1, a2, a3, rho_bar, qr_bar, nr_q_bar, rr_bar, nr_bar, ilamr_bar, dqr_bar, dnr_bar);

      for (int k = 1; k <= nz; ++k) a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 3, s, k)];
      for (int k = 1; k <= nz1; ++k) a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 7, s, k)];
      rev_sl_sedi_step(P, C, nz, Wa, a0, a1, dz, rho, PS(r2), substeps_sedi, false, nr_bar, dnr_bar, 0.0f, vtnr_bar, dz_bar, rho_bar);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }

      for (int k = 1; k <= nz; ++k) a0[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 2, s, k)];
      for (int k = 1; k <= nz1; ++k) a1[k] = sl_ck[sl_ck_idx(sl_max_sub, tid, 10, nz1, 6, s, k)];
      rev_sl_sedi_step(P, C, nz, Wa, a0, a1, dz, rho, PS(r1), substeps_sedi, true,  rr_bar, dqr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar);
      if (g_mt[threadIdx.x].ovf) { atomicMax(ovf_flag, g_mt[threadIdx.x].n); col_retry[c] = 1; return; }
    }
    rev_rain_fallspeed_df3(P, C, nz, rhof, rr_init, ilamr_init, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  }

  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_QR_A  * ntot + idx] += qr_bar[k];
    yabar_buf[(long long)YA_NR_AQ * ntot + idx] += nr_q_bar[k];
    yabar_buf[(long long)YA_RR    * ntot + idx] += rr_bar[k];
    yabar_buf[(long long)YA_NR    * ntot + idx] += nr_bar[k];
    yabar_buf[(long long)YA_ILAMR * ntot + idx] += ilamr_bar[k];
  }
}

// 5c) Rain Eulerian fallback AD (zero-tape!)
extern "C" __global__ void __launch_bounds__(128) tempo_f32_sedi_rain_eul_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ active_cols, int n_act,
    const float* __restrict__ x_in,
    const float* __restrict__ ya_buf, const unsigned short* __restrict__ flags_buf,
    const float* __restrict__ ybbar_buf, const float* __restrict__ sfcbar_raw_buf,
    float* __restrict__ yabar_buf, float* __restrict__ xbar_out) {
  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_act) return;
  const int c = active_cols[tid];
  const long long ntot = (long long)nz * ncol;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const int nz1 = nz + 1;
  bool l_qr[TEMPO_NZP];
  float dz[TEMPO_NZP], rho[TEMPO_NZP], rhof[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], vtrr[TEMPO_NZP], vtnr[TEMPO_NZP];
  float dz_bar[TEMPO_NZP], rho_bar[TEMPO_NZP], rhof_bar[TEMPO_NZP], qr_bar[TEMPO_NZP], nr_q_bar[TEMPO_NZP], rr_bar[TEMPO_NZP], nr_bar[TEMPO_NZP], ilamr_bar[TEMPO_NZP], vtrr_bar[TEMPO_NZP], vtnr_bar[TEMPO_NZP];
  for (int k = 1; k <= nz1; ++k) { vtrr[k] = vtnr[k] = vtrr_bar[k] = vtnr_bar[k] = 0.0f; }
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    l_qr[k] = (flags_buf[idx] & FL_LQRA) != 0;
    dz[k] = x_in[3 * ntot + idx]; rho[k] = ya_buf[(long long)YA_RHO * ntot + idx]; rhof[k] = ya_buf[(long long)YA_RHOF * ntot + idx];
    rr[k] = ya_buf[(long long)YA_RR * ntot + idx]; nr[k] = ya_buf[(long long)YA_NR * ntot + idx]; ilamr[k] = ya_buf[(long long)YA_ILAMR * ntot + idx];
    qr_bar[k] = ybbar_buf[(long long)YB_QR_B * ntot + idx]; nr_q_bar[k] = ybbar_buf[(long long)YB_NR_B * ntot + idx];
    rr_bar[k] = ybbar_buf[(long long)YB_RR_B * ntot + idx]; vtrr_bar[k] = ybbar_buf[(long long)YB_VTRR_B * ntot + idx];
    dz_bar[k] = rho_bar[k] = rhof_bar[k] = nr_bar[k] = ilamr_bar[k] = 0.0f;
    yabar_buf[(long long)YA_QR_A  * ntot + idx] += qr_bar[k];
    yabar_buf[(long long)YA_NR_AQ * ntot + idx] += nr_q_bar[k];
  }
  int ktop_sedi = 1, substeps_sedi = 1;
  ads_f::rain_fallspeed(P, C, nz, rhof, l_qr, rr, ilamr, dz, vtrr, vtnr, &substeps_sedi, &ktop_sedi);
  float rr_ck[EUL_MAX_CKPT][TEMPO_NZP], nr_ck[EUL_MAX_CKPT][TEMPO_NZP], rr_w[TEMPO_NZP], nr_w[TEMPO_NZP], sed_r[TEMPO_NZP], d_un[TEMPO_NZP];
  for (int k = 1; k <= nz; ++k) { rr_w[k] = rr[k]; nr_w[k] = nr[k]; d_un[k] = 0.0f; }
  float p_un = 0.0f;
  for (int n = 0; n < substeps_sedi; ++n) {
    if ((n % EUL_CKPT_STRIDE) == 0 && (n / EUL_CKPT_STRIDE) < EUL_MAX_CKPT)
      for (int k = 1; k <= nz; ++k) { rr_ck[n / EUL_CKPT_STRIDE][k] = rr_w[k]; nr_ck[n / EUL_CKPT_STRIDE][k] = nr_w[k]; }
    ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
    ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
  }
  const float rp_bar = sfcbar_raw_buf[(long long)SFC_RAIN * ncol + c];
  float rr_seg[EUL_CKPT_STRIDE][TEMPO_NZP], nr_seg[EUL_CKPT_STRIDE][TEMPO_NZP];
  for (int b_end = substeps_sedi; b_end > 0; ) {
    int bi = (b_end - 1) / EUL_CKPT_STRIDE;
    int use_bi = (bi < EUL_MAX_CKPT) ? bi : (EUL_MAX_CKPT - 1);
    int b_start = use_bi * EUL_CKPT_STRIDE;
    for (int k = 1; k <= nz; ++k) { rr_w[k] = rr_ck[use_bi][k]; nr_w[k] = nr_ck[use_bi][k]; }
    int seg_start = (b_end - b_start > EUL_CKPT_STRIDE) ? (b_end - EUL_CKPT_STRIDE) : b_start;
    for (int n = b_start; n < seg_start; ++n) {
      ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    int seg_len = b_end - seg_start;
    for (int s = 0; s < seg_len; ++s) {
      for (int k = 1; k <= nz; ++k) { rr_seg[s][k] = rr_w[k]; nr_seg[s][k] = nr_w[k]; }
      ads_f::sedimentation(P, C, nz, rr_w, vtrr, dz, rho, d_un, PS(r1), substeps_sedi, ktop_sedi, &p_un, sed_r);
      ads_f::sedimentation(P, C, nz, nr_w, vtnr, dz, rho, d_un, PS(r2), substeps_sedi, ktop_sedi, nullptr, sed_r);
    }
    for (int s = seg_len - 1; s >= 0; --s) {
      rev_euler_sedi_df7(P, C, nz, nr_seg[s], vtnr, dz, rho, PS(r2), substeps_sedi, ktop_sedi, false, C.global_dt, nr_bar, nr_q_bar, 0.0f, vtnr_bar, dz_bar, rho_bar);
      rev_euler_sedi_df7(P, C, nz, rr_seg[s], vtrr, dz, rho, PS(r1), substeps_sedi, ktop_sedi, true,  C.global_dt, rr_bar, qr_bar, rp_bar, vtrr_bar, dz_bar, rho_bar);
    }
    b_end = seg_start;
  }
  rev_rain_fallspeed_df3(P, C, nz, rhof, rr, ilamr, dz, vtrr_bar, vtnr_bar, rhof_bar, ilamr_bar);
  for (int k = 1; k <= nz; ++k) {
    const long long idx = (long long)(k - 1) * ncol + c;
    xbar_out[3 * ntot + idx]                    += dz_bar[k];
    yabar_buf[(long long)YA_RHO   * ntot + idx] += rho_bar[k];
    yabar_buf[(long long)YA_RHOF  * ntot + idx] += rhof_bar[k];
    yabar_buf[(long long)YA_RR    * ntot + idx] += rr_bar[k];
    yabar_buf[(long long)YA_NR    * ntot + idx] += nr_bar[k];
    yabar_buf[(long long)YA_ILAMR * ntot + idx] += ilamr_bar[k];
  }
}

// =========================================================================
// STAGE C: Split-Species Non-Cancelling Pointwise Freeze/Melt + Final Update
// =========================================================================
#define DEFINE_STAGE_C_SPLIT(PFX, NS, RT) \
__device__ __forceinline__ void PFX##_tci( \
    const TempoParams& P, const TempoCtx& C, \
    const RT& temp_a, const RT& rho_a, const RT& ocp_a, const RT& lvap_a, \
    const RT& qc_b, const RT& ncten_b, const RT& qi_b, const RT& ni_b, \
    RT* t_out, RT* qc_out, RT* qi_out, RT* ni_out) { \
  const int nz = 1; \
  RT temp[2], rho[2], ocp[2], lvap[2], ncsave[2]; \
  RT qc1d[2], qi1d[2], ni1d[2], qcten[2], ncten[2], qiten[2], niten[2], tten[2]; \
  RT rc[2], nc[2], ilamc[2], mvd_c[2], ri[2], ni[2], ilami[2]; \
  bool l_qc[2], l_qi[2]; \
  temp[1] = temp_a; rho[1] = rho_a; ocp[1] = ocp_a; lvap[1] = lvap_a; ncsave[1] = RT(PS(nt_c_l)); \
  qc1d[1] = qc_b; qi1d[1] = qi_b; ni1d[1] = ni_b; \
  qcten[1] = RT(0.0f); ncten[1] = ncten_b; qiten[1] = RT(0.0f); niten[1] = RT(0.0f); tten[1] = RT(0.0f); \
  if (!C.turn_off_micro_flag) { \
    NS::freeze_cloud_melt_ice(P, C, nz, temp, rho, ocp, lvap, qi1d, ni1d, qiten, niten, \
                              qc1d, nullptr, qcten, ncten, tten, ncsave); \
  } \
  *t_out = temp_a + tten[1] * C.global_dt; \
  NS::cloud_check_and_update(P, C, nz, rho, l_qc, qc1d, nullptr, ncsave, rc, nc, qcten, ncten, ilamc, mvd_c); \
  NS::ice_check_and_update(P, C, nz, rho, l_qi, qi1d, ni1d, ri, ni, qiten, niten, ilami); \
  *qc_out = qc1d[1]; *qi_out = qi1d[1]; *ni_out = ni1d[1]; \
} \
__device__ __forceinline__ void PFX##_rain( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qr_b, const RT& nr_b, \
    RT* qr_out, RT* nr_out) { \
  const int nz = 1; \
  RT rho[2], qr1d[2], nr1d[2], rr[2], nr[2], qrten[2], nrten[2], ilamr[2], mvd_r[2]; bool l_qr[2]; \
  rho[1] = rho_a; qr1d[1] = qr_b; nr1d[1] = nr_b; qrten[1] = RT(0.0f); nrten[1] = RT(0.0f); \
  NS::rain_check_and_update(P, C, nz, rho, l_qr, qr1d, nr1d, rr, nr, qrten, nrten, ilamr, mvd_r); \
  *qr_out = qr1d[1]; *nr_out = nr1d[1]; \
} \
__device__ __forceinline__ void PFX##_snow( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qs_b, RT* qs_out) { \
  const int nz = 1; \
  RT rho[2], qs1d[2], rs[2], qsten[2]; bool l_qs[2]; \
  rho[1] = rho_a; qs1d[1] = qs_b; qsten[1] = RT(0.0f); \
  NS::snow_check_and_update(P, C, nz, rho, l_qs, qs1d, rs, qsten); \
  *qs_out = qs1d[1]; \
} \
__device__ __forceinline__ void PFX##_graupel( \
    const TempoParams& P, const TempoCtx& C, const RT& rho_a, const RT& qg_b, RT* qg_out) { \
  const int nz = 1; \
  RT rho[2], qg1d[2], rg[2], ng[2], rb[2], qgten[2], ngten[2], qbten[2], ilamg[2], mvd_g[2]; bool l_qg[2]; int ib[2]; \
  rho[1] = rho_a; qg1d[1] = qg_b; qgten[1] = RT(0.0f); ngten[1] = RT(0.0f); qbten[1] = RT(0.0f); \
  NS::graupel_check_and_update(P, C, nz, rho, l_qg, qg1d, nullptr, nullptr, rg, ng, rb, ib, qgten, ngten, qbten, ilamg, mvd_g); \
  *qg_out = qg1d[1]; \
}

DEFINE_STAGE_C_SPLIT(sc_f32, adp_f, float)
DEFINE_STAGE_C_SPLIT(sc_df1, adp1,  adp_rt::DF32<1>)
DEFINE_STAGE_C_SPLIT(sc_df3, adp3,  adp_rt::DF32<3>)
DEFINE_STAGE_C_SPLIT(sc_df5, adp5,  adp_rt::DF32<5>)

extern "C" __global__ void tempo_f32_stage_c_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ x_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yb_buf,
    float* __restrict__ y_out_3d) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    y_out_3d[0 * ntot + idx] = x_in[0 * ntot + idx];
    y_out_3d[1 * ntot + idx] = x_in[4 * ntot + idx];
    for (int m = 2; m < 9; ++m) y_out_3d[(long long)m * ntot + idx] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float rho_v = ya_buf[(long long)YA_RHO * ntot + idx];
  float t_o, qc_o, qi_o, ni_o, qr_o, nr_o, qs_o, qg_o;
  sc_f32_tci(P, C,
      ya_buf[(long long)YA_TEMP * ntot + idx], rho_v,
      ya_buf[(long long)YA_OCP * ntot + idx], ya_buf[(long long)YA_LVAP * ntot + idx],
      yb_buf[(long long)YB_QC_B * ntot + idx], yb_buf[(long long)YB_NCTEN_B * ntot + idx],
      yb_buf[(long long)YB_QI_B * ntot + idx], yb_buf[(long long)YB_NI_B * ntot + idx],
      &t_o, &qc_o, &qi_o, &ni_o);
  sc_f32_rain(P, C, rho_v, yb_buf[(long long)YB_QR_B * ntot + idx], yb_buf[(long long)YB_NR_B * ntot + idx], &qr_o, &nr_o);
  sc_f32_snow(P, C, rho_v, yb_buf[(long long)YB_QS_B * ntot + idx], &qs_o);
  sc_f32_graupel(P, C, rho_v, yb_buf[(long long)YB_QG_B * ntot + idx], &qg_o);
  y_out_3d[0 * ntot + idx] = t_o;
  y_out_3d[1 * ntot + idx] = ya_buf[(long long)YA_QV * ntot + idx];
  y_out_3d[2 * ntot + idx] = qc_o; y_out_3d[3 * ntot + idx] = qr_o;
  y_out_3d[4 * ntot + idx] = qi_o; y_out_3d[5 * ntot + idx] = qs_o;
  y_out_3d[6 * ntot + idx] = qg_o; y_out_3d[7 * ntot + idx] = ni_o;
  y_out_3d[8 * ntot + idx] = nr_o;
}

extern "C" __global__ void tempo_f32_stage_c_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const float* __restrict__ xdot_in, const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const float* __restrict__ yb_buf, const float* __restrict__ ybdot_buf,
    float* __restrict__ ydot_out_3d) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    ydot_out_3d[0 * ntot + idx] = xdot_in[0 * ntot + idx];
    ydot_out_3d[1 * ntot + idx] = xdot_in[4 * ntot + idx];
    for (int m = 2; m < 9; ++m) ydot_out_3d[(long long)m * ntot + idx] = 0.0f;
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  using D1 = adp_rt::DF32<1>;
  #define LT_YA(s) adp_rt::df_tan<1>(ya_buf[(long long)(s)*ntot+idx], yadot_buf[(long long)(s)*ntot+idx])
  #define LT_YB(s) adp_rt::df_tan<1>(yb_buf[(long long)(s)*ntot+idx], ybdot_buf[(long long)(s)*ntot+idx])
  D1 rho_d = LT_YA(YA_RHO);
  D1 t_o, qc_o, qi_o, ni_o, qr_o, nr_o, qs_o, qg_o;
  sc_df1_tci(P, C, LT_YA(YA_TEMP), rho_d, LT_YA(YA_OCP), LT_YA(YA_LVAP),
             LT_YB(YB_QC_B), LT_YB(YB_NCTEN_B), LT_YB(YB_QI_B), LT_YB(YB_NI_B),
             &t_o, &qc_o, &qi_o, &ni_o);
  sc_df1_rain(P, C, rho_d, LT_YB(YB_QR_B), LT_YB(YB_NR_B), &qr_o, &nr_o);
  sc_df1_snow(P, C, rho_d, LT_YB(YB_QS_B), &qs_o);
  sc_df1_graupel(P, C, rho_d, LT_YB(YB_QG_B), &qg_o);
  #undef LT_YA
  #undef LT_YB
  ydot_out_3d[0 * ntot + idx] = t_o.d[0];
  ydot_out_3d[1 * ntot + idx] = yadot_buf[(long long)YA_QV * ntot + idx];
  ydot_out_3d[2 * ntot + idx] = qc_o.d[0]; ydot_out_3d[3 * ntot + idx] = qr_o.d[0];
  ydot_out_3d[4 * ntot + idx] = qi_o.d[0]; ydot_out_3d[5 * ntot + idx] = qs_o.d[0];
  ydot_out_3d[6 * ntot + idx] = qg_o.d[0]; ydot_out_3d[7 * ntot + idx] = ni_o.d[0];
  ydot_out_3d[8 * ntot + idx] = nr_o.d[0];
}

extern "C" __global__ void tempo_f32_stage_c_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yb_buf,
    const float* __restrict__ ybar_3d,
    float* __restrict__ xbar_out, float* __restrict__ yabar_buf, float* __restrict__ ybbar_buf) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long ntot = (long long)nz * ncol;
  if (idx >= ntot) return;
  const int c = (int)(idx % ncol);
  if (!did_micro[c]) {
    xbar_out[0 * ntot + idx] += ybar_3d[0 * ntot + idx];
    xbar_out[4 * ntot + idx] += ybar_3d[1 * ntot + idx];
    return;
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const float r1 = PS(r1);
  const float gt  = ybar_3d[0 * ntot + idx], gqv = ybar_3d[1 * ntot + idx];
  const float gqc = ybar_3d[2 * ntot + idx], gqr = ybar_3d[3 * ntot + idx];
  const float gqi = ybar_3d[4 * ntot + idx], gqs = ybar_3d[5 * ntot + idx];
  const float gqg = ybar_3d[6 * ntot + idx], gni = ybar_3d[7 * ntot + idx];
  const float gnr = ybar_3d[8 * ntot + idx];

  yabar_buf[(long long)YA_QV * ntot + idx] += gqv;
  const float rho_v = ya_buf[(long long)YA_RHO * ntot + idx];
  float rho_bar = 0.0f;

  const float qs_v = yb_buf[(long long)YB_QS_B * ntot + idx];
  if (qs_v > r1 && gqs != 0.0f) ybbar_buf[(long long)YB_QS_B * ntot + idx] += gqs;
  const float qg_v = yb_buf[(long long)YB_QG_B * ntot + idx];
  if (qg_v > r1 && gqg != 0.0f) ybbar_buf[(long long)YB_QG_B * ntot + idx] += gqg;

  const float qr_v = yb_buf[(long long)YB_QR_B * ntot + idx];
  if (qr_v > r1 && (gqr != 0.0f || gnr != 0.0f)) {
    using D3 = adp_rt::DF32<3>;
    D3 qr_o, nr_o;
    sc_df3_rain(P, C, adp_rt::df_seed<3>(rho_v, 0),
                adp_rt::df_seed<3>(qr_v, 1),
                adp_rt::df_seed<3>(yb_buf[(long long)YB_NR_B * ntot + idx], 2),
                &qr_o, &nr_o);
    rho_bar                                    += gqr * qr_o.d[0] + gnr * nr_o.d[0];
    ybbar_buf[(long long)YB_QR_B * ntot + idx] += gqr * qr_o.d[1] + gnr * nr_o.d[1];
    ybbar_buf[(long long)YB_NR_B * ntot + idx] += gqr * qr_o.d[2] + gnr * nr_o.d[2];
  }

  const float temp_v = ya_buf[(long long)YA_TEMP * ntot + idx];
  const float ocp_v  = ya_buf[(long long)YA_OCP  * ntot + idx];
  const float lvap_v = ya_buf[(long long)YA_LVAP * ntot + idx];
  const float qc_v   = yb_buf[(long long)YB_QC_B * ntot + idx];
  const float qi_v   = yb_buf[(long long)YB_QI_B * ntot + idx];
  const float ni_v   = yb_buf[(long long)YB_NI_B * ntot + idx];
  const float t_frz  = PS(t0) - 38.0f;
  const bool fm_active = (!C.turn_off_micro_flag) && ((temp_v < t_frz && qc_v > r1) || (temp_v > PS(t0) && qi_v > r1));

  if (fm_active) {
    using D5 = adp_rt::DF32<5>;
    D5 t_o, qc_o, qi_o, ni_o;
    sc_df5_tci(P, C,
        adp_rt::df_seed<5>(temp_v, 0), adp_rt::df_seed<5>(rho_v, 1),
        adp_rt::df_seed<5>(ocp_v, 2),  adp_rt::df_seed<5>(lvap_v, 3),
        D5(qc_v), adp_rt::df_seed<5>(yb_buf[(long long)YB_NCTEN_B * ntot + idx], 4),
        D5(qi_v), D5(ni_v), &t_o, &qc_o, &qi_o, &ni_o);
    yabar_buf[(long long)YA_TEMP * ntot + idx]    += gt*t_o.d[0] + gqc*qc_o.d[0] + gqi*qi_o.d[0] + gni*ni_o.d[0];
    rho_bar                                       += gt*t_o.d[1] + gqc*qc_o.d[1] + gqi*qi_o.d[1] + gni*ni_o.d[1];
    yabar_buf[(long long)YA_OCP  * ntot + idx]    += gt*t_o.d[2] + gqc*qc_o.d[2] + gqi*qi_o.d[2] + gni*ni_o.d[2];
    yabar_buf[(long long)YA_LVAP * ntot + idx]    += gt*t_o.d[3] + gqc*qc_o.d[3] + gqi*qi_o.d[3] + gni*ni_o.d[3];
    ybbar_buf[(long long)YB_NCTEN_B * ntot + idx] += gt*t_o.d[4] + gqc*qc_o.d[4] + gqi*qi_o.d[4] + gni*ni_o.d[4];
    using D3 = adp_rt::DF32<3>;
    D3 t3, qc3, qi3, ni3;
    sc_df3_tci(P, C,
        D3(temp_v), D3(rho_v), D3(ocp_v), D3(lvap_v),
        adp_rt::df_seed<3>(qc_v, 0), D3(yb_buf[(long long)YB_NCTEN_B * ntot + idx]),
        adp_rt::df_seed<3>(qi_v, 1), adp_rt::df_seed<3>(ni_v, 2),
        &t3, &qc3, &qi3, &ni3);
    ybbar_buf[(long long)YB_QC_B * ntot + idx] += gt*t3.d[0] + gqc*qc3.d[0] + gqi*qi3.d[0] + gni*ni3.d[0];
    ybbar_buf[(long long)YB_QI_B * ntot + idx] += gt*t3.d[1] + gqc*qc3.d[1] + gqi*qi3.d[1] + gni*ni3.d[1];
    ybbar_buf[(long long)YB_NI_B * ntot + idx] += gt*t3.d[2] + gqc*qc3.d[2] + gqi*qi3.d[2] + gni*ni3.d[2];
  } else {
    yabar_buf[(long long)YA_TEMP * ntot + idx] += gt;
    if (qc_v > r1) ybbar_buf[(long long)YB_QC_B * ntot + idx] += gqc;
    if (qi_v > r1 && (gqi != 0.0f || gni != 0.0f)) {
      using D3 = adp_rt::DF32<3>;
      D3 t_o, qc_o, qi_o, ni_o;
      sc_df3_tci(P, C, D3(temp_v), adp_rt::df_seed<3>(rho_v, 0), D3(ocp_v), D3(lvap_v),
                 D3(0.0f), D3(0.0f), adp_rt::df_seed<3>(qi_v, 1), adp_rt::df_seed<3>(ni_v, 2),
                 &t_o, &qc_o, &qi_o, &ni_o);
      rho_bar                                    += gqi * qi_o.d[0] + gni * ni_o.d[0];
      ybbar_buf[(long long)YB_QI_B * ntot + idx] += gqi * qi_o.d[1] + gni * ni_o.d[1];
      ybbar_buf[(long long)YB_NI_B * ntot + idx] += gqi * qi_o.d[2] + gni * ni_o.d[2];
    }
  }
  yabar_buf[(long long)YA_RHO * ntot + idx] += rho_bar;
}

// =========================================================================
// Surface Diagnostics
// =========================================================================
template<class RT, class FrzFn>
__device__ __forceinline__ void surface_diags_eval(
    const TempoParams& P, const TempoCtx& C, FrzFn frz_fn,
    const RT& rain_p, const RT& ice_p, const RT& snow_p, const RT& graupel_p,
    const RT& cloud_p, const RT& temp1, RT* out6) {
  RT ff = (ice_p + snow_p + graupel_p) / (ice_p + snow_p + graupel_p + rain_p + RT(PS(r1)));
  RT frz = RT(0.0f);
  frz_fn(P, temp1, rain_p, cloud_p, &frz);
  RT rain_out = C.rain_snow_closed_flag ? (rain_p + cloud_p) : rain_p;
  out6[0] = rain_out; out6[1] = ice_p; out6[2] = snow_p;
  out6[3] = graupel_p; out6[4] = frz; out6[5] = ff;
}

extern "C" __global__ void tempo_f32_sfc_fwd(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ sfc_raw,
    float* __restrict__ sfc_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < 6; ++m) sfc_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  float o6[6];
  surface_diags_eval(P, C, adp_f::freezing_rain,
      sfc_raw[(long long)SFC_RAIN*ncol+c], sfc_raw[(long long)SFC_ICE*ncol+c],
      sfc_raw[(long long)SFC_SNOW*ncol+c], sfc_raw[(long long)SFC_GRAUPEL*ncol+c],
      sfc_raw[(long long)SFC_CLOUD*ncol+c], ya_buf[(long long)YA_TEMP*ntot+c], o6);
  for (int m = 0; m < 6; ++m) sfc_out[(long long)m * ncol + c] = o6[m];
}

extern "C" __global__ void tempo_f32_sfc_tl(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ yadot_buf,
    const float* __restrict__ sfc_raw, const float* __restrict__ sfcdot_raw,
    float* __restrict__ sfcdot_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < 6; ++m) sfcdot_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  using D1 = adp_rt::DF32<1>;
  D1 o6[6];
  surface_diags_eval(P, C, adp1::freezing_rain,
      adp_rt::df_tan<1>(sfc_raw[(long long)SFC_RAIN*ncol+c], sfcdot_raw[(long long)SFC_RAIN*ncol+c]),
      adp_rt::df_tan<1>(sfc_raw[(long long)SFC_ICE*ncol+c], sfcdot_raw[(long long)SFC_ICE*ncol+c]),
      adp_rt::df_tan<1>(sfc_raw[(long long)SFC_SNOW*ncol+c], sfcdot_raw[(long long)SFC_SNOW*ncol+c]),
      adp_rt::df_tan<1>(sfc_raw[(long long)SFC_GRAUPEL*ncol+c], sfcdot_raw[(long long)SFC_GRAUPEL*ncol+c]),
      adp_rt::df_tan<1>(sfc_raw[(long long)SFC_CLOUD*ncol+c], sfcdot_raw[(long long)SFC_CLOUD*ncol+c]),
      adp_rt::df_tan<1>(ya_buf[(long long)YA_TEMP*ntot+c], yadot_buf[(long long)YA_TEMP*ntot+c]), o6);
  for (int m = 0; m < 6; ++m) sfcdot_out[(long long)m * ncol + c] = o6[m].d[0];
}

extern "C" __global__ void tempo_f32_sfc_ad(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const unsigned char* __restrict__ did_micro,
    const float* __restrict__ ya_buf, const float* __restrict__ sfc_raw,
    const float* __restrict__ sfcbar_in,
    float* __restrict__ sfcbar_raw_out) {
  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncol) return;
  if (!did_micro[c]) { for (int m = 0; m < SFC_NRAW; ++m) sfcbar_raw_out[(long long)m * ncol + c] = 0.0f; return; }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const long long ntot = (long long)nz * ncol;
  using D5 = adp_rt::DF32<5>;
  D5 o6[6];
  surface_diags_eval(P, C, adp5::freezing_rain,
      adp_rt::df_seed<5>(sfc_raw[(long long)SFC_RAIN*ncol+c], 0),
      adp_rt::df_seed<5>(sfc_raw[(long long)SFC_ICE*ncol+c], 1),
      adp_rt::df_seed<5>(sfc_raw[(long long)SFC_SNOW*ncol+c], 2),
      adp_rt::df_seed<5>(sfc_raw[(long long)SFC_GRAUPEL*ncol+c], 3),
      adp_rt::df_seed<5>(sfc_raw[(long long)SFC_CLOUD*ncol+c], 4),
      D5(ya_buf[(long long)YA_TEMP*ntot+c]), o6);
  float g[6];
  for (int m = 0; m < 6; ++m) g[m] = sfcbar_in[(long long)m * ncol + c];
  for (int j = 0; j < 5; ++j) {
    float acc = 0.0f;
    for (int m = 0; m < 6; ++m) acc += g[m] * o6[m].d[j];
    sfcbar_raw_out[(long long)j * ncol + c] = acc;
  }
}
"""


# ---------------------------------------------------------------------------
# Code generator (reads unmodified core/kernels/tempo325/*.cuh, verifies pins)
# ---------------------------------------------------------------------------
def _narrow_literals(text: str) -> str:
    out = []
    in_block = False
    for line in text.split("\n"):
        res = []
        i = 0
        L = len(line)
        while i < L:
            if in_block:
                if line[i] == "*" and i + 1 < L and line[i + 1] == "/":
                    res.append("*/"); i += 2; in_block = False
                else:
                    res.append(line[i]); i += 1
                continue
            c = line[i]
            if c == "/" and i + 1 < L and line[i + 1] == "/":
                res.append(line[i:]); break
            if c == "/" and i + 1 < L and line[i + 1] == "*":
                res.append("/*"); i += 2; in_block = True; continue
            if c in "\"'":
                res.append(c); i += 1
                while i < L:
                    res.append(line[i])
                    if line[i] == "\\" and i + 1 < L:
                        res.append(line[i + 1]); i += 2; continue
                    if line[i] == c:
                        i += 1; break
                    i += 1
                continue
            if c.isalpha() or c == "_":
                s = i
                while i < L and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                res.append(line[s:i])
                continue
            if c.isdigit() or (c == "." and i + 1 < L and line[i + 1].isdigit()):
                s = i
                hexn = c == "0" and i + 1 < L and line[i + 1] in "xX"
                has_dot = (c == ".")
                has_exp = False
                while i < L:
                    d = line[i]
                    if d == "." and not hexn:
                        has_dot = True; i += 1; continue
                    if not hexn and d in "eE":
                        has_exp = True; i += 1
                        if i < L and line[i] in "+-":
                            i += 1
                        continue
                    if d.isalnum() or d == "_":
                        i += 1; continue
                    break
                tok = line[s:i]
                if (has_dot or has_exp) and not hexn and not tok.endswith(("f", "F", "l", "L")):
                    tok = tok + "f"
                res.append(tok)
                continue
            res.append(c); i += 1
        out.append("".join(res))
    return "\n".join(out)


def _rewrite_ident(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    out = []
    in_block = False
    count = 0
    for line in text.split("\n"):
        res = []
        i = 0
        L = len(line)
        while i < L:
            if in_block:
                if line[i] == "*" and i + 1 < L and line[i + 1] == "/":
                    res.append("*/"); i += 2; in_block = False
                else:
                    res.append(line[i]); i += 1
                continue
            c = line[i]
            if c == "/" and i + 1 < L and line[i + 1] == "/":
                res.append(line[i:]); break
            if c == "/" and i + 1 < L and line[i + 1] == "*":
                res.append("/*"); i += 2; in_block = True; continue
            if c in "\"'":
                res.append(c); i += 1
                while i < L:
                    res.append(line[i])
                    if line[i] == "\\" and i + 1 < L:
                        res.append(line[i + 1]); i += 2; continue
                    if line[i] == c:
                        i += 1; break
                    i += 1
                continue
            if c.isalpha() or c == "_":
                s = i
                while i < L and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                ident = line[s:i]
                rep = mapping.get(ident)
                if rep is not None:
                    res.append(rep); count += 1
                else:
                    res.append(ident)
                continue
            res.append(c); i += 1
        out.append("".join(res))
    return "\n".join(out), count


def _strip_pragma_and_undef(text: str) -> str:
    out = []
    for l in text.split("\n"):
        t = l.strip()
        if t == "#pragma once":
            continue
        if t.startswith("#define "):
            name = ""
            for ch in t[len("#define "):]:
                if ch.isalnum() or ch == "_":
                    name += ch
                else:
                    break
            out.append(f"#undef {name}")
        out.append(l)
    return "\n".join(out)


def _strip_block(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    if start_marker not in text or end_marker not in text:
        raise RuntimeError(f"Expected anchor missing: {start_marker!r} .. {end_marker!r}")
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[:a] + replacement + text[b:]


_TEMPO_WORK_START = "struct TempoWork {"
_TEMPO_WORK_END = "TEMPO_HD bool tempo_any("

_TEMPO_WORK_SEDI_MIN = """struct TempoWork {
  double sl_zi[TEMPO_NZP], sl_wi[TEMPO_NZP], sl_za[TEMPO_NZP], sl_dza[TEMPO_NZP];
  double sl_qa[TEMPO_NZP], sl_qmi[TEMPO_NZP], sl_qpi[TEMPO_NZP];
  double sl_net_flx[TEMPO_NZP], sl_precip_flx[TEMPO_NZP], sl_rr_save[TEMPO_NZP];
};

"""

_TEMPO_WORK_STAGE_A_MIN = """struct TempoWork {
#define TEMPO_WORK_ARRAYS(WA) \\
  WA(tten) WA(qvten) WA(qcten) WA(qiten) WA(qrten) WA(qsten) WA(qgten) WA(qbten) \\
  WA(niten) WA(nrten) WA(ncten) WA(ngten) WA(nwfaten) WA(nifaten) \\
  WA(temp) WA(pres) WA(qv) WA(rho) WA(rhof) WA(rhof2) WA(qvs) WA(qvsi) WA(delqvs) \\
  WA(satw) WA(sati) WA(ssatw) WA(ssati) WA(diffu) WA(visco) WA(vsc2) WA(tcond) \\
  WA(lvap) WA(ocp) WA(lvt2) \\
  WA(rc) WA(ri) WA(rr) WA(rs) WA(rg) WA(rb) WA(ni) WA(nr) WA(nc) WA(ng) WA(nwfa) WA(nifa) \\
  WA(ilamc) WA(ilami) WA(ilamr) WA(ilamg) WA(mvd_r) WA(mvd_c) WA(mvd_g) \\
  WA(qhten) WA(rh) WA(nh) WA(qh1d) WA(ilamh) WA(hail_fraction) \\
  WA(smob) WA(smo2) WA(smo1) WA(smo0) WA(smoc) WA(smoe) WA(smof) WA(smog) WA(ns) WA(smoz) \\
  WA(xrx) WA(xnx) WA(ncsave) WA(vtboost)
#define TEMPO_WA_MEMBER(name) double name[TEMPO_NZP];
  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
  bool l_qc[TEMPO_NZP], l_qi[TEMPO_NZP], l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP], l_qh[TEMPO_NZP];
  int idx_bg[TEMPO_NZP];
  TempoTend T;
};

"""


def _make_ns(ns_name: str, active_helpers: str, active_type: str, *,
             cell1: bool, sedi_only: bool, strip_sl: bool = False,
             sl_only: bool = False, forceinline_sedi: bool = False,
             using_rt: str | None) -> tuple[str, int]:
    src = _strip_block(
        active_helpers,
        "// Minimal complex(dp) arithmetic for the melting-reflectivity path",
        "// diags.F90:441-456.",
        "// [unused radar/radii diags omitted for GFS v17 mp_tempo]\n",
    )
    if sedi_only:
        src = _strip_block(
            src,
            "// TEMPO microphysics port for WOOF: process-rate routines.",
            "// All locals of tempo_main plus diagnostics.",
            "// [Stage A process routines omitted in Stage B sedimentation namespace]\n",
        )
        src = _strip_block(src, _TEMPO_WORK_START, _TEMPO_WORK_END, _TEMPO_WORK_SEDI_MIN)
        src = _strip_block(
            src,
            "// gpuwm closed (TempoCtx rain_snow_closed_flag): the fall is worked at the density of the state handed in.",
            "// ---------------------------------------------------------------------------\n// tempo_main, v3.2.5",
            "// [fall_on_host_mass runs in Stage A, whose work holds the state it reads]\n",
        )
        if sl_only:
            src = _strip_block(
                src,
                "// 828-848",
                "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
                "// [only semilagrangian_sedimentation needed in ads_ad]\n",
            )
            src = _strip_block(
                src,
                "// 1734-1771",
                "TEMPO_HD void tempo_copy(",
                "// [fallspeeds handled zero-tape via DF32]\n",
            )
        elif strip_sl:
            src = _strip_block(
                src,
                "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
                "// 1734-1771",
                "// [semilagrangian_sedimentation omitted in DF32<7> Eulerian/fallspeed namespace]\n",
            )
    else:
        src = _strip_block(src, _TEMPO_WORK_START, _TEMPO_WORK_END, _TEMPO_WORK_STAGE_A_MIN)
        src = _strip_block(
            src,
            "// 1545-1731 semi-Lagrangian sedimentation (Juang and Hong 2010).  W supplies scratch.",
            "// 1734-1771",
            "// [semilagrangian_sedimentation omitted in cell1 namespace]\n",
        )

    src = _strip_pragma_and_undef(src)
    src = _narrow_literals(src)
    if cell1:
        src = src.replace("[TEMPO_NZP]", "[2]")
        src = src.replace("k < TEMPO_NZP", "k < 2")
        src = src.replace("double hgt[2];", "double hgt[3];")
    lines_out = []
    _forceinline_check_upd = (
        "void cloud_check_and_update(",
        "void rain_check_and_update(",
        "void ice_check_and_update(",
        "void snow_check_and_update(",
        "void graupel_check_and_update(",
    )
    for l in src.split("\n"):
        if l.startswith("TEMPO_HDN inline "):
            qual = "__device__ __forceinline__ " if (
                any(tok in l for tok in _forceinline_check_upd)
                or (forceinline_sedi and ("void sedimentation(" in l or "void semilagrangian_sedimentation(" in l))
            ) else "__device__ __noinline__ "
            l = qual + l[len("TEMPO_HDN inline "):]
        lines_out.append(l)
    src = "\n".join(lines_out)
    if active_type == "float":
        mapping = {
            "double": "float",
            "sqrt": "sqrtf", "fabs": "fabsf", "trunc": "truncf",
            "copysign": "copysignf", "tgamma": "tgammaf",
            "cos": "cosf", "sin": "sinf", "hypot": "hypotf", "atan2": "atan2f",
        }
    else:
        mapping = {"double": active_type}
    src, n_rw = _rewrite_ident(src, mapping)
    head = [
        f"namespace {ns_name} {{",
        "#undef TEMPO_HD", "#define TEMPO_HD __device__ __forceinline__",
        "#undef TEMPO_HDN", "#define TEMPO_HDN __device__",
    ]
    if using_rt:
        head.append(f"using namespace {using_rt};")
    return "\n".join(head) + "\n" + src + f"\n}} // namespace {ns_name}\n", n_rw


def generate_fast_f32_source(check: bool = True) -> tuple[str, dict]:
    from woof.core.tempo_runtime import composed_source

    d = kernel_dir()
    if check:
        check_pins(d)
    forward = composed_source('#include "tempo_column.cuh"\n', d)

    # The two saturation curves as the binary32 forward sums them, about -60 C.  About 0 C, in binary32, the reverse took
    # the vapour over ice 1 percent too high on average at 193 to 200 K (5 at most) and over water 0.045 too low.
    from woof.core.tempo_fast import ice_saturation, liquid_saturation
    lines = ice_saturation(liquid_saturation(forward)).split("\n")
    start_idx = next(i for i, l in enumerate(lines) if l.startswith(START_MARKER))
    prefix_raw = "\n".join(lines[:start_idx])
    active_raw = "\n".join(lines[start_idx:])

    if prefix_raw.count(_MATH_START) != 1 or prefix_raw.count(_MATH_END) != 1:
        raise RuntimeError("tempo_common.cuh math markers drifted")
    a, b = prefix_raw.index(_MATH_START), prefix_raw.index(_MATH_END)
    prefix_f32 = prefix_raw[:a] + _MATH_F32_SFU + prefix_raw[b:]
    prefix_f32 = _strip_pragma_and_undef(prefix_f32)
    prefix_f32 = _narrow_literals(prefix_f32)
    prefix_f32, _ = _rewrite_ident(prefix_f32, {"double": "float"})

    if active_raw.count(_ANCHOR_MAIN_START) != 1:
        raise RuntimeError("tempo_main_column anchor not found once")
    helpers_raw = active_raw[:active_raw.index(_ANCHOR_MAIN_START)]

    ns_adp_f,   rw1 = _make_ns("adp_f",   helpers_raw, "float",           cell1=True,  sedi_only=False, using_rt=None)
    ns_adp1,    rw2 = _make_ns("adp1",    helpers_raw, "adp_rt::DF32<1>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_adp3,    rw3 = _make_ns("adp3",    helpers_raw, "adp_rt::DF32<3>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_adp5,    rw4 = _make_ns("adp5",    helpers_raw, "adp_rt::DF32<5>", cell1=True,  sedi_only=False, using_rt="adp_rt")
    ns_ads_f,   rw5 = _make_ns("ads_f",   helpers_raw, "float",           cell1=False, sedi_only=True,  using_rt=None)
    ns_ads_tl,  rw6 = _make_ns("ads_tl",  helpers_raw, "adp_rt::DF32<1>", cell1=False, sedi_only=True,  using_rt="adp_rt")
    ns_ads_df7, rw7 = _make_ns("ads_df7", helpers_raw, "adp_rt::DF32<7>", cell1=False, sedi_only=True,  strip_sl=True, forceinline_sedi=True, using_rt="adp_rt")
    ns_ads_ad,  rw8 = _make_ns("ads_ad",  helpers_raw, "ads_rt::ARf",     cell1=False, sedi_only=True,  sl_only=True,  forceinline_sedi=True, using_rt="ads_rt")

    src = "\n".join([
        "// GENERATED by gpuwm.ad.gfs_v17.analytical.tempo325_ad_fast from unmodified engine TEMPO v3.2.5 forward.",
        "// REAL UNREGULARIZED TEMPO v3.2.5 — ZERO hand-written adjoints, ZERO regularized shortcuts, ZERO .f64 PTX ops.",
        f"// forward composed sha256 {hashlib.sha256(forward.encode()).hexdigest()}",
        prefix_f32,
        _SUPPORT_CUH,
        ns_adp_f,
        ns_adp1,
        ns_adp3,
        ns_adp5,
        ns_ads_f,
        ns_ads_tl,
        ns_ads_df7,
        ns_ads_ad,
        _DRIVERS_CUH,
    ]) + "\n"

    manifest = {
        "schema": "ad.tempo325_analytical_f32/v5",
        "version": VERSION,
        "regularized": False,
        "held_precip": False,
        "generator": "woof.ad.gfs_v17.analytical.tempo325_ad_fast",
        "forward_files": forward_digests(d),
        "forward_composed_sha256": hashlib.sha256(forward.encode()).hexdigest(),
        "type_rewrites": rw1 + rw2 + rw3 + rw4 + rw5 + rw6 + rw7 + rw8,
        "output_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "output_bytes": len(src),
    }
    return src, manifest


def save_generated_cu(out_path: str | Path | None = None, *, check: bool = True) -> Path:
    path = Path(out_path) if out_path is not None else Path(__file__).resolve().parents[4] / "tools/ad/gfsv17/tempo325_ad_fast.cu"
    src, _ = generate_fast_f32_source(check=check)
    path.write_text(src, encoding="utf-8")
    return path


# Sub-step depth the semi-Lagrangian scratch held as a fixed size before 3.0.9. It stays the floor,
# so a case whose columns all fit uses the same depth and chunk as before.
SL_SUB_BASE = 10
# The largest per-thread tape the mini-tape can address (its id limit, 16384).
SL_SLAB_MAX = 16384


def sl_scratch_plan(chunk_cap: int, n: int, recorded_max_sub: int) -> tuple[int, int]:
    """Scratch depth and column chunk for the Stage B semi-Lagrangian adjoint kernels.

    The depth covers the deepest column the forward run recorded (it has no fixed upper bound:
    TEMPO takes as many sub-steps as fall speed, time step and layer depth demand). When the
    depth grows past SL_SUB_BASE, the chunk shrinks in proportion, so the scratch never takes
    more card memory than the old fixed 10-deep scratch did.
    """
    depth = max(SL_SUB_BASE, int(recorded_max_sub))
    chunk = min(int(chunk_cap), int(n))
    if depth > SL_SUB_BASE:
        chunk = max(32, (chunk * SL_SUB_BASE // depth) // 32 * 32)
    return depth, chunk


_CTX_F32_DTYPE = np.dtype([
    ("global_dt", "<f4"), ("global_inverse_dt", "<f4"),
    ("aerosolaware_flag", "<i4"), ("hailaware_flag", "<i4"),
    ("semi_sedi_flag", "<i4"), ("refl10cm_from_melting_flag", "<i4"),
    ("turn_off_micro_flag", "<i4"), ("cloud_condensation_flag", "<i4"),
    ("refl10cm_flag", "<i4"), ("re_cloud_flag", "<i4"),
    ("re_ice_flag", "<i4"), ("re_snow_flag", "<i4"),
    ("max_hail_diameter_flag", "<i4"), ("first_call_main", "<i4"),
    ("hailhyperaware_flag", "<i4"), ("diagnostic_aerosols_flag", "<i4"),
    ("rain_snow_closed_flag", "<i4"), ("semi_sedi_decfl", "<i4"),
])


def _ctx_to_f32(ctx: np.ndarray) -> np.ndarray:
    c32 = np.zeros(1, dtype=_CTX_F32_DTYPE)
    for name in _CTX_F32_DTYPE.names:
        c32[name] = ctx[name]
    return c32


#: THE BREAKAGE THIS PREVENTS (8 Dec 2026, RTX 5090, compute capability 12.0, NVRTC 12.9.86 from cupy-cuda12x):
#: NVRTC 12.9 builds this twin's reverse wrong for compute capability 12.x.  Its stage-A pointwise reverse
#: (tempo_f32_stage_a_ad_p0_df3) parts from the same kernel built by NVRTC 13.5 by 4.6e-4 in one call, on the same
#: inputs, and the reverse misses the twin's own tangent (dot test on the 30,120 columns of a 3 km start) by up to
#: 4.0e-3 on theta and 2.9e-3 on qv; the forward and the tangent are right.  The same NVRTC 12.9 build for compute
#: capability 8.9 (RTX 4090) passes, and so does NVRTC 13.5 on the 12.0 card.  So under an NVRTC older than 13 on a
#: compute capability 12.x card the twin is compiled for the virtual architecture compute_89 (PTX, which the driver
#: builds for the card); every other compiler and card builds a cubin for the card as before.
#: NVRTC 13 does the same, on a smaller scale (8 Dec 2026, RTX 5070 Ti and RTX 5090, compute capability 12.0, NVRTC
#: 13.2.78 and 13.5.79 from cupy-cuda13x, the same 30,120 columns): its card build's reverse misses the twin's own
#: tangent in one column by 0.2 to 0.7 % in every input field, so the whole-case dot test reads 4.0e-4 on qr and
#: 3.4e-4 on nr (1.13e-4 on z_interface on the RTX 5090; woof hex's test failed 1 of 24 there).  compute_120 PTX
#: through the driver gives the same numbers, so it is the compiler's front end for compute_120 again; built as
#: compute_89 PTX the worst field reads 6.3e-6.  So every NVRTC builds the twin as compute_89 PTX for a compute
#: capability 12.x card.
TWIN_PTX_ARCH = "compute_89"


def twin_compile_target(nvrtc_version, compute_capability) -> str | None:
    """The virtual architecture the TEMPO twin is compiled for, or None for CuPy's own build (a cubin for the card).
    ``nvrtc_version`` is kept in the signature for callers (woof hex); every NVRTC measured needs the rule on 12.x."""
    cc = int(str(compute_capability))
    if 120 <= cc < 130:
        return TWIN_PTX_ARCH
    return None


def _nvjitlink_cubin(ptx: str, compute_capability, nvrtc_version) -> bytes | None:
    """``ptx`` linked into a cubin for the card by an nvJitLink of the NVRTC's CUDA major at least as new as it (no
    driver JIT); None when none is installed.
    THE BREAKAGE: a driver older than the NVRTC cannot read its PTX (a CUDA 13.4 driver refused NVRTC 13.5's,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION), and the card build of that NVRTC is the wrong reverse named above; the cubin
    nvJitLink writes from the same PTX runs on any driver of the same CUDA major."""
    import ctypes as c
    import ctypes.util
    import importlib.metadata
    import re
    candidates = []
    for package in ("nvidia-nvjitlink", "nvidia-nvjitlink-cu12", "nvidia-nvjitlink-cu13"):
        try:
            dist = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        candidates += [dist.locate_file(p) for p in dist.files or ()
                       if re.search(r"(?:libnvJitLink\.so(?:\.\d+)*|nvJitLink[^/]*\.dll)$", str(p))]
    system = ctypes.util.find_library("nvJitLink")
    if system:
        candidates.append(system)
    want = tuple(int(v) for v in tuple(nvrtc_version)[:2])
    lib = None
    for path in candidates:
        try:
            cand = c.CDLL(str(path))
            get_version = cand.nvJitLinkVersion
            get_version.argtypes, get_version.restype = [c.POINTER(c.c_uint), c.POINTER(c.c_uint)], c.c_int
            major, minor = c.c_uint(), c.c_uint()
            if not get_version(c.byref(major), c.byref(minor)) and (major.value, minor.value) >= want \
                    and major.value == want[0]:
                lib = cand
                break
        except (OSError, AttributeError):
            continue
    if lib is None:
        return None

    def api(name, types):
        f = getattr(lib, name)
        f.argtypes, f.restype = types, c.c_int
        return f

    create = api("nvJitLinkCreate", [c.POINTER(c.c_void_p), c.c_uint, c.POINTER(c.c_char_p)])
    destroy = api("nvJitLinkDestroy", [c.POINTER(c.c_void_p)])
    add = api("nvJitLinkAddData", [c.c_void_p, c.c_int, c.c_void_p, c.c_size_t, c.c_char_p])
    complete = api("nvJitLinkComplete", [c.c_void_p])
    get_size = api("nvJitLinkGetLinkedCubinSize", [c.c_void_p, c.POINTER(c.c_size_t)])
    get_data = api("nvJitLinkGetLinkedCubin", [c.c_void_p, c.c_void_p])
    log_size = api("nvJitLinkGetErrorLogSize", [c.c_void_p, c.POINTER(c.c_size_t)])
    log_data = api("nvJitLinkGetErrorLog", [c.c_void_p, c.c_void_p])
    handle = c.c_void_p()
    opts = (c.c_char_p * 1)(f"-arch=sm_{int(str(compute_capability))}".encode())
    if create(c.byref(handle), 1, opts):
        raise RuntimeError("nvJitLink could not start a link for the TEMPO twin")

    def check(code):
        if code:
            n = c.c_size_t()
            log_size(handle, c.byref(n))
            buf = c.create_string_buffer(max(1, n.value))
            log_data(handle, buf)
            raise RuntimeError(f"nvJitLink code {code} linking the TEMPO twin: {buf.value.decode('utf-8', 'replace')}")

    try:
        data = c.create_string_buffer(ptx.encode())
        check(add(handle, 2, data, len(data), b"tempo325_twin.ptx"))   # 2: NVJITLINK_INPUT_PTX
        check(complete(handle))
        n = c.c_size_t()
        check(get_size(handle, c.byref(n)))
        out = c.create_string_buffer(n.value)
        check(get_data(handle, out))
        return out.raw
    finally:
        destroy(c.byref(handle))


def load_twin_module(source: str, options: tuple, target: str | None):
    """The twin's module: CuPy's build when ``target`` is None, else NVRTC PTX for ``target`` loaded through the
    driver (kept beside CuPy's kernel cache, named by the digest of the source, options, target and NVRTC); when the
    driver is older than the NVRTC, that PTX linked for the card by nvJitLink (kept beside it as a cubin)."""
    import cupy as cp
    if target is None:
        return cp.RawModule(code=source, options=options)
    import hashlib
    from cupy.cuda import nvrtc
    from woof.nvrtc_cache_key import compile_program
    ver = nvrtc.getVersion()
    key = hashlib.sha256(repr((target, tuple(options), tuple(ver))).encode() + source.encode()).hexdigest()[:24]
    # CuPy's own kernel cache folder, by CuPy's own rule (cupy/cuda/_compiler_cache.py)
    cache = Path(os.environ.get("CUPY_CACHE_DIR") or os.path.expanduser("~/.cupy/kernel_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"gpuwm-tempo-twin-{key}.ptx"
    if not path.is_file():
        ptx = compile_program(source, list(options) + [f"-arch={target}"], name="tempo325_twin.cu",
                              target="ptx", nvrtc=nvrtc)
        ptx = (ptx.decode() if isinstance(ptx, bytes) else ptx).rstrip(chr(0))
        tmp = path.with_name(path.name + f".{os.getpid()}.part")
        tmp.write_text(ptx)
        tmp.replace(path)
    module = cp.RawModule(path=str(path))
    try:
        module.get_function("tempo_f32_stage_a_fwd")   # the driver builds the PTX here
    except cp.cuda.driver.CUDADriverError as error:
        if "UNSUPPORTED_PTX_VERSION" not in str(error):
            raise
        # THE BREAKAGE: a driver older than the NVRTC cannot read its PTX, and the card build of this NVRTC is the
        # wrong reverse named above; the same PTX is linked for the card by the NVRTC's own nvJitLink instead
        cc = cp.cuda.Device().compute_capability
        cubin_path = path.with_name(path.stem + f"-sm{cc}.cubin")
        if not cubin_path.is_file():
            cubin = _nvjitlink_cubin(path.read_text(), cc, ver)
            if cubin is None:
                raise RuntimeError(
                    f"the binary32 TEMPO twin on a compute capability 12.x card is built as {target} PTX (the "
                    f"NVRTC build for the card gives a wrong reverse), this driver cannot read PTX of NVRTC "
                    f"{ver[0]}.{ver[1]}, and no nvJitLink {ver[0]}.{ver[1]} or newer of CUDA {ver[0]} is installed "
                    f"to link it: install nvidia-nvjitlink of NVRTC's version (the woof [gpu-cu13] extra has it), "
                    f"or update the driver") from error
            tmp = cubin_path.with_name(cubin_path.name + f".{os.getpid()}.part")
            tmp.write_bytes(cubin)
            tmp.replace(cubin_path)
        module = cp.RawModule(path=str(cubin_path))
        module.get_function("tempo_f32_stage_a_fwd")
    return module


class Tempo325AnalyticalF32Twin:
    """Drop-in pure-FP32 stage-checkpointed generated twin for REAL UNREGULARIZED TEMPO v3.2.5."""

    def __init__(self, rt, nz_max: int, *, sedi_chunk: int = 163842,
                 slab_ops: int = 3200, check_pins_flag: bool = True):
        import cupy as cp
        from woof.core.tempo_fast import float_blob

        self.rt = rt
        self.nz_max = int(nz_max)
        self.regularized = False
        self.held_precip = False
        self.sedi_chunk = int(sedi_chunk)
        self.slab_ops = int(slab_ops)

        if rt.blob.dtype == cp.float32:
            self.blob_f32 = rt.blob
        else:
            b_host = cp.asnumpy(rt.blob)
            self.blob_f32 = cp.asarray(float_blob(b_host, rt.layout))

        self.source, self.manifest = generate_fast_f32_source(check=check_pins_flag)
        opts = (
            "-std=c++17",
            f"-DTEMPO_NZ_MAX={self.nz_max}",
            "-DTEMPO_GEN=325",
            "-DSEDI_BLOCK=64",
        )
        self.compile_target = twin_compile_target(cp.cuda.nvrtc.getVersion(), cp.cuda.Device().compute_capability)
        self.module = load_twin_module(self.source, opts, self.compile_target)
        self._k_check     = self.module.get_function("tempo_f32_check_micro")
        self._k_a_fwd     = self.module.get_function("tempo_f32_stage_a_fwd")
        self._k_a_tl      = self.module.get_function("tempo_f32_stage_a_tl")
        self._k_a_ad_p0d3 = self.module.get_function("tempo_f32_stage_a_ad_p0_df3")
        self._k_a_ad_p0d5 = self.module.get_function("tempo_f32_stage_a_ad_p0_df5")
        self._k_a_ad_p1d5 = self.module.get_function("tempo_f32_stage_a_ad_p1_df5")
        self._k_b_fwd     = self.module.get_function("tempo_f32_stage_b_fwd")
        self._k_b_tl      = self.module.get_function("tempo_f32_stage_b_tl")
        self._k_c_fwd     = self.module.get_function("tempo_f32_stage_c_fwd")
        self._k_c_tl      = self.module.get_function("tempo_f32_stage_c_tl")
        self._k_c_ad      = self.module.get_function("tempo_f32_stage_c_ad")
        self._k_sfc_fwd   = self.module.get_function("tempo_f32_sfc_fwd")
        self._k_sfc_tl    = self.module.get_function("tempo_f32_sfc_tl")
        self._k_sfc_ad    = self.module.get_function("tempo_f32_sfc_ad")
        self._k_cpass_ad  = self.module.get_function("tempo_f32_sedi_cloud_pass_ad")
        self._k_cloud_ad  = self.module.get_function("tempo_f32_sedi_cloud_ad")
        self._k_ice_ad    = self.module.get_function("tempo_f32_sedi_ice_ad")
        self._k_snow_ad   = self.module.get_function("tempo_f32_sedi_snow_ad")
        self._k_gsl_ad    = self.module.get_function("tempo_f32_sedi_graupel_sl_ad")
        self._k_geul_ad   = self.module.get_function("tempo_f32_sedi_graupel_eul_ad")
        self._k_rdry_ad   = self.module.get_function("tempo_f32_sedi_rain_dry_ad")
        self._k_rsl_ad    = self.module.get_function("tempo_f32_sedi_rain_sl_ad")
        self._k_reul_ad   = self.module.get_function("tempo_f32_sedi_rain_eul_ad")

        self._mt_tag = None
        self._mt_p = None
        self._mt_av = None
        self._sl_ck = None
        self._mt_cap = (0, 0, 0)

    def release(self) -> None:
        """Free reusable SL scratch buffers so downstream dynamics AD has full VRAM."""
        import cupy as cp
        self._mt_tag = None
        self._mt_p = None
        self._mt_av = None
        self._sl_ck = None
        self._mt_cap = (0, 0, 0, SL_SUB_BASE)
        cp.get_default_memory_pool().free_all_blocks()

    def _ensure_sl_scratch(self, nchunk: int, slab_ops: int, nz: int, sub_depth: int = SL_SUB_BASE):
        import cupy as cp
        nwarps = (nchunk + 31) // 32
        nin_max = 4 * nz + 2
        s_ops = int(slab_ops)
        s_p = int(s_ops * 1.25) + 256
        s_av = nin_max + s_ops + 16
        nz1 = nz + 1
        depth = int(sub_depth)
        cap = tuple(self._mt_cap) + (SL_SUB_BASE,) * (4 - len(self._mt_cap))
        if cap[0] < nwarps or cap[1] < s_ops or cap[2] < nz1 or cap[3] != depth:
            nw = max(nwarps, cap[0]) if cap[3] == depth else nwarps
            so = max(s_ops, cap[1])
            n1 = max(nz1, cap[2])
            sp = int(so * 1.25) + 256
            sav = nin_max + so + 16
            self._mt_tag = self._mt_p = self._mt_av = self._sl_ck = None
            self._mt_tag = cp.empty(nw * so * 32, dtype=cp.uint32)
            self._mt_p   = cp.empty(nw * sp * 32, dtype=cp.float32)
            self._mt_av  = cp.empty(nw * sav * 32, dtype=cp.float32)
            self._sl_ck  = cp.empty(nw * 10 * depth * n1 * 32, dtype=cp.float32)
            self._mt_cap = (nw, so, n1, depth)
        return self._mt_tag, self._mt_p, self._mt_av, self._sl_ck, s_ops, s_p, s_av

    def _sl_launch(self, rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, cols_g, n_g, cols_r, n_r,
                   chunk, slab_ops, sub_depth, retry_g, retry_r, ovf_dev):
        tag, p_buf, av, sl_ck, so, sp, sav = self._ensure_sl_scratch(chunk, slab_ops, nz, sub_depth)
        for i0 in range(0, n_g, chunk):
            nch = min(chunk, n_g - i0)
            self._k_gsl_ad(((nch + 63) // 64,), (64,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n), cols_g, np.int32(i0), np.int32(nch),
                rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                ybbar, sfcbar_raw, yabar, xbar, sl_ck,
                tag, p_buf, av, np.int32(so), np.int32(sp), np.int32(sav), np.int32(sub_depth),
                retry_g, ovf_dev))
        for i0 in range(0, n_r, chunk):
            nch = min(chunk, n_r - i0)
            self._k_rsl_ad(((nch + 63) // 64,), (64,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n),
                cols_r, np.int32(i0), np.int32(nch),
                rec["x_in"], rec["ya_buf"], rec["flags_buf"],
                ybbar, sfcbar_raw, yabar, xbar, sl_ck,
                tag, p_buf, av, np.int32(so), np.int32(sp), np.int32(sav), np.int32(sub_depth),
                retry_r, ovf_dev))

    def _sl_stage_b(self, rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar,
                    cols_g, n_g, cols_r, n_r, chunk, sub_depth, rec_sub):
        """Stage B semi-Lagrangian adjoint (graupel, rain). A column whose per-step tape or sub-step
        depth does not fit is skipped by the kernel before it writes anything, then rerun here with a
        doubled tape (up to SL_SLAB_MAX) or the depth it reported. The scratch for a rerun is never
        larger than the first pass's, because the rerun chunk shrinks as the tape grows."""
        import cupy as cp
        ovf_dev = cp.zeros(1, dtype=cp.int32)
        retry_g = cp.zeros(n, dtype=cp.int32)
        retry_r = cp.zeros(n, dtype=cp.int32)
        slab, depth = self.slab_ops, sub_depth
        self._sl_launch(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, cols_g, n_g, cols_r, n_r,
                        chunk, slab, depth, retry_g, retry_r, ovf_dev)
        budget = chunk * self.slab_ops * depth
        while True:
            again_g = cp.flatnonzero(retry_g).astype(cp.int32)
            again_r = cp.flatnonzero(retry_r).astype(cp.int32)
            ng, nr = int(again_g.size), int(again_r.size)
            if ng == 0 and nr == 0:
                return
            code = int(ovf_dev.item())
            if slab >= SL_SLAB_MAX and code < 1000000:
                raise RuntimeError(
                    f"Stage B semi-Lagrangian adjoint: {ng + nr} column(s) need more than {SL_SLAB_MAX} tape "
                    "entries in one sedimentation sub-step (the largest tape the kernel can address)")
            if code >= 1000000:
                depth = max(depth, code - 1000000)
            slab = min(2 * slab, SL_SLAB_MAX)
            self.release()
            rchunk = max(32, min(max(ng, nr), budget // (slab * depth)) // 32 * 32)
            retry_g[:] = 0
            retry_r[:] = 0
            ovf_dev[:] = 0
            self._sl_launch(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, again_g, ng, again_r, nr,
                            rchunk, slab, depth, retry_g, retry_r, ovf_dev)

    def _pack_x(self, fields: dict, cols, xpert=None):
        import cupy as cp
        nz = int(fields["t"].shape[0])
        ncol_total = int(fields["t"].shape[1])
        cols_arr = cp.asarray(cols, dtype=cp.int32)
        n = int(cols_arr.size)
        is_full = (n == ncol_total)
        x_in = cp.empty((12, nz, n), dtype=cp.float32)
        for j, k in enumerate(R.IN_FIELDS):
            arr = fields[k]
            if is_full and arr.dtype == cp.float32 and arr.flags.c_contiguous:
                x_in[j] = arr
            elif is_full:
                x_in[j] = cp.asarray(arr, dtype=cp.float32)
            else:
                x_in[j] = arr[:, cols_arr].astype(cp.float32)
        if xpert is not None:
            x_in += xpert.reshape(12, nz, n).astype(cp.float32)
        return x_in, nz, n

    def record(self, fields: dict, ctx: np.ndarray, cols, *, xpert=None, replay=None, keep=True,
               log_branches: bool = False, prune: bool = True):
        import cupy as cp
        x_in, nz, n = self._pack_x(fields, cols, xpert=xpert)
        c32 = _ctx_to_f32(ctx)
        ntot = nz * n
        nin = len(R.IN_FIELDS) * nz
        nout = len(R.OUT_FIELDS) * nz + len(R.OUT_SURFACE)

        did_micro = cp.empty(n, dtype=cp.uint8)
        col_any_qr = cp.empty(n, dtype=cp.uint8)
        col_any_qc = cp.empty(n, dtype=cp.uint8)
        col_sub_r = cp.empty(n, dtype=cp.uint8)
        col_sub_g = cp.empty(n, dtype=cp.uint8)
        col_sub_s = cp.empty(n, dtype=cp.uint8)
        col_sub_i = cp.empty(n, dtype=cp.uint8)
        ya_buf = cp.empty((28, nz, n), dtype=cp.float32)
        flags_buf = cp.empty((nz, n), dtype=cp.uint16)
        yb_buf = cp.empty((10, nz, n), dtype=cp.float32)
        sfc_raw = cp.empty((5, n), dtype=cp.float32)
        y_3d = cp.empty((9, nz, n), dtype=cp.float32)
        sfc_out = cp.empty((6, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        self._k_check(g_col, (128,), (self.blob_f32, np.int32(nz), np.int32(n), x_in, did_micro))
        self._k_a_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, flags_buf))
        self._k_b_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro,
                                      ya_buf, flags_buf, yb_buf, sfc_raw, col_any_qr, col_any_qc,
                                      col_sub_r, col_sub_g, col_sub_s, col_sub_i))
        self._k_c_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, yb_buf, y_3d))
        self._k_sfc_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), did_micro, ya_buf, sfc_raw, sfc_out))

        yout = cp.empty((nout, n), dtype=cp.float64)
        yout[:9 * nz] = y_3d.reshape(9 * nz, n).astype(cp.float64)
        yout[9 * nz:] = sfc_out.astype(cp.float64)

        rec = {
            "yout": yout,
            "n": n, "nz": nz, "nin": nin, "nout": nout,
            "c32": c32,
            "regularized": False,
            "total_tape_bytes": 0,
        }
        if keep:
            rec.update({
                "x_in": x_in, "did_micro": did_micro,
                "col_any_qr": col_any_qr, "col_any_qc": col_any_qc,
                "col_sub_r": col_sub_r, "col_sub_g": col_sub_g,
                "col_sub_s": col_sub_s, "col_sub_i": col_sub_i,
                "ya_buf": ya_buf, "flags_buf": flags_buf,
                "yb_buf": yb_buf, "sfc_raw": sfc_raw,
            })
        return rec

    def tl(self, rec: dict, xdot, scratch=False):
        import cupy as cp
        nz, n = rec["nz"], rec["n"]
        ntot = nz * n
        c32 = rec["c32"]
        xdot_f32 = cp.ascontiguousarray(xdot, dtype=cp.float32).reshape(12, nz, n)

        yadot = cp.zeros((28, nz, n), dtype=cp.float32)
        ybdot = cp.zeros((10, nz, n), dtype=cp.float32)
        sfcdot_raw = cp.zeros((5, n), dtype=cp.float32)
        ydot_3d = cp.empty((9, nz, n), dtype=cp.float32)
        sfcdot_out = cp.empty((6, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        self._k_a_tl(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], xdot_f32, rec["did_micro"], yadot))
        self._k_b_tl(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), rec["x_in"], xdot_f32, rec["did_micro"],
                                     rec["ya_buf"], yadot, rec["flags_buf"], ybdot, sfcdot_raw))
        self._k_c_tl(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), xdot_f32, rec["did_micro"],
                                      rec["ya_buf"], yadot, rec["yb_buf"], ybdot, ydot_3d))
        self._k_sfc_tl(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), rec["did_micro"],
                                       rec["ya_buf"], yadot, rec["sfc_raw"], sfcdot_raw, sfcdot_out))

        ydot = cp.empty((rec["nout"], n), dtype=cp.float64)
        ydot[:9 * nz] = ydot_3d.reshape(9 * nz, n).astype(cp.float64)
        ydot[9 * nz:] = sfcdot_out.astype(cp.float64)
        return ydot

    def adj(self, rec: dict, ybar, scratch=False):
        import cupy as cp
        nz, n = rec["nz"], rec["n"]
        ntot = nz * n
        c32 = rec["c32"]
        semi_sedi = int(c32["semi_sedi_flag"][0])
        yb_in = cp.ascontiguousarray(ybar, dtype=cp.float32)
        ybar_3d = cp.ascontiguousarray(yb_in[:9 * nz]).reshape(9, nz, n)
        sfcbar_in = cp.ascontiguousarray(yb_in[9 * nz:])

        xbar = cp.zeros((12, nz, n), dtype=cp.float32)
        yabar = cp.zeros((28, nz, n), dtype=cp.float32)
        ybbar = cp.zeros((10, nz, n), dtype=cp.float32)
        sfcbar_raw = cp.zeros((5, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        g_cell128 = ((ntot + 127) // 128,)

        self._k_sfc_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                       rec["did_micro"], rec["ya_buf"], rec["sfc_raw"], sfcbar_in, sfcbar_raw))
        self._k_c_ad(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                      rec["did_micro"], rec["ya_buf"], rec["yb_buf"],
                                      ybar_3d, xbar, yabar, ybbar))

        self._k_cpass_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], ybbar, yabar))
        active_qc = cp.flatnonzero(rec["col_any_qc"]).astype(cp.int32)
        n_qc = int(active_qc.size)
        if n_qc > 0:
            self._k_cloud_ad(((n_qc + 127) // 128,), (128,), (
                self.blob_f32, c32, np.int32(nz), np.int32(n), active_qc, np.int32(n_qc),
                rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
        self._k_ice_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                       cp.argsort(rec["col_sub_i"]).astype(cp.int32), np.int32(n),
                                       rec["x_in"], rec["did_micro"],
                                       rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
        self._k_snow_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                        cp.argsort(rec["col_sub_s"]).astype(cp.int32), np.int32(n),
                                        rec["x_in"], rec["did_micro"],
                                        rec["ya_buf"], rec["yb_buf"], rec["flags_buf"],
                                        ybbar, sfcbar_raw, yabar, xbar))

        self._k_rdry_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], rec["col_any_qr"], ybbar, yabar))
        active_qr = cp.flatnonzero(rec["col_any_qr"]).astype(cp.int32)
        n_qr = int(active_qr.size)
        if n_qr > 1:
            active_qr = active_qr[cp.argsort(rec["col_sub_r"][active_qr])]

        if semi_sedi:
            rec_sub = int(rec["col_sub_g"].max().item()) if n > 0 else 0
            if n_qr > 0:
                rec_sub = max(rec_sub, int(rec["col_sub_r"][active_qr].max().item()))
            sub_depth, chunk = sl_scratch_plan(self.sedi_chunk, n, rec_sub)
            order_g = cp.argsort(rec["col_sub_g"]).astype(cp.int32)
            self._sl_stage_b(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar,
                             order_g, n, active_qr, n_qr, chunk, sub_depth, rec_sub)
        else:
            self._k_geul_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                            rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                                            ybbar, sfcbar_raw, yabar, xbar))
            if n_qr > 0:
                self._k_reul_ad(((n_qr + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), active_qr, np.int32(n_qr),
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))

        fl_flat = rec["flags_buf"].ravel()
        did_all = bool(cp.all(rec["did_micro"] != 0))
        if did_all:
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(~m_r).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero((fl_flat & np.uint16(0x3BD)) != 0).astype(cp.int32)
        else:
            did_flat = cp.broadcast_to(rec["did_micro"][None, :] != 0, (nz, n)).ravel()
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(did_flat & (~m_r)).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(did_flat & m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero(did_flat & ((fl_flat & np.uint16(0x3BD)) != 0)).astype(cp.int32)

        for kern, idxs in (
            (self._k_a_ad_p0d3, idx_p0d3),
            (self._k_a_ad_p0d5, idx_p0d5),
            (self._k_a_ad_p1d5, idx_p1d5),
        ):
            n_act = int(idxs.size)
            if n_act > 0:
                kern(((n_act + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n),
                    idxs, np.int32(n_act), rec["x_in"], yabar, xbar))

        return xbar.reshape(12 * nz, n).astype(cp.float64)

    def tl_dd(self, rec: dict, xdot):
        return self.tl(rec, xdot)

    def adj_dd(self, rec: dict, ybar):
        return self.adj(rec, ybar)
