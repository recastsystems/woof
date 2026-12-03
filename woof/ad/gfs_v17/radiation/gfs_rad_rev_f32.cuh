// SPDX-License-Identifier: Apache-2.0
// Pure-FP32 reverse-mode scalar (gad_f32::AV, 8 bytes, 0 .f64 PTX ops) for source-generated
// GFS v17 RRTMGP radiation adjoints. Supports both warp-local L1/L2-hot tape (lw_rev/sw_rev)
// and coalesced global-store tape (prep/post/dcyc2t3).
#pragma once
#include "gfs_rad_df32.cuh"

namespace gad_f32 {

template <typename T> struct is_num { static constexpr bool value = false; };
template <> struct is_num<float> { static constexpr bool value = true; };
template <> struct is_num<int> { static constexpr bool value = true; };
template <> struct is_num<unsigned int> { static constexpr bool value = true; };
template <> struct is_num<long> { static constexpr bool value = true; };
template <> struct is_num<unsigned long> { static constexpr bool value = true; };
template <> struct is_num<long long> { static constexpr bool value = true; };
template <> struct is_num<unsigned long long> { static constexpr bool value = true; };
template <bool B, typename T = void> struct en_if {};
template <typename T> struct en_if<true, T> { typedef T type; };
#define GADF_NUM(U) typename = typename gad_f32::en_if<gad_f32::is_num<U>::value>::type

struct CtxF32 {
  int* pa; int* pb; float* da; float* db;          // 20 B/node total (with adj)
  float* adj;                                      // self-zeroing on sweep
  int* cnt;                                        // [nthr] (< 0 disables recording)
  int cap;
  int stride;                                      // nthr for legacy; 32 for warp-local
  int warp_local;                                  // 1 => slot = (blockIdx.x*cap + n)*32 + threadIdx.x
  unsigned long long* outs; int* nout; int ocap;   // [ocap][stride] (ocap==0 for fused rev)
  int* overflow;
  int* maxcnt;
};

}  // namespace gad_f32

extern "C" { __constant__ gad_f32::CtxF32 gad_ctx_f32; }

namespace gad_f32 {

__device__ __forceinline__ int tid() { return (int)((long long)blockIdx.x * blockDim.x + threadIdx.x); }

__device__ __forceinline__ long long slot_idx(int n, int t) {
  if (gad_ctx_f32.warp_local) {
    return ((long long)blockIdx.x * (long long)gad_ctx_f32.cap + (long long)n) * 32LL + (long long)threadIdx.x;
  }
  return (long long)n * (long long)gad_ctx_f32.stride + (long long)t;
}

__device__ __noinline__ int push_slow(int a, float pa_, int b, float pb_) {
  const int t = tid();
  const int n = gad_ctx_f32.cnt[t];
  if (n < 0) return -1;
  if (n >= gad_ctx_f32.cap) { *gad_ctx_f32.overflow = 1; return -1; }
  const long long s = slot_idx(n, t);
  gad_ctx_f32.pa[s] = a; gad_ctx_f32.da[s] = pa_; gad_ctx_f32.pb[s] = b; gad_ctx_f32.db[s] = pb_; gad_ctx_f32.adj[s] = 0.0f;
  gad_ctx_f32.cnt[t] = n + 1;
  return n;
}

__device__ __forceinline__ int push(int a, float pa_, int b, float pb_) {
  if (a == -1 && b == -1) return -1;
  return push_slow(a, pa_, b, pb_);
}

__device__ __noinline__ void record_store(const void* p) {
  const int t = tid();
  const int n = gad_ctx_f32.nout[t];
  if (n >= gad_ctx_f32.ocap) { *gad_ctx_f32.overflow = 2; return; }
  gad_ctx_f32.outs[(long long)n * gad_ctx_f32.stride + t] = (unsigned long long)p;
  gad_ctx_f32.nout[t] = n + 1;
}

struct AV {
  float v;
  int i;
  __device__ __forceinline__ AV() : v(0.0f), i(-1) {}
  __device__ __forceinline__ AV(float v_, int i_) : v(v_), i(i_) {}
  template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV(U x) : v((float)x), i(-1) {}
  __device__ __forceinline__ AV(const AV& o) = default;
  __device__ __forceinline__ AV& operator=(const AV& o) {
    if (gad_ctx_f32.ocap > 0 && __isGlobal(this)) {
      const int n = (o.i == -1) ? -1 : push_slow(o.i, 1.0f, -1, 0.0f);
      v = o.v; i = n;
      record_store(this);
    } else {
      v = o.v; i = o.i;
    }
    return *this;
  }
  template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV& operator=(U x) { return (*this = AV((float)x, -1)); }
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator unsigned int() const { return (unsigned int)v; }
  __device__ __forceinline__ explicit operator long long() const { return (long long)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
  explicit operator double() const = delete;
  explicit operator float() const = delete;
  __device__ __forceinline__ AV operator+() const { return *this; }
  __device__ __forceinline__ AV operator-() const { return AV(-v, push(i, -1.0f, -1, 0.0f)); }
  __device__ __forceinline__ AV& operator+=(const AV& o);
  __device__ __forceinline__ AV& operator-=(const AV& o);
  __device__ __forceinline__ AV& operator*=(const AV& o);
  __device__ __forceinline__ AV& operator/=(const AV& o);
};

__device__ __forceinline__ AV operator+(const AV& a, const AV& b) {
  if (a.i == -1) return AV(a.v + b.v, b.i);
  if (b.i == -1) return AV(a.v + b.v, a.i);
  return AV(a.v + b.v, push_slow(a.i, 1.0f, b.i, 1.0f));
}
__device__ __forceinline__ AV operator-(const AV& a, const AV& b) {
  if (b.i == -1) return AV(a.v - b.v, a.i);
  return AV(a.v - b.v, push_slow(a.i, 1.0f, b.i, -1.0f));
}
__device__ __forceinline__ AV operator*(const AV& a, const AV& b) {
  const float prod = a.v * b.v;
  if (a.i == -1) {
    if (b.i == -1 || a.v == 0.0f) return AV(prod, -1);
    if (a.v == 1.0f) return AV(prod, b.i);
    return AV(prod, push_slow(b.i, a.v, -1, 0.0f));
  }
  if (b.i == -1) {
    if (b.v == 0.0f) return AV(prod, -1);
    if (b.v == 1.0f) return AV(prod, a.i);
    return AV(prod, push_slow(a.i, b.v, -1, 0.0f));
  }
  return AV(prod, push_slow(a.i, b.v, b.i, a.v));
}
__device__ __forceinline__ AV operator/(const AV& a, const AV& b) {
  const float r = a.v / b.v;
  if (a.i == -1 && b.i == -1) return AV(r, -1);
  if (b.i == -1 && b.v == 1.0f) return AV(r, a.i);
  return AV(r, push_slow(a.i, 1.0f / b.v, b.i, -r / b.v));
}
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator+(const AV& a, U b) { return a + AV(b); }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator+(U a, const AV& b) { return AV(a) + b; }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator-(const AV& a, U b) { return a - AV(b); }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator-(U a, const AV& b) { return AV(a) - b; }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator*(const AV& a, U b) { return a * AV(b); }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator*(U a, const AV& b) { return AV(a) * b; }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator/(const AV& a, U b) { return a / AV(b); }
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV operator/(U a, const AV& b) { return AV(a) / b; }

__device__ __forceinline__ AV& AV::operator+=(const AV& o) { return (*this = *this + o); }
__device__ __forceinline__ AV& AV::operator-=(const AV& o) { return (*this = *this - o); }
__device__ __forceinline__ AV& AV::operator*=(const AV& o) { return (*this = *this * o); }
__device__ __forceinline__ AV& AV::operator/=(const AV& o) { return (*this = *this / o); }

#define GADF_CMP(OP) \
  __device__ __forceinline__ bool operator OP(const AV& a, const AV& b) { return a.v OP b.v; } \
  template <typename U, GADF_NUM(U)> __device__ __forceinline__ bool operator OP(const AV& a, U b) { return a.v OP (float)b; } \
  template <typename U, GADF_NUM(U)> __device__ __forceinline__ bool operator OP(U a, const AV& b) { return (float)a OP b.v; }
GADF_CMP(<) GADF_CMP(<=) GADF_CMP(>) GADF_CMP(>=) GADF_CMP(==) GADF_CMP(!=)
#undef GADF_CMP

__device__ __forceinline__ AV exp(const AV& x) { const float e = ::expf(x.v); return AV(e, push(x.i, e, -1, 0.0f)); }
__device__ __forceinline__ AV log(const AV& x) { return AV(::logf(x.v), push(x.i, 1.0f / x.v, -1, 0.0f)); }
__device__ __forceinline__ AV sqrt(const AV& x) { const float s = ::sqrtf(x.v); return AV(s, push(x.i, s > 0.0f ? 0.5f / s : 0.0f, -1, 0.0f)); }
__device__ __forceinline__ AV fabs(const AV& x) { return AV(::fabsf(x.v), push(x.i, x.v > 0.0f ? 1.0f : (x.v < 0.0f ? -1.0f : 0.0f), -1, 0.0f)); }
__device__ __forceinline__ AV cos(const AV& x) { float s, c; sincos_pure(x.v, s, c); return AV(c, push(x.i, -s, -1, 0.0f)); }
__device__ __forceinline__ AV sin(const AV& x) { float s, c; sincos_pure(x.v, s, c); return AV(s, push(x.i, c, -1, 0.0f)); }
__device__ __forceinline__ AV cos_pure(const AV& x) { return cos(x); }
__device__ __forceinline__ AV sin_pure(const AV& x) { return sin(x); }
__device__ __forceinline__ AV pow(const AV& a, const AV& b) {
  const float r = ::powf(a.v, b.v);
  if (a.i == -1 && b.i == -1) return AV(r, -1);
  const float dA = (b.v == 0.0f) ? 0.0f : (a.v != 0.0f ? b.v * r / a.v : (b.v == 1.0f ? 1.0f : 0.0f));
  const float dB = (a.v > 0.0f) ? r * ::logf(a.v) : 0.0f;
  return AV(r, push_slow(a.i, dA, b.i, dB));
}
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV pow(const AV& a, U b) {
  const float tb = (float)b, r = ::powf(a.v, tb);
  if (a.i == -1) return AV(r, -1);
  const float dA = (tb == 0.0f) ? 0.0f : (a.v != 0.0f ? tb * r / a.v : (tb == 1.0f ? 1.0f : 0.0f));
  return AV(r, push_slow(a.i, dA, -1, 0.0f));
}
template <typename U, GADF_NUM(U)> __device__ __forceinline__ AV pow(U a, const AV& b) { return pow(AV(a), b); }
__device__ __forceinline__ AV trunc(const AV& x) { return AV(::truncf(x.v), -1); }
__device__ __forceinline__ AV round(const AV& x) { return AV(::roundf(x.v), -1); }
__device__ __forceinline__ AV floor(const AV& x) { return AV(::floorf(x.v), -1); }
__device__ __forceinline__ AV ceil(const AV& x) { return AV(::ceilf(x.v), -1); }

// ---- in-kernel helpers for checkpointed warp-local reverse sweeps ----
__device__ __forceinline__ AV leaf(float v, int slot) { return AV(v, -(2 + slot)); }

__device__ __forceinline__ void seed_local(int t, const AV& x, float s, float* loc_adj) {
  if (s == 0.0f) return;
  const int idx = x.i;
  if (idx >= 0) gad_ctx_f32.adj[slot_idx(idx, t)] += s;
  else if (idx <= -2) loc_adj[-(idx + 2)] += s;
}

__device__ __noinline__ void sweep_local(int t, float* loc_adj, int& local_maxcnt) {
  const int cnt = gad_ctx_f32.cnt[t];
  if (cnt > local_maxcnt) local_maxcnt = cnt;
  if (cnt <= 0) { gad_ctx_f32.cnt[t] = 0; return; }
  const long long base = gad_ctx_f32.warp_local
      ? ((long long)blockIdx.x * (long long)gad_ctx_f32.cap * 32LL + (long long)threadIdx.x)
      : (long long)t;
  const long long step = gad_ctx_f32.warp_local ? 32LL : (long long)gad_ctx_f32.stride;
  for (int n = cnt - 1; n >= 0; --n) {
    const long long s = base + (long long)n * step;
    const float a = gad_ctx_f32.adj[s];
    if (a == 0.0f) continue;
    gad_ctx_f32.adj[s] = 0.0f;
    const int pa = gad_ctx_f32.pa[s], pb = gad_ctx_f32.pb[s];
    if (pa >= 0) gad_ctx_f32.adj[base + (long long)pa * step] += a * gad_ctx_f32.da[s];
    else if (pa <= -2) loc_adj[-(pa + 2)] += a * gad_ctx_f32.da[s];
    if (pb >= 0) gad_ctx_f32.adj[base + (long long)pb * step] += a * gad_ctx_f32.db[s];
    else if (pb <= -2) loc_adj[-(pb + 2)] += a * gad_ctx_f32.db[s];
  }
  gad_ctx_f32.cnt[t] = 0;
}

}  // namespace gad_f32

// ---- reverse sweep for legacy global-store kernels (prep, post, dcyc2t3) ----
struct GadRangeF32 { unsigned long long lo, hi; long long gid0; };

extern "C" __global__ void gad_f32_capture(long long nthr, int* onode) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int n = gad_ctx_f32.nout[t];
  const long long stride = gad_ctx_f32.stride;
  for (int j = 0; j < n; ++j)
    onode[(long long)j * stride + t] = ((const gad_f32::AV*)gad_ctx_f32.outs[(long long)j * stride + t])->i;
}

extern "C" __global__ void gad_f32_seed(long long nthr, const GadRangeF32* rg, int nrg, float* A, int* missing,
                                        const int* onode) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int n = gad_ctx_f32.nout[t];
  const long long stride = gad_ctx_f32.stride;
  for (int j = 0; j < n; ++j) {
    const unsigned long long p = gad_ctx_f32.outs[(long long)j * stride + t];
    long long gid = -1;
    for (int r = 0; r < nrg; ++r)
      if (p >= rg[r].lo && p < rg[r].hi) { gid = rg[r].gid0 + (long long)((p - rg[r].lo) / 8ull); break; }
    if (gid < 0) { *missing = 1; continue; }
    const float s = A[gid];
    A[gid] = 0.0f;
    const int node = onode[(long long)j * stride + t];
    if (node >= 0 && s != 0.0f) gad_ctx_f32.adj[(long long)node * stride + t] += s;
  }
}

extern "C" __global__ void gad_f32_sweep(long long nthr, float* A) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int cnt = gad_ctx_f32.cnt[t];
  if (cnt > 0 && gad_ctx_f32.maxcnt) atomicMax(gad_ctx_f32.maxcnt, cnt);
  const long long stride = gad_ctx_f32.stride;
  for (int n = cnt - 1; n >= 0; --n) {
    const long long s = (long long)n * stride + t;
    const float a = gad_ctx_f32.adj[s];
    if (a == 0.0f) continue;
    gad_ctx_f32.adj[s] = 0.0f;
    const int pa = gad_ctx_f32.pa[s], pb = gad_ctx_f32.pb[s];
    if (pa >= 0) gad_ctx_f32.adj[(long long)pa * stride + t] += a * gad_ctx_f32.da[s];
    else if (pa <= -2) atomicAdd(&A[-(long long)(pa + 2)], a * gad_ctx_f32.da[s]);
    if (pb >= 0) gad_ctx_f32.adj[(long long)pb * stride + t] += a * gad_ctx_f32.db[s];
    else if (pb <= -2) atomicAdd(&A[-(long long)(pb + 2)], a * gad_ctx_f32.db[s]);
  }
  gad_ctx_f32.cnt[t] = 0;
  if (gad_ctx_f32.nout) gad_ctx_f32.nout[t] = 0;
}

extern "C" __global__ void gad_f32_tag(long long n, int gid0, int* idx_words) {
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) idx_words[2 * j + 1] = -(2 + gid0 + (int)j);
}

extern "C" __global__ void gad_f32_passive(long long n, int* idx_words) {
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) idx_words[2 * j + 1] = -1;
}
