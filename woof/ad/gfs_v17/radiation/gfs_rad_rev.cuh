// SPDX-License-Identifier: Apache-2.0
// Reverse-mode scalar for the GFS v17 radiation twin (gpuwm.ad.gfs_v17.radiation).
//
// The twin compiles the forward source gpuwm/core/kernels/gfs_rrtmgp.cu, pinned by sha256, with
// its real type R replaced by gad::AV. Every operation on an AV runs the forward's own double
// arithmetic (no contraction: the module is built with --fmad=false) and appends one node with
// its two partial derivatives to the thread's coalesced tape (layout [node][thread]).
#pragma once

namespace gad {

template <typename T> struct is_num { static constexpr bool value = false; };
template <> struct is_num<double> { static constexpr bool value = true; };
template <> struct is_num<float> { static constexpr bool value = true; };
template <> struct is_num<int> { static constexpr bool value = true; };
template <> struct is_num<unsigned int> { static constexpr bool value = true; };
template <> struct is_num<long> { static constexpr bool value = true; };
template <> struct is_num<unsigned long> { static constexpr bool value = true; };
template <> struct is_num<long long> { static constexpr bool value = true; };
template <> struct is_num<unsigned long long> { static constexpr bool value = true; };
template <bool B, typename T = void> struct en_if {};
template <typename T> struct en_if<true, T> { typedef T type; };
#define GAD_NUM(U) typename = typename gad::en_if<gad::is_num<U>::value>::type

struct Ctx {
  int* pa; int* pb; double* da; double* db;        // [cap][stride] coalesced across threads
  double* adj;                                     // [cap][stride], self-zeroing on sweep
  int* cnt;                                        // [stride] (< 0 disables recording)
  int cap;
  int stride;
  unsigned long long* outs; int* nout; int ocap;   // [ocap][stride] (ocap==0: stores are not recorded)
  int* overflow;
  int* maxcnt;                                     // [1] high-water mark of cnt
};

}  // namespace gad

extern "C" { __constant__ gad::Ctx gad_ctx; }

namespace gad {

__device__ __forceinline__ int tid() { return (int)((long long)blockIdx.x * blockDim.x + threadIdx.x); }

__device__ __noinline__ long long push_slow(long long a, double pa_, long long b, double pb_) {
  const int t = tid();
  const int n = gad_ctx.cnt[t];
  if (n < 0) return -1;
  if (n >= gad_ctx.cap) { *gad_ctx.overflow = 1; return -1; }
  const int s = n * gad_ctx.stride + t;
  gad_ctx.pa[s] = (int)a; gad_ctx.da[s] = pa_; gad_ctx.pb[s] = (int)b; gad_ctx.db[s] = pb_;
  gad_ctx.cnt[t] = n + 1;
  return (long long)n;
}

__device__ __forceinline__ long long push(long long a, double pa_, long long b, double pb_) {
  if (a == -1 && b == -1) return -1;
  return push_slow(a, pa_, b, pb_);
}

__device__ __noinline__ void record_store(const void* p) {
  const int t = tid();
  const int n = gad_ctx.nout[t];
  if (n >= gad_ctx.ocap) { *gad_ctx.overflow = 2; return; }
  gad_ctx.outs[(long long)n * gad_ctx.stride + t] = (unsigned long long)p;
  gad_ctx.nout[t] = n + 1;
}

struct AV {
  double v;
  long long i;
  __device__ __forceinline__ AV() : v(0.0), i(-1) {}
  __device__ __forceinline__ AV(double v_, long long i_) : v(v_), i(i_) {}
  template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV(U x) : v((double)x), i(-1) {}
  __device__ __forceinline__ AV(const AV& o) = default;
  __device__ __forceinline__ AV& operator=(const AV& o) {
    if (gad_ctx.ocap > 0 && __isGlobal(this)) {
      const long long n = (o.i == -1) ? -1 : push_slow(o.i, 1.0, -1, 0.0);
      v = o.v; i = n;
      record_store(this);
    } else {
      v = o.v; i = o.i;
    }
    return *this;
  }
  template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV& operator=(U x) { return (*this = AV((double)x, -1)); }
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator unsigned int() const { return (unsigned int)v; }
  __device__ __forceinline__ explicit operator long long() const { return (long long)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0; }
  explicit operator double() const = delete;
  explicit operator float() const = delete;
  __device__ __forceinline__ AV operator+() const { return *this; }
  __device__ __forceinline__ AV operator-() const { return AV(-v, push(i, -1.0, -1, 0.0)); }
  __device__ __forceinline__ AV& operator+=(const AV& o);
  __device__ __forceinline__ AV& operator-=(const AV& o);
  __device__ __forceinline__ AV& operator*=(const AV& o);
  __device__ __forceinline__ AV& operator/=(const AV& o);
};

__device__ __forceinline__ AV operator+(const AV& a, const AV& b) {
  if (a.i == -1) return AV(a.v + b.v, b.i);
  if (b.i == -1) return AV(a.v + b.v, a.i);
  return AV(a.v + b.v, push_slow(a.i, 1.0, b.i, 1.0));
}
__device__ __forceinline__ AV operator-(const AV& a, const AV& b) {
  if (b.i == -1) return AV(a.v - b.v, a.i);
  return AV(a.v - b.v, push_slow(a.i, 1.0, b.i, -1.0));
}
__device__ __forceinline__ AV operator*(const AV& a, const AV& b) {
  const double prod = a.v * b.v;
  if (a.i == -1) {
    if (b.i == -1 || a.v == 0.0) return AV(prod, -1);
    if (a.v == 1.0) return AV(prod, b.i);
    return AV(prod, push_slow(b.i, a.v, -1, 0.0));
  }
  if (b.i == -1) {
    if (b.v == 0.0) return AV(prod, -1);
    if (b.v == 1.0) return AV(prod, a.i);
    return AV(prod, push_slow(a.i, b.v, -1, 0.0));
  }
  return AV(prod, push_slow(a.i, b.v, b.i, a.v));
}
__device__ __forceinline__ AV operator/(const AV& a, const AV& b) {
  const double r = a.v / b.v;
  if (a.i == -1 && b.i == -1) return AV(r, -1);
  if (b.i == -1 && b.v == 1.0) return AV(r, a.i);
  return AV(r, push_slow(a.i, 1.0 / b.v, b.i, -r / b.v));
}
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator+(const AV& a, U b) { return a + AV(b); }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator+(U a, const AV& b) { return AV(a) + b; }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator-(const AV& a, U b) { return a - AV(b); }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator-(U a, const AV& b) { return AV(a) - b; }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator*(const AV& a, U b) { return a * AV(b); }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator*(U a, const AV& b) { return AV(a) * b; }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator/(const AV& a, U b) { return a / AV(b); }
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV operator/(U a, const AV& b) { return AV(a) / b; }

__device__ __forceinline__ AV& AV::operator+=(const AV& o) { return (*this = *this + o); }
__device__ __forceinline__ AV& AV::operator-=(const AV& o) { return (*this = *this - o); }
__device__ __forceinline__ AV& AV::operator*=(const AV& o) { return (*this = *this * o); }
__device__ __forceinline__ AV& AV::operator/=(const AV& o) { return (*this = *this / o); }

#define GAD_CMP(OP) \
  __device__ __forceinline__ bool operator OP(const AV& a, const AV& b) { return a.v OP b.v; } \
  template <typename U, GAD_NUM(U)> __device__ __forceinline__ bool operator OP(const AV& a, U b) { return a.v OP (double)b; } \
  template <typename U, GAD_NUM(U)> __device__ __forceinline__ bool operator OP(U a, const AV& b) { return (double)a OP b.v; }
GAD_CMP(<) GAD_CMP(<=) GAD_CMP(>) GAD_CMP(>=) GAD_CMP(==) GAD_CMP(!=)
#undef GAD_CMP

__device__ __forceinline__ AV exp(const AV& x) { const double e = ::exp(x.v); return AV(e, push(x.i, e, -1, 0.0)); }
__device__ __forceinline__ AV log(const AV& x) { return AV(::log(x.v), push(x.i, 1.0 / x.v, -1, 0.0)); }
__device__ __forceinline__ AV sqrt(const AV& x) { const double s = ::sqrt(x.v); return AV(s, push(x.i, s > 0.0 ? 0.5 / s : 0.0, -1, 0.0)); }
__device__ __forceinline__ AV fabs(const AV& x) { return AV(::fabs(x.v), push(x.i, x.v > 0.0 ? 1.0 : (x.v < 0.0 ? -1.0 : 0.0), -1, 0.0)); }
__device__ __forceinline__ AV cos(const AV& x) { return AV(::cos(x.v), push(x.i, -::sin(x.v), -1, 0.0)); }
__device__ __forceinline__ AV sin(const AV& x) { return AV(::sin(x.v), push(x.i, ::cos(x.v), -1, 0.0)); }
__device__ __forceinline__ AV pow(const AV& a, const AV& b) {
  const double r = ::pow(a.v, b.v);
  if (a.i == -1 && b.i == -1) return AV(r, -1);
  const double dA = (b.v == 0.0) ? 0.0 : (a.v != 0.0 ? b.v * r / a.v : (b.v == 1.0 ? 1.0 : 0.0));
  const double dB = (a.v > 0.0) ? r * ::log(a.v) : 0.0;
  return AV(r, push_slow(a.i, dA, b.i, dB));
}
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV pow(const AV& a, U b) {
  const double tb = (double)b, r = ::pow(a.v, tb);
  if (a.i == -1) return AV(r, -1);
  const double dA = (tb == 0.0) ? 0.0 : (a.v != 0.0 ? tb * r / a.v : (tb == 1.0 ? 1.0 : 0.0));
  return AV(r, push_slow(a.i, dA, -1, 0.0));
}
template <typename U, GAD_NUM(U)> __device__ __forceinline__ AV pow(U a, const AV& b) { return pow(AV(a), b); }
__device__ __forceinline__ AV trunc(const AV& x) { return AV(::trunc(x.v), -1); }
__device__ __forceinline__ AV round(const AV& x) { return AV(::round(x.v), -1); }
__device__ __forceinline__ AV floor(const AV& x) { return AV(::floor(x.v), -1); }
__device__ __forceinline__ AV ceil(const AV& x) { return AV(::ceil(x.v), -1); }

// ---- in-kernel helpers: a one-thread tape swept inside a test kernel (tests/_gfsv17_sw_beam_reference.py) ----
__device__ __forceinline__ AV leaf(double v, int slot) { return AV(v, -(2LL + slot)); }

__device__ __forceinline__ void seed_local(int t, const AV& x, double s, double* loc_adj) {
  if (s == 0.0) return;
  const int idx = (int)x.i;
  if (idx >= 0) gad_ctx.adj[(long long)idx * gad_ctx.stride + t] += s;
  else if (idx <= -2) loc_adj[-(idx + 2)] += s;
}

__device__ __noinline__ void sweep_local(int t, double* loc_adj, int& local_maxcnt) {
  const int cnt = gad_ctx.cnt[t];
  if (cnt > local_maxcnt) local_maxcnt = cnt;
  if (cnt <= 0) { gad_ctx.cnt[t] = 0; return; }
  const int stride = gad_ctx.stride;
  for (int n = cnt - 1; n >= 0; --n) {
    const int s = n * stride + t;
    const double a = gad_ctx.adj[s];
    if (a == 0.0) continue;
    gad_ctx.adj[s] = 0.0;
    const int pa = gad_ctx.pa[s], pb = gad_ctx.pb[s];
    if (pa >= 0) gad_ctx.adj[pa * stride + t] += a * gad_ctx.da[s];
    else if (pa <= -2) loc_adj[-(pa + 2)] += a * gad_ctx.da[s];
    if (pb >= 0) gad_ctx.adj[pb * stride + t] += a * gad_ctx.db[s];
    else if (pb <= -2) loc_adj[-(pb + 2)] += a * gad_ctx.db[s];
  }
  gad_ctx.cnt[t] = 0;
}

}  // namespace gad

// ---- the reverse sweep of every taped kernel (prep, the solvers, their sums, post, dcyc2t3) ----
struct GadRange { unsigned long long lo, hi; long long gid0; };

extern "C" __global__ void gad_capture(long long nthr, long long* onode) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int n = gad_ctx.nout[t];
  const long long stride = gad_ctx.stride;
  for (int j = 0; j < n; ++j)
    onode[(long long)j * stride + t] = ((const gad::AV*)gad_ctx.outs[(long long)j * stride + t])->i;
}

extern "C" __global__ void gad_seed(long long nthr, const GadRange* rg, int nrg, double* A, int* missing,
                                    const long long* onode) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int n = gad_ctx.nout[t];
  const long long stride = gad_ctx.stride;
  for (int j = 0; j < n; ++j) {
    const unsigned long long p = gad_ctx.outs[(long long)j * stride + t];
    long long gid = -1;
    for (int r = 0; r < nrg; ++r)
      if (p >= rg[r].lo && p < rg[r].hi) { gid = rg[r].gid0 + (long long)((p - rg[r].lo) / 16ull); break; }
    if (gid < 0) { *missing = 1; continue; }
    const double s = A[gid];
    A[gid] = 0.0;
    const long long node = onode[(long long)j * stride + t];
    if (node >= 0 && s != 0.0) gad_ctx.adj[node * stride + t] += s;
  }
}

extern "C" __global__ void gad_sweep(long long nthr, double* A) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int cnt = gad_ctx.cnt[t];
  if (cnt > 0 && gad_ctx.maxcnt) atomicMax(gad_ctx.maxcnt, cnt);
  const long long stride = gad_ctx.stride;
  for (int n = cnt - 1; n >= 0; --n) {
    const long long s = (long long)n * stride + t;
    const double a = gad_ctx.adj[s];
    if (a == 0.0) continue;
    gad_ctx.adj[s] = 0.0;
    const int pa = gad_ctx.pa[s], pb = gad_ctx.pb[s];
    if (pa >= 0) gad_ctx.adj[(long long)pa * stride + t] += a * gad_ctx.da[s];
    else if (pa <= -2) atomicAdd(&A[-(long long)(pa + 2)], a * gad_ctx.da[s]);
    if (pb >= 0) gad_ctx.adj[(long long)pb * stride + t] += a * gad_ctx.db[s];
    else if (pb <= -2) atomicAdd(&A[-(long long)(pb + 2)], a * gad_ctx.db[s]);
  }
  gad_ctx.cnt[t] = 0;
  if (gad_ctx.nout) gad_ctx.nout[t] = 0;
}

// ---- the reverse sweep of a launch whose threads share the tracked elements they read: one block a column and one
// thread a g-point (gfs_rad_lw, gfs_rad_sw), so every g-point of a column reads that column's layer state. Each thread
// adds its leaves' adjoints into its own lane, A2[gid * lanes + t % lanes] (lanes = the block size, so no two threads
// of a launch share a word), with no atomics; gad_fold_lanes then sums the lanes in lane order. The sweep gives the
// same bits on every run. A leaf at or beyond nlane (not a shared input) stops the launch (overflow 3).
extern "C" __global__ void gad_sweep_lanes(long long nthr, double* A2, long long nlane, int lanes) {
  const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nthr) return;
  const int cnt = gad_ctx.cnt[t];
  if (cnt > 0 && gad_ctx.maxcnt) atomicMax(gad_ctx.maxcnt, cnt);
  const long long stride = gad_ctx.stride;
  const long long lane = t % lanes;
  for (int n = cnt - 1; n >= 0; --n) {
    const long long s = (long long)n * stride + t;
    const double a = gad_ctx.adj[s];
    if (a == 0.0) continue;
    gad_ctx.adj[s] = 0.0;
    const int pa = gad_ctx.pa[s], pb = gad_ctx.pb[s];
    if (pa >= 0) gad_ctx.adj[(long long)pa * stride + t] += a * gad_ctx.da[s];
    else if (pa <= -2) {
      const long long g = -(long long)(pa + 2);
      if (g < nlane) A2[g * lanes + lane] += a * gad_ctx.da[s]; else *gad_ctx.overflow = 3;
    }
    if (pb >= 0) gad_ctx.adj[(long long)pb * stride + t] += a * gad_ctx.db[s];
    else if (pb <= -2) {
      const long long g = -(long long)(pb + 2);
      if (g < nlane) A2[g * lanes + lane] += a * gad_ctx.db[s]; else *gad_ctx.overflow = 3;
    }
  }
  gad_ctx.cnt[t] = 0;
  if (gad_ctx.nout) gad_ctx.nout[t] = 0;
}

extern "C" __global__ void gad_fold_lanes(long long n, const double* A2, int lanes, double* A) {
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  double s = 0.0;
  for (int l = 0; l < lanes; ++l) s += A2[j * lanes + l];
  A[j] += s;
}

extern "C" __global__ void gad_tag(long long n, long long gid0, long long* idx_words) {
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) idx_words[2 * j + 1] = -(2 + gid0 + j);
}

extern "C" __global__ void gad_passive(long long n, long long* idx_words) {
  const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) idx_words[2 * j + 1] = -1;
}
