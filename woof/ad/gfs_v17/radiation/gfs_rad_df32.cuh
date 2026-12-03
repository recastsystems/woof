// SPDX-License-Identifier: Apache-2.0
// Pure-FP32 Dekker double-float (df32, 48-bit mantissa, 0 .f64 PTX ops),
// pure-FP32 Cody-Waite sin/cos (0 .f64 PTX ops), DualF32, DualDf32, and DualN<N>
// for source-generated GFS v17 RRTMGP radiation forward, TL, and AD.
#pragma once

namespace gad_f32 {

struct df32 {
  float hi;
  float lo;

  __host__ __device__ __forceinline__ constexpr df32() : hi(0.0f), lo(0.0f) {}
  __host__ __device__ __forceinline__ constexpr df32(float h, float l) : hi(h), lo(l) {}
  __host__ __device__ __forceinline__ constexpr df32(float x) : hi(x), lo(0.0f) {}
  __host__ __device__ __forceinline__ constexpr df32(int x) : hi((float)x), lo(0.0f) {}
  __host__ __device__ __forceinline__ explicit operator float() const { return __fadd_rn(hi, lo); }
  __host__ __device__ __forceinline__ df32 operator+() const { return *this; }
  __host__ __device__ __forceinline__ df32 operator-() const { return df32(-hi, -lo); }
};

__device__ __forceinline__ df32 two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float v = __fsub_rn(s, a);
  const float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
  return df32(s, e);
}

__device__ __forceinline__ df32 quick_two_sum(float a, float b) {
  const float s = __fadd_rn(a, b);
  const float e = __fsub_rn(b, __fsub_rn(s, a));
  return df32(s, e);
}

__device__ __forceinline__ df32 two_prod(float a, float b) {
  const float p = __fmul_rn(a, b);
  const float e = fmaf(a, b, -p);
  return df32(p, e);
}

__device__ __forceinline__ df32 operator+(df32 a, df32 b) {
  df32 s = two_sum(a.hi, b.hi);
  df32 t = two_sum(a.lo, b.lo);
  s.lo = __fadd_rn(s.lo, t.hi);
  df32 r = quick_two_sum(s.hi, s.lo);
  r.lo = __fadd_rn(r.lo, t.lo);
  return quick_two_sum(r.hi, r.lo);
}

__device__ __forceinline__ df32 operator-(df32 a, df32 b) { return a + (-b); }

__device__ __forceinline__ df32 operator+(df32 a, float b) {
  df32 s = two_sum(a.hi, b);
  s.lo = __fadd_rn(s.lo, a.lo);
  return quick_two_sum(s.hi, s.lo);
}
__device__ __forceinline__ df32 operator+(float a, df32 b) { return b + a; }
__device__ __forceinline__ df32 operator-(df32 a, float b) { return a + (-b); }
__device__ __forceinline__ df32 operator-(float a, df32 b) { return (-b) + a; }

__device__ __forceinline__ df32 operator*(df32 a, df32 b) {
  df32 p = two_prod(a.hi, b.hi);
  p.lo = fmaf(a.hi, b.lo, fmaf(a.lo, b.hi, p.lo));
  return quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ df32 operator*(df32 a, float b) {
  df32 p = two_prod(a.hi, b);
  p.lo = fmaf(a.lo, b, p.lo);
  return quick_two_sum(p.hi, p.lo);
}
__device__ __forceinline__ df32 operator*(float a, df32 b) { return b * a; }

__device__ __forceinline__ df32 operator/(df32 a, df32 b) {
  const float q1 = __fdiv_rn(a.hi, b.hi);
  const df32 r1 = a - b * q1;
  const float q2 = __fdiv_rn(r1.hi, b.hi);
  const df32 r2 = r1 - b * q2;
  const float q3 = __fdiv_rn(r2.hi, b.hi);
  df32 s = quick_two_sum(q1, q2);
  return s + q3;
}

__device__ __forceinline__ df32 operator/(df32 a, float b) {
  const float q1 = __fdiv_rn(a.hi, b);
  const df32 r1 = a - two_prod(q1, b);
  const float q2 = __fdiv_rn(r1.hi, b);
  const df32 r2 = r1 - two_prod(q2, b);
  const float q3 = __fdiv_rn(r2.hi, b);
  df32 s = quick_two_sum(q1, q2);
  return s + q3;
}
__device__ __forceinline__ df32 operator/(float a, df32 b) { return df32(a) / b; }

__device__ __forceinline__ df32& operator+=(df32& a, df32 b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, df32 b) { a = a - b; return a; }
__device__ __forceinline__ df32& operator*=(df32& a, df32 b) { a = a * b; return a; }
__device__ __forceinline__ df32& operator/=(df32& a, df32 b) { a = a / b; return a; }
__device__ __forceinline__ df32& operator+=(df32& a, float b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, float b) { a = a - b; return a; }

__device__ __forceinline__ bool operator<(df32 a, df32 b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }
__device__ __forceinline__ bool operator>(df32 a, df32 b) { return b < a; }
__device__ __forceinline__ bool operator<=(df32 a, df32 b) { return !(b < a); }
__device__ __forceinline__ bool operator>=(df32 a, df32 b) { return !(a < b); }
__device__ __forceinline__ bool operator==(df32 a, df32 b) { return a.hi == b.hi && a.lo == b.lo; }
__device__ __forceinline__ bool operator!=(df32 a, df32 b) { return !(a == b); }
__device__ __forceinline__ bool operator<(df32 a, float b) { return a < df32(b); }
__device__ __forceinline__ bool operator>(df32 a, float b) { return a > df32(b); }
__device__ __forceinline__ bool operator<=(df32 a, float b) { return a <= df32(b); }
__device__ __forceinline__ bool operator>=(df32 a, float b) { return a >= df32(b); }
__device__ __forceinline__ bool operator<(float a, df32 b) { return df32(a) < b; }
__device__ __forceinline__ bool operator>(float a, df32 b) { return df32(a) > b; }
__device__ __forceinline__ bool operator<=(float a, df32 b) { return df32(a) <= b; }
__device__ __forceinline__ bool operator>=(float a, df32 b) { return df32(a) >= b; }

__device__ __forceinline__ df32 fabs(df32 a) {
  return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? -a : a;
}

__device__ __forceinline__ df32 sqrt(df32 a) {
  if (a.hi <= 0.0f) return df32(0.0f, 0.0f);
  const float r0 = ::sqrtf(a.hi);
  const df32 rem = a - two_prod(r0, r0);
  const float dr = __fdiv_rn(rem.hi, __fmul_rn(2.0f, r0));
  return two_sum(r0, dr);
}

__device__ __forceinline__ df32 exp(df32 x) {
  if (x.hi < -87.0f) return df32(0.0f, 0.0f);
  if (x.hi > 88.0f) return df32(3.402823466e+38f, 0.0f);
  const float kf = ::rintf(__fmul_rn(x.hi, 1.4426950408889634f));
  const int k = (int)kf;
  const df32 LN2(0.693147182464599609375f, -1.904654299957768e-09f);
  const df32 r = x - LN2 * kf;
  const float rf = r.hi;
  float tail = fmaf(rf, 2.755731922e-7f, 2.755731922e-6f);
  tail = fmaf(rf, tail, 2.480158730e-5f);
  tail = fmaf(rf, tail, 1.984126984e-4f);
  tail = fmaf(rf, tail, 1.388888889e-3f);
  df32 p = df32(0.008333333767950535f, -4.346172013712692e-10f) + r * tail;
  p = df32(0.0416666679084301f, -1.2417634324893405e-09f) + r * p;
  p = df32(0.1666666716337204f, -4.967053729957362e-09f) + r * p;
  p = df32(0.5f, 0.0f) + r * p;
  p = df32(1.0f, 0.0f) + r * p;
  p = df32(1.0f, 0.0f) + r * p;
  return df32(::ldexpf(p.hi, k), ::ldexpf(p.lo, k));
}

// Pure-FP32 Cody-Waite sin/cos (0 .f64 PTX ops, < 1 ulp for |x| < 1e4; eliminates Payne-Hanek .f64)
__device__ __forceinline__ void sincos_pure(float x, float& s_out, float& c_out) {
  const float qf = ::rintf(__fmul_rn(x, 0.6366197723675814f));
  const int q = (int)qf;
  const df32 PIO2(1.5707963705062866f, -4.371138828673793e-8f);
  const float r = (float)(df32(x) - PIO2 * qf);
  const float r2 = r * r;
  float s = fmaf(r2, -1.950727e-7f, 2.755731e-6f);
  s = fmaf(r2, s, -1.984127e-4f);
  s = fmaf(r2, s, 8.333333e-3f);
  s = fmaf(r2, s, -1.6666667e-1f);
  s = fmaf(r * r2, s, r);
  float c = fmaf(r2, 2.4433157e-5f, -1.3887316e-3f);
  c = fmaf(r2, c, 4.1666646e-2f);
  c = fmaf(r2, c, -0.5f);
  c = fmaf(r2, c, 1.0f);
  switch (q & 3) {
    case 0: s_out =  s; c_out =  c; break;
    case 1: s_out =  c; c_out = -s; break;
    case 2: s_out = -s; c_out = -c; break;
    default: s_out = -c; c_out = s; break;
  }
}

__device__ __forceinline__ float sin_pure(float x) { float s, c; sincos_pure(x, s, c); return s; }
__device__ __forceinline__ float cos_pure(float x) { float s, c; sincos_pure(x, s, c); return c; }

__device__ __forceinline__ df32 warp_sum_df32(df32 v) {
  for (int off = 16; off > 0; off >>= 1) {
    float ohi = __shfl_down_sync(0xffffffffu, v.hi, off);
    float olo = __shfl_down_sync(0xffffffffu, v.lo, off);
    v = v + df32(ohi, olo);
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32_comp(float x) {
  return (float)warp_sum_df32(df32(x, 0.0f));
}

// Block-wide compensated df32 sum for 128 threads (4 warps)
__device__ __forceinline__ float block128_sum_comp(float x, float* sh_hi, float* sh_lo) {
  df32 w = warp_sum_df32(df32(x, 0.0f));
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) { sh_hi[wid] = w.hi; sh_lo[wid] = w.lo; }
  __syncthreads();
  float out = 0.0f;
  if (threadIdx.x == 0) {
    df32 tot(sh_hi[0], sh_lo[0]);
    tot = tot + df32(sh_hi[1], sh_lo[1]);
    tot = tot + df32(sh_hi[2], sh_lo[2]);
    tot = tot + df32(sh_hi[3], sh_lo[3]);
    out = (float)tot;
  }
  __syncthreads();
  return out;
}

// Pure-FP32 8-byte DualF32 (matches np.complex64 layout: {v, d}) — ZERO .f64 PTX ops!
struct DualF32 {
  float v;
  float d;

  __host__ __device__ __forceinline__ constexpr DualF32() : v(0.0f), d(0.0f) {}
  __host__ __device__ __forceinline__ constexpr DualF32(float v_, float d_) : v(v_), d(d_) {}
  __host__ __device__ __forceinline__ constexpr DualF32(float x) : v(x), d(0.0f) {}
  __host__ __device__ __forceinline__ constexpr DualF32(int x) : v((float)x), d(0.0f) {}
  __host__ __device__ __forceinline__ constexpr DualF32(unsigned int x) : v((float)x), d(0.0f) {}
  __host__ __device__ __forceinline__ constexpr DualF32(long long x) : v((float)x), d(0.0f) {}
  __host__ __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __host__ __device__ __forceinline__ explicit operator float() const { return v; }
  __host__ __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
  __host__ __device__ __forceinline__ DualF32 operator+() const { return *this; }
  __host__ __device__ __forceinline__ DualF32 operator-() const { return DualF32(-v, -d); }
  __host__ __device__ __forceinline__ DualF32& operator+=(const DualF32& o) { v += o.v; d += o.d; return *this; }
  __host__ __device__ __forceinline__ DualF32& operator-=(const DualF32& o) { v -= o.v; d -= o.d; return *this; }
  __host__ __device__ __forceinline__ DualF32& operator*=(const DualF32& o) {
    float nd = d * o.v + v * o.d; v *= o.v; d = nd; return *this;
  }
  __host__ __device__ __forceinline__ DualF32& operator/=(const DualF32& o) {
    float q = v / o.v; d = (d - q * o.d) / o.v; v = q; return *this;
  }
};

__device__ __forceinline__ DualF32 operator+(const DualF32& a, const DualF32& b) { return DualF32(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ DualF32 operator-(const DualF32& a, const DualF32& b) { return DualF32(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ DualF32 operator*(const DualF32& a, const DualF32& b) { return DualF32(a.v * b.v, a.d * b.v + a.v * b.d); }
__device__ __forceinline__ DualF32 operator/(const DualF32& a, const DualF32& b) {
  const float q = a.v / b.v;
  return DualF32(q, (a.d - q * b.d) / b.v);
}
__device__ __forceinline__ DualF32 operator+(const DualF32& a, float b) { return DualF32(a.v + b, a.d); }
__device__ __forceinline__ DualF32 operator+(float a, const DualF32& b) { return DualF32(a + b.v, b.d); }
__device__ __forceinline__ DualF32 operator-(const DualF32& a, float b) { return DualF32(a.v - b, a.d); }
__device__ __forceinline__ DualF32 operator-(float a, const DualF32& b) { return DualF32(a - b.v, -b.d); }
__device__ __forceinline__ DualF32 operator*(const DualF32& a, float b) { return DualF32(a.v * b, a.d * b); }
__device__ __forceinline__ DualF32 operator*(float a, const DualF32& b) { return DualF32(a * b.v, a * b.d); }
__device__ __forceinline__ DualF32 operator/(const DualF32& a, float b) { return DualF32(a.v / b, a.d / b); }
__device__ __forceinline__ DualF32 operator/(float a, const DualF32& b) {
  const float q = a / b.v;
  return DualF32(q, -q * b.d / b.v);
}

#define GDF_CMP(OP) \
  __device__ __forceinline__ bool operator OP(const DualF32& a, const DualF32& b) { return a.v OP b.v; } \
  __device__ __forceinline__ bool operator OP(const DualF32& a, float b) { return a.v OP b; } \
  __device__ __forceinline__ bool operator OP(float a, const DualF32& b) { return a OP b.v; } \
  __device__ __forceinline__ bool operator OP(const DualF32& a, int b) { return a.v OP (float)b; } \
  __device__ __forceinline__ bool operator OP(int a, const DualF32& b) { return (float)a OP b.v; }
GDF_CMP(<) GDF_CMP(<=) GDF_CMP(>) GDF_CMP(>=) GDF_CMP(==) GDF_CMP(!=)
#undef GDF_CMP

__device__ __forceinline__ DualF32 exp(const DualF32& x) { const float e = ::expf(x.v); return DualF32(e, e * x.d); }
__device__ __forceinline__ DualF32 log(const DualF32& x) { return DualF32(::logf(x.v), x.d / x.v); }
__device__ __forceinline__ DualF32 sqrt(const DualF32& x) {
  const float s = ::sqrtf(x.v);
  return DualF32(s, (s > 0.0f) ? (0.5f * x.d / s) : 0.0f);
}
__device__ __forceinline__ DualF32 fabs(const DualF32& x) {
  return DualF32(::fabsf(x.v), x.v > 0.0f ? x.d : (x.v < 0.0f ? -x.d : 0.0f));
}
__device__ __forceinline__ DualF32 cos(const DualF32& x) { float s, c; sincos_pure(x.v, s, c); return DualF32(c, -s * x.d); }
__device__ __forceinline__ DualF32 sin(const DualF32& x) { float s, c; sincos_pure(x.v, s, c); return DualF32(s, c * x.d); }
__device__ __forceinline__ DualF32 sin_pure(const DualF32& x) { return sin(x); }
__device__ __forceinline__ DualF32 cos_pure(const DualF32& x) { return cos(x); }
__device__ __forceinline__ DualF32 pow(const DualF32& a, const DualF32& b) {
  const float r = ::powf(a.v, b.v);
  const float dA = (b.v == 0.0f) ? 0.0f : (a.v != 0.0f ? b.v * r / a.v : (b.v == 1.0f ? 1.0f : 0.0f));
  const float dB = (a.v > 0.0f) ? r * ::logf(a.v) : 0.0f;
  return DualF32(r, dA * a.d + dB * b.d);
}
__device__ __forceinline__ DualF32 pow(const DualF32& a, float b) {
  const float r = ::powf(a.v, b);
  const float dA = (b == 0.0f) ? 0.0f : (a.v != 0.0f ? b * r / a.v : (b == 1.0f ? 1.0f : 0.0f));
  return DualF32(r, dA * a.d);
}
__device__ __forceinline__ DualF32 trunc(const DualF32& x) { return DualF32(::truncf(x.v), 0.0f); }
__device__ __forceinline__ DualF32 round(const DualF32& x) { return DualF32(::roundf(x.v), 0.0f); }
__device__ __forceinline__ DualF32 floor(const DualF32& x) { return DualF32(::floorf(x.v), 0.0f); }
__device__ __forceinline__ DualF32 ceil(const DualF32& x) { return DualF32(::ceilf(x.v), 0.0f); }

// 48-bit primal + 48-bit tangent DualDf32 (pure FP32 FMA, 0 .f64 PTX ops!)
struct DualDf32 {
  df32 v;
  df32 d;

  __device__ __forceinline__ DualDf32() : v(0.0f, 0.0f), d(0.0f, 0.0f) {}
  __device__ __forceinline__ DualDf32(float val) : v(val, 0.0f), d(0.0f, 0.0f) {}
  __device__ __forceinline__ DualDf32(int val) : v((float)val, 0.0f), d(0.0f, 0.0f) {}
  __device__ __forceinline__ DualDf32(df32 val) : v(val), d(0.0f, 0.0f) {}
  __device__ __forceinline__ DualDf32(df32 val, df32 der) : v(val), d(der) {}
  __device__ __forceinline__ DualDf32(const DualF32& o) : v(o.v, 0.0f), d(o.d, 0.0f) {}

  __device__ __forceinline__ explicit operator DualF32() const { return DualF32((float)v, (float)d); }
  __device__ __forceinline__ DualDf32 operator+() const { return *this; }
  __device__ __forceinline__ DualDf32 operator-() const { return DualDf32(-v, -d); }
};

__device__ __forceinline__ DualDf32 operator+(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ DualDf32 operator-(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ DualDf32 operator*(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v * b.v, a.d * b.v + b.d * a.v); }
__device__ __forceinline__ DualDf32 operator/(const DualDf32& a, const DualDf32& b) {
  const df32 q = a.v / b.v;
  return DualDf32(q, (a.d - b.d * q) / b.v);
}
__device__ __forceinline__ DualDf32 operator+(const DualDf32& a, float b) { return DualDf32(a.v + b, a.d); }
__device__ __forceinline__ DualDf32 operator+(float a, const DualDf32& b) { return DualDf32(a + b.v, b.d); }
__device__ __forceinline__ DualDf32 operator-(const DualDf32& a, float b) { return DualDf32(a.v - b, a.d); }
__device__ __forceinline__ DualDf32 operator-(float a, const DualDf32& b) { return DualDf32(a - b.v, -b.d); }
__device__ __forceinline__ DualDf32 operator*(const DualDf32& a, float b) { return DualDf32(a.v * b, a.d * b); }
__device__ __forceinline__ DualDf32 operator*(float a, const DualDf32& b) { return DualDf32(a * b.v, b.d * a); }
__device__ __forceinline__ DualDf32 operator/(const DualDf32& a, float b) { return DualDf32(a.v / b, a.d / b); }
__device__ __forceinline__ DualDf32 operator/(float a, const DualDf32& b) { return DualDf32(a) / b; }

__device__ __forceinline__ bool operator<(const DualDf32& a, const DualDf32& b) { return a.v < b.v; }
__device__ __forceinline__ bool operator>(const DualDf32& a, const DualDf32& b) { return a.v > b.v; }
__device__ __forceinline__ bool operator<=(const DualDf32& a, const DualDf32& b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>=(const DualDf32& a, const DualDf32& b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator==(const DualDf32& a, const DualDf32& b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(const DualDf32& a, const DualDf32& b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<(const DualDf32& a, float b) { return a.v < b; }
__device__ __forceinline__ bool operator>(const DualDf32& a, float b) { return a.v > b; }
__device__ __forceinline__ bool operator<=(const DualDf32& a, float b) { return a.v <= b; }
__device__ __forceinline__ bool operator>=(const DualDf32& a, float b) { return a.v >= b; }
__device__ __forceinline__ bool operator<(float a, const DualDf32& b) { return a < b.v; }
__device__ __forceinline__ bool operator>(float a, const DualDf32& b) { return a > b.v; }

__device__ __forceinline__ DualDf32 sqrt(const DualDf32& a) {
  const df32 r = sqrt(a.v);
  return DualDf32(r, (r.hi > 0.0f) ? (a.d / (r * 2.0f)) : df32(0.0f, 0.0f));
}
__device__ __forceinline__ DualDf32 exp(const DualDf32& a) {
  const df32 r = exp(a.v);
  return DualDf32(r, a.d * r);
}
__device__ __forceinline__ DualDf32 fabs(const DualDf32& a) {
  return (a.v.hi < 0.0f || (a.v.hi == 0.0f && a.v.lo < 0.0f)) ? -a : a;
}

// Register-resident vector DualN<N> (zero tape, 0 .f64 PTX ops, scaled-seed immune to underflow!)
template <int N>
struct DualN {
  float v;
  float d[N];

  __device__ __forceinline__ DualN() : v(0.0f) {
    #pragma unroll
    for (int m = 0; m < N; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ DualN(float val) : v(val) {
    #pragma unroll
    for (int m = 0; m < N; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ DualN(int val) : v((float)val) {
    #pragma unroll
    for (int m = 0; m < N; ++m) d[m] = 0.0f;
  }
  __device__ __forceinline__ static DualN var(float val, int idx, float scale = 1.0f) {
    DualN r(val);
    r.d[idx] = scale;
    return r;
  }
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator float() const { return v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
  __device__ __forceinline__ DualN operator+() const { return *this; }
  __device__ __forceinline__ DualN operator-() const {
    DualN r; r.v = -v;
    #pragma unroll
    for (int m = 0; m < N; ++m) r.d[m] = -d[m];
    return r;
  }
  __device__ __forceinline__ DualN& operator+=(const DualN& o) {
    v += o.v;
    #pragma unroll
    for (int m = 0; m < N; ++m) d[m] += o.d[m];
    return *this;
  }
};

template <int N> __device__ __forceinline__ DualN<N> operator+(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r; r.v = a.v + b.v;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = a.d[m] + b.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator-(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r; r.v = a.v - b.v;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = a.d[m] - b.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator*(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r; r.v = a.v * b.v;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = fmaf(a.d[m], b.v, a.v * b.d[m]);
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator/(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r; const float q = a.v / b.v; const float inv_b = 1.0f / b.v;
  r.v = q;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = fmaf(-q, b.d[m], a.d[m]) * inv_b;
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator+(const DualN<N>& a, float b) {
  DualN<N> r = a; r.v += b; return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator+(float a, const DualN<N>& b) {
  DualN<N> r = b; r.v += a; return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator-(const DualN<N>& a, float b) {
  DualN<N> r = a; r.v -= b; return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator-(float a, const DualN<N>& b) {
  DualN<N> r; r.v = a - b.v;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = -b.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator*(const DualN<N>& a, float b) {
  DualN<N> r; r.v = a.v * b;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = a.d[m] * b;
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> operator*(float a, const DualN<N>& b) {
  return b * a;
}
template <int N> __device__ __forceinline__ DualN<N> operator/(const DualN<N>& a, float b) {
  return a * (1.0f / b);
}
template <int N> __device__ __forceinline__ DualN<N> operator/(float a, const DualN<N>& b) {
  DualN<N> r; const float q = a / b.v; const float inv_b = 1.0f / b.v;
  r.v = q;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = (-q * b.d[m]) * inv_b;
  return r;
}

#define GDN_CMP(OP) \
  template <int N> __device__ __forceinline__ bool operator OP(const DualN<N>& a, const DualN<N>& b) { return a.v OP b.v; } \
  template <int N> __device__ __forceinline__ bool operator OP(const DualN<N>& a, float b) { return a.v OP b; } \
  template <int N> __device__ __forceinline__ bool operator OP(float a, const DualN<N>& b) { return a OP b.v; } \
  template <int N> __device__ __forceinline__ bool operator OP(const DualN<N>& a, int b) { return a.v OP (float)b; } \
  template <int N> __device__ __forceinline__ bool operator OP(int a, const DualN<N>& b) { return (float)a OP b.v; }
GDN_CMP(<) GDN_CMP(<=) GDN_CMP(>) GDN_CMP(>=) GDN_CMP(==) GDN_CMP(!=)
#undef GDN_CMP

template <int N> __device__ __forceinline__ DualN<N> exp(const DualN<N>& x) {
  DualN<N> r; const float e = ::expf(x.v); r.v = e;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = e * x.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> log(const DualN<N>& x) {
  DualN<N> r; const float inv = 1.0f / x.v; r.v = ::logf(x.v);
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = inv * x.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> sqrt(const DualN<N>& x) {
  DualN<N> r; const float s = ::sqrtf(x.v); const float c = (s > 0.0f) ? (0.5f / s) : 0.0f; r.v = s;
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = c * x.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> fabs(const DualN<N>& x) {
  DualN<N> r; const float s = x.v > 0.0f ? 1.0f : (x.v < 0.0f ? -1.0f : 0.0f); r.v = ::fabsf(x.v);
  #pragma unroll
  for (int m = 0; m < N; ++m) r.d[m] = s * x.d[m];
  return r;
}
template <int N> __device__ __forceinline__ DualN<N> trunc(const DualN<N>& x) { return DualN<N>(::truncf(x.v)); }
template <int N> __device__ __forceinline__ DualN<N> floor(const DualN<N>& x) { return DualN<N>(::floorf(x.v)); }
template <int N> __device__ __forceinline__ DualN<N> round(const DualN<N>& x) { return DualN<N>(::roundf(x.v)); }
template <int N> __device__ __forceinline__ DualN<N> ceil(const DualN<N>& x) { return DualN<N>(::ceilf(x.v)); }

// Helper: exact uint32 threshold for McICA mask comparison (0 .f64 PTX ops!)
__device__ __forceinline__ unsigned int df32_to_u32_scale(df32 p) {
  if (p.hi <= 0.0f) return 0u;
  if (p.hi >= 1.0f) return 4294967295u;
  const df32 prod = p * df32(4294967296.0f, -1.0f);
  const float fhi = ::floorf(prod.hi);
  const float rem = __fadd_rn(__fsub_rn(prod.hi, fhi), prod.lo);
  long long v = (long long)fhi + (long long)::floorf(rem);
  if (v < 0LL) v = 0LL;
  if (v > 4294967295LL) v = 4294967295LL;
  return (unsigned int)v;
}

}  // namespace gad_f32


// ============================================================================================
// Pure-FP32 Dekker df32 port of 6f5785b645 gfs_rad_sw_beam.cuh (0 .f64 PTX ops!)
// Near |1 - k*mu0| < 1/64, computes exact direct-beam partials with (1 - k*mu0) divided out.
// ============================================================================================
namespace gsb_df32 {
using gad_f32::df32;
using gad_f32::DualDf32;

struct J {
  df32 v;
  df32 d[4];
  __device__ __forceinline__ J() : v(0.0f) { d[0] = d[1] = d[2] = d[3] = df32(0.0f); }
  __device__ __forceinline__ J(df32 c) : v(c) { d[0] = d[1] = d[2] = d[3] = df32(0.0f); }
  __device__ __forceinline__ J(float c) : v(c) { d[0] = d[1] = d[2] = d[3] = df32(0.0f); }
};
__device__ __forceinline__ J var(df32 x, int i) { J r(x); r.d[i] = df32(1.0f); return r; }
__device__ __forceinline__ J operator-(const J& a) { J r(-a.v); for (int i = 0; i < 4; ++i) r.d[i] = -a.d[i]; return r; }
__device__ __forceinline__ J operator+(const J& a, const J& b) {
  J r(a.v + b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] + b.d[i]; return r;
}
__device__ __forceinline__ J operator-(const J& a, const J& b) {
  J r(a.v - b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] - b.d[i]; return r;
}
__device__ __forceinline__ J operator*(const J& a, const J& b) {
  J r(a.v * b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r;
}
__device__ __forceinline__ J operator*(const J& a, float c) {
  J r(a.v * c); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] * c; return r;
}
__device__ __forceinline__ J operator*(float c, const J& a) { return a * c; }
__device__ __forceinline__ J operator+(const J& a, float c) { J r = a; r.v = r.v + c; return r; }
__device__ __forceinline__ J operator+(float c, const J& a) { return a + c; }
__device__ __forceinline__ J operator-(float c, const J& a) { J r(df32(c) - a.v); for (int i = 0; i < 4; ++i) r.d[i] = -a.d[i]; return r; }
__device__ __forceinline__ J operator/(const J& a, const J& b) {
  const df32 q = a.v / b.v;
  J r(q); for (int i = 0; i < 4; ++i) r.d[i] = (a.d[i] - q * b.d[i]) / b.v; return r;
}
__device__ __forceinline__ J chain(df32 f, df32 df, const J& a) {
  J r(f); for (int i = 0; i < 4; ++i) r.d[i] = df * a.d[i]; return r;
}
__device__ __forceinline__ df32 expm1_df32(df32 u) {
  if (gad_f32::fabs(u).hi < 0.25f) {
    df32 s(0.0f), t = u;
    for (int n = 1; n <= 16; ++n) {
      s = s + t;
      t = t * u / (float)(n + 1);
    }
    return s;
  }
  return gad_f32::exp(u) - df32(1.0f);
}
__device__ __forceinline__ J sqrt_j(const J& a) {
  const df32 s = gad_f32::sqrt(a.v);
  return chain(s, df32(0.5f) / s, a);
}
__device__ __forceinline__ J exp_j(const J& a) {
  const df32 e = gad_f32::exp(a.v);
  return chain(e, e, a);
}
__device__ __forceinline__ J expm1_j(const J& a) {
  return chain(expm1_df32(a.v), gad_f32::exp(a.v), a);
}
__device__ __forceinline__ J exprel_j(const J& a) {
  const df32 u = a.v;
  df32 f(0.0f), df(0.0f);
  if (gad_f32::fabs(u).hi < 0.5f) {
    df32 t(1.0f);
    for (int n = 0; n < 20; ++n) {
      f = f + t / (float)(n + 1);
      df = df + t / (float)(n + 2);
      t = t * u / (float)(n + 1);
    }
  } else {
    f = expm1_df32(u) / u;
    df = (gad_f32::exp(u) - f) / u;
  }
  return chain(f, df, a);
}
__device__ __forceinline__ bool near(df32 k_mu) {
  return gad_f32::fabs(df32(1.0f) - k_mu).hi < 0.015625f;
}
__device__ __noinline__ void beam(df32 tau, df32 ssa, df32 g, df32 mu_, J& Rdir, J& Tdir) {
  const df32 min_k = df32(1.0e4f) * df32(2.220446049250313e-16f);
  const J ts = var(tau, 0), w0 = var(ssa, 1), gs = var(g, 2), mu = var(mu_, 3);
  const J gamma1 = (8.0f - w0 * (5.0f + 3.0f * gs)) * 0.25f;
  const J gamma2 = (3.0f * (w0 * (1.0f - gs))) * 0.25f;
  const J g12 = (gamma1 - gamma2) * (gamma1 + gamma2);
  const J k = sqrt_j(g12.v > min_k ? g12 : J(min_k));
  const J w = ts * k;
  const J e1 = exp_j(-w);
  const J e2 = e1 * e1;
  const J om2 = -expm1_j(-2.0f * w);
  const J x = k * mu;
  const J q = w0 / (k * (1.0f + e2) + gamma1 * om2) / (1.0f + x);
  const J gamma3 = (2.0f - 3.0f * mu * gs) * 0.25f;
  const J gamma4 = 1.0f - gamma3;
  const J alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
  const J alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
  const J kg3 = k * gamma3, kg4 = k * gamma4;
  const J b = ts / mu;
  const J Tn = exp_j(-b);
  const J u = w - b;
  const J D = (u.v <= df32(0.0f)) ? -(b * e1 * exprel_j(u)) : -(b * Tn * exprel_j(-u));
  const J S = -(e1 * expm1_j(-(w + b)));
  Rdir = q * ((alpha2 + kg3) * om2 - 2.0f * (kg3 - alpha2 * x) * e1 * D);
  Tdir = -(q * ((alpha1 - kg4) * S + (1.0f + x) * (alpha1 + kg4) * D));
}
__device__ __forceinline__ void gfs_sw_beam_tl(
    const DualDf32& ts, const DualDf32& w0, const DualDf32& gs,
    const DualDf32& mu, const DualDf32& k_mu, DualDf32& Rdir, DualDf32& Tdir) {
  if (!near(k_mu.v)) return;
  J r, t;
  beam(ts.v, w0.v, gs.v, mu.v, r, t);
  Rdir.d = r.d[0] * ts.d + r.d[1] * w0.d + r.d[2] * gs.d + r.d[3] * mu.d;
  Tdir.d = t.d[0] * ts.d + t.d[1] * w0.d + t.d[2] * gs.d + t.d[3] * mu.d;
}
}  // namespace gsb_df32
