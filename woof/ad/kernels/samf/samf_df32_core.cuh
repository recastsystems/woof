// SPDX-License-Identifier: Apache-2.0
// Pure-FP32 48-bit Dekker double-float (df32) + DualDf32 + pure-integer IEEE-754 double<->df32 bitcasts.
// ZERO binary64 (.f64) PTX instructions on sm_103 / sm_120.
#pragma once
#include <stdint.h>

struct __align__(8) df32 {
    float hi;
    float lo;

    __host__ __device__ __forceinline__ constexpr df32() : hi(0.0f), lo(0.0f) {}
    __host__ __device__ __forceinline__ constexpr df32(float h, float l) : hi(h), lo(l) {}
    __host__ __device__ __forceinline__ constexpr df32(float x) : hi(x), lo(0.0f) {}
    __host__ __device__ __forceinline__ constexpr df32(int x) : hi((float)x), lo(0.0f) {}
    __host__ __device__ __forceinline__ constexpr df32(unsigned int x) : hi((float)x), lo(0.0f) {}
    __host__ __device__ __forceinline__ constexpr df32(long long x) : hi((float)x), lo(0.0f) {}
    __host__ __device__ __forceinline__ constexpr df32(size_t x) : hi((float)x), lo(0.0f) {}

    __device__ __forceinline__ explicit operator float() const { return __fadd_rn(hi, lo); }
    __device__ __forceinline__ explicit operator int() const { return (int)__fadd_rn(hi, lo); }
    __device__ __forceinline__ explicit operator long long() const { return (long long)__fadd_rn(hi, lo); }
    __device__ __forceinline__ explicit operator size_t() const { return (size_t)__fadd_rn(hi, lo); }
    __device__ __forceinline__ explicit operator bool() const { return hi != 0.0f || lo != 0.0f; }

    __host__ __device__ __forceinline__ constexpr df32 operator+() const { return *this; }
    __host__ __device__ __forceinline__ constexpr df32 operator-() const { return df32(-hi, -lo); }
};

__host__ __device__ __forceinline__ constexpr df32 df_c(double d) {
    float h = (float)d;
    float l = (float)(d - (double)h);
    return df32(h, l);
}

__device__ __forceinline__ df32 df_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float v = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
    return df32(s, e);
}
__device__ __forceinline__ df32 df_qts(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return df32(s, e);
}
__device__ __forceinline__ df32 df_two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return df32(p, e);
}

__device__ __forceinline__ df32 operator+(df32 a, df32 b) {
    df32 s = df_two_sum(a.hi, b.hi);
    df32 t = df_two_sum(a.lo, b.lo);
    s.lo = __fadd_rn(s.lo, t.hi);
    df32 r = df_qts(s.hi, s.lo);
    r.lo = __fadd_rn(r.lo, t.lo);
    return df_qts(r.hi, r.lo);
}
__device__ __forceinline__ df32 operator-(df32 a, df32 b) { return a + (-b); }
__device__ __forceinline__ df32 operator*(df32 a, df32 b) {
    df32 p = df_two_prod(a.hi, b.hi);
    p.lo = __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo));
    return df_qts(p.hi, p.lo);
}
__device__ __forceinline__ float df_scale_up64(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t s = u & 0x80000000u;
    uint32_t e = (u >> 23) & 0xFFu;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 0u) {
        if (m == 0u) return x;
        int lz = __clz(m) - 8;
        return __uint_as_float(s | ((uint32_t)(65 - lz) << 23) | ((m << lz) & 0x7FFFFFu));
    }
    if (e < 191u) return __uint_as_float(s | ((e + 64u) << 23) | m);
    return x;
}
__device__ __forceinline__ df32 operator/(df32 a, df32 b) {
    if (((__float_as_uint(b.hi) & 0x7FFFFFFFu) == 0u) && ((__float_as_uint(b.lo) & 0x7FFFFFFFu) == 0u)) return df32(__fdiv_rn(a.hi, b.hi), 0.0f);
    // Scale down near FLT_MAX so b * q1 cannot overflow into inf - inf = NaN
    float ax = fabsf(a.hi), bx = fabsf(b.hi);
    if (ax > 1.0e30f || bx > 1.0e30f) {
        a = df32(a.hi * 0.0625f, a.lo * 0.0625f);
        b = df32(b.hi * 0.0625f, b.lo * 0.0625f);
    } else if ((__float_as_uint(b.hi) & 0x7FFFFFFFu) != 0u && (__float_as_uint(b.hi) & 0x7FFFFFFFu) < 0x0D800000u) {
        a = df32(df_scale_up64(a.hi), df_scale_up64(a.lo));
        b = df32(df_scale_up64(b.hi), df_scale_up64(b.lo));
    }
    float q1 = __fdiv_rn(a.hi, b.hi);
    if (!isfinite(q1)) return df32(q1, 0.0f);
    df32 r1 = a - b * df32(q1);
    float q2 = __fdiv_rn(r1.hi, b.hi);
    if (!isfinite(q2)) return df32(q1, 0.0f);
    df32 r2 = r1 - b * df32(q2);
    float q3 = __fdiv_rn(r2.hi, b.hi);
    if (!isfinite(q3)) q3 = 0.0f;
    df32 s = df_qts(q1, q2);
    return s + df32(q3);
}
__device__ __forceinline__ df32& operator+=(df32& a, df32 b) { a = a + b; return a; }
__device__ __forceinline__ df32& operator-=(df32& a, df32 b) { a = a - b; return a; }
__device__ __forceinline__ df32& operator*=(df32& a, df32 b) { a = a * b; return a; }
__device__ __forceinline__ df32& operator/=(df32& a, df32 b) { a = a / b; return a; }

#define SAMF_DF_MIX_OP(T) \
  __device__ __forceinline__ df32 operator+(df32 a, T b) { return a + df32(b); } \
  __device__ __forceinline__ df32 operator+(T a, df32 b) { return df32(a) + b; } \
  __device__ __forceinline__ df32 operator-(df32 a, T b) { return a - df32(b); } \
  __device__ __forceinline__ df32 operator-(T a, df32 b) { return df32(a) - b; } \
  __device__ __forceinline__ df32 operator*(df32 a, T b) { return a * df32(b); } \
  __device__ __forceinline__ df32 operator*(T a, df32 b) { return df32(a) * b; } \
  __device__ __forceinline__ df32 operator/(df32 a, T b) { return a / df32(b); } \
  __device__ __forceinline__ df32 operator/(T a, df32 b) { return df32(a) / b; }
SAMF_DF_MIX_OP(float)
SAMF_DF_MIX_OP(int)
#undef SAMF_DF_MIX_OP

__device__ __forceinline__ bool df_isnan(df32 a) { return a.hi != a.hi; }
__device__ __forceinline__ bool operator==(df32 a, df32 b) { return a.hi == b.hi && a.lo == b.lo; }
__device__ __forceinline__ bool operator!=(df32 a, df32 b) { return !(a == b); }
__device__ __forceinline__ bool operator<(df32 a, df32 b)  { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }
__device__ __forceinline__ bool operator>(df32 a, df32 b)  { return b < a; }
__device__ __forceinline__ bool operator<=(df32 a, df32 b) { return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo); }
__device__ __forceinline__ bool operator>=(df32 a, df32 b) { return b <= a; }

#define SAMF_DF_MIX_CMP(T) \
  __device__ __forceinline__ bool operator==(df32 a, T b) { return a == df32(b); } \
  __device__ __forceinline__ bool operator!=(df32 a, T b) { return a != df32(b); } \
  __device__ __forceinline__ bool operator<(df32 a, T b)  { return a < df32(b); } \
  __device__ __forceinline__ bool operator>(df32 a, T b)  { return a > df32(b); } \
  __device__ __forceinline__ bool operator<=(df32 a, T b) { return a <= df32(b); } \
  __device__ __forceinline__ bool operator>=(df32 a, T b) { return a >= df32(b); } \
  __device__ __forceinline__ bool operator==(T a, df32 b) { return df32(a) == b; } \
  __device__ __forceinline__ bool operator!=(T a, df32 b) { return df32(a) != b; } \
  __device__ __forceinline__ bool operator<(T a, df32 b)  { return df32(a) < b; } \
  __device__ __forceinline__ bool operator>(T a, df32 b)  { return df32(a) > b; } \
  __device__ __forceinline__ bool operator<=(T a, df32 b) { return df32(a) <= b; } \
  __device__ __forceinline__ bool operator>=(T a, df32 b) { return df32(a) >= b; }
SAMF_DF_MIX_CMP(float)
SAMF_DF_MIX_CMP(int)
#undef SAMF_DF_MIX_CMP

__device__ __forceinline__ bool df_signbit(df32 a) {
    return (a.hi != 0.0f) ? signbit(a.hi) : signbit(a.lo);
}
__device__ __forceinline__ df32 df_fabs(df32 a) {
    return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? -a : a;
}
__device__ __forceinline__ df32 df_copysign(df32 a, df32 b) {
    df32 m = df_fabs(a);
    return df_signbit(b) ? -m : m;
}
__device__ __forceinline__ df32 df_fmod(df32 a, df32 b) {
    df32 q = a / b;
    float qi = truncf((float)q);
    return a - b * qi;
}
__device__ __forceinline__ df32 df_round(df32 a) {
    float hi_i = truncf(a.hi);
    df32 frac = a - df32(hi_i);
    if (frac.hi > 0.5f || (frac.hi == 0.5f && frac.lo >= 0.0f)) return df32(hi_i) + df32(1.0f);
    if (frac.hi < -0.5f || (frac.hi == -0.5f && frac.lo <= 0.0f)) return df32(hi_i) - df32(1.0f);
    return df32(hi_i, 0.0f);
}
__device__ __forceinline__ df32 df_sqrt(df32 a) {
    if (a.hi <= 0.0f) return df32(0.0f, 0.0f);
    float r0 = __fsqrt_rn(a.hi);
    df32 rem = a - df_two_prod(r0, r0);
    float dr = __fdiv_rn(rem.hi, __fmul_rn(2.0f, r0));
    return df_two_sum(r0, dr);
}
__device__ __forceinline__ df32 df_exp(df32 x) {
    if (x.hi < -103.5f) return df32(0.0f, 0.0f);
    if (x.hi > 88.0f) return df32(3.402823466e+38f, 0.0f);
    float kf = rintf(__fmul_rn(x.hi, 1.4426950408889634f));
    int k = (int)kf;
    const df32 LN2(0.693147182464599609375f, -1.904654299957768e-09f);
    df32 r = x - LN2 * kf;
    float rf = r.hi;
    float tail = __fmaf_rn(rf, 2.755731922e-7f, 2.755731922e-6f);
    tail = __fmaf_rn(rf, tail, 2.480158730e-5f);
    tail = __fmaf_rn(rf, tail, 1.984126984e-4f);
    tail = __fmaf_rn(rf, tail, 1.388888889e-3f);
    df32 p = df32(0.008333333767950535f, -4.346172013712692e-10f) + r * df32(tail);
    p = df32(0.0416666679084301f, -1.2417634324893405e-09f) + r * p;
    p = df32(0.1666666716337204f, -4.967053729957362e-09f) + r * p;
    p = df32(0.5f, 0.0f) + r * p;
    p = df32(1.0f, 0.0f) + r * p;
    p = df32(1.0f, 0.0f) + r * p;
    return df32(ldexpf(p.hi, k), ldexpf(p.lo, k));
}
__device__ __forceinline__ df32 df_log(df32 a) {
    if (a.hi <= 0.0f) return df32(logf(a.hi), 0.0f);
    int e = 0;
    float mhi = frexpf(a.hi, &e);
    df32 m(mhi, ldexpf(a.lo, -e));
    if (m.hi < 0.70710678f) {
        m = df32(m.hi * 2.0f, m.lo * 2.0f);
        e -= 1;
    }
    df32 s = (m - df32(1.0f)) / (m + df32(1.0f));
    df32 s2 = s * s;
    float s2f = s2.hi;
    float tail = __fmaf_rn(s2f, 1.0f / 15.0f, 1.0f / 13.0f);
    tail = __fmaf_rn(s2f, tail, 1.0f / 11.0f);
    tail = __fmaf_rn(s2f, tail, 1.0f / 9.0f);
    df32 p = df_c(1.0 / 7.0) + s2 * df32(tail);
    p = df_c(1.0 / 5.0) + s2 * p;
    p = df_c(1.0 / 3.0) + s2 * p;
    p = df32(1.0f) + s2 * p;
    const df32 LN2(0.693147182464599609375f, -1.904654299957768e-09f);
    return (s * 2.0f) * p + LN2 * (float)e;
}
__device__ __forceinline__ df32 df_pow(df32 a, df32 b) {
    if (b.hi == 0.0f && b.lo == 0.0f) return df32(1.0f);
    if (a.hi == 0.0f && a.lo == 0.0f) return df32(0.0f);
    if (a.hi > 0.0f) return df_exp(b * df_log(a));
    return df32(powf(a.hi, b.hi), 0.0f);
}

// Pure-integer IEEE-754 binary64 (uint64_t) <-> df32 (48-bit mantissa, 0 .f64 PTX ops!)
__device__ __forceinline__ df32 ieee64_to_df32(uint64_t u) {
    uint32_t sign = (uint32_t)(u >> 63);
    int exp64 = (int)((u >> 52) & 0x7FFULL) - 1023;
    uint64_t mant52 = u & 0xFFFFFFFFFFFFFULL;
    if (exp64 == -1023) return df32(sign ? -0.0f : 0.0f, 0.0f);
    if (exp64 == 1024) {
        uint32_t bits = (sign << 31) | 0x7F800000u | (mant52 ? 0x400000u : 0u);
        return df32(__uint_as_float(bits), 0.0f);
    }
    if (exp64 > 127) return df32(__uint_as_float((sign << 31) | 0x7F800000u), 0.0f);
    if (exp64 < -126) {
        if (exp64 < -149) return df32(sign ? -0.0f : 0.0f, 0.0f);
        float v = ldexpf(1.0f + (float)(uint32_t)(mant52 >> 29) * 1.1920928955078125e-7f, exp64);
        return df32(sign ? -v : v, 0.0f);
    }
    uint32_t hi_bits = (sign << 31) | ((uint32_t)(exp64 + 127) << 23) | (uint32_t)(mant52 >> 29);
    float hi = __uint_as_float(hi_bits);
    uint32_t lo_m = (uint32_t)(mant52 & 0x1FFFFFFFULL);
    float lo = lo_m ? ldexpf((float)lo_m, exp64 - 52) : 0.0f;
    if (sign && lo != 0.0f) lo = -lo;
    return df_qts(hi, lo);
}

__device__ __forceinline__ uint64_t df32_to_ieee64(df32 x) {
    if (((__float_as_uint(x.hi) & 0x7FFFFFFFu) == 0u) && ((__float_as_uint(x.lo) & 0x7FFFFFFFu) == 0u)) return ((uint64_t)(__float_as_uint(x.hi) >> 31) << 63);
    if (((__float_as_uint(x.lo) >> 23) & 0xFFu) != 0u) x = df_qts(x.hi, x.lo);
    uint32_t uh = __float_as_uint(x.hi);
    uint32_t sh = uh >> 31;
    uint32_t eh = (uh >> 23) & 0xFFu;
    uint32_t mh = uh & 0x7FFFFFu;
    if (eh == 0u) {
        if (mh == 0u) return ((uint64_t)sh << 63);
        int lz = __clz(mh) - 8;
        int e64 = -126 - lz + 1023;
        uint64_t S = ((uint64_t)mh << (lz + 29)) & 0xFFFFFFFFFFFFFULL;
        return ((uint64_t)sh << 63) | ((uint64_t)e64 << 52) | S;
    }
    if (eh == 0xFFu) return ((uint64_t)sh << 63) | (0x7FFULL << 52) | ((uint64_t)mh << 29);
    int e64 = (int)eh - 127 + 1023;
    uint64_t S = (1ULL << 52) | ((uint64_t)mh << 29);
    if ((__float_as_uint(x.lo) & 0x7FFFFFFFu) != 0u) {
        uint32_t ul = __float_as_uint(x.lo);
        uint32_t sl = ul >> 31;
        uint32_t el = (ul >> 23) & 0xFFu;
        uint32_t ml = ul & 0x7FFFFFu;
        if (el < 0xFFu && (el > 0u || ml != 0u)) {
            int e_lo_unb = (el > 0u) ? ((int)el - 127) : (-126 - (__clz(ml) - 8));
            uint64_t sig_l = (el > 0u) ? ((1ULL << 23) | (uint64_t)ml) : ((uint64_t)ml << (__clz(ml) - 8));
            int shift = e_lo_unb - ((int)eh - 127) + 29;
            uint64_t add_l = 0ULL;
            if (shift >= 0 && shift < 64) {
                add_l = sig_l << shift;
            } else if (shift < 0 && -shift < 64) {
                int rsh = -shift;
                add_l = sig_l >> rsh;
                // Round-to-nearest-even for exact half-ULP (e.g. 1 - 2^-53 -> predecessor of 1!)
                uint64_t rem = sig_l & ((1ULL << rsh) - 1ULL);
                uint64_t half = 1ULL << (rsh - 1);
                if (rem > half || (rem == half && ((sl != sh) ? (S == (1ULL << 52)) : (add_l & 1ULL)))) add_l += 1ULL;
            }
            if (sl == sh) {
                S += add_l;
                if (S >= (1ULL << 53)) { S >>= 1; e64 += 1; }
            } else if (add_l > 0ULL) {
                // Exact borrow when subtracting below 1.0*2^e (e.g. 1 - 2^-53 -> predecessor of 1!)
                if (S == (1ULL << 52) && shift < 0) {
                    int shift2 = shift + 1;
                    uint64_t add2 = (shift2 >= 0) ? (sig_l << shift2) : (sig_l >> (-shift2));
                    S = (1ULL << 53) - add2;
                    e64 -= 1;
                } else if (S > add_l) {
                    S -= add_l;
                    if (S < (1ULL << 52)) { S <<= 1; e64 -= 1; }
                } else if (S == add_l) {
                    return ((uint64_t)sh << 63);
                }
            }
        }
    }
    return ((uint64_t)sh << 63) | ((uint64_t)e64 << 52) | (S & 0xFFFFFFFFFFFFFULL);
}

// 48-bit DualDf32 (pure FP32, 0 .f64 PTX ops!)
struct __align__(16) DualDf32 {
    df32 v;
    df32 d;

    __device__ __forceinline__ DualDf32() : v(0.0f), d(0.0f) {}
    __device__ __forceinline__ DualDf32(df32 val) : v(val), d(0.0f) {}
    __device__ __forceinline__ DualDf32(float val) : v(val), d(0.0f) {}
    __device__ __forceinline__ DualDf32(int val) : v(val), d(0.0f) {}
    __device__ __forceinline__ DualDf32(df32 val, df32 der) : v(val), d(der) {}

    __device__ __forceinline__ explicit operator int() const { return (int)v; }
    __device__ __forceinline__ explicit operator bool() const { return (bool)v; }
    __device__ __forceinline__ DualDf32 operator+() const { return *this; }
    __device__ __forceinline__ DualDf32 operator-() const { return DualDf32(-v, -d); }
    __device__ __forceinline__ DualDf32& operator+=(const DualDf32& o) { v += o.v; d += o.d; return *this; }
    __device__ __forceinline__ DualDf32& operator-=(const DualDf32& o) { v -= o.v; d -= o.d; return *this; }
    __device__ __forceinline__ DualDf32& operator*=(const DualDf32& o) {
        df32 nd = d * o.v + v * o.d; v = v * o.v; d = nd; return *this;
    }
    __device__ __forceinline__ DualDf32& operator/=(const DualDf32& o) {
        df32 q = v / o.v; d = (d - q * o.d) / o.v; v = q; return *this;
    }
};

__device__ __forceinline__ DualDf32 operator+(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ DualDf32 operator-(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ DualDf32 operator*(const DualDf32& a, const DualDf32& b) { return DualDf32(a.v * b.v, a.d * b.v + a.v * b.d); }
__device__ __forceinline__ DualDf32 operator/(const DualDf32& a, const DualDf32& b) {
    df32 q = a.v / b.v;
    return DualDf32(q, (a.d - q * b.d) / b.v);
}

#define SAMF_DDF_MIX_OP(T) \
  __device__ __forceinline__ DualDf32 operator+(const DualDf32& a, T b) { return DualDf32(a.v + df32(b), a.d); } \
  __device__ __forceinline__ DualDf32 operator+(T a, const DualDf32& b) { return DualDf32(df32(a) + b.v, b.d); } \
  __device__ __forceinline__ DualDf32 operator-(const DualDf32& a, T b) { return DualDf32(a.v - df32(b), a.d); } \
  __device__ __forceinline__ DualDf32 operator-(T a, const DualDf32& b) { return DualDf32(df32(a) - b.v, -b.d); } \
  __device__ __forceinline__ DualDf32 operator*(const DualDf32& a, T b) { df32 c(b); return DualDf32(a.v * c, a.d * c); } \
  __device__ __forceinline__ DualDf32 operator*(T a, const DualDf32& b) { df32 c(a); return DualDf32(c * b.v, c * b.d); } \
  __device__ __forceinline__ DualDf32 operator/(const DualDf32& a, T b) { df32 c(b); return DualDf32(a.v / c, a.d / c); } \
  __device__ __forceinline__ DualDf32 operator/(T a, const DualDf32& b) { df32 q = df32(a) / b.v; return DualDf32(q, -(q * b.d) / b.v); }
SAMF_DDF_MIX_OP(df32)
SAMF_DDF_MIX_OP(float)
SAMF_DDF_MIX_OP(int)
#undef SAMF_DDF_MIX_OP

#define SAMF_DDF_CMP(OP) \
  __device__ __forceinline__ bool operator OP(const DualDf32& a, const DualDf32& b) { return a.v OP b.v; } \
  __device__ __forceinline__ bool operator OP(const DualDf32& a, df32 b) { return a.v OP b; } \
  __device__ __forceinline__ bool operator OP(df32 a, const DualDf32& b) { return a OP b.v; } \
  __device__ __forceinline__ bool operator OP(const DualDf32& a, float b) { return a.v OP b; } \
  __device__ __forceinline__ bool operator OP(float a, const DualDf32& b) { return a OP b.v; } \
  __device__ __forceinline__ bool operator OP(const DualDf32& a, int b) { return a.v OP b; } \
  __device__ __forceinline__ bool operator OP(int a, const DualDf32& b) { return a OP b.v; }
SAMF_DDF_CMP(<) SAMF_DDF_CMP(<=) SAMF_DDF_CMP(>) SAMF_DDF_CMP(>=) SAMF_DDF_CMP(==) SAMF_DDF_CMP(!=)
#undef SAMF_DDF_CMP

__device__ __forceinline__ DualDf32 ddf_exp(const DualDf32& a) { df32 e = df_exp(a.v); return DualDf32(e, e * a.d); }
__device__ __forceinline__ DualDf32 ddf_log(const DualDf32& a) { return DualDf32(df_log(a.v), a.d / a.v); }
__device__ __forceinline__ DualDf32 ddf_sqrt(const DualDf32& a) {
    df32 s = df_sqrt(a.v);
    return DualDf32(s, (s > 0.0f) ? (a.d * (df32(0.5f) / s)) : df32(0.0f));
}
__device__ __forceinline__ DualDf32 ddf_fabs(const DualDf32& a) {
    df32 m = df_fabs(a.v);
    df32 d = (a.v > 0.0f) ? a.d : ((a.v < 0.0f) ? -a.d : df32(0.0f));
    return DualDf32(m, d);
}
__device__ __forceinline__ DualDf32 ddf_copysign(const DualDf32& a, const DualDf32& b) {
    df32 v = df_copysign(a.v, b.v);
    df32 d = (a.v == 0.0f) ? df32(0.0f) : ((df_signbit(a.v) == df_signbit(b.v)) ? a.d : -a.d);
    return DualDf32(v, d);
}
__device__ __forceinline__ DualDf32 ddf_pow(const DualDf32& a, const DualDf32& b) {
    df32 r = df_pow(a.v, b.v);
    df32 da = (b.v != 0.0f) ? ((a.v != 0.0f) ? (b.v * r / a.v) : ((b.v == 1.0f) ? df32(1.0f) : df32(0.0f))) : df32(0.0f);
    df32 db = (b.d != 0.0f && a.v > 0.0f) ? (r * df_log(a.v)) : df32(0.0f);
    return DualDf32(r, da * a.d + db * b.d);
}
__device__ __forceinline__ DualDf32 ddf_pow(const DualDf32& a, df32 b) { return ddf_pow(a, DualDf32(b)); }
__device__ __forceinline__ DualDf32 ddf_pow(df32 a, const DualDf32& b) { return ddf_pow(DualDf32(a), b); }
__device__ __forceinline__ DualDf32 ddf_fmod(const DualDf32& a, const DualDf32& b) { return DualDf32(df_fmod(a.v, b.v), df32(0.0f)); }
__device__ __forceinline__ DualDf32 ddf_round(const DualDf32& a) { return DualDf32(df_round(a.v), df32(0.0f)); }
