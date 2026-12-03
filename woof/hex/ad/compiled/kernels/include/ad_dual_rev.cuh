// Apache-2.0 Canonical CUDA C++ Header-Only Forward (Dual<T>) & Reverse (RevTape<T>/RevVar<T>) AD Library
// Consolidated single header supporting all layout & precision modes via preprocessor macros:
//   (default)            : Thread-major AoS tape (exact FP64/FP32 matching AD_REAL)
//   -DAD_TAPE_SOA        : Warp-coalesced 4-plane SoA tape (p0, p1, w0, w1 planes)
//   -DAD_TAPE_WARP_STRIDE: Warp-interleaved AoS tape (stride 32 across warp lanes)
//   -DAD_TAPE_FP32       : Reduced-precision FP32 tape weights/adjoints (NOT FP64-exact)
//   -DAD_INLINE_PUSH     : Force-inline tape push helpers
//   -DAD_NOINLINE_PUSH   : No-inline tape push helpers (lower register pressure)
// Works in BOTH FP64 (double) and FP32 (float), compatible with nvcc AND NVRTC (CuPy RawModule).
#pragma once

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#else
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef int int32_t;
#endif

namespace ad {

// ---------------------------------------------------------------------------
// Minimal NVRTC-safe type traits
// ---------------------------------------------------------------------------
template <bool B, typename T = void> struct enable_if {};
template <typename T> struct enable_if<true, T> { typedef T type; };

template <typename T> struct is_arith { static constexpr bool value = false; };
template <> struct is_arith<float>              { static constexpr bool value = true; };
template <> struct is_arith<double>             { static constexpr bool value = true; };
template <> struct is_arith<int>                { static constexpr bool value = true; };
template <> struct is_arith<unsigned int>       { static constexpr bool value = true; };
template <> struct is_arith<long>               { static constexpr bool value = true; };
template <> struct is_arith<unsigned long>      { static constexpr bool value = true; };
template <> struct is_arith<long long>          { static constexpr bool value = true; };
template <> struct is_arith<unsigned long long> { static constexpr bool value = true; };
template <> struct is_arith<short>              { static constexpr bool value = true; };
template <> struct is_arith<unsigned short>     { static constexpr bool value = true; };
template <> struct is_arith<bool>               { static constexpr bool value = true; };

// ---------------------------------------------------------------------------
// Precision-exact primitive math dispatch (float -> *f, double -> *)
// Ensures FP32 forward values are bit-for-bit identical to unmodified FP32 CUDA,
// while FP64 mode runs in full 53-bit double precision.
// ---------------------------------------------------------------------------
__device__ __host__ __forceinline__ float  p_sqrt(float x)  { return ::sqrtf(x); }
__device__ __host__ __forceinline__ double p_sqrt(double x) { return ::sqrt(x); }
__device__ __host__ __forceinline__ float  p_rsqrt(float x) {
#ifdef __CUDA_ARCH__
    return ::rsqrtf(x);
#else
    return 1.0f / ::sqrtf(x);
#endif
}
__device__ __host__ __forceinline__ double p_rsqrt(double x) {
#ifdef __CUDA_ARCH__
    return ::rsqrt(x);
#else
    return 1.0 / ::sqrt(x);
#endif
}
__device__ __host__ __forceinline__ float  p_cbrt(float x)  { return ::cbrtf(x); }
__device__ __host__ __forceinline__ double p_cbrt(double x) { return ::cbrt(x); }
__device__ __host__ __forceinline__ float  p_exp(float x)   { return ::expf(x); }
__device__ __host__ __forceinline__ double p_exp(double x)  { return ::exp(x); }
__device__ __host__ __forceinline__ float  p_exp2(float x)  { return ::exp2f(x); }
__device__ __host__ __forceinline__ double p_exp2(double x) { return ::exp2(x); }
__device__ __host__ __forceinline__ float  p_expm1(float x) { return ::expm1f(x); }
__device__ __host__ __forceinline__ double p_expm1(double x){ return ::expm1(x); }
__device__ __host__ __forceinline__ float  p_log(float x)   { return ::logf(x); }
__device__ __host__ __forceinline__ double p_log(double x)  { return ::log(x); }
__device__ __host__ __forceinline__ float  p_log10(float x) { return ::log10f(x); }
__device__ __host__ __forceinline__ double p_log10(double x){ return ::log10(x); }
__device__ __host__ __forceinline__ float  p_log2(float x)  { return ::log2f(x); }
__device__ __host__ __forceinline__ double p_log2(double x) { return ::log2(x); }
__device__ __host__ __forceinline__ float  p_log1p(float x) { return ::log1pf(x); }
__device__ __host__ __forceinline__ double p_log1p(double x){ return ::log1p(x); }
__device__ __host__ __forceinline__ float  p_pow(float x, float y)   { return ::powf(x, y); }
__device__ __host__ __forceinline__ double p_pow(double x, double y) { return ::pow(x, y); }
__device__ __host__ __forceinline__ float  p_sin(float x)   { return ::sinf(x); }
__device__ __host__ __forceinline__ double p_sin(double x)  { return ::sin(x); }
__device__ __host__ __forceinline__ float  p_cos(float x)   { return ::cosf(x); }
__device__ __host__ __forceinline__ double p_cos(double x)  { return ::cos(x); }
__device__ __host__ __forceinline__ float  p_tan(float x)   { return ::tanf(x); }
__device__ __host__ __forceinline__ double p_tan(double x)  { return ::tan(x); }
__device__ __host__ __forceinline__ float  p_asin(float x)  { return ::asinf(x); }
__device__ __host__ __forceinline__ double p_asin(double x) { return ::asin(x); }
__device__ __host__ __forceinline__ float  p_acos(float x)  { return ::acosf(x); }
__device__ __host__ __forceinline__ double p_acos(double x) { return ::acos(x); }
__device__ __host__ __forceinline__ float  p_atan(float x)  { return ::atanf(x); }
__device__ __host__ __forceinline__ double p_atan(double x) { return ::atan(x); }
__device__ __host__ __forceinline__ float  p_atan2(float y, float x)   { return ::atan2f(y, x); }
__device__ __host__ __forceinline__ double p_atan2(double y, double x) { return ::atan2(y, x); }
__device__ __host__ __forceinline__ float  p_sinh(float x)  { return ::sinhf(x); }
__device__ __host__ __forceinline__ double p_sinh(double x) { return ::sinh(x); }
__device__ __host__ __forceinline__ float  p_cosh(float x)  { return ::coshf(x); }
__device__ __host__ __forceinline__ double p_cosh(double x) { return ::cosh(x); }
__device__ __host__ __forceinline__ float  p_tanh(float x)  { return ::tanhf(x); }
__device__ __host__ __forceinline__ double p_tanh(double x) { return ::tanh(x); }
__device__ __host__ __forceinline__ float  p_erf(float x)   { return ::erff(x); }
__device__ __host__ __forceinline__ double p_erf(double x)  { return ::erf(x); }
__device__ __host__ __forceinline__ float  p_erfc(float x)  { return ::erfcf(x); }
__device__ __host__ __forceinline__ double p_erfc(double x) { return ::erfc(x); }
__device__ __host__ __forceinline__ float  p_fabs(float x)  { return ::fabsf(x); }
__device__ __host__ __forceinline__ double p_fabs(double x) { return ::fabs(x); }
__device__ __host__ __forceinline__ float  p_fmax(float a, float b)   { return ::fmaxf(a, b); }
__device__ __host__ __forceinline__ double p_fmax(double a, double b) { return ::fmax(a, b); }
__device__ __host__ __forceinline__ float  p_fmin(float a, float b)   { return ::fminf(a, b); }
__device__ __host__ __forceinline__ double p_fmin(double a, double b) { return ::fmin(a, b); }
__device__ __host__ __forceinline__ float  p_floor(float x) { return ::floorf(x); }
__device__ __host__ __forceinline__ double p_floor(double x){ return ::floor(x); }
__device__ __host__ __forceinline__ float  p_ceil(float x)  { return ::ceilf(x); }
__device__ __host__ __forceinline__ double p_ceil(double x) { return ::ceil(x); }
__device__ __host__ __forceinline__ float  p_trunc(float x) { return ::truncf(x); }
__device__ __host__ __forceinline__ double p_trunc(double x){ return ::trunc(x); }
__device__ __host__ __forceinline__ float  p_round(float x) { return ::roundf(x); }
__device__ __host__ __forceinline__ double p_round(double x){ return ::round(x); }
__device__ __host__ __forceinline__ float  p_copysign(float a, float b)   { return ::copysignf(a, b); }
__device__ __host__ __forceinline__ double p_copysign(double a, double b) { return ::copysign(a, b); }
__device__ __host__ __forceinline__ float  p_fma(float a, float b, float c)    { return ::fmaf(a, b, c); }
__device__ __host__ __forceinline__ double p_fma(double a, double b, double c) { return ::fma(a, b, c); }
__device__ __host__ __forceinline__ float  p_hypot(float a, float b)   { return ::hypotf(a, b); }
__device__ __host__ __forceinline__ double p_hypot(double a, double b) { return ::hypot(a, b); }

__device__ __host__ __forceinline__ bool p_isnan(float x)    { return ::isnan(x); }
__device__ __host__ __forceinline__ bool p_isnan(double x)   { return ::isnan(x); }
__device__ __host__ __forceinline__ bool p_isfinite(float x) { return ::isfinite(x); }
__device__ __host__ __forceinline__ bool p_isfinite(double x){ return ::isfinite(x); }
__device__ __host__ __forceinline__ bool p_isinf(float x)    { return ::isinf(x); }
__device__ __host__ __forceinline__ bool p_isinf(double x)   { return ::isinf(x); }
__device__ __host__ __forceinline__ bool p_signbit(float x)  { return ::signbit(x) != 0; }
__device__ __host__ __forceinline__ bool p_signbit(double x) { return ::signbit(x) != 0; }

// Constants in target precision T
template <typename T> __device__ __host__ __forceinline__ T c_ln2()       { return static_cast<T>(0.693147180559945309417232121458176568); }
template <typename T> __device__ __host__ __forceinline__ T c_ln10()      { return static_cast<T>(2.302585092994045684017991454684364208); }
template <typename T> __device__ __host__ __forceinline__ T c_2_sqrt_pi() { return static_cast<T>(1.128379167095512573896158903121545172); }

// Safe atomicAdd wrapper (native FP32 & FP64 on sm_60+ / Blackwell sm_120)
__device__ __forceinline__ void ad_atomic_add(float* addr, float val) {
    atomicAdd(addr, val);
}
__device__ __forceinline__ void ad_atomic_add(double* addr, double val) {
    atomicAdd(addr, val);
}

// Flat dense thread ID for 1D, 2D, and 3D launch grids
__device__ __forceinline__ size_t ad_flat_tid() {
    size_t bid = (size_t)blockIdx.x
               + (size_t)blockIdx.y * (size_t)gridDim.x
               + (size_t)blockIdx.z * (size_t)gridDim.x * (size_t)gridDim.y;
    size_t ltid = (size_t)threadIdx.x
                + (size_t)threadIdx.y * (size_t)blockDim.x
                + (size_t)threadIdx.z * (size_t)blockDim.x * (size_t)blockDim.y;
    size_t bsz = (size_t)blockDim.x * (size_t)blockDim.y * (size_t)blockDim.z;
    return bid * bsz + ltid;
}

// Generic scalar value extraction
__device__ __host__ __forceinline__ float  ad_val(float x)  { return x; }
__device__ __host__ __forceinline__ double ad_val(double x) { return x; }
__device__ __host__ __forceinline__ int    ad_val(int x)    { return x; }

// ===========================================================================
// PART 1: FORWARD-MODE TANGENT-LINEAR AD -- Dual<T>
// ===========================================================================
template <typename T>
struct Dual {
    T v;
    T d;

    __device__ __host__ __forceinline__ Dual() : v(T(0)), d(T(0)) {}
    __device__ __host__ __forceinline__ Dual(T val, T deriv) : v(val), d(deriv) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual(U val) : v(static_cast<T>(val)), d(T(0)) {}

    // FORBID float/double casts on active Dual<T> — casting an active Dual to a passive
    // scalar silently drops derivatives (and escapes <TL, dy> == <dx, AD> checks!).
    // Use ad::ad_cast<To>(x) to preserve derivatives across precisions, or ad::ad_val(x)
    // when intentionally extracting a passive primal value.
    explicit operator float() const  = delete;
    explicit operator double() const = delete;
    __device__ __host__ __forceinline__ explicit operator int() const                { return static_cast<int>(v); }
    __device__ __host__ __forceinline__ explicit operator unsigned int() const       { return static_cast<unsigned int>(v); }
    __device__ __host__ __forceinline__ explicit operator long long() const          { return static_cast<long long>(v); }
    __device__ __host__ __forceinline__ explicit operator size_t() const             { return static_cast<size_t>(v); }
    __device__ __host__ __forceinline__ explicit operator bool() const               { return v != T(0); }

    __device__ __host__ __forceinline__ Dual operator+() const { return *this; }
    __device__ __host__ __forceinline__ Dual operator-() const { return Dual(-v, -d); }

    __device__ __host__ __forceinline__ Dual& operator+=(const Dual& o) { v += o.v; d += o.d; return *this; }
    __device__ __host__ __forceinline__ Dual& operator-=(const Dual& o) { v -= o.v; d -= o.d; return *this; }
    __device__ __host__ __forceinline__ Dual& operator*=(const Dual& o) {
        T nv = v * o.v;
        T nd = d * o.v + v * o.d;
        v = nv; d = nd; return *this;
    }
    __device__ __host__ __forceinline__ Dual& operator/=(const Dual& o) {
        T nv = v / o.v;
        T nd = (d - nv * o.d) / o.v;
        v = nv; d = nd; return *this;
    }

    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual& operator+=(U s) { v += static_cast<T>(s); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual& operator-=(U s) { v -= static_cast<T>(s); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual& operator*=(U s) { T ts = static_cast<T>(s); v *= ts; d *= ts; return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual& operator/=(U s) { T ts = static_cast<T>(s); v /= ts; d /= ts; return *this; }
};

template <typename T>
__device__ __host__ __forceinline__ T ad_val(const Dual<T>& x) { return x.v; }

// Derivative-preserving precision cast helpers
template <typename To, typename T>
__device__ __host__ __forceinline__ Dual<To> ad_cast(const Dual<T>& x) {
    return Dual<To>(static_cast<To>(x.v), static_cast<To>(x.d));
}
template <typename To, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ To ad_cast(U x) {
    return static_cast<To>(x);
}

// Binary arithmetic: (Dual, Dual), (Dual, scalar), (scalar, Dual)
template <typename T> __device__ __host__ __forceinline__ Dual<T> operator+(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.v + b.v, a.d + b.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> operator-(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.v - b.v, a.d - b.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> operator*(const Dual<T>& a, const Dual<T>& b) { return Dual<T>(a.v * b.v, a.d * b.v + a.v * b.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) {
    T q = a.v / b.v;
    return Dual<T>(q, (a.d - q * b.d) / b.v);
}

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator+(const Dual<T>& a, U b) { return Dual<T>(a.v + static_cast<T>(b), a.d); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator+(U a, const Dual<T>& b) { return Dual<T>(static_cast<T>(a) + b.v, b.d); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator-(const Dual<T>& a, U b) { return Dual<T>(a.v - static_cast<T>(b), a.d); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator-(U a, const Dual<T>& b) { return Dual<T>(static_cast<T>(a) - b.v, -b.d); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator*(const Dual<T>& a, U b) { T tb = static_cast<T>(b); return Dual<T>(a.v * tb, a.d * tb); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator*(U a, const Dual<T>& b) { T ta = static_cast<T>(a); return Dual<T>(ta * b.v, ta * b.d); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator/(const Dual<T>& a, U b) { T tb = static_cast<T>(b); return Dual<T>(a.v / tb, a.d / tb); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> operator/(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    T q = ta / b.v;
    return Dual<T>(q, (-q * b.d) / b.v);
}

// Comparisons on .v (exact branch preservation)
#define AD_DUAL_CMP(OP) \
template <typename T> __device__ __host__ __forceinline__ bool operator OP(const Dual<T>& a, const Dual<T>& b) { return a.v OP b.v; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ bool operator OP(const Dual<T>& a, U b) { return a.v OP static_cast<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ bool operator OP(U a, const Dual<T>& b) { return static_cast<T>(a) OP b.v; }

AD_DUAL_CMP(<)
AD_DUAL_CMP(<=)
AD_DUAL_CMP(>)
AD_DUAL_CMP(>=)
AD_DUAL_CMP(==)
AD_DUAL_CMP(!=)
#undef AD_DUAL_CMP

// Predicates for Dual<T>
template <typename T> __device__ __host__ __forceinline__ bool isnan(const Dual<T>& x)    { return p_isnan(x.v); }
template <typename T> __device__ __host__ __forceinline__ bool isfinite(const Dual<T>& x) { return p_isfinite(x.v); }
template <typename T> __device__ __host__ __forceinline__ bool isinf(const Dual<T>& x)    { return p_isinf(x.v); }
template <typename T> __device__ __host__ __forceinline__ bool signbit(const Dual<T>& x)  { return p_signbit(x.v); }

// Math functions for Dual<T> (with safe subgradients at singular points)
#define AD_DUAL_UNARY(NAME, NAMEF, BODY) \
template <typename T> __device__ __host__ __forceinline__ Dual<T> NAME(const Dual<T>& x) { BODY } \
template <typename T> __device__ __host__ __forceinline__ Dual<T> NAMEF(const Dual<T>& x) { return NAME(x); }

AD_DUAL_UNARY(sqrt, sqrtf, {
    T v = p_sqrt(x.v);
    T d = (v > T(0)) ? (T(0.5) / v) * x.d : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(rsqrt, rsqrtf, {
    T v = p_rsqrt(x.v);
    T d = (x.v > T(0)) ? (T(-0.5) * v / x.v) * x.d : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(cbrt, cbrtf, {
    T v = p_cbrt(x.v);
    T d = (v != T(0)) ? (x.d / (T(3) * v * v)) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(exp, expf, {
    T v = p_exp(x.v);
    return Dual<T>(v, v * x.d);
})
AD_DUAL_UNARY(exp2, exp2f, {
    T v = p_exp2(x.v);
    return Dual<T>(v, v * c_ln2<T>() * x.d);
})
AD_DUAL_UNARY(expm1, expm1f, {
    T v = p_expm1(x.v);
    return Dual<T>(v, p_exp(x.v) * x.d);
})
AD_DUAL_UNARY(log, logf, {
    T v = p_log(x.v);
    T d = (x.v > T(0)) ? (x.d / x.v) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(log10, log10f, {
    T v = p_log10(x.v);
    T d = (x.v > T(0)) ? (x.d / (x.v * c_ln10<T>())) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(log2, log2f, {
    T v = p_log2(x.v);
    T d = (x.v > T(0)) ? (x.d / (x.v * c_ln2<T>())) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(log1p, log1pf, {
    T v = p_log1p(x.v);
    T d = (x.v > T(-1)) ? (x.d / (T(1) + x.v)) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(sin, sinf, {
    return Dual<T>(p_sin(x.v), p_cos(x.v) * x.d);
})
AD_DUAL_UNARY(cos, cosf, {
    return Dual<T>(p_cos(x.v), -p_sin(x.v) * x.d);
})
AD_DUAL_UNARY(tan, tanf, {
    T v = p_tan(x.v);
    T c = p_cos(x.v);
    return Dual<T>(v, x.d / (c * c));
})
AD_DUAL_UNARY(asin, asinf, {
    T v = p_asin(x.v);
    T q = T(1) - x.v * x.v;
    T d = (q > T(0)) ? (x.d / p_sqrt(q)) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(acos, acosf, {
    T v = p_acos(x.v);
    T q = T(1) - x.v * x.v;
    T d = (q > T(0)) ? (-x.d / p_sqrt(q)) : T(0);
    return Dual<T>(v, d);
})
AD_DUAL_UNARY(atan, atanf, {
    return Dual<T>(p_atan(x.v), x.d / (T(1) + x.v * x.v));
})
AD_DUAL_UNARY(sinh, sinhf, {
    return Dual<T>(p_sinh(x.v), p_cosh(x.v) * x.d);
})
AD_DUAL_UNARY(cosh, coshf, {
    return Dual<T>(p_cosh(x.v), p_sinh(x.v) * x.d);
})
AD_DUAL_UNARY(tanh, tanhf, {
    T v = p_tanh(x.v);
    return Dual<T>(v, (T(1) - v * v) * x.d);
})
AD_DUAL_UNARY(erf, erff, {
    return Dual<T>(p_erf(x.v), c_2_sqrt_pi<T>() * p_exp(-x.v * x.v) * x.d);
})
AD_DUAL_UNARY(erfc, erfcf, {
    return Dual<T>(p_erfc(x.v), -c_2_sqrt_pi<T>() * p_exp(-x.v * x.v) * x.d);
})
AD_DUAL_UNARY(fabs, fabsf, {
    T v = p_fabs(x.v);
    T d = (x.v > T(0)) ? x.d : ((x.v < T(0)) ? -x.d : T(0));
    return Dual<T>(v, d);
})
template <typename T> __device__ __host__ __forceinline__ Dual<T> abs(const Dual<T>& x) { return fabs(x); }
AD_DUAL_UNARY(floor, floorf, { return Dual<T>(p_floor(x.v), T(0)); })
AD_DUAL_UNARY(ceil,  ceilf,  { return Dual<T>(p_ceil(x.v),  T(0)); })
AD_DUAL_UNARY(trunc, truncf, { return Dual<T>(p_trunc(x.v), T(0)); })
AD_DUAL_UNARY(round, roundf, { return Dual<T>(p_round(x.v), T(0)); })
#undef AD_DUAL_UNARY

// pow / powf
template <typename T>
__device__ __host__ __forceinline__ Dual<T> pow(const Dual<T>& a, const Dual<T>& b) {
    T v = p_pow(a.v, b.v);
    T da = T(0);
    if (b.v != T(0)) {
        if (a.v != T(0)) da = b.v * v / a.v;
        else if (b.v == T(1)) da = T(1);
    }
    T db = (a.v > T(0)) ? (v * p_log(a.v)) : T(0);
    return Dual<T>(v, da * a.d + db * b.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> pow(const Dual<T>& a, U b) {
    T tb = static_cast<T>(b);
    T v = p_pow(a.v, tb);
    T da = T(0);
    if (tb != T(0)) {
        if (a.v != T(0)) da = tb * v / a.v;
        else if (tb == T(1)) da = T(1);
    }
    return Dual<T>(v, da * a.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> pow(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    T v = p_pow(ta, b.v);
    T db = (ta > T(0)) ? (v * p_log(ta)) : T(0);
    return Dual<T>(v, db * b.d);
}
template <typename T> __device__ __host__ __forceinline__ Dual<T> powf(const Dual<T>& a, const Dual<T>& b) { return pow(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> powf(const Dual<T>& a, U b) { return pow(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> powf(U a, const Dual<T>& b) { return pow(a, b); }

// atan2 / atan2f
template <typename T>
__device__ __host__ __forceinline__ Dual<T> atan2(const Dual<T>& y, const Dual<T>& x) {
    T v = p_atan2(y.v, x.v);
    T r2 = x.v * x.v + y.v * y.v;
    T d = (r2 > T(0)) ? ((x.v * y.d - y.v * x.d) / r2) : T(0);
    return Dual<T>(v, d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> atan2(const Dual<T>& y, U x) { return atan2(y, Dual<T>(x)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> atan2(U y, const Dual<T>& x) { return atan2(Dual<T>(y), x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> atan2f(const Dual<T>& y, const Dual<T>& x) { return atan2(y, x); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> atan2f(const Dual<T>& y, U x) { return atan2(y, Dual<T>(x)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> atan2f(U y, const Dual<T>& x) { return atan2(Dual<T>(y), x); }

// fmax / fmaxf (exact IEEE NaN and tie-breaking)
template <typename T>
__device__ __host__ __forceinline__ Dual<T> fmax(const Dual<T>& a, const Dual<T>& b) {
    if (p_isnan(a.v)) return b;
    if (p_isnan(b.v)) return a;
    if (a.v > b.v) return a;
    if (b.v > a.v) return b;
    return Dual<T>(p_fmax(a.v, b.v), a.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmax(const Dual<T>& a, U b) {
    T tb = static_cast<T>(b);
    if (p_isnan(a.v)) return Dual<T>(tb, T(0));
    if (p_isnan(tb))  return a;
    if (a.v > tb)     return a;
    if (tb > a.v)     return Dual<T>(tb, T(0));
    return Dual<T>(p_fmax(a.v, tb), a.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmax(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    if (p_isnan(ta))  return b;
    if (p_isnan(b.v)) return Dual<T>(ta, T(0));
    if (ta > b.v)     return Dual<T>(ta, T(0));
    if (b.v > ta)     return b;
    return Dual<T>(p_fmax(ta, b.v), T(0));
}
template <typename T> __device__ __host__ __forceinline__ Dual<T> fmaxf(const Dual<T>& a, const Dual<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaxf(const Dual<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaxf(U a, const Dual<T>& b) { return fmax(a, b); }

// fmin / fminf (exact IEEE NaN and tie-breaking)
template <typename T>
__device__ __host__ __forceinline__ Dual<T> fmin(const Dual<T>& a, const Dual<T>& b) {
    if (p_isnan(a.v)) return b;
    if (p_isnan(b.v)) return a;
    if (a.v < b.v) return a;
    if (b.v < a.v) return b;
    return Dual<T>(p_fmin(a.v, b.v), a.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmin(const Dual<T>& a, U b) {
    T tb = static_cast<T>(b);
    if (p_isnan(a.v)) return Dual<T>(tb, T(0));
    if (p_isnan(tb))  return a;
    if (a.v < tb)     return a;
    if (tb < a.v)     return Dual<T>(tb, T(0));
    return Dual<T>(p_fmin(a.v, tb), a.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmin(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    if (p_isnan(ta))  return b;
    if (p_isnan(b.v)) return Dual<T>(ta, T(0));
    if (ta < b.v)     return Dual<T>(ta, T(0));
    if (b.v < ta)     return b;
    return Dual<T>(p_fmin(ta, b.v), T(0));
}
template <typename T> __device__ __host__ __forceinline__ Dual<T> fminf(const Dual<T>& a, const Dual<T>& b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fminf(const Dual<T>& a, U b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fminf(U a, const Dual<T>& b) { return fmin(a, b); }

// copysign / copysignf
template <typename T>
__device__ __host__ __forceinline__ Dual<T> copysign(const Dual<T>& a, const Dual<T>& b) {
    T v = p_copysign(a.v, b.v);
    T d = (a.v == T(0)) ? T(0) : ((p_signbit(a.v) == p_signbit(b.v)) ? a.d : -a.d);
    return Dual<T>(v, d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> copysign(const Dual<T>& a, U b) { return copysign(a, Dual<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> copysign(U a, const Dual<T>& b) { return Dual<T>(p_copysign(static_cast<T>(a), b.v), T(0)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> copysignf(const Dual<T>& a, const Dual<T>& b) { return copysign(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> copysignf(const Dual<T>& a, U b) { return copysign(a, Dual<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> copysignf(U a, const Dual<T>& b) { return copysign(a, b); }

// hypot / hypotf
template <typename T>
__device__ __host__ __forceinline__ Dual<T> hypot(const Dual<T>& a, const Dual<T>& b) {
    T v = p_hypot(a.v, b.v);
    T d = (v > T(0)) ? ((a.v * a.d + b.v * b.d) / v) : T(0);
    return Dual<T>(v, d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> hypot(const Dual<T>& a, U b) { return hypot(a, Dual<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> hypot(U a, const Dual<T>& b) { return hypot(Dual<T>(a), b); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> hypotf(const Dual<T>& a, const Dual<T>& b) { return hypot(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> hypotf(const Dual<T>& a, U b) { return hypot(a, Dual<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> hypotf(U a, const Dual<T>& b) { return hypot(Dual<T>(a), b); }

// fma / fmaf
template <typename T>
__device__ __host__ __forceinline__ Dual<T> fma(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) {
    return Dual<T>(p_fma(a.v, b.v, c.v), a.d * b.v + a.v * b.d + c.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(const Dual<T>& a, const Dual<T>& b, U c) { return fma(a, b, Dual<T>(c)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(const Dual<T>& a, U b, const Dual<T>& c) { return fma(a, Dual<T>(b), c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(U a, const Dual<T>& b, const Dual<T>& c) { return fma(Dual<T>(a), b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(const Dual<T>& a, U b, V c) { return fma(a, Dual<T>(b), Dual<T>(c)); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(U a, const Dual<T>& b, V c) { return fma(Dual<T>(a), b, Dual<T>(c)); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fma(U a, V b, const Dual<T>& c) { return fma(Dual<T>(a), Dual<T>(b), c); }

template <typename T> __device__ __host__ __forceinline__ Dual<T> fmaf(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(const Dual<T>& a, const Dual<T>& b, U c) { return fma(a, b, Dual<T>(c)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(const Dual<T>& a, U b, const Dual<T>& c) { return fma(a, Dual<T>(b), c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(U a, const Dual<T>& b, const Dual<T>& c) { return fma(Dual<T>(a), b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(const Dual<T>& a, U b, V c) { return fma(a, Dual<T>(b), Dual<T>(c)); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(U a, const Dual<T>& b, V c) { return fma(Dual<T>(a), b, Dual<T>(c)); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaf(U a, V b, const Dual<T>& c) { return fma(Dual<T>(a), Dual<T>(b), c); }

// ===========================================================================
// PART 2: PER-THREAD GPU WENGERT TAPE REVERSE-MODE AD -- RevTape<T>, RevVar<T>
// ===========================================================================
static constexpr uint32_t AD_NONE     = 0xFFFFFFFFu;
static constexpr uint32_t AD_LEAF_TAG = 0xFFFFFFFEu;

// Compact Wengert tape entry: 16 bytes (FP32) or 24 bytes (FP64).
// Tape element storage type: matches T by default; FP32 when AD_TAPE_FP32 is enabled
// (NOTE: AD_TAPE_FP32 is a reduced-precision adjoint mode and is NOT FP64-exact).
template <typename T> struct ad_tape_type { using type = T; };
#ifdef AD_TAPE_FP32
template <> struct ad_tape_type<double> { using type = float; };
#endif
template <typename T> using ad_tape_t = typename ad_tape_type<T>::type;

template <typename T>
struct RevNode {
    using TapeT = ad_tape_t<T>;
    uint32_t p0;   // AD_LEAF_TAG for input leaf, AD_NONE for unused, else parent 0 index
    uint32_t p1;   // input array id for leaf, AD_NONE for unary, else parent 1 index
    union {
        struct { TapeT w0; TapeT w1; } op;
        struct { uint64_t global_idx; } leaf;
    };
};

static_assert(sizeof(RevNode<float>) == 16, "RevNode<float> must be 16 bytes");
#ifdef AD_TAPE_FP32
static_assert(sizeof(RevNode<double>) == 16, "RevNode<double> with AD_TAPE_FP32 must be 16 bytes");
#else
static_assert(sizeof(RevNode<double>) == 24, "RevNode<double> must be 24 bytes");
#endif

template <typename T> struct RevTape;

template <typename T>
struct RevVar {
    T v;
    uint32_t idx;
    RevTape<T>* tape;

    __device__ __forceinline__ RevVar() : v(T(0)), idx(AD_NONE), tape(nullptr) {}
    __device__ __forceinline__ RevVar(T val, uint32_t node_idx, RevTape<T>* t) : v(val), idx(node_idx), tape(t) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar(U val) : v(static_cast<T>(val)), idx(AD_NONE), tape(nullptr) {}

    // FORBID float/double casts on active RevVar<T> — prevents silent derivative drop!
    // Use ad::ad_cast<T>(x) (preserves tape node) or ad::ad_val(x) for passive primal value.
    explicit operator float() const  = delete;
    explicit operator double() const = delete;
    __device__ __forceinline__ explicit operator int() const                { return static_cast<int>(v); }
    __device__ __forceinline__ explicit operator unsigned int() const       { return static_cast<unsigned int>(v); }
    __device__ __forceinline__ explicit operator long long() const          { return static_cast<long long>(v); }
    __device__ __forceinline__ explicit operator size_t() const             { return static_cast<size_t>(v); }
    __device__ __forceinline__ explicit operator bool() const               { return v != T(0); }

    __device__ __forceinline__ RevVar operator+() const { return *this; }
    __device__ __forceinline__ RevVar operator-() const;

    __device__ __forceinline__ RevVar& operator+=(const RevVar& o);
    __device__ __forceinline__ RevVar& operator-=(const RevVar& o);
    __device__ __forceinline__ RevVar& operator*=(const RevVar& o);
    __device__ __forceinline__ RevVar& operator/=(const RevVar& o);

    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar& operator+=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar& operator-=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar& operator*=(U s);
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar& operator/=(U s);
};

template <typename T>
__device__ __forceinline__ T ad_val(const RevVar<T>& x) { return x.v; }

// Same-precision derivative-preserving cast for RevVar<T> (keeps exact tape node id)
template <typename To, typename T, typename = typename enable_if<sizeof(To) == sizeof(T)>::type>
__device__ __forceinline__ RevVar<T> ad_cast(const RevVar<T>& x) {
    return x;
}

#if defined(AD_NOINLINE_PUSH)
#define AD_PUSH_QUAL __device__ __noinline__
#elif defined(AD_INLINE_PUSH) || defined(AD_TAPE_SOA)
#define AD_PUSH_QUAL __device__ __forceinline__
#else
#define AD_PUSH_QUAL __device__ __noinline__
#endif

#ifdef AD_TAPE_SOA
// ---------------------------------------------------------------------------
// Warp-coalesced 4-plane SoA RevTape (enabled with -DAD_TAPE_SOA)
// ---------------------------------------------------------------------------
template <typename T>
struct RevTape {
    using TapeT = ad_tape_t<T>;
    uint32_t* p0_arr;
    uint32_t* p1_arr;
    TapeT* w0_arr;
    TapeT* w1_arr;
    TapeT* adj_arr;
    size_t tid;
    size_t stride;
    uint32_t n_nodes;
    uint32_t max_nodes;
    int* overflow;
    uint32_t* thread_n_nodes_slot;
    uint32_t* peak_nodes;

    __device__ __forceinline__ RevTape(
        RevNode<T>* global_nodes,
        T* global_adj,
        size_t tid_,
        size_t max_threads,
        uint32_t max_nodes_per_thread,
        int* overflow_flag,
        uint32_t* thread_n_nodes_arr = nullptr,
        uint32_t* peak_nodes_ptr = nullptr)
        : p0_arr(nullptr),
          p1_arr(nullptr),
          w0_arr(nullptr),
          w1_arr(nullptr),
          adj_arr(nullptr),
          tid(tid_),
          stride(max_threads),
          n_nodes(0u),
          max_nodes(max_nodes_per_thread),
          overflow(overflow_flag),
          thread_n_nodes_slot((tid_ < max_threads && thread_n_nodes_arr) ? (thread_n_nodes_arr + tid_) : nullptr),
          peak_nodes(peak_nodes_ptr)
    {
        if (tid_ < max_threads && global_nodes && global_adj) {
            const size_t total = (size_t)max_nodes_per_thread * max_threads;
            unsigned char* raw = reinterpret_cast<unsigned char*>(global_nodes);
            p0_arr = reinterpret_cast<uint32_t*>(raw);
            p1_arr = reinterpret_cast<uint32_t*>(raw + total * 4u);
            w0_arr = reinterpret_cast<TapeT*>(raw + total * 8u);
            w1_arr = reinterpret_cast<TapeT*>(raw + total * (8u + sizeof(TapeT)));
            adj_arr = reinterpret_cast<TapeT*>(global_adj);
        }
    }

    AD_PUSH_QUAL uint32_t push_leaf(uint32_t arr_id, uint64_t global_idx) {
        if (!p0_arr || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const size_t pos = (size_t)id * stride + tid;
        p0_arr[pos] = AD_LEAF_TAG;
        p1_arr[pos] = arr_id;
        if constexpr (sizeof(TapeT) >= 8) {
            reinterpret_cast<uint64_t*>(w0_arr)[pos] = global_idx;
        } else {
            reinterpret_cast<uint32_t*>(w0_arr)[pos] = static_cast<uint32_t>(global_idx & 0xFFFFFFFFull);
            reinterpret_cast<uint32_t*>(w1_arr)[pos] = static_cast<uint32_t>(global_idx >> 32);
        }
        adj_arr[pos] = TapeT(0);
        return id;
    }

    AD_PUSH_QUAL uint32_t push_unary(uint32_t p0, T w0) {
        const TapeT tw0 = static_cast<TapeT>(w0);
        if (p0 == AD_NONE || tw0 == TapeT(0)) return AD_NONE;
        if (!p0_arr || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const size_t pos = (size_t)id * stride + tid;
        p0_arr[pos] = p0;
        p1_arr[pos] = AD_NONE;
        w0_arr[pos] = tw0;
        adj_arr[pos] = TapeT(0);
        return id;
    }

    AD_PUSH_QUAL uint32_t push_binary(uint32_t p0, uint32_t p1, T w0, T w1) {
        const TapeT tw0 = static_cast<TapeT>(w0);
        const TapeT tw1 = static_cast<TapeT>(w1);
        const bool a0 = (p0 != AD_NONE && tw0 != TapeT(0));
        const bool a1 = (p1 != AD_NONE && tw1 != TapeT(0));
        if (!a0 && !a1) return AD_NONE;
        if (!p0_arr || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const size_t pos = (size_t)id * stride + tid;
        p0_arr[pos] = a0 ? p0 : AD_NONE;
        p1_arr[pos] = a1 ? p1 : AD_NONE;
        w0_arr[pos] = a0 ? tw0 : TapeT(0);
        w1_arr[pos] = a1 ? tw1 : TapeT(0);
        adj_arr[pos] = TapeT(0);
        return id;
    }

    __device__ __forceinline__ RevVar<T> input(uint32_t arr_id, uint64_t global_idx, T val) {
        uint32_t id = push_leaf(arr_id, global_idx);
        return RevVar<T>(val, id, this);
    }

    __device__ __forceinline__ void seed(uint32_t node_idx, T g) {
        const TapeT tg = static_cast<TapeT>(g);
        if (adj_arr && node_idx != AD_NONE && node_idx < n_nodes && tg != TapeT(0)) {
            adj_arr[(size_t)node_idx * stride + tid] += tg;
        }
    }

    __device__ __noinline__ void reverse_sweep(T* const* grad_inputs, bool use_atomic, bool local_only = false) {
        if (peak_nodes && n_nodes > 0) atomicMax(peak_nodes, n_nodes);
        if (thread_n_nodes_slot) *thread_n_nodes_slot = n_nodes;
        if (!p0_arr || !adj_arr || n_nodes == 0) return;
        if (overflow && *overflow) return;
        const size_t st = stride;
        const size_t t = tid;
        for (int i = (int)n_nodes - 1; i >= 0; --i) {
            const size_t pos = (size_t)i * st + t;
            const TapeT a = adj_arr[pos];
            if (a == TapeT(0)) continue;
            const uint32_t p0 = p0_arr[pos];
            const uint32_t p1 = p1_arr[pos];
            if (p0 == AD_LEAF_TAG) {
                if (!local_only && grad_inputs) {
                    T* gptr = grad_inputs[p1];
                    if (gptr) {
                        uint64_t gidx;
                        if constexpr (sizeof(TapeT) >= 8) {
                            gidx = reinterpret_cast<const uint64_t*>(w0_arr)[pos];
                        } else {
                            gidx = static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(w0_arr)[pos])
                                 | (static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(w1_arr)[pos]) << 32);
                        }
                        const T aval = static_cast<T>(a);
                        if (use_atomic) {
                            ad_atomic_add(&gptr[gidx], aval);
                        } else {
                            gptr[gidx] += aval;
                        }
                    }
                }
            } else {
                if (p0 != AD_NONE) adj_arr[(size_t)p0 * st + t] += a * w0_arr[pos];
                if (p1 != AD_NONE) adj_arr[(size_t)p1 * st + t] += a * w1_arr[pos];
            }
        }
    }
};

#else
// ---------------------------------------------------------------------------
// AoS RevTape: thread-major (default) or warp-interleaved (-DAD_TAPE_WARP_STRIDE)
// ---------------------------------------------------------------------------
#ifdef AD_TAPE_WARP_STRIDE
#define AD_NODE_STRIDE 32ULL
#else
#define AD_NODE_STRIDE 1ULL
#endif

template <typename T>
struct RevTape {
    using TapeT = ad_tape_t<T>;
    RevNode<T>* nodes_lane;
    TapeT* adj_lane;
    uint32_t n_nodes;
    uint32_t max_nodes;
    int* overflow;
    uint32_t* thread_n_nodes_slot;
    uint32_t* peak_nodes;

    __device__ __forceinline__ RevTape(
        RevNode<T>* global_nodes,
        T* global_adj,
        size_t tid,
        size_t max_threads,
        uint32_t max_nodes_per_thread,
        int* overflow_flag,
        uint32_t* thread_n_nodes_arr = nullptr,
        uint32_t* peak_nodes_ptr = nullptr)
        : n_nodes(0u),
          max_nodes(max_nodes_per_thread),
          overflow(overflow_flag),
          thread_n_nodes_slot((tid < max_threads && thread_n_nodes_arr) ? (thread_n_nodes_arr + tid) : nullptr),
          peak_nodes(peak_nodes_ptr)
    {
        if (tid < max_threads && global_nodes && global_adj) {
#ifdef AD_TAPE_WARP_STRIDE
            const size_t wid = tid >> 5;
            const size_t lane = tid & 31ULL;
            const size_t wbase = wid * (size_t)max_nodes_per_thread * 32ULL + lane;
#else
            const size_t wbase = tid * (size_t)max_nodes_per_thread;
#endif
            nodes_lane = global_nodes + wbase;
            adj_lane = reinterpret_cast<TapeT*>(global_adj) + wbase;
        } else {
            nodes_lane = nullptr;
            adj_lane = nullptr;
        }
    }

    __device__ __forceinline__ void store_node(uint32_t id, const RevNode<T>& nd) {
        const size_t off = (size_t)id * AD_NODE_STRIDE;
        if constexpr (sizeof(RevNode<T>) == 16) {
            *reinterpret_cast<uint4*>(nodes_lane + off) = *reinterpret_cast<const uint4*>(&nd);
        } else {
            nodes_lane[off] = nd;
        }
        adj_lane[off] = TapeT(0);
    }

    __device__ __forceinline__ RevNode<T> load_node(uint32_t id) const {
        const size_t off = (size_t)id * AD_NODE_STRIDE;
        if constexpr (sizeof(RevNode<T>) == 16) {
            RevNode<T> nd;
            *reinterpret_cast<uint4*>(&nd) = *reinterpret_cast<const uint4*>(nodes_lane + off);
            return nd;
        } else {
            return nodes_lane[off];
        }
    }

    AD_PUSH_QUAL uint32_t push_leaf(uint32_t arr_id, uint64_t global_idx) {
        if (!nodes_lane || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        RevNode<T> nd;
        nd.p0 = AD_LEAF_TAG;
        nd.p1 = arr_id;
        nd.leaf.global_idx = global_idx;
        store_node(id, nd);
        return id;
    }

    AD_PUSH_QUAL uint32_t push_unary(uint32_t p0, T w0) {
        const TapeT tw0 = static_cast<TapeT>(w0);
        if (p0 == AD_NONE || tw0 == TapeT(0)) return AD_NONE;
        if (!nodes_lane || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        RevNode<T> nd;
        nd.p0 = p0;
        nd.p1 = AD_NONE;
        nd.op.w0 = tw0;
        nd.op.w1 = TapeT(0);
        store_node(id, nd);
        return id;
    }

    AD_PUSH_QUAL uint32_t push_binary(uint32_t p0, uint32_t p1, T w0, T w1) {
        const TapeT tw0 = static_cast<TapeT>(w0);
        const TapeT tw1 = static_cast<TapeT>(w1);
        const bool a0 = (p0 != AD_NONE && tw0 != TapeT(0));
        const bool a1 = (p1 != AD_NONE && tw1 != TapeT(0));
        if (!a0 && !a1) return AD_NONE;
        if (!nodes_lane || n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        uint32_t id = n_nodes++;
        RevNode<T> nd;
        nd.p0 = a0 ? p0 : AD_NONE;
        nd.p1 = a1 ? p1 : AD_NONE;
        nd.op.w0 = a0 ? tw0 : TapeT(0);
        nd.op.w1 = a1 ? tw1 : TapeT(0);
        store_node(id, nd);
        return id;
    }

    __device__ __forceinline__ RevVar<T> input(uint32_t arr_id, uint64_t global_idx, T val) {
        uint32_t id = push_leaf(arr_id, global_idx);
        return RevVar<T>(val, id, this);
    }

    __device__ __forceinline__ void seed(uint32_t node_idx, T g) {
        const TapeT tg = static_cast<TapeT>(g);
        if (node_idx != AD_NONE && adj_lane && node_idx < n_nodes && tg != TapeT(0)) {
            adj_lane[(size_t)node_idx * AD_NODE_STRIDE] += tg;
        }
    }

    __device__ __noinline__ void reverse_sweep(T* const* grad_inputs, bool use_atomic, bool local_only = false) {
        if (peak_nodes && n_nodes > 0) atomicMax(peak_nodes, n_nodes);
        if (thread_n_nodes_slot) *thread_n_nodes_slot = n_nodes;
        if (!nodes_lane || !adj_lane || n_nodes == 0) return;
        if (overflow && *overflow) return;
        for (int i = (int)n_nodes - 1; i >= 0; --i) {
            const TapeT a = adj_lane[(size_t)i * AD_NODE_STRIDE];
            if (a == TapeT(0)) continue;
            const RevNode<T> nd = load_node((uint32_t)i);
            if (nd.p0 == AD_LEAF_TAG) {
                if (!local_only && grad_inputs) {
                    T* gptr = grad_inputs[nd.p1];
                    if (gptr) {
                        const T aval = static_cast<T>(a);
                        if (use_atomic) {
                            ad_atomic_add(&gptr[nd.leaf.global_idx], aval);
                        } else {
                            gptr[nd.leaf.global_idx] += aval;
                        }
                    }
                }
            } else {
                if (nd.p0 != AD_NONE) adj_lane[(size_t)nd.p0 * AD_NODE_STRIDE] += a * nd.op.w0;
                if (nd.p1 != AD_NONE) adj_lane[(size_t)nd.p1 * AD_NODE_STRIDE] += a * nd.op.w1;
            }
        }
    }
};
#endif

// RAII guard ensures reverse_sweep runs on EVERY exit path, including early `return;`
template <typename T>
struct RevSweepGuard {
    RevTape<T>* tape;
    T* const* grad_inputs;
    bool use_atomic;
    bool local_only;
    __device__ __forceinline__ ~RevSweepGuard() {
        tape->reverse_sweep(grad_inputs, use_atomic, local_only);
    }
};

// Deterministic stencil scatter kernel (test-size tool: 1 thread per active input array
// accumulates leaf adjoints in strict ascending thread-ID order -> 0 differing bits).
template <typename T>
__global__ void ad_deterministic_scatter_kernel(
    const RevNode<T>* global_nodes,
    const T* global_adj,
    const uint32_t* thread_n_nodes,
    uint32_t max_nodes,
    size_t n_threads,
    T* const* grad_inputs,
    int n_arrays)
{
    using TapeT = ad_tape_t<T>;
    int arr_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (arr_id >= n_arrays) return;
    T* gptr = grad_inputs[arr_id];
    if (!gptr) return;
#ifdef AD_TAPE_SOA
    const size_t total = (size_t)max_nodes * n_threads;
    const unsigned char* raw = reinterpret_cast<const unsigned char*>(global_nodes);
    const uint32_t* p0_arr = reinterpret_cast<const uint32_t*>(raw);
    const uint32_t* p1_arr = reinterpret_cast<const uint32_t*>(raw + total * 4u);
    const TapeT* w0_arr = reinterpret_cast<const TapeT*>(raw + total * 8u);
    const TapeT* w1_arr = reinterpret_cast<const TapeT*>(raw + total * (8u + sizeof(TapeT)));
    const TapeT* adj_arr = reinterpret_cast<const TapeT*>(global_adj);
    for (size_t tid = 0; tid < n_threads; ++tid) {
        uint32_t nn = thread_n_nodes[tid];
        for (uint32_t i = 0; i < nn; ++i) {
            const size_t pos = (size_t)i * n_threads + tid;
            if (p0_arr[pos] == AD_LEAF_TAG && p1_arr[pos] == (uint32_t)arr_id) {
                TapeT a = adj_arr[pos];
                if (a != TapeT(0)) {
                    uint64_t gidx;
                    if constexpr (sizeof(TapeT) >= 8) {
                        gidx = reinterpret_cast<const uint64_t*>(w0_arr)[pos];
                    } else {
                        gidx = static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(w0_arr)[pos])
                             | (static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(w1_arr)[pos]) << 32);
                    }
                    gptr[gidx] += static_cast<T>(a);
                }
            }
        }
    }
#else
    const TapeT* adj_base = reinterpret_cast<const TapeT*>(global_adj);
    for (size_t tid = 0; tid < n_threads; ++tid) {
        uint32_t nn = thread_n_nodes[tid];
#ifdef AD_TAPE_WARP_STRIDE
        const size_t wid = tid >> 5;
        const size_t lane = tid & 31ULL;
        const size_t wbase = wid * (size_t)max_nodes * 32ULL + lane;
#else
        const size_t wbase = tid * (size_t)max_nodes;
#endif
        const RevNode<T>* nds = global_nodes + wbase;
        const TapeT* adjs = adj_base + wbase;
        for (uint32_t i = 0; i < nn; ++i) {
            const size_t off = (size_t)i * AD_NODE_STRIDE;
            if (nds[off].p0 == AD_LEAF_TAG && nds[off].p1 == (uint32_t)arr_id) {
                TapeT a = adjs[off];
                if (a != TapeT(0)) {
                    gptr[nds[off].leaf.global_idx] += static_cast<T>(a);
                }
            }
        }
    }
#endif
}

// Helper constructors for RevVar operations
template <typename T>
__device__ inline RevVar<T> rev_unary(const RevVar<T>& a, T val, T da) {
    if (a.idx == AD_NONE || !a.tape || da == T(0)) return RevVar<T>(val);
    uint32_t id = a.tape->push_unary(a.idx, da);
    return RevVar<T>(val, id, a.tape);
}

template <typename T>
__device__ inline RevVar<T> rev_binary(const RevVar<T>& a, const RevVar<T>& b, T val, T da, T db) {
    bool act_a = (a.idx != AD_NONE && a.tape && da != T(0));
    bool act_b = (b.idx != AD_NONE && b.tape && db != T(0));
    if (!act_a && !act_b) return RevVar<T>(val);
    RevTape<T>* t = act_a ? a.tape : b.tape;
    uint32_t id = t->push_binary(act_a ? a.idx : AD_NONE, act_b ? b.idx : AD_NONE, act_a ? da : T(0), act_b ? db : T(0));
    return RevVar<T>(val, id, t);
}

template <typename T>
__device__ __forceinline__ RevVar<T> RevVar<T>::operator-() const {
    return rev_unary(*this, -v, T(-1));
}

template <typename T> __device__ __forceinline__ RevVar<T> operator+(const RevVar<T>& a, const RevVar<T>& b) {
    return rev_binary(a, b, a.v + b.v, T(1), T(1));
}
template <typename T> __device__ __forceinline__ RevVar<T> operator-(const RevVar<T>& a, const RevVar<T>& b) {
    return rev_binary(a, b, a.v - b.v, T(1), T(-1));
}
template <typename T> __device__ __forceinline__ RevVar<T> operator*(const RevVar<T>& a, const RevVar<T>& b) {
    return rev_binary(a, b, a.v * b.v, b.v, a.v);
}
template <typename T> __device__ __forceinline__ RevVar<T> operator/(const RevVar<T>& a, const RevVar<T>& b) {
    T q = a.v / b.v;
    T inv_b = T(1) / b.v;
    return rev_binary(a, b, q, inv_b, -q * inv_b);
}

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator+(const RevVar<T>& a, U b) { return rev_unary(a, a.v + static_cast<T>(b), T(1)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator+(U a, const RevVar<T>& b) { return rev_unary(b, static_cast<T>(a) + b.v, T(1)); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator-(const RevVar<T>& a, U b) { return rev_unary(a, a.v - static_cast<T>(b), T(1)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator-(U a, const RevVar<T>& b) { return rev_unary(b, static_cast<T>(a) - b.v, T(-1)); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator*(const RevVar<T>& a, U b) { T tb = static_cast<T>(b); return rev_unary(a, a.v * tb, tb); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator*(U a, const RevVar<T>& b) { T ta = static_cast<T>(a); return rev_unary(b, ta * b.v, ta); }

template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator/(const RevVar<T>& a, U b) { T tb = static_cast<T>(b); return rev_unary(a, a.v / tb, T(1) / tb); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> operator/(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    T q = ta / b.v;
    return rev_unary(b, q, -q / b.v);
}

template <typename T> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator+=(const RevVar<T>& o) { *this = *this + o; return *this; }
template <typename T> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator-=(const RevVar<T>& o) { *this = *this - o; return *this; }
template <typename T> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator*=(const RevVar<T>& o) { *this = *this * o; return *this; }
template <typename T> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator/=(const RevVar<T>& o) { *this = *this / o; return *this; }

template <typename T> template <typename U, typename> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator+=(U s) { *this = *this + s; return *this; }
template <typename T> template <typename U, typename> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator-=(U s) { *this = *this - s; return *this; }
template <typename T> template <typename U, typename> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator*=(U s) { *this = *this * s; return *this; }
template <typename T> template <typename U, typename> __device__ __forceinline__ RevVar<T>& RevVar<T>::operator/=(U s) { *this = *this / s; return *this; }

// Comparisons on .v (exact active-branch preservation)
#define AD_REV_CMP(OP) \
template <typename T> __device__ __forceinline__ bool operator OP(const RevVar<T>& a, const RevVar<T>& b) { return a.v OP b.v; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator OP(const RevVar<T>& a, U b) { return a.v OP static_cast<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator OP(U a, const RevVar<T>& b) { return static_cast<T>(a) OP b.v; }

AD_REV_CMP(<)
AD_REV_CMP(<=)
AD_REV_CMP(>)
AD_REV_CMP(>=)
AD_REV_CMP(==)
AD_REV_CMP(!=)
#undef AD_REV_CMP

// Predicates for RevVar<T>
template <typename T> __device__ __forceinline__ bool isnan(const RevVar<T>& x)    { return p_isnan(x.v); }
template <typename T> __device__ __forceinline__ bool isfinite(const RevVar<T>& x) { return p_isfinite(x.v); }
template <typename T> __device__ __forceinline__ bool isinf(const RevVar<T>& x)    { return p_isinf(x.v); }
template <typename T> __device__ __forceinline__ bool signbit(const RevVar<T>& x)  { return p_signbit(x.v); }

// Math functions for RevVar<T> (exact mirror of Dual<T> derivatives & singular guards)
#define AD_REV_UNARY(NAME, NAMEF, BODY) \
template <typename T> __device__ __forceinline__ RevVar<T> NAME(const RevVar<T>& x) { BODY } \
template <typename T> __device__ __forceinline__ RevVar<T> NAMEF(const RevVar<T>& x) { return NAME(x); }

AD_REV_UNARY(sqrt, sqrtf, {
    T v = p_sqrt(x.v);
    T w = (v > T(0)) ? (T(0.5) / v) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(rsqrt, rsqrtf, {
    T v = p_rsqrt(x.v);
    T w = (x.v > T(0)) ? (T(-0.5) * v / x.v) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(cbrt, cbrtf, {
    T v = p_cbrt(x.v);
    T w = (v != T(0)) ? (T(1) / (T(3) * v * v)) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(exp, expf, {
    T v = p_exp(x.v);
    return rev_unary(x, v, v);
})
AD_REV_UNARY(exp2, exp2f, {
    T v = p_exp2(x.v);
    return rev_unary(x, v, v * c_ln2<T>());
})
AD_REV_UNARY(expm1, expm1f, {
    T v = p_expm1(x.v);
    return rev_unary(x, v, p_exp(x.v));
})
AD_REV_UNARY(log, logf, {
    T v = p_log(x.v);
    T w = (x.v > T(0)) ? (T(1) / x.v) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(log10, log10f, {
    T v = p_log10(x.v);
    T w = (x.v > T(0)) ? (T(1) / (x.v * c_ln10<T>())) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(log2, log2f, {
    T v = p_log2(x.v);
    T w = (x.v > T(0)) ? (T(1) / (x.v * c_ln2<T>())) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(log1p, log1pf, {
    T v = p_log1p(x.v);
    T w = (x.v > T(-1)) ? (T(1) / (T(1) + x.v)) : T(0);
    return rev_unary(x, v, w);
})
AD_REV_UNARY(sin, sinf,   { return rev_unary(x, p_sin(x.v),  p_cos(x.v)); })
AD_REV_UNARY(cos, cosf,   { return rev_unary(x, p_cos(x.v), -p_sin(x.v)); })
AD_REV_UNARY(tan, tanf,   { T v = p_tan(x.v); T c = p_cos(x.v); return rev_unary(x, v, T(1) / (c * c)); })
AD_REV_UNARY(asin, asinf, { T v = p_asin(x.v); T q = T(1) - x.v * x.v; return rev_unary(x, v, (q > T(0)) ? (T(1) / p_sqrt(q)) : T(0)); })
AD_REV_UNARY(acos, acosf, { T v = p_acos(x.v); T q = T(1) - x.v * x.v; return rev_unary(x, v, (q > T(0)) ? (T(-1) / p_sqrt(q)) : T(0)); })
AD_REV_UNARY(atan, atanf, { return rev_unary(x, p_atan(x.v), T(1) / (T(1) + x.v * x.v)); })
AD_REV_UNARY(sinh, sinhf, { return rev_unary(x, p_sinh(x.v), p_cosh(x.v)); })
AD_REV_UNARY(cosh, coshf, { return rev_unary(x, p_cosh(x.v), p_sinh(x.v)); })
AD_REV_UNARY(tanh, tanhf, { T v = p_tanh(x.v); return rev_unary(x, v, T(1) - v * v); })
AD_REV_UNARY(erf,  erff,  { return rev_unary(x, p_erf(x.v),  c_2_sqrt_pi<T>() * p_exp(-x.v * x.v)); })
AD_REV_UNARY(erfc, erfcf, { return rev_unary(x, p_erfc(x.v), -c_2_sqrt_pi<T>() * p_exp(-x.v * x.v)); })
AD_REV_UNARY(fabs, fabsf, {
    T v = p_fabs(x.v);
    T w = (x.v > T(0)) ? T(1) : ((x.v < T(0)) ? T(-1) : T(0));
    return rev_unary(x, v, w);
})
template <typename T> __device__ __forceinline__ RevVar<T> abs(const RevVar<T>& x) { return fabs(x); }
AD_REV_UNARY(floor, floorf, { return RevVar<T>(p_floor(x.v)); })
AD_REV_UNARY(ceil,  ceilf,  { return RevVar<T>(p_ceil(x.v));  })
AD_REV_UNARY(trunc, truncf, { return RevVar<T>(p_trunc(x.v)); })
AD_REV_UNARY(round, roundf, { return RevVar<T>(p_round(x.v)); })
#undef AD_REV_UNARY

// pow / powf
template <typename T>
__device__ __forceinline__ RevVar<T> pow(const RevVar<T>& a, const RevVar<T>& b) {
    T v = p_pow(a.v, b.v);
    T da = T(0);
    if (b.v != T(0)) {
        if (a.v != T(0)) da = b.v * v / a.v;
        else if (b.v == T(1)) da = T(1);
    }
    T db = (a.v > T(0)) ? (v * p_log(a.v)) : T(0);
    return rev_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> pow(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    T v = p_pow(a.v, tb);
    T da = T(0);
    if (tb != T(0)) {
        if (a.v != T(0)) da = tb * v / a.v;
        else if (tb == T(1)) da = T(1);
    }
    return rev_unary(a, v, da);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> pow(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    T v = p_pow(ta, b.v);
    T db = (ta > T(0)) ? (v * p_log(ta)) : T(0);
    return rev_unary(b, v, db);
}
template <typename T> __device__ __forceinline__ RevVar<T> powf(const RevVar<T>& a, const RevVar<T>& b) { return pow(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> powf(const RevVar<T>& a, U b) { return pow(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> powf(U a, const RevVar<T>& b) { return pow(a, b); }

// atan2 / atan2f
template <typename T>
__device__ __forceinline__ RevVar<T> atan2(const RevVar<T>& y, const RevVar<T>& x) {
    T v = p_atan2(y.v, x.v);
    T r2 = x.v * x.v + y.v * y.v;
    T dy = (r2 > T(0)) ? (x.v / r2) : T(0);
    T dx = (r2 > T(0)) ? (-y.v / r2) : T(0);
    return rev_binary(y, x, v, dy, dx);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> atan2(const RevVar<T>& y, U x) { return atan2(y, RevVar<T>(x)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> atan2(U y, const RevVar<T>& x) { return atan2(RevVar<T>(y), x); }
template <typename T> __device__ __forceinline__ RevVar<T> atan2f(const RevVar<T>& y, const RevVar<T>& x) { return atan2(y, x); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> atan2f(const RevVar<T>& y, U x) { return atan2(y, RevVar<T>(x)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> atan2f(U y, const RevVar<T>& x) { return atan2(RevVar<T>(y), x); }

// fmax / fmaxf
template <typename T>
__device__ __forceinline__ RevVar<T> fmax(const RevVar<T>& a, const RevVar<T>& b) {
    if (p_isnan(a.v)) return b;
    if (p_isnan(b.v)) return a;
    if (a.v > b.v) return a;
    if (b.v > a.v) return b;
    return RevVar<T>(p_fmax(a.v, b.v), a.idx, a.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmax(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    if (p_isnan(a.v)) return RevVar<T>(tb);
    if (p_isnan(tb))  return a;
    if (a.v > tb)     return a;
    if (tb > a.v)     return RevVar<T>(tb);
    return RevVar<T>(p_fmax(a.v, tb), a.idx, a.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmax(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    if (p_isnan(ta))  return b;
    if (p_isnan(b.v)) return RevVar<T>(ta);
    if (ta > b.v)     return RevVar<T>(ta);
    if (b.v > ta)     return b;
    return RevVar<T>(p_fmax(ta, b.v));
}
template <typename T> __device__ __forceinline__ RevVar<T> fmaxf(const RevVar<T>& a, const RevVar<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaxf(const RevVar<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaxf(U a, const RevVar<T>& b) { return fmax(a, b); }

// fmin / fminf
template <typename T>
__device__ __forceinline__ RevVar<T> fmin(const RevVar<T>& a, const RevVar<T>& b) {
    if (p_isnan(a.v)) return b;
    if (p_isnan(b.v)) return a;
    if (a.v < b.v) return a;
    if (b.v < a.v) return b;
    return RevVar<T>(p_fmin(a.v, b.v), a.idx, a.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmin(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    if (p_isnan(a.v)) return RevVar<T>(tb);
    if (p_isnan(tb))  return a;
    if (a.v < tb)     return a;
    if (tb < a.v)     return RevVar<T>(tb);
    return RevVar<T>(p_fmin(a.v, tb), a.idx, a.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmin(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    if (p_isnan(ta))  return b;
    if (p_isnan(b.v)) return RevVar<T>(ta);
    if (ta < b.v)     return RevVar<T>(ta);
    if (b.v < ta)     return b;
    return RevVar<T>(p_fmin(ta, b.v));
}
template <typename T> __device__ __forceinline__ RevVar<T> fminf(const RevVar<T>& a, const RevVar<T>& b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fminf(const RevVar<T>& a, U b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fminf(U a, const RevVar<T>& b) { return fmin(a, b); }

// copysign / copysignf
template <typename T>
__device__ __forceinline__ RevVar<T> copysign(const RevVar<T>& a, const RevVar<T>& b) {
    T v = p_copysign(a.v, b.v);
    T w = (a.v == T(0)) ? T(0) : ((p_signbit(a.v) == p_signbit(b.v)) ? T(1) : T(-1));
    return rev_unary(a, v, w);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> copysign(const RevVar<T>& a, U b) { return copysign(a, RevVar<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> copysign(U a, const RevVar<T>& b) { return RevVar<T>(p_copysign(static_cast<T>(a), b.v)); }
template <typename T> __device__ __forceinline__ RevVar<T> copysignf(const RevVar<T>& a, const RevVar<T>& b) { return copysign(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> copysignf(const RevVar<T>& a, U b) { return copysign(a, RevVar<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> copysignf(U a, const RevVar<T>& b) { return copysign(a, b); }

// hypot / hypotf
template <typename T>
__device__ __forceinline__ RevVar<T> hypot(const RevVar<T>& a, const RevVar<T>& b) {
    T v = p_hypot(a.v, b.v);
    T da = (v > T(0)) ? (a.v / v) : T(0);
    T db = (v > T(0)) ? (b.v / v) : T(0);
    return rev_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> hypot(const RevVar<T>& a, U b) { return hypot(a, RevVar<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> hypot(U a, const RevVar<T>& b) { return hypot(RevVar<T>(a), b); }
template <typename T> __device__ __forceinline__ RevVar<T> hypotf(const RevVar<T>& a, const RevVar<T>& b) { return hypot(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> hypotf(const RevVar<T>& a, U b) { return hypot(a, RevVar<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> hypotf(U a, const RevVar<T>& b) { return hypot(RevVar<T>(a), b); }

// fma / fmaf (bit-exact primal via p_fma, exact reverse chain rule)
template <typename T>
__device__ __forceinline__ RevVar<T> fma(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) {
    T v = p_fma(a.v, b.v, c.v);
    RevVar<T> ab = rev_binary(a, b, a.v * b.v, b.v, a.v);
    return rev_binary(ab, c, v, T(1), T(1));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fma(const RevVar<T>& a, const RevVar<T>& b, U c) { return rev_binary(a, b, p_fma(a.v, b.v, static_cast<T>(c)), b.v, a.v); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fma(const RevVar<T>& a, U b, const RevVar<T>& c) { T tb = static_cast<T>(b); return rev_binary(a, c, p_fma(a.v, tb, c.v), tb, T(1)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fma(U a, const RevVar<T>& b, const RevVar<T>& c) { T ta = static_cast<T>(a); return rev_binary(b, c, p_fma(ta, b.v, c.v), ta, T(1)); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fma(const RevVar<T>& a, U b, V c) { T tb = static_cast<T>(b); return rev_unary(a, p_fma(a.v, tb, static_cast<T>(c)), tb); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fma(U a, const RevVar<T>& b, V c) { T ta = static_cast<T>(a); return rev_unary(b, p_fma(ta, b.v, static_cast<T>(c)), ta); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fma(U a, V b, const RevVar<T>& c) { return rev_unary(c, p_fma(static_cast<T>(a), static_cast<T>(b), c.v), T(1)); }

template <typename T> __device__ __forceinline__ RevVar<T> fmaf(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(const RevVar<T>& a, const RevVar<T>& b, U c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(const RevVar<T>& a, U b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(U a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(const RevVar<T>& a, U b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(U a, const RevVar<T>& b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> fmaf(U a, V b, const RevVar<T>& c) { return fma(a, b, c); }

// Bit-level intrinsic helper (used by sfclay.cu sf_f2d, etc.)
__device__ __forceinline__ unsigned int ad_float_as_uint(float x)  { return __float_as_uint(x); }
__device__ __forceinline__ unsigned int ad_float_as_uint(double x) { return __float_as_uint((float)x); }
template <typename T> __device__ __forceinline__ unsigned int ad_float_as_uint(const Dual<T>& x)   { return __float_as_uint((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int ad_float_as_uint(const RevVar<T>& x) { return __float_as_uint((float)x.v); }

// ===========================================================================
// PART 3: POINTER VIEW WRAPPERS FOR ACTIVE KERNEL ARGUMENTS & DEVICE HELPERS
// ===========================================================================

// --- Dual (TL) Pointer Views ---
template <typename T>
struct DualInPtr {
    const T* v;
    const T* d;
    __device__ __forceinline__ Dual<T> operator[](size_t i) const {
        return Dual<T>(v[i], d ? d[i] : T(0));
    }
    __device__ __forceinline__ DualInPtr operator+(size_t off) const {
        return DualInPtr{v + off, d ? (d + off) : nullptr};
    }
};

template <typename T>
struct DualOutRef {
    T* v;
    T* d;
    __device__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (v) *v = x.v;
        if (d) *d = x.d;
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator=(U s) const {
        Dual<T> x(s);
        if (v) *v = x.v;
        if (d) *d = T(0);
        return x;
    }
};

template <typename T>
struct DualOutPtr {
    T* v;
    T* d;
    __device__ __forceinline__ DualOutRef<T> operator[](size_t i) const {
        return DualOutRef<T>{v ? (v + i) : nullptr, d ? (d + i) : nullptr};
    }
    __device__ __forceinline__ DualOutPtr operator+(size_t off) const {
        return DualOutPtr{v ? (v + off) : nullptr, d ? (d + off) : nullptr};
    }
};

template <typename T>
struct DualInOutRef {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    __device__ __forceinline__ operator Dual<T>() const {
        return Dual<T>(*vin, din ? *din : T(0));
    }
    __device__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (vout) *vout = x.v;
        if (dout) *dout = x.d;
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator=(U s) const {
        Dual<T> x(s);
        if (vout) *vout = x.v;
        if (dout) *dout = T(0);
        return x;
    }
    __device__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) + x)); }
    __device__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) - x)); }
    __device__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) * x)); }
    __device__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) / x)); }
};

template <typename T>
struct DualInOutPtr {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    __device__ __forceinline__ DualInOutRef<T> operator[](size_t i) const {
        return DualInOutRef<T>{vin + i, din ? (din + i) : nullptr, vout ? (vout + i) : nullptr, dout ? (dout + i) : nullptr};
    }
    __device__ __forceinline__ DualInOutPtr operator+(size_t off) const {
        return DualInOutPtr{vin + off, din ? (din + off) : nullptr, vout ? (vout + off) : nullptr, dout ? (dout + off) : nullptr};
    }
};

// --- Reverse (AD) Pointer Views ---
template <typename T>
struct RevInPtr {
    const T* v;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    __device__ __forceinline__ RevVar<T> operator[](size_t i) const {
        return tape->input(arr_id, (uint64_t)(base_off + i), v[i]);
    }
    __device__ __forceinline__ RevInPtr operator+(size_t off) const {
        return RevInPtr{v + off, tape, arr_id, base_off + off};
    }
};

template <typename T>
struct RevOutRef {
    T* v;
    const T* dout;
    RevTape<T>* tape;
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        if (v) *v = x.v;
        if (dout && x.idx != AD_NONE) tape->seed(x.idx, *dout);
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const {
        RevVar<T> x(s);
        if (v) *v = x.v;
        return x;
    }
};

template <typename T>
struct RevOutPtr {
    T* v;
    const T* dout;
    RevTape<T>* tape;
    __device__ __forceinline__ RevOutRef<T> operator[](size_t i) const {
        return RevOutRef<T>{v ? (v + i) : nullptr, dout ? (dout + i) : nullptr, tape};
    }
    __device__ __forceinline__ RevOutPtr operator+(size_t off) const {
        return RevOutPtr{v ? (v + off) : nullptr, dout ? (dout + off) : nullptr, tape};
    }
};

template <typename T>
struct RevInOutRef {
    const T* vin;
    T* vout;
    const T* dout;
    RevTape<T>* tape;
    uint32_t arr_id;
    uint64_t global_idx;
    __device__ __forceinline__ operator RevVar<T>() const {
        return tape->input(arr_id, global_idx, *vin);
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        if (vout) *vout = x.v;
        if (dout && x.idx != AD_NONE) tape->seed(x.idx, *dout);
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const {
        RevVar<T> x(s);
        if (vout) *vout = x.v;
        return x;
    }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) / x)); }
};

template <typename T>
struct RevInOutPtr {
    const T* vin;
    T* vout;
    const T* dout;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    __device__ __forceinline__ RevInOutRef<T> operator[](size_t i) const {
        return RevInOutRef<T>{
            vin + i,
            vout ? (vout + i) : nullptr,
            dout ? (dout + i) : nullptr,
            tape,
            arr_id,
            (uint64_t)(base_off + i)
        };
    }
    __device__ __forceinline__ RevInOutPtr operator+(size_t off) const {
        return RevInOutPtr{
            vin + off,
            vout ? (vout + off) : nullptr,
            dout ? (dout + off) : nullptr,
            tape,
            arr_id,
            base_off + off
        };
    }
};


// Direct float32-reading input pointer wrapper (avoids f32->f64 HBM copies in fast kernels)
template <typename T>
struct RevInPtrF32 {
    const float* vin;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    __device__ __forceinline__ RevVar<T> operator[](size_t i) const {
        return tape->input(arr_id, (uint64_t)(base_off + i), static_cast<T>(vin[i]));
    }
    __device__ __forceinline__ RevInPtrF32 operator+(size_t off) const {
        return RevInPtrF32{vin + off, tape, arr_id, base_off + off};
    }
};

} // namespace ad

// Helper macro emitted inside generated _tl/_ad detail namespaces:
// When AD_REAL is double (sizeof == 8), promotes passive float-literal calls like
// atanf(1.0f) or sqrtf(3.0f) to double precision so FP64 primal matches AD_FP64_UNMOD
// to 0 differing bits; disabled via SFINAE when AD_REAL is float (0 differing bits in FP32).
#define AD_FP64_LITERAL_SHIM_1(NAME, NAMEF) \
    template <typename _A, typename = typename ad::enable_if<ad::is_arith<_A>::value>::type> \
    __device__ __host__ __forceinline__ ad_scalar_t NAMEF(_A x) { \
        if constexpr (sizeof(ad_scalar_t) == 8) return ::NAME((double)x); \
        else return ::NAMEF((float)x); \
    }

#define AD_FP64_LITERAL_SHIM_2(NAME, NAMEF) \
    template <typename _A, typename _B, typename = typename ad::enable_if<ad::is_arith<_A>::value && ad::is_arith<_B>::value>::type> \
    __device__ __host__ __forceinline__ ad_scalar_t NAMEF(_A a, _B b) { \
        if constexpr (sizeof(ad_scalar_t) == 8) return ::NAME((double)a, (double)b); \
        else return ::NAMEF((float)a, (float)b); \
    }

#define AD_DECLARE_FP64_LITERAL_SHIMS() \
    AD_FP64_LITERAL_SHIM_1(sqrt, sqrtf) \
    AD_FP64_LITERAL_SHIM_1(cbrt, cbrtf) \
    AD_FP64_LITERAL_SHIM_1(exp, expf) \
    AD_FP64_LITERAL_SHIM_1(exp2, exp2f) \
    AD_FP64_LITERAL_SHIM_1(expm1, expm1f) \
    AD_FP64_LITERAL_SHIM_1(log, logf) \
    AD_FP64_LITERAL_SHIM_1(log10, log10f) \
    AD_FP64_LITERAL_SHIM_1(log2, log2f) \
    AD_FP64_LITERAL_SHIM_1(log1p, log1pf) \
    AD_FP64_LITERAL_SHIM_1(sin, sinf) \
    AD_FP64_LITERAL_SHIM_1(cos, cosf) \
    AD_FP64_LITERAL_SHIM_1(tan, tanf) \
    AD_FP64_LITERAL_SHIM_1(asin, asinf) \
    AD_FP64_LITERAL_SHIM_1(acos, acosf) \
    AD_FP64_LITERAL_SHIM_1(atan, atanf) \
    AD_FP64_LITERAL_SHIM_1(sinh, sinhf) \
    AD_FP64_LITERAL_SHIM_1(cosh, coshf) \
    AD_FP64_LITERAL_SHIM_1(tanh, tanhf) \
    AD_FP64_LITERAL_SHIM_1(erf, erff) \
    AD_FP64_LITERAL_SHIM_1(erfc, erfcf) \
    AD_FP64_LITERAL_SHIM_1(fabs, fabsf) \
    AD_FP64_LITERAL_SHIM_1(floor, floorf) \
    AD_FP64_LITERAL_SHIM_1(ceil, ceilf) \
    AD_FP64_LITERAL_SHIM_1(trunc, truncf) \
    AD_FP64_LITERAL_SHIM_1(round, roundf) \
    AD_FP64_LITERAL_SHIM_2(pow, powf) \
    AD_FP64_LITERAL_SHIM_2(atan2, atan2f) \
    AD_FP64_LITERAL_SHIM_2(fmax, fmaxf) \
    AD_FP64_LITERAL_SHIM_2(fmin, fminf) \
    AD_FP64_LITERAL_SHIM_2(copysign, copysignf) \
    AD_FP64_LITERAL_SHIM_2(hypot, hypotf)

