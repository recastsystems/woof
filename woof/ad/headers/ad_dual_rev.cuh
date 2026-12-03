// SPDX-License-Identifier: Apache-2.0
// gpuwm.ad: header-only forward (Dual<T>) and reverse (RevTape<T>/RevVar<T>) operator-overloading
// types for differentiating CUDA kernels. Part of gpuwm; see docs/ad.md for what it can and cannot do.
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
template <> struct is_arith<char>               { static constexpr bool value = true; };
template <> struct is_arith<signed char>        { static constexpr bool value = true; };
template <> struct is_arith<unsigned char>      { static constexpr bool value = true; };

// ---------------------------------------------------------------------------
// Precision-exact primitive math dispatch (float -> *f, double -> *)
// A float kernel's values are computed with the same float functions it calls; the compiler may still
// contract operations differently from the plain kernel (gpuwm.ad.gates G1 measures the difference),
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
__device__ __host__ __forceinline__ float  p_fmod(float a, float b)    { return ::fmodf(a, b); }
__device__ __host__ __forceinline__ double p_fmod(double a, double b)  { return ::fmod(a, b); }
__device__ __host__ __forceinline__ float  p_remainder(float a, float b)   { return ::remainderf(a, b); }
__device__ __host__ __forceinline__ double p_remainder(double a, double b) { return ::remainder(a, b); }
__device__ __host__ __forceinline__ float  p_rint(float x)             { return ::rintf(x); }
__device__ __host__ __forceinline__ double p_rint(double x)            { return ::rint(x); }
__device__ __host__ __forceinline__ float  p_nearbyint(float x)        { return ::nearbyintf(x); }
__device__ __host__ __forceinline__ double p_nearbyint(double x)       { return ::nearbyint(x); }
__device__ __host__ __forceinline__ float  p_ldexp(float x, int n)     { return ::ldexpf(x, n); }
__device__ __host__ __forceinline__ double p_ldexp(double x, int n)    { return ::ldexp(x, n); }
__device__ __host__ __forceinline__ float  p_frexp(float x, int* e)    { return ::frexpf(x, e); }
__device__ __host__ __forceinline__ double p_frexp(double x, int* e)   { return ::frexp(x, e); }
__device__ __host__ __forceinline__ float  p_asinh(float x)            { return ::asinhf(x); }
__device__ __host__ __forceinline__ double p_asinh(double x)           { return ::asinh(x); }
__device__ __host__ __forceinline__ float  p_acosh(float x)            { return ::acoshf(x); }
__device__ __host__ __forceinline__ double p_acosh(double x)           { return ::acosh(x); }
__device__ __host__ __forceinline__ float  p_atanh(float x)            { return ::atanhf(x); }
__device__ __host__ __forceinline__ double p_atanh(double x)           { return ::atanh(x); }
__device__ __host__ __forceinline__ float  p_tgamma(float x)           { return ::tgammaf(x); }
__device__ __host__ __forceinline__ double p_tgamma(double x)          { return ::tgamma(x); }
__device__ __host__ __forceinline__ float  p_lgamma(float x)           { return ::lgammaf(x); }
__device__ __host__ __forceinline__ double p_lgamma(double x)          { return ::lgamma(x); }
__device__ __host__ __forceinline__ float  p_exp10(float x)            { return ::powf(10.0f, x); }
__device__ __host__ __forceinline__ double p_exp10(double x)           { return ::pow(10.0, x); }
template <typename T>
__device__ __host__ __forceinline__ T p_digamma(T x) {
    // Accurate digamma(x) via recurrence shift to x >= 8 + Bernoulli asymptotic series
#ifdef AD_PURE_FP32
    using W = typename ad_wide_scalar<T>::type;
#else
    using W = double;
#endif
    W z = static_cast<W>(x);
    W r = W(0);
    if (z <= W(0)) return T(0);
    while (z < W(8)) {
        r -= W(1) / z;
        z += W(1);
    }
    W inv = W(1) / z;
    W inv2 = inv * inv;
    r += p_log(z) - W(0.5) * inv
       - inv2 * (W(1.0 / 12.0) - inv2 * (W(1.0 / 120.0) - inv2 * (W(1.0 / 252.0) - inv2 * W(1.0 / 240.0))));
    return static_cast<T>(r);
}
__device__ __host__ __forceinline__ float p_add_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return ::__fadd_rn(a, b);
#else
    return a + b;
#endif
}
__device__ __host__ __forceinline__ double p_add_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return ::__dadd_rn(a, b);
#else
    return a + b;
#endif
}
__device__ __host__ __forceinline__ float p_sub_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return ::__fsub_rn(a, b);
#else
    return a - b;
#endif
}
__device__ __host__ __forceinline__ double p_sub_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return ::__dsub_rn(a, b);
#else
    return a - b;
#endif
}
__device__ __host__ __forceinline__ float p_mul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return ::__fmul_rn(a, b);
#else
    return a * b;
#endif
}
__device__ __host__ __forceinline__ double p_mul_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return ::__dmul_rn(a, b);
#else
    return a * b;
#endif
}
__device__ __host__ __forceinline__ float p_div_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return ::__fdiv_rn(a, b);
#else
    return a / b;
#endif
}
__device__ __host__ __forceinline__ double p_div_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return ::__ddiv_rn(a, b);
#else
    return a / b;
#endif
}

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
template <typename _A, typename _B> struct ad_is_same { static constexpr bool value = false; };
template <typename _A> struct ad_is_same<_A, _A> { static constexpr bool value = true; };
template <typename T> struct RevWide;
template <typename T>
struct Dual {
    T v;
    T d;

    __device__ __host__ __forceinline__ Dual() : v(T(0)), d(T(0)) {}
    __device__ __host__ __forceinline__ Dual(T val, T deriv) : v(val), d(deriv) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) < sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual(const Dual<U>& o)
        : v(static_cast<T>(o.v)), d(static_cast<T>(o.d)) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type, int = 0>
    __device__ __host__ __forceinline__ explicit Dual(const Dual<U>& o)
        : v(static_cast<T>(o.v)), d(static_cast<T>(o.d)) {}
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

    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual& operator=(const Dual<U>& o) { v = static_cast<T>(o.v); d = static_cast<T>(o.d); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual& operator+=(const Dual<U>& o) { v += static_cast<T>(o.v); d += static_cast<T>(o.d); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual& operator-=(const Dual<U>& o) { v -= static_cast<T>(o.v); d -= static_cast<T>(o.d); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual& operator*=(const Dual<U>& o) { return (*this = (*this * Dual<T>(static_cast<T>(o.v), static_cast<T>(o.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual& operator/=(const Dual<U>& o) { return (*this = (*this / Dual<T>(static_cast<T>(o.v), static_cast<T>(o.d)))); }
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

// fmax / fmaxf / fmin / fminf: the value is the forward's own call on the primal values, never
// an operand chosen by a branch, so a clamp built from them compiles as the forward's does.
// THE BREAKAGE: the forward `fmaxf(0.0f, fminf(1.0f, x))` may be compiled to one saturating
// instruction, which gives 0 for a NaN x (IEEE fminf/fmaxf give 1); a value picked by
// isnan/compare branches kept the IEEE 1, so in an opaque short-wave layer (woof-nam
// spcvrtc) the generated kernels' primal differed from the released kernel's.
// The derivative follows the operand IEEE picks (a NaN operand never; a tie takes the first
// operand when it is active, as before).
template <typename T>
__device__ __host__ __forceinline__ Dual<T> fmax(const Dual<T>& a, const Dual<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v > a.v));
    return Dual<T>(p_fmax(a.v, b.v), take_a ? a.d : b.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmax(const Dual<T>& a, U b) {
    T tb = static_cast<T>(b);
    const bool take_a = !p_isnan(a.v) && (p_isnan(tb) || !(tb > a.v));
    return Dual<T>(p_fmax(a.v, tb), take_a ? a.d : T(0));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmax(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    const bool take_b = !p_isnan(b.v) && (p_isnan(ta) || b.v > ta);
    return Dual<T>(p_fmax(ta, b.v), take_b ? b.d : T(0));
}
template <typename T> __device__ __host__ __forceinline__ Dual<T> fmaxf(const Dual<T>& a, const Dual<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaxf(const Dual<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmaxf(U a, const Dual<T>& b) { return fmax(a, b); }

template <typename T>
__device__ __host__ __forceinline__ Dual<T> fmin(const Dual<T>& a, const Dual<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v < a.v));
    return Dual<T>(p_fmin(a.v, b.v), take_a ? a.d : b.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmin(const Dual<T>& a, U b) {
    T tb = static_cast<T>(b);
    const bool take_a = !p_isnan(a.v) && (p_isnan(tb) || !(tb < a.v));
    return Dual<T>(p_fmin(a.v, tb), take_a ? a.d : T(0));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmin(U a, const Dual<T>& b) {
    T ta = static_cast<T>(a);
    const bool take_b = !p_isnan(b.v) && (p_isnan(ta) || b.v < ta);
    return Dual<T>(p_fmin(ta, b.v), take_b ? b.d : T(0));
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

// Extra smooth / piecewise-smooth math for Dual<T>
template <typename T> __device__ __host__ __forceinline__ Dual<T> exp10(const Dual<T>& x) { T v = p_exp10(x.v); return Dual<T>(v, v * c_ln10<T>() * x.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> exp10f(const Dual<T>& x) { return exp10(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> asinh(const Dual<T>& x) { return Dual<T>(p_asinh(x.v), x.d / p_sqrt(x.v * x.v + T(1))); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> asinhf(const Dual<T>& x) { return asinh(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> acosh(const Dual<T>& x) { T q = x.v * x.v - T(1); return Dual<T>(p_acosh(x.v), (q > T(0)) ? (x.d / p_sqrt(q)) : T(0)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> acoshf(const Dual<T>& x) { return acosh(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> atanh(const Dual<T>& x) { T q = T(1) - x.v * x.v; return Dual<T>(p_atanh(x.v), (q > T(0)) ? (x.d / q) : T(0)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> atanhf(const Dual<T>& x) { return atanh(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> tgamma(const Dual<T>& x) { T v = p_tgamma(x.v); return Dual<T>(v, v * p_digamma(x.v) * x.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> tgammaf(const Dual<T>& x) { return tgamma(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> lgamma(const Dual<T>& x) { return Dual<T>(p_lgamma(x.v), p_digamma(x.v) * x.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> lgammaf(const Dual<T>& x) { return lgamma(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> rint(const Dual<T>& x) { return Dual<T>(p_rint(x.v), T(0)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> rintf(const Dual<T>& x) { return rint(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> nearbyint(const Dual<T>& x) { return Dual<T>(p_nearbyint(x.v), T(0)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> nearbyintf(const Dual<T>& x) { return nearbyint(x); }
template <typename T> __device__ __host__ __forceinline__ long lround(const Dual<T>& x) { if constexpr (sizeof(T) == 4) return ::lroundf((float)x.v); else return ::lround((double)x.v); }
template <typename T> __device__ __host__ __forceinline__ long lroundf(const Dual<T>& x) { return ::lroundf((float)x.v); }
template <typename T> __device__ __host__ __forceinline__ long long llround(const Dual<T>& x) { if constexpr (sizeof(T) == 4) return ::llroundf((float)x.v); else return ::llround((double)x.v); }
template <typename T> __device__ __host__ __forceinline__ long long llroundf(const Dual<T>& x) { return ::llroundf((float)x.v); }
template <typename T> __device__ __host__ __forceinline__ long lrint(const Dual<T>& x) { if constexpr (sizeof(T) == 4) return ::lrintf((float)x.v); else return ::lrint((double)x.v); }
template <typename T> __device__ __host__ __forceinline__ long lrintf(const Dual<T>& x) { return ::lrintf((float)x.v); }
template <typename T> __device__ __host__ __forceinline__ long long llrint(const Dual<T>& x) { if constexpr (sizeof(T) == 4) return ::llrintf((float)x.v); else return ::llrint((double)x.v); }
template <typename T> __device__ __host__ __forceinline__ long long llrintf(const Dual<T>& x) { return ::llrintf((float)x.v); }

// fmod / fmodf & remainder / remainderf (piecewise linear: d/da = 1, d/db = -q)
template <typename T> __device__ __host__ __forceinline__ Dual<T> fmod(const Dual<T>& a, const Dual<T>& b) {
    T q = p_trunc(a.v / b.v);
    return Dual<T>(p_fmod(a.v, b.v), a.d - q * b.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmod(const Dual<T>& a, U b) { return Dual<T>(p_fmod(a.v, static_cast<T>(b)), a.d); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> fmod(U a, const Dual<T>& b) { T ta = static_cast<T>(a); T q = p_trunc(ta / b.v); return Dual<T>(p_fmod(ta, b.v), -q * b.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> fmodf(const Dual<T>& a, const Dual<T>& b) { return fmod(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmodf(const Dual<T>& a, U b) { return fmod(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> fmodf(U a, const Dual<T>& b) { return fmod(a, b); }

template <typename T> __device__ __host__ __forceinline__ Dual<T> remainder(const Dual<T>& a, const Dual<T>& b) {
    T q = p_rint(a.v / b.v);
    return Dual<T>(p_remainder(a.v, b.v), a.d - q * b.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> remainder(const Dual<T>& a, U b) { return Dual<T>(p_remainder(a.v, static_cast<T>(b)), a.d); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> remainder(U a, const Dual<T>& b) { T ta = static_cast<T>(a); T q = p_rint(ta / b.v); return Dual<T>(p_remainder(ta, b.v), -q * b.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> remainderf(const Dual<T>& a, const Dual<T>& b) { return remainder(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> remainderf(const Dual<T>& a, U b) { return remainder(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> remainderf(U a, const Dual<T>& b) { return remainder(a, b); }

// sincos / sincosf, ldexp / scalbn, frexp, modf
template <typename T> __device__ __host__ __forceinline__ void sincos(const Dual<T>& x, Dual<T>* s, Dual<T>* c) {
    T sv = p_sin(x.v), cv = p_cos(x.v);
    if (s) *s = Dual<T>(sv, cv * x.d);
    if (c) *c = Dual<T>(cv, -sv * x.d);
}
template <typename T> __device__ __host__ __forceinline__ void sincosf(const Dual<T>& x, Dual<T>* s, Dual<T>* c) { sincos(x, s, c); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> ldexp(const Dual<T>& x, int n) { T sc = p_ldexp(T(1), n); return Dual<T>(p_ldexp(x.v, n), x.d * sc); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> ldexpf(const Dual<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> scalbn(const Dual<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> scalbnf(const Dual<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> scalbln(const Dual<T>& x, long n) { return ldexp(x, (int)n); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> scalblnf(const Dual<T>& x, long n) { return ldexp(x, (int)n); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> frexp(const Dual<T>& x, int* e) { int ev = 0; T m = p_frexp(x.v, &ev); if (e) *e = ev; return Dual<T>(m, p_ldexp(x.d, -ev)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> frexpf(const Dual<T>& x, int* e) { return frexp(x, e); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> modf(const Dual<T>& x, Dual<T>* ip) { T iv = p_trunc(x.v); if (ip) *ip = Dual<T>(iv, T(0)); return Dual<T>(x.v - iv, x.d); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> modff(const Dual<T>& x, Dual<T>* ip) { return modf(x, ip); }

// IEEE-RN intrinsics for Dual<T> (exact rounded primal + exact derivative)
#define AD_DUAL_RN_BIN(FNAME, PFN, DBODY) template <typename T> __device__ __host__ __forceinline__ Dual<T> FNAME(const Dual<T>& a, const Dual<T>& b) { T v = PFN(a.v, b.v); DBODY } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> FNAME(const Dual<T>& a, U b) { return FNAME(a, Dual<T>(b)); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> FNAME(U a, const Dual<T>& b) { return FNAME(Dual<T>(a), b); }

AD_DUAL_RN_BIN(__fadd_rn, p_add_rn, { return Dual<T>(v, a.d + b.d); })
AD_DUAL_RN_BIN(__dadd_rn, p_add_rn, { return Dual<T>(v, a.d + b.d); })
AD_DUAL_RN_BIN(__fsub_rn, p_sub_rn, { return Dual<T>(v, a.d - b.d); })
AD_DUAL_RN_BIN(__dsub_rn, p_sub_rn, { return Dual<T>(v, a.d - b.d); })
AD_DUAL_RN_BIN(__fmul_rn, p_mul_rn, { return Dual<T>(v, a.d * b.v + a.v * b.d); })
AD_DUAL_RN_BIN(__dmul_rn, p_mul_rn, { return Dual<T>(v, a.d * b.v + a.v * b.d); })
AD_DUAL_RN_BIN(__fdiv_rn, p_div_rn, { return Dual<T>(v, (a.d - v * b.d) / b.v); })
AD_DUAL_RN_BIN(__ddiv_rn, p_div_rn, { return Dual<T>(v, (a.d - v * b.d) / b.v); })
#undef AD_DUAL_RN_BIN

// Fast-math & rounding-conversion intrinsics for Dual<T>
template <typename T> __device__ __forceinline__ Dual<T> __expf(const Dual<T>& x) {
    T v = (sizeof(T) == 4) ? static_cast<T>(::__expf(static_cast<float>(x.v))) : p_exp(x.v);
    return Dual<T>(v, v * x.d);
}
template <typename T> __device__ __forceinline__ Dual<T> __powf(const Dual<T>& a, const Dual<T>& b) {
    T v = (sizeof(T) == 4) ? static_cast<T>(::__powf(static_cast<float>(a.v), static_cast<float>(b.v))) : p_pow(a.v, b.v);
    T d = T(0);
    if (a.d != T(0) && b.v != T(0)) {
#ifdef AD_PURE_FP32
        T da = (a.v != T(0)) ? (b.v * v / a.v) : ((b.v == T(1)) ? T(1) : T(0));
        d += da * a.d;
#else
        double da = (a.v != T(0)) ? ((double)b.v * (double)v / (double)a.v) : ((b.v == T(1)) ? 1.0 : 0.0);
        d += static_cast<T>(da) * a.d;
#endif
    }
    if (b.d != T(0) && a.v > T(0) && v != T(0)) {
#ifdef AD_PURE_FP32
        d += (v * p_log(a.v)) * b.d;
#else
        d += static_cast<T>((double)v * p_log((double)a.v)) * b.d;
#endif
    }
    return Dual<T>(v, d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<T> __powf(const Dual<T>& a, U b) { return __powf(a, Dual<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<T> __powf(U a, const Dual<T>& b) { return __powf(Dual<T>(a), b); }
template <typename T> __device__ __forceinline__ Dual<T> __double2float_rz(const Dual<T>& x) { return x; }
template <typename T> __device__ __forceinline__ Dual<T> __double2float_ru(const Dual<T>& x) { return x; }
template <typename T> __device__ __forceinline__ Dual<T> __double2float_rd(const Dual<T>& x) { return x; }
__device__ __forceinline__ Dual<float> __double2float_rz(const Dual<double>& x) { return Dual<float>(::__double2float_rz(x.v), static_cast<float>(x.d)); }
__device__ __forceinline__ Dual<float> __double2float_ru(const Dual<double>& x) { return Dual<float>(::__double2float_ru(x.v), static_cast<float>(x.d)); }
__device__ __forceinline__ Dual<float> __double2float_rd(const Dual<double>& x) { return Dual<float>(::__double2float_rd(x.v), static_cast<float>(x.d)); }
template <typename T> __device__ __forceinline__ Dual<double> __float2double_rn(const Dual<T>& x) { return Dual<double>(static_cast<double>(x.v), static_cast<double>(x.d)); }

template <typename T> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(const Dual<T>& a, const Dual<T>& b, U c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(const Dual<T>& a, U b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(U a, const Dual<T>& b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(const Dual<T>& a, U b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(U a, const Dual<T>& b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fmaf_rn(U a, V b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __fma_rn(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fma_rn(const Dual<T>& a, const Dual<T>& b, U c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fma_rn(const Dual<T>& a, U b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> __fma_rn(U a, const Dual<T>& b, const Dual<T>& c) { return fma(a, b, c); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __fsqrt_rn(const Dual<T>& x) { return sqrt(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __dsqrt_rn(const Dual<T>& x) { return sqrt(x); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __frcp_rn(const Dual<T>& x) { return Dual<T>(T(1)) / x; }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __frsqrt_rn(const Dual<T>& x) { return rsqrt(x); }

template <typename T> __device__ __forceinline__ int __float2int_rn(const Dual<T>& x) { return ::__float2int_rn((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_rz(const Dual<T>& x) { return ::__float2int_rz((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_ru(const Dual<T>& x) { return ::__float2int_ru((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_rd(const Dual<T>& x) { return ::__float2int_rd((float)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rn(const Dual<T>& x) { return ::__double2int_rn((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rz(const Dual<T>& x) { return ::__double2int_rz((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_ru(const Dual<T>& x) { return ::__double2int_ru((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rd(const Dual<T>& x) { return ::__double2int_rd((double)x.v); }
template <typename T> __device__ __forceinline__ long long __float2ll_rn(const Dual<T>& x) { return ::__float2ll_rn((float)x.v); }
template <typename T> __device__ __forceinline__ long long __float2ll_rz(const Dual<T>& x) { return ::__float2ll_rz((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int __float2uint_rn(const Dual<T>& x) { return ::__float2uint_rn((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int __float2uint_rz(const Dual<T>& x) { return ::__float2uint_rz((float)x.v); }

// ===========================================================================
// PART 2: PER-THREAD GPU WENGERT TAPE REVERSE-MODE AD -- RevTape<T>, RevVar<T>
// ===========================================================================
static constexpr uint32_t AD_NONE      = 0xFFFFFFFFu;
static constexpr uint32_t AD_LEAF_TAG  = 0xFFFFFFFEu;
static constexpr uint32_t AD_STORE_TAG = 0xFFFFFFFDu;

__device__ __host__ __forceinline__ void ad_pack_u32_in_adj(float* slot, uint32_t v) {
    *reinterpret_cast<uint32_t*>(slot) = v;
}
__device__ __host__ __forceinline__ uint32_t ad_unpack_u32_from_adj(const float* slot) {
    return *reinterpret_cast<const uint32_t*>(slot);
}
__device__ __host__ __forceinline__ void ad_pack_u32_in_adj(double* slot, uint32_t v) {
    *reinterpret_cast<uint32_t*>(slot) = v;
}
__device__ __host__ __forceinline__ uint32_t ad_unpack_u32_from_adj(const double* slot) {
    return *reinterpret_cast<const uint32_t*>(slot);
}

// Compact Wengert tape entry: 16 bytes (FP32) or 24 bytes (FP64).
// Tape element storage type: matches T by default; FP32 when AD_TAPE_FP32 is enabled
// (NOTE: AD_TAPE_FP32 is a reduced-precision adjoint mode and is NOT FP64-exact).
template <typename T> struct ad_tape_type { using type = T; };
#ifdef AD_TAPE_FP32
template <> struct ad_tape_type<double> { using type = float; };
#endif
template <typename T> using ad_tape_t = typename ad_tape_type<T>::type;

template <typename T> struct ad_wide_scalar { using type = double; };
#ifdef AD_PURE_FP32
template <> struct ad_wide_scalar<float> { using type = float; };
#endif
template <typename T> using ad_wide_t_of = typename ad_wide_scalar<T>::type;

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

    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar& operator=(const _W& o) { v = static_cast<T>(o.v); idx = o.idx; tape = o.tape; return *this; }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar& operator+=(const _W& o) { return (*this += RevVar<T>(static_cast<T>(o.v), o.idx, o.tape)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar& operator-=(const _W& o) { return (*this -= RevVar<T>(static_cast<T>(o.v), o.idx, o.tape)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar& operator*=(const _W& o) { return (*this *= RevVar<T>(static_cast<T>(o.v), o.idx, o.tape)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar& operator/=(const _W& o) { return (*this /= RevVar<T>(static_cast<T>(o.v), o.idx, o.tape)); }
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
    uint32_t last_store_node;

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
          peak_nodes(peak_nodes_ptr),
          last_store_node(AD_NONE)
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

    __device__ __forceinline__ void reset() {
        n_nodes = 0u;
        last_store_node = AD_NONE;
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

    AD_PUSH_QUAL void record_store(uint32_t val_idx, const T* dout_ptr) {
        if (!p0_arr || !dout_ptr) return;
        const uint64_t key = reinterpret_cast<uint64_t>(dout_ptr);
        uint32_t cur = last_store_node;
        while (cur != AD_NONE) {
            const size_t pos = (size_t)cur * stride + tid;
            uint64_t k2;
            if constexpr (sizeof(TapeT) >= 8) {
                k2 = reinterpret_cast<uint64_t*>(w0_arr)[pos];
            } else {
                k2 = static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w0_arr)[pos])
                   | (static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w1_arr)[pos]) << 32);
            }
            if (k2 == key) {
                p1_arr[pos] = val_idx;
                return;
            }
            cur = ad_unpack_u32_from_adj(&adj_arr[pos]);
        }
        if (n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return;
        }
        const uint32_t id = n_nodes++;
        const size_t pos = (size_t)id * stride + tid;
        p0_arr[pos] = AD_STORE_TAG;
        p1_arr[pos] = val_idx;
        if constexpr (sizeof(TapeT) >= 8) {
            reinterpret_cast<uint64_t*>(w0_arr)[pos] = key;
        } else {
            reinterpret_cast<uint32_t*>(w0_arr)[pos] = static_cast<uint32_t>(key & 0xFFFFFFFFull);
            reinterpret_cast<uint32_t*>(w1_arr)[pos] = static_cast<uint32_t>(key >> 32);
        }
        ad_pack_u32_in_adj(&adj_arr[pos], last_store_node);
        last_store_node = id;
    }

    __device__ __forceinline__ bool find_store(const T* dout_ptr, uint32_t* out_val_idx) const {
        if (!p0_arr || !dout_ptr) return false;
        const uint64_t key = reinterpret_cast<uint64_t>(dout_ptr);
        uint32_t cur = last_store_node;
        while (cur != AD_NONE) {
            const size_t pos = (size_t)cur * stride + tid;
            uint64_t k2;
            if constexpr (sizeof(TapeT) >= 8) {
                k2 = reinterpret_cast<uint64_t*>(w0_arr)[pos];
            } else {
                k2 = static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w0_arr)[pos])
                   | (static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w1_arr)[pos]) << 32);
            }
            if (k2 == key) {
                *out_val_idx = p1_arr[pos];
                return true;
            }
            cur = ad_unpack_u32_from_adj(&adj_arr[pos]);
        }
        return false;
    }

    __device__ __noinline__ void reverse_sweep(T* const* grad_inputs, bool use_atomic, bool local_only = false) {
        if (peak_nodes && n_nodes > 0) atomicMax(peak_nodes, n_nodes);
        if (thread_n_nodes_slot) *thread_n_nodes_slot = n_nodes;
        if (!p0_arr || !adj_arr || n_nodes == 0) return;
        if (overflow && *overflow) return;
        const size_t st = stride;
        const size_t t = tid;
        // Seed only the final store per output address (a word stored twice is seeded once)
        {
            uint32_t cur = last_store_node;
            while (cur != AD_NONE) {
                const size_t pos = (size_t)cur * st + t;
                const uint32_t next = ad_unpack_u32_from_adj(&adj_arr[pos]);
                adj_arr[pos] = TapeT(0);
                const uint32_t vidx = p1_arr[pos];
                if (vidx != AD_NONE) {
                    uint64_t ptr_u64;
                    if constexpr (sizeof(TapeT) >= 8) {
                        ptr_u64 = reinterpret_cast<uint64_t*>(w0_arr)[pos];
                    } else {
                        ptr_u64 = static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w0_arr)[pos])
                                | (static_cast<uint64_t>(reinterpret_cast<uint32_t*>(w1_arr)[pos]) << 32);
                    }
                    if (ptr_u64) seed(vidx, *reinterpret_cast<const T*>(ptr_u64));
                }
                cur = next;
            }
        }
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
                if (p0 != AD_NONE) {
                    const TapeT w0 = w0_arr[pos];
                    if (w0 != TapeT(0)) adj_arr[(size_t)p0 * st + t] += a * w0;
                }
                if (p1 != AD_NONE) {
                    const TapeT w1 = w1_arr[pos];
                    if (w1 != TapeT(0)) adj_arr[(size_t)p1 * st + t] += a * w1;
                }
            }
        }
    }
};

#else
// ---------------------------------------------------------------------------
// AoS RevTape: thread-major (default) or warp-interleaved (-DAD_TAPE_WARP_STRIDE)
// ---------------------------------------------------------------------------
#ifdef AD_TAPE_TILE8
#define AD_NODE_STRIDE 1ULL
#define AD_TAPE_OFF(id) ((((size_t)((uint32_t)(id) & ~7u)) << 5) | (size_t)((uint32_t)(id) & 7u))
#elif defined(AD_TAPE_WARP_STRIDE)
#define AD_NODE_STRIDE 32ULL
#define AD_TAPE_OFF(id) ((size_t)(id) * 32ULL)
#else
#define AD_NODE_STRIDE 1ULL
#define AD_TAPE_OFF(id) ((size_t)(id))
#endif

#ifdef AD_COMPACT_TAPE16
static constexpr unsigned short AD16_NONE  = 0xFFFFu;
static constexpr unsigned short AD16_LEAF  = 0xFFFEu;
static constexpr unsigned short AD16_STORE = 0xFFFDu;
static constexpr unsigned short AD16_CKPT  = 0xFFFCu;
static constexpr uint32_t AD16_MAX_NODE    = 0xFFFBu;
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
    uint32_t last_store_node;
#ifdef AD_FAST_STORE_TABLE
    static constexpr uint32_t STORE_HASH_SZ = 256u;
    static constexpr uint32_t STORE_MAX = 224u;
    const T* store_ptrs[STORE_MAX];
    uint32_t store_idxs[STORE_MAX];
    alignas(8) unsigned char store_head[STORE_HASH_SZ];
    unsigned char  store_next[STORE_MAX];
    unsigned short n_stores;
    __device__ __forceinline__ void _clear_store_table() {
        n_stores = 0u;
        uint64_t* hp = reinterpret_cast<uint64_t*>(store_head);
        #pragma unroll
        for (int k = 0; k < 32; ++k) hp[k] = 0xFFFFFFFFFFFFFFFFULL;
    }
    __device__ __forceinline__ static uint32_t _store_hash(uint64_t key) {
        return static_cast<uint32_t>((key >> 2) ^ (key >> 11) ^ (key >> 19)) & (STORE_HASH_SZ - 1u);
    }
#endif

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
          peak_nodes(peak_nodes_ptr),
          last_store_node(AD_NONE)
    {
        #ifdef AD_COMPACT_TAPE16
        if (tid < max_threads && global_nodes) {
#else
        if (tid < max_threads && global_nodes && global_adj) {
#endif
#ifdef AD_TAPE_TILE8
            const size_t wid = tid >> 5;
            const size_t lane = tid & 31ULL;
            const size_t wbase = wid * (size_t)max_nodes_per_thread * 32ULL + (lane << 3);
#elif defined(AD_TAPE_WARP_STRIDE)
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
#ifdef AD_FAST_STORE_TABLE
        _clear_store_table();
#endif
    }

    __device__ __forceinline__ void reset() {
        n_nodes = 0u;
        last_store_node = AD_NONE;
#ifdef AD_FAST_STORE_TABLE
        _clear_store_table();
#endif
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

#ifdef AD_COMPACT_TAPE16
    __device__ __forceinline__ void store_compact(uint32_t id, uint32_t p01, uint32_t y, uint32_t z) {
        *reinterpret_cast<uint4*>(nodes_lane + AD_TAPE_OFF(id)) = make_uint4(p01, y, z, 0u);
    }

    AD_PUSH_QUAL uint32_t push_leaf(uint32_t arr_id, uint64_t global_idx) {
        if (!nodes_lane || n_nodes >= max_nodes || n_nodes >= AD16_MAX_NODE) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const uint32_t p01 = static_cast<uint32_t>(AD16_LEAF) | (arr_id << 16);
        store_compact(id, p01, static_cast<uint32_t>(global_idx), static_cast<uint32_t>(global_idx >> 32));
        return id;
    }

    AD_PUSH_QUAL uint32_t push_unary(uint32_t p0, T w0) {
        const float tw0 = static_cast<float>(w0);
        if (p0 == AD_NONE || tw0 == 0.0f) return AD_NONE;
        if (!nodes_lane || n_nodes >= max_nodes || n_nodes >= AD16_MAX_NODE) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const uint32_t p01 = (p0 & 0xFFFFu) | (static_cast<uint32_t>(AD16_NONE) << 16);
        store_compact(id, p01, __float_as_uint(tw0), 0u);
        return id;
    }

    AD_PUSH_QUAL uint32_t push_binary(uint32_t p0, uint32_t p1, T w0, T w1) {
        const float tw0 = static_cast<float>(w0);
        const float tw1 = static_cast<float>(w1);
        const bool a0 = (p0 != AD_NONE && tw0 != 0.0f);
        const bool a1 = (p1 != AD_NONE && tw1 != 0.0f);
        if (!a0 && !a1) return AD_NONE;
        if (!nodes_lane || n_nodes >= max_nodes || n_nodes >= AD16_MAX_NODE) {
            if (overflow) atomicExch(overflow, 1);
            return AD_NONE;
        }
        const uint32_t id = n_nodes++;
        const uint32_t c0 = a0 ? (p0 & 0xFFFFu) : static_cast<uint32_t>(AD16_NONE);
        const uint32_t c1 = a1 ? (p1 & 0xFFFFu) : static_cast<uint32_t>(AD16_NONE);
        store_compact(id, c0 | (c1 << 16), a0 ? __float_as_uint(tw0) : 0u, a1 ? __float_as_uint(tw1) : 0u);
        return id;
    }

    __device__ __forceinline__ RevVar<T> input(uint32_t arr_id, uint64_t global_idx, T val) {
        uint32_t id = push_leaf(arr_id, global_idx);
        return RevVar<T>(val, id, this);
    }

    __device__ __forceinline__ void seed(uint32_t node_idx, T g) {
        const float tg = static_cast<float>(g);
        if (node_idx != AD_NONE && nodes_lane && node_idx < n_nodes && tg != 0.0f) {
            reinterpret_cast<float*>(nodes_lane + AD_TAPE_OFF(node_idx))[3] += tg;
        }
    }
#else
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
#endif

    AD_PUSH_QUAL void record_store(uint32_t val_idx, const T* dout_ptr) {
        if (!nodes_lane || !dout_ptr) return;
        const uint64_t key = reinterpret_cast<uint64_t>(dout_ptr);
#ifdef AD_FAST_STORE_TABLE
        const uint32_t h = _store_hash(key);
        unsigned char cur_s = store_head[h];
        while (cur_s != 0xFFu) {
            if (store_ptrs[cur_s] == dout_ptr) {
                store_idxs[cur_s] = val_idx;
                return;
            }
            cur_s = store_next[cur_s];
        }
        if (n_stores < STORE_MAX) {
            const unsigned char s = static_cast<unsigned char>(n_stores++);
            store_ptrs[s] = dout_ptr;
            store_idxs[s] = val_idx;
            store_next[s] = store_head[h];
            store_head[h] = s;
            return;
        }
#endif
        uint32_t cur = last_store_node;
        while (cur != AD_NONE) {
            const size_t off = (size_t)cur * AD_NODE_STRIDE;
            if (nodes_lane[off].leaf.global_idx == key) {
                nodes_lane[off].p1 = val_idx;
                return;
            }
            cur = ad_unpack_u32_from_adj(&adj_lane[off]);
        }
        if (n_nodes >= max_nodes) {
            if (overflow) atomicExch(overflow, 1);
            return;
        }
        const uint32_t id = n_nodes++;
        RevNode<T> nd;
        nd.p0 = AD_STORE_TAG;
        nd.p1 = val_idx;
        nd.leaf.global_idx = key;
        store_node(id, nd);
        ad_pack_u32_in_adj(&adj_lane[(size_t)id * AD_NODE_STRIDE], last_store_node);
        last_store_node = id;
    }

    __device__ __forceinline__ bool find_store(const T* dout_ptr, uint32_t* out_val_idx) const {
        if (!nodes_lane || !dout_ptr) return false;
        const uint64_t key = reinterpret_cast<uint64_t>(dout_ptr);
#ifdef AD_FAST_STORE_TABLE
        const uint32_t h = _store_hash(key);
        unsigned char cur_s = store_head[h];
        while (cur_s != 0xFFu) {
            if (store_ptrs[cur_s] == dout_ptr) {
                *out_val_idx = store_idxs[cur_s];
                return true;
            }
            cur_s = store_next[cur_s];
        }
        if (last_store_node == AD_NONE) return false;
#endif
        uint32_t cur = last_store_node;
        while (cur != AD_NONE) {
            const size_t off = (size_t)cur * AD_NODE_STRIDE;
            if (nodes_lane[off].leaf.global_idx == key) {
                *out_val_idx = nodes_lane[off].p1;
                return true;
            }
            cur = ad_unpack_u32_from_adj(&adj_lane[off]);
        }
        return false;
    }

    __device__ __noinline__ void reverse_sweep(T* const* grad_inputs, bool use_atomic, bool local_only = false) {
        if (peak_nodes && n_nodes > 0) atomicMax(peak_nodes, n_nodes);
        if (thread_n_nodes_slot) *thread_n_nodes_slot = n_nodes;
        #ifdef AD_COMPACT_TAPE16
        if (!nodes_lane || n_nodes == 0) return;
#else
        if (!nodes_lane || !adj_lane || n_nodes == 0) return;
#endif
        if (overflow && *overflow) return;
        // Seed only the final store per output address (a word stored twice is seeded once)
#ifdef AD_FAST_STORE_TABLE
        for (uint32_t s = 0u; s < static_cast<uint32_t>(n_stores); ++s) {
            const uint32_t vi = store_idxs[s];
            const T* dp = store_ptrs[s];
            if (vi != AD_NONE && dp) {
                seed(vi, *dp);
            }
        }
#endif
        {
            uint32_t cur = last_store_node;
            while (cur != AD_NONE) {
                const size_t off = (size_t)cur * AD_NODE_STRIDE;
                const uint32_t next = ad_unpack_u32_from_adj(&adj_lane[off]);
                adj_lane[off] = TapeT(0);
                const RevNode<T> nd = load_node(cur);
                if (nd.p1 != AD_NONE && nd.leaf.global_idx) {
                    seed(nd.p1, *reinterpret_cast<const T*>(nd.leaf.global_idx));
                }
                cur = next;
            }
        }
#ifdef AD_COMPACT_TAPE16
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
        auto _step = [&](int i, const uint4& raw) {
            const float a = __uint_as_float(raw.w) + c0;
            c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = 0.0f;
            if (a == 0.0f) return;
            const unsigned short p0 = static_cast<unsigned short>(raw.x & 0xFFFFu);
            const unsigned short p1 = static_cast<unsigned short>(raw.x >> 16);
            if (p0 == AD16_LEAF) {
                if (!local_only && grad_inputs) {
                    T* gptr = grad_inputs[p1];
                    if (gptr) {
                        const uint64_t gidx = static_cast<uint64_t>(raw.y) | (static_cast<uint64_t>(raw.z) << 32);
                        const T aval = static_cast<T>(a);
                        if (use_atomic) ad_atomic_add(&gptr[gidx], aval);
                        else gptr[gidx] += aval;
                    }
                }
            } else if (p0 != AD16_STORE && p0 != AD16_CKPT) {
                if (p0 != AD16_NONE) {
                    const float v0 = a * __uint_as_float(raw.y);
                    const int d = i - (int)p0;
                    if (d == 1) c0 += v0;
                    else if (d == 2) c1 += v0;
                    else if (d == 3) c2 += v0;
                    else if (d == 4) c3 += v0;
                    else if (d == 5) c4 += v0;
                    else if (d == 6) c5 += v0;
                    else if (d == 7) c6 += v0;
                    else if (d == 8) c7 += v0;
                    else reinterpret_cast<float*>(nodes_lane + AD_TAPE_OFF(p0))[3] += v0;
                }
                if (p1 != AD16_NONE) {
                    const float v1 = a * __uint_as_float(raw.z);
                    const int d = i - (int)p1;
                    if (d == 1) c0 += v1;
                    else if (d == 2) c1 += v1;
                    else if (d == 3) c2 += v1;
                    else if (d == 4) c3 += v1;
                    else if (d == 5) c4 += v1;
                    else if (d == 6) c5 += v1;
                    else if (d == 7) c6 += v1;
                    else if (d == 8) c7 += v1;
                    else reinterpret_cast<float*>(nodes_lane + AD_TAPE_OFF(p1))[3] += v1;
                }
            }
        };
        int i = (int)n_nodes - 1;
        // Align to tile-of-8 boundary, then process full 8-node (128 B cache line!) tiles in 2x4 batches
        for (; i >= 0 && ((i & 7) != 7); --i) {
            _step(i, *reinterpret_cast<const uint4*>(nodes_lane + AD_TAPE_OFF(i)));
        }
        for (; i >= 7; i -= 8) {
            const RevNode<T>* base = nodes_lane + AD_TAPE_OFF(i - 7);
            const uint4 r7 = *reinterpret_cast<const uint4*>(base + 7);
            const uint4 r6 = *reinterpret_cast<const uint4*>(base + 6);
            const uint4 r5 = *reinterpret_cast<const uint4*>(base + 5);
            const uint4 r4 = *reinterpret_cast<const uint4*>(base + 4);
            _step(i, r7); _step(i - 1, r6); _step(i - 2, r5); _step(i - 3, r4);
            const uint4 r3 = *reinterpret_cast<const uint4*>(base + 3);
            const uint4 r2 = *reinterpret_cast<const uint4*>(base + 2);
            const uint4 r1 = *reinterpret_cast<const uint4*>(base + 1);
            const uint4 r0 = *reinterpret_cast<const uint4*>(base + 0);
            _step(i - 4, r3); _step(i - 5, r2); _step(i - 6, r1); _step(i - 7, r0);
        }
        for (; i >= 0; --i) {
            _step(i, *reinterpret_cast<const uint4*>(nodes_lane + AD_TAPE_OFF(i)));
        }
#else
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
                if (nd.p0 != AD_NONE && nd.op.w0 != TapeT(0)) adj_lane[(size_t)nd.p0 * AD_NODE_STRIDE] += a * nd.op.w0;
                if (nd.p1 != AD_NONE && nd.op.w1 != TapeT(0)) adj_lane[(size_t)nd.p1 * AD_NODE_STRIDE] += a * nd.op.w1;
            }
        }
#endif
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
    const RevNode<T>* __restrict__ global_nodes,
    const T* __restrict__ global_adj,
    const uint32_t* __restrict__ thread_n_nodes,
    uint32_t max_nodes,
    size_t n_threads,
    T* const* __restrict__ grad_inputs,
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
__device__ __forceinline__ RevVar<T> rev_unary(const RevVar<T>& a, T val, T da) {
    if (a.idx == AD_NONE || !a.tape || da == T(0)) return RevVar<T>(val);
#ifdef AD_ELIDE_ID
    if (da == T(1)) return RevVar<T>(val, a.idx, a.tape);
#endif
    uint32_t id = a.tape->push_unary(a.idx, da);
    return RevVar<T>(val, id, a.tape);
}

template <typename T>
__device__ __forceinline__ RevVar<T> rev_binary(const RevVar<T>& a, const RevVar<T>& b, T val, T da, T db) {
    bool act_a = (a.idx != AD_NONE && a.tape && da != T(0));
    bool act_b = (b.idx != AD_NONE && b.tape && db != T(0));
    if (!act_a && !act_b) return RevVar<T>(val);
#ifdef AD_ELIDE_ID
    if (act_a && !act_b) {
        if (da == T(1)) return RevVar<T>(val, a.idx, a.tape);
        return RevVar<T>(val, a.tape->push_unary(a.idx, da), a.tape);
    }
    if (!act_a && act_b) {
        if (db == T(1)) return RevVar<T>(val, b.idx, b.tape);
        return RevVar<T>(val, b.tape->push_unary(b.idx, db), b.tape);
    }
    if (a.idx == b.idx) {
        T ds = da + db;
        if (ds == T(0)) return RevVar<T>(val);
        if (ds == T(1)) return RevVar<T>(val, a.idx, a.tape);
        return RevVar<T>(val, a.tape->push_unary(a.idx, ds), a.tape);
    }
#endif
    RevTape<T>* t = act_a ? a.tape : b.tape;
    uint32_t id = t->push_binary(act_a ? a.idx : AD_NONE, act_b ? b.idx : AD_NONE, act_a ? da : T(0), act_b ? db : T(0));
    return RevVar<T>(val, id, t);
}

template <typename T>
__device__ __forceinline__ RevVar<T> RevVar<T>::operator-() const {
    return rev_unary(*this, -v, T(-1));
}

template <typename T>
__device__ __forceinline__ RevVar<T> rev_lin2(const RevVar<T>& a, const RevVar<T>& b, T ca, T cb) {
    return rev_binary(a, b, ca * a.v + cb * b.v, ca, cb);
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
    if (a.idx != AD_NONE && b.v != T(0)) {
#ifdef AD_PURE_FP32
        da = (a.v != T(0)) ? (b.v * v / a.v) : ((b.v == T(1)) ? T(1) : T(0));
#else
        double dad = (a.v != T(0)) ? ((double)b.v * (double)v / (double)a.v) : ((b.v == T(1)) ? 1.0 : 0.0);
        da = static_cast<T>(dad);
#endif
    }
    T db = T(0);
    if (b.idx != AD_NONE && a.v > T(0) && v != T(0)) {
#ifdef AD_PURE_FP32
        db = v * p_log(a.v);
#else
        db = static_cast<T>((double)v * p_log((double)a.v));
#endif
    }
    return rev_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> pow(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    T v = p_pow(a.v, tb);
    T da = T(0);
    if (a.idx != AD_NONE && tb != T(0)) {
#ifdef AD_PURE_FP32
        da = (a.v != T(0)) ? (tb * v / a.v) : ((tb == T(1)) ? T(1) : T(0));
#else
        double dad = (a.v != T(0)) ? ((double)tb * (double)v / (double)a.v) : ((tb == T(1)) ? 1.0 : 0.0);
        da = static_cast<T>(dad);
#endif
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

// fmax / fmaxf / fmin / fminf: the value is the forward's own call on the primal values (see the
// tangent forms above: a saturating clamp gives a NaN the forward's value); the result is linked
// to the operand IEEE picks, with no new tape node.
template <typename T>
__device__ __forceinline__ RevVar<T> fmax(const RevVar<T>& a, const RevVar<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v > a.v));
    return take_a ? RevVar<T>(p_fmax(a.v, b.v), a.idx, a.tape) : RevVar<T>(p_fmax(a.v, b.v), b.idx, b.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmax(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    const bool take_a = !p_isnan(a.v) && (p_isnan(tb) || !(tb > a.v));
    return take_a ? RevVar<T>(p_fmax(a.v, tb), a.idx, a.tape) : RevVar<T>(p_fmax(a.v, tb));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmax(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    const bool take_b = !p_isnan(b.v) && (p_isnan(ta) || b.v > ta);
    return take_b ? RevVar<T>(p_fmax(ta, b.v), b.idx, b.tape) : RevVar<T>(p_fmax(ta, b.v));
}
template <typename T> __device__ __forceinline__ RevVar<T> fmaxf(const RevVar<T>& a, const RevVar<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaxf(const RevVar<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmaxf(U a, const RevVar<T>& b) { return fmax(a, b); }

template <typename T>
__device__ __forceinline__ RevVar<T> fmin(const RevVar<T>& a, const RevVar<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v < a.v));
    return take_a ? RevVar<T>(p_fmin(a.v, b.v), a.idx, a.tape) : RevVar<T>(p_fmin(a.v, b.v), b.idx, b.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmin(const RevVar<T>& a, U b) {
    T tb = static_cast<T>(b);
    const bool take_a = !p_isnan(a.v) && (p_isnan(tb) || !(tb < a.v));
    return take_a ? RevVar<T>(p_fmin(a.v, tb), a.idx, a.tape) : RevVar<T>(p_fmin(a.v, tb));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmin(U a, const RevVar<T>& b) {
    T ta = static_cast<T>(a);
    const bool take_b = !p_isnan(b.v) && (p_isnan(ta) || b.v < ta);
    return take_b ? RevVar<T>(p_fmin(ta, b.v), b.idx, b.tape) : RevVar<T>(p_fmin(ta, b.v));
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

// fma / fmaf (primal via p_fma, reverse chain rule)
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

// Extra smooth / piecewise-smooth math for RevVar<T>
template <typename T> __device__ __forceinline__ RevVar<T> exp10(const RevVar<T>& x) { T v = p_exp10(x.v); return rev_unary(x, v, v * c_ln10<T>()); }
template <typename T> __device__ __forceinline__ RevVar<T> exp10f(const RevVar<T>& x) { return exp10(x); }
template <typename T> __device__ __forceinline__ RevVar<T> asinh(const RevVar<T>& x) { return rev_unary(x, p_asinh(x.v), T(1) / p_sqrt(x.v * x.v + T(1))); }
template <typename T> __device__ __forceinline__ RevVar<T> asinhf(const RevVar<T>& x) { return asinh(x); }
template <typename T> __device__ __forceinline__ RevVar<T> acosh(const RevVar<T>& x) { T q = x.v * x.v - T(1); return rev_unary(x, p_acosh(x.v), (q > T(0)) ? (T(1) / p_sqrt(q)) : T(0)); }
template <typename T> __device__ __forceinline__ RevVar<T> acoshf(const RevVar<T>& x) { return acosh(x); }
template <typename T> __device__ __forceinline__ RevVar<T> atanh(const RevVar<T>& x) { T q = T(1) - x.v * x.v; return rev_unary(x, p_atanh(x.v), (q > T(0)) ? (T(1) / q) : T(0)); }
template <typename T> __device__ __forceinline__ RevVar<T> atanhf(const RevVar<T>& x) { return atanh(x); }
template <typename T> __device__ __forceinline__ RevVar<T> tgamma(const RevVar<T>& x) { T v = p_tgamma(x.v); return rev_unary(x, v, v * p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevVar<T> tgammaf(const RevVar<T>& x) { return tgamma(x); }
template <typename T> __device__ __forceinline__ RevVar<T> lgamma(const RevVar<T>& x) { return rev_unary(x, p_lgamma(x.v), p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevVar<T> lgammaf(const RevVar<T>& x) { return lgamma(x); }
template <typename T> __device__ __forceinline__ RevVar<T> rint(const RevVar<T>& x) { return RevVar<T>(p_rint(x.v)); }
template <typename T> __device__ __forceinline__ RevVar<T> rintf(const RevVar<T>& x) { return rint(x); }
template <typename T> __device__ __forceinline__ RevVar<T> nearbyint(const RevVar<T>& x) { return RevVar<T>(p_nearbyint(x.v)); }
template <typename T> __device__ __forceinline__ RevVar<T> nearbyintf(const RevVar<T>& x) { return nearbyint(x); }
template <typename T> __device__ __forceinline__ long lround(const RevVar<T>& x) { if constexpr (sizeof(T) == 4) return ::lroundf((float)x.v); else return ::lround((double)x.v); }
template <typename T> __device__ __forceinline__ long lroundf(const RevVar<T>& x) { return ::lroundf((float)x.v); }
template <typename T> __device__ __forceinline__ long long llround(const RevVar<T>& x) { if constexpr (sizeof(T) == 4) return ::llroundf((float)x.v); else return ::llround((double)x.v); }
template <typename T> __device__ __forceinline__ long long llroundf(const RevVar<T>& x) { return ::llroundf((float)x.v); }
template <typename T> __device__ __forceinline__ long lrint(const RevVar<T>& x) { if constexpr (sizeof(T) == 4) return ::lrintf((float)x.v); else return ::lrint((double)x.v); }
template <typename T> __device__ __forceinline__ long lrintf(const RevVar<T>& x) { return ::lrintf((float)x.v); }
template <typename T> __device__ __forceinline__ long long llrint(const RevVar<T>& x) { if constexpr (sizeof(T) == 4) return ::llrintf((float)x.v); else return ::llrint((double)x.v); }
template <typename T> __device__ __forceinline__ long long llrintf(const RevVar<T>& x) { return ::llrintf((float)x.v); }

// fmod / fmodf & remainder / remainderf
template <typename T> __device__ __forceinline__ RevVar<T> fmod(const RevVar<T>& a, const RevVar<T>& b) {
    T q = p_trunc(a.v / b.v);
    return rev_binary(a, b, p_fmod(a.v, b.v), T(1), -q);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmod(const RevVar<T>& a, U b) { return rev_unary(a, p_fmod(a.v, static_cast<T>(b)), T(1)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmod(U a, const RevVar<T>& b) { T ta = static_cast<T>(a); T q = p_trunc(ta / b.v); return rev_unary(b, p_fmod(ta, b.v), -q); }
template <typename T> __device__ __forceinline__ RevVar<T> fmodf(const RevVar<T>& a, const RevVar<T>& b) { return fmod(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmodf(const RevVar<T>& a, U b) { return fmod(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> fmodf(U a, const RevVar<T>& b) { return fmod(a, b); }

template <typename T> __device__ __forceinline__ RevVar<T> remainder(const RevVar<T>& a, const RevVar<T>& b) {
    T q = p_rint(a.v / b.v);
    return rev_binary(a, b, p_remainder(a.v, b.v), T(1), -q);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> remainder(const RevVar<T>& a, U b) { return rev_unary(a, p_remainder(a.v, static_cast<T>(b)), T(1)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> remainder(U a, const RevVar<T>& b) { T ta = static_cast<T>(a); T q = p_rint(ta / b.v); return rev_unary(b, p_remainder(ta, b.v), -q); }
template <typename T> __device__ __forceinline__ RevVar<T> remainderf(const RevVar<T>& a, const RevVar<T>& b) { return remainder(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> remainderf(const RevVar<T>& a, U b) { return remainder(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> remainderf(U a, const RevVar<T>& b) { return remainder(a, b); }

// sincos / sincosf, ldexp / scalbn, frexp, modf
template <typename T> __device__ __forceinline__ void sincos(const RevVar<T>& x, RevVar<T>* s, RevVar<T>* c) {
    T sv = p_sin(x.v), cv = p_cos(x.v);
    if (s) *s = rev_unary(x, sv, cv);
    if (c) *c = rev_unary(x, cv, -sv);
}
template <typename T> __device__ __forceinline__ void sincosf(const RevVar<T>& x, RevVar<T>* s, RevVar<T>* c) { sincos(x, s, c); }
template <typename T> __device__ __forceinline__ RevVar<T> ldexp(const RevVar<T>& x, int n) { T sc = p_ldexp(T(1), n); return rev_unary(x, p_ldexp(x.v, n), sc); }
template <typename T> __device__ __forceinline__ RevVar<T> ldexpf(const RevVar<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __forceinline__ RevVar<T> scalbn(const RevVar<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __forceinline__ RevVar<T> scalbnf(const RevVar<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __forceinline__ RevVar<T> scalbln(const RevVar<T>& x, long n) { return ldexp(x, (int)n); }
template <typename T> __device__ __forceinline__ RevVar<T> scalblnf(const RevVar<T>& x, long n) { return ldexp(x, (int)n); }
template <typename T> __device__ __forceinline__ RevVar<T> frexp(const RevVar<T>& x, int* e) { int ev = 0; T m = p_frexp(x.v, &ev); if (e) *e = ev; return rev_unary(x, m, p_ldexp(T(1), -ev)); }
template <typename T> __device__ __forceinline__ RevVar<T> frexpf(const RevVar<T>& x, int* e) { return frexp(x, e); }
template <typename T> __device__ __forceinline__ RevVar<T> modf(const RevVar<T>& x, RevVar<T>* ip) { T iv = p_trunc(x.v); if (ip) *ip = RevVar<T>(iv); return rev_unary(x, x.v - iv, T(1)); }
template <typename T> __device__ __forceinline__ RevVar<T> modff(const RevVar<T>& x, RevVar<T>* ip) { return modf(x, ip); }

// IEEE-RN intrinsics for RevVar<T>
#define AD_REV_RN_BIN(FNAME, PFN, WBODY) template <typename T> __device__ __forceinline__ RevVar<T> FNAME(const RevVar<T>& a, const RevVar<T>& b) { T v = PFN(a.v, b.v); WBODY } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> FNAME(const RevVar<T>& a, U b) { return FNAME(a, RevVar<T>(b)); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> FNAME(U a, const RevVar<T>& b) { return FNAME(RevVar<T>(a), b); }

AD_REV_RN_BIN(__fadd_rn, p_add_rn, { return rev_binary(a, b, v, T(1), T(1)); })
AD_REV_RN_BIN(__dadd_rn, p_add_rn, { return rev_binary(a, b, v, T(1), T(1)); })
AD_REV_RN_BIN(__fsub_rn, p_sub_rn, { return rev_binary(a, b, v, T(1), T(-1)); })
AD_REV_RN_BIN(__dsub_rn, p_sub_rn, { return rev_binary(a, b, v, T(1), T(-1)); })
AD_REV_RN_BIN(__fmul_rn, p_mul_rn, { return rev_binary(a, b, v, b.v, a.v); })
AD_REV_RN_BIN(__dmul_rn, p_mul_rn, { return rev_binary(a, b, v, b.v, a.v); })
AD_REV_RN_BIN(__fdiv_rn, p_div_rn, { T inv_b = T(1) / b.v; return rev_binary(a, b, v, inv_b, -v * inv_b); })
AD_REV_RN_BIN(__ddiv_rn, p_div_rn, { T inv_b = T(1) / b.v; return rev_binary(a, b, v, inv_b, -v * inv_b); })
#undef AD_REV_RN_BIN

template <typename T> __device__ __forceinline__ RevVar<T> __expf(const RevVar<T>& x) {
    T v = (sizeof(T) == 4) ? static_cast<T>(::__expf(static_cast<float>(x.v))) : p_exp(x.v);
    return rev_unary(x, v, v);
}
template <typename T> __device__ __forceinline__ RevVar<T> __powf(const RevVar<T>& a, const RevVar<T>& b) {
    T v = (sizeof(T) == 4) ? static_cast<T>(::__powf(static_cast<float>(a.v), static_cast<float>(b.v))) : p_pow(a.v, b.v);
    T da = T(0);
    if (a.idx != AD_NONE && b.v != T(0)) {
#ifdef AD_PURE_FP32
        da = (a.v != T(0)) ? (b.v * v / a.v) : ((b.v == T(1)) ? T(1) : T(0));
#else
        double dad = (a.v != T(0)) ? ((double)b.v * (double)v / (double)a.v) : ((b.v == T(1)) ? 1.0 : 0.0);
        da = static_cast<T>(dad);
#endif
    }
    T db = T(0);
    if (b.idx != AD_NONE && a.v > T(0) && v != T(0)) {
#ifdef AD_PURE_FP32
        db = v * p_log(a.v);
#else
        db = static_cast<T>((double)v * p_log((double)a.v));
#endif
    }
    return rev_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> __powf(const RevVar<T>& a, U b) { return __powf(a, RevVar<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> __powf(U a, const RevVar<T>& b) { return __powf(RevVar<T>(a), b); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rz(const RevVar<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_ru(const RevVar<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rd(const RevVar<T>& x) { return x; }

template <typename T> __device__ __forceinline__ RevVar<T> __fmaf_rn(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(const RevVar<T>& a, const RevVar<T>& b, U c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(const RevVar<T>& a, U b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(U a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(const RevVar<T>& a, U b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(U a, const RevVar<T>& b, V c) { return fma(a, b, c); }
template <typename T, typename U, typename V, typename = typename enable_if<is_arith<U>::value && is_arith<V>::value>::type> __device__ __forceinline__ RevVar<T> __fmaf_rn(U a, V b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T> __device__ __forceinline__ RevVar<T> __fma_rn(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fma_rn(const RevVar<T>& a, const RevVar<T>& b, U c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fma_rn(const RevVar<T>& a, U b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fma_rn(U a, const RevVar<T>& b, const RevVar<T>& c) { return fma(a, b, c); }
template <typename T> __device__ __forceinline__ RevVar<T> __fsqrt_rn(const RevVar<T>& x) { return sqrt(x); }
template <typename T> __device__ __forceinline__ RevVar<T> __dsqrt_rn(const RevVar<T>& x) { return sqrt(x); }
template <typename T> __device__ __forceinline__ RevVar<T> __frcp_rn(const RevVar<T>& x) { return RevVar<T>(T(1)) / x; }
template <typename T> __device__ __forceinline__ RevVar<T> __frsqrt_rn(const RevVar<T>& x) { return rsqrt(x); }

template <typename T> __device__ __forceinline__ int __float2int_rn(const RevVar<T>& x) { return ::__float2int_rn((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_rz(const RevVar<T>& x) { return ::__float2int_rz((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_ru(const RevVar<T>& x) { return ::__float2int_ru((float)x.v); }
template <typename T> __device__ __forceinline__ int __float2int_rd(const RevVar<T>& x) { return ::__float2int_rd((float)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rn(const RevVar<T>& x) { return ::__double2int_rn((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rz(const RevVar<T>& x) { return ::__double2int_rz((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_ru(const RevVar<T>& x) { return ::__double2int_ru((double)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rd(const RevVar<T>& x) { return ::__double2int_rd((double)x.v); }
template <typename T> __device__ __forceinline__ long long __float2ll_rn(const RevVar<T>& x) { return ::__float2ll_rn((float)x.v); }
template <typename T> __device__ __forceinline__ long long __float2ll_rz(const RevVar<T>& x) { return ::__float2ll_rz((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int __float2uint_rn(const RevVar<T>& x) { return ::__float2uint_rn((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int __float2uint_rz(const RevVar<T>& x) { return ::__float2uint_rz((float)x.v); }

// Bit-level intrinsic helper (used by sfclay.cu sf_f2d, etc.)
__device__ __forceinline__ unsigned int ad_float_as_uint(float x)  { return __float_as_uint(x); }
__device__ __forceinline__ unsigned int ad_float_as_uint(double x) { return __float_as_uint((float)x); }
template <typename T> __device__ __forceinline__ unsigned int ad_float_as_uint(const Dual<T>& x)   { return __float_as_uint((float)x.v); }
template <typename T> __device__ __forceinline__ unsigned int ad_float_as_uint(const RevVar<T>& x) { return __float_as_uint((float)x.v); }
__device__ __forceinline__ int ad_float_as_int(float x)  { return __float_as_int(x); }
__device__ __forceinline__ int ad_float_as_int(double x) { return __float_as_int((float)x); }
template <typename T> __device__ __forceinline__ int ad_float_as_int(const Dual<T>& x)   { return __float_as_int((float)x.v); }
template <typename T> __device__ __forceinline__ int ad_float_as_int(const RevVar<T>& x) { return __float_as_int((float)x.v); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> __double2float_rn(const Dual<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rn(const RevVar<T>& x) { return x; }
template <typename T> __device__ __host__ __forceinline__ Dual<T> max(const Dual<T>& a, const Dual<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> max(const Dual<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> max(U a, const Dual<T>& b) { return fmax(a, b); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> min(const Dual<T>& a, const Dual<T>& b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> min(const Dual<T>& a, U b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ Dual<T> min(U a, const Dual<T>& b) { return fmin(a, b); }
template <typename T> __device__ __forceinline__ RevVar<T> max(const RevVar<T>& a, const RevVar<T>& b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> max(const RevVar<T>& a, U b) { return fmax(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> max(U a, const RevVar<T>& b) { return fmax(a, b); }
template <typename T> __device__ __forceinline__ RevVar<T> min(const RevVar<T>& a, const RevVar<T>& b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> min(const RevVar<T>& a, U b) { return fmin(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> min(U a, const RevVar<T>& b) { return fmin(a, b); }

// ===========================================================================
// PART 3: POINTER VIEW WRAPPERS FOR ACTIVE KERNEL ARGUMENTS & DEVICE HELPERS
// ===========================================================================

// Helper: generate full arithmetic, comparison, math, and RN-intrinsic forwarding
// for proxy reference types (DualInOutRef, RevInOutRef, SharedVar) so they work
// seamlessly everywhere an active Dual<T> / RevVar<T> value is expected.
#define AD_DEFINE_REF_OPS(RefT, ValT) template <typename T> __device__ __host__ __forceinline__ ValT<T> operator+(const RefT<T>& a) { return ValT<T>(a); } template <typename T> __device__ __host__ __forceinline__ ValT<T> operator-(const RefT<T>& a) { return -ValT<T>(a); } template <typename T> __device__ __host__ __forceinline__ T ad_val(const RefT<T>& a) { return ad_val(ValT<T>(a)); } template <typename T> __device__ __forceinline__ unsigned int ad_float_as_uint(const RefT<T>& a) { return ad_float_as_uint(ValT<T>(a)); } \
template <typename T> __device__ __forceinline__ int ad_float_as_int(const RefT<T>& a) { return ad_float_as_int(ValT<T>(a)); } \
template <typename T> __device__ __forceinline__ ValT<T> __double2float_rn(const RefT<T>& a) { return ValT<T>(a); } template <typename T> __device__ __forceinline__ ValT<T> __double2float_rz(const RefT<T>& a) { return ValT<T>(a); } template <typename T> __device__ __forceinline__ ValT<T> __double2float_ru(const RefT<T>& a) { return ValT<T>(a); } template <typename T> __device__ __forceinline__ ValT<T> __double2float_rd(const RefT<T>& a) { return ValT<T>(a); } template <typename T> __device__ __forceinline__ ValT<T> __expf(const RefT<T>& a) { return __expf(ValT<T>(a)); } template <typename T> __device__ __host__ __forceinline__ bool isnan(const RefT<T>& a) { return isnan(ValT<T>(a)); } template <typename T> __device__ __host__ __forceinline__ bool isfinite(const RefT<T>& a) { return isfinite(ValT<T>(a)); } template <typename T> __device__ __host__ __forceinline__ bool isinf(const RefT<T>& a) { return isinf(ValT<T>(a)); } template <typename T> __device__ __host__ __forceinline__ bool signbit(const RefT<T>& a) { return signbit(ValT<T>(a)); }

#define AD_DEFINE_REF_BINOP(RefT, ValT, OP) template <typename T> __device__ __host__ __forceinline__ ValT<T> operator OP(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) OP ValT<T>(b); } template <typename T> __device__ __host__ __forceinline__ ValT<T> operator OP(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) OP b; } template <typename T> __device__ __host__ __forceinline__ ValT<T> operator OP(const ValT<T>& a, const RefT<T>& b) { return a OP ValT<T>(b); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ ValT<T> operator OP(const RefT<T>& a, U b) { return ValT<T>(a) OP b; } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ ValT<T> operator OP(U a, const RefT<T>& b) { return a OP ValT<T>(b); }

#define AD_DEFINE_REF_CMP(RefT, ValT, OP) template <typename T> __device__ __host__ __forceinline__ bool operator OP(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) OP ValT<T>(b); } template <typename T> __device__ __host__ __forceinline__ bool operator OP(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) OP b; } template <typename T> __device__ __host__ __forceinline__ bool operator OP(const ValT<T>& a, const RefT<T>& b) { return a OP ValT<T>(b); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ bool operator OP(const RefT<T>& a, U b) { return ValT<T>(a) OP b; } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ bool operator OP(U a, const RefT<T>& b) { return a OP ValT<T>(b); }

#define AD_DEFINE_REF_UNARY_FN(RefT, ValT, FN) template <typename T> __device__ __host__ __forceinline__ ValT<T> FN(const RefT<T>& x) { return FN(ValT<T>(x)); }

#define AD_DEFINE_REF_BIN_FN(RefT, ValT, FN) template <typename T> __device__ __host__ __forceinline__ ValT<T> FN(const RefT<T>& a, const RefT<T>& b) { return FN(ValT<T>(a), ValT<T>(b)); } template <typename T> __device__ __host__ __forceinline__ ValT<T> FN(const RefT<T>& a, const ValT<T>& b) { return FN(ValT<T>(a), b); } template <typename T> __device__ __host__ __forceinline__ ValT<T> FN(const ValT<T>& a, const RefT<T>& b) { return FN(a, ValT<T>(b)); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ ValT<T> FN(const RefT<T>& a, U b) { return FN(ValT<T>(a), b); } template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __host__ __forceinline__ ValT<T> FN(U a, const RefT<T>& b) { return FN(a, ValT<T>(b)); }

#define AD_DEFINE_REF_SUITE(RefT, ValT) AD_DEFINE_REF_OPS(RefT, ValT) AD_DEFINE_REF_BINOP(RefT, ValT, +) AD_DEFINE_REF_BINOP(RefT, ValT, -) AD_DEFINE_REF_BINOP(RefT, ValT, *) AD_DEFINE_REF_BINOP(RefT, ValT, /) AD_DEFINE_REF_CMP(RefT, ValT, <) AD_DEFINE_REF_CMP(RefT, ValT, <=) AD_DEFINE_REF_CMP(RefT, ValT, >) AD_DEFINE_REF_CMP(RefT, ValT, >=) AD_DEFINE_REF_CMP(RefT, ValT, ==) AD_DEFINE_REF_CMP(RefT, ValT, !=) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sqrt) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sqrtf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, rsqrt) AD_DEFINE_REF_UNARY_FN(RefT, ValT, rsqrtf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, cbrt) AD_DEFINE_REF_UNARY_FN(RefT, ValT, cbrtf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, exp) AD_DEFINE_REF_UNARY_FN(RefT, ValT, expf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, exp2) AD_DEFINE_REF_UNARY_FN(RefT, ValT, exp2f) AD_DEFINE_REF_UNARY_FN(RefT, ValT, expm1) AD_DEFINE_REF_UNARY_FN(RefT, ValT, expm1f) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log) AD_DEFINE_REF_UNARY_FN(RefT, ValT, logf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log10) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log10f) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log2) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log2f) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log1p) AD_DEFINE_REF_UNARY_FN(RefT, ValT, log1pf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sin) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sinf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, cos) AD_DEFINE_REF_UNARY_FN(RefT, ValT, cosf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, tan) AD_DEFINE_REF_UNARY_FN(RefT, ValT, tanf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, asin) AD_DEFINE_REF_UNARY_FN(RefT, ValT, asinf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, acos) AD_DEFINE_REF_UNARY_FN(RefT, ValT, acosf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, atan) AD_DEFINE_REF_UNARY_FN(RefT, ValT, atanf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sinh) AD_DEFINE_REF_UNARY_FN(RefT, ValT, sinhf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, cosh) AD_DEFINE_REF_UNARY_FN(RefT, ValT, coshf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, tanh) AD_DEFINE_REF_UNARY_FN(RefT, ValT, tanhf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, erf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, erff) AD_DEFINE_REF_UNARY_FN(RefT, ValT, erfc) AD_DEFINE_REF_UNARY_FN(RefT, ValT, erfcf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, fabs) AD_DEFINE_REF_UNARY_FN(RefT, ValT, fabsf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, abs) AD_DEFINE_REF_UNARY_FN(RefT, ValT, floor) AD_DEFINE_REF_UNARY_FN(RefT, ValT, floorf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, ceil) AD_DEFINE_REF_UNARY_FN(RefT, ValT, ceilf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, trunc) AD_DEFINE_REF_UNARY_FN(RefT, ValT, truncf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, round) AD_DEFINE_REF_UNARY_FN(RefT, ValT, roundf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, rint) AD_DEFINE_REF_UNARY_FN(RefT, ValT, rintf) AD_DEFINE_REF_UNARY_FN(RefT, ValT, __fsqrt_rn) AD_DEFINE_REF_UNARY_FN(RefT, ValT, __dsqrt_rn) AD_DEFINE_REF_UNARY_FN(RefT, ValT, __frcp_rn) AD_DEFINE_REF_UNARY_FN(RefT, ValT, __frsqrt_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, fmax) AD_DEFINE_REF_BIN_FN(RefT, ValT, fmaxf) \
AD_DEFINE_REF_BIN_FN(RefT, ValT, max) AD_DEFINE_REF_BIN_FN(RefT, ValT, min) AD_DEFINE_REF_BIN_FN(RefT, ValT, fmin) AD_DEFINE_REF_BIN_FN(RefT, ValT, fminf) AD_DEFINE_REF_BIN_FN(RefT, ValT, pow) AD_DEFINE_REF_BIN_FN(RefT, ValT, powf) AD_DEFINE_REF_BIN_FN(RefT, ValT, atan2) AD_DEFINE_REF_BIN_FN(RefT, ValT, atan2f) AD_DEFINE_REF_BIN_FN(RefT, ValT, copysign) AD_DEFINE_REF_BIN_FN(RefT, ValT, copysignf) AD_DEFINE_REF_BIN_FN(RefT, ValT, hypot) AD_DEFINE_REF_BIN_FN(RefT, ValT, hypotf) AD_DEFINE_REF_BIN_FN(RefT, ValT, fmod) AD_DEFINE_REF_BIN_FN(RefT, ValT, fmodf) AD_DEFINE_REF_BIN_FN(RefT, ValT, remainder) AD_DEFINE_REF_BIN_FN(RefT, ValT, remainderf) AD_DEFINE_REF_BIN_FN(RefT, ValT, __fadd_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __dadd_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __fsub_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __dsub_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __fmul_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __dmul_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __fdiv_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __ddiv_rn) AD_DEFINE_REF_BIN_FN(RefT, ValT, __powf)

// --- Dual (TL) Pointer Views ---
template <typename T>
struct DualInOutPtr;
template <typename T>
struct DualMutPtr;

template <typename T>
struct DualInPtr {
    const T* v;
    const T* d;
    const Dual<T>* raw;
    const float* vf;
    const T* vout;
    const T* dout;
    __device__ __host__ __forceinline__ DualInPtr() : v(nullptr), d(nullptr), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __host__ __forceinline__ DualInPtr(decltype(nullptr)) : v(nullptr), d(nullptr), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __host__ __forceinline__ DualInPtr(const T* v_, const T* d_) : v(v_), d(d_), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __host__ __forceinline__ DualInPtr(const T* v_, const T* d_, const Dual<T>* r_, const float* vf_ = nullptr, const T* vout_ = nullptr, const T* dout_ = nullptr) : v(v_), d(d_), raw(r_), vf(vf_), vout(vout_), dout(dout_) {}
    __device__ __host__ __forceinline__ DualInPtr(const DualInOutPtr<T>& o);
    __device__ __host__ __forceinline__ DualInPtr(const DualMutPtr<T>& o);
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, Dual<T>>::value>::type>
    __device__ __host__ __forceinline__ DualInPtr(const _Q* r_) : v(nullptr), d(nullptr), raw(r_), vf(nullptr), vout(nullptr), dout(nullptr) {}
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, T>::value>::type, int = 0>
    __device__ __host__ __forceinline__ DualInPtr(const _Q* p_) : v(p_), d(nullptr), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, float>::value && (sizeof(T) == 8)>::type, long = 0>
    __device__ __host__ __forceinline__ DualInPtr(const _Q* pf_) : v(nullptr), d(nullptr), raw(nullptr), vf(pf_), vout(nullptr), dout(nullptr) {}
    // Returns const Dual<T> so writing to an input view is a hard compile error
    __device__ __host__ __forceinline__ const Dual<T> operator[](size_t i) const {
        if (raw) return raw[i];
        if (vf) return Dual<T>(static_cast<T>(vf[i]), T(0));
        if (vout) return Dual<T>(vout[i], dout ? dout[i] : (d ? d[i] : T(0)));
        return Dual<T>(v[i], d ? d[i] : T(0));
    }
    __device__ __host__ __forceinline__ const Dual<T> operator*() const { return (*this)[0]; }
    __device__ __host__ __forceinline__ DualInPtr operator+(ptrdiff_t off) const {
        return DualInPtr{v ? (v + off) : nullptr, d ? (d + off) : nullptr, raw ? (raw + off) : nullptr, vf ? (vf + off) : nullptr, vout ? (vout + off) : nullptr, dout ? (dout + off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualInPtr operator-(ptrdiff_t off) const {
        return DualInPtr{v ? (v - off) : nullptr, d ? (d - off) : nullptr, raw ? (raw - off) : nullptr, vf ? (vf - off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualInPtr& operator+=(ptrdiff_t off) { if (v) v += off; if (d) d += off; if (raw) raw += off; if (vf) vf += off; return *this; }
    __device__ __host__ __forceinline__ DualInPtr& operator-=(ptrdiff_t off) { if (v) v -= off; if (d) d -= off; if (raw) raw -= off; if (vf) vf -= off; return *this; }
    __device__ __host__ __forceinline__ explicit operator bool() const { return v != nullptr || raw != nullptr || vf != nullptr; }
    __device__ __host__ __forceinline__ bool operator==(decltype(nullptr)) const { return v == nullptr && raw == nullptr && vf == nullptr; }
    __device__ __host__ __forceinline__ bool operator!=(decltype(nullptr)) const { return v != nullptr || raw != nullptr || vf != nullptr; }
};

template <typename T>
struct DualOutRef {
    T* v;
    T* d;
    __device__ __host__ __forceinline__ operator Dual<T>() const {
        return Dual<T>(v ? *v : T(0), d ? *d : T(0));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type>
    __device__ __host__ __forceinline__ operator Dual<U>() const {
        return Dual<U>(static_cast<U>(v ? *v : T(0)), static_cast<U>(d ? *d : T(0)));
    }
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (v) *v = x.v;
        if (d) *d = x.d;
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<U>& x) const {
        return (*this = Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) + Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) - Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) * Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) / Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    __device__ __host__ __forceinline__ Dual<T> operator=(const DualOutRef& x) {
        return (*this = Dual<T>(x));
    }
    __device__ __host__ __forceinline__ Dual<T> operator=(const DualOutRef& x) const {
        return (*this = Dual<T>(x));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(U s) const {
        Dual<T> x(s);
        if (v) *v = x.v;
        if (d) *d = T(0);
        return x;
    }
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) + x)); }
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) - x)); }
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) * x)); }
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) / x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(U s) const { return (*this = (Dual<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(U s) const { return (*this = (Dual<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(U s) const { return (*this = (Dual<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(U s) const { return (*this = (Dual<T>(*this) / s)); }
};

template <typename T>
struct DualOutPtr {
    T* v;
    T* d;
    __device__ __host__ __forceinline__ DualOutPtr() : v(nullptr), d(nullptr) {}
    __device__ __host__ __forceinline__ DualOutPtr(decltype(nullptr)) : v(nullptr), d(nullptr) {}
    __device__ __host__ __forceinline__ DualOutPtr(T* v_, T* d_) : v(v_), d(d_) {}
    __device__ __host__ __forceinline__ DualOutRef<T> operator[](size_t i) const {
        return DualOutRef<T>{v ? (v + i) : nullptr, d ? (d + i) : nullptr};
    }
    __device__ __host__ __forceinline__ DualOutRef<T> operator*() const { return (*this)[0]; }
    __device__ __host__ __forceinline__ DualOutPtr operator+(ptrdiff_t off) const {
        return DualOutPtr{v ? (v + off) : nullptr, d ? (d + off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualOutPtr operator-(ptrdiff_t off) const {
        return DualOutPtr{v ? (v - off) : nullptr, d ? (d - off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualOutPtr& operator+=(ptrdiff_t off) { if (v) v += off; if (d) d += off; return *this; }
    __device__ __host__ __forceinline__ DualOutPtr& operator-=(ptrdiff_t off) { if (v) v -= off; if (d) d -= off; return *this; }
    __device__ __host__ __forceinline__ explicit operator bool() const { return v != nullptr; }
    __device__ __host__ __forceinline__ bool operator==(decltype(nullptr)) const { return v == nullptr; }
    __device__ __host__ __forceinline__ bool operator!=(decltype(nullptr)) const { return v != nullptr; }
};

template <typename T>
struct DualInOutRef {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    // Reads the word as it is now (vout/dout), as the in-place forward kernel
    // does: a read after this thread's own write sees that write, NaN or not.
    // The launcher starts vout from vin and dout from din, so a word not yet
    // written reads its input value and input tangent.
    __device__ __host__ __forceinline__ operator Dual<T>() const {
        return Dual<T>(vout ? *vout : *vin, dout ? *dout : (din ? *din : T(0)));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type>
    __device__ __host__ __forceinline__ operator Dual<U>() const {
        Dual<T> x = Dual<T>(*this);   // the word as it is now (the 3.0.7 in-out read; a stored NaN is a value)
        return Dual<U>(static_cast<U>(x.v), static_cast<U>(x.d));
    }
    __device__ __host__ __forceinline__ explicit operator int() const { return static_cast<int>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator long long() const { return static_cast<long long>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator bool() const { return Dual<T>(*this).v != T(0); }
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (vout) *vout = x.v;
        if (dout) *dout = x.d;
        return x;
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<U>& x) const {
        return (*this = Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) + Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) - Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) * Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) / Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    __device__ __host__ __forceinline__ Dual<T> operator=(const DualInOutRef& x) {
        return (*this = Dual<T>(x));
    }
    __device__ __host__ __forceinline__ Dual<T> operator=(const DualInOutRef& x) const {
        return (*this = Dual<T>(x));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(U s) const {
        Dual<T> x(s);
        if (vout) *vout = x.v;
        if (dout) *dout = T(0);
        return x;
    }
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) + x)); }
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) - x)); }
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) * x)); }
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) / x)); }
    __device__ __host__ __forceinline__ Dual<T> operator+=(const DualInOutRef& x) const { return (*this = (Dual<T>(*this) + Dual<T>(x))); }
    __device__ __host__ __forceinline__ Dual<T> operator-=(const DualInOutRef& x) const { return (*this = (Dual<T>(*this) - Dual<T>(x))); }
    __device__ __host__ __forceinline__ Dual<T> operator*=(const DualInOutRef& x) const { return (*this = (Dual<T>(*this) * Dual<T>(x))); }
    __device__ __host__ __forceinline__ Dual<T> operator/=(const DualInOutRef& x) const { return (*this = (Dual<T>(*this) / Dual<T>(x))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(U s) const { return (*this = (Dual<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(U s) const { return (*this = (Dual<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(U s) const { return (*this = (Dual<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(U s) const { return (*this = (Dual<T>(*this) / s)); }
};

AD_DEFINE_REF_SUITE(DualInOutRef, Dual)
AD_DEFINE_REF_SUITE(DualOutRef, Dual)

template <typename T>
struct DualInOutPtr {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    __device__ __host__ __forceinline__ DualInOutPtr() : vin(nullptr), din(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __host__ __forceinline__ DualInOutPtr(decltype(nullptr)) : vin(nullptr), din(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __host__ __forceinline__ DualInOutPtr(const T* vin_, const T* din_, T* vout_, T* dout_)
        : vin(vin_), din(din_), vout(vout_), dout(dout_) {}
    __device__ __host__ __forceinline__ DualInOutRef<T> operator[](size_t i) const {
        return DualInOutRef<T>{vin + i, din ? (din + i) : nullptr, vout ? (vout + i) : nullptr, dout ? (dout + i) : nullptr};
    }
    __device__ __host__ __forceinline__ DualInOutRef<T> operator*() const { return (*this)[0]; }
    __device__ __host__ __forceinline__ DualInOutPtr operator+(ptrdiff_t off) const {
        return DualInOutPtr{vin ? (vin + off) : nullptr, din ? (din + off) : nullptr, vout ? (vout + off) : nullptr, dout ? (dout + off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualInOutPtr operator-(ptrdiff_t off) const {
        return DualInOutPtr{vin ? (vin - off) : nullptr, din ? (din - off) : nullptr, vout ? (vout - off) : nullptr, dout ? (dout - off) : nullptr};
    }
    __device__ __host__ __forceinline__ DualInOutPtr& operator+=(ptrdiff_t off) { if (vin) vin += off; if (din) din += off; if (vout) vout += off; if (dout) dout += off; return *this; }
    __device__ __host__ __forceinline__ DualInOutPtr& operator-=(ptrdiff_t off) { if (vin) vin -= off; if (din) din -= off; if (vout) vout -= off; if (dout) dout -= off; return *this; }
    __device__ __host__ __forceinline__ explicit operator bool() const { return vin != nullptr; }
    __device__ __host__ __forceinline__ bool operator==(decltype(nullptr)) const { return vin == nullptr; }
    __device__ __host__ __forceinline__ bool operator!=(decltype(nullptr)) const { return vin != nullptr; }
};

// --- Reverse (AD) Pointer Views ---
template <typename T>
struct RevInOutPtr;
template <typename T>
struct RevMutPtr;

template <typename T>
struct RevInPtr {
    const T* v;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    const RevVar<T>* raw;
    const float* vf;
    const T* vout;
    const T* dout;
    __device__ __forceinline__ RevInPtr() : v(nullptr), tape(nullptr), arr_id(0u), base_off(0u), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __forceinline__ RevInPtr(decltype(nullptr)) : v(nullptr), tape(nullptr), arr_id(0u), base_off(0u), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __forceinline__ RevInPtr(const T* v_, RevTape<T>* tape_, uint32_t arr_id_, size_t base_off_)
        : v(v_), tape(tape_), arr_id(arr_id_), base_off(base_off_), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    __device__ __forceinline__ RevInPtr(const T* v_, RevTape<T>* tape_, uint32_t arr_id_, size_t base_off_, const RevVar<T>* r_, const float* vf_ = nullptr, const T* vout_ = nullptr, const T* dout_ = nullptr)
        : v(v_), tape(tape_), arr_id(arr_id_), base_off(base_off_), raw(r_), vf(vf_), vout(vout_), dout(dout_) {}
    __device__ __forceinline__ RevInPtr(const RevInOutPtr<T>& o);
    __device__ __forceinline__ RevInPtr(const RevMutPtr<T>& o);
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, RevVar<T>>::value>::type>
    __device__ __forceinline__ RevInPtr(const _Q* r_) : v(nullptr), tape(nullptr), arr_id(0u), base_off(0u), raw(r_), vf(nullptr), vout(nullptr), dout(nullptr) {}
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, T>::value>::type, int = 0>
    __device__ __forceinline__ RevInPtr(const _Q* p_) : v(p_), tape(nullptr), arr_id(0u), base_off(0u), raw(nullptr), vf(nullptr), vout(nullptr), dout(nullptr) {}
    template <typename _Q, typename = typename enable_if<ad_is_same<_Q, float>::value && (sizeof(T) == 8)>::type, long = 0>
    __device__ __forceinline__ RevInPtr(const _Q* pf_) : v(nullptr), tape(nullptr), arr_id(0u), base_off(0u), raw(nullptr), vf(pf_), vout(nullptr), dout(nullptr) {}
    // Returns const RevVar<T> so writing to an input view is a hard compile error
    __device__ __forceinline__ const RevVar<T> operator[](size_t i) const {
        if (raw) return raw[i];
        if (vf) return RevVar<T>(static_cast<T>(vf[i]));
        if (tape && dout) {
            uint32_t fidx = AD_NONE;
            if (tape->find_store(dout + i, &fidx)) {
                return RevVar<T>(vout ? vout[i] : v[i], fidx, (fidx != AD_NONE) ? tape : nullptr);
            }
            if (arr_id == 0xFFFFFFFFu) return RevVar<T>(v ? v[i] : T(0));
        }
        if (!tape) return RevVar<T>(v ? v[i] : T(0));
        return tape->input(arr_id, (uint64_t)(base_off + i), v[i]);
    }
    __device__ __forceinline__ const RevVar<T> operator*() const { return (*this)[0]; }
    __device__ __forceinline__ RevInPtr operator+(ptrdiff_t off) const {
        return RevInPtr{v ? (v + off) : nullptr, tape, arr_id, (size_t)((ptrdiff_t)base_off + off), raw ? (raw + off) : nullptr, vf ? (vf + off) : nullptr, vout ? (vout + off) : nullptr, dout ? (dout + off) : nullptr};
    }
    __device__ __forceinline__ RevInPtr operator-(ptrdiff_t off) const {
        return RevInPtr{v ? (v - off) : nullptr, tape, arr_id, (size_t)((ptrdiff_t)base_off - off), raw ? (raw - off) : nullptr, vf ? (vf - off) : nullptr};
    }
    __device__ __forceinline__ RevInPtr& operator+=(ptrdiff_t off) { if (v) v += off; base_off = (size_t)((ptrdiff_t)base_off + off); if (raw) raw += off; if (vf) vf += off; return *this; }
    __device__ __forceinline__ RevInPtr& operator-=(ptrdiff_t off) { if (v) v -= off; base_off = (size_t)((ptrdiff_t)base_off - off); if (raw) raw -= off; if (vf) vf -= off; return *this; }
    __device__ __forceinline__ explicit operator bool() const { return v != nullptr || raw != nullptr || vf != nullptr; }
    __device__ __forceinline__ bool operator==(decltype(nullptr)) const { return v == nullptr && raw == nullptr && vf == nullptr; }
    __device__ __forceinline__ bool operator!=(decltype(nullptr)) const { return v != nullptr || raw != nullptr || vf != nullptr; }
};

template <typename T>
struct RevOutRef {
    T* v;
    const T* dout;
    RevTape<T>* tape;
    __device__ __forceinline__ operator RevVar<T>() const {
        uint32_t fidx = AD_NONE;
        if (tape && dout && tape->find_store(dout, &fidx)) {
            return RevVar<T>(v ? *v : T(0), fidx, (fidx != AD_NONE) ? tape : nullptr);
        }
        return RevVar<T>(v ? *v : T(0));
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        if (v) *v = x.v;
        if (tape && dout) tape->record_store(x.idx, dout);
        return x;
    }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(const _W& x) const { return (*this = RevVar<T>(static_cast<T>(x.v), x.idx, x.tape)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(const _W& x) const { return (*this = (RevVar<T>(*this) + RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(const _W& x) const { return (*this = (RevVar<T>(*this) - RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(const _W& x) const { return (*this = (RevVar<T>(*this) * RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(const _W& x) const { return (*this = (RevVar<T>(*this) / RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    __device__ __forceinline__ RevVar<T> operator=(const RevOutRef& x) {
        return (*this = RevVar<T>(x));
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevOutRef& x) const {
        return (*this = RevVar<T>(x));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const {
        RevVar<T> x(s);
        if (v) *v = x.v;
        if (tape && dout) tape->record_store(AD_NONE, dout);
        return x;
    }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) / x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(U s) const { return (*this = (RevVar<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(U s) const { return (*this = (RevVar<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(U s) const { return (*this = (RevVar<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(U s) const { return (*this = (RevVar<T>(*this) / s)); }
};

template <typename T>
struct RevOutPtr {
    T* v;
    const T* dout;
    RevTape<T>* tape;
    __device__ __forceinline__ RevOutPtr() : v(nullptr), dout(nullptr), tape(nullptr) {}
    __device__ __forceinline__ RevOutPtr(decltype(nullptr)) : v(nullptr), dout(nullptr), tape(nullptr) {}
    __device__ __forceinline__ RevOutPtr(T* v_, const T* dout_, RevTape<T>* tape_) : v(v_), dout(dout_), tape(tape_) {}
    __device__ __forceinline__ RevOutRef<T> operator[](size_t i) const {
        return RevOutRef<T>{v ? (v + i) : nullptr, dout ? (dout + i) : nullptr, tape};
    }
    __device__ __forceinline__ RevOutRef<T> operator*() const { return (*this)[0]; }
    __device__ __forceinline__ RevOutPtr operator+(ptrdiff_t off) const {
        return RevOutPtr{v ? (v + off) : nullptr, dout ? (dout + off) : nullptr, tape};
    }
    __device__ __forceinline__ RevOutPtr operator-(ptrdiff_t off) const {
        return RevOutPtr{v ? (v - off) : nullptr, dout ? (dout - off) : nullptr, tape};
    }
    __device__ __forceinline__ RevOutPtr& operator+=(ptrdiff_t off) { if (v) v += off; if (dout) dout += off; return *this; }
    __device__ __forceinline__ RevOutPtr& operator-=(ptrdiff_t off) { if (v) v -= off; if (dout) dout -= off; return *this; }
    __device__ __forceinline__ explicit operator bool() const { return v != nullptr; }
    __device__ __forceinline__ bool operator==(decltype(nullptr)) const { return v == nullptr; }
    __device__ __forceinline__ bool operator!=(decltype(nullptr)) const { return v != nullptr; }
};

template <typename T>
struct RevInOutRef {
    const T* vin;
    T* vout;
    const T* dout;
    RevTape<T>* tape;
    uint32_t arr_id;
    uint64_t global_idx;
    // A slot this thread already wrote: return its live tape node and value
    __device__ __forceinline__ operator RevVar<T>() const {
        uint32_t fidx = AD_NONE;
        if (tape && dout && tape->find_store(dout, &fidx)) {
            return RevVar<T>(vout ? *vout : *vin, fidx, (fidx != AD_NONE) ? tape : nullptr);
        }
        return tape->input(arr_id, global_idx, *vin);
    }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator bool() const { return RevVar<T>(*this).v != T(0); }
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        if (vout) *vout = x.v;
        if (tape && dout) tape->record_store(x.idx, dout);
        return x;
    }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(const _W& x) const { return (*this = RevVar<T>(static_cast<T>(x.v), x.idx, x.tape)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(const _W& x) const { return (*this = (RevVar<T>(*this) + RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(const _W& x) const { return (*this = (RevVar<T>(*this) - RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(const _W& x) const { return (*this = (RevVar<T>(*this) * RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(const _W& x) const { return (*this = (RevVar<T>(*this) / RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    __device__ __forceinline__ RevVar<T> operator=(const RevInOutRef& x) {
        return (*this = RevVar<T>(x));
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevInOutRef& x) const {
        return (*this = RevVar<T>(x));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const {
        RevVar<T> x(s);
        if (vout) *vout = x.v;
        if (tape && dout) tape->record_store(AD_NONE, dout);
        return x;
    }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) / x)); }
    __device__ __forceinline__ RevVar<T> operator+=(const RevInOutRef& x) const { return (*this = (RevVar<T>(*this) + RevVar<T>(x))); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevInOutRef& x) const { return (*this = (RevVar<T>(*this) - RevVar<T>(x))); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevInOutRef& x) const { return (*this = (RevVar<T>(*this) * RevVar<T>(x))); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevInOutRef& x) const { return (*this = (RevVar<T>(*this) / RevVar<T>(x))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(U s) const { return (*this = (RevVar<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(U s) const { return (*this = (RevVar<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(U s) const { return (*this = (RevVar<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(U s) const { return (*this = (RevVar<T>(*this) / s)); }
};

AD_DEFINE_REF_SUITE(RevInOutRef, RevVar)
AD_DEFINE_REF_SUITE(RevOutRef, RevVar)

template <typename T>
struct RevInOutPtr {
    const T* vin;
    T* vout;
    const T* dout;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    __device__ __forceinline__ RevInOutPtr() : vin(nullptr), vout(nullptr), dout(nullptr), tape(nullptr), arr_id(0u), base_off(0u) {}
    __device__ __forceinline__ RevInOutPtr(decltype(nullptr)) : vin(nullptr), vout(nullptr), dout(nullptr), tape(nullptr), arr_id(0u), base_off(0u) {}
    __device__ __forceinline__ RevInOutPtr(const T* vin_, T* vout_, const T* dout_, RevTape<T>* tape_, uint32_t arr_id_, size_t base_off_)
        : vin(vin_), vout(vout_), dout(dout_), tape(tape_), arr_id(arr_id_), base_off(base_off_) {}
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
    __device__ __forceinline__ RevInOutRef<T> operator*() const { return (*this)[0]; }
    __device__ __forceinline__ RevInOutPtr operator+(ptrdiff_t off) const {
        return RevInOutPtr{
            vin ? (vin + off) : nullptr,
            vout ? (vout + off) : nullptr,
            dout ? (dout + off) : nullptr,
            tape,
            arr_id,
            (size_t)((ptrdiff_t)base_off + off)
        };
    }
    __device__ __forceinline__ RevInOutPtr operator-(ptrdiff_t off) const {
        return RevInOutPtr{
            vin ? (vin - off) : nullptr,
            vout ? (vout - off) : nullptr,
            dout ? (dout - off) : nullptr,
            tape,
            arr_id,
            (size_t)((ptrdiff_t)base_off - off)
        };
    }
    __device__ __forceinline__ RevInOutPtr& operator+=(ptrdiff_t off) { if (vin) vin += off; if (vout) vout += off; if (dout) dout += off; base_off = (size_t)((ptrdiff_t)base_off + off); return *this; }
    __device__ __forceinline__ RevInOutPtr& operator-=(ptrdiff_t off) { if (vin) vin -= off; if (vout) vout -= off; if (dout) dout -= off; base_off = (size_t)((ptrdiff_t)base_off - off); return *this; }
    __device__ __forceinline__ explicit operator bool() const { return vin != nullptr; }
    __device__ __host__ __forceinline__ bool operator==(decltype(nullptr)) const { return vin == nullptr; }
    __device__ __host__ __forceinline__ bool operator!=(decltype(nullptr)) const { return vin != nullptr; }
};

// Trivial-default-ctor POD storage wrapper for per-thread active __shared__ arrays
// (avoids CUDA dynamic initialization error on __shared__ Dual<T>/RevVar<T> arrays).
template <typename T>
struct SharedDual {
    T v;
    T d;
    __device__ __host__ SharedDual() = default;
    __device__ __host__ __forceinline__ operator Dual<T>() const { return Dual<T>(v, d); }
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<T>& x) { v = x.v; d = x.d; return x; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(U s) { v = static_cast<T>(s); d = T(0); return Dual<T>(v, d); }
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) { return (*this = (Dual<T>(*this) + x)); }
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) { return (*this = (Dual<T>(*this) - x)); }
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) { return (*this = (Dual<T>(*this) * x)); }
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) { return (*this = (Dual<T>(*this) / x)); }
};
AD_DEFINE_REF_SUITE(SharedDual, Dual)

template <typename T>
struct SharedRev {
    T v;
    uint32_t idx;
    RevTape<T>* tape;
    __device__ SharedRev() = default;
    __device__ __forceinline__ operator RevVar<T>() const { return RevVar<T>(v, idx, tape); }
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) { v = x.v; idx = x.idx; tape = x.tape; return x; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) { v = static_cast<T>(s); idx = AD_NONE; tape = nullptr; return RevVar<T>(v); }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) { return (*this = (RevVar<T>(*this) + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) { return (*this = (RevVar<T>(*this) - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) { return (*this = (RevVar<T>(*this) * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) { return (*this = (RevVar<T>(*this) / x)); }
};
AD_DEFINE_REF_SUITE(SharedRev, RevVar)


template <typename T>
struct DualMutRef {
    Dual<T>* raw;
    DualOutRef<T> out;
    DualInOutRef<T> io;
    unsigned char kind; // 1=raw, 2=out, 3=io
    __device__ __host__ __forceinline__ operator Dual<T>() const {
        if (kind == 1) return *raw;
        if (kind == 2) return Dual<T>(out);
        if (kind == 3) return Dual<T>(io);
        return Dual<T>(T(0), T(0));
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type>
    __device__ __host__ __forceinline__ operator Dual<U>() const {
        Dual<T> x = Dual<T>(*this);
        return Dual<U>(static_cast<U>(x.v), static_cast<U>(x.d));
    }
    __device__ __host__ __forceinline__ explicit operator int() const { return static_cast<int>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator long long() const { return static_cast<long long>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(Dual<T>(*this).v); }
    __device__ __host__ __forceinline__ explicit operator bool() const { return Dual<T>(*this).v != T(0); }
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (kind == 1) { *raw = x; return x; }
        if (kind == 2) return (out = x);
        if (kind == 3) return (io = x);
        return x;
    }
    __device__ __host__ __forceinline__ Dual<T> operator=(const DualMutRef& x) const { return (*this = Dual<T>(x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(const Dual<U>& x) const { return (*this = Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator=(U s) const { return (*this = Dual<T>(s)); }
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) + x)); }
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) - x)); }
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) * x)); }
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) const { return (*this = (Dual<T>(*this) / x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) + Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) - Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) * Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) != sizeof(T))>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(const Dual<U>& x) const { return (*this = (Dual<T>(*this) / Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator+=(U s) const { return (*this = (Dual<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator-=(U s) const { return (*this = (Dual<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator*=(U s) const { return (*this = (Dual<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __host__ __forceinline__ Dual<T> operator/=(U s) const { return (*this = (Dual<T>(*this) / s)); }
};
AD_DEFINE_REF_SUITE(DualMutRef, Dual)

template <typename T>
struct DualMutPtr {
    Dual<T>* raw;
    DualOutPtr<T> out;
    DualInOutPtr<T> io;
    unsigned char kind;
    __device__ __host__ __forceinline__ DualMutPtr() : raw(nullptr), out(), io(), kind(0) {}
    __device__ __host__ __forceinline__ DualMutPtr(decltype(nullptr)) : raw(nullptr), out(), io(), kind(0) {}
    __device__ __host__ __forceinline__ DualMutPtr(Dual<T>* r_) : raw(r_), out(), io(), kind(r_ ? 1 : 0) {}
    __device__ __host__ __forceinline__ DualMutPtr(const DualOutPtr<T>& o_) : raw(nullptr), out(o_), io(), kind(o_ ? 2 : 0) {}
    __device__ __host__ __forceinline__ DualMutPtr(const DualInOutPtr<T>& io_) : raw(nullptr), out(), io(io_), kind(io_ ? 3 : 0) {}
    __device__ __host__ __forceinline__ DualMutRef<T> operator[](size_t i) const {
        if (kind == 1) return DualMutRef<T>{raw + i, DualOutRef<T>{nullptr, nullptr}, DualInOutRef<T>{nullptr, nullptr, nullptr, nullptr}, 1};
        if (kind == 2) return DualMutRef<T>{nullptr, out[i], DualInOutRef<T>{nullptr, nullptr, nullptr, nullptr}, 2};
        if (kind == 3) return DualMutRef<T>{nullptr, DualOutRef<T>{nullptr, nullptr}, io[i], 3};
        return DualMutRef<T>{nullptr, DualOutRef<T>{nullptr, nullptr}, DualInOutRef<T>{nullptr, nullptr, nullptr, nullptr}, 0};
    }
    __device__ __host__ __forceinline__ DualMutRef<T> operator*() const { return (*this)[0]; }
    __device__ __host__ __forceinline__ DualMutPtr operator+(ptrdiff_t off) const {
        if (kind == 1) return DualMutPtr(raw + off);
        if (kind == 2) return DualMutPtr(out + off);
        if (kind == 3) return DualMutPtr(io + off);
        return DualMutPtr();
    }
    __device__ __host__ __forceinline__ DualMutPtr operator-(ptrdiff_t off) const { return (*this + (-off)); }
    __device__ __host__ __forceinline__ DualMutPtr& operator+=(ptrdiff_t off) { *this = (*this + off); return *this; }
    __device__ __host__ __forceinline__ DualMutPtr& operator-=(ptrdiff_t off) { *this = (*this - off); return *this; }
    __device__ __host__ __forceinline__ explicit operator bool() const { return kind != 0; }
    __device__ __host__ __forceinline__ bool operator==(decltype(nullptr)) const { return kind == 0; }
    __device__ __host__ __forceinline__ bool operator!=(decltype(nullptr)) const { return kind != 0; }
};

template <typename T>
__device__ __host__ __forceinline__ DualInPtr<T>::DualInPtr(const DualMutPtr<T>& o)
    : v(o.kind == 3 ? o.io.vin : (o.kind == 2 ? o.out.v : nullptr)),
      d(o.kind == 3 ? o.io.din : (o.kind == 2 ? o.out.d : nullptr)),
      raw(o.kind == 1 ? o.raw : nullptr),
      vf(nullptr),
      vout(o.kind == 3 ? o.io.vout : nullptr),
      dout(o.kind == 3 ? o.io.dout : nullptr) {}

template <typename T>
struct RevMutRef {
    RevVar<T>* raw;
    RevOutRef<T> out;
    RevInOutRef<T> io;
    unsigned char kind;
    __device__ __forceinline__ operator RevVar<T>() const {
        if (kind == 1) return *raw;
        if (kind == 2) return RevVar<T>(out);
        if (kind == 3) return RevVar<T>(io);
        return RevVar<T>(T(0));
    }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(RevVar<T>(*this).v); }
    __device__ __forceinline__ explicit operator bool() const { return RevVar<T>(*this).v != T(0); }
    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        if (kind == 1) { *raw = x; return x; }
        if (kind == 2) return (out = x);
        if (kind == 3) return (io = x);
        return x;
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevMutRef& x) const { return (*this = RevVar<T>(x)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(const _W& x) const { return (*this = RevVar<T>(static_cast<T>(x.v), x.idx, x.tape)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const { return (*this = RevVar<T>(s)); }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) const { return (*this = (RevVar<T>(*this) / x)); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(const _W& x) const { return (*this = (RevVar<T>(*this) + RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(const _W& x) const { return (*this = (RevVar<T>(*this) - RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(const _W& x) const { return (*this = (RevVar<T>(*this) * RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename _W, typename = typename enable_if<ad_is_same<_W, RevWide<T>>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(const _W& x) const { return (*this = (RevVar<T>(*this) / RevVar<T>(static_cast<T>(x.v), x.idx, x.tape))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(U s) const { return (*this = (RevVar<T>(*this) + s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(U s) const { return (*this = (RevVar<T>(*this) - s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(U s) const { return (*this = (RevVar<T>(*this) * s)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(U s) const { return (*this = (RevVar<T>(*this) / s)); }
};
AD_DEFINE_REF_SUITE(RevMutRef, RevVar)

template <typename T>
struct RevMutPtr {
    RevVar<T>* raw;
    RevOutPtr<T> out;
    RevInOutPtr<T> io;
    unsigned char kind;
    __device__ __forceinline__ RevMutPtr() : raw(nullptr), out(), io(), kind(0) {}
    __device__ __forceinline__ RevMutPtr(decltype(nullptr)) : raw(nullptr), out(), io(), kind(0) {}
    __device__ __forceinline__ RevMutPtr(RevVar<T>* r_) : raw(r_), out(), io(), kind(r_ ? 1 : 0) {}
    __device__ __forceinline__ RevMutPtr(const RevOutPtr<T>& o_) : raw(nullptr), out(o_), io(), kind(o_ ? 2 : 0) {}
    __device__ __forceinline__ RevMutPtr(const RevInOutPtr<T>& io_) : raw(nullptr), out(), io(io_), kind(io_ ? 3 : 0) {}
    __device__ __forceinline__ RevMutRef<T> operator[](size_t i) const {
        if (kind == 1) return RevMutRef<T>{raw + i, RevOutRef<T>{nullptr, nullptr, nullptr}, RevInOutRef<T>{nullptr, nullptr, nullptr, nullptr, 0u, 0u}, 1};
        if (kind == 2) return RevMutRef<T>{nullptr, out[i], RevInOutRef<T>{nullptr, nullptr, nullptr, nullptr, 0u, 0u}, 2};
        if (kind == 3) return RevMutRef<T>{nullptr, RevOutRef<T>{nullptr, nullptr, nullptr}, io[i], 3};
        return RevMutRef<T>{nullptr, RevOutRef<T>{nullptr, nullptr, nullptr}, RevInOutRef<T>{nullptr, nullptr, nullptr, nullptr, 0u, 0u}, 0};
    }
    __device__ __forceinline__ RevMutRef<T> operator*() const { return (*this)[0]; }
    __device__ __forceinline__ RevMutPtr operator+(ptrdiff_t off) const {
        if (kind == 1) return RevMutPtr(raw + off);
        if (kind == 2) return RevMutPtr(out + off);
        if (kind == 3) return RevMutPtr(io + off);
        return RevMutPtr();
    }
    __device__ __forceinline__ RevMutPtr operator-(ptrdiff_t off) const { return (*this + (-off)); }
    __device__ __forceinline__ RevMutPtr& operator+=(ptrdiff_t off) { *this = (*this + off); return *this; }
    __device__ __forceinline__ RevMutPtr& operator-=(ptrdiff_t off) { *this = (*this - off); return *this; }
    __device__ __forceinline__ explicit operator bool() const { return kind != 0; }
    __device__ __forceinline__ bool operator==(decltype(nullptr)) const { return kind == 0; }
    __device__ __forceinline__ bool operator!=(decltype(nullptr)) const { return kind != 0; }
};

template <typename T>
__device__ __forceinline__ RevInPtr<T>::RevInPtr(const RevMutPtr<T>& o)
    : v(o.kind == 3 ? o.io.vin : (o.kind == 2 ? o.out.v : nullptr)),
      tape(o.kind == 3 ? o.io.tape : (o.kind == 2 ? o.out.tape : nullptr)),
      arr_id(o.kind == 3 ? o.io.arr_id : (o.kind == 2 ? 0xFFFFFFFFu : 0u)),
      base_off(o.kind == 3 ? o.io.base_off : 0u),
      raw(o.kind == 1 ? o.raw : nullptr),
      vf(nullptr),
      vout(o.kind == 3 ? o.io.vout : (o.kind == 2 ? o.out.v : nullptr)),
      dout(o.kind == 3 ? o.io.dout : (o.kind == 2 ? o.out.dout : nullptr)) {}

#undef AD_DEFINE_REF_SUITE
#undef AD_DEFINE_REF_BIN_FN
#undef AD_DEFINE_REF_UNARY_FN
#undef AD_DEFINE_REF_CMP
#undef AD_DEFINE_REF_BINOP
#undef AD_DEFINE_REF_OPS

// Direct float32-reading input pointer wrapper (avoids f32->f64 HBM copies in fast kernels)
template <typename T>
struct RevInPtrF32 {
    const float* vin;
    RevTape<T>* tape;
    uint32_t arr_id;
    size_t base_off;
    __device__ __forceinline__ const RevVar<T> operator[](size_t i) const {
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


// Macros emitted by cuda-ad-gen inside detail_ns when a translation unit defines
// passive bit-exact math helpers (e.g. gfk_exp, gfk_log, gfk_pow, glibc_sinf).
// In FP32 mode (sizeof(ad_scalar_t) == 4) the primal calls the exact passive helper
// (0-ULP T1 match with the wheel kernel); in FP64 mode it uses native double math
// for clean 53-bit T2 Taylor convergence, paired with the exact analytical derivative.
#ifdef AD_PURE_FP32
#define AD_WRAP_UNARY_MATH_TL(FN, PF32, PF64, DER_EXPR) __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& x) { ad_scalar_t v = PF64(x.v); ad_scalar_t dx = (DER_EXPR); return ad::Dual<ad_scalar_t>(v, dx * x.d); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualOutRef<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::SharedDual<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); }
#else
#define AD_WRAP_UNARY_MATH_TL(FN, PF32, PF64, DER_EXPR)     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& x) {         ad_scalar_t v;         if constexpr (sizeof(ad_scalar_t) == 4) v = PF32(x.v);         else v = PF64(x.v);         ad_scalar_t dx = (DER_EXPR);         return ad::Dual<ad_scalar_t>(v, dx * x.d);     }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualOutRef<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::SharedDual<ad_scalar_t>& x) { return FN(ad::Dual<ad_scalar_t>(x)); }     template <typename _S = ad_scalar_t, typename = typename ad::enable_if<sizeof(_S) == 4>::type> __device__ __forceinline__ ad::Dual<double> FN(const ad::Dual<double>& x) {         double v = PF64(x.v);         double dx = static_cast<double>(DER_EXPR);         return ad::Dual<double>(v, dx * x.d);     }
#endif

#ifdef AD_PURE_FP32
#define AD_WRAP_UNARY_MATH_AD(FN, PF32, PF64, DER_EXPR) __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& x) { ad_scalar_t v = PF64(x.v); ad_scalar_t dx = (DER_EXPR); return ad::rev_unary(x, v, dx); } __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& x) { return FN(ad::RevVar<ad_scalar_t>(x)); } __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevOutRef<ad_scalar_t>& x) { return FN(ad::RevVar<ad_scalar_t>(x)); } __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& x) { ad::RevVar<ad_scalar_t> r = FN(ad::RevVar<ad_scalar_t>(static_cast<ad_scalar_t>(x.v), x.idx, x.tape)); return ad::RevWide<ad_scalar_t>(r.v, r.idx, r.tape); }
#else
#define AD_WRAP_UNARY_MATH_AD(FN, PF32, PF64, DER_EXPR)     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& x) {         ad_scalar_t v;         if constexpr (sizeof(ad_scalar_t) == 4) v = PF32(x.v);         else v = PF64(x.v);         ad_scalar_t dx = (DER_EXPR);         return ad::rev_unary(x, v, dx);     }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& x) { return FN(ad::RevVar<ad_scalar_t>(x)); }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevOutRef<ad_scalar_t>& x) { return FN(ad::RevVar<ad_scalar_t>(x)); }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::SharedRev<ad_scalar_t>& x) { return FN(ad::RevVar<ad_scalar_t>(x)); }     __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& x) {         double v = PF64(x.v);         double dx = static_cast<double>(DER_EXPR);         return ad::rw_unary(x, v, dx);     }
#endif

#ifdef AD_PURE_FP32
#define AD_WRAP_POW_MATH_TL(FN, PF32, PF64) __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, const ad::Dual<ad_scalar_t>& b) { ad_scalar_t v = PF64(a.v, b.v); ad_scalar_t d = ad_scalar_t(0); if (a.d != ad_scalar_t(0) && b.v != ad_scalar_t(0)) { ad_scalar_t da = (a.v != ad_scalar_t(0)) ? (b.v * v / a.v) : ((b.v == ad_scalar_t(1)) ? ad_scalar_t(1) : ad_scalar_t(0)); d += da * a.d; } if (b.d != ad_scalar_t(0) && a.v > ad_scalar_t(0) && v != ad_scalar_t(0)) { d += (v * ad::p_log(a.v)) * b.d; } return ad::Dual<ad_scalar_t>(v, d); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, _U b) { return FN(a, ad::Dual<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(_U a, const ad::Dual<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), b); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, const ad::Dual<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), b); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(a, ad::Dual<ad_scalar_t>(b)); } __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, _U b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(_U a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); }
#else
#define AD_WRAP_POW_MATH_TL(FN, PF32, PF64)     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, const ad::Dual<ad_scalar_t>& b) {         ad_scalar_t v;         if constexpr (sizeof(ad_scalar_t) == 4) v = PF32(a.v, b.v);         else v = PF64(a.v, b.v);         ad_scalar_t d = ad_scalar_t(0); if (a.d != ad_scalar_t(0) && b.v != ad_scalar_t(0)) { double da = (a.v != ad_scalar_t(0)) ? ((double)b.v * (double)v / (double)a.v) : ((b.v == ad_scalar_t(1)) ? 1.0 : 0.0); d += static_cast<ad_scalar_t>(da) * a.d; } if (b.d != ad_scalar_t(0) && a.v > ad_scalar_t(0) && v != ad_scalar_t(0)) { d += static_cast<ad_scalar_t>((double)v * ad::p_log((double)a.v)) * b.d; } return ad::Dual<ad_scalar_t>(v, d);     }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, _U b) { return FN(a, ad::Dual<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(_U a, const ad::Dual<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), b); }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, const ad::Dual<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), b); }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::Dual<ad_scalar_t>& a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(a, ad::Dual<ad_scalar_t>(b)); }     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(const ad::DualInOutRef<ad_scalar_t>& a, _U b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::Dual<ad_scalar_t> FN(_U a, const ad::DualInOutRef<ad_scalar_t>& b) { return FN(ad::Dual<ad_scalar_t>(a), ad::Dual<ad_scalar_t>(b)); }     template <typename _S = ad_scalar_t, typename = typename ad::enable_if<sizeof(_S) == 4>::type> __device__ __forceinline__ ad::Dual<double> FN(const ad::Dual<double>& a, const ad::Dual<double>& b) {         double v = PF64(a.v, b.v);         double d = 0.0;         if (a.d != 0.0 && b.v != 0.0) { double da = (a.v != 0.0) ? (b.v * v / a.v) : ((b.v == 1.0) ? 1.0 : 0.0); d += da * a.d; }         if (b.d != 0.0 && a.v > 0.0 && v != 0.0) { d += (v * ad::p_log(a.v)) * b.d; }         return ad::Dual<double>(v, d);     }     template <typename _U, typename _S = ad_scalar_t, typename = typename ad::enable_if<ad::is_arith<_U>::value && sizeof(_S) == 4>::type> __device__ __forceinline__ ad::Dual<double> FN(const ad::Dual<double>& a, _U b) { return FN(a, ad::Dual<double>(static_cast<double>(b))); }     template <typename _U, typename _S = ad_scalar_t, typename = typename ad::enable_if<ad::is_arith<_U>::value && sizeof(_S) == 4>::type> __device__ __forceinline__ ad::Dual<double> FN(_U a, const ad::Dual<double>& b) { return FN(ad::Dual<double>(static_cast<double>(a)), b); }
#endif

#ifdef AD_PURE_FP32
#define AD_WRAP_POW_MATH_AD(FN, PF32, PF64) __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, const ad::RevVar<ad_scalar_t>& b) { ad_scalar_t v = PF64(a.v, b.v); ad_scalar_t da = (a.idx != ad::AD_NONE && b.v != ad_scalar_t(0)) ? ((a.v != ad_scalar_t(0)) ? (b.v * v / a.v) : ((b.v == ad_scalar_t(1)) ? ad_scalar_t(1) : ad_scalar_t(0))) : ad_scalar_t(0); ad_scalar_t db = (b.idx != ad::AD_NONE && a.v > ad_scalar_t(0) && v != ad_scalar_t(0)) ? (v * ad::p_log(a.v)) : ad_scalar_t(0); return ad::rev_binary(a, b, v, da, db); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, _U b) { return FN(a, ad::RevVar<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(_U a, const ad::RevVar<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), b); } __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, const ad::RevVar<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), b); } __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(a, ad::RevVar<ad_scalar_t>(b)); } __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, _U b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(_U a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); } __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& a, const ad::RevWide<ad_scalar_t>& b) { ad::RevVar<ad_scalar_t> r = FN(ad::RevVar<ad_scalar_t>(static_cast<ad_scalar_t>(a.v), a.idx, a.tape), ad::RevVar<ad_scalar_t>(static_cast<ad_scalar_t>(b.v), b.idx, b.tape)); return ad::RevWide<ad_scalar_t>(r.v, r.idx, r.tape); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& a, _U b) { return FN(a, ad::RevWide<ad_scalar_t>(b)); } template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(_U a, const ad::RevWide<ad_scalar_t>& b) { return FN(ad::RevWide<ad_scalar_t>(a), b); }
#else
#define AD_WRAP_POW_MATH_AD(FN, PF32, PF64)     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, const ad::RevVar<ad_scalar_t>& b) {         ad_scalar_t v;         if constexpr (sizeof(ad_scalar_t) == 4) v = PF32(a.v, b.v);         else v = PF64(a.v, b.v);         ad_scalar_t da = ad_scalar_t(0); if (a.idx != ad::AD_NONE && b.v != ad_scalar_t(0)) { double dad = (a.v != ad_scalar_t(0)) ? ((double)b.v * (double)v / (double)a.v) : ((b.v == ad_scalar_t(1)) ? 1.0 : 0.0); da = static_cast<ad_scalar_t>(dad); } ad_scalar_t db = ad_scalar_t(0); if (b.idx != ad::AD_NONE && a.v > ad_scalar_t(0) && v != ad_scalar_t(0)) { db = static_cast<ad_scalar_t>((double)v * ad::p_log((double)a.v)); } return ad::rev_binary(a, b, v, da, db);     }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, _U b) { return FN(a, ad::RevVar<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(_U a, const ad::RevVar<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), b); }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, const ad::RevVar<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), b); }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevVar<ad_scalar_t>& a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(a, ad::RevVar<ad_scalar_t>(b)); }     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(const ad::RevInOutRef<ad_scalar_t>& a, _U b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type>     __device__ __forceinline__ ad::RevVar<ad_scalar_t> FN(_U a, const ad::RevInOutRef<ad_scalar_t>& b) { return FN(ad::RevVar<ad_scalar_t>(a), ad::RevVar<ad_scalar_t>(b)); }     __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& a, const ad::RevWide<ad_scalar_t>& b) {         double v = PF64(a.v, b.v);         double da = (a.idx != ad::AD_NONE && b.v != 0.0) ? ((a.v != 0.0) ? (b.v * v / a.v) : ((b.v == 1.0) ? 1.0 : 0.0)) : 0.0;         double db = (b.idx != ad::AD_NONE && a.v > 0.0 && v != 0.0) ? (v * ad::p_log(a.v)) : 0.0;         return ad::rw_binary(a, b, v, da, db);     }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(const ad::RevWide<ad_scalar_t>& a, _U b) { return FN(a, ad::RevWide<ad_scalar_t>(b)); }     template <typename _U, typename = typename ad::enable_if<ad::is_arith<_U>::value>::type> __device__ __forceinline__ ad::RevWide<ad_scalar_t> FN(_U a, const ad::RevWide<ad_scalar_t>& b) { return FN(ad::RevWide<ad_scalar_t>(a), b); }
#endif

namespace ad {

// Converting constructors from InOutPtr -> InPtr (allows passing inout views where read-only views are expected)
template <typename T>
__device__ __host__ __forceinline__ DualInPtr<T>::DualInPtr(const DualInOutPtr<T>& o)
    : v(o.vin), d(o.din), raw(nullptr), vf(nullptr), vout(o.vout), dout(o.dout) {}

template <typename T>
__device__ __forceinline__ RevInPtr<T>::RevInPtr(const RevInOutPtr<T>& o)
    : v(o.vin), tape(o.tape), arr_id(o.arr_id), base_off(o.base_off), raw(nullptr), vf(nullptr), vout(o.vout), dout(o.dout) {}

// Typed null pointer helper for templated helper calls
template <typename T>
__device__ __host__ __forceinline__ T* ad_null_ptr() { return static_cast<T*>(nullptr); }

// lround / lroundf for Ref types (Dual<T>/RevVar<T> overloads already exist earlier in ad_dual_rev.cuh)
template <typename T>
__device__ __host__ __forceinline__ long lroundf(const DualInOutRef<T>& x) { return lroundf(Dual<T>(x)); }
template <typename T>
__device__ __host__ __forceinline__ long lround(const DualInOutRef<T>& x) { return lround(Dual<T>(x)); }
template <typename T>
__device__ __host__ __forceinline__ long lroundf(const DualOutRef<T>& x) { return lroundf(Dual<T>(x)); }
template <typename T>
__device__ __host__ __forceinline__ long lround(const DualOutRef<T>& x) { return lround(Dual<T>(x)); }
template <typename T>
__device__ __forceinline__ long lroundf(const RevInOutRef<T>& x) { return lroundf(RevVar<T>(x)); }
template <typename T>
__device__ __forceinline__ long lround(const RevInOutRef<T>& x) { return lround(RevVar<T>(x)); }
template <typename T>
__device__ __forceinline__ long lroundf(const RevOutRef<T>& x) { return lroundf(RevVar<T>(x)); }
template <typename T>
__device__ __forceinline__ long lround(const RevOutRef<T>& x) { return lround(RevVar<T>(x)); }

// sincosf / sincos with arithmetic angle & active output pointers (or active angle + pointers)
template <typename T, typename PS, typename PC>
__device__ __host__ __forceinline__ void sincosf(const Dual<T>& x, PS s, PC c) {
    *s = sin(x); *c = cos(x);
}
template <typename T, typename PS, typename PC>
__device__ __host__ __forceinline__ void sincos(const Dual<T>& x, PS s, PC c) {
    *s = sin(x); *c = cos(x);
}
template <typename T, typename PS, typename PC>
__device__ __forceinline__ void sincosf(const RevVar<T>& x, PS s, PC c) {
    *s = sin(x); *c = cos(x);
}
template <typename T, typename PS, typename PC>
__device__ __forceinline__ void sincos(const RevVar<T>& x, PS s, PC c) {
    *s = sin(x); *c = cos(x);
}
template <typename U, typename T, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ void sincosf(U x, Dual<T>* s, Dual<T>* c) {
    if constexpr (sizeof(T) == 8) { *s = Dual<T>(::sin((double)x)); *c = Dual<T>(::cos((double)x)); }
    else { *s = Dual<T>(::sinf((float)x)); *c = Dual<T>(::cosf((float)x)); }
}
template <typename U, typename T, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ void sincosf(U x, RevVar<T>* s, RevVar<T>* c) {
    if constexpr (sizeof(T) == 8) { *s = RevVar<T>(::sin((double)x)); *c = RevVar<T>(::cos((double)x)); }
    else { *s = RevVar<T>(::sinf((float)x)); *c = RevVar<T>(::cosf((float)x)); }
}
template <typename U, typename T, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ void sincos(U x, Dual<T>* s, Dual<T>* c) { sincosf(x, s, c); }
template <typename U, typename T, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ void sincos(U x, RevVar<T>* s, RevVar<T>* c) { sincosf(x, s, c); }

// ============================================================================
// Opt-in active-double widening support (--allow-widening):
//   TL: Dual<double> (exact FP64 primal + tangent) <-> Dual<T>
//   AD: RevWide<T>   (exact FP64 primal `v` + RevTape<T> node tracking) <-> RevVar<T>
// ============================================================================
__device__ __host__ __forceinline__ Dual<double> ad_widen(const Dual<float>& x) {
    return Dual<double>(static_cast<double>(x.v), static_cast<double>(x.d));
}
__device__ __host__ __forceinline__ Dual<float> __double2float_rn(const Dual<double>& x) {
    return Dual<float>(static_cast<float>(x.v), static_cast<float>(x.d));
}
// __d{add,sub,mul,div,sqrt}_rn(Dual<T>, ...) already defined in PART 1 for all T including double
__device__ __host__ __forceinline__ long long __double_as_longlong(const Dual<double>& x) { return ::__double_as_longlong(x.v); }
template <typename T> __device__ __forceinline__ long long __double_as_longlong(const RevVar<T>& x) { return ::__double_as_longlong(static_cast<double>(x.v)); }
__device__ __host__ __forceinline__ Dual<double> ad_widen(const Dual<double>& x) { return x; }
__device__ __host__ __forceinline__ Dual<double> ad_widen(const DualInOutRef<float>& x) { return ad_widen(Dual<float>(x)); }
__device__ __host__ __forceinline__ Dual<double> ad_widen(const DualInOutRef<double>& x) { return Dual<double>(x); }
__device__ __host__ __forceinline__ Dual<double> ad_widen(const DualOutRef<float>& x) { return ad_widen(Dual<float>(x)); }
__device__ __host__ __forceinline__ Dual<double> ad_widen(const DualOutRef<double>& x) { return Dual<double>(x); }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<double> ad_widen(U s) { return Dual<double>(static_cast<double>(s)); }

template <typename T>
__device__ __host__ __forceinline__ Dual<T> ad_narrow_tl(const Dual<double>& x) {
    return Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d));
}
template <typename T>
__device__ __host__ __forceinline__ Dual<T> ad_narrow_tl(const Dual<float>& x) {
    return Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ Dual<T> ad_narrow_tl(U s) { return Dual<T>(static_cast<T>(s)); }

// Mixed Dual<double> and Dual<float> operators
__device__ __host__ __forceinline__ Dual<double> operator+(const Dual<double>& a, const Dual<float>& b) { return a + ad_widen(b); }
__device__ __host__ __forceinline__ Dual<double> operator+(const Dual<float>& a, const Dual<double>& b) { return ad_widen(a) + b; }
__device__ __host__ __forceinline__ Dual<double> operator-(const Dual<double>& a, const Dual<float>& b) { return a - ad_widen(b); }
__device__ __host__ __forceinline__ Dual<double> operator-(const Dual<float>& a, const Dual<double>& b) { return ad_widen(a) - b; }
__device__ __host__ __forceinline__ Dual<double> operator*(const Dual<double>& a, const Dual<float>& b) { return a * ad_widen(b); }
__device__ __host__ __forceinline__ Dual<double> operator*(const Dual<float>& a, const Dual<double>& b) { return ad_widen(a) * b; }
__device__ __host__ __forceinline__ Dual<double> operator/(const Dual<double>& a, const Dual<float>& b) { return a / ad_widen(b); }
__device__ __host__ __forceinline__ Dual<double> operator/(const Dual<float>& a, const Dual<double>& b) { return ad_widen(a) / b; }
__device__ __host__ __forceinline__ bool operator<(const Dual<double>& a, const Dual<float>& b) { return a.v < (double)b.v; }
__device__ __host__ __forceinline__ bool operator<(const Dual<float>& a, const Dual<double>& b) { return (double)a.v < b.v; }
__device__ __host__ __forceinline__ bool operator<=(const Dual<double>& a, const Dual<float>& b) { return a.v <= (double)b.v; }
__device__ __host__ __forceinline__ bool operator<=(const Dual<float>& a, const Dual<double>& b) { return (double)a.v <= b.v; }
__device__ __host__ __forceinline__ bool operator>(const Dual<double>& a, const Dual<float>& b) { return a.v > (double)b.v; }
__device__ __host__ __forceinline__ bool operator>(const Dual<float>& a, const Dual<double>& b) { return (double)a.v > b.v; }
__device__ __host__ __forceinline__ bool operator>=(const Dual<double>& a, const Dual<float>& b) { return a.v >= (double)b.v; }
__device__ __host__ __forceinline__ bool operator>=(const Dual<float>& a, const Dual<double>& b) { return (double)a.v >= b.v; }
__device__ __host__ __forceinline__ bool operator==(const Dual<double>& a, const Dual<float>& b) { return a.v == (double)b.v; }
__device__ __host__ __forceinline__ bool operator==(const Dual<float>& a, const Dual<double>& b) { return (double)a.v == b.v; }
__device__ __host__ __forceinline__ bool operator!=(const Dual<double>& a, const Dual<float>& b) { return a.v != (double)b.v; }
__device__ __host__ __forceinline__ bool operator!=(const Dual<float>& a, const Dual<double>& b) { return (double)a.v != b.v; }

#ifdef AD_PURE_FP32
template <typename T>
struct RevWide {
    using WideT = ad_wide_t_of<T>;
    WideT v;
    uint32_t idx;
    RevTape<T>* tape;
    __device__ __forceinline__ RevWide() : v(ad_wide_t_of<T>(0.0f)), idx(AD_NONE), tape(nullptr) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide(U s) : v(static_cast<ad_wide_t_of<T>>(s)), idx(AD_NONE), tape(nullptr) {}
    __device__ __forceinline__ RevWide(ad_wide_t_of<T> val, uint32_t i, RevTape<T>* tp) : v(val), idx(i), tape(tp) {}
    __device__ __forceinline__ RevWide(const RevVar<T>& x) : v(static_cast<ad_wide_t_of<T>>(x.v)), idx(x.idx), tape(x.tape) {}
    __device__ __forceinline__ RevWide(const RevInOutRef<T>& x) : RevWide(RevVar<T>(x)) {}
    __device__ __forceinline__ RevWide(const RevOutRef<T>& x) : RevWide(RevVar<T>(x)) {}
    __device__ __forceinline__ explicit operator RevVar<T>() const { return RevVar<T>(static_cast<T>(v), idx, tape); }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(v); }
    __device__ __forceinline__ explicit operator bool() const { return v != ad_wide_t_of<T>(0.0f); }
    __device__ __forceinline__ RevWide operator-() const {
        if (idx == AD_NONE || !tape) return RevWide(-v);
        return RevWide(-v, tape->push_unary(idx, T(-1)), tape);
    }
    __device__ __forceinline__ RevWide operator+() const { return *this; }
    __device__ __forceinline__ RevWide& operator+=(const RevWide& b) { *this = (*this + b); return *this; }
    __device__ __forceinline__ RevWide& operator-=(const RevWide& b) { *this = (*this - b); return *this; }
    __device__ __forceinline__ RevWide& operator*=(const RevWide& b) { *this = (*this * b); return *this; }
    __device__ __forceinline__ RevWide& operator/=(const RevWide& b) { *this = (*this / b); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator+=(U b) { *this = (*this + RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator-=(U b) { *this = (*this - RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator*=(U b) { *this = (*this * RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator/=(U b) { *this = (*this / RevWide(b)); return *this; }
};

template <typename T>
__device__ __forceinline__ RevWide<T> rw_unary(const RevWide<T>& a, ad_wide_t_of<T> val, ad_wide_t_of<T> da) {
    if (a.idx == AD_NONE || !a.tape || da == ad_wide_t_of<T>(0.0f)) return RevWide<T>(val);
    if (da == ad_wide_t_of<T>(1.0f)) return RevWide<T>(val, a.idx, a.tape);
    return RevWide<T>(val, a.tape->push_unary(a.idx, static_cast<T>(da)), a.tape);
}
template <typename T>
__device__ __forceinline__ RevWide<T> rw_binary(const RevWide<T>& a, const RevWide<T>& b, ad_wide_t_of<T> val, ad_wide_t_of<T> da, ad_wide_t_of<T> db) {
    bool aa = (a.idx != AD_NONE && a.tape && da != ad_wide_t_of<T>(0.0f));
    bool ab = (b.idx != AD_NONE && b.tape && db != ad_wide_t_of<T>(0.0f));
    if (!aa && !ab) return RevWide<T>(val);
    if (aa && !ab) {
        if (da == ad_wide_t_of<T>(1.0f)) return RevWide<T>(val, a.idx, a.tape);
        return RevWide<T>(val, a.tape->push_unary(a.idx, static_cast<T>(da)), a.tape);
    }
    if (!aa && ab) {
        if (db == ad_wide_t_of<T>(1.0f)) return RevWide<T>(val, b.idx, b.tape);
        return RevWide<T>(val, b.tape->push_unary(b.idx, static_cast<T>(db)), b.tape);
    }
    if (a.idx == b.idx) {
        ad_wide_t_of<T> ds = da + db;
        if (ds == ad_wide_t_of<T>(0.0f)) return RevWide<T>(val);
        if (ds == ad_wide_t_of<T>(1.0f)) return RevWide<T>(val, a.idx, a.tape);
        return RevWide<T>(val, a.tape->push_unary(a.idx, static_cast<T>(ds)), a.tape);
    }
    return RevWide<T>(val, a.tape->push_binary(a.idx, b.idx, static_cast<T>(da), static_cast<T>(db)), a.tape);
}

template <typename T> __device__ __forceinline__ RevWide<T> operator+(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v + b.v, ad_wide_t_of<T>(1.0f), ad_wide_t_of<T>(1.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> operator-(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v - b.v, ad_wide_t_of<T>(1.0f), -ad_wide_t_of<T>(1.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> operator*(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v * b.v, b.v, a.v); }
template <typename T> __device__ __forceinline__ RevWide<T> operator/(const RevWide<T>& a, const RevWide<T>& b) { ad_wide_t_of<T> inv = ad_wide_t_of<T>(1.0f) / b.v; return rw_binary(a, b, a.v / b.v, inv, -(a.v / b.v) * inv); }

#define AD_RW_MIXED_OP(OP) \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, U b) { return a OP RevWide<T>(b); } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> operator OP(U a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, const RevVar<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevVar<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, const RevInOutRef<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevInOutRef<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; }
AD_RW_MIXED_OP(+)
AD_RW_MIXED_OP(-)
AD_RW_MIXED_OP(*)
AD_RW_MIXED_OP(/)
#undef AD_RW_MIXED_OP

#define AD_RW_CMP(OP) \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevWide<T>& a, const RevWide<T>& b) { return a.v OP b.v; } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ bool operator OP(const RevWide<T>& a, U b) { return a.v OP static_cast<ad_wide_t_of<T>>(b); } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ bool operator OP(U a, const RevWide<T>& b) { return static_cast<ad_wide_t_of<T>>(a) OP b.v; } \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevWide<T>& a, const RevVar<T>& b) { return a.v OP static_cast<ad_wide_t_of<T>>(b.v); } \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevVar<T>& a, const RevWide<T>& b) { return static_cast<ad_wide_t_of<T>>(a.v) OP b.v; }
AD_RW_CMP(<)
AD_RW_CMP(<=)
AD_RW_CMP(>)
AD_RW_CMP(>=)
AD_RW_CMP(==)
AD_RW_CMP(!=)
#undef AD_RW_CMP

template <typename T> __device__ __forceinline__ RevWide<T> fabs(const RevWide<T>& x) { return rw_unary(x, p_fabs(x.v), x.v < ad_wide_t_of<T>(0.0f) ? -ad_wide_t_of<T>(1.0f) : (x.v > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) : ad_wide_t_of<T>(0.0f))); }
template <typename T> __device__ __forceinline__ RevWide<T> abs(const RevWide<T>& x) { return fabs(x); }
template <typename T> __device__ __forceinline__ RevWide<T> sqrt(const RevWide<T>& x) { ad_wide_t_of<T> v = p_sqrt(x.v); return rw_unary(x, v, v > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(0.5f) / v : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> cbrt(const RevWide<T>& x) { ad_wide_t_of<T> v = p_cbrt(x.v); return rw_unary(x, v, v != ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / (ad_wide_t_of<T>(3.0f) * v * v) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> exp(const RevWide<T>& x) { ad_wide_t_of<T> v = p_exp(x.v); return rw_unary(x, v, v); }
template <typename T> __device__ __forceinline__ RevWide<T> exp2(const RevWide<T>& x) { ad_wide_t_of<T> v = p_exp2(x.v); return rw_unary(x, v, v * ad_wide_t_of<T>(0.69314718055994530942f)); }
template <typename T> __device__ __forceinline__ RevWide<T> expm1(const RevWide<T>& x) { return rw_unary(x, p_expm1(x.v), p_exp(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> log(const RevWide<T>& x) { return rw_unary(x, p_log(x.v), x.v > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / x.v : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> log10(const RevWide<T>& x) { return rw_unary(x, p_log10(x.v), x.v > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / (x.v * ad_wide_t_of<T>(2.30258509299404568402f)) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> log2(const RevWide<T>& x) { return rw_unary(x, p_log2(x.v), x.v > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / (x.v * ad_wide_t_of<T>(0.69314718055994530942f)) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> log1p(const RevWide<T>& x) { return rw_unary(x, p_log1p(x.v), (ad_wide_t_of<T>(1.0f) + x.v) > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / (ad_wide_t_of<T>(1.0f) + x.v) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> sin(const RevWide<T>& x) { return rw_unary(x, p_sin(x.v), p_cos(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> cos(const RevWide<T>& x) { return rw_unary(x, p_cos(x.v), -p_sin(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tan(const RevWide<T>& x) { ad_wide_t_of<T> c = p_cos(x.v); return rw_unary(x, p_tan(x.v), ad_wide_t_of<T>(1.0f) / (c * c)); }
template <typename T> __device__ __forceinline__ RevWide<T> asin(const RevWide<T>& x) { ad_wide_t_of<T> d = ad_wide_t_of<T>(1.0f) - x.v * x.v; return rw_unary(x, p_asin(x.v), d > ad_wide_t_of<T>(0.0f) ? ad_wide_t_of<T>(1.0f) / p_sqrt(d) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> acos(const RevWide<T>& x) { ad_wide_t_of<T> d = ad_wide_t_of<T>(1.0f) - x.v * x.v; return rw_unary(x, p_acos(x.v), d > ad_wide_t_of<T>(0.0f) ? -ad_wide_t_of<T>(1.0f) / p_sqrt(d) : ad_wide_t_of<T>(0.0f)); }
template <typename T> __device__ __forceinline__ RevWide<T> atan(const RevWide<T>& x) { return rw_unary(x, p_atan(x.v), ad_wide_t_of<T>(1.0f) / (ad_wide_t_of<T>(1.0f) + x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> sinh(const RevWide<T>& x) { return rw_unary(x, p_sinh(x.v), p_cosh(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> cosh(const RevWide<T>& x) { return rw_unary(x, p_cosh(x.v), p_sinh(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tanh(const RevWide<T>& x) { ad_wide_t_of<T> v = p_tanh(x.v); return rw_unary(x, v, ad_wide_t_of<T>(1.0f) - v * v); }
template <typename T> __device__ __forceinline__ RevWide<T> erf(const RevWide<T>& x) { return rw_unary(x, p_erf(x.v), ad_wide_t_of<T>(1.12837916709551257390f) * p_exp(-x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> erfc(const RevWide<T>& x) { return rw_unary(x, p_erfc(x.v), -ad_wide_t_of<T>(1.12837916709551257390f) * p_exp(-x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> floor(const RevWide<T>& x) { return RevWide<T>(p_floor(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> ceil(const RevWide<T>& x) { return RevWide<T>(p_ceil(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> trunc(const RevWide<T>& x) { return RevWide<T>(p_trunc(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> round(const RevWide<T>& x) { return RevWide<T>(p_round(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tgamma(const RevWide<T>& x) { ad_wide_t_of<T> v = p_tgamma(x.v); return rw_unary(x, v, v * p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> lgamma(const RevWide<T>& x) { return rw_unary(x, p_lgamma(x.v), p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> pow(const RevWide<T>& a, const RevWide<T>& b) {
    ad_wide_t_of<T> v = p_pow(a.v, b.v);
    ad_wide_t_of<T> da = (a.idx != AD_NONE && b.v != ad_wide_t_of<T>(0.0f)) ? ((a.v != ad_wide_t_of<T>(0.0f)) ? (b.v * v / a.v) : ((b.v == ad_wide_t_of<T>(1.0f)) ? ad_wide_t_of<T>(1.0f) : ad_wide_t_of<T>(0.0f))) : ad_wide_t_of<T>(0.0f);
    ad_wide_t_of<T> db = (b.idx != AD_NONE && a.v > ad_wide_t_of<T>(0.0f) && v != ad_wide_t_of<T>(0.0f)) ? (v * p_log(a.v)) : ad_wide_t_of<T>(0.0f);
    return rw_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> pow(const RevWide<T>& a, U b) { return pow(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> pow(U a, const RevWide<T>& b) { return pow(RevWide<T>(a), b); }
// IEEE: a NaN operand is never picked (`(a.v <= b.v) ? a : b` gave fmin(1, NaN) = NaN where fmin gives 1);
// the value is the forward's own call, as for RevVar.
template <typename T> __device__ __forceinline__ RevWide<T> fmin(const RevWide<T>& a, const RevWide<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v < a.v));
    return take_a ? RevWide<T>(p_fmin(a.v, b.v), a.idx, a.tape) : RevWide<T>(p_fmin(a.v, b.v), b.idx, b.tape);
}
template <typename T> __device__ __forceinline__ RevWide<T> fmax(const RevWide<T>& a, const RevWide<T>& b) {
    const bool take_a = !p_isnan(a.v) && (p_isnan(b.v) || !(b.v > a.v));
    return take_a ? RevWide<T>(p_fmax(a.v, b.v), a.idx, a.tape) : RevWide<T>(p_fmax(a.v, b.v), b.idx, b.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmin(const RevWide<T>& a, U b) { return fmin(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmin(U a, const RevWide<T>& b) { return fmin(RevWide<T>(a), b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmax(const RevWide<T>& a, U b) { return fmax(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmax(U a, const RevWide<T>& b) { return fmax(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> min(const RevWide<T>& a, const RevWide<T>& b) { return fmin(a, b); }
template <typename T> __device__ __forceinline__ RevWide<T> max(const RevWide<T>& a, const RevWide<T>& b) { return fmax(a, b); }
template <typename T> __device__ __forceinline__ RevWide<T> fma(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }
template <typename T> __device__ __forceinline__ RevWide<T> atan2(const RevWide<T>& y, const RevWide<T>& x) {
    ad_wide_t_of<T> r2 = x.v * x.v + y.v * y.v;
    return rw_binary(y, x, p_atan2(y.v, x.v), r2 > ad_wide_t_of<T>(0.0f) ? x.v / r2 : ad_wide_t_of<T>(0.0f), r2 > ad_wide_t_of<T>(0.0f) ? -y.v / r2 : ad_wide_t_of<T>(0.0f));
}
template <typename T> __device__ __forceinline__ RevWide<T> __dadd_rn(const RevWide<T>& a, const RevWide<T>& b) { return a + b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dsub_rn(const RevWide<T>& a, const RevWide<T>& b) { return a - b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dmul_rn(const RevWide<T>& a, const RevWide<T>& b) { return a * b; }
template <typename T> __device__ __forceinline__ RevWide<T> __ddiv_rn(const RevWide<T>& a, const RevWide<T>& b) { return a / b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dsqrt_rn(const RevWide<T>& a) { return sqrt(a); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rn(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(x.v), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rz(const RevWide<T>& x) { return RevVar<T>(static_cast<T>((float)(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_ru(const RevWide<T>& x) { return RevVar<T>(static_cast<T>((float)(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rd(const RevWide<T>& x) { return RevVar<T>(static_cast<T>((float)(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevWide<T> __float2double_rn(const RevVar<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> __float2double_rn(const RevWide<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevWide<T> rint(const RevWide<T>& x) { return RevWide<T>(p_rint(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> nearbyint(const RevWide<T>& x) { return RevWide<T>(p_nearbyint(x.v)); }
template <typename T> __device__ __forceinline__ long long llround(const RevWide<T>& x) { return ::llroundf((float)x.v); }
template <typename T> __device__ __forceinline__ long lround(const RevWide<T>& x) { return ::lround(x.v); }
template <typename T> __device__ __forceinline__ RevWide<T> ldexp(const RevWide<T>& x, int n) { ad_wide_t_of<T> sc = p_ldexp(ad_wide_t_of<T>(1.0f), n); return rw_unary(x, p_ldexp(x.v, n), sc); }
template <typename T> __device__ __forceinline__ RevWide<T> scalbn(const RevWide<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __forceinline__ RevWide<T> frexp(const RevWide<T>& x, int* e) { int ev = 0; ad_wide_t_of<T> m = p_frexp(x.v, &ev); if (e) *e = ev; return rw_unary(x, m, p_ldexp(ad_wide_t_of<T>(1.0f), -ev)); }
template <typename T> __device__ __forceinline__ RevWide<T> fmod(const RevWide<T>& a, const RevWide<T>& b) { ad_wide_t_of<T> q = p_trunc(a.v / b.v); return rw_binary(a, b, p_fmod(a.v, b.v), ad_wide_t_of<T>(1.0f), -q); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> fmod(const RevWide<T>& a, U b) { return fmod(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> fmod(U a, const RevWide<T>& b) { return fmod(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> remainder(const RevWide<T>& a, const RevWide<T>& b) { ad_wide_t_of<T> q = p_rint(a.v / b.v); return rw_binary(a, b, p_remainder(a.v, b.v), ad_wide_t_of<T>(1.0f), -q); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> remainder(const RevWide<T>& a, U b) { return remainder(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> remainder(U a, const RevWide<T>& b) { return remainder(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ int __double2int_rn(const RevWide<T>& x) { return ::__float2int_rn((float)x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rz(const RevWide<T>& x) { return ::__float2int_rz((float)x.v); }
template <typename T> __device__ __forceinline__ long long __double2ll_rn(const RevWide<T>& x) { return ::__float2ll_rn((float)x.v); }



template <typename T> __device__ __forceinline__ long long __double_as_longlong(const RevWide<T>& x) { return ::__double_as_longlong(x.v); }

template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevVar<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevWide<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevInOutRef<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevOutRef<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow_ad(const RevWide<T>& x) { return RevVar<T>(x); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow_ad(const RevVar<T>& x) { return x; }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> ad_narrow_ad(U s) { return RevVar<T>(static_cast<T>(s)); }

} // namespace ad

namespace ad {

// Wave 2: __fmaf_rn / __fma_rn for RevWide<T> and mixed ref/wide/scalar operands
template <typename T> __device__ __forceinline__ RevWide<T> __fmaf_rn(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }
template <typename T> __device__ __forceinline__ RevWide<T> __fma_rn(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }

template <typename A, typename B, typename C,
          typename = typename enable_if<!(is_arith<A>::value && is_arith<B>::value && is_arith<C>::value)>::type>
__device__ __host__ __forceinline__ auto __fmaf_rn(const A& a, const B& b, const C& c) -> decltype(a * b + c) {
    return a * b + c;
}
template <typename A, typename B, typename C,
          typename = typename enable_if<!(is_arith<A>::value && is_arith<B>::value && is_arith<C>::value)>::type>
__device__ __host__ __forceinline__ auto __fma_rn(const A& a, const B& b, const C& c) -> decltype(a * b + c) {
    return a * b + c;
}

// Wave 2: RevWide<T> predicates & hypot
template <typename T> __device__ __forceinline__ bool isfinite(const RevWide<T>& x) { return ::isfinite(x.v); }
template <typename T> __device__ __forceinline__ bool isnan(const RevWide<T>& x)    { return p_isnan(x.v); }
template <typename T> __device__ __forceinline__ bool isinf(const RevWide<T>& x)    { return p_isinf(x.v); }
template <typename T> __device__ __forceinline__ bool signbit(const RevWide<T>& x)  { return p_signbit(x.v) != 0; }

template <typename T>
__device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, const RevWide<T>& b) {
    ad_wide_t_of<T> v = p_hypot(a.v, b.v);
    return rw_binary(a, b, v, v > ad_wide_t_of<T>(0.0f) ? a.v / v : ad_wide_t_of<T>(0.0f), v > ad_wide_t_of<T>(0.0f) ? b.v / v : ad_wide_t_of<T>(0.0f));
}
template <typename T> __device__ __forceinline__ RevWide<T> hypotf(const RevWide<T>& a, const RevWide<T>& b) { return hypot(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, U b) { return hypot(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> hypot(U a, const RevWide<T>& b) { return hypot(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, const RevVar<T>& b) { return hypot(a, RevWide<T>(b)); }
template <typename T> __device__ __forceinline__ RevWide<T> hypot(const RevVar<T>& a, const RevWide<T>& b) { return hypot(RevWide<T>(a), b); }

#else
template <typename T>
struct RevWide {
    double v;
    uint32_t idx;
    RevTape<T>* tape;
    __device__ __forceinline__ RevWide() : v(0.0), idx(AD_NONE), tape(nullptr) {}
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide(U s) : v(static_cast<double>(s)), idx(AD_NONE), tape(nullptr) {}
    __device__ __forceinline__ RevWide(double val, uint32_t i, RevTape<T>* tp) : v(val), idx(i), tape(tp) {}
    __device__ __forceinline__ RevWide(const RevVar<T>& x) : v(static_cast<double>(x.v)), idx(x.idx), tape(x.tape) {}
    __device__ __forceinline__ RevWide(const RevInOutRef<T>& x) : RevWide(RevVar<T>(x)) {}
    __device__ __forceinline__ RevWide(const RevOutRef<T>& x) : RevWide(RevVar<T>(x)) {}
    __device__ __forceinline__ explicit operator RevVar<T>() const { return RevVar<T>(static_cast<T>(v), idx, tape); }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(v); }
    __device__ __forceinline__ explicit operator bool() const { return v != 0.0; }
    __device__ __forceinline__ RevWide operator-() const {
        if (idx == AD_NONE || !tape) return RevWide(-v);
        return RevWide(-v, tape->push_unary(idx, T(-1)), tape);
    }
    __device__ __forceinline__ RevWide operator+() const { return *this; }
    __device__ __forceinline__ RevWide& operator+=(const RevWide& b) { *this = (*this + b); return *this; }
    __device__ __forceinline__ RevWide& operator-=(const RevWide& b) { *this = (*this - b); return *this; }
    __device__ __forceinline__ RevWide& operator*=(const RevWide& b) { *this = (*this * b); return *this; }
    __device__ __forceinline__ RevWide& operator/=(const RevWide& b) { *this = (*this / b); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator+=(U b) { *this = (*this + RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator-=(U b) { *this = (*this - RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator*=(U b) { *this = (*this * RevWide(b)); return *this; }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevWide& operator/=(U b) { *this = (*this / RevWide(b)); return *this; }
};

template <typename T>
__device__ __forceinline__ RevWide<T> rw_unary(const RevWide<T>& a, double val, double da) {
    if (a.idx == AD_NONE || !a.tape || da == 0.0) return RevWide<T>(val);
    return RevWide<T>(val, a.tape->push_unary(a.idx, static_cast<T>(da)), a.tape);
}
template <typename T>
__device__ __forceinline__ RevWide<T> rw_binary(const RevWide<T>& a, const RevWide<T>& b, double val, double da, double db) {
    bool aa = (a.idx != AD_NONE && a.tape && da != 0.0);
    bool ab = (b.idx != AD_NONE && b.tape && db != 0.0);
    if (!aa && !ab) return RevWide<T>(val);
    if (aa && !ab) return RevWide<T>(val, a.tape->push_unary(a.idx, static_cast<T>(da)), a.tape);
    if (!aa && ab) return RevWide<T>(val, b.tape->push_unary(b.idx, static_cast<T>(db)), b.tape);
    return RevWide<T>(val, a.tape->push_binary(a.idx, b.idx, static_cast<T>(da), static_cast<T>(db)), a.tape);
}

template <typename T> __device__ __forceinline__ RevWide<T> operator+(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v + b.v, 1.0, 1.0); }
template <typename T> __device__ __forceinline__ RevWide<T> operator-(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v - b.v, 1.0, -1.0); }
template <typename T> __device__ __forceinline__ RevWide<T> operator*(const RevWide<T>& a, const RevWide<T>& b) { return rw_binary(a, b, a.v * b.v, b.v, a.v); }
template <typename T> __device__ __forceinline__ RevWide<T> operator/(const RevWide<T>& a, const RevWide<T>& b) { double inv = 1.0 / b.v; return rw_binary(a, b, a.v / b.v, inv, -(a.v / b.v) * inv); }

#define AD_RW_MIXED_OP(OP) \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, U b) { return a OP RevWide<T>(b); } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> operator OP(U a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, const RevVar<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevVar<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevWide<T>& a, const RevInOutRef<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> operator OP(const RevInOutRef<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; }
AD_RW_MIXED_OP(+)
AD_RW_MIXED_OP(-)
AD_RW_MIXED_OP(*)
AD_RW_MIXED_OP(/)
#undef AD_RW_MIXED_OP

#define AD_RW_CMP(OP) \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevWide<T>& a, const RevWide<T>& b) { return a.v OP b.v; } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ bool operator OP(const RevWide<T>& a, U b) { return a.v OP static_cast<double>(b); } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ bool operator OP(U a, const RevWide<T>& b) { return static_cast<double>(a) OP b.v; } \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevWide<T>& a, const RevVar<T>& b) { return a.v OP static_cast<double>(b.v); } \
    template <typename T> __device__ __forceinline__ bool operator OP(const RevVar<T>& a, const RevWide<T>& b) { return static_cast<double>(a.v) OP b.v; }
AD_RW_CMP(<)
AD_RW_CMP(<=)
AD_RW_CMP(>)
AD_RW_CMP(>=)
AD_RW_CMP(==)
AD_RW_CMP(!=)
#undef AD_RW_CMP

template <typename T> __device__ __forceinline__ RevWide<T> fabs(const RevWide<T>& x) { return rw_unary(x, ::fabs(x.v), x.v < 0.0 ? -1.0 : (x.v > 0.0 ? 1.0 : 0.0)); }
template <typename T> __device__ __forceinline__ RevWide<T> abs(const RevWide<T>& x) { return fabs(x); }
template <typename T> __device__ __forceinline__ RevWide<T> sqrt(const RevWide<T>& x) { double v = ::sqrt(x.v); return rw_unary(x, v, v > 0.0 ? 0.5 / v : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> cbrt(const RevWide<T>& x) { double v = ::cbrt(x.v); return rw_unary(x, v, v != 0.0 ? 1.0 / (3.0 * v * v) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> exp(const RevWide<T>& x) { double v = ::exp(x.v); return rw_unary(x, v, v); }
template <typename T> __device__ __forceinline__ RevWide<T> exp2(const RevWide<T>& x) { double v = ::exp2(x.v); return rw_unary(x, v, v * 0.69314718055994530942); }
template <typename T> __device__ __forceinline__ RevWide<T> expm1(const RevWide<T>& x) { return rw_unary(x, ::expm1(x.v), ::exp(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> log(const RevWide<T>& x) { return rw_unary(x, ::log(x.v), x.v > 0.0 ? 1.0 / x.v : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> log10(const RevWide<T>& x) { return rw_unary(x, ::log10(x.v), x.v > 0.0 ? 1.0 / (x.v * 2.30258509299404568402) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> log2(const RevWide<T>& x) { return rw_unary(x, ::log2(x.v), x.v > 0.0 ? 1.0 / (x.v * 0.69314718055994530942) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> log1p(const RevWide<T>& x) { return rw_unary(x, ::log1p(x.v), (1.0 + x.v) > 0.0 ? 1.0 / (1.0 + x.v) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> sin(const RevWide<T>& x) { return rw_unary(x, ::sin(x.v), ::cos(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> cos(const RevWide<T>& x) { return rw_unary(x, ::cos(x.v), -::sin(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tan(const RevWide<T>& x) { double c = ::cos(x.v); return rw_unary(x, ::tan(x.v), 1.0 / (c * c)); }
template <typename T> __device__ __forceinline__ RevWide<T> asin(const RevWide<T>& x) { double d = 1.0 - x.v * x.v; return rw_unary(x, ::asin(x.v), d > 0.0 ? 1.0 / ::sqrt(d) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> acos(const RevWide<T>& x) { double d = 1.0 - x.v * x.v; return rw_unary(x, ::acos(x.v), d > 0.0 ? -1.0 / ::sqrt(d) : 0.0); }
template <typename T> __device__ __forceinline__ RevWide<T> atan(const RevWide<T>& x) { return rw_unary(x, ::atan(x.v), 1.0 / (1.0 + x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> sinh(const RevWide<T>& x) { return rw_unary(x, ::sinh(x.v), ::cosh(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> cosh(const RevWide<T>& x) { return rw_unary(x, ::cosh(x.v), ::sinh(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tanh(const RevWide<T>& x) { double v = ::tanh(x.v); return rw_unary(x, v, 1.0 - v * v); }
template <typename T> __device__ __forceinline__ RevWide<T> erf(const RevWide<T>& x) { return rw_unary(x, ::erf(x.v), 1.12837916709551257390 * ::exp(-x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> erfc(const RevWide<T>& x) { return rw_unary(x, ::erfc(x.v), -1.12837916709551257390 * ::exp(-x.v * x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> floor(const RevWide<T>& x) { return RevWide<T>(::floor(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> ceil(const RevWide<T>& x) { return RevWide<T>(::ceil(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> trunc(const RevWide<T>& x) { return RevWide<T>(::trunc(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> round(const RevWide<T>& x) { return RevWide<T>(::round(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> tgamma(const RevWide<T>& x) { double v = ::tgamma(x.v); return rw_unary(x, v, v * p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> lgamma(const RevWide<T>& x) { return rw_unary(x, ::lgamma(x.v), p_digamma(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> pow(const RevWide<T>& a, const RevWide<T>& b) {
    double v = ::pow(a.v, b.v);
    double da = (a.idx != AD_NONE && b.v != 0.0) ? ((a.v != 0.0) ? (b.v * v / a.v) : ((b.v == 1.0) ? 1.0 : 0.0)) : 0.0;
    double db = (b.idx != AD_NONE && a.v > 0.0 && v != 0.0) ? (v * ::log(a.v)) : 0.0;
    return rw_binary(a, b, v, da, db);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> pow(const RevWide<T>& a, U b) { return pow(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> pow(U a, const RevWide<T>& b) { return pow(RevWide<T>(a), b); }
// IEEE: a NaN operand is never picked (`(a.v <= b.v) ? a : b` gave fmin(1, NaN) = NaN where fmin gives 1);
// the value is the forward's own call, as for RevVar.
template <typename T> __device__ __forceinline__ RevWide<T> fmin(const RevWide<T>& a, const RevWide<T>& b) {
    const bool take_a = !::isnan(a.v) && (::isnan(b.v) || !(b.v < a.v));
    return take_a ? RevWide<T>(::fmin(a.v, b.v), a.idx, a.tape) : RevWide<T>(::fmin(a.v, b.v), b.idx, b.tape);
}
template <typename T> __device__ __forceinline__ RevWide<T> fmax(const RevWide<T>& a, const RevWide<T>& b) {
    const bool take_a = !::isnan(a.v) && (::isnan(b.v) || !(b.v > a.v));
    return take_a ? RevWide<T>(::fmax(a.v, b.v), a.idx, a.tape) : RevWide<T>(::fmax(a.v, b.v), b.idx, b.tape);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmin(const RevWide<T>& a, U b) { return fmin(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmin(U a, const RevWide<T>& b) { return fmin(RevWide<T>(a), b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmax(const RevWide<T>& a, U b) { return fmax(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> fmax(U a, const RevWide<T>& b) { return fmax(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> min(const RevWide<T>& a, const RevWide<T>& b) { return fmin(a, b); }
template <typename T> __device__ __forceinline__ RevWide<T> max(const RevWide<T>& a, const RevWide<T>& b) { return fmax(a, b); }
template <typename T> __device__ __forceinline__ RevWide<T> fma(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }
template <typename T> __device__ __forceinline__ RevWide<T> atan2(const RevWide<T>& y, const RevWide<T>& x) {
    double r2 = x.v * x.v + y.v * y.v;
    return rw_binary(y, x, ::atan2(y.v, x.v), r2 > 0.0 ? x.v / r2 : 0.0, r2 > 0.0 ? -y.v / r2 : 0.0);
}
template <typename T> __device__ __forceinline__ RevWide<T> __dadd_rn(const RevWide<T>& a, const RevWide<T>& b) { return a + b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dsub_rn(const RevWide<T>& a, const RevWide<T>& b) { return a - b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dmul_rn(const RevWide<T>& a, const RevWide<T>& b) { return a * b; }
template <typename T> __device__ __forceinline__ RevWide<T> __ddiv_rn(const RevWide<T>& a, const RevWide<T>& b) { return a / b; }
template <typename T> __device__ __forceinline__ RevWide<T> __dsqrt_rn(const RevWide<T>& a) { return sqrt(a); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rn(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(x.v), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rz(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(::__double2float_rz(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_ru(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(::__double2float_ru(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> __double2float_rd(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(::__double2float_rd(x.v)), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevWide<T> __float2double_rn(const RevVar<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> __float2double_rn(const RevWide<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevWide<T> rint(const RevWide<T>& x) { return RevWide<T>(::rint(x.v)); }
template <typename T> __device__ __forceinline__ RevWide<T> nearbyint(const RevWide<T>& x) { return RevWide<T>(::nearbyint(x.v)); }
template <typename T> __device__ __forceinline__ long long llround(const RevWide<T>& x) { return ::llround(x.v); }
template <typename T> __device__ __forceinline__ long lround(const RevWide<T>& x) { return ::lround(x.v); }
template <typename T> __device__ __forceinline__ RevWide<T> ldexp(const RevWide<T>& x, int n) { double sc = ::ldexp(1.0, n); return rw_unary(x, ::ldexp(x.v, n), sc); }
template <typename T> __device__ __forceinline__ RevWide<T> scalbn(const RevWide<T>& x, int n) { return ldexp(x, n); }
template <typename T> __device__ __forceinline__ RevWide<T> frexp(const RevWide<T>& x, int* e) { int ev = 0; double m = ::frexp(x.v, &ev); if (e) *e = ev; return rw_unary(x, m, ::ldexp(1.0, -ev)); }
template <typename T> __device__ __forceinline__ RevWide<T> fmod(const RevWide<T>& a, const RevWide<T>& b) { double q = ::trunc(a.v / b.v); return rw_binary(a, b, ::fmod(a.v, b.v), 1.0, -q); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> fmod(const RevWide<T>& a, U b) { return fmod(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> fmod(U a, const RevWide<T>& b) { return fmod(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> remainder(const RevWide<T>& a, const RevWide<T>& b) { double q = ::rint(a.v / b.v); return rw_binary(a, b, ::remainder(a.v, b.v), 1.0, -q); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> remainder(const RevWide<T>& a, U b) { return remainder(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevWide<T> remainder(U a, const RevWide<T>& b) { return remainder(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ int __double2int_rn(const RevWide<T>& x) { return ::__double2int_rn(x.v); }
template <typename T> __device__ __forceinline__ int __double2int_rz(const RevWide<T>& x) { return ::__double2int_rz(x.v); }
template <typename T> __device__ __forceinline__ long long __double2ll_rn(const RevWide<T>& x) { return ::__double2ll_rn(x.v); }



template <typename T> __device__ __forceinline__ long long __double_as_longlong(const RevWide<T>& x) { return ::__double_as_longlong(x.v); }

template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevVar<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevWide<T>& x) { return x; }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevInOutRef<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen(const RevOutRef<T>& x) { return RevWide<T>(x); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow_ad(const RevWide<T>& x) { return RevVar<T>(x); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow_ad(const RevVar<T>& x) { return x; }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> ad_narrow_ad(U s) { return RevVar<T>(static_cast<T>(s)); }

} // namespace ad

namespace ad {

// Wave 2: __fmaf_rn / __fma_rn for RevWide<T> and mixed ref/wide/scalar operands
template <typename T> __device__ __forceinline__ RevWide<T> __fmaf_rn(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }
template <typename T> __device__ __forceinline__ RevWide<T> __fma_rn(const RevWide<T>& a, const RevWide<T>& b, const RevWide<T>& c) { return a * b + c; }

template <typename A, typename B, typename C,
          typename = typename enable_if<!(is_arith<A>::value && is_arith<B>::value && is_arith<C>::value)>::type>
__device__ __host__ __forceinline__ auto __fmaf_rn(const A& a, const B& b, const C& c) -> decltype(a * b + c) {
    return a * b + c;
}
template <typename A, typename B, typename C,
          typename = typename enable_if<!(is_arith<A>::value && is_arith<B>::value && is_arith<C>::value)>::type>
__device__ __host__ __forceinline__ auto __fma_rn(const A& a, const B& b, const C& c) -> decltype(a * b + c) {
    return a * b + c;
}

// Wave 2: RevWide<T> predicates & hypot
template <typename T> __device__ __forceinline__ bool isfinite(const RevWide<T>& x) { return ::isfinite(x.v); }
template <typename T> __device__ __forceinline__ bool isnan(const RevWide<T>& x)    { return ::isnan(x.v); }
template <typename T> __device__ __forceinline__ bool isinf(const RevWide<T>& x)    { return ::isinf(x.v); }
template <typename T> __device__ __forceinline__ bool signbit(const RevWide<T>& x)  { return ::signbit(x.v) != 0; }

template <typename T>
__device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, const RevWide<T>& b) {
    double v = ::hypot(a.v, b.v);
    return rw_binary(a, b, v, v > 0.0 ? a.v / v : 0.0, v > 0.0 ? b.v / v : 0.0);
}
template <typename T> __device__ __forceinline__ RevWide<T> hypotf(const RevWide<T>& a, const RevWide<T>& b) { return hypot(a, b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, U b) { return hypot(a, RevWide<T>(b)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> hypot(U a, const RevWide<T>& b) { return hypot(RevWide<T>(a), b); }
template <typename T> __device__ __forceinline__ RevWide<T> hypot(const RevWide<T>& a, const RevVar<T>& b) { return hypot(a, RevWide<T>(b)); }
template <typename T> __device__ __forceinline__ RevWide<T> hypot(const RevVar<T>& a, const RevWide<T>& b) { return hypot(RevWide<T>(a), b); }

#endif
// Wave 2: Mixed-operand __dadd_rn / __dsub_rn / __dmul_rn / __ddiv_rn for Dual<double> & RevWide<T>
#define AD_WIDE_DRN_MIXED(FN, OP) \
    __device__ __host__ __forceinline__ Dual<double> FN(const Dual<double>& a, const Dual<float>& b) { return a OP ad_widen(b); } \
    __device__ __host__ __forceinline__ Dual<double> FN(const Dual<float>& a, const Dual<double>& b) { return ad_widen(a) OP b; } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> FN(const RevWide<T>& a, U b) { return a OP RevWide<T>(b); } \
    template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> \
    __device__ __forceinline__ RevWide<T> FN(U a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> FN(const RevWide<T>& a, const RevVar<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> FN(const RevVar<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; } \
    template <typename T> __device__ __forceinline__ RevWide<T> FN(const RevWide<T>& a, const RevInOutRef<T>& b) { return a OP RevWide<T>(b); } \
    template <typename T> __device__ __forceinline__ RevWide<T> FN(const RevInOutRef<T>& a, const RevWide<T>& b) { return RevWide<T>(a) OP b; }
AD_WIDE_DRN_MIXED(__dadd_rn, +)
AD_WIDE_DRN_MIXED(__dsub_rn, -)
AD_WIDE_DRN_MIXED(__dmul_rn, *)
AD_WIDE_DRN_MIXED(__ddiv_rn, /)
#undef AD_WIDE_DRN_MIXED

// Mixed Dual<double> / DualInOutRef<float> ops
#define AD_DUAL_WIDE_REF_OP(OP) \
    __device__ __host__ __forceinline__ Dual<double> operator OP(const Dual<double>& a, const DualInOutRef<float>& b) { return a OP ad_widen(b); } \
    __device__ __host__ __forceinline__ Dual<double> operator OP(const DualInOutRef<float>& a, const Dual<double>& b) { return ad_widen(a) OP b; } \
    __device__ __host__ __forceinline__ Dual<double> operator OP(const Dual<double>& a, const DualOutRef<float>& b) { return a OP ad_widen(b); } \
    __device__ __host__ __forceinline__ Dual<double> operator OP(const DualOutRef<float>& a, const Dual<double>& b) { return ad_widen(a) OP b; }
AD_DUAL_WIDE_REF_OP(+)
AD_DUAL_WIDE_REF_OP(-)
AD_DUAL_WIDE_REF_OP(*)
AD_DUAL_WIDE_REF_OP(/)
#undef AD_DUAL_WIDE_REF_OP

} // namespace ad

// ===========================================================================
// Track C2 non-duplicate additions on top of 2b8f78ebe8:
//   ad::is_same, __fdividef, __drcp_rn, RevWide rsqrt/copysign/__frcp_rn,
//   ad_narrow<T>, ad_widen_subnormal, ad_raw_const_ptr, ad_passive_val,
//   and GPUWM_AD_MODE / AD_WIDEN / AD_NARROW / AD_PASSIVE_VAL / AD_RAW_CONST_PTR macros.
// ===========================================================================
namespace ad {

template <typename A, typename B> struct is_same { static constexpr bool value = false; };
template <typename A> struct is_same<A, A> { static constexpr bool value = true; };

template <typename T> __device__ __forceinline__ Dual<T> __fdividef(const Dual<T>& a, const Dual<T>& b) { return a / b; }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ Dual<T> __fdividef(const Dual<T>& a, U b) { return a / Dual<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ Dual<T> __fdividef(U a, const Dual<T>& b) { return Dual<T>(a) / b; }
template <typename T> __device__ __forceinline__ Dual<T> __fdividef(const DualInOutRef<T>& a, const DualInOutRef<T>& b) { return Dual<T>(a) / Dual<T>(b); }
template <typename T> __device__ __forceinline__ Dual<T> __fdividef(const DualInOutRef<T>& a, const Dual<T>& b) { return Dual<T>(a) / b; }
template <typename T> __device__ __forceinline__ Dual<T> __fdividef(const Dual<T>& a, const DualInOutRef<T>& b) { return a / Dual<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ Dual<T> __fdividef(const DualInOutRef<T>& a, U b) { return Dual<T>(a) / Dual<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ Dual<T> __fdividef(U a, const DualInOutRef<T>& b) { return Dual<T>(a) / Dual<T>(b); }

template <typename T> __device__ __forceinline__ RevVar<T> __fdividef(const RevVar<T>& a, const RevVar<T>& b) { return a / b; }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fdividef(const RevVar<T>& a, U b) { return a / RevVar<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fdividef(U a, const RevVar<T>& b) { return RevVar<T>(a) / b; }
template <typename T> __device__ __forceinline__ RevVar<T> __fdividef(const RevInOutRef<T>& a, const RevInOutRef<T>& b) { return RevVar<T>(a) / RevVar<T>(b); }
template <typename T> __device__ __forceinline__ RevVar<T> __fdividef(const RevInOutRef<T>& a, const RevVar<T>& b) { return RevVar<T>(a) / b; }
template <typename T> __device__ __forceinline__ RevVar<T> __fdividef(const RevVar<T>& a, const RevInOutRef<T>& b) { return a / RevVar<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fdividef(const RevInOutRef<T>& a, U b) { return RevVar<T>(a) / RevVar<T>(b); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ RevVar<T> __fdividef(U a, const RevInOutRef<T>& b) { return RevVar<T>(a) / RevVar<T>(b); }

template <typename T> __device__ __forceinline__ Dual<T> __drcp_rn(const Dual<T>& a) { return Dual<T>(T(1)) / a; }
template <typename T> __device__ __forceinline__ RevVar<T> __drcp_rn(const RevVar<T>& a) { return RevVar<T>(T(1)) / a; }
template <typename T> __device__ __forceinline__ RevWide<T> __frcp_rn(const RevWide<T>& a) { return RevWide<T>(1.0) / a; }
template <typename T> __device__ __forceinline__ RevWide<T> __drcp_rn(const RevWide<T>& a) { return RevWide<T>(1.0) / a; }

#ifdef AD_PURE_FP32
template <typename T> __device__ __forceinline__ ad_wide_t_of<T> ad_val(const RevWide<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ RevWide<T> rsqrt(const RevWide<T>& a) {
    using W = ad_wide_t_of<T>;
    W v = p_rsqrt(a.v);
    return rw_unary(a, v, (a.v > W(0)) ? (W(-0.5f) * v / a.v) : W(0));
}
template <typename T> __device__ __forceinline__ RevWide<T> copysign(const RevWide<T>& a, const RevWide<T>& b) {
    using W = ad_wide_t_of<T>;
    W s = (b.v < W(0)) ? W(-1) : W(1);
    W av = p_fabs(a.v);
    W da = (a.v < W(0)) ? -s : s;
    return rw_unary(a, p_copysign(a.v, b.v), (av > W(0)) ? da : W(0));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> copysign(U a, const RevWide<T>& b) { return RevWide<T>(p_copysign(static_cast<ad_wide_t_of<T>>(a), b.v)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> copysign(const RevWide<T>& a, U b) { return copysign(a, RevWide<T>(b)); }
#else
template <typename T> __device__ __forceinline__ double ad_val(const RevWide<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ RevWide<T> rsqrt(const RevWide<T>& a) {
    double v = ::rsqrt(a.v);
    return rw_unary(a, v, (a.v > 0.0) ? (-0.5 * v / a.v) : 0.0);
}
template <typename T> __device__ __forceinline__ RevWide<T> copysign(const RevWide<T>& a, const RevWide<T>& b) {
    double s = (b.v < 0.0) ? -1.0 : 1.0;
    double av = ::fabs(a.v);
    double da = (a.v < 0.0) ? -s : s;
    return rw_unary(a, ::copysign(a.v, b.v), (av > 0.0) ? da : 0.0);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> copysign(U a, const RevWide<T>& b) { return RevWide<T>(::copysign((double)a, b.v)); }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevWide<T> copysign(const RevWide<T>& a, U b) { return copysign(a, RevWide<T>(b)); }
#endif

// Generic ad_narrow<T> (works uniformly in TL and AD)
template <typename T> __device__ __host__ __forceinline__ Dual<T> ad_narrow(const Dual<double>& x) { return Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)); }
template <typename T> __device__ __host__ __forceinline__ Dual<T> ad_narrow(const Dual<float>& x) { return Dual<T>(static_cast<T>(x.v), static_cast<T>(x.d)); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow(const RevWide<T>& x) { return RevVar<T>(static_cast<T>(x.v), x.idx, x.tape); }
template <typename T> __device__ __forceinline__ RevVar<T> ad_narrow(const RevVar<T>& x) { return x; }
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __host__ __forceinline__ T ad_narrow(U x) { return static_cast<T>(x); }

// Subnormal-preserving float->double widening (sf_f2d / noah_f2d pattern)
template <typename T>
__device__ __forceinline__ Dual<double> ad_widen_subnormal(const Dual<T>& x) {
    if constexpr (sizeof(T) == 4) {
        unsigned int ix = __float_as_uint((float)x.v);
        if (((ix >> 23) & 0xffu) == 0u) {
            double v = (double)(ix & 0x7fffffu) * 0x1p-149;
            return Dual<double>((ix & 0x80000000u) ? -v : v, static_cast<double>(x.d));
        }
    }
    return Dual<double>(static_cast<double>(x.v), static_cast<double>(x.d));
}
template <typename T>
__device__ __forceinline__ RevWide<T> ad_widen_subnormal(const RevVar<T>& x) {
    if constexpr (sizeof(T) == 4) {
        unsigned int ix = __float_as_uint((float)x.v);
        if (((ix >> 23) & 0xffu) == 0u) {
            double v = (double)(ix & 0x7fffffu) * 0x1p-149;
            return RevWide<T>((ix & 0x80000000u) ? -v : v, x.idx, x.tape);
        }
    }
    return RevWide<T>(static_cast<double>(x.v), x.idx, x.tape);
}
template <typename T> __device__ __forceinline__ Dual<double> ad_widen_subnormal(const DualInOutRef<T>& x) { return ad_widen_subnormal(Dual<T>(x)); }
template <typename T> __device__ __forceinline__ RevWide<T> ad_widen_subnormal(const RevInOutRef<T>& x) { return ad_widen_subnormal(RevVar<T>(x)); }

template <typename T> __device__ __forceinline__ const T* ad_raw_const_ptr(const DualInPtr<T>& p) { return p.v; }
template <typename T> __device__ __forceinline__ const T* ad_raw_const_ptr(const RevInPtr<T>& p) { return p.v; }
template <typename T> __device__ __forceinline__ const T* ad_raw_const_ptr(const DualInOutPtr<T>& p) { return p.vin; }
template <typename T> __device__ __forceinline__ const T* ad_raw_const_ptr(const RevInOutPtr<T>& p) { return p.vin; }
template <typename T> __device__ __forceinline__ const T* ad_raw_const_ptr(const T* p) { return p; }

#ifdef AD_PURE_FP32
template <typename T> __device__ __forceinline__ ad_wide_t_of<T> ad_passive_val(const RevWide<T>& x) { return x.v; }
#else
template <typename T> __device__ __forceinline__ double ad_passive_val(const RevWide<T>& x) { return x.v; }
#endif
template <typename T> __device__ __forceinline__ T ad_passive_val(const Dual<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ T ad_passive_val(const RevVar<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ T ad_passive_val(const DualInOutRef<T>& x) { return Dual<T>(x).v; }
template <typename T> __device__ __forceinline__ T ad_passive_val(const RevInOutRef<T>& x) { return RevVar<T>(x).v; }
template <typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ U ad_passive_val(U x) { return x; }

} // namespace ad

using ad::__fdividef;
using ad::__expf;
using ad::__powf;
using ad::__double2float_rz;
using ad::__double2float_ru;
using ad::__double2float_rd;
using ad::__float2double_rn;
using ad::__double2int_rn;
using ad::__double2int_rz;
using ad::__float2int_rn;
using ad::__float2int_rz;
using ad::__drcp_rn;
using ad::ad_widen;
using ad::ad_widen_subnormal;
using ad::ad_narrow;
using ad::ad_passive_val;

#define GPUWM_AD_MODE 1
#define AD_WIDEN(x) ad::ad_widen(x)
#define AD_WIDEN_SUBNORMAL(x) ad::ad_widen_subnormal(x)
#define AD_NARROW(x) ad::ad_narrow<ad_scalar_t>(x)
#define AD_PASSIVE_VAL(x) ad::ad_passive_val(x)
#define AD_RAW_CONST_PTR(p) ad::ad_raw_const_ptr(p)
