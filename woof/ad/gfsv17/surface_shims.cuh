// SPDX-License-Identifier: Apache-2.0
// gpuwm.ad.gfsv17.surface: what the GFS v17 surface kernels need to run on the derivative types.
//
// The twins of the GFS surface group are the forward kernels themselves, compiled a second time
// with T = ad::Dual<double> (tangent-linear) and T = ad::RevVar<double> (adjoint, per-thread tape),
// the operator-overloading types of gpuwm/ad/headers/ad_dual_rev.cuh.  The forward writes its
// arithmetic through correctly rounded primitives (sm_add, sm_mul, ... of satmedmf_common.cuh) and
// the funcphys fpvs table; this file gives those primitives for the derivative types.  Each one
// evaluates its value with the forward's own binary64 primitive (so the recorded trajectory is the
// forward's, word for word) and carries the exact derivative of that primitive.  Branches (the
// stability regime, the surface-loop flags, ice melt, limiters, table bins) are taken on the
// values, so the derivative is the one of the branch the forward took (the house treatment of
// switches: exact-against-held.md).  Nothing here is read by a forecast.
#pragma once

namespace ad {

template <typename A> struct gfsad_is_ad { static constexpr bool value = false; };
template <typename T> struct gfsad_is_ad<Dual<T>> { static constexpr bool value = true; };
template <typename T> struct gfsad_is_ad<RevVar<T>> { static constexpr bool value = true; };

template <typename A, typename B, bool AAD = gfsad_is_ad<A>::value> struct gfsad_common { using type = A; };
template <typename A, typename B> struct gfsad_common<A, B, false> { using type = B; };

__device__ __forceinline__ double gfsad_v(double x) { return x; }
__device__ __forceinline__ float gfsad_v(float x) { return x; }
template <typename T> __device__ __forceinline__ T gfsad_v(const Dual<T>& x) { return x.v; }
template <typename T> __device__ __forceinline__ T gfsad_v(const RevVar<T>& x) { return x.v; }

// one-argument result: value v, partial w
template <typename T> __device__ __forceinline__ Dual<T> gfsad_mk1(const Dual<T>& x, T v, T w) {
    return Dual<T>(v, x.d != T(0) ? w * x.d : T(0));
}
template <typename T> __device__ __forceinline__ RevVar<T> gfsad_mk1(const RevVar<T>& x, T v, T w) {
    if (x.tape == nullptr || x.idx == AD_NONE) return RevVar<T>(v);
    return RevVar<T>(v, x.tape->push_unary(x.idx, w), x.tape);
}
// two-argument result: value v, partials wx, wy
template <typename T> __device__ __forceinline__ Dual<T> gfsad_mk2(const Dual<T>& x, const Dual<T>& y, T v, T wx, T wy) {
    const T a = x.d != T(0) ? wx * x.d : T(0);
    const T b = y.d != T(0) ? wy * y.d : T(0);
    return Dual<T>(v, a + b);
}
template <typename T> __device__ __forceinline__ RevVar<T> gfsad_mk2(const RevVar<T>& x, const RevVar<T>& y, T v, T wx, T wy) {
    RevTape<T>* t = x.tape != nullptr ? x.tape : y.tape;
    if (t == nullptr) return RevVar<T>(v);
    const bool ax = x.idx != AD_NONE, ay = y.idx != AD_NONE;
    if (!ax && !ay) return RevVar<T>(v);
    return RevVar<T>(v, t->push_binary(x.idx, y.idx, ax ? wx : T(0), ay ? wy : T(0)), t);
}

#ifndef GFSAD_NO_SM
#ifdef AD_PURE_FP32
#define GFSAD_BIN(NAME, VAL, WX, WY)                                                                   \
template <typename A, typename B,                                                                     \
          typename = typename enable_if<gfsad_is_ad<A>::value || gfsad_is_ad<B>::value>::type>        \
__device__ __forceinline__ typename gfsad_common<A, B>::type NAME(const A& a, const B& b) {           \
    using R = typename gfsad_common<A, B>::type;                                                      \
    const R ra(a), rb(b);                                                                             \
    const float x = (float)gfsad_v(ra), y = (float)gfsad_v(rb);                                       \
    const float v = (float)(VAL);                                                                     \
    return gfsad_mk2(ra, rb, v, (float)(WX), (float)(WY));                                            \
}
GFSAD_BIN(sm_add, (x + y), 1.0f, 1.0f)
GFSAD_BIN(sm_sub, (x - y), 1.0f, -1.0f)
GFSAD_BIN(sm_mul, (x * y), y, x)
GFSAD_BIN(sm_div, (x / y), (y != 0.0f ? 1.0f / y : 0.0f), (y != 0.0f ? -(v / y) : 0.0f))
GFSAD_BIN(sm_pow, ::powf(x, y), (y == 0.0f ? 0.0f : y * ::powf(x, y - 1.0f)), (x > 0.0f ? v * ::logf(x) : 0.0f))
#undef GFSAD_BIN

#define GFSAD_UN(NAME, VAL, W)                                                                         \
template <typename A, typename = typename enable_if<gfsad_is_ad<A>::value>::type>                     \
__device__ __forceinline__ A NAME(const A& a) {                                                       \
    const float x = (float)gfsad_v(a);                                                                \
    const float v = (float)(VAL);                                                                     \
    return gfsad_mk1(a, v, (float)(W));                                                               \
}
GFSAD_UN(sm_sqrt, ::sqrtf(x), (v > 0.0f ? 0.5f / v : 0.0f))
GFSAD_UN(sm_exp, ::expf(x), v)
GFSAD_UN(sm_log, ::logf(x), (x > 0.0f ? 1.0f / x : 0.0f))
GFSAD_UN(sm_abs, ::fabsf(x), (x < 0.0f ? -1.0f : 1.0f))
#undef GFSAD_UN

using ::sm_add; using ::sm_sub; using ::sm_mul; using ::sm_div; using ::sm_pow;
using ::sm_sqrt; using ::sm_exp; using ::sm_log; using ::sm_abs;

template <typename A>
__device__ __forceinline__ A gfsad_fpvs(const A& t, const double* table) {
    const A xj = ::sm_min(::sm_max(sm_add(-8999.0f, sm_mul(50.0f, t)), A(1.0f)), A(7501.0f));
    int jx = (int)gfsad_v(xj);
    if (jx < 1) jx = 1;
    if (jx > 7500) jx = 7500;
    const float t0 = (float)table[jx - 1];
    const float t1 = (float)table[jx];
    return sm_add(t0, sm_mul(sm_sub(xj, (float)jx), (t1 - t0)));
}
#else
#define GFSAD_BIN(NAME, VAL, WX, WY)                                                                   \
template <typename A, typename B,                                                                     \
          typename = typename enable_if<gfsad_is_ad<A>::value || gfsad_is_ad<B>::value>::type>        \
__device__ __forceinline__ typename gfsad_common<A, B>::type NAME(const A& a, const B& b) {           \
    using R = typename gfsad_common<A, B>::type;                                                      \
    const R ra(a), rb(b);                                                                             \
    const double x = gfsad_v(ra), y = gfsad_v(rb);                                                    \
    const double v = (VAL);                                                                           \
    return gfsad_mk2(ra, rb, v, (double)(WX), (double)(WY));                                          \
}
GFSAD_BIN(sm_add, ::sm_add(x, y), 1.0, 1.0)
GFSAD_BIN(sm_sub, ::sm_sub(x, y), 1.0, -1.0)
GFSAD_BIN(sm_mul, ::sm_mul(x, y), y, x)
GFSAD_BIN(sm_div, ::sm_div(x, y), (y != 0.0 ? 1.0 / y : 0.0), (y != 0.0 ? -(v / y) : 0.0))
// d(x^y): y x^(y-1) and x^y log x (the second only where x > 0; GFS raises only positive bases)
GFSAD_BIN(sm_pow, ::sm_pow(x, y), (y == 0.0 ? 0.0 : y * ::sm_pow(x, y - 1.0)), (x > 0.0 ? v * ::sm_log(x) : 0.0))
#undef GFSAD_BIN

#define GFSAD_UN(NAME, VAL, W)                                                                         \
template <typename A, typename = typename enable_if<gfsad_is_ad<A>::value>::type>                     \
__device__ __forceinline__ A NAME(const A& a) {                                                       \
    const double x = gfsad_v(a);                                                                      \
    const double v = (VAL);                                                                           \
    return gfsad_mk1(a, v, (double)(W));                                                              \
}
GFSAD_UN(sm_sqrt, ::sm_sqrt(x), (v > 0.0 ? 0.5 / v : 0.0))
GFSAD_UN(sm_exp, ::sm_exp(x), v)
GFSAD_UN(sm_log, ::sm_log(x), (x > 0.0 ? 1.0 / x : 0.0))
GFSAD_UN(sm_abs, ::sm_abs(x), (x < 0.0 ? -1.0 : 1.0))
#undef GFSAD_UN

// The global binary64 primitives stay visible beside the ones above inside namespace ad.
using ::sm_add; using ::sm_sub; using ::sm_mul; using ::sm_div; using ::sm_pow;
using ::sm_sqrt; using ::sm_exp; using ::sm_log; using ::sm_abs;

// funcphys fpvs exactly as satmedmf_common.cuh's sm_fpvs writes it, on a derivative type: the bin is
// held, the interpolation weight carries the derivative (the slope of the table in that bin).
template <typename A>
__device__ __forceinline__ A gfsad_fpvs(const A& t, const double* table) {
    const A xj = ::sm_min(::sm_max(sm_add(-8999., sm_mul(50., t)), A(1.)), A(7501.));
    const int jx = (int)::sm_min(xj, A(7500.));
    return sm_add(table[jx - 1], sm_mul(sm_sub(xj, (double)jx), ::sm_sub(table[jx], table[jx - 1])));
}
#endif
#endif  // GFSAD_NO_SM

}  // namespace ad
