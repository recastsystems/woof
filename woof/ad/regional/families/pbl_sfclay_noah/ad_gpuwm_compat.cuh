// SPDX-License-Identifier: Apache-2.0
// Support header for the derivative kernels of gpuwm's YSU, revised MM5 surface-layer and Noah kernels.
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// GPUWM compatibility & column-cell RAII header for
// differentiating real gpuwm CUDA kernels with ad::Dual<T> and ad::RevVar<T>.
#pragma once

#include "ad_dual_rev.cuh"

// Exact gpuwm.core.constants.CUDA_DEFINES
#ifndef G
#define G 9.81f
#define RD 287.0f
#define RV 461.6f
#define CP 1004.5f
#define CV 717.5f
#define P0 100000.0f
#define T0 300.0f
#define GAMMA 1.4f
#define RCP 0.2857142857142857f
#define RCV 0.4f
#define RVOVRD 1.6083624362945557f
#define RERADIUS 1.5698587127158556e-07f
#define XLV 2500000.0f
#define SVP1 0.6112f
#define SVP2 17.67f
#define SVP3 29.65f
#define SVPT0 273.15f
#define RHOWATER 1000.0f
#define EP2 0.6217504332755632f
#endif

// IEEE _rn intrinsics mapped to differentiable algebraic operators for AD/TL
#undef FADD
#undef FSUB
#undef FMUL
#undef FDIV
#undef FSQRT
#undef DADD
#undef DSUB
#undef DMUL
#undef DDIV
#define __fadd_rn(a, b) ((a) + (b))
#define __fsub_rn(a, b) ((a) - (b))
#define __fmul_rn(a, b) ((a) * (b))
#define __fdiv_rn(a, b) ((a) / (b))
#define __fsqrt_rn(a)   sqrt(a)
#define FADD(a, b)      ((a) + (b))
#define FSUB(a, b)      ((a) - (b))
#define FMUL(a, b)      ((a) * (b))
#define FDIV(a, b)      ((a) / (b))
#define FSQRT(a)        sqrt(a)
#define DADD(a, b)      ((a) + (b))
#define DSUB(a, b)      ((a) - (b))
#define DMUL(a, b)      ((a) * (b))
#define DDIV(a, b)      ((a) / (b))

namespace ad {

// Differentiable gfk_* wrappers (replacing bit-twiddling glibc_flt32.cuh)
template <typename X>
__device__ __forceinline__ auto gfk_exp(const X& x) -> decltype(exp(x)) { return exp(x); }

template <typename X>
__device__ __forceinline__ auto gfk_log(const X& x) -> decltype(log(x)) { return log(x); }

template <typename A, typename B>
__device__ __forceinline__ auto gfk_pow(const A& a, const B& b) -> decltype(pow(a, b)) { return pow(a, b); }

// Plain-number values for the bit-exact helpers cuda-ad-gen keeps passive
// (sfc_log_zratio, noah_log10f): their derivatives are the generator's own
// overloads, and with AD_REAL=double those overloads take their values from
// the double routines, not from these.
__device__ __forceinline__ float gfk_exp(float x) { return ::expf(x); }
__device__ __forceinline__ float gfk_log(float x) { return ::logf(x); }
__device__ __forceinline__ float gfk_pow(float a, float b) { return ::powf(a, b); }
__device__ __forceinline__ double gfk_exp(double x) { return ::exp(x); }
__device__ __forceinline__ double gfk_log(double x) { return ::log(x); }
__device__ __forceinline__ double gfk_pow(double a, double b) { return ::pow(a, b); }

// Column-local shadow pointer proxies (for exact inout pass-through, RAW, WAW)
template <typename AdT>
struct ColScalarPtr {
    AdT* cell;
    __device__ __forceinline__ AdT& operator[](size_t) const { return *cell; }
};

template <typename AdT>
struct ColSoilPtr {
    AdT* cells;
    size_t plane;
    __device__ __forceinline__ AdT& operator[](size_t i) const { return cells[i / plane]; }
};

// RAII Reverse-Mode column cells (declared AFTER RevSweepGuard so ~ColCell runs BEFORE reverse_sweep!)
template <typename T>
struct ColCellRev2D {
    RevVar<T> val;
    T* vout;
    const T* gy;
    RevTape<T>* tape;
    size_t idx;
    bool active;

    // INOUT constructor
    __device__ __forceinline__ ColCellRev2D(
        const T* vin, T* vo, const T* dout, RevTape<T>* tp, uint32_t arr_id, size_t i, bool act)
        : val(T(0)), vout(vo), gy(dout), tape(tp), idx(i), active(act) {
        if (active && vin) val = tape->input(arr_id, (uint64_t)i, vin[i]);
    }

    // Pure OUT constructor
    __device__ __forceinline__ ColCellRev2D(
        T* vo, const T* dout, RevTape<T>* tp, size_t i, bool act)
        : val(T(0)), vout(vo), gy(dout), tape(tp), idx(i), active(act) {}

    __device__ __forceinline__ ~ColCellRev2D() {
        if (!active) return;
        if (vout) vout[idx] = val.v;
        if (gy && val.idx != AD_NONE) tape->seed(val.idx, gy[idx]);
    }

    __device__ __forceinline__ ColScalarPtr<RevVar<T>> ptr() { return ColScalarPtr<RevVar<T>>{&val}; }
};

template <typename T>
struct ColCellRev4L {
    RevVar<T> vals[4];
    T* vout;
    const T* gy;
    RevTape<T>* tape;
    size_t idx;
    size_t plane;
    bool active;

    __device__ __forceinline__ ColCellRev4L(
        const T* vin, T* vo, const T* dout, RevTape<T>* tp, uint32_t arr_id, size_t i, size_t pl, bool act)
        : vout(vo), gy(dout), tape(tp), idx(i), plane(pl), active(act) {
        if (active && vin) {
            for (int k = 0; k < 4; ++k) {
                size_t off = (size_t)k * plane + idx;
                vals[k] = tape->input(arr_id, (uint64_t)off, vin[off]);
            }
        }
    }

    __device__ __forceinline__ ~ColCellRev4L() {
        if (!active) return;
        for (int k = 0; k < 4; ++k) {
            size_t off = (size_t)k * plane + idx;
            if (vout) vout[off] = vals[k].v;
            if (gy && vals[k].idx != AD_NONE) tape->seed(vals[k].idx, gy[off]);
        }
    }

    __device__ __forceinline__ ColSoilPtr<RevVar<T>> ptr() { return ColSoilPtr<RevVar<T>>{vals, plane}; }
};

// RAII Forward-Mode (Dual) column cells
template <typename T>
struct ColCellDual2D {
    Dual<T> val;
    T* vout;
    T* dout;
    size_t idx;
    bool active;

    // INOUT constructor
    __device__ __forceinline__ ColCellDual2D(
        const T* vin, const T* din, T* vo, T* do_, size_t i, bool act)
        : val(T(0)), vout(vo), dout(do_), idx(i), active(act) {
        if (active && vin) val = Dual<T>(vin[i], din ? din[i] : T(0));
    }

    // Pure OUT constructor
    __device__ __forceinline__ ColCellDual2D(
        T* vo, T* do_, size_t i, bool act)
        : val(T(0)), vout(vo), dout(do_), idx(i), active(act) {}

    __device__ __forceinline__ ~ColCellDual2D() {
        if (!active) return;
        if (vout) vout[idx] = val.v;
        if (dout) dout[idx] = val.d;
    }

    __device__ __forceinline__ ColScalarPtr<Dual<T>> ptr() { return ColScalarPtr<Dual<T>>{&val}; }
};

template <typename T>
struct ColCellDual4L {
    Dual<T> vals[4];
    T* vout;
    T* dout;
    size_t idx;
    size_t plane;
    bool active;

    __device__ __forceinline__ ColCellDual4L(
        const T* vin, const T* din, T* vo, T* do_, size_t i, size_t pl, bool act)
        : vout(vo), dout(do_), idx(i), plane(pl), active(act) {
        if (active && vin) {
            for (int k = 0; k < 4; ++k) {
                size_t off = (size_t)k * plane + idx;
                vals[k] = Dual<T>(vin[off], din ? din[off] : T(0));
            }
        }
    }

    __device__ __forceinline__ ~ColCellDual4L() {
        if (!active) return;
        for (int k = 0; k < 4; ++k) {
            size_t off = (size_t)k * plane + idx;
            if (vout) vout[off] = vals[k].v;
            if (dout) dout[off] = vals[k].d;
        }
    }

    __device__ __forceinline__ ColSoilPtr<Dual<T>> ptr() { return ColSoilPtr<Dual<T>>{vals, plane}; }
};

} // namespace ad

// AD_WIDEN of a plain number (a constant such as Noah's NSIGMA) is a plain
// double: it carries no derivative, and a Dual<double> there would not
// combine with the reverse mode's RevWide.  Everything else widens as the AD
// header widens it.
namespace ad_regional {
template <typename X, typename = typename ad::enable_if<!ad::is_arith<X>::value>::type>
__device__ __forceinline__ auto widen(const X& x) -> decltype(ad::ad_widen(x)) { return ad::ad_widen(x); }
template <typename U, typename = typename ad::enable_if<ad::is_arith<U>::value>::type, typename = void>
__device__ __forceinline__ double widen(U s) { return static_cast<double>(s); }
} // namespace ad_regional
#undef AD_WIDEN
#define AD_WIDEN(x) ::ad_regional::widen(x)

using ad::gfk_exp;
using ad::gfk_log;
using ad::gfk_pow;
