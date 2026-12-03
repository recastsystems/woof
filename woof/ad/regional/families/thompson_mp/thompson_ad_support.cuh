// SPDX-License-Identifier: Apache-2.0
// Support header for the derivative kernels of gpuwm's Thompson microphysics kernels (thompson.cu).
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// Support Header for Thompson MP8 GPU Forward (Dual<double>)
// and Reverse-Mode (RevVar<double>) Automatic Differentiation.
#pragma once
#include "ad_dual_rev.cuh"

#define THOMPSON_NO_EXACT_SHORTCUTS 1
#define THOMPSON_CANONICAL_NAN __int_as_float(0x7fffffff)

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

#define I3(k, j, i, ny, nx) ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))
#define IDX3(k, j, i) I3(k, j, i, ny, nx)

namespace ad {

template <typename T> struct non_deduced { using type = T; };

// The IEEE rounding-mode intrinsics (__fadd_rn, __fsub_rn, __fmul_rn, __fdiv_rn) and min and max
// for Dual<T> and RevVar<T> are the core header's (ad_dual_rev.cuh); this file defined its own
// until the core header gained them, and two definitions do not compile.

// ---------------------------------------------------------------------------
// NullSlot: represents nullptr / (const float*)0 in templated _impl helpers
// ---------------------------------------------------------------------------
template <typename AD>
struct NullSlot {
    mutable AD dummy;
    __device__ __forceinline__ NullSlot() : dummy(0.0) {}
    __device__ __forceinline__ AD& operator[](size_t) const { return dummy; }
    __device__ __forceinline__ bool operator==(const void* p) const { return p == nullptr; }
    __device__ __forceinline__ bool operator!=(const void* p) const { return p != nullptr; }
};

// ---------------------------------------------------------------------------
// ReadPtr: read-only float32 input array -> Dual<double> or RevVar<double>
// ---------------------------------------------------------------------------
template <typename AD> struct ReadPtr;

template <>
struct ReadPtr<Dual<double>> {
    const float* vin;
    const double* din;
    __device__ __forceinline__ Dual<double> operator[](size_t i) const {
        return Dual<double>((double)vin[i], din ? din[i] : 0.0);
    }
    __device__ __forceinline__ bool operator==(const void* p) const { return (vin == nullptr) == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

template <>
struct ReadPtr<RevVar<double>> {
    const float* vin;
    RevTape<double>* tape;
    uint32_t arr_id;
    __device__ __forceinline__ RevVar<double> operator[](size_t i) const {
        return tape->input(arr_id, (uint64_t)i, (double)vin[i]);
    }
    __device__ __forceinline__ bool operator==(const void* p) const { return (vin == nullptr) == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

// PassiveReadPtr: read-only float32 binary mask / non-differentiable array
template <typename AD>
struct PassiveReadPtr {
    const float* vin;
    __device__ __forceinline__ AD operator[](size_t i) const {
        return AD((double)vin[i]);
    }
    __device__ __forceinline__ bool operator==(const void* p) const { return (vin == nullptr) == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

// PassiveOutSlot: write-only binary mask (e.g. micro_columns) that ignores writes in AD/TL
template <typename AD>
struct PassiveOutSlot {
    mutable AD dummy;
    __device__ __forceinline__ PassiveOutSlot() : dummy(0.0) {}
    __device__ __forceinline__ AD& operator[](size_t) const { return dummy; }
    __device__ __forceinline__ bool operator==(const void* p) const { return p != nullptr; }
    __device__ __forceinline__ bool operator!=(const void* p) const { return p == nullptr; }
};

// ---------------------------------------------------------------------------
// PointSlot: single-element RAII mutable slot for pointwise kernels (INOUT or OUT).
// Guarantees:
//  1) Read-after-write reads the latest value + tape node.
//  2) Multiple writes only seed/write the FINAL value ONCE in ~PointSlot().
//  3) Early `return;` or untaken branches automatically pass through input -> output!
//  4) `&slot[idx]` yields `AD*` directly for out-param helpers like bound_ice_number!
// ---------------------------------------------------------------------------
template <typename AD> struct PointSlot;

template <>
struct PointSlot<Dual<double>> {
    Dual<double> val;
    double* dout;
    size_t idx;
    bool active;
    bool is_null;

    __device__ __forceinline__ PointSlot(
        const float* vin, const double* din, double* dout_, size_t idx_, bool active_ = true)
        : val(0.0, 0.0), dout(dout_), idx(idx_), active(active_ && vin != nullptr), is_null(vin == nullptr)
    {
        if (active) {
            val = Dual<double>((double)vin[idx], din ? din[idx] : 0.0);
        }
    }
    __device__ __forceinline__ ~PointSlot() {
        if (active && dout) {
            dout[idx] = val.d;
        }
    }
    __device__ __forceinline__ Dual<double>& operator[](size_t) { return val; }
    __device__ __forceinline__ const Dual<double>& operator[](size_t) const { return val; }
    __device__ __forceinline__ bool operator==(const void* p) const { return is_null == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

template <>
struct PointSlot<RevVar<double>> {
    RevVar<double> val;
    const double* gy;
    RevTape<double>* tape;
    size_t idx;
    bool active;
    bool is_null;

    __device__ __forceinline__ PointSlot(
        const float* vin, const double* gy_, RevTape<double>* tape_, uint32_t arr_id,
        size_t idx_, bool is_inout = true, bool active_ = true)
        : val(0.0), gy(gy_), tape(tape_), idx(idx_), active(active_ && vin != nullptr), is_null(vin == nullptr)
    {
        if (active) {
            if (is_inout) {
                val = tape->input(arr_id, (uint64_t)idx, (double)vin[idx]);
            } else {
                val = RevVar<double>((double)vin[idx]);
            }
        }
    }
    __device__ __forceinline__ ~PointSlot() {
        if (active && gy && val.idx != AD_NONE) {
            tape->seed(val.idx, gy[idx]);
        }
    }
    __device__ __forceinline__ RevVar<double>& operator[](size_t) { return val; }
    __device__ __forceinline__ const RevVar<double>& operator[](size_t) const { return val; }
    __device__ __forceinline__ bool operator==(const void* p) const { return is_null == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

// ---------------------------------------------------------------------------
// ColSlot: per-column RAII mutable slot for 1-thread-per-column kernels (nz <= 64).
// Maps flat 3D index `flat_idx = k * ncol + col` -> `vals[k]` via `flat_idx / ncol`.
// ---------------------------------------------------------------------------
template <typename AD, int KMAX = 64> struct ColSlot;

template <int KMAX>
struct ColSlot<Dual<double>, KMAX> {
    Dual<double> vals[KMAX];
    double* dout;
    size_t col;
    size_t ncol;
    int nz;
    bool is_null;

    __device__ __forceinline__ ColSlot(
        const float* vin, const double* din, double* dout_, size_t col_, size_t ncol_, int nz_)
        : dout(dout_), col(col_), ncol(ncol_), nz(nz_), is_null(vin == nullptr)
    {
        if (!is_null) {
            for (int k = 0; k < nz; ++k) {
                size_t idx = (size_t)k * ncol + col;
                vals[k] = Dual<double>((double)vin[idx], din ? din[idx] : 0.0);
            }
        }
    }
    __device__ __forceinline__ ~ColSlot() {
        if (!is_null && dout) {
            for (int k = 0; k < nz; ++k) {
                size_t idx = (size_t)k * ncol + col;
                dout[idx] = vals[k].d;
            }
        }
    }
    __device__ __forceinline__ Dual<double>& operator[](size_t flat_idx) { return vals[flat_idx / ncol]; }
    __device__ __forceinline__ const Dual<double>& operator[](size_t flat_idx) const { return vals[flat_idx / ncol]; }
    __device__ __forceinline__ bool operator==(const void* p) const { return is_null == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

template <int KMAX>
struct ColSlot<RevVar<double>, KMAX> {
    RevVar<double> vals[KMAX];
    const double* gy;
    RevTape<double>* tape;
    size_t col;
    size_t ncol;
    int nz;
    bool is_null;

    __device__ __forceinline__ ColSlot(
        const float* vin, const double* gy_, RevTape<double>* tape_, uint32_t arr_id,
        size_t col_, size_t ncol_, int nz_, bool is_inout = true)
        : gy(gy_), tape(tape_), col(col_), ncol(ncol_), nz(nz_), is_null(vin == nullptr)
    {
        if (!is_null) {
            for (int k = 0; k < nz; ++k) {
                size_t idx = (size_t)k * ncol + col;
                if (is_inout) {
                    vals[k] = tape->input(arr_id, (uint64_t)idx, (double)vin[idx]);
                } else {
                    vals[k] = RevVar<double>((double)vin[idx]);
                }
            }
        }
    }
    __device__ __forceinline__ ~ColSlot() {
        if (!is_null && gy) {
            for (int k = 0; k < nz; ++k) {
                if (vals[k].idx != AD_NONE) {
                    size_t idx = (size_t)k * ncol + col;
                    tape->seed(vals[k].idx, gy[idx]);
                }
            }
        }
    }
    __device__ __forceinline__ RevVar<double>& operator[](size_t flat_idx) { return vals[flat_idx / ncol]; }
    __device__ __forceinline__ const RevVar<double>& operator[](size_t flat_idx) const { return vals[flat_idx / ncol]; }
    __device__ __forceinline__ bool operator==(const void* p) const { return is_null == (p == nullptr); }
    __device__ __forceinline__ bool operator!=(const void* p) const { return !(*this == p); }
};

} // namespace ad

// Extern C wrapper for deterministic scatter kernel (double precision)
extern "C" __global__ void thompson_ad_deterministic_scatter_f64(
    const ad::RevNode<double>* __restrict__ global_nodes,
    const double* __restrict__ global_adj,
    const uint32_t* __restrict__ thread_n_nodes,
    uint32_t max_nodes,
    size_t n_threads,
    double* const* __restrict__ grad_inputs,
    int n_arrays)
{
    int arr_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (arr_id >= n_arrays) return;
    double* gptr = grad_inputs[arr_id];
    if (!gptr) return;
    for (size_t tid = 0; tid < n_threads; ++tid) {
        uint32_t nn = thread_n_nodes[tid];
        const ad::RevNode<double>* nds = global_nodes + tid * (size_t)max_nodes;
        const double* adjs = global_adj + tid * (size_t)max_nodes;
        for (uint32_t i = 0; i < nn; ++i) {
            if (nds[i].p0 == ad::AD_LEAF_TAG && nds[i].p1 == (uint32_t)arr_id) {
                double a = adjs[i];
                if (a != 0.0) {
                    gptr[nds[i].leaf.global_idx] += a;
                }
            }
        }
    }
}
