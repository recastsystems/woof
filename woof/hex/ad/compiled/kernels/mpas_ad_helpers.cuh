// Derived from gpuwm-hex (MPAS-A v8.4.2) AD Helper Header; carries upstream MPAS BSD-3-Clause notice.
// Provides overloaded mpas_* arithmetic (including DualInOutRef / RevInOutRef),
// native powf AD overloads, and extern "C" deterministic scatter launcher.
#pragma once
#include "ad_dual_rev.cuh"

namespace ad {

// Unwrap DualInOutRef / RevInOutRef proxy references to Dual<T> / RevVar<T>
template <typename T>
__device__ __host__ __forceinline__ const T& ad_unwrap(const T& x) { return x; }
template <typename T>
__device__ __host__ __forceinline__ Dual<T> ad_unwrap(const DualInOutRef<T>& x) { return static_cast<Dual<T>>(x); }
template <typename T>
__device__ __forceinline__ RevVar<T> ad_unwrap(const RevInOutRef<T>& x) { return static_cast<RevVar<T>>(x); }

// Generic mpas_* arithmetic helpers (exact match to MPAS_FTZ_FALLBACK_ENABLED=0)
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_add(const A& a, const B& b) -> decltype(ad_unwrap(a) + ad_unwrap(b)) {
    return ad_unwrap(a) + ad_unwrap(b);
}
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_sub(const A& a, const B& b) -> decltype(ad_unwrap(a) - ad_unwrap(b)) {
    return ad_unwrap(a) - ad_unwrap(b);
}
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_mul(const A& a, const B& b) -> decltype(ad_unwrap(a) * ad_unwrap(b)) {
    return ad_unwrap(a) * ad_unwrap(b);
}
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_div(const A& a, const B& b) -> decltype(ad_unwrap(a) / ad_unwrap(b)) {
    return ad_unwrap(a) / ad_unwrap(b);
}

__device__ __host__ __forceinline__ float mpas_sqrt(float x) { return ::sqrtf(x); }
__device__ __host__ __forceinline__ double mpas_sqrt(double x) { return ::sqrt(x); }
template <typename T>
__device__ __host__ __forceinline__ Dual<T> mpas_sqrt(const Dual<T>& x) { return ad::sqrt(x); }
template <typename T>
__device__ __forceinline__ RevVar<T> mpas_sqrt(const RevVar<T>& x) { return ad::sqrt(x); }
template <typename T>
__device__ __host__ __forceinline__ Dual<T> mpas_sqrt(const DualInOutRef<T>& x) { return ad::sqrt(ad_unwrap(x)); }
template <typename T>
__device__ __forceinline__ RevVar<T> mpas_sqrt(const RevInOutRef<T>& x) { return ad::sqrt(ad_unwrap(x)); }

__device__ __host__ __forceinline__ float mpas_abs(float x) { return ::fabsf(x); }
__device__ __host__ __forceinline__ double mpas_abs(double x) { return ::fabs(x); }
template <typename T>
__device__ __host__ __forceinline__ Dual<T> mpas_abs(const Dual<T>& x) { return ad::fabs(x); }
template <typename T>
__device__ __forceinline__ RevVar<T> mpas_abs(const RevVar<T>& x) { return ad::fabs(x); }
template <typename T>
__device__ __host__ __forceinline__ Dual<T> mpas_abs(const DualInOutRef<T>& x) { return ad::fabs(ad_unwrap(x)); }
template <typename T>
__device__ __forceinline__ RevVar<T> mpas_abs(const RevInOutRef<T>& x) { return ad::fabs(ad_unwrap(x)); }

__device__ __host__ __forceinline__ float mpas_copysign(float a, float b) { return ::copysignf(a, b); }
__device__ __host__ __forceinline__ double mpas_copysign(double a, double b) { return ::copysign(a, b); }
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_copysign(const A& a, const B& b) -> decltype(ad::copysign(ad_unwrap(a), ad_unwrap(b))) {
    return ad::copysign(ad_unwrap(a), ad_unwrap(b));
}

__device__ __host__ __forceinline__ float mpas_min(float a, float b) { return ::fminf(a, b); }
__device__ __host__ __forceinline__ double mpas_min(double a, double b) { return ::fmin(a, b); }
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_min(const A& a, const B& b) -> decltype(ad::fmin(ad_unwrap(a), ad_unwrap(b))) {
    return ad::fmin(ad_unwrap(a), ad_unwrap(b));
}

__device__ __host__ __forceinline__ float mpas_max(float a, float b) { return ::fmaxf(a, b); }
__device__ __host__ __forceinline__ double mpas_max(double a, double b) { return ::fmax(a, b); }
template <typename A, typename B>
__device__ __host__ __forceinline__ auto mpas_max(const A& a, const B& b) -> decltype(ad::fmax(ad_unwrap(a), ad_unwrap(b))) {
    return ad::fmax(ad_unwrap(a), ad_unwrap(b));
}

// Positive-clamp & finite helpers used in cuda_physics_prep_v841
__device__ __forceinline__ bool prep_finite_bits_v841(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u;
}
template <typename T>
__device__ __forceinline__ bool prep_finite_bits_v841(const Dual<T>& x) {
    return ::isfinite(x.v);
}
template <typename T>
__device__ __forceinline__ bool prep_finite_bits_v841(const RevVar<T>& x) {
    return ::isfinite(x.v);
}

// IEEE f32<->f64 helper shims for recover_cells_f32 fallback branch
__device__ __forceinline__ double mpas_f32_to_f64_ieee(float x) { return (double)x; }
template <typename T>
__device__ __forceinline__ Dual<T> mpas_f32_to_f64_ieee(const Dual<T>& x) { return x; }
template <typename T>
__device__ __forceinline__ RevVar<T> mpas_f32_to_f64_ieee(const RevVar<T>& x) { return x; }

template <typename T>
__device__ __forceinline__ Dual<T> __double2float_rn(const Dual<T>& x) { return x; }
template <typename T>
__device__ __forceinline__ RevVar<T> __double2float_rn(const RevVar<T>& x) { return x; }

} // namespace ad

// Extern "C" deterministic scatter kernel launcher for CuPy
extern "C" __global__ void ad_deterministic_scatter_f32(
    const ad::RevNode<float>* global_nodes,
    const float* global_adj,
    const uint32_t* thread_n_nodes,
    uint32_t max_nodes,
    size_t n_threads,
    float* const* grad_inputs,
    int n_arrays)
{
    int arr_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (arr_id >= n_arrays) return;
    float* gptr = grad_inputs[arr_id];
    if (!gptr) return;
    for (size_t tid = 0; tid < n_threads; ++tid) {
        uint32_t nn = thread_n_nodes[tid];
        const ad::RevNode<float>* nds = global_nodes + tid * (size_t)max_nodes;
        const float* adjs = global_adj + tid * (size_t)max_nodes;
        for (uint32_t i = 0; i < nn; ++i) {
            if (nds[i].p0 == ad::AD_LEAF_TAG && nds[i].p1 == (uint32_t)arr_id) {
                float a = adjs[i];
                if (a != 0.0f) {
                    gptr[nds[i].leaf.global_idx] += a;
                }
            }
        }
    }
}
