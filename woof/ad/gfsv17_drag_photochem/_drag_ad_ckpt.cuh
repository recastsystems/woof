// SPDX-License-Identifier: Apache-2.0
// Checkpointed partial-sweep helpers for GFS v17 drag adjoint kernels.
// Uses public RevTape<T> fields without modifying gpuwm/ad/headers/ad_dual_rev.cuh.
#pragma once

namespace drag_ad_ckpt {


template <typename T>
__device__ __forceinline__ T sin_small(T x) {
#ifdef AD_PURE_FP32
    if constexpr (sizeof(T) == 4) return ::__sinf(x);
#endif
    return ::sin(x);
}

template <typename T>
__device__ __forceinline__ T rsqrt_fast(T x) {
#ifdef AD_PURE_FP32
    if constexpr (sizeof(T) == 4) return 1.0f / ::sqrtf(x);
#endif
    return T(1) / ::sqrt(x);
}

template <typename T>
__device__ __forceinline__ T exp_fast(T x) {
#ifdef AD_PURE_FP32
    if constexpr (sizeof(T) == 4) return ::expf(x);
#endif
    return ::exp(x);
}

template <typename T>
__device__ __forceinline__ T div_fast(T a, T b) {
    return a / b;
}

static constexpr uint32_t AD_CKPT_TAG = 0xFFFFFFFCu;
static_assert(sizeof(ad::RevVar<double>) == 24 && sizeof(ad::RevVar<float>) == 16, "RevVar layout");

template <typename T>
__device__ __noinline__ ad::RevVar<T> ckpt_var(ad::RevTape<T>& tape, T val) {
#ifdef AD_TAPE_SOA
    if (!tape.p0_arr || tape.n_nodes >= tape.max_nodes) {
        if (tape.overflow) atomicExch(tape.overflow, 1);
        return ad::RevVar<T>(val, ad::AD_NONE, &tape);
    }
    const uint32_t id = tape.n_nodes++;
    const size_t pos = (size_t)id * tape.stride + tape.tid;
    tape.p0_arr[pos] = AD_CKPT_TAG;
    tape.p1_arr[pos] = ad::AD_NONE;
    tape.adj_arr[pos] = typename ad::RevTape<T>::TapeT(0);
    return ad::RevVar<T>(val, id, &tape);
#else
#ifdef AD_COMPACT_TAPE16
    if (!tape.nodes_lane || tape.n_nodes >= tape.max_nodes || tape.n_nodes >= ad::AD16_MAX_NODE) {
        if (tape.overflow) atomicExch(tape.overflow, 1);
        return ad::RevVar<T>(val, ad::AD_NONE, &tape);
    }
    const uint32_t id = tape.n_nodes++;
    const uint32_t p01 = static_cast<uint32_t>(ad::AD16_CKPT) | (static_cast<uint32_t>(ad::AD16_NONE) << 16);
    tape.store_compact(id, p01, 0u, 0u);
    return ad::RevVar<T>(val, id, &tape);
#else
    if (!tape.nodes_lane || tape.n_nodes >= tape.max_nodes) {
        if (tape.overflow) atomicExch(tape.overflow, 1);
        return ad::RevVar<T>(val, ad::AD_NONE, &tape);
    }
    const uint32_t id = tape.n_nodes++;
    ad::RevNode<T> nd;
    nd.p0 = AD_CKPT_TAG;
    nd.p1 = ad::AD_NONE;
    nd.leaf.global_idx = 0ull;
    tape.store_node(id, nd);
    return ad::RevVar<T>(val, id, &tape);
#endif
#endif
}

template <typename T>
__device__ __forceinline__ T read_adj(const ad::RevTape<T>& tape, uint32_t idx) {
    if (idx == ad::AD_NONE || idx >= tape.n_nodes) return T(0);
#ifdef AD_TAPE_SOA
    return static_cast<T>(tape.adj_arr[(size_t)idx * tape.stride + tape.tid]);
#else
#ifdef AD_COMPACT_TAPE16
    return static_cast<T>(reinterpret_cast<const float*>(tape.nodes_lane + AD_TAPE_OFF(idx))[3]);
#else
    return static_cast<T>(tape.adj_lane[(size_t)idx * AD_NODE_STRIDE]);
#endif
#endif
}

template <typename T>
__device__ __noinline__ void sweep_to(
    ad::RevTape<T>& tape,
    uint32_t mark,
    T* const* grad_inputs,
    bool use_atomic,
    uint32_t& local_peak)
{
    if (tape.n_nodes > local_peak) local_peak = tape.n_nodes;
    if (tape.overflow && *tape.overflow) return;
#ifdef AD_TAPE_SOA
    if (!tape.p0_arr || !tape.adj_arr) return;
    const size_t st = tape.stride;
    const size_t t = tape.tid;
    using TapeT = typename ad::RevTape<T>::TapeT;
    for (int i = (int)tape.n_nodes - 1; i >= (int)mark; --i) {
        const size_t pos = (size_t)i * st + t;
        const TapeT a = tape.adj_arr[pos];
        if (a == TapeT(0)) continue;
        const uint32_t p0 = tape.p0_arr[pos];
        if (p0 == AD_CKPT_TAG || p0 == ad::AD_STORE_TAG) continue;
        const uint32_t p1 = tape.p1_arr[pos];
        if (p0 == ad::AD_LEAF_TAG) {
            if (grad_inputs) {
                T* gptr = grad_inputs[p1];
                if (gptr) {
                    uint64_t gidx;
                    if constexpr (sizeof(TapeT) >= 8) {
                        gidx = reinterpret_cast<const uint64_t*>(tape.w0_arr)[pos];
                    } else {
                        gidx = static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(tape.w0_arr)[pos])
                             | (static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(tape.w1_arr)[pos]) << 32);
                    }
                    const T aval = static_cast<T>(a);
                    if (use_atomic) ad::ad_atomic_add(&gptr[gidx], aval);
                    else gptr[gidx] += aval;
                }
            }
        } else {
            if (p0 != ad::AD_NONE) {
                const TapeT w0 = tape.w0_arr[pos];
                if (w0 != TapeT(0)) tape.adj_arr[(size_t)p0 * st + t] += a * w0;
            }
            if (p1 != ad::AD_NONE) {
                const TapeT w1 = tape.w1_arr[pos];
                if (w1 != TapeT(0)) tape.adj_arr[(size_t)p1 * st + t] += a * w1;
            }
        }
    }
#else
#ifdef AD_COMPACT_TAPE16
    if (!tape.nodes_lane) return;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    auto _step = [&](int i, const uint4& raw) {
        const float c_in = c0;
        const float a = __uint_as_float(raw.w) + c_in;
        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = c5; c5 = c6; c6 = c7; c7 = 0.0f;
        if (a == 0.0f) return;
        const unsigned short p0 = static_cast<unsigned short>(raw.x & 0xFFFFu);
        const unsigned short p1 = static_cast<unsigned short>(raw.x >> 16);
        if (p0 == ad::AD16_CKPT) {
            if (c_in != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(i))[3] = a;
            return;
        }
        if (p0 == ad::AD16_STORE) return;
        if (p0 == ad::AD16_LEAF) {
            if (grad_inputs) {
                T* gptr = grad_inputs[p1];
                if (gptr) {
                    const uint64_t gidx = static_cast<uint64_t>(raw.y) | (static_cast<uint64_t>(raw.z) << 32);
                    const T aval = static_cast<T>(a);
                    if (use_atomic) ad::ad_atomic_add(&gptr[gidx], aval);
                    else gptr[gidx] += aval;
                }
            }
        } else {
            if (p0 != ad::AD16_NONE) {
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
                else reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(p0))[3] += v0;
            }
            if (p1 != ad::AD16_NONE) {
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
                else reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(p1))[3] += v1;
            }
        }
    };
    int i = (int)tape.n_nodes - 1;
    const int imark = (int)mark;
    for (; i >= imark && ((i & 7) != 7); --i) {
        _step(i, *reinterpret_cast<const uint4*>(tape.nodes_lane + AD_TAPE_OFF(i)));
    }
    for (; i >= imark + 7; i -= 8) {
        const ad::RevNode<T>* base = tape.nodes_lane + AD_TAPE_OFF(i - 7);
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
    for (; i >= imark; --i) {
        _step(i, *reinterpret_cast<const uint4*>(tape.nodes_lane + AD_TAPE_OFF(i)));
    }
    if (mark >= 1u && c0 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 1u))[3] += c0;
    if (mark >= 2u && c1 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 2u))[3] += c1;
    if (mark >= 3u && c2 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 3u))[3] += c2;
    if (mark >= 4u && c3 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 4u))[3] += c3;
    if (mark >= 5u && c4 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 5u))[3] += c4;
    if (mark >= 6u && c5 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 6u))[3] += c5;
    if (mark >= 7u && c6 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 7u))[3] += c6;
    if (mark >= 8u && c7 != 0.0f) reinterpret_cast<float*>(tape.nodes_lane + AD_TAPE_OFF(mark - 8u))[3] += c7;
#else
    if (!tape.nodes_lane || !tape.adj_lane) return;
    using TapeT = typename ad::RevTape<T>::TapeT;
    for (int i = (int)tape.n_nodes - 1; i >= (int)mark; --i) {
        const size_t off = (size_t)i * AD_NODE_STRIDE;
        const TapeT a = tape.adj_lane[off];
        if (a == TapeT(0)) continue;
        const ad::RevNode<T> nd = tape.load_node((uint32_t)i);
        if (nd.p0 == AD_CKPT_TAG || nd.p0 == ad::AD_STORE_TAG) continue;
        if (nd.p0 == ad::AD_LEAF_TAG) {
            if (grad_inputs) {
                T* gptr = grad_inputs[nd.p1];
                if (gptr) {
                    const T aval = static_cast<T>(a);
                    if (use_atomic) ad::ad_atomic_add(&gptr[nd.leaf.global_idx], aval);
                    else gptr[nd.leaf.global_idx] += aval;
                }
            }
        } else {
            if (nd.p0 != ad::AD_NONE && nd.op.w0 != TapeT(0))
                tape.adj_lane[(size_t)nd.p0 * AD_NODE_STRIDE] += a * nd.op.w0;
            if (nd.p1 != ad::AD_NONE && nd.op.w1 != TapeT(0))
                tape.adj_lane[(size_t)nd.p1 * AD_NODE_STRIDE] += a * nd.op.w1;
        }
    }
#endif
#endif
}

template <typename T>
__device__ __forceinline__ void record_peak(ad::RevTape<T>& tape, uint32_t local_peak) {
    if (tape.n_nodes > local_peak) local_peak = tape.n_nodes;
    if (tape.thread_n_nodes_slot) *tape.thread_n_nodes_slot = local_peak;
    if (tape.peak_nodes && local_peak > 0u) atomicMax(tape.peak_nodes, local_peak);
}

} // namespace drag_ad_ckpt
