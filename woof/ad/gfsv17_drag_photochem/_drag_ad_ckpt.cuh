// SPDX-License-Identifier: Apache-2.0
// Checkpointed partial-sweep helpers for GFS v17 drag adjoint kernels.
// Uses public RevTape<T> fields without modifying gpuwm/ad/headers/ad_dual_rev.cuh.
#pragma once

namespace drag_ad_ckpt {

static constexpr uint32_t AD_CKPT_TAG = 0xFFFFFFFCu;
static_assert(sizeof(ad::RevVar<double>) == 24, "RevVar<double> expected to be 24 bytes");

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
}

template <typename T>
__device__ __forceinline__ T read_adj(const ad::RevTape<T>& tape, uint32_t idx) {
    if (idx == ad::AD_NONE || idx >= tape.n_nodes) return T(0);
#ifdef AD_TAPE_SOA
    return static_cast<T>(tape.adj_arr[(size_t)idx * tape.stride + tape.tid]);
#else
    return static_cast<T>(tape.adj_lane[(size_t)idx * AD_NODE_STRIDE]);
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
}

template <typename T>
__device__ __forceinline__ void record_peak(ad::RevTape<T>& tape, uint32_t local_peak) {
    if (tape.n_nodes > local_peak) local_peak = tape.n_nodes;
    if (tape.thread_n_nodes_slot) *tape.thread_n_nodes_slot = local_peak;
    if (tape.peak_nodes && local_peak > 0u) atomicMax(tape.peak_nodes, local_peak);
}

} // namespace drag_ad_ckpt
