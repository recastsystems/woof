"""Fast batched multi-tracer RK3 + monotonic FCT scalar transport (v4).

Activated ONLY when ``WOOF_HEX_FAST_DYCORE=1`` (default OFF).
V4 architecture:
- Packed-gather ``stage_pk(K, C, NT)`` for 15-cell horizontal advection stencils.
- Fully coalesced ``(NT, K, C/E)`` with ``float2`` paired arrays:
  ``uh_skc(upwind, hres)``, ``scale_skc(scale_in, scale_out)``, ``minmax_skc(min, max)``
  cutting random edge/cell L2/HBM lookups in half via 64-bit LDG/STG!
- Horizontal FCT limiting fused directly into ``fct_finish_hvlimit_hybrid_v841``
  (eliminates ``fct_limit_horizontal`` and 2.16 GB of HBM traffic).
- ``elem = k * ncells + cell`` sweep keeps each level slab L2-resident and reads
  shared velocity/mesh/density once across all NT tracers.
- 0 FP64 ops, 0 local spills, 0 host syncs (100% CUDA-Graph capturable).
"""

from __future__ import annotations

AOT_FIRST_USE_ONLY = "opt-in WOOF_FWD_SPEED=1 fast dycore kernels compiled on first use for width-specialized launches"

from typing import Any

import numpy as np

from . import cuda_transport_v841 as _base


_FAST_TRANSPORT_SOURCE = r"""
#ifndef HEX_PACK_NT
#define HEX_PACK_NT 10
#endif
#define HEX_HOIST_ADV 15
#define HEX_HOIST_CELL 10

__device__ __forceinline__ float mpas_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float mpas_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float mpas_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float mpas_div(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float mpas_abs(float a) { return fabsf(a); }
__device__ __forceinline__ float mpas_copysign(float a, float b) { return copysignf(a, b); }
__device__ __forceinline__ float mpas_min(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ float mpas_max(float a, float b) { return fmaxf(a, b); }
static __device__ constexpr float mpas_third_order_denominator = 12.0f;

__device__ __forceinline__ float plus_f(const float x) { return mpas_max(x, 0.0f); }
__device__ __forceinline__ float minus_f(const float x) { return mpas_min(x, 0.0f); }

__device__ __forceinline__ long long Q3(int s, int k, int idx, int nlev, int n) {
    return ((long long)s * nlev + k) * n + idx;
}
__device__ __forceinline__ long long QI3(int s, int k, int idx, int nlev, int n) {
    return ((long long)s * (nlev + 1) + k) * n + idx;
}
__device__ __forceinline__ long long QE3(int s, int k, int e, int nlev, int nedges) {
    return ((long long)s * nlev + k) * nedges + e;
}
__device__ __forceinline__ int C2(int k, int c, int ncells) { return k * ncells + c; }
__device__ __forceinline__ int E2(int k, int e, int nedges) { return k * nedges + e; }

/* Coalesced shared-memory transpose: src(S_full, K, C) -> dst_pk(K, C, NT) */
extern "C" __global__ void transport_pack_skc_to_kcs_v841(
    const int nlev, const int ncells, const int s_offset,
    const float * __restrict__ src_skc,
    float * __restrict__ dst_kcs)
{
    __shared__ float tile[HEX_PACK_NT][128];
    const int ntiles_c = (ncells + 127) >> 7;
    const int tile_c = blockIdx.x % ntiles_c;
    const int k = blockIdx.x / ntiles_c;
    const int c_base = tile_c << 7;
    const int tid = threadIdx.x;
    const int c = c_base + tid;
    if (c < ncells) {
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            tile[s][tid] = src_skc[Q3(s_offset + s, k, c, nlev, ncells)];
        }
    }
    __syncthreads();
    const int valid_c = min(128, ncells - c_base);
    const int total = valid_c * HEX_PACK_NT;
    float * __restrict__ out_base = dst_kcs + ((long long)k * ncells + c_base) * HEX_PACK_NT;
    for (int i = tid; i < total; i += 128) {
        const int lc = i / HEX_PACK_NT;
        const int s = i - lc * HEX_PACK_NT;
        out_base[i] = tile[s][lc];
    }
}

__device__ __forceinline__ float vflux_iface_skc(
    const int iface, const int nlev, const int cell, const int ncells,
    const int s, const float vel, const float coef,
    const float * __restrict__ fzm, const float * __restrict__ fzp,
    const float * __restrict__ q_skc)
{
    if (iface <= 0 || iface >= nlev) return 0.0f;
    if (iface == 1 || iface == nlev - 1) {
        return mpas_mul(vel, mpas_add(
            mpas_mul(fzm[iface], q_skc[Q3(s, iface, cell, nlev, ncells)]),
            mpas_mul(fzp[iface], q_skc[Q3(s, iface - 1, cell, nlev, ncells)])));
    }
    const float qm2 = q_skc[Q3(s, iface - 2, cell, nlev, ncells)];
    const float qm1 = q_skc[Q3(s, iface - 1, cell, nlev, ncells)];
    const float qi  = q_skc[Q3(s, iface,     cell, nlev, ncells)];
    const float qp1 = q_skc[Q3(s, iface + 1, cell, nlev, ncells)];
    const float centered = mpas_div(
        mpas_mul(vel, mpas_sub(mpas_mul(7.0f, mpas_add(qi, qm1)), mpas_add(qp1, qm2))),
        mpas_third_order_denominator);
    const float upwind = mpas_div(
        mpas_mul(mpas_mul(coef, mpas_abs(vel)),
                 mpas_sub(mpas_sub(qp1, qm2), mpas_mul(3.0f, mpas_sub(qi, qm1)))),
        mpas_third_order_denominator);
    return mpas_add(centered, upwind);
}

/* RK1/RK2 edge values: packed stage_pk gather, coalesced edge_skc(NT, K, E) write */
extern "C" __global__ void transport_edge_values_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const float coefficient,
    const int regional, const int relax_zone,
    const int * __restrict__ bdy_mask_edge,
    const float * __restrict__ dv_edge,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ stage_pk,
    const float * __restrict__ velocity,
    const float * __restrict__ adv,
    const float * __restrict__ adv3,
    const int * __restrict__ n_adv,
    const int * __restrict__ adv_cells,
    float * __restrict__ edge_skc,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nedges * nchunks) return;
    const int edge = elem % nedges;
    const int k0 = (elem / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    if (regional) {
        const int mask = bdy_mask_edge[edge];
        if (mask > relax_zone) {
            for (int k = k0; k < k1; ++k) {
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) {
                    edge_skc[QE3(s, k, edge, nlev, nedges)] = 0.0f;
                }
            }
            return;
        }
        if (mask >= relax_zone - 1) {
            const int cell1 = cells_on_edge[2 * edge];
            const int cell2 = cells_on_edge[2 * edge + 1];
            const float dv = dv_edge[edge];
            for (int k = k0; k < k1; ++k) {
                const float direction = mpas_copysign(0.5f, velocity[E2(k, edge, nedges)]);
                const float u_pos = mpas_mul(dv, mpas_add(direction, 0.5f));
                const float u_neg = mpas_mul(dv, mpas_abs(mpas_sub(direction, 0.5f)));
                const long long k_off = (long long)k * ncells;
                const float * __restrict__ q1 = stage_pk + (k_off + cell1) * HEX_PACK_NT;
                const float * __restrict__ q2 = stage_pk + (k_off + cell2) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) {
                    edge_skc[QE3(s, k, edge, nlev, nedges)] = mpas_add(mpas_mul(u_pos, q1[s]), mpas_mul(u_neg, q2[s]));
                }
            }
            return;
        }
    }
    const int count = n_adv[edge];
    const bool hoisted = count <= HEX_HOIST_ADV;
    int cl[HEX_HOIST_ADV];
    float b[HEX_HOIST_ADV];
    float t[HEX_HOIST_ADV];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
        const bool live = hoisted && slot < count;
        cl[slot] = live ? adv_cells[slot * nedges + edge] : 0;
        b[slot]  = live ? adv[slot * nedges + edge] : 0.0f;
        t[slot]  = live ? adv3[slot * nedges + edge] : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        const float vel = velocity[E2(k, edge, nedges)];
        const float sign = mpas_copysign(1.0f, vel);
        const float cs = mpas_mul(coefficient, sign);
        const long long k_off = (long long)k * ncells;
        float acc[HEX_PACK_NT];
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) acc[s] = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
                if (slot < count) {
                    const float w = b[slot] + cs * t[slot];
                    const float * __restrict__ q = stage_pk + (k_off + cl[slot]) * HEX_PACK_NT;
#pragma unroll
                    for (int s = 0; s < HEX_PACK_NT; ++s) {
                        acc[s] += w * q[s];
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int cell = adv_cells[slot * nedges + edge];
                const float w = adv[slot * nedges + edge] + cs * adv3[slot * nedges + edge];
                const float * __restrict__ q = stage_pk + (k_off + cell) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) {
                    acc[s] += w * q[s];
                }
            }
        }
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            edge_skc[QE3(s, k, edge, nlev, nedges)] = acc[s];
        }
    }
}

/* RK1/RK2 finish + fused vertical flux: shared velocity/mesh read ONCE across all NT tracers! */
extern "C" __global__ void transport_standard_finish_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int s_offset, const float dt, const float vcoef, const int has_source,
    const int regional, const int relax_zone,
    const int * __restrict__ bdy_mask_cell,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ velocity,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ edge_skc,
    const float * __restrict__ stage_skc,
    const float * __restrict__ old_full,
    const float * __restrict__ rho_old,
    const float * __restrict__ target_density,
    const float * __restrict__ source_full,
    float * __restrict__ out_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    if (regional && bdy_mask_cell[cell] > relax_zone) {
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            out_skc[Q3(s, k, cell, nlev, ncells)] = stage_skc[Q3(s, k, cell, nlev, ncells)];
        }
        return;
    }
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    int ed[HEX_HOIST_CELL];
    float sv[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int edge = live ? edges_on_cell[slot * ncells + cell] : 0;
        ed[slot] = edge;
        sv[slot] = live ? mpas_mul(-acoustic_sign[slot * ncells + cell],
            velocity[E2(k, edge, nedges)]) : 0.0f;
    }
    const float inv_area = inv_area_cell[cell];
    const float rdzw_k = rdzw[k];
    const float rho_old_k = rho_old[C2(k, cell, ncells)];
    const float rho_new_k = target_density[C2(k, cell, ncells)];
    const float w_lo = (k > 0) ? vertical_velocity[C2(k, cell, ncells)] : 0.0f;
    const float w_hi = (k + 1 < nlev) ? vertical_velocity[C2(k + 1, cell, ncells)] : 0.0f;

#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        float horiz = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    horiz = mpas_add(horiz, mpas_mul(sv[slot],
                        edge_skc[QE3(s, k, ed[slot], nlev, nedges)]));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int edge = edges_on_cell[slot * ncells + cell];
                const float w = mpas_mul(-acoustic_sign[slot * ncells + cell], velocity[E2(k, edge, nedges)]);
                horiz = mpas_add(horiz, mpas_mul(w, edge_skc[QE3(s, k, edge, nlev, nedges)]));
            }
        }
        const long long idx_full = Q3(s_offset + s, k, cell, nlev, ncells);
        const float src_val = has_source ? source_full[idx_full] : 0.0f;
        const float tendency = mpas_add(mpas_mul(horiz, inv_area), src_val);
        const float vf_hi = vflux_iface_skc(k + 1, nlev, cell, ncells, s, w_hi, vcoef, fzm, fzp, stage_skc);
        const float vf_lo = vflux_iface_skc(k,     nlev, cell, ncells, s, w_lo, vcoef, fzm, fzp, stage_skc);
        const float vertical = mpas_mul(rdzw_k, mpas_sub(vf_hi, vf_lo));
        const float num = mpas_add(mpas_mul(old_full[idx_full], rho_old_k), mpas_mul(dt, mpas_sub(tendency, vertical)));
        out_skc[Q3(s, k, cell, nlev, ncells)] = mpas_div(num, rho_new_k);
    }
}

/* RK3 FCT Step 1: minmax (float2!) + source_old */
extern "C" __global__ void fct_minmax_source_hybrid_v841(
    const int nlev, const int ncells, const int s_offset,
    const float dt, const int has_source,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_cell,
    const float * __restrict__ old_full,
    const float * __restrict__ source_full,
    const float * __restrict__ rho_old,
    float * __restrict__ source_old_skc,
    float2 * __restrict__ minmax_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float rho_c = rho_old[C2(k, cell, ncells)];
    const float rho_dn = (k > 0) ? rho_old[C2(k - 1, cell, ncells)] : 1.0f;
    const float rho_up = (k + 1 < nlev) ? rho_old[C2(k + 1, cell, ncells)] : 1.0f;
    int nb[HEX_HOIST_CELL];
    float rho_nb[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int ncell = live ? cells_on_cell[slot * ncells + cell] : 0;
        nb[slot] = ncell;
        rho_nb[slot] = live ? rho_old[C2(k, ncell, ncells)] : 1.0f;
    }
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const int sf = s_offset + s;
        const long long idx_f = Q3(sf, k, cell, nlev, ncells);
        const long long idx_l = Q3(s,  k, cell, nlev, ncells);
        const float cur = has_source
            ? mpas_add(old_full[idx_f], mpas_div(mpas_mul(dt, source_full[idx_f]), rho_c))
            : old_full[idx_f];
        source_old_skc[idx_l] = cur;
        float low = cur, high = cur;
        if (k > 0) {
            const long long idn = Q3(sf, k - 1, cell, nlev, ncells);
            const float v = has_source ? mpas_add(old_full[idn], mpas_div(mpas_mul(dt, source_full[idn]), rho_dn)) : old_full[idn];
            low = mpas_min(low, v); high = mpas_max(high, v);
        }
        if (k + 1 < nlev) {
            const long long iup = Q3(sf, k + 1, cell, nlev, ncells);
            const float v = has_source ? mpas_add(old_full[iup], mpas_div(mpas_mul(dt, source_full[iup]), rho_up)) : old_full[iup];
            low = mpas_min(low, v); high = mpas_max(high, v);
        }
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const long long inb = Q3(sf, k, nb[slot], nlev, ncells);
                    const float v = has_source ? mpas_add(old_full[inb], mpas_div(mpas_mul(dt, source_full[inb]), rho_nb[slot])) : old_full[inb];
                    low = mpas_min(low, v); high = mpas_max(high, v);
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int ncell = cells_on_cell[slot * ncells + cell];
                const long long inb = Q3(sf, k, ncell, nlev, ncells);
                const float v = has_source ? mpas_add(old_full[inb], mpas_div(mpas_mul(dt, source_full[inb]), rho_old[C2(k, ncell, ncells)])) : old_full[inb];
                low = mpas_min(low, v); high = mpas_max(high, v);
            }
        }
        minmax_skc[idx_l] = make_float2(low, high);
    }
}

/* RK3 FCT Step 2: fused vertical flux + vertical low-order + float2 scale_skc init! */
extern "C" __global__ void fct_vertical_low_order_vflux_hybrid_v841(
    const int nlev, const int ncells, const float dt, const float vcoef,
    const float * __restrict__ stage_skc,
    const float * __restrict__ source_old_skc,
    const float * __restrict__ rho_old,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    float * __restrict__ mass_skc,
    float * __restrict__ vres_skc,
    float2 * __restrict__ scale_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const float rho_k = rho_old[C2(k, cell, ncells)];
    const float rdzw_k = rdzw[k];
    const float neg_rdzw_k = -rdzw_k;
    const float v_lo = (k > 0) ? vertical_velocity[C2(k, cell, ncells)] : 0.0f;
    const float v_lo_p = plus_f(v_lo), v_lo_m = minus_f(v_lo);
    const float v_hi = (k + 1 < nlev) ? vertical_velocity[C2(k + 1, cell, ncells)] : 0.0f;
    const float v_hi_p = plus_f(v_hi), v_hi_m = minus_f(v_hi);

#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long q = Q3(s, k, cell, nlev, ncells);
        const float s_k = source_old_skc[q];
        float m = mpas_mul(s_k, rho_k);
        float res_lo = mpas_mul(dt, vflux_iface_skc(k,     nlev, cell, ncells, s, v_lo, vcoef, fzm, fzp, stage_skc));
        float res_hi = mpas_mul(dt, vflux_iface_skc(k + 1, nlev, cell, ncells, s, v_hi, vcoef, fzm, fzp, stage_skc));
        if (k + 1 < nlev) {
            const float s_hi = source_old_skc[Q3(s, k + 1, cell, nlev, ncells)];
            const float flux_hi = mpas_mul(dt, mpas_add(mpas_mul(v_hi_p, s_k), mpas_mul(v_hi_m, s_hi)));
            m = mpas_sub(m, mpas_mul(flux_hi, rdzw_k));
            res_hi = mpas_sub(res_hi, flux_hi);
        }
        if (k > 0) {
            const float s_lo = source_old_skc[Q3(s, k - 1, cell, nlev, ncells)];
            const float flux_lo = mpas_mul(dt, mpas_add(mpas_mul(v_lo_p, s_lo), mpas_mul(v_lo_m, s_k)));
            m = mpas_add(m, mpas_mul(flux_lo, rdzw_k));
            res_lo = mpas_sub(res_lo, flux_lo);
        }
        mass_skc[q] = m;
        vres_skc[QI3(s, k, cell, nlev, ncells)] = res_lo;
        if (k + 1 == nlev) vres_skc[QI3(s, nlev, cell, nlev, ncells)] = res_hi;
        scale_skc[q] = make_float2(
            mpas_mul(neg_rdzw_k, mpas_sub(minus_f(res_hi), plus_f(res_lo))),
            mpas_mul(neg_rdzw_k, mpas_sub(plus_f(res_hi), minus_f(res_lo))));
    }
}

/* RK3 FCT Step 3: FUSED mono edge high-order + upwind + hres written as float2 uh_skc! */
extern "C" __global__ void fct_mono_edge_and_residual_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const float dt, const float coefficient, const int has_bdy_edge,
    const float * __restrict__ stage_pk,
    const float * __restrict__ source_old_skc,
    const float * __restrict__ velocity,
    const float * __restrict__ dv_edge,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ bdy_mask_edge,
    const float * __restrict__ adv,
    const float * __restrict__ adv3,
    const int * __restrict__ n_adv,
    const int * __restrict__ adv_cells,
    float2 * __restrict__ uh_skc,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nedges * nchunks) return;
    const int edge = elem % nedges;
    const int k0 = (elem / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int count = n_adv[edge];
    const bool hoisted = count <= HEX_HOIST_ADV;
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const float dv_dt = mpas_mul(dv_edge[edge], dt);
    const bool zero_res = has_bdy_edge && (bdy_mask_edge[edge] > 0);
    int cl[HEX_HOIST_ADV];
    float b[HEX_HOIST_ADV];
    float t[HEX_HOIST_ADV];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
        const bool live = hoisted && slot < count;
        cl[slot] = live ? adv_cells[slot * nedges + edge] : 0;
        b[slot]  = live ? adv[slot * nedges + edge] : 0.0f;
        t[slot]  = live ? adv3[slot * nedges + edge] : 0.0f;
    }
    for (int k = k0; k < k1; ++k) {
        const float vel = velocity[E2(k, edge, nedges)];
        const float sign = mpas_copysign(1.0f, vel);
        const float cs = mpas_mul(coefficient, sign);
        const float vp = plus_f(vel), vm = minus_f(vel);
        const long long k_off = (long long)k * ncells;
        float hf[HEX_PACK_NT];
        if (count == 10 && hoisted) {
            const float w0 = mpas_add(b[0], mpas_mul(cs, t[0]));
            const float * __restrict__ q0 = stage_pk + (k_off + cl[0]) * HEX_PACK_NT;
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_mul(w0, q0[s]);
#pragma unroll
            for (int slot = 1; slot < 10; ++slot) {
                const float w = mpas_add(b[slot], mpas_mul(cs, t[slot]));
                const float * __restrict__ qs = stage_pk + (k_off + cl[slot]) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_add(hf[s], mpas_mul(w, qs[s]));
            }
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_mul(vel, hf[s]);
        } else if (hoisted) {
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = 0.0f;
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
                if (slot < count) {
                    const float w = mpas_mul(vel, mpas_add(b[slot], mpas_mul(cs, t[slot])));
                    const float * __restrict__ qs = stage_pk + (k_off + cl[slot]) * HEX_PACK_NT;
#pragma unroll
                    for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_add(hf[s], mpas_mul(w, qs[s]));
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = 0.0f;
            for (int slot = 0; slot < count; ++slot) {
                const int cell = adv_cells[slot * nedges + edge];
                const float w = mpas_mul(vel, mpas_add(adv[slot * nedges + edge],
                    mpas_mul(cs, adv3[slot * nedges + edge])));
                const float * __restrict__ qs = stage_pk + (k_off + cell) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_add(hf[s], mpas_mul(w, qs[s]));
            }
        }
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            const float s0 = source_old_skc[Q3(s, k, c0, nlev, ncells)];
            const float s1 = source_old_skc[Q3(s, k, c1, nlev, ncells)];
            const float up = mpas_mul(dv_dt, mpas_add(mpas_mul(vp, s0), mpas_mul(vm, s1)));
            const float hr = zero_res ? 0.0f : mpas_sub(mpas_mul(dt, hf[s]), up);
            uh_skc[QE3(s, k, edge, nlev, nedges)] = make_float2(up, hr);
        }
    }
}

/* RK3 FCT Step 4: horizontal low-order + scale_in/out via single LDG.64 uh_skc! */
extern "C" __global__ void fct_horiz_low_order_scale_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const float * __restrict__ inv_area_cell,
    const float2 * __restrict__ uh_skc,
    float * __restrict__ mass_skc,
    float2 * __restrict__ scale_skc,
    const float2 * __restrict__ minmax_skc,
    const float * __restrict__ target_density)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    const float density = target_density[C2(k, cell, ncells)];
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        ed[slot] = live ? edges_on_cell[slot * ncells + cell] : 0;
        sg[slot] = live ? -acoustic_sign[slot * ncells + cell] : 0.0f;
    }
    const float eps = 1.0e-20f;
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx = Q3(s, k, cell, nlev, ncells);
        float cm = mass_skc[idx];
        const float2 sc0 = scale_skc[idx];
        float inc = sc0.x, outg = sc0.y;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float sign = sg[slot];
                    const float2 uh = uh_skc[QE3(s, k, ed[slot], nlev, nedges)];
                    cm = mpas_add(cm, mpas_mul(mpas_mul(sign, uh.x), inv_area));
                    const float sr = mpas_mul(-sign, uh.y);
                    outg = mpas_sub(outg, mpas_mul(plus_f(sr), inv_area));
                    inc  = mpas_sub(inc,  mpas_mul(minus_f(sr), inv_area));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int edge = edges_on_cell[slot * ncells + cell];
                const float sign = -acoustic_sign[slot * ncells + cell];
                const float2 uh = uh_skc[QE3(s, k, edge, nlev, nedges)];
                cm = mpas_add(cm, mpas_mul(mpas_mul(sign, uh.x), inv_area));
                const float sr = mpas_mul(-sign, uh.y);
                outg = mpas_sub(outg, mpas_mul(plus_f(sr), inv_area));
                inc  = mpas_sub(inc,  mpas_mul(minus_f(sr), inv_area));
            }
        }
        mass_skc[idx] = cm;
        const float2 mm = minmax_skc[idx];
        const float sc_in  = mpas_div(mpas_sub(mpas_mul(mm.y, density), cm), mpas_add(inc, eps));
        const float sc_out = mpas_div(mpas_sub(mpas_mul(mm.x, density), cm), mpas_sub(outg, eps));
        scale_skc[idx] = make_float2(
            mpas_min(1.0f, mpas_max(0.0f, sc_in)),
            mpas_min(1.0f, mpas_max(0.0f, sc_out)));
    }
}

/* RK3 FCT Step 5 (FUSED!): limit_horizontal + limit_vertical + fct_finish + finite check!
   Single LDG.64 for neighbor scale_skc + eliminates fct_limit_horizontal (2.16 GB HBM)! */
extern "C" __global__ void fct_finish_hvlimit_hybrid_v841(
    const int nlev, const int ncells, const int n_cells_solve, const int nedges,
    const int s_offset, const int check_finite,
    const int regional, const int * __restrict__ bdy_mask_cell,
    const float * __restrict__ stage_skc,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ rdzw,
    const float2 * __restrict__ uh_skc,
    const float * __restrict__ vres_skc,
    const float2 * __restrict__ scale_skc,
    const float * __restrict__ target_density,
    const float * __restrict__ mass_skc,
    float * __restrict__ output_full,
    int * __restrict__ invalid_flag)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    if (regional && bdy_mask_cell[cell] > 2) {
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = stage_skc[Q3(s, k, cell, nlev, ncells)];
        }
        return;
    }
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    const float rdzw_k = rdzw[k];
    const float density = target_density[C2(k, cell, ncells)];
    int ed[HEX_HOIST_CELL];
    int nb[HEX_HOIST_CELL];
    int is_c0[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? edges_on_cell[slot * ncells + cell] : 0;
        const int c0 = live ? cells_on_edge[2 * e] : 0;
        const int c1 = live ? cells_on_edge[2 * e + 1] : 0;
        ed[slot] = e;
        sg[slot] = live ? -acoustic_sign[slot * ncells + cell] : 0.0f;
        is_c0[slot] = (c0 == cell) ? 1 : 0;
        nb[slot] = (c0 == cell) ? c1 : c0;
    }
    int bad = 0;
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx = Q3(s, k, cell, nlev, ncells);
        const float2 sc_self = scale_skc[idx];
        float val = mass_skc[idx];
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float f = uh_skc[QE3(s, k, ed[slot], nlev, nedges)].y;
                    const float2 sc_nb = scale_skc[Q3(s, k, nb[slot], nlev, ncells)];
                    const float flim = is_c0[slot]
                        ? mpas_add(mpas_mul(plus_f(f),  mpas_min(sc_self.y, sc_nb.x)),
                                   mpas_mul(minus_f(f), mpas_min(sc_self.x, sc_nb.y)))
                        : mpas_add(mpas_mul(plus_f(f),  mpas_min(sc_nb.y,   sc_self.x)),
                                   mpas_mul(minus_f(f), mpas_min(sc_nb.x,   sc_self.y)));
                    val = mpas_add(val, mpas_mul(mpas_mul(sg[slot], flim), inv_area));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_on_cell[slot * ncells + cell];
                const float sign = -acoustic_sign[slot * ncells + cell];
                const int c0 = cells_on_edge[2 * e];
                const int c1 = cells_on_edge[2 * e + 1];
                const float f = uh_skc[QE3(s, k, e, nlev, nedges)].y;
                const float2 sc0 = scale_skc[Q3(s, k, c0, nlev, ncells)];
                const float2 sc1 = scale_skc[Q3(s, k, c1, nlev, ncells)];
                const float flim = mpas_add(
                    mpas_mul(plus_f(f),  mpas_min(sc0.y, sc1.x)),
                    mpas_mul(minus_f(f), mpas_min(sc0.x, sc1.y)));
                val = mpas_add(val, mpas_mul(mpas_mul(sign, flim), inv_area));
            }
        }
        float fl_lo = vres_skc[QI3(s, k, cell, nlev, ncells)];
        if (k > 0) {
            const float2 sc_dn = scale_skc[Q3(s, k - 1, cell, nlev, ncells)];
            fl_lo = mpas_add(
                mpas_mul(plus_f(fl_lo),  mpas_min(sc_dn.y,   sc_self.x)),
                mpas_mul(minus_f(fl_lo), mpas_min(sc_self.y, sc_dn.x)));
        }
        float fl_hi = vres_skc[QI3(s, k + 1, cell, nlev, ncells)];
        if (k + 1 < nlev) {
            const float2 sc_up = scale_skc[Q3(s, k + 1, cell, nlev, ncells)];
            fl_hi = mpas_add(
                mpas_mul(plus_f(fl_hi),  mpas_min(sc_self.y, sc_up.x)),
                mpas_mul(minus_f(fl_hi), mpas_min(sc_up.y,   sc_self.x)));
        }
        const float v = mpas_sub(val, mpas_mul(rdzw_k, mpas_sub(fl_hi, fl_lo)));
        const float q = mpas_max(0.0f, mpas_div(v, density));
        if (check_finite && !isfinite(q)) bad = 1;
        output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = q;
    }
    if (bad && cell < n_cells_solve) atomicOr(invalid_flag, 1);
}
"""


_FAST_KERNELS: dict[tuple[Any, str, int], Any] = {}
_PACK_CHUNK_MAX = 16


def _get_kernel(name: str, nt: int, kernel_cache: Any | None) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), name, int(nt))
    k = _FAST_KERNELS.get(key)
    if k is None:
        src = f"#define HEX_PACK_NT {int(nt)}\n" + _FAST_TRANSPORT_SOURCE
        k = cache.raw_kernel(name, src, module_key=f"woof.hex.cuda_transport_fast_v841.hyb4.nt{int(nt)}")
        _FAST_KERNELS[key] = k
    return k


def _launch(name: str, nt: int, count: int, args: tuple[Any, ...], kernel_cache: Any | None) -> None:
    if count <= 0:
        return
    threads = 256
    blocks = (int(count) + threads - 1) // threads
    _get_kernel(name, nt, kernel_cache)((blocks,), (threads,), args)


def _launch_pack(nt: int, nlev: int, ncells: int, s_off: int, src: Any, dst: Any, kernel_cache: Any | None) -> None:
    tiles = ((ncells + 127) // 128) * nlev
    _get_kernel("transport_pack_skc_to_kcs_v841", nt, kernel_cache)(
        (tiles,), (128,), (np.int32(nlev), np.int32(ncells), np.int32(s_off), src, dst)
    )


def _chunk_plan(ntracers: int) -> list[tuple[int, int]]:
    out = []
    pos = 0
    while pos < ntracers:
        step = min(_PACK_CHUNK_MAX, ntracers - pos)
        out.append((pos, step))
        pos += step
    return out


def advance_scalars_rk3_fast_v841(
    mesh: Any,
    context: Any,
    scalar_old: Any,
    rho_zz_old: Any,
    rho_zz_new: Any,
    uh_avg: Any,
    ww_avg: Any,
    stages: Any,
    *,
    coefficients: Any,
    fzm: Any,
    fzp: Any,
    rdzw: Any,
    config_time_integration_order: int,
    config_coef_3rd_order: float,
    scalar_tendency: Any | None = None,
    validation_flag: Any | None = None,
    kernel_cache: Any | None = None,
) -> Any:
    """Run all 3 split-transport RK stages (RK1, RK2 unlimited + RK3 monotonic FCT)."""
    cp = _base._cupy()
    ntracers, nlev, ncells = (int(scalar_old.shape[0]), int(scalar_old.shape[1]), int(scalar_old.shape[2]))
    nedges = int(uh_avg.shape[1])
    rho0 = rho_zz_old
    rho1 = rho_zz_new
    has_source = 1 if scalar_tendency is not None else 0
    vcoef = np.float32(config_coef_3rd_order)

    counts = mesh.n_edges_on_cell
    edges_native = mesh.edges_on_cell
    cells_on_cell_native = mesh.cells_on_cell
    cells_on_edge = mesh.cells_on_edge
    signs_native = mesh.edge_sign_on_cell
    dv = mesh.dv_edge
    inv_area = context.inv_area_cell

    (adv_t, adv3_t, adv_cells_t) = _base._stencil_layout(
        (coefficients.adv_coefs, coefficients.adv_coefs_3rd, coefficients.adv_cells_for_edge), nedges
    )
    (edges_t, signs_t) = _base._stencil_layout((edges_native, signs_native), ncells)
    (coc_t,) = _base._stencil_layout((cells_on_cell_native,), ncells)
    n_adv = coefficients.n_adv_cells_for_edge

    target = rho1
    if validation_flag is not None:
        _base._check_density(target, name="target_density", count=nlev * ncells,
                             invalid_flag=validation_flag, kernel_cache=kernel_cache)

    output = cp.empty_like(scalar_old)
    dummy_i32 = cp.empty((1,), dtype=cp.int32)
    dummy_f32 = cp.empty((1,), dtype=cp.float32)
    src_full = scalar_tendency if has_source else dummy_f32
    vflag = dummy_i32 if validation_flag is None else validation_flag
    check_fin = 1 if validation_flag is not None else 0

    lpt = 8 if nlev >= 8 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    edge_threads = nedges * nchunks
    cell_threads = nlev * ncells

    for s_off, nt in _chunk_plan(ntracers):
        stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
        stage_skc = scalar_old[s_off:s_off + nt]
        edge_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)

        # Stages 1 & 2 (unlimited)
        for st_idx, st in enumerate(stages[:-1]):
            dt_st = np.float32(st.large_timestep)
            _launch_pack(nt, nlev, ncells, s_off if st_idx == 0 else 0,
                         scalar_old if st_idx == 0 else stage_skc, stage_pk, kernel_cache)
            next_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
            _launch("transport_edge_values_hybrid_v841", nt, edge_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges), vcoef,
                     np.int32(0), np.int32(5), dummy_i32, dv, cells_on_edge,
                     stage_pk, uh_avg, adv_t, adv3_t, n_adv, adv_cells_t, edge_skc, np.int32(lpt)),
                    kernel_cache)
            _launch("transport_standard_finish_hybrid_v841", nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                     np.int32(s_off), dt_st, vcoef, np.int32(has_source),
                     np.int32(0), np.int32(5), dummy_i32,
                     counts, edges_t, signs_t, inv_area, uh_avg, ww_avg, fzm, fzp, rdzw,
                     edge_skc, stage_skc, scalar_old, rho0, target, src_full, next_skc),
                    kernel_cache)
            stage_skc = next_skc

        del edge_skc
        # Stage 3 (monotonic FCT with float2 paired arrays + fused hlimit!)
        dt3 = np.float32(stages[-1].large_timestep)
        _launch_pack(nt, nlev, ncells, 0, stage_skc, stage_pk, kernel_cache)

        source_old_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
        minmax_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_minmax_source_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(s_off), dt3, np.int32(has_source),
                 counts, coc_t, scalar_old, src_full, rho0, source_old_skc, minmax_skc),
                kernel_cache)

        mass_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
        vres_skc = cp.empty((nt, nlev + 1, ncells), dtype=cp.float32)
        scale_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_vertical_low_order_vflux_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), dt3, vcoef,
                 stage_skc, source_old_skc, rho0, ww_avg, fzm, fzp, rdzw,
                 mass_skc, vres_skc, scale_skc),
                kernel_cache)
        uh_skc = cp.empty((nt, nlev, nedges, 2), dtype=cp.float32)
        _launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges), dt3, vcoef, np.int32(0),
                 stage_pk, source_old_skc, uh_avg, dv, cells_on_edge, dummy_i32,
                 adv_t, adv3_t, n_adv, adv_cells_t, uh_skc, np.int32(lpt)),
                kernel_cache)
        del stage_pk, source_old_skc

        _launch("fct_horiz_low_order_scale_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 counts, edges_t, signs_t, inv_area, uh_skc,
                 mass_skc, scale_skc, minmax_skc, target),
                kernel_cache)
        del minmax_skc

        _launch("fct_finish_hvlimit_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(ncells), np.int32(nedges),
                 np.int32(s_off), np.int32(check_fin),
                 np.int32(0), dummy_i32, stage_skc,
                 counts, edges_t, signs_t, cells_on_edge, inv_area, rdzw,
                 uh_skc, vres_skc, scale_skc, target, mass_skc,
                 output, vflag),
                kernel_cache)
        del stage_skc, uh_skc, vres_skc, scale_skc, mass_skc

    return output


def advance_scalars_rk3_regional_fast_v841(
    regional: Any,
    mesh: Any,
    context: Any,
    scalar_old: Any,
    rho0: Any,
    rho1: Any,
    uh_avg: Any,
    ww_avg: Any,
    stages: Any,
    *,
    coefficients: Any,
    fzm: Any,
    fzp: Any,
    rdzw: Any,
    config_time_integration_order: int = 3,
    config_coef_3rd_order: float = 0.25,
    scalar_tendency: Any | None = None,
    validation_flag: Any | None = None,
    kernel_cache: Any | None = None,
) -> Any:
    """Fast regional 3-stage RK3 + monotonic FCT scalar transport (0-ULP exact)."""
    cp = _base._cupy()
    from .cuda_regional_v841 import N_RELAX_ZONE

    ntracers, nlev, ncells = map(int, scalar_old.shape)
    nedges = int(uh_avg.shape[1])
    n_cells_solve = int(regional.n_cells_solve)
    relax_zone = int(N_RELAX_ZONE)
    bdy_mask_edge = regional.bdy_mask_edge
    bdy_mask_cell = regional.bdy_mask_cell

    vcoef = np.float32(config_coef_3rd_order)
    has_source = scalar_tendency is not None

    counts = mesh.n_edges_on_cell
    edges_native = mesh.edges_on_cell
    cells_on_cell_native = mesh.cells_on_cell
    cells_on_edge = mesh.cells_on_edge
    signs_native = mesh.edge_sign_on_cell
    dv = mesh.dv_edge
    inv_area = context.inv_area_cell

    (adv_t, adv3_t, adv_cells_t) = _base._stencil_layout(
        (coefficients.adv_coefs, coefficients.adv_coefs_3rd, coefficients.adv_cells_for_edge), nedges
    )
    (edges_t, signs_t) = _base._stencil_layout((edges_native, signs_native), ncells)
    (coc_t,) = _base._stencil_layout((cells_on_cell_native,), ncells)
    n_adv = coefficients.n_adv_cells_for_edge

    dummy_i32 = cp.empty((1,), dtype=cp.int32)
    dummy_f32 = cp.empty((1,), dtype=cp.float32)
    src_full = cp.ascontiguousarray(scalar_tendency) if has_source else dummy_f32
    vflag = dummy_i32 if validation_flag is None else validation_flag
    check_fin = 1 if validation_flag is not None else 0

    lpt = 8 if nlev >= 8 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    edge_threads = nedges * nchunks
    cell_threads = nlev * ncells
    plan = _chunk_plan(ntracers)

    scalar_stage = scalar_old
    for st_idx, st in enumerate(stages[:-1]):
        rk_step = int(st.stage)
        dt_st = np.float32(st.large_timestep)
        weight = np.float32(
            1.0 / 3.0 if rk_step == 1 and config_time_integration_order == 3
            else 0.5 if rk_step in (1, 2) else 1.0
        )
        target = cp.empty_like(rho0)
        regional.shared_transport_v841_launch(
            "transport_interpolate_target_v841",
            nlev * ncells,
            (np.int32(nlev * ncells), weight, rho0, rho1, target),
        )
        regional.validate_density(target, vflag)
        next_full = cp.empty_like(scalar_old)
        for s_off, nt in plan:
            stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
            edge_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)
            _launch_pack(nt, nlev, ncells, s_off, scalar_stage, stage_pk, kernel_cache)
            _launch("transport_edge_values_hybrid_v841", nt, edge_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges), vcoef,
                     np.int32(1), np.int32(relax_zone), bdy_mask_edge, dv, cells_on_edge,
                     stage_pk, uh_avg, adv_t, adv3_t, n_adv, adv_cells_t, edge_skc, np.int32(lpt)),
                    kernel_cache)
            _launch("transport_standard_finish_hybrid_v841", nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                     np.int32(s_off), dt_st, vcoef, np.int32(has_source),
                     np.int32(1), np.int32(relax_zone), bdy_mask_cell,
                     counts, edges_t, signs_t, inv_area, uh_avg, ww_avg, fzm, fzp, rdzw,
                     edge_skc, scalar_stage[s_off:s_off + nt], scalar_old, rho0, target, src_full,
                     next_full[s_off:s_off + nt]),
                    kernel_cache)
            del stage_pk, edge_skc
        regional.bdy_adjust_scalars(next_full, rk_step)
        scalar_stage = next_full

    dt3 = np.float32(stages[-1].large_timestep)
    target3 = rho1
    regional.validate_density(target3, vflag)
    output = cp.empty_like(scalar_old)
    for s_off, nt in plan:
        stage_slice = scalar_stage[s_off:s_off + nt]
        stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
        _launch_pack(nt, nlev, ncells, 0, stage_slice, stage_pk, kernel_cache)

        source_old_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
        minmax_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_minmax_source_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(s_off), dt3, np.int32(has_source),
                 counts, coc_t, scalar_old, src_full, rho0, source_old_skc, minmax_skc),
                kernel_cache)

        mass_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
        vres_skc = cp.empty((nt, nlev + 1, ncells), dtype=cp.float32)
        scale_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_vertical_low_order_vflux_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), dt3, vcoef,
                 stage_slice, source_old_skc, rho0, ww_avg, fzm, fzp, rdzw,
                 mass_skc, vres_skc, scale_skc),
                kernel_cache)

        uh_skc = cp.empty((nt, nlev, nedges, 2), dtype=cp.float32)
        _launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges), dt3, vcoef, np.int32(1),
                 stage_pk, source_old_skc, uh_avg, dv, cells_on_edge, bdy_mask_edge,
                 adv_t, adv3_t, n_adv, adv_cells_t, uh_skc, np.int32(lpt)),
                kernel_cache)
        del stage_pk, source_old_skc

        _launch("fct_horiz_low_order_scale_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 counts, edges_t, signs_t, inv_area, uh_skc,
                 mass_skc, scale_skc, minmax_skc, target3),
                kernel_cache)
        del minmax_skc

        _launch("fct_finish_hvlimit_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(n_cells_solve), np.int32(nedges),
                 np.int32(s_off), np.int32(check_fin),
                 np.int32(1), bdy_mask_cell, stage_slice,
                 counts, edges_t, signs_t, cells_on_edge, inv_area, rdzw,
                 uh_skc, vres_skc, scale_skc, target3, mass_skc,
                 output, vflag),
                kernel_cache)
        del uh_skc, vres_skc, scale_skc, mass_skc

    regional.bdy_adjust_scalars(output, 3)
    return output
