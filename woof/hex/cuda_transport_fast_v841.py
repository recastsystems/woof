"""Fast batched multi-tracer RK3 + monotonic FCT scalar transport (hyb8 / Round-2).

Activated ONLY when ``WOOF_HEX_FAST_DYCORE=1`` / ``GPUWM_FWD_SPEED=1`` (default OFF).
Round-2 (hyb8) wins over hyb7:
- Fixes ``fct_finish_hvlimit_split_hybrid_v841`` compilation (undeclared ``n_cells_solve``)
  and regional RK3 parity (continuity ``target3`` + ``bdy_mask_edge == 4 || 5`` residual mask).
- **Fused FCT vertical + horizontal low-order & scale** (``fct_vh_low_order_scale_[split_]hybrid_v841``):
  eliminates 24 B/species/cell-level of HBM traffic (2.16-8.78 GB/rank) + 1 launch per FCT
  pass by keeping ``mass``, ``scale_in``, and ``scale_out`` in registers across vertical and
  horizontal loops. 0-ULP bit-identical!
- **Source preformation & zero-copy source_old:** when ``has_source=1``, computes
  ``old + dt*source/rho`` once (eliminates 8/9 of ``source_full`` & ``rho_old`` reads and
  divisions in the 9-point min/max stencil); when ``has_source=0``, reads ``scalar_old``
  directly with zero ``source_old_skc`` allocation/copy.
- **Peak FCT scratch <= ``p*(6A+I+2H)``** on ALL paths (single-card global, regional, and
  multi-card) by releasing ``stage_pk`` before allocating ``mass/vres/scale``.
- **Coalesced ``lpt``-hoisted ``transport_target_density_fast_v841``** with fused
  global/regional density validation and garbage-cell pool fill.
- **Paired ``float2 adv_pair_sm``** shared with ``cuda_dycore_fast_v841`` in edge kernels.
- 0 FP64 ops, 0 local spills, int64-safe 3D indexing (665k+ columns x 55 x 16).
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from . import cuda_transport_v841 as _base


_TARGET_DENSITY_SOURCE = r"""
#define HEX_HOIST_CELL 10

__device__ __forceinline__ float mpas_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float mpas_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float mpas_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ int C2(int k, int c, int ncells) { return k * ncells + c; }
__device__ __forceinline__ int E2(int k, int e, int nedges) { return k * nedges + e; }

/* Coalesced lpt-hoisted RK3 continuity target density + fused global/regional validation */
extern "C" __global__ void transport_target_density_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const float dt, const int garbage_cell,
    const int has_bdy_mask, const int bdy_mask_len, const int check_valid,
    const int * __restrict__ bdy_mask_cell,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_t,
    const float * __restrict__ signs_t,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ velocity,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ rdzw,
    const float * __restrict__ rho_old,
    float * __restrict__ target_density,
    int * __restrict__ invalid_flag,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= ncells * nchunks) return;
    const int cell = elem % ncells;
    const int k0 = (elem / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);

    if (garbage_cell >= 0 && cell == garbage_cell) {
        for (int k = k0; k < k1; ++k) {
            target_density[C2(k, cell, ncells)] = 1.0f;
        }
        return;
    }

    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
    float dv[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_t[slot * ncells + cell]) : 0;
        ed[slot] = e;
        sg[slot] = live ? -__ldg(&signs_t[slot * ncells + cell]) : 0.0f;
        dv[slot] = live ? __ldg(&dv_edge[e]) : 0.0f;
    }
    int do_check = check_valid;
    if (do_check && has_bdy_mask) {
        const int bmc = (cell < bdy_mask_len) ? __ldg(&bdy_mask_cell[cell]) : 7;
        if (bmc >= 6) do_check = 0;
    }
    float w_lo = vertical_velocity[C2(k0, cell, ncells)];
    int bad = 0;
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        const float w_hi = vertical_velocity[C2(k + 1, cell, ncells)];
        float horizontal = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    float contrib = mpas_mul(sg[slot], velocity[E2(k, ed[slot], nedges)]);
                    contrib = mpas_mul(contrib, dv[slot]);
                    contrib = mpas_mul(contrib, inv_area);
                    horizontal = mpas_add(horizontal, contrib);
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int e = edges_t[slot * ncells + cell];
                const float sign = -signs_t[slot * ncells + cell];
                float contrib = mpas_mul(sign, velocity[E2(k, e, nedges)]);
                contrib = mpas_mul(contrib, dv_edge[e]);
                contrib = mpas_mul(contrib, inv_area);
                horizontal = mpas_add(horizontal, contrib);
            }
        }
        const float val = mpas_add(rho_old[ci], mpas_mul(dt,
            mpas_sub(horizontal, mpas_mul(rdzw[k], mpas_sub(w_hi, w_lo)))));
        target_density[ci] = val;
        if (do_check && !(isfinite(val) && val > 0.0f)) bad = 1;
        w_lo = w_hi;
    }
    if (bad) atomicOr(invalid_flag, 1);
}

/* Lightweight owned-cell finiteness check after regional bdy_adjust_scalars */
extern "C" __global__ void check_scalars_finite_v841(
    const int ntracers, const int nlev, const int ncells, const int owned_cells,
    const float * __restrict__ scalars,
    int * __restrict__ invalid_flag)
{
    const long long total = (long long)ntracers * nlev * owned_cells;
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const int cell = (int)(idx % owned_cells);
    const long long rem = idx / owned_cells;
    const int k = (int)(rem % nlev);
    const int s = (int)(rem / nlev);
    const float val = scalars[((long long)s * nlev + k) * ncells + cell];
    if (!isfinite(val)) atomicOr(invalid_flag, 1);
}
"""

_TRANSPORT_COMMON_HEADER = r"""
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
"""

_FAST_TRANSPORT_RK12_BODY = r"""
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

/* RK1/RK2 edge values: packed stage_pk gather + float2 adv_pair_sm + coalesced edge_skc(NT, K, E) write */
extern "C" __global__ void transport_edge_values_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const float coefficient,
    const int regional, const int relax_zone,
    const int * __restrict__ bdy_mask_edge,
    const float * __restrict__ dv_edge,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ stage_pk,
    const float * __restrict__ velocity,
    const float2 * __restrict__ adv_pair_sm,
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
        const int mask = __ldg(&bdy_mask_edge[edge]);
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
            const int cell1 = __ldg(&cells_on_edge[2 * edge]);
            const int cell2 = __ldg(&cells_on_edge[2 * edge + 1]);
            const float dv = __ldg(&dv_edge[edge]);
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
    const int count = __ldg(&n_adv[edge]);
    const bool hoisted = count <= HEX_HOIST_ADV;
    int cl[HEX_HOIST_ADV];
    float2 ap[HEX_HOIST_ADV];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
        const bool live = hoisted && slot < count;
        cl[slot] = live ? __ldg(&adv_cells[slot * nedges + edge]) : 0;
        ap[slot] = live ? __ldg(&adv_pair_sm[slot * nedges + edge]) : make_float2(0.0f, 0.0f);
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
                    const float w = mpas_add(ap[slot].x, mpas_mul(cs, ap[slot].y));
                    const float * __restrict__ q = stage_pk + (k_off + cl[slot]) * HEX_PACK_NT;
#pragma unroll
                    for (int s = 0; s < HEX_PACK_NT; ++s) {
                        acc[s] = mpas_add(acc[s], mpas_mul(w, q[s]));
                    }
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int cell = adv_cells[slot * nedges + edge];
                const float2 a = adv_pair_sm[slot * nedges + edge];
                const float w = mpas_add(a.x, mpas_mul(cs, a.y));
                const float * __restrict__ q = stage_pk + (k_off + cell) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) {
                    acc[s] = mpas_add(acc[s], mpas_mul(w, q[s]));
                }
            }
        }
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            edge_skc[QE3(s, k, edge, nlev, nedges)] = acc[s];
        }
    }
}

/* RK1/RK2 finish + fused vertical flux + in-register interpolated target density + owned finite check! */
extern "C" __global__ void transport_standard_finish_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int s_offset, const int stage_s_offset, const int out_s_offset,
    const int owned_cells, const int check_finite,
    const float dt, const float vcoef, const float target_weight, const int has_source,
    const int regional, const int relax_zone, const int bdy_mask_len,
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
    const float * __restrict__ rho_new,
    const float * __restrict__ source_full,
    float * __restrict__ out_skc,
    int * target_flag,
    int * valid_flag)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    if (regional) {
        const int bmc = (cell < bdy_mask_len) ? __ldg(&bdy_mask_cell[cell]) : 7;
        if (bmc > relax_zone) {
            const int validate_cell = (check_finite && cell < owned_cells) ? 1 : 0;
            int bad = 0;
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) {
                const float val = stage_skc[Q3(stage_s_offset + s, k, cell, nlev, ncells)];
                if (validate_cell && !isfinite(val)) bad = 1;
                out_skc[Q3(out_s_offset + s, k, cell, nlev, ncells)] = val;
            }
            if (bad) atomicOr(valid_flag, 1);
            return;
        }
    }
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    int ed[HEX_HOIST_CELL];
    float sv[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int edge = live ? __ldg(&edges_on_cell[slot * ncells + cell]) : 0;
        ed[slot] = edge;
        sv[slot] = live ? mpas_mul(-__ldg(&acoustic_sign[slot * ncells + cell]),
            velocity[E2(k, edge, nedges)]) : 0.0f;
    }
    const float inv_area = __ldg(&inv_area_cell[cell]);
    const float rdzw_k = rdzw[k];
    const float rho_old_k = rho_old[C2(k, cell, ncells)];
    const float rho_new_k = rho_new[C2(k, cell, ncells)];
    const float target_k = regional ? rho_new_k : mpas_add(
        mpas_mul(mpas_sub(1.0f, target_weight), rho_old_k),
        mpas_mul(target_weight, rho_new_k));
    if (!regional && !(isfinite(target_k) && target_k > 0.0f)) atomicOr(target_flag, 1);
    const float inv_target_k = mpas_div(1.0f, target_k);
    const float w_lo = (k > 0) ? vertical_velocity[C2(k, cell, ncells)] : 0.0f;
    const float w_hi = (k + 1 < nlev) ? vertical_velocity[C2(k + 1, cell, ncells)] : 0.0f;
    const int validate_cell = (check_finite && cell < owned_cells) ? 1 : 0;
    int bad = 0;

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
        const int s_st = stage_s_offset + s;
        const float vf_hi = vflux_iface_skc(k + 1, nlev, cell, ncells, s_st, w_hi, vcoef, fzm, fzp, stage_skc);
        const float vf_lo = vflux_iface_skc(k,     nlev, cell, ncells, s_st, w_lo, vcoef, fzm, fzp, stage_skc);
        const float vertical = mpas_mul(rdzw_k, mpas_sub(vf_hi, vf_lo));
        const float num = mpas_add(mpas_mul(old_full[idx_full], rho_old_k), mpas_mul(dt, mpas_sub(tendency, vertical)));
        const float q = mpas_mul(num, inv_target_k);
        if (validate_cell && !isfinite(q)) bad = 1;
        out_skc[Q3(out_s_offset + s, k, cell, nlev, ncells)] = q;
    }
    if (bad) atomicOr(valid_flag, 1);
}
"""

_FAST_TRANSPORT_FCT_COMMON_BODY = r"""
/* RK3 FCT Step 1a (when has_source=1): compute old + dt*source/rho ONCE per (s, k, c)! */
extern "C" __global__ void fct_source_old_hybrid_v841(
    const int nlev, const int ncells, const int s_offset,
    const int garbage_cell, const float dt,
    const float * __restrict__ old_full,
    const float * __restrict__ source_full,
    const float * __restrict__ rho_old,
    float * __restrict__ source_old_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const float rho_c = (garbage_cell >= 0 && cell == garbage_cell) ? 1.0f : rho_old[C2(k, cell, ncells)];
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx_f = Q3(s_offset + s, k, cell, nlev, ncells);
        const long long idx_l = Q3(s, k, cell, nlev, ncells);
        source_old_skc[idx_l] = mpas_add(old_full[idx_f], mpas_div(mpas_mul(dt, source_full[idx_f]), rho_c));
    }
}

/* RK3 FCT Step 1b: 9-point minmax reading ONLY source_old (or scalar_old directly when has_source=0)! */
extern "C" __global__ void fct_minmax_from_source_hybrid_v841(
    const int nlev, const int ncells, const int src_s_offset,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ cells_on_cell,
    const float * __restrict__ source_old_skc,
    float2 * __restrict__ minmax_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    int nb[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        nb[slot] = (hoisted && slot < count) ? __ldg(&cells_on_cell[slot * ncells + cell]) : 0;
    }
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const int ss = src_s_offset + s;
        const float cur = source_old_skc[Q3(ss, k, cell, nlev, ncells)];
        float low = cur, high = cur;
        if (k > 0) {
            const float v = source_old_skc[Q3(ss, k - 1, cell, nlev, ncells)];
            low = mpas_min(low, v); high = mpas_max(high, v);
        }
        if (k + 1 < nlev) {
            const float v = source_old_skc[Q3(ss, k + 1, cell, nlev, ncells)];
            low = mpas_min(low, v); high = mpas_max(high, v);
        }
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float v = source_old_skc[Q3(ss, k, nb[slot], nlev, ncells)];
                    low = mpas_min(low, v); high = mpas_max(high, v);
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const float v = source_old_skc[Q3(ss, k, cells_on_cell[slot * ncells + cell], nlev, ncells)];
                low = mpas_min(low, v); high = mpas_max(high, v);
            }
        }
        minmax_skc[Q3(s, k, cell, nlev, ncells)] = make_float2(low, high);
    }
}

/* RK3 FCT Step 2: FUSED mono edge high-order + upwind + hres written as float2 uh_skc! */
extern "C" __global__ void fct_mono_edge_and_residual_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int src_s_offset,
    const float dt, const float coefficient, const int has_bdy_edge,
    const float * __restrict__ stage_pk,
    const float * __restrict__ source_old_skc,
    const float * __restrict__ velocity,
    const float * __restrict__ dv_edge,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ bdy_mask_edge,
    const float2 * __restrict__ adv_pair_sm,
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
    const int count = __ldg(&n_adv[edge]);
    const bool hoisted = count <= HEX_HOIST_ADV;
    const int c0 = __ldg(&cells_on_edge[2 * edge]);
    const int c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    const float dv_dt = mpas_mul(__ldg(&dv_edge[edge]), dt);
    const int bme = has_bdy_edge ? __ldg(&bdy_mask_edge[edge]) : 0;
    const bool zero_res = has_bdy_edge && (bme == 4 || bme == 5);
    int cl[HEX_HOIST_ADV];
    float2 ap[HEX_HOIST_ADV];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_ADV; ++slot) {
        const bool live = hoisted && slot < count;
        cl[slot] = live ? __ldg(&adv_cells[slot * nedges + edge]) : 0;
        ap[slot] = live ? __ldg(&adv_pair_sm[slot * nedges + edge]) : make_float2(0.0f, 0.0f);
    }
    for (int k = k0; k < k1; ++k) {
        const float vel = velocity[E2(k, edge, nedges)];
        const float sign = mpas_copysign(1.0f, vel);
        const float cs = mpas_mul(coefficient, sign);
        const float vp = plus_f(vel), vm = minus_f(vel);
        const long long k_off = (long long)k * ncells;
        float hf[HEX_PACK_NT];
        if (count == 10 && hoisted) {
            const float w0 = mpas_add(ap[0].x, mpas_mul(cs, ap[0].y));
            const float * __restrict__ q0 = stage_pk + (k_off + cl[0]) * HEX_PACK_NT;
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_mul(w0, q0[s]);
#pragma unroll
            for (int slot = 1; slot < 10; ++slot) {
                const float w = mpas_add(ap[slot].x, mpas_mul(cs, ap[slot].y));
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
                    const float w = mpas_mul(vel, mpas_add(ap[slot].x, mpas_mul(cs, ap[slot].y)));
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
                const float2 a = adv_pair_sm[slot * nedges + edge];
                const float w = mpas_mul(vel, mpas_add(a.x, mpas_mul(cs, a.y)));
                const float * __restrict__ qs = stage_pk + (k_off + cell) * HEX_PACK_NT;
#pragma unroll
                for (int s = 0; s < HEX_PACK_NT; ++s) hf[s] = mpas_add(hf[s], mpas_mul(w, qs[s]));
            }
        }
#pragma unroll
        for (int s = 0; s < HEX_PACK_NT; ++s) {
            const int ss = src_s_offset + s;
            const float s0 = source_old_skc[Q3(ss, k, c0, nlev, ncells)];
            const float s1 = source_old_skc[Q3(ss, k, c1, nlev, ncells)];
            const float up = mpas_mul(dv_dt, mpas_add(mpas_mul(vp, s0), mpas_mul(vm, s1)));
            const float hr = zero_res ? 0.0f : mpas_sub(mpas_mul(dt, hf[s]), up);
            uh_skc[QE3(s, k, edge, nlev, nedges)] = make_float2(up, hr);
        }
    }
}
"""

_FAST_TRANSPORT_FCT_SINGLE_BODY = r"""
/* RK3 FCT Step 3 (FUSED!): vertical low-order + horizontal low-order + scale_in/out in registers!
   Eliminates 24 B/species/cell-level of mass + scale HBM traffic & 1 launch per FCT pass. */
extern "C" __global__ void fct_vh_low_order_scale_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int stage_s_offset, const int src_s_offset, const int garbage_cell,
    const float dt, const float vcoef,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ stage_skc,
    const float * __restrict__ source_old_skc,
    const float * __restrict__ rho_old,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float2 * __restrict__ uh_skc,
    const float2 * __restrict__ minmax_skc,
    const float * __restrict__ target_density,
    float * __restrict__ mass_skc,
    float * __restrict__ vres_skc,
    float2 * __restrict__ scale_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    const float rho_k = (garbage_cell >= 0 && cell == garbage_cell) ? 1.0f : rho_old[C2(k, cell, ncells)];
    const float density = target_density[C2(k, cell, ncells)];
    const float rdzw_k = rdzw[k];
    const float neg_rdzw_k = -rdzw_k;
    const float v_lo = (k > 0) ? vertical_velocity[C2(k, cell, ncells)] : 0.0f;
    const float v_lo_p = plus_f(v_lo), v_lo_m = minus_f(v_lo);
    const float v_hi = (k + 1 < nlev) ? vertical_velocity[C2(k + 1, cell, ncells)] : 0.0f;
    const float v_hi_p = plus_f(v_hi), v_hi_m = minus_f(v_hi);
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        ed[slot] = live ? __ldg(&edges_on_cell[slot * ncells + cell]) : 0;
        sg[slot] = live ? -__ldg(&acoustic_sign[slot * ncells + cell]) : 0.0f;
    }
    const float eps = 1.0e-20f;
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx = Q3(s, k, cell, nlev, ncells);
        const int s_st = stage_s_offset + s;
        const int s_so = src_s_offset + s;
        const float s_k = source_old_skc[Q3(s_so, k, cell, nlev, ncells)];
        float cm = mpas_mul(s_k, rho_k);
        float res_lo = mpas_mul(dt, vflux_iface_skc(k,     nlev, cell, ncells, s_st, v_lo, vcoef, fzm, fzp, stage_skc));
        float res_hi = mpas_mul(dt, vflux_iface_skc(k + 1, nlev, cell, ncells, s_st, v_hi, vcoef, fzm, fzp, stage_skc));
        if (k + 1 < nlev) {
            const float s_hi = source_old_skc[Q3(s_so, k + 1, cell, nlev, ncells)];
            const float flux_hi = mpas_mul(dt, mpas_add(mpas_mul(v_hi_p, s_k), mpas_mul(v_hi_m, s_hi)));
            cm = mpas_sub(cm, mpas_mul(flux_hi, rdzw_k));
            res_hi = mpas_sub(res_hi, flux_hi);
        }
        if (k > 0) {
            const float s_lo = source_old_skc[Q3(s_so, k - 1, cell, nlev, ncells)];
            const float flux_lo = mpas_mul(dt, mpas_add(mpas_mul(v_lo_p, s_lo), mpas_mul(v_lo_m, s_k)));
            cm = mpas_add(cm, mpas_mul(flux_lo, rdzw_k));
            res_lo = mpas_sub(res_lo, flux_lo);
        }
        vres_skc[QI3(s, k, cell, nlev, ncells)] = res_lo;
        if (k + 1 == nlev) vres_skc[QI3(s, nlev, cell, nlev, ncells)] = res_hi;
        float inc  = mpas_mul(neg_rdzw_k, mpas_sub(minus_f(res_hi), plus_f(res_lo)));
        float outg = mpas_mul(neg_rdzw_k, mpas_sub(plus_f(res_hi),  minus_f(res_lo)));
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

/* RK3 FCT Step 4 (FUSED!): limit_horizontal + limit_vertical + fct_finish + owned finite check! */
extern "C" __global__ void fct_finish_hvlimit_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int s_offset, const int owned_cells, const int check_finite,
    const int regional, const int bdy_mask_len, const int * __restrict__ bdy_mask_cell,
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
    const int validate_cell = (check_finite && cell < owned_cells) ? 1 : 0;
    if (regional) {
        const int bmc = (cell < bdy_mask_len) ? __ldg(&bdy_mask_cell[cell]) : 7;
        if (bmc > regional) {
            int bad = 0;
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s) {
                const float val = stage_skc[Q3(s, k, cell, nlev, ncells)];
                if (validate_cell && !isfinite(val)) bad = 1;
                output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = val;
            }
            if (bad) atomicOr(invalid_flag, 1);
            return;
        }
    }
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    const float rdzw_k = rdzw[k];
    const float density = target_density[C2(k, cell, ncells)];
    int ed[HEX_HOIST_CELL];
    int nb[HEX_HOIST_CELL];
    int is_c0[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_on_cell[slot * ncells + cell]) : 0;
        const int c0 = live ? __ldg(&cells_on_edge[2 * e]) : 0;
        const int c1 = live ? __ldg(&cells_on_edge[2 * e + 1]) : 0;
        ed[slot] = e;
        sg[slot] = live ? -__ldg(&acoustic_sign[slot * ncells + cell]) : 0.0f;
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
        const float raw_q = mpas_div(v, density);
        if (validate_cell && !isfinite(raw_q)) bad = 1;
        output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = mpas_max(0.0f, raw_q);
    }
    if (bad) atomicOr(invalid_flag, 1);
}
"""

_FAST_TRANSPORT_FCT_SPLIT_BODY = r"""
/* Split-scale fused vertical + horizontal low-order & scale for multi-card Round E! */
extern "C" __global__ void fct_vh_low_order_scale_split_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int stage_s_offset, const int src_s_offset, const int garbage_cell,
    const float dt, const float vcoef,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ stage_skc,
    const float * __restrict__ source_old_skc,
    const float * __restrict__ rho_old,
    const float * __restrict__ vertical_velocity,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float2 * __restrict__ uh_skc,
    const float2 * __restrict__ minmax_skc,
    const float * __restrict__ target_density,
    float * __restrict__ mass_skc,
    float * __restrict__ vres_skc,
    float * __restrict__ scale_in_skc,
    float * __restrict__ scale_out_skc)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    const float rho_k = (garbage_cell >= 0 && cell == garbage_cell) ? 1.0f : rho_old[C2(k, cell, ncells)];
    const float density = target_density[C2(k, cell, ncells)];
    const float rdzw_k = rdzw[k];
    const float neg_rdzw_k = -rdzw_k;
    const float v_lo = (k > 0) ? vertical_velocity[C2(k, cell, ncells)] : 0.0f;
    const float v_lo_p = plus_f(v_lo), v_lo_m = minus_f(v_lo);
    const float v_hi = (k + 1 < nlev) ? vertical_velocity[C2(k + 1, cell, ncells)] : 0.0f;
    const float v_hi_p = plus_f(v_hi), v_hi_m = minus_f(v_hi);
    int ed[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        ed[slot] = live ? __ldg(&edges_on_cell[slot * ncells + cell]) : 0;
        sg[slot] = live ? -__ldg(&acoustic_sign[slot * ncells + cell]) : 0.0f;
    }
    const float eps = 1.0e-20f;
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx = Q3(s, k, cell, nlev, ncells);
        const int s_st = stage_s_offset + s;
        const int s_so = src_s_offset + s;
        const float s_k = source_old_skc[Q3(s_so, k, cell, nlev, ncells)];
        float cm = mpas_mul(s_k, rho_k);
        float res_lo = mpas_mul(dt, vflux_iface_skc(k,     nlev, cell, ncells, s_st, v_lo, vcoef, fzm, fzp, stage_skc));
        float res_hi = mpas_mul(dt, vflux_iface_skc(k + 1, nlev, cell, ncells, s_st, v_hi, vcoef, fzm, fzp, stage_skc));
        if (k + 1 < nlev) {
            const float s_hi = source_old_skc[Q3(s_so, k + 1, cell, nlev, ncells)];
            const float flux_hi = mpas_mul(dt, mpas_add(mpas_mul(v_hi_p, s_k), mpas_mul(v_hi_m, s_hi)));
            cm = mpas_sub(cm, mpas_mul(flux_hi, rdzw_k));
            res_hi = mpas_sub(res_hi, flux_hi);
        }
        if (k > 0) {
            const float s_lo = source_old_skc[Q3(s_so, k - 1, cell, nlev, ncells)];
            const float flux_lo = mpas_mul(dt, mpas_add(mpas_mul(v_lo_p, s_lo), mpas_mul(v_lo_m, s_k)));
            cm = mpas_add(cm, mpas_mul(flux_lo, rdzw_k));
            res_lo = mpas_sub(res_lo, flux_lo);
        }
        vres_skc[QI3(s, k, cell, nlev, ncells)] = res_lo;
        if (k + 1 == nlev) vres_skc[QI3(s, nlev, cell, nlev, ncells)] = res_hi;
        float inc  = mpas_mul(neg_rdzw_k, mpas_sub(minus_f(res_hi), plus_f(res_lo)));
        float outg = mpas_mul(neg_rdzw_k, mpas_sub(plus_f(res_hi),  minus_f(res_lo)));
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
        scale_in_skc[idx]  = mpas_min(1.0f, mpas_max(0.0f, sc_in));
        scale_out_skc[idx] = mpas_min(1.0f, mpas_max(0.0f, sc_out));
    }
}

/* Split-scale finish for multi-card Round E (separate contiguous scale_in/scale_out (NT, K, C)); regional as in the
   one-card finish: a cell of the outer rings keeps its stage value. */
extern "C" __global__ void fct_finish_hvlimit_split_hybrid_v841(
    const int nlev, const int ncells, const int nedges,
    const int s_offset, const int owned_cells, const int check_finite,
    const int regional, const int bdy_mask_len, const int * __restrict__ bdy_mask_cell,
    const float * __restrict__ stage_skc,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_on_cell,
    const float * __restrict__ acoustic_sign,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ rdzw,
    const float2 * __restrict__ uh_skc,
    const float * __restrict__ vres_skc,
    const float * __restrict__ scale_in_skc,
    const float * __restrict__ scale_out_skc,
    const float * __restrict__ target_density,
    const float * __restrict__ mass_skc,
    float * __restrict__ output_full,
    int * __restrict__ invalid_flag)
{
    const int elem = blockDim.x * blockIdx.x + threadIdx.x;
    if (elem >= nlev * ncells) return;
    const int cell = elem % ncells;
    const int k = elem / ncells;
    if (regional) {
        const int bmc = (cell < bdy_mask_len) ? __ldg(&bdy_mask_cell[cell]) : 7;
        if (bmc > regional) {
#pragma unroll
            for (int s = 0; s < HEX_PACK_NT; ++s)
                output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = stage_skc[Q3(s, k, cell, nlev, ncells)];
            return;
        }
    }
    const int count = __ldg(&n_edges_on_cell[cell]);
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = __ldg(&inv_area_cell[cell]);
    const float rdzw_k = rdzw[k];
    const float density = target_density[C2(k, cell, ncells)];
    int ed[HEX_HOIST_CELL];
    int nb[HEX_HOIST_CELL];
    int is_c0[HEX_HOIST_CELL];
    float sg[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int e = live ? __ldg(&edges_on_cell[slot * ncells + cell]) : 0;
        const int c0 = live ? __ldg(&cells_on_edge[2 * e]) : 0;
        const int c1 = live ? __ldg(&cells_on_edge[2 * e + 1]) : 0;
        ed[slot] = e;
        sg[slot] = live ? -__ldg(&acoustic_sign[slot * ncells + cell]) : 0.0f;
        is_c0[slot] = (c0 == cell) ? 1 : 0;
        nb[slot] = (c0 == cell) ? c1 : c0;
    }
    const int validate_cell = (check_finite && cell < owned_cells) ? 1 : 0;
    int bad = 0;
#pragma unroll
    for (int s = 0; s < HEX_PACK_NT; ++s) {
        const long long idx = Q3(s, k, cell, nlev, ncells);
        const float sc_self_in  = scale_in_skc[idx];
        const float sc_self_out = scale_out_skc[idx];
        float val = mass_skc[idx];
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float f = uh_skc[QE3(s, k, ed[slot], nlev, nedges)].y;
                    const long long inb = Q3(s, k, nb[slot], nlev, ncells);
                    const float sc_nb_in  = scale_in_skc[inb];
                    const float sc_nb_out = scale_out_skc[inb];
                    const float flim = is_c0[slot]
                        ? mpas_add(mpas_mul(plus_f(f),  mpas_min(sc_self_out, sc_nb_in)),
                                   mpas_mul(minus_f(f), mpas_min(sc_self_in,  sc_nb_out)))
                        : mpas_add(mpas_mul(plus_f(f),  mpas_min(sc_nb_out,   sc_self_in)),
                                   mpas_mul(minus_f(f), mpas_min(sc_nb_in,    sc_self_out)));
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
                const long long i0 = Q3(s, k, c0, nlev, ncells);
                const long long i1 = Q3(s, k, c1, nlev, ncells);
                const float flim = mpas_add(
                    mpas_mul(plus_f(f),  mpas_min(scale_out_skc[i0], scale_in_skc[i1])),
                    mpas_mul(minus_f(f), mpas_min(scale_in_skc[i0],  scale_out_skc[i1])));
                val = mpas_add(val, mpas_mul(mpas_mul(sign, flim), inv_area));
            }
        }
        float fl_lo = vres_skc[QI3(s, k, cell, nlev, ncells)];
        if (k > 0) {
            const long long idn = Q3(s, k - 1, cell, nlev, ncells);
            fl_lo = mpas_add(
                mpas_mul(plus_f(fl_lo),  mpas_min(scale_out_skc[idn], sc_self_in)),
                mpas_mul(minus_f(fl_lo), mpas_min(sc_self_out,        scale_in_skc[idn])));
        }
        float fl_hi = vres_skc[QI3(s, k + 1, cell, nlev, ncells)];
        if (k + 1 < nlev) {
            const long long iup = Q3(s, k + 1, cell, nlev, ncells);
            fl_hi = mpas_add(
                mpas_mul(plus_f(fl_hi),  mpas_min(sc_self_out,        scale_in_skc[iup])),
                mpas_mul(minus_f(fl_hi), mpas_min(scale_out_skc[iup], sc_self_in)));
        }
        const float v = mpas_sub(val, mpas_mul(rdzw_k, mpas_sub(fl_hi, fl_lo)));
        const float raw_q = mpas_div(v, density);
        if (validate_cell && !isfinite(raw_q)) bad = 1;
        output_full[Q3(s_offset + s, k, cell, nlev, ncells)] = mpas_max(0.0f, raw_q);
    }
    if (bad) atomicOr(invalid_flag, 1);
}
"""


_FAST_TRANSPORT_RK12_SOURCE = _TRANSPORT_COMMON_HEADER + _FAST_TRANSPORT_RK12_BODY
_FAST_TRANSPORT_FCT_SOURCE = _TRANSPORT_COMMON_HEADER + _FAST_TRANSPORT_FCT_COMMON_BODY + _FAST_TRANSPORT_FCT_SINGLE_BODY
_FAST_TRANSPORT_FCT_SPLIT_SOURCE = _TRANSPORT_COMMON_HEADER + _FAST_TRANSPORT_FCT_COMMON_BODY + _FAST_TRANSPORT_FCT_SPLIT_BODY
# Full combined source string retained for static audits/tests.
_FAST_TRANSPORT_SOURCE = (
    _TRANSPORT_COMMON_HEADER
    + _FAST_TRANSPORT_RK12_BODY
    + _FAST_TRANSPORT_FCT_COMMON_BODY
    + _FAST_TRANSPORT_FCT_SINGLE_BODY
    + _FAST_TRANSPORT_FCT_SPLIT_BODY
)

_RK12_KERNEL_NAMES = frozenset((
    "transport_pack_skc_to_kcs_v841",
    "transport_edge_values_hybrid_v841",
    "transport_standard_finish_hybrid_v841",
))
_FCT_COMMON_KERNEL_NAMES = frozenset((
    "fct_source_old_hybrid_v841",
    "fct_minmax_from_source_hybrid_v841",
    "fct_mono_edge_and_residual_hybrid_v841",
))
_FCT_SINGLE_KERNEL_NAMES = frozenset((
    "fct_vh_low_order_scale_hybrid_v841",
    "fct_finish_hvlimit_hybrid_v841",
))
_FCT_SPLIT_KERNEL_NAMES = frozenset((
    "fct_vh_low_order_scale_split_hybrid_v841",
    "fct_finish_hvlimit_split_hybrid_v841",
))

# --------------------------------------------------------------------------------------------------
# Wave 5 (experimental opt-in WOOF_HEX_FAST_WAVE5=1 inside the fast path; turbo_controls.fast_wave5_enabled).
# With the switch unset none of this is compiled or launched: the sources above, their module keys and the
# launch sequence are the 0.7.1 ones.  With it set:
#   * the scalar-transport arithmetic helpers are plain operators under fast numerics (HEX_NUMERICS_FAST, which
#     compiles with --fmad=true), so a*b+c contracts to one FFMA; any other numerics keeps the __f*_rn forms;
#   * cells are hoisted into 6 register slots instead of 10 (cells with 7+ edges take the unhoisted loop);
#   * the third-order vertical flux multiplies by 1/12 instead of dividing by 12;
#   * the multi-card FCT writes the low-order and residual edge fluxes as two planes instead of one float2
#     plane, and releases the low-order plane before the Round E halo exchange (the finish reads only the
#     residual plane).  The split itself moves no value: it reads back the same words.
# --------------------------------------------------------------------------------------------------

_W5_ARITH = r"""
#if defined(HEX_NUMERICS_FAST) && HEX_NUMERICS_FAST
/* Wave 5, fast numerics only: plain operators, so --fmad=true may contract a*b+c into one FFMA. */
__device__ __forceinline__ float mpas_add(float a, float b) { return a + b; }
__device__ __forceinline__ float mpas_sub(float a, float b) { return a - b; }
__device__ __forceinline__ float mpas_mul(float a, float b) { return a * b; }
__device__ __forceinline__ float mpas_div(float a, float b) { return a / b; }
#else
__device__ __forceinline__ float mpas_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float mpas_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float mpas_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float mpas_div(float a, float b) { return __fdiv_rn(a, b); }
#endif
"""


def _w5_replace(source: str, old: str, new: str, count: int = 1) -> str:
    """Replace ``old`` exactly ``count`` times, or refuse by name (the Wave-5 sources are derived from 0.7.1's)."""
    found = source.count(old)
    if found != count:
        raise RuntimeError(f"Wave-5 transport source derivation: expected {count} of {old[:60]!r}, found {found}")
    return source.replace(old, new)


_TARGET_DENSITY_SOURCE_W5 = _w5_replace(
    _TARGET_DENSITY_SOURCE,
    "#define HEX_HOIST_CELL 10\n\n"
    "__device__ __forceinline__ float mpas_add(float a, float b) { return __fadd_rn(a, b); }\n"
    "__device__ __forceinline__ float mpas_sub(float a, float b) { return __fsub_rn(a, b); }\n"
    "__device__ __forceinline__ float mpas_mul(float a, float b) { return __fmul_rn(a, b); }\n",
    "#define HEX_HOIST_CELL 6\n" + _W5_ARITH,
)

_TRANSPORT_COMMON_HEADER_W5 = _w5_replace(
    _w5_replace(
        _w5_replace(
            _TRANSPORT_COMMON_HEADER,
            "#define HEX_HOIST_CELL 10\n\n"
            "__device__ __forceinline__ float mpas_add(float a, float b) { return __fadd_rn(a, b); }\n"
            "__device__ __forceinline__ float mpas_sub(float a, float b) { return __fsub_rn(a, b); }\n"
            "__device__ __forceinline__ float mpas_mul(float a, float b) { return __fmul_rn(a, b); }\n"
            "__device__ __forceinline__ float mpas_div(float a, float b) { return __fdiv_rn(a, b); }\n",
            "#define HEX_HOIST_CELL 6\n" + _W5_ARITH,
        ),
        "static __device__ constexpr float mpas_third_order_denominator = 12.0f;",
        "static __device__ constexpr float mpas_inv_12 = 1.0f / 12.0f;",
    ),
    "        mpas_third_order_denominator);",
    "        mpas_inv_12);",
    count=2,
)
_TRANSPORT_COMMON_HEADER_W5 = _w5_replace(
    _w5_replace(_TRANSPORT_COMMON_HEADER_W5, "const float centered = mpas_div(", "const float centered = mpas_mul("),
    "const float upwind = mpas_div(", "const float upwind = mpas_mul(")


def _w5_kernel_text(body: str, name: str) -> str:
    """The text of one extern "C" kernel of ``body``, from its signature to its closing brace."""
    head = f'extern "C" __global__ void {name}('
    start = body.find(head)
    end = body.find("\n}\n", start)
    if start < 0 or end < 0 or body.count(head) != 1:
        raise RuntimeError(f"Wave-5 transport source derivation: kernel {name} not found once")
    return body[start:end + 3]


def _w5_splituh_body() -> str:
    """The three multi-card FCT kernels of 0.7.1 with the float2 (low, residual) edge plane split in two."""
    mono = _w5_kernel_text(_FAST_TRANSPORT_FCT_COMMON_BODY, "fct_mono_edge_and_residual_hybrid_v841")
    mono = _w5_replace(mono, "fct_mono_edge_and_residual_hybrid_v841(", "fct_mono_edge_and_residual_splituh_w5_v841(")
    mono = _w5_replace(mono, "    float2 * __restrict__ uh_skc,\n",
                       "    float * __restrict__ uh_low_skc,\n    float * __restrict__ uh_res_skc,\n")
    mono = _w5_replace(
        mono,
        "            uh_skc[QE3(s, k, edge, nlev, nedges)] = make_float2(up, hr);\n",
        "            const long long uei = QE3(s, k, edge, nlev, nedges);\n"
        "            uh_low_skc[uei] = up;\n"
        "            uh_res_skc[uei] = hr;\n",
    )
    scale = _w5_kernel_text(_FAST_TRANSPORT_FCT_SPLIT_BODY, "fct_vh_low_order_scale_split_hybrid_v841")
    scale = _w5_replace(scale, "fct_vh_low_order_scale_split_hybrid_v841(", "fct_vh_low_order_scale_splituh_w5_v841(")
    scale = _w5_replace(scale, "    const float2 * __restrict__ uh_skc,\n",
                        "    const float * __restrict__ uh_low_skc,\n    const float * __restrict__ uh_res_skc,\n")
    scale = _w5_replace(
        scale,
        "                    const float2 uh = uh_skc[QE3(s, k, ed[slot], nlev, nedges)];\n",
        "                    const long long uei = QE3(s, k, ed[slot], nlev, nedges);\n"
        "                    const float2 uh = make_float2(uh_low_skc[uei], uh_res_skc[uei]);\n",
    )
    scale = _w5_replace(
        scale,
        "                const float2 uh = uh_skc[QE3(s, k, edge, nlev, nedges)];\n",
        "                const long long uei = QE3(s, k, edge, nlev, nedges);\n"
        "                const float2 uh = make_float2(uh_low_skc[uei], uh_res_skc[uei]);\n",
    )
    finish = _w5_kernel_text(_FAST_TRANSPORT_FCT_SPLIT_BODY, "fct_finish_hvlimit_split_hybrid_v841")
    finish = _w5_replace(finish, "fct_finish_hvlimit_split_hybrid_v841(", "fct_finish_hvlimit_splituh_w5_v841(")
    finish = _w5_replace(finish, "    const float2 * __restrict__ uh_skc,\n", "    const float * __restrict__ uh_res_skc,\n")
    finish = _w5_replace(finish, "uh_skc[QE3(s, k, ed[slot], nlev, nedges)].y", "uh_res_skc[QE3(s, k, ed[slot], nlev, nedges)]")
    finish = _w5_replace(finish, "uh_skc[QE3(s, k, e, nlev, nedges)].y", "uh_res_skc[QE3(s, k, e, nlev, nedges)]")
    if "uh_skc" in mono + scale + finish:
        raise RuntimeError("Wave-5 transport source derivation: a float2 uh_skc access is left in the split kernels")
    return ("\n/* Wave 5: multi-card FCT with separate low-order / residual edge planes */\n"
            + mono + "\n" + scale + "\n" + finish)


_FAST_TRANSPORT_FCT_SPLITUH_W5_BODY = _w5_splituh_body()
_FAST_TRANSPORT_RK12_SOURCE_W5 = _TRANSPORT_COMMON_HEADER_W5 + _FAST_TRANSPORT_RK12_BODY
_FAST_TRANSPORT_FCT_SOURCE_W5 = (
    _TRANSPORT_COMMON_HEADER_W5 + _FAST_TRANSPORT_FCT_COMMON_BODY + _FAST_TRANSPORT_FCT_SINGLE_BODY
)
_FAST_TRANSPORT_FCT_SPLIT_SOURCE_W5 = (
    _TRANSPORT_COMMON_HEADER_W5 + _FAST_TRANSPORT_FCT_COMMON_BODY + _FAST_TRANSPORT_FCT_SPLIT_BODY
    + _FAST_TRANSPORT_FCT_SPLITUH_W5_BODY
)
_W5_SPLITUH_KERNEL_NAMES = frozenset((
    "fct_mono_edge_and_residual_splituh_w5_v841",
    "fct_vh_low_order_scale_splituh_w5_v841",
    "fct_finish_hvlimit_splituh_w5_v841",
))
TRANSPORT_W5_MODULE_PREFIX = "hexcore.cuda_transport_fast_v841.hyb9_w5"
TARGET_MODULE_KEY = "hexcore.cuda_transport_fast_v841.target.v1"
TARGET_W5_MODULE_KEY = "hexcore.cuda_transport_fast_v841.target.w5"
TRANSPORT_MODULE_PREFIX = "hexcore.cuda_transport_fast_v841.hyb8"


def _wave5() -> bool:
    from .turbo_controls import fast_wave5_enabled
    return fast_wave5_enabled()


_FAST_KERNELS: dict[tuple[Any, str, str, int], Any] = {}
_COMPILE_LOCK = threading.Lock()
_DUMMY_F32_CACHE: dict[int, Any] = {}
_DUMMY_I32_CACHE: dict[int, Any] = {}
_PACK_CHUNK_MAX = 16


def transport_overlap_asked() -> bool:
    import os
    return os.environ.get("WOOF_HEX_FAST_TR_OVERLAP", "0").strip().lower() in ("1", "on", "true", "yes")


def _transport_inline_overlap_admitted(halo_exchange: Any) -> bool:
    """WOOF_HEX_FAST_TR_OVERLAP=1 (experimental, off by default): overlap pass 0's FCT source/min-max with Round D #3
    and the stage-3 split-flux accumulation with Round B, on a same-host or NCCL rank transport."""
    if not transport_overlap_asked():
        return False
    from .partition_samehost_v841 import SameHostHaloExchanger
    from .partition_samehost_transport_v841 import SameHostTransport
    from .partition_process_transport_v841 import ProcessHaloTransport
    from .partition_samehost_pipeline_v841 import StepSlotTransport
    from .partition_nccl_transport_v841 import NcclHaloTransport

    if type(halo_exchange) is not SameHostHaloExchanger:
        return False
    return type(getattr(halo_exchange, "link", None)) in (
        ProcessHaloTransport,
        SameHostTransport,
        StepSlotTransport,
        NcclHaloTransport,
    )


def _get_dummy_f32(cp: Any) -> Any:
    dev = int(cp.cuda.Device().id)
    arr = _DUMMY_F32_CACHE.get(dev)
    if arr is None:
        arr = cp.zeros((1,), dtype=cp.float32)
        _DUMMY_F32_CACHE[dev] = arr
    return arr


def _get_dummy_i32(cp: Any) -> Any:
    dev = int(cp.cuda.Device().id)
    arr = _DUMMY_I32_CACHE.get(dev)
    if arr is None:
        arr = cp.zeros((1,), dtype=cp.int32)
        _DUMMY_I32_CACHE[dev] = arr
    return arr


def _get_target_unit_kernel(name: str, kernel_cache: Any | None, *, w5: bool = False) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), "target.w5" if w5 else "target.v1", name, 0)
    k = _FAST_KERNELS.get(key)
    if k is None:
        with _COMPILE_LOCK:
            k = _FAST_KERNELS.get(key)
            if k is None:
                if w5:
                    k = cache.raw_kernel(name, _TARGET_DENSITY_SOURCE_W5, module_key=TARGET_W5_MODULE_KEY)
                else:
                    k = cache.raw_kernel(name, _TARGET_DENSITY_SOURCE, module_key=TARGET_MODULE_KEY)
                _FAST_KERNELS[key] = k
    return k


def _get_target_kernel(kernel_cache: Any | None, *, w5: bool = False) -> Any:
    return _get_target_unit_kernel("transport_target_density_fast_v841", kernel_cache, w5=w5)


def _width_module(prefix: str, tu_tag: str, body: str, nt: int) -> tuple[str, str]:
    """(module key, source) of one transport unit compiled for chunks of ``nt`` species."""
    return f"{prefix}.{tu_tag}.nt{int(nt)}", f"#define HEX_PACK_NT {int(nt)}\n" + body


def _get_kernel(
    name: str, nt: int, kernel_cache: Any | None, *, split_fct: bool = False, w5: bool = False
) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    if name in _W5_SPLITUH_KERNEL_NAMES and not w5:
        raise ValueError(f"{name} is a Wave-5 kernel (WOOF_HEX_FAST_WAVE5=1 only)")
    if name in _RK12_KERNEL_NAMES:
        tu_tag = "rk12"
        body = _FAST_TRANSPORT_RK12_SOURCE_W5 if w5 else _FAST_TRANSPORT_RK12_SOURCE
    elif (name in _FCT_SPLIT_KERNEL_NAMES or name in _W5_SPLITUH_KERNEL_NAMES
          or (split_fct and name in _FCT_COMMON_KERNEL_NAMES)):
        tu_tag = "fct_split"
        body = _FAST_TRANSPORT_FCT_SPLIT_SOURCE_W5 if w5 else _FAST_TRANSPORT_FCT_SPLIT_SOURCE
    else:
        tu_tag = "fct"
        body = _FAST_TRANSPORT_FCT_SOURCE_W5 if w5 else _FAST_TRANSPORT_FCT_SOURCE
    key = (id(cache), ("w5." if w5 else "") + tu_tag, name, int(nt))
    k = _FAST_KERNELS.get(key)
    if k is None:
        with _COMPILE_LOCK:
            k = _FAST_KERNELS.get(key)
            if k is None:
                prefix = TRANSPORT_W5_MODULE_PREFIX if w5 else TRANSPORT_MODULE_PREFIX
                key_, src = _width_module(prefix, tu_tag, body, nt)
                k = cache.raw_kernel(name, src, module_key=key_)
                _FAST_KERNELS[key] = k
    return k


def _launch(
    name: str, nt: int, count: int, args: tuple[Any, ...], kernel_cache: Any | None, *,
    split_fct: bool = False, w5: bool = False,
) -> None:
    if count <= 0:
        return
    threads = 256
    blocks = (int(count) + threads - 1) // threads
    _get_kernel(name, nt, kernel_cache, split_fct=split_fct, w5=w5)((blocks,), (threads,), args)


def _launch_pack(
    nt: int, nlev: int, ncells: int, s_off: int, src: Any, dst: Any, kernel_cache: Any | None, *, w5: bool = False
) -> None:
    tiles = ((ncells + 127) // 128) * nlev
    _get_kernel("transport_pack_skc_to_kcs_v841", nt, kernel_cache, w5=w5)(
        (tiles,), (128,), (np.int32(nlev), np.int32(ncells), np.int32(s_off), src, dst)
    )


def _check_scalars_finite(
    scalars: Any, owned_cells: int, validation_flag: Any | None, kernel_cache: Any | None
) -> None:
    """Validate finiteness of owned cells after regional boundary adjustment."""
    if validation_flag is None:
        return
    ntracers, nlev, ncells = map(int, scalars.shape)
    own_c = min(int(owned_cells), ncells)
    total = ntracers * nlev * own_c
    if total <= 0:
        return
    threads = 256
    blocks = (total + threads - 1) // threads
    _get_target_unit_kernel("check_scalars_finite_v841", kernel_cache)(
        (blocks,),
        (threads,),
        (np.int32(ntracers), np.int32(nlev), np.int32(ncells), np.int32(own_c), scalars, validation_flag),
    )


def _validate_transport_carriers(scalar_old: Any, scalar_tendency: Any | None) -> None:
    """Validate exact float32 C-contiguous carrier invariants before raw kernel launches."""
    if (
        scalar_old.ndim != 3
        or scalar_old.dtype != np.float32
        or not bool(scalar_old.flags.c_contiguous)
    ):
        raise ValueError(
            f"scalar_old must be 3-D C-contiguous float32, got shape={scalar_old.shape} "
            f"dtype={scalar_old.dtype} c_contiguous={scalar_old.flags.c_contiguous}"
        )
    if scalar_tendency is not None:
        if (
            tuple(scalar_tendency.shape) != tuple(scalar_old.shape)
            or scalar_tendency.dtype != np.float32
            or not bool(scalar_tendency.flags.c_contiguous)
            or type(scalar_tendency) is not type(scalar_old)
            or getattr(scalar_tendency, "device", None) != getattr(scalar_old, "device", None)
        ):
            raise ValueError(
                f"scalar_tendency must match scalar_old shape/dtype/device and be C-contiguous float32, "
                f"got shape={scalar_tendency.shape} dtype={scalar_tendency.dtype} "
                f"c_contiguous={scalar_tendency.flags.c_contiguous}"
            )


def _chunk_plan(ntracers: int, max_chunk: int = _PACK_CHUNK_MAX) -> list[tuple[int, int]]:
    out = []
    pos = 0
    cap = max(1, min(_PACK_CHUNK_MAX, int(max_chunk)))
    while pos < ntracers:
        step = min(cap, ntracers - pos)
        out.append((pos, step))
        pos += step
    return out


def _budget_chunk_plan(ntracers: int, nlev: int, ncells: int, nedges: int, max_chunk: int = _PACK_CHUNK_MAX) -> list[tuple[int, int]]:
    """Cap per-chunk tracer count so FCT live scratch stays inside WOOF_HEX_FAST_TRANSPORT_BUDGET_MB (default 1536 MiB,
    512 with small work areas, woof.hex.fast_memory)."""
    import os
    from .fast_memory import small_work
    raw = os.environ.get("WOOF_HEX_FAST_TRANSPORT_BUDGET_MB", "").strip()
    budget_mb = int(raw) if raw else 512 if small_work() else 1536
    cap = max(1, min(_PACK_CHUNK_MAX, int(max_chunk)))
    if budget_mb > 0:
        # Live FCT stage-3 buffers per tracer: source_old(1) + minmax(2) + uh_skc(2*nedges) + mass(1) + vres(1) + scale(2)
        per_tracer_bytes = ((6 * nlev + 1) * ncells + 2 * nlev * nedges) * 4
        if per_tracer_bytes > 0:
            cap = min(cap, max(1, (budget_mb << 20) // per_tracer_bytes))
    return _chunk_plan(ntracers, max_chunk=cap)


def _stage12_target_weight(rk_step: int, config_time_integration_order: int) -> np.float32:
    if rk_step == 1 and int(config_time_integration_order) == 3:
        return np.float32(1.0 / 3.0)
    if rk_step in (1, 2):
        return np.float32(0.5)
    return np.float32(1.0)


def _compute_rk3_target_density(
    cp: Any,
    *,
    nlev: int,
    ncells: int,
    nedges: int,
    dt3: np.float32,
    counts: Any,
    edges_t: Any,
    signs_t: Any,
    dv: Any,
    inv_area: Any,
    uh_avg: Any,
    ww_avg: Any,
    rdzw: Any,
    rho0: Any,
    target_flag: Any | None,
    garbage_cell: int | None = None,
    bdy_mask_cell: Any | None = None,
    bind_density_pool: Any | None = None,
    kernel_cache: Any | None,
    w5: bool = False,
) -> Any:
    """Compute exact MPAS-A v8.4.1 split-transport RK3 continuity target density + fused validation."""
    target = cp.empty_like(rho0)
    if garbage_cell is not None and bind_density_pool is not None:
        bind_density_pool(target)
    lpt = 8 if nlev >= 8 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    dummy_i32 = _get_dummy_i32(cp)
    has_bdy = 1 if bdy_mask_cell is not None else 0
    bdy_arr = bdy_mask_cell if has_bdy else dummy_i32
    bdy_len = int(bdy_mask_cell.size) if has_bdy else 0
    own_flag = target_flag is None
    if own_flag:
        capturing = bool(getattr(cp.cuda.get_current_stream(), "is_capturing", lambda: False)())
        tflag = dummy_i32 if capturing else cp.zeros((1,), dtype=cp.int32)
        check_valid = 0 if capturing else 1
    else:
        tflag = target_flag
        check_valid = 1
    gcell = -1 if garbage_cell is None else int(garbage_cell)
    count = ncells * nchunks
    if count > 0:
        threads = 256
        blocks = (int(count) + threads - 1) // threads
        _get_target_kernel(kernel_cache, w5=w5)(
            (blocks,),
            (threads,),
            (
                np.int32(nlev), np.int32(ncells), np.int32(nedges),
                dt3, np.int32(gcell),
                np.int32(has_bdy), np.int32(bdy_len), np.int32(check_valid),
                bdy_arr, counts, edges_t, signs_t, dv, inv_area,
                uh_avg, ww_avg, rdzw, rho0, target, tflag, np.int32(lpt),
            ),
        )
    if own_flag and check_valid and int(tflag.get()[0]) != 0:
        raise ValueError("non-positive or non-finite RK3 transport target density")
    return target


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
    column_flag: Any | None = None,
    owned_cells: int | None = None,
    check_finite: bool = True,
    halo_exchange: Any | None = None,
    kernel_cache: Any | None = None,
) -> Any:
    """Run all 3 split-transport RK stages (RK1, RK2 unlimited + RK3 monotonic FCT).

    Supports both single-card (``halo_exchange=None``) and multi-card
    (``halo_exchange`` emitting Round D before RK1/RK2/RK3 and ``fct_scale_parts``
    Round E exchanges inside RK3 FCT; caller emits final Round D after return).
    """
    cp = _base._cupy()
    from .cuda_dycore_fast_v841 import fast_stencil_layout, get_adv_pair_sm

    _validate_transport_carriers(scalar_old, scalar_tendency)
    w5 = _wave5()
    ntracers, nlev, ncells = (int(scalar_old.shape[0]), int(scalar_old.shape[1]), int(scalar_old.shape[2]))
    nedges = int(uh_avg.shape[1])
    rho0 = rho_zz_old
    rho1 = rho_zz_new
    has_source = 1 if scalar_tendency is not None else 0
    vcoef = np.float32(config_coef_3rd_order)
    own_c = ncells if owned_cells is None else int(owned_cells)

    counts = mesh.n_edges_on_cell
    edges_native = mesh.edges_on_cell
    cells_on_cell_native = mesh.cells_on_cell
    cells_on_edge = mesh.cells_on_edge
    signs_native = mesh.edge_sign_on_cell
    dv = mesh.dv_edge
    inv_area = context.inv_area_cell

    (adv_t, adv3_t, adv_cells_t) = fast_stencil_layout(
        (coefficients.adv_coefs, coefficients.adv_coefs_3rd, coefficients.adv_cells_for_edge), nedges
    )
    adv_pair_sm = get_adv_pair_sm(adv_t, adv3_t, kernel_cache)
    (edges_t, signs_t) = fast_stencil_layout((edges_native, signs_native), ncells)
    (coc_t,) = fast_stencil_layout((cells_on_cell_native,), ncells)
    n_adv = coefficients.n_adv_cells_for_edge

    dummy_i32 = _get_dummy_i32(cp)
    dummy_f32 = _get_dummy_f32(cp)
    src_full = scalar_tendency if has_source else dummy_f32
    tflag = column_flag if column_flag is not None else (validation_flag if validation_flag is not None else dummy_i32)
    vflag = dummy_i32 if validation_flag is None else validation_flag
    check_fin = 1 if (check_finite and validation_flag is not None) else 0

    dt3 = np.float32(stages[-1].large_timestep)
    target_rk3 = _compute_rk3_target_density(
        cp,
        nlev=nlev, ncells=ncells, nedges=nedges, dt3=dt3,
        counts=counts, edges_t=edges_t, signs_t=signs_t, dv=dv, inv_area=inv_area,
        uh_avg=uh_avg, ww_avg=ww_avg, rdzw=rdzw, rho0=rho0,
        target_flag=(column_flag if column_flag is not None else validation_flag),
        kernel_cache=kernel_cache,
        w5=w5,
    )

    lpt = 8 if nlev >= 8 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    edge_threads = nedges * nchunks
    cell_threads = nlev * ncells

    if halo_exchange is not None:
        # Multi-card path: stage-outer for Rounds D1/D2/D3, exact fct_scale_parts for Round E.
        # Derive s12_chunk strictly from rank-uniform per_pass (NEVER from rank-local ncells/nedges)
        # so every rank compiles the exact same module inventory and nt widths.
        per_pass = _base.limiter_species_per_pass(ntracers, halo_exchange)
        passes = [(first, min(first + per_pass, ntracers)) for first in range(0, ntracers, per_pass)]
        parts = len(passes)
        s12_chunk = min(_PACK_CHUNK_MAX, per_pass)

        # Preserve start_levels_read_only = True: Round D #1 scatters in place.
        scalar_stage = cp.array(scalar_old, copy=True)

        # Stages 1 & 2 (unlimited, stage-outer with Round D before each stage)
        for st_idx, st in enumerate(stages[:-1]):
            halo_exchange.round_transport(scalar_stage)
            dt_st = np.float32(st.large_timestep)
            w_st = _stage12_target_weight(st_idx + 1, config_time_integration_order)
            next_stage = cp.empty_like(scalar_old)
            for s_off, nt in _chunk_plan(ntracers, max_chunk=s12_chunk):
                stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
                edge_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)
                _launch_pack(nt, nlev, ncells, s_off, scalar_stage, stage_pk, kernel_cache, w5=w5)
                _launch("transport_edge_values_hybrid_v841", nt, edge_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges), vcoef,
                         np.int32(0), np.int32(5), dummy_i32, dv, cells_on_edge,
                         stage_pk, uh_avg, adv_pair_sm, n_adv, adv_cells_t, edge_skc, np.int32(lpt)),
                        kernel_cache, w5=w5)
                del stage_pk
                _launch("transport_standard_finish_hybrid_v841", nt, cell_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                         np.int32(s_off), np.int32(s_off), np.int32(s_off),
                         np.int32(own_c), np.int32(check_fin),
                         dt_st, vcoef, w_st, np.int32(has_source),
                         np.int32(0), np.int32(5), np.int32(0), dummy_i32,
                         counts, edges_t, signs_t, inv_area, uh_avg, ww_avg, fzm, fzp, rdzw,
                         edge_skc, scalar_stage, scalar_old, rho0, rho1, src_full,
                         next_stage, tflag, vflag),
                        kernel_cache, w5=w5)
                del edge_skc
            scalar_stage = next_stage

        # Stage 3 (monotonic FCT with Round D #3 + fct_scale_parts Round E passes)
        def _pass_source_minmax(p_off: int, p_nt: int) -> tuple[Any, Any, int, Any]:
            # A pass's old-level source and its neighbour min/max read scalar_old (owned and halo, complete since
            # the step began), never the Round D #3 stage block, so they can run while D #3 is in flight.
            if has_source:
                p_source = cp.empty((p_nt, nlev, ncells), dtype=cp.float32)
                _launch("fct_source_old_hybrid_v841", p_nt, cell_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(p_off), np.int32(-1), dt3,
                         scalar_old, src_full, rho0, p_source),
                        kernel_cache, split_fct=True, w5=w5)
                p_src, p_src_off = p_source, 0
            else:
                p_source, p_src, p_src_off = None, scalar_old, p_off
            p_minmax = cp.empty((p_nt, nlev, ncells, 2), dtype=cp.float32)
            _launch("fct_minmax_from_source_hybrid_v841", p_nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(p_src_off),
                     counts, coc_t, p_src, p_minmax),
                    kernel_cache, split_fct=True, w5=w5)
            return p_source, p_src, p_src_off, p_minmax

        # WOOF_HEX_FAST_TR_OVERLAP=1 (experimental, off by default): pass 0's source and min/max run as the
        # interior work of Round D #3.  Same kernels, same inputs, same words; only the order on the card changes.
        pass0_precomputed: tuple[Any, Any, int, Any] | None = None
        inline_overlap = bool(passes) and _transport_inline_overlap_admitted(halo_exchange)
        if inline_overlap:
            d3_out: list[Any] = []

            def _d3_minmax_work(_first=passes[0][0], _nt=passes[0][1] - passes[0][0], _out=d3_out) -> None:
                if _out:
                    raise RuntimeError("round_transport D3 interior_work invoked twice (expected once)")
                _out.append(_pass_source_minmax(_first, _nt))

            try:
                halo_exchange.round_transport(scalar_stage, interior_work=_d3_minmax_work)
            finally:
                del _d3_minmax_work
            if len(d3_out) != 1:
                raise RuntimeError(f"round_transport D3 interior_work invoked {len(d3_out)} times (expected 1)")
            pass0_precomputed = d3_out.pop()
        else:
            halo_exchange.round_transport(scalar_stage)

        output = cp.empty_like(scalar_old)
        for part, (first, last) in enumerate(passes):
            s_off = first
            nt = last - first

            if pass0_precomputed is not None:
                source_old_skc, src_arr, src_off, minmax_skc = pass0_precomputed
                pass0_precomputed = None
            else:
                source_old_skc, src_arr, src_off, minmax_skc = _pass_source_minmax(s_off, nt)

            # Release stage_pk BEFORE allocating mass/vres/scale -> peak scratch <= p*(6A+I+2H).
            stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
            _launch_pack(nt, nlev, ncells, s_off, scalar_stage, stage_pk, kernel_cache, w5=w5)
            if w5:
                # Wave 5: the edge flux as a low-order plane and a residual plane (same words as the float2 pair).
                uh_low_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)
                uh_res_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)
                _launch("fct_mono_edge_and_residual_splituh_w5_v841", nt, edge_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(src_off),
                         dt3, vcoef, np.int32(0),
                         stage_pk, src_arr, uh_avg, dv, cells_on_edge, dummy_i32,
                         adv_pair_sm, n_adv, adv_cells_t, uh_low_skc, uh_res_skc, np.int32(lpt)),
                        kernel_cache, split_fct=True, w5=True)
            else:
                uh_skc = cp.empty((nt, nlev, nedges, 2), dtype=cp.float32)
                _launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(src_off),
                         dt3, vcoef, np.int32(0),
                         stage_pk, src_arr, uh_avg, dv, cells_on_edge, dummy_i32,
                         adv_pair_sm, n_adv, adv_cells_t, uh_skc, np.int32(lpt)),
                        kernel_cache, split_fct=True)
            del stage_pk

            mass_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
            vres_skc = cp.empty((nt, nlev + 1, ncells), dtype=cp.float32)
            scale_in_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
            scale_out_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
            if w5:
                _launch("fct_vh_low_order_scale_splituh_w5_v841", nt, cell_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                         np.int32(s_off), np.int32(src_off), np.int32(-1), dt3, vcoef,
                         counts, edges_t, signs_t, inv_area,
                         scalar_stage, src_arr, rho0, ww_avg, fzm, fzp, rdzw,
                         uh_low_skc, uh_res_skc, minmax_skc, target_rk3,
                         mass_skc, vres_skc, scale_in_skc, scale_out_skc),
                        kernel_cache, split_fct=True, w5=True)
                # The low-order plane is read by nothing after the scale kernel: release it before Round E.
                del uh_low_skc
                uh_skc = uh_res_skc
                del uh_res_skc
                finish_name = "fct_finish_hvlimit_splituh_w5_v841"
            else:
                _launch("fct_vh_low_order_scale_split_hybrid_v841", nt, cell_threads,
                        (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                         np.int32(s_off), np.int32(src_off), np.int32(-1), dt3, vcoef,
                         counts, edges_t, signs_t, inv_area,
                         scalar_stage, src_arr, rho0, ww_avg, fzm, fzp, rdzw,
                         uh_skc, minmax_skc, target_rk3,
                         mass_skc, vres_skc, scale_in_skc, scale_out_skc),
                        kernel_cache, split_fct=True)
                finish_name = "fct_finish_hvlimit_split_hybrid_v841"
            del src_arr, source_old_skc, minmax_skc

            if parts == 1:
                halo_exchange.round_fct_scale(scale_in_skc, scale_out_skc)
            elif inline_overlap and part + 1 < len(passes):
                # The next pass's source and min/max read scalar_old alone, so they run while this pass's scales travel.
                e_out: list[Any] = []

                def _e_minmax_work(_first=passes[part + 1][0], _nt=passes[part + 1][1] - passes[part + 1][0],
                                   _out=e_out) -> None:
                    if _out:
                        raise RuntimeError("round_fct_scale interior_work invoked twice (expected once)")
                    _out.append(_pass_source_minmax(_first, _nt))

                try:
                    halo_exchange.round_fct_scale(scale_in_skc, scale_out_skc, part=part, parts=parts,
                                                  interior_work=_e_minmax_work)
                finally:
                    del _e_minmax_work
                if len(e_out) != 1:
                    raise RuntimeError(f"round_fct_scale interior_work invoked {len(e_out)} times (expected 1)")
                pass0_precomputed = e_out.pop()
            else:
                halo_exchange.round_fct_scale(scale_in_skc, scale_out_skc, part=part, parts=parts)

            _launch(finish_name, nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                     np.int32(s_off), np.int32(own_c), np.int32(check_fin),
                     np.int32(0), np.int32(0), dummy_i32, dummy_f32,
                     counts, edges_t, signs_t, cells_on_edge, inv_area, rdzw,
                     uh_skc, vres_skc, scale_in_skc, scale_out_skc, target_rk3, mass_skc,
                     output, vflag),
                    kernel_cache, split_fct=True, w5=w5)
            del uh_skc, vres_skc, scale_in_skc, scale_out_skc, mass_skc

        return output

    # Single-card path (halo_exchange is None)
    # Write RK2 directly into output[s_off:s_off+nt] (reused as RK3 stage input before
    # global fct_finish_hvlimit writes final values without reading stage_skc) so live
    # per-pass FCT scratch is strictly <= p*(6A+I+2H) even with has_source=1!
    output = cp.empty_like(scalar_old)
    n_pre = len(stages) - 1
    for s_off, nt in _budget_chunk_plan(ntracers, nlev, ncells, nedges):
        stage_pk = cp.empty((nlev, ncells, nt), dtype=cp.float32)
        stage_skc = scalar_old[s_off:s_off + nt]
        edge_skc = cp.empty((nt, nlev, nedges), dtype=cp.float32)

        # Stages 1 & 2 (unlimited)
        for st_idx, st in enumerate(stages[:-1]):
            dt_st = np.float32(st.large_timestep)
            w_st = _stage12_target_weight(st_idx + 1, config_time_integration_order)
            _launch_pack(nt, nlev, ncells, s_off if st_idx == 0 else 0,
                         scalar_old if st_idx == 0 else stage_skc, stage_pk, kernel_cache, w5=w5)
            is_last_pre = (st_idx == n_pre - 1)
            next_skc = output[s_off:s_off + nt] if is_last_pre else cp.empty((nt, nlev, ncells), dtype=cp.float32)
            _launch("transport_edge_values_hybrid_v841", nt, edge_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges), vcoef,
                     np.int32(0), np.int32(5), dummy_i32, dv, cells_on_edge,
                     stage_pk, uh_avg, adv_pair_sm, n_adv, adv_cells_t, edge_skc, np.int32(lpt)),
                    kernel_cache, w5=w5)
            _launch("transport_standard_finish_hybrid_v841", nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                     np.int32(s_off), np.int32(0), np.int32(0),
                     np.int32(own_c), np.int32(check_fin),
                     dt_st, vcoef, w_st, np.int32(has_source),
                     np.int32(0), np.int32(5), np.int32(0), dummy_i32,
                     counts, edges_t, signs_t, inv_area, uh_avg, ww_avg, fzm, fzp, rdzw,
                     edge_skc, stage_skc, scalar_old, rho0, rho1, src_full,
                     next_skc, tflag, vflag),
                    kernel_cache, w5=w5)
            stage_skc = next_skc

        del edge_skc
        # Stage 3 (monotonic FCT: live per-pass scratch strictly <= p*(6A+I+2H)!)
        if has_source:
            source_old_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
            _launch("fct_source_old_hybrid_v841", nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(s_off), np.int32(-1), dt3,
                     scalar_old, src_full, rho0, source_old_skc),
                    kernel_cache, w5=w5)
            src_arr = source_old_skc
            src_off = 0
        else:
            source_old_skc = None
            src_arr = scalar_old
            src_off = s_off

        minmax_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_minmax_from_source_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(src_off),
                 counts, coc_t, src_arr, minmax_skc),
                kernel_cache, w5=w5)

        _launch_pack(nt, nlev, ncells, 0, stage_skc, stage_pk, kernel_cache, w5=w5)
        uh_skc = cp.empty((nt, nlev, nedges, 2), dtype=cp.float32)
        _launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(src_off),
                 dt3, vcoef, np.int32(0),
                 stage_pk, src_arr, uh_avg, dv, cells_on_edge, dummy_i32,
                 adv_pair_sm, n_adv, adv_cells_t, uh_skc, np.int32(lpt)),
                kernel_cache, w5=w5)
        del stage_pk

        mass_skc = cp.empty((nt, nlev, ncells), dtype=cp.float32)
        vres_skc = cp.empty((nt, nlev + 1, ncells), dtype=cp.float32)
        scale_skc = cp.empty((nt, nlev, ncells, 2), dtype=cp.float32)
        _launch("fct_vh_low_order_scale_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 np.int32(0), np.int32(src_off), np.int32(-1), dt3, vcoef,
                 counts, edges_t, signs_t, inv_area,
                 stage_skc, src_arr, rho0, ww_avg, fzm, fzp, rdzw,
                 uh_skc, minmax_skc, target_rk3,
                 mass_skc, vres_skc, scale_skc),
                kernel_cache, w5=w5)
        del src_arr, source_old_skc, minmax_skc

        _launch("fct_finish_hvlimit_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 np.int32(s_off), np.int32(own_c), np.int32(check_fin),
                 np.int32(0), np.int32(0), dummy_i32, dummy_f32,
                 counts, edges_t, signs_t, cells_on_edge, inv_area, rdzw,
                 uh_skc, vres_skc, scale_skc, target_rk3, mass_skc,
                 output, vflag),
                kernel_cache, w5=w5)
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
    owned_flag: Any | None = None,
    owned_cells: int | None = None,
    halo_exchange: Any | None = None,
    kernel_cache: Any | None = None,
) -> Any:
    """Fast regional 3-stage RK3 + monotonic FCT scalar transport (reference-parity RK3).

    A rank of a split region (``halo_exchange``) makes the rounds of the reference path in its order: D before each
    stage reads its neighbours, E once for each pass of species between the limiter's scale factors and its finish.
    The D before a stage's boundary adjust is in ``regional.bdy_adjust_scalars``
    (samehost_forecast_v841._exchange_before_scalar_boundary_adjust). The caller makes the last D.

    ``validation_flag`` is the word of every local column; ``owned_flag`` and ``owned_cells`` are a rank's own word
    and columns, for the finite test.
    """
    cp = _base._cupy()
    from .cuda_regional_v841 import N_RELAX_ZONE
    from .cuda_dycore_fast_v841 import fast_stencil_layout, get_adv_pair_sm
    from .limited_rings import last_ring     # LT1: the finish's `regional` is the last ring it writes

    _validate_transport_carriers(scalar_old, scalar_tendency)
    ntracers, nlev, ncells = map(int, scalar_old.shape)
    nedges = int(uh_avg.shape[1])
    n_cells_solve = int(regional.n_cells_solve)
    checked_cells = n_cells_solve if owned_cells is None else min(n_cells_solve, int(owned_cells))
    checked_flag = validation_flag if halo_exchange is None else owned_flag
    relax_zone = int(N_RELAX_ZONE)
    bdy_mask_edge = regional.bdy_mask_edge
    bdy_mask_cell = regional.bdy_mask_cell
    bdy_mask_len = int(bdy_mask_cell.size)
    garbage_cell = int(regional.padded.garbage_cell)

    vcoef = np.float32(config_coef_3rd_order)
    has_source = 1 if scalar_tendency is not None else 0

    counts = mesh.n_edges_on_cell
    edges_native = mesh.edges_on_cell
    cells_on_cell_native = mesh.cells_on_cell
    cells_on_edge = mesh.cells_on_edge
    signs_native = mesh.edge_sign_on_cell
    dv = mesh.dv_edge
    inv_area = context.inv_area_cell

    (adv_t, adv3_t, adv_cells_t) = fast_stencil_layout(
        (coefficients.adv_coefs, coefficients.adv_coefs_3rd, coefficients.adv_cells_for_edge), nedges
    )
    adv_pair_sm = get_adv_pair_sm(adv_t, adv3_t, kernel_cache)
    (edges_t, signs_t) = fast_stencil_layout((edges_native, signs_native), ncells)
    (coc_t,) = fast_stencil_layout((cells_on_cell_native,), ncells)
    n_adv = coefficients.n_adv_cells_for_edge

    dummy_i32 = _get_dummy_i32(cp)
    dummy_f32 = _get_dummy_f32(cp)
    src_full = scalar_tendency if has_source else dummy_f32
    vflag = dummy_i32 if validation_flag is None else validation_flag

    lpt = 8 if nlev >= 8 else nlev
    nchunks = (nlev + lpt - 1) // lpt
    edge_threads = nedges * nchunks
    cell_threads = nlev * ncells
    if halo_exchange is None:
        plan = _budget_chunk_plan(ntracers, nlev, ncells, nedges)
    else:
        # The passes every rank declared: one Round E each.
        plan = _chunk_plan(ntracers, max_chunk=_base.limiter_species_per_pass(ntracers, halo_exchange))
    max_nt = max(nt for _, nt in plan)

    # Reuse fixed-size chunk scratch across chunks and RK stages (avoids CuPy pool fragmentation
    # and bounds peak regional fast transport scratch to <= WOOF_HEX_FAST_TRANSPORT_BUDGET_MB).
    stage_pk_buf = cp.empty((nlev * ncells * max_nt,), dtype=cp.float32)
    edge_skc_buf = cp.empty((max_nt, nlev, nedges), dtype=cp.float32)
    target = cp.empty_like(rho0)
    # Round D writes the halo in place, and the old level stays as it is.
    scalar_stage = scalar_old if halo_exchange is None else cp.array(scalar_old, copy=True)

    # WOOF_HEX_FAST_TR_OVERLAP=1 (experimental, off by default): work that reads none of a round's words runs while the
    # round travels (woof.hex.cuda_listed_columns_v841).  Same kernels, same inputs; only the order on the card changes.
    listed, waiting = None, []
    if (halo_exchange is not None and owned_cells is not None and _transport_inline_overlap_admitted(halo_exchange)
            and getattr(regional.bdy_adjust_scalars, "_samehost_exchange_first", False)):
        from . import cuda_listed_columns_v841 as columns
        listed = columns.listed_columns(halo_exchange, mesh, regional)

    def _round(send: Any, *work: Any) -> None:
        """``send(interior_work=...)`` with what waits and ``work`` inside it, or ``work`` after it."""
        inside = [*waiting, *work]
        waiting.clear()
        if listed is None or not inside:
            send()
            for one in inside:
                one()
            return
        ran = []

        def _inside() -> None:
            ran.append(1)
            for one in inside:
                one()

        send(interior_work=_inside)
        if len(ran) != 1:
            raise RuntimeError(f"the inside work of a scalar round ran {len(ran)} times (expected 1)")

    def _cells(name: str, nt: int, args: tuple[Any, ...], *, last: bool, **unit: Any) -> None:
        """A cell kernel; ahead of a round, the cells a neighbour waits for now and the others inside the round."""
        if listed is None or not last:
            _launch(name, nt, cell_threads, args, kernel_cache, **unit)
            return
        kernel = columns.transport_kernel(name, nt, kernel_cache)
        columns.launch(kernel, nlev, listed.cells_first, args)
        waiting.append(lambda: columns.launch(kernel, nlev, listed.cells_rest, args))

    def _check_finite(block: Any) -> None:
        if listed is None:
            _check_scalars_finite(block, checked_cells, checked_flag, kernel_cache)
        else:   # it reads owned cells alone, so the next round can carry it
            waiting.append(lambda: _check_scalars_finite(block, checked_cells, checked_flag, kernel_cache))

    source_old_buf = minmax_buf = None
    split = halo_exchange is not None

    def _old_level_buffers() -> None:
        nonlocal source_old_buf, minmax_buf
        if minmax_buf is None:
            source_old_buf = cp.empty((max_nt, nlev, ncells), dtype=cp.float32) if has_source else None
            minmax_buf = cp.empty((max_nt, nlev, ncells, 2), dtype=cp.float32)

    def _old_level(s_off: int, nt: int) -> tuple[Any, int, Any]:
        """The old level with its source, and the extremes among a cell's neighbours, for the limiter's pass at ``s_off``."""
        _old_level_buffers()
        if has_source:
            source_old_skc = source_old_buf[:nt]
            _launch("fct_source_old_hybrid_v841", nt, cell_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(s_off), np.int32(garbage_cell), dt3,
                     scalar_old, src_full, rho0, source_old_skc),
                    kernel_cache, split_fct=split)
            src_arr = source_old_skc
            src_off = 0
        else:
            src_arr = scalar_old
            src_off = s_off
        minmax_skc = minmax_buf[:nt]
        _launch("fct_minmax_from_source_hybrid_v841", nt, cell_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(src_off),
                 counts, coc_t, src_arr, minmax_skc),
                kernel_cache, split_fct=split)
        return src_arr, src_off, minmax_skc

    dt3 = np.float32(stages[-1].large_timestep)
    first_pass: list[Any] = []
    for st_idx, st in enumerate(stages[:-1]):
        if halo_exchange is not None:
            # The limiter's first pass reads scalar_old here, which no round writes, so the step's first round carries it.
            early = [lambda: first_pass.append(_old_level(*plan[0]))] if listed is not None and st_idx == 0 else []
            _round(lambda **inside: halo_exchange.round_transport(scalar_stage, **inside), *early)
        rk_step = int(st.stage)
        dt_st = np.float32(st.large_timestep)
        weight = _stage12_target_weight(rk_step, config_time_integration_order)
        regional.shared_transport_v841_launch(
            "transport_interpolate_target_v841",
            nlev * ncells,
            (np.int32(nlev * ncells), weight, rho0, rho1, target),
        )
        regional.validate_density(target, vflag)
        next_full = cp.empty_like(scalar_old)
        for s_off, nt in plan:
            stage_pk = stage_pk_buf[:nlev * ncells * nt].reshape((nlev, ncells, nt))
            edge_skc = edge_skc_buf[:nt]
            _launch_pack(nt, nlev, ncells, s_off, scalar_stage, stage_pk, kernel_cache)
            _launch("transport_edge_values_hybrid_v841", nt, edge_threads,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges), vcoef,
                     np.int32(1), np.int32(relax_zone), bdy_mask_edge, dv, cells_on_edge,
                     stage_pk, uh_avg, adv_pair_sm, n_adv, adv_cells_t, edge_skc, np.int32(lpt)),
                    kernel_cache)
            _cells("transport_standard_finish_hybrid_v841", nt,
                    (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                     np.int32(s_off), np.int32(0), np.int32(0),
                     np.int32(n_cells_solve), np.int32(0),
                     dt_st, vcoef, np.float32(1.0), np.int32(has_source),
                     np.int32(1), np.int32(relax_zone), np.int32(bdy_mask_len), bdy_mask_cell,
                     counts, edges_t, signs_t, inv_area, uh_avg, ww_avg, fzm, fzp, rdzw,
                     edge_skc, scalar_stage[s_off:s_off + nt], scalar_old, rho0, target, src_full,
                     next_full[s_off:s_off + nt], vflag, vflag),
                    last=s_off == plan[-1][0])
        _round(lambda **inside: regional.bdy_adjust_scalars(next_full, rk_step, **inside))
        _check_finite(next_full)
        scalar_stage = next_full
    del edge_skc_buf, target

    target3 = None

    def _target_density() -> None:
        nonlocal target3
        target3 = _compute_rk3_target_density(
            cp,
            nlev=nlev, ncells=ncells, nedges=nedges, dt3=dt3,
            counts=counts, edges_t=edges_t, signs_t=signs_t, dv=dv, inv_area=inv_area,
            uh_avg=uh_avg, ww_avg=ww_avg, rdzw=rdzw, rho0=rho0,
            target_flag=validation_flag,
            garbage_cell=garbage_cell,
            bdy_mask_cell=bdy_mask_cell,
            bind_density_pool=regional.bind_state_rho,
            kernel_cache=kernel_cache,
        )

    if halo_exchange is None:
        _target_density()
    else:
        _round(lambda **inside: halo_exchange.round_transport(scalar_stage, **inside), _target_density)
    output = cp.empty_like(scalar_old)
    _old_level_buffers()
    uh_buf = cp.empty((max_nt, nlev, nedges, 2), dtype=cp.float32)
    mass_buf = cp.empty((max_nt, nlev, ncells), dtype=cp.float32)
    vres_buf = cp.empty((max_nt, nlev + 1, ncells), dtype=cp.float32)
    # One card keeps the two scale factors side by side; a round sends them as two arrays, so a rank keeps two.
    scale_buf = cp.empty((2, max_nt, nlev, ncells) if split else (max_nt, nlev, ncells, 2), dtype=cp.float32)
    for part, (s_off, nt) in enumerate(plan):
        stage_slice = scalar_stage[s_off:s_off + nt]
        src_arr, src_off, minmax_skc = first_pass.pop() if first_pass else _old_level(s_off, nt)

        stage_pk = stage_pk_buf[:nlev * ncells * nt].reshape((nlev, ncells, nt))
        _launch_pack(nt, nlev, ncells, 0, stage_slice, stage_pk, kernel_cache)
        uh_skc = uh_buf[:nt]
        _launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges), np.int32(src_off),
                 dt3, vcoef, np.int32(1),
                 stage_pk, src_arr, uh_avg, dv, cells_on_edge, bdy_mask_edge,
                 adv_pair_sm, n_adv, adv_cells_t, uh_skc, np.int32(lpt)),
                kernel_cache, split_fct=split)

        mass_skc = mass_buf[:nt]
        vres_skc = vres_buf[:nt]
        scales = (scale_buf[0, :nt], scale_buf[1, :nt]) if split else (scale_buf[:nt],)
        _cells("fct_vh_low_order_scale_split_hybrid_v841" if split else "fct_vh_low_order_scale_hybrid_v841",
                nt,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 np.int32(0), np.int32(src_off), np.int32(garbage_cell), dt3, vcoef,
                 counts, edges_t, signs_t, inv_area,
                 stage_slice, src_arr, rho0, ww_avg, fzm, fzp, rdzw,
                 uh_skc, minmax_skc, target3,
                 mass_skc, vres_skc, *scales),
                last=True, split_fct=split)
        if split:
            _round(lambda **inside: halo_exchange.round_fct_scale(
                *scales, **({} if len(plan) == 1 else {"part": part, "parts": len(plan)}), **inside))

        _cells("fct_finish_hvlimit_split_hybrid_v841" if split else "fct_finish_hvlimit_hybrid_v841",
                nt,
                (np.int32(nlev), np.int32(ncells), np.int32(nedges),
                 np.int32(s_off), np.int32(n_cells_solve), np.int32(0),
                 np.int32(last_ring()), np.int32(bdy_mask_len), bdy_mask_cell, stage_slice,
                 counts, edges_t, signs_t, cells_on_edge, inv_area, rdzw,
                 uh_skc, vres_skc, *scales, target3, mass_skc,
                 output, vflag),
                last=part == len(plan) - 1, split_fct=split)

    _round(lambda **inside: regional.bdy_adjust_scalars(output, 3, **inside))
    del stage_pk_buf, source_old_buf, minmax_buf, uh_buf, mass_buf, vres_buf, scale_buf
    _check_scalars_finite(output, checked_cells, checked_flag, kernel_cache)
    return output

_FAST_TRANSPORT_FUSED_SOURCE = _FAST_TRANSPORT_FCT_SOURCE


def pack_modules() -> list[tuple[str, str]]:
    """(module key, source) of every module a fast run asks the kernel cache for (cuda_dycore_fast_v841.pack_modules).

    The three transport units are compiled for the number of species in a chunk. A run's chunks hold 1 to
    ``_PACK_CHUNK_MAX`` species: the scratch budget sets the width from the mesh and the last chunk takes the rest
    (:func:`_budget_chunk_plan`), so any width can be asked for and the packs hold each one."""
    rows = [(TARGET_MODULE_KEY, _TARGET_DENSITY_SOURCE)]
    for tu_tag, body in (("rk12", _FAST_TRANSPORT_RK12_SOURCE), ("fct", _FAST_TRANSPORT_FCT_SOURCE),
                         ("fct_split", _FAST_TRANSPORT_FCT_SPLIT_SOURCE)):
        rows += [_width_module(TRANSPORT_MODULE_PREFIX, tu_tag, body, nt) for nt in range(1, _PACK_CHUNK_MAX + 1)]
    return rows
