"""Opt-in high-occupancy fused acoustic solver + indirect-descriptor CUDA Graphs (v6).

Activated ONLY under ``WOOF_HEX_FAST_DYCORE=1`` / ``GPUWM_FWD_SPEED=1`` (default OFF).
V6 (Round-2) wins over v5:
- **1-plane smem fused column solver** (``acoustic_column_fused_smem_v841``): fuses
  ``acoustic_rs_ts_fast_v841`` + ``acoustic_column_solve_smem_v841`` into a single
  column-local kernel (``__launch_bounds__(64, 4)``, ``14.3 KiB`` smem at L55, 0 local
  spills, 0 FP64 ops on ``sm_120``/``sm_103``). Stages ``(rs, ts)`` directly in
  ``(rho_pp, rtheta_pp_out)`` (L1/L2 resident): eliminates the ``rsts`` ``2A`` HBM
  allocation, eliminates 1 of 3 launches/substep (24-30 launches/outer step), removes
  duplicate ``rw_p``/``rho_pp``/``rtheta_pp_in``/``coftz`` reads, and hoists cell
  topology once per column instead of ``ceil(nlev/7)`` times. 0-ULP bit-identical!
- **Zero-copy indirect-descriptor CUDA Graphs** (``AcousticGraphArgs`` + 16-slot pinned
  ring with per-slot completion events):
  - Single-card (``n_steps >= 2``): collapses the entire multi-substep acoustic loop
    (12-13 launches at ``n_steps=6``) into **1 CUDA Graph replay** with zero extra 3D
    VRAM and full compatibility with dynamic CuPy pool addresses, ``short_lifetimes``,
    ``_can_consume_ac``, and changing ``dts``/``damp_coeff`` bits.
  - Multi-card (``halo_exchange is not None``): captures pure-compute segments between
    eager ``round_acoustic`` exchanges (zero deadlock risk with ``ProcessHaloTransport`` /
    ``StepSlotTransport``, exact-once ``interior_work`` callback preserved).
  - Automatically bypasses graph capture when already inside an outer stream capture
    (e.g., ``SubcycleGraphs``), when ``WOOF_HEX_CUDA_GRAPHS=0`` or
    ``WOOF_HEX_ACOUSTIC_GRAPH=0``, or when a non-fast ``post_launch`` hook is installed.
"""

from __future__ import annotations
from .graph_launches import launched as _graph_launched

from collections import OrderedDict
import ctypes
import os
import threading
from typing import Any
import weakref
import numpy as np

from .cuda_fp32 import CUDA_FTZ_HELPERS
from . import cuda_acoustic_v841 as _base
from . import cuda_transport_v841 as _tr_base

MODULE_KEY = "hexcore.cuda_acoustic_fast_v841.v6"

_FAST_ACOUSTIC_SOURCE = CUDA_FTZ_HELPERS + r"""
#ifndef HEX_HOIST_CELL
#define HEX_HOIST_CELL 10
#endif

#define C2(k,c,nc) ((k)*(nc) + (c))
#define E2(k,e,ne) ((k)*(ne) + (e))

struct AcousticGraphArgs {
    const int *cells_on_edge;
    const int *n_edges_on_cell;
    const int *edges_sm;
    const float *signs_sm;
    const float *dv_edge;
    const float *inv_area_cell;
    const float *fzm;
    const float *fzp;
    const float *rdzw;
    const float *etp;
    const float *etm;
    const float *ewp;
    const float *ewm;
    const float2 *pgrad_terr;
    const float *inv_theta_sum;
    const float *theta_m;
    const float *zz;
    const float *rho_zz;
    const float *dss;
    const float *w;
    const float *rw;
    const float *rw_save;
    const float *tend_ru;
    const float *tend_rho;
    const float *tend_rt;
    const float *tend_rw;
    const float *cofwr;
    const float *cofwz;
    const float *coftz;
    const float *cofwt;
    const float *cofrz;
    const float *a_tri;
    const float *alpha_tri;
    const float *gamma_tri;
    const float *spec_zone_mask_cell;
    const int *edge_ids;
    float *ru_p;
    float *rw_p;
    float *rho_pp;
    float *rt_a;
    float *rt_b;
    float *ru_avg;
    float *ww_avg;
    float dts;
    float damp_coeff;
    int k_dss_min;
    int has_spec_cell;
    int n_cells_solve;
    int n_sel;
    int old_is_zero;
    int rt_cur_is_b;
};

static_assert(sizeof(AcousticGraphArgs) == 376, "AcousticGraphArgs ABI size mismatch");

extern "C" __global__ void acoustic_edge_pack_v841(
    const int nlev, const int nedges, const int ncells,
    const float gravity, const float rgas, const float cp,
    const int n_cells_solve,
    const int * __restrict__ cells_on_edge,
    const int * __restrict__ cells_on_edge_sentinel,
    const float * __restrict__ inv_dc_edge,
    const float * __restrict__ spec_zone_mask_edge,
    const float * __restrict__ theta_m,
    const float * __restrict__ zz,
    const float * __restrict__ exner,
    const float * __restrict__ cqu,
    const float * __restrict__ zxu,
    float2 * __restrict__ pgrad_terr,
    float * __restrict__ inv_theta_sum,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = __ldg(&cells_on_edge[2 * edge]);
    const int c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    const int cs0 = __ldg(&cells_on_edge_sentinel[2 * edge]);
    const int cs1 = __ldg(&cells_on_edge_sentinel[2 * edge + 1]);
    const bool is_sent = (cs0 < 0 || cs1 < 0);
    const float inv_dc = __ldg(&inv_dc_edge[edge]);
    const float one_minus_spec = mpas_sub(1.0f, __ldg(&spec_zone_mask_edge[edge]));
    const bool do_damp = !(c0 >= n_cells_solve && c1 >= n_cells_solve);
    const float rcv = mpas_div(rgas, mpas_sub(cp, rgas));
    const float csquared_half = mpas_mul(0.5f, mpas_mul(cp, rcv));
    const float half_g = mpas_mul(0.5f, gravity);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float tm_sum = mpas_add(theta_m[ic0], theta_m[ic1]);
        if (is_sent || one_minus_spec == 0.0f) {
            pgrad_terr[ei] = make_float2(0.0f, 0.0f);
        } else {
            const float zz_half = mpas_mul(0.5f, mpas_add(zz[ic1], zz[ic0]));
            const float ex_sum = mpas_add(exner[ic0], exner[ic1]);
            const float pgrad_c = mpas_mul(one_minus_spec, mpas_div(
                mpas_mul(mpas_mul(mpas_mul(cqu[ei], csquared_half), ex_sum), inv_dc),
                zz_half));
            const float terr_c = mpas_mul(one_minus_spec, mpas_mul(half_g, zxu[ei]));
            pgrad_terr[ei] = make_float2(pgrad_c, terr_c);
        }
        inv_theta_sum[ei] = do_damp ? mpas_div(one_minus_spec, tm_sum) : 0.0f;
    }
}

__device__ __forceinline__ void acoustic_ru_step1_body(
    const int total, const float dts, const int write_avg,
    const float * __restrict__ tend_ru,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const float val = mpas_mul(dts, tend_ru[idx]);
    ru_p[idx] = val;
    if (write_avg) ru_avg[idx] = val;
}

extern "C" __global__ void acoustic_ru_step1_fast_v841(
    const int total, const float dts, const int write_avg,
    const float * __restrict__ tend_ru,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg)
{
    acoustic_ru_step1_body(total, dts, write_avg, tend_ru, ru_p, ru_avg);
}

extern "C" __global__ void acoustic_ru_step1_indirect_v841(
    const int total, const int write_avg,
    const AcousticGraphArgs * __restrict__ a)
{
    acoustic_ru_step1_body(total, a->dts, write_avg, a->tend_ru, a->ru_p, a->ru_avg);
}

__device__ __forceinline__ void acoustic_damp_and_ru_body(
    const int nlev, const int nedges, const int ncells,
    const float dts, const float damp_coeff,
    const int old_is_zero, const int write_avg,
    const int * __restrict__ cells_on_edge,
    const float2 * __restrict__ pgrad_terr,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ tend_ru,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = __ldg(&cells_on_edge[2 * edge]);
    const int c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float2 pt = __ldg(&pgrad_terr[ei]);
        const float inv_tm = __ldg(&inv_theta_sum[ei]);
        const float rt0 = rtheta_pp[ic0];
        const float rt1 = rtheta_pp[ic1];
        const float d0 = old_is_zero ? rt0 : mpas_sub(rt0, rtheta_pp_old[ic0]);
        const float d1 = old_is_zero ? rt1 : mpas_sub(rt1, rtheta_pp_old[ic1]);
        float ru = mpas_add(ru_p[ei], mpas_mul(mpas_mul(damp_coeff, mpas_sub(d0, d1)), inv_tm));
        const float pgrad = mpas_add(
            mpas_mul(pt.x, mpas_sub(rt1, rt0)),
            mpas_mul(pt.y, mpas_add(rho_pp[ic0], rho_pp[ic1])));
        ru = mpas_add(ru, mpas_mul(dts, mpas_sub(tend_ru[ei], pgrad)));
        ru_p[ei] = ru;
        if (write_avg) ru_avg[ei] = mpas_add(ru_avg[ei], ru);
    }
}

extern "C" __global__ void acoustic_damp_and_ru_fast_v841(
    const int nlev, const int nedges, const int ncells,
    const float dts, const float damp_coeff,
    const int old_is_zero, const int write_avg,
    const int * __restrict__ cells_on_edge,
    const float2 * __restrict__ pgrad_terr,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ tend_ru,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg,
    const int lpt)
{
    acoustic_damp_and_ru_body(
        nlev, nedges, ncells, dts, damp_coeff, old_is_zero, write_avg,
        cells_on_edge, pgrad_terr, inv_theta_sum, tend_ru,
        rho_pp, rtheta_pp, rtheta_pp_old, ru_p, ru_avg, lpt);
}

extern "C" __global__ void acoustic_damp_and_ru_indirect_v841(
    const int nlev, const int nedges, const int ncells,
    const int old_is_zero_arg, const int write_avg, const int rt_cur_is_b_arg,
    const int use_dynamic_state,
    const AcousticGraphArgs * __restrict__ a,
    const int lpt)
{
    const int old_is_zero = use_dynamic_state ? a->old_is_zero : old_is_zero_arg;
    const int rt_cur_is_b = use_dynamic_state ? a->rt_cur_is_b : rt_cur_is_b_arg;
    const float *rt_cur = rt_cur_is_b ? a->rt_b : a->rt_a;
    const float *rt_old = rt_cur_is_b ? a->rt_a : a->rt_b;
    acoustic_damp_and_ru_body(
        nlev, nedges, ncells, a->dts, a->damp_coeff, old_is_zero, write_avg,
        a->cells_on_edge, a->pgrad_terr, a->inv_theta_sum, a->tend_ru,
        a->rho_pp, rt_cur, rt_old, a->ru_p, a->ru_avg, lpt);
}

__device__ __forceinline__ void acoustic_damp_and_ru_indexed_body(
    const int nlev, const int nedges, const int ncells,
    const int n_sel, const int * __restrict__ edge_ids,
    const float dts, const float damp_coeff,
    const int old_is_zero, const int write_avg,
    const int * __restrict__ cells_on_edge,
    const float2 * __restrict__ pgrad_terr,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ tend_ru,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_sel * nchunks) return;
    const int edge = __ldg(&edge_ids[idx % n_sel]);
    const int k0 = (idx / n_sel) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = __ldg(&cells_on_edge[2 * edge]);
    const int c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float2 pt = __ldg(&pgrad_terr[ei]);
        const float inv_tm = __ldg(&inv_theta_sum[ei]);
        const float rt0 = rtheta_pp[ic0];
        const float rt1 = rtheta_pp[ic1];
        const float d0 = old_is_zero ? rt0 : mpas_sub(rt0, rtheta_pp_old[ic0]);
        const float d1 = old_is_zero ? rt1 : mpas_sub(rt1, rtheta_pp_old[ic1]);
        float ru = mpas_add(ru_p[ei], mpas_mul(mpas_mul(damp_coeff, mpas_sub(d0, d1)), inv_tm));
        const float pgrad = mpas_add(
            mpas_mul(pt.x, mpas_sub(rt1, rt0)),
            mpas_mul(pt.y, mpas_add(rho_pp[ic0], rho_pp[ic1])));
        ru = mpas_add(ru, mpas_mul(dts, mpas_sub(tend_ru[ei], pgrad)));
        ru_p[ei] = ru;
        if (write_avg) ru_avg[ei] = mpas_add(ru_avg[ei], ru);
    }
}

extern "C" __global__ void acoustic_damp_and_ru_indexed_fast_v841(
    const int nlev, const int nedges, const int ncells,
    const int n_sel, const int * __restrict__ edge_ids,
    const float dts, const float damp_coeff,
    const int old_is_zero, const int write_avg,
    const int * __restrict__ cells_on_edge,
    const float2 * __restrict__ pgrad_terr,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ tend_ru,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    float * __restrict__ ru_avg,
    const int lpt)
{
    acoustic_damp_and_ru_indexed_body(
        nlev, nedges, ncells, n_sel, edge_ids, dts, damp_coeff, old_is_zero, write_avg,
        cells_on_edge, pgrad_terr, inv_theta_sum, tend_ru,
        rho_pp, rtheta_pp, rtheta_pp_old, ru_p, ru_avg, lpt);
}

extern "C" __global__ void acoustic_damp_and_ru_indexed_indirect_v841(
    const int nlev, const int nedges, const int ncells,
    const int write_avg,
    const AcousticGraphArgs * __restrict__ a,
    const int lpt)
{
    const float *rt_cur = a->rt_cur_is_b ? a->rt_b : a->rt_a;
    const float *rt_old = a->rt_cur_is_b ? a->rt_a : a->rt_b;
    acoustic_damp_and_ru_indexed_body(
        nlev, nedges, ncells, a->n_sel, a->edge_ids,
        a->dts, a->damp_coeff, a->old_is_zero, write_avg,
        a->cells_on_edge, a->pgrad_terr, a->inv_theta_sum, a->tend_ru,
        a->rho_pp, rt_cur, rt_old, a->ru_p, a->ru_avg, lpt);
}

__device__ __forceinline__ void acoustic_final_damp_body(
    const int nlev, const int nedges, const int ncells,
    const float damp_coeff, const int old_is_zero,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = __ldg(&cells_on_edge[2 * edge]);
    const int c1 = __ldg(&cells_on_edge[2 * edge + 1]);
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float inv_tm = __ldg(&inv_theta_sum[ei]);
        const float d0 = old_is_zero ? rtheta_pp[ic0] : mpas_sub(rtheta_pp[ic0], rtheta_pp_old[ic0]);
        const float d1 = old_is_zero ? rtheta_pp[ic1] : mpas_sub(rtheta_pp[ic1], rtheta_pp_old[ic1]);
        ru_p[ei] = mpas_add(ru_p[ei], mpas_mul(mpas_mul(damp_coeff, mpas_sub(d0, d1)), inv_tm));
    }
}

extern "C" __global__ void acoustic_final_damp_fast_v841(
    const int nlev, const int nedges, const int ncells,
    const float damp_coeff, const int old_is_zero,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ inv_theta_sum,
    const float * __restrict__ rtheta_pp,
    const float * __restrict__ rtheta_pp_old,
    float * __restrict__ ru_p,
    const int lpt)
{
    acoustic_final_damp_body(
        nlev, nedges, ncells, damp_coeff, old_is_zero,
        cells_on_edge, inv_theta_sum, rtheta_pp, rtheta_pp_old, ru_p, lpt);
}

extern "C" __global__ void acoustic_final_damp_indirect_v841(
    const int nlev, const int nedges, const int ncells,
    const int old_is_zero, const int rt_cur_is_b,
    const AcousticGraphArgs * __restrict__ a,
    const int lpt)
{
    const float *rt_cur = rt_cur_is_b ? a->rt_b : a->rt_a;
    const float *rt_old = rt_cur_is_b ? a->rt_a : a->rt_b;
    acoustic_final_damp_body(
        nlev, nedges, ncells, a->damp_coeff, old_is_zero,
        a->cells_on_edge, a->inv_theta_sum, rt_cur, rt_old, a->ru_p, lpt);
}

/* FUSED acoustic_rs_ts + acoustic_column_solve (1-plane smem s_rwp; stages rs/ts in rho_pp/rt_out!)
   0-ULP bit-identical to unfused rs_ts + column_solve, eliminates rsts 2A allocation & launch. */
__device__ __forceinline__ void acoustic_column_fused_body(
    const int nlev, const int ncells, const int nedges,
    const int small_step, const int write_avg, const int k_dss_min, const float dts,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ signs_sm,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ theta_m,
    const float * __restrict__ zz,
    const float * __restrict__ rho_zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ dss,
    const float * __restrict__ w,
    const float * __restrict__ rw,
    const float * __restrict__ rw_save,
    const float * __restrict__ tend_rw,
    const float * __restrict__ cofwr,
    const float * __restrict__ cofwz,
    const float * __restrict__ coftz,
    const float * __restrict__ cofwt,
    const float * __restrict__ cofrz,
    const float * __restrict__ a_tri,
    const float * __restrict__ alpha_tri,
    const float * __restrict__ gamma_tri,
    const float * __restrict__ etp,
    const float * __restrict__ etm,
    const float * __restrict__ ewp,
    const float * __restrict__ ewm,
    const float * __restrict__ ru_p,
    const float * __restrict__ rtheta_pp_in,
    const int has_spec_cell,
    const int n_cells_solve,
    const float * __restrict__ spec_zone_mask_cell,
    const float * __restrict__ tend_rho,
    const float * __restrict__ tend_rt,
    float * __restrict__ rw_p,
    float * __restrict__ rho_pp,
    float * __restrict__ rtheta_pp_out,
    float * __restrict__ ww_avg,
    float * s_rwp)
{
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int cell = blockIdx.x * bdim + tid;
    if (cell >= ncells) return;

    const float dts2 = mpas_mul(dts, dts);
    const bool step1 = (small_step == 1);
    if (cell >= n_cells_solve) {
        if (step1) {
            rw_p[C2(nlev, cell, ncells)] = 0.0f;
            if (write_avg) ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < nlev; ++k) {
            const int i = C2(k, cell, ncells);
            rho_pp[i] = 0.0f;
            rtheta_pp_out[i] = 0.0f;
            rw_p[i] = 0.0f;
            if (write_avg) ww_avg[i] = 0.0f;
        }
        return;
    }
    if (has_spec_cell && spec_zone_mask_cell[cell] != 0.0f) {
        if (step1) {
            rw_p[C2(nlev, cell, ncells)] = 0.0f;
            if (write_avg) ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < nlev; ++k) {
            const int i = C2(k, cell, ncells);
            const float rp0 = step1 ? 0.0f : rho_pp[i];
            const float rt0 = step1 ? 0.0f : rtheta_pp_in[i];
            const float rw0 = step1 ? 0.0f : rw_p[i];
            rho_pp[i] = mpas_add(rp0, mpas_mul(dts, tend_rho[i]));
            rtheta_pp_out[i] = mpas_add(rt0, mpas_mul(dts, tend_rt[i]));
            const float rw_new = mpas_add(rw0, mpas_mul(dts, tend_rw[i]));
            rw_p[i] = rw_new;
            if (write_avg) {
                const float ww0 = step1 ? 0.0f : ww_avg[i];
                ww_avg[i] = mpas_add(ww0, mpas_mul(ewp[k], rw_new));
            }
        }
        return;
    }

    if (step1) {
        rw_p[C2(nlev, cell, ncells)] = 0.0f;
        if (write_avg) {
            ww_avg[C2(0, cell, ncells)] = 0.0f;
            ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
    }

    {
        const int count = __ldg(&n_edges_on_cell[cell]);
        const bool hoisted = count <= HEX_HOIST_CELL;
        const float inv_area = __ldg(&inv_area_cell[cell]);
        int ed[HEX_HOIST_CELL];
        int nb[HEX_HOIST_CELL];
        float sdd[HEX_HOIST_CELL];
#pragma unroll
        for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
            const bool live = hoisted && slot < count;
            const int edge = live ? __ldg(&edges_sm[slot * ncells + cell]) : 0;
            ed[slot] = edge;
            const int c0 = live ? __ldg(&cells_on_edge[2 * edge]) : 0;
            const int c1 = live ? __ldg(&cells_on_edge[2 * edge + 1]) : 0;
            nb[slot] = (c0 == cell) ? c1 : c0;
            sdd[slot] = live ? mpas_mul(
                mpas_mul(__ldg(&signs_sm[slot * ncells + cell]), dts), __ldg(&dv_edge[edge])) : 0.0f;
        }

        float rwp_prev = step1 ? 0.0f : rw_p[C2(0, cell, ncells)];
        s_rwp[tid] = rwp_prev;

        float rwp_k = rwp_prev;
        float coftz_k = coftz[C2(0, cell, ncells)];
        float rs_prev = 0.0f, ts_prev = 0.0f;
        float rp_prev = 0.0f, rt_prev = 0.0f;
        float zz_prev = 0.0f, cofwt_prev = 0.0f;

        for (int k = 0; k < nlev; ++k) {
            const int ci = C2(k, cell, ncells);
            const int ci_p1 = C2(k + 1, cell, ncells);
            const float rwp_p1 = step1 ? 0.0f : rw_p[ci_p1];
            const float coftz_p1 = coftz[ci_p1];
            const float tm_self = theta_m[ci];
            float r = 0.0f;
            float t = 0.0f;
            if (hoisted) {
#pragma unroll
                for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                    if (slot < count) {
                        const float flux = mpas_mul(mpas_mul(sdd[slot], ru_p[E2(k, ed[slot], nedges)]), inv_area);
                        r = mpas_sub(r, flux);
                        t = mpas_sub(t, mpas_mul(mpas_mul(flux, 0.5f),
                            mpas_add(tm_self, theta_m[C2(k, nb[slot], ncells)])));
                    }
                }
            } else {
                for (int slot = 0; slot < count; ++slot) {
                    const int edge = edges_sm[slot * ncells + cell];
                    const int c0 = cells_on_edge[2 * edge];
                    const int c1 = cells_on_edge[2 * edge + 1];
                    const float flux = mpas_mul(mpas_mul(mpas_mul(
                        mpas_mul(signs_sm[slot * ncells + cell], dts), dv_edge[edge]),
                        ru_p[E2(k, edge, nedges)]), inv_area);
                    r = mpas_sub(r, flux);
                    t = mpas_sub(t, mpas_mul(mpas_mul(flux, 0.5f),
                        mpas_add(theta_m[C2(k, c1, ncells)], theta_m[C2(k, c0, ncells)])));
                }
            }
            const float rp_k = step1 ? 0.0f : rho_pp[ci];
            const float rt_k = step1 ? 0.0f : rtheta_pp_in[ci];
            r = mpas_add(mpas_add(rp_k, mpas_mul(dts, tend_rho[ci])), r);
            r = mpas_sub(r, mpas_mul(mpas_mul(dts, cofrz[k]), mpas_sub(
                mpas_mul(ewm[k + 1], rwp_p1), mpas_mul(ewm[k], rwp_k))));
            t = mpas_add(mpas_add(rt_k, mpas_mul(dts, tend_rt[ci])), t);
            t = mpas_sub(t, mpas_mul(mpas_mul(dts, rdzw[k]), mpas_sub(
                mpas_mul(mpas_mul(ewm[k + 1], coftz_p1), rwp_p1),
                mpas_mul(mpas_mul(ewm[k], coftz_k), rwp_k))));

            /* Stage rs/ts directly into destination cell arrays (L1/L2 resident; no separate rsts buffer). */
            rho_pp[ci] = r;
            rtheta_pp_out[ci] = t;

            const float zz_k = zz[ci];
            const float cofwt_k = cofwt[ci];
            if (k >= 1) {
                if (write_avg) {
                    const float ww_in = step1 ? 0.0f : ww_avg[ci];
                    ww_avg[ci] = mpas_add(ww_in, mpas_mul(ewm[k], rwp_k));
                }
                const float etp_k = etp[k], etp_m = etp[k - 1];
                const float etm_k = etm[k], etm_m = etm[k - 1];
                const float theta_imp = mpas_sub(
                    mpas_mul(mpas_mul(etp_k, zz_k), t),
                    mpas_mul(mpas_mul(etp_m, zz_prev), ts_prev));
                const float theta_exp = mpas_sub(
                    mpas_mul(mpas_mul(etm_k, zz_k), rt_k),
                    mpas_mul(mpas_mul(etm_m, zz_prev), rt_prev));
                const float dens_imp = mpas_add(mpas_mul(etp_k, r), mpas_mul(etp_m, rs_prev));
                const float dens_exp = mpas_add(mpas_mul(etm_k, rp_k), mpas_mul(etm_m, rp_prev));
                const float heat_up = mpas_add(mpas_mul(etp_k, t), mpas_mul(etm_k, rt_k));
                const float heat_lo = mpas_add(mpas_mul(etp_m, ts_prev), mpas_mul(etm_m, rt_prev));

                float inner = mpas_sub(tend_rw[ci], mpas_mul(cofwz[ci], mpas_add(theta_imp, theta_exp)));
                inner = mpas_sub(inner, mpas_mul(cofwr[ci], mpas_add(dens_imp, dens_exp)));
                inner = mpas_add(inner, mpas_mul(cofwt_k, heat_up));
                inner = mpas_add(inner, mpas_mul(cofwt_prev, heat_lo));
                const float rhs = mpas_add(rwp_k, mpas_mul(dts, inner));
                const float fwd = mpas_mul(mpas_sub(rhs, mpas_mul(mpas_mul(dts2, a_tri[ci]), rwp_prev)), alpha_tri[ci]);
                s_rwp[k * bdim + tid] = fwd;
                rwp_prev = fwd;
            }
            rs_prev = r; ts_prev = t;
            rp_prev = rp_k; rt_prev = rt_k;
            zz_prev = zz_k; cofwt_prev = cofwt_k;
            rwp_k = rwp_p1;
            coftz_k = coftz_p1;
        }
    }

    float rwp_undamp_above = step1 ? 0.0f : rw_p[C2(nlev, cell, ncells)];
    float rw_damp_above = rwp_undamp_above;
    float coftz_above = coftz[C2(nlev, cell, ncells)];
    float ewp_above = ewp[nlev];

    for (int k = nlev - 1; k >= 0; --k) {
        const int i = C2(k, cell, ncells);
        const float rwp_undamp = mpas_sub(s_rwp[k * bdim + tid], mpas_mul(gamma_tri[i], rwp_undamp_above));
        float rw_final = rwp_undamp;
        if (k >= 1) {
            if (k >= k_dss_min) {
                const float dss_k = dss[i];
                if (k_dss_min < 0 || dss_k != 0.0f) {
                    const int im = C2(k - 1, cell, ncells);
                    const float delta_saved = mpas_sub(rw_save[i], rw[i]);
                    const float zz_int = mpas_add(mpas_mul(fzm[k], zz[i]), mpas_mul(fzp[k], zz[im]));
                    const float rho_int = mpas_add(mpas_mul(fzm[k], rho_zz[i]), mpas_mul(fzp[k], rho_zz[im]));
                    float val = mpas_add(rwp_undamp, delta_saved);
                    val = mpas_sub(val, mpas_mul(mpas_mul(mpas_mul(mpas_mul(dts, dss_k), zz_int), rho_int), w[i]));
                    val = mpas_div(val, mpas_add(1.0f, mpas_mul(dts, dss_k)));
                    rw_final = mpas_sub(val, delta_saved);
                }
            }
            rw_p[i] = rw_final;
            if (write_avg) {
                ww_avg[i] = mpas_add(ww_avg[i], mpas_mul(ewp[k], rw_final));
            }
        } else {
            rw_p[i] = rw_final;
        }
        const float coftz_cur = coftz[i];
        const float ewp_cur = ewp[k];
        const float rs_i = rho_pp[i];
        const float ts_i = rtheta_pp_out[i];
        rho_pp[i] = mpas_sub(rs_i, mpas_mul(mpas_mul(dts, cofrz[k]),
            mpas_sub(mpas_mul(ewp_above, rw_damp_above), mpas_mul(ewp_cur, rw_final))));
        rtheta_pp_out[i] = mpas_sub(ts_i, mpas_mul(mpas_mul(dts, rdzw[k]),
            mpas_sub(mpas_mul(mpas_mul(ewp_above, coftz_above), rw_damp_above),
                     mpas_mul(mpas_mul(ewp_cur, coftz_cur), rw_final))));

        rwp_undamp_above = rwp_undamp;
        rw_damp_above = rw_final;
        coftz_above = coftz_cur;
        ewp_above = ewp_cur;
    }
}

extern "C" __global__ __launch_bounds__(64, 4) void acoustic_column_fused_smem_v841(
    const int nlev, const int ncells, const int nedges,
    const int small_step, const int write_avg, const int k_dss_min, const float dts,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ signs_sm,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ theta_m,
    const float * __restrict__ zz,
    const float * __restrict__ rho_zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ dss,
    const float * __restrict__ w,
    const float * __restrict__ rw,
    const float * __restrict__ rw_save,
    const float * __restrict__ tend_rw,
    const float * __restrict__ cofwr,
    const float * __restrict__ cofwz,
    const float * __restrict__ coftz,
    const float * __restrict__ cofwt,
    const float * __restrict__ cofrz,
    const float * __restrict__ a_tri,
    const float * __restrict__ alpha_tri,
    const float * __restrict__ gamma_tri,
    const float * __restrict__ etp,
    const float * __restrict__ etm,
    const float * __restrict__ ewp,
    const float * __restrict__ ewm,
    const float * __restrict__ ru_p,
    const float * __restrict__ rtheta_pp_in,
    const int has_spec_cell,
    const int n_cells_solve,
    const float * __restrict__ spec_zone_mask_cell,
    const float * __restrict__ tend_rho,
    const float * __restrict__ tend_rt,
    float * __restrict__ rw_p,
    float * __restrict__ rho_pp,
    float * __restrict__ rtheta_pp_out,
    float * __restrict__ ww_avg)
{
    extern __shared__ float s_rwp[];
    acoustic_column_fused_body(
        nlev, ncells, nedges, small_step, write_avg, k_dss_min, dts,
        n_edges_on_cell, edges_sm, cells_on_edge, signs_sm, dv_edge, inv_area_cell,
        theta_m, zz, rho_zz, fzm, fzp, rdzw, dss, w, rw, rw_save, tend_rw,
        cofwr, cofwz, coftz, cofwt, cofrz, a_tri, alpha_tri, gamma_tri,
        etp, etm, ewp, ewm, ru_p, rtheta_pp_in, has_spec_cell, n_cells_solve,
        spec_zone_mask_cell, tend_rho, tend_rt, rw_p, rho_pp, rtheta_pp_out, ww_avg, s_rwp);
}

extern "C" __global__ __launch_bounds__(64, 4) void acoustic_column_fused_indirect_v841(
    const int nlev, const int ncells, const int nedges,
    const int small_step, const int write_avg, const int rt_in_is_a_arg,
    const int use_dynamic_state,
    const AcousticGraphArgs * __restrict__ a)
{
    extern __shared__ float s_rwp[];
    /* When use_dynamic_state=1 (multi-card substeps >= 2): rt_in = rt_cur, rt_out = rt_prev.
       If rt_cur_is_b==0 (cur=a), rt_in=a and rt_out=b -> rt_in_is_a = 1 - rt_cur_is_b. */
    const int rt_in_is_a = use_dynamic_state ? (1 - a->rt_cur_is_b) : rt_in_is_a_arg;
    const float *rt_in = rt_in_is_a ? a->rt_a : a->rt_b;
    float *rt_out = rt_in_is_a ? a->rt_b : a->rt_a;
    acoustic_column_fused_body(
        nlev, ncells, nedges, small_step, write_avg, a->k_dss_min, a->dts,
        a->n_edges_on_cell, a->edges_sm, a->cells_on_edge, a->signs_sm, a->dv_edge, a->inv_area_cell,
        a->theta_m, a->zz, a->rho_zz, a->fzm, a->fzp, a->rdzw, a->dss, a->w, a->rw, a->rw_save, a->tend_rw,
        a->cofwr, a->cofwz, a->coftz, a->cofwt, a->cofrz, a->a_tri, a->alpha_tri, a->gamma_tri,
        a->etp, a->etm, a->ewp, a->ewm, a->ru_p, rt_in, a->has_spec_cell, a->n_cells_solve,
        a->spec_zone_mask_cell, a->tend_rho, a->tend_rt, a->rw_p, a->rho_pp, rt_out, a->ww_avg, s_rwp);
}

/* Fallback unfused kernels (retained for GPUWM_HEX_FAST_AC_FUSED_COL=0 A/B checks). */
extern "C" __global__ void acoustic_rs_ts_fast_v841(
    const int nlev, const int ncells, const int nedges,
    const int small_step, const float dts,
    const int * __restrict__ n_edges_on_cell,
    const int * __restrict__ edges_sm,
    const int * __restrict__ cells_on_edge,
    const float * __restrict__ signs_sm,
    const float * __restrict__ dv_edge,
    const float * __restrict__ inv_area_cell,
    const float * __restrict__ theta_m,
    const float * __restrict__ rdzw,
    const float * __restrict__ cofrz,
    const float * __restrict__ coftz,
    const float * __restrict__ ewm,
    const float * __restrict__ ru_p,
    const float * __restrict__ rw_p,
    const float * __restrict__ rho_pp,
    const float * __restrict__ rtheta_pp_in,
    const float * __restrict__ tend_rho,
    const float * __restrict__ tend_rt,
    const int has_spec_cell,
    const float * __restrict__ spec_zone_mask_cell,
    float2 * __restrict__ rsts,
    const int lpt)
{
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= ncells * nchunks) return;
    const int cell = idx % ncells;
    const int k0 = (idx / ncells) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    if (has_spec_cell && spec_zone_mask_cell[cell] != 0.0f) {
        for (int k = k0; k < k1; ++k) {
            rsts[C2(k, cell, ncells)] = make_float2(0.0f, 0.0f);
        }
        return;
    }
    const int count = n_edges_on_cell[cell];
    const bool hoisted = count <= HEX_HOIST_CELL;
    const float inv_area = inv_area_cell[cell];
    int ed[HEX_HOIST_CELL];
    int nb[HEX_HOIST_CELL];
    float sdd[HEX_HOIST_CELL];
#pragma unroll
    for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
        const bool live = hoisted && slot < count;
        const int edge = live ? edges_sm[slot * ncells + cell] : 0;
        ed[slot] = edge;
        const int c0 = live ? cells_on_edge[2 * edge] : 0;
        const int c1 = live ? cells_on_edge[2 * edge + 1] : 0;
        nb[slot] = (c0 == cell) ? c1 : c0;
        sdd[slot] = live ? mpas_mul(
            mpas_mul(signs_sm[slot * ncells + cell], dts), dv_edge[edge]) : 0.0f;
    }
    const bool step1 = (small_step == 1);
    float rwp_k = step1 ? 0.0f : rw_p[C2(k0, cell, ncells)];
    float coftz_k = coftz[C2(k0, cell, ncells)];
    for (int k = k0; k < k1; ++k) {
        const int ci = C2(k, cell, ncells);
        const int ci_p1 = C2(k + 1, cell, ncells);
        const float rwp_p1 = step1 ? 0.0f : rw_p[ci_p1];
        const float coftz_p1 = coftz[ci_p1];
        const float tm_self = theta_m[ci];
        float r = 0.0f;
        float t = 0.0f;
        if (hoisted) {
#pragma unroll
            for (int slot = 0; slot < HEX_HOIST_CELL; ++slot) {
                if (slot < count) {
                    const float flux = mpas_mul(mpas_mul(sdd[slot], ru_p[E2(k, ed[slot], nedges)]), inv_area);
                    r = mpas_sub(r, flux);
                    t = mpas_sub(t, mpas_mul(mpas_mul(flux, 0.5f),
                        mpas_add(tm_self, theta_m[C2(k, nb[slot], ncells)])));
                }
            }
        } else {
            for (int slot = 0; slot < count; ++slot) {
                const int edge = edges_sm[slot * ncells + cell];
                const int c0 = cells_on_edge[2 * edge];
                const int c1 = cells_on_edge[2 * edge + 1];
                const float flux = mpas_mul(mpas_mul(mpas_mul(
                    mpas_mul(signs_sm[slot * ncells + cell], dts), dv_edge[edge]),
                    ru_p[E2(k, edge, nedges)]), inv_area);
                r = mpas_sub(r, flux);
                t = mpas_sub(t, mpas_mul(mpas_mul(flux, 0.5f),
                    mpas_add(theta_m[C2(k, c1, ncells)], theta_m[C2(k, c0, ncells)])));
            }
        }
        const float rp_k = step1 ? 0.0f : rho_pp[ci];
        const float rt_k = step1 ? 0.0f : rtheta_pp_in[ci];
        r = mpas_add(mpas_add(rp_k, mpas_mul(dts, tend_rho[ci])), r);
        r = mpas_sub(r, mpas_mul(mpas_mul(dts, cofrz[k]), mpas_sub(
            mpas_mul(ewm[k + 1], rwp_p1), mpas_mul(ewm[k], rwp_k))));
        t = mpas_add(mpas_add(rt_k, mpas_mul(dts, tend_rt[ci])), t);
        t = mpas_sub(t, mpas_mul(mpas_mul(dts, rdzw[k]), mpas_sub(
            mpas_mul(mpas_mul(ewm[k + 1], coftz_p1), rwp_p1),
            mpas_mul(mpas_mul(ewm[k], coftz_k), rwp_k))));
        rsts[ci] = make_float2(r, t);
        rwp_k = rwp_p1;
        coftz_k = coftz_p1;
    }
}

extern "C" __global__ void acoustic_column_solve_smem_v841(
    const int nlev, const int ncells, const int small_step,
    const int write_avg, const int k_dss_min, const float dts,
    const float * __restrict__ zz,
    const float * __restrict__ rho_zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ dss,
    const float * __restrict__ w,
    const float * __restrict__ rw,
    const float * __restrict__ rw_save,
    const float * __restrict__ tend_rw,
    const float2 * __restrict__ rsts,
    const float * __restrict__ cofwr,
    const float * __restrict__ cofwz,
    const float * __restrict__ coftz,
    const float * __restrict__ cofwt,
    const float * __restrict__ cofrz,
    const float * __restrict__ a_tri,
    const float * __restrict__ alpha_tri,
    const float * __restrict__ gamma_tri,
    const float * __restrict__ etp,
    const float * __restrict__ etm,
    const float * __restrict__ ewp,
    const float * __restrict__ ewm,
    const float * __restrict__ rtheta_pp_in,
    const int has_spec_cell,
    const int n_cells_solve,
    const float * __restrict__ spec_zone_mask_cell,
    const float * __restrict__ tend_rho,
    const float * __restrict__ tend_rt,
    float * __restrict__ rw_p,
    float * __restrict__ rho_pp,
    float * __restrict__ rtheta_pp_out,
    float * __restrict__ ww_avg)
{
    extern __shared__ float s_rwp[];
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int cell = blockIdx.x * bdim + tid;
    if (cell >= ncells) return;

    const float dts2 = mpas_mul(dts, dts);
    const bool step1 = (small_step == 1);
    if (cell >= n_cells_solve) {
        if (step1) {
            rw_p[C2(nlev, cell, ncells)] = 0.0f;
            if (write_avg) ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < nlev; ++k) {
            const int i = C2(k, cell, ncells);
            rho_pp[i] = 0.0f;
            rtheta_pp_out[i] = 0.0f;
            rw_p[i] = 0.0f;
            if (write_avg) ww_avg[i] = 0.0f;
        }
        return;
    }
    if (has_spec_cell && spec_zone_mask_cell[cell] != 0.0f) {
        if (step1) {
            rw_p[C2(nlev, cell, ncells)] = 0.0f;
            if (write_avg) ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < nlev; ++k) {
            const int i = C2(k, cell, ncells);
            const float rp0 = step1 ? 0.0f : rho_pp[i];
            const float rt0 = step1 ? 0.0f : rtheta_pp_in[i];
            const float rw0 = step1 ? 0.0f : rw_p[i];
            rho_pp[i] = mpas_add(rp0, mpas_mul(dts, tend_rho[i]));
            rtheta_pp_out[i] = mpas_add(rt0, mpas_mul(dts, tend_rt[i]));
            const float rw_new = mpas_add(rw0, mpas_mul(dts, tend_rw[i]));
            rw_p[i] = rw_new;
            if (write_avg) {
                const float ww0 = step1 ? 0.0f : ww_avg[i];
                ww_avg[i] = mpas_add(ww0, mpas_mul(ewp[k], rw_new));
            }
        }
        return;
    }
    if (step1) {
        rw_p[C2(nlev, cell, ncells)] = 0.0f;
        if (write_avg) {
            ww_avg[C2(0, cell, ncells)] = 0.0f;
            ww_avg[C2(nlev, cell, ncells)] = 0.0f;
        }
    }

    float rwp_prev = step1 ? 0.0f : rw_p[C2(0, cell, ncells)];
    s_rwp[tid] = rwp_prev;

    const float2 rsts0 = rsts[C2(0, cell, ncells)];
    float rs_prev = rsts0.x;
    float ts_prev = rsts0.y;
    float rp_prev = step1 ? 0.0f : rho_pp[C2(0, cell, ncells)];
    float rt_prev = step1 ? 0.0f : rtheta_pp_in[C2(0, cell, ncells)];
    float zz_prev = zz[C2(0, cell, ncells)];
    float cofwt_prev = cofwt[C2(0, cell, ncells)];

    for (int k = 1; k < nlev; ++k) {
        const int i = C2(k, cell, ncells);
        const float cur_rw = step1 ? 0.0f : rw_p[i];
        if (write_avg) {
            const float ww_in = step1 ? 0.0f : ww_avg[i];
            ww_avg[i] = mpas_add(ww_in, mpas_mul(ewm[k], cur_rw));
        }

        const float2 rsts_k = rsts[i];
        const float rs_k = rsts_k.x;
        const float ts_k = rsts_k.y;
        const float rp_k = step1 ? 0.0f : rho_pp[i];
        const float rt_k = step1 ? 0.0f : rtheta_pp_in[i];
        const float zz_k = zz[i];
        const float cofwt_k = cofwt[i];

        const float etp_k = etp[k], etp_m = etp[k - 1];
        const float etm_k = etm[k], etm_m = etm[k - 1];
        const float theta_imp = mpas_sub(
            mpas_mul(mpas_mul(etp_k, zz_k), ts_k),
            mpas_mul(mpas_mul(etp_m, zz_prev), ts_prev));
        const float theta_exp = mpas_sub(
            mpas_mul(mpas_mul(etm_k, zz_k), rt_k),
            mpas_mul(mpas_mul(etm_m, zz_prev), rt_prev));
        const float dens_imp = mpas_add(mpas_mul(etp_k, rs_k), mpas_mul(etp_m, rs_prev));
        const float dens_exp = mpas_add(mpas_mul(etm_k, rp_k), mpas_mul(etm_m, rp_prev));
        const float heat_up = mpas_add(mpas_mul(etp_k, ts_k), mpas_mul(etm_k, rt_k));
        const float heat_lo = mpas_add(mpas_mul(etp_m, ts_prev), mpas_mul(etm_m, rt_prev));

        float inner = mpas_sub(tend_rw[i], mpas_mul(cofwz[i], mpas_add(theta_imp, theta_exp)));
        inner = mpas_sub(inner, mpas_mul(cofwr[i], mpas_add(dens_imp, dens_exp)));
        inner = mpas_add(inner, mpas_mul(cofwt_k, heat_up));
        inner = mpas_add(inner, mpas_mul(cofwt_prev, heat_lo));
        const float rhs = mpas_add(cur_rw, mpas_mul(dts, inner));
        const float fwd = mpas_mul(mpas_sub(rhs, mpas_mul(mpas_mul(dts2, a_tri[i]), rwp_prev)), alpha_tri[i]);
        s_rwp[k * bdim + tid] = fwd;
        rwp_prev = fwd;

        rs_prev = rs_k; ts_prev = ts_k;
        rp_prev = rp_k; rt_prev = rt_k;
        zz_prev = zz_k; cofwt_prev = cofwt_k;
    }

    float rwp_undamp_above = step1 ? 0.0f : rw_p[C2(nlev, cell, ncells)];
    float rw_damp_above = rwp_undamp_above;
    float coftz_above = coftz[C2(nlev, cell, ncells)];
    float ewp_above = ewp[nlev];

    for (int k = nlev - 1; k >= 0; --k) {
        const int i = C2(k, cell, ncells);
        const float rwp_undamp = mpas_sub(s_rwp[k * bdim + tid], mpas_mul(gamma_tri[i], rwp_undamp_above));
        float rw_final = rwp_undamp;
        if (k >= 1) {
            if (k >= k_dss_min) {
                const float dss_k = dss[i];
                if (dss_k != 0.0f) {
                    const int im = C2(k - 1, cell, ncells);
                    const float delta_saved = mpas_sub(rw_save[i], rw[i]);
                    const float zz_int = mpas_add(mpas_mul(fzm[k], zz[i]), mpas_mul(fzp[k], zz[im]));
                    const float rho_int = mpas_add(mpas_mul(fzm[k], rho_zz[i]), mpas_mul(fzp[k], rho_zz[im]));
                    float val = mpas_add(rwp_undamp, delta_saved);
                    val = mpas_sub(val, mpas_mul(mpas_mul(mpas_mul(mpas_mul(dts, dss_k), zz_int), rho_int), w[i]));
                    val = mpas_div(val, mpas_add(1.0f, mpas_mul(dts, dss_k)));
                    rw_final = mpas_sub(val, delta_saved);
                }
            }
            rw_p[i] = rw_final;
            if (write_avg) {
                ww_avg[i] = mpas_add(ww_avg[i], mpas_mul(ewp[k], rw_final));
            }
        } else {
            rw_p[i] = rw_final;
        }
        const float coftz_cur = coftz[i];
        const float ewp_cur = ewp[k];
        const float2 rsts_i = rsts[i];
        rho_pp[i] = mpas_sub(rsts_i.x, mpas_mul(mpas_mul(dts, cofrz[k]),
            mpas_sub(mpas_mul(ewp_above, rw_damp_above), mpas_mul(ewp_cur, rw_final))));
        rtheta_pp_out[i] = mpas_sub(rsts_i.y, mpas_mul(mpas_mul(dts, rdzw[k]),
            mpas_sub(mpas_mul(mpas_mul(ewp_above, coftz_above), rw_damp_above),
                     mpas_mul(mpas_mul(ewp_cur, coftz_cur), rw_final))));

        rwp_undamp_above = rwp_undamp;
        rw_damp_above = rw_final;
        coftz_above = coftz_cur;
        ewp_above = ewp_cur;
    }
}
"""


class _AcousticGraphArgs(ctypes.Structure):
    _fields_ = [
        ("cells_on_edge", ctypes.c_uint64),
        ("n_edges_on_cell", ctypes.c_uint64),
        ("edges_sm", ctypes.c_uint64),
        ("signs_sm", ctypes.c_uint64),
        ("dv_edge", ctypes.c_uint64),
        ("inv_area_cell", ctypes.c_uint64),
        ("fzm", ctypes.c_uint64),
        ("fzp", ctypes.c_uint64),
        ("rdzw", ctypes.c_uint64),
        ("etp", ctypes.c_uint64),
        ("etm", ctypes.c_uint64),
        ("ewp", ctypes.c_uint64),
        ("ewm", ctypes.c_uint64),
        ("pgrad_terr", ctypes.c_uint64),
        ("inv_theta_sum", ctypes.c_uint64),
        ("theta_m", ctypes.c_uint64),
        ("zz", ctypes.c_uint64),
        ("rho_zz", ctypes.c_uint64),
        ("dss", ctypes.c_uint64),
        ("w", ctypes.c_uint64),
        ("rw", ctypes.c_uint64),
        ("rw_save", ctypes.c_uint64),
        ("tend_ru", ctypes.c_uint64),
        ("tend_rho", ctypes.c_uint64),
        ("tend_rt", ctypes.c_uint64),
        ("tend_rw", ctypes.c_uint64),
        ("cofwr", ctypes.c_uint64),
        ("cofwz", ctypes.c_uint64),
        ("coftz", ctypes.c_uint64),
        ("cofwt", ctypes.c_uint64),
        ("cofrz", ctypes.c_uint64),
        ("a_tri", ctypes.c_uint64),
        ("alpha_tri", ctypes.c_uint64),
        ("gamma_tri", ctypes.c_uint64),
        ("spec_zone_mask_cell", ctypes.c_uint64),
        ("edge_ids", ctypes.c_uint64),
        ("ru_p", ctypes.c_uint64),
        ("rw_p", ctypes.c_uint64),
        ("rho_pp", ctypes.c_uint64),
        ("rt_a", ctypes.c_uint64),
        ("rt_b", ctypes.c_uint64),
        ("ru_avg", ctypes.c_uint64),
        ("ww_avg", ctypes.c_uint64),
        ("dts", ctypes.c_float),
        ("damp_coeff", ctypes.c_float),
        ("k_dss_min", ctypes.c_int32),
        ("has_spec_cell", ctypes.c_int32),
        ("n_cells_solve", ctypes.c_int32),
        ("n_sel", ctypes.c_int32),
        ("old_is_zero", ctypes.c_int32),
        ("rt_cur_is_b", ctypes.c_int32),
    ]


assert ctypes.sizeof(_AcousticGraphArgs) == 376

_GRAPH_ARGS_BYTES = ctypes.sizeof(_AcousticGraphArgs)
_GRAPH_RING_SLOTS = 256
_GRAPH_RING_SLOTS_MAX = 1024
_GRAPH_CACHE_MAX = 32
_ARG_RING_CACHE_MAX = 32
_GRAPH_DISABLED_MAX = 128

_FAST_AC_KERNELS: dict[tuple[Any, str], Any] = {}
_COMPILE_LOCK = threading.Lock()
_CACHE_LOCK = threading.RLock()
_EDGE_PART_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, Any, Any, int]] = {}
_DUMMY_F32_CACHE: dict[int, Any] = {}
_DUMMY_I32_CACHE: dict[int, Any] = {}
_ARG_RING_CACHE: OrderedDict[tuple[int, int, int], Any] = OrderedDict()
_AC_GRAPH_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_AC_GRAPH_DISABLED: OrderedDict[tuple[Any, ...], tuple[str, str]] = OrderedDict()
_QUARANTINED_RINGS: list[Any] = []
# Permanent CUDA capture-unsupported error codes (transient errors like cudaErrorMemoryAllocation=2 retry!)
_PERMANENT_CAPTURE_ERROR_CODES = frozenset((900, 901, 904, 905, 906))


def _stream_owner_key(dev: int, stream_ptr: int) -> tuple[int, int, int]:
    """Key default/PTDS streams by host thread so threads never share a descriptor."""
    ptr = int(stream_ptr)
    tid = threading.get_ident() if ptr in (0, 1, 2) else 0
    return (int(dev), ptr, tid)


class _ArgUploadRing:
    """Per-(device, stream, [thread]) 16-slot pinned host staging ring + 1 device descriptor.

    Holds a per-ring mutex serializing slot-acquire -> fill -> H2D upload -> graph replay
    on any shared explicit stream, and a ``last_use_event`` synchronized before retirement
    so eviction or teardown can never reuse or free a descriptor while GPU work is in flight.
    """

    __slots__ = (
        "cp", "device_id", "owner_key", "lock", "d_args", "h_slots",
        "events", "used", "pos", "last_use_event", "has_use", "retired",
    )

    def __init__(self, cp: Any, device_id: int = 0, owner_key: tuple[int, int, int] = (0, 0, 0)) -> None:
        self.cp = cp
        self.device_id = int(device_id)
        self.owner_key = owner_key
        self.lock = threading.Lock()
        self.d_args = cp.empty((_GRAPH_ARGS_BYTES,), dtype=cp.uint8)
        self.h_slots = [cp.cuda.alloc_pinned_memory(_GRAPH_ARGS_BYTES) for _ in range(_GRAPH_RING_SLOTS)]
        self.events = [cp.cuda.Event(disable_timing=True) for _ in range(_GRAPH_RING_SLOTS)]
        self.used = [False] * _GRAPH_RING_SLOTS
        self.pos = 0
        self.last_use_event = cp.cuda.Event(disable_timing=True)
        self.has_use = False
        self.retired = False

    def next_host_slot(self) -> tuple[int, Any, Any]:
        n = len(self.h_slots)
        slot = self.pos
        ev = self.events[slot]
        if self.used[slot] and not ev.done:
            if n < _GRAPH_RING_SLOTS_MAX:
                # Grow pinned staging ring (376 B/slot) instead of forcing a mid-step GPU stall.
                new_slot = n
                self.h_slots.append(self.cp.cuda.alloc_pinned_memory(_GRAPH_ARGS_BYTES))
                self.events.append(self.cp.cuda.Event(disable_timing=True))
                self.used.append(False)
                self.pos = (slot + 1) % (n + 1)
                return new_slot, self.h_slots[new_slot], self.events[new_slot]
            ev.synchronize()
        self.pos = (slot + 1) % n
        return slot, self.h_slots[slot], ev

    def upload(self, slot: int, h_mem: Any, ev: Any, stream: Any) -> None:
        self.cp.cuda.runtime.memcpyAsync(
            int(self.d_args.data.ptr),
            int(h_mem.ptr),
            _GRAPH_ARGS_BYTES,
            self.cp.cuda.runtime.memcpyHostToDevice,
            int(stream.ptr),
        )
        ev.record(stream)
        self.used[slot] = True
        self.last_use_event.record(stream)
        self.has_use = True

    def record_replay_done(self, stream: Any) -> None:
        self.last_use_event.record(stream)
        self.has_use = True

    def retire(self) -> None:
        """Wait for every pending DMA and graph replay before freeing pinned/device buffers.

        If an event query/sync fails, retain ownership of the ring in ``_QUARANTINED_RINGS``
        so the allocator can never reuse pinned/device memory while GPU work may be pending,
        and surface the error to the caller.
        """
        with self.lock:
            if self.retired:
                return
            self.retired = True
            try:
                with self.cp.cuda.Device(self.device_id):
                    for slot, ev in enumerate(self.events):
                        if self.used[slot] and not ev.done:
                            ev.synchronize()
                    if self.has_use and not self.last_use_event.done:
                        self.last_use_event.synchronize()
            except Exception:
                _QUARANTINED_RINGS.append(self)
                raise
            self.used = [False] * len(self.h_slots)
            self.has_use = False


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


def _evict_graphs_for_ring(ring: _ArgUploadRing) -> None:
    dead = [k for k, v in _AC_GRAPH_CACHE.items() if v[1] is ring]
    for k in dead:
        _AC_GRAPH_CACHE.pop(k, None)


def _get_arg_ring(cp: Any, dev: int, stream_ptr: int) -> _ArgUploadRing:
    key = _stream_owner_key(dev, stream_ptr)
    evicted: _ArgUploadRing | None = None
    with _CACHE_LOCK:
        ring = _ARG_RING_CACHE.get(key)
        if ring is not None and not ring.retired:
            _ARG_RING_CACHE.move_to_end(key)
            return ring
        if len(_ARG_RING_CACHE) >= _ARG_RING_CACHE_MAX:
            _, evicted = _ARG_RING_CACHE.popitem(last=False)
            _evict_graphs_for_ring(evicted)
        ring = _ArgUploadRing(cp, device_id=int(dev), owner_key=key)
        _ARG_RING_CACHE[key] = ring
    if evicted is not None:
        evicted.retire()
    return ring


def _fused_column_enabled(*, one_card_regional: bool = False) -> bool:
    """Whether the acoustic substep runs the fused rs/ts + column-solve kernel.

    ``WOOF_HEX_FAST_AC_FUSED_COL`` set to anything decides (``0`` off, otherwise on). Unset, the fused kernel
    runs everywhere except a limited-area run on one card: there the unfused pair (rs/ts, then the column
    solve, with the 59-level split solve where it applies) is the default, because it measured faster on the
    hrrrv5 3 km la3km-cull case (59,419 cells x 59 levels) on an sm_120 card (RESULT of the
    hrrrv5-3km-speed-072 package, woof hex 0.7.2). A limited-area rank takes the same pair inside its replayed
    subcycle (cuda_subcycle_graphs); without the replay it keeps the fused kernel, which this module's own
    graphs between two Round C exchanges are made of. Global runs keep the fused default.
    """
    text = os.environ.get("WOOF_HEX_FAST_AC_FUSED_COL")
    if text is not None and text.strip() != "":
        return text.strip() != "0"
    return not one_card_regional


def _l59_split_enabled(nlev: int, use_fused_col: bool) -> bool:
    """The 59-level split column solve replaces the generic unfused solve (``WOOF_HEX_ACOUSTIC_L59_SPLIT=0`` off)."""
    if use_fused_col or int(nlev) != L59_NLEV:
        return False
    return os.environ.get("WOOF_HEX_ACOUSTIC_L59_SPLIT", "1").strip() != "0"


def _acoustic_graph_enabled(cp: Any, kernel_cache: Any | None) -> bool:
    if os.environ.get("WOOF_HEX_ACOUSTIC_GRAPH", "1").strip() == "0":
        return False
    if os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto").strip() == "0":
        return False
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is not None:
        hook = getattr(cache, "post_launch", None)
        if hook is not None:
            will_skip = getattr(hook, "_will_skip_acoustic_fast", None)
            if callable(will_skip):
                if not will_skip():
                    return False
            elif getattr(hook, "_skips_fast_modules", False):
                from .turbo_controls import fast_dycore_enabled
                if not fast_dycore_enabled():
                    return False
            else:
                return False
    try:
        stream = cp.cuda.get_current_stream()
        if getattr(stream, "is_capturing", lambda: False)():
            return False
        # THE BREAKAGE THIS PREVENTS (0.7.15, a 60 km globe): the passes before the capture took this inner graph, so the
        # kernels the capture launches in its place were first loaded inside it. Loading waits for the card, which a
        # capture refuses, and the whole run lost its replayed dynamics.
        from .cuda_subcycle_graphs import preparing_graph
        if preparing_graph():
            return False
        if not hasattr(cp.cuda.runtime, "streamCaptureModeThreadLocal"):
            return False
        if not hasattr(cp.cuda, "alloc_pinned_memory"):
            return False
    except Exception:
        return False
    return True


def get_acoustic_graph_disabled_reasons() -> dict[tuple[Any, ...], tuple[str, str]]:
    """Return a bounded snapshot of graph keys that fell back to eager and why."""
    with _CACHE_LOCK:
        return dict(_AC_GRAPH_DISABLED)


def clear_acoustic_graph_cache() -> None:
    """Safely synchronize and release cached acoustic CUDA graphs and descriptor rings.

    Retires or quarantines EVERY detached ring before surfacing the first retirement error,
    so a failing first ring can never abandon later rings with pending GPU DMAs.
    """
    with _CACHE_LOCK:
        rings = list(_ARG_RING_CACHE.values())
        _AC_GRAPH_CACHE.clear()
        _AC_GRAPH_DISABLED.clear()
        _ARG_RING_CACHE.clear()
        _EDGE_PART_CACHE.clear()
    first_err: Exception | None = None
    for ring in rings:
        try:
            ring.retire()
        except Exception as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


class _AcousticExchangeView:
    __slots__ = ("rho_pp", "rtheta_pp", "ru_p")

    def __init__(self, rho_pp: Any, rtheta_pp: Any, ru_p: Any) -> None:
        self.rho_pp = rho_pp
        self.rtheta_pp = rtheta_pp
        self.ru_p = ru_p


def _get_verified_edge_partition(
    halo_exchange: Any, mesh: Any, nedges: int
) -> tuple[Any, Any] | None:
    """Return verified compact (interior_ids, boundary_ids) for overlap during Round C, or None.

    Only admits verified exact-once inline current-stream transports (ProcessHaloTransport,
    SameHostTransport, StepSlotTransport) paired with SameHostHaloExchanger, and verifies
    every interior edge has edge < n_owned_edges and both endpoints in [0, n_owned_cells).
    """
    if os.environ.get("WOOF_HEX_FAST_AC_OVERLAP", "1").strip() == "0":
        return None
    from .partition_samehost_v841 import SameHostHaloExchanger
    from .partition_samehost_transport_v841 import SameHostTransport
    from .partition_process_transport_v841 import ProcessHaloTransport
    from .partition_samehost_pipeline_v841 import StepSlotTransport

    from .cuda_subcycle_graphs import rank_exchanger
    halo_exchange = rank_exchanger(halo_exchange)
    if type(halo_exchange) is not SameHostHaloExchanger:
        return None
    if type(getattr(halo_exchange, "link", None)) not in (
        ProcessHaloTransport,
        SameHostTransport,
        StepSlotTransport,
    ):
        return None
    mask = getattr(halo_exchange, "interior_edge_mask", None)
    tables = getattr(halo_exchange, "tables", None)
    if mask is None or tables is None:
        return None
    cp = _base._cupy()
    dev = int(cp.cuda.Device().id)
    if (
        not isinstance(mask, cp.ndarray)
        or mask.ndim != 1
        or mask.shape != (int(nedges),)
        or mask.dtype != cp.uint8
        or int(mask.device.id) != dev
    ):
        return None
    n_owned_cells = getattr(tables, "n_owned_cells", None)
    n_owned_edges = getattr(tables, "n_owned_edges", None)
    if n_owned_cells is None or n_owned_edges is None:
        return None
    n_owned_cells = int(n_owned_cells)
    n_owned_edges = int(n_owned_edges)
    if not (0 <= n_owned_edges <= int(nedges)) or n_owned_cells < 0:
        return None
    coe = mesh.cells_on_edge
    stream = cp.cuda.get_current_stream()
    capturing = bool(getattr(stream, "is_capturing", lambda: False)())
    allow_cache = bool(getattr(halo_exchange, "_fast_edge_part_warmed", False))
    gen = getattr(halo_exchange, "_fast_edge_part_gen", 0)
    key = (
        dev,
        id(halo_exchange),
        gen,
        int(mask.data.ptr),
        int(coe.data.ptr),
        int(nedges),
        n_owned_cells,
        n_owned_edges,
    )
    if allow_cache:
        with _CACHE_LOCK:
            hit = _EDGE_PART_CACHE.get(key)
        if hit is not None and hit[0] is mask and hit[1] is coe:
            if hit[4] is not None and not hit[4].done and (int(stream.ptr) != hit[5] or int(stream.ptr) in (0, 1, 2)):
                stream.wait_event(hit[4])
            return hit[2], hit[3]
    if capturing:
        # Never perform host readbacks or publish capture-only allocations into eager cache.
        return None
    interior_ids = cp.flatnonzero(mask != 0).astype(cp.int32)
    boundary_ids = cp.flatnonzero(mask == 0).astype(cp.int32)
    if int(interior_ids.size) + int(boundary_ids.size) != int(nedges):
        return None
    if int(interior_ids.size) > 0:
        if int(cp.max(interior_ids).item()) >= n_owned_edges:
            return None
        ep = coe[interior_ids]
        if int(cp.min(ep).item()) < 0 or int(cp.max(ep).item()) >= n_owned_cells:
            return None
    if allow_cache:
        ev = cp.cuda.Event(disable_timing=True)
        ev.record(stream)
        ev.synchronize()
        with _CACHE_LOCK:
            if len(_EDGE_PART_CACHE) >= 16:
                _EDGE_PART_CACHE.clear()
            _EDGE_PART_CACHE[key] = (mask, coe, interior_ids, boundary_ids, None, int(stream.ptr))
    return interior_ids, boundary_ids


def _get_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), name)
    k = _FAST_AC_KERNELS.get(key)
    if k is None:
        with _COMPILE_LOCK:
            k = _FAST_AC_KERNELS.get(key)
            if k is None:
                k = cache.raw_kernel(name, _FAST_ACOUSTIC_SOURCE, module_key=MODULE_KEY)
                _FAST_AC_KERNELS[key] = k
    return k


def _launch_1d(k: Any, count: int, args: tuple[Any, ...], block: int = 256) -> None:
    if count <= 0:
        return
    blocks = (int(count) + block - 1) // block
    k((blocks,), (block,), args)


#: id of a damping array -> (weak reference to it, {levels: lowest damped level}), for arrays a driver has warmed.
_DSS_MIN: dict[int, tuple[Any, dict[int, int]]] = {}


def warm_k_dss_min(dss: Any, nlev: int) -> int:
    """Read the lowest damped level back once and keep it with the array, which its driver never writes again.

    THE BREAKAGE THIS PREVENTS (0.4.15 to 0.7.13): the value was kept as an attribute of the vertical grid, whose
    container takes no new attributes, so every acoustic stage waited for the card and no regional graph was captured."""
    key = id(dss)
    held = _DSS_MIN.get(key)
    if held is None or held[0]() is not dss:
        held = _DSS_MIN[key] = (weakref.ref(dss, lambda _gone: _DSS_MIN.pop(key, None)), {})
    held[1].pop(int(nlev), None)
    held[1][int(nlev)] = value = _get_k_dss_min(dss, nlev)
    return value


def _get_k_dss_min(dss: Any, nlev: int) -> int:
    """The lowest vertical index with nonzero damping: the warmed value, else read from the card now.

    An array no driver warmed is read live, so a write into it is never missed; inside a capture, where nothing can be
    read back, such an array gives 1, which damps every level."""
    held = _DSS_MIN.get(id(dss))
    if held is not None and held[0]() is dss and int(nlev) in held[1]:
        return held[1][int(nlev)]
    cp = _base._cupy()
    if getattr(cp.cuda.get_current_stream(), "is_capturing", lambda: False)():
        return 1
    active = cp.nonzero(cp.any(dss[:nlev] != 0.0, axis=1))[0]
    return max(1, int(active[0].item()) if active.size > 0 else int(nlev))


def build_subcycle_edge_pack_v841(
    mesh: Any,
    context: Any,
    *,
    theta_m: Any,
    zz: Any,
    exner: Any,
    cqu: Any,
    zxu: Any,
    spec_zone_mask_edge: Any,
    n_cells_solve: int,
    cells_on_edge_sentinel: Any | None = None,
    gravity: float = 9.80616,
    rgas: float = 287.0,
    cp_val: float = 1004.5,
    kernel_cache: Any | None = None,
) -> tuple[Any, Any]:
    cp = _base._cupy()
    nlev, nedges = int(cqu.shape[0]), int(cqu.shape[1])
    ncells = int(theta_m.shape[1])
    pgrad_terr = cp.empty((nlev, nedges, 2), dtype=cp.float32)
    inv_theta_sum = cp.empty((nlev, nedges), dtype=cp.float32)
    lpt = nlev if nlev <= 64 else 32
    nchunks = (nlev + lpt - 1) // lpt
    coe_sent = mesh.cells_on_edge if cells_on_edge_sentinel is None else cells_on_edge_sentinel
    _launch_1d(
        _get_kernel("acoustic_edge_pack_v841", kernel_cache),
        nedges * nchunks,
        (
            np.int32(nlev), np.int32(nedges), np.int32(ncells),
            np.float32(gravity), np.float32(rgas), np.float32(cp_val),
            np.int32(n_cells_solve),
            mesh.cells_on_edge, coe_sent, context.inv_dc_edge, spec_zone_mask_edge,
            theta_m, zz, exner, cqu, zxu,
            pgrad_terr, inv_theta_sum, np.int32(lpt),
        ),
    )
    return pgrad_terr, inv_theta_sum


def _fill_graph_args(
    h_mem: Any,
    *,
    mesh: Any,
    edges_sm: Any,
    signs_sm: Any,
    context: Any,
    forcing: Any,
    coefficients: Any,
    pgrad_terr: Any,
    inv_theta_sum: Any,
    fzm: Any,
    fzp: Any,
    rdzw: Any,
    spec_cell_arr: Any,
    edge_ids_arr: Any,
    ru_p: Any,
    rw_p: Any,
    rho_pp: Any,
    rt_a: Any,
    rt_b: Any,
    ru_avg: Any,
    ww_avg: Any,
    dts: float,
    damp_coeff: float,
    k_dss_min: int,
    has_spec_cell: int,
    n_cells_solve: int,
    n_sel: int = 0,
    old_is_zero: int = 0,
    rt_cur_is_b: int = 0,
) -> None:
    st = _AcousticGraphArgs.from_address(int(h_mem.ptr))
    st.cells_on_edge = int(mesh.cells_on_edge.data.ptr)
    st.n_edges_on_cell = int(mesh.n_edges_on_cell.data.ptr)
    st.edges_sm = int(edges_sm.data.ptr)
    st.signs_sm = int(signs_sm.data.ptr)
    st.dv_edge = int(mesh.dv_edge.data.ptr)
    st.inv_area_cell = int(context.inv_area_cell.data.ptr)
    st.fzm = int(fzm.data.ptr)
    st.fzp = int(fzp.data.ptr)
    st.rdzw = int(rdzw.data.ptr)
    st.etp = int(context.etp.data.ptr)
    st.etm = int(context.etm.data.ptr)
    st.ewp = int(context.ewp.data.ptr)
    st.ewm = int(context.ewm.data.ptr)
    st.pgrad_terr = int(pgrad_terr.data.ptr)
    st.inv_theta_sum = int(inv_theta_sum.data.ptr)
    st.theta_m = int(forcing.theta_m.data.ptr)
    st.zz = int(forcing.zz.data.ptr)
    st.rho_zz = int(forcing.rho_zz.data.ptr)
    st.dss = int(forcing.dss.data.ptr)
    st.w = int(forcing.w.data.ptr)
    st.rw = int(forcing.rw.data.ptr)
    st.rw_save = int(forcing.rw_save.data.ptr)
    st.tend_ru = int(forcing.tend_ru.data.ptr)
    st.tend_rho = int(forcing.tend_rho.data.ptr)
    st.tend_rt = int(forcing.tend_rt.data.ptr)
    st.tend_rw = int(forcing.tend_rw.data.ptr)
    st.cofwr = int(coefficients.cofwr.data.ptr)
    st.cofwz = int(coefficients.cofwz.data.ptr)
    st.coftz = int(coefficients.coftz.data.ptr)
    st.cofwt = int(coefficients.cofwt.data.ptr)
    st.cofrz = int(coefficients.cofrz.data.ptr)
    st.a_tri = int(coefficients.a_tri.data.ptr)
    st.alpha_tri = int(coefficients.alpha_tri.data.ptr)
    st.gamma_tri = int(coefficients.gamma_tri.data.ptr)
    st.spec_zone_mask_cell = int(spec_cell_arr.data.ptr)
    st.edge_ids = int(edge_ids_arr.data.ptr)
    st.ru_p = int(ru_p.data.ptr)
    st.rw_p = int(rw_p.data.ptr)
    st.rho_pp = int(rho_pp.data.ptr)
    st.rt_a = int(rt_a.data.ptr)
    st.rt_b = int(rt_b.data.ptr)
    st.ru_avg = int(ru_avg.data.ptr)
    st.ww_avg = int(ww_avg.data.ptr)
    st.dts = float(np.float32(dts))
    st.damp_coeff = float(np.float32(damp_coeff))
    st.k_dss_min = int(k_dss_min)
    st.has_spec_cell = int(has_spec_cell)
    st.n_cells_solve = int(n_cells_solve)
    st.n_sel = int(n_sel)
    st.old_is_zero = int(old_is_zero)
    st.rt_cur_is_b = int(rt_cur_is_b)


def _get_or_capture_graph(cp: Any, key: tuple[Any, ...], ring: _ArgUploadRing, emit_fn: Any) -> Any | None:
    with _CACHE_LOCK:
        if key in _AC_GRAPH_DISABLED:
            return None
        hit = _AC_GRAPH_CACHE.get(key)
        if hit is not None:
            _AC_GRAPH_CACHE.move_to_end(key)
            return hit[0]
    cap_stream = cp.cuda.Stream(non_blocking=True)
    capturing = False
    try:
        with cap_stream:
            cap_stream.begin_capture(cp.cuda.runtime.streamCaptureModeThreadLocal)
            capturing = True
            emit_fn()
            graph = cap_stream.end_capture()
            capturing = False
    except Exception as exc:
        if capturing:
            try:
                cap_stream.end_capture()
            except Exception:
                pass
        # Permanently disable ONLY on non-transient capture-unsupported errors; allow transient
        # CUDA errors (e.g. cudaErrorMemoryAllocation=2) to fall back once and retry later.
        exc_name = type(exc).__name__
        status = getattr(exc, "status", None)
        permanent = (
            exc_name in ("AttributeError", "NotImplementedError", "TypeError")
            or (exc_name == "CUDARuntimeError" and status in _PERMANENT_CAPTURE_ERROR_CODES)
        )
        if permanent:
            with _CACHE_LOCK:
                if len(_AC_GRAPH_DISABLED) >= _GRAPH_DISABLED_MAX:
                    _AC_GRAPH_DISABLED.popitem(last=False)
                _AC_GRAPH_DISABLED[key] = (exc_name, str(exc)[:240])
        return None
    with _CACHE_LOCK:
        if len(_AC_GRAPH_CACHE) >= _GRAPH_CACHE_MAX:
            _AC_GRAPH_CACHE.popitem(last=False)
        _AC_GRAPH_CACHE[key] = (graph, ring)
    return graph


def advance_acoustic_stage_fast_v841(
    mesh: Any,
    context: Any,
    forcing: Any,
    coefficients: Any,
    *,
    edge_pack: tuple[Any, Any],
    acoustic_steps: int,
    stage: int = 3,
    defer_final_damp: bool = False,
    dts: float,
    damp_coeff: float,
    fzm: Any,
    fzp: Any,
    rdzw: Any,
    spec_zone_mask_cell: Any | None = None,
    n_cells_solve: int | None = None,
    halo_exchange: Any | None = None,
    kernel_cache: Any | None = None,
) -> tuple[Any, tuple[Any, ...] | None]:
    """Run all ``acoustic_steps`` substeps using zero-copy ping-pong + 1-plane smem fused Thomas.

    When ``halo_exchange`` is supplied, issues Round C after every acoustic substep,
    overlapping interior-edge fused damp+ru behind Round C DMA on verified transports.

    Returns ``(state, pending_final_damp)`` where ``pending_final_damp`` is
    ``(damp_coeff, old_is_zero, inv_theta_sum, rtheta_pp, rtheta_pp_old)`` when
    ``defer_final_damp=True`` (fused directly into ``recover_edges_and_u_fast_v841``),
    or ``None`` when final damping was applied in-place.
    """
    n_steps = int(acoustic_steps)
    if n_steps <= 0:
        raise ValueError(f"acoustic_steps must be positive, got {acoustic_steps}")
    cp = _base._cupy()
    nlev, ncells = map(int, forcing.rho_zz.shape)
    nedges = int(forcing.tend_ru.shape[1])
    pgrad_terr, inv_theta_sum = edge_pack
    write_avg = 1 if int(stage) == 3 else 0
    k_dss_min = _get_k_dss_min(forcing.dss, nlev)

    from .cuda_dycore_fast_v841 import fast_stencil_layout
    (edges_sm, signs_sm) = fast_stencil_layout(
        (mesh.edges_on_cell, mesh.edge_sign_on_cell), ncells
    )

    dummy_f32 = _get_dummy_f32(cp)
    dummy_i32 = _get_dummy_i32(cp)
    ru_p = cp.empty((nlev, nedges), dtype=cp.float32)
    rw_p = cp.empty((nlev + 1, ncells), dtype=cp.float32)
    rho_pp = cp.empty((nlev, ncells), dtype=cp.float32)
    rt_a = cp.empty((nlev, ncells), dtype=cp.float32)
    # 1-substep return exposes rt_b as rtheta_pp_old; match reference zero-initialization.
    rt_b = cp.zeros((nlev, ncells), dtype=cp.float32) if n_steps == 1 else cp.empty((nlev, ncells), dtype=cp.float32)
    ru_avg = cp.empty((nlev, nedges), dtype=cp.float32) if write_avg else dummy_f32
    ww_avg = cp.empty((nlev + 1, ncells), dtype=cp.float32) if write_avg else dummy_f32

    from .cuda_subcycle_graphs import preparing_graph
    use_fused_col = _fused_column_enabled(
        one_card_regional=(spec_zone_mask_cell is not None and (halo_exchange is None or preparing_graph()))
    )
    use_l59_split = _l59_split_enabled(nlev, use_fused_col)
    dts_f = np.float32(dts)
    dc_f = np.float32(damp_coeff)
    lpt_e = 7 if nlev >= 7 else nlev
    nchunks_e = (nlev + lpt_e - 1) // lpt_e
    lpt_c = 7 if nlev >= 7 else nlev
    nchunks_c = (nlev + lpt_c - 1) // lpt_c

    block_col = 64
    grid_col = (ncells + block_col - 1) // block_col
    smem_bytes = (nlev + 1) * block_col * 4

    has_spec_cell = 1 if spec_zone_mask_cell is not None else 0
    spec_cell_arr = spec_zone_mask_cell if spec_zone_mask_cell is not None else dummy_f32
    eff_cells_solve = ncells if n_cells_solve is None else int(n_cells_solve)

    cache_obj = _base._CACHE if kernel_cache is None else kernel_cache
    use_graph = use_fused_col and _acoustic_graph_enabled(cp, kernel_cache)

    # ---- Fast path A: single-card multi-substep CUDA Graph (collapses all 2*n_steps launches to 1!) ----
    if halo_exchange is None and use_graph and n_steps >= 2:
        dev = int(cp.cuda.Device().id)
        rank_stream = cp.cuda.get_current_stream()
        ring = _get_arg_ring(cp, dev, int(rank_stream.ptr))
        k_ru1_i = _get_kernel("acoustic_ru_step1_indirect_v841", kernel_cache)
        k_damp_i = _get_kernel("acoustic_damp_and_ru_indirect_v841", kernel_cache)
        k_col_i = _get_kernel("acoustic_column_fused_indirect_v841", kernel_cache)
        k_fd_i = None if defer_final_damp else _get_kernel("acoustic_final_damp_indirect_v841", kernel_cache)
        gkey = (
            ring.owner_key, int(ring.d_args.data.ptr), "single_full", id(cache_obj), MODULE_KEY,
            nlev, ncells, nedges, n_steps, write_avg, int(defer_final_damp), lpt_e, block_col,
        )

        def _emit_single_full() -> None:
            rt_cur_is_b = 0
            for step in range(1, n_steps + 1):
                if step == 1:
                    _launch_1d(k_ru1_i, nlev * nedges, (np.int32(nlev * nedges), np.int32(write_avg), ring.d_args))
                    rt_in_is_a = 0  # step1 writes rt_out=rt_a
                else:
                    old_is_zero = 1 if step == 2 else 0
                    _launch_1d(
                        k_damp_i, nedges * nchunks_e,
                        (
                            np.int32(nlev), np.int32(nedges), np.int32(ncells),
                            np.int32(old_is_zero), np.int32(write_avg), np.int32(rt_cur_is_b),
                            np.int32(0), ring.d_args, np.int32(lpt_e),
                        ),
                    )
                    rt_in_is_a = 1 - rt_cur_is_b
                k_col_i(
                    (grid_col,), (block_col,),
                    (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges),
                        np.int32(step), np.int32(write_avg), np.int32(rt_in_is_a),
                        np.int32(0), ring.d_args,
                    ),
                    shared_mem=smem_bytes,
                )
                if step >= 2:
                    rt_cur_is_b = 1 - rt_cur_is_b
            if not defer_final_damp:
                assert k_fd_i is not None
                _launch_1d(
                    k_fd_i, nedges * nchunks_e,
                    (
                        np.int32(nlev), np.int32(nedges), np.int32(ncells),
                        np.int32(1 if n_steps == 1 else 0), np.int32(rt_cur_is_b),
                        ring.d_args, np.int32(lpt_e),
                    ),
                )

        graph = _get_or_capture_graph(cp, gkey, ring, _emit_single_full)
        if graph is not None:
            launched = False
            with ring.lock:
                if not ring.retired:
                    slot, h_mem, ev = ring.next_host_slot()
                    _fill_graph_args(
                        h_mem,
                        mesh=mesh, edges_sm=edges_sm, signs_sm=signs_sm, context=context,
                        forcing=forcing, coefficients=coefficients,
                        pgrad_terr=pgrad_terr, inv_theta_sum=inv_theta_sum,
                        fzm=fzm, fzp=fzp, rdzw=rdzw,
                        spec_cell_arr=spec_cell_arr, edge_ids_arr=dummy_i32,
                        ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rt_a=rt_a, rt_b=rt_b,
                        ru_avg=ru_avg, ww_avg=ww_avg,
                        dts=dts, damp_coeff=damp_coeff, k_dss_min=k_dss_min,
                        has_spec_cell=has_spec_cell, n_cells_solve=eff_cells_solve,
                    )
                    ring.upload(slot, h_mem, ev, rank_stream)
                    graph.launch(stream=rank_stream)
                    _graph_launched("acoustic")
                    ring.record_replay_done(rank_stream)
                    launched = True
            if launched:
                # Final ping-pong state: step 1 writes rt_a (cur=rt_a); each step >= 2 flips (n_steps - 1 flips).
                rt_cur_is_b_end = (n_steps - 1) & 1
                rt_cur = rt_b if rt_cur_is_b_end else rt_a
                rt_prev = rt_a if rt_cur_is_b_end else rt_b
                final_old_zero = 1 if n_steps == 1 else 0
                pending_damp: tuple[Any, ...] | None = (
                    (dc_f, final_old_zero, inv_theta_sum, rt_cur, rt_prev) if defer_final_damp else None
                )
                state = _base.CudaAcousticState(
                    ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rtheta_pp=rt_cur,
                    rtheta_pp_old=rt_prev, ru_avg=ru_avg, ww_avg=ww_avg,
                )
                return state, pending_damp

    # ---- Path B: eager fused (single-card n_steps==1 / fallback / outer-capture) OR multi-card with segment graphs ----
    k_ru1 = _get_kernel("acoustic_ru_step1_fast_v841", kernel_cache)
    k_damp_ru = _get_kernel("acoustic_damp_and_ru_fast_v841", kernel_cache)
    k_final_damp = _get_kernel("acoustic_final_damp_fast_v841", kernel_cache)
    if use_fused_col:
        k_col_fused = _get_kernel("acoustic_column_fused_smem_v841", kernel_cache)
        k_rs_ts = k_col = rsts = None
    else:
        k_col_fused = None
        k_rs_ts = _get_kernel("acoustic_rs_ts_fast_v841", kernel_cache)
        k_col = None if use_l59_split else _get_kernel("acoustic_column_solve_smem_v841", kernel_cache)
        rsts = cp.empty((nlev, ncells, 2), dtype=cp.float32)
    k_col_l59_s1 = k_col_l59_sn = None
    l59_smem_bytes = L59_K_SPLIT * block_col * 4
    if use_l59_split:
        suffix = "avg" if write_avg else "noavg"
        k_col_l59_s1 = _get_l59_kernel(f"acoustic_column_solve_l59_s1_{suffix}", kernel_cache)
        k_col_l59_sn = _get_l59_kernel(f"acoustic_column_solve_l59_sn_{suffix}", kernel_cache)

    edge_part = (
        _get_verified_edge_partition(halo_exchange, mesh, nedges)
        if halo_exchange is not None and n_steps > 1
        else None
    )
    k_damp_ru_idx = (
        _get_kernel("acoustic_damp_and_ru_indexed_fast_v841", kernel_cache)
        if edge_part is not None
        else None
    )

    # Multi-card segment graphs (pure compute between eager halo exchanges; never wraps round_acoustic!)
    mc_graph_ok = (halo_exchange is not None and use_graph and n_steps >= 2)
    mc_ring = None
    mc_dev = 0
    mc_stream = None
    k_ru1_i = k_damp_i = k_damp_idx_i = k_col_i = None
    if mc_graph_ok:
        mc_dev = int(cp.cuda.Device().id)
        mc_stream = cp.cuda.get_current_stream()
        mc_ring = _get_arg_ring(cp, mc_dev, int(mc_stream.ptr))
        k_ru1_i = _get_kernel("acoustic_ru_step1_indirect_v841", kernel_cache)
        k_damp_i = _get_kernel("acoustic_damp_and_ru_indirect_v841", kernel_cache)
        k_col_i = _get_kernel("acoustic_column_fused_indirect_v841", kernel_cache)
        if edge_part is not None:
            k_damp_idx_i = _get_kernel("acoustic_damp_and_ru_indexed_indirect_v841", kernel_cache)

    # Ping-pong pointers: rt_cur holds latest rtheta_pp, rt_prev holds previous substep's rtheta_pp.
    rt_cur = rt_a
    rt_prev = rt_b
    rt_cur_is_b = 0
    interior_done = False

    for step in range(1, n_steps + 1):
        did_segment_graph = False
        if mc_graph_ok and mc_ring is not None and mc_stream is not None:
            assert k_ru1_i is not None and k_damp_i is not None and k_col_i is not None
            if step == 1:
                gkey_s1 = (
                    mc_ring.owner_key, int(mc_ring.d_args.data.ptr), "mc_step1", id(cache_obj), MODULE_KEY,
                    nlev, ncells, nedges, write_avg, block_col,
                )

                def _emit_mc_s1() -> None:
                    _launch_1d(k_ru1_i, nlev * nedges, (np.int32(nlev * nedges), np.int32(write_avg), mc_ring.d_args))
                    k_col_i(
                        (grid_col,), (block_col,),
                        (
                            np.int32(nlev), np.int32(ncells), np.int32(nedges),
                            np.int32(1), np.int32(write_avg), np.int32(0), np.int32(0), mc_ring.d_args,
                        ),
                        shared_mem=smem_bytes,
                    )

                g_s1 = _get_or_capture_graph(cp, gkey_s1, mc_ring, _emit_mc_s1)
                if g_s1 is not None:
                    with mc_ring.lock:
                        if not mc_ring.retired:
                            slot, h_mem, ev = mc_ring.next_host_slot()
                            _fill_graph_args(
                                h_mem,
                                mesh=mesh, edges_sm=edges_sm, signs_sm=signs_sm, context=context,
                                forcing=forcing, coefficients=coefficients,
                                pgrad_terr=pgrad_terr, inv_theta_sum=inv_theta_sum,
                                fzm=fzm, fzp=fzp, rdzw=rdzw,
                                spec_cell_arr=spec_cell_arr, edge_ids_arr=dummy_i32,
                                ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rt_a=rt_a, rt_b=rt_b,
                                ru_avg=ru_avg, ww_avg=ww_avg,
                                dts=dts, damp_coeff=damp_coeff, k_dss_min=k_dss_min,
                                has_spec_cell=has_spec_cell, n_cells_solve=eff_cells_solve,
                            )
                            mc_ring.upload(slot, h_mem, ev, mc_stream)
                            g_s1.launch(stream=mc_stream)
                            _graph_launched("acoustic")
                            mc_ring.record_replay_done(mc_stream)
                            did_segment_graph = True
            else:
                old_is_zero = 1 if step == 2 else 0
                if interior_done:
                    assert edge_part is not None and k_damp_idx_i is not None
                    _int_ids, bnd_ids = edge_part
                    n_bnd = int(bnd_ids.size)
                    if n_bnd > 0:
                        gkey_bnd = (
                            mc_ring.owner_key, int(mc_ring.d_args.data.ptr), "mc_bnd_col", id(cache_obj), MODULE_KEY,
                            nlev, ncells, nedges, n_bnd, write_avg, lpt_e, block_col,
                        )

                        def _emit_mc_bnd(_n_bnd=n_bnd) -> None:
                            _launch_1d(
                                k_damp_idx_i, _n_bnd * nchunks_e,
                                (
                                    np.int32(nlev), np.int32(nedges), np.int32(ncells),
                                    np.int32(write_avg), mc_ring.d_args, np.int32(lpt_e),
                                ),
                            )
                            k_col_i(
                                (grid_col,), (block_col,),
                                (
                                    np.int32(nlev), np.int32(ncells), np.int32(nedges),
                                    np.int32(2), np.int32(write_avg), np.int32(0), np.int32(1), mc_ring.d_args,
                                ),
                                shared_mem=smem_bytes,
                            )

                        g_bnd = _get_or_capture_graph(cp, gkey_bnd, mc_ring, _emit_mc_bnd)
                        if g_bnd is not None:
                            with mc_ring.lock:
                                if not mc_ring.retired:
                                    slot, h_mem, ev = mc_ring.next_host_slot()
                                    _fill_graph_args(
                                        h_mem,
                                        mesh=mesh, edges_sm=edges_sm, signs_sm=signs_sm, context=context,
                                        forcing=forcing, coefficients=coefficients,
                                        pgrad_terr=pgrad_terr, inv_theta_sum=inv_theta_sum,
                                        fzm=fzm, fzp=fzp, rdzw=rdzw,
                                        spec_cell_arr=spec_cell_arr, edge_ids_arr=bnd_ids,
                                        ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rt_a=rt_a, rt_b=rt_b,
                                        ru_avg=ru_avg, ww_avg=ww_avg,
                                        dts=dts, damp_coeff=damp_coeff, k_dss_min=k_dss_min,
                                        has_spec_cell=has_spec_cell, n_cells_solve=eff_cells_solve,
                                        n_sel=n_bnd, old_is_zero=old_is_zero, rt_cur_is_b=rt_cur_is_b,
                                    )
                                    mc_ring.upload(slot, h_mem, ev, mc_stream)
                                    g_bnd.launch(stream=mc_stream)
                                    _graph_launched("acoustic")
                                    mc_ring.record_replay_done(mc_stream)
                                    did_segment_graph = True
                            if did_segment_graph:
                                interior_done = False
                                rt_cur, rt_prev = rt_prev, rt_cur
                                rt_cur_is_b = 1 - rt_cur_is_b
                else:
                    gkey_fc = (
                        mc_ring.owner_key, int(mc_ring.d_args.data.ptr), "mc_full_col", id(cache_obj), MODULE_KEY,
                        nlev, ncells, nedges, write_avg, lpt_e, block_col,
                    )

                    def _emit_mc_fc() -> None:
                        _launch_1d(
                            k_damp_i, nedges * nchunks_e,
                            (
                                np.int32(nlev), np.int32(nedges), np.int32(ncells),
                                np.int32(0), np.int32(write_avg), np.int32(0),
                                np.int32(1), mc_ring.d_args, np.int32(lpt_e),
                            ),
                        )
                        k_col_i(
                            (grid_col,), (block_col,),
                            (
                                np.int32(nlev), np.int32(ncells), np.int32(nedges),
                                np.int32(2), np.int32(write_avg), np.int32(0), np.int32(1), mc_ring.d_args,
                            ),
                            shared_mem=smem_bytes,
                        )

                    g_fc = _get_or_capture_graph(cp, gkey_fc, mc_ring, _emit_mc_fc)
                    if g_fc is not None:
                        with mc_ring.lock:
                            if not mc_ring.retired:
                                slot, h_mem, ev = mc_ring.next_host_slot()
                                _fill_graph_args(
                                    h_mem,
                                    mesh=mesh, edges_sm=edges_sm, signs_sm=signs_sm, context=context,
                                    forcing=forcing, coefficients=coefficients,
                                    pgrad_terr=pgrad_terr, inv_theta_sum=inv_theta_sum,
                                    fzm=fzm, fzp=fzp, rdzw=rdzw,
                                    spec_cell_arr=spec_cell_arr, edge_ids_arr=dummy_i32,
                                    ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rt_a=rt_a, rt_b=rt_b,
                                    ru_avg=ru_avg, ww_avg=ww_avg,
                                    dts=dts, damp_coeff=damp_coeff, k_dss_min=k_dss_min,
                                    has_spec_cell=has_spec_cell, n_cells_solve=eff_cells_solve,
                                    old_is_zero=old_is_zero, rt_cur_is_b=rt_cur_is_b,
                                )
                                mc_ring.upload(slot, h_mem, ev, mc_stream)
                                g_fc.launch(stream=mc_stream)
                                _graph_launched("acoustic")
                                mc_ring.record_replay_done(mc_stream)
                                did_segment_graph = True
                        if did_segment_graph:
                            rt_cur, rt_prev = rt_prev, rt_cur
                            rt_cur_is_b = 1 - rt_cur_is_b

        if not did_segment_graph:
            if step == 1:
                _launch_1d(k_ru1, nlev * nedges, (np.int32(nlev * nedges), dts_f, np.int32(write_avg), forcing.tend_ru, ru_p, ru_avg))
                rt_in = rt_prev
                rt_out = rt_cur
            else:
                old_is_zero = 1 if step == 2 else 0
                if interior_done:
                    assert edge_part is not None and k_damp_ru_idx is not None
                    _int_ids, bnd_ids = edge_part
                    n_bnd = int(bnd_ids.size)
                    if n_bnd > 0:
                        _launch_1d(
                            k_damp_ru_idx, n_bnd * nchunks_e,
                            (
                                np.int32(nlev), np.int32(nedges), np.int32(ncells),
                                np.int32(n_bnd), bnd_ids,
                                dts_f, dc_f, np.int32(old_is_zero), np.int32(write_avg),
                                mesh.cells_on_edge, pgrad_terr, inv_theta_sum, forcing.tend_ru,
                                rho_pp, rt_cur, rt_prev, ru_p, ru_avg, np.int32(lpt_e),
                            ),
                        )
                    interior_done = False
                else:
                    _launch_1d(
                        k_damp_ru, nedges * nchunks_e,
                        (
                            np.int32(nlev), np.int32(nedges), np.int32(ncells), dts_f, dc_f,
                            np.int32(old_is_zero), np.int32(write_avg),
                            mesh.cells_on_edge, pgrad_terr, inv_theta_sum, forcing.tend_ru,
                            rho_pp, rt_cur, rt_prev, ru_p, ru_avg, np.int32(lpt_e),
                        ),
                    )
                rt_in = rt_cur
                rt_out = rt_prev

            if use_fused_col:
                assert k_col_fused is not None
                k_col_fused(
                    (grid_col,), (block_col,),
                    (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges),
                        np.int32(step), np.int32(write_avg), np.int32(k_dss_min), dts_f,
                        mesh.n_edges_on_cell, edges_sm, mesh.cells_on_edge, signs_sm,
                        mesh.dv_edge, context.inv_area_cell, forcing.theta_m,
                        forcing.zz, forcing.rho_zz, fzm, fzp, rdzw, forcing.dss,
                        forcing.w, forcing.rw, forcing.rw_save, forcing.tend_rw,
                        coefficients.cofwr, coefficients.cofwz, coefficients.coftz,
                        coefficients.cofwt, coefficients.cofrz,
                        coefficients.a_tri, coefficients.alpha_tri, coefficients.gamma_tri,
                        context.etp, context.etm, context.ewp, context.ewm,
                        ru_p, rt_in, np.int32(has_spec_cell), np.int32(eff_cells_solve),
                        spec_cell_arr, forcing.tend_rho, forcing.tend_rt,
                        rw_p, rho_pp, rt_out, ww_avg,
                    ),
                    shared_mem=smem_bytes,
                )
            else:
                assert k_rs_ts is not None and rsts is not None
                assert (k_col is not None) or (k_col_l59_s1 is not None and k_col_l59_sn is not None)
                _launch_1d(
                    k_rs_ts, ncells * nchunks_c,
                    (
                        np.int32(nlev), np.int32(ncells), np.int32(nedges),
                        np.int32(step), dts_f,
                        mesh.n_edges_on_cell, edges_sm, mesh.cells_on_edge, signs_sm,
                        mesh.dv_edge, context.inv_area_cell, forcing.theta_m,
                        rdzw, coefficients.cofrz, coefficients.coftz, context.ewm,
                        ru_p, rw_p, rho_pp, rt_in, forcing.tend_rho, forcing.tend_rt,
                        np.int32(has_spec_cell), spec_cell_arr,
                        rsts, np.int32(lpt_c),
                    ),
                )
                if use_l59_split:
                    (k_col_l59_s1 if step == 1 else k_col_l59_sn)(
                        (grid_col,), (block_col,),
                        (
                            np.int32(ncells), np.int32(k_dss_min), dts_f,
                            forcing.zz, forcing.rho_zz, fzm, fzp, rdzw, forcing.dss,
                            forcing.w, forcing.rw, forcing.rw_save, forcing.tend_rw,
                            rsts,
                            coefficients.cofwr, coefficients.cofwz, coefficients.coftz,
                            coefficients.cofwt, coefficients.cofrz,
                            coefficients.a_tri, coefficients.alpha_tri, coefficients.gamma_tri,
                            context.etp, context.etm, context.ewp, context.ewm,
                            rt_in, np.int32(has_spec_cell), np.int32(eff_cells_solve),
                            spec_cell_arr, forcing.tend_rho, forcing.tend_rt,
                            rw_p, rho_pp, rt_out, ww_avg,
                        ),
                        shared_mem=l59_smem_bytes,
                    )
                else:
                    assert k_col is not None and rsts is not None
                    k_col(
                        (grid_col,), (block_col,),
                        (
                            np.int32(nlev), np.int32(ncells), np.int32(step),
                            np.int32(write_avg), np.int32(k_dss_min), dts_f,
                            forcing.zz, forcing.rho_zz, fzm, fzp, rdzw, forcing.dss,
                            forcing.w, forcing.rw, forcing.rw_save, forcing.tend_rw,
                            rsts,
                            coefficients.cofwr, coefficients.cofwz, coefficients.coftz,
                            coefficients.cofwt, coefficients.cofrz,
                            coefficients.a_tri, coefficients.alpha_tri, coefficients.gamma_tri,
                            context.etp, context.etm, context.ewp, context.ewm,
                            rt_in, np.int32(has_spec_cell), np.int32(eff_cells_solve),
                            spec_cell_arr, forcing.tend_rho, forcing.tend_rt,
                            rw_p, rho_pp, rt_out, ww_avg,
                        ),
                        shared_mem=smem_bytes,
                    )
            if step >= 2:
                rt_cur, rt_prev = rt_out, rt_in
                rt_cur_is_b = 1 - rt_cur_is_b

        if halo_exchange is not None:
            ac_view = _AcousticExchangeView(rho_pp, rt_cur, ru_p)
            if step < n_steps and edge_part is not None:
                assert k_damp_ru_idx is not None
                int_ids, _bnd_ids = edge_part
                n_int = int(int_ids.size)
                next_old_zero = 1 if step == 1 else 0
                called = [0]

                def _interior_work(
                    _k=k_damp_ru_idx,
                    _n_int=n_int,
                    _int_ids=int_ids,
                    _old0=next_old_zero,
                    _rt_cur=rt_cur,
                    _rt_prev=rt_prev,
                    _called=called,
                ) -> None:
                    _called[0] += 1
                    if _n_int > 0:
                        _launch_1d(
                            _k, _n_int * nchunks_e,
                            (
                                np.int32(nlev), np.int32(nedges), np.int32(ncells),
                                np.int32(_n_int), _int_ids,
                                dts_f, dc_f, np.int32(_old0), np.int32(write_avg),
                                mesh.cells_on_edge, pgrad_terr, inv_theta_sum, forcing.tend_ru,
                                rho_pp, _rt_cur, _rt_prev, ru_p, ru_avg, np.int32(lpt_e),
                            ),
                        )

                halo_exchange.round_acoustic(ac_view, interior_work=_interior_work)
                if called[0] != 1:
                    raise RuntimeError(
                        f"round_acoustic interior_work invoked {called[0]} times (expected 1)"
                    )
                interior_done = True
            else:
                halo_exchange.round_acoustic(ac_view)

    final_old_zero = 1 if n_steps == 1 else 0
    if defer_final_damp:
        pending_damp = (dc_f, final_old_zero, inv_theta_sum, rt_cur, rt_prev)
    else:
        _launch_1d(
            k_final_damp, nedges * nchunks_e,
            (
                np.int32(nlev), np.int32(nedges), np.int32(ncells), dc_f, np.int32(final_old_zero),
                mesh.cells_on_edge, inv_theta_sum, rt_cur, rt_prev, ru_p, np.int32(lpt_e),
            ),
        )
        pending_damp = None

    state = _base.CudaAcousticState(
        ru_p=ru_p, rw_p=rw_p, rho_pp=rho_pp, rtheta_pp=rt_cur,
        rtheta_pp_old=rt_prev, ru_avg=ru_avg, ww_avg=ww_avg,
    )
    return state, pending_damp

FUSED_COL_MODULE_KEY = "hexcore.cuda_acoustic_fast_v841.v6"

COEFFS_FAST_MODULE_KEY = "hexcore.cuda_acoustic_fast_v841.coeffs.v1"

_FAST_ACOUSTIC_COEFFS_SOURCE = CUDA_FTZ_HELPERS + r"""
#define C2(k,c,nc) ((k)*(nc) + (c))

/* Single-pass fused acoustic_coefficients_fast_v841 (0-ULP identical to acoustic_coefficients_v841!):
   Eliminates 9x redundant zeroing loop, eliminates b_tri & c_tri HBM allocation/writes (-84 MB/step),
   and eliminates all 4x inter-loop global re-reads using a 3-level sliding register window! */
extern "C" __global__ void acoustic_coefficients_fast_v841(
    const int nlev, const int ncells, const int n_cells_solve, const float dts,
    const float gravity, const float rgas, const float cp,
    const float * __restrict__ zz,
    const float * __restrict__ cqw,
    const float * __restrict__ exner,
    const float * __restrict__ theta,
    const float * __restrict__ rho_base,
    const float * __restrict__ rtheta_base,
    const float * __restrict__ exner_base,
    const float * __restrict__ rtheta_p,
    const float * __restrict__ qtot,
    const float * __restrict__ rdzw,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzu,
    const float * __restrict__ etp,
    const float * __restrict__ ewp,
    const float * __restrict__ cofrz,
    float * __restrict__ cofwr,
    float * __restrict__ cofwz,
    float * __restrict__ coftz,
    float * __restrict__ cofwt,
    float * __restrict__ a_tri,
    float * __restrict__ alpha_tri,
    float * __restrict__ gamma_tri,
    int * __restrict__ singular)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    if (cell >= n_cells_solve) {
        coftz[C2(nlev, cell, ncells)] = 0.0f;
        for (int k = 0; k < nlev; ++k) {
            const int i = C2(k, cell, ncells);
            cofwr[i] = 0.0f; cofwz[i] = 0.0f; coftz[i] = 0.0f; cofwt[i] = 0.0f;
            a_tri[i] = 0.0f; alpha_tri[i] = 0.0f; gamma_tri[i] = 0.0f;
        }
        return;
    }

    const float one = 1.0f;
    const float half = 0.5f;
    const float rcv = mpas_div(rgas, mpas_sub(cp, rgas));
    const float csquared = mpas_mul(cp, rcv);
    const float dts2 = mpas_mul(dts, dts);
    const float half_rcv_g = mpas_mul(mpas_mul(half, rcv), gravity);
    const float half_g = mpas_mul(half, gravity);

    // k = 0
    const int i0 = C2(0, cell, ncells);
    const float zz_0 = zz[i0];
    const float exner_0 = exner[i0];
    const float theta_0 = theta[i0];
    float cofwt_m = mpas_mul(mpas_mul(half_rcv_g, zz_0), rho_base[i0]);
    cofwt_m = mpas_div(cofwt_m, mpas_add(one, qtot[i0]));
    cofwt_m = mpas_mul(cofwt_m, exner_0);
    cofwt_m = mpas_div(cofwt_m, mpas_mul(mpas_add(rtheta_base[i0], rtheta_p[i0]), exner_base[i0]));

    cofwr[i0] = 0.0f;
    cofwz[i0] = 0.0f;
    coftz[i0] = 0.0f;
    cofwt[i0] = cofwt_m;
    a_tri[i0] = 0.0f;
    alpha_tri[i0] = 0.0f;
    gamma_tri[i0] = 0.0f;
    coftz[C2(nlev, cell, ncells)] = 0.0f;

    if (nlev < 2) return;

    float zz_m = zz_0;
    float exner_m = exner_0;
    float theta_m = theta_0;
    float coftz_m = 0.0f;
    float gamma_prev = 0.0f;

    float theta_c = theta[C2(1, cell, ncells)];
    float coftz_c = mpas_add(mpas_mul(fzm[1], theta_c), mpas_mul(fzp[1], theta_m));

    for (int k = 1; k < nlev; ++k) {
        const int i = C2(k, cell, ncells);
        const float zz_c = zz[i];
        const float exner_c = exner[i];
        const float fzm_k = fzm[k];
        const float fzp_k = fzp[k];

        float cofwt_c = mpas_mul(mpas_mul(half_rcv_g, zz_c), rho_base[i]);
        cofwt_c = mpas_div(cofwt_c, mpas_add(one, qtot[i]));
        cofwt_c = mpas_mul(cofwt_c, exner_c);
        cofwt_c = mpas_div(cofwt_c, mpas_mul(mpas_add(rtheta_base[i], rtheta_p[i]), exner_base[i]));

        const float interp_zz = mpas_add(mpas_mul(fzm_k, zz_c), mpas_mul(fzp_k, zz_m));
        const float cofwr_c = mpas_mul(half_g, interp_zz);
        float cofwz_c = mpas_mul(csquared, interp_zz);
        cofwz_c = mpas_mul(cofwz_c, rdzu[k]);
        cofwz_c = mpas_mul(cofwz_c, cqw[i]);
        cofwz_c = mpas_mul(cofwz_c, mpas_add(mpas_mul(fzm_k, exner_c), mpas_mul(fzp_k, exner_m)));

        cofwr[i] = cofwr_c;
        cofwz[i] = cofwz_c;
        coftz[i] = coftz_c;
        cofwt[i] = cofwt_c;

        float theta_next = 0.0f;
        float coftz_p = 0.0f;
        if (k + 1 < nlev) {
            theta_next = theta[C2(k + 1, cell, ncells)];
            coftz_p = mpas_add(mpas_mul(fzm[k + 1], theta_next), mpas_mul(fzp[k + 1], theta_c));
        }

        const float etp_m = etp[k - 1], etp_c = etp[k];
        const float rdzw_m = rdzw[k - 1], rdzw_c = rdzw[k];
        const float cofrz_m = cofrz[k - 1], cofrz_c = cofrz[k];

        float avalue = mpas_sub(0.0f, mpas_mul(mpas_mul(mpas_mul(cofwz_c, coftz_m), rdzw_m), zz_m));
        avalue = mpas_add(avalue, mpas_mul(cofwr_c, cofrz_m));
        avalue = mpas_sub(avalue, mpas_mul(mpas_mul(cofwt_m, coftz_m), rdzw_m));
        avalue = mpas_mul(avalue, etp_m);
        const float a_c = mpas_mul(avalue, ewp[k - 1]);

        const float upper_metric = mpas_mul(mpas_mul(etp_c, rdzw_c), zz_c);
        const float lower_metric = mpas_mul(mpas_mul(etp_m, rdzw_m), zz_m);
        float bvalue = mpas_mul(mpas_mul(cofwz_c, coftz_c), mpas_add(upper_metric, lower_metric));
        const float upper_heat = mpas_mul(mpas_mul(etp_c, cofwt_c), rdzw_c);
        const float lower_heat = mpas_mul(mpas_mul(etp_m, cofwt_m), rdzw_m);
        bvalue = mpas_sub(bvalue, mpas_mul(coftz_c, mpas_sub(upper_heat, lower_heat)));
        const float upper_mass = mpas_mul(etp_c, cofrz_c);
        const float lower_mass = mpas_mul(etp_m, cofrz_m);
        bvalue = mpas_add(bvalue, mpas_mul(cofwr_c, mpas_sub(upper_mass, lower_mass)));
        const float b_c = mpas_mul(bvalue, ewp[k]);

        float c_c = 0.0f;
        if (k + 1 < nlev) {
            float cvalue = mpas_sub(0.0f, mpas_mul(mpas_mul(mpas_mul(cofwz_c, coftz_p), rdzw_c), zz_c));
            cvalue = mpas_sub(cvalue, mpas_mul(cofwr_c, cofrz_c));
            cvalue = mpas_add(cvalue, mpas_mul(mpas_mul(cofwt_c, coftz_p), rdzw_c));
            cvalue = mpas_mul(cvalue, etp_c);
            c_c = mpas_mul(cvalue, ewp[k + 1]);
        }

        const float denominator = mpas_add(one, mpas_mul(dts2, mpas_sub(b_c, mpas_mul(a_c, gamma_prev))));
        if (!(isfinite(denominator) && denominator != 0.0f))
            atomicExch(singular, 1);
        const float alpha_c = mpas_div(one, denominator);
        const float gamma_c = mpas_mul(mpas_mul(dts2, c_c), alpha_c);

        a_tri[i] = a_c;
        alpha_tri[i] = alpha_c;
        gamma_tri[i] = gamma_c;

        zz_m = zz_c;
        exner_m = exner_c;
        theta_m = theta_c;
        theta_c = theta_next;
        cofwt_m = cofwt_c;
        coftz_m = coftz_c;
        coftz_c = coftz_p;
        gamma_prev = gamma_c;
    }
}
"""


def _get_coeffs_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), COEFFS_FAST_MODULE_KEY, name)
    k = _FAST_AC_KERNELS.get(key)
    if k is None:
        k = cache.raw_kernel(name, _FAST_ACOUSTIC_COEFFS_SOURCE, module_key=COEFFS_FAST_MODULE_KEY)
        _FAST_AC_KERNELS[key] = k
    return k


# The 59-level split column solve (fast mode, unfused acoustic path, nlev == 59 only). The same arithmetic as
# acoustic_column_solve_smem_v841, in the same order, with the level count fixed at compile time: levels 0..41 of
# the forward sweep live in shared memory and levels 42..58 in registers (42 x 64 x 4 B of shared memory per block
# instead of 60 x 64 x 4 B), step 1 and the stage-3 average are template arguments, and the stage-3 w average is
# written in one pass during the back substitution ((ww_in + ewm*rw_old) + ewp*rw_new, the generic kernel's order).
L59_NLEV = 59
L59_K_SPLIT = 42
L59_SPLIT_MODULE_KEY = "hexcore.cuda_acoustic_fast_v841.l59_split.v2"

_FAST_ACOUSTIC_L59_SPLIT_SOURCE = CUDA_FTZ_HELPERS + r"""
#define C2(k,c,nc) ((k)*(nc) + (c))

template<bool STEP1, bool WRITE_AVG>
__device__ __forceinline__ void acoustic_column_solve_l59_impl(
    const int ncells, const int k_dss_min, const float dts,
    const float * __restrict__ zz,
    const float * __restrict__ rho_zz,
    const float * __restrict__ fzm,
    const float * __restrict__ fzp,
    const float * __restrict__ rdzw,
    const float * __restrict__ dss,
    const float * __restrict__ w,
    const float * __restrict__ rw,
    const float * __restrict__ rw_save,
    const float * __restrict__ tend_rw,
    const float2 * __restrict__ rsts,
    const float * __restrict__ cofwr,
    const float * __restrict__ cofwz,
    const float * __restrict__ coftz,
    const float * __restrict__ cofwt,
    const float * __restrict__ cofrz,
    const float * __restrict__ a_tri,
    const float * __restrict__ alpha_tri,
    const float * __restrict__ gamma_tri,
    const float * __restrict__ etp,
    const float * __restrict__ etm,
    const float * __restrict__ ewp,
    const float * __restrict__ ewm,
    const float * __restrict__ rtheta_pp_in,
    const int has_spec_cell,
    const int n_cells_solve,
    const float * __restrict__ spec_zone_mask_cell,
    const float * __restrict__ tend_rho,
    const float * __restrict__ tend_rt,
    float * __restrict__ rw_p,
    float * __restrict__ rho_pp,
    float * __restrict__ rtheta_pp_out,
    float * __restrict__ ww_avg)
{
    constexpr int NLEV = 59;
    constexpr int K_SPLIT = 42;
    extern __shared__ float s_rwp[];
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int cell = blockIdx.x * bdim + tid;
    if (cell >= ncells) return;

    const float dts2 = mpas_mul(dts, dts);
    if (cell >= n_cells_solve) {
        if (STEP1) {
            rw_p[C2(NLEV, cell, ncells)] = 0.0f;
            if (WRITE_AVG) ww_avg[C2(NLEV, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < NLEV; ++k) {
            const int i = C2(k, cell, ncells);
            rho_pp[i] = 0.0f;
            rtheta_pp_out[i] = 0.0f;
            rw_p[i] = 0.0f;
            if (WRITE_AVG) ww_avg[i] = 0.0f;
        }
        return;
    }
    if (has_spec_cell && spec_zone_mask_cell[cell] != 0.0f) {
        if (STEP1) {
            rw_p[C2(NLEV, cell, ncells)] = 0.0f;
            if (WRITE_AVG) ww_avg[C2(NLEV, cell, ncells)] = 0.0f;
        }
        for (int k = 0; k < NLEV; ++k) {
            const int i = C2(k, cell, ncells);
            const float rp0 = STEP1 ? 0.0f : rho_pp[i];
            const float rt0 = STEP1 ? 0.0f : rtheta_pp_in[i];
            const float rw0 = STEP1 ? 0.0f : rw_p[i];
            rho_pp[i] = mpas_add(rp0, mpas_mul(dts, tend_rho[i]));
            rtheta_pp_out[i] = mpas_add(rt0, mpas_mul(dts, tend_rt[i]));
            const float rw_new = mpas_add(rw0, mpas_mul(dts, tend_rw[i]));
            rw_p[i] = rw_new;
            if (WRITE_AVG) {
                const float ww0 = STEP1 ? 0.0f : ww_avg[i];
                ww_avg[i] = mpas_add(ww0, mpas_mul(ewp[k], rw_new));
            }
        }
        return;
    }
    if (STEP1) {
        rw_p[C2(NLEV, cell, ncells)] = 0.0f;
        if (WRITE_AVG) {
            ww_avg[C2(0, cell, ncells)] = 0.0f;
            ww_avg[C2(NLEV, cell, ncells)] = 0.0f;
        }
    }

    float rwp_prev = STEP1 ? 0.0f : rw_p[C2(0, cell, ncells)];
    s_rwp[tid] = rwp_prev;

    const float2 rsts0 = rsts[C2(0, cell, ncells)];
    float rs_prev = rsts0.x;
    float ts_prev = rsts0.y;
    float rp_prev = STEP1 ? 0.0f : rho_pp[C2(0, cell, ncells)];
    float rt_prev = STEP1 ? 0.0f : rtheta_pp_in[C2(0, cell, ncells)];
    float zz_prev = zz[C2(0, cell, ncells)];
    float cofwt_prev = cofwt[C2(0, cell, ncells)];

    float rwp_hi[NLEV - K_SPLIT];

    // Forward sweep. The step-1 operands are the generic kernel's zeros, kept in its expression order, so the
    // words match acoustic_column_solve_smem_v841 exactly.
#define L59_FORWARD_BODY(STORE)                                                                       \
        const int i = C2(k, cell, ncells);                                                            \
        const float cur_rw = STEP1 ? 0.0f : rw_p[i];                                                  \
        const float2 rsts_k = rsts[i];                                                                \
        const float rs_k = rsts_k.x;                                                                  \
        const float ts_k = rsts_k.y;                                                                  \
        const float rp_k = STEP1 ? 0.0f : rho_pp[i];                                                  \
        const float rt_k = STEP1 ? 0.0f : rtheta_pp_in[i];                                            \
        const float zz_k = zz[i];                                                                     \
        const float cofwt_k = cofwt[i];                                                               \
        const float etp_k = etp[k], etp_m = etp[k - 1];                                               \
        const float etm_k = etm[k], etm_m = etm[k - 1];                                               \
        const float theta_imp = mpas_sub(                                                             \
            mpas_mul(mpas_mul(etp_k, zz_k), ts_k),                                                    \
            mpas_mul(mpas_mul(etp_m, zz_prev), ts_prev));                                             \
        const float theta_exp = mpas_sub(                                                             \
            mpas_mul(mpas_mul(etm_k, zz_k), rt_k),                                                    \
            mpas_mul(mpas_mul(etm_m, zz_prev), rt_prev));                                             \
        const float dens_imp = mpas_add(mpas_mul(etp_k, rs_k), mpas_mul(etp_m, rs_prev));             \
        const float dens_exp = mpas_add(mpas_mul(etm_k, rp_k), mpas_mul(etm_m, rp_prev));             \
        const float heat_up = mpas_add(mpas_mul(etp_k, ts_k), mpas_mul(etm_k, rt_k));                 \
        const float heat_lo = mpas_add(mpas_mul(etp_m, ts_prev), mpas_mul(etm_m, rt_prev));           \
        float inner = mpas_sub(tend_rw[i], mpas_mul(cofwz[i], mpas_add(theta_imp, theta_exp)));       \
        inner = mpas_sub(inner, mpas_mul(cofwr[i], mpas_add(dens_imp, dens_exp)));                    \
        inner = mpas_add(inner, mpas_mul(cofwt_k, heat_up));                                          \
        inner = mpas_add(inner, mpas_mul(cofwt_prev, heat_lo));                                       \
        const float rhs = mpas_add(cur_rw, mpas_mul(dts, inner));                                     \
        const float fwd = mpas_mul(mpas_sub(rhs, mpas_mul(mpas_mul(dts2, a_tri[i]), rwp_prev)), alpha_tri[i]); \
        STORE;                                                                                        \
        rwp_prev = fwd;                                                                               \
        rs_prev = rs_k; ts_prev = ts_k;                                                               \
        rp_prev = rp_k; rt_prev = rt_k;                                                               \
        zz_prev = zz_k; cofwt_prev = cofwt_k;

    for (int k = 1; k < K_SPLIT; ++k) {
        L59_FORWARD_BODY(s_rwp[k * bdim + tid] = fwd)
    }
    #pragma unroll
    for (int k = K_SPLIT; k < NLEV; ++k) {
        L59_FORWARD_BODY(rwp_hi[k - K_SPLIT] = fwd)
    }
#undef L59_FORWARD_BODY

    float rwp_undamp_above = STEP1 ? 0.0f : rw_p[C2(NLEV, cell, ncells)];
    float rw_damp_above = rwp_undamp_above;
    float coftz_above = coftz[C2(NLEV, cell, ncells)];
    float ewp_above = ewp[NLEV];

    // Back substitution, levels 58..1 with the damping and the one-pass stage-3 average, level 0 without.
#define L59_BACK_BODY(LOAD)                                                                           \
        const int i = C2(k, cell, ncells);                                                            \
        const float rwp_undamp = mpas_sub(LOAD, mpas_mul(gamma_tri[i], rwp_undamp_above));            \
        float rw_final = rwp_undamp;                                                                  \
        if (k >= 1) {                                                                                 \
            if (k >= k_dss_min) {                                                                     \
                const float dss_k = dss[i];                                                           \
                if (dss_k != 0.0f) {                                                                  \
                    const int im = C2(k - 1, cell, ncells);                                           \
                    const float delta_saved = mpas_sub(rw_save[i], rw[i]);                            \
                    const float zz_int = mpas_add(mpas_mul(fzm[k], zz[i]), mpas_mul(fzp[k], zz[im])); \
                    const float rho_int = mpas_add(mpas_mul(fzm[k], rho_zz[i]), mpas_mul(fzp[k], rho_zz[im])); \
                    float val = mpas_add(rwp_undamp, delta_saved);                                    \
                    val = mpas_sub(val, mpas_mul(mpas_mul(mpas_mul(mpas_mul(dts, dss_k), zz_int), rho_int), w[i])); \
                    val = mpas_div(val, mpas_add(1.0f, mpas_mul(dts, dss_k)));                        \
                    rw_final = mpas_sub(val, delta_saved);                                            \
                }                                                                                     \
            }                                                                                         \
            if (WRITE_AVG) {                                                                          \
                const float cur_rw_b = STEP1 ? 0.0f : rw_p[i];                                        \
                const float ww_in = STEP1 ? 0.0f : ww_avg[i];                                         \
                ww_avg[i] = mpas_add(mpas_add(ww_in, mpas_mul(ewm[k], cur_rw_b)), mpas_mul(ewp[k], rw_final)); \
            }                                                                                         \
        }                                                                                             \
        rw_p[i] = rw_final;                                                                           \
        const float coftz_cur = coftz[i];                                                             \
        const float ewp_cur = ewp[k];                                                                 \
        const float2 rsts_i = rsts[i];                                                                \
        rho_pp[i] = mpas_sub(rsts_i.x, mpas_mul(mpas_mul(dts, cofrz[k]),                              \
            mpas_sub(mpas_mul(ewp_above, rw_damp_above), mpas_mul(ewp_cur, rw_final))));              \
        rtheta_pp_out[i] = mpas_sub(rsts_i.y, mpas_mul(mpas_mul(dts, rdzw[k]),                        \
            mpas_sub(mpas_mul(mpas_mul(ewp_above, coftz_above), rw_damp_above),                       \
                     mpas_mul(mpas_mul(ewp_cur, coftz_cur), rw_final))));                             \
        rwp_undamp_above = rwp_undamp;                                                                \
        rw_damp_above = rw_final;                                                                     \
        coftz_above = coftz_cur;                                                                      \
        ewp_above = ewp_cur;

    #pragma unroll
    for (int k = NLEV - 1; k >= K_SPLIT; --k) {
        L59_BACK_BODY(rwp_hi[k - K_SPLIT])
    }
    for (int k = K_SPLIT - 1; k >= 0; --k) {
        L59_BACK_BODY(s_rwp[k * bdim + tid])
    }
#undef L59_BACK_BODY
}

#define L59_ARGS \
    const int ncells, const int k_dss_min, const float dts, \
    const float * __restrict__ zz, const float * __restrict__ rho_zz, \
    const float * __restrict__ fzm, const float * __restrict__ fzp, \
    const float * __restrict__ rdzw, const float * __restrict__ dss, \
    const float * __restrict__ w, const float * __restrict__ rw, \
    const float * __restrict__ rw_save, const float * __restrict__ tend_rw, \
    const float2 * __restrict__ rsts, const float * __restrict__ cofwr, \
    const float * __restrict__ cofwz, const float * __restrict__ coftz, \
    const float * __restrict__ cofwt, const float * __restrict__ cofrz, \
    const float * __restrict__ a_tri, const float * __restrict__ alpha_tri, \
    const float * __restrict__ gamma_tri, const float * __restrict__ etp, \
    const float * __restrict__ etm, const float * __restrict__ ewp, \
    const float * __restrict__ ewm, const float * __restrict__ rtheta_pp_in, \
    const int has_spec_cell, const int n_cells_solve, \
    const float * __restrict__ spec_zone_mask_cell, \
    const float * __restrict__ tend_rho, const float * __restrict__ tend_rt, \
    float * __restrict__ rw_p, float * __restrict__ rho_pp, \
    float * __restrict__ rtheta_pp_out, float * __restrict__ ww_avg

#define L59_CALL \
    ncells, k_dss_min, dts, zz, rho_zz, fzm, fzp, rdzw, dss, w, rw, rw_save, tend_rw, \
    rsts, cofwr, cofwz, coftz, cofwt, cofrz, a_tri, alpha_tri, gamma_tri, etp, etm, ewp, ewm, \
    rtheta_pp_in, has_spec_cell, n_cells_solve, spec_zone_mask_cell, tend_rho, tend_rt, \
    rw_p, rho_pp, rtheta_pp_out, ww_avg

extern "C" __global__ __launch_bounds__(64, 8) void acoustic_column_solve_l59_s1_noavg(L59_ARGS) {
    acoustic_column_solve_l59_impl<true, false>(L59_CALL);
}
extern "C" __global__ __launch_bounds__(64, 8) void acoustic_column_solve_l59_s1_avg(L59_ARGS) {
    acoustic_column_solve_l59_impl<true, true>(L59_CALL);
}
extern "C" __global__ __launch_bounds__(64, 8) void acoustic_column_solve_l59_sn_noavg(L59_ARGS) {
    acoustic_column_solve_l59_impl<false, false>(L59_CALL);
}
extern "C" __global__ __launch_bounds__(64, 8) void acoustic_column_solve_l59_sn_avg(L59_ARGS) {
    acoustic_column_solve_l59_impl<false, true>(L59_CALL);
}
"""


def _get_l59_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), L59_SPLIT_MODULE_KEY, name)
    k = _FAST_AC_KERNELS.get(key)
    if k is None:
        with _COMPILE_LOCK:
            k = _FAST_AC_KERNELS.get(key)
            if k is None:
                k = cache.raw_kernel(name, _FAST_ACOUSTIC_L59_SPLIT_SOURCE, module_key=L59_SPLIT_MODULE_KEY)
                _FAST_AC_KERNELS[key] = k
    return k


def compute_vertical_implicit_coefficients_fast_v841(
    *,
    dts: float,
    context: Any,
    zz: Any,
    cqw: Any,
    exner: Any,
    theta: Any,
    rho_base: Any,
    rho_theta_base: Any,
    exner_base: Any,
    rho_theta_perturbation: Any,
    qtot: Any,
    rdzw: Any,
    fzm: Any,
    fzp: Any,
    rdzu: Any,
    gravity: float = 9.80616,
    rgas: float = 287.0,
    cp: float = 1004.5,
    n_cells_solve: int | None = None,
    validation_flag: Any | None = None,
    kernel_cache: Any | None = None,
) -> Any:
    import cupy as cp_mod
    if zz.ndim != 2:
        raise ValueError(f"zz must be 2D (nlev, ncells), got {zz.shape}")
    nlev, ncells = int(zz.shape[0]), int(zz.shape[1])
    eff_solve = ncells if n_cells_solve is None else int(n_cells_solve)
    def _req_f32(name: str, arr: Any, expected: tuple[int, ...]) -> Any:
        if tuple(arr.shape) != expected:
            raise ValueError(f"{name} shape {tuple(arr.shape)} != expected {expected}")
        if arr.dtype != cp_mod.float32 or not arr.flags.c_contiguous:
            return cp_mod.ascontiguousarray(arr, dtype=cp_mod.float32)
        return arr
    sh2 = (nlev, ncells)
    sh1 = (nlev,)
    zz_c = _req_f32("zz", zz, sh2)
    cqw_c = _req_f32("cqw", cqw, sh2)
    exner_c = _req_f32("exner", exner, sh2)
    theta_c = _req_f32("theta", theta, sh2)
    rho_base_c = _req_f32("rho_base", rho_base, sh2)
    rho_theta_base_c = _req_f32("rho_theta_base", rho_theta_base, sh2)
    exner_base_c = _req_f32("exner_base", exner_base, sh2)
    rtp_c = _req_f32("rho_theta_perturbation", rho_theta_perturbation, sh2)
    qtot_c = _req_f32("qtot", qtot, sh2)
    rdzw_c = _req_f32("rdzw", rdzw, sh1)
    fzm_c = _req_f32("fzm", fzm, sh1)
    fzp_c = _req_f32("fzp", fzp, sh1)
    rdzu_c = _req_f32("rdzu", rdzu, sh1)
    etp_c = _req_f32("context.etp", context.etp, sh1)
    ewp_c = _req_f32("context.ewp", context.ewp, (nlev + 1,))
    cofwr = cp_mod.empty(sh2, dtype=cp_mod.float32)
    cofwz = cp_mod.empty(sh2, dtype=cp_mod.float32)
    coftz = cp_mod.empty((nlev + 1, ncells), dtype=cp_mod.float32)
    cofwt = cp_mod.empty(sh2, dtype=cp_mod.float32)
    a_tri = cp_mod.empty(sh2, dtype=cp_mod.float32)
    alpha_tri = cp_mod.empty(sh2, dtype=cp_mod.float32)
    gamma_tri = cp_mod.empty(sh2, dtype=cp_mod.float32)
    own_singular = validation_flag is None
    if own_singular:
        singular = cp_mod.zeros((1,), dtype=cp_mod.int32)
    else:
        if (
            getattr(validation_flag, "dtype", None) != cp_mod.int32
            or int(getattr(validation_flag, "size", 0)) < 1
            or not bool(getattr(getattr(validation_flag, "flags", None), "c_contiguous", False))
        ):
            raise ValueError(
                f"validation_flag must be contiguous int32 with >=1 element, "
                f"got dtype={getattr(validation_flag, 'dtype', None)} shape={getattr(validation_flag, 'shape', None)}"
            )
        singular = validation_flag
    cofrz = rdzw_c
    k_fn = _get_coeffs_kernel("acoustic_coefficients_fast_v841", kernel_cache)
    threads = 128
    blocks = (ncells + threads - 1) // threads
    k_fn(
        (blocks,), (threads,),
        (
            np.int32(nlev), np.int32(ncells), np.int32(eff_solve), np.float32(dts),
            np.float32(gravity), np.float32(rgas), np.float32(cp),
            zz_c, cqw_c, exner_c, theta_c, rho_base_c, rho_theta_base_c, exner_base_c,
            rtp_c, qtot_c, rdzw_c, fzm_c, fzp_c, rdzu_c,
            etp_c, ewp_c, cofrz,
            cofwr, cofwz, coftz, cofwt, a_tri, alpha_tri, gamma_tri, singular,
        ),
    )
    if own_singular and int(singular[0]) != 0:
        raise FloatingPointError("acoustic_coefficients_fast_v841: singular or non-finite vertical implicit denominator")
    return _base.CudaVerticalImplicitCoefficients(
        cofwr=cofwr, cofwz=cofwz, coftz=coftz, cofwt=cofwt, cofrz=cofrz,
        a_tri=a_tri, b_tri=None, c_tri=None, alpha_tri=alpha_tri, gamma_tri=gamma_tri,
    )


def pack_modules() -> list[tuple[str, str]]:
    """(module key, source) of every module a fast run asks the kernel cache for (cuda_dycore_fast_v841.pack_modules)."""
    return [(MODULE_KEY, _FAST_ACOUSTIC_SOURCE), (COEFFS_FAST_MODULE_KEY, _FAST_ACOUSTIC_COEFFS_SOURCE),
            (L59_SPLIT_MODULE_KEY, _FAST_ACOUSTIC_L59_SPLIT_SOURCE)]
