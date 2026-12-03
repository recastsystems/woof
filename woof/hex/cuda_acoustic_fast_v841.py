"""Opt-in high-occupancy fused acoustic solver + precomputed edge pack (v4).

Activated ONLY under ``WOOF_HEX_FAST_DYCORE=1`` (default OFF).
V4 wins over v3:
- ``write_avg = (stage == 3)``: skips all ``ru_avg`` and ``ww_avg`` HBM traffic on
  RK stages 1 & 2 (37.5% of acoustic substeps never read averaged fluxes!).
- Zero-copy double-buffered ``rtheta_pp`` ping-pong (eliminates 864 MB/step of
  ``rtheta_pp_old`` copies + skips ``rtheta_pp_old`` read on substep 2 via ``old_is_zero``).
- Paired ``float2 rsts`` (single 64-bit STG/LDG between ``rs_ts`` and ``column_solve``).
- Cached ``k_dss_min`` skips even reading ``dss[i]`` below the damping layer (76% of levels).
- Optional ``defer_final_damp=True`` hands final 3D divergence damping directly to
  ``recover_edges_and_u_fast_v841`` (eliminates 9x ``acoustic_final_damp`` launches!).
- ``lpt = nlev`` on edge/cell acoustic kernels reads mesh topology ONCE per stage.
"""

from __future__ import annotations

AOT_FIRST_USE_ONLY = "opt-in WOOF_FWD_SPEED=1 fast dycore kernels compiled on first use for width-specialized launches"

from typing import Any
import numpy as np

from .cuda_fp32 import CUDA_FTZ_HELPERS
from . import cuda_acoustic_v841 as _base
from . import cuda_transport_v841 as _tr_base


_FAST_ACOUSTIC_SOURCE = CUDA_FTZ_HELPERS + r"""
#ifndef HEX_HOIST_CELL
#define HEX_HOIST_CELL 10
#endif

#define C2(k,c,nc) ((k)*(nc) + (c))
#define E2(k,e,ne) ((k)*(ne) + (e))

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
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    const int cs0 = cells_on_edge_sentinel[2 * edge];
    const int cs1 = cells_on_edge_sentinel[2 * edge + 1];
    const bool is_sent = (cs0 < 0 || cs1 < 0);
    const float inv_dc = inv_dc_edge[edge];
    const float one_minus_spec = mpas_sub(1.0f, spec_zone_mask_edge[edge]);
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

extern "C" __global__ void acoustic_ru_step1_fast_v841(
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
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float2 pt = pgrad_terr[ei];
        const float inv_tm = inv_theta_sum[ei];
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
    const int nchunks = (nlev + lpt - 1) / lpt;
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= nedges * nchunks) return;
    const int edge = idx % nedges;
    const int k0 = (idx / nedges) * lpt;
    const int k1 = min(nlev, k0 + lpt);
    const int c0 = cells_on_edge[2 * edge];
    const int c1 = cells_on_edge[2 * edge + 1];
    for (int k = k0; k < k1; ++k) {
        const int ei = E2(k, edge, nedges);
        const int ic0 = C2(k, c0, ncells);
        const int ic1 = C2(k, c1, ncells);
        const float inv_tm = inv_theta_sum[ei];
        const float d0 = old_is_zero ? rtheta_pp[ic0] : mpas_sub(rtheta_pp[ic0], rtheta_pp_old[ic0]);
        const float d1 = old_is_zero ? rtheta_pp[ic1] : mpas_sub(rtheta_pp[ic1], rtheta_pp_old[ic1]);
        ru_p[ei] = mpas_add(ru_p[ei], mpas_mul(mpas_mul(damp_coeff, mpas_sub(d0, d1)), inv_tm));
    }
}

/* L2-resident theta_m + coalesced edges_sm/signs_sm + paired float2 rsts write (zero rtheta_pp_old copy!) */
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
        sdd[slot] = live ? mpas_mul(mpas_mul(
            mpas_mul(signs_sm[slot * ncells + cell], dts), dv_edge[edge]), inv_area) : 0.0f;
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
                    const float flux = mpas_mul(sdd[slot], ru_p[E2(k, ed[slot], nedges)]);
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
                    signs_sm[slot * ncells + cell], dts), dv_edge[edge]),
                    mpas_mul(ru_p[E2(k, edge, nedges)], inv_area));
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


_FAST_AC_KERNELS: dict[tuple[Any, str], Any] = {}
_K_DSS_MIN_CACHE: dict[tuple[int, int], tuple[Any, int]] = {}


def _get_kernel(name: str, kernel_cache: Any | None) -> Any:
    cache = _base._CACHE if kernel_cache is None else kernel_cache
    if cache is None:
        from .cuda_backend.runtime import KernelCache
        cache = _base._CACHE = KernelCache()
    key = (id(cache), name)
    k = _FAST_AC_KERNELS.get(key)
    if k is None:
        k = cache.raw_kernel(name, _FAST_ACOUSTIC_SOURCE, module_key="hexcore.cuda_acoustic_fast_v841.v4")
        _FAST_AC_KERNELS[key] = k
    return k


def _launch_1d(k: Any, count: int, args: tuple[Any, ...], block: int = 256) -> None:
    if count <= 0:
        return
    blocks = (int(count) + block - 1) // block
    k((blocks,), (block,), args)


def _get_k_dss_min(dss: Any, nlev: int) -> int:
    cp = _base._cupy()
    key = (int(cp.cuda.Device().id), int(dss.data.ptr))
    hit = _K_DSS_MIN_CACHE.get(key)
    if hit is not None and hit[0] is dss:
        return hit[1]
    if len(_K_DSS_MIN_CACHE) >= 4:
        _K_DSS_MIN_CACHE.clear()
    # dss has shape (nlev+1, ncells) or (nlev, ncells)
    active = cp.nonzero(cp.any(dss[:nlev] != 0.0, axis=1))[0]
    k_min = int(active[0].item()) if active.size > 0 else nlev
    k_min = max(1, k_min)
    _K_DSS_MIN_CACHE[key] = (dss, k_min)
    return k_min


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
    kernel_cache: Any | None = None,
) -> tuple[Any, tuple[Any, ...] | None]:
    """Run all ``acoustic_steps`` substeps using zero-copy ping-pong + 1-plane smem Thomas.

    Returns ``(state, pending_final_damp)`` where ``pending_final_damp`` is
    ``(damp_coeff, old_is_zero, inv_theta_sum, rtheta_pp, rtheta_pp_old)`` when
    ``defer_final_damp=True`` (fused directly into ``recover_edges_and_u_fast_v841``),
    or ``None`` when final damping was applied in-place.
    """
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

    ru_p = cp.empty((nlev, nedges), dtype=cp.float32)
    rw_p = cp.empty((nlev + 1, ncells), dtype=cp.float32)
    rho_pp = cp.empty((nlev, ncells), dtype=cp.float32)
    rt_a = cp.empty((nlev, ncells), dtype=cp.float32)
    rt_b = cp.empty((nlev, ncells), dtype=cp.float32)
    ru_avg = cp.empty((nlev, nedges), dtype=cp.float32) if write_avg else cp.empty((1,), dtype=cp.float32)
    ww_avg = cp.empty((nlev + 1, ncells), dtype=cp.float32) if write_avg else cp.empty((1,), dtype=cp.float32)
    rsts = cp.empty((nlev, ncells, 2), dtype=cp.float32)

    k_ru1 = _get_kernel("acoustic_ru_step1_fast_v841", kernel_cache)
    k_damp_ru = _get_kernel("acoustic_damp_and_ru_fast_v841", kernel_cache)
    k_rs_ts = _get_kernel("acoustic_rs_ts_fast_v841", kernel_cache)
    k_col = _get_kernel("acoustic_column_solve_smem_v841", kernel_cache)
    k_final_damp = _get_kernel("acoustic_final_damp_fast_v841", kernel_cache)

    dts_f = np.float32(dts)
    dc_f = np.float32(damp_coeff)
    lpt_e = 7 if nlev >= 7 else nlev
    nchunks_e = (nlev + lpt_e - 1) // lpt_e
    lpt_c = 7 if nlev >= 7 else nlev
    nchunks_c = (nlev + lpt_c - 1) // lpt_c

    block_col = 64
    grid_col = (ncells + block_col - 1) // block_col
    smem_bytes = (nlev + 1) * block_col * 4

    # Ping-pong pointers: rt_cur holds latest rtheta_pp, rt_prev holds previous substep's rtheta_pp.
    rt_cur = rt_a
    rt_prev = rt_b
    has_spec_cell = 1 if spec_zone_mask_cell is not None else 0
    spec_cell_arr = spec_zone_mask_cell if spec_zone_mask_cell is not None else cp.empty((1,), dtype=cp.float32)
    eff_cells_solve = ncells if n_cells_solve is None else int(n_cells_solve)

    for step in range(1, int(acoustic_steps) + 1):
        if step == 1:
            _launch_1d(k_ru1, nlev * nedges, (np.int32(nlev * nedges), dts_f, np.int32(write_avg), forcing.tend_ru, ru_p, ru_avg))
            # Substep 1: rt_in unused (step1=True), writes output into rt_cur (= rt_a).
            rt_in = rt_prev
            rt_out = rt_cur
        else:
            old_is_zero = 1 if step == 2 else 0
            _launch_1d(
                k_damp_ru, nedges * nchunks_e,
                (
                    np.int32(nlev), np.int32(nedges), np.int32(ncells), dts_f, dc_f,
                    np.int32(old_is_zero), np.int32(write_avg),
                    mesh.cells_on_edge, pgrad_terr, inv_theta_sum, forcing.tend_ru,
                    rho_pp, rt_cur, rt_prev, ru_p, ru_avg, np.int32(lpt_e),
                ),
            )
            # Substep >= 2: reads rt_cur (which becomes rt_prev for next substep!), writes rt_prev!
            rt_in = rt_cur
            rt_out = rt_prev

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

    final_old_zero = 1 if int(acoustic_steps) == 1 else 0
    if defer_final_damp:
        pending_damp: tuple[Any, ...] | None = (dc_f, final_old_zero, inv_theta_sum, rt_cur, rt_prev)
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
