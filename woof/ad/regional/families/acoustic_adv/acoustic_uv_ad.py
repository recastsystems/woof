# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""adjoint & JVP for core/acoustic_fusion.py:
  - acoustic_uv_substep (apply_emdiv + advance_uv)

bitwise deterministic (zero floating-point atomicAdd).
Pass 1 (face-parallel): face-local gradients (u_pp, v_pp, ru_t, rv_t, cqu, cqv, msfu, msfv, mu_prev)
        + emit b_dpxy_u, b_dpxy_v.
Pass 2 (column-parallel): each column c gathers from its (at most 6) incident faces into
        p_pp, p_pp_old, ph_pp, php, phb, alt, al_pp, pb, mup, mu_pp, mub2d, mudf!
"""
from __future__ import annotations

import cupy as cp
import numpy as np

_CUDA_SRC = r"""
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (ny) * (nxs) + (size_t)(j) * (nxs) + (i))

static __device__ __forceinline__
double pdmp_d(const float* __restrict__ p, const float* __restrict__ pold,
              size_t idx, double smdiv)
{
    return (double)p[idx] + smdiv * ((double)p[idx] - (double)pold[idx]);
}

static __device__ __forceinline__
double dpn_face_d(const float* __restrict__ p, const float* __restrict__ pold,
                  double smdiv, int kf, int nz, size_t cA, size_t cB, size_t st,
                  const float* __restrict__ fnm, const float* __restrict__ fnp,
                  double cf1, double cf2, double cf3, int top_lid)
{
    if (kf == nz) {
        if (!top_lid) return 0.0;
        return 0.5 * (
            cf1 * (pdmp_d(p, pold, cA + (size_t)(nz - 1) * st, smdiv)
                 + pdmp_d(p, pold, cB + (size_t)(nz - 1) * st, smdiv))
          + cf2 * (pdmp_d(p, pold, cA + (size_t)(nz - 2) * st, smdiv)
                 + pdmp_d(p, pold, cB + (size_t)(nz - 2) * st, smdiv))
          + cf3 * (pdmp_d(p, pold, cA + (size_t)(nz - 3) * st, smdiv)
                 + pdmp_d(p, pold, cB + (size_t)(nz - 3) * st, smdiv)));
    }
    if (kf == 0) {
        return 0.5 * (
            cf1 * (pdmp_d(p, pold, cA, smdiv) + pdmp_d(p, pold, cB, smdiv))
          + cf2 * (pdmp_d(p, pold, cA + st, smdiv) + pdmp_d(p, pold, cB + st, smdiv))
          + cf3 * (pdmp_d(p, pold, cA + 2 * st, smdiv) + pdmp_d(p, pold, cB + 2 * st, smdiv)));
    }
    return 0.5 * (
        (double)fnm[kf] * (pdmp_d(p, pold, cA + (size_t)kf * st, smdiv)
                         + pdmp_d(p, pold, cB + (size_t)kf * st, smdiv))
      + (double)fnp[kf] * (pdmp_d(p, pold, cA + (size_t)(kf - 1) * st, smdiv)
                         + pdmp_d(p, pold, cB + (size_t)(kf - 1) * st, smdiv)));
}

static __device__ __forceinline__
double pgrad_face_d(size_t cA, size_t cB, int k, int nz, size_t st, double rd,
                    const float* __restrict__ ph_pp, const float* __restrict__ php,
                    const float* __restrict__ phb, const float* __restrict__ alt,
                    const float* __restrict__ al_pp, const float* __restrict__ pb,
                    const float* __restrict__ p_pp, const float* __restrict__ p_old,
                    double smdiv,
                    const float* __restrict__ mup, const float* __restrict__ mu_pp,
                    const float* __restrict__ mub2d,
                    const float* __restrict__ c1h, const float* __restrict__ c2h,
                    const float* __restrict__ fnm, const float* __restrict__ fnp,
                    const float* __restrict__ rdnw,
                    double cf1, double cf2, double cf3, int base3d, int top_lid)
{
    double muf = 0.5 * (((double)mub2d[cB] + (double)mup[cB]) + ((double)mub2d[cA] + (double)mup[cA]));
    size_t a = cA + (size_t)k * st, b = cB + (size_t)k * st;
    double dph = ((double)ph_pp[a + st] - (double)ph_pp[b + st]) + ((double)ph_pp[a] - (double)ph_pp[b]);
    double dpe = pdmp_d(p_pp, p_old, a, smdiv) - pdmp_d(p_pp, p_old, b, smdiv);
    double dpb = base3d ? ((double)pb[a] - (double)pb[b]) : 0.0;
    double dpxy = 0.5 * rd * ((double)c1h[k] * muf + (double)c2h[k])
                * (dph + ((double)alt[a] + (double)alt[b]) * dpe
                       + ((double)al_pp[a] + (double)al_pp[b]) * dpb);
    double dpn_up = dpn_face_d(p_pp, p_old, smdiv, k + 1, nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    double dpn_dn = dpn_face_d(p_pp, p_old, smdiv, k,     nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    double dphp = 0.5 * (((double)php[a] + (double)php[a + st]) - ((double)php[b] + (double)php[b + st]));
    if (base3d)
        dphp += 0.5 * (((double)phb[a] + (double)phb[a + st]) - ((double)phb[b] + (double)phb[b + st]));
    dpxy += rd * dphp * ((double)rdnw[k] * (dpn_up - dpn_dn)
                         - 0.5 * (double)c1h[k] * ((double)mu_pp[cB] + (double)mu_pp[cA]));
    return dpxy;
}

// Helper: accumulate partials of pgrad_face(cA, cB, k) w.r.t. column c (either cA if is_A else cB)
static __device__ __forceinline__
void accum_pgrad_for_col(
    bool is_A, size_t cA, size_t cB, int k, int nz, size_t st, double rd, double bd,
    const float* __restrict__ ph_pp, const float* __restrict__ php,
    const float* __restrict__ phb, const float* __restrict__ alt,
    const float* __restrict__ al_pp, const float* __restrict__ pb,
    const float* __restrict__ p_pp, const float* __restrict__ p_old,
    double smdiv,
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ rdnw,
    double cf1, double cf2, double cf3, int base3d, int top_lid,
    double* __restrict__ g_p_pp, double* __restrict__ g_p_old,
    double* __restrict__ g_ph_pp, double* __restrict__ g_php,
    double* __restrict__ g_phb, double* __restrict__ g_alt,
    double* __restrict__ g_al_pp, double* __restrict__ g_pb,
    double& gmup, double& gmupp, double& gmub)
{
    if (bd == 0.0) return;
    double sgn = is_A ? 1.0 : -1.0;
    size_t c_own = is_A ? cA : cB;
    size_t a = cA + (size_t)k * st, b = cB + (size_t)k * st;
    size_t own = c_own + (size_t)k * st;

    double muf = 0.5 * (((double)mub2d[cB] + (double)mup[cB]) + ((double)mub2d[cA] + (double)mup[cA]));
    double chm = (double)c1h[k] * muf + (double)c2h[k];
    double dph = ((double)ph_pp[a + st] - (double)ph_pp[b + st]) + ((double)ph_pp[a] - (double)ph_pp[b]);
    double dpe = pdmp_d(p_pp, p_old, a, smdiv) - pdmp_d(p_pp, p_old, b, smdiv);
    double dpb = base3d ? ((double)pb[a] - (double)pb[b]) : 0.0;
    double inner = dph + ((double)alt[a] + (double)alt[b]) * dpe + ((double)al_pp[a] + (double)al_pp[b]) * dpb;

    // Term 1: 0.5 * rd * chm * inner
    double b_chm = bd * 0.5 * rd * inner;
    double b_muf = b_chm * (double)c1h[k];
    gmup += 0.5 * b_muf;
    gmub += 0.5 * b_muf;

    double b_inner = bd * 0.5 * rd * chm;
    if (g_ph_pp) {
        g_ph_pp[own] += b_inner * sgn;
        g_ph_pp[own + st] += b_inner * sgn;
    }
    if (g_alt) g_alt[own] += b_inner * dpe;
    if (g_al_pp) g_al_pp[own] += b_inner * dpb;
    if (base3d && g_pb) g_pb[own] += b_inner * ((double)al_pp[a] + (double)al_pp[b]) * sgn;

    // dpe -> pdmp(own)
    double b_pdmp_own = b_inner * ((double)alt[a] + (double)alt[b]) * sgn;
    if (g_p_pp) g_p_pp[own] += b_pdmp_own * (1.0 + smdiv);
    if (g_p_old) g_p_old[own] += b_pdmp_own * (-smdiv);

    // Term 2: rd * dphp * (rdnw[k]*(dpn_up - dpn_dn) - 0.5*c1h[k]*(mu_pp[cB]+mu_pp[cA]))
    double dpn_up = dpn_face_d(p_pp, p_old, smdiv, k + 1, nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    double dpn_dn = dpn_face_d(p_pp, p_old, smdiv, k,     nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    double bracket = (double)rdnw[k] * (dpn_up - dpn_dn)
                   - 0.5 * (double)c1h[k] * ((double)mu_pp[cB] + (double)mu_pp[cA]);
    double dphp = 0.5 * (((double)php[a] + (double)php[a + st]) - ((double)php[b] + (double)php[b + st]));
    if (base3d)
        dphp += 0.5 * (((double)phb[a] + (double)phb[a + st]) - ((double)phb[b] + (double)phb[b + st]));

    double b_dphp = bd * rd * bracket;
    if (g_php) {
        g_php[own] += b_dphp * 0.5 * sgn;
        g_php[own + st] += b_dphp * 0.5 * sgn;
    }
    if (base3d && g_phb) {
        g_phb[own] += b_dphp * 0.5 * sgn;
        g_phb[own + st] += b_dphp * 0.5 * sgn;
    }

    double b_bracket = bd * rd * dphp;
    gmupp += b_bracket * (-0.5 * (double)c1h[k]);

    auto add_dpn = [&](int kf, double b_dpn) {
        if (b_dpn == 0.0) return;
        auto push_lev = [&](int kl, double w) {
            size_t idx = c_own + (size_t)kl * st;
            double bp = b_dpn * 0.5 * w;
            if (g_p_pp) g_p_pp[idx] += bp * (1.0 + smdiv);
            if (g_p_old) g_p_old[idx] += bp * (-smdiv);
        };
        if (kf == nz) {
            if (!top_lid) return;
            push_lev(nz - 1, cf1);
            push_lev(nz - 2, cf2);
            push_lev(nz - 3, cf3);
        } else if (kf == 0) {
            push_lev(0, cf1);
            push_lev(1, cf2);
            push_lev(2, cf3);
        } else {
            push_lev(kf, (double)fnm[kf]);
            push_lev(kf - 1, (double)fnp[kf]);
        }
    };
    add_dpn(k + 1, b_bracket * (double)rdnw[k]);
    add_dpn(k,    -b_bracket * (double)rdnw[k]);
}

// Pass 1: face-parallel (u-faces and v-faces)
extern "C" __global__
void acoustic_uv_bwd_p1(
    const float* __restrict__ mudf,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    double xscale, double yscale,
    int has_msf, int boundary_x, int boundary_y,
    int specified, int emdiv_spec_zone, int save_mu,
    int nz, int ny, int nx,
    const float* __restrict__ p_pp, const float* __restrict__ p_pp_old,
    const float* __restrict__ ph_pp, const float* __restrict__ php,
    const float* __restrict__ phb, const float* __restrict__ alt,
    const float* __restrict__ al_pp, const float* __restrict__ pb,
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ rdnw,
    const float* __restrict__ cqu, const float* __restrict__ cqv,
    int moist_cq, double cf1, double cf2, double cf3,
    int top_lid, double rdx, double rdy, double dtau, double smdiv,
    int spec_zone, int base3d,
    const double* __restrict__ cot_u,
    const double* __restrict__ cot_v,
    const double* __restrict__ cot_mu_prev,
    double* __restrict__ g_u_pp, double* __restrict__ g_v_pp,
    double* __restrict__ g_ru_t, double* __restrict__ g_rv_t,
    double* __restrict__ g_cqu, double* __restrict__ g_cqv,
    double* __restrict__ g_mu_prev, double* __restrict__ g_mu_pp_save,
    double* __restrict__ b_dpxy_u, // (nz, ny, nx+1)
    double* __restrict__ b_dpxy_v) // (nz, ny+1, nx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf;
    int i = r - j * nxf;
    size_t st = (size_t)ny * nx;

    if (k == 0 && j < ny && i < nx && cot_mu_prev != nullptr) {
        size_t c = (size_t)j * nx + i;
        if (save_mu) {
            if (g_mu_pp_save) g_mu_pp_save[c] += cot_mu_prev[c];
        } else {
            if (g_mu_prev) g_mu_prev[c] += cot_mu_prev[c];
        }
    }

    if (j < ny) {
        size_t uix = I3S(k, j, i, ny, nxf);
        double cu = cot_u ? cot_u[uix] : 0.0;
        if (g_u_pp) g_u_pp[uix] += cu;
        if (g_ru_t) g_ru_t[uix] += dtau * cu;
        bool active_u = (j >= spec_zone && j < ny - spec_zone
                         && i >= spec_zone && i <= nx - spec_zone);
        if (active_u && cu != 0.0) {
            int iA = (i == nx ? 0 : i), iB = (i == 0 ? nx - 1 : i - 1);
            size_t cA = (size_t)j * nx + iA, cB = (size_t)j * nx + iB;
            double cq = moist_cq ? (double)cqu[uix] : 1.0;
            if (moist_cq && g_cqu) {
                double dpxy = pgrad_face_d(cA, cB, k, nz, st, rdx, ph_pp, php, phb, alt,
                                           al_pp, pb, p_pp, p_pp_old, smdiv, mup, mu_pp, mub2d,
                                           c1h, c2h, fnm, fnp, rdnw, cf1, cf2, cf3, base3d, top_lid);
                g_cqu[uix] += -dtau * dpxy * cu;
            }
            b_dpxy_u[uix] = -dtau * cq * cu;
        } else {
            b_dpxy_u[uix] = 0.0;
        }
    }

    if (i < nx) {
        size_t vix = I3S(k, j, i, nyf, nx);
        double cv = cot_v ? cot_v[vix] : 0.0;
        if (g_v_pp) g_v_pp[vix] += cv;
        if (g_rv_t) g_rv_t[vix] += dtau * cv;
        bool active_v = (i >= spec_zone && i < nx - spec_zone
                         && j >= spec_zone && j <= ny - spec_zone);
        if (active_v && cv != 0.0) {
            int jA = (j == ny ? 0 : j), jB = (j == 0 ? ny - 1 : j - 1);
            size_t cA = (size_t)jA * nx + i, cB = (size_t)jB * nx + i;
            double cq = moist_cq ? (double)cqv[vix] : 1.0;
            if (moist_cq && g_cqv) {
                double dpxy = pgrad_face_d(cA, cB, k, nz, st, rdy, ph_pp, php, phb, alt,
                                           al_pp, pb, p_pp, p_pp_old, smdiv, mup, mu_pp, mub2d,
                                           c1h, c2h, fnm, fnp, rdnw, cf1, cf2, cf3, base3d, top_lid);
                g_cqv[vix] += -dtau * dpxy * cv;
            }
            b_dpxy_v[vix] = -dtau * cq * cv;
        } else {
            b_dpxy_v[vix] = 0.0;
        }
    }
}

// Pass 1b: optional msfu/msfv gradients when has_msf != 0 (disjoint 2D face threads)
extern "C" __global__
void acoustic_uv_bwd_msf(
    const float* __restrict__ mudf, const float* __restrict__ c1h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    double xscale, double yscale,
    int boundary_x, int boundary_y, int specified, int emdiv_spec_zone,
    int nz, int ny, int nx,
    const double* __restrict__ cot_u, const double* __restrict__ cot_v,
    double* __restrict__ g_msfu, double* __restrict__ g_msfv)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nxf = nx + 1, nyf = ny + 1;
    // msfu[j, gi]: read by u-face f=gi (and also f=nx if gi==0 & periodic)
    if (tid < ny * nxf && g_msfu && cot_u) {
        int j = tid / nxf, gi = tid - j * nxf;
        double sum_c = 0.0;
        auto check_u = [&](int f) {
            bool do_u = false;
            int ggi = f;
            if (specified)
                do_u = j >= emdiv_spec_zone && j < ny - emdiv_spec_zone
                    && f >= emdiv_spec_zone && f <= nx - emdiv_spec_zone;
            else if (boundary_x)
                do_u = f >= 1 && f < nx;
            else {
                do_u = true;
                if (f == nx) ggi = 0;
            }
            if (do_u && ggi == gi) {
                for (int k = 0; k < nz; ++k) sum_c += (double)c1h[k] * cot_u[I3S(k, j, f, ny, nxf)];
            }
        };
        check_u(gi);
        if (gi == 0) check_u(nx);
        if (sum_c != 0.0) {
            int gim = (gi == 0 ? nx - 1 : gi - 1);
            double num = xscale * ((double)mudf[(size_t)j * nx + gi] - (double)mudf[(size_t)j * nx + gim]);
            double m = (double)msfu[(size_t)j * nxf + gi];
            g_msfu[tid] += sum_c * (-num / (m * m));
        }
    }
    if (tid < nyf * nx && g_msfv && cot_v) {
        int gj = tid / nx, i = tid - gj * nx;
        double sum_c = 0.0;
        auto check_v = [&](int f) {
            bool do_v = false;
            int ggj = f;
            if (specified)
                do_v = i >= emdiv_spec_zone && i < nx - emdiv_spec_zone
                    && f >= emdiv_spec_zone && f <= ny - emdiv_spec_zone;
            else if (boundary_y)
                do_v = f >= 1 && f < ny;
            else {
                do_v = true;
                if (f == ny) ggj = 0;
            }
            if (do_v && ggj == gj) {
                for (int k = 0; k < nz; ++k) sum_c += (double)c1h[k] * cot_v[I3S(k, f, i, nyf, nx)];
            }
        };
        check_v(gj);
        if (gj == 0) check_v(ny);
        if (sum_c != 0.0) {
            int gjm = (gj == 0 ? ny - 1 : gj - 1);
            double num = yscale * ((double)mudf[(size_t)gj * nx + i] - (double)mudf[(size_t)gjm * nx + i]);
            double m = (double)msfv[(size_t)gj * nx + i];
            g_msfv[tid] += sum_c * (-num / (m * m));
        }
    }
}

// Pass 2: column-parallel gather (1 thread per mass column c = (j, i), ZERO atomicAdd!)
extern "C" __global__
void acoustic_uv_bwd_p2_col(
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    double xscale, double yscale,
    int has_msf, int boundary_x, int boundary_y,
    int specified, int emdiv_spec_zone,
    int nz, int ny, int nx,
    const float* __restrict__ p_pp, const float* __restrict__ p_pp_old,
    const float* __restrict__ ph_pp, const float* __restrict__ php,
    const float* __restrict__ phb, const float* __restrict__ alt,
    const float* __restrict__ al_pp, const float* __restrict__ pb,
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ rdnw,
    double cf1, double cf2, double cf3,
    int top_lid, double rdx, double rdy, double smdiv,
    int spec_zone, int base3d,
    const double* __restrict__ cot_u,
    const double* __restrict__ cot_v,
    const double* __restrict__ b_dpxy_u,
    const double* __restrict__ b_dpxy_v,
    double* __restrict__ g_mudf,
    double* __restrict__ g_p_pp, double* __restrict__ g_p_old,
    double* __restrict__ g_ph_pp, double* __restrict__ g_php,
    double* __restrict__ g_phb, double* __restrict__ g_alt,
    double* __restrict__ g_al_pp, double* __restrict__ g_pb,
    double* __restrict__ g_mup, double* __restrict__ g_mu_pp,
    double* __restrict__ g_mub2d)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1, nyf = ny + 1;

    double gmup = 0.0, gmupp = 0.0, gmub = 0.0, gmudf = 0.0;

    // 1. Gather emdiv mudf[j, i] from incident u-faces and v-faces
    if (g_mudf) {
        if (cot_u) {
            int ufs[4] = { i, i + 1, nx, 0 };
            for (int t = 0; t < 4; ++t) {
                int f = ufs[t];
                bool dup = false;
                for (int p = 0; p < t; ++p) if (ufs[p] == f) dup = true;
                if (dup || f < 0 || f > nx) continue;
                bool do_u = false;
                int gi = f;
                if (specified)
                    do_u = j >= emdiv_spec_zone && j < ny - emdiv_spec_zone
                        && f >= emdiv_spec_zone && f <= nx - emdiv_spec_zone;
                else if (boundary_x)
                    do_u = f >= 1 && f < nx;
                else {
                    do_u = true;
                    if (f == nx) gi = 0;
                }
                if (!do_u) continue;
                int gim = (gi == 0 ? nx - 1 : gi - 1);
                double sgn = 0.0;
                if (gi == i) sgn += 1.0;
                if (gim == i) sgn -= 1.0;
                if (sgn == 0.0) continue;
                double inv_m = has_msf ? (1.0 / (double)msfu[(size_t)j * nxf + gi]) : 1.0;
                double sc = sgn * xscale * inv_m;
                for (int k = 0; k < nz; ++k) {
                    gmudf += sc * (double)c1h[k] * cot_u[I3S(k, j, f, ny, nxf)];
                }
            }
        }
        if (cot_v) {
            int vfs[4] = { j, j + 1, ny, 0 };
            for (int t = 0; t < 4; ++t) {
                int f = vfs[t];
                bool dup = false;
                for (int p = 0; p < t; ++p) if (vfs[p] == f) dup = true;
                if (dup || f < 0 || f > ny) continue;
                bool do_v = false;
                int gj = f;
                if (specified)
                    do_v = i >= emdiv_spec_zone && i < nx - emdiv_spec_zone
                        && f >= emdiv_spec_zone && f <= ny - emdiv_spec_zone;
                else if (boundary_y)
                    do_v = f >= 1 && f < ny;
                else {
                    do_v = true;
                    if (f == ny) gj = 0;
                }
                if (!do_v) continue;
                int gjm = (gj == 0 ? ny - 1 : gj - 1);
                double sgn = 0.0;
                if (gj == j) sgn += 1.0;
                if (gjm == j) sgn -= 1.0;
                if (sgn == 0.0) continue;
                double inv_m = has_msf ? (1.0 / (double)msfv[(size_t)gj * nx + i]) : 1.0;
                double sc = sgn * yscale * inv_m;
                for (int k = 0; k < nz; ++k) {
                    gmudf += sc * (double)c1h[k] * cot_v[I3S(k, f, i, nyf, nx)];
                }
            }
        }
        g_mudf[c] += gmudf;
    }

    // 2. Gather advance_uv pgrad_face from incident u-faces in row j
    if (j >= spec_zone && j < ny - spec_zone) {
        int ufs[4] = { i, i + 1, nx, 0 };
        for (int t = 0; t < 4; ++t) {
            int f = ufs[t];
            bool dup = false;
            for (int p = 0; p < t; ++p) if (ufs[p] == f) dup = true;
            if (dup || f < spec_zone || f > nx - spec_zone) continue;
            int iA = (f == nx ? 0 : f);
            int iB = (f == 0 ? nx - 1 : f - 1);
            size_t cA = (size_t)j * nx + iA;
            size_t cB = (size_t)j * nx + iB;
            if (iA == i) {
                for (int k = 0; k < nz; ++k) {
                    double bd = b_dpxy_u[I3S(k, j, f, ny, nxf)];
                    accum_pgrad_for_col(
                        true, cA, cB, k, nz, st, rdx, bd,
                        ph_pp, php, phb, alt, al_pp, pb, p_pp, p_pp_old, smdiv,
                        mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                        cf1, cf2, cf3, base3d, top_lid,
                        g_p_pp, g_p_old, g_ph_pp, g_php, g_phb, g_alt, g_al_pp, g_pb,
                        gmup, gmupp, gmub);
                }
            }
            if (iB == i) {
                for (int k = 0; k < nz; ++k) {
                    double bd = b_dpxy_u[I3S(k, j, f, ny, nxf)];
                    accum_pgrad_for_col(
                        false, cA, cB, k, nz, st, rdx, bd,
                        ph_pp, php, phb, alt, al_pp, pb, p_pp, p_pp_old, smdiv,
                        mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                        cf1, cf2, cf3, base3d, top_lid,
                        g_p_pp, g_p_old, g_ph_pp, g_php, g_phb, g_alt, g_al_pp, g_pb,
                        gmup, gmupp, gmub);
                }
            }
        }
    }

    // 3. Gather advance_uv pgrad_face from incident v-faces in column i
    if (i >= spec_zone && i < nx - spec_zone) {
        int vfs[4] = { j, j + 1, ny, 0 };
        for (int t = 0; t < 4; ++t) {
            int f = vfs[t];
            bool dup = false;
            for (int p = 0; p < t; ++p) if (vfs[p] == f) dup = true;
            if (dup || f < spec_zone || f > ny - spec_zone) continue;
            int jA = (f == ny ? 0 : f);
            int jB = (f == 0 ? ny - 1 : f - 1);
            size_t cA = (size_t)jA * nx + i;
            size_t cB = (size_t)jB * nx + i;
            if (jA == j) {
                for (int k = 0; k < nz; ++k) {
                    double bd = b_dpxy_v[I3S(k, f, i, nyf, nx)];
                    accum_pgrad_for_col(
                        true, cA, cB, k, nz, st, rdy, bd,
                        ph_pp, php, phb, alt, al_pp, pb, p_pp, p_pp_old, smdiv,
                        mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                        cf1, cf2, cf3, base3d, top_lid,
                        g_p_pp, g_p_old, g_ph_pp, g_php, g_phb, g_alt, g_al_pp, g_pb,
                        gmup, gmupp, gmub);
                }
            }
            if (jB == j) {
                for (int k = 0; k < nz; ++k) {
                    double bd = b_dpxy_v[I3S(k, f, i, nyf, nx)];
                    accum_pgrad_for_col(
                        false, cA, cB, k, nz, st, rdy, bd,
                        ph_pp, php, phb, alt, al_pp, pb, p_pp, p_pp_old, smdiv,
                        mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                        cf1, cf2, cf3, base3d, top_lid,
                        g_p_pp, g_p_old, g_ph_pp, g_php, g_phb, g_alt, g_al_pp, g_pb,
                        gmup, gmupp, gmub);
                }
            }
        }
    }

    if (g_mup) g_mup[c] += gmup;
    if (g_mu_pp) g_mu_pp[c] += gmupp;
    if (g_mub2d) g_mub2d[c] += gmub;
}

// Exact FP64 JVP for acoustic_uv_substep
extern "C" __global__
void acoustic_uv_jvp(
    const float* __restrict__ mudf,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    double xscale, double yscale,
    int has_msf, int boundary_x, int boundary_y,
    int specified, int emdiv_spec_zone, int save_mu,
    int nz, int ny, int nx,
    const float* __restrict__ p_pp, const float* __restrict__ p_pp_old,
    const float* __restrict__ ph_pp, const float* __restrict__ php,
    const float* __restrict__ phb, const float* __restrict__ alt,
    const float* __restrict__ al_pp, const float* __restrict__ pb,
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ rdnw,
    const float* __restrict__ cqu, const float* __restrict__ cqv,
    int moist_cq, double cf1, double cf2, double cf3,
    int top_lid, double rdx, double rdy, double dtau, double smdiv,
    int spec_zone, int base3d,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_mudf, const double* __restrict__ d_mu_pp,
    const double* __restrict__ d_mu_prev,
    const double* __restrict__ d_msfu, const double* __restrict__ d_msfv,
    const double* __restrict__ d_ru_t, const double* __restrict__ d_rv_t,
    const double* __restrict__ d_p_pp, const double* __restrict__ d_p_pp_old,
    const double* __restrict__ d_ph_pp, const double* __restrict__ d_php,
    const double* __restrict__ d_phb, const double* __restrict__ d_alt,
    const double* __restrict__ d_al_pp, const double* __restrict__ d_pb,
    const double* __restrict__ d_mup, const double* __restrict__ d_mub2d,
    const double* __restrict__ d_cqu, const double* __restrict__ d_cqv,
    double* __restrict__ j_u_pp, double* __restrict__ j_v_pp,
    double* __restrict__ j_mu_prev)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf;
    int i = r - j * nxf;
    size_t st = (size_t)ny * nx;

    if (k == 0 && j < ny && i < nx) {
        size_t c = (size_t)j * nx + i;
        j_mu_prev[c] = save_mu ? (d_mu_pp ? d_mu_pp[c] : 0.0) : (d_mu_prev ? d_mu_prev[c] : 0.0);
    }

    auto dpdmp = [&](size_t idx) {
        double dp = d_p_pp ? d_p_pp[idx] : 0.0;
        double dpo = d_p_pp_old ? d_p_pp_old[idx] : 0.0;
        return dp + smdiv * (dp - dpo);
    };
    auto ddpn = [&](int kf, size_t cA, size_t cB) -> double {
        if (kf == nz) {
            if (!top_lid) return 0.0;
            return 0.5 * (
                cf1 * (dpdmp(cA + (size_t)(nz - 1) * st) + dpdmp(cB + (size_t)(nz - 1) * st))
              + cf2 * (dpdmp(cA + (size_t)(nz - 2) * st) + dpdmp(cB + (size_t)(nz - 2) * st))
              + cf3 * (dpdmp(cA + (size_t)(nz - 3) * st) + dpdmp(cB + (size_t)(nz - 3) * st)));
        }
        if (kf == 0) {
            return 0.5 * (
                cf1 * (dpdmp(cA) + dpdmp(cB))
              + cf2 * (dpdmp(cA + st) + dpdmp(cB + st))
              + cf3 * (dpdmp(cA + 2 * st) + dpdmp(cB + 2 * st)));
        }
        return 0.5 * (
            (double)fnm[kf] * (dpdmp(cA + (size_t)kf * st) + dpdmp(cB + (size_t)kf * st))
          + (double)fnp[kf] * (dpdmp(cA + (size_t)(kf - 1) * st) + dpdmp(cB + (size_t)(kf - 1) * st)));
    };
    auto pgrad_jvp = [&](size_t cA, size_t cB, double rd, double& val_out) -> double {
        double muf = 0.5 * (((double)mub2d[cB] + (double)mup[cB]) + ((double)mub2d[cA] + (double)mup[cA]));
        double dmuf = 0.5 * (((d_mub2d ? d_mub2d[cB] + d_mub2d[cA] : 0.0)
                            + (d_mup ? d_mup[cB] + d_mup[cA] : 0.0)));
        double chm = (double)c1h[k] * muf + (double)c2h[k];
        double dchm = (double)c1h[k] * dmuf;
        size_t a = cA + (size_t)k * st, b = cB + (size_t)k * st;
        double dph = ((double)ph_pp[a + st] - (double)ph_pp[b + st]) + ((double)ph_pp[a] - (double)ph_pp[b]);
        double ddph = d_ph_pp ? ((d_ph_pp[a + st] - d_ph_pp[b + st]) + (d_ph_pp[a] - d_ph_pp[b])) : 0.0;
        double dpe = pdmp_d(p_pp, p_pp_old, a, smdiv) - pdmp_d(p_pp, p_pp_old, b, smdiv);
        double ddpe = dpdmp(a) - dpdmp(b);
        double dpb = base3d ? ((double)pb[a] - (double)pb[b]) : 0.0;
        double ddpb = (base3d && d_pb) ? (d_pb[a] - d_pb[b]) : 0.0;
        double as = (double)alt[a] + (double)alt[b], das = d_alt ? (d_alt[a] + d_alt[b]) : 0.0;
        double als = (double)al_pp[a] + (double)al_pp[b], dals = d_al_pp ? (d_al_pp[a] + d_al_pp[b]) : 0.0;
        double inner = dph + as * dpe + als * dpb;
        double dinner = ddph + das * dpe + as * ddpe + dals * dpb + als * ddpb;

        double dpn_up = dpn_face_d(p_pp, p_pp_old, smdiv, k + 1, nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
        double dpn_dn = dpn_face_d(p_pp, p_pp_old, smdiv, k,     nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
        double ddpn_up = ddpn(k + 1, cA, cB);
        double ddpn_dn = ddpn(k,     cA, cB);
        double brk = (double)rdnw[k] * (dpn_up - dpn_dn) - 0.5 * (double)c1h[k] * ((double)mu_pp[cB] + (double)mu_pp[cA]);
        double dbrk = (double)rdnw[k] * (ddpn_up - ddpn_dn) - 0.5 * (double)c1h[k] * (d_mu_pp ? (d_mu_pp[cB] + d_mu_pp[cA]) : 0.0);

        double dphp = 0.5 * (((double)php[a] + (double)php[a + st]) - ((double)php[b] + (double)php[b + st]));
        double ddphp = d_php ? 0.5 * ((d_php[a] + d_php[a + st]) - (d_php[b] + d_php[b + st])) : 0.0;
        if (base3d) {
            dphp += 0.5 * (((double)phb[a] + (double)phb[a + st]) - ((double)phb[b] + (double)phb[b + st]));
            if (d_phb) ddphp += 0.5 * ((d_phb[a] + d_phb[a + st]) - (d_phb[b] + d_phb[b + st]));
        }
        val_out = 0.5 * rd * chm * inner + rd * dphp * brk;
        return 0.5 * rd * (dchm * inner + chm * dinner) + rd * (ddphp * brk + dphp * dbrk);
    };

    if (j < ny) {
        size_t uix = I3S(k, j, i, ny, nxf);
        double ju = d_u_pp ? d_u_pp[uix] : 0.0;
        // Phase 1: apply_emdiv
        bool do_u = false; int gi = i;
        if (specified)
            do_u = j >= emdiv_spec_zone && j < ny - emdiv_spec_zone && i >= emdiv_spec_zone && i <= nx - emdiv_spec_zone;
        else if (boundary_x) do_u = i >= 1 && i < nx;
        else { do_u = true; if (i == nx) gi = 0; }
        if (do_u) {
            int gim = (gi == 0 ? nx - 1 : gi - 1);
            size_t c = (size_t)j * nx + gi, cm = (size_t)j * nx + gim;
            double gx = xscale * ((double)mudf[c] - (double)mudf[cm]);
            double dgx = d_mudf ? xscale * (d_mudf[c] - d_mudf[cm]) : 0.0;
            if (has_msf) {
                double m = (double)msfu[(size_t)j * nxf + gi];
                double dm = d_msfu ? d_msfu[(size_t)j * nxf + gi] : 0.0;
                dgx = (dgx * m - gx * dm) / (m * m);
            }
            ju += (double)c1h[k] * dgx;
        }
        // Phase 2: advance_uv
        ju += dtau * (d_ru_t ? d_ru_t[uix] : 0.0);
        if (j >= spec_zone && j < ny - spec_zone && i >= spec_zone && i <= nx - spec_zone) {
            int iA = (i == nx ? 0 : i), iB = (i == 0 ? nx - 1 : i - 1);
            double dpxy = 0.0;
            double ddpxy = pgrad_jvp((size_t)j * nx + iA, (size_t)j * nx + iB, rdx, dpxy);
            double cq = moist_cq ? (double)cqu[uix] : 1.0;
            double dcq = (moist_cq && d_cqu) ? d_cqu[uix] : 0.0;
            ju += -dtau * (dcq * dpxy + cq * ddpxy);
        }
        j_u_pp[uix] = ju;
    }

    if (i < nx) {
        size_t vix = I3S(k, j, i, nyf, nx);
        double jv = d_v_pp ? d_v_pp[vix] : 0.0;
        bool do_v = false; int gj = j;
        if (specified)
            do_v = i >= emdiv_spec_zone && i < nx - emdiv_spec_zone && j >= emdiv_spec_zone && j <= ny - emdiv_spec_zone;
        else if (boundary_y) do_v = j >= 1 && j < ny;
        else { do_v = true; if (j == ny) gj = 0; }
        if (do_v) {
            int gjm = (gj == 0 ? ny - 1 : gj - 1);
            size_t c = (size_t)gj * nx + i, cm = (size_t)gjm * nx + i;
            double gy = yscale * ((double)mudf[c] - (double)mudf[cm]);
            double dgy = d_mudf ? yscale * (d_mudf[c] - d_mudf[cm]) : 0.0;
            if (has_msf) {
                double m = (double)msfv[(size_t)gj * nx + i];
                double dm = d_msfv ? d_msfv[(size_t)gj * nx + i] : 0.0;
                dgy = (dgy * m - gy * dm) / (m * m);
            }
            jv += (double)c1h[k] * dgy;
        }
        jv += dtau * (d_rv_t ? d_rv_t[vix] : 0.0);
        if (i >= spec_zone && i < nx - spec_zone && j >= spec_zone && j <= ny - spec_zone) {
            int jA = (j == ny ? 0 : j), jB = (j == 0 ? ny - 1 : j - 1);
            double dpxy = 0.0;
            double ddpxy = pgrad_jvp((size_t)jA * nx + i, (size_t)jB * nx + i, rdy, dpxy);
            double cq = moist_cq ? (double)cqv[vix] : 1.0;
            double dcq = (moist_cq && d_cqv) ? d_cqv[vix] : 0.0;
            jv += -dtau * (dcq * dpxy + cq * ddpxy);
        }
        j_v_pp[vix] = jv;
    }
}
"""

_MOD = None

def _get_mod():
    global _MOD
    if _MOD is None:
        from woof.certify.kernel_manifest import record_module
        _MOD = cp.RawModule(code=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _MOD.compile()
        record_module("woof.ad.regional:acoustic_uv_ad", source=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_MOD)
    return _MOD

def _ptr(arr):
    return arr.data.ptr if arr is not None else 0

def _cot(cotangents_out, idx):
    v = cotangents_out.get(idx)
    if v is None:
        return None
    return cp.ascontiguousarray(v, dtype=cp.float64)


# ---------------------------------------------------------------------------
# 9. acoustic_uv_substep
# ---------------------------------------------------------------------------
def bwd_acoustic_uv_substep(meta_launch, pre_args, cotangents_out, grads_in):
    xscale, yscale = float(pre_args[8]), float(pre_args[9])
    has_msf = int(pre_args[10])
    boundary_x, boundary_y = int(pre_args[11]), int(pre_args[12])
    specified, emdiv_spec_zone, save_mu = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])
    nz, ny, nx = int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    moist_cq = int(pre_args[37])
    cf1, cf2, cf3 = float(pre_args[38]), float(pre_args[39]), float(pre_args[40])
    top_lid = int(pre_args[41])
    rdx, rdy, dtau, smdiv = float(pre_args[42]), float(pre_args[43]), float(pre_args[44]), float(pre_args[45])
    spec_zone, base3d = int(pre_args[46]), int(pre_args[47])

    cot_u = _cot(cotangents_out, 0)
    cot_v = _cot(cotangents_out, 1)
    cot_mu_prev = _cot(cotangents_out, 4)
    if cot_u is None and cot_v is None and cot_mu_prev is None:
        return

    b_dpxy_u = cp.empty((nz, ny, nx + 1), dtype=cp.float64)
    b_dpxy_v = cp.empty((nz, ny + 1, nx), dtype=cp.float64)

    mod = _get_mod()
    block = 256
    ntot = nz * (ny + 1) * (nx + 1)
    mod.get_function("acoustic_uv_bwd_p1")(
        ((ntot + block - 1) // block,), (block,),
        (
            pre_args[2], pre_args[5], pre_args[31], pre_args[6], pre_args[7],
            np.float64(xscale), np.float64(yscale),
            np.int32(has_msf), np.int32(boundary_x), np.int32(boundary_y),
            np.int32(specified), np.int32(emdiv_spec_zone), np.int32(save_mu),
            np.int32(nz), np.int32(ny), np.int32(nx),
            pre_args[21], pre_args[22], pre_args[23], pre_args[24], pre_args[25],
            pre_args[26], pre_args[27], pre_args[28], pre_args[29], pre_args[3], pre_args[30],
            pre_args[32], pre_args[33], pre_args[34], pre_args[35], pre_args[36],
            np.int32(moist_cq), np.float64(cf1), np.float64(cf2), np.float64(cf3),
            np.int32(top_lid), np.float64(rdx), np.float64(rdy), np.float64(dtau), np.float64(smdiv),
            np.int32(spec_zone), np.int32(base3d),
            np.uint64(_ptr(cot_u)), np.uint64(_ptr(cot_v)), np.uint64(_ptr(cot_mu_prev)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(19))), np.uint64(_ptr(grads_in.get(20))),
            np.uint64(_ptr(grads_in.get(35))), np.uint64(_ptr(grads_in.get(36))),
            np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(3))),
            b_dpxy_u, b_dpxy_v,
        ),
    )

    if has_msf and (6 in grads_in or 7 in grads_in):
        n2 = max(ny * (nx + 1), (ny + 1) * nx)
        mod.get_function("acoustic_uv_bwd_msf")(
            ((n2 + block - 1) // block,), (block,),
            (
                pre_args[2], pre_args[5], pre_args[6], pre_args[7],
                np.float64(xscale), np.float64(yscale),
                np.int32(boundary_x), np.int32(boundary_y),
                np.int32(specified), np.int32(emdiv_spec_zone),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.uint64(_ptr(cot_u)), np.uint64(_ptr(cot_v)),
                np.uint64(_ptr(grads_in.get(6))), np.uint64(_ptr(grads_in.get(7))),
            ),
        )

    col_keys = (2, 3, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)
    if any(k in grads_in for k in col_keys):
        ncol = ny * nx
        mod.get_function("acoustic_uv_bwd_p2_col")(
            ((ncol + block - 1) // block,), (block,),
            (
                pre_args[5], pre_args[31], pre_args[6], pre_args[7],
                np.float64(xscale), np.float64(yscale),
                np.int32(has_msf), np.int32(boundary_x), np.int32(boundary_y),
                np.int32(specified), np.int32(emdiv_spec_zone),
                np.int32(nz), np.int32(ny), np.int32(nx),
                pre_args[21], pre_args[22], pre_args[23], pre_args[24], pre_args[25],
                pre_args[26], pre_args[27], pre_args[28], pre_args[29], pre_args[3], pre_args[30],
                pre_args[32], pre_args[33], pre_args[34],
                np.float64(cf1), np.float64(cf2), np.float64(cf3),
                np.int32(top_lid), np.float64(rdx), np.float64(rdy), np.float64(smdiv),
                np.int32(spec_zone), np.int32(base3d),
                np.uint64(_ptr(cot_u)), np.uint64(_ptr(cot_v)),
                b_dpxy_u, b_dpxy_v,
                np.uint64(_ptr(grads_in.get(2))),
                np.uint64(_ptr(grads_in.get(21))), np.uint64(_ptr(grads_in.get(22))),
                np.uint64(_ptr(grads_in.get(23))), np.uint64(_ptr(grads_in.get(24))),
                np.uint64(_ptr(grads_in.get(25))), np.uint64(_ptr(grads_in.get(26))),
                np.uint64(_ptr(grads_in.get(27))), np.uint64(_ptr(grads_in.get(28))),
                np.uint64(_ptr(grads_in.get(29))), np.uint64(_ptr(grads_in.get(3))),
                np.uint64(_ptr(grads_in.get(30))),
            ),
        )


def jvp_acoustic_uv_substep(pre_args, tangents_in):
    xscale, yscale = float(pre_args[8]), float(pre_args[9])
    has_msf = int(pre_args[10])
    boundary_x, boundary_y = int(pre_args[11]), int(pre_args[12])
    specified, emdiv_spec_zone, save_mu = int(pre_args[13]), int(pre_args[14]), int(pre_args[15])
    nz, ny, nx = int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    moist_cq = int(pre_args[37])
    cf1, cf2, cf3 = float(pre_args[38]), float(pre_args[39]), float(pre_args[40])
    top_lid = int(pre_args[41])
    rdx, rdy, dtau, smdiv = float(pre_args[42]), float(pre_args[43]), float(pre_args[44]), float(pre_args[45])
    spec_zone, base3d = int(pre_args[46]), int(pre_args[47])

    t_keep = {k: cp.ascontiguousarray(v, dtype=cp.float64) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)

    j_u = cp.zeros(pre_args[0].shape, dtype=cp.float64)
    j_v = cp.zeros(pre_args[1].shape, dtype=cp.float64)
    j_mu_prev = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    block = 256
    ntot = nz * (ny + 1) * (nx + 1)
    _get_mod().get_function("acoustic_uv_jvp")(
        ((ntot + block - 1) // block,), (block,),
        (
            pre_args[2], pre_args[5], pre_args[31], pre_args[6], pre_args[7],
            np.float64(xscale), np.float64(yscale),
            np.int32(has_msf), np.int32(boundary_x), np.int32(boundary_y),
            np.int32(specified), np.int32(emdiv_spec_zone), np.int32(save_mu),
            np.int32(nz), np.int32(ny), np.int32(nx),
            pre_args[21], pre_args[22], pre_args[23], pre_args[24], pre_args[25],
            pre_args[26], pre_args[27], pre_args[28], pre_args[29], pre_args[3], pre_args[30],
            pre_args[32], pre_args[33], pre_args[34], pre_args[35], pre_args[36],
            np.int32(moist_cq), np.float64(cf1), np.float64(cf2), np.float64(cf3),
            np.int32(top_lid), np.float64(rdx), np.float64(rdy), np.float64(dtau), np.float64(smdiv),
            np.int32(spec_zone), np.int32(base3d),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))), np.uint64(_ptr(_t(4))),
            np.uint64(_ptr(_t(6))), np.uint64(_ptr(_t(7))),
            np.uint64(_ptr(_t(19))), np.uint64(_ptr(_t(20))),
            np.uint64(_ptr(_t(21))), np.uint64(_ptr(_t(22))),
            np.uint64(_ptr(_t(23))), np.uint64(_ptr(_t(24))), np.uint64(_ptr(_t(25))),
            np.uint64(_ptr(_t(26))), np.uint64(_ptr(_t(27))), np.uint64(_ptr(_t(28))),
            np.uint64(_ptr(_t(29))), np.uint64(_ptr(_t(30))),
            np.uint64(_ptr(_t(35))), np.uint64(_ptr(_t(36))),
            j_u, j_v, j_mu_prev,
        ),
    )
    return {0: j_u, 1: j_v, 4: j_mu_prev}
