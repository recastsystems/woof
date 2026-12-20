# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""adjoint & JVP for column-based acoustic.cu kernels:
  - advance_frame_phi_w_ring
  - advance_mu_th
  - advance_w_phi
  - advance_mu_th_msf
  - advance_w_phi_msf

bitwise deterministic (zero floating-point atomicAdd). All reverse-mode
arithmetic executes in FP64 and accumulates into float64 grads_in buffers.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from woof.ad.regional.precision import W, load_unit

_CUDA_SRC = r"""
#define G_CONST 9.81
#ifndef AC_MAX_LEV
#define AC_MAX_LEV 257
#endif

#define I3(k, j, i, ny, nx) ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (ny) * (nxs) + (size_t)(j) * (nxs) + (i))

// ============================================================================
// Shared helper: reverse of diagnose_p_level (FP64)
// ============================================================================
static __device__ __forceinline__
void diagnose_p_level_bwd(
    int k, size_t c, size_t st, int base3d,
    double ph_lo, double ph_hi,
    double th_pp_k, double mu_pp_c, double mup_c, double mub2d_c,
    double thp_k, double thb_k, double alt_k, double c2a_k,
    double rdnw_k, double c1h_k, double c2h_k,
    double bp, double bal,
    double& b_ph_lo, double& b_ph_hi,
    double& b_th_pp, double& b_mu_pp, double& b_mup, double& b_mub2d,
    double& b_thp, double& b_thb, double& b_alt, double& b_c2a)
{
    double chm = c1h_k * (mub2d_c + mup_c + mu_pp_c) + c2h_k;
    double th_ref = thb_k + thp_k;
    double inv_chm = 1.0 / chm;
    double al = -(alt_k * (c1h_k * mu_pp_c) + rdnw_k * (ph_hi - ph_lo)) * inv_chm;
#ifdef AD_SINGLE
    // Single precision: p = c2a * pn / chm with the two alt * c1h * mu_pp terms of the form below cancelled on
    // paper.  Left to single precision they cancel to their last digits, and the gradient with respect to mu_pp
    // of a frame column (what is left once they have) was 15 % off.
    double pn = alt_k * th_pp_k / th_ref + rdnw_k * (ph_hi - ph_lo);
    double pv = pn * inv_chm;
    b_c2a += bp * pv;
    double b_pn = bp * c2a_k * inv_chm;
    b_alt += b_pn * th_pp_k / th_ref;
    b_th_pp += b_pn * alt_k / th_ref;
    double b_theta = b_pn * (-alt_k * th_pp_k / (th_ref * th_ref));
    double b_dph = b_pn * rdnw_k;
    double b_mass = -bp * c2a_k * pv * inv_chm - bal * al * inv_chm;
    double sa = -bal * inv_chm;
    b_alt += sa * (c1h_k * mu_pp_c);
    b_mu_pp += sa * (alt_k * c1h_k);
    b_dph += sa * rdnw_k;
    b_ph_hi += b_dph;
    b_ph_lo += -b_dph;
    double bcs = b_mass * c1h_k;
    b_mub2d += bcs;
    b_mup += bcs;
    b_mu_pp += bcs;
    b_thp += b_theta;
    if (base3d) b_thb += b_theta;
    return;
#endif
    double num1 = alt_k * (th_pp_k - c1h_k * mu_pp_c * th_ref);
    double den1 = chm * th_ref;
    double term1 = num1 / den1;

    b_c2a += bp * (term1 - al);
    double b_term1 = bp * c2a_k;
    double b_al = bal - bp * c2a_k;

    double b_chm = 0.0;
    double b_th_ref = 0.0;

    // Reverse term1 = alt * (th_pp - c1h * mu_pp * th_ref) / (chm * th_ref)
    b_alt += b_term1 * (th_pp_k - c1h_k * mu_pp_c * th_ref) / den1;
    b_th_pp += b_term1 * alt_k / den1;
    b_mu_pp += b_term1 * (-alt_k * c1h_k * th_ref) / den1;
    b_th_ref += b_term1 * (-alt_k * th_pp_k / (chm * th_ref * th_ref));
    b_chm += b_term1 * (-term1 * inv_chm);

    // Reverse al = -(alt * c1h * mu_pp + rdnw * (ph_hi - ph_lo)) / chm
    b_chm += b_al * (-al * inv_chm);
    double s = -b_al * inv_chm;
    b_alt += s * (c1h_k * mu_pp_c);
    b_mu_pp += s * (alt_k * c1h_k);
    b_ph_hi += s * rdnw_k;
    b_ph_lo += -s * rdnw_k;

    // Reverse chm = c1h * (mub2d + mup + mu_pp) + c2h
    double bc = b_chm * c1h_k;
    b_mub2d += bc;
    b_mup += bc;
    b_mu_pp += bc;

    // Reverse th_ref = thb + thp
    b_thp += b_th_ref;
    if (base3d) b_thb += b_th_ref;
}

static __device__ __forceinline__
void diagnose_p_level_jvp(
    double ph_lo, double d_ph_lo, double ph_hi, double d_ph_hi,
    double th_pp_k, double d_th_pp,
    double mu_pp_c, double d_mu_pp,
    double mup_c, double d_mup,
    double mub2d_c, double d_mub2d,
    double thp_k, double d_thp,
    double thb_k, double d_thb,
    double alt_k, double d_alt,
    double c2a_k, double d_c2a,
    double rdnw_k, double c1h_k, double c2h_k,
    double& j_p, double& j_al)
{
    double chm = c1h_k * (mub2d_c + mup_c + mu_pp_c) + c2h_k;
    double dchm = c1h_k * (d_mub2d + d_mup + d_mu_pp);
    double th_ref = thb_k + thp_k;
    double dth_ref = d_thb + d_thp;
    double num_al = -(alt_k * (c1h_k * mu_pp_c) + rdnw_k * (ph_hi - ph_lo));
    double dnum_al = -(d_alt * (c1h_k * mu_pp_c) + alt_k * (c1h_k * d_mu_pp)
                       + rdnw_k * (d_ph_hi - d_ph_lo));
    double al = num_al / chm;
    double dal = (dnum_al * chm - num_al * dchm) / (chm * chm);

#ifdef AD_SINGLE
    // the same cancelled form as diagnose_p_level_bwd's, so that the two stay each other's transpose
    double pn = alt_k * th_pp_k / th_ref + rdnw_k * (ph_hi - ph_lo);
    double pv = pn / chm;
    double dpn = (d_alt * th_pp_k + alt_k * d_th_pp) / th_ref
               - alt_k * th_pp_k * dth_ref / (th_ref * th_ref) + rdnw_k * (d_ph_hi - d_ph_lo);
    j_al = dal;
    j_p = d_c2a * pv + c2a_k * (dpn - pv * dchm) / chm;
    return;
#endif
    double diff_t = th_pp_k - c1h_k * mu_pp_c * th_ref;
    double ddiff_t = d_th_pp - c1h_k * (d_mu_pp * th_ref + mu_pp_c * dth_ref);
    double num1 = alt_k * diff_t;
    double dnum1 = d_alt * diff_t + alt_k * ddiff_t;
    double den1 = chm * th_ref;
    double dden1 = dchm * th_ref + chm * dth_ref;
    double term1 = num1 / den1;
    double dterm1 = (dnum1 * den1 - num1 * dden1) / (den1 * den1);

    j_al = dal;
    j_p = d_c2a * (term1 - al) + c2a_k * (dterm1 - dal);
}

// ============================================================================
// 1. advance_frame_phi_w_ring: BWD + JVP (column-parallel, 0 atomicAdd!)
// ============================================================================
extern "C" __global__
void advance_frame_phi_w_ring_bwd(
    const float* __restrict__ ph_pp,
    const float* __restrict__ w_pp,
    const float* __restrict__ rph_t,
    const float* __restrict__ rw_t,
    const float* __restrict__ th_pp,
    const float* __restrict__ mup,
    const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ rmu_t,
    const float* __restrict__ php,
    const float* __restrict__ thp,
    const float* __restrict__ thb,
    const float* __restrict__ alt,
    const float* __restrict__ c2a,
    const float* __restrict__ rdnw,
    const float* __restrict__ c1h,
    const float* __restrict__ c2h,
    const float* __restrict__ c1f,
    const float* __restrict__ c2f,
    double dtau, int spec_zone, int base3d, int nested,
    int nz, int ny, int nx,
    const double* __restrict__ cot_ph,
    const double* __restrict__ cot_w,
    const double* __restrict__ cot_p,
    const double* __restrict__ cot_al,
    double* __restrict__ g_ph,
    double* __restrict__ g_w,
    double* __restrict__ g_p,
    double* __restrict__ g_al,
    double* __restrict__ g_rph_t,
    double* __restrict__ g_rw_t,
    double* __restrict__ g_th_pp,
    double* __restrict__ g_mup,
    double* __restrict__ g_mu_pp,
    double* __restrict__ g_mub2d,
    double* __restrict__ g_rmu_t,
    double* __restrict__ g_php,
    double* __restrict__ g_thp,
    double* __restrict__ g_thb,
    double* __restrict__ g_alt,
    double* __restrict__ g_c2a)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (!is_ring) {
        // Interior column: ph_pp, p_pp, al_pp untouched -> pass-through!
        for (int k = 0; k <= nz; ++k) {
            size_t tid = (size_t)k * st + c;
            if (g_ph && cot_ph) g_ph[tid] += cot_ph[tid];
        }
        for (int k = 0; k < nz; ++k) {
            size_t tid = (size_t)k * st + c;
            if (g_p && cot_p) g_p[tid] += cot_p[tid];
            if (g_al && cot_al) g_al[tid] += cot_al[tid];
        }
        // w_pp: pass-through + gather from ring columns that copied from (j, i) when !nested!
        if (g_w && cot_w) {
            int j0 = (j == spec_zone) ? 0 : j;
            int j1 = (j == ny - 1 - spec_zone) ? ny - 1 : j;
            int i0 = (i == spec_zone) ? 0 : i;
            int i1 = (i == nx - 1 - spec_zone) ? nx - 1 : i;
            for (int k = 0; k <= nz; ++k) {
                size_t tid = (size_t)k * st + c;
                double gw = cot_w[tid];
                if (!nested) {
                    for (int jj = j0; jj <= j1; ++jj) {
                        for (int ii = i0; ii <= i1; ++ii) {
                            if (jj >= spec_zone && jj < ny - spec_zone
                                && ii >= spec_zone && ii < nx - spec_zone) continue;
                            gw += cot_w[(size_t)k * st + (size_t)jj * nx + ii];
                        }
                    }
                }
                g_w[tid] += gw;
            }
        }
        return;
    }

    // Ring column!
    double mub_c = (double)mub2d[c];
    double mup_c = (double)mup[c];
    double mupp_c = (double)mu_pp[c];
    double muts = (mub_c + mup_c) + mupp_c;
    double mu_old = muts - dtau * (double)rmu_t[c];

    // Forward ph_new[0..nz]
    double ph_new[AC_MAX_LEV];
    for (int k = 0; k <= nz; ++k) {
        size_t tid = (size_t)k * st + c;
        double c1fk = (double)c1f[k], c2fk = (double)c2f[k];
        double num = c1fk * mu_old + c2fk;
        double den = c1fk * muts + c2fk;
        double ratio = num / den;
#ifdef AD_SINGLE
        // num - den is exactly -c1f dtau rmu_t: ratio - 1 is written as that, not as a difference of near ones
        ph_new[k] = (double)ph_pp[tid] + dtau * ((double)rph_t[tid]
                  - c1fk * (double)rmu_t[c] * ((double)ph_pp[tid] + (double)php[tid])) / den;
#else
        ph_new[k] = (double)ph_pp[tid] * ratio
                  + (dtau * (double)rph_t[tid]) / den
                  + (double)php[tid] * (ratio - 1.0);
#endif
    }

    // w_pp on ring: if nested, w_new = w_old + dtau * rw_t; else overwritten from interior!
    if (nested && cot_w) {
        for (int k = 0; k <= nz; ++k) {
            size_t tid = (size_t)k * st + c;
            double cw = cot_w[tid];
            if (g_w) g_w[tid] += cw;
            if (g_rw_t) g_rw_t[tid] += dtau * cw;
        }
    }

    // Reverse diagnose_p_level for k = 0..nz-1
    double bph_new[AC_MAX_LEV];
    for (int k = 0; k <= nz; ++k) {
        bph_new[k] = cot_ph ? cot_ph[(size_t)k * st + c] : 0.0;
    }

    double b_mup_c = 0.0, b_mupp_c = 0.0, b_mub_c = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t tid = (size_t)k * st + c;
        double bp = cot_p ? cot_p[tid] : 0.0;
        double bal = cot_al ? cot_al[tid] : 0.0;
        if (bp == 0.0 && bal == 0.0) continue;
        double b_thpp = 0.0, b_thp = 0.0, b_thb = 0.0, b_alt = 0.0, b_c2a = 0.0;
        double thb_k = (double)thb[base3d ? tid : (size_t)k];
        diagnose_p_level_bwd(
            k, (size_t)c, st, base3d,
            ph_new[k], ph_new[k + 1],
            (double)th_pp[tid], mupp_c, mup_c, mub_c,
            (double)thp[tid], thb_k, (double)alt[tid], (double)c2a[tid],
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            bp, bal,
            bph_new[k], bph_new[k + 1],
            b_thpp, b_mupp_c, b_mup_c, b_mub_c,
            b_thp, b_thb, b_alt, b_c2a);
        if (g_th_pp) g_th_pp[tid] += b_thpp;
        if (g_thp) g_thp[tid] += b_thp;
        if (base3d && g_thb) g_thb[tid] += b_thb;
        if (g_alt) g_alt[tid] += b_alt;
        if (g_c2a) g_c2a[tid] += b_c2a;
    }

    // Reverse frame_phi_level for k = 0..nz
    double b_mu_old = 0.0, b_muts = 0.0;
    for (int k = 0; k <= nz; ++k) {
        double bph = bph_new[k];
        if (bph == 0.0) continue;
        size_t tid = (size_t)k * st + c;
        double c1fk = (double)c1f[k], c2fk = (double)c2f[k];
        double num = c1fk * mu_old + c2fk;
        double den = c1fk * muts + c2fk;
        double inv_den = 1.0 / den;
        double ratio = num * inv_den;
        double ph0 = (double)ph_pp[tid];
        double php0 = (double)php[tid];
        double rph0 = (double)rph_t[tid];

#ifdef AD_SINGLE
        double shrink = c1fk * dtau * (double)rmu_t[c] * inv_den;         // 1 - ratio
        double tend = rph0 - c1fk * (double)rmu_t[c] * (ph0 + php0);
        if (g_ph) g_ph[tid] += bph * (1.0 - shrink);
        if (g_rph_t) g_rph_t[tid] += bph * dtau * inv_den;
        if (g_php) g_php[tid] += -bph * shrink;
        b_mu_old += c1fk * bph * (ph0 + php0) * inv_den;                  // only rmu_t's gradient reads it below
        b_muts += -c1fk * bph * dtau * tend * inv_den * inv_den;
        continue;
#endif
        if (g_ph) g_ph[tid] += bph * ratio;
        if (g_rph_t) g_rph_t[tid] += bph * dtau * inv_den;
        if (g_php) g_php[tid] += bph * (ratio - 1.0);

        double b_ratio = bph * (ph0 + php0);
        double b_num = b_ratio * inv_den;
        double b_den = (-ratio * inv_den) * b_ratio + (-dtau * rph0 * inv_den * inv_den) * bph;
        b_mu_old += c1fk * b_num;
        b_muts += c1fk * b_den;
    }

    // Reverse mu_old = muts - dtau * rmu_t, muts = mub2d + mup + mu_pp
    if (g_rmu_t) g_rmu_t[c] += -dtau * b_mu_old;
#ifndef AD_SINGLE
    b_muts += b_mu_old;                     // in single the loop above gave muts its whole share
#endif
    b_mub_c += b_muts;
    b_mup_c += b_muts;
    b_mupp_c += b_muts;

    if (g_mup) g_mup[c] += b_mup_c;
    if (g_mu_pp) g_mu_pp[c] += b_mupp_c;
    if (g_mub2d) g_mub2d[c] += b_mub_c;
}

extern "C" __global__
void advance_frame_phi_w_ring_jvp(
    const float* __restrict__ ph_pp, const float* __restrict__ w_pp,
    const float* __restrict__ rph_t, const float* __restrict__ rw_t,
    const float* __restrict__ th_pp, const float* __restrict__ mup,
    const float* __restrict__ mu_pp, const float* __restrict__ mub2d,
    const float* __restrict__ rmu_t, const float* __restrict__ php,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ alt, const float* __restrict__ c2a,
    const float* __restrict__ rdnw, const float* __restrict__ c1h,
    const float* __restrict__ c2h, const float* __restrict__ c1f,
    const float* __restrict__ c2f,
    double dtau, int spec_zone, int base3d, int nested,
    int nz, int ny, int nx,
    const double* __restrict__ d_ph, const double* __restrict__ d_w,
    const double* __restrict__ d_p, const double* __restrict__ d_al,
    const double* __restrict__ d_rph_t, const double* __restrict__ d_rw_t,
    const double* __restrict__ d_th_pp, const double* __restrict__ d_mup,
    const double* __restrict__ d_mu_pp, const double* __restrict__ d_mub2d,
    const double* __restrict__ d_rmu_t, const double* __restrict__ d_php,
    const double* __restrict__ d_thp, const double* __restrict__ d_thb,
    const double* __restrict__ d_alt, const double* __restrict__ d_c2a,
    double* __restrict__ j_ph, double* __restrict__ j_w,
    double* __restrict__ j_p, double* __restrict__ j_al)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (!is_ring) {
        for (int k = 0; k <= nz; ++k) {
            size_t tid = (size_t)k * st + c;
            j_ph[tid] = d_ph ? d_ph[tid] : 0.0;
            j_w[tid] = d_w ? d_w[tid] : 0.0;
        }
        for (int k = 0; k < nz; ++k) {
            size_t tid = (size_t)k * st + c;
            j_p[tid] = d_p ? d_p[tid] : 0.0;
            j_al[tid] = d_al ? d_al[tid] : 0.0;
        }
        return;
    }

    double mub_c = (double)mub2d[c], dmub_c = d_mub2d ? d_mub2d[c] : 0.0;
    double mup_c = (double)mup[c], dmup_c = d_mup ? d_mup[c] : 0.0;
    double mupp_c = (double)mu_pp[c], dmupp_c = d_mu_pp ? d_mu_pp[c] : 0.0;
    double muts = mub_c + mup_c + mupp_c;
    double dmuts = dmub_c + dmup_c + dmupp_c;
    double mu_old = muts - dtau * (double)rmu_t[c];
    double dmu_old = dmuts - dtau * (d_rmu_t ? d_rmu_t[c] : 0.0);

    int source_j = min(max(j, spec_zone), ny - 1 - spec_zone);
    int source_i = min(max(i, spec_zone), nx - 1 - spec_zone);
    size_t source_c = (size_t)source_j * nx + source_i;

    double ph_new[AC_MAX_LEV], dph_new[AC_MAX_LEV];
    for (int k = 0; k <= nz; ++k) {
        size_t tid = (size_t)k * st + c;
        double c1fk = (double)c1f[k], c2fk = (double)c2f[k];
        double num = c1fk * mu_old + c2fk, dnum = c1fk * dmu_old;
        double den = c1fk * muts + c2fk, dden = c1fk * dmuts;
        double ratio = num / den;
        double dratio = (dnum * den - num * dden) / (den * den);
        double ph0 = (double)ph_pp[tid], dph0 = d_ph ? d_ph[tid] : 0.0;
        double rph0 = (double)rph_t[tid], drph0 = d_rph_t ? d_rph_t[tid] : 0.0;
        double php0 = (double)php[tid], dphp0 = d_php ? d_php[tid] : 0.0;
#ifdef AD_SINGLE
        double rmu0 = (double)rmu_t[c], drmu0 = d_rmu_t ? d_rmu_t[c] : 0.0;
        double shrink = c1fk * dtau * rmu0 / den;
        double tend = rph0 - c1fk * rmu0 * (ph0 + php0);
        ph_new[k] = ph0 + dtau * tend / den;
        dph_new[k] = dph0 * (1.0 - shrink) - dphp0 * shrink
                   + dtau * (drph0 - c1fk * drmu0 * (ph0 + php0)) / den - dtau * tend * dden / (den * den);
#else
        ph_new[k] = ph0 * ratio + (dtau * rph0) / den + php0 * (ratio - 1.0);
        dph_new[k] = dph0 * ratio + ph0 * dratio
                   + (dtau * drph0 * den - dtau * rph0 * dden) / (den * den)
                   + dphp0 * (ratio - 1.0) + php0 * dratio;
#endif
        j_ph[tid] = dph_new[k];
        if (nested) {
            j_w[tid] = (d_w ? d_w[tid] : 0.0) + dtau * (d_rw_t ? d_rw_t[tid] : 0.0);
        } else {
            j_w[tid] = d_w ? d_w[(size_t)k * st + source_c] : 0.0;
        }
    }
    for (int k = 0; k < nz; ++k) {
        size_t tid = (size_t)k * st + c;
        double thb_k = (double)thb[base3d ? tid : (size_t)k];
        double dthb_k = (base3d && d_thb) ? d_thb[tid] : 0.0;
        diagnose_p_level_jvp(
            ph_new[k], dph_new[k], ph_new[k + 1], dph_new[k + 1],
            (double)th_pp[tid], d_th_pp ? d_th_pp[tid] : 0.0,
            mupp_c, dmupp_c, mup_c, dmup_c, mub_c, dmub_c,
            (double)thp[tid], d_thp ? d_thp[tid] : 0.0,
            thb_k, dthb_k,
            (double)alt[tid], d_alt ? d_alt[tid] : 0.0,
            (double)c2a[tid], d_c2a ? d_c2a[tid] : 0.0,
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            j_p[tid], j_al[tid]);
    }
}

// ============================================================================
// 2. advance_mu_th: 2-pass gather-transpose BWD + exact FP64 JVP (0 atomicAdd!)
// ============================================================================
extern "C" __global__
void advance_mu_th_bwd_p1(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup,
    const float* __restrict__ rmu_t,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mub2d,
    double rdx, double rdy, double dtau,
    int write_mudf, int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone,
    const double* __restrict__ cot_mu_pp,
    const double* __restrict__ cot_mu_pp_old,
    const double* __restrict__ cot_mudf,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ cot_th_pp_old,
    const double* __restrict__ cot_ww_pp,
    const double* __restrict__ cot_p_pp_old,
    // Column-local output gradients:
    double* __restrict__ g_mu_pp,
    double* __restrict__ g_rmu_t,
    double* __restrict__ g_mudf,
    double* __restrict__ g_th_pp,
    double* __restrict__ g_rth_t,
    double* __restrict__ g_ww_pp,
    double* __restrict__ g_p_pp,
    // Temp buffers for Pass 2 gather-transpose:
    double* __restrict__ b_dmdt_rf_buf, // (ny, nx)
    double* __restrict__ b_dvp_buf,     // (nz, ny, nx)
    double* __restrict__ b_muw_buf,     // (ny, nx)
    double* __restrict__ b_mue_buf,     // (ny, nx)
    double* __restrict__ b_mus_buf,     // (ny, nx)
    double* __restrict__ b_mun_buf,     // (ny, nx)
    double* __restrict__ b_th_vert_buf) // (nz, ny, nx)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;

    // History stores: mu_pp_old = mu_pp_in, th_pp_old = th_pp_in, p_pp_old = p_pp
    double gmu = (cot_mu_pp ? cot_mu_pp[c] : 0.0) + (cot_mu_pp_old ? cot_mu_pp_old[c] : 0.0);
    if (g_mu_pp) g_mu_pp[c] += gmu;
    if (!write_mudf && g_mudf && cot_mudf) g_mudf[c] += cot_mudf[c];

    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        if (g_th_pp) {
            g_th_pp[ci] += (cot_th_pp ? cot_th_pp[ci] : 0.0)
                         + (cot_th_pp_old ? cot_th_pp_old[ci] : 0.0);
        }
        if (g_p_pp && cot_p_pp_old) g_p_pp[ci] += cot_p_pp_old[ci];
    }

    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);
    if (is_ring) {
        // ww_pp untouched on ring -> pass-through!
        if (g_ww_pp && cot_ww_pp) {
            for (int k = 0; k <= nz; ++k) {
                size_t ci = (size_t)k * st + c;
                g_ww_pp[ci] += cot_ww_pp[ci];
            }
        }
        double b_rmu = dtau * (cot_mu_pp ? cot_mu_pp[c] : 0.0);
        for (int k = 0; k < nz; ++k) {
            size_t ci = (size_t)k * st + c;
            double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
            if (g_rth_t) g_rth_t[ci] += dtau * cth;
            b_rmu += dtau * 300.0 * (double)c1h[k] * cth;
            b_dvp_buf[ci] = 0.0;
            b_th_vert_buf[ci] = 0.0;
        }
        if (g_rmu_t) g_rmu_t[c] += b_rmu;
        b_dmdt_rf_buf[c] = 0.0;
        b_muw_buf[c] = 0.0; b_mue_buf[c] = 0.0;
        b_mus_buf[c] = 0.0; b_mun_buf[c] = 0.0;
        return;
    }

    // Interior column!
    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;

    // Forward recompute dmdt_pp and ww_pp[0..nz] in FP64
    double dvp_l[AC_MAX_LEV];
    double dmdt_pp = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        dvp_l[k] = rdx * ((double)u_pp[ue] - (double)u_pp[uw])
                 + rdy * ((double)v_pp[vn] - (double)v_pp[vs]);
        dmdt_pp += (double)dnw[k] * dvp_l[k];
    }
    double rmu = (double)rmu_t[c];
    double ww_l[AC_MAX_LEV];
    ww_l[0] = 0.0;
    double wwk = 0.0;
    for (int kk = 1; kk < nz; ++kk) {
        int k = kk - 1;
        wwk -= (double)dnw[k] * ((double)c1h[k] * (dmdt_pp + rmu) + dvp_l[k]);
        ww_l[kk] = wwk;
    }
    ww_l[nz] = 0.0;

    // Reverse th_pp[k] -> rth_t, wdtn, ww_l, t_vert
    double b_ww[AC_MAX_LEV];
    for (int kk = 0; kk <= nz; ++kk) {
        b_ww[kk] = cot_ww_pp ? cot_ww_pp[(size_t)kk * st + c] : 0.0;
    }
    for (int k = 0; k < nz; ++k) {
        b_th_vert_buf[(size_t)k * st + c] = 0.0;
    }

    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (g_rth_t) g_rth_t[ci] += dtau * cth;
        // th_pp[k] += -dtau * rdnw[k] * (wdtn[k+1] - wdtn[k])
        // So b_wdtn[kk] receives:
        //   from k = kk - 1: -dtau * rdnw[kk - 1] * cot_th[kk - 1]
        //   from k = kk:     +dtau * rdnw[kk] * cot_th[kk]
    }
    for (int kk = 1; kk < nz; ++kk) {
        double cth_dn = cot_th_pp ? cot_th_pp[(size_t)(kk - 1) * st + c] : 0.0;
        double cth_up = cot_th_pp ? cot_th_pp[(size_t)kk * st + c] : 0.0;
        double b_wdtn = -dtau * (double)rdnw[kk - 1] * cth_dn
                        + dtau * (double)rdnw[kk] * cth_up;
        double t_up = (double)thb[(size_t)kk * bstr + boff] + (double)thp[(size_t)kk * st + c];
        double t_dn = (double)thb[(size_t)(kk - 1) * bstr + boff] + (double)thp[(size_t)(kk - 1) * st + c];
        double t_face = (double)fnm[kk] * t_up + (double)fnp[kk] * t_dn;
        b_ww[kk] += b_wdtn * t_face;
        double b_tface = b_wdtn * ww_l[kk];
        b_th_vert_buf[(size_t)kk * st + c] += b_tface * (double)fnm[kk];
        b_th_vert_buf[(size_t)(kk - 1) * st + c] += b_tface * (double)fnp[kk];
    }

    // Reverse ww_l recurrence:
    // ww_l[kk] = ww_l[kk-1] - dnw[kk-1]*(c1h[kk-1]*(dmdt_pp + rmu) + dvp_l[kk-1])
    double b_mass_tend = dtau * (cot_mu_pp ? cot_mu_pp[c] : 0.0)
                       + (write_mudf && cot_mudf ? cot_mudf[c] : 0.0);
    double b_dmdt_pp = b_mass_tend;
    double b_dmdt_rf = b_mass_tend;
    double b_rmu = b_mass_tend;

    double b_wwk = 0.0;
    for (int kk = nz - 1; kk >= 1; --kk) {
        int k = kk - 1;
        b_wwk += b_ww[kk];
        double s = -b_wwk * (double)dnw[k];
        b_dmdt_pp += s * (double)c1h[k];
        b_rmu += s * (double)c1h[k];
        b_dvp_buf[(size_t)k * st + c] = s;
    }
    b_dvp_buf[(size_t)(nz - 1) * st + c] = 0.0;

    // Reverse dmdt_pp = sum_k dnw[k] * dvp_l[k]
    for (int k = 0; k < nz; ++k) {
        b_dvp_buf[(size_t)k * st + c] += b_dmdt_pp * (double)dnw[k];
    }

    // Reverse dmdt_rf = sum_k dnw[k] * dvr[k] w.r.t. muw, mue, mus, mun
    double b_muw = 0.0, b_mue = 0.0, b_mus = 0.0, b_mun = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        double w_k = b_dmdt_rf * (double)dnw[k] * (double)c1h[k];
        b_mue += w_k * rdx * (double)u[ue];
        b_muw += -w_k * rdx * (double)u[uw];
        b_mun += w_k * rdy * (double)v[vn];
        b_mus += -w_k * rdy * (double)v[vs];
    }

    if (g_rmu_t) g_rmu_t[c] += b_rmu;
    b_dmdt_rf_buf[c] = b_dmdt_rf;
    b_muw_buf[c] = b_muw;
    b_mue_buf[c] = b_mue;
    b_mus_buf[c] = b_mus;
    b_mun_buf[c] = b_mun;
}

// Pass 2a: gather into u_pp, u (1 thread per u-face (k, j, f))
extern "C" __global__
void advance_mu_th_bwd_p2_u(
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_dmdt_rf_buf,
    const double* __restrict__ b_dvp_buf,
    double* __restrict__ g_u_pp,
    double* __restrict__ g_u,
    double rdx, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_x, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nxf = nx + 1;
    size_t nu = (size_t)nz * ny * nxf;
    if (tid >= nu) return;
    int k = (int)(tid / ((size_t)ny * nxf));
    int rem = (int)(tid - (size_t)k * ny * nxf);
    int j = rem / nxf, f = rem - j * nxf;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;

    double gu_pp = 0.0, gu = 0.0;
    auto is_int = [&](int jj, int ii) {
        return ii >= spec_zone && ii < nx - spec_zone && jj >= spec_zone && jj < ny - spec_zone;
    };

    // Column (j, f) reads face f as uw
    if (f < nx && is_int(j, f)) {
        size_t c = (size_t)j * nx + f;
        size_t ci = (size_t)k * st + c;
        int im = open_x ? max(f - 1, 0) : (f - 1 + nx) % nx;
        size_t cw = (size_t)j * nx + im;
        gu_pp += -rdx * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_im = (double)thb[(size_t)k * bstr + (base3d ? cw : 0)] + (double)thp[(size_t)k * st + cw];
            // th_pp += -dtau * hx, hx has -0.5*rdx * u_pp[uw] * (t_c + t_im)
            gu_pp += (+0.5 * dtau * rdx * (t_c + t_im)) * cth;
        }
        double muw = 0.5 * (((double)mub2d[cw] + (double)mup[cw]) + ((double)mub2d[c] + (double)mup[c]));
        gu += b_dmdt_rf_buf[c] * (double)dnw[k] * (-rdx * ((double)c1h[k] * muw + (double)c2h[k]));
    }
    // Column (j, f - 1) reads face f as ue
    if (f > 0 && is_int(j, f - 1)) {
        int i = f - 1;
        size_t c = (size_t)j * nx + i;
        size_t ci = (size_t)k * st + c;
        int ip = open_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        size_t ce = (size_t)j * nx + ip;
        gu_pp += +rdx * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_ip = (double)thb[(size_t)k * bstr + (base3d ? ce : 0)] + (double)thp[(size_t)k * st + ce];
            // hx has +0.5*rdx * u_pp[ue] * (t_ip + t_c)
            gu_pp += (-0.5 * dtau * rdx * (t_ip + t_c)) * cth;
        }
        double mue = 0.5 * (((double)mub2d[c] + (double)mup[c]) + ((double)mub2d[ce] + (double)mup[ce]));
        gu += b_dmdt_rf_buf[c] * (double)dnw[k] * (+rdx * ((double)c1h[k] * mue + (double)c2h[k]));
    }
    if (g_u_pp) g_u_pp[tid] += gu_pp;
    if (g_u) g_u[tid] += gu;
}

// Pass 2b: gather into v_pp, v (1 thread per v-face (k, g, i))
extern "C" __global__
void advance_mu_th_bwd_p2_v(
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_dmdt_rf_buf,
    const double* __restrict__ b_dvp_buf,
    double* __restrict__ g_v_pp,
    double* __restrict__ g_v,
    double rdy, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_y, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1;
    size_t nv = (size_t)nz * nyf * nx;
    if (tid >= nv) return;
    int k = (int)(tid / ((size_t)nyf * nx));
    int rem = (int)(tid - (size_t)k * nyf * nx);
    int g = rem / nx, i = rem - g * nx;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;

    double gv_pp = 0.0, gv = 0.0;
    auto is_int = [&](int jj, int ii) {
        return ii >= spec_zone && ii < nx - spec_zone && jj >= spec_zone && jj < ny - spec_zone;
    };

    // Column (g, i) reads face g as vs
    if (g < ny && is_int(g, i)) {
        size_t c = (size_t)g * nx + i;
        size_t ci = (size_t)k * st + c;
        int jm = open_y ? max(g - 1, 0) : (g - 1 + ny) % ny;
        size_t cs = (size_t)jm * nx + i;
        gv_pp += -rdy * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_jm = (double)thb[(size_t)k * bstr + (base3d ? cs : 0)] + (double)thp[(size_t)k * st + cs];
            gv_pp += (+0.5 * dtau * rdy * (t_c + t_jm)) * cth;
        }
        double mus = 0.5 * (((double)mub2d[cs] + (double)mup[cs]) + ((double)mub2d[c] + (double)mup[c]));
        gv += b_dmdt_rf_buf[c] * (double)dnw[k] * (-rdy * ((double)c1h[k] * mus + (double)c2h[k]));
    }
    // Column (g - 1, i) reads face g as vn
    if (g > 0 && is_int(g - 1, i)) {
        int j = g - 1;
        size_t c = (size_t)j * nx + i;
        size_t ci = (size_t)k * st + c;
        int jp = open_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        size_t cn = (size_t)jp * nx + i;
        gv_pp += +rdy * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_jp = (double)thb[(size_t)k * bstr + (base3d ? cn : 0)] + (double)thp[(size_t)k * st + cn];
            gv_pp += (-0.5 * dtau * rdy * (t_jp + t_c)) * cth;
        }
        double mun = 0.5 * (((double)mub2d[c] + (double)mup[c]) + ((double)mub2d[cn] + (double)mup[cn]));
        gv += b_dmdt_rf_buf[c] * (double)dnw[k] * (+rdy * ((double)c1h[k] * mun + (double)c2h[k]));
    }
    if (g_v_pp) g_v_pp[tid] += gv_pp;
    if (g_v) g_v[tid] += gv;
}

// Pass 2c: gather into mup, mub2d (1 thread per column c)
extern "C" __global__
void advance_mu_th_bwd_p2_mu(
    const double* __restrict__ b_muw, const double* __restrict__ b_mue,
    const double* __restrict__ b_mus, const double* __restrict__ b_mun,
    double* __restrict__ g_mup, double* __restrict__ g_mub2d,
    int ny, int nx, int open_x, int open_y, int spec_zone)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c - j * nx;

    int cand_j[5] = { j, j, j, (j - 1 + ny) % ny, (j + 1) % ny };
    int cand_i[5] = { i, (i - 1 + nx) % nx, (i + 1) % nx, i, i };
    double gm = 0.0;
    for (int m = 0; m < 5; ++m) {
        int jj = cand_j[m], ii = cand_i[m];
        // Deduplicate if ny==1 or nx==1
        bool dup = false;
        for (int p = 0; p < m; ++p) if (cand_j[p] == jj && cand_i[p] == ii) dup = true;
        if (dup) continue;
        if (ii < spec_zone || ii >= nx - spec_zone || jj < spec_zone || jj >= ny - spec_zone) continue;
        size_t c2 = (size_t)jj * nx + ii;
        int ip2 = open_x ? min(ii + 1, nx - 1) : (ii + 1) % nx;
        int im2 = open_x ? max(ii - 1, 0)      : (ii - 1 + nx) % nx;
        int jp2 = open_y ? min(jj + 1, ny - 1) : (jj + 1) % ny;
        int jm2 = open_y ? max(jj - 1, 0)      : (jj - 1 + ny) % ny;
        size_t cw2 = (size_t)jj * nx + im2, ce2 = (size_t)jj * nx + ip2;
        size_t cs2 = (size_t)jm2 * nx + ii, cn2 = (size_t)jp2 * nx + ii;
        if ((size_t)c == c2) gm += 0.5 * (b_muw[c2] + b_mue[c2] + b_mus[c2] + b_mun[c2]);
        if ((size_t)c == cw2) gm += 0.5 * b_muw[c2];
        if ((size_t)c == ce2) gm += 0.5 * b_mue[c2];
        if ((size_t)c == cs2) gm += 0.5 * b_mus[c2];
        if ((size_t)c == cn2) gm += 0.5 * b_mun[c2];
    }
    if (g_mup) g_mup[c] += gm;
    if (g_mub2d) g_mub2d[c] += gm;
}

// Pass 2d: gather into thp (and thb if base3d) (1 thread per cell (k, j, i))
extern "C" __global__
void advance_mu_th_bwd_p2_th(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_th_vert_buf,
    double* __restrict__ g_thp, double* __restrict__ g_thb,
    double rdx, double rdy, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ncell = (size_t)nz * ny * nx;
    if (tid >= ncell) return;
    int k = (int)(tid / ((size_t)ny * nx));
    int rem = (int)(tid - (size_t)k * ny * nx);
    int j = rem / nx, i = rem - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;
    size_t c = (size_t)j * nx + i;

    double gt = b_th_vert_buf[tid];
    if (cot_th_pp != nullptr) {
        int cand_j[5] = { j, j, j, (j - 1 + ny) % ny, (j + 1) % ny };
        int cand_i[5] = { i, (i - 1 + nx) % nx, (i + 1) % nx, i, i };
        for (int m = 0; m < 5; ++m) {
            int jj = cand_j[m], ii = cand_i[m];
            bool dup = false;
            for (int p = 0; p < m; ++p) if (cand_j[p] == jj && cand_i[p] == ii) dup = true;
            if (dup) continue;
            if (ii < spec_zone || ii >= nx - spec_zone || jj < spec_zone || jj >= ny - spec_zone) continue;
            size_t c2 = (size_t)jj * nx + ii;
            double bh = -dtau * cot_th_pp[(size_t)k * st + c2];
            if (bh == 0.0) continue;
            int ip2 = open_x ? min(ii + 1, nx - 1) : (ii + 1) % nx;
            int im2 = open_x ? max(ii - 1, 0)      : (ii - 1 + nx) % nx;
            int jp2 = open_y ? min(jj + 1, ny - 1) : (jj + 1) % ny;
            int jm2 = open_y ? max(jj - 1, 0)      : (jj - 1 + ny) % ny;
            size_t cw2 = (size_t)jj * nx + im2, ce2 = (size_t)jj * nx + ip2;
            size_t cs2 = (size_t)jm2 * nx + ii, cn2 = (size_t)jp2 * nx + ii;
            double ue = (double)u_pp[I3S(k, jj, ii + 1, ny, nxf)];
            double uw = (double)u_pp[I3S(k, jj, ii, ny, nxf)];
            double vn = (double)v_pp[I3S(k, jj + 1, ii, ny + 1, nx)];
            double vs = (double)v_pp[I3S(k, jj, ii, ny + 1, nx)];
            // hx = 0.5*rdx*(ue*(t_ip+t_c) - uw*(t_c+t_im))
            // hy = 0.5*rdy*(vn*(t_jp+t_c) - vs*(t_c+t_jm))
            if (c == c2)  gt += bh * (0.5 * rdx * (ue - uw) + 0.5 * rdy * (vn - vs));
            if (c == ce2) gt += bh * (0.5 * rdx * ue);
            if (c == cw2) gt += bh * (-0.5 * rdx * uw);
            if (c == cn2) gt += bh * (0.5 * rdy * vn);
            if (c == cs2) gt += bh * (-0.5 * rdy * vs);
        }
    }
    if (g_thp) g_thp[tid] += gt;
    if (base3d && g_thb) g_thb[tid] += gt;
}

// Exact FP64 JVP for advance_mu_th
extern "C" __global__
void advance_mu_th_jvp(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup, const float* __restrict__ rmu_t,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mub2d,
    double rdx, double rdy, double dtau,
    int write_mudf, int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_u, const double* __restrict__ d_v,
    const double* __restrict__ d_mup, const double* __restrict__ d_mu_pp,
    const double* __restrict__ d_rmu_t, const double* __restrict__ d_mudf,
    const double* __restrict__ d_thp, const double* __restrict__ d_thb,
    const double* __restrict__ d_th_pp, const double* __restrict__ d_rth_t,
    const double* __restrict__ d_ww_pp, const double* __restrict__ d_p_pp,
    const double* __restrict__ d_mub2d,
    double* __restrict__ j_mu_pp, double* __restrict__ j_mu_pp_old,
    double* __restrict__ j_mudf, double* __restrict__ j_th_pp,
    double* __restrict__ j_th_pp_old, double* __restrict__ j_ww_pp,
    double* __restrict__ j_p_pp_old)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;

    j_mu_pp_old[c] = d_mu_pp ? d_mu_pp[c] : 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        j_th_pp_old[ci] = d_th_pp ? d_th_pp[ci] : 0.0;
        j_p_pp_old[ci] = d_p_pp ? d_p_pp[ci] : 0.0;
    }

    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);
    if (is_ring) {
        double drmu = d_rmu_t ? d_rmu_t[c] : 0.0;
        j_mudf[c] = write_mudf ? 0.0 : (d_mudf ? d_mudf[c] : 0.0);
        j_mu_pp[c] = (d_mu_pp ? d_mu_pp[c] : 0.0) + dtau * drmu;
        for (int k = 0; k < nz; ++k) {
            size_t ci = (size_t)k * st + c;
            j_th_pp[ci] = (d_th_pp ? d_th_pp[ci] : 0.0)
                        + dtau * ((d_rth_t ? d_rth_t[ci] : 0.0) + 300.0 * (double)c1h[k] * drmu);
        }
        for (int k = 0; k <= nz; ++k) {
            size_t ci = (size_t)k * st + c;
            j_ww_pp[ci] = d_ww_pp ? d_ww_pp[ci] : 0.0;
        }
        return;
    }

    int ip = open_x ? min(i + 1, nx - 1) : (i + 1) % nx;
    int im = open_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
    int jp = open_y ? min(j + 1, ny - 1) : (j + 1) % ny;
    int jm = open_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
    size_t cw = (size_t)j * nx + im, ce = (size_t)j * nx + ip;
    size_t cs = (size_t)jm * nx + i, cn = (size_t)jp * nx + i;
    size_t bstr = base3d ? st : 1;

    auto mval = [&](size_t idx) { return (double)mub2d[idx] + (double)mup[idx]; };
    auto dmval = [&](size_t idx) { return (d_mub2d ? d_mub2d[idx] : 0.0) + (d_mup ? d_mup[idx] : 0.0); };
    double muw = 0.5 * (mval(cw) + mval(c)), dmuw = 0.5 * (dmval(cw) + dmval(c));
    double mue = 0.5 * (mval(c) + mval(ce)), dmue = 0.5 * (dmval(c) + dmval(ce));
    double mus = 0.5 * (mval(cs) + mval(c)), dmus = 0.5 * (dmval(cs) + dmval(c));
    double mun = 0.5 * (mval(c) + mval(cn)), dmun = 0.5 * (dmval(c) + dmval(cn));

    double dvp_l[AC_MAX_LEV], ddvp_l[AC_MAX_LEV];
    double dmdt_pp = 0.0, ddmdt_pp = 0.0, ddmdt_rf = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        dvp_l[k] = rdx * ((double)u_pp[ue] - (double)u_pp[uw])
                 + rdy * ((double)v_pp[vn] - (double)v_pp[vs]);
        ddvp_l[k] = rdx * ((d_u_pp ? d_u_pp[ue] - d_u_pp[uw] : 0.0))
                  + rdy * ((d_v_pp ? d_v_pp[vn] - d_v_pp[vs] : 0.0));
        double c1k = (double)c1h[k], c2k = (double)c2h[k];
        double ddvr = rdx * (c1k * dmue * (double)u[ue] + (c1k * mue + c2k) * (d_u ? d_u[ue] : 0.0)
                           - c1k * dmuw * (double)u[uw] - (c1k * muw + c2k) * (d_u ? d_u[uw] : 0.0))
                    + rdy * (c1k * dmun * (double)v[vn] + (c1k * mun + c2k) * (d_v ? d_v[vn] : 0.0)
                           - c1k * dmus * (double)v[vs] - (c1k * mus + c2k) * (d_v ? d_v[vs] : 0.0));
        dmdt_pp += (double)dnw[k] * dvp_l[k];
        ddmdt_pp += (double)dnw[k] * ddvp_l[k];
        ddmdt_rf += (double)dnw[k] * ddvr;
    }
    double drmu = d_rmu_t ? d_rmu_t[c] : 0.0;
    double dmass = ddmdt_pp + ddmdt_rf + drmu;
    j_mudf[c] = write_mudf ? dmass : (d_mudf ? d_mudf[c] : 0.0);
    j_mu_pp[c] = (d_mu_pp ? d_mu_pp[c] : 0.0) + dtau * dmass;

    double ww_l[AC_MAX_LEV], dww_l[AC_MAX_LEV];
    ww_l[0] = 0.0; dww_l[0] = 0.0; j_ww_pp[c] = 0.0;
    double wwk = 0.0, dwwk = 0.0;
    for (int kk = 1; kk < nz; ++kk) {
        int k = kk - 1;
        wwk -= (double)dnw[k] * ((double)c1h[k] * (dmdt_pp + (double)rmu_t[c]) + dvp_l[k]);
        dwwk -= (double)dnw[k] * ((double)c1h[k] * (ddmdt_pp + drmu) + ddvp_l[k]);
        ww_l[kk] = wwk; dww_l[kk] = dwwk;
        j_ww_pp[(size_t)kk * st + c] = dwwk;
    }
    ww_l[nz] = 0.0; dww_l[nz] = 0.0; j_ww_pp[(size_t)nz * st + c] = 0.0;

    auto tval = [&](int kk, size_t col) {
        return (double)thb[(size_t)kk * bstr + (base3d ? col : 0)] + (double)thp[(size_t)kk * st + col];
    };
    auto dtval = [&](int kk, size_t col) {
        return ((base3d && d_thb) ? d_thb[(size_t)kk * st + col] : 0.0)
             + (d_thp ? d_thp[(size_t)kk * st + col] : 0.0);
    };

    double dwdtn_k = 0.0;
    for (int k = 0; k < nz; ++k) {
        double dwdtn_kp1 = 0.0;
        if (k + 1 < nz) {
            double tf = (double)fnm[k + 1] * tval(k + 1, c) + (double)fnp[k + 1] * tval(k, c);
            double dtf = (double)fnm[k + 1] * dtval(k + 1, c) + (double)fnp[k + 1] * dtval(k, c);
            dwdtn_kp1 = dww_l[k + 1] * tf + ww_l[k + 1] * dtf;
        }
        double t_c = tval(k, c), dt_c = dtval(k, c);
        double t_ip = tval(k, ce), dt_ip = dtval(k, ce);
        double t_im = tval(k, cw), dt_im = dtval(k, cw);
        double t_jp = tval(k, cn), dt_jp = dtval(k, cn);
        double t_jm = tval(k, cs), dt_jm = dtval(k, cs);
        size_t ue = I3S(k, j, i + 1, ny, nxf), uw = I3S(k, j, i, ny, nxf);
        size_t vn = I3S(k, j + 1, i, ny + 1, nx), vs = I3S(k, j, i, ny + 1, nx);
        double dhx = 0.5 * rdx * (
            (d_u_pp ? d_u_pp[ue] : 0.0) * (t_ip + t_c) + (double)u_pp[ue] * (dt_ip + dt_c)
          - (d_u_pp ? d_u_pp[uw] : 0.0) * (t_c + t_im) - (double)u_pp[uw] * (dt_c + dt_im));
        double dhy = 0.5 * rdy * (
            (d_v_pp ? d_v_pp[vn] : 0.0) * (t_jp + t_c) + (double)v_pp[vn] * (dt_jp + dt_c)
          - (d_v_pp ? d_v_pp[vs] : 0.0) * (t_c + t_jm) - (double)v_pp[vs] * (dt_c + dt_jm));
        size_t ci = (size_t)k * st + c;
        j_th_pp[ci] = (d_th_pp ? d_th_pp[ci] : 0.0)
                    + dtau * ((d_rth_t ? d_rth_t[ci] : 0.0)
                              - (dhx + dhy + (double)rdnw[k] * (dwdtn_kp1 - dwdtn_k)));
        dwdtn_k = dwdtn_kp1;
    }
}

// ============================================================================
// 3. advance_w_phi: 2-pass exact transpose Thomas BWD + FP64 JVP (0 atomicAdd!)
// ============================================================================
extern "C" __global__
void advance_w_phi_bwd_p1(
    const float* __restrict__ w_pp, const float* __restrict__ ph_pp,
    const float* __restrict__ rw_t, const float* __restrict__ rph_t,
    const float* __restrict__ ww_pp,
    const float* __restrict__ mu_pp, const float* __restrict__ mu_pp_old,
    const float* __restrict__ th_pp, const float* __restrict__ th_pp_old,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ alt, const float* __restrict__ c2a,
    const float* __restrict__ a, const float* __restrict__ alpha,
    const float* __restrict__ gam,
    const float* __restrict__ mup,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ w_ref, const float* __restrict__ ht,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    double dtau, double epssm, double dampmag, double zdamp,
    int boundary_x, int boundary_y, int spec_zone, int base3d, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ cot_w,
    const double* __restrict__ cot_ph,
    const double* __restrict__ cot_p,
    const double* __restrict__ cot_al,
    // Column-local output gradients:
    double* __restrict__ g_w, double* __restrict__ g_ph,
    double* __restrict__ g_rw_t, double* __restrict__ g_rph_t,
    double* __restrict__ g_ww_pp,
    double* __restrict__ g_mu_pp, double* __restrict__ g_mu_pp_old,
    double* __restrict__ g_th_pp, double* __restrict__ g_th_pp_old,
    double* __restrict__ g_thp, double* __restrict__ g_thb,
    double* __restrict__ g_php, double* __restrict__ g_phb,
    double* __restrict__ g_alt, double* __restrict__ g_c2a,
    double* __restrict__ g_a, double* __restrict__ g_alpha,
    double* __restrict__ g_gam, double* __restrict__ g_mup,
    double* __restrict__ g_w_ref, double* __restrict__ g_mub2d,
    double* __restrict__ g_cqw,
    double* __restrict__ g_p, double* __restrict__ g_al,
    // Temp output for Pass 2 kinematic BC gather:
    double* __restrict__ bw_bc_buf)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (is_ring) {
        for (int k = 0; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            if (g_w && cot_w) g_w[f] += cot_w[f];
            if (g_ph && cot_ph) g_ph[f] += cot_ph[f];
        }
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + c;
            if (g_p && cot_p) g_p[h] += cot_p[h];
            if (g_al && cot_al) g_al[h] += cot_al[h];
        }
        bw_bc_buf[c] = 0.0;
        return;
    }

    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mub_c = (double)mub2d[c];
    double mup_c = (double)mup[c];
    double mupp_c = (double)mu_pp[c];
    double mupp_old_c = (double)mu_pp_old[c];
    double mut = mub_c + mup_c;
    double muts = mut + mupp_c;
    double muave = 0.5 * ((1.0 + epssm) * mupp_c + (1.0 - epssm) * mupp_old_c);

    // ---- Forward pass in FP64 ----
    double rhs_raw[AC_MAX_LEV], rhs[AC_MAX_LEV];
    rhs[0] = 0.0; rhs_raw[0] = 0.0;
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        rhs_raw[k] = dtau * ((double)rph_t[f] + 0.5 * G_CONST * (1.0 - epssm) * (double)w_pp[f]);
    }
    double wd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) {
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[(size_t)m * st + c];
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[(size_t)(m + 1) * st + c];
        wd[m] = 0.5 * ((double)ww_pp[(size_t)(m + 1) * st + c] + (double)ww_pp[(size_t)m * st + c])
              * (double)rdnw[m] * (ph_hi - ph_lo);
    }
    for (int k = 1; k < nz; ++k) {
        rhs_raw[k] -= dtau * ((double)fnm[k] * wd[k] + (double)fnp[k] * wd[k - 1]);
    }
    for (int k = 1; k <= nz; ++k) {
        rhs[k] = (double)ph_pp[(size_t)k * st + c] + rhs_raw[k] / ((double)c1f[k] * mut + (double)c2f[k]);
    }
    if (top_lid) rhs[nz] = 0.0;

    // Kinematic terrain lower BC
    double w_bc;
    {
        int ip = boundary_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        int im = boundary_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
        int jp = boundary_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        int jm = boundary_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
        int nxf = nx + 1;
        size_t cip = (size_t)j * nx + ip, cim = (size_t)j * nx + im;
        size_t cjp = (size_t)jp * nx + i, cjm = (size_t)jm * nx + i;
        double ue = cf1 * (double)u_pp[I3S(0, j, i + 1, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, j, i + 1, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, j, i + 1, ny, nxf)];
        double uw = cf1 * (double)u_pp[I3S(0, j, i, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, j, i, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, j, i, ny, nxf)];
        double vn = cf1 * (double)v_pp[I3S(0, j + 1, i, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, j + 1, i, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, j + 1, i, ny + 1, nx)];
        double vs = cf1 * (double)v_pp[I3S(0, j, i, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, j, i, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, j, i, ny + 1, nx)];
        w_bc = 0.5 * rdy * (((double)ht[cjp] - (double)ht[c]) * vn + ((double)ht[c] - (double)ht[cjm]) * vs)
             + 0.5 * rdx * (((double)ht[cip] - (double)ht[c]) * ue + ((double)ht[c] - (double)ht[cim]) * uw);
    }

    // t2[0..nz-1]
    double t2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        t2[k] = 0.5 * ((1.0 + epssm) * (double)th_pp[h] + (1.0 - epssm) * (double)th_pp_old[h])
              / (chm_s * th_ref);
    }

    // Forcing rows w_rhs[0..nz]
    double w_rhs[AC_MAX_LEV];
    w_rhs[0] = w_bc;
    for (int k = 1; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        size_t hm = h - st;
        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k])
                      + (1.0 - epssm) * ((double)ph_pp[(size_t)(k + 1) * st + c] - (double)ph_pp[h]);
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1])
                      + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double cq = moist_cq ? (double)cqw[h] : 1.0;
        double pg = 0.5 * dtau * G_CONST * (double)rdn[k]
                  * ((double)c2a[h] * (double)rdnw[k] / ((double)c1h[k] * mut + (double)c2h[k]) * dph_up
                     - (double)c2a[hm] * (double)rdnw[k - 1] / ((double)c1h[k - 1] * mut + (double)c2h[k - 1]) * dph_dn);
        double buoy = dtau * G_CONST * ((double)rdn[k] * ((double)c2a[h] * (double)alt[h] * t2[k]
                                                          - (double)c2a[hm] * (double)alt[hm] * t2[k - 1])
                                        - (double)c1f[k] * muave);
        w_rhs[k] = (double)w_pp[h] + dtau * (double)rw_t[h] + cq * pg + buoy;
    }
    if (top_lid) {
        w_rhs[nz] = 0.0;
    } else {
        size_t h = (size_t)(nz - 1) * st + c;
        size_t f = (size_t)nz * st + c;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1])
                      + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        w_rhs[nz] = (double)w_pp[f] + dtau * (double)rw_t[f]
                  - dtau * G_CONST * (double)c2a[h] * (double)rdnw[nz - 1] * (double)rdnw[nz - 1]
                    / ((double)c1h[nz - 1] * mut + (double)c2h[nz - 1]) * dph_dn
                  - dtau * G_CONST * (2.0 * (double)rdnw[nz - 1] * (double)c2a[h] * (double)alt[h] * t2[nz - 1]
                                      + (double)c1f[nz] * muave);
    }

    // Thomas solve
    double w_fwd[AC_MAX_LEV], w_sol[AC_MAX_LEV], w_dmp[AC_MAX_LEV];
    w_fwd[0] = w_rhs[0];
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        w_fwd[k] = (w_rhs[k] - (double)a[f] * w_fwd[k - 1]) * (double)alpha[f];
    }
    w_sol[nz] = w_fwd[nz];
    for (int k = nz - 1; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        w_sol[k] = w_fwd[k] - (double)gam[f] * w_sol[k + 1];
    }
    w_sol[0] = w_fwd[0];

    // Damper
    w_dmp[0] = w_sol[0];
    double htop = 0.0, hbot = 0.0;
    if (dampmag > 0.0) {
        htop = ((double)phb[(size_t)nz * bstr + boff] + (double)php[(size_t)nz * st + c]) / G_CONST;
        hbot = htop - zdamp;
    }
    for (int k = 1; k <= nz; ++k) {
        w_dmp[k] = w_sol[k];
        if (dampmag > 0.0) {
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[(size_t)k * st + c]) / G_CONST;
            if (hk >= hbot) {
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double sn = sin(ang);
                double dw = dampmag * sn * sn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k];
                size_t f = (size_t)k * st + c;
                w_dmp[k] = (w_sol[k] - dw * cfm * (double)w_ref[f]) / (1.0 + dw);
            }
        }
    }

    // phi'' update
    double ph_new[AC_MAX_LEV];
    ph_new[0] = (double)ph_pp[c];
    for (int k = 1; k <= nz; ++k) {
        ph_new[k] = rhs[k] + 0.5 * dtau * G_CONST * (1.0 + epssm) * w_dmp[k]
                           / ((double)c1f[k] * muts + (double)c2f[k]);
    }

    // ---- Reverse pass in FP64 ----
    double bw[AC_MAX_LEV], bph_new[AC_MAX_LEV], brhs[AC_MAX_LEV];
    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        bw[k] = cot_w ? cot_w[f] : 0.0;
        bph_new[k] = cot_ph ? cot_ph[f] : 0.0;
        brhs[k] = 0.0;
    }

    double b_mup_c = 0.0, b_mub_c = 0.0, b_mupp_c = 0.0;
    double b_mut = 0.0, b_muts = 0.0, b_muave = 0.0;

    // 1. Reverse diagnose_p_column
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double bp = cot_p ? cot_p[h] : 0.0;
        double bal = cot_al ? cot_al[h] : 0.0;
        if (bp == 0.0 && bal == 0.0) continue;
        double b_thpp = 0.0, b_thp_l = 0.0, b_thb_l = 0.0, b_alt_l = 0.0, b_c2a_l = 0.0;
        double thb_k = (double)thb[(size_t)k * bstr + boff];
        diagnose_p_level_bwd(
            k, (size_t)c, st, base3d,
            ph_new[k], ph_new[k + 1],
            (double)th_pp[h], mupp_c, mup_c, mub_c,
            (double)thp[h], thb_k, (double)alt[h], (double)c2a[h],
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            bp, bal,
            bph_new[k], bph_new[k + 1],
            b_thpp, b_mupp_c, b_mup_c, b_mub_c,
            b_thp_l, b_thb_l, b_alt_l, b_c2a_l);
        if (g_th_pp) g_th_pp[h] += b_thpp;
        if (g_thp) g_thp[h] += b_thp_l;
        if (base3d && g_thb) g_thb[h] += b_thb_l;
        if (g_alt) g_alt[h] += b_alt_l;
        if (g_c2a) g_c2a[h] += b_c2a_l;
    }

    // ph_new[0] = ph_pp[0] (untouched surface phi)
    if (g_ph) g_ph[c] += bph_new[0];

    // 2. Reverse ph_new[1..nz] = rhs[k] + coef * w_dmp[k] / (c1f[k]*muts + c2f[k])
    double ph_coef = 0.5 * dtau * G_CONST * (1.0 + epssm);
    for (int k = 1; k <= nz; ++k) {
        double bph = bph_new[k];
        brhs[k] += bph;
        double cfms = (double)c1f[k] * muts + (double)c2f[k];
        bw[k] += bph * ph_coef / cfms;
        b_muts += bph * (-ph_coef * w_dmp[k] * (double)c1f[k] / (cfms * cfms));
    }

    // 3. Reverse damper
    if (dampmag > 0.0) {
        double b_htop_total = 0.0;
        for (int k = 1; k <= nz; ++k) {
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[(size_t)k * st + c]) / G_CONST;
            if (hk >= hbot) {
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double sn = sin(ang);
                double dw = dampmag * sn * sn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k];
                size_t f = (size_t)k * st + c;
                double wr = (double)w_ref[f];
                double bw_out = bw[k];
                double inv1p = 1.0 / (1.0 + dw);
                bw[k] = bw_out * inv1p;
                if (g_w_ref) g_w_ref[f] += -bw_out * dw * cfm * inv1p;
                b_mut += -bw_out * dw * wr * inv1p * (double)c1f[k];
                double b_dw = bw_out * (-cfm * wr - w_dmp[k]) * inv1p;
                double b_sn = b_dw * (2.0 * dampmag * sn);
                double b_hdiff = b_sn * cos(ang) * (1.5707963267948966 / zdamp);
                double b_hk = b_hdiff / G_CONST;
                if (g_php) g_php[f] += b_hk;
                if (base3d && g_phb) g_phb[f] += b_hk;
                b_htop_total -= b_hk;
            }
        }
        size_t ftop = (size_t)nz * st + c;
        if (g_php) g_php[ftop] += b_htop_total;
        if (base3d && g_phb) g_phb[ftop] += b_htop_total;
    }

    // 4. Reverse Thomas solve (EXACT transpose!)
    // Reverse back-substitution: w_sol[k] = w_fwd[k] - gam[k] * w_sol[k+1]
    for (int k = 1; k <= nz - 1; ++k) {
        size_t f = (size_t)k * st + c;
        if (g_gam) g_gam[f] += -w_sol[k + 1] * bw[k];
        bw[k + 1] += -(double)gam[f] * bw[k];
    }
    // Reverse forward-substitution: w_fwd[k] = (w_rhs[k] - a[k]*w_fwd[k-1]) * alpha[k]
    double bw_rhs[AC_MAX_LEV];
    for (int k = nz; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        if (g_alpha) g_alpha[f] += (w_rhs[k] - (double)a[f] * w_fwd[k - 1]) * bw[k];
        double tmp = (double)alpha[f] * bw[k];
        bw_rhs[k] = tmp;
        if (g_a) g_a[f] += -w_fwd[k - 1] * tmp;
        bw[k - 1] += -(double)a[f] * tmp;
    }
    bw_bc_buf[c] = bw[0]; // save for Pass 2 kinematic BC gather!

    // 5. Reverse forcing rows (top nz, then 1..nz-1)
    double bt2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) bt2[k] = 0.0;

    if (!top_lid) {
        double bwr = bw_rhs[nz];
        size_t h = (size_t)(nz - 1) * st + c;
        size_t f = (size_t)nz * st + c;
        if (g_w) g_w[f] += bwr;
        if (g_rw_t) g_rw_t[f] += bwr * dtau;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1])
                      + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double coef = -dtau * G_CONST * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        if (g_c2a) g_c2a[h] += bwr * (coef / chm * dph_dn - dtau * G_CONST * 2.0 * (double)rdnw[nz - 1] * (double)alt[h] * t2[nz - 1]);
        b_mut += bwr * (-coef * (double)c2a[h] * dph_dn * (double)c1h[nz - 1] / (chm * chm));
        double b_dph_dn = bwr * coef * (double)c2a[h] / chm;
        brhs[nz] += b_dph_dn * (1.0 + epssm);
        brhs[nz - 1] -= b_dph_dn * (1.0 + epssm);
        if (g_ph) {
            g_ph[f] += b_dph_dn * (1.0 - epssm);
            g_ph[h] -= b_dph_dn * (1.0 - epssm);
        }
        double b_buoy_t = -bwr * dtau * G_CONST * 2.0 * (double)rdnw[nz - 1];
        if (g_alt) g_alt[h] += b_buoy_t * (double)c2a[h] * t2[nz - 1];
        bt2[nz - 1] += b_buoy_t * (double)c2a[h] * (double)alt[h];
        b_muave += -bwr * dtau * G_CONST * (double)c1f[nz];
    }

    for (int k = 1; k < nz; ++k) {
        double bwr = bw_rhs[k];
        if (bwr == 0.0) continue;
        size_t h = (size_t)k * st + c;
        size_t hm = h - st;
        size_t hp = h + st;
        if (g_w) g_w[h] += bwr;
        if (g_rw_t) g_rw_t[h] += bwr * dtau;

        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k])
                      + (1.0 - epssm) * ((double)ph_pp[hp] - (double)ph_pp[h]);
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1])
                      + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double chm_k = (double)c1h[k] * mut + (double)c2h[k];
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double t_up = (double)c2a[h] * (double)rdnw[k] / chm_k * dph_up;
        double t_dn = (double)c2a[hm] * (double)rdnw[k - 1] / chm_km * dph_dn;
        double pg_coef = 0.5 * dtau * G_CONST * (double)rdn[k];
        double pg = pg_coef * (t_up - t_dn);
        double cq = moist_cq ? (double)cqw[h] : 1.0;

        if (moist_cq && g_cqw) g_cqw[h] += bwr * pg;
        double b_pg = bwr * cq * pg_coef;

        // From +t_up
        if (g_c2a) g_c2a[h] += b_pg * (double)rdnw[k] / chm_k * dph_up;
        b_mut += b_pg * (-t_up * (double)c1h[k] / chm_k);
        double b_dph_up = b_pg * (double)c2a[h] * (double)rdnw[k] / chm_k;
        brhs[k + 1] += b_dph_up * (1.0 + epssm);
        brhs[k] -= b_dph_up * (1.0 + epssm);
        if (g_ph) { g_ph[hp] += b_dph_up * (1.0 - epssm); g_ph[h] -= b_dph_up * (1.0 - epssm); }

        // From -t_dn
        double b_tdn = -b_pg;
        if (g_c2a) g_c2a[hm] += b_tdn * (double)rdnw[k - 1] / chm_km * dph_dn;
        b_mut += b_tdn * (-t_dn * (double)c1h[k - 1] / chm_km);
        double b_dph_dn = b_tdn * (double)c2a[hm] * (double)rdnw[k - 1] / chm_km;
        brhs[k] += b_dph_dn * (1.0 + epssm);
        brhs[k - 1] -= b_dph_dn * (1.0 + epssm);
        if (g_ph) { g_ph[h] += b_dph_dn * (1.0 - epssm); g_ph[hm] -= b_dph_dn * (1.0 - epssm); }

        // Buoyancy
        double b_buoy = bwr * dtau * G_CONST * (double)rdn[k];
        if (g_c2a) {
            g_c2a[h] += b_buoy * (double)alt[h] * t2[k];
            g_c2a[hm] -= b_buoy * (double)alt[hm] * t2[k - 1];
        }
        if (g_alt) {
            g_alt[h] += b_buoy * (double)c2a[h] * t2[k];
            g_alt[hm] -= b_buoy * (double)c2a[hm] * t2[k - 1];
        }
        bt2[k] += b_buoy * (double)c2a[h] * (double)alt[h];
        bt2[k - 1] -= b_buoy * (double)c2a[hm] * (double)alt[hm];
        b_muave -= bwr * dtau * G_CONST * (double)c1f[k];
    }

    // Reverse t2[0..nz-1]
    for (int k = 0; k < nz; ++k) {
        double bt = bt2[k];
        if (bt == 0.0) continue;
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        double den = chm_s * th_ref;
        if (g_th_pp) g_th_pp[h] += bt * 0.5 * (1.0 + epssm) / den;
        if (g_th_pp_old) g_th_pp_old[h] += bt * 0.5 * (1.0 - epssm) / den;
        b_muts += bt * (-t2[k] * (double)c1h[k] / chm_s);
        double b_thref = bt * (-t2[k] / th_ref);
        if (g_thp) g_thp[h] += b_thref;
        if (base3d && g_thb) g_thb[h] += b_thref;
    }

    // 6. Reverse rhs[1..nz]
    if (top_lid) brhs[nz] = 0.0;
    double bwd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) bwd[m] = 0.0;

    for (int k = 1; k <= nz; ++k) {
        double br = brhs[k];
        if (br == 0.0) continue;
        size_t f = (size_t)k * st + c;
        if (g_ph) g_ph[f] += br;
        double cfm = (double)c1f[k] * mut + (double)c2f[k];
        double br_raw = br / cfm;
        b_mut += br * (-rhs_raw[k] * (double)c1f[k] / (cfm * cfm));
        if (g_rph_t) g_rph_t[f] += br_raw * dtau;
        if (g_w) g_w[f] += br_raw * dtau * 0.5 * G_CONST * (1.0 - epssm);
        if (k < nz) {
            bwd[k] -= br_raw * dtau * (double)fnm[k];
            bwd[k - 1] -= br_raw * dtau * (double)fnp[k];
        }
    }
    for (int m = 0; m < nz; ++m) {
        double bw_m = bwd[m];
        if (bw_m == 0.0) continue;
        size_t fm = (size_t)m * st + c;
        size_t fp = (size_t)(m + 1) * st + c;
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[fm];
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[fp];
        double wsum = 0.5 * ((double)ww_pp[fp] + (double)ww_pp[fm]);
        double b_wsum = bw_m * (double)rdnw[m] * (ph_hi - ph_lo);
        if (g_ww_pp) {
            g_ww_pp[fp] += 0.5 * b_wsum;
            g_ww_pp[fm] += 0.5 * b_wsum;
        }
        double b_dph = bw_m * wsum * (double)rdnw[m];
        if (g_php) { g_php[fp] += b_dph; g_php[fm] -= b_dph; }
        if (base3d && g_phb) { g_phb[fp] += b_dph; g_phb[fm] -= b_dph; }
    }

    // 7. Reverse muts, mut, muave
    b_mut += b_muts;
    b_mupp_c += b_muts;
    b_mub_c += b_mut;
    b_mup_c += b_mut;
    b_mupp_c += b_muave * 0.5 * (1.0 + epssm);
    if (g_mu_pp_old) g_mu_pp_old[c] += b_muave * 0.5 * (1.0 - epssm);
    if (g_mup) g_mup[c] += b_mup_c;
    if (g_mub2d) g_mub2d[c] += b_mub_c;
    if (g_mu_pp) g_mu_pp[c] += b_mupp_c;
}

// Pass 2 for advance_w_phi: gather kinematic terrain lower BC into u_pp[0..2], v_pp[0..2], ht
extern "C" __global__
void advance_w_phi_bwd_p2_uv(
    const float* __restrict__ ht,
    const double* __restrict__ bw_bc_buf,
    double* __restrict__ g_u_pp,
    double* __restrict__ g_v_pp,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    int boundary_x, int boundary_y, int spec_zone,
    int ny, int nx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nxf = nx + 1, nyf = ny + 1;
    int nu2 = ny * nxf;
    int nv2 = nyf * nx;
    double cfs[3] = { cf1, cf2, cf3 };
    auto is_int = [&](int jj, int ii) {
        return ii >= spec_zone && ii < nx - spec_zone && jj >= spec_zone && jj < ny - spec_zone;
    };

    if (tid < nu2 && g_u_pp) {
        int j = tid / nxf, f = tid - j * nxf;
        double gu_base = 0.0;
        // Column (j, f) reads face f as uw
        if (f < nx && is_int(j, f)) {
            int im = boundary_x ? max(f - 1, 0) : (f - 1 + nx) % nx;
            size_t c = (size_t)j * nx + f;
            size_t cim = (size_t)j * nx + im;
            gu_base += bw_bc_buf[c] * 0.5 * rdx * ((double)ht[c] - (double)ht[cim]);
        }
        // Column (j, f - 1) reads face f as ue
        if (f > 0 && is_int(j, f - 1)) {
            int i = f - 1;
            int ip = boundary_x ? min(i + 1, nx - 1) : (i + 1) % nx;
            size_t c = (size_t)j * nx + i;
            size_t cip = (size_t)j * nx + ip;
            gu_base += bw_bc_buf[c] * 0.5 * rdx * ((double)ht[cip] - (double)ht[c]);
        }
        for (int k = 0; k < 3; ++k) {
            g_u_pp[I3S(k, j, f, ny, nxf)] += gu_base * cfs[k];
        }
    }
    if (tid < nv2 && g_v_pp) {
        int g = tid / nx, i = tid - g * nx;
        double gv_base = 0.0;
        // Column (g, i) reads face g as vs
        if (g < ny && is_int(g, i)) {
            int jm = boundary_y ? max(g - 1, 0) : (g - 1 + ny) % ny;
            size_t c = (size_t)g * nx + i;
            size_t cjm = (size_t)jm * nx + i;
            gv_base += bw_bc_buf[c] * 0.5 * rdy * ((double)ht[c] - (double)ht[cjm]);
        }
        // Column (g - 1, i) reads face g as vn
        if (g > 0 && is_int(g - 1, i)) {
            int j = g - 1;
            int jp = boundary_y ? min(j + 1, ny - 1) : (j + 1) % ny;
            size_t c = (size_t)j * nx + i;
            size_t cjp = (size_t)jp * nx + i;
            gv_base += bw_bc_buf[c] * 0.5 * rdy * ((double)ht[cjp] - (double)ht[c]);
        }
        for (int k = 0; k < 3; ++k) {
            g_v_pp[I3S(k, g, i, nyf, nx)] += gv_base * cfs[k];
        }
    }
}

extern "C" __global__
void advance_w_phi_bwd_p2_ht(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const double* __restrict__ bw_bc_buf,
    double* __restrict__ g_ht,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    int boundary_x, int boundary_y, int spec_zone,
    int ny, int nx)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || !g_ht) return;
    int j = c / nx, i = c - j * nx;
    int nxf = nx + 1;
    int cand_j[5] = { j, j, j, (j - 1 + ny) % ny, (j + 1) % ny };
    int cand_i[5] = { i, (i - 1 + nx) % nx, (i + 1) % nx, i, i };
    double ght = 0.0;
    for (int m = 0; m < 5; ++m) {
        int jj = cand_j[m], ii = cand_i[m];
        bool dup = false;
        for (int p = 0; p < m; ++p) if (cand_j[p] == jj && cand_i[p] == ii) dup = true;
        if (dup) continue;
        if (ii < spec_zone || ii >= nx - spec_zone || jj < spec_zone || jj >= ny - spec_zone) continue;
        size_t c2 = (size_t)jj * nx + ii;
        double bw = bw_bc_buf[c2];
        if (bw == 0.0) continue;
        int ip = boundary_x ? min(ii + 1, nx - 1) : (ii + 1) % nx;
        int im = boundary_x ? max(ii - 1, 0)      : (ii - 1 + nx) % nx;
        int jp = boundary_y ? min(jj + 1, ny - 1) : (jj + 1) % ny;
        int jm = boundary_y ? max(jj - 1, 0)      : (jj - 1 + ny) % ny;
        size_t cip = (size_t)jj * nx + ip, cim = (size_t)jj * nx + im;
        size_t cjp = (size_t)jp * nx + ii, cjm = (size_t)jm * nx + ii;
        double ue = cf1 * (double)u_pp[I3S(0, jj, ii + 1, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, jj, ii + 1, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, jj, ii + 1, ny, nxf)];
        double uw = cf1 * (double)u_pp[I3S(0, jj, ii, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, jj, ii, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, jj, ii, ny, nxf)];
        double vn = cf1 * (double)v_pp[I3S(0, jj + 1, ii, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, jj + 1, ii, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, jj + 1, ii, ny + 1, nx)];
        double vs = cf1 * (double)v_pp[I3S(0, jj, ii, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, jj, ii, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, jj, ii, ny + 1, nx)];
        if ((size_t)c == cjp) ght += bw * 0.5 * rdy * vn;
        if ((size_t)c == cjm) ght += bw * (-0.5 * rdy * vs);
        if ((size_t)c == cip) ght += bw * 0.5 * rdx * ue;
        if ((size_t)c == cim) ght += bw * (-0.5 * rdx * uw);
        if ((size_t)c == c2)  ght += bw * (0.5 * rdy * (vs - vn) + 0.5 * rdx * (uw - ue));
    }
    g_ht[c] += ght;
}

// Exact FP64 JVP for advance_w_phi
extern "C" __global__
void advance_w_phi_jvp(
    const float* __restrict__ w_pp, const float* __restrict__ ph_pp,
    const float* __restrict__ rw_t, const float* __restrict__ rph_t,
    const float* __restrict__ ww_pp,
    const float* __restrict__ mu_pp, const float* __restrict__ mu_pp_old,
    const float* __restrict__ th_pp, const float* __restrict__ th_pp_old,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ alt, const float* __restrict__ c2a,
    const float* __restrict__ a, const float* __restrict__ alpha,
    const float* __restrict__ gam,
    const float* __restrict__ mup,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ w_ref, const float* __restrict__ ht,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    double dtau, double epssm, double dampmag, double zdamp,
    int boundary_x, int boundary_y, int spec_zone, int base3d, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ d_w, const double* __restrict__ d_ph,
    const double* __restrict__ d_rw_t, const double* __restrict__ d_rph_t,
    const double* __restrict__ d_ww_pp,
    const double* __restrict__ d_mu_pp, const double* __restrict__ d_mu_pp_old,
    const double* __restrict__ d_th_pp, const double* __restrict__ d_th_pp_old,
    const double* __restrict__ d_thp, const double* __restrict__ d_thb,
    const double* __restrict__ d_php, const double* __restrict__ d_phb,
    const double* __restrict__ d_alt, const double* __restrict__ d_c2a,
    const double* __restrict__ d_a, const double* __restrict__ d_alpha,
    const double* __restrict__ d_gam, const double* __restrict__ d_mup,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_w_ref, const double* __restrict__ d_ht,
    const double* __restrict__ d_mub2d, const double* __restrict__ d_cqw,
    const double* __restrict__ d_p, const double* __restrict__ d_al,
    double* __restrict__ j_w, double* __restrict__ j_ph,
    double* __restrict__ j_p, double* __restrict__ j_al)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (is_ring) {
        for (int k = 0; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            j_w[f] = d_w ? d_w[f] : 0.0;
            j_ph[f] = d_ph ? d_ph[f] : 0.0;
        }
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + c;
            j_p[h] = d_p ? d_p[h] : 0.0;
            j_al[h] = d_al ? d_al[h] : 0.0;
        }
        return;
    }

    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mub_c = (double)mub2d[c], dmub_c = d_mub2d ? d_mub2d[c] : 0.0;
    double mup_c = (double)mup[c], dmup_c = d_mup ? d_mup[c] : 0.0;
    double mupp_c = (double)mu_pp[c], dmupp_c = d_mu_pp ? d_mu_pp[c] : 0.0;
    double mupp_old_c = (double)mu_pp_old[c], dmupp_old_c = d_mu_pp_old ? d_mu_pp_old[c] : 0.0;
    double mut = mub_c + mup_c, dmut = dmub_c + dmup_c;
    double muts = mut + mupp_c, dmuts = dmut + dmupp_c;
    double muave = 0.5 * ((1.0 + epssm) * mupp_c + (1.0 - epssm) * mupp_old_c);
    double dmuave = 0.5 * ((1.0 + epssm) * dmupp_c + (1.0 - epssm) * dmupp_old_c);

    double rhs_raw[AC_MAX_LEV], drhs_raw[AC_MAX_LEV], rhs[AC_MAX_LEV], drhs[AC_MAX_LEV];
    rhs[0] = 0.0; drhs[0] = 0.0;
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        rhs_raw[k] = dtau * ((double)rph_t[f] + 0.5 * G_CONST * (1.0 - epssm) * (double)w_pp[f]);
        drhs_raw[k] = dtau * ((d_rph_t ? d_rph_t[f] : 0.0) + 0.5 * G_CONST * (1.0 - epssm) * (d_w ? d_w[f] : 0.0));
    }
    double wd[AC_MAX_LEV], dwd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) {
        size_t fm = (size_t)m * st + c, fp = (size_t)(m + 1) * st + c;
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[fm];
        double dph_lo = ((base3d && d_phb) ? d_phb[fm] : 0.0) + (d_php ? d_php[fm] : 0.0);
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[fp];
        double dph_hi = ((base3d && d_phb) ? d_phb[fp] : 0.0) + (d_php ? d_php[fp] : 0.0);
        double ws = 0.5 * ((double)ww_pp[fp] + (double)ww_pp[fm]);
        double dws = 0.5 * ((d_ww_pp ? d_ww_pp[fp] + d_ww_pp[fm] : 0.0));
        wd[m] = ws * (double)rdnw[m] * (ph_hi - ph_lo);
        dwd[m] = (dws * (ph_hi - ph_lo) + ws * (dph_hi - dph_lo)) * (double)rdnw[m];
    }
    for (int k = 1; k < nz; ++k) {
        rhs_raw[k] -= dtau * ((double)fnm[k] * wd[k] + (double)fnp[k] * wd[k - 1]);
        drhs_raw[k] -= dtau * ((double)fnm[k] * dwd[k] + (double)fnp[k] * dwd[k - 1]);
    }
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double cfm = (double)c1f[k] * mut + (double)c2f[k];
        double dcfm = (double)c1f[k] * dmut;
        rhs[k] = (double)ph_pp[f] + rhs_raw[k] / cfm;
        drhs[k] = (d_ph ? d_ph[f] : 0.0) + (drhs_raw[k] * cfm - rhs_raw[k] * dcfm) / (cfm * cfm);
    }
    if (top_lid) { rhs[nz] = 0.0; drhs[nz] = 0.0; }

    double w_l[AC_MAX_LEV], dw_l[AC_MAX_LEV];
    {
        int ip = boundary_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        int im = boundary_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
        int jp = boundary_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        int jm = boundary_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
        int nxf = nx + 1;
        size_t cip = (size_t)j * nx + ip, cim = (size_t)j * nx + im;
        size_t cjp = (size_t)jp * nx + i, cjm = (size_t)jm * nx + i;
        auto lin3 = [&](const float* arr, size_t i0, size_t i1, size_t i2) {
            return cf1 * (double)arr[i0] + cf2 * (double)arr[i1] + cf3 * (double)arr[i2];
        };
        auto dlin3 = [&](const double* arr, size_t i0, size_t i1, size_t i2) {
            return arr ? (cf1 * arr[i0] + cf2 * arr[i1] + cf3 * arr[i2]) : 0.0;
        };
        double ue = lin3(u_pp, I3S(0,j,i+1,ny,nxf), I3S(1,j,i+1,ny,nxf), I3S(2,j,i+1,ny,nxf));
        double due = dlin3(d_u_pp, I3S(0,j,i+1,ny,nxf), I3S(1,j,i+1,ny,nxf), I3S(2,j,i+1,ny,nxf));
        double uw = lin3(u_pp, I3S(0,j,i,ny,nxf), I3S(1,j,i,ny,nxf), I3S(2,j,i,ny,nxf));
        double duw = dlin3(d_u_pp, I3S(0,j,i,ny,nxf), I3S(1,j,i,ny,nxf), I3S(2,j,i,ny,nxf));
        double vn = lin3(v_pp, I3S(0,j+1,i,ny+1,nx), I3S(1,j+1,i,ny+1,nx), I3S(2,j+1,i,ny+1,nx));
        double dvn = dlin3(d_v_pp, I3S(0,j+1,i,ny+1,nx), I3S(1,j+1,i,ny+1,nx), I3S(2,j+1,i,ny+1,nx));
        double vs = lin3(v_pp, I3S(0,j,i,ny+1,nx), I3S(1,j,i,ny+1,nx), I3S(2,j,i,ny+1,nx));
        double dvs = dlin3(d_v_pp, I3S(0,j,i,ny+1,nx), I3S(1,j,i,ny+1,nx), I3S(2,j,i,ny+1,nx));
        double hc = (double)ht[c], dhc = d_ht ? d_ht[c] : 0.0;
        double hjp = (double)ht[cjp], dhjp = d_ht ? d_ht[cjp] : 0.0;
        double hjm = (double)ht[cjm], dhjm = d_ht ? d_ht[cjm] : 0.0;
        double hip = (double)ht[cip], dhip = d_ht ? d_ht[cip] : 0.0;
        double him = (double)ht[cim], dhim = d_ht ? d_ht[cim] : 0.0;
        w_l[0] = 0.5 * rdy * ((hjp - hc) * vn + (hc - hjm) * vs)
               + 0.5 * rdx * ((hip - hc) * ue + (hc - him) * uw);
        dw_l[0] = 0.5 * rdy * ((dhjp - dhc) * vn + (hjp - hc) * dvn + (dhc - dhjm) * vs + (hc - hjm) * dvs)
                + 0.5 * rdx * ((dhip - dhc) * ue + (hip - hc) * due + (dhc - dhim) * uw + (hc - him) * duw);
    }

    double t2[AC_MAX_LEV], dt2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double dth_ref = ((base3d && d_thb) ? d_thb[h] : 0.0) + (d_thp ? d_thp[h] : 0.0);
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        double dchm_s = (double)c1h[k] * dmuts;
        double num = 0.5 * ((1.0 + epssm) * (double)th_pp[h] + (1.0 - epssm) * (double)th_pp_old[h]);
        double dnum = 0.5 * ((1.0 + epssm) * (d_th_pp ? d_th_pp[h] : 0.0) + (1.0 - epssm) * (d_th_pp_old ? d_th_pp_old[h] : 0.0));
        double den = chm_s * th_ref;
        double dden = dchm_s * th_ref + chm_s * dth_ref;
        t2[k] = num / den;
        dt2[k] = (dnum * den - num * dden) / (den * den);
    }

    for (int k = 1; k < nz; ++k) {
        size_t h = (size_t)k * st + c, hm = h - st, hp = h + st;
        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k]) + (1.0 - epssm) * ((double)ph_pp[hp] - (double)ph_pp[h]);
        double ddph_up = (1.0 + epssm) * (drhs[k + 1] - drhs[k]) + (1.0 - epssm) * ((d_ph ? d_ph[hp] - d_ph[h] : 0.0));
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1]) + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double ddph_dn = (1.0 + epssm) * (drhs[k] - drhs[k - 1]) + (1.0 - epssm) * ((d_ph ? d_ph[h] - d_ph[hm] : 0.0));

        double chm_k = (double)c1h[k] * mut + (double)c2h[k], dchm_k = (double)c1h[k] * dmut;
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1], dchm_km = (double)c1h[k - 1] * dmut;
        double c2h_v = (double)c2a[h], dc2h_v = d_c2a ? d_c2a[h] : 0.0;
        double c2hm_v = (double)c2a[hm], dc2hm_v = d_c2a ? d_c2a[hm] : 0.0;
        double tu = c2h_v * (double)rdnw[k] / chm_k * dph_up;
        double dtu = (double)rdnw[k] * ((dc2h_v * dph_up + c2h_v * ddph_up) * chm_k - c2h_v * dph_up * dchm_k) / (chm_k * chm_k);
        double td = c2hm_v * (double)rdnw[k - 1] / chm_km * dph_dn;
        double dtd = (double)rdnw[k - 1] * ((dc2hm_v * dph_dn + c2hm_v * ddph_dn) * chm_km - c2hm_v * dph_dn * dchm_km) / (chm_km * chm_km);

        double pg_coef = 0.5 * dtau * G_CONST * (double)rdn[k];
        double pg = pg_coef * (tu - td), dpg = pg_coef * (dtu - dtd);
        double cq = moist_cq ? (double)cqw[h] : 1.0;
        double dcq = (moist_cq && d_cqw) ? d_cqw[h] : 0.0;

        double ah = (double)alt[h], dah = d_alt ? d_alt[h] : 0.0;
        double ahm = (double)alt[hm], dahm = d_alt ? d_alt[hm] : 0.0;
        double b1 = c2h_v * ah * t2[k], db1 = dc2h_v * ah * t2[k] + c2h_v * dah * t2[k] + c2h_v * ah * dt2[k];
        double b2 = c2hm_v * ahm * t2[k - 1], db2 = dc2hm_v * ahm * t2[k - 1] + c2hm_v * dahm * t2[k - 1] + c2hm_v * ahm * dt2[k - 1];
        double buoy = dtau * G_CONST * ((double)rdn[k] * (b1 - b2) - (double)c1f[k] * muave);
        double dbuoy = dtau * G_CONST * ((double)rdn[k] * (db1 - db2) - (double)c1f[k] * dmuave);

        w_l[k] = (double)w_pp[h] + dtau * (double)rw_t[h] + cq * pg + buoy;
        dw_l[k] = (d_w ? d_w[h] : 0.0) + dtau * (d_rw_t ? d_rw_t[h] : 0.0) + dcq * pg + cq * dpg + dbuoy;
    }
    if (top_lid) {
        w_l[nz] = 0.0; dw_l[nz] = 0.0;
    } else {
        size_t h = (size_t)(nz - 1) * st + c, f = (size_t)nz * st + c;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1]) + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        double ddph_dn = (1.0 + epssm) * (drhs[nz] - drhs[nz - 1]) + (1.0 - epssm) * ((d_ph ? d_ph[f] - d_ph[h] : 0.0));
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1], dchm = (double)c1h[nz - 1] * dmut;
        double c2v = (double)c2a[h], dc2v = d_c2a ? d_c2a[h] : 0.0;
        double ah = (double)alt[h], dah = d_alt ? d_alt[h] : 0.0;
        double coef = -dtau * G_CONST * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        double t1 = coef * c2v / chm * dph_dn;
        double dt1 = coef * ((dc2v * dph_dn + c2v * ddph_dn) * chm - c2v * dph_dn * dchm) / (chm * chm);
        double b1 = 2.0 * (double)rdnw[nz - 1] * c2v * ah * t2[nz - 1];
        double db1 = 2.0 * (double)rdnw[nz - 1] * (dc2v * ah * t2[nz - 1] + c2v * dah * t2[nz - 1] + c2v * ah * dt2[nz - 1]);
        w_l[nz] = (double)w_pp[f] + dtau * (double)rw_t[f] + t1 - dtau * G_CONST * (b1 + (double)c1f[nz] * muave);
        dw_l[nz] = (d_w ? d_w[f] : 0.0) + dtau * (d_rw_t ? d_rw_t[f] : 0.0) + dt1 - dtau * G_CONST * (db1 + (double)c1f[nz] * dmuave);
    }

    // Thomas solve JVP
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double av = (double)a[f], dav = d_a ? d_a[f] : 0.0;
        double alv = (double)alpha[f], dalv = d_alpha ? d_alpha[f] : 0.0;
        double num = w_l[k] - av * w_l[k - 1];
        double dnum = dw_l[k] - dav * w_l[k - 1] - av * dw_l[k - 1];
        w_l[k] = num * alv;
        dw_l[k] = dnum * alv + num * dalv;
    }
    for (int k = nz - 1; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        double gv = (double)gam[f], dgv = d_gam ? d_gam[f] : 0.0;
        w_l[k] -= gv * w_l[k + 1];
        dw_l[k] -= dgv * w_l[k + 1] + gv * dw_l[k + 1];
    }

    // Damper JVP
    if (dampmag > 0.0) {
        size_t ftop = (size_t)nz * st + c;
        double htop = ((double)phb[(size_t)nz * bstr + boff] + (double)php[ftop]) / G_CONST;
        double dhtop = (((base3d && d_phb) ? d_phb[ftop] : 0.0) + (d_php ? d_php[ftop] : 0.0)) / G_CONST;
        double hbot = htop - zdamp, dhbot = dhtop;
        for (int k = 1; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[f]) / G_CONST;
            if (hk >= hbot) {
                double dhk = (((base3d && d_phb) ? d_phb[f] : 0.0) + (d_php ? d_php[f] : 0.0)) / G_CONST;
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double dang = 1.5707963267948966 * (dhk - dhbot) / zdamp;
                double sn = sin(ang), dsn = cos(ang) * dang;
                double dw = dampmag * sn * sn, ddw = 2.0 * dampmag * sn * dsn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k], dcfm = (double)c1f[k] * dmut;
                double wr = (double)w_ref[f], dwr = d_w_ref ? d_w_ref[f] : 0.0;
                double num = w_l[k] - dw * cfm * wr;
                double dnum = dw_l[k] - (ddw * cfm * wr + dw * dcfm * wr + dw * cfm * dwr);
                double den = 1.0 + dw;
                w_l[k] = num / den;
                dw_l[k] = (dnum * den - num * ddw) / (den * den);
            }
        }
    }
    for (int k = 0; k <= nz; ++k) j_w[(size_t)k * st + c] = dw_l[k];

    // phi'' update JVP
    double ph_new[AC_MAX_LEV], dph_new[AC_MAX_LEV];
    ph_new[0] = (double)ph_pp[c]; dph_new[0] = d_ph ? d_ph[c] : 0.0;
    j_ph[c] = dph_new[0];
    double ph_coef = 0.5 * dtau * G_CONST * (1.0 + epssm);
    for (int k = 1; k <= nz; ++k) {
        double cfms = (double)c1f[k] * muts + (double)c2f[k], dcfms = (double)c1f[k] * dmuts;
        ph_new[k] = rhs[k] + ph_coef * w_l[k] / cfms;
        dph_new[k] = drhs[k] + ph_coef * (dw_l[k] * cfms - w_l[k] * dcfms) / (cfms * cfms);
        j_ph[(size_t)k * st + c] = dph_new[k];
    }

    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double thb_k = (double)thb[(size_t)k * bstr + boff];
        double dthb_k = (base3d && d_thb) ? d_thb[h] : 0.0;
        diagnose_p_level_jvp(
            ph_new[k], dph_new[k], ph_new[k + 1], dph_new[k + 1],
            (double)th_pp[h], d_th_pp ? d_th_pp[h] : 0.0,
            mupp_c, dmupp_c, mup_c, dmup_c, mub_c, dmub_c,
            (double)thp[h], d_thp ? d_thp[h] : 0.0,
            thb_k, dthb_k,
            (double)alt[h], d_alt ? d_alt[h] : 0.0,
            (double)c2a[h], d_c2a ? d_c2a[h] : 0.0,
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            j_p[h], j_al[h]);
    }
}
// ============================================================================
// Derived from gpuwm/core/kernels/acoustic.cu
// Source SHA-256: f77019d65f9d8e37b4e57a234e9d0dba5618586891a38b3bc24e31fa31a3d39b
// Upstream notice: Derived from gpuwm kernels (Apache-2.0).
// 4. advance_mu_th_msf: 2-pass gather-transpose BWD + exact FP64 JVP (0 atomicAdd!)
// ============================================================================
extern "C" __global__
void advance_mu_th_msf_bwd_p1(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup,
    const float* __restrict__ rmu_t,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mub2d,
    const float* __restrict__ msft,
    const float* __restrict__ msfu,
    const float* __restrict__ msfv,
    double rdx, double rdy, double dtau,
    int write_mudf, int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone,
    const double* __restrict__ cot_mu_pp,
    const double* __restrict__ cot_mu_pp_old,
    const double* __restrict__ cot_mudf,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ cot_th_pp_old,
    const double* __restrict__ cot_ww_pp,
    const double* __restrict__ cot_p_pp_old,
    double* __restrict__ g_mu_pp,
    double* __restrict__ g_rmu_t,
    double* __restrict__ g_mudf,
    double* __restrict__ g_th_pp,
    double* __restrict__ g_rth_t,
    double* __restrict__ g_ww_pp,
    double* __restrict__ g_p_pp,
    double* __restrict__ b_dmdt_rf_buf,
    double* __restrict__ b_dvp_buf,
    double* __restrict__ b_muw_buf,
    double* __restrict__ b_mue_buf,
    double* __restrict__ b_mus_buf,
    double* __restrict__ b_mun_buf,
    double* __restrict__ b_th_vert_buf)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;

    double gmu = (cot_mu_pp ? cot_mu_pp[c] : 0.0) + (cot_mu_pp_old ? cot_mu_pp_old[c] : 0.0);
    if (g_mu_pp) g_mu_pp[c] += gmu;
    if (!write_mudf && g_mudf && cot_mudf) g_mudf[c] += cot_mudf[c];

    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        if (g_th_pp) {
            g_th_pp[ci] += (cot_th_pp ? cot_th_pp[ci] : 0.0)
                         + (cot_th_pp_old ? cot_th_pp_old[ci] : 0.0);
        }
        if (g_p_pp && cot_p_pp_old) g_p_pp[ci] += cot_p_pp_old[ci];
    }

    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);
    if (is_ring) {
        if (g_ww_pp && cot_ww_pp) {
            for (int k = 0; k <= nz; ++k) {
                size_t ci = (size_t)k * st + c;
                g_ww_pp[ci] += cot_ww_pp[ci];
            }
        }
        double b_rmu = dtau * (cot_mu_pp ? cot_mu_pp[c] : 0.0);
        for (int k = 0; k < nz; ++k) {
            size_t ci = (size_t)k * st + c;
            double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
            if (g_rth_t) g_rth_t[ci] += dtau * cth;
            b_rmu += dtau * 300.0 * (double)c1h[k] * cth;
            b_dvp_buf[ci] = 0.0;
            b_th_vert_buf[ci] = 0.0;
        }
        if (g_rmu_t) g_rmu_t[c] += b_rmu;
        b_dmdt_rf_buf[c] = 0.0;
        b_muw_buf[c] = 0.0; b_mue_buf[c] = 0.0;
        b_mus_buf[c] = 0.0; b_mun_buf[c] = 0.0;
        return;
    }

    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double msft_c = (double)msft[c];
    double m2 = msft_c * msft_c;
    double inv_msft = 1.0 / msft_c;
    double inv_msfu_w = 1.0 / (double)msfu[(size_t)j * nxf + i];
    double inv_msfu_e = 1.0 / (double)msfu[(size_t)j * nxf + i + 1];
    double inv_msfv_s = 1.0 / (double)msfv[(size_t)j * nx + i];
    double inv_msfv_n = 1.0 / (double)msfv[(size_t)(j + 1) * nx + i];

    double dvp_l[AC_MAX_LEV];
    double dmdt_pp = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        dvp_l[k] = rdx * ((double)u_pp[ue] - (double)u_pp[uw])
                 + rdy * ((double)v_pp[vn] - (double)v_pp[vs]);
        dmdt_pp += (double)dnw[k] * (m2 * dvp_l[k]);
    }
    double rmu = (double)rmu_t[c];
    double ww_l[AC_MAX_LEV];
    ww_l[0] = 0.0;
    double wwk = 0.0;
    for (int kk = 1; kk < nz; ++kk) {
        int k = kk - 1;
        wwk -= (double)dnw[k] * ((double)c1h[k] * (dmdt_pp + rmu) + m2 * dvp_l[k]) * inv_msft;
        ww_l[kk] = wwk;
    }
    ww_l[nz] = 0.0;

    double b_ww[AC_MAX_LEV];
    for (int kk = 0; kk <= nz; ++kk) {
        b_ww[kk] = cot_ww_pp ? cot_ww_pp[(size_t)kk * st + c] : 0.0;
    }
    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        b_th_vert_buf[ci] = 0.0;
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (g_rth_t) g_rth_t[ci] += dtau * msft_c * cth;
    }
    for (int kk = 1; kk < nz; ++kk) {
        double cth_dn = cot_th_pp ? cot_th_pp[(size_t)(kk - 1) * st + c] : 0.0;
        double cth_up = cot_th_pp ? cot_th_pp[(size_t)kk * st + c] : 0.0;
        double b_wdtn = msft_c * (-dtau * (double)rdnw[kk - 1] * cth_dn
                                  + dtau * (double)rdnw[kk] * cth_up);
        double t_up = (double)thb[(size_t)kk * bstr + boff] + (double)thp[(size_t)kk * st + c];
        double t_dn = (double)thb[(size_t)(kk - 1) * bstr + boff] + (double)thp[(size_t)(kk - 1) * st + c];
        double t_face = (double)fnm[kk] * t_up + (double)fnp[kk] * t_dn;
        b_ww[kk] += b_wdtn * t_face;
        double b_tface = b_wdtn * ww_l[kk];
        b_th_vert_buf[(size_t)kk * st + c] += b_tface * (double)fnm[kk];
        b_th_vert_buf[(size_t)(kk - 1) * st + c] += b_tface * (double)fnp[kk];
    }

    double b_mass_tend = dtau * (cot_mu_pp ? cot_mu_pp[c] : 0.0)
                       + (write_mudf && cot_mudf ? cot_mudf[c] : 0.0);
    double b_dmdt_pp = b_mass_tend;
    double b_dmdt_rf = b_mass_tend;
    double b_rmu = b_mass_tend;

    double b_wwk = 0.0;
    for (int kk = nz - 1; kk >= 1; --kk) {
        int k = kk - 1;
        b_wwk += b_ww[kk];
        double s = -b_wwk * (double)dnw[k] * inv_msft;
        b_dmdt_pp += s * (double)c1h[k];
        b_rmu += s * (double)c1h[k];
        b_dvp_buf[(size_t)k * st + c] = s * m2;
    }
    b_dvp_buf[(size_t)(nz - 1) * st + c] = 0.0;

    for (int k = 0; k < nz; ++k) {
        b_dvp_buf[(size_t)k * st + c] += b_dmdt_pp * (double)dnw[k] * m2;
    }

    double b_dmdt_rf_m2 = b_dmdt_rf * m2;
    double b_muw = 0.0, b_mue = 0.0, b_mus = 0.0, b_mun = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        double w_k = b_dmdt_rf_m2 * (double)dnw[k] * (double)c1h[k];
        b_mue += w_k * rdx * (double)u[ue] * inv_msfu_e;
        b_muw += -w_k * rdx * (double)u[uw] * inv_msfu_w;
        b_mun += w_k * rdy * (double)v[vn] * inv_msfv_n;
        b_mus += -w_k * rdy * (double)v[vs] * inv_msfv_s;
    }

    if (g_rmu_t) g_rmu_t[c] += b_rmu;
    b_dmdt_rf_buf[c] = b_dmdt_rf_m2;
    b_muw_buf[c] = b_muw;
    b_mue_buf[c] = b_mue;
    b_mus_buf[c] = b_mus;
    b_mun_buf[c] = b_mun;
}

extern "C" __global__
void advance_mu_th_msf_bwd_p2_u(
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msft, const float* __restrict__ msfu,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_dmdt_rf_buf,
    const double* __restrict__ b_dvp_buf,
    double* __restrict__ g_u_pp,
    double* __restrict__ g_u,
    double rdx, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_x, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nxf = nx + 1;
    size_t nu = (size_t)nz * ny * nxf;
    if (tid >= nu) return;
    int k = (int)(tid / ((size_t)ny * nxf));
    int rem = (int)(tid - (size_t)k * ny * nxf);
    int j = rem / nxf, f = rem - j * nxf;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    double inv_msfu = 1.0 / (double)msfu[(size_t)j * nxf + f];

    double gu_pp = 0.0, gu = 0.0;
    auto is_int = [&](int jj, int ii) {
        return ii >= spec_zone && ii < nx - spec_zone && jj >= spec_zone && jj < ny - spec_zone;
    };

    if (f < nx && is_int(j, f)) {
        size_t c = (size_t)j * nx + f;
        size_t ci = (size_t)k * st + c;
        int im = open_x ? max(f - 1, 0) : (f - 1 + nx) % nx;
        size_t cw = (size_t)j * nx + im;
        gu_pp += -rdx * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double m2 = (double)msft[c] * (double)msft[c];
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_im = (double)thb[(size_t)k * bstr + (base3d ? cw : 0)] + (double)thp[(size_t)k * st + cw];
            gu_pp += (+0.5 * dtau * m2 * rdx * (t_c + t_im)) * cth;
        }
        double muw = 0.5 * (((double)mub2d[cw] + (double)mup[cw]) + ((double)mub2d[c] + (double)mup[c]));
        gu += b_dmdt_rf_buf[c] * (double)dnw[k] * (-rdx * ((double)c1h[k] * muw + (double)c2h[k]) * inv_msfu);
    }
    if (f > 0 && is_int(j, f - 1)) {
        int i = f - 1;
        size_t c = (size_t)j * nx + i;
        size_t ci = (size_t)k * st + c;
        int ip = open_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        size_t ce = (size_t)j * nx + ip;
        gu_pp += +rdx * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double m2 = (double)msft[c] * (double)msft[c];
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_ip = (double)thb[(size_t)k * bstr + (base3d ? ce : 0)] + (double)thp[(size_t)k * st + ce];
            gu_pp += (-0.5 * dtau * m2 * rdx * (t_ip + t_c)) * cth;
        }
        double mue = 0.5 * (((double)mub2d[c] + (double)mup[c]) + ((double)mub2d[ce] + (double)mup[ce]));
        gu += b_dmdt_rf_buf[c] * (double)dnw[k] * (+rdx * ((double)c1h[k] * mue + (double)c2h[k]) * inv_msfu);
    }
    if (g_u_pp) g_u_pp[tid] += gu_pp;
    if (g_u) g_u[tid] += gu;
}

extern "C" __global__
void advance_mu_th_msf_bwd_p2_v(
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msft, const float* __restrict__ msfv,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_dmdt_rf_buf,
    const double* __restrict__ b_dvp_buf,
    double* __restrict__ g_v_pp,
    double* __restrict__ g_v,
    double rdy, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_y, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1;
    size_t nv = (size_t)nz * nyf * nx;
    if (tid >= nv) return;
    int k = (int)(tid / ((size_t)nyf * nx));
    int rem = (int)(tid - (size_t)k * nyf * nx);
    int g = rem / nx, i = rem - g * nx;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    double inv_msfv = 1.0 / (double)msfv[(size_t)g * nx + i];

    double gv_pp = 0.0, gv = 0.0;
    auto is_int = [&](int jj, int ii) {
        return ii >= spec_zone && ii < nx - spec_zone && jj >= spec_zone && jj < ny - spec_zone;
    };

    if (g < ny && is_int(g, i)) {
        size_t c = (size_t)g * nx + i;
        size_t ci = (size_t)k * st + c;
        int jm = open_y ? max(g - 1, 0) : (g - 1 + ny) % ny;
        size_t cs = (size_t)jm * nx + i;
        gv_pp += -rdy * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double m2 = (double)msft[c] * (double)msft[c];
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_jm = (double)thb[(size_t)k * bstr + (base3d ? cs : 0)] + (double)thp[(size_t)k * st + cs];
            gv_pp += (+0.5 * dtau * m2 * rdy * (t_c + t_jm)) * cth;
        }
        double mus = 0.5 * (((double)mub2d[cs] + (double)mup[cs]) + ((double)mub2d[c] + (double)mup[c]));
        gv += b_dmdt_rf_buf[c] * (double)dnw[k] * (-rdy * ((double)c1h[k] * mus + (double)c2h[k]) * inv_msfv);
    }
    if (g > 0 && is_int(g - 1, i)) {
        int j = g - 1;
        size_t c = (size_t)j * nx + i;
        size_t ci = (size_t)k * st + c;
        int jp = open_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        size_t cn = (size_t)jp * nx + i;
        gv_pp += +rdy * b_dvp_buf[ci];
        double cth = cot_th_pp ? cot_th_pp[ci] : 0.0;
        if (cth != 0.0) {
            double m2 = (double)msft[c] * (double)msft[c];
            double t_c = (double)thb[(size_t)k * bstr + (base3d ? c : 0)] + (double)thp[ci];
            double t_jp = (double)thb[(size_t)k * bstr + (base3d ? cn : 0)] + (double)thp[(size_t)k * st + cn];
            gv_pp += (-0.5 * dtau * m2 * rdy * (t_jp + t_c)) * cth;
        }
        double mun = 0.5 * (((double)mub2d[c] + (double)mup[c]) + ((double)mub2d[cn] + (double)mup[cn]));
        gv += b_dmdt_rf_buf[c] * (double)dnw[k] * (+rdy * ((double)c1h[k] * mun + (double)c2h[k]) * inv_msfv);
    }
    if (g_v_pp) g_v_pp[tid] += gv_pp;
    if (g_v) g_v[tid] += gv;
}

extern "C" __global__
void advance_mu_th_msf_bwd_p2_th(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ msft,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ b_th_vert_buf,
    double* __restrict__ g_thp, double* __restrict__ g_thb,
    double rdx, double rdy, double dtau,
    int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ncell = (size_t)nz * ny * nx;
    if (tid >= ncell) return;
    int k = (int)(tid / ((size_t)ny * nx));
    int rem = (int)(tid - (size_t)k * ny * nx);
    int j = rem / nx, i = rem - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;
    size_t c = (size_t)j * nx + i;

    double gt = b_th_vert_buf[tid];
    if (cot_th_pp != nullptr) {
        int cand_j[5] = { j, j, j, (j - 1 + ny) % ny, (j + 1) % ny };
        int cand_i[5] = { i, (i - 1 + nx) % nx, (i + 1) % nx, i, i };
        for (int m = 0; m < 5; ++m) {
            int jj = cand_j[m], ii = cand_i[m];
            bool dup = false;
            for (int p = 0; p < m; ++p) if (cand_j[p] == jj && cand_i[p] == ii) dup = true;
            if (dup) continue;
            if (ii < spec_zone || ii >= nx - spec_zone || jj < spec_zone || jj >= ny - spec_zone) continue;
            size_t c2 = (size_t)jj * nx + ii;
            double m2 = (double)msft[c2] * (double)msft[c2];
            double bh = -dtau * m2 * cot_th_pp[(size_t)k * st + c2];
            if (bh == 0.0) continue;
            int ip2 = open_x ? min(ii + 1, nx - 1) : (ii + 1) % nx;
            int im2 = open_x ? max(ii - 1, 0)      : (ii - 1 + nx) % nx;
            int jp2 = open_y ? min(jj + 1, ny - 1) : (jj + 1) % ny;
            int jm2 = open_y ? max(jj - 1, 0)      : (jj - 1 + ny) % ny;
            size_t cw2 = (size_t)jj * nx + im2, ce2 = (size_t)jj * nx + ip2;
            size_t cs2 = (size_t)jm2 * nx + ii, cn2 = (size_t)jp2 * nx + ii;
            double ue = (double)u_pp[I3S(k, jj, ii + 1, ny, nxf)];
            double uw = (double)u_pp[I3S(k, jj, ii, ny, nxf)];
            double vn = (double)v_pp[I3S(k, jj + 1, ii, ny + 1, nx)];
            double vs = (double)v_pp[I3S(k, jj, ii, ny + 1, nx)];
            if (c == c2)  gt += bh * (0.5 * rdx * (ue - uw) + 0.5 * rdy * (vn - vs));
            if (c == ce2) gt += bh * (0.5 * rdx * ue);
            if (c == cw2) gt += bh * (-0.5 * rdx * uw);
            if (c == cn2) gt += bh * (0.5 * rdy * vn);
            if (c == cs2) gt += bh * (-0.5 * rdy * vs);
        }
    }
    if (g_thp) g_thp[tid] += gt;
    if (base3d && g_thb) g_thb[tid] += gt;
}

extern "C" __global__
void advance_mu_th_msf_jvp(
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup, const float* __restrict__ rmu_t,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ dnw, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mub2d,
    const float* __restrict__ msft,
    const float* __restrict__ msfu,
    const float* __restrict__ msfv,
    double rdx, double rdy, double dtau,
    int write_mudf, int base3d, int nz, int ny, int nx,
    int open_x, int open_y, int spec_zone,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_u, const double* __restrict__ d_v,
    const double* __restrict__ d_mup, const double* __restrict__ d_mu_pp,
    const double* __restrict__ d_rmu_t, const double* __restrict__ d_mudf,
    const double* __restrict__ d_thp, const double* __restrict__ d_thb,
    const double* __restrict__ d_th_pp, const double* __restrict__ d_rth_t,
    const double* __restrict__ d_ww_pp, const double* __restrict__ d_p_pp,
    const double* __restrict__ d_mub2d,
    double* __restrict__ j_mu_pp, double* __restrict__ j_mu_pp_old,
    double* __restrict__ j_mudf, double* __restrict__ j_th_pp,
    double* __restrict__ j_th_pp_old, double* __restrict__ j_ww_pp,
    double* __restrict__ j_p_pp_old)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    int nxf = nx + 1;

    j_mu_pp_old[c] = d_mu_pp ? d_mu_pp[c] : 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t ci = (size_t)k * st + c;
        j_th_pp_old[ci] = d_th_pp ? d_th_pp[ci] : 0.0;
        j_p_pp_old[ci] = d_p_pp ? d_p_pp[ci] : 0.0;
    }

    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);
    if (is_ring) {
        double drmu = d_rmu_t ? d_rmu_t[c] : 0.0;
        j_mudf[c] = write_mudf ? 0.0 : (d_mudf ? d_mudf[c] : 0.0);
        j_mu_pp[c] = (d_mu_pp ? d_mu_pp[c] : 0.0) + dtau * drmu;
        for (int k = 0; k < nz; ++k) {
            size_t ci = (size_t)k * st + c;
            j_th_pp[ci] = (d_th_pp ? d_th_pp[ci] : 0.0)
                        + dtau * ((d_rth_t ? d_rth_t[ci] : 0.0) + 300.0 * (double)c1h[k] * drmu);
        }
        for (int k = 0; k <= nz; ++k) {
            size_t ci = (size_t)k * st + c;
            j_ww_pp[ci] = d_ww_pp ? d_ww_pp[ci] : 0.0;
        }
        return;
    }

    int ip = open_x ? min(i + 1, nx - 1) : (i + 1) % nx;
    int im = open_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
    int jp = open_y ? min(j + 1, ny - 1) : (j + 1) % ny;
    int jm = open_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
    size_t cw = (size_t)j * nx + im, ce = (size_t)j * nx + ip;
    size_t cs = (size_t)jm * nx + i, cn = (size_t)jp * nx + i;
    size_t bstr = base3d ? st : 1;

    double msft_c = (double)msft[c];
    double m2 = msft_c * msft_c;
    double inv_msft = 1.0 / msft_c;
    double inv_msfu_w = 1.0 / (double)msfu[(size_t)j * nxf + i];
    double inv_msfu_e = 1.0 / (double)msfu[(size_t)j * nxf + i + 1];
    double inv_msfv_s = 1.0 / (double)msfv[(size_t)j * nx + i];
    double inv_msfv_n = 1.0 / (double)msfv[(size_t)(j + 1) * nx + i];

    auto mval = [&](size_t idx) { return (double)mub2d[idx] + (double)mup[idx]; };
    auto dmval = [&](size_t idx) { return (d_mub2d ? d_mub2d[idx] : 0.0) + (d_mup ? d_mup[idx] : 0.0); };
    double muw = 0.5 * (mval(cw) + mval(c)), dmuw = 0.5 * (dmval(cw) + dmval(c));
    double mue = 0.5 * (mval(c) + mval(ce)), dmue = 0.5 * (dmval(c) + dmval(ce));
    double mus = 0.5 * (mval(cs) + mval(c)), dmus = 0.5 * (dmval(cs) + dmval(c));
    double mun = 0.5 * (mval(c) + mval(cn)), dmun = 0.5 * (dmval(c) + dmval(cn));

    double dvp_l[AC_MAX_LEV], ddvp_l[AC_MAX_LEV];
    double dmdt_pp = 0.0, ddmdt_pp = 0.0, ddmdt_rf = 0.0;
    for (int k = 0; k < nz; ++k) {
        size_t uw = I3S(k, j, i, ny, nxf), ue = I3S(k, j, i + 1, ny, nxf);
        size_t vs = I3S(k, j, i, ny + 1, nx), vn = I3S(k, j + 1, i, ny + 1, nx);
        dvp_l[k] = rdx * ((double)u_pp[ue] - (double)u_pp[uw])
                 + rdy * ((double)v_pp[vn] - (double)v_pp[vs]);
        ddvp_l[k] = rdx * ((d_u_pp ? d_u_pp[ue] - d_u_pp[uw] : 0.0))
                  + rdy * ((d_v_pp ? d_v_pp[vn] - d_v_pp[vs] : 0.0));
        double c1k = (double)c1h[k], c2k = (double)c2h[k];
        double ddvr = rdx * ((c1k * dmue * (double)u[ue] + (c1k * mue + c2k) * (d_u ? d_u[ue] : 0.0)) * inv_msfu_e
                           - (c1k * dmuw * (double)u[uw] + (c1k * muw + c2k) * (d_u ? d_u[uw] : 0.0)) * inv_msfu_w)
                    + rdy * ((c1k * dmun * (double)v[vn] + (c1k * mun + c2k) * (d_v ? d_v[vn] : 0.0)) * inv_msfv_n
                           - (c1k * dmus * (double)v[vs] + (c1k * mus + c2k) * (d_v ? d_v[vs] : 0.0)) * inv_msfv_s);
        dmdt_pp += (double)dnw[k] * (m2 * dvp_l[k]);
        ddmdt_pp += (double)dnw[k] * (m2 * ddvp_l[k]);
        ddmdt_rf += (double)dnw[k] * (m2 * ddvr);
    }
    double drmu = d_rmu_t ? d_rmu_t[c] : 0.0;
    double dmass = ddmdt_pp + ddmdt_rf + drmu;
    j_mudf[c] = write_mudf ? dmass : (d_mudf ? d_mudf[c] : 0.0);
    j_mu_pp[c] = (d_mu_pp ? d_mu_pp[c] : 0.0) + dtau * dmass;

    double ww_l[AC_MAX_LEV], dww_l[AC_MAX_LEV];
    ww_l[0] = 0.0; dww_l[0] = 0.0; j_ww_pp[c] = 0.0;
    double wwk = 0.0, dwwk = 0.0;
    for (int kk = 1; kk < nz; ++kk) {
        int k = kk - 1;
        wwk -= (double)dnw[k] * ((double)c1h[k] * (dmdt_pp + (double)rmu_t[c]) + m2 * dvp_l[k]) * inv_msft;
        dwwk -= (double)dnw[k] * ((double)c1h[k] * (ddmdt_pp + drmu) + m2 * ddvp_l[k]) * inv_msft;
        ww_l[kk] = wwk; dww_l[kk] = dwwk;
        j_ww_pp[(size_t)kk * st + c] = dwwk;
    }
    ww_l[nz] = 0.0; dww_l[nz] = 0.0; j_ww_pp[(size_t)nz * st + c] = 0.0;

    auto tval = [&](int kk, size_t col) {
        return (double)thb[(size_t)kk * bstr + (base3d ? col : 0)] + (double)thp[(size_t)kk * st + col];
    };
    auto dtval = [&](int kk, size_t col) {
        return ((base3d && d_thb) ? d_thb[(size_t)kk * st + col] : 0.0)
             + (d_thp ? d_thp[(size_t)kk * st + col] : 0.0);
    };

    double dwdtn_k = 0.0;
    for (int k = 0; k < nz; ++k) {
        double dwdtn_kp1 = 0.0;
        if (k + 1 < nz) {
            double tf = (double)fnm[k + 1] * tval(k + 1, c) + (double)fnp[k + 1] * tval(k, c);
            double dtf = (double)fnm[k + 1] * dtval(k + 1, c) + (double)fnp[k + 1] * dtval(k, c);
            dwdtn_kp1 = dww_l[k + 1] * tf + ww_l[k + 1] * dtf;
        }
        double t_c = tval(k, c), dt_c = dtval(k, c);
        double t_ip = tval(k, ce), dt_ip = dtval(k, ce);
        double t_im = tval(k, cw), dt_im = dtval(k, cw);
        double t_jp = tval(k, cn), dt_jp = dtval(k, cn);
        double t_jm = tval(k, cs), dt_jm = dtval(k, cs);
        size_t ue = I3S(k, j, i + 1, ny, nxf), uw = I3S(k, j, i, ny, nxf);
        size_t vn = I3S(k, j + 1, i, ny + 1, nx), vs = I3S(k, j, i, ny + 1, nx);
        double dhx = 0.5 * rdx * (
            (d_u_pp ? d_u_pp[ue] : 0.0) * (t_ip + t_c) + (double)u_pp[ue] * (dt_ip + dt_c)
          - (d_u_pp ? d_u_pp[uw] : 0.0) * (t_c + t_im) - (double)u_pp[uw] * (dt_c + dt_im));
        double dhy = 0.5 * rdy * (
            (d_v_pp ? d_v_pp[vn] : 0.0) * (t_jp + t_c) + (double)v_pp[vn] * (dt_jp + dt_c)
          - (d_v_pp ? d_v_pp[vs] : 0.0) * (t_c + t_jm) - (double)v_pp[vs] * (dt_c + dt_jm));
        size_t ci = (size_t)k * st + c;
        j_th_pp[ci] = (d_th_pp ? d_th_pp[ci] : 0.0)
                    + dtau * msft_c * ((d_rth_t ? d_rth_t[ci] : 0.0)
                                       - (msft_c * (dhx + dhy) + (double)rdnw[k] * (dwdtn_kp1 - dwdtn_k)));
        dwdtn_k = dwdtn_kp1;
    }
}

// ============================================================================
// 5. advance_w_phi_msf: exact transpose Thomas BWD + FP64 JVP (0 atomicAdd!)
//    Derived from gpuwm/core/kernels/acoustic.cu
//    Source SHA-256: f77019d65f9d8e37b4e57a234e9d0dba5618586891a38b3bc24e31fa31a3d39b
// ============================================================================
extern "C" __global__
void advance_w_phi_msf_bwd_p1(
    const float* __restrict__ w_pp, const float* __restrict__ ph_pp,
    const float* __restrict__ rw_t, const float* __restrict__ rph_t,
    const float* __restrict__ ww_pp,
    const float* __restrict__ mu_pp, const float* __restrict__ mu_pp_old,
    const float* __restrict__ th_pp, const float* __restrict__ th_pp_old,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ alt, const float* __restrict__ c2a,
    const float* __restrict__ a, const float* __restrict__ alpha,
    const float* __restrict__ gam,
    const float* __restrict__ mup,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ w_ref, const float* __restrict__ ht,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    const float* __restrict__ msft,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    double dtau, double epssm, double dampmag, double zdamp,
    int boundary_x, int boundary_y, int spec_zone, int base3d, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ cot_w,
    const double* __restrict__ cot_ph,
    const double* __restrict__ cot_p,
    const double* __restrict__ cot_al,
    double* __restrict__ g_w, double* __restrict__ g_ph,
    double* __restrict__ g_rw_t, double* __restrict__ g_rph_t,
    double* __restrict__ g_ww_pp,
    double* __restrict__ g_mu_pp, double* __restrict__ g_mu_pp_old,
    double* __restrict__ g_th_pp, double* __restrict__ g_th_pp_old,
    double* __restrict__ g_thp, double* __restrict__ g_thb,
    double* __restrict__ g_php, double* __restrict__ g_phb,
    double* __restrict__ g_alt, double* __restrict__ g_c2a,
    double* __restrict__ g_a, double* __restrict__ g_alpha,
    double* __restrict__ g_gam, double* __restrict__ g_mup,
    double* __restrict__ g_w_ref, double* __restrict__ g_mub2d,
    double* __restrict__ g_cqw,
    double* __restrict__ g_p, double* __restrict__ g_al,
    double* __restrict__ bw_bc_buf)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (is_ring) {
        for (int k = 0; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            if (g_w && cot_w) g_w[f] += cot_w[f];
            if (g_ph && cot_ph) g_ph[f] += cot_ph[f];
        }
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + c;
            if (g_p && cot_p) g_p[h] += cot_p[h];
            if (g_al && cot_al) g_al[h] += cot_al[h];
        }
        bw_bc_buf[c] = 0.0;
        return;
    }

    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mub_c = (double)mub2d[c];
    double mup_c = (double)mup[c];
    double mupp_c = (double)mu_pp[c];
    double mupp_old_c = (double)mu_pp_old[c];
    double mut = mub_c + mup_c;
    double muts = mut + mupp_c;
    double muave = 0.5 * ((1.0 + epssm) * mupp_c + (1.0 - epssm) * mupp_old_c);
    double msf_c = (double)msft[c];
    double msf_i = 1.0 / msf_c;

    double rhs_raw[AC_MAX_LEV], rhs[AC_MAX_LEV];
    rhs[0] = 0.0; rhs_raw[0] = 0.0;
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        rhs_raw[k] = dtau * ((double)rph_t[f] + 0.5 * G_CONST * (1.0 - epssm) * (double)w_pp[f]);
    }
    double wd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) {
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[(size_t)m * st + c];
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[(size_t)(m + 1) * st + c];
        wd[m] = 0.5 * ((double)ww_pp[(size_t)(m + 1) * st + c] + (double)ww_pp[(size_t)m * st + c])
              * (double)rdnw[m] * (ph_hi - ph_lo);
    }
    for (int k = 1; k < nz; ++k) {
        rhs_raw[k] -= dtau * ((double)fnm[k] * wd[k] + (double)fnp[k] * wd[k - 1]);
    }
    for (int k = 1; k <= nz; ++k) {
        rhs[k] = (double)ph_pp[(size_t)k * st + c] + msf_c * rhs_raw[k] / ((double)c1f[k] * mut + (double)c2f[k]);
    }
    if (top_lid) rhs[nz] = 0.0;

    double w_bc;
    {
        int ip = boundary_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        int im = boundary_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
        int jp = boundary_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        int jm = boundary_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
        int nxf = nx + 1;
        size_t cip = (size_t)j * nx + ip, cim = (size_t)j * nx + im;
        size_t cjp = (size_t)jp * nx + i, cjm = (size_t)jm * nx + i;
        double ue = cf1 * (double)u_pp[I3S(0, j, i + 1, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, j, i + 1, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, j, i + 1, ny, nxf)];
        double uw = cf1 * (double)u_pp[I3S(0, j, i, ny, nxf)]
                  + cf2 * (double)u_pp[I3S(1, j, i, ny, nxf)]
                  + cf3 * (double)u_pp[I3S(2, j, i, ny, nxf)];
        double vn = cf1 * (double)v_pp[I3S(0, j + 1, i, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, j + 1, i, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, j + 1, i, ny + 1, nx)];
        double vs = cf1 * (double)v_pp[I3S(0, j, i, ny + 1, nx)]
                  + cf2 * (double)v_pp[I3S(1, j, i, ny + 1, nx)]
                  + cf3 * (double)v_pp[I3S(2, j, i, ny + 1, nx)];
        w_bc = msf_c * (0.5 * rdy * (((double)ht[cjp] - (double)ht[c]) * vn + ((double)ht[c] - (double)ht[cjm]) * vs)
                      + 0.5 * rdx * (((double)ht[cip] - (double)ht[c]) * ue + ((double)ht[c] - (double)ht[cim]) * uw));
    }

    double t2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        t2[k] = 0.5 * ((1.0 + epssm) * (double)th_pp[h] + (1.0 - epssm) * (double)th_pp_old[h])
              / (chm_s * th_ref);
    }

    double w_rhs[AC_MAX_LEV];
    w_rhs[0] = w_bc;
    for (int k = 1; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        size_t hm = h - st;
        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k])
                      + (1.0 - epssm) * ((double)ph_pp[(size_t)(k + 1) * st + c] - (double)ph_pp[h]);
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1])
                      + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double cq = moist_cq ? (double)cqw[h] : 1.0;
        double pg = 0.5 * dtau * G_CONST * (double)rdn[k]
                  * ((double)c2a[h] * (double)rdnw[k] / ((double)c1h[k] * mut + (double)c2h[k]) * dph_up
                     - (double)c2a[hm] * (double)rdnw[k - 1] / ((double)c1h[k - 1] * mut + (double)c2h[k - 1]) * dph_dn);
        double buoy = dtau * G_CONST * ((double)rdn[k] * ((double)c2a[h] * (double)alt[h] * t2[k]
                                                          - (double)c2a[hm] * (double)alt[hm] * t2[k - 1])
                                        - (double)c1f[k] * muave);
        w_rhs[k] = (double)w_pp[h] + dtau * (double)rw_t[h] + msf_i * (cq * pg + buoy);
    }
    if (top_lid) {
        w_rhs[nz] = 0.0;
    } else {
        size_t h = (size_t)(nz - 1) * st + c;
        size_t f = (size_t)nz * st + c;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1])
                      + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        w_rhs[nz] = (double)w_pp[f] + dtau * (double)rw_t[f]
                  + msf_i * (-dtau * G_CONST * (double)c2a[h] * (double)rdnw[nz - 1] * (double)rdnw[nz - 1]
                             / ((double)c1h[nz - 1] * mut + (double)c2h[nz - 1]) * dph_dn
                             - dtau * G_CONST * (2.0 * (double)rdnw[nz - 1] * (double)c2a[h] * (double)alt[h] * t2[nz - 1]
                                                 + (double)c1f[nz] * muave));
    }

    double w_fwd[AC_MAX_LEV], w_sol[AC_MAX_LEV], w_dmp[AC_MAX_LEV];
    w_fwd[0] = w_rhs[0];
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        w_fwd[k] = (w_rhs[k] - (double)a[f] * w_fwd[k - 1]) * (double)alpha[f];
    }
    w_sol[nz] = w_fwd[nz];
    for (int k = nz - 1; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        w_sol[k] = w_fwd[k] - (double)gam[f] * w_sol[k + 1];
    }
    w_sol[0] = w_fwd[0];

    w_dmp[0] = w_sol[0];
    double htop = 0.0, hbot = 0.0;
    if (dampmag > 0.0) {
        htop = ((double)phb[(size_t)nz * bstr + boff] + (double)php[(size_t)nz * st + c]) / G_CONST;
        hbot = htop - zdamp;
    }
    for (int k = 1; k <= nz; ++k) {
        w_dmp[k] = w_sol[k];
        if (dampmag > 0.0) {
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[(size_t)k * st + c]) / G_CONST;
            if (hk >= hbot) {
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double sn = sin(ang);
                double dw = dampmag * sn * sn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k];
                size_t f = (size_t)k * st + c;
                w_dmp[k] = (w_sol[k] - dw * cfm * (double)w_ref[f]) / (1.0 + dw);
            }
        }
    }

    double ph_new[AC_MAX_LEV];
    double ph_coef = msf_c * 0.5 * dtau * G_CONST * (1.0 + epssm);
    ph_new[0] = (double)ph_pp[c];
    for (int k = 1; k <= nz; ++k) {
        ph_new[k] = rhs[k] + ph_coef * w_dmp[k] / ((double)c1f[k] * muts + (double)c2f[k]);
    }

    // ---- Reverse pass in FP64 ----
    double bw[AC_MAX_LEV], bph_new[AC_MAX_LEV], brhs[AC_MAX_LEV];
    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        bw[k] = cot_w ? cot_w[f] : 0.0;
        bph_new[k] = cot_ph ? cot_ph[f] : 0.0;
        brhs[k] = 0.0;
    }

    double b_mup_c = 0.0, b_mub_c = 0.0, b_mupp_c = 0.0;
    double b_mut = 0.0, b_muts = 0.0, b_muave = 0.0;

    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double bp = cot_p ? cot_p[h] : 0.0;
        double bal = cot_al ? cot_al[h] : 0.0;
        if (bp == 0.0 && bal == 0.0) continue;
        double b_thpp = 0.0, b_thp_l = 0.0, b_thb_l = 0.0, b_alt_l = 0.0, b_c2a_l = 0.0;
        double thb_k = (double)thb[(size_t)k * bstr + boff];
        diagnose_p_level_bwd(
            k, (size_t)c, st, base3d,
            ph_new[k], ph_new[k + 1],
            (double)th_pp[h], mupp_c, mup_c, mub_c,
            (double)thp[h], thb_k, (double)alt[h], (double)c2a[h],
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            bp, bal,
            bph_new[k], bph_new[k + 1],
            b_thpp, b_mupp_c, b_mup_c, b_mub_c,
            b_thp_l, b_thb_l, b_alt_l, b_c2a_l);
        if (g_th_pp) g_th_pp[h] += b_thpp;
        if (g_thp) g_thp[h] += b_thp_l;
        if (base3d && g_thb) g_thb[h] += b_thb_l;
        if (g_alt) g_alt[h] += b_alt_l;
        if (g_c2a) g_c2a[h] += b_c2a_l;
    }

    if (g_ph) g_ph[c] += bph_new[0];

    for (int k = 1; k <= nz; ++k) {
        double bph = bph_new[k];
        brhs[k] += bph;
        double cfms = (double)c1f[k] * muts + (double)c2f[k];
        bw[k] += bph * ph_coef / cfms;
        b_muts += bph * (-ph_coef * w_dmp[k] * (double)c1f[k] / (cfms * cfms));
    }

    if (dampmag > 0.0) {
        double b_htop_total = 0.0;
        for (int k = 1; k <= nz; ++k) {
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[(size_t)k * st + c]) / G_CONST;
            if (hk >= hbot) {
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double sn = sin(ang);
                double dw = dampmag * sn * sn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k];
                size_t f = (size_t)k * st + c;
                double wr = (double)w_ref[f];
                double bw_out = bw[k];
                double inv1p = 1.0 / (1.0 + dw);
                bw[k] = bw_out * inv1p;
                if (g_w_ref) g_w_ref[f] += -bw_out * dw * cfm * inv1p;
                b_mut += -bw_out * dw * wr * inv1p * (double)c1f[k];
                double b_dw = bw_out * (-cfm * wr - w_dmp[k]) * inv1p;
                double b_sn = b_dw * (2.0 * dampmag * sn);
                double b_hdiff = b_sn * cos(ang) * (1.5707963267948966 / zdamp);
                double b_hk = b_hdiff / G_CONST;
                if (g_php) g_php[f] += b_hk;
                if (base3d && g_phb) g_phb[f] += b_hk;
                b_htop_total -= b_hk;
            }
        }
        size_t ftop = (size_t)nz * st + c;
        if (g_php) g_php[ftop] += b_htop_total;
        if (base3d && g_phb) g_phb[ftop] += b_htop_total;
    }

    for (int k = 1; k <= nz - 1; ++k) {
        size_t f = (size_t)k * st + c;
        if (g_gam) g_gam[f] += -w_sol[k + 1] * bw[k];
        bw[k + 1] += -(double)gam[f] * bw[k];
    }
    double bw_rhs[AC_MAX_LEV];
    for (int k = nz; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        if (g_alpha) g_alpha[f] += (w_rhs[k] - (double)a[f] * w_fwd[k - 1]) * bw[k];
        double tmp = (double)alpha[f] * bw[k];
        bw_rhs[k] = tmp;
        if (g_a) g_a[f] += -w_fwd[k - 1] * tmp;
        bw[k - 1] += -(double)a[f] * tmp;
    }
    bw_bc_buf[c] = bw[0] * msf_c;

    double bt2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) bt2[k] = 0.0;

    if (!top_lid) {
        double bwr = bw_rhs[nz];
        double bwr_m = bwr * msf_i;
        size_t h = (size_t)(nz - 1) * st + c;
        size_t f = (size_t)nz * st + c;
        if (g_w) g_w[f] += bwr;
        if (g_rw_t) g_rw_t[f] += bwr * dtau;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1])
                      + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double coef = -dtau * G_CONST * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        if (g_c2a) g_c2a[h] += bwr_m * (coef / chm * dph_dn - dtau * G_CONST * 2.0 * (double)rdnw[nz - 1] * (double)alt[h] * t2[nz - 1]);
        b_mut += bwr_m * (-coef * (double)c2a[h] * dph_dn * (double)c1h[nz - 1] / (chm * chm));
        double b_dph_dn = bwr_m * coef * (double)c2a[h] / chm;
        brhs[nz] += b_dph_dn * (1.0 + epssm);
        brhs[nz - 1] -= b_dph_dn * (1.0 + epssm);
        if (g_ph) {
            g_ph[f] += b_dph_dn * (1.0 - epssm);
            g_ph[h] -= b_dph_dn * (1.0 - epssm);
        }
        double b_buoy_t = -bwr_m * dtau * G_CONST * 2.0 * (double)rdnw[nz - 1];
        if (g_alt) g_alt[h] += b_buoy_t * (double)c2a[h] * t2[nz - 1];
        bt2[nz - 1] += b_buoy_t * (double)c2a[h] * (double)alt[h];
        b_muave += -bwr_m * dtau * G_CONST * (double)c1f[nz];
    }

    for (int k = 1; k < nz; ++k) {
        double bwr = bw_rhs[k];
        if (bwr == 0.0) continue;
        double bwr_m = bwr * msf_i;
        size_t h = (size_t)k * st + c;
        size_t hm = h - st;
        size_t hp = h + st;
        if (g_w) g_w[h] += bwr;
        if (g_rw_t) g_rw_t[h] += bwr * dtau;

        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k])
                      + (1.0 - epssm) * ((double)ph_pp[hp] - (double)ph_pp[h]);
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1])
                      + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double chm_k = (double)c1h[k] * mut + (double)c2h[k];
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double t_up = (double)c2a[h] * (double)rdnw[k] / chm_k * dph_up;
        double t_dn = (double)c2a[hm] * (double)rdnw[k - 1] / chm_km * dph_dn;
        double pg_coef = 0.5 * dtau * G_CONST * (double)rdn[k];
        double pg = pg_coef * (t_up - t_dn);
        double cq = moist_cq ? (double)cqw[h] : 1.0;

        if (moist_cq && g_cqw) g_cqw[h] += bwr_m * pg;
        double b_pg = bwr_m * cq * pg_coef;

        if (g_c2a) g_c2a[h] += b_pg * (double)rdnw[k] / chm_k * dph_up;
        b_mut += b_pg * (-t_up * (double)c1h[k] / chm_k);
        double b_dph_up = b_pg * (double)c2a[h] * (double)rdnw[k] / chm_k;
        brhs[k + 1] += b_dph_up * (1.0 + epssm);
        brhs[k] -= b_dph_up * (1.0 + epssm);
        if (g_ph) { g_ph[hp] += b_dph_up * (1.0 - epssm); g_ph[h] -= b_dph_up * (1.0 - epssm); }

        double b_tdn = -b_pg;
        if (g_c2a) g_c2a[hm] += b_tdn * (double)rdnw[k - 1] / chm_km * dph_dn;
        b_mut += b_tdn * (-t_dn * (double)c1h[k - 1] / chm_km);
        double b_dph_dn = b_tdn * (double)c2a[hm] * (double)rdnw[k - 1] / chm_km;
        brhs[k] += b_dph_dn * (1.0 + epssm);
        brhs[k - 1] -= b_dph_dn * (1.0 + epssm);
        if (g_ph) { g_ph[h] += b_dph_dn * (1.0 - epssm); g_ph[hm] -= b_dph_dn * (1.0 - epssm); }

        double b_buoy = bwr_m * dtau * G_CONST * (double)rdn[k];
        if (g_c2a) {
            g_c2a[h] += b_buoy * (double)alt[h] * t2[k];
            g_c2a[hm] -= b_buoy * (double)alt[hm] * t2[k - 1];
        }
        if (g_alt) {
            g_alt[h] += b_buoy * (double)c2a[h] * t2[k];
            g_alt[hm] -= b_buoy * (double)c2a[hm] * t2[k - 1];
        }
        bt2[k] += b_buoy * (double)c2a[h] * (double)alt[h];
        bt2[k - 1] -= b_buoy * (double)c2a[hm] * (double)alt[hm];
        b_muave -= bwr_m * dtau * G_CONST * (double)c1f[k];
    }

    for (int k = 0; k < nz; ++k) {
        double bt = bt2[k];
        if (bt == 0.0) continue;
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        double den = chm_s * th_ref;
        if (g_th_pp) g_th_pp[h] += bt * 0.5 * (1.0 + epssm) / den;
        if (g_th_pp_old) g_th_pp_old[h] += bt * 0.5 * (1.0 - epssm) / den;
        b_muts += bt * (-t2[k] * (double)c1h[k] / chm_s);
        double b_thref = bt * (-t2[k] / th_ref);
        if (g_thp) g_thp[h] += b_thref;
        if (base3d && g_thb) g_thb[h] += b_thref;
    }

    if (top_lid) brhs[nz] = 0.0;
    double bwd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) bwd[m] = 0.0;

    for (int k = 1; k <= nz; ++k) {
        double br = brhs[k];
        if (br == 0.0) continue;
        size_t f = (size_t)k * st + c;
        if (g_ph) g_ph[f] += br;
        double cfm = (double)c1f[k] * mut + (double)c2f[k];
        double br_raw = br * msf_c / cfm;
        b_mut += br * (-msf_c * rhs_raw[k] * (double)c1f[k] / (cfm * cfm));
        if (g_rph_t) g_rph_t[f] += br_raw * dtau;
        if (g_w) g_w[f] += br_raw * dtau * 0.5 * G_CONST * (1.0 - epssm);
        if (k < nz) {
            bwd[k] -= br_raw * dtau * (double)fnm[k];
            bwd[k - 1] -= br_raw * dtau * (double)fnp[k];
        }
    }
    for (int m = 0; m < nz; ++m) {
        double bw_m = bwd[m];
        if (bw_m == 0.0) continue;
        size_t fm = (size_t)m * st + c;
        size_t fp = (size_t)(m + 1) * st + c;
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[fm];
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[fp];
        double wsum = 0.5 * ((double)ww_pp[fp] + (double)ww_pp[fm]);
        double b_wsum = bw_m * (double)rdnw[m] * (ph_hi - ph_lo);
        if (g_ww_pp) {
            g_ww_pp[fp] += 0.5 * b_wsum;
            g_ww_pp[fm] += 0.5 * b_wsum;
        }
        double b_dph = bw_m * wsum * (double)rdnw[m];
        if (g_php) { g_php[fp] += b_dph; g_php[fm] -= b_dph; }
        if (base3d && g_phb) { g_phb[fp] += b_dph; g_phb[fm] -= b_dph; }
    }

    b_mut += b_muts;
    b_mupp_c += b_muts;
    b_mub_c += b_mut;
    b_mup_c += b_mut;
    b_mupp_c += b_muave * 0.5 * (1.0 + epssm);
    if (g_mu_pp_old) g_mu_pp_old[c] += b_muave * 0.5 * (1.0 - epssm);
    if (g_mup) g_mup[c] += b_mup_c;
    if (g_mub2d) g_mub2d[c] += b_mub_c;
    if (g_mu_pp) g_mu_pp[c] += b_mupp_c;
}

extern "C" __global__
void advance_w_phi_msf_jvp(
    const float* __restrict__ w_pp, const float* __restrict__ ph_pp,
    const float* __restrict__ rw_t, const float* __restrict__ rph_t,
    const float* __restrict__ ww_pp,
    const float* __restrict__ mu_pp, const float* __restrict__ mu_pp_old,
    const float* __restrict__ th_pp, const float* __restrict__ th_pp_old,
    const float* __restrict__ thp, const float* __restrict__ thb,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ alt, const float* __restrict__ c2a,
    const float* __restrict__ a, const float* __restrict__ alpha,
    const float* __restrict__ gam,
    const float* __restrict__ mup,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ w_ref, const float* __restrict__ ht,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    const float* __restrict__ msft,
    double cf1, double cf2, double cf3, double rdx, double rdy,
    double dtau, double epssm, double dampmag, double zdamp,
    int boundary_x, int boundary_y, int spec_zone, int base3d, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ d_w, const double* __restrict__ d_ph,
    const double* __restrict__ d_rw_t, const double* __restrict__ d_rph_t,
    const double* __restrict__ d_ww_pp,
    const double* __restrict__ d_mu_pp, const double* __restrict__ d_mu_pp_old,
    const double* __restrict__ d_th_pp, const double* __restrict__ d_th_pp_old,
    const double* __restrict__ d_thp, const double* __restrict__ d_thb,
    const double* __restrict__ d_php, const double* __restrict__ d_phb,
    const double* __restrict__ d_alt, const double* __restrict__ d_c2a,
    const double* __restrict__ d_a, const double* __restrict__ d_alpha,
    const double* __restrict__ d_gam, const double* __restrict__ d_mup,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_w_ref, const double* __restrict__ d_ht,
    const double* __restrict__ d_mub2d, const double* __restrict__ d_cqw,
    const double* __restrict__ d_p, const double* __restrict__ d_al,
    double* __restrict__ j_w, double* __restrict__ j_ph,
    double* __restrict__ j_p, double* __restrict__ j_al)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > AC_MAX_LEV) return;
    int j = c / nx, i = c - j * nx;
    size_t st = (size_t)ny * nx;
    bool is_ring = (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);

    if (is_ring) {
        for (int k = 0; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            j_w[f] = d_w ? d_w[f] : 0.0;
            j_ph[f] = d_ph ? d_ph[f] : 0.0;
        }
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + c;
            j_p[h] = d_p ? d_p[h] : 0.0;
            j_al[h] = d_al ? d_al[h] : 0.0;
        }
        return;
    }

    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mub_c = (double)mub2d[c], dmub_c = d_mub2d ? d_mub2d[c] : 0.0;
    double mup_c = (double)mup[c], dmup_c = d_mup ? d_mup[c] : 0.0;
    double mupp_c = (double)mu_pp[c], dmupp_c = d_mu_pp ? d_mu_pp[c] : 0.0;
    double mupp_old_c = (double)mu_pp_old[c], dmupp_old_c = d_mu_pp_old ? d_mu_pp_old[c] : 0.0;
    double mut = mub_c + mup_c, dmut = dmub_c + dmup_c;
    double muts = mut + mupp_c, dmuts = dmut + dmupp_c;
    double muave = 0.5 * ((1.0 + epssm) * mupp_c + (1.0 - epssm) * mupp_old_c);
    double dmuave = 0.5 * ((1.0 + epssm) * dmupp_c + (1.0 - epssm) * dmupp_old_c);
    double msf_c = (double)msft[c];
    double msf_i = 1.0 / msf_c;

    double rhs_raw[AC_MAX_LEV], drhs_raw[AC_MAX_LEV], rhs[AC_MAX_LEV], drhs[AC_MAX_LEV];
    rhs[0] = 0.0; drhs[0] = 0.0;
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        rhs_raw[k] = dtau * ((double)rph_t[f] + 0.5 * G_CONST * (1.0 - epssm) * (double)w_pp[f]);
        drhs_raw[k] = dtau * ((d_rph_t ? d_rph_t[f] : 0.0) + 0.5 * G_CONST * (1.0 - epssm) * (d_w ? d_w[f] : 0.0));
    }
    double wd[AC_MAX_LEV], dwd[AC_MAX_LEV];
    for (int m = 0; m < nz; ++m) {
        size_t fm = (size_t)m * st + c, fp = (size_t)(m + 1) * st + c;
        double ph_lo = (double)phb[(size_t)m * bstr + boff] + (double)php[fm];
        double dph_lo = ((base3d && d_phb) ? d_phb[fm] : 0.0) + (d_php ? d_php[fm] : 0.0);
        double ph_hi = (double)phb[(size_t)(m + 1) * bstr + boff] + (double)php[fp];
        double dph_hi = ((base3d && d_phb) ? d_phb[fp] : 0.0) + (d_php ? d_php[fp] : 0.0);
        double ws = 0.5 * ((double)ww_pp[fp] + (double)ww_pp[fm]);
        double dws = 0.5 * ((d_ww_pp ? d_ww_pp[fp] + d_ww_pp[fm] : 0.0));
        wd[m] = ws * (double)rdnw[m] * (ph_hi - ph_lo);
        dwd[m] = (dws * (ph_hi - ph_lo) + ws * (dph_hi - dph_lo)) * (double)rdnw[m];
    }
    for (int k = 1; k < nz; ++k) {
        rhs_raw[k] -= dtau * ((double)fnm[k] * wd[k] + (double)fnp[k] * wd[k - 1]);
        drhs_raw[k] -= dtau * ((double)fnm[k] * dwd[k] + (double)fnp[k] * dwd[k - 1]);
    }
    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double cfm = (double)c1f[k] * mut + (double)c2f[k];
        double dcfm = (double)c1f[k] * dmut;
        rhs[k] = (double)ph_pp[f] + msf_c * rhs_raw[k] / cfm;
        drhs[k] = (d_ph ? d_ph[f] : 0.0) + msf_c * (drhs_raw[k] * cfm - rhs_raw[k] * dcfm) / (cfm * cfm);
    }
    if (top_lid) { rhs[nz] = 0.0; drhs[nz] = 0.0; }

    double w_l[AC_MAX_LEV], dw_l[AC_MAX_LEV];
    {
        int ip = boundary_x ? min(i + 1, nx - 1) : (i + 1) % nx;
        int im = boundary_x ? max(i - 1, 0)      : (i - 1 + nx) % nx;
        int jp = boundary_y ? min(j + 1, ny - 1) : (j + 1) % ny;
        int jm = boundary_y ? max(j - 1, 0)      : (j - 1 + ny) % ny;
        int nxf = nx + 1;
        size_t cip = (size_t)j * nx + ip, cim = (size_t)j * nx + im;
        size_t cjp = (size_t)jp * nx + i, cjm = (size_t)jm * nx + i;
        auto lin3 = [&](const float* arr, size_t i0, size_t i1, size_t i2) {
            return cf1 * (double)arr[i0] + cf2 * (double)arr[i1] + cf3 * (double)arr[i2];
        };
        auto dlin3 = [&](const double* arr, size_t i0, size_t i1, size_t i2) {
            return arr ? (cf1 * arr[i0] + cf2 * arr[i1] + cf3 * arr[i2]) : 0.0;
        };
        double ue = lin3(u_pp, I3S(0,j,i+1,ny,nxf), I3S(1,j,i+1,ny,nxf), I3S(2,j,i+1,ny,nxf));
        double due = dlin3(d_u_pp, I3S(0,j,i+1,ny,nxf), I3S(1,j,i+1,ny,nxf), I3S(2,j,i+1,ny,nxf));
        double uw = lin3(u_pp, I3S(0,j,i,ny,nxf), I3S(1,j,i,ny,nxf), I3S(2,j,i,ny,nxf));
        double duw = dlin3(d_u_pp, I3S(0,j,i,ny,nxf), I3S(1,j,i,ny,nxf), I3S(2,j,i,ny,nxf));
        double vn = lin3(v_pp, I3S(0,j+1,i,ny+1,nx), I3S(1,j+1,i,ny+1,nx), I3S(2,j+1,i,ny+1,nx));
        double dvn = dlin3(d_v_pp, I3S(0,j+1,i,ny+1,nx), I3S(1,j+1,i,ny+1,nx), I3S(2,j+1,i,ny+1,nx));
        double vs = lin3(v_pp, I3S(0,j,i,ny+1,nx), I3S(1,j,i,ny+1,nx), I3S(2,j,i,ny+1,nx));
        double dvs = dlin3(d_v_pp, I3S(0,j,i,ny+1,nx), I3S(1,j,i,ny+1,nx), I3S(2,j,i,ny+1,nx));
        double hc = (double)ht[c], dhc = d_ht ? d_ht[c] : 0.0;
        double hjp = (double)ht[cjp], dhjp = d_ht ? d_ht[cjp] : 0.0;
        double hjm = (double)ht[cjm], dhjm = d_ht ? d_ht[cjm] : 0.0;
        double hip = (double)ht[cip], dhip = d_ht ? d_ht[cip] : 0.0;
        double him = (double)ht[cim], dhim = d_ht ? d_ht[cim] : 0.0;
        w_l[0] = msf_c * (0.5 * rdy * ((hjp - hc) * vn + (hc - hjm) * vs)
                        + 0.5 * rdx * ((hip - hc) * ue + (hc - him) * uw));
        dw_l[0] = msf_c * (0.5 * rdy * ((dhjp - dhc) * vn + (hjp - hc) * dvn + (dhc - dhjm) * vs + (hc - hjm) * dvs)
                         + 0.5 * rdx * ((dhip - dhc) * ue + (hip - hc) * due + (dhc - dhim) * uw + (hc - him) * duw));
    }

    double t2[AC_MAX_LEV], dt2[AC_MAX_LEV];
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double th_ref = (double)thb[(size_t)k * bstr + boff] + (double)thp[h];
        double dth_ref = ((base3d && d_thb) ? d_thb[h] : 0.0) + (d_thp ? d_thp[h] : 0.0);
        double chm_s = (double)c1h[k] * muts + (double)c2h[k];
        double dchm_s = (double)c1h[k] * dmuts;
        double num = 0.5 * ((1.0 + epssm) * (double)th_pp[h] + (1.0 - epssm) * (double)th_pp_old[h]);
        double dnum = 0.5 * ((1.0 + epssm) * (d_th_pp ? d_th_pp[h] : 0.0) + (1.0 - epssm) * (d_th_pp_old ? d_th_pp_old[h] : 0.0));
        double den = chm_s * th_ref;
        double dden = dchm_s * th_ref + chm_s * dth_ref;
        t2[k] = num / den;
        dt2[k] = (dnum * den - num * dden) / (den * den);
    }

    for (int k = 1; k < nz; ++k) {
        size_t h = (size_t)k * st + c, hm = h - st, hp = h + st;
        double dph_up = (1.0 + epssm) * (rhs[k + 1] - rhs[k]) + (1.0 - epssm) * ((double)ph_pp[hp] - (double)ph_pp[h]);
        double ddph_up = (1.0 + epssm) * (drhs[k + 1] - drhs[k]) + (1.0 - epssm) * ((d_ph ? d_ph[hp] - d_ph[h] : 0.0));
        double dph_dn = (1.0 + epssm) * (rhs[k] - rhs[k - 1]) + (1.0 - epssm) * ((double)ph_pp[h] - (double)ph_pp[hm]);
        double ddph_dn = (1.0 + epssm) * (drhs[k] - drhs[k - 1]) + (1.0 - epssm) * ((d_ph ? d_ph[h] - d_ph[hm] : 0.0));

        double chm_k = (double)c1h[k] * mut + (double)c2h[k], dchm_k = (double)c1h[k] * dmut;
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1], dchm_km = (double)c1h[k - 1] * dmut;
        double c2h_v = (double)c2a[h], dc2h_v = d_c2a ? d_c2a[h] : 0.0;
        double c2hm_v = (double)c2a[hm], dc2hm_v = d_c2a ? d_c2a[hm] : 0.0;
        double tu = c2h_v * (double)rdnw[k] / chm_k * dph_up;
        double dtu = (double)rdnw[k] * ((dc2h_v * dph_up + c2h_v * ddph_up) * chm_k - c2h_v * dph_up * dchm_k) / (chm_k * chm_k);
        double td = c2hm_v * (double)rdnw[k - 1] / chm_km * dph_dn;
        double dtd = (double)rdnw[k - 1] * ((dc2hm_v * dph_dn + c2hm_v * ddph_dn) * chm_km - c2hm_v * dph_dn * dchm_km) / (chm_km * chm_km);

        double pg_coef = 0.5 * dtau * G_CONST * (double)rdn[k];
        double pg = pg_coef * (tu - td), dpg = pg_coef * (dtu - dtd);
        double cq = moist_cq ? (double)cqw[h] : 1.0;
        double dcq = (moist_cq && d_cqw) ? d_cqw[h] : 0.0;

        double ah = (double)alt[h], dah = d_alt ? d_alt[h] : 0.0;
        double ahm = (double)alt[hm], dahm = d_alt ? d_alt[hm] : 0.0;
        double b1 = c2h_v * ah * t2[k], db1 = dc2h_v * ah * t2[k] + c2h_v * dah * t2[k] + c2h_v * ah * dt2[k];
        double b2 = c2hm_v * ahm * t2[k - 1], db2 = dc2hm_v * ahm * t2[k - 1] + c2hm_v * dahm * t2[k - 1] + c2hm_v * ahm * dt2[k - 1];
        double buoy = dtau * G_CONST * ((double)rdn[k] * (b1 - b2) - (double)c1f[k] * muave);
        double dbuoy = dtau * G_CONST * ((double)rdn[k] * (db1 - db2) - (double)c1f[k] * dmuave);

        w_l[k] = (double)w_pp[h] + dtau * (double)rw_t[h] + msf_i * (cq * pg + buoy);
        dw_l[k] = (d_w ? d_w[h] : 0.0) + dtau * (d_rw_t ? d_rw_t[h] : 0.0) + msf_i * (dcq * pg + cq * dpg + dbuoy);
    }
    if (top_lid) {
        w_l[nz] = 0.0; dw_l[nz] = 0.0;
    } else {
        size_t h = (size_t)(nz - 1) * st + c, f = (size_t)nz * st + c;
        double dph_dn = (1.0 + epssm) * (rhs[nz] - rhs[nz - 1]) + (1.0 - epssm) * ((double)ph_pp[f] - (double)ph_pp[h]);
        double ddph_dn = (1.0 + epssm) * (drhs[nz] - drhs[nz - 1]) + (1.0 - epssm) * ((d_ph ? d_ph[f] - d_ph[h] : 0.0));
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1], dchm = (double)c1h[nz - 1] * dmut;
        double c2v = (double)c2a[h], dc2v = d_c2a ? d_c2a[h] : 0.0;
        double ah = (double)alt[h], dah = d_alt ? d_alt[h] : 0.0;
        double coef = -dtau * G_CONST * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        double t1 = coef * c2v / chm * dph_dn;
        double dt1 = coef * ((dc2v * dph_dn + c2v * ddph_dn) * chm - c2v * dph_dn * dchm) / (chm * chm);
        double b1 = 2.0 * (double)rdnw[nz - 1] * c2v * ah * t2[nz - 1];
        double db1 = 2.0 * (double)rdnw[nz - 1] * (dc2v * ah * t2[nz - 1] + c2v * dah * t2[nz - 1] + c2v * ah * dt2[nz - 1]);
        w_l[nz] = (double)w_pp[f] + dtau * (double)rw_t[f] + msf_i * (t1 - dtau * G_CONST * (b1 + (double)c1f[nz] * muave));
        dw_l[nz] = (d_w ? d_w[f] : 0.0) + dtau * (d_rw_t ? d_rw_t[f] : 0.0) + msf_i * (dt1 - dtau * G_CONST * (db1 + (double)c1f[nz] * dmuave));
    }

    for (int k = 1; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double av = (double)a[f], dav = d_a ? d_a[f] : 0.0;
        double alv = (double)alpha[f], dalv = d_alpha ? d_alpha[f] : 0.0;
        double num = w_l[k] - av * w_l[k - 1];
        double dnum = dw_l[k] - dav * w_l[k - 1] - av * dw_l[k - 1];
        w_l[k] = num * alv;
        dw_l[k] = dnum * alv + num * dalv;
    }
    for (int k = nz - 1; k >= 1; --k) {
        size_t f = (size_t)k * st + c;
        double gv = (double)gam[f], dgv = d_gam ? d_gam[f] : 0.0;
        w_l[k] -= gv * w_l[k + 1];
        dw_l[k] -= dgv * w_l[k + 1] + gv * dw_l[k + 1];
    }

    if (dampmag > 0.0) {
        size_t ftop = (size_t)nz * st + c;
        double htop = ((double)phb[(size_t)nz * bstr + boff] + (double)php[ftop]) / G_CONST;
        double dhtop = (((base3d && d_phb) ? d_phb[ftop] : 0.0) + (d_php ? d_php[ftop] : 0.0)) / G_CONST;
        double hbot = htop - zdamp, dhbot = dhtop;
        for (int k = 1; k <= nz; ++k) {
            size_t f = (size_t)k * st + c;
            double hk = ((double)phb[(size_t)k * bstr + boff] + (double)php[f]) / G_CONST;
            if (hk >= hbot) {
                double dhk = (((base3d && d_phb) ? d_phb[f] : 0.0) + (d_php ? d_php[f] : 0.0)) / G_CONST;
                double ang = 1.5707963267948966 * (hk - hbot) / zdamp;
                double dang = 1.5707963267948966 * (dhk - dhbot) / zdamp;
                double sn = sin(ang), dsn = cos(ang) * dang;
                double dw = dampmag * sn * sn, ddw = 2.0 * dampmag * sn * dsn;
                double cfm = (double)c1f[k] * mut + (double)c2f[k], dcfm = (double)c1f[k] * dmut;
                double wr = (double)w_ref[f], dwr = d_w_ref ? d_w_ref[f] : 0.0;
                double num = w_l[k] - dw * cfm * wr;
                double dnum = dw_l[k] - (ddw * cfm * wr + dw * dcfm * wr + dw * cfm * dwr);
                double den = 1.0 + dw;
                w_l[k] = num / den;
                dw_l[k] = (dnum * den - num * ddw) / (den * den);
            }
        }
    }
    for (int k = 0; k <= nz; ++k) j_w[(size_t)k * st + c] = dw_l[k];

    double ph_new[AC_MAX_LEV], dph_new[AC_MAX_LEV];
    ph_new[0] = (double)ph_pp[c]; dph_new[0] = d_ph ? d_ph[c] : 0.0;
    j_ph[c] = dph_new[0];
    double ph_coef = msf_c * 0.5 * dtau * G_CONST * (1.0 + epssm);
    for (int k = 1; k <= nz; ++k) {
        double cfms = (double)c1f[k] * muts + (double)c2f[k], dcfms = (double)c1f[k] * dmuts;
        ph_new[k] = rhs[k] + ph_coef * w_l[k] / cfms;
        dph_new[k] = drhs[k] + ph_coef * (dw_l[k] * cfms - w_l[k] * dcfms) / (cfms * cfms);
        j_ph[(size_t)k * st + c] = dph_new[k];
    }

    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        double thb_k = (double)thb[(size_t)k * bstr + boff];
        double dthb_k = (base3d && d_thb) ? d_thb[h] : 0.0;
        diagnose_p_level_jvp(
            ph_new[k], dph_new[k], ph_new[k + 1], dph_new[k + 1],
            (double)th_pp[h], d_th_pp ? d_th_pp[h] : 0.0,
            mupp_c, dmupp_c, mup_c, dmup_c, mub_c, dmub_c,
            (double)thp[h], d_thp ? d_thp[h] : 0.0,
            thb_k, dthb_k,
            (double)alt[h], d_alt ? d_alt[h] : 0.0,
            (double)c2a[h], d_c2a ? d_c2a[h] : 0.0,
            (double)rdnw[k], (double)c1h[k], (double)c2h[k],
            j_p[h], j_al[h]);
    }
}

"""

_MODS: dict = {}


def _get_mod(nz: int | None = None):
    """The handler module, its per-thread column arrays sized for ``nz`` levels.

    Every column handler keeps up to sixteen float64 arrays of AC_MAX_LEV
    words per thread in local memory, and the driver reserves local memory
    for every thread the card can hold at once: at the old fixed bound (257)
    that is about 9 GB on a 188-SM card, whatever the domain size, and a
    launch on a shared card failed with CUDA_ERROR_OUT_OF_MEMORY.  Sized to
    the column (nz + 1 full levels) it is about a fifth of that at nz = 49.
    The arithmetic is the same at any bound.
    """
    lev = 257 if nz is None else int(nz) + 1
    return load_unit(_MODS, lev, _CUDA_SRC,
                     ("-std=c++17", f"-DAC_MAX_LEV={lev}", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"),
                     f"woof.ad.regional:acoustic_col_ad[{lev}]")

def _ptr(arr):
    return arr.data.ptr if arr is not None else 0

def _cot(cotangents_out, idx):
    v = cotangents_out.get(idx)
    if v is None:
        return None
    return cp.ascontiguousarray(v, dtype=W.dtype)


# ---------------------------------------------------------------------------
# 6. advance_frame_phi_w_ring
# ---------------------------------------------------------------------------
def bwd_advance_frame_phi_w_ring(meta_launch, pre_args, cotangents_out, grads_in):
    dtau = float(pre_args[21])
    spec_zone = int(pre_args[22])
    base3d = int(pre_args[23])
    nested = int(pre_args[24])
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    cot_ph = _cot(cotangents_out, 0)
    cot_w = _cot(cotangents_out, 1)
    cot_p = _cot(cotangents_out, 2)
    cot_al = _cot(cotangents_out, 3)
    if cot_ph is None and cot_w is None and cot_p is None and cot_al is None:
        return
    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    fn = _get_mod(nz).get_function("advance_frame_phi_w_ring_bwd")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[4], pre_args[5], pre_args[6],
            pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            pre_args[12], pre_args[13], pre_args[14], pre_args[15], pre_args[16],
            pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            W.scalar(dtau), np.int32(spec_zone), np.int32(base3d), np.int32(nested),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(cot_ph)), np.uint64(_ptr(cot_w)),
            np.uint64(_ptr(cot_p)), np.uint64(_ptr(cot_al)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
            np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(5))),
            np.uint64(_ptr(grads_in.get(6))), np.uint64(_ptr(grads_in.get(7))),
            np.uint64(_ptr(grads_in.get(8))), np.uint64(_ptr(grads_in.get(9))),
            np.uint64(_ptr(grads_in.get(10))), np.uint64(_ptr(grads_in.get(11))),
            np.uint64(_ptr(grads_in.get(12))), np.uint64(_ptr(grads_in.get(13))),
            np.uint64(_ptr(grads_in.get(14))), np.uint64(_ptr(grads_in.get(15))),
        ),
    )


def jvp_advance_frame_phi_w_ring(pre_args, tangents_in):
    dtau = float(pre_args[21])
    spec_zone = int(pre_args[22])
    base3d = int(pre_args[23])
    nested = int(pre_args[24])
    nz, ny, nx = int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    j_ph = cp.zeros(pre_args[0].shape, dtype=W.dtype)
    j_w = cp.zeros(pre_args[1].shape, dtype=W.dtype)
    j_p = cp.zeros(pre_args[2].shape, dtype=W.dtype)
    j_al = cp.zeros(pre_args[3].shape, dtype=W.dtype)
    t = [cp.ascontiguousarray(tangents_in[i], dtype=W.dtype) if i in tangents_in else None for i in range(16)]
    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    fn = _get_mod(nz).get_function("advance_frame_phi_w_ring_jvp")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[4], pre_args[5], pre_args[6],
            pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            pre_args[12], pre_args[13], pre_args[14], pre_args[15], pre_args[16],
            pre_args[17], pre_args[18], pre_args[19], pre_args[20],
            W.scalar(dtau), np.int32(spec_zone), np.int32(base3d), np.int32(nested),
            np.int32(nz), np.int32(ny), np.int32(nx),
            *(np.uint64(_ptr(x)) for x in t),
            j_ph, j_w, j_p, j_al,
        ),
    )
    return {0: j_ph, 1: j_w, 2: j_p, 3: j_al}


# ---------------------------------------------------------------------------
# 7. advance_mu_th
# ---------------------------------------------------------------------------
def bwd_advance_mu_th(meta_launch, pre_args, cotangents_out, grads_in):
    write_mudf = int(pre_args[9])
    rdx, rdy, dtau = float(pre_args[25]), float(pre_args[26]), float(pre_args[27])
    base3d = int(pre_args[28])
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    open_x, open_y, spec_zone = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])

    cot_mu_pp = _cot(cotangents_out, 5)
    cot_mu_pp_old = _cot(cotangents_out, 6)
    cot_mudf = _cot(cotangents_out, 8)
    cot_th_pp = _cot(cotangents_out, 12)
    cot_th_pp_old = _cot(cotangents_out, 13)
    cot_ww_pp = _cot(cotangents_out, 15)
    cot_p_pp_old = _cot(cotangents_out, 17)
    if all(x is None for x in (cot_mu_pp, cot_mu_pp_old, cot_mudf, cot_th_pp, cot_th_pp_old, cot_ww_pp, cot_p_pp_old)):
        return

    b_dmdt_rf = cp.empty((ny, nx), dtype=W.dtype)
    b_dvp = cp.empty((nz, ny, nx), dtype=W.dtype)
    b_muw = cp.empty((ny, nx), dtype=W.dtype)
    b_mue = cp.empty((ny, nx), dtype=W.dtype)
    b_mus = cp.empty((ny, nx), dtype=W.dtype)
    b_mun = cp.empty((ny, nx), dtype=W.dtype)
    b_th_vert = cp.empty((nz, ny, nx), dtype=W.dtype)

    mod = _get_mod(nz)
    block = 256
    ncol = ny * nx
    grid_c = (ncol + block - 1) // block

    mod.get_function("advance_mu_th_bwd_p1")(
        (grid_c,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[7], pre_args[10], pre_args[11], pre_args[18], pre_args[19],
            pre_args[20], pre_args[21], pre_args[22], pre_args[23], pre_args[24],
            W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
            np.int32(write_mudf), np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            np.uint64(_ptr(cot_mu_pp)), np.uint64(_ptr(cot_mu_pp_old)),
            np.uint64(_ptr(cot_mudf)), np.uint64(_ptr(cot_th_pp)),
            np.uint64(_ptr(cot_th_pp_old)), np.uint64(_ptr(cot_ww_pp)),
            np.uint64(_ptr(cot_p_pp_old)),
            np.uint64(_ptr(grads_in.get(5))), np.uint64(_ptr(grads_in.get(7))),
            np.uint64(_ptr(grads_in.get(8))), np.uint64(_ptr(grads_in.get(12))),
            np.uint64(_ptr(grads_in.get(14))), np.uint64(_ptr(grads_in.get(15))),
            np.uint64(_ptr(grads_in.get(16))),
            b_dmdt_rf, b_dvp, b_muw, b_mue, b_mus, b_mun, b_th_vert,
        ),
    )

    if 0 in grads_in or 2 in grads_in:
        nu = nz * ny * (nx + 1)
        mod.get_function("advance_mu_th_bwd_p2_u")(
            ((nu + block - 1) // block,), (block,),
            (
                pre_args[4], pre_args[24], pre_args[10], pre_args[11],
                pre_args[18], pre_args[22], pre_args[23],
                np.uint64(_ptr(cot_th_pp)), b_dmdt_rf, b_dvp,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(2))),
                W.scalar(rdx), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(spec_zone),
            ),
        )
    if 1 in grads_in or 3 in grads_in:
        nv = nz * (ny + 1) * nx
        mod.get_function("advance_mu_th_bwd_p2_v")(
            ((nv + block - 1) // block,), (block,),
            (
                pre_args[4], pre_args[24], pre_args[10], pre_args[11],
                pre_args[18], pre_args[22], pre_args[23],
                np.uint64(_ptr(cot_th_pp)), b_dmdt_rf, b_dvp,
                np.uint64(_ptr(grads_in.get(1))), np.uint64(_ptr(grads_in.get(3))),
                W.scalar(rdy), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_y), np.int32(spec_zone),
            ),
        )
    if 4 in grads_in or 24 in grads_in:
        mod.get_function("advance_mu_th_bwd_p2_mu")(
            (grid_c,), (block,),
            (
                b_muw, b_mue, b_mus, b_mun,
                np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(24))),
                np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            ),
        )
    if 10 in grads_in or (base3d and 11 in grads_in):
        ncell = nz * ny * nx
        mod.get_function("advance_mu_th_bwd_p2_th")(
            ((ncell + block - 1) // block,), (block,),
            (
                pre_args[0], pre_args[1],
                np.uint64(_ptr(cot_th_pp)), b_th_vert,
                np.uint64(_ptr(grads_in.get(10))), np.uint64(_ptr(grads_in.get(11))),
                W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            ),
        )


def jvp_advance_mu_th(pre_args, tangents_in):
    write_mudf = int(pre_args[9])
    rdx, rdy, dtau = float(pre_args[25]), float(pre_args[26]), float(pre_args[27])
    base3d = int(pre_args[28])
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    open_x, open_y, spec_zone = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])

    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)

    j_mu_pp = cp.zeros(pre_args[5].shape, dtype=W.dtype)
    j_mu_pp_old = cp.zeros(pre_args[6].shape, dtype=W.dtype)
    j_mudf = cp.zeros(pre_args[8].shape, dtype=W.dtype)
    j_th_pp = cp.zeros(pre_args[12].shape, dtype=W.dtype)
    j_th_pp_old = cp.zeros(pre_args[13].shape, dtype=W.dtype)
    j_ww_pp = cp.zeros(pre_args[15].shape, dtype=W.dtype)
    j_p_pp_old = cp.zeros(pre_args[17].shape, dtype=W.dtype)

    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    _get_mod(nz).get_function("advance_mu_th_jvp")(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[7],
            pre_args[10], pre_args[11], pre_args[18], pre_args[19],
            pre_args[20], pre_args[21], pre_args[22], pre_args[23], pre_args[24],
            W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
            np.int32(write_mudf), np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(5))),
            np.uint64(_ptr(_t(7))), np.uint64(_ptr(_t(8))),
            np.uint64(_ptr(_t(10))), np.uint64(_ptr(_t(11))),
            np.uint64(_ptr(_t(12))), np.uint64(_ptr(_t(14))),
            np.uint64(_ptr(_t(15))), np.uint64(_ptr(_t(16))),
            np.uint64(_ptr(_t(24))),
            j_mu_pp, j_mu_pp_old, j_mudf, j_th_pp, j_th_pp_old, j_ww_pp, j_p_pp_old,
        ),
    )
    return {
        5: j_mu_pp, 6: j_mu_pp_old, 8: j_mudf,
        12: j_th_pp, 13: j_th_pp_old, 15: j_ww_pp, 17: j_p_pp_old,
    }


# ---------------------------------------------------------------------------
# 8. advance_w_phi
# ---------------------------------------------------------------------------
def bwd_advance_w_phi(meta_launch, pre_args, cotangents_out, grads_in):
    moist_cq = int(pre_args[33])
    cf1, cf2, cf3 = float(pre_args[36]), float(pre_args[37]), float(pre_args[38])
    rdx, rdy = float(pre_args[39]), float(pre_args[40])
    dtau, epssm = float(pre_args[41]), float(pre_args[42])
    dampmag, zdamp = float(pre_args[43]), float(pre_args[44])
    boundary_x, boundary_y = int(pre_args[45]), int(pre_args[46])
    spec_zone, base3d, top_lid = int(pre_args[47]), int(pre_args[48]), int(pre_args[49])
    nz, ny, nx = int(pre_args[50]), int(pre_args[51]), int(pre_args[52])

    cot_w = _cot(cotangents_out, 0)
    cot_ph = _cot(cotangents_out, 1)
    cot_p = _cot(cotangents_out, 34)
    cot_al = _cot(cotangents_out, 35)
    if cot_w is None and cot_ph is None and cot_p is None and cot_al is None:
        return

    bw_bc_buf = cp.empty((ny, nx), dtype=W.dtype)
    mod = _get_mod(nz)
    block = 256
    ncol = ny * nx
    grid_c = (ncol + block - 1) // block

    mod.get_function("advance_w_phi_bwd_p1")(
        (grid_c,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            pre_args[9], pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16], pre_args[17],
            pre_args[18], pre_args[19], pre_args[20], pre_args[21], pre_args[22],
            pre_args[23], pre_args[24], pre_args[25], pre_args[26],
            pre_args[27], pre_args[28], pre_args[29], pre_args[30],
            pre_args[31], pre_args[32], np.int32(moist_cq),
            W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
            W.scalar(rdx), W.scalar(rdy),
            W.scalar(dtau), W.scalar(epssm),
            W.scalar(dampmag), W.scalar(zdamp),
            np.int32(boundary_x), np.int32(boundary_y),
            np.int32(spec_zone), np.int32(base3d), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(cot_w)), np.uint64(_ptr(cot_ph)),
            np.uint64(_ptr(cot_p)), np.uint64(_ptr(cot_al)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
            np.uint64(_ptr(grads_in.get(4))),
            np.uint64(_ptr(grads_in.get(5))), np.uint64(_ptr(grads_in.get(6))),
            np.uint64(_ptr(grads_in.get(7))), np.uint64(_ptr(grads_in.get(8))),
            np.uint64(_ptr(grads_in.get(9))), np.uint64(_ptr(grads_in.get(10))),
            np.uint64(_ptr(grads_in.get(11))), np.uint64(_ptr(grads_in.get(12))),
            np.uint64(_ptr(grads_in.get(13))), np.uint64(_ptr(grads_in.get(14))),
            np.uint64(_ptr(grads_in.get(15))), np.uint64(_ptr(grads_in.get(16))),
            np.uint64(_ptr(grads_in.get(17))), np.uint64(_ptr(grads_in.get(18))),
            np.uint64(_ptr(grads_in.get(21))), np.uint64(_ptr(grads_in.get(31))),
            np.uint64(_ptr(grads_in.get(32))),
            np.uint64(_ptr(grads_in.get(34))), np.uint64(_ptr(grads_in.get(35))),
            bw_bc_buf,
        ),
    )

    if 19 in grads_in or 20 in grads_in:
        nmax = max(ny * (nx + 1), (ny + 1) * nx)
        mod.get_function("advance_w_phi_bwd_p2_uv")(
            ((nmax + block - 1) // block,), (block,),
            (
                pre_args[22], bw_bc_buf,
                np.uint64(_ptr(grads_in.get(19))), np.uint64(_ptr(grads_in.get(20))),
                W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
                W.scalar(rdx), W.scalar(rdy),
                np.int32(boundary_x), np.int32(boundary_y), np.int32(spec_zone),
                np.int32(ny), np.int32(nx),
            ),
        )
    if 22 in grads_in:
        mod.get_function("advance_w_phi_bwd_p2_ht")(
            (grid_c,), (block,),
            (
                pre_args[19], pre_args[20], bw_bc_buf,
                np.uint64(_ptr(grads_in.get(22))),
                W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
                W.scalar(rdx), W.scalar(rdy),
                np.int32(boundary_x), np.int32(boundary_y), np.int32(spec_zone),
                np.int32(ny), np.int32(nx),
            ),
        )


def jvp_advance_w_phi(pre_args, tangents_in):
    moist_cq = int(pre_args[33])
    cf1, cf2, cf3 = float(pre_args[36]), float(pre_args[37]), float(pre_args[38])
    rdx, rdy = float(pre_args[39]), float(pre_args[40])
    dtau, epssm = float(pre_args[41]), float(pre_args[42])
    dampmag, zdamp = float(pre_args[43]), float(pre_args[44])
    boundary_x, boundary_y = int(pre_args[45]), int(pre_args[46])
    spec_zone, base3d, top_lid = int(pre_args[47]), int(pre_args[48]), int(pre_args[49])
    nz, ny, nx = int(pre_args[50]), int(pre_args[51]), int(pre_args[52])

    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)

    j_w = cp.zeros(pre_args[0].shape, dtype=W.dtype)
    j_ph = cp.zeros(pre_args[1].shape, dtype=W.dtype)
    j_p = cp.zeros(pre_args[34].shape, dtype=W.dtype)
    j_al = cp.zeros(pre_args[35].shape, dtype=W.dtype)

    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    _get_mod(nz).get_function("advance_w_phi_jvp")(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            pre_args[9], pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16], pre_args[17],
            pre_args[18], pre_args[19], pre_args[20], pre_args[21], pre_args[22],
            pre_args[23], pre_args[24], pre_args[25], pre_args[26],
            pre_args[27], pre_args[28], pre_args[29], pre_args[30],
            pre_args[31], pre_args[32], np.int32(moist_cq),
            W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
            W.scalar(rdx), W.scalar(rdy),
            W.scalar(dtau), W.scalar(epssm),
            W.scalar(dampmag), W.scalar(zdamp),
            np.int32(boundary_x), np.int32(boundary_y),
            np.int32(spec_zone), np.int32(base3d), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))), np.uint64(_ptr(_t(4))),
            np.uint64(_ptr(_t(5))), np.uint64(_ptr(_t(6))),
            np.uint64(_ptr(_t(7))), np.uint64(_ptr(_t(8))),
            np.uint64(_ptr(_t(9))), np.uint64(_ptr(_t(10))),
            np.uint64(_ptr(_t(11))), np.uint64(_ptr(_t(12))),
            np.uint64(_ptr(_t(13))), np.uint64(_ptr(_t(14))),
            np.uint64(_ptr(_t(15))), np.uint64(_ptr(_t(16))),
            np.uint64(_ptr(_t(17))), np.uint64(_ptr(_t(18))),
            np.uint64(_ptr(_t(19))), np.uint64(_ptr(_t(20))),
            np.uint64(_ptr(_t(21))), np.uint64(_ptr(_t(22))),
            np.uint64(_ptr(_t(31))), np.uint64(_ptr(_t(32))),
            np.uint64(_ptr(_t(34))), np.uint64(_ptr(_t(35))),
            j_w, j_ph, j_p, j_al,
        ),
    )
    return {0: j_w, 1: j_ph, 34: j_p, 35: j_al}


# ---------------------------------------------------------------------------
# 9. advance_mu_th_msf (Lambert / map-projected acoustic mass & theta substep)
#    Derived from woof/core/kernels/acoustic.cu
#    Source SHA-256: f77019d65f9d8e37b4e57a234e9d0dba5618586891a38b3bc24e31fa31a3d39b
# ---------------------------------------------------------------------------
def bwd_advance_mu_th_msf(meta_launch, pre_args, cotangents_out, grads_in):
    write_mudf = int(pre_args[9])
    rdx, rdy, dtau = float(pre_args[28]), float(pre_args[29]), float(pre_args[30])
    base3d = int(pre_args[31])
    nz, ny, nx = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])
    open_x, open_y, spec_zone = int(pre_args[35]), int(pre_args[36]), int(pre_args[37])

    cot_mu_pp = _cot(cotangents_out, 5)
    cot_mu_pp_old = _cot(cotangents_out, 6)
    cot_mudf = _cot(cotangents_out, 8)
    cot_th_pp = _cot(cotangents_out, 12)
    cot_th_pp_old = _cot(cotangents_out, 13)
    cot_ww_pp = _cot(cotangents_out, 15)
    cot_p_pp_old = _cot(cotangents_out, 17)
    if all(x is None for x in (cot_mu_pp, cot_mu_pp_old, cot_mudf, cot_th_pp, cot_th_pp_old, cot_ww_pp, cot_p_pp_old)):
        return

    b_dmdt_rf = cp.empty((ny, nx), dtype=W.dtype)
    b_dvp = cp.empty((nz, ny, nx), dtype=W.dtype)
    b_muw = cp.empty((ny, nx), dtype=W.dtype)
    b_mue = cp.empty((ny, nx), dtype=W.dtype)
    b_mus = cp.empty((ny, nx), dtype=W.dtype)
    b_mun = cp.empty((ny, nx), dtype=W.dtype)
    b_th_vert = cp.empty((nz, ny, nx), dtype=W.dtype)

    mod = _get_mod(nz)
    block = 256
    ncol = ny * nx
    grid_c = (ncol + block - 1) // block

    mod.get_function("advance_mu_th_msf_bwd_p1")(
        (grid_c,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[7], pre_args[10], pre_args[11], pre_args[18], pre_args[19],
            pre_args[20], pre_args[21], pre_args[22], pre_args[23], pre_args[24],
            pre_args[25], pre_args[26], pre_args[27],
            W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
            np.int32(write_mudf), np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            np.uint64(_ptr(cot_mu_pp)), np.uint64(_ptr(cot_mu_pp_old)),
            np.uint64(_ptr(cot_mudf)), np.uint64(_ptr(cot_th_pp)),
            np.uint64(_ptr(cot_th_pp_old)), np.uint64(_ptr(cot_ww_pp)),
            np.uint64(_ptr(cot_p_pp_old)),
            np.uint64(_ptr(grads_in.get(5))), np.uint64(_ptr(grads_in.get(7))),
            np.uint64(_ptr(grads_in.get(8))), np.uint64(_ptr(grads_in.get(12))),
            np.uint64(_ptr(grads_in.get(14))), np.uint64(_ptr(grads_in.get(15))),
            np.uint64(_ptr(grads_in.get(16))),
            b_dmdt_rf, b_dvp, b_muw, b_mue, b_mus, b_mun, b_th_vert,
        ),
    )

    if 0 in grads_in or 2 in grads_in:
        nu = nz * ny * (nx + 1)
        mod.get_function("advance_mu_th_msf_bwd_p2_u")(
            ((nu + block - 1) // block,), (block,),
            (
                pre_args[4], pre_args[24], pre_args[10], pre_args[11],
                pre_args[18], pre_args[22], pre_args[23],
                pre_args[25], pre_args[26],
                np.uint64(_ptr(cot_th_pp)), b_dmdt_rf, b_dvp,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(2))),
                W.scalar(rdx), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(spec_zone),
            ),
        )
    if 1 in grads_in or 3 in grads_in:
        nv = nz * (ny + 1) * nx
        mod.get_function("advance_mu_th_msf_bwd_p2_v")(
            ((nv + block - 1) // block,), (block,),
            (
                pre_args[4], pre_args[24], pre_args[10], pre_args[11],
                pre_args[18], pre_args[22], pre_args[23],
                pre_args[25], pre_args[27],
                np.uint64(_ptr(cot_th_pp)), b_dmdt_rf, b_dvp,
                np.uint64(_ptr(grads_in.get(1))), np.uint64(_ptr(grads_in.get(3))),
                W.scalar(rdy), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_y), np.int32(spec_zone),
            ),
        )
    if 4 in grads_in or 24 in grads_in:
        mod.get_function("advance_mu_th_bwd_p2_mu")(
            (grid_c,), (block,),
            (
                b_muw, b_mue, b_mus, b_mun,
                np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(24))),
                np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            ),
        )
    if 10 in grads_in or (base3d and 11 in grads_in):
        ncell = nz * ny * nx
        mod.get_function("advance_mu_th_msf_bwd_p2_th")(
            ((ncell + block - 1) // block,), (block,),
            (
                pre_args[0], pre_args[1], pre_args[25],
                np.uint64(_ptr(cot_th_pp)), b_th_vert,
                np.uint64(_ptr(grads_in.get(10))), np.uint64(_ptr(grads_in.get(11))),
                W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
                np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            ),
        )


def jvp_advance_mu_th_msf(pre_args, tangents_in):
    write_mudf = int(pre_args[9])
    rdx, rdy, dtau = float(pre_args[28]), float(pre_args[29]), float(pre_args[30])
    base3d = int(pre_args[31])
    nz, ny, nx = int(pre_args[32]), int(pre_args[33]), int(pre_args[34])
    open_x, open_y, spec_zone = int(pre_args[35]), int(pre_args[36]), int(pre_args[37])

    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)

    j_mu_pp = cp.zeros(pre_args[5].shape, dtype=W.dtype)
    j_mu_pp_old = cp.zeros(pre_args[6].shape, dtype=W.dtype)
    j_mudf = cp.zeros(pre_args[8].shape, dtype=W.dtype)
    j_th_pp = cp.zeros(pre_args[12].shape, dtype=W.dtype)
    j_th_pp_old = cp.zeros(pre_args[13].shape, dtype=W.dtype)
    j_ww_pp = cp.zeros(pre_args[15].shape, dtype=W.dtype)
    j_p_pp_old = cp.zeros(pre_args[17].shape, dtype=W.dtype)

    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    _get_mod(nz).get_function("advance_mu_th_msf_jvp")(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[7],
            pre_args[10], pre_args[11], pre_args[18], pre_args[19],
            pre_args[20], pre_args[21], pre_args[22], pre_args[23], pre_args[24],
            pre_args[25], pre_args[26], pre_args[27],
            W.scalar(rdx), W.scalar(rdy), W.scalar(dtau),
            np.int32(write_mudf), np.int32(base3d), np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(spec_zone),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(5))),
            np.uint64(_ptr(_t(7))), np.uint64(_ptr(_t(8))),
            np.uint64(_ptr(_t(10))), np.uint64(_ptr(_t(11))),
            np.uint64(_ptr(_t(12))), np.uint64(_ptr(_t(14))),
            np.uint64(_ptr(_t(15))), np.uint64(_ptr(_t(16))),
            np.uint64(_ptr(_t(24))),
            j_mu_pp, j_mu_pp_old, j_mudf, j_th_pp, j_th_pp_old, j_ww_pp, j_p_pp_old,
        ),
    )
    return {
        5: j_mu_pp, 6: j_mu_pp_old, 8: j_mudf,
        12: j_th_pp, 13: j_th_pp_old, 15: j_ww_pp, 17: j_p_pp_old,
    }


# ---------------------------------------------------------------------------
# 10. advance_w_phi_msf (Lambert / map-projected implicit w-phi solve)
#     Derived from woof/core/kernels/acoustic.cu
#     Source SHA-256: f77019d65f9d8e37b4e57a234e9d0dba5618586891a38b3bc24e31fa31a3d39b
# ---------------------------------------------------------------------------
def bwd_advance_w_phi_msf(meta_launch, pre_args, cotangents_out, grads_in):
    moist_cq = int(pre_args[33])
    cf1, cf2, cf3 = float(pre_args[37]), float(pre_args[38]), float(pre_args[39])
    rdx, rdy = float(pre_args[40]), float(pre_args[41])
    dtau, epssm = float(pre_args[42]), float(pre_args[43])
    dampmag, zdamp = float(pre_args[44]), float(pre_args[45])
    boundary_x, boundary_y = int(pre_args[46]), int(pre_args[47])
    spec_zone, base3d, top_lid = int(pre_args[48]), int(pre_args[49]), int(pre_args[50])
    nz, ny, nx = int(pre_args[51]), int(pre_args[52]), int(pre_args[53])

    cot_w = _cot(cotangents_out, 0)
    cot_ph = _cot(cotangents_out, 1)
    cot_p = _cot(cotangents_out, 35)
    cot_al = _cot(cotangents_out, 36)
    if cot_w is None and cot_ph is None and cot_p is None and cot_al is None:
        return

    bw_bc_buf = cp.empty((ny, nx), dtype=W.dtype)
    mod = _get_mod(nz)
    block = 256
    ncol = ny * nx
    grid_c = (ncol + block - 1) // block

    mod.get_function("advance_w_phi_msf_bwd_p1")(
        (grid_c,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            pre_args[9], pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16], pre_args[17],
            pre_args[18], pre_args[19], pre_args[20], pre_args[21], pre_args[22],
            pre_args[23], pre_args[24], pre_args[25], pre_args[26],
            pre_args[27], pre_args[28], pre_args[29], pre_args[30],
            pre_args[31], pre_args[32], np.int32(moist_cq),
            pre_args[34],
            W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
            W.scalar(rdx), W.scalar(rdy),
            W.scalar(dtau), W.scalar(epssm),
            W.scalar(dampmag), W.scalar(zdamp),
            np.int32(boundary_x), np.int32(boundary_y),
            np.int32(spec_zone), np.int32(base3d), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(cot_w)), np.uint64(_ptr(cot_ph)),
            np.uint64(_ptr(cot_p)), np.uint64(_ptr(cot_al)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
            np.uint64(_ptr(grads_in.get(4))),
            np.uint64(_ptr(grads_in.get(5))), np.uint64(_ptr(grads_in.get(6))),
            np.uint64(_ptr(grads_in.get(7))), np.uint64(_ptr(grads_in.get(8))),
            np.uint64(_ptr(grads_in.get(9))), np.uint64(_ptr(grads_in.get(10))),
            np.uint64(_ptr(grads_in.get(11))), np.uint64(_ptr(grads_in.get(12))),
            np.uint64(_ptr(grads_in.get(13))), np.uint64(_ptr(grads_in.get(14))),
            np.uint64(_ptr(grads_in.get(15))), np.uint64(_ptr(grads_in.get(16))),
            np.uint64(_ptr(grads_in.get(17))), np.uint64(_ptr(grads_in.get(18))),
            np.uint64(_ptr(grads_in.get(21))), np.uint64(_ptr(grads_in.get(31))),
            np.uint64(_ptr(grads_in.get(32))),
            np.uint64(_ptr(grads_in.get(35))), np.uint64(_ptr(grads_in.get(36))),
            bw_bc_buf,
        ),
    )

    if 19 in grads_in or 20 in grads_in:
        nmax = max(ny * (nx + 1), (ny + 1) * nx)
        mod.get_function("advance_w_phi_bwd_p2_uv")(
            ((nmax + block - 1) // block,), (block,),
            (
                pre_args[22], bw_bc_buf,
                np.uint64(_ptr(grads_in.get(19))), np.uint64(_ptr(grads_in.get(20))),
                W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
                W.scalar(rdx), W.scalar(rdy),
                np.int32(boundary_x), np.int32(boundary_y), np.int32(spec_zone),
                np.int32(ny), np.int32(nx),
            ),
        )
    if 22 in grads_in:
        mod.get_function("advance_w_phi_bwd_p2_ht")(
            (grid_c,), (block,),
            (
                pre_args[19], pre_args[20], bw_bc_buf,
                np.uint64(_ptr(grads_in.get(22))),
                W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
                W.scalar(rdx), W.scalar(rdy),
                np.int32(boundary_x), np.int32(boundary_y), np.int32(spec_zone),
                np.int32(ny), np.int32(nx),
            ),
        )


def jvp_advance_w_phi_msf(pre_args, tangents_in):
    moist_cq = int(pre_args[33])
    cf1, cf2, cf3 = float(pre_args[37]), float(pre_args[38]), float(pre_args[39])
    rdx, rdy = float(pre_args[40]), float(pre_args[41])
    dtau, epssm = float(pre_args[42]), float(pre_args[43])
    dampmag, zdamp = float(pre_args[44]), float(pre_args[45])
    boundary_x, boundary_y = int(pre_args[46]), int(pre_args[47])
    spec_zone, base3d, top_lid = int(pre_args[48]), int(pre_args[49]), int(pre_args[50])
    nz, ny, nx = int(pre_args[51]), int(pre_args[52]), int(pre_args[53])

    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)

    j_w = cp.zeros(pre_args[0].shape, dtype=W.dtype)
    j_ph = cp.zeros(pre_args[1].shape, dtype=W.dtype)
    j_p = cp.zeros(pre_args[35].shape, dtype=W.dtype)
    j_al = cp.zeros(pre_args[36].shape, dtype=W.dtype)

    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    _get_mod(nz).get_function("advance_w_phi_msf_jvp")(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            pre_args[9], pre_args[10], pre_args[11], pre_args[12],
            pre_args[13], pre_args[14], pre_args[15], pre_args[16], pre_args[17],
            pre_args[18], pre_args[19], pre_args[20], pre_args[21], pre_args[22],
            pre_args[23], pre_args[24], pre_args[25], pre_args[26],
            pre_args[27], pre_args[28], pre_args[29], pre_args[30],
            pre_args[31], pre_args[32], np.int32(moist_cq),
            pre_args[34],
            W.scalar(cf1), W.scalar(cf2), W.scalar(cf3),
            W.scalar(rdx), W.scalar(rdy),
            W.scalar(dtau), W.scalar(epssm),
            W.scalar(dampmag), W.scalar(zdamp),
            np.int32(boundary_x), np.int32(boundary_y),
            np.int32(spec_zone), np.int32(base3d), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))), np.uint64(_ptr(_t(4))),
            np.uint64(_ptr(_t(5))), np.uint64(_ptr(_t(6))),
            np.uint64(_ptr(_t(7))), np.uint64(_ptr(_t(8))),
            np.uint64(_ptr(_t(9))), np.uint64(_ptr(_t(10))),
            np.uint64(_ptr(_t(11))), np.uint64(_ptr(_t(12))),
            np.uint64(_ptr(_t(13))), np.uint64(_ptr(_t(14))),
            np.uint64(_ptr(_t(15))), np.uint64(_ptr(_t(16))),
            np.uint64(_ptr(_t(17))), np.uint64(_ptr(_t(18))),
            np.uint64(_ptr(_t(19))), np.uint64(_ptr(_t(20))),
            np.uint64(_ptr(_t(21))), np.uint64(_ptr(_t(22))),
            np.uint64(_ptr(_t(31))), np.uint64(_ptr(_t(32))),
            np.uint64(_ptr(_t(35))), np.uint64(_ptr(_t(36))),
            j_w, j_ph, j_p, j_al,
        ),
    )
    return {0: j_w, 1: j_ph, 35: j_p, 36: j_al}
