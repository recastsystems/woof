"""WOOF-ArWen+'s GSD 4.1 MYNN boundary layer in binary32, with fused launches (``ARWEN_PLUS=1``).

Experimental, opt-in, off by default (woof.core.arwen_plus).  With it off nothing here is read and
``mynn_pbl.cu`` is composed as it was.

Two things are added to the fast form of ``mynn_pbl.cu`` (woof.core.regional_speed, kernels/fast), all of it
behind ``ARWEN_PLUS_MYNN``, a define only :func:`woof.core.mynn_pbl_gpu.mynn_pbl_kernel` passes:

* binary32 bodies of the gsd_41 turbulence, condensation, plume and tendency kernels that keep their work rows in
  registers, so the ten plume classes need no card memory;
* five units that join launches: the specific-content conversion with the driver's preparation, the surface row
  with the GRIMS diagnostics, the tendency solve with the dissipative heating, and the exchange coefficients with
  the cloud-fraction decay.

CORRECT-MODE MY2 (woof/correct_mode.py, on by default on gsd_41 since 3.0.16) is in every transport solve here as
it is in the ordinary kernels, behind the same ``MYNN_COLUMN_MASS`` define: layer and interface densities in the
diffusion and the plume fluxes, the interface under the top layer closed, and the dry-air factor of the starting
state.  Without it the HRRR recipes' boundary layer loses water it carries up.

The first call of a run (``initflag``) and any option set :func:`applies` does not name take the ordinary driver.
"""
from __future__ import annotations

import re

import cupy as cp
import numpy as np

from woof.core import arwen_plus

PART = "ARWEN_PLUS_MYNN"
DEFINE = (("ARWEN_PLUS_MYNN", 1),)

_PREDICT = r"""
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41)
    {
        // GSD41 QKE tridiagonal solve: rhoinv=1, kqdz=3*dfq, upper row x[top]=x[top-1], floor 1e-4.
        // Only cp and dp are written; the other work rows stay in registers.
        const int top = base + nz - 1;
        const real dz0 = dz[base];
        const real u0 = ust[column];
        const real pdk1 = 2.0f * (u0 * u0 * u0) * pmz[column] / (0.2f * dz0);
        real pdk_curr = pdk1 - pdk[base + 1];
        real el_curr = el[base];
        real dfq_curr = dfq[base];
        real cp_prev = 0.0f, dp_prev = 0.0f;
#if defined(MYNN_COLUMN_MASS)
        real rhoz_curr = rho[base];   // MY2: the interface densities of the ordinary solve
#endif
        for (int k = 0; k < nz - 1; ++k) {
            const int idx = base + k;
            const real el_next = el[idx + 1];
            const real pdk_next = pdk[idx + 1];
            const real dfq_next = (k == nz - 2) ? dfq[top] : dfq[idx + 1];
#if defined(MYNN_COLUMN_MASS)
            const real rhoz_next = (rho[idx + 1] * dz[idx] + rho[idx] * dz[idx + 1]) / (dz[idx] + dz[idx + 1]);
            const real kq_k = rhoz_curr * (3.0f * dfq_curr);
            const real next_kq = rhoz_next * (3.0f * dfq_next);
            rhoz_curr = rhoz_next;
#else
            const real kq_k = 3.0f * dfq_curr;
            const real next_kq = 3.0f * dfq_next;
#endif
            const real qkw_k = sqrtf(fmaxf(qke_in[idx], 0.0f));
            const real bp = 2.0f * qkw_k / (12.0f * (el_next + el_curr));
            const real rp = pdk_next + pdk_curr;
#if defined(MYNN_COLUMN_MASS)
            const real dtz = step / (dz[idx] * rho[idx]);
#else
            const real dtz = step / dz[idx];
#endif
            const real ak = -dtz * kq_k;
            const real bk = 1.0f + dtz * (kq_k + next_kq) + bp * step;
            const real ck = -dtz * next_kq;
            const real dk = rp * step + qke_in[idx];
            const real inv = (k == 0) ? (1.0f / bk) : (1.0f / (bk - cp_prev * ak));
            cp_prev = ck * inv;
            dp_prev = (k == 0) ? (dk * inv) : ((dk - dp_prev * ak) * inv);
            cp[idx] = cp_prev;
            dp[idx] = dp_prev;
            // The level-2.5 diagnosis of tsq, qsq and cov reads the same registers.
            const real b2l = (qkw_k <= 0.0f) ? 0.0f : (3.75f * (el_next + el_curr) / qkw_k);
            const real pdt_h = (k == 0) ? pdt[base + 1] : pdt[idx];
            const real pdq_h = (k == 0) ? pdq[base + 1] : pdq[idx];
            const real pdc_h = (k == 0) ? pdc[base + 1] : pdc[idx];
            tsq_out[idx] = b2l * (pdt[idx + 1] + pdt_h);
            qsq_out[idx] = b2l * (pdq[idx + 1] + pdq_h);
            cov_out[idx] = b2l * (pdc[idx + 1] + pdc_h);
            el_curr = el_next;
            pdk_curr = pdk_next;
            dfq_curr = dfq_next;
        }
        // Top row: a[top]=-1, b[top]=1, c[top]=0, d[top]=0 -> x[top] = dp_prev / (1 + cp_prev)
        real x_next = dp_prev / (1.0f + cp_prev);
        qke_out[top] = fmaxf(x_next, 1.0e-4f);
        for (int k = nz - 2; k >= 0; --k) {
            const int idx = base + k;
            x_next = dp[idx] - cp[idx] * x_next;
            qke_out[idx] = fmaxf(x_next, 1.0e-4f);
        }
        tsq_out[top] = tsq_out[top - 1];
        qsq_out[top] = qsq_out[top - 1];
        cov_out[top] = cov_out[top - 1];
        (void)phh;
        return;
    }
#endif
"""

_CONDENSATION = r"""
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41)
    {
        // One pass up the column: the tropopause height and the three temperatures slide, so work_raw is not used.
        (void)work_raw;
        const real r_d = 287.0f, r_v = 461.6f, g = 9.81f;
        const real cp = 3.5f * r_d;
        const real cpv = 4.0f * r_v;
        const real rcp = r_d / cp;
        const real ep_2 = r_d / r_v;
        const real ep_3 = 1.0f - ep_2;
        const real tv0 = (r_v / r_d - 1.0f) * 300.0f;
        const real inv_101325 = 1.0f / 101325.0f;
        const real inv_1e5 = 1.0e-5f;
        const real inv_cp = 1.0f / cp;

        // Tropopause estimate, its height sliding up the column
        int found = 0;
        real ht_p1 = 44307.692f * (1.0f - powf(p[nz - 2] * inv_101325, 0.190f));
        real ht_curr = 44307.692f * (1.0f - powf(p[nz - 3] * inv_101325, 0.190f));
        const real lapse_thr = 10.0f / 1500.0f;
        for (int level = nz - 3; level >= 1 && found == 0; --level) {
            const real ht_m1 = 44307.692f * (1.0f - powf(p[level - 1] * inv_101325, 0.190f));
            if ((th[level + 1] - th[level - 1]) / (ht_p1 - ht_m1) < lapse_thr
                && ht_m1 < 19000.0f && ht_m1 > 4000.0f) {
                found = level;  // ends the loop
            }
            ht_p1 = ht_curr;
            ht_curr = ht_m1;
        }
        const int k_tropo = max(3, found + 2);
        const real lfac = fminf(4.25f + dx[column] * (1.0f / 4000.0f), 6.0f);
        const real hfx1 = hfx[column];
        const real pblh1 = pblh[column];
        const real pblh_plus_2000 = pblh1 + 2000.0f;
        const real ls_cap = 300.0f + fminf(3.0f * fmaxf(hfx1, 0.0f), 300.0f);
        const real base_h = fmaxf(10.0f, pblh1) + 1000.0f;
        const real inv_tropo_span = 1.0f / fmaxf(zw[k_tropo - 1] - base_h, 500.0f);
        const real exp_m1 = 0.36787944117144233f;

        real zagl = 0.0f;
        real tl_dn = thl[0] * powf(p[0] * inv_1e5, rcp);
        real tlk = tl_dn;
        real qw_prev = qw[0];
        real qw_curr = qw_prev;
        real dz_prev = dz[0];
        for (int k = 0; k < nz - 1; ++k) {
            const real pk = p[k];
            const real thk = th[k];
            const real exk = exner[k];
            const real dzk_raw = dz[k];
            const real t = thk * exk;
            const real esat = mynn_gsd41_esat_blend(t);
            const real qsl = (ep_2 * esat) / fmaxf(1.0e-4f, pk - ep_3 * esat);
            const real rhk = fmaxf(fminf(1.0f, qw_curr / fmaxf(1.0e-8f, qsl)), 0.001f);
            const real xl = mynn_gsd41_xl_blend(t);
            const real qsat_tl = mynn_gsd41_qsat_blend(tlk, pk);
            const real rsl = (xl * qsat_tl) / (r_v * tlk * tlk);
            const real cpm = cp + qw_curr * cpv;
            const real a = 1.0f / (1.0f + (xl * rsl) / cpm);
            const real qmq = a * (qw_curr - qsat_tl);
            const real b = a * rsl;
            const real tl_up = thl[k + 1] * powf(p[k + 1] * inv_1e5, rcp);
            const real qw_next = qw[k + 1];
            const real dtl = 0.5f * (tl_up - tl_dn);
            const real dqw = 0.5f * (qw_next - qw_prev);
            const real dzk = (k == 0) ? (0.5f * dzk_raw) : (0.5f * (dzk_raw + dz_prev));
            const real inv_dzk = 1.0f / dzk;
            const real cdhdz = dtl * inv_dzk + (g / cpm) * (1.0f + qw_curr);
            zagl += dzk_raw;
            real ls_min = fminf(fmaxf(zagl, 25.0f), ls_cap);
            if (zagl > pblh_plus_2000)
                ls_min = fmaxf(ls_min + 0.5f * (pblh_plus_2000 - zagl), 300.0f);
            const real ls = fmaxf(fminf(lfac * el[k], 600.0f), ls_min);
            const real t1 = a * dqw * inv_dzk;
            const real t2 = b * cdhdz;
            const real diff_t = t1 - t2;
            const real sg = fmaxf(1.0e-10f, 0.225f * ls * fabsf(diff_t));
            sgm[k] = sg;
            const real q1k = qmq / sg;
            real cldk = fmaxf(0.0f, fminf(1.0f, 0.5f + 0.36f * atanf(1.55f * q1k)));

            // The second loop of the ordinary kernel, on the same level.
            real ql;
            if (q1k < 0.0f) ql = sg * expf(1.2f * q1k - 1.0f);
            else if (q1k > 2.0f) ql = sg * q1k;
            else ql = sg * (exp_m1 + 0.66f * q1k + 0.086f * q1k * q1k);
            if (k + 1 >= k_tropo - 1) {
                cldk = 0.0f;
                ql = 0.0f;
            }
            const real q1c = fmaxf(q1k, -5.0f);
            real fng;
            if (q1c >= 1.0f) fng = 1.0f;
            else if (q1c >= -1.7f) fng = expf(-0.4f * (q1c - 1.0f));
            else if (q1c >= -2.5f) fng = 3.0f + expf(-3.8f * (q1c + 1.7f));
            else fng = fminf(23.9f + expf(-1.6f * (q1c + 2.5f)), 60.0f);
            fng = fminf(fng, 20.0f);
            const real bb = (b * t) / thk;
            const real qww = 1.0f + 0.61f * qw_curr;
            const real alpha = 0.61f * thk;
            const real beta = (thk / t) * (xl * inv_cp) - 1.61f * thk;
            const real cw = fminf(cldk, 0.99f);
            const real cw_beta_fng = cw * beta * fng;
            vt[k] = qww - cw_beta_fng * bb - 1.0f;
            vq[k] = alpha + cw_beta_fng * a - tv0;
            const real fac_damp = 1.0f - fminf(fmaxf(zagl - base_h, 0.0f) * inv_tropo_span, 1.0f);
            const real rh_exc = fmaxf(0.0f, (rhk - 0.75f) * (1.0f / 0.26f));
            const real cld_factor = 1.0f + fac_damp * powf(rh_exc, 1.9f);
            cldfra[k] = fminf(1.0f, cld_factor * cldk);
            qc_bl[k] = ql;
            qi_bl[k] = 0.0f;

            tl_dn = tlk; tlk = tl_up;
            qw_prev = qw_curr; qw_curr = qw_next;
            dz_prev = dzk_raw;
        }
        const int top = nz - 1;
        vt[top] = vt[top - 1];
        vq[top] = vq[top - 1];
        sgm[top] = sgm_in[top];
        qc_bl[top] = 0.0f;
        qi_bl[top] = 0.0f;
        cldfra[top] = 0.0f;
        return;
    }
#endif
"""

_TENDENCIES = r"""
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41)
    {
#if defined(MYNN_COLUMN_MASS)
// MY2 (gpuwm/correct_mode.py), as the ordinary solve has it: the layer's density divides its step, the
// interface density multiplies the diffusivity, and the interface under the top layer is closed.
#define APM_DTZ(i) (delt / (dz[i] * rho[i]))
#define APM_K(kd, i) ((i) == top ? 0.0f : fmaxf((rho[i] * dz[(i) - 1] + rho[(i) - 1] * dz[i]) \
                                                / (dz[(i) - 1] + dz[i]), 1.0e-4f) * kd[i])
#else
#define APM_DTZ(i) (delt / dz[i])
#define APM_K(kd, i) (kd[i])
#endif
        // The momentum pair and the heat and moisture triple each share one Thomas factorization.
#if defined(MYNN_COLUMN_MASS)
        const real rhosfc = rho[base];
#else
        const real rhosfc = 1.0f;
#endif
        const real inv_delt = 1.0f / delt;
        const real dz0 = dz[base];
        const real dtz0 = APM_DTZ(base);
        const real hdz0 = 0.5f * dtz0;
        const real ust2_wspd = rhosfc * (ust * ust) / wspd;

        // --- Momentum (u, v) sharing ONE Thomas factorization ---
        {
            const real km1 = APM_K(dfm, base + 1);
            const real saw1 = (s_aw[zbase + 1] + sd_aw[zbase + 1]) * onoff;
            const real b0 = 1.0f + dtz0 * (km1 + ust2_wspd) - hdz0 * saw1;
            const real c0 = -dtz0 * km1 - hdz0 * saw1;
            const real inv0 = 1.0f / b0;
            real su_curr = (s_awu[zbase + 1] + sd_awu[zbase + 1]) * onoff;
            real sv_curr = (s_awv[zbase + 1] + sd_awv[zbase + 1]) * onoff;
            real cp_p = c0 * inv0;
            real dp0_p = (u[base] + dtz0 * uoce * ust2_wspd - dtz0 * su_curr
                + (sub_u[base] + det_u[base]) * delt) * inv0;
            real dp1_p = (v[base] + dtz0 * voce * ust2_wspd - dtz0 * sv_curr
                + (sub_v[base] + det_v[base]) * delt) * inv0;
            cpw[base] = cp_p;
            dpw[base] = dp0_p;
            a[base] = dp1_p;
            real km_curr = km1;
            real s_curr = saw1;
            for (int k = 1; k < nz - 1; ++k) {
                const int idx = base + k, zk = zbase + k;
                const real dtzk = APM_DTZ(idx);
                const real hdz = 0.5f * dtzk;
                const real km_next = APM_K(dfm, idx + 1);
                const real s_next = (s_aw[zk + 1] + sd_aw[zk + 1]) * onoff;
                const real ak = -dtzk * km_curr + hdz * s_curr;
                const real bk = 1.0f + dtzk * (km_curr + km_next) + hdz * (s_curr - s_next);
                const real ck = -dtzk * km_next - hdz * s_next;
                const real invk = 1.0f / (bk - ak * cp_p);
                const real su_next = (s_awu[zk + 1] + sd_awu[zk + 1]) * onoff;
                const real sv_next = (s_awv[zk + 1] + sd_awv[zk + 1]) * onoff;
                const real rk_u = u[idx] + dtzk * (su_curr - su_next)
                    + (sub_u[idx] + det_u[idx]) * delt;
                const real rk_v = v[idx] + dtzk * (sv_curr - sv_next)
                    + (sub_v[idx] + det_v[idx]) * delt;
                cp_p = ck * invk;
                dp0_p = (rk_u - ak * dp0_p) * invk;
                dp1_p = (rk_v - ak * dp1_p) * invk;
                cpw[idx] = cp_p;
                dpw[idx] = dp0_p;
                a[idx] = dp1_p;
                km_curr = km_next; s_curr = s_next; su_curr = su_next; sv_curr = sv_next;
            }
            real ux = u[top], vx = v[top];
            du[top] = 0.0f;
            dv[top] = 0.0f;
            for (int k = nz - 2; k >= 0; --k) {
                const int idx = base + k;
                const real cpk = cpw[idx];
                ux = dpw[idx] - cpk * ux;
                vx = a[idx] - cpk * vx;
                du[idx] = (ux - u[idx]) * inv_delt;
                dv[idx] = (vx - v[idx]) * inv_delt;
            }
        }

        // --- Heat & moisture (thl, sqc, sqv) sharing ONE Thomas factorization ---
        bool need_repair = false;
        {
            const real kh1 = APM_K(dfh, base + 1);
            const real s1 = s_aw[zbase + 1] + sd_aw[zbase + 1];
            const real b0 = 1.0f + dtz0 * kh1 - hdz0 * s1;
            const real c0 = -dtz0 * kh1 - hdz0 * s1;
            const real inv0 = 1.0f / b0;
            real sthl_curr = s_awthl[zbase + 1] + sd_awthl[zbase + 1];
            real sqc_curr = s_awqc[zbase + 1] + sd_awqc[zbase + 1];
            real sqv_curr = s_awqv[zbase + 1] + sd_awqv[zbase + 1];
            real cp_p = c0 * inv0;
            real dp0_p = (thl_in[base] + dtz0 * (rhosfc * flt) + (tcd[base] + diss_heat[base]) * delt
                - dtz0 * sthl_curr + (sub_thl[base] + det_thl[base]) * delt) * inv0;
            real dp1_p = (sqc[base] + dtz0 * (rhosfc * flqc) + qcd[base] * delt
                - dtz0 * sqc_curr + det_sqc[base] * delt) * inv0;
            real dp2_p = (sqv[base] + dtz0 * (rhosfc * flqv) + qcd[base] * delt
                - dtz0 * sqv_curr + (sub_sqv[base] + det_sqv[base]) * delt) * inv0;
            cpw[base] = cp_p;
            dpw[base] = dp0_p;
            a[base] = dp1_p;
            b[base] = dp2_p;
            real kh_curr = kh1;
            real s_curr = s1;
            for (int k = 1; k < nz - 1; ++k) {
                const int idx = base + k, zk = zbase + k;
                const real dtzk = APM_DTZ(idx);
                const real hdz = 0.5f * dtzk;
                const real kh_next = APM_K(dfh, idx + 1);
                const real s_next = s_aw[zk + 1] + sd_aw[zk + 1];
                const real ak = -dtzk * kh_curr + hdz * s_curr;
                const real bk = 1.0f + dtzk * (kh_curr + kh_next) + hdz * (s_curr - s_next);
                const real ck = -dtzk * kh_next - hdz * s_next;
                const real invk = 1.0f / (bk - ak * cp_p);
                const real sthl_next = s_awthl[zk + 1] + sd_awthl[zk + 1];
                const real sqc_next = s_awqc[zk + 1] + sd_awqc[zk + 1];
                const real sqv_next = s_awqv[zk + 1] + sd_awqv[zk + 1];
                const real rk_thl = thl_in[idx] + (tcd[idx] + diss_heat[idx]) * delt
                    + dtzk * (sthl_curr - sthl_next) + (sub_thl[idx] + det_thl[idx]) * delt;
                const real rk_sqc = sqc[idx] + qcd[idx] * delt
                    + dtzk * (sqc_curr - sqc_next) + det_sqc[idx] * delt;
                const real rk_sqv = sqv[idx] + qcd[idx] * delt
                    + dtzk * (sqv_curr - sqv_next) + (sub_sqv[idx] + det_sqv[idx]) * delt;
                cp_p = ck * invk;
                dp0_p = (rk_thl - ak * dp0_p) * invk;
                dp1_p = (rk_sqc - ak * dp1_p) * invk;
                dp2_p = (rk_sqv - ak * dp2_p) * invk;
                cpw[idx] = cp_p;
                dpw[idx] = dp0_p;
                a[idx] = dp1_p;
                b[idx] = dp2_p;
                kh_curr = kh_next; s_curr = s_next;
                sthl_curr = sthl_next; sqc_curr = sqc_next; sqv_curr = sqv_next;
            }
            real tx = thl_in[top], cx = sqc[top], vx = sqv[top];
            thl[top] = tx; sqc2[top] = cx; sqv2[top] = vx;
            if (vx < 1.0e-20f || cx < 0.0f) need_repair = true;
            for (int k = nz - 2; k >= 0; --k) {
                const int idx = base + k;
                const real cpk = cpw[idx];
                tx = dpw[idx] - cpk * tx;
                cx = a[idx] - cpk * cx;
                vx = b[idx] - cpk * vx;
                thl[idx] = tx;
                sqc2[idx] = cx;
                sqv2[idx] = vx;
                if (vx < 1.0e-20f || cx < 0.0f) need_repair = true;
            }
        }

        // --- Cloud ice: pure diffusion (GSD41: khdz[0]=0, rhoinv=1) ---
        {
            const real kh1 = APM_K(dfh, base + 1);
            const real inv0 = 1.0f / (1.0f + dtz0 * kh1);
            real cp_p = (-dtz0 * kh1) * inv0;
            real dp0_p = sqi[base] * inv0;
            cpw[base] = cp_p;
            dpw[base] = dp0_p;
            real kh_curr = kh1;
            for (int k = 1; k < nz - 1; ++k) {
                const int idx = base + k;
                const real dtzk = APM_DTZ(idx);
                const real kh_next = APM_K(dfh, idx + 1);
                const real ak = -dtzk * kh_curr;
                const real bk = 1.0f + dtzk * (kh_curr + kh_next);
                const real ck = -dtzk * kh_next;
                const real invk = 1.0f / (bk - ak * cp_p);
                cp_p = ck * invk;
                dp0_p = (sqi[idx] - ak * dp0_p) * invk;
                cpw[idx] = cp_p;
                dpw[idx] = dp0_p;
                kh_curr = kh_next;
            }
            real ix = sqi[top];
            sqi2[top] = ix;
            if (ix < 0.0f) need_repair = true;
            for (int k = nz - 2; k >= 0; --k) {
                const int idx = base + k;
                ix = dpw[idx] - cpw[idx] * ix;
                sqi2[idx] = ix;
                if (ix < 0.0f) need_repair = true;
            }
        }

        if (!old_cloud_tendencies && need_repair) {
            // The moisture repair, only in a column that holds negative moisture.
            real p_prev = p[base], dz_prev = dz0;
            real p_curr = p[base + 1], dz_curr = dz[base + 1];
            real p_int_prev = (p_curr * dz_prev + p_prev * dz_curr) / (dz_prev + dz_curr);
            delp[base] = psfc - p_int_prev;
            for (int k = 1; k < nz - 1; ++k) {
                const int idx = base + k;
                const real dzk = dz_curr;
                const real p_next = p[idx + 1];
                const real dz_next = dz[idx + 1];
                const real p_int_next = (p_next * dzk + p_curr * dz_next) / (dzk + dz_next);
                delp[idx] = p_int_prev - p_int_next;
                p_int_prev = p_int_next;
                p_curr = p_next;
                dz_curr = dz_next;
            }
            delp[top] = delp[top - 1];
            for (int k = 0; k < nz; ++k) {
                const int idx = base + k;
                sqs2[idx] = sqs[idx];
                dqv[idx] = (sqv2[idx] - sqv[idx]) * inv_delt;
                dqc[idx] = (sqc2[idx] - sqc[idx]) * inv_delt;
                dqi[idx] = (sqi2[idx] - sqi[idx]) * inv_delt;
                dqs[idx] = 0.0f;
#if defined(MYNN_FILL_HEAT_ONCE)
                // MY3 (NCAR/MYNN-EDMF e4476911): theta before the repair, which adds its fill's heat once.
                const real inv_ex = 1.0f / exner[idx];
                dth[idx] = (thl[idx] + (xlvcp * inv_ex) * sqc2[idx] + (xlscp * inv_ex) * sqi2[idx] - th[idx]) * inv_delt;
#else
                dth[idx] = 0.0f;
#endif
            }
            mynn_moisture_check_column(
                delt, delp + base, exner + base, sqv2 + base, sqc2 + base,
                sqi2 + base, sqs2 + base, thl + base, dqv + base, dqc + base,
                dqi + base, dqs + base, dth + base, nz);
        } else {
            for (int k = 0; k < nz; ++k) dqs[base + k] = 0.0f;
        }
        // Mixing-ratio conversion, ozone and theta tendency in one pass.
        for (int k = 0; k < nz; ++k) {
            const int idx = base + k;
            const real denom = 1.0f - sqv2[idx];
#if defined(MYNN_COLUMN_MASS)
            if (!old_cloud_tendencies) {
                // MY2: the moved mass over the starting state's dry mass.
                const real dry = 1.0f / (1.0f - sqv[idx]);
                dqv[idx] = ((sqv2[idx] - sqv[idx]) * inv_delt) * dry;
                dqc[idx] = ((sqc2[idx] - sqc[idx]) * inv_delt) * dry;
                dqi[idx] = ((sqi2[idx] - sqi[idx]) * inv_delt) * dry;
            } else
#endif
            if (denom == 0.0f) {
                dqv[idx] = 0.0f; dqc[idx] = 0.0f; dqi[idx] = 0.0f;
            } else {
                const real inv_den = 1.0f / denom;
                dqv[idx] = (sqv2[idx] * inv_den - qv[idx]) * inv_delt;
                real dqc_v = (sqc2[idx] * inv_den - qc_original[idx]) * inv_delt;
                real dqi_v = (sqi2[idx] * inv_den - qi_original[idx]) * inv_delt;
                if (old_cloud_tendencies) {
                    if (dqc_v * delt + qc_original[idx] < 0.0f) dqc_v = -qc_original[idx] * inv_delt;
                    if (dqi_v * delt + qi_original[idx] < 0.0f) dqi_v = -qi_original[idx] * inv_delt;
                }
                dqc[idx] = dqc_v;
                dqi[idx] = dqi_v;
            }
            const real oz = ozone[idx];
            dozone[idx] = (oz < 0.0f) ? (-0.99f * oz * inv_delt) : 0.0f;
            const real inv_ex = 1.0f / exner[idx];
            const real c_use = old_cloud_tendencies ? sqc[idx] : sqc2[idx];
            const real i_use = old_cloud_tendencies ? sqi[idx] : sqi2[idx];
#if defined(MYNN_FILL_HEAT_ONCE)
            // MY3: a repaired column's theta was written before the repair, above.
            if (old_cloud_tendencies || !need_repair)
#endif
            dth[idx] = (thl[idx] + (xlvcp * inv_ex) * c_use + (xlscp * inv_ex) * i_use - th[idx]) * inv_delt;
        }
        return;
    }
#undef APM_DTZ
#undef APM_K
#endif
"""

_PLUMES = r"""
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41) && !defined(MYNN_EXPORT_PLUME_EDGE)
    {
        // Each plume marches up the column in registers; plume_scratch and work_scratch are not used.
        for (int k = 0; k < nz; ++k) {
            edmf_a_o[base + k] = 0.0f;
            edmf_w_o[base + k] = 0.0f;
            edmf_qt_o[base + k] = 0.0f;
            edmf_thl_o[base + k] = 0.0f;
            edmf_ent_o[base + k] = 0.0f;
            edmf_qc_o[base + k] = 0.0f;
            qc_bl_o[base + k] = qc_bl_in[base + k];
            cldfra_bl_o[base + k] = cldfra_bl_in[base + k];
            vt_o[base + k] = vt_in[base + k];
            vq_o[base + k] = vq_in[base + k];
        }
        for (int k = 0; k <= nz; ++k) {
            s_aw_o[ibase + k] = 0.0f;
            s_awthl_o[ibase + k] = 0.0f;
            s_awqt_o[ibase + k] = 0.0f;
            s_awqv_o[ibase + k] = 0.0f;
            s_awqc_o[ibase + k] = 0.0f;
            s_awu_o[ibase + k] = 0.0f;
            s_awv_o[ibase + k] = 0.0f;
        }

        real maxw = 0.0f, cloud_base = 9000.0f;
        int k50 = 1;
        for (int k = 0; k < nz - 1; ++k) {
            if (zw[zbase + k] > pblh + 500.0f) break;
            real wpbl = w[base + k];
            if (wpbl < 0.0f) wpbl = 2.0f * wpbl;
            maxw = fmaxf(maxw, fabsf(wpbl));
            if (zw[zbase + k] <= 50.0f) k50 = k + 1;
            if (qc[base + k] > 1.0e-5f && cloud_base == 9000.0f)
                cloud_base = 0.5f * (zw[zbase + k] + zw[zbase + k + 1]);
        }
        maxw = fmaxf(0.0f, maxw - 0.5f);
        real psig_w = fminf(fmaxf(0.0f, 1.0f - maxw * 2.0f), psig_shcu);
        fltv = flt + 0.6112f * flq;
        real fltv2 = (psig_w == 0.0f && fltv > 0.0f) ? (-fltv) : fltv;

        int superadiabatic = 0;
        const real hux = (landsea - 1.5f >= 0.0f) ? -0.002f : -0.005f;
        const real tvs = ts;
        const int nsuper = (k50 - 1 > 1) ? (k50 - 1) : 1;
        for (int k = 0; k < nsuper; ++k) {
            real gradient = (k == 0)
                ? ((th[base] - tvs) / (0.5f * dz[base]))
                : ((th[base + k] - th[base + k - 1]) / (0.5f * (dz[base + k] + dz[base + k - 1])));
            if (gradient < hux) { superadiabatic = 1; }
            else { superadiabatic = 0; break; }
        }

        // GSD41 fixed 100 m plume diameter classes
        int nup_lim = max(1, min(nup, (int)((dx * dcut) / 100.0f)));
        real maxwidth = fminf(1.2f * pblh, cloud_base);
        if (landsea - 1.5f < 0.0f) {
            real width_flx = fmaxf(fminf(1000.0f * (0.6f * tanhf((flt - 0.050f) / 0.03f) + 0.5f), 1000.0f), 0.0f);
            maxwidth = fminf(maxwidth, width_flx);
        }
        int nup_eff = min(max((int)((maxwidth - fmodf(maxwidth, 100.0f)) / 100.0f), 0), nup_lim);
        real nup2 = (real)nup_eff;
        const real minwidth = 100.0f;

        int ktop = 0;
        real ztop = 0.0f, maxmf = 0.0f;
        if (fltv2 > 0.002f && nup_eff >= 1 && superadiabatic) {
            const real dl = 100.0f;
            const real inv_dx2 = 1.0f / (dx * dx);
            real cn = 0.0f;
            for (int i = 0; i < nup_eff; ++i) {
                real len = minwidth + dl * (real)i;
                cn += powf(len, dpow) * (len * len) * inv_dx2 * dl;
            }
            const real c_norm = atot / cn;
            const real acfac = 0.5f * tanhf((fltv2 - 0.02f) / 0.09f) + 0.5f;
            const real z0 = 50.0f, pwmin = 0.1f, pwmax = 0.4f, csigma = 1.34f;
            const real wstar = fmaxf(1.0e-2f, powf((grav / thv[base]) * fltv2 * pblh, onethird));
            const real qstar = fmaxf(flq, 1.0e-5f) / wstar;
            const real thstar = flt / wstar;
            const real exc_fac = 0.58f;
            const real zratio = powf(z0 / pblh, onethird);
            const real sigma_w = csigma * wstar * zratio * (1.0f - 0.8f * z0 / pblh);
            const real scalar_zratio = 1.0f / zratio;
            const real sigma_qt = csigma * qstar * scalar_zratio;
            const real sigma_th = csigma * thstar * scalar_zratio;
            const real wmin = fminf(sigma_w * pwmin, 0.1f);
            const real wmax = fminf(sigma_w * pwmax, 0.3f);
            const real dz0 = dz[base], dz1 = dz[base + 1];
            const real u0i = mynn_up(u[base], u[base + 1], dz0, dz1);
            const real v0i = mynn_up(v[base], v[base + 1], dz0, dz1);
            const real thl0i = mynn_up(thl[base], thl[base + 1], dz0, dz1);
            const real qt0i = mynn_up(qt[base], qt[base + 1], dz0, dz1);
            const real inv_sigw = 1.0f / sigma_w;
            const real ramp = fminf(pblh + 1500.0f, 3500.0f);
            const real z_damp = fminf(pblh + 2000.0f, 3000.0f);
            const real z_cut = fminf(pblh + 3000.0f, 4500.0f);

            for (int i = 0; i < nup_eff; ++i) {
                const real len = minwidth + dl * (real)i;
                const real pa = c_norm * powf(len, dpow) * (len * len) * inv_dx2 * dl * acfac;
                real pw = wmin + ((real)(i + 1) / (real)nup) * (wmax - wmin);
                real pu = u0i, pv = v0i, pqc = 0.0f;
                const real exc_heat = (exc_fac * pw * sigma_th) * inv_sigw;
                real pthl = thl0i + exc_heat;
                const real exc_moist = (exc_fac * pw * sigma_qt) * inv_sigw;
                real pqt = qt0i + exc_moist;

                {
                    const real aw = pa * pw * psig_w;
                    s_aw_o[ibase + 1] += aw;
                    s_awthl_o[ibase + 1] += aw * pthl;
                    s_awqt_o[ibase + 1] += aw * pqt;
                    s_awqc_o[ibase + 1] += aw * pqc;
                    s_awu_o[ibase + 1] += aw * pu;
                    s_awv_o[ibase + 1] += aw * pv;
                    edmf_a_o[base] += pa;
                    edmf_w_o[base] += pa * pw;
                    edmf_qt_o[base] += pa * pqt;
                    edmf_thl_o[base] += pa * pthl;
                    edmf_ent_o[base] += pa * 0.001f;
                    edmf_qc_o[base] += pa * pqc;
                }

                int overshoot = 0;
                real plume_qc = 0.0f;
                for (int k = 1; k < nz - 1; ++k) {
                    real e = 0.35f / (fminf(fmaxf(pw, 0.75f), 1.9f) * len);
                    e = fmaxf(e, 0.0003f);
                    const real zwk = zw[zbase + k];
                    const real zwkp1 = zw[zbase + k + 1];
                    if (zwk >= ramp) e += (zwk - ramp) * 5.0e-6f;
                    e *= (1.0f - rstoch[base + k]);
                    const real dzk_z = zwkp1 - zwk;
                    e = fminf(e, 0.9f / dzk_z);

                    const real ent_exp = e * dzk_z;
                    const real qtn = pqt * (1.0f - ent_exp) + qt[base + k] * ent_exp;
                    const real thln = pthl * (1.0f - ent_exp) + thl[base + k] * ent_exp;
                    const real un = pu * (1.0f - ent_exp) + u[base + k] * ent_exp;
                    const real vn = pv * (1.0f - ent_exp) + v[base + k] * ent_exp;

                    const real dzk = dz[base + k], dzkp1 = dz[base + k + 1];
                    const real pk = mynn_up(p[base + k], p[base + k + 1], dzk, dzkp1);
                    real thvn;
                    mynn_condensation_edmf(qtn, thln, pk, zwkp1, &plume_qc, &thvn);
                    const real thvk = mynn_up(thv[base + k], thv[base + k + 1], dzk, dzkp1);
                    const real buoyancy = grav * (thvn / thvk - 1.0f);
                    const real bcoeff = (buoyancy > 0.0f) ? 0.15f : 0.2f;
                    const real dz_m1 = zwk - zw[zbase + k - 1];
                    const real step_z = fminf(dz_m1, 250.0f);
                    const real divisor = (pw < 0.2f) ? 0.2f : pw;
                    real wn = pw + (-2.0f * e * pw + (bcoeff * buoyancy) / divisor) * step_z;
                    const real limit = fminf(1.25f * dz_m1 / 200.0f, 2.0f);
                    wn = fminf(fmaxf(wn, pw - limit), pw + limit);
                    wn = fminf(fmaxf(wn, 0.0f), 3.0f);
                    if (fltv2 > 0.05f && wn <= 0.0f && overshoot == 0) {
                        overshoot = 1;
                        const real thvkm1 = mynn_up(thv[base + k - 1], thv[base + k], dz[base + k - 1], dzk);
                        if (thvk - thvkm1 > 0.0f) {
                            const real bvf = sqrtf((gtr * (thvk - thvkm1)) / dzk);
                            const real frz = pw / (bvf * dzk);
                            if (frz >= 0.5f) wn = fminf(frz, 1.0f) * pw;
                        }
                    } else if (fltv2 > 0.05f && overshoot == 1) {
                        wn = 0.0f;
                    }
                    wn *= expf(-fmaxf(zwkp1 - z_damp, 0.0f) * 1.0e-3f);
                    if (zwkp1 >= z_cut) wn = 0.0f;

                    if (wn > 0.0f) {
                        pw = wn; pthl = thln; pqt = qtn; pqc = plume_qc; pu = un; pv = vn;
                        if (k + 1 > ktop) ktop = k + 1;
                        const real aw = pa * pw * psig_w;
                        s_aw_o[ibase + k + 1] += aw;
                        s_awthl_o[ibase + k + 1] += aw * pthl;
                        s_awqt_o[ibase + k + 1] += aw * pqt;
                        s_awqc_o[ibase + k + 1] += aw * pqc;
                        s_awu_o[ibase + k + 1] += aw * pu;
                        s_awv_o[ibase + k + 1] += aw * pv;
                        edmf_a_o[base + k] += pa;
                        edmf_w_o[base + k] += pa * pw;
                        edmf_qt_o[base + k] += pa * pqt;
                        edmf_thl_o[base + k] += pa * pthl;
                        edmf_ent_o[base + k] += pa * e;
                        edmf_qc_o[base + k] += pa * pqc;
                    } else {
                        break;
                    }
                }
            }
        } else {
            nup2 = 0.0f;
        }
        if (ktop > nz - 1) ktop = nz - 1;
        ztop = (ktop == 0) ? 0.0f : zw[zbase + ktop - 1];

        if (nup2 == 0.0f || ktop == 0) {
            edmf_a_o[base] = 0.0f; edmf_w_o[base] = 0.0f; edmf_qt_o[base] = 0.0f;
            edmf_thl_o[base] = 0.0f; edmf_ent_o[base] = 0.0f; edmf_qc_o[base] = 0.0f;
            s_aw_o[ibase + 1] = 0.0f; s_awthl_o[ibase + 1] = 0.0f; s_awqt_o[ibase + 1] = 0.0f;
            s_awqv_o[ibase + 1] = 0.0f; s_awqc_o[ibase + 1] = 0.0f; s_awu_o[ibase + 1] = 0.0f;
            s_awv_o[ibase + 1] = 0.0f;
        } else {
            for (int k = 0; k < ktop; ++k) {
                s_awqv_o[ibase + k + 1] = s_awqt_o[ibase + k + 1] - s_awqc_o[ibase + k + 1];
            }
            real flx1 = 0.0f;
            if (s_aw_o[ibase + 1] != 0.0f) {
                const real dzi0 = 0.5f * (dz[base] + dz[base + 1]);
                flx1 = fmaxf(s_aw_o[ibase + 1] * (th[base] - th[base + 1]) / dzi0, 1.0e-5f);
            }
            real adjustment = 1.0f;
            const real threshold = fluxportion * flt / dz[base];
            if (flx1 > threshold && flx1 > 0.0f) {
                adjustment = threshold / flx1;
                for (int k = 1; k <= ktop; ++k) {
                    s_aw_o[ibase + k] *= adjustment;
                    s_awthl_o[ibase + k] *= adjustment;
                    s_awqt_o[ibase + k] *= adjustment;
                    s_awqc_o[ibase + k] *= adjustment;
                    s_awqv_o[ibase + k] *= adjustment;
                    s_awu_o[ibase + k] *= adjustment;
                    s_awv_o[ibase + k] *= adjustment;
                }
            }
#if defined(MYNN_COLUMN_MASS)
            // MY2: area times velocity becomes a mass flux, with the interface density between layers k and
            // k+1; the last interface is closed, as the diffusion's is.
            for (int k = 0; k < ktop; ++k) {
                const real face = k == nz - 2 ? 0.0f
                    : mynn_up(rho[base + k], rho[base + k + 1], dz[base + k], dz[base + k + 1]);
                s_aw_o[ibase + k + 1] *= face;
                s_awthl_o[ibase + k + 1] *= face;
                s_awqt_o[ibase + k + 1] *= face;
                s_awqv_o[ibase + k + 1] *= face;
                s_awqc_o[ibase + k + 1] *= face;
                s_awu_o[ibase + k + 1] *= face;
                s_awv_o[ibase + k + 1] *= face;
            }
#endif
            for (int k = 0; k < ktop; ++k) {
                const real asum = edmf_a_o[base + k];
                if (asum > 0.0f) {
                    const real inv_a = 1.0f / asum;
                    edmf_w_o[base + k] *= inv_a;
                    edmf_qt_o[base + k] *= inv_a;
                    edmf_thl_o[base + k] *= inv_a;
                    edmf_ent_o[base + k] *= inv_a;
                    edmf_qc_o[base + k] *= inv_a;
                    edmf_a_o[base + k] = asum * adjustment * psig_w;
                    const real product = edmf_a_o[base + k] * edmf_w_o[base + k];
                    if (product > maxmf) maxmf = product;
                    if (k > 0 && edmf_qc_o[base + k] > 0.0f && edmf_qc_o[base + k - 1] == 0.0f) {
                        kbot_o[column] = k + 1;
                        mf_at_base_o[column] = product;
                    }
                }
            }
            const real r_v = 461.6f, cp_g = 1004.5f;
            const real rcp_g = 287.0f / cp_g;
            const real ep_2 = 287.0f / r_v, ep_3 = 1.0f - ep_2;
            const real cpv_g = 4.0f * r_v, xlvcp_g = 2.5e6f / cp_g;
            const real tv0_g = (r_v / 287.0f - 1.0f) * 300.0f;
            for (int k = 1; k < nz - 2; ++k) {
                if (k + 1 > ktop) break;
                if (!(0.5f * (edmf_qc_o[base + k] + edmf_qc_o[base + k - 1]) > 0.0f)) continue;
                const real dzik = 0.5f * (dz[base + k] + dz[base + k + 1]);
                const real dzikm1 = 0.5f * (dz[base + k - 1] + dz[base + k]);
                const real exi_k = mynn_up(exner[base + k], exner[base + k + 1], dz[base + k], dz[base + k + 1]);
                const real exi_km1 = mynn_up(exner[base + k - 1], exner[base + k], dz[base + k - 1], dz[base + k]);
                const real eth_k = edmf_thl_o[base + k] + (xlvcp / exi_k) * edmf_qc_o[base + k];
                const real eth_km1 = edmf_thl_o[base + k - 1] + (xlvcp / exi_km1) * edmf_qc_o[base + k - 1];
                const real thp = mynn_up(eth_k, eth_km1, dzik, dzikm1);
                const real qtp = mynn_up(edmf_qt_o[base + k], edmf_qt_o[base + k - 1], dzik, dzikm1);
                const real tp = thp * exner[base + k];
                const real esat = mynn_gsd41_esat_blend(tp);
                const real qsl = (ep_2 * esat) / fmaxf(1.0e-4f, p[base + k] - ep_3 * esat);
                const real qcp = (edmf_qc_o[base + k] > 0.0f && edmf_qc_o[base + k - 1] > 0.0f)
                    ? (0.5f * (edmf_qc_o[base + k] + edmf_qc_o[base + k - 1]))
                    : fmaxf(0.0f, qtp - qsl);
                const real xl = mynn_gsd41_xl_blend(tk[base + k]);
                const real tlk = thl[base + k] * powf(p[base + k] * 1.0e-5f, rcp_g);
                const real qsat_tl = mynn_gsd41_qsat_blend(tlk, p[base + k]);
                const real rsl = (xl * qsat_tl) / (r_v * tlk * tlk);
                const real cpm = cp_g + qt[base + k] * cpv_g;
                const real a_cb = 1.0f / (1.0f + (xl * rsl) / cpm);
                const real b9 = a_cb * rsl;
                const real asum = edmf_a_o[base + k] + edmf_a_o[base + k - 1];
                const real q2p = xlvcp_g / exner[base + k];
                const real pt = thl[base + k] + q2p * qcp * 0.5f * asum;
                const real bb = (b9 * tk[base + k]) / pt;
                const real qww = 1.0f + 0.61f * qt[base + k];
                const real alpha = 0.61f * pt;
                const real tt = th[base + k] * exner[base + k];
                const real beta = (pt * xl) / (tt * cp_g) - 1.61f * pt;
                const real f_cb = (a_cb > 0.0f) ? fminf(1.0f / a_cb, 4.0f) : 1.0f;
                real sigq = (9.0e-3f * 0.5f * asum) * (0.5f * (edmf_w_o[base + k] + edmf_w_o[base + k - 1])) * f_cb;
                sigq = sqrtf(sigq * sigq + sgm_gsd41[base + k] * sgm_gsd41[base + k]);
                const real qmq = a_cb * (qt[base + k] - qsat_tl);
                const real mf_cf = fminf(fmaxf(0.5f + 0.36f * atanf(1.55f * (qmq / sigq)), 0.01f), 0.6f);
                if (cldfra_bl_o[base + k] < 0.5f) {
                    const real ahalf = 0.5f * asum;
                    if (mf_cf > ahalf) {
                        cldfra_bl_o[base + k] = mf_cf;
                        qc_bl_o[base + k] = (qcp * ahalf) / mf_cf;
                    } else {
                        cldfra_bl_o[base + k] = ahalf;
                        qc_bl_o[base + k] = qcp;
                    }
                }
                const real q1 = fmaxf(qmq / fmaxf(sigq, 1.0e-10f), -5.0f);
                real fng;
                if (q1 >= 1.0f) fng = 1.0f;
                else if (q1 >= -1.7f) fng = expf(-0.4f * (q1 - 1.0f));
                else if (q1 >= -2.5f) fng = 3.0f + expf(-3.8f * (q1 + 1.7f));
                else fng = fminf(23.9f + expf(-1.6f * (q1 + 2.5f)), 60.0f);
                const real cw = fminf(0.4f, cldfra_bl_o[base + k]);
                vt_o[base + k] = qww - cw * beta * bb * fng - 1.0f;
                vq_o[base + k] = alpha + cw * beta * a_cb * fng - tv0_g;
            }
            real maxqc = edmf_qc_o[base];
            for (int k = 1; k < ktop; ++k)
                if (edmf_qc_o[base + k] > maxqc) maxqc = edmf_qc_o[base + k];
            if (maxqc < 1.0e-8f) maxmf = -maxmf;
        }

        maxwidth_o[column] = maxwidth;
        ktop_o[column] = ktop;
        ztop_o[column] = ztop;
        maxmf_o[column] = maxmf;
        nupdraft_o[column] = (int)nup2;
        return;
    }
#endif
"""

_FUSED = r"""
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41)

// mynn_wrapper_to_specific, mynn_driver_prep_columns and mynn_gsd41_thvl_columns in one pass.  The species are
// read where they lie: src_pitch columns a level, this chunk starting at col_base.
extern "C" __global__
void mynn_gsd41_prep_fused(
    const real* __restrict__ qv_raw, const real* __restrict__ qc_raw,
    const real* __restrict__ qi_raw, const real* __restrict__ qs_raw,
    const real* __restrict__ dz_raw, const real* __restrict__ exner_raw,
    const real* __restrict__ th_raw, const real* __restrict__ tk_raw,
    const real* __restrict__ qc_bl_raw, const real* __restrict__ cldfra_bl_raw,
    const real* __restrict__ ust,
    real* __restrict__ sqv_raw, real* __restrict__ sqc_raw,
    real* __restrict__ sqi_raw, real* __restrict__ sqs_raw,
    real* __restrict__ zw_raw, real* __restrict__ sqw_raw,
    real* __restrict__ thl_raw, real* __restrict__ thetav_raw,
    real* __restrict__ thvl_raw, real* __restrict__ qke_seed_raw,
    int flag_qi, int write_seed, int nz, int ncol, int src_pitch, int col_base)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= ncol) return;
    const size_t ld = (size_t)ncol;
    const size_t sld = (size_t)src_pitch;
    const size_t scol = (size_t)(col_base + column);
    const real xlvcp = XLV / CP;
    const real xlscp = (XLV + 3.50e5f) / CP;
    const real ustar = write_seed ? ust[column] : 0.0f;
    const real lead = 5.0f * ustar;
    const real reach = ustar * 700.0f;
    const real inv_denom = write_seed ? (1.0f / (fmaxf(ustar, 0.01f) * 700.0f)) : 0.0f;

    real z_acc = 0.0f;
    zw_raw[column] = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const size_t idx = (size_t)k * ld + (size_t)column;
        const size_t sidx = (size_t)k * sld + scol;
        const real qv_k = qv_raw[sidx];
        const real inv_den = 1.0f / (1.0f + qv_k);
        const real sqv_k = qv_k * inv_den;
        const real sqc_k = qc_raw[sidx] * inv_den;
        const real sqi_k = qi_raw[sidx] * inv_den;
        const real sqs_k = qs_raw[sidx] * inv_den;
        sqv_raw[idx] = sqv_k;
        sqc_raw[idx] = sqc_k;
        sqi_raw[idx] = sqi_k;
        sqs_raw[idx] = sqs_k;

        const real th_k = th_raw[idx];
        const real inv_ex = 1.0f / exner_raw[idx];
        sqw_raw[idx] = (sqv_k + sqc_k) + sqi_k;
        thl_raw[idx] = (th_k - (xlvcp * inv_ex) * sqc_k) - (xlscp * inv_ex) * sqi_k;
        thetav_raw[idx] = th_k * (1.0f + 0.608f * sqv_k);

        real sqc9 = sqc_k;
        real sqi9 = flag_qi ? sqi_k : 0.0f;
        const bool clear = flag_qi ? (sqc_k < 1.0e-6f && sqi9 < 1.0e-8f) : (sqc_k < 1.0e-6f);
        if (clear) {
            const real cf = cldfra_bl_raw[sidx];
            if (cf > 0.001f) {
                const real liq = fminf(1.0f, fmaxf(0.0f, (tk_raw[idx] - 254.0f) * (1.0f / 15.0f)));
                const real qcb_cf = qc_bl_raw[sidx] * cf;
                sqc9 = qcb_cf * liq;
                sqi9 = qcb_cf * (1.0f - liq);
            }
        }
        const real thlsg = (th_k - (xlvcp * inv_ex) * sqc9) - (xlscp * inv_ex) * sqi9;
        thvl_raw[idx] = thlsg * (1.0f + 0.61f * sqv_k);

        if (write_seed) {
            qke_seed_raw[idx] = lead * fmaxf((reach - z_acc) * inv_denom, 0.01f);
        }
        z_acc += dz_raw[idx];
        zw_raw[(size_t)(k + 1) * ld + (size_t)column] = z_acc;
    }
}

// The driver's surface row and the GRIMS diagnostics: both read the lowest layer only.
extern "C" __global__
void mynn_gsd41_surface_grims_fused(
    const real* __restrict__ rho_raw, const real* __restrict__ exner_raw,
    const real* __restrict__ dz_raw, const real* __restrict__ qv_raw,
    const real* __restrict__ th_raw,
    const real* __restrict__ ust, const real* __restrict__ hfx,
    const real* __restrict__ qfx, const real* __restrict__ ts,
    const real* __restrict__ rmol_in, const real* __restrict__ pblh,
    real* __restrict__ flt, real* __restrict__ fltv,
    real* __restrict__ flq, real* __restrict__ flqv,
    real* __restrict__ flqc, real* __restrict__ th_sfc,
    real* __restrict__ rmol, real* __restrict__ zet,
    real* __restrict__ pmz, real* __restrict__ phh,
    real* __restrict__ wstar, real* __restrict__ delta,
    int ncol, int col_base)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    const real p608 = RV / RD - 1.0f;
    const real rho0 = rho_raw[c];
    const real exner0 = exner_raw[c];
    const real qv0 = qv_raw[col_base + c];
    const real hfx0 = hfx[c];
    const real qfx0 = qfx[c];
    const real ust0 = ust[c];
    const real cpm = CP * (1.0f + 0.84f * qv0);
    const real qflux = qfx0 / rho0;
    const real surface_theta = ts[c] / exner0;
    const real tflux = hfx0 / (rho0 * cpm);

    flqv[c] = qflux;
    flqc[c] = 0.0f;
    flq[c] = qflux;
    flt[c] = tflux;
    fltv[c] = tflux + (qflux * p608) * surface_theta;
    th_sfc[c] = surface_theta;

    const real rm = rmol_in[c];
    rmol[c] = rm;
    const real z = 0.5f * dz_raw[c] * rm;
    zet[c] = z;
    if (z >= 0.0f) {
        pmz[c] = 1.0f + 4.0f * z;
        phh[c] = 1.0f + 5.0f * z;
    } else {
        const real s = sqrtf(1.0f - 16.0f * z);
        pmz[c] = 1.0f / sqrtf(s) - z;
        phh[c] = 1.0f / s;
    }

    // GRIMS diagnostics (wstar, delta)
    const real th0 = th_raw[c];
    const real pblh0 = pblh[c];
    const real govrth = 9.81f / th0;
    const real sflux = tflux + qflux * p608 * th0;
    const real w3 = govrth * fmaxf(sflux, 0.0f) * pblh0;
    wstar[c] = powf(w3, 0.33333335f);
    const real wm3 = w3 + 5.0f * (ust0 * ust0 * ust0);
    const real wm2 = powf(wm3, 0.6666667f);
    const real delb = govrth * 0.001f * pblh0;
    delta[c] = fminf(0.02f * pblh0 + (0.05f * wm2) / delb, 100.0f);
}

#if defined(MYNN_COLUMN_MASS)
// MY2 (gpuwm/correct_mode.py), as the ordinary solve has it.  i is a word index of a column whose levels are
// ld words apart; top_i is its top layer.
#define APF_DTZ(i) (delt / (dz_raw[i] * rho_raw[i]))
#define APF_K(kd, i) ((i) == top_i ? 0.0f : fmaxf((rho_raw[i] * dz_raw[(i) - ld] + rho_raw[(i) - ld] * dz_raw[i]) \
                                                  / (dz_raw[(i) - ld] + dz_raw[i]), 1.0e-4f) * kd[i])
#else
#define APF_DTZ(i) (delt / dz_raw[i])
#define APF_K(kd, i) (kd[i])
#endif

// The fused solve's moisture repair: a column whose solve left negative moisture is solved again into the work
// rows and repaired as the ordinary solve repairs it.  Not inlined, so the common path keeps its registers.
__device__ __noinline__ void mynn_gsd41_tendencies_repair_fallback(
    int column, int nz, int ncol, int src_pitch, int dst_pitch, int col_base,
    real delt, real psfc, real flt, real flqv, real flqc,
    const real* __restrict__ dz_raw, const real* __restrict__ rho_raw, const real* __restrict__ p_raw,
    const real* __restrict__ exner_raw, const real* __restrict__ th_raw,
    const real* __restrict__ qv_raw, const real* __restrict__ qc_orig_raw,
    const real* __restrict__ qi_orig_raw, const real* __restrict__ thl_in_raw,
    const real* __restrict__ sqv_raw, const real* __restrict__ sqc_raw,
    const real* __restrict__ sqi_raw, const real* __restrict__ tcd_raw,
    const real* __restrict__ qcd_raw, const real* __restrict__ dfh_raw,
    const real* __restrict__ el_raw, const real* __restrict__ qke_raw,
    const real* __restrict__ s_aw_raw, const real* __restrict__ s_awthl_raw,
    const real* __restrict__ s_awqv_raw, const real* __restrict__ s_awqc_raw,
    real* __restrict__ dth_raw, real* __restrict__ dqv_raw,
    real* __restrict__ dqc_raw, real* __restrict__ dqi_raw,
    real* __restrict__ delp_raw, real* __restrict__ cpw_raw,
    real* __restrict__ dpw_raw, real* __restrict__ a_raw, real* __restrict__ b_raw,
    real* __restrict__ thl_raw, real* __restrict__ sqv2_raw,
    real* __restrict__ sqc2_raw, real* __restrict__ sqi2_raw, real* __restrict__ sqs2_raw)
{
    const int scol = col_base + column;
    const size_t ld = (size_t)ncol;
    const size_t top_i = (size_t)(nz - 1) * ld + (size_t)column;
#define APF_I(k) ((size_t)(k) * ld + (size_t)column)
    MynnColumn<const real> dz = {dz_raw + column, (size_t)ncol};
    MynnColumn<const real> p = {p_raw + column, (size_t)ncol};
    MynnColumn<const real> exner = {exner_raw + column, (size_t)ncol};
    MynnColumn<const real> th = {th_raw + column, (size_t)ncol};
    MynnColumn<const real> qv = {qv_raw + scol, (size_t)src_pitch};
    MynnColumn<const real> qc_original = {qc_orig_raw + scol, (size_t)src_pitch};
    MynnColumn<const real> qi_original = {qi_orig_raw + scol, (size_t)src_pitch};
    MynnColumn<const real> thl_in = {thl_in_raw + column, (size_t)ncol};
    MynnColumn<const real> sqv = {sqv_raw + column, (size_t)ncol};
    MynnColumn<const real> sqc = {sqc_raw + column, (size_t)ncol};
    MynnColumn<const real> sqi = {sqi_raw + column, (size_t)ncol};
    MynnColumn<const real> tcd = {tcd_raw + column, (size_t)ncol};
    MynnColumn<const real> qcd = {qcd_raw + column, (size_t)ncol};
    MynnColumn<const real> el = {el_raw + column, (size_t)ncol};
    MynnColumn<const real> qke = {qke_raw + column, (size_t)ncol};
    MynnColumn<const real> s_aw = {s_aw_raw + column, (size_t)ncol};
    MynnColumn<const real> s_awthl = {s_awthl_raw + column, (size_t)ncol};
    MynnColumn<const real> s_awqv = {s_awqv_raw + column, (size_t)ncol};
    MynnColumn<const real> s_awqc = {s_awqc_raw + column, (size_t)ncol};
    const int dcol = (dst_pitch == ncol) ? column : scol;
    MynnColumn<real> dth = {dth_raw + dcol, (size_t)dst_pitch};
    MynnColumn<real> dqv = {dqv_raw + dcol, (size_t)dst_pitch};
    MynnColumn<real> dqc = {dqc_raw + dcol, (size_t)dst_pitch};
    MynnColumn<real> dqi = {dqi_raw + dcol, (size_t)dst_pitch};
    MynnColumn<real> delp = {delp_raw + column, (size_t)ncol};
    MynnColumn<real> cpw = {cpw_raw + column, (size_t)ncol};
    MynnColumn<real> dpw = {dpw_raw + column, (size_t)ncol};
    MynnColumn<real> a = {a_raw + column, (size_t)ncol};
    MynnColumn<real> b = {b_raw + column, (size_t)ncol};
    MynnColumn<real> thl = {thl_raw + column, (size_t)ncol};
    MynnColumn<real> sqv2 = {sqv2_raw + column, (size_t)ncol};
    MynnColumn<real> sqc2 = {sqc2_raw + column, (size_t)ncol};
    MynnColumn<real> sqi2 = {sqi2_raw + column, (size_t)ncol};
    MynnColumn<real> sqs2 = {sqs2_raw + column, (size_t)ncol};

    const real inv_delt = 1.0f / delt;
    const real xlvcp = XLV / CP;
    const real xlscp = (XLV + 3.50e5f) / CP;
    const real inv_24cp = 0.5f / (24.0f * CP);
    const int top = nz - 1;
    const real dz0 = dz[0];
    const real dtz0 = APF_DTZ(APF_I(0));
#if defined(MYNN_COLUMN_MASS)
    const real rhosfc = rho_raw[column];
#else
    const real rhosfc = 1.0f;
#endif
    const real hdz0 = 0.5f * dtz0;

    // delp
    real p_prev = p[0], dz_prev = dz0;
    real p_curr = p[1], dz_curr = dz[1];
    real p_int_prev = (p_curr * dz_prev + p_prev * dz_curr) / (dz_prev + dz_curr);
    delp[0] = psfc - p_int_prev;
    for (int k = 1; k < nz - 1; ++k) {
        const real p_next = p[k + 1], dz_next = dz[k + 1];
        const real p_int_next = (p_next * dz_curr + p_curr * dz_next) / (dz_curr + dz_next);
        delp[k] = p_int_prev - p_int_next;
        p_int_prev = p_int_next; p_curr = p_next; dz_curr = dz_next;
    }
    delp[top] = delp[top - 1];

    // Re-solve (thl, sqc, sqv) into global thl, sqc2, sqv2
    {
        const real kh1 = APF_K(dfh_raw, APF_I(1)), s1 = s_aw[1];
        const real inv0 = 1.0f / (1.0f + dtz0 * kh1 - hdz0 * s1);
        real sthl_c = s_awthl[1], sqc_c = s_awqc[1], sqv_c = s_awqv[1];
        real el_c = el[0], el_n = el[1];
        real qk0 = qke[0];
        real dh0 = fminf(fmaxf((qk0 * sqrtf(fmaxf(qk0, 0.0f))) * inv_24cp / fmaxf(0.5f * (el_c + el_n), 1.0f), 0.0f), 0.00002f);
        real cp_p = (-dtz0 * kh1 - hdz0 * s1) * inv0;
        real dp0 = (thl_in[0] + dtz0 * (rhosfc * flt) + (tcd[0] + dh0) * delt - dtz0 * sthl_c) * inv0;
        real dp1 = (sqc[0] + dtz0 * (rhosfc * flqc) + qcd[0] * delt - dtz0 * sqc_c) * inv0;
        real dp2 = (sqv[0] + dtz0 * (rhosfc * flqv) + qcd[0] * delt - dtz0 * sqv_c) * inv0;
        cpw[0] = cp_p; dpw[0] = dp0; a[0] = dp1; b[0] = dp2;
        real kh_c = kh1, s_c = s1; el_c = el_n;
        for (int k = 1; k < nz - 1; ++k) {
            const real dtzk = APF_DTZ(APF_I(k)), hdz = 0.5f * dtzk;
            const real kh_n = APF_K(dfh_raw, APF_I(k + 1)), s_n = s_aw[k + 1];
            const real ak = -dtzk * kh_c + hdz * s_c;
            const real bk = 1.0f + dtzk * (kh_c + kh_n) + hdz * (s_c - s_n);
            const real ck = -dtzk * kh_n - hdz * s_n;
            const real invk = 1.0f / (bk - ak * cp_p);
            const real sthl_n = s_awthl[k + 1], sqc_n = s_awqc[k + 1], sqv_n = s_awqv[k + 1];
            el_n = el[k + 1];
            const real qkk = qke[k];
            const real dhk = fminf(fmaxf((qkk * sqrtf(fmaxf(qkk, 0.0f))) * inv_24cp / fmaxf(0.5f * (el_c + el_n), 1.0f), 0.0f), 0.00002f);
            cp_p = ck * invk;
            dp0 = (thl_in[k] + (tcd[k] + dhk) * delt + dtzk * (sthl_c - sthl_n) - ak * dp0) * invk;
            dp1 = (sqc[k] + qcd[k] * delt + dtzk * (sqc_c - sqc_n) - ak * dp1) * invk;
            dp2 = (sqv[k] + qcd[k] * delt + dtzk * (sqv_c - sqv_n) - ak * dp2) * invk;
            cpw[k] = cp_p; dpw[k] = dp0; a[k] = dp1; b[k] = dp2;
            kh_c = kh_n; s_c = s_n; sthl_c = sthl_n; sqc_c = sqc_n; sqv_c = sqv_n; el_c = el_n;
        }
        real tx = thl_in[top], cx = sqc[top], vx = sqv[top];
        thl[top] = tx; sqc2[top] = cx; sqv2[top] = vx;
        for (int k = nz - 2; k >= 0; --k) {
            const real cpk = cpw[k];
            tx = dpw[k] - cpk * tx; cx = a[k] - cpk * cx; vx = b[k] - cpk * vx;
            thl[k] = tx; sqc2[k] = cx; sqv2[k] = vx;
        }
    }
    // Re-solve sqi into sqi2
    {
        const real kh1 = APF_K(dfh_raw, APF_I(1));
        const real inv0 = 1.0f / (1.0f + dtz0 * kh1);
        real cp_p = (-dtz0 * kh1) * inv0, dp0 = sqi[0] * inv0;
        cpw[0] = cp_p; dpw[0] = dp0;
        real kh_c = kh1;
        for (int k = 1; k < nz - 1; ++k) {
            const real dtzk = APF_DTZ(APF_I(k)), kh_n = APF_K(dfh_raw, APF_I(k + 1));
            const real ak = -dtzk * kh_c, bk = 1.0f + dtzk * (kh_c + kh_n), ck = -dtzk * kh_n;
            const real invk = 1.0f / (bk - ak * cp_p);
            cp_p = ck * invk;
            dp0 = (sqi[k] - ak * dp0) * invk;
            cpw[k] = cp_p; dpw[k] = dp0; kh_c = kh_n;
        }
        real ix = sqi[top]; sqi2[top] = ix;
        for (int k = nz - 2; k >= 0; --k) {
            ix = dpw[k] - cpw[k] * ix; sqi2[k] = ix;
        }
    }
    for (int k = 0; k < nz; ++k) {
        sqs2[k] = 0.0f;
        dqv[k] = (sqv2[k] - sqv[k]) * inv_delt;
        dqc[k] = (sqc2[k] - sqc[k]) * inv_delt;
        dqi[k] = (sqi2[k] - sqi[k]) * inv_delt;
#if defined(MYNN_FILL_HEAT_ONCE)
        // MY3 (NCAR/MYNN-EDMF e4476911): theta before the repair, which adds its fill's heat once.
        const real inv_ex = 1.0f / exner[k];
        dth[k] = (thl[k] + (xlvcp * inv_ex) * sqc2[k] + (xlscp * inv_ex) * sqi2[k] - th[k]) * inv_delt;
#else
        dth[k] = 0.0f;
#endif
    }
    // Reuse a as scratch dqs in moisture_check (dqs is discarded by runtime)
    for (int k = 0; k < nz; ++k) a[k] = 0.0f;
    mynn_moisture_check_column(delt, delp, exner, sqv2, sqc2, sqi2, sqs2, thl, dqv, dqc, dqi, a, dth, nz);
    for (int k = 0; k < nz; ++k) {
        const real denom = 1.0f - sqv2[k];
#if defined(MYNN_COLUMN_MASS)
        const real dry = 1.0f / (1.0f - sqv[k]);
        dqv[k] = ((sqv2[k] - sqv[k]) * inv_delt) * dry;
        dqc[k] = ((sqc2[k] - sqc[k]) * inv_delt) * dry;
        dqi[k] = ((sqi2[k] - sqi[k]) * inv_delt) * dry;
        (void)denom;
#else
        if (denom == 0.0f) {
            dqv[k] = 0.0f; dqc[k] = 0.0f; dqi[k] = 0.0f;
        } else {
            const real inv_den = 1.0f / denom;
            dqv[k] = (sqv2[k] * inv_den - qv[k]) * inv_delt;
            dqc[k] = (sqc2[k] * inv_den - qc_original[k]) * inv_delt;
            dqi[k] = (sqi2[k] * inv_den - qi_original[k]) * inv_delt;
        }
#endif
#if !defined(MYNN_FILL_HEAT_ONCE)
        const real inv_ex = 1.0f / exner[k];
        dth[k] = (thl[k] + (xlvcp * inv_ex) * sqc2[k] + (xlscp * inv_ex) * sqi2[k] - th[k]) * inv_delt;
#endif
    }
}
#undef APF_I

// mynn_tendencies_columns and mynn_driver_diss_heat_columns in one launch, for the driver whose subsidence,
// detrainment, downdraft, snow and ozone rows are zero: those rows are not read.
extern "C" __global__
__launch_bounds__(128, 4)
void mynn_gsd41_tendencies_fast(
    const real* __restrict__ dz_raw, const real* __restrict__ rho_raw,
    const real* __restrict__ u_raw, const real* __restrict__ v_raw,
    const real* __restrict__ th_raw, const real* __restrict__ qv_raw,
    const real* __restrict__ p_raw, const real* __restrict__ exner_raw,
    const real* __restrict__ thl_in_raw,
    const real* __restrict__ sqv_raw, const real* __restrict__ sqc_raw,
    const real* __restrict__ sqi_raw,
    const real* __restrict__ qc_orig_raw, const real* __restrict__ qi_orig_raw,
    const real* __restrict__ tcd_raw, const real* __restrict__ qcd_raw,
    const real* __restrict__ dfm_raw, const real* __restrict__ dfh_raw,
    const real* __restrict__ el_raw, const real* __restrict__ qke_raw,
    const real* __restrict__ s_aw_raw, const real* __restrict__ s_awthl_raw,
    const real* __restrict__ s_awqv_raw, const real* __restrict__ s_awqc_raw,
    const real* __restrict__ s_awu_raw, const real* __restrict__ s_awv_raw,
    const real* __restrict__ delt_col, const real* __restrict__ psfc_col,
    const real* __restrict__ ust_col, const real* __restrict__ wspd_col,
    const real* __restrict__ flt_col, const real* __restrict__ flqv_col,
    const real* __restrict__ flqc_col,
    real* __restrict__ du_raw, real* __restrict__ dv_raw,
    real* __restrict__ dth_raw, real* __restrict__ dqv_raw,
    real* __restrict__ dqc_raw, real* __restrict__ dqi_raw,
    real* __restrict__ delp_raw, real* __restrict__ cpw_raw,
    real* __restrict__ dpw_raw, real* __restrict__ a_raw, real* __restrict__ b_raw,
    real* __restrict__ thl_raw, real* __restrict__ sqv2_raw,
    real* __restrict__ sqc2_raw, real* __restrict__ sqi2_raw, real* __restrict__ sqs2_raw,
    real onoff, int nz, int ncol, int old_cloud_tendencies,
    int src_pitch, int dst_pitch, int col_base)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= ncol) return;
    const size_t ld = (size_t)ncol;
    const size_t sld = (size_t)src_pitch;
    const size_t dld = (size_t)dst_pitch;
    const size_t scol = (size_t)(col_base + column);
    const size_t dcol = (dst_pitch == ncol) ? (size_t)column : scol;
    const int nzm1 = nz - 1;

    const real delt = delt_col[column];
    const real inv_delt = 1.0f / delt;
    const real ust = ust_col[column];
    const real wspd = wspd_col[column];
    const real flt = flt_col[column];
    const real flqv = flqv_col[column];
    const real flqc = flqc_col[column];
    const real xlvcp = XLV / CP;
    const real xlscp = (XLV + 3.50e5f) / CP;
    const real inv_24cp = 0.5f / (24.0f * CP);

    const size_t top_i = (size_t)nzm1 * ld + (size_t)column;
    const real dtz0 = APF_DTZ((size_t)column);
#if defined(MYNN_COLUMN_MASS)
    const real rhosfc = rho_raw[column];
    // MY2: the moved mass over the starting state's dry mass (the fork's cloud form keeps its own arithmetic).
    const bool mass = !old_cloud_tendencies;
#else
    const real rhosfc = 1.0f;
    const bool mass = false;
#endif
    const real hdz0 = 0.5f * dtz0;
    const real ust2_wspd = rhosfc * (ust * ust) / wspd;
    const size_t top_idx = (size_t)nzm1 * ld + (size_t)column;
    const size_t top_sidx = (size_t)nzm1 * sld + scol;
    const size_t top_didx = (size_t)nzm1 * dld + dcol;

    // --- Momentum (u, v) ---
    {
        const size_t idx1 = ld + (size_t)column;
        const real km1 = APF_K(dfm_raw, idx1);
        const real saw1 = s_aw_raw[idx1] * onoff;
        const real inv0 = 1.0f / (1.0f + dtz0 * (km1 + ust2_wspd) - hdz0 * saw1);
        real su_c = s_awu_raw[idx1] * onoff;
        real sv_c = s_awv_raw[idx1] * onoff;
        real cp_p = (-dtz0 * km1 - hdz0 * saw1) * inv0;
        real dp0 = (u_raw[column] - dtz0 * su_c) * inv0;
        real dp1 = (v_raw[column] - dtz0 * sv_c) * inv0;
        cpw_raw[column] = cp_p; dpw_raw[column] = dp0; a_raw[column] = dp1;
        real km_c = km1, s_c = saw1;
        for (int k = 1; k < nzm1; ++k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const size_t idxn = idx + ld;
            const real dtzk = APF_DTZ(idx);
            const real hdz = 0.5f * dtzk;
            const real km_n = APF_K(dfm_raw, idxn);
            const real s_n = s_aw_raw[idxn] * onoff;
            const real ak = -dtzk * km_c + hdz * s_c;
            const real bk = 1.0f + dtzk * (km_c + km_n) + hdz * (s_c - s_n);
            const real ck = -dtzk * km_n - hdz * s_n;
            const real invk = 1.0f / (bk - ak * cp_p);
            const real su_n = s_awu_raw[idxn] * onoff;
            const real sv_n = s_awv_raw[idxn] * onoff;
            cp_p = ck * invk;
            dp0 = (u_raw[idx] + dtzk * (su_c - su_n) - ak * dp0) * invk;
            dp1 = (v_raw[idx] + dtzk * (sv_c - sv_n) - ak * dp1) * invk;
            cpw_raw[idx] = cp_p; dpw_raw[idx] = dp0; a_raw[idx] = dp1;
            km_c = km_n; s_c = s_n; su_c = su_n; sv_c = sv_n;
        }
        real ux = u_raw[top_idx], vx = v_raw[top_idx];
        du_raw[top_didx] = 0.0f;
        dv_raw[top_didx] = 0.0f;
        for (int k = nzm1 - 1; k >= 0; --k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const size_t didx = (size_t)k * dld + dcol;
            const real cpk = cpw_raw[idx];
            ux = dpw_raw[idx] - cpk * ux;
            vx = a_raw[idx] - cpk * vx;
            du_raw[didx] = (ux - u_raw[idx]) * inv_delt;
            dv_raw[didx] = (vx - v_raw[idx]) * inv_delt;
        }
    }

    // --- Heat and moisture (thl, sqc, sqv), with the dissipative heating ---
    bool need_repair = false;
    real inv_den_top = 1.0f;
    real dth_part_top = 0.0f;
    {
        const size_t idx1 = ld + (size_t)column;
        const real kh1 = APF_K(dfh_raw, idx1);
        const real s1v = s_aw_raw[idx1];
        const real inv0 = 1.0f / (1.0f + dtz0 * kh1 - hdz0 * s1v);
        real sthl_c = s_awthl_raw[idx1];
        real sqc_c = s_awqc_raw[idx1];
        real sqv_c = s_awqv_raw[idx1];
        real el_c = el_raw[column], el_n = el_raw[idx1];
        const real qk0 = qke_raw[column];
        const real dh0 = fminf(fmaxf((qk0 * sqrtf(fmaxf(qk0, 0.0f))) * inv_24cp / fmaxf(0.5f * (el_c + el_n), 1.0f), 0.0f), 0.00002f);
        real cp_p = (-dtz0 * kh1 - hdz0 * s1v) * inv0;
        real dp0 = (thl_in_raw[column] + dtz0 * (rhosfc * flt) + (tcd_raw[column] + dh0) * delt - dtz0 * sthl_c) * inv0;
        real dp1 = (sqc_raw[column] + dtz0 * (rhosfc * flqc) + qcd_raw[column] * delt - dtz0 * sqc_c) * inv0;
        real dp2 = (sqv_raw[column] + dtz0 * (rhosfc * flqv) + qcd_raw[column] * delt - dtz0 * sqv_c) * inv0;
        cpw_raw[column] = cp_p; dpw_raw[column] = dp0; a_raw[column] = dp1; b_raw[column] = dp2;
        real kh_c = kh1, s_c = s1v;
        el_c = el_n;
        for (int k = 1; k < nzm1; ++k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const size_t idxn = idx + ld;
            const real dtzk = APF_DTZ(idx);
            const real hdz = 0.5f * dtzk;
            const real kh_n = APF_K(dfh_raw, idxn);
            const real s_n = s_aw_raw[idxn];
            const real ak = -dtzk * kh_c + hdz * s_c;
            const real bk = 1.0f + dtzk * (kh_c + kh_n) + hdz * (s_c - s_n);
            const real ck = -dtzk * kh_n - hdz * s_n;
            const real invk = 1.0f / (bk - ak * cp_p);
            const real sthl_n = s_awthl_raw[idxn];
            const real sqc_n = s_awqc_raw[idxn];
            const real sqv_n = s_awqv_raw[idxn];
            el_n = el_raw[idxn];
            const real qkk = qke_raw[idx];
            const real dhk = fminf(fmaxf((qkk * sqrtf(fmaxf(qkk, 0.0f))) * inv_24cp / fmaxf(0.5f * (el_c + el_n), 1.0f), 0.0f), 0.00002f);
            const real qcdk = qcd_raw[idx] * delt;
            cp_p = ck * invk;
            dp0 = (thl_in_raw[idx] + (tcd_raw[idx] + dhk) * delt + dtzk * (sthl_c - sthl_n) - ak * dp0) * invk;
            dp1 = (sqc_raw[idx] + qcdk + dtzk * (sqc_c - sqc_n) - ak * dp1) * invk;
            dp2 = (sqv_raw[idx] + qcdk + dtzk * (sqv_c - sqv_n) - ak * dp2) * invk;
            cpw_raw[idx] = cp_p; dpw_raw[idx] = dp0; a_raw[idx] = dp1; b_raw[idx] = dp2;
            kh_c = kh_n; s_c = s_n; sthl_c = sthl_n; sqc_c = sqc_n; sqv_c = sqv_n; el_c = el_n;
        }
        // Top level k = nz - 1
        real tx = thl_in_raw[top_idx], cx = sqc_raw[top_idx], vx = sqv_raw[top_idx];
        if (!old_cloud_tendencies && (vx < 1.0e-20f || cx < 0.0f)) need_repair = true;
        {
            const real denom = 1.0f - vx;
            if (mass) {
                // The top row is not solved: what it holds is what it held.
                inv_den_top = 1.0f / (1.0f - sqv_raw[top_idx]);
                dqv_raw[top_didx] = ((vx - sqv_raw[top_idx]) * inv_delt) * inv_den_top;
                dqc_raw[top_didx] = ((cx - sqc_raw[top_idx]) * inv_delt) * inv_den_top;
            } else if (denom == 0.0f) {
                inv_den_top = 0.0f;
                dqv_raw[top_didx] = 0.0f; dqc_raw[top_didx] = 0.0f;
            } else {
                inv_den_top = 1.0f / denom;
                dqv_raw[top_didx] = (vx * inv_den_top - qv_raw[top_sidx]) * inv_delt;
                const real qco = qc_orig_raw[top_sidx];
                real dqc_v = (cx * inv_den_top - qco) * inv_delt;
                if (old_cloud_tendencies && (dqc_v * delt + qco < 0.0f)) dqc_v = -qco * inv_delt;
                dqc_raw[top_didx] = dqc_v;
            }
            const real inv_ex = 1.0f / exner_raw[top_idx];
            dth_part_top = tx + (xlvcp * inv_ex) * (old_cloud_tendencies ? sqc_raw[top_idx] : cx) - th_raw[top_idx];
        }
        // Back substitution; a_raw and b_raw now hold the theta sum and the dry-air factor the ice row finishes with.
        for (int k = nzm1 - 1; k >= 0; --k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const size_t sidx = (size_t)k * sld + scol;
            const size_t didx = (size_t)k * dld + dcol;
            const real cpk = cpw_raw[idx];
            tx = dpw_raw[idx] - cpk * tx;
            cx = a_raw[idx] - cpk * cx;
            vx = b_raw[idx] - cpk * vx;
            if (!old_cloud_tendencies && (vx < 1.0e-20f || cx < 0.0f)) need_repair = true;
            const real denom = 1.0f - vx;
            real inv_den = 0.0f;
            if (mass) {
                inv_den = 1.0f / (1.0f - sqv_raw[idx]);
                dqv_raw[didx] = ((vx - sqv_raw[idx]) * inv_delt) * inv_den;
                dqc_raw[didx] = ((cx - sqc_raw[idx]) * inv_delt) * inv_den;
            } else if (denom == 0.0f) {
                dqv_raw[didx] = 0.0f; dqc_raw[didx] = 0.0f;
            } else {
                inv_den = 1.0f / denom;
                dqv_raw[didx] = (vx * inv_den - qv_raw[sidx]) * inv_delt;
                const real qco = qc_orig_raw[sidx];
                real dqc_v = (cx * inv_den - qco) * inv_delt;
                if (old_cloud_tendencies && (dqc_v * delt + qco < 0.0f)) dqc_v = -qco * inv_delt;
                dqc_raw[didx] = dqc_v;
            }
            const real inv_ex = 1.0f / exner_raw[idx];
            const real c_use = old_cloud_tendencies ? sqc_raw[idx] : cx;
            a_raw[idx] = tx + (xlvcp * inv_ex) * c_use - th_raw[idx];
            b_raw[idx] = inv_den;
        }
    }

    // --- Cloud ice (sqi) ---
    {
        const real kh1 = APF_K(dfh_raw, ld + (size_t)column);
        const real inv0 = 1.0f / (1.0f + dtz0 * kh1);
        real cp_p = (-dtz0 * kh1) * inv0;
        real dp0 = sqi_raw[column] * inv0;
        cpw_raw[column] = cp_p; dpw_raw[column] = dp0;
        real kh_c = kh1;
        for (int k = 1; k < nzm1; ++k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const real dtzk = APF_DTZ(idx);
            const real kh_n = APF_K(dfh_raw, idx + ld);
            const real ak = -dtzk * kh_c;
            const real bk = 1.0f + dtzk * (kh_c + kh_n);
            const real ck = -dtzk * kh_n;
            const real invk = 1.0f / (bk - ak * cp_p);
            cp_p = ck * invk;
            dp0 = (sqi_raw[idx] - ak * dp0) * invk;
            cpw_raw[idx] = cp_p; dpw_raw[idx] = dp0;
            kh_c = kh_n;
        }
        real ix = sqi_raw[top_idx];
        if (!old_cloud_tendencies && ix < 0.0f) need_repair = true;
        {
            if (mass) {
                dqi_raw[top_didx] = ((ix - sqi_raw[top_idx]) * inv_delt) * inv_den_top;
            } else if (inv_den_top == 0.0f) {
                dqi_raw[top_didx] = 0.0f;
            } else {
                const real qio = qi_orig_raw[top_sidx];
                real dqi_v = (ix * inv_den_top - qio) * inv_delt;
                if (old_cloud_tendencies && (dqi_v * delt + qio < 0.0f)) dqi_v = -qio * inv_delt;
                dqi_raw[top_didx] = dqi_v;
            }
            const real inv_ex = 1.0f / exner_raw[top_idx];
            dth_raw[top_didx] = (dth_part_top + (xlscp * inv_ex) * (old_cloud_tendencies ? sqi_raw[top_idx] : ix)) * inv_delt;
        }
        for (int k = nzm1 - 1; k >= 0; --k) {
            const size_t idx = (size_t)k * ld + (size_t)column;
            const size_t sidx = (size_t)k * sld + scol;
            const size_t didx = (size_t)k * dld + dcol;
            ix = dpw_raw[idx] - cpw_raw[idx] * ix;
            if (!old_cloud_tendencies && ix < 0.0f) need_repair = true;
            const real inv_den = b_raw[idx];
            if (mass) {
                dqi_raw[didx] = ((ix - sqi_raw[idx]) * inv_delt) * inv_den;
            } else if (inv_den == 0.0f) {
                dqi_raw[didx] = 0.0f;
            } else {
                const real qio = qi_orig_raw[sidx];
                real dqi_v = (ix * inv_den - qio) * inv_delt;
                if (old_cloud_tendencies && (dqi_v * delt + qio < 0.0f)) dqi_v = -qio * inv_delt;
                dqi_raw[didx] = dqi_v;
            }
            const real inv_ex = 1.0f / exner_raw[idx];
            const real i_use = old_cloud_tendencies ? sqi_raw[idx] : ix;
            dth_raw[didx] = (a_raw[idx] + (xlscp * inv_ex) * i_use) * inv_delt;
        }
    }

    if (!old_cloud_tendencies && need_repair) {
        mynn_gsd41_tendencies_repair_fallback(
            column, nz, ncol, src_pitch, dst_pitch, col_base, delt, psfc_col[column], flt, flqv, flqc,
            dz_raw, rho_raw, p_raw, exner_raw, th_raw, qv_raw, qc_orig_raw, qi_orig_raw,
            thl_in_raw, sqv_raw, sqc_raw, sqi_raw, tcd_raw, qcd_raw, dfh_raw,
            el_raw, qke_raw, s_aw_raw, s_awthl_raw, s_awqv_raw, s_awqc_raw,
            dth_raw, dqv_raw, dqc_raw, dqi_raw,
            delp_raw, cpw_raw, dpw_raw, a_raw, b_raw, thl_raw, sqv2_raw, sqc2_raw, sqi2_raw, sqs2_raw);
    }
}
#undef APF_DTZ
#undef APF_K

// mynn_driver_exchange_columns and mynn_gsd41_cloud_decay, written where the state holds them: out_pitch
// columns a level, this chunk starting at col_base.
extern "C" __global__
void mynn_gsd41_post_fused(
    const real* __restrict__ dz, const real* __restrict__ dfm,
    const real* __restrict__ dfh,
    const real* __restrict__ cldfra_new, const real* __restrict__ qc_bl_new,
    const real* __restrict__ u, const real* __restrict__ v,
    const real* __restrict__ dx, const real* __restrict__ delt,
    real* __restrict__ exch_m, real* __restrict__ exch_h,
    real* __restrict__ cldfra_io, real* __restrict__ qc_bl_out,
    int nz, int ncol, int out_pitch, int col_base)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = ncol * nz;
    if (index >= count) return;
    const int k = index / ncol;
    const int column = index - k * ncol;
    const size_t oidx = (size_t)k * (size_t)out_pitch + (size_t)(col_base + column);

    if (k == 0) {
        exch_m[oidx] = 0.0f;
        exch_h[oidx] = 0.0f;
    } else {
        const real dzk = 0.5f * (dz[index] + dz[index - ncol]);
        exch_m[oidx] = dfm[index] * dzk;
        exch_h[oidx] = dfh[index] * dzk;
    }

    real cf = cldfra_new[index];
    real qcb = qc_bl_new[index];
    const real old = cldfra_io[oidx];
    if (cf < old) {
        const real uk = u[index], vk = v[index];
        const real speed = sqrtf(uk * uk + vk * vk);
        const real ts_decay = fminf(1800.0f, (3.0f * dx[column]) / fmaxf(speed, 1.0f));
        cf = fmaxf(cf, old - (0.25f * delt[column]) / ts_decay);
        if (cf < 0.005f) {
            cf = 0.0f;
            qcb = 0.0f;
        }
    }
    if (qcb < 1.0e-8f && cf > 0.005f) qcb = 1.0e-8f;
    cldfra_io[oidx] = cf;
    qc_bl_out[oidx] = qcb;
}
#endif
"""


def enabled() -> bool:
    """Whether gsd_41 kernels take their WOOF-ArWen+ form: the part is on and the fast form of the unit is loaded."""
    if not arwen_plus.on(PART):
        return False
    from woof.core import regional_speed
    if regional_speed.fast_libm_enabled():
        return True
    regional_speed.note_slow_path(PART, f"{regional_speed.FAST_LIBM_ENV} is off")
    return False


_ANCHORS = (
    ("turbulence", "    int k = idx / ld;\n    if (k == 0) return;\n"),
    ("predict", "    real step = delt[column];\n\n#if defined(MYNN_FAST_MATH) && !defined(MYNN_GSD41)"),
    ("condensation", "    // Five column work vectors: q1, rh, a, b, cld.\n"),
    ("tendencies", "    // ---- module_bl_mynn.F:4136-4163 diffusion \"constants\" ----------------"),
    ("plumes", "#if defined(MYNN_FAST_MATH) && !defined(MYNN_EXPORT_PLUME_EDGE) && !defined(MYNN_GSD41)"),
)

_TURBULENCE_TOP = """    int k = idx / ld;
    if (k == 0) {
#if defined(ARWEN_PLUS_MYNN) && defined(MYNN_FAST_MATH) && defined(MYNN_GSD41)
        dfm[idx] = 0.0f; dfh[idx] = 0.0f; dfq[idx] = 0.0f;
        pdk[idx] = 0.0f; pdt[idx] = 0.0f; pdq[idx] = 0.0f;
        pdc[idx] = 0.0f; tcd[idx] = 0.0f; qcd[idx] = 0.0f;
#endif
        return;
    }
"""


def fast_source(source: str) -> str:
    """``source`` (the fast form of ``mynn_pbl.cu``) with this module's kernels behind ``ARWEN_PLUS_MYNN``.

    Every place is found by its own line, once; a line that moved or was rewritten is a refusal to compile, not a
    kernel without its fast body.
    """
    places = dict(_ANCHORS)
    for name, anchor in _ANCHORS:
        if source.count(anchor) != 1:
            raise RuntimeError(f"WOOF-ArWen+ MYNN: the {name} line of kernels/mynn_pbl.cu was found "
                               f"{source.count(anchor)} times, not once; its fused form must be re-fitted")
    source = source.replace(places["turbulence"], _TURBULENCE_TOP, 1)
    source = source.replace(
        places["predict"], "    real step = delt[column];\n" + _PREDICT
        + "\n#if defined(MYNN_FAST_MATH) && !defined(MYNN_GSD41)", 1)
    for name, body in (("condensation", _CONDENSATION), ("tendencies", _TENDENCIES), ("plumes", _PLUMES)):
        source = source.replace(places[name], body + "\n" + places[name], 1)
    for kernel in ("mynn_tendencies_columns(", "mynn_dmp_mf_columns("):
        line = 'extern "C" __global__\nvoid ' + kernel
        if source.count(line) != 1:
            raise RuntimeError(f"WOOF-ArWen+ MYNN: {kernel[:-1]} was found {source.count(line)} times, not once")
        source = source.replace(line, 'extern "C" __global__\n#if defined(ARWEN_PLUS_MYNN)\n'
                                      '__launch_bounds__(128, 4)\n#endif\nvoid ' + kernel, 1)
    # The vapour floor is a binary64 literal in the ordinary text; one unit's arithmetic stays binary32.
    source = re.sub(r"(?<![\w.])1\.0e-20(?![fF\w])", "1.0e-20f", source)
    return source + "\n" + _FUSED + "\n"


# ---------------------------------------------------------------------------
# The fused column driver.
# ---------------------------------------------------------------------------

#: Species and cloud rows read where the state holds them (the fused units take a pitch and an offset), and
#: the three variances a warm call never reads.
_READ_IN_PLACE = ("qv", "qc", "qi", "qs", "qc_bl", "cldfra_bl")
_NOT_READ = ("tsq", "qsq", "cov")

#: Options with one admitted value here; any other value takes the ordinary driver.
_OPTIONS = {
    "bl_mynn_version": "gsd_41", "closure": 2.6, "bl_mynn_cloudpdf": 2, "bl_mynn_cloudmix": 1,
    "bl_mynn_mixqt": 0, "bl_mynn_edmf": 1, "bl_mynn_edmf_tke": 0, "bl_mynn_mixscalars": 0,
    "bl_mynn_output": 0, "bl_mynn_tkeadvect": False, "icloud_bl": 1, "tke_budget": 0, "mynn_fixes_v61": False,
}
_DEFAULTS = {"bl_mynn_version": "wrf_461", "closure": 2.6, "bl_mynn_cloudpdf": 2, "bl_mynn_cloudmix": 1,
             "bl_mynn_mixqt": 0, "bl_mynn_edmf": 1, "bl_mynn_edmf_tke": 0, "bl_mynn_mixscalars": 0,
             "bl_mynn_output": 0, "bl_mynn_tkeadvect": False, "icloud_bl": 1, "tke_budget": 0,
             "mynn_fixes_v61": False}


def applies(options, source, *, initflag: int, stochastic: bool) -> bool:
    """Whether the fused driver takes this call: a warm gsd_41 call with the HRRR recipes' options."""
    if not enabled():
        return False
    from woof.core.regional_speed import note_slow_path
    if initflag:
        note_slow_path(PART, "the first call only, which starts the turbulence fields")
        return False
    if stochastic:
        note_slow_path(PART, "stochastic perturbations are on")
        return False
    other = [f"{name} = {options.get(name)!r}" for name, value in _OPTIONS.items()
             if options.get(name, _DEFAULTS[name]) != value]
    if other:
        note_slow_path(PART, "its kernels hold the HRRR recipes' options, and this run has " + ", ".join(other))
        return False
    bad = [name for name, a in source.items()
           if not (isinstance(a, cp.ndarray) and a.dtype == np.float32 and a.flags.c_contiguous)]
    if bad:
        note_slow_path(PART, "these fields are not contiguous binary32 arrays: " + ", ".join(bad))
        return False
    return True


def columns(lo: int, hi: int, *, work, source, flat_columns, out_state, flat_tendencies, fields, dx, delt,
            options, scalars=None) -> None:
    """One chunk of columns, ``lo`` to ``hi``, of :func:`woof.core.mynn_pbl_runtime.mynn_pbl_step`.

    ``scalars`` is ``(qn_source, qn_out, species, scalar_work)`` when the wrapper also diffuses the aerosol-aware
    scheme's number concentrations (WRF's diff4d, after MYNN), else None.
    """
    from woof.core.mynn471_gpu import copy_many
    from woof.core.mynn_pbl_runtime import (
        MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D, _TENDENCY_OUT)
    from woof.core.mynn_pbl_scratch import MYNN_PBL_STAGE_LAYERS, SLOT_STAGE_LAYER

    nz, ncol = source["dz"].shape
    n = hi - lo
    whole = n == ncol
    stage = work.group(SLOT_STAGE_LAYER, MYNN_PBL_STAGE_LAYERS, (n, nz))
    if whole:
        read = {name: array.T for name, array in source.items()}
    else:
        staged = [name for name in source if name not in _READ_IN_PLACE + _NOT_READ]
        copy_many([(stage[name].T, source[name][:, lo:hi]) for name in staged])
        read = {name: stage[name] for name in staged}
    out = _driver(read, {name: source[name] for name in _READ_IN_PLACE},
                  {name: array[lo:hi] for name, array in flat_columns.items()},
                  out_state, flat_tendencies, stage, work, lo, ncol, whole, dx=dx, delt=delt, options=options)

    copies = []

    def put(target, value):
        if value.data.ptr != target.data.ptr or value.strides != target.strides:
            copies.append((target, value))

    for name, target in out_state.items():
        if name in out:
            put(target[:, lo:hi], out[name].T)
    for name in ("pblh", "rmol", "kpbl", *MYNN_PBL_DIAGNOSTICS_2D, *MYNN_PBL_DIAGNOSTICS_INT_2D):
        put(fields[name].reshape(ncol)[lo:hi], out[name])
    for solver_name, tendency_name in _TENDENCY_OUT:
        if solver_name in out:
            put(flat_tendencies[tendency_name][:, lo:hi], out[solver_name].T)
    copy_many(copies)
    if scalars is not None:
        from woof.core.mynn_scalar_mix_gpu import scalar_pblmix_columns_cuda
        qn_source, qn_out, species, scalar_work = scalars
        exch_h = cp.asfortranarray(out_state["exch_h"][:, lo:hi].T)
        for solver_name, _, out_name in species:
            solved, rate = scalar_pblmix_columns_cuda(
                cp.asfortranarray(qn_source[solver_name][:, lo:hi].T), read["dz"], read["rho"], exch_h,
                np.float32(delt),
                scratch=scalar_work[:n * (5 * nz + 1)].reshape((n, 5 * nz + 1), order="F"))
            qn_out[out_name].reshape(nz, ncol)[:, lo:hi] = rate.T
            del solved, rate


def _driver(read, species, surface_in, out_state, tendencies, stage, work, lo, pitch, whole, *, dx, delt, options):
    """The warm gsd_41 step of ``mynn_bl_driver_cuda`` in eleven launches.

    ``read`` holds this chunk's columns; ``species`` the whole-domain arrays the fused units read in place.
    The rates and the closure's carried fields are written where the state holds them when the chunk is the
    whole domain; a chunk writes the fused units' outputs in place and returns the rest for the caller to copy.
    """
    from woof.core import mynn_pbl_gpu as g
    from woof.core.mynn_pbl_scratch import SLOT_STAGE_DX

    f32, i32 = np.float32, np.int32
    tpb = g._TPB
    options = dict(options)
    dz = read["dz"]
    ncol, nz = dz.shape
    stream = cp.cuda.get_current_stream()
    mass = {"mynn_column_mass": True} if options.get("mynn_column_mass", False) else {}
    # MY3: the fused tendency solve's repair heats its layer once.
    fill = {"mynn_fill_heat_once": True} if options.get("mynn_fill_heat_once", False) else {}
    unsquared = bool(options.get("bl_mynn_gsd41_unsquared_qtke", False))
    old_cloud = i32(options.get("bl_mynn_cloud_tendency_form", "wrf_461") == "gsd_41")

    def kernel(name, shape=(), **kw):
        return g.mynn_pbl_kernel(name, "gsd_41", shape, **kw)

    u, v, w, th, p = (read[name] for name in ("u", "v", "w", "th", "p"))
    exner, rho, tk, qke_in, el_in = (read[name] for name in ("exner", "rho", "tk", "qke", "el"))
    xland, ts, ps, ust, hfx, qfx, wspd, rmol_in = (
        surface_in[name] for name in ("xland", "ts", "ps", "ust", "hfx", "qfx", "wspd", "rmol"))
    dx_col = work.one(SLOT_STAGE_DX, (ncol,))
    if np.ndim(dx) == 0:
        dx_col.fill(f32(dx))
    else:
        dx_col[...] = dx.reshape(-1)[lo:lo + dx_col.size].reshape(dx_col.shape)
    delt_column = work.one(g.SLOT_DELT, (ncol,))
    delt_column.fill(f32(delt))
    zero = work.group(g.SLOT_ZERO_LAYER, ("zero", "snow"), (ncol, nz))["zero"]

    col_blocks = (ncol + tpb - 1) // tpb
    count = ncol * nz
    elem_blocks = (count + tpb - 1) // tpb
    columns_, elements, block = (col_blocks,), (elem_blocks,), (tpb,)

    prep = work.group(g.SLOT_PREP, ("qv1", "sqw", "thl", "thetav", "qke_seed"), (ncol, nz))
    sqw, thl, thetav = prep["sqw"], prep["thl"], prep["thetav"]
    zw = work.one(g.SLOT_ZW, (ncol, nz + 1))
    thvl = work.one(g.SLOT_GSD41_THVL, (ncol, nz))
    sqv, sqc, sqi, sqs = (stage[name] for name in ("sqv", "sqc", "sqi", "sqs"))
    kernel("mynn_gsd41_prep_fused")(columns_, block, (
        species["qv"], species["qc"], species["qi"], species["qs"], dz, exner, th, tk,
        species["qc_bl"], species["cldfra_bl"], ust,
        sqv, sqc, sqi, sqs, zw, sqw, thl, thetav, thvl, prep["qke_seed"],
        i32(1), i32(0), i32(nz), i32(ncol), i32(pitch), i32(lo)))

    pblh_group = work.group(g.SLOT_PBLH, ("zi", "psig_bl", "psig_shcu"), (ncol,))
    pblh, psig_bl, psig_shcu = (pblh_group[name] for name in ("zi", "psig_bl", "psig_shcu"))
    kpbl = work.index("mynn_pbl_pblh_index", (ncol,))
    kernel("mynn_pblh_scale_columns")(columns_, block, (
        thvl, qke_in, zw, dz, xland, dx_col, pblh, kpbl, psig_bl, psig_shcu, i32(nz), i32(ncol)))

    names = ("flt", "fltv", "flq", "flqv", "flqc", "th_sfc", "rmol", "zet", "pmz", "phh")
    sfc = work.group(g.SLOT_SURFACE, names, (ncol,))
    diag = work.group(g.SLOT_GSD41_DIAGNOSTICS, g.GSD41_DIAGNOSTICS, (ncol,))
    for name in ("kbot_shallow", "nupdraft"):
        diag[name] = diag[name].view(cp.int32)
    kernel("mynn_gsd41_surface_grims_fused")(columns_, block, (
        rho, exner, dz, species["qv"], th, ust, hfx, qfx, ts, rmol_in, pblh,
        *(sfc[name] for name in names), diag["wstar"], diag["delta"], i32(ncol), i32(lo)))

    cond = work.group(g.SLOT_CONDENSATION, ("qc_bl", "qi_bl", "cldfra", "vt", "vq", "sgm"), (ncol, nz))
    qi_bl = out_state["qi_bl"].T if whole else cond["qi_bl"]
    kernel("mynn_condensation_gsd41_columns")(columns_, block, (
        dz, zw, th, thl, sqw, p, exner, el_in, dx_col, pblh, hfx, zero,
        cond["qc_bl"], qi_bl, cond["cldfra"], cond["vt"], cond["vq"], cond["sgm"],
        work.one(g.SLOT_GSD41_CONDENSATION_WORK, (1,)), i32(nz), i32(ncol)))

    layers = work.group(g.SLOT_PLUME_LAYER, g.MYNN_DMP_MF_LAYER_OUTPUTS, (ncol, nz))
    faces = work.group(g.SLOT_PLUME_FACE, g.MYNN_DMP_MF_INTERFACE_OUTPUTS, (ncol, nz + 1))
    plume = work.group(g.SLOT_PLUME_COLUMN, ("maxwidth", "ztop", "maxmf"), (ncol,))
    ktop = work.index("mynn_pbl_plume_index", (ncol,))
    kernel("mynn_dmp_mf_columns", (nz, 1, ncol), **mass)(columns_, block, (
        dz, p, rho, u, v, w, th, thl, thetav, tk, sqw, sqv, sqc, exner,
        zero, cond["qc_bl"], cond["cldfra"], cond["vt"], cond["vq"],
        zw, sfc["flt"], sfc["fltv"], sfc["flq"], pblh, dx_col, xland, sfc["th_sfc"], psig_shcu,
        *(layers[name] for name in g.MYNN_DMP_MF_LAYER_OUTPUTS),
        *(faces[name] for name in g.MYNN_DMP_MF_INTERFACE_OUTPUTS),
        plume["maxwidth"], ktop, plume["ztop"], plume["maxmf"],
        work.one(g.SLOT_PLUME_WORK, (1,)), work.one(g.SLOT_PLUME_SCRATCH, (1,)), i32(nz), i32(ncol),
        cond["sgm"], diag["mf_at_base"], diag["kbot_shallow"], diag["nupdraft"]))
    vt, vq = layers["vt"], layers["vq"]

    level2 = work.group(g.SLOT_LEVEL2_FULL, g.MYNN_LEVEL2_OUTPUTS, (ncol, nz))
    sm = out_state["sm"].T if whole else level2["sm"]
    sh = out_state["sh"].T if whole else level2["sh"]
    level2 = {**level2, "sm": sm, "sh": sh}
    for name in ("dtl", "dqw", "dtv", "gm", "gh", "sm", "sh"):
        level2[name].data.memset_async(0, ncol * 4, stream)
    pairs = ncol * (nz - 1)
    above, below = (slice(None), slice(1, None)), (slice(None), slice(None, -1))
    kernel("mynn_level2_pairs")(((pairs + tpb - 1) // tpb,), block, (
        *(a[above].T for a in (dz, u, v, thl, thetav, sqw, sqc, vt, vq)),
        *(a[below].T for a in (dz, u, v, thl, thetav, sqw, sqc, vt, vq)),
        *(level2[name][above].T for name in ("dtl", "dqw", "dtv", "gm", "gh", "sm", "sh")), i32(pairs)))

    length = work.group(g.SLOT_MIXLENGTH, ("el", "qkw"), (ncol, nz))
    el = out_state["el"].T if whole else length["el"]
    length_work = work.group(g.SLOT_MIXLENGTH_WORK, ("w0", "w1", "w2", "w3", "w4"), (ncol, nz))
    kernel("mynn_mixlength_default_columns",
           mynn_boulac_down_sign=bool(options.get("mynn_boulac_down_sign", False)))(columns_, block, (
               dz, zw, u, v, qke_in, level2["dtv"], th, layers["edmf_w"], layers["edmf_a"],
               sfc["rmol"], sfc["fltv"], pblh, psig_bl, el, length["qkw"], *length_work.values(),
               i32(options["bl_mynn_mixlength"]), i32(nz), i32(ncol),
               sfc["flt"], sfc["flq"], vt, vq, i32(unsquared)))

    closure = work.group(g.SLOT_TURBULENCE, g._TURBULENCE_PRODUCTS, (ncol, nz))
    kernel("mynn_turbulence_default_interfaces")(elements, block, (
        dz, u, v, layers["cldfra_bl"], layers["edmf_w"], layers["edmf_a"], zero,
        el, length["qkw"], level2["dtl"], level2["dqw"], level2["gm"], level2["gh"], sm, sh,
        *(closure[name] for name in ("dfm", "dfh", "dfq", "pdk", "pdt", "pdq", "pdc", "tcd", "qcd")),
        i32(nz), i32(count)))

    predicted = work.group(g.SLOT_PREDICT, ("qke", "tsq", "qsq", "cov"), (ncol, nz))
    variances = {name: out_state[name].T if whole else predicted[name] for name in ("tsq", "qsq", "cov")}
    predict_work = work.group(g.SLOT_PREDICT_WORK, tuple(f"w{k}" for k in range(10)), (ncol, nz))
    kernel("mynn_predict_default_columns", **mass)(columns_, block, (
        dz, rho, closure["dfq"], closure["pdk"], closure["pdt"], closure["pdq"], closure["pdc"], el,
        faces["s_aw"], ust, sfc["pmz"], sfc["phh"], delt_column, qke_in, qke_in,
        predicted["qke"], variances["tsq"], variances["qsq"], variances["cov"],
        *predict_work.values(), i32(nz), i32(ncol)))

    solved = work.group(g.SLOT_TENDENCY, g._TENDENCIES_SOLVED, (ncol, nz))
    solve_work = work.group(g.SLOT_TENDENCY_WORK, g._TENDENCIES_LAYER_SCRATCH, (ncol, nz))
    kernel("mynn_gsd41_tendencies_fast", **mass, **fill)(columns_, block, (
        dz, rho, u, v, th, species["qv"], p, exner, thl, sqv, sqc, sqi, species["qc"], species["qi"],
        closure["tcd"], closure["qcd"], closure["dfm"], closure["dfh"], el, predicted["qke"],
        *(faces[name] for name in ("s_aw", "s_awthl", "s_awqv", "s_awqc", "s_awu", "s_awv")),
        delt_column, ps, ust, wspd, sfc["flt"], sfc["flqv"], sfc["flqc"],
        *(tendencies[name] for name in ("du", "dv", "dtheta", "dqv", "dqc", "dqi")),
        *(solve_work[name] for name in ("delp", "cpw", "dpw", "a", "b")), solved["thl"],
        *(solve_work[name] for name in ("sqv2", "sqc2", "sqi2", "sqs2")),
        f32(0.0 if options.get("bl_mynn_edmf_mom", 1) == 0 else 1.0), i32(nz), i32(ncol), old_cloud,
        i32(pitch), i32(pitch), i32(lo)))

    kernel("mynn_gsd41_post_fused")(elements, block, (
        dz, closure["dfm"], closure["dfh"], layers["cldfra_bl"], layers["qc_bl"], u, v, dx_col, delt_column,
        out_state["exch_m"], out_state["exch_h"], out_state["cldfra_bl"], out_state["qc_bl"],
        i32(nz), i32(ncol), i32(pitch), i32(lo)))

    # What the fused units did not write in place, under the ordinary driver's names.
    return {"qke": predicted["qke"], **variances, "el": el, "sh": sh, "sm": sm, "qi_bl": qi_bl,
            "pblh": pblh, "kpbl": kpbl, "rmol": sfc["rmol"], "maxwidth": plume["maxwidth"],
            "maxmf": plume["maxmf"], "ztop_plume": plume["ztop"], "ktop_plume": ktop, **diag}


# ---------------------------------------------------------------------------
# WRF's diff4d for the species the wrapper leaves to the post-PBL arm.
# ---------------------------------------------------------------------------

_SCALAR_MIX = r"""
extern "C" __global__ void arwen_plus_scalar_pblmix_fused(
    const float* const* __restrict__ qn_ptrs,   // [nspecies], each (nz, ncol) C-order
    float* const* __restrict__ out_ptrs,        // [nspecies], each (nz, ncol) C-order
    const float* __restrict__ dz,               // (nz, ncol)
    const float* __restrict__ rho,              // (nz, ncol)
    const float* __restrict__ exch_h,           // (nz, ncol)
    const float* __restrict__ c1h,              // (nz,)
    const float* __restrict__ c2h,              // (nz,)
    const float* __restrict__ total_mu,         // (ncol,)
    float* __restrict__ tri_a,                  // (nz, ncol) coalesced scratch
    float* __restrict__ tri_b,                  // (nz, ncol)
    float* __restrict__ tri_c,                  // (nz, ncol)
    float* __restrict__ rhs_buf,                // (nz, ncol)
    float dt,
    int nz,
    int ny,
    int nx,
    int nspecies,
    int mask_bdy)
{
    const int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int ncol = ny * nx;
    if (col >= ncol) return;

    const size_t stride = (size_t)ncol;
    const size_t base = (size_t)col;

    // Optional specified/nested 1-cell mass-grid perimeter mask (physics._specified_mass_mask)
    if (mask_bdy) {
        const int j = col / nx;
        const int i = col - j * nx;
        if (j == 0 || j == ny - 1 || i == 0 || i == nx - 1) {
            for (int s = 0; s < nspecies; ++s) {
                float* __restrict__ dst = out_ptrs[s];
                for (int k = 0; k < nz; ++k) {
                    dst[(size_t)k * stride + base] = 0.0f;
                }
            }
            return;
        }
    }

    // Build shared tridiagonal diagonals (a, b, c) in coalesced scratch
    // Exact WRF diff4d/diff/invert arithmetic (module_pbl_driver.F:2598-2844):
    float dz_prev = dz[base];
    float rho_prev = rho[base];
    float cddz_prev = 0.0f;
    for (int k = 0; k < nz - 1; ++k) {
        const size_t o_k = (size_t)k * stride + base;
        const size_t o_kp1 = o_k + stride;
        const float dz_next = dz[o_kp1];
        const float rho_next = rho[o_kp1];
        const float kh_next = exch_h[o_kp1];
        const float dz_sum = dz_prev + dz_next;
        const float rhoz = (rho_next * dz_prev + rho_prev * dz_next) / dz_sum;
        const float cddz_next = (2.0f * rhoz * kh_next) / dz_sum;

        const float fac = dt / (dz_prev * rho_prev);
        tri_a[o_k] = (-cddz_prev) * fac;
        tri_b[o_k] = 1.0f + (cddz_prev + cddz_next) * fac;
        tri_c[o_k] = (-cddz_next) * fac;

        dz_prev = dz_next;
        rho_prev = rho_next;
        cddz_prev = cddz_next;
    }
    const size_t o_top = (size_t)(nz - 1) * stride + base;
    tri_a[o_top] = 0.0f;
    tri_b[o_top] = 1.0f;
    tri_c[o_top] = 0.0f;

    // Factor once (top-down elimination)
    float b_next = 1.0f;
    float a_next = 0.0f;
    for (int k = nz - 2; k >= 0; --k) {
        const size_t o_k = (size_t)k * stride + base;
        const float inv_bp1 = 1.0f / b_next;
        const float m = tri_c[o_k] * inv_bp1;
        tri_c[o_k] = m;
        const float bk = tri_b[o_k] - m * a_next;
        tri_b[o_k] = bk;
        b_next = bk;
        a_next = tri_a[o_k];
    }
    // Precompute inv_b in tri_b and a_over_b in tri_a
    float inv_b_prev = 1.0f / tri_b[base];
    tri_b[base] = inv_b_prev;
    for (int k = 1; k < nz; ++k) {
        const size_t o_k = (size_t)k * stride + base;
        tri_a[o_k] = tri_a[o_k] * inv_b_prev;
        inv_b_prev = 1.0f / tri_b[o_k];
        tri_b[o_k] = inv_b_prev;
    }

    const float mu_c = total_mu[col];
    const float inv_dt = 1.0f / dt;

    // Every species against the one factored matrix
    for (int s = 0; s < nspecies; ++s) {
        const float* __restrict__ src = qn_ptrs[s];
        float* __restrict__ dst = out_ptrs[s];
        // Top-down RHS elimination directly from src into rhs_buf
        float rhs_next = src[o_top];
        rhs_buf[o_top] = rhs_next;
        for (int k = nz - 2; k >= 0; --k) {
            const size_t o_k = (size_t)k * stride + base;
            rhs_next = src[o_k] - tri_c[o_k] * rhs_next;
            rhs_buf[o_k] = rhs_next;
        }
        // Bottom-up RHS substitution + final scale & dry-mass coupling, one store
        float rhs_prev = rhs_buf[base];
        {
            const float solved = rhs_prev * tri_b[base];
            const float rate = (solved - src[base]) * inv_dt;
            dst[base] = (c1h[0] * mu_c + c2h[0]) * rate;
        }
        for (int k = 1; k < nz; ++k) {
            const size_t o_k = (size_t)k * stride + base;
            rhs_prev = rhs_buf[o_k] - tri_a[o_k] * rhs_prev;
            const float solved = rhs_prev * tri_b[o_k];
            const float rate = (solved - src[o_k]) * inv_dt;
            dst[o_k] = (c1h[k] * mu_c + c2h[k]) * rate;
        }
    }
}
"""

_SCALAR_MODULES: dict[int, object] = {}


def scalar_pblmix_rates(state, names, dz, rho, exch_h, dt, mask_bdy: bool):
    """``scalar_pblmix``'s coupled rates for every species of ``names`` from one factored solve.

    The same system as :func:`woof.core.mynn_scalar_mix_gpu.scalar_pblmix_columns_cuda` a species at a time,
    with the dry-mass coupling and the specified rim's zero in the same pass.  Returns ``{name: rate}``.
    """
    names = tuple(names)
    nz, ny, nx = exch_h.shape
    flat = lambda a: cp.ascontiguousarray(a, dtype=cp.float32)
    sources = [flat(getattr(state, name)) for name in names]
    rates = [state.scratch((nz, ny, nx), f"arwen_plus_pblmix_{name}") for name in names]
    work = [state.scratch((nz, ny, nx), f"arwen_plus_pblmix_{row}") for row in ("tria", "trib", "tric", "rhs")]
    device = int(cp.cuda.Device().id)
    module = _SCALAR_MODULES.get(device)
    if module is None:
        module = cp.RawModule(code=_SCALAR_MIX, options=("-std=c++17",))
        module.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.arwen_plus_mynn:scalar_pblmix", source=_SCALAR_MIX, options=("-std=c++17",),
                      module=module)
        _SCALAR_MODULES[device] = module
    pointers = [cp.asarray(np.array([a.data.ptr for a in arrays], dtype=np.uint64)) for arrays in (sources, rates)]
    ncol = ny * nx
    module.get_function("arwen_plus_scalar_pblmix_fused")(((ncol + 127) // 128,), (128,), (
        *pointers, flat(dz), flat(rho), flat(exch_h), flat(state.c1h), flat(state.c2h), flat(state.total_mu()),
        *work, np.float32(dt), np.int32(nz), np.int32(ny), np.int32(nx), np.int32(len(names)),
        np.int32(bool(mask_bdy))))
    return dict(zip(names, rates))
