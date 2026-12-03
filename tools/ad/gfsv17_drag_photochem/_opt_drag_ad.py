# SPDX-License-Identifier: Apache-2.0
"""Deterministic post-generation checkpointing and tape optimization for ugwpv1_gsldrag_ad.cu.

Called by tools/ad/gfsv17_drag_photochem/gen.py right after tools/ad/cuda-ad-gen generates
ugwpv1_gsldrag_ad.cu from the pinned forward woof/core/kernels/ugwpv1_gsldrag.cu.

Every transform asserts exact anchors in the cuda-ad-gen output so any upstream change to
ugwpv1_gsldrag.cu fails loudly during `gen.py --check`.

Optimizations applied (all 100% mathematically exact to machine precision, <= 1e-12 vs baseline):
1. `gfs_drag_suite_psl_ad`:
   - Hoist repeated `ZL/DEL/VTJ/VTK/RO` macro expressions into `scr[7..11]` (computed once per column).
   - Guard dead diagnostic accumulators (`dsfc_*`) when `diag2 == nullptr && diag3 == nullptr`.
   - Separate checkpointed sweep for additive `TOFD` before `LS/BL` (resets tape to 0).
   - Accumulate `dudt/dvdt` in `scr[12..13]` and seed directly from `_ad_gy_*` (eliminates O(N^2) `record_store`).
   - Use passive `double` for blocking energy comparison (`pe`, `ke`) that only drives an integer branch.
2. `gfs_ugwpv1_ngw_ad`:
   - Read passive `kc[]` directly (eliminates 360 B `NgwConst` stack/register pressure).
   - 5-stage checkpointed & analytical reverse using `_drag_ad_ckpt.cuh`:
     * Phase 1 (setup & launch spectrum) recorded on tape `0..mark1`.
     * Phase 2 (vertical wave loop `jk x iaz x inc`, ~96,000 tape nodes in baseline!) run forward passively
       saving per-level `FLUX/WACT/VUEFF` checkpoints in the trailing `double` region of `scr`, then reversed
       analytically in pure `double` registers (0 tape nodes, 0 `__noinline__` calls!).
     * Phase 3a (post-wave tendencies, 1-2-1 smooth, turbulence update, diffusion coeffs) recorded above `mark1`.
     * Phase 3b (`nstab` explicit vertical diffusion loop, ~15,000 nodes in baseline!) run forward passively with
       up to 8 checkpoints and reversed analytically in pure `double` (0 tape nodes!).
     * Phase 3c (final tendencies + dissipation heating) recorded & swept above `mark3a`.
   - Direct output seeding into local `scr` slots (eliminates ~1,100 O(N^2) `record_store` calls and dead `w1`).
"""
from __future__ import annotations


def _must_contain(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise RuntimeError(f"_opt_drag_ad: expected anchor missing ({label}): {needle[:80]!r}")


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise RuntimeError(f"_opt_drag_ad: expected 1 match for {label}, found {n}")
    return text.replace(old, new, 1)


_PSL_BODY_OPT = r'''    uint32_t _local_peak = 0u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int LP = L + 2;
    const int km = L, kts = 1;
    const double g = cst_g, cp = cst_cp, rd = cst_rd, fv = cst_fv, pi = cst_pi;
    const double dxmin_ss = 1000., dxmax_ss = 12000.;
    const double dxmin_ls = 3000., dxmax_ls = 13000.;
    const double varmax_ss = 50., varmax_fd = 150.;
    const double coeff_fd = 6.325e-3;
    const double ric = 0.25, dw2min = 1., rimin = -100., bnv2min = 1.0e-5;
    const double efmin = 0.0, efmax = 10.0, xl = 4.0e4, gmax = 1.;
    const double veleps = 1.0, factop = 0.5, frc = 1.0, ce = 0.8, cg = 1.0;
    const double hmt_min = 50., oc_min = 1.0, oc_max = 10.0;
    const double sgmalolev = 0.5, plolevmeso = 70.0, facmeso = 0.5;
    const int kpblmin = 2;
    const int mdir = 8;
    const int nwdir[8] = {6, 7, 5, 8, 2, 3, 1, 4};
    const double frmax = 10., olmin = 1.e-5, odmin = 0.1, odmax = 10., cdmin = 0.0;
    const double g_inv = 1. / g;
    const double rcl = 1.;
    const double rcs = sqrt(rcl);
    const double cs = 1. / sqrt(rcl);
    const double csg = cs * g;
    const int lcap = km;
    const double fdir = ((double)(mdir)) / (2.0 * pi);
    const double invgrcs = (1. / g) * rcs;
    const int kpblmax = km / 2;
    const double rd_inv = 1. / rd;
    const double g_cp = g / cp;

#define SA(a, k) scr[((size_t)(a) * LP + (k)) * nthr + tid]
#define USQJ(k) SA(0, k)
#define BNV2(k) SA(1, k)
#define VELCO(k) SA(2, k)
#define TAUP(k) SA(3, k)
#define TAUFB(k) SA(4, k)
#define TAUD_LS(k) SA(5, k)
#define TAUD_BL(k) SA(6, k)
#define P_ZL(k) SA(7, k)
#define P_DEL(k) SA(8, k)
#define P_VTJ(k) SA(9, k)
#define P_VTK(k) SA(10, k)
#define P_RO(k) SA(11, k)
#define P_DUDT(k) SA(12, k)
#define P_DVDT(k) SA(13, k)

    for (int c = tid; c < nc; c += nthr) {
        const double xland = (slmsk[c] == 1. || slmsk[c] == 2.) ? 1.0 : 2.0;
        const double dxc = dx[c];
        double ls_taper;
        if (dxc >= dxmax_ls) {
            ls_taper = 1.;
        } else if (dxc <= dxmin_ls) {
            ls_taper = 0.;
        } else {
            ls_taper = 0.5 * (sin(pi * (dxc - 0.5 * (dxmax_ls + dxmin_ls)) / (dxmax_ls - dxmin_ls)) + 1.);
        }
        const double ss_taper = 1.;
        const double var_stoch = var[c], varss_stoch = varss[c];
        const double rstoch = 0.0;
        (void)varmax_ss; (void)varmax_fd; (void)efmin; (void)dxmin_ss;
        const double delx = dxc, dely = dxc;
        double dxy4[4], dxy4p[4];
        dxy4[0] = delx;
        dxy4[1] = dely;
        dxy4[2] = sqrt(delx * delx + dely * dely);
        dxy4[3] = dxy4[2];
        dxy4p[0] = dxy4[1];
        dxy4p[1] = dxy4[0];
        dxy4p[2] = dxy4[3];
        dxy4p[3] = dxy4[2];
        const double cleff = psl_gwd_dx_factor * (delx + dely) * 0.5;
        const double cleff_ss = 0.1 * ((dxmax_ss > dxy4[2]) ? dxmax_ss : dxy4[2]);
        const bool ls_active = (do_ls_bl != 0) && (ls_taper > 1.E-02);
        const double sfc_scale = ls_active ? -invgrcs : 1.0;

        // ---- Stage 1: TOFD (Beljaars et al. 2004) - independent additive stage, swept & tape reset!
        double dusfc_fd_val = 0.0, dvsfc_fd_val = 0.0;
        if (_ad_v_dudt && _ad_v_dvdt && _ad_v_dtdt) {
            for (int k = kts; k <= km; ++k) {
                _ad_v_dudt[(size_t)(k - 1) * nc + c] = 0.0;
                _ad_v_dvdt[(size_t)(k - 1) * nc + c] = 0.0;
                _ad_v_dtdt[(size_t)(k - 1) * nc + c] = 0.0;
            }
        }
        if (do_tofd && ss_taper > 1.E-02) {
            const bool land = (xland - 1.5) <= 0.;
            if (land) {
                const double a1 = 0.00026615161 * (varss_stoch * varss_stoch);
                const double a2 = a1 * 0.005363;
                const double H_efold = 1500.;
                ad_t dusfc_fd = ad_t(0.0);
                ad_t dvsfc_fd = ad_t(0.0);
                for (int k = kts; k <= km; ++k) {
                    const size_t idx_k = (size_t)(k - 1) * nc + c;
                    const ad_t uu = u1[idx_k], vv = v1[idx_k];
                    const ad_t wsp = sqrt(uu * uu + vv * vv);
                    const ad_t zl = phil[idx_k] * g_inv;
                    const ad_t var_temp = alpha_fd * coeff_fd * exp(-pow(zl / H_efold, 1.5)) * a2
                                        * pow(zl, -1.2) * ss_taper;
                    const ad_t uf = -(var_temp * wsp * uu / (1. + var_temp * deltim * wsp));
                    const ad_t vf = -(var_temp * wsp * vv / (1. + var_temp * deltim * wsp));
                    const ad_t delk = prsi[idx_k] - prsi[(size_t)k * nc + c];
                    dusfc_fd = dusfc_fd + uf * delk;
                    dvsfc_fd = dvsfc_fd + vf * delk;
                    if (_ad_v_dudt) _ad_v_dudt[idx_k] = uf.v;
                    if (_ad_v_dvdt) _ad_v_dvdt[idx_k] = vf.v;
                    if (_ad_gy_dudt) _ad_tape.seed(uf.idx, _ad_gy_dudt[idx_k]);
                    if (_ad_gy_dvdt) _ad_tape.seed(vf.idx, _ad_gy_dvdt[idx_k]);
                }
                dusfc_fd_val = dusfc_fd.v;
                dvsfc_fd_val = dvsfc_fd.v;
                if (_ad_gy_dusfc) _ad_tape.seed(dusfc_fd.idx, sfc_scale * _ad_gy_dusfc[c]);
                if (_ad_gy_dvsfc) _ad_tape.seed(dvsfc_fd.idx, sfc_scale * _ad_gy_dvsfc[c]);
                if (_ad_gy_diag2) {
                    _ad_tape.seed(dusfc_fd.idx, -invgrcs * _ad_gy_diag2[(size_t)4 * nc + c]);
                    _ad_tape.seed(dvsfc_fd.idx, -invgrcs * _ad_gy_diag2[(size_t)5 * nc + c]);
                }
                drag_ad_ckpt::sweep_to(_ad_tape, 0u, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
                _ad_tape.n_nodes = 0u;
                _ad_tape.last_store_node = AD_NONE;
            }
        }

        // ---- Stage 2: Precompute ZL, DEL, VTJ, VTK, RO once per column + LS/BL (+ optional SS)
        for (int k = kts; k <= km; ++k) {
            const size_t idx_k = (size_t)(k - 1) * nc + c;
            P_ZL(k) = phil[idx_k] * g_inv;
            P_DEL(k) = prsi[idx_k] - prsi[(size_t)k * nc + c];
            const ad_t vtj = t1[idx_k] * (1. + fv * q1[idx_k]);
            P_VTJ(k) = vtj;
            P_VTK(k) = vtj / prslk[idx_k];
            P_RO(k) = rd_inv * prsl[idx_k] / vtj;
            USQJ(k) = ad_t(0.0);
            BNV2(k) = ad_t(0.0);
            TAUP(k) = ad_t(0.0);
            TAUD_LS(k) = ad_t(0.0);
            TAUD_BL(k) = ad_t(0.0);
            P_DUDT(k) = ad_t(0.0);
            P_DVDT(k) = ad_t(0.0);
        }
        for (int k = kts; k <= km - 1; ++k) VELCO(k) = ad_t(0.0);
        TAUP(km + 1) = ad_t(0.0);
        for (int k = kts; k <= km + 1; ++k) TAUFB(k) = ad_t(0.0);

        int klowtop = 0, kbl = 0;
        ad_t xn = ad_t(0.0), yn = ad_t(0.0), ubar = ad_t(0.0), vbar = ad_t(0.0), roll = ad_t(0.0), taub = ad_t(0.0);
        ad_t ulow = ad_t(0.0), dtfac = ad_t(1.0);
        bool ldrag = false, icrilv = false;
        double xlinv = 1.0 / xl;
        ad_t dusfc_c = ad_t(0.0), dvsfc_c = ad_t(0.0);
        double rdxzb_c = 0.0;
        int komax = 0, kbmax = 0, kblk = 0;

        const double zlowtop = (vtype[c] == 15) ? 1.0 * var_stoch : 2.0 * var_stoch;
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && P_ZL(k).v >= zlowtop) { klowtop = k + 1; flag = false; }
        }
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && P_ZL(k).v >= elvmax[c]) { komax = k + 1; flag = false; }
        }
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && P_ZL(k).v >= elvmax[c] + zlowtop) { kbmax = k + 1; flag = false; }
        }
        const double hmax = (elvmax[c] > zlowtop) ? elvmax[c] : zlowtop;
        const double href = (hmax > _ad_v_hpbl[c]) ? hmax : _ad_v_hpbl[c];
        kbl = (komax > klowtop) ? komax : klowtop;
        kbl = (kbl > kpbl[c]) ? kbl : kpbl[c];
        kbl = (kbl < kpblmax) ? kbl : kpblmax;
        kbl = (kbl > kpblmin) ? kbl : kpblmin;

        const ad_t delks = 1.0 / (prsi[(size_t)0 * nc + c] - prsi[(size_t)(kbl - 1) * nc + c]);
        const ad_t delks1 = 1.0 / (prsl[(size_t)0 * nc + c] - prsl[(size_t)(kbl - 1) * nc + c]);
        for (int k = kts; k <= kpblmax; ++k) {
            if (k < kbl) {
                const ad_t rcsks = rcs * P_DEL(k) * delks;
                const ad_t rdelks = P_DEL(k) * delks;
                ubar = ubar + rcsks * u1[(size_t)(k - 1) * nc + c];
                vbar = vbar + rcsks * v1[(size_t)(k - 1) * nc + c];
                roll = roll + rdelks * P_RO(k);
            }
        }

        const double wdir = atan2(ubar.v, vbar.v) + pi;
        int idir = ((int)round(fdir * wdir)) % mdir + 1;
        const int nwd = nwdir[idir - 1];
        const int m4 = (nwd - 1) % 4;
        const double sgn = (double)(1 - 2 * ((nwd - 1) / 4));
        const double oa = sgn * oa4[(size_t)m4 * nc + c];
        const double ol = (ol4[(size_t)m4 * nc + c] > olmin) ? ol4[(size_t)m4 * nc + c] : olmin;
        const double oc_0 = (oc1[c] > oc_min) ? oc1[c] : oc_min;
        const double oc = (oc_0 < oc_max) ? oc_0 : oc_max;
        const double oass = sgn * oa4ss[(size_t)m4 * nc + c];
        const double olss = ol4ss[(size_t)m4 * nc + c];
        double ol4p[4];
        ol4p[0] = ol4[(size_t)1 * nc + c];
        ol4p[1] = ol4[(size_t)0 * nc + c];
        ol4p[2] = ol4[(size_t)3 * nc + c];
        ol4p[3] = ol4[(size_t)2 * nc + c];
        const double olp = (ol4p[m4] > olmin) ? ol4p[m4] : olmin;
        double od = olp / ol;
        od = (od < odmax) ? od : odmax;
        od = (od > odmin) ? od : odmin;
        const double dxy = dxy4[m4];
        const double dxyp = dxy4p[m4];

        double coefm = 0.;
        ad_t bnv = ad_t(0.), fr = ad_t(0.), rulow = ad_t(0.);
        if (ls_active) {
            for (int k = kts; k <= km - 1; ++k) {
                const size_t ik = (size_t)(k - 1) * nc + c;
                const size_t ik1 = (size_t)k * nc + c;
                const ad_t ti = 2.0 / (t1[ik] + t1[ik1]);
                const ad_t rdz = 1. / (P_ZL(k + 1) - P_ZL(k));
                const ad_t tem1 = u1[ik] - u1[ik1];
                const ad_t tem2 = v1[ik] - v1[ik1];
                const ad_t dw2 = rcl * (tem1 * tem1 + tem2 * tem2);
                const ad_t shr2 = fmaxr(dw2, dw2min) * rdz * rdz;
                const ad_t bvf2 = g * (g_cp + rdz * (P_VTJ(k + 1) - P_VTJ(k))) * ti;
                USQJ(k) = fmaxr(bvf2 / shr2, rimin);
                const ad_t b2 = 2.0 * g * rdz * (P_VTK(k + 1) - P_VTK(k)) / (P_VTK(k + 1) + P_VTK(k));
                BNV2(k) = fmaxr(b2, bnv2min);
            }
            ulow = fmaxr(sqrt(ubar * ubar + vbar * vbar), ad_t(1.0));
            rulow = 1. / ulow;
            for (int k = kts; k <= km - 1; ++k) {
                const size_t ik = (size_t)(k - 1) * nc + c;
                const size_t ik1 = (size_t)k * nc + c;
                ad_t vc = (0.5 * rcs) * ((u1[ik] + u1[ik1]) * ubar + (v1[ik] + v1[ik1]) * vbar);
                vc = vc * rulow;
                if ((vc.v < veleps) && (vc.v > 0.)) vc = ad_t(veleps);
                VELCO(k) = vc;
            }
            ldrag = href <= hmt_min;
            ldrag = ldrag || VELCO(1).v <= 0.;
            for (int k = kpblmin; k <= kpblmax; ++k)
                if (k < kbl) ldrag = ldrag || VELCO(k).v <= 0.;
            for (int k = kts; k <= kpblmax; ++k)
                if (k < kbl) ldrag = ldrag || BNV2(k).v < 0.;
            const ad_t wtkbj = (prsl[(size_t)0 * nc + c] - prsl[(size_t)1 * nc + c]) * delks1;
            BNV2(1) = wtkbj * BNV2(1);
            USQJ(1) = wtkbj * USQJ(1);
            for (int k = kpblmin; k <= kpblmax; ++k) {
                if (k < kbl) {
                    const ad_t rdelks = (prsl[(size_t)(k - 1) * nc + c] - prsl[(size_t)k * nc + c]) * delks1;
                    BNV2(1) = BNV2(1) + BNV2(k) * rdelks;
                    USQJ(1) = USQJ(1) + USQJ(k) * rdelks;
                }
            }
            ldrag = ldrag || BNV2(1).v <= 0.0;
            ldrag = ldrag || ulow.v == 1.0;
            ldrag = ldrag || var_stoch <= 0.0;
            ldrag = ldrag || xland > 1.5;
            for (int k = kpblmin; k <= kpblmax; ++k)
                if (k < kbl) USQJ(k) = USQJ(1);
            if (!ldrag) {
                bnv = sqrt(BNV2(1));
                fr = bnv * rulow * 2. * var_stoch * od;
                fr = fminr(fr, frmax);
                xn = ubar * rulow;
                yn = vbar * rulow;
                ad_t efact = pow(ad_t(oa + 2.), ce * fr / frc);
                efact = fminr(fmaxr(efact, efmin), efmax);
                coefm = pow(1. + ol, oa + 1.);
                xlinv = coefm / cleff;
                const ad_t tem = fr * fr * oc;
                const ad_t gfobnv = gmax * tem / ((tem + cg) * bnv);
                taub = xlinv * roll * ulow * ulow * ulow * gfobnv * efact;
            } else {
                taub = ad_t(0.0);
                xn = ad_t(0.0);
                yn = ad_t(0.0);
            }
        }

        if (do_ss && ss_taper > 1.E-02) {
            ad_t tauwavex0 = ad_t(0.), tauwavey0 = ad_t(0.);
            const int kpblc = kpbl[c];
            ad_t hpbl2 = hpbl[c] + 10.;
            int kpbl2 = kpblc;
            const int kvar = 1;
            const int kend = (kpblc > kts + 1) ? kpblc : kts + 1;
            for (int k = kts + 1; k <= kend; ++k) {
                if (P_ZL(k).v > 300.) {
                    kpbl2 = k;
                    if (k == kpblc) hpbl2 = hpbl[c] + 10.;
                    else hpbl2 = P_ZL(k) + 10.;
                    break;
                }
            }
            bool wave = false;
            if ((xland - 1.5) <= 0. && 2. * varss_stoch <= _ad_v_hpbl[c]) {
                if (_ad_v_br1[c] > 0. && P_VTK(kpbl2).v - P_VTK(kts).v > 0.) {
                    wave = true;
                    const double coefm_ss = pow(1. + olss, oass + 1.);
                    xlinv = coefm_ss / cleff_ss;
                    const ad_t govrth = g / (0.5 * (P_VTK(kpbl2) + P_VTK(kts)));
                    const ad_t XNBV = sqrt(govrth * (P_VTK(kpbl2) - P_VTK(kts)) / hpbl2);
                    const double var_temp = varss_stoch;
                    if (fabs(XNBV.v / _ad_v_u1[(size_t)(kpbl2 - 1) * nc + c]) > xlinv) {
                        const ad_t vt2 = 0.5 * XNBV * xlinv * ((2. * var_temp) * (2. * var_temp)) * P_RO(kvar);
                        tauwavex0 = vt2 * u1[(size_t)(kvar - 1) * nc + c] / (1. + vt2 * deltim);
                        tauwavex0 = tauwavex0 * ss_taper;
                    }
                    if (fabs(XNBV.v / _ad_v_v1[(size_t)(kpbl2 - 1) * nc + c]) > xlinv) {
                        const ad_t vt2 = 0.5 * XNBV * xlinv * ((2. * var_temp) * (2. * var_temp)) * P_RO(kvar);
                        tauwavey0 = vt2 * v1[(size_t)(kvar - 1) * nc + c] / (1. + vt2 * deltim);
                        tauwavey0 = tauwavey0 * ss_taper;
                    }
                }
            }
            if (wave) {
                for (int k = kts; k <= kpblc && k <= km; ++k) {
                    const ad_t uw = -1. * tauwavex0 * 2. * fmaxr((1. - P_ZL(k) / hpbl2), ad_t(0.)) / hpbl2;
                    const ad_t vw = -1. * tauwavey0 * 2. * fmaxr((1. - P_ZL(k) / hpbl2), ad_t(0.)) / hpbl2;
                    P_DUDT(k) = P_DUDT(k) + uw;
                    P_DVDT(k) = P_DVDT(k) + vw;
                    dusfc_c = dusfc_c + uw * P_DEL(k);
                    dvsfc_c = dvsfc_c + vw * P_DEL(k);
                }
            }
        }

        if (ls_active) {
            for (int k = kts; k <= kpblmax; ++k)
                if (k <= kbl) TAUP(k) = taub;
            ad_t brvf = ad_t(0.);
            for (int k = kpblmin; k <= km - 1; ++k) {
                const int kp1 = k + 1;
                if (k >= kbl) {
                    icrilv = icrilv || (USQJ(k).v < ric) || (VELCO(k).v <= 0.0);
                    brvf = fmaxr(BNV2(k), bnv2min);
                    brvf = sqrt(brvf);
                }
                if (k >= kbl && (!ldrag)) {
                    if (!icrilv && TAUP(k).v > 0.0) {
                        const ad_t temv = 1.0 / VELCO(k);
                        const ad_t tem1 = coefm / dxy * (P_RO(kp1) + P_RO(k)) * brvf * VELCO(k) * 0.5;
                        ad_t hd = sqrt(TAUP(k) / tem1);
                        const ad_t fro = brvf * hd * temv;
                        const ad_t tem2 = sqrt(USQJ(k));
                        const ad_t tem = 1. + tem2 * fro;
                        const ad_t rim = USQJ(k) * (1. - fro) / (tem * tem);
                        if (rim.v <= ric) {
                            const ad_t temc = 2.0 + 1.0 / tem2;
                            hd = VELCO(k) * (2. * sqrt(temc) - temc) / brvf;
                            TAUP(kp1) = tem1 * hd * hd;
                        } else {
                            TAUP(kp1) = TAUP(k);
                        }
                    }
                }
            }
            bool flag = true;
            ad_t zblk = ad_t(0.);
            if (!ldrag) {
                double pe = 0.0, ke = 0.0;
                const double zl_kbmax = P_ZL(kbmax).v;
                for (int k = km; k >= kpblmin; --k) {
                    if (flag && k <= kbmax) {
                        pe = pe + BNV2(k).v * (zl_kbmax - P_ZL(k).v) * P_DEL(k).v * g_inv / P_RO(k).v;
                        const double ru = rcs * _ad_v_u1[(size_t)(k - 1) * nc + c];
                        const double rv_ = rcs * _ad_v_v1[(size_t)(k - 1) * nc + c];
                        ke = 0.5 * (ru * ru + rv_ * rv_);
                        if (pe >= ke && P_ZL(k).v <= hmax) {
                            kblk = k;
                            zblk = P_ZL(k);
                            rdxzb_c = (double)k;
                            flag = false;
                        }
                    }
                }
                if (!flag) {
                    const double cd = ((2.0 - 1.0 / od) > cdmin) ? (2.0 - 1.0 / od) : cdmin;
                    const double dmx = (dxmax_ls > dxy) ? dxmax_ls : dxy;
                    TAUFB(kts) = 0.5 * roll * coefm / (dmx * dmx) * cd * dxyp * olp * zblk * (ulow * ulow);
                    const ad_t tautem = TAUFB(kts) / ((double)(kblk - kts));
                    for (int k = kts + 1; k <= kpblmax; ++k)
                        if (k <= kblk) TAUFB(k) = TAUFB(k - 1) - tautem;
                    const ad_t tk = TAUP(kblk);
                    for (int k = kts; k <= kpblmax; ++k)
                        if (k <= kblk) TAUP(k) = tk;
                }
            }
            for (int k = kts; k <= km; ++k) {
                TAUD_LS(k) = 1. * (TAUP(k + 1) - TAUP(k)) * csg / P_DEL(k);
                TAUD_BL(k) = 1. * (TAUFB(k + 1) - TAUFB(k)) * csg / P_DEL(k);
            }
            for (int klcap = lcap; klcap <= km; ++klcap) {
                TAUD_LS(klcap) = TAUD_LS(klcap) * factop;
                TAUD_BL(klcap) = TAUD_BL(klcap) * factop;
            }
            for (int k = kts; k <= kpblmax - 1; ++k) {
                if (_ad_v_prsi[(size_t)(k - 1) * nc + c] >= sgmalolev * _ad_v_prsi[(size_t)0 * nc + c]) {
                    const ad_t tsum = TAUD_LS(k) + TAUD_BL(k);
                    if (tsum.v != 0.)
                        dtfac = fminr(dtfac, fabs(VELCO(k) / (deltim * rcs * tsum)));
                } else {
                    break;
                }
            }
            for (int k = kts; k <= km; ++k) {
                ad_t dtfac_meso = ad_t(1.0);
                if (_ad_v_prsl[(size_t)(k - 1) * nc + c] <= plolevmeso) {
                    if (TAUD_LS(k).v != 0.) {
                        const int kv = (k < km - 1) ? k : km - 1;
                        dtfac_meso = fminr(dtfac_meso, facmeso * fabs(VELCO(kv) / (deltim * rcs * TAUD_LS(k))));
                    }
                }
                TAUD_LS(k) = TAUD_LS(k) * dtfac * dtfac_meso * ls_taper * (1. - rstoch);
                TAUD_BL(k) = TAUD_BL(k) * dtfac * ls_taper * (1. - rstoch);
                const ad_t dtaux = TAUD_LS(k) * xn;
                const ad_t dtauy = TAUD_LS(k) * yn;
                const ad_t dtauxb = TAUD_BL(k) * xn;
                const ad_t dtauyb = TAUD_BL(k) * yn;
                P_DUDT(k) = dtaux + dtauxb + P_DUDT(k);
                P_DVDT(k) = dtauy + dtauyb + P_DVDT(k);
                dusfc_c = dusfc_c + (dtaux + dtauxb) * P_DEL(k);
                dvsfc_c = dvsfc_c + (dtauy + dtauyb) * P_DEL(k);
            }
            dusfc_c = -invgrcs * dusfc_c;
            dvsfc_c = -invgrcs * dvsfc_c;
        }

        for (int k = kts; k <= km; ++k) {
            const size_t idx_k = (size_t)(k - 1) * nc + c;
            if (_ad_v_dudt) _ad_v_dudt[idx_k] += P_DUDT(k).v;
            if (_ad_v_dvdt) _ad_v_dvdt[idx_k] += P_DVDT(k).v;
            if (_ad_gy_dudt) _ad_tape.seed(P_DUDT(k).idx, _ad_gy_dudt[idx_k]);
            if (_ad_gy_dvdt) _ad_tape.seed(P_DVDT(k).idx, _ad_gy_dvdt[idx_k]);
        }
        if (_ad_v_dusfc) _ad_v_dusfc[c] = dusfc_c.v + sfc_scale * dusfc_fd_val;
        if (_ad_v_dvsfc) _ad_v_dvsfc[c] = dvsfc_c.v + sfc_scale * dvsfc_fd_val;
        if (_ad_v_rdxzb) _ad_v_rdxzb[c] = rdxzb_c;
        if (_ad_gy_dusfc) _ad_tape.seed(dusfc_c.idx, _ad_gy_dusfc[c]);
        if (_ad_gy_dvsfc) _ad_tape.seed(dvsfc_c.idx, _ad_gy_dvsfc[c]);

        drag_ad_ckpt::sweep_to(_ad_tape, 0u, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
        drag_ad_ckpt::record_peak(_ad_tape, _local_peak);
        _ad_tape.n_nodes = 0u;
        _ad_tape.last_store_node = AD_NONE;
    }
#undef SA
#undef USQJ
#undef BNV2
#undef VELCO
#undef TAUP
#undef TAUFB
#undef TAUD_LS
#undef TAUD_BL
#undef P_ZL
#undef P_DEL
#undef P_VTJ
#undef P_VTK
#undef P_RO
#undef P_DUDT
#undef P_DVDT
'''


_NGW_BODY_OPT = r'''    uint32_t _local_peak = 0u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int levs = L;
    // Read passive constants directly from kc[] (L1/const cache, 0 stack/register spill!)
#define KC_GRAV      (kc[0])
#define KC_FV        (kc[4])
#define KC_RDI       (kc[5])
#define KC_RCPD      (kc[6])
#define KC_GOR       (kc[7])
#define KC_RCPDL     (kc[8])
#define KC_GRAV2CPD  (kc[9])
#define KC_OMEGA2    (kc[10])
#define KC_BNV2MIN   (kc[13])
#define KC_BNV2MAX   (kc[14])
#define KC_DW2MIN    (kc[15])
#define KC_RH4       (kc[17])
#define KC_MKZMIN    (kc[18])
#define KC_MKZ2MIN   (kc[19])
#define KC_V_KXW     (kc[20])
#define KC_RV_KXW    (kc[21])
#define KC_TAU_MIN   (kc[22])
#define KC_TAMP_MPA  (kc[23])
#define KC_ZMS       (kc[24])
#define KC_NSLOPE    (kc[25])
#define KC_GW_EFF    (kc[26])
#define KC_UCRIT     (kc[27])
#define KC_PSRC      (kc[28])
#define KC_MAXDUDT   (kc[29])
#define KC_MAXDTDT   (kc[30])
#define KC_MAX_EPS   (kc[31])
#define KC_DKED_MIN  (kc[32])
#define KC_DKED_MAX  (kc[33])
#define KC_IPR_KTGW  (kc[34])
#define KC_SC2       (kc[35])
#define KC_RAIN_MAX  (kc[36])
#define KC_RAIN_LAT  (kc[37])
#define KC_RAIN_LIM  (kc[38])
#define KC_W_MERRA   (kc[39])
#define KC_W_RAIN    (kc[41])
#define KC_MTAU_RAIN (kc[42])
#define KC_FT_MIN    (kc[43])
#define KC_FT_MAX    (kc[44])

    const int LP = L + 2;
    const int ktop = levs + 1;
    const double zsp_gw = 106.5e3;
    const double dturb_max = 100.0;
    const double nslope3 = KC_NSLOPE + 3.0;
    const double iPr_max = (1.0 > KC_IPR_KTGW) ? 1.0 : KC_IPR_KTGW;
    const double gipr = KC_GRAV * KC_IPR_KTGW;
    const double rdtp = 1. / dtp;

    enum { A_BN, A_BN2, A_RHOINT, A_UINT, A_VINT, A_TINT, A_RHOMID, A_VZMET, A_VUEFF, A_FDENBN, A_WRK3, A_DZMET,
           A_DZMETI, A_AKT, A_TAUX, A_TAUY, A_DKTUR, A_KVINT, A_KTINT, A_UOLD, A_VOLD, A_TOLD, A_UNEW, A_VNEW,
           A_TNEW, A_ADIF, A_CDIF, A_ACDIF, A_QMID,
           A_PDUDT, A_PDVDT, A_PDTDT, A_DKED, A_N1_AD };
#define S1(a, k) scr[((size_t)(a) * LP + (k)) * nthr + tid]
    const size_t base4 = (size_t)A_N1_AD * LP;
#define S4(which, iaz, k) scr[(base4 + ((size_t)(which) * nazd + ((iaz) - 1)) * LP + (k)) * nthr + tid]
#define FPU(iaz, k) S4(0, iaz, k)
#define UI(iaz, k) S4(1, iaz, k)
#define DFDZV(iaz, k) S4(2, iaz, k)
#define DFDZH(iaz, k) S4(3, iaz, k)
    const size_t basew = base4 + (size_t)4 * nazd * LP;
#define FLUX1(inc) scr[(basew + (size_t)((inc) - 1)) * nthr + tid]
    const size_t base_ad_end = basew + (size_t)nwav;

    double* ck = reinterpret_cast<double*>(scr + base_ad_end * (size_t)nthr);
    const size_t sz_flux_lvl = (size_t)LP * nazd * nwav;
    const size_t sz_az_lvl   = (size_t)LP * nazd;
    const size_t off_ck_flux   = 0;
    const size_t off_ck_wact   = off_ck_flux + sz_flux_lvl;
    const size_t off_ck_vueff  = off_ck_wact + sz_az_lvl;
    const size_t off_ck_fpu    = off_ck_vueff + LP;
    const size_t off_ck_dfdzv  = off_ck_fpu + sz_az_lvl;
    const size_t off_ck_dfdzh  = off_ck_dfdzv + sz_az_lvl;
    const size_t off_adj_fpu   = off_ck_dfdzh + sz_az_lvl;
    const size_t off_adj_dfdzv = off_adj_fpu + sz_az_lvl;
    const size_t off_adj_dfdzh = off_adj_dfdzv + sz_az_lvl;
    const size_t off_adj_flux  = off_adj_dfdzh + sz_az_lvl;
    const size_t off_adj_vueff = off_adj_flux + (size_t)nazd * nwav;
    const size_t off_ck_idx    = off_adj_vueff + LP;
    const size_t off_diff_u0   = off_ck_idx + 2 * sz_az_lvl;
    const size_t off_diff_coef = off_diff_u0 + 3 * LP;
    const size_t off_diff_ckpt = off_diff_coef + 3 * LP;
    const size_t off_diff_cur  = off_diff_ckpt + 8 * 3 * LP;
    const size_t off_diff_adj  = off_diff_cur + 3 * LP;
    const size_t off_diff_nadj = off_diff_adj + 3 * LP;
    const size_t off_diff_gc   = off_diff_nadj + 3 * LP;

#define CK_FLUX(jk, iaz, inc) ck[(off_ck_flux + (((size_t)(jk) * nazd + ((iaz) - 1)) * nwav + ((inc) - 1))) * nthr + tid]
#define CK_WACT_U64(jk, iaz)  (*reinterpret_cast<uint64_t*>(&ck[(off_ck_wact + ((size_t)(jk) * nazd + ((iaz) - 1))) * nthr + tid]))
#define CK_VUEFF(jk)          ck[(off_ck_vueff + (size_t)(jk)) * nthr + tid]
#define CK_FPU(iaz, jk)       ck[(off_ck_fpu + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define CK_DFDZV(iaz, jk)     ck[(off_ck_dfdzv + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define CK_DFDZH(iaz, jk)     ck[(off_ck_dfdzh + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define ADJ_FPU(iaz, jk)      ck[(off_adj_fpu + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define ADJ_DFDZV(iaz, jk)    ck[(off_adj_dfdzv + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define ADJ_DFDZH(iaz, jk)    ck[(off_adj_dfdzh + ((size_t)((iaz) - 1) * LP + (jk))) * nthr + tid]
#define ADJ_FLUX(iaz, inc)    ck[(off_adj_flux + ((size_t)((iaz) - 1) * nwav + ((inc) - 1))) * nthr + tid]
#define ADJ_VUEFF(jk)         ck[(off_adj_vueff + (size_t)(jk)) * nthr + tid]
#define CK_IDX_SLOT(w, iaz, jk) (reinterpret_cast<uint32_t*>(ck + off_ck_idx * (size_t)nthr)[(((size_t)(w) * nazd + ((iaz) - 1)) * LP + (jk)) * nthr + tid])
#define DIFF_U0(comp, k)      ck[(off_diff_u0 + (size_t)(comp) * LP + (k)) * nthr + tid]
#define DIFF_COEF(comp, k)    ck[(off_diff_coef + (size_t)(comp) * LP + (k)) * nthr + tid]
#define DIFF_CKPT(s, comp, k) ck[(off_diff_ckpt + ((size_t)(s) * 3 + (comp)) * LP + (k)) * nthr + tid]
#define DIFF_CUR(comp, k)     ck[(off_diff_cur + (size_t)(comp) * LP + (k)) * nthr + tid]
#define DIFF_ADJ(comp, k)     ck[(off_diff_adj + (size_t)(comp) * LP + (k)) * nthr + tid]
#define DIFF_NADJ(comp, k)    ck[(off_diff_nadj + (size_t)(comp) * LP + (k)) * nthr + tid]
#define DIFF_GC(comp, k)      ck[(off_diff_gc + (size_t)(comp) * LP + (k)) * nthr + tid]

#define BN(k) S1(A_BN, k)
#define BN2(k) S1(A_BN2, k)
#define RHOINT(k) S1(A_RHOINT, k)
#define UINT_(k) S1(A_UINT, k)
#define VINT_(k) S1(A_VINT, k)
#define TINT(k) S1(A_TINT, k)
#define RHOMID(k) S1(A_RHOMID, k)
#define V_ZMET(k) S1(A_VZMET, k)
#define VUEFF(k) S1(A_VUEFF, k)
#define FDEN_BN(k) S1(A_FDENBN, k)
#define WRK3(k) S1(A_WRK3, k)
#define DZ_MET(k) S1(A_DZMET, k)
#define DZ_METI(k) S1(A_DZMETI, k)
#define AKT(k) S1(A_AKT, k)
#define TAUX(k) S1(A_TAUX, k)
#define TAUY(k) S1(A_TAUY, k)
#define DKTUR(k) S1(A_DKTUR, k)
#define KVINT(k) S1(A_KVINT, k)
#define KTINT(k) S1(A_KTINT, k)
#define UOLD(k) S1(A_UOLD, k)
#define VOLD(k) S1(A_VOLD, k)
#define TOLD(k) S1(A_TOLD, k)
#define UNEW(k) S1(A_UNEW, k)
#define VNEW(k) S1(A_VNEW, k)
#define TNEW(k) S1(A_TNEW, k)
#define ADIF(k) S1(A_ADIF, k)
#define CDIF(k) S1(A_CDIF, k)
#define ACDIF(k) S1(A_ACDIF, k)
#define QMID(k) S1(A_QMID, k)
#define L_PDUDT(k) S1(A_PDUDT, k)
#define L_PDVDT(k) S1(A_PDVDT, k)
#define L_PDTDT(k) S1(A_PDTDT, k)
#define L_DKED(k) S1(A_DKED, k)

    for (int j = tid; j < nc; j += nthr) {
        // =====================================================================
        // PHASE 1: Source flux & background profiles (on tape, 0 .. mark1 - 1)
        // =====================================================================
        ad_t tau_ngw;
        {
            const double fampqbo = 1.25, famp60S = 1.0, famp60N = 1.0, famp30 = 0.25;
            const double swid15 = 12.5, swid60S = 30.0, swid60N = 25.0;
            const double xl = xlatd[j];
            const double latdeg = fabs(xl);
            double flat_gw = 0., tem;
            if (latdeg < 15.3) {
                tem = (latdeg - 3.0) / swid15;
                flat_gw = fampqbo * exp(-tem * tem);
                if (latdeg <= 3.0) flat_gw = fampqbo;
            } else if (latdeg < 31.0 && latdeg >= 15.3) {
                flat_gw = famp30;
            } else if (latdeg < 60.0 && latdeg >= 31.0) {
                tem = (latdeg - 60.0) / 23.0;
                flat_gw = famp60N * exp(-tem * tem);
            } else if (latdeg >= 60.0) {
                tem = (latdeg - 60.0) / swid60N;
                flat_gw = famp60N * exp(-tem * tem);
            }
            if (xl <= -31.0) {
                if (latdeg < 60.0 && latdeg >= 31.0) {
                    tem = (latdeg - 60.0) / 23.0;
                    flat_gw = famp60S * exp(-tem * tem);
                }
                if (latdeg >= 60.0) {
                    tem = (latdeg - 60.0) / swid60S;
                    flat_gw = famp60S * exp(-tem * tem);
                }
            }
            ad_t tau_3dt = ad_t(KC_TAMP_MPA * flat_gw * KC_W_MERRA);
            const ad_t rn = rain[j];
            if (KC_W_RAIN > 0. && rn.v > 0.) {
                const double wlat = fabs(xl);
                if (wlat <= KC_RAIN_LAT && rn.v > KC_RAIN_LIM) {
                    const double flat_rain = wlat / KC_RAIN_LAT;
                    const double rw1 = 0.75 * flat_rain;
                    const double rw2 = 1. - rw1;
                    ad_t tau_rain = tau_3dt * rw1 + rw2 * KC_MTAU_RAIN * fminr(ad_t(KC_RAIN_MAX), rn) / KC_RAIN_LIM;
                    tau_rain = tau_3dt * (1. - KC_W_RAIN) + KC_W_RAIN * tau_rain;
                    if (tau_rain.v < KC_FT_MIN * tau_3dt.v) tau_rain = KC_FT_MIN * tau_3dt;
                    if (tau_rain.v > KC_FT_MAX * tau_3dt.v) tau_rain = KC_FT_MAX * tau_3dt;
                    tau_3dt = tau_rain;
                }
            }
            tau_ngw = tau_3dt;
            if (_ad_v_tau_out) _ad_v_tau_out[j] = tau_ngw.v;
            if (_ad_gy_tau_out) _ad_tape.seed(tau_ngw.idx, _ad_gy_tau_out[j]);
        }

        const double tx1s = KC_OMEGA2 * sinlat[j] * KC_RV_KXW;
        const double cf1 = fabs(tx1s);
        const double c2f2 = tx1s * tx1s;
        const double ucrit_max = (KC_UCRIT > cf1) ? KC_UCRIT : cf1;

        int k0;
        for (k0 = 1; k0 <= levs; ++k0)
            if (_ad_v_prsl[(size_t)(k0 - 1) * nc + j] < KC_PSRC) break;
        const int ilaunch = (k0 - 1 > 3) ? k0 - 1 : 3;
        const int ksrc = (ilaunch > 3) ? ilaunch : 3;
        {
            const ad_t zsrc = zmet[(size_t)(ksrc - 1) * nc + j];
            if (_ad_v_zngw) _ad_v_zngw[j] = zsrc.v;
            if (_ad_gy_zngw) _ad_tape.seed(zsrc.idx, _ad_gy_zngw[j]);
        }
        const int km2 = ksrc - 2, km1 = ksrc - 1;
        const ad_t taub_src = fmaxr(tau_ngw, ad_t(KC_TAU_MIN));

        for (int jk = km2; jk <= levs; ++jk) {
            DZ_METI(jk) = zmeti[(size_t)jk * nc + j] - zmeti[(size_t)(jk - 1) * nc + j];
            DZ_MET(jk) = zmet[(size_t)(jk - 1) * nc + j] - ((jk - 1 >= 1) ? zmeti[(size_t)(jk - 2) * nc + j] : ad_t(0.));
        }
        for (int jk = km1; jk <= levs; ++jk) {
            const size_t ik = (size_t)(jk - 1) * nc + j;
            const size_t ikm = (size_t)(jk - 2) * nc + j;
            const ad_t tvc = tm[ik] * (1. + KC_FV * qm[ik]);
            const ad_t tvm = tm[ikm] * (1. + KC_FV * qm[ikm]);
            const ad_t zthm = 2.0 / (tvc + tvm);
            UINT_(jk) = 0.5 * (um[ikm] + um[ik]);
            VINT_(jk) = 0.5 * (vm[ikm] + vm[ik]);
            TINT(jk) = 0.5 * (tvc + tvm);
            RHOMID(jk) = prsl[ik] * KC_RDI / tm[ik];
            RHOINT(jk) = prsi[ik] * KC_RDI * zthm;
            const ad_t zdelp = DZ_METI(jk);
            V_ZMET(jk) = 2. * zdelp;
            const ad_t zdelm = 1. / DZ_MET(jk);
            ad_t b2 = KC_GRAV2CPD * zthm * (1.0 + KC_RCPDL * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, ad_t(KC_BNV2MAX)), ad_t(KC_BNV2MIN));
            BN2(jk) = b2;
            BN(jk) = sqrt(b2);
            WRK3(jk) = 1. / zdelp / RHOMID(jk);
            const ad_t uz = um[ik] - um[ikm];
            const ad_t vz = vm[ik] - vm[ikm];
            const ad_t shr2 = fmaxr(uz * uz + vz * vz, ad_t(KC_DW2MIN)) * zdelm * zdelm;
            const ad_t zmetk = zmet[ik] * KC_RH4;
            const ad_t zgrow = exp(zmetk);
            const ad_t ritur = b2 / shr2;
            const ad_t kamp = sqrt(shr2) * KC_SC2 * zgrow;
            const ad_t ww = 1. / (1. + 5. * ritur);
            const ad_t ktur = fminr(fmaxr(kamp * ww * ww, ad_t(KC_DKED_MIN)), ad_t(KC_DKED_MAX));
            VUEFF(jk) = ktur + kvg[jk - 1];
            AKT(jk) = gipr / tvc;
        }
        {
            const int jk = levs;
            const size_t ik = (size_t)(jk - 1) * nc + j;
            RHOINT(ktop) = 0.5 * prsi[ik] * KC_RDI / tm[ik];
            TINT(ktop) = tm[ik] * (1. + KC_FV * qm[ik]);
            UINT_(ktop) = um[ik];
            VINT_(ktop) = vm[ik];
            V_ZMET(ktop) = V_ZMET(jk);
            VUEFF(ktop) = VUEFF(jk);
            BN2(ktop) = BN2(jk);
            BN(ktop) = BN(jk);
        }
        for (int jk = km1; jk <= levs; ++jk)
            AKT(jk) = -AKT(jk) * (KC_GOR + (TINT(jk + 1) - TINT(jk)) / DZ_METI(jk));

        const ad_t bvi = BN(ksrc);
        for (int jk = ksrc; jk <= ktop; ++jk) {
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                UI(iaz, jk) = zcosang[iaz - 1] * UINT_(jk) + zsinang[iaz - 1] * VINT_(jk);
            }
        }
        const ad_t cstar_src = BN(ksrc) / KC_ZMS;
        const ad_t rstar = 1. / cstar_src;
        const ad_t rstar2 = rstar * rstar;

        ad_t fpu_sum = ad_t(0.);
        for (int inc = 1; inc <= nwav; ++inc) {
            const ad_t zcin = zci[inc - 1] * rstar;
            FLUX1(inc) = rstar * (zcin * zcin) / (1. + pow(zcin, nslope3));
            fpu_sum = fpu_sum + FLUX1(inc) * zdci[inc - 1];
        }
        const ad_t flux_norm = taub_src / fpu_sum;
        {
            const ad_t ze1 = flux_norm * bvi / RHOINT(ksrc) * rstar * rstar2;
            for (int jk = ksrc; jk <= ktop; ++jk) FDEN_BN(jk) = ze1 * RHOINT(jk) / BN(jk);
        }
        for (int inc = 1; inc <= nwav; ++inc) FLUX1(inc) = flux_norm * FLUX1(inc);

        const uint32_t mark1 = _ad_tape.n_nodes;
        if (mark1 > _local_peak) _local_peak = mark1;

        // =====================================================================
        // PHASE 2 FORWARD: Passive double pass saving per-level checkpoints (0 tape nodes!)
        // Bit 63 of CK_WACT_U64(jk, iaz) records whether FPU(iaz, jkp) clamped to FPU(iaz, jk).
        // =====================================================================
        for (int jk = ksrc; jk <= ktop; ++jk) CK_VUEFF(jk) = VUEFF(jk).v;
        for (int iaz = 1; iaz <= nazd; ++iaz) {
            CK_FPU(iaz, km1) = taub_src.v;
            CK_FPU(iaz, ksrc) = taub_src.v;
            uint64_t init_mask = (nwav >= 63) ? ((1ull << 63) - 1ull) : ((1ull << nwav) - 1ull);
            CK_WACT_U64(ksrc, iaz) = init_mask;
            for (int inc = 1; inc <= nwav; ++inc) CK_FLUX(ksrc, iaz, inc) = FLUX1(inc).v;
        }
        for (int jk = ksrc; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            const double bn2_jkp = BN2(jkp).v;
            const double vueff_jk = CK_VUEFF(jk);
            const double vzmet_jk = V_ZMET(jk).v;
            const double fden_jkp = FDEN_BN(jkp).v;
            const double dzmeti_jk = DZ_METI(jk).v;
            const double wrk3_jk = WRK3(jk).v;
            const double kion_jk = kion[jk - 1];
            const bool do_sponge = (_ad_v_zmeti[(size_t)(jkp - 1) * nc + j] >= zsp_gw);
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                const double umfp = UI(iaz, jkp).v;
                double dfdzv = 0.0, dfdzh = 0.0, fpu_new = 0.0;
                uint64_t wmask_in = CK_WACT_U64(jk, iaz);
                uint64_t wmask_out = 0ull;
                for (int inc = 1; inc <= nwav; ++inc) {
                    double flx = CK_FLUX(jk, iaz, inc);
                    const double flxm = flx;
                    bool wact = ((wmask_in >> (inc - 1)) & 1ull) != 0ull;
                    double v_cdp = 0.0;
                    if (wact) {
                        v_cdp = zci[inc - 1] - umfp;
                        const double v_cdp2 = v_cdp * v_cdp;
                        const double cdf2 = v_cdp2 - c2f2;
                        if (v_cdp <= ucrit_max || cdf2 <= 0.0) {
                            wact = false;
                            flx = 0.0;
                        } else {
                            double v_wdp = KC_V_KXW * v_cdp;
                            const double wdop2 = v_wdp * v_wdp;
                            const double kzw2 = (bn2_jkp - wdop2) / cdf2;
                            double expdis, fmode, v_kzw, v_wdi = 0.0;
                            if (kzw2 > KC_MKZ2MIN) {
                                v_kzw = sqrt(kzw2);
                                v_cdp = sqrt(cdf2);
                                v_wdp = KC_V_KXW * v_cdp;
                                v_wdi = kzw2 * vueff_jk + kion_jk;
                                const double v_wdpc = sqrt(v_wdp * v_wdp + v_wdi * v_wdi);
                                const double v_kzi = v_kzw * v_wdi / v_wdpc;
                                const double ze1 = v_kzi * vzmet_jk;
                                if (ze1 >= 1.e-2) {
                                    const double ex = exp(-ze1);
                                    expdis = (ex > 0.01) ? ex : 0.01;
                                } else {
                                    expdis = 1. / (1. + ze1);
                                }
                                wact = true;
                                fmode = flx;
                            } else {
                                expdis = 1.0;
                                v_kzw = KC_MKZMIN;
                                v_cdp = 0.0;
                                wact = false;
                                fmode = 0.0;
                            }
                            const double wact_d = wact ? 1.0 : 0.0;
                            const double fdis = fmode * expdis * wact_d;
                            const double fluxs = fden_jkp * cdf2 * wact_d;
                            flx = (fdis - fluxs > 0.0) ? fluxs : fdis;
                            if (flxm - flx < 0.0) flx = flxm;
                            if (do_sponge) {
                                const double mi_sponge = 0.5 / dzmeti_jk;
                                const double ze2 = v_wdp / v_kzw * mi_sponge;
                                v_wdi = ze2 + v_wdi * 0.25;
                                const double v_wdpc = sqrt(v_wdp * v_wdp + v_wdi * v_wdi);
                                const double v_kzi = v_kzw * v_wdi / v_wdpc;
                                flx = flx * exp(-v_kzi * vzmet_jk);
                            }
                        }
                    }
                    if (wact) {
                        wmask_out |= (1ull << (inc - 1));
                        const double zcinc = zdci[inc - 1];
                        double vc_zflx_mode = flx;
                        const double d0 = flxm - vc_zflx_mode;
                        const double vmdiff = (0. > d0) ? 0. : d0;
                        if (vmdiff <= 0.) vc_zflx_mode = flxm;
                        fpu_new = fpu_new + vc_zflx_mode * zcinc;
                        const double zdelp = wrk3_jk * v_cdp * zcinc * vmdiff;
                        dfdzv = dfdzv + zdelp;
                        dfdzh = dfdzh + zdelp;
                    }
                    if (jkp <= levs) CK_FLUX(jkp, iaz, inc) = flx;
                }
                if (jkp <= levs) CK_WACT_U64(jkp, iaz) = wmask_out;
                const double fpu_prev = CK_FPU(iaz, jk);
                if (fpu_new > fpu_prev) {
                    fpu_new = fpu_prev;
                    CK_WACT_U64(jk, iaz) = wmask_in | (1ull << 63);
                }
                CK_FPU(iaz, jkp) = fpu_new;
                CK_DFDZV(iaz, jk) = dfdzv;
                CK_DFDZH(iaz, jk) = dfdzh;
            }
            double sabs = 0.0;
            for (int iaz = 1; iaz <= nazd; ++iaz) sabs = sabs + fabs(CK_DFDZH(iaz, jk));
            const double tx1 = sabs / BN2(jk).v;
            const double ze1 = (KC_DKED_MIN > tx1) ? KC_DKED_MIN : tx1;
            const double ze2 = (KC_DKED_MAX < ze1) ? KC_DKED_MAX : ze1;
            CK_VUEFF(jkp) = ze2 + CK_VUEFF(jkp);
        }

        // =====================================================================
        // PHASE 3a FORWARD: Post-wave tendencies -> diffusion setup (on tape above mark1)
        // =====================================================================
        for (int jk = ksrc; jk <= ktop; ++jk) {
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                ad_t vf = drag_ad_ckpt::ckpt_var(_ad_tape, CK_FPU(iaz, jk));
                FPU(iaz, jk) = vf;
                CK_IDX_SLOT(0, iaz, jk) = vf.idx;
            }
        }
        for (int jk = ksrc; jk <= levs; ++jk) {
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                ad_t vv = drag_ad_ckpt::ckpt_var(_ad_tape, CK_DFDZV(iaz, jk));
                ad_t vh = drag_ad_ckpt::ckpt_var(_ad_tape, CK_DFDZH(iaz, jk));
                DFDZV(iaz, jk) = vv;
                DFDZH(iaz, jk) = vh;
                CK_IDX_SLOT(1, iaz, jk) = vv.idx;
                CK_IDX_SLOT(2, iaz, jk) = vh.idx;
            }
        }
        for (int k = 1; k <= levs; ++k) {
            L_PDUDT(k) = ad_t(0.0);
            L_PDVDT(k) = ad_t(0.0);
            L_PDTDT(k) = ad_t(0.0);
            L_DKED(k) = ad_t(0.0);
        }
        for (int jk = ksrc; jk <= levs; ++jk) {
            TAUX(jk) = ad_t(0.0);
            TAUY(jk) = ad_t(0.0);
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                TAUX(jk) = TAUX(jk) + FPU(iaz, jk) * zcosang[iaz - 1];
                TAUY(jk) = TAUY(jk) + FPU(iaz, jk) * zsinang[iaz - 1];
                L_PDTDT(jk) = L_PDTDT(jk) + DFDZV(iaz, jk);
                L_DKED(jk) = L_DKED(jk) + DFDZH(iaz, jk);
            }
        }
        {
            TAUX(ktop) = ad_t(0.0);
            TAUY(ktop) = ad_t(0.0);
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                TAUX(ktop) = TAUX(ktop) + FPU(iaz, ktop) * zcosang[iaz - 1];
                TAUY(ktop) = TAUY(ktop) + FPU(iaz, ktop) * zsinang[iaz - 1];
            }
        }
        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            const ad_t zdelp = WRK3(jk) * KC_GW_EFF;
            ad_t ze1 = (TAUX(jkp) - TAUX(jk)) * zdelp;
            ad_t ze2 = (TAUY(jkp) - TAUY(jk)) * zdelp;
            if (fabs(ze1.v) >= KC_MAXDUDT) ze1 = copysign(ad_t(KC_MAXDUDT), ze1);
            if (fabs(ze2.v) >= KC_MAXDUDT) ze2 = copysign(ad_t(KC_MAXDUDT), ze2);
            L_PDUDT(jk) = -ze1;
            L_PDVDT(jk) = -ze2;
            L_PDTDT(jk) = L_PDTDT(jk) * KC_GW_EFF;
            const ad_t h2 = L_PDTDT(jk);
            if (fabs(h2.v) >= KC_MAX_EPS) L_PDTDT(jk) = copysign(ad_t(KC_MAX_EPS), h2);
            L_DKED(jk) = L_DKED(jk) / BN2(jk);
            const ad_t d1 = fmaxr(ad_t(KC_DKED_MIN), L_DKED(jk));
            L_DKED(jk) = fminr(ad_t(KC_DKED_MAX), d1);
            QMID(jk) = L_PDTDT(jk);
        }
        for (int k = 1; k <= levs; ++k) DKTUR(k) = L_DKED(k);
        for (int jk = ksrc; jk <= levs - 1; ++jk)
            ADIF(jk) = 0.25 * (DKTUR(jk - 1) + DKTUR(jk + 1)) + 0.5 * DKTUR(jk);
        for (int jk = ksrc; jk <= levs - 1; ++jk) DKTUR(jk) = ADIF(jk);
        DKTUR(levs) = 0.5 * (L_DKED(levs) + L_DKED(levs - 1));
        DKTUR(levs + 1) = DKTUR(levs);
        for (int jk = ksrc; jk <= levs + 1; ++jk) {
            const ad_t ze1 = 0.5 * (DKTUR(jk) + DKTUR(jk - 1));
            KVINT(jk) = ze1;
            KTINT(jk) = ze1 * KC_IPR_KTGW;
        }
        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const ad_t ze2 = QMID(jk) + DKTUR(jk) * AKT(jk) + KC_GRAV * (KTINT(jk + 1) - KTINT(jk)) / DZ_METI(jk);
            QMID(jk) = ze2;
            if (fabs(ze2.v) >= KC_MAX_EPS) QMID(jk) = copysign(ad_t(KC_MAX_EPS), ze2);
            L_PDTDT(jk) = QMID(jk) * KC_RCPD;
            L_DKED(jk) = DKTUR(jk);
        }
        for (int k = km2; k <= levs; ++k) {
            const size_t ik = (size_t)(k - 1) * nc + j;
            UOLD(k) = um[ik] + L_PDUDT(k) * dtp;
            VOLD(k) = vm[ik] + L_PDVDT(k) * dtp;
            TOLD(k) = tm[ik] + L_PDTDT(k) * dtp;
        }
        for (int k = km2; k <= levs; ++k) DKTUR(k) = ad_t(KC_DKED_MIN);
        for (int jk = km1; jk <= levs; ++jk) {
            const size_t ik = (size_t)(jk - 1) * nc + j;
            const size_t ikm = (size_t)(jk - 2) * nc + j;
            const ad_t uz = UOLD(jk) - UOLD(jk - 1);
            const ad_t vz = VOLD(jk) - VOLD(jk - 1);
            const ad_t ze1 = DZ_MET(jk);
            const ad_t zdelm = 1. / ze1;
            const ad_t tvc = TOLD(jk) * (1. + KC_FV * qm[ik]);
            const ad_t tvm = TOLD(jk - 1) * (1. + KC_FV * qm[ikm]);
            const ad_t zt = 2.0 / (tvc + tvm);
            const ad_t shr2 = fmaxr(uz * uz + vz * vz, ad_t(KC_DW2MIN)) * zdelm * zdelm;
            ad_t b2 = KC_GRAV2CPD * zt * (1.0 + KC_RCPDL * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, ad_t(KC_BNV2MAX)), ad_t(KC_BNV2MIN));
            const ad_t zmetk = zmet[ik] * KC_RH4;
            const ad_t zgrow = exp(zmetk);
            const ad_t ritur = b2 / shr2;
            const ad_t ww = 1. / (1. + 5. * ritur);
            const ad_t ze2 = fminr(KC_SC2 * zgrow, 4. * ze1 * ze1);
            const ad_t kamp = sqrt(shr2) * ze2 * ww * ww;
            const ad_t ktur = fminr(fmaxr(kamp, ad_t(KC_DKED_MIN)), ad_t(KC_DKED_MAX));
            DKTUR(jk) = ktur;
            L_DKED(jk) = L_DKED(jk) + ktur;
        }
        for (int jk = ksrc; jk <= levs; ++jk) {
            const ad_t ze1 = fminr(0.5 * (DKTUR(jk) + DKTUR(jk - 1)), ad_t(dturb_max));
            KVINT(jk) = KVINT(jk) + ze1;
        }
        KVINT(km1) = KVINT(ksrc);
        KVINT(ktop) = KVINT(levs);
        ad_t dzmetm = 1. / DZ_MET(km1);
        for (int jk = km1; jk <= levs; ++jk) { ADIF(jk) = ad_t(0.); CDIF(jk) = ad_t(0.); }
        int nstab = 1;
        bool nstab_seen = false;
        for (int jk = km1; jk <= levs - 1; ++jk) {
            const ad_t dzmetp = 1. / DZ_MET(jk + 1);
            const ad_t dzmetf = 1. / (DZ_METI(jk) * RHOMID(jk));
            const ad_t ktur = KVINT(jk) * RHOINT(jk) * dzmetf;
            const ad_t kturp = KVINT(jk + 1) * RHOINT(jk + 1) * dzmetf;
            ADIF(jk) = ktur * dzmetm;
            CDIF(jk) = kturp * dzmetp;
            const ad_t ApC = ADIF(jk) + CDIF(jk);
            ACDIF(jk) = ApC;
            const double ww_v = ApC.v * iPr_max;
            int an = (rdtp < ww_v) ? ((int)floor(ww_v * dtp) + 1) : 1;
            if (jk >= ksrc) {
                if (!nstab_seen || an > nstab) nstab = an;
                nstab_seen = true;
            }
            dzmetm = dzmetp;
        }
        const double dtdif_v = dtp / ((double)nstab);
        const double ze1d_v = 1. / dtdif_v;

        const uint32_t mark3a = _ad_tape.n_nodes;
        if (mark3a > _local_peak) _local_peak = mark3a;

        // =====================================================================
        // PHASE 3b FORWARD: Explicit nstab diffusion (passive double, 0 tape nodes!)
        // =====================================================================
        for (int k = km2; k <= levs; ++k) {
            DIFF_U0(0, k) = UOLD(k).v; DIFF_CUR(0, k) = UOLD(k).v;
            DIFF_U0(1, k) = VOLD(k).v; DIFF_CUR(1, k) = VOLD(k).v;
            DIFF_U0(2, k) = TOLD(k).v; DIFF_CUR(2, k) = TOLD(k).v;
        }
        for (int k = ksrc; k <= levs - 1; ++k) {
            DIFF_COEF(0, k) = ADIF(k).v;
            DIFF_COEF(1, k) = CDIF(k).v;
            DIFF_COEF(2, k) = ACDIF(k).v;
        }
        const int max_ck = 8;
        const int dstep = (nstab <= max_ck) ? 1 : ((nstab + max_ck - 1) / max_ck);
        for (int ist = 0; ist < nstab; ++ist) {
            if (ist % dstep == 0) {
                const int slot = ist / dstep;
                for (int k = km1; k <= levs; ++k) {
                    DIFF_CKPT(slot, 0, k) = DIFF_CUR(0, k);
                    DIFF_CKPT(slot, 1, k) = DIFF_CUR(1, k);
                    DIFF_CKPT(slot, 2, k) = DIFF_CUR(2, k);
                }
            }
            for (int k = ksrc; k <= levs - 1; ++k) {
                const double adif_k = DIFF_COEF(0, k), cdif_k = DIFF_COEF(1, k), acdif_k = DIFF_COEF(2, k);
                const double Bdif = ze1d_v - acdif_k;
                const double Bt_dif = ze1d_v - acdif_k * KC_IPR_KTGW;
                DIFF_NADJ(0, k) = (DIFF_CUR(0, k) * Bdif + DIFF_CUR(0, k - 1) * adif_k + DIFF_CUR(0, k + 1) * cdif_k) * dtdif_v;
                DIFF_NADJ(1, k) = (DIFF_CUR(1, k) * Bdif + DIFF_CUR(1, k - 1) * adif_k + DIFF_CUR(1, k + 1) * cdif_k) * dtdif_v;
                DIFF_NADJ(2, k) = (DIFF_CUR(2, k) * Bt_dif + (DIFF_CUR(2, k - 1) * adif_k + DIFF_CUR(2, k + 1) * cdif_k) * KC_IPR_KTGW) * dtdif_v;
            }
            for (int k = ksrc; k <= levs - 1; ++k) {
                DIFF_CUR(0, k) = DIFF_NADJ(0, k);
                DIFF_CUR(1, k) = DIFF_NADJ(1, k);
                DIFF_CUR(2, k) = DIFF_NADJ(2, k);
            }
            DIFF_CUR(0, levs) = DIFF_CUR(0, levs - 1);
            DIFF_CUR(1, levs) = DIFF_CUR(1, levs - 1);
            DIFF_CUR(2, levs) = DIFF_CUR(2, levs - 1);
        }

        // =====================================================================
        // PHASE 3c FORWARD + REVERSE: Final tendencies (on tape above mark3a)
        // =====================================================================
        for (int k = km1; k <= levs; ++k) {
            UNEW(k) = drag_ad_ckpt::ckpt_var(_ad_tape, DIFF_CUR(0, k));
            VNEW(k) = drag_ad_ckpt::ckpt_var(_ad_tape, DIFF_CUR(1, k));
            TNEW(k) = drag_ad_ckpt::ckpt_var(_ad_tape, DIFF_CUR(2, k));
        }
        for (int k = ksrc; k <= levs - 1; ++k) {
            const size_t ik = (size_t)(k - 1) * nc + j;
            ad_t ze2 = rdtp * (UNEW(k) - um[ik]);
            ad_t ze1 = rdtp * (VNEW(k) - vm[ik]);
            ad_t tfin = rdtp * (TNEW(k) - tm[ik]);
            if (fabs(tfin.v) >= KC_MAXDTDT) tfin = copysign(ad_t(KC_MAXDTDT), tfin);
            if (fabs(ze1.v) >= KC_MAXDUDT) ze1 = copysign(ad_t(KC_MAXDUDT), ze1);
            if (fabs(ze2.v) >= KC_MAXDUDT) ze2 = copysign(ad_t(KC_MAXDUDT), ze2);
            const ad_t uz = UNEW(k + 1) - UNEW(k - 1);
            const ad_t vz = VNEW(k + 1) - VNEW(k - 1);
            const ad_t zz = 1. / (DZ_MET(k + 1) + DZ_MET(k));
            const ad_t mf_diss_heat = KC_RCPD * KVINT(k) * (uz * uz + vz * vz) * zz * zz;
            tfin = tfin + mf_diss_heat;
            if (_ad_v_pdudt) _ad_v_pdudt[ik] = ze2.v;
            if (_ad_v_pdvdt) _ad_v_pdvdt[ik] = ze1.v;
            if (_ad_v_pdtdt) _ad_v_pdtdt[ik] = tfin.v;
            if (_ad_gy_pdudt) _ad_tape.seed(ze2.idx, _ad_gy_pdudt[ik]);
            if (_ad_gy_pdvdt) _ad_tape.seed(ze1.idx, _ad_gy_pdvdt[ik]);
            if (_ad_gy_pdtdt) _ad_tape.seed(tfin.idx, _ad_gy_pdtdt[ik]);
        }
        drag_ad_ckpt::sweep_to(_ad_tape, mark3a, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
        DIFF_ADJ(0, km2) = 0.0; DIFF_ADJ(1, km2) = 0.0; DIFF_ADJ(2, km2) = 0.0;
        for (int k = km1; k <= levs; ++k) {
            DIFF_ADJ(0, k) = drag_ad_ckpt::read_adj(_ad_tape, UNEW(k).idx);
            DIFF_ADJ(1, k) = drag_ad_ckpt::read_adj(_ad_tape, VNEW(k).idx);
            DIFF_ADJ(2, k) = drag_ad_ckpt::read_adj(_ad_tape, TNEW(k).idx);
        }
        _ad_tape.n_nodes = mark3a;

        // =====================================================================
        // PHASE 3b REVERSE: Analytical exact transpose of nstab diffusion (0 tape nodes!)
        // =====================================================================
        for (int k = ksrc; k <= levs - 1; ++k) {
            DIFF_GC(0, k) = 0.0; DIFF_GC(1, k) = 0.0; DIFF_GC(2, k) = 0.0;
        }
        for (int ist = nstab - 1; ist >= 0; --ist) {
            const int slot = ist / dstep;
            const int s0 = slot * dstep;
            for (int k = km1; k <= levs; ++k) {
                DIFF_CUR(0, k) = DIFF_CKPT(slot, 0, k);
                DIFF_CUR(1, k) = DIFF_CKPT(slot, 1, k);
                DIFF_CUR(2, k) = DIFF_CKPT(slot, 2, k);
            }
            for (int r = s0; r < ist; ++r) {
                for (int k = ksrc; k <= levs - 1; ++k) {
                    const double adif_k = DIFF_COEF(0, k), cdif_k = DIFF_COEF(1, k), acdif_k = DIFF_COEF(2, k);
                    const double Bdif = ze1d_v - acdif_k;
                    const double Bt_dif = ze1d_v - acdif_k * KC_IPR_KTGW;
                    DIFF_NADJ(0, k) = (DIFF_CUR(0, k) * Bdif + DIFF_CUR(0, k - 1) * adif_k + DIFF_CUR(0, k + 1) * cdif_k) * dtdif_v;
                    DIFF_NADJ(1, k) = (DIFF_CUR(1, k) * Bdif + DIFF_CUR(1, k - 1) * adif_k + DIFF_CUR(1, k + 1) * cdif_k) * dtdif_v;
                    DIFF_NADJ(2, k) = (DIFF_CUR(2, k) * Bt_dif + (DIFF_CUR(2, k - 1) * adif_k + DIFF_CUR(2, k + 1) * cdif_k) * KC_IPR_KTGW) * dtdif_v;
                }
                for (int k = ksrc; k <= levs - 1; ++k) {
                    DIFF_CUR(0, k) = DIFF_NADJ(0, k);
                    DIFF_CUR(1, k) = DIFF_NADJ(1, k);
                    DIFF_CUR(2, k) = DIFF_NADJ(2, k);
                }
                DIFF_CUR(0, levs) = DIFF_CUR(0, levs - 1);
                DIFF_CUR(1, levs) = DIFF_CUR(1, levs - 1);
                DIFF_CUR(2, levs) = DIFF_CUR(2, levs - 1);
            }
            for (int comp = 0; comp < 3; ++comp) {
                DIFF_ADJ(comp, levs - 1) += DIFF_ADJ(comp, levs);
                DIFF_ADJ(comp, levs) = 0.0;
                DIFF_NADJ(comp, km1) = DIFF_ADJ(comp, km1);
                for (int k = ksrc; k <= levs; ++k) DIFF_NADJ(comp, k) = 0.0;
            }
            for (int k = ksrc; k <= levs - 1; ++k) {
                const double gu = DIFF_ADJ(0, k) * dtdif_v;
                const double gv = DIFF_ADJ(1, k) * dtdif_v;
                const double gt = DIFF_ADJ(2, k) * dtdif_v;
                const double adif_k = DIFF_COEF(0, k), cdif_k = DIFF_COEF(1, k), acdif_k = DIFF_COEF(2, k);
                const double Bdif = ze1d_v - acdif_k;
                const double Bt_dif = ze1d_v - acdif_k * KC_IPR_KTGW;
                DIFF_NADJ(0, k)     += gu * Bdif;
                DIFF_NADJ(0, k - 1) += gu * adif_k;
                DIFF_NADJ(0, k + 1) += gu * cdif_k;
                DIFF_NADJ(1, k)     += gv * Bdif;
                DIFF_NADJ(1, k - 1) += gv * adif_k;
                DIFF_NADJ(1, k + 1) += gv * cdif_k;
                DIFF_NADJ(2, k)     += gt * Bt_dif;
                DIFF_NADJ(2, k - 1) += gt * adif_k * KC_IPR_KTGW;
                DIFF_NADJ(2, k + 1) += gt * cdif_k * KC_IPR_KTGW;
                DIFF_GC(0, k) += gu * DIFF_CUR(0, k - 1) + gv * DIFF_CUR(1, k - 1) + gt * DIFF_CUR(2, k - 1) * KC_IPR_KTGW;
                DIFF_GC(1, k) += gu * DIFF_CUR(0, k + 1) + gv * DIFF_CUR(1, k + 1) + gt * DIFF_CUR(2, k + 1) * KC_IPR_KTGW;
                DIFF_GC(2, k) -= gu * DIFF_CUR(0, k)     + gv * DIFF_CUR(1, k)     + gt * DIFF_CUR(2, k)     * KC_IPR_KTGW;
            }
            for (int comp = 0; comp < 3; ++comp)
                for (int k = km1; k <= levs; ++k) DIFF_ADJ(comp, k) = DIFF_NADJ(comp, k);
        }
        for (int k = km1; k <= levs; ++k) {
            _ad_tape.seed(UOLD(k).idx, DIFF_ADJ(0, k));
            _ad_tape.seed(VOLD(k).idx, DIFF_ADJ(1, k));
            _ad_tape.seed(TOLD(k).idx, DIFF_ADJ(2, k));
        }
        for (int k = ksrc; k <= levs - 1; ++k) {
            _ad_tape.seed(ADIF(k).idx, DIFF_GC(0, k));
            _ad_tape.seed(CDIF(k).idx, DIFF_GC(1, k));
            _ad_tape.seed(ACDIF(k).idx, DIFF_GC(2, k));
        }

        // =====================================================================
        // PHASE 3a REVERSE: Seed remaining outputs (dked[1..levs], pd*dt[levs]) & sweep to mark1
        // =====================================================================
        for (int k = 1; k <= levs; ++k) {
            const size_t ik = (size_t)(k - 1) * nc + j;
            if (_ad_v_dked) _ad_v_dked[ik] = L_DKED(k).v;
            if (_ad_gy_dked) _ad_tape.seed(L_DKED(k).idx, _ad_gy_dked[ik]);
            if (k < ksrc) {
                if (_ad_v_pdudt) _ad_v_pdudt[ik] = 0.0;
                if (_ad_v_pdvdt) _ad_v_pdvdt[ik] = 0.0;
                if (_ad_v_pdtdt) _ad_v_pdtdt[ik] = 0.0;
            }
        }
        {
            const size_t ik = (size_t)(levs - 1) * nc + j;
            if (_ad_v_pdudt) _ad_v_pdudt[ik] = L_PDUDT(levs).v;
            if (_ad_v_pdvdt) _ad_v_pdvdt[ik] = L_PDVDT(levs).v;
            if (_ad_v_pdtdt) _ad_v_pdtdt[ik] = L_PDTDT(levs).v;
            if (_ad_gy_pdudt) _ad_tape.seed(L_PDUDT(levs).idx, _ad_gy_pdudt[ik]);
            if (_ad_gy_pdvdt) _ad_tape.seed(L_PDVDT(levs).idx, _ad_gy_pdvdt[ik]);
            if (_ad_gy_pdtdt) _ad_tape.seed(L_PDTDT(levs).idx, _ad_gy_pdtdt[ik]);
        }
        drag_ad_ckpt::sweep_to(_ad_tape, mark1, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
        for (int jk = ksrc; jk <= ktop; ++jk)
            for (int iaz = 1; iaz <= nazd; ++iaz)
                ADJ_FPU(iaz, jk) = drag_ad_ckpt::read_adj(_ad_tape, CK_IDX_SLOT(0, iaz, jk));
        for (int jk = ksrc; jk <= levs; ++jk)
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                ADJ_DFDZV(iaz, jk) = drag_ad_ckpt::read_adj(_ad_tape, CK_IDX_SLOT(1, iaz, jk));
                ADJ_DFDZH(iaz, jk) = drag_ad_ckpt::read_adj(_ad_tape, CK_IDX_SLOT(2, iaz, jk));
            }
        _ad_tape.n_nodes = mark1;

        // =====================================================================
        // PHASE 2 REVERSE: Exact analytical reverse in pure double registers (0 tape nodes!)
        // Eliminates ~96,000 tape pushes and ~192 partial sweeps!
        // =====================================================================
        for (int iaz = 1; iaz <= nazd; ++iaz)
            for (int inc = 1; inc <= nwav; ++inc) ADJ_FLUX(iaz, inc) = 0.0;
        for (int jk = ksrc; jk <= ktop; ++jk) ADJ_VUEFF(jk) = 0.0;

        for (int jk = levs; jk >= ksrc; --jk) {
            const int jkp = jk + 1;
            const double g_vu = ADJ_VUEFF(jkp);
            if (g_vu != 0.0) {
                _ad_tape.seed(VUEFF(jkp).idx, g_vu);
                double sabs = 0.0;
                for (int iaz = 1; iaz <= nazd; ++iaz) sabs = sabs + fabs(CK_DFDZH(iaz, jk));
                const double bn2_v = BN2(jk).v;
                const double tx1 = sabs / bn2_v;
                if (!(KC_DKED_MIN > tx1) && !(KC_DKED_MAX < tx1)) {
                    const double g_sabs = g_vu / bn2_v;
                    _ad_tape.seed(BN2(jk).idx, -g_vu * sabs / (bn2_v * bn2_v));
                    for (int iaz = 1; iaz <= nazd; ++iaz) {
                        const double dv = CK_DFDZH(iaz, jk);
                        if (dv > 0.0) ADJ_DFDZH(iaz, jk) += g_sabs;
                        else if (dv < 0.0) ADJ_DFDZH(iaz, jk) -= g_sabs;
                    }
                }
            }

            const double bn2_jkp = BN2(jkp).v;
            const double vueff_jk = CK_VUEFF(jk);
            const double vzmet_jk = V_ZMET(jk).v;
            const double fden_jkp = FDEN_BN(jkp).v;
            const double dzmeti_jk = DZ_METI(jk).v;
            const double wrk3_jk = WRK3(jk).v;
            const double kion_jk = kion[jk - 1];
            const bool do_sponge = (_ad_v_zmeti[(size_t)(jkp - 1) * nc + j] >= zsp_gw);

            double acc_g_bn2_jkp = 0.0;
            double acc_g_vueff_jk = 0.0;
            double acc_g_vzmet_jk = 0.0;
            double acc_g_fden_jkp = 0.0;
            double acc_g_dzmi_jk = 0.0;
            double acc_g_wrk3_jk = 0.0;

            for (int iaz = 1; iaz <= nazd; ++iaz) {
                const uint64_t wmask = CK_WACT_U64(jk, iaz);
                const bool fpu_clamped = ((wmask >> 63) & 1ull) != 0ull;
                double g_fpu_eff = 0.0;
                if (fpu_clamped) {
                    ADJ_FPU(iaz, jk) += ADJ_FPU(iaz, jkp);
                } else {
                    g_fpu_eff = ADJ_FPU(iaz, jkp);
                }
                const double g_zdelp = ADJ_DFDZV(iaz, jk) + ADJ_DFDZH(iaz, jk);
                const double umfp = UI(iaz, jkp).v;
                double acc_g_umfp = 0.0;

                for (int inc = 1; inc <= nwav; ++inc) {
                    const bool wact_in = ((wmask >> (inc - 1)) & 1ull) != 0ull;
                    if (!wact_in) {
                        // Wave already inactive entering jk: flx_out = flxm (identity)
                        continue;
                    }
                    const double flxm = CK_FLUX(jk, iaz, inc);
                    const double v_cdp0 = zci[inc - 1] - umfp;
                    const double cdf2 = v_cdp0 * v_cdp0 - c2f2;
                    if (v_cdp0 <= ucrit_max || cdf2 <= 0.0) {
                        ADJ_FLUX(iaz, inc) = 0.0;
                        continue;
                    }
                    const double v_wdp0 = KC_V_KXW * v_cdp0;
                    const double kzw2 = (bn2_jkp - v_wdp0 * v_wdp0) / cdf2;
                    if (kzw2 <= KC_MKZ2MIN) {
                        // Wave deactivated at jk: flx1 = (flxm < 0 ? flxm : 0) -> 0 for flxm >= 0
                        ADJ_FLUX(iaz, inc) = (flxm < 0.0) ? ADJ_FLUX(iaz, inc) : 0.0;
                        continue;
                    }
                    // Active wave forward recomputation in registers
                    const double v_kzw = sqrt(kzw2);
                    const double v_cdp = sqrt(cdf2);
                    const double v_wdp = KC_V_KXW * v_cdp;
                    const double v_wdi0 = kzw2 * vueff_jk + kion_jk;
                    const double v_wdpc0 = sqrt(v_wdp * v_wdp + v_wdi0 * v_wdi0);
                    const double v_kzi0 = v_kzw * v_wdi0 / v_wdpc0;
                    const double ze1_0 = v_kzi0 * vzmet_jk;
                    double expdis;
                    int exp_case;
                    if (ze1_0 >= 1.e-2) {
                        const double ex = exp(-ze1_0);
                        if (ex > 0.01) { expdis = ex; exp_case = 0; }
                        else { expdis = 0.01; exp_case = 1; }
                    } else {
                        expdis = 1. / (1. + ze1_0);
                        exp_case = 2;
                    }
                    const double fdis = flxm * expdis;
                    const double fluxs = fden_jkp * cdf2;
                    const bool use_fluxs = (fdis - fluxs > 0.0);
                    double flx1 = use_fluxs ? fluxs : fdis;
                    const bool clamp_flxm = (flxm - flx1 < 0.0);
                    if (clamp_flxm) flx1 = flxm;

                    double flx2 = flx1;
                    double exp_sp = 1.0, v_wdi_s = 0.0, v_wdpc_s = 1.0, v_kzi_s = 0.0, ze2_s = 0.0;
                    if (do_sponge) {
                        const double mi_sp = 0.5 / dzmeti_jk;
                        ze2_s = v_wdp / v_kzw * mi_sp;
                        v_wdi_s = ze2_s + v_wdi0 * 0.25;
                        v_wdpc_s = sqrt(v_wdp * v_wdp + v_wdi_s * v_wdi_s);
                        v_kzi_s = v_kzw * v_wdi_s / v_wdpc_s;
                        exp_sp = exp(-v_kzi_s * vzmet_jk);
                        flx2 = flx1 * exp_sp;
                    }

                    const double zcinc = zdci[inc - 1];
                    const double d0 = flxm - flx2;
                    const bool pos_diff = (d0 > 0.0);

                    double g_flx2 = ADJ_FLUX(iaz, inc);
                    double g_flxm = 0.0;
                    double g_v_cdp = 0.0;

                    if (pos_diff) {
                        g_flx2 += g_fpu_eff * zcinc;
                        acc_g_wrk3_jk += g_zdelp * (v_cdp * zcinc * d0);
                        g_v_cdp += g_zdelp * (wrk3_jk * zcinc * d0);
                        const double g_vmdiff = g_zdelp * (wrk3_jk * v_cdp * zcinc);
                        g_flxm += g_vmdiff;
                        g_flx2 -= g_vmdiff;
                    } else {
                        g_flxm += g_fpu_eff * zcinc;
                    }

                    double g_flx1 = g_flx2;
                    double g_v_wdp = 0.0, g_v_kzw = 0.0, g_v_wdi0 = 0.0;
                    if (do_sponge) {
                        g_flx1 = g_flx2 * exp_sp;
                        const double g_ze1s = -g_flx2 * flx2;
                        acc_g_vzmet_jk += g_ze1s * v_kzi_s;
                        const double g_kzis = g_ze1s * vzmet_jk;
                        const double inv_ws = 1.0 / v_wdpc_s;
                        const double inv_ws3 = inv_ws * inv_ws * inv_ws;
                        g_v_kzw += g_kzis * (v_wdi_s * inv_ws);
                        const double g_wdis = g_kzis * (v_kzw * v_wdp * v_wdp * inv_ws3);
                        g_v_wdp -= g_kzis * (v_kzw * v_wdi_s * v_wdp * inv_ws3);
                        g_v_wdi0 += g_wdis * 0.25;
                        g_v_wdp += g_wdis * (ze2_s / v_wdp);
                        g_v_kzw -= g_wdis * (ze2_s / v_kzw);
                        acc_g_dzmi_jk -= g_wdis * (ze2_s / dzmeti_jk);
                    }

                    double g_expdis = 0.0, g_cdf2 = 0.0;
                    if (clamp_flxm) {
                        g_flxm += g_flx1;
                    } else if (use_fluxs) {
                        acc_g_fden_jkp += g_flx1 * cdf2;
                        g_cdf2 += g_flx1 * fden_jkp;
                    } else {
                        g_flxm += g_flx1 * expdis;
                        g_expdis += g_flx1 * flxm;
                    }

                    if (g_expdis != 0.0 && exp_case != 1) {
                        const double g_ze1 = (exp_case == 0) ? (-g_expdis * expdis) : (-g_expdis * expdis * expdis);
                        acc_g_vzmet_jk += g_ze1 * v_kzi0;
                        const double g_kzi0 = g_ze1 * vzmet_jk;
                        const double inv_w0 = 1.0 / v_wdpc0;
                        const double inv_w03 = inv_w0 * inv_w0 * inv_w0;
                        g_v_kzw += g_kzi0 * (v_wdi0 * inv_w0);
                        g_v_wdi0 += g_kzi0 * (v_kzw * v_wdp * v_wdp * inv_w03);
                        g_v_wdp -= g_kzi0 * (v_kzw * v_wdi0 * v_wdp * inv_w03);
                    }

                    double g_kzw2 = 0.0;
                    if (g_v_wdi0 != 0.0) {
                        g_kzw2 += g_v_wdi0 * vueff_jk;
                        acc_g_vueff_jk += g_v_wdi0 * kzw2;
                    }
                    g_v_cdp += g_v_wdp * KC_V_KXW;
                    g_cdf2 += g_v_cdp * (0.5 / v_cdp);
                    g_kzw2 += g_v_kzw * (0.5 / v_kzw);

                    const double inv_cdf2 = 1.0 / cdf2;
                    acc_g_bn2_jkp += g_kzw2 * inv_cdf2;
                    g_cdf2 -= g_kzw2 * (kzw2 * inv_cdf2);
                    const double g_wdop2 = -g_kzw2 * inv_cdf2;
                    const double g_v_cdp0 = g_cdf2 * (2.0 * v_cdp0) + g_wdop2 * (2.0 * KC_V_KXW * v_wdp0);
                    acc_g_umfp -= g_v_cdp0;
                    ADJ_FLUX(iaz, inc) = g_flxm;
                }
                _ad_tape.seed(UI(iaz, jkp).idx, acc_g_umfp);
            }
            _ad_tape.seed(BN2(jkp).idx, acc_g_bn2_jkp);
            _ad_tape.seed(V_ZMET(jk).idx, acc_g_vzmet_jk);
            _ad_tape.seed(FDEN_BN(jkp).idx, acc_g_fden_jkp);
            _ad_tape.seed(WRK3(jk).idx, acc_g_wrk3_jk);
            if (do_sponge) _ad_tape.seed(DZ_METI(jk).idx, acc_g_dzmi_jk);
            ADJ_VUEFF(jk) += acc_g_vueff_jk;
        }

        // Seed Phase 1 outputs from Phase 2 entry adjoints
        _ad_tape.n_nodes = mark1;
        _ad_tape.seed(VUEFF(ksrc).idx, ADJ_VUEFF(ksrc));
        for (int iaz = 1; iaz <= nazd; ++iaz) {
            _ad_tape.seed(taub_src.idx, ADJ_FPU(iaz, ksrc));
            for (int inc = 1; inc <= nwav; ++inc)
                _ad_tape.seed(FLUX1(inc).idx, ADJ_FLUX(iaz, inc));
        }

        // =====================================================================
        // PHASE 1 REVERSE: Sweep 0 .. mark1 - 1 directly into input gradients
        // =====================================================================
        drag_ad_ckpt::sweep_to(_ad_tape, 0u, _ad_grad_inputs, _ad_use_atomic == 1, _local_peak);
        drag_ad_ckpt::record_peak(_ad_tape, _local_peak);
        _ad_tape.n_nodes = 0u;
        _ad_tape.last_store_node = AD_NONE;
    }
#undef KC_GRAV
#undef KC_FV
#undef KC_RDI
#undef KC_RCPD
#undef KC_GOR
#undef KC_RCPDL
#undef KC_GRAV2CPD
#undef KC_OMEGA2
#undef KC_BNV2MIN
#undef KC_BNV2MAX
#undef KC_DW2MIN
#undef KC_RH4
#undef KC_MKZMIN
#undef KC_MKZ2MIN
#undef KC_V_KXW
#undef KC_RV_KXW
#undef KC_TAU_MIN
#undef KC_TAMP_MPA
#undef KC_ZMS
#undef KC_NSLOPE
#undef KC_GW_EFF
#undef KC_UCRIT
#undef KC_PSRC
#undef KC_MAXDUDT
#undef KC_MAXDTDT
#undef KC_MAX_EPS
#undef KC_DKED_MIN
#undef KC_DKED_MAX
#undef KC_IPR_KTGW
#undef KC_SC2
#undef KC_RAIN_MAX
#undef KC_RAIN_LAT
#undef KC_RAIN_LIM
#undef KC_W_MERRA
#undef KC_W_RAIN
#undef KC_MTAU_RAIN
#undef KC_FT_MIN
#undef KC_FT_MAX
#undef S1
#undef S4
#undef FPU
#undef UI
#undef DFDZV
#undef DFDZH
#undef FLUX1
#undef CK_FLUX
#undef CK_WACT_U64
#undef CK_VUEFF
#undef CK_FPU
#undef CK_DFDZV
#undef CK_DFDZH
#undef ADJ_FPU
#undef ADJ_DFDZV
#undef ADJ_DFDZH
#undef ADJ_FLUX
#undef ADJ_VUEFF
#undef CK_IDX_SLOT
#undef DIFF_U0
#undef DIFF_COEF
#undef DIFF_CKPT
#undef DIFF_CUR
#undef DIFF_ADJ
#undef DIFF_NADJ
#undef DIFF_GC
#undef BN
#undef BN2
#undef RHOINT
#undef UINT_
#undef VINT_
#undef TINT
#undef RHOMID
#undef V_ZMET
#undef VUEFF
#undef FDEN_BN
#undef WRK3
#undef DZ_MET
#undef DZ_METI
#undef AKT
#undef TAUX
#undef TAUY
#undef DKTUR
#undef KVINT
#undef KTINT
#undef UOLD
#undef VOLD
#undef TOLD
#undef UNEW
#undef VNEW
#undef TNEW
#undef ADIF
#undef CDIF
#undef ACDIF
#undef QMID
#undef L_PDUDT
#undef L_PDVDT
#undef L_PDTDT
#undef L_DKED
'''


def optimize_drag_ad(text: str) -> str:
    """Apply deterministic checkpointing & tape-hygiene transform to cuda-ad-gen's ugwpv1_gsldrag_ad.cu."""
    text = _replace_once(
        text,
        '#include "ad_dual_rev.cuh"\n',
        '#include "ad_dual_rev.cuh"\n#include "_drag_ad_ckpt.cuh"\n',
        "include header",
    )

    old_struct = (
        "struct NgwConst {\n"
        "    ad_t grav, rgrav, cpd, rd, fv, rdi, rcpd, gor, rcpdl, grav2cpd, omega2, pi, deg_to_rad;\n"
        "    ad_t bnv2min, bnv2max, dw2min, rhp, rh4, mkzmin, mkz2min;\n"
        "    ad_t v_kxw, rv_kxw, tau_min, tamp_mpa, zms, nslope, gw_eff, ucrit, psrc;\n"
        "    ad_t maxdudt, maxdtdt, max_eps, dked_min, dked_max, iPr_ktgw, sc2;\n"
        "    ad_t rain_max, rain_lat, rain_lim, w_merra, w_nomerra, w_rain, mtau_rain, ft_min, ft_max;\n"
        "};"
    )
    new_struct = old_struct.replace("    ad_t ", "    double ")
    text = _replace_once(text, old_struct, new_struct, "NgwConst passive struct")

    psl_start = '    ad_out_ptr diag2{_ad_v_diag2, _ad_gy_diag2, &_ad_tape};\n\n'
    psl_end = '\n}\n\nextern "C" __global__\nvoid gfs_ugwpv1_ngw_ad('
    _must_contain(text, psl_start, "psl start")
    _must_contain(text, psl_end, "psl end")
    i0 = text.index(psl_start) + len(psl_start)
    i1 = text.index(psl_end, i0)
    psl_orig = text[i0:i1]
    for anc in ("const ad_t coeff_fd = ((ad_t)(6.325e-3));", "const ad_t H_efold = ((ad_t)(1500.));",
                "const ad_t sgmalolev = ((ad_t)(0.5)), plolevmeso = ((ad_t)(70.0)), facmeso = ((ad_t)(0.5));"):
        _must_contain(psl_orig, anc, f"psl anchor {anc}")
    text = text[:i0] + _PSL_BODY_OPT + text[i1:]

    ngw_start = '    ad_out_ptr tau_out{_ad_v_tau_out, _ad_gy_tau_out, &_ad_tape};\n\n'
    ngw_end = '\n}\n'
    _must_contain(text, ngw_start, "ngw start")
    j0 = text.index(ngw_start) + len(ngw_start)
    j1 = text.rindex(ngw_end)
    ngw_orig = text[j0:j1]
    for anc in ("const ad_t zsp_gw = ((ad_t)(106.5e3));", "const ad_t dturb_max = ((ad_t)(100.0));",
                "const ad_t fampqbo = ((ad_t)(1.25))", "const ad_t dtdif = dtp / ((ad_t)(nstab));"):
        _must_contain(ngw_orig, anc, f"ngw anchor {anc}")
    text = text[:j0] + _NGW_BODY_OPT + text[j1:]

    return text
