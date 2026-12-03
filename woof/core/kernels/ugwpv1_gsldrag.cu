// GFS v17 drag (gwd_opt = 2, ugwpv1_gsldrag), on the device: one thread per column.
//
// Copyright 2017, NOAA, UCAR/NCAR CU/CIRES (ccpp-physics, Apache License 2.0).
// Source: https://github.com/ufs-community/ccpp-physics (ufs/dev 8b1a00854f8355ce8860c5081c7e1e3bd5370834),
// physics/GWD/drag_suite.F90 (drag_suite_psl, NOAA-GSL drag suite), physics/GWD/cires_ugwpv1_solv2.F90
// (cires_ugwpv1_ngw_solv2), cires_ugwpv1_triggers.F90 (slat_geos5_2020), cires_ugwpv1_module.F90
// (ngwflux_update), ugwpv1_gsldrag.F90 (the GFS call order).  Rewritten as CUDA for gpuwm; changes are this
// project's, under the same licence (Apache-2.0).  NOAA-GSL physics is also US government code.
//
// Precision: real_t is double (GFS's 64-bit physics, -fdefault-real-8: every literal is double) or float
// (the fast path).  R(x) is a literal in real_t.  Compiled with -fmad=false so the arithmetic is the
// Fortran's operation by operation (gfortran on x86-64 contracts nothing).
//
// Layout: level-major C arrays, lowest level first: mass level k (1-based) of column c is a[(k-1)*nc + c],
// interface k (1..L+1) likewise.  Scratch is per THREAD (not per column): array a, 1-based level k of thread t
// is scr[(a*LP + k)*nthr + t] with LP = L + 2; each thread walks columns c = t, t + nthr, ...
#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real_t;
#define R(x) ((real_t)(x))

#if REAL_IS_DOUBLE
#define X_EXP exp
#define X_LOG log
#define X_SQRT sqrt
#define X_POW pow
#define X_SIN sin
#define X_ATAN2 atan2
#define X_FABS fabs
#define X_COPYSIGN copysign
#else
#define X_EXP expf
#define X_LOG logf
#define X_SQRT sqrtf
#define X_POW powf
#define X_SIN sinf
#define X_ATAN2 atan2f
#define X_FABS fabsf
#define X_COPYSIGN copysignf
#endif

__device__ __forceinline__ real_t fmaxr(real_t a, real_t b) { return (a > b) ? a : b; }  // Fortran MAX(a,b)
__device__ __forceinline__ real_t fminr(real_t a, real_t b) { return (a < b) ? a : b; }  // Fortran MIN(a,b)


// ===========================================================================================================
// drag_suite_psl (drag_suite.F90:1422-2654), gwd_opt_ls = gwd_opt_bl = 1, gsd_diss_ht_opt = 0, spp_gwd = 0,
// rcl = 1, lcap = km.  cdmbgwd is not read by this routine (it is by drag_suite_run only).
// Outputs: dudt, dvdt (added to nothing: written), dusfc, dvsfc, rdxzb; optional component diagnostics
// diag3 (8, L, nc): ls x/y, bl x/y, fd x/y, ss x/y; diag2 (8, nc) the matching
// column integrals dusfc_ls ... dvsfc_fd as ldiag_ugwp forms them.
// Scratch arrays (7): usqj, bnv2, velco, taup, taufb, taud_ls, taud_bl.
// ===========================================================================================================
extern "C" __global__ void gfs_drag_suite_psl(
    int nc, int L, int nthr,
    const real_t *u1, const real_t *v1, const real_t *t1, const real_t *q1,
    const real_t *prsl, const real_t *prslk, const real_t *phil, const real_t *prsi,
    const int *kpbl, const real_t *var, const real_t *oc1, const real_t *oa4, const real_t *ol4,
    const real_t *varss, const real_t *oc1ss, const real_t *oa4ss, const real_t *ol4ss,
    const real_t *elvmax, const real_t *slmsk, const real_t *br1, const real_t *hpbl, const int *vtype,
    const real_t *dx,
    real_t deltim, real_t cst_g, real_t cst_cp, real_t cst_rd, real_t cst_fv, real_t cst_pi, real_t alpha_fd, real_t psl_gwd_dx_factor,
    int do_ls_bl, int do_ss, int do_tofd,
    real_t *dudt, real_t *dvdt, real_t *dtdt, real_t *dusfc, real_t *dvsfc, real_t *rdxzb,
    real_t *diag3, real_t *diag2, real_t *scr)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int LP = L + 2;
    const int km = L, kts = 1;
    const real_t g = cst_g, cp = cst_cp, rd = cst_rd, fv = cst_fv, pi = cst_pi;

    // parameters (drag_suite.F90:1632-1735)
    const real_t dxmin_ss = R(1000.), dxmax_ss = R(12000.);
    const real_t dxmin_ls = R(3000.), dxmax_ls = R(13000.);
    const real_t varmax_ss = R(50.), varmax_fd = R(150.);
    const real_t coeff_fd = R(6.325e-3);
    const real_t ric = R(0.25), dw2min = R(1.), rimin = R(-100.), bnv2min = R(1.0e-5);
    const real_t efmin = R(0.0), efmax = R(10.0), xl = R(4.0e4), gmax = R(1.);
    const real_t veleps = R(1.0), factop = R(0.5), frc = R(1.0), ce = R(0.8), cg = R(1.0);
    const real_t hmt_min = R(50.), oc_min = R(1.0), oc_max = R(10.0);
    const real_t sgmalolev = R(0.5), plolevmeso = R(70.0), facmeso = R(0.5);
    const int kpblmin = 2;
    const int mdir = 8;
    const int nwdir[8] = {6, 7, 5, 8, 2, 3, 1, 4};
    const real_t frmax = R(10.), olmin = R(1.e-5), odmin = R(0.1), odmax = R(10.), cdmin = R(0.0);

    const real_t g_inv = R(1.) / g;
    const real_t rcl = R(1.);
    const real_t rcs = X_SQRT(rcl);
    const real_t cs = R(1.) / X_SQRT(rcl);
    const real_t csg = cs * g;
    const int lcap = km;
    const real_t fdir = R(mdir) / (R(2.0) * pi);
    const real_t invgrcs = R(1.) / g * rcs;
    const int kpblmax = km / 2;
    const real_t rd_inv = R(1.) / rd;
    const real_t g_cp = g / cp;

#define SA(a, k) scr[((size_t)(a) * LP + (k)) * nthr + tid]
#define USQJ(k) SA(0, k)
#define BNV2(k) SA(1, k)
#define VELCO(k) SA(2, k)
#define TAUP(k) SA(3, k)
#define TAUFB(k) SA(4, k)
#define TAUD_LS(k) SA(5, k)
#define TAUD_BL(k) SA(6, k)

    for (int c = tid; c < nc; c += nthr) {
#define M(arr, k) arr[(size_t)((k) - 1) * nc + c]
#define VTJ(k) (M(t1, k) * (R(1.) + fv * M(q1, k)))
#define VTK(k) (VTJ(k) / M(prslk, k))
#define RO(k) (rd_inv * M(prsl, k) / VTJ(k))
#define ZL(k) (M(phil, k) * g_inv)
#define DEL(k) (M(prsi, k) - M(prsi, (k) + 1))
#define OUT(arr, k) arr[(size_t)((k) - 1) * nc + c]
        const real_t xland = (slmsk[c] == R(1.) || slmsk[c] == R(2.)) ? R(1.0) : R(2.0);
        real_t rdxzb_c = R(0.0);
        const real_t dxc = dx[c];
        real_t ls_taper;
        if (dxc >= dxmax_ls) {
            ls_taper = R(1.);
        } else if (dxc <= dxmin_ls) {
            ls_taper = R(0.);
        } else {
            ls_taper = R(0.5) * (X_SIN(pi * (dxc - R(0.5) * (dxmax_ls + dxmin_ls)) / (dxmax_ls - dxmin_ls)) + R(1.));
        }
        const real_t ss_taper = R(1.);
        const real_t var_stoch = var[c], varss_stoch = varss[c];
        const real_t rstoch = R(0.0);
        (void)varmax_ss; (void)varmax_fd; (void)efmin;

        const real_t delx = dxc, dely = dxc;
        real_t dxy4[4], dxy4p[4];
        dxy4[0] = delx;
        dxy4[1] = dely;
        dxy4[2] = X_SQRT(delx * delx + dely * dely);
        dxy4[3] = dxy4[2];
        dxy4p[0] = dxy4[1];
        dxy4p[1] = dxy4[0];
        dxy4p[2] = dxy4[3];
        dxy4p[3] = dxy4[2];
        const real_t cleff = psl_gwd_dx_factor * (delx + dely) * R(0.5);
        const real_t cleff_ss = R(0.1) * fmaxr(dxmax_ss, dxy4[2]);

        int klowtop = 0, kbl = 0;
        real_t xn = R(0.0), yn = R(0.0), ubar = R(0.0), vbar = R(0.0), roll = R(0.0), taub = R(0.0);
        real_t oa = R(0.0), ol = R(0.0), oc = R(0.0), oass = R(0.0), olss = R(0.0), ulow = R(0.0);
        real_t dtfac = R(1.0);
        bool ldrag = false, icrilv = false;
        for (int k = kts; k <= km; ++k) {
            USQJ(k) = R(0.0);
            BNV2(k) = R(0.0);
            TAUP(k) = R(0.0);
            TAUD_LS(k) = R(0.0);
            TAUD_BL(k) = R(0.0);
            OUT(dudt, k) = R(0.);
            OUT(dvdt, k) = R(0.);
            OUT(dtdt, k) = R(0.);
        }
        for (int k = kts; k <= km - 1; ++k) VELCO(k) = R(0.0);
        TAUP(km + 1) = R(0.0);
        real_t xlinv = R(1.0) / xl;
        real_t dusfc_c = R(0.0), dvsfc_c = R(0.0);
        real_t dsfc_ls[2] = {R(0.0), R(0.0)}, dsfc_bl[2] = {R(0.0), R(0.0)};
        real_t dsfc_ss[2] = {R(0.0), R(0.0)}, dsfc_fd[2] = {R(0.0), R(0.0)};
        for (int k = kts; k <= km + 1; ++k) TAUFB(k) = R(0.0);
        real_t href = R(0.0), hmax = R(0.0);
        int komax = 0, kbmax = 0, kblk = 0;
        const bool want3 = diag3 != nullptr;
        if (want3) {
            for (int a = 0; a < 8; ++a)
                for (int k = 1; k <= km; ++k) diag3[((size_t)a * km + (k - 1)) * nc + c] = R(0.0);
        }
#define D3(a, k) diag3[((size_t)(a) * km + ((k) - 1)) * nc + c]

        // reference level: maximum of 2*var and pbl heights
        const real_t zlowtop = (vtype[c] == 15) ? R(1.0) * var_stoch : R(2.0) * var_stoch;
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && ZL(k) >= zlowtop) { klowtop = k + 1; flag = false; }
        }
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && ZL(k) >= elvmax[c]) { komax = k + 1; flag = false; }
        }
        {
            bool flag = true;
            for (int k = kts + 1; k <= km; ++k)
                if (flag && ZL(k) >= elvmax[c] + zlowtop) { kbmax = k + 1; flag = false; }
        }
        hmax = fmaxr(elvmax[c], zlowtop);
        href = fmaxr(hmax, hpbl[c]);
        kbl = (komax > klowtop) ? komax : klowtop;
        kbl = (kbl > kpbl[c]) ? kbl : kpbl[c];
        kbl = (kbl < kpblmax) ? kbl : kpblmax;
        kbl = (kbl > kpblmin) ? kbl : kpblmin;

        const real_t delks = R(1.0) / (M(prsi, 1) - M(prsi, kbl));
        const real_t delks1 = R(1.0) / (M(prsl, 1) - M(prsl, kbl));
        for (int k = kts; k <= kpblmax; ++k) {
            if (k < kbl) {
                const real_t rcsks = rcs * (M(prsi, k) - M(prsi, k + 1)) * delks;
                const real_t rdelks = DEL(k) * delks;
                ubar = ubar + rcsks * M(u1, k);
                vbar = vbar + rcsks * M(v1, k);
                roll = roll + rdelks * RO(k);
            }
        }

        // low-level wind direction
        const real_t wdir = X_ATAN2(ubar, vbar) + pi;
        int idir = ((int)round(fdir * wdir)) % mdir + 1;
        const int nwd = nwdir[idir - 1];
        const int m4 = (nwd - 1) % 4;  // mod(nwd-1,4), 0-based index of the 1-based (mod+1)
        const real_t sgn = R(1 - 2 * ((nwd - 1) / 4));
        oa = sgn * oa4[(size_t)m4 * nc + c];
        ol = fmaxr(ol4[(size_t)m4 * nc + c], olmin);
        oc = fminr(fmaxr(oc1[c], oc_min), oc_max);
        oass = sgn * oa4ss[(size_t)m4 * nc + c];
        olss = ol4ss[(size_t)m4 * nc + c];
        real_t ol4p[4];
        ol4p[0] = ol4[(size_t)1 * nc + c];
        ol4p[1] = ol4[(size_t)0 * nc + c];
        ol4p[2] = ol4[(size_t)3 * nc + c];
        ol4p[3] = ol4[(size_t)2 * nc + c];
        const real_t olp = fmaxr(ol4p[m4], olmin);
        real_t od = olp / ol;
        od = fminr(od, odmax);
        od = fmaxr(od, odmin);
        const real_t dxy = dxy4[m4];
        const real_t dxyp = dxy4p[m4];

        real_t coefm = R(0.), bnv = R(0.), fr = R(0.), rulow = R(0.);
        // ---- large-scale GWD and blocking: base stress
        if (do_ls_bl) {
            if (ls_taper > R(1.E-02)) {
                for (int k = kts; k <= km - 1; ++k) {
                    const real_t ti = R(2.0) / (M(t1, k) + M(t1, k + 1));
                    const real_t rdz = R(1.) / (ZL(k + 1) - ZL(k));
                    const real_t tem1 = M(u1, k) - M(u1, k + 1);
                    const real_t tem2 = M(v1, k) - M(v1, k + 1);
                    const real_t dw2 = rcl * (tem1 * tem1 + tem2 * tem2);
                    const real_t shr2 = fmaxr(dw2, dw2min) * rdz * rdz;
                    const real_t bvf2 = g * (g_cp + rdz * (VTJ(k + 1) - VTJ(k))) * ti;
                    USQJ(k) = fmaxr(bvf2 / shr2, rimin);
                    real_t b2 = R(2.0) * g * rdz * (VTK(k + 1) - VTK(k)) / (VTK(k + 1) + VTK(k));
                    BNV2(k) = fmaxr(b2, bnv2min);
                }
                ulow = fmaxr(X_SQRT(ubar * ubar + vbar * vbar), R(1.0));
                rulow = R(1.) / ulow;
                for (int k = kts; k <= km - 1; ++k) {
                    real_t vc = (R(0.5) * rcs) * ((M(u1, k) + M(u1, k + 1)) * ubar + (M(v1, k) + M(v1, k + 1)) * vbar);
                    vc = vc * rulow;
                    if ((vc < veleps) && (vc > R(0.))) vc = veleps;
                    VELCO(k) = vc;
                }
                ldrag = href <= hmt_min;
                ldrag = ldrag || VELCO(1) <= R(0.);
                for (int k = kpblmin; k <= kpblmax; ++k)
                    if (k < kbl) ldrag = ldrag || VELCO(k) <= R(0.);
                for (int k = kts; k <= kpblmax; ++k)
                    if (k < kbl) ldrag = ldrag || BNV2(k) < R(0.);
                const real_t wtkbj = (M(prsl, 1) - M(prsl, 2)) * delks1;
                BNV2(1) = wtkbj * BNV2(1);
                USQJ(1) = wtkbj * USQJ(1);
                for (int k = kpblmin; k <= kpblmax; ++k) {
                    if (k < kbl) {
                        const real_t rdelks = (M(prsl, k) - M(prsl, k + 1)) * delks1;
                        BNV2(1) = BNV2(1) + BNV2(k) * rdelks;
                        USQJ(1) = USQJ(1) + USQJ(k) * rdelks;
                    }
                }
                ldrag = ldrag || BNV2(1) <= R(0.0);
                ldrag = ldrag || ulow == R(1.0);
                ldrag = ldrag || var_stoch <= R(0.0);
                ldrag = ldrag || xland > R(1.5);
                for (int k = kpblmin; k <= kpblmax; ++k)
                    if (k < kbl) USQJ(k) = USQJ(1);
                if (!ldrag) {
                    bnv = X_SQRT(BNV2(1));
                    fr = bnv * rulow * R(2.) * var_stoch * od;
                    fr = fminr(fr, frmax);
                    xn = ubar * rulow;
                    yn = vbar * rulow;
                }
                if (!ldrag) {
                    real_t efact = X_POW(oa + R(2.), ce * fr / frc);
                    efact = fminr(fmaxr(efact, efmin), efmax);
                    coefm = X_POW(R(1.) + ol, oa + R(1.));
                    xlinv = coefm / cleff;
                    const real_t tem = fr * fr * oc;
                    const real_t gfobnv = gmax * tem / ((tem + cg) * bnv);
                    taub = xlinv * roll * ulow * ulow * ulow * gfobnv * efact;
                } else {
                    taub = R(0.0);
                    xn = R(0.0);
                    yn = R(0.0);
                }
            }
        }

        // ---- small-scale GWD (stable boundary layer)
        if (do_ss) {
            if (ss_taper > R(1.E-02)) {
                real_t tauwavex0 = R(0.), tauwavey0 = R(0.);
                const int kpblc = kpbl[c];
                real_t hpbl2 = hpbl[c] + R(10.);
                int kpbl2 = kpblc;
                const int kvar = 1;
                const int kend = (kpblc > kts + 1) ? kpblc : kts + 1;
                for (int k = kts + 1; k <= kend; ++k) {
                    if (ZL(k) > R(300.)) {
                        kpbl2 = k;
                        if (k == kpblc) hpbl2 = hpbl[c] + R(10.);
                        else hpbl2 = ZL(k) + R(10.);
                        break;
                    }
                }
#define THVX(k) ((M(t1, k) / M(prslk, k)) * (R(1.) + fv * M(q1, k)))
                bool wave = false;
                if ((xland - R(1.5)) <= R(0.) && R(2.) * varss_stoch <= hpbl[c]) {
                    if (br1[c] > R(0.) && THVX(kpbl2) - THVX(kts) > R(0.)) {
                        wave = true;
                        const real_t coefm_ss = X_POW(R(1.) + olss, oass + R(1.));
                        xlinv = coefm_ss / cleff_ss;
                        const real_t govrth = g / (R(0.5) * (THVX(kpbl2) + THVX(kts)));
                        const real_t XNBV = X_SQRT(govrth * (THVX(kpbl2) - THVX(kts)) / hpbl2);
                        if (X_FABS(XNBV / M(u1, kpbl2)) > xlinv) {
                            const real_t var_temp = varss_stoch;
                            const real_t vt2 = R(0.5) * XNBV * xlinv * ((R(2.) * var_temp) * (R(2.) * var_temp)) * RO(kvar);
                            tauwavex0 = vt2 * M(u1, kvar) / (R(1.) + vt2 * deltim);
                            tauwavex0 = tauwavex0 * ss_taper;
                        } else {
                            tauwavex0 = R(0.);
                        }
                        if (X_FABS(XNBV / M(v1, kpbl2)) > xlinv) {
                            const real_t var_temp = varss_stoch;
                            const real_t vt2 = R(0.5) * XNBV * xlinv * ((R(2.) * var_temp) * (R(2.) * var_temp)) * RO(kvar);
                            tauwavey0 = vt2 * M(v1, kvar) / (R(1.) + vt2 * deltim);
                            tauwavey0 = tauwavey0 * ss_taper;
                        } else {
                            tauwavey0 = R(0.);
                        }
                    }
                }
                for (int k = kts; k <= km; ++k) {
                    real_t uw = R(0.), vw = R(0.);
                    if (wave && k <= kpblc) {
                        uw = R(-1.) * tauwavex0 * R(2.) * fmaxr((R(1.) - ZL(k) / hpbl2), R(0.)) / hpbl2;
                        vw = R(-1.) * tauwavey0 * R(2.) * fmaxr((R(1.) - ZL(k) / hpbl2), R(0.)) / hpbl2;
                    }
                    OUT(dudt, k) = OUT(dudt, k) + uw;
                    OUT(dvdt, k) = OUT(dvdt, k) + vw;
                    dusfc_c = dusfc_c + uw * DEL(k);
                    dvsfc_c = dvsfc_c + vw * DEL(k);
                    dsfc_ss[0] = dsfc_ss[0] + uw * DEL(k);
                    dsfc_ss[1] = dsfc_ss[1] + vw * DEL(k);
                    if (want3) { D3(6, k) = uw; D3(7, k) = vw; }
                }
#undef THVX
            }
        }

        // ---- turbulent orographic form drag (Beljaars et al. 2004)
        if (do_tofd) {
            if (ss_taper > R(1.E-02)) {
                const bool land = (xland - R(1.5)) <= R(0.);
                real_t a2 = R(0.);
                if (land) {
                    const real_t var_temp = varss_stoch;
                    const real_t a1 = R(0.00026615161) * (var_temp * var_temp);
                    a2 = a1 * R(0.005363);
                }
                const real_t H_efold = R(1500.);
                for (int k = kts; k <= km; ++k) {
                    real_t uf = R(0.), vf = R(0.);
                    if (land) {
                        const real_t uu = M(u1, k), vv = M(v1, k);
                        const real_t wsp = X_SQRT(uu * uu + vv * vv);
                        const real_t zl = ZL(k);
                        const real_t var_temp = alpha_fd * coeff_fd * X_EXP(-X_POW(zl / H_efold, R(1.5))) * a2
                                                * X_POW(zl, R(-1.2)) * ss_taper;
                        uf = -(var_temp * wsp * uu / (R(1.) + var_temp * deltim * wsp));
                        vf = -(var_temp * wsp * vv / (R(1.) + var_temp * deltim * wsp));
                    }
                    OUT(dudt, k) = OUT(dudt, k) + uf;
                    OUT(dvdt, k) = OUT(dvdt, k) + vf;
                    dusfc_c = dusfc_c + uf * DEL(k);
                    dvsfc_c = dvsfc_c + vf * DEL(k);
                    if (want3) { D3(4, k) = uf; D3(5, k) = vf; }
                    dsfc_fd[0] = dsfc_fd[0] + uf * DEL(k);
                    dsfc_fd[1] = dsfc_fd[1] + vf * DEL(k);
                }
            }
        }

        // ---- large-scale GWD: vertical structure of the stress
        if (do_ls_bl) {
            if (ls_taper > R(1.E-02)) {
                for (int k = kts; k <= kpblmax; ++k)
                    if (k <= kbl) TAUP(k) = taub;
                real_t brvf = R(0.);
                for (int k = kpblmin; k <= km - 1; ++k) {
                    const int kp1 = k + 1;
                    if (k >= kbl) {
                        icrilv = icrilv || (USQJ(k) < ric) || (VELCO(k) <= R(0.0));
                        brvf = fmaxr(BNV2(k), bnv2min);
                        brvf = X_SQRT(brvf);
                    }
                    if (k >= kbl && (!ldrag)) {
                        if (!icrilv && TAUP(k) > R(0.0)) {
                            const real_t temv = R(1.0) / VELCO(k);
                            const real_t tem1 = coefm / dxy * (RO(kp1) + RO(k)) * brvf * VELCO(k) * R(0.5);
                            real_t hd = X_SQRT(TAUP(k) / tem1);
                            const real_t fro = brvf * hd * temv;
                            const real_t tem2 = X_SQRT(USQJ(k));
                            const real_t tem = R(1.) + tem2 * fro;
                            const real_t rim = USQJ(k) * (R(1.) - fro) / (tem * tem);
                            if (rim <= ric) {
                                const real_t temc = R(2.0) + R(1.0) / tem2;
                                hd = VELCO(k) * (R(2.) * X_SQRT(temc) - temc) / brvf;
                                TAUP(kp1) = tem1 * hd * hd;
                            } else {
                                TAUP(kp1) = TAUP(k);
                            }
                        }
                    }
                }
                (void)lcap;
            }
        }

        // ---- blocking
        if (do_ls_bl) {
            bool flag = true;
            real_t zblk = R(0.);
            if (ls_taper > R(1.E-02)) {
                if (!ldrag) {
                    real_t pe = R(0.0), ke = R(0.0);
                    for (int k = km; k >= kpblmin; --k) {
                        if (flag && k <= kbmax) {
                            pe = pe + BNV2(k) * (ZL(kbmax) - ZL(k)) * DEL(k) * g_inv / RO(k);
                            const real_t ru = rcs * M(u1, k), rv_ = rcs * M(v1, k);
                            ke = R(0.5) * (ru * ru + rv_ * rv_);
                            if (pe >= ke && ZL(k) <= hmax) {
                                kblk = k;
                                zblk = ZL(k);
                                rdxzb_c = R(k);
                                flag = false;
                            }
                        }
                    }
                    if (!flag) {
                        const real_t cd = fmaxr(R(2.0) - R(1.0) / od, cdmin);
                        const real_t dmx = fmaxr(dxmax_ls, dxy);
                        TAUFB(kts) = R(0.5) * roll * coefm / (dmx * dmx) * cd * dxyp * olp * zblk * (ulow * ulow);
                        const real_t tautem = TAUFB(kts) / R(kblk - kts);
                        for (int k = kts + 1; k <= kpblmax; ++k)
                            if (k <= kblk) TAUFB(k) = TAUFB(k - 1) - tautem;
                        const real_t tk = TAUP(kblk);
                        for (int k = kts; k <= kpblmax; ++k)
                            if (k <= kblk) TAUP(k) = tk;
                    }
                }
            }
        }

        // ---- deceleration terms
        if (do_ls_bl) {
            if (ls_taper > R(1.E-02)) {
                for (int k = kts; k <= km; ++k) {
                    TAUD_LS(k) = R(1.) * (TAUP(k + 1) - TAUP(k)) * csg / DEL(k);
                    TAUD_BL(k) = R(1.) * (TAUFB(k + 1) - TAUFB(k)) * csg / DEL(k);
                }
                for (int klcap = lcap; klcap <= km; ++klcap) {
                    TAUD_LS(klcap) = TAUD_LS(klcap) * factop;
                    TAUD_BL(klcap) = TAUD_BL(klcap) * factop;
                }
                for (int k = kts; k <= kpblmax - 1; ++k) {
                    if (M(prsi, k) >= sgmalolev * M(prsi, 1)) {
                        if ((TAUD_LS(k) + TAUD_BL(k)) != R(0.))
                            dtfac = fminr(dtfac, X_FABS(VELCO(k) / (deltim * rcs * (TAUD_LS(k) + TAUD_BL(k)))));
                    } else {
                        break;
                    }
                }
                for (int k = kts; k <= km; ++k) {
                    real_t dtfac_meso = R(1.0);
                    if (M(prsl, k) <= plolevmeso) {
                        if (TAUD_LS(k) != R(0.)) {
                            const int kv = (k < km - 1) ? k : km - 1;
                            dtfac_meso = fminr(dtfac_meso, facmeso * X_FABS(VELCO(kv) / (deltim * rcs * TAUD_LS(k))));
                        }
                    }
                    TAUD_LS(k) = TAUD_LS(k) * dtfac * dtfac_meso * ls_taper * (R(1.) - rstoch);
                    TAUD_BL(k) = TAUD_BL(k) * dtfac * ls_taper * (R(1.) - rstoch);
                    const real_t dtaux = TAUD_LS(k) * xn;
                    const real_t dtauy = TAUD_LS(k) * yn;
                    const real_t dtauxb = TAUD_BL(k) * xn;
                    const real_t dtauyb = TAUD_BL(k) * yn;
                    OUT(dudt, k) = dtaux + dtauxb + OUT(dudt, k);
                    OUT(dvdt, k) = dtauy + dtauyb + OUT(dvdt, k);
                    dusfc_c = dusfc_c + TAUD_LS(k) * xn * DEL(k) + TAUD_BL(k) * xn * DEL(k);
                    dvsfc_c = dvsfc_c + TAUD_LS(k) * yn * DEL(k) + TAUD_BL(k) * yn * DEL(k);
                }
                dusfc_c = -(invgrcs)*dusfc_c;
                dvsfc_c = -(invgrcs)*dvsfc_c;
                for (int k = kts; k <= km; ++k) {
                    const real_t ax = TAUD_LS(k) * xn, ay = TAUD_LS(k) * yn;
                    const real_t bx = TAUD_BL(k) * xn, by = TAUD_BL(k) * yn;
                    if (want3) { D3(0, k) = ax; D3(1, k) = ay; D3(2, k) = bx; D3(3, k) = by; }
                    dsfc_ls[0] = dsfc_ls[0] + ax * DEL(k);
                    dsfc_ls[1] = dsfc_ls[1] + ay * DEL(k);
                    dsfc_bl[0] = dsfc_bl[0] + bx * DEL(k);
                    dsfc_bl[1] = dsfc_bl[1] + by * DEL(k);
                }
            }
        }
        dusfc[c] = dusfc_c;
        dvsfc[c] = dvsfc_c;
        rdxzb[c] = rdxzb_c;
        if (diag2 != nullptr) {
            diag2[(size_t)0 * nc + c] = -(invgrcs)*dsfc_ls[0];
            diag2[(size_t)1 * nc + c] = -(invgrcs)*dsfc_ls[1];
            diag2[(size_t)2 * nc + c] = -(invgrcs)*dsfc_bl[0];
            diag2[(size_t)3 * nc + c] = -(invgrcs)*dsfc_bl[1];
            diag2[(size_t)4 * nc + c] = -(invgrcs)*dsfc_fd[0];
            diag2[(size_t)5 * nc + c] = -(invgrcs)*dsfc_fd[1];
            diag2[(size_t)6 * nc + c] = -(invgrcs)*dsfc_ss[0];
            diag2[(size_t)7 * nc + c] = -(invgrcs)*dsfc_ss[1];
        }
#undef D3
#undef M
#undef VTJ
#undef VTK
#undef RO
#undef ZL
#undef DEL
#undef OUT
    }
#undef USQJ
#undef BNV2
#undef VELCO
#undef TAUP
#undef TAUFB
#undef TAUD_LS
#undef TAUD_BL
}

// ===========================================================================================================
// UGWP v1 non-stationary GW drag: slat_geos5_2020 + ngwflux_update + cires_ugwpv1_ngw_solv2 (solver 2,
// knob_ugwp_version 1, doheat 1, dokdis 2, idebug_gwrms 0, ener_norm 0, ener_lsat 0, nstdif 1).
// Static tables come from the launcher (initsolv_wmsdis, init_global_gwdis, computed in binary64 as the Fortran
// does): zci, zdci (nwav), zcosang, zsinang (nazd), kvg, kion (L+1).
// ===========================================================================================================
// The order of kc[] is NGW_CONST_NAMES in ugwpv1_gsldrag.py.
struct NgwConst {
    // ugwp_common
    real_t grav, rgrav, cpd, rd, fv, rdi, rcpd, gor, rcpdl, grav2cpd, omega2, pi, deg_to_rad;
    real_t bnv2min, bnv2max, dw2min, rhp, rh4, mkzmin, mkz2min;
    // ugwp_wmsdis_init / cires_ugwpv1_module
    real_t v_kxw, rv_kxw, tau_min, tamp_mpa, zms, nslope, gw_eff, ucrit, psrc;
    real_t maxdudt, maxdtdt, max_eps, dked_min, dked_max, iPr_ktgw, sc2;
    // ngwflux_update parameters
    real_t rain_max, rain_lat, rain_lim, w_merra, w_nomerra, w_rain, mtau_rain, ft_min, ft_max;
};

extern "C" __global__ void gfs_ugwpv1_ngw(
    int nc, int L, int nthr, int nwav, int nazd,
    const real_t *um, const real_t *vm, const real_t *tm, const real_t *qm,
    const real_t *prsl, const real_t *prslk, const real_t *zmet, const real_t *prsi, const real_t *zmeti,
    const real_t *xlatd, const real_t *sinlat, const real_t *rain,
    const real_t *zci, const real_t *zdci, const real_t *zcosang, const real_t *zsinang,
    const real_t *kvg, const real_t *kion,
    real_t dtp, const real_t *kc,
    real_t *pdudt, real_t *pdvdt, real_t *pdtdt, real_t *dked, real_t *zngw, real_t *tau_out,
    real_t *scr)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthr) return;
    const int levs = L;
    NgwConst k_;
    k_.grav = kc[0];
    k_.rgrav = kc[1];
    k_.cpd = kc[2];
    k_.rd = kc[3];
    k_.fv = kc[4];
    k_.rdi = kc[5];
    k_.rcpd = kc[6];
    k_.gor = kc[7];
    k_.rcpdl = kc[8];
    k_.grav2cpd = kc[9];
    k_.omega2 = kc[10];
    k_.pi = kc[11];
    k_.deg_to_rad = kc[12];
    k_.bnv2min = kc[13];
    k_.bnv2max = kc[14];
    k_.dw2min = kc[15];
    k_.rhp = kc[16];
    k_.rh4 = kc[17];
    k_.mkzmin = kc[18];
    k_.mkz2min = kc[19];
    k_.v_kxw = kc[20];
    k_.rv_kxw = kc[21];
    k_.tau_min = kc[22];
    k_.tamp_mpa = kc[23];
    k_.zms = kc[24];
    k_.nslope = kc[25];
    k_.gw_eff = kc[26];
    k_.ucrit = kc[27];
    k_.psrc = kc[28];
    k_.maxdudt = kc[29];
    k_.maxdtdt = kc[30];
    k_.max_eps = kc[31];
    k_.dked_min = kc[32];
    k_.dked_max = kc[33];
    k_.iPr_ktgw = kc[34];
    k_.sc2 = kc[35];
    k_.rain_max = kc[36];
    k_.rain_lat = kc[37];
    k_.rain_lim = kc[38];
    k_.w_merra = kc[39];
    k_.w_nomerra = kc[40];
    k_.w_rain = kc[41];
    k_.mtau_rain = kc[42];
    k_.ft_min = kc[43];
    k_.ft_max = kc[44];
    const int LP = L + 2;
    const int ktop = levs + 1;
    const real_t zsp_gw = R(106.5e3);
    const real_t dturb_max = R(100.0);
    const real_t linsat2 = R(1.0);
    (void)linsat2;

    const real_t nslope3 = k_.nslope + R(3.0);
    const real_t iPr_max = fmaxr(R(1.0), k_.iPr_ktgw);
    const real_t gipr = k_.grav * k_.iPr_ktgw;
    const real_t rdtp = R(1.) / dtp;

    // 1-D arrays (index 1..L+1), each LP long
    enum { A_BN, A_BN2, A_RHOINT, A_UINT, A_VINT, A_TINT, A_RHOMID, A_VZMET, A_VUEFF, A_FDENBN, A_WRK3, A_DZMET,
           A_DZMETI, A_AKT, A_TAUX, A_TAUY, A_DKTUR, A_KVINT, A_KTINT, A_UOLD, A_VOLD, A_TOLD, A_UNEW, A_VNEW,
           A_TNEW, A_ADIF, A_CDIF, A_ACDIF, A_QMID, A_N1 };
#define S1(a, k) scr[((size_t)(a) * LP + (k)) * nthr + tid]
    // azimuth arrays fpu, ui, dfdz_v, dfdz_heat: (iaz 1..nazd, k)
    const size_t base4 = (size_t)A_N1 * LP;
#define S4(which, iaz, k) scr[(base4 + ((size_t)(which) * nazd + ((iaz) - 1)) * LP + (k)) * nthr + tid]
#define FPU(iaz, k) S4(0, iaz, k)
#define UI(iaz, k) S4(1, iaz, k)
#define DFDZV(iaz, k) S4(2, iaz, k)
#define DFDZH(iaz, k) S4(3, iaz, k)
    const size_t basew = base4 + (size_t)4 * nazd * LP;
#define SW(which, inc, iaz) scr[(basew + (size_t)(which) * nwav * nazd + ((size_t)((iaz) - 1) * nwav + ((inc) - 1))) * nthr + tid]
#define FLUX(inc, iaz) SW(0, inc, iaz)
#define FLUXM(inc, iaz) SW(1, inc, iaz)
#define WACT(inc, iaz) SW(2, inc, iaz)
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

    // Fortran keeps these across loop iterations (and columns); so does this port.
    real_t v_wdi = R(0.), v_wdp = R(0.), v_kzw = R(0.), w1 = R(0.);

    for (int j = tid; j < nc; j += nthr) {
#define C(arr, k) arr[(size_t)((k) - 1) * nc + j]
        // ---- source flux: slat_geos5_2020 then ngwflux_update (ugwpv1_gsldrag.F90:672-685)
        real_t tau_ngw;
        {
            const real_t fampqbo = R(1.25), famp60S = R(1.0), famp60N = R(1.0), famp30 = R(0.25);
            const real_t swid15 = R(12.5), swid60S = R(30.0), swid60N = R(25.0);
            const real_t xl = xlatd[j];
            const real_t latdeg = X_FABS(xl);
            real_t flat_gw = R(0.), tem;
            if (latdeg < R(15.3)) {
                tem = (latdeg - R(3.0)) / swid15;
                flat_gw = fampqbo * X_EXP(-tem * tem);
                if (latdeg <= R(3.0)) flat_gw = fampqbo;
            } else if (latdeg < R(31.0) && latdeg >= R(15.3)) {
                flat_gw = famp30;
            } else if (latdeg < R(60.0) && latdeg >= R(31.0)) {
                tem = (latdeg - R(60.0)) / R(23.0);
                flat_gw = famp60N * X_EXP(-tem * tem);
            } else if (latdeg >= R(60.0)) {
                tem = (latdeg - R(60.0)) / swid60N;
                flat_gw = famp60N * X_EXP(-tem * tem);
            }
            if (xl <= R(-31.0)) {
                if (latdeg < R(60.0) && latdeg >= R(31.0)) {
                    tem = (latdeg - R(60.0)) / R(23.0);
                    flat_gw = famp60S * X_EXP(-tem * tem);
                }
                if (latdeg >= R(60.0)) {
                    tem = (latdeg - R(60.0)) / swid60S;
                    flat_gw = famp60S * X_EXP(-tem * tem);
                }
            }
            tau_ngw = k_.tamp_mpa * flat_gw;
            // ngwflux_update: tau_ddd's weight w_nomerra is 0 in GFS v17, so the limb table never enters.
            real_t tau_3dt = tau_ngw * k_.w_merra + k_.w_nomerra * R(0.);
            const real_t rn = rain[j];
            if (k_.w_rain > R(0.) && rn > R(0.)) {
                const real_t wlat = X_FABS(xl);
                if (wlat <= k_.rain_lat && rn > k_.rain_lim) {
                    const real_t flat_rain = wlat / k_.rain_lat;
                    const real_t rw1 = R(0.75) * flat_rain;
                    const real_t rw2 = R(1.) - rw1;
                    real_t tau_rain = tau_3dt * rw1 + rw2 * k_.mtau_rain * fminr(k_.rain_max, rn) / k_.rain_lim;
                    tau_rain = tau_3dt * (R(1.) - k_.w_rain) + k_.w_rain * tau_rain;
                    if (tau_rain < k_.ft_min * tau_3dt) tau_rain = k_.ft_min * tau_3dt;
                    if (tau_rain > k_.ft_max * tau_3dt) tau_rain = k_.ft_max * tau_3dt;
                    tau_3dt = tau_rain;
                }
            }
            tau_ngw = tau_3dt;
            tau_out[j] = tau_ngw;
        }

        for (int k = 1; k <= levs; ++k) {
            C(pdvdt, k) = R(0.0);
            C(pdudt, k) = R(0.0);
            C(pdtdt, k) = R(0.0);
            C(dked, k) = R(0.0);
        }

        const real_t tx1s = k_.omega2 * sinlat[j] * k_.rv_kxw;
        const real_t cf1 = X_FABS(tx1s);
        const real_t c2f2 = tx1s * tx1s;
        const real_t ucrit_max = fmaxr(k_.ucrit, cf1);

        int k0;
        for (k0 = 1; k0 <= levs; ++k0)
            if (C(prsl, k0) < k_.psrc) break;
        const int ilaunch = (k0 - 1 > 3) ? k0 - 1 : 3;
        const int ksrc = (ilaunch > 3) ? ilaunch : 3;
        zngw[j] = C(zmet, ksrc);
        const int km2 = ksrc - 2, km1 = ksrc - 1;

        const real_t rho_src = C(prsl, ksrc) * k_.rdi / C(tm, ksrc);
        const real_t taub_ch = fmaxr(tau_ngw, k_.tau_min);
        const real_t taub_src_in = taub_ch;

        for (int jk = km2; jk <= levs; ++jk) {
            DZ_METI(jk) = C(zmeti, jk + 1) - C(zmeti, jk);
            DZ_MET(jk) = C(zmet, jk) - ((jk - 1 >= 1) ? C(zmeti, jk - 1) : R(0.));
        }
        real_t zthm = R(0.);
        for (int jk = km1; jk <= levs; ++jk) {
            const real_t tvc = C(tm, jk) * (R(1.) + k_.fv * C(qm, jk));
            const real_t tvm = C(tm, jk - 1) * (R(1.) + k_.fv * C(qm, jk - 1));
            zthm = R(2.0) / (tvc + tvm);
            UINT_(jk) = R(0.5) * (C(um, jk - 1) + C(um, jk));
            VINT_(jk) = R(0.5) * (C(vm, jk - 1) + C(vm, jk));
            TINT(jk) = R(0.5) * (tvc + tvm);
            RHOMID(jk) = C(prsl, jk) * k_.rdi / C(tm, jk);
            RHOINT(jk) = C(prsi, jk) * k_.rdi * zthm;
            const real_t zdelp = DZ_METI(jk);
            V_ZMET(jk) = R(2.) * zdelp;
            const real_t zdelm = R(1.) / DZ_MET(jk);
            real_t b2 = k_.grav2cpd * zthm * (R(1.0) + k_.rcpdl * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, k_.bnv2max), k_.bnv2min);
            BN2(jk) = b2;
            BN(jk) = X_SQRT(b2);
            WRK3(jk) = R(1.) / zdelp / RHOMID(jk);
            const real_t uz = C(um, jk) - C(um, jk - 1);
            const real_t vz = C(vm, jk) - C(vm, jk - 1);
            const real_t shr2 = (fmaxr(uz * uz + vz * vz, k_.dw2min)) * zdelm * zdelm;
            const real_t zmetk = C(zmet, jk) * k_.rh4;
            const real_t zgrow = X_EXP(zmetk);
            const real_t ritur = b2 / shr2;
            const real_t kamp = X_SQRT(shr2) * k_.sc2 * zgrow;
            const real_t ww = R(1.) / (R(1.) + R(5) * ritur);
            const real_t ktur = fminr(fmaxr(kamp * ww * ww, k_.dked_min), k_.dked_max);
            VUEFF(jk) = ktur + kvg[jk - 1];
            AKT(jk) = gipr / tvc;
        }
        {
            const int jk = levs;
            RHOINT(ktop) = R(0.5) * C(prsi, levs) * k_.rdi / C(tm, jk);
            TINT(ktop) = C(tm, jk) * (R(1.) + k_.fv * C(qm, jk));
            UINT_(ktop) = C(um, jk);
            VINT_(ktop) = C(vm, jk);
            V_ZMET(ktop) = V_ZMET(jk);
            VUEFF(ktop) = VUEFF(jk);
            BN2(ktop) = BN2(jk);
            BN(ktop) = BN(jk);
        }
        for (int jk = km1; jk <= levs; ++jk)
            AKT(jk) = -AKT(jk) * (k_.gor + (TINT(jk + 1) - TINT(jk)) / DZ_METI(jk));

        const real_t bvi = BN(ksrc);
        for (int jk = ksrc; jk <= ktop; ++jk) {
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                const real_t zu = zcosang[iaz - 1] * UINT_(jk) + zsinang[iaz - 1] * VINT_(jk);
                UI(iaz, jk) = zu;
            }
        }
        const real_t cstar_src = BN(ksrc) / k_.zms;
        const real_t rstar = R(1.) / cstar_src;
        const real_t rstar2 = rstar * rstar;

        for (int iaz = 1; iaz <= nazd; ++iaz)
            for (int jk = km2; jk <= ktop; ++jk) FPU(iaz, jk) = R(0.);
        for (int inc = 1; inc <= nwav; ++inc) {
            const real_t zcin = zci[inc - 1] * rstar;
            FLUX(inc, 1) = rstar * (zcin * zcin) / (R(1.) + X_POW(zcin, nslope3));
            FPU(1, ksrc) = FPU(1, ksrc) + FLUX(inc, 1) * zdci[inc - 1];
        }
        real_t taub_src = taub_src_in;
        const real_t flux_norm = taub_src / FPU(1, ksrc);
        {
            const real_t ze1 = flux_norm * bvi / RHOINT(ksrc) * rstar * rstar2;
            for (int jk = ksrc; jk <= ktop; ++jk) FDEN_BN(jk) = ze1 * RHOINT(jk) / BN(jk);
        }
        for (int inc = 1; inc <= nwav; ++inc) FLUX(inc, 1) = flux_norm * FLUX(inc, 1);
        for (int iaz = 1; iaz <= nazd; ++iaz) {
            FPU(iaz, ksrc) = taub_src;
            FPU(iaz, km1) = taub_src;
        }
        for (int iaz = 2; iaz <= nazd; ++iaz)
            for (int inc = 1; inc <= nwav; ++inc) FLUX(inc, iaz) = FLUX(inc, 1);
        for (int iaz = 1; iaz <= nazd; ++iaz)
            for (int inc = 1; inc <= nwav; ++inc) WACT(inc, iaz) = R(1.0);

        // ---- vertical loop
        for (int jk = ksrc; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                const real_t umfp = UI(iaz, jkp);
                DFDZV(iaz, jk) = R(0.0);
                DFDZH(iaz, jk) = R(0.0);
                FPU(iaz, jkp) = R(0.0);
                for (int inc = 1; inc <= nwav; ++inc) {
                    FLUXM(inc, iaz) = FLUX(inc, iaz);
                    const real_t zcin = zci[inc - 1];
                    real_t v_cdp = R(0.);
                    if (WACT(inc, iaz) == R(1.0)) {
                        v_cdp = zcin - umfp;
                        const real_t v_cdp2 = v_cdp * v_cdp;
                        const real_t cdf2 = v_cdp2 - c2f2;
                        if (v_cdp <= ucrit_max || cdf2 <= R(0.0)) {
                            WACT(inc, iaz) = R(0.);
                            FLUX(inc, iaz) = R(0.0);
                        } else {
                            v_wdp = k_.v_kxw * v_cdp;
                            const real_t wdop2 = v_wdp * v_wdp;
                            const real_t kzw2 = (BN2(jkp) - wdop2) / cdf2;
                            real_t expdis, fmode;
                            real_t v_wdpc;
                            if (kzw2 > k_.mkz2min) {
                                v_kzw = X_SQRT(kzw2);
                                v_cdp = X_SQRT(cdf2);
                                v_wdp = k_.v_kxw * v_cdp;
                                v_wdi = kzw2 * VUEFF(jk) + kion[jk - 1];
                                v_wdpc = X_SQRT(v_wdp * v_wdp + v_wdi * v_wdi);
                                const real_t v_kzi = v_kzw * v_wdi / v_wdpc;
                                const real_t ze1 = v_kzi * V_ZMET(jk);
                                if (ze1 >= R(1.e-2)) expdis = fmaxr(X_EXP(-ze1), R(0.01));
                                else expdis = R(1.) / (R(1.) + ze1);
                                WACT(inc, iaz) = R(1.0);
                                fmode = FLUX(inc, iaz);
                                w1 = v_wdpc / kzw2 / v_kzw / V_ZMET(jk);
                            } else {
                                expdis = R(1.0);
                                v_kzw = k_.mkzmin;
                                v_cdp = R(0.);
                                WACT(inc, iaz) = R(0.0);
                                fmode = R(0.);
                                w1 = R(0.);
                            }
                            const real_t fdis = fmode * expdis * WACT(inc, iaz);
                            const real_t fluxs = FDEN_BN(jkp) * cdf2 * WACT(inc, iaz);
                            const real_t zdep = fdis - fluxs;
                            if (zdep > R(0.0)) {
                                FLUX(inc, iaz) = fluxs;
                            } else {
                                FLUX(inc, iaz) = fdis;
                            }
                            const real_t dtau = FLUXM(inc, iaz) - FLUX(inc, iaz);
                            if (dtau < R(0)) FLUX(inc, iaz) = FLUXM(inc, iaz);
                            if (C(zmeti, jkp) >= zsp_gw) {
                                const real_t mi_sponge = R(.5) / DZ_METI(jk);
                                const real_t ze2 = v_wdp / v_kzw * mi_sponge;
                                v_wdi = ze2 + v_wdi * R(0.25);
                                v_wdpc = X_SQRT(v_wdp * v_wdp + v_wdi * v_wdi);
                                const real_t v_kzi = v_kzw * v_wdi / v_wdpc;
                                const real_t ze1 = v_kzi * V_ZMET(jk);
                                const real_t exp_sponge = X_EXP(-ze1);
                                FLUX(inc, iaz) = FLUX(inc, iaz) * exp_sponge;
                            }
                        }
                    }
                    if (WACT(inc, iaz) == R(1)) {
                        const real_t zcinc = zdci[inc - 1];
                        real_t vc_zflx_mode = FLUX(inc, iaz);
                        const real_t vmdiff = fmaxr(R(0.), FLUXM(inc, iaz) - vc_zflx_mode);
                        if (vmdiff <= R(0.)) vc_zflx_mode = FLUXM(inc, iaz);
                        const real_t ze1 = vc_zflx_mode * zcinc;
                        FPU(iaz, jkp) = FPU(iaz, jkp) + ze1;
                        const real_t zdelp = WRK3(jk) * v_cdp * zcinc * vmdiff;
                        DFDZV(iaz, jk) = DFDZV(iaz, jk) + zdelp;
                        DFDZH(iaz, jk) = DFDZH(iaz, jk) + zdelp;
                    }
                }
                const real_t ze1 = FPU(iaz, jk);
                if (FPU(iaz, jkp) > ze1) FPU(iaz, jkp) = ze1;
            }
            real_t sabs = R(0.);
            for (int iaz = 1; iaz <= nazd; ++iaz) sabs = sabs + X_FABS(DFDZH(iaz, jk));
            const real_t tx1 = sabs / BN2(jk);
            const real_t ze1 = fmaxr(k_.dked_min, tx1);
            const real_t ze2 = fminr(k_.dked_max, ze1);
            VUEFF(jkp) = ze2 + VUEFF(jkp);
        }

        for (int jk = ksrc; jk <= levs; ++jk) {
            TAUX(jk) = R(0.0);
            TAUY(jk) = R(0.0);
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                TAUX(jk) = TAUX(jk) + FPU(iaz, jk) * zcosang[iaz - 1];
                TAUY(jk) = TAUY(jk) + FPU(iaz, jk) * zsinang[iaz - 1];
                C(pdtdt, jk) = C(pdtdt, jk) + DFDZV(iaz, jk);
                C(dked, jk) = C(dked, jk) + DFDZH(iaz, jk);
            }
        }
        {
            const int jk = ktop;
            TAUX(jk) = R(0.);
            TAUY(jk) = R(0.);
            for (int iaz = 1; iaz <= nazd; ++iaz) {
                TAUX(jk) = TAUX(jk) + FPU(iaz, jk) * zcosang[iaz - 1];
                TAUY(jk) = TAUY(jk) + FPU(iaz, jk) * zsinang[iaz - 1];
            }
        }
        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const int jkp = jk + 1;
            const real_t zdelp = WRK3(jk) * k_.gw_eff;
            real_t ze1 = (TAUX(jkp) - TAUX(jk)) * zdelp;
            real_t ze2 = (TAUY(jkp) - TAUY(jk)) * zdelp;
            if (X_FABS(ze1) >= k_.maxdudt) ze1 = X_COPYSIGN(k_.maxdudt, ze1);
            if (X_FABS(ze2) >= k_.maxdudt) ze2 = X_COPYSIGN(k_.maxdudt, ze2);
            C(pdudt, jk) = -ze1;
            C(pdvdt, jk) = -ze2;
            // knob_ugwp_doheat == 1
            C(pdtdt, jk) = C(pdtdt, jk) * k_.gw_eff;
            const real_t h2 = C(pdtdt, jk);
            if (X_FABS(h2) >= k_.max_eps) C(pdtdt, jk) = X_COPYSIGN(k_.max_eps, h2);
            C(dked, jk) = C(dked, jk) / BN2(jk);
            const real_t d1 = fmaxr(k_.dked_min, C(dked, jk));
            C(dked, jk) = fminr(k_.dked_max, d1);
            QMID(jk) = C(pdtdt, jk);
        }

        for (int k = 1; k <= levs; ++k) DKTUR(k) = C(dked, k);
        // nstdif = 1: one 1-2-1 pass
        for (int jk = ksrc; jk <= levs - 1; ++jk)
            ADIF(jk) = R(.25) * (DKTUR(jk - 1) + DKTUR(jk + 1)) + R(.5) * DKTUR(jk);
        for (int jk = ksrc; jk <= levs - 1; ++jk) DKTUR(jk) = ADIF(jk);
        DKTUR(levs) = R(.5) * (C(dked, levs) + C(dked, levs - 1));
        DKTUR(levs + 1) = DKTUR(levs);
        for (int jk = ksrc; jk <= levs + 1; ++jk) {
            const real_t ze1 = R(.5) * (DKTUR(jk) + DKTUR(jk - 1));
            KVINT(jk) = ze1;
            KTINT(jk) = ze1 * k_.iPr_ktgw;
        }
        for (int jk = ksrc + 1; jk <= levs; ++jk) {
            const real_t ze2 = QMID(jk) + DKTUR(jk) * AKT(jk) + k_.grav * (KTINT(jk + 1) - KTINT(jk)) / DZ_METI(jk);
            QMID(jk) = ze2;
            if (X_FABS(ze2) >= k_.max_eps) QMID(jk) = X_COPYSIGN(k_.max_eps, ze2);
            C(pdtdt, jk) = QMID(jk) * k_.rcpd;
            C(dked, jk) = DKTUR(jk);
        }
        for (int k = km2; k <= levs; ++k) {
            UOLD(k) = C(um, k) + C(pdudt, k) * dtp;
            VOLD(k) = C(vm, k) + C(pdvdt, k) * dtp;
            TOLD(k) = C(tm, k) + C(pdtdt, k) * dtp;
        }
        for (int k = km2; k <= levs; ++k) DKTUR(k) = k_.dked_min;
        for (int jk = km1; jk <= levs; ++jk) {
            const real_t uz = UOLD(jk) - UOLD(jk - 1);
            const real_t vz = VOLD(jk) - VOLD(jk - 1);
            const real_t ze1 = DZ_MET(jk);
            const real_t zdelm = R(1.) / ze1;
            const real_t tvc = TOLD(jk) * (R(1.) + k_.fv * C(qm, jk));
            const real_t tvm = TOLD(jk - 1) * (R(1.) + k_.fv * C(qm, jk - 1));
            const real_t zt = R(2.0) / (tvc + tvm);
            const real_t shr2 = (fmaxr(uz * uz + vz * vz, k_.dw2min)) * zdelm * zdelm;
            real_t b2 = k_.grav2cpd * zt * (R(1.0) + k_.rcpdl * (tvc - tvm) * zdelm);
            b2 = fmaxr(fminr(b2, k_.bnv2max), k_.bnv2min);
            BN2(jk) = b2;
            const real_t zmetk = C(zmet, jk) * k_.rh4;
            const real_t zgrow = X_EXP(zmetk);
            const real_t ritur = b2 / shr2;
            const real_t ww = R(1.) / (R(1.) + R(5) * ritur);
            const real_t ze2 = fminr(k_.sc2 * zgrow, R(4.) * ze1 * ze1);
            const real_t kamp = X_SQRT(shr2) * ze2 * ww * ww;
            const real_t ktur = fminr(fmaxr(kamp, k_.dked_min), k_.dked_max);
            DKTUR(jk) = ktur;
            C(dked, jk) = C(dked, jk) + ktur;
        }
        // knob_ugwp_dokdis == 2
        for (int jk = ksrc; jk <= levs; ++jk) {
            const real_t ze1 = fminr(R(.5) * (DKTUR(jk) + DKTUR(jk - 1)), dturb_max);
            KVINT(jk) = KVINT(jk) + ze1;
        }
        KVINT(km1) = KVINT(ksrc);
        KVINT(ktop) = KVINT(levs);
        real_t dzmetm = R(1.) / DZ_MET(km1);
        for (int jk = km1; jk <= levs; ++jk) { ADIF(jk) = R(0.); CDIF(jk) = R(0.); }
        int nstab = 1;
        bool nstab_seen = false;
        for (int jk = km1; jk <= levs - 1; ++jk) {
            const real_t dzmetp = R(1.) / DZ_MET(jk + 1);
            const real_t dzmetf = R(1.) / (DZ_METI(jk) * RHOMID(jk));
            const real_t ktur = KVINT(jk) * RHOINT(jk) * dzmetf;
            const real_t kturp = KVINT(jk + 1) * RHOINT(jk + 1) * dzmetf;
            ADIF(jk) = ktur * dzmetm;
            CDIF(jk) = kturp * dzmetp;
            const real_t ApC = ADIF(jk) + CDIF(jk);
            ACDIF(jk) = ApC;
            const real_t ww = ApC * iPr_max;
            int an;
            if (rdtp < ww) an = (int)floor(ww * dtp) + 1;
            else an = 1;
            if (jk >= ksrc) {
                if (!nstab_seen || an > nstab) nstab = an;
                nstab_seen = true;
            }
            dzmetm = dzmetp;
        }
        const real_t dtdif = dtp / R(nstab);
        const real_t ze1d = R(1.) / dtdif;
        for (int ist = 1; ist <= nstab; ++ist) {
            for (int k = ksrc; k <= levs - 1; ++k) {
                const real_t Bdif = ze1d - ACDIF(k);
                const real_t Bt_dif = ze1d - ACDIF(k) * k_.iPr_ktgw;
                UNEW(k) = UOLD(k) * Bdif + UOLD(k - 1) * ADIF(k) + UOLD(k + 1) * CDIF(k);
                VNEW(k) = VOLD(k) * Bdif + VOLD(k - 1) * ADIF(k) + VOLD(k + 1) * CDIF(k);
                TNEW(k) = TOLD(k) * Bt_dif + (TOLD(k - 1) * ADIF(k) + TOLD(k + 1) * CDIF(k)) * k_.iPr_ktgw;
            }
            for (int k = ksrc; k <= levs - 1; ++k) {
                UOLD(k) = UNEW(k) * dtdif;
                VOLD(k) = VNEW(k) * dtdif;
                TOLD(k) = TNEW(k) * dtdif;
            }
            UOLD(levs) = UOLD(levs - 1);
            VOLD(levs) = VOLD(levs - 1);
            TOLD(levs) = TOLD(levs - 1);
        }
        for (int k = ksrc; k <= levs - 1; ++k) {
            real_t ze2 = rdtp * (UOLD(k) - C(um, k));
            real_t ze1 = rdtp * (VOLD(k) - C(vm, k));
            C(pdtdt, k) = rdtp * (TOLD(k) - C(tm, k));
            if (X_FABS(C(pdtdt, k)) >= k_.maxdtdt) C(pdtdt, k) = X_COPYSIGN(k_.maxdtdt, C(pdtdt, k));
            if (X_FABS(ze1) >= k_.maxdudt) ze1 = X_COPYSIGN(k_.maxdudt, ze1);
            if (X_FABS(ze2) >= k_.maxdudt) ze2 = X_COPYSIGN(k_.maxdudt, ze2);
            C(pdudt, k) = ze2;
            C(pdvdt, k) = ze1;
            const real_t uz = UOLD(k + 1) - UOLD(k - 1);
            const real_t vz = VOLD(k + 1) - VOLD(k - 1);
            const real_t zz = R(1.) / (DZ_MET(k + 1) + DZ_MET(k));
            const real_t mf_diss_heat = k_.rcpd * KVINT(k) * (uz * uz + vz * vz) * zz * zz;
            C(pdtdt, k) = C(pdtdt, k) + mf_diss_heat;
        }
#undef C
    }
}
