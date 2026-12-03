// samf_shal.cu -- GFS scale-aware mass-flux shallow convection (SAMF shallow)
// as GFS v17 runs it: ccpp-physics 8b1a00854f physics/CONV/SAMF/samfshalcnv.f
// samfshalcnv_run, one thread per column.  gpuwm transcription, Apache-2.0;
// the scheme is NOAA's, distributed in ccpp-physics under Apache-2.0.
//
// Option set (the GFS v17 one; the Python launcher refuses any other by
// name): hwrf_samfshal false, progsigma false, progomega false, no chemical
// tracers (itc = ntc = 0, so do_aerosols is false), ncloud > 0.
//
// Working precision is the scheme's own conv_wp: CW = double reproduces the
// default GFS build (-fdefault-real-8, conv_wp = kind_phys); CW = float
// reproduces NOAA's single-precision SAMF build (ufs-weather-model
// SAMFCNV_32BIT=ON: -DSAMFCNV_USE_SP and single default reals for the SAMF
// files, conv_wp = single), which is the fast path.  Input/output arrays are
// kind_phys (double) as in CCPP.
// Saturation vapour pressure is funcphys fpvs (binary64 table lookup) in
// both builds, exactly as the Fortran calls it.
//
// Arithmetic: every statement keeps Fortran's left-to-right operand order;
// strict builds compile with --fmad=false and glibc-equivalent exp/log, so a
// gfortran -O2 -ffp-contract=off build of the Fortran is reproduced word for
// word.  Line numbers cite samfshalcnv.f at 8b1a00854f.
//
// Layout: field X at layer k (1 = lowest), column i: X[(k-1)*ncol + i];
// tracer arrays qtr/dqtr: [((n-1)*km + (k-1))*ncol + i]; tkeh has km+1
// levels.  ws is a CW workspace of samf_shal_ws_words(km, ntr, nn) * ncol.

#ifndef SAMF_CW
#define SAMF_CW double
#endif
typedef SAMF_CW CW;
typedef double KP;

#if SAMF_CW_IS_FLOAT
#define L(x) x##f
#define EXPW(x) SAMF_EXPF(x)
#define LOGW(x) SAMF_LOGF(x)
#define SQRTW(x) sqrtf(x)
#else
#define L(x) x
#define EXPW(x) SAMF_EXP(x)
#define LOGW(x) SAMF_LOG(x)
#define SQRTW(x) sqrt(x)
#endif

#ifndef SAMF_EXP
#define SAMF_EXP exp
#define SAMF_LOG log
#endif
#ifndef SAMF_EXPF
#define SAMF_EXPF expf
#define SAMF_LOGF logf
#endif

#define CVT(x) ((CW)(x))

// A division by a compile-time constant.  NVRTC compiles a binary32 x / C as
// x * RN(1/C) for compute_100 and compute_120 under -ftz=true (the flag CuPy's
// RawModule appends after its caller's options), which is not the IEEE
// quotient; __fdiv_rn is never rewritten, so the quotient is the same word on
// every card.  A binary64 division by a constant is IEEE as written.
#if SAMF_CW_IS_FLOAT
#define DIVC(x, c) __fdiv_rn((x), (c))
#else
#define DIVC(x, c) ((x) / (c))
#endif

struct SamfShalParams {
    double cliq, cp, cvap, eps, epsm1, fv, grav, hvap, rd, rv, t0c, delt;
    double clam, c0s, c1, evef, pgcon, asolfac, cscale, cat_adj_shal;
    double c1xpvs, c2xpvs;
    int ncol, km, nn, ntr, ntk, ncloud;
};

// funcphys fpvs: linear interpolation in the 7501-word gpvs table.
__device__ __forceinline__ double samf_fpvs(double t, const SamfShalParams& p,
                                            const double* __restrict__ tb)
{
    const double xj = fmin(fmax(p.c1xpvs + p.c2xpvs * t, 1.0), 7501.0);
    const int jx = (int)fmin(xj, 7501.0 - 1.0);
    return tb[jx - 1] + (xj - (double)jx) * (tb[jx] - tb[jx - 1]);
}

__device__ __forceinline__ CW wmax(CW a, CW b) { return a > b ? a : b; }
__device__ __forceinline__ CW wmin(CW a, CW b) { return a < b ? a : b; }
__device__ __forceinline__ CW wabs(CW a) { return a < L(0.0) ? -a : a; }

enum {
    W_PFLD, W_TO, W_QO, W_UO, W_VO, W_QESO, W_DELLAL, W_DBYO, W_ZO, W_XLAMUE,
    W_RH, W_HEO, W_HESO, W_DELLAH, W_DELLAQ, W_DELLAU, W_DELLAV, W_HCKO,
    W_UCKO, W_VCKO, W_QCKO, W_QRCKO, W_ETA, W_ZI, W_PWO, W_C0T, W_CNVWT,
    W_PO, W_WU2, W_BUO, W_DRAG, W_WUSH, W_NT1, W_NU1, W_NV1, W_NQ1, W_FLX,
    W_QDIFF, W_PRSL, W_DEL, W_NFIX
};
// per transported tracer n (1..ntr): ctr, ctro, ecko, ercko, dellae, e_diff
#define W_TR(slot, n) (W_NFIX + 6 * ((n) - 1) + (slot))
#define T_CTR 0
#define T_CTRO 1
#define T_ECKO 2
#define T_ERCKO 3
#define T_DELLAE 4
#define T_EDIFF 5
// new_qtr(:,:,n), n = 1..nn
#define W_NQTR(n, ntr) (W_NFIX + 6 * (ntr) + (n) - 1)

#define WS(a, k) ws[((size_t)(a) * km + ((k) - 1)) * ncol + i]
#define IN(X, k) X[(size_t)((k) - 1) * ncol + i]
#define TR(X, k, n) X[((size_t)((n) - 1) * km + ((k) - 1)) * ncol + i]

// The scheme body for one column; returns cnvflg at the end.  Writes the
// work arrays and the inout fields; the caller turns new_* into tendencies.
__device__ bool samf_shal_column(const int i, const SamfShalParams& p,
    const KP* __restrict__ psp, const KP* __restrict__ garea,
    const KP* __restrict__ hpbl, const int* __restrict__ islimsk,
    int* __restrict__ kcnv, const KP* __restrict__ delp,
    const KP* __restrict__ prslp, const KP* __restrict__ phil,
    const KP* __restrict__ dot, const KP* __restrict__ q1,
    const KP* __restrict__ t1, const KP* __restrict__ u1,
    const KP* __restrict__ v1, const KP* __restrict__ tkeh,
    const KP* __restrict__ qtr, KP* __restrict__ cnvw, KP* __restrict__ cnvc,
    KP* __restrict__ ud_mf, KP* __restrict__ dt_mf, int* __restrict__ kbot,
    int* __restrict__ ktop, KP* __restrict__ rn,
    const double* __restrict__ tb, CW* __restrict__ ws)
{
    const int ncol = p.ncol, km = p.km, km1 = km - 1, ntr = p.ntr, ntk = p.ntk;
    const CW grav = CVT(p.grav), cp = CVT(p.cp), hvap = CVT(p.hvap);
    const CW rd = CVT(p.rd), rv = CVT(p.rv), fv = CVT(p.fv);
    const CW eps = CVT(p.eps), epsm1 = CVT(p.epsm1);
    const CW clam = CVT(p.clam), c1 = CVT(p.c1), pgcon = CVT(p.pgcon);

    // parameters (:192-216)
    const CW d0 = L(.001), cm = L(1.0), cq = L(1.0);
    const CW clamd = L(0.1), tkemx = L(0.65), tkemn = L(0.05);
    const CW dtke = tkemx - tkemn;
    const CW cthk = L(200.0), cthkmn = L(0.0), dthk = L(25.0);
    const CW sfclfac = L(0.2), rhcrt = L(0.75);
    const CW cinpcrmx = L(180.0), cinpcrmn = L(120.0);
    const CW cinacrmx = L(-120.0), shevf = L(2.0);
    const CW dtmax = L(10800.0), dtmin = L(600.0);
    const CW bb1 = L(4.0), bb2 = L(0.8), csmf = L(0.2);
    const CW tkcrt = L(2.0), cmxfac = L(10.);
    const CW betaw = L(.03), dxcrtc0 = L(9.e3);
    const CW tf = L(233.16), tcr = L(263.16);
    const CW tcrf = L(1.0) / (tcr - tf);

    // :293-312
    const CW elocp = hvap / cp;
    const CW el2orc = hvap * hvap / (rv * cp);
    const CW fact1 = (CVT(p.cvap) - CVT(p.cliq)) / rv;
    const CW fact2 = hvap / rv - fact1 * CVT(p.t0c);
    const CW cinacrmn = L(-80.0);
    const CW dxcrt = L(15.e3);

    // :325-327
    const CW ps = CVT(psp[i]) * L(0.001);
    for (int k = 1; k <= km; ++k) {
        WS(W_PRSL, k) = CVT(IN(prslp, k)) * L(0.001);
        WS(W_DEL, k) = CVT(IN(delp, k)) * L(0.001);
    }

    // :380-401
    bool cnvflg = true;
    if (kcnv[i] == 1) cnvflg = false;
    if (cnvflg) { kbot[i] = km + 1; ktop[i] = 0; }
    const CW sfcpbl = sfclfac * CVT(hpbl[i]);
    rn[i] = 0.0;
    int kbcon = km, ktcon = 1, kb = km;
    CW pdot = L(0.0), qlko_ktcon = L(0.0), aa1 = L(0.0), cina = L(0.0);
    const CW gdx = SQRTW(CVT(garea[i]));
    CW xmb = L(0.0);
    if (!cnvflg) return false;                      // :404-410

    // :413-428
    CW c0;
    if (islimsk[i] == 1) c0 = CVT(p.c0s) * CVT(p.asolfac);
    else c0 = CVT(p.c0s);
    if (gdx < dxcrtc0) {
        const CW tem = DIVC(gdx, dxcrtc0);
        const CW tem1 = tem * tem * tem;
        c0 = c0 * tem1;
    }
    // :431-441
    for (int k = 1; k <= km; ++k) {
        if (CVT(IN(t1, k)) > L(273.16)) {
            WS(W_C0T, k) = c0;
        } else {
            const CW tem = d0 * (CVT(IN(t1, k)) - L(273.16));
            const CW tem1 = EXPW(tem);
            WS(W_C0T, k) = c0 * tem1;
        }
    }
    // :446-455
    for (int k = 1; k <= km; ++k) {
        IN(cnvw, k) = 0.0; IN(cnvc, k) = 0.0; IN(ud_mf, k) = 0.0; IN(dt_mf, k) = 0.0;
    }
    const CW dt2 = CVT(p.delt);
    const CW aafac = L(.1);
    const CW crtlame = L(1.0e-4);
    const CW w1l = L(-8.e-3), w2l = L(-4.e-2), w3l = L(-5.e-3), w4l = L(-5.e-4);
    const CW w1s = L(-2.e-4), w2s = L(-2.e-3), w3s = L(-1.e-3), w4s = L(-2.e-5);
    (void)w1l; (void)w2l; (void)w1s; (void)w2s;

    // :480-494
    int kbm = km, kmax = km;
    const CW tx1 = L(1.0) / ps;
    for (int k = 1; k <= km; ++k) {
        if (WS(W_PRSL, k) * tx1 > L(0.70)) kbm = k + 1;
        if (WS(W_PRSL, k) * tx1 > L(0.60)) kmax = k + 1;
    }
    kbm = min(kbm, kmax);
    // :500-523
    for (int k = 1; k <= km; ++k) WS(W_ZO, k) = CVT(IN(phil, k)) / grav;
    for (int k = 1; k <= km1; ++k) WS(W_ZI, k) = L(0.5) * (WS(W_ZO, k) + WS(W_ZO, k + 1));
    WS(W_ZI, km) = L(0.0);
    // :528-543
    int kpbl = 1;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg && WS(W_ZO, k) <= CVT(hpbl[i])) kpbl = k;
            else flg = false;
        }
    }
    kpbl = min(kpbl, kbm);
    // :549-576
    for (int k = 1; k <= kmax; ++k) {
        WS(W_PFLD, k) = WS(W_PRSL, k) * L(10.0);
        WS(W_ETA, k) = L(1.0);
        WS(W_RH, k) = L(0.0);
        WS(W_HCKO, k) = L(0.0); WS(W_QCKO, k) = L(0.0); WS(W_QRCKO, k) = L(0.0);
        WS(W_UCKO, k) = L(0.0); WS(W_VCKO, k) = L(0.0); WS(W_DBYO, k) = L(0.0);
        WS(W_PWO, k) = L(0.0); WS(W_DELLAL, k) = L(0.0);
        WS(W_TO, k) = CVT(IN(t1, k)); WS(W_QO, k) = CVT(IN(q1, k));
        WS(W_UO, k) = CVT(IN(u1, k)); WS(W_VO, k) = CVT(IN(v1, k));
        WS(W_WU2, k) = L(0.0); WS(W_BUO, k) = L(0.0); WS(W_WUSH, k) = L(0.0);
        WS(W_DRAG, k) = L(0.0); WS(W_CNVWT, k) = L(0.0);
    }
    // :594-606
    for (int n = 3; n <= ntr + 2; ++n) {
        const int kk = n - 2;
        for (int k = 1; k <= kmax; ++k) {
            WS(W_TR(T_CTR, kk), k) = CVT(TR(qtr, k, n));
            WS(W_TR(T_CTRO, kk), k) = CVT(TR(qtr, k, n));
            WS(W_TR(T_ECKO, kk), k) = L(0.0);
            WS(W_TR(T_ERCKO, kk), k) = L(0.0);
        }
    }
    // :609-625
    for (int k = 1; k <= kmax; ++k) {
        CW q = CVT(0.01 * samf_fpvs((double)WS(W_TO, k), p, tb));
        q = eps * q / (WS(W_PFLD, k) + epsm1 * q);
        WS(W_QESO, k) = wmax(q, L(1.e-8));
        WS(W_QO, k) = wmax(WS(W_QO, k), L(1.e-10));
    }
    // :630-641
    for (int k = 1; k <= kmax; ++k) {
        const CW tem = CVT(IN(phil, k)) + cp * WS(W_TO, k);
        WS(W_HEO, k) = tem + hvap * WS(W_QO, k);
        WS(W_HESO, k) = tem + hvap * WS(W_QESO, k);
    }
    // :648-681
    int kb1 = 1;
    {
        bool flg = true;
        for (int k = 1; k <= km1; ++k) {
            if (flg && WS(W_ZO, k) <= sfcpbl) kb1 = k;
            else flg = false;
        }
    }
    kb1 = min(kb1, kpbl);
    CW hmax = WS(W_HEO, kb1);
    kb = kb1;
    for (int k = 2; k <= km; ++k) {
        if (k > kb1 && k <= kpbl) {
            if (WS(W_HEO, k) > hmax) { kb = k; hmax = WS(W_HEO, k); }
        }
    }
    // :684-706
    for (int k = 1; k <= km1; ++k) {
        if (k <= kmax - 1) {
            const CW dz = L(.5) * (WS(W_ZO, k + 1) - WS(W_ZO, k));
            const CW dp = L(.5) * (WS(W_PFLD, k + 1) - WS(W_PFLD, k));
            const CW to1 = WS(W_TO, k + 1);
            const CW es = CVT(0.01 * samf_fpvs((double)to1, p, tb));
            const CW pprime = WS(W_PFLD, k + 1) + epsm1 * es;
            const CW qs = eps * es / pprime;
            const CW dqsdp = -(qs / pprime);
            const CW desdt = es * (fact1 / to1 + fact2 / (to1 * to1));
            const CW dqsdt = qs * WS(W_PFLD, k + 1) * desdt / (es * pprime);
            const CW gamma = el2orc * WS(W_QESO, k + 1) / (to1 * to1);
            const CW dt = (grav * dz + hvap * dqsdp * dp) / (cp * (L(1.0) + gamma));
            const CW dq = dqsdt * dt + dqsdp * dp;
            WS(W_TO, k) = to1 + dt;
            WS(W_QO, k) = WS(W_QO, k + 1) + dq;
            WS(W_PO, k) = L(.5) * (WS(W_PFLD, k) + WS(W_PFLD, k + 1));
        }
    }
    // :709-732
    for (int k = 1; k <= km1; ++k) {
        if (k <= kmax - 1) {
            CW q = CVT(0.01 * samf_fpvs((double)WS(W_TO, k), p, tb));
            q = eps * q / (WS(W_PO, k) + epsm1 * q);
            q = wmax(q, L(1.e-8));
            WS(W_QESO, k) = q;
            WS(W_QO, k) = wmax(WS(W_QO, k), L(1.e-10));
            WS(W_RH, k) = wmin(WS(W_QO, k) / q, L(1.0));
            WS(W_HEO, k) = L(.5) * grav * (WS(W_ZO, k) + WS(W_ZO, k + 1))
                           + cp * WS(W_TO, k) + hvap * WS(W_QO, k);
            WS(W_HESO, k) = L(.5) * grav * (WS(W_ZO, k) + WS(W_ZO, k + 1))
                            + cp * WS(W_TO, k) + hvap * q;
            WS(W_UO, k) = L(.5) * (WS(W_UO, k) + WS(W_UO, k + 1));
            WS(W_VO, k) = L(.5) * (WS(W_VO, k) + WS(W_VO, k + 1));
        }
    }
    // :734-744
    for (int n = 1; n <= ntr; ++n)
        for (int k = 1; k <= km1; ++k)
            if (k <= kmax - 1)
                WS(W_TR(T_CTRO, n), k) = L(.5) * (WS(W_TR(T_CTRO, n), k) + WS(W_TR(T_CTRO, n), k + 1));
    // :749-768
    kbcon = kmax;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg && k < kbm) {
                if (k > kb && WS(W_HEO, kb) > WS(W_HESO, k)) { kbcon = k; flg = false; }
            }
        }
    }
    if (kbcon == kmax) return false;
    // :780-824
    pdot = L(0.01) * CVT(IN(dot, kbcon));
    CW w3, w4;
    if (islimsk[i] == 1) { w3 = w3l; w4 = w4l; } else { w3 = w3s; w4 = w4s; }
    {
        CW tem;
        if (pdot <= w4) tem = (pdot - w4) / (w3 - w4);
        else if (pdot >= -w4) tem = -((pdot + w4) / (w4 - w3));
        else tem = L(0.0);
        tem = wmax(tem, L(-1.0));
        tem = wmin(tem, L(1.0));
        const CW ptem = L(1.0) - tem;
        const CW ptem1 = L(.5) * (cinpcrmx - cinpcrmn);
        const CW cinpcr = cinpcrmx - ptem * ptem1;
        const CW tem1 = WS(W_PFLD, kb) - WS(W_PFLD, kbcon);
        if (tem1 > cinpcr && WS(W_ZI, kbcon) > CVT(hpbl[i])) return false;
    }
    // :836-872
    hmax = WS(W_HEO, 1);
    kb = 1;
    for (int k = 2; k <= km; ++k) {
        if (k <= kpbl) {
            if (WS(W_HEO, k) > hmax) { kb = k; hmax = WS(W_HEO, k); }
        }
    }
    kbcon = kmax;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg && k < kbm) {
                if (k > kb && WS(W_HEO, kb) > WS(W_HESO, k)) { kbcon = k; flg = false; }
            }
        }
    }
    if (kbcon == kmax) return false;
    pdot = L(0.01) * CVT(IN(dot, kbcon));          // :882-887
    // :891-913
    {
        CW rhbar = L(0.0), sumx = L(0.0);
        for (int k = 1; k <= km1; ++k) {
            if (k >= kb && k < kbcon) {
                const CW dz = WS(W_ZO, k + 1) - WS(W_ZO, k);
                rhbar = rhbar + WS(W_RH, k) * dz;
                sumx = sumx + dz;
            }
        }
        rhbar = rhbar / sumx;
        if (rhbar < rhcrt) return false;
    }
    // :939-993 (ntk > 0)
    CW clamt;
    if (ntk > 0) {
        CW sumx = L(0.0), tkemean = L(0.0);
        for (int k = 1; k <= km1; ++k) {
            if (k >= kb && k < kbcon) {
                const CW dz = WS(W_ZO, k + 1) - WS(W_ZO, k);
                tkemean = tkemean + CVT(IN(tkeh, k)) * dz;
                sumx = sumx + dz;
            }
        }
        tkemean = tkemean / sumx;
        if (tkemean > tkemx) {
            clamt = clam + clamd;
        } else if (tkemean < tkemn) {
            clamt = clam - clamd;
        } else {
            const CW tem = tkemx - tkemean;
            const CW tem1 = L(1.0) - DIVC(L(2.0) * tem, dtke);
            clamt = clam + clamd * tem1;
        }
        if (tkemean > tkcrt) {
            const CW tem = L(1.0) + tkemean / tkcrt;
            const CW tem1 = wmin(tem, cmxfac);
            clamt = tem1 * clam;
        }
    } else {
        clamt = clam;
    }
    // :999-1012
    for (int k = 1; k <= km1; ++k) {
        const CW dz = WS(W_ZO, k + 1) - WS(W_ZO, k);
        CW x = clamt / (WS(W_ZI, k) + dz);
        WS(W_XLAMUE, k) = wmax(x, crtlame);
    }
    WS(W_XLAMUE, km) = WS(W_XLAMUE, km1);
    const CW xlamud = L(0.001) * clamt;            // :1019-1025
    // :1035-1046
    for (int k = km1; k >= 1; --k) {
        if (k < kbcon && k >= kb) {
            const CW dz = WS(W_ZI, k + 1) - WS(W_ZI, k);
            const CW ptem = L(0.5) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k + 1)) - xlamud;
            WS(W_ETA, k) = WS(W_ETA, k + 1) / (L(1.0) + ptem * dz);
        }
    }
    // :1050-1069
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg) {
                if (k > kbcon && k < kmax) {
                    const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
                    const CW ptem = L(0.5) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1)) - xlamud;
                    WS(W_ETA, k) = WS(W_ETA, k - 1) * (L(1.0) + ptem * dz);
                    if (WS(W_ETA, k) <= L(0.0)) {
                        kmax = k;
                        kbm = min(kbm, kmax);
                        flg = false;
                    }
                }
            }
        }
    }
    // :1074-1092
    WS(W_HCKO, kb) = WS(W_HEO, kb);
    WS(W_UCKO, kb) = WS(W_UO, kb);
    WS(W_VCKO, kb) = WS(W_VO, kb);
    for (int n = 1; n <= ntr; ++n) {
        WS(W_TR(T_ECKO, n), kb) = WS(W_TR(T_CTRO, n), kb);
        WS(W_TR(T_ERCKO, n), kb) = WS(W_TR(T_CTRO, n), kb);
    }
    // :1098-1121
    for (int k = 2; k <= km1; ++k) {
        if (k > kb && k < kmax) {
            const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
            CW tem = L(0.5) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1)) * dz;
            const CW tem1 = L(0.5) * xlamud * dz;
            CW factor = L(1.0) + tem - tem1;
            WS(W_HCKO, k) = ((L(1.0) - tem1) * WS(W_HCKO, k - 1) + tem * L(0.5)
                             * (WS(W_HEO, k) + WS(W_HEO, k - 1))) / factor;
            WS(W_DBYO, k) = WS(W_HCKO, k) - WS(W_HESO, k);
            tem = L(0.5) * cm * tem;
            factor = L(1.0) + tem;
            const CW ptem = tem + pgcon;
            const CW ptem1 = tem - pgcon;
            WS(W_UCKO, k) = ((L(1.0) - tem) * WS(W_UCKO, k - 1) + ptem * WS(W_UO, k)
                             + ptem1 * WS(W_UO, k - 1)) / factor;
            WS(W_VCKO, k) = ((L(1.0) - tem) * WS(W_VCKO, k - 1) + ptem * WS(W_VO, k)
                             + ptem1 * WS(W_VO, k - 1)) / factor;
        }
    }
    // :1123-1145 (no aerosols: kk = ntr)
    for (int n = 1; n <= ntr; ++n) {
        for (int k = 2; k <= km1; ++k) {
            if (k > kb && k < kmax) {
                const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
                CW tem = L(0.25) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1)) * dz;
                tem = cq * tem;
                const CW factor = L(1.0) + tem;
                WS(W_TR(T_ECKO, n), k) = ((L(1.0) - tem) * WS(W_TR(T_ECKO, n), k - 1) + tem
                    * (WS(W_TR(T_CTRO, n), k) + WS(W_TR(T_CTRO, n), k - 1))) / factor;
                WS(W_TR(T_ERCKO, n), k) = WS(W_TR(T_ECKO, n), k);
            }
        }
    }
    // :1195-1221
    int kbcon1 = kmax;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg && k < kbm) {
                if (k >= kbcon && WS(W_DBYO, k) > L(0.0)) { kbcon1 = k; flg = false; }
            }
        }
    }
    if (kbcon1 == kmax) return false;
    {
        const CW tem = WS(W_PFLD, kbcon) - WS(W_PFLD, kbcon1);
        if (tem > dthk) return false;
    }
    // :1235-1257
    for (int k = 2; k <= km1; ++k) {
        if (k > kb && k < kbcon1) {
            const CW dz1 = WS(W_ZO, k + 1) - WS(W_ZO, k);
            const CW tok = WS(W_TO, k);
            const CW gamma = el2orc * WS(W_QESO, k) / (tok * tok);
            const CW rfact = L(1.0) + fv * cp * gamma * tok / hvap;
            cina = cina + dz1 * (grav / (cp * tok)) * WS(W_DBYO, k) / (L(1.0) + gamma) * rfact;
            const CW val = L(0.0);
            cina = cina + dz1 * grav * fv * wmax(val, (WS(W_QESO, k) - WS(W_QO, k)));
        }
    }
    // :1268-1299
    {
        CW tem;
        if (pdot <= w4) tem = (pdot - w4) / (w3 - w4);
        else if (pdot >= -w4) tem = -((pdot + w4) / (w4 - w3));
        else tem = L(0.0);
        tem = wmax(tem, L(-1.0));
        tem = wmin(tem, L(1.0));
        tem = L(1.0) - tem;
        const CW tem1 = L(.5) * (cinacrmx - cinacrmn);
        const CW cinacr = cinacrmx - tem * tem1;
        if (cina < cinacr) return false;
    }
    // :1314-1338
    ktcon = 1;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg && k < kbm) {
                if (k > kbcon1 && WS(W_DBYO, k) < L(0.0)) { ktcon = k; flg = false; }
            }
        }
    }
    {
        const CW tem = WS(W_PFLD, kbcon) - WS(W_PFLD, ktcon);
        if (tem > cthk || tem < cthkmn) return false;
    }
    // :1344-1350
    CW xmbmax;
    {
        const CW dp = L(1000.0) * WS(W_DEL, kbcon);
        xmbmax = dp / (grav * dt2);
    }
    // :1355-1361
    aa1 = L(0.0);
    WS(W_QCKO, kb) = WS(W_QO, kb);
    WS(W_QRCKO, kb) = WS(W_QO, kb);
    // :1363-1428
    for (int k = 2; k <= km1; ++k) {
        if (k > kb && k < ktcon) {
            const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
            const CW tok = WS(W_TO, k);
            const CW gamma = el2orc * WS(W_QESO, k) / (tok * tok);
            const CW qrch = WS(W_QESO, k) + gamma * WS(W_DBYO, k) / (hvap * (L(1.0) + gamma));
            CW tem = L(0.25) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1)) * dz;
            tem = cq * tem;
            const CW factor = L(1.0) + tem;
            WS(W_QCKO, k) = ((L(1.0) - tem) * WS(W_QCKO, k - 1) + tem
                             * (WS(W_QO, k) + WS(W_QO, k - 1))) / factor;
            WS(W_QRCKO, k) = WS(W_QCKO, k);
            const CW dq = WS(W_ETA, k) * (WS(W_QCKO, k) - qrch);
            if (k >= kbcon && dq > L(0.0)) {
                const CW etah = L(.5) * (WS(W_ETA, k) + WS(W_ETA, k - 1));
                const CW dp = L(1000.0) * WS(W_DEL, k);
                CW qlk;
                if (p.ncloud > 0) {
                    const CW ptem = WS(W_C0T, k) + c1;
                    qlk = dq / (WS(W_ETA, k) + etah * ptem * dz);
                    WS(W_DELLAL, k) = etah * c1 * dz * qlk * grav / dp;
                } else {
                    qlk = dq / (WS(W_ETA, k) + etah * WS(W_C0T, k) * dz);
                }
                WS(W_BUO, k) = WS(W_BUO, k) - grav * qlk;
                WS(W_QCKO, k) = qlk + qrch;
                WS(W_PWO, k) = etah * WS(W_C0T, k) * dz * qlk;
                WS(W_CNVWT, k) = etah * qlk * grav / dp;
            }
            if (k >= kbcon) {
                const CW rfact = L(1.0) + fv * cp * gamma * tok / hvap;
                WS(W_BUO, k) = WS(W_BUO, k) + (grav / (cp * tok)) * WS(W_DBYO, k)
                               / (L(1.0) + gamma) * rfact;
                const CW val = L(0.0);
                WS(W_BUO, k) = WS(W_BUO, k) + grav * fv * wmax(val, (WS(W_QESO, k) - WS(W_QO, k)));
                WS(W_DRAG, k) = wmax(WS(W_XLAMUE, k), xlamud);
                CW t2 = (WS(W_UO, k) - WS(W_UO, k - 1)) / dz;
                CW tm = t2 * t2;
                t2 = (WS(W_VO, k) - WS(W_VO, k - 1)) / dz;
                tm = tm + t2 * t2;
                WS(W_WUSH, k) = csmf * SQRTW(tm);
            }
        }
    }
    // :1465-1483
    aa1 = L(0.0);
    for (int k = 2; k <= km1; ++k) {
        if (k >= kbcon && k < ktcon) {
            const CW dz1 = WS(W_ZO, k + 1) - WS(W_ZO, k);
            aa1 = aa1 + WS(W_BUO, k) * dz1;
        }
    }
    if (aa1 <= L(0.0)) return false;
    // :1502-1538
    aa1 = aafac * aa1;
    int ktcon1 = kbm;
    {
        bool flg = true;
        for (int k = 2; k <= km1; ++k) {
            if (flg) {
                if (k >= ktcon && k < kbm) {
                    const CW dz1 = WS(W_ZO, k + 1) - WS(W_ZO, k);
                    const CW tok = WS(W_TO, k);
                    const CW gamma = el2orc * WS(W_QESO, k) / (tok * tok);
                    const CW rfact = L(1.0) + fv * cp * gamma * tok / hvap;
                    aa1 = aa1 + dz1 * (grav / (cp * tok)) * WS(W_DBYO, k)
                          / (L(1.0) + gamma) * rfact;
                    if (aa1 < L(0.0)) { ktcon1 = k; flg = false; }
                }
            }
        }
    }
    // :1544-1584
    for (int k = 2; k <= km1; ++k) {
        if (k >= ktcon && k < ktcon1) {
            const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
            const CW tok = WS(W_TO, k);
            const CW gamma = el2orc * WS(W_QESO, k) / (tok * tok);
            const CW qrch = WS(W_QESO, k) + gamma * WS(W_DBYO, k) / (hvap * (L(1.0) + gamma));
            CW tem = L(0.25) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1)) * dz;
            tem = cq * tem;
            const CW factor = L(1.0) + tem;
            WS(W_QCKO, k) = ((L(1.0) - tem) * WS(W_QCKO, k - 1) + tem
                             * (WS(W_QO, k) + WS(W_QO, k - 1))) / factor;
            WS(W_QRCKO, k) = WS(W_QCKO, k);
            const CW dq = WS(W_ETA, k) * (WS(W_QCKO, k) - qrch);
            if (dq > L(0.0)) {
                const CW etah = L(.5) * (WS(W_ETA, k) + WS(W_ETA, k - 1));
                const CW dp = L(1000.0) * WS(W_DEL, k);
                CW qlk;
                if (p.ncloud > 0) {
                    const CW ptem = WS(W_C0T, k) + c1;
                    qlk = dq / (WS(W_ETA, k) + etah * ptem * dz);
                    WS(W_DELLAL, k) = etah * c1 * dz * qlk * grav / dp;
                } else {
                    qlk = dq / (WS(W_ETA, k) + etah * WS(W_C0T, k) * dz);
                }
                WS(W_QCKO, k) = qlk + qrch;
                WS(W_PWO, k) = etah * WS(W_C0T, k) * dz * qlk;
                WS(W_CNVWT, k) = etah * qlk * grav / dp;
            }
        }
    }
    // :1661-1678 diagnostic updraft velocity (progomega false)
    for (int k = 2; k <= km1; ++k) {
        if (k > kbcon1 && k < ktcon) {
            const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
            const CW tem = L(0.25) * bb1 * (WS(W_DRAG, k - 1) + WS(W_DRAG, k)) * dz;
            const CW tem1 = L(0.5) * bb2 * (WS(W_BUO, k - 1) + WS(W_BUO, k));
            CW tem2 = WS(W_WUSH, k) * SQRTW(WS(W_WU2, k - 1));
            tem2 = (tem1 - tem2) * dz;
            const CW ptem = (L(1.0) - tem) * WS(W_WU2, k - 1);
            const CW ptem1 = L(1.0) + tem;
            CW w = (ptem + tem2) / ptem1;
            WS(W_WU2, k) = wmax(w, L(0.0));
        }
    }
    // :1698-1724
    CW wc = L(0.0);
    {
        CW sumx = L(0.0);
        for (int k = 2; k <= km1; ++k) {
            if (k > kbcon1 && k < ktcon) {
                const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
                const CW tem = L(0.5) * (SQRTW(WS(W_WU2, k)) + SQRTW(WS(W_WU2, k - 1)));
                wc = wc + tem * dz;
                sumx = sumx + dz;
            }
        }
        bool ok = true;
        if (sumx == L(0.0)) ok = false;
        else wc = wc / sumx;
        if (wc < L(1.e-4)) ok = false;
        if (!ok) return false;
    }
    // :1776-1782 exchange ktcon with ktcon1
    {
        const int kk = ktcon;
        ktcon = ktcon1;
        ktcon1 = kk;
    }
    // :1786-1809
    if (p.ncloud > 0) {
        const int k = ktcon - 1;
        const CW tok = WS(W_TO, k);
        const CW gamma = el2orc * WS(W_QESO, k) / (tok * tok);
        const CW qrch = WS(W_QESO, k) + gamma * WS(W_DBYO, k) / (hvap * (L(1.0) + gamma));
        const CW dq = WS(W_QCKO, k) - qrch;
        if (dq > L(0.0)) {
            qlko_ktcon = dq;
            WS(W_QCKO, k) = qrch;
        }
    }
    // :1852-1872
    for (int k = 1; k <= kmax; ++k) {
        WS(W_DELLAH, k) = L(0.0); WS(W_DELLAQ, k) = L(0.0);
        WS(W_DELLAU, k) = L(0.0); WS(W_DELLAV, k) = L(0.0);
    }
    for (int n = 1; n <= ntr; ++n)
        for (int k = 1; k <= kmax; ++k) WS(W_TR(T_DELLAE, n), k) = L(0.0);
    // :1876-1912
    for (int k = 2; k <= km1; ++k) {
        if (k > kb && k < ktcon) {
            const CW dp = L(1000.0) * WS(W_DEL, k);
            const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
            const CW dv1h = WS(W_HEO, k);
            const CW dv2h = L(.5) * (WS(W_HEO, k) + WS(W_HEO, k - 1));
            const CW dv3h = WS(W_HEO, k - 1);
            const CW tem = L(0.5) * (WS(W_XLAMUE, k) + WS(W_XLAMUE, k - 1));
            const CW tem1x = xlamud;
            const CW factor = grav / dp;
            const CW etak = WS(W_ETA, k), etam = WS(W_ETA, k - 1);
            WS(W_DELLAH, k) = WS(W_DELLAH, k) + (etak * dv1h - etam * dv3h
                - tem * etam * dv2h * dz + tem1x * etam
                * L(.5) * (WS(W_HCKO, k) + WS(W_HCKO, k - 1)) * dz) * factor;
            CW tem1 = -(etak * WS(W_QRCKO, k));
            CW tem2 = -(etam * WS(W_QCKO, k - 1));
            WS(W_DELLAQ, k) = WS(W_DELLAQ, k) + (tem1 - tem2) * factor;
            tem1 = etak * (WS(W_UO, k) - WS(W_UCKO, k));
            tem2 = etam * (WS(W_UO, k - 1) - WS(W_UCKO, k - 1));
            WS(W_DELLAU, k) = WS(W_DELLAU, k) + (tem1 - tem2) * factor;
            tem1 = etak * (WS(W_VO, k) - WS(W_VCKO, k));
            tem2 = etam * (WS(W_VO, k - 1) - WS(W_VCKO, k - 1));
            WS(W_DELLAV, k) = WS(W_DELLAV, k) + (tem1 - tem2) * factor;
        }
    }
    for (int n = 1; n <= ntr; ++n) {
        for (int k = 2; k <= km1; ++k) {
            if (k > kb && k < ktcon) {
                const CW dp = L(1000.0) * WS(W_DEL, k);
                const CW tem1 = -(WS(W_ETA, k) * WS(W_TR(T_ERCKO, n), k));
                const CW tem2 = -(WS(W_ETA, k - 1) * WS(W_TR(T_ECKO, n), k - 1));
                WS(W_TR(T_DELLAE, n), k) = WS(W_TR(T_DELLAE, n), k) + (tem1 - tem2) * grav / dp;
            }
        }
    }
    // :1935-1961 cloud top
    {
        const int indx = ktcon;
        const CW dp = L(1000.0) * WS(W_DEL, indx);
        const CW tem = WS(W_ETA, indx - 1) * grav / dp;
        WS(W_DELLAH, indx) = tem * (WS(W_HCKO, indx - 1) - WS(W_HEO, indx - 1));
        WS(W_DELLAQ, indx) = tem * WS(W_QCKO, indx - 1);
        WS(W_DELLAU, indx) = tem * (WS(W_UCKO, indx - 1) - WS(W_UO, indx - 1));
        WS(W_DELLAV, indx) = tem * (WS(W_VCKO, indx - 1) - WS(W_VO, indx - 1));
        WS(W_DELLAL, indx) = tem * qlko_ktcon;
        for (int n = 1; n <= ntr; ++n)
            WS(W_TR(T_DELLAE, n), indx) = WS(W_ETA, indx - 1)
                * WS(W_TR(T_ECKO, n), indx - 1) * grav / dp;
    }
    // :1968-2017 moisture, positive-definite TVD subsidence; q_diff(k) at WS(W_QDIFF, k+1)
    for (int k = 1; k <= km1; ++k)
        if (k <= ktcon) WS(W_QDIFF, k + 1) = CVT(IN(q1, k)) - CVT(IN(q1, k + 1));
    {
        const CW qa = CVT(IN(q1, 1)), qb = CVT(IN(q1, 2));
        if (qa >= L(0.0)) WS(W_QDIFF, 1) = wmax(L(0.0), L(2.0) * qa - qb) - qa;
        else WS(W_QDIFF, 1) = wmin(L(0.0), L(2.0) * qa - qb) - qa;
    }
    for (int k = 1; k <= km; ++k) WS(W_FLX, k) = L(0.0);
    for (int k = 1; k <= km1; ++k) {
        if (k >= kb && k < ktcon) {
            if (WS(W_ETA, k) > L(0.0)) {
                CW rrkp = L(0.0);
                if (wabs(WS(W_QDIFF, k + 1)) > L(1.e-22)) rrkp = WS(W_QDIFF, k + 2) / WS(W_QDIFF, k + 1);
                const CW phkp = (rrkp + wabs(rrkp)) / (L(1.0) + wabs(rrkp));
                const CW qk1 = CVT(IN(q1, k + 1));
                const CW tem1 = qk1 + phkp * (WS(W_QO, k) - qk1);
                WS(W_FLX, k) = WS(W_ETA, k) * tem1;
            }
        }
    }
    for (int k = 2; k <= km1; ++k) {
        if (k > kb && k <= ktcon) {
            const CW dp = L(1000.0) * WS(W_DEL, k);
            WS(W_DELLAQ, k) = WS(W_DELLAQ, k) + (WS(W_FLX, k) - WS(W_FLX, k - 1)) * grav / dp;
        }
    }
    // :2021-2078 tracers including TKE & ozone
    for (int n = 1; n <= ntr; ++n) {
        const int CT = W_TR(T_CTR, n), ED = W_TR(T_EDIFF, n);
        for (int k = 1; k <= km1; ++k)
            if (k <= ktcon) WS(ED, k + 1) = WS(CT, k) - WS(CT, k + 1);
        const CW ca = WS(CT, 1), cb = WS(CT, 2);
        if (ca >= L(0.0)) WS(ED, 1) = wmax(L(0.0), L(2.0) * ca - cb) - ca;
        else WS(ED, 1) = wmin(L(0.0), L(2.0) * ca - cb) - ca;
    }
    for (int n = 1; n <= ntr; ++n) {
        const int CT = W_TR(T_CTR, n), CO = W_TR(T_CTRO, n), ED = W_TR(T_EDIFF, n);
        const int DE = W_TR(T_DELLAE, n);
        for (int k = 1; k <= km; ++k) WS(W_FLX, k) = L(0.0);
        for (int k = 1; k <= km1; ++k) {
            if (k >= kb && k < ktcon) {
                if (WS(W_ETA, k) > L(0.0)) {
                    CW rrkp = L(0.0);
                    if (wabs(WS(ED, k + 1)) > L(1.e-22)) rrkp = WS(ED, k + 2) / WS(ED, k + 1);
                    const CW phkp = (rrkp + wabs(rrkp)) / (L(1.0) + wabs(rrkp));
                    const CW tem1 = WS(CT, k + 1) + phkp * (WS(CO, k) - WS(CT, k + 1));
                    WS(W_FLX, k) = WS(W_ETA, k) * tem1;
                }
            }
        }
        for (int k = 2; k <= km1; ++k) {
            if (k > kb && k <= ktcon) {
                const CW dp = L(1000.0) * WS(W_DEL, k);
                WS(DE, k) = WS(DE, k) + (WS(W_FLX, k) - WS(W_FLX, k - 1)) * grav / dp;
            }
        }
    }
    // :2083-2102 convective turnover time
    CW dtconv;
    {
        const CW tem = WS(W_ZI, ktcon1) - WS(W_ZI, kbcon1);
        dtconv = tem / wc;
        const CW tfac = L(1.0) + DIVC(gdx, L(75000.0));
        dtconv = tfac * dtconv;
        dtconv = wmax(dtconv, dtmin);
        dtconv = wmax(dtconv, dt2);
        dtconv = wmin(dtconv, dtmax);
    }
    // :2105-2134
    CW advfac;
    {
        CW sumx = L(0.0), umean = L(0.0);
        for (int k = 2; k <= km1; ++k) {
            if (k >= kbcon1 && k < ktcon1) {
                const CW dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
                const CW uu = CVT(IN(u1, k)), vv = CVT(IN(v1, k));
                const CW tem = SQRTW(uu * uu + vv * vv);
                umean = umean + tem * dz;
                sumx = sumx + dz;
            }
        }
        umean = umean / sumx;
        umean = wmax(umean, L(1.0));
        const CW tauadv = gdx / umean;
        advfac = tauadv / dtconv;
        advfac = wmin(CVT(p.cat_adj_shal) * advfac, L(1.0));
    }
    // :2196-2241 cloud base mass flux (progsigma false)
    {
        const int k = kbcon;
        const CW rho = WS(W_PO, k) * L(100.0) / (rd * WS(W_TO, k));
        xmb = advfac * betaw * rho * wc;
    }
    CW sigmagfm;
    {
        CW tem = wmin(wmax(WS(W_XLAMUE, kbcon), L(2.e-4)), L(6.e-4));
        tem = L(0.2) / tem;
        const CW tem1 = L(3.14) * tem * tem;
        sigmagfm = tem1 / CVT(garea[i]);
        sigmagfm = wmax(sigmagfm, L(0.001));
        sigmagfm = wmin(sigmagfm, L(0.999));
    }
    {
        CW scaldfunc;
        if (gdx < dxcrt) {
            scaldfunc = (L(1.0) - sigmagfm) * (L(1.0) - sigmagfm);
            scaldfunc = wmax(wmin(scaldfunc, L(1.0)), L(0.0));
        } else {
            scaldfunc = L(1.0);
        }
        xmb = xmb * scaldfunc;
        xmb = wmin(xmb, xmbmax);
    }
    // :2260-2272
    for (int k = 1; k <= kmax; ++k) {
        CW q = CVT(0.01 * samf_fpvs(IN(t1, k), p, tb));
        q = eps * q / (WS(W_PFLD, k) + epsm1 * q);
        WS(W_QESO, k) = wmax(q, L(1.e-8));
    }
    // :2293-2320 feedback
    for (int k = 1; k <= km; ++k) {
        if (k > kb && k <= ktcon) {
            const CW dellat = (WS(W_DELLAH, k) - hvap * WS(W_DELLAQ, k)) / cp;
            WS(W_NT1, k) = CVT(IN(t1, k)) + dellat * xmb * dt2;
            WS(W_NQ1, k) = CVT(IN(q1, k)) + WS(W_DELLAQ, k) * xmb * dt2;
            WS(W_NU1, k) = CVT(IN(u1, k)) + WS(W_DELLAU, k) * xmb * dt2;
            WS(W_NV1, k) = CVT(IN(v1, k)) + WS(W_DELLAV, k) * xmb * dt2;
        }
    }
    // :2325-2373 negative moisture borrowing
    {
        CW tsumn = L(0.0), tsump = L(0.0), rtnp = L(1.0);
        for (int k = 1; k <= km1; ++k) {
            if (k > kb && k <= ktcon) {
                const CW tem = WS(W_NQ1, k) * CVT(IN(delp, k)) / grav;
                if (WS(W_NQ1, k) < L(0.0)) tsumn = tsumn + tem;
                if (WS(W_NQ1, k) > L(0.0)) tsump = tsump + tem;
            }
        }
        if (tsump > L(0.0) && tsumn < L(0.0)) {
            if (tsump > wabs(tsumn)) rtnp = tsumn / tsump;
            else rtnp = tsump / tsumn;
        }
        for (int k = 1; k <= km1; ++k) {
            if (k > kb && k <= ktcon) {
                if (rtnp < L(0.0)) {
                    CW& q = WS(W_NQ1, k);
                    if (tsump > wabs(tsumn)) {
                        if (q < L(0.0)) q = L(0.0);
                        if (q > L(0.0)) q = (L(1.0) + rtnp) * q;
                    } else {
                        if (q < L(0.0)) q = (L(1.0) + rtnp) * q;
                        if (q > L(0.0)) q = L(0.0);
                    }
                }
            }
        }
    }
    // :2377-2466 tracers
    {
        const int indx = ntk - 2;
        for (int n = 1; n <= ntr; ++n) {
            const int CT = W_TR(T_CTR, n), DE = W_TR(T_DELLAE, n);
            for (int k = 1; k <= km; ++k)
                if (k > kb && k <= ktcon) WS(CT, k) = WS(CT, k) + WS(DE, k) * xmb * dt2;
            CW tsumn = L(0.0), tsump = L(0.0), rtnp = L(1.0);
            for (int k = 1; k <= km1; ++k) {
                if (k > kb && k <= ktcon) {
                    CW tem;
                    if (n == indx) {
                        CW dz;
                        if (k > 1) dz = WS(W_ZI, k) - WS(W_ZI, k - 1);
                        else dz = WS(W_ZI, k);
                        tem = WS(CT, k) * dz;
                    } else {
                        tem = WS(CT, k) * CVT(IN(delp, k)) / grav;
                    }
                    if (WS(CT, k) < L(0.0)) tsumn = tsumn + tem;
                    if (WS(CT, k) > L(0.0)) tsump = tsump + tem;
                }
            }
            if (tsump > L(0.0) && tsumn < L(0.0)) {
                if (tsump > wabs(tsumn)) rtnp = tsumn / tsump;
                else rtnp = tsump / tsumn;
            }
            for (int k = 1; k <= km1; ++k) {
                if (k > kb && k <= ktcon) {
                    if (rtnp < L(0.0)) {
                        CW& c = WS(CT, k);
                        if (tsump > wabs(tsumn)) {
                            if (c < L(0.0)) c = L(0.0);
                            if (c > L(0.0)) c = (L(1.0) + rtnp) * c;
                        } else {
                            if (c < L(0.0)) c = (L(1.0) + rtnp) * c;
                            if (c > L(0.0)) c = L(0.0);
                        }
                    }
                }
            }
            const int kk = n + 2;
            for (int k = 1; k <= km; ++k)
                if (k > kb && k <= ktcon) WS(W_NQTR(kk, ntr), k) = WS(CT, k);
        }
    }
    // :2516-2530
    for (int k = 1; k <= km; ++k) {
        if (k > kb && k <= ktcon) {
            CW q = CVT(0.01 * samf_fpvs((double)WS(W_NT1, k), p, tb));
            q = eps * q / (WS(W_PFLD, k) + epsm1 * q);
            WS(W_QESO, k) = wmax(q, L(1.e-8));
        }
    }
    // :2533-2548
    CW rntot = L(0.0), delqev = L(0.0), delq2 = L(0.0);
    bool flg = true;
    for (int k = km; k >= 1; --k)
        if (k < ktcon && k > kb) rntot = rntot + WS(W_PWO, k) * xmb * L(.001) * dt2;
    // :2555-2612 evaporating rain
    const CW evef = CVT(p.evef);
    for (int k = km; k >= 1; --k) {
        if (k <= kmax) {
            CW qevap = L(0.0);
            if (k < ktcon && k > kb)
                rn[i] = (KP)(CVT(rn[i]) + WS(W_PWO, k) * xmb * L(0.001) * dt2);
            if (flg && k < ktcon) {
                const CW nt = WS(W_NT1, k);
                const CW qcond = shevf * evef * (WS(W_NQ1, k) - WS(W_QESO, k))
                                 / (L(1.0) + el2orc * WS(W_QESO, k) / (nt * nt));
                const CW dp = L(1000.0) * WS(W_DEL, k);
                const CW factor = dp / grav;
                if (CVT(rn[i]) > L(0.0) && qcond < L(0.0)) {
                    qevap = -(qcond * (L(1.0) - EXPW(L(-.32) * SQRTW(dt2 * CVT(rn[i])))));
                    qevap = wmin(qevap, CVT(rn[i]) * L(1000.0) * grav / dp);
                    delq2 = delqev + L(.001) * qevap * factor;
                }
                if (CVT(rn[i]) > L(0.0) && qcond < L(0.0) && delq2 > rntot) {
                    qevap = L(1000.0) * grav * (rntot - delqev) / dp;
                    flg = false;
                }
                if (CVT(rn[i]) > L(0.0) && qevap > L(0.0)) {
                    const CW tem = L(.001) * factor;
                    const CW tem1 = qevap * tem;
                    if (tem1 > CVT(rn[i])) {
                        qevap = CVT(rn[i]) / tem;
                        rn[i] = 0.0;
                    } else {
                        rn[i] = (KP)(CVT(rn[i]) - tem1);
                    }
                    WS(W_NQ1, k) = WS(W_NQ1, k) + qevap;
                    WS(W_NT1, k) = WS(W_NT1, k) - elocp * qevap;
                    delqev = delqev + tem * qevap;
                }
            }
        }
    }
    // :2633-2641
    if (CVT(rn[i]) < L(0.0) || !flg) rn[i] = 0.0;
    ktop[i] = ktcon;
    kbot[i] = kbcon;
    kcnv[i] = 2;
    // :2644-2660 convective cloud water
    for (int k = 1; k <= km; ++k) {
        if (k >= kbcon && k < ktcon) {
            IN(cnvw, k) = (KP)(WS(W_CNVWT, k) * xmb * dt2);
            IN(cnvw, k) = (KP)(CVT(IN(cnvw, k)) * CVT(p.cscale));
        }
    }
    // :2665-2679 convective cloud cover
    for (int k = 1; k <= km; ++k) {
        if (k >= kbcon && k < ktcon) {
            IN(cnvc, k) = (KP)(L(0.04) * LOGW(L(1.0) + L(675.0) * WS(W_ETA, k) * xmb));
            IN(cnvc, k) = (KP)(wmin(CVT(IN(cnvc, k)), L(0.2)));
            IN(cnvc, k) = (KP)(wmax(CVT(IN(cnvc, k)), L(0.0)));
        }
    }
    // :2684-2708 detrained cloud water split by temperature
    if (p.ncloud > 0) {
        for (int k = 1; k <= km1; ++k) {
            if (k >= kbcon && k <= ktcon) {
                const CW tem = WS(W_DELLAL, k) * xmb * dt2;
                const CW tem1 = wmax(L(0.0), wmin(L(1.0), (tcr - WS(W_NT1, k)) * tcrf));
                if (WS(W_NQTR(2, ntr), k) > L(-999.0)) {
                    WS(W_NQTR(1, ntr), k) = WS(W_NQTR(1, ntr), k) + tem * tem1;
                    WS(W_NQTR(2, ntr), k) = WS(W_NQTR(2, ntr), k) + tem * (L(1.0) - tem1);
                } else {
                    WS(W_NQTR(1, ntr), k) = WS(W_NQTR(1, ntr), k) + tem;
                }
            }
        }
    }
    // :2730-2745 updraft mass flux
    for (int k = 1; k <= km; ++k)
        if (k >= kb && k < ktcon) IN(ud_mf, k) = (KP)(WS(W_ETA, k) * xmb * dt2);
    IN(dt_mf, ktcon - 1) = IN(ud_mf, ktcon - 1);
    // :2765-2789 TKE from shallow convection
    if (ntk > 0) {
        for (int k = 2; k <= km1; ++k) {
            if (k > kb && k < ktcon) {
                const CW tem = L(0.5) * (WS(W_ETA, k - 1) + WS(W_ETA, k)) * xmb;
                const CW tem1 = WS(W_PFLD, k) * L(100.0) / (rd * WS(W_NT1, k));
                const CW tem2 = wmax(sigmagfm, betaw);
                const CW ptem = tem / (tem2 * tem1);
                WS(W_NQTR(ntk, ntr), k) = WS(W_NQTR(ntk, ntr), k) + L(0.5) * tem2 * ptem * ptem;
            }
        }
    }
    return true;
}

// pd: the 22 doubles of SamfShalParams in declaration order; pi: its 6 ints.
extern "C" __global__ void samf_shal_run(const double* __restrict__ pd,
    const int* __restrict__ pi,
    const KP* __restrict__ psp, const KP* __restrict__ garea,
    const KP* __restrict__ hpbl, const int* __restrict__ islimsk,
    int* __restrict__ kcnv, const KP* __restrict__ delp,
    const KP* __restrict__ prslp, const KP* __restrict__ phil,
    const KP* __restrict__ dot, const KP* __restrict__ q1,
    const KP* __restrict__ t1, const KP* __restrict__ u1,
    const KP* __restrict__ v1, const KP* __restrict__ tkeh,
    const KP* __restrict__ qtr, KP* __restrict__ cnvw, KP* __restrict__ cnvc,
    KP* __restrict__ ud_mf, KP* __restrict__ dt_mf, int* __restrict__ kbot,
    int* __restrict__ ktop, KP* __restrict__ rn,
    KP* __restrict__ ten_t, KP* __restrict__ ten_u, KP* __restrict__ ten_v,
    KP* __restrict__ ten_q1, KP* __restrict__ dqtr,
    const double* __restrict__ tb, CW* __restrict__ ws)
{
    SamfShalParams p;
    p.cliq = pd[0]; p.cp = pd[1]; p.cvap = pd[2]; p.eps = pd[3]; p.epsm1 = pd[4];
    p.fv = pd[5]; p.grav = pd[6]; p.hvap = pd[7]; p.rd = pd[8]; p.rv = pd[9];
    p.t0c = pd[10]; p.delt = pd[11]; p.clam = pd[12]; p.c0s = pd[13]; p.c1 = pd[14];
    p.evef = pd[15]; p.pgcon = pd[16]; p.asolfac = pd[17]; p.cscale = pd[18];
    p.cat_adj_shal = pd[19]; p.c1xpvs = pd[20]; p.c2xpvs = pd[21];
    p.ncol = pi[0]; p.km = pi[1]; p.nn = pi[2]; p.ntr = pi[3]; p.ntk = pi[4]; p.ncloud = pi[5];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int ncol = p.ncol, km = p.km, nn = p.nn, ntr = p.ntr;
    if (i >= ncol) return;
    // :278-282 new_* start as the input state
    for (int k = 1; k <= km; ++k) {
        WS(W_NT1, k) = CVT(IN(t1, k));
        WS(W_NU1, k) = CVT(IN(u1, k));
        WS(W_NV1, k) = CVT(IN(v1, k));
        WS(W_NQ1, k) = CVT(IN(q1, k));
    }
    for (int n = 1; n <= nn; ++n)
        for (int k = 1; k <= km; ++k) WS(W_NQTR(n, ntr), k) = CVT(TR(qtr, k, n));
    samf_shal_column(i, p, psp, garea, hpbl, islimsk, kcnv, delp, prslp, phil,
                     dot, q1, t1, u1, v1, tkeh, qtr, cnvw, cnvc, ud_mf, dt_mf,
                     kbot, ktop, rn, tb, ws);
    // :2791-2800 tendencies
    const CW delt = CVT(p.delt);
    for (int k = 1; k <= km; ++k) {
        IN(ten_t, k) = (KP)((WS(W_NT1, k) - CVT(IN(t1, k))) / delt);
        IN(ten_u, k) = (KP)((WS(W_NU1, k) - CVT(IN(u1, k))) / delt);
        IN(ten_v, k) = (KP)((WS(W_NV1, k) - CVT(IN(v1, k))) / delt);
        IN(ten_q1, k) = (KP)((WS(W_NQ1, k) - CVT(IN(q1, k))) / delt);
    }
    for (int n = 1; n <= nn; ++n)
        for (int k = 1; k <= km; ++k)
            TR(dqtr, k, n) = (KP)((WS(W_NQTR(n, ntr), k) - CVT(TR(qtr, k, n))) / delt);
}
