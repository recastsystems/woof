// The Thompson scheme's lookup tables, integrated as WRF's own thompson_init does and to the same bits.
//
// WRF v4.6.1 phys/module_mp_thompson.F (d66e442f, public domain): startup constants and size bins
// (:590-900), qr_acr_qg (:4091), qr_acr_qs (:4313), freezeH2O (:4600), qi_aut_qs (:4806), table_Efrw
// (:4857), table_Efsw (:4921), table_dropEvap (:5011), and the Numerical Recipes gamma functions they
// call (:5257-5400).  TT_HAIL = 1 is its mp_physics 38 set with nine graupel densities; TT_FORK = 1 is
// NOAA-EMC/HRRR v4.1.21's WRF 3.9 generation, which the default 3 km suite reads.
//
// Every expression keeps the Fortran's order and precision: a REAL product stays binary32 until the
// statement that widens it, sums run in loop order, nothing is fused or regrouped.  The functions are
// glibc's (glibc_libm64.cuh).  The files are held to the SHA-256 pins of the tables WRF writes.
#ifndef GPUWM_THOMPSON_TABLES_CUH
#define GPUWM_THOMPSON_TABLES_CUH

// TT_FORK or TT_HAIL names the set; neither is the mp_physics 8 and 28 set of v4.6.1.  WRF's files of that
// set come from another compiler (other last bits), so the card's copy has its own pins
// (gpuwm/core/thompson_contract.py CARD_TABLE_ASSETS) and only a fast run reads it.
#ifndef TT_FORK
#define TT_FORK 0
#endif
#ifndef TT_HAIL
#define TT_HAIL 0
#endif

#define TT_NB 100
#define TT_NT 37
#if TT_FORK                 // snow and graupel content from 1e-5, graupel intercept from 1e4
#define TT_NS 28
#define TT_RS(i) tt_r[(i) + 9]
#define TT_N0G(i) ((i) < 19 ? tt_n0g[(i) + 18] : tt_n0r[(i) - 18])
#else
#define TT_NS 37
#define TT_RS(i) tt_r[i]
#define TT_N0G(i) tt_n0g[i]
#endif
#define TT_NRHG (TT_HAIL ? 9 : 1)

GL_TABLE float tt_r[37] = {  // rain, cloud, snow and graupel content, kg m-3
    1.e-6f,2.e-6f,3.e-6f,4.e-6f,5.e-6f,6.e-6f,7.e-6f,8.e-6f,9.e-6f,
    1.e-5f,2.e-5f,3.e-5f,4.e-5f,5.e-5f,6.e-5f,7.e-5f,8.e-5f,9.e-5f,
    1.e-4f,2.e-4f,3.e-4f,4.e-4f,5.e-4f,6.e-4f,7.e-4f,8.e-4f,9.e-4f,
    1.e-3f,2.e-3f,3.e-3f,4.e-3f,5.e-3f,6.e-3f,7.e-3f,8.e-3f,9.e-3f, 1.e-2f};
GL_TABLE float tt_n0r[37] = {
    1.e6f,2.e6f,3.e6f,4.e6f,5.e6f,6.e6f,7.e6f,8.e6f,9.e6f, 1.e7f,2.e7f,3.e7f,4.e7f,5.e7f,6.e7f,7.e7f,8.e7f,9.e7f,
    1.e8f,2.e8f,3.e8f,4.e8f,5.e8f,6.e8f,7.e8f,8.e8f,9.e8f, 1.e9f,2.e9f,3.e9f,4.e9f,5.e9f,6.e9f,7.e9f,8.e9f,9.e9f,
    1.e10f};
GL_TABLE float tt_n0g[37] = {
    1.e2f,2.e2f,3.e2f,4.e2f,5.e2f,6.e2f,7.e2f,8.e2f,9.e2f, 1.e3f,2.e3f,3.e3f,4.e3f,5.e3f,6.e3f,7.e3f,8.e3f,9.e3f,
    1.e4f,2.e4f,3.e4f,4.e4f,5.e4f,6.e4f,7.e4f,8.e4f,9.e4f, 1.e5f,2.e5f,3.e5f,4.e5f,5.e5f,6.e5f,7.e5f,8.e5f,9.e5f,
    1.e6f};
GL_TABLE float tt_ri[64] = {
    1.e-10f,2.e-10f,3.e-10f,4.e-10f,5.e-10f,6.e-10f,7.e-10f,8.e-10f,9.e-10f,
    1.e-9f,2.e-9f,3.e-9f,4.e-9f,5.e-9f,6.e-9f,7.e-9f,8.e-9f,9.e-9f,
    1.e-8f,2.e-8f,3.e-8f,4.e-8f,5.e-8f,6.e-8f,7.e-8f,8.e-8f,9.e-8f,
    1.e-7f,2.e-7f,3.e-7f,4.e-7f,5.e-7f,6.e-7f,7.e-7f,8.e-7f,9.e-7f,
    1.e-6f,2.e-6f,3.e-6f,4.e-6f,5.e-6f,6.e-6f,7.e-6f,8.e-6f,9.e-6f,
    1.e-5f,2.e-5f,3.e-5f,4.e-5f,5.e-5f,6.e-5f,7.e-5f,8.e-5f,9.e-5f,
    1.e-4f,2.e-4f,3.e-4f,4.e-4f,5.e-4f,6.e-4f,7.e-4f,8.e-4f,9.e-4f, 1.e-3f};
GL_TABLE float tt_nt[55] = {  // ice and ice-nuclei number, m-3
    1.f,2.f,3.f,4.f,5.f,6.f,7.f,8.f,9.f, 1.e1f,2.e1f,3.e1f,4.e1f,5.e1f,6.e1f,7.e1f,8.e1f,9.e1f,
    1.e2f,2.e2f,3.e2f,4.e2f,5.e2f,6.e2f,7.e2f,8.e2f,9.e2f, 1.e3f,2.e3f,3.e3f,4.e3f,5.e3f,6.e3f,7.e3f,8.e3f,9.e3f,
    1.e4f,2.e4f,3.e4f,4.e4f,5.e4f,6.e4f,7.e4f,8.e4f,9.e4f, 1.e5f,2.e5f,3.e5f,4.e5f,5.e5f,6.e5f,7.e5f,8.e5f,9.e5f,
    1.e6f};
GL_TABLE float tt_tc[9] = {-0.01f, -5.f, -10.f, -15.f, -20.f, -25.f, -30.f, -35.f, -40.f};
GL_TABLE float tt_sa[10] = {5.065339f, -0.062659f, -3.032362f, 0.029469f, -0.000285f,
                            0.31255f, 0.000204f, 0.003199f, 0.0f, -0.015952f};
GL_TABLE float tt_sb[10] = {0.476221f, -0.015896f, 0.165977f, 0.007468f, -0.000141f,
                            0.060366f, 0.000079f, 0.000594f, 0.0f, -0.003577f};
#if TT_HAIL                 // nine graupel densities; without them one, and Thompson et al. (2008) fall speeds
GL_TABLE float tt_rhog[9] = {50.f, 100.f, 200.f, 300.f, 400.f, 500.f, 600.f, 700.f, 800.f};
GL_TABLE float tt_avg[9] = {45.9173813f, 67.0867386f, 98.0158463f, 122.353378f, 143.204224f,
                            161.794724f, 178.762115f, 194.488785f, 209.225876f};
#define TT_BVG 0.640961647f
#else
GL_TABLE float tt_rhog[1] = {TT_FORK ? 500.f : 400.f};
GL_TABLE float tt_avg[1] = {442.0f};
#define TT_BVG 0.89f
#endif
#define TT_PI 3.1415926536f
#define TT_RHOW 1000.0f
#define TT_AMR (TT_PI * TT_RHOW / 6.0f)
#define TT_AMI (TT_PI * 890.0f / 6.0f)
#define TT_AMS 0.069f
#define TT_D0C 1.E-6f
#define TT_D0R 50.E-6f
#if TT_FORK
#define TT_D0S 200.E-6f
#define TT_D0G 250.E-6f
#define TT_RHOG_XM0 500.0f
#else
#define TT_D0S 300.E-6f
#define TT_D0G 350.E-6f
#define TT_RHOG_XM0 800.0f
#endif

struct TtConst {
    double Dc[100], dtc[100], Di[100], dti[100], Dr[100], dtr[100], Ds[100], dts[100], Dg[100], dtg[100], tNc[100];
    double massc[100], massr[100], masss[100], massg[9][100], vr[100], vs[100], vg[9][100];
    double lamr0, lamg0;                       // (crg(3)*org2*org1)**obmr and graupel's, as binary32 values
    float amg[9], crg1, crg2, crg3, cgg1, cgg2, cgg3, org1, org2, ogg1, ogg2, cig1, cig2, oig1;
    float ore1, obmr, oams, xm0g, D0i;
    float cce1[15], ccg2[15], ocg1[15];
};

GL_FN float tt_gammln(float xx) {
    const double cof[6] = {76.18009172947146, -86.50532032941677, 24.01409824083091,
                           -1.231739572450155, .1208650973866179e-2, -.5395239384953e-5};
    double x = (double)xx, y = x, tmp = x + 5.5;
    tmp = (x + 0.5) * TT_LOG(tmp) - tmp;
    double ser = 1.000000000190015;
    for (int j = 0; j < 6; ++j) { y = y + 1.0; ser = ser + cof[j] / y; }
    return (float)(tmp + TT_LOG(2.5066282746310005 * ser / x));
}
GL_FN float tt_wgamma(float y) { return TT_EXPF(tt_gammln(y)); }
GL_FN float tt_gammp(float a, float x) {
    if (x < 0.f || a <= 0.f) return 0.f;
    float gln = tt_gammln(a);
    if (x < a + 1.f) {
        if (x <= 0.f) return 0.f;
        float ap = a, sum = 1.f / a, del = sum;
        for (int n = 1; n <= 100; ++n) {
            ap = ap + 1.f;
            del = del * x / ap;
            sum = sum + del;
            if (TT_FABSF(del) < TT_FABSF(sum) * 3.E-7f) break;
        }
        return sum * TT_EXPF(-x + a * TT_LOGF(x) - gln);
    }
    const float fpmin = 1.E-30f;
    float b = x + 1.f - a, c = 1.f / fpmin, d = 1.f / b, h = d;
    for (int i = 1; i <= 100; ++i) {
        float an = -(float)i * ((float)i - a);
        b = b + 2.f;
        d = an * d + b;
        if (TT_FABSF(d) < fpmin) d = fpmin;
        c = b + an / c;
        if (TT_FABSF(c) < fpmin) c = fpmin;
        d = 1.f / d;
        float del = d * c;
        h = h * del;
        if (TT_FABSF(del - 1.f) < 3.E-7f) break;
    }
    return 1.f - TT_EXPF(-x + a * TT_LOGF(x) - gln) * h;
}
GL_FN double tt_powi(double x, int m) {  // libgcc __powidf2
    unsigned n = (unsigned)m;
    double y = n % 2 ? x : 1.0;
    while (n >>= 1) { x = x * x; if (n % 2) y = y * x; }
    return y;
}
// XSTEP = exp((n-1)/nb * log(x_end/x_1) + log(x_1)), the logarithmic bin edges
GL_FN void tt_bins(double x1, double xe, double *d, double *dt, double scale) {
    double span = TT_LOG(xe / x1), base = TT_LOG(x1), low = x1;
    for (int n = 1; n <= TT_NB; ++n) {
        double high = n == TT_NB ? xe : TT_EXP((double)n / (double)TT_NB * span + base);
        d[n - 1] = TT_SQRT(low * high) * scale;
        if (dt) dt[n - 1] = high - low;
        low = high;
    }
}
GL_FN double tt_vr(double d) {
    return (double)-0.1021f + (double)4.932E3f * d - (double)0.9551E6f * d * d + (double)0.07934E9f * d * d * d
           - (double)0.002362E12f * d * d * d * d;
}
GL_FN int tt_nu(double tnc) {
    int nu = (int)TT_ROUND((double)1000.E6f / tnc) + 2;
    return nu < 15 ? nu : 15;
}

GL_FN void tt_setup(TtConst *c) {
    c->ore1 = 1.f / 4.0f; c->obmr = 1.f / 3.0f; c->oams = 1.f / TT_AMS;
    c->crg1 = tt_wgamma(4.0f); c->crg2 = tt_wgamma(1.0f); c->crg3 = tt_wgamma(4.0f);
    c->org1 = 1.f / c->crg1; c->org2 = 1.f / c->crg2;
    c->cgg1 = c->crg1; c->cgg2 = c->crg2; c->cgg3 = c->crg3; c->ogg1 = c->org1; c->ogg2 = c->org2;
    c->cig1 = tt_wgamma(1.0f); c->cig2 = tt_wgamma(4.0f); c->oig1 = 1.f / c->cig1;
    c->lamr0 = (double)TT_POWF(c->crg3 * c->org2 * c->org1, c->obmr);
    c->lamg0 = (double)TT_POWF(c->cgg3 * c->ogg2 * c->ogg1, c->obmr);
    for (int n = 1; n <= 15; ++n) {
        c->cce1[n - 1] = (float)n + 1.f;
        c->ccg2[n - 1] = tt_wgamma(3.0f + (float)n + 1.f);
        c->ocg1[n - 1] = 1.f / tt_wgamma((float)n + 1.f);
    }
    // constants the Fortran compiler folds: one rounding of the exact power
    float amgx = TT_PI * TT_RHOG_XM0 / 6.0f;
    c->xm0g = amgx * (float)((double)TT_D0G * (double)TT_D0G * (double)TT_D0G);
    c->D0i = (float)TT_POW((double)(1.E-12f / TT_AMI), (double)(1.f / 3.0f));
    double d = (double)TT_D0C;
    c->Dc[0] = d; c->dtc[0] = d;
    for (int n = 1; n < TT_NB; ++n) { c->Dc[n] = c->Dc[n - 1] + 1.0e-6; c->dtc[n] = c->Dc[n] - c->Dc[n - 1]; }
    tt_bins((double)c->D0i, (TT_FORK ? 5.0 : 2.0) * (double)TT_D0S, c->Di, c->dti, 1.0);
    tt_bins((double)TT_D0R, 0.005, c->Dr, c->dtr, 1.0);
    tt_bins((double)TT_D0S, 0.02, c->Ds, c->dts, 1.0);
    tt_bins((double)TT_D0G, 0.05, c->Dg, c->dtg, 1.0);
    tt_bins(1.0, 3000.0, c->tNc, 0, 1.0e6);
    for (int g = 0; g < TT_NRHG; ++g) c->amg[g] = TT_PI * tt_rhog[g] / 6.0f;
    for (int n = 0; n < TT_NB; ++n) {
        c->massc[n] = (double)TT_AMR * TT_POW(c->Dc[n], 3.0);
        c->massr[n] = (double)TT_AMR * TT_POW(c->Dr[n], 3.0);
        c->masss[n] = (double)TT_AMS * (c->Ds[n] * c->Ds[n]);
        c->vr[n] = tt_vr(c->Dr[n]);
        c->vs[n] = (double)(1.5f * 40.0f) * TT_POW(c->Ds[n], (double)0.55f) * TT_EXP((double)-100.0f * c->Ds[n]);
        double cube = TT_POW(c->Dg[n], 3.0), fall = TT_POW(c->Dg[n], (double)TT_BVG);
        for (int g = 0; g < TT_NRHG; ++g) {
            c->massg[g][n] = (double)c->amg[g] * cube;
            c->vg[g][n] = (double)tt_avg[g] * fall;
        }
    }
}
// The exponential distribution of rain (or graupel) at one content and intercept: N(D) dD on the 100 bins.
GL_FN void tt_slope(float n0x, float am, float gam1, float gam2, float ore, double lam0, float content,
                    double *lam, double *n0) {
    double lam_exp = (double)TT_POWF(n0x * am * gam1 / content, ore);
    *lam = lam_exp * lam0;
    *n0 = (double)n0x / ((double)gam2 * lam_exp) * *lam;
}
GL_FN void tt_rain(const TtConst *c, int k, int m, double *n_r) {
    double lam, n0;
    tt_slope(tt_n0r[k], TT_AMR, c->crg1, c->crg2, c->ore1, c->lamr0, tt_r[m], &lam, &n0);
    for (int n = 0; n < TT_NB; ++n) n_r[n] = n0 * TT_EXP(-lam * c->Dr[n]) * c->dtr[n];
}
GL_FN void tt_graupel(const TtConst *c, int i, int j, int g, double *n_g) {
    double lam, n0;
    tt_slope(TT_N0G(i), c->amg[g], c->cgg1, c->cgg2, c->ore1, c->lamg0, TT_RS(j), &lam, &n0);
    for (int n = 0; n < TT_NB; ++n) n_g[n] = n0 * TT_EXP(-lam * c->Dg[n]) * c->dtg[n];
}
// Rain collecting graupel and the reverse: PI/4 * Ef * (Dg+Dr)^2 * |dv| on every bin pair, one density.
GL_FN double tt_sweep(double ef, double d, double dr, double dv) { return ef * (d + dr) * (d + dr) * dv; }

GL_FN void tt_qg_cell(const TtConst *c, int g, const double *n_g, const double *n_r, float r_r, double *out) {
    const double ef = (double)(TT_PI * .25f * 0.75f);
    double t1 = 0, z1 = 0, y1 = 0, t2 = 0, y2 = 0, z2 = 0;
    for (int n2 = 0; n2 < TT_NB; ++n2) {
        const double nr = n_r[n2], mr = c->massr[n2], vr = c->vr[n2], dr = c->Dr[n2];
        for (int n = 0; n < TT_NB; ++n) {
            const double vg = c->vg[g][n], ng = n_g[n];
            // where one falls faster the other's half of the pair is +0 and leaves its sum as it was
            if (vr > vg) {
                double s = tt_sweep(ef, c->Dg[n], dr, 0.5 * ((vr - vg) + TT_FABS(vr - vg)));
                t1 = t1 + s * c->massg[g][n] * ng * nr;
                z1 = z1 + s * mr * ng * nr;
                y1 = y1 + s * ng * nr;
            } else {
                double s = tt_sweep(ef, c->Dg[n], dr, 0.5 * ((vg - vr) + TT_FABS(vg - vr)));
                t2 = t2 + s * mr * ng * nr;
                y2 = y2 + s * ng * nr;
#if TT_FORK
                z2 = z2 + s * c->massg[g][n] * ng * nr;
#endif
            }
        }
    }
    double cap = (double)r_r;
    // the file's record order; the WRF 3.9 generation has one more record, tmg_gacr
    out[0] = t1; out[1] = z1 < cap ? z1 : cap; out[2] = t2;
    out[TT_FORK ? 4 : 3] = y1; out[TT_FORK ? 5 : 4] = y2;
#if TT_FORK
    out[3] = z2;
#endif
    (void)z2;
}

GL_FN double tt_field(const float *s, float tc, float m) {  // Field et al. (2005) moment fit, binary32
    float v = s[0] + s[1] * tc + s[2] * m + s[3] * tc * m + s[4] * tc * tc + s[5] * m * m + s[6] * tc * tc * m
              + s[7] * tc * m * m + s[8] * tc * tc * tc + s[9] * m * m * m;
    return (double)v;
}
GL_FN void tt_snow(const TtConst *c, int i, int j, double *n_s) {
    float sa[10], sb[10];
    for (int n = 0; n < 10; ++n) { sa[n] = tt_sa[n]; sb[n] = tt_sb[n]; }
    const float tc = tt_tc[j];
    double m2 = (double)(TT_RS(i) * c->oams) * 1.0;
    double a = TT_POW(10.0, tt_field(sa, tc, 2.0f)), b = tt_field(sb, tc, 2.0f);
    double second = TT_POW(m2 / a, 1.0 / b);
#ifdef TT_SNOW_MOMENT
    // Snow's mass goes with the square of its size (bm_s = 2), so rs / am_s IS the second moment, and mp_thompson
    // takes it so in every step.  qr_acr_qs has the two cases of its own comment the wrong way round and sends the
    // second moment through the fit once more.
    second = m2;
#endif
    a = TT_POW(10.0, tt_field(sa, tc, 3.0f)); b = tt_field(sb, tc, 3.0f);
    double m3 = a * TT_POW(second, b), om3 = 1.0 / m3;
    double mrat = m2 * (m2 * om3) * (m2 * om3) * (m2 * om3), m0 = TT_POW(m2 * om3, (double)0.6357f);
    double slam1 = m2 * om3 * (double)20.78f, slam2 = m2 * om3 * (double)3.29f;
    for (int n = 0; n < TT_NB; ++n)
        n_s[n] = mrat * ((double)490.6f * TT_EXP(-slam1 * c->Ds[n])
                 + (double)17.46f * m0 * TT_POW(c->Ds[n], (double)0.6357f) * TT_EXP(-slam2 * c->Ds[n])) * c->dts[n];
}
GL_FN void tt_qs_cell(const TtConst *c, const double *n_s, const double *n_r, float r_r, double *out) {
    const double ef = (double)(TT_PI * .25f * 0.95f);
    double t[12];
    for (int q = 0; q < 12; ++q) t[q] = 0.0;
    for (int n2 = 0; n2 < TT_NB; ++n2) {
        const double nr = n_r[n2], mr = c->massr[n2], vr = c->vr[n2], dr = c->Dr[n2];
        for (int n = 0; n < TT_NB; ++n) {
            const double vs = c->vs[n], ms = c->masss[n], ns = n_s[n];
            const int big = mr > (double)1.5f * ms;
            double s1 = tt_sweep(ef, c->Ds[n], dr, 0.5 * ((vr - vs) + TT_FABS(vr - vs)));
            double s2 = tt_sweep(ef, c->Ds[n], dr, 0.5 * ((vs - vr) + TT_FABS(vs - vr)));
            double *p = big ? t : t + 2, *q = big ? t + 4 : t + 6;
            p[0] = p[0] + s1 * ms * ns * nr;            // tcs_racs
            p[1] = p[1] + s1 * mr * ns * nr;            // tmr_racs
            q[0] = q[0] + s2 * mr * ns * nr;            // tcr_sacr
            q[1] = q[1] + s2 * ms * ns * nr;            // tms_sacr
            double *u = t + (big ? 8 : 9), *w = t + (big ? 10 : 11);
            *u = *u + s1 * ns * nr;                     // tnr_racs
            *w = *w + s2 * ns * nr;                     // tnr_sacr
        }
    }
    double cap = (double)r_r;
    for (int q = 0; q < 12; ++q) out[q] = t[q];
    if (!(t[1] < cap)) out[1] = cap;
}

// ALOG10.  The HRRR set's library (glibc 2.43) rounds it correctly; the v4.6.1 set's (2.35) is fdlibm's.
GL_FN float tt_log10f(float x) {
#if TT_FORK
    return (float)(TT_LOG((double)x) * 0.43429448190325182765);
#else
    unsigned hx = gl_uf(x);
    int k = (int)(hx >> 23) - 127, i = k < 0;
    float y = (float)(k + i);
    float z = y * 7.9034151668e-07f + 4.3429449201e-01f * TT_LOGF(gl_f((hx & 0x007fffffu) | ((unsigned)(127 - i) << 23)));
    return z + y * 3.0102920532e-01f;
#endif
}
// Freezing of rain and cloud drops: chance of freezing on the 100 bins at one temperature and nuclei number.
GL_FN void tt_freeze_prob(const double *mass, int k, int m, double *prob) {
    float adj = 3.0f - tt_log10f(tt_nt[m]);
    adj = adj < 3.0f ? adj : 3.0f; adj = adj > -3.0f ? adj : -3.0f;
    double texp = TT_EXP((double)(k + 1) - (double)adj * 1.0) - 1.0;
    const double orho_w = (double)(1.f / TT_RHOW);
    for (int n = 0; n < TT_NB; ++n) {
        double vol = mass[n] * orho_w;
        double p = 1.0 - TT_EXP(-120.0 * vol * 5.2e-4 * texp);
#if TT_FORK                  // WRF 3.9 lets it go below zero for the coldest-needing nuclei at -1 C
        prob[n] = p;
#else
        prob[n] = p > 0.0 ? p : 0.0;
#endif
    }
}
GL_FN void tt_freeze_rain(const TtConst *c, const double *n_r, const double *prob, float r_r, double *out) {
    double s1 = 0, s2 = 0, n1 = 0, n2 = 0;
    for (int n = TT_NB - 1; n >= 0; --n) {
        double pn = prob[n] * n_r[n];
        if (c->massr[n] < (double)c->xm0g) { n1 = n1 + pn; s1 = s1 + pn * c->massr[n]; }
        else { n2 = n2 + pn; s2 = s2 + pn * c->massr[n]; }
        if (s1 + s2 >= (double)r_r) break;
    }
    out[0] = s1; out[1] = n1; out[2] = s2; out[3] = n2;
}
GL_FN void tt_cloud(const TtConst *c, int i, int j, double *n_c) {
    int nu = tt_nu(c->tNc[j]);
    double lam = TT_POW(c->tNc[j] * (double)TT_AMR * (double)c->ccg2[nu - 1] * (double)c->ocg1[nu - 1] / (double)tt_r[i],
                        (double)c->obmr);
    double n0 = c->tNc[j] * (double)c->ocg1[nu - 1] * TT_POW(lam, (double)c->cce1[nu - 1]);
    for (int n = 0; n < TT_NB; ++n)
        n_c[n] = n0 * tt_powi(c->Dc[n], nu) * TT_EXP(-lam * c->Dc[n]) * c->dtc[n];
}
GL_FN void tt_freeze_cloud(const TtConst *c, const double *n_c, const double *prob, float r_c, double tnc, double *out) {
    double s = 0, t = 0;
    for (int n = TT_NB - 1; n >= 0; --n) {
        double pn = prob[n] * n_c[n], next = t + pn;
        t = next < tnc ? next : tnc;
        s = s + pn * c->massc[n];
        if (s >= (double)r_c) break;
    }
    out[0] = s; out[1] = t;
}

GL_FN void tt_ice(const TtConst *c, int i, int j, double *ps, double *ni, double *ide) {
    double lam = (double)TT_POWF(TT_AMI * c->cig2 * c->oig1 * tt_nt[j] / tt_ri[i], c->obmr);
    double mean = (double)(3.0f + 0.0f + 1.f) / lam;
    double n0 = (double)(tt_nt[j] * c->oig1) * lam, t1 = 0, t2 = 0;
    if ((float)mean > 5.f * TT_D0S) { t1 = (double)tt_ri[i]; t2 = (double)tt_nt[j]; *ide = 0.0; }
    else if ((float)mean < c->D0i) { *ide = 1.0; }
    else {
        *ide = (double)tt_gammp(2.0f, (float)(lam * (double)TT_D0S)) * 1.0;
        for (int n = 0; n < TT_NB; ++n) {
            double nn = n0 * TT_EXP(-lam * c->Di[n]) * c->dti[n];
            if (c->Di[n] >= (double)TT_D0S) { t1 = t1 + nn * (double)TT_AMI * TT_POW(c->Di[n], 3.0); t2 = t2 + nn; }
        }
    }
    *ps = t1; *ni = t2;
}
GL_FN double tt_capture(double dc, double d, double v, double p) {  // Beard and Grover (1974)
    double stokes = dc * dc * v * (double)TT_RHOW / ((double)(9.f * 1.718E-5f) * d);
    double reynolds = (double)9.f * stokes / (p * p * (double)TT_RHOW);
    double f = TT_LOG(reynolds), g = -0.1007 - 0.358 * f + 0.0261 * f * f, k0 = TT_EXP(g);
    double z = TT_LOG(stokes / (k0 + 1.e-15)), h = 0.1465 + 1.302 * z - 0.607 * z * z + 0.293 * z * z * z;
    double yc0 = 2.0 / (double)TT_PI * TT_ATAN(h);
    return (yc0 + p) * (yc0 + p) / ((1.0 + p) * (1.0 + p));
}
GL_FN double tt_clip(double e) {
    float v = (float)e;
    v = v < 0.95f ? v : 0.95f;
    return (double)(v > 0.f ? v : 0.f);
}
GL_FN double tt_efrw(const TtConst *c, int i, int j) {
    double d = c->Dr[i], dc = c->Dc[j], p = dc / d, x, e;
    if (d < (double)50.E-6f || dc < (double)3.E-6f) return 0.0;
    if (p > (double)0.25f) {
        x = dc * 1.e6;
        if (d < (double)75.e-6f) e = (double)0.026794f * x - (double)0.20604f;
        else if (d < (double)125.e-6f) e = (double)-0.00066842f * x * x + (double)0.061542f * x - (double)0.37089f;
        else if (d < (double)175.e-6f) e = (double)4.091e-06f * x * x * x * x - (double)0.00030908f * x * x * x
                 + (double)0.0066237f * x * x - (double)0.0013687f * x - (double)0.073022f;
        else if (d < (double)250.e-6f) e = (double)9.6719e-5f * x * x * x - (double)0.0068901f * x * x
                 + (double)0.17305f * x - (double)0.65988f;
        else if (d < (double)350.e-6f) e = (double)9.0488e-5f * x * x * x - (double)0.006585f * x * x
                 + (double)0.16606f * x - (double)0.56125f;
        else e = (double)0.00010721f * x * x * x - (double)0.0072962f * x * x + (double)0.1704f * x - (double)0.46929f;
    } else e = tt_capture(dc, d, tt_vr(d), p);
    return tt_clip(e);
}
GL_FN double tt_efsw(const TtConst *c, int i, int j) {
    double d = c->Ds[i], dc = c->Dc[j];
    double vtc = (double)1.19E4f * (1.0e4 * dc * dc * 0.25);
    double vts = (double)40.0f * TT_POW(d, (double)0.55f) * TT_EXP((double)-100.0f * d) - vtc;
    double dm = TT_POW((double)TT_AMS * (d * d) / (double)TT_AMR, (double)c->obmr), p = dc / dm;
    if (p > (double)0.25f || d < (double)TT_D0S || dc < (double)6.E-6f || vts < (double)1.E-3f) return 0.0;
    return tt_clip(tt_capture(dc, dm, vts, p));
}
#endif
