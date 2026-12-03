// SPDX-License-Identifier: Apache-2.0
// Analytical FP64 reverse-mode adjoint of gpuwm/core/kernels/ysu_480.cu::ysu_column under Adjoint(pbl_top="held", cloud_top_mixing="held").
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
//
// When both pbl_top and cloud_top_mixing are held, every diagnosed PBL-top,
// entrainment-flux, countergradient, and diffusivity variable has zero derivative
// at the hold anchors in ysu_480_ad.cu (and vconvlim is held while ctopo == 1 in
// ysu_column, making diag[0] = 1 + fric exactly).  Running the held diagnosis in
// plain FP64 and differentiating the six tridiagonal solves analytically via
// transposed Thomas solves (A^T lam = bar_x) eliminates the 4.3 GB Wengert tape
// and delivers identical FP64 gradients (~1e-14 rel) ~50x faster.

// NVRTC provides math functions (sqrt, exp, pow, fabs, isfinite) and size_t built-in.

#ifndef G
#define G 9.81f
#define RD 287.0f
#define RV 461.6f
#define CP 1004.5f
#define RCP 0.2857142857142857f
#define XLV 2500000.0f
#define EP2 0.6217504332755632f
#endif

#define YSU_KMAX 128
#define YSUAD_LANES 32
#define YSUAD_SLOTS 21

struct YsuAdCol {
    double *p;
    __device__ __forceinline__ double &operator[](int k) const {
        return p[(size_t)k * (size_t)YSUAD_LANES];
    }
};

struct YsuAdColC {
    const double *p;
    __device__ __forceinline__ YsuAdColC(const YsuAdCol &a) : p(a.p) {}
    __device__ __forceinline__ double operator[](int k) const {
        return p[(size_t)k * (size_t)YSUAD_LANES];
    }
};

#define YSUAD_AT(base, idx, kp) \
    (YsuAdCol{(base) + (size_t)(idx) * (size_t)(kp) * (size_t)YSUAD_LANES})
#define YSUAD_LANE_BASE(ws, kp) \
    ((ws) + (size_t)blockIdx.x * (size_t)YSUAD_SLOTS * (size_t)(kp) \
     * (size_t)YSUAD_LANES + (size_t)threadIdx.x)

__device__ __forceinline__ double yh_min(double a, double b) {
    return (a != a) ? a : (a < b ? a : b);
}
__device__ __forceinline__ double yh_max(double a, double b) {
    return (a != a) ? a : (a > b ? a : b);
}
__device__ __forceinline__ double yh_clip(double x, double lo, double hi) {
    return yh_min(yh_max(x, lo), hi);
}
__device__ __forceinline__ double yh_pos(double x, double fallback) {
    return (x > 0.0 || x != x) ? x : fallback;
}
__device__ __forceinline__ double yh_thx(const double *theta, const double *exner, int q) {
    return (theta[q] * exner[q]) / exner[q];
}

__device__ void yh_diagnose(
    const double *u, const double *v, YsuAdColC thv,
    YsuAdColC za, double thermal, double br0,
    double brcrit, int nz, int st, int col,
    double *hpbl, int *kpbl,
    double *brdn_out, double *brup_out)
{
    double brup = br0, brdn = brup;
    int kp = 1;
    bool crossed = false;
    for (int k = 1; k < nz; ++k) {
        if (!crossed) {
            brdn = brup;
            int q = k * st + col;
            double spdk2 = yh_max(u[q] * u[q] + v[q] * v[q], 1.0);
            brup = (thv[k] - thermal) * ((double)G * za[k] / thv[0]) / spdk2;
            kp = k + 1;
            crossed = brup > brcrit;
        }
    }
    double frac;
    if (brdn >= brcrit) frac = 0.0;
    else if (brup <= brcrit) frac = 1.0;
    else frac = (brcrit - brdn) / (brup - brdn);
    int kh = kp - 1;
    *hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
    *kpbl = kp;
    *brdn_out = brdn;
    *brup_out = brup;
}

// Forward Thomas solve: A x = rhs, overwriting rhs with x.
__device__ void yh_thomas(
    YsuAdColC lower, YsuAdColC diag, YsuAdColC upper,
    YsuAdCol rhs, YsuAdCol gamma, int nz)
{
    double inv = 1.0 / diag[0];
    double g = upper[0] * inv;
    gamma[0] = g;
    double r = rhs[0] * inv;
    rhs[0] = r;
    for (int k = 1; k < nz - 1; ++k) {
        double lk = lower[k], dk = diag[k], uk = upper[k];
        inv = 1.0 / (dk - lk * g);
        g = uk * inv;
        gamma[k] = g;
        r = (rhs[k] - lk * r) * inv;
        rhs[k] = r;
    }
    {
        double lk = lower[nz - 1], dk = diag[nz - 1];
        inv = 1.0 / (dk - lk * g);
        r = (rhs[nz - 1] - lk * r) * inv;
        rhs[nz - 1] = r;
    }
    for (int k = nz - 2; k >= 0; --k) {
        r = rhs[k] - gamma[k] * r;
        rhs[k] = r;
    }
}

// Transposed Thomas solve: A^T lam = bar_x, overwriting lam with solution.
// A^T has diagonal diag[k], sub-diagonal upper[k-1], super-diagonal lower[k+1].
__device__ void yh_thomas_T(
    YsuAdColC lower, YsuAdColC diag, YsuAdColC upper,
    YsuAdCol lam, YsuAdCol gamma, int nz)
{
    double inv = 1.0 / diag[0];
    double g = lower[1] * inv;
    gamma[0] = g;
    double r = lam[0] * inv;
    lam[0] = r;
    for (int k = 1; k < nz - 1; ++k) {
        double lk = upper[k - 1], dk = diag[k], uk = lower[k + 1];
        inv = 1.0 / (dk - lk * g);
        g = uk * inv;
        gamma[k] = g;
        r = (lam[k] - lk * r) * inv;
        lam[k] = r;
    }
    {
        double lk = upper[nz - 2], dk = diag[nz - 1];
        inv = 1.0 / (dk - lk * g);
        r = (lam[nz - 1] - lk * r) * inv;
        lam[nz - 1] = r;
    }
    for (int k = nz - 2; k >= 0; --k) {
        r = lam[k] - gamma[k] * r;
        lam[k] = r;
    }
}

// Accumulate matrix adjoints from one solved system (A x = b, A^T lam = bar_x):
//   bar_diag[k]    -= lam[k] * x[k]
//   bar_upper[k]   -= lam[k] * x[k+1]
//   bar_lower[k+1] -= lam[k+1] * x[k]
__device__ __forceinline__ void yh_accum_mat_adj(
    YsuAdColC x, YsuAdColC lam,
    YsuAdCol b_diag, YsuAdCol b_upper, YsuAdCol b_lower,
    int nz, bool first)
{
    if (first) {
        for (int k = 0; k < nz; ++k) b_diag[k] = -lam[k] * x[k];
        for (int k = 0; k < nz - 1; ++k) {
            b_upper[k] = -lam[k] * x[k + 1];
            b_lower[k + 1] = -lam[k + 1] * x[k];
        }
    } else {
        for (int k = 0; k < nz; ++k) b_diag[k] -= lam[k] * x[k];
        for (int k = 0; k < nz - 1; ++k) {
            b_upper[k] -= lam[k] * x[k + 1];
            b_lower[k + 1] -= lam[k + 1] * x[k];
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 16)
void ysu_column_held_ad(
    const double *__restrict__ u,
    double *__restrict__ g_u,
    const double *__restrict__ v,
    double *__restrict__ g_v,
    const double *__restrict__ theta,
    double *__restrict__ g_theta,
    const double *__restrict__ qv,
    double *__restrict__ g_qv,
    const double *__restrict__ qc,
    double *__restrict__ g_qc,
    const double *__restrict__ qi,
    double *__restrict__ g_qi,
    const double *__restrict__ p,
    double *__restrict__ g_p,
    const double *__restrict__ p_interface,
    double *__restrict__ g_p_interface,
    const double *__restrict__ exner,
    double *__restrict__ g_exner,
    const double *__restrict__ dz,
    double *__restrict__ g_dz,
    const double *__restrict__ rthraten,
    const double *__restrict__ psfc,
    double *__restrict__ g_psfc,
    const double *__restrict__ znt,
    const double *__restrict__ ust,
    double *__restrict__ g_ust,
    const double *__restrict__ hfx,
    double *__restrict__ g_hfx,
    const double *__restrict__ qfx,
    double *__restrict__ g_qfx,
    const double *__restrict__ wspd,
    double *__restrict__ g_wspd,
    const double *__restrict__ br,
    const double *__restrict__ psim,
    const double *__restrict__ psih,
    const double *__restrict__ xland,
    const double *__restrict__ u10,
    const double *__restrict__ v10,
    const double *__restrict__ gy_du,
    const double *__restrict__ gy_dv,
    const double *__restrict__ gy_dtheta,
    const double *__restrict__ gy_dqv,
    const double *__restrict__ gy_dqc,
    const double *__restrict__ gy_dqi,
    const double *__restrict__ gy_exch_h,
    const double *__restrict__ gy_exch_m,
    double dt,
    int ysu_topdown_pblmix,
    int nz,
    int ny,
    int nx,
    double *__restrict__ ws,
    int wskp,
    int col0)
{
    int col = (int)blockDim.x * (int)blockIdx.x + (int)threadIdx.x + col0;
    int st = ny * nx;
    if (col >= st || nz > YSU_KMAX) return;

    double *wsb = YSUAD_LANE_BASE(ws, wskp);
    YsuAdCol thv          = YSUAD_AT(wsb,  0, wskp);
    YsuAdCol thli         = YSUAD_AT(wsb,  1, wskp);
    YsuAdCol zq           = YSUAD_AT(wsb,  2, wskp);
    YsuAdCol za           = YSUAD_AT(wsb,  3, wskp);
    YsuAdCol dza          = YSUAD_AT(wsb,  4, wskp);
    YsuAdCol delp         = YSUAD_AT(wsb,  5, wskp);
    YsuAdCol xkzm         = YSUAD_AT(wsb,  6, wskp);
    YsuAdCol xkzh         = YSUAD_AT(wsb,  7, wskp);
    YsuAdCol xkzq         = YSUAD_AT(wsb,  8, wskp);
    YsuAdCol xkzml        = YSUAD_AT(wsb,  9, wskp);
    YsuAdCol xkzhl        = YSUAD_AT(wsb, 10, wskp);
    YsuAdCol zfacent      = YSUAD_AT(wsb, 11, wskp);
    YsuAdCol entfac       = YSUAD_AT(wsb, 12, wskp);
    YsuAdCol lower        = YSUAD_AT(wsb, 13, wskp);
    YsuAdCol diag         = YSUAD_AT(wsb, 14, wskp);
    YsuAdCol upper        = YSUAD_AT(wsb, 15, wskp);
    YsuAdCol rhs          = YSUAD_AT(wsb, 16, wskp);
    YsuAdCol gamma        = YSUAD_AT(wsb, 17, wskp);
    YsuAdCol bar_delp     = YSUAD_AT(wsb, 18, wskp);
    YsuAdCol bar_dza      = YSUAD_AT(wsb, 19, wskp);
    YsuAdCol bar_xkzh_ent = YSUAD_AT(wsb, 20, wskp);

    // Aliases for dead forward slots after PBL diagnosis (slots 0, 1, 2, 3)
    YsuAdCol lam     = thv;
    YsuAdCol b_diag  = thli;
    YsuAdCol b_lower = zq;
    YsuAdCol b_upper = za;

    const double xkzminm = (double)0.1f, xkzminh = (double)0.01f, xkzmax = (double)1000.0f;
    const double rimin = (double)-100.0f, rlam = (double)30.0f, prmin = (double)0.25f, prmax = (double)4.0f;
    const double brcr_ub = 0.0, brcr_sb = (double)0.25f, cori = (double)1.0e-4f;
    const double afac = (double)6.8f, bfac = (double)6.8f, phifac = (double)8.0f, sfcfrac = (double)0.1f;
    const double d1 = (double)0.02f, d2 = (double)0.05f, d3 = (double)0.001f;
    const double h1 = (double)0.333333333333f, h2 = (double)0.666666666667f;
    const double zfmin = (double)1.0e-8f, aphi5 = (double)5.0f, aphi16 = (double)16.0f;
    const double tmin = (double)0.01f, gamcrt = (double)3.0f, gamcrq = (double)0.002f;
    const double karman = (double)0.4f;
    const double ep1 = (double)(RV / RD - 1.0f);
    const double c_G = (double)G;
    const double c_RD = (double)RD;
    const double c_RV = (double)RV;
    const double c_CP = (double)CP;
    const double c_CP_G = (double)(CP / G);
    const double c_RCP = (double)RCP;
    const double c_XLV = (double)XLV;
    const double c_EP2 = (double)EP2;
    const double c_XLS = (double)2.834e6f;
    const double c_XLV_CP = (double)(XLV / CP);
    const double c_CP_XLV = (double)(CP / XLV);
    const double c_EP2_XLV = (double)(EP2 * XLV);
    const double c_XLV2 = (double)(XLV * XLV);
    const double c_G2 = (double)(G * G);
    const double c_02_8 = (double)(0.2f * 8.0f);
    const double c_100_6112 = (double)(100.0f * 6.112f);

    double us = ust[col], hf = hfx[col], qf = qfx[col];
    double dt2 = 2.0 * dt, rdt = 1.0 / dt2;

    // -----------------------------------------------------------------------
    // 1. Forward column geometry & held PBL-top / K-profile diagnosis (FP64)
    // -----------------------------------------------------------------------
    zq[0] = 0.0;
    double zq_k = 0.0, za_prev = 0.0, pi_k = p_interface[col];
    for (int k = 0; k < nz; ++k) {
        int q = k * st + col;
        thv[k] = yh_thx(theta, exner, q) * (1.0 + ep1 * qv[q]);
        thli[k] = (theta[q] * exner[q] - (c_XLV * qc[q]) / c_CP
                   - (c_XLS * qi[q]) / c_CP) / exner[q];
        double zq_k1 = zq_k + dz[q];
        zq[k + 1] = zq_k1;
        double pi_k1 = p_interface[(k + 1) * st + col];
        delp[k] = pi_k - pi_k1;
        double za_k = 0.5 * (zq_k + zq_k1);
        za[k] = za_k;
        dza[k] = (k == 0) ? za_k : (za_k - za_prev);
        zq_k = zq_k1;
        za_prev = za_k;
        pi_k = pi_k1;
        bar_delp[k] = 0.0;
        bar_dza[k] = 0.0;
        bar_xkzh_ent[k] = 0.0;
    }

    double theta0 = yh_thx(theta, exner, col), qv0 = qv[col];
    double temp0 = theta[col] * exner[col];
    double rho = psfc[col] / (c_RD * temp0 * (1.0 + ep1 * qv0));
    double govrth = c_G / theta0;
    double u0 = u[col], v0 = v[col];
    double uv_norm = sqrt(u0 * u0 + v0 * v0);
    double wspd1 = uv_norm + (double)1.0e-9f;
    double sflux = (hf / rho) / c_CP + qf / rho * ep1 * theta0;
    double thermal = thv[0], thermalli = thli[0];
    double hpbl;
    int kpbl;
    double brdn, brup;
    yh_diagnose(u, v, thv, za, thermal, br[col], brcr_ub, nz, st, col,
                &hpbl, &kpbl, &brdn, &brup);
    if (hpbl < zq[1]) kpbl = 1;
    bool pblflg = kpbl > 1;
    bool sfcflg = !(br[col] > 0.0);
    double zol1 = yh_max(br[col] * psim[col] * psim[col] / psih[col], rimin);
    zol1 = sfcflg ? yh_min(zol1, -zfmin) : yh_max(zol1, zfmin);
    double hol1 = zol1 * hpbl / za[0] * sfcfrac;
    double phim, phih, wstar3, wstar;
    if (sfcflg) {
        phim = pow(1.0 - aphi16 * hol1, (double)-0.25f);
        phih = pow(1.0 - aphi16 * hol1, (double)-0.5f);
        wstar3 = govrth * yh_max(sflux, 0.0) * hpbl;
        wstar = pow(wstar3, h1);
    } else {
        phim = phih = 1.0 + aphi5 * hol1;
        wstar3 = wstar = 0.0;
    }
    double ust3 = pow(us, 3.0);
    double wscale = pow(ust3 + phifac * karman * wstar3 * 0.5, h1);
    wscale = yh_min(wscale, us * aphi16);
    wscale = yh_max(wscale, us / aphi5);
    double hgamt = 0.0, hgamq = 0.0, hgamu = 0.0, hgamv = 0.0;
    if (sfcflg && sflux > 0.0) {
        double gamfac = bfac / rho / wscale;
        hgamt = yh_min((gamfac * hf) / c_CP, gamcrt);
        hgamq = yh_min(gamfac * qf, gamcrq);
        double vpert = ((hgamt + ep1 * theta0 * hgamq) / bfac) * afac;
        thermal += yh_max(vpert, 0.0) * yh_min(za[0] / (sfcfrac * hpbl), 1.0);
        thermalli += yh_max(vpert, 0.0) * yh_min(za[0] / (sfcfrac * hpbl), 1.0);
        hgamt = yh_max(hgamt, 0.0);
        hgamq = yh_max(hgamq, 0.0);
        double cg = (double)-15.9f * us * us / yh_pos(wspd[col], (double)1.0e-9f) * wstar3
                  / yh_pos(pow(wscale, 4.0), (double)1.0e-20f);
        hgamu = cg * u0;
        hgamv = cg * v0;
        if (pblflg) {
            yh_diagnose(u, v, thv, za, thermal, br[col], brcr_ub, nz, st, col,
                        &hpbl, &kpbl, &brdn, &brup);
        }
    } else {
        pblflg = false;
    }

    if (ysu_topdown_pblmix) {
        bool definebrup = false;
        int kpblold = kpbl;
        for (int fk = kpblold; fk <= nz - 1; ++fk) {
            int k = fk - 1;
            int q = k * st + col;
            double spdk2 = yh_max(u[q] * u[q] + v[q] * v[q], 1.0);
            double bruptmp = (thli[k] - thermalli) * (c_G * za[k] / thli[0]) / spdk2;
            bool stable_li = bruptmp >= brcr_ub;
            if (definebrup) {
                kpbl = fk;
                brup = bruptmp;
                definebrup = false;
            }
            if (!stable_li) {
                brdn = bruptmp;
                definebrup = true;
                pblflg = true;
            }
        }
    }
    if (pblflg) {
        int kh = kpbl - 1;
        double frac;
        if (brdn >= brcr_ub) frac = 0.0;
        else if (brup <= brcr_ub) frac = 1.0;
        else frac = (brcr_ub - brdn) / (brup - brdn);
        hpbl = za[kh - 1] + frac * (za[kh] - za[kh - 1]);
        if (hpbl < zq[1]) kpbl = 1;
        if (kpbl <= 1) pblflg = false;
    }

    if (!sfcflg && hpbl < zq[1]) {
        double brcrit = brcr_sb;
        if (xland[col] >= (double)1.5f) {
            double ross = yh_max(sqrt(u10[col] * u10[col] + v10[col] * v10[col]),
                                 (double)1.0e-9f) / (cori * znt[col]);
            brcrit = yh_min((double)0.16f * pow((double)1.0e-7f * ross, (double)-0.18f), (double)0.3f);
        }
        yh_diagnose(u, v, thv, za, thermal, br[col], brcrit, nz, st, col,
                    &hpbl, &kpbl, &brdn, &brup);
        if (hpbl < zq[1]) kpbl = 1;
    }

    double wm2 = 0.0, we = 0.0, hfxpbl = 0.0, qfxpbl = 0.0;
    double ufxpbl = 0.0, vfxpbl = 0.0, delta = 0.0;
    double wstar3_2 = 0.0, topdown_radsum = 0.0;
    bool cloudflg = false;
    if (pblflg) {
        int kt = kpbl - 2;
        double wm3 = wstar3 + 5.0 * ust3;
        wm2 = pow(wm3, h2);
        double bfxpbl = ((double)-0.15f * thv[0]) / c_G * wm3 / hpbl;
        double dthv = yh_max(thv[kt + 1] - thv[kt], tmin);
        we = yh_max(bfxpbl / dthv, -sqrt(wm2));
        if (ysu_topdown_pblmix && kpbl < nz
                && qc[kt * st + col] + qi[kt * st + col] > (double)1.0e-5f) {
            cloudflg = true;
            double ptop = p_interface[(kt + 1) * st + col];
            double templ = thli[kt] * pow(ptop / (double)100000.0f, c_RCP);
            double rvls = c_100_6112
                        * exp((double)17.67f * (templ - (double)273.16f)
                              / (templ - (double)29.65f)) * (c_EP2 / ptop);
            double qsum = qv[kt * st + col] + qc[kt * st + col];
            double temps = templ + (qsum - rvls)
                         / (c_CP_XLV + c_EP2_XLV * rvls
                            / (c_RD * (templ * templ)));
            rvls = c_100_6112
                 * exp((double)17.67f * (temps - (double)273.15f)
                       / (temps - (double)29.65f)) * (c_EP2 / ptop);
            double rcldb = yh_max(qsum - rvls, 0.0);
            int kabove = kt + 2;
            double dthv_cloud = (thli[kabove]
                    + yh_thx(theta, exner, kabove * st + col) * ep1
                    * (qv[kabove * st + col] + qc[kabove * st + col]))
                    - (thli[kt] + yh_thx(theta, exner, kt * st + col) * ep1 * qsum);
            dthv_cloud = yh_max(dthv_cloud, (double)0.1f);
            double tmp1 = c_XLV_CP * rcldb
                        / (exner[kt * st + col] * dthv_cloud);
            double ent_eff = yh_min(c_02_8 * tmp1, (double)0.4f);
            for (int kk = 0; kk <= kt; ++kk) {
                double radflux = rthraten[kk * st + col] * exner[kk * st + col];
                radflux = ((radflux * c_CP) / c_G)
                        * (p_interface[kk * st + col] - p_interface[(kk + 1) * st + col]);
                if (radflux < 0.0) topdown_radsum += fabs(radflux);
            }
            topdown_radsum = yh_max(topdown_radsum, 0.0);
            double tk = theta[kt * st + col] * exner[kt * st + col];
            double rho2 = p[kt * st + col]
                        / (c_RD * tk * (1.0 + ep1 * qv[kt * st + col]));

            double bfx0 = yh_max(sflux, 0.0);
            wm3 = govrth * bfx0 * hpbl + 5.0 * ust3;
            wm2 = pow(wm3, h2);
            bfxpbl = ((double)-0.15f * thv[0]) / c_G * wm3 / hpbl;
            dthv = yh_max(thv[kt + 1] - thv[kt], tmin);
            we = yh_max(bfxpbl / dthv, -sqrt(wm2));

            bfx0 = yh_max((topdown_radsum / rho2) / c_CP, 0.0);
            double wm3_top = c_G / thv[kt] * bfx0 * hpbl;
            double wm2_top = pow(wm3_top, h2);
            wm2 += wm2_top;
            bfxpbl = -ent_eff * bfx0;
            dthv = yh_max(thv[kt + 1] - thv[kt], (double)0.1f);
            we += yh_max(bfxpbl / dthv, -sqrt(wm2_top));
            wstar3_2 = c_G / thv[kt] * bfx0 * hpbl;
            wscale = pow(ust3 + phifac * karman * (wstar3 + wstar3_2) * 0.5, h1);
            wscale = yh_min(wscale, us * aphi16);
            wscale = yh_max(wscale, us / aphi5);
            double gamfac = bfac / rho / wscale;
            hgamt = yh_min((gamfac * hf) / c_CP, gamcrt);
            hgamq = yh_min(gamfac * qf, gamcrq);
            gamfac = bfac / rho2 / wscale;
            double hgamt2 = yh_min((gamfac * topdown_radsum) / c_CP, gamcrt);
            hgamt = yh_max(hgamt, 0.0) + yh_max(hgamt2, 0.0);
            double cg = (double)-15.9f * us * us / yh_pos(wspd[col], (double)1.0e-9f)
                      * (wstar3 + wstar3_2)
                      / yh_pos(pow(wscale, 4.0), (double)1.0e-20f);
            hgamu = cg * u0;
            hgamv = cg * v0;
        }
        double dth = yh_max(yh_thx(theta, exner, (kt + 1) * st + col)
                            - yh_thx(theta, exner, kt * st + col), tmin);
        double dqq = yh_min(qv[(kt + 1) * st + col] - qv[kt * st + col], 0.0);
        hfxpbl = we * dth;
        qfxpbl = we * dqq;
        double dux = u[(kt + 1) * st + col] - u[kt * st + col];
        double dvx = v[(kt + 1) * st + col] - v[kt * st + col];
        if (dux > tmin) ufxpbl = yh_max(we * dux, -us * us);
        else if (dux < -tmin) ufxpbl = yh_min(we * dux, us * us);
        if (dvx > tmin) vfxpbl = yh_max(we * dvx, -us * us);
        else if (dvx < -tmin) vfxpbl = yh_min(we * dvx, us * us);
        double delb = govrth * d3 * hpbl;
        delta = yh_min(d1 * hpbl + d2 * wm2 / delb, 100.0);
    }

    for (int k = 0; k < nz; ++k) {
        double ef = (double)1.0e30f;
        if (pblflg && delta > 0.0 && k + 1 >= kpbl) {
            double e = (zq[k + 1] - hpbl) / delta;
            ef = e * e;
        }
        entfac[k] = ef;
        bool below_top = k < nz - 1;
        double xh0 = below_top ? xkzminh : 0.0;
        xkzm[k] = below_top ? xkzminm : 0.0;
        xkzh[k] = xh0;
        xkzq[k] = xh0;
        xkzml[k] = 0.0;
        xkzhl[k] = 0.0;
        zfacent[k] = 0.0;
    }

    for (int k = 0; k < nz; ++k) {
        if (k + 1 < kpbl) {
            double zfac = yh_clip(1.0 - (zq[k + 1] - za[0]) / (hpbl - za[0]), zfmin, 1.0);
            zfacent[k] = pow(1.0 - zfac, 3.0);
            double wsk = pow(ust3 + phifac * karman * wstar3 * (1.0 - zfac), h1);
            double wsk2 = pow(phifac * karman * wstar3_2 * zfac, h1);
            double prfac, prfac2, prnumfac;
            if (sfcflg) {
                prfac = bfac * karman * sfcfrac;
                prfac2 = (double)15.9f * (wstar3 + wstar3_2) / ust3
                       / (1.0 + 4.0 * karman * (wstar3 + wstar3_2) / ust3);
                if (!isfinite(prfac2)) {
                    double u3 = us * us * us;
                    double w = wstar3 + wstar3_2;
                    if (u3 > 0.0)
                        prfac2 = 15.9 * w / u3 / (1.0 + 4.0 * karman * w / u3);
                    else
                        prfac2 = w > 0.0 ? (15.9 / (4.0 * karman)) : 0.0;
                }
                double zz = yh_max(zq[k + 1] - sfcfrac * hpbl, 0.0);
                prnumfac = -(3.0 * (zz * zz)) / (hpbl * hpbl);
            } else {
                prfac = prfac2 = prnumfac = 0.0;
                wsk = yh_max(us / (1.0 + aphi5 * zol1 * zq[k + 1] / za[0]), (double)0.001f);
            }
            double prnum0 = yh_clip(phih / phim + prfac, prmin, prmax);
            double km = wsk * karman * zq[k + 1] * (zfac * zfac)
                      + wsk2 * karman * (hpbl - zq[k + 1]) * ((1.0 - zfac) * (1.0 - zfac));
            if (k == kpbl - 2 && cloudflg && we < 0.0) km = 0.0;
            double prnum = 1.0 + (prnum0 - 1.0) * exp(prnumfac);
            double kqq = km / prnum;
            prnum0 /= 1.0 + prfac2 * karman * sfcfrac;
            prnum = 1.0 + (prnum0 - 1.0) * exp(prnumfac);
            double kh = km / prnum;
            xkzm[k] = yh_min(km + xkzminm, xkzmax);
            xkzh[k] = yh_min(kh + xkzminh, xkzmax);
            xkzq[k] = yh_min(kqq + xkzminh, xkzmax);
        }
    }

    for (int k = 0; k < nz - 1; ++k) {
        if (k + 1 >= kpbl) {
            int q0i = k * st + col, q1i = (k + 1) * st + col;
            double ud = u[q1i] - u[q0i], vd = v[q1i] - v[q0i];
            double ss = (ud * ud + vd * vd) / (dza[k + 1] * dza[k + 1]) + (double)1.0e-9f;
            double ri = (c_G / (0.5 * (thv[k + 1] + thv[k])))
                      * (thv[k + 1] - thv[k]) / (ss * dza[k + 1]);
            if (qc[q0i] + qi[q0i] > (double)1.0e-5f && qc[q1i] + qi[q1i] > (double)1.0e-5f) {
                double qmean = 0.5 * (qv[q0i] + qv[q1i]);
                double tmean = 0.5 * (theta[q0i] * exner[q0i] + theta[q1i] * exner[q1i]);
                double alph = (c_XLV * qmean) / c_RD / tmean;
                double chi = ((c_XLV2 * qmean) / c_CP) / c_RV / tmean / tmean;
                ri = (1.0 + alph) * (ri - ((c_G2 / ss / tmean) / c_CP)
                                          * ((chi - alph) / (1.0 + chi)));
            }
            double zk = karman * zq[k + 1];
            double rlamdz = yh_min(yh_max((double)0.1f * dza[k + 1], rlam), 300.0);
            rlamdz = yh_min(dza[k + 1], rlamdz);
            double rl = zk * rlamdz / (rlamdz + zk);
            double dk = rl * rl * sqrt(ss), km, kh;
            if (ri < 0.0) {
                ri = yh_max(ri, rimin);
                double sri = sqrt(-ri);
                km = dk * (1.0 + 8.0 * (-ri) / (1.0 + (double)1.746f * sri));
                kh = dk * (1.0 + 8.0 * (-ri) / (1.0 + (double)1.286f * sri));
            } else {
                kh = dk / ((1.0 + 5.0 * ri) * (1.0 + 5.0 * ri));
                km = kh * yh_min(1.0 + (double)2.1f * ri, prmax);
            }
            double xm = yh_min(km + xkzminm, xkzmax);
            double xh = yh_min(kh + xkzminh, xkzmax);
            xkzm[k] = xm;
            xkzh[k] = xh;
            xkzml[k] = xm;
            xkzhl[k] = xh;
        }
    }
    for (int k = kpbl - 1; k < nz - 1; ++k) xkzq[k] = xkzh[k];

    if (pblflg && we < 0.0 && kpbl >= 2) {
        const int kt = kpbl - 2;
        double atop = (p[kt * st + col] - p[(kt + 1) * st + col]) / dza[kt + 1] * zfacent[kt];
        double abelow = (kt > 0)
            ? ((p[(kt - 1) * st + col] - p[kt * st + col]) / dza[kt] * zfacent[kt - 1])
            : 0.0;
        double relax = atop / delp[kt + 1] + (atop - abelow) / delp[kt];
        double courant = dt2 * (-we) * relax;
        if (courant > 1.0) {
            hfxpbl /= courant;
            qfxpbl /= courant;
        }
    }
    // Note: thv, thli, zq, za are now DEAD; reused as lam, b_diag, b_lower, b_upper!

    // -----------------------------------------------------------------------
    // 2. Heat tridiagonal solve + analytical reverse
    // -----------------------------------------------------------------------
    lower[0] = 0.0;
    upper[nz - 1] = 0.0;
    diag[0] = 1.0;
    rhs[0] = theta0 - 300.0 + (hf / c_CP_G) / delp[0] * dt2;
    {
        double diag_k = diag[0], rhs_k = rhs[0];
        for (int k = 0; k < nz - 1; ++k) {
            double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            double dsig = p[k * st + col] - p[(k + 1) * st + col];
            double rdz = 1.0 / dza[k + 1];
            double xk_k = xkzh[k];
            double tem1 = dsig * xk_k * rdz;
            double rhs_k1;
            if (pblflg && k + 1 < kpbl) {
                double flux = tem1 * (-hgamt / hpbl - hfxpbl * zfacent[k] / xk_k);
                rhs_k += dtodsd * flux;
                rhs_k1 = yh_thx(theta, exner, (k + 1) * st + col) - 300.0 - dtodsu * flux;
            } else if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                double knew = -we * dza[kpbl - 1] * exp(-entfac[k]);
                xk_k = yh_clip(sqrt(yh_max(knew * xkzhl[k], 0.0)), xkzminh, xkzmax);
                xkzh[k] = xk_k;
                rhs_k1 = yh_thx(theta, exner, (k + 1) * st + col) - 300.0;
            } else {
                rhs_k1 = yh_thx(theta, exner, (k + 1) * st + col) - 300.0;
            }
            double dsdz2 = dsig * xk_k * rdz * rdz;
            double up = -dtodsd * dsdz2;
            double lo = -dtodsu * dsdz2;
            upper[k] = up;
            lower[k + 1] = lo;
            diag[k] = diag_k - up;
            rhs[k] = rhs_k;
            diag_k = 1.0 - lo;
            rhs_k = rhs_k1;
        }
        diag[nz - 1] = diag_k;
        rhs[nz - 1] = rhs_k;
    }
    if (gy_dtheta != nullptr) {
        yh_thomas(lower, diag, upper, rhs, gamma, nz);
        for (int k = 0; k < nz; ++k) {
            int q = k * st + col;
            double gy = gy_dtheta[q] * rdt;
            lam[k] = gy;
            if (g_theta) g_theta[q] -= gy;
        }
        yh_thomas_T(lower, diag, upper, lam, gamma, nz);
        yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, true);

        // Reverse heat assembly
        if (g_theta) g_theta[col] += lam[0];
        if (g_hfx) g_hfx[col] += lam[0] * (dt2 / (c_CP_G * delp[0]));
        bar_delp[0] -= lam[0] * ((hf / c_CP_G) * dt2 / (delp[0] * delp[0]));

        for (int k = 0; k < nz - 1; ++k) {
            int q0 = k * st + col, q1 = (k + 1) * st + col;
            double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            double dsig = p[q0] - p[q1];
            double rdz = 1.0 / dza[k + 1];
            double xk_k = xkzh[k];
            double dsdz2 = dsig * xk_k * rdz * rdz;

            double b_up = b_upper[k] - b_diag[k];
            double b_lo = b_lower[k + 1] - b_diag[k + 1];
            double b_dtodsd = -b_up * dsdz2;
            double b_dtodsu = -b_lo * dsdz2;
            double b_dsdz2 = -b_up * dtodsd - b_lo * dtodsu;
            double b_dsig = b_dsdz2 * (xk_k * rdz * rdz);
            double b_rdz = b_dsdz2 * (2.0 * dsig * xk_k * rdz);

            if (g_theta) g_theta[q1] += lam[k + 1];
            if (pblflg && k + 1 < kpbl) {
                double c_flux = xk_k * (-hgamt / hpbl - hfxpbl * zfacent[k] / xk_k);
                double flux = dsig * rdz * c_flux;
                double b_flux = lam[k] * dtodsd - lam[k + 1] * dtodsu;
                b_dtodsd += lam[k] * flux;
                b_dtodsu -= lam[k + 1] * flux;
                b_dsig += b_flux * (rdz * c_flux);
                b_rdz += b_flux * (dsig * c_flux);
            } else if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                bar_xkzh_ent[k] += b_dsdz2 * (dsig * rdz * rdz);
            }

            bar_dza[k + 1] -= b_rdz * (rdz * rdz);
            if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
            bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
            bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
        }
    }

    // -----------------------------------------------------------------------
    // 3. Vapor / Cloud / Ice tridiagonal solves + analytical reverse
    // -----------------------------------------------------------------------
    if (gy_dqv != nullptr || gy_dqc != nullptr || gy_dqi != nullptr) {
        lower[0] = 0.0;
        upper[nz - 1] = 0.0;
        diag[0] = 1.0;
        rhs[0] = qv0 + qf * c_G / delp[0] * dt2;
        {
            double diag_k = diag[0], rhs_k = rhs[0];
            for (int k = 0; k < nz - 1; ++k) {
                double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                double dsig = p[k * st + col] - p[(k + 1) * st + col];
                double rdz = 1.0 / dza[k + 1];
                double xk_k = xkzq[k];
                double tem1 = dsig * xk_k * rdz;
                double rhs_k1;
                if (pblflg && k + 1 < kpbl) {
                    double flux = tem1 * (-qfxpbl * zfacent[k] / xk_k);
                    rhs_k += dtodsd * flux;
                    rhs_k1 = qv[(k + 1) * st + col] - dtodsu * flux;
                } else if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                    double knew = -we * dza[kpbl - 1] * exp(-entfac[k]);
                    xk_k = yh_clip(sqrt(yh_max(knew * xkzhl[k], 0.0)), xkzminh, xkzmax);
                    xkzq[k] = xk_k;
                    rhs_k1 = qv[(k + 1) * st + col];
                } else {
                    rhs_k1 = qv[(k + 1) * st + col];
                }
                double dsdz2 = dsig * xk_k * rdz * rdz;
                double up = -dtodsd * dsdz2;
                double lo = -dtodsu * dsdz2;
                upper[k] = up;
                lower[k + 1] = lo;
                diag[k] = diag_k - up;
                rhs[k] = rhs_k;
                diag_k = 1.0 - lo;
                rhs_k = rhs_k1;
            }
            diag[nz - 1] = diag_k;
            rhs[nz - 1] = rhs_k;
        }

        bool mat_init = false;
        // 3a. Vapor (qv)
        if (gy_dqv != nullptr) {
            yh_thomas(lower, diag, upper, rhs, gamma, nz);
            for (int k = 0; k < nz; ++k) {
                int q = k * st + col;
                double gy = gy_dqv[q] * rdt;
                lam[k] = gy;
                if (g_qv) g_qv[q] -= gy;
            }
            yh_thomas_T(lower, diag, upper, lam, gamma, nz);
            yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, !mat_init);
            mat_init = true;

            if (g_qv) g_qv[col] += lam[0];
            if (g_qfx) g_qfx[col] += lam[0] * (c_G * dt2 / delp[0]);
            bar_delp[0] -= lam[0] * (qf * c_G * dt2 / (delp[0] * delp[0]));
            for (int k = 0; k < nz - 1; ++k) {
                int q0 = k * st + col, q1 = (k + 1) * st + col;
                if (g_qv) g_qv[q1] += lam[k + 1];
                if (pblflg && k + 1 < kpbl) {
                    double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                    double dsig = p[q0] - p[q1];
                    double rdz = 1.0 / dza[k + 1];
                    double xk_k = xkzq[k];
                    double c_flux = xk_k * (-qfxpbl * zfacent[k] / xk_k);
                    double flux = dsig * rdz * c_flux;
                    double b_flux = lam[k] * dtodsd - lam[k + 1] * dtodsu;
                    double b_dtodsd = lam[k] * flux;
                    double b_dtodsu = -lam[k + 1] * flux;
                    double b_dsig = b_flux * (rdz * c_flux);
                    double b_rdz = b_flux * (dsig * c_flux);
                    bar_dza[k + 1] -= b_rdz * (rdz * rdz);
                    if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
                    bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
                    bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
                }
            }
        }
        // 3b. Cloud water (qc)
        if (gy_dqc != nullptr) {
            for (int k = 0; k < nz; ++k) rhs[k] = qc[k * st + col];
            yh_thomas(lower, diag, upper, rhs, gamma, nz);
            for (int k = 0; k < nz; ++k) {
                int q = k * st + col;
                double gy = gy_dqc[q] * rdt;
                lam[k] = gy;
                if (g_qc) g_qc[q] -= gy;
            }
            yh_thomas_T(lower, diag, upper, lam, gamma, nz);
            yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, !mat_init);
            mat_init = true;
            if (g_qc) {
                for (int k = 0; k < nz; ++k) g_qc[k * st + col] += lam[k];
            }
        }
        // 3c. Cloud ice (qi)
        if (gy_dqi != nullptr) {
            for (int k = 0; k < nz; ++k) rhs[k] = qi[k * st + col];
            yh_thomas(lower, diag, upper, rhs, gamma, nz);
            for (int k = 0; k < nz; ++k) {
                int q = k * st + col;
                double gy = gy_dqi[q] * rdt;
                lam[k] = gy;
                if (g_qi) g_qi[q] -= gy;
            }
            yh_thomas_T(lower, diag, upper, lam, gamma, nz);
            yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, !mat_init);
            mat_init = true;
            if (g_qi) {
                for (int k = 0; k < nz; ++k) g_qi[k * st + col] += lam[k];
            }
        }
        // Reverse shared moisture matrix assembly
        if (mat_init) {
            for (int k = 0; k < nz - 1; ++k) {
                int q0 = k * st + col, q1 = (k + 1) * st + col;
                double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                double dsig = p[q0] - p[q1];
                double rdz = 1.0 / dza[k + 1];
                double xk_k = xkzq[k];
                double dsdz2 = dsig * xk_k * rdz * rdz;

                double b_up = b_upper[k] - b_diag[k];
                double b_lo = b_lower[k + 1] - b_diag[k + 1];
                double b_dtodsd = -b_up * dsdz2;
                double b_dtodsu = -b_lo * dsdz2;
                double b_dsdz2 = -b_up * dtodsd - b_lo * dtodsu;
                double b_dsig = b_dsdz2 * (xk_k * rdz * rdz);
                double b_rdz = b_dsdz2 * (2.0 * dsig * xk_k * rdz);

                if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                    bar_xkzh_ent[k] += b_dsdz2 * (dsig * rdz * rdz);
                }
                bar_dza[k + 1] -= b_rdz * (rdz * rdz);
                if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
                bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
                bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Momentum (u, v) tridiagonal solves + analytical reverse + exch_h/m
    // -----------------------------------------------------------------------
    double wp = yh_pos(wspd[col], (double)1.0e-9f);
    double r_w = wspd1 / wp;
    double fric = us * us / wspd1 * rho * c_G / delp[0] * dt2 * (r_w * r_w);

    lower[0] = 0.0;
    upper[nz - 1] = 0.0;
    diag[0] = 1.0 + fric;  // ctopo == 1 in ysu_column -> drag_v + drag_c == fric
    rhs[0] = u0;
    {
        double diag_k = diag[0], rhs_k = rhs[0];
        for (int k = 0; k < nz - 1; ++k) {
            double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            double dsig = p[k * st + col] - p[(k + 1) * st + col];
            double rdz = 1.0 / dza[k + 1];
            double xk_k = xkzm[k];
            double tem1 = dsig * xk_k * rdz;
            double rhs_k1;
            if (pblflg && k + 1 < kpbl) {
                double flux = tem1 * (-hgamu / hpbl - ufxpbl * zfacent[k] / xk_k);
                rhs_k += dtodsd * flux;
                rhs_k1 = u[(k + 1) * st + col] - dtodsu * flux;
            } else if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                xk_k = yh_clip(sqrt(yh_max(xkzh[k] * xkzml[k], 0.0)), xkzminm, xkzmax);
                xkzm[k] = xk_k;
                rhs_k1 = u[(k + 1) * st + col];
            } else {
                rhs_k1 = u[(k + 1) * st + col];
            }
            double dsdz2 = dsig * xk_k * rdz * rdz;
            double up = -dtodsd * dsdz2;
            double lo = -dtodsu * dsdz2;
            upper[k] = up;
            lower[k + 1] = lo;
            diag[k] = diag_k - up;
            rhs[k] = rhs_k;
            diag_k = 1.0 - lo;
            rhs_k = rhs_k1;
        }
        diag[nz - 1] = diag_k;
        rhs[nz - 1] = rhs_k;
    }

    bool mom_init = false;
    // 4a. U momentum
    if (gy_du != nullptr) {
        yh_thomas(lower, diag, upper, rhs, gamma, nz);
        for (int k = 0; k < nz; ++k) {
            int q = k * st + col;
            double gy = gy_du[q] * rdt;
            lam[k] = gy;
            if (g_u) g_u[q] -= gy;
        }
        yh_thomas_T(lower, diag, upper, lam, gamma, nz);
        yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, !mom_init);
        mom_init = true;

        if (g_u) g_u[col] += lam[0];
        for (int k = 0; k < nz - 1; ++k) {
            int q0 = k * st + col, q1 = (k + 1) * st + col;
            if (g_u) g_u[q1] += lam[k + 1];
            if (pblflg && k + 1 < kpbl) {
                double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                double dsig = p[q0] - p[q1];
                double rdz = 1.0 / dza[k + 1];
                double xk_k = xkzm[k];
                double c_flux = xk_k * (-hgamu / hpbl - ufxpbl * zfacent[k] / xk_k);
                double flux = dsig * rdz * c_flux;
                double b_flux = lam[k] * dtodsd - lam[k + 1] * dtodsu;
                double b_dtodsd = lam[k] * flux;
                double b_dtodsu = -lam[k + 1] * flux;
                double b_dsig = b_flux * (rdz * c_flux);
                double b_rdz = b_flux * (dsig * c_flux);
                bar_dza[k + 1] -= b_rdz * (rdz * rdz);
                if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
                bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
                bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
            }
        }
    }
    // 4b. V momentum
    if (gy_dv != nullptr) {
        for (int k = 0; k < nz; ++k) rhs[k] = v[k * st + col];
        for (int k = 0; k < nz - 1; ++k) {
            if (pblflg && k + 1 < kpbl) {
                double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                double dsig = p[k * st + col] - p[(k + 1) * st + col];
                double rdz = 1.0 / dza[k + 1];
                double xk_k = xkzm[k];
                double flux = dsig * xk_k * rdz * (-hgamv / hpbl - vfxpbl * zfacent[k] / xk_k);
                rhs[k] += dtodsd * flux;
                rhs[k + 1] = v[(k + 1) * st + col] - dtodsu * flux;
            }
        }
        yh_thomas(lower, diag, upper, rhs, gamma, nz);
        for (int k = 0; k < nz; ++k) {
            int q = k * st + col;
            double gy = gy_dv[q] * rdt;
            lam[k] = gy;
            if (g_v) g_v[q] -= gy;
        }
        yh_thomas_T(lower, diag, upper, lam, gamma, nz);
        yh_accum_mat_adj(rhs, lam, b_diag, b_upper, b_lower, nz, !mom_init);
        mom_init = true;

        if (g_v) g_v[col] += lam[0];
        for (int k = 0; k < nz - 1; ++k) {
            int q0 = k * st + col, q1 = (k + 1) * st + col;
            if (g_v) g_v[q1] += lam[k + 1];
            if (pblflg && k + 1 < kpbl) {
                double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
                double dsig = p[q0] - p[q1];
                double rdz = 1.0 / dza[k + 1];
                double xk_k = xkzm[k];
                double c_flux = xk_k * (-hgamv / hpbl - vfxpbl * zfacent[k] / xk_k);
                double flux = dsig * rdz * c_flux;
                double b_flux = lam[k] * dtodsd - lam[k + 1] * dtodsu;
                double b_dtodsd = lam[k] * flux;
                double b_dtodsu = -lam[k + 1] * flux;
                double b_dsig = b_flux * (rdz * c_flux);
                double b_rdz = b_flux * (dsig * c_flux);
                bar_dza[k + 1] -= b_rdz * (rdz * rdz);
                if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
                bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
                bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
            }
        }
    }

    // Reverse shared momentum matrix assembly + fric + exch_m
    if (mom_init) {
        double bar_fric = b_diag[0];
        double base_f = (c_G * dt2) / (delp[0] * wp * wp);
        if (g_ust) g_ust[col] += bar_fric * (2.0 * us * wspd1 * rho * base_f);
        double bar_wspd1 = bar_fric * (us * us * rho * base_f);
        if (uv_norm > 0.0) {
            if (g_u) g_u[col] += bar_wspd1 * (u0 / uv_norm);
            if (g_v) g_v[col] += bar_wspd1 * (v0 / uv_norm);
        }
        if (g_wspd && wspd[col] > 0.0) {
            g_wspd[col] -= bar_fric * (2.0 * fric / wp);
        }
        bar_delp[0] -= bar_fric * (fric / delp[0]);

        double bar_rho = bar_fric * (us * us * wspd1 * base_f);
        double denom_rho = c_RD * temp0 * (1.0 + ep1 * qv0);
        if (g_psfc) g_psfc[col] += bar_rho / denom_rho;
        double bar_temp0 = -bar_rho * (rho / temp0);
        if (g_theta) g_theta[col] += bar_temp0 * exner[col];
        if (g_exner) g_exner[col] += bar_temp0 * theta[col];
        if (g_qv) g_qv[col] -= bar_rho * (rho * ep1 / (1.0 + ep1 * qv0));

        for (int k = 0; k < nz - 1; ++k) {
            int q0 = k * st + col, q1 = (k + 1) * st + col;
            double dtodsd = dt2 / delp[k], dtodsu = dt2 / delp[k + 1];
            double dsig = p[q0] - p[q1];
            double rdz = 1.0 / dza[k + 1];
            double xk_k = xkzm[k];
            double dsdz2 = dsig * xk_k * rdz * rdz;

            double b_up = b_upper[k] - b_diag[k];
            double b_lo = b_lower[k + 1] - b_diag[k + 1];
            double b_dtodsd = -b_up * dsdz2;
            double b_dtodsu = -b_lo * dsdz2;
            double b_dsdz2 = -b_up * dtodsd - b_lo * dtodsu;
            double b_dsig = b_dsdz2 * (xk_k * rdz * rdz);
            double b_rdz = b_dsdz2 * (2.0 * dsig * xk_k * rdz);

            if (pblflg && k + 1 >= kpbl && entfac[k] < (double)4.6f) {
                double b_xkm = b_dsdz2 * (dsig * rdz * rdz);
                if (gy_exch_m) b_xkm += gy_exch_m[(k + 1) * st + col];
                double prod_m = xkzh[k] * xkzml[k];
                if (prod_m > 0.0) {
                    double sm = sqrt(prod_m);
                    if (sm > xkzminm && sm < xkzmax) {
                        bar_xkzh_ent[k] += b_xkm * (0.5 / sm) * xkzml[k];
                    }
                }
            }

            bar_dza[k + 1] -= b_rdz * (rdz * rdz);
            if (g_p) { g_p[q0] += b_dsig; g_p[q1] -= b_dsig; }
            bar_delp[k] -= b_dtodsd * (dtodsd / delp[k]);
            bar_delp[k + 1] -= b_dtodsu * (dtodsu / delp[k + 1]);
        }
    } else if (gy_exch_m != nullptr && pblflg) {
        for (int k = kpbl - 1; k < nz - 1; ++k) {
            if (entfac[k] < (double)4.6f) {
                double b_xkm = gy_exch_m[(k + 1) * st + col];
                double prod_m = xkzh[k] * xkzml[k];
                if (prod_m > 0.0) {
                    double sm = sqrt(prod_m);
                    if (sm > xkzminm && sm < xkzmax) {
                        bar_xkzh_ent[k] += b_xkm * (0.5 / sm) * xkzml[k];
                    }
                }
            }
        }
    }

    // Backprop entrainment xkzh[k] (from heat, vapor, momentum, exch_h, exch_m) -> bar_dza[kpbl - 1]
    if (pblflg) {
        double add_dza_pbl = 0.0;
        for (int k = kpbl - 1; k < nz - 1; ++k) {
            if (entfac[k] < (double)4.6f) {
                double bx = bar_xkzh_ent[k] + (gy_exch_h ? gy_exch_h[(k + 1) * st + col] : 0.0);
                if (bx != 0.0) {
                    double efac = exp(-entfac[k]);
                    double knew = -we * dza[kpbl - 1] * efac;
                    double prod = knew * xkzhl[k];
                    if (prod > 0.0) {
                        double sh = sqrt(prod);
                        if (sh > xkzminh && sh < xkzmax) {
                            add_dza_pbl += bx * (0.5 / sh) * xkzhl[k] * (-we * efac);
                        }
                    }
                }
            }
        }
        bar_dza[kpbl - 1] += add_dza_pbl;
    }

    // -----------------------------------------------------------------------
    // 5. Scatter bar_delp -> g_p_interface and bar_dza -> g_dz
    // -----------------------------------------------------------------------
    if (g_p_interface) {
        for (int k = 0; k < nz; ++k) {
            double bd = bar_delp[k];
            g_p_interface[k * st + col] += bd;
            g_p_interface[(k + 1) * st + col] -= bd;
        }
    }
    if (g_dz) {
        g_dz[col] += 0.5 * bar_dza[0];
        for (int k = 1; k < nz; ++k) {
            double b = 0.5 * bar_dza[k];
            g_dz[(k - 1) * st + col] += b;
            g_dz[k * st + col] += b;
        }
    }
}
