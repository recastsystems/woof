// SPDX-License-Identifier: Apache-2.0
//
// WOOF post-processor, Group C (parcels, shear, helicity, severe indices),
// CUDA kernels, revision 1.  Written clean-room from public science:
//
// - Constants: NCAR/TN-556+STR (2019), WRF ARW v4 technical note.
// - Saturation vapour pressure: J. Appl. Meteor. 35 (1996) 601-609 (AERK).
// - LCL temperature (eq. 21), theta-e (eq. 43): Mon. Wea. Rev. 108 (1980)
//   1046-1053.
// - Virtual temperature buoyancy: Wea. Forecasting 9 (1994) 625-629.
// - The parcel's ascent, CAPE and CIN: SHARPpy's (BSD-3-Clause), the maps' and
//   the soundings' (src/severe/sharppy.rs).
// - Storm motion: Wea. Forecasting 15 (2000) 61-79.  SRH: 16th Conf. on
//   Severe Local Storms (1990) 588-592.  STP: Wea. Forecasting 18 (2003)
//   1243-1261 and 27 (2012) 1136-1154.  EHI: SHARP user guide (1991).
//
// Every device function mirrors the Rust CPU reference in
// src/severe/{thermo,parcel,wind}.rs statement for statement, in double
// precision.  One thread owns one column (and one parcel type in the
// parcel kernel); there are no atomics, no shared-memory reductions and the
// iterations depend only on the column, so the result of a launch does not
// depend on scheduling.  Built with --fmad=false and precise division/sqrt.
// Elementary functions come from the shared maths library woof_math.cuh
// (wm_ln, wm_exp, wm_pow, wm_sqrt), the twin of src/math.rs, never from
// libdevice, so the CPU and GPU paths return the same bits.

#include "woof_math.cuh"

#define NPLANES 22
#define G_ 9.81
#define RD_ 287.0
#define CP_ (3.5 * 287.0)
#define RV_ 461.6
#define P0_ 100000.0
#define EPS_ (287.0 / 461.6)
#define KAPPA_ (287.0 / (3.5 * 287.0))
#define R_FLOOR_ 1.0e-10
#define Z10_ 10.0
#define BUNKERS_D_ 7.5
// Method switches, RULED 2026-10-05 (RULINGS.md items 3 and 4); twins of the
// Rust consts in src/severe/wind.rs, change both together.
// 0: 0-6 km shear from the 10 m and 6 km endpoints (SPEC D14); 1: from the
// 0-0.5 km and 5.5-6 km layer means.
#define SHEAR06_LAYER_MEANS 0
// 0: STP as published (negative with negative SRH); 1: floored at 0.
#define STP_FLOOR_ZERO 1

__device__ __forceinline__ double fmax_(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double fmin_(double a, double b) { return a < b ? a : b; }

__device__ __forceinline__ double es_liquid(double t) {
    double tc = t - 273.15;
    return 610.94 * wm_exp(17.625 * tc / (tc + 243.04));
}
__device__ __forceinline__ double vapour_pressure(double r, double p) { return r * p / (EPS_ + r); }
__device__ __forceinline__ double rsat(double t, double p) {
    double es = es_liquid(t);
    return EPS_ * es / fmax_(p - es, 1.0e-3 * p);
}
__device__ __forceinline__ double tv_(double t, double r) { return t * (1.0 + r / EPS_) / (1.0 + r); }
__device__ __forceinline__ double theta_(double t, double p) { return t * wm_pow(P0_ / p, KAPPA_); }
__device__ __forceinline__ double t_from_theta(double th, double p) { return th * wm_pow(p / P0_, KAPPA_); }
__device__ __forceinline__ double lcl_temperature(double t, double r, double p) {
    r = fmax_(r, R_FLOOR_);
    double u = vapour_pressure(r, p) / es_liquid(t);
    return 1.0 / (1.0 / (t - 55.0) - wm_ln(u) / 2840.0) + 55.0;
}
__device__ __forceinline__ double theta_e(double t, double p, double r, double tl) {
    double rg = 1000.0 * fmax_(r, R_FLOOR_);
    double ex = 0.2854 * (1.0 - 0.28e-3 * rg);
    return t * wm_pow(P0_ / p, ex) * wm_exp((3.376 / tl - 0.00254) * rg * (1.0 + 0.81e-3 * rg));
}
__device__ __forceinline__ double theta_e_parcel(double t, double p, double r) {
    r = fmin_(fmax_(r, R_FLOOR_), rsat(t, p));
    return theta_e(t, p, r, lcl_temperature(t, r, p));
}
// ---- column accessors (level-major [k][cell]) ----
struct Col {
    int nz, n, c;
    const float *p, *tk, *r, *p_int, *z_int;
    double zsfc, psfc, t2, q2, p2;
    __device__ double P(int k) const { return (double)p[(long long)k * n + c]; }
    __device__ double T(int k) const { return (double)tk[(long long)k * n + c]; }
    __device__ double R(int k) const { return (double)r[(long long)k * n + c]; }
    __device__ double PI(int k) const { return (double)p_int[(long long)k * n + c]; }
    __device__ double ZI(int k) const { return (double)z_int[(long long)k * n + c]; }
};

__device__ void layer_mean(const Col& col, double p_top, double p_bot, double* th_out, double* r_out) {
    double w = 0.0, sth = 0.0, sr = 0.0;
    for (int k = 0; k < col.nz; ++k) {
        double lo = fmin_(col.PI(k), p_bot);
        double hi = fmax_(col.PI(k + 1), p_top);
        double overlap = lo - hi;
        if (overlap > 0.0) {
            w += overlap;
            sth += overlap * theta_(col.T(k), col.P(k));
            sr += overlap * fmax_(col.R(k), 0.0);
        }
    }
    if (w > 0.0) {
        *th_out = sth / w;
        *r_out = sr / w;
    } else {
        *th_out = __longlong_as_double(0x7ff8000000000000LL);
        *r_out = __longlong_as_double(0x7ff8000000000000LL);
    }
}

// ---- the parcel of the maps and the soundings: twin of src/severe/sharppy.rs, statement for statement ----
#define SP_ZEROCNK 273.15
#define SP_ROCP 0.28571426
#define SP_G 9.80665
#define SP_EPSILON 0.62197
#define SP_LN10 2.302585092994046
#define SP_LOG10E 0.4342944819032518
enum { SP_H = 0, SP_T = 1, SP_TD = 2, SP_TV = 3 };

__device__ __forceinline__ double sp_nan() { return __longlong_as_double(0x7ff8000000000000LL); }
__device__ __forceinline__ double sp_sq(double x) { return x * x; }
__device__ double sp_theta(double p, double t, double p2) { return (t + SP_ZEROCNK) * wm_pow(p2 / p, SP_ROCP) - SP_ZEROCNK; }
__device__ double sp_vappres(double t) {
    double pol = t * (1.1112018e-17 + t * (-3.0994571e-20));
    pol = t * (2.1874425e-13 + t * (-1.789232e-15 + pol));
    pol = t * (4.3884180e-09 + t * (-2.988388e-11 + pol));
    pol = t * (7.8736169e-05 + t * (-6.111796e-07 + pol));
    pol = 0.99999683 + t * (-9.082695e-03 + pol);
    return 6.1078 / sp_sq(sp_sq(sp_sq(pol)));
}
__device__ double sp_mixratio(double p, double t) {
    double x = 0.02 * (t - 12.5 + 7500.0 / p);
    double wfw = 1.0 + 0.0000045 * p + 0.0014 * x * x;
    double fwesw = wfw * sp_vappres(t);
    return 621.97 * (fwesw / (p - fwesw));
}
__device__ double sp_temp_at_mixrat(double w, double p) {
    double x = SP_LOG10E * wm_ln(w * p / (622.0 + w));
    return (wm_exp(SP_LN10 * (0.0498646455 * x + 2.4082965)) - 7.07475 + 38.9114 * sp_sq(wm_exp(SP_LN10 * (0.0915 * x)) - 1.2035)) - SP_ZEROCNK;
}
__device__ double sp_virtemp(double p, double t, double td) {
    double tk = t + SP_ZEROCNK;
    double w = 0.001 * sp_mixratio(p, td);
    if (!(w >= 0.0)) return t;
    return (tk * (1.0 + w / SP_EPSILON) / (1.0 + w)) - SP_ZEROCNK;
}
__device__ double sp_wobf(double t) {
    t = t - 20.0;
    if (t <= 0.0) {
        double npol = 1.0
            + t * (-8.841660499999999e-3
                + t * (1.4714143e-4 + t * (-9.671989000000001e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))));
        return 15.13 / sp_sq(sp_sq(npol));
    }
    double ppol = t
        * (4.9618922e-07
            + t * (-6.1059365e-09 + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * 1.6688280e-16))));
    ppol = 1.0 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol));
    return 29.93 / sp_sq(sp_sq(ppol)) + 0.96 * t - 14.8;
}
__device__ __noinline__ double sp_satlift(double p, double thetam) {
    double off = p - 1000.0;
    if (off <= 0.001 && off >= -0.001) return thetam;
    double pwrp = wm_pow(p / 1000.0, SP_ROCP);
    double t1 = (thetam + SP_ZEROCNK) * pwrp - SP_ZEROCNK;
    double e1 = sp_wobf(t1) - sp_wobf(thetam);
    double rate = 1.0;
    double eor = 999.0;
    int iters = 0;
    while ((eor > 0.1 || eor < -0.1) && iters < 100) {
        double t2 = t1 - e1 * rate;
        double e2_base = (t2 + SP_ZEROCNK) / pwrp - SP_ZEROCNK;
        double e2 = e2_base + sp_wobf(t2) - sp_wobf(e2_base) - thetam;
        eor = e2 * rate;
        rate = (t2 - t1) / (e2 - e1);
        if (!(rate - rate == 0.0)) break;
        t1 = t2;
        e1 = e2;
        iters += 1;
    }
    return t1 - eor;
}
__device__ double sp_wetlift(double p, double t, double p2) {
    double thta = sp_theta(p, t, 1000.0);
    return sp_satlift(p2, thta - sp_wobf(thta) + sp_wobf(t));
}
__device__ void sp_drylift(double p, double t, double td, double* p2, double* t2) {
    double s = t - td;
    double dlt = s * (1.2185 + 0.001278 * t + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t));
    *t2 = t - dlt;
    double ratio = (sp_theta(p, t, 1000.0) + SP_ZEROCNK) / (*t2 + SP_ZEROCNK);
    *p2 = 1000.0 / wm_pow(ratio, 1.0 / SP_ROCP);
}
__device__ double sp_dewpoint(double r, double p) {
    double q = r > 1e-10 ? r : 1e-10;
    double u = q * p / (0.622 + q) / 6.112;
    double l = wm_ln(u > 1e-10 ? u : 1e-10);
    return 243.5 * l / (17.67 - l);
}
__device__ double sp_parcel_dewpoint(double r, double p, double t) {
    double td = sp_dewpoint(r, p);
    return td < t ? td : t;
}

struct SpPoint { double p, lnp, h, t, td, tv; };
struct SpWalk { int i; SpPoint a, b; };
struct SpParcel { double p, t, td; };

struct Sounding {
    const Col* col;
    int first, n;
    double pg, ptop;

    __device__ void init(const Col& c) {
        col = &c;
        pg = c.psfc / 100.0;
        first = 0;
        while (first < c.nz && (c.P(first) / 100.0 >= pg - 0.1 || 0.5 * (c.ZI(first) + c.ZI(first + 1)) - c.zsfc <= 1.0)) first += 1;
        ptop = c.nz > first ? c.P(c.nz - 1) / 100.0 : pg;
        n = c.nz - first + 1;
    }
    __device__ __noinline__ SpPoint point(int i) const {
        double p, t, r, h;
        if (i == 0) {
            p = pg; t = col->t2 - 273.15; r = col->q2; h = 0.0;
        } else {
            int k = first + i - 1;
            p = col->P(k) / 100.0; t = col->T(k) - 273.15; r = col->R(k); h = 0.5 * (col->ZI(k) + col->ZI(k + 1)) - col->zsfc;
        }
        double td = sp_parcel_dewpoint(r, p, t);
        SpPoint q;
        q.p = p; q.lnp = wm_ln(p); q.h = h; q.t = t; q.td = td; q.tv = sp_virtemp(p, t, td);
        return q;
    }
    __device__ void walk(SpWalk& w) const { w.i = 0; w.a = point(0); w.b = point(1); }

    __device__ __noinline__ double at(SpWalk& w, double p, int field) const {
        if (!(p <= pg && p >= ptop)) return sp_nan();
        if (w.a.p < p) walk(w);
        while (w.i + 2 < n && w.b.p > p) {
            w.i += 1;
            w.a = w.b;
            w.b = point(w.i + 1);
        }
        double f0, f1;
        if (field == SP_H) { f0 = w.a.h; f1 = w.b.h; }
        else if (field == SP_T) { f0 = w.a.t; f1 = w.b.t; }
        else if (field == SP_TD) { f0 = w.a.td; f1 = w.b.td; }
        else { f0 = w.a.tv; f1 = w.b.tv; }
        return f0 + (f1 - f0) * ((wm_ln(p) - w.a.lnp) / (w.b.lnp - w.a.lnp));
    }

    __device__ SpParcel ground() const {
        SpPoint a = point(0);
        SpParcel out;
        out.p = a.p; out.t = a.t; out.td = a.td;
        return out;
    }

    __device__ SpParcel mixed_layer() const {
        double depth = 100.0;
        double top_p = pg - depth;
        SpWalk w;
        walk(w);
        double p0 = w.a.p, th0 = sp_theta(w.a.p, w.a.t, 1000.0), w0 = sp_mixratio(w.a.p, w.a.td);
        double sth = 0.0, sw = 0.0;
        int i = 1;
        while (true) {
            SpPoint q = i < n ? point(i) : w.a;
            bool top = i >= n || q.p <= top_p;
            double p1 = q.p, t1 = q.t, td1 = q.td;
            if (top) { p1 = top_p; t1 = at(w, top_p, SP_T); td1 = at(w, top_p, SP_TD); }
            double th1 = sp_theta(p1, t1, 1000.0);
            double w1 = sp_mixratio(p1, td1);
            sth += 0.5 * (th0 + th1) * (p0 - p1);
            sw += 0.5 * (w0 + w1) * (p0 - p1);
            if (top) break;
            p0 = p1; th0 = th1; w0 = w1;
            i += 1;
        }
        SpParcel out;
        out.p = pg;
        out.t = (sth / depth + SP_ZEROCNK) * wm_pow(pg / 1000.0, SP_ROCP) - SP_ZEROCNK;
        out.td = sp_temp_at_mixrat(sw / depth, pg);
        return out;
    }

    __device__ SpParcel most_unstable() const {
        SpWalk w;
        walk(w);
        SpParcel best;
        best.p = pg; best.t = w.a.t; best.td = w.a.td;
        double best_val = -1.0e30;
        double end = pg - 300.0;
        double p = pg;
        while (p >= end) {
            double t = at(w, p, SP_T);
            double td = at(w, p, SP_TD);
            double p2, t2;
            sp_drylift(p, t, td, &p2, &t2);
            double mt = sp_wetlift(p2, t2, 1000.0);
            if (mt > best_val) {
                best_val = mt;
                best.p = p; best.t = t; best.td = td;
            }
            p -= 1.0;
        }
        return best;
    }

    __device__ __noinline__ void lift(SpParcel s, double* cape_out, double* cin_out) const {
        *cape_out = 0.0;
        *cin_out = sp_nan();
        double pres = s.p, tmpc = s.t, dwpc = s.td;
        if (n < 2 || !(pres - pres == 0.0 && tmpc - tmpc == 0.0 && dwpc - dwpc == 0.0)) return;
        dwpc = dwpc < tmpc ? dwpc : tmpc;
        double lcl_p, lcl_t;
        sp_drylift(pres, tmpc, dwpc, &lcl_p, &lcl_t);
        if (!(lcl_p - lcl_p == 0.0)) return;
        SpWalk w;
        walk(w);
        double totp = 0.0, neg = 0.0;

        // Below the LCL: the negative area every hPa.
        double theta_parcel = sp_theta(lcl_p, lcl_t, 1000.0);
        double blmr = sp_mixratio(pres, dwpc);
        double p = pg > pres ? pres : pg;
        double prev_d = sp_nan(), prev_h = sp_nan();
        while (p >= lcl_p - 1.0) {
            double h = at(w, p, SP_H);
            double env_theta = sp_theta(p, at(w, p, SP_T), 1000.0);
            double tv_env = sp_virtemp(p, env_theta, at(w, p, SP_TD));
            double d = (sp_virtemp(p, theta_parcel, sp_temp_at_mixrat(blmr, p)) - tv_env) / (tv_env + SP_ZEROCNK);
            double area = SP_G * (prev_d + d) / 2.0 * (h - prev_h);
            if (area < 0.0) neg += area;
            prev_d = d;
            prev_h = h;
            p -= 1.0;
        }

        // Above it: from the LCL to the next level, then level to level.
        double pbot = pg > pres ? pres : pg;
        if (pbot > lcl_p) pbot = lcl_p;
        if (pbot < ptop) return;
        double lclpres = lcl_p < pg ? lcl_p : pg;
        double pe1 = pbot;
        double h1 = at(w, pe1, SP_H);
        double te1 = at(w, pe1, SP_TV);
        double tp1 = sp_wetlift(lcl_p, lcl_t, pe1);
        double area = 0.0;
        bool open = false;
        double open_lfc = 0.0, open_totp = 0.0, open_neg = 0.0;
        double lfcpres = sp_nan();
        bool have = false;
        double cape = 0.0, cin = sp_nan();
        for (int i = 1; i < n; ++i) {
            SpPoint q = point(i);
            if (q.p >= pbot) continue;
            double tp2 = sp_wetlift(pe1, tp1, q.p);
            double d1 = (sp_virtemp(pe1, tp1, tp1) - te1) / (te1 + SP_ZEROCNK);
            double d2 = (sp_virtemp(q.p, tp2, tp2) - q.tv) / (q.tv + SP_ZEROCNK);
            double last = area;
            area = SP_G * (d1 + d2) / 2.0 * (q.h - h1);
            if (area > 0.0) totp += area;
            if (area < 0.0) neg += area;
            double pelast = pe1;
            pe1 = q.p;
            te1 = q.tv;
            tp1 = tp2;
            h1 = q.h;

            // A layer opens: its LFC, in 5 hPa steps from the last level.
            if (area >= 0.0 && last <= 0.0) {
                bool found = false;
                double pe3 = pelast;
                while (pe3 > 0.0) {
                    double wl = sp_wetlift(pe1, tp1, pe3);
                    if (at(w, pe3, SP_TV) < sp_virtemp(pe3, wl, wl)) {
                        lfcpres = pe3;
                        found = true;
                        break;
                    }
                    pe3 -= 5.0;
                }
                if (lfcpres >= lclpres) lfcpres = lclpres;
                if (found && !open) {
                    open = true;
                    open_lfc = lfcpres;
                    open_totp = totp - (area > 0.0 ? area : 0.0);
                    open_neg = neg - (area < 0.0 ? area : 0.0);
                }
            }

            // A layer ends: its EL, the same way.
            if (area <= 0.0 && last >= 0.0) {
                double pe3 = pelast;
                while (true) {
                    double wl = sp_wetlift(pe1, tp1, pe3);
                    if (at(w, pe3, SP_TV) >= sp_virtemp(pe3, wl, wl)) break;
                    pe3 -= 5.0;
                    if (pe3 <= 0.0) break;
                }
                if (open) {
                    open = false;
                    double held = totp - open_totp;
                    if (pe3 < open_lfc && held > 0.0 && (!have || held > cape)) {
                        have = true;
                        cape = held;
                        cin = open_neg;
                    }
                }
            }
        }
        // Still buoyant at the top: the layer ends there.
        if (open) {
            double held = totp - open_totp;
            if (ptop < open_lfc && held > 0.0 && (!have || held > cape)) {
                cape = held;
                cin = open_neg;
            }
        }
        *cape_out = cape;
        *cin_out = cin;
    }
};

__device__ void lcl_tp(double p_o, double t_o, double r_o, double* t_l, double* p_l) {
    double tl = lcl_temperature(t_o, r_o, p_o);
    if (tl >= t_o) {
        *t_l = t_o;
        *p_l = p_o;
    } else {
        *t_l = tl;
        *p_l = p_o * wm_pow(tl / t_o, 1.0 / KAPPA_);
    }
}

__device__ double lcl_height_agl(const Col& col, double p_o, double t_o, double r_o) {
    if (!(isfinite(p_o) && isfinite(t_o) && r_o > 0.0)) return __longlong_as_double(0x7ff8000000000000LL);
    double t_l, p_lcl;
    lcl_tp(p_o, t_o, r_o, &t_l, &p_lcl);
    if (p_lcl >= p_o || p_lcl >= col.PI(0)) return 0.0;
    int nz = col.nz;
    if (p_lcl < col.PI(nz)) return __longlong_as_double(0x7ff8000000000000LL);
    for (int k = 0; k < nz; ++k) {
        double pa = col.PI(k), pb = col.PI(k + 1);
        if (p_lcl <= pa && p_lcl > pb) {
            double w = wm_ln(pa / p_lcl) / wm_ln(pa / pb);
            double z = col.ZI(k) + (col.ZI(k + 1) - col.ZI(k)) * w;
            return fmax_(z - col.zsfc, 0.0);
        }
    }
    return fmax_(col.ZI(nz) - col.zsfc, 0.0);
}

__device__ __forceinline__ bool finite_(double v) { return isfinite(v); }

// Parcel kernel: blockIdx.y selects the parcel type
// 0 = surface-based (+ its LCL height), 1 = mixed layer, 2 = most unstable,
// 3 = best of six 30 hPa layers (+ lcl_height from layer 0).
extern "C" __global__ void woof_severe_parcels_v1(
    int nz, int n,
    const float* __restrict__ p, const float* __restrict__ tk, const float* __restrict__ r,
    const float* __restrict__ p_int, const float* __restrict__ z_int,
    const float* __restrict__ zsfc, const float* __restrict__ psfc,
    const float* __restrict__ t2, const float* __restrict__ q2, const float* __restrict__ p2,
    float* __restrict__ out, double* __restrict__ keep)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int kind = blockIdx.y;
    if (c >= n) return;
    const double nan_ = __longlong_as_double(0x7ff8000000000000LL);
    Col col;
    col.nz = nz; col.n = n; col.c = c;
    col.p = p; col.tk = tk; col.r = r; col.p_int = p_int; col.z_int = z_int;
    col.zsfc = (double)zsfc[c]; col.psfc = (double)psfc[c];
    col.t2 = (double)t2[c]; col.q2 = (double)q2[c]; col.p2 = (double)p2[c];
    bool ok = finite_(col.zsfc) && finite_(col.psfc) && finite_(col.t2) && finite_(col.q2) && finite_(col.p2);
    for (int k = 0; k < nz; ++k) ok = ok && finite_(col.P(k)) && finite_(col.T(k)) && finite_(col.R(k));
    for (int k = 0; k <= nz; ++k) ok = ok && finite_(col.PI(k)) && finite_(col.ZI(k));
    long long N = n;
    if (!ok) {
        if (kind == 0) {
            out[0 * N + c] = nan_; out[1 * N + c] = nan_; out[21 * N + c] = nan_;
            keep[0 * N + c] = nan_; keep[1 * N + c] = nan_; keep[2 * N + c] = nan_;
        }
        if (kind == 1) { out[2 * N + c] = nan_; out[3 * N + c] = nan_; }
        if (kind == 2) { out[4 * N + c] = nan_; out[5 * N + c] = nan_; }
        if (kind == 3) { out[6 * N + c] = nan_; out[7 * N + c] = nan_; out[8 * N + c] = nan_; }
        return;
    }
    double cape = nan_, cin = nan_;
    Sounding snd;
    snd.init(col);
    if (kind == 0) {
        if (snd.n >= 2) snd.lift(snd.ground(), &cape, &cin);
        double sblcl = lcl_height_agl(col, col.p2, col.t2, col.q2);
        out[0 * N + c] = (float)cape;
        out[1 * N + c] = (float)cin;
        out[21 * N + c] = (float)sblcl;
        keep[0 * N + c] = cape;
        keep[1 * N + c] = cin;
        keep[2 * N + c] = sblcl;
    } else if (kind == 1) {
        if (snd.n >= 2) snd.lift(snd.mixed_layer(), &cape, &cin);
        out[2 * N + c] = (float)cape;
        out[3 * N + c] = (float)cin;
    } else if (kind == 2) {
        // The most unstable parcel stands only when its CAPE is above the surface parcel's (severe/parcel.rs).
        if (snd.n >= 2) {
            SpParcel start = snd.ground();
            for (int parcel = 0; parcel < 2; ++parcel) {
                double c_one, n_one;
                snd.lift(start, &c_one, &n_one);
                if (parcel == 0 || c_one > cape) { cape = c_one; cin = n_one; }
                if (parcel == 0) start = snd.most_unstable();
            }
        }
        out[4 * N + c] = (float)cape;
        out[5 * N + c] = (float)cin;
    } else {
        double pg = col.PI(0);
        double b_te = -1.0 / 0.0, b_p = 0.0, b_t = 0.0, b_r = 0.0;
        double lclh = nan_;
        for (int i = 0; i < 6; ++i) {
            double p_bot = pg - 3000.0 * (double)i;
            double th, rr;
            layer_mean(col, p_bot - 3000.0, p_bot, &th, &rr);
            double pm = p_bot - 1500.0;
            double t = t_from_theta(th, pm);
            double te = theta_e_parcel(t, pm, fmax_(rr, R_FLOOR_));
            if (i == 0) lclh = lcl_height_agl(col, col.psfc, t_from_theta(th, col.psfc), rr);
            if (te > b_te) {
                b_te = te; b_p = pm; b_t = t; b_r = rr;
            }
        }
        if (isfinite(b_te)) {
            SpParcel start;
            start.p = b_p / 100.0;
            start.t = b_t - 273.15;
            start.td = sp_parcel_dewpoint(b_r, start.p, start.t);
            if (snd.n >= 2) snd.lift(start, &cape, &cin);
        }
        out[6 * N + c] = (float)cape;
        out[7 * N + c] = (float)cin;
        out[8 * N + c] = (float)lclh;
    }
}

// ---- wind profile: points (0, w10), (10, w10), mass levels above 10 m ----
struct Wind {
    int nz, n, c;
    const float *zm, *u, *v;
    double zsfc, u10, v10;
    __device__ double Z(int k) const { return (double)zm[(long long)k * n + c] - zsfc; }
    __device__ double U(int k) const { return (double)u[(long long)k * n + c]; }
    __device__ double V(int k) const { return (double)v[(long long)k * n + c]; }
};

__device__ bool wind_at(const Wind& w, double h, double* uo, double* vo) {
    if (h <= Z10_) { *uo = w.u10; *vo = w.v10; return true; }
    // first segment (0 -> 10 m) cannot contain h > 10.
    double za = Z10_, ua = w.u10, va = w.v10;
    for (int k = 0; k < w.nz; ++k) {
        double zb = w.Z(k);
        if (!(zb > Z10_)) continue;
        double ub = w.U(k), vb = w.V(k);
        if (h >= za && h <= zb) {
            double t = (h - za) / (zb - za);
            *uo = ua + (ub - ua) * t;
            *vo = va + (vb - va) * t;
            return true;
        }
        za = zb; ua = ub; va = vb;
    }
    return false;
}

__device__ __forceinline__ void seg_mean(double za, double ua, double va, double zb, double ub, double vb,
                                         double h1, double h2, double* su, double* sv) {
    double lo = fmax_(za, h1);
    double hi = fmin_(zb, h2);
    if (hi > lo) {
        double tl = (lo - za) / (zb - za);
        double th = (hi - za) / (zb - za);
        double ul = ua + (ub - ua) * tl, vl = va + (vb - va) * tl;
        double uh = ua + (ub - ua) * th, vh = va + (vb - va) * th;
        *su += 0.5 * (ul + uh) * (hi - lo);
        *sv += 0.5 * (vl + vh) * (hi - lo);
    }
}

__device__ bool wind_layer_mean(const Wind& w, double h1, double h2, double* uo, double* vo) {
    double ztop = Z10_;
    for (int k = 0; k < w.nz; ++k) {
        double z = w.Z(k);
        if (z > Z10_) ztop = z;
    }
    if (ztop < h2) return false;
    double su = 0.0, sv = 0.0;
    seg_mean(0.0, w.u10, w.v10, Z10_, w.u10, w.v10, h1, h2, &su, &sv);
    double za = Z10_, ua = w.u10, va = w.v10;
    for (int k = 0; k < w.nz; ++k) {
        double zb = w.Z(k);
        if (!(zb > Z10_)) continue;
        double ub = w.U(k), vb = w.V(k);
        seg_mean(za, ua, va, zb, ub, vb, h1, h2, &su, &sv);
        za = zb; ua = ub; va = vb;
    }
    *uo = su / (h2 - h1);
    *vo = sv / (h2 - h1);
    return true;
}

__device__ bool wind_srh(const Wind& w, double h, double cu, double cv, double* out) {
    double pu = w.u10, pv = w.v10, pz = Z10_;
    double sum = 0.0;
    for (int k = 0; k < w.nz; ++k) {
        double z = w.Z(k);
        if (!(z > Z10_)) continue;
        double u = w.U(k), v = w.V(k);
        double nu, nv;
        bool done;
        if (z < h) {
            nu = u; nv = v; done = false;
        } else {
            double t = (h - pz) / (z - pz);
            nu = pu + (u - pu) * t;
            nv = pv + (v - pv) * t;
            done = true;
        }
        sum += (nu - cu) * (pv - cv) - (pu - cu) * (nv - cv);
        if (done) { *out = sum; return true; }
        pu = nu; pv = nv; pz = z;
    }
    return false;
}

extern "C" __global__ void woof_severe_winds_v1(
    int nz, int n,
    const float* __restrict__ z_mass, const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ zsfc, const float* __restrict__ u10, const float* __restrict__ v10,
    float* __restrict__ out, double* __restrict__ keep)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double nan_ = __longlong_as_double(0x7ff8000000000000LL);
    long long N = n;
    Wind w;
    w.nz = nz; w.n = n; w.c = c; w.zm = z_mass; w.u = u; w.v = v;
    w.zsfc = (double)zsfc[c]; w.u10 = (double)u10[c]; w.v10 = (double)v10[c];
    bool ok = finite_(w.zsfc) && finite_(w.u10) && finite_(w.v10);
    for (int k = 0; k < nz; ++k) ok = ok && finite_(w.Z(k)) && finite_(w.U(k)) && finite_(w.V(k));
    double o[10];
    for (int i = 0; i < 10; ++i) o[i] = nan_;
    if (ok) {
        double um, vm, ul, vl, uh, vh;
        if (wind_layer_mean(w, 0.0, 6000.0, &um, &vm) && wind_layer_mean(w, 0.0, 500.0, &ul, &vl) &&
            wind_layer_mean(w, 5500.0, 6000.0, &uh, &vh)) {
            double su = uh - ul, sv = vh - vl;
            double mag = wm_sqrt(su * su + sv * sv);
            double cu, cv;
            if (mag > 0.0) {
                cu = um + BUNKERS_D_ * sv / mag;
                cv = vm - BUNKERS_D_ * su / mag;
            } else {
                cu = um;
                cv = vm;
            }
            o[0] = cu;
            o[1] = cv;
            double s;
            if (wind_srh(w, 1000.0, cu, cv, &s)) o[2] = s;
            if (wind_srh(w, 3000.0, cu, cv, &s)) o[3] = s;
        }
        double ua, va;
        if (wind_at(w, 1000.0, &ua, &va)) {
            o[4] = ua - w.u10;
            o[5] = va - w.v10;
            o[8] = wm_sqrt(o[4] * o[4] + o[5] * o[5]);
        }
        double du = 0.0, dv = 0.0;
        bool have06 = false;
#if SHEAR06_LAYER_MEANS
        double uh6, vh6, ul6, vl6;
        if (wind_layer_mean(w, 5500.0, 6000.0, &uh6, &vh6) && wind_layer_mean(w, 0.0, 500.0, &ul6, &vl6)) {
            du = uh6 - ul6;
            dv = vh6 - vl6;
            have06 = true;
        }
#else
        if (wind_at(w, 6000.0, &ua, &va)) {
            du = ua - w.u10;
            dv = va - w.v10;
            have06 = true;
        }
#endif
        if (have06) {
            o[6] = du;
            o[7] = dv;
            o[9] = wm_sqrt(o[6] * o[6] + o[7] * o[7]);
        }
    }
    for (int i = 0; i < 10; ++i) out[(9 + i) * N + c] = (float)o[i];
    keep[3 * N + c] = o[2];
    keep[4 * N + c] = o[9];
}

// STP and EHI.  The CPU path combines its inputs in f64 before rounding, so
// this kernel reads the f64 copies the other two kernels keep (sbcape, sbcin,
// surface-parcel LCL height, SRH 0-1 km, 0-6 km bulk shear), not the rounded
// f32 planes.
extern "C" __global__ void woof_severe_indices_v1(
    int n, const double* __restrict__ keep, float* __restrict__ out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    long long N = n;
    const double nan_ = __longlong_as_double(0x7ff8000000000000LL);
    double sbcape = keep[0 * N + c], sbcin = keep[1 * N + c], sblcl = keep[2 * N + c];
    // A parcel with no LFC has CAPE 0 and CIN missing; STP weighs CIN by CAPE, so it reads 0 there.
    if (sbcin != sbcin && sbcape == 0.0) sbcin = 0.0;
    double srh01 = keep[3 * N + c], bwd06 = keep[4 * N + c];
    double stp = nan_;
    if (finite_(sbcape) && finite_(sbcin) && finite_(sblcl) && finite_(srh01) && finite_(bwd06)) {
        double lcl_term = sblcl < 1000.0 ? 1.0 : (sblcl > 2000.0 ? 0.0 : (2000.0 - sblcl) / 1000.0);
        double shear_term = bwd06 < 12.5 ? 0.0 : (bwd06 > 30.0 ? 1.5 : bwd06 / 20.0);
        double cin_term = sbcin > -50.0 ? 1.0 : (sbcin < -200.0 ? 0.0 : (200.0 + sbcin) / 150.0);
        stp = (sbcape / 1500.0) * lcl_term * (srh01 / 150.0) * shear_term * cin_term;
#if STP_FLOOR_ZERO
        if (stp < 0.0) stp = 0.0;
#endif
    }
    double ehi = (finite_(sbcape) && finite_(srh01)) ? sbcape * srh01 / 160000.0 : nan_;
    out[19 * N + c] = (float)stp;
    out[20 * N + c] = (float)ehi;
}
