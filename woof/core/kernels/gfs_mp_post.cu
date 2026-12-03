// Apache-2.0.  GFS v17 interstitials after TEMPO, as GPU columns: GFS_MP_generic_post (the
// TEMPO / Noah-MP / no-cal_pre branch: surface precipitation, the land model's precipitation
// inputs, freezing-rain and frozen-precipitation accumulations, the buckets, precipitable water)
// and maximum_hourly_diagnostics (the hourly maxima GFS writes).  Ported from ccpp-physics
// 8b1a0085 physics/Interstitials/UFS_SCM_NEPTUNE/GFS_MP_generic_post.F90 and
// maximum_hourly_diagnostics.F90 (Apache-2.0); line numbers below are that file's.
//
// Arithmetic: binary64 with explicit round-to-nearest operations (no contraction), and glibc's
// exp/pow (glibc_flt64.cuh), so the columns are the Fortran's words when GFS's build
// (-fdefault-real-8, every literal binary64) runs at -O0.  The convective-reflectivity merge
// (lines 209-251) is a diagnostic of refl_10cm; its log10 is CUDA's, so that one field is
// graded to a tolerance, not word for word.
#define RN_ADD(a,b) __dadd_rn((a),(b))
#define RN_SUB(a,b) __dsub_rn((a),(b))
#define RN_MUL(a,b) __dmul_rn((a),(b))
#define RN_DIV(a,b) __ddiv_rn((a),(b))

// calculate_tw_vectorized (GFS_MP_generic_post.F90:637-659): wet-bulb temperature, C.
__device__ double gfs_wet_bulb(double t, double td, double p_sfc) {
    const double gamma_const = 0.00066;
    double p_hpa = (p_sfc > 2000.0) ? RN_DIV(p_sfc, 100.0) : p_sfc;
    double e_actual = RN_MUL(6.112, glibc_exp(RN_DIV(RN_MUL(17.67, td), RN_ADD(td, 243.5))));
    double tw = RN_MUL(0.5, RN_ADD(t, td));
    for (int i = 1; i <= 5; ++i) {
        double es_tw = RN_MUL(6.112, glibc_exp(RN_DIV(RN_MUL(17.67, tw), RN_ADD(tw, 243.5))));
        double f = RN_ADD(RN_SUB(es_tw, e_actual), RN_MUL(RN_MUL(gamma_const, p_hpa), RN_SUB(tw, t)));
        double d = RN_ADD(tw, 243.5);
        double f_prime = RN_ADD(RN_DIV(RN_MUL(es_tw, RN_MUL(17.67, 243.5)), RN_MUL(d, d)), RN_MUL(gamma_const, p_hpa));
        double delta = RN_DIV(f, f_prime);
        tw = RN_SUB(tw, delta);
        tw = fmin(fmax(tw, td), t);
        if (fabs(delta) < 0.001) break;
    }
    return tw;
}

// GFS_MP_generic_post_run, imp_physics_tempo, lsm_noahmp, cal_pre false, exticeden false,
// lssav true, cplflx/cplchm/cpllnd false.  One thread per column; arrays are (level, column)
// with level 0 the lowest; tracer pointers name qv and the nncl condensates in GFS's order.
extern "C" __global__ void gfs_mp_generic_post_tempo(
    int ncol, int levs, int nncl, int nbuckets, double dtp, double dtf, double frain, double rainmin,
    double con_g, double con_t0c,
    const double* __restrict__ rainc, const double* __restrict__ rain1,
    const double* __restrict__ rain0, const double* __restrict__ snow0,
    const double* __restrict__ ice0, const double* __restrict__ graupel0,
    const double* __restrict__ tsfc, const double* __restrict__ t2m, const double* __restrict__ dpt2m,
    const double* __restrict__ u10m, const double* __restrict__ v10m, const double* __restrict__ lsmask,
    const double* __restrict__ prsl, const double* __restrict__ del,
    const double* const* __restrict__ q,          // [1 + nncl] pointers: qv, then condensates
    const double* __restrict__ phil, const double* __restrict__ gt0, const int* __restrict__ htop,
    double* __restrict__ refl_10cm,               // inout (level, column); null skips the merge
    double* __restrict__ rain, double* __restrict__ tprcp, double* __restrict__ ice,
    double* __restrict__ snow, double* __restrict__ graupel, double* __restrict__ srflag,
    double* __restrict__ prv,                     // 10 x ncol: raincprv rainncprv iceprv snowprv graupelprv
                                                  //            draincprv drainncprv diceprv dsnowprv dgraupelprv
    double* __restrict__ acc,                     // 14 x ncol inout: frzr frzrb frozr frozrb tsnowp tsnowpb
                                                  //   cnvprcp totprcp totice totsnw totgrp toticeb totsnwb totgrpb
    double* __restrict__ buckets,                 // 2 x nbuckets x ncol inout: cnvprcpb, totprcpb
    double* __restrict__ pwat)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const double zero = 0.0, one = 1.0;
    // :204
    double r = RN_ADD(rainc[i], RN_MUL(frain, rain1[i]));
    rain[i] = r;
    // :209-251 convective reflectivity merged into TEMPO's (samfdeepcnv on)
    if (refl_10cm != nullptr && rainc[i] > 0.0 && htop[i] > 0) {
        double onebg = RN_DIV(one, con_g);
        double zfrz = RN_MUL(phil[i], onebg);
        bool lfrz = true;
        for (int k = levs; k >= 1; --k) {
            long long ik = (long long)(k - 1) * ncol + i;
            if (gt0[ik] >= con_t0c && lfrz) { zfrz = RN_MUL(phil[ik], onebg); lfrz = false; }
        }
        double ztop = RN_MUL(phil[(long long)(htop[i] - 1) * ncol + i], onebg);
        double factor = RN_DIV(-2.0, fmax(1000.0, RN_SUB(ztop, zfrz)));
        double cuprate = RN_DIV(RN_MUL(rainc[i], 3.6e6), dtp);
        double ze_conv0 = RN_MUL(300.0, glibc_pow(cuprate, 1.4));
        for (int k = 1; k <= htop[i]; ++k) {
            long long ik = (long long)(k - 1) * ncol + i;
            double delz = RN_SUB(RN_MUL(phil[ik], onebg), zfrz);
            double fctz = (delz < 0.0) ? 1.0 : glibc_pow(10.0, RN_MUL(factor, delz));
            double ze_conv = RN_MUL(fctz, ze_conv0);
            double ze_mp = glibc_pow(10.0, RN_MUL(0.1, refl_10cm[ik]));
            refl_10cm[ik] = fmax(-20.0, RN_MUL(10.0, log10(RN_ADD(ze_mp, ze_conv))));
        }
    }
    // :254-298 freezing rain (wet-bulb ILR), snow and graupel accumulations
    {
        double twet = gfs_wet_bulb(RN_SUB(t2m[i], 273.15), RN_SUB(dpt2m[i], 273.15), prsl[i]);
        if (twet < -7.0) twet = -7.0;
        double frampr = RN_DIV(RN_MUL(RN_MUL(rain0[i], 39.37), 3600.0), dtp);
        double framv10m = RN_MUL(sqrt(RN_ADD(RN_MUL(u10m[i], u10m[i]), RN_MUL(v10m[i], v10m[i]))), 1.944);
        if ((int)round(lsmask[i]) == 1 && twet < 0.0 && frampr > 0.01) {
            double ILRp = RN_MUL(0.1395, glibc_pow(frampr, -0.541));
            double ILRt = RN_ADD(RN_SUB(RN_SUB(RN_MUL(-0.0071, RN_MUL(RN_MUL(twet, twet), twet)),
                                               RN_MUL(0.1039, RN_MUL(twet, twet))),
                                        RN_MUL(0.3904, twet)), 0.5545);
            double ILRv = RN_ADD(RN_ADD(RN_MUL(0.0014, RN_MUL(framv10m, framv10m)), RN_MUL(0.0027, framv10m)), 0.7574);
            double ILR;
            if (twet > -0.35) ILR = RN_ADD(RN_ADD(RN_MUL(0.7, ILRp), RN_MUL(0.29, ILRt)), RN_MUL(0.01, ILRv));
            else if (framv10m > 12.0) ILR = RN_ADD(RN_ADD(RN_MUL(0.73, ILRp), RN_MUL(0.01, ILRt)), RN_MUL(0.26, ILRv));
            else ILR = RN_ADD(RN_ADD(RN_MUL(0.79, ILRp), RN_MUL(0.2, ILRt)), RN_MUL(0.01, ILRv));
            ILR = fmax(0.0, fmin(ILR, 2.0));
            acc[0 * ncol + i] = RN_ADD(acc[0 * ncol + i], RN_MUL(ILR, rain0[i]));
            acc[1 * ncol + i] = RN_ADD(acc[1 * ncol + i], RN_MUL(ILR, rain0[i]));
        }
        acc[4 * ncol + i] = RN_ADD(acc[4 * ncol + i], snow0[i]);
        acc[5 * ncol + i] = RN_ADD(acc[5 * ncol + i], snow0[i]);
        acc[2 * ncol + i] = RN_ADD(acc[2 * ncol + i], graupel0[i]);
        acc[3 * ncol + i] = RN_ADD(acc[3 * ncol + i], graupel0[i]);
    }
    // :358-362 time-step precipitation for the land model
    double tp = fmax(zero, RN_ADD(rainc[i], RN_MUL(frain, rain1[i])));
    double gr = RN_MUL(frain, graupel0[i]);
    double ic = RN_MUL(frain, ice0[i]);
    double sn = RN_MUL(frain, snow0[i]);
    tprcp[i] = tp; graupel[i] = gr; ice[i] = ic; snow[i] = sn;
    // :368-384 Noah-MP: this step's amounts and rates, read by noahmpdrv on the next step
    {
        double rcp = rainc[i], rnp = RN_MUL(frain, rain1[i]);
        prv[0 * ncol + i] = rcp; prv[1 * ncol + i] = rnp; prv[2 * ncol + i] = ic;
        prv[3 * ncol + i] = sn; prv[4 * ncol + i] = gr;
        double tem = RN_DIV(one, RN_MUL(dtp, 0.001));
        prv[5 * ncol + i] = RN_MUL(tem, rcp); prv[6 * ncol + i] = RN_MUL(tem, rnp);
        prv[9 * ncol + i] = RN_MUL(tem, gr); prv[7 * ncol + i] = RN_MUL(tem, ic);
        prv[8 * ncol + i] = RN_MUL(tem, sn);
    }
    // :497-517 snow ratio for the land model (lsm /= lsm_ruc)
    {
        double sr_out = zero, csnow;
        if (tsfc[i] >= 273.15) csnow = zero; else csnow = rainc[i];
        double total = RN_ADD(RN_ADD(RN_ADD(RN_ADD(snow0[i], ice0[i]), graupel0[i]), rain0[i]), rainc[i]);
        if (total > rainmin) sr_out = RN_DIV(RN_ADD(RN_ADD(RN_ADD(snow0[i], ice0[i]), graupel0[i]), csnow), total);
        srflag[i] = sr_out;
    }
    // :547-562 accumulations (lssav)
    acc[6 * ncol + i] = RN_ADD(acc[6 * ncol + i], rainc[i]);
    acc[7 * ncol + i] = RN_ADD(acc[7 * ncol + i], r);
    acc[8 * ncol + i] = RN_ADD(acc[8 * ncol + i], ic);
    acc[9 * ncol + i] = RN_ADD(acc[9 * ncol + i], sn);
    acc[10 * ncol + i] = RN_ADD(acc[10 * ncol + i], gr);
    acc[11 * ncol + i] = RN_ADD(acc[11 * ncol + i], ic);
    acc[12 * ncol + i] = RN_ADD(acc[12 * ncol + i], sn);
    acc[13 * ncol + i] = RN_ADD(acc[13 * ncol + i], gr);
    for (int ib = 0; ib < nbuckets; ++ib) {
        buckets[(long long)ib * ncol + i] = RN_ADD(buckets[(long long)ib * ncol + i], rainc[i]);
        buckets[(long long)(nbuckets + ib) * ncol + i] = RN_ADD(buckets[(long long)(nbuckets + ib) * ncol + i], r);
    }
    // :610-628 precipitable water
    double pw = zero;
    for (int k = 0; k < levs; ++k) {
        long long ik = (long long)k * ncol + i;
        double w = zero;
        for (int c = 1; c <= nncl; ++c) w = RN_ADD(w, q[c][ik]);
        pw = RN_ADD(pw, RN_MUL(del[ik], RN_ADD(q[0][ik], w)));
    }
    pwat[i] = RN_MUL(pw, RN_DIV(one, con_g));
}

// maximum_hourly_diagnostics_run (maximum_hourly_diagnostics.F90:46-150) for imp_physics_tempo:
// TEMPO is not in the lradar list, and lightning_threat is off, so the maxima are the 10 m wind,
// 2 m T and RH, and the precipitation rate.  maxima: 8 x ncol inout:
// spd10max u10max v10max t02max t02min rh02max rh02min pratemax.
extern "C" __global__ void gfs_maximum_hourly(
    int ncol, int reset, double dtp,
    const double* __restrict__ u10m, const double* __restrict__ v10m, const double* __restrict__ pgr,
    const double* __restrict__ gt0, const double* __restrict__ t2m, const double* __restrict__ q2m,
    const double* __restrict__ rain, double* __restrict__ mx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const double PQ0 = 379.90516e0, A2A = 17.2693882, A3 = 273.16, A4 = 35.86, RHmin = 1.0e-6;
    double* spd = mx + 0 * ncol; double* umx = mx + 1 * ncol; double* vmx = mx + 2 * ncol;
    double* tmx = mx + 3 * ncol; double* tmn = mx + 4 * ncol; double* rhx = mx + 5 * ncol;
    double* rhn = mx + 6 * ncol; double* prx = mx + 7 * ncol;
    if (reset) {
        spd[i] = -999.0; umx[i] = -999.0; vmx[i] = -999.0; tmx[i] = -999.0; tmn[i] = 999.0;
        rhx[i] = -999.0; rhn[i] = 999.0; prx[i] = 0.0;
    }
    double tem = sqrt(RN_ADD(RN_MUL(u10m[i], u10m[i]), RN_MUL(v10m[i], v10m[i])));
    if (tem > spd[i]) { spd[i] = tem; umx[i] = u10m[i]; vmx[i] = v10m[i]; }
    double pshltr = RN_MUL(pgr[i], glibc_exp(RN_DIV(-0.068283, gt0[i])));
    double QCQ = RN_MUL(RN_DIV(PQ0, pshltr), glibc_exp(RN_DIV(RN_MUL(A2A, RN_SUB(t2m[i], A3)), RN_SUB(t2m[i], A4))));
    double rh02 = RN_DIV(q2m[i], QCQ);
    if (rh02 > 1.0) rh02 = 1.0;
    if (rh02 < RHmin) rh02 = RHmin;
    rhx[i] = fmax(rhx[i], rh02);
    rhn[i] = fmin(rhn[i], rh02);
    tmx[i] = fmax(tmx[i], t2m[i]);
    tmn[i] = fmin(tmn[i], t2m[i]);
    prx[i] = fmax(prx[i], RN_MUL(RN_DIV(3.6e6, dtp), rain[i]));
}

// The interface TKE SA-TKE-EDMF hands the SAMF convection in GFS v17 (satmedmfvdifq.F of
// production/GFS.v17 afc1d796, lines 470-494: tkeh(k) = 0.5*(tke(k)+tke(k+1)), tke the PBL's
// input TKE floored at tkmin = 1e-9, k = 1..km-1, and 0 at km).  samfdeepcnv/samfshalcnv read it
// for their TKE-enhanced entrainment.  (level, column) in and out, level 0 the lowest.
extern "C" __global__ void gfs_interface_tke(int ncol, int km, const double* __restrict__ tke,
                                             double* __restrict__ tkeh)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const double tkmin = 1.e-9;
    for (int k = 0; k < km - 1; ++k) {
        double a = fmax(tke[(long long)k * ncol + i], tkmin);
        double b = fmax(tke[(long long)(k + 1) * ncol + i], tkmin);
        tkeh[(long long)k * ncol + i] = RN_MUL(0.5, RN_ADD(a, b));
    }
    tkeh[(long long)(km - 1) * ncol + i] = 0.0;
}
