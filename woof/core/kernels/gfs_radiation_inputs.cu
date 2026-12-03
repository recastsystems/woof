// GFS v17 radiation inputs on the card: MERRA-2 aerosol climatology interpolation (aerinterp.F90 aerinterpol),
// GOCART aerosol optics per band (radiation_aerosols.F90 setaer -> aer_property_gocart, as rrtmgp_aerosol_optics
// hands them to RRTMGP), CO2 and fixed gases (radiation_gases.F90 getgases, ico2 2), mean cosine of the solar
// zenith angle over the radiation interval (radiation_astronomy.F90 coszmn), and the surface albedo and
// emissivity (GFS_radiation_surface.F90 with radiation_surface.F90 setalb ialb 2, setemis iems 2, Noah-MP).
// Ported from ufs-community/ccpp-physics 8b1a0085 (Apache-2.0); see NOTICE beside the Python module.
// Arrays are row-major (column, level[, band]) with level 0 the lowest layer, as GFS orders them.
// REAL is double (strict, compiled with --fmad=false) or float (fast). Evaluation order follows the Fortran.

#ifndef REAL
#define REAL double
#endif
typedef REAL real;

// Strict numerics: explicit round-to-nearest products and sums (no contraction whatever the flags), and the
// engine's glibc-equal double log/pow and correctly rounded cos (glibc_flt64.cuh, prepended by the loader).
#ifdef GPUWM_STRICT
#define MUL(a, b) __dmul_rn((a), (b))
#define ADD(a, b) __dadd_rn((a), (b))
#define LOG(x) g64_log::log(x)
#define POW(x, y) g64_pow::pow((x), (y))
#define COS(x) uw_cos(x)
#else
#define MUL(a, b) ((a) * (b))
#define ADD(a, b) ((a) + (b))
#define LOG(x) log(x)
#define POW(x, y) pow((x), (y))
#define COS(x) cos(x)
#endif

#define LEVSAER 72
#define NTRCAER 15
#define KCM1 5
#define KCM2 10
#define KRHLEV 36
#define NSWBND 14
#define NLWBND 16
#define NSWLWBD 30
#define NV_AOD 9   /* zero-based SW band (RRTMG order) holding 550 nm: 16000-22650 cm-1 */
#define NSPC 5

__device__ __forceinline__ real rmax(real a, real b) { return a > b ? a : b; }   // Fortran max: a if a>b
__device__ __forceinline__ real rmin(real a, real b) { return a < b ? a : b; }

// ---- setindxaer: horizontal indices and weights on the MERRA-2 grid (double, once per mesh)
extern "C" __global__ void merra2_setindx(const double* __restrict__ dlat, const double* __restrict__ dlon, int npts,
                                          const double* __restrict__ aer_lat, int jaero,
                                          const double* __restrict__ aer_lon, int iaero,
                                          int* jindx1, int* jindx2, double* ddy, int* iindx1, int* iindx2, double* ddx)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= npts) return;
    int j2 = jaero + 1;
    for (int i = 1; i <= jaero; ++i) { if (dlat[j] < aer_lat[i - 1]) { j2 = i; break; } }
    int j1 = j2 - 1 > 1 ? j2 - 1 : 1;
    j2 = j2 < jaero ? j2 : jaero;
    ddy[j] = (j2 != j1) ? (dlat[j] - aer_lat[j1 - 1]) / (aer_lat[j2 - 1] - aer_lat[j1 - 1]) : 1.0;
    int i2 = iaero + 1;
    for (int i = 1; i <= iaero; ++i) { if (dlon[j] < aer_lon[i - 1]) { i2 = i; break; } }
    int i1 = i2 - 1 > 1 ? i2 - 1 : 1;
    i2 = i2 < iaero ? i2 : iaero;
    ddx[j] = (i2 != i1) ? (dlon[j] - aer_lon[i1 - 1]) / (aer_lon[i2 - 1] - aer_lon[i1 - 1]) : 1.0;
    jindx1[j] = j1; jindx2[j] = j2; iindx1[j] = i1; iindx2[j] = i2;
}

// ---- aerinterpol, horizontal and time part: aerpm(col, L, ii) and aerpres(col, L).
// aerin: float32 (month 0/1, ii, L, lat, lon); aer_pres: float32 (month, L, lat, lon); L = 0 is the lowest.
extern "C" __global__ void merra2_hinterp(const float* __restrict__ aerin, const float* __restrict__ aer_pres,
                                          int nlat, int nlon, int npts,
                                          const int* __restrict__ jindx1, const int* __restrict__ jindx2,
                                          const double* __restrict__ ddy, const int* __restrict__ iindx1,
                                          const int* __restrict__ iindx2, const double* __restrict__ ddx,
                                          real tx1, real tx2, real* aerpm, real* aerpres)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)npts * LEVSAER) return;
    int j = (int)(t / LEVSAER), L = (int)(t % LEVSAER);
    real one = (real)1.0;
    real DDY = (real)ddy[j], DDX = (real)ddx[j];
    real temj = one - DDY, temi = one - DDX;
    real temij = MUL(temi, temj), temiy = MUL(temi, DDY), temjx = MUL(temj, DDX), ddxy = MUL(DDX, DDY);
    long plane = (long)nlat * nlon;
    long o11 = (long)(jindx1[j] - 1) * nlon + (iindx1[j] - 1);   // (I1, J1)
    long o22 = (long)(jindx2[j] - 1) * nlon + (iindx2[j] - 1);   // (I2, J2)
    long o12 = (long)(jindx2[j] - 1) * nlon + (iindx1[j] - 1);   // (I1, J2)
    long o21 = (long)(jindx1[j] - 1) * nlon + (iindx2[j] - 1);   // (I2, J1)
    for (int ii = 0; ii < NTRCAER; ++ii) {
        const float* a1 = aerin + ((long)(0 * NTRCAER + ii) * LEVSAER + L) * plane;
        const float* a2 = aerin + ((long)(1 * NTRCAER + ii) * LEVSAER + L) * plane;
        real s1 = ADD(ADD(ADD(MUL(temij, (real)a1[o11]), MUL(ddxy, (real)a1[o22])), MUL(temiy, (real)a1[o12])),
                      MUL(temjx, (real)a1[o21]));
        real s2 = ADD(ADD(ADD(MUL(temij, (real)a2[o11]), MUL(ddxy, (real)a2[o22])), MUL(temiy, (real)a2[o12])),
                      MUL(temjx, (real)a2[o21]));
        aerpm[((long)j * LEVSAER + L) * NTRCAER + ii] = ADD(MUL(tx1, s1), MUL(tx2, s2));
    }
    const float* p1 = aer_pres + (long)(0 * LEVSAER + L) * plane;
    const float* p2 = aer_pres + (long)(1 * LEVSAER + L) * plane;
    real s1 = ADD(ADD(ADD(MUL(temij, (real)p1[o11]), MUL(ddxy, (real)p1[o22])), MUL(temiy, (real)p1[o12])),
                  MUL(temjx, (real)p1[o21]));
    real s2 = ADD(ADD(ADD(MUL(temij, (real)p2[o11]), MUL(ddxy, (real)p2[o22])), MUL(temiy, (real)p2[o12])),
                  MUL(temjx, (real)p2[o21]));
    aerpres[(long)j * LEVSAER + L] = ADD(MUL(tx1, s1), MUL(tx2, s2));
}

// ---- aerinterpol, vertical part onto the model layers: aerout(col, k, ii)
extern "C" __global__ void merra2_vinterp(const real* __restrict__ prsl, int npts, int lev,
                                          const real* __restrict__ aerpm, const real* __restrict__ aerpres,
                                          real* aerout)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)npts * lev) return;
    int j = (int)(t / lev), L = (int)(t % lev);
    const real* pres = aerpres + (long)j * LEVSAER;
    const real* pm = aerpm + (long)j * LEVSAER * NTRCAER;
    real p = prsl[(long)j * lev + L];
    real* out = aerout + ((long)j * lev + L) * NTRCAER;
    if (p >= pres[0]) {
        for (int ii = 0; ii < NTRCAER; ++ii) out[ii] = pm[ii];
    } else if (p <= pres[LEVSAER - 1]) {
        for (int ii = 0; ii < NTRCAER; ++ii) out[ii] = pm[(LEVSAER - 1) * NTRCAER + ii];
    } else {
        int i1 = 0, i2 = 1;
        for (int k = 0; k < LEVSAER - 1; ++k) {
            if (p <= pres[k] && p > pres[k + 1]) { i1 = k; i2 = k + 1; break; }
        }
        real tem = (real)1.0 / (pres[i1] - pres[i2]);
        real tem1 = MUL(p - pres[i2], tem);
        real tem2 = MUL(pres[i1] - p, tem);
        for (int ii = 0; ii < NTRCAER; ++ii)
            out[ii] = ADD(MUL(pm[i1 * NTRCAER + ii], tem1), MUL(pm[i2 * NTRCAER + ii], tem2));
    }
}

// ---- setaer (bottom-up branch, gocart) -> aer_property_gocart -> aeropt, then rrtmgp_aerosol_optics band order.
// tables (REAL): extrhi/scarhi/ssarhi/asyrhi (KCM1, NSWLWBD); extrhi550 (KCM1);
// extrhd/scarhd/ssarhd/asyrhd (NSWLWBD, KCM2, KRHLEV) stored [ib][m][ih]; extrhd550 [m][ih]; rhlev (KRHLEV).
struct GocartTables {
    const real *extrhi, *scarhi, *ssarhi, *asyrhi, *extrhi550;
    const real *extrhd, *scarhd, *ssarhd, *asyrhd, *extrhd550, *rhlev;
};

extern "C" __global__ void gocart_optics(int ncol, int nlay,
                                         const real* __restrict__ p_lev, const real* __restrict__ p_lay,
                                         const real* __restrict__ tv_lay, const real* __restrict__ relhum,
                                         const real* __restrict__ aerfld,
                                         const real* __restrict__ extrhi, const real* __restrict__ scarhi,
                                         const real* __restrict__ ssarhi, const real* __restrict__ asyrhi,
                                         const real* __restrict__ extrhi550,
                                         const real* __restrict__ extrhd, const real* __restrict__ scarhd,
                                         const real* __restrict__ ssarhd, const real* __restrict__ asyrhd,
                                         const real* __restrict__ extrhd550, const real* __restrict__ rhlev,
                                         real con_rd, real rovg,
                                         real* aersw_tau, real* aersw_ssa, real* aersw_g,
                                         real* aerlw_tau, real* aerlw_ssa, real* aerlw_g,
                                         real* ext550, real* spcodp)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)ncol * nlay) return;
    int i = (int)(t / nlay), k = (int)(t % nlay);
    const real f_zero = (real)0.0, f_one = (real)1.0;
    const int num_radius[5] = {5, 5, 1, 2, 2};
    const int radius_lower[5] = {1, 6, 11, 12, 14};
    const int trc_to_aod[5] = {1, 5, 4, 2, 3};
    // setaer: hPa as rrtmgp_aerosol_optics passes them (p*0.01), layer thickness (km) and density
    real prsi_k = p_lev[(long)i * (nlay + 1) + k] * (real)0.01;
    real prsl_k = p_lay[(long)i * nlay + k] * (real)0.01;
    real prsln_k = LOG(prsi_k);
    real prsln_k1 = (k + 1 < nlay) ? LOG(p_lev[(long)i * (nlay + 1) + k + 1] * (real)0.01)
                                   : LOG(p_lay[(long)i * nlay + nlay - 1] * (real)0.01);
    real tv = tv_lay[(long)i * nlay + k];
    real dz = MUL(MUL(rovg, (prsln_k - prsln_k1)), tv);
    if (k == nlay - 1) dz = MUL((real)2.0, dz);
    real dz1 = MUL((real)1000., dz);
    real plv = MUL((real)100., prsl_k);
    real rho = plv / MUL(con_rd, tv);
    real aerms[NTRCAER];
    const real* af = aerfld + ((long)i * nlay + k) * NTRCAER;
    for (int m = 0; m < NTRCAER; ++m) aerms[m] = MUL(af[m], rho);
    real rh1 = relhum[(long)i * nlay + k];
    int ih2 = 1;
    while (rh1 > rhlev[ih2 - 1]) { ih2 = ih2 + 1; if (ih2 > KRHLEV) break; }
    int ih1 = ih2 - 1 > 1 ? ih2 - 1 : 1;
    ih2 = ih2 < KRHLEV ? ih2 : KRHLEV;
    real drh0 = rhlev[ih2 - 1] - rhlev[ih1 - 1];
    real drh1 = rh1 - rhlev[ih1 - 1];
    real rdrh = (ih1 == ih2) ? f_zero : drh1 / drh0;
    ih1 -= 1; ih2 -= 1;
    real spc[NSPC] = {f_zero, f_zero, f_zero, f_zero, f_zero};
    real tau550 = f_zero;
    for (int ib = 0; ib < NSWLWBD; ++ib) {
        real sum_tau = f_zero, sum_ssa = f_zero, sum_asy = f_zero, sum_tau_550 = f_zero, ext1_550 = f_zero;
        real ext1 = f_zero, asy1 = f_zero, sca1 = f_zero, ssa1 = f_zero, asy = f_zero, ssa = f_zero, tau;
        for (int m = 0; m < KCM1; ++m) {
            real cm = MUL(rmax(aerms[m], f_zero), dz1);
            ext1 = ADD(ext1, MUL(cm, extrhi[m * NSWLWBD + ib]));
            if (ib == NV_AOD) ext1_550 = ADD(ext1_550, MUL(cm, extrhi550[m]));
            sca1 = ADD(sca1, MUL(cm, scarhi[m * NSWLWBD + ib]));
            ssa1 = ADD(ssa1, MUL(MUL(cm, extrhi[m * NSWLWBD + ib]), ssarhi[m * NSWLWBD + ib]));
            asy1 = ADD(asy1, MUL(MUL(cm, scarhi[m * NSWLWBD + ib]), asyrhi[m * NSWLWBD + ib]));
        }
        tau = ext1;
        if (ext1 > f_zero) ssa = rmin(f_one, ssa1 / ext1);
        if (sca1 > f_zero) asy = rmin(f_one, asy1 / sca1);
        if (ib == NV_AOD) { spc[0] = ext1_550; sum_tau_550 = ADD(sum_tau_550, ext1_550); }
        sum_tau = ADD(sum_tau, tau);
        sum_ssa = ADD(sum_ssa, MUL(tau, ssa));
        sum_asy = ADD(sum_asy, MUL(MUL(tau, ssa), asy));
        for (int ntrc = 1; ntrc < NSPC; ++ntrc) {
            ext1 = f_zero; if (ib == NV_AOD) ext1_550 = f_zero;
            asy1 = f_zero; sca1 = f_zero; ssa1 = f_zero;
            int ktrc = trc_to_aod[ntrc];
            for (int nbin = 1; nbin <= num_radius[ntrc]; ++nbin) {
                int m1 = radius_lower[ntrc] + nbin - 1;     // 1-based species
                int m = m1 - num_radius[0];                 // 1-based rh-dependent species
                real cm = MUL(rmax(aerms[m1 - 1], f_zero), dz1);
                const long b = ((long)ib * KCM2 + (m - 1)) * KRHLEV;
                real ext01 = ADD(extrhd[b + ih1], MUL(rdrh, (extrhd[b + ih2] - extrhd[b + ih1])));
                real ext01_550 = f_zero;
                if (ib == NV_AOD) {
                    const long b5 = (long)(m - 1) * KRHLEV;
                    ext01_550 = ADD(extrhd550[b5 + ih1], MUL(rdrh, (extrhd550[b5 + ih2] - extrhd550[b5 + ih1])));
                }
                real sca01 = ADD(scarhd[b + ih1], MUL(rdrh, (scarhd[b + ih2] - scarhd[b + ih1])));
                real ssa01 = ADD(ssarhd[b + ih1], MUL(rdrh, (ssarhd[b + ih2] - ssarhd[b + ih1])));
                real asy01 = ADD(asyrhd[b + ih1], MUL(rdrh, (asyrhd[b + ih2] - asyrhd[b + ih1])));
                ext1 = ADD(ext1, MUL(cm, ext01));
                if (ib == NV_AOD) ext1_550 = ADD(ext1_550, MUL(cm, ext01_550));
                sca1 = ADD(sca1, MUL(cm, sca01));
                ssa1 = ADD(ssa1, MUL(MUL(cm, ext01), ssa01));
                asy1 = ADD(asy1, MUL(MUL(cm, sca01), asy01));
            }
            tau = ext1;
            if (ext1 > f_zero) ssa = rmin(f_one, ssa1 / ext1);
            if (sca1 > f_zero) asy = rmin(f_one, asy1 / sca1);
            if (ib == NV_AOD) { spc[ktrc - 1] = ext1_550; sum_tau_550 = ADD(sum_tau_550, ext1_550); }
            sum_tau = ADD(sum_tau, tau);
            sum_ssa = ADD(sum_ssa, MUL(tau, ssa));
            sum_asy = ADD(sum_asy, MUL(MUL(tau, ssa), asy));
        }
        real ssaae = f_one, asyae = f_zero;
        if (sum_tau > f_zero) ssaae = sum_ssa / sum_tau;
        if (sum_ssa > f_zero) asyae = sum_asy / sum_ssa;
        if (ib == NV_AOD) tau550 = sum_tau_550;
        if (ib < NSWBND) {
            int jb = (ib == NSWBND - 1) ? 0 : ib + 1;        // RRTMGP SW order: RRTMG's last band first
            long o = ((long)i * nlay + k) * NSWBND + jb;
            aersw_tau[o] = sum_tau; aersw_ssa[o] = ssaae; aersw_g[o] = asyae;
        } else {
            long o = ((long)i * nlay + k) * NLWBND + (ib - NSWBND);
            aerlw_tau[o] = sum_tau; aerlw_ssa[o] = ssaae; aerlw_g[o] = asyae;
        }
    }
    ext550[(long)i * nlay + k] = tau550;
    for (int m = 0; m < NSPC; ++m) spcodp[((long)i * nlay + k) * NSPC + m] = spc[m];
}

// aerodp(col, 0) = column 550 nm optical depth; aerodp(col, 1..5) = dust, black carbon, organic (waso),
// sulfate, sea salt. Summed bottom to top as aer_property_gocart sums.
extern "C" __global__ void gocart_aerodp(int ncol, int nlay, const real* __restrict__ ext550,
                                         const real* __restrict__ spcodp, real* aerodp)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    real s[NSPC + 1] = {0, 0, 0, 0, 0, 0};
    for (int k = 0; k < nlay; ++k) {
        s[0] = s[0] + ext550[(long)i * nlay + k];
        for (int m = 0; m < NSPC; ++m) s[m + 1] = s[m + 1] + spcodp[((long)i * nlay + k) * NSPC + m];
    }
    for (int m = 0; m <= NSPC; ++m) aerodp[(long)i * (NSPC + 1) + m] = s[m];
}

// ---- getgases (ico2 2, bottom-up): vmr_co2/n2o/ch4/o2 (col, lay). co2map: (month-row-fixed) [ilat][ilon].
extern "C" __global__ void gfs_gases(int ncol, int nlay, const real* __restrict__ p_lev,
                                     const real* __restrict__ xlon, const real* __restrict__ xlat,
                                     const real* __restrict__ co2map, real co2_upper, real tmp, real con_pi,
                                     real hfpi, real prsco2, real n2o, real ch4, real o2,
                                     real* vmr_co2, real* vmr_n2o, real* vmr_ch4, real* vmr_o2)
{
    long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)ncol * nlay) return;
    int i = (int)(t / nlay), k = (int)(t % nlay);
    real xlon1 = xlon[i];
    if (xlon1 < (real)0.0) xlon1 = xlon1 + con_pi;   // as getgases writes it
    real xlat1 = hfpi - xlat[i];
    int ilon = (int)(xlon1 * tmp + 1); ilon = ilon < 24 ? ilon : 24;
    int ilat = (int)(xlat1 * tmp + 1); ilat = ilat < 12 ? ilat : 12;
    real plvl = p_lev[(long)i * (nlay + 1) + k + 1] / (real)100.;
    vmr_co2[t] = (plvl >= prsco2) ? co2map[(ilat - 1) * 24 + (ilon - 1)] : co2_upper;
    vmr_n2o[t] = n2o; vmr_ch4[t] = ch4; vmr_o2[t] = o2;
}

// ---- coszmn: mean cosine of the zenith angle over the radiation interval (nstp sub-steps)
extern "C" __global__ void gfs_coszmn(int ncol, const real* __restrict__ xlon, const real* __restrict__ sinlat,
                                      const real* __restrict__ coslat, real solang, real anginc, real sollag,
                                      real sindec, real cosdec, int nstp, real czlimt, real* coszen, real* coszdg)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    real cz = (real)0.0;
    int ist = 0;
    for (int it = 1; it <= nstp; ++it) {
        real cns = solang + ((real)it - (real)0.5) * anginc + sollag;
        real coszn = sindec * sinlat[i] + cosdec * coslat[i] * COS(cns + xlon[i]);
        cz = cz + rmax((real)0.0, coszn);
        if (coszn > czlimt) ist = ist + 1;
    }
    real rstp = (real)1.0 / (real)nstp;
    coszdg[i] = cz * rstp;
    if (ist > 0 && cz != (real)0.0) cz = cz / (real)ist;
    coszen[i] = cz;
}

// ---- GFS_radiation_surface with setalb (ialb 2) and setemis (iems 2, lsm Noah-MP), frac_grid true,
// no CICE, no lake model, no albedo perturbation. sfcalb(col, 4): NIR direct, NIR diffuse, VIS direct, VIS diffuse.
extern "C" __global__ void gfs_sfc_alb_emis(int ncol,
        const real* __restrict__ landfrac, const real* __restrict__ lakefrac, const real* __restrict__ fice,
        const real* __restrict__ coszen, const real* __restrict__ snodi, const real* __restrict__ zorl,
        const real* __restrict__ hprime, const real* __restrict__ tsknf, const real* __restrict__ tisfc,
        const real* __restrict__ sncovr_ice,
        const real* __restrict__ albdvis, const real* __restrict__ albdnir,
        const real* __restrict__ albivis, const real* __restrict__ albinir,
        const real* __restrict__ semis_lnd, real* semis_ice, real* semis_wat,
        real min_seaice, real min_lakeice, real con_ttp,
        real* semis, real* sfcalb, real* sfc_alb_dif)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const real f_zero = (real)0.0, f_one = (real)1.0;
    const real emsref1 = (real)0.97, emsref7 = (real)0.96, emsref8 = (real)0.99;
    real cimin = lakefrac[i] > f_zero ? min_lakeice : min_seaice;
    real fracl = landfrac[i];
    real fraco = rmax(f_zero, f_one - fracl);
    real fraci; bool icy;
    if (fice[i] < cimin) { fraci = f_zero; icy = false; } else { fraci = fraco * fice[i]; icy = true; }
    fraco = rmax(f_zero, fraco - fraci);
    // setemis, iemslw 2
    semis_wat[i] = emsref1;
    real sfcemis_ice = emsref7;
    if (icy) {
        if (sncovr_ice[i] > f_zero) {
            sfcemis_ice = emsref7 * (f_one - sncovr_ice[i]) + emsref8 * sncovr_ice[i];
        } else if (snodi[i] > f_zero) {
            real asnow = (real)0.02 * snodi[i];
            real argh = rmin((real)0.50, rmax((real).025, (real)0.01 * zorl[i]));
            real hrgh = rmin(f_one, rmax((real)0.20, (real)1.0577 - (real)1.1538e-3 * hprime[i]));
            real fsno = asnow / (argh + asnow) * hrgh;
            sfcemis_ice = emsref7 * (f_one - fsno) + emsref8 * fsno;
        }
        semis_ice[i] = sfcemis_ice;
    }
    semis[i] = fracl * semis_lnd[i] + fraco * emsref1 + fraci * sfcemis_ice;
    // setalb, ialbflg 2
    real cz = coszen[i];
    real asevd_wat = (real)0.06, asend_wat = (real)0.06;
    real asevb_wat = asevd_wat, asenb_wat = asevd_wat;
    if (fraco > f_zero && cz > (real)0.0001) {
        asevb_wat = rmax(asevd_wat, (real)0.026 / (POW(cz, (real)1.7) + (real)0.065)
                         + (real)0.15 * (cz - (real)0.1) * (cz - (real)0.5) * (cz - f_one));
        asenb_wat = asevb_wat;
    }
    real asevd_ice, asend_ice, asevb_ice, asenb_ice;
    if (icy) {
        real asnow = (real)0.02 * snodi[i];
        real argh = rmin((real)0.50, rmax((real).025, (real)0.01 * zorl[i]));
        real hrgh = rmin(f_one, rmax((real)0.20, (real)1.0577 - (real)1.1538e-3 * hprime[i]));
        real fsno0 = asnow / (argh + asnow) * hrgh;
        real tk = tsknf[i];
        if (tk > (real)271.1 && tk < (real)271.5) {
            real d = tk - (real)271.1;
            real a1 = d * d;
            asevd_ice = (real)0.7 - (real)4.0 * a1;
            asend_ice = (real)0.65 - (real)3.6875 * a1;
        } else {
            asevd_ice = (real)0.70;
            asend_ice = (real)0.65;
        }
        asevb_ice = asevd_ice;
        asenb_ice = asend_ice;
        if (fsno0 > f_zero) {
            real dtgd = rmax(f_zero, rmin((real)5.0, (con_ttp - tisfc[i])));
            real b1 = (real)0.03 * dtgd;
            real asnvd = (asevd_ice + b1), asnnd = (asend_ice + b1), asnvb, asnnb;
            if (cz > (real)0.0001 && cz < (real)0.5) {
                real csnow = (real)0.5 * ((real)3.0 / (f_one + (real)4.0 * cz) - f_one);
                asnvb = rmin((real)0.98, asnvd + (f_one - asnvd) * csnow);
                asnnb = rmin((real)0.98, asnnd + (f_one - asnnd) * csnow);
            } else {
                asnvb = asnvd; asnnb = asnnd;
            }
            asevd_ice = asevd_ice * ((real)1. - fsno0) + asnvd * fsno0;
            asend_ice = asend_ice * ((real)1. - fsno0) + asnnd * fsno0;
            asevb_ice = asevb_ice * ((real)1. - fsno0) + asnvb * fsno0;
            asenb_ice = asenb_ice * ((real)1. - fsno0) + asnnb * fsno0;
        }
    } else {
        asevd_ice = (real)0.70; asend_ice = (real)0.65; asevb_ice = (real)0.70; asenb_ice = (real)0.65;
    }
    real lo = (real)0.01, hi = (real)0.99;
    real a1v = rmin(hi, rmax(lo, albdnir[i])) * fracl + asenb_wat * fraco + asenb_ice * fraci;
    real a2v = rmin(hi, rmax(lo, albinir[i])) * fracl + asend_wat * fraco + asend_ice * fraci;
    real a3v = rmin(hi, rmax(lo, albdvis[i])) * fracl + asevb_wat * fraco + asevb_ice * fraci;
    real a4v = rmin(hi, rmax(lo, albivis[i])) * fracl + asevd_wat * fraco + asevd_ice * fraci;
    sfcalb[(long)i * 4 + 0] = a1v; sfcalb[(long)i * 4 + 1] = a2v;
    sfcalb[(long)i * 4 + 2] = a3v; sfcalb[(long)i * 4 + 3] = a4v;
    sfc_alb_dif[i] = rmax((real)0.01, (real)0.5 * (a2v + a4v));
}
