// GFS_DCNV_generic_post / GFS_SCNV_generic_post (tend_opt 1, trans_trac, no 3-D diagnostics) and cnvc90 as
// CUDA kernels, statement for statement from ufs-community/ccpp-physics 8b1a00854f
// physics/Interstitials/UFS_SCM_NEPTUNE/{GFS_DCNV_generic_post.F90, GFS_SCNV_generic_post.F90, cnvc90.f}
// (Apache-2.0, Copyright 2017 NOAA, UCAR/NCAR CU/CIRES).  ArWen contribution, Apache-2.0.
//
// Layout: every array is the Fortran (col, lev[, n]) array with the column fastest, so element (i,k,n) is
// a[((n-1)*km + (k-1))*ncol + (i-1)]: one thread per (column, level).
// Build strict numerics with --fmad=false: each update is one IEEE multiply then one add, as gfortran -O2 on
// x86-64 evaluates gt0 + delt*ten_t.

// trmap[j] (j = 0..ntrans-1): the tracer number n (1-based) whose convective tracer slot is j+3 (otsptflag order)
extern "C" __global__ void samf_cnv_post(
    int ncol, int km, int ntrac, int nn, int ntrans, const int* __restrict__ trmap,
    int ntcw, int ntiw, int refill_clw12,     // refill_clw12: imp_physics == thompson in DCNV post (not TEMPO)
    double delt,
    double* __restrict__ gt0, double* __restrict__ gu0, double* __restrict__ gv0, double* __restrict__ gq0,
    const double* __restrict__ ten_t, const double* __restrict__ ten_u, const double* __restrict__ ten_v,
    double* __restrict__ ten_q, const double* __restrict__ dclw, double* __restrict__ clw,
    double* __restrict__ cnvw, double* __restrict__ cnvw_phy_f3d, int deep)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long plane = (long long)ncol * km;
    if (idx >= plane) return;
    // ten_q(1:im,:,n) = dclw(1:im,:,tracers) for the transported tracers
    for (int j = 0; j < ntrans; ++j) {
        const int n = trmap[j];
        ten_q[(long long)(n - 1) * plane + idx] = dclw[(long long)(j + 2) * plane + idx];
    }
    if (ntcw > 0) {
        if (ntiw > 0) {
            ten_q[(long long)(ntiw - 1) * plane + idx] = dclw[idx];
            ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[plane + idx];
        } else {
            ten_q[(long long)(ntcw - 1) * plane + idx] = dclw[idx] + dclw[plane + idx];
        }
    }
    // case (1): immediately apply tendencies
    gt0[idx] = gt0[idx] + delt * ten_t[idx];
    gu0[idx] = gu0[idx] + delt * ten_u[idx];
    gv0[idx] = gv0[idx] + delt * ten_v[idx];
    for (int n = 1; n <= ntrac; ++n) {
        const long long o = (long long)(n - 1) * plane + idx;
        gq0[o] = gq0[o] + delt * ten_q[o];
    }
    if (deep) {
        // DCNV post: clw(:,:,tracers) = gq0(:,:,n) for the transported tracers; clw(1:2) only for Thompson
        for (int j = 0; j < ntrans; ++j) {
            const int n = trmap[j];
            clw[(long long)(j + 2) * plane + idx] = gq0[(long long)(n - 1) * plane + idx];
        }
        if (refill_clw12) {
            clw[idx] = gq0[(long long)(ntiw - 1) * plane + idx];
            clw[plane + idx] = gq0[(long long)(ntcw - 1) * plane + idx];
        }
        // npdf3d == 0 .and. ncnvcld3d == 1
        cnvw_phy_f3d[idx] = cnvw[idx];
        cnvw[idx] = 0.0;
    } else {
        cnvw_phy_f3d[idx] = cnvw_phy_f3d[idx] + cnvw[idx];
    }
}

// per column: DCNV post rainc = frain*rain1 and cldwrk += cld1d*dtf; SCNV post rainc += frain*rain1
extern "C" __global__ void samf_cnv_post_col(int ncol, int deep, double frain, double dtf,
    const double* __restrict__ rain1, const double* __restrict__ cld1d, double* __restrict__ rainc,
    double* __restrict__ cldwrk)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    if (deep) {
        rainc[i] = frain * rain1[i];
        cldwrk[i] = cldwrk[i] + cld1d[i] * dtf;
    } else {
        rainc[i] = rainc[i] + frain * rain1[i];
    }
}

// cnvc90 (convective cloud cover for radiation, GFS's old diagnostic): one thread per column.
// prsi is (col, km+1) with the column fastest.
extern "C" __global__ void samf_cnvc90(int ncol, int km, double clstp, const double* __restrict__ rn,
    const int* __restrict__ kbot, const int* __restrict__ ktop, const double* __restrict__ prsi,
    double* __restrict__ acv, double* __restrict__ acvb, double* __restrict__ acvt, double* __restrict__ cv,
    double* __restrict__ cvb, double* __restrict__ cvt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const double cc[9] = {0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    const double p[9] = {.14, .31, .70, 1.6, 3.4, 7.7, 17., 38., 85.};
    const double cvb0 = 100.;
    int lz = 0, lc = 0;
    if (clstp >= 1000.) lz = 1;
    if (clstp >= 1100. || (clstp < 1000. && clstp >= 100.)) lc = 1;
    const double ah = fmod(clstp, 100.0);
    if (lz != 0) { acv[i] = 0.; acvb[i] = cvb0; acvt[i] = 0.; }
    if (lc != 0) {
        if (rn[i] > 0.) {
            acv[i] = acv[i] + rn[i];
            const double rb = (double)kbot[i];
            acvb[i] = (rb < acvb[i] || acvb[i] != acvb[i]) ? rb : acvb[i];
            const double rt = (double)ktop[i];
            acvt[i] = (rt > acvt[i] || acvt[i] != acvt[i]) ? rt : acvt[i];
        }
    }
    if (ah > 0.01 && ah < 99.99) {
        if (acv[i] > 0.) {
            const int itop = (int)round(acvt[i]);
            cvt[i] = prsi[(long long)itop * ncol + i];          // PRSI(i, ITOP+1)
            const int ibot = (int)round(acvb[i]);
            cvb[i] = prsi[(long long)(ibot - 1) * ncol + i];    // PRSI(i, IBOT)
        } else {
            cvb[i] = 0.; cvt[i] = 0.;
        }
        const double pmd = acv[i] * (24.e+3 / ah);
        int nmd = 0;
        for (int n = 1; n <= 9; ++n) if (pmd > p[n - 1]) nmd = n;
        if (nmd == 0) { cv[i] = 0.; cvb[i] = 0.; cvt[i] = 0.; }
        else if (nmd == 9) { cv[i] = cc[8]; }
        else {
            const double cc1 = cc[nmd - 1], cc2 = cc[nmd], p1 = p[nmd - 1], p2 = p[nmd];
            cv[i] = cc1 + (cc2 - cc1) * (pmd - p1) / (p2 - p1);
        }
    }
}
