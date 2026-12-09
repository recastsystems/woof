// The resident nest FORCE's boundary-table kernel, composed after kernels/nest.cu
// (gpuwm/core/nest_interp.py:_nest_module) whose SINT it uses; nest.cu's own text
// is unchanged.  GPUWM_NEST_FAST_INTERP (experimental, opt-in) compiles the
// composition with -DGPUWM_NEST_FAST_INTERP=1, contraction allowed.

// nest_bdy_interp1_all_sides with the parent step read from device memory
// (cdt_buf[0], the REAL cdt the by-value kernel takes), so a FORCE captured
// once in a CUDA graph replays under a varying parent step.  The SINT, the
// stored REAL*8 divisor and every table write are the by-value kernel's.
extern "C" __global__ void nest_bdy_interp1_all_sides_cdtbuf(
    const float* __restrict__ cfld,    // coupled parent @ t+dtp
    const float* __restrict__ nfld,    // coupled child current
    float* __restrict__ west_val, float* __restrict__ west_tend,
    float* __restrict__ east_val, float* __restrict__ east_tend,
    float* __restrict__ south_val, float* __restrict__ south_tend,
    float* __restrict__ north_val, float* __restrict__ north_tend,
    const int* __restrict__ ci_map,
    const int* __restrict__ ip_map,
    const int* __restrict__ cj_map,
    const int* __restrict__ jp_map,
    const float* __restrict__ xig,
    const float* __restrict__ xjg,
    const float* __restrict__ cdt_buf, // PARENT step, REAL, one word
    int sz,
    int nz, int nyc, int nxc, int nyp, int nxp)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ew = (size_t)nz * nyc * sz;
    size_t ns = (size_t)nz * nxc * sz;
    if (tid >= 2*(ew + ns)) return;
    int side;
    float* bdy_val;
    float* bdy_tend;
    if (tid < ew) {
        side = 0; bdy_val = west_val; bdy_tend = west_tend;
    } else if (tid < 2*ew) {
        side = 1; tid -= ew; bdy_val = east_val; bdy_tend = east_tend;
    } else if (tid < 2*ew + ns) {
        side = 2; tid -= 2*ew; bdy_val = south_val; bdy_tend = south_tend;
    } else {
        side = 3; tid -= 2*ew + ns; bdy_val = north_val; bdy_tend = north_tend;
    }
    int longn = (side < 2) ? nyc : nxc;
    int w = (int)(tid % sz);
    int l = (int)((tid / sz) % longn);
    int k = (int)(tid / ((size_t)sz * longn));
    int ic, jc;
    size_t slot;
    if (side == 0) {
        ic = w; jc = l; slot = I3(k, l, w, nyc, sz);
    } else if (side == 1) {
        ic = nxc - 1 - w; jc = l; slot = I3(k, l, w, nyc, sz);
    } else if (side == 2) {
        ic = l; jc = w; slot = I3(k, w, l, sz, nxc);
    } else {
        ic = l; jc = nyc - 1 - w; slot = I3(k, w, l, sz, nxc);
    }
    float ax = xig[ip_map[ic]];
    float ay = xjg[jp_map[jc]];
    float psca = sint_point(cfld, k, cj_map[jc], ci_map[ic], ax, ay,
                            nyp, nxp);
    float nv = nfld[I3(k, jc, ic, nyc, nxc)];
    float cdt = cdt_buf[0];
#ifdef GPUWM_NEST_FAST_INTERP
    float rdt = 1.0f / cdt;
    bdy_tend[slot] = rdt * (psca - nv);
#else
    double rdt = 1.0 / (double)cdt;                            // :2500
    bdy_tend[slot] = (float)(rdt * (double)(psca - nv));       // :2583
#endif
    bdy_val[slot] = nv;                                        // :2584
}
