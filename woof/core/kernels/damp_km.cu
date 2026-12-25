// WRF v4.7.1 module_diffusion_em.F cal_dampkm (:1353-1480), damp_opt = 1:
// the diffusive upper damping layer.  WRF calls it at the end of
// calculate_km_kh, after the mixing scheme has filled its coefficients and
// before phy_bc, and so does gpuwm.core.dycore.launch_wrf_cal_dampkm.  Inside
// zdamp of the top mass level each coefficient is raised to at least
//   dampk  = cos^2(90 deg * deltaz / zdamp) * ds^2/dt * dampcoef   (xkmh, xkhh)
//   dampkv = min(cos^2(90 deg * deltaz / zdamp) * dz^2/dt * dampcoef, dampk)
//                                                                 (xkmv, xkhv)
// with WRF's own deltaz (half the top layer, then each level's 1/rdz below
// it), ds = min(dx/msftx, dy/msfty) and dz the layer's 1/rdzw, from
// compute_diff_metrics' z_at_w = (ph + phb)/g.  One thread per column; the
// columns of the specified zone (spec_bdy_width - 1 rows) are left alone, as
// WRF leaves them.  xkmv and xkhv may be null where the route has no
// vertical pair (diff_opt = 1 uses xkmh and xkhh only).
extern "C" __global__ void wrf_cal_dampkm(
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ msft,
    float* __restrict__ xkmh, float* __restrict__ xkhh,
    float* __restrict__ xkmv, float* __restrict__ xkhv,
    const float dx, const float dy, const float dt,
    const float dampcoef, const float zdamp,
    const int nz, const int ny, const int nx, const int phb3d,
    const int i0, const int i1, const int j0, const int j1)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i < i0 || i > i1 || j < j0 || j > j1) return;
    const long plane = (long)ny * nx;
    const long column = (long)j * nx + i;
    const float g = 9.81f;                               // module_model_constants
    const float degrad90 = (3.1415926f / 180.f) * 90.f;  // DEGRAD*90.
// z_at_w divides by g as WRF does, rounded once (A146: a plain / g is a multiply by 1/g under -ftz=true on sm_100/120)
#define DAMP_ZW(k) __fdiv_rn(php[(long)(k) * plane + column] \
                             + phb[phb3d ? (long)(k) * plane + column : (long)(k)], g)
    const float ds = fminf(dx / msft[column], dy / msft[column]);
    const float kmmax = ds * ds / dt;
    float deltaz = 0.f;
    for (int k = nz - 1; k >= 0; --k) {
        const float rdzw = 1.0f / (DAMP_ZW(k + 1) - DAMP_ZW(k));
        if (k == nz - 1) {
            deltaz = 0.5f * (1.f / rdzw);
        } else {
            const float rdz = k == 0 ? 2.f / (DAMP_ZW(1) - DAMP_ZW(0))
                                     : 2.0f / (DAMP_ZW(k + 1) - DAMP_ZW(k - 1));
            deltaz = deltaz + 1.f / rdz;
        }
        const float dz = 1.f / rdzw;
        const float kmmvmax = dz * dz / dt;
        const float tmp = fminf(deltaz / zdamp, 1.f);
        const float dampk = cosf(degrad90 * tmp) * cosf(degrad90 * tmp) * kmmax * dampcoef;
        const float dampkv = fminf(cosf(degrad90 * tmp) * cosf(degrad90 * tmp) * kmmvmax * dampcoef,
                                   dampk);
        const long q = (long)k * plane + column;
        xkmh[q] = fmaxf(xkmh[q], dampk);
        xkhh[q] = fmaxf(xkhh[q], dampk);
        if (xkmv) xkmv[q] = fmaxf(xkmv[q], dampkv);
        if (xkhv) xkhv[q] = fmaxf(xkhv[q], dampkv);
    }
#undef DAMP_ZW
}
