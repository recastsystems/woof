// GPUWM_DYCORE_FAST_SLOW=1 (experimental, opt-in; gpuwm/core/dycore_fast.py).
//
// calc_p_alpha_3d_fast: WRF calc_p_rho_phi (kernels/diagnostics.cu calc_p_alpha) on a 3-D grid, one thread per
// cell instead of one per column, with the pressure power p0 * x^(cp/cv) formed as x * exp2f(0.4f * __log2f(x))
// (hardware base-2 exponential and logarithm), so p moves at the 1e-6 relative level and the forecast with it.
// Appended to the diagnostics unit (its macros, real, RD, P0 and RVOVRD) and never compiled alone.
extern "C" __global__
void calc_p_alpha_3d_fast(
    const real* __restrict__ thp,
    const real* __restrict__ php,
    const real* __restrict__ mup,
    const real* __restrict__ thb,
    const real* __restrict__ phb,
    const real* __restrict__ dphbr,
    const real* __restrict__ alb,
    const real* __restrict__ rdnw,
    const real* __restrict__ c1h,
    const real* __restrict__ c2h,
    const real* __restrict__ c3h,
    const real* __restrict__ c4h,
    const real* __restrict__ c3f,
    const real* __restrict__ c4f,
    const real* __restrict__ dc3f,
    const real* __restrict__ dc4f,
    const real* __restrict__ mub,
    const real* __restrict__ qv,
    real p_top, int hypso,
    int moist, int base3d, int nz, int ny, int nx,
    real* __restrict__ p,
    real* __restrict__ al,
    real* __restrict__ alt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const size_t st = (size_t)ny * nx;
    const size_t col = (size_t)j * nx + i;
    const size_t idx = (size_t)k * st + col;
    const size_t b0 = base3d ? idx : (size_t)k;
    const size_t b1 = base3d ? (idx + st) : (size_t)(k + 1);

    real mu = mub[col] + mup[col];
    real th = thb[b0] + thp[idx];
    if (moist) th *= (1.0f + RVOVRD * qv[idx]);
    real dphb = (phb[b1] - phb[b0]) + dphbr[b0];
    real dph = dphb + (php[idx + st] - php[idx]);
    real alb_v = alb[b0];
    real a, ap;
    if (hypso == 2) {
        real pfu = c3f[k + 1] * mu + c4f[k + 1] + p_top;
        real dpf = dc3f[k] * mu + dc4f[k];
        real phm = c3h[k] * mu + c4h[k] + p_top;
        ap = dph / (phm * log1pf(dpf / pfu)) - alb_v;
        a = ap + alb_v;
    } else {
        a = -dph * rdnw[k] / (c1h[k] * mu + c2h[k]);
        ap = a - alb_v;
    }
    alt[idx] = a;
    al[idx] = ap;
    real x = (RD * th) / (P0 * a);
    p[idx] = P0 * (x * exp2f(0.4f * __log2f(x)));
}
