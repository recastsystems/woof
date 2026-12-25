// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's 6th-order filter, 2-D Smagorinsky and specified-boundary kernels (diff6.cu, diff6_seam.cu, smag2d.cu, lbc_state.cu, lbc_flow.cu).
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// Reverse-Mode Adjoint & Exact JVP CUDA Kernels
// for gpuwm diff6.cu, diff6_seam.cu, lbc_state.cu, and lbc_flow.cu.
//
// ZERO floating-point atomicAdd: deterministic gather-transpose in FP64.

// NVRTC built-in math & size_t used directly (no standard C headers needed)

#define I3(k, j, i, ny, nx)   ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (ny) * (nxs) + (size_t)(j) * (nxs) + (i))
#define PERIODIC(i, n)        ((((i) % (n)) + (n)) % (n))

typedef float real;

// ============================================================================
// PART 1: diff6 (6th-order monotonic horizontal diffusion)
// ============================================================================

__device__ __forceinline__
double diff6_slope_x(const real* __restrict__ phb, const real* __restrict__ msfu,
                     int k, int jc, int ic, int ny, int nx,
                     int variant, int slopeopt, real dzthr_x, bool is_p1)
{
    if (slopeopt < 1) return 1.0;
    auto PHB = [&](int jj, int ii) -> float {
        return phb[I3(k, PERIODIC(jj, ny), PERIODIC(ii, nx), ny, nx)];
    };
    auto MSFX = [&](int jj, int ii) -> float {
        return msfu[(size_t)PERIODIC(jj, ny) * (nx + 1) + PERIODIC(ii, nx)];
    };
    float a0 = fabsf(PHB(jc, ic) - PHB(jc, ic - 1)) * MSFX(jc, ic);
    float a1 = fabsf(PHB(jc, ic + 1) - PHB(jc, ic)) * MSFX(jc, ic + 1);
    float dz;
    if (!is_p1) {
        dz = a0;
        if (variant == 1) {
            dz = fmaxf(a0, fabsf(PHB(jc, ic - 1) - PHB(jc, ic - 2)) * MSFX(jc, ic - 1));
        } else if (variant == 2) {
            dz = fmaxf(a0, fabsf(PHB(jc - 1, ic) - PHB(jc - 1, ic - 1)) * MSFX(jc - 1, ic));
        }
    } else {
        dz = a1;
        if (variant == 1) {
            dz = fmaxf(a1, a0);
        } else if (variant == 2) {
            dz = fmaxf(a1, fabsf(PHB(jc - 1, ic + 1) - PHB(jc - 1, ic)) * MSFX(jc - 1, ic + 1));
        }
    }
    return (double)fmaxf(1.0f - __fdiv_rn(dz, dzthr_x), 0.0f);
}

__device__ __forceinline__
double diff6_slope_y(const real* __restrict__ phb, const real* __restrict__ msfv,
                     int k, int jc, int ic, int ny, int nx,
                     int variant, int slopeopt, real dzthr_y, bool is_p1)
{
    if (slopeopt < 1) return 1.0;
    auto PHB = [&](int jj, int ii) -> float {
        return phb[I3(k, PERIODIC(jj, ny), PERIODIC(ii, nx), ny, nx)];
    };
    auto MSFY = [&](int jj, int ii) -> float {
        return msfv[(size_t)PERIODIC(jj, ny) * nx + PERIODIC(ii, nx)];
    };
    float b0 = fabsf(PHB(jc, ic) - PHB(jc - 1, ic)) * MSFY(jc, ic);
    float b1 = fabsf(PHB(jc + 1, ic) - PHB(jc, ic)) * MSFY(jc + 1, ic);
    float dz;
    if (!is_p1) {
        dz = b0;
        if (variant == 1) {
            dz = fmaxf(b0, fabsf(PHB(jc, ic - 1) - PHB(jc - 1, ic - 1)) * MSFY(jc, ic - 1));
        } else if (variant == 2) {
            dz = fmaxf(b0, fabsf(PHB(jc - 1, ic) - PHB(jc - 2, ic)) * MSFY(jc - 1, ic));
        }
    } else {
        dz = b1;
        if (variant == 1) {
            dz = fmaxf(b1, fabsf(PHB(jc + 1, ic - 1) - PHB(jc, ic - 1)) * MSFY(jc + 1, ic - 1));
        } else if (variant == 2) {
            dz = fmaxf(b1, b0);
        }
    }
    return (double)fmaxf(1.0f - __fdiv_rn(dz, dzthr_y), 0.0f);
}

// Stage 1 for diff6 backward: compute per-output flux & mass cotangent weights

// Optional smoothing of the monotonic limiter in the derivative only (gpuwm.ad.regional,
// Regularisation.diff6_limiter_width; off by default).  A face the engine's limiter drops
// (flux up the gradient) has derivative weight 0 on the exact path.  With width w > 0 it is
// given exp((df*g)/(g*g*w)), which tends to 0 far up the gradient and to 1 at the switch.
// With w <= 0 the weight is 0 and every kernel below computes the exact path's numbers.
__device__ __forceinline__
double diff6_reg_weight(float df_f, float g_f, double w)
{
    if (!(w > 0.0)) return 0.0;
    double g2 = (double)g_f * (double)g_f;
    if (g2 <= 1.0e-30) return 1.0;
    double arg = ((double)df_f * (double)g_f / g2) / w;
    if (arg >= 0.0) return 1.0;
    if (arg < -60.0) return 0.0;
    return exp(arg);
}

// act: the engine's own limiter decision.  lim: the derivative weight of a dropped face.
__device__ __forceinline__
double diff6_pick(bool act, double lim, double v)
{
    return act ? v : (lim > 0.0 ? lim * v : 0.0);
}

extern "C" __global__
void diff6_bwd_stage1(
    const real* __restrict__ f,
    const real* __restrict__ mut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    const real* __restrict__ msft,
    const double* __restrict__ cot_tend,
    double* __restrict__ wx_p0,
    double* __restrict__ wx_p1,
    double* __restrict__ wy_p0,
    double* __restrict__ wy_p1,
    double* __restrict__ amux_p0,
    double* __restrict__ amux_p1,
    double* __restrict__ amuy_p0,
    double* __restrict__ amuy_p1,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nys, int nx, int nxs,
    int variant, int wstag,
    int i_lo, int i_hi, int j_lo, int j_hi,
    double reg_diff6_width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nxs || j >= nys || k >= nlev) return;
    size_t out_idx = I3S(k, j, i, nys, nxs);

    bool active = !(wstag && (k == 0 || k == nlev - 1))
                  && (i >= i_lo && i <= i_hi && j >= j_lo && j <= j_hi);
    if (!active) {
        wx_p0[out_idx] = 0.0; wx_p1[out_idx] = 0.0;
        wy_p0[out_idx] = 0.0; wy_p1[out_idx] = 0.0;
        amux_p0[out_idx] = 0.0; amux_p1[out_idx] = 0.0;
        amuy_p0[out_idx] = 0.0; amuy_p1[out_idx] = 0.0;
        return;
    }

    int ic = PERIODIC(i, nx);
    int jc = PERIODIC(j, ny);

    auto FX = [&](int m) -> float {
        return f[I3S(k, jc, PERIODIC(ic + m, nx), nys, nxs)];
    };
    auto FY = [&](int m) -> float {
        return f[I3S(k, PERIODIC(jc + m, ny), ic, nys, nxs)];
    };
    auto CM = [&](int jj, int ii) -> double {
        double mv = (double)mut[(size_t)PERIODIC(jj, ny) * nx + PERIODIC(ii, nx)];
        return (double)c1[k] * mv + (double)c2[k];
    };

    // Exact FP32 branch decisions for mono == 2
    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = true, act_x1 = true;
    if (mono == 2) {
        if (dfx0_f * (FX(0) - FX(-1)) <= 0.0f) act_x0 = false;
        if (dfx1_f * (FX(1) - FX(0))  <= 0.0f) act_x1 = false;
    }
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0 = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0) - (double)FX(-1)) - 5.0*((double)FX(1) - (double)FX(-2)) + ((double)FX(2) - (double)FX(-3))));
    double dfx1 = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1) - (double)FX(0))  - 5.0*((double)FX(2) - (double)FX(-1)) + ((double)FX(3) - (double)FX(-2))));

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = true, act_y1 = true;
    if (mono == 2) {
        if (dfy0_f * (FY(0) - FY(-1)) <= 0.0f) act_y0 = false;
        if (dfy1_f * (FY(1) - FY(0))  <= 0.0f) act_y1 = false;
    }
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0 = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0) - (double)FY(-1)) - 5.0*((double)FY(1) - (double)FY(-2)) + ((double)FY(2) - (double)FY(-3))));
    double dfy1 = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1) - (double)FY(0))  - 5.0*((double)FY(2) - (double)FY(-1)) + ((double)FY(3) - (double)FY(-2))));

    double mux0, mux1, muy0, muy1;
    if (variant == 1) {
        mux0 = CM(jc, ic - 1);
        mux1 = CM(jc, ic);
        muy0 = 0.25 * (CM(jc - 1, ic - 1) + CM(jc - 1, ic) + CM(jc, ic - 1) + CM(jc, ic));
        muy1 = 0.25 * (CM(jc, ic - 1) + CM(jc, ic) + CM(jc + 1, ic - 1) + CM(jc + 1, ic));
    } else if (variant == 2) {
        mux0 = 0.25 * (CM(jc - 1, ic - 1) + CM(jc - 1, ic) + CM(jc, ic - 1) + CM(jc, ic));
        mux1 = 0.25 * (CM(jc - 1, ic) + CM(jc - 1, ic + 1) + CM(jc, ic) + CM(jc, ic + 1));
        muy0 = CM(jc - 1, ic);
        muy1 = CM(jc, ic);
    } else {
        mux0 = 0.5 * (CM(jc, ic - 1) + CM(jc, ic));
        mux1 = 0.5 * (CM(jc, ic) + CM(jc, ic + 1));
        muy0 = 0.5 * (CM(jc - 1, ic) + CM(jc, ic));
        muy1 = 0.5 * (CM(jc, ic) + CM(jc + 1, ic));
    }

    double sdx0 = diff6_slope_x(phb, msfu, k, jc, ic, ny, nx, variant, slopeopt, dzthr_x, false);
    double sdx1 = diff6_slope_x(phb, msfu, k, jc, ic, ny, nx, variant, slopeopt, dzthr_x, true);
    double sdy0 = diff6_slope_y(phb, msfv, k, jc, ic, ny, nx, variant, slopeopt, dzthr_y, false);
    double sdy1 = diff6_slope_y(phb, msfv, k, jc, ic, ny, nx, variant, slopeopt, dzthr_y, true);

    double map = (variant == 1) ? (double)msfu[(size_t)j * (nx + 1) + i]
               : (variant == 2) ? (double)msfv[(size_t)j * nx + i]
               : (double)msft[(size_t)jc * nx + ic];
    double cm = cot_tend[out_idx] * (double)coef * map;

    wx_p0[out_idx] = diff6_pick(act_x0, lim_x0, (-cm * sdx0 * mux0));
    wx_p1[out_idx] = diff6_pick(act_x1, lim_x1, ( cm * sdx1 * mux1));
    wy_p0[out_idx] = diff6_pick(act_y0, lim_y0, (-cm * sdy0 * muy0));
    wy_p1[out_idx] = diff6_pick(act_y1, lim_y1, ( cm * sdy1 * muy1));

    amux_p0[out_idx] = -cm * sdx0 * dfx0;
    amux_p1[out_idx] =  cm * sdx1 * dfx1;
    amuy_p0[out_idx] = -cm * sdy0 * dfy0;
    amuy_p1[out_idx] =  cm * sdy1 * dfy1;
}

// Stage 2a for diff6 backward: gather into grad_f (0 atomics!)
extern "C" __global__
void diff6_bwd_gather_f(
    const double* __restrict__ wx_p0,
    const double* __restrict__ wx_p1,
    const double* __restrict__ wy_p0,
    const double* __restrict__ wy_p1,
    double* __restrict__ grad_f,
    int nlev, int ny, int nys, int nx, int nxs)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (i0 >= nxs || j0 >= nys || k >= nlev) return;
    // diff6 only reads f at periodic indices [0..ny-1] x [0..nx-1]
    if (i0 >= nx || j0 >= ny) return;

    // Coefficients of FX(m) in dflux_p0 (m=-3..2) and dflux_p1 (m=-2..3)
    const double c_p0[7] = { -1.0,  5.0, -10.0, 10.0, -5.0,  1.0, 0.0 };
    const double c_p1[7] = {  0.0, -1.0,   5.0, -10.0, 10.0, -5.0, 1.0 };

    double acc = 0.0;

    // X contributions: output (k, j, io) with jc == j0 and PERIODIC(ic + m, nx) == i0
    for (int j_pass = 0; j_pass < 2; ++j_pass) {
        int jo = (j_pass == 0) ? j0 : (j0 == 0 && nys > ny ? ny : -1);
        if (jo < 0) continue;
        for (int idx_m = 0; idx_m < 7; ++idx_m) {
            int m = idx_m - 3;
            int ic = PERIODIC(i0 - m, nx);
            for (int i_pass = 0; i_pass < 2; ++i_pass) {
                int io = (i_pass == 0) ? ic : (ic == 0 && nxs > nx ? nx : -1);
                if (io < 0) continue;
                size_t oid = I3S(k, jo, io, nys, nxs);
                acc += c_p0[idx_m] * wx_p0[oid] + c_p1[idx_m] * wx_p1[oid];
            }
        }
    }

    // Y contributions: output (k, jo, i) with ic == i0 and PERIODIC(jc + m, ny) == j0
    for (int i_pass = 0; i_pass < 2; ++i_pass) {
        int io = (i_pass == 0) ? i0 : (i0 == 0 && nxs > nx ? nx : -1);
        if (io < 0) continue;
        for (int idx_m = 0; idx_m < 7; ++idx_m) {
            int m = idx_m - 3;
            int jc = PERIODIC(j0 - m, ny);
            for (int j_pass = 0; j_pass < 2; ++j_pass) {
                int jo = (j_pass == 0) ? jc : (jc == 0 && nys > ny ? ny : -1);
                if (jo < 0) continue;
                size_t oid = I3S(k, jo, io, nys, nxs);
                acc += c_p0[idx_m] * wy_p0[oid] + c_p1[idx_m] * wy_p1[oid];
            }
        }
    }

    grad_f[I3S(k, j0, i0, nys, nxs)] += acc;
}

// Stage 2b for diff6 backward: gather into grad_mut (0 atomics!)
extern "C" __global__
void diff6_bwd_gather_mut(
    const double* __restrict__ amux_p0,
    const double* __restrict__ amux_p1,
    const double* __restrict__ amuy_p0,
    const double* __restrict__ amuy_p1,
    const real* __restrict__ c1,
    double* __restrict__ grad_mut,
    int nlev, int ny, int nys, int nx, int nxs, int variant)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= nx || j0 >= ny) return;

    double acc = 0.0;
    for (int k = 0; k < nlev; ++k) {
        double c1k = (double)c1[k];
        double kacc = 0.0;
        for (int dj = -1; dj <= 1; ++dj) {
            int jc = PERIODIC(j0 + dj, ny);
            for (int j_pass = 0; j_pass < 2; ++j_pass) {
                int jo = (j_pass == 0) ? jc : (jc == 0 && nys > ny ? ny : -1);
                if (jo < 0) continue;
                for (int di = -1; di <= 1; ++di) {
                    int ic = PERIODIC(i0 + di, nx);
                    for (int i_pass = 0; i_pass < 2; ++i_pass) {
                        int io = (i_pass == 0) ? ic : (ic == 0 && nxs > nx ? nx : -1);
                        if (io < 0) continue;
                        size_t oid = I3S(k, jo, io, nys, nxs);
                        // Check weight of (j0, i0) in mux0, mux1, muy0, muy1 at (jc, ic)
                        // Note: jc = j0 + dj (mod ny), so j0 = jc - dj; i0 = ic - di.
                        double w_x0 = 0.0, w_x1 = 0.0, w_y0 = 0.0, w_y1 = 0.0;
                        if (variant == 1) {
                            if (dj == 0 && di == 1) w_x0 = 1.0; // ic-1 == i0
                            if (dj == 0 && di == 0) w_x1 = 1.0; // ic == i0
                            if ((dj == 0 || dj == 1) && (di == 0 || di == 1)) w_y0 = 0.25; // jc-1..jc, ic-1..ic
                            if ((dj == 0 || dj == -1) && (di == 0 || di == 1)) w_y1 = 0.25; // jc..jc+1, ic-1..ic
                        } else if (variant == 2) {
                            if ((dj == 0 || dj == 1) && (di == 0 || di == 1)) w_x0 = 0.25;
                            if ((dj == 0 || dj == 1) && (di == 0 || di == -1)) w_x1 = 0.25;
                            if (dj == 1 && di == 0) w_y0 = 1.0; // jc-1 == j0
                            if (dj == 0 && di == 0) w_y1 = 1.0; // jc == j0
                        } else {
                            if (dj == 0 && (di == 0 || di == 1)) w_x0 = 0.5;
                            if (dj == 0 && (di == 0 || di == -1)) w_x1 = 0.5;
                            if (di == 0 && (dj == 0 || dj == 1)) w_y0 = 0.5;
                            if (di == 0 && (dj == 0 || dj == -1)) w_y1 = 0.5;
                        }
                        if (w_x0 != 0.0) kacc += w_x0 * amux_p0[oid];
                        if (w_x1 != 0.0) kacc += w_x1 * amux_p1[oid];
                        if (w_y0 != 0.0) kacc += w_y0 * amuy_p0[oid];
                        if (w_y1 != 0.0) kacc += w_y1 * amuy_p1[oid];
                    }
                }
            }
        }
        acc += c1k * kacc;
    }
    grad_mut[(size_t)j0 * nx + i0] += acc;
}

// Exact FP64 JVP for diff6 (Gate 2 verification)
extern "C" __global__
void diff6_jvp(
    const real* __restrict__ f,
    const double* __restrict__ df,
    const double* __restrict__ dtend_in,
    const real* __restrict__ mut,
    const double* __restrict__ dmut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    const real* __restrict__ msft,
    double* __restrict__ dtend_out,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nys, int nx, int nxs,
    int variant, int wstag,
    int i_lo, int i_hi, int j_lo, int j_hi,
    double reg_diff6_width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nxs || j >= nys || k >= nlev) return;
    size_t out_idx = I3S(k, j, i, nys, nxs);
    double res = dtend_in[out_idx];

    bool active = !(wstag && (k == 0 || k == nlev - 1))
                  && (i >= i_lo && i <= i_hi && j >= j_lo && j <= j_hi);
    if (!active) {
        dtend_out[out_idx] = res;
        return;
    }

    int ic = PERIODIC(i, nx);
    int jc = PERIODIC(j, ny);
    auto FX  = [&](int m) -> float  { return f[I3S(k, jc, PERIODIC(ic + m, nx), nys, nxs)]; };
    auto DFX = [&](int m) -> double { return df[I3S(k, jc, PERIODIC(ic + m, nx), nys, nxs)]; };
    auto FY  = [&](int m) -> float  { return f[I3S(k, PERIODIC(jc + m, ny), ic, nys, nxs)]; };
    auto DFY = [&](int m) -> double { return df[I3S(k, PERIODIC(jc + m, ny), ic, nys, nxs)]; };
    auto CM  = [&](int jj, int ii) -> double {
        return (double)c1[k] * (double)mut[(size_t)PERIODIC(jj, ny) * nx + PERIODIC(ii, nx)] + (double)c2[k];
    };
    auto DCM = [&](int jj, int ii) -> double {
        return (double)c1[k] * dmut[(size_t)PERIODIC(jj, ny) * nx + PERIODIC(ii, nx)];
    };

    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = !(mono == 2 && dfx0_f * (FX(0) - FX(-1)) <= 0.0f);
    bool act_x1 = !(mono == 2 && dfx1_f * (FX(1) - FX(0))  <= 0.0f);
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0  = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0) - (double)FX(-1)) - 5.0*((double)FX(1) - (double)FX(-2)) + ((double)FX(2) - (double)FX(-3))));
    double ddfx0 = diff6_pick(act_x0, lim_x0, (10.0*(DFX(0) - DFX(-1)) - 5.0*(DFX(1) - DFX(-2)) + (DFX(2) - DFX(-3))));
    double dfx1  = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1) - (double)FX(0))  - 5.0*((double)FX(2) - (double)FX(-1)) + ((double)FX(3) - (double)FX(-2))));
    double ddfx1 = diff6_pick(act_x1, lim_x1, (10.0*(DFX(1) - DFX(0))  - 5.0*(DFX(2) - DFX(-1)) + (DFX(3) - DFX(-2))));

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = !(mono == 2 && dfy0_f * (FY(0) - FY(-1)) <= 0.0f);
    bool act_y1 = !(mono == 2 && dfy1_f * (FY(1) - FY(0))  <= 0.0f);
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0  = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0) - (double)FY(-1)) - 5.0*((double)FY(1) - (double)FY(-2)) + ((double)FY(2) - (double)FY(-3))));
    double ddfy0 = diff6_pick(act_y0, lim_y0, (10.0*(DFY(0) - DFY(-1)) - 5.0*(DFY(1) - DFY(-2)) + (DFY(2) - DFY(-3))));
    double dfy1  = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1) - (double)FY(0))  - 5.0*((double)FY(2) - (double)FY(-1)) + ((double)FY(3) - (double)FY(-2))));
    double ddfy1 = diff6_pick(act_y1, lim_y1, (10.0*(DFY(1) - DFY(0))  - 5.0*(DFY(2) - DFY(-1)) + (DFY(3) - DFY(-2))));

    double mux0, mux1, muy0, muy1, dmux0, dmux1, dmuy0, dmuy1;
    if (variant == 1) {
        mux0 = CM(jc, ic-1); dmux0 = DCM(jc, ic-1);
        mux1 = CM(jc, ic);   dmux1 = DCM(jc, ic);
        muy0 = 0.25*(CM(jc-1,ic-1)+CM(jc-1,ic)+CM(jc,ic-1)+CM(jc,ic));
        dmuy0 = 0.25*(DCM(jc-1,ic-1)+DCM(jc-1,ic)+DCM(jc,ic-1)+DCM(jc,ic));
        muy1 = 0.25*(CM(jc,ic-1)+CM(jc,ic)+CM(jc+1,ic-1)+CM(jc+1,ic));
        dmuy1 = 0.25*(DCM(jc,ic-1)+DCM(jc,ic)+DCM(jc+1,ic-1)+DCM(jc+1,ic));
    } else if (variant == 2) {
        mux0 = 0.25*(CM(jc-1,ic-1)+CM(jc-1,ic)+CM(jc,ic-1)+CM(jc,ic));
        dmux0 = 0.25*(DCM(jc-1,ic-1)+DCM(jc-1,ic)+DCM(jc,ic-1)+DCM(jc,ic));
        mux1 = 0.25*(CM(jc-1,ic)+CM(jc-1,ic+1)+CM(jc,ic)+CM(jc,ic+1));
        dmux1 = 0.25*(DCM(jc-1,ic)+DCM(jc-1,ic+1)+DCM(jc,ic)+DCM(jc,ic+1));
        muy0 = CM(jc-1, ic); dmuy0 = DCM(jc-1, ic);
        muy1 = CM(jc, ic);   dmuy1 = DCM(jc, ic);
    } else {
        mux0 = 0.5*(CM(jc,ic-1)+CM(jc,ic)); dmux0 = 0.5*(DCM(jc,ic-1)+DCM(jc,ic));
        mux1 = 0.5*(CM(jc,ic)+CM(jc,ic+1)); dmux1 = 0.5*(DCM(jc,ic)+DCM(jc,ic+1));
        muy0 = 0.5*(CM(jc-1,ic)+CM(jc,ic)); dmuy0 = 0.5*(DCM(jc-1,ic)+DCM(jc,ic));
        muy1 = 0.5*(CM(jc,ic)+CM(jc+1,ic)); dmuy1 = 0.5*(DCM(jc,ic)+DCM(jc+1,ic));
    }

    double sdx0 = diff6_slope_x(phb, msfu, k, jc, ic, ny, nx, variant, slopeopt, dzthr_x, false);
    double sdx1 = diff6_slope_x(phb, msfu, k, jc, ic, ny, nx, variant, slopeopt, dzthr_x, true);
    double sdy0 = diff6_slope_y(phb, msfv, k, jc, ic, ny, nx, variant, slopeopt, dzthr_y, false);
    double sdy1 = diff6_slope_y(phb, msfv, k, jc, ic, ny, nx, variant, slopeopt, dzthr_y, true);

    double map = (variant == 1) ? (double)msfu[(size_t)j * (nx + 1) + i]
               : (variant == 2) ? (double)msfv[(size_t)j * nx + i]
               : (double)msft[(size_t)jc * nx + ic];
    double dt_x = (double)coef * map * (sdx1*(dmux1*dfx1 + mux1*ddfx1) - sdx0*(dmux0*dfx0 + mux0*ddfx0));
    double dt_y = (double)coef * map * (sdy1*(dmuy1*dfy1 + muy1*ddfy1) - sdy0*(dmuy0*dfy0 + muy0*ddfy0));
    dtend_out[out_idx] = res + dt_x + dt_y;
}

// ============================================================================
// PART 2: diff6_seam_u & diff6_seam_v
// ============================================================================

extern "C" __global__
void diff6_seam_u_bwd_stage1(
    const real* __restrict__ f,
    const real* __restrict__ mut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    const double* __restrict__ cot_tend,
    double* __restrict__ wx_p0,
    double* __restrict__ wx_p1,
    double* __restrict__ wy_p0,
    double* __restrict__ wy_p1,
    double* __restrict__ amux_p0,
    double* __restrict__ amux_p1,
    double* __restrict__ amuy_p0,
    double* __restrict__ amuy_p1,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nx,
    int h0, int h1, int bndc,
    double reg_diff6_width)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    int nh = h1 - h0 + 1;
    int j = h0 + t;
    if (j > h1 || k >= nlev) return;
    const int i = nx - 3;
    const int nxs = nx + 1;
    size_t sid = (size_t)k * nh + t;

    auto JR = [&](int m) -> int { return bndc ? (j + m) : PERIODIC(j + m, ny); };
    auto FX = [&](int m) -> float { return f[I3S(k, j, i + m, ny, nxs)]; };
    auto FY = [&](int m) -> float { return f[I3S(k, JR(m), i, ny, nxs)]; };
    auto CM = [&](int jj, int ii) -> double {
        return (double)c1[k] * (double)mut[(size_t)jj * nx + ii] + (double)c2[k];
    };
    auto PHB = [&](int jj, int ii) -> float { return phb[I3(k, jj, ii, ny, nx)]; };
    auto MSFX = [&](int jj, int ii) -> float { return msfu[(size_t)jj * (nx + 1) + ii]; };
    auto MSFY = [&](int jj, int ii) -> float { return msfv[(size_t)(bndc ? jj : PERIODIC(jj, ny)) * nx + ii]; };

    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = !(mono == 2 && dfx0_f * (FX(0) - FX(-1)) <= 0.0f);
    bool act_x1 = !(mono == 2 && dfx1_f * (FX(1) - FX(0))  <= 0.0f);
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0 = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0) - (double)FX(-1)) - 5.0*((double)FX(1) - (double)FX(-2)) + ((double)FX(2) - (double)FX(-3))));
    double dfx1 = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1) - (double)FX(0))  - 5.0*((double)FX(2) - (double)FX(-1)) + ((double)FX(3) - (double)FX(-2))));

    double sdx0 = 1.0, sdx1 = 1.0;
    if (slopeopt >= 1) {
        float a0 = fabsf(PHB(j, i) - PHB(j, i - 1)) * MSFX(j, i);
        float a1 = fabsf(PHB(j, i + 1) - PHB(j, i)) * MSFX(j, i + 1);
        float dz0 = fmaxf(a0, fabsf(PHB(j, i - 1) - PHB(j, i - 2)) * MSFX(j, i - 1));
        float dz1 = fmaxf(a1, a0);
        sdx0 = (double)fmaxf(1.0f - __fdiv_rn(dz0, dzthr_x), 0.0f);
        sdx1 = (double)fmaxf(1.0f - __fdiv_rn(dz1, dzthr_x), 0.0f);
    }

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = !(mono == 2 && dfy0_f * (FY(0) - FY(-1)) <= 0.0f);
    bool act_y1 = !(mono == 2 && dfy1_f * (FY(1) - FY(0))  <= 0.0f);
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0 = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0) - (double)FY(-1)) - 5.0*((double)FY(1) - (double)FY(-2)) + ((double)FY(2) - (double)FY(-3))));
    double dfy1 = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1) - (double)FY(0))  - 5.0*((double)FY(2) - (double)FY(-1)) + ((double)FY(3) - (double)FY(-2))));

    double sdy0 = 1.0, sdy1 = 1.0;
    if (slopeopt >= 1) {
        float b0 = fabsf(PHB(JR(0), i) - PHB(JR(-1), i)) * MSFY(JR(0), i);
        float b1 = fabsf(PHB(JR(1), i) - PHB(JR(0), i)) * MSFY(JR(1), i);
        float dz0 = fmaxf(b0, fabsf(PHB(JR(0), i - 1) - PHB(JR(-1), i - 1)) * MSFY(JR(0), i - 1));
        float dz1 = fmaxf(b1, fabsf(PHB(JR(1), i - 1) - PHB(JR(0), i - 1)) * MSFY(JR(1), i - 1));
        sdy0 = (double)fmaxf(1.0f - __fdiv_rn(dz0, dzthr_y), 0.0f);
        sdy1 = (double)fmaxf(1.0f - __fdiv_rn(dz1, dzthr_y), 0.0f);
    }

    double mux0 = CM(j, i - 1), mux1 = CM(j, i);
    double muy0 = 0.25 * (CM(JR(-1), i - 1) + CM(JR(-1), i) + CM(JR(0), i - 1) + CM(JR(0), i));
    double muy1 = 0.25 * (CM(JR(0), i - 1) + CM(JR(0), i) + CM(JR(1), i - 1) + CM(JR(1), i));

    double cm = cot_tend[I3S(k, j, i, ny, nxs)] * (double)coef * (double)MSFX(j, i);
    wx_p0[sid] = diff6_pick(act_x0, lim_x0, (-cm * sdx0 * mux0));
    wx_p1[sid] = diff6_pick(act_x1, lim_x1, ( cm * sdx1 * mux1));
    wy_p0[sid] = diff6_pick(act_y0, lim_y0, (-cm * sdy0 * muy0));
    wy_p1[sid] = diff6_pick(act_y1, lim_y1, ( cm * sdy1 * muy1));
    amux_p0[sid] = -cm * sdx0 * dfx0;
    amux_p1[sid] =  cm * sdx1 * dfx1;
    amuy_p0[sid] = -cm * sdy0 * dfy0;
    amuy_p1[sid] =  cm * sdy1 * dfy1;
}

extern "C" __global__
void diff6_seam_u_bwd_gather_f(
    const double* __restrict__ wx_p0,
    const double* __restrict__ wx_p1,
    const double* __restrict__ wy_p0,
    const double* __restrict__ wy_p1,
    double* __restrict__ grad_f,
    int nlev, int ny, int nx, int h0, int h1, int bndc)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    const int nxs = nx + 1;
    if (i0 >= nxs || j0 >= ny || k >= nlev) return;
    const int is = nx - 3;
    const int nh = h1 - h0 + 1;
    const double c_p0[7] = { -1.0,  5.0, -10.0, 10.0, -5.0,  1.0, 0.0 };
    const double c_p1[7] = {  0.0, -1.0,   5.0, -10.0, 10.0, -5.0, 1.0 };

    double acc = 0.0;
    // X-stencil: j == j0 in [h0..h1], m = i0 - is in [-3..3]
    if (j0 >= h0 && j0 <= h1) {
        int m = i0 - is;
        if (m >= -3 && m <= 3) {
            size_t sid = (size_t)k * nh + (j0 - h0);
            acc += c_p0[m + 3] * wx_p0[sid] + c_p1[m + 3] * wx_p1[sid];
        }
    }
    // Y-stencil: i0 == is, JR(m) == j0
    if (i0 == is) {
        for (int idx_m = 0; idx_m < 7; ++idx_m) {
            int m = idx_m - 3;
            int jo = bndc ? (j0 - m) : PERIODIC(j0 - m, ny);
            if (jo >= h0 && jo <= h1) {
                size_t sid = (size_t)k * nh + (jo - h0);
                acc += c_p0[idx_m] * wy_p0[sid] + c_p1[idx_m] * wy_p1[sid];
            }
        }
    }
    if (acc != 0.0) grad_f[I3S(k, j0, i0, ny, nxs)] += acc;
}

extern "C" __global__
void diff6_seam_u_bwd_gather_mut(
    const double* __restrict__ amux_p0,
    const double* __restrict__ amux_p1,
    const double* __restrict__ amuy_p0,
    const double* __restrict__ amuy_p1,
    const real* __restrict__ c1,
    double* __restrict__ grad_mut,
    int nlev, int ny, int nx, int h0, int h1, int bndc)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= nx || j0 >= ny) return;
    const int is = nx - 3;
    if (i0 != is - 1 && i0 != is) return;
    const int nh = h1 - h0 + 1;

    double acc = 0.0;
    for (int k = 0; k < nlev; ++k) {
        double c1k = (double)c1[k];
        double kacc = 0.0;
        // X terms: j == j0 in [h0..h1]
        if (j0 >= h0 && j0 <= h1) {
            size_t sid = (size_t)k * nh + (j0 - h0);
            if (i0 == is - 1) kacc += amux_p0[sid];
            if (i0 == is)     kacc += amux_p1[sid];
        }
        // Y terms: check jo in [j0-1, j0, j0+1] (wrapped if !bndc)
        for (int dm = -1; dm <= 1; ++dm) {
            int jo = bndc ? (j0 - dm) : PERIODIC(j0 - dm, ny);
            if (jo < h0 || jo > h1) continue;
            size_t sid = (size_t)k * nh + (jo - h0);
            // muy0 reads JR(-1), JR(0) -> dm in {-1, 0}
            // muy1 reads JR(0), JR(+1) -> dm in {0, +1}
            if (dm == -1 || dm == 0) kacc += 0.25 * amuy_p0[sid];
            if (dm == 0  || dm == 1) kacc += 0.25 * amuy_p1[sid];
        }
        acc += c1k * kacc;
    }
    grad_mut[(size_t)j0 * nx + i0] += acc;
}

extern "C" __global__
void diff6_seam_u_jvp(
    const real* __restrict__ f,
    const double* __restrict__ df,
    const double* __restrict__ dtend_in,
    const real* __restrict__ mut,
    const double* __restrict__ dmut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    double* __restrict__ dtend_out,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nx,
    int h0, int h1, int bndc,
    double reg_diff6_width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    const int nxs = nx + 1;
    if (i >= nxs || j >= ny || k >= nlev) return;
    size_t oid = I3S(k, j, i, ny, nxs);
    double res = dtend_in[oid];
    if (i != nx - 3 || j < h0 || j > h1) {
        dtend_out[oid] = res;
        return;
    }
    auto JR  = [&](int m) -> int    { return bndc ? (j + m) : PERIODIC(j + m, ny); };
    auto FX  = [&](int m) -> float  { return f[I3S(k, j, i + m, ny, nxs)]; };
    auto DFX = [&](int m) -> double { return df[I3S(k, j, i + m, ny, nxs)]; };
    auto FY  = [&](int m) -> float  { return f[I3S(k, JR(m), i, ny, nxs)]; };
    auto DFY = [&](int m) -> double { return df[I3S(k, JR(m), i, ny, nxs)]; };
    auto CM  = [&](int jj, int ii) -> double { return (double)c1[k]*(double)mut[(size_t)jj*nx+ii] + (double)c2[k]; };
    auto DCM = [&](int jj, int ii) -> double { return (double)c1[k]*dmut[(size_t)jj*nx+ii]; };
    auto PHB = [&](int jj, int ii) -> float  { return phb[I3(k, jj, ii, ny, nx)]; };
    auto MSFX = [&](int jj, int ii) -> float { return msfu[(size_t)jj*(nx+1)+ii]; };
    auto MSFY = [&](int jj, int ii) -> float { return msfv[(size_t)(bndc ? jj : PERIODIC(jj, ny))*nx+ii]; };

    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = !(mono == 2 && dfx0_f * (FX(0) - FX(-1)) <= 0.0f);
    bool act_x1 = !(mono == 2 && dfx1_f * (FX(1) - FX(0))  <= 0.0f);
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0  = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0)-(double)FX(-1)) - 5.0*((double)FX(1)-(double)FX(-2)) + ((double)FX(2)-(double)FX(-3))));
    double ddfx0 = diff6_pick(act_x0, lim_x0, (10.0*(DFX(0)-DFX(-1)) - 5.0*(DFX(1)-DFX(-2)) + (DFX(2)-DFX(-3))));
    double dfx1  = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1)-(double)FX(0))  - 5.0*((double)FX(2)-(double)FX(-1)) + ((double)FX(3)-(double)FX(-2))));
    double ddfx1 = diff6_pick(act_x1, lim_x1, (10.0*(DFX(1)-DFX(0))  - 5.0*(DFX(2)-DFX(-1)) + (DFX(3)-DFX(-2))));

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = !(mono == 2 && dfy0_f * (FY(0) - FY(-1)) <= 0.0f);
    bool act_y1 = !(mono == 2 && dfy1_f * (FY(1) - FY(0))  <= 0.0f);
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0  = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0)-(double)FY(-1)) - 5.0*((double)FY(1)-(double)FY(-2)) + ((double)FY(2)-(double)FY(-3))));
    double ddfy0 = diff6_pick(act_y0, lim_y0, (10.0*(DFY(0)-DFY(-1)) - 5.0*(DFY(1)-DFY(-2)) + (DFY(2)-DFY(-3))));
    double dfy1  = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1)-(double)FY(0))  - 5.0*((double)FY(2)-(double)FY(-1)) + ((double)FY(3)-(double)FY(-2))));
    double ddfy1 = diff6_pick(act_y1, lim_y1, (10.0*(DFY(1)-DFY(0))  - 5.0*(DFY(2)-DFY(-1)) + (DFY(3)-DFY(-2))));

    double sdx0 = 1.0, sdx1 = 1.0, sdy0 = 1.0, sdy1 = 1.0;
    if (slopeopt >= 1) {
        float a0 = fabsf(PHB(j,i)-PHB(j,i-1))*MSFX(j,i);
        float a1 = fabsf(PHB(j,i+1)-PHB(j,i))*MSFX(j,i+1);
        sdx0 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(a0, fabsf(PHB(j,i-1)-PHB(j,i-2))*MSFX(j,i-1)), dzthr_x), 0.0f);
        sdx1 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(a1, a0), dzthr_x), 0.0f);
        float b0 = fabsf(PHB(JR(0),i)-PHB(JR(-1),i))*MSFY(JR(0),i);
        float b1 = fabsf(PHB(JR(1),i)-PHB(JR(0),i))*MSFY(JR(1),i);
        sdy0 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(b0, fabsf(PHB(JR(0),i-1)-PHB(JR(-1),i-1))*MSFY(JR(0),i-1)), dzthr_y), 0.0f);
        sdy1 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(b1, fabsf(PHB(JR(1),i-1)-PHB(JR(0),i-1))*MSFY(JR(1),i-1)), dzthr_y), 0.0f);
    }

    double mux0 = CM(j,i-1), dmux0 = DCM(j,i-1), mux1 = CM(j,i), dmux1 = DCM(j,i);
    double muy0  = 0.25*(CM(JR(-1),i-1)+CM(JR(-1),i)+CM(JR(0),i-1)+CM(JR(0),i));
    double dmuy0 = 0.25*(DCM(JR(-1),i-1)+DCM(JR(-1),i)+DCM(JR(0),i-1)+DCM(JR(0),i));
    double muy1  = 0.25*(CM(JR(0),i-1)+CM(JR(0),i)+CM(JR(1),i-1)+CM(JR(1),i));
    double dmuy1 = 0.25*(DCM(JR(0),i-1)+DCM(JR(0),i)+DCM(JR(1),i-1)+DCM(JR(1),i));
    double mc = (double)coef * (double)MSFX(j, i);
    dtend_out[oid] = res + mc*(sdx1*(dmux1*dfx1+mux1*ddfx1) - sdx0*(dmux0*dfx0+mux0*ddfx0))
                         + mc*(sdy1*(dmuy1*dfy1+muy1*ddfy1) - sdy0*(dmuy0*dfy0+muy0*ddfy0));
}

// --- diff6_seam_v ---
extern "C" __global__
void diff6_seam_v_bwd_stage1(
    const real* __restrict__ f,
    const real* __restrict__ mut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    const double* __restrict__ cot_tend,
    double* __restrict__ wx_p0,
    double* __restrict__ wx_p1,
    double* __restrict__ wy_p0,
    double* __restrict__ wy_p1,
    double* __restrict__ amux_p0,
    double* __restrict__ amux_p1,
    double* __restrict__ amuy_p0,
    double* __restrict__ amuy_p1,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nx,
    int h0, int h1, int bndc,
    double reg_diff6_width)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    int nh = h1 - h0 + 1;
    int i = h0 + t;
    if (i > h1 || k >= nlev) return;
    const int j = ny - 3;
    const int nys = ny + 1;
    size_t sid = (size_t)k * nh + t;

    auto IC = [&](int m) -> int { return bndc ? (i + m) : PERIODIC(i + m, nx); };
    auto FX = [&](int m) -> float { return f[I3S(k, j, IC(m), nys, nx)]; };
    auto FY = [&](int m) -> float { return f[I3S(k, j + m, i, nys, nx)]; };
    auto CM = [&](int jj, int ii) -> double {
        return (double)c1[k] * (double)mut[(size_t)jj * nx + ii] + (double)c2[k];
    };
    auto PHB = [&](int jj, int ii) -> float { return phb[I3(k, jj, ii, ny, nx)]; };
    auto MSFX = [&](int jj, int ii) -> float { return msfu[(size_t)jj * (nx + 1) + (bndc ? ii : PERIODIC(ii, nx))]; };
    auto MSFY = [&](int jj, int ii) -> float { return msfv[(size_t)jj * nx + ii]; };

    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = !(mono == 2 && dfx0_f * (FX(0) - FX(-1)) <= 0.0f);
    bool act_x1 = !(mono == 2 && dfx1_f * (FX(1) - FX(0))  <= 0.0f);
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0 = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0) - (double)FX(-1)) - 5.0*((double)FX(1) - (double)FX(-2)) + ((double)FX(2) - (double)FX(-3))));
    double dfx1 = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1) - (double)FX(0))  - 5.0*((double)FX(2) - (double)FX(-1)) + ((double)FX(3) - (double)FX(-2))));

    double sdx0 = 1.0, sdx1 = 1.0;
    if (slopeopt >= 1) {
        float a0 = fabsf(PHB(j, IC(0)) - PHB(j, IC(-1))) * MSFX(j, IC(0));
        float a1 = fabsf(PHB(j, IC(1)) - PHB(j, IC(0))) * MSFX(j, IC(1));
        float dz0 = fmaxf(a0, fabsf(PHB(j - 1, IC(0)) - PHB(j - 1, IC(-1))) * MSFX(j - 1, IC(0)));
        float dz1 = fmaxf(a1, fabsf(PHB(j - 1, IC(1)) - PHB(j - 1, IC(0))) * MSFX(j - 1, IC(1)));
        sdx0 = (double)fmaxf(1.0f - __fdiv_rn(dz0, dzthr_x), 0.0f);
        sdx1 = (double)fmaxf(1.0f - __fdiv_rn(dz1, dzthr_x), 0.0f);
    }

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = !(mono == 2 && dfy0_f * (FY(0) - FY(-1)) <= 0.0f);
    bool act_y1 = !(mono == 2 && dfy1_f * (FY(1) - FY(0))  <= 0.0f);
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0 = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0) - (double)FY(-1)) - 5.0*((double)FY(1) - (double)FY(-2)) + ((double)FY(2) - (double)FY(-3))));
    double dfy1 = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1) - (double)FY(0))  - 5.0*((double)FY(2) - (double)FY(-1)) + ((double)FY(3) - (double)FY(-2))));

    double sdy0 = 1.0, sdy1 = 1.0;
    if (slopeopt >= 1) {
        float b0 = fabsf(PHB(j, i) - PHB(j - 1, i)) * MSFY(j, i);
        float b1 = fabsf(PHB(j + 1, i) - PHB(j, i)) * MSFY(j + 1, i);
        float dz0 = fmaxf(b0, fabsf(PHB(j - 1, i) - PHB(j - 2, i)) * MSFY(j - 1, i));
        float dz1 = fmaxf(b1, b0);
        sdy0 = (double)fmaxf(1.0f - __fdiv_rn(dz0, dzthr_y), 0.0f);
        sdy1 = (double)fmaxf(1.0f - __fdiv_rn(dz1, dzthr_y), 0.0f);
    }

    double mux0 = 0.25 * (CM(j - 1, IC(-1)) + CM(j - 1, IC(0)) + CM(j, IC(-1)) + CM(j, IC(0)));
    double mux1 = 0.25 * (CM(j - 1, IC(0)) + CM(j - 1, IC(1)) + CM(j, IC(0)) + CM(j, IC(1)));
    double muy0 = CM(j - 1, i), muy1 = CM(j, i);

    double cm = cot_tend[I3S(k, j, i, nys, nx)] * (double)coef * (double)MSFY(j, i);
    wx_p0[sid] = diff6_pick(act_x0, lim_x0, (-cm * sdx0 * mux0));
    wx_p1[sid] = diff6_pick(act_x1, lim_x1, ( cm * sdx1 * mux1));
    wy_p0[sid] = diff6_pick(act_y0, lim_y0, (-cm * sdy0 * muy0));
    wy_p1[sid] = diff6_pick(act_y1, lim_y1, ( cm * sdy1 * muy1));
    amux_p0[sid] = -cm * sdx0 * dfx0;
    amux_p1[sid] =  cm * sdx1 * dfx1;
    amuy_p0[sid] = -cm * sdy0 * dfy0;
    amuy_p1[sid] =  cm * sdy1 * dfy1;
}

extern "C" __global__
void diff6_seam_v_bwd_gather_f(
    const double* __restrict__ wx_p0,
    const double* __restrict__ wx_p1,
    const double* __restrict__ wy_p0,
    const double* __restrict__ wy_p1,
    double* __restrict__ grad_f,
    int nlev, int ny, int nx, int h0, int h1, int bndc)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    const int nys = ny + 1;
    if (i0 >= nx || j0 >= nys || k >= nlev) return;
    const int js = ny - 3;
    const int nh = h1 - h0 + 1;
    const double c_p0[7] = { -1.0,  5.0, -10.0, 10.0, -5.0,  1.0, 0.0 };
    const double c_p1[7] = {  0.0, -1.0,   5.0, -10.0, 10.0, -5.0, 1.0 };

    double acc = 0.0;
    // Y-stencil: i == i0 in [h0..h1], m = j0 - js in [-3..3]
    if (i0 >= h0 && i0 <= h1) {
        int m = j0 - js;
        if (m >= -3 && m <= 3) {
            size_t sid = (size_t)k * nh + (i0 - h0);
            acc += c_p0[m + 3] * wy_p0[sid] + c_p1[m + 3] * wy_p1[sid];
        }
    }
    // X-stencil: j0 == js, IC(m) == i0
    if (j0 == js) {
        for (int idx_m = 0; idx_m < 7; ++idx_m) {
            int m = idx_m - 3;
            int io = bndc ? (i0 - m) : PERIODIC(i0 - m, nx);
            if (io >= h0 && io <= h1) {
                size_t sid = (size_t)k * nh + (io - h0);
                acc += c_p0[idx_m] * wx_p0[sid] + c_p1[idx_m] * wx_p1[sid];
            }
        }
    }
    if (acc != 0.0) grad_f[I3S(k, j0, i0, nys, nx)] += acc;
}

extern "C" __global__
void diff6_seam_v_bwd_gather_mut(
    const double* __restrict__ amux_p0,
    const double* __restrict__ amux_p1,
    const double* __restrict__ amuy_p0,
    const double* __restrict__ amuy_p1,
    const real* __restrict__ c1,
    double* __restrict__ grad_mut,
    int nlev, int ny, int nx, int h0, int h1, int bndc)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= nx || j0 >= ny) return;
    const int js = ny - 3;
    if (j0 != js - 1 && j0 != js) return;
    const int nh = h1 - h0 + 1;

    double acc = 0.0;
    for (int k = 0; k < nlev; ++k) {
        double c1k = (double)c1[k];
        double kacc = 0.0;
        if (i0 >= h0 && i0 <= h1) {
            size_t sid = (size_t)k * nh + (i0 - h0);
            if (j0 == js - 1) kacc += amuy_p0[sid];
            if (j0 == js)     kacc += amuy_p1[sid];
        }
        for (int dm = -1; dm <= 1; ++dm) {
            int io = bndc ? (i0 - dm) : PERIODIC(i0 - dm, nx);
            if (io < h0 || io > h1) continue;
            size_t sid = (size_t)k * nh + (io - h0);
            if (dm == -1 || dm == 0) kacc += 0.25 * amux_p0[sid];
            if (dm == 0  || dm == 1) kacc += 0.25 * amux_p1[sid];
        }
        acc += c1k * kacc;
    }
    grad_mut[(size_t)j0 * nx + i0] += acc;
}

extern "C" __global__
void diff6_seam_v_jvp(
    const real* __restrict__ f,
    const double* __restrict__ df,
    const double* __restrict__ dtend_in,
    const real* __restrict__ mut,
    const double* __restrict__ dmut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    double* __restrict__ dtend_out,
    real coef, int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nx,
    int h0, int h1, int bndc,
    double reg_diff6_width)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    const int nys = ny + 1;
    if (i >= nx || j >= nys || k >= nlev) return;
    size_t oid = I3S(k, j, i, nys, nx);
    double res = dtend_in[oid];
    if (j != ny - 3 || i < h0 || i > h1) {
        dtend_out[oid] = res;
        return;
    }
    auto IC  = [&](int m) -> int    { return bndc ? (i + m) : PERIODIC(i + m, nx); };
    auto FX  = [&](int m) -> float  { return f[I3S(k, j, IC(m), nys, nx)]; };
    auto DFX = [&](int m) -> double { return df[I3S(k, j, IC(m), nys, nx)]; };
    auto FY  = [&](int m) -> float  { return f[I3S(k, j + m, i, nys, nx)]; };
    auto DFY = [&](int m) -> double { return df[I3S(k, j + m, i, nys, nx)]; };
    auto CM  = [&](int jj, int ii) -> double { return (double)c1[k]*(double)mut[(size_t)jj*nx+ii] + (double)c2[k]; };
    auto DCM = [&](int jj, int ii) -> double { return (double)c1[k]*dmut[(size_t)jj*nx+ii]; };
    auto PHB = [&](int jj, int ii) -> float  { return phb[I3(k, jj, ii, ny, nx)]; };
    auto MSFX = [&](int jj, int ii) -> float { return msfu[(size_t)jj*(nx+1)+(bndc ? ii : PERIODIC(ii, nx))]; };
    auto MSFY = [&](int jj, int ii) -> float { return msfv[(size_t)jj*nx+ii]; };

    float dfx0_f = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dfx1_f = __fmul_rn(10.0f, (FX(1) - FX(0)))  - __fmul_rn(5.0f, (FX(2) - FX(-1))) + (FX(3) - FX(-2));
    bool act_x0 = !(mono == 2 && dfx0_f * (FX(0) - FX(-1)) <= 0.0f);
    bool act_x1 = !(mono == 2 && dfx1_f * (FX(1) - FX(0))  <= 0.0f);
    double lim_x0 = act_x0 ? 1.0 : diff6_reg_weight(dfx0_f, FX(0) - FX(-1), reg_diff6_width);
    double lim_x1 = act_x1 ? 1.0 : diff6_reg_weight(dfx1_f, FX(1) - FX(0), reg_diff6_width);
    double dfx0  = diff6_pick(act_x0, lim_x0, (10.0*((double)FX(0)-(double)FX(-1)) - 5.0*((double)FX(1)-(double)FX(-2)) + ((double)FX(2)-(double)FX(-3))));
    double ddfx0 = diff6_pick(act_x0, lim_x0, (10.0*(DFX(0)-DFX(-1)) - 5.0*(DFX(1)-DFX(-2)) + (DFX(2)-DFX(-3))));
    double dfx1  = diff6_pick(act_x1, lim_x1, (10.0*((double)FX(1)-(double)FX(0))  - 5.0*((double)FX(2)-(double)FX(-1)) + ((double)FX(3)-(double)FX(-2))));
    double ddfx1 = diff6_pick(act_x1, lim_x1, (10.0*(DFX(1)-DFX(0))  - 5.0*(DFX(2)-DFX(-1)) + (DFX(3)-DFX(-2))));

    float dfy0_f = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    float dfy1_f = __fmul_rn(10.0f, (FY(1) - FY(0)))  - __fmul_rn(5.0f, (FY(2) - FY(-1))) + (FY(3) - FY(-2));
    bool act_y0 = !(mono == 2 && dfy0_f * (FY(0) - FY(-1)) <= 0.0f);
    bool act_y1 = !(mono == 2 && dfy1_f * (FY(1) - FY(0))  <= 0.0f);
    double lim_y0 = act_y0 ? 1.0 : diff6_reg_weight(dfy0_f, FY(0) - FY(-1), reg_diff6_width);
    double lim_y1 = act_y1 ? 1.0 : diff6_reg_weight(dfy1_f, FY(1) - FY(0), reg_diff6_width);
    double dfy0  = diff6_pick(act_y0, lim_y0, (10.0*((double)FY(0)-(double)FY(-1)) - 5.0*((double)FY(1)-(double)FY(-2)) + ((double)FY(2)-(double)FY(-3))));
    double ddfy0 = diff6_pick(act_y0, lim_y0, (10.0*(DFY(0)-DFY(-1)) - 5.0*(DFY(1)-DFY(-2)) + (DFY(2)-DFY(-3))));
    double dfy1  = diff6_pick(act_y1, lim_y1, (10.0*((double)FY(1)-(double)FY(0))  - 5.0*((double)FY(2)-(double)FY(-1)) + ((double)FY(3)-(double)FY(-2))));
    double ddfy1 = diff6_pick(act_y1, lim_y1, (10.0*(DFY(1)-DFY(0))  - 5.0*(DFY(2)-DFY(-1)) + (DFY(3)-DFY(-2))));

    double sdx0 = 1.0, sdx1 = 1.0, sdy0 = 1.0, sdy1 = 1.0;
    if (slopeopt >= 1) {
        float a0 = fabsf(PHB(j,IC(0))-PHB(j,IC(-1)))*MSFX(j,IC(0));
        float a1 = fabsf(PHB(j,IC(1))-PHB(j,IC(0)))*MSFX(j,IC(1));
        sdx0 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(a0, fabsf(PHB(j-1,IC(0))-PHB(j-1,IC(-1)))*MSFX(j-1,IC(0))), dzthr_x), 0.0f);
        sdx1 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(a1, fabsf(PHB(j-1,IC(1))-PHB(j-1,IC(0)))*MSFX(j-1,IC(1))), dzthr_x), 0.0f);
        float b0 = fabsf(PHB(j,i)-PHB(j-1,i))*MSFY(j,i);
        float b1 = fabsf(PHB(j+1,i)-PHB(j,i))*MSFY(j+1,i);
        sdy0 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(b0, fabsf(PHB(j-1,i)-PHB(j-2,i))*MSFY(j-1,i)), dzthr_y), 0.0f);
        sdy1 = (double)fmaxf(1.0f - __fdiv_rn(fmaxf(b1, b0), dzthr_y), 0.0f);
    }

    double mux0  = 0.25*(CM(j-1,IC(-1))+CM(j-1,IC(0))+CM(j,IC(-1))+CM(j,IC(0)));
    double dmux0 = 0.25*(DCM(j-1,IC(-1))+DCM(j-1,IC(0))+DCM(j,IC(-1))+DCM(j,IC(0)));
    double mux1  = 0.25*(CM(j-1,IC(0))+CM(j-1,IC(1))+CM(j,IC(0))+CM(j,IC(1)));
    double dmux1 = 0.25*(DCM(j-1,IC(0))+DCM(j-1,IC(1))+DCM(j,IC(0))+DCM(j,IC(1)));
    double muy0 = CM(j-1,i), dmuy0 = DCM(j-1,i), muy1 = CM(j,i), dmuy1 = DCM(j,i);
    double mc = (double)coef * (double)MSFY(j, i);
    dtend_out[oid] = res + mc*(sdx1*(dmux1*dfx1+mux1*ddfx1) - sdx0*(dmux0*dfx0+mux0*ddfx0))
                         + mc*(sdy1*(dmuy1*dfy1+muy1*ddfy1) - sdy0*(dmuy0*dfy0+muy0*ddfy0));
}

// ============================================================================
// PART 3: lbc_state (install_mu_boundary, finalize_state_field,
//                    state_specified_relaxation)
// ============================================================================

enum LbcFieldKind {
    LBC_U = 0, LBC_V = 1, LBC_THETA = 2,
    LBC_PHI = 3, LBC_MU = 4, LBC_QV = 5,
    LBC_W = 6, LBC_SCALAR = 7
};

__device__ __forceinline__ int min4_i(int a, int b, int c, int d) {
    return min(min(a, b), min(c, d));
}
__device__ __forceinline__ int frame_rows_d(int d, int ny) { return (ny - 1 - d > d) ? 2 : 1; }
__device__ __forceinline__ int frame_cols_d(int d, int nx) { return (nx - 1 - d > d) ? 2 : 1; }

__device__ __forceinline__
bool frame_point_d(int p, int ny, int nx, int width, int* j, int* i, int* distance)
{
    for (int d = 0; d < width; ++d) {
        int ni = nx - 2 * d;
        int nj = max(ny - 2 * d - 2, 0);
        int rows = frame_rows_d(d, ny);
        int ring = rows * ni + frame_cols_d(d, nx) * nj;
        if (p >= ring) { p -= ring; continue; }
        *distance = d;
        if (p < ni) { *j = d; *i = d + p; }
        else if (p < rows * ni) { *j = ny - 1 - d; *i = d + p - ni; }
        else if (p < rows * ni + nj) { *j = d + 1 + p - rows * ni; *i = d; }
        else { *j = d + 1 + p - rows * ni - nj; *i = nx - 1 - d; }
        return true;
    }
    return false;
}

__device__ __forceinline__
int frame_offset_d(int j, int i, int ny, int nx, int width)
{
    int d = min4_i(j, ny - 1 - j, i, nx - 1 - i);
    if (d < 0 || d >= width) return -1;
    int offset = 0;
    for (int q = 0; q < d; ++q) {
        offset += frame_rows_d(q, ny) * (nx - 2 * q) + frame_cols_d(q, nx) * max(ny - 2 * q - 2, 0);
    }
    int ni = nx - 2 * d;
    int nj = max(ny - 2 * d - 2, 0);
    int rows = frame_rows_d(d, ny);
    if (j == d) return offset + i - d;
    if (j == ny - 1 - d) return offset + ni + i - d;
    if (i == d) return offset + rows * ni + j - d - 1;
    return offset + rows * ni + nj + j - d - 1;
}

// Returns side: 0=not specified, 1=south, 2=north, 3=west, 4=east
__device__ __forceinline__
int boundary_side_idx(int k, int j, int i, int ny, int nx, int spec_zone, int width, size_t* b_out)
{
    int ds = j, dn = ny - 1 - j, dw = i, de = nx - 1 - i;
    if (ds < spec_zone && i >= ds && i < nx - ds) {
        *b_out = ((size_t)k * width + ds) * nx + i;
        return 1;
    } else if (dn < spec_zone && i >= dn && i < nx - dn) {
        *b_out = ((size_t)k * width + dn) * nx + i;
        return 2;
    } else if (dw < spec_zone && j >= dw + 1 && j < ny - dw - 1) {
        *b_out = ((size_t)k * ny + j) * width + dw;
        return 3;
    } else if (de < spec_zone && j >= de + 1 && j < ny - de - 1) {
        *b_out = ((size_t)k * ny + j) * width + de;
        return 4;
    }
    return 0;
}

__device__ __forceinline__
double current_mu_d(const real* mub2d, const real* mup, int j, int i, int nx) {
    size_t q = (size_t)j * nx + i;
    return (double)mub2d[q] + (double)mup[q];
}

__device__ __forceinline__
double u_face_mu_current_d(const real* mub2d, const real* mup, int j, int i, int ny, int nx) {
    if (i == 0)  return current_mu_d(mub2d, mup, j, 0, nx);
    if (i == nx) return current_mu_d(mub2d, mup, j, nx - 1, nx);
    return 0.5 * (current_mu_d(mub2d, mup, j, i, nx) + current_mu_d(mub2d, mup, j, i - 1, nx));
}

__device__ __forceinline__
double v_face_mu_current_d(const real* mub2d, const real* mup, int j, int i, int ny, int nx) {
    if (j == 0)  return current_mu_d(mub2d, mup, 0, i, nx);
    if (j == ny) return current_mu_d(mub2d, mup, ny - 1, i, nx);
    return 0.5 * (current_mu_d(mub2d, mup, j, i, nx) + current_mu_d(mub2d, mup, j - 1, i, nx));
}

__device__ __forceinline__
double old_mu_d(const real* old_mup_frame, const real* mub2d, const real* new_mup,
                int j, int i, int ny, int nx, int spec_zone) {
    int fr = frame_offset_d(j, i, ny, nx, spec_zone);
    double mp = (fr >= 0) ? (double)old_mup_frame[fr] : (double)new_mup[(size_t)j * nx + i];
    return (double)mub2d[(size_t)j * nx + i] + mp;
}

__device__ __forceinline__
double u_face_mu_old_d(const real* old_mup_frame, const real* mub2d, const real* mup,
                       int j, int i, int ny, int nx, int spec_zone) {
    if (i == 0)  return old_mu_d(old_mup_frame, mub2d, mup, j, 0, ny, nx, spec_zone);
    if (i == nx) return old_mu_d(old_mup_frame, mub2d, mup, j, nx - 1, ny, nx, spec_zone);
    return 0.5 * (old_mu_d(old_mup_frame, mub2d, mup, j, i, ny, nx, spec_zone)
                + old_mu_d(old_mup_frame, mub2d, mup, j, i - 1, ny, nx, spec_zone));
}

__device__ __forceinline__
double v_face_mu_old_d(const real* old_mup_frame, const real* mub2d, const real* mup,
                       int j, int i, int ny, int nx, int spec_zone) {
    if (j == 0)  return old_mu_d(old_mup_frame, mub2d, mup, 0, i, ny, nx, spec_zone);
    if (j == ny) return old_mu_d(old_mup_frame, mub2d, mup, ny - 1, i, ny, nx, spec_zone);
    return 0.5 * (old_mu_d(old_mup_frame, mub2d, mup, j, i, ny, nx, spec_zone)
                + old_mu_d(old_mup_frame, mub2d, mup, j - 1, i, ny, nx, spec_zone));
}

// --- 3.1 install_mu_boundary backward & JVP ---
extern "C" __global__
void install_mu_boundary_bwd(
    const double* __restrict__ cot_mup,
    const double* __restrict__ cot_old_frame,
    double* __restrict__ grad_mup,
    double* __restrict__ grad_west,   double* __restrict__ grad_west_t,
    double* __restrict__ grad_east,   double* __restrict__ grad_east_t,
    double* __restrict__ grad_south,  double* __restrict__ grad_south_t,
    double* __restrict__ grad_north,  double* __restrict__ grad_north_t,
    real dtbc, int width, int spec_zone, int ny, int nx, int frame_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    size_t idx = (size_t)j * nx + i;
    int p = frame_offset_d(j, i, ny, nx, spec_zone);
    double gm = 0.0;
    if (p >= 0 && p < frame_count) {
        gm += cot_old_frame[p];
        size_t b = 0;
        int side = boundary_side_idx(0, j, i, ny, nx, spec_zone, width, &b);
        if (side == 0) {
            gm += cot_mup[idx];
        } else {
            double c = cot_mup[idx];
            double ct = c * (double)dtbc;
            if (side == 1)      { grad_south[b] += c; grad_south_t[b] += ct; }
            else if (side == 2) { grad_north[b] += c; grad_north_t[b] += ct; }
            else if (side == 3) { grad_west[b]  += c; grad_west_t[b]  += ct; }
            else if (side == 4) { grad_east[b]  += c; grad_east_t[b]  += ct; }
        }
    } else {
        gm += cot_mup[idx];
    }
    grad_mup[idx] += gm;
}

extern "C" __global__
void install_mu_boundary_jvp(
    const double* __restrict__ dmup_in,
    const double* __restrict__ dwest,  const double* __restrict__ dwest_t,
    const double* __restrict__ deast,  const double* __restrict__ deast_t,
    const double* __restrict__ dsouth, const double* __restrict__ dsouth_t,
    const double* __restrict__ dnorth, const double* __restrict__ dnorth_t,
    double* __restrict__ dmup_out,
    double* __restrict__ dold_frame_out,
    real dtbc, int width, int spec_zone, int ny, int nx, int frame_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    size_t idx = (size_t)j * nx + i;
    int p = frame_offset_d(j, i, ny, nx, spec_zone);
    if (p >= 0 && p < frame_count) {
        dold_frame_out[p] = dmup_in[idx];
        size_t b = 0;
        int side = boundary_side_idx(0, j, i, ny, nx, spec_zone, width, &b);
        if (side == 1)      dmup_out[idx] = dsouth[b] + (double)dtbc * dsouth_t[b];
        else if (side == 2) dmup_out[idx] = dnorth[b] + (double)dtbc * dnorth_t[b];
        else if (side == 3) dmup_out[idx] = dwest[b]  + (double)dtbc * dwest_t[b];
        else if (side == 4) dmup_out[idx] = deast[b]  + (double)dtbc * deast_t[b];
        else                dmup_out[idx] = dmup_in[idx];
    } else {
        dmup_out[idx] = dmup_in[idx];
    }
}

// --- 3.2 finalize_state_field backward & JVP ---
extern "C" __global__
void finalize_state_field_bwd_stage1(
    const real* __restrict__ target,
    const real* __restrict__ old_mup_frame,
    const real* __restrict__ mub2d,
    const real* __restrict__ mup,
    const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ west,  const real* __restrict__ west_t,
    const real* __restrict__ east,  const real* __restrict__ east_t,
    const real* __restrict__ south, const real* __restrict__ south_t,
    const real* __restrict__ north, const real* __restrict__ north_t,
    const double* __restrict__ cot_target,
    double* __restrict__ grad_target,
    double* __restrict__ cot_mass_new,
    double* __restrict__ cot_mass_old,
    double* __restrict__ grad_west,  double* __restrict__ grad_west_t,
    double* __restrict__ grad_east,  double* __restrict__ grad_east_t,
    double* __restrict__ grad_south, double* __restrict__ grad_south_t,
    double* __restrict__ grad_north, double* __restrict__ grad_north_t,
    real dtbc, int width, int spec_zone, int has_msf, int thb_3d,
    int kind, int nz, int ny, int nx, int mny, int mnx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * ny * nx) return;
    int k = tid / (ny * nx);
    int rem = tid - k * ny * nx;
    int j = rem / nx;
    int i = rem - j * nx;

    size_t b = 0;
    int side = boundary_side_idx(k, j, i, ny, nx, spec_zone, width, &b);

    double coupled = 0.0;
    double d_coupled_d_target = 0.0;
    double d_coupled_d_mass_old = 0.0;

    if (side != 0) {
        const real* bv = (side == 1) ? south : (side == 2) ? north : (side == 3) ? west : east;
        const real* bt = (side == 1) ? south_t : (side == 2) ? north_t : (side == 3) ? west_t : east_t;
        coupled = (double)bv[b] + (double)dtbc * (double)bt[b];
    } else {
        if (kind == LBC_U) {
            double mold = u_face_mu_old_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            double ch = (double)c1h[k] * mold + (double)c2h[k];
            double inv_msf = has_msf ? (1.0 / (double)msfu[(size_t)j * nx + i]) : 1.0;
            coupled = ch * (double)target[tid] * inv_msf;
            d_coupled_d_target = ch * inv_msf;
            d_coupled_d_mass_old = (double)c1h[k] * (double)target[tid] * inv_msf;
        } else if (kind == LBC_V) {
            double mold = v_face_mu_old_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            double ch = (double)c1h[k] * mold + (double)c2h[k];
            double inv_msf = has_msf ? (1.0 / (double)msfv[(size_t)j * nx + i]) : 1.0;
            coupled = ch * (double)target[tid] * inv_msf;
            d_coupled_d_target = ch * inv_msf;
            d_coupled_d_mass_old = (double)c1h[k] * (double)target[tid] * inv_msf;
        } else {
            double mold = old_mu_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            if (kind == LBC_W) {
                double ch = (double)c1f[k] * mold + (double)c2f[k];
                double inv_msf = has_msf ? (1.0 / (double)msft[(size_t)j * nx + i]) : 1.0;
                coupled = ch * (double)target[tid] * inv_msf;
                d_coupled_d_target = ch * inv_msf;
                d_coupled_d_mass_old = (double)c1f[k] * (double)target[tid] * inv_msf;
            } else if (kind == LBC_PHI) {
                double ch = (double)c1f[k] * mold + (double)c2f[k];
                coupled = ch * (double)target[tid];
                d_coupled_d_target = ch;
                d_coupled_d_mass_old = (double)c1f[k] * (double)target[tid];
            } else if (kind == LBC_THETA) {
                double ch = (double)c1h[k] * mold + (double)c2h[k];
                size_t h = thb_3d ? I3(k, j, i, mny, mnx) : (size_t)k;
                double val = (double)thb[h] + (double)target[tid] - 300.0;
                coupled = ch * val;
                d_coupled_d_target = ch;
                d_coupled_d_mass_old = (double)c1h[k] * val;
            } else {
                double ch = (double)c1h[k] * mold + (double)c2h[k];
                coupled = ch * (double)target[tid];
                d_coupled_d_target = ch;
                d_coupled_d_mass_old = (double)c1h[k] * (double)target[tid];
            }
        }
    }

    double cot_out = cot_target[tid];
    double cot_coupled = 0.0;
    double cm_new = 0.0;

    if (kind == LBC_U) {
        double mnew = u_face_mu_current_d(mub2d, mup, j, i, mny, mnx);
        double ch = (double)c1h[k] * mnew + (double)c2h[k];
        double msf = (double)msfu[(size_t)j * nx + i];
        double res = (coupled * msf) / ch;
        cot_coupled = cot_out * (msf / ch);
        cm_new = cot_out * (-res * (double)c1h[k] / ch);
    } else if (kind == LBC_V) {
        double mnew = v_face_mu_current_d(mub2d, mup, j, i, mny, mnx);
        double ch = (double)c1h[k] * mnew + (double)c2h[k];
        double msf = (double)msfv[(size_t)j * nx + i];
        double res = (coupled * msf) / ch;
        cot_coupled = cot_out * (msf / ch);
        cm_new = cot_out * (-res * (double)c1h[k] / ch);
    } else if (kind == LBC_PHI) {
        double mnew = current_mu_d(mub2d, mup, j, i, mnx);
        double ch = (double)c1f[k] * mnew + (double)c2f[k];
        double res = coupled / ch;
        cot_coupled = cot_out / ch;
        cm_new = cot_out * (-res * (double)c1f[k] / ch);
    } else if (kind == LBC_W) {
        double mnew = current_mu_d(mub2d, mup, j, i, mnx);
        double ch = (double)c1f[k] * mnew + (double)c2f[k];
        double msf = has_msf ? (double)msft[(size_t)j * nx + i] : 1.0;
        double res = (coupled * msf) / ch;
        cot_coupled = cot_out * (msf / ch);
        cm_new = cot_out * (-res * (double)c1f[k] / ch);
    } else {
        double mnew = current_mu_d(mub2d, mup, j, i, mnx);
        double ch = (double)c1h[k] * mnew + (double)c2h[k];
        double res = coupled / ch;
        if (kind != LBC_THETA && res < 0.0) {
            // Clamped to 0 by fmaxf(result, 0.0f)
            cot_coupled = 0.0;
            cm_new = 0.0;
        } else {
            cot_coupled = cot_out / ch;
            cm_new = cot_out * (-res * (double)c1h[k] / ch);
        }
    }

    if (side != 0) {
        double ct = cot_coupled * (double)dtbc;
        if (side == 1)      { grad_south[b] += cot_coupled; grad_south_t[b] += ct; }
        else if (side == 2) { grad_north[b] += cot_coupled; grad_north_t[b] += ct; }
        else if (side == 3) { grad_west[b]  += cot_coupled; grad_west_t[b]  += ct; }
        else if (side == 4) { grad_east[b]  += cot_coupled; grad_east_t[b]  += ct; }
        cot_mass_old[tid] = 0.0;
    } else {
        grad_target[tid] += cot_coupled * d_coupled_d_target;
        cot_mass_old[tid] = cot_coupled * d_coupled_d_mass_old;
    }
    cot_mass_new[tid] = cm_new;
}

// Shared mass gather from (nz, ny, nx) face/cell mass cotangents into mup (mny, mnx)
// and optionally old_mup_frame (frame_count,)
extern "C" __global__
void lbc_gather_mup_strip(
    const double* __restrict__ cot_mass_new,
    double* __restrict__ grad_mup,
    int kind, int fwidth, int nz, int ny, int nx, int mny, int mnx)
{
    int im = blockIdx.x * blockDim.x + threadIdx.x;
    int jm = blockIdx.y * blockDim.y + threadIdx.y;
    if (im >= mnx || jm >= mny || !grad_mup) return;
    int d_m = min(min(jm, mny - 1 - jm), min(im, mnx - 1 - im));
    if (d_m > fwidth) return;

    double acc_new = 0.0;
    if (kind == LBC_U) {
        for (int k = 0; k < nz; ++k) {
            if (im == 0)                 acc_new += cot_mass_new[I3(k, jm, 0, ny, nx)];
            if (im >= 1 && im <= mnx-1)  acc_new += 0.5 * cot_mass_new[I3(k, jm, im, ny, nx)];
            if (im >= 0 && im <= mnx-2)  acc_new += 0.5 * cot_mass_new[I3(k, jm, im + 1, ny, nx)];
            if (im == mnx - 1)           acc_new += cot_mass_new[I3(k, jm, mnx, ny, nx)];
        }
    } else if (kind == LBC_V) {
        for (int k = 0; k < nz; ++k) {
            if (jm == 0)                 acc_new += cot_mass_new[I3(k, 0, im, ny, nx)];
            if (jm >= 1 && jm <= mny-1)  acc_new += 0.5 * cot_mass_new[I3(k, jm, im, ny, nx)];
            if (jm >= 0 && jm <= mny-2)  acc_new += 0.5 * cot_mass_new[I3(k, jm + 1, im, ny, nx)];
            if (jm == mny - 1)           acc_new += cot_mass_new[I3(k, mny, im, ny, nx)];
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            acc_new += cot_mass_new[I3(k, jm, im, ny, nx)];
        }
    }
    if (acc_new != 0.0) grad_mup[(size_t)jm * mnx + im] += acc_new;
}

extern "C" __global__
void lbc_gather_mup_and_old(
    const double* __restrict__ cot_mass_new,
    const double* __restrict__ cot_mass_old, // may be nullptr if unused
    double* __restrict__ grad_mup,
    double* __restrict__ grad_old_frame,     // may be nullptr if unused
    int kind, int spec_zone, int nz, int ny, int nx, int mny, int mnx)
{
    int im = blockIdx.x * blockDim.x + threadIdx.x;
    int jm = blockIdx.y * blockDim.y + threadIdx.y;
    if (im >= mnx || jm >= mny) return;

    double acc_new = 0.0;
    double acc_old = 0.0;

    if (kind == LBC_U) {
        // Faces i in 0..mnx: i=0 -> im=0 (1.0); 1<=i<=mnx-1 -> im=i (0.5), im=i-1 (0.5); i=mnx -> im=mnx-1 (1.0)
        for (int k = 0; k < nz; ++k) {
            if (im == 0) {
                size_t id = I3(k, jm, 0, ny, nx);
                acc_new += cot_mass_new[id];
                if (cot_mass_old) acc_old += cot_mass_old[id];
            }
            if (im >= 1 && im <= mnx - 1) {
                size_t id = I3(k, jm, im, ny, nx);
                acc_new += 0.5 * cot_mass_new[id];
                if (cot_mass_old) acc_old += 0.5 * cot_mass_old[id];
            }
            if (im >= 0 && im <= mnx - 2) {
                size_t id = I3(k, jm, im + 1, ny, nx);
                acc_new += 0.5 * cot_mass_new[id];
                if (cot_mass_old) acc_old += 0.5 * cot_mass_old[id];
            }
            if (im == mnx - 1) {
                size_t id = I3(k, jm, mnx, ny, nx);
                acc_new += cot_mass_new[id];
                if (cot_mass_old) acc_old += cot_mass_old[id];
            }
        }
    } else if (kind == LBC_V) {
        for (int k = 0; k < nz; ++k) {
            if (jm == 0) {
                size_t id = I3(k, 0, im, ny, nx);
                acc_new += cot_mass_new[id];
                if (cot_mass_old) acc_old += cot_mass_old[id];
            }
            if (jm >= 1 && jm <= mny - 1) {
                size_t id = I3(k, jm, im, ny, nx);
                acc_new += 0.5 * cot_mass_new[id];
                if (cot_mass_old) acc_old += 0.5 * cot_mass_old[id];
            }
            if (jm >= 0 && jm <= mny - 2) {
                size_t id = I3(k, jm + 1, im, ny, nx);
                acc_new += 0.5 * cot_mass_new[id];
                if (cot_mass_old) acc_old += 0.5 * cot_mass_old[id];
            }
            if (jm == mny - 1) {
                size_t id = I3(k, mny, im, ny, nx);
                acc_new += cot_mass_new[id];
                if (cot_mass_old) acc_old += cot_mass_old[id];
            }
        }
    } else {
        for (int k = 0; k < nz; ++k) {
            size_t id = I3(k, jm, im, ny, nx);
            acc_new += cot_mass_new[id];
            if (cot_mass_old) acc_old += cot_mass_old[id];
        }
    }

    size_t mid = (size_t)jm * mnx + im;
    if (cot_mass_old) {
        int fr = frame_offset_d(jm, im, mny, mnx, spec_zone);
        if (fr >= 0) {
            if (grad_old_frame) grad_old_frame[fr] += acc_old;
        } else {
            acc_new += acc_old;
        }
    }
    grad_mup[mid] += acc_new;
}

extern "C" __global__
void finalize_state_field_jvp(
    const real* __restrict__ target, const double* __restrict__ dtarget_in,
    const real* __restrict__ old_mup_frame, const double* __restrict__ dold_frame,
    const real* __restrict__ mub2d,
    const real* __restrict__ mup, const double* __restrict__ dmup,
    const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ west,  const real* __restrict__ west_t,
    const real* __restrict__ east,  const real* __restrict__ east_t,
    const real* __restrict__ south, const real* __restrict__ south_t,
    const real* __restrict__ north, const real* __restrict__ north_t,
    const double* __restrict__ dwest,  const double* __restrict__ dwest_t,
    const double* __restrict__ deast,  const double* __restrict__ deast_t,
    const double* __restrict__ dsouth, const double* __restrict__ dsouth_t,
    const double* __restrict__ dnorth, const double* __restrict__ dnorth_t,
    double* __restrict__ dtarget_out,
    real dtbc, int width, int spec_zone, int has_msf, int thb_3d,
    int kind, int nz, int ny, int nx, int mny, int mnx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * ny * nx) return;
    int k = tid / (ny * nx);
    int rem = tid - k * ny * nx;
    int j = rem / nx;
    int i = rem - j * nx;

    auto d_cur_mu = [&](int jj, int ii) -> double { return dmup[(size_t)jj * mnx + ii]; };
    auto d_old_mu = [&](int jj, int ii) -> double {
        int fr = frame_offset_d(jj, ii, mny, mnx, spec_zone);
        return (fr >= 0) ? dold_frame[fr] : dmup[(size_t)jj * mnx + ii];
    };
    auto d_u_cur = [&](int jj, int ii) -> double {
        if (ii == 0) return d_cur_mu(jj, 0);
        if (ii == mnx) return d_cur_mu(jj, mnx - 1);
        return 0.5 * (d_cur_mu(jj, ii) + d_cur_mu(jj, ii - 1));
    };
    auto d_v_cur = [&](int jj, int ii) -> double {
        if (jj == 0) return d_cur_mu(0, ii);
        if (jj == mny) return d_cur_mu(mny - 1, ii);
        return 0.5 * (d_cur_mu(jj, ii) + d_cur_mu(jj - 1, ii));
    };
    auto d_u_old = [&](int jj, int ii) -> double {
        if (ii == 0) return d_old_mu(jj, 0);
        if (ii == mnx) return d_old_mu(jj, mnx - 1);
        return 0.5 * (d_old_mu(jj, ii) + d_old_mu(jj, ii - 1));
    };
    auto d_v_old = [&](int jj, int ii) -> double {
        if (jj == 0) return d_old_mu(0, ii);
        if (jj == mny) return d_old_mu(mny - 1, ii);
        return 0.5 * (d_old_mu(jj, ii) + d_old_mu(jj - 1, ii));
    };

    size_t b = 0;
    int side = boundary_side_idx(k, j, i, ny, nx, spec_zone, width, &b);
    double coupled = 0.0, dcoupled = 0.0;
    if (side != 0) {
        const real* bv = (side == 1) ? south : (side == 2) ? north : (side == 3) ? west : east;
        const real* bt = (side == 1) ? south_t : (side == 2) ? north_t : (side == 3) ? west_t : east_t;
        const double* dbv = (side == 1) ? dsouth : (side == 2) ? dnorth : (side == 3) ? dwest : deast;
        const double* dbt = (side == 1) ? dsouth_t : (side == 2) ? dnorth_t : (side == 3) ? dwest_t : deast_t;
        coupled  = (double)bv[b] + (double)dtbc * (double)bt[b];
        dcoupled = dbv[b] + (double)dtbc * dbt[b];
    } else {
        if (kind == LBC_U) {
            double mo = u_face_mu_old_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            double dmo = d_u_old(j, i);
            double ch = (double)c1h[k] * mo + (double)c2h[k], dch = (double)c1h[k] * dmo;
            double inv_msf = has_msf ? (1.0 / (double)msfu[(size_t)j * nx + i]) : 1.0;
            coupled  = ch * (double)target[tid] * inv_msf;
            dcoupled = (dch * (double)target[tid] + ch * dtarget_in[tid]) * inv_msf;
        } else if (kind == LBC_V) {
            double mo = v_face_mu_old_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            double dmo = d_v_old(j, i);
            double ch = (double)c1h[k] * mo + (double)c2h[k], dch = (double)c1h[k] * dmo;
            double inv_msf = has_msf ? (1.0 / (double)msfv[(size_t)j * nx + i]) : 1.0;
            coupled  = ch * (double)target[tid] * inv_msf;
            dcoupled = (dch * (double)target[tid] + ch * dtarget_in[tid]) * inv_msf;
        } else {
            double mo = old_mu_d(old_mup_frame, mub2d, mup, j, i, mny, mnx, spec_zone);
            double dmo = d_old_mu(j, i);
            if (kind == LBC_W) {
                double ch = (double)c1f[k] * mo + (double)c2f[k], dch = (double)c1f[k] * dmo;
                double inv_msf = has_msf ? (1.0 / (double)msft[(size_t)j * nx + i]) : 1.0;
                coupled  = ch * (double)target[tid] * inv_msf;
                dcoupled = (dch * (double)target[tid] + ch * dtarget_in[tid]) * inv_msf;
            } else if (kind == LBC_PHI) {
                double ch = (double)c1f[k] * mo + (double)c2f[k], dch = (double)c1f[k] * dmo;
                coupled  = ch * (double)target[tid];
                dcoupled = dch * (double)target[tid] + ch * dtarget_in[tid];
            } else if (kind == LBC_THETA) {
                double ch = (double)c1h[k] * mo + (double)c2h[k], dch = (double)c1h[k] * dmo;
                size_t h = thb_3d ? I3(k, j, i, mny, mnx) : (size_t)k;
                double val = (double)thb[h] + (double)target[tid] - 300.0;
                coupled  = ch * val;
                dcoupled = dch * val + ch * dtarget_in[tid];
            } else {
                double ch = (double)c1h[k] * mo + (double)c2h[k], dch = (double)c1h[k] * dmo;
                coupled  = ch * (double)target[tid];
                dcoupled = dch * (double)target[tid] + ch * dtarget_in[tid];
            }
        }
    }

    double dout = 0.0;
    if (kind == LBC_U) {
        double mn = u_face_mu_current_d(mub2d, mup, j, i, mny, mnx), dmn = d_u_cur(j, i);
        double ch = (double)c1h[k] * mn + (double)c2h[k], dch = (double)c1h[k] * dmn;
        double msf = (double)msfu[(size_t)j * nx + i];
        dout = (dcoupled * msf * ch - coupled * msf * dch) / (ch * ch);
    } else if (kind == LBC_V) {
        double mn = v_face_mu_current_d(mub2d, mup, j, i, mny, mnx), dmn = d_v_cur(j, i);
        double ch = (double)c1h[k] * mn + (double)c2h[k], dch = (double)c1h[k] * dmn;
        double msf = (double)msfv[(size_t)j * nx + i];
        dout = (dcoupled * msf * ch - coupled * msf * dch) / (ch * ch);
    } else if (kind == LBC_PHI) {
        double mn = current_mu_d(mub2d, mup, j, i, mnx), dmn = d_cur_mu(j, i);
        double ch = (double)c1f[k] * mn + (double)c2f[k], dch = (double)c1f[k] * dmn;
        dout = (dcoupled * ch - coupled * dch) / (ch * ch);
    } else if (kind == LBC_W) {
        double mn = current_mu_d(mub2d, mup, j, i, mnx), dmn = d_cur_mu(j, i);
        double ch = (double)c1f[k] * mn + (double)c2f[k], dch = (double)c1f[k] * dmn;
        double msf = has_msf ? (double)msft[(size_t)j * nx + i] : 1.0;
        dout = (dcoupled * msf * ch - coupled * msf * dch) / (ch * ch);
    } else {
        double mn = current_mu_d(mub2d, mup, j, i, mnx), dmn = d_cur_mu(j, i);
        double ch = (double)c1h[k] * mn + (double)c2h[k], dch = (double)c1h[k] * dmn;
        double res = coupled / ch;
        if (kind != LBC_THETA && res < 0.0) dout = 0.0;
        else dout = (dcoupled * ch - coupled * dch) / (ch * ch);
    }
    dtarget_out[tid] = dout;
}

// --- 3.3 state_specified_relaxation backward & JVP ---
struct RelaxStencil {
    int side; // 0=none, 1=south, 2=north, 3=west, 4=east
    int d;
    int jr[5], ir[5];
    // For S/N: b_idx = (k*width + br)*nx + bc; for W/E: b_idx = (k*ny + br)*width + bc
    int br[5], bc[5];
};

__device__ __forceinline__
RelaxStencil get_relax_stencil(int j, int i, int ny, int nx,
                               int spec_zone, int relax_zone, int relax_sides)
{
    RelaxStencil s;
    s.side = 0; s.d = 0;
    const bool own_s = (relax_sides & 1) != 0;
    const bool own_n = (relax_sides & 2) != 0;
    const bool own_w = (relax_sides & 4) != 0;
    const bool own_e = (relax_sides & 8) != 0;
    int ds = j, dn = ny - 1 - j, dw = i, de = nx - 1 - i;

    if (own_s && ds >= spec_zone && ds < relax_zone
        && (!own_w || i >= ds) && (!own_e || i < nx - ds)) {
        int d = ds;
        int im = max(i - 1, 0), ip = min(i + 1, nx - 1);
        s.side = 1; s.d = d;
        s.jr[0] = j;     s.ir[0] = i;  s.br[0] = d;     s.bc[0] = i;
        s.jr[1] = j;     s.ir[1] = im; s.br[1] = d;     s.bc[1] = im;
        s.jr[2] = j;     s.ir[2] = ip; s.br[2] = d;     s.bc[2] = ip;
        s.jr[3] = j - 1; s.ir[3] = i;  s.br[3] = d - 1; s.bc[3] = i;
        s.jr[4] = j + 1; s.ir[4] = i;  s.br[4] = d + 1; s.bc[4] = i;
    } else if (own_n && dn >= spec_zone && dn < relax_zone
               && (!own_w || i >= dn) && (!own_e || i < nx - dn)) {
        int d = dn;
        int im = max(i - 1, 0), ip = min(i + 1, nx - 1);
        s.side = 2; s.d = d;
        s.jr[0] = j;     s.ir[0] = i;  s.br[0] = d;     s.bc[0] = i;
        s.jr[1] = j;     s.ir[1] = im; s.br[1] = d;     s.bc[1] = im;
        s.jr[2] = j;     s.ir[2] = ip; s.br[2] = d;     s.bc[2] = ip;
        s.jr[3] = j + 1; s.ir[3] = i;  s.br[3] = d - 1; s.bc[3] = i;
        s.jr[4] = j - 1; s.ir[4] = i;  s.br[4] = d + 1; s.bc[4] = i;
    } else if (own_w && dw >= spec_zone && dw < relax_zone
               && (!own_s || j >= dw + 1) && (!own_n || j < ny - dw - 1)) {
        int d = dw;
        int jm = max(j - 1, 0), jp = min(j + 1, ny - 1);
        s.side = 3; s.d = d;
        s.jr[0] = j;  s.ir[0] = i;     s.br[0] = j;  s.bc[0] = d;
        s.jr[1] = jm; s.ir[1] = i;     s.br[1] = jm; s.bc[1] = d;
        s.jr[2] = jp; s.ir[2] = i;     s.br[2] = jp; s.bc[2] = d;
        s.jr[3] = j;  s.ir[3] = i - 1; s.br[3] = j;  s.bc[3] = d - 1;
        s.jr[4] = j;  s.ir[4] = i + 1; s.br[4] = j;  s.bc[4] = d + 1;
    } else if (own_e && de >= spec_zone && de < relax_zone
               && (!own_s || j >= de + 1) && (!own_n || j < ny - de - 1)) {
        int d = de;
        int jm = max(j - 1, 0), jp = min(j + 1, ny - 1);
        s.side = 4; s.d = d;
        s.jr[0] = j;  s.ir[0] = i;     s.br[0] = j;  s.bc[0] = d;
        s.jr[1] = jm; s.ir[1] = i;     s.br[1] = jm; s.bc[1] = d;
        s.jr[2] = jp; s.ir[2] = i;     s.br[2] = jp; s.bc[2] = d;
        s.jr[3] = j;  s.ir[3] = i + 1; s.br[3] = j;  s.bc[3] = d - 1;
        s.jr[4] = j;  s.ir[4] = i - 1; s.br[4] = j;  s.bc[4] = d + 1;
    }
    return s;
}

// Kernel 1: grad_field_tend, grad_held, and cot_coupled(k, jr, ir) -> grad_active_field & cot_mass
extern "C" __global__
void state_relax_bwd_field_and_mass(
    const real* __restrict__ mub2d,
    const real* __restrict__ mup,
    const real* __restrict__ active_field, // u/v/w/thp/php/scalar (nullptr if LBC_MU)
    const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ fcx, const real* __restrict__ gcx,
    const double* __restrict__ cot_tend,
    double* __restrict__ grad_tend,
    double* __restrict__ grad_held,        // nullptr if !add_held
    double* __restrict__ grad_active_field,// nullptr if LBC_MU
    double* __restrict__ cot_mass,         // (nz, ny, nx)
    int width, int spec_zone, int relax_zone,
    int apply_relax, int clear_specified, int add_held, int divide_msf,
    int has_msf, int thb_3d, int kind,
    int nz, int ny, int nx, int frame_count, int relax_sides)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (i0 >= nx || j0 >= ny || k >= nz) return;

    size_t idx = I3(k, j0, i0, ny, nx);
    int fwidth = max(spec_zone, relax_zone);
    double c0 = cot_tend[idx];
    // Interior cells more than 1 cell inside the relaxation frame cannot participate
    // in any 3x3 relaxation stencil: pure pass-through without the 9-neighbor scan.
    int d_edge = min(min(j0, ny - 1 - j0), min(i0, nx - 1 - i0));
    if (d_edge > fwidth) {
        if (c0 != 0.0) grad_tend[idx] += c0;
        if (d_edge == fwidth + 1) cot_mass[idx] = 0.0;
        return;
    }
    int p0 = frame_offset_d(j0, i0, ny, nx, fwidth);
    bool in_frame0 = (p0 >= 0 && p0 < frame_count);
    if (!in_frame0) {
        grad_tend[idx] += c0;
    } else {
        if (add_held && grad_held) grad_held[idx] += c0;
        size_t dummy_b = 0;
        int sp0 = boundary_side_idx(k, j0, i0, ny, nx, spec_zone, width, &dummy_b);
        if (sp0 == 0) {
            double c_pre = divide_msf ? (c0 / (double)msft[(size_t)j0 * nx + i0]) : c0;
            grad_tend[idx] += c_pre;
        }
    }

    // Gather cot_coupled at (k, j0, i0) from all 3x3 neighbor cells (jo, io)
    double cot_cpl = 0.0;
    if (apply_relax) {
        int j_lo = max(0, j0 - 1), j_hi = min(ny - 1, j0 + 1);
        int i_lo = max(0, i0 - 1), i_hi = min(nx - 1, i0 + 1);
        for (int jo = j_lo; jo <= j_hi; ++jo) {
            for (int io = i_lo; io <= i_hi; ++io) {
                int po = frame_offset_d(jo, io, ny, nx, fwidth);
                if (po < 0 || po >= frame_count) continue;
                size_t db = 0;
                if (boundary_side_idx(k, jo, io, ny, nx, spec_zone, width, &db) != 0) continue;
                RelaxStencil rs = get_relax_stencil(jo, io, ny, nx, spec_zone, relax_zone, relax_sides);
                if (rs.side == 0) continue;
                double co = cot_tend[I3(k, jo, io, ny, nx)];
                if (divide_msf) co /= (double)msft[(size_t)jo * nx + io];
                double w0 = (double)fcx[rs.d] + 4.0 * (double)gcx[rs.d];
                double wn = -(double)gcx[rs.d];
                for (int r = 0; r < 5; ++r) {
                    if (rs.jr[r] == j0 && rs.ir[r] == i0) {
                        double wr = (r == 0) ? w0 : wn;
                        // f_r = lbc_value - coupled_current => minus sign!
                        cot_cpl += -co * wr;
                    }
                }
            }
        }
    }

    // Backprop cot_cpl through coupled_current(kind, k, j0, i0)
    int mny = ny - (kind == LBC_V);
    int mnx = nx - (kind == LBC_U);
    if (cot_cpl == 0.0) {
        cot_mass[idx] = 0.0;
        return;
    }
    if (kind == LBC_MU) {
        cot_mass[idx] = cot_cpl;
    } else if (kind == LBC_U) {
        double mass = u_face_mu_current_d(mub2d, mup, j0, i0, mny, mnx);
        double ch = (double)c1h[k] * mass + (double)c2h[k];
        double inv_msf = has_msf ? (1.0 / (double)msfu[(size_t)j0 * nx + i0]) : 1.0;
        if (grad_active_field) grad_active_field[idx] += cot_cpl * ch * inv_msf;
        cot_mass[idx] = cot_cpl * (double)c1h[k] * (double)active_field[idx] * inv_msf;
    } else if (kind == LBC_V) {
        double mass = v_face_mu_current_d(mub2d, mup, j0, i0, mny, mnx);
        double ch = (double)c1h[k] * mass + (double)c2h[k];
        double inv_msf = has_msf ? (1.0 / (double)msfv[(size_t)j0 * nx + i0]) : 1.0;
        if (grad_active_field) grad_active_field[idx] += cot_cpl * ch * inv_msf;
        cot_mass[idx] = cot_cpl * (double)c1h[k] * (double)active_field[idx] * inv_msf;
    } else if (kind == LBC_W || kind == LBC_PHI) {
        double mass = current_mu_d(mub2d, mup, j0, i0, mnx);
        double ch = (double)c1f[k] * mass + (double)c2f[k];
#ifdef LBC_W_OVER_MAP
        if (kind == LBC_W && has_msf) cot_cpl /= (double)msft[(size_t)j0 * nx + i0];
#endif
        if (grad_active_field) grad_active_field[idx] += cot_cpl * ch;
        cot_mass[idx] = cot_cpl * (double)c1f[k] * (double)active_field[idx];
    } else if (kind == LBC_THETA) {
        double mass = current_mu_d(mub2d, mup, j0, i0, mnx);
        double ch = (double)c1h[k] * mass + (double)c2h[k];
        size_t h = thb_3d ? I3(k, j0, i0, mny, mnx) : (size_t)k;
        double val = (double)thb[h] + (double)active_field[idx] - 300.0;
        if (grad_active_field) grad_active_field[idx] += cot_cpl * ch;
        cot_mass[idx] = cot_cpl * (double)c1h[k] * val;
    } else {
        double mass = current_mu_d(mub2d, mup, j0, i0, mnx);
        double ch = (double)c1h[k] * mass + (double)c2h[k];
        if (grad_active_field) grad_active_field[idx] += cot_cpl * ch;
        cot_mass[idx] = cot_cpl * (double)c1h[k] * (double)active_field[idx];
    }
}

// Kernel 2: Gather into south/north (side_type=1/2) boundary arrays (nz, width, nx)
extern "C" __global__
void state_relax_bwd_gather_sn(
    const real* __restrict__ msft,
    const real* __restrict__ fcx, const real* __restrict__ gcx,
    const double* __restrict__ cot_tend,
    double* __restrict__ grad_bval,
    double* __restrict__ grad_btend,
    real dtbc, int width, int spec_zone, int relax_zone,
    int apply_relax, int clear_specified, int divide_msf,
    int nz, int ny, int nx, int frame_count, int relax_sides, int target_side)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int d0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (i0 >= nx || d0 >= width || k >= nz) return;

    int fwidth = max(spec_zone, relax_zone);
    size_t b_me = ((size_t)k * width + d0) * nx + i0;
    double g_val = 0.0, g_t = 0.0;

    // 1. Specified cell (only btend when !clear_specified!)
    if (!clear_specified && d0 < spec_zone) {
        int jo = (target_side == 1) ? d0 : (ny - 1 - d0);
        int po = frame_offset_d(jo, i0, ny, nx, fwidth);
        if (po >= 0 && po < frame_count) {
            size_t b_chk = 0;
            int sp = boundary_side_idx(k, jo, i0, ny, nx, spec_zone, width, &b_chk);
            if (sp == target_side && b_chk == b_me) {
                double co = cot_tend[I3(k, jo, i0, ny, nx)];
                if (divide_msf) co /= (double)msft[(size_t)jo * nx + i0];
                g_t += co;
            }
        }
    }

    // 2. Relaxation cells: d in [d0-1..d0+1], i in [i0-1..i0+1]
    if (apply_relax) {
        int d_lo = max(spec_zone, d0 - 1), d_hi = min(relax_zone - 1, d0 + 1);
        int i_lo = max(0, i0 - 1), i_hi = min(nx - 1, i0 + 1);
        for (int dd = d_lo; dd <= d_hi; ++dd) {
            int jo = (target_side == 1) ? dd : (ny - 1 - dd);
            if (jo < 0 || jo >= ny) continue;
            for (int io = i_lo; io <= i_hi; ++io) {
                int po = frame_offset_d(jo, io, ny, nx, fwidth);
                if (po < 0 || po >= frame_count) continue;
                size_t db = 0;
                if (boundary_side_idx(k, jo, io, ny, nx, spec_zone, width, &db) != 0) continue;
                RelaxStencil rs = get_relax_stencil(jo, io, ny, nx, spec_zone, relax_zone, relax_sides);
                if (rs.side != target_side) continue;
                double co = cot_tend[I3(k, jo, io, ny, nx)];
                if (divide_msf) co /= (double)msft[(size_t)jo * nx + io];
                double w0 = (double)fcx[rs.d] + 4.0 * (double)gcx[rs.d];
                double wn = -(double)gcx[rs.d];
                for (int r = 0; r < 5; ++r) {
                    if (rs.br[r] == d0 && rs.bc[r] == i0) {
                        double contrib = co * ((r == 0) ? w0 : wn);
                        g_val += contrib;
                        g_t   += contrib * (double)dtbc;
                    }
                }
            }
        }
    }

    grad_bval[b_me]  += g_val;
    grad_btend[b_me] += g_t;
}

// Kernel 3: Gather into west/east (side_type=3/4) boundary arrays (nz, ny, width)
extern "C" __global__
void state_relax_bwd_gather_we(
    const real* __restrict__ msft,
    const real* __restrict__ fcx, const real* __restrict__ gcx,
    const double* __restrict__ cot_tend,
    double* __restrict__ grad_bval,
    double* __restrict__ grad_btend,
    real dtbc, int width, int spec_zone, int relax_zone,
    int apply_relax, int clear_specified, int divide_msf,
    int nz, int ny, int nx, int frame_count, int relax_sides, int target_side)
{
    int d0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (d0 >= width || j0 >= ny || k >= nz) return;

    int fwidth = max(spec_zone, relax_zone);
    size_t b_me = ((size_t)k * ny + j0) * width + d0;
    double g_val = 0.0, g_t = 0.0;

    if (!clear_specified && d0 < spec_zone) {
        int io = (target_side == 3) ? d0 : (nx - 1 - d0);
        int po = frame_offset_d(j0, io, ny, nx, fwidth);
        if (po >= 0 && po < frame_count) {
            size_t b_chk = 0;
            int sp = boundary_side_idx(k, j0, io, ny, nx, spec_zone, width, &b_chk);
            if (sp == target_side && b_chk == b_me) {
                double co = cot_tend[I3(k, j0, io, ny, nx)];
                if (divide_msf) co /= (double)msft[(size_t)j0 * nx + io];
                g_t += co;
            }
        }
    }

    if (apply_relax) {
        int d_lo = max(spec_zone, d0 - 1), d_hi = min(relax_zone - 1, d0 + 1);
        int j_lo = max(0, j0 - 1), j_hi = min(ny - 1, j0 + 1);
        for (int dd = d_lo; dd <= d_hi; ++dd) {
            int io = (target_side == 3) ? dd : (nx - 1 - dd);
            if (io < 0 || io >= nx) continue;
            for (int jo = j_lo; jo <= j_hi; ++jo) {
                int po = frame_offset_d(jo, io, ny, nx, fwidth);
                if (po < 0 || po >= frame_count) continue;
                size_t db = 0;
                if (boundary_side_idx(k, jo, io, ny, nx, spec_zone, width, &db) != 0) continue;
                RelaxStencil rs = get_relax_stencil(jo, io, ny, nx, spec_zone, relax_zone, relax_sides);
                if (rs.side != target_side) continue;
                double co = cot_tend[I3(k, jo, io, ny, nx)];
                if (divide_msf) co /= (double)msft[(size_t)jo * nx + io];
                double w0 = (double)fcx[rs.d] + 4.0 * (double)gcx[rs.d];
                double wn = -(double)gcx[rs.d];
                for (int r = 0; r < 5; ++r) {
                    if (rs.br[r] == j0 && rs.bc[r] == d0) {
                        double contrib = co * ((r == 0) ? w0 : wn);
                        g_val += contrib;
                        g_t   += contrib * (double)dtbc;
                    }
                }
            }
        }
    }

    grad_bval[b_me]  += g_val;
    grad_btend[b_me] += g_t;
}

// Exact FP64 JVP for state_specified_relaxation
extern "C" __global__
void state_relax_jvp(
    const double* __restrict__ df_tend_in,
    const double* __restrict__ dheld, // nullptr if !add_held
    const real* __restrict__ mub2d,
    const real* __restrict__ mup, const double* __restrict__ dmup,
    const real* __restrict__ active_field, const double* __restrict__ dactive_field,
    const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const double* __restrict__ dwest,  const double* __restrict__ dwest_t,
    const double* __restrict__ deast,  const double* __restrict__ deast_t,
    const double* __restrict__ dsouth, const double* __restrict__ dsouth_t,
    const double* __restrict__ dnorth, const double* __restrict__ dnorth_t,
    const real* __restrict__ fcx, const real* __restrict__ gcx,
    double* __restrict__ df_tend_out,
    real dtbc, int width, int spec_zone, int relax_zone,
    int apply_relax, int clear_specified, int add_held, int divide_msf,
    int has_msf, int thb_3d, int kind,
    int nz, int ny, int nx, int frame_count, int relax_sides)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    size_t idx = I3(k, j, i, ny, nx);
    int fwidth = max(spec_zone, relax_zone);
    int p = frame_offset_d(j, i, ny, nx, fwidth);
    if (p < 0 || p >= frame_count) {
        df_tend_out[idx] = df_tend_in[idx];
        return;
    }

    int mny = ny - (kind == LBC_V);
    int mnx = nx - (kind == LBC_U);
    auto d_cur_mu = [&](int jj, int ii) -> double { return dmup[(size_t)jj * mnx + ii]; };
    auto d_coupled = [&](int jj, int ii) -> double {
        size_t id2 = I3(k, jj, ii, ny, nx);
        if (kind == LBC_MU) return d_cur_mu(jj, ii);
        if (kind == LBC_U) {
            double mass = u_face_mu_current_d(mub2d, mup, jj, ii, mny, mnx);
            double dm = (ii == 0) ? d_cur_mu(jj, 0) : (ii == mnx) ? d_cur_mu(jj, mnx - 1)
                      : 0.5 * (d_cur_mu(jj, ii) + d_cur_mu(jj, ii - 1));
            double ch = (double)c1h[k] * mass + (double)c2h[k], dch = (double)c1h[k] * dm;
            double inv_msf = has_msf ? (1.0 / (double)msfu[(size_t)jj * nx + ii]) : 1.0;
            return (dch * (double)active_field[id2] + ch * dactive_field[id2]) * inv_msf;
        }
        if (kind == LBC_V) {
            double mass = v_face_mu_current_d(mub2d, mup, jj, ii, mny, mnx);
            double dm = (jj == 0) ? d_cur_mu(0, ii) : (jj == mny) ? d_cur_mu(mny - 1, ii)
                      : 0.5 * (d_cur_mu(jj, ii) + d_cur_mu(jj - 1, ii));
            double ch = (double)c1h[k] * mass + (double)c2h[k], dch = (double)c1h[k] * dm;
            double inv_msf = has_msf ? (1.0 / (double)msfv[(size_t)jj * nx + ii]) : 1.0;
            return (dch * (double)active_field[id2] + ch * dactive_field[id2]) * inv_msf;
        }
        double mass = current_mu_d(mub2d, mup, jj, ii, mnx), dm = d_cur_mu(jj, ii);
        if (kind == LBC_W || kind == LBC_PHI) {
            double ch = (double)c1f[k] * mass + (double)c2f[k], dch = (double)c1f[k] * dm;
            double dc = dch * (double)active_field[id2] + ch * dactive_field[id2];
#ifdef LBC_W_OVER_MAP
            if (kind == LBC_W && has_msf) dc /= (double)msft[(size_t)jj * nx + ii];
#endif
            return dc;
        }
        double ch = (double)c1h[k] * mass + (double)c2h[k], dch = (double)c1h[k] * dm;
        if (kind == LBC_THETA) {
            size_t h = thb_3d ? I3(k, jj, ii, mny, mnx) : (size_t)k;
            double val = (double)thb[h] + (double)active_field[id2] - 300.0;
            return dch * val + ch * dactive_field[id2];
        }
        return dch * (double)active_field[id2] + ch * dactive_field[id2];
    };

    double dres = df_tend_in[idx];
    size_t b = 0;
    int sp = boundary_side_idx(k, j, i, ny, nx, spec_zone, width, &b);
    if (sp != 0) {
        if (clear_specified) {
            dres = 0.0;
        } else {
            const double* dbt = (sp == 1) ? dsouth_t : (sp == 2) ? dnorth_t : (sp == 3) ? dwest_t : deast_t;
            dres = dbt[b];
        }
    } else if (apply_relax) {
        RelaxStencil rs = get_relax_stencil(j, i, ny, nx, spec_zone, relax_zone, relax_sides);
        if (rs.side != 0) {
            const double* dbv = (rs.side == 1) ? dsouth : (rs.side == 2) ? dnorth : (rs.side == 3) ? dwest : deast;
            const double* dbt = (rs.side == 1) ? dsouth_t : (rs.side == 2) ? dnorth_t : (rs.side == 3) ? dwest_t : deast_t;
            double df[5];
            for (int r = 0; r < 5; ++r) {
                size_t bi = (rs.side <= 2)
                    ? (((size_t)k * width + rs.br[r]) * nx + rs.bc[r])
                    : (((size_t)k * ny + rs.br[r]) * width + rs.bc[r]);
                df[r] = (dbv[bi] + (double)dtbc * dbt[bi]) - d_coupled(rs.jr[r], rs.ir[r]);
            }
            dres += (double)fcx[rs.d] * df[0] - (double)gcx[rs.d] * (df[1] + df[2] + df[3] + df[4] - 4.0 * df[0]);
        }
    }
    if (divide_msf) dres /= (double)msft[(size_t)j * nx + i];
    if (add_held && dheld) dres += dheld[idx];
    df_tend_out[idx] = dres;
}

// ============================================================================
// PART 4: lbc_flow (flow_dependent_batch)
// ============================================================================

extern "C" __global__
void flow_dependent_batch_bwd(
    const double* __restrict__ cot_f,
    double* __restrict__ grad_f,
    const real* __restrict__ u_flux,
    const real* __restrict__ v_flux,
    int spec_zone, int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    int d0 = min4_i(j, ny - 1 - j, i, nx - 1 - i);
    if (d0 < spec_zone) {
        // Boundary ring cell: overwritten by flow_dependent_batch => 0 pass-through
        return;
    }

    size_t idx = I3(k, j, i, ny, nx);
    double acc = cot_f[idx]; // untouched interior passes through

    if (d0 == spec_zone) {
        // South boundary cells (jb = d, ib in [d, nx - 1 - d]) with source_j = spec_zone
        if (j == spec_zone) {
            for (int d = 0; d < spec_zone; ++d) {
                int ib_lo = (i == spec_zone) ? d : i;
                int ib_hi = (i == nx - 1 - spec_zone) ? (nx - 1 - d) : i;
                for (int ib = ib_lo; ib <= ib_hi; ++ib) {
                    int inner_i = min(max(ib, spec_zone), nx - 1 - spec_zone);
                    if (inner_i == i && v_flux[I3(k, d, ib, ny + 1, nx)] < 0.0f) {
                        acc += cot_f[I3(k, d, ib, ny, nx)];
                    }
                }
            }
        }
        // North boundary cells (jb = ny - 1 - d, ib in [d, nx - 1 - d])
        if (j == ny - 1 - spec_zone) {
            for (int d = 0; d < spec_zone; ++d) {
                int jb = ny - 1 - d;
                int ib_lo = (i == spec_zone) ? d : i;
                int ib_hi = (i == nx - 1 - spec_zone) ? (nx - 1 - d) : i;
                for (int ib = ib_lo; ib <= ib_hi; ++ib) {
                    int inner_i = min(max(ib, spec_zone), nx - 1 - spec_zone);
                    if (inner_i == i && v_flux[I3(k, jb + 1, ib, ny + 1, nx)] > 0.0f) {
                        acc += cot_f[I3(k, jb, ib, ny, nx)];
                    }
                }
            }
        }
        // West boundary cells (ib = d, jb in [d + 1, ny - 2 - d])
        if (i == spec_zone) {
            for (int d = 0; d < spec_zone; ++d) {
                int jb_lo = (j == spec_zone) ? (d + 1) : j;
                int jb_hi = (j == ny - 1 - spec_zone) ? (ny - 2 - d) : j;
                for (int jb = jb_lo; jb <= jb_hi; ++jb) {
                    if (jb < d + 1 || jb > ny - 2 - d) continue;
                    int inner_j = min(max(jb, spec_zone), ny - 1 - spec_zone);
                    if (inner_j == j && u_flux[I3(k, jb, d, ny, nx + 1)] < 0.0f) {
                        acc += cot_f[I3(k, jb, d, ny, nx)];
                    }
                }
            }
        }
        // East boundary cells (ib = nx - 1 - d, jb in [d + 1, ny - 2 - d])
        if (i == nx - 1 - spec_zone) {
            for (int d = 0; d < spec_zone; ++d) {
                int ib = nx - 1 - d;
                int jb_lo = (j == spec_zone) ? (d + 1) : j;
                int jb_hi = (j == ny - 1 - spec_zone) ? (ny - 2 - d) : j;
                for (int jb = jb_lo; jb <= jb_hi; ++jb) {
                    if (jb < d + 1 || jb > ny - 2 - d) continue;
                    int inner_j = min(max(jb, spec_zone), ny - 1 - spec_zone);
                    if (inner_j == j && u_flux[I3(k, jb, ib + 1, ny, nx + 1)] > 0.0f) {
                        acc += cot_f[I3(k, jb, ib, ny, nx)];
                    }
                }
            }
        }
    }

    grad_f[idx] += acc;
}

extern "C" __global__
void flow_dependent_batch_jvp(
    const double* __restrict__ df_in,
    double* __restrict__ df_out,
    const real* __restrict__ u_flux,
    const real* __restrict__ v_flux,
    int spec_zone, int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    size_t idx = I3(k, j, i, ny, nx);
    int d = min4_i(j, ny - 1 - j, i, nx - 1 - i);
    if (d >= spec_zone) {
        df_out[idx] = df_in[idx];
        return;
    }
    size_t src = 0;
    bool outflow = false;
    if (j == d) {
        int inner_i = min(max(i, spec_zone), nx - 1 - spec_zone);
        src = I3(k, spec_zone, inner_i, ny, nx);
        outflow = v_flux[I3(k, j, i, ny + 1, nx)] < 0.0f;
    } else if (j == ny - 1 - d) {
        int inner_i = min(max(i, spec_zone), nx - 1 - spec_zone);
        src = I3(k, ny - 1 - spec_zone, inner_i, ny, nx);
        outflow = v_flux[I3(k, j + 1, i, ny + 1, nx)] > 0.0f;
    } else if (i == d) {
        int inner_j = min(max(j, spec_zone), ny - 1 - spec_zone);
        src = I3(k, inner_j, spec_zone, ny, nx);
        outflow = u_flux[I3(k, j, i, ny, nx + 1)] < 0.0f;
    } else {
        int inner_j = min(max(j, spec_zone), ny - 1 - spec_zone);
        src = I3(k, inner_j, nx - 1 - spec_zone, ny, nx);
        outflow = u_flux[I3(k, j, i + 1, ny, nx + 1)] > 0.0f;
    }
    df_out[idx] = outflow ? df_in[src] : 0.0;
}
