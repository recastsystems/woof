// GPUWM_DYCORE_FAST_ADVECTION=1 (experimental, opt-in; gpuwm/core/dycore_fast.py): the last RK
// stage's positive-definite scalar limiter in three kernels.
//
// pd_fluxes_fast        the six PD face fluxes of kernels/pd_advection.cu's pd_fluxes on a
//                       32 x 8 block, with 1/dt taken once per thread;
// pd_scale_phlow_2d     each cell's low-order divergence (stored) and its limiter scale;
// pd_apply_divlow_2d    the limited divergence from the stored low-order part, the spec-zone
//                       ring excluded, and the coupled update with its clamp, written to q.
//
// Appended to the pd_advection unit compiled with its 1/60 and 1/12 divisions as reciprocal
// multiplies (dycore_fast.fast_div_source), never alone.  Reciprocals, the fused update and the
// reordered sums move values at the 1e-7 relative level, so the forecast moves.
extern "C" __global__
void pd_fluxes_fast(const real* __restrict__ q,
                    const real* __restrict__ q0,
                    const real* __restrict__ ru,
                    const real* __restrict__ rv,
                    const real* __restrict__ rw,
                    const real* __restrict__ mut,
                    const real* __restrict__ c1h,
                    const real* __restrict__ c2h,
                    const real* __restrict__ rdnw,
                    const real* __restrict__ fnm,
                    const real* __restrict__ fnp,
                    const real* __restrict__ msft,
                    real dx, real dy, real dt,
                    real* __restrict__ fxl, real* __restrict__ fxc,
                    real* __restrict__ fyl, real* __restrict__ fyc,
                    real* __restrict__ fzl, real* __restrict__ fzc,
                    int nz, int ny, int nx, int has_msf,
                    int open_x, int open_y, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    real inv_dt = 1.0f / dt;
    real c1k = (k < nz) ? c1h[k] : 0.0f;
    real c2k = (k < nz) ? c2h[k] : 0.0f;

    if (j < ny && k < nz) {
        if (open_x && (i == 0 || i == nx)) {
            fxl[I3(k, j, i, ny, nx + 1)] = 0.0f;
            fxc[I3(k, j, i, ny, nx + 1)] = 0.0f;
        } else if (open_x) {
            real vel = ru[I3(k, j, i, ny, nx + 1)];
            real muf = c1k * 0.5f * (mut[(size_t)j * nx + i] + mut[(size_t)j * nx + i - 1]) + c2k;
            real dxp = has_msf ? (dx * 2.0f / (msft[(size_t)j * nx + i] + msft[(size_t)j * nx + i - 1])) : dx;
            real mdx = muf * dxp;
            real cr = (vel * dt) / mdx;
            real fl = (mdx * inv_dt) * flux_upwind(q0[IDX3(k, j, i - 1)], q0[IDX3(k, j, i)], cr);
            int d = min(i, nx - i);
            real fh;
            if (d == 1)
                fh = 0.5f * vel * (q[IDX3(k, j, i)] + q[IDX3(k, j, i - 1)]);
            else if (d == 2)
                fh = pd_flux3h(q[IDX3(k, j, i - 2)], q[IDX3(k, j, i - 1)],
                               q[IDX3(k, j, i)], q[IDX3(k, j, i + 1)], vel);
            else
                fh = pd_flux5(q[IDX3(k, j, i - 3)], q[IDX3(k, j, i - 2)],
                              q[IDX3(k, j, i - 1)], q[IDX3(k, j, i)],
                              q[IDX3(k, j, i + 1)], q[IDX3(k, j, i + 2)], vel);
            fxl[I3(k, j, i, ny, nx + 1)] = fl;
            fxc[I3(k, j, i, ny, nx + 1)] = fh - fl;
        } else {
            real vel = ru[I3(k, j, i, ny, nx + 1)];
            int i0 = pd_periodic(i, nx), im1 = pd_periodic(i - 1, nx);
            real muf = c1k * 0.5f * (mut[(size_t)j * nx + i0] + mut[(size_t)j * nx + im1]) + c2k;
            real dxp = has_msf ? (dx * 2.0f / (msft[(size_t)j * nx + i0] + msft[(size_t)j * nx + im1])) : dx;
            real mdx = muf * dxp;
            real cr = (vel * dt) / mdx;
            real fl = (mdx * inv_dt) * flux_upwind(q0[IDX3(k, j, im1)], q0[IDX3(k, j, i0)], cr);
            real fh = pd_flux5(q[IDX3(k, j, pd_periodic(i - 3, nx))],
                               q[IDX3(k, j, pd_periodic(i - 2, nx))],
                               q[IDX3(k, j, im1)], q[IDX3(k, j, i0)],
                               q[IDX3(k, j, pd_periodic(i + 1, nx))],
                               q[IDX3(k, j, pd_periodic(i + 2, nx))], vel);
            fxl[I3(k, j, i, ny, nx + 1)] = fl;
            fxc[I3(k, j, i, ny, nx + 1)] = fh - fl;
        }
    }
    if (i < nx && k < nz) {
        if (open_y && (j == 0 || j == ny)) {
            fyl[I3(k, j, i, ny + 1, nx)] = 0.0f;
            fyc[I3(k, j, i, ny + 1, nx)] = 0.0f;
        } else if (open_y) {
            real vel = rv[I3(k, j, i, ny + 1, nx)];
            real muf = c1k * 0.5f * (mut[(size_t)j * nx + i] + mut[(size_t)(j - 1) * nx + i]) + c2k;
            real dyp = has_msf ? (dy * 2.0f / (msft[(size_t)j * nx + i] + msft[(size_t)(j - 1) * nx + i])) : dy;
            real mdy = muf * dyp;
            real cr = (vel * dt) / mdy;
            real fl = (mdy * inv_dt) * flux_upwind(q0[IDX3(k, j - 1, i)], q0[IDX3(k, j, i)], cr);
            int d = min(j, ny - j);
            real fh;
            if (d == 1)
                fh = 0.5f * vel * (q[IDX3(k, j, i)] + q[IDX3(k, j - 1, i)]);
            else if (d == 2)
                fh = pd_flux3h(q[IDX3(k, j - 2, i)], q[IDX3(k, j - 1, i)],
                               q[IDX3(k, j, i)], q[IDX3(k, j + 1, i)], vel);
            else
                fh = pd_flux5(q[IDX3(k, j - 3, i)], q[IDX3(k, j - 2, i)],
                              q[IDX3(k, j - 1, i)], q[IDX3(k, j, i)],
                              q[IDX3(k, j + 1, i)], q[IDX3(k, j + 2, i)], vel);
            fyl[I3(k, j, i, ny + 1, nx)] = fl;
            fyc[I3(k, j, i, ny + 1, nx)] = fh - fl;
        } else {
            real vel = rv[I3(k, j, i, ny + 1, nx)];
            int j0 = pd_periodic(j, ny), jm1 = pd_periodic(j - 1, ny);
            real muf = c1k * 0.5f * (mut[(size_t)j0 * nx + i] + mut[(size_t)jm1 * nx + i]) + c2k;
            real dyp = has_msf ? (dy * 2.0f / (msft[(size_t)j0 * nx + i] + msft[(size_t)jm1 * nx + i])) : dy;
            real mdy = muf * dyp;
            real cr = (vel * dt) / mdy;
            real fl = (mdy * inv_dt) * flux_upwind(q0[IDX3(k, jm1, i)], q0[IDX3(k, j0, i)], cr);
            real fh = pd_flux5(q[IDX3(k, pd_periodic(j - 3, ny), i)],
                               q[IDX3(k, pd_periodic(j - 2, ny), i)],
                               q[IDX3(k, jm1, i)], q[IDX3(k, j0, i)],
                               q[IDX3(k, pd_periodic(j + 1, ny), i)],
                               q[IDX3(k, pd_periodic(j + 2, ny), i)], vel);
            fyl[I3(k, j, i, ny + 1, nx)] = fl;
            fyc[I3(k, j, i, ny + 1, nx)] = fh - fl;
        }
    }
    if (i < nx && j < ny) {
        real fl = 0.0f, fc = 0.0f;
        if (k > 0 && k < nz) {
            real vel = rw[IDX3(k, j, i)];
            real dz = 2.0f / (rdnw[k] + rdnw[k - 1]);
            real muf = c1k * mut[(size_t)j * nx + i] + c2k;
            real mdz = muf * dz;
            real cr = (vel * dt) / mdz;
            fl = (mdz * inv_dt) * flux_upwind(q0[IDX3(k - 1, j, i)], q0[IDX3(k, j, i)], cr);
            fc = pd_zface_half(q, vel, k, j, i, nz, ny, nx, fnm, fnp, vorder) - fl;
        }
        fzl[IDX3(k, j, i)] = fl;
        fzc[IDX3(k, j, i)] = fc;
    }
}

extern "C" __global__
void pd_scale_phlow_2d(const real* __restrict__ q0,
                       const real* __restrict__ mu_old,
                       const real* __restrict__ fxl, const real* __restrict__ fxc,
                       const real* __restrict__ fyl, const real* __restrict__ fyc,
                       const real* __restrict__ fzl, const real* __restrict__ fzc,
                       const real* __restrict__ c1h, const real* __restrict__ c2h,
                       const real* __restrict__ rdnw, const real* __restrict__ msft,
                       real dx_inv, real dy_inv, real dt,
                       real* __restrict__ sc_out,
                       real* __restrict__ divlow_out,
                       int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    size_t idx = IDX3(k, j, i);
    size_t col = (size_t)j * nx + i;
    real m = has_msf ? msft[col] : 1.0f;

    real dz_l = rdnw[k] * (fzl[IDX3(k + 1, j, i)] - fzl[idx]);
    real dx_l = (!open_x || (i >= 1 && i <= nx - 2))
              ? (dx_inv * (fxl[I3(k, j, i + 1, ny, nx + 1)] - fxl[I3(k, j, i, ny, nx + 1)])) : 0.0f;
    real dy_l = (!open_y || (j >= 1 && j <= ny - 2))
              ? (dy_inv * (fyl[I3(k, j + 1, i, ny + 1, nx)] - fyl[I3(k, j, i, ny + 1, nx)])) : 0.0f;
    divlow_out[idx] = -dz_l - m * (dx_l + dy_l);

    if ((open_x && (i == 0 || i == nx - 1)) || (open_y && (j == 0 || j == ny - 1))) {
        sc_out[idx] = 1.0f;
        return;
    }
    real chm0 = c1h[k] * mu_old[col] + c2h[k];
    real ph_low, fo;
    if (has_msf) {
        real m2 = m * m;
        ph_low = chm0 * q0[idx] - dt * (m2 * (dx_l + dy_l) + m * dz_l);
        fo = dt * (m2 * (dx_inv * (fmaxf(0.0f, fxc[I3(k, j, i + 1, ny, nx + 1)])
                                 - fminf(0.0f, fxc[I3(k, j, i, ny, nx + 1)]))
                       + dy_inv * (fmaxf(0.0f, fyc[I3(k, j + 1, i, ny + 1, nx)])
                                 - fminf(0.0f, fyc[I3(k, j, i, ny + 1, nx)])))
                 + m * rdnw[k] * (fminf(0.0f, fzc[IDX3(k + 1, j, i)])
                                - fmaxf(0.0f, fzc[idx])));
    } else {
        ph_low = chm0 * q0[idx] - dt * (dx_l + dy_l + dz_l);
        fo = dt * (dx_inv * (fmaxf(0.0f, fxc[I3(k, j, i + 1, ny, nx + 1)])
                           - fminf(0.0f, fxc[I3(k, j, i, ny, nx + 1)]))
                 + dy_inv * (fmaxf(0.0f, fyc[I3(k, j + 1, i, ny + 1, nx)])
                           - fminf(0.0f, fyc[I3(k, j, i, ny + 1, nx)]))
                 + rdnw[k] * (fminf(0.0f, fzc[IDX3(k + 1, j, i)])
                            - fmaxf(0.0f, fzc[idx])));
    }
    sc_out[idx] = (fo > ph_low) ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
}

extern "C" __global__
void pd_apply_divlow_2d(const real* __restrict__ q0,
                        const real* __restrict__ mu_old,
                        const real* __restrict__ mu_new,
                        const real* __restrict__ sc_arr,
                        const real* __restrict__ divlow,
                        const real* __restrict__ fxc,
                        const real* __restrict__ fyc,
                        const real* __restrict__ fzc,
                        const real* __restrict__ c1h, const real* __restrict__ c2h,
                        const real* __restrict__ rdnw, const real* __restrict__ msft,
                        real dx_inv, real dy_inv, real dt,
                        real* __restrict__ q_out,
                        int nz, int ny, int nx, int has_msf,
                        int open_x, int open_y, int spec_zone)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    size_t idx = IDX3(k, j, i);
    size_t col = (size_t)j * nx + i;
    real t = 0.0f;

    bool in_spec = (spec_zone > 0) && (i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone);
    if (!in_spec) {
        real sc = sc_arr[idx];
        int im = open_x ? max(0, i - 1) : pd_periodic(i - 1, nx);
        int ip = open_x ? min(nx - 1, i + 1) : pd_periodic(i + 1, nx);
        int jm = open_y ? max(0, j - 1) : pd_periodic(j - 1, ny);
        int jp = open_y ? min(ny - 1, j + 1) : pd_periodic(j + 1, ny);
        int km = max(0, k - 1);
        int kp = min(nz - 1, k + 1);

        real fxc_l = fxc[I3(k, j, i, ny, nx + 1)];
        real sx_l = (fxc_l > 0.0f) ? sc_arr[IDX3(k, j, im)] : ((fxc_l < 0.0f) ? sc : 1.0f);
        real fxc_r = fxc[I3(k, j, i + 1, ny, nx + 1)];
        real sx_r = (fxc_r > 0.0f) ? sc : ((fxc_r < 0.0f) ? sc_arr[IDX3(k, j, ip)] : 1.0f);

        real fyc_l = fyc[I3(k, j, i, ny + 1, nx)];
        real sy_l = (fyc_l > 0.0f) ? sc_arr[IDX3(k, jm, i)] : ((fyc_l < 0.0f) ? sc : 1.0f);
        real fyc_r = fyc[I3(k, j + 1, i, ny + 1, nx)];
        real sy_r = (fyc_r > 0.0f) ? sc : ((fyc_r < 0.0f) ? sc_arr[IDX3(k, jp, i)] : 1.0f);

        real fzc_b = fzc[idx];
        real sz_b = (fzc_b > 0.0f) ? sc : ((fzc_b < 0.0f) ? sc_arr[IDX3(km, j, i)] : 1.0f);
        real fzc_t = fzc[IDX3(k + 1, j, i)];
        real sz_t = (fzc_t < 0.0f) ? sc : ((fzc_t > 0.0f) ? sc_arr[IDX3(kp, j, i)] : 1.0f);

        real m = has_msf ? msft[col] : 1.0f;
        t = divlow[idx] - rdnw[k] * (sz_t * fzc_t - sz_b * fzc_b);
        if (!open_x || (i >= 1 && i <= nx - 2))
            t += -m * dx_inv * (sx_r * fxc_r - sx_l * fxc_l);
        if (!open_y || (j >= 1 && j <= ny - 2))
            t += -m * dy_inv * (sy_r * fyc_r - sy_l * fyc_l);
        if (has_msf) t = __fmul_rn(t, m);
    }

    real chm0 = __fadd_rn(__fmul_rn(c1h[k], mu_old[col]), c2h[k]);
    real chm  = __fadd_rn(__fmul_rn(c1h[k], mu_new[col]), c2h[k]);
    real v = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, q0[idx]), __fmul_rn(dt, t)), chm);
    q_out[idx] = isnan(v) ? v : (v > 0.0f ? v : 0.0f);
}
