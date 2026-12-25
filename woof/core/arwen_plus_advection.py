"""WOOF-ArWen+'s momentum and theta advection (``ARWEN_PLUS=1``): experimental, opt-in, off by default.

The four slow advection launches of a Runge-Kutta stage (theta, u, v, w) in two: theta and w share the mass
fluxes they read, u and v share theirs, and each vertical face flux is carried up the column instead of computed
twice.  Fifth order in the horizontal, third or fifth in the vertical, on a domain with specified boundaries; any
other configuration takes the ordinary launches.
"""
from __future__ import annotations

from functools import lru_cache

import cupy as cp
import numpy as np

from woof.core import arwen_plus
from woof.core.state import DTYPE
from woof.grid_requirements import FIFTH_ORDER_STENCIL_AXIS

PART = "ARWEN_PLUS_ADVECTION"

_KERNELS = r"""
typedef float real;

__device__ __forceinline__
real shfl_flux5(real qm3, real qm2, real qm1, real q0, real qp1, real qp2, real vel) {
    return (vel * (37.0f * (q0 + qm1) - 8.0f * (qp1 + qm2) + (qp2 + qm3))
          - fabsf(vel) * (10.0f * (q0 - qm1) - 5.0f * (qp1 - qm2) + (qp2 - qm3)))
           * 0.01666666753590107f;
}

__device__ __forceinline__
real shfl_flux3h(real qm2, real qm1, real q0, real qp1, real vel) {
    return (vel * (7.0f * (q0 + qm1) - (qp1 + qm2))
          - fabsf(vel) * (3.0f * (q0 - qm1) - (qp1 - qm2)))
           * 0.0833333358168602f;
}

__device__ __forceinline__
real v_flux3(real qm2, real qm1, real q0, real qp1, real vel) {
    return (vel * (7.0f * (q0 + qm1) - (qp1 + qm2))
          + fabsf(vel) * (3.0f * (q0 - qm1) - (qp1 - qm2)))
           * 0.0833333358168602f;
}

__device__ __forceinline__
real v_flux5(real qm3, real qm2, real qm1, real q0, real qp1, real qp2, real vel) {
    return (vel * (37.0f * (q0 + qm1) - 8.0f * (qp1 + qm2) + (qp2 + qm3))
          + fabsf(vel) * (10.0f * (q0 - qm1) - 5.0f * (qp1 - qm2) + (qp2 - qm3)))
           * 0.01666666753590107f;
}

__device__ __forceinline__
real xface_open_s(const real* __restrict__ q, real vel, int k, int j, int f, int nx, int nys, int nxs) {
    if (f == 0 || f == nx) return 0.0f;
    int d = min(f, nx - f);
    int base = (k * nys + j) * nxs + f;
    if (d == 1) return 0.5f * vel * (q[base] + q[base - 1]);
    if (d == 2) return shfl_flux3h(q[base - 2], q[base - 1], q[base], q[base + 1], vel);
    return shfl_flux5(q[base - 3], q[base - 2], q[base - 1], q[base], q[base + 1], q[base + 2], vel);
}

__device__ __forceinline__
real yface_open_s(const real* __restrict__ q, real vel, int k, int g, int i, int ny, int nys, int nxs) {
    if (g == 0 || g == ny) return 0.0f;
    int d = min(g, ny - g);
    int base = (k * nys + g) * nxs + i;
    if (d == 1) return 0.5f * vel * (q[base] + q[base - nxs]);
    if (d == 2) return shfl_flux3h(q[base - 2 * nxs], q[base - nxs], q[base], q[base + nxs], vel);
    return shfl_flux5(q[base - 3 * nxs], q[base - 2 * nxs], q[base - nxs], q[base], q[base + nxs], q[base + 2 * nxs], vel);
}

__device__ __forceinline__
real zface_half_s(const real* __restrict__ q, real vel, int kf, int j, int i,
                  int nz, int nys, int nxs,
                  const real* __restrict__ fnm, const real* __restrict__ fnp, int vorder) {
    if (kf == 0 || kf == nz) return 0.0f;
    int stride = nys * nxs;
    int base = kf * stride + j * nxs + i;
    if (vorder == 2 || kf == 1 || kf == nz - 1)
        return vel * (fnm[kf] * q[base] + fnp[kf] * q[base - stride]);
    if (vorder == 5 && kf >= 3 && kf <= nz - 3)
        return v_flux5(q[base - 3 * stride], q[base - 2 * stride], q[base - stride],
                       q[base], q[base + stride], q[base + 2 * stride], vel);
    return v_flux3(q[base - 2 * stride], q[base - stride], q[base], q[base + stride], vel);
}

__device__ __forceinline__
real u_xface_mass(const real* __restrict__ u, real velx, int k, int j, int m, int nx, int ny) {
    int nxs = nx + 1;
    int base = (k * ny + j) * nxs + m;
    int d = min(m, nx - 1 - m);
    if (d == 0) {
        real qa = u[base];
        real qb = u[base + 1];
        if (m == 0) { if (qb < 0.0f) qa = qb; }
        else        { if (qa > 0.0f) qb = qa; }
        return 0.5f * velx * (qa + qb);
    }
    if (d == 1) return shfl_flux3h(u[base - 1], u[base], u[base + 1], u[base + 2], velx);
    return shfl_flux5(u[base - 2], u[base - 1], u[base], u[base + 1], u[base + 2], u[base + 3], velx);
}

__device__ __forceinline__
real v_yface_mass(const real* __restrict__ v, real vely, int k, int m, int i, int ny, int nx) {
    int nys = ny + 1;
    int base = (k * nys + m) * nx + i;
    int d = min(m, ny - 1 - m);
    if (d == 0) {
        real qa = v[base];
        real qb = v[base + nx];
        if (m == 0) { if (qb < 0.0f) qa = qb; }
        else        { if (qa > 0.0f) qb = qa; }
        return 0.5f * vely * (qa + qb);
    }
    if (d == 1) return shfl_flux3h(v[base - nx], v[base], v[base + nx], v[base + 2 * nx], vely);
    return shfl_flux5(v[base - 2 * nx], v[base - nx], v[base], v[base + nx], v[base + 2 * nx], v[base + 3 * nx], vely);
}

__device__ __forceinline__
real zface_w_mass(const real* __restrict__ w, real velz, int m, int j, int i, int nz, int ny, int nx, int vorder) {
    int s = ny * nx;
    int base = m * s + j * nx + i;
    if (m == 0 || m == nz - 1) return 0.5f * velz * (w[base] + w[base + s]);
    if (vorder == 5 && m >= 2 && m <= nz - 3)
        return v_flux5(w[base - 2 * s], w[base - s], w[base], w[base + s], w[base + 2 * s], w[base + 3 * s], velz);
    return v_flux3(w[base - s], w[base], w[base + s], w[base + 2 * s], velz);
}

// Kernel A: Fused theta + w on mass grid
extern "C" __global__ __launch_bounds__(256, 3)
void advect_th_w_kmarch(
    const real* __restrict__ th, const real* __restrict__ w,
    const real* __restrict__ ru, const real* __restrict__ rv, const real* __restrict__ rw,
    real* __restrict__ rth_t, real* __restrict__ rw_t,
    const real* __restrict__ rdnw, const real* __restrict__ rdn,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ msft,
    real dx_inv, real dy_inv,
    int nz, int ny, int nx, int has_msf, int vsca, int z_chunks)
{
    __shared__ real sy[9][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx;
    int j = blockIdx.y * 8 + ty;
    int cz = blockIdx.z;
    int chunk = (nz + z_chunks - 1) / z_chunks;
    int k0 = cz * chunk;
    int k1 = min(nz, k0 + chunk);
    if (k0 >= nz) return;

    int ncol = ny * nx;
    bool in_x = (i < nx), in_y = (j < ny), active = (in_x && in_y);
    bool in_x_int = (i >= 1 && i <= nx - 2);
    bool in_y_int = (j >= 1 && j <= ny - 2);
    bool has_y_bot = (active && j >= 1 && j <= ny - 1);
    bool has_y_top = (ty == 7 && in_x && (j + 1) >= 1 && (j + 1) <= ny - 1);
    bool has_x_l   = (active && i >= 1 && i <= nx - 1);
    bool has_x_r   = (tx == 31 && active && (i + 1) <= nx - 1);

    int col = active ? (j * nx + i) : 0;
    real m = (active && has_msf) ? msft[col] : 1.0f;

    real ru0_prev = 0.0f, ru1_prev = 0.0f, rv0_prev = 0.0f, rv1_prev = 0.0f;
    if (k0 > 0) {
        int km = k0 - 1;
        if (has_x_l) ru0_prev = ru[(km * ny + j) * (nx + 1) + i];
        if (has_x_r) ru1_prev = ru[(km * ny + j) * (nx + 1) + i + 1];
        if (has_y_bot) rv0_prev = rv[(km * (ny + 1) + j) * nx + i];
        if (has_y_top) rv1_prev = rv[(km * (ny + 1) + j + 1) * nx + i];
    }
    real rw_k   = active ? rw[k0 * ncol + col] : 0.0f;
    real rw_km1 = (active && k0 > 0) ? rw[(k0 - 1) * ncol + col] : 0.0f;
    real fz_th_prev = 0.0f, fz_w_prev = 0.0f;

    for (int k = k0; k < k1; ++k) {
        int idx = k * ncol + col;
        real ru0 = has_x_l ? ru[(k * ny + j) * (nx + 1) + i] : 0.0f;
        real ru1 = has_x_r ? ru[(k * ny + j) * (nx + 1) + i + 1] : 0.0f;
        real rv0 = has_y_bot ? rv[(k * (ny + 1) + j) * nx + i] : 0.0f;
        real rv1 = has_y_top ? rv[(k * (ny + 1) + j + 1) * nx + i] : 0.0f;
        real rw_kp1 = active ? rw[idx + ncol] : 0.0f;

        // 1. THETA
        real fy_b = has_y_bot ? yface_open_s(th, rv0, k, j, i, ny, ny, nx) : 0.0f;
        sy[ty][tx] = fy_b;
        if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(th, rv1, k, j + 1, i, ny, ny, nx) : 0.0f;
        __syncthreads();

        real fx_l = has_x_l ? xface_open_s(th, ru0, k, j, i, nx, ny, nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu, fx_l, 1);
        if (has_x_r) fx_r = xface_open_s(th, ru1, k, j, i + 1, nx, ny, nx);

        if (active) {
            real th_h = 0.0f;
            if (in_x_int) th_h += -(fx_r - fx_l) * dx_inv;
            if (in_y_int) th_h += -(sy[ty + 1][tx] - fy_b) * dy_inv;
            real fz0 = (k == k0) ? zface_half_s(th, rw_k, k, j, i, nz, ny, nx, fnm, fnp, vsca) : fz_th_prev;
            real fz1 = zface_half_s(th, rw_kp1, k + 1, j, i, nz, ny, nx, fnm, fnp, vsca);
            fz_th_prev = fz1;
            rth_t[idx] += (has_msf ? m * th_h : th_h) - (fz1 - fz0) * rdnw[k];
        }
        __syncthreads();

        // 2. W (at w-level k >= 1, reusing ru/rv/rw)
        if (k >= 1) {
            real fm = fnm[k], fp = fnp[k];
            real rvw0 = fm * rv0 + fp * rv0_prev;
            real rvw1 = fm * rv1 + fp * rv1_prev;
            real ruw0 = fm * ru0 + fp * ru0_prev;
            real ruw1 = fm * ru1 + fp * ru1_prev;

            real wfy_b = has_y_bot ? yface_open_s(w, rvw0, k, j, i, ny, ny, nx) : 0.0f;
            sy[ty][tx] = wfy_b;
            if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(w, rvw1, k, j + 1, i, ny, ny, nx) : 0.0f;
            __syncthreads();

            real wfx_l = has_x_l ? xface_open_s(w, ruw0, k, j, i, nx, ny, nx) : 0.0f;
            real wfx_r = __shfl_down_sync(0xffffffffu, wfx_l, 1);
            if (has_x_r) wfx_r = xface_open_s(w, ruw1, k, j, i + 1, nx, ny, nx);

            if (active) {
                real wh = 0.0f;
                if (in_x_int) wh += -(wfx_r - wfx_l) * dx_inv;
                if (in_y_int) wh += -(sy[ty + 1][tx] - wfy_b) * dy_inv;
                real fz0;
                if (k == k0 || k == 1) {
                    real velz0 = 0.5f * (rw_km1 + rw_k);
                    fz0 = zface_w_mass(w, velz0, k - 1, j, i, nz, ny, nx, vsca);
                } else {
                    fz0 = fz_w_prev;
                }
                real velz1 = 0.5f * (rw_k + rw_kp1);
                real fz1 = zface_w_mass(w, velz1, k, j, i, nz, ny, nx, vsca);
                fz_w_prev = fz1;
                rw_t[idx] += (has_msf ? m * wh : wh) - (fz1 - fz0) * rdn[k];
            }
            __syncthreads();
        }

        ru0_prev = ru0; ru1_prev = ru1;
        rv0_prev = rv0; rv1_prev = rv1;
        rw_km1 = rw_k; rw_k = rw_kp1;
    }

    // Top lid k == nz for w (handled by last Z-chunk)
    if (k1 == nz && nz >= 2) {
        real c0 = 2.0f - fnm[nz - 1], c1 = fnp[nz - 1];
        int k2 = nz - 2;
        real rvw0 = has_y_bot ? (c0 * rv0_prev - c1 * rv[(k2 * (ny + 1) + j) * nx + i]) : 0.0f;
        real rvw1 = has_y_top ? (c0 * rv1_prev - c1 * rv[(k2 * (ny + 1) + j + 1) * nx + i]) : 0.0f;
        real ruw0 = has_x_l   ? (c0 * ru0_prev - c1 * ru[(k2 * ny + j) * (nx + 1) + i]) : 0.0f;
        real ruw1 = has_x_r   ? (c0 * ru1_prev - c1 * ru[(k2 * ny + j) * (nx + 1) + i + 1]) : 0.0f;

        real wfy_b = has_y_bot ? yface_open_s(w, rvw0, nz, j, i, ny, ny, nx) : 0.0f;
        sy[ty][tx] = wfy_b;
        if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(w, rvw1, nz, j + 1, i, ny, ny, nx) : 0.0f;
        __syncthreads();

        real wfx_l = has_x_l ? xface_open_s(w, ruw0, nz, j, i, nx, ny, nx) : 0.0f;
        real wfx_r = __shfl_down_sync(0xffffffffu, wfx_l, 1);
        if (has_x_r) wfx_r = xface_open_s(w, ruw1, nz, j, i + 1, nx, ny, nx);

        if (active) {
            real wh = 0.0f;
            if (in_x_int) wh += -(wfx_r - wfx_l) * dx_inv;
            if (in_y_int) wh += -(sy[ty + 1][tx] - wfy_b) * dy_inv;
            int idx_top = nz * ncol + col;
            real top_flux = 0.25f * (rw_k + rw_km1) * (w[idx_top] + w[idx_top - ncol]);
            rw_t[idx_top] += (has_msf ? m * wh : wh) + 2.0f * rdn[nz - 1] * top_flux;
        }
    }
}

// Kernel B: Fused u + v momentum advection
extern "C" __global__ __launch_bounds__(256, 3)
void advect_u_v_kmarch(
    const real* __restrict__ u, const real* __restrict__ v,
    const real* __restrict__ ru, const real* __restrict__ rv, const real* __restrict__ rw,
    real* __restrict__ ru_t, real* __restrict__ rv_t,
    const real* __restrict__ rdnw, const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ msfu, const real* __restrict__ msfv,
    real dx_inv, real dy_inv,
    int nz, int ny, int nx, int has_msf, int vmom, int z_chunks)
{
    __shared__ real sy[9][32];
    __shared__ real s_ru[9][33];
    __shared__ real s_rv[9][33];

    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx;
    int j = blockIdx.y * 8 + ty;
    int cz = blockIdx.z;
    int chunk = (nz + z_chunks - 1) / z_chunks;
    int k0 = cz * chunk;
    int k1 = min(nz, k0 + chunk);
    if (k0 >= nz) return;

    int nxs = nx + 1, nys = ny + 1;
    bool in_x = (i < nx), in_y = (j < ny), active = (in_x && in_y);
    bool u_active = (active && i >= 1);
    bool v_active = (active && j >= 1);
    bool in_x_int = (i >= 1 && i <= nx - 2);
    bool in_y_int = (j >= 1 && j <= ny - 2);

    real mu_s = (u_active && has_msf) ? msfu[j * nxs + i] : 1.0f;
    real mv_s = (v_active && has_msf) ? msfv[j * nx + i]  : 1.0f;

    real fz_u_prev = 0.0f, fz_v_prev = 0.0f;
    for (int k = k0; k < k1; ++k) {
        // The east face column (i == nx) and the north face row (j == ny) are loaded by the threads that sit on
        // them: the last interior u column and v row read them when nx is not a multiple of 32 or ny of 8.
        if (j < ny && i <= nx) {
            s_ru[ty + 1][tx] = ru[(k * ny + j) * nxs + i];
            if (tx == 31 && i + 1 <= nx) s_ru[ty + 1][32] = ru[(k * ny + j) * nxs + i + 1];
            if (ty == 0) {
                int jm = max(0, j - 1);
                s_ru[0][tx] = ru[(k * ny + jm) * nxs + i];
                if (tx == 31 && i + 1 <= nx) s_ru[0][32] = ru[(k * ny + jm) * nxs + i + 1];
            }
        }
        if (i < nx && j <= ny) {
            s_rv[ty][tx + 1] = rv[(k * nys + j) * nx + i];
            if (tx == 0) s_rv[ty][0] = rv[(k * nys + j) * nx + max(0, i - 1)];
            if (ty == 7 && j + 1 <= ny) {
                s_rv[8][tx + 1] = rv[(k * nys + j + 1) * nx + i];
                if (tx == 0) s_rv[8][0] = rv[(k * nys + j + 1) * nx + max(0, i - 1)];
            }
        }
        __syncthreads();

        real rdnw_k = rdnw[k];

        // 1. U ADVECTION (active i in 1..nx-1, j in 0..ny-1)
        real fx_u_r = 0.0f;
        if (active) {
            real velx = 0.5f * (s_ru[ty + 1][tx] + s_ru[ty + 1][tx + 1]);
            fx_u_r = u_xface_mass(u, velx, k, j, i, nx, ny);
        }
        real fx_u_l = __shfl_up_sync(0xffffffffu, fx_u_r, 1);
        if (tx == 0 && u_active) {
            real velx_l = 0.5f * (ru[(k * ny + j) * nxs + i - 1] + s_ru[ty + 1][0]);
            fx_u_l = u_xface_mass(u, velx_l, k, j, i - 1, nx, ny);
        }

        real fy_u_b = 0.0f;
        if (u_active && j >= 1) {
            real vely = 0.5f * (s_rv[ty][tx] + s_rv[ty][tx + 1]);
            fy_u_b = yface_open_s(u, vely, k, j, i, ny, ny, nxs);
        }
        sy[ty][tx] = fy_u_b;
        if (ty == 7) {
            real fy_u_t = 0.0f;
            if (u_active && j + 1 <= ny - 1) {
                real vely = 0.5f * (s_rv[8][tx] + s_rv[8][tx + 1]);
                fy_u_t = yface_open_s(u, vely, k, j + 1, i, ny, ny, nxs);
            }
            sy[8][tx] = fy_u_t;
        }
        __syncthreads();

        if (u_active) {
            real th_u = -(fx_u_r - fx_u_l) * dx_inv;
            if (in_y_int) th_u += -(sy[ty + 1][tx] - fy_u_b) * dy_inv;
            real fz0;
            if (k == k0) {
                real velz0 = 0.5f * (rw[(k * ny + j) * nx + i - 1] + rw[(k * ny + j) * nx + i]);
                fz0 = zface_half_s(u, velz0, k, j, i, nz, ny, nxs, fnm, fnp, vmom);
            } else {
                fz0 = fz_u_prev;
            }
            real velz1 = 0.5f * (rw[((k + 1) * ny + j) * nx + i - 1] + rw[((k + 1) * ny + j) * nx + i]);
            real fz1 = zface_half_s(u, velz1, k + 1, j, i, nz, ny, nxs, fnm, fnp, vmom);
            fz_u_prev = fz1;
            ru_t[(k * ny + j) * nxs + i] += (has_msf ? mu_s * th_u : th_u) - (fz1 - fz0) * rdnw_k;
        }
        __syncthreads();

        // 2. V ADVECTION (active i in 0..nx-1, j in 1..ny-1)
        real fy_v_t = 0.0f;
        if (active) {
            real vely = 0.5f * (s_rv[ty][tx + 1] + s_rv[ty + 1][tx + 1]);
            fy_v_t = v_yface_mass(v, vely, k, j, i, ny, nx);
        }
        sy[ty + 1][tx] = fy_v_t;
        if (ty == 0) {
            real fy_v_b = 0.0f;
            if (v_active) {
                real vely_b = 0.5f * (rv[(k * nys + j - 1) * nx + i] + s_rv[0][tx + 1]);
                fy_v_b = v_yface_mass(v, vely_b, k, j - 1, i, ny, nx);
            }
            sy[0][tx] = fy_v_b;
        }
        __syncthreads();

        real fx_v_l = 0.0f;
        if (v_active && i >= 1) {
            real velx = 0.5f * (s_ru[ty][tx] + s_ru[ty + 1][tx]);
            fx_v_l = xface_open_s(v, velx, k, j, i, nx, nys, nx);
        }
        real fx_v_r = __shfl_down_sync(0xffffffffu, fx_v_l, 1);
        if (tx == 31 && v_active && i + 1 <= nx - 1) {
            real velx = 0.5f * (s_ru[ty][32] + s_ru[ty + 1][32]);
            fx_v_r = xface_open_s(v, velx, k, j, i + 1, nx, nys, nx);
        }

        if (v_active) {
            real th_v = -(fy_v_t - sy[ty][tx]) * dy_inv;
            if (in_x_int) th_v += -(fx_v_r - fx_v_l) * dx_inv;
            real fz0;
            if (k == k0) {
                real velz0 = 0.5f * (rw[(k * ny + j - 1) * nx + i] + rw[(k * ny + j) * nx + i]);
                fz0 = zface_half_s(v, velz0, k, j, i, nz, nys, nx, fnm, fnp, vmom);
            } else {
                fz0 = fz_v_prev;
            }
            real velz1 = 0.5f * (rw[((k + 1) * ny + j - 1) * nx + i] + rw[((k + 1) * ny + j) * nx + i]);
            real fz1 = zface_half_s(v, velz1, k + 1, j, i, nz, nys, nx, fnm, fnp, vmom);
            fz_v_prev = fz1;
            rv_t[(k * nys + j) * nx + i] += (has_msf ? mv_s * th_v : th_v) - (fz1 - fz0) * rdnw_k;
        }
        __syncthreads();
    }
}
"""


@lru_cache(maxsize=16)
def _kernels(device: int):
    module = cp.RawModule(code=_KERNELS, options=("-fmad=false", "-std=c++14"))
    module.compile()
    from woof.certify.kernel_manifest import record_module
    record_module("woof.core.arwen_plus_advection:kmarch", source=_KERNELS,
                  options=("-fmad=false", "-std=c++14"), module=module)
    return module.get_function("advect_th_w_kmarch"), module.get_function("advect_u_v_kmarch")


def launch(state, cfg, theta, ru, rv, ww, *, specified: bool, vsca: int, vmom: int, h_sca: int, h_mom: int,
           weno: bool, theta_offset: bool) -> bool:
    """Add the stage's theta, u, v and w advection; False when the ordinary launches must."""
    if not arwen_plus.on(PART, cfg):
        return False
    # These kernels have no backward tier: a negative step (the digital
    # filter's backward pass) takes the ordinary launchers, which carry WRF's
    # sign(1,time_step) on the upwind dissipation (woof.core.advection).
    from woof.core.regional_speed import note_slow_path
    if float(cfg.dt) < 0:
        note_slow_path(PART, "a negative step (the digital filter's backward pass)")
        return False
    nz, ny, nx = state.p.shape
    if (weno or theta_offset or not specified or h_sca != 5 or h_mom != 5 or vsca not in (3, 5)
            or vmom not in (3, 5) or nz < 2 or min(nx, ny) < FIFTH_ORDER_STENCIL_AXIS
            or nz * (ny + 1) * (nx + 1) >= (1 << 30)):   # the kernels index with 32-bit words
        note_slow_path(PART, f"its kernels hold specified boundaries, fifth-order horizontal and third- or "
                             f"fifth-order vertical advection without WENO, and under 2^30 points (specified="
                             f"{specified}, orders {h_mom}/{h_sca} and {vmom}/{vsca}, weno={weno}, "
                             f"theta_offset={theta_offset}, {nx} x {ny} x {nz})")
        return False
    theta_w, u_v = _kernels(int(cp.cuda.Device().id))
    i32 = np.int32
    chunks = min(7, nz)
    grid, block = ((nx + 31) // 32, (ny + 7) // 8, chunks), (32, 8, 1)
    dx_inv, dy_inv = DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy)
    size, has_msf = (i32(nz), i32(ny), i32(nx)), i32(1 if state.has_msf else 0)
    theta_w(grid, block, (theta, state.w, ru, rv, ww, state.rth_t, state.rw_t, state.rdnw, state.rdn, state.fnm,
                          state.fnp, state.msft, dx_inv, dy_inv, *size, has_msf, i32(vsca), i32(chunks)))
    u_v(grid, block, (state.u, state.v, ru, rv, ww, state.ru_t, state.rv_t, state.rdnw, state.fnm, state.fnp,
                      state.msfu, state.msfv, dx_inv, dy_inv, *size, has_msf, i32(vmom), i32(chunks)))
    return True
