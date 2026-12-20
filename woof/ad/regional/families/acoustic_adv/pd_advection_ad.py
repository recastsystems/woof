# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""adjoint & JVP for pd_advection.cu kernels:
  - pd_fluxes
  - pd_renorm_apply

bitwise deterministic (zero floating-point atomicAdd).
All reverse-mode arithmetic executes in FP64 and accumulates into float64 grads_in.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from woof.ad.regional.precision import W, load_unit

_CUDA_SRC = r"""
#define I3(k, j, i, ny, nx) ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))

static __device__ __forceinline__ int pwrap(int i, int n)
{
    int r = i % n;
    return r < 0 ? r + n : r;
}

static __device__ __forceinline__ double sgn_d(double v)
{
    return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
}

// ---- Flux operators matching pd_advection.cu ----
static __device__ __forceinline__
double pd_flux5_d(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (vel * c - fabs(vel) * d) * (1.0 / 60.0);
}
static __device__ __forceinline__
double pd_flux5_dvel(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (c - sgn_d(vel) * d) * (1.0 / 60.0);
}
static __device__ __forceinline__
double pd_flux5_dq(int slot, double vel)
{
    double a = fabs(vel);
    switch (slot) {
        case 0: return ( vel + a) * (1.0 / 60.0);
        case 1: return (-8.0 * vel - 5.0 * a) * (1.0 / 60.0);
        case 2: return ( 37.0 * vel + 10.0 * a) * (1.0 / 60.0);
        case 3: return ( 37.0 * vel - 10.0 * a) * (1.0 / 60.0);
        case 4: return (-8.0 * vel + 5.0 * a) * (1.0 / 60.0);
        case 5: return ( vel - a) * (1.0 / 60.0);
    }
    return 0.0;
}

static __device__ __forceinline__
double pd_flux5v_dvel(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (c + sgn_d(vel) * d) * (1.0 / 60.0);
}
static __device__ __forceinline__
double pd_flux5v_dq(int slot, double vel)
{
    double a = fabs(vel);
    switch (slot) {
        case 0: return ( vel - a) * (1.0 / 60.0);
        case 1: return (-8.0 * vel + 5.0 * a) * (1.0 / 60.0);
        case 2: return ( 37.0 * vel - 10.0 * a) * (1.0 / 60.0);
        case 3: return ( 37.0 * vel + 10.0 * a) * (1.0 / 60.0);
        case 4: return (-8.0 * vel - 5.0 * a) * (1.0 / 60.0);
        case 5: return ( vel + a) * (1.0 / 60.0);
    }
    return 0.0;
}

static __device__ __forceinline__
double pd_flux3h_dvel(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (c - sgn_d(vel) * d) * (1.0 / 12.0);
}
static __device__ __forceinline__
double pd_flux3h_dq(int slot, double vel)
{
    double a = fabs(vel);
    switch (slot) {
        case 0: return (-vel - a) * (1.0 / 12.0);
        case 1: return ( 7.0 * vel + 3.0 * a) * (1.0 / 12.0);
        case 2: return ( 7.0 * vel - 3.0 * a) * (1.0 / 12.0);
        case 3: return (-vel + a) * (1.0 / 12.0);
    }
    return 0.0;
}

static __device__ __forceinline__
double pd_flux3_dvel(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (c + sgn_d(vel) * d) * (1.0 / 12.0);
}
static __device__ __forceinline__
double pd_flux3_dq(int slot, double vel)
{
    double a = fabs(vel);
    switch (slot) {
        case 0: return (-vel + a) * (1.0 / 12.0);
        case 1: return ( 7.0 * vel - 3.0 * a) * (1.0 / 12.0);
        case 2: return ( 7.0 * vel + 3.0 * a) * (1.0 / 12.0);
        case 3: return (-vel - a) * (1.0 / 12.0);
    }
    return 0.0;
}

// flux_upwind(qm1, q0v, cr) = 0.5*fmin(1, cr+|cr|)*qm1 + 0.5*fmax(-1, cr-|cr|)*q0v
static __device__ __forceinline__
void flux_upwind_val_deriv(double qm1, double q0v, double cr,
                           double& val, double& d_qm1, double& d_q0v, double& d_cr)
{
    double a = cr + fabs(cr); // 2*cr if cr>0 else 0
    double b = cr - fabs(cr); // 2*cr if cr<0 else 0
    double p = fmin(1.0, a);
    double m = fmax(-1.0, b);
    val = 0.5 * p * qm1 + 0.5 * m * q0v;
    d_qm1 = 0.5 * p;
    d_q0v = 0.5 * m;
    double dp_dcr = (cr > 0.0 && a < 1.0) ? 2.0 : 0.0;
    double dm_dcr = (cr < 0.0 && b > -1.0) ? 2.0 : 0.0;
    d_cr = 0.5 * dp_dcr * qm1 + 0.5 * dm_dcr * q0v;
}

#ifdef AD_SINGLE
// fu - cr * d_cr: where the upwind flux is linear in the Courant number (both limits open) it is exactly zero, so
// the flux does not depend on the mass or the map factor.  Subtracted in single precision it left rounding there.
static __device__ __forceinline__
double flux_upwind_limited_part(double qm1, double q0v, double cr)
{
    double a = cr + fabs(cr), b = cr - fabs(cr);
    double p = (cr > 0.0 && a < 1.0) ? 0.0 : fmin(1.0, a);
    double m = (cr < 0.0 && b > -1.0) ? 0.0 : fmax(-1.0, b);
    return 0.5 * p * qm1 + 0.5 * m * q0v;
}
#endif

// High-order 1D face dF/dvel and dF/dq
static __device__ __forceinline__
double pd_hface_dvel(const float* __restrict__ q, size_t base, size_t stride,
                     int f, int n, int is_open, double vel)
{
    if (is_open) {
        if (f <= 0 || f >= n) return 0.0;
        int d = min(f, n - f);
        if (d == 1) {
            return 0.5 * ((double)q[base + (size_t)f * stride] + (double)q[base + (size_t)(f - 1) * stride]);
        } else if (d == 2) {
            return pd_flux3h_dvel(
                (double)q[base + (size_t)(f - 2) * stride],
                (double)q[base + (size_t)(f - 1) * stride],
                (double)q[base + (size_t)f * stride],
                (double)q[base + (size_t)(f + 1) * stride], vel);
        } else {
            return pd_flux5_dvel(
                (double)q[base + (size_t)(f - 3) * stride],
                (double)q[base + (size_t)(f - 2) * stride],
                (double)q[base + (size_t)(f - 1) * stride],
                (double)q[base + (size_t)f * stride],
                (double)q[base + (size_t)(f + 1) * stride],
                (double)q[base + (size_t)(f + 2) * stride], vel);
        }
    } else {
        return pd_flux5_dvel(
            (double)q[base + (size_t)pwrap(f - 3, n) * stride],
            (double)q[base + (size_t)pwrap(f - 2, n) * stride],
            (double)q[base + (size_t)pwrap(f - 1, n) * stride],
            (double)q[base + (size_t)pwrap(f,     n) * stride],
            (double)q[base + (size_t)pwrap(f + 1, n) * stride],
            (double)q[base + (size_t)pwrap(f + 2, n) * stride], vel);
    }
}

static __device__ __forceinline__
double pd_hface_dq_at(int f, int idx, int n, int is_open, double vel)
{
    if (is_open) {
        if (f <= 0 || f >= n) return 0.0;
        int d = min(f, n - f);
        if (d == 1) return (idx == f - 1 || idx == f) ? 0.5 * vel : 0.0;
        if (d == 2) {
            int s = idx - (f - 2);
            return (s >= 0 && s < 4) ? pd_flux3h_dq(s, vel) : 0.0;
        }
        int s = idx - (f - 3);
        return (s >= 0 && s < 6) ? pd_flux5_dq(s, vel) : 0.0;
    } else {
        double sum = 0.0;
        for (int s = 0; s < 6; ++s) if (pwrap(f - 3 + s, n) == idx) sum += pd_flux5_dq(s, vel);
        return sum;
    }
}

static __device__ __forceinline__
double pd_zface_dvel(const float* __restrict__ q, size_t col_off, size_t st,
                     int kf, int nz, double vel,
                     const float* __restrict__ fnm, const float* __restrict__ fnp, int vorder)
{
    if (kf <= 0 || kf >= nz) return 0.0;
    if (vorder == 2 || kf == 1 || kf == nz - 1) {
        return (double)fnm[kf] * (double)q[col_off + (size_t)kf * st]
             + (double)fnp[kf] * (double)q[col_off + (size_t)(kf - 1) * st];
    }
    if (vorder == 6 && kf >= 3 && kf <= nz - 3) {
        return 0.6166666746139526 * ((double)q[col_off + (size_t)kf * st] + (double)q[col_off + (size_t)(kf - 1) * st])
             - 0.13333334028720856 * ((double)q[col_off + (size_t)(kf + 1) * st] + (double)q[col_off + (size_t)(kf - 2) * st])
             + 0.01666666753590107 * ((double)q[col_off + (size_t)(kf + 2) * st] + (double)q[col_off + (size_t)(kf - 3) * st]);
    }
    if (vorder == 4 || vorder == 6) {
        return 0.5833333134651184 * ((double)q[col_off + (size_t)kf * st] + (double)q[col_off + (size_t)(kf - 1) * st])
             - 0.0833333358168602 * ((double)q[col_off + (size_t)(kf + 1) * st] + (double)q[col_off + (size_t)(kf - 2) * st]);
    }
    if (vorder == 5 && kf >= 3 && kf <= nz - 3) {
        return pd_flux5v_dvel(
            (double)q[col_off + (size_t)(kf - 3) * st], (double)q[col_off + (size_t)(kf - 2) * st],
            (double)q[col_off + (size_t)(kf - 1) * st], (double)q[col_off + (size_t)kf * st],
            (double)q[col_off + (size_t)(kf + 1) * st], (double)q[col_off + (size_t)(kf + 2) * st], vel);
    }
    return pd_flux3_dvel(
        (double)q[col_off + (size_t)(kf - 2) * st], (double)q[col_off + (size_t)(kf - 1) * st],
        (double)q[col_off + (size_t)kf * st], (double)q[col_off + (size_t)(kf + 1) * st], vel);
}

static __device__ __forceinline__
double pd_zface_dq_at(int kf, int k, int nz, double vel,
                      const float* __restrict__ fnm, const float* __restrict__ fnp, int vorder)
{
    if (kf <= 0 || kf >= nz) return 0.0;
    if (vorder == 2 || kf == 1 || kf == nz - 1) {
        if (k == kf) return vel * (double)fnm[kf];
        if (k == kf - 1) return vel * (double)fnp[kf];
        return 0.0;
    }
    if (vorder == 6 && kf >= 3 && kf <= nz - 3) {
        int s = k - (kf - 3);
        if (s == 0 || s == 5) return vel * 0.01666666753590107;
        if (s == 1 || s == 4) return -vel * 0.13333334028720856;
        if (s == 2 || s == 3) return vel * 0.6166666746139526;
        return 0.0;
    }
    if (vorder == 4 || vorder == 6) {
        int s = k - (kf - 2);
        if (s == 0 || s == 3) return -vel * 0.0833333358168602;
        if (s == 1 || s == 2) return vel * 0.5833333134651184;
        return 0.0;
    }
    if (vorder == 5 && kf >= 3 && kf <= nz - 3) {
        int s = k - (kf - 3);
        return (s >= 0 && s < 6) ? pd_flux5v_dq(s, vel) : 0.0;
    }
    int s = k - (kf - 2);
    return (s >= 0 && s < 4) ? pd_flux3_dq(s, vel) : 0.0;
}

// ============================================================================
// 14. pd_fluxes: Pass 1 (face-parallel: ru, rv, rw + per-face adjoints)
//                Pass 2 (cell-parallel: q, q0; col-parallel: mut, msft)
// ============================================================================
extern "C" __global__
void pd_fluxes_bwd_p1(
    const float* __restrict__ q, const float* __restrict__ q0,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ mut, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msft,
    double dx, double dy, double dt,
    const double* __restrict__ cot_fxl, const double* __restrict__ cot_fxc,
    const double* __restrict__ cot_fyl, const double* __restrict__ cot_fyc,
    const double* __restrict__ cot_fzl, const double* __restrict__ cot_fzc,
    double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    // Temp face sensitivities for Pass 2 gather:
    double* __restrict__ bx_q0m1, double* __restrict__ bx_q00,
    double* __restrict__ bx_muf,  double* __restrict__ bx_msf,
    double* __restrict__ by_q0m1, double* __restrict__ by_q00,
    double* __restrict__ by_muf,  double* __restrict__ by_msf,
    double* __restrict__ bz_q0m1, double* __restrict__ bz_q00,
    double* __restrict__ bz_muf,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    const double inv_dt = 1.0 / dt;

    // 1. x-face (k, j, f=i)
    if (j < ny && k < nz) {
        size_t uix = I3(k, j, i, ny, nx + 1);
        double b_fh = (open_x && (i == 0 || i == nx)) ? 0.0 : (cot_fxc ? cot_fxc[uix] : 0.0);
        double b_fl = (open_x && (i == 0 || i == nx)) ? 0.0 : ((cot_fxl ? cot_fxl[uix] : 0.0) - b_fh);
        if (b_fl == 0.0) {
            bx_q0m1[uix] = 0.0; bx_q00[uix] = 0.0; bx_muf[uix] = 0.0;
            if (bx_msf) bx_msf[uix] = 0.0;
            if (b_fh != 0.0 && g_ru) {
                g_ru[uix] += b_fh * pd_hface_dvel(q, I3(k, j, 0, ny, nx), 1, i, nx, open_x, (double)ru[uix]);
            }
        } else {
            double vel = (double)ru[uix];
            int ia = open_x ? i : pwrap(i, nx);
            int ib = open_x ? (i - 1) : pwrap(i - 1, nx);
            double muf = (double)c1h[k] * 0.5 * ((double)mut[(size_t)j * nx + ia] + (double)mut[(size_t)j * nx + ib]) + (double)c2h[k];
            double inv_muf = 1.0 / muf;
            double ms = has_msf ? ((double)msft[(size_t)j * nx + ia] + (double)msft[(size_t)j * nx + ib]) : 2.0;
            double inv_ms = has_msf ? (1.0 / ms) : 0.5;
            double dxp = has_msf ? (dx * 2.0 * inv_ms) : dx;
            double inv_dxp = has_msf ? (0.5 * ms / dx) : (1.0 / dx);
            double inv_dxp_muf = inv_dxp * inv_muf;
            double cr = vel * dt * inv_dxp_muf;
            double q0m1 = (double)q0[I3(k, j, ib, ny, nx)];
            double q00  = (double)q0[I3(k, j, ia, ny, nx)];
            double fu, d_qm1, d_q0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, d_qm1, d_q0v, d_cr);
            double scale = muf * (dxp * inv_dt);
            double b_fu = b_fl * scale;
            double b_cr = b_fu * d_cr;

            bx_q0m1[uix] = b_fu * d_qm1;
            bx_q00[uix]  = b_fu * d_q0v;
#ifdef AD_SINGLE
            double lim = flux_upwind_limited_part(q0m1, q00, cr);
            bx_muf[uix] = b_fl * (dxp * inv_dt) * lim;
#else
            bx_muf[uix] = b_fl * (dxp * inv_dt) * fu - b_cr * cr * inv_muf;
#endif
            if (bx_msf) {
#ifdef AD_SINGLE
                double b_dxp_tot = b_fl * (muf * inv_dt) * lim;
#else
                double b_dxp_tot = b_fl * (muf * inv_dt) * fu - b_cr * cr * inv_dxp;
#endif
                bx_msf[uix] = has_msf ? (b_dxp_tot * (-dxp * inv_ms)) : 0.0;
            }
            if (g_ru) {
                double gru = b_cr * (dt * inv_dxp_muf);
                if (b_fh != 0.0) {
                    gru += b_fh * pd_hface_dvel(q, I3(k, j, 0, ny, nx), 1, i, nx, open_x, vel);
                }
                g_ru[uix] += gru;
            }
        }
    }

    // 2. y-face (k, g=j, i)
    if (i < nx && k < nz) {
        size_t vix = I3(k, j, i, ny + 1, nx);
        double b_fh = (open_y && (j == 0 || j == ny)) ? 0.0 : (cot_fyc ? cot_fyc[vix] : 0.0);
        double b_fl = (open_y && (j == 0 || j == ny)) ? 0.0 : ((cot_fyl ? cot_fyl[vix] : 0.0) - b_fh);
        if (b_fl == 0.0) {
            by_q0m1[vix] = 0.0; by_q00[vix] = 0.0; by_muf[vix] = 0.0;
            if (by_msf) by_msf[vix] = 0.0;
            if (b_fh != 0.0 && g_rv) {
                g_rv[vix] += b_fh * pd_hface_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, (double)rv[vix]);
            }
        } else {
            double vel = (double)rv[vix];
            int ja = open_y ? j : pwrap(j, ny);
            int jb = open_y ? (j - 1) : pwrap(j - 1, ny);
            double muf = (double)c1h[k] * 0.5 * ((double)mut[(size_t)ja * nx + i] + (double)mut[(size_t)jb * nx + i]) + (double)c2h[k];
            double inv_muf = 1.0 / muf;
            double ms = has_msf ? ((double)msft[(size_t)ja * nx + i] + (double)msft[(size_t)jb * nx + i]) : 2.0;
            double inv_ms = has_msf ? (1.0 / ms) : 0.5;
            double dyp = has_msf ? (dy * 2.0 * inv_ms) : dy;
            double inv_dyp = has_msf ? (0.5 * ms / dy) : (1.0 / dy);
            double inv_dyp_muf = inv_dyp * inv_muf;
            double cr = vel * dt * inv_dyp_muf;
            double q0m1 = (double)q0[I3(k, jb, i, ny, nx)];
            double q00  = (double)q0[I3(k, ja, i, ny, nx)];
            double fu, d_qm1, d_q0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, d_qm1, d_q0v, d_cr);
            double scale = muf * (dyp * inv_dt);
            double b_fu = b_fl * scale;
            double b_cr = b_fu * d_cr;

            by_q0m1[vix] = b_fu * d_qm1;
            by_q00[vix]  = b_fu * d_q0v;
#ifdef AD_SINGLE
            double lim = flux_upwind_limited_part(q0m1, q00, cr);
            by_muf[vix] = b_fl * (dyp * inv_dt) * lim;
#else
            by_muf[vix] = b_fl * (dyp * inv_dt) * fu - b_cr * cr * inv_muf;
#endif
            if (by_msf) {
#ifdef AD_SINGLE
                double b_dyp_tot = b_fl * (muf * inv_dt) * lim;
#else
                double b_dyp_tot = b_fl * (muf * inv_dt) * fu - b_cr * cr * inv_dyp;
#endif
                by_msf[vix] = has_msf ? (b_dyp_tot * (-dyp * inv_ms)) : 0.0;
            }
            if (g_rv) {
                double grv = b_cr * (dt * inv_dyp_muf);
                if (b_fh != 0.0) {
                    grv += b_fh * pd_hface_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, vel);
                }
                g_rv[vix] += grv;
            }
        }
    }

    // 3. z-face (kf=k, j, i)
    if (i < nx && j < ny) {
        size_t wix = I3(k, j, i, ny, nx);
        double b_fh = (k == 0 || k == nz) ? 0.0 : (cot_fzc ? cot_fzc[wix] : 0.0);
        double b_fl = (k == 0 || k == nz) ? 0.0 : ((cot_fzl ? cot_fzl[wix] : 0.0) - b_fh);
        if (b_fl == 0.0) {
            bz_q0m1[wix] = 0.0; bz_q00[wix] = 0.0; bz_muf[wix] = 0.0;
            if (b_fh != 0.0 && g_rw) {
                g_rw[wix] += b_fh * pd_zface_dvel(q, (size_t)j * nx + i, (size_t)ny * nx, k, nz, (double)rw[wix], fnm, fnp, vorder);
            }
        } else {
            double vel = (double)rw[wix];
            double inv_dz = 0.5 * ((double)rdnw[k] + (double)rdnw[k - 1]);
            double dz = 1.0 / inv_dz;
            double muf = (double)c1h[k] * (double)mut[(size_t)j * nx + i] + (double)c2h[k];
            double inv_muf = 1.0 / muf;
            double inv_dz_muf = inv_dz * inv_muf;
            double cr = vel * dt * inv_dz_muf;
            double q0m1 = (double)q0[I3(k - 1, j, i, ny, nx)];
            double q00  = (double)q0[I3(k, j, i, ny, nx)];
            double fu, d_qm1, d_q0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, d_qm1, d_q0v, d_cr);
            double scale = muf * (dz * inv_dt);
            double b_fu = b_fl * scale;
            double b_cr = b_fu * d_cr;

            bz_q0m1[wix] = b_fu * d_qm1;
            bz_q00[wix]  = b_fu * d_q0v;
#ifdef AD_SINGLE
            bz_muf[wix]  = b_fl * (dz * inv_dt) * flux_upwind_limited_part(q0m1, q00, cr);
#else
            bz_muf[wix]  = b_fl * (dz * inv_dt) * fu - b_cr * cr * inv_muf;
#endif
            if (g_rw) {
                double grw = b_cr * (dt * inv_dz_muf);
                if (b_fh != 0.0) {
                    grw += b_fh * pd_zface_dvel(q, (size_t)j * nx + i, (size_t)ny * nx, k, nz, vel, fnm, fnp, vorder);
                }
                g_rw[wix] += grw;
            }
        }
    }
}

// Pass 2a for pd_fluxes: gather into g_q and g_q0 (1 thread per cell (k, j, i))
extern "C" __global__
void pd_fluxes_bwd_p2_q(
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const double* __restrict__ cot_fxc, const double* __restrict__ cot_fyc, const double* __restrict__ cot_fzc,
    const double* __restrict__ bx_q0m1, const double* __restrict__ bx_q00,
    const double* __restrict__ by_q0m1, const double* __restrict__ by_q00,
    const double* __restrict__ bz_q0m1, const double* __restrict__ bz_q00,
    double* __restrict__ g_q, double* __restrict__ g_q0,
    int nz, int ny, int nx, int open_x, int open_y, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    size_t tid = I3(k, j, i, ny, nx);

    if (g_q) {
        double gq = 0.0;
        if (i >= 5 && i <= nx - 6 && j >= 5 && j <= ny - 6) {
            if (cot_fxc) {
                size_t urow = (size_t)k * (size_t)ny * (size_t)(nx + 1) + (size_t)j * (size_t)(nx + 1);
                double gx = 0.0;
                { size_t u = urow + (size_t)(i - 2); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (v - a); } }
                { size_t u = urow + (size_t)(i - 1); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (-8.0 * v + 5.0 * a); } }
                { size_t u = urow + (size_t)(i    ); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (37.0 * v - 10.0 * a); } }
                { size_t u = urow + (size_t)(i + 1); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (37.0 * v + 10.0 * a); } }
                { size_t u = urow + (size_t)(i + 2); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (-8.0 * v - 5.0 * a); } }
                { size_t u = urow + (size_t)(i + 3); double b = cot_fxc[u]; if (b != 0.0) { double v = (double)ru[u], a = fabs(v); gx += b * (v + a); } }
                gq += gx * (1.0 / 60.0);
            }
            if (cot_fyc) {
                size_t vkbase = (size_t)k * (size_t)(ny + 1) * (size_t)nx + (size_t)i;
                double gy = 0.0;
                { size_t v_ix = vkbase + (size_t)(j - 2) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (v - a); } }
                { size_t v_ix = vkbase + (size_t)(j - 1) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (-8.0 * v + 5.0 * a); } }
                { size_t v_ix = vkbase + (size_t)(j    ) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (37.0 * v - 10.0 * a); } }
                { size_t v_ix = vkbase + (size_t)(j + 1) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (37.0 * v + 10.0 * a); } }
                { size_t v_ix = vkbase + (size_t)(j + 2) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (-8.0 * v - 5.0 * a); } }
                { size_t v_ix = vkbase + (size_t)(j + 3) * (size_t)nx; double b = cot_fyc[v_ix]; if (b != 0.0) { double v = (double)rv[v_ix], a = fabs(v); gy += b * (v + a); } }
                gq += gy * (1.0 / 60.0);
            }
            if (cot_fzc) {
                int k0 = max(1, k - 2), k1 = min(nz - 1, k + 3);
                for (int kf = k0; kf <= k1; ++kf) {
                    size_t wix = I3(kf, j, i, ny, nx);
                    double bf = cot_fzc[wix];
                    if (bf != 0.0) gq += bf * pd_zface_dq_at(kf, k, nz, (double)rw[wix], fnm, fnp, vorder);
                }
            }
            if (gq != 0.0) g_q[tid] += gq;
        } else {
        if (cot_fxc) {
            if (open_x) {
                int f0 = max(1, i - 2), f1 = min(nx - 1, i + 3);
                for (int f = f0; f <= f1; ++f) {
                    size_t uix = I3(k, j, f, ny, nx + 1);
                    double bf = cot_fxc[uix];
                    if (bf != 0.0) gq += bf * pd_hface_dq_at(f, i, nx, 1, (double)ru[uix]);
                }
            } else {
                int fs[7]; int nf = 0;
                for (int d = -2; d <= 3; ++d) {
                    int f = pwrap(i + d, nx);
                    bool dup = false;
                    for (int p = 0; p < nf; ++p) if (fs[p] == f) dup = true;
                    if (!dup) fs[nf++] = f;
                    if (f == 0) fs[nf++] = nx;
                }
                for (int p = 0; p < nf; ++p) {
                    int f = fs[p];
                    size_t uix = I3(k, j, f, ny, nx + 1);
                    double bf = cot_fxc[uix];
                    if (bf != 0.0) gq += bf * pd_hface_dq_at(f, i, nx, 0, (double)ru[uix]);
                }
            }
        }
        if (cot_fyc) {
            if (open_y) {
                int g0 = max(1, j - 2), g1 = min(ny - 1, j + 3);
                for (int g = g0; g <= g1; ++g) {
                    size_t vix = I3(k, g, i, ny + 1, nx);
                    double bf = cot_fyc[vix];
                    if (bf != 0.0) gq += bf * pd_hface_dq_at(g, j, ny, 1, (double)rv[vix]);
                }
            } else {
                int gs[7]; int ng = 0;
                for (int d = -2; d <= 3; ++d) {
                    int g = pwrap(j + d, ny);
                    bool dup = false;
                    for (int p = 0; p < ng; ++p) if (gs[p] == g) dup = true;
                    if (!dup) gs[ng++] = g;
                    if (g == 0) gs[ng++] = ny;
                }
                for (int p = 0; p < ng; ++p) {
                    int g = gs[p];
                    size_t vix = I3(k, g, i, ny + 1, nx);
                    double bf = cot_fyc[vix];
                    if (bf != 0.0) gq += bf * pd_hface_dq_at(g, j, ny, 0, (double)rv[vix]);
                }
            }
        }
        if (cot_fzc) {
            int k0 = max(1, k - 2), k1 = min(nz - 1, k + 3);
            for (int kf = k0; kf <= k1; ++kf) {
                size_t wix = I3(kf, j, i, ny, nx);
                double bf = cot_fzc[wix];
                if (bf != 0.0) gq += bf * pd_zface_dq_at(kf, k, nz, (double)rw[wix], fnm, fnp, vorder);
            }
        }
        if (gq != 0.0) g_q[tid] += gq;
        }
    }

    if (g_q0) {
        double gq0 = 0.0;
        // x-faces: face f reads ia = f%nx (q00) and ib = (f-1+nx)%nx (q0m1)
        gq0 += bx_q00[I3(k, j, i, ny, nx + 1)];
        gq0 += bx_q0m1[I3(k, j, i + 1, ny, nx + 1)];
        if (!open_x) {
            if (i == 0)      gq0 += bx_q00[I3(k, j, nx, ny, nx + 1)];
            if (i == nx - 1) gq0 += bx_q0m1[I3(k, j, 0, ny, nx + 1)];
        }
        // y-faces
        gq0 += by_q00[I3(k, j, i, ny + 1, nx)];
        gq0 += by_q0m1[I3(k, j + 1, i, ny + 1, nx)];
        if (!open_y) {
            if (j == 0)      gq0 += by_q00[I3(k, ny, i, ny + 1, nx)];
            if (j == ny - 1) gq0 += by_q0m1[I3(k, 0, i, ny + 1, nx)];
        }
        // z-faces: kf = k (q00) and kf = k + 1 (q0m1)
        gq0 += bz_q00[I3(k, j, i, ny, nx)];
        gq0 += bz_q0m1[I3(k + 1, j, i, ny, nx)];
        g_q0[tid] += gq0;
    }
}

// Pass 2b for pd_fluxes: gather into 2D mut and msft (1 thread per column (j, i))
extern "C" __global__
void pd_fluxes_bwd_p2_col(
    const float* __restrict__ c1h,
    const double* __restrict__ bx_muf, const double* __restrict__ bx_msf,
    const double* __restrict__ by_muf, const double* __restrict__ by_msf,
    const double* __restrict__ bz_muf,
    double* __restrict__ g_mut, double* __restrict__ g_msft,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c - j * nx;
    double gmut = 0.0, gmsf = 0.0;
    for (int k = 0; k < nz; ++k) {
        double c1k = (double)c1h[k];
        // x-faces reading column (j, i): f=i (ia=i), f=i+1 (ib=i), plus periodic wrap
        double sx_m = bx_muf[I3(k, j, i, ny, nx + 1)] + bx_muf[I3(k, j, i + 1, ny, nx + 1)];
        double sx_s = (has_msf && bx_msf) ? (bx_msf[I3(k, j, i, ny, nx + 1)] + bx_msf[I3(k, j, i + 1, ny, nx + 1)]) : 0.0;
        if (!open_x) {
            if (i == 0)      { sx_m += bx_muf[I3(k, j, nx, ny, nx + 1)]; if (has_msf && bx_msf) sx_s += bx_msf[I3(k, j, nx, ny, nx + 1)]; }
            if (i == nx - 1) { sx_m += bx_muf[I3(k, j, 0, ny, nx + 1)];  if (has_msf && bx_msf) sx_s += bx_msf[I3(k, j, 0, ny, nx + 1)]; }
        }
        // y-faces reading column (j, i)
        double sy_m = by_muf[I3(k, j, i, ny + 1, nx)] + by_muf[I3(k, j + 1, i, ny + 1, nx)];
        double sy_s = (has_msf && by_msf) ? (by_msf[I3(k, j, i, ny + 1, nx)] + by_msf[I3(k, j + 1, i, ny + 1, nx)]) : 0.0;
        if (!open_y) {
            if (j == 0)      { sy_m += by_muf[I3(k, ny, i, ny + 1, nx)]; if (has_msf && by_msf) sy_s += by_msf[I3(k, ny, i, ny + 1, nx)]; }
            if (j == ny - 1) { sy_m += by_muf[I3(k, 0, i, ny + 1, nx)];  if (has_msf && by_msf) sy_s += by_msf[I3(k, 0, i, ny + 1, nx)]; }
        }
        // z-face kf = k (for k >= 1): muf = c1h[k]*mut[j,i] + c2h[k]
        double sz_m = (k >= 1) ? bz_muf[I3(k, j, i, ny, nx)] : 0.0;
        gmut += 0.5 * c1k * (sx_m + sy_m) + c1k * sz_m;
        if (has_msf) gmsf += sx_s + sy_s;
    }
    if (g_mut) g_mut[c] += gmut;
    if (has_msf && g_msft) g_msft[c] += gmsf;
}

// Exact FP64 JVP for pd_fluxes
extern "C" __global__
void pd_fluxes_jvp(
    const float* __restrict__ q, const float* __restrict__ q0,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ mut, const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msft,
    double dx, double dy, double dt,
    const double* __restrict__ d_q, const double* __restrict__ d_q0,
    const double* __restrict__ d_ru, const double* __restrict__ d_rv, const double* __restrict__ d_rw,
    const double* __restrict__ d_mut, const double* __restrict__ d_msft,
    double* __restrict__ j_fxl, double* __restrict__ j_fxc,
    double* __restrict__ j_fyl, double* __restrict__ j_fyc,
    double* __restrict__ j_fzl, double* __restrict__ j_fzc,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    // x-face
    if (j < ny && k < nz) {
        size_t uix = I3(k, j, i, ny, nx + 1);
        if (open_x && (i == 0 || i == nx)) {
            j_fxl[uix] = 0.0; j_fxc[uix] = 0.0;
        } else {
            double vel = (double)ru[uix], dvel = d_ru ? d_ru[uix] : 0.0;
            int ia = open_x ? i : pwrap(i, nx), ib = open_x ? (i - 1) : pwrap(i - 1, nx);
            size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
            double muf = (double)c1h[k] * 0.5 * ((double)mut[ca] + (double)mut[cb]) + (double)c2h[k];
            double dmuf = d_mut ? (double)c1h[k] * 0.5 * (d_mut[ca] + d_mut[cb]) : 0.0;
            double ms = has_msf ? ((double)msft[ca] + (double)msft[cb]) : 2.0;
            double dms = (has_msf && d_msft) ? (d_msft[ca] + d_msft[cb]) : 0.0;
            double dxp = has_msf ? (dx * 2.0 / ms) : dx;
            double ddxp = has_msf ? (-dxp * dms / ms) : 0.0;
            double cr = vel * dt / (dxp * muf);
            double dcr = cr * ((vel != 0.0 ? dvel / vel : 0.0) - ddxp / dxp - dmuf / muf);
            if (vel == 0.0) dcr = dvel * dt / (dxp * muf);
            double q0m1 = (double)q0[I3(k, j, ib, ny, nx)], dq0m1 = d_q0 ? d_q0[I3(k, j, ib, ny, nx)] : 0.0;
            double q00  = (double)q0[I3(k, j, ia, ny, nx)], dq00  = d_q0 ? d_q0[I3(k, j, ia, ny, nx)] : 0.0;
            double fu, dqm1, dq0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, dqm1, dq0v, d_cr);
            double dfu = dqm1 * dq0m1 + dq0v * dq00 + d_cr * dcr;
            double dfl = ((dmuf * dxp + muf * ddxp) / dt) * fu + (muf * dxp / dt) * dfu;
            double dfh = pd_hface_dvel(q, I3(k, j, 0, ny, nx), 1, i, nx, open_x, vel) * dvel;
            if (d_q) {
                if (open_x) {
                    int i0 = max(0, i - 3), i1 = min(nx - 1, i + 2);
                    for (int ii = i0; ii <= i1; ++ii) dfh += pd_hface_dq_at(i, ii, nx, 1, vel) * d_q[I3(k, j, ii, ny, nx)];
                } else {
                    for (int s = 0; s < 6; ++s) dfh += pd_flux5_dq(s, vel) * d_q[I3(k, j, pwrap(i - 3 + s, nx), ny, nx)];
                }
            }
            j_fxl[uix] = dfl;
            j_fxc[uix] = dfh - dfl;
        }
    }

    // y-face
    if (i < nx && k < nz) {
        size_t vix = I3(k, j, i, ny + 1, nx);
        if (open_y && (j == 0 || j == ny)) {
            j_fyl[vix] = 0.0; j_fyc[vix] = 0.0;
        } else {
            double vel = (double)rv[vix], dvel = d_rv ? d_rv[vix] : 0.0;
            int ja = open_y ? j : pwrap(j, ny), jb = open_y ? (j - 1) : pwrap(j - 1, ny);
            size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
            double muf = (double)c1h[k] * 0.5 * ((double)mut[ca] + (double)mut[cb]) + (double)c2h[k];
            double dmuf = d_mut ? (double)c1h[k] * 0.5 * (d_mut[ca] + d_mut[cb]) : 0.0;
            double ms = has_msf ? ((double)msft[ca] + (double)msft[cb]) : 2.0;
            double dms = (has_msf && d_msft) ? (d_msft[ca] + d_msft[cb]) : 0.0;
            double dyp = has_msf ? (dy * 2.0 / ms) : dy;
            double ddyp = has_msf ? (-dyp * dms / ms) : 0.0;
            double cr = vel * dt / (dyp * muf);
            double dcr = (vel != 0.0) ? cr * (dvel / vel - ddyp / dyp - dmuf / muf) : (dvel * dt / (dyp * muf));
            double q0m1 = (double)q0[I3(k, jb, i, ny, nx)], dq0m1 = d_q0 ? d_q0[I3(k, jb, i, ny, nx)] : 0.0;
            double q00  = (double)q0[I3(k, ja, i, ny, nx)], dq00  = d_q0 ? d_q0[I3(k, ja, i, ny, nx)] : 0.0;
            double fu, dqm1, dq0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, dqm1, dq0v, d_cr);
            double dfu = dqm1 * dq0m1 + dq0v * dq00 + d_cr * dcr;
            double dfl = ((dmuf * dyp + muf * ddyp) / dt) * fu + (muf * dyp / dt) * dfu;
            double dfh = pd_hface_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, vel) * dvel;
            if (d_q) {
                if (open_y) {
                    int j0 = max(0, j - 3), j1 = min(ny - 1, j + 2);
                    for (int jj = j0; jj <= j1; ++jj) dfh += pd_hface_dq_at(j, jj, ny, 1, vel) * d_q[I3(k, jj, i, ny, nx)];
                } else {
                    for (int s = 0; s < 6; ++s) dfh += pd_flux5_dq(s, vel) * d_q[I3(k, pwrap(j - 3 + s, ny), i, ny, nx)];
                }
            }
            j_fyl[vix] = dfl;
            j_fyc[vix] = dfh - dfl;
        }
    }

    // z-face
    if (i < nx && j < ny) {
        size_t wix = I3(k, j, i, ny, nx);
        if (k == 0 || k == nz) {
            j_fzl[wix] = 0.0; j_fzc[wix] = 0.0;
        } else {
            double vel = (double)rw[wix], dvel = d_rw ? d_rw[wix] : 0.0;
            double dz = 2.0 / ((double)rdnw[k] + (double)rdnw[k - 1]);
            size_t col = (size_t)j * nx + i;
            double muf = (double)c1h[k] * (double)mut[col] + (double)c2h[k];
            double dmuf = d_mut ? (double)c1h[k] * d_mut[col] : 0.0;
            double cr = vel * dt / (dz * muf);
            double dcr = (vel != 0.0) ? cr * (dvel / vel - dmuf / muf) : (dvel * dt / (dz * muf));
            double q0m1 = (double)q0[I3(k - 1, j, i, ny, nx)], dq0m1 = d_q0 ? d_q0[I3(k - 1, j, i, ny, nx)] : 0.0;
            double q00  = (double)q0[I3(k, j, i, ny, nx)],     dq00  = d_q0 ? d_q0[I3(k, j, i, ny, nx)] : 0.0;
            double fu, dqm1, dq0v, d_cr;
            flux_upwind_val_deriv(q0m1, q00, cr, fu, dqm1, dq0v, d_cr);
            double dfu = dqm1 * dq0m1 + dq0v * dq00 + d_cr * dcr;
            double dfl = (dmuf * dz / dt) * fu + (muf * dz / dt) * dfu;
            double dfh = pd_zface_dvel(q, col, (size_t)ny * nx, k, nz, vel, fnm, fnp, vorder) * dvel;
            if (d_q) {
                int k0 = max(0, k - 3), k1 = min(nz - 1, k + 2);
                for (int kk = k0; kk <= k1; ++kk)
                    dfh += pd_zface_dq_at(k, kk, nz, vel, fnm, fnp, vorder) * d_q[I3(kk, j, i, ny, nx)];
            }
            j_fzl[wix] = dfl;
            j_fzc[wix] = dfh - dfl;
        }
    }
}

// ============================================================================
// 15. pd_renorm_apply: 3-pass exact gather-transpose BWD + FP64 JVP (0 atomicAdd!)
// ============================================================================
#ifdef AD_SINGLE
// The single build takes the limiter's two masses in units of 2**-50: a cell at the end of single precision's range
// (a mixing ratio of 1e-37) has a flux there too, and in plain units both came out zero, so the cell was read as
// unlimited where the double form, and the same cell a little fuller, is limited to nothing.
#define PD_UNIT 1125899906842624.0
// Two-word arithmetic (a value and what its rounding lost), for the one sum below that cancels.
struct TwoWord { double hi, lo; };
static __device__ __forceinline__ TwoWord tw_sum(double a, double b)
{
    double s = a + b, t = s - a;
    return {s, (a - (s - t)) + (b - t)};
}
static __device__ __forceinline__ TwoWord tw_prod(double a, double b)
{
    double p = a * b;
    return {p, fma(a, b, -p)};
}
static __device__ __forceinline__ TwoWord tw_add(TwoWord a, TwoWord b)
{
    TwoWord s = tw_sum(a.hi, b.hi);
    return tw_sum(s.hi, s.lo + (a.lo + b.lo));
}
static __device__ __forceinline__ TwoWord tw_scale(TwoWord a, double b)
{
    TwoWord p = tw_prod(a.hi, b);
    return tw_sum(p.hi, p.lo + a.lo * b);
}
#endif

static __device__ __forceinline__
void pd_scale_eval(
    int k, int j, int i,
    const float* __restrict__ q0, const float* __restrict__ mu_old,
    const float* __restrict__ c1h, const float* __restrict__ c2h, const float* __restrict__ rdnw,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt, int ny, int nx,
    int has_msf, int open_x, int open_y,
    double& S_out, double& ph_low_out, double& fo_out, bool& active_ratio)
{
    if ((open_x && (i == 0 || i == nx - 1)) || (open_y && (j == 0 || j == ny - 1))) {
        S_out = 1.0; ph_low_out = 0.0; fo_out = 0.0; active_ratio = false;
        return;
    }
    size_t col = (size_t)j * nx + i;
    double chm0 = (double)c1h[k] * (double)mu_old[col] + (double)c2h[k];
    double m = has_msf ? (double)msft[col] : 1.0;
    double m2 = has_msf ? (m * m) : 1.0;

    double fxl_r = (double)fxl[I3(k, j, i + 1, ny, nx + 1)], fxl_l = (double)fxl[I3(k, j, i, ny, nx + 1)];
    double fyl_r = (double)fyl[I3(k, j + 1, i, ny + 1, nx)], fyl_l = (double)fyl[I3(k, j, i, ny + 1, nx)];
    double fzl_t = (double)fzl[I3(k + 1, j, i, ny, nx)],     fzl_b = (double)fzl[I3(k, j, i, ny, nx)];

    double fxc_r = (double)fxc[I3(k, j, i + 1, ny, nx + 1)], fxc_l = (double)fxc[I3(k, j, i, ny, nx + 1)];
    double fyc_r = (double)fyc[I3(k, j + 1, i, ny + 1, nx)], fyc_l = (double)fyc[I3(k, j, i, ny + 1, nx)];
    double fzc_t = (double)fzc[I3(k + 1, j, i, ny, nx)],     fzc_b = (double)fzc[I3(k, j, i, ny, nx)];

#ifndef AD_SINGLE
    double ph_low = chm0 * (double)q0[I3(k, j, i, ny, nx)]
                  - dt * (m2 * (dx_inv * (fxl_r - fxl_l) + dy_inv * (fyl_r - fyl_l))
                          + m * (double)rdnw[k] * (fzl_t - fzl_b));
#else
    // What the low-order flux leaves of a cell is the cell less nearly all of it: in single precision the plain
    // difference above keeps few digits there, and the limiter's ratio and its derivative are that difference's.
    fxl_r *= PD_UNIT; fxl_l *= PD_UNIT; fyl_r *= PD_UNIT; fyl_l *= PD_UNIT; fzl_t *= PD_UNIT; fzl_b *= PD_UNIT;
    fxc_r *= PD_UNIT; fxc_l *= PD_UNIT; fyc_r *= PD_UNIT; fyc_l *= PD_UNIT; fzc_t *= PD_UNIT; fzc_b *= PD_UNIT;
    double ph_low;
    {
        TwoWord mass = tw_add(tw_prod((double)c1h[k], (double)mu_old[col]), {(double)c2h[k], 0.0});
        TwoWord have = tw_scale(mass, (double)q0[I3(k, j, i, ny, nx)] * PD_UNIT);
        TwoWord horizontal = tw_add(tw_scale(tw_sum(fxl_r, -fxl_l), dx_inv), tw_scale(tw_sum(fyl_r, -fyl_l), dy_inv));
        TwoWord vertical = tw_scale(tw_sum(fzl_t, -fzl_b), (double)rdnw[k]);
        TwoWord out = tw_add(tw_scale(tw_scale(horizontal, m), m), tw_scale(vertical, m));
        TwoWord left = tw_add(have, tw_scale(out, -dt));
        ph_low = left.hi;
    }
#endif
    double fo = dt * (m2 * (dx_inv * (fmax(0.0, fxc_r) - fmin(0.0, fxc_l))
                            + dy_inv * (fmax(0.0, fyc_r) - fmin(0.0, fyc_l)))
                      + m * (double)rdnw[k] * (fmin(0.0, fzc_t) - fmax(0.0, fzc_b)));
    ph_low_out = ph_low;
    fo_out = fo;
    if (fo > ph_low) {
#ifdef AD_SINGLE
        double r = ph_low / (fo + 1e-20 * PD_UNIT);
#else
        double r = ph_low / (fo + 1e-20);
#endif
        if (r <= 0.0) { S_out = 0.0; active_ratio = false; }
        else if (r >= 1.0) { S_out = 1.0; active_ratio = false; }
        else { S_out = r; active_ratio = true; }
    } else {
        S_out = 1.0;
        active_ratio = false;
    }
}

// Pass 1: compute S[k, j, i] = pd_scale(k, j, i)
extern "C" __global__
void pd_renorm_bwd_p1_scale(
    const float* __restrict__ q0, const float* __restrict__ mu_old,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt,
    double* __restrict__ S_buf,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    double S, ph_low, fo; bool act;
    pd_scale_eval(k, j, i, q0, mu_old, c1h, c2h, rdnw, fxl, fxc, fyl, fyc, fzl, fzc, msft,
                  dx_inv, dy_inv, dt, ny, nx, has_msf, open_x, open_y, S, ph_low, fo, act);
    S_buf[I3(k, j, i, ny, nx)] = S;
}

// Pass 2: gather bS[k, j, i] from self + 6 neighbors -> b_ph_low, b_fo, g_q0 (0 atomicAdd!)
extern "C" __global__
void pd_renorm_bwd_p2_cell(
    const float* __restrict__ q0, const float* __restrict__ mu_old,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt,
    const double* __restrict__ cot_t,
    double* __restrict__ b_ph_low_buf,
    double* __restrict__ b_fo_buf,
    double* __restrict__ g_q0,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msft[(size_t)jj * nx + ii] : 1.0;
    };
    auto x_active = [&](int ii) -> bool { return !open_x || (ii >= 1 && ii <= nx - 2); };
    auto y_active = [&](int jj) -> bool { return !open_y || (jj >= 1 && jj <= ny - 2); };

    double bS = 0.0;
    double ct = cot_t[I3(k, j, i, ny, nx)];
    double m = mval(j, i);

    // Self contributions to S[k, j, i]
    if (x_active(i)) {
        double fxc_r = (double)fxc[I3(k, j, i + 1, ny, nx + 1)];
        double fxc_l = (double)fxc[I3(k, j, i,     ny, nx + 1)];
        // tend += -m*dx_inv * (sx_r*fxc_r - sx_l*fxc_l)
        if (fxc_r > 0.0) bS += (-m * dx_inv * ct) * fxc_r;
        if (fxc_l < 0.0) bS += (+m * dx_inv * ct) * fxc_l;
    }
    if (y_active(j)) {
        double fyc_r = (double)fyc[I3(k, j + 1, i, ny + 1, nx)];
        double fyc_l = (double)fyc[I3(k, j,     i, ny + 1, nx)];
        if (fyc_r > 0.0) bS += (-m * dy_inv * ct) * fyc_r;
        if (fyc_l < 0.0) bS += (+m * dy_inv * ct) * fyc_l;
    }
    {
        double fzc_t = (double)fzc[I3(k + 1, j, i, ny, nx)];
        double fzc_b = (double)fzc[I3(k,     j, i, ny, nx)];
        // tend += -rdnw[k] * (sz_t*fzc_t - sz_b*fzc_b)
        // sz_t uses sc if fzc_t < 0; sz_b uses sc if fzc_b > 0
        if (fzc_t < 0.0) bS += (-(double)rdnw[k] * ct) * fzc_t;
        if (fzc_b > 0.0) bS += (+(double)rdnw[k] * ct) * fzc_b;
    }

    // Neighbor contributions where (k, j, i) is the donor cell!
    // Right neighbor in x: i2 = (i + 1) % nx (when open_x, only if i + 1 < nx -> i + 1 <= nx - 2)
    {
        int i2 = open_x ? (i + 1) : ((i + 1) % nx);
        if ((!open_x || i2 < nx) && x_active(i2)) {
            // Cell i2 reads fxc_l at face i2 (which is i+1 if i<nx-1, or 0 if !open_x && i==nx-1)
            double fxc_l2 = (double)fxc[I3(k, j, i2, ny, nx + 1)];
            if (fxc_l2 > 0.0) {
                double ct2 = cot_t[I3(k, j, i2, ny, nx)];
                bS += (+mval(j, i2) * dx_inv * ct2) * fxc_l2;
            }
        }
    }
    // Left neighbor in x: i2 = (i - 1 + nx) % nx
    {
        int i2 = open_x ? (i - 1) : ((i - 1 + nx) % nx);
        if ((!open_x || i2 >= 0) && x_active(i2)) {
            // Cell i2 reads fxc_r at face i2 + 1
            double fxc_r2 = (double)fxc[I3(k, j, i2 + 1, ny, nx + 1)];
            if (fxc_r2 < 0.0) {
                double ct2 = cot_t[I3(k, j, i2, ny, nx)];
                bS += (-mval(j, i2) * dx_inv * ct2) * fxc_r2;
            }
        }
    }
    // North neighbor in y: j2 = (j + 1) % ny
    {
        int j2 = open_y ? (j + 1) : ((j + 1) % ny);
        if ((!open_y || j2 < ny) && y_active(j2)) {
            double fyc_l2 = (double)fyc[I3(k, j2, i, ny + 1, nx)];
            if (fyc_l2 > 0.0) {
                double ct2 = cot_t[I3(k, j2, i, ny, nx)];
                bS += (+mval(j2, i) * dy_inv * ct2) * fyc_l2;
            }
        }
    }
    // South neighbor in y: j2 = (j - 1 + ny) % ny
    {
        int j2 = open_y ? (j - 1) : ((j - 1 + ny) % ny);
        if ((!open_y || j2 >= 0) && y_active(j2)) {
            double fyc_r2 = (double)fyc[I3(k, j2 + 1, i, ny + 1, nx)];
            if (fyc_r2 < 0.0) {
                double ct2 = cot_t[I3(k, j2, i, ny, nx)];
                bS += (-mval(j2, i) * dy_inv * ct2) * fyc_r2;
            }
        }
    }
    // Upper neighbor in z: k2 = k + 1 (if k + 1 < nz); reads fzc_b at face k + 1, donor is k if fzc_b < 0
    if (k + 1 < nz) {
        double fzc_b2 = (double)fzc[I3(k + 1, j, i, ny, nx)];
        if (fzc_b2 < 0.0) {
            double ct2 = cot_t[I3(k + 1, j, i, ny, nx)];
            bS += (+(double)rdnw[k + 1] * ct2) * fzc_b2;
        }
    }
    // Lower neighbor in z: k2 = k - 1 (if k - 1 >= 0); reads fzc_t at face k, donor is k if fzc_t > 0
    if (k - 1 >= 0) {
        double fzc_t2 = (double)fzc[I3(k, j, i, ny, nx)];
        if (fzc_t2 > 0.0) {
            double ct2 = cot_t[I3(k - 1, j, i, ny, nx)];
            bS += (-(double)rdnw[k - 1] * ct2) * fzc_t2;
        }
    }

    double S, ph_low, fo; bool act;
    pd_scale_eval(k, j, i, q0, mu_old, c1h, c2h, rdnw, fxl, fxc, fyl, fyc, fzl, fzc, msft,
                  dx_inv, dy_inv, dt, ny, nx, has_msf, open_x, open_y, S, ph_low, fo, act);
    double b_ph = 0.0, b_fo = 0.0;
    if (act && bS != 0.0) {
#ifdef AD_SINGLE
        double den = fo + 1e-20 * PD_UNIT;
        b_ph = (bS / den) * PD_UNIT;
        b_fo = -b_ph * (ph_low / den);
#else
        double den = fo + 1e-20;
        b_ph = bS / den;
        b_fo = -bS * ph_low / (den * den);
#endif
    }
    size_t tid = I3(k, j, i, ny, nx);
    b_ph_low_buf[tid] = b_ph;
    b_fo_buf[tid] = b_fo;
    if (g_q0 && b_ph != 0.0) {
        double chm0 = (double)c1h[k] * (double)mu_old[(size_t)j * nx + i] + (double)c2h[k];
        g_q0[tid] += b_ph * chm0;
    }
}

// Pass 3a: gather into fxl, fxc, fyl, fyc, fzl, fzc (1 thread per face, 0 atomicAdd!)
extern "C" __global__
void pd_renorm_bwd_p3_faces(
    const float* __restrict__ fxc, const float* __restrict__ fyc, const float* __restrict__ fzc,
    const float* __restrict__ rdnw, const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt,
    const double* __restrict__ cot_t,
    const double* __restrict__ S_buf,
    const double* __restrict__ b_ph_low,
    const double* __restrict__ b_fo,
    double* __restrict__ g_fxl, double* __restrict__ g_fxc,
    double* __restrict__ g_fyl, double* __restrict__ g_fyc,
    double* __restrict__ g_fzl, double* __restrict__ g_fzc,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msft[(size_t)jj * nx + ii] : 1.0;
    };
    auto m2val = [&](int jj, int ii) -> double {
        double m = mval(jj, ii); return has_msf ? (m * m) : 1.0;
    };
    auto x_active = [&](int ii) -> bool { return !open_x || (ii >= 1 && ii <= nx - 2); };
    auto y_active = [&](int jj) -> bool { return !open_y || (jj >= 1 && jj <= ny - 2); };

    // 1. x-face (k, j, f=i)
    if (j < ny && k < nz && (g_fxl || g_fxc)) {
        size_t uix = I3(k, j, i, ny, nx + 1);
        double gfxl = 0.0, gfxc = 0.0;
        double fc = (double)fxc[uix];
        // Direct apply (Stage B):
        // Right cell i (if i < nx and x_active(i)): uses fxc_l = fxc[i], fxl_l = fxl[i], sx_l = (fc>0 ? S[i-1] : (fc<0 ? S[i] : 1))
        if (i < nx && x_active(i)) {
            double c = mval(j, i) * dx_inv * cot_t[I3(k, j, i, ny, nx)];
            double sx_l = (fc > 0.0) ? S_buf[I3(k, j, pwrap(i - 1, nx), ny, nx)]
                        : ((fc < 0.0) ? S_buf[I3(k, j, i, ny, nx)] : 1.0);
            gfxl += c;
            gfxc += c * sx_l;
        }
        // Left cell i-1 (if i > 0 and x_active(i-1)): uses fxc_r = fxc[i], fxl_r = fxl[i], sx_r = (fc>0 ? S[i-1] : (fc<0 ? S[i] : 1))
        if (i > 0 && x_active(i - 1)) {
            double c = -mval(j, i - 1) * dx_inv * cot_t[I3(k, j, i - 1, ny, nx)];
            double sx_r = (fc > 0.0) ? S_buf[I3(k, j, i - 1, ny, nx)]
                        : ((fc < 0.0) ? S_buf[I3(k, j, pwrap(i, nx), ny, nx)] : 1.0);
            gfxl += c;
            gfxc += c * sx_r;
        }
        // Stage A (pd_scale of cell i and cell i-1):
        // Cell i uses fxl_l = fxl[i] with +dt*m2*dx_inv in ph_low, and fxc_l = fxc[i] with -dt*m2*dx_inv*d(min(0,fxc_l)) in fo
        if (i < nx) {
            size_t cid = I3(k, j, i, ny, nx);
            double w = dt * m2val(j, i) * dx_inv;
            gfxl += b_ph_low[cid] * (+w);
            if (fc < 0.0) gfxc += b_fo[cid] * (-w);
        }
        // Cell i-1 uses fxl_r = fxl[i] with -dt*m2*dx_inv in ph_low, and fxc_r = fxc[i] with +dt*m2*dx_inv*d(max(0,fxc_r)) in fo
        if (i > 0) {
            size_t cid = I3(k, j, i - 1, ny, nx);
            double w = dt * m2val(j, i - 1) * dx_inv;
            gfxl += b_ph_low[cid] * (-w);
            if (fc > 0.0) gfxc += b_fo[cid] * (+w);
        }
        if (g_fxl) g_fxl[uix] += gfxl;
        if (g_fxc) g_fxc[uix] += gfxc;
    }

    // 2. y-face (k, g=j, i)
    if (i < nx && k < nz && (g_fyl || g_fyc)) {
        size_t vix = I3(k, j, i, ny + 1, nx);
        double gfyl = 0.0, gfyc = 0.0;
        double fc = (double)fyc[vix];
        if (j < ny && y_active(j)) {
            double c = mval(j, i) * dy_inv * cot_t[I3(k, j, i, ny, nx)];
            double sy_l = (fc > 0.0) ? S_buf[I3(k, pwrap(j - 1, ny), i, ny, nx)]
                        : ((fc < 0.0) ? S_buf[I3(k, j, i, ny, nx)] : 1.0);
            gfyl += c;
            gfyc += c * sy_l;
        }
        if (j > 0 && y_active(j - 1)) {
            double c = -mval(j - 1, i) * dy_inv * cot_t[I3(k, j - 1, i, ny, nx)];
            double sy_r = (fc > 0.0) ? S_buf[I3(k, j - 1, i, ny, nx)]
                        : ((fc < 0.0) ? S_buf[I3(k, pwrap(j, ny), i, ny, nx)] : 1.0);
            gfyl += c;
            gfyc += c * sy_r;
        }
        if (j < ny) {
            size_t cid = I3(k, j, i, ny, nx);
            double w = dt * m2val(j, i) * dy_inv;
            gfyl += b_ph_low[cid] * (+w);
            if (fc < 0.0) gfyc += b_fo[cid] * (-w);
        }
        if (j > 0) {
            size_t cid = I3(k, j - 1, i, ny, nx);
            double w = dt * m2val(j - 1, i) * dy_inv;
            gfyl += b_ph_low[cid] * (-w);
            if (fc > 0.0) gfyc += b_fo[cid] * (+w);
        }
        if (g_fyl) g_fyl[vix] += gfyl;
        if (g_fyc) g_fyc[vix] += gfyc;
    }

    // 3. z-face (kf=k, j, i)
    if (i < nx && j < ny && (g_fzl || g_fzc)) {
        size_t wix = I3(k, j, i, ny, nx);
        double gfzl = 0.0, gfzc = 0.0;
        double fc = (double)fzc[wix];
        // Upper cell k (if k < nz): uses fzc_b = fzc[k], fzl_b = fzl[k], sz_b = (fc>0 ? S[k] : (fc<0 ? S[k-1] : 1))
        if (k < nz) {
            size_t cid = I3(k, j, i, ny, nx);
            double c = (double)rdnw[k] * cot_t[cid];
            double sz_b = (fc > 0.0) ? S_buf[cid]
                        : ((fc < 0.0 && k > 0) ? S_buf[I3(k - 1, j, i, ny, nx)] : 1.0);
            gfzl += c;
            gfzc += c * sz_b;
            // Stage A: ph_low has +dt*m*rdnw[k]*fzl_b; fo has -dt*m*rdnw[k]*max(0, fzc_b)
            double w = dt * mval(j, i) * (double)rdnw[k];
            gfzl += b_ph_low[cid] * (+w);
            if (fc > 0.0) gfzc += b_fo[cid] * (-w);
        }
        // Lower cell k-1 (if k > 0): uses fzc_t = fzc[k], fzl_t = fzl[k], sz_t = (fc<0 ? S[k-1] : (fc>0 ? S[k] : 1))
        if (k > 0) {
            size_t cid = I3(k - 1, j, i, ny, nx);
            double c = -(double)rdnw[k - 1] * cot_t[cid];
            double sz_t = (fc < 0.0) ? S_buf[cid]
                        : ((fc > 0.0 && k < nz) ? S_buf[I3(k, j, i, ny, nx)] : 1.0);
            gfzl += c;
            gfzc += c * sz_t;
            // Stage A: ph_low has -dt*m*rdnw[k-1]*fzl_t; fo has +dt*m*rdnw[k-1]*min(0, fzc_t)
            double w = dt * mval(j, i) * (double)rdnw[k - 1];
            gfzl += b_ph_low[cid] * (-w);
            if (fc < 0.0) gfzc += b_fo[cid] * (+w);
        }
        if (g_fzl) g_fzl[wix] += gfzl;
        if (g_fzc) g_fzc[wix] += gfzc;
    }
}

// Pass 3b: column reduction for 2D mu_old and msft (0 atomicAdd!)
extern "C" __global__
void pd_renorm_bwd_p3_col(
    const float* __restrict__ q0,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ c1h, const float* __restrict__ rdnw,
    const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt,
    const double* __restrict__ cot_t,
    const double* __restrict__ S_buf,
    const double* __restrict__ b_ph_low,
    const double* __restrict__ b_fo,
    double* __restrict__ g_mu_old, double* __restrict__ g_msft,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c - j * nx;
    double gmu = 0.0, gmsf = 0.0;
    double m = has_msf ? (double)msft[c] : 1.0;
    bool xa = !open_x || (i >= 1 && i <= nx - 2);
    bool ya = !open_y || (j >= 1 && j <= ny - 2);

    for (int k = 0; k < nz; ++k) {
        size_t cid = I3(k, j, i, ny, nx);
        double bp = b_ph_low[cid], bf = b_fo[cid];
        if (g_mu_old && bp != 0.0) {
            gmu += bp * (double)c1h[k] * (double)q0[cid];
        }
        if (has_msf && g_msft) {
            double fxl_r = (double)fxl[I3(k, j, i + 1, ny, nx + 1)], fxl_l = (double)fxl[I3(k, j, i, ny, nx + 1)];
            double fyl_r = (double)fyl[I3(k, j + 1, i, ny + 1, nx)], fyl_l = (double)fyl[I3(k, j, i, ny + 1, nx)];
            double fzl_t = (double)fzl[I3(k + 1, j, i, ny, nx)],     fzl_b = (double)fzl[I3(k, j, i, ny, nx)];
            double fxc_r = (double)fxc[I3(k, j, i + 1, ny, nx + 1)], fxc_l = (double)fxc[I3(k, j, i, ny, nx + 1)];
            double fyc_r = (double)fyc[I3(k, j + 1, i, ny + 1, nx)], fyc_l = (double)fyc[I3(k, j, i, ny + 1, nx)];
            double fzc_t = (double)fzc[I3(k + 1, j, i, ny, nx)],     fzc_b = (double)fzc[I3(k, j, i, ny, nx)];
            if (bp != 0.0) {
                gmsf += bp * (-dt * (2.0 * m * (dx_inv * (fxl_r - fxl_l) + dy_inv * (fyl_r - fyl_l))
                                     + (double)rdnw[k] * (fzl_t - fzl_b)));
            }
            if (bf != 0.0) {
                gmsf += bf * (dt * (2.0 * m * (dx_inv * (fmax(0.0, fxc_r) - fmin(0.0, fxc_l))
                                               + dy_inv * (fmax(0.0, fyc_r) - fmin(0.0, fyc_l)))
                                    + (double)rdnw[k] * (fmin(0.0, fzc_t) - fmax(0.0, fzc_b))));
            }
            double ct = cot_t[cid];
            if (ct != 0.0) {
                double sc = S_buf[cid];
                if (xa) {
                    double sx_l = (fxc_l > 0.0) ? S_buf[I3(k, j, pwrap(i - 1, nx), ny, nx)] : ((fxc_l < 0.0) ? sc : 1.0);
                    double sx_r = (fxc_r > 0.0) ? sc : ((fxc_r < 0.0) ? S_buf[I3(k, j, pwrap(i + 1, nx), ny, nx)] : 1.0);
                    gmsf += ct * (-dx_inv * ((sx_r * fxc_r + fxl_r) - (sx_l * fxc_l + fxl_l)));
                }
                if (ya) {
                    double sy_l = (fyc_l > 0.0) ? S_buf[I3(k, pwrap(j - 1, ny), i, ny, nx)] : ((fyc_l < 0.0) ? sc : 1.0);
                    double sy_r = (fyc_r > 0.0) ? sc : ((fyc_r < 0.0) ? S_buf[I3(k, pwrap(j + 1, ny), i, ny, nx)] : 1.0);
                    gmsf += ct * (-dy_inv * ((sy_r * fyc_r + fyl_r) - (sy_l * fyc_l + fyl_l)));
                }
            }
        }
    }
    if (g_mu_old) g_mu_old[c] += gmu;
    if (has_msf && g_msft) g_msft[c] += gmsf;
}

// Exact FP64 JVP for pd_renorm_apply
static __device__ __forceinline__
void pd_scale_jvp_eval(
    int k, int j, int i,
    const float* __restrict__ q0, const float* __restrict__ mu_old,
    const float* __restrict__ c1h, const float* __restrict__ c2h, const float* __restrict__ rdnw,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ msft,
    const double* __restrict__ d_q0, const double* __restrict__ d_mu_old,
    const double* __restrict__ d_fxl, const double* __restrict__ d_fxc,
    const double* __restrict__ d_fyl, const double* __restrict__ d_fyc,
    const double* __restrict__ d_fzl, const double* __restrict__ d_fzc,
    const double* __restrict__ d_msft,
    double dx_inv, double dy_inv, double dt, int ny, int nx,
    int has_msf, int open_x, int open_y,
    double& S_out, double& dS_out)
{
    double ph_low, fo; bool act;
    pd_scale_eval(k, j, i, q0, mu_old, c1h, c2h, rdnw, fxl, fxc, fyl, fyc, fzl, fzc, msft,
                  dx_inv, dy_inv, dt, ny, nx, has_msf, open_x, open_y, S_out, ph_low, fo, act);
    if (!act) { dS_out = 0.0; return; }
    size_t col = (size_t)j * nx + i;
    double chm0 = (double)c1h[k] * (double)mu_old[col] + (double)c2h[k];
    double dchm0 = d_mu_old ? (double)c1h[k] * d_mu_old[col] : 0.0;
    double m = has_msf ? (double)msft[col] : 1.0;
    double dm = (has_msf && d_msft) ? d_msft[col] : 0.0;
    double m2 = has_msf ? (m * m) : 1.0;
    double dm2 = has_msf ? (2.0 * m * dm) : 0.0;

    auto D = [](const double* p, size_t idx) { return p ? p[idx] : 0.0; };
    size_t xr = I3(k, j, i + 1, ny, nx + 1), xl = I3(k, j, i, ny, nx + 1);
    size_t yr = I3(k, j + 1, i, ny + 1, nx), yl = I3(k, j, i, ny + 1, nx);
    size_t zt = I3(k + 1, j, i, ny, nx),     zb = I3(k, j, i, ny, nx);

    double hdl = dx_inv * ((double)fxl[xr] - (double)fxl[xl]) + dy_inv * ((double)fyl[yr] - (double)fyl[yl]);
    double dhdl = dx_inv * (D(d_fxl, xr) - D(d_fxl, xl)) + dy_inv * (D(d_fyl, yr) - D(d_fyl, yl));
    double vdl = (double)rdnw[k] * ((double)fzl[zt] - (double)fzl[zb]);
    double dvdl = (double)rdnw[k] * (D(d_fzl, zt) - D(d_fzl, zb));
    double dph_low = dchm0 * (double)q0[zb] + chm0 * D(d_q0, zb)
                   - dt * (dm2 * hdl + m2 * dhdl + dm * vdl + m * dvdl);

    double fxcr = (double)fxc[xr], fxcl = (double)fxc[xl];
    double fycr = (double)fyc[yr], fycl = (double)fyc[yl];
    double fzct = (double)fzc[zt], fzcb = (double)fzc[zb];
    double hfo = dx_inv * (fmax(0.0, fxcr) - fmin(0.0, fxcl)) + dy_inv * (fmax(0.0, fycr) - fmin(0.0, fycl));
    double dhfo = dx_inv * ((fxcr > 0.0 ? D(d_fxc, xr) : 0.0) - (fxcl < 0.0 ? D(d_fxc, xl) : 0.0))
                + dy_inv * ((fycr > 0.0 ? D(d_fyc, yr) : 0.0) - (fycl < 0.0 ? D(d_fyc, yl) : 0.0));
    double vfo = (double)rdnw[k] * (fmin(0.0, fzct) - fmax(0.0, fzcb));
    double dvfo = (double)rdnw[k] * ((fzct < 0.0 ? D(d_fzc, zt) : 0.0) - (fzcb > 0.0 ? D(d_fzc, zb) : 0.0));
    double dfo = dt * (dm2 * hfo + m2 * dhfo + dm * vfo + m * dvfo);

#ifdef AD_SINGLE
    double den = fo + 1e-20 * PD_UNIT;
    dS_out = ((dph_low - (ph_low / den) * dfo) / den) * PD_UNIT;
#else
    double den = fo + 1e-20;
    dS_out = (dph_low * den - ph_low * dfo) / (den * den);
#endif
}

extern "C" __global__
void pd_renorm_jvp(
    const float* __restrict__ q0, const float* __restrict__ mu_old,
    const float* __restrict__ fxl, const float* __restrict__ fxc,
    const float* __restrict__ fyl, const float* __restrict__ fyc,
    const float* __restrict__ fzl, const float* __restrict__ fzc,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ msft,
    double dx_inv, double dy_inv, double dt,
    const double* __restrict__ d_q0, const double* __restrict__ d_mu_old,
    const double* __restrict__ d_fxl, const double* __restrict__ d_fxc,
    const double* __restrict__ d_fyl, const double* __restrict__ d_fyc,
    const double* __restrict__ d_fzl, const double* __restrict__ d_fzc,
    const double* __restrict__ d_msft, const double* __restrict__ d_t,
    double* __restrict__ j_t,
    int nz, int ny, int nx, int has_msf, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    auto eval_s = [&](int kk, int jj, int ii, double& sv, double& dsv) {
        pd_scale_jvp_eval(kk, jj, ii, q0, mu_old, c1h, c2h, rdnw, fxl, fxc, fyl, fyc, fzl, fzc, msft,
                          d_q0, d_mu_old, d_fxl, d_fxc, d_fyl, d_fyc, d_fzl, d_fzc, d_msft,
                          dx_inv, dy_inv, dt, ny, nx, has_msf, open_x, open_y, sv, dsv);
    };
    auto D = [](const double* p, size_t idx) { return p ? p[idx] : 0.0; };

    double sc, dsc;
    eval_s(k, j, i, sc, dsc);

    size_t xr = I3(k, j, i + 1, ny, nx + 1), xl = I3(k, j, i, ny, nx + 1);
    size_t yr = I3(k, j + 1, i, ny + 1, nx), yl = I3(k, j, i, ny + 1, nx);
    size_t zt = I3(k + 1, j, i, ny, nx),     zb = I3(k, j, i, ny, nx);

    double fxc_l = (double)fxc[xl], dfxc_l = D(d_fxc, xl);
    double fxc_r = (double)fxc[xr], dfxc_r = D(d_fxc, xr);
    double sx_l = 1.0, dsx_l = 0.0, sx_r = 1.0, dsx_r = 0.0;
    if (fxc_l > 0.0) eval_s(k, j, pwrap(i - 1, nx), sx_l, dsx_l);
    else if (fxc_l < 0.0) { sx_l = sc; dsx_l = dsc; }
    if (fxc_r > 0.0) { sx_r = sc; dsx_r = dsc; }
    else if (fxc_r < 0.0) eval_s(k, j, pwrap(i + 1, nx), sx_r, dsx_r);

    double fyc_l = (double)fyc[yl], dfyc_l = D(d_fyc, yl);
    double fyc_r = (double)fyc[yr], dfyc_r = D(d_fyc, yr);
    double sy_l = 1.0, dsy_l = 0.0, sy_r = 1.0, dsy_r = 0.0;
    if (fyc_l > 0.0) eval_s(k, pwrap(j - 1, ny), i, sy_l, dsy_l);
    else if (fyc_l < 0.0) { sy_l = sc; dsy_l = dsc; }
    if (fyc_r > 0.0) { sy_r = sc; dsy_r = dsc; }
    else if (fyc_r < 0.0) eval_s(k, pwrap(j + 1, ny), i, sy_r, dsy_r);

    double fzc_b = (double)fzc[zb], dfzc_b = D(d_fzc, zb);
    double fzc_t = (double)fzc[zt], dfzc_t = D(d_fzc, zt);
    double sz_b = 1.0, dsz_b = 0.0, sz_t = 1.0, dsz_t = 0.0;
    if (fzc_b > 0.0) { sz_b = sc; dsz_b = dsc; }
    else if (fzc_b < 0.0) eval_s(k - 1, j, i, sz_b, dsz_b);
    if (fzc_t < 0.0) { sz_t = sc; dsz_t = dsc; }
    else if (fzc_t > 0.0) eval_s(k + 1, j, i, sz_t, dsz_t);

    double m = has_msf ? (double)msft[(size_t)j * nx + i] : 1.0;
    double dm = (has_msf && d_msft) ? d_msft[(size_t)j * nx + i] : 0.0;

    double dt_tot = -(double)rdnw[k] * ((dsz_t * fzc_t + sz_t * dfzc_t + D(d_fzl, zt))
                                        - (dsz_b * fzc_b + sz_b * dfzc_b + D(d_fzl, zb)));
    if (!open_x || (i >= 1 && i <= nx - 2)) {
        double fx_diff = (sx_r * fxc_r + (double)fxl[xr]) - (sx_l * fxc_l + (double)fxl[xl]);
        double dfx_diff = (dsx_r * fxc_r + sx_r * dfxc_r + D(d_fxl, xr))
                        - (dsx_l * fxc_l + sx_l * dfxc_l + D(d_fxl, xl));
        dt_tot += -dx_inv * (dm * fx_diff + m * dfx_diff);
    }
    if (!open_y || (j >= 1 && j <= ny - 2)) {
        double fy_diff = (sy_r * fyc_r + (double)fyl[yr]) - (sy_l * fyc_l + (double)fyl[yl]);
        double dfy_diff = (dsy_r * fyc_r + sy_r * dfyc_r + D(d_fyl, yr))
                        - (dsy_l * fyc_l + sy_l * dfyc_l + D(d_fyl, yl));
        dt_tot += -dy_inv * (dm * fy_diff + m * dfy_diff);
    }
    j_t[zb] = D(d_t, zb) + dt_tot;
}
"""

_MOD: dict = {}

def _get_mod():
    return load_unit(_MOD, "pd_advection_ad", _CUDA_SRC, ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"),
                     "woof.ad.regional:pd_advection_ad")

def _ptr(arr):
    return arr.data.ptr if arr is not None else 0

def _cot(cotangents_out, idx):
    v = cotangents_out.get(idx)
    if v is None:
        return None
    return cp.ascontiguousarray(v, dtype=W.dtype)


# ---------------------------------------------------------------------------
# 14. pd_fluxes
# ---------------------------------------------------------------------------
def bwd_pd_fluxes(meta_launch, pre_args, cotangents_out, grads_in):
    dx, dy, dt = float(pre_args[12]), float(pre_args[13]), float(pre_args[14])
    nz, ny, nx = int(pre_args[21]), int(pre_args[22]), int(pre_args[23])
    has_msf, open_x, open_y, vorder = (
        int(pre_args[24]), int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    )
    cot_fxl = _cot(cotangents_out, 15)
    cot_fxc = _cot(cotangents_out, 16)
    cot_fyl = _cot(cotangents_out, 17)
    cot_fyc = _cot(cotangents_out, 18)
    cot_fzl = _cot(cotangents_out, 19)
    cot_fzc = _cot(cotangents_out, 20)
    if all(x is None for x in (cot_fxl, cot_fxc, cot_fyl, cot_fyc, cot_fzl, cot_fzc)):
        return

    need_msf_g = bool(has_msf and 11 in grads_in)
    bx_q0m1 = cp.empty((nz, ny, nx + 1), dtype=W.dtype)
    bx_q00  = cp.empty((nz, ny, nx + 1), dtype=W.dtype)
    bx_muf  = cp.empty((nz, ny, nx + 1), dtype=W.dtype)
    bx_msf  = cp.empty((nz, ny, nx + 1), dtype=W.dtype) if need_msf_g else None
    by_q0m1 = cp.empty((nz, ny + 1, nx), dtype=W.dtype)
    by_q00  = cp.empty((nz, ny + 1, nx), dtype=W.dtype)
    by_muf  = cp.empty((nz, ny + 1, nx), dtype=W.dtype)
    by_msf  = cp.empty((nz, ny + 1, nx), dtype=W.dtype) if need_msf_g else None
    bz_q0m1 = cp.empty((nz + 1, ny, nx), dtype=W.dtype)
    bz_q00  = cp.empty((nz + 1, ny, nx), dtype=W.dtype)
    bz_muf  = cp.empty((nz + 1, ny, nx), dtype=W.dtype)

    mod = _get_mod()
    bx = 128
    mod.get_function("pd_fluxes_bwd_p1")(
        ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            W.scalar(dx), W.scalar(dy), W.scalar(dt),
            np.uint64(_ptr(cot_fxl)), np.uint64(_ptr(cot_fxc)),
            np.uint64(_ptr(cot_fyl)), np.uint64(_ptr(cot_fyc)),
            np.uint64(_ptr(cot_fzl)), np.uint64(_ptr(cot_fzc)),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))), np.uint64(_ptr(grads_in.get(4))),
            bx_q0m1, bx_q00, bx_muf, np.uint64(_ptr(bx_msf)),
            by_q0m1, by_q00, by_muf, np.uint64(_ptr(by_msf)),
            bz_q0m1, bz_q00, bz_muf,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(has_msf), np.int32(open_x), np.int32(open_y), np.int32(vorder),
        ),
    )

    if 0 in grads_in or 1 in grads_in:
        mod.get_function("pd_fluxes_bwd_p2_q")(
            ((nx + bx - 1) // bx, ny, nz), (bx, 1, 1),
            (
                pre_args[2], pre_args[3], pre_args[4], pre_args[9], pre_args[10],
                np.uint64(_ptr(cot_fxc)), np.uint64(_ptr(cot_fyc)), np.uint64(_ptr(cot_fzc)),
                bx_q0m1, bx_q00, by_q0m1, by_q00, bz_q0m1, bz_q00,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(vorder),
            ),
        )

    if 5 in grads_in or (has_msf and 11 in grads_in):
        ncol = ny * nx
        mod.get_function("pd_fluxes_bwd_p2_col")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[6], bx_muf, np.uint64(_ptr(bx_msf)), by_muf, np.uint64(_ptr(by_msf)), bz_muf,
                np.uint64(_ptr(grads_in.get(5))), np.uint64(_ptr(grads_in.get(11))),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(has_msf), np.int32(open_x), np.int32(open_y),
            ),
        )


def jvp_pd_fluxes(pre_args, tangents_in):
    dx, dy, dt = float(pre_args[12]), float(pre_args[13]), float(pre_args[14])
    nz, ny, nx = int(pre_args[21]), int(pre_args[22]), int(pre_args[23])
    has_msf, open_x, open_y, vorder = (
        int(pre_args[24]), int(pre_args[25]), int(pre_args[26]), int(pre_args[27])
    )
    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_fxl = cp.zeros(pre_args[15].shape, dtype=W.dtype)
    j_fxc = cp.zeros(pre_args[16].shape, dtype=W.dtype)
    j_fyl = cp.zeros(pre_args[17].shape, dtype=W.dtype)
    j_fyc = cp.zeros(pre_args[18].shape, dtype=W.dtype)
    j_fzl = cp.zeros(pre_args[19].shape, dtype=W.dtype)
    j_fzc = cp.zeros(pre_args[20].shape, dtype=W.dtype)
    bx = 128
    _get_mod().get_function("pd_fluxes_jvp")(
        ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            W.scalar(dx), W.scalar(dy), W.scalar(dt),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))), np.uint64(_ptr(_t(4))),
            np.uint64(_ptr(_t(5))), np.uint64(_ptr(_t(11))),
            j_fxl, j_fxc, j_fyl, j_fyc, j_fzl, j_fzc,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(has_msf), np.int32(open_x), np.int32(open_y), np.int32(vorder),
        ),
    )
    return {15: j_fxl, 16: j_fxc, 17: j_fyl, 18: j_fyc, 19: j_fzl, 20: j_fzc}


# ---------------------------------------------------------------------------
# 15. pd_renorm_apply
# ---------------------------------------------------------------------------
def bwd_pd_renorm_apply(meta_launch, pre_args, cotangents_out, grads_in, *, hold_scale: bool = False):
    cot_t = _cot(cotangents_out, 15)
    if cot_t is None:
        return
    if 15 in grads_in:
        grads_in[15] += cot_t
    dx_inv, dy_inv, dt = float(pre_args[12]), float(pre_args[13]), float(pre_args[14])
    nz, ny, nx = int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    has_msf, open_x, open_y = int(pre_args[19]), int(pre_args[20]), int(pre_args[21])

    S_buf = cp.empty((nz, ny, nx), dtype=W.dtype)
    # held scale (Adjoint(limiters="held")): pass 2, the scale factor's own derivative, is not run and
    # pass 3 reads zero for its two products
    alloc = cp.zeros if hold_scale else cp.empty
    b_ph_low = alloc((nz, ny, nx), dtype=W.dtype)
    b_fo = alloc((nz, ny, nx), dtype=W.dtype)

    mod = _get_mod()
    bx = 128
    grid_cell = ((nx + bx - 1) // bx, ny, nz)
    mod.get_function("pd_renorm_bwd_p1_scale")(
        grid_cell, (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            pre_args[6], pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            W.scalar(dx_inv), W.scalar(dy_inv), W.scalar(dt),
            S_buf,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(has_msf), np.int32(open_x), np.int32(open_y),
        ),
    )
    if not hold_scale:
        mod.get_function("pd_renorm_bwd_p2_cell")(
            grid_cell, (bx, 1, 1),
            (
                pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
                pre_args[6], pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
                W.scalar(dx_inv), W.scalar(dy_inv), W.scalar(dt),
                cot_t, b_ph_low, b_fo, np.uint64(_ptr(grads_in.get(0))),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(has_msf), np.int32(open_x), np.int32(open_y),
            ),
        )
    if any(k in grads_in for k in (2, 3, 4, 5, 6, 7)):
        mod.get_function("pd_renorm_bwd_p3_faces")(
            ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1), (bx, 1, 1),
            (
                pre_args[3], pre_args[5], pre_args[7], pre_args[10], pre_args[11],
                W.scalar(dx_inv), W.scalar(dy_inv), W.scalar(dt),
                cot_t, S_buf, b_ph_low, b_fo,
                np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
                np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(5))),
                np.uint64(_ptr(grads_in.get(6))), np.uint64(_ptr(grads_in.get(7))),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(has_msf), np.int32(open_x), np.int32(open_y),
            ),
        )
    if 1 in grads_in or (has_msf and 11 in grads_in):
        ncol = ny * nx
        mod.get_function("pd_renorm_bwd_p3_col")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[0], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
                pre_args[6], pre_args[7], pre_args[8], pre_args[10], pre_args[11],
                W.scalar(dx_inv), W.scalar(dy_inv), W.scalar(dt),
                cot_t, S_buf, b_ph_low, b_fo,
                np.uint64(_ptr(grads_in.get(1))), np.uint64(_ptr(grads_in.get(11))),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(has_msf), np.int32(open_x), np.int32(open_y),
            ),
        )


def jvp_pd_renorm_apply(pre_args, tangents_in, *, hold_scale: bool = False):
    dx_inv, dy_inv, dt = float(pre_args[12]), float(pre_args[13]), float(pre_args[14])
    nz, ny, nx = int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    has_msf, open_x, open_y = int(pre_args[19]), int(pre_args[20]), int(pre_args[21])
    t_keep = {k: cp.ascontiguousarray(v, dtype=W.dtype) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_t = cp.zeros(pre_args[15].shape, dtype=W.dtype)
    bx = 128
    (_get_held_mod() if hold_scale else _get_mod()).get_function("pd_renorm_jvp")(
        ((nx + bx - 1) // bx, ny, nz), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3], pre_args[4], pre_args[5],
            pre_args[6], pre_args[7], pre_args[8], pre_args[9], pre_args[10], pre_args[11],
            W.scalar(dx_inv), W.scalar(dy_inv), W.scalar(dt),
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(5))),
            np.uint64(_ptr(_t(6))), np.uint64(_ptr(_t(7))),
            np.uint64(_ptr(_t(11))), np.uint64(_ptr(_t(15))),
            j_t,
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(has_msf), np.int32(open_x), np.int32(open_y),
        ),
    )
    return {15: j_t}


# ---------------------------------------------------------------------------
# Held limiter (Adjoint(limiters="held")): the renormalisation factor is held
# ---------------------------------------------------------------------------
_HELD_ANCHOR_LINES = ["                          dx_inv, dy_inv, dt, ny, nx, has_msf, open_x, open_y, sv, dsv);",
                      "    };",
                      "    auto D = [](const double* p, size_t idx) { return p ? p[idx] : 0.0; };"]
_HELD_MOD: dict = {}


def _get_held_mod():
    """The module with pd_renorm_jvp's scale-factor tangent set to zero (edited at load time)."""
    nl = chr(10)
    anchor = nl.join(_HELD_ANCHOR_LINES) + nl
    n = _CUDA_SRC.count(anchor)
    if n != 1:
        raise RuntimeError(f"limiters='held': the pd_renorm_jvp anchor is found {n} times (expected once)")
    held = nl.join(_HELD_ANCHOR_LINES[:1] + ["        dsv = 0.0;"] + _HELD_ANCHOR_LINES[1:]) + nl
    return load_unit(_HELD_MOD, "held", _CUDA_SRC.replace(anchor, held, 1),
                     ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"),
                     "woof.ad.regional:pd_advection_ad+held:limiters")


def held_handlers() -> tuple[dict, dict]:
    """(adjoint, tangent-linear) handlers of pd_renorm_apply with its renormalisation factor held."""
    return ({"pd_renorm_apply": lambda m, pa, co, gi: bwd_pd_renorm_apply(m, pa, co, gi, hold_scale=True)},
            {"pd_renorm_apply": lambda pa, ti: jvp_pd_renorm_apply(pa, ti, hold_scale=True)})
