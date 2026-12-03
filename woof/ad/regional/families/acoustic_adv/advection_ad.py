# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""adjoint & JVP for advection.cu kernels:
  - flux_div_scalar
  - flux_div_u
  - flux_div_v
  - flux_div_w

bitwise deterministic (zero floating-point atomicAdd).
Uses 2-pass Face-Cotangent + Gather-Transpose decomposition in FP64.
Supports all runtime flags: open_x, open_y, has_msf, spec, vorder (2,3,4,5,6).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

_CUDA_SRC = r"""
#define I3(k, j, i, ny, nx) ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (ny) * (nxs) + (size_t)(j) * (nxs) + (i))

static __device__ __forceinline__ int pwrap(int i, int n)
{
    int r = i % n;
    return r < 0 ? r + n : r;
}

static __device__ __forceinline__ double sgn_d(double v)
{
    return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
}

// ---- Exact FP64 flux values & partial derivatives ----
// Flux5 (horizontal upwind-biased: -|vel|*D)
static __device__ __forceinline__
double flux5_d(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (vel * c - fabs(vel) * d) * (1.0 / 60.0);
}

static __device__ __forceinline__
double flux5_dvel(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (c - sgn_d(vel) * d) * (1.0 / 60.0);
}

static __device__ __forceinline__
double flux5_dq(int slot, double vel)
{
    // slot in 0..5 -> qm3, qm2, qm1, q0, qp1, qp2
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

// Flux5v (vertical Omega-signed: +|vel|*D)
static __device__ __forceinline__
double flux5v_d(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (vel * c + fabs(vel) * d) * (1.0 / 60.0);
}

static __device__ __forceinline__
double flux5v_dvel(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    double c = 37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3);
    double d = 10.0 * (q0 - qm1) - 5.0 * (qp1 - qm2) + (qp2 - qm3);
    return (c + sgn_d(vel) * d) * (1.0 / 60.0);
}

static __device__ __forceinline__
double flux5v_dq(int slot, double vel)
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

// Flux3h (horizontal 3rd order: -|vel|*D)
static __device__ __forceinline__
double flux3h_d(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (vel * c - fabs(vel) * d) * (1.0 / 12.0);
}

static __device__ __forceinline__
double flux3h_dvel(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (c - sgn_d(vel) * d) * (1.0 / 12.0);
}

static __device__ __forceinline__
double flux3h_dq(int slot, double vel)
{
    // slot in 0..3 -> qm2, qm1, q0, qp1
    double a = fabs(vel);
    switch (slot) {
        case 0: return (-vel - a) * (1.0 / 12.0);
        case 1: return ( 7.0 * vel + 3.0 * a) * (1.0 / 12.0);
        case 2: return ( 7.0 * vel - 3.0 * a) * (1.0 / 12.0);
        case 3: return (-vel + a) * (1.0 / 12.0);
    }
    return 0.0;
}

// Flux3 (vertical Omega-signed: +|vel|*D)
static __device__ __forceinline__
double flux3_d(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (vel * c + fabs(vel) * d) * (1.0 / 12.0);
}

static __device__ __forceinline__
double flux3_dvel(double qm2, double qm1, double q0, double qp1, double vel)
{
    double c = 7.0 * (q0 + qm1) - (qp1 + qm2);
    double d = 3.0 * (q0 - qm1) - (qp1 - qm2);
    return (c + sgn_d(vel) * d) * (1.0 / 12.0);
}

static __device__ __forceinline__
double flux3_dq(int slot, double vel)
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

static __device__ __forceinline__
double flux4_d(double qm2, double qm1, double q0, double qp1, double vel)
{
    return vel * (7.0 * (q0 + qm1) - (qp1 + qm2)) * (1.0 / 12.0);
}
static __device__ __forceinline__
double flux4_dvel(double qm2, double qm1, double q0, double qp1)
{
    return (7.0 * (q0 + qm1) - (qp1 + qm2)) * (1.0 / 12.0);
}
static __device__ __forceinline__
double flux4_dq(int slot, double vel)
{
    switch (slot) {
        case 0: return -vel * (1.0 / 12.0);
        case 1: return 7.0 * vel * (1.0 / 12.0);
        case 2: return 7.0 * vel * (1.0 / 12.0);
        case 3: return -vel * (1.0 / 12.0);
    }
    return 0.0;
}

static __device__ __forceinline__
double flux6_d(double qm3, double qm2, double qm1, double q0, double qp1, double qp2, double vel)
{
    return vel * (37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3)) * (1.0 / 60.0);
}
static __device__ __forceinline__
double flux6_dvel(double qm3, double qm2, double qm1, double q0, double qp1, double qp2)
{
    return (37.0 * (q0 + qm1) - 8.0 * (qp1 + qm2) + (qp2 + qm3)) * (1.0 / 60.0);
}
static __device__ __forceinline__
double flux6_dq(int slot, double vel)
{
    switch (slot) {
        case 0: return vel * (1.0 / 60.0);
        case 1: return -8.0 * vel * (1.0 / 60.0);
        case 2: return 37.0 * vel * (1.0 / 60.0);
        case 3: return 37.0 * vel * (1.0 / 60.0);
        case 4: return -8.0 * vel * (1.0 / 60.0);
        case 5: return vel * (1.0 / 60.0);
    }
    return 0.0;
}

// Generic 1D cell-face operator: evaluates F and dF/dvel along a 1D line with base+stride
static __device__ __forceinline__
void cell_face_val_dvel(
    const float* __restrict__ q, size_t base, size_t stride,
    int f, int n, int is_open, double vel,
    double& F_out, double& dF_dvel)
{
    if (is_open) {
        if (f <= 0 || f >= n) { F_out = 0.0; dF_dvel = 0.0; return; }
        int d = min(f, n - f);
        if (d == 1) {
            double qm1 = (double)q[base + (size_t)(f - 1) * stride];
            double q0  = (double)q[base + (size_t)f * stride];
            F_out = 0.5 * vel * (q0 + qm1);
            dF_dvel = 0.5 * (q0 + qm1);
        } else if (d == 2) {
            double qm2 = (double)q[base + (size_t)(f - 2) * stride];
            double qm1 = (double)q[base + (size_t)(f - 1) * stride];
            double q0  = (double)q[base + (size_t)f * stride];
            double qp1 = (double)q[base + (size_t)(f + 1) * stride];
            F_out = flux3h_d(qm2, qm1, q0, qp1, vel);
            dF_dvel = flux3h_dvel(qm2, qm1, q0, qp1, vel);
        } else {
            double qm3 = (double)q[base + (size_t)(f - 3) * stride];
            double qm2 = (double)q[base + (size_t)(f - 2) * stride];
            double qm1 = (double)q[base + (size_t)(f - 1) * stride];
            double q0  = (double)q[base + (size_t)f * stride];
            double qp1 = (double)q[base + (size_t)(f + 1) * stride];
            double qp2 = (double)q[base + (size_t)(f + 2) * stride];
            F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
            dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, vel);
        }
    } else {
        double qm3 = (double)q[base + (size_t)pwrap(f - 3, n) * stride];
        double qm2 = (double)q[base + (size_t)pwrap(f - 2, n) * stride];
        double qm1 = (double)q[base + (size_t)pwrap(f - 1, n) * stride];
        double q0  = (double)q[base + (size_t)pwrap(f,     n) * stride];
        double qp1 = (double)q[base + (size_t)pwrap(f + 1, n) * stride];
        double qp2 = (double)q[base + (size_t)pwrap(f + 2, n) * stride];
        F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
        dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, vel);
    }
}

// Generic 1D cell-face dF/dq[idx] for a given face f and cell idx
static __device__ __forceinline__
double cell_face_dq_at(int f, int idx, int n, int is_open, double vel)
{
    if (is_open) {
        if (f <= 0 || f >= n) return 0.0;
        int d = min(f, n - f);
        if (d == 1) {
            if (idx == f - 1 || idx == f) return 0.5 * vel;
            return 0.0;
        } else if (d == 2) {
            int slot = idx - (f - 2);
            if (slot >= 0 && slot < 4) return flux3h_dq(slot, vel);
            return 0.0;
        } else {
            int slot = idx - (f - 3);
            if (slot >= 0 && slot < 6) return flux5_dq(slot, vel);
            return 0.0;
        }
    } else {
        double sum = 0.0;
        for (int s = 0; s < 6; ++s) {
            if (pwrap(f - 3 + s, n) == idx) sum += flux5_dq(s, vel);
        }
        return sum;
    }
}

// Vertical half-level zface_half value & dvel
static __device__ __forceinline__
void zface_half_val_dvel(
    const float* __restrict__ q, size_t col_off, size_t kstride,
    int kf, int nz, double vel,
    const float* __restrict__ fnm, const float* __restrict__ fnp, int vorder,
    double& F_out, double& dF_dvel)
{
    if (kf <= 0 || kf >= nz) { F_out = 0.0; dF_dvel = 0.0; return; }
    if (vorder == 2 || kf == 1 || kf == nz - 1) {
        double q0 = (double)q[col_off + (size_t)kf * kstride];
        double qm1 = (double)q[col_off + (size_t)(kf - 1) * kstride];
        double val = (double)fnm[kf] * q0 + (double)fnp[kf] * qm1;
        F_out = vel * val;
        dF_dvel = val;
        return;
    }
    if (vorder == 6 && kf >= 3 && kf <= nz - 3) {
        double qm3 = (double)q[col_off + (size_t)(kf - 3) * kstride];
        double qm2 = (double)q[col_off + (size_t)(kf - 2) * kstride];
        double qm1 = (double)q[col_off + (size_t)(kf - 1) * kstride];
        double q0  = (double)q[col_off + (size_t)kf * kstride];
        double qp1 = (double)q[col_off + (size_t)(kf + 1) * kstride];
        double qp2 = (double)q[col_off + (size_t)(kf + 2) * kstride];
        F_out = flux6_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
        dF_dvel = flux6_dvel(qm3, qm2, qm1, q0, qp1, qp2);
        return;
    }
    if (vorder == 4 || vorder == 6) {
        double qm2 = (double)q[col_off + (size_t)(kf - 2) * kstride];
        double qm1 = (double)q[col_off + (size_t)(kf - 1) * kstride];
        double q0  = (double)q[col_off + (size_t)kf * kstride];
        double qp1 = (double)q[col_off + (size_t)(kf + 1) * kstride];
        F_out = flux4_d(qm2, qm1, q0, qp1, vel);
        dF_dvel = flux4_dvel(qm2, qm1, q0, qp1);
        return;
    }
    if (vorder == 5 && kf >= 3 && kf <= nz - 3) {
        double qm3 = (double)q[col_off + (size_t)(kf - 3) * kstride];
        double qm2 = (double)q[col_off + (size_t)(kf - 2) * kstride];
        double qm1 = (double)q[col_off + (size_t)(kf - 1) * kstride];
        double q0  = (double)q[col_off + (size_t)kf * kstride];
        double qp1 = (double)q[col_off + (size_t)(kf + 1) * kstride];
        double qp2 = (double)q[col_off + (size_t)(kf + 2) * kstride];
        F_out = flux5v_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
        dF_dvel = flux5v_dvel(qm3, qm2, qm1, q0, qp1, qp2, vel);
        return;
    }
    double qm2 = (double)q[col_off + (size_t)(kf - 2) * kstride];
    double qm1 = (double)q[col_off + (size_t)(kf - 1) * kstride];
    double q0  = (double)q[col_off + (size_t)kf * kstride];
    double qp1 = (double)q[col_off + (size_t)(kf + 1) * kstride];
    F_out = flux3_d(qm2, qm1, q0, qp1, vel);
    dF_dvel = flux3_dvel(qm2, qm1, q0, qp1, vel);
}

static __device__ __forceinline__
double zface_half_dq_at(int kf, int k, int nz, double vel,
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
        return (s >= 0 && s < 6) ? flux6_dq(s, vel) : 0.0;
    }
    if (vorder == 4 || vorder == 6) {
        int s = k - (kf - 2);
        return (s >= 0 && s < 4) ? flux4_dq(s, vel) : 0.0;
    }
    if (vorder == 5 && kf >= 3 && kf <= nz - 3) {
        int s = k - (kf - 3);
        return (s >= 0 && s < 6) ? flux5v_dq(s, vel) : 0.0;
    }
    int s = k - (kf - 2);
    return (s >= 0 && s < 4) ? flux3_dq(s, vel) : 0.0;
}

// Vertical mass-level face m = 0..nz-1 for flux_div_w
static __device__ __forceinline__
void zface_w_val_dvel(
    const float* __restrict__ w, size_t col_off, size_t kstride,
    int m, int nz, double vel, int vorder,
    double& F_out, double& dF_dvel)
{
    if (m < 0 || m >= nz) { F_out = 0.0; dF_dvel = 0.0; return; }
    if (vorder == 2 || m == 0 || m == nz - 1) {
        double wm = (double)w[col_off + (size_t)m * kstride];
        double wp = (double)w[col_off + (size_t)(m + 1) * kstride];
        F_out = 0.5 * vel * (wm + wp);
        dF_dvel = 0.5 * (wm + wp);
        return;
    }
    if (vorder == 6 && m >= 2 && m <= nz - 3) {
        double qm3 = (double)w[col_off + (size_t)(m - 2) * kstride];
        double qm2 = (double)w[col_off + (size_t)(m - 1) * kstride];
        double qm1 = (double)w[col_off + (size_t)m * kstride];
        double q0  = (double)w[col_off + (size_t)(m + 1) * kstride];
        double qp1 = (double)w[col_off + (size_t)(m + 2) * kstride];
        double qp2 = (double)w[col_off + (size_t)(m + 3) * kstride];
        F_out = flux6_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
        dF_dvel = flux6_dvel(qm3, qm2, qm1, q0, qp1, qp2);
        return;
    }
    if (vorder == 4 || vorder == 6) {
        double qm2 = (double)w[col_off + (size_t)(m - 1) * kstride];
        double qm1 = (double)w[col_off + (size_t)m * kstride];
        double q0  = (double)w[col_off + (size_t)(m + 1) * kstride];
        double qp1 = (double)w[col_off + (size_t)(m + 2) * kstride];
        F_out = flux4_d(qm2, qm1, q0, qp1, vel);
        dF_dvel = flux4_dvel(qm2, qm1, q0, qp1);
        return;
    }
    if (vorder == 5 && m >= 2 && m <= nz - 3) {
        double qm3 = (double)w[col_off + (size_t)(m - 2) * kstride];
        double qm2 = (double)w[col_off + (size_t)(m - 1) * kstride];
        double qm1 = (double)w[col_off + (size_t)m * kstride];
        double q0  = (double)w[col_off + (size_t)(m + 1) * kstride];
        double qp1 = (double)w[col_off + (size_t)(m + 2) * kstride];
        double qp2 = (double)w[col_off + (size_t)(m + 3) * kstride];
        F_out = flux5v_d(qm3, qm2, qm1, q0, qp1, qp2, vel);
        dF_dvel = flux5v_dvel(qm3, qm2, qm1, q0, qp1, qp2, vel);
        return;
    }
    double qm2 = (double)w[col_off + (size_t)(m - 1) * kstride];
    double qm1 = (double)w[col_off + (size_t)m * kstride];
    double q0  = (double)w[col_off + (size_t)(m + 1) * kstride];
    double qp1 = (double)w[col_off + (size_t)(m + 2) * kstride];
    F_out = flux3_d(qm2, qm1, q0, qp1, vel);
    dF_dvel = flux3_dvel(qm2, qm1, q0, qp1, vel);
}

static __device__ __forceinline__
double zface_w_dq_at(int m, int k, int nz, double vel, int vorder)
{
    if (m < 0 || m >= nz) return 0.0;
    if (vorder == 2 || m == 0 || m == nz - 1) {
        return (k == m || k == m + 1) ? 0.5 * vel : 0.0;
    }
    if (vorder == 6 && m >= 2 && m <= nz - 3) {
        int s = k - (m - 2);
        return (s >= 0 && s < 6) ? flux6_dq(s, vel) : 0.0;
    }
    if (vorder == 4 || vorder == 6) {
        int s = k - (m - 1);
        return (s >= 0 && s < 4) ? flux4_dq(s, vel) : 0.0;
    }
    if (vorder == 5 && m >= 2 && m <= nz - 3) {
        int s = k - (m - 2);
        return (s >= 0 && s < 6) ? flux5v_dq(s, vel) : 0.0;
    }
    int s = k - (m - 1);
    return (s >= 0 && s < 4) ? flux3_dq(s, vel) : 0.0;
}

// ============================================================================
// 1. flux_div_scalar: BWD (face-cotangent + gather-transpose) + FP64 JVP
// ============================================================================

// Direct on-the-fly face-cotangent helpers for flux_div_scalar (eliminates 3x 3D intermediate arrays)
static __device__ __forceinline__
double scalar_cot_fx_d(const double* __restrict__ cot_t, const float* __restrict__ msf,
                       double dx_inv, int k, int j, int f, int ny, int nx, int open_x, int has_msf)
{
    double cf = 0.0;
    if (f < nx && !(open_x && (f == 0 || f == nx - 1))) {
        double m = has_msf ? (double)msf[(size_t)j * nx + f] : 1.0;
        cf += m * dx_inv * cot_t[I3(k, j, f, ny, nx)];
    }
    if (f > 0 && !(open_x && (f - 1 == 0 || f - 1 == nx - 1))) {
        double m = has_msf ? (double)msf[(size_t)j * nx + (f - 1)] : 1.0;
        cf -= m * dx_inv * cot_t[I3(k, j, f - 1, ny, nx)];
    }
    return cf;
}

static __device__ __forceinline__
double scalar_cot_fy_d(const double* __restrict__ cot_t, const float* __restrict__ msf,
                       double dy_inv, int k, int g, int i, int ny, int nx, int open_y, int has_msf)
{
    double cf = 0.0;
    if (g < ny && !(open_y && (g == 0 || g == ny - 1))) {
        double m = has_msf ? (double)msf[(size_t)g * nx + i] : 1.0;
        cf += m * dy_inv * cot_t[I3(k, g, i, ny, nx)];
    }
    if (g > 0 && !(open_y && (g - 1 == 0 || g - 1 == ny - 1))) {
        double m = has_msf ? (double)msf[(size_t)(g - 1) * nx + i] : 1.0;
        cf -= m * dy_inv * cot_t[I3(k, g - 1, i, ny, nx)];
    }
    return cf;
}

static __device__ __forceinline__
double scalar_cot_fz_d(const double* __restrict__ cot_t, const float* __restrict__ rdnw,
                       int kf, int j, int i, int nz, int ny, int nx)
{
    double cf = 0.0;
    if (kf < nz) cf += (double)rdnw[kf] * cot_t[I3(kf, j, i, ny, nx)];
    if (kf > 0)  cf -= (double)rdnw[kf - 1] * cot_t[I3(kf - 1, j, i, ny, nx)];
    return cf;
}

extern "C" __global__
void flux_div_scalar_bwd_faces_direct(
    const float* __restrict__ q,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    if (g_ru && j < ny && k < nz) {
        size_t uix = I3(k, j, i, ny, nx + 1);
        if (i >= 4 && i <= nx - 4) {
            size_t row = (size_t)k * (size_t)ny * (size_t)nx + (size_t)j * (size_t)nx;
            size_t mrow = (size_t)j * (size_t)nx;
            double m1 = has_msf ? (double)msf[mrow + (size_t)i] : 1.0;
            double m0 = has_msf ? (double)msf[mrow + (size_t)(i - 1)] : 1.0;
            double cf = dx_inv * (m1 * cot_t[row + (size_t)i] - m0 * cot_t[row + (size_t)(i - 1)]);
            if (cf != 0.0) {
                double qm3 = (double)q[row + (size_t)(i - 3)];
                double qm2 = (double)q[row + (size_t)(i - 2)];
                double qm1 = (double)q[row + (size_t)(i - 1)];
                double q0  = (double)q[row + (size_t)i];
                double qp1 = (double)q[row + (size_t)(i + 1)];
                double qp2 = (double)q[row + (size_t)(i + 2)];
                g_ru[uix] += cf * flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, (double)ru[uix]);
            }
        } else {
        double cf = scalar_cot_fx_d(cot_t, msf, dx_inv, k, j, i, ny, nx, open_x, has_msf);
        double gru = 0.0;
        if (cf != 0.0) {
            double F, dvel;
            cell_face_val_dvel(q, I3(k, j, 0, ny, nx), 1, i, nx, open_x, (double)ru[uix], F, dvel);
            gru += cf * dvel;
        }
        if (open_x && !spec) {
            if (i == 0 || i == 1) {
                double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                double ru0 = (double)ru[I3(k, j, 0, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, 1, ny, nx + 1)];
                double avg = 0.5 * (ru0 + ru1);
                double dq = (double)q[I3(k, j, 1, ny, nx)] - (double)q[I3(k, j, 0, ny, nx)];
                double q0 = (double)q[I3(k, j, 0, ny, nx)];
                double d_ub = (avg < 0.0) ? 0.5 : 0.0;
                double d_diff = (i == 1) ? 1.0 : -1.0;
                gru += (-dx_inv * ct0) * (d_ub * dq + q0 * d_diff);
            }
            if (i == nx - 1 || i == nx) {
                double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                double ru0 = (double)ru[I3(k, j, nx - 1, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, nx, ny, nx + 1)];
                double avg = 0.5 * (ru0 + ru1);
                double dq = (double)q[I3(k, j, nx - 1, ny, nx)] - (double)q[I3(k, j, nx - 2, ny, nx)];
                double q1 = (double)q[I3(k, j, nx - 1, ny, nx)];
                double d_ub = (avg > 0.0) ? 0.5 : 0.0;
                double d_diff = (i == nx) ? 1.0 : -1.0;
                gru += (-dx_inv * ct1) * (d_ub * dq + q1 * d_diff);
            }
        }
        g_ru[uix] += gru;
        }
    }

    if (g_rv && i < nx && k < nz) {
        size_t vix = I3(k, j, i, ny + 1, nx);
        if (j >= 4 && j <= ny - 4) {
            size_t kbase = (size_t)k * (size_t)ny * (size_t)nx;
            double m1 = has_msf ? (double)msf[(size_t)j * (size_t)nx + (size_t)i] : 1.0;
            double m0 = has_msf ? (double)msf[(size_t)(j - 1) * (size_t)nx + (size_t)i] : 1.0;
            double cf = dy_inv * (m1 * cot_t[kbase + (size_t)j * (size_t)nx + (size_t)i]
                                - m0 * cot_t[kbase + (size_t)(j - 1) * (size_t)nx + (size_t)i]);
            if (cf != 0.0) {
                double qm3 = (double)q[kbase + (size_t)(j - 3) * (size_t)nx + (size_t)i];
                double qm2 = (double)q[kbase + (size_t)(j - 2) * (size_t)nx + (size_t)i];
                double qm1 = (double)q[kbase + (size_t)(j - 1) * (size_t)nx + (size_t)i];
                double q0  = (double)q[kbase + (size_t)j * (size_t)nx + (size_t)i];
                double qp1 = (double)q[kbase + (size_t)(j + 1) * (size_t)nx + (size_t)i];
                double qp2 = (double)q[kbase + (size_t)(j + 2) * (size_t)nx + (size_t)i];
                g_rv[vix] += cf * flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, (double)rv[vix]);
            }
        } else {
        double cf = scalar_cot_fy_d(cot_t, msf, dy_inv, k, j, i, ny, nx, open_y, has_msf);
        double grv = 0.0;
        if (cf != 0.0) {
            double F, dvel;
            cell_face_val_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, (double)rv[vix], F, dvel);
            grv += cf * dvel;
        }
        if (open_y && !spec) {
            if (j == 0 || j == 1) {
                double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                double rv0 = (double)rv[I3(k, 0, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, 1, i, ny + 1, nx)];
                double avg = 0.5 * (rv0 + rv1);
                double dq = (double)q[I3(k, 1, i, ny, nx)] - (double)q[I3(k, 0, i, ny, nx)];
                double q0 = (double)q[I3(k, 0, i, ny, nx)];
                double d_vb = (avg < 0.0) ? 0.5 : 0.0;
                double d_diff = (j == 1) ? 1.0 : -1.0;
                grv += (-dy_inv * ct0) * (d_vb * dq + q0 * d_diff);
            }
            if (j == ny - 1 || j == ny) {
                double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                double rv0 = (double)rv[I3(k, ny - 1, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, ny, i, ny + 1, nx)];
                double avg = 0.5 * (rv0 + rv1);
                double dq = (double)q[I3(k, ny - 1, i, ny, nx)] - (double)q[I3(k, ny - 2, i, ny, nx)];
                double q1 = (double)q[I3(k, ny - 1, i, ny, nx)];
                double d_vb = (avg > 0.0) ? 0.5 : 0.0;
                double d_diff = (j == ny) ? 1.0 : -1.0;
                grv += (-dy_inv * ct1) * (d_vb * dq + q1 * d_diff);
            }
        }
        g_rv[vix] += grv;
        }
    }

    if (g_rw && i < nx && j < ny && k > 0 && k < nz) {
        size_t wix = I3(k, j, i, ny, nx);
        double cf = scalar_cot_fz_d(cot_t, rdnw, k, j, i, nz, ny, nx);
        if (cf != 0.0) {
            double F, dvel;
            zface_half_val_dvel(q, (size_t)j * nx + i, (size_t)ny * nx, k, nz, (double)rw[wix], fnm, fnp, vorder, F, dvel);
            g_rw[wix] += cf * dvel;
        }
    }
}

extern "C" __global__
void flux_div_scalar_bwd_q_direct(
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ g_q,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz || !g_q) return;

    // Fast branchless interior path (>90% of domain): 5th-order horizontal,
    // zero divisions, cached cot_t loads, zero switch branches.
    if (i >= 5 && i <= nx - 6 && j >= 5 && j <= ny - 6) {
        double gq = 0.0;
        const size_t row = (size_t)k * (size_t)ny * (size_t)nx + (size_t)j * (size_t)nx;
        const size_t urow = (size_t)k * (size_t)ny * (size_t)(nx + 1) + (size_t)j * (size_t)(nx + 1);
        const size_t mrow = (size_t)j * (size_t)nx;

        double cx[7];
        #pragma unroll
        for (int d = -3; d <= 3; ++d) {
            double m = has_msf ? (double)msf[mrow + (size_t)(i + d)] : 1.0;
            cx[d + 3] = m * cot_t[row + (size_t)(i + d)];
        }
        double gx = 0.0;
        { double v = (double)ru[urow + (size_t)(i - 2)], a = fabs(v); gx += (cx[1] - cx[0]) * (v - a); }
        { double v = (double)ru[urow + (size_t)(i - 1)], a = fabs(v); gx += (cx[2] - cx[1]) * (-8.0 * v + 5.0 * a); }
        { double v = (double)ru[urow + (size_t)(i    )], a = fabs(v); gx += (cx[3] - cx[2]) * (37.0 * v - 10.0 * a); }
        { double v = (double)ru[urow + (size_t)(i + 1)], a = fabs(v); gx += (cx[4] - cx[3]) * (37.0 * v + 10.0 * a); }
        { double v = (double)ru[urow + (size_t)(i + 2)], a = fabs(v); gx += (cx[5] - cx[4]) * (-8.0 * v - 5.0 * a); }
        { double v = (double)ru[urow + (size_t)(i + 3)], a = fabs(v); gx += (cx[6] - cx[5]) * (v + a); }
        gq += gx * (dx_inv * (1.0 / 60.0));

        const size_t kbase = (size_t)k * (size_t)ny * (size_t)nx;
        const size_t vkbase = (size_t)k * (size_t)(ny + 1) * (size_t)nx;
        double cy[7];
        #pragma unroll
        for (int d = -3; d <= 3; ++d) {
            size_t jo = (size_t)(j + d) * (size_t)nx + (size_t)i;
            double m = has_msf ? (double)msf[jo] : 1.0;
            cy[d + 3] = m * cot_t[kbase + jo];
        }
        double gy = 0.0;
        { double v = (double)rv[vkbase + (size_t)(j - 2) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[1] - cy[0]) * (v - a); }
        { double v = (double)rv[vkbase + (size_t)(j - 1) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[2] - cy[1]) * (-8.0 * v + 5.0 * a); }
        { double v = (double)rv[vkbase + (size_t)(j    ) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[3] - cy[2]) * (37.0 * v - 10.0 * a); }
        { double v = (double)rv[vkbase + (size_t)(j + 1) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[4] - cy[3]) * (37.0 * v + 10.0 * a); }
        { double v = (double)rv[vkbase + (size_t)(j + 2) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[5] - cy[4]) * (-8.0 * v - 5.0 * a); }
        { double v = (double)rv[vkbase + (size_t)(j + 3) * (size_t)nx + (size_t)i], a = fabs(v); gy += (cy[6] - cy[5]) * (v + a); }
        gq += gy * (dy_inv * (1.0 / 60.0));

        const size_t st = (size_t)ny * (size_t)nx;
        const size_t col = (size_t)j * (size_t)nx + (size_t)i;
        int kf0 = max(1, k - 2), kf1 = min(nz - 1, k + 3);
        for (int kf = kf0; kf <= kf1; ++kf) {
            double cf = (double)rdnw[kf] * cot_t[(size_t)kf * st + col]
                      - (double)rdnw[kf - 1] * cot_t[(size_t)(kf - 1) * st + col];
            if (cf != 0.0) gq += cf * zface_half_dq_at(kf, k, nz, (double)rw[(size_t)kf * st + col], fnm, fnp, vorder);
        }
        g_q[row + (size_t)i] += gq;
        return;
    }

    double gq = 0.0;

    if (open_x) {
        int f0 = max(1, i - 2), f1 = min(nx - 1, i + 3);
        for (int f = f0; f <= f1; ++f) {
            double cf = scalar_cot_fx_d(cot_t, msf, dx_inv, k, j, f, ny, nx, 1, has_msf);
            if (cf != 0.0) gq += cf * cell_face_dq_at(f, i, nx, 1, (double)ru[I3(k, j, f, ny, nx + 1)]);
        }
        if (!spec) {
            if (i == 0 || i == 1) {
                double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                double ru0 = (double)ru[I3(k, j, 0, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, 1, ny, nx + 1)];
                double ub = fmin(0.5 * (ru0 + ru1), 0.0);
                if (i == 0) gq += (-dx_inv * ct0) * (-ub + (ru1 - ru0));
                if (i == 1) gq += (-dx_inv * ct0) * (ub);
            }
            if (i == nx - 1 || i == nx - 2) {
                double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                double ru0 = (double)ru[I3(k, j, nx - 1, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, nx, ny, nx + 1)];
                double ub = fmax(0.5 * (ru0 + ru1), 0.0);
                if (i == nx - 1) gq += (-dx_inv * ct1) * (ub + (ru1 - ru0));
                if (i == nx - 2) gq += (-dx_inv * ct1) * (-ub);
            }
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
        for (int m = 0; m < nf; ++m) {
            int f = fs[m];
            double cf = scalar_cot_fx_d(cot_t, msf, dx_inv, k, j, f, ny, nx, 0, has_msf);
            if (cf != 0.0) gq += cf * cell_face_dq_at(f, i, nx, 0, (double)ru[I3(k, j, f, ny, nx + 1)]);
        }
    }

    if (open_y) {
        int g0 = max(1, j - 2), g1 = min(ny - 1, j + 3);
        for (int g = g0; g <= g1; ++g) {
            double cf = scalar_cot_fy_d(cot_t, msf, dy_inv, k, g, i, ny, nx, 1, has_msf);
            if (cf != 0.0) gq += cf * cell_face_dq_at(g, j, ny, 1, (double)rv[I3(k, g, i, ny + 1, nx)]);
        }
        if (!spec) {
            if (j == 0 || j == 1) {
                double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                double rv0 = (double)rv[I3(k, 0, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, 1, i, ny + 1, nx)];
                double vb = fmin(0.5 * (rv0 + rv1), 0.0);
                if (j == 0) gq += (-dy_inv * ct0) * (-vb + (rv1 - rv0));
                if (j == 1) gq += (-dy_inv * ct0) * (vb);
            }
            if (j == ny - 1 || j == ny - 2) {
                double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                double rv0 = (double)rv[I3(k, ny - 1, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, ny, i, ny + 1, nx)];
                double vb = fmax(0.5 * (rv0 + rv1), 0.0);
                if (j == ny - 1) gq += (-dy_inv * ct1) * (vb + (rv1 - rv0));
                if (j == ny - 2) gq += (-dy_inv * ct1) * (-vb);
            }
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
        for (int m = 0; m < ng; ++m) {
            int g = gs[m];
            double cf = scalar_cot_fy_d(cot_t, msf, dy_inv, k, g, i, ny, nx, 0, has_msf);
            if (cf != 0.0) gq += cf * cell_face_dq_at(g, j, ny, 0, (double)rv[I3(k, g, i, ny + 1, nx)]);
        }
    }

    int kf0 = max(1, k - 2), kf1 = min(nz - 1, k + 3);
    for (int kf = kf0; kf <= kf1; ++kf) {
        double cf = scalar_cot_fz_d(cot_t, rdnw, kf, j, i, nz, ny, nx);
        if (cf != 0.0) gq += cf * zface_half_dq_at(kf, k, nz, (double)rw[I3(kf, j, i, ny, nx)], fnm, fnp, vorder);
    }

    g_q[I3(k, j, i, ny, nx)] += gq;
}

extern "C" __global__
void flux_div_scalar_bwd_faces(
    const float* __restrict__ q,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ cot_fx, // (nz, ny, nx+1)
    double* __restrict__ cot_fy, // (nz, ny+1, nx)
    double* __restrict__ cot_fz, // (nz+1, ny, nx)
    double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    // x-face (k, j, f=i)
    if (j < ny && k < nz) {
        size_t uix = I3(k, j, i, ny, nx + 1);
        double cf = 0.0;
        // Right cell i uses fx[0] with +msf*dx_inv
        if (i < nx && !(open_x && (i == 0 || i == nx - 1))) {
            double m = has_msf ? (double)msf[(size_t)j * nx + i] : 1.0;
            cf += m * dx_inv * cot_t[I3(k, j, i, ny, nx)];
        }
        // Left cell i-1 uses fx[1] with -msf*dx_inv
        if (i > 0 && !(open_x && (i - 1 == 0 || i - 1 == nx - 1))) {
            double m = has_msf ? (double)msf[(size_t)j * nx + (i - 1)] : 1.0;
            cf -= m * dx_inv * cot_t[I3(k, j, i - 1, ny, nx)];
        }
        cot_fx[uix] = cf;
        if (g_ru) {
            double gru = 0.0;
            if (cf != 0.0) {
                double F, dvel;
                cell_face_val_dvel(q, I3(k, j, 0, ny, nx), 1, i, nx, open_x, (double)ru[uix], F, dvel);
                gru += cf * dvel;
            }
            // Non-cb open_x boundary terms (only when open_x && !spec)
            if (open_x && !spec) {
                if (i == 0 || i == 1) {
                    double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                    double ru0 = (double)ru[I3(k, j, 0, ny, nx + 1)];
                    double ru1 = (double)ru[I3(k, j, 1, ny, nx + 1)];
                    double avg = 0.5 * (ru0 + ru1);
                    double dq = (double)q[I3(k, j, 1, ny, nx)] - (double)q[I3(k, j, 0, ny, nx)];
                    double q0 = (double)q[I3(k, j, 0, ny, nx)];
                    double d_ub = (avg < 0.0) ? 0.5 : 0.0;
                    double d_diff = (i == 1) ? 1.0 : -1.0;
                    gru += (-dx_inv * ct0) * (d_ub * dq + q0 * d_diff);
                }
                if (i == nx - 1 || i == nx) {
                    double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                    double ru0 = (double)ru[I3(k, j, nx - 1, ny, nx + 1)];
                    double ru1 = (double)ru[I3(k, j, nx, ny, nx + 1)];
                    double avg = 0.5 * (ru0 + ru1);
                    double dq = (double)q[I3(k, j, nx - 1, ny, nx)] - (double)q[I3(k, j, nx - 2, ny, nx)];
                    double q1 = (double)q[I3(k, j, nx - 1, ny, nx)];
                    double d_ub = (avg > 0.0) ? 0.5 : 0.0;
                    double d_diff = (i == nx) ? 1.0 : -1.0;
                    gru += (-dx_inv * ct1) * (d_ub * dq + q1 * d_diff);
                }
            }
            g_ru[uix] += gru;
        }
    }

    // y-face (k, g=j, i)
    if (i < nx && k < nz) {
        size_t vix = I3(k, j, i, ny + 1, nx);
        double cf = 0.0;
        if (j < ny && !(open_y && (j == 0 || j == ny - 1))) {
            double m = has_msf ? (double)msf[(size_t)j * nx + i] : 1.0;
            cf += m * dy_inv * cot_t[I3(k, j, i, ny, nx)];
        }
        if (j > 0 && !(open_y && (j - 1 == 0 || j - 1 == ny - 1))) {
            double m = has_msf ? (double)msf[(size_t)(j - 1) * nx + i] : 1.0;
            cf -= m * dy_inv * cot_t[I3(k, j - 1, i, ny, nx)];
        }
        cot_fy[vix] = cf;
        if (g_rv) {
            double grv = 0.0;
            if (cf != 0.0) {
                double F, dvel;
                cell_face_val_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, (double)rv[vix], F, dvel);
                grv += cf * dvel;
            }
            if (open_y && !spec) {
                if (j == 0 || j == 1) {
                    double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                    double rv0 = (double)rv[I3(k, 0, i, ny + 1, nx)];
                    double rv1 = (double)rv[I3(k, 1, i, ny + 1, nx)];
                    double avg = 0.5 * (rv0 + rv1);
                    double dq = (double)q[I3(k, 1, i, ny, nx)] - (double)q[I3(k, 0, i, ny, nx)];
                    double q0 = (double)q[I3(k, 0, i, ny, nx)];
                    double d_vb = (avg < 0.0) ? 0.5 : 0.0;
                    double d_diff = (j == 1) ? 1.0 : -1.0;
                    grv += (-dy_inv * ct0) * (d_vb * dq + q0 * d_diff);
                }
                if (j == ny - 1 || j == ny) {
                    double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                    double rv0 = (double)rv[I3(k, ny - 1, i, ny + 1, nx)];
                    double rv1 = (double)rv[I3(k, ny, i, ny + 1, nx)];
                    double avg = 0.5 * (rv0 + rv1);
                    double dq = (double)q[I3(k, ny - 1, i, ny, nx)] - (double)q[I3(k, ny - 2, i, ny, nx)];
                    double q1 = (double)q[I3(k, ny - 1, i, ny, nx)];
                    double d_vb = (avg > 0.0) ? 0.5 : 0.0;
                    double d_diff = (j == ny) ? 1.0 : -1.0;
                    grv += (-dy_inv * ct1) * (d_vb * dq + q1 * d_diff);
                }
            }
            g_rv[vix] += grv;
        }
    }

    // z-face (kf=k, j, i)
    if (i < nx && j < ny) {
        size_t wix = I3(k, j, i, ny, nx);
        double cf = 0.0;
        if (k < nz) cf += (double)rdnw[k] * cot_t[I3(k, j, i, ny, nx)];
        if (k > 0)  cf -= (double)rdnw[k - 1] * cot_t[I3(k - 1, j, i, ny, nx)];
        cot_fz[wix] = cf;
        if (g_rw && cf != 0.0 && k > 0 && k < nz) {
            double F, dvel;
            zface_half_val_dvel(q, (size_t)j * nx + i, (size_t)ny * nx, k, nz, (double)rw[wix], fnm, fnp, vorder, F, dvel);
            g_rw[wix] += cf * dvel;
        }
    }
}

extern "C" __global__
void flux_div_scalar_bwd_q(
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const double* __restrict__ cot_t,
    const double* __restrict__ cot_fx, const double* __restrict__ cot_fy, const double* __restrict__ cot_fz,
    double* __restrict__ g_q,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz || !g_q) return;

    double gq = 0.0;

    // 1. Gather from x-faces
    if (open_x) {
        int f0 = max(1, i - 2), f1 = min(nx - 1, i + 3);
        for (int f = f0; f <= f1; ++f) {
            size_t uix = I3(k, j, f, ny, nx + 1);
            double cf = cot_fx[uix];
            if (cf != 0.0) gq += cf * cell_face_dq_at(f, i, nx, 1, (double)ru[uix]);
        }
        // Non-cb open_x terms
        if (!spec) {
            if (i == 0 || i == 1) {
                double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                double ru0 = (double)ru[I3(k, j, 0, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, 1, ny, nx + 1)];
                double ub = fmin(0.5 * (ru0 + ru1), 0.0);
                if (i == 0) gq += (-dx_inv * ct0) * (-ub + (ru1 - ru0));
                if (i == 1) gq += (-dx_inv * ct0) * (ub);
            }
            if (i == nx - 1 || i == nx - 2) {
                double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                double ru0 = (double)ru[I3(k, j, nx - 1, ny, nx + 1)];
                double ru1 = (double)ru[I3(k, j, nx, ny, nx + 1)];
                double ub = fmax(0.5 * (ru0 + ru1), 0.0);
                if (i == nx - 1) gq += (-dx_inv * ct1) * (ub + (ru1 - ru0));
                if (i == nx - 2) gq += (-dx_inv * ct1) * (-ub);
            }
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
        for (int m = 0; m < nf; ++m) {
            int f = fs[m];
            size_t uix = I3(k, j, f, ny, nx + 1);
            double cf = cot_fx[uix];
            if (cf != 0.0) gq += cf * cell_face_dq_at(f, i, nx, 0, (double)ru[uix]);
        }
    }

    // 2. Gather from y-faces
    if (open_y) {
        int g0 = max(1, j - 2), g1 = min(ny - 1, j + 3);
        for (int g = g0; g <= g1; ++g) {
            size_t vix = I3(k, g, i, ny + 1, nx);
            double cf = cot_fy[vix];
            if (cf != 0.0) gq += cf * cell_face_dq_at(g, j, ny, 1, (double)rv[vix]);
        }
        if (!spec) {
            if (j == 0 || j == 1) {
                double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                double rv0 = (double)rv[I3(k, 0, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, 1, i, ny + 1, nx)];
                double vb = fmin(0.5 * (rv0 + rv1), 0.0);
                if (j == 0) gq += (-dy_inv * ct0) * (-vb + (rv1 - rv0));
                if (j == 1) gq += (-dy_inv * ct0) * (vb);
            }
            if (j == ny - 1 || j == ny - 2) {
                double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                double rv0 = (double)rv[I3(k, ny - 1, i, ny + 1, nx)];
                double rv1 = (double)rv[I3(k, ny, i, ny + 1, nx)];
                double vb = fmax(0.5 * (rv0 + rv1), 0.0);
                if (j == ny - 1) gq += (-dy_inv * ct1) * (vb + (rv1 - rv0));
                if (j == ny - 2) gq += (-dy_inv * ct1) * (-vb);
            }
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
        for (int m = 0; m < ng; ++m) {
            int g = gs[m];
            size_t vix = I3(k, g, i, ny + 1, nx);
            double cf = cot_fy[vix];
            if (cf != 0.0) gq += cf * cell_face_dq_at(g, j, ny, 0, (double)rv[vix]);
        }
    }

    // 3. Gather from z-faces kf in [max(1, k-2), min(nz-1, k+3)]
    int k0 = max(1, k - 2), k1 = min(nz - 1, k + 3);
    for (int kf = k0; kf <= k1; ++kf) {
        size_t wix = I3(kf, j, i, ny, nx);
        double cf = cot_fz[wix];
        if (cf != 0.0) gq += cf * zface_half_dq_at(kf, k, nz, (double)rw[wix], fnm, fnp, vorder);
    }

    g_q[I3(k, j, i, ny, nx)] += gq;
}

extern "C" __global__
void flux_div_scalar_bwd_msf(
    const float* __restrict__ q, const float* __restrict__ ru, const float* __restrict__ rv,
    const double* __restrict__ cot_t, double* __restrict__ g_msf,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx, int open_x, int open_y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || !g_msf) return;
    int j = c / nx, i = c - j * nx;
    double gm = 0.0;
    for (int k = 0; k < nz; ++k) {
        double ct = cot_t[I3(k, j, i, ny, nx)];
        if (ct == 0.0) continue;
        double th = 0.0;
        if (!(open_x && (i == 0 || i == nx - 1))) {
            double f0, f1, dv;
            cell_face_val_dvel(q, I3(k, j, 0, ny, nx), 1, i,     nx, open_x, (double)ru[I3(k, j, i, ny, nx + 1)], f0, dv);
            cell_face_val_dvel(q, I3(k, j, 0, ny, nx), 1, i + 1, nx, open_x, (double)ru[I3(k, j, i + 1, ny, nx + 1)], f1, dv);
            th += -(f1 - f0) * dx_inv;
        }
        if (!(open_y && (j == 0 || j == ny - 1))) {
            double f0, f1, dv;
            cell_face_val_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j,     ny, open_y, (double)rv[I3(k, j, i, ny + 1, nx)], f0, dv);
            cell_face_val_dvel(q, I3(k, 0, i, ny, nx), (size_t)nx, j + 1, ny, open_y, (double)rv[I3(k, j + 1, i, ny + 1, nx)], f1, dv);
            th += -(f1 - f0) * dy_inv;
        }
        gm += ct * th;
    }
    g_msf[c] += gm;
}

extern "C" __global__
void flux_div_scalar_jvp(
    const float* __restrict__ q,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ d_q, const double* __restrict__ d_ru,
    const double* __restrict__ d_rv, const double* __restrict__ d_rw,
    const double* __restrict__ d_t, const double* __restrict__ d_msf,
    double* __restrict__ j_t,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    auto cell_face_jvp = [&](size_t base, size_t stride, int f, int n, int is_open,
                             double vel, double dvel, double& F_out) -> double {
        double dF_dv;
        cell_face_val_dvel(q, base, stride, f, n, is_open, vel, F_out, dF_dv);
        double dF = dF_dv * dvel;
        if (!d_q) return dF;
        if (is_open) {
            if (f <= 0 || f >= n) return 0.0;
            int d = min(f, n - f);
            if (d == 1) {
                dF += 0.5 * vel * (d_q[base + (size_t)(f - 1) * stride] + d_q[base + (size_t)f * stride]);
            } else if (d == 2) {
                for (int s = 0; s < 4; ++s) dF += flux3h_dq(s, vel) * d_q[base + (size_t)(f - 2 + s) * stride];
            } else {
                for (int s = 0; s < 6; ++s) dF += flux5_dq(s, vel) * d_q[base + (size_t)(f - 3 + s) * stride];
            }
        } else {
            for (int s = 0; s < 6; ++s) dF += flux5_dq(s, vel) * d_q[base + (size_t)pwrap(f - 3 + s, n) * stride];
        }
        return dF;
    };

    double th = 0.0, dth = 0.0, dtb = 0.0;
    if (open_x && (i == 0 || i == nx - 1)) {
        if (!spec) {
            if (i == 0) {
                double ru0 = (double)ru[I3(k,j,0,ny,nx+1)], dru0 = d_ru ? d_ru[I3(k,j,0,ny,nx+1)] : 0.0;
                double ru1 = (double)ru[I3(k,j,1,ny,nx+1)], dru1 = d_ru ? d_ru[I3(k,j,1,ny,nx+1)] : 0.0;
                double avg = 0.5 * (ru0 + ru1);
                double ub = fmin(avg, 0.0), dub = (avg < 0.0) ? 0.5 * (dru0 + dru1) : 0.0;
                double q0 = (double)q[I3(k,j,0,ny,nx)], dq0 = d_q ? d_q[I3(k,j,0,ny,nx)] : 0.0;
                double q1 = (double)q[I3(k,j,1,ny,nx)], dq1 = d_q ? d_q[I3(k,j,1,ny,nx)] : 0.0;
                dtb += -dx_inv * (dub * (q1 - q0) + ub * (dq1 - dq0) + dq0 * (ru1 - ru0) + q0 * (dru1 - dru0));
            } else {
                double ru0 = (double)ru[I3(k,j,nx-1,ny,nx+1)], dru0 = d_ru ? d_ru[I3(k,j,nx-1,ny,nx+1)] : 0.0;
                double ru1 = (double)ru[I3(k,j,nx,ny,nx+1)],   dru1 = d_ru ? d_ru[I3(k,j,nx,ny,nx+1)] : 0.0;
                double avg = 0.5 * (ru0 + ru1);
                double ub = fmax(avg, 0.0), dub = (avg > 0.0) ? 0.5 * (dru0 + dru1) : 0.0;
                double q0 = (double)q[I3(k,j,nx-2,ny,nx)], dq0 = d_q ? d_q[I3(k,j,nx-2,ny,nx)] : 0.0;
                double q1 = (double)q[I3(k,j,nx-1,ny,nx)], dq1 = d_q ? d_q[I3(k,j,nx-1,ny,nx)] : 0.0;
                dtb += -dx_inv * (dub * (q1 - q0) + ub * (dq1 - dq0) + dq1 * (ru1 - ru0) + q1 * (dru1 - dru0));
            }
        }
    } else {
        double f0, f1;
        size_t u0 = I3(k, j, i, ny, nx + 1), u1 = u0 + 1;
        double df0 = cell_face_jvp(I3(k, j, 0, ny, nx), 1, i,     nx, open_x, (double)ru[u0], d_ru ? d_ru[u0] : 0.0, f0);
        double df1 = cell_face_jvp(I3(k, j, 0, ny, nx), 1, i + 1, nx, open_x, (double)ru[u1], d_ru ? d_ru[u1] : 0.0, f1);
        th += -(f1 - f0) * dx_inv;
        dth += -(df1 - df0) * dx_inv;
    }

    if (open_y && (j == 0 || j == ny - 1)) {
        if (!spec) {
            if (j == 0) {
                double rv0 = (double)rv[I3(k,0,i,ny+1,nx)], drv0 = d_rv ? d_rv[I3(k,0,i,ny+1,nx)] : 0.0;
                double rv1 = (double)rv[I3(k,1,i,ny+1,nx)], drv1 = d_rv ? d_rv[I3(k,1,i,ny+1,nx)] : 0.0;
                double avg = 0.5 * (rv0 + rv1);
                double vb = fmin(avg, 0.0), dvb = (avg < 0.0) ? 0.5 * (drv0 + drv1) : 0.0;
                double q0 = (double)q[I3(k,0,i,ny,nx)], dq0 = d_q ? d_q[I3(k,0,i,ny,nx)] : 0.0;
                double q1 = (double)q[I3(k,1,i,ny,nx)], dq1 = d_q ? d_q[I3(k,1,i,ny,nx)] : 0.0;
                dtb += -dy_inv * (dvb * (q1 - q0) + vb * (dq1 - dq0) + dq0 * (rv1 - rv0) + q0 * (drv1 - drv0));
            } else {
                double rv0 = (double)rv[I3(k,ny-1,i,ny+1,nx)], drv0 = d_rv ? d_rv[I3(k,ny-1,i,ny+1,nx)] : 0.0;
                double rv1 = (double)rv[I3(k,ny,i,ny+1,nx)],   drv1 = d_rv ? d_rv[I3(k,ny,i,ny+1,nx)] : 0.0;
                double avg = 0.5 * (rv0 + rv1);
                double vb = fmax(avg, 0.0), dvb = (avg > 0.0) ? 0.5 * (drv0 + drv1) : 0.0;
                double q0 = (double)q[I3(k,ny-2,i,ny,nx)], dq0 = d_q ? d_q[I3(k,ny-2,i,ny,nx)] : 0.0;
                double q1 = (double)q[I3(k,ny-1,i,ny,nx)], dq1 = d_q ? d_q[I3(k,ny-1,i,ny,nx)] : 0.0;
                dtb += -dy_inv * (dvb * (q1 - q0) + vb * (dq1 - dq0) + dq1 * (rv1 - rv0) + q1 * (drv1 - drv0));
            }
        }
    } else {
        double f0, f1;
        size_t v0 = I3(k, j, i, ny + 1, nx), v1 = I3(k, j + 1, i, ny + 1, nx);
        double df0 = cell_face_jvp(I3(k, 0, i, ny, nx), (size_t)nx, j,     ny, open_y, (double)rv[v0], d_rv ? d_rv[v0] : 0.0, f0);
        double df1 = cell_face_jvp(I3(k, 0, i, ny, nx), (size_t)nx, j + 1, ny, open_y, (double)rv[v1], d_rv ? d_rv[v1] : 0.0, f1);
        th += -(f1 - f0) * dy_inv;
        dth += -(df1 - df0) * dy_inv;
    }

    double dfz[2] = { 0.0, 0.0 };
    size_t col_off = (size_t)j * nx + i, st = (size_t)ny * nx;
    for (int s = 0; s < 2; ++s) {
        int kf = k + s;
        if (kf <= 0 || kf >= nz) continue;
        size_t wix = I3(kf, j, i, ny, nx);
        double vel = (double)rw[wix], dvel = d_rw ? d_rw[wix] : 0.0;
        double F, dF_dv;
        zface_half_val_dvel(q, col_off, st, kf, nz, vel, fnm, fnp, vorder, F, dF_dv);
        double dF = dF_dv * dvel;
        if (d_q) {
            int k0 = max(0, kf - 3), k1 = min(nz - 1, kf + 2);
            for (int kk = k0; kk <= k1; ++kk) {
                dF += zface_half_dq_at(kf, kk, nz, vel, fnm, fnp, vorder) * d_q[col_off + (size_t)kk * st];
            }
        }
        dfz[s] = dF;
    }

    size_t tid = I3(k, j, i, ny, nx);
    double m = has_msf ? (double)msf[(size_t)j * nx + i] : 1.0;
    double dm = (has_msf && d_msf) ? d_msf[(size_t)j * nx + i] : 0.0;
    j_t[tid] = (d_t ? d_t[tid] : 0.0) + (dm * th + m * dth + dtb) - (dfz[1] - dfz[0]) * (double)rdnw[k];
}

// ============================================================================
// 2. flux_div_u: BWD (face-cotangent + gather-transpose) + FP64 JVP
// ============================================================================
// Helper for u-x face at mass center m in 0..nx-1
static __device__ __forceinline__
void u_xface_val_dvel(
    const float* __restrict__ u, size_t row_base, int m, int nx, int open_x, int spec,
    double velx, double& F_out, double& dF_dvel)
{
    if (open_x) {
        int d = min(m, nx - 1 - m);
        if (d == 0) {
            double qa = (double)u[row_base + m];
            double qb = (double)u[row_base + m + 1];
            if (spec) {
                if (m == 0) { if (qb < 0.0) qa = qb; }
                else        { if (qa > 0.0) qb = qa; }
            }
            F_out = 0.5 * velx * (qa + qb);
            dF_dvel = 0.5 * (qa + qb);
        } else if (d == 1) {
            double qm2 = (double)u[row_base + m - 1];
            double qm1 = (double)u[row_base + m];
            double q0  = (double)u[row_base + m + 1];
            double qp1 = (double)u[row_base + m + 2];
            F_out = flux3h_d(qm2, qm1, q0, qp1, velx);
            dF_dvel = flux3h_dvel(qm2, qm1, q0, qp1, velx);
        } else {
            double qm3 = (double)u[row_base + m - 2];
            double qm2 = (double)u[row_base + m - 1];
            double qm1 = (double)u[row_base + m];
            double q0  = (double)u[row_base + m + 1];
            double qp1 = (double)u[row_base + m + 2];
            double qp2 = (double)u[row_base + m + 3];
            F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, velx);
            dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, velx);
        }
    } else {
        double qm3 = (double)u[row_base + pwrap(m - 2, nx)];
        double qm2 = (double)u[row_base + pwrap(m - 1, nx)];
        double qm1 = (double)u[row_base + pwrap(m,     nx)];
        double q0  = (double)u[row_base + pwrap(m + 1, nx)];
        double qp1 = (double)u[row_base + pwrap(m + 2, nx)];
        double qp2 = (double)u[row_base + pwrap(m + 3, nx)];
        F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, velx);
        dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, velx);
    }
}

static __device__ __forceinline__
double u_xface_dq_at(const float* __restrict__ u, size_t row_base, int m, int idx, int nx, int open_x, int spec, double velx)
{
    if (open_x) {
        int d = min(m, nx - 1 - m);
        if (d == 0) {
            if (spec) {
                double qa = (double)u[row_base + m];
                double qb = (double)u[row_base + m + 1];
                if (m == 0) {
                    if (qb < 0.0) return (idx == 1) ? velx : 0.0;
                } else {
                    if (qa > 0.0) return (idx == m) ? velx : 0.0;
                }
            }
            return (idx == m || idx == m + 1) ? 0.5 * velx : 0.0;
        } else if (d == 1) {
            int s = idx - (m - 1);
            return (s >= 0 && s < 4) ? flux3h_dq(s, velx) : 0.0;
        } else {
            int s = idx - (m - 2);
            return (s >= 0 && s < 6) ? flux5_dq(s, velx) : 0.0;
        }
    } else {
        if (idx >= nx) return 0.0;
        double sum = 0.0;
        for (int s = 0; s < 6; ++s) {
            if (pwrap(m - 2 + s, nx) == idx) sum += flux5_dq(s, velx);
        }
        return sum;
    }
}

// Pass 1 for flux_div_u: compute face cotangents & velocity adjoints
// - cot_fx(nz, ny, nx): mass-center x-faces m=0..nx-1; b_velx(nz, ny, nx)
// - cot_fy(nz, ny+1, nx+1): corner y-faces (k, g, iu); b_vely(nz, ny+1, nx+1)
// - cot_fz(nz+1, ny, nx+1): z-faces (kf, j, iu); b_velz(nz+1, ny, nx+1)
extern "C" __global__
void flux_div_u_bwd_p1(
    const float* __restrict__ u,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ cot_fx, double* __restrict__ b_velx, // (nz, ny, nx)
    double* __restrict__ cot_fy, double* __restrict__ b_vely, // (nz, ny+1, nx+1)
    double* __restrict__ cot_fz, double* __restrict__ b_velz, // (nz+1, ny, nx+1)
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nxs = nx + 1;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msf[(size_t)jj * nxs + ii] : 1.0;
    };

    // 1. x-face m = i (0..nx-1) for j < ny, k < nz
    if (i < nx && j < ny && k < nz) {
        int m = i;
        double cf = 0.0;
        // u-point i_pt = m has cr = m (s=1, -msf*dx_inv) unless xedge
        if (!(open_x && m == 0)) {
            cf -= mval(j, m) * dx_inv * cot_t[I3(k, j, m, ny, nxs)];
        }
        // u-point i_pt = m+1 has cl = m (s=0, +msf*dx_inv) unless xedge
        if (!(open_x && m + 1 == nx)) {
            cf += mval(j, m + 1) * dx_inv * cot_t[I3(k, j, m + 1, ny, nxs)];
        }
        // Periodic wrap: u-point i_pt = 0 has cl = nx - 1 (+), u-point i_pt = nx has cr = 0 (-)!
        if (!open_x) {
            if (m == nx - 1) cf += mval(j, 0) * dx_inv * cot_t[I3(k, j, 0, ny, nxs)];
            if (m == 0)      cf -= mval(j, nx) * dx_inv * cot_t[I3(k, j, nx, ny, nxs)];
        }
        size_t fix = I3(k, j, m, ny, nx);
        cot_fx[fix] = cf;
        if (cf != 0.0) {
            double velx = 0.5 * ((double)ru[I3(k, j, m, ny, nxs)] + (double)ru[I3(k, j, m + 1, ny, nxs)]);
            double F, dv;
            u_xface_val_dvel(u, I3(k, j, 0, ny, nxs), m, nx, open_x, spec, velx, F, dv);
            b_velx[fix] = cf * dv;
        } else {
            b_velx[fix] = 0.0;
        }
    }

    // 2. y-face (k, g=j, i) for i <= nx, j <= ny, k < nz
    //    For !open_x: i == nx is folded into i == 0 (since iu=0, cl=nx-1, cr=0 are identical!).
    if (k < nz) {
        size_t fiy = I3(k, j, i, ny + 1, nxs);
        bool skip = (open_x && (i == 0 || i == nx)) || (!open_x && i == nx);
        if (skip) {
            cot_fy[fiy] = 0.0;
            b_vely[fiy] = 0.0;
        } else {
            int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
            int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
            auto eff_cot = [&](int jj) -> double {
                double c = mval(jj, i) * cot_t[I3(k, jj, i, ny, nxs)];
                if (!open_x && i == 0) c += mval(jj, nx) * cot_t[I3(k, jj, nx, ny, nxs)];
                return c;
            };
            double cf = 0.0;
            if (j < ny && !(open_y && (j == 0 || j == ny - 1))) cf += dy_inv * eff_cot(j);
            if (j > 0  && !(open_y && (j - 1 == 0 || j - 1 == ny - 1))) cf -= dy_inv * eff_cot(j - 1);
            cot_fy[fiy] = cf;
            if (cf != 0.0) {
                double vely = 0.5 * ((double)rv[I3(k, j, cl, ny + 1, nx)] + (double)rv[I3(k, j, cr, ny + 1, nx)]);
                double F, dv;
                cell_face_val_dvel(u, I3(k, 0, i, ny, nxs), (size_t)nxs, j, ny, open_y, vely, F, dv);
                b_vely[fiy] = cf * dv;
            } else {
                b_vely[fiy] = 0.0;
            }
        }
    }

    // 3. z-face (kf=k, j, i) for i <= nx, j < ny, k <= nz
    if (j < ny) {
        size_t fiz = I3(k, j, i, ny, nxs);
        bool xedge = open_x && (i == 0 || i == nx);
        bool skip = (xedge && open_y) || (!open_x && i == nx);
        if (skip || k == 0 || k == nz) {
            cot_fz[fiz] = 0.0;
            b_velz[fiz] = 0.0;
        } else {
            auto eff_cot_z = [&](int kk) -> double {
                double c = cot_t[I3(kk, j, i, ny, nxs)];
                if (!open_x && i == 0) c += cot_t[I3(kk, j, nx, ny, nxs)];
                return c;
            };
            double cf = (double)rdnw[k] * eff_cot_z(k) - (double)rdnw[k - 1] * eff_cot_z(k - 1);
            cot_fz[fiz] = cf;
            if (cf != 0.0) {
                double velz;
                if (open_x && i == 0)       velz = (double)rw[I3(k, j, 0, ny, nx)];
                else if (open_x && i == nx) velz = (double)rw[I3(k, j, nx - 1, ny, nx)];
                else {
                    int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
                    int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
                    velz = 0.5 * ((double)rw[I3(k, j, cl, ny, nx)] + (double)rw[I3(k, j, cr, ny, nx)]);
                }
                double F, dv;
                zface_half_val_dvel(u, (size_t)j * nxs + i, (size_t)ny * nxs, k, nz, velz, fnm, fnp, vorder, F, dv);
                b_velz[fiz] = cf * dv;
            } else {
                b_velz[fiz] = 0.0;
            }
        }
    }
}

// Pass 2a for flux_div_u: gather into g_u, g_ru, g_rv, g_rw (disjoint per element, 0 atomicAdd!)
extern "C" __global__
void flux_div_u_bwd_p2(
    const float* __restrict__ u,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ fnm, const float* __restrict__ fnp, const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    const double* __restrict__ cot_fx, const double* __restrict__ b_velx,
    const double* __restrict__ cot_fy, const double* __restrict__ b_vely,
    const double* __restrict__ cot_fz, const double* __restrict__ b_velz,
    double* __restrict__ g_u, double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nxs = nx + 1;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msf[(size_t)jj * nxs + ii] : 1.0;
    };

    // 1. g_ru[k, j, i] and g_u[k, j, i] (j < ny, k < nz, i <= nx)
    if (j < ny && k < nz) {
        size_t uix = I3(k, j, i, ny, nxs);
        if (g_ru) {
            double gru = 0.0;
            if (i < nx) gru += 0.5 * b_velx[I3(k, j, i, ny, nx)];
            if (i > 0)  gru += 0.5 * b_velx[I3(k, j, i - 1, ny, nx)];
            g_ru[uix] += gru;
        }
        if (g_u) {
            double gu = 0.0;
            // From x-faces m
            if (open_x) {
                int m0 = max(0, i - 3), m1 = min(nx - 1, i + 2);
                for (int m = m0; m <= m1; ++m) {
                    double cf = cot_fx[I3(k, j, m, ny, nx)];
                    if (cf != 0.0) {
                        double velx = 0.5 * ((double)ru[I3(k, j, m, ny, nxs)] + (double)ru[I3(k, j, m + 1, ny, nxs)]);
                        gu += cf * u_xface_dq_at(u, I3(k, j, 0, ny, nxs), m, i, nx, 1, spec, velx);
                    }
                }
            } else if (i < nx) {
                int ms[6]; int nm = 0;
                for (int d = -3; d <= 2; ++d) {
                    int m = pwrap(i + d, nx);
                    bool dup = false;
                    for (int p = 0; p < nm; ++p) if (ms[p] == m) dup = true;
                    if (!dup) ms[nm++] = m;
                }
                for (int p = 0; p < nm; ++p) {
                    int m = ms[p];
                    double cf = cot_fx[I3(k, j, m, ny, nx)];
                    if (cf != 0.0) {
                        double velx = 0.5 * ((double)ru[I3(k, j, m, ny, nxs)] + (double)ru[I3(k, j, m + 1, ny, nxs)]);
                        gu += cf * u_xface_dq_at(u, I3(k, j, 0, ny, nxs), m, i, nx, 0, spec, velx);
                    }
                }
            }

            // From y-faces (only when i is not skipped)
            bool skip_y = (open_x && (i == 0 || i == nx)) || (!open_x && i == nx);
            if (!skip_y) {
                int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
                int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
                if (open_y) {
                    int g0 = max(1, j - 2), g1 = min(ny - 1, j + 3);
                    for (int g = g0; g <= g1; ++g) {
                        double cf = cot_fy[I3(k, g, i, ny + 1, nxs)];
                        if (cf != 0.0) {
                            double vely = 0.5 * ((double)rv[I3(k, g, cl, ny + 1, nx)] + (double)rv[I3(k, g, cr, ny + 1, nx)]);
                            gu += cf * cell_face_dq_at(g, j, ny, 1, vely);
                        }
                    }
                    // Non-cb open_y term for u (msf-weighted!)
                    if (!spec) {
                        auto eff_c = [&](int jj) {
                            double c = mval(jj, i) * cot_t[I3(k, jj, i, ny, nxs)];
                            if (!open_x && i == 0) c += mval(jj, nx) * cot_t[I3(k, jj, nx, ny, nxs)];
                            return c;
                        };
                        if (j == 0 || j == 1) {
                            double ct0 = eff_c(0);
                            double vw = 0.5 * ((double)rv[I3(k, 0, cl, ny + 1, nx)] + (double)rv[I3(k, 0, cr, ny + 1, nx)]);
                            double vb = fmin(vw, 0.0);
                            double dsum = ((double)rv[I3(k, 1, cl, ny + 1, nx)] - (double)rv[I3(k, 0, cl, ny + 1, nx)])
                                        + ((double)rv[I3(k, 1, cr, ny + 1, nx)] - (double)rv[I3(k, 0, cr, ny + 1, nx)]);
                            if (j == 0) gu += (-dy_inv * ct0) * (-vb + 0.5 * dsum);
                            if (j == 1) gu += (-dy_inv * ct0) * (vb);
                        }
                        if (j == ny - 1 || j == ny - 2) {
                            double ct1 = eff_c(ny - 1);
                            double vw = 0.5 * ((double)rv[I3(k, ny, cl, ny + 1, nx)] + (double)rv[I3(k, ny, cr, ny + 1, nx)]);
                            double vb = fmax(vw, 0.0);
                            double dsum = ((double)rv[I3(k, ny, cl, ny + 1, nx)] - (double)rv[I3(k, ny - 1, cl, ny + 1, nx)])
                                        + ((double)rv[I3(k, ny, cr, ny + 1, nx)] - (double)rv[I3(k, ny - 1, cr, ny + 1, nx)]);
                            if (j == ny - 1) gu += (-dy_inv * ct1) * (vb + 0.5 * dsum);
                            if (j == ny - 2) gu += (-dy_inv * ct1) * (-vb);
                        }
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
                        double cf = cot_fy[I3(k, g, i, ny + 1, nxs)];
                        if (cf != 0.0) {
                            double vely = 0.5 * ((double)rv[I3(k, g, cl, ny + 1, nx)] + (double)rv[I3(k, g, cr, ny + 1, nx)]);
                            gu += cf * cell_face_dq_at(g, j, ny, 0, vely);
                        }
                    }
                }
            }

            // From z-faces
            bool xedge = open_x && (i == 0 || i == nx);
            bool skip_z = (xedge && open_y) || (!open_x && i == nx);
            if (!skip_z) {
                int k0 = max(1, k - 2), k1 = min(nz - 1, k + 3);
                for (int kf = k0; kf <= k1; ++kf) {
                    double cf = cot_fz[I3(kf, j, i, ny, nxs)];
                    if (cf != 0.0) {
                        double velz;
                        if (open_x && i == 0)       velz = (double)rw[I3(kf, j, 0, ny, nx)];
                        else if (open_x && i == nx) velz = (double)rw[I3(kf, j, nx - 1, ny, nx)];
                        else {
                            int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
                            int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
                            velz = 0.5 * ((double)rw[I3(kf, j, cl, ny, nx)] + (double)rw[I3(kf, j, cr, ny, nx)]);
                        }
                        gu += cf * zface_half_dq_at(kf, k, nz, velz, fnm, fnp, vorder);
                    }
                }
            }
            g_u[uix] += gu;
        }
    }

    // 2. g_rv[k, j, i] (i < nx, j <= ny, k < nz)
    if (i < nx && k < nz && g_rv) {
        double grv = 0.0;
        // u-columns iu whose {cl, cr} includes i:
        // iu = i (cr = i, if not skipped) and iu = i + 1 (cl = i, if not skipped; or iu=0 if !open_x && i==nx-1)
        int ius[2] = { i, open_x ? (i + 1) : ((i + 1) % nx) };
        for (int p = 0; p < 2; ++p) {
            int iu = ius[p];
            if (p == 1 && iu == ius[0]) continue;
            if (open_x && (iu == 0 || iu == nx)) continue;
            int cl = open_x ? max(iu - 1, 0) : pwrap(iu - 1, nx);
            int cr = open_x ? min(iu, nx - 1) : pwrap(iu, nx);
            double mult = (cl == i ? 0.5 : 0.0) + (cr == i ? 0.5 : 0.0);
            grv += mult * b_vely[I3(k, j, iu, ny + 1, nxs)];
            // Non-cb open_y term for u (when open_y && !spec)
            if (open_y && !spec) {
                auto eff_c = [&](int jj) {
                    double c = mval(jj, iu) * cot_t[I3(k, jj, iu, ny, nxs)];
                    if (!open_x && iu == 0) c += mval(jj, nx) * cot_t[I3(k, jj, nx, ny, nxs)];
                    return c;
                };
                if (j == 0 || j == 1) {
                    double ct0 = eff_c(0);
                    double vw = 0.5 * ((double)rv[I3(k, 0, cl, ny + 1, nx)] + (double)rv[I3(k, 0, cr, ny + 1, nx)]);
                    double du = (double)u[I3(k, 1, iu, ny, nxs)] - (double)u[I3(k, 0, iu, ny, nxs)];
                    double u0 = (double)u[I3(k, 0, iu, ny, nxs)];
                    double d_vb = (j == 0 && vw < 0.0) ? mult : 0.0;
                    double d_dsum = (j == 1 ? 1.0 : -1.0) * (2.0 * mult);
                    grv += (-dy_inv * ct0) * (d_vb * du + 0.5 * u0 * d_dsum);
                }
                if (j == ny - 1 || j == ny) {
                    double ct1 = eff_c(ny - 1);
                    double vw = 0.5 * ((double)rv[I3(k, ny, cl, ny + 1, nx)] + (double)rv[I3(k, ny, cr, ny + 1, nx)]);
                    double du = (double)u[I3(k, ny - 1, iu, ny, nxs)] - (double)u[I3(k, ny - 2, iu, ny, nxs)];
                    double u1 = (double)u[I3(k, ny - 1, iu, ny, nxs)];
                    double d_vb = (j == ny && vw > 0.0) ? mult : 0.0;
                    double d_dsum = (j == ny ? 1.0 : -1.0) * (2.0 * mult);
                    grv += (-dy_inv * ct1) * (d_vb * du + 0.5 * u1 * d_dsum);
                }
            }
        }
        g_rv[I3(k, j, i, ny + 1, nx)] += grv;
    }

    // 3. g_rw[k, j, i] (i < nx, j < ny, k <= nz)
    if (i < nx && j < ny && g_rw && k > 0 && k < nz) {
        double grw = 0.0;
        int ius[2] = { i, open_x ? (i + 1) : ((i + 1) % nx) };
        for (int p = 0; p < 2; ++p) {
            int iu = ius[p];
            if (p == 1 && iu == ius[0]) continue;
            bool xedge = open_x && (iu == 0 || iu == nx);
            if (xedge && open_y) continue;
            if (open_x && iu == 0) {
                if (i == 0) grw += b_velz[I3(k, j, 0, ny, nxs)];
            } else if (open_x && iu == nx) {
                if (i == nx - 1) grw += b_velz[I3(k, j, nx, ny, nxs)];
            } else {
                int cl = open_x ? max(iu - 1, 0) : pwrap(iu - 1, nx);
                int cr = open_x ? min(iu, nx - 1) : pwrap(iu, nx);
                double mult = (cl == i ? 0.5 : 0.0) + (cr == i ? 0.5 : 0.0);
                grw += mult * b_velz[I3(k, j, iu, ny, nxs)];
            }
        }
        g_rw[I3(k, j, i, ny, nx)] += grw;
    }
}

extern "C" __global__
void flux_div_u_bwd_msf(
    const float* __restrict__ u, const float* __restrict__ ru, const float* __restrict__ rv,
    const double* __restrict__ cot_t, double* __restrict__ g_msf,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx, int open_x, int open_y, int spec)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int nxs = nx + 1;
    if (c >= ny * nxs || !g_msf) return;
    int j = c / nxs, i = c - j * nxs;
    bool xedge = open_x && (i == 0 || i == nx);
    if (xedge) return;
    int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
    int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
    int iu = open_x ? i : cr;
    double gm = 0.0;
    for (int k = 0; k < nz; ++k) {
        double ct = cot_t[I3(k, j, i, ny, nxs)];
        if (ct == 0.0) continue;
        double th = 0.0;
        double fx[2], dv;
        for (int s = 0; s < 2; ++s) {
            int m = (s == 0) ? cl : cr;
            double velx = 0.5 * ((double)ru[I3(k, j, m, ny, nxs)] + (double)ru[I3(k, j, m + 1, ny, nxs)]);
            u_xface_val_dvel(u, I3(k, j, 0, ny, nxs), m, nx, open_x, spec, velx, fx[s], dv);
        }
        th += -(fx[1] - fx[0]) * dx_inv;
        if (open_y && (j == 0 || j == ny - 1)) {
            if (!spec) {
                if (j == 0) {
                    double vw = 0.5 * ((double)rv[I3(k, 0, cl, ny + 1, nx)] + (double)rv[I3(k, 0, cr, ny + 1, nx)]);
                    double vb = fmin(vw, 0.0);
                    double dsum = ((double)rv[I3(k, 1, cl, ny + 1, nx)] - (double)rv[I3(k, 0, cl, ny + 1, nx)])
                                + ((double)rv[I3(k, 1, cr, ny + 1, nx)] - (double)rv[I3(k, 0, cr, ny + 1, nx)]);
                    th += -dy_inv * (vb * ((double)u[I3(k, 1, iu, ny, nxs)] - (double)u[I3(k, 0, iu, ny, nxs)])
                                     + 0.5 * (double)u[I3(k, 0, iu, ny, nxs)] * dsum);
                } else {
                    double vw = 0.5 * ((double)rv[I3(k, ny, cl, ny + 1, nx)] + (double)rv[I3(k, ny, cr, ny + 1, nx)]);
                    double vb = fmax(vw, 0.0);
                    double dsum = ((double)rv[I3(k, ny, cl, ny + 1, nx)] - (double)rv[I3(k, ny - 1, cl, ny + 1, nx)])
                                + ((double)rv[I3(k, ny, cr, ny + 1, nx)] - (double)rv[I3(k, ny - 1, cr, ny + 1, nx)]);
                    th += -dy_inv * (vb * ((double)u[I3(k, ny - 1, iu, ny, nxs)] - (double)u[I3(k, ny - 2, iu, ny, nxs)])
                                     + 0.5 * (double)u[I3(k, ny - 1, iu, ny, nxs)] * dsum);
                }
            }
        } else {
            double fy[2];
            for (int s = 0; s < 2; ++s) {
                int g = j + s;
                double vely = 0.5 * ((double)rv[I3(k, g, cl, ny + 1, nx)] + (double)rv[I3(k, g, cr, ny + 1, nx)]);
                cell_face_val_dvel(u, I3(k, 0, iu, ny, nxs), (size_t)nxs, g, ny, open_y, vely, fy[s], dv);
            }
            th += -(fy[1] - fy[0]) * dy_inv;
        }
        gm += ct * th;
    }
    g_msf[c] += gm;
}

extern "C" __global__
void flux_div_u_jvp(
    const float* __restrict__ u,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ d_u, const double* __restrict__ d_ru,
    const double* __restrict__ d_rv, const double* __restrict__ d_rw,
    const double* __restrict__ d_t, const double* __restrict__ d_msf,
    double* __restrict__ j_t,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nxs = nx + 1;
    if (i >= nxs || j >= ny || k >= nz) return;

    bool xedge = open_x && (i == 0 || i == nx);
    int cl = open_x ? max(i - 1, 0) : pwrap(i - 1, nx);
    int cr = open_x ? min(i, nx - 1) : pwrap(i, nx);
    int iu = open_x ? i : cr;
    double th = 0.0, dth = 0.0;

    if (!xedge) {
        double fx[2], dfx[2];
        size_t rbase = I3(k, j, 0, ny, nxs);
        for (int s = 0; s < 2; ++s) {
            int m = (s == 0) ? cl : cr;
            double velx = 0.5 * ((double)ru[rbase + m] + (double)ru[rbase + m + 1]);
            double dvelx = d_ru ? 0.5 * (d_ru[rbase + m] + d_ru[rbase + m + 1]) : 0.0;
            double dv;
            u_xface_val_dvel(u, rbase, m, nx, open_x, spec, velx, fx[s], dv);
            double dF = dv * dvelx;
            if (d_u) {
                if (open_x) {
                    int i0 = max(0, m - 2), i1 = min(nx, m + 3);
                    for (int ii = i0; ii <= i1; ++ii)
                        dF += u_xface_dq_at(u, rbase, m, ii, nx, 1, spec, velx) * d_u[rbase + ii];
                } else {
                    for (int sl = 0; sl < 6; ++sl)
                        dF += flux5_dq(sl, velx) * d_u[rbase + pwrap(m - 2 + sl, nx)];
                }
            }
            dfx[s] = dF;
        }
        th += -(fx[1] - fx[0]) * dx_inv;
        dth += -(dfx[1] - dfx[0]) * dx_inv;

        if (open_y && (j == 0 || j == ny - 1)) {
            if (!spec) {
                if (j == 0) {
                    double r0l = (double)rv[I3(k,0,cl,ny+1,nx)], dr0l = d_rv ? d_rv[I3(k,0,cl,ny+1,nx)] : 0.0;
                    double r0r = (double)rv[I3(k,0,cr,ny+1,nx)], dr0r = d_rv ? d_rv[I3(k,0,cr,ny+1,nx)] : 0.0;
                    double r1l = (double)rv[I3(k,1,cl,ny+1,nx)], dr1l = d_rv ? d_rv[I3(k,1,cl,ny+1,nx)] : 0.0;
                    double r1r = (double)rv[I3(k,1,cr,ny+1,nx)], dr1r = d_rv ? d_rv[I3(k,1,cr,ny+1,nx)] : 0.0;
                    double vw = 0.5 * (r0l + r0r), dvw = 0.5 * (dr0l + dr0r);
                    double vb = fmin(vw, 0.0), dvb = (vw < 0.0) ? dvw : 0.0;
                    double dsum = (r1l - r0l) + (r1r - r0r), ddsum = (dr1l - dr0l) + (dr1r - dr0r);
                    double u0 = (double)u[I3(k,0,iu,ny,nxs)], du0 = d_u ? d_u[I3(k,0,iu,ny,nxs)] : 0.0;
                    double u1 = (double)u[I3(k,1,iu,ny,nxs)], du1 = d_u ? d_u[I3(k,1,iu,ny,nxs)] : 0.0;
                    th += -dy_inv * (vb * (u1 - u0) + 0.5 * u0 * dsum);
                    dth += -dy_inv * (dvb * (u1 - u0) + vb * (du1 - du0) + 0.5 * (du0 * dsum + u0 * ddsum));
                } else {
                    double r0l = (double)rv[I3(k,ny-1,cl,ny+1,nx)], dr0l = d_rv ? d_rv[I3(k,ny-1,cl,ny+1,nx)] : 0.0;
                    double r0r = (double)rv[I3(k,ny-1,cr,ny+1,nx)], dr0r = d_rv ? d_rv[I3(k,ny-1,cr,ny+1,nx)] : 0.0;
                    double r1l = (double)rv[I3(k,ny,cl,ny+1,nx)],   dr1l = d_rv ? d_rv[I3(k,ny,cl,ny+1,nx)] : 0.0;
                    double r1r = (double)rv[I3(k,ny,cr,ny+1,nx)],   dr1r = d_rv ? d_rv[I3(k,ny,cr,ny+1,nx)] : 0.0;
                    double vw = 0.5 * (r1l + r1r), dvw = 0.5 * (dr1l + dr1r);
                    double vb = fmax(vw, 0.0), dvb = (vw > 0.0) ? dvw : 0.0;
                    double dsum = (r1l - r0l) + (r1r - r0r), ddsum = (dr1l - dr0l) + (dr1r - dr0r);
                    double u0 = (double)u[I3(k,ny-2,iu,ny,nxs)], du0 = d_u ? d_u[I3(k,ny-2,iu,ny,nxs)] : 0.0;
                    double u1 = (double)u[I3(k,ny-1,iu,ny,nxs)], du1 = d_u ? d_u[I3(k,ny-1,iu,ny,nxs)] : 0.0;
                    th += -dy_inv * (vb * (u1 - u0) + 0.5 * u1 * dsum);
                    dth += -dy_inv * (dvb * (u1 - u0) + vb * (du1 - du0) + 0.5 * (du1 * dsum + u1 * ddsum));
                }
            }
        } else {
            double fy[2], dfy[2];
            size_t cbase = I3(k, 0, iu, ny, nxs);
            for (int s = 0; s < 2; ++s) {
                int g = j + s;
                double vely = 0.5 * ((double)rv[I3(k, g, cl, ny + 1, nx)] + (double)rv[I3(k, g, cr, ny + 1, nx)]);
                double dvely = d_rv ? 0.5 * (d_rv[I3(k, g, cl, ny + 1, nx)] + d_rv[I3(k, g, cr, ny + 1, nx)]) : 0.0;
                double dv;
                cell_face_val_dvel(u, cbase, (size_t)nxs, g, ny, open_y, vely, fy[s], dv);
                double dF = dv * dvely;
                if (d_u) {
                    if (open_y) {
                        if (g > 0 && g < ny) {
                            int j0 = max(0, g - 3), j1 = min(ny - 1, g + 2);
                            for (int jj = j0; jj <= j1; ++jj)
                                dF += cell_face_dq_at(g, jj, ny, 1, vely) * d_u[cbase + (size_t)jj * nxs];
                        }
                    } else {
                        for (int sl = 0; sl < 6; ++sl)
                            dF += flux5_dq(sl, vely) * d_u[cbase + (size_t)pwrap(g - 3 + sl, ny) * nxs];
                    }
                }
                dfy[s] = dF;
            }
            th += -(fy[1] - fy[0]) * dy_inv;
            dth += -(dfy[1] - dfy[0]) * dy_inv;
        }
    }

    double dfz_term = 0.0;
    if (!(xedge && open_y)) {
        double dfz[2] = { 0.0, 0.0 };
        size_t col_off = (size_t)j * nxs + iu, kst = (size_t)ny * nxs;
        for (int s = 0; s < 2; ++s) {
            int kf = k + s;
            if (kf <= 0 || kf >= nz) continue;
            double velz, dvelz;
            if (open_x && i == 0) {
                velz = (double)rw[I3(kf, j, 0, ny, nx)];
                dvelz = d_rw ? d_rw[I3(kf, j, 0, ny, nx)] : 0.0;
            } else if (open_x && i == nx) {
                velz = (double)rw[I3(kf, j, nx - 1, ny, nx)];
                dvelz = d_rw ? d_rw[I3(kf, j, nx - 1, ny, nx)] : 0.0;
            } else {
                velz = 0.5 * ((double)rw[I3(kf, j, cl, ny, nx)] + (double)rw[I3(kf, j, cr, ny, nx)]);
                dvelz = d_rw ? 0.5 * (d_rw[I3(kf, j, cl, ny, nx)] + d_rw[I3(kf, j, cr, ny, nx)]) : 0.0;
            }
            double F, dv;
            zface_half_val_dvel(u, col_off, kst, kf, nz, velz, fnm, fnp, vorder, F, dv);
            double dF = dv * dvelz;
            if (d_u) {
                int k0 = max(0, kf - 3), k1 = min(nz - 1, kf + 2);
                for (int kk = k0; kk <= k1; ++kk)
                    dF += zface_half_dq_at(kf, kk, nz, velz, fnm, fnp, vorder) * d_u[col_off + (size_t)kk * kst];
            }
            dfz[s] = dF;
        }
        dfz_term = -(dfz[1] - dfz[0]) * (double)rdnw[k];
    }

    size_t tid = I3(k, j, i, ny, nxs);
    double m = has_msf ? (double)msf[(size_t)j * nxs + i] : 1.0;
    double dm = (has_msf && d_msf) ? d_msf[(size_t)j * nxs + i] : 0.0;
    j_t[tid] = (d_t ? d_t[tid] : 0.0) + (dm * th + m * dth) + dfz_term;
}

// ============================================================================
// 3. flux_div_v: BWD (mirror image of flux_div_u) + FP64 JVP
// ============================================================================
static __device__ __forceinline__
void v_yface_val_dvel(
    const float* __restrict__ v, size_t col_base, size_t ystride,
    int m, int ny, int open_y, int spec,
    double vely, double& F_out, double& dF_dvel)
{
    if (open_y) {
        int d = min(m, ny - 1 - m);
        if (d == 0) {
            double qa = (double)v[col_base + (size_t)m * ystride];
            double qb = (double)v[col_base + (size_t)(m + 1) * ystride];
            if (spec) {
                if (m == 0) { if (qb < 0.0) qa = qb; }
                else        { if (qa > 0.0) qb = qa; }
            }
            F_out = 0.5 * vely * (qa + qb);
            dF_dvel = 0.5 * (qa + qb);
        } else if (d == 1) {
            double qm2 = (double)v[col_base + (size_t)(m - 1) * ystride];
            double qm1 = (double)v[col_base + (size_t)m * ystride];
            double q0  = (double)v[col_base + (size_t)(m + 1) * ystride];
            double qp1 = (double)v[col_base + (size_t)(m + 2) * ystride];
            F_out = flux3h_d(qm2, qm1, q0, qp1, vely);
            dF_dvel = flux3h_dvel(qm2, qm1, q0, qp1, vely);
        } else {
            double qm3 = (double)v[col_base + (size_t)(m - 2) * ystride];
            double qm2 = (double)v[col_base + (size_t)(m - 1) * ystride];
            double qm1 = (double)v[col_base + (size_t)m * ystride];
            double q0  = (double)v[col_base + (size_t)(m + 1) * ystride];
            double qp1 = (double)v[col_base + (size_t)(m + 2) * ystride];
            double qp2 = (double)v[col_base + (size_t)(m + 3) * ystride];
            F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, vely);
            dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, vely);
        }
    } else {
        double qm3 = (double)v[col_base + (size_t)pwrap(m - 2, ny) * ystride];
        double qm2 = (double)v[col_base + (size_t)pwrap(m - 1, ny) * ystride];
        double qm1 = (double)v[col_base + (size_t)pwrap(m,     ny) * ystride];
        double q0  = (double)v[col_base + (size_t)pwrap(m + 1, ny) * ystride];
        double qp1 = (double)v[col_base + (size_t)pwrap(m + 2, ny) * ystride];
        double qp2 = (double)v[col_base + (size_t)pwrap(m + 3, ny) * ystride];
        F_out = flux5_d(qm3, qm2, qm1, q0, qp1, qp2, vely);
        dF_dvel = flux5_dvel(qm3, qm2, qm1, q0, qp1, qp2, vely);
    }
}

static __device__ __forceinline__
double v_yface_dq_at(const float* __restrict__ v, size_t col_base, size_t ystride,
                     int m, int idx, int ny, int open_y, int spec, double vely)
{
    if (open_y) {
        int d = min(m, ny - 1 - m);
        if (d == 0) {
            if (spec) {
                double qa = (double)v[col_base + (size_t)m * ystride];
                double qb = (double)v[col_base + (size_t)(m + 1) * ystride];
                if (m == 0) {
                    if (qb < 0.0) return (idx == 1) ? vely : 0.0;
                } else {
                    if (qa > 0.0) return (idx == m) ? vely : 0.0;
                }
            }
            return (idx == m || idx == m + 1) ? 0.5 * vely : 0.0;
        } else if (d == 1) {
            int s = idx - (m - 1);
            return (s >= 0 && s < 4) ? flux3h_dq(s, vely) : 0.0;
        } else {
            int s = idx - (m - 2);
            return (s >= 0 && s < 6) ? flux5_dq(s, vely) : 0.0;
        }
    } else {
        if (idx >= ny) return 0.0;
        double sum = 0.0;
        for (int s = 0; s < 6; ++s) {
            if (pwrap(m - 2 + s, ny) == idx) sum += flux5_dq(s, vely);
        }
        return sum;
    }
}

extern "C" __global__
void flux_div_v_bwd_p1(
    const float* __restrict__ v,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ cot_fy, double* __restrict__ b_vely, // (nz, ny, nx)
    double* __restrict__ cot_fx, double* __restrict__ b_velx, // (nz, ny+1, nx+1)
    double* __restrict__ cot_fz, double* __restrict__ b_velz, // (nz+1, ny+1, nx)
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nys = ny + 1;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msf[(size_t)jj * nx + ii] : 1.0;
    };

    // 1. y-face m = j (0..ny-1) for i < nx, k < nz
    if (i < nx && j < ny && k < nz) {
        int m = j;
        double cf = 0.0;
        if (!(open_y && m == 0))      cf -= mval(m, i) * dy_inv * cot_t[I3(k, m, i, nys, nx)];
        if (!(open_y && m + 1 == ny)) cf += mval(m + 1, i) * dy_inv * cot_t[I3(k, m + 1, i, nys, nx)];
        if (!open_y) {
            if (m == ny - 1) cf += mval(0, i) * dy_inv * cot_t[I3(k, 0, i, nys, nx)];
            if (m == 0)      cf -= mval(ny, i) * dy_inv * cot_t[I3(k, ny, i, nys, nx)];
        }
        size_t fiy = I3(k, m, i, ny, nx);
        cot_fy[fiy] = cf;
        if (cf != 0.0) {
            double vely = 0.5 * ((double)rv[I3(k, m, i, nys, nx)] + (double)rv[I3(k, m + 1, i, nys, nx)]);
            double F, dv;
            v_yface_val_dvel(v, I3(k, 0, i, nys, nx), (size_t)nx, m, ny, open_y, spec, vely, F, dv);
            b_vely[fiy] = cf * dv;
        } else {
            b_vely[fiy] = 0.0;
        }
    }

    // 2. x-face (k, jv=j, f=i) for i <= nx, j <= ny, k < nz
    if (k < nz) {
        size_t fix = I3(k, j, i, nys, nx + 1);
        bool skip = (open_y && (j == 0 || j == ny)) || (!open_y && j == ny);
        if (skip) {
            cot_fx[fix] = 0.0;
            b_velx[fix] = 0.0;
        } else {
            int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
            int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
            auto eff_cot = [&](int ii) -> double {
                double c = mval(j, ii) * cot_t[I3(k, j, ii, nys, nx)];
                if (!open_y && j == 0) c += mval(ny, ii) * cot_t[I3(k, ny, ii, nys, nx)];
                return c;
            };
            double cf = 0.0;
            if (i < nx && !(open_x && (i == 0 || i == nx - 1))) cf += dx_inv * eff_cot(i);
            if (i > 0  && !(open_x && (i - 1 == 0 || i - 1 == nx - 1))) cf -= dx_inv * eff_cot(i - 1);
            cot_fx[fix] = cf;
            if (cf != 0.0) {
                double velx = 0.5 * ((double)ru[I3(k, rs, i, ny, nx + 1)] + (double)ru[I3(k, rn, i, ny, nx + 1)]);
                double F, dv;
                cell_face_val_dvel(v, I3(k, j, 0, nys, nx), 1, i, nx, open_x, velx, F, dv);
                b_velx[fix] = cf * dv;
            } else {
                b_velx[fix] = 0.0;
            }
        }
    }

    // 3. z-face (kf=k, jv=j, i) for i < nx, j <= ny, k <= nz
    if (i < nx) {
        size_t fiz = I3(k, j, i, nys, nx);
        bool yedge = open_y && (j == 0 || j == ny);
        bool skip = yedge || (!open_y && j == ny);
        if (skip || k == 0 || k == nz) {
            cot_fz[fiz] = 0.0;
            b_velz[fiz] = 0.0;
        } else {
            auto eff_cot_z = [&](int kk) -> double {
                double c = cot_t[I3(kk, j, i, nys, nx)];
                if (!open_y && j == 0) c += cot_t[I3(kk, ny, i, nys, nx)];
                return c;
            };
            double cf = (double)rdnw[k] * eff_cot_z(k) - (double)rdnw[k - 1] * eff_cot_z(k - 1);
            cot_fz[fiz] = cf;
            if (cf != 0.0) {
                int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
                int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
                double velz = 0.5 * ((double)rw[I3(k, rs, i, ny, nx)] + (double)rw[I3(k, rn, i, ny, nx)]);
                double F, dv;
                zface_half_val_dvel(v, (size_t)j * nx + i, (size_t)nys * nx, k, nz, velz, fnm, fnp, vorder, F, dv);
                b_velz[fiz] = cf * dv;
            } else {
                b_velz[fiz] = 0.0;
            }
        }
    }
}

extern "C" __global__
void flux_div_v_bwd_p2(
    const float* __restrict__ v,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ fnm, const float* __restrict__ fnp, const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    const double* __restrict__ cot_fy, const double* __restrict__ b_vely,
    const double* __restrict__ cot_fx, const double* __restrict__ b_velx,
    const double* __restrict__ cot_fz, const double* __restrict__ b_velz,
    double* __restrict__ g_v, double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    double dx_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nys = ny + 1;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msf[(size_t)jj * nx + ii] : 1.0;
    };

    // 1. g_rv[k, j, i] and g_v[k, j, i] (i < nx, j <= ny, k < nz)
    if (i < nx && k < nz) {
        size_t vix = I3(k, j, i, nys, nx);
        if (g_rv) {
            double grv = 0.0;
            if (j < ny) grv += 0.5 * b_vely[I3(k, j, i, ny, nx)];
            if (j > 0)  grv += 0.5 * b_vely[I3(k, j - 1, i, ny, nx)];
            g_rv[vix] += grv;
        }
        if (g_v) {
            double gv = 0.0;
            // From y-faces m
            if (open_y) {
                int m0 = max(0, j - 3), m1 = min(ny - 1, j + 2);
                for (int m = m0; m <= m1; ++m) {
                    double cf = cot_fy[I3(k, m, i, ny, nx)];
                    if (cf != 0.0) {
                        double vely = 0.5 * ((double)rv[I3(k, m, i, nys, nx)] + (double)rv[I3(k, m + 1, i, nys, nx)]);
                        gv += cf * v_yface_dq_at(v, I3(k, 0, i, nys, nx), (size_t)nx, m, j, ny, 1, spec, vely);
                    }
                }
            } else if (j < ny) {
                int ms[6]; int nm = 0;
                for (int d = -3; d <= 2; ++d) {
                    int m = pwrap(j + d, ny);
                    bool dup = false;
                    for (int p = 0; p < nm; ++p) if (ms[p] == m) dup = true;
                    if (!dup) ms[nm++] = m;
                }
                for (int p = 0; p < nm; ++p) {
                    int m = ms[p];
                    double cf = cot_fy[I3(k, m, i, ny, nx)];
                    if (cf != 0.0) {
                        double vely = 0.5 * ((double)rv[I3(k, m, i, nys, nx)] + (double)rv[I3(k, m + 1, i, nys, nx)]);
                        gv += cf * v_yface_dq_at(v, I3(k, 0, i, nys, nx), (size_t)nx, m, j, ny, 0, spec, vely);
                    }
                }
            }

            // From x-faces
            bool skip_x = (open_y && (j == 0 || j == ny)) || (!open_y && j == ny);
            if (!skip_x) {
                int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
                int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
                if (open_x) {
                    int f0 = max(1, i - 2), f1 = min(nx - 1, i + 3);
                    for (int f = f0; f <= f1; ++f) {
                        double cf = cot_fx[I3(k, j, f, nys, nx + 1)];
                        if (cf != 0.0) {
                            double velx = 0.5 * ((double)ru[I3(k, rs, f, ny, nx + 1)] + (double)ru[I3(k, rn, f, ny, nx + 1)]);
                            gv += cf * cell_face_dq_at(f, i, nx, 1, velx);
                        }
                    }
                    if (!spec) {
                        auto eff_c = [&](int ii) {
                            double c = mval(j, ii) * cot_t[I3(k, j, ii, nys, nx)];
                            if (!open_y && j == 0) c += mval(ny, ii) * cot_t[I3(k, ny, ii, nys, nx)];
                            return c;
                        };
                        if (i == 0 || i == 1) {
                            double ct0 = eff_c(0);
                            double uw0 = 0.5 * ((double)ru[I3(k, rs, 0, ny, nx + 1)] + (double)ru[I3(k, rn, 0, ny, nx + 1)]);
                            double uw1 = 0.5 * ((double)ru[I3(k, rs, 1, ny, nx + 1)] + (double)ru[I3(k, rn, 1, ny, nx + 1)]);
                            double ub = fmin(uw0, 0.0);
                            if (i == 0) gv += (-dx_inv * ct0) * (-ub + (uw1 - uw0));
                            if (i == 1) gv += (-dx_inv * ct0) * (ub);
                        }
                        if (i == nx - 1 || i == nx - 2) {
                            double ct1 = eff_c(nx - 1);
                            double uw0 = 0.5 * ((double)ru[I3(k, rs, nx - 1, ny, nx + 1)] + (double)ru[I3(k, rn, nx - 1, ny, nx + 1)]);
                            double uw1 = 0.5 * ((double)ru[I3(k, rs, nx, ny, nx + 1)] + (double)ru[I3(k, rn, nx, ny, nx + 1)]);
                            double ub = fmax(uw1, 0.0);
                            if (i == nx - 1) gv += (-dx_inv * ct1) * (ub + (uw1 - uw0));
                            if (i == nx - 2) gv += (-dx_inv * ct1) * (-ub);
                        }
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
                        double cf = cot_fx[I3(k, j, f, nys, nx + 1)];
                        if (cf != 0.0) {
                            double velx = 0.5 * ((double)ru[I3(k, rs, f, ny, nx + 1)] + (double)ru[I3(k, rn, f, ny, nx + 1)]);
                            gv += cf * cell_face_dq_at(f, i, nx, 0, velx);
                        }
                    }
                }
            }

            // From z-faces
            bool skip_z = (open_y && (j == 0 || j == ny)) || (!open_y && j == ny);
            if (!skip_z) {
                int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
                int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
                int k0 = max(1, k - 2), k1 = min(nz - 1, k + 3);
                for (int kf = k0; kf <= k1; ++kf) {
                    double cf = cot_fz[I3(kf, j, i, nys, nx)];
                    if (cf != 0.0) {
                        double velz = 0.5 * ((double)rw[I3(kf, rs, i, ny, nx)] + (double)rw[I3(kf, rn, i, ny, nx)]);
                        gv += cf * zface_half_dq_at(kf, k, nz, velz, fnm, fnp, vorder);
                    }
                }
            }
            g_v[vix] += gv;
        }
    }

    // 2. g_ru[k, j, i] (j < ny, i <= nx, k < nz)
    if (j < ny && k < nz && g_ru) {
        double gru = 0.0;
        int jvs[2] = { j, open_y ? (j + 1) : ((j + 1) % ny) };
        for (int p = 0; p < 2; ++p) {
            int jv = jvs[p];
            if (p == 1 && jv == jvs[0]) continue;
            if (open_y && (jv == 0 || jv == ny)) continue;
            int rs = open_y ? max(jv - 1, 0) : pwrap(jv - 1, ny);
            int rn = open_y ? min(jv, ny - 1) : pwrap(jv, ny);
            double mult = (rs == j ? 0.5 : 0.0) + (rn == j ? 0.5 : 0.0);
            gru += mult * b_velx[I3(k, jv, i, nys, nx + 1)];
            if (open_x && !spec) {
                auto eff_c = [&](int ii) {
                    double c = mval(jv, ii) * cot_t[I3(k, jv, ii, nys, nx)];
                    if (!open_y && jv == 0) c += mval(ny, ii) * cot_t[I3(k, ny, ii, nys, nx)];
                    return c;
                };
                if (i == 0 || i == 1) {
                    double ct0 = eff_c(0);
                    double uw0 = 0.5 * ((double)ru[I3(k, rs, 0, ny, nx + 1)] + (double)ru[I3(k, rn, 0, ny, nx + 1)]);
                    double dv = (double)v[I3(k, jv, 1, nys, nx)] - (double)v[I3(k, jv, 0, nys, nx)];
                    double v0 = (double)v[I3(k, jv, 0, nys, nx)];
                    double d_ub = (i == 0 && uw0 < 0.0) ? mult : 0.0;
                    double d_diff = (i == 1 ? 1.0 : -1.0) * mult;
                    gru += (-dx_inv * ct0) * (d_ub * dv + v0 * d_diff);
                }
                if (i == nx - 1 || i == nx) {
                    double ct1 = eff_c(nx - 1);
                    double uw1 = 0.5 * ((double)ru[I3(k, rs, nx, ny, nx + 1)] + (double)ru[I3(k, rn, nx, ny, nx + 1)]);
                    double dv = (double)v[I3(k, jv, nx - 1, nys, nx)] - (double)v[I3(k, jv, nx - 2, nys, nx)];
                    double v1 = (double)v[I3(k, jv, nx - 1, nys, nx)];
                    double d_ub = (i == nx && uw1 > 0.0) ? mult : 0.0;
                    double d_diff = (i == nx ? 1.0 : -1.0) * mult;
                    gru += (-dx_inv * ct1) * (d_ub * dv + v1 * d_diff);
                }
            }
        }
        g_ru[I3(k, j, i, ny, nx + 1)] += gru;
    }

    // 3. g_rw[k, j, i] (i < nx, j < ny, k <= nz)
    if (i < nx && j < ny && g_rw && k > 0 && k < nz) {
        double grw = 0.0;
        int jvs[2] = { j, open_y ? (j + 1) : ((j + 1) % ny) };
        for (int p = 0; p < 2; ++p) {
            int jv = jvs[p];
            if (p == 1 && jv == jvs[0]) continue;
            if (open_y && (jv == 0 || jv == ny)) continue;
            int rs = open_y ? max(jv - 1, 0) : pwrap(jv - 1, ny);
            int rn = open_y ? min(jv, ny - 1) : pwrap(jv, ny);
            double mult = (rs == j ? 0.5 : 0.0) + (rn == j ? 0.5 : 0.0);
            grw += mult * b_velz[I3(k, jv, i, nys, nx)];
        }
        g_rw[I3(k, j, i, ny, nx)] += grw;
    }
}

extern "C" __global__
void flux_div_v_bwd_msf(
    const float* __restrict__ v, const float* __restrict__ ru, const float* __restrict__ rv,
    const double* __restrict__ cot_t, double* __restrict__ g_msf,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx, int open_x, int open_y, int spec)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int nys = ny + 1;
    if (c >= nys * nx || !g_msf) return;
    int j = c / nx, i = c - j * nx;
    bool yedge = open_y && (j == 0 || j == ny);
    if (yedge) return;
    int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
    int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
    int jv = open_y ? j : rn;
    double gm = 0.0;
    for (int k = 0; k < nz; ++k) {
        double ct = cot_t[I3(k, j, i, nys, nx)];
        if (ct == 0.0) continue;
        double th = 0.0;
        double fy[2], dv;
        for (int s = 0; s < 2; ++s) {
            int m = (s == 0) ? rs : rn;
            double vely = 0.5 * ((double)rv[I3(k, m, i, nys, nx)] + (double)rv[I3(k, m + 1, i, nys, nx)]);
            v_yface_val_dvel(v, I3(k, 0, i, nys, nx), (size_t)nx, m, ny, open_y, spec, vely, fy[s], dv);
        }
        th += -(fy[1] - fy[0]) * dy_inv;
        if (open_x && (i == 0 || i == nx - 1)) {
            if (!spec) {
                if (i == 0) {
                    double uw0 = 0.5 * ((double)ru[I3(k, rs, 0, ny, nx + 1)] + (double)ru[I3(k, rn, 0, ny, nx + 1)]);
                    double uw1 = 0.5 * ((double)ru[I3(k, rs, 1, ny, nx + 1)] + (double)ru[I3(k, rn, 1, ny, nx + 1)]);
                    double ub = fmin(uw0, 0.0);
                    th += -dx_inv * (ub * ((double)v[I3(k, jv, 1, nys, nx)] - (double)v[I3(k, jv, 0, nys, nx)])
                                     + (double)v[I3(k, jv, 0, nys, nx)] * (uw1 - uw0));
                } else {
                    double uw0 = 0.5 * ((double)ru[I3(k, rs, nx - 1, ny, nx + 1)] + (double)ru[I3(k, rn, nx - 1, ny, nx + 1)]);
                    double uw1 = 0.5 * ((double)ru[I3(k, rs, nx, ny, nx + 1)] + (double)ru[I3(k, rn, nx, ny, nx + 1)]);
                    double ub = fmax(uw1, 0.0);
                    th += -dx_inv * (ub * ((double)v[I3(k, jv, nx - 1, nys, nx)] - (double)v[I3(k, jv, nx - 2, nys, nx)])
                                     + (double)v[I3(k, jv, nx - 1, nys, nx)] * (uw1 - uw0));
                }
            }
        } else {
            double fx[2];
            for (int s = 0; s < 2; ++s) {
                int f = i + s;
                double velx = 0.5 * ((double)ru[I3(k, rs, f, ny, nx + 1)] + (double)ru[I3(k, rn, f, ny, nx + 1)]);
                cell_face_val_dvel(v, I3(k, jv, 0, nys, nx), 1, f, nx, open_x, velx, fx[s], dv);
            }
            th += -(fx[1] - fx[0]) * dx_inv;
        }
        gm += ct * th;
    }
    g_msf[c] += gm;
}

extern "C" __global__
void flux_div_v_jvp(
    const float* __restrict__ v,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ d_v, const double* __restrict__ d_ru,
    const double* __restrict__ d_rv, const double* __restrict__ d_rw,
    const double* __restrict__ d_t, const double* __restrict__ d_msf,
    double* __restrict__ j_t,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    int nys = ny + 1;
    if (i >= nx || j >= nys || k >= nz) return;

    bool yedge = open_y && (j == 0 || j == ny);
    int rs = open_y ? max(j - 1, 0) : pwrap(j - 1, ny);
    int rn = open_y ? min(j, ny - 1) : pwrap(j, ny);
    int jv = open_y ? j : rn;
    double th = 0.0, dth = 0.0;

    if (!yedge) {
        double fy[2], dfy[2];
        size_t cbase = I3(k, 0, i, nys, nx);
        for (int s = 0; s < 2; ++s) {
            int m = (s == 0) ? rs : rn;
            double vely = 0.5 * ((double)rv[cbase + (size_t)m * nx] + (double)rv[cbase + (size_t)(m + 1) * nx]);
            double dvely = d_rv ? 0.5 * (d_rv[cbase + (size_t)m * nx] + d_rv[cbase + (size_t)(m + 1) * nx]) : 0.0;
            double dv;
            v_yface_val_dvel(v, cbase, (size_t)nx, m, ny, open_y, spec, vely, fy[s], dv);
            double dF = dv * dvely;
            if (d_v) {
                if (open_y) {
                    int j0 = max(0, m - 2), j1 = min(ny, m + 3);
                    for (int jj = j0; jj <= j1; ++jj)
                        dF += v_yface_dq_at(v, cbase, (size_t)nx, m, jj, ny, 1, spec, vely) * d_v[cbase + (size_t)jj * nx];
                } else {
                    for (int sl = 0; sl < 6; ++sl)
                        dF += flux5_dq(sl, vely) * d_v[cbase + (size_t)pwrap(m - 2 + sl, ny) * nx];
                }
            }
            dfy[s] = dF;
        }
        th += -(fy[1] - fy[0]) * dy_inv;
        dth += -(dfy[1] - dfy[0]) * dy_inv;

        if (open_x && (i == 0 || i == nx - 1)) {
            if (!spec) {
                if (i == 0) {
                    double u0s = (double)ru[I3(k,rs,0,ny,nx+1)], du0s = d_ru ? d_ru[I3(k,rs,0,ny,nx+1)] : 0.0;
                    double u0n = (double)ru[I3(k,rn,0,ny,nx+1)], du0n = d_ru ? d_ru[I3(k,rn,0,ny,nx+1)] : 0.0;
                    double u1s = (double)ru[I3(k,rs,1,ny,nx+1)], du1s = d_ru ? d_ru[I3(k,rs,1,ny,nx+1)] : 0.0;
                    double u1n = (double)ru[I3(k,rn,1,ny,nx+1)], du1n = d_ru ? d_ru[I3(k,rn,1,ny,nx+1)] : 0.0;
                    double uw0 = 0.5 * (u0s + u0n), duw0 = 0.5 * (du0s + du0n);
                    double uw1 = 0.5 * (u1s + u1n), duw1 = 0.5 * (du1s + du1n);
                    double ub = fmin(uw0, 0.0), dub = (uw0 < 0.0) ? duw0 : 0.0;
                    double v0 = (double)v[I3(k,jv,0,nys,nx)], dv0 = d_v ? d_v[I3(k,jv,0,nys,nx)] : 0.0;
                    double v1 = (double)v[I3(k,jv,1,nys,nx)], dv1 = d_v ? d_v[I3(k,jv,1,nys,nx)] : 0.0;
                    th += -dx_inv * (ub * (v1 - v0) + v0 * (uw1 - uw0));
                    dth += -dx_inv * (dub * (v1 - v0) + ub * (dv1 - dv0) + dv0 * (uw1 - uw0) + v0 * (duw1 - duw0));
                } else {
                    double u0s = (double)ru[I3(k,rs,nx-1,ny,nx+1)], du0s = d_ru ? d_ru[I3(k,rs,nx-1,ny,nx+1)] : 0.0;
                    double u0n = (double)ru[I3(k,rn,nx-1,ny,nx+1)], du0n = d_ru ? d_ru[I3(k,rn,nx-1,ny,nx+1)] : 0.0;
                    double u1s = (double)ru[I3(k,rs,nx,ny,nx+1)],   du1s = d_ru ? d_ru[I3(k,rs,nx,ny,nx+1)] : 0.0;
                    double u1n = (double)ru[I3(k,rn,nx,ny,nx+1)],   du1n = d_ru ? d_ru[I3(k,rn,nx,ny,nx+1)] : 0.0;
                    double uw0 = 0.5 * (u0s + u0n), duw0 = 0.5 * (du0s + du0n);
                    double uw1 = 0.5 * (u1s + u1n), duw1 = 0.5 * (du1s + du1n);
                    double ub = fmax(uw1, 0.0), dub = (uw1 > 0.0) ? duw1 : 0.0;
                    double v0 = (double)v[I3(k,jv,nx-2,nys,nx)], dv0 = d_v ? d_v[I3(k,jv,nx-2,nys,nx)] : 0.0;
                    double v1 = (double)v[I3(k,jv,nx-1,nys,nx)], dv1 = d_v ? d_v[I3(k,jv,nx-1,nys,nx)] : 0.0;
                    th += -dx_inv * (ub * (v1 - v0) + v1 * (uw1 - uw0));
                    dth += -dx_inv * (dub * (v1 - v0) + ub * (dv1 - dv0) + dv1 * (uw1 - uw0) + v1 * (duw1 - duw0));
                }
            }
        } else {
            double fx[2], dfx[2];
            size_t rbase = I3(k, jv, 0, nys, nx);
            for (int s = 0; s < 2; ++s) {
                int f = i + s;
                double velx = 0.5 * ((double)ru[I3(k, rs, f, ny, nx + 1)] + (double)ru[I3(k, rn, f, ny, nx + 1)]);
                double dvelx = d_ru ? 0.5 * (d_ru[I3(k, rs, f, ny, nx + 1)] + d_ru[I3(k, rn, f, ny, nx + 1)]) : 0.0;
                double dv;
                cell_face_val_dvel(v, rbase, 1, f, nx, open_x, velx, fx[s], dv);
                double dF = dv * dvelx;
                if (d_v) {
                    if (open_x) {
                        if (f > 0 && f < nx) {
                            int i0 = max(0, f - 3), i1 = min(nx - 1, f + 2);
                            for (int ii = i0; ii <= i1; ++ii)
                                dF += cell_face_dq_at(f, ii, nx, 1, velx) * d_v[rbase + ii];
                        }
                    } else {
                        for (int sl = 0; sl < 6; ++sl)
                            dF += flux5_dq(sl, velx) * d_v[rbase + pwrap(f - 3 + sl, nx)];
                    }
                }
                dfx[s] = dF;
            }
            th += -(fx[1] - fx[0]) * dx_inv;
            dth += -(dfx[1] - dfx[0]) * dx_inv;
        }
    }

    double dfz_term = 0.0;
    if (!yedge) {
        double dfz[2] = { 0.0, 0.0 };
        size_t col_off = (size_t)jv * nx + i, kst = (size_t)nys * nx;
        for (int s = 0; s < 2; ++s) {
            int kf = k + s;
            if (kf <= 0 || kf >= nz) continue;
            double velz = 0.5 * ((double)rw[I3(kf, rs, i, ny, nx)] + (double)rw[I3(kf, rn, i, ny, nx)]);
            double dvelz = d_rw ? 0.5 * (d_rw[I3(kf, rs, i, ny, nx)] + d_rw[I3(kf, rn, i, ny, nx)]) : 0.0;
            double F, dv;
            zface_half_val_dvel(v, col_off, kst, kf, nz, velz, fnm, fnp, vorder, F, dv);
            double dF = dv * dvelz;
            if (d_v) {
                int k0 = max(0, kf - 3), k1 = min(nz - 1, kf + 2);
                for (int kk = k0; kk <= k1; ++kk)
                    dF += zface_half_dq_at(kf, kk, nz, velz, fnm, fnp, vorder) * d_v[col_off + (size_t)kk * kst];
            }
            dfz[s] = dF;
        }
        dfz_term = -(dfz[1] - dfz[0]) * (double)rdnw[k];
    }

    size_t tid = I3(k, j, i, nys, nx);
    double m = has_msf ? (double)msf[(size_t)j * nx + i] : 1.0;
    double dm = (has_msf && d_msf) ? d_msf[(size_t)j * nx + i] : 0.0;
    j_t[tid] = (d_t ? d_t[tid] : 0.0) + (dm * th + m * dth) + dfz_term;
}

// ============================================================================
// 4. flux_div_w: BWD (face-cotangent + gather-transpose) + FP64 JVP
// ============================================================================
static __device__ __forceinline__
double w_horz_vel(const float* __restrict__ flux, int k, int j, int i, int nz, int nys, int nxs,
                  const float* __restrict__ fnm, const float* __restrict__ fnp)
{
    if (k == nz) {
        return (2.0 - (double)fnm[nz - 1]) * (double)flux[I3S(nz - 1, j, i, nys, nxs)]
             - (double)fnp[nz - 1] * (double)flux[I3S(nz - 2, j, i, nys, nxs)];
    }
    return (double)fnm[k] * (double)flux[I3S(k, j, i, nys, nxs)]
         + (double)fnp[k] * (double)flux[I3S(k - 1, j, i, nys, nxs)];
}

extern "C" __global__
void flux_div_w_bwd_p1(
    const float* __restrict__ w,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdn, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ cot_t,
    double* __restrict__ cot_fx, double* __restrict__ b_velx, // (nz+1, ny, nx+1)
    double* __restrict__ cot_fy, double* __restrict__ b_vely, // (nz+1, ny+1, nx)
    double* __restrict__ cot_fz, double* __restrict__ b_velz, // (nz, ny, nx)
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    auto mval = [&](int jj, int ii) -> double {
        return has_msf ? (double)msf[(size_t)jj * nx + ii] : 1.0;
    };

    // 1. x-face (k, j, f=i) for k = 1..nz (k==nz only if nz>=2), j < ny
    if (j < ny) {
        size_t fix = I3(k, j, i, ny, nx + 1);
        if (k == 0 || (k == nz && nz < 2)) {
            cot_fx[fix] = 0.0; b_velx[fix] = 0.0;
        } else {
            double cf = 0.0;
            if (i < nx && !(open_x && (i == 0 || i == nx - 1))) cf += mval(j, i) * dx_inv * cot_t[I3(k, j, i, ny, nx)];
            if (i > 0  && !(open_x && (i - 1 == 0 || i - 1 == nx - 1))) cf -= mval(j, i - 1) * dx_inv * cot_t[I3(k, j, i - 1, ny, nx)];
            cot_fx[fix] = cf;
            double bvx = 0.0;
            if (cf != 0.0) {
                double velx = w_horz_vel(ru, k, j, i, nz, ny, nx + 1, fnm, fnp);
                double F, dv;
                cell_face_val_dvel(w, I3(k, j, 0, ny, nx), 1, i, nx, open_x, velx, F, dv);
                bvx += cf * dv;
            }
            if (open_x && !spec) {
                if (i == 0 || i == 1) {
                    double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                    double r0 = w_horz_vel(ru, k, j, 0, nz, ny, nx + 1, fnm, fnp);
                    double r1 = w_horz_vel(ru, k, j, 1, nz, ny, nx + 1, fnm, fnp);
                    double avg = 0.5 * (r0 + r1);
                    double dq = (double)w[I3(k, j, 1, ny, nx)] - (double)w[I3(k, j, 0, ny, nx)];
                    double w0 = (double)w[I3(k, j, 0, ny, nx)];
                    double d_ub = (avg < 0.0) ? 0.5 : 0.0;
                    double d_diff = (i == 1) ? 1.0 : -1.0;
                    bvx += (-dx_inv * ct0) * (d_ub * dq + w0 * d_diff);
                }
                if (i == nx - 1 || i == nx) {
                    double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                    double r0 = w_horz_vel(ru, k, j, nx - 1, nz, ny, nx + 1, fnm, fnp);
                    double r1 = w_horz_vel(ru, k, j, nx, nz, ny, nx + 1, fnm, fnp);
                    double avg = 0.5 * (r0 + r1);
                    double dq = (double)w[I3(k, j, nx - 1, ny, nx)] - (double)w[I3(k, j, nx - 2, ny, nx)];
                    double w1 = (double)w[I3(k, j, nx - 1, ny, nx)];
                    double d_ub = (avg > 0.0) ? 0.5 : 0.0;
                    double d_diff = (i == nx) ? 1.0 : -1.0;
                    bvx += (-dx_inv * ct1) * (d_ub * dq + w1 * d_diff);
                }
            }
            b_velx[fix] = bvx;
        }
    }

    // 2. y-face (k, g=j, i) for k = 1..nz, i < nx
    if (i < nx) {
        size_t fiy = I3(k, j, i, ny + 1, nx);
        if (k == 0 || (k == nz && nz < 2)) {
            cot_fy[fiy] = 0.0; b_vely[fiy] = 0.0;
        } else {
            double cf = 0.0;
            if (j < ny && !(open_y && (j == 0 || j == ny - 1))) cf += mval(j, i) * dy_inv * cot_t[I3(k, j, i, ny, nx)];
            if (j > 0  && !(open_y && (j - 1 == 0 || j - 1 == ny - 1))) cf -= mval(j - 1, i) * dy_inv * cot_t[I3(k, j - 1, i, ny, nx)];
            cot_fy[fiy] = cf;
            double bvy = 0.0;
            if (cf != 0.0) {
                double vely = w_horz_vel(rv, k, j, i, nz, ny + 1, nx, fnm, fnp);
                double F, dv;
                cell_face_val_dvel(w, I3(k, 0, i, ny, nx), (size_t)nx, j, ny, open_y, vely, F, dv);
                bvy += cf * dv;
            }
            if (open_y && !spec) {
                if (j == 0 || j == 1) {
                    double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                    double r0 = w_horz_vel(rv, k, 0, i, nz, ny + 1, nx, fnm, fnp);
                    double r1 = w_horz_vel(rv, k, 1, i, nz, ny + 1, nx, fnm, fnp);
                    double avg = 0.5 * (r0 + r1);
                    double dq = (double)w[I3(k, 1, i, ny, nx)] - (double)w[I3(k, 0, i, ny, nx)];
                    double w0 = (double)w[I3(k, 0, i, ny, nx)];
                    double d_vb = (avg < 0.0) ? 0.5 : 0.0;
                    double d_diff = (j == 1) ? 1.0 : -1.0;
                    bvy += (-dy_inv * ct0) * (d_vb * dq + w0 * d_diff);
                }
                if (j == ny - 1 || j == ny) {
                    double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                    double r0 = w_horz_vel(rv, k, ny - 1, i, nz, ny + 1, nx, fnm, fnp);
                    double r1 = w_horz_vel(rv, k, ny, i, nz, ny + 1, nx, fnm, fnp);
                    double avg = 0.5 * (r0 + r1);
                    double dq = (double)w[I3(k, ny - 1, i, ny, nx)] - (double)w[I3(k, ny - 2, i, ny, nx)];
                    double w1 = (double)w[I3(k, ny - 1, i, ny, nx)];
                    double d_vb = (avg > 0.0) ? 0.5 : 0.0;
                    double d_diff = (j == ny) ? 1.0 : -1.0;
                    bvy += (-dy_inv * ct1) * (d_vb * dq + w1 * d_diff);
                }
            }
            b_vely[fiy] = bvy;
        }
    }

    // 3. z-face m = k (0..nz-1) for i < nx, j < ny
    if (i < nx && j < ny && k < nz) {
        int m = k;
        double cf = 0.0;
        // w-level m (if m >= 1) uses fz[1] = F(m) with -rdn[m]
        if (m >= 1) cf -= (double)rdn[m] * cot_t[I3(m, j, i, ny, nx)];
        // w-level m + 1 (if m + 1 < nz) uses fz[0] = F(m) with +rdn[m + 1]
        if (m + 1 < nz) cf += (double)rdn[m + 1] * cot_t[I3(m + 1, j, i, ny, nx)];
        // Lid w-level k = nz (when nz >= 2) uses top_flux = F(nz - 1) with +2 * rdn[nz - 1]!
        if (m == nz - 1 && nz >= 2) cf += 2.0 * (double)rdn[nz - 1] * cot_t[I3(nz, j, i, ny, nx)];
        size_t fiz = I3(m, j, i, ny, nx);
        cot_fz[fiz] = cf;
        if (cf != 0.0) {
            double velz = 0.5 * ((double)rw[I3(m, j, i, ny, nx)] + (double)rw[I3(m + 1, j, i, ny, nx)]);
            double F, dv;
            zface_w_val_dvel(w, (size_t)j * nx + i, (size_t)ny * nx, m, nz, velz, vorder, F, dv);
            b_velz[fiz] = cf * dv;
        } else {
            b_velz[fiz] = 0.0;
        }
    }
}

extern "C" __global__
void flux_div_w_bwd_p2(
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const double* __restrict__ cot_t,
    const double* __restrict__ cot_fx, const double* __restrict__ b_velx,
    const double* __restrict__ cot_fy, const double* __restrict__ b_vely,
    const double* __restrict__ cot_fz, const double* __restrict__ b_velz,
    double* __restrict__ g_w, double* __restrict__ g_ru, double* __restrict__ g_rv, double* __restrict__ g_rw,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    // 1. g_ru[k, j, i] (k < nz, j < ny, i <= nx)
    if (k < nz && j < ny && g_ru) {
        double gru = 0.0;
        // w-level kw = k (if k >= 1) uses fnm[k] * ru[k]
        if (k >= 1) gru += (double)fnm[k] * b_velx[I3(k, j, i, ny, nx + 1)];
        // w-level kw = k + 1 (if k + 1 < nz) uses fnp[k + 1] * ru[k]
        if (k + 1 < nz) gru += (double)fnp[k + 1] * b_velx[I3(k + 1, j, i, ny, nx + 1)];
        // Lid w-level kw = nz (if nz >= 2) uses (2 - fnm[nz-1])*ru[nz-1] - fnp[nz-1]*ru[nz-2]
        if (nz >= 2) {
            if (k == nz - 1) gru += (2.0 - (double)fnm[nz - 1]) * b_velx[I3(nz, j, i, ny, nx + 1)];
            if (k == nz - 2) gru += (-(double)fnp[nz - 1]) * b_velx[I3(nz, j, i, ny, nx + 1)];
        }
        g_ru[I3(k, j, i, ny, nx + 1)] += gru;
    }

    // 2. g_rv[k, j, i] (k < nz, j <= ny, i < nx)
    if (k < nz && i < nx && g_rv) {
        double grv = 0.0;
        if (k >= 1) grv += (double)fnm[k] * b_vely[I3(k, j, i, ny + 1, nx)];
        if (k + 1 < nz) grv += (double)fnp[k + 1] * b_vely[I3(k + 1, j, i, ny + 1, nx)];
        if (nz >= 2) {
            if (k == nz - 1) grv += (2.0 - (double)fnm[nz - 1]) * b_vely[I3(nz, j, i, ny + 1, nx)];
            if (k == nz - 2) grv += (-(double)fnp[nz - 1]) * b_vely[I3(nz, j, i, ny + 1, nx)];
        }
        g_rv[I3(k, j, i, ny + 1, nx)] += grv;
    }

    // 3. g_rw[k, j, i] and g_w[k, j, i] (k <= nz, j < ny, i < nx)
    if (i < nx && j < ny) {
        size_t wix = I3(k, j, i, ny, nx);
        if (g_rw) {
            double grw = 0.0;
            if (k < nz) grw += 0.5 * b_velz[I3(k, j, i, ny, nx)];
            if (k > 0)  grw += 0.5 * b_velz[I3(k - 1, j, i, ny, nx)];
            g_rw[wix] += grw;
        }
        if (g_w) {
            double gw = 0.0;
            // Horizontal x/y faces at same w-level k (active for k = 1..nz when nz>=2 or 1..nz-1)
            if (k >= 1 && (k < nz || nz >= 2)) {
                // x-faces
                if (open_x) {
                    int f0 = max(1, i - 2), f1 = min(nx - 1, i + 3);
                    for (int f = f0; f <= f1; ++f) {
                        double cf = cot_fx[I3(k, j, f, ny, nx + 1)];
                        if (cf != 0.0) {
                            double velx = w_horz_vel(ru, k, j, f, nz, ny, nx + 1, fnm, fnp);
                            gw += cf * cell_face_dq_at(f, i, nx, 1, velx);
                        }
                    }
                    if (!spec) {
                        if (i == 0 || i == 1) {
                            double ct0 = cot_t[I3(k, j, 0, ny, nx)];
                            double r0 = w_horz_vel(ru, k, j, 0, nz, ny, nx + 1, fnm, fnp);
                            double r1 = w_horz_vel(ru, k, j, 1, nz, ny, nx + 1, fnm, fnp);
                            double ub = fmin(0.5 * (r0 + r1), 0.0);
                            if (i == 0) gw += (-dx_inv * ct0) * (-ub + (r1 - r0));
                            if (i == 1) gw += (-dx_inv * ct0) * (ub);
                        }
                        if (i == nx - 1 || i == nx - 2) {
                            double ct1 = cot_t[I3(k, j, nx - 1, ny, nx)];
                            double r0 = w_horz_vel(ru, k, j, nx - 1, nz, ny, nx + 1, fnm, fnp);
                            double r1 = w_horz_vel(ru, k, j, nx, nz, ny, nx + 1, fnm, fnp);
                            double ub = fmax(0.5 * (r0 + r1), 0.0);
                            if (i == nx - 1) gw += (-dx_inv * ct1) * (ub + (r1 - r0));
                            if (i == nx - 2) gw += (-dx_inv * ct1) * (-ub);
                        }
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
                        double cf = cot_fx[I3(k, j, f, ny, nx + 1)];
                        if (cf != 0.0) {
                            double velx = w_horz_vel(ru, k, j, f, nz, ny, nx + 1, fnm, fnp);
                            gw += cf * cell_face_dq_at(f, i, nx, 0, velx);
                        }
                    }
                }

                // y-faces
                if (open_y) {
                    int g0 = max(1, j - 2), g1 = min(ny - 1, j + 3);
                    for (int g = g0; g <= g1; ++g) {
                        double cf = cot_fy[I3(k, g, i, ny + 1, nx)];
                        if (cf != 0.0) {
                            double vely = w_horz_vel(rv, k, g, i, nz, ny + 1, nx, fnm, fnp);
                            gw += cf * cell_face_dq_at(g, j, ny, 1, vely);
                        }
                    }
                    if (!spec) {
                        if (j == 0 || j == 1) {
                            double ct0 = cot_t[I3(k, 0, i, ny, nx)];
                            double r0 = w_horz_vel(rv, k, 0, i, nz, ny + 1, nx, fnm, fnp);
                            double r1 = w_horz_vel(rv, k, 1, i, nz, ny + 1, nx, fnm, fnp);
                            double vb = fmin(0.5 * (r0 + r1), 0.0);
                            if (j == 0) gw += (-dy_inv * ct0) * (-vb + (r1 - r0));
                            if (j == 1) gw += (-dy_inv * ct0) * (vb);
                        }
                        if (j == ny - 1 || j == ny - 2) {
                            double ct1 = cot_t[I3(k, ny - 1, i, ny, nx)];
                            double r0 = w_horz_vel(rv, k, ny - 1, i, nz, ny + 1, nx, fnm, fnp);
                            double r1 = w_horz_vel(rv, k, ny, i, nz, ny + 1, nx, fnm, fnp);
                            double vb = fmax(0.5 * (r0 + r1), 0.0);
                            if (j == ny - 1) gw += (-dy_inv * ct1) * (vb + (r1 - r0));
                            if (j == ny - 2) gw += (-dy_inv * ct1) * (-vb);
                        }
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
                        double cf = cot_fy[I3(k, g, i, ny + 1, nx)];
                        if (cf != 0.0) {
                            double vely = w_horz_vel(rv, k, g, i, nz, ny + 1, nx, fnm, fnp);
                            gw += cf * cell_face_dq_at(g, j, ny, 0, vely);
                        }
                    }
                }
            }

            // Vertical mass-level faces m in [max(0, k-3), min(nz-1, k+2)]
            int m0 = max(0, k - 3), m1 = min(nz - 1, k + 2);
            for (int m = m0; m <= m1; ++m) {
                double cf = cot_fz[I3(m, j, i, ny, nx)];
                if (cf != 0.0) {
                    double velz = 0.5 * ((double)rw[I3(m, j, i, ny, nx)] + (double)rw[I3(m + 1, j, i, ny, nx)]);
                    gw += cf * zface_w_dq_at(m, k, nz, velz, vorder);
                }
            }
            g_w[wix] += gw;
        }
    }
}

extern "C" __global__
void flux_div_w_bwd_msf(
    const float* __restrict__ w, const float* __restrict__ ru, const float* __restrict__ rv,
    const float* __restrict__ fnm, const float* __restrict__ fnp,
    const double* __restrict__ cot_t, double* __restrict__ g_msf,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx, int open_x, int open_y)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || !g_msf) return;
    int j = c / nx, i = c - j * nx;
    double gm = 0.0;
    int kmax = (nz >= 2) ? nz : (nz - 1);
    for (int k = 1; k <= kmax; ++k) {
        double ct = cot_t[I3(k, j, i, ny, nx)];
        if (ct == 0.0) continue;
        double th = 0.0;
        if (!(open_x && (i == 0 || i == nx - 1))) {
            double f0, f1, dv;
            double v0 = w_horz_vel(ru, k, j, i, nz, ny, nx + 1, fnm, fnp);
            double v1 = w_horz_vel(ru, k, j, i + 1, nz, ny, nx + 1, fnm, fnp);
            cell_face_val_dvel(w, I3(k, j, 0, ny, nx), 1, i,     nx, open_x, v0, f0, dv);
            cell_face_val_dvel(w, I3(k, j, 0, ny, nx), 1, i + 1, nx, open_x, v1, f1, dv);
            th += -(f1 - f0) * dx_inv;
        }
        if (!(open_y && (j == 0 || j == ny - 1))) {
            double f0, f1, dv;
            double v0 = w_horz_vel(rv, k, j, i, nz, ny + 1, nx, fnm, fnp);
            double v1 = w_horz_vel(rv, k, j + 1, i, nz, ny + 1, nx, fnm, fnp);
            cell_face_val_dvel(w, I3(k, 0, i, ny, nx), (size_t)nx, j,     ny, open_y, v0, f0, dv);
            cell_face_val_dvel(w, I3(k, 0, i, ny, nx), (size_t)nx, j + 1, ny, open_y, v1, f1, dv);
            th += -(f1 - f0) * dy_inv;
        }
        gm += ct * th;
    }
    g_msf[c] += gm;
}

extern "C" __global__
void flux_div_w_jvp(
    const float* __restrict__ w,
    const float* __restrict__ ru, const float* __restrict__ rv, const float* __restrict__ rw,
    const float* __restrict__ rdn, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ msf,
    const double* __restrict__ d_w, const double* __restrict__ d_ru,
    const double* __restrict__ d_rv, const double* __restrict__ d_rw,
    const double* __restrict__ d_t, const double* __restrict__ d_msf,
    double* __restrict__ j_t,
    double dx_inv, double dy_inv,
    int nz, int ny, int nx,
    int open_x, int open_y, int has_msf, int spec, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k > nz) return;
    size_t tid = I3(k, j, i, ny, nx);
    if (k == 0 || (k == nz && nz < 2)) {
        j_t[tid] = d_t ? d_t[tid] : 0.0;
        return;
    }

    auto dhvel = [&](const double* df, int kk, int jj, int ii, int nys, int nxs) -> double {
        if (!df) return 0.0;
        if (kk == nz) {
            return (2.0 - (double)fnm[nz - 1]) * df[I3S(nz - 1, jj, ii, nys, nxs)]
                 - (double)fnp[nz - 1] * df[I3S(nz - 2, jj, ii, nys, nxs)];
        }
        return (double)fnm[kk] * df[I3S(kk, jj, ii, nys, nxs)]
             + (double)fnp[kk] * df[I3S(kk - 1, jj, ii, nys, nxs)];
    };

    auto cell_jvp = [&](size_t base, size_t stride, int f, int n, int is_open, double vel, double dvel, double& F_out) -> double {
        double dv;
        cell_face_val_dvel(w, base, stride, f, n, is_open, vel, F_out, dv);
        double dF = dv * dvel;
        if (!d_w) return dF;
        if (is_open) {
            if (f <= 0 || f >= n) return 0.0;
            int i0 = max(0, f - 3), i1 = min(n - 1, f + 2);
            for (int ii = i0; ii <= i1; ++ii) dF += cell_face_dq_at(f, ii, n, 1, vel) * d_w[base + (size_t)ii * stride];
        } else {
            for (int sl = 0; sl < 6; ++sl) dF += flux5_dq(sl, vel) * d_w[base + (size_t)pwrap(f - 3 + sl, n) * stride];
        }
        return dF;
    };

    double th = 0.0, dth = 0.0, dtb = 0.0;
    if (open_x && (i == 0 || i == nx - 1)) {
        if (!spec) {
            int f0 = (i == 0) ? 0 : nx - 1;
            double r0 = w_horz_vel(ru, k, j, f0, nz, ny, nx + 1, fnm, fnp), dr0 = dhvel(d_ru, k, j, f0, ny, nx + 1);
            double r1 = w_horz_vel(ru, k, j, f0 + 1, nz, ny, nx + 1, fnm, fnp), dr1 = dhvel(d_ru, k, j, f0 + 1, ny, nx + 1);
            double avg = 0.5 * (r0 + r1);
            double ub = (i == 0) ? fmin(avg, 0.0) : fmax(avg, 0.0);
            double dub = (i == 0 ? (avg < 0.0) : (avg > 0.0)) ? 0.5 * (dr0 + dr1) : 0.0;
            int ia = (i == 0) ? 1 : nx - 1, ib = (i == 0) ? 0 : nx - 2;
            double dq = (double)w[I3(k,j,ia,ny,nx)] - (double)w[I3(k,j,ib,ny,nx)];
            double ddq = d_w ? (d_w[I3(k,j,ia,ny,nx)] - d_w[I3(k,j,ib,ny,nx)]) : 0.0;
            double wi = (double)w[tid], dwi = d_w ? d_w[tid] : 0.0;
            dtb += -dx_inv * (dub * dq + ub * ddq + dwi * (r1 - r0) + wi * (dr1 - dr0));
        }
    } else {
        double f0, f1;
        double v0 = w_horz_vel(ru, k, j, i, nz, ny, nx + 1, fnm, fnp), dv0 = dhvel(d_ru, k, j, i, ny, nx + 1);
        double v1 = w_horz_vel(ru, k, j, i + 1, nz, ny, nx + 1, fnm, fnp), dv1 = dhvel(d_ru, k, j, i + 1, ny, nx + 1);
        double df0 = cell_jvp(I3(k, j, 0, ny, nx), 1, i,     nx, open_x, v0, dv0, f0);
        double df1 = cell_jvp(I3(k, j, 0, ny, nx), 1, i + 1, nx, open_x, v1, dv1, f1);
        th += -(f1 - f0) * dx_inv;
        dth += -(df1 - df0) * dx_inv;
    }

    if (open_y && (j == 0 || j == ny - 1)) {
        if (!spec) {
            int g0 = (j == 0) ? 0 : ny - 1;
            double r0 = w_horz_vel(rv, k, g0, i, nz, ny + 1, nx, fnm, fnp), dr0 = dhvel(d_rv, k, g0, i, ny + 1, nx);
            double r1 = w_horz_vel(rv, k, g0 + 1, i, nz, ny + 1, nx, fnm, fnp), dr1 = dhvel(d_rv, k, g0 + 1, i, ny + 1, nx);
            double avg = 0.5 * (r0 + r1);
            double vb = (j == 0) ? fmin(avg, 0.0) : fmax(avg, 0.0);
            double dvb = (j == 0 ? (avg < 0.0) : (avg > 0.0)) ? 0.5 * (dr0 + dr1) : 0.0;
            int ja = (j == 0) ? 1 : ny - 1, jb = (j == 0) ? 0 : ny - 2;
            double dq = (double)w[I3(k,ja,i,ny,nx)] - (double)w[I3(k,jb,i,ny,nx)];
            double ddq = d_w ? (d_w[I3(k,ja,i,ny,nx)] - d_w[I3(k,jb,i,ny,nx)]) : 0.0;
            double wi = (double)w[tid], dwi = d_w ? d_w[tid] : 0.0;
            dtb += -dy_inv * (dvb * dq + vb * ddq + dwi * (r1 - r0) + wi * (dr1 - dr0));
        }
    } else {
        double f0, f1;
        double v0 = w_horz_vel(rv, k, j, i, nz, ny + 1, nx, fnm, fnp), dv0 = dhvel(d_rv, k, j, i, ny + 1, nx);
        double v1 = w_horz_vel(rv, k, j + 1, i, nz, ny + 1, nx, fnm, fnp), dv1 = dhvel(d_rv, k, j + 1, i, ny + 1, nx);
        double df0 = cell_jvp(I3(k, 0, i, ny, nx), (size_t)nx, j,     ny, open_y, v0, dv0, f0);
        double df1 = cell_jvp(I3(k, 0, i, ny, nx), (size_t)nx, j + 1, ny, open_y, v1, dv1, f1);
        th += -(f1 - f0) * dy_inv;
        dth += -(df1 - df0) * dy_inv;
    }

    double dfz_term = 0.0;
    size_t col_off = (size_t)j * nx + i, st = (size_t)ny * nx;
    if (k == nz) {
        double rsum = (double)rw[I3(k, j, i, ny, nx)] + (double)rw[I3(k - 1, j, i, ny, nx)];
        double drsum = d_rw ? (d_rw[I3(k, j, i, ny, nx)] + d_rw[I3(k - 1, j, i, ny, nx)]) : 0.0;
        double wsum = (double)w[I3(k, j, i, ny, nx)] + (double)w[I3(k - 1, j, i, ny, nx)];
        double dwsum = d_w ? (d_w[I3(k, j, i, ny, nx)] + d_w[I3(k - 1, j, i, ny, nx)]) : 0.0;
        dfz_term = 2.0 * (double)rdn[k - 1] * 0.25 * (drsum * wsum + rsum * dwsum);
    } else {
        double dfz[2] = { 0.0, 0.0 };
        for (int s = 0; s < 2; ++s) {
            int m = k - 1 + s;
            double velz = 0.5 * ((double)rw[I3(m, j, i, ny, nx)] + (double)rw[I3(m + 1, j, i, ny, nx)]);
            double dvelz = d_rw ? 0.5 * (d_rw[I3(m, j, i, ny, nx)] + d_rw[I3(m + 1, j, i, ny, nx)]) : 0.0;
            double F, dv;
            zface_w_val_dvel(w, col_off, st, m, nz, velz, vorder, F, dv);
            double dF = dv * dvelz;
            if (d_w) {
                int k0 = max(0, m - 2), k1 = min(nz, m + 3);
                for (int kk = k0; kk <= k1; ++kk)
                    dF += zface_w_dq_at(m, kk, nz, velz, vorder) * d_w[col_off + (size_t)kk * st];
            }
            dfz[s] = dF;
        }
        dfz_term = -(dfz[1] - dfz[0]) * (double)rdn[k];
    }

    double m = has_msf ? (double)msf[(size_t)j * nx + i] : 1.0;
    double dm = (has_msf && d_msf) ? d_msf[(size_t)j * nx + i] : 0.0;
    j_t[tid] = (d_t ? d_t[tid] : 0.0) + (dm * th + m * dth + dtb) + dfz_term;
}
"""

_MOD = None

def _get_mod():
    global _MOD
    if _MOD is None:
        from woof.certify.kernel_manifest import record_module
        _MOD = cp.RawModule(code=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _MOD.compile()
        record_module("woof.ad.regional:advection_ad", source=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_MOD)
    return _MOD

def _ptr(arr):
    return arr.data.ptr if arr is not None else 0

def _cot(cotangents_out, idx):
    v = cotangents_out.get(idx)
    if v is None:
        return None
    return cp.ascontiguousarray(v, dtype=cp.float64)


# ---------------------------------------------------------------------------
# 10. flux_div_scalar
# ---------------------------------------------------------------------------
def bwd_flux_div_scalar(meta_launch, pre_args, cotangents_out, grads_in):
    cot_t = _cot(cotangents_out, 4)
    if cot_t is None:
        return
    if 4 in grads_in:
        grads_in[4] += cot_t
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    mod = _get_mod()
    bx = 128
    g_ru = grads_in.get(1)
    g_rv = grads_in.get(2)
    g_rw = grads_in.get(3)
    if g_ru is not None or g_rv is not None or g_rw is not None:
        mod.get_function("flux_div_scalar_bwd_faces_direct")(
            ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1), (bx, 1, 1),
            (
                pre_args[0], pre_args[1], pre_args[2], pre_args[3],
                pre_args[5], pre_args[6], pre_args[7], pre_args[8],
                cot_t,
                np.uint64(_ptr(g_ru)), np.uint64(_ptr(g_rv)), np.uint64(_ptr(g_rw)),
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
            ),
        )
    if 0 in grads_in:
        mod.get_function("flux_div_scalar_bwd_q_direct")(
            ((nx + bx - 1) // bx, ny, nz), (bx, 1, 1),
            (
                pre_args[1], pre_args[2], pre_args[3],
                pre_args[5], pre_args[6], pre_args[7], pre_args[8],
                cot_t,
                grads_in[0],
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
            ),
        )
    if has_msf and 8 in grads_in:
        ncol = ny * nx
        mod.get_function("flux_div_scalar_bwd_msf")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[0], pre_args[1], pre_args[2], cot_t, grads_in[8],
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx), np.int32(open_x), np.int32(open_y),
            ),
        )


def jvp_flux_div_scalar(pre_args, tangents_in):
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    t_keep = {k: cp.ascontiguousarray(v, dtype=cp.float64) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_t = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    bx = 128
    _get_mod().get_function("flux_div_scalar_jvp")(
        ((nx + bx - 1) // bx, ny, nz), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(8))),
            j_t, np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    return {4: j_t}


# ---------------------------------------------------------------------------
# 11. flux_div_u
# ---------------------------------------------------------------------------
def bwd_flux_div_u(meta_launch, pre_args, cotangents_out, grads_in):
    cot_t = _cot(cotangents_out, 4)
    if cot_t is None:
        return
    if 4 in grads_in:
        grads_in[4] += cot_t
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    cot_fx = cp.empty((nz, ny, nx), dtype=cp.float64)
    b_velx = cp.empty((nz, ny, nx), dtype=cp.float64)
    cot_fy = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    b_vely = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    cot_fz = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    b_velz = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    mod = _get_mod()
    bx = 128
    grid_all = ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1)
    mod.get_function("flux_div_u_bwd_p1")(
        grid_all, (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            cot_t, cot_fx, b_velx, cot_fy, b_vely, cot_fz, b_velz,
            np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    if any(k in grads_in for k in (0, 1, 2, 3)):
        mod.get_function("flux_div_u_bwd_p2")(
            grid_all, (bx, 1, 1),
            (
                pre_args[0], pre_args[1], pre_args[2], pre_args[3],
                pre_args[6], pre_args[7], pre_args[8],
                cot_t, cot_fx, b_velx, cot_fy, b_vely, cot_fz, b_velz,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
                np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
                np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
            ),
        )
    if has_msf and 8 in grads_in:
        ncol = ny * (nx + 1)
        mod.get_function("flux_div_u_bwd_msf")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[0], pre_args[1], pre_args[2], cot_t, grads_in[8],
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec),
            ),
        )


def jvp_flux_div_u(pre_args, tangents_in):
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    t_keep = {k: cp.ascontiguousarray(v, dtype=cp.float64) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_t = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    bx = 128
    _get_mod().get_function("flux_div_u_jvp")(
        ((nx + 1 + bx - 1) // bx, ny, nz), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(8))),
            j_t, np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    return {4: j_t}


# ---------------------------------------------------------------------------
# 12. flux_div_v
# ---------------------------------------------------------------------------
def bwd_flux_div_v(meta_launch, pre_args, cotangents_out, grads_in):
    cot_t = _cot(cotangents_out, 4)
    if cot_t is None:
        return
    if 4 in grads_in:
        grads_in[4] += cot_t
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    cot_fy = cp.empty((nz, ny, nx), dtype=cp.float64)
    b_vely = cp.empty((nz, ny, nx), dtype=cp.float64)
    cot_fx = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    b_velx = cp.empty((nz, ny + 1, nx + 1), dtype=cp.float64)
    cot_fz = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    b_velz = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    mod = _get_mod()
    bx = 128
    grid_all = ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1)
    mod.get_function("flux_div_v_bwd_p1")(
        grid_all, (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            cot_t, cot_fy, b_vely, cot_fx, b_velx, cot_fz, b_velz,
            np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    if any(k in grads_in for k in (0, 1, 2, 3)):
        mod.get_function("flux_div_v_bwd_p2")(
            grid_all, (bx, 1, 1),
            (
                pre_args[0], pre_args[1], pre_args[2], pre_args[3],
                pre_args[6], pre_args[7], pre_args[8],
                cot_t, cot_fy, b_vely, cot_fx, b_velx, cot_fz, b_velz,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
                np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
                np.float64(dx_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
            ),
        )
    if has_msf and 8 in grads_in:
        ncol = (ny + 1) * nx
        mod.get_function("flux_div_v_bwd_msf")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[0], pre_args[1], pre_args[2], cot_t, grads_in[8],
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec),
            ),
        )


def jvp_flux_div_v(pre_args, tangents_in):
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    t_keep = {k: cp.ascontiguousarray(v, dtype=cp.float64) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_t = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    bx = 128
    _get_mod().get_function("flux_div_v_jvp")(
        ((nx + bx - 1) // bx, ny + 1, nz), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(8))),
            j_t, np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    return {4: j_t}


# ---------------------------------------------------------------------------
# 13. flux_div_w
# ---------------------------------------------------------------------------
def bwd_flux_div_w(meta_launch, pre_args, cotangents_out, grads_in):
    cot_t = _cot(cotangents_out, 4)
    if cot_t is None:
        return
    if 4 in grads_in:
        grads_in[4] += cot_t
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    cot_fx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    b_velx = cp.empty((nz + 1, ny, nx + 1), dtype=cp.float64)
    cot_fy = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    b_vely = cp.empty((nz + 1, ny + 1, nx), dtype=cp.float64)
    cot_fz = cp.empty((nz, ny, nx), dtype=cp.float64)
    b_velz = cp.empty((nz, ny, nx), dtype=cp.float64)
    mod = _get_mod()
    bx = 128
    grid_all = ((nx + 1 + bx - 1) // bx, ny + 1, nz + 1)
    mod.get_function("flux_div_w_bwd_p1")(
        grid_all, (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            cot_t, cot_fx, b_velx, cot_fy, b_vely, cot_fz, b_velz,
            np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    if any(k in grads_in for k in (0, 1, 2, 3)):
        mod.get_function("flux_div_w_bwd_p2")(
            grid_all, (bx, 1, 1),
            (
                pre_args[1], pre_args[2], pre_args[3], pre_args[6], pre_args[7],
                cot_t, cot_fx, b_velx, cot_fy, b_vely, cot_fz, b_velz,
                np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
                np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx),
                np.int32(open_x), np.int32(open_y), np.int32(spec), np.int32(vorder),
            ),
        )
    if has_msf and 8 in grads_in:
        ncol = ny * nx
        mod.get_function("flux_div_w_bwd_msf")(
            ((ncol + 255) // 256,), (256,),
            (
                pre_args[0], pre_args[1], pre_args[2], pre_args[6], pre_args[7],
                cot_t, grads_in[8],
                np.float64(dx_inv), np.float64(dy_inv),
                np.int32(nz), np.int32(ny), np.int32(nx), np.int32(open_x), np.int32(open_y),
            ),
        )


def jvp_flux_div_w(pre_args, tangents_in):
    dx_inv, dy_inv = float(pre_args[9]), float(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    open_x, open_y, has_msf, spec, vorder = (
        int(pre_args[14]), int(pre_args[15]), int(pre_args[16]), int(pre_args[17]), int(pre_args[18])
    )
    t_keep = {k: cp.ascontiguousarray(v, dtype=cp.float64) for k, v in tangents_in.items()}
    def _t(i):
        return t_keep.get(i)
    j_t = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    bx = 128
    _get_mod().get_function("flux_div_w_jvp")(
        ((nx + bx - 1) // bx, ny, nz + 1), (bx, 1, 1),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[5], pre_args[6], pre_args[7], pre_args[8],
            np.uint64(_ptr(_t(0))), np.uint64(_ptr(_t(1))),
            np.uint64(_ptr(_t(2))), np.uint64(_ptr(_t(3))),
            np.uint64(_ptr(_t(4))), np.uint64(_ptr(_t(8))),
            j_t, np.float64(dx_inv), np.float64(dy_inv),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(open_x), np.int32(open_y), np.int32(has_msf), np.int32(spec), np.int32(vorder),
        ),
    )
    return {4: j_t}
