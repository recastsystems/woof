# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""adjoint & JVP for simple acoustic.cu kernels:
  - zero_sumflux
  - accumulate_sumflux
  - finish_sumflux
  - calc_cq
  - calc_coefs

bitwise deterministic (zero floating-point atomicAdd). All reverse-mode
arithmetic executes in FP64 and accumulates into float64 grads_in buffers.
"""
from __future__ import annotations

import cupy as cp
import numpy as np

_CUDA_SRC = r"""
#define G_CONST 9.81
#define GAMMA_CONST 1.4

static __device__ __forceinline__
double cq_pair_d(const float* __restrict__ qv, const float* __restrict__ qc,
                 const float* __restrict__ qr, const float* __restrict__ qi,
                 const float* __restrict__ qs, const float* __restrict__ qg,
                 const float* __restrict__ qh,
                 size_t a, size_t b, int n_mass)
{
    double qtot = (double)qv[a] + (double)qv[b];
    if (n_mass >= 3) {
        qtot += (double)qc[a] + (double)qc[b] + (double)qr[a] + (double)qr[b];
    }
    if (n_mass >= 6) {
        qtot += (double)qi[a] + (double)qi[b]
              + (double)qs[a] + (double)qs[b]
              + (double)qg[a] + (double)qg[b];
    }
    if (n_mass == 7) {
        qtot += (double)qh[a] + (double)qh[b];
    }
    return 1.0 / (1.0 + 0.5 * qtot);
}

// Gather-transpose backward for calc_cq: 1 thread per mass cell (k, j, i).
// Zero atomicAdd, bitwise deterministic.
extern "C" __global__
void calc_cq_bwd(
    const float* __restrict__ qv, const float* __restrict__ qc,
    const float* __restrict__ qr, const float* __restrict__ qi,
    const float* __restrict__ qs, const float* __restrict__ qg,
    const float* __restrict__ qh,
    const double* __restrict__ cot_cqu,
    const double* __restrict__ cot_cqv,
    const double* __restrict__ cot_cqw,
    double* __restrict__ g_qv, double* __restrict__ g_qc,
    double* __restrict__ g_qr, double* __restrict__ g_qi,
    double* __restrict__ g_qs, double* __restrict__ g_qg,
    double* __restrict__ g_qh,
    int n_mass, int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t ncell = (size_t)nz * ny * nx;
    if (tid >= ncell) return;
    int k = (int)(tid / ((size_t)ny * nx));
    int rem = (int)(tid - (size_t)k * ny * nx);
    int j = rem / nx;
    int i = rem - j * nx;
    int nxf = nx + 1;
    int nyf = ny + 1;

    double g = 0.0;

    // 1. u-faces reading cell (k, j, i):
    //    For f in 0..nx: ia = f % nx, ib = (f - 1 + nx) % nx.
    //    Cell i is ia at f = i (and f = nx when i == 0).
    //    Cell i is ib at f = i + 1 (and f = 0 when i == nx - 1).
    if (cot_cqu != nullptr) {
        // f = i (ia = i, ib = (i - 1 + nx) % nx)
        {
            int f = i;
            int ia = i;
            int ib = (i - 1 + nx) % nx;
            size_t a = ((size_t)k * ny + j) * nx + ia;
            size_t b = ((size_t)k * ny + j) * nx + ib;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t uix = ((size_t)k * ny + j) * nxf + f;
            double coeff = -0.5 * v * v * cot_cqu[uix];
            g += coeff;
            if (ib == i) g += coeff; // nx == 1 edge case
        }
        // f = i + 1 (ia = (i + 1) % nx, ib = i)
        {
            int f = i + 1;
            int ia = f % nx;
            int ib = i;
            size_t a = ((size_t)k * ny + j) * nx + ia;
            size_t b = ((size_t)k * ny + j) * nx + ib;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t uix = ((size_t)k * ny + j) * nxf + f;
            double coeff = -0.5 * v * v * cot_cqu[uix];
            g += coeff;
            if (ia == i) g += coeff; // nx == 1 edge case
        }
        // Periodic duplicate face f = nx reads ia = 0, ib = nx - 1
        if (i == 0 && nx > 1) {
            int f = nx;
            size_t a = ((size_t)k * ny + j) * nx + 0;
            size_t b = ((size_t)k * ny + j) * nx + (nx - 1);
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t uix = ((size_t)k * ny + j) * nxf + f;
            g += -0.5 * v * v * cot_cqu[uix];
        }
        // Face f = 0 reads ia = 0, ib = nx - 1
        if (i == nx - 1 && nx > 1) {
            int f = 0;
            size_t a = ((size_t)k * ny + j) * nx + 0;
            size_t b = ((size_t)k * ny + j) * nx + (nx - 1);
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t uix = ((size_t)k * ny + j) * nxf + f;
            g += -0.5 * v * v * cot_cqu[uix];
        }
    }

    // 2. v-faces reading cell (k, j, i): exact mirror in j
    if (cot_cqv != nullptr) {
        // f = j (ja = j, jb = (j - 1 + ny) % ny)
        {
            int f = j;
            int ja = j;
            int jb = (j - 1 + ny) % ny;
            size_t a = ((size_t)k * ny + ja) * nx + i;
            size_t b = ((size_t)k * ny + jb) * nx + i;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t vix = ((size_t)k * nyf + f) * nx + i;
            double coeff = -0.5 * v * v * cot_cqv[vix];
            g += coeff;
            if (jb == j) g += coeff;
        }
        // f = j + 1 (ja = (j + 1) % ny, jb = j)
        {
            int f = j + 1;
            int ja = f % ny;
            int jb = j;
            size_t a = ((size_t)k * ny + ja) * nx + i;
            size_t b = ((size_t)k * ny + jb) * nx + i;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t vix = ((size_t)k * nyf + f) * nx + i;
            double coeff = -0.5 * v * v * cot_cqv[vix];
            g += coeff;
            if (ja == j) g += coeff;
        }
        if (j == 0 && ny > 1) {
            int f = ny;
            size_t a = ((size_t)k * ny + 0) * nx + i;
            size_t b = ((size_t)k * ny + (ny - 1)) * nx + i;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t vix = ((size_t)k * nyf + f) * nx + i;
            g += -0.5 * v * v * cot_cqv[vix];
        }
        if (j == ny - 1 && ny > 1) {
            int f = 0;
            size_t a = ((size_t)k * ny + 0) * nx + i;
            size_t b = ((size_t)k * ny + (ny - 1)) * nx + i;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            size_t vix = ((size_t)k * nyf + f) * nx + i;
            g += -0.5 * v * v * cot_cqv[vix];
        }
    }

    // 3. w-faces reading cell (k, j, i): kf in 1..nz-1 reads (kf, j, i) and (kf-1, j, i)
    if (cot_cqw != nullptr) {
        size_t st = (size_t)ny * nx;
        size_t col = (size_t)j * nx + i;
        if (k >= 1 && k <= nz - 1) {
            size_t a = (size_t)k * st + col;
            size_t b = (size_t)(k - 1) * st + col;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            g += -0.5 * v * v * cot_cqw[a];
        }
        if (k + 1 >= 1 && k + 1 <= nz - 1) {
            size_t a = (size_t)(k + 1) * st + col;
            size_t b = (size_t)k * st + col;
            double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
            g += -0.5 * v * v * cot_cqw[a];
        }
    }

    if (g_qv) g_qv[tid] += g;
    if (n_mass >= 3) {
        if (g_qc) g_qc[tid] += g;
        if (g_qr) g_qr[tid] += g;
    }
    if (n_mass >= 6) {
        if (g_qi) g_qi[tid] += g;
        if (g_qs) g_qs[tid] += g;
        if (g_qg) g_qg[tid] += g;
    }
    if (n_mass == 7) {
        if (g_qh) g_qh[tid] += g;
    }
}

// Exact FP64 JVP for calc_cq (for Gate 2 verification)
extern "C" __global__
void calc_cq_jvp(
    const float* __restrict__ qv, const float* __restrict__ qc,
    const float* __restrict__ qr, const float* __restrict__ qi,
    const float* __restrict__ qs, const float* __restrict__ qg,
    const float* __restrict__ qh,
    const double* __restrict__ d_qv, const double* __restrict__ d_qc,
    const double* __restrict__ d_qr, const double* __restrict__ d_qi,
    const double* __restrict__ d_qs, const double* __restrict__ d_qg,
    const double* __restrict__ d_qh,
    double* __restrict__ j_cqu, double* __restrict__ j_cqv,
    double* __restrict__ j_cqw,
    int n_mass, int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int nxf = nx + 1, nyf = ny + 1;
    size_t nu = (size_t)nz * ny * nxf;
    size_t nv = (size_t)nz * nyf * nx;
    size_t nw = (size_t)(nz + 1) * ny * nx;
    auto pair_d = [&](size_t a, size_t b) -> double {
        double dq = (d_qv ? d_qv[a] + d_qv[b] : 0.0);
        if (n_mass >= 3) {
            dq += (d_qc ? d_qc[a] + d_qc[b] : 0.0)
                + (d_qr ? d_qr[a] + d_qr[b] : 0.0);
        }
        if (n_mass >= 6) {
            dq += (d_qi ? d_qi[a] + d_qi[b] : 0.0)
                + (d_qs ? d_qs[a] + d_qs[b] : 0.0)
                + (d_qg ? d_qg[a] + d_qg[b] : 0.0);
        }
        if (n_mass == 7) {
            dq += (d_qh ? d_qh[a] + d_qh[b] : 0.0);
        }
        double v = cq_pair_d(qv, qc, qr, qi, qs, qg, qh, a, b, n_mass);
        return -0.5 * v * v * dq;
    };
    if (tid < nu) {
        int k = (int)(tid / ((size_t)ny * nxf));
        int rem = (int)(tid - (size_t)k * ny * nxf);
        int j = rem / nxf, i = rem - j * nxf;
        int ia = i % nx, ib = (i - 1 + nx) % nx;
        j_cqu[tid] = pair_d(((size_t)k * ny + j) * nx + ia, ((size_t)k * ny + j) * nx + ib);
    }
    if (tid < nv) {
        int k = (int)(tid / ((size_t)nyf * nx));
        int rem = (int)(tid - (size_t)k * nyf * nx);
        int j = rem / nx, i = rem - j * nx;
        int ja = j % ny, jb = (j - 1 + ny) % ny;
        j_cqv[tid] = pair_d(((size_t)k * ny + ja) * nx + i, ((size_t)k * ny + jb) * nx + i);
    }
    if (tid < nw) {
        int k = (int)(tid / ((size_t)ny * nx));
        int rem = (int)(tid - (size_t)k * ny * nx);
        if (k == 0 || k == nz) {
            j_cqw[tid] = 0.0;
        } else {
            size_t a = (size_t)k * ny * nx + rem;
            size_t b = (size_t)(k - 1) * ny * nx + rem;
            j_cqw[tid] = pair_d(a, b);
        }
    }
}

// ============================================================================
// calc_coefs_bwd: column-parallel, exact FP64 reverse sweep, 0 atomicAdd!
// ============================================================================
#define CC_MAX_LEV 257

extern "C" __global__
void calc_coefs_bwd(
    const float* __restrict__ p, const float* __restrict__ alt,
    const float* __restrict__ mup,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    double dtau, double epssm, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ cot_c2a,
    const double* __restrict__ cot_a,
    const double* __restrict__ cot_alpha,
    const double* __restrict__ cot_gam,
    double* __restrict__ g_p,
    double* __restrict__ g_alt,
    double* __restrict__ g_mup,
    double* __restrict__ g_mub2d,
    double* __restrict__ g_cqw,
    double* __restrict__ g_a_in,
    double* __restrict__ g_alpha_in)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > CC_MAX_LEV) return;
    size_t st = (size_t)ny * nx;

    // Untouched k = 0 elements of a and alpha pass through directly!
    if (g_a_in && cot_a) g_a_in[c] += cot_a[c];
    if (g_alpha_in && cot_alpha) g_alpha_in[c] += cot_alpha[c];

    double mut = (double)mub2d[c] + (double)mup[c];
    double cof = 0.5 * dtau * G_CONST * (1.0 + epssm);
    cof *= cof;

    // Forward recompute in FP64
    double c2a_l[CC_MAX_LEV];
    double a_l[CC_MAX_LEV];
    double cc_l[CC_MAX_LEV];
    double alpha_l[CC_MAX_LEV];
    double gam_l[CC_MAX_LEV];

    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * st + c;
        c2a_l[k] = GAMMA_CONST * (double)p[idx] / (double)alt[idx];
    }

    gam_l[0] = 0.0;
    a_l[1] = 0.0;
    for (int k = 2; k < nz; ++k) {
        double chm = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double cfm = (double)c1f[k - 1] * mut + (double)c2f[k - 1];
        double cq = moist_cq ? (double)cqw[(size_t)k * st + c] : 1.0;
        a_l[k] = -cq * cof * (double)rdn[k] * (double)rdnw[k - 1]
                 * c2a_l[k - 1] / (chm * cfm);
    }
    if (top_lid) {
        a_l[nz] = 0.0;
    } else {
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz - 1] * mut + (double)c2f[nz - 1];
        a_l[nz] = -2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1]
                  * c2a_l[nz - 1] / (chm * cfm);
    }
    for (int k = 1; k < nz; ++k) {
        double chm_k  = (double)c1h[k] * mut + (double)c2h[k];
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double cfm_k  = (double)c1f[k] * mut + (double)c2f[k];
        double cfm_kp = (double)c1f[k + 1] * mut + (double)c2f[k + 1];
        double cq = moist_cq ? (double)cqw[(size_t)k * st + c] : 1.0;
        double b = 1.0 + cq * cof * (double)rdn[k]
                   * ((double)rdnw[k] * c2a_l[k] / (chm_k * cfm_k)
                      + (double)rdnw[k - 1] * c2a_l[k - 1] / (chm_km * cfm_k));
        double cc = -cq * cof * (double)rdn[k] * (double)rdnw[k]
                    * c2a_l[k] / (chm_k * cfm_kp);
        cc_l[k] = cc;
        double al = 1.0 / (b - a_l[k] * gam_l[k - 1]);
        alpha_l[k] = al;
        gam_l[k] = cc * al;
    }
    {
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz] * mut + (double)c2f[nz];
        double b_top = 1.0 + 2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1]
                             * c2a_l[nz - 1] / (chm * cfm);
        alpha_l[nz] = 1.0 / (b_top - a_l[nz] * gam_l[nz - 1]);
        gam_l[nz] = 0.0;
    }

    // Reverse sweep in FP64
    double bc2a[CC_MAX_LEV];
    double ba[CC_MAX_LEV];
    double bal[CC_MAX_LEV];
    double bgam[CC_MAX_LEV];

    for (int k = 0; k < nz; ++k) {
        bc2a[k] = cot_c2a ? cot_c2a[(size_t)k * st + c] : 0.0;
    }
    for (int k = 0; k <= nz; ++k) {
        size_t idx = (size_t)k * st + c;
        ba[k] = (k >= 1 && cot_a) ? cot_a[idx] : 0.0;
        bal[k] = (k >= 1 && cot_alpha) ? cot_alpha[idx] : 0.0;
        bgam[k] = cot_gam ? cot_gam[idx] : 0.0;
    }

    double bmut = 0.0;

    // 1. Reverse top row k = nz
    {
        double d_denom = -alpha_l[nz] * alpha_l[nz] * bal[nz];
        double bb_top = d_denom;
        ba[nz] += -gam_l[nz - 1] * d_denom;
        bgam[nz - 1] += -a_l[nz] * d_denom;

        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz] * mut + (double)c2f[nz];
        double denom = chm * cfm;
        double coef = 2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        bc2a[nz - 1] += bb_top * coef / denom;
        double d_denom_dmut = (double)c1h[nz - 1] * cfm + chm * (double)c1f[nz];
        bmut += bb_top * (-(coef * c2a_l[nz - 1]) * d_denom_dmut / (denom * denom));
    }

    // 2. Reverse loop k = nz - 1 down to 1
    for (int k = nz - 1; k >= 1; --k) {
        double bcc = alpha_l[k] * bgam[k];
        bal[k] += cc_l[k] * bgam[k];

        double d_denom = -alpha_l[k] * alpha_l[k] * bal[k];
        double bb = d_denom;
        ba[k] += -gam_l[k - 1] * d_denom;
        bgam[k - 1] += -a_l[k] * d_denom;

        double chm_k  = (double)c1h[k] * mut + (double)c2h[k];
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double cfm_k  = (double)c1f[k] * mut + (double)c2f[k];
        double cfm_kp = (double)c1f[k + 1] * mut + (double)c2f[k + 1];
        double cq = moist_cq ? (double)cqw[(size_t)k * st + c] : 1.0;

        double d1 = chm_k * cfm_k;
        double d2 = chm_km * cfm_k;
        double d3 = chm_k * cfm_kp;
        double t1 = (double)rdnw[k] * c2a_l[k] / d1;
        double t2 = (double)rdnw[k - 1] * c2a_l[k - 1] / d2;
        double t3 = (double)rdnw[k] * c2a_l[k] / d3;

        double crdn = cof * (double)rdn[k];
        // From b = 1 + cq * crdn * (t1 + t2)
        double b_t1 = bb * cq * crdn;
        double b_t2 = bb * cq * crdn;
        // From cc = -cq * crdn * t3
        double b_t3 = bcc * (-cq * crdn);

        if (moist_cq && g_cqw) {
            double bcq = bb * crdn * (t1 + t2) + bcc * (-crdn * t3);
            g_cqw[(size_t)k * st + c] += bcq;
        }

        bc2a[k] += b_t1 * (double)rdnw[k] / d1 + b_t3 * (double)rdnw[k] / d3;
        bc2a[k - 1] += b_t2 * (double)rdnw[k - 1] / d2;

        double dd1 = (double)c1h[k] * cfm_k + chm_k * (double)c1f[k];
        double dd2 = (double)c1h[k - 1] * cfm_k + chm_km * (double)c1f[k];
        double dd3 = (double)c1h[k] * cfm_kp + chm_k * (double)c1f[k + 1];
        bmut += b_t1 * (-t1 * dd1 / d1)
              + b_t2 * (-t2 * dd2 / d2)
              + b_t3 * (-t3 * dd3 / d3);
    }

    // 3. Reverse a[nz]
    if (!top_lid) {
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz - 1] * mut + (double)c2f[nz - 1];
        double denom = chm * cfm;
        double coef = -2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        bc2a[nz - 1] += ba[nz] * coef / denom;
        double dd = (double)c1h[nz - 1] * cfm + chm * (double)c1f[nz - 1];
        bmut += ba[nz] * (-a_l[nz] * dd / denom);
    }

    // 4. Reverse a[2..nz-1]
    for (int k = 2; k < nz; ++k) {
        double chm = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double cfm = (double)c1f[k - 1] * mut + (double)c2f[k - 1];
        double denom = chm * cfm;
        double cq = moist_cq ? (double)cqw[(size_t)k * st + c] : 1.0;
        double coef = -cof * (double)rdn[k] * (double)rdnw[k - 1];
        bc2a[k - 1] += ba[k] * cq * coef / denom;
        if (moist_cq && g_cqw) {
            g_cqw[(size_t)k * st + c] += ba[k] * coef * c2a_l[k - 1] / denom;
        }
        double dd = (double)c1h[k - 1] * cfm + chm * (double)c1f[k - 1];
        bmut += ba[k] * (-a_l[k] * dd / denom);
    }

    // 5. Reverse c2a[0..nz-1] = GAMMA * p / alt
    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * st + c;
        double inv_alt = 1.0 / (double)alt[idx];
        if (g_p) g_p[idx] += bc2a[k] * GAMMA_CONST * inv_alt;
        if (g_alt) g_alt[idx] += bc2a[k] * (-c2a_l[k] * inv_alt);
    }

    if (g_mup) g_mup[c] += bmut;
    if (g_mub2d) g_mub2d[c] += bmut;
}

// Exact FP64 JVP for calc_coefs (Gate 2 verification)
extern "C" __global__
void calc_coefs_jvp(
    const float* __restrict__ p, const float* __restrict__ alt,
    const float* __restrict__ mup,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ mub2d,
    const float* __restrict__ cqw, int moist_cq,
    double dtau, double epssm, int top_lid,
    int nz, int ny, int nx,
    const double* __restrict__ d_p,
    const double* __restrict__ d_alt,
    const double* __restrict__ d_mup,
    const double* __restrict__ d_mub2d,
    const double* __restrict__ d_cqw,
    const double* __restrict__ d_a_in,
    const double* __restrict__ d_alpha_in,
    double* __restrict__ j_c2a,
    double* __restrict__ j_a,
    double* __restrict__ j_alpha,
    double* __restrict__ j_gam)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx || nz + 1 > CC_MAX_LEV) return;
    size_t st = (size_t)ny * nx;

    j_a[c] = d_a_in ? d_a_in[c] : 0.0;
    j_alpha[c] = d_alpha_in ? d_alpha_in[c] : 0.0;

    double mut = (double)mub2d[c] + (double)mup[c];
    double dmut = (d_mub2d ? d_mub2d[c] : 0.0) + (d_mup ? d_mup[c] : 0.0);
    double cof = 0.5 * dtau * G_CONST * (1.0 + epssm);
    cof *= cof;

    double c2a_l[CC_MAX_LEV], dc2a[CC_MAX_LEV];
    double a_l[CC_MAX_LEV], da[CC_MAX_LEV];
    double gam_l[CC_MAX_LEV], dgam[CC_MAX_LEV];

    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * st + c;
        double pv = (double)p[idx], av = (double)alt[idx];
        double dpv = d_p ? d_p[idx] : 0.0;
        double dav = d_alt ? d_alt[idx] : 0.0;
        c2a_l[k] = GAMMA_CONST * pv / av;
        dc2a[k] = GAMMA_CONST * (dpv * av - pv * dav) / (av * av);
        j_c2a[idx] = dc2a[k];
    }

    gam_l[0] = 0.0; dgam[0] = 0.0; j_gam[c] = 0.0;
    a_l[1] = 0.0; da[1] = 0.0; j_a[st + c] = 0.0;
    for (int k = 2; k < nz; ++k) {
        size_t idx = (size_t)k * st + c;
        double chm = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double dchm = (double)c1h[k - 1] * dmut;
        double cfm = (double)c1f[k - 1] * mut + (double)c2f[k - 1];
        double dcfm = (double)c1f[k - 1] * dmut;
        double denom = chm * cfm;
        double ddenom = dchm * cfm + chm * dcfm;
        double cq = moist_cq ? (double)cqw[idx] : 1.0;
        double dcq = (moist_cq && d_cqw) ? d_cqw[idx] : 0.0;
        double coef = -cof * (double)rdn[k] * (double)rdnw[k - 1];
        double num = coef * cq * c2a_l[k - 1];
        double dnum = coef * (dcq * c2a_l[k - 1] + cq * dc2a[k - 1]);
        a_l[k] = num / denom;
        da[k] = (dnum * denom - num * ddenom) / (denom * denom);
        j_a[idx] = da[k];
    }
    if (top_lid) {
        a_l[nz] = 0.0; da[nz] = 0.0;
    } else {
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz - 1] * mut + (double)c2f[nz - 1];
        double denom = chm * cfm;
        double ddenom = ((double)c1h[nz - 1] * cfm + chm * (double)c1f[nz - 1]) * dmut;
        double coef = -2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        double num = coef * c2a_l[nz - 1];
        double dnum = coef * dc2a[nz - 1];
        a_l[nz] = num / denom;
        da[nz] = (dnum * denom - num * ddenom) / (denom * denom);
    }
    j_a[(size_t)nz * st + c] = da[nz];

    for (int k = 1; k < nz; ++k) {
        size_t idx = (size_t)k * st + c;
        double chm_k  = (double)c1h[k] * mut + (double)c2h[k];
        double chm_km = (double)c1h[k - 1] * mut + (double)c2h[k - 1];
        double cfm_k  = (double)c1f[k] * mut + (double)c2f[k];
        double cfm_kp = (double)c1f[k + 1] * mut + (double)c2f[k + 1];
        double d1 = chm_k * cfm_k, dd1 = ((double)c1h[k] * cfm_k + chm_k * (double)c1f[k]) * dmut;
        double d2 = chm_km * cfm_k, dd2 = ((double)c1h[k - 1] * cfm_k + chm_km * (double)c1f[k]) * dmut;
        double d3 = chm_k * cfm_kp, dd3 = ((double)c1h[k] * cfm_kp + chm_k * (double)c1f[k + 1]) * dmut;
        double t1 = (double)rdnw[k] * c2a_l[k] / d1;
        double dt1 = ((double)rdnw[k] * dc2a[k] * d1 - (double)rdnw[k] * c2a_l[k] * dd1) / (d1 * d1);
        double t2 = (double)rdnw[k - 1] * c2a_l[k - 1] / d2;
        double dt2 = ((double)rdnw[k - 1] * dc2a[k - 1] * d2 - (double)rdnw[k - 1] * c2a_l[k - 1] * dd2) / (d2 * d2);
        double t3 = (double)rdnw[k] * c2a_l[k] / d3;
        double dt3 = ((double)rdnw[k] * dc2a[k] * d3 - (double)rdnw[k] * c2a_l[k] * dd3) / (d3 * d3);
        double cq = moist_cq ? (double)cqw[idx] : 1.0;
        double dcq = (moist_cq && d_cqw) ? d_cqw[idx] : 0.0;
        double crdn = cof * (double)rdn[k];
        double b = 1.0 + cq * crdn * (t1 + t2);
        double db = crdn * (dcq * (t1 + t2) + cq * (dt1 + dt2));
        double cc = -cq * crdn * t3;
        double dcc = -crdn * (dcq * t3 + cq * dt3);
        double den = b - a_l[k] * gam_l[k - 1];
        double dden = db - da[k] * gam_l[k - 1] - a_l[k] * dgam[k - 1];
        double al = 1.0 / den;
        double dal = -dden / (den * den);
        gam_l[k] = cc * al;
        dgam[k] = dcc * al + cc * dal;
        j_alpha[idx] = dal;
        j_gam[idx] = dgam[k];
    }
    {
        double chm = (double)c1h[nz - 1] * mut + (double)c2h[nz - 1];
        double cfm = (double)c1f[nz] * mut + (double)c2f[nz];
        double d = chm * cfm;
        double dd = ((double)c1h[nz - 1] * cfm + chm * (double)c1f[nz]) * dmut;
        double coef = 2.0 * cof * (double)rdnw[nz - 1] * (double)rdnw[nz - 1];
        double b_top = 1.0 + coef * c2a_l[nz - 1] / d;
        double db_top = coef * (dc2a[nz - 1] * d - c2a_l[nz - 1] * dd) / (d * d);
        double den = b_top - a_l[nz] * gam_l[nz - 1];
        double dden = db_top - da[nz] * gam_l[nz - 1] - a_l[nz] * dgam[nz - 1];
        j_alpha[(size_t)nz * st + c] = -dden / (den * den);
        j_gam[(size_t)nz * st + c] = 0.0;
    }
}
"""

_MOD = None

def _get_mod():
    global _MOD
    if _MOD is None:
        from woof.certify.kernel_manifest import record_module
        _MOD = cp.RawModule(code=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _MOD.compile()
        record_module("woof.ad.regional:acoustic_simple_ad", source=_CUDA_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_MOD)
    return _MOD

def _ptr(arr):
    return arr.data.ptr if arr is not None else 0

def _cot(cotangents_out, idx):
    v = cotangents_out.get(idx)
    if v is None:
        return None
    return cp.ascontiguousarray(v, dtype=cp.float64)


# ---------------------------------------------------------------------------
# 1. zero_sumflux
# ---------------------------------------------------------------------------
def bwd_zero_sumflux(meta_launch, pre_args, cotangents_out, grads_in):
    nu, nv, nw = int(pre_args[3]), int(pre_args[4]), int(pre_args[5])
    for idx, n in ((0, nu), (1, nv), (2, nw)):
        if idx in grads_in and idx in cotangents_out:
            c = _cot(cotangents_out, idx).ravel()
            if n < c.size:
                grads_in[idx].ravel()[n:] += c[n:]
            # Elements < n are overwritten with 0.0f -> 0 gradient w.r.t. pre_args[idx]


def jvp_zero_sumflux(pre_args, tangents_in):
    nu, nv, nw = int(pre_args[3]), int(pre_args[4]), int(pre_args[5])
    out = {}
    for idx, n in ((0, nu), (1, nv), (2, nw)):
        j = cp.zeros(pre_args[idx].shape, dtype=cp.float64)
        if idx in tangents_in and n < j.size:
            j.ravel()[n:] = cp.asarray(tangents_in[idx], dtype=cp.float64).ravel()[n:]
        out[idx] = j
    return out


# ---------------------------------------------------------------------------
# 2. accumulate_sumflux
# ---------------------------------------------------------------------------
def bwd_accumulate_sumflux(meta_launch, pre_args, cotangents_out, grads_in):
    nu, nv, nw = int(pre_args[6]), int(pre_args[7]), int(pre_args[8])
    for out_i, add_i, n in ((0, 3, nu), (1, 4, nv), (2, 5, nw)):
        c = _cot(cotangents_out, out_i)
        if c is None:
            continue
        if out_i in grads_in:
            grads_in[out_i] += c
        if add_i in grads_in:
            grads_in[add_i].ravel()[:n] += c.ravel()[:n]


def jvp_accumulate_sumflux(pre_args, tangents_in):
    nu, nv, nw = int(pre_args[6]), int(pre_args[7]), int(pre_args[8])
    out = {}
    for out_i, add_i, n in ((0, 3, nu), (1, 4, nv), (2, 5, nw)):
        j = cp.zeros(pre_args[out_i].shape, dtype=cp.float64)
        if out_i in tangents_in:
            j += cp.asarray(tangents_in[out_i], dtype=cp.float64)
        if add_i in tangents_in:
            j.ravel()[:n] += cp.asarray(tangents_in[add_i], dtype=cp.float64).ravel()[:n]
        out[out_i] = j
    return out


# ---------------------------------------------------------------------------
# 3. finish_sumflux
# ---------------------------------------------------------------------------
def bwd_finish_sumflux(meta_launch, pre_args, cotangents_out, grads_in):
    inv_nsub = 1.0 / float(pre_args[6])
    nu, nv, nw = int(pre_args[7]), int(pre_args[8]), int(pre_args[9])
    for out_i, add_i, n in ((0, 3, nu), (1, 4, nv), (2, 5, nw)):
        c = _cot(cotangents_out, out_i)
        if c is None:
            continue
        cf = c.ravel()
        if out_i in grads_in:
            g = grads_in[out_i].ravel()
            g[:n] += cf[:n] * inv_nsub
            if n < cf.size:
                g[n:] += cf[n:]
        if add_i in grads_in:
            grads_in[add_i].ravel()[:n] += cf[:n]


def jvp_finish_sumflux(pre_args, tangents_in):
    inv_nsub = 1.0 / float(pre_args[6])
    nu, nv, nw = int(pre_args[7]), int(pre_args[8]), int(pre_args[9])
    out = {}
    for out_i, add_i, n in ((0, 3, nu), (1, 4, nv), (2, 5, nw)):
        j = cp.zeros(pre_args[out_i].shape, dtype=cp.float64)
        jf = j.ravel()
        if out_i in tangents_in:
            t = cp.asarray(tangents_in[out_i], dtype=cp.float64).ravel()
            jf[:n] += t[:n] * inv_nsub
            if n < jf.size:
                jf[n:] += t[n:]
        if add_i in tangents_in:
            jf[:n] += cp.asarray(tangents_in[add_i], dtype=cp.float64).ravel()[:n]
        out[out_i] = j
    return out


# ---------------------------------------------------------------------------
# 4. calc_cq
# ---------------------------------------------------------------------------
def bwd_calc_cq(meta_launch, pre_args, cotangents_out, grads_in):
    n_mass = int(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    cot_u = _cot(cotangents_out, 7)
    cot_v = _cot(cotangents_out, 8)
    cot_w = _cot(cotangents_out, 9)
    if cot_u is None and cot_v is None and cot_w is None:
        return
    ncell = nz * ny * nx
    block = 256
    grid = (ncell + block - 1) // block
    fn = _get_mod().get_function("calc_cq_bwd")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6],
            np.uint64(_ptr(cot_u)), np.uint64(_ptr(cot_v)), np.uint64(_ptr(cot_w)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(3))),
            np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(5))),
            np.uint64(_ptr(grads_in.get(6))),
            np.int32(n_mass), np.int32(nz), np.int32(ny), np.int32(nx),
        ),
    )


def jvp_calc_cq(pre_args, tangents_in):
    n_mass = int(pre_args[10])
    nz, ny, nx = int(pre_args[11]), int(pre_args[12]), int(pre_args[13])
    j_u = cp.zeros(pre_args[7].shape, dtype=cp.float64)
    j_v = cp.zeros(pre_args[8].shape, dtype=cp.float64)
    j_w = cp.zeros(pre_args[9].shape, dtype=cp.float64)
    d = [cp.ascontiguousarray(tangents_in[i], dtype=cp.float64) if i in tangents_in else None for i in range(7)]
    nmax = max(j_u.size, j_v.size, j_w.size)
    block = 256
    grid = (nmax + block - 1) // block
    fn = _get_mod().get_function("calc_cq_jvp")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2], pre_args[3],
            pre_args[4], pre_args[5], pre_args[6],
            *(np.uint64(_ptr(x)) for x in d),
            j_u, j_v, j_w,
            np.int32(n_mass), np.int32(nz), np.int32(ny), np.int32(nx),
        ),
    )
    return {7: j_u, 8: j_v, 9: j_w}


# ---------------------------------------------------------------------------
# 5. calc_coefs
# ---------------------------------------------------------------------------
def bwd_calc_coefs(meta_launch, pre_args, cotangents_out, grads_in):
    moist_cq = int(pre_args[15])
    dtau = float(pre_args[16])
    epssm = float(pre_args[17])
    top_lid = int(pre_args[18])
    nz, ny, nx = int(pre_args[19]), int(pre_args[20]), int(pre_args[21])
    cot_c2a = _cot(cotangents_out, 3)
    cot_a = _cot(cotangents_out, 4)
    cot_alpha = _cot(cotangents_out, 5)
    cot_gam = _cot(cotangents_out, 6)
    if cot_c2a is None and cot_a is None and cot_alpha is None and cot_gam is None:
        return
    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    fn = _get_mod().get_function("calc_coefs_bwd")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2],
            pre_args[7], pre_args[8], pre_args[9], pre_args[10],
            pre_args[11], pre_args[12], pre_args[13], pre_args[14],
            np.int32(moist_cq), np.float64(dtau), np.float64(epssm), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(cot_c2a)), np.uint64(_ptr(cot_a)),
            np.uint64(_ptr(cot_alpha)), np.uint64(_ptr(cot_gam)),
            np.uint64(_ptr(grads_in.get(0))), np.uint64(_ptr(grads_in.get(1))),
            np.uint64(_ptr(grads_in.get(2))), np.uint64(_ptr(grads_in.get(13))),
            np.uint64(_ptr(grads_in.get(14))),
            np.uint64(_ptr(grads_in.get(4))), np.uint64(_ptr(grads_in.get(5))),
        ),
    )


def jvp_calc_coefs(pre_args, tangents_in):
    moist_cq = int(pre_args[15])
    dtau = float(pre_args[16])
    epssm = float(pre_args[17])
    top_lid = int(pre_args[18])
    nz, ny, nx = int(pre_args[19]), int(pre_args[20]), int(pre_args[21])
    j_c2a = cp.zeros(pre_args[3].shape, dtype=cp.float64)
    j_a = cp.zeros(pre_args[4].shape, dtype=cp.float64)
    j_alpha = cp.zeros(pre_args[5].shape, dtype=cp.float64)
    j_gam = cp.zeros(pre_args[6].shape, dtype=cp.float64)
    def _t(idx):
        return cp.ascontiguousarray(tangents_in[idx], dtype=cp.float64) if idx in tangents_in else None
    d_p, d_alt, d_mup = _t(0), _t(1), _t(2)
    d_mub2d, d_cqw = _t(13), _t(14)
    d_a, d_al = _t(4), _t(5)
    ncol = ny * nx
    block = 256
    grid = (ncol + block - 1) // block
    fn = _get_mod().get_function("calc_coefs_jvp")
    fn(
        (grid,), (block,),
        (
            pre_args[0], pre_args[1], pre_args[2],
            pre_args[7], pre_args[8], pre_args[9], pre_args[10],
            pre_args[11], pre_args[12], pre_args[13], pre_args[14],
            np.int32(moist_cq), np.float64(dtau), np.float64(epssm), np.int32(top_lid),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.uint64(_ptr(d_p)), np.uint64(_ptr(d_alt)), np.uint64(_ptr(d_mup)),
            np.uint64(_ptr(d_mub2d)), np.uint64(_ptr(d_cqw)),
            np.uint64(_ptr(d_a)), np.uint64(_ptr(d_al)),
            j_c2a, j_a, j_alpha, j_gam,
        ),
    )
    return {3: j_c2a, 4: j_a, 5: j_alpha, 6: j_gam}
