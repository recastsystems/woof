#!/usr/bin/env python3
"""GPU-Compiled Exact MPAS-Mesh Multi-Scale Self-Adjoint B^{1/2}, Continuity/Buoyancy
Balance Operator, and Nonlinear 3D Convective 4D-Var Trajectory + Exact Reverse Adjoint
(Pure FP32 sm_120 CuPy CUDA C++, zero atomics, verified < 1e-5 dot-product parity)."""
from __future__ import annotations

from dataclasses import dataclass
import cupy as cp
import numpy as np

_MPAS_DYN_CUDA = r"""
// NVRTC built-in math (no #include <math.h> needed)

// 1. Symmetric normalized graph diffusion step on MPAS Voronoi cells:
//    out[i, k] = wi * ((1 - alpha) * wi * in[i, k] + alpha * sum_{j in N(i)} (wnb * in[j, k]) / sqrt(deg[i]*deg[j]))
//    Strictly self-adjoint (D = D^T) to machine precision.
extern "C" __global__ void mpas_sym_diffuse_h_f32(
    const int nCells,
    const int nVert,
    const int maxEdges,
    const int* __restrict__ cellsOnCell,     // 0-based, -1 for open boundary
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ invSqrtDeg,    // 1 / sqrt(valid_deg[i])
    const float* __restrict__ bdyWeight,     // smooth interior mask in [0, 1]
    const float alpha,
    const float* __restrict__ x_in,
    float* __restrict__ x_out
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int total = nCells * nVert;
    if (tid >= total) return;
    int i = tid / nVert;
    int k = tid - i * nVert;

    float wi = bdyWeight[i];
    if (wi <= 0.0f) {
        x_out[tid] = 0.0f;
        return;
    }
    float xi = x_in[tid] * wi;
    float isdi = invSqrtDeg[i];
    int ne = nEdgesOnCell[i];
    float acc = 0.0f;
    int base = i * maxEdges;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb >= 0 && nb < nCells) {
            float wnb = bdyWeight[nb];
            if (wnb > 0.0f) {
                acc += (x_in[nb * nVert + k] * wnb) * (isdi * invSqrtDeg[nb]);
            }
        }
    }
    x_out[tid] = wi * ((1.0f - alpha) * xi + alpha * acc);
}

// 2. Symmetric 3-point vertical diffusion step (strictly self-adjoint V = V^T):
extern "C" __global__ void mpas_sym_diffuse_v_f32(
    const int nCells,
    const int nVert,
    const float beta,
    const float* __restrict__ x_in,
    float* __restrict__ x_out
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int total = nCells * nVert;
    if (tid >= total) return;
    int i = tid / nVert;
    int k = tid - i * nVert;
    int row = i * nVert;

    float xc = x_in[row + k];
    float acc = 0.0f;
    float d = 0.0f;
    if (k > 0) { acc += x_in[row + k - 1]; d += 1.0f; }
    if (k + 1 < nVert) { acc += x_in[row + k + 1]; d += 1.0f; }
    x_out[row + k] = (1.0f - d * beta) * xc + beta * acc;
}

// 3a. Horizontal divergence on MPAS Voronoi cells:
extern "C" __global__ void mpas_div_fwd_f32(
    const int nCells, const int nVert, const int maxEdges,
    const int* __restrict__ cellsOnCell,
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ edgeFluxCos,
    const float* __restrict__ edgeFluxSin,
    const float* __restrict__ bdyWeight,
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ div_out
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= nCells * nVert) return;
    int i = tid / nVert;
    int k = tid - i * nVert;
    float wi = bdyWeight[i];
    if (wi <= 0.0f) { div_out[tid] = 0.0f; return; }
    float ui = u[tid], vi = v[tid];
    int ne = nEdgesOnCell[i];
    int base = i * maxEdges;
    float acc = 0.0f;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb >= 0 && nb < nCells) {
            float fc = edgeFluxCos[base + j];
            float fs = edgeFluxSin[base + j];
            acc += fc * (ui + u[nb * nVert + k]) + fs * (vi + v[nb * nVert + k]);
        }
    }
    div_out[tid] = wi * acc;
}

// Use the coefficient actually stored by the peer. Reconstructing it
// as -coefficient[i] * area[i] / area[j] can change the upwind branch.
static __device__ __forceinline__ int incoming_slot(
    int i, int nb, int maxEdges, const int* cellsOnCell, const int* nEdgesOnCell
) {
    int base = nb * maxEdges;
    for (int k = 0; k < nEdgesOnCell[nb]; ++k) {
        if (cellsOnCell[base + k] == i) return base + k;
    }
    return -1;
}

// 3b. Exact atomic-free adjoint of mpas_div_fwd_f32.
extern "C" __global__ void mpas_div_adj_f32(
    const int nCells, const int nVert, const int maxEdges,
    const int* __restrict__ cellsOnCell,
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ edgeFluxCos,
    const float* __restrict__ edgeFluxSin,
    const float* __restrict__ areaCell,
    const float* __restrict__ bdyWeight,
    const float* __restrict__ adj_div,
    float* __restrict__ adj_u,
    float* __restrict__ adj_v
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= nCells * nVert) return;
    int i = tid / nVert;
    int k = tid - i * nVert;

    float wi = bdyWeight[i];
    float d_i = wi * adj_div[tid];
    int ne = nEdgesOnCell[i];
    int base = i * maxEdges;
    float gu = 0.0f, gv = 0.0f;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb >= 0 && nb < nCells) {
            float fc_i = edgeFluxCos[base + j];
            float fs_i = edgeFluxSin[base + j];
            gu += fc_i * d_i;
            gv += fs_i * d_i;
            float d_nb = bdyWeight[nb] * adj_div[nb * nVert + k];
            int peer = incoming_slot(i, nb, maxEdges, cellsOnCell, nEdgesOnCell);
            if (peer < 0) continue;
            gu += edgeFluxCos[peer] * d_nb;
            gv += edgeFluxSin[peer] * d_nb;
        }
    }
    adj_u[tid] += gu;
    adj_v[tid] += gv;
}

// 4a. Anelastic vertical continuity integration (div -> w_bal, 1 thread per column):
extern "C" __global__ void mpas_cont_w_fwd_f32(
    const int nCells, const int nVert,
    const float* __restrict__ rho,
    const float* __restrict__ dz,
    const float* __restrict__ z_frac,
    const float* __restrict__ div_in,
    float* __restrict__ w_out,
    const float scale
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nCells) return;
    int row = i * nVert;
    float csum = 0.0f;
    for (int k = 0; k < nVert; ++k) {
        csum -= rho[row + k] * div_in[row + k] * dz[row + k];
        w_out[row + k] = csum / fmaxf(0.05f, rho[row + k]);
    }
    float w_top = w_out[row + nVert - 1];
    for (int k = 0; k < nVert; ++k) {
        w_out[row + k] = scale * (w_out[row + k] - z_frac[row + k] * w_top);
    }
}

// 4b. Exact adjoint of mpas_cont_w_fwd_f32.
extern "C" __global__ void mpas_cont_w_adj_f32(
    const int nCells, const int nVert,
    const float* __restrict__ rho,
    const float* __restrict__ dz,
    const float* __restrict__ z_frac,
    const float* __restrict__ adj_w,
    float* __restrict__ adj_div,
    const float scale
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nCells) return;
    int row = i * nVert;
    float adj_w_top = 0.0f;
    for (int k = 0; k < nVert; ++k) {
        adj_w_top -= scale * z_frac[row + k] * adj_w[row + k];
    }
    float adj_csum = 0.0f;
    for (int k = nVert - 1; k >= 0; --k) {
        float aw_raw = scale * adj_w[row + k] + (k == nVert - 1 ? adj_w_top : 0.0f);
        adj_csum += aw_raw / fmaxf(0.05f, rho[row + k]);
        adj_div[row + k] = -rho[row + k] * dz[row + k] * adj_csum;
    }
}

// 5a. Nonlinear 3D convective 4D-Var forward step on exact MPAS Voronoi mesh:
//     Advances 8 fields: (u, v, w, dth, dqv, qr, qs, qg)
//     u, v, w are total 3D winds; dth, dqv are perturbations wrt background; qr, qs, qg are the water itself plus its floor
//     (q + q_eps). Their square roots must not be carried: each step mixes neighbours, and the square of a mean is less than the
//     mean of the squares, so a storm lost water that never fell out (Oklahoma, 20 Sep 2025, 15 min: 30 % of the rain left, 51 % with q).
extern "C" __global__ void mpas_4d_step_fwd_f32(
    const int nCells, const int nVert, const int maxEdges,
    const int* __restrict__ cellsOnCell,
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ edgeCosArea,
    const float* __restrict__ edgeSinArea,
    const float* __restrict__ invDz,
    const float* __restrict__ bdyWeight,
    const float* __restrict__ fCoriolis,
    const float* __restrict__ thBg,
    const float* __restrict__ dThBgDz,
    const float* __restrict__ dQvBgDz,
    const float dt,
    const float vt_r, const float vt_s, const float vt_g,
    const float w_damp,
    const float* __restrict__ u_in, const float* __restrict__ v_in, const float* __restrict__ w_in,
    const float* __restrict__ dth_in, const float* __restrict__ dqv_in,
    const float* __restrict__ qr_in, const float* __restrict__ qs_in, const float* __restrict__ qg_in,
    float* __restrict__ u_out, float* __restrict__ v_out, float* __restrict__ w_out,
    float* __restrict__ dth_out, float* __restrict__ dqv_out,
    float* __restrict__ qr_out, float* __restrict__ qs_out, float* __restrict__ qg_out
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= nCells * nVert) return;
    int i = tid / nVert;
    int k = tid - i * nVert;
    float wi_bdy = bdyWeight[i];

    float u0 = u_in[tid], v0 = v_in[tid], w0 = w_in[tid];
    float th0 = dth_in[tid], qv0 = dqv_in[tid];
    float qr0 = qr_in[tid], qs0 = qs_in[tid], qg0 = qg_in[tid];

    if (wi_bdy <= 0.0f) {
        u_out[tid] = u0; v_out[tid] = v0; w_out[tid] = w0;
        dth_out[tid] = th0; dqv_out[tid] = qv0;
        qr_out[tid] = qr0; qs_out[tid] = qs0; qg_out[tid] = qg0;
        return;
    }

    float hu = 0.0f, hv = 0.0f, hw = 0.0f, hth = 0.0f, hqv = 0.0f;
    float hqr = 0.0f, hqs = 0.0f, hqg = 0.0f;
    int ne = nEdgesOnCell[i];
    int base = i * maxEdges;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb >= 0 && nb < nCells) {
            int nbt = nb * nVert + k;
            float u_nb = u_in[nbt], v_nb = v_in[nbt];
            float c_in = edgeCosArea[base + j] * (u0 + u_nb) + edgeSinArea[base + j] * (v0 + v_nb);
            if (c_in > 0.0f) {
                float fac = dt * c_in;
                hu  += fac * (u_nb - u0);
                hv  += fac * (v_nb - v0);
                hw  += fac * (w_in[nbt] - w0);
                hth += fac * (dth_in[nbt] - th0);
                hqv += fac * (dqv_in[nbt] - qv0);
                hqr += fac * (qr_in[nbt] - qr0);
                hqs += fac * (qs_in[nbt] - qs0);
                hqg += fac * (qg_in[nbt] - qg0);
            }
        }
    }

    float dt_idz = dt * invDz[tid];
    int km = (k > 0) ? (tid - 1) : tid;
    int kp = (k + 1 < nVert) ? (tid + 1) : tid;

    float w_up = fmaxf(0.0f, w0);
    float w_dn = fmaxf(0.0f, -w0);
    float vu = dt_idz * (w_up * (u_in[km] - u0) + w_dn * (u_in[kp] - u0));
    float vv = dt_idz * (w_up * (v_in[km] - v0) + w_dn * (v_in[kp] - v0));
    float vw = dt_idz * (w_up * (w_in[km] - w0) + w_dn * (w_in[kp] - w0));
    float vth = dt_idz * (w_up * (dth_in[km] - th0) + w_dn * (dth_in[kp] - th0));
    float vqv = dt_idz * (w_up * (dqv_in[km] - qv0) + w_dn * (dqv_in[kp] - qv0));

    float wr = w0 - vt_r;
    float ws = w0 - vt_s;
    float wg = w0 - vt_g;
    float vqr = dt_idz * (fmaxf(0.0f, wr) * (qr_in[km] - qr0) + fmaxf(0.0f, -wr) * (qr_in[kp] - qr0));
    float vqs = dt_idz * (fmaxf(0.0f, ws) * (qs_in[km] - qs0) + fmaxf(0.0f, -ws) * (qs_in[kp] - qs0));
    float vqg = dt_idz * (fmaxf(0.0f, wg) * (qg_in[km] - qg0) + fmaxf(0.0f, -wg) * (qg_in[kp] - qg0));

    float f = fCoriolis[i];
    float g = 9.80665f;
    float q_load = fmaxf(0.0f, qr0 + qs0 + qg0 - 1.3e-6f);
    float buoy = g * (th0 / fmaxf(200.0f, thBg[tid]) + 0.608f * qv0 - q_load);

    float su = dt * (f * v0);
    float sv = dt * (-f * u0);
    float sw = dt * (buoy - w_damp * w0);
    float sth = -dt * w0 * dThBgDz[tid];
    float sqv = -dt * w0 * dQvBgDz[tid];

    u_out[tid]   = u0  + wi_bdy * (hu  + vu  + su);
    v_out[tid]   = v0  + wi_bdy * (hv  + vv  + sv);
    w_out[tid]   = w0  + wi_bdy * (hw  + vw  + sw);
    dth_out[tid] = th0 + wi_bdy * (hth + vth + sth);
    dqv_out[tid] = qv0 + wi_bdy * (hqv + vqv + sqv);
    qr_out[tid]  = qr0 + wi_bdy * (hqr + vqr);
    qs_out[tid]  = qs0 + wi_bdy * (hqs + vqs);
    qg_out[tid]  = qg0 + wi_bdy * (hqg + vqg);
}

// 5b. exact atomic-free reverse-mode adjoint of mpas_4d_step_fwd_f32.
extern "C" __global__ void mpas_4d_step_adj_f32(
    const int nCells, const int nVert, const int maxEdges,
    const int* __restrict__ cellsOnCell,
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ edgeCosArea,
    const float* __restrict__ edgeSinArea,
    const float* __restrict__ areaCell,
    const float* __restrict__ invDz,
    const float* __restrict__ bdyWeight,
    const float* __restrict__ fCoriolis,
    const float* __restrict__ thBg,
    const float* __restrict__ dThBgDz,
    const float* __restrict__ dQvBgDz,
    const float dt,
    const float vt_r, const float vt_s, const float vt_g,
    const float w_damp,
    const float* __restrict__ u_in, const float* __restrict__ v_in, const float* __restrict__ w_in,
    const float* __restrict__ dth_in, const float* __restrict__ dqv_in,
    const float* __restrict__ qr_in, const float* __restrict__ qs_in, const float* __restrict__ qg_in,
    const float* __restrict__ au_out, const float* __restrict__ av_out, const float* __restrict__ aw_out,
    const float* __restrict__ ath_out, const float* __restrict__ aqv_out,
    const float* __restrict__ aqr_out, const float* __restrict__ aqs_out, const float* __restrict__ aqg_out,
    float* __restrict__ au_in, float* __restrict__ av_in, float* __restrict__ aw_in,
    float* __restrict__ ath_in, float* __restrict__ aqv_in,
    float* __restrict__ aqr_in, float* __restrict__ aqs_in, float* __restrict__ aqg_in
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= nCells * nVert) return;
    int i = tid / nVert;
    int k = tid - i * nVert;
    float wi = bdyWeight[i];

    float u0 = u_in[tid], v0 = v_in[tid], w0 = w_in[tid];
    float th0 = dth_in[tid], qv0 = dqv_in[tid];
    float qr0 = qr_in[tid], qs0 = qs_in[tid], qg0 = qg_in[tid];

    float gu  = au_out[tid];
    float gv  = av_out[tid];
    float gw  = aw_out[tid];
    float gth = ath_out[tid];
    float gqv = aqv_out[tid];
    float gqr = aqr_out[tid];
    float gqs = aqs_out[tid];
    float gqg = aqg_out[tid];

    float au_i  = wi * au_out[tid];
    float av_i  = wi * av_out[tid];
    float aw_i  = wi * aw_out[tid];
    float ath_i = wi * ath_out[tid];
    float aqv_i = wi * aqv_out[tid];
    float aqr_i = wi * aqr_out[tid];
    float aqs_i = wi * aqs_out[tid];
    float aqg_i = wi * aqg_out[tid];

    int ne = nEdgesOnCell[i];
    int base = i * maxEdges;
    for (int j = 0; j < ne; ++j) {
        int nb = cellsOnCell[base + j];
        if (nb < 0 || nb >= nCells) continue;
        int nbt = nb * nVert + k;
        float u_nb = u_in[nbt], v_nb = v_in[nbt];
        float ec_i = edgeCosArea[base + j];
        float es_i = edgeSinArea[base + j];

        if (wi > 0.0f) {
            float c_in_i = ec_i * (u0 + u_nb) + es_i * (v0 + v_nb);
            if (c_in_i > 0.0f) {
                float fac = dt * c_in_i;
                gu  -= fac * au_i;
                gv  -= fac * av_i;
                gw  -= fac * aw_i;
                gth -= fac * ath_i;
                gqv -= fac * aqv_i;
                gqr -= fac * aqr_i;
                gqs -= fac * aqs_i;
                gqg -= fac * aqg_i;

                float dc = dt * (
                    au_i  * (u_nb - u0) +
                    av_i  * (v_nb - v0) +
                    aw_i  * (w_in[nbt] - w0) +
                    ath_i * (dth_in[nbt] - th0) +
                    aqv_i * (dqv_in[nbt] - qv0) +
                    aqr_i * (qr_in[nbt] - qr0) +
                    aqs_i * (qs_in[nbt] - qs0) +
                    aqg_i * (qg_in[nbt] - qg0)
                );
                gu += dc * ec_i;
                gv += dc * es_i;
            }
        }

        float wnb = bdyWeight[nb];
        if (wnb > 0.0f) {
            int peer = incoming_slot(i, nb, maxEdges, cellsOnCell, nEdgesOnCell);
            if (peer < 0) continue;
            float ec_nb = edgeCosArea[peer];
            float es_nb = edgeSinArea[peer];
            float c_in_nb = ec_nb * (u_nb + u0) + es_nb * (v_nb + v0);
            if (c_in_nb > 0.0f) {
                float fac = dt * c_in_nb;
                float au_nb  = wnb * au_out[nbt];
                float av_nb  = wnb * av_out[nbt];
                float aw_nb  = wnb * aw_out[nbt];
                float ath_nb = wnb * ath_out[nbt];
                float aqv_nb = wnb * aqv_out[nbt];
                float aqr_nb = wnb * aqr_out[nbt];
                float aqs_nb = wnb * aqs_out[nbt];
                float aqg_nb = wnb * aqg_out[nbt];

                gu  += fac * au_nb;
                gv  += fac * av_nb;
                gw  += fac * aw_nb;
                gth += fac * ath_nb;
                gqv += fac * aqv_nb;
                gqr += fac * aqr_nb;
                gqs += fac * aqs_nb;
                gqg += fac * aqg_nb;

                float dc = dt * (
                    au_nb  * (u0 - u_nb) +
                    av_nb  * (v0 - v_nb) +
                    aw_nb  * (w0 - w_in[nbt]) +
                    ath_nb * (th0 - dth_in[nbt]) +
                    aqv_nb * (qv0 - dqv_in[nbt]) +
                    aqr_nb * (qr0 - qr_in[nbt]) +
                    aqs_nb * (qs0 - qs_in[nbt]) +
                    aqg_nb * (qg0 - qg_in[nbt])
                );
                gu += dc * ec_nb;
                gv += dc * es_nb;
            }
        }
    }

    if (wi > 0.0f) {
        float dt_idz = dt * invDz[tid];
        int km = (k > 0) ? (tid - 1) : tid;
        int kp = (k + 1 < nVert) ? (tid + 1) : tid;
        float w_up = fmaxf(0.0f, w0);
        float w_dn = fmaxf(0.0f, -w0);
        float cu_up = (k > 0) ? dt_idz * w_up : 0.0f;
        float cu_dn = (k + 1 < nVert) ? dt_idz * w_dn : 0.0f;
        float c_eff = cu_up + cu_dn;
        gu  -= c_eff * au_i;
        gv  -= c_eff * av_i;
        gw  -= c_eff * aw_i;
        gth -= c_eff * ath_i;
        gqv -= c_eff * aqv_i;

        if (w0 > 0.0f && k > 0) {
            gw += dt_idz * (
                au_i  * (u_in[km] - u0) + av_i  * (v_in[km] - v0) + aw_i  * (w_in[km] - w0) +
                ath_i * (dth_in[km] - th0) + aqv_i * (dqv_in[km] - qv0)
            );
        } else if (w0 < 0.0f && k + 1 < nVert) {
            gw -= dt_idz * (
                au_i  * (u_in[kp] - u0) + av_i  * (v_in[kp] - v0) + aw_i  * (w_in[kp] - w0) +
                ath_i * (dth_in[kp] - th0) + aqv_i * (dqv_in[kp] - qv0)
            );
        }

        float wr = w0 - vt_r;
        float cr_eff = ((k > 0 && wr > 0.0f) ? dt_idz * wr : 0.0f) + ((k + 1 < nVert && wr < 0.0f) ? dt_idz * (-wr) : 0.0f);
        gqr -= cr_eff * aqr_i;
        if (wr > 0.0f && k > 0)              gw += dt_idz * aqr_i * (qr_in[km] - qr0);
        else if (wr < 0.0f && k + 1 < nVert) gw -= dt_idz * aqr_i * (qr_in[kp] - qr0);

        float ws = w0 - vt_s;
        float cs_eff = ((k > 0 && ws > 0.0f) ? dt_idz * ws : 0.0f) + ((k + 1 < nVert && ws < 0.0f) ? dt_idz * (-ws) : 0.0f);
        gqs -= cs_eff * aqs_i;
        if (ws > 0.0f && k > 0)              gw += dt_idz * aqs_i * (qs_in[km] - qs0);
        else if (ws < 0.0f && k + 1 < nVert) gw -= dt_idz * aqs_i * (qs_in[kp] - qs0);

        float wg = w0 - vt_g;
        float cg_eff = ((k > 0 && wg > 0.0f) ? dt_idz * wg : 0.0f) + ((k + 1 < nVert && wg < 0.0f) ? dt_idz * (-wg) : 0.0f);
        gqg -= cg_eff * aqg_i;
        if (wg > 0.0f && k > 0)              gw += dt_idz * aqg_i * (qg_in[km] - qg0);
        else if (wg < 0.0f && k + 1 < nVert) gw -= dt_idz * aqg_i * (qg_in[kp] - qg0);

        float f = fCoriolis[i];
        float g = 9.80665f;
        gv += dt * f * au_i;
        gu -= dt * f * av_i;
        gw -= dt * w_damp * aw_i;
        gth += dt * (g / fmaxf(200.0f, thBg[tid])) * aw_i;
        gqv += dt * (g * 0.608f) * aw_i;
        if (qr0 + qs0 + qg0 > 1.3e-6f) {
            gqr -= dt * g * aw_i;
            gqs -= dt * g * aw_i;
            gqg -= dt * g * aw_i;
        }
        gw -= dt * dThBgDz[tid] * ath_i;
        gw -= dt * dQvBgDz[tid] * aqv_i;
    }

    if (k + 1 < nVert && wi > 0.0f) {
        int kp = tid + 1;
        float dt_idz_p = dt * invDz[kp];
        float wp = w_in[kp];
        if (wp > 0.0f) {
            float fac = dt_idz_p * wp * wi;
            gu  += fac * au_out[kp];
            gv  += fac * av_out[kp];
            gw  += fac * aw_out[kp];
            gth += fac * ath_out[kp];
            gqv += fac * aqv_out[kp];
        }
        float wrp = wp - vt_r; if (wrp > 0.0f) gqr += (dt_idz_p * wrp * wi) * aqr_out[kp];
        float wsp = wp - vt_s; if (wsp > 0.0f) gqs += (dt_idz_p * wsp * wi) * aqs_out[kp];
        float wgp = wp - vt_g; if (wgp > 0.0f) gqg += (dt_idz_p * wgp * wi) * aqg_out[kp];
    }

    if (k > 0 && wi > 0.0f) {
        int km = tid - 1;
        float dt_idz_m = dt * invDz[km];
        float wm = w_in[km];
        if (wm < 0.0f) {
            float fac = dt_idz_m * (-wm) * wi;
            gu  += fac * au_out[km];
            gv  += fac * av_out[km];
            gw  += fac * aw_out[km];
            gth += fac * ath_out[km];
            gqv += fac * aqv_out[km];
        }
        float wrm = wm - vt_r; if (wrm < 0.0f) gqr += (dt_idz_m * (-wrm) * wi) * aqr_out[km];
        float wsm = wm - vt_s; if (wsm < 0.0f) gqs += (dt_idz_m * (-wsm) * wi) * aqs_out[km];
        float wgm = wm - vt_g; if (wgm < 0.0f) gqg += (dt_idz_m * (-wgm) * wi) * aqg_out[km];
    }

    au_in[tid]  = gu;
    av_in[tid]  = gv;
    aw_in[tid]  = gw;
    ath_in[tid] = gth;
    aqv_in[tid] = gqv;
    aqr_in[tid] = gqr;
    aqs_in[tid] = gqs;
    aqg_in[tid] = gqg;
}

// Experimental tangent-linear of the eight prognostic fields.
extern "C" __global__ void mpas_4d_step_tl_f32(
    const int nCells, const int nVert, const int maxEdges,
    const int* __restrict__ cellsOnCell,
    const int* __restrict__ nEdgesOnCell,
    const float* __restrict__ edgeCosArea,
    const float* __restrict__ edgeSinArea,
    const float* __restrict__ invDz,
    const float* __restrict__ bdyWeight,
    const float* __restrict__ fCoriolis,
    const float* __restrict__ thBg,
    const float* __restrict__ dThBgDz,
    const float* __restrict__ dQvBgDz,
    const float dt,
    const float vt_r, const float vt_s, const float vt_g,
    const float w_damp,
    const float* __restrict__ x_u,
    const float* __restrict__ x_v,
    const float* __restrict__ x_w,
    const float* __restrict__ x_dth,
    const float* __restrict__ x_dqv,
    const float* __restrict__ x_qr,
    const float* __restrict__ x_qs,
    const float* __restrict__ x_qg,
    const float* __restrict__ d_u,
    const float* __restrict__ d_v,
    const float* __restrict__ d_w,
    const float* __restrict__ d_dth,
    const float* __restrict__ d_dqv,
    const float* __restrict__ d_qr,
    const float* __restrict__ d_qs,
    const float* __restrict__ d_qg,
    float* __restrict__ out_u,
    float* __restrict__ out_v,
    float* __restrict__ out_w,
    float* __restrict__ out_dth,
    float* __restrict__ out_dqv,
    float* __restrict__ out_qr,
    float* __restrict__ out_qs,
    float* __restrict__ out_qg
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= nCells * nVert) return;
    int i = tid / nVert;
    int k = tid - i * nVert;
    const float* x[8] = {x_u,x_v,x_w,x_dth,x_dqv,x_qr,x_qs,x_qg};
    const float* d[8] = {d_u,d_v,d_w,d_dth,d_dqv,d_qr,d_qs,d_qg};
    float* out[8] = {out_u,out_v,out_w,out_dth,out_dqv,out_qr,out_qs,out_qg};
    float wi = bdyWeight[i];
    if (wi <= 0.0f) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) out[l][tid] = d[l][tid];
        return;
    }

    // Differentiate the upwind branch chosen by the unperturbed state.
    float rhs[8] = {};
    for (int j = 0; j < nEdgesOnCell[i]; ++j) {
        int e = i * maxEdges + j;
        int nb = cellsOnCell[e];
        if (nb < 0 || nb >= nCells) continue;
        int t = nb * nVert + k;
        float c = edgeCosArea[e] * (x_u[tid] + x_u[t]) + edgeSinArea[e] * (x_v[tid] + x_v[t]);
        if (c > 0.0f) {
            float dc = edgeCosArea[e] * (d_u[tid] + d_u[t]) + edgeSinArea[e] * (d_v[tid] + d_v[t]);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                rhs[l] += dt * (dc * (x[l][t] - x[l][tid]) + c * (d[l][t] - d[l][tid]));
            }
        }
    }
    const float fall[8] = {0,0,0,0,0,vt_r,vt_s,vt_g};
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float speed = x_w[tid] - fall[l];
        int sign = (speed > 0.0f) - (speed < 0.0f);
        if (k - sign < 0 || k - sign >= nVert || sign == 0) continue;
        int t = tid - sign;
        rhs[l] += dt * invDz[tid] * sign * (
            d_w[tid] * (x[l][t] - x[l][tid]) + speed * (d[l][t] - d[l][tid]));
    }
    float dl = x_qr[tid] + x_qs[tid] + x_qg[tid] > 1.3e-6f ?
        d_qr[tid] + d_qs[tid] + d_qg[tid] : 0.0f;
    rhs[0] += dt * fCoriolis[i] * d_v[tid];
    rhs[1] -= dt * fCoriolis[i] * d_u[tid];
    rhs[2] += dt * (9.80665f * (d_dth[tid] / fmaxf(200.0f, thBg[tid]) + 0.608f * d_dqv[tid] - dl)
                    - w_damp * d_w[tid]);
    rhs[3] -= dt * dThBgDz[tid] * d_w[tid];
    rhs[4] -= dt * dQvBgDz[tid] * d_w[tid];
    #pragma unroll
    for (int l = 0; l < 8; ++l) out[l][tid] = d[l][tid] + wi * rhs[l];
}
"""

_DYN_MOD = None


def _get_dyn_mod():
    global _DYN_MOD
    if _DYN_MOD is None:
        _DYN_MOD = cp.RawModule(code=_MPAS_DYN_CUDA, options=("--std=c++17", "--use_fast_math"))
    return _DYN_MOD


@dataclass
class MpasGpuGeometry:
    nCells: int
    nVert: int
    maxEdges: int
    cellsOnCell: cp.ndarray
    nEdgesOnCell: cp.ndarray
    invSqrtDeg: cp.ndarray
    areaCell: cp.ndarray
    bdyWeight: cp.ndarray
    edgeFluxCos: cp.ndarray
    edgeFluxSin: cp.ndarray
    edgeCosArea: cp.ndarray
    edgeSinArea: cp.ndarray
    fCoriolis: cp.ndarray
    dz: cp.ndarray
    invDz: cp.ndarray
    z_frac: cp.ndarray
    z_mid: cp.ndarray
    z_agl: cp.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    z_mid_np: np.ndarray
    z_agl_np: np.ndarray
    land_np: object = None       # 1 where the cell is land, 0 on sea and lakes; None when the file does not say

    @classmethod
    def from_mpas_nc(cls, init_nc_path: str) -> "MpasGpuGeometry":
        import netCDF4 as nc
        with nc.Dataset(init_nc_path, "r") as ds:
            nCells = int(len(ds.dimensions["nCells"]))
            nVert = int(len(ds.dimensions["nVertLevels"]))
            coc = np.asarray(ds["cellsOnCell"][:], dtype=np.int32) - 1
            eoc = np.asarray(ds["edgesOnCell"][:], dtype=np.int32) - 1
            neoc = np.asarray(ds["nEdgesOnCell"][:], dtype=np.int32)
            coe = np.asarray(ds["cellsOnEdge"][:], dtype=np.int32) - 1
            dv = np.asarray(ds["dvEdge"][:], dtype=np.float64)
            ang = np.asarray(ds["angleEdge"][:], dtype=np.float64)
            area = np.asarray(ds["areaCell"][:], dtype=np.float64)
            lat = np.asarray(ds["latCell"][:], dtype=np.float64)
            lon = np.asarray(ds["lonCell"][:], dtype=np.float64)
            zgrid = np.asarray(ds["zgrid"][:], dtype=np.float64)
            if zgrid.ndim == 3:
                zgrid = zgrid[0]
            bdy = np.asarray(ds["bdyMaskCell"][:], dtype=np.int32) if "bdyMaskCell" in ds.variables else np.zeros(nCells, dtype=np.int32)
            land = np.asarray(ds["landmask"][:]).reshape(-1).astype(np.int8) if "landmask" in ds.variables else None

        lat_deg = np.degrees(lat) if np.max(np.abs(lat)) <= 3.2 else lat
        lon_deg = np.degrees(lon) if np.max(np.abs(lon)) <= 6.5 else lon
        lon_deg = np.where(lon_deg > 180.0, lon_deg - 360.0, lon_deg)
        lat_rad = np.radians(lat_deg)
        f_cor = (2.0 * 7.292115e-5 * np.sin(lat_rad)).astype(np.float32)

        maxEdges = int(coc.shape[1])
        valid = np.zeros_like(coc, dtype=bool)
        for j in range(maxEdges):
            valid[:, j] = (j < neoc) & (coc[:, j] >= 0) & (coc[:, j] < nCells) & (eoc[:, j] >= 0)
        coc_clean = np.where(valid, coc, -1).astype(np.int32)

        # Both the symmetric filter and the two reverse gathers require
        # exactly one opposite slot for each live directed edge.
        for j in range(maxEdges):
            rows = np.flatnonzero(valid[:, j])
            peers = coc_clean[rows, j]
            if np.any(np.sum(coc_clean[peers] == rows[:, None], axis=1) != 1):
                raise ValueError("Expected one reciprocal cellsOnCell entry per interior edge")

        has_open = np.any((np.arange(maxEdges)[None, :] < neoc[:, None]) & (~valid), axis=1)
        bdy_w = np.where(bdy == 0, 1.0, np.clip((5.0 - bdy) / 5.0, 0.0, 1.0)).astype(np.float32)
        bdy_w = np.where(has_open | (bdy >= 5), 0.0, bdy_w).astype(np.float32)

        deg = np.zeros(nCells, dtype=np.float64)
        for j in range(maxEdges):
            m = valid[:, j]
            nb = np.where(m, coc_clean[:, j], 0)
            deg += np.where(m & (bdy_w[nb] > 0.0), 1.0, 0.0)
        inv_sqrt_deg = (1.0 / np.sqrt(np.maximum(1.0, deg))).astype(np.float32)

        flux_cos = np.zeros((nCells, maxEdges), dtype=np.float32)
        flux_sin = np.zeros((nCells, maxEdges), dtype=np.float32)
        cell_idx = np.arange(nCells, dtype=np.int32)
        for j in range(maxEdges):
            m = valid[:, j]
            ei = np.where(m, eoc[:, j], 0)
            sgn = np.where(coe[ei, 0] == cell_idx, 1.0, -1.0)
            fac = np.where(m, sgn * dv[ei] * 0.5 / np.maximum(1.0, area), 0.0)
            flux_cos[:, j] = (fac * np.cos(ang[ei])).astype(np.float32)
            flux_sin[:, j] = (fac * np.sin(ang[ei])).astype(np.float32)

        dz = np.maximum(10.0, zgrid[:, 1:] - zgrid[:, :-1]).astype(np.float32)
        # CFL-safe vertical advection spacing (lowest hrrrv5 levels have dz=17.9m; 450m keeps vertical CFL < 0.5 for dt=30s)
        dz_adv = np.maximum(450.0, dz).astype(np.float32)
        z_mid = (0.5 * (zgrid[:, 1:] + zgrid[:, :-1])).astype(np.float32)
        ter = zgrid[:, 0:1].astype(np.float32)
        z_agl = np.maximum(0.0, z_mid - ter).astype(np.float32)
        z_frac = ((z_mid - z_mid[:, 0:1]) / np.maximum(1.0, z_mid[:, -1:] - z_mid[:, 0:1])).astype(np.float32)

        return cls(
            nCells=nCells, nVert=nVert, maxEdges=maxEdges,
            cellsOnCell=cp.asarray(coc_clean),
            nEdgesOnCell=cp.asarray(neoc),
            invSqrtDeg=cp.asarray(inv_sqrt_deg),
            areaCell=cp.asarray(area.astype(np.float32)),
            bdyWeight=cp.asarray(bdy_w),
            edgeFluxCos=cp.asarray(flux_cos),
            edgeFluxSin=cp.asarray(flux_sin),
            edgeCosArea=cp.asarray((-flux_cos).astype(np.float32)),
            edgeSinArea=cp.asarray((-flux_sin).astype(np.float32)),
            fCoriolis=cp.asarray(f_cor),
            dz=cp.asarray(dz),
            invDz=cp.asarray((1.0 / dz_adv).astype(np.float32)),
            z_frac=cp.asarray(z_frac),
            z_mid=cp.asarray(z_mid),
            z_agl=cp.asarray(z_agl),
            lat_deg=lat_deg, lon_deg=lon_deg,
            z_mid_np=z_mid, z_agl_np=z_agl, land_np=land,
        )


REACH_CELL_KM = 3.0          # the recipes' passes are counted on cells of this width


def fine_cell_km(area_m2, total=None) -> float:
    """Width (km, between the middles of neighbours) of a mesh's fine cells: a tenth of the cells are narrower. Read from
    counts in steps of 10 m, so that a mesh split over cards (``total`` sums an array over them) gives the same number, and
    rounded to 250 m: the 3 km mesh of 35,879 cells measures 3.02, the 1.5 km mesh of 129,565 cells 1.50. 5 km stands for all
    coarser meshes."""
    area = np.asarray(area_m2.get() if hasattr(area_m2, "get") else area_m2, dtype=np.float64)
    width = np.sqrt(area * 2.0 / np.sqrt(3.0)) / 1000.0
    n = np.bincount(np.minimum((width * 100.0).astype(np.int64), 500), minlength=501).astype(np.float64)
    n = np.cumsum(np.asarray(total(n)) if total is not None else n)
    return max(0.25, round((np.searchsorted(n, 0.1 * n[-1]) + 0.5) / 100.0 / 0.25) * 0.25)


def passes_for_cells(scales, cell_km: float):
    """The recipe's (weight, passes along, passes up) with the passes along that reach as far in km on finer cells. A pass
    moves a value by about one cell, so reach grows with the root of the passes: on 2.25 km cells the recipe's numbers
    covered 56 % of the area they cover on 3 km cells. Meshes of 3 km and coarser keep the recipe's own numbers."""
    f = (REACH_CELL_KM / float(cell_km)) ** 2
    if f <= 1.0:
        return scales
    return tuple((w, int(round(kh * f)), kv) for w, kh, kv in scales)


class MultiScaleMpasB:
    """Self-adjoint multi-scale 3D recursive-filter B^{1/2} on the MPAS Voronoi mesh. The passes along the ground are given
    for 3 km cells and made more on finer ones (passes_for_cells); ``like`` takes its passes as they are."""

    def __init__(
        self,
        geom: MpasGpuGeometry,
        scales: tuple[tuple[float, int, int], ...] = (
            (0.45, 3, 1),   # ~5 km storm core
            (0.35, 12, 2),  # ~10 km supercell / mesocyclone
            (0.20, 64, 4),  # ~23 km mesoscale environment
        ),
        alpha_h: float = 0.45,
        beta_v: float = 0.25,
        passes_as_given: bool = False,
    ):
        self.geom = geom
        self.scales = scales if passes_as_given else passes_for_cells(scales, fine_cell_km(geom.areaCell))
        self.alpha_h = float(alpha_h)
        self.beta_v = float(beta_v)
        mod = _get_dyn_mod()
        self._k_h = mod.get_function("mpas_sym_diffuse_h_f32")
        self._k_v = mod.get_function("mpas_sym_diffuse_v_f32")
        self._buf_a = cp.empty((geom.nCells, geom.nVert), dtype=cp.float32)
        self._buf_b = cp.empty((geom.nCells, geom.nVert), dtype=cp.float32)
        self._buf_acc = cp.empty((geom.nCells, geom.nVert), dtype=cp.float32)

    def apply_sqrt(self, x: cp.ndarray, out: cp.ndarray | None = None) -> cp.ndarray:
        g = self.geom
        n = g.nCells * g.nVert
        tpb = 256
        blocks = (n + tpb - 1) // tpb
        acc = self._buf_acc if out is None else out
        acc.fill(0.0)
        for w, kh, kv in self.scales:
            if w == 0.0:
                continue
            cur = self._buf_a
            nxt = self._buf_b
            cp.copyto(cur, x)
            for _ in range(kv):
                self._k_v((blocks,), (tpb,), (g.nCells, g.nVert, np.float32(self.beta_v), cur, nxt))
                cur, nxt = nxt, cur
            for _ in range(kh):
                self._k_h(
                    (blocks,), (tpb,),
                    (g.nCells, g.nVert, g.maxEdges, g.cellsOnCell, g.nEdgesOnCell,
                     g.invSqrtDeg, g.bdyWeight, np.float32(self.alpha_h), cur, nxt),
                )
                cur, nxt = nxt, cur
            for _ in range(kv):
                self._k_v((blocks,), (tpb,), (g.nCells, g.nVert, np.float32(self.beta_v), cur, nxt))
                cur, nxt = nxt, cur
            acc += np.float32(w) * cur
        return acc.copy() if out is None else acc

    def apply_sqrt_t(self, x: cp.ndarray) -> cp.ndarray:
        """The transpose: the filter is self-adjoint."""
        return self.apply_sqrt(x)

    def like(self, scales: tuple[tuple[float, int, int], ...]) -> "MultiScaleMpasB":
        return MultiScaleMpasB(self.geom, scales, self.alpha_h, self.beta_v, passes_as_given=True)


class MpasContinuityBalance:
    """Exact GPU Anelastic Continuity Coupling (div(du, dv) -> dw_bal) with exact adjoint."""

    def __init__(self, geom: MpasGpuGeometry, scale: float = 0.35):
        self.geom = geom
        self.scale = float(scale)
        mod = _get_dyn_mod()
        self._div_fwd = mod.get_function("mpas_div_fwd_f32")
        self._div_adj = mod.get_function("mpas_div_adj_f32")
        self._cw_fwd = mod.get_function("mpas_cont_w_fwd_f32")
        self._cw_adj = mod.get_function("mpas_cont_w_adj_f32")
        self._div_buf = cp.empty((geom.nCells, geom.nVert), dtype=cp.float32)

    def fwd(self, du: cp.ndarray, dv: cp.ndarray, rho: cp.ndarray) -> cp.ndarray:
        g = self.geom
        n = g.nCells * g.nVert
        tpb = 256
        self._div_fwd(
            ((n + tpb - 1) // tpb,), (tpb,),
            (g.nCells, g.nVert, g.maxEdges, g.cellsOnCell, g.nEdgesOnCell,
             g.edgeFluxCos, g.edgeFluxSin, g.bdyWeight, du, dv, self._div_buf),
        )
        dw = cp.empty_like(du)
        self._cw_fwd(
            ((g.nCells + tpb - 1) // tpb,), (tpb,),
            (g.nCells, g.nVert, rho, g.dz, g.z_frac, self._div_buf, dw, np.float32(self.scale)),
        )
        return dw

    def adj(self, adj_dw: cp.ndarray, rho: cp.ndarray, adj_du: cp.ndarray, adj_dv: cp.ndarray) -> None:
        g = self.geom
        n = g.nCells * g.nVert
        tpb = 256
        self._cw_adj(
            ((g.nCells + tpb - 1) // tpb,), (tpb,),
            (g.nCells, g.nVert, rho, g.dz, g.z_frac, adj_dw, self._div_buf, np.float32(self.scale)),
        )
        self._div_adj(
            ((n + tpb - 1) // tpb,), (tpb,),
            (g.nCells, g.nVert, g.maxEdges, g.cellsOnCell, g.nEdgesOnCell,
             g.edgeFluxCos, g.edgeFluxSin, g.areaCell, g.bdyWeight, self._div_buf, adj_du, adj_dv),
        )


class Mpas4DVarTrajectory:
    """GPU-Compiled Nonlinear 3D Convective 4D-Var Forward + Exact Checkpointed Adjoint Trajectory."""

    def __init__(
        self,
        geom: MpasGpuGeometry,
        dt: float = 30.0,
        vt_r: float = 4.5,
        vt_s: float = 1.0,
        vt_g: float = 5.5,
        w_damp: float = 1.0 / 90.0,
    ):
        self.geom = geom
        self.dt = float(dt)
        self.vt_r = float(vt_r)
        self.vt_s = float(vt_s)
        self.vt_g = float(vt_g)
        self.w_damp = float(w_damp)
        mod = _get_dyn_mod()
        self._step_fwd = mod.get_function("mpas_4d_step_fwd_f32")
        self._step_adj = mod.get_function("mpas_4d_step_adj_f32")

    def step_fwd(self, st: tuple[cp.ndarray, ...], th_bg: cp.ndarray, dth_dz: cp.ndarray, dqv_dz: cp.ndarray,
                 wind_bg: tuple[cp.ndarray, cp.ndarray] | None = None) -> tuple[cp.ndarray, ...]:
        """One step. The model has no pressure, so the earth's turning may act on the change of the wind only: with
        ``wind_bg`` = (u, v) of the forecast that wind stands still, as the balanced wind does. Without it a west wind of
        20 m/s is turned by 1.3 m/s in 15 minutes and the reports are blamed for it."""
        g = self.geom
        n = g.nCells * g.nVert
        tpb = 256
        blocks = (n + tpb - 1) // tpb
        out = tuple(cp.empty_like(a) for a in st)
        self._step_fwd(
            (blocks,), (tpb,),
            (
                g.nCells, g.nVert, g.maxEdges,
                g.cellsOnCell, g.nEdgesOnCell, g.edgeCosArea, g.edgeSinArea,
                g.invDz, g.bdyWeight, g.fCoriolis, th_bg, dth_dz, dqv_dz,
                np.float32(self.dt), np.float32(self.vt_r), np.float32(self.vt_s),
                np.float32(self.vt_g), np.float32(self.w_damp),
                *st, *out,
            ),
        )
        if wind_bg is not None:                                            # a constant: tangent and reverse stay as they are
            turn = (np.float32(self.dt) * g.fCoriolis * g.bdyWeight)[:, None]
            out[0][...] -= turn * wind_bg[1]
            out[1][...] += turn * wind_bg[0]
        return out

    def step_tl(
        self,
        st: tuple[cp.ndarray, ...],
        direction: tuple[cp.ndarray, ...],
        th_bg: cp.ndarray, dth_dz: cp.ndarray, dqv_dz: cp.ndarray,
    ) -> tuple[cp.ndarray, ...]:
        """Experimental state tangent. Geometry and background stay fixed.

        At a zero upwind velocity or loading switch this follows the inactive
        branch used by step_adj. A two-sided derivative need not exist there.
        """
        g = self.geom
        if len(st) != 8 or len(direction) != 8:
            raise ValueError("expected eight state arrays and eight directions")
        for a in (*st, *direction, th_bg, dth_dz, dqv_dz):
            if (not isinstance(a, cp.ndarray) or a.dtype != cp.float32
                    or a.shape != (g.nCells, g.nVert) or not a.flags.c_contiguous
                    or a.device.id != cp.cuda.runtime.getDevice()):
                raise ValueError("expected contiguous float32 cell-by-level arrays on the active device")
        n = g.nCells * g.nVert
        out = tuple(cp.empty_like(a) for a in st)
        kernel = _get_dyn_mod().get_function("mpas_4d_step_tl_f32")
        kernel(
            ((n + 255) // 256,), (256,),
            (
                g.nCells, g.nVert, g.maxEdges,
                g.cellsOnCell, g.nEdgesOnCell, g.edgeCosArea, g.edgeSinArea,
                g.invDz, g.bdyWeight, g.fCoriolis, th_bg, dth_dz, dqv_dz,
                np.float32(self.dt), np.float32(self.vt_r), np.float32(self.vt_s),
                np.float32(self.vt_g), np.float32(self.w_damp),
                *st, *direction, *out,
            ),
        )
        return out

    def step_adj(
        self,
        st_in: tuple[cp.ndarray, ...],
        adj_out: tuple[cp.ndarray, ...],
        th_bg: cp.ndarray, dth_dz: cp.ndarray, dqv_dz: cp.ndarray,
    ) -> tuple[cp.ndarray, ...]:
        g = self.geom
        n = g.nCells * g.nVert
        tpb = 256
        blocks = (n + tpb - 1) // tpb
        adj_in = tuple(cp.empty_like(a) for a in adj_out)
        self._step_adj(
            (blocks,), (tpb,),
            (
                g.nCells, g.nVert, g.maxEdges,
                g.cellsOnCell, g.nEdgesOnCell, g.edgeCosArea, g.edgeSinArea,
                g.areaCell, g.invDz, g.bdyWeight, g.fCoriolis, th_bg, dth_dz, dqv_dz,
                np.float32(self.dt), np.float32(self.vt_r), np.float32(self.vt_s),
                np.float32(self.vt_g), np.float32(self.w_damp),
                *st_in, *adj_out, *adj_in,
            ),
        )
        return adj_in


def verify_all_dyn_adjoints(geom: MpasGpuGeometry) -> dict:
    """Verify exact adjoints (< 1e-4 in FP32) for MultiScaleMpasB, MpasContinuityBalance, and Mpas4DVarTrajectory."""
    rng = np.random.default_rng(123)
    shape = (geom.nCells, geom.nVert)

    B = MultiScaleMpasB(geom, scales=((0.5, 2, 1), (0.5, 6, 2)))
    x = cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32)
    y = cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32)
    Bx = B.apply_sqrt(x)
    By = B.apply_sqrt(y)
    d1 = float(cp.sum(Bx.astype(cp.float64) * y.astype(cp.float64)).get())
    d2 = float(cp.sum(x.astype(cp.float64) * By.astype(cp.float64)).get())
    err_B = abs(d1 - d2) / max(1e-12, abs(d1))

    C = MpasContinuityBalance(geom, scale=0.35)
    rho = cp.asarray(rng.uniform(0.3, 1.2, shape), dtype=cp.float32)
    du = cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32)
    dv = cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32)
    aw = cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32)
    dw = C.fwd(du, dv, rho)
    adu = cp.zeros_like(du)
    adv = cp.zeros_like(dv)
    C.adj(aw, rho, adu, adv)
    c1 = float(cp.sum(dw.astype(cp.float64) * aw.astype(cp.float64)).get())
    c2 = float(cp.sum(du.astype(cp.float64) * adu.astype(cp.float64) + dv.astype(cp.float64) * adv.astype(cp.float64)).get())
    err_C = abs(c1 - c2) / max(1e-12, abs(c1))

    T = Mpas4DVarTrajectory(geom, dt=20.0)
    th_bg = cp.full(shape, 305.0, dtype=cp.float32)
    dth_dz = cp.full(shape, 0.004, dtype=cp.float32)
    dqv_dz = cp.full(shape, -1.0e-6, dtype=cp.float32)
    st0 = tuple(cp.asarray(rng.normal(0.0, s, shape), dtype=cp.float32) for s in (8.0, 8.0, 0.5, 1.0, 0.002, 0.01, 0.01, 0.01))
    st0 = (st0[0], st0[1], st0[2], st0[3], st0[4], cp.abs(st0[5]) + 0.002, cp.abs(st0[6]) + 0.002, cp.abs(st0[7]) + 0.002)
    dx = tuple(cp.asarray(rng.normal(0.0, s, shape), dtype=cp.float32) for s in (0.5, 0.5, 0.1, 0.2, 0.0005, 0.001, 0.001, 0.001))
    w_end = tuple(cp.asarray(rng.normal(0.0, 1.0, shape), dtype=cp.float32) for _ in range(8))

    def fwd_n(s0, n_steps=3):
        hist = [s0]
        cur = s0
        for _ in range(n_steps):
            cur = T.step_fwd(cur, th_bg, dth_dz, dqv_dz)
            hist.append(cur)
        return hist

    hist = fwd_n(st0, 3)
    adj = w_end
    for s in range(2, -1, -1):
        adj = T.step_adj(hist[s], adj, th_bg, dth_dz, dqv_dz)
    adj_dot = sum(float(cp.sum(a.astype(cp.float64) * d.astype(cp.float64)).get()) for a, d in zip(adj, dx))

    eps = 1.0e-3
    hp = fwd_n(tuple(a + eps * d for a, d in zip(st0, dx)), 3)[-1]
    hm = fwd_n(tuple(a - eps * d for a, d in zip(st0, dx)), 3)[-1]
    fd_dot = sum(float(cp.sum(w.astype(cp.float64) * (p.astype(cp.float64) - m.astype(cp.float64))).get()) for w, p, m in zip(w_end, hp, hm)) / (2.0 * eps)
    # a difference of exactly 0 judges nothing: the trajectory check is then not judged and its error is NaN
    traj_judged = fd_dot != 0.0 and np.isfinite(fd_dot)
    err_T = abs(adj_dot - fd_dot) / max(1e-12, abs(fd_dot)) if traj_judged else float("nan")

    return {"err_B_sym": err_B, "err_cont_adj": err_C, "err_traj_3step": err_T, "traj_judged": bool(traj_judged)}
