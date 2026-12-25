#!/usr/bin/env python3
"""Simplified linearised inner-loop physics of the 4dvar engine: FP32 CUDA modules (sm_120,
0 .f64 PTX) with analytical reverse-mode adjoints, for MPAS-A v8.4.1 hrrrv5 4D-Var.

  1. RadiationF32Adjoint      - cloud-interactive broadband SW/LW 2-stream radiation
                                (solar zenith angle, smooth tau_cloud(qc,qi,qs,qg),
                                SW_down/LW_down surface fluxes, cloud-top cooling and
                                cloud-base warming dtheta/dt_rad, and its adjoint).
  2. PblSfclayF32Adjoint      - MYNN-aligned Monin-Obukhov surface layer, local and
                                nonlocal convective eddy diffusivity K_m/K_h, an
                                implicit backward-Euler tridiagonal Thomas solver
                                for (u, v, theta, qv), differentiable T2m/Q2m/U10/V10
                                diagnostics, and the analytical reverse-mode adjoint.
  3. RucLsmF32Adjoint         - 2-layer force-restore skin and top-soil thermal budget
                                (tskin, tsoil) driven by net surface radiation and
                                turbulent fluxes, with a 2x2 implicit backward-Euler adjoint.
  4. SmoothTempo325F32Twin    - mass-conserving C^inf quartic rational trace-hydrometeor
                                gate and a smooth tanh moist_physics_finish limiter around the
                                compiled FP32 Tempo325AnalyticalF32Twin; removes the
                                R1=1e-12 power-law step in the derivative. Its price in the
                                forward reflectivity after 15 minutes: about 2 dB rms at 5 to
                                20 dBZ, 1 dB at 20 to 35 dBZ, 0.3 to 0.6 dB above; the storm
                                area stays within 3 percent.

Modules 1-3 are simplified linearised boundary-layer, land and radiation physics for the
inner loop only; they are not adjoints of the hrrrv5 boundary-layer, land-surface or radiation
schemes. The forecast runs the full hrrrv5 suite.

All custom CUDA RawKernels are FP32 (checked: 0 .f64 PTX instructions).
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, Mapping, Optional, Tuple

import cupy as cp
import numpy as np

from ..det_scatter import edge_cell_transpose

# Exact MPAS-A constants (never 0.608 for theta_m)
RD_F32 = np.float32(287.0)
CP_F32 = np.float32(1004.5)
RV_F32 = np.float32(461.6)
RVORD_F32 = np.float32(461.6 / 287.0)
P0_F32 = np.float32(1.0e5)
RCP_F32 = np.float32(287.0 / 1004.5)
G_F32 = np.float32(9.80665)
LV_F32 = np.float32(2.5e6)
SIGMA_SB_F32 = np.float32(5.670374e-8)

K_PBL_MAX = 28  # Covers ~9 m to ~3.25 km AGL on 59-level hrrrv5 mesh (in-register Thomas)


def verify_zero_f64_ptx(src: str, name: str, options: Tuple[str, ...] = ("--std=c++11",)) -> Dict[str, Any]:
    """Compile CUDA source to PTX via CuPy NVRTC and assert zero .f64 instructions."""
    try:
        res = cp.cuda.compiler.compile_using_nvrtc(src, options=options, ptx=True)
    except TypeError:
        res = cp.cuda.compiler.compile_using_nvrtc(src, options=options)
    if hasattr(res, "ptx"):
        ptx = res.ptx
    elif isinstance(res, tuple):
        ptx = res[0]
    else:
        ptx = res
    ptx_str = ptx.decode("utf-8", errors="replace") if isinstance(ptx, (bytes, bytearray)) else str(ptx)
    if ".version" not in ptx_str and ".target" not in ptx_str:
        # Fallback: direct nvrtc call to guarantee real PTX text inspection
        from cupy.cuda import nvrtc as _nvrtc
        prog = _nvrtc.createProgram(src, f"{name}.cu", (), ())
        try:
            _nvrtc.compileProgram(prog, list(options) + [f"--gpu-architecture=compute_{cp.cuda.Device().compute_capability}"])
            ptx_str = _nvrtc.getPTX(prog).decode("utf-8", errors="replace")
        finally:
            _nvrtc.destroyProgram(prog)
    f64_lines = [
        ln.strip() for ln in ptx_str.splitlines()
        if ".f64" in ln and not ln.strip().startswith("//")
    ]
    if f64_lines:
        raise RuntimeError(
            f"FP64 PTX violation in {name}: found {len(f64_lines)} .f64 lines, first={f64_lines[0]!r}"
        )
    return {
        "kernel_module": name,
        "f64_ptx_count": 0,
        "ptx_bytes": len(ptx_str),
        "ptx_verified_text": (".version" in ptx_str or ".target" in ptx_str),
    }


# =============================================================================
# 1. Cloud-interactive SW/LW radiation (pure FP32 CUDA FWD + exact adjoint)
# =============================================================================

_RAD_CUDA_SRC = r"""
#define NZ_MAX 64

__device__ __forceinline__ float sp_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return x;
    if (z < -20.0f) return 0.0f;
    return beta * log1pf(expf(z));
}

__device__ __forceinline__ float dsp_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return 1.0f;
    if (z < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

// Water seen by the radiation: sp_f32 of width 1e-6 kg/kg less its value at none (1e-6 ln 2); the slope is dsp_f32's.
// THE BREAKAGE THIS PREVENTS: that value, 6.9e-7 kg/kg of each of four kinds in every layer, was a cloud of optical depth 1.6
// in every cloudless column: 743 W/m2 of sun at the ground at midday where the forecast has 948.
__device__ __forceinline__ float cloud_f32(float q) {
    return sp_f32(q, 1.0e-6f) - 6.9314718e-7f;
}

extern "C" __global__ void rad_swlw_fwd_f32(
    const int nz, const int nCells, const float dt,
    const float* __restrict__ theta_in,
    const float* __restrict__ qv,
    const float* __restrict__ qc,
    const float* __restrict__ qi,
    const float* __restrict__ qs,
    const float* __restrict__ qg,
    const float* __restrict__ rho,
    const float* __restrict__ exner,
    const float* __restrict__ dz,
    const float* __restrict__ dp,
    const float* __restrict__ tskin,
    const float* __restrict__ cosz,
    const float* __restrict__ keep_mask,
    const int stride_c,
    float* __restrict__ theta_out,
    float* __restrict__ sw_down_sfc,
    float* __restrict__ lw_down_sfc
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < nz; ++k) {
            theta_out[k * stride_c + c] = theta_in[k * stride_c + c];
        }
        sw_down_sfc[c] = 0.0f;
        lw_down_sfc[c] = 350.0f;
        return;
    }

    const float SIGMA = 5.670374e-8f;
    const float CP = 1004.5f;
    const float S0 = 1361.0f;
    const float EMISS_SFC = 0.97f;
    const float K_LIQ = 145.0f;
    const float K_ICE = 55.0f;
    const float K_WV_LW = 0.085f;
    const float K_CO2_LW = 0.22f;
    const float LIM_RAD = 0.015f;

    const float mu = sp_f32(cosz[c], 0.03f);

    float tau[NZ_MAX];
    float eps[NZ_MAX];
    float B[NZ_MAX];
    float fd[NZ_MAX + 1];
    float fu[NZ_MAX + 1];
    float sw_abs_w[NZ_MAX];

    float tau_tot = 0.0f;
    float pwv = 0.0f;
    float sw_w_tot = 0.0f;

    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float rdz = r * dz_k;
        const float qv_k = sp_f32(qv[idx], 1.0e-6f);
        const float qc_k = cloud_f32(qc[idx]);
        const float qi_k = cloud_f32(qi[idx]);
        const float qs_k = cloud_f32(qs[idx]);
        const float qg_k = cloud_f32(qg[idx]);

        const float tk = K_LIQ * rdz * qc_k + K_ICE * rdz * (qi_k + 0.35f * qs_k + 0.15f * qg_k);
        tau[k] = tk;
        tau_tot += tk;
        const float wv_path = rdz * qv_k;
        pwv += wv_path;
        const float sw_w = 0.012f * wv_path + 0.015f * tk;
        sw_abs_w[k] = sw_w;
        sw_w_tot += sw_w;

        const float od_lw = K_WV_LW * wv_path + 0.65f * tk + K_CO2_LW * fmaxf(1.0f, dp[idx]) * 1.0e-5f;
        eps[k] = 1.0f - expf(-fminf(od_lw, 25.0f));

        const float T_k = fmaxf(150.0f, fminf(360.0f, theta_in[idx] * exner[idx]));
        const float T2 = T_k * T_k;
        B[k] = SIGMA * T2 * T2;
    }

    fd[nz] = 0.0f;
    for (int k = nz - 1; k >= 0; --k) {
        fd[k] = (1.0f - eps[k]) * fd[k + 1] + eps[k] * B[k];
    }
    const float lw_sfc = fd[0];
    lw_down_sfc[c] = lw_sfc;

    const float Ts = fmaxf(200.0f, fminf(360.0f, tskin[c]));
    const float Ts2 = Ts * Ts;
    const float B_sfc = SIGMA * Ts2 * Ts2;
    fu[0] = EMISS_SFC * B_sfc + (1.0f - EMISS_SFC) * lw_sfc;
    for (int k = 0; k < nz; ++k) {
        fu[k + 1] = (1.0f - eps[k]) * fu[k] + eps[k] * B[k];
    }

    const float pwv_cm = pwv * 0.1f;
    const float t_clr = 0.78f * expf(-0.08f / (mu + 0.08f) - 0.035f * powf(pwv_cm + 0.05f, 0.30f));
    const float t_cld = 1.0f / (1.0f + 0.13f * tau_tot / (mu + 0.15f));
    const float sw_toa = S0 * mu;
    sw_down_sfc[c] = sw_toa * t_clr * t_cld;

    const float sw_atm_abs = sw_toa * (1.0f - t_clr) * 0.45f * (1.0f - expf(-sw_w_tot));
    const float inv_sw_w = 1.0f / (sw_w_tot + 1.0e-5f);

    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float ex_k = fmaxf(0.1f, exner[idx]);
        const float net_lw_k = (fd[k + 1] - fd[k]) - (fu[k + 1] - fu[k]);
        const float abs_sw_k = sw_atm_abs * (sw_abs_w[k] * inv_sw_w);
        const float raw_rate = (net_lw_k + abs_sw_k) / (r * CP * ex_k * dz_k);
        const float rate = LIM_RAD * tanhf(raw_rate / LIM_RAD);
        theta_out[idx] = theta_in[idx] + dt * rate;
    }
}

extern "C" __global__ void rad_swlw_ad_f32(
    const int nz, const int nCells, const float dt,
    const float* __restrict__ theta_in,
    const float* __restrict__ qv,
    const float* __restrict__ qc,
    const float* __restrict__ qi,
    const float* __restrict__ qs,
    const float* __restrict__ qg,
    const float* __restrict__ rho,
    const float* __restrict__ exner,
    const float* __restrict__ dz,
    const float* __restrict__ dp,
    const float* __restrict__ tskin,
    const float* __restrict__ cosz,
    const float* __restrict__ keep_mask,
    const int stride_c,
    const float* __restrict__ a_theta_out,
    const float* __restrict__ a_sw_down_sfc,
    const float* __restrict__ a_lw_down_sfc,
    float* __restrict__ a_theta_in,
    float* __restrict__ a_qv,
    float* __restrict__ a_qc,
    float* __restrict__ a_qi,
    float* __restrict__ a_qs,
    float* __restrict__ a_qg,
    float* __restrict__ a_tskin,
    float* __restrict__ a_rho,
    float* __restrict__ a_exner,
    float* __restrict__ a_dp
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < nz; ++k) {
            const int idx = k * stride_c + c;
            a_theta_in[idx] += a_theta_out[idx];
        }
        return;
    }

    const float SIGMA = 5.670374e-8f;
    const float CP = 1004.5f;
    const float S0 = 1361.0f;
    const float EMISS_SFC = 0.97f;
    const float K_LIQ = 145.0f;
    const float K_ICE = 55.0f;
    const float K_WV_LW = 0.085f;
    const float K_CO2_LW = 0.22f;
    const float LIM_RAD = 0.015f;

    const float mu = sp_f32(cosz[c], 0.03f);

    float tau[NZ_MAX];
    float od_lw_arr[NZ_MAX];
    float eps[NZ_MAX];
    float B[NZ_MAX];
    float T_arr[NZ_MAX];
    float fd[NZ_MAX + 1];
    float fu[NZ_MAX + 1];
    float sw_abs_w[NZ_MAX];

    float tau_tot = 0.0f;
    float pwv = 0.0f;
    float sw_w_tot = 0.0f;

    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float rdz = r * dz_k;
        const float qv_k = sp_f32(qv[idx], 1.0e-6f);
        const float qc_k = cloud_f32(qc[idx]);
        const float qi_k = cloud_f32(qi[idx]);
        const float qs_k = cloud_f32(qs[idx]);
        const float qg_k = cloud_f32(qg[idx]);

        const float tk = K_LIQ * rdz * qc_k + K_ICE * rdz * (qi_k + 0.35f * qs_k + 0.15f * qg_k);
        tau[k] = tk;
        tau_tot += tk;
        const float wv_path = rdz * qv_k;
        pwv += wv_path;
        const float sw_w = 0.012f * wv_path + 0.015f * tk;
        sw_abs_w[k] = sw_w;
        sw_w_tot += sw_w;

        const float od_lw = K_WV_LW * wv_path + 0.65f * tk + K_CO2_LW * fmaxf(1.0f, dp[idx]) * 1.0e-5f;
        od_lw_arr[k] = od_lw;
        eps[k] = 1.0f - expf(-fminf(od_lw, 25.0f));

        const float T_raw = theta_in[idx] * exner[idx];
        const float T_k = fmaxf(150.0f, fminf(360.0f, T_raw));
        T_arr[k] = T_k;
        const float T2 = T_k * T_k;
        B[k] = SIGMA * T2 * T2;
    }

    fd[nz] = 0.0f;
    for (int k = nz - 1; k >= 0; --k) {
        fd[k] = (1.0f - eps[k]) * fd[k + 1] + eps[k] * B[k];
    }
    const float lw_sfc = fd[0];

    const float Ts_raw = tskin[c];
    const float Ts = fmaxf(200.0f, fminf(360.0f, Ts_raw));
    const float Ts2 = Ts * Ts;
    const float B_sfc = SIGMA * Ts2 * Ts2;
    fu[0] = EMISS_SFC * B_sfc + (1.0f - EMISS_SFC) * lw_sfc;
    for (int k = 0; k < nz; ++k) {
        fu[k + 1] = (1.0f - eps[k]) * fu[k] + eps[k] * B[k];
    }

    const float pwv_cm = pwv * 0.1f;
    const float t_clr = 0.78f * expf(-0.08f / (mu + 0.08f) - 0.035f * powf(pwv_cm + 0.05f, 0.30f));
    const float denom_cld = 1.0f + 0.13f * tau_tot / (mu + 0.15f);
    const float t_cld = 1.0f / denom_cld;
    const float sw_toa = S0 * mu;
    const float exp_sw = expf(-sw_w_tot);
    const float sw_atm_abs = sw_toa * (1.0f - t_clr) * 0.45f * (1.0f - exp_sw);
    const float inv_sw_w = 1.0f / (sw_w_tot + 1.0e-5f);

    float a_fd[NZ_MAX + 1];
    float a_fu[NZ_MAX + 1];
    float a_eps[NZ_MAX];
    float a_B[NZ_MAX];
    float a_sw_w[NZ_MAX];
    for (int k = 0; k <= nz; ++k) { a_fd[k] = 0.0f; a_fu[k] = 0.0f; }
    for (int k = 0; k < nz; ++k) { a_eps[k] = 0.0f; a_B[k] = 0.0f; a_sw_w[k] = 0.0f; }

    float a_sw_atm_abs = 0.0f;
    float a_sw_w_tot = 0.0f;

    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float ex_k = fmaxf(0.1f, exner[idx]);
        const float net_lw_k = (fd[k + 1] - fd[k]) - (fu[k + 1] - fu[k]);
        const float frac = sw_abs_w[k] * inv_sw_w;
        const float abs_sw_k = sw_atm_abs * frac;
        const float denom_h = r * CP * ex_k * dz_k;
        const float raw_rate = (net_lw_k + abs_sw_k) / denom_h;
        const float th_val = tanhf(raw_rate / LIM_RAD);
        const float sech2 = 1.0f - th_val * th_val;

        const float a_th_o = a_theta_out[idx];
        a_theta_in[idx] += a_th_o;
        const float a_raw = a_th_o * dt * sech2 / denom_h;

        // Heating divides by rho * Cp * Exner * thickness.
        if (rho[idx] > 1.0e-5f) a_rho[idx] -= a_raw * raw_rate * CP * ex_k * dz_k;
        if (exner[idx] > 0.1f) a_exner[idx] -= a_raw * raw_rate * r * CP * dz_k;
        a_fd[k + 1] += a_raw;
        a_fd[k]     -= a_raw;
        a_fu[k + 1] -= a_raw;
        a_fu[k]     += a_raw;

        a_sw_atm_abs += a_raw * frac;
        a_sw_w[k]    += a_raw * sw_atm_abs * inv_sw_w;
        a_sw_w_tot   -= a_raw * sw_atm_abs * frac * inv_sw_w;
    }

    float a_t_clr = a_sw_down_sfc[c] * sw_toa * t_cld - a_sw_atm_abs * sw_toa * 0.45f * (1.0f - exp_sw);
    float a_t_cld = a_sw_down_sfc[c] * sw_toa * t_clr;
    a_sw_w_tot   += a_sw_atm_abs * sw_toa * (1.0f - t_clr) * 0.45f * exp_sw;

    const float a_tau_tot = a_t_cld * (-t_cld * t_cld * 0.13f / (mu + 0.15f));
    const float a_pwv = a_t_clr * t_clr * (-0.035f * 0.30f * powf(pwv_cm + 0.05f, -0.70f) * 0.1f);

    for (int k = nz - 1; k >= 0; --k) {
        const float af = a_fu[k + 1];
        a_fu[k]  += af * (1.0f - eps[k]);
        a_eps[k] += af * (B[k] - fu[k]);
        a_B[k]   += af * eps[k];
    }
    const float a_B_sfc = a_fu[0] * EMISS_SFC;
    const float Ts_in_bounds = (Ts_raw > 200.0f && Ts_raw < 360.0f) ? 1.0f : 0.0f;
    a_tskin[c] += a_B_sfc * (4.0f * SIGMA * Ts2 * Ts) * Ts_in_bounds;
    a_fd[0] += a_fu[0] * (1.0f - EMISS_SFC) + a_lw_down_sfc[c];

    for (int k = 0; k < nz; ++k) {
        const float af = a_fd[k];
        a_fd[k + 1] += af * (1.0f - eps[k]);
        a_eps[k]    += af * (B[k] - fd[k + 1]);
        a_B[k]      += af * eps[k];
    }

    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float rdz = r * dz_k;

        const float T_raw = theta_in[idx] * exner[idx];
        const float T_in_b = (T_raw > 150.0f && T_raw < 360.0f) ? 1.0f : 0.0f;
        const float Tk = T_arr[k];
        a_theta_in[idx] += a_B[k] * (4.0f * SIGMA * Tk * Tk * Tk) * exner[idx] * T_in_b;

        a_exner[idx] += a_B[k] * (4.0f * SIGMA * Tk * Tk * Tk) * theta_in[idx] * T_in_b;
        const float od_in_b = (od_lw_arr[k] < 25.0f) ? 1.0f : 0.0f;
        const float a_od_lw = a_eps[k] * (1.0f - eps[k]) * od_in_b;

        const float a_sw_wk = a_sw_w[k] + a_sw_w_tot;
        const float a_wv_path = a_pwv + a_od_lw * K_WV_LW + a_sw_wk * 0.012f;
        const float a_tk      = a_tau_tot + a_od_lw * 0.65f + a_sw_wk * 0.015f;

        if (dp[idx] > 1.0f) a_dp[idx] += a_od_lw * K_CO2_LW * 1.0e-5f;
        if (rho[idx] > 1.0e-5f) {
            a_rho[idx] += (a_wv_path * rdz * sp_f32(qv[idx], 1.0e-6f) + a_tk * tau[k]) / r;
        }
        a_qv[idx] += a_wv_path * rdz * dsp_f32(qv[idx], 1.0e-6f);
        a_qc[idx] += a_tk * K_LIQ * rdz * dsp_f32(qc[idx], 1.0e-6f);
        a_qi[idx] += a_tk * K_ICE * rdz * dsp_f32(qi[idx], 1.0e-6f);
        a_qs[idx] += a_tk * K_ICE * 0.35f * rdz * dsp_f32(qs[idx], 1.0e-6f);
        a_qg[idx] += a_tk * K_ICE * 0.15f * rdz * dsp_f32(qg[idx], 1.0e-6f);
    }
}
"""


# =============================================================================
# 2. MYNN-aligned implicit tridiagonal PBL + Monin-Obukhov surface layer
#    (pure FP32 CUDA FWD + exact analytical reverse-mode adjoint)
# =============================================================================

_PBL_CUDA_SRC = r"""
#define KPBL 28
// Louis (1979), unstable air: F = 1 - b Ri / (1 + C* b a^2 sqrt(z/z0 |Ri|)), b = 9.4, C* = 7.4 for wind and 5.3 for heat.
// Breakage prevented: without b below the line the ground held 2 to 10 m/s of wind 1.3 to 2 times too hard over ground 5 to
// 10 K warmer than the air, and gave the air 1.2 to 2 times the heat.
#define LOUIS_CM (9.4f * 7.4f)
#define LOUIS_CH (9.4f * 5.3f)

__device__ __forceinline__ float sp_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return x;
    if (z < -20.0f) return 0.0f;
    return beta * log1pf(expf(z));
}

__device__ __forceinline__ float dsp_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return 1.0f;
    if (z < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float sig_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float sclip_f32(float x, float lo, float hi) {
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    return mid + half * tanhf((x - mid) / half);
}

__device__ __forceinline__ float dsclip_f32(float x, float lo, float hi) {
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    const float t = tanhf((x - mid) / half);
    return 1.0f - t * t;
}

__device__ __forceinline__ void qvs_val_deriv_f32(float T, float p, float &qvs, float &dqvs_dT) {
    const float Tc = sclip_f32(T - 273.15f, -70.0f, 55.0f);
    const float dTc_dT = dsclip_f32(T - 273.15f, -70.0f, 55.0f);
    const float den = Tc + 243.5f;
    const float es = 611.2f * expf(17.67f * Tc / den);
    const float des_dTc = es * (17.67f * 243.5f / (den * den));
    const float p_eff = fmaxf(p - 0.378f * es, 1000.0f);
    const float p_in = ((p - 0.378f * es) > 1000.0f) ? 1.0f : 0.0f;
    qvs = 0.622f * es / p_eff;
    const float dq_des = 0.622f * (p_eff + 0.378f * es * p_in) / (p_eff * p_eff);
    dqvs_dT = dq_des * des_dTc * dTc_dT;
}

struct SfcMOState {
    float c_drag;
    float chv;
    float theta_s;
    float q_sat_s;
    float beta_q;
    float h_kin;
    float alpha_2h;
    float alpha_10m;
    float t2m;
    float q2m;
    float u10;
    float v10;
    float u0, v0, th0, qv0, ts, ex0, ex_sfc, p_sfc, z1, z0;
    float V1, tv0, tvs, ri_raw, ri_eff, wu, rm, rp, fm_u, fh_u, fm_s, fh_s, fm, fh, cdn, chn;
    float dqsat_dTs;
    float a2_base, phi2_raw;
};

__device__ __forceinline__ SfcMOState eval_sfc_mo_f32(
    float u0, float v0, float th0, float qv0, float ts,
    float rho0, float p0_lev, float ex0, float z1, float z0,
    float smois0, float vegfra, float landmask
) {
    SfcMOState s;
    s.u0 = u0; s.v0 = v0; s.th0 = th0; s.qv0 = qv0; s.ts = ts;
    s.ex0 = ex0; s.z1 = z1; s.z0 = z0;

    const float G = 9.80665f;
    const float KAPPA = 0.40f;
    const float P0 = 1.0e5f;
    const float RCP = 287.0f / 1004.5f;

    s.p_sfc = fmaxf(50000.0f, p0_lev + rho0 * G * z1);
    s.ex_sfc = powf(s.p_sfc / P0, RCP);
    s.theta_s = ts / s.ex_sfc;

    qvs_val_deriv_f32(ts, s.p_sfc, s.q_sat_s, s.dqsat_dTs);

    const float sm_eff = sclip_f32((smois0 - 0.04f) / 0.36f, 0.02f, 1.0f);
    const float beta_land = 0.12f + 0.78f * sm_eff * (0.65f + 0.35f * vegfra);
    s.beta_q = (landmask > 0.5f) ? beta_land : 1.0f;

    s.V1 = sqrtf(u0 * u0 + v0 * v0 + 0.25f);
    s.tv0 = th0 * (1.0f + 0.608f * qv0);
    const float q_sfc_eff = s.beta_q * s.q_sat_s + (1.0f - s.beta_q) * qv0;
    s.tvs = s.theta_s * (1.0f + 0.608f * q_sfc_eff);

    const float z0h = 0.1f * z0;
    const float ln_m = logf((z1 + z0) / z0);
    const float ln_h = logf((z1 + z0h) / z0h);
    s.cdn = (KAPPA * KAPPA) / (ln_m * ln_m);
    s.chn = (KAPPA * KAPPA) / (ln_m * ln_h);

    s.ri_raw = (G * z1 / fmaxf(200.0f, s.tv0)) * (s.tv0 - s.tvs) / (s.V1 * s.V1);
    s.ri_eff = sclip_f32(s.ri_raw, -5.0f, 2.0f);

    s.wu = sig_f32(-s.ri_eff / 0.08f);
    s.rm = sp_f32(-s.ri_eff, 0.05f);
    s.rp = sp_f32( s.ri_eff, 0.05f);

    const float zrat = sqrtf(fmaxf(1.0f, z1 / z0));
    const float sq_rm = sqrtf(s.rm + 1.0e-4f);
    s.fm_u = 1.0f + (9.4f * s.rm) / (1.0f + LOUIS_CM * s.cdn * zrat * sq_rm);
    s.fh_u = 1.0f + (9.4f * s.rm) / (1.0f + LOUIS_CH * s.chn * zrat * sq_rm);

    const float denom_s = 1.0f + 4.7f * s.rp;
    s.fm_s = 1.0f / (denom_s * denom_s);
    s.fh_s = s.fm_s;

    s.fm = 0.05f + sp_f32(s.wu * s.fm_u + (1.0f - s.wu) * s.fm_s - 0.05f, 0.02f);
    s.fh = 0.05f + sp_f32(s.wu * s.fh_u + (1.0f - s.wu) * s.fh_s - 0.05f, 0.02f);

    s.c_drag = s.cdn * s.fm * s.V1;
    s.chv    = s.chn * s.fh * s.V1;
    s.h_kin  = s.chv * (s.theta_s - th0);

    s.a2_base = logf((2.0f + z0h) / z0h) / ln_h;
    s.phi2_raw = s.a2_base + 0.12f * tanhf(-s.ri_eff * 2.5f);
    s.alpha_2h = sclip_f32(s.phi2_raw, 0.25f, 0.92f);
    const float Ta = th0 * ex0;
    s.t2m = ts + s.alpha_2h * (Ta - ts);
    s.q2m = q_sfc_eff + s.alpha_2h * (qv0 - q_sfc_eff);

    const float a10_raw = logf((10.0f + z0) / z0) / ln_m;
    s.alpha_10m = sclip_f32(a10_raw, 0.60f, 1.05f);
    s.u10 = s.alpha_10m * u0;
    s.v10 = s.alpha_10m * v0;
    return s;
}

__device__ __forceinline__ float adj_sfc_mo_f32(
    const SfcMOState &s,
    float a_c_drag, float a_chv, float a_theta_s, float a_q_sat_s, float a_h_kin,
    float a_t2m, float a_q2m, float a_u10, float a_v10,
    float &a_u0, float &a_v0, float &a_th0, float &a_qv0, float &a_ts
) {
    const float G = 9.80665f;
    const float Ta = s.th0 * s.ex0;
    const float q_sfc_eff = s.beta_q * s.q_sat_s + (1.0f - s.beta_q) * s.qv0;

    a_u0 += a_u10 * s.alpha_10m;
    a_v0 += a_v10 * s.alpha_10m;

    float a_alpha2 = a_t2m * (Ta - s.ts) + a_q2m * (s.qv0 - q_sfc_eff);
    a_ts  += a_t2m * (1.0f - s.alpha_2h);
    a_th0 += a_t2m * s.alpha_2h * s.ex0;

    const float a_qsfc = a_q2m * (1.0f - s.alpha_2h);
    a_qv0 += a_q2m * s.alpha_2h + a_qsfc * (1.0f - s.beta_q);
    a_q_sat_s += a_qsfc * s.beta_q;

    const float d_clip_a2 = dsclip_f32(s.phi2_raw, 0.25f, 0.92f);
    const float t_ri = tanhf(-s.ri_eff * 2.5f);
    float a_ri_eff = a_alpha2 * d_clip_a2 * 0.12f * (1.0f - t_ri * t_ri) * (-2.5f);

    a_chv     += a_h_kin * (s.theta_s - s.th0);
    a_theta_s += a_h_kin * s.chv;
    a_th0     -= a_h_kin * s.chv;

    float a_fm = a_c_drag * s.cdn * s.V1;
    float a_fh = a_chv    * s.chn * s.V1;
    float a_V1 = a_c_drag * s.cdn * s.fm + a_chv * s.chn * s.fh;

    const float raw_fm = s.wu * s.fm_u + (1.0f - s.wu) * s.fm_s - 0.05f;
    const float raw_fh = s.wu * s.fh_u + (1.0f - s.wu) * s.fh_s - 0.05f;
    const float a_raw_fm = a_fm * dsp_f32(raw_fm, 0.02f);
    const float a_raw_fh = a_fh * dsp_f32(raw_fh, 0.02f);

    float a_wu   = a_raw_fm * (s.fm_u - s.fm_s) + a_raw_fh * (s.fh_u - s.fh_s);
    float a_fm_u = a_raw_fm * s.wu;
    float a_fh_u = a_raw_fh * s.wu;
    float a_fm_s = a_raw_fm * (1.0f - s.wu);
    float a_fh_s = a_raw_fh * (1.0f - s.wu);

    const float denom_s = 1.0f + 4.7f * s.rp;
    float a_rp = (a_fm_s + a_fh_s) * (-2.0f * 4.7f / (denom_s * denom_s * denom_s));

    const float zrat = sqrtf(fmaxf(1.0f, s.z1 / s.z0));
    const float sq_rm = sqrtf(s.rm + 1.0e-4f);
    const float dsq_drm = 0.5f / sq_rm;
    const float dm = 1.0f + LOUIS_CM * s.cdn * zrat * sq_rm;
    const float dh = 1.0f + LOUIS_CH * s.chn * zrat * sq_rm;
    const float dfmu_drm = (9.4f * dm - 9.4f * s.rm * LOUIS_CM * s.cdn * zrat * dsq_drm) / (dm * dm);
    const float dfhu_drm = (9.4f * dh - 9.4f * s.rm * LOUIS_CH * s.chn * zrat * dsq_drm) / (dh * dh);
    float a_rm = a_fm_u * dfmu_drm + a_fh_u * dfhu_drm;

    a_ri_eff += a_wu * s.wu * (1.0f - s.wu) * (-1.0f / 0.08f);
    a_ri_eff += a_rm * dsp_f32(-s.ri_eff, 0.05f) * (-1.0f);
    a_ri_eff += a_rp * dsp_f32( s.ri_eff, 0.05f);

    const float a_ri_raw = a_ri_eff * dsclip_f32(s.ri_raw, -5.0f, 2.0f);

    const float tv0_c = fmaxf(200.0f, s.tv0);
    const float tv0_gt = (s.tv0 > 200.0f) ? 1.0f : 0.0f;
    const float inv_v2 = 1.0f / (s.V1 * s.V1);
    const float fac = G * s.z1 * inv_v2;
    a_V1 += a_ri_raw * (-2.0f * s.ri_raw / s.V1);
    float a_tv0 = a_ri_raw * fac * (1.0f / tv0_c - tv0_gt * (s.tv0 - s.tvs) / (tv0_c * tv0_c));
    float a_tvs = a_ri_raw * (-fac / tv0_c);

    a_theta_s += a_tvs * (1.0f + 0.608f * q_sfc_eff);
    const float a_qsfc_ri = a_tvs * s.theta_s * 0.608f;
    a_q_sat_s += a_qsfc_ri * s.beta_q;
    a_qv0     += a_qsfc_ri * (1.0f - s.beta_q);

    a_th0 += a_tv0 * (1.0f + 0.608f * s.qv0);
    a_qv0 += a_tv0 * s.th0 * 0.608f;

    a_u0 += a_V1 * (s.u0 / s.V1);
    a_v0 += a_V1 * (s.v0 / s.V1);

    a_ts += a_theta_s / s.ex_sfc + a_q_sat_s * s.dqsat_dTs;

    // Both mixing and surface observations recover pressure from the state.
    if (s.p_sfc <= 50000.0f) return 0.0f;
    const float Tc = sclip_f32(s.ts - 273.15f, -70.0f, 55.0f);
    const float es = 611.2f * expf(17.67f * Tc / (Tc + 243.5f));
    const float den = s.p_sfc - 0.378f * es;
    const float dq_dp = den > 1000.0f ? -s.q_sat_s / den : 0.0f;
    return a_q_sat_s * dq_dp - a_theta_s * s.theta_s * (287.0f / 1004.5f) / s.p_sfc;
}

__device__ __forceinline__ void eval_k_profile_f32(
    const int K, const float* u, const float* v, const float* th, const float* qv,
    const float* z_mid, const float h_kin,
    float* Km, float* Kh,
    float* S2_out, float* Ri_out, float* Kloc_m_raw, float* Kloc_h_raw, float* Knl_out, float &wstar_out, float &hpbl_out
) {
    const float G = 9.80665f;
    const float KAPPA = 0.40f;
    const float L_INF = 120.0f;
    const float K_MAX = 220.0f;
    const float K_BG = 0.15f;

    const float h_pos = sp_f32(h_kin, 0.01f);
    const float hpbl = 400.0f + 1200.0f * tanhf(h_pos / 0.15f);
    hpbl_out = hpbl;
    const float wstar = powf((G / 300.0f) * h_pos * hpbl + 1.0e-4f, 1.0f / 3.0f);
    wstar_out = wstar;

    for (int k = 0; k < K - 1; ++k) {
        const float dz_if = fmaxf(5.0f, z_mid[k + 1] - z_mid[k]);
        const float inv_dz = 1.0f / dz_if;
        const float du = (u[k + 1] - u[k]) * inv_dz;
        const float dv = (v[k + 1] - v[k]) * inv_dz;
        const float S2 = du * du + dv * dv + 1.0e-4f;
        const float tv_k = th[k] * (1.0f + 0.608f * qv[k]);
        const float tv_p = th[k + 1] * (1.0f + 0.608f * qv[k + 1]);
        const float tv_m = fmaxf(200.0f, 0.5f * (tv_k + tv_p));
        const float N2 = (G / tv_m) * (tv_p - tv_k) * inv_dz;
        const float Ri = sclip_f32(N2 / S2, -5.0f, 3.0f);
        S2_out[k] = S2;
        Ri_out[k] = Ri;

        const float z_if = 0.5f * (z_mid[k] + z_mid[k + 1]);
        const float lk = (KAPPA * z_if) / (1.0f + (KAPPA * z_if) / L_INF);
        const float base = lk * lk * sqrtf(S2);

        const float wu = sig_f32(-Ri / 0.10f);
        const float rm = sp_f32(-Ri, 0.05f);
        const float rp = sp_f32( Ri, 0.05f);
        const float fm = wu * (1.0f + 6.0f * rm / (1.0f + 2.0f * sqrtf(rm + 1.0e-4f)))
                       + (1.0f - wu) / ((1.0f + 5.0f * rp) * (1.0f + 5.0f * rp));
        const float fh = wu * (1.0f + 8.0f * rm / (1.0f + 2.0f * sqrtf(rm + 1.0e-4f)))
                       + (1.0f - wu) / ((1.0f + 5.0f * rp) * (1.0f + 5.0f * rp));

        Kloc_m_raw[k] = base * fm;
        Kloc_h_raw[k] = base * fh;

        const float eta = z_if / hpbl;
        const float one_m_eta = sp_f32(1.0f - eta, 0.08f);
        const float knl = 0.65f * KAPPA * wstar * z_if * (one_m_eta * one_m_eta) * sig_f32((1.05f - eta) / 0.08f);
        Knl_out[k] = knl;

        Km[k] = K_BG + K_MAX * tanhf((Kloc_m_raw[k] + 0.75f * knl) / K_MAX);
        Kh[k] = K_BG + K_MAX * tanhf((Kloc_h_raw[k] + knl) / K_MAX);
    }
}

// NVIDIA NVRTC 12.9 (nvidia-cuda-nvrtc-cu12==12.9.86) silently miscompiles pbl_sfclay_fwd_f32
// on Blackwell sm_120 when thomas_fwd_f32 is __forceinline__ (dv=1e9, th=-51); __noinline__
// matches -O0 to 6 digits and passes the AD dot test (rel_err=6.29e-4).
__device__ __noinline__ void thomas_fwd_f32(
    const int K, const float* a, const float* b, const float* c, const float* r, float* y
) {
    float cp_t[KPBL];
    float dp_t[KPBL];
    float inv0 = 1.0f / b[0];
    cp_t[0] = c[0] * inv0;
    dp_t[0] = r[0] * inv0;
    for (int k = 1; k < K; ++k) {
        float inv = 1.0f / (b[k] - a[k] * cp_t[k - 1]);
        cp_t[k] = c[k] * inv;
        dp_t[k] = (r[k] - a[k] * dp_t[k - 1]) * inv;
    }
    y[K - 1] = dp_t[K - 1];
    for (int k = K - 2; k >= 0; --k) {
        y[k] = dp_t[k] - cp_t[k] * y[k + 1];
    }
}

__device__ __noinline__ void thomas_adj_f32(
    const int K, const float* a, const float* b, const float* c, const float* ybar, float* lam
) {
    float aT[KPBL], cT[KPBL];
    aT[0] = 0.0f;
    for (int k = 1; k < K; ++k) aT[k] = c[k - 1];
    for (int k = 0; k < K - 1; ++k) cT[k] = a[k + 1];
    cT[K - 1] = 0.0f;
    thomas_fwd_f32(K, aT, b, cT, ybar, lam);
}

extern "C" __global__ void pbl_sfclay_fwd_f32(
    const int nz, const int nCells, const float dt,
    const float* __restrict__ u_in,
    const float* __restrict__ v_in,
    const float* __restrict__ th_in,
    const float* __restrict__ qv_in,
    const float* __restrict__ rho,
    const float* __restrict__ pres,
    const float* __restrict__ exner,
    const float* __restrict__ z_mid,
    const float* __restrict__ dz,
    const float* __restrict__ tskin,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_arr,
    const float* __restrict__ keep_mask,
    const int stride_c,
    float* __restrict__ du_out,
    float* __restrict__ dv_out,
    float* __restrict__ th_out,
    float* __restrict__ qv_out,
    float* __restrict__ chv_out,
    float* __restrict__ t2m_out,
    float* __restrict__ q2m_out,
    float* __restrict__ u10_out,
    float* __restrict__ v10_out,
    float* __restrict__ km_out,
    float* __restrict__ cdrag_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    const int K = (nz < KPBL) ? nz : KPBL;

    for (int k = K; k < nz; ++k) {
        const int idx = k * stride_c + c;
        du_out[idx] = 0.0f;
        dv_out[idx] = 0.0f;
        th_out[idx] = th_in[idx];
        qv_out[idx] = qv_in[idx];
    }

    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            const int idx = k * stride_c + c;
            du_out[idx] = 0.0f;
            dv_out[idx] = 0.0f;
            th_out[idx] = th_in[idx];
            qv_out[idx] = qv_in[idx];
        }
        for (int k = 0; k < K - 1; ++k) km_out[k * stride_c + c] = 0.0f;
        cdrag_out[c] = 0.0f;
        chv_out[c] = 0.0f;
        t2m_out[c] = th_in[c] * exner[c];
        q2m_out[c] = qv_in[c];
        u10_out[c] = u_in[c];
        v10_out[c] = v_in[c];
        return;
    }

    float u[KPBL], v[KPBL], th[KPBL], qv[KPBL], zm[KPBL], dzk[KPBL];
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        u[k] = u_in[idx];
        v[k] = v_in[idx];
        th[k] = th_in[idx];
        qv[k] = qv_in[idx];
        zm[k] = z_mid[idx];
        dzk[k] = fmaxf(1.0f, dz[idx]);
    }

    SfcMOState sfc = eval_sfc_mo_f32(
        u[0], v[0], th[0], qv[0], tskin[c],
        fmaxf(1.0e-5f, rho[c]), pres[c], exner[c], fmaxf(2.0f, zm[0]), fmaxf(1.0e-4f, z0_arr[c]),
        smois0[c], vegfra[c], landmask[c]
    );
    cdrag_out[c] = sfc.c_drag;
    chv_out[c] = sfc.chv;
    t2m_out[c] = sfc.t2m;
    q2m_out[c] = sfc.q2m;
    u10_out[c] = sfc.u10;
    v10_out[c] = sfc.v10;

    float Km[KPBL], Kh[KPBL], S2[KPBL], Ri[KPBL], Klm[KPBL], Klh[KPBL], Knl[KPBL];
    float wstar = 0.0f, hpbl = 0.0f;
    eval_k_profile_f32(K, u, v, th, qv, zm, sfc.h_kin, Km, Kh, S2, Ri, Klm, Klh, Knl, wstar, hpbl);
    for (int k = 0; k < K - 1; ++k) km_out[k * stride_c + c] = Km[k];

    float am[KPBL], bm[KPBL], cm[KPBL];
    float ah[KPBL], bh[KPBL], ch[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        float fh_dn = 0.0f, fh_up = 0.0f;
        if (k > 0) {
            const float dz_dn = fmaxf(5.0f, zm[k] - zm[k - 1]);
            const float fac = dt / (dzk[k] * dz_dn);
            fm_dn = fac * Km[k - 1];
            fh_dn = fac * Kh[k - 1];
        }
        if (k < K - 1) {
            const float dz_up = fmaxf(5.0f, zm[k + 1] - zm[k]);
            const float fac = dt / (dzk[k] * dz_up);
            fm_up = fac * Km[k];
            fh_up = fac * Kh[k];
        }
        am[k] = -fm_dn;
        cm[k] = -fm_up;
        bm[k] = 1.0f + fm_dn + fm_up;

        ah[k] = -fh_dn;
        ch[k] = -fh_up;
        bh[k] = 1.0f + fh_dn + fh_up;
    }

    const float fac_m0 = dt * sfc.c_drag / dzk[0];
    bm[0] += fac_m0;

    const float fac_h0 = dt * sfc.chv / dzk[0];
    bh[0] += fac_h0;
    float rhs_th[KPBL];
    for (int k = 0; k < K; ++k) rhs_th[k] = th[k];
    rhs_th[0] += fac_h0 * sfc.theta_s;

    float bq[KPBL], rhs_qv[KPBL];
    for (int k = 0; k < K; ++k) { bq[k] = bh[k]; rhs_qv[k] = qv[k]; }
    bq[0] = (bh[0] - fac_h0) + fac_h0 * sfc.beta_q;
    rhs_qv[0] += fac_h0 * sfc.beta_q * sfc.q_sat_s;

    float yu[KPBL], yv[KPBL], yth[KPBL], yqv[KPBL];
    thomas_fwd_f32(K, am, bm, cm, u, yu);
    thomas_fwd_f32(K, am, bm, cm, v, yv);
    thomas_fwd_f32(K, ah, bh, ch, rhs_th, yth);
    thomas_fwd_f32(K, ah, bq, ch, rhs_qv, yqv);

    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        du_out[idx] = yu[k] - u[k];
        dv_out[idx] = yv[k] - v[k];
        th_out[idx] = yth[k];
        qv_out[idx] = yqv[k];
    }
}

extern "C" __global__ void pbl_sfclay_ad_f32(
    const int nz, const int nCells, const float dt,
    const float* __restrict__ u_in,
    const float* __restrict__ v_in,
    const float* __restrict__ th_in,
    const float* __restrict__ qv_in,
    const float* __restrict__ rho,
    const float* __restrict__ pres,
    const float* __restrict__ exner,
    const float* __restrict__ z_mid,
    const float* __restrict__ dz,
    const float* __restrict__ tskin,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_arr,
    const float* __restrict__ keep_mask,
    const int stride_c,
    const float* __restrict__ a_du_out,
    const float* __restrict__ a_dv_out,
    const float* __restrict__ a_th_out,
    const float* __restrict__ a_qv_out,
    const float* __restrict__ a_chv_out,
    const float* __restrict__ a_t2m_out,
    const float* __restrict__ a_q2m_out,
    const float* __restrict__ a_u10_out,
    const float* __restrict__ a_v10_out,
    const float* __restrict__ a_km_ext,
    const float* __restrict__ a_cdrag_ext,
    const int freeze_diff_coeff,
    float* __restrict__ a_u_in,
    float* __restrict__ a_v_in,
    float* __restrict__ a_th_in,
    float* __restrict__ a_qv_in,
    float* __restrict__ a_tskin,
    float* __restrict__ a_rho,
    float* __restrict__ a_pres,
    float* __restrict__ a_exner
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    const int K = (nz < KPBL) ? nz : KPBL;

    for (int k = K; k < nz; ++k) {
        const int idx = k * stride_c + c;
        a_th_in[idx] += a_th_out[idx];
        a_qv_in[idx] += a_qv_out[idx];
    }

    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            const int idx = k * stride_c + c;
            a_th_in[idx] += a_th_out[idx];
            a_qv_in[idx] += a_qv_out[idx];
        }
        a_exner[c] += a_t2m_out[c] * th_in[c];
        a_th_in[c] += a_t2m_out[c] * exner[c];
        a_qv_in[c] += a_q2m_out[c];
        a_u_in[c]  += a_u10_out[c];
        a_v_in[c]  += a_v10_out[c];
        return;
    }

    float u[KPBL], v[KPBL], th[KPBL], qv[KPBL], zm[KPBL], dzk[KPBL];
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        u[k] = u_in[idx];
        v[k] = v_in[idx];
        th[k] = th_in[idx];
        qv[k] = qv_in[idx];
        zm[k] = z_mid[idx];
        dzk[k] = fmaxf(1.0f, dz[idx]);
    }

    SfcMOState sfc = eval_sfc_mo_f32(
        u[0], v[0], th[0], qv[0], tskin[c],
        fmaxf(1.0e-5f, rho[c]), pres[c], exner[c], fmaxf(2.0f, zm[0]), fmaxf(1.0e-4f, z0_arr[c]),
        smois0[c], vegfra[c], landmask[c]
    );

    float Km[KPBL], Kh[KPBL], S2[KPBL], Ri[KPBL], Klm[KPBL], Klh[KPBL], Knl[KPBL];
    float wstar = 0.0f, hpbl = 0.0f;
    eval_k_profile_f32(K, u, v, th, qv, zm, sfc.h_kin, Km, Kh, S2, Ri, Klm, Klh, Knl, wstar, hpbl);

    float am[KPBL], bm[KPBL], cm[KPBL];
    float ah[KPBL], bh[KPBL], ch[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        float fh_dn = 0.0f, fh_up = 0.0f;
        if (k > 0) {
            const float dz_dn = fmaxf(5.0f, zm[k] - zm[k - 1]);
            const float fac = dt / (dzk[k] * dz_dn);
            fm_dn = fac * Km[k - 1];
            fh_dn = fac * Kh[k - 1];
        }
        if (k < K - 1) {
            const float dz_up = fmaxf(5.0f, zm[k + 1] - zm[k]);
            const float fac = dt / (dzk[k] * dz_up);
            fm_up = fac * Km[k];
            fh_up = fac * Kh[k];
        }
        am[k] = -fm_dn; cm[k] = -fm_up; bm[k] = 1.0f + fm_dn + fm_up;
        ah[k] = -fh_dn; ch[k] = -fh_up; bh[k] = 1.0f + fh_dn + fh_up;
    }

    const float fac_m0 = dt * sfc.c_drag / dzk[0];
    bm[0] += fac_m0;
    const float fac_h0 = dt * sfc.chv / dzk[0];
    bh[0] += fac_h0;
    float rhs_th[KPBL];
    for (int k = 0; k < K; ++k) rhs_th[k] = th[k];
    rhs_th[0] += fac_h0 * sfc.theta_s;

    float bq[KPBL], rhs_qv[KPBL];
    for (int k = 0; k < K; ++k) { bq[k] = bh[k]; rhs_qv[k] = qv[k]; }
    bq[0] = (bh[0] - fac_h0) + fac_h0 * sfc.beta_q;
    rhs_qv[0] += fac_h0 * sfc.beta_q * sfc.q_sat_s;

    float yu[KPBL], yv[KPBL], yth[KPBL], yqv[KPBL];
    thomas_fwd_f32(K, am, bm, cm, u, yu);
    thomas_fwd_f32(K, am, bm, cm, v, yv);
    thomas_fwd_f32(K, ah, bh, ch, rhs_th, yth);
    thomas_fwd_f32(K, ah, bq, ch, rhs_qv, yqv);

    float yb_u[KPBL], yb_v[KPBL], yb_th[KPBL], yb_qv[KPBL];
    float au[KPBL], av[KPBL], ath[KPBL], aqv[KPBL];
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        yb_u[k]  = a_du_out[idx];
        yb_v[k]  = a_dv_out[idx];
        yb_th[k] = a_th_out[idx];
        yb_qv[k] = a_qv_out[idx];
        au[k] = -yb_u[k];
        av[k] = -yb_v[k];
        ath[k] = 0.0f;
        aqv[k] = 0.0f;
    }

    float lam_u[KPBL], lam_v[KPBL], lam_th[KPBL], lam_qv[KPBL];
    thomas_adj_f32(K, am, bm, cm, yb_u, lam_u);
    thomas_adj_f32(K, am, bm, cm, yb_v, lam_v);
    thomas_adj_f32(K, ah, bh, ch, yb_th, lam_th);
    thomas_adj_f32(K, ah, bq, ch, yb_qv, lam_qv);

    for (int k = 0; k < K; ++k) {
        au[k]  += lam_u[k];
        av[k]  += lam_v[k];
        ath[k] += lam_th[k];
        aqv[k] += lam_qv[k];
    }

    float a_c_drag  = 0.0f;
    float a_chv     = 0.0f;
    float a_theta_s = lam_th[0] * fac_h0;
    float a_q_sat_s = lam_qv[0] * fac_h0 * sfc.beta_q;
    float a_h_kin   = 0.0f;

    const float G = 9.80665f;
    if (freeze_diff_coeff == 0) {
    float a_Km[KPBL], a_Kh[KPBL];
    for (int k = 0; k < K - 1; ++k) { a_Km[k] = a_km_ext[k * stride_c + c]; a_Kh[k] = 0.0f; }
    a_Km[K - 1] = 0.0f; a_Kh[K - 1] = 0.0f;

    for (int k = 0; k < K; ++k) {
        const float a_bm = -(lam_u[k] * yu[k] + lam_v[k] * yv[k]);
        const float a_bh = -(lam_th[k] * yth[k]);
        const float a_bq = -(lam_qv[k] * yqv[k]);
        if (k > 0) {
            const float dz_dn = fmaxf(5.0f, zm[k] - zm[k - 1]);
            const float fac = dt / (dzk[k] * dz_dn);
            const float a_am = -(lam_u[k] * yu[k - 1] + lam_v[k] * yv[k - 1]);
            const float a_ah = -(lam_th[k] * yth[k - 1] + lam_qv[k] * yqv[k - 1]);
            a_Km[k - 1] += fac * (a_bm - a_am);
            a_Kh[k - 1] += fac * (a_bh + a_bq - a_ah);
        }
        if (k < K - 1) {
            const float dz_up = fmaxf(5.0f, zm[k + 1] - zm[k]);
            const float fac = dt / (dzk[k] * dz_up);
            const float a_cm = -(lam_u[k] * yu[k + 1] + lam_v[k] * yv[k + 1]);
            const float a_ch = -(lam_th[k] * yth[k + 1] + lam_qv[k] * yqv[k + 1]);
            a_Km[k] += fac * (a_bm - a_cm);
            a_Kh[k] += fac * (a_bh + a_bq - a_ch);
        }
    }

    const float a_bm0 = -(lam_u[0] * yu[0] + lam_v[0] * yv[0]);
    const float a_bh0 = -(lam_th[0] * yth[0]);
    const float a_bq0 = -(lam_qv[0] * yqv[0]);

    a_c_drag  = a_cdrag_ext[c] + a_bm0 * (dt / dzk[0]);
    a_chv     = a_chv_out[c]
              + (a_bh0 + lam_th[0] * sfc.theta_s) * (dt / dzk[0])
              + (a_bq0 + lam_qv[0] * sfc.q_sat_s) * (dt * sfc.beta_q / dzk[0]);

    const float KAPPA = 0.40f;
    const float L_INF = 120.0f;
    const float K_MAX = 220.0f;
    const float h_pos = sp_f32(sfc.h_kin, 0.01f);

    float a_wstar = 0.0f;
    float a_hpbl  = 0.0f;

    for (int k = 0; k < K - 1; ++k) {
        const float th_m = tanhf((Klm[k] + 0.75f * Knl[k]) / K_MAX);
        const float th_h = tanhf((Klh[k] + Knl[k]) / K_MAX);
        const float a_klm = a_Km[k] * (1.0f - th_m * th_m);
        const float a_klh = a_Kh[k] * (1.0f - th_h * th_h);
        const float a_knl = 0.75f * a_klm + a_klh;

        const float z_if = 0.5f * (zm[k] + zm[k + 1]);
        const float eta = z_if / hpbl;
        const float ome = sp_f32(1.0f - eta, 0.08f);
        const float dome_deta = -dsp_f32(1.0f - eta, 0.08f);
        const float sig_c = sig_f32((1.05f - eta) / 0.08f);
        const float dsig_deta = sig_c * (1.0f - sig_c) * (-1.0f / 0.08f);

        a_wstar += a_knl * (0.65f * KAPPA * z_if * ome * ome * sig_c);
        const float dknl_deta = 0.65f * KAPPA * wstar * z_if * (2.0f * ome * dome_deta * sig_c + ome * ome * dsig_deta);
        a_hpbl += a_knl * dknl_deta * (-eta / hpbl);

        const float lk = (KAPPA * z_if) / (1.0f + (KAPPA * z_if) / L_INF);
        const float sqS2 = sqrtf(S2[k]);
        const float base = lk * lk * sqS2;

        const float ri = Ri[k];
        const float wu = sig_f32(-ri / 0.10f);
        const float rm = sp_f32(-ri, 0.05f);
        const float rp = sp_f32( ri, 0.05f);
        const float sq_rm = sqrtf(rm + 1.0e-4f);
        const float dm = 1.0f + 2.0f * sq_rm;
        const float fm_u = 1.0f + 6.0f * rm / dm;
        const float fh_u = 1.0f + 8.0f * rm / dm;
        const float ds = 1.0f + 5.0f * rp;
        const float fs = 1.0f / (ds * ds);
        const float fm = wu * fm_u + (1.0f - wu) * fs;
        const float fh = wu * fh_u + (1.0f - wu) * fs;

        const float a_base = a_klm * fm + a_klh * fh;
        const float a_fm = a_klm * base;
        const float a_fh = a_klh * base;

        const float a_wu_l = a_fm * (fm_u - fs) + a_fh * (fh_u - fs);
        const float a_fmu_l = a_fm * wu;
        const float a_fhu_l = a_fh * wu;
        const float a_fs_l  = (a_fm + a_fh) * (1.0f - wu);

        const float d_rm_fac = (dm - rm / sq_rm) / (dm * dm);
        const float a_rm_l = (6.0f * a_fmu_l + 8.0f * a_fhu_l) * d_rm_fac;
        const float a_rp_l = a_fs_l * (-10.0f / (ds * ds * ds));

        float a_ri_k = a_wu_l * wu * (1.0f - wu) * (-1.0f / 0.10f)
                     + a_rm_l * dsp_f32(-ri, 0.05f) * (-1.0f)
                     + a_rp_l * dsp_f32( ri, 0.05f);

        const float dz_if = fmaxf(5.0f, zm[k + 1] - zm[k]);
        const float inv_dz = 1.0f / dz_if;
        const float tv_k = th[k] * (1.0f + 0.608f * qv[k]);
        const float tv_p = th[k + 1] * (1.0f + 0.608f * qv[k + 1]);
        const float tv_m_raw = 0.5f * (tv_k + tv_p);
        const float tv_m = fmaxf(200.0f, tv_m_raw);
        const float tv_m_gt = (tv_m_raw > 200.0f) ? 1.0f : 0.0f;
        const float N2 = (G / tv_m) * (tv_p - tv_k) * inv_dz;
        const float ri_raw_k = N2 / S2[k];
        const float a_ri_raw_k = a_ri_k * dsclip_f32(ri_raw_k, -5.0f, 3.0f);

        const float a_N2 = a_ri_raw_k / S2[k];
        const float a_S2 = a_base * (0.5f * lk * lk / sqS2) - a_ri_raw_k * (N2 / (S2[k] * S2[k]));

        const float du = (u[k + 1] - u[k]) * inv_dz;
        const float dv = (v[k + 1] - v[k]) * inv_dz;
        au[k + 1] += a_S2 * 2.0f * du * inv_dz;
        au[k]     -= a_S2 * 2.0f * du * inv_dz;
        av[k + 1] += a_S2 * 2.0f * dv * inv_dz;
        av[k]     -= a_S2 * 2.0f * dv * inv_dz;

        const float a_tvp = a_N2 * (G * inv_dz) * (1.0f / tv_m - 0.5f * tv_m_gt * (tv_p - tv_k) / (tv_m * tv_m));
        const float a_tvk = a_N2 * (G * inv_dz) * (-1.0f / tv_m - 0.5f * tv_m_gt * (tv_p - tv_k) / (tv_m * tv_m));

        ath[k + 1] += a_tvp * (1.0f + 0.608f * qv[k + 1]);
        aqv[k + 1] += a_tvp * th[k + 1] * 0.608f;
        ath[k]     += a_tvk * (1.0f + 0.608f * qv[k]);
        aqv[k]     += a_tvk * th[k] * 0.608f;
    }

    const float w_arg = (G / 300.0f) * h_pos * hpbl + 1.0e-4f;
    const float a_warg = a_wstar * (1.0f / 3.0f) * (wstar / w_arg);
    a_hpbl += a_warg * (G / 300.0f) * h_pos;
    const float th_hp = tanhf(h_pos / 0.15f);
    const float a_hpos = a_warg * (G / 300.0f) * hpbl + a_hpbl * (1200.0f / 0.15f) * (1.0f - th_hp * th_hp);
    a_h_kin = a_hpos * dsp_f32(sfc.h_kin, 0.01f);
    } else {
        // Frozen linearisation (opt-in): the coefficients in the diffusion matrix are held fixed,
        // the heat-exchange output keeps its own seed.
        a_chv = a_chv_out[c];
    }

    float a_ts_loc = 0.0f;
    const float ap = adj_sfc_mo_f32(
        sfc, a_c_drag, a_chv, a_theta_s, a_q_sat_s, a_h_kin,
        a_t2m_out[c], a_q2m_out[c], a_u10_out[c], a_v10_out[c],
        au[0], av[0], ath[0], aqv[0], a_ts_loc
    );
    a_pres[c] += ap;
    if (rho[c] > 1.0e-5f) a_rho[c] += ap * G * sfc.z1;
    a_exner[c] += a_t2m_out[c] * sfc.alpha_2h * sfc.th0;
    a_tskin[c] += a_ts_loc;

    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        a_u_in[idx]  += au[k];
        a_v_in[idx]  += av[k];
        a_th_in[idx] += ath[k];
        a_qv_in[idx] += aqv[k];
    }
}

extern "C" __global__ void diag_sfc_2m10m_fwd_f32(
    const int nCells,
    const float* __restrict__ u0_arr,
    const float* __restrict__ v0_arr,
    const float* __restrict__ th0_arr,
    const float* __restrict__ qv0_arr,
    const float* __restrict__ rho0_arr,
    const float* __restrict__ p0_arr,
    const float* __restrict__ ex0_arr,
    const float* __restrict__ z1_arr,
    const float* __restrict__ tskin,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_arr,
    float* __restrict__ t2m_out,
    float* __restrict__ q2m_out,
    float* __restrict__ u10_out,
    float* __restrict__ v10_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    SfcMOState sfc = eval_sfc_mo_f32(
        u0_arr[c], v0_arr[c], th0_arr[c], qv0_arr[c], tskin[c],
        fmaxf(1.0e-5f, rho0_arr[c]), p0_arr[c], ex0_arr[c],
        fmaxf(2.0f, z1_arr[c]), fmaxf(1.0e-4f, z0_arr[c]),
        smois0[c], vegfra[c], landmask[c]
    );
    t2m_out[c] = sfc.t2m;
    q2m_out[c] = sfc.q2m;
    u10_out[c] = sfc.u10;
    v10_out[c] = sfc.v10;
}

extern "C" __global__ void diag_sfc_2m10m_ad_f32(
    const int nCells,
    const float* __restrict__ u0_arr,
    const float* __restrict__ v0_arr,
    const float* __restrict__ th0_arr,
    const float* __restrict__ qv0_arr,
    const float* __restrict__ rho0_arr,
    const float* __restrict__ p0_arr,
    const float* __restrict__ ex0_arr,
    const float* __restrict__ z1_arr,
    const float* __restrict__ tskin,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_arr,
    const float* __restrict__ a_t2m,
    const float* __restrict__ a_q2m,
    const float* __restrict__ a_u10,
    const float* __restrict__ a_v10,
    float* __restrict__ a_u0,
    float* __restrict__ a_v0,
    float* __restrict__ a_th0,
    float* __restrict__ a_qv0,
    float* __restrict__ a_tskin,
    float* __restrict__ a_ex0,
    float* __restrict__ a_rho0,
    float* __restrict__ a_p0
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    SfcMOState sfc = eval_sfc_mo_f32(
        u0_arr[c], v0_arr[c], th0_arr[c], qv0_arr[c], tskin[c],
        fmaxf(1.0e-5f, rho0_arr[c]), p0_arr[c], ex0_arr[c],
        fmaxf(2.0f, z1_arr[c]), fmaxf(1.0e-4f, z0_arr[c]),
        smois0[c], vegfra[c], landmask[c]
    );
    float au = 0.0f, av = 0.0f, ath = 0.0f, aqv = 0.0f, ats = 0.0f;
    const float ap = adj_sfc_mo_f32(
        sfc, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        a_t2m[c], a_q2m[c], a_u10[c], a_v10[c],
        au, av, ath, aqv, ats
    );
    a_u0[c]    += au;
    a_v0[c]    += av;
    a_th0[c]   += ath;
    a_qv0[c]   += aqv;
    a_tskin[c] += ats;
    a_ex0[c]   += a_t2m[c] * sfc.alpha_2h * sfc.th0;
    a_p0[c] += ap;
    if (rho0_arr[c] > 1.0e-5f) a_rho0[c] += ap * 9.80665f * sfc.z1;
}

// Unconditionally stable direct edge-column implicit tridiagonal momentum diffusion (M-matrix on u_edge)
extern "C" __global__ void pbl_edge_mom_fwd_f32(
    const int nz, const int nEdges, const float dt,
    const int* __restrict__ coe_c0,
    const int* __restrict__ coe_c1,
    const float* __restrict__ edge_keep,
    const float* __restrict__ ue_in,     // (nz, stride_e)
    const float* __restrict__ km_cell,   // (kpbl-1, stride_c)
    const float* __restrict__ cdrag_cell,// (stride_c,)
    const float* __restrict__ z_mid,     // (nz, stride_c)
    const float* __restrict__ dz_cell,   // (nz, stride_c)
    const int stride_e,
    const int stride_c,
    float* __restrict__ ue_out           // (nz, stride_e)
) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int K = (nz < KPBL) ? nz : KPBL;

    for (int k = K; k < nz; ++k) {
        ue_out[k * stride_e + e] = ue_in[k * stride_e + e];
    }
    if (edge_keep[e] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            ue_out[k * stride_e + e] = ue_in[k * stride_e + e];
        }
        return;
    }

    const int c0 = coe_c0[e];
    const int c1 = coe_c1[e];
    float u[KPBL], zm[KPBL], dzk[KPBL], Km[KPBL];
    for (int k = 0; k < K; ++k) {
        u[k] = ue_in[k * stride_e + e];
        zm[k] = 0.5f * (z_mid[k * stride_c + c0] + z_mid[k * stride_c + c1]);
        dzk[k] = fmaxf(1.0f, 0.5f * (dz_cell[k * stride_c + c0] + dz_cell[k * stride_c + c1]));
    }
    for (int k = 0; k < K - 1; ++k) {
        Km[k] = 0.5f * (km_cell[k * stride_c + c0] + km_cell[k * stride_c + c1]);
    }
    const float cd_e = 0.5f * (cdrag_cell[c0] + cdrag_cell[c1]);

    float am[KPBL], bm[KPBL], cm[KPBL], yu[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        if (k > 0) {
            const float dz_dn = fmaxf(5.0f, zm[k] - zm[k - 1]);
            fm_dn = (dt / (dzk[k] * dz_dn)) * Km[k - 1];
        }
        if (k < K - 1) {
            const float dz_up = fmaxf(5.0f, zm[k + 1] - zm[k]);
            fm_up = (dt / (dzk[k] * dz_up)) * Km[k];
        }
        am[k] = -fm_dn;
        cm[k] = -fm_up;
        bm[k] = 1.0f + fm_dn + fm_up;
    }
    bm[0] += dt * cd_e / dzk[0];

    thomas_fwd_f32(K, am, bm, cm, u, yu);
    for (int k = 0; k < K; ++k) {
        ue_out[k * stride_e + e] = yu[k];
    }
}

extern "C" __global__ void pbl_edge_mom_ad_f32(
    const int nz, const int nEdges, const float dt,
    const int* __restrict__ coe_c0,
    const int* __restrict__ coe_c1,
    const float* __restrict__ edge_keep,
    const float* __restrict__ ue_in,
    const float* __restrict__ km_cell,
    const float* __restrict__ cdrag_cell,
    const float* __restrict__ z_mid,
    const float* __restrict__ dz_cell,
    const int stride_e,
    const int stride_c,
    const float* __restrict__ a_ue_out,
    float* __restrict__ a_ue_in,
    float* __restrict__ a_km_edge,
    float* __restrict__ a_cdrag_edge
) {
    // Each edge writes the half it hands to each of its two cells into its own slot of a_km_edge / a_cdrag_edge
    // (zeroed by the caller); the cells sum their edges in a fixed order afterwards (det_scatter), so the reverse
    // gives the same bits on every run.
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int K = (nz < KPBL) ? nz : KPBL;

    for (int k = K; k < nz; ++k) {
        a_ue_in[k * stride_e + e] += a_ue_out[k * stride_e + e];
    }
    if (edge_keep[e] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            a_ue_in[k * stride_e + e] += a_ue_out[k * stride_e + e];
        }
        return;
    }

    const int c0 = coe_c0[e];
    const int c1 = coe_c1[e];
    float u[KPBL], zm[KPBL], dzk[KPBL], Km[KPBL];
    for (int k = 0; k < K; ++k) {
        u[k] = ue_in[k * stride_e + e];
        zm[k] = 0.5f * (z_mid[k * stride_c + c0] + z_mid[k * stride_c + c1]);
        dzk[k] = fmaxf(1.0f, 0.5f * (dz_cell[k * stride_c + c0] + dz_cell[k * stride_c + c1]));
    }
    for (int k = 0; k < K - 1; ++k) {
        Km[k] = 0.5f * (km_cell[k * stride_c + c0] + km_cell[k * stride_c + c1]);
    }
    const float cd_e = 0.5f * (cdrag_cell[c0] + cdrag_cell[c1]);

    float am[KPBL], bm[KPBL], cm[KPBL], yu[KPBL], ybar[KPBL], lam[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        if (k > 0) {
            const float dz_dn = fmaxf(5.0f, zm[k] - zm[k - 1]);
            fm_dn = (dt / (dzk[k] * dz_dn)) * Km[k - 1];
        }
        if (k < K - 1) {
            const float dz_up = fmaxf(5.0f, zm[k + 1] - zm[k]);
            fm_up = (dt / (dzk[k] * dz_up)) * Km[k];
        }
        am[k] = -fm_dn;
        cm[k] = -fm_up;
        bm[k] = 1.0f + fm_dn + fm_up;
        ybar[k] = a_ue_out[k * stride_e + e];
    }
    bm[0] += dt * cd_e / dzk[0];

    thomas_fwd_f32(K, am, bm, cm, u, yu);
    thomas_adj_f32(K, am, bm, cm, ybar, lam);

    for (int k = 0; k < K; ++k) {
        a_ue_in[k * stride_e + e] += lam[k];
    }

    const float a_cd_e = -(lam[0] * yu[0]) * (dt / dzk[0]);
    a_cdrag_edge[e] = 0.5f * a_cd_e;

    for (int k = 0; k < K - 1; ++k) {
        const float dz_if = fmaxf(5.0f, zm[k + 1] - zm[k]);
        // Km[k] enters row k (as cm[k]=-fac_k, bm[k]+=fac_k) and row k+1 (as am[k+1]=-fac_p, bm[k+1]+=fac_p)
        const float fac_k = dt / (dzk[k] * dz_if);
        const float fac_p = dt / (dzk[k + 1] * dz_if);
        const float a_km_e = fac_k * (-(lam[k] * yu[k]) + (lam[k] * yu[k + 1]))
                           + fac_p * (-(lam[k + 1] * yu[k + 1]) + (lam[k + 1] * yu[k]));
        a_km_edge[k * stride_e + e] = 0.5f * a_km_e;
    }
}
"""


# =============================================================================
# 3. 2-layer RUC-style skin and top-soil land model (pure FP32 CUDA FWD + adjoint)
# =============================================================================

_LSM_CUDA_SRC = r"""
__device__ __forceinline__ float sclip_f32(float x, float lo, float hi) {
    const float mid = 0.5f * (lo + hi);
    const float half = 0.5f * (hi - lo);
    return mid + half * tanhf((x - mid) / half);
}

__device__ __forceinline__ void qvs_val_d1_d2_f32(
    float T, float p, float &qvs, float &dq_dT, float &d2q_dT2
) {
    const float Tc = fmaxf(-70.0f, fminf(55.0f, T - 273.15f));
    const float act = ((T - 273.15f) > -70.0f && (T - 273.15f) < 55.0f) ? 1.0f : 0.0f;
    const float den = Tc + 243.5f;
    const float inv_d = 1.0f / den;
    const float alpha = 17.67f * 243.5f * inv_d * inv_d;
    const float dalpha = -2.0f * alpha * inv_d;
    const float es = 611.2f * expf(17.67f * Tc * inv_d);
    const float inv_p = 1.0f / fmaxf(p, 50000.0f);
    qvs = 0.622f * es * inv_p;
    dq_dT = qvs * alpha * act;
    d2q_dT2 = qvs * (alpha * alpha + dalpha) * act;
}

extern "C" __global__ void ruc_lsm_fwd_f32(
    const int nCells, const float dt,
    const float* __restrict__ tskin_in,
    const float* __restrict__ tsoil_in,
    const float* __restrict__ tdeep,
    const float* __restrict__ sw_down,
    const float* __restrict__ lw_down,
    const float* __restrict__ chv,
    const float* __restrict__ th0,
    const float* __restrict__ qv0,
    const float* __restrict__ rho0,
    const float* __restrict__ p0,
    const float* __restrict__ ex0,
    const float* __restrict__ z1,
    const float* __restrict__ albedo,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ keep_mask,
    float* __restrict__ tskin_out,
    float* __restrict__ tsoil_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    const float Ts = tskin_in[c];
    const float T1 = tsoil_in[c];

    if (keep_mask[c] <= 0.0f || landmask[c] <= 0.5f) {
        tskin_out[c] = Ts;
        tsoil_out[c] = T1;
        return;
    }

    const float SIGMA = 5.670374e-8f;
    const float EMISS = 0.97f;
    const float CP = 1004.5f;
    const float LV = 2.5e6f;
    const float G = 9.80665f;
    const float P0 = 1.0e5f;
    const float RCP = 287.0f / 1004.5f;

    const float sm = smois0[c];
    const float vf = vegfra[c];
    const float alb = albedo[c];
    const float r0 = fmaxf(1.0e-5f, rho0[c]);
    const float p_sfc = fmaxf(50000.0f, p0[c] + r0 * G * fmaxf(2.0f, z1[c]));
    const float ex_sfc = powf(p_sfc / P0, RCP);

    const float C_skin = 4.5e4f * (0.85f + 0.50f * sm);
    const float C_soil = 2.2e5f * (0.75f + 1.00f * sm);
    const float lam_s  = 0.55f + 1.45f * sm;
    const float g1 = lam_s / 0.05f;
    const float g2 = lam_s / 0.25f;

    const float sm_eff = sclip_f32((sm - 0.04f) / 0.36f, 0.02f, 1.0f);
    const float beta_q = 0.12f + 0.78f * sm_eff * (0.65f + 0.35f * vf);

    float qsat = 0.0f, dqsat = 0.0f, d2qsat = 0.0f;
    qvs_val_d1_d2_f32(Ts, p_sfc, qsat, dqsat, d2qsat);

    const float Ts2 = Ts * Ts;
    const float Ts3 = Ts2 * Ts;
    const float Ts4 = Ts2 * Ts2;

    const float chv_c = fmaxf(0.0f, chv[c]);
    const float k_h = r0 * CP * chv_c / ex_sfc;
    const float k_q = r0 * LV * chv_c * beta_q;

    const float R_net = (1.0f - alb) * sw_down[c] + EMISS * lw_down[c] - EMISS * SIGMA * Ts4;
    const float HFX   = k_h * (Ts - th0[c] * ex_sfc);
    const float LH    = k_q * (qsat - qv0[c]);
    const float G_s   = g1 * (Ts - T1);
    const float F_s   = R_net - HFX - LH - G_s;

    const float dF_dTs = 4.0f * EMISS * SIGMA * Ts3 + k_h + k_q * dqsat;

    const float a11 = C_skin / dt + dF_dTs + g1;
    const float a12 = -g1;
    const float a21 = -g1;
    const float a22 = C_soil / dt + g1 + g2;
    const float r1  = F_s;
    const float r2  = g1 * (Ts - T1) - g2 * (T1 - tdeep[c]);

    const float det = a11 * a22 - a12 * a21;
    const float inv_det = 1.0f / det;
    const float dTs = ( a22 * r1 - a12 * r2) * inv_det;
    const float dT1 = (-a21 * r1 + a11 * r2) * inv_det;

    tskin_out[c] = Ts + dTs;
    tsoil_out[c] = T1 + dT1;
}

extern "C" __global__ void ruc_lsm_ad_f32(
    const int nCells, const float dt,
    const float* __restrict__ tskin_in,
    const float* __restrict__ tsoil_in,
    const float* __restrict__ tdeep,
    const float* __restrict__ sw_down,
    const float* __restrict__ lw_down,
    const float* __restrict__ chv,
    const float* __restrict__ th0,
    const float* __restrict__ qv0,
    const float* __restrict__ rho0,
    const float* __restrict__ p0,
    const float* __restrict__ ex0,
    const float* __restrict__ z1,
    const float* __restrict__ albedo,
    const float* __restrict__ smois0,
    const float* __restrict__ vegfra,
    const float* __restrict__ landmask,
    const float* __restrict__ keep_mask,
    const float* __restrict__ a_tskin_out,
    const float* __restrict__ a_tsoil_out,
    float* __restrict__ a_tskin_in,
    float* __restrict__ a_tsoil_in,
    float* __restrict__ a_sw_down,
    float* __restrict__ a_lw_down,
    float* __restrict__ a_chv,
    float* __restrict__ a_th0,
    float* __restrict__ a_qv0,
    float* __restrict__ a_rho0,
    float* __restrict__ a_p0
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;

    if (keep_mask[c] <= 0.0f || landmask[c] <= 0.5f) {
        a_tskin_in[c] += a_tskin_out[c];
        a_tsoil_in[c] += a_tsoil_out[c];
        return;
    }

    const float SIGMA = 5.670374e-8f;
    const float EMISS = 0.97f;
    const float CP = 1004.5f;
    const float LV = 2.5e6f;
    const float G = 9.80665f;
    const float P0 = 1.0e5f;
    const float RCP = 287.0f / 1004.5f;

    const float Ts = tskin_in[c];
    const float T1 = tsoil_in[c];
    const float sm = smois0[c];
    const float vf = vegfra[c];
    const float alb = albedo[c];
    const float r0 = fmaxf(1.0e-5f, rho0[c]);
    const float p_sfc = fmaxf(50000.0f, p0[c] + r0 * G * fmaxf(2.0f, z1[c]));
    const float ex_sfc = powf(p_sfc / P0, RCP);

    const float C_skin = 4.5e4f * (0.85f + 0.50f * sm);
    const float C_soil = 2.2e5f * (0.75f + 1.00f * sm);
    const float lam_s  = 0.55f + 1.45f * sm;
    const float g1 = lam_s / 0.05f;
    const float g2 = lam_s / 0.25f;

    const float sm_eff = sclip_f32((sm - 0.04f) / 0.36f, 0.02f, 1.0f);
    const float beta_q = 0.12f + 0.78f * sm_eff * (0.65f + 0.35f * vf);

    float qsat = 0.0f, dqsat = 0.0f, d2qsat = 0.0f;
    qvs_val_d1_d2_f32(Ts, p_sfc, qsat, dqsat, d2qsat);

    const float Ts2 = Ts * Ts;
    const float Ts3 = Ts2 * Ts;
    const float Ts4 = Ts2 * Ts2;

    const float chv_raw = chv[c];
    const float chv_c = fmaxf(0.0f, chv_raw);
    const float chv_gt = (chv_raw > 0.0f) ? 1.0f : 0.0f;
    const float kh_unit = r0 * CP / ex_sfc;
    const float kq_unit = r0 * LV * beta_q;
    const float k_h = kh_unit * chv_c;
    const float k_q = kq_unit * chv_c;

    const float R_net = (1.0f - alb) * sw_down[c] + EMISS * lw_down[c] - EMISS * SIGMA * Ts4;
    const float HFX   = k_h * (Ts - th0[c] * ex_sfc);
    const float LH    = k_q * (qsat - qv0[c]);
    const float G_s   = g1 * (Ts - T1);
    const float F_s   = R_net - HFX - LH - G_s;

    const float dF_dTs = 4.0f * EMISS * SIGMA * Ts3 + k_h + k_q * dqsat;

    const float a11 = C_skin / dt + dF_dTs + g1;
    const float a12 = -g1;
    const float a21 = -g1;
    const float a22 = C_soil / dt + g1 + g2;
    const float r1  = F_s;
    const float r2  = g1 * (Ts - T1) - g2 * (T1 - tdeep[c]);

    const float det = a11 * a22 - a12 * a21;
    const float inv_det = 1.0f / det;
    const float dTs = ( a22 * r1 - a12 * r2) * inv_det;
    const float dT1 = (-a21 * r1 + a11 * r2) * inv_det;

    const float a_dTs = a_tskin_out[c];
    const float a_dT1 = a_tsoil_out[c];
    const float lam1 = ( a22 * a_dTs - a21 * a_dT1) * inv_det;
    const float lam2 = (-a12 * a_dTs + a11 * a_dT1) * inv_det;

    const float a_r1  = lam1;
    const float a_r2  = lam2;
    const float a_a11 = -lam1 * dTs;

    float a_Ts = a_dTs + a_r2 * g1;
    float a_T1 = a_dT1 + a_r2 * (-(g1 + g2));

    a_sw_down[c] += a_r1 * (1.0f - alb);
    a_lw_down[c] += a_r1 * EMISS;
    a_Ts += a_r1 * (-4.0f * EMISS * SIGMA * Ts3 - k_h - k_q * dqsat - g1);
    a_T1 += a_r1 * g1;
    a_th0[c] += a_r1 * (k_h * ex_sfc);
    a_qv0[c] += a_r1 * k_q;
    float a_chv_loc = a_r1 * (-kh_unit * (Ts - th0[c] * ex_sfc) - kq_unit * (qsat - qv0[c]));

    a_Ts += a_a11 * (12.0f * EMISS * SIGMA * Ts2 + k_q * d2qsat);
    a_chv_loc += a_a11 * (kh_unit + kq_unit * dqsat);

    // Differentiate both the heat flux and the implicit solve coefficient.
    // The saturation value and its temperature derivative scale as 1/p.
    const float a_kh = a_a11 - a_r1 * (Ts - th0[c] * ex_sfc);
    const float a_kq = a_a11 * dqsat - a_r1 * (qsat - qv0[c]);
    const float a_ex = a_r1 * k_h * th0[c] - a_kh * k_h / ex_sfc;
    const float ap = p_sfc > 50000.0f
        ? (a_ex * ex_sfc * RCP + k_q * (a_r1 * qsat - a_a11 * dqsat)) / p_sfc : 0.0f;
    a_p0[c] += ap;
    if (rho0[c] > 1.0e-5f) {
        a_rho0[c] += (a_kh * k_h + a_kq * k_q) / r0 + ap * G * fmaxf(2.0f, z1[c]);
    }
    a_chv[c]      += a_chv_loc * chv_gt;
    a_tskin_in[c] += a_Ts;
    a_tsoil_in[c] += a_T1;
}
"""


# =============================================================================
# 4. Smooth regularised TEMPO gate and soft clamp (pure FP32 CUDA FWD + adjoint)
# =============================================================================

_SMOOTH_TEMPO_CUDA_SRC = r"""
extern "C" __global__ void smooth_tempo_gate_fwd_f32(
    const int n, const float qs,
    const float* __restrict__ q_in,
    float* __restrict__ q_eff,
    float* __restrict__ q_pass
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float q = q_in[i];
    if (q <= 0.0f) {
        q_eff[i] = 0.0f;
        q_pass[i] = q;
        return;
    }
    const float r = q / qs;
    // Above 2^21 the gate rounds to one. Avoid overflowing the cube.
    if (r > 2097152.0f) {
        q_eff[i] = q;
        q_pass[i] = 0.0f;
        return;
    }
    const float r3 = r * r * r;
    const float g = r3 / (r3 + 1.0f);
    const float qe = q * g;
    q_eff[i] = qe;
    q_pass[i] = q - qe;
}

extern "C" __global__ void smooth_tempo_gate_ad_f32(
    const int n, const float qs,
    const float* __restrict__ q_in,
    const float* __restrict__ a_q_eff,
    const float* __restrict__ a_q_pass,
    float* __restrict__ a_q_in
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float q = q_in[i];
    if (q <= 0.0f) {
        a_q_in[i] = a_q_pass[i];
        return;
    }
    const float r = q / qs;
    // Squaring r^3 can overflow even when the forward is finite.
    // Use t = (qs/q)^3 for d(q_pass)/dq = t(t-2)/(1+t)^2.
    if (r > 2097152.0f) {
        const float inv = qs / q;
        const float t = inv * inv * inv;
        const float dp = t * (t - 2.0f) / ((1.0f + t) * (1.0f + t));
        a_q_in[i] = (1.0f - dp) * a_q_eff[i] + dp * a_q_pass[i];
        return;
    }
    const float r3 = r * r * r;
    const float den = r3 + 1.0f;
    const float dphi = (r3 * (r3 + 4.0f)) / (den * den);
    a_q_in[i] = dphi * a_q_eff[i] + (1.0f - dphi) * a_q_pass[i];
}

extern "C" __global__ void smooth_tanh_clamp_fwd_f32(
    const int n, const float lim,
    const float* __restrict__ th0,
    const float* __restrict__ th_phy,
    float* __restrict__ th_out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float d = th_phy[i] - th0[i];
    th_out[i] = th0[i] + lim * tanhf(d / lim);
}

extern "C" __global__ void smooth_tanh_clamp_ad_f32(
    const int n, const float lim,
    const float* __restrict__ th0,
    const float* __restrict__ th_phy,
    const float* __restrict__ a_th_out,
    float* __restrict__ a_th0,
    float* __restrict__ a_th_phy
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float d = th_phy[i] - th0[i];
    const float t = tanhf(d / lim);
    const float sech2 = 1.0f - t * t;
    const float ao = a_th_out[i];
    a_th_phy[i] = ao * sech2;
    a_th0[i]    = ao * (1.0f - sech2);
}

// The gated share of an amount takes the same share of its number along, so the mean particle mass is kept.
extern "C" __global__ void number_share_fwd_f32(
    const int n, const float qs,
    const float* __restrict__ q,
    const float* __restrict__ num,
    float* __restrict__ num_eff,
    float* __restrict__ num_pass
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = q[i] / qs;
    if (!(q[i] > 0.0f) || r > 2097152.0f) {
        num_eff[i] = num[i];
        num_pass[i] = 0.0f;
        return;
    }
    const float r3 = r * r * r;
    num_eff[i] = num[i] * (r3 / (r3 + 1.0f));
    num_pass[i] = num[i] * (1.0f / (r3 + 1.0f));
}

extern "C" __global__ void number_share_ad_f32(
    const int n, const float qs,
    const float* __restrict__ q,
    const float* __restrict__ num,
    const float* __restrict__ a_eff,
    const float* __restrict__ a_pass,
    float* __restrict__ a_num,
    float* __restrict__ a_q
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float r = q[i] / qs;
    if (!(q[i] > 0.0f) || r > 2097152.0f) {
        a_num[i] = a_eff[i];
        return;
    }
    const float r3 = r * r * r;
    const float den = r3 + 1.0f;
    a_num[i] = a_eff[i] * (r3 / den) + a_pass[i] * (1.0f / den);
    a_q[i] += (a_eff[i] - a_pass[i]) * num[i] * (3.0f * r * r / (den * den) / qs);
}

// Rain of q kg/kg holds at least q / drop_mass drops per kg: n_out = sqrt(n^2 + (q / drop_mass)^2).
extern "C" __global__ void rain_number_floor_fwd_f32(
    const int n, const float drop_mass,
    const float* __restrict__ q,
    const float* __restrict__ nr,
    float* __restrict__ nr_out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    nr_out[i] = (q[i] > 0.0f) ? hypotf(fmaxf(nr[i], 0.0f), q[i] / drop_mass) : nr[i];
}

extern "C" __global__ void rain_number_floor_ad_f32(
    const int n, const float drop_mass,
    const float* __restrict__ q,
    const float* __restrict__ nr,
    const float* __restrict__ nr_out,
    const float* __restrict__ a_nr_out,
    float* __restrict__ a_nr,
    float* __restrict__ a_q
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!(q[i] > 0.0f) || !(nr_out[i] > 0.0f)) {
        a_nr[i] = a_nr_out[i];
        return;
    }
    a_nr[i] = a_nr_out[i] * (fmaxf(nr[i], 0.0f) / nr_out[i]);
    a_q[i] += a_nr_out[i] * ((q[i] / drop_mass) / nr_out[i]) / drop_mass;
}
"""

#: Mean drop mass (kg) of the rain number floor: ten times that of the largest rain spectrum TEMPO keeps (median volume
#: diameter 2.5 mm), so the floor lies below every number the scheme itself would leave.
RAIN_FLOOR_DROP_MASS = 10.0 * 3.141592653589793 * 1000.0 / (3.672 / 2.5e-3) ** 3

#: 1: the gated share of rain takes its share of the drops along, as cloud ice does (SmoothTempo325F32Twin). Off by default.
RAIN_NUMBER_SHARE = os.environ.get("WOOF_RDA_RAIN_NUMBER_SHARE", "0").strip() not in ("", "0")


# =============================================================================
# Python wrapper classes
# =============================================================================

_COMPILED_MODS: Dict[str, Any] = {}
_PTX_RECEIPTS: Dict[str, Dict[str, Any]] = {}


def _get_mod(key: str, src: str) -> cp.RawModule:
    if key not in _COMPILED_MODS:
        _PTX_RECEIPTS[key] = verify_zero_f64_ptx(src, key)
        _COMPILED_MODS[key] = cp.RawModule(code=src, options=("--std=c++11",))
    return _COMPILED_MODS[key]


def get_ptx_verification_receipts() -> Dict[str, Dict[str, Any]]:
    """Return PTX zero-.f64 verification receipts for every compiled module."""
    _get_mod("rad_swlw_f32", _RAD_CUDA_SRC)
    _get_mod("pbl_sfclay_f32", _PBL_CUDA_SRC)
    _get_mod("ruc_lsm_f32", _LSM_CUDA_SRC)
    _get_mod("smooth_tempo_f32", _SMOOTH_TEMPO_CUDA_SRC)
    return dict(_PTX_RECEIPTS)


def compute_solar_cosz_gpu(
    lat_rad_d: cp.ndarray,
    lon_rad_d: cp.ndarray,
    utc_epoch_s: float,
) -> cp.ndarray:
    """Compute exact solar zenith cosine cos(SZA) in FP32 on GPU from UTC epoch."""
    import datetime as dt
    t = dt.datetime.fromtimestamp(float(utc_epoch_s), tz=dt.timezone.utc)
    doy = t.timetuple().tm_yday
    utc_hr = t.hour + t.minute / 60.0 + t.second / 3600.0
    gamma = 2.0 * math.pi * (doy - 1 + (utc_hr - 12.0) / 24.0) / 365.0
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.001480 * math.sin(3 * gamma)
    )
    eqtime_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    lon_deg = lon_rad_d * np.float32(180.0 / math.pi)
    lon_deg = cp.where(lon_deg > np.float32(180.0), lon_deg - np.float32(360.0), lon_deg)
    tst_min = np.float32(utc_hr * 60.0 + eqtime_min) + np.float32(4.0) * lon_deg
    ha_rad = (tst_min * np.float32(0.25) - np.float32(180.0)) * np.float32(math.pi / 180.0)
    cosz = (
        cp.sin(lat_rad_d) * np.float32(math.sin(decl))
        + cp.cos(lat_rad_d) * np.float32(math.cos(decl)) * cp.cos(ha_rad)
    )
    return cosz.astype(cp.float32)


class RadiationF32Adjoint:
    """Pure-FP32 Cloud-Interactive Broadband SW/LW Radiation + Exact Reverse-Mode Adjoint."""

    def __init__(self, nz: int, n_cells: int, n_cells_pad: int, dt: float) -> None:
        self.nz = int(nz)
        self.n_cells = int(n_cells)
        self.n_cells_pad = int(n_cells_pad)
        self.dt = float(dt)
        mod = _get_mod("rad_swlw_f32", _RAD_CUDA_SRC)
        self._k_fwd = mod.get_function("rad_swlw_fwd_f32")
        self._k_ad = mod.get_function("rad_swlw_ad_f32")
        self._grid = ((self.n_cells + 127) // 128,)
        self._block = (128,)

    def forward(
        self,
        theta_in: cp.ndarray,
        qv: cp.ndarray,
        qc: cp.ndarray,
        qi: cp.ndarray,
        qs: cp.ndarray,
        qg: cp.ndarray,
        rho: cp.ndarray,
        exner: cp.ndarray,
        dz: cp.ndarray,
        dp: cp.ndarray,
        tskin: cp.ndarray,
        cosz: cp.ndarray,
        keep_mask: cp.ndarray,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        theta_out = cp.empty_like(theta_in)
        sw_down = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        lw_down = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        self._k_fwd(
            self._grid, self._block,
            (
                np.int32(self.nz), np.int32(self.n_cells), np.float32(self.dt),
                theta_in, qv, qc, qi, qs, qg, rho, exner, dz, dp, tskin, cosz, keep_mask,
                np.int32(self.n_cells_pad),
                theta_out, sw_down, lw_down,
            ),
        )
        if self.n_cells_pad > self.n_cells:
            theta_out[:, -1] = theta_out[:, 0]
            sw_down[-1] = sw_down[0]
            lw_down[-1] = lw_down[0]
        return theta_out, sw_down, lw_down

    def adjoint(
        self,
        theta_in: cp.ndarray,
        qv: cp.ndarray,
        qc: cp.ndarray,
        qi: cp.ndarray,
        qs: cp.ndarray,
        qg: cp.ndarray,
        rho: cp.ndarray,
        exner: cp.ndarray,
        dz: cp.ndarray,
        dp: cp.ndarray,
        tskin: cp.ndarray,
        cosz: cp.ndarray,
        keep_mask: cp.ndarray,
        a_theta_out: cp.ndarray,
        a_sw_down: cp.ndarray,
        a_lw_down: cp.ndarray,
    ) -> Dict[str, cp.ndarray]:
        a_theta_in = cp.zeros_like(theta_in)
        a_qv = cp.zeros_like(qv)
        a_qc = cp.zeros_like(qc)
        a_qi = cp.zeros_like(qi)
        a_qs = cp.zeros_like(qs)
        a_qg = cp.zeros_like(qg)
        a_tskin = cp.zeros_like(tskin)
        a_rho = cp.zeros_like(rho)
        a_exner = cp.zeros_like(exner)
        a_dp = cp.zeros_like(dp)
        self._k_ad(
            self._grid, self._block,
            (
                np.int32(self.nz), np.int32(self.n_cells), np.float32(self.dt),
                theta_in, qv, qc, qi, qs, qg, rho, exner, dz, dp, tskin, cosz, keep_mask,
                np.int32(self.n_cells_pad),
                a_theta_out, a_sw_down, a_lw_down,
                a_theta_in, a_qv, a_qc, a_qi, a_qs, a_qg, a_tskin,
                a_rho, a_exner, a_dp,
            ),
        )
        return {
            "theta": a_theta_in,
            "qv": a_qv, "qc": a_qc, "qi": a_qi, "qs": a_qs, "qg": a_qg,
            "tskin": a_tskin,
            "rho": a_rho, "exner": a_exner, "dp": a_dp,
        }


class PblSfclayF32Adjoint:
    """Pure-FP32 MYNN-Aligned Implicit Tridiagonal PBL + Monin-Obukhov Surface Layer + Exact Adjoint."""

    def __init__(self, nz: int, n_cells: int, n_cells_pad: int, dt: float) -> None:
        self.nz = int(nz)
        self.n_cells = int(n_cells)
        self.n_cells_pad = int(n_cells_pad)
        self.dt = float(dt)
        mod = _get_mod("pbl_sfclay_f32", _PBL_CUDA_SRC)
        self._k_fwd = mod.get_function("pbl_sfclay_fwd_f32")
        self._k_ad = mod.get_function("pbl_sfclay_ad_f32")
        self._k_diag_fwd = mod.get_function("diag_sfc_2m10m_fwd_f32")
        self._k_diag_ad = mod.get_function("diag_sfc_2m10m_ad_f32")
        self._k_emom_fwd = mod.get_function("pbl_edge_mom_fwd_f32")
        self._k_emom_ad = mod.get_function("pbl_edge_mom_ad_f32")
        self._grid = ((self.n_cells + 127) // 128,)
        self._block = (128,)

    def forward(
        self,
        u_in: cp.ndarray,
        v_in: cp.ndarray,
        th_in: cp.ndarray,
        qv_in: cp.ndarray,
        rho: cp.ndarray,
        pres: cp.ndarray,
        exner: cp.ndarray,
        z_mid: cp.ndarray,
        dz: cp.ndarray,
        tskin: cp.ndarray,
        smois0: cp.ndarray,
        vegfra: cp.ndarray,
        landmask: cp.ndarray,
        z0: cp.ndarray,
        keep_mask: cp.ndarray,
    ) -> Dict[str, cp.ndarray]:
        du_out = cp.zeros_like(u_in)
        dv_out = cp.zeros_like(v_in)
        th_out = cp.empty_like(th_in)
        qv_out = cp.empty_like(qv_in)
        chv_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        t2m_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        q2m_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        u10_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        v10_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        km_out = cp.zeros((min(self.nz, K_PBL_MAX) - 1, self.n_cells_pad), dtype=cp.float32)
        cdrag_out = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        self._k_fwd(
            self._grid, self._block,
            (
                np.int32(self.nz), np.int32(self.n_cells), np.float32(self.dt),
                u_in, v_in, th_in, qv_in, rho, pres, exner, z_mid, dz,
                tskin, smois0, vegfra, landmask, z0, keep_mask,
                np.int32(self.n_cells_pad),
                du_out, dv_out, th_out, qv_out, chv_out, t2m_out, q2m_out, u10_out, v10_out,
                km_out, cdrag_out,
            ),
        )
        if self.n_cells_pad > self.n_cells:
            th_out[:, -1] = th_out[:, 0]
            qv_out[:, -1] = qv_out[:, 0]
            chv_out[-1] = chv_out[0]
            t2m_out[-1] = t2m_out[0]
            q2m_out[-1] = q2m_out[0]
            u10_out[-1] = u10_out[0]
            v10_out[-1] = v10_out[0]
            km_out[:, -1] = km_out[:, 0]
            cdrag_out[-1] = cdrag_out[0]
        return {
            "du": du_out, "dv": dv_out, "theta": th_out, "qv": qv_out,
            "chv": chv_out, "t2m": t2m_out, "q2m": q2m_out, "u10": u10_out, "v10": v10_out,
            "km": km_out, "cdrag": cdrag_out,
        }

    def adjoint(
        self,
        u_in: cp.ndarray,
        v_in: cp.ndarray,
        th_in: cp.ndarray,
        qv_in: cp.ndarray,
        rho: cp.ndarray,
        pres: cp.ndarray,
        exner: cp.ndarray,
        z_mid: cp.ndarray,
        dz: cp.ndarray,
        tskin: cp.ndarray,
        smois0: cp.ndarray,
        vegfra: cp.ndarray,
        landmask: cp.ndarray,
        z0: cp.ndarray,
        keep_mask: cp.ndarray,
        a_du: cp.ndarray,
        a_dv: cp.ndarray,
        a_th: cp.ndarray,
        a_qv: cp.ndarray,
        a_chv: Optional[cp.ndarray] = None,
        a_t2m: Optional[cp.ndarray] = None,
        a_q2m: Optional[cp.ndarray] = None,
        a_u10: Optional[cp.ndarray] = None,
        a_v10: Optional[cp.ndarray] = None,
        a_km_ext: Optional[cp.ndarray] = None,
        a_cdrag_ext: Optional[cp.ndarray] = None,
        freeze_diff_coeff: bool = False,
    ) -> Dict[str, cp.ndarray]:
        z1d = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        zkm = cp.zeros((min(self.nz, K_PBL_MAX) - 1, self.n_cells_pad), dtype=cp.float32)
        a_u_in = cp.zeros_like(u_in)
        a_v_in = cp.zeros_like(v_in)
        a_th_in = cp.zeros_like(th_in)
        a_qv_in = cp.zeros_like(qv_in)
        a_tskin = cp.zeros_like(tskin)
        a_rho = cp.zeros_like(rho)
        a_pres = cp.zeros_like(pres)
        a_exner = cp.zeros_like(exner)
        self._k_ad(
            self._grid, self._block,
            (
                np.int32(self.nz), np.int32(self.n_cells), np.float32(self.dt),
                u_in, v_in, th_in, qv_in, rho, pres, exner, z_mid, dz,
                tskin, smois0, vegfra, landmask, z0, keep_mask,
                np.int32(self.n_cells_pad),
                a_du, a_dv, a_th, a_qv,
                z1d if a_chv is None else a_chv,
                z1d if a_t2m is None else a_t2m,
                z1d if a_q2m is None else a_q2m,
                z1d if a_u10 is None else a_u10,
                z1d if a_v10 is None else a_v10,
                zkm if a_km_ext is None else a_km_ext,
                z1d if a_cdrag_ext is None else a_cdrag_ext,
                np.int32(1 if freeze_diff_coeff else 0),
                a_u_in, a_v_in, a_th_in, a_qv_in, a_tskin,
                a_rho, a_pres, a_exner,
            ),
        )
        return {"u": a_u_in, "v": a_v_in, "theta": a_th_in, "qv": a_qv_in, "tskin": a_tskin,
                "rho": a_rho, "pres": a_pres, "exner": a_exner}

    def diffuse_edge_momentum(
        self,
        ue_in: cp.ndarray,
        km_cell: cp.ndarray,
        cdrag_cell: cp.ndarray,
        z_mid: cp.ndarray,
        dz_cell: cp.ndarray,
        coe_c0: cp.ndarray,
        coe_c1: cp.ndarray,
        edge_keep: cp.ndarray,
        n_edges: int,
    ) -> cp.ndarray:
        ue_out = cp.empty_like(ue_in)
        stride_e = int(ue_in.shape[1])
        self._k_emom_fwd(
            ((n_edges + 127) // 128,), (128,),
            (
                np.int32(self.nz), np.int32(n_edges), np.float32(self.dt),
                coe_c0, coe_c1, edge_keep, ue_in, km_cell, cdrag_cell, z_mid, dz_cell,
                np.int32(stride_e), np.int32(self.n_cells_pad), ue_out,
            ),
        )
        if stride_e > n_edges:
            ue_out[:, -1] = ue_out[:, 0]
        return ue_out

    def diffuse_edge_momentum_adjoint(
        self,
        ue_in: cp.ndarray,
        km_cell: cp.ndarray,
        cdrag_cell: cp.ndarray,
        z_mid: cp.ndarray,
        dz_cell: cp.ndarray,
        coe_c0: cp.ndarray,
        coe_c1: cp.ndarray,
        edge_keep: cp.ndarray,
        n_edges: int,
        a_ue_out: cp.ndarray,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        a_ue_in = cp.zeros_like(ue_in)
        a_km = cp.zeros_like(km_cell)
        a_cd = cp.zeros_like(cdrag_cell)
        stride_e = int(ue_in.shape[1])
        # per-edge halves, then each cell sums its edges in a fixed order (no float atomics: same bits every run)
        a_km_e = cp.zeros((int(a_km.shape[0]), stride_e), dtype=cp.float32)
        a_cd_e = cp.zeros((stride_e,), dtype=cp.float32)
        self._k_emom_ad(
            ((n_edges + 127) // 128,), (128,),
            (
                np.int32(self.nz), np.int32(n_edges), np.float32(self.dt),
                coe_c0, coe_c1, edge_keep, ue_in, km_cell, cdrag_cell, z_mid, dz_cell,
                np.int32(stride_e), np.int32(self.n_cells_pad),
                a_ue_out, a_ue_in, a_km_e, a_cd_e,
            ),
        )
        t = edge_cell_transpose(self, coe_c0, coe_c1, int(n_edges))
        t.apply(a_km, a_km_e, None, int(a_km.shape[0]))
        t.apply(a_cd, a_cd_e, None, 1)
        return a_ue_in, a_km, a_cd

    def diagnose_2m10m(
        self,
        u0: cp.ndarray, v0: cp.ndarray, th0: cp.ndarray, qv0: cp.ndarray,
        rho0: cp.ndarray, p0: cp.ndarray, ex0: cp.ndarray, z1: cp.ndarray,
        tskin: cp.ndarray, smois0: cp.ndarray, vegfra: cp.ndarray, landmask: cp.ndarray, z0: cp.ndarray,
    ) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        t2m = cp.empty((self.n_cells,), dtype=cp.float32)
        q2m = cp.empty((self.n_cells,), dtype=cp.float32)
        u10 = cp.empty((self.n_cells,), dtype=cp.float32)
        v10 = cp.empty((self.n_cells,), dtype=cp.float32)
        self._k_diag_fwd(
            self._grid, self._block,
            (
                np.int32(self.n_cells),
                cp.ascontiguousarray(u0[:self.n_cells]), cp.ascontiguousarray(v0[:self.n_cells]),
                cp.ascontiguousarray(th0[:self.n_cells]), cp.ascontiguousarray(qv0[:self.n_cells]),
                cp.ascontiguousarray(rho0[:self.n_cells]), cp.ascontiguousarray(p0[:self.n_cells]),
                cp.ascontiguousarray(ex0[:self.n_cells]), cp.ascontiguousarray(z1[:self.n_cells]),
                cp.ascontiguousarray(tskin[:self.n_cells]), cp.ascontiguousarray(smois0[:self.n_cells]),
                cp.ascontiguousarray(vegfra[:self.n_cells]), cp.ascontiguousarray(landmask[:self.n_cells]),
                cp.ascontiguousarray(z0[:self.n_cells]),
                t2m, q2m, u10, v10,
            ),
        )
        return t2m, q2m, u10, v10

    def diagnose_2m10m_adjoint(
        self,
        u0: cp.ndarray, v0: cp.ndarray, th0: cp.ndarray, qv0: cp.ndarray,
        rho0: cp.ndarray, p0: cp.ndarray, ex0: cp.ndarray, z1: cp.ndarray,
        tskin: cp.ndarray, smois0: cp.ndarray, vegfra: cp.ndarray, landmask: cp.ndarray, z0: cp.ndarray,
        a_t2m: cp.ndarray, a_q2m: cp.ndarray, a_u10: cp.ndarray, a_v10: cp.ndarray,
    ) -> Dict[str, cp.ndarray]:
        a_u0 = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_v0 = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_th0 = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_qv0 = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_ts = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_ex0 = cp.zeros((self.n_cells,), dtype=cp.float32)
        a_rho0 = cp.zeros_like(a_ex0)
        a_p0 = cp.zeros_like(a_ex0)
        self._k_diag_ad(
            self._grid, self._block,
            (
                np.int32(self.n_cells),
                cp.ascontiguousarray(u0[:self.n_cells]), cp.ascontiguousarray(v0[:self.n_cells]),
                cp.ascontiguousarray(th0[:self.n_cells]), cp.ascontiguousarray(qv0[:self.n_cells]),
                cp.ascontiguousarray(rho0[:self.n_cells]), cp.ascontiguousarray(p0[:self.n_cells]),
                cp.ascontiguousarray(ex0[:self.n_cells]), cp.ascontiguousarray(z1[:self.n_cells]),
                cp.ascontiguousarray(tskin[:self.n_cells]), cp.ascontiguousarray(smois0[:self.n_cells]),
                cp.ascontiguousarray(vegfra[:self.n_cells]), cp.ascontiguousarray(landmask[:self.n_cells]),
                cp.ascontiguousarray(z0[:self.n_cells]),
                cp.ascontiguousarray(a_t2m[:self.n_cells]), cp.ascontiguousarray(a_q2m[:self.n_cells]),
                cp.ascontiguousarray(a_u10[:self.n_cells]), cp.ascontiguousarray(a_v10[:self.n_cells]),
                a_u0, a_v0, a_th0, a_qv0, a_ts, a_ex0, a_rho0, a_p0,
            ),
        )
        return {"u0": a_u0, "v0": a_v0, "th0": a_th0, "qv0": a_qv0, "tskin": a_ts,
                "ex0": a_ex0, "rho0": a_rho0, "p0": a_p0}


class RucLsmF32Adjoint:
    """Pure-FP32 Coupled 2-Layer RUC Skin + Top-Soil Thermal Budget + Exact 2x2 Implicit Adjoint."""

    def __init__(self, n_cells: int, n_cells_pad: int, dt: float) -> None:
        self.n_cells = int(n_cells)
        self.n_cells_pad = int(n_cells_pad)
        self.dt = float(dt)
        mod = _get_mod("ruc_lsm_f32", _LSM_CUDA_SRC)
        self._k_fwd = mod.get_function("ruc_lsm_fwd_f32")
        self._k_ad = mod.get_function("ruc_lsm_ad_f32")
        self._grid = ((self.n_cells + 127) // 128,)
        self._block = (128,)

    def forward(
        self,
        tskin_in: cp.ndarray, tsoil_in: cp.ndarray, tdeep: cp.ndarray,
        sw_down: cp.ndarray, lw_down: cp.ndarray, chv: cp.ndarray,
        th0: cp.ndarray, qv0: cp.ndarray, rho0: cp.ndarray, p0: cp.ndarray, ex0: cp.ndarray, z1: cp.ndarray,
        albedo: cp.ndarray, smois0: cp.ndarray, vegfra: cp.ndarray, landmask: cp.ndarray, keep_mask: cp.ndarray,
    ) -> Tuple[cp.ndarray, cp.ndarray]:
        ts_out = cp.empty_like(tskin_in)
        t1_out = cp.empty_like(tsoil_in)
        self._k_fwd(
            self._grid, self._block,
            (
                np.int32(self.n_cells), np.float32(self.dt),
                tskin_in, tsoil_in, tdeep, sw_down, lw_down, chv,
                cp.ascontiguousarray(th0), cp.ascontiguousarray(qv0),
                cp.ascontiguousarray(rho0), cp.ascontiguousarray(p0),
                cp.ascontiguousarray(ex0), cp.ascontiguousarray(z1),
                albedo, smois0, vegfra, landmask, keep_mask,
                ts_out, t1_out,
            ),
        )
        if self.n_cells_pad > self.n_cells:
            ts_out[-1] = ts_out[0]
            t1_out[-1] = t1_out[0]
        return ts_out, t1_out

    def adjoint(
        self,
        tskin_in: cp.ndarray, tsoil_in: cp.ndarray, tdeep: cp.ndarray,
        sw_down: cp.ndarray, lw_down: cp.ndarray, chv: cp.ndarray,
        th0: cp.ndarray, qv0: cp.ndarray, rho0: cp.ndarray, p0: cp.ndarray, ex0: cp.ndarray, z1: cp.ndarray,
        albedo: cp.ndarray, smois0: cp.ndarray, vegfra: cp.ndarray, landmask: cp.ndarray, keep_mask: cp.ndarray,
        a_tskin_out: cp.ndarray, a_tsoil_out: cp.ndarray,
    ) -> Dict[str, cp.ndarray]:
        a_ts_in = cp.zeros_like(tskin_in)
        a_t1_in = cp.zeros_like(tsoil_in)
        a_sw = cp.zeros_like(sw_down)
        a_lw = cp.zeros_like(lw_down)
        a_chv = cp.zeros_like(chv)
        a_th0 = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        a_qv0 = cp.zeros((self.n_cells_pad,), dtype=cp.float32)
        a_rho0 = cp.zeros_like(rho0)
        a_p0 = cp.zeros_like(p0)
        self._k_ad(
            self._grid, self._block,
            (
                np.int32(self.n_cells), np.float32(self.dt),
                tskin_in, tsoil_in, tdeep, sw_down, lw_down, chv,
                cp.ascontiguousarray(th0), cp.ascontiguousarray(qv0),
                cp.ascontiguousarray(rho0), cp.ascontiguousarray(p0),
                cp.ascontiguousarray(ex0), cp.ascontiguousarray(z1),
                albedo, smois0, vegfra, landmask, keep_mask,
                a_tskin_out, a_tsoil_out,
                a_ts_in, a_t1_in, a_sw, a_lw, a_chv, a_th0, a_qv0,
                a_rho0, a_p0,
            ),
        )
        return {
            "tskin": a_ts_in, "tsoil": a_t1_in,
            "sw_down": a_sw, "lw_down": a_lw, "chv": a_chv,
            "th0": a_th0, "qv0": a_qv0,
            "rho0": a_rho0, "p0": a_p0,
        }


class SmoothTempo325F32Twin:
    """Regularized smooth-switch wrapper around compiled FP32 TempoPhase2 (Tempo325AnalyticalF32Twin).

    Eliminates the R1=1e-12 trace-hydrometeor power-law/step derivative cliff (which
    otherwise creates 1e4-5e6 single-cell spikes at q ~ 1e-12..1e-8) and replaces
    moist_physics_finish's hard +/-lim clamp with a C^inf tanh soft-clamp:
      - Exact mass conservation: q_in = q_eff + q_pass, q_out = tempo(q_eff) + q_pass
      - Quartic rational gate: q_eff = q * q^3 / (q^3 + qs^3), qs = 5.0e-6 kg/kg (cloud ice 1.0e-5)
      - Exact analytical reverse-mode adjoint matching the regularized forward.
      - Rain number floor: at least q / RAIN_FLOOR_DROP_MASS drops per kg. THE BREAKAGE THIS PREVENTS: fall speed depends
        on rain per drop, so the reverse grows as 1 / nr. At trace rain with 2.3e-6 drops per kg (a real analysis) one
        reverse step grew by 1.4e9, each field in its natural size; with the floor by 970.
      - The gated share of cloud ice takes its share of the crystals along. THE BREAKAGE THIS PREVENTS: 2 % of the trace
        ice with all of its crystals looked like crystals 50 times too light; TEMPO's smallest-crystal limit then gave
        the crystal number a slope of -4 to -5 from step to step, and 36 reverse steps of the microphysics on real
        columns grew by 1e10 and more near 14 km; with the share kept by at most 2e4.
    """

    GATED_SPECIES = ("qc", "qr", "qi", "qs", "qg")

    def __init__(
        self,
        phase2: Any,
        *,
        q_scale: float = 5.0e-6,
        q_scale_by_species: Optional[Mapping[str, float]] = None,
        smooth_clamp: bool = True,
    ) -> None:
        self.phase2 = phase2
        self.q_scale = float(q_scale)
        self.q_scale_by_species: Dict[str, float] = {
            "qc": float(q_scale),
            "qr": float(q_scale),
            "qi": max(float(q_scale), 1.0e-5),
            "qs": float(q_scale),
            "qg": float(q_scale),
        }
        if q_scale_by_species:
            for k, v in q_scale_by_species.items():
                self.q_scale_by_species[k] = float(v)
        self.smooth_clamp = bool(smooth_clamp)
        self.tw = getattr(phase2, "tw", None)
        mod = _get_mod("smooth_tempo_f32", _SMOOTH_TEMPO_CUDA_SRC)
        self._k_gate_fwd = mod.get_function("smooth_tempo_gate_fwd_f32")
        self._k_gate_ad = mod.get_function("smooth_tempo_gate_ad_f32")
        self._k_clamp_fwd = mod.get_function("smooth_tanh_clamp_fwd_f32")
        self._k_clamp_ad = mod.get_function("smooth_tanh_clamp_ad_f32")
        self._k_floor_fwd = mod.get_function("rain_number_floor_fwd_f32")
        self._k_floor_ad = mod.get_function("rain_number_floor_ad_f32")
        self._k_share_fwd = mod.get_function("number_share_fwd_f32")
        self._k_share_ad = mod.get_function("number_share_ad_f32")

    def release(self) -> None:
        self.phase2.release()

    def _share_ice_number(self, species, q_eff: Dict[str, cp.ndarray], q_pass: Dict[str, cp.ndarray], grid, n_tot: int):
        """Split ni as the gate split qi, into ``q_eff`` and ``q_pass``; returns what the reverse needs (or None)."""
        if "qi" not in q_pass or "ni" not in species:
            return None
        qs = np.float32(self.q_scale_by_species["qi"])
        q = cp.ascontiguousarray(species["qi"], dtype=cp.float32)
        ni = cp.ascontiguousarray(species["ni"], dtype=cp.float32)
        q_eff["ni"], q_pass["ni"] = cp.empty_like(ni), cp.empty_like(ni)
        self._k_share_fwd(grid, (256,), (np.int32(n_tot), qs, q, ni, q_eff["ni"], q_pass["ni"]))
        return qs, q, ni

    def _share_rain_number(self, species, q_eff: Dict[str, cp.ndarray], q_pass: Dict[str, cp.ndarray], grid, n_tot: int):
        """Split nr as the gate split qr (WOOF_RDA_RAIN_NUMBER_SHARE=1; unset: all drops go with the gated share, as before).

        THE BREAKAGE THIS PREVENTS: 1 % of a trace of rain with all of its drops looks like drops 100 times too light.
        TEMPO's limit on drop size then makes the number anew, 2.7e11 drops per kg of rain, and that is the slope: at
        1e-6 kg/kg and -29 C one reverse step grew 900 times (3 km, 26 August 2026). It changes the forecast of the 4D-Var
        in traces of rain (under about 1e-5 kg/kg), so it is a choice."""
        if not RAIN_NUMBER_SHARE or "qr" not in q_pass or "nr" not in species:
            return None
        qs = np.float32(self.q_scale_by_species["qr"])
        q = cp.ascontiguousarray(species["qr"], dtype=cp.float32)
        nr = cp.ascontiguousarray(species["nr"], dtype=cp.float32)
        q_eff["nr"], q_pass["nr"] = cp.empty_like(nr), cp.empty_like(nr)
        self._k_share_fwd(grid, (256,), (np.int32(n_tot), qs, q, nr, q_eff["nr"], q_pass["nr"]))
        return qs, q, nr

    def _floor_rain_number(self, species: Mapping[str, cp.ndarray], grid, n_tot: int):
        """The species with the floored rain number, and what the reverse needs of it (None without rain fields)."""
        if "qr" not in species or "nr" not in species:
            return species, None
        q = cp.ascontiguousarray(species["qr"], dtype=cp.float32)
        nr = cp.ascontiguousarray(species["nr"], dtype=cp.float32)
        nr_out = cp.empty_like(nr)
        self._k_floor_fwd(grid, (256,), (np.int32(n_tot), np.float32(RAIN_FLOOR_DROP_MASS), q, nr, nr_out))
        return {**species, "nr": nr_out}, (q, nr, nr_out)

    def forward(
        self,
        theta: cp.ndarray,
        pressure: cp.ndarray,
        z_interface: cp.ndarray,
        w_interface: cp.ndarray,
        species: Mapping[str, cp.ndarray],
    ) -> Dict[str, Any]:
        q_in_saved: Dict[str, cp.ndarray] = {}
        q_eff: Dict[str, cp.ndarray] = {}
        q_pass: Dict[str, cp.ndarray] = {}
        n_tot = int(theta.size)
        grid = ((n_tot + 255) // 256,)
        species, nr_floor = self._floor_rain_number(species, grid, n_tot)

        for k, arr in species.items():
            qs_k = self.q_scale_by_species.get(k, 0.0) if k in self.GATED_SPECIES else 0.0
            if qs_k > 0.0:
                ac = cp.ascontiguousarray(arr, dtype=cp.float32)
                qe = cp.empty_like(ac)
                qp = cp.empty_like(ac)
                self._k_gate_fwd(grid, (256,), (np.int32(n_tot), np.float32(qs_k), ac, qe, qp))
                q_in_saved[k] = ac
                q_eff[k] = qe
                q_pass[k] = qp
            else:
                q_eff[k] = arr
        ice = self._share_ice_number(species, q_eff, q_pass, grid, n_tot)
        rain = self._share_rain_number(species, q_eff, q_pass, grid, n_tot)

        rec = self.phase2.forward(theta, pressure, z_interface, w_interface, q_eff)

        sp_out = dict(rec["species"])
        for k in q_pass:
            sp_out[k] = sp_out[k] + q_pass[k]

        th0 = rec["theta0"]
        th_phy = rec["theta_phy"]
        lim = float(np.float32(self.phase2.mp_tend_lim) * np.float32(self.phase2.dt))
        if self.smooth_clamp:
            th_out = cp.empty_like(th0)
            self._k_clamp_fwd(grid, (256,), (np.int32(n_tot), np.float32(lim), th0, th_phy, th_out))
        else:
            th_out = rec["theta"]

        return {
            "base_rec": rec,
            "q_in_saved": q_in_saved,
            "nr_floor": nr_floor,
            "ice_number": ice,
            "rain_number": rain,
            "lim": lim,
            "theta": th_out,
            "species": sp_out,
            "surface": rec["surface"],
        }

    def ad(
        self,
        srec: Dict[str, Any],
        a_theta: cp.ndarray,
        a_species: Mapping[str, cp.ndarray],
        a_surface: Optional[Mapping[str, cp.ndarray]] = None,
    ) -> Dict[str, Any]:
        rec = srec["base_rec"]
        n_tot = int(a_theta.size)
        grid = ((n_tot + 255) // 256,)

        a_th_in = cp.ascontiguousarray(a_theta, dtype=cp.float32)
        if self.smooth_clamp:
            a_th0_skip = cp.empty_like(a_th_in)
            a_th_phy = cp.empty_like(a_th_in)
            self._k_clamp_ad(
                grid, (256,),
                (np.int32(n_tot), np.float32(srec["lim"]), rec["theta0"], rec["theta_phy"], a_th_in, a_th0_skip, a_th_phy),
            )
            saved_inside = rec["inside"]
            rec["inside"] = cp.ones_like(saved_inside)
            try:
                back = self.phase2.ad(rec, a_th_phy, dict(a_species), a_surface)
            finally:
                rec["inside"] = saved_inside
            back["theta"] = back["theta"] + a_th0_skip.astype(back["theta"].dtype)
        else:
            back = self.phase2.ad(rec, a_th_in, dict(a_species), a_surface)

        sp_back = dict(back["species"])
        for k, q_in_k in srec["q_in_saved"].items():
            qs_k = self.q_scale_by_species.get(k, self.q_scale)
            a_qe = cp.ascontiguousarray(sp_back[k], dtype=cp.float32)
            a_qp = cp.ascontiguousarray(a_species[k], dtype=cp.float32)
            a_qi = cp.empty_like(a_qe)
            self._k_gate_ad(grid, (256,), (np.int32(n_tot), np.float32(qs_k), q_in_k, a_qe, a_qp, a_qi))
            sp_back[k] = a_qi
        if srec.get("ice_number") is not None:
            qs, q, ni = srec["ice_number"]
            a_ni = cp.empty_like(ni)
            a_q = cp.array(sp_back["qi"], dtype=cp.float32, order="C")
            self._k_share_ad(grid, (256,), (
                np.int32(n_tot), qs, q, ni, cp.ascontiguousarray(sp_back["ni"], dtype=cp.float32),
                cp.ascontiguousarray(a_species["ni"], dtype=cp.float32), a_ni, a_q))
            sp_back["ni"], sp_back["qi"] = a_ni, a_q
        if srec.get("rain_number") is not None:
            qs, q, nr = srec["rain_number"]
            a_nr = cp.empty_like(nr)
            a_q = cp.array(sp_back["qr"], dtype=cp.float32, order="C")
            self._k_share_ad(grid, (256,), (
                np.int32(n_tot), qs, q, nr, cp.ascontiguousarray(sp_back["nr"], dtype=cp.float32),
                cp.ascontiguousarray(a_species["nr"], dtype=cp.float32), a_nr, a_q))
            sp_back["nr"], sp_back["qr"] = a_nr, a_q
        if srec.get("nr_floor") is not None:
            q, nr, nr_out = srec["nr_floor"]
            a_nr = cp.empty_like(nr)
            a_q = cp.array(sp_back["qr"], dtype=cp.float32, order="C")
            self._k_floor_ad(grid, (256,), (
                np.int32(n_tot), np.float32(RAIN_FLOOR_DROP_MASS), q, nr, nr_out,
                cp.ascontiguousarray(sp_back["nr"], dtype=cp.float32), a_nr, a_q))
            sp_back["nr"], sp_back["qr"] = a_nr, a_q
        back["species"] = sp_back
        return back
