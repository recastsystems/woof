# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL simplified linearised physics for the compiled inner loop (``--inner-physics simplified``).

Three small column schemes, each with a hand-written forward kernel and its exact reverse-mode kernel, in single
precision (CuPy NVRTC, one module per scheme and card):

- ``SimplifiedRadiationF32``: a broadband grey two-stream long-wave flux (emissivity ``1 - exp(-od)`` from the water
  vapour path, a smooth cloud optical depth from qc, qi, qs and qg, and a small CO2 term) and a bulk short-wave
  transmittance (clear ``0.78 exp(...)``, cloud ``1 / (1 + 0.13 tau / (mu + 0.15))``), giving a tanh-limited heating
  rate and the surface down-welling short- and long-wave fluxes.
- ``SimplifiedSurfaceBoundaryLayerF32``: a bulk surface layer with Louis (1979) stability functions (constants 9.4,
  7.4, 5.3, 4.7; z0h = 0.1 z0; Bolton 1980 saturation), a K-profile diffusivity (a local Richardson closure plus a
  non-local ``w* z (1 - z/h)^2`` term whose depth h follows the surface heat flux), an implicit tridiagonal (Thomas)
  solve for u, v, theta and qv on the lowest 28 levels, an implicit edge-momentum diffusion with surface drag, and the
  2 m and 10 m diagnostics by log-profile fractions.
- ``ForceRestoreLandF32``: a two-layer force-restore skin and top-soil temperature (Deardorff 1978 form), one 2x2
  implicit step, with a moisture availability from the top-layer soil moisture and the vegetation fraction.

WHAT THEY ARE NOT. They are not adjoints of the hrrrv5 schemes. They are not MYNN-EDMF (no TKE, no mass flux, no MYNN
closure constants), not the MYNN surface layer, not the RUC land model (no 9 soil levels, no soil moisture, snow or
vegetation dynamics) and not RRTMG (no bands, no gas optics). They are a smooth, few-parameter stand-in for those
processes, so that an inner loop of a few minutes to a quarter hour feels the surface, the boundary layer, the land
and radiation with a derivative that has no branch switches. The forward of the inner model with them on is a
different model from the hrrrv5 forecast.

Every switch in them is smoothed (softplus, logistic, tanh clamps) except value clamps far from the working range
(temperature 150-360 K, surface pressure 50 kPa, optical depth 25), whose derivative is the indicator of the open side.

Sources: original code written from the papers named above (no third-party code). The reverse kernels carry the
derivative through every state input the forward reads, including the air density, the pressure and the Exner
function.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, Mapping, Optional, Tuple

#: the boundary-layer solve covers the lowest KPBL levels (about 3.2 km above ground on the 59-level hrrrv5 mesh)
KPBL = 28
#: largest column the radiation kernel holds in registers and local memory
RADIATION_NZ_MAX = 64

PIECES = ("radiation", "boundary-layer", "land")

_COMMON = r"""
__device__ __forceinline__ float sp_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return x;
    if (z < -20.0f) return 0.0f;
    return beta * log1pf(expf(z));
}

// the smooth cut without its own value at zero (beta ln 2): water that is not there adds no optical depth
__device__ __forceinline__ float spz_f32(float x, float beta) { return sp_f32(x, beta) - 0.69314718f * beta; }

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
"""

# ---------------------------------------------------------------------------------------------------------------------
# radiation
# ---------------------------------------------------------------------------------------------------------------------
RADIATION_SOURCE = _COMMON + r"""
#define NZ_MAX 64
#define SIGMA_SB 5.670374e-8f
#define CP_AIR 1004.5f
#define S0_SUN 1361.0f
#define EMISS_SFC 0.97f
#define K_LIQ 145.0f
#define K_ICE 55.0f
#define K_WV_LW 0.085f
#define K_CO2_LW 0.22f
#define LIM_RAD 0.015f

extern "C" __global__ void simplified_radiation_fwd_f32(
    const int nz, const int nCells, const float dt,
    const float* theta_in, const float* qv, const float* qc,
    const float* qi, const float* qs, const float* qg,
    const float* rho, const float* exner, const float* dz,
    const float* dp, const float* tskin, const float* cosz,
    const float* keep_mask, const int stride_c,
    float* theta_out, float* sw_down_sfc, float* lw_down_sfc
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < nz; ++k) theta_out[k * stride_c + c] = theta_in[k * stride_c + c];
        sw_down_sfc[c] = 0.0f;
        lw_down_sfc[c] = 350.0f;
        return;
    }
    const float mu = sp_f32(cosz[c], 0.03f);
    float eps[NZ_MAX], B[NZ_MAX], fd[NZ_MAX + 1], fu[NZ_MAX + 1], sw_abs_w[NZ_MAX];
    float tau_tot = 0.0f, pwv = 0.0f, sw_w_tot = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float rdz = fmaxf(1.0e-5f, rho[idx]) * fmaxf(1.0f, dz[idx]);
        const float qv_k = sp_f32(qv[idx], 1.0e-6f);
        const float qc_k = spz_f32(qc[idx], 1.0e-6f);
        const float qi_k = spz_f32(qi[idx], 1.0e-6f);
        const float qs_k = spz_f32(qs[idx], 1.0e-6f);
        const float qg_k = spz_f32(qg[idx], 1.0e-6f);
        const float tk = K_LIQ * rdz * qc_k + K_ICE * rdz * (qi_k + 0.35f * qs_k + 0.15f * qg_k);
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
        B[k] = SIGMA_SB * T2 * T2;
    }
    fd[nz] = 0.0f;
    for (int k = nz - 1; k >= 0; --k) fd[k] = (1.0f - eps[k]) * fd[k + 1] + eps[k] * B[k];
    const float lw_sfc = fd[0];
    lw_down_sfc[c] = lw_sfc;
    const float Ts = fmaxf(200.0f, fminf(360.0f, tskin[c]));
    const float Ts2 = Ts * Ts;
    fu[0] = EMISS_SFC * SIGMA_SB * Ts2 * Ts2 + (1.0f - EMISS_SFC) * lw_sfc;
    for (int k = 0; k < nz; ++k) fu[k + 1] = (1.0f - eps[k]) * fu[k] + eps[k] * B[k];
    const float pwv_cm = pwv * 0.1f;
    const float t_clr = 0.78f * expf(-0.08f / (mu + 0.08f) - 0.035f * powf(pwv_cm + 0.05f, 0.30f));
    const float t_cld = 1.0f / (1.0f + 0.13f * tau_tot / (mu + 0.15f));
    const float sw_toa = S0_SUN * mu;
    sw_down_sfc[c] = sw_toa * t_clr * t_cld;
    const float sw_atm_abs = sw_toa * (1.0f - t_clr) * 0.45f * (1.0f - expf(-sw_w_tot));
    const float inv_sw_w = 1.0f / (sw_w_tot + 1.0e-5f);
    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float denom_h = fmaxf(1.0e-5f, rho[idx]) * CP_AIR * fmaxf(0.1f, exner[idx]) * fmaxf(1.0f, dz[idx]);
        const float net_lw_k = (fd[k + 1] - fd[k]) - (fu[k + 1] - fu[k]);
        const float abs_sw_k = sw_atm_abs * (sw_abs_w[k] * inv_sw_w);
        const float raw_rate = (net_lw_k + abs_sw_k) / denom_h;
        theta_out[idx] = theta_in[idx] + dt * LIM_RAD * tanhf(raw_rate / LIM_RAD);
    }
}

extern "C" __global__ void simplified_radiation_ad_f32(
    const int nz, const int nCells, const float dt,
    const float* theta_in, const float* qv, const float* qc,
    const float* qi, const float* qs, const float* qg,
    const float* rho, const float* exner, const float* dz,
    const float* dp, const float* tskin, const float* cosz,
    const float* keep_mask, const int stride_c,
    const float* a_theta_out, const float* a_sw_down_sfc,
    const float* a_lw_down_sfc,
    float* a_theta_in, float* a_qv, float* a_qc, float* a_qi,
    float* a_qs, float* a_qg, float* a_tskin,
    float* a_rho, float* a_exner, float* a_dp
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < nz; ++k) a_theta_in[k * stride_c + c] += a_theta_out[k * stride_c + c];
        return;
    }
    const float mu = sp_f32(cosz[c], 0.03f);
    float od_lw_arr[NZ_MAX], eps[NZ_MAX], B[NZ_MAX], T_arr[NZ_MAX], fd[NZ_MAX + 1], fu[NZ_MAX + 1], sw_abs_w[NZ_MAX];
    float tau_tot = 0.0f, pwv = 0.0f, sw_w_tot = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float rdz = fmaxf(1.0e-5f, rho[idx]) * fmaxf(1.0f, dz[idx]);
        const float qv_k = sp_f32(qv[idx], 1.0e-6f);
        const float qc_k = spz_f32(qc[idx], 1.0e-6f);
        const float qi_k = spz_f32(qi[idx], 1.0e-6f);
        const float qs_k = spz_f32(qs[idx], 1.0e-6f);
        const float qg_k = spz_f32(qg[idx], 1.0e-6f);
        const float tk = K_LIQ * rdz * qc_k + K_ICE * rdz * (qi_k + 0.35f * qs_k + 0.15f * qg_k);
        tau_tot += tk;
        const float wv_path = rdz * qv_k;
        pwv += wv_path;
        const float sw_w = 0.012f * wv_path + 0.015f * tk;
        sw_abs_w[k] = sw_w;
        sw_w_tot += sw_w;
        const float od_lw = K_WV_LW * wv_path + 0.65f * tk + K_CO2_LW * fmaxf(1.0f, dp[idx]) * 1.0e-5f;
        od_lw_arr[k] = od_lw;
        eps[k] = 1.0f - expf(-fminf(od_lw, 25.0f));
        const float T_k = fmaxf(150.0f, fminf(360.0f, theta_in[idx] * exner[idx]));
        T_arr[k] = T_k;
        const float T2 = T_k * T_k;
        B[k] = SIGMA_SB * T2 * T2;
    }
    fd[nz] = 0.0f;
    for (int k = nz - 1; k >= 0; --k) fd[k] = (1.0f - eps[k]) * fd[k + 1] + eps[k] * B[k];
    const float lw_sfc = fd[0];
    const float Ts_raw = tskin[c];
    const float Ts = fmaxf(200.0f, fminf(360.0f, Ts_raw));
    const float Ts2 = Ts * Ts;
    fu[0] = EMISS_SFC * SIGMA_SB * Ts2 * Ts2 + (1.0f - EMISS_SFC) * lw_sfc;
    for (int k = 0; k < nz; ++k) fu[k + 1] = (1.0f - eps[k]) * fu[k] + eps[k] * B[k];
    const float pwv_cm = pwv * 0.1f;
    const float t_clr = 0.78f * expf(-0.08f / (mu + 0.08f) - 0.035f * powf(pwv_cm + 0.05f, 0.30f));
    const float t_cld = 1.0f / (1.0f + 0.13f * tau_tot / (mu + 0.15f));
    const float sw_toa = S0_SUN * mu;
    const float exp_sw = expf(-sw_w_tot);
    const float sw_atm_abs = sw_toa * (1.0f - t_clr) * 0.45f * (1.0f - exp_sw);
    const float inv_sw_w = 1.0f / (sw_w_tot + 1.0e-5f);

    float a_fd[NZ_MAX + 1], a_fu[NZ_MAX + 1], a_eps[NZ_MAX], a_B[NZ_MAX], a_sw_w[NZ_MAX];
    for (int k = 0; k <= nz; ++k) { a_fd[k] = 0.0f; a_fu[k] = 0.0f; }
    for (int k = 0; k < nz; ++k) { a_eps[k] = 0.0f; a_B[k] = 0.0f; a_sw_w[k] = 0.0f; }
    float a_sw_atm_abs = 0.0f, a_sw_w_tot = 0.0f;

    // heating rate: theta_out = theta_in + dt LIM tanh((N_lw + N_sw) / D / LIM), D = rho cp exner dz
    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float r = fmaxf(1.0e-5f, rho[idx]);
        const float ex_k = fmaxf(0.1f, exner[idx]);
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float denom_h = r * CP_AIR * ex_k * dz_k;
        const float net_lw_k = (fd[k + 1] - fd[k]) - (fu[k + 1] - fu[k]);
        const float frac = sw_abs_w[k] * inv_sw_w;
        const float raw_rate = (net_lw_k + sw_atm_abs * frac) / denom_h;
        const float th_val = tanhf(raw_rate / LIM_RAD);
        const float a_th_o = a_theta_out[idx];
        a_theta_in[idx] += a_th_o;
        const float a_num = a_th_o * dt * (1.0f - th_val * th_val) / denom_h;
        const float a_den = -a_num * raw_rate;
        a_rho[idx] += a_den * CP_AIR * ex_k * dz_k * ((rho[idx] > 1.0e-5f) ? 1.0f : 0.0f);
        a_exner[idx] += a_den * r * CP_AIR * dz_k * ((exner[idx] > 0.1f) ? 1.0f : 0.0f);
        a_fd[k + 1] += a_num;
        a_fd[k] -= a_num;
        a_fu[k + 1] -= a_num;
        a_fu[k] += a_num;
        a_sw_atm_abs += a_num * frac;
        a_sw_w[k] += a_num * sw_atm_abs * inv_sw_w;
        a_sw_w_tot -= a_num * sw_atm_abs * frac * inv_sw_w;
    }
    const float a_t_clr = a_sw_down_sfc[c] * sw_toa * t_cld - a_sw_atm_abs * sw_toa * 0.45f * (1.0f - exp_sw);
    const float a_t_cld = a_sw_down_sfc[c] * sw_toa * t_clr;
    a_sw_w_tot += a_sw_atm_abs * sw_toa * (1.0f - t_clr) * 0.45f * exp_sw;
    const float a_tau_tot = a_t_cld * (-t_cld * t_cld * 0.13f / (mu + 0.15f));
    const float a_pwv = a_t_clr * t_clr * (-0.035f * 0.30f * powf(pwv_cm + 0.05f, -0.70f) * 0.1f);

    for (int k = nz - 1; k >= 0; --k) {
        const float af = a_fu[k + 1];
        a_fu[k] += af * (1.0f - eps[k]);
        a_eps[k] += af * (B[k] - fu[k]);
        a_B[k] += af * eps[k];
    }
    a_tskin[c] += a_fu[0] * EMISS_SFC * (4.0f * SIGMA_SB * Ts2 * Ts) * ((Ts_raw > 200.0f && Ts_raw < 360.0f) ? 1.0f : 0.0f);
    a_fd[0] += a_fu[0] * (1.0f - EMISS_SFC) + a_lw_down_sfc[c];
    for (int k = 0; k < nz; ++k) {
        const float af = a_fd[k];
        a_fd[k + 1] += af * (1.0f - eps[k]);
        a_eps[k] += af * (B[k] - fd[k + 1]);
        a_B[k] += af * eps[k];
    }
    for (int k = 0; k < nz; ++k) {
        const int idx = k * stride_c + c;
        const float dz_k = fmaxf(1.0f, dz[idx]);
        const float rdz = fmaxf(1.0e-5f, rho[idx]) * dz_k;
        const float T_raw = theta_in[idx] * exner[idx];
        const float T_in_b = (T_raw > 150.0f && T_raw < 360.0f) ? 1.0f : 0.0f;
        const float Tk = T_arr[k];
        const float a_T = a_B[k] * (4.0f * SIGMA_SB * Tk * Tk * Tk) * T_in_b;
        a_theta_in[idx] += a_T * exner[idx];
        a_exner[idx] += a_T * theta_in[idx];
        const float a_od_lw = a_eps[k] * (1.0f - eps[k]) * ((od_lw_arr[k] < 25.0f) ? 1.0f : 0.0f);
        a_dp[idx] += a_od_lw * K_CO2_LW * 1.0e-5f * ((dp[idx] > 1.0f) ? 1.0f : 0.0f);
        const float a_sw_wk = a_sw_w[k] + a_sw_w_tot;
        const float a_wv_path = a_pwv + a_od_lw * K_WV_LW + a_sw_wk * 0.012f;
        const float a_tk = a_tau_tot + a_od_lw * 0.65f + a_sw_wk * 0.015f;
        const float qv_k = sp_f32(qv[idx], 1.0e-6f);
        const float qc_k = spz_f32(qc[idx], 1.0e-6f);
        const float qi_k = spz_f32(qi[idx], 1.0e-6f);
        const float qs_k = spz_f32(qs[idx], 1.0e-6f);
        const float qg_k = spz_f32(qg[idx], 1.0e-6f);
        const float cloud = K_LIQ * qc_k + K_ICE * (qi_k + 0.35f * qs_k + 0.15f * qg_k);
        a_rho[idx] += (a_wv_path * qv_k + a_tk * cloud) * dz_k * ((rho[idx] > 1.0e-5f) ? 1.0f : 0.0f);
        a_qv[idx] += a_wv_path * rdz * dsp_f32(qv[idx], 1.0e-6f);
        a_qc[idx] += a_tk * K_LIQ * rdz * dsp_f32(qc[idx], 1.0e-6f);
        a_qi[idx] += a_tk * K_ICE * rdz * dsp_f32(qi[idx], 1.0e-6f);
        a_qs[idx] += a_tk * K_ICE * 0.35f * rdz * dsp_f32(qs[idx], 1.0e-6f);
        a_qg[idx] += a_tk * K_ICE * 0.15f * rdz * dsp_f32(qg[idx], 1.0e-6f);
    }
}
"""

# ---------------------------------------------------------------------------------------------------------------------
# surface layer, boundary layer, edge momentum, 2 m / 10 m diagnostics
# ---------------------------------------------------------------------------------------------------------------------
SURFACE_BL_SOURCE = _COMMON + r"""
#define KPBL 28
#define G_ACC 9.80665f
#define KAPPA 0.40f
#define P_REF 1.0e5f
#define RCP_AIR (287.0f / 1004.5f)
#define P_SFC_MIN 50000.0f

__device__ __forceinline__ void qvs_val_deriv_f32(float T, float p, float &qvs, float &dqvs_dT, float &dqvs_dp) {
    const float Tc = sclip_f32(T - 273.15f, -70.0f, 55.0f);
    const float dTc_dT = dsclip_f32(T - 273.15f, -70.0f, 55.0f);
    const float den = Tc + 243.5f;
    const float es = 611.2f * expf(17.67f * Tc / den);
    const float des_dTc = es * (17.67f * 243.5f / (den * den));
    const float p_raw = p - 0.378f * es;
    const float p_eff = fmaxf(p_raw, 1000.0f);
    const float p_in = (p_raw > 1000.0f) ? 1.0f : 0.0f;
    qvs = 0.622f * es / p_eff;
    const float dq_des = 0.622f * (p_eff + 0.378f * es * p_in) / (p_eff * p_eff);
    dqvs_dT = dq_des * des_dTc * dTc_dT;
    dqvs_dp = -0.622f * es * p_in / (p_eff * p_eff);
}

struct SfcState {
    float c_drag, chv, theta_s, q_sat_s, beta_q, h_kin, alpha_2h, alpha_10m, t2m, q2m, u10, v10;
    float u0, v0, th0, qv0, ts, ex0, ex_sfc, p_sfc, p_in, z1, z0;
    float V1, tv0, tvs, ri_raw, ri_eff, wu, rm, rp, fm_u, fh_u, fm_s, fh_s, fm, fh, cdn, chn;
    float dqsat_dTs, dqsat_dp, phi2_raw;
};

__device__ __forceinline__ SfcState eval_sfc_f32(
    float u0, float v0, float th0, float qv0, float ts, float rho0, float p0_lev, float ex0, float z1, float z0,
    float smois0, float vegfra, float landmask
) {
    SfcState s;
    s.u0 = u0; s.v0 = v0; s.th0 = th0; s.qv0 = qv0; s.ts = ts; s.ex0 = ex0; s.z1 = z1; s.z0 = z0;
    const float p_raw = p0_lev + rho0 * G_ACC * z1;
    s.p_in = (p_raw > P_SFC_MIN) ? 1.0f : 0.0f;
    s.p_sfc = fmaxf(P_SFC_MIN, p_raw);
    s.ex_sfc = powf(s.p_sfc / P_REF, RCP_AIR);
    s.theta_s = ts / s.ex_sfc;
    qvs_val_deriv_f32(ts, s.p_sfc, s.q_sat_s, s.dqsat_dTs, s.dqsat_dp);
    const float sm_eff = sclip_f32((smois0 - 0.04f) / 0.36f, 0.02f, 1.0f);
    s.beta_q = (landmask > 0.5f) ? (0.12f + 0.78f * sm_eff * (0.65f + 0.35f * vegfra)) : 1.0f;
    s.V1 = sqrtf(u0 * u0 + v0 * v0 + 0.25f);
    s.tv0 = th0 * (1.0f + 0.608f * qv0);
    const float q_sfc_eff = s.beta_q * s.q_sat_s + (1.0f - s.beta_q) * qv0;
    s.tvs = s.theta_s * (1.0f + 0.608f * q_sfc_eff);
    const float z0h = 0.1f * z0;
    const float ln_m = logf((z1 + z0) / z0);
    const float ln_h = logf((z1 + z0h) / z0h);
    s.cdn = (KAPPA * KAPPA) / (ln_m * ln_m);
    s.chn = (KAPPA * KAPPA) / (ln_m * ln_h);
    s.ri_raw = (G_ACC * z1 / fmaxf(200.0f, s.tv0)) * (s.tv0 - s.tvs) / (s.V1 * s.V1);
    s.ri_eff = sclip_f32(s.ri_raw, -5.0f, 2.0f);
    s.wu = sig_f32(-s.ri_eff / 0.08f);
    s.rm = sp_f32(-s.ri_eff, 0.05f);
    s.rp = sp_f32(s.ri_eff, 0.05f);
    const float zrat = sqrtf(fmaxf(1.0f, z1 / z0));
    const float sq_rm = sqrtf(s.rm + 1.0e-4f);
    s.fm_u = 1.0f + (9.4f * s.rm) / (1.0f + 9.4f * 7.4f * s.cdn * zrat * sq_rm);
    s.fh_u = 1.0f + (9.4f * s.rm) / (1.0f + 9.4f * 5.3f * s.chn * zrat * sq_rm);
    const float denom_s = 1.0f + 4.7f * s.rp;
    s.fm_s = 1.0f / (denom_s * denom_s);
    s.fh_s = s.fm_s;
    s.fm = 0.05f + sp_f32(s.wu * s.fm_u + (1.0f - s.wu) * s.fm_s - 0.05f, 0.02f);
    s.fh = 0.05f + sp_f32(s.wu * s.fh_u + (1.0f - s.wu) * s.fh_s - 0.05f, 0.02f);
    s.c_drag = s.cdn * s.fm * s.V1;
    s.chv = s.chn * s.fh * s.V1;
    s.h_kin = s.chv * (s.theta_s - th0);
    const float a2_base = logf((2.0f + z0h) / z0h) / ln_h;
    s.phi2_raw = a2_base + 0.12f * tanhf(-s.ri_eff * 2.5f);
    s.alpha_2h = sclip_f32(s.phi2_raw, 0.25f, 0.92f);
    s.t2m = ts + s.alpha_2h * (th0 * ex0 - ts);
    s.q2m = q_sfc_eff + s.alpha_2h * (qv0 - q_sfc_eff);
    s.alpha_10m = sclip_f32(logf((10.0f + z0) / z0) / ln_m, 0.60f, 1.05f);
    s.u10 = s.alpha_10m * u0;
    s.v10 = s.alpha_10m * v0;
    return s;
}

// reverse of eval_sfc_f32; a_p0 and a_rho0 reach the lowest level's pressure and density through the surface pressure
__device__ __forceinline__ void adj_sfc_f32(
    const SfcState &s,
    float a_c_drag, float a_chv, float a_theta_s, float a_q_sat_s, float a_h_kin,
    float a_t2m, float a_q2m, float a_u10, float a_v10,
    float &a_u0, float &a_v0, float &a_th0, float &a_qv0, float &a_ts, float &a_ex0, float &a_p0, float &a_rho0
) {
    const float q_sfc_eff = s.beta_q * s.q_sat_s + (1.0f - s.beta_q) * s.qv0;
    a_u0 += a_u10 * s.alpha_10m;
    a_v0 += a_v10 * s.alpha_10m;
    const float a_alpha2 = a_t2m * (s.th0 * s.ex0 - s.ts) + a_q2m * (s.qv0 - q_sfc_eff);
    a_ts += a_t2m * (1.0f - s.alpha_2h);
    a_th0 += a_t2m * s.alpha_2h * s.ex0;
    a_ex0 += a_t2m * s.alpha_2h * s.th0;
    const float a_qsfc = a_q2m * (1.0f - s.alpha_2h);
    a_qv0 += a_q2m * s.alpha_2h + a_qsfc * (1.0f - s.beta_q);
    a_q_sat_s += a_qsfc * s.beta_q;
    const float t_ri = tanhf(-s.ri_eff * 2.5f);
    float a_ri_eff = a_alpha2 * dsclip_f32(s.phi2_raw, 0.25f, 0.92f) * 0.12f * (1.0f - t_ri * t_ri) * (-2.5f);
    a_chv += a_h_kin * (s.theta_s - s.th0);
    a_theta_s += a_h_kin * s.chv;
    a_th0 -= a_h_kin * s.chv;
    const float a_fm = a_c_drag * s.cdn * s.V1;
    const float a_fh = a_chv * s.chn * s.V1;
    float a_V1 = a_c_drag * s.cdn * s.fm + a_chv * s.chn * s.fh;
    const float a_raw_fm = a_fm * dsp_f32(s.wu * s.fm_u + (1.0f - s.wu) * s.fm_s - 0.05f, 0.02f);
    const float a_raw_fh = a_fh * dsp_f32(s.wu * s.fh_u + (1.0f - s.wu) * s.fh_s - 0.05f, 0.02f);
    const float a_wu = a_raw_fm * (s.fm_u - s.fm_s) + a_raw_fh * (s.fh_u - s.fh_s);
    const float a_fm_u = a_raw_fm * s.wu;
    const float a_fh_u = a_raw_fh * s.wu;
    const float denom_s = 1.0f + 4.7f * s.rp;
    const float a_rp = (a_raw_fm + a_raw_fh) * (1.0f - s.wu) * (-2.0f * 4.7f / (denom_s * denom_s * denom_s));
    const float zrat = sqrtf(fmaxf(1.0f, s.z1 / s.z0));
    const float sq_rm = sqrtf(s.rm + 1.0e-4f);
    const float dsq_drm = 0.5f / sq_rm;
    const float dm = 1.0f + 9.4f * 7.4f * s.cdn * zrat * sq_rm;
    const float dh = 1.0f + 9.4f * 5.3f * s.chn * zrat * sq_rm;
    const float a_rm = a_fm_u * (9.4f * dm - 9.4f * s.rm * 9.4f * 7.4f * s.cdn * zrat * dsq_drm) / (dm * dm)
                     + a_fh_u * (9.4f * dh - 9.4f * s.rm * 9.4f * 5.3f * s.chn * zrat * dsq_drm) / (dh * dh);
    a_ri_eff += a_wu * s.wu * (1.0f - s.wu) * (-1.0f / 0.08f);
    a_ri_eff -= a_rm * dsp_f32(-s.ri_eff, 0.05f);
    a_ri_eff += a_rp * dsp_f32(s.ri_eff, 0.05f);
    const float a_ri_raw = a_ri_eff * dsclip_f32(s.ri_raw, -5.0f, 2.0f);
    const float tv0_c = fmaxf(200.0f, s.tv0);
    const float tv0_gt = (s.tv0 > 200.0f) ? 1.0f : 0.0f;
    const float fac = G_ACC * s.z1 / (s.V1 * s.V1);
    a_V1 += a_ri_raw * (-2.0f * s.ri_raw / s.V1);
    const float a_tv0 = a_ri_raw * fac * (1.0f / tv0_c - tv0_gt * (s.tv0 - s.tvs) / (tv0_c * tv0_c));
    const float a_tvs = -a_ri_raw * fac / tv0_c;
    a_theta_s += a_tvs * (1.0f + 0.608f * q_sfc_eff);
    const float a_qsfc_ri = a_tvs * s.theta_s * 0.608f;
    a_q_sat_s += a_qsfc_ri * s.beta_q;
    a_qv0 += a_qsfc_ri * (1.0f - s.beta_q);
    a_th0 += a_tv0 * (1.0f + 0.608f * s.qv0);
    a_qv0 += a_tv0 * s.th0 * 0.608f;
    a_u0 += a_V1 * (s.u0 / s.V1);
    a_v0 += a_V1 * (s.v0 / s.V1);
    a_ts += a_theta_s / s.ex_sfc + a_q_sat_s * s.dqsat_dTs;
    const float a_psfc = (a_theta_s * (-s.theta_s * RCP_AIR / s.p_sfc) + a_q_sat_s * s.dqsat_dp) * s.p_in;
    a_p0 += a_psfc;
    a_rho0 += a_psfc * G_ACC * s.z1;
}

// The Richardson number of the local closure is taken from N^2 and S^2 smoothed over three interfaces (weights 1/4,
// 1/2, 1/4; 2/3, 1/3 at the ends). THE BREAKAGE IT PREVENTS: with the interface's own N^2 / S^2, a two-level
// (2 dz) oscillation of theta changes the diffusivity in step with it, and the linearised mixing amplifies it: on the
// 3 km case the reverse grew such a mode about 2x a step in a cloudy, weakly sheared layer and the 15-minute
// gradient was 20 to 1000 times its finite difference. The smoothed N^2 does not see a 2 dz mode at all.
__device__ __forceinline__ float ri_filter_w(const int k, const int j, const int n) {
    if (n == 1) return (k == j) ? 1.0f : 0.0f;
    if (k == 0) return (j == 0) ? (2.0f / 3.0f) : ((j == 1) ? (1.0f / 3.0f) : 0.0f);
    if (k == n - 1) return (j == n - 1) ? (2.0f / 3.0f) : ((j == n - 2) ? (1.0f / 3.0f) : 0.0f);
    return (j == k) ? 0.5f : ((j == k - 1 || j == k + 1) ? 0.25f : 0.0f);
}

__device__ __forceinline__ void raw_n2_s2_f32(const int K, const float* u, const float* v, const float* th,
                                              const float* qv, const float* z_mid, float* N2r, float* S2r) {
    for (int k = 0; k < K - 1; ++k) {
        const float inv_dz = 1.0f / fmaxf(5.0f, z_mid[k + 1] - z_mid[k]);
        const float du = (u[k + 1] - u[k]) * inv_dz;
        const float dv = (v[k + 1] - v[k]) * inv_dz;
        S2r[k] = du * du + dv * dv + 1.0e-4f;
        const float tv_k = th[k] * (1.0f + 0.608f * qv[k]);
        const float tv_p = th[k + 1] * (1.0f + 0.608f * qv[k + 1]);
        N2r[k] = (G_ACC / fmaxf(200.0f, 0.5f * (tv_k + tv_p))) * (tv_p - tv_k) * inv_dz;
    }
}

__device__ __forceinline__ float ri_smooth_f32(const float* a, const int k, const int n) {
    float s = 0.0f;
    for (int j = (k > 0 ? k - 1 : 0); j <= (k < n - 1 ? k + 1 : n - 1); ++j) s += ri_filter_w(k, j, n) * a[j];
    return s;
}

// NOT inlined. THE BREAKAGE THIS PREVENTS: NVRTC 12.9 (cupy-cuda12x 14.2, sm_120) miscompiles this function when it is
// inlined into the boundary-layer kernels: the shear S2 read 2.505 where the same code gives 0.0301 (and -G, or this
// line, gives 0.0301), the diffusivities came out wrong and qv left the column at 1-6 kg/kg.
// test_ad_compiled_simplified_physics_gpu checks the forward against NumPy.
__device__ __noinline__ void eval_k_profile_f32(
    const int K, const float* u, const float* v, const float* th, const float* qv, const float* z_mid,
    const float h_kin, float* Km, float* Kh, float* S2_out, float* Ri_out, float* Klm, float* Klh, float* Knl,
    float &wstar_out, float &hpbl_out
) {
    const float L_INF = 120.0f, K_MAX = 220.0f, K_BG = 0.15f;
    const float h_pos = sp_f32(h_kin, 0.01f);
    const float hpbl = 400.0f + 1200.0f * tanhf(h_pos / 0.15f);
    hpbl_out = hpbl;
    const float wstar = powf((G_ACC / 300.0f) * h_pos * hpbl + 1.0e-4f, 1.0f / 3.0f);
    wstar_out = wstar;
    float N2r[KPBL], S2r[KPBL];
    raw_n2_s2_f32(K, u, v, th, qv, z_mid, N2r, S2r);
    for (int k = 0; k < K - 1; ++k) {
        const float S2 = ri_smooth_f32(S2r, k, K - 1);
        const float N2 = ri_smooth_f32(N2r, k, K - 1);
        const float Ri = sclip_f32(N2 / S2, -5.0f, 3.0f);
        S2_out[k] = S2;
        Ri_out[k] = Ri;
        const float z_if = 0.5f * (z_mid[k] + z_mid[k + 1]);
        const float lk = (KAPPA * z_if) / (1.0f + (KAPPA * z_if) / L_INF);
        const float base = lk * lk * sqrtf(S2);
        const float wu = sig_f32(-Ri / 0.10f);
        const float rm = sp_f32(-Ri, 0.05f);
        const float rp = sp_f32(Ri, 0.05f);
        const float dmr = 1.0f + 2.0f * sqrtf(rm + 1.0e-4f);
        const float fs = 1.0f / ((1.0f + 5.0f * rp) * (1.0f + 5.0f * rp));
        Klm[k] = base * (wu * (1.0f + 6.0f * rm / dmr) + (1.0f - wu) * fs);
        Klh[k] = base * (wu * (1.0f + 8.0f * rm / dmr) + (1.0f - wu) * fs);
        const float eta = z_if / hpbl;
        const float ome = sp_f32(1.0f - eta, 0.08f);
        Knl[k] = 0.65f * KAPPA * wstar * z_if * (ome * ome) * sig_f32((1.05f - eta) / 0.08f);
        Km[k] = K_BG + K_MAX * tanhf((Klm[k] + 0.75f * Knl[k]) / K_MAX);
        Kh[k] = K_BG + K_MAX * tanhf((Klh[k] + Knl[k]) / K_MAX);
    }
}

// NOT inlined, for the same NVRTC 12.9 miscompile as eval_k_profile_f32: inlined into the boundary-layer reverse kernel
// it gave reverse values of 1e31 where the same code built with -G, or with this line, matches finite differences to
// 4e-7 in double.
__device__ __noinline__ void thomas_fwd_f32(const int K, const float* a, const float* b, const float* c,
                                               const float* r, float* y) {
    float cp_t[KPBL], dp_t[KPBL];
    float inv0 = 1.0f / b[0];
    cp_t[0] = c[0] * inv0;
    dp_t[0] = r[0] * inv0;
    for (int k = 1; k < K; ++k) {
        const float inv = 1.0f / (b[k] - a[k] * cp_t[k - 1]);
        cp_t[k] = c[k] * inv;
        dp_t[k] = (r[k] - a[k] * dp_t[k - 1]) * inv;
    }
    y[K - 1] = dp_t[K - 1];
    for (int k = K - 2; k >= 0; --k) y[k] = dp_t[k] - cp_t[k] * y[k + 1];
}

// lam = A^-T ybar for the tridiagonal A = (a sub, b diagonal, c super)
__device__ __noinline__ void thomas_adj_f32(const int K, const float* a, const float* b, const float* c,
                                               const float* ybar, float* lam) {
    float aT[KPBL], cT[KPBL];
    aT[0] = 0.0f;
    for (int k = 1; k < K; ++k) aT[k] = c[k - 1];
    for (int k = 0; k < K - 1; ++k) cT[k] = a[k + 1];
    cT[K - 1] = 0.0f;
    thomas_fwd_f32(K, aT, b, cT, ybar, lam);
}

// the implicit diffusion matrices of the column (shared by forward and reverse)
__device__ __forceinline__ void bl_matrices_f32(
    const int K, const float dt, const float* zm, const float* dzk, const float* Km, const float* Kh,
    float* am, float* bm, float* cm, float* ah, float* bh, float* ch
) {
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f, fh_dn = 0.0f, fh_up = 0.0f;
        if (k > 0) {
            const float fac = dt / (dzk[k] * fmaxf(5.0f, zm[k] - zm[k - 1]));
            fm_dn = fac * Km[k - 1];
            fh_dn = fac * Kh[k - 1];
        }
        if (k < K - 1) {
            const float fac = dt / (dzk[k] * fmaxf(5.0f, zm[k + 1] - zm[k]));
            fm_up = fac * Km[k];
            fh_up = fac * Kh[k];
        }
        am[k] = -fm_dn; cm[k] = -fm_up; bm[k] = 1.0f + fm_dn + fm_up;
        ah[k] = -fh_dn; ch[k] = -fh_up; bh[k] = 1.0f + fh_dn + fh_up;
    }
}

extern "C" __global__ void simplified_sfc_bl_fwd_f32(
    const int nz, const int nCells, const float dt,
    const float* u_in, const float* v_in, const float* th_in,
    const float* qv_in, const float* rho, const float* pres,
    const float* exner, const float* z_mid, const float* dz,
    const float* tskin, const float* smois0, const float* vegfra,
    const float* landmask, const float* z0_arr, const float* keep_mask,
    const int stride_c,
    float* th_out, float* qv_out, float* chv_out,
    float* km_out, float* cdrag_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const int K = (nz < KPBL) ? nz : KPBL;
    for (int k = K; k < nz; ++k) {
        th_out[k * stride_c + c] = th_in[k * stride_c + c];
        qv_out[k * stride_c + c] = qv_in[k * stride_c + c];
    }
    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            th_out[k * stride_c + c] = th_in[k * stride_c + c];
            qv_out[k * stride_c + c] = qv_in[k * stride_c + c];
        }
        for (int k = 0; k < K - 1; ++k) km_out[k * stride_c + c] = 0.0f;
        cdrag_out[c] = 0.0f;
        chv_out[c] = 0.0f;
        return;
    }
    float u[KPBL], v[KPBL], th[KPBL], qv[KPBL], zm[KPBL], dzk[KPBL];
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        u[k] = u_in[idx]; v[k] = v_in[idx]; th[k] = th_in[idx]; qv[k] = qv_in[idx];
        zm[k] = z_mid[idx]; dzk[k] = fmaxf(1.0f, dz[idx]);
    }
    const SfcState sfc = eval_sfc_f32(u[0], v[0], th[0], qv[0], tskin[c], fmaxf(1.0e-5f, rho[c]), pres[c], exner[c],
                                      fmaxf(2.0f, zm[0]), fmaxf(1.0e-4f, z0_arr[c]), smois0[c], vegfra[c], landmask[c]);
    cdrag_out[c] = sfc.c_drag;
    chv_out[c] = sfc.chv;
    float Km[KPBL], Kh[KPBL], S2[KPBL], Ri[KPBL], Klm[KPBL], Klh[KPBL], Knl[KPBL];
    float wstar = 0.0f, hpbl = 0.0f;
    eval_k_profile_f32(K, u, v, th, qv, zm, sfc.h_kin, Km, Kh, S2, Ri, Klm, Klh, Knl, wstar, hpbl);
    for (int k = 0; k < K - 1; ++k) km_out[k * stride_c + c] = Km[k];
    float am[KPBL], bm[KPBL], cm[KPBL], ah[KPBL], bh[KPBL], ch[KPBL];
    bl_matrices_f32(K, dt, zm, dzk, Km, Kh, am, bm, cm, ah, bh, ch);
    const float fac_h0 = dt * sfc.chv / dzk[0];
    bh[0] += fac_h0;
    float rhs_th[KPBL], bq[KPBL], rhs_qv[KPBL];
    for (int k = 0; k < K; ++k) { rhs_th[k] = th[k]; bq[k] = bh[k]; rhs_qv[k] = qv[k]; }
    rhs_th[0] += fac_h0 * sfc.theta_s;
    bq[0] = (bh[0] - fac_h0) + fac_h0 * sfc.beta_q;
    rhs_qv[0] += fac_h0 * sfc.beta_q * sfc.q_sat_s;
    float yth[KPBL], yqv[KPBL];
    thomas_fwd_f32(K, ah, bh, ch, rhs_th, yth);
    thomas_fwd_f32(K, ah, bq, ch, rhs_qv, yqv);
    for (int k = 0; k < K; ++k) {
        th_out[k * stride_c + c] = yth[k];
        qv_out[k * stride_c + c] = yqv[k];
    }
}

extern "C" __global__ void simplified_sfc_bl_ad_f32(
    const int nz, const int nCells, const float dt,
    const float* u_in, const float* v_in, const float* th_in,
    const float* qv_in, const float* rho, const float* pres,
    const float* exner, const float* z_mid, const float* dz,
    const float* tskin, const float* smois0, const float* vegfra,
    const float* landmask, const float* z0_arr, const float* keep_mask,
    const int stride_c,
    const float* a_th_out, const float* a_qv_out, const float* a_chv_out,
    const float* a_km_ext, const float* a_cdrag_ext,
    float* a_u_in, float* a_v_in, float* a_th_in, float* a_qv_in,
    float* a_tskin, float* a_rho0, float* a_p0
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const int K = (nz < KPBL) ? nz : KPBL;
    for (int k = K; k < nz; ++k) {
        a_th_in[k * stride_c + c] += a_th_out[k * stride_c + c];
        a_qv_in[k * stride_c + c] += a_qv_out[k * stride_c + c];
    }
    if (keep_mask[c] <= 0.0f) {
        for (int k = 0; k < K; ++k) {
            a_th_in[k * stride_c + c] += a_th_out[k * stride_c + c];
            a_qv_in[k * stride_c + c] += a_qv_out[k * stride_c + c];
        }
        return;
    }
    float u[KPBL], v[KPBL], th[KPBL], qv[KPBL], zm[KPBL], dzk[KPBL];
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        u[k] = u_in[idx]; v[k] = v_in[idx]; th[k] = th_in[idx]; qv[k] = qv_in[idx];
        zm[k] = z_mid[idx]; dzk[k] = fmaxf(1.0f, dz[idx]);
    }
    const SfcState sfc = eval_sfc_f32(u[0], v[0], th[0], qv[0], tskin[c], fmaxf(1.0e-5f, rho[c]), pres[c], exner[c],
                                      fmaxf(2.0f, zm[0]), fmaxf(1.0e-4f, z0_arr[c]), smois0[c], vegfra[c], landmask[c]);
    float Km[KPBL], Kh[KPBL], S2[KPBL], Ri[KPBL], Klm[KPBL], Klh[KPBL], Knl[KPBL];
    float wstar = 0.0f, hpbl = 0.0f;
    eval_k_profile_f32(K, u, v, th, qv, zm, sfc.h_kin, Km, Kh, S2, Ri, Klm, Klh, Knl, wstar, hpbl);
    float am[KPBL], bm[KPBL], cm[KPBL], ah[KPBL], bh[KPBL], ch[KPBL];
    bl_matrices_f32(K, dt, zm, dzk, Km, Kh, am, bm, cm, ah, bh, ch);
    const float fac_h0 = dt * sfc.chv / dzk[0];
    bh[0] += fac_h0;
    float rhs_th[KPBL], bq[KPBL], rhs_qv[KPBL];
    for (int k = 0; k < K; ++k) { rhs_th[k] = th[k]; bq[k] = bh[k]; rhs_qv[k] = qv[k]; }
    rhs_th[0] += fac_h0 * sfc.theta_s;
    bq[0] = (bh[0] - fac_h0) + fac_h0 * sfc.beta_q;
    rhs_qv[0] += fac_h0 * sfc.beta_q * sfc.q_sat_s;
    float yth[KPBL], yqv[KPBL];
    thomas_fwd_f32(K, ah, bh, ch, rhs_th, yth);
    thomas_fwd_f32(K, ah, bq, ch, rhs_qv, yqv);

    float yb[KPBL], lam_th[KPBL], lam_qv[KPBL];
    for (int k = 0; k < K; ++k) yb[k] = a_th_out[k * stride_c + c];
    thomas_adj_f32(K, ah, bh, ch, yb, lam_th);
    for (int k = 0; k < K; ++k) yb[k] = a_qv_out[k * stride_c + c];
    thomas_adj_f32(K, ah, bq, ch, yb, lam_qv);

    float au[KPBL], av[KPBL], ath[KPBL], aqv[KPBL];
    for (int k = 0; k < K; ++k) { au[k] = 0.0f; av[k] = 0.0f; ath[k] = lam_th[k]; aqv[k] = lam_qv[k]; }
    float a_Km[KPBL], a_Kh[KPBL];
    for (int k = 0; k < K - 1; ++k) { a_Km[k] = a_km_ext[k * stride_c + c]; a_Kh[k] = 0.0f; }
    a_Km[K - 1] = 0.0f; a_Kh[K - 1] = 0.0f;
    // the matrices' entries: a_A(i,j) = -lam_i y_j; Kh[k] sits in rows k (super, diagonal) and k+1 (sub, diagonal)
    for (int k = 0; k < K; ++k) {
        const float a_bh = -(lam_th[k] * yth[k]) - (lam_qv[k] * yqv[k]);
        if (k > 0) {
            const float fac = dt / (dzk[k] * fmaxf(5.0f, zm[k] - zm[k - 1]));
            const float a_ah = -(lam_th[k] * yth[k - 1] + lam_qv[k] * yqv[k - 1]);
            a_Kh[k - 1] += fac * (a_bh - a_ah);
        }
        if (k < K - 1) {
            const float fac = dt / (dzk[k] * fmaxf(5.0f, zm[k + 1] - zm[k]));
            const float a_ch = -(lam_th[k] * yth[k + 1] + lam_qv[k] * yqv[k + 1]);
            a_Kh[k] += fac * (a_bh - a_ch);
        }
    }
    const float a_c_drag = a_cdrag_ext[c];
    const float a_chv = a_chv_out[c]
                      + (-(lam_th[0] * yth[0]) + lam_th[0] * sfc.theta_s) * (dt / dzk[0])
                      + (-(lam_qv[0] * yqv[0]) + lam_qv[0] * sfc.q_sat_s) * (dt * sfc.beta_q / dzk[0]);
    const float a_theta_s = lam_th[0] * fac_h0;
    const float a_q_sat_s = lam_qv[0] * fac_h0 * sfc.beta_q;

    const float L_INF = 120.0f, K_MAX = 220.0f;
    const float h_pos = sp_f32(sfc.h_kin, 0.01f);
    float a_wstar = 0.0f, a_hpbl = 0.0f;
    float N2r[KPBL], S2r[KPBL], aN2s[KPBL], aS2s[KPBL];
    raw_n2_s2_f32(K, u, v, th, qv, zm, N2r, S2r);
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
        a_hpbl += a_knl * 0.65f * KAPPA * wstar * z_if * (2.0f * ome * dome_deta * sig_c + ome * ome * dsig_deta)
                  * (-eta / hpbl);
        const float lk = (KAPPA * z_if) / (1.0f + (KAPPA * z_if) / L_INF);
        const float sqS2 = sqrtf(S2[k]);
        const float base = lk * lk * sqS2;
        const float ri = Ri[k];
        const float wu = sig_f32(-ri / 0.10f);
        const float rm = sp_f32(-ri, 0.05f);
        const float rp = sp_f32(ri, 0.05f);
        const float sq_rm = sqrtf(rm + 1.0e-4f);
        const float dmr = 1.0f + 2.0f * sq_rm;
        const float fm_u = 1.0f + 6.0f * rm / dmr;
        const float fh_u = 1.0f + 8.0f * rm / dmr;
        const float ds = 1.0f + 5.0f * rp;
        const float fs = 1.0f / (ds * ds);
        const float fm = wu * fm_u + (1.0f - wu) * fs;
        const float fh = wu * fh_u + (1.0f - wu) * fs;
        const float a_base = a_klm * fm + a_klh * fh;
        const float a_fm = a_klm * base;
        const float a_fh = a_klh * base;
        const float d_rm_fac = (dmr - rm / sq_rm) / (dmr * dmr);
        const float a_rm_l = (6.0f * a_fm * wu + 8.0f * a_fh * wu) * d_rm_fac;
        const float a_rp_l = (a_fm + a_fh) * (1.0f - wu) * (-10.0f / (ds * ds * ds));
        const float a_ri_k = (a_fm * (fm_u - fs) + a_fh * (fh_u - fs)) * wu * (1.0f - wu) * (-1.0f / 0.10f)
                           - a_rm_l * dsp_f32(-ri, 0.05f) + a_rp_l * dsp_f32(ri, 0.05f);
        const float N2 = ri_smooth_f32(N2r, k, K - 1);
        const float a_ri_raw = a_ri_k * dsclip_f32(N2 / S2[k], -5.0f, 3.0f);
        aN2s[k] = a_ri_raw / S2[k];
        aS2s[k] = a_base * (0.5f * lk * lk / sqS2) - a_ri_raw * (N2 / (S2[k] * S2[k]));
    }
    // the smoothing's transpose, then the raw N^2 and S^2 of each interface back to the column
    for (int k = 0; k < K - 1; ++k) {
        const int n = K - 1;
        float a_N2 = 0.0f, a_S2 = 0.0f;
        for (int i = (k > 0 ? k - 1 : 0); i <= (k < n - 1 ? k + 1 : n - 1); ++i) {
            a_N2 += ri_filter_w(i, k, n) * aN2s[i];
            a_S2 += ri_filter_w(i, k, n) * aS2s[i];
        }
        const float inv_dz = 1.0f / fmaxf(5.0f, zm[k + 1] - zm[k]);
        const float tv_k = th[k] * (1.0f + 0.608f * qv[k]);
        const float tv_p = th[k + 1] * (1.0f + 0.608f * qv[k + 1]);
        const float tv_m_raw = 0.5f * (tv_k + tv_p);
        const float tv_m = fmaxf(200.0f, tv_m_raw);
        const float tv_m_gt = (tv_m_raw > 200.0f) ? 1.0f : 0.0f;
        const float du = (u[k + 1] - u[k]) * inv_dz;
        const float dv = (v[k + 1] - v[k]) * inv_dz;
        au[k + 1] += a_S2 * 2.0f * du * inv_dz;
        au[k] -= a_S2 * 2.0f * du * inv_dz;
        av[k + 1] += a_S2 * 2.0f * dv * inv_dz;
        av[k] -= a_S2 * 2.0f * dv * inv_dz;
        const float a_tvp = a_N2 * (G_ACC * inv_dz) * (1.0f / tv_m - 0.5f * tv_m_gt * (tv_p - tv_k) / (tv_m * tv_m));
        const float a_tvk = a_N2 * (G_ACC * inv_dz) * (-1.0f / tv_m - 0.5f * tv_m_gt * (tv_p - tv_k) / (tv_m * tv_m));
        ath[k + 1] += a_tvp * (1.0f + 0.608f * qv[k + 1]);
        aqv[k + 1] += a_tvp * th[k + 1] * 0.608f;
        ath[k] += a_tvk * (1.0f + 0.608f * qv[k]);
        aqv[k] += a_tvk * th[k] * 0.608f;
    }
    const float w_arg = (G_ACC / 300.0f) * h_pos * hpbl + 1.0e-4f;
    const float a_warg = a_wstar * (1.0f / 3.0f) * (wstar / w_arg);
    a_hpbl += a_warg * (G_ACC / 300.0f) * h_pos;
    const float th_hp = tanhf(h_pos / 0.15f);
    const float a_hpos = a_warg * (G_ACC / 300.0f) * hpbl + a_hpbl * (1200.0f / 0.15f) * (1.0f - th_hp * th_hp);
    const float a_h_kin = a_hpos * dsp_f32(sfc.h_kin, 0.01f);
    float a_ts_loc = 0.0f, a_ex0 = 0.0f, a_p_loc = 0.0f, a_r_loc = 0.0f;
    adj_sfc_f32(sfc, a_c_drag, a_chv, a_theta_s, a_q_sat_s, a_h_kin, 0.0f, 0.0f, 0.0f, 0.0f,
                au[0], av[0], ath[0], aqv[0], a_ts_loc, a_ex0, a_p_loc, a_r_loc);
    a_tskin[c] += a_ts_loc;
    a_p0[c] += a_p_loc;
    a_rho0[c] += a_r_loc * ((rho[c] > 1.0e-5f) ? 1.0f : 0.0f);
    for (int k = 0; k < K; ++k) {
        const int idx = k * stride_c + c;
        a_u_in[idx] += au[k];
        a_v_in[idx] += av[k];
        a_th_in[idx] += ath[k];
        a_qv_in[idx] += aqv[k];
    }
}

extern "C" __global__ void simplified_sfc_diag_fwd_f32(
    const int nCells,
    const float* u0, const float* v0, const float* th0,
    const float* qv0, const float* rho0, const float* p0,
    const float* ex0, const float* z1, const float* tskin,
    const float* smois0, const float* vegfra, const float* landmask,
    const float* z0_arr,
    float* t2m, float* q2m, float* u10, float* v10
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const SfcState s = eval_sfc_f32(u0[c], v0[c], th0[c], qv0[c], tskin[c], fmaxf(1.0e-5f, rho0[c]), p0[c], ex0[c],
                                    fmaxf(2.0f, z1[c]), fmaxf(1.0e-4f, z0_arr[c]), smois0[c], vegfra[c], landmask[c]);
    t2m[c] = s.t2m;
    q2m[c] = s.q2m;
    u10[c] = s.u10;
    v10[c] = s.v10;
}

extern "C" __global__ void simplified_sfc_diag_ad_f32(
    const int nCells,
    const float* u0, const float* v0, const float* th0,
    const float* qv0, const float* rho0, const float* p0,
    const float* ex0, const float* z1, const float* tskin,
    const float* smois0, const float* vegfra, const float* landmask,
    const float* z0_arr,
    const float* a_t2m, const float* a_q2m, const float* a_u10,
    const float* a_v10,
    float* a_u0, float* a_v0, float* a_th0, float* a_qv0,
    float* a_tskin, float* a_ex0, float* a_p0, float* a_rho0
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    const SfcState s = eval_sfc_f32(u0[c], v0[c], th0[c], qv0[c], tskin[c], fmaxf(1.0e-5f, rho0[c]), p0[c], ex0[c],
                                    fmaxf(2.0f, z1[c]), fmaxf(1.0e-4f, z0_arr[c]), smois0[c], vegfra[c], landmask[c]);
    float au = 0.0f, av = 0.0f, ath = 0.0f, aqv = 0.0f, ats = 0.0f, aex = 0.0f, ap = 0.0f, ar = 0.0f;
    adj_sfc_f32(s, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, a_t2m[c], a_q2m[c], a_u10[c], a_v10[c],
                au, av, ath, aqv, ats, aex, ap, ar);
    a_u0[c] += au;
    a_v0[c] += av;
    a_th0[c] += ath;
    a_qv0[c] += aqv;
    a_tskin[c] += ats;
    a_ex0[c] += aex;
    a_p0[c] += ap;
    a_rho0[c] += ar * ((rho0[c] > 1.0e-5f) ? 1.0f : 0.0f);
}

// implicit vertical diffusion of the edge normal wind with the averaged cell diffusivity and surface drag
extern "C" __global__ void simplified_edge_momentum_fwd_f32(
    const int nz, const int nEdges, const float dt,
    const int* coe_c0, const int* coe_c1, const float* edge_keep,
    const float* ue_in, const float* km_cell, const float* cdrag_cell,
    const float* z_mid, const float* dz_cell, const int stride_e, const int stride_c,
    float* ue_out
) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int K = (nz < KPBL) ? nz : KPBL;
    for (int k = K; k < nz; ++k) ue_out[k * stride_e + e] = ue_in[k * stride_e + e];
    if (edge_keep[e] <= 0.0f) {
        for (int k = 0; k < K; ++k) ue_out[k * stride_e + e] = ue_in[k * stride_e + e];
        return;
    }
    const int c0 = coe_c0[e], c1 = coe_c1[e];
    float u[KPBL], zm[KPBL], dzk[KPBL], Km[KPBL];
    for (int k = 0; k < K; ++k) {
        u[k] = ue_in[k * stride_e + e];
        zm[k] = 0.5f * (z_mid[k * stride_c + c0] + z_mid[k * stride_c + c1]);
        dzk[k] = fmaxf(1.0f, 0.5f * (dz_cell[k * stride_c + c0] + dz_cell[k * stride_c + c1]));
    }
    for (int k = 0; k < K - 1; ++k) Km[k] = 0.5f * (km_cell[k * stride_c + c0] + km_cell[k * stride_c + c1]);
    float am[KPBL], bm[KPBL], cm[KPBL], yu[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        if (k > 0) fm_dn = (dt / (dzk[k] * fmaxf(5.0f, zm[k] - zm[k - 1]))) * Km[k - 1];
        if (k < K - 1) fm_up = (dt / (dzk[k] * fmaxf(5.0f, zm[k + 1] - zm[k]))) * Km[k];
        am[k] = -fm_dn; cm[k] = -fm_up; bm[k] = 1.0f + fm_dn + fm_up;
    }
    bm[0] += dt * 0.5f * (cdrag_cell[c0] + cdrag_cell[c1]) / dzk[0];
    thomas_fwd_f32(K, am, bm, cm, u, yu);
    for (int k = 0; k < K; ++k) ue_out[k * stride_e + e] = yu[k];
}

extern "C" __global__ void simplified_edge_momentum_ad_f32(
    const int nz, const int nEdges, const float dt,
    const int* coe_c0, const int* coe_c1, const float* edge_keep,
    const float* ue_in, const float* km_cell, const float* cdrag_cell,
    const float* z_mid, const float* dz_cell, const int stride_e, const int stride_c,
    const float* a_ue_out,
    float* a_ue_in, float* a_km_edge, float* a_cdrag_edge
) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges) return;
    const int K = (nz < KPBL) ? nz : KPBL;
    for (int k = K; k < nz; ++k) a_ue_in[k * stride_e + e] += a_ue_out[k * stride_e + e];
    if (edge_keep[e] <= 0.0f) {
        for (int k = 0; k < K; ++k) a_ue_in[k * stride_e + e] += a_ue_out[k * stride_e + e];
        return;
    }
    const int c0 = coe_c0[e], c1 = coe_c1[e];
    float u[KPBL], zm[KPBL], dzk[KPBL], Km[KPBL];
    for (int k = 0; k < K; ++k) {
        u[k] = ue_in[k * stride_e + e];
        zm[k] = 0.5f * (z_mid[k * stride_c + c0] + z_mid[k * stride_c + c1]);
        dzk[k] = fmaxf(1.0f, 0.5f * (dz_cell[k * stride_c + c0] + dz_cell[k * stride_c + c1]));
    }
    for (int k = 0; k < K - 1; ++k) Km[k] = 0.5f * (km_cell[k * stride_c + c0] + km_cell[k * stride_c + c1]);
    float am[KPBL], bm[KPBL], cm[KPBL], yu[KPBL], ybar[KPBL], lam[KPBL];
    for (int k = 0; k < K; ++k) {
        float fm_dn = 0.0f, fm_up = 0.0f;
        if (k > 0) fm_dn = (dt / (dzk[k] * fmaxf(5.0f, zm[k] - zm[k - 1]))) * Km[k - 1];
        if (k < K - 1) fm_up = (dt / (dzk[k] * fmaxf(5.0f, zm[k + 1] - zm[k]))) * Km[k];
        am[k] = -fm_dn; cm[k] = -fm_up; bm[k] = 1.0f + fm_dn + fm_up;
        ybar[k] = a_ue_out[k * stride_e + e];
    }
    bm[0] += dt * 0.5f * (cdrag_cell[c0] + cdrag_cell[c1]) / dzk[0];
    thomas_fwd_f32(K, am, bm, cm, u, yu);
    thomas_adj_f32(K, am, bm, cm, ybar, lam);
    for (int k = 0; k < K; ++k) a_ue_in[k * stride_e + e] += lam[k];
    // the edge's own cotangent of its (averaged) drag and diffusivity; each cell gathers half of each of its edges'
    // afterwards (SimplifiedSurfaceBoundaryLayerF32.edge_momentum_adjoint): no atomics, so the reverse repeats
    // byte for byte
    a_cdrag_edge[e] = -(lam[0] * yu[0]) * (dt / dzk[0]);
    for (int k = 0; k < K - 1; ++k) {
        const float dz_if = fmaxf(5.0f, zm[k + 1] - zm[k]);
        const float fac_k = dt / (dzk[k] * dz_if);
        const float fac_p = dt / (dzk[k + 1] * dz_if);
        a_km_edge[k * stride_e + e] = fac_k * (lam[k] * (yu[k + 1] - yu[k])) + fac_p * (lam[k + 1] * (yu[k] - yu[k + 1]));
    }
}
"""

# ---------------------------------------------------------------------------------------------------------------------
# two-layer force-restore land
# ---------------------------------------------------------------------------------------------------------------------
LAND_SOURCE = _COMMON + r"""
#define SIGMA_SB 5.670374e-8f
#define EMISS_LAND 0.97f
#define CP_AIR 1004.5f
#define LV_WATER 2.5e6f
#define G_ACC 9.80665f
#define P_REF 1.0e5f
#define RCP_AIR (287.0f / 1004.5f)
#define P_SFC_MIN 50000.0f

__device__ __forceinline__ void qvs_d1_d2_f32(float T, float p, float &qvs, float &dq_dT, float &d2q_dT2) {
    const float Tc = fmaxf(-70.0f, fminf(55.0f, T - 273.15f));
    const float act = ((T - 273.15f) > -70.0f && (T - 273.15f) < 55.0f) ? 1.0f : 0.0f;
    const float inv_d = 1.0f / (Tc + 243.5f);
    const float alpha = 17.67f * 243.5f * inv_d * inv_d;
    const float dalpha = -2.0f * alpha * inv_d;
    qvs = 0.622f * 611.2f * expf(17.67f * Tc * inv_d) / p;
    dq_dT = qvs * alpha * act;
    d2q_dT2 = qvs * (alpha * alpha + dalpha) * act;
}

struct LandStep {
    float Ts, T1, r0, p_sfc, p_in, ex_sfc, g1, g2, beta_q, qsat, dqsat, d2qsat, chv_c, k_h, k_q;
    float a11, a12, a21, a22, dTs, dT1;
};

__device__ __forceinline__ LandStep land_step_f32(
    float Ts, float T1, float tdeep, float sw, float lw, float chv, float th0, float qv0, float rho0, float p0,
    float z1, float alb, float sm, float vf, float dt
) {
    LandStep L;
    L.Ts = Ts; L.T1 = T1;
    L.r0 = fmaxf(1.0e-5f, rho0);
    const float p_raw = p0 + L.r0 * G_ACC * fmaxf(2.0f, z1);
    L.p_in = (p_raw > P_SFC_MIN) ? 1.0f : 0.0f;
    L.p_sfc = fmaxf(P_SFC_MIN, p_raw);
    L.ex_sfc = powf(L.p_sfc / P_REF, RCP_AIR);
    const float C_skin = 4.5e4f * (0.85f + 0.50f * sm);
    const float C_soil = 2.2e5f * (0.75f + 1.00f * sm);
    const float lam_s = 0.55f + 1.45f * sm;
    L.g1 = lam_s / 0.05f;
    L.g2 = lam_s / 0.25f;
    L.beta_q = 0.12f + 0.78f * sclip_f32((sm - 0.04f) / 0.36f, 0.02f, 1.0f) * (0.65f + 0.35f * vf);
    qvs_d1_d2_f32(Ts, L.p_sfc, L.qsat, L.dqsat, L.d2qsat);
    L.chv_c = fmaxf(0.0f, chv);
    L.k_h = L.r0 * CP_AIR * L.chv_c / L.ex_sfc;
    L.k_q = L.r0 * LV_WATER * L.chv_c * L.beta_q;
    const float Ts2 = Ts * Ts;
    const float F_s = (1.0f - alb) * sw + EMISS_LAND * lw - EMISS_LAND * SIGMA_SB * Ts2 * Ts2
                    - L.k_h * (Ts - th0 * L.ex_sfc) - L.k_q * (L.qsat - qv0) - L.g1 * (Ts - T1);
    L.a11 = C_skin / dt + 4.0f * EMISS_LAND * SIGMA_SB * Ts2 * Ts + L.k_h + L.k_q * L.dqsat + L.g1;
    L.a12 = -L.g1;
    L.a21 = -L.g1;
    L.a22 = C_soil / dt + L.g1 + L.g2;
    const float r2 = L.g1 * (Ts - T1) - L.g2 * (T1 - tdeep);
    const float inv_det = 1.0f / (L.a11 * L.a22 - L.a12 * L.a21);
    L.dTs = (L.a22 * F_s - L.a12 * r2) * inv_det;
    L.dT1 = (-L.a21 * F_s + L.a11 * r2) * inv_det;
    return L;
}

extern "C" __global__ void force_restore_land_fwd_f32(
    const int nCells, const float dt,
    const float* tskin_in, const float* tsoil_in, const float* tdeep,
    const float* sw_down, const float* lw_down, const float* chv,
    const float* th0, const float* qv0, const float* rho0,
    const float* p0, const float* z1, const float* albedo,
    const float* smois0, const float* vegfra, const float* landmask,
    const float* keep_mask,
    float* tskin_out, float* tsoil_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    if (keep_mask[c] <= 0.0f || landmask[c] <= 0.5f) {
        tskin_out[c] = tskin_in[c];
        tsoil_out[c] = tsoil_in[c];
        return;
    }
    const LandStep L = land_step_f32(tskin_in[c], tsoil_in[c], tdeep[c], sw_down[c], lw_down[c], chv[c], th0[c], qv0[c],
                                     rho0[c], p0[c], z1[c], albedo[c], smois0[c], vegfra[c], dt);
    tskin_out[c] = L.Ts + L.dTs;
    tsoil_out[c] = L.T1 + L.dT1;
}

extern "C" __global__ void force_restore_land_ad_f32(
    const int nCells, const float dt,
    const float* tskin_in, const float* tsoil_in, const float* tdeep,
    const float* sw_down, const float* lw_down, const float* chv,
    const float* th0, const float* qv0, const float* rho0,
    const float* p0, const float* z1, const float* albedo,
    const float* smois0, const float* vegfra, const float* landmask,
    const float* keep_mask,
    const float* a_tskin_out, const float* a_tsoil_out,
    float* a_tskin_in, float* a_tsoil_in, float* a_sw_down,
    float* a_lw_down, float* a_chv, float* a_th0, float* a_qv0,
    float* a_rho0, float* a_p0
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nCells) return;
    if (keep_mask[c] <= 0.0f || landmask[c] <= 0.5f) {
        a_tskin_in[c] += a_tskin_out[c];
        a_tsoil_in[c] += a_tsoil_out[c];
        return;
    }
    const float t0 = th0[c], q0 = qv0[c], alb = albedo[c];
    const LandStep L = land_step_f32(tskin_in[c], tsoil_in[c], tdeep[c], sw_down[c], lw_down[c], chv[c], t0, q0,
                                     rho0[c], p0[c], z1[c], alb, smois0[c], vegfra[c], dt);
    const float Ts = L.Ts, Ts2 = Ts * Ts, Ts3 = Ts2 * Ts;
    const float a_dTs = a_tskin_out[c], a_dT1 = a_tsoil_out[c];
    const float inv_det = 1.0f / (L.a11 * L.a22 - L.a12 * L.a21);
    const float lam1 = (L.a22 * a_dTs - L.a21 * a_dT1) * inv_det;
    const float lam2 = (-L.a12 * a_dTs + L.a11 * a_dT1) * inv_det;
    const float a_r1 = lam1, a_r2 = lam2, a_a11 = -lam1 * L.dTs;
    float a_Ts = a_dTs + a_r2 * L.g1;
    float a_T1 = a_dT1 - a_r2 * (L.g1 + L.g2);
    a_sw_down[c] += a_r1 * (1.0f - alb);
    a_lw_down[c] += a_r1 * EMISS_LAND;
    a_Ts += a_r1 * (-4.0f * EMISS_LAND * SIGMA_SB * Ts3 - L.k_h - L.k_q * L.dqsat - L.g1);
    a_T1 += a_r1 * L.g1;
    a_th0[c] += a_r1 * L.k_h * L.ex_sfc;
    a_qv0[c] += a_r1 * L.k_q;
    a_Ts += a_a11 * (12.0f * EMISS_LAND * SIGMA_SB * Ts2 + L.k_q * L.d2qsat);
    // k_h, k_q enter F_s and a11; ex_sfc, qsat and its slope enter through the surface pressure
    const float a_kh = -a_r1 * (Ts - t0 * L.ex_sfc) + a_a11;
    const float a_kq = -a_r1 * (L.qsat - q0) + a_a11 * L.dqsat;
    // k_h = r0 cp chv / ex_sfc and k_q = r0 Lv chv beta: per unit of chv, and per unit of r0
    const float kh_unit = L.r0 * CP_AIR / L.ex_sfc;
    const float kq_unit = L.r0 * LV_WATER * L.beta_q;
    a_chv[c] += (a_kh * kh_unit + a_kq * kq_unit) * ((chv[c] > 0.0f) ? 1.0f : 0.0f);
    const float a_ex = a_r1 * L.k_h * t0 - a_kh * L.k_h / L.ex_sfc;
    const float a_qsat = -a_r1 * L.k_q;
    const float a_dqsat = a_a11 * L.k_q;
    // ex_sfc = (p/p_ref)^rcp, qsat and its slope go as 1/p
    const float a_p = (a_ex * RCP_AIR * L.ex_sfc - a_qsat * L.qsat - a_dqsat * L.dqsat) / L.p_sfc * L.p_in;
    a_p0[c] += a_p;
    a_rho0[c] += ((a_kh * L.chv_c * CP_AIR / L.ex_sfc + a_kq * L.chv_c * LV_WATER * L.beta_q)
                  + a_p * G_ACC * fmaxf(2.0f, z1[c])) * ((rho0[c] > 1.0e-5f) ? 1.0f : 0.0f);
    a_tskin_in[c] += a_Ts;
    a_tsoil_in[c] += a_T1;
}
"""


def solar_cosz(lat_rad, lon_rad, utc_epoch_s: float):
    """cos(solar zenith angle) at the cells, single precision on the card (NOAA general solar position formulas)."""
    import cupy as cp
    import numpy as np
    t = _dt.datetime.fromtimestamp(float(utc_epoch_s), tz=_dt.timezone.utc)
    doy = t.timetuple().tm_yday
    utc_hr = t.hour + t.minute / 60.0 + t.second / 3600.0
    gamma = 2.0 * math.pi * (doy - 1 + (utc_hr - 12.0) / 24.0) / 365.0
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma) - 0.006758 * math.cos(2 * gamma)
            + 0.000907 * math.sin(2 * gamma) - 0.002697 * math.cos(3 * gamma) + 0.001480 * math.sin(3 * gamma))
    eqtime_min = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                           - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    lon_deg = lon_rad * np.float32(180.0 / math.pi)
    lon_deg = cp.where(lon_deg > np.float32(180.0), lon_deg - np.float32(360.0), lon_deg)
    tst_min = np.float32(utc_hr * 60.0 + eqtime_min) + np.float32(4.0) * lon_deg
    ha_rad = (tst_min * np.float32(0.25) - np.float32(180.0)) * np.float32(math.pi / 180.0)
    cosz = cp.sin(lat_rad) * np.float32(math.sin(decl)) + cp.cos(lat_rad) * np.float32(math.cos(decl)) * cp.cos(ha_rad)
    return cosz.astype(cp.float32)


# ---------------------------------------------------------------------------------------------------------------------
# modules and launchers
# ---------------------------------------------------------------------------------------------------------------------
_DOUBLE_HEADER = r"""
#define expf(x) exp((double)(x))
#define logf(x) log((double)(x))
#define log1pf(x) log1p((double)(x))
#define powf(x, y) pow((double)(x), (double)(y))
#define sqrtf(x) sqrt((double)(x))
#define tanhf(x) tanh((double)(x))
#define fmaxf(x, y) fmax((double)(x), (double)(y))
#define fminf(x, y) fmin((double)(x), (double)(y))
"""

PRECISIONS = ("f32", "f64")


def source_for(source: str, precision: str = "f32") -> str:
    """The kernel source in its arithmetic. f32 is the one that runs; f64 (the same code in double) exists for the
    derivative test only, where finite differences can be read to 1e-7 and an error in a reverse rule cannot hide
    under single-precision rounding."""
    if precision == "f32":
        return source
    if precision != "f64":
        raise ValueError(f"precision {precision!r}: one of {', '.join(PRECISIONS)}")
    import re
    return _DOUBLE_HEADER + re.sub(r"\bfloat\b", "double", source)


_MODULES: Dict[Tuple[str, int, str], Any] = {}


def module(name: str, precision: str = "f32"):
    """The compiled module of one scheme on the current card (compiled once a card and precision)."""
    import cupy as cp
    sources = {"radiation": RADIATION_SOURCE, "surface-bl": SURFACE_BL_SOURCE, "land": LAND_SOURCE}
    key = (name, int(cp.cuda.Device().id), precision)
    if key not in _MODULES:
        _MODULES[key] = cp.RawModule(code=source_for(sources[name], precision), options=("--std=c++14",), backend="nvrtc")
    return _MODULES[key]


def _dtype(precision: str):
    import numpy as np
    return np.float32 if precision == "f32" else np.float64


class SimplifiedRadiationF32:
    """Broadband grey long-wave and bulk short-wave radiation (not RRTMG): forward and exact reverse."""

    def __init__(self, nz: int, n_cells: int, n_cells_pad: int, dt: float, *, precision: str = "f32") -> None:
        if int(nz) > RADIATION_NZ_MAX:
            raise ValueError(f"simplified radiation holds at most {RADIATION_NZ_MAX} levels in a column; this mesh "
                             f"has {nz}")
        self.nz, self.n_cells, self.n_cells_pad, self.dt = int(nz), int(n_cells), int(n_cells_pad), float(dt)
        self.precision = precision
        mod = module("radiation", precision)
        self._fwd = mod.get_function("simplified_radiation_fwd_f32")
        self._ad = mod.get_function("simplified_radiation_ad_f32")
        self._grid, self._block = ((self.n_cells + 127) // 128,), (128,)

    def forward(self, theta, qv, qc, qi, qs, qg, rho, exner, dz, dp, tskin, cosz, keep):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        theta_out = cp.empty_like(theta)
        sw = cp.zeros((self.n_cells_pad,), dtype=f)
        lw = cp.zeros((self.n_cells_pad,), dtype=f)
        self._fwd(self._grid, self._block,
                  (np.int32(self.nz), np.int32(self.n_cells), f(self.dt), theta, qv, qc, qi, qs, qg, rho, exner, dz,
                   dp, tskin, cosz, keep, np.int32(self.n_cells_pad), theta_out, sw, lw))
        if self.n_cells_pad > self.n_cells:
            theta_out[:, self.n_cells:] = theta_out[:, :1]
            sw[self.n_cells:] = sw[0]
            lw[self.n_cells:] = lw[0]
        return theta_out, sw, lw

    def adjoint(self, theta, qv, qc, qi, qs, qg, rho, exner, dz, dp, tskin, cosz, keep, a_theta_out, a_sw, a_lw):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        out = {k: cp.zeros_like(theta) for k in ("theta", "qv", "qc", "qi", "qs", "qg", "rho", "exner", "dp")}
        out["tskin"] = cp.zeros_like(tskin)
        self._ad(self._grid, self._block,
                 (np.int32(self.nz), np.int32(self.n_cells), f(self.dt), theta, qv, qc, qi, qs, qg, rho, exner, dz, dp,
                  tskin, cosz, keep, np.int32(self.n_cells_pad), a_theta_out, a_sw, a_lw,
                  out["theta"], out["qv"], out["qc"], out["qi"], out["qs"], out["qg"], out["tskin"], out["rho"],
                  out["exner"], out["dp"]))
        return out


class SimplifiedSurfaceBoundaryLayerF32:
    """Bulk surface layer (Louis 1979), K-profile boundary-layer diffusion with an implicit solve, edge-momentum
    diffusion and the 2 m / 10 m diagnostics (not MYNN-EDMF, not the MYNN surface layer): forward and exact reverse."""

    def __init__(self, nz: int, n_cells: int, n_cells_pad: int, dt: float, *, precision: str = "f32") -> None:
        self.nz, self.n_cells, self.n_cells_pad, self.dt = int(nz), int(n_cells), int(n_cells_pad), float(dt)
        self.precision = precision
        self.kpbl = min(self.nz, KPBL)
        mod = module("surface-bl", precision)
        self._fwd = mod.get_function("simplified_sfc_bl_fwd_f32")
        self._ad = mod.get_function("simplified_sfc_bl_ad_f32")
        self._diag_fwd = mod.get_function("simplified_sfc_diag_fwd_f32")
        self._diag_ad = mod.get_function("simplified_sfc_diag_ad_f32")
        self._mom_fwd = mod.get_function("simplified_edge_momentum_fwd_f32")
        self._mom_ad = mod.get_function("simplified_edge_momentum_ad_f32")
        self._grid, self._block = ((self.n_cells + 127) // 128,), (128,)

    def _pad(self, *arrays):
        if self.n_cells_pad > self.n_cells:
            for a in arrays:
                a[..., self.n_cells:] = a[..., :1]

    def forward(self, u, v, theta, qv, rho, pres, exner, z_mid, dz, tskin, smois, vegfra, landmask, z0, keep):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        th_out = cp.empty_like(theta)
        qv_out = cp.empty_like(qv)
        chv = cp.zeros((self.n_cells_pad,), dtype=f)
        km = cp.zeros((self.kpbl - 1, self.n_cells_pad), dtype=f)
        cdrag = cp.zeros((self.n_cells_pad,), dtype=f)
        self._fwd(self._grid, self._block,
                  (np.int32(self.nz), np.int32(self.n_cells), f(self.dt), u, v, theta, qv, rho, pres, exner, z_mid, dz,
                   tskin, smois, vegfra, landmask, z0, keep, np.int32(self.n_cells_pad), th_out, qv_out, chv, km, cdrag))
        self._pad(th_out, qv_out, chv, km, cdrag)
        return {"theta": th_out, "qv": qv_out, "chv": chv, "km": km, "cdrag": cdrag}

    def adjoint(self, u, v, theta, qv, rho, pres, exner, z_mid, dz, tskin, smois, vegfra, landmask, z0, keep,
                a_theta, a_qv, a_chv=None, a_km=None, a_cdrag=None):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        z1 = cp.zeros((self.n_cells_pad,), dtype=f)
        zk = cp.zeros((self.kpbl - 1, self.n_cells_pad), dtype=f)
        out = {k: cp.zeros_like(theta) for k in ("u", "v", "theta", "qv")}
        for k in ("tskin", "rho0", "p0"):
            out[k] = cp.zeros((self.n_cells_pad,), dtype=f)
        self._ad(self._grid, self._block,
                 (np.int32(self.nz), np.int32(self.n_cells), f(self.dt), u, v, theta, qv, rho, pres, exner, z_mid, dz,
                  tskin, smois, vegfra, landmask, z0, keep, np.int32(self.n_cells_pad), a_theta, a_qv,
                  z1 if a_chv is None else a_chv, zk if a_km is None else a_km, z1 if a_cdrag is None else a_cdrag,
                  out["u"], out["v"], out["theta"], out["qv"], out["tskin"], out["rho0"], out["p0"]))
        return out

    def edge_momentum(self, ue, km, cdrag, z_mid, dz, coe_c0, coe_c1, edge_keep, n_edges: int):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        out = cp.empty_like(ue)
        stride_e = int(ue.shape[1])
        self._mom_fwd(((n_edges + 127) // 128,), (128,),
                      (np.int32(self.nz), np.int32(n_edges), f(self.dt), coe_c0, coe_c1, edge_keep, ue, km, cdrag,
                       z_mid, dz, np.int32(stride_e), np.int32(self.n_cells_pad), out))
        if stride_e > n_edges:
            out[:, n_edges:] = out[:, :1]
        return out

    def edge_momentum_adjoint(self, ue, km, cdrag, z_mid, dz, coe_c0, coe_c1, edge_keep, n_edges: int, a_out,
                              cell_edges, cell_edge_valid):
        """(a_ue, a_km, a_cdrag). ``cell_edges`` (nCells, maxEdges, 0-based) and ``cell_edge_valid`` (the same shape,
        1 where the slot holds an edge of the cell): each cell's cotangent is the half of each of its edges', gathered
        in a fixed order (the reverse repeats byte for byte; a scatter with atomics did not)."""
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        stride_e = int(ue.shape[1])
        a_ue = cp.zeros_like(ue)
        a_km_e = cp.zeros((self.kpbl - 1, stride_e), dtype=f)
        a_cd_e = cp.zeros((stride_e,), dtype=f)
        self._mom_ad(((n_edges + 127) // 128,), (128,),
                     (np.int32(self.nz), np.int32(n_edges), f(self.dt), coe_c0, coe_c1, edge_keep, ue, km, cdrag,
                      z_mid, dz, np.int32(stride_e), np.int32(self.n_cells_pad), a_out, a_ue, a_km_e, a_cd_e))
        half = f(0.5) * cell_edge_valid.astype(f)
        a_km = cp.zeros_like(km)
        a_cd = cp.zeros_like(cdrag)
        n = int(cell_edges.shape[0])
        a_cd[:n] = cp.sum(a_cd_e[cell_edges] * half, axis=-1)
        a_km[:, :n] = cp.sum(a_km_e[:, cell_edges] * half[None], axis=-1)
        return a_ue, a_km, a_cd

    def diagnose(self, u0, v0, th0, qv0, rho0, p0, ex0, z1, tskin, smois, vegfra, landmask, z0):
        """(t2m, q2m, u10, v10) on the mesh's own cells, from the lowest level and the skin."""
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        n = self.n_cells
        outs = tuple(cp.empty((n,), dtype=f) for _ in range(4))
        ins = tuple(cp.ascontiguousarray(a[:n]) for a in (u0, v0, th0, qv0, rho0, p0, ex0, z1, tskin, smois, vegfra,
                                                           landmask, z0))
        self._diag_fwd(self._grid, self._block, (np.int32(n),) + ins + outs)
        return outs

    def diagnose_adjoint(self, u0, v0, th0, qv0, rho0, p0, ex0, z1, tskin, smois, vegfra, landmask, z0,
                         a_t2m, a_q2m, a_u10, a_v10):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        n = self.n_cells
        names = ("u0", "v0", "th0", "qv0", "tskin", "ex0", "p0", "rho0")
        out = {k: cp.zeros((n,), dtype=f) for k in names}
        ins = tuple(cp.ascontiguousarray(a[:n]) for a in (u0, v0, th0, qv0, rho0, p0, ex0, z1, tskin, smois, vegfra,
                                                           landmask, z0, a_t2m, a_q2m, a_u10, a_v10))
        self._diag_ad(self._grid, self._block, (np.int32(n),) + ins + tuple(out[k] for k in names))
        return out


class ForceRestoreLandF32:
    """Two-layer force-restore skin and top-soil temperature (not the RUC land model): forward and exact reverse."""

    def __init__(self, n_cells: int, n_cells_pad: int, dt: float, *, precision: str = "f32") -> None:
        self.n_cells, self.n_cells_pad, self.dt = int(n_cells), int(n_cells_pad), float(dt)
        self.precision = precision
        mod = module("land", precision)
        self._fwd = mod.get_function("force_restore_land_fwd_f32")
        self._ad = mod.get_function("force_restore_land_ad_f32")
        self._grid, self._block = ((self.n_cells + 127) // 128,), (128,)

    def forward(self, tskin, tsoil, tdeep, sw, lw, chv, th0, qv0, rho0, p0, z1, albedo, smois, vegfra, landmask,
                keep):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        ts_out, t1_out = cp.empty_like(tskin), cp.empty_like(tsoil)
        c = cp.ascontiguousarray
        self._fwd(self._grid, self._block,
                  (np.int32(self.n_cells), f(self.dt), tskin, tsoil, tdeep, sw, lw, chv, c(th0), c(qv0), c(rho0),
                   c(p0), c(z1), albedo, smois, vegfra, landmask, keep, ts_out, t1_out))
        if self.n_cells_pad > self.n_cells:
            ts_out[self.n_cells:] = ts_out[0]
            t1_out[self.n_cells:] = t1_out[0]
        return ts_out, t1_out

    def adjoint(self, tskin, tsoil, tdeep, sw, lw, chv, th0, qv0, rho0, p0, z1, albedo, smois, vegfra, landmask,
                keep, a_tskin_out, a_tsoil_out):
        import cupy as cp
        import numpy as np
        f = _dtype(self.precision)
        names = ("tskin", "tsoil", "sw", "lw", "chv", "th0", "qv0", "rho0", "p0")
        out = {k: cp.zeros((self.n_cells_pad,), dtype=f) for k in names}
        c = cp.ascontiguousarray
        self._ad(self._grid, self._block,
                 (np.int32(self.n_cells), f(self.dt), tskin, tsoil, tdeep, sw, lw, chv, c(th0), c(qv0), c(rho0),
                  c(p0), c(z1), albedo, smois, vegfra, landmask, keep, a_tskin_out, a_tsoil_out)
                 + tuple(out[k] for k in names))
        return out


#: Land without radiation is refused. THE BREAKAGE IT PREVENTS: without radiation the land sees no sun and a fixed
#: 350 W m-2 down-welling long-wave, the skin stays warmer than the air, and over a quarter hour the reverse leaves its
#: finite difference. On the 30,120-cell 3 km case (45 steps of 20 s, J = t2m over the interior land, each block along
#: its own gradient): land alone, qv 0.29 to 0.35; boundary-layer and land, rho_theta 0.035 and qv 0.0002. Over 5 and
#: 15 steps both read 0.95 to 1.00; radiation alone and all three read 0.94 to 1.00 over 45.
LAND_WITHOUT_RADIATION = ("land without radiation is refused: the land would see no sun and a fixed long-wave, and its "
                          "gradient leaves its finite difference within 15 minutes (on the 30,120-cell 3 km case, t2m "
                          "over land: qv 0.29 to 0.35 with land alone; rho_theta 0.035, qv 0.0002 with boundary-layer "
                          "and land). Keep radiation with land, or leave land out")


def keep_of(text: Optional[str]) -> Tuple[str, ...]:
    """The pieces --inner-physics-keep names (default: all three). Land without radiation is refused by name
    (LAND_WITHOUT_RADIATION)."""
    if text is None:
        return PIECES
    asked = tuple(p.strip() for p in str(text).split(",") if p.strip())
    bad = [p for p in asked if p not in PIECES]
    if bad or not asked:
        raise ValueError(f"--inner-physics-keep {text}: the pieces are {', '.join(PIECES)} (a comma list of at least "
                         "one)")
    pieces = tuple(p for p in PIECES if p in asked)
    if "land" in pieces and "radiation" not in pieces:
        raise ValueError(f"--inner-physics-keep {text}: {LAND_WITHOUT_RADIATION}")
    return pieces


__all__ = ["KPBL", "PIECES", "RADIATION_SOURCE", "SURFACE_BL_SOURCE", "LAND_SOURCE", "SimplifiedRadiationF32",
           "SimplifiedSurfaceBoundaryLayerF32", "ForceRestoreLandF32", "solar_cosz", "source_for", "module", "keep_of",
           "LAND_WITHOUT_RADIATION"]
