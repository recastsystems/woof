#!/usr/bin/env python3
"""Exact GPU-Differentiable hrrrv5 TEMPO 3D Reflectivity Forward + Adjoint Operator
with Non-Singular sqrt(q) Control-Variable Transform (Pure FP32 sm_120 CUDA / CuPy).

Matches woof.hex.mpasphys.rrfs.tempo_v325.reflectivity_10cm (< 0.3 dBZ RMS) for:
  - Rain (qr, consistent 2-moment nr via local/Marshall-Palmer N0r + exact mvd_r clamp)
  - Snow (qs, exact Field et al. 2005 sa/sb polynomial moments smoz(rs, tc), on the second moment the forecast's own
    TEMPO takes: see forecast_snow_mass_moment)
  - Graupel (qg, 2-moment ng + rho_g + exact dielectric factor) and the hail TEMPO v3.2.5 splits off it before it
    computes reflectivity (hail_share: above 0.5 g/kg about half of the graupel, in far larger particles). Without that
    split the echo of heavy graupel was 3 to 10 dB low, and an analysis added water for an echo the forecast already had.
  - Smooth sqrt(q + q_eps) transform guaranteeing q >= 0 and non-zero smooth gradient at q = 0.
"""
from __future__ import annotations

import functools
import math
from typing import NamedTuple
import cupy as cp
import numpy as np

# Exact TEMPO v3.2.5 constants from parameter_blob("rrfs", True, True)
PI = 3.141592653589793
RHO_W = 1000.0
AM_R = PI / 6.0 * RHO_W          # 523.598816
D0R_MIN = 0.75 * 5.0e-5          # 3.75e-5 m
D0R_MAX = 2.5e-3                 # 2.5e-3 m
LAMR_MIN = 3.672 / D0R_MAX       # 1468.8 m^-1
LAMR_MAX = 3.672 / D0R_MIN       # 97920.0 m^-1

AM_S = 0.069
OAMS = 1.0 / AM_S
SA = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285,
      0.312550, 0.000204, 0.003199, 0.0, -0.015952)
SB = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141,
      0.060366, 0.000079, 0.000594, 0.0, -0.003577)

K_ICE_RATIO = 0.176 / 0.93       # exact TEMPO |K_i|^2 / |K_w|^2
RHO_ICE_REF = 900.0
RHO_G_DEFAULT = 800.0             # the forecast's own graupel over 0.5 g/kg (medians of 14 July and 20 Aug 2026)
HAIL_SHARE_DEFAULT = 0.5
RHO_HAIL = 800.0
HAIL_FROM = 5.0e-4               # kg/kg of graupel above which TEMPO v3.2.5 splits hail off it
D0G_MIN = 5.0e-5
D0G_MAX = 25.4e-3
LAMG_MIN = 3.672 / D0G_MAX
LAMG_MAX = 3.672 / D0G_MIN

N0R_DEFAULT = 5.6e6              # m^-4 (exact hrrrv5 KBMX median 5.61e6)
N0G_DEFAULT = 5.0e5              # m^-4, of the graupel that is left beside the hail (same medians)

# Smooth shift in s = sqrt(q + Q_EPS) so dZ/ds is finite & well-conditioned at q = 0
Q_EPS_R = 5.0e-7
Q_EPS_S = 5.0e-7
Q_EPS_G = 3.0e-7

_TEMPO_REFL_CUDA = r"""
// NVRTC built-in math

// 1: snow's second moment is its mass over 0.069, as the mass law m = 0.069 D^2 has it (hex correction TP5, NCAR/TEMPO
// ace0eae). 0: the pinned TEMPO, whose two branches are the wrong way round and which fits that moment from the mass.
#ifndef TEMPO_SNOW_MASS_MOMENT
#define TEMPO_SNOW_MASS_MOMENT 1
#endif

__device__ __forceinline__ float snow_poly(const float* c, float tc, float m) {
    float tc2 = tc * tc;
    float m2 = m * m;
    return c[0] + c[1]*tc + c[2]*m + c[3]*tc*m + c[4]*tc2
         + c[5]*m2 + c[6]*tc2*m + c[7]*tc*m2 + c[8]*tc2*tc + c[9]*m2*m;
}

__device__ __forceinline__ float snow_poly_dt(const float* c, float tc, float m) {
    return c[1] + c[3]*m + 2.0f*tc*(c[4] + c[6]*m) + c[7]*m*m + 3.0f*c[8]*tc*tc;
}

// Compute exact TEMPO snow power-law parameters: ze_snow * 1e18 = C_s * (rs)^gamma_s
__device__ __forceinline__ void tempo_snow_params(float temp_k, float& C_s, float& gamma_s,
                                                   float* dlogC = nullptr, float* dgamma = nullptr) {
    const float sa[10] = {5.065339f, -0.062659f, -3.032362f, 0.029469f, -0.000285f,
                          0.312550f,  0.000204f,  0.003199f, 0.0f,     -0.015952f};
    const float sb[10] = {0.476221f, -0.015896f,  0.165977f, 0.007468f, -0.000141f,
                          0.060366f,  0.000079f,  0.000594f, 0.0f,     -0.003577f};
    float tc = fminf(-0.1f, temp_k - 273.15f);
    float loga4 = snow_poly(sa, tc, 4.0f);
    float b4    = snow_poly(sb, tc, 4.0f);
#if TEMPO_SNOW_MASS_MOMENT
    // smoz = 10^loga4 * (rs / am_s)^b4
    const float loga2 = 0.0f;
    gamma_s = b4;
#else
    // smoz = 10^loga4 * ((rs / am_s) / 10^loga2)^(b4/b2)
    //      = 10^(loga4 - gamma_s * loga2) * (1/am_s)^gamma_s * rs^gamma_s
    float loga2 = snow_poly(sa, tc, 2.0f);
    float b2    = snow_poly(sb, tc, 2.0f);
    gamma_s = b4 / b2;
#endif
    const float am_s = 0.069f;
    const float pi = 3.14159265f;
    // prefactor * 1e18: (0.176/0.93) * (6/pi)^2 * (0.069/900)^2 * 1e18
    // = 0.18924731 * 3.6475626 * 5.877778e-9 * 1e18 = 4.057379e9
    const float pref = (0.176f / 0.93f) * (6.0f / pi) * (6.0f / pi) * (am_s / 900.0f) * (am_s / 900.0f) * 1.0e18f;
    float log10_fac = loga4 - gamma_s * loga2 - gamma_s * log10f(am_s);
    C_s = pref * powf(10.0f, log10_fac);
    if (dlogC) {
        *dlogC = *dgamma = 0.0f;
        if (tc < -0.1f) {
#if TEMPO_SNOW_MASS_MOMENT
            *dgamma = snow_poly_dt(sb, tc, 4.0f);
            *dlogC = 2.302585092994045684f * (snow_poly_dt(sa, tc, 4.0f) - *dgamma * log10f(am_s));
#else
            *dgamma = (snow_poly_dt(sb, tc, 4.0f) - gamma_s*snow_poly_dt(sb, tc, 2.0f)) / b2;
            *dlogC = 2.302585092994045684f * (snow_poly_dt(sa, tc, 4.0f) - gamma_s*snow_poly_dt(sa, tc, 2.0f)
                                    - *dgamma * (loga2 + log10f(am_s)));
#endif
        }
    }
}

// TEMPO's hail (Jensen et al. 2023): density 800 and an intercept that follows the hail's own mass density rh (kg/m3).
__device__ __forceinline__ float hail_n0(float rh, float* slope = nullptr) {
    float lg = log10f(fmaxf(1.0e-9f, rh));
    float n0 = powf(10.0f, 3.0f + (2.0f / 7.0f) * (lg + 8.0f));
    if (slope) *slope = (rh > 1.0e-9f && n0 > 1.0e2f && n0 < 1.0e6f) ? 2.0f / 7.0f : 0.0f;
    return fminf(1.0e6f, fmaxf(1.0e2f, n0));
}

// The share of graupel that is hail. TEMPO switches it on at 0.5 g/kg; a cost needs a slope there, so it rises smoothly
// from 0.35 to 0.7 g/kg. slope: d share / d ln(q).
__device__ __forceinline__ float hail_ramp(float share, float qg, float& slope) {
    const float width = 0.69314718f;                     // ln(0.7 / 0.35)
    float x = logf(fmaxf(1.0e-12f, qg) / 3.5e-4f) / width;
    slope = 0.0f;
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return share;
    slope = share * 6.0f * x * (1.0f - x) / width;
    return share * x * x * (3.0f - 2.0f * x);
}

// Forward + Analytical Derivative of TEMPO 3D Reflectivity wrt (sr, ss, sg) where q_eff = s^2
// Z_dbz = 10 * log10(Ze_rain_mm6 + Ze_snow_mm6 + Ze_graupel_mm6 + z_floor)
// z_floor = 1.0 (0 dBZ) for assimilation, or 3.1622776e-4 (-35 dBZ) for raw diagnostic comparison.
extern "C" __global__ void tempo_refl_fwd_grad_s_f32(
    const int n,
    const float* __restrict__ sr,
    const float* __restrict__ ss,
    const float* __restrict__ sg,
    const float* __restrict__ rho,
    const float* __restrict__ temp,
    const float* __restrict__ n0r_eff,
    const float* __restrict__ n0g_eff,
    const float* __restrict__ rhog_eff,
    const float z_floor,
    const float* __restrict__ dJ_dZ,   // optional: if non-null, writes adjoint into dJ_ds*
    float* __restrict__ Z_out,
    float* __restrict__ dJ_dsr,
    float* __restrict__ dJ_dss,
    float* __restrict__ dJ_dsg,
    float* __restrict__ dJ_drho,
    float* __restrict__ dJ_dtemp,
    const float* __restrict__ hail_share = nullptr   // of graupel over 0.5 g/kg, a fixed field; null: no hail
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;

    const float pi = 3.14159265f;
    const float ln10_inv10 = 10.0f / 2.302585092994045684f; // 4.3429448

    float rh = fmaxf(0.05f, rho[idx]);
    float tk = temp[idx];

    float sr_v = fmaxf(1.0e-5f, sr[idx]);
    float ss_v = fmaxf(1.0e-5f, ss[idx]);
    float sg_v = fmaxf(1.0e-5f, sg[idx]);

    float qr = sr_v * sr_v;
    float qs = ss_v * ss_v;
    float qg = sg_v * sg_v;

    // --- 1. rain: exact TEMPO 2-moment formula with N0r closure & mvd_r clamp ---
    float rr = rh * qr;
    float n0r = n0r_eff[idx];
    // lamr = (pi * 1000 * n0r / rr)^0.25, clamped to [1468.8, 97920.0]
    float lamr_raw = powf(fmaxf(1.0e-20f, (pi * 1000.0f * n0r) / fmaxf(1.0e-15f, rr)), 0.25f);
    float ze_r = 0.0f;
    float dzer_dsr = 0.0f;
    if (lamr_raw >= 1468.8f && lamr_raw <= 97920.0f) {
        // Unclamped: ze_r_mm6 = 720 * 1e18 / ((pi*1000)^1.75 * n0r^0.75) * rr^1.75
        float pref_r = 720.0e18f / (powf(pi * 1000.0f, 1.75f) * powf(n0r, 0.75f));
        ze_r = pref_r * powf(rr, 1.75f);
        // d(rr^1.75)/dsr = 1.75 * rr^0.75 * rh * 2 * sr_v = 3.5 * ze_r / sr_v
        dzer_dsr = 3.5f * ze_r / sr_v;
    } else {
        // Clamped mvd_r: lamr = const -> nr = rr * lamr^3 / (pi*1000) -> ze_r = 720 * rr / (pi*1000 * lamr^3)
        float lamr_c = fminf(97920.0f, fmaxf(1468.8f, lamr_raw));
        float lamr3 = lamr_c * lamr_c * lamr_c;
        ze_r = (720.0e18f / (pi * 1000.0f * lamr3)) * rr;
        dzer_dsr = 2.0f * ze_r / sr_v;
    }

    // --- 2. snow: exact TEMPO Field et al. (2005) moments ---
    float rs = rh * qs;
    float C_s, gamma_s;
    float dlogC, dgamma;
    tempo_snow_params(tk, C_s, gamma_s, dJ_dtemp ? &dlogC : nullptr, &dgamma);
    // Dry snow at every temperature, as in the forecast (config_tempo_refl10cm_from_melting = false): the bright band a
    // radar sees in melting snow is not in here (mark_bright_band leaves such reports out, off by default)
    float ze_s = C_s * powf(fmaxf(1.0e-15f, rs), gamma_s);
    float dzes_dss = (2.0f * gamma_s) * ze_s / ss_v;

    // --- 3. graupel: exact TEMPO 2-moment formula with N0g & rho_g closure, and the hail split off it ---
    float dshare = 0.0f;
    float share = hail_share ? hail_ramp(hail_share[idx], qg, dshare) : 0.0f;
    float rg = rh * qg * (1.0f - share);
    float n0g = n0g_eff[idx];
    float rhog = rhog_eff[idx];
    float lamg_raw = powf(fmaxf(1.0e-20f, (pi * rhog * n0g) / fmaxf(1.0e-15f, rg)), 0.25f);
    float k_fac_g = (0.176f / 0.93f) * (rhog / 900.0f) * (rhog / 900.0f);
    float ze_g = 0.0f;
    float power_g = 1.75f;                               // ze_g goes with rg to this power
    if (lamg_raw >= 144.567f && lamg_raw <= 73440.0f) {
        float pref_g = k_fac_g * 720.0e18f / (powf(pi * rhog, 1.75f) * powf(n0g, 0.75f));
        ze_g = pref_g * powf(rg, 1.75f);
    } else {
        float lamg_c = fminf(73440.0f, fmaxf(144.567f, lamg_raw));
        float lamg3 = lamg_c * lamg_c * lamg_c;
        ze_g = (k_fac_g * 720.0e18f / (pi * rhog * lamg3)) * rg;
        power_g = 1.0f;
    }
    float dzeg_dsg = 2.0f * power_g * ze_g * (1.0f - dshare / (1.0f - share)) / sg_v;
    float dzeg_dlnrho = power_g * ze_g;

    float r_hail = rh * qg * share;
    if (r_hail > 1.0e-12f) {
        float dn0;
        float n0h = hail_n0(r_hail, &dn0);
        const float k_fac_h = (0.176f / 0.93f) * (800.0f / 900.0f) * (800.0f / 900.0f);
        float ze_h = k_fac_h * 720.0e18f / (powf(pi * 800.0f, 1.75f) * powf(n0h, 0.75f)) * powf(r_hail, 1.75f);
        float power_h = 1.75f - 0.75f * dn0;
        dzeg_dsg += 2.0f * power_h * ze_h * (1.0f + dshare / share) / sg_v;
        dzeg_dlnrho += power_h * ze_h;
        ze_g += ze_h;
    }

    float ze_tot = ze_r + ze_s + ze_g + z_floor;
    float dbz = 10.0f * log10f(ze_tot);
    Z_out[idx] = dbz;

    if (dJ_dZ != nullptr) {
        float g_z = dJ_dZ[idx];
        float fac = g_z * ln10_inv10 / ze_tot;
        dJ_dsr[idx] = sr[idx] > 1.0e-5f ? fac * dzer_dsr : 0.0f;
        dJ_dss[idx] = ss[idx] > 1.0e-5f ? fac * dzes_dss : 0.0f;
        dJ_dsg[idx] = sg[idx] > 1.0e-5f ? fac * dzeg_dsg : 0.0f;
        if (dJ_drho) {
            // Each species enters through mass density rho * s_eff^2.
            float sum = 0.5f * (dzer_dsr*sr_v + dzes_dss*ss_v) + dzeg_dlnrho;
            dJ_drho[idx] = rho[idx] > 0.05f ? fac * sum / rh : 0.0f;
            dJ_dtemp[idx] = fac * ze_s * (dlogC + dgamma * logf(rs));
        }
    }
}

// Diagnostic kernel using exact stored (qr, nr, qs, qg, ng, qb) for < 0.3 dBZ RMS parity check vs tempo_refl_v303
// and, first, TEMPO's check of graupel (graupel_check_and_update): slope, number (per m3) and density class of rg kg/m3.
__device__ __forceinline__ float checked_graupel(float rg, float per_m3, float litres, bool has_volume, float& n, float& rhog) {
    const float pi = 3.14159265f;
    const float rho_table[9] = {50.f, 100.f, 200.f, 300.f, 400.f, 500.f, 600.f, 700.f, 800.f};
    rhog = 500.0f;
    if (has_volume) {
        float rb = fminf(fmaxf(rg * 1000.0f / 800.0f, litres), rg * 1000.0f / 50.0f);
        int ig = (int)lrintf(10.0f * rg / rb);
        rhog = rho_table[ig < 0 ? 0 : (ig > 8 ? 8 : ig)];
    }
    n = fmaxf(1.0e-6f, per_m3);
    float lamg = n <= 1.0e-6f ? 3.672f / 1.5e-3f : cbrtf((pi * rhog * n) / rg);
    float mvd = 3.672f / lamg;
    if (mvd > 25.4e-3f) lamg = 3.672f / 25.4e-3f;
    else if (mvd < 5.0e-5f) lamg = 3.672f / 5.0e-5f;
    n = rg * lamg * lamg * lamg / (pi * rhog);
    return lamg;
}

extern "C" __global__ void tempo_refl_exact_2m_f32(
    const int n,
    const float* __restrict__ qr,
    const float* __restrict__ nr,
    const float* __restrict__ qs,
    const float* __restrict__ qg,
    const float* __restrict__ ng,
    const float* __restrict__ qb,
    const float* __restrict__ rho,
    const float* __restrict__ temp,
    float* __restrict__ Z_out,
    const float* __restrict__ hail_share = nullptr   // forecast_hail_share(); null: a forecast without the hail split
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const float pi = 3.14159265f;
    float rh = fmaxf(0.05f, rho[idx]);
    float tk = temp[idx];

    float ze_r = 0.75e-22f * 1.0e18f;
    if (qr[idx] > 1.0e-12f) {
        float rr = qr[idx] * rh;
        float nr_v = fmaxf(1.0e-6f, nr[idx] * rh);
        float lamr;
        if (nr_v <= 1.0e-6f) {
            lamr = 3.672f / 1.0e-3f;
            nr_v = rr * lamr * lamr * lamr / (pi * 1000.0f);
        } else {
            lamr = cbrtf((pi * 1000.0f * nr_v) / rr);
            float mvd = 3.672f / lamr;
            if (mvd > 2.5e-3f) {
                lamr = 3.672f / 2.5e-3f;
                nr_v = rr * lamr * lamr * lamr / (pi * 1000.0f);
            } else if (mvd < 3.75e-5f) {
                lamr = 3.672f / 3.75e-5f;
                nr_v = rr * lamr * lamr * lamr / (pi * 1000.0f);
            }
        }
        float lamr6 = lamr * lamr * lamr;
        lamr6 = lamr6 * lamr6;
        ze_r = 720.0e18f * nr_v / lamr6;
    }

    float ze_s = 0.75e-22f * 1.0e18f;
    if (qs[idx] > 1.0e-12f) {
        float rs = qs[idx] * rh;
        float C_s, gamma_s;
        tempo_snow_params(tk, C_s, gamma_s);
        ze_s = C_s * powf(rs, gamma_s);
    }

    float ze_g = 0.75e-22f * 1.0e18f;
    if (qg[idx] > 1.0e-12f) {
        float rg = qg[idx] * rh;
        const bool has_volume = qb != nullptr && qb[idx] > 1.0e-12f;
        float litres = has_volume ? qb[idx] * rh : 0.0f, ng_v, rhog;
        float lamg = checked_graupel(rg, ng != nullptr ? ng[idx] * rh : 0.0f, litres, has_volume, ng_v, rhog);
        float r_hail = hail_share ? rg * hail_share[idx] : 0.0f, ze_h = 0.0f;
        if (r_hail > 1.0e-12f) {
            float lamh = powf(pi * 800.0f * hail_n0(r_hail) / r_hail, 0.25f);
            float nh = r_hail * lamh * lamh * lamh / (pi * 800.0f);
            float lamh3 = lamh * lamh * lamh;
            ze_h = (0.176f / 0.93f) * (800.0f / 900.0f) * (800.0f / 900.0f) * 720.0e18f * nh / (lamh3 * lamh3);
            rg -= r_hail;
            litres = fminf(fmaxf(qg[idx] * rh * 1000.0f / 800.0f, litres), qg[idx] * rh * 1000.0f / 50.0f) - r_hail * 1000.0f / 800.0f;
            lamg = checked_graupel(rg, ng_v - nh, litres, has_volume, ng_v, rhog);
        }
        float lamg6 = lamg * lamg * lamg;
        lamg6 = lamg6 * lamg6;
        float k_fac_g = (0.176f / 0.93f) * (rhog / 900.0f) * (rhog / 900.0f);
        ze_g = k_fac_g * 720.0e18f * ng_v / lamg6 + ze_h;
    }

    float ze_tot = ze_r + ze_s + ze_g;
    Z_out[idx] = fmaxf(-35.0f, 10.0f * log10f(fmaxf(1.0e-12f, ze_tot)));
}
"""

_MODS: dict[bool, object] = {}


@functools.lru_cache(maxsize=None)
def forecast_snow_mass_moment() -> bool:
    """Whether the forecast's TEMPO takes snow's mass as its second moment (hex correction TP5).

    The forecasts WOOF-RDA starts name no physics mode, so they run in the forecast command's own, with the corrections the
    suite's table declares for TEMPO. The operator reads both from the engine. Breakage prevented: the forecast's snow
    echo in one form and the operator's in the other, 1.3 dB apart near the melting level, which the analysis then takes
    for too little snow."""
    return _forecast_has("TP5")


@functools.lru_cache(maxsize=None)
def file_volume_litres() -> float:
    """Litres in one unit of a model file's graupel volume (``volg``): 1000, because the forecast's files hold m^3 per kg
    (hex correction TP9), and 1 for an engine that takes the file's number as litres.

    This module computes in litres per kg, as TEMPO does inside; whatever reads or writes ``volg`` multiplies or divides
    by this. Breakage prevented: litres written into the file. The forecast then read graupel of 0.44 kg/m^3 where the
    analysis had added some, lifted it to TEMPO's lowest density, 50, and let it fall far too slowly (22 Dec 2026 04Z,
    Arizona: a quarter of all graupel points after 15 minutes, none without an analysis)."""
    return 1000.0 if _forecast_has("TP9") else 1.0


def _forecast_has(correction: str) -> bool:
    from woof.hex.forecast_door import PHYSICS_MODE_DEFAULT
    from woof.hex.mpasphys.driver_v842 import load_table
    from woof.hex.mpasphys.rrfs.driver_rrfs import TABLE_KEY

    entry = load_table()[TABLE_KEY]["slots"]["microphysics"]["cuda_entries"]["mp_tempo"]
    return PHYSICS_MODE_DEFAULT == "correct" and correction in entry.get("corrections", ())


@functools.lru_cache(maxsize=None)
def forecast_splits_hail() -> bool:
    """Whether the forecast's TEMPO splits hail off the graupel before it computes reflectivity (v3.2.5, its default)."""
    from woof.hex.mpasphys.rrfs.tempo_v303 import DEFAULT_TEMPO_VERSION

    return DEFAULT_TEMPO_VERSION == "v3.2.5"


def _graupel_class(rg, litres):
    """TEMPO's density class of graupel: rg kg/m3 in ``litres`` per m3."""
    rb = np.minimum(np.maximum(rg * 1000.0 / 800.0, litres), rg * 1000.0 / 50.0)
    return np.array([50., 100., 200., 300., 400., 500., 600., 700., 800.])[np.clip(np.rint(10.0 * rg / rb).astype(np.int64), 0, 8)]


def _saturation_mixing_ratio_at_melting(pressure):
    """TEMPO's rslf at 273.15 K."""
    x = 273.15 - 273.16
    e = 0.611583699e3 + x * (0.444606896e2 + x * 0.143177157e1)
    e = np.minimum(e, 0.15 * pressure)
    return 0.622 * e / (pressure - e)


def hail_number(r_hail):
    """TEMPO's number of hail stones per m3 for ``r_hail`` kg/m3 of hail."""
    r = np.maximum(np.asarray(r_hail, dtype=np.float64), 1.0e-15)
    n0 = np.clip(10.0 ** (3.0 + 2.0 / 7.0 * (np.log10(np.maximum(1.0e-9, r)) + 8.0)), 1.0e2, 1.0e6)
    lam = (PI * RHO_HAIL * n0 / r) ** 0.25
    return np.where(r > 1.0e-12, r * lam ** 3 / (PI * RHO_HAIL), 0.0)


def forecast_hail_share(qg, ng, litres, rho, qr, qc, qv, temp, pressure) -> np.ndarray:
    """The share of graupel TEMPO v3.2.5 takes for hail (compute_hail_fraction), host arrays, graupel volume in litres/kg."""
    qg, ng, litres, rho, qr, qc, qv, temp, pressure = (
        np.asarray(a, dtype=np.float64) for a in (qg, ng, litres, rho, qr, qc, qv, temp, pressure))
    out = np.zeros(qg.shape, dtype=np.float64)
    on = qg > HAIL_FROM
    if not forecast_splits_hail() or not on.any():
        return out.astype(np.float32)
    q, r, t, p = qg[on], rho[on], temp[on], pressure[on]
    rg, wet = q * r, qr[on] + qc[on] > 1.0e-3
    density = _graupel_class(rg, litres[on] * r)
    n = np.maximum(1.0e-6, ng[on] * r)
    mm = np.where(n <= 1.0e-6, 1.5, 3672.0 / np.cbrt(PI * density * n / rg))          # median volume diameter
    mm = np.clip(mm, 0.05, 25.4)
    h = np.clip(np.exp(12.0 * density / 1070.0 - 9.9) + 0.1, 0.1, 1.0)
    h = np.clip(np.where(mm > 2.0, h + 0.1 * (mm - 2.0), h), 0.2, 0.5)
    h = np.where(wet & (q > 1.0e-3) & (density > 699.0), h + 0.2, h)
    h = np.where(~wet & (q > 5.0e-3) & (density < 699.0), np.minimum(h, 0.5 * np.minimum(1.0e-3 / q, 1.0)), h)
    c = t - 273.15
    conduct = (5.69 + 0.0168 * c) * 1.0e-5 * 418.936
    diffuse = 2.11e-5 * (t / 273.15) ** 1.94 * (101325.0 / p)
    melts = c * conduct - 2.5e6 * diffuse * np.maximum(0.0, _saturation_mixing_ratio_at_melting(p) - qv[on]) > 1.0e-15
    warm = np.minimum(h + 1.0 - 1.0 / (1.0 + np.exp(np.clip(c - 5.0, -60.0, 60.0))), 0.8 + 0.1 * (mm - 6.0))
    h = np.where(melts & (c > 0.0) & (density >= 749.0), np.where(mm > 2.0, np.clip(warm, 0.0, 0.8), 0.0), h)
    out[on] = np.where(density >= 350.0, h, 0.0)
    return out.astype(np.float32)


def graupel_beside_hail(qg, ng, litres, rho, share) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mass, number and volume (per kg) of the graupel that is left when the hail is split off."""
    qg, ng, litres, rho, share = (np.asarray(a, dtype=np.float64) for a in (qg, ng, litres, rho, share))
    hail = qg * share
    return (qg - hail, np.maximum(0.0, ng - hail_number(hail * rho) / np.maximum(rho, 1.0e-6)),
            np.maximum(0.0, litres - hail * 1000.0 / RHO_HAIL))


class GraupelClosure(NamedTuple):
    """What the graupel an analysis adds is like: intercept (m^-4) and density (kg/m3) beside the hail, and the hail's share."""

    n0: float = N0G_DEFAULT
    density: float = RHO_G_DEFAULT
    hail: float = HAIL_SHARE_DEFAULT


def graupel_closure(qg, ng, litres, rho, qr, qc, qv, temp, pressure) -> GraupelClosure:
    """The medians of the forecast's own graupel over 0.5 g/kg; with fewer than 50 such points the standing values.

    This is the kind of graupel in a cell where neither end of the window holds any; a cell with graupel has its own
    (ParticleKinds)."""
    fields = [np.asarray(a, dtype=np.float64) for a in (qg, ng, litres, rho, qr, qc, qv, temp, pressure)]
    on = fields[0] > HAIL_FROM
    splits = forecast_splits_hail()
    if int(on.sum()) < 50:
        return GraupelClosure(hail=HAIL_SHARE_DEFAULT if splits else 0.0)
    fields = [a[on] for a in fields]
    share = forecast_hail_share(*fields)
    q, n, volume = graupel_beside_hail(*fields[:4], share)
    rg = np.maximum(q * fields[3], 1.0e-15)
    density = _graupel_class(rg, volume * fields[3])
    lam = np.clip(np.cbrt(PI * density * np.maximum(n * fields[3], 1.0e-6) / rg), LAMG_MIN, LAMG_MAX)
    n0 = float(np.clip(np.median(rg * lam ** 4 / (PI * density)), 1.0e5, 3.0e7))
    return GraupelClosure(n0, float(np.median(density)), float(np.median(share)))


def graupel_fields_of_file(ds):
    """The nine fields graupel_closure() takes, (cells, levels), of an open model file; None where it holds no graupel moments."""
    first = lambda *names: next((np.asarray(ds[n][0], dtype=np.float64) for n in names if n in ds.variables), None)
    qg, ng, volume, rho, theta, qv = first("qg"), first("ng", "qngraupel"), first("volg", "qvolg", "qbg"), first("rho"), first("theta"), first("qv")
    if any(a is None for a in (qg, ng, volume, rho, theta, qv)):
        return None
    qr, qc = (a if a is not None else np.zeros_like(qg) for a in (first("qr", "qrain"), first("qc", "qcloud")))
    pressure = 1.0e5 * np.power(np.maximum(1.0e-6, 287.0 * rho * theta * (1.0 + 461.6 / 287.0 * qv) / 1.0e5), 1004.5 / 717.5)
    return qg, ng, volume * file_volume_litres(), rho, qr, qc, qv, theta * (pressure / 1.0e5) ** (287.0 / 1004.5), pressure


def _opened(ds):
    """An open Dataset as it is, a path opened."""
    import contextlib
    import netCDF4

    return contextlib.nullcontext(ds) if hasattr(ds, "variables") else netCDF4.Dataset(str(ds))


def graupel_closure_of_file(ds) -> GraupelClosure:
    """graupel_closure() of a model file (an open Dataset or a path); the standing values where it holds no graupel moments."""
    with _opened(ds) as opened:
        fields = graupel_fields_of_file(opened)
    return graupel_closure(*fields) if fields is not None else GraupelClosure(hail=HAIL_SHARE_DEFAULT if forecast_splits_hail() else 0.0)


class ParticleKinds(NamedTuple):
    """What the rain and graupel of each cell are like, (cells, levels) float32: the rain's intercept, and the graupel's
    intercept and density beside the hail and the hail's share."""

    n0r: np.ndarray
    n0g: np.ndarray
    density: np.ndarray
    hail: np.ndarray

    def of_cells(self, cells) -> "ParticleKinds":
        return ParticleKinds(*(a[cells] for a in self))


#: The mass (kg/kg) at which the hail share of a cell with less graupel than TEMPO splits is read, its particles as they are.
_SHARE_READ_AT = 1.0e-3


def _own_graupel(fields):
    """Each cell's own intercept, density and hail share, and how far they count (0 where it holds no graupel, 1 from
    0.06 g/kg on)."""
    qg, ng, litres, rho = fields[:4]
    count = np.clip((qg - 1.0e-5) / 5.0e-5, 0.0, 1.0) * (ng * rho > 1.0e-3)
    share = forecast_hail_share(*fields)
    q, n, volume = graupel_beside_hail(qg, ng, litres, rho, share)
    rg = np.maximum(q * rho, 1.0e-15)
    density = _graupel_class(rg, volume * rho)
    lam = np.clip(np.cbrt(PI * density * np.maximum(n * rho, 1.0e-6) / rg), LAMG_MIN, LAMG_MAX)
    n0 = np.clip(rg * lam ** 4 / (PI * density), 1.0e5, 3.0e7)
    if forecast_splits_hail():
        # under 0.5 g/kg nothing is split yet; what the search adds there is split as this cell's graupel would be
        more = np.maximum(1.0, _SHARE_READ_AT / np.maximum(qg, 1.0e-12))
        would = forecast_hail_share(qg * more, ng * more, litres * more, *fields[3:])
        share = np.where(qg > HAIL_FROM, share, would)
    return n0, density, np.asarray(share, dtype=np.float64), count


def particle_kinds_of_files(*files) -> list[ParticleKinds] | None:
    """The kinds of rain and graupel in each cell at the time of each file, given in the order of time. None where a file
    holds no graupel moments.

    A cell's own graupel comes first. A cell without any takes that of the same cell in the other file, and where
    neither has any, the medians of graupel_closure(). Breakage prevented: with the medians for the whole region, hail-free
    snow pellets decided for the hail cores as well. On 21 May 2024 in Iowa cores of 40 dBZ and more read 11 to 12 dB too
    weak from 13:00 to 16:00Z, and the search made up for it with four to six times the graupel."""
    masses, own, standing = [], [], []
    for f in files:
        with _opened(f) as ds:
            fields = graupel_fields_of_file(ds)
            if fields is None:
                return None
            nr = next((np.asarray(ds[n][0], dtype=np.float64) for n in ("nr", "qnrain") if n in ds.variables), None)
        masses.append((fields[4], nr, fields[0], fields[3]))
        own.append(_own_graupel(fields))
        standing.append(graupel_closure(*fields))
    out = []
    for i, ((qr, nr, qg, rho), medians) in enumerate(zip(masses, standing)):
        n0r = extract_bg_n0_rhog(qr, nr, qg, None, None, rho)[0]
        kind = [np.full(qg.shape, v, dtype=np.float64) for v in medians]
        for j in [k for k in range(len(files)) if k != i] + [i]:           # the file's own last, so that it decides
            *values, count = own[j]
            kind = [k + count * (v - k) for k, v in zip(kind, values)]
        out.append(ParticleKinds(n0r, *(k.astype(np.float32) for k in kind)))
    return out


def _get_mod(snow_mass_moment: bool | None = None):
    mass = forecast_snow_mass_moment() if snow_mass_moment is None else bool(snow_mass_moment)
    if mass not in _MODS:
        _MODS[mass] = cp.RawModule(code=_TEMPO_REFL_CUDA, options=(
            "--std=c++17", "--use_fast_math", f"-DTEMPO_SNOW_MASS_MOMENT={int(mass)}"))
    return _MODS[mass]


def extract_bg_n0_rhog(
    qr_bg: np.ndarray,
    nr_bg: np.ndarray | None,
    qg_bg: np.ndarray,
    ng_bg: np.ndarray | None,
    qb_bg: np.ndarray | None,
    rho_bg: np.ndarray,
    graupel: GraupelClosure = GraupelClosure(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract local effective (N0r, N0g, rho_g) from background 2-moment TEMPO state, blending smoothly to N0R_DEFAULT and
    to ``graupel`` where q_bg is tiny. qb_bg is in litres per kg; the graupel is the one beside the hail."""
    rh = np.maximum(0.05, rho_bg.astype(np.float64))
    n0r = np.full(qr_bg.shape, N0R_DEFAULT, dtype=np.float64)
    if nr_bg is not None:
        rr = np.maximum(0.0, qr_bg.astype(np.float64)) * rh
        nr_v = np.maximum(0.0, nr_bg.astype(np.float64)) * rh
        m = (qr_bg > 1.0e-5) & (nr_v > 1.0e-3)
        if np.any(m):
            lamr = np.clip(np.cbrt(PI * 1000.0 * nr_v[m] / rr[m]), LAMR_MIN, LAMR_MAX)
            n0r_loc = np.clip(nr_v[m] * lamr, 2.0e5, 4.0e7)
            w = np.clip((qr_bg[m] - 1.0e-5) / 5.0e-5, 0.0, 1.0)
            n0r[m] = (1.0 - w) * N0R_DEFAULT + w * n0r_loc

    rhog = np.full(qg_bg.shape, graupel.density, dtype=np.float64)
    if qb_bg is not None:
        rg = np.maximum(0.0, qg_bg.astype(np.float64)) * rh
        m_b = (qg_bg > 1.0e-5) & (qb_bg > 1.0e-9)
        if np.any(m_b):
            rb = np.clip(qb_bg[m_b].astype(np.float64) * rh[m_b], rg[m_b] * 1000.0 / 800.0, rg[m_b] * 1000.0 / 50.0)
            rho_table = np.array([50., 100., 200., 300., 400., 500., 600., 700., 800.], dtype=np.float64)
            ig = np.clip(np.rint(10.0 * rg[m_b] / rb).astype(np.int64), 0, 8)
            w = np.clip((qg_bg[m_b] - 1.0e-5) / 5.0e-5, 0.0, 1.0)
            rhog[m_b] = (1.0 - w) * graupel.density + w * rho_table[ig]

    n0g = np.full(qg_bg.shape, graupel.n0, dtype=np.float64)
    if ng_bg is not None:
        rg = np.maximum(0.0, qg_bg.astype(np.float64)) * rh
        ng_v = np.maximum(0.0, ng_bg.astype(np.float64)) * rh
        m = (qg_bg > 1.0e-5) & (ng_v > 1.0e-3)
        if np.any(m):
            lamg = np.clip(np.cbrt(PI * rhog[m] * ng_v[m] / rg[m]), LAMG_MIN, LAMG_MAX)
            n0g_loc = np.clip(ng_v[m] * lamg, 1.0e5, 3.0e7)
            w = np.clip((qg_bg[m] - 1.0e-5) / 5.0e-5, 0.0, 1.0)
            n0g[m] = (1.0 - w) * graupel.n0 + w * n0g_loc

    return n0r.astype(np.float32), n0g.astype(np.float32), rhog.astype(np.float32)


def consistent_tempo_moments_from_q(
    qr: np.ndarray,
    qg: np.ndarray,
    rho: np.ndarray,
    n0r: np.ndarray,
    n0g: np.ndarray,
    rhog: np.ndarray,
    hail: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute TEMPO-consistent (qnrain, qngraupel, qvolg) matching our exact H_Z closure; the volume in litres per kg.
    ``hail``: the share of graupel over 0.5 g/kg that TEMPO will split off as hail; its number and volume are in the sum."""
    rh = np.maximum(0.05, rho.astype(np.float64))
    qr64 = np.maximum(0.0, qr.astype(np.float64))
    qg64 = np.maximum(0.0, qg.astype(np.float64))

    nr_out = np.zeros_like(qr64)
    mr = qr64 > 1.0e-10
    if np.any(mr):
        rr = qr64[mr] * rh[mr]
        lamr = np.clip(np.power(PI * 1000.0 * n0r[mr] / rr, 0.25), LAMR_MIN, LAMR_MAX)
        nr_v = rr * (lamr ** 3) / (PI * 1000.0)
        nr_out[mr] = np.clip(nr_v / rh[mr], 0.0, 1.0e6)

    ng_out = np.zeros_like(qg64)
    qb_out = np.zeros_like(qg64)
    mg = qg64 > 1.0e-10
    if np.any(mg):
        share = np.where(qg64 > HAIL_FROM, hail, 0.0)[mg]
        rg = qg64[mg] * (1.0 - share) * rh[mg]
        lamg = np.clip(np.power(PI * rhog[mg] * n0g[mg] / rg, 0.25), LAMG_MIN, LAMG_MAX)
        ng_v = rg * (lamg ** 3) / (PI * rhog[mg]) + hail_number(qg64[mg] * share * rh[mg])
        ng_out[mg] = np.clip(ng_v / rh[mg], 0.0, 5.0e5)
        qb_out[mg] = qg64[mg] * 1000.0 * ((1.0 - share) / rhog[mg] + share / RHO_HAIL)

    return nr_out.astype(np.float32), ng_out.astype(np.float32), qb_out.astype(np.float32)


def carried_moment(q_new: np.ndarray, q_old: np.ndarray, old: np.ndarray, closure: np.ndarray) -> np.ndarray:
    """A number or volume that goes with a changed mass. The mass that was there keeps its own particles (``old``), added
    mass gets the closure's (``closure``, for the whole of q_new), and with no change of mass nothing changes."""
    q_new, q_old, old, closure = (np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in (q_new, q_old, old, closure))
    kept = np.minimum(q_new, q_old)
    of_new = kept / np.maximum(q_new, 1.0e-30)
    own = np.where((old > 0.0) & (q_old > 0.0), old * kept / np.maximum(q_old, 1.0e-30), closure * of_new)
    return (own + closure * np.where(q_new > 0.0, 1.0 - of_new, 0.0)).astype(np.float32)


#: The file attribute that names the numbers an analysis file brings with its masses; the forecast's restart reads it
#: (woof.hex.mpasphys.cycling_v842), because an analysis from another system may carry numbers it did not analyse.
ANALYSED_NUMBERS_ATTRIBUTE = "analysed_numbers"
ANALYSED_NUMBERS = ("nc", "ni", "nr", "ng", "volg")


def _own_by_level(value: np.ndarray, own: np.ndarray) -> np.ndarray:
    """(cells, levels) in: the median of ``value`` over the cells ``own`` marks, by level; where a level has fewer than
    20 of them, the median of all levels; NaN with none at all."""
    whole = np.median(value[own]) if own.any() else np.nan
    return np.array([np.median(value[own[:, k], k]) if own[:, k].sum() >= 20 else whole for k in range(value.shape[1])])


def cloud_droplet_number(qc, qc_old, nc_old, rho, aerosol, xland) -> np.ndarray:
    """Droplets per kg for the cloud water of an analysis, (cells, levels). The forecast's own cloud keeps its droplets
    (fewer with less water), new cloud gets as many as the forecast's own clouds have at that level, and in a domain
    without cloud real.exe's cold-start number.

    Breakage prevented: new cloud went into the file with no droplets. TEMPO's first step then makes drops of 0.1 mm of
    it, which rain out at once (22 Dec 2026 04Z, Arizona: a sixth of the analysis' cloud water)."""
    from woof.core.thompson_entry import make_droplet_number

    qc, qc_old, nc_old, rho = (np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in (qc, qc_old, nc_old, rho))
    kept = np.minimum(qc, qc_old)
    own = nc_old * kept / np.maximum(qc_old, 1.0e-30)
    level = _own_by_level(nc_old, (qc_old > 1.0e-6) & (nc_old > 0.0))[None, :]
    if np.isnan(level).any():
        level = make_droplet_number(qc * rho, np.asarray(aerosol) * rho, np.asarray(xland)[:, None]) / rho
    return np.where(qc > 0.0, np.maximum(own, level * (1.0 - kept / np.maximum(qc, 1.0e-30))), 0.0).astype(np.float32)


def bounded_crystal_number(qi, ni, qi_old, ni_old, rho, temperature) -> np.ndarray:
    """Crystals per kg for the ice of an analysis, (cells, levels): the solver's, except where they would be smaller than
    5 or larger than 300 micrometres. There TEMPO's first step puts them on one of these two bounds; they get the mass the
    forecast's own crystals have at that level instead, and without own ice real.exe's cold-start number."""
    from woof.core.thompson_entry import make_ice_number

    qi, ni, qi_old, ni_old, rho = (np.maximum(0.0, np.asarray(a, dtype=np.float64)) for a in (qi, ni, qi_old, ni_old, rho))
    size = 4.0 / np.cbrt(np.pi * 890.0 * np.maximum(ni, 1.0e-12) / np.maximum(qi, 1.0e-30))
    lost = (qi > 1.0e-12) & ((size < 5.0e-6) | (size > 300.0e-6))
    crystal = _own_by_level(qi_old / np.maximum(ni_old, 1.0e-12), (qi_old > 1.0e-6) & (ni_old > 1.0))[None, :]
    number = make_ice_number(qi * rho, temperature) / np.maximum(rho, 1.0e-6) if np.isnan(crystal).any() else qi / crystal
    return np.where(lost, number, np.where(qi > 0.0, ni, 0.0)).astype(np.float32)


def q_to_s(qr: cp.ndarray, qs: cp.ndarray, qg: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    return (
        cp.sqrt(cp.maximum(0.0, qr) + Q_EPS_R),
        cp.sqrt(cp.maximum(0.0, qs) + Q_EPS_S),
        cp.sqrt(cp.maximum(0.0, qg) + Q_EPS_G),
    )


def s_to_q(sr: cp.ndarray, ss: cp.ndarray, sg: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    return (
        cp.maximum(0.0, sr * sr - Q_EPS_R),
        cp.maximum(0.0, ss * ss - Q_EPS_S),
        cp.maximum(0.0, sg * sg - Q_EPS_G),
    )


def tempo_refl_fwd_adj_s(
    sr: cp.ndarray,
    ss: cp.ndarray,
    sg: cp.ndarray,
    rho: cp.ndarray,
    temp: cp.ndarray,
    n0r_eff: cp.ndarray,
    n0g_eff: cp.ndarray,
    rhog_eff: cp.ndarray,
    dJ_dZ: cp.ndarray | None = None,
    z_floor: float = 1.0,
    *,
    hail_share: cp.ndarray | None = None,
    thermo_grads: tuple[cp.ndarray, cp.ndarray] | None = None,
    snow_mass_moment: bool | None = None,
) -> tuple[cp.ndarray, cp.ndarray | None, cp.ndarray | None, cp.ndarray | None]:
    """Reflectivity and its reverse in s = sqrt(q + q_eps) space.

    ``snow_mass_moment``: snow with TP5 or without; None is the forecast's own (forecast_snow_mass_moment).
    ``hail_share``: the share of graupel over 0.5 g/kg that is hail, a fixed field like n0g_eff and rhog_eff, which then
    describe the graupel beside it; None is a forecast without the hail split.

    The prognostic state path also supplies two output buffers for
    cotangents of density and temperature. The fast path holds both fixed.
    """
    if thermo_grads is not None:
        if dJ_dZ is None or len(thermo_grads) != 2 or any(
            a.shape != sr.shape or a.dtype != cp.float32 or not a.flags.c_contiguous
            for a in thermo_grads
        ):
            raise ValueError("thermo_grads requires dJ_dZ and two contiguous float32 fields shaped like sr")
    mod = _get_mod(snow_mass_moment)
    kern = mod.get_function("tempo_refl_fwd_grad_s_f32")
    n = int(sr.size)
    Z_out = cp.empty_like(sr, dtype=cp.float32)
    if dJ_dZ is not None:
        g_sr = cp.empty_like(sr, dtype=cp.float32)
        g_ss = cp.empty_like(ss, dtype=cp.float32)
        g_sg = cp.empty_like(sg, dtype=cp.float32)
        dJ_ptr = dJ_dZ
    else:
        g_sr = g_ss = g_sg = None
        dJ_ptr = 0
    tpb = 256
    blocks = (n + tpb - 1) // tpb
    kern(
        (blocks,), (tpb,),
        (
            n, sr, ss, sg, rho, temp, n0r_eff, n0g_eff, rhog_eff,
            np.float32(z_floor),
            dJ_ptr, Z_out,
            g_sr if g_sr is not None else 0,
            g_ss if g_ss is not None else 0,
            g_sg if g_sg is not None else 0,
            thermo_grads[0] if thermo_grads is not None else 0,
            thermo_grads[1] if thermo_grads is not None else 0,
            hail_share if hail_share is not None else 0,
        ),
    )
    return Z_out, g_sr, g_ss, g_sg


def tempo_refl_exact_2m(
    qr: cp.ndarray, nr: cp.ndarray, qs: cp.ndarray,
    qg: cp.ndarray, ng: cp.ndarray, qb: cp.ndarray,
    rho: cp.ndarray, temp: cp.ndarray, *, hail_share: cp.ndarray | None = None, snow_mass_moment: bool | None = None,
) -> cp.ndarray:
    """Exact 2-moment TEMPO diagnostic reflectivity (for parity verification vs woof.hex.tempo_refl_v303).
    ``hail_share`` is forecast_hail_share() of the same state; without it the graupel stays whole."""
    mod = _get_mod(snow_mass_moment)
    kern = mod.get_function("tempo_refl_exact_2m_f32")
    n = int(qr.size)
    Z_out = cp.empty_like(qr, dtype=cp.float32)
    tpb = 256
    blocks = (n + tpb - 1) // tpb
    kern((blocks,), (tpb,), (n, qr, nr, qs, qg, ng, qb, rho, temp, Z_out, hail_share if hail_share is not None else 0))
    return Z_out


def verify_tempo_grad_dot_test(n: int = 4096) -> dict:
    """Self-test exact analytical gradient against central finite differences (< 1e-6)."""
    rng = np.random.default_rng(42)
    sr = cp.asarray(rng.uniform(0.0008, 0.04, n), dtype=cp.float32)
    ss = cp.asarray(rng.uniform(0.0008, 0.03, n), dtype=cp.float32)
    sg = cp.asarray(rng.uniform(0.0006, 0.04, n), dtype=cp.float32)
    rho = cp.asarray(rng.uniform(0.4, 1.2, n), dtype=cp.float32)
    temp = cp.asarray(rng.uniform(235.0, 295.0, n), dtype=cp.float32)
    n0r = cp.asarray(rng.uniform(1e6, 2e7, n), dtype=cp.float32)
    n0g = cp.asarray(rng.uniform(1e5, 2e6, n), dtype=cp.float32)
    rhog = cp.asarray(rng.choice([200., 400., 500., 700.], n), dtype=cp.float32)
    hail = cp.asarray(rng.choice([0., .2, .5, .7], n), dtype=cp.float32)
    w = cp.asarray(rng.normal(0.0, 1.0, n), dtype=cp.float32)

    Z0, gr, gs, gg = tempo_refl_fwd_adj_s(sr, ss, sg, rho, temp, n0r, n0g, rhog, dJ_dZ=w, z_floor=1.0, hail_share=hail)
    dsr = cp.asarray(rng.normal(0.0, 1.0, n) * 0.001, dtype=cp.float32)
    dss = cp.asarray(rng.normal(0.0, 1.0, n) * 0.001, dtype=cp.float32)
    dsg = cp.asarray(rng.normal(0.0, 1.0, n) * 0.001, dtype=cp.float32)

    adj_dot = float(cp.sum(gr * dsr + gs * dss + gg * dsg).get())
    eps = 1.0e-3
    Zp, _, _, _ = tempo_refl_fwd_adj_s(sr + eps * dsr, ss + eps * dss, sg + eps * dsg, rho, temp, n0r, n0g, rhog, None, 1.0, hail_share=hail)
    Zm, _, _, _ = tempo_refl_fwd_adj_s(sr - eps * dsr, ss - eps * dss, sg - eps * dsg, rho, temp, n0r, n0g, rhog, None, 1.0, hail_share=hail)
    fd_dot = float(cp.sum(w * (Zp - Zm)).get()) / (2.0 * eps)
    # points whose reflectivity did not change between the two steps test nothing; a sum of 0 judges nothing
    unresolved = int(cp.count_nonzero(Zp == Zm))
    judged = fd_dot != 0.0 and math.isfinite(fd_dot)
    rel_err = abs(adj_dot - fd_dot) / max(1e-12, abs(fd_dot)) if judged else None
    return {"adj_dot": adj_dot, "fd_dot": fd_dot, "rel_err": rel_err, "judged": judged,
            "points": n, "points_unresolved": unresolved}
