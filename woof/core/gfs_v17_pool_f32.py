"""Pure-FP32 GFS v17 physics host pool, fused host/interstitial kernels, and low-VRAM chunked execution.

Activated ONLY when ``numerics != "strict"`` AND ``WOOF_GFS_V17_FP32_POOL=1`` (opt-in companion module).
Leaves ALL pinned forward files (``gfs_v17_host.py``, ``gfs_v17_bind.py``, ``gfs_radiation.py``,
``gfs_surface.py``, ``noahmp_gfs.py``, ``gfs_sice_ocean.py``, ``nsst.cu``, ``ugwpv1_gsldrag.py``,
``gfs_photochem.py``, ``tempo_gfs/*.cuh``) 100% byte-for-byte untouched, and never overlaps
the fast-numerics or fused-TEMPO files.

Designed for GPUs whose FP64 rate is 1:64 of FP32 (``sm_103`` and ``sm_120`` cards)
and ``sm_100`` cards, as well as 24 km 8-GPU GEFS (~128k cols/rank) and 60 km L127 single-GPU runs:
  1. Allocates the entire GFS v17 column pool in ``float32`` (with ``int32`` masks/indices) and aliases
     ``vertically_diffused_tracer_concentration`` / ``tendency_of_vertically_diffused_tracer_concentration``
     to ``tracer_concentration`` / ``tendency_of_tracer_concentration`` (``nvdiff == ntrac`` in GFS v17 TEMPO)
     and aliases unique 1-D surface fields directly into ``GfsSurfaceF32.S`` (~59% pool VRAM reduction).
  2. Uses pure-FP32 ``gfs_surface_f32`` (``GfsSurfaceF32``, ``GfsNsstF32``, ``NoahmpGfsF32``, ``sfc_sice`` f32)
     and ``gfs_photochem_f32`` with zero ``f64<->f32`` copy loops.
  3. Fuses ``_atmosphere``, tendency unpack, ``get_prs_fv3``, ``get_phi_fv3``, ``pbl_generic_post``,
     ``gwd_generic_post``, ``photochemistry_post``, and ``suite_interstitial_4`` into single-launch FP32 kernels.
  4. Uses single-pass ``gfs_rad_prep`` + chunked aerosol/radiation + column-chunked FP32 ``SamfGfsV17``
     (``precision="single"``) + column-chunked ``satmedmf`` so 60 km L127 peak VRAM drops from ~94.5 GiB
     to < 45 GiB (and host/surface/interstitial/SAMF/rad step time drops sharply).
"""
from __future__ import annotations

import calendar
import math
import os
from datetime import datetime, timedelta

import numpy as np

from woof.core import gfs_v17_bind as _bind
from woof.core import gfs_v17_host as _host
from woof.core import gfs_surface as _gs
from woof.core.gfs_surface_f32 import GfsNsstF32, GfsSurfaceF32, NoahmpGfsF32

CON_G = float(_host.CON_G)
CON_RD = float(_host.CON_RD)
CON_CP = float(_host.CON_CP)
ROCP = float(_host.ROCP)

_HOST_KMODS: dict[tuple[int, bool], object] = {}


#: Decode GFS ISO initialization array ``[year, month, day, 0, hour, minute, second, ms]`` -> UTC datetime: the
#: binder's one decoder (woof.core.gfs_v17_bind.start_time_from_iso), shared with the binary64 binder and the twin.
_start_time_from_iso = _bind.start_time_from_iso


def _pool_array_fingerprint(f: dict, extra_arrays: tuple = ()) -> int:
    """Compact deterministic 64-bit hash over ALL live pool array pointers, shapes, and dtypes."""
    import hashlib
    h = hashlib.blake2b(digest_size=8)
    for k in sorted(f):
        v = f[k]
        if _is_array(v) and hasattr(v, "data") and hasattr(v.data, "ptr"):
            h.update(f"{k}:{int(v.data.ptr)}:{v.shape}:{v.dtype};".encode("ascii"))
    for idx, a in enumerate(extra_arrays):
        if a is not None and hasattr(a, "data") and hasattr(a.data, "ptr"):
            h.update(f"__ex{idx}:{int(a.data.ptr)}:{a.shape}:{a.dtype};".encode("ascii"))
    return int.from_bytes(h.digest(), "little")


_HOST_KERNELS_LEGACY_SRC = r"""

extern "C" __global__ void gfs_atm_pack_f32(
    int ncol, int nlev, float con_g, float rocp,
    const float* __restrict__ u_in, const float* __restrict__ v_in,
    const float* __restrict__ theta_in, const float* __restrict__ exner_in,
    const float* __restrict__ p_in, const float* __restrict__ pi_in,
    const float* __restrict__ zi_in, const float* __restrict__ w_in,
    const float* __restrict__ rho_dry_in,
    const float* __restrict__ sp0, const float* __restrict__ sp1, const float* __restrict__ sp2,
    const float* __restrict__ sp3, const float* __restrict__ sp4, const float* __restrict__ sp5,
    const float* __restrict__ sp6, const float* __restrict__ sp7, const float* __restrict__ sp8,
    const float* __restrict__ sp9,
    float* __restrict__ t_start, float* __restrict__ t_cur,
    float* __restrict__ u_start, float* __restrict__ u_cur,
    float* __restrict__ v_start, float* __restrict__ v_cur,
    float* __restrict__ p_out, float* __restrict__ pi_out,
    float* __restrict__ ex_out, float* __restrict__ exi_out,
    float* __restrict__ phii_out, float* __restrict__ phil_out,
    float* __restrict__ omega_out,
    float* __restrict__ tr_start, float* __restrict__ tr_cur,
    float* __restrict__ sfc_ps, float* __restrict__ sfc_exi0,
    float* __restrict__ prslki_out, float* __restrict__ zlvl_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    long long plane = (long long)nlev * ncol;
    float z0 = zi_in[i];
    float pi0 = pi_in[i];
    float exi0 = powf(pi0 * 1.0e-5f, rocp);
    pi_out[i] = pi0;
    if (exi_out) exi_out[i] = exi0;
    phii_out[i] = 0.0f;
    if (sfc_ps) sfc_ps[i] = pi0;
    if (sfc_exi0) sfc_exi0[i] = exi0;

    const float* sps[10] = {sp0, sp1, sp2, sp3, sp4, sp5, sp6, sp7, sp8, sp9};

    for (int k = 0; k < nlev; ++k) {
        long long idx = (long long)k * ncol + i;
        long long idx1 = (long long)(k + 1) * ncol + i;
        float p = p_in[idx];
        float pi1 = pi_in[idx1];
        float ex_mpas = exner_in[idx];
        float t = theta_in[idx] * ex_mpas;
        float u = u_in[idx];
        float v = v_in[idx];
        float ex = powf(p * 1.0e-5f, rocp);
        float exi1 = powf(pi1 * 1.0e-5f, rocp);
        float z_lo = zi_in[idx] - z0;
        float z_hi = zi_in[idx1] - z0;
        float phii_lo = z_lo * con_g;
        float phii_hi = z_hi * con_g;
        float rv = sp0 ? fmaxf(sp0[idx], 0.0f) : 0.0f;
        float inv1p = 1.0f / (1.0f + rv);
        float wl = 0.5f * (w_in[idx] + w_in[idx1]);
        float rho = rho_dry_in[idx] * (1.0f + rv);

        t_start[idx] = t; t_cur[idx] = t;
        u_start[idx] = u; u_cur[idx] = u;
        v_start[idx] = v; v_cur[idx] = v;
        p_out[idx] = p;
        pi_out[idx1] = pi1;
        ex_out[idx] = ex;
        if (exi_out) exi_out[idx1] = exi1;
        phii_out[idx1] = phii_hi;
        phil_out[idx] = 0.5f * (phii_lo + phii_hi);
        omega_out[idx] = -rho * con_g * wl;

        if (k == 0) {
            if (prslki_out) prslki_out[i] = exi0 / ex;
            if (zlvl_out) zlvl_out[i] = 0.5f * z_hi;
        }

        for (int n = 0; n < 10; ++n) {
            long long tidx = (long long)n * plane + idx;
            float val = 0.0f;
            if (sps[n]) {
                float r = sps[n][idx];
                val = (n == 8) ? r : (r * inv1p);
            }
            tr_start[tidx] = val;
            tr_cur[tidx] = val;
        }
    }
}

extern "C" __global__ void gfs_tend_unpack_f32(
    long long plane, float rdt,
    const float* __restrict__ t1, const float* __restrict__ t0, const float* __restrict__ ex_mpas,
    const float* __restrict__ u1, const float* __restrict__ u0,
    const float* __restrict__ v1, const float* __restrict__ v0,
    const float* __restrict__ q1, const float* __restrict__ q0,
    float* __restrict__ dtheta, float* __restrict__ du, float* __restrict__ dv,
    float* __restrict__ dq0, float* __restrict__ dq1, float* __restrict__ dq2, float* __restrict__ dq3,
    float* __restrict__ dq4, float* __restrict__ dq5, float* __restrict__ dq6, float* __restrict__ dq7,
    float* __restrict__ dq8, float* __restrict__ dq9)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    dtheta[idx] = ((t1[idx] - t0[idx]) / ex_mpas[idx]) * rdt;
    du[idx] = (u1[idx] - u0[idx]) * rdt;
    dv[idx] = (v1[idx] - v0[idx]) * rdt;
    // GFS keeps the layer mass M = dp/g of the step start, so the dry mass the dynamics carries is M (1 - qv0) and
    // every fraction change is divided by the STEP-START dry share (GfsV17Host.phase_one gives the derivation)
    float inv0 = 1.0f / (1.0f - q0[idx]);
    float* outs[10] = {dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7, dq8, dq9};
    for (int n = 0; n < 10; ++n) {
        long long tidx = (long long)n * plane + idx;
        if (n == 8) {
            outs[n][idx] = (q1[tidx] - q0[tidx]) * rdt;
        } else {
            outs[n][idx] = ((q1[tidx] - q0[tidx]) * inv0) * rdt;
        }
    }
}

extern "C" __global__ void gfs_get_prs_fv3_f32(
    int ncol, int nlev, float fv,
    const float* __restrict__ prsi, const float* __restrict__ phii,
    const float* __restrict__ t0, const float* __restrict__ q0,
    float* __restrict__ delp, float* __restrict__ dgz)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long plane = (long long)nlev * ncol;
    if (idx >= plane) return;
    delp[idx] = prsi[idx] - prsi[idx + ncol];
    float tv = t0[idx] * (1.0f + fv * fmaxf(0.0f, q0[idx]));
    dgz[idx] = (phii[idx + ncol] - phii[idx]) / tv;
}

extern "C" __global__ void gfs_get_phi_fv3_f32(
    int ncol, int nlev, float fv,
    const float* __restrict__ t, const float* __restrict__ q,
    float* __restrict__ dgz, float* __restrict__ phii, float* __restrict__ phil)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    float p_lo = 0.0f;
    phii[i] = 0.0f;
    for (int k = 0; k < nlev; ++k) {
        long long idx = (long long)k * ncol + i;
        float d = dgz[idx] * t[idx] * (1.0f + fv * fmaxf(0.0f, q[idx]));
        dgz[idx] = d;
        float p_hi = p_lo + d;
        phii[idx + ncol] = p_hi;
        phil[idx] = 0.5f * (p_lo + p_hi);
        p_lo = p_hi;
    }
}

extern "C" __global__ void gfs_axpy_zero_f32(
    long long n, float dt,
    float* __restrict__ state, float* __restrict__ acc, const float* __restrict__ ten)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    state[idx] = state[idx] + dt * (acc[idx] + ten[idx]);
    acc[idx] = 0.0f;
}

extern "C" __global__ void gfs_add_inplace_f32(
    long long n, float* __restrict__ dst, const float* __restrict__ src)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += src[idx];
}

extern "C" __global__ void gfs_axpy_inplace_f32(
    long long n, float dt, float* __restrict__ dst, const float* __restrict__ src)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] += dt * src[idx];
}

extern "C" __global__ void gfs_interstitial_3_rhc_f32(
    int ncol, int nlev, float rb, float rp, float rt, float rm,
    const int* __restrict__ kpbl, const float* __restrict__ prslk,
    const float* __restrict__ w1, const float* __restrict__ w2,
    float* __restrict__ rhc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    int kk = kpbl[i] > 10 ? kpbl[i] - 1 : 9;
    if (kk >= nlev) kk = nlev - 1;
    float pk = prslk[(long long)kk * ncol + i];
    float inv_1mpk = 1.0f / (1.0f - pk);
    float inv_pk = 1.0f / pk;
    float ww1 = w1[i];
    float ww2 = w2[i];
    for (int k = 0; k < nlev; ++k) {
        long long idx = (long long)k * ncol + i;
        float pr = prslk[idx];
        float tem = (k < kk)
            ? (rb - (rb - rp) * (1.0f - pr) * inv_1mpk)
            : (rp - (rp - rt) * (pk - pr) * inv_pk);
        tem = rm * ww1 + tem * ww2;
        rhc[idx] = fminf(1.0f, fmaxf(0.0f, tem));
    }
}

__constant__ float c_retab[95] = {
    5.92779f, 6.26422f, 6.61973f, 6.99539f, 7.39234f, 7.81177f, 8.25496f, 8.72323f, 9.21800f, 9.74075f, 10.2930f,
    10.8765f, 11.4929f, 12.1440f, 12.8317f, 13.5581f, 14.2319f, 15.0351f, 15.8799f, 16.7674f, 17.6986f, 18.6744f, 19.6955f,
    20.7623f, 21.8757f, 23.0364f, 24.2452f, 25.5034f, 26.8125f, 27.7895f, 28.6450f, 29.4167f, 30.1088f, 30.7306f, 31.2943f,
    31.8151f, 32.3077f, 32.7870f, 33.2657f, 33.7540f, 34.2601f, 34.7892f, 35.3442f, 35.9255f, 36.5316f, 37.1602f, 37.8078f,
    38.4720f, 39.1508f, 39.8442f, 40.5552f, 41.2912f, 42.0635f, 42.8876f, 43.7863f, 44.7853f, 45.9170f, 47.2165f, 48.7221f,
    50.4710f, 52.4980f, 54.8315f, 57.4898f, 60.4785f, 63.7898f, 65.5604f, 71.2885f, 75.4113f, 79.7368f, 84.2351f, 88.8833f,
    93.6658f, 98.5739f, 103.603f, 108.752f, 114.025f, 119.424f, 124.954f, 130.630f, 136.457f, 142.446f, 148.608f, 154.956f,
    161.503f, 168.262f, 175.248f, 182.473f, 189.952f, 197.699f, 205.728f, 214.055f, 222.694f, 231.661f, 240.971f, 250.639f
};

extern "C" __global__ void gfs_interstitial_4_f32(
    long long plane, int convert_dry, float eps, float rd,
    const float* __restrict__ qi_cur, const float* __restrict__ sqi,
    const float* __restrict__ sh, const float* __restrict__ prsl, const float* __restrict__ tcp,
    float* __restrict__ ni_cur)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    float temp = tcp[idx];
    float shv = sh[idx];
    float pr = prsl[idx];
    float qi_diff = qi_cur[idx] - sqi[idx];
    float rho, qi_mp, ni_in, scale_out;
    if (convert_dry) {
        float one_m = 1.0f - shv;
        float qv_mp = shv / one_m;
        rho = (eps * pr) / (rd * temp * (qv_mp + eps));
        qi_mp = qi_diff / one_m;
        ni_in = ni_cur[idx] / one_m;
        scale_out = 1.0f / (1.0f + qv_mp);
    } else {
        rho = (eps * pr) / (rd * temp * (shv + eps));
        qi_mp = qi_diff;
        ni_in = ni_cur[idx];
        scale_out = 1.0f;
    }
    float dni = 0.0f;
    float q_ice = qi_mp * rho;
    if (q_ice != 0.0f) {
        float tr = truncf(temp);
        int id = (int)(tr - 179.0f);
        if (id < 1) id = 1;
        if (id > 94) id = 94;
        float corr = temp - tr;
        float reice = c_retab[id - 1] * (1.0f - corr) + c_retab[id] * corr;
        float lam = 3.0f / (2.0f * reice * 1.0e-6f);
        dni = __fdiv_rn(q_ice * lam * lam * lam, (3.14159265358979323846f * 890.0f)) / rho;
    }
    ni_cur[idx] = fmaxf(0.0f, ni_in + dni) * scale_out;
}
"""

_HOST_KERNELS_BOX_SRC = r"""
extern "C" __global__ void gfs_atm_pack_box_f32(
    int ncol, int nlev, float con_g, float rocp,
    const GfsStepParamsF32* __restrict__ params,
    float* __restrict__ t_start, float* __restrict__ t_cur,
    float* __restrict__ u_start, float* __restrict__ u_cur,
    float* __restrict__ v_start, float* __restrict__ v_cur,
    float* __restrict__ p_out, float* __restrict__ pi_out,
    float* __restrict__ ex_out, float* __restrict__ exi_out,
    float* __restrict__ phii_out, float* __restrict__ phil_out,
    float* __restrict__ omega_out,
    float* __restrict__ tr_start, float* __restrict__ tr_cur,
    float* __restrict__ sfc_ps, float* __restrict__ sfc_exi0,
    float* __restrict__ prslki_out, float* __restrict__ zlvl_out,
    float* __restrict__ q_init_sfc_out, int* __restrict__ date_us_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (date_us_out && i < 8) date_us_out[i] = params->date_us[i];
    if (i >= ncol) return;
    const float* u_in = (const float*)params->atm_ptrs[0];
    const float* v_in = (const float*)params->atm_ptrs[1];
    const float* theta_in = (const float*)params->atm_ptrs[2];
    const float* exner_in = (const float*)params->atm_ptrs[3];
    const float* p_in = (const float*)params->atm_ptrs[4];
    const float* pi_in = (const float*)params->atm_ptrs[5];
    const float* zi_in = (const float*)params->atm_ptrs[6];
    const float* w_in = (const float*)params->atm_ptrs[7];
    const float* rho_dry_in = (const float*)params->atm_ptrs[8];
    const float* sps[10];
    for (int n = 0; n < 10; ++n) sps[n] = (const float*)params->atm_ptrs[9 + n];

    long long plane = (long long)nlev * ncol;
    float z0 = zi_in[i];
    float pi0 = pi_in[i];
    float exi0 = powf(pi0 * 1.0e-5f, rocp);
    pi_out[i] = pi0;
    if (exi_out) exi_out[i] = exi0;
    phii_out[i] = 0.0f;
    if (sfc_ps) sfc_ps[i] = pi0;
    if (sfc_exi0) sfc_exi0[i] = exi0;

    for (int k = 0; k < nlev; ++k) {
        long long idx = (long long)k * ncol + i;
        long long idx1 = (long long)(k + 1) * ncol + i;
        float p = p_in[idx];
        float pi1 = pi_in[idx1];
        float ex_mpas = exner_in[idx];
        float t = theta_in[idx] * ex_mpas;
        float u = u_in[idx];
        float v = v_in[idx];
        float ex = powf(p * 1.0e-5f, rocp);
        float exi1 = powf(pi1 * 1.0e-5f, rocp);
        float z_lo = zi_in[idx] - z0;
        float z_hi = zi_in[idx1] - z0;
        float phii_lo = z_lo * con_g;
        float phii_hi = z_hi * con_g;
        float rv = sps[0] ? fmaxf(sps[0][idx], 0.0f) : 0.0f;
        float inv1p = 1.0f / (1.0f + rv);
        float wl = 0.5f * (w_in[idx] + w_in[idx1]);
        float rho = rho_dry_in[idx] * (1.0f + rv);

        t_start[idx] = t; t_cur[idx] = t;
        u_start[idx] = u; u_cur[idx] = u;
        v_start[idx] = v; v_cur[idx] = v;
        p_out[idx] = p;
        pi_out[idx1] = pi1;
        ex_out[idx] = ex;
        if (exi_out) exi_out[idx1] = exi1;
        phii_out[idx1] = phii_hi;
        phil_out[idx] = 0.5f * (phii_lo + phii_hi);
        omega_out[idx] = -rho * con_g * wl;

        if (k == 0) {
            if (prslki_out) prslki_out[i] = exi0 / ex;
            if (zlvl_out) zlvl_out[i] = 0.5f * z_hi;
        }

        for (int n = 0; n < 10; ++n) {
            long long tidx = (long long)n * plane + idx;
            float val = 0.0f;
            if (sps[n]) {
                float r = sps[n][idx];
                val = (n == 8) ? r : (r * inv1p);
            }
            tr_start[tidx] = val;
            tr_cur[tidx] = val;
            if (k == 0 && n == 0 && q_init_sfc_out) q_init_sfc_out[i] = val;
        }
    }
}

extern "C" __global__ void gfs_tend_unpack_box_f32(
    long long plane, const GfsStepParamsF32* __restrict__ params,
    const float* __restrict__ t1, const float* __restrict__ t0,
    const float* __restrict__ u1, const float* __restrict__ u0,
    const float* __restrict__ v1, const float* __restrict__ v0,
    const float* __restrict__ q1, const float* __restrict__ q0,
    float* __restrict__ dtheta, float* __restrict__ du, float* __restrict__ dv,
    float* __restrict__ dq0, float* __restrict__ dq1, float* __restrict__ dq2, float* __restrict__ dq3,
    float* __restrict__ dq4, float* __restrict__ dq5, float* __restrict__ dq6, float* __restrict__ dq7,
    float* __restrict__ dq8, float* __restrict__ dq9)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const float rdt = params->rdt;
    const float* ex_mpas = (const float*)params->atm_ptrs[3];
    dtheta[idx] = ((t1[idx] - t0[idx]) / ex_mpas[idx]) * rdt;
    du[idx] = (u1[idx] - u0[idx]) * rdt;
    dv[idx] = (v1[idx] - v0[idx]) * rdt;
    // GFS keeps the layer mass M = dp/g of the step start, so the dry mass the dynamics carries is M (1 - qv0) and
    // every fraction change is divided by the STEP-START dry share (GfsV17Host.phase_one gives the derivation)
    float inv0 = 1.0f / (1.0f - q0[idx]);
    float* outs[10] = {dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7, dq8, dq9};
    for (int n = 0; n < 10; ++n) {
        long long tidx = (long long)n * plane + idx;
        if (n == 8) {
            outs[n][idx] = (q1[tidx] - q0[tidx]) * rdt;
        } else {
            outs[n][idx] = ((q1[tidx] - q0[tidx]) * inv0) * rdt;
        }
    }
}
"""


def _build_host_kernels_src(fast_fwd: bool = False) -> str:
    if not fast_fwd:
        return _HOST_KERNELS_LEGACY_SRC
    from woof.core.gfs_v17_fast_graph import STEP_PARAMS_CUH
    return STEP_PARAMS_CUH + "\n" + _HOST_KERNELS_LEGACY_SRC + "\n" + _HOST_KERNELS_BOX_SRC


def _host_kmod(fast_fwd: bool = False):
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    key = (dev, bool(fast_fwd))
    mod = _HOST_KMODS.get(key)
    if mod is None:
        from woof.certify.kernel_manifest import record_module
        src = _build_host_kernels_src(fast_fwd=bool(fast_fwd))
        mod = cp.RawModule(code=src, options=("-std=c++17", "--fmad=true"), backend="nvrtc")
        mname = ('gfs_v17:gfs_v17_pool_f32:_host_kmod_fast'
                 if fast_fwd else 'gfs_v17:gfs_v17_pool_f32:_host_kmod')
        record_module(mname, source=src, options=('-std=c++17', '--fmad=true'), module=mod)
        _HOST_KMODS[key] = mod
    return mod


def _rad_prep_only(rad, cols, ts):
    """Run ONLY gfs_rad_prep on untouched GfsRadiation to obtain p_lev, p_lay, t_lay, relhum for MERRA-2 optics.

    Eliminates the redundant full McICA/LW/SW radiation pass without modifying pinned gfs_radiation.py.
    """
    from woof.core import gfs_radiation as R
    cp = rad.cp
    dt = rad.dt
    L = rad.nlay
    nc = int(cols["tsfc"].size)
    A = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=dt))
    c = {k: A(v) for k, v in cols.items()}
    w = {n: cp.empty((L, nc), dt) for n in rad.COLWORK_LAY}
    w["p_lev"] = cp.empty((L + 1, nc), dt)
    w["t_lev"] = cp.empty((L + 1, nc), dt)
    for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
        w[n] = cp.empty(nc, dt)
    w["cloudy_lw"] = cp.empty(nc, cp.int32)
    rad._keep = []
    colin = rad._struct(rad.COLIN, dict(nc=nc, nlay=L, **c))
    colwork = rad._struct(rad.COLWORK, w)
    co2map = cp.asarray(np.ascontiguousarray(ts["co2map"], dtype=dt))
    rad._keep.append(co2map)
    cfg = dict(
        lw_tmin=rad.lw["temp_ref_min"], lw_tmax=rad.lw["temp_ref_max"],
        lw_pmin=rad.lw["press_ref_min"], lw_pmax=rad.lw["press_ref_max"],
        radliq_lwr=rad.cl["radliq_lwr"], radliq_upr=rad.cl["radliq_upr"],
        radice_lwr=rad.cl["radice_lwr"], radice_upr=rad.cl["radice_upr"],
        con_g=R.CON_G, con_rd=R.CON_RD, con_eps=R.CON_EPS, con_epsm1=R.CON_EPSM1, con_fvirt=R.CON_FVIRT,
        con_epsqs=R.CON_EPSQS, con_ttp=R.CON_TTP, con_pi=R.CON_PI, alpha0=200.0, smear=1,
        tbpvs=rad.tbpvs_dev, nxpvs=rad.nxpvs, c1xpvs=rad.c1xpvs, c2xpvs=rad.c2xpvs, co2map=co2map,
        co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / R.CON_PI) / 15.0, hfpi=0.5 * R.CON_PI,
        ch4=R.CH4VMR_DEF, n2o=R.N2OVMR_DEF, o2=R.O2VMR_DEF, sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"],
        solhr=ts["solhr"], anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
    )
    prepcfg = rad._struct(rad.PREPCFG, cfg)
    rad.mod.get_function("gfs_rad_prep")(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
    return {"p_lev": w["p_lev"], "p_lay": w["p_lay"], "t_lay": w["t_lay"], "relhum": w["relhum"]}


# ---------------------------------------------------------------------------------------------------
# FP32 Bindings companion (leaves pinned GfsV17Bindings 100% untouched)
# ---------------------------------------------------------------------------------------------------

def _put_f32(f: dict, std: str, value, ftype: str | None = None) -> None:
    import cupy as cp
    cur = _bind.get(f, std)
    if cur is None:
        if ftype in ("integer", "logical"):
            f[std] = cp.ascontiguousarray(cp.asarray(value)).astype(cp.int32)
        else:
            f[std] = cp.ascontiguousarray(cp.asarray(value, dtype=cp.float32)).copy()
        return
    value = cp.asarray(value)
    if value.shape != cur.shape and value.ndim == cur.ndim and value.shape[1:] == cur.shape[1:] and value.shape[0] > cur.shape[0]:
        value = value[: cur.shape[0]]
    if cur.dtype == cp.int32 and ftype == "logical":
        cur[...] = (value != 0).astype(cp.int32)
    elif cur.dtype == cp.int32:
        cur[...] = cp.rint(value).astype(cp.int32) if value.dtype.kind == "f" else value.astype(cp.int32)
    else:
        cur[...] = value if value.dtype == cur.dtype else value.astype(cur.dtype)

class GfsV17BindingsF32:
    """Pure-FP32 / chunked low-VRAM slot bindings for GfsV17HostF32 (fast mode only)."""

    def __init__(self, ncol: int, nlev: int, *, sfc_f32: GfsSurfaceF32, aliased_stds: set[str],
                 radiation_data: str | None = None, drag=None, drag_overrides: dict | None = None,
                 fast_forward: bool = False):
        self.ncol, self.nlev = int(ncol), int(nlev)
        self.numerics = "fast"
        self.radiation_data = radiation_data
        self.drag = drag
        self._drag_from_pool_owned = False
        self.drag_overrides = dict(drag_overrides or {})
        self._surface = sfc_f32
        self._aliased_stds = aliased_stds
        self._nsst = None
        self._noahmp = None
        self._noahmp_names = None
        self._noahmp_intents = None
        self._samf = None
        self._samf_chunk = 32768 if self.nlev > 64 else 65536
        self._samf_chunk = min(self._samf_chunk, self.ncol)
        self._rad = None
        self._photo = None
        self._fast_fwd = bool(fast_forward)
        self._kmod = _host_kmod(fast_fwd=self._fast_fwd)
        self._sfc_sync_plan = self._build_sfc_sync_plan()
        self._fast_arena = None
        self._fast_satmedmf = None
        self._fast_samf = None
        self._fast_ugwp = None
        self._fast_sice = None
        self._fast_inter = None
        self._fast_i3_trmap = None
        self._fast_dcyc_surf = None
        self._fast_dcyc_lat = None
        self._fast_photo_k = None
        self._fast_dcyc = None
        self._fast_photo = None
        self._fast_sfc_sync = None
        self._fast_i1_w_init = False
        self._graph_d_params = None

    def _arena(self):
        if self._fast_arena is None:
            from woof.core.gfs_v17_fast_kernels import SharedScratchArena
            cap = _persistent_fast_arena_cap_bytes(self._fast_fwd, self.ncol, self.nlev)
            self._fast_arena = SharedScratchArena(cap_bytes=cap)
        return self._fast_arena

    def _sfc_sync(self):
        if self._fast_sfc_sync is None:
            from woof.core.gfs_v17_fast_kernels import SurfaceSyncF32
            self._fast_sfc_sync = SurfaceSyncF32(self.ncol)
        return self._fast_sfc_sync

    def invalidate_fast_caches(self, f: dict | None = None) -> None:
        """Invalidate ALL cached device pointer tables, derived helpers, and active-column lists."""
        self._fast_i1_w_init = False
        self._fast_i3_trmap = None
        self._fast_i3_ntrans = 0
        self._photo = None
        self._fast_photo = None
        self._fast_ugwp = None
        if self._nsst is not None and hasattr(self._nsst, "invalidate_caches"):
            self._nsst.invalidate_caches()
        if self._fast_sfc_sync is not None:
            self._fast_sfc_sync.invalidate()
        if self._fast_dcyc is not None:
            self._fast_dcyc.invalidate()
        if self._noahmp is not None and hasattr(self._noahmp, "invalidate"):
            self._noahmp.invalidate()
        if self._fast_sice is not None and hasattr(self._fast_sice, "invalidate"):
            self._fast_sice.invalidate(f)

    def invalidate_masks(self, f: dict | None = None) -> None:
        """Drop land/ice compaction lists and Noah-MP dry buffer so they rebuild AFTER composites_pre/i1."""
        if self._noahmp is not None and hasattr(self._noahmp, "invalidate"):
            self._noahmp.invalidate()
        self._fast_sice = None

    def prepare_for_graph(self, f: dict) -> bool:
        """Pre-bind/validate all fast-path pointer tables & helpers OUTSIDE CUDA Graph capture.

        Returns True iff every scheme in Phase 1 can run inside begin_capture..end_capture with
        zero allocations, zero cp.asarray H2D pointer uploads, and zero layout-conversion temporaries.
        """
        if not self._fast_fwd:
            return False
        import cupy as cp
        from woof.ocean import nsst as _nsst
        # 1. Surface gather/scatter + generic_post_land tables (and pre-create twa if waxy exists)
        ins_by = {sch: plan[0] for sch, plan in self._sfc_sync_plan.items()}
        outs_by = {sch: plan[1] for sch, plan in self._sfc_sync_plan.items()}
        if not self._sfc_sync().prepare_for_graph(self._surface, f, ins_by, outs_by):
            return False
        # 2. dcyc2t3 direct-pool pointer table
        if self._fast_dcyc is None:
            from woof.core.gfs_v17_fast_kernels import Dcyc2t3PoolF32
            self._fast_dcyc = Dcyc2t3PoolF32(self.ncol, self.nlev)
        if not self._fast_dcyc.prepare_for_graph(f):
            return False
        # 3. NSST direct-flag pointer tables
        if self._nsst is None:
            self._nsst = GfsNsstF32(self.ncol, fast_fwd=self._fast_fwd)
            names = {}
            for sch in ("sfc_nst_post", "sfc_nst", "sfc_nst_pre"):
                names.update(_bind.local_to_standard(sch))
            self._nsst_names = names
        names_nsst = self._nsst_names
        nsst_in = {n: _bind.get(f, names_nsst[n]) for n in _nsst.INPUTS}
        nsst_st = {n: _bind.get(f, names_nsst[n]) for n in _nsst.STATE}
        lake = _bind.get(f, names_nsst.get("use_lake_model", "flag_for_using_lake_model"))
        if not self._nsst.prepare_for_graph(
            nsst_in, nsst_st,
            _bind.get(f, "flag_nonzero_wet_surface_fraction"),
            _bind.get(f, "flag_for_iteration"),
            _bind.get(f, "flag_for_guess_run"),
            lake,
        ):
            return False
        # 4. Noah-MP compact binding (rebuilds dry bool buffer & land_idx outside capture!)
        if self._noahmp is None:
            from woof.core.gfs_v17_fast_kernels import NoahmpGfsCompactF32
            self._noahmp = NoahmpGfsCompactF32(self.ncol)
            self._noahmp_names = _bind.local_to_standard("noahmpdrv")
            self._noahmp_intents = {a["local_name"].lower(): a["intent"] for a in _bind.scheme_args("noahmpdrv")}
        if not self._noahmp.prepare_for_graph(f, self._noahmp_names, _bind.get, _bind.scalar):
            return False
        # 5. SICE compact active-ice list & layout check
        if self._fast_sice is None:
            from woof.core.gfs_v17_fast_kernels import SiceCompactF32
            self._fast_sice = SiceCompactF32(f)
        if not self._fast_sice.prepare_for_graph(f):
            return False
        # 6. Pre-init SATMEDMF / UGWP / SAMF / Photochem / i3 helpers outside capture
        vd = _bind.get(f, "vertically_diffused_tracer_concentration")
        if vd is None:
            return False
        if self._fast_satmedmf is None:
            from woof.core.gfs_v17_fast_kernels import SatmedmfGfsF32
            self._fast_satmedmf = SatmedmfGfsF32(self.ncol, self.nlev, ntrac=int(vd.shape[0]), arena=self._arena())
        if self._fast_ugwp is None:
            from woof.core.gfs_v17_fast_kernels import UgwpGfsF32
            self._fast_ugwp = UgwpGfsF32(f, self.ncol, self.nlev, drag_overrides=self.drag_overrides, arena=self._arena())
        if self._fast_samf is None:
            from woof.core.gfs_v17_fast_kernels import SamfGfsF32
            self._fast_samf = SamfGfsF32(self.nlev, self.ncol, arena=self._arena())
        # Ensure SAMF fallback pads are never lazily allocated inside capture
        tr_samf = self._fast_samf.tr
        for key_s in ("convective_transportable_tracers", "tendency_of_convective_transportable_tracers"):
            arr_s = _bind.get(f, key_s)
            if arr_s is None:
                return False
            if (arr_s.shape[0] < tr_samf.nn
                    and self._fast_samf._backed_full_array(arr_s, tr_samf.nn, self.nlev, self.ncol) is None):
                return False
        oz_on = bool(_bind.scalar(f, "flag_for_nrl_2015_ozone_scheme"))
        h2o_on = bool(_bind.scalar(f, "flag_for_stratospheric_water_vapor_physics"))
        if oz_on or h2o_on:
            if self._photo is None or (h2o_on and self._photo.h2of is None):
                from woof.core import gfs_photochem as G
                start = _start_time_from_iso(f["date_and_time_at_model_initialization_in_iso_order"])
                self._photo = G.GfsPhotochemistry(
                    latitude_deg=_bind.need(f, "latitude_in_degree", "GFS_photochemistry"),
                    start_time=start, ozone=oz_on, h2o=h2o_on, precision="single",
                )
                self._fast_photo = None
            if self._fast_photo is None:
                from woof.core.gfs_v17_fast_kernels import PhotochemF32
                self._fast_photo = PhotochemF32(self._photo, self.ncol, self.nlev)
        if self._fast_i3_trmap is None:
            s3 = "GFS_suite_interstitial_3"
            ntrac = int(_bind.scalar(f, "number_of_tracers"))
            do_tr = (bool(_bind.scalar(f, "flag_for_Chikira_Sugiyama_deep_convection", False))
                     or bool(_bind.scalar(f, "flag_for_scale_aware_TKE_moist_EDMF_PBL", False))
                     or bool(_bind.scalar(f, "flag_for_convective_transport_of_tracers", False)))
            tr_list = []
            if do_tr:
                flag = cp.asnumpy(_bind.need(f, "flag_convective_tracer_transport_interstitial", s3)).astype(bool)
                for n in range(2, ntrac + 1):
                    if flag[n - 1]:
                        tr_list.append(n)
            self._fast_i3_trmap = cp.asarray(np.array(tr_list or [1], dtype=np.int32))
            self._fast_i3_ntrans = len(tr_list)
        # Ensure acc_q == 0 bypass invariant before first graph capture
        if not self._fast_i1_w_init:
            acc_q = f.get("process_split_cumulative_tendency_of_tracers")
            if acc_q is not None:
                acc_q.fill(0)
        return True

    def _inter_mod(self):
        if self._fast_inter is None:
            from woof.core.gfs_v17_fast_kernels import _fused_inter_module
            self._fast_inter = _fused_inter_module()
        return self._fast_inter

    def _build_sfc_sync_plan(self) -> dict[str, tuple[list, list]]:
        """Precompute ONLY non-aliased fields to sync in/out for each surface scheme."""
        plans = {}
        for sch, smap in _bind.surface_map().items():
            ins, outs = [], []
            for fld, a in smap.items():
                std = a["standard_name"]
                if std in self._aliased_stds:
                    continue
                idx = _gs.INDEX[fld]
                ins.append((idx, std))
                if a["intent"] in ("out", "inout"):
                    outs.append((idx, std, a["type"]))
            plans[sch] = (ins, outs)
        return plans

    def bindings(self) -> dict:
        return {
            "get_prs_fv3": self.get_prs_fv3,
            "GFS_suite_interstitial_1": self.suite_interstitial_1,
            "GFS_surface_generic_pre": self._sfc("GFS_surface_generic_pre", lambda g, c, f: g.generic_pre()),
            "GFS_surface_composites_pre": self._sfc(
                "GFS_surface_composites_pre",
                lambda g, c, f: (g.composites_pre_box(self._graph_d_params)
                                 if self._graph_d_params is not None else g.composites_pre(int(c.kdt))),
            ),
            "dcyc2t3": self.dcyc2t3,
            "GFS_surface_composites_inter": self._sfc("GFS_surface_composites_inter", lambda g, c, f: g.composites_inter()),
            "GFS_suite_interstitial_2": self.suite_interstitial_2,
            "sfc_diff": self._sfc("sfc_diff", lambda g, c, f: g.sfc_diff()),
            "GFS_surface_loop_control_part1": self._sfc("GFS_surface_loop_control_part1", lambda g, c, f: g.loop_part1(int(c.iteration))),
            "sfc_nst_pre": self.nsst,
            "sfc_nst": self.fused,
            "sfc_nst_post": self.fused,
            "noahmpdrv": self.noahmpdrv,
            "sfc_land": self.sfc_land,
            "sfc_sice": self.sfc_sice,
            "GFS_surface_loop_control_part2": self._sfc("GFS_surface_loop_control_part2", lambda g, c, f: g.loop_part2(int(c.iteration))),
            "GFS_surface_composites_post": self._sfc("GFS_surface_composites_post", lambda g, c, f: g.composites_post()),
            "sfc_diag": self._sfc("sfc_diag", lambda g, c, f: g.sfc_diag()),
            "sfc_diag_post": self._sfc(
                "sfc_diag_post",
                lambda g, c, f: g.sfc_diag_post(bool(_bind.scalar(f, "flag_for_diagnostics", True))),
            ),
            "GFS_surface_generic_post": self._sfc(
                "GFS_surface_generic_post",
                lambda g, c, f: g.generic_post(float(c.extra["dtf"]), bool(_bind.scalar(f, "flag_for_diagnostics", True))),
            ),
            "GFS_PBL_generic_pre": self.pbl_generic_pre,
            "satmedmfvdifq": self.satmedmfvdifq,
            "GFS_PBL_generic_post": self.pbl_generic_post,
            "GFS_GWD_generic_pre": self.gwd_generic_pre,
            "GFS_GWD_generic_post": self.gwd_generic_post,
            "GFS_photochemistry": self.photochemistry,
            "GFS_photochemistry_post": self.photochemistry_post,
            "get_phi_fv3": self.get_phi_fv3,
            "GFS_suite_interstitial_3": self.suite_interstitial_3,
            "GFS_suite_interstitial_4": self.suite_interstitial_4,
            "cnvc90": self.cnvc90,
            "samfdeepcnv": self.samf_chain,
            "GFS_DCNV_generic_post": self.fused,
            "samfshalcnv": self.fused,
            "GFS_SCNV_generic_post": self.fused,
            "ugwpv1_gsldrag": self.ugwpv1_gsldrag,
            "ugwpv1_gsldrag_post": self.ugwpv1_gsldrag_post,
        }

    def fused(self, state, ctx) -> None:
        return None

    # -- phys_ps ------------------------------------------------------------------------------------
    def get_prs_fv3(self, state, ctx) -> None:
        f = state.fields
        s = "get_prs_fv3"
        prsi = _bind.need(f, "air_pressure_at_interface", s)
        phii = _bind.need(f, "geopotential_at_interface", s)
        t0 = _bind.need(f, "physics_timestep_initial_air_temperature", s)
        q0 = _bind.need(f, "physics_timestep_initial_specific_humidity", s)
        delp = _bind.need(f, "air_pressure_difference_between_midlayers", s)
        dgz = _bind.need(f, "geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature", s)
        fv = float(_bind.scalar(f, "ratio_of_vapor_to_dry_air_gas_constants_minus_one"))
        plane = self.nlev * self.ncol
        self._kmod.get_function("gfs_get_prs_fv3_f32")(
            ((plane + 255) // 256,), (256,),
            (np.int32(self.ncol), np.int32(self.nlev), np.float32(fv), prsi, phii, t0, q0, delp, dgz),
        )

    def suite_interstitial_1(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "GFS_suite_interstitial_1"
        slmsk = _bind.need(f, "area_type", s)
        area = _bind.need(f, "cell_area", s)
        dxmin = float(_bind.scalar(f, "min_grid_scale"))
        dxinv = float(_bind.scalar(f, "reciprocal_of_grid_scale_range"))
        if self._fast_fwd:
            for name in ("x_wind", "y_wind", "air_temperature"):
                key = "process_split_cumulative_tendency_of_" + name
                if key not in f:
                    f[key] = cp.zeros((self.nlev, self.ncol), dtype=cp.float32)
            plane = self.nlev * self.ncol
            init_w = 0 if self._fast_i1_w_init else 1
            if init_w:
                acc_q = f.get("process_split_cumulative_tendency_of_tracers")
                if acc_q is not None:
                    acc_q.fill(0)
            self._inter_mod().get_function("gfs_interstitial_1_fused_f32")(
                ((plane + 255) // 256,), (256,),
                (np.int64(plane), np.int32(self.ncol), np.int32(init_w),
                 np.float32(dxmin), np.float32(dxinv),
                 slmsk, area, _bind.need(f, "surface_air_pressure", s),
                 f["sea_land_ice_mask"],
                 f["grid_size_related_coefficient_used_in_scale_sensitive_schemes"],
                 f["grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement"],
                 f["surface_air_pressure_diag"],
                 f["process_split_cumulative_tendency_of_x_wind"],
                 f["process_split_cumulative_tendency_of_y_wind"],
                 f["process_split_cumulative_tendency_of_air_temperature"]),
            )
            self._fast_i1_w_init = True
            return
        f["sea_land_ice_mask"][...] = cp.rint(slmsk).astype(cp.int32)
        w1 = cp.clip((cp.log(area) - np.float32(dxmin)) * np.float32(dxinv), np.float32(0.0), np.float32(1.0))
        f["grid_size_related_coefficient_used_in_scale_sensitive_schemes"][...] = w1
        f["grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement"][...] = np.float32(1.0) - w1
        f["surface_air_pressure_diag"][...] = _bind.need(f, "surface_air_pressure", s)
        for name in ("x_wind", "y_wind", "air_temperature"):
            key = "process_split_cumulative_tendency_of_" + name
            if key not in f:
                f[key] = cp.zeros((self.nlev, self.ncol), dtype=cp.float32)
            else:
                f[key].fill(0)
        f["process_split_cumulative_tendency_of_tracers"].fill(0)

    def suite_interstitial_2(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "GFS_suite_interstitial_2"
        dtf = np.float32(_bind.scalar(f, "timestep_for_dynamics"))
        if self._fast_fwd:
            do_diag = 1 if bool(_bind.scalar(f, "flag_for_diagnostics")) else 0
            self._inter_mod().get_function("gfs_interstitial_2_fused_f32")(
                ((self.ncol + 255) // 256,), (256,),
                (np.int32(self.ncol), dtf, np.int32(do_diag),
                 _bind.need(f, "instantaneous_cosine_of_zenith_angle", s),
                 _bind.need(f, "surface_downwelling_shortwave_flux", s),
                 _bind.need(f, "duration_of_sunshine", s),
                 _bind.need(f, "land_area_fraction_for_microphysics", s),
                 _bind.need(f, "sea_ice_area_fraction_of_sea_area_fraction", s),
                 _bind.need(f, "surface_upwelling_longwave_flux_over_land", s),
                 _bind.need(f, "surface_upwelling_longwave_flux_over_ice", s),
                 _bind.need(f, "surface_upwelling_longwave_flux_over_water", s),
                 _bind.need(f, "surface_downwelling_longwave_flux", s),
                 _bind.need(f, "surface_air_pressure", s),
                 f["surface_upwelling_longwave_flux"],
                 f["cumulative_surface_downwelling_longwave_flux_multiplied_by_timestep"],
                 f["cumulative_surface_upwelling_longwave_flux_multiplied_by_timestep"],
                 f["cumulative_surface_pressure_multiplied_by_timestep"],
                 f["cloud_top_entrainment_instability_value"]),
            )
            return
        if bool(_bind.scalar(f, "flag_for_diagnostics")):
            xcosz = _bind.need(f, "instantaneous_cosine_of_zenith_angle", s)
            dsw = _bind.need(f, "surface_downwelling_shortwave_flux", s)
            sun = _bind.need(f, "duration_of_sunshine", s)
            ok = xcosz >= np.float32(0.0001)
            tem1 = dsw / cp.where(ok, xcosz, np.float32(1.0))
            sun[...] = cp.where(ok & (tem1 >= np.float32(120.0)), sun + dtf, sun)
            frland = _bind.need(f, "land_area_fraction_for_microphysics", s)
            cice = _bind.need(f, "sea_ice_area_fraction_of_sea_area_fraction", s)
            one_m = np.float32(1.0) - frland
            tem = one_m * cice
            ulw = (_bind.need(f, "surface_upwelling_longwave_flux_over_land", s) * frland
                   + _bind.need(f, "surface_upwelling_longwave_flux_over_ice", s) * tem
                   + _bind.need(f, "surface_upwelling_longwave_flux_over_water", s) * (one_m - tem))
            f["surface_upwelling_longwave_flux"][...] = ulw
            f["cumulative_surface_downwelling_longwave_flux_multiplied_by_timestep"][...] += (
                _bind.need(f, "surface_downwelling_longwave_flux", s) * dtf)
            f["cumulative_surface_upwelling_longwave_flux_multiplied_by_timestep"][...] += ulw * dtf
            f["cumulative_surface_pressure_multiplied_by_timestep"][...] += (
                _bind.need(f, "surface_air_pressure", s) * dtf)
        f["cloud_top_entrainment_instability_value"].fill(np.float32(10.0))

    # -- surface (zero-copy FP32) -------------------------------------------------------------------
    def _sfc(self, scheme: str, call):
        ins, outs = self._sfc_sync_plan[scheme]

        def bound(state, ctx):
            import cupy as cp
            g = self._surface
            f = state.fields
            if self._fast_fwd:
                sync = self._sfc_sync()
                sync.gather(scheme, g, f, ins)
                call(g, ctx, f)
                sync.scatter(scheme, g, f, outs, _put_f32)
                if scheme == "GFS_surface_generic_post":
                    do_diag = bool(_bind.scalar(f, "flag_for_diagnostics"))
                    dtf = float(_bind.scalar(f, "timestep_for_dynamics"))
                    sync.generic_post_land(g, f, dtf, do_diag)
                return
            for idx, std in ins:
                v = _bind.get(f, std)
                if v is not None:
                    g.S[idx] = v if v.dtype == cp.float32 else v.astype(cp.float32)
            if scheme == "GFS_surface_generic_pre":
                g.S[_gs.INDEX["phil1"]] = _bind.need(f, "geopotential", scheme)[0]
                vt = _bind.need(f, "vegetation_type_classification", scheme)
                g.S[_gs.INDEX["vegtype"]] = vt if vt.dtype == cp.float32 else vt.astype(cp.float32)
            call(g, ctx, f)
            for idx, std, ftype in outs:
                _put_f32(f, std, g.S[idx], ftype)
            if scheme == "GFS_surface_generic_post":
                for diag, start in (("air_temperature_at_lowest_model_layer_for_diag", "t1"),
                                    ("water_vapor_specific_humidity_at_lowest_model_layer_for_diag", "q1"),
                                    ("x_wind_at_lowest_model_layer_for_diag", "u1"),
                                    ("y_wind_at_lowest_model_layer_for_diag", "v1")):
                    f[diag][...] = g.S[_gs.INDEX[start]]
                self._generic_post_land(f)
        bound.__name__ = scheme
        return bound

    def _generic_post_land(self, f) -> None:
        if not bool(_bind.scalar(f, "flag_for_diagnostics")):
            return
        n = _bind.local_to_standard("GFS_surface_generic_post")
        dtf = np.float32(_bind.scalar(f, "timestep_for_dynamics"))
        for acc, rate in (("evbsa", "evbs"), ("evcwa", "evcw"), ("transa", "trans"), ("sbsnoa", "sbsno"),
                          ("snowca", "snowc"), ("snohfa", "snohf"), ("srunoff", "runof"), ("tecan", "ecan"),
                          ("tetran", "etran"), ("tedir", "edir"), ("paha", "pah")):
            a, r = _bind.get(f, n[acc]), _bind.get(f, n[rate])
            if a is not None and r is not None:
                a[...] += r * dtf
        a = _bind.get(f, n["runoff"])
        if a is not None:
            a[...] += (_bind.need(f, n["drain"], "GFS_surface_generic_post")
                       + _bind.need(f, n["runof"], "GFS_surface_generic_post")) * dtf
        if _bind.get(f, n["waxy"]) is not None:
            _put_f32(f, n["twa"], _bind.need(f, n["waxy"], "GFS_surface_generic_post"))

    def dcyc2t3(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "dcyc2t3"
        if self._fast_fwd:
            # Validate ALL 1-D (ncol,) and 2-D (nlev, ncol) fields + partial ten_t/dtdt byte overlap
            # BEFORE entering either binary32 RRTMGP v2 or the fast-physics Dcyc2t3PoolF32 so malformed/short/strided
            # inputs ALWAYS fall back cleanly to safe stock rad.dcyc2t3().
            from woof.core.gfs_v17_fast_kernels import _DCYC_POOL_FIELD_ORDER
            _exp1d = (int(self.ncol),)
            _exp2d = (int(self.nlev), int(self.ncol))
            _int_f = {
                "flag_nonzero_land_surface_fraction",
                "flag_nonzero_sea_ice_surface_fraction",
                "flag_nonzero_wet_surface_fraction",
            }
            _f2d = {
                "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep",
                "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep",
                "tendency_of_air_temperature",
                "process_split_cumulative_tendency_of_air_temperature",
            }
            _fast_dcyc_safe = True
            for _std in _DCYC_POOL_FIELD_ORDER:
                if _std == "__lat__":
                    _arr = _bind.get(f, "latitude")
                    if _arr is None:
                        _arr = _bind.get(f, "sine_of_latitude")
                else:
                    _arr = _bind.get(f, _std)
                _wdt = cp.int32 if _std in _int_f else cp.float32
                _wsh = _exp2d if _std in _f2d else _exp1d
                if not (isinstance(_arr, cp.ndarray) and _arr.dtype == _wdt and _arr.flags.c_contiguous and _arr.shape == _wsh):
                    _fast_dcyc_safe = False
                    break
            if _fast_dcyc_safe:
                _ten_a = f.get("tendency_of_air_temperature")
                _dtdt_a = f.get("process_split_cumulative_tendency_of_air_temperature")
                _p1, _p2 = int(_ten_a.data.ptr), int(_dtdt_a.data.ptr)
                if _p1 != _p2 and max(_p1, _p2) < min(_p1 + int(_ten_a.nbytes), _p2 + int(_dtdt_a.nbytes)):
                    _fast_dcyc_safe = False
            if _fast_dcyc_safe:
                if self._graph_d_params is None:
                    from woof.core import gfs_radiation_fast as _grf
                    rad = self.radiation()
                    if isinstance(rad, _grf.GfsRadiationFast):
                        if _grf.run_pool_dcyc2t3_v2(self, state, rad):
                            return
                        # If v2 rejected (e.g. extra output/alias check), fall through to safe stock rad.dcyc2t3()!
                        _fast_dcyc_safe = False
            if _fast_dcyc_safe:
                if self._fast_dcyc is None:
                    from woof.core.gfs_v17_fast_kernels import Dcyc2t3PoolF32
                    self._fast_dcyc = Dcyc2t3PoolF32(self.ncol, self.nlev)
                self._fast_dcyc.run_pool(
                    f,
                    solhr=float(_bind.scalar(f, "forecast_utc_hour")),
                    slag=float(_bind.scalar(f, "equation_of_time")),
                    sdec=float(_bind.scalar(f, "sine_of_solar_declination_angle")),
                    cdec=float(_bind.scalar(f, "cosine_of_solar_declination_angle")),
                    deltim=float(_bind.scalar(f, "timestep_for_dynamics")),
                    fhswr=float(_bind.scalar(f, "period_of_shortwave_radiation_calls")),
                    d_params=self._graph_d_params,
                )
                return
        rad = self.radiation()
        surf = (_bind.need(f, "flag_nonzero_land_surface_fraction", s).astype(cp.int32)
                + 2 * _bind.need(f, "flag_nonzero_sea_ice_surface_fraction", s).astype(cp.int32)
                + 4 * _bind.need(f, "flag_nonzero_wet_surface_fraction", s).astype(cp.int32))
        lat = _bind.get(f, "latitude")
        if lat is None:
            lat = cp.arcsin(_bind.need(f, "sine_of_latitude", s))
        inp = dict(
            coszen=_bind.need(f, "cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep", s),
            lon=_bind.need(f, "longitude", s), lat=lat,
            tf=_bind.need(f, "physics_timestep_initial_air_temperature_at_surface_adjacent_layer", s),
            tsflw=_bind.need(f, "air_temperature_at_surface_adjacent_layer_on_radiation_timestep", s),
            sfcdlw=_bind.need(f, "surface_downwelling_longwave_flux_on_radiation_timestep", s),
            tsfc_lnd=_bind.need(f, "surface_skin_temperature_over_land", s),
            tsfc_ice=_bind.need(f, "surface_skin_temperature_over_ice", s),
            tsfc_wat=_bind.need(f, "surface_skin_temperature_over_water", s),
            emis_lnd=_bind.need(f, "surface_longwave_emissivity_over_land", s),
            emis_ice=_bind.need(f, "surface_longwave_emissivity_over_ice", s),
            emis_wat=_bind.need(f, "surface_longwave_emissivity_over_water", s),
            surf=surf,
            sfcnsw=_bind.need(f, "surface_net_downwelling_shortwave_flux_on_radiation_timestep", s),
            sfcdsw=_bind.need(f, "surface_downwelling_shortwave_flux_on_radiation_timestep", s),
            sfcdswc=_bind.need(f, "surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", s),
            nirbmu=_bind.need(f, "surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", s),
            nirdfu=_bind.need(f, "surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", s),
            visbmu=_bind.need(f, "surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", s),
            visdfu=_bind.need(f, "surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", s),
            nirbmd=_bind.need(f, "surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", s),
            nirdfd=_bind.need(f, "surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", s),
            visbmd=_bind.need(f, "surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", s),
            visdfd=_bind.need(f, "surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", s),
            swh=_bind.need(f, "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", s),
            hlw=_bind.need(f, "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", s),
        )
        o = rad.dcyc2t3(inp, float(_bind.scalar(f, "forecast_utc_hour")), float(_bind.scalar(f, "equation_of_time")),
                        float(_bind.scalar(f, "sine_of_solar_declination_angle")),
                        float(_bind.scalar(f, "cosine_of_solar_declination_angle")),
                        float(_bind.scalar(f, "timestep_for_dynamics")),
                        float(_bind.scalar(f, "period_of_shortwave_radiation_calls")))
        out = {
            "xcosz": "instantaneous_cosine_of_zenith_angle",
            "xmu": "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes",
            "adjsfcdlw": "surface_downwelling_longwave_flux",
            "adjulw_lnd": "surface_upwelling_longwave_flux_over_land",
            "adjulw_ice": "surface_upwelling_longwave_flux_over_ice",
            "adjulw_wat": "surface_upwelling_longwave_flux_over_water",
            "adjsfcnsw": "surface_net_downwelling_shortwave_flux",
            "adjsfcdsw": "surface_downwelling_shortwave_flux",
            "adjsfcdswc": "surface_downwelling_shortwave_flux_assuming_clear_sky",
            "adjnirbmu": "surface_upwelling_direct_near_infrared_shortwave_flux",
            "adjnirdfu": "surface_upwelling_diffuse_near_infrared_shortwave_flux",
            "adjvisbmu": "surface_upwelling_direct_ultraviolet_and_visible_shortwave_flux",
            "adjvisdfu": "surface_upwelling_diffuse_ultraviolet_and_visible_shortwave_flux",
            "adjnirbmd": "surface_downwelling_direct_near_infrared_shortwave_flux",
            "adjnirdfd": "surface_downwelling_diffuse_near_infrared_shortwave_flux",
            "adjvisbmd": "surface_downwelling_direct_ultraviolet_and_visible_shortwave_flux",
            "adjvisdfd": "surface_downwelling_diffuse_ultraviolet_and_visible_shortwave_flux",
        }
        for k, std in out.items():
            _put_f32(f, std, o[k])
        ten_t = o["ten_t"].astype(cp.float32, copy=False)
        f["tendency_of_air_temperature"][...] = ten_t
        dtdt = _bind.need(f, "process_split_cumulative_tendency_of_air_temperature", s)
        self._kmod.get_function("gfs_add_inplace_f32")(
            ((dtdt.size + 255) // 256,), (256,), (np.int64(dtdt.size), dtdt, ten_t))

    def radiation(self):
        if self._rad is None:
            from woof.core.gfs_radiation import GfsRadiation
            from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
            rad_dir = ensure_radiation_data_dir(self.radiation_data)
            from woof.core import gfs_radiation_fast as _grf
            _RadCls = _grf.GfsRadiationFast if _grf.fast_float_enabled() else GfsRadiation
            self._rad = _RadCls(self.nlev, precision="single", data_dir=rad_dir)
        return self._rad

    def nsst(self, state, ctx) -> None:
        from woof.ocean import nsst as _nsst
        f = state.fields
        s = "sfc_nst"
        if self._nsst is None:
            self._nsst = GfsNsstF32(self.ncol, fast_fwd=self._fast_fwd)
            names = {}
            for sch in ("sfc_nst_post", "sfc_nst", "sfc_nst_pre"):
                names.update(_bind.local_to_standard(sch))
            self._nsst_names = names
        names = self._nsst_names
        inputs = {n: _bind.need(f, names[n], s) for n in _nsst.INPUTS}
        state_ = {n: _bind.need(f, names[n], s) for n in _nsst.STATE}
        lake = _bind.get(f, names.get("use_lake_model", "flag_for_using_lake_model"))
        if self._fast_fwd:
            self._nsst.run_pass_fast(
                inputs, state_,
                _bind.need(f, "flag_nonzero_wet_surface_fraction", s),
                _bind.need(f, "flag_for_iteration", s),
                _bind.need(f, "flag_for_guess_run", s),
                lake,
                timestep=float(_bind.scalar(f, names["timestep"])),
                kdt=int(_bind.scalar(f, "index_of_timestep")),
                solhr=float(_bind.scalar(f, "forecast_utc_hour")),
                d_params=self._graph_d_params,
            )
            return
        self._nsst.run_pass(
            inputs, state_,
            _bind.need(f, "flag_nonzero_wet_surface_fraction", s),
            _bind.need(f, "flag_for_iteration", s),
            _bind.need(f, "flag_for_guess_run", s),
            lake,
            timestep=float(_bind.scalar(f, names["timestep"])),
            kdt=int(_bind.scalar(f, "index_of_timestep")),
            solhr=float(_bind.scalar(f, "forecast_utc_hour")),
        )

    def noahmpdrv(self, state, ctx) -> None:
        f = state.fields
        if self._noahmp is None:
            if self._fast_fwd:
                from woof.core.gfs_v17_fast_kernels import NoahmpGfsCompactF32
                self._noahmp = NoahmpGfsCompactF32(self.ncol)
            else:
                self._noahmp = NoahmpGfsF32(self.ncol)
            self._noahmp_names = _bind.local_to_standard("noahmpdrv")
            self._noahmp_intents = {a["local_name"].lower(): a["intent"] for a in _bind.scheme_args("noahmpdrv")}
        if self._fast_fwd:
            self._noahmp.run_pass(f, self._noahmp_names, self._noahmp_intents, _bind.get, _bind.scalar,
                                  d_params=self._graph_d_params)
        else:
            self._noahmp.run_pass(f, self._noahmp_names, self._noahmp_intents, _bind.get, _bind.scalar)

    def sfc_land(self, state, ctx) -> None:
        if bool(_bind.scalar(state.fields, "flag_for_one_way_land_coupling_to_atmosphere", False)):
            raise NotImplementedError("sfc_land: cpllnd2atm is not GFS v17's setting")

    def sfc_sice(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        if self._fast_fwd:
            if self._fast_sice is None:
                from woof.core.gfs_v17_fast_kernels import SiceCompactF32
                self._fast_sice = SiceCompactF32(f)
            self._fast_sice.run_pass(f)
            return
        from woof.core import gfs_sice_ocean as so
        s = "sfc_sice"
        names = _bind.local_to_standard(s)
        arrays = {}
        for nm in so.SICE_IN + so.SICE_FLAGS + so.SICE_INOUT:
            if nm in ("tiice1", "tiice2"):
                t = _bind.need(f, names["tiice"], s)
                arrays[nm] = t[0] if nm == "tiice1" else t[1]
                continue
            a = _bind.need(f, names[nm.lower()], s)
            if nm in so.SICE_FLAGS:
                arrays[nm] = a
            else:
                arrays[nm] = a if (a.dtype == cp.float32 and a.flags.c_contiguous) else cp.ascontiguousarray(a, dtype=cp.float32)
        so.sfc_sice(arrays, delt=float(_bind.scalar(f, names["delt"])),
                    thsfc_loc=bool(_bind.scalar(f, names["thsfc_loc"])))

    # -- PBL (aliased tracers + chunked low-VRAM satmedmf) ------------------------------------------
    def pbl_generic_pre(self, state, ctx) -> None:
        f = state.fields
        nv, nt = int(_bind.scalar(f, "number_of_vertical_diffusion_tracers")), int(_bind.scalar(f, "number_of_tracers"))
        if nv != nt:
            raise NotImplementedError("GFS_PBL_generic_pre: nvdiff /= ntrac is not GFS v17 TEMPO's layout")
        if f["vertically_diffused_tracer_concentration"].data.ptr != f["tracer_concentration"].data.ptr:
            f["vertically_diffused_tracer_concentration"][...] = f["tracer_concentration"]
        f["vertically_diffused_tracer_index_of_ozone"] = int(
            _bind.scalar(f, "index_of_ozone_mixing_ratio_in_tracer_concentration_array"))

    def satmedmfvdifq(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "satmedmfvdifq"
        ntke = int(_bind.scalar(f, "index_of_turbulent_kinetic_energy_in_tracer_concentration_array"))
        vd = _bind.need(f, "vertically_diffused_tracer_concentration", s)
        nt = vd.shape[0]
        if ntke != nt - 1:
            raise NotImplementedError(f"satmedmfvdifq: TKE at {ntke} of {nt} is not GFS v17 TEMPO's layout")
        dt_phys = float(_bind.scalar(f, "timestep_for_physics"))
        if self._fast_fwd:
            if self._fast_satmedmf is None:
                from woof.core.gfs_v17_fast_kernels import SatmedmfGfsF32
                self._fast_satmedmf = SatmedmfGfsF32(self.ncol, self.nlev, ntrac=nt, arena=self._arena())
            self._fast_satmedmf.run_pool(f, dt_phys, ntke)
            return
        from woof.core import satmedmf
        from woof.core.gfs_mp_post import interface_tke

        ch = 32768 if self.nlev > 64 else 65536
        ten_u = _bind.need(f, "tendency_of_x_wind", s)
        ten_v = _bind.need(f, "tendency_of_y_wind", s)
        ten_t = _bind.need(f, "tendency_of_air_temperature", s)
        ten_vd = _bind.need(f, "tendency_of_vertically_diffused_tracer_concentration", s)
        hpbl = _bind.need(f, "atmosphere_boundary_layer_thickness", s)
        kpbl = _bind.need(f, "vertical_index_at_top_of_atmosphere_boundary_layer", s)
        dkt = _bind.need(f, "atmosphere_heat_diffusivity", s)
        dku = _bind.need(f, "atmosphere_momentum_diffusivity", s)
        tk_pool = _bind.get(f, "vertical_turbulent_kinetic_energy_at_interface")
        sflux_stds = ("instantaneous_surface_x_momentum_flux", "instantaneous_surface_y_momentum_flux",
                      "instantaneous_surface_upward_sensible_heat_flux",
                      "instantaneous_surface_upward_latent_heat_flux")

        for c0 in range(0, self.ncol, ch):
            c1 = min(self.ncol, c0 + ch)
            sl = slice(c0, c1)
            q_ch = cp.ascontiguousarray(vd[:, :, sl], dtype=cp.float64)
            F = lambda a: cp.asfortranarray(a[:, sl].T, dtype=cp.float64)
            S = lambda a: cp.asarray(a[sl], dtype=cp.float64)
            sfc = satmedmf.gfs_surface_packed(
                psk=S(_bind.need(f, "surface_dimensionless_exner_function", s)),
                rbsoil=S(_bind.need(f, "bulk_richardson_number_at_lowest_model_level", s)),
                zorl=S(_bind.need(f, "surface_roughness_length", s)),
                tsea=S(_bind.need(f, "surface_skin_temperature", s)),
                heat=S(_bind.need(f, "kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation", s)),
                evap=S(_bind.need(f, "surface_upward_specific_humidity_flux", s)),
                stress=S(_bind.need(f, "surface_wind_stress", s)),
                spd1=S(_bind.need(f, "wind_speed_at_lowest_model_layer", s)),
                u10m=S(_bind.need(f, "x_wind_at_10m", s)),
                v10m=S(_bind.need(f, "y_wind_at_10m", s)),
                fm=S(_bind.need(f, "Monin_Obukhov_similarity_function_for_momentum", s)),
                fh=S(_bind.need(f, "Monin_Obukhov_similarity_function_for_heat", s)),
                xmu=S(_bind.need(f, "zenith_angle_temporal_adjustment_factor_for_shortwave_fluxes", s)),
                garea=S(_bind.need(f, "cell_area", s)),
                zvfun=S(_bind.need(f, "function_of_surface_roughness_length_and_green_vegetation_fraction", s)),
                sigmaf=S(_bind.need(f, "bounded_vegetation_area_fraction", s)),
            )
            inputs = dict(
                u=F(_bind.need(f, "x_wind", s)), v=F(_bind.need(f, "y_wind", s)),
                t=F(_bind.need(f, "air_temperature", s)), q=q_ch.T,
                swh=F(_bind.need(f, "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", s)),
                hlw=F(_bind.need(f, "tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", s)),
                prsi=F(_bind.need(f, "air_pressure_at_interface", s)),
                prsl=F(_bind.need(f, "air_pressure", s)),
                prslk=F(_bind.need(f, "dimensionless_exner_function", s)),
                phii=F(_bind.need(f, "geopotential_at_interface", s)),
                phil=F(_bind.need(f, "geopotential", s)),
                sfc=sfc,
            )
            tkeh = interface_tke(q_ch[ntke - 1])
            out = satmedmf.run_device(inputs, dt=dt_phys, strict=False, options="gfs_v17_tempo")
            ten_u[:, sl] = out["du"].T.astype(cp.float32)
            ten_v[:, sl] = out["dv"].T.astype(cp.float32)
            ten_t[:, sl] = out["tdt"].T.astype(cp.float32)
            ten_vd[:, :, sl] = out["rtg"].transpose(2, 1, 0).astype(cp.float32)
            hpbl[sl] = out["hpbl"].astype(cp.float32)
            kpbl[sl] = out["kpbl"].astype(cp.int32)
            dkt[:, sl] = out["dkt"].T.astype(cp.float32)
            dku[:, sl] = out["dku"].T.astype(cp.float32)
            if tk_pool is not None:
                tk_pool[: tkeh.shape[0], sl] = tkeh.astype(cp.float32)
            for j, std in enumerate(sflux_stds):
                f[std][sl] = out["sflux"][:, j].astype(cp.float32)
            del out, inputs, q_ch, sfc, tkeh
        # Workspace kept across non-rad steps (released before _radiation when nlev > 64)

    def pbl_generic_post(self, state, ctx) -> None:
        f = state.fields
        s = "GFS_PBL_generic_post"
        tq = _bind.need(f, "tendency_of_vertically_diffused_tracer_concentration", s)
        ten_q = _bind.need(f, "tendency_of_tracer_concentration", s)
        if ten_q.data.ptr != tq.data.ptr:
            ten_q[...] = tq
        if self._fast_fwd:
            plane = self.nlev * self.ncol
            do_diag = 1 if bool(_bind.scalar(f, "flag_for_diagnostics")) else 0
            dtf = np.float32(_bind.scalar(f, "timestep_for_dynamics"))
            # V2: skips acc_q (UGWP V2 consumes ten_q directly; acc_q remains 0.0f).
            self._inter_mod().get_function("gfs_pbl_post_fused_v2_f32")(
                ((plane + 255) // 256,), (256,),
                (np.int64(plane), np.int32(self.ncol), dtf, np.int32(do_diag),
                 _bind.need(f, "process_split_cumulative_tendency_of_air_temperature", s),
                 _bind.need(f, "tendency_of_air_temperature", s),
                 f["tendency_of_air_temperature_due_to_PBL"],
                 _bind.need(f, "process_split_cumulative_tendency_of_x_wind", s),
                 _bind.need(f, "tendency_of_x_wind", s),
                 _bind.need(f, "process_split_cumulative_tendency_of_y_wind", s),
                 _bind.need(f, "tendency_of_y_wind", s),
                 tq[0], f["tendency_of_specific_humidity_concentration_due_to_PBL"],
                 _bind.need(f, "surface_upward_sensible_heat_flux_reduction_factor", s),
                 _bind.need(f, "instantaneous_surface_x_momentum_flux", s),
                 _bind.need(f, "instantaneous_surface_y_momentum_flux", s),
                 _bind.need(f, "instantaneous_surface_upward_sensible_heat_flux", s),
                 _bind.need(f, "instantaneous_surface_upward_latent_heat_flux", s),
                 f["cumulative_surface_x_momentum_flux_for_diag_multiplied_by_timestep"],
                 f["cumulative_surface_y_momentum_flux_for_diag_multiplied_by_timestep"],
                 f["instantaneous_surface_x_momentum_flux_for_diag"],
                 f["instantaneous_surface_y_momentum_flux_for_diag"],
                 f["instantaneous_surface_upward_sensible_heat_flux_for_diag"],
                 f["instantaneous_surface_upward_latent_heat_flux_for_diag"],
                 f["cumulative_surface_upward_sensible_heat_flux_for_diag_multiplied_by_timestep"],
                 f["cumulative_surface_upward_latent_heat_flux_for_diag_multiplied_by_timestep"]),
            )
            return
        add_fn = self._kmod.get_function("gfs_add_inplace_f32")
        for name, ten in (("air_temperature", "tendency_of_air_temperature"),
                          ("x_wind", "tendency_of_x_wind"),
                          ("y_wind", "tendency_of_y_wind")):
            acc = _bind.need(f, "process_split_cumulative_tendency_of_" + name, s)
            t_arr = _bind.need(f, ten, s)
            add_fn(((acc.size + 255) // 256,), (256,), (np.int64(acc.size), acc, t_arr))
        acc_q = _bind.need(f, "process_split_cumulative_tendency_of_tracers", s)
        add_fn(((acc_q.size + 255) // 256,), (256,), (np.int64(acc_q.size), acc_q, tq))
        if bool(_bind.scalar(f, "flag_for_diagnostics")):
            dtf = np.float32(_bind.scalar(f, "timestep_for_dynamics"))
            hffac = _bind.need(f, "surface_upward_sensible_heat_flux_reduction_factor", s)
            du = _bind.need(f, "instantaneous_surface_x_momentum_flux", s)
            dv = _bind.need(f, "instantaneous_surface_y_momentum_flux", s)
            dts = _bind.need(f, "instantaneous_surface_upward_sensible_heat_flux", s)
            dqs = _bind.need(f, "instantaneous_surface_upward_latent_heat_flux", s)
            f["cumulative_surface_x_momentum_flux_for_diag_multiplied_by_timestep"][...] += du * dtf
            f["cumulative_surface_y_momentum_flux_for_diag_multiplied_by_timestep"][...] += dv * dtf
            f["instantaneous_surface_x_momentum_flux_for_diag"][...] = du
            f["instantaneous_surface_y_momentum_flux_for_diag"][...] = dv
            ti = dts * hffac
            f["instantaneous_surface_upward_sensible_heat_flux_for_diag"][...] = ti
            f["instantaneous_surface_upward_latent_heat_flux_for_diag"][...] = dqs
            f["cumulative_surface_upward_sensible_heat_flux_for_diag_multiplied_by_timestep"][...] += ti * dtf
            f["cumulative_surface_upward_latent_heat_flux_for_diag_multiplied_by_timestep"][...] += dqs * dtf
        f["tendency_of_air_temperature_due_to_PBL"][...] = _bind.need(f, "tendency_of_air_temperature", s)
        f["tendency_of_specific_humidity_concentration_due_to_PBL"][...] = tq[0]

    # -- drag (pure FP32 zero-copy via untouched GfsV17Drag(precision="single")) --------------------
    def gwd_generic_pre(self, state, ctx) -> None:
        f = state.fields
        mnt = _bind.get(f, "statistical_measures_of_subgrid_orography_collection_array")
        if mnt is None:
            return
        if int(ctx.kdt) > 1:
            return
        _put_f32(f, "convexity_of_subgrid_orography", mnt[1])
        _put_f32(f, "asymmetry_of_subgrid_orography", mnt[2:6])
        _put_f32(f, "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height", mnt[6:10])
        _put_f32(f, "angle_from_east_of_maximum_subgrid_orographic_variations", mnt[10])
        _put_f32(f, "anisotropy_of_subgrid_orography", mnt[11])
        _put_f32(f, "slope_of_subgrid_orography", mnt[12])
        _put_f32(f, "maximum_subgrid_orography", mnt[13])
        _put_f32(f, "standard_deviation_of_subgrid_orography_small_scale", mnt[14])
        _put_f32(f, "convexity_of_subgrid_orography_small_scale", mnt[15])
        _put_f32(f, "asymmetry_of_subgrid_orography_small_scale", mnt[16:20])
        _put_f32(f, "fraction_of_grid_box_with_subgrid_orography_higher_than_critical_height_small_scale", mnt[20:24])

    def ugwpv1_gsldrag(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        if self._fast_fwd:
            if "specific_humidity" not in f:
                f["specific_humidity"] = _bind.get(f, "specific_humidity")
            if self._fast_ugwp is None:
                from woof.core.gfs_v17_fast_kernels import UgwpGfsF32
                self._fast_ugwp = UgwpGfsF32(f, self.ncol, self.nlev, drag_overrides=self.drag_overrides,
                                             arena=self._arena())
            dtp = float(_bind.scalar(f, "timestep_for_physics"))
            dtf = float(_bind.scalar(f, "timestep_for_dynamics"))
            do_diag = bool(_bind.scalar(f, "flag_for_diagnostics"))
            self._fast_ugwp.run_pool_and_post(f, dtp, dtf, do_diag)
            return
        from woof.core import ugwpv1_gsldrag as U
        if self.drag is None:
            s = "ugwpv1_gsldrag"
            ak = cp.asnumpy(_bind.need(f, "sigma_pressure_hybrid_coordinate_a_coefficient", s))
            bk = cp.asnumpy(_bind.need(f, "sigma_pressure_hybrid_coordinate_b_coefficient", s))
            settings0 = U.GfsV17DragSettings()
            pmb = ak[: self.nlev] + settings0.pref * bk[: self.nlev]
            zu = -7000.0 * np.log(pmb / settings0.pref)
            from woof.core import gfs_v17_whole_mesh     # the resolution row from the whole mesh's cells
            own_area = cp.asnumpy(_bind.need(f, "cell_area", s))
            area = gfs_v17_whole_mesh.cell_area(own_area)
            settings = U.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())), **self.drag_overrides)
            rows = U.column_rows(own_area, area, self.drag_overrides)   # a variable mesh: each cell's own row
            drag = U.GfsV17Drag(zu, settings, precision="single", rows=rows)
            mnt = _bind.get(f, "statistical_measures_of_subgrid_orography_collection_array")
            hprime = _bind.get(f, "standard_deviation_of_subgrid_orography")
            statics = {
                "var": hprime if hprime is not None else mnt[0],
                "oc1": mnt[1], "oa4": mnt[2:6], "ol4": mnt[6:10], "elvmax": mnt[13],
                "varss": mnt[14], "oc1ss": mnt[15], "oa4ss": mnt[16:20], "ol4ss": mnt[20:24],
            }
            geometry = {"dx": _bind.need(f, "characteristic_grid_lengthscale", s),
                        "xlat_d": _bind.need(f, "latitude_in_degree", s),
                        "sinlat": _bind.need(f, "sine_of_latitude", s)}
            self.drag = U.GfsV17DragSlot(drag, statics, geometry)
        if "specific_humidity" not in f:
            f["specific_humidity"] = _bind.get(f, "specific_humidity")
        self.drag(state, ctx)
        tq = _bind.get(f, "tendency_of_tracer_concentration")
        if tq is not None:
            tq.fill(0)

    def ugwpv1_gsldrag_post(self, state, ctx) -> None:
        if self.drag is not None:
            self.drag.post(state, ctx)

    def gwd_generic_post(self, state, ctx) -> None:
        if self._fast_fwd:
            return
        f = state.fields
        s = "GFS_GWD_generic_post"
        dtp = np.float32(_bind.scalar(f, "timestep_for_physics"))
        fn = self._kmod.get_function("gfs_axpy_zero_f32")
        for name, ten in (("air_temperature", "tendency_of_air_temperature"),
                          ("x_wind", "tendency_of_x_wind"),
                          ("y_wind", "tendency_of_y_wind")):
            g = _bind.need(f, name, s)
            acc = _bind.need(f, "process_split_cumulative_tendency_of_" + name, s)
            t_arr = _bind.need(f, ten, s)
            fn(((g.size + 255) // 256,), (256,), (np.int64(g.size), dtp, g, acc, t_arr))
        g_q = _bind.need(f, "tracer_concentration", s)
        acc_q = _bind.need(f, "process_split_cumulative_tendency_of_tracers", s)
        tq = _bind.need(f, "tendency_of_tracer_concentration", s)
        fn(((g_q.size + 255) // 256,), (256,), (np.int64(g_q.size), dtp, g_q, acc_q, tq))
        if bool(_bind.scalar(f, "flag_for_diagnostics")):
            dtf = np.float32(_bind.scalar(f, "timestep_for_dynamics"))
            f["time_integral_of_x_stress_due_to_gravity_wave_drag"][...] += (
                _bind.need(f, "instantaneous_x_stress_due_to_gravity_wave_drag", s) * dtf)
            f["time_integral_of_y_stress_due_to_gravity_wave_drag"][...] += (
                _bind.need(f, "instantaneous_y_stress_due_to_gravity_wave_drag", s) * dtf)

    # -- photochemistry (pure FP32 via untouched gfs_photochem_f32!) --------------------------------
    def photochemistry(self, state, ctx) -> None:
        import cupy as cp
        from woof.core import gfs_photochem as G
        f = state.fields
        s = "GFS_photochemistry"
        oz_on = bool(_bind.scalar(f, "flag_for_nrl_2015_ozone_scheme"))
        h2o_on = bool(_bind.scalar(f, "flag_for_stratospheric_water_vapor_physics"))
        if self._fast_fwd:
            if not (oz_on or h2o_on):
                return
            if self._photo is None or (h2o_on and self._photo.h2of is None):
                start = _start_time_from_iso(f["date_and_time_at_model_initialization_in_iso_order"])
                self._photo = G.GfsPhotochemistry(latitude_deg=_bind.need(f, "latitude_in_degree", s), start_time=start,
                                                  ozone=oz_on, h2o=h2o_on, precision="single")
                self._fast_photo = None
            if self._fast_photo is None:
                from woof.core.gfs_v17_fast_kernels import PhotochemF32
                self._fast_photo = PhotochemF32(self._photo, self.ncol, self.nlev)
            elapsed = float(_bind.scalar(f, "forecast_time")) * 3600.0
            (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = self._photo.clock(elapsed)
            dtp = float(_bind.scalar(f, "timestep_for_physics"))
            self._fast_photo.run_and_apply(
                f, oz_on=oz_on, h2o_on=h2o_on, dtp=dtp,
                n1=n1, n2=n2, tx1=tx1, tx2=tx2, m1=m1, m2=m2, hx1=hx1, hx2=hx2,
                d_params=self._graph_d_params,
            )
            return
        q = _bind.need(f, "tracer_concentration", s)
        tq = _bind.need(f, "tendency_of_tracer_concentration", s)
        tq.fill(0)
        for name in ("tendency_of_air_temperature", "tendency_of_x_wind", "tendency_of_y_wind"):
            f[name].fill(0)
        if not (oz_on or h2o_on):
            return
        if self._photo is None or (h2o_on and self._photo.h2of is None):
            start = _start_time_from_iso(f["date_and_time_at_model_initialization_in_iso_order"])
            self._photo = G.GfsPhotochemistry(latitude_deg=_bind.need(f, "latitude_in_degree", s), start_time=start,
                                              ozone=oz_on, h2o=h2o_on, precision="single")
        pc = self._photo
        elapsed = float(_bind.scalar(f, "forecast_time")) * 3600.0
        (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = pc.clock(elapsed)
        ntoz = int(_bind.scalar(f, "index_of_ozone_mixing_ratio_in_tracer_concentration_array")) - 1
        ntqv = int(_bind.scalar(f, "index_of_specific_humidity_in_tracer_concentration_array")) - 1
        prsl = _bind.need(f, "air_pressure", s)
        dp = _bind.need(f, "air_pressure_difference_between_midlayers", s)
        t = _bind.need(f, "air_temperature", s)
        oz = q[ntoz]
        qv = q[ntqv]
        ten_oz = tq[ntoz]
        ten_qv = tq[ntqv]
        d = pc._dev
        h = pc.h2of
        null = np.uint64(0)
        dtp = float(_bind.scalar(f, "timestep_for_physics"))
        threads = 128
        photo_fn = pc._kernel("gfs_photochem_f32")
        photo_fn(
            ((self.ncol + threads - 1) // threads,), (threads,),
            (np.int32(self.ncol), np.int32(self.nlev), np.float32(dtp), np.float32(1.0 / G.CON_G),
             np.float32(G.H2O_PMAXL), np.float32(G.H2O_PRSMAX), d["lat"], prsl, dp, t, oz, qv, ten_oz, ten_qv,
             np.int32(1 if oz_on else 0), d["oz_lat"], d["oz_plog"], d["oz_data"], np.int32(pc.oz.nlat),
             np.int32(pc.oz.nlev), np.int32(pc.oz.ncf), np.int32(n1), np.int32(n2), np.float32(tx1), np.float32(tx2),
             np.int32(1 if h is not None else 0), d.get("h_lat", null), d.get("h_plog", null), d.get("h_data", null),
             np.int32(h.nlat if h else 0), np.int32(h.nlev if h else 0), np.int32(h.ncf if h else 0),
             np.int32(m1), np.int32(m2), np.float32(hx1), np.float32(hx2), null, null, null, null, null, null))

    def photochemistry_post(self, state, ctx) -> None:
        if self._fast_fwd:
            # Already fused into PhotochemF32.run_and_apply (bitwise identical ozi + dt * rate).
            return
        f = state.fields
        s = "GFS_photochemistry_post"
        dtp = np.float32(_bind.scalar(f, "timestep_for_physics"))
        g_q = _bind.need(f, "tracer_concentration", s)
        t_q = _bind.need(f, "tendency_of_tracer_concentration", s)
        self._kmod.get_function("gfs_axpy_inplace_f32")(
            ((g_q.size + 255) // 256,), (256,), (np.int64(g_q.size), dtp, g_q, t_q))

    # -- phys_ts (fused FP32 geopotential, interstitials, chunked FP32 SAMF) ------------------------
    def get_phi_fv3(self, state, ctx) -> None:
        f = state.fields
        s = "get_phi_fv3"
        fv = float(_bind.scalar(f, "ratio_of_vapor_to_dry_air_gas_constants_minus_one"))
        t = _bind.need(f, "air_temperature", s)
        q = _bind.need(f, "specific_humidity", s)
        dgz = _bind.need(f, "geopotential_difference_between_midlayers_divided_by_midlayer_virtual_temperature", s)
        phii = _bind.need(f, "geopotential_at_interface", s)
        phil = _bind.need(f, "geopotential", s)
        self._kmod.get_function("gfs_get_phi_fv3_f32")(
            ((self.ncol + 127) // 128,), (128,),
            (np.int32(self.ncol), np.int32(self.nlev), np.float32(fv), t, q, dgz, phii, phil))

    def suite_interstitial_3(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "GFS_suite_interstitial_3"
        gq0 = _bind.need(f, "tracer_concentration", s)
        clw = _bind.need(f, "convective_transportable_tracers", s)
        ntrac = int(_bind.scalar(f, "number_of_tracers"))
        ntcw = int(_bind.scalar(f, "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array"))
        ntiw = int(_bind.scalar(f, "index_of_cloud_ice_mixing_ratio_in_tracer_concentration_array"))
        if self._fast_fwd and ntcw > 0:
            if self._fast_i3_trmap is None:
                do_tr = (bool(_bind.scalar(f, "flag_for_Chikira_Sugiyama_deep_convection", False))
                         or bool(_bind.scalar(f, "flag_for_scale_aware_TKE_moist_EDMF_PBL", False))
                         or bool(_bind.scalar(f, "flag_for_convective_transport_of_tracers", False)))
                tr_list = []
                if do_tr:
                    flag = cp.asnumpy(_bind.need(f, "flag_convective_tracer_transport_interstitial", s)).astype(bool)
                    for n in range(2, ntrac + 1):
                        if flag[n - 1]:
                            tr_list.append(n)
                self._fast_i3_trmap = cp.asarray(np.array(tr_list or [1], dtype=np.int32))
                self._fast_i3_ntrans = len(tr_list)
            rb, rp, rt, rm = (float(_bind.scalar(f, n)) for n in (
                "critical_relative_humidity_at_surface",
                "critical_relative_humidity_at_PBL_top",
                "critical_relative_humidity_at_toa",
                "max_critical_relative_humidity",
            ))
            self._inter_mod().get_function("gfs_interstitial_3_fused_f32")(
                ((self.ncol + 127) // 128,), (128,),
                (np.int32(self.ncol), np.int32(self.nlev), np.int32(ntcw - 1), np.int32(ntiw - 1),
                 np.int32(self._fast_i3_ntrans), self._fast_i3_trmap,
                 np.float32(rb), np.float32(rp), np.float32(rt), np.float32(rm),
                 gq0, _bind.need(f, "air_temperature", s),
                 _bind.need(f, "vertical_index_at_top_of_atmosphere_boundary_layer", s),
                 _bind.need(f, "dimensionless_exner_function", s),
                 _bind.need(f, "grid_size_related_coefficient_used_in_scale_sensitive_schemes", s),
                 _bind.need(f, "grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement", s),
                 clw, _bind.need(f, "critical_relative_humidity", s),
                 f["air_temperature_save_from_convective_parameterization"],
                 f["ice_water_mixing_ratio_save"]),
            )
            return
        flag = cp.asnumpy(_bind.need(f, "flag_convective_tracer_transport_interstitial", s)).astype(bool)
        if (bool(_bind.scalar(f, "flag_for_Chikira_Sugiyama_deep_convection", False))
                or bool(_bind.scalar(f, "flag_for_scale_aware_TKE_moist_EDMF_PBL", False))
                or bool(_bind.scalar(f, "flag_for_convective_transport_of_tracers", False))):
            tracers = 2
            for n in range(2, ntrac + 1):
                if flag[n - 1]:
                    tracers += 1
                    clw[tracers - 1] = gq0[n - 1]
        if ntcw > 0:
            kpbl = _bind.need(f, "vertical_index_at_top_of_atmosphere_boundary_layer", s)
            prslk = _bind.need(f, "dimensionless_exner_function", s)
            rb, rp, rt, rm = (float(_bind.scalar(f, n)) for n in (
                "critical_relative_humidity_at_surface",
                "critical_relative_humidity_at_PBL_top",
                "critical_relative_humidity_at_toa",
                "max_critical_relative_humidity",
            ))
            w1 = _bind.need(f, "grid_size_related_coefficient_used_in_scale_sensitive_schemes", s)
            w2 = _bind.need(f, "grid_size_related_coefficient_used_in_scale_sensitive_schemes_complement", s)
            rhc = _bind.need(f, "critical_relative_humidity", s)
            self._kmod.get_function("gfs_interstitial_3_rhc_f32")(
                ((self.ncol + 127) // 128,), (128,),
                (np.int32(self.ncol), np.int32(self.nlev), np.float32(rb), np.float32(rp),
                 np.float32(rt), np.float32(rm), kpbl, prslk, w1, w2, rhc))
        clw[0] = gq0[ntiw - 1]
        clw[1] = gq0[ntcw - 1]
        f["air_temperature_save_from_convective_parameterization"][...] = _bind.need(f, "air_temperature", s)
        f["ice_water_mixing_ratio_save"][...] = clw[0]

    def suite_interstitial_4(self, state, ctx) -> None:
        f = state.fields
        s = "GFS_suite_interstitial_4"
        ntiw = int(_bind.scalar(f, "index_of_cloud_ice_mixing_ratio_in_tracer_concentration_array"))
        ntinc = int(_bind.scalar(f, "index_of_mass_number_concentration_of_cloud_ice_in_tracer_concentration_array"))
        if ntinc <= 0:
            return
        gq0 = _bind.need(f, "tracer_concentration", s)
        sh = _bind.need(f, "physics_timestep_initial_specific_humidity", s)
        prsl = _bind.need(f, "air_pressure", s)
        tcp = _bind.need(f, "air_temperature_save_from_convective_parameterization", s)
        sqi = _bind.need(f, "ice_water_mixing_ratio_save", s)
        eps = float(_bind.scalar(f, "ratio_of_dry_air_to_water_vapor_gas_constants"))
        rd = float(_bind.scalar(f, "gas_constant_of_dry_air"))
        conv_dry = 1 if bool(_bind.scalar(f, "flag_for_converting_hydrometeors_from_moist_to_dry_air")) else 0
        plane = self.nlev * self.ncol
        self._kmod.get_function("gfs_interstitial_4_f32")(
            ((plane + 255) // 256,), (256,),
            (np.int64(plane), np.int32(conv_dry), np.float32(eps), np.float32(rd),
             gq0[ntiw - 1], sqi, sh, prsl, tcp, gq0[ntinc - 1]))

    def _ensure_samf(self):
        if self._samf is None:
            import cupy as cp
            from woof.core import samf_ccpp
            cp.get_default_memory_pool().free_all_blocks()
            ch = self._samf_chunk
            self._samf = samf_ccpp.SamfGfsV17(
                self.nlev, ch, numerics="fast", precision="single", tile=min(16384, ch))
        return self._samf

    def samf_chain(self, state, ctx) -> None:
        import cupy as cp
        from woof.core import samf_ccpp
        f = state.fields
        if self._fast_fwd:
            if self._fast_samf is None:
                from woof.core.gfs_v17_fast_kernels import SamfGfsF32
                self._fast_samf = SamfGfsF32(self.nlev, self.ncol, arena=self._arena())
            for key, std in samf_ccpp.STANDARD_NAMES.items():
                if std not in f and _bind.get(f, std) is not None:
                    f[std] = _bind.get(f, std)
            dt_phys = float(_bind.scalar(f, "timestep_for_physics"))
            first_ts = bool(_bind.scalar(f, "flag_for_first_timestep", False))
            restart = bool(_bind.scalar(f, "flag_for_restart", False))
            self._fast_samf.run_pool(f, delt=dt_phys, first_time_step=first_ts, restart=restart)
            return
        samf = self._ensure_samf()
        ch = self._samf_chunk
        nn = samf.tr.nn
        for key, std in samf_ccpp.STANDARD_NAMES.items():
            if std not in f and _bind.get(f, std) is not None:
                f[std] = _bind.get(f, std)
        dt_phys = float(_bind.scalar(f, "timestep_for_physics"))
        first_ts = bool(_bind.scalar(f, "flag_for_first_timestep", False))
        restart = bool(_bind.scalar(f, "flag_for_restart", False))
        opt_zero_2d = (
            "instantaneous_tendency_of_specific_humidity_due_to_microphysics",
            "specific_humidity_on_previous_timestep",
        )
        b = samf.buf
        for c0 in range(0, self.ncol, ch):
            c1 = min(self.ncol, c0 + ch)
            nc = c1 - c0
            sl = slice(c0, c1)
            st = {}
            for key, std in samf_ccpp.STANDARD_NAMES.items():
                want = cp.int32 if key in samf_ccpp._INT_KEYS else cp.float64
                a = f.get(std)
                if a is None:
                    if std in opt_zero_2d:
                        st[key] = cp.zeros((self.nlev, ch), dtype=want)
                    continue
                if key == "clw" and a.shape[0] < nn:
                    buf = cp.zeros((nn, self.nlev, ch), dtype=want)
                    buf[: a.shape[0], :, :nc] = a[:, :, sl]
                    if nc < ch:
                        buf[: a.shape[0], :, nc:] = buf[: a.shape[0], :, 0:1]
                    st[key] = buf
                elif a.ndim == 1:
                    if nc == ch:
                        st[key] = cp.ascontiguousarray(a[sl], dtype=want)
                    else:
                        buf = cp.zeros(ch, dtype=want)
                        buf[:nc] = a[sl]
                        buf[nc:] = buf[0]
                        st[key] = buf
                elif a.ndim == 2:
                    if nc == ch:
                        st[key] = cp.ascontiguousarray(a[:, sl], dtype=want)
                    else:
                        buf = cp.zeros((a.shape[0], ch), dtype=want)
                        buf[:, :nc] = a[:, sl]
                        buf[:, nc:] = buf[:, 0:1]
                        st[key] = buf
                elif a.ndim == 3:
                    if nc == ch:
                        st[key] = cp.ascontiguousarray(a[:, :, sl], dtype=want)
                    else:
                        buf = cp.zeros((a.shape[0], a.shape[1], ch), dtype=want)
                        buf[:, :, :nc] = a[:, :, sl]
                        buf[:, :, nc:] = buf[:, :, 0:1]
                        st[key] = buf
            out = samf.chain(st, delt=dt_phys, first_time_step=first_ts, restart=restart)
            for key in samf_ccpp._OUT_KEYS:
                std = samf_ccpp.STANDARD_NAMES[key]
                a = f.get(std)
                if a is None or key not in st:
                    continue
                v = st[key]
                if a.ndim == 1:
                    a[sl] = v[:nc].astype(a.dtype)
                elif a.ndim == 2:
                    a[:, sl] = v[:, :nc].astype(a.dtype)
                elif a.ndim == 3:
                    a[:, :, sl] = v[: a.shape[0], :, :nc].astype(a.dtype)
            # Exact GFS v17 post-chain pool writebacks
            def _wb(std, arr):
                dst = _bind.get(f, std)
                if dst is None:
                    return
                if dst.ndim == 1:
                    dst[sl] = arr[:nc].astype(dst.dtype)
                elif dst.ndim == 2:
                    dst[:, sl] = arr[:, :nc].astype(dst.dtype)
                elif dst.ndim == 3:
                    dst[:, :, sl] = arr[: dst.shape[0], :, :nc].astype(dst.dtype)
            _wb("vertical_index_at_cloud_base", out["shallow"]["kbot"])
            _wb("vertical_index_at_cloud_top", out["shallow"]["ktop"])
            for k_b, std in (("cnvc", "convective_cloud_cover"), ("cnvw", "convective_cloud_water_mixing_ratio"),
                             ("ten_t", "tendency_of_air_temperature"), ("ten_u", "tendency_of_x_wind"),
                             ("ten_v", "tendency_of_y_wind"), ("ten_q", "tendency_of_tracer_concentration"),
                             ("dqtr", "tendency_of_convective_transportable_tracers")):
                _wb(std, b[k_b])
            _wb("instantaneous_atmosphere_updraft_convective_mass_flux", out["shallow"]["ud_mf"])
            _wb("instantaneous_atmosphere_detrainment_convective_mass_flux", out["shallow"]["dt_mf"])
            _wb("instantaneous_atmosphere_downdraft_convective_mass_flux", out["deep"]["dd_mf"])
            _wb("cloud_work_function", out["deep"]["cldwrk"])
            _wb("lwe_thickness_of_deep_convective_precipitation_amount", out["deep"]["rn"])
            _wb("lwe_thickness_of_shallow_convective_precipitation_amount", out["shallow"]["rn"])
            del st, out

    def cnvc90(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        s = "cnvc90"
        if self._fast_fwd:
            if self._fast_samf is None:
                from woof.core.gfs_v17_fast_kernels import SamfGfsF32
                self._fast_samf = SamfGfsF32(self.nlev, self.ncol, arena=self._arena())
            n = _bind.local_to_standard(s)
            clstp = float(_bind.scalar(f, n["clstp"]))
            self._fast_samf.run_cnvc90(f, clstp, d_params=self._graph_d_params)
            return
        samf = self._ensure_samf()
        ch = self._samf_chunk
        n = _bind.local_to_standard(s)
        clstp = float(_bind.scalar(f, n["clstp"]))
        for c0 in range(0, self.ncol, ch):
            c1 = min(self.ncol, c0 + ch)
            nc = c1 - c0
            sl = slice(c0, c1)

            def take1(std, dt):
                a = _bind.need(f, std, s)
                if nc == ch:
                    return cp.ascontiguousarray(a[sl], dtype=dt)
                b = cp.zeros(ch, dtype=dt)
                b[:nc] = a[sl]
                b[nc:] = b[0]
                return b

            prsi_a = _bind.need(f, n["prsi"], s)
            if nc == ch:
                prsi_c = cp.ascontiguousarray(prsi_a[:, sl], dtype=cp.float64)
            else:
                prsi_c = cp.zeros((prsi_a.shape[0], ch), dtype=cp.float64)
                prsi_c[:, :nc] = prsi_a[:, sl]
                prsi_c[:, nc:] = prsi_c[:, 0:1]

            st = {
                "rn_deep": take1(n["rn"], cp.float64),
                "kbot_deep": take1(n["kbot"], cp.int32),
                "ktop_deep": take1(n["ktop"], cp.int32),
                "prsi": prsi_c,
            }
            for k in ("acv", "acvb", "acvt", "cv", "cvb", "cvt"):
                st[k] = take1(n[k], cp.float64)
            samf.cnvc90(st, clstp=clstp)
            for k in ("acv", "acvb", "acvt", "cv", "cvb", "cvt"):
                a = _bind.need(f, n[k], s)
                a[sl] = st[k][:nc].astype(a.dtype)


# ---------------------------------------------------------------------------------------------------
# FP32 Pool Host (drop-in fast-mode companion to untouched GfsV17Host)
# ---------------------------------------------------------------------------------------------------
class GfsV17HostF32:
    """Drop-in pure-FP32 pool companion for GfsV17Host (fast mode ONLY; refuses strict mode)."""

    def __init__(self, *, ncol, nlev, dt, start_time, latitude_deg, longitude_deg, cell_area_m2, terrain_height_m,
                 start_file, numerics="fast", radiation_data=None, cells=None, nmesh=None):
        if numerics == "strict":
            raise ValueError("GfsV17HostF32 is fast-mode only; strict mode must use GfsV17Host")
        require_proven_fwd_speed_shape(int(ncol), int(nlev), numerics_mode=numerics, nmesh=nmesh)
        import cupy as cp
        from woof.core import gfs_group
        self.cp = cp
        self.ncol, self.nlev, self.dt = int(ncol), int(nlev), float(dt)
        self.start_time = start_time
        self.numerics = numerics
        self.kdt = 0
        self._fast_fwd = fast_forward_enabled(numerics)
        self._kmod = _host_kmod(fast_fwd=self._fast_fwd)

        t = _host._template()
        self.f = f = {}
        for k, v in t["scalars"].items():
            f[k] = v
        for k, v in (
            ("vertical_layer_dimension", self.nlev),
            ("vertical_interface_dimension", self.nlev + 1),
            ("vertical_dimension_for_radiation", self.nlev),
            ("horizontal_dimension", self.ncol),
            ("horizontal_loop_extent", self.ncol),
            ("number_of_points_in_x_direction_for_this_MPI_rank", self.ncol),
            ("number_of_x_points_for_current_cubed_sphere_tile", self.ncol),
        ):
            if k in f:
                f[k] = v

        _ALIAS_DEFER = {
            "vertically_diffused_tracer_concentration",
            "tendency_of_vertically_diffused_tracer_concentration",
        }
        self._sfc_f32 = GfsSurfaceF32(self.ncol, fast_fwd=self._fast_fwd)
        std_to_flds: dict[str, set[str]] = {}
        for smap in _bind.surface_map().values():
            for fld, a in smap.items():
                std_to_flds.setdefault(a["standard_name"], set()).add(fld)
        slice_names = set(_bind._SLICES) | set(_bind._TRACER_SLICES)
        unique_sfc_alias = {
            std: next(iter(flds))
            for std, flds in std_to_flds.items()
            if len(flds) == 1 and std not in slice_names
        }

        dims = dict(t["dims"])
        dims.update(col=self.ncol, lev=self.nlev, levi=self.nlev + 1)
        aliased_stds: set[str] = set()
        for k, (dnames, dtype) in t["arrays"].items():
            if k in _host._SKIP or k in _ALIAS_DEFER:
                continue
            shape = tuple(dims[d] for d in dnames)
            is_int = dtype.startswith("int")
            if "col" not in dnames:
                small = t.get("small", {}).get(k)
                dt_small = np.int32 if is_int else np.float32
                if small is not None:
                    arr = np.asarray(small, dtype=dt_small)
                    f[k] = cp.asarray(arr) if arr.shape == shape else cp.zeros(shape, dtype=dt_small)
                else:
                    f[k] = cp.zeros(shape, dtype=dt_small)
            elif (not is_int) and dnames == ["col"] and k in unique_sfc_alias:
                f[k] = self._sfc_f32.view(unique_sfc_alias[k])
                aliased_stds.add(k)
            else:
                f[k] = cp.zeros(shape, dtype=cp.int32 if is_int else cp.float32)

        for name in list(_bind._SLICES) + list(_bind._TRACER_SLICES):
            if name in f and name not in ("surface_air_pressure", "surface_dimensionless_exner_function"):
                del f[name]
        f["vertically_diffused_tracer_concentration"] = f["tracer_concentration"]
        f["tendency_of_vertically_diffused_tracer_concentration"] = f["tendency_of_tracer_concentration"]
        self._aliased_stds = aliased_stds

        lat = np.radians(np.asarray(latitude_deg, np.float64).reshape(-1))
        lon = np.mod(np.radians(np.asarray(longitude_deg, np.float64).reshape(-1)), 2.0 * math.pi)
        area = np.asarray(cell_area_m2, np.float64).reshape(-1)
        self._lat_rad_host = lat
        self._lon_rad_host = lon

        def put_f32(k, v):
            arr = cp.asarray(np.ascontiguousarray(v, dtype=np.float32))
            if k in f and hasattr(f[k], "shape"):
                f[k][...] = arr
            else:
                f[k] = arr

        put_f32("latitude", lat)
        put_f32("longitude", lon)
        put_f32("latitude_in_degree", np.degrees(lat))
        put_f32("longitude_in_degree", np.degrees(lon))
        put_f32("sine_of_latitude", np.sin(lat))
        put_f32("cosine_of_latitude", np.cos(lat))
        put_f32("cell_area", area)
        put_f32("characteristic_grid_lengthscale", np.sqrt(area))
        put_f32("height_above_mean_sea_level", np.asarray(terrain_height_m, np.float64).reshape(-1))

        if cells is None:
            cells = _host.registered_start_cells()
        if nmesh is None:
            nmesh = _host.registered_start_nmesh()
        self.cells = np.arange(self.ncol, dtype=np.int64) if cells is None else np.asarray(cells, dtype=np.int64).reshape(-1)
        if self.cells.size != self.ncol:
            raise ValueError(f"GfsV17HostF32 cells length {self.cells.size} != ncol {self.ncol}")
        self.nmesh = self.ncol if nmesh is None else int(nmesh)
        self._load_start(start_file)
        for name in ("timestep_for_physics", "timestep_for_dynamics"):
            f[name] = self.dt
        for name in ("number_of_timesteps_between_shortwave_radiation_calls",
                     "number_of_timesteps_between_longwave_radiation_calls"):
            f[name] = max(int(round(float(f["period_of_shortwave_radiation_calls"]) / self.dt)), 1)

        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        resolved_rad = ensure_radiation_data_dir(radiation_data, year=getattr(start_time, "year", None))
        self._fast_mp_post = None
        self._clw_backing = None
        self._dqtr_backing = None
        self._date_us_dev = None
        self._last_date_us: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
        self._extra_reset_gpu = None
        self._extra_reset_residual: list[tuple[str, float]] = []
        self._mask_generation = 0
        self._graph_runner = None
        self._graph_warmed = False
        if self._fast_fwd:
            from woof.core import samf_ccpp as _samf_ccpp
            from woof.core.gfs_v17_fast_graph import GfsPhaseOneGraphRunner, cuda_graph_enabled
            nn_samf = _samf_ccpp.GFSV17_TEMPO.nn
            for key_c, attr_c in (("convective_transportable_tracers", "_clw_backing"),
                                  ("tendency_of_convective_transportable_tracers", "_dqtr_backing")):
                cur_c = f.get(key_c)
                if cur_c is not None and cur_c.ndim == 3 and cur_c.shape[0] < nn_samf:
                    backing = cp.zeros((nn_samf, self.nlev, self.ncol), dtype=cp.float32)
                    backing[: cur_c.shape[0]] = cur_c
                    setattr(self, attr_c, backing)
                    f[key_c] = backing[: cur_c.shape[0]]
            for name in ("x_wind", "y_wind", "air_temperature"):
                key_acc = "process_split_cumulative_tendency_of_" + name
                if key_acc not in f:
                    f[key_acc] = cp.zeros((self.nlev, self.ncol), dtype=cp.float32)
            self._date_us_dev = cp.zeros(8, dtype=cp.int32)
            f["date_and_time_of_forecast_in_united_states_order"] = self._date_us_dev
            if cuda_graph_enabled(self._fast_fwd, numerics):
                self._graph_runner = GfsPhaseOneGraphRunner()
        self.binder = GfsV17BindingsF32(
            self.ncol, self.nlev, sfc_f32=self._sfc_f32, aliased_stds=aliased_stds,
            radiation_data=resolved_rad, fast_forward=self._fast_fwd,
        )
        self.group = gfs_group.GfsGroup(self.binder.bindings())
        self.state = None
        self._rad = None
        self._rad_inputs = None
        self.radiation_data = resolved_rad
        self._out_bufs = {
            k: cp.empty((self.nlev, self.ncol), dtype=cp.float32)
            for k in ("dtheta", "du", "dv", "dqv", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr", "dtke_edmf", "do3mr")
        }
        snames = {}
        for m in _bind.surface_map().values():
            for fld, a in m.items():
                snames.setdefault(fld, a["standard_name"])
        self._extra_resets = []
        for lst, val in ((_gs._RESET_HUGE, _gs.HUGE), (_gs._RESET_ZERO, 0.0), (_gs._RESET_ONE, 1.0)):
            for fld in lst:
                std = snames.get(fld)
                if std in f and std not in aliased_stds and hasattr(f[std], "shape"):
                    self._extra_resets.append((std, val))
        if self._fast_fwd and self._extra_resets:
            self._rebuild_extra_reset_gpu()
        self.ocean = _host._ocean_attach(self)

    def _rebuild_extra_reset_gpu(self) -> None:
        cp = self.cp
        f = self.f
        ptrs, vals, kinds = [], [], []
        residual: list[tuple[str, float]] = []
        for std, val in self._extra_resets:
            arr = f[std]
            if arr.ndim == 1 and arr.size == self.ncol and arr.flags.c_contiguous and arr.dtype in (cp.float32, cp.int32):
                ptrs.append(int(arr.data.ptr))
                vals.append(float(val))
                kinds.append(0 if arr.dtype == cp.float32 else 1)
            else:
                residual.append((std, val))
        self._extra_reset_residual = residual
        if ptrs:
            self._extra_reset_gpu = (
                cp.asarray(np.asarray(ptrs, dtype=np.uint64)),
                cp.asarray(np.asarray(vals, dtype=np.float32)),
                cp.asarray(np.asarray(kinds, dtype=np.int32)),
                len(ptrs),
            )
        else:
            self._extra_reset_gpu = None

    def _invalidate_graph(self, reason: str) -> None:
        if self._graph_runner is not None:
            self._graph_runner.synchronize_pending()
            self._graph_runner.invalidate(reason)

    def invalidate_masks(self, reason: str = "mask_update") -> None:
        """Version land/ice mask membership, invalidate graphs, and run one eager warmup step to rebind
        Noah-MP ``dry`` and SICE active masks AFTER ``suite_interstitial_1`` and ``composites_pre``."""
        self._mask_generation += 1
        self._graph_warmed = False
        self._invalidate_graph(reason)
        if self._fast_fwd and getattr(self, "binder", None) is not None:
            self.binder.invalidate_masks(self.f)

    def _load_start(self, path):
        import cupy as cp
        from netCDF4 import Dataset
        from woof.io.netcdf_serialization import netcdf4_session
        f = self.f
        with netcdf4_session(), Dataset(path) as d:
            d.set_auto_mask(False)
            idx = self.cells
            _full = (idx.size == self.nmesh and np.array_equal(idx, np.arange(self.ncol, dtype=np.int64)))

            def col(name):
                arr = np.asarray(d.variables[name][...], np.float64).reshape(-1)
                return arr[: self.ncol] if _full else arr[idx]

            for name, (std, scale) in _host._COMPANION.items():
                if name in d.variables and std in f:
                    f[std][...] = cp.asarray(col(name) * scale).astype(f[std].dtype)
            slmsk = col("gfs_slmsk")
            f["sea_land_ice_mask"][...] = cp.asarray(np.rint(slmsk).astype(np.int32))
            f["sea_area_fraction"][...] = cp.asarray((1.0 - col("gfs_landfrac") - col("gfs_lakefrac")).astype(np.float32))
            for k in range(4):
                f["soil_temperature"][k] = cp.asarray(col("gfs_stc%d" % (k + 1)).astype(np.float32))
                f["volume_fraction_of_condensed_water_in_soil"][k] = cp.asarray(col("gfs_smc%d" % (k + 1)).astype(np.float32))
                f["volume_fraction_of_unfrozen_water_in_soil"][k] = cp.asarray(col("gfs_slc%d" % (k + 1)).astype(np.float32))
            land = slmsk == 1
            icy = slmsk == 2
            weasd, snowd = col("gfs_weasd"), col("gfs_snowd")
            for std, val in (("lwe_thickness_of_surface_snow_amount", weasd),
                             ("lwe_surface_snow", snowd),
                             ("water_equivalent_accumulated_snow_depth_over_land", np.where(land, weasd, 0.0)),
                             ("surface_snow_thickness_water_equivalent_over_land", np.where(land, snowd, 0.0)),
                             ("water_equivalent_accumulated_snow_depth_over_ice", np.where(icy, weasd, 0.0)),
                             ("surface_snow_thickness_water_equivalent_over_ice", np.where(icy, snowd, 0.0))):
                if std in f:
                    f[std][...] = cp.asarray(val.astype(np.float32))
            ti = f.get("temperature_in_ice_layer")
            if ti is not None:
                ti[0] = cp.asarray(col("gfs_tiice1").astype(np.float32))
                ti[1] = cp.asarray(col("gfs_tiice2").astype(np.float32))
            for scheme in ("sfc_nst_pre", "sfc_nst", "sfc_nst_post", "noahmpdrv"):
                for local, std in _bind.local_to_standard(scheme).items():
                    name = "gfs_" + local
                    if name not in d.variables or std not in f:
                        continue
                    arr = np.asarray(d.variables[name][...], np.float64)
                    v = arr[: self.ncol] if _full else arr[idx]
                    v = v.reshape(v.shape[0], -1).T if v.ndim == 2 else v.reshape(-1)
                    f[std][...] = cp.asarray(np.ascontiguousarray(v)).astype(f[std].dtype)
            hp = f["statistical_measures_of_subgrid_orography_collection_array"]
            order = ["gfs_var_ls", "gfs_oc1_ls", "gfs_oa1_ls", "gfs_oa2_ls", "gfs_oa3_ls", "gfs_oa4_ls", "gfs_ol1_ls",
                     "gfs_ol2_ls", "gfs_ol3_ls", "gfs_ol4_ls", "gfs_theta", "gfs_gamma", "gfs_sigma", None,
                     "gfs_varss", "gfs_oc1ss", "gfs_oa1ss", "gfs_oa2ss", "gfs_oa3ss", "gfs_oa4ss", "gfs_ol1ss",
                     "gfs_ol2ss", "gfs_ol3ss", "gfs_ol4ss"]
            for j, name in enumerate(order):
                if name is not None and name in d.variables:
                    hp[j] = cp.asarray(col(name).astype(np.float32))
            hp[13] = cp.asarray(np.maximum(col("gfs_elvmax") - col("gfs_orog"), 0.0).astype(np.float32))
            if "standard_deviation_of_subgrid_orography" in f:
                f["standard_deviation_of_subgrid_orography"][...] = hp[0]
            if "o3mr" in d.variables:
                _o3 = np.asarray(d.variables["o3mr"][0], np.float64)
                self.o3mr0 = _o3[: self.ncol] if _full else _o3[idx]
            else:
                self.o3mr0 = None
        for std, val in (("surface_longwave_emissivity_over_land", 0.95),
                         ("surface_longwave_emissivity_over_ice", 0.96),
                         ("surface_longwave_emissivity_over_water", 0.97),
                         ("surface_albedo_direct_visible_over_land", 0.2),
                         ("surface_albedo_diffuse_visible_over_land", 0.2),
                         ("surface_albedo_direct_NIR_over_land", 0.3),
                         ("surface_albedo_diffuse_NIR_over_land", 0.3)):
            if std in f:
                f[std].fill(np.float32(val))
        lf, fi = f["land_area_fraction"], f["sea_ice_area_fraction_of_sea_area_fraction"]
        wf = (np.float32(1.0) - lf) * (np.float32(1.0) - fi)
        f["surface_roughness_length"][...] = (
            lf * f["surface_roughness_length_over_land"]
            + (np.float32(1.0) - lf) * fi * f["surface_roughness_length_over_ice"]
            + wf * f["surface_roughness_length_over_water"]
        )
        f["surface_skin_temperature_over_water"][...] = cp.maximum(f["sea_surface_temperature"], np.float32(271.2))
        f["surface_skin_temperature_after_iteration_over_water"][...] = f["surface_skin_temperature_over_water"]
        f["surface_skin_temperature_after_iteration_over_land"][...] = f["surface_skin_temperature_over_land"]
        f["surface_skin_temperature_after_iteration_over_ice"][...] = f["surface_skin_temperature_over_ice"]

    def _clock(self, elapsed, *, defer_date_upload: bool = False):
        f = self.f
        self.kdt += 1
        kdt, dt = self.kdt, self.dt
        sec = elapsed
        f["index_of_timestep"] = kdt
        f["forecast_time"] = (sec + dt) / 3600.0
        f["forecast_time_on_previous_timestep"] = sec / 3600.0
        f["forecast_time_in_seconds"] = sec
        f["flag_for_first_timestep"] = 1 if kdt == 1 else 0
        valid = self.start_time + timedelta(seconds=sec)
        f["forecast_utc_hour"] = valid.hour + valid.minute / 60.0 + valid.second / 3600.0
        doy = valid.timetuple().tm_yday
        f["forecast_julian_day"] = (doy - 1) + f["forecast_utc_hour"] / 24.0
        # the pool template is of 2024: a run in another year kept its 366 days
        f["number_of_days_in_current_year"] = 366 if calendar.isleap(valid.year) else 365
        date_us = (valid.year, valid.month, valid.day, 0, valid.hour, valid.minute, valid.second, 0)
        self._last_date_us = date_us
        if self._fast_fwd and self._date_us_dev is not None:
            if not defer_date_upload:
                self._date_us_dev.set(np.array(date_us, dtype=np.int32))
        else:
            f["date_and_time_of_forecast_in_united_states_order"] = self.cp.asarray(
                np.array(date_us, np.int32))
        s = self.start_time
        if kdt == 1:
            f["date_and_time_at_model_initialization_in_iso_order"] = self.cp.asarray(
                np.array([s.year, s.month, s.day, 0, s.hour, s.minute, s.second, 0], np.int32))
            f["date_and_time_at_model_initialization_in_united_states_order"] = self.cp.asarray(
                np.array([s.hour, s.month, s.day, s.year], np.int32))
        return valid

    def _atmosphere(self, *, u, v, theta, pressure, pressure_interface, z_interface, w, rho_dry, species, exner):
        cp = self.cp
        f = self.f
        null = np.uint64(0)
        order = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr")
        sp_args = [cp.ascontiguousarray(species[nm], dtype=cp.float32) if nm in species else null for nm in order]
        u32 = cp.ascontiguousarray(u, dtype=cp.float32)
        v32 = cp.ascontiguousarray(v, dtype=cp.float32)
        th32 = cp.ascontiguousarray(theta, dtype=cp.float32)
        ex32 = cp.ascontiguousarray(exner, dtype=cp.float32)
        p32 = cp.ascontiguousarray(pressure, dtype=cp.float32)
        pi32 = cp.ascontiguousarray(pressure_interface, dtype=cp.float32)
        zi32 = cp.ascontiguousarray(z_interface, dtype=cp.float32)
        w32 = cp.ascontiguousarray(w, dtype=cp.float32)
        rho32 = cp.ascontiguousarray(rho_dry, dtype=cp.float32)
        exi_out = f.get("dimensionless_exner_function_at_interface", null)
        sfc_ps = f.get("surface_air_pressure", null)
        sfc_exi0 = f.get("surface_dimensionless_exner_function", null)
        prslki_out = f.get("ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer", null)
        zlvl_out = f.get("height_above_ground_at_lowest_model_layer", null)
        self._kmod.get_function("gfs_atm_pack_f32")(
            ((self.ncol + 127) // 128,), (128,),
            (np.int32(self.ncol), np.int32(self.nlev), np.float32(CON_G), np.float32(ROCP),
             u32, v32, th32, ex32, p32, pi32, zi32, w32, rho32,
             *sp_args,
             f["physics_timestep_initial_air_temperature"], f["air_temperature"],
             f["physics_timestep_initial_x_wind"], f["x_wind"],
             f["physics_timestep_initial_y_wind"], f["y_wind"],
             f["air_pressure"], f["air_pressure_at_interface"],
             f["dimensionless_exner_function"], exi_out,
             f["geopotential_at_interface"], f["geopotential"],
             f["lagrangian_tendency_of_air_pressure"],
             f["physics_timestep_initial_tracer_concentration"], f["tracer_concentration"],
             sfc_ps, sfc_exi0, prslki_out, zlvl_out),
        )
        if "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer" in f:
            f["physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"][...] = f["physics_timestep_initial_tracer_concentration"][0, 0]
        self._exner_mpas = ex32

    def _reset(self):
        self._sfc_f32.reset_interstitials()
        f = self.f
        if self._fast_fwd and self._extra_reset_gpu is not None:
            d_ptrs, d_vals, d_kinds, nf = self._extra_reset_gpu
            self.binder._inter_mod().get_function("gfs_reset_extra_ptrs_f32")(
                ((self.ncol + 255) // 256,), (256,),
                (np.int32(self.ncol), np.int32(nf), d_ptrs, d_vals, d_kinds),
            )
            for std, val in self._extra_reset_residual:
                f[std].fill(val)
            return
        for std, val in self._extra_resets:
            f[std].fill(val)

    def _try_phase_one_graph(self, *, inputs: dict) -> bool:
        """Attempt persistent CUDA Graph capture/replay for a plain (non-radiation) fast_fwd step."""
        from woof.core.gfs_group import StepContext
        from woof.core.gfs_v17_fast_graph import (
            ATM_SPECIES_ORDER,
            build_phase_one_graph_key,
            pack_step_params,
        )
        cp = self.cp
        f = self.f
        b = self.binder
        if self._extra_reset_residual or not b.prepare_for_graph(f):
            return False
        species = inputs["species"]
        u32 = cp.ascontiguousarray(inputs["u"], dtype=cp.float32)
        v32 = cp.ascontiguousarray(inputs["v"], dtype=cp.float32)
        th32 = cp.ascontiguousarray(inputs["theta"], dtype=cp.float32)
        ex32 = cp.ascontiguousarray(inputs["exner"], dtype=cp.float32)
        p32 = cp.ascontiguousarray(inputs["pressure"], dtype=cp.float32)
        pi32 = cp.ascontiguousarray(inputs["pressure_interface"], dtype=cp.float32)
        zi32 = cp.ascontiguousarray(inputs["z_interface"], dtype=cp.float32)
        w32 = cp.ascontiguousarray(inputs["w"], dtype=cp.float32)
        rho32 = cp.ascontiguousarray(inputs["rho_dry"], dtype=cp.float32)
        sp_arrs = [cp.ascontiguousarray(species[nm], dtype=cp.float32) if nm in species else None
                   for nm in ATM_SPECIES_ORDER]
        _keep_inputs = [u32, v32, th32, ex32, p32, pi32, zi32, w32, rho32, *(a for a in sp_arrs if a is not None)]
        atm_ptrs = [int(a.data.ptr) for a in (u32, v32, th32, ex32, p32, pi32, zi32, w32, rho32)]
        has_sp_mask = 0
        for idx_sp, a in enumerate(sp_arrs):
            if a is not None:
                atm_ptrs.append(int(a.data.ptr))
                has_sp_mask |= (1 << idx_sp)
            else:
                atm_ptrs.append(0)
        self._exner_mpas = ex32

        oz_on = bool(_bind.scalar(f, "flag_for_nrl_2015_ozone_scheme"))
        h2o_on = bool(_bind.scalar(f, "flag_for_stratospheric_water_vapor_physics"))
        n1 = n2 = m1 = m2 = 1
        tx1 = tx2 = hx1 = hx2 = 0.0
        if (oz_on or h2o_on) and b._photo is not None:
            elapsed_pc = float(_bind.scalar(f, "forecast_time")) * 3600.0
            (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = b._photo.clock(elapsed_pc)

        dt_phys = float(_bind.scalar(f, "timestep_for_physics"))
        dt_dyn = float(_bind.scalar(f, "timestep_for_dynamics"))
        first_ts = bool(_bind.scalar(f, "flag_for_first_timestep", False))
        restart = bool(_bind.scalar(f, "flag_for_restart", False))
        do_diag = bool(_bind.scalar(f, "flag_for_diagnostics"))
        cnvc_names = _bind.local_to_standard("cnvc90")
        clstp = float(_bind.scalar(f, cnvc_names["clstp"]))
        nmp_names = b._noahmp_names or _bind.local_to_standard("noahmpdrv")
        itime = int(_bind.scalar(f, nmp_names["itime"]))
        julian = float(_bind.scalar(f, nmp_names["julian"]))

        arena = b._arena()
        tr = f["tracer_concentration"]
        ob = self._out_bufs
        _noah_gen = int(getattr(b._noahmp, "_bind_generation", 0)) if b._noahmp is not None else 0
        _noah_args_ptr = (int(b._noahmp._d_args.data.ptr)
                          if (b._noahmp is not None and getattr(b._noahmp, "_d_args", None) is not None) else 0)
        _sice_idx_ptr = (int(b._fast_sice._ice_idx.data.ptr)
                         if (b._fast_sice is not None and getattr(b._fast_sice, "_ice_idx", None) is not None) else 0)
        _dcyc_ptr = (int(b._fast_dcyc._d_ptrs.data.ptr)
                     if (b._fast_dcyc is not None and getattr(b._fast_dcyc, "_d_ptrs", None) is not None) else 0)
        _nsst_pin = (int(b._nsst._pin.data.ptr)
                     if (b._nsst is not None and getattr(b._nsst, "_pin", None) is not None) else 0)
        _nsst_pst = (int(b._nsst._pst.data.ptr)
                     if (b._nsst is not None and getattr(b._nsst, "_pst", None) is not None) else 0)
        pool_ptrs = (
            _pool_array_fingerprint(f, (self._date_us_dev,)),
            int(f["air_temperature"].data.ptr),
            int(tr.data.ptr),
            _noah_gen,
            _noah_args_ptr,
            _sice_idx_ptr,
            _dcyc_ptr,
            _nsst_pin,
            _nsst_pst,
        )
        out_ptrs = tuple(int(ob[k].data.ptr) for k in (
            "dtheta", "du", "dv", "dqv", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr", "dtke_edmf", "do3mr"))
        n_land = int(getattr(b._noahmp, "_n_land", -1)) if b._noahmp is not None else -1
        n_ice = int(getattr(b._fast_sice, "_n_ice", -1)) if b._fast_sice is not None else -1
        do_ugwp_v1 = bool(b._fast_ugwp.settings.do_ugwp_v1) if b._fast_ugwp is not None else True

        key = build_phase_one_graph_key(
            device_id=int(cp.cuda.Device().id),
            ncol=self.ncol,
            nlev=self.nlev,
            ntrac=int(tr.shape[0]),
            dt_phys=dt_phys,
            dt_dyn=dt_dyn,
            host_dt=float(self.dt),
            first_ts=first_ts,
            restart=restart,
            do_diag=do_diag,
            plan_generation=self._graph_runner.plan_generation,
            arena_generation=arena.generation,
            arena_ptr=arena.ptr,
            sfc_ptr=int(self._sfc_f32.S.data.ptr),
            pool_ptrs=pool_ptrs,
            out_ptrs=out_ptrs,
            n_land=n_land,
            n_ice=n_ice,
            mask_generation=self._mask_generation,
            do_ugwp_v1=do_ugwp_v1,
            oz_on=oz_on,
            h2o_on=h2o_on,
            has_sp_mask=has_sp_mask,
        )
        host_rec, slot_idx = self._graph_runner.acquire_host_slot()
        pack_step_params(
            host_rec,
            atm_ptrs=atm_ptrs,
            dt_phys=dt_phys,
            dt_dyn=dt_dyn,
            host_dt=float(self.dt),
            solhr=float(_bind.scalar(f, "forecast_utc_hour")),
            julian=julian,
            slag=float(_bind.scalar(f, "equation_of_time")),
            sdec=float(_bind.scalar(f, "sine_of_solar_declination_angle")),
            cdec=float(_bind.scalar(f, "cosine_of_solar_declination_angle")),
            fhswr=float(_bind.scalar(f, "period_of_shortwave_radiation_calls")),
            clstp=clstp,
            oz_n1=n1, oz_n2=n2, oz_tx1=tx1, oz_tx2=tx2,
            h_n1=m1, h_n2=m2, h_tx1=hx1, h_tx2=hx2,
            kdt=self.kdt,
            itime=itime,
            first_ts=first_ts,
            restart=restart,
            do_diag=do_diag,
            date_us=self._last_date_us,
        )

        null = np.uint64(0)
        exi_out = f.get("dimensionless_exner_function_at_interface", null)
        sfc_ps = f.get("surface_air_pressure", null)
        sfc_exi0 = f.get("surface_dimensionless_exner_function", null)
        prslki_out = f.get("ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer", null)
        zlvl_out = f.get("height_above_ground_at_lowest_model_layer", null)
        q_init_sfc = f.get("physics_timestep_initial_specific_humidity_at_surface_adjacent_layer", null)
        date_us_out = self._date_us_dev if self._date_us_dev is not None else null
        plane = self.nlev * self.ncol
        ctx = StepContext(dt=self.dt, kdt=self.kdt, extra={"dtf": self.dt})

        def _emit(d_params):
            b._graph_d_params = d_params
            try:
                self._kmod.get_function("gfs_atm_pack_box_f32")(
                    ((self.ncol + 127) // 128,), (128,),
                    (np.int32(self.ncol), np.int32(self.nlev), np.float32(CON_G), np.float32(ROCP),
                     d_params,
                     f["physics_timestep_initial_air_temperature"], f["air_temperature"],
                     f["physics_timestep_initial_x_wind"], f["x_wind"],
                     f["physics_timestep_initial_y_wind"], f["y_wind"],
                     f["air_pressure"], f["air_pressure_at_interface"],
                     f["dimensionless_exner_function"], exi_out,
                     f["geopotential_at_interface"], f["geopotential"],
                     f["lagrangian_tendency_of_air_pressure"],
                     f["physics_timestep_initial_tracer_concentration"], f["tracer_concentration"],
                     sfc_ps, sfc_exi0, prslki_out, zlvl_out, q_init_sfc, date_us_out),
                )
                self._reset()
                self.group.run(self.state, ctx)
                self._kmod.get_function("gfs_tend_unpack_box_f32")(
                    ((plane + 255) // 256,), (256,),
                    (np.int64(plane), d_params,
                     f["air_temperature"], f["physics_timestep_initial_air_temperature"],
                     f["x_wind"], f["physics_timestep_initial_x_wind"],
                     f["y_wind"], f["physics_timestep_initial_y_wind"],
                     f["tracer_concentration"], f["physics_timestep_initial_tracer_concentration"],
                     ob["dtheta"], ob["du"], ob["dv"],
                     ob["dqv"], ob["dqc"], ob["dqr"], ob["dqi"], ob["dqs"], ob["dqg"],
                     ob["dni"], ob["dnr"], ob["dtke_edmf"], ob["do3mr"]),
                )
            finally:
                b._graph_d_params = None

        ok = self._graph_runner.run_or_capture(
            key, host_rec, slot_idx, _emit, retained_refs=_keep_inputs
        )
        if not ok:
            # Roll back any Python cache state touched during an aborted capture before eager fallback.
            self.binder.invalidate_fast_caches(f)
        return ok

    def radiation_due(self) -> bool:
        n = int(round(float(self.f["period_of_shortwave_radiation_calls"]) / self.dt))
        return n <= 1 or (self.kdt % n) == 1

    def radiation_due_next(self) -> bool:
        n = int(round(float(self.f["period_of_shortwave_radiation_calls"]) / self.dt))
        return n <= 1 or ((self.kdt + 1) % n) == 1

    def phase_one(self, *, elapsed, seam_state, **inputs):
        from woof.core.gfs_group import StepContext
        from woof.core.gfs_state import GfsState
        cp = self.cp
        f = self.f
        next_kdt = self.kdt + 1
        rad_n = int(round(float(f["period_of_shortwave_radiation_calls"]) / self.dt))
        will_rad = (rad_n <= 1 or (next_kdt % rad_n) == 1)
        can_graph = (
            self._fast_fwd
            and self._graph_runner is not None
            and self._graph_runner.available
            and self._graph_warmed
            and next_kdt > 1
            and not will_rad
            and self.state is not None
            and not self._extra_reset_residual
            and not getattr(self, "_arena_released_last_step", True)
        )
        valid = self._clock(float(elapsed), defer_date_upload=can_graph)
        self.radiation_ran = self.radiation_due()
        if can_graph and not self.radiation_ran:
            if self._try_phase_one_graph(inputs=inputs):
                return self._out_bufs
            # Graph capture unavailable/failed: ensure date_us device buffer is current before eager fallback.
            if self._date_us_dev is not None:
                self._date_us_dev.set(np.array(self._last_date_us, dtype=np.int32))
        self._atmosphere(**inputs)
        if self.kdt == 1:
            from woof.core import gfs_v17_whole_mesh     # the whole mesh's columns on a rank (see the module)
            f["sigma_pressure_hybrid_coordinate_a_coefficient"].fill(0)
            b = gfs_v17_whole_mesh.drag_sigma(f["air_pressure_at_interface"], f["geopotential_at_interface"] / CON_G,
                                              nmesh=self.nmesh).astype(cp.float32)
            f["sigma_pressure_hybrid_coordinate_b_coefficient"][...] = b
            f["sigma_pressure_hybrid_vertical_coordinate"][...] = b
        self._reset()
        if self.radiation_ran:
            self._radiation(seam_state, valid)
        if self.state is None:
            self.state = GfsState(fields=f)
        ctx = StepContext(dt=self.dt, kdt=self.kdt, extra={"dtf": self.dt})
        self.group.run(self.state, ctx)
        plane = self.nlev * self.ncol
        rdt = np.float32(1.0 / self.dt)
        ob = self._out_bufs
        self._kmod.get_function("gfs_tend_unpack_f32")(
            ((plane + 255) // 256,), (256,),
            (np.int64(plane), rdt,
             f["air_temperature"], f["physics_timestep_initial_air_temperature"], self._exner_mpas,
             f["x_wind"], f["physics_timestep_initial_x_wind"],
             f["y_wind"], f["physics_timestep_initial_y_wind"],
             f["tracer_concentration"], f["physics_timestep_initial_tracer_concentration"],
             ob["dtheta"], ob["du"], ob["dv"],
             ob["dqv"], ob["dqc"], ob["dqr"], ob["dqi"], ob["dqs"], ob["dqg"],
             ob["dni"], ob["dnr"], ob["dtke_edmf"], ob["do3mr"]),
        )
        _arena = self.binder._fast_arena
        _release = _should_release_fast_arena_after_step(
            self._fast_fwd, self.ncol, self.nlev, arena_bytes=0 if _arena is None else _arena.nbytes)
        self._arena_released_last_step = _release
        if self._fast_fwd and self.nlev > 64 and not _release and not getattr(self, "_arena_keep_noted", False):
            self._arena_keep_noted = True
            import sys
            print(f"woof: GFS v17 L{self.nlev} fast arena kept across steps "
                  f"(arena {0 if _arena is None else _arena.nbytes / 2**30:.2f} GiB; the card has the headroom "
                  f"_l127_arena_fits asks; WOOF_FAST_ARENA_RELEASE_EVERY_STEP=1 releases it every step)",
                  file=sys.stderr, flush=True)
        if _release:
            self._invalidate_graph("arena_release_after_step")
            if self.binder._fast_arena is not None:
                self.binder._fast_arena.release()
            cp.get_default_memory_pool().free_all_blocks()
        elif self.nlev > 64 and self.radiation_ran:
            self._invalidate_graph("l127_rad_purge")
            cp.get_default_memory_pool().free_all_blocks()
        if self._fast_fwd:
            self._graph_warmed = True
        return ob

    def _radiation(self, seam_state, valid):
        cp = self.cp
        f = self.f
        from woof.core.gfs_radiation import CON_FVIRT, GfsRadiation
        from woof.core.gfs_radiation_inputs import GfsRadiationInputs
        if self._rad is None:
            from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
            rad_dir = ensure_radiation_data_dir(self.radiation_data, year=valid.year)
            from woof.core import gfs_radiation_fast as _grf
            _use_fast_rad = _grf.fast_float_enabled(self.numerics)
            _RadCls = _grf.GfsRadiationFast if _use_fast_rad else GfsRadiation
            from woof.core import gfs_v17_lid   # clear layers that close the column above a low model top
            _build = gfs_v17_lid.build_v2 if _use_fast_rad else gfs_v17_lid.build
            self._rad = _build(_RadCls, self.nlev, numerics=self.numerics, precision="single", data_dir=rad_dir,
                               top_pa=1.0e5 * float(f["sigma_pressure_hybrid_vertical_coordinate"][-1]))
            if self.nlev > 64 and getattr(self._rad, "chunk", 4096) > 2048:
                self._rad.chunk = 2048
            self._rad_inputs = GfsRadiationInputs(self._lat_rad_host, self._lon_rad_host,
                                                  self._rad.dir, fast=True)
            if self._fast_fwd and _use_fast_rad:
                _grf.attach_fast_merra2(self._rad_inputs, rad=self._rad)
            self.binder._rad = self._rad
        rad, inp = self._rad, self._rad_inputs
        _release_after = self.nlev > 64 or _should_release_fast_arena_after_step(self._fast_fwd, self.ncol, self.nlev)
        if _release_after:
            self._invalidate_graph("radiation_arena_release")
            if self._fast_fwd and self.binder._fast_arena is not None:
                self.binder._fast_arena.release()
            from woof.core import satmedmf
            satmedmf.release_workspace()
            cp.get_default_memory_pool().free_all_blocks()
        from woof.core import gfs_radiation_fast as _grf
        if isinstance(rad, _grf.GfsRadiationFast):
            _grf.run_pool_radiation_v2(self, seam_state, valid)
            if _release_after:
                rad.release_v2_workspace()
                cp.get_default_memory_pool().free_all_blocks()
            return
        tr = f["tracer_concentration"]
        n = self.ncol
        effc = cp.asarray(seam_state.effc, cp.float32).reshape(self.nlev, n)
        effi = cp.asarray(seam_state.effi, cp.float32).reshape(self.nlev, n)
        effs = cp.asarray(seam_state.effs, cp.float32).reshape(self.nlev, n)
        sfc = {
            "landfrac": f["land_area_fraction"], "lakefrac": f["lake_area_fraction"],
            "fice": f["sea_ice_area_fraction_of_sea_area_fraction"],
            "snodi": f["surface_snow_thickness_water_equivalent_over_ice"],
            "zorl": f["surface_roughness_length"],
            "hprime": f["statistical_measures_of_subgrid_orography_collection_array"][0],
            "tsfg": f["surface_skin_temperature"], "tisfc": f["surface_skin_temperature_over_ice"],
            "sncovr_ice": f.get("surface_snow_area_fraction_over_ice", cp.zeros(n, cp.float32)),
            "albdvis_lnd": f.get("surface_albedo_direct_visible_over_land", cp.full(n, 0.2, cp.float32)),
            "albdnir_lnd": f.get("surface_albedo_direct_NIR_over_land", cp.full(n, 0.3, cp.float32)),
            "albivis_lnd": f.get("surface_albedo_diffuse_visible_over_land", cp.full(n, 0.2, cp.float32)),
            "albinir_lnd": f.get("surface_albedo_diffuse_NIR_over_land", cp.full(n, 0.3, cp.float32)),
            "semis_lnd": f["surface_longwave_emissivity_over_land"],
            "semis_ice": f["surface_longwave_emissivity_over_ice"],
        }
        y, m, d, h, mi = valid.year, valid.month, valid.day, valid.hour, valid.minute
        st, coszen, _ = inp.sun(y, m, d, h, mi)
        srf = inp.surface(sfc, coszen)
        s = self.start_time
        sec = (valid - s).total_seconds()
        ts = rad.time_scalars((s.hour, s.month, s.day, s.year), (y, m, d, 0, h, mi, 0, 0), sec, self.dt)
        cols = {
            "prsl": f["air_pressure"], "prsi": f["air_pressure_at_interface"], "tgrs": f["air_temperature"],
            "q": tr[0], "o3": tr[9], "qc": tr[1], "qi": tr[3], "qr": tr[2], "qs": tr[4],
            "effc": effc, "effi": effi, "effs": effs,
            "cnvw": f.get("convective_cloud_condensate_mixing_ratio", cp.zeros((self.nlev, n), cp.float32)),
            "tsfc": f["surface_skin_temperature"], "semis": srf["semis"],
            "lat": f["latitude"], "lon": f["longitude"],
            "alb_nir_dir": srf["sfc_alb_nir_dir"], "alb_nir_dif": srf["sfc_alb_nir_dif"],
            "alb_vis_dir": srf["sfc_alb_uvvis_dir"], "alb_vis_dif": srf["sfc_alb_uvvis_dif"],
        }
        T = lambda a: cp.ascontiguousarray(cp.asarray(a).T)
        B = lambda a: cp.ascontiguousarray(a.transpose(2, 1, 0))
        _ch = 16384 if self.nlev > 64 else 32768
        olr = cp.empty(n, cp.float32)
        for c0 in range(0, n, _ch):
            c1 = min(n, c0 + _ch)
            sl = slice(c0, c1)
            cc = {k: (cp.ascontiguousarray(v[:, sl]) if v.ndim == 2 else cp.ascontiguousarray(v[sl])) for k, v in cols.items()}
            c_ids = self.cells[c0:c1]
            prs = _rad_prep_only(rad, cc, ts)
            amix = inp.aerosol_mixing_ratios(T(f["air_pressure"][:, sl]), y, m, d, h, col_slice=sl)
            opt = inp.aerosol_optics(amix, T(prs["p_lev"]), T(prs["p_lay"]),
                                     T(prs["t_lay"] * (np.float32(1.0) + np.float32(CON_FVIRT) * tr[0][:, sl])),
                                     T(prs["relhum"]))
            del amix, prs
            aer = {"lw_tau": B(opt["aerlw_tau"]), "sw_tau": B(opt["aersw_tau"]),
                   "sw_ssa": B(opt["aersw_ssa"]), "sw_g": B(opt["aersw_g"])}
            del opt
            o = rad.run(cc, ts, c_ids, self.nmesh, aer=aer, sync=False)
            del aer, cc
            for std, key in (("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", "htrsw"),
                             ("tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", "htrlw"),
                             ("surface_downwelling_longwave_flux_on_radiation_timestep", "sfcdlw"),
                             ("surface_upwelling_longwave_flux_on_radiation_timestep", "sfculw"),
                             ("surface_downwelling_shortwave_flux_on_radiation_timestep", "sfcdsw"),
                             ("surface_net_downwelling_shortwave_flux_on_radiation_timestep", "sfcnsw"),
                             ("surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", "sfcdswc"),
                             ("cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep", "coszen"),
                             ("air_temperature_at_surface_adjacent_layer_on_radiation_timestep", "tsfa")):
                if std in f:
                    val = cp.asarray(o[key], cp.float32)
                    if f[std].ndim == 2:
                        f[std][:, sl] = val
                    else:
                        f[std][sl] = val
            for std, key, alb in (("surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm", None),
                                  ("surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf", None),
                                  ("surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm", None),
                                  ("surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf", None),
                                  ("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm", "sfc_alb_nir_dir"),
                                  ("surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf", "sfc_alb_nir_dif"),
                                  ("surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm", "sfc_alb_uvvis_dir"),
                                  ("surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf", "sfc_alb_uvvis_dif")):
                if std in f:
                    v = cp.asarray(o[key], cp.float32)
                    f[std][sl] = v if alb is None else v * srf[alb][sl].astype(cp.float32, copy=False)
            olr[sl] = cp.asarray(o["topflw_up"], cp.float32)
            del o
        cp.get_default_memory_pool().free_all_blocks()
        for std, key in (("surface_longwave_emissivity_over_water", "semis_wat"),
                         ("surface_longwave_emissivity_over_ice", "semis_ice"),
                         ("surface_longwave_emissivity", "semis")):
            if std in f:
                f[std][...] = cp.asarray(srf[key], cp.float32)
        self.olr = olr
        f["equation_of_time"] = float(ts["slag"])
        f["sine_of_solar_declination_angle"] = float(ts["sdec"])
        f["cosine_of_solar_declination_angle"] = float(ts["cdec"])

    def after_microphysics(self, *, rain_m, frozen_fraction, snow_m=None, graupel_m=None, ice_m=None,
                           rain0_m=None, refl_10cm=None):
        """GFS_MP_generic_post and maximum_hourly_diagnostics on the step's TEMPO precipitation, as the binary64
        host runs them: the same kernels, in binary64 on copies of the pool's fields, written back into the
        pool's binary32 arrays (gfs_v17_bind.put casts in place).

        THE BREAKAGE THIS PREVENTS (1 Dec 2026): the seam (MpasColumnPhysics.run_phase2) hands
        ``snow_m`` and ``graupel_m``; this method took neither, so a forecast with WOOF_GFS_V17_FP32_POOL=1 stopped
        at its first microphysics call with a TypeError. Its two-field stand-in also left the precipitation
        buckets, the hourly maxima and Noah-MP's precipitation rates unwritten."""
        if self._fast_fwd:
            if self._fast_mp_post is None:
                from woof.core.gfs_v17_fast_kernels import MpPostGfsF32
                self._fast_mp_post = MpPostGfsF32(self.f, self.ncol, self.nlev)
            self._fast_mp_post.run(
                self, rain_m=rain_m, frozen_fraction=frozen_fraction, snow_m=snow_m,
                graupel_m=graupel_m, ice_m=ice_m, rain0_m=rain0_m, refl_10cm=refl_10cm)
            if getattr(self, "_mp_done_ev", None) is None:
                self._mp_done_ev = self.cp.cuda.Event(disable_timing=True)
            self._mp_done_ev.record(self.cp.cuda.get_current_stream())
            ocean = getattr(self, "ocean", None)
            if ocean is not None:
                updated = ocean.after_step(self.f, dt=self.dt, kdt=self.kdt)
                if updated is not False:
                    self.invalidate_masks("ocean_after_step")
            return
        _host.GfsV17Host.after_microphysics(
            self, rain_m=rain_m, frozen_fraction=frozen_fraction, snow_m=snow_m, graupel_m=graupel_m,
            ice_m=ice_m, rain0_m=rain0_m, refl_10cm=refl_10cm)

    # -- checkpoint / restart ------------------------------------------------------------------------
    def _owned_arrays(self):
        """(name, array) for every pool array that owns its memory, each once, and the names bound as views or
        aliases of those (or of the surface buffer), which restore finds bound again."""
        S = self._sfc_f32.S
        owners = {id(S)}
        for v in self.f.values():
            if _is_array(v) and getattr(v, "base", None) is None:
                owners.add(id(v))
        arrays, views, seen = [], [], set()
        for k, v in self.f.items():
            if not _is_array(v):
                continue
            base = getattr(v, "base", None)
            if (base is not None and id(base) in owners) or id(v) in seen:
                views.append(k)
                continue
            seen.add(id(v))
            arrays.append((k, v))
        return arrays, views

    def export_state(self) -> dict:
        """The pool's whole persistent state for a checkpoint: the surface buffer whole (the surface fields
        aliased into it come with it), every other array the pool owns, the scalars, the clock and the held
        top-of-atmosphere longwave. Views and aliases are written once, by their owner."""
        cp = self.cp
        if getattr(self, "_graph_runner", None) is not None:
            self._graph_runner.synchronize_pending()
        if getattr(self, "_mp_done_ev", None) is not None:
            self._mp_done_ev.synchronize()
        if hasattr(cp, "cuda"):
            cp.cuda.Device().synchronize()
        arrays, views = self._owned_arrays()
        scalars = {k: v for k, v in self.f.items() if not _is_array(v)}     # kept as they are (NumPy types too)
        olr = getattr(self, "olr", None)
        return _host._ocean_mark(self, {
            "schema": STATE_SCHEMA,
            "ncol": int(self.ncol),
            "nlev": int(self.nlev),
            "dt": float(self.dt),
            "kdt": int(self.kdt),
            "radiation_ran": bool(getattr(self, "radiation_ran", False)),
            "olr": None if olr is None else np.ascontiguousarray(cp.asnumpy(olr)),
            "surface": np.array(cp.asnumpy(self._sfc_f32.S), order="C"),
            "views": views,
            "scalars": scalars,
            "arrays": {k: np.array(cp.asnumpy(v), order="C") for k, v in arrays},     # 0-d arrays stay 0-d
        })

    def restore_state(self, payload: dict) -> None:
        """Restore a checkpointed pool in place: validates all shapes/dtypes and drains pending graph
        replays BEFORE mutating live state so no race or partial overwrite can occur."""
        ocean_state = _host._ocean_of_checkpoint(payload)
        cp = self.cp
        schema = payload.get("schema") if isinstance(payload, dict) else type(payload).__name__
        if schema != STATE_SCHEMA:
            raise ValueError(f"gfs_v17 resume with WOOF_GFS_V17_FP32_POOL=1 from a {schema} checkpoint: the binary32 "
                             f"pool resumes only from its own checkpoint ({STATE_SCHEMA}); resume with the word as "
                             "the checkpointed run had it")
        if int(payload["ncol"]) != self.ncol or int(payload["nlev"]) != self.nlev or float(payload["dt"]) != self.dt:
            raise ValueError(f"gfs_v17 binary32 pool restart shape ({payload['ncol']}, {payload['nlev']}, dt "
                             f"{payload['dt']}) != live ({self.ncol}, {self.nlev}, dt {self.dt})")
        if "scalars" not in payload or not isinstance(payload["scalars"], dict):
            raise ValueError("gfs_v17 binary32 pool restart payload missing dict 'scalars'")
        if "arrays" not in payload or not isinstance(payload["arrays"], dict):
            raise ValueError("gfs_v17 binary32 pool restart payload missing dict 'arrays'")
        sfc_arr = np.asarray(payload["surface"])
        if sfc_arr.shape != self._sfc_f32.S.shape or sfc_arr.dtype != self._sfc_f32.S.dtype:
            raise ValueError(f"gfs_v17 binary32 pool restart surface ({sfc_arr.shape}, {sfc_arr.dtype}) "
                             f"!= live ({self._sfc_f32.S.shape}, {self._sfc_f32.S.dtype})")
        # Validate EVERY checkpoint top-level field, scalar (strict allowlist), and array BEFORE mutating!
        raw_kdt = payload.get("kdt")
        if isinstance(raw_kdt, bool) or not isinstance(raw_kdt, (int, np.integer)):
            raise ValueError(f"gfs_v17 binary32 pool restart kdt must be int, got {type(raw_kdt).__name__}")
        new_kdt = int(raw_kdt)
        raw_rad_ran = payload.get("radiation_ran", False)
        if not isinstance(raw_rad_ran, (bool, int, np.bool_, np.integer)):
            raise ValueError(
                f"gfs_v17 binary32 pool restart radiation_ran must be scalar bool/int, got {type(raw_rad_ran).__name__}"
            )
        new_rad_ran = bool(raw_rad_ran)
        olr = payload.get("olr")
        olr_np = None if olr is None else np.asarray(olr)
        if olr_np is not None:
            if olr_np.shape != (self.ncol,):
                raise ValueError(
                    f"gfs_v17 binary32 pool restart olr shape {olr_np.shape} != ({self.ncol},)"
                )
            if olr_np.dtype.kind not in ("f", "i", "u"):
                raise ValueError(
                    f"gfs_v17 binary32 pool restart olr must be numeric dtype, got {olr_np.dtype}"
                )
        f = self.f
        scalars_in = payload["scalars"]
        arrays_in = payload["arrays"]
        overlap_keys = set(scalars_in).intersection(arrays_in)
        if overlap_keys:
            raise ValueError(
                f"gfs_v17 binary32 pool restart key(s) present in both scalars and arrays: {sorted(overlap_keys)}"
            )
        for k, v in scalars_in.items():
            if v is not None and not isinstance(v, (bool, int, float, str, np.generic)):
                raise ValueError(
                    f"gfs_v17 binary32 pool restart scalar {k!r} has non-scalar value of type {type(v).__name__}"
                )
            if k in f and _is_array(f[k]):
                raise ValueError(
                    f"gfs_v17 binary32 pool restart scalar {k!r} cannot overwrite live array {f[k].shape}"
                )
        validated_arrays: list[tuple[str, np.ndarray]] = []
        for k, arr in arrays_in.items():
            src = np.asarray(arr)
            if src.dtype.kind not in ("b", "i", "u", "f"):
                raise ValueError(
                    f"gfs_v17 binary32 pool restart array {k!r} has unsupported non-numeric dtype {src.dtype}"
                )
            if k in f:
                cur = f[k]
                if not _is_array(cur):
                    raise ValueError(
                        f"gfs_v17 binary32 pool restart array {k!r} cannot overwrite live scalar {type(cur).__name__}"
                    )
                if cur.shape != src.shape or cur.dtype != src.dtype:
                    raise ValueError(
                        f"gfs_v17 binary32 pool restart array {k!r} ({src.shape}, {src.dtype}) "
                        f"!= live ({cur.shape}, {cur.dtype})"
                    )
            validated_arrays.append((k, src))
        # Stage ALL device uploads BEFORE mutating kdt / surface / f so any dtype/upload failure commits nothing!
        sfc_dev = cp.asarray(sfc_arr)
        olr_dev = None if olr_np is None else cp.ascontiguousarray(cp.asarray(olr_np))
        staged_arrays: list[tuple[str, object, bool]] = []
        for k, src in validated_arrays:
            cur = f.get(k)
            in_place = cur is not None and _is_array(cur)
            dev_arr = cp.asarray(src) if in_place else cp.ascontiguousarray(cp.asarray(src))
            staged_arrays.append((k, dev_arr, in_place))
        # Drain ALL pending GPU work & hold the RRTMGP v2 _v2_lock (outer finally ensures lock is never stranded on CUDA error)!
        _rad_obj = getattr(self, "_rad", None)
        _rad_lock = getattr(_rad_obj, "_v2_lock", None) if _rad_obj is not None else None
        if _rad_lock is not None:
            _rad_lock.acquire()
        try:
            try:
                if getattr(self, "_graph_runner", None) is not None:
                    self._graph_runner.synchronize_pending()
                if getattr(self, "_mp_done_ev", None) is not None:
                    self._mp_done_ev.synchronize()
                if _rad_obj is not None and hasattr(_rad_obj, "release_v2_workspace"):
                    _rad_obj.release_v2_workspace()
                if hasattr(cp, "cuda"):
                    cp.cuda.Device().synchronize()
                self.kdt = new_kdt
                self.radiation_ran = new_rad_ran
                self.olr = olr_dev
                self._sfc_f32.S[...] = sfc_dev
                for k, v in scalars_in.items():
                    f[k] = v
                for k, dev_arr, in_place in staged_arrays:
                    if in_place:
                        f[k][...] = dev_arr
                    else:
                        f[k] = dev_arr
            finally:
                if hasattr(cp, "cuda"):
                    cp.cuda.get_current_stream().synchronize()
        finally:
            if _rad_lock is not None:
                _rad_lock.release()
        if "tracer_concentration" in f:
            f["vertically_diffused_tracer_concentration"] = f["tracer_concentration"]
        if "tendency_of_tracer_concentration" in f:
            f["tendency_of_vertically_diffused_tracer_concentration"] = f["tendency_of_tracer_concentration"]
        for k in payload.get("views", ()):
            if k not in f:
                v = _bind.get(f, k)
                if v is not None:
                    f[k] = v
        # Invalidate captured graphs & ALL cached device pointer tables/masks/helpers after checkpoint restore!
        self._graph_warmed = False
        self._fast_mp_post = None
        if self._fast_fwd:
            acc_q = f.get("process_split_cumulative_tendency_of_tracers")
            if acc_q is not None:
                acc_q.fill(0)
            self._date_us_dev = f.get("date_and_time_of_forecast_in_united_states_order", self._date_us_dev)
            if self._extra_resets:
                self._rebuild_extra_reset_gpu()
            self.binder.invalidate_fast_caches(f)
        self.invalidate_masks("restore_state")
        _host._ocean_resume(self, ocean_state)


#: checkpoint payload of the binary32 pool (the binary64 host writes gpuwm.gfs_v17_host/v1)
STATE_SCHEMA = "gpuwm.gfs_v17_host_f32/v1"


def _is_array(v) -> bool:
    """A NumPy or CuPy array (0-d included); NumPy scalars and Python values are scalars of the pool."""
    return type(v).__name__ == "ndarray"


_ON_VALS = ("1", "true", "yes", "on")
_OFF_VALS = ("0", "false", "no", "off")


# The GFS v17 shapes fast mode was measured on by 3.0.9 (a record, not a gate: since 3.0.10 any shape runs).
PROVEN_FWD_SPEED_COLUMN_SHAPES: tuple[tuple[int, int], ...] = (
    (163842, 55),
)

_FAST_ARENA_RELEASE_CELL_LEVEL_THRESHOLD = 20_000_000
_DEFAULT_LARGE_RANK_ARENA_CAP_MIB = 2048


def _should_release_fast_arena(fast_fwd: bool, ncol: int, nlev: int) -> bool:
    """Return True for L127 or large-column ranks (>20M cell-levels) where unbounded arena would OOM."""
    return bool(fast_fwd) and (
        int(nlev) > 64 or int(ncol) * int(nlev) > _FAST_ARENA_RELEASE_CELL_LEVEL_THRESHOLD
    )


def _persistent_fast_arena_cap_bytes(fast_fwd: bool, ncol: int, nlev: int) -> int | None:
    """Return fixed VRAM cap (bytes) for persistent SharedScratchArena on large L55 ranks.

    Avoids grabbing 16 GiB (and then trashing via per-step release()+free_all_blocks()) on 15 km
    4-card ranks while keeping >25k concurrent threads across all 188 SMs and stable CUDA Graph pointers.
    """
    if not fast_fwd:
        return None
    env_cap = os.environ.get("WOOF_FAST_ARENA_CAP_MIB", "").strip()
    if env_cap:
        val = int(env_cap)
        return val * 1024 * 1024 if val > 0 else None
    if int(nlev) <= 64 and int(ncol) * int(nlev) > _FAST_ARENA_RELEASE_CELL_LEVEL_THRESHOLD:
        base_cap = _DEFAULT_LARGE_RANK_ARENA_CAP_MIB * 1024 * 1024
        max_auto_cap = 6144 * 1024 * 1024
        try:
            import cupy as cp
            free_b, _total_b = cp.cuda.runtime.memGetInfo()
            # Scale up to 25% of free VRAM (max 6 GiB, >= 2 GiB floor, 64 MiB aligned)
            # so 15 km 4-card (664k cols) utilizes available headroom without OOMing.
            scaled = (int(free_b * 0.25) // (64 * 1024 * 1024)) * (64 * 1024 * 1024)
            return max(base_cap, min(max_auto_cap, scaled))
        except Exception:
            return base_cap
    return None


# Headroom the card must still have, with the arena held, for the L127 arena to be kept across steps.
# THE BREAKAGE IT PREVENTS: the per-step release on L127 (since 3.0.9) keeps the fast scratch arena
# (SharedScratchArena, sized up to 28 % of free memory, at most 16 GiB) from holding memory that the rest of
# the step (dynamics, history output, the next radiation step's set-up) needs on a card with little room,
# where an L127 rank would stop with an out-of-memory error. Released every step, it cost 214 cudaFree and
# 236 cudaMalloc calls per forecast hour (1.77 s/fh at 60 km L127) and stopped the phase-one CUDA graph
# from being reused. So the arena is kept when, measured after the step with the arena held, the card has
# free at least the arena's own size and an eighth of the card (12 GiB on a 96 GB card, 4 GiB on 32 GB).
_L127_KEEP_HEADROOM_FRACTION = 0.125
_L127_KEEP_HEADROOM_MIN_BYTES = 1 << 30


def _l127_arena_fits(arena_bytes: int, free_bytes: int, total_bytes: int) -> bool:
    """True when free_bytes (device free plus the pool's cached free blocks, arena held) covers the headroom."""
    need = max(int(arena_bytes), int(int(total_bytes) * _L127_KEEP_HEADROOM_FRACTION), _L127_KEEP_HEADROOM_MIN_BYTES)
    return int(free_bytes) >= need


def _device_headroom_bytes() -> tuple[int, int]:
    """(free bytes the next allocations can use, total bytes) of the current card: driver free plus pool free."""
    import cupy as cp
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    return int(free_b) + int(cp.get_default_memory_pool().free_bytes()), int(total_b)


def _should_release_fast_arena_after_step(fast_fwd: bool, ncol: int, nlev: int, arena_bytes: int = 0) -> bool:
    """Release the fast arena after a step: forced by WOOF_FAST_ARENA_RELEASE_EVERY_STEP=1 (L127 or large
    ranks), and on L127 (>64 levels) only when the card lacks the headroom _l127_arena_fits asks for."""
    if not fast_fwd:
        return False
    raw = os.environ.get("WOOF_FAST_ARENA_RELEASE_EVERY_STEP", "").strip().lower()
    if raw in _ON_VALS:
        return _should_release_fast_arena(fast_fwd, ncol, nlev)
    if int(nlev) <= 64:
        return False
    try:
        free_b, total_b = _device_headroom_bytes()
    except Exception:  # noqa: BLE001 - no card to measure: keep the 3.0.9 per-step release
        return True
    return not _l127_arena_fits(arena_bytes, free_b, total_b)


# Partitioned shapes measured by 3.0.9 (a record, not a gate): (nmesh, nlev, min_rank_ncol, max_rank_ncol)
PROVEN_FWD_SPEED_PARTITIONED_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (655362, 55, 250000, 420000),   # 30 km x1.655362 L55 across 2 ranks (~327,681 + halo cols/rank)
    (2621442, 55, 550000, 760000),  # 15 km x1.2621442 L55 across 4 ranks (~655,361 + halo cols/rank)
)


def _fwd_speed_master(numerics_mode: str) -> bool:
    raw = os.environ.get("GPUWM_FWD_SPEED", "").strip().lower()
    if raw in _ON_VALS:
        if numerics_mode == "strict":
            raise ValueError("GPUWM_FWD_SPEED=1 is refused under strict numerics (--numerics strict)")
        return True
    return False


def require_proven_fwd_speed_shape(
    ncol: int, nlev: int, numerics_mode: str = "fast", nmesh: int | None = None
) -> None:
    """Admit every GFS v17 shape under GPUWM_FWD_SPEED=1; only strict numerics is refused.

    The measured shapes (docs/gfs-v17.md) are documentation, not an admission list: a
    shape that is not among them runs, with one log line saying so. A shape whose
    memory does not fit stops with the allocator's out-of-memory error.
    """
    if not _fwd_speed_master(numerics_mode):
        return
    nc, nl = int(ncol), int(nlev)
    nm = None if nmesh is None else int(nmesh)
    if (nc, nl) in PROVEN_FWD_SPEED_COLUMN_SHAPES and (nm is None or nm == nc):
        return
    if nm is not None:
        for p_nmesh, p_nlev, lo, hi in PROVEN_FWD_SPEED_PARTITIONED_SHAPES:
            if nm == p_nmesh and nl == p_nlev and lo <= nc <= hi:
                return
    key = (nc, nl, nm)
    if key not in _UNMEASURED_SHAPES_NOTED:
        _UNMEASURED_SHAPES_NOTED.add(key)
        import sys

        print(
            f"woof: GPUWM_FWD_SPEED=1 on GFS v17 shape ncol={nc}, nlev={nl}, nmesh={nm}: "
            "this shape is not among the measured ones (docs/gfs-v17.md); running it",
            file=sys.stderr,
            flush=True,
        )


_UNMEASURED_SHAPES_NOTED: set[tuple[int, int, int | None]] = set()


def fp32_pool_enabled(numerics_mode: str) -> bool:
    """Return True iff fast-mode FP32 pool is enabled (WOOF_GFS_V17_FP32_POOL=1 or GPUWM_FWD_SPEED=1; refused in strict)."""
    fwd_on = _fwd_speed_master(numerics_mode)
    raw = os.environ.get("WOOF_GFS_V17_FP32_POOL", "").strip().lower()
    if raw in _ON_VALS:
        if numerics_mode == "strict":
            raise ValueError("WOOF_GFS_V17_FP32_POOL=1 is refused under strict numerics (--numerics strict)")
        return True
    if raw in _OFF_VALS:
        return False
    return fwd_on


def fast_forward_enabled(numerics_mode: str) -> bool:
    """Return True iff opt-in fast GFS v17 forward physics is enabled (WOOF_GFS_V17_FAST_FORWARD=1 or GPUWM_FWD_SPEED=1; refused in strict)."""
    fwd_on = _fwd_speed_master(numerics_mode)
    raw = os.environ.get("WOOF_GFS_V17_FAST_FORWARD", "").strip().lower()
    if raw in _ON_VALS:
        if numerics_mode == "strict":
            raise ValueError("WOOF_GFS_V17_FAST_FORWARD=1 is refused under strict numerics (--numerics strict)")
        return True
    if raw in _OFF_VALS:
        return False
    return fwd_on
