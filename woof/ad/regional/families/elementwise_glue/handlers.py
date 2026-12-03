# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's own elementwise kernels (physics.py, moist.py, dycore.py).
# Lineage of the forward code: this repository's own code (Apache-2.0).
"""Exact Reverse-Mode Adjoints (VJP) and Tangent-Linear (JVP) for ALL 9 CuPy ElementwiseKernels
in WOOF-ArWen Regional (gpuwm 3.0.x).

Exports:
  - HANDLERS: dict[str, Callable] mapping name -> bwd(meta_launch, pre_args, cotangents_out, grads_in)
  - JVP_HANDLERS: dict[str, Callable] mapping name -> jvp(meta_launch, pre_args, tangents_in) -> dict[int, cp.ndarray]

"""
from __future__ import annotations

import cupy as cp

from woof.ad.regional.recorder import det_sum_axis

import numpy as np

_FUSED_EW_SRC = r"""
extern "C" __global__
void update_scalar_bwd_fused(
    const float* __restrict__ q0,
    const float* __restrict__ tend,
    const float* __restrict__ c1h,
    const float* __restrict__ c2h,
    const float* __restrict__ mu0,
    const float* __restrict__ mu,
    const float* __restrict__ msft,
    const float* __restrict__ physics,
    const float* __restrict__ fixed_arr,
    const double* __restrict__ d_q,
    double* __restrict__ g_q0,
    double* __restrict__ g_tend,
    double* __restrict__ g_phys,
    double* __restrict__ g_fixed,
    double* __restrict__ g_mu0,
    double* __restrict__ g_mu,
    double dt_eff,
    int nz, int ny, int nx,
    int has_msf, int has_phys, int has_fixed, int clamp)
{
    int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int st = ny * nx;
    if (col >= st) return;

    double mu0_c = (double)mu0[col];
    double mu_c  = (double)mu[col];
    double msf_c = has_msf ? (double)msft[col] : 1.0;
    double sum_mu0 = 0.0;
    double sum_mu  = 0.0;

    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * (size_t)st + (size_t)col;
        double dq = d_q[idx];
        if (dq == 0.0) continue;
        double c1 = (double)c1h[k];
        double c2 = (double)c2h[k];
        double chm0 = c1 * mu0_c + c2;
        double chm  = c1 * mu_c  + c2;
        double inv_chm = 1.0 / chm;
        double q0_v = (double)q0[idx];
        double t = (double)tend[idx];
        if (has_msf) t *= msf_c;
        if (has_phys) t += (double)physics[idx];
        if (has_fixed) t += (double)fixed_arr[idx];
        double v = (chm0 * q0_v + dt_eff * t) * inv_chm;
        double dv = (clamp && !(v > 0.0)) ? 0.0 : dq;

        if (g_q0) g_q0[idx] += dv * chm0 * inv_chm;
        double dt_v = dv * (dt_eff * inv_chm);
        if (g_tend) g_tend[idx] += has_msf ? (dt_v * msf_c) : dt_v;
        if (g_phys) g_phys[idx] += dt_v;
        if (g_fixed) g_fixed[idx] += dt_v;
        sum_mu0 += dv * q0_v * c1 * inv_chm;
        sum_mu  += -dv * v * c1 * inv_chm;
    }
    if (g_mu0) g_mu0[col] += sum_mu0;
    if (g_mu)  g_mu[col]  += sum_mu;
}

extern "C" __global__
void couple_momentum_bwd_fused(
    const float* __restrict__ wind,
    const float* __restrict__ c1h,
    const float* __restrict__ c2h,
    const float* __restrict__ muface,
    const float* __restrict__ msf,
    const double* __restrict__ d_flux,
    double* __restrict__ g_wind,
    double* __restrict__ g_muface,
    int nz, int st,
    int has_msf, int msf_mul)
{
    int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (col >= st) return;

    double mu_c = (double)muface[col];
    double msf_c = has_msf ? (double)msf[col] : 1.0;
    double inv_msf = (has_msf && !msf_mul) ? (1.0 / msf_c) : msf_c;
    double sum_mu = 0.0;

    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * (size_t)st + (size_t)col;
        double dv = d_flux[idx];
        if (has_msf) dv = msf_mul ? (dv * msf_c) : (dv * inv_msf);
        double c1 = (double)c1h[k];
        double c2 = (double)c2h[k];
        double chm = c1 * mu_c + c2;
        if (g_wind) g_wind[idx] += dv * chm;
        sum_mu += dv * (double)wind[idx] * c1;
    }
    if (g_muface) g_muface[col] += sum_mu;
}

extern "C" __global__
void pd_fold_sources_bwd_fused(
    const float* __restrict__ chm0,
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const double* __restrict__ d_out,
    double* __restrict__ g_q0,
    double* __restrict__ g_chm0,
    double* __restrict__ g_s0,
    double* __restrict__ g_s1,
    double* __restrict__ g_s2,
    double dt,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    double d64 = d_out[idx];
    double inv_c = 1.0 / (double)chm0[idx];
    if (g_q0) g_q0[idx] += d64;
    double dt_invc = d64 * (dt * inv_c);
    double sum_s = 0.0;
    if (s0) { sum_s += (double)s0[idx]; if (g_s0) g_s0[idx] += dt_invc; }
    if (s1) { sum_s += (double)s1[idx]; if (g_s1) g_s1[idx] += dt_invc; }
    if (s2) { sum_s += (double)s2[idx]; if (g_s2) g_s2[idx] += dt_invc; }
    if (g_chm0) g_chm0[idx] += -d64 * (dt * sum_s) * inv_c * inv_c;
}
"""

_FUSED_EW_MOD = None


def _get_fused_ew_mod():
    global _FUSED_EW_MOD
    if _FUSED_EW_MOD is None:
        _FUSED_EW_MOD = cp.RawModule(code=_FUSED_EW_SRC, options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"))
        _FUSED_EW_MOD.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.ad.regional:elementwise_glue_fused", source=_FUSED_EW_SRC,
                      options=("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1"), module=_FUSED_EW_MOD)
    return _FUSED_EW_MOD


def _f64_grad_ptr(grads_in: dict, idx: int, expected_size: int):
    if idx not in grads_in:
        return 0, True
    g = grads_in[idx]
    if g is None:
        return 0, True
    if g.dtype == cp.float64 and g.flags.c_contiguous and g.size == expected_size:
        return int(g.data.ptr), True
    return 0, False



def _add_grad(grads_in: dict, idx: int, val: cp.ndarray):
    if idx not in grads_in or grads_in[idx] is None:
        return
    g = grads_in[idx]
    if val.shape != g.shape:
        while val.ndim > g.ndim:
            val = det_sum_axis(val, axis=0)
        for ax, (vs, gs) in enumerate(zip(val.shape, g.shape)):
            if gs == 1 and vs > 1:
                val = det_sum_axis(val, axis=ax, keepdims=True)
    g += val.astype(g.dtype, copy=False)


def _tan_or_zero(tangents_in: dict, idx: int, ref: cp.ndarray) -> cp.ndarray:
    t = tangents_in.get(idx)
    if t is None:
        return cp.zeros(ref.shape, dtype=cp.float64)
    return t.astype(cp.float64, copy=False)


def _param_names(meta_launch: dict) -> list[str]:
    in_p = meta_launch.get("in_params", "")
    out_p = meta_launch.get("out_params", "")
    names = []
    for part in (in_p, out_p):
        for tok in part.split(","):
            tok = tok.strip()
            if tok:
                names.append(tok.split()[-1])
    return names


# ---------------------------------------------------------------------------
# 1. gpuwm_phy_prep_mass_*
# ---------------------------------------------------------------------------
def bwd_phy_prep_mass(meta_launch, pre_args, cotangents_out, grads_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    sp_indices = [i for i, nm in enumerate(names) if nm.startswith("sp_")]

    theta = pre_args[idx_of["theta"]].astype(cp.float64)
    exner = pre_args[idx_of["exner"]].astype(cp.float64)
    mu = pre_args[idx_of["mu"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64)
    dnw = pre_args[idx_of["dnw"]].astype(cp.float64)
    qv_rho = pre_args[idx_of["qv_rho"]].astype(cp.float64)
    alt = pre_args[idx_of["alt"]].astype(cp.float64)

    qtot = cp.zeros_like(theta)
    for si in sp_indices:
        qtot += pre_args[si].astype(cp.float64)
    chm = c1h * mu + c2h

    d_T = cotangents_out.get(idx_of["temperature"])
    d_qtot = cotangents_out.get(idx_of["qtot"])
    d_layer = cotangents_out.get(idx_of["layer"])
    d_rho = cotangents_out.get(idx_of["rho"])

    if d_T is not None:
        dT64 = d_T.astype(cp.float64)
        _add_grad(grads_in, idx_of["theta"], dT64 * exner)
        _add_grad(grads_in, idx_of["exner"], dT64 * theta)

    d_q_eff = None
    if d_qtot is not None:
        d_q_eff = d_qtot.astype(cp.float64).copy()
    if d_layer is not None:
        dL64 = d_layer.astype(cp.float64)
        term_q = dL64 * chm * dnw
        d_q_eff = term_q if d_q_eff is None else (d_q_eff + term_q)
        _add_grad(grads_in, idx_of["mu"], dL64 * (1.0 + qtot) * dnw * c1h)

    if d_q_eff is not None:
        for si in sp_indices:
            _add_grad(grads_in, si, d_q_eff)

    if d_rho is not None:
        dR64 = d_rho.astype(cp.float64)
        inv_alt = 1.0 / alt
        _add_grad(grads_in, idx_of["qv_rho"], dR64 * inv_alt)
        _add_grad(grads_in, idx_of["alt"], -dR64 * (1.0 + qv_rho) * inv_alt * inv_alt)


def jvp_phy_prep_mass(meta_launch, pre_args, tangents_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    sp_indices = [i for i, nm in enumerate(names) if nm.startswith("sp_")]

    theta = pre_args[idx_of["theta"]].astype(cp.float64)
    exner = pre_args[idx_of["exner"]].astype(cp.float64)
    mu = pre_args[idx_of["mu"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64)
    dnw = pre_args[idx_of["dnw"]].astype(cp.float64)
    qv_rho = pre_args[idx_of["qv_rho"]].astype(cp.float64)
    alt = pre_args[idx_of["alt"]].astype(cp.float64)

    d_theta = _tan_or_zero(tangents_in, idx_of["theta"], theta)
    d_exner = _tan_or_zero(tangents_in, idx_of["exner"], exner)
    d_mu = _tan_or_zero(tangents_in, idx_of["mu"], mu)
    d_qv_rho = _tan_or_zero(tangents_in, idx_of["qv_rho"], qv_rho)
    d_alt = _tan_or_zero(tangents_in, idx_of["alt"], alt)

    qtot = cp.zeros_like(theta)
    d_qtot = cp.zeros_like(theta)
    for si in sp_indices:
        qtot += pre_args[si].astype(cp.float64)
        d_qtot += _tan_or_zero(tangents_in, si, pre_args[si])

    chm = c1h * mu + c2h
    d_chm = c1h * d_mu
    inv_alt = 1.0 / alt

    d_T = d_theta * exner + theta * d_exner
    d_layer = (d_chm * (1.0 + qtot) + chm * d_qtot) * dnw
    d_rho = d_qv_rho * inv_alt - (1.0 + qv_rho) * inv_alt * inv_alt * d_alt

    return {
        idx_of["temperature"]: d_T,
        idx_of["qtot"]: d_qtot,
        idx_of["layer"]: d_layer,
        idx_of["rho"]: d_rho,
    }


# ---------------------------------------------------------------------------
# 2. gpuwm_phy_prep_column
# ---------------------------------------------------------------------------
def bwd_phy_prep_column(meta_launch, pre_args, cotangents_out, grads_in):
    layer = pre_args[0]
    nz = int(pre_args[2])
    ny = int(pre_args[3])
    nx = int(pre_args[4])
    d_pint = cotangents_out.get(5)
    d_pres = cotangents_out.get(6)

    d_p = cp.zeros((nz + 1, ny, nx), dtype=cp.float64)
    if d_pint is not None:
        d_p += d_pint.astype(cp.float64).reshape(nz + 1, ny, nx)
    if d_pres is not None:
        dp64 = d_pres.astype(cp.float64).reshape(nz, ny, nx)
        d_p[:-1] += 0.5 * dp64
        d_p[1:] += 0.5 * dp64

    d_layer = -cp.cumsum(d_p[:-1], axis=0)
    _add_grad(grads_in, 0, d_layer.reshape(layer.shape))


def jvp_phy_prep_column(meta_launch, pre_args, tangents_in):
    layer = pre_args[0]
    nz = int(pre_args[2])
    ny = int(pre_args[3])
    nx = int(pre_args[4])
    d_layer = _tan_or_zero(tangents_in, 0, layer).reshape(nz, ny, nx)

    # Forward: pint[nz] = ptop; for k=nz-1..0: pint[k] = pint[k+1] - layer[k]
    d_pint = cp.zeros((nz + 1, ny, nx), dtype=cp.float64)
    d_pint[:-1] = -cp.cumsum(d_layer[::-1], axis=0)[::-1]
    d_pres = 0.5 * (d_pint[:-1] + d_pint[1:])
    return {
        5: d_pint.reshape(pre_args[5].shape),
        6: d_pres.reshape(pre_args[6].shape),
    }


# ---------------------------------------------------------------------------
# 3. gpuwm_compose_pbl_radiation_cumulus
# ---------------------------------------------------------------------------
def bwd_compose_pbl_rad_cu(meta_launch, pre_args, cotangents_out, grads_in):
    d_out = cotangents_out.get(3)
    if d_out is None:
        return
    d64 = d_out.astype(cp.float64)
    _add_grad(grads_in, 0, d64)
    _add_grad(grads_in, 1, d64)
    _add_grad(grads_in, 2, d64)


def jvp_compose_pbl_rad_cu(meta_launch, pre_args, tangents_in):
    out = pre_args[3]
    d0 = _tan_or_zero(tangents_in, 0, pre_args[0])
    d1 = _tan_or_zero(tangents_in, 1, pre_args[1])
    d2 = _tan_or_zero(tangents_in, 2, pre_args[2])
    return {3: (d0 + d1 + d2).reshape(out.shape)}


# ---------------------------------------------------------------------------
# 4. gpuwm_couple_momentum
# ---------------------------------------------------------------------------
def bwd_couple_momentum(meta_launch, pre_args, cotangents_out, grads_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    d_flux = cotangents_out.get(idx_of["flux"])
    if d_flux is None:
        return
    wind_r = pre_args[idx_of["wind"]]
    c1h_r = pre_args[idx_of["c1h"]]
    c2h_r = pre_args[idx_of["c2h"]]
    mu_r = pre_args[idx_of["muface"]]
    has_msf = "msf" in idx_of
    msf_r = pre_args[idx_of["msf"]] if has_msf else None
    if (wind_r.ndim == 3 and wind_r.dtype == cp.float32 and wind_r.flags.c_contiguous
            and c1h_r.dtype == cp.float32 and c1h_r.flags.c_contiguous
            and c2h_r.dtype == cp.float32 and c2h_r.flags.c_contiguous
            and mu_r.dtype == cp.float32 and mu_r.flags.c_contiguous
            and (not has_msf or (msf_r.dtype == cp.float32 and msf_r.flags.c_contiguous))):
        nz = int(wind_r.shape[0])
        st = int(wind_r.shape[1]) * int(wind_r.shape[2])
        gw_ptr, ok_w = _f64_grad_ptr(grads_in, idx_of["wind"], nz * st)
        gm_ptr, ok_m = _f64_grad_ptr(grads_in, idx_of["muface"], st)
        if ok_w and ok_m and c1h_r.size == nz and c2h_r.size == nz and mu_r.size == st and (not has_msf or msf_r.size == st):
            df64 = d_flux if (d_flux.dtype == cp.float64 and d_flux.flags.c_contiguous) else cp.ascontiguousarray(d_flux, dtype=cp.float64)
            msf_mul = 1 if (has_msf and "__fmul_rn(v, msf" in meta_launch.get("body", "")) else 0
            _get_fused_ew_mod().get_function("couple_momentum_bwd_fused")(
                ((st + 255) // 256,), (256,),
                (
                    wind_r, c1h_r, c2h_r, mu_r,
                    np.uint64(int(msf_r.data.ptr) if has_msf else 0),
                    df64,
                    np.uint64(gw_ptr), np.uint64(gm_ptr),
                    np.int32(nz), np.int32(st),
                    np.int32(1 if has_msf else 0), np.int32(msf_mul),
                ),
            )
            return
    wind = wind_r.astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64)
    muface = pre_args[idx_of["muface"]].astype(cp.float64)
    d_flux = cotangents_out.get(idx_of["flux"])
    if d_flux is None:
        return
    d_v = d_flux.astype(cp.float64)
    if "msf" in idx_of:
        msf = pre_args[idx_of["msf"]].astype(cp.float64)
        body = meta_launch.get("body", "")
        msf_b = msf.reshape((1,) + wind.shape[1:])
        if "__fmul_rn(v, msf" in body:
            d_v = d_v * msf_b
        else:
            d_v = d_v / msf_b
    c1h_b = c1h.reshape(-1, 1, 1)
    c2h_b = c2h.reshape(-1, 1, 1)
    mu_b = muface.reshape((1,) + wind.shape[1:])
    chm = c1h_b * mu_b + c2h_b
    _add_grad(grads_in, idx_of["wind"], d_v * chm)
    _add_grad(grads_in, idx_of["muface"], det_sum_axis(d_v * wind * c1h_b, axis=0).reshape(pre_args[idx_of["muface"]].shape))


def jvp_couple_momentum(meta_launch, pre_args, tangents_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    wind = pre_args[idx_of["wind"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64)
    muface = pre_args[idx_of["muface"]].astype(cp.float64)

    d_wind = _tan_or_zero(tangents_in, idx_of["wind"], wind)
    d_muface = _tan_or_zero(tangents_in, idx_of["muface"], muface)
    c1h_b = c1h.reshape(-1, 1, 1)
    c2h_b = c2h.reshape(-1, 1, 1)
    mu_b = muface.reshape((1,) + wind.shape[1:])
    d_mu_b = d_muface.reshape((1,) + wind.shape[1:])
    chm = c1h_b * mu_b + c2h_b
    d_v = d_wind * chm + wind * (c1h_b * d_mu_b)
    if "msf" in idx_of:
        msf = pre_args[idx_of["msf"]].astype(cp.float64)
        body = meta_launch.get("body", "")
        msf_b = msf.reshape((1,) + wind.shape[1:])
        if "__fmul_rn(v, msf" in body:
            d_v = d_v * msf_b
        else:
            d_v = d_v / msf_b
    return {idx_of["flux"]: d_v.reshape(pre_args[idx_of["flux"]].shape)}


# ---------------------------------------------------------------------------
# 5. gpuwm_omega_column_scan
# ---------------------------------------------------------------------------
def bwd_omega_column_scan(meta_launch, pre_args, cotangents_out, grads_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    dnw = pre_args[idx_of["dnw"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    rdx = float(pre_args[idx_of["rdx"]])
    rdy = float(pre_args[idx_of["rdy"]])
    nz = int(pre_args[idx_of["nz"]])
    ny = int(pre_args[idx_of["ny"]])
    nx = int(pre_args[idx_of["nx"]])
    d_ww_raw = cotangents_out.get(idx_of["ww"])
    if d_ww_raw is None:
        return
    d_ww = d_ww_raw.astype(cp.float64).reshape(nz + 1, ny, nx)

    adj_w = cp.zeros((nz, ny, nx), dtype=cp.float64)
    if nz > 1:
        adj_w[:-1] = cp.cumsum(d_ww[nz - 1:0:-1], axis=0)[::-1]

    d_dmdt = det_sum_axis(-adj_w * (dnw * c1h)[:, None, None], axis=0)
    d_divv = -adj_w + d_dmdt[None, :, :]

    weight = dnw[:, None, None]
    if "msft" in idx_of:
        msft = pre_args[idx_of["msft"]].astype(cp.float64).reshape(1, ny, nx)
        weight = weight * msft
    g = d_divv * weight

    ru_shape = pre_args[idx_of["ru"]].shape
    rv_shape = pre_args[idx_of["rv"]].shape
    d_ru = cp.zeros((nz, ny, nx + 1), dtype=cp.float64)
    d_ru[:, :, 1:] += rdx * g
    d_ru[:, :, :-1] -= rdx * g
    _add_grad(grads_in, idx_of["ru"], d_ru.reshape(ru_shape))

    d_rv = cp.zeros((nz, ny + 1, nx), dtype=cp.float64)
    d_rv[:, 1:, :] += rdy * g
    d_rv[:, :-1, :] -= rdy * g
    _add_grad(grads_in, idx_of["rv"], d_rv.reshape(rv_shape))


def jvp_omega_column_scan(meta_launch, pre_args, tangents_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    dnw = pre_args[idx_of["dnw"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64)
    rdx = float(pre_args[idx_of["rdx"]])
    rdy = float(pre_args[idx_of["rdy"]])
    nz = int(pre_args[idx_of["nz"]])
    ny = int(pre_args[idx_of["ny"]])
    nx = int(pre_args[idx_of["nx"]])

    d_ru = _tan_or_zero(tangents_in, idx_of["ru"], pre_args[idx_of["ru"]]).reshape(nz, ny, nx + 1)
    d_rv = _tan_or_zero(tangents_in, idx_of["rv"], pre_args[idx_of["rv"]]).reshape(nz, ny + 1, nx)

    weight = dnw[:, None, None]
    if "msft" in idx_of:
        msft = pre_args[idx_of["msft"]].astype(cp.float64).reshape(1, ny, nx)
        weight = weight * msft

    d_divv = weight * (rdx * (d_ru[:, :, 1:] - d_ru[:, :, :-1]) + rdy * (d_rv[:, 1:, :] - d_rv[:, :-1, :]))
    d_dmdt = det_sum_axis(d_divv, axis=0)
    d_ww = cp.zeros((nz + 1, ny, nx), dtype=cp.float64)
    if nz > 1:
        step_inc = -(dnw * c1h)[:, None, None] * d_dmdt[None, :, :] - d_divv
        d_ww[1:nz] = cp.cumsum(step_inc[:-1], axis=0)
    return {idx_of["ww"]: d_ww.reshape(pre_args[idx_of["ww"]].shape)}


# ---------------------------------------------------------------------------
# 6. gpuwm_update_scalar
# ---------------------------------------------------------------------------
def bwd_update_scalar(meta_launch, pre_args, cotangents_out, grads_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    d_q = cotangents_out.get(idx_of["q"])
    if d_q is None:
        return
    q0_r = pre_args[idx_of["q0"]]
    tend_r = pre_args[idx_of["tend"]]
    c1h_r = pre_args[idx_of["c1h"]]
    c2h_r = pre_args[idx_of["c2h"]]
    mu0_r = pre_args[idx_of["mu0"]]
    mu_r = pre_args[idx_of["mu"]]
    has_msf = "msft" in idx_of
    has_phys = "physics" in idx_of
    has_fixed = "fixed" in idx_of
    msft_r = pre_args[idx_of["msft"]] if has_msf else None
    phys_r = pre_args[idx_of["physics"]] if has_phys else None
    fixed_r = pre_args[idx_of["fixed"]] if has_fixed else None
    if (q0_r.ndim == 3 and q0_r.dtype == cp.float32 and q0_r.flags.c_contiguous
            and tend_r.dtype == cp.float32 and tend_r.flags.c_contiguous and tend_r.shape == q0_r.shape
            and c1h_r.dtype == cp.float32 and c1h_r.flags.c_contiguous
            and c2h_r.dtype == cp.float32 and c2h_r.flags.c_contiguous
            and mu0_r.dtype == cp.float32 and mu0_r.flags.c_contiguous
            and mu_r.dtype == cp.float32 and mu_r.flags.c_contiguous
            and (not has_msf or (msft_r.dtype == cp.float32 and msft_r.flags.c_contiguous))
            and (not has_phys or (phys_r.dtype == cp.float32 and phys_r.flags.c_contiguous and phys_r.shape == q0_r.shape))
            and (not has_fixed or (fixed_r.dtype == cp.float32 and fixed_r.flags.c_contiguous and fixed_r.shape == q0_r.shape))):
        nz, ny, nx = int(q0_r.shape[0]), int(q0_r.shape[1]), int(q0_r.shape[2])
        st = ny * nx
        n3 = nz * st
        gq0_p, ok0 = _f64_grad_ptr(grads_in, idx_of["q0"], n3)
        gt_p, ok1 = _f64_grad_ptr(grads_in, idx_of["tend"], n3)
        gp_p, ok2 = _f64_grad_ptr(grads_in, idx_of["physics"], n3) if has_phys else (0, True)
        gf_p, ok3 = _f64_grad_ptr(grads_in, idx_of["fixed"], n3) if has_fixed else (0, True)
        gm0_p, ok4 = _f64_grad_ptr(grads_in, idx_of["mu0"], st)
        gm_p, ok5 = _f64_grad_ptr(grads_in, idx_of["mu"], st)
        if (ok0 and ok1 and ok2 and ok3 and ok4 and ok5
                and c1h_r.size == nz and c2h_r.size == nz and mu0_r.size == st and mu_r.size == st
                and (not has_msf or msft_r.size == st)):
            dq64 = d_q if (d_q.dtype == cp.float64 and d_q.flags.c_contiguous) else cp.ascontiguousarray(d_q, dtype=cp.float64)
            body = meta_launch.get("body", "")
            clamp = 1 if (("max(v, T(0))" in body) or meta_launch.get("clamp", False)) else 0
            _get_fused_ew_mod().get_function("update_scalar_bwd_fused")(
                ((st + 255) // 256,), (256,),
                (
                    q0_r, tend_r, c1h_r, c2h_r, mu0_r, mu_r,
                    np.uint64(int(msft_r.data.ptr) if has_msf else 0),
                    np.uint64(int(phys_r.data.ptr) if has_phys else 0),
                    np.uint64(int(fixed_r.data.ptr) if has_fixed else 0),
                    dq64,
                    np.uint64(gq0_p), np.uint64(gt_p), np.uint64(gp_p), np.uint64(gf_p),
                    np.uint64(gm0_p), np.uint64(gm_p),
                    np.float64(pre_args[idx_of["dt_eff"]]),
                    np.int32(nz), np.int32(ny), np.int32(nx),
                    np.int32(1 if has_msf else 0), np.int32(1 if has_phys else 0),
                    np.int32(1 if has_fixed else 0), np.int32(clamp),
                ),
            )
            return
    q0 = q0_r.astype(cp.float64)
    tend = pre_args[idx_of["tend"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64).reshape(-1, 1, 1)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64).reshape(-1, 1, 1)
    nz, ny, nx = q0.shape
    mu0 = pre_args[idx_of["mu0"]].astype(cp.float64).reshape(1, ny, nx)
    mu = pre_args[idx_of["mu"]].astype(cp.float64).reshape(1, ny, nx)
    dt_eff = float(pre_args[idx_of["dt_eff"]])
    d_q = cotangents_out.get(idx_of["q"])
    if d_q is None:
        return

    t = tend.copy()
    has_msf = "msft" in idx_of
    if has_msf:
        msft = pre_args[idx_of["msft"]].astype(cp.float64).reshape(1, ny, nx)
        t = t * msft
    if "physics" in idx_of:
        t = t + pre_args[idx_of["physics"]].astype(cp.float64)
    if "fixed" in idx_of:
        t = t + pre_args[idx_of["fixed"]].astype(cp.float64)

    chm0 = c1h * mu0 + c2h
    chm = c1h * mu + c2h
    v = (chm0 * q0 + dt_eff * t) / chm

    body = meta_launch.get("body", "")
    clamp = ("max(v, T(0))" in body) or meta_launch.get("clamp", False)
    d_v = d_q.astype(cp.float64)
    if clamp:
        d_v = cp.where(v > 0.0, d_v, 0.0)

    inv_chm = 1.0 / chm
    _add_grad(grads_in, idx_of["q0"], d_v * chm0 * inv_chm)
    d_t = d_v * (dt_eff * inv_chm)
    if has_msf:
        _add_grad(grads_in, idx_of["tend"], d_t * msft)
    else:
        _add_grad(grads_in, idx_of["tend"], d_t)
    if "physics" in idx_of:
        _add_grad(grads_in, idx_of["physics"], d_t)
    if "fixed" in idx_of:
        _add_grad(grads_in, idx_of["fixed"], d_t)
    _add_grad(grads_in, idx_of["mu0"], det_sum_axis(d_v * q0 * c1h * inv_chm, axis=0).reshape(pre_args[idx_of["mu0"]].shape))
    _add_grad(grads_in, idx_of["mu"], det_sum_axis(-d_v * v * c1h * inv_chm, axis=0).reshape(pre_args[idx_of["mu"]].shape))


def jvp_update_scalar(meta_launch, pre_args, tangents_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    q0 = pre_args[idx_of["q0"]].astype(cp.float64)
    tend = pre_args[idx_of["tend"]].astype(cp.float64)
    c1h = pre_args[idx_of["c1h"]].astype(cp.float64).reshape(-1, 1, 1)
    c2h = pre_args[idx_of["c2h"]].astype(cp.float64).reshape(-1, 1, 1)
    nz, ny, nx = q0.shape
    mu0 = pre_args[idx_of["mu0"]].astype(cp.float64).reshape(1, ny, nx)
    mu = pre_args[idx_of["mu"]].astype(cp.float64).reshape(1, ny, nx)
    dt_eff = float(pre_args[idx_of["dt_eff"]])

    d_q0 = _tan_or_zero(tangents_in, idx_of["q0"], q0)
    d_tend = _tan_or_zero(tangents_in, idx_of["tend"], tend)
    d_mu0 = _tan_or_zero(tangents_in, idx_of["mu0"], pre_args[idx_of["mu0"]]).reshape(1, ny, nx)
    d_mu = _tan_or_zero(tangents_in, idx_of["mu"], pre_args[idx_of["mu"]]).reshape(1, ny, nx)

    t = tend.copy()
    d_t = d_tend.copy()
    if "msft" in idx_of:
        msft = pre_args[idx_of["msft"]].astype(cp.float64).reshape(1, ny, nx)
        t = t * msft
        d_t = d_t * msft
    if "physics" in idx_of:
        t = t + pre_args[idx_of["physics"]].astype(cp.float64)
        d_t = d_t + _tan_or_zero(tangents_in, idx_of["physics"], pre_args[idx_of["physics"]])
    if "fixed" in idx_of:
        t = t + pre_args[idx_of["fixed"]].astype(cp.float64)
        d_t = d_t + _tan_or_zero(tangents_in, idx_of["fixed"], pre_args[idx_of["fixed"]])

    chm0 = c1h * mu0 + c2h
    chm = c1h * mu + c2h
    d_chm0 = c1h * d_mu0
    d_chm = c1h * d_mu
    inv_chm = 1.0 / chm
    v = (chm0 * q0 + dt_eff * t) * inv_chm
    d_v = (d_chm0 * q0 + chm0 * d_q0 + dt_eff * d_t - v * d_chm) * inv_chm

    body = meta_launch.get("body", "")
    clamp = ("max(v, T(0))" in body) or meta_launch.get("clamp", False)
    if clamp:
        d_v = cp.where(v > 0.0, d_v, 0.0)
    return {idx_of["q"]: d_v.reshape(pre_args[idx_of["q"]].shape)}


# ---------------------------------------------------------------------------
# 7-9. gpuwm_pd_fold_sources_{1,2,3}
# ---------------------------------------------------------------------------
def bwd_pd_fold_sources(meta_launch, pre_args, cotangents_out, grads_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    s_indices = [i for i, nm in enumerate(names) if nm.startswith("s") and nm[1:].isdigit()]
    d_out = cotangents_out.get(idx_of["out"])
    if d_out is None:
        return
    chm0_r = pre_args[idx_of["chm0"]]
    if (len(s_indices) <= 3 and chm0_r.dtype == cp.float32 and chm0_r.flags.c_contiguous
            and all(pre_args[si].dtype == cp.float32 and pre_args[si].flags.c_contiguous and pre_args[si].size == chm0_r.size for si in s_indices)):
        n = int(chm0_r.size)
        gq0_p, ok0 = _f64_grad_ptr(grads_in, idx_of["q0"], n)
        gc_p, ok1 = _f64_grad_ptr(grads_in, idx_of["chm0"], n)
        s_ptrs = [int(pre_args[si].data.ptr) for si in s_indices] + [0] * (3 - len(s_indices))
        gs_res = [_f64_grad_ptr(grads_in, si, n) for si in s_indices]
        if ok0 and ok1 and all(ok for _, ok in gs_res) and d_out.size == n:
            gs_ptrs = [p for p, _ in gs_res] + [0] * (3 - len(s_indices))
            d64 = d_out if (d_out.dtype == cp.float64 and d_out.flags.c_contiguous) else cp.ascontiguousarray(d_out, dtype=cp.float64)
            _get_fused_ew_mod().get_function("pd_fold_sources_bwd_fused")(
                ((n + 255) // 256,), (256,),
                (
                    chm0_r,
                    np.uint64(s_ptrs[0]), np.uint64(s_ptrs[1]), np.uint64(s_ptrs[2]),
                    d64,
                    np.uint64(gq0_p), np.uint64(gc_p),
                    np.uint64(gs_ptrs[0]), np.uint64(gs_ptrs[1]), np.uint64(gs_ptrs[2]),
                    np.float64(pre_args[idx_of["dt"]]),
                    np.uint64(n),
                ),
            )
            return
    chm0 = chm0_r.astype(cp.float64)
    dt = float(pre_args[idx_of["dt"]])
    d_out = cotangents_out.get(idx_of["out"])
    if d_out is None:
        return
    d64 = d_out.astype(cp.float64)
    inv_c = 1.0 / chm0
    _add_grad(grads_in, idx_of["q0"], d64)
    sum_s = cp.zeros_like(chm0)
    for si in s_indices:
        _add_grad(grads_in, si, d64 * (dt * inv_c))
        sum_s += pre_args[si].astype(cp.float64)
    _add_grad(grads_in, idx_of["chm0"], -d64 * (dt * sum_s) * inv_c * inv_c)


def jvp_pd_fold_sources(meta_launch, pre_args, tangents_in):
    names = _param_names(meta_launch)
    idx_of = {nm: i for i, nm in enumerate(names)}
    s_indices = [i for i, nm in enumerate(names) if nm.startswith("s") and nm[1:].isdigit()]
    chm0 = pre_args[idx_of["chm0"]].astype(cp.float64)
    d_chm0 = _tan_or_zero(tangents_in, idx_of["chm0"], chm0)
    d_q0 = _tan_or_zero(tangents_in, idx_of["q0"], pre_args[idx_of["q0"]])
    dt = float(pre_args[idx_of["dt"]])
    inv_c = 1.0 / chm0
    sum_s = cp.zeros_like(chm0)
    d_sum_s = cp.zeros_like(chm0)
    for si in s_indices:
        sum_s += pre_args[si].astype(cp.float64)
        d_sum_s += _tan_or_zero(tangents_in, si, pre_args[si])
    d_out = d_q0 + dt * (d_sum_s * inv_c - sum_s * inv_c * inv_c * d_chm0)
    return {idx_of["out"]: d_out.reshape(pre_args[idx_of["out"]].shape)}


HANDLERS = {
    "gpuwm_phy_prep_mass_qv_qc_qr_qi_qs_qg": bwd_phy_prep_mass,
    "gpuwm_phy_prep_column": bwd_phy_prep_column,
    "gpuwm_compose_pbl_radiation_cumulus": bwd_compose_pbl_rad_cu,
    "gpuwm_couple_momentum": bwd_couple_momentum,
    "gpuwm_omega_column_scan": bwd_omega_column_scan,
    "gpuwm_update_scalar": bwd_update_scalar,
    "gpuwm_pd_fold_sources_1": bwd_pd_fold_sources,
    "gpuwm_pd_fold_sources_2": bwd_pd_fold_sources,
    "gpuwm_pd_fold_sources_3": bwd_pd_fold_sources,
}

JVP_HANDLERS = {
    "gpuwm_phy_prep_mass_qv_qc_qr_qi_qs_qg": jvp_phy_prep_mass,
    "gpuwm_phy_prep_column": jvp_phy_prep_column,
    "gpuwm_compose_pbl_radiation_cumulus": jvp_compose_pbl_rad_cu,
    "gpuwm_couple_momentum": jvp_couple_momentum,
    "gpuwm_omega_column_scan": jvp_omega_column_scan,
    "gpuwm_update_scalar": jvp_update_scalar,
    "gpuwm_pd_fold_sources_1": jvp_pd_fold_sources,
    "gpuwm_pd_fold_sources_2": jvp_pd_fold_sources,
    "gpuwm_pd_fold_sources_3": jvp_pd_fold_sources,
}
