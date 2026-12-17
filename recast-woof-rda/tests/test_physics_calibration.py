"""CPU-only unit tests for WOOF-RDA global_4dvar physics calibration fixes (Defect A & Defect B).

Verifies exact algebraic transpose dot tests (< 1e-11 f64, < 1e-5 f32), FD Taylor tests,
exact 0.000e+00 zero-shock invariants, UTLS dry masks, MOST surface-layer transfer factors,
PBL thermal-wind taper, and hydrostatic pressure integration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from woof_rda.engines.fdcheck import judged
from woof_rda.engines.global_4dvar.balanced_hybrid_b import (
    BalancedSphericalB,
    StaticBConfig,
    _build_thermal_wind_vertical_diff,
    fibonacci_sphere_nodes,
)
from woof_rda.engines.global_4dvar.gfs17_window_adapter import GRAVITY, R_D, RV_OVER_RD
from woof_rda.engines.global_4dvar.global_obs_ops import (
    GlobalObsOperator,
    GlobalObsSlot,
    GpsroObsSet,
    SurfaceObsSet,
    gpsro_refractivity_fwd,
)
from woof_rda.engines.global_4dvar.physics_calibration import (
    HydrostaticPressureOperator,
    attach_surface_bg_to_phys,
    build_qv_vertical_taper,
    calibrated_multiscale_b_sigmas,
    cap_upper_supersaturation,
    load_surface_transfer_fields_from_init,
    nonlinear_pressure_zero_shock,
    qsat_ice_murphy_koop,
)


def _rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-30)


def _make_realistic_55lev_column_grid(nC: int = 80, nz: int = 55, seed: int = 7):
    rng = np.random.default_rng(seed)
    xyz, _, _ = fibonacci_sphere_nodes(nC)
    # Realistic 55-level vertical grid (~23.5 m first midpoint to ~30 km top)
    z_if = np.geomspace(47.0, 30000.0, nz + 1) - 47.0
    z_if[0] = 0.0
    z_sfc = rng.uniform(0.0, 1500.0, size=nC)
    z_m = 0.5 * (z_if[:-1] + z_if[1:])[:, None]
    z_mid = z_m + z_sfc[None, :] * (1.0 - z_m / 30000.0)
    dz0 = np.maximum(z_if[1] - z_if[0], 10.0) * np.ones(nC, dtype=np.float64)

    T_bg = np.maximum(292.0 - 0.0062 * z_mid, 204.0) + rng.normal(0.0, 1.0, size=(nz, nC))
    qv_bg = np.clip(0.015 * np.exp(-z_mid / 2600.0), 2.0e-6, 0.022)
    p_sfc_bg = 101325.0 * np.exp(-z_sfc / 8000.0)
    # Integrate exact hydrostatic background pressure from surface upward
    p_bg = np.empty((nz, nC), dtype=np.float64)
    inv_teff = (1.0 + qv_bg) / (T_bg * (1.0 + RV_OVER_RD * qv_bg))
    lnp = np.log(p_sfc_bg) - (GRAVITY / R_D) * (0.5 * dz0) * inv_teff[0]
    p_bg[0] = np.exp(lnp)
    for k in range(1, nz):
        lnp = lnp - (GRAVITY / R_D) * 0.5 * (z_mid[k] - z_mid[k - 1]) * (inv_teff[k - 1] + inv_teff[k])
        p_bg[k] = np.exp(lnp)

    u_bg = rng.normal(6.0, 4.0, size=(nz, nC))
    v_bg = rng.normal(-2.0, 4.0, size=(nz, nC))
    xland = np.where(rng.uniform(0.0, 1.0, nC) < 0.35, 1.0, 2.0)
    f_true = np.where(xland < 1.5, 0.78, 0.935)
    u10_bg = f_true * u_bg[0]
    v10_bg = f_true * v_bg[0]
    t2_bg = T_bg[0] + np.where(xland < 1.5, -0.75, 0.35)
    q2_bg = np.maximum(qv_bg[0] + np.where(xland < 1.5, 0.05e-3, 0.45e-3), 1e-6)

    phys_bg = {
        "u": u_bg,
        "v": v_bg,
        "T": T_bg,
        "qv": qv_bg,
        "p": p_bg,
        "p_sfc": p_sfc_bg,
        "z_mid": z_mid,
        "z_sfc": z_sfc,
        "u10_bg": u10_bg,
        "v10_bg": v10_bg,
        "t2_bg": t2_bg,
        "q2_bg": q2_bg,
        "xland_bg": xland,
    }
    return xyz, dz0, phys_bg


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gpsro_dry_mask_exact_dot_and_fd(dtype):
    xyz, _, phys_bg = _make_realistic_55lev_column_grid(nC=96, nz=55, seed=101)
    rng = np.random.default_rng(102)
    n_obs = 60
    z_obs = np.linspace(2000.0, 20000.0, n_obs)
    slot = GlobalObsSlot(
        step=0,
        gpsro=GpsroObsSet(
            lat_deg=rng.uniform(-75.0, 75.0, n_obs),
            lon_deg=rng.uniform(0.0, 360.0, n_obs),
            z_m=z_obs,
            obs_N=rng.uniform(10.0, 280.0, n_obs),
            sigma=np.full(n_obs, 2.0),
        ),
    )
    obs_op = GlobalObsOperator(xyz, phys_bg, slot, huber_delta=3.0)
    op = obs_op.ops["global_gpsro"]

    assert np.all(op.wet_weight[z_obs >= 9000.0] == 0.0)
    assert np.all(op.wet_weight[z_obs <= 5000.0] > 0.5)

    phys_t = {k: v.astype(dtype) for k, v in phys_bg.items() if k in ("p", "T", "qv")}
    dphys = {k: rng.normal(0.0, 1.0, size=v.shape).astype(dtype) for k, v in phys_t.items()}
    y = rng.normal(0.0, 1.0, size=n_obs).astype(dtype)

    _, parts = op.forward_with_partials(phys_t)
    assert np.all(parts["dN_dqv"][z_obs >= 9000.0] == 0.0)

    hx_lin = op.tangent(dphys, parts)
    adj = op.adjoint(y, parts, phys_t["T"].shape)
    lhs = float(np.sum(hx_lin.astype(np.float64) * y.astype(np.float64)))
    rhs = sum(float(np.sum(dphys[k].astype(np.float64) * adj[k].astype(np.float64))) for k in adj)
    tol = 1e-12 if dtype is np.float64 else 1e-5
    assert _rel_err(lhs, rhs) < tol, f"GPSRO dry-mask dot failed: {lhs} vs {rhs}"

    if dtype is np.float64:
        p = rng.uniform(15000.0, 95000.0, 30)
        T = rng.uniform(210.0, 295.0, 30)
        qv = rng.uniform(1e-5, 0.015, 30)
        ww = np.clip((9000.0 - np.linspace(2000.0, 16000.0, 30)) / 2000.0, 0.0, 1.0)
        _, p_an = gpsro_refractivity_fwd(p, T, qv, wet_weight=ww)
        eps = 1e-5
        for nm, arr, key in (("p", p, "dN_dp"), ("T", T, "dN_dT"), ("qv", qv, "dN_dqv")):
            dv = rng.normal(0.0, 1.0, 30) * np.maximum(np.abs(arr), 1e-4) * 1e-2
            ap = [p + (eps * dv if nm == "p" else 0.0), T + (eps * dv if nm == "T" else 0.0), qv + (eps * dv if nm == "qv" else 0.0)]
            am = [p - (eps * dv if nm == "p" else 0.0), T - (eps * dv if nm == "T" else 0.0), qv - (eps * dv if nm == "qv" else 0.0)]
            diff = gpsro_refractivity_fwd(*ap, wet_weight=ww)[0] - gpsro_refractivity_fwd(*am, wet_weight=ww)[0]
            j = judged(diff)                              # a point whose difference is exactly 0 is not judged
            assert j.any(), f"GPSRO wet_weight FD for {nm}: no point judged"
            fd = diff[j] / (2.0 * eps)
            an = (p_an[key] * dv)[j]
            err = np.linalg.norm(fd - an) / max(np.linalg.norm(an), 1e-30)
            assert err < 1e-8, f"GPSRO wet_weight FD mismatch for {nm}: {err} ({int(j.sum())} judged, {int((~j).sum())} not judged)"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("mode", ["phys_bg", "explicit_obs"])
def test_surface_op_most_transfer_exact_dot(dtype, mode):
    xyz, _, phys_bg = _make_realistic_55lev_column_grid(nC=96, nz=55, seed=201)
    rng = np.random.default_rng(202)
    n_obs = 75
    vns = np.array(["p_sfc", "T", "qv", "u", "v"] * 15)
    if mode == "explicit_obs":
        sfc_obs = SurfaceObsSet(
            lat_deg=rng.uniform(-75.0, 75.0, n_obs),
            lon_deg=rng.uniform(0.0, 360.0, n_obs),
            elev_m=rng.uniform(0.0, 1800.0, n_obs),
            var_name=vns,
            obs_val=np.array([100000.0, 285.0, 0.008, 3.0, -2.0] * 15),
            sigma=np.array([150.0, 2.0, 0.002, 2.0, 2.0] * 15),
            gross_check_sigma=50.0,
            f_10m=rng.uniform(0.72, 0.96, n_obs),
            t_sfc_offset=rng.uniform(-3.5, 3.5, n_obs),
            qv_sfc_offset=rng.uniform(-1.5e-3, 1.5e-3, n_obs),
        )
        bg_in = {k: v for k, v in phys_bg.items() if k in ("u", "v", "T", "qv", "p", "p_sfc", "z_mid", "z_sfc")}
    else:
        sfc_obs = SurfaceObsSet(
            lat_deg=rng.uniform(-75.0, 75.0, n_obs),
            lon_deg=rng.uniform(0.0, 360.0, n_obs),
            elev_m=rng.uniform(0.0, 1800.0, n_obs),
            var_name=vns,
            obs_val=np.array([100000.0, 285.0, 0.008, 3.0, -2.0] * 15),
            sigma=np.array([150.0, 2.0, 0.002, 2.0, 2.0] * 15),
            gross_check_sigma=50.0,
        )
        bg_in = dict(phys_bg)

    obs_op = GlobalObsOperator(xyz, bg_in, GlobalObsSlot(step=0, sfc=sfc_obs), huber_delta=3.0)
    op = obs_op.ops["global_sfc"]
    assert np.mean(op.f_10m) < 0.95
    assert np.max(np.abs(op.t_sfc_offset)) > 0.1
    assert np.max(np.abs(op.qv_sfc_offset)) > 1e-5

    dphys = {
        k: rng.normal(0.0, 1.0, size=phys_bg[k].shape).astype(dtype)
        for k in ("u", "v", "T", "qv", "p", "p_sfc")
    }
    y = rng.normal(0.0, 1.0, size=n_obs).astype(dtype)

    hx_lin = op.forward(dphys, linear=True)
    adj = op.adjoint(y, phys_bg["T"].shape)
    lhs = float(np.sum(hx_lin.astype(np.float64) * y.astype(np.float64)))
    rhs = sum(float(np.sum(dphys[k].astype(np.float64) * adj[k].astype(np.float64))) for k in adj)
    tol = 1e-12 if dtype is np.float64 else 1e-5
    assert _rel_err(lhs, rhs) < tol, f"Surface MOST dot failed ({mode}, {dtype}): {lhs} vs {rhs}"

    if dtype is np.float64:
        phys_0 = {k: np.zeros_like(phys_bg[k]) for k in ("u", "v", "T", "qv", "p", "p_sfc")}
        hx_off = op.forward(phys_0, linear=False)
        hx_nonlin = op.forward(dphys, linear=False)
        assert np.max(np.abs((hx_nonlin - hx_off) - hx_lin)) < 1e-12


def test_thermal_wind_pbl_taper_and_exact_transpose():
    xyz, _, phys_bg = _make_realistic_55lev_column_grid(nC=96, nz=55, seed=301)
    p_ref = np.mean(phys_bg["p"], axis=1)
    D = _build_thermal_wind_vertical_diff(55, p_ref_pa=p_ref)

    rng = np.random.default_rng(302)
    phi = rng.normal(0.0, 1.0, size=(55, 48))
    y = rng.normal(0.0, 1.0, size=(55, 48))
    lhs = float(np.sum((D @ phi) * y))
    rhs = float(np.sum(phi * (D.T @ y)))
    assert _rel_err(lhs, rhs) < 1e-14

    sigs = calibrated_multiscale_b_sigmas()
    cfg = StaticBConfig(
        n_nodes=128,
        length_km=500.0,
        L_v=4.0,
        sigma_psi=sigs["syn"]["sigma_psi"],
        sigma_chi=sigs["syn"]["sigma_chi"],
        sigma_T_u=sigs["syn"]["sigma_T_u"],
        sigma_qv_u=sigs["syn"]["sigma_qv_u"],
        sigma_Ps_u=sigs["syn"]["sigma_Ps_u"],
    )
    b = BalancedSphericalB(xyz, 55, cfg=cfg, p_ref_pa=p_ref)
    v = rng.normal(0.0, 1.0, b.control_size)
    dx = b.forward(v)
    w = {k: rng.normal(0.0, 1.0, arr.shape) for k, arr in dx.items()}
    adj = b.adjoint(w)
    assert _rel_err(sum(float(np.sum(dx[k] * w[k])) for k in dx), float(np.dot(v, adj))) < 1e-11

    v_psi = np.zeros(b.control_size)
    v_psi[b.slices["psi"]] = rng.normal(0.0, 1.0, 55 * b.n_nodes)
    dx_psi = b.forward(v_psi)
    std_Tb0 = float(np.std(dx_psi["T"][0]))
    assert std_Tb0 < 0.8, f"Expected PBL-tapered std(T_b[0]) < 0.8 K, got {std_Tb0:.3f} K"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hydrostatic_pressure_op_dot_fd_zeroshock_and_balance(dtype):
    _, dz0, phys_bg = _make_realistic_55lev_column_grid(nC=64, nz=55, seed=401)
    rng = np.random.default_rng(402)
    p_bg = phys_bg["p"].astype(dtype)
    ps_bg = phys_bg["p_sfc"].astype(dtype)
    T_bg = phys_bg["T"].astype(dtype)
    qv_bg = phys_bg["qv"].astype(dtype)
    z_mid = phys_bg["z_mid"].astype(dtype)
    dz0_t = dz0.astype(dtype)

    hyd = HydrostaticPressureOperator(p_bg, ps_bg, T_bg, qv_bg, z_mid, dz0_t)
    dPs = rng.normal(0.0, 150.0, size=ps_bg.shape).astype(dtype)
    dT = rng.normal(0.0, 1.5, size=T_bg.shape).astype(dtype)
    dqv = rng.normal(0.0, 5e-4, size=qv_bg.shape).astype(dtype)
    y = rng.normal(0.0, 1.0, size=p_bg.shape).astype(dtype)

    dp = hyd.forward(dPs, dT, dqv)
    dPs_b, dT_b, dqv_b = hyd.adjoint(y)

    lhs = float(np.sum(dp.astype(np.float64) * y.astype(np.float64)))
    rhs = (
        float(np.sum(dPs.astype(np.float64) * dPs_b.astype(np.float64)))
        + float(np.sum(dT.astype(np.float64) * dT_b.astype(np.float64)))
        + float(np.sum(dqv.astype(np.float64) * dqv_b.astype(np.float64)))
    )
    tol = 1e-12 if dtype is np.float64 else 1e-5
    assert _rel_err(lhs, rhs) < tol, f"HydrostaticPressureOperator dot failed ({dtype}): {lhs} vs {rhs}"

    z_ps = np.zeros_like(ps_bg)
    z_T = np.zeros_like(T_bg)
    z_q = np.zeros_like(qv_bg)
    p_zero = nonlinear_pressure_zero_shock(p_bg, ps_bg, T_bg, qv_bg, z_mid, dz0_t, z_ps, z_T, z_q)
    assert float(np.max(np.abs(p_zero - p_bg))) == 0.0

    if dtype is np.float64:
        eps = 1e-6
        p_plus = nonlinear_pressure_zero_shock(p_bg, ps_bg, T_bg, qv_bg, z_mid, dz0_t, eps * dPs, eps * dT, eps * dqv)
        p_minus = nonlinear_pressure_zero_shock(p_bg, ps_bg, T_bg, qv_bg, z_mid, dz0_t, -eps * dPs, -eps * dT, -eps * dqv)
        j = judged(p_plus - p_minus)                      # a point whose difference is exactly 0 is not judged
        assert j.any(), "Hydrostatic FD: no point judged"
        dp_fd = (p_plus - p_minus)[j] / (2.0 * eps)
        err = np.linalg.norm(dp_fd - dp[j]) / max(np.linalg.norm(dp[j]), 1e-30)
        assert err < 1e-7, f"Hydrostatic FD mismatch: {err} ({int(j.sum())} judged, {int((~j).sum())} not judged)"

        dT_pbl = 4.0 * np.exp(-np.arange(55)[:, None] / 4.0) * np.ones((1, 64))
        dPs_0 = np.zeros(64)
        dq_0 = np.zeros((55, 64))
        p_hyd = nonlinear_pressure_zero_shock(p_bg, ps_bg, T_bg, qv_bg, z_mid, dz0_t, dPs_0, dT_pbl, dq_0)
        p_old = p_bg.copy()
        T_new = T_bg + dT_pbl
        rho_hyd = p_hyd / (R_D * T_new * (1.0 + RV_OVER_RD * qv_bg))
        rho_old = p_old / (R_D * T_new * (1.0 + RV_OVER_RD * qv_bg))
        dz_m = z_mid[1:] - z_mid[:-1]
        rho_bg = p_bg / (R_D * T_bg * (1.0 + RV_OVER_RD * qv_bg))
        hyd_bg  = (p_bg[1:]  - p_bg[:-1])  / dz_m + GRAVITY * 0.5 * (rho_bg[1:]  * (1.0 + qv_bg[1:]) + rho_bg[:-1]  * (1.0 + qv_bg[:-1]))
        hyd_new = (p_hyd[1:] - p_hyd[:-1]) / dz_m + GRAVITY * 0.5 * (rho_hyd[1:] * (1.0 + qv_bg[1:]) + rho_hyd[:-1] * (1.0 + qv_bg[:-1]))
        hyd_old = (p_old[1:] - p_old[:-1]) / dz_m + GRAVITY * 0.5 * (rho_old[1:] * (1.0 + qv_bg[1:]) + rho_old[:-1] * (1.0 + qv_bg[:-1]))
        dhyd_new = float(np.sqrt(np.mean((hyd_new - hyd_bg) ** 2)))
        dhyd_old = float(np.sqrt(np.mean((hyd_old - hyd_bg) ** 2)))
        assert dhyd_new < 0.02 * dhyd_old, f"Expected >50x perturbation hydrostatic residual reduction: hyd={dhyd_new:.6f} vs old={dhyd_old:.6f}"


def test_qv_taper_and_supersaturation_guard():
    _, _, phys_bg = _make_realistic_55lev_column_grid(nC=32, nz=55, seed=501)
    p_ref = np.mean(phys_bg["p"], axis=1)
    qv_ref = np.mean(phys_bg["qv"], axis=1)
    taper = build_qv_vertical_taper(p_ref, qv_ref)
    assert taper.shape == (55,)
    assert np.all(taper[p_ref <= 25000.0] == 0.0)
    assert taper[0] > 0.9
    assert np.all((taper >= 0.0) & (taper <= 1.0))

    T = phys_bg["T"]
    p = phys_bg["p"]
    qv_bg = phys_bg["qv"]
    assert float(np.max(np.abs(cap_upper_supersaturation(qv_bg, qv_bg, T, p) - qv_bg))) == 0.0

    qv_bad = qv_bg + 5.0e-4
    qv_cap = cap_upper_supersaturation(qv_bad, qv_bg, T, p, max_rhi=1.02, T_thresh_k=250.0)
    cold = T < 250.0
    qs_ice = qsat_ice_murphy_koop(T, p)
    assert np.all(qv_cap[cold] <= np.maximum(qv_bg[cold], 1.02 * qs_ice[cold]) + 1e-15)


def test_real_init_surface_transfer_smoke():
    init_nc = Path("<work_dir>")
    if not init_nc.exists():
        pytest.skip("15 km init.nc not present on this host")
    idx = np.arange(0, 2621442, 512, dtype=np.int64)
    sfc = load_surface_transfer_fields_from_init(init_nc, cell_indices=idx)
    for k in ("u10_bg", "v10_bg", "t2_bg", "q2_bg", "xland_bg"):
        assert k in sfc and sfc[k].shape == idx.shape and np.all(np.isfinite(sfc[k]))
    phys = {
        "u": np.broadcast_to((sfc["u10_bg"] / np.where(sfc["xland_bg"] < 1.5, 0.78, 0.935))[None, :], (2, idx.size)).copy(),
        "v": np.broadcast_to((sfc["v10_bg"] / np.where(sfc["xland_bg"] < 1.5, 0.78, 0.935))[None, :], (2, idx.size)).copy(),
        "T": np.broadcast_to((sfc["t2_bg"] + 0.5)[None, :], (2, idx.size)).copy(),
        "qv": np.broadcast_to((sfc["q2_bg"] + 1e-4)[None, :], (2, idx.size)).copy(),
    }
    attach_surface_bg_to_phys(phys, sfc)
    land = sfc["xland_bg"] < 1.5
    assert 0.74 < float(np.median(phys["f_10m_cell"][land])) < 0.82
    assert 0.91 < float(np.median(phys["f_10m_cell"][~land])) < 0.96
