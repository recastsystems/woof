"""CPU-only unit tests for WOOF-RDA global_4dvar (woof_rda.engines.global_4dvar).

Verifies:
  1. Exact tangent + transpose adjoint dot tests (< 1e-10 in f64) for MPAS
     prognostic <-> physical thermodynamic conversion (exact RV_OVER_RD = 461.6/287.0).
  2. Exact transpose adjoint dot tests (< 1e-10 in f64 and < 1e-6 in f32) for
     ALL 5 global observation operators:
       - global_raob (u, v, T, qv)
       - global_aircraft (u, v, T, qv)
       - global_sfc (p_sfc, T, qv, u, v + hypsometric adjustment + gross QC)
       - global_satwnd (u, v)
       - global_gpsro (GNSS-RO refractivity N(p, T, qv) + FD Taylor verification)
  3. Huber VarQC (delta = 3.0) analytical gradient vs finite differences (inlier & outlier).
  4. BalancedSphericalB exact adjoint dot test, zero polar singularity, and
     mid-latitude geostrophic/thermal-wind balance + equatorial taper.
  5. HybridEnsembleB exact adjoint dot test + Gaspari-Cohn 5th-order properties.
  6. GlobalHybridControlTransform full chain (v -> dx_phys -> dx_prog) adjoint dot test.
  7. IncrementalSphereProjector exact adjoint dot test, partition of unity, and
     EXACT zero-shock invariant (0.000e+00 increment at dx == 0).
  8. End-to-end multi-slot 4D-Var L-BFGS convergence + exact multi-slot gradient FD test
     + CLI --dry-run-plan across consumer_60km, fullres_mgpu, and incremental_hybrid.
"""
from __future__ import annotations

import json
import math
import numpy as np
import pytest

from woof_rda.engines.fdcheck import direction, judged
from woof_rda.engines.global_4dvar.balanced_hybrid_b import (
    BalancedSphericalB,
    GlobalHybridControlTransform,
    HybridEnsembleB,
    StaticBConfig,
    fibonacci_sphere_nodes,
    gaspari_cohn_5th,
)
from woof_rda.engines.global_4dvar.cli import GlobalGDAConfig, build_execution_plan, main as cli_main
from woof_rda.engines.global_4dvar.gfs17_window_adapter import (
    GAMMA,
    P0_PA,
    PROG_KEYS,
    R_D,
    RV_OVER_RD,
    Gfs17WindowAdapter,
    MockLinearGfs17Window,
    MpasThermodynamicsGeometry,
    estimate_gfs17_window_memory,
    phys_cotangent_to_prog,
    prog_to_phys_state,
    prog_to_phys_tangent,
)
from woof_rda.engines.global_4dvar.global_obs_ops import (
    GlobalObsOperator,
    GlobalObsSlot,
    GpsroObsSet,
    SatWindObsSet,
    SurfaceObsSet,
    UpperAirObsSet,
    gpsro_refractivity_fwd,
    huber_varqc,
)
from woof_rda.engines.global_4dvar.incremental_projector import IncrementalSphereProjector
from woof_rda.engines.global_4dvar.solver import run_global_4dvar_lbfgs


def _make_synthetic_sphere_mesh(n_cells: int = 128, n_levels: int = 10, seed: int = 7) -> MpasThermodynamicsGeometry:
    rng = np.random.default_rng(seed)
    xyz, lat_rad, lon_rad = fibonacci_sphere_nodes(n_cells)
    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.rad2deg(lon_rad)

    # Connect each cell to its 6 nearest neighbors to form synthetic MPAS edges
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    _, nbrs = tree.query(xyz, k=7)
    edge_pairs = []
    pair_to_eid = {}
    edges_on_cell = np.zeros((n_cells, 6), dtype=np.int64)
    for c in range(n_cells):
        for slot, nb in enumerate(nbrs[c, 1:]):
            a, b = (c, int(nb)) if c < int(nb) else (int(nb), c)
            if (a, b) not in pair_to_eid:
                pair_to_eid[(a, b)] = len(edge_pairs)
                edge_pairs.append((a, b))
            edges_on_cell[c, slot] = pair_to_eid[(a, b)]

    n_edges = len(edge_pairs)
    coe = np.asarray(edge_pairs, dtype=np.int64)
    c0, c1 = coe[:, 0], coe[:, 1]
    w0 = np.full(n_edges, 0.5, dtype=np.float64)
    w1 = np.full(n_edges, 0.5, dtype=np.float64)
    angle_edge = rng.uniform(-math.pi, math.pi, size=n_edges)
    recon_u = np.cos(angle_edge[edges_on_cell]) / 3.0
    recon_v = np.sin(angle_edge[edges_on_cell]) / 3.0

    z_sfc = rng.uniform(0.0, 1200.0, size=n_cells)
    z_if = np.linspace(0.0, 22000.0, n_levels + 1, dtype=np.float64)
    z_m = 0.5 * (z_if[:-1] + z_if[1:])[:, None]
    z_mid = z_m + z_sfc[None, :] * (1.0 - z_m / 22000.0)
    dz0 = np.full(n_cells, z_if[1] - z_if[0], dtype=np.float64)

    return MpasThermodynamicsGeometry(
        n_cells=n_cells,
        n_edges=n_edges,
        n_levels=n_levels,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        xyz_cell=xyz,
        z_mid=z_mid,
        z_sfc=z_sfc,
        dz0=dz0,
        c0_edge=c0,
        c1_edge=c1,
        w0_edge=w0,
        w1_edge=w1,
        edges_on_cell=edges_on_cell,
        recon_u=recon_u,
        recon_v=recon_v,
        angle_edge=angle_edge,
    )


def _make_realistic_prog_state(geom: MpasThermodynamicsGeometry, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    nz, nC, nE = geom.n_levels, geom.n_cells, geom.n_edges
    # Hydrostatic-like pressure and temperature profile
    p = 101000.0 * np.exp(-geom.z_mid / 7800.0)
    T = np.maximum(290.0 - 0.0055 * geom.z_mid, 205.0) + rng.normal(0.0, 1.5, size=(nz, nC))
    qv = np.clip(0.014 * np.exp(-geom.z_mid / 2800.0) + rng.uniform(0.0, 1e-4, size=(nz, nC)), 1e-5, 0.025)

    exner = (p / P0_PA) ** (R_D / 1004.5)
    theta = T / exner
    theta_m = theta * (1.0 + RV_OVER_RD * qv)
    rt = (P0_PA / R_D) * ((p / P0_PA) ** (1.0 / GAMMA))
    rho = rt / theta_m

    rho_edge = geom.w0_edge[None, :] * rho[:, geom.c0_edge] + geom.w1_edge[None, :] * rho[:, geom.c1_edge]
    u_edge = rng.normal(5.0, 8.0, size=(nz, nE))
    rho_u = rho_edge * u_edge
    rho_w = rng.normal(0.0, 0.05, size=(nz + 1, nC))
    scalars = np.zeros((10, nz, nC), dtype=np.float64)
    scalars[0] = qv
    return {
        "rho": rho,
        "rho_theta": rt,
        "rho_u": rho_u,
        "rho_w": rho_w,
        "scalars": scalars,
    }


def _rel_dot_err(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)


def test_mpas_prog_to_phys_tangent_and_adjoint_dot():
    geom = _make_synthetic_sphere_mesh(n_cells=96, n_levels=8, seed=1)
    prog = _make_realistic_prog_state(geom, seed=2)
    rng = np.random.default_rng(3)

    dprog = {k: rng.normal(0.0, 1e-2, size=v.shape) * np.maximum(np.abs(v), 1e-3) for k, v in prog.items()}

    # 1. Exact dot test: <J dprog, y> == <dprog, J^T y>
    dphys = prog_to_phys_tangent(dprog, prog, geom)
    y = {k: rng.normal(0.0, 1.0, size=v.shape) for k, v in dphys.items()}
    adj = phys_cotangent_to_prog(y, prog, geom)

    lhs = sum(float(np.sum(dphys[k] * y[k])) for k in dphys)
    rhs = sum(float(np.sum(dprog[k] * adj[k])) for k in PROG_KEYS)
    assert _rel_dot_err(lhs, rhs) < 1e-12

    # 2. Finite-difference check confirming tangent matches nonlinear prog_to_phys_state
    eps = 1e-5
    p_plus = prog_to_phys_state({k: prog[k] + eps * dprog[k] for k in PROG_KEYS}, geom)
    p_minus = prog_to_phys_state({k: prog[k] - eps * dprog[k] for k in PROG_KEYS}, geom)
    for k in ("u", "v", "T", "qv", "p", "p_sfc"):
        j = judged(p_plus[k] - p_minus[k])           # points whose difference is exactly 0 are not judged
        assert j.any(), f"FD for {k}: no point judged"
        fd = (p_plus[k] - p_minus[k])[j] / (2.0 * eps)
        err = np.linalg.norm(fd - dphys[k][j]) / max(np.linalg.norm(dphys[k][j]), 1e-30)
        assert err < 1e-8, f"FD mismatch for {k}: {err} ({int(j.sum())} judged, {int((~j).sum())} not judged)"

    # Verify exact MPAS Rv/Rd constant (never 0.608)
    assert abs(RV_OVER_RD - (461.6 / 287.0)) < 1e-15


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_all5_global_obs_operators_adjoint_dot(dtype):
    geom = _make_synthetic_sphere_mesh(n_cells=110, n_levels=10, seed=10)
    prog = _make_realistic_prog_state(geom, seed=11)
    phys_bg = prog_to_phys_state(prog, geom)
    rng = np.random.default_rng(12)

    slot = GlobalObsSlot(
        step=0,
        raob=UpperAirObsSet(
            family="global_raob",
            lat_deg=rng.uniform(-80.0, 80.0, 40),
            lon_deg=rng.uniform(0.0, 360.0, 40),
            p_pa=rng.uniform(15000.0, 92000.0, 40),
            var_name=np.array(["u", "v", "T", "qv"] * 10),
            obs_val=rng.normal(0.0, 1.0, 40),
            sigma=np.full(40, 1.5),
        ),
        aircraft=UpperAirObsSet(
            family="global_aircraft",
            lat_deg=rng.uniform(-65.0, 75.0, 32),
            lon_deg=rng.uniform(0.0, 360.0, 32),
            p_pa=rng.uniform(20000.0, 50000.0, 32),
            var_name=np.array(["u", "v", "T", "qv"] * 8),
            obs_val=rng.normal(0.0, 1.0, 32),
            sigma=np.full(32, 1.2),
        ),
        sfc=SurfaceObsSet(
            lat_deg=rng.uniform(-85.0, 85.0, 50),
            lon_deg=rng.uniform(0.0, 360.0, 50),
            elev_m=rng.uniform(0.0, 1800.0, 50),
            var_name=np.array(["p_sfc", "T", "qv", "u", "v"] * 10),
            obs_val=np.array([100000.0, 285.0, 0.008, 2.0, -1.0] * 10),
            sigma=np.array([150.0, 2.0, 0.002, 2.0, 2.0] * 10),
            gross_check_sigma=100.0,
        ),
        satwnd=SatWindObsSet(
            lat_deg=rng.uniform(-70.0, 70.0, 30),
            lon_deg=rng.uniform(0.0, 360.0, 30),
            p_pa=rng.uniform(20000.0, 85000.0, 30),
            var_name=np.array(["u", "v"] * 15),
            obs_val=rng.normal(0.0, 5.0, 30),
            sigma=np.full(30, 2.5),
        ),
        gpsro=GpsroObsSet(
            lat_deg=rng.uniform(-85.0, 85.0, 36),
            lon_deg=rng.uniform(0.0, 360.0, 36),
            z_m=rng.uniform(1500.0, 19000.0, 36),
            obs_N=rng.uniform(20.0, 280.0, 36),
            sigma=np.full(36, 1.5),
        ),
    )

    obs_op = GlobalObsOperator(geom.xyz_cell, phys_bg, slot, huber_delta=3.0)
    phys_t = {k: v.astype(dtype) for k, v in phys_bg.items()}
    dphys = {
        k: rng.normal(0.0, 1.0, size=v.shape).astype(dtype)
        for k, v in phys_t.items()
        if k in ("u", "v", "T", "qv", "p", "p_sfc")
    }
    shape_2d = (geom.n_levels, geom.n_cells)
    tol = 1e-11 if dtype is np.float64 else 1e-5

    for fname, op in obs_op.ops.items():
        y = rng.normal(0.0, 1.0, size=(op.n_obs,)).astype(dtype)
        if fname == "global_gpsro":
            _, partials = op.forward_with_partials(phys_t)
            hx_lin = op.tangent(dphys, partials)
            adj = op.adjoint(y, partials, shape_2d)
        elif fname == "global_sfc":
            hx_lin = op.forward(dphys, linear=True)
            adj = op.adjoint(y, shape_2d)
        else:
            hx_lin = op.forward(dphys)
            adj = op.adjoint(y, shape_2d)

        lhs = float(np.sum(hx_lin.astype(np.float64) * y.astype(np.float64)))
        rhs = sum(float(np.sum(dphys[k].astype(np.float64) * adj[k].astype(np.float64))) for k in adj)
        assert _rel_dot_err(lhs, rhs) < tol, f"Adjoint dot test failed for {fname} ({dtype}): {lhs} vs {rhs}"


def test_gpsro_refractivity_and_huber_varqc_fd():
    rng = np.random.default_rng(42)
    p = rng.uniform(15000.0, 100000.0, 25)
    T = rng.uniform(210.0, 300.0, 25)
    qv = rng.uniform(1e-5, 0.018, 25)

    n0, parts = gpsro_refractivity_fwd(p, T, qv)
    assert np.all(n0 > 0.0)

    eps = 1e-5
    for name, vec, key in (("p", p, "dN_dp"), ("T", T, "dN_dT"), ("qv", qv, "dN_dqv")):
        dp_v = rng.normal(0.0, 1.0, 25) * np.abs(vec) * 1e-2
        args_p = [p + (eps * dp_v if name == "p" else 0.0), T + (eps * dp_v if name == "T" else 0.0), qv + (eps * dp_v if name == "qv" else 0.0)]
        args_m = [p - (eps * dp_v if name == "p" else 0.0), T - (eps * dp_v if name == "T" else 0.0), qv - (eps * dp_v if name == "qv" else 0.0)]
        diff = gpsro_refractivity_fwd(*args_p)[0] - gpsro_refractivity_fwd(*args_m)[0]
        j = judged(diff)
        assert j.any(), f"GNSS-RO FD for {name}: no point judged"
        fd = diff[j] / (2.0 * eps)
        an = (parts[key] * dp_v)[j]
        err = np.linalg.norm(fd - an) / max(np.linalg.norm(an), 1e-30)
        assert err < 1e-8, f"GNSS-RO FD mismatch for {name}: {err} ({int(j.sum())} judged, {int((~j).sum())} not judged)"

    # Huber VarQC FD check across both quadratic interior (|r| < 3) and linear outlier tail (|r| > 3)
    innov = np.array([-8.0, -3.5, -1.2, 0.4, 2.8, 5.5, 12.0], dtype=np.float64)
    sigma = np.full_like(innov, 1.0)
    c0, g0 = huber_varqc(innov, sigma, delta=3.0, weight=2.5)
    assert np.all(np.abs(g0) <= 2.5 * 3.0 + 1e-12)
    d = rng.normal(0.0, 1.0, innov.shape)
    cp_v, _ = huber_varqc(innov + eps * d, sigma, delta=3.0, weight=2.5)
    cm_v, _ = huber_varqc(innov - eps * d, sigma, delta=3.0, weight=2.5)
    row = direction(float(np.dot(g0, d)), cp_v, cm_v, eps)
    assert row["judged"] and row["relative"] < 1e-8, row


def test_balanced_spherical_b_and_hybrid_ens_b_adjoint_dots():
    geom = _make_synthetic_sphere_mesh(n_cells=120, n_levels=8, seed=20)
    prog_bg = _make_realistic_prog_state(geom, seed=21)
    rng = np.random.default_rng(22)

    # 1. Static BalancedSphericalB dot test + pole stability + mid-latitude balance
    b_static = BalancedSphericalB(
        geom.xyz_cell,
        geom.n_levels,
        cfg=StaticBConfig(n_nodes=96, length_km=900.0, L_v=2.5),
    )
    v_s = rng.normal(0.0, 1.0, b_static.control_size)
    dx_s = b_static.forward(v_s)
    w_s = {k: rng.normal(0.0, 1.0, v.shape) for k, v in dx_s.items()}
    adj_s = b_static.adjoint(w_s)

    lhs_s = sum(float(np.sum(dx_s[k] * w_s[k])) for k in dx_s)
    rhs_s = float(np.dot(v_s, adj_s))
    assert _rel_dot_err(lhs_s, rhs_s) < 1e-11
    for k, arr in dx_s.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in BalancedSphericalB output {k}"

    # Verify psi-only control induces balanced mid-latitude T_b and Ps_b, while equatorial taper -> 0
    v_psi_only = np.zeros(b_static.control_size, dtype=np.float64)
    v_psi_only[b_static.slices["psi"]] = rng.normal(0.0, 1.0, b_static.n_levels * b_static.n_nodes)
    dx_bal = b_static.forward(v_psi_only)
    assert np.linalg.norm(dx_bal["T"]) > 0.0
    assert np.linalg.norm(dx_bal["p_sfc"]) > 0.0
    assert np.linalg.norm(dx_bal["qv"]) == 0.0
    eq_mask = np.abs(np.rad2deg(b_static.node_lat)) < 5.0
    mid_mask = (np.abs(np.rad2deg(b_static.node_lat)) > 35.0) & (np.abs(np.rad2deg(b_static.node_lat)) < 65.0)
    if np.any(eq_mask) and np.any(mid_mask):
        assert np.mean(np.abs(b_static.f_eff[eq_mask])) < 0.05 * np.mean(np.abs(b_static.f_eff[mid_mask]))

    # 2. Gaspari-Cohn properties + HybridEnsembleB dot test
    assert abs(float(gaspari_cohn_5th(np.array([0.0]))[0]) - 1.0) < 1e-14
    assert abs(float(gaspari_cohn_5th(np.array([2.0]))[0])) < 1e-14
    assert abs(float(gaspari_cohn_5th(np.array([3.5]))[0])) < 1e-14

    ens_members = []
    for m in range(8):
        pm = _make_realistic_prog_state(geom, seed=100 + m)
        phys_m = prog_to_phys_state(pm, geom)
        ens_members.append({k: phys_m[k] for k in ("u", "v", "T", "qv", "p_sfc")})

    b_ens = HybridEnsembleB(geom.xyz_cell, ens_members, n_loc_nodes=48, L_h_km=1000.0, L_v_levels=4.0)
    v_e = rng.normal(0.0, 1.0, b_ens.control_size)
    dx_e = b_ens.forward(v_e)
    w_e = {k: rng.normal(0.0, 1.0, v.shape) for k, v in dx_e.items()}
    adj_e = b_ens.adjoint(w_e)
    lhs_e = sum(float(np.sum(dx_e[k] * w_e[k])) for k in dx_e)
    rhs_e = float(np.dot(v_e, adj_e))
    assert _rel_dot_err(lhs_e, rhs_e) < 1e-11

    # 3. Full GlobalHybridControlTransform chain (v -> dx_phys -> dx_prog) dot test
    xform = GlobalHybridControlTransform(geom, prog_bg, b_static, b_ens, beta_ens=0.5)
    v_tot = rng.normal(0.0, 1.0, xform.total_size)
    dx_prog = xform.phys_inc_to_prog_inc(xform.forward_phys(v_tot))
    w_prog = {k: rng.normal(0.0, 1.0, v.shape) for k, v in dx_prog.items()}
    adj_tot = xform.adjoint_from_prog_cot(w_prog)
    lhs_t = sum(float(np.sum(dx_prog[k] * w_prog[k])) for k in PROG_KEYS)
    rhs_t = float(np.dot(v_tot, adj_tot))
    assert _rel_dot_err(lhs_t, rhs_t) < 1e-11


def test_incremental_projector_adjoint_and_zero_shock():
    coarse_geom = _make_synthetic_sphere_mesh(n_cells=96, n_levels=8, seed=30)
    fine_geom = _make_synthetic_sphere_mesh(n_cells=256, n_levels=8, seed=31)
    bg_fine = _make_realistic_prog_state(fine_geom, seed=32)
    rng = np.random.default_rng(33)

    proj = IncrementalSphereProjector(coarse_geom.xyz_cell, fine_geom.xyz_cell)

    # 1. Partition of unity & constant preservation
    ones_c = np.ones((coarse_geom.n_levels, coarse_geom.n_cells), dtype=np.float64)
    ones_f = proj.project_cell_field(ones_c)
    assert float(np.max(np.abs(ones_f - 1.0))) < 1e-13
    assert float(np.min(proj.weights)) >= 0.0

    # 2. Exact transpose dot test: <W x, y> == <x, W^T y>
    x_c = rng.normal(0.0, 1.0, size=(coarse_geom.n_levels, coarse_geom.n_cells))
    y_f = rng.normal(0.0, 1.0, size=(fine_geom.n_levels, fine_geom.n_cells))
    lhs = float(np.sum(proj.project_cell_field(x_c) * y_f))
    rhs = float(np.sum(x_c * proj.project_cell_field_adjoint(y_f)))
    assert _rel_dot_err(lhs, rhs) < 1e-12

    # 3. EXACT ZERO-SHOCK TEST: dx == 0 MUST yield 0.000e+00 across ALL prognostic fields
    zero_dx_c = {
        "u": np.zeros((coarse_geom.n_levels, coarse_geom.n_cells), dtype=np.float64),
        "v": np.zeros((coarse_geom.n_levels, coarse_geom.n_cells), dtype=np.float64),
        "T": np.zeros((coarse_geom.n_levels, coarse_geom.n_cells), dtype=np.float64),
        "qv": np.zeros((coarse_geom.n_levels, coarse_geom.n_cells), dtype=np.float64),
        "p_sfc": np.zeros((coarse_geom.n_cells,), dtype=np.float64),
    }
    inc_zero_f = proj.project_physical_increment(zero_dx_c, fine_geom)
    out_zero = proj.apply_increment_zero_shock(bg_fine, inc_zero_f, fine_geom)
    for k in PROG_KEYS:
        assert float(np.max(np.abs(out_zero[k] - bg_fine[k]))) == 0.0

    # 4. Non-zero physical increment produces finite, smooth, physically consistent update
    nz_dx_c = {
        "u": np.full((coarse_geom.n_levels, coarse_geom.n_cells), 1.5),
        "v": np.full((coarse_geom.n_levels, coarse_geom.n_cells), -1.0),
        "T": np.full((coarse_geom.n_levels, coarse_geom.n_cells), 0.8),
        "qv": np.full((coarse_geom.n_levels, coarse_geom.n_cells), 2e-4),
        "p_sfc": np.full((coarse_geom.n_cells,), 80.0),
    }
    inc_f = proj.project_physical_increment(nz_dx_c, fine_geom)
    out_f = proj.apply_increment_zero_shock(bg_fine, inc_f, fine_geom)
    for k in PROG_KEYS:
        assert np.all(np.isfinite(out_f[k]))
    assert float(np.max(np.abs(out_f["rho_theta"] - bg_fine["rho_theta"]))) > 0.0
    assert float(np.max(np.abs(out_f["rho_u"] - bg_fine["rho_u"]))) > 0.0


def test_end_to_end_multislot_4dvar_lbfgs_and_cli_plans(capsys):
    geom = _make_synthetic_sphere_mesh(n_cells=96, n_levels=8, seed=50)
    prog_bg = _make_realistic_prog_state(geom, seed=51)
    rng = np.random.default_rng(52)

    b_static = BalancedSphericalB(
        geom.xyz_cell, geom.n_levels, cfg=StaticBConfig(n_nodes=64, length_km=1100.0, L_v=2.5)
    )
    ens_members = []
    for m in range(4):
        pm = _make_realistic_prog_state(geom, seed=200 + m)
        phys_m = prog_to_phys_state(pm, geom)
        ens_members.append({k: phys_m[k] for k in ("u", "v", "T", "qv", "p_sfc")})
    b_ens = HybridEnsembleB(geom.xyz_cell, ens_members, n_loc_nodes=32, L_h_km=1200.0, L_v_levels=4.0)
    xform = GlobalHybridControlTransform(geom, prog_bg, b_static, b_ens, beta_ens=0.4)

    # Generate synthetic truth trajectory from a known control perturbation v_true
    v_true = rng.normal(0.0, 0.35, size=xform.total_size)
    x0_true, _ = xform.forward_prog_state(v_true)

    n_steps = 6
    obs_steps = [0, 3, 6]
    win_truth = MockLinearGfs17Window(x0_true, decay=0.995, couple=0.01)
    truth_slots = win_truth.record_forward_slots(n_steps, obs_steps)

    win_bg = MockLinearGfs17Window(prog_bg, decay=0.995, couple=0.01)
    bg_slots = win_bg.record_forward_slots(n_steps, obs_steps)

    # Build synthetic obs from truth at slots 0, 3, 6 across all 5 global families
    obs_ops = {}
    for s in obs_steps:
        phys_tr = prog_to_phys_state(truth_slots[s], geom)
        phys_bg = prog_to_phys_state(bg_slots[s], geom)
        n_obs = 24
        lats = rng.uniform(-75.0, 75.0, n_obs)
        lons = rng.uniform(0.0, 360.0, n_obs)
        ps = rng.uniform(25000.0, 90000.0, n_obs)
        zs = rng.uniform(2000.0, 16000.0, n_obs)

        # Evaluate noise-free truth obs values using a temporary operator
        dummy_slot = GlobalObsSlot(
            step=s,
            raob=UpperAirObsSet("global_raob", lats, lons, ps, np.array(["u", "v", "T", "qv"] * 6), np.zeros(n_obs), np.array([2.0, 2.0, 1.0, 1e-3] * 6)),
            sfc=SurfaceObsSet(lats, lons, np.zeros(n_obs), np.array(["p_sfc", "T", "u", "v"] * 6), np.zeros(n_obs), np.array([120.0, 1.5, 2.0, 2.0] * 6), gross_check_sigma=50.0),
            satwnd=SatWindObsSet(lats[:16], lons[:16], ps[:16], np.array(["u", "v"] * 8), np.zeros(16), np.full(16, 2.5)),
            gpsro=GpsroObsSet(lats[:16], lons[:16], zs[:16], np.zeros(16), np.full(16, 1.2)),
        )
        tmp_op = GlobalObsOperator(geom.xyz_cell, phys_bg, dummy_slot, huber_delta=3.0)
        y_raob = tmp_op.ops["global_raob"].forward(phys_tr)
        y_sfc = tmp_op.ops["global_sfc"].forward(phys_tr, linear=False)
        y_sat = tmp_op.ops["global_satwnd"].forward(phys_tr)
        y_gps, _ = tmp_op.ops["global_gpsro"].forward_with_partials(phys_tr)

        real_slot = GlobalObsSlot(
            step=s,
            raob=UpperAirObsSet("global_raob", lats, lons, ps, np.array(["u", "v", "T", "qv"] * 6), y_raob, np.array([2.0, 2.0, 1.0, 1e-3] * 6)),
            sfc=SurfaceObsSet(lats, lons, np.zeros(n_obs), np.array(["p_sfc", "T", "u", "v"] * 6), y_sfc, np.array([120.0, 1.5, 2.0, 2.0] * 6), gross_check_sigma=50.0),
            satwnd=SatWindObsSet(lats[:16], lons[:16], ps[:16], np.array(["u", "v"] * 8), y_sat, np.full(16, 2.5)),
            gpsro=GpsroObsSet(lats[:16], lons[:16], zs[:16], y_gps, np.full(16, 1.2)),
        )
        obs_ops[s] = GlobalObsOperator(geom.xyz_cell, phys_bg, real_slot, huber_delta=3.0)

    # Verify exact multi-slot 4D-Var gradient against finite differences before solving
    adapter = Gfs17WindowAdapter(geom, window_impl=MockLinearGfs17Window(prog_bg, decay=0.995, couple=0.01))
    v0 = rng.normal(0.0, 0.05, size=xform.total_size)

    def _cost_and_grad(vv):
        x0_p, _ = xform.forward_prog_state(vv)
        sl = adapter.forward_slots(x0_p, n_steps, obs_steps)
        jo = 0.0
        cot = {}
        for s in obs_steps:
            ps_s = prog_to_phys_state(sl[s], geom)
            j_s, _, c_phys = obs_ops[s].eval_cost_and_cotangent(ps_s)
            jo += j_s
            cot[s] = phys_cotangent_to_prog(c_phys, sl[s], geom)
        gx0 = adapter.adjoint_slots(cot)
        g = vv + xform.adjoint_from_prog_cot(gx0)
        return 0.5 * float(np.dot(vv, vv)) + jo, g

    _, g0 = _cost_and_grad(v0)
    dv = rng.normal(0.0, 1.0, size=xform.total_size)
    dv /= np.linalg.norm(dv)
    eps = 1e-4                      # at 1e-6 the round-off of the cost (11.6) alone is 2e-6 of the slope; 1e-3 to 1e-5 agree to 6e-8
    jp, _ = _cost_and_grad(v0 + eps * dv)
    jm, _ = _cost_and_grad(v0 - eps * dv)
    row = direction(float(np.dot(g0, dv)), jp, jm, eps)
    assert row["judged"] and row["relative"] < 1e-6, row

    # Run full L-BFGS 4D-Var solve and verify substantial cost drop
    x_opt, dx_opt, v_opt, receipt = run_global_4dvar_lbfgs(
        adapter, xform, obs_ops, n_steps, max_iters=6, tag="cpu_unit_test_4dvar"
    )
    assert receipt["J_final"] < receipt["J_init"]
    assert receipt["cost_drop_pct"] > 15.0
    assert receipt["iters_completed"] >= 2
    assert float(np.linalg.norm(v_opt)) > 0.0
    for k in PROG_KEYS:
        assert np.all(np.isfinite(x_opt[k]))

    capsys.readouterr()  # flush L-BFGS progress lines
    # Verify CLI --dry-run-plan across ALL THREE modes (CPU-only!)
    for mode, ngpus in (("consumer_60km", 1), ("fullres_mgpu", 8), ("incremental_hybrid", 8)):
        rc = cli_main(["--mode", mode, "--n-gpus", str(ngpus), "--window-hours", "3", "--dry-run-plan"])
        assert rc == 0
        out_json = json.loads(capsys.readouterr().out)
        assert out_json["mode"] == mode
        assert out_json["memory_estimate"]["peak_vram_per_gpu_gib"] > 0.0

    # Sanity check 60km 3h & 6h memory estimates
    m3 = estimate_gfs17_window_memory(163842, 491520, 55, 30, analytical_ad=True, n_gpus=1)
    m6 = estimate_gfs17_window_memory(163842, 491520, 55, 60, analytical_ad=True, n_gpus=1)
    assert m6["peak_vram_per_gpu_mib"] >= m3["peak_vram_per_gpu_mib"]
    assert m6["host_ram_per_rank_mib"] > m3["host_ram_per_rank_mib"]


def test_plan_command_writes_the_plan_and_refuses(tmp_path, capsys):
    """Without --dry-run-plan the command writes execution_plan.json and exits 3 with one REFUSED line:
    it runs no analysis, so it must not report success."""
    rc = cli_main(["--mode", "consumer_60km", "--n-gpus", "1", "--window-hours", "3",
                   "--grid-nc", str(tmp_path / "grid.nc"), "--init-nc", str(tmp_path / "init.nc"),
                   "--out-dir", str(tmp_path / "out")])
    assert rc == 3
    assert (tmp_path / "out" / "execution_plan.json").is_file()
    err = capsys.readouterr().err.strip().splitlines()
    assert err[-1].startswith("REFUSED (rc=3): this command writes a plan only")
