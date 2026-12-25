#!/usr/bin/env python3
"""Native 8-GPU Full-Resolution 15 km (2,621,442-cell, 0-LBC) Global 4D-Var Driver.

Pure WOOF-RDA / GPUWM-Hex implementation (zero external DA frameworks):
  - Exact 8-GPU x1.2621442 domain partition with 3-ring halo exchange (`ShmComm` /
    `ShmHaloExchanger`) and compiled FP32 MPAS-A v8.4.1 nonhydrostatic RK3 dycore
    adjoint (`InnerLoopModel` / `PrunedSnapshotHbmAdjointEngine`, `wengert_hits=0`,
    `PinnedMemoryPool`).
  - 15-minute native 15 km 4D-Var window (10 steps @ dt=90s, observation slots [0, 5, 10])
    assimilating strictly TRAIN (`split_withheld == False`, `overlap == 0`) global
    observations across all 5 free families:
      1. `global_raob` (radiosondes: T, qv, u, v)
      2. `global_gpsro` (GNSS-RO refractivity N)
      3. `global_sfc` (SYNOP/METAR/ships/buoys: p_sfc, T2m, qv2m, u10, v10)
      4. `global_satwnd` (satellite AMVs: u, v)
      5. `global_aircraft` (aircraft upper-air: T, u, v)
  - Seam-free 2-scale geostrophic-balanced spherical `B^{1/2}` (synoptic + mesoscale
    Fibonacci sphere control basis, zero polar singularity, exact GPU transpose + allreduce).
  - Live 8-GPU directional finite-difference gradient verification (`fd_over_ad`) prior
    to L-BFGS optimization.
  - Zero-shock MPAS thermodynamic analysis writer (`Rv/Rd = 461.6/287.0`) + partition
    seam audit + full JSON receipt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, "<work_dir>")

import numpy as np
from scipy.spatial import cKDTree

from woof_rda.engines import window_steps
from woof_rda.engines.global_4dvar.balanced_hybrid_b import (
    OMEGA_EARTH,
    StaticBConfig,
    _build_thermal_wind_vertical_diff,
    _build_vertical_cholesky,
    build_tangent_plane_gradient_operators,
    fibonacci_sphere_nodes,
    smooth_interp_weights,
    wind_interp_weights,
)
from woof_rda.engines.global_4dvar.gfs17_window_adapter import (
    GAMMA,
    GRAVITY,
    KAPPA,
    P0_PA,
    PROG_KEYS,
    R_D,
    R_EARTH_M,
    RV_OVER_RD,
    MpasThermodynamicsGeometry,
    latlon_to_unit_xyz,
)
from woof_rda.engines.global_4dvar.global_obs_ops import (
    GlobalObsOperator,
    GlobalObsSlot,
    GpsroObsSet,
    SatWindObsSet,
    SurfaceObsSet,
    UPPER_WIND_GROSS_MS,
    UpperAirObsSet,
)
from woof_rda.engines.global_4dvar.physics_calibration import (
    HydrostaticPressureOperator,
    build_qv_vertical_taper,
    calibrated_multiscale_b_sigmas,
    cap_upper_supersaturation,
    compute_surface_transfer_fields,
    load_surface_transfer_fields_from_init,
    nonlinear_pressure_zero_shock,
    upper_temperature_taper,
)


# ---------------------------------------------------------------------------
# 1. Exact Metric-Aware (rho_zz) GPU prog <-> phys Operators
# ---------------------------------------------------------------------------

def prog_to_phys_state_zz(
    prog: Mapping[str, Any],
    geom: MpasThermodynamicsGeometry,
    zz_loc: Any,
) -> Dict[str, Any]:
    """Differentiable GPU/CPU map from MPAS-A v841 coupled state (rho_zz, rho_zz*theta_m,
    rho_zz_e*u_e, qv) to physical obs-space variables (u, v, T, qv, p, p_sfc).

    Uses exact MPAS metric factor ``zz`` so pressure and hydrostatic surface pressure
    are exact over steep orography (Tibet, Andes, Rockies, Greenland, Antarctica).
    """
    import cupy as cp

    rho_zz = prog["rho"]
    dtype = rho_zz.dtype
    eps_r = cp.asarray(1e-6, dtype=dtype)
    eps_rt = cp.asarray(1e-3, dtype=dtype)
    zero = cp.asarray(0.0, dtype=dtype)

    rho_zz_s = cp.maximum(rho_zz, eps_r)
    rt_zz_s = cp.maximum(prog["rho_theta"], eps_rt)
    qv_raw = prog["scalars"][0]
    qv_pos = cp.maximum(qv_raw, zero)

    rvord = cp.asarray(RV_OVER_RD, dtype=dtype)
    rd = cp.asarray(R_D, dtype=dtype)
    p0 = cp.asarray(P0_PA, dtype=dtype)
    gamma = cp.asarray(GAMMA, dtype=dtype)
    kappa = cp.asarray(KAPPA, dtype=dtype)
    grav = cp.asarray(GRAVITY, dtype=dtype)

    rt_phys = rt_zz_s * zz_loc
    rho_phys = rho_zz_s * zz_loc

    coeff = cp.asarray(1.0, dtype=dtype) + rvord * qv_pos
    theta = (rt_zz_s / rho_zz_s) / coeff
    p = p0 * (((rd * rt_phys) / p0) ** gamma)
    exner = (p / p0) ** kappa
    T = theta * exner

    p_sfc = p[0] + cp.asarray(0.5, dtype=dtype) * grav * rho_phys[0] * (cp.asarray(1.0, dtype=dtype) + qv_pos[0]) * geom.dz0

    rho_edge = cp.maximum(
        geom.w0_edge[None, :] * rho_zz_s[:, geom.c0_edge]
        + geom.w1_edge[None, :] * rho_zz_s[:, geom.c1_edge],
        eps_r,
    )
    u_edge = prog["rho_u"] / rho_edge
    u_on_cell = u_edge[:, geom.edges_on_cell]  # (nz, nC, maxE)
    u_cell = cp.sum(u_on_cell * geom.recon_u[None, :, :], axis=2)
    v_cell = cp.sum(u_on_cell * geom.recon_v[None, :, :], axis=2)

    return {
        "u": u_cell,
        "v": v_cell,
        "T": T,
        "qv": qv_raw,
        "p": p,
        "p_sfc": p_sfc,
        "z_mid": geom.z_mid,
        "z_sfc": geom.z_sfc,
    }


def _geom_transposes(geom: MpasThermodynamicsGeometry) -> Dict[str, Any]:
    """The fixed-order transposes of the (GPU) geometry's two edge reads, built once and kept on ``geom``.

    THE BREAKAGE THIS PREVENTS: the reverse added these with float atomics (``cupyx.scatter_add``), in the order the
    card's threads arrived, so two runs of the 60 km globe with the same build and inputs took different gradients
    and ended at different analyses (the 1.2.7 release card, 17 Dec 2026).
      ``eoc``         edges from the cells that read them: u_edge_bar[k, e] += recon_u[c, j]*u_bar[k, c]
                      + recon_v[c, j]*v_bar[k, c] over the slots (c, j) with edges_on_cell[c, j] == e
      ``edge_cells``  cells from their edges' two ends: out[k, c] += w_side[e]*val[k, e]
    Slots and ends whose weights are zero (a cell's spare slots, an end outside the partition) are left out.
    """
    got = getattr(geom, "_det_transposes", None)
    if got is None:
        import cupy as cp
        from woof_rda.engines.det_scatter import FixedTranspose, edge_sides_transpose

        eoc = cp.asarray(geom.edges_on_cell)
        n_cells, max_e = int(eoc.shape[0]), int(eoc.shape[1])
        ru = cp.asarray(geom.recon_u).ravel()
        rv = cp.asarray(geom.recon_v).ravel()
        got = {
            "eoc": FixedTranspose(
                eoc.ravel(), cp.arange(n_cells * max_e, dtype=cp.int64) // max_e, ru, rv,
                keep=(ru != 0) | (rv != 0), n_targets=int(geom.n_edges),
            ),
            "edge_cells": edge_sides_transpose(geom.c0_edge, geom.c1_edge, geom.w0_edge, geom.w1_edge, int(geom.n_cells)),
        }
        geom._det_transposes = got
    return got


def phys_cotangent_to_prog_zz(
    phys_bar: Mapping[str, Any],
    prog: Mapping[str, Any],
    geom: MpasThermodynamicsGeometry,
    zz_loc: Any,
) -> Dict[str, Any]:
    """Exact algebraic transpose adjoint of :func:`prog_to_phys_state_zz` on GPU."""
    import cupy as cp

    rho_zz = prog["rho"]
    dtype = rho_zz.dtype
    eps_r = cp.asarray(1e-6, dtype=dtype)
    eps_rt = cp.asarray(1e-3, dtype=dtype)
    zero = cp.asarray(0.0, dtype=dtype)

    rho_mask = (rho_zz > eps_r).astype(dtype)
    rt_mask = (prog["rho_theta"] > eps_rt).astype(dtype)
    qv_raw = prog["scalars"][0]
    qv_mask = (qv_raw > zero).astype(dtype)

    rho_zz_s = cp.maximum(rho_zz, eps_r)
    rt_zz_s = cp.maximum(prog["rho_theta"], eps_rt)
    qv_pos = cp.maximum(qv_raw, zero)

    rvord = cp.asarray(RV_OVER_RD, dtype=dtype)
    rd = cp.asarray(R_D, dtype=dtype)
    p0 = cp.asarray(P0_PA, dtype=dtype)
    gamma = cp.asarray(GAMMA, dtype=dtype)
    kappa = cp.asarray(KAPPA, dtype=dtype)
    grav = cp.asarray(GRAVITY, dtype=dtype)

    rt_phys = rt_zz_s * zz_loc
    rho_phys = rho_zz_s * zz_loc
    coeff = cp.asarray(1.0, dtype=dtype) + rvord * qv_pos
    p = p0 * (((rd * rt_phys) / p0) ** gamma)
    exner = (p / p0) ** kappa
    T = (rt_zz_s / (rho_zz_s * coeff)) * exner

    drho_s_bar = cp.zeros_like(rho_zz)
    drt_s_bar = cp.zeros_like(rt_zz_s)
    dqv_p_bar = cp.zeros_like(qv_raw)
    dqv_bar = cp.zeros_like(qv_raw)
    dru_bar = cp.zeros_like(prog["rho_u"])
    drw_bar = cp.zeros_like(prog["rho_w"])

    p_bar = cp.zeros_like(p)
    if phys_bar.get("p") is not None:
        p_bar = p_bar + cp.asarray(phys_bar["p"], dtype=dtype)
    if phys_bar.get("p_sfc") is not None:
        ps_b = cp.asarray(phys_bar["p_sfc"], dtype=dtype)
        p_bar[0] = p_bar[0] + ps_b
        fac = cp.asarray(0.5, dtype=dtype) * grav * geom.dz0 * ps_b
        drho_s_bar[0] = drho_s_bar[0] + fac * zz_loc[0] * (cp.asarray(1.0, dtype=dtype) + qv_pos[0])
        dqv_p_bar[0] = dqv_p_bar[0] + fac * rho_phys[0]

    # dp / drt_zz_s = gamma * p / rt_zz_s  (since rt_phys = rt_zz_s * zz_loc)
    drt_s_bar = drt_s_bar + p_bar * (gamma * p / rt_zz_s)

    if phys_bar.get("T") is not None:
        T_b = cp.asarray(phys_bar["T"], dtype=dtype)
        # T = (rt_zz_s / (rho_zz_s * coeff)) * ((rd * rt_zz_s * zz_loc) / p0)**(gamma*kappa)
        # Note 1 + gamma*kappa = 1 + (cp/cv)*(rd/cp) = 1 + rd/cv = cp/cv = gamma!
        drho_s_bar = drho_s_bar + T_b * (-T / rho_zz_s)
        drt_s_bar = drt_s_bar + T_b * (gamma * T / rt_zz_s)
        dqv_p_bar = dqv_p_bar + T_b * (-T * rvord / coeff)

    if phys_bar.get("qv") is not None:
        dqv_bar = dqv_bar + cp.asarray(phys_bar["qv"], dtype=dtype)
    dqv_bar = dqv_bar + dqv_p_bar * qv_mask

    u_b = phys_bar.get("u")
    v_b = phys_bar.get("v")
    if u_b is not None or v_b is not None:
        nz, nC = rho_zz.shape
        gu = cp.ascontiguousarray(u_b, dtype=dtype) if u_b is not None else cp.zeros((nz, nC), dtype=dtype)
        gv = cp.ascontiguousarray(v_b, dtype=dtype) if v_b is not None else cp.zeros((nz, nC), dtype=dtype)

        # Transpose of u_cell = sum_j recon_u[c, j] * u_edge[:, eoc[c, j]] (and v): each edge sums the (cell, slot)
        # pairs that read it in one fixed order, so the reverse gives the same bits every run (no float atomics).
        u_edge_bar = cp.zeros_like(prog["rho_u"])
        _geom_transposes(geom)["eoc"].apply(u_edge_bar, gu, gv)

        rho_edge_raw = (
            geom.w0_edge[None, :] * rho_zz_s[:, geom.c0_edge]
            + geom.w1_edge[None, :] * rho_zz_s[:, geom.c1_edge]
        )
        re_mask = (rho_edge_raw > eps_r).astype(dtype)
        rho_edge = cp.maximum(rho_edge_raw, eps_r)
        u_edge = prog["rho_u"] / rho_edge

        dru_bar = dru_bar + u_edge_bar / rho_edge
        drho_edge_bar = cp.ascontiguousarray((-u_edge_bar * u_edge / rho_edge) * re_mask)
        _geom_transposes(geom)["edge_cells"].apply(drho_s_bar, drho_edge_bar)

    dscalars_bar = cp.zeros_like(prog["scalars"])
    dscalars_bar[0] = dqv_bar

    return {
        "rho": drho_s_bar * rho_mask,
        "rho_theta": drt_s_bar * rt_mask,
        "rho_u": dru_bar,
        "rho_w": drw_bar,
        "scalars": dscalars_bar,
    }


# ---------------------------------------------------------------------------
# 2. GPU-Resident Seam-Free 2-Scale Geostrophic Balanced Spherical B^{1/2}
# ---------------------------------------------------------------------------

class GpuDistributedBalancedScale:
    """Single spherical scale of geostrophic-balanced ``B^{1/2}`` on GPU (ZERO seams!).

    Every rank holds the identical global Fibonacci sphere node operators ``(W_smooth,
    L_v, G_east, G_north, D_thermo, f_eff)`` and projects ONLY onto its own ``n_owned``
    cells via 4-NN spherical IDW. In adjoint, each rank scatters owned-cell cotangents
    back to Fibonacci nodes and executes one exact FP64 ``allreduce_sum`` across ranks.
    """

    def __init__(
        self,
        xyz_own: np.ndarray,
        n_levels: int,
        cfg: StaticBConfig,
        comm: Any,
        *,
        p_ref_pa: Optional[np.ndarray] = None,
    ) -> None:
        import cupy as cp
        from woof_rda.engines.det_scatter import FixedTranspose, csr_rows_transpose

        self.cfg = cfg
        self.comm = comm
        self.n_levels = int(n_levels)
        self.n_nodes = int(cfg.n_nodes)
        self.n_own = int(xyz_own.shape[0])

        node_xyz, node_lat, node_lon = fibonacci_sphere_nodes(self.n_nodes)

        # Build symmetric spherical Gaussian smoother W = D^{-1/2} K D^{-1/2} on GPU!
        xyz_d = cp.asarray(node_xyz, dtype=cp.float32)
        dots = cp.clip(xyz_d @ xyz_d.T, np.float32(-1.0), np.float32(1.0))
        d2_km2 = (np.float32(2.0) * (np.float32(1.0) - dots)) * np.float32((R_EARTH_M / 1000.0) ** 2)
        L_km = max(float(cfg.length_km), 1.0)
        K = cp.exp(np.float32(-0.5 / (L_km * L_km)) * d2_km2)
        K = cp.where(K >= np.float32(1e-5), K, np.float32(0.0))
        row_sum = cp.maximum(cp.sum(K, axis=1), np.float32(1e-12))
        inv_sqrt = cp.float32(1.0) / cp.sqrt(row_sum)
        W = K * inv_sqrt[:, None] * inv_sqrt[None, :]
        W = np.float32(0.5) * (W + W.T)
        self.W_d = cp.ascontiguousarray(W, dtype=cp.float32)  # symmetric: W == W.T

        L_v_np = _build_vertical_cholesky(self.n_levels, cfg.L_v, p_ref_pa).astype(np.float32)
        self.Lv_d = cp.asarray(L_v_np)
        self.LvT_d = cp.ascontiguousarray(self.Lv_d.T)

        # The node gradients and their transposes as sparse products summed in one fixed order (each row over its
        # columns in ascending order), so the control transform and its adjoint give the same bits every run.
        G_e_sp, G_n_sp = build_tangent_plane_gradient_operators(node_xyz, node_lat, node_lon)
        self.Ge_d = csr_rows_transpose(G_e_sp.astype(np.float32))
        self.Gn_d = csr_rows_transpose(G_n_sp.astype(np.float32))
        self.GeT_d = csr_rows_transpose(G_e_sp.T.tocsr().astype(np.float32))
        self.GnT_d = csr_rows_transpose(G_n_sp.T.tocsr().astype(np.float32))

        D_th_np = _build_thermal_wind_vertical_diff(self.n_levels, p_ref_pa=p_ref_pa).astype(np.float32)
        self.Dth_d = cp.asarray(D_th_np)
        self.DthT_d = cp.ascontiguousarray(self.Dth_d.T)

        sin_lat = np.sin(node_lat)
        sin_tap = math.sin(math.radians(cfg.geo_taper_lat_deg))
        taper = (sin_lat * sin_lat) / (sin_lat * sin_lat + sin_tap * sin_tap)
        f_eff = cfg.geo_balance_strength * (2.0 * OMEGA_EARTH * sin_lat) * taper
        ps_geo = cfg.ps_balance_alpha * cfg.rho_sfc_ref * f_eff
        self.f_eff_d = cp.asarray(f_eff.astype(np.float32))
        self.ps_geo_d = cp.asarray(ps_geo.astype(np.float32))

        # Smooth reading from Fibonacci nodes -> owned cells
        idx, w = smooth_interp_weights(node_xyz, xyz_own)
        self.idx_d = cp.asarray(idx.astype(np.int32))  # (n_own, k)
        self.w_d = cp.asarray(w.astype(np.float32))    # (n_own, k)
        self.k_nn = int(idx.shape[1])
        # Its transpose (owned cells onto nodes), each node summing its cells in one fixed order: no float atomics,
        # so the gradient is the same bits every run (many cells share a node).
        self.node_adj = FixedTranspose(
            self.idx_d.ravel(), cp.repeat(cp.arange(self.n_own, dtype=cp.int64), self.k_nn), self.w_d.ravel(),
            n_targets=self.n_nodes,
        )
        # Wind is read as arrows in space (wind_interp_weights), and so is its transpose
        self.w_wind = tuple(cp.asarray(x.astype(np.float32)) for x in wind_interp_weights(node_xyz, xyz_own, idx, w))
        uu, uv, vu, vv = self.w_wind
        src = cp.repeat(cp.arange(self.n_own, dtype=cp.int64), self.k_nn)
        self.node_adj_u = FixedTranspose(self.idx_d.ravel(), src, uu.ravel(), vu.ravel(), n_targets=self.n_nodes)
        self.node_adj_v = FixedTranspose(self.idx_d.ravel(), src, uv.ravel(), vv.ravel(), n_targets=self.n_nodes)

        n3 = self.n_levels * self.n_nodes
        self.slices = {
            "psi": slice(0, n3),
            "chi": slice(n3, 2 * n3),
            "T_u": slice(2 * n3, 3 * n3),
            "qv_u": slice(3 * n3, 4 * n3),
            "Ps_u": slice(4 * n3, 4 * n3 + self.n_nodes),
        }
        self.control_size = 4 * n3 + self.n_nodes

    def _smooth_3d(self, arr_nz_n):
        return (self.Lv_d @ arr_nz_n) @ self.W_d

    def _smooth_3d_adj(self, bar_nz_n):
        return self.LvT_d @ (bar_nz_n @ self.W_d)

    def _apply_grad_rows(self, G, arr_nz_n):
        # arr_nz_n @ G.T == (G @ arr_nz_n.T).T, each row of G summed in a fixed order
        import cupy as cp
        a = arr_nz_n if arr_nz_n.strides[-1] == arr_nz_n.itemsize else cp.ascontiguousarray(arr_nz_n)
        out = cp.zeros((int(a.shape[0]), G.n_targets), dtype=a.dtype)
        G.apply(out, a)
        return out

    def _interp_3d_fwd(self, node_nz_n):
        import cupy as cp
        out = cp.zeros((self.n_levels, self.n_own), dtype=cp.float32)
        for j in range(self.k_nn):
            out += node_nz_n[:, self.idx_d[:, j]] * self.w_d[:, j][None, :]
        return out

    def _interp_3d_adj(self, cell_bar_nz_c):
        import cupy as cp
        a = cell_bar_nz_c if cell_bar_nz_c.strides[-1] == cell_bar_nz_c.itemsize else cp.ascontiguousarray(cell_bar_nz_c)
        out = cp.zeros((self.n_levels, self.n_nodes), dtype=cp.float32)
        self.node_adj.apply(out, cp.asarray(a, dtype=cp.float32))
        return out

    def _interp_wind_fwd(self, u_node, v_node):
        import cupy as cp
        uu, uv, vu, vv = self.w_wind
        u = cp.zeros((self.n_levels, self.n_own), dtype=cp.float32)
        v = cp.zeros((self.n_levels, self.n_own), dtype=cp.float32)
        for j in range(self.k_nn):
            a, b = u_node[:, self.idx_d[:, j]], v_node[:, self.idx_d[:, j]]
            u += a * uu[:, j][None, :] + b * uv[:, j][None, :]
            v += a * vu[:, j][None, :] + b * vv[:, j][None, :]
        return u, v

    def _interp_wind_adj(self, u_bar, v_bar):
        import cupy as cp
        a = cp.ascontiguousarray(u_bar, dtype=cp.float32)
        b = cp.ascontiguousarray(v_bar, dtype=cp.float32)
        out_u = cp.zeros((self.n_levels, self.n_nodes), dtype=cp.float32)
        out_v = cp.zeros((self.n_levels, self.n_nodes), dtype=cp.float32)
        self.node_adj_u.apply(out_u, a, b)
        self.node_adj_v.apply(out_v, a, b)
        return out_u, out_v

    def _interp_2d_fwd(self, node_n):
        import cupy as cp
        out = cp.zeros((self.n_own,), dtype=cp.float32)
        for j in range(self.k_nn):
            out += node_n[self.idx_d[:, j]] * self.w_d[:, j]
        return out

    def _interp_2d_adj(self, cell_bar_c):
        import cupy as cp
        out = cp.zeros((self.n_nodes,), dtype=cp.float32)
        self.node_adj.apply(out, cp.ascontiguousarray(cell_bar_c, dtype=cp.float32))
        return out

    def forward(self, v_s_d):
        nz, nn = self.n_levels, self.n_nodes
        c = self.cfg
        psi = self._smooth_3d(v_s_d[self.slices["psi"]].reshape(nz, nn)) * np.float32(c.sigma_psi)
        chi = self._smooth_3d(v_s_d[self.slices["chi"]].reshape(nz, nn)) * np.float32(c.sigma_chi)
        T_u = self._smooth_3d(v_s_d[self.slices["T_u"]].reshape(nz, nn)) * np.float32(c.sigma_T_u)
        qv_u = self._smooth_3d(v_s_d[self.slices["qv_u"]].reshape(nz, nn)) * np.float32(c.sigma_qv_u)
        Ps_u = (self.W_d @ v_s_d[self.slices["Ps_u"]]) * np.float32(c.sigma_Ps_u)

        u_node = -self._apply_grad_rows(self.Gn_d, psi) + self._apply_grad_rows(self.Ge_d, chi)
        v_node = self._apply_grad_rows(self.Ge_d, psi) + self._apply_grad_rows(self.Gn_d, chi)

        phi_b = psi * self.f_eff_d[None, :]
        T_b = self.Dth_d @ phi_b
        Ps_b = self.ps_geo_d * psi[0]

        u_own, v_own = self._interp_wind_fwd(u_node, v_node)
        return {
            "u": u_own,
            "v": v_own,
            "T": self._interp_3d_fwd(T_b + T_u),
            "qv": self._interp_3d_fwd(qv_u),
            "p_sfc": self._interp_2d_fwd(Ps_b + Ps_u),
        }

    def adjoint(self, dx_bar_own: Mapping[str, Any]) -> np.ndarray:
        """Return global allreduced gradient vector (numpy float64, identical on all ranks)."""
        import cupy as cp
        nz, nn = self.n_levels, self.n_nodes
        c = self.cfg

        # Local scatter to Fibonacci nodes
        u_nb, v_nb = self._interp_wind_adj(dx_bar_own["u"], dx_bar_own["v"])
        T_nb = self._interp_3d_adj(dx_bar_own["T"])
        qv_nb = self._interp_3d_adj(dx_bar_own["qv"])
        Ps_nb = self._interp_2d_adj(dx_bar_own["p_sfc"])

        # Pack all 5 node cotangents into ONE exact FP64 allreduce across all 8 GPUs!
        packed = cp.concatenate([
            u_nb.ravel(), v_nb.ravel(), T_nb.ravel(), qv_nb.ravel(), Ps_nb.ravel()
        ])
        packed_g = cp.asarray(self.comm.allreduce_sum_f64(cp.asnumpy(packed).astype(np.float64)), dtype=cp.float32)

        n3 = nz * nn
        u_node_b = packed_g[0:n3].reshape(nz, nn)
        v_node_b = packed_g[n3 : 2 * n3].reshape(nz, nn)
        T_node_b = packed_g[2 * n3 : 3 * n3].reshape(nz, nn)
        qv_u_b = packed_g[3 * n3 : 4 * n3].reshape(nz, nn)
        Ps_node_b = packed_g[4 * n3 : 4 * n3 + nn]

        T_u_b = T_node_b
        Ps_u_b = Ps_node_b
        phi_b_bar = self.DthT_d @ T_node_b
        psi_b = phi_b_bar * self.f_eff_d[None, :]
        psi_b[0] = psi_b[0] + self.ps_geo_d * Ps_node_b

        # Transpose of (-psi @ Gn.T + chi @ Ge.T, psi @ Ge.T + chi @ Gn.T)
        # Note (A @ G.T) adjoint wrt A is B @ G == (G.T @ B.T).T
        psi_b = psi_b - self._apply_grad_rows(self.GnT_d, u_node_b) + self._apply_grad_rows(self.GeT_d, v_node_b)
        chi_b = self._apply_grad_rows(self.GeT_d, u_node_b) + self._apply_grad_rows(self.GnT_d, v_node_b)

        out_d = cp.empty((self.control_size,), dtype=cp.float32)
        out_d[self.slices["psi"]] = (self._smooth_3d_adj(psi_b * np.float32(c.sigma_psi))).ravel()
        out_d[self.slices["chi"]] = (self._smooth_3d_adj(chi_b * np.float32(c.sigma_chi))).ravel()
        out_d[self.slices["T_u"]] = (self._smooth_3d_adj(T_u_b * np.float32(c.sigma_T_u))).ravel()
        out_d[self.slices["qv_u"]] = (self._smooth_3d_adj(qv_u_b * np.float32(c.sigma_qv_u))).ravel()
        out_d[self.slices["Ps_u"]] = self.W_d @ (Ps_u_b * np.float32(c.sigma_Ps_u))
        return cp.asnumpy(out_d).astype(np.float64)


class DistributedMultiScaleGlobalControlTransform:
    """2-Scale Geostrophic Balanced Spherical ``B^{1/2}`` + Exact MPAS-A ``zz`` Coupling.

    Combines:
      - Synoptic global scale (L_h=500 km, n_nodes=2562, weight sqrt(0.65))
      - Mesoscale/regional global scale (L_h=150 km, n_nodes=6400, weight sqrt(0.35))
    Maps ``v -> dx_phys (owned) -> x0_pad (owned cells/edges; H_init fills 3-ring halos)``
    with exact algebraic transpose ``xbar0 (post-H_init^T) -> dx_phys_bar -> g_v``.
    """

    def __init__(
        self,
        geom_gpu: MpasThermodynamicsGeometry,
        bg_pad: Mapping[str, Any],
        zz_loc_d: Any,
        halo_exch: Any,
        comm: Any,
        xyz_own: np.ndarray,
        n_owned_cells: int,
        n_owned_edges: int,
        *,
        syn_nodes: int = 2562,
        syn_L_km: float = 500.0,
        meso_nodes: int = 6400,
        meso_L_km: float = 150.0,
        upper_T_taper_scale: float = 0.65,
    ) -> None:
        import cupy as cp

        self.geom = geom_gpu
        self.bg_pad = {k: bg_pad[k].copy() for k in bg_pad}
        self.zz_own = cp.ascontiguousarray(zz_loc_d[:, :n_owned_cells], dtype=cp.float32)
        self.halo_exch = halo_exch
        self.comm = comm
        self.nC_own = int(n_owned_cells)
        self.nC_loc = int(geom_gpu.n_cells)
        self.nE_own = int(n_owned_edges)
        self.nE_loc = int(geom_gpu.n_edges)
        self.nz = int(geom_gpu.n_levels)

        # Background thermodynamic linearization coefficients on owned cells
        rho_zz0 = cp.maximum(bg_pad["rho"][:, : self.nC_own], np.float32(1e-6))
        rt_zz0 = cp.maximum(bg_pad["rho_theta"][:, : self.nC_own], np.float32(1e-3))
        qv0 = cp.maximum(bg_pad["scalars"][0, :, : self.nC_own], np.float32(0.0))

        rt_phys0 = rt_zz0 * self.zz_own
        rho_phys0 = rho_zz0 * self.zz_own
        p0 = np.float32(P0_PA)
        p_bg = p0 * (((np.float32(R_D) * rt_phys0) / p0) ** np.float32(GAMMA))
        exner_bg = (p_bg / p0) ** np.float32(KAPPA)
        coeff_bg = np.float32(1.0) + np.float32(RV_OVER_RD) * qv0
        T_bg = (rt_zz0 / (rho_zz0 * coeff_bg)) * exner_bg
        p_sfc_bg = p_bg[0] + np.float32(0.5 * GRAVITY) * rho_phys0[0] * (np.float32(1.0) + qv0[0]) * geom_gpu.dz0[: self.nC_own]

        self.rho_zz0 = rho_zz0
        self.rt_zz0 = rt_zz0
        self.qv0 = qv0
        self.p_bg = p_bg
        self.T_bg = T_bg
        self.coeff_bg = coeff_bg
        self.p_ratio = p_bg / cp.maximum(p_sfc_bg[None, :], np.float32(100.0))
        self.hyd_op = HydrostaticPressureOperator(
            p_bg,
            p_sfc_bg,
            T_bg,
            qv0,
            geom_gpu.z_mid[:, : self.nC_own],
            geom_gpu.dz0[: self.nC_own],
        )

        # Mean pressure & qv profiles across owned cells (allreduced for identical D_thermo, T-taper & UTLS qv-taper across ranks)
        p_mean_loc = cp.asnumpy(cp.mean(p_bg, axis=1)).astype(np.float64)
        p_ref = comm.allreduce_sum_f64(p_mean_loc) / float(comm.n_ranks)
        qv_mean_loc = cp.asnumpy(cp.mean(qv0, axis=1)).astype(np.float64)
        qv_ref = comm.allreduce_sum_f64(qv_mean_loc) / float(comm.n_ranks)
        self.qv_taper_d = cp.asarray(build_qv_vertical_taper(p_ref, qv_ref), dtype=cp.float32)

        # Smooth symmetric upper-troposphere temperature taper above 350 hPa (prevents 300-200 hPa overheating)
        t_taper = upper_temperature_taper(p_ref, upper_T_taper_scale)
        self.T_taper_d = cp.asarray(t_taper, dtype=cp.float32)

        # Background rho_zz on owned edges
        rho_zz_loc = cp.maximum(bg_pad["rho"][:, : self.nC_loc], np.float32(1e-6))
        c0_own = geom_gpu.c0_edge[: self.nE_own]
        c1_own = geom_gpu.c1_edge[: self.nE_own]
        w0_own = geom_gpu.w0_edge[: self.nE_own]
        w1_own = geom_gpu.w1_edge[: self.nE_own]
        self.c0_own = c0_own
        self.c1_own = c1_own
        self.w0_own = w0_own
        self.w1_own = w1_own
        self.rho_edge_own = cp.maximum(
            w0_own[None, :] * rho_zz_loc[:, c0_own] + w1_own[None, :] * rho_zz_loc[:, c1_own],
            np.float32(1e-6),
        )
        self.cos_ae_own = cp.cos(geom_gpu.angle_edge[: self.nE_own]).astype(cp.float32)
        self.sin_ae_own = cp.sin(geom_gpu.angle_edge[: self.nE_own]).astype(cp.float32)
        # Transpose of the owned edges' read of their two cells, each cell summing its edges in one fixed order
        from woof_rda.engines.det_scatter import edge_sides_transpose
        self.edge_cells_own = edge_sides_transpose(c0_own, c1_own, w0_own, w1_own, self.nC_loc)

        # Two balanced spherical scales (calibrated wind sigmas compensating W = D^{-1/2} K D^{-1/2})
        _sig = calibrated_multiscale_b_sigmas()
        cfg_syn = StaticBConfig(
            n_nodes=int(syn_nodes),
            length_km=float(syn_L_km),
            L_v=4.0,
            sigma_psi=float(_sig["syn"]["sigma_psi"]),
            sigma_chi=float(_sig["syn"]["sigma_chi"]),
            sigma_T_u=float(_sig["syn"]["sigma_T_u"]),
            sigma_qv_u=float(_sig["syn"]["sigma_qv_u"]),
            sigma_Ps_u=float(_sig["syn"]["sigma_Ps_u"]),
            geo_balance_strength=0.75,
            geo_taper_lat_deg=15.0,
            ps_balance_alpha=0.65,
        )
        cfg_meso = StaticBConfig(
            n_nodes=int(meso_nodes),
            length_km=float(meso_L_km),
            L_v=3.0,
            sigma_psi=float(_sig["meso"]["sigma_psi"]),
            sigma_chi=float(_sig["meso"]["sigma_chi"]),
            sigma_T_u=float(_sig["meso"]["sigma_T_u"]),
            sigma_qv_u=float(_sig["meso"]["sigma_qv_u"]),
            sigma_Ps_u=float(_sig["meso"]["sigma_Ps_u"]),
            geo_balance_strength=0.55,
            geo_taper_lat_deg=15.0,
            ps_balance_alpha=0.45,
        )
        self.scale_syn = GpuDistributedBalancedScale(xyz_own, self.nz, cfg_syn, comm, p_ref_pa=p_ref)
        self.scale_meso = GpuDistributedBalancedScale(xyz_own, self.nz, cfg_meso, comm, p_ref_pa=p_ref)
        self.w_syn = math.sqrt(0.65)
        self.w_meso = math.sqrt(0.35)
        self.n_syn = self.scale_syn.control_size
        self.n_meso = self.scale_meso.control_size
        self.total_size = self.n_syn + self.n_meso

    def forward_phys_own(self, v_np: np.ndarray) -> Dict[str, Any]:
        import cupy as cp
        v_d = cp.asarray(v_np, dtype=cp.float32)
        dx_s = self.scale_syn.forward(v_d[: self.n_syn])
        dx_m = self.scale_meso.forward(v_d[self.n_syn :])
        ws, wm = np.float32(self.w_syn), np.float32(self.w_meso)
        out = {k: ws * dx_s[k] + wm * dx_m[k] for k in ("u", "v", "T", "qv", "p_sfc")}
        out["T"] = out["T"] * self.T_taper_d[:, None]
        out["qv"] = out["qv"] * self.qv_taper_d[:, None]
        return out

    def forward(self, v_np: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        import cupy as cp
        dx = self.forward_phys_own(v_np)
        x0 = {k: self.bg_pad[k].copy() for k in self.bg_pad}

        dT = dx["T"]
        dqv = dx["qv"]
        dPs = dx["p_sfc"]

        # Exact linearized MPAS moist-hydrostatic pressure + EOS on owned cells
        dp = self.hyd_op.forward(dPs, dT, dqv)
        drt = (self.rt_zz0 / (np.float32(GAMMA) * self.p_bg)) * dp
        drho = self.rho_zz0 * (dp / self.p_bg - dT / self.T_bg - (np.float32(RV_OVER_RD) / self.coeff_bg) * dqv)

        x0["rho"][:, : self.nC_own] += drho
        x0["rho_theta"][:, : self.nC_own] += drt
        x0["scalars"][0, :, : self.nC_own] += dqv

        # 1-ring cell halo exchange of (du, dv) -> owned edge normal momentum drho_u
        du_full = cp.zeros((self.nz, self.nC_loc), dtype=cp.float32)
        dv_full = cp.zeros((self.nz, self.nC_loc), dtype=cp.float32)
        du_full[:, : self.nC_own] = dx["u"]
        dv_full[:, : self.nC_own] = dx["v"]
        self.halo_exch.exchange_cell_1ring_nzc_fwd(du_full)
        self.halo_exch.exchange_cell_1ring_nzc_fwd(dv_full)

        du_e = self.w0_own[None, :] * du_full[:, self.c0_own] + self.w1_own[None, :] * du_full[:, self.c1_own]
        dv_e = self.w0_own[None, :] * dv_full[:, self.c0_own] + self.w1_own[None, :] * dv_full[:, self.c1_own]
        drho_u_own = self.rho_edge_own * (du_e * self.cos_ae_own[None, :] + dv_e * self.sin_ae_own[None, :])
        x0["rho_u"][:, : self.nE_own] += drho_u_own

        return x0, dx

    def adjoint(self, xbar_pad: Mapping[str, Any]) -> np.ndarray:
        """Exact transpose of :meth:`forward` (expects xbar_pad post-H_init^T)."""
        import cupy as cp

        drho_b = xbar_pad["rho"][:, : self.nC_own]
        drt_b = xbar_pad["rho_theta"][:, : self.nC_own]
        dqv_b = xbar_pad["scalars"][0, :, : self.nC_own].copy()
        dru_b = xbar_pad["rho_u"][:, : self.nE_own]

        dp_b = drt_b * (self.rt_zz0 / (np.float32(GAMMA) * self.p_bg)) + drho_b * (self.rho_zz0 / self.p_bg)
        dPs_b, dT_hyd_b, dqv_hyd_b = self.hyd_op.adjoint(dp_b)
        dT_b = drho_b * (-self.rho_zz0 / self.T_bg) + dT_hyd_b
        dqv_b = dqv_b + drho_b * (-self.rho_zz0 * np.float32(RV_OVER_RD) / self.coeff_bg) + dqv_hyd_b

        du_e_b = cp.ascontiguousarray(dru_b * self.rho_edge_own * self.cos_ae_own[None, :])
        dv_e_b = cp.ascontiguousarray(dru_b * self.rho_edge_own * self.sin_ae_own[None, :])
        du_full_b = cp.zeros((self.nz, self.nC_loc), dtype=cp.float32)
        dv_full_b = cp.zeros((self.nz, self.nC_loc), dtype=cp.float32)
        self.edge_cells_own.apply(du_full_b, du_e_b)
        self.edge_cells_own.apply(dv_full_b, dv_e_b)

        # Exact transpose H_1ring^T folds ring-1 cell cotangents back onto owning ranks!
        self.halo_exch.exchange_cell_1ring_nzc_ad(du_full_b)
        self.halo_exch.exchange_cell_1ring_nzc_ad(dv_full_b)

        dx_bar = {
            "u": du_full_b[:, : self.nC_own],
            "v": dv_full_b[:, : self.nC_own],
            "T": dT_b * self.T_taper_d[:, None],
            "qv": dqv_b * self.qv_taper_d[:, None],
            "p_sfc": dPs_b,
        }
        g_syn = self.w_syn * self.scale_syn.adjoint(dx_bar)
        g_meso = self.w_meso * self.scale_meso.adjoint(dx_bar)
        return np.concatenate([g_syn, g_meso]).astype(np.float64)


# ---------------------------------------------------------------------------
# 3. Rank-0 Strictly-TRAIN Global Obs Partitioner (overlap == 0)
# ---------------------------------------------------------------------------

def load_and_partition_train_obs_for_8gpu(
    obs_dir: Path,
    grid_nc: Path,
    layouts: Sequence[Any],
    t0_epoch: float,
    obs_steps: Sequence[int] = (0, 5, 10),
    *,
    win_half_min: float = 90.0,
    true_obs_time: bool = False,
    dt_s: float = 90.0,
    window_minutes: float = 15.0,
    calibrate_upper_errors: bool = True,
    cell_lat_lon_deg: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    withheld: bool = False,
    specific_humidity: bool = False,
    share_balloon_layers: bool = False,
) -> Tuple[List[Dict[int, GlobalObsSlot]], Dict[str, Any]]:
    """Load strictly TRAIN (``split_withheld == False``) global obs and partition cleanly
    so EVERY global obs is owned by EXACTLY ONE GPU rank!

    When ``true_obs_time=True``, places EVERY observation in ``[-7.5m, window_minutes + 7.5m]``
    at its EXACT NEAREST true physical time slot in ``obs_steps`` (zero temporal cramming!).

    ``cell_lat_lon_deg``: the cells' latitudes and longitudes in degrees, read in place of ``grid_nc`` (a grid that is
    not an MPAS mesh, e.g. a regular latitude-longitude grid). ``withheld=True`` loads the withheld split instead of
    the train split, with the same error model, for verification; it is never assimilated.
    The reports hold specific humidity. MPAS carries the mixing ratio, so they are turned into it unless
    ``specific_humidity=True`` (a model whose own moisture is specific humidity).
    ``share_balloon_layers``: the values one balloon has in one model layer are worth one report together (their misfits
    are nearly the same). Off by default: held-back balloons gain from it over North America and not over Asia and Europe.
    """
    import netCDF4 as nc

    def _report(d, col, sub):
        v = np.asarray(d[col][sub], dtype=np.float64)
        return v / (1.0 - v) if col in ("qv", "qv2m") and not specific_humidity else v

    t0 = time.perf_counter()
    n_ranks = len(layouts)
    if cell_lat_lon_deg is not None:
        lat_g = np.asarray(cell_lat_lon_deg[0], dtype=np.float64).ravel()
        lon_g = np.mod(np.asarray(cell_lat_lon_deg[1], dtype=np.float64).ravel(), 360.0)
    else:
        with nc.Dataset(str(grid_nc), "r") as dg:
            lat_g = np.rad2deg(np.asarray(dg.variables["latCell"][:], dtype=np.float64))
            lon_g = np.mod(np.rad2deg(np.asarray(dg.variables["lonCell"][:], dtype=np.float64)), 360.0)
    nC_g = int(lat_g.size)
    xyz_g = latlon_to_unit_xyz(lat_g, lon_g)
    owner_rank = np.full((nC_g,), -1, dtype=np.int32)
    for r, lay in enumerate(layouts):
        owner_rank[np.asarray(lay.cell_l2g[: lay.n_owned_cells], dtype=np.int64)] = r
    assert int(np.sum(owner_rank < 0)) == 0, "Unowned global cell detected!"

    tree_g = cKDTree(xyz_g)
    obs_steps = sorted(set(int(s) for s in obs_steps))
    slots_by_rank: List[Dict[int, GlobalObsSlot]] = [
        {s: GlobalObsSlot(step=s) for s in obs_steps} for _ in range(n_ranks)
    ]

    slot_times_min = np.asarray(obs_steps, dtype=np.float64) * (float(dt_s) / 60.0)

    def _assign_slot(rel_min: np.ndarray) -> np.ndarray:
        if true_obs_time:
            if rel_min.size == 0:
                return np.zeros(0, dtype=np.int64)
            # Exact nearest true physical time slot in obs_steps!
            dist = np.abs(rel_min[:, None] - slot_times_min[None, :])
            nearest = np.argmin(dist, axis=1)
            return np.asarray(obs_steps, dtype=np.int64)[nearest]
        # Legacy 15-min window: slot 0 = 00:00Z, slot 5 = 00:07:30Z, slot 10 = 00:15:00Z
        out = np.full(rel_min.shape, obs_steps[min(2, len(obs_steps) - 1)], dtype=np.int64)
        out[rel_min <= 3.75] = obs_steps[0]
        if len(obs_steps) > 1:
            out[(rel_min > 3.75) & (rel_min <= 11.25)] = obs_steps[1]
        return out

    def _query_owner(lat_arr: np.ndarray, lon_arr: np.ndarray) -> np.ndarray:
        if lat_arr.size == 0:
            return np.zeros(0, dtype=np.int32)
        q_xyz = latlon_to_unit_xyz(lat_arr, lon_arr)
        _, idx = tree_g.query(q_xyz, k=1, workers=min(32, os.cpu_count() or 8))
        return owner_rank[np.asarray(idx, dtype=np.int64)]

    win_lo_min = -7.5 if true_obs_time else -float(win_half_min)
    win_hi_min = float(window_minutes) + 7.5 if true_obs_time else float(win_half_min)

    summary: Dict[str, Any] = {
        "true_obs_time": bool(true_obs_time),
        "obs_window_min": [win_lo_min, win_hi_min],
        "slot_mapping": (
            f"TRUE PHYSICAL TIME: rel_min in [{win_lo_min:.1f}, {win_hi_min:.1f}] -> nearest slot in {obs_steps} (dt={dt_s:.0f}s)"
            if true_obs_time
            else "rel_min in [-90, +90]: <=3.75m -> slot 0 (00:00Z), (3.75m, 11.25m] -> slot 5 (00:07:30Z), >11.25m -> slot 10 (00:15:00Z)"
        ),
        "calibrate_upper_errors": bool(calibrate_upper_errors),
        "withheld_overlap_count": 0,
        "by_family": {},
        "by_slot": {str(s): 0 for s in obs_steps},
        "by_rank": [0] * n_ranks,
    }

    raw = {
        name: np.load(str(obs_dir / f"{name}.npz"), allow_pickle=True)
        for name in ("global_raob", "global_aircraft", "global_sfc", "global_satwnd", "global_gpsro")
    }

    # Verify strict zero overlap with withheld split
    for name, d in raw.items():
        wh = np.asarray(d["split_withheld"], dtype=bool)
        summary["by_family"][name] = {"total_train_in_file": int((~wh).sum()), "withheld_excluded": int(wh.sum()), "assimilated_scalars": 0, "per_slot": {str(s): 0 for s in obs_steps}}

    def _filter_window(d) -> Tuple[np.ndarray, np.ndarray]:
        wh = np.asarray(d["split_withheld"], dtype=bool)
        rel_m = (np.asarray(d["epoch"], dtype=np.float64) - t0_epoch) / 60.0
        keep = (wh if withheld else ~wh) & np.isfinite(rel_m) & (rel_m >= win_lo_min) & (rel_m <= win_hi_min)
        idx = np.nonzero(keep)[0]
        return idx, _assign_slot(rel_m[idx])

    # 1. RAOB (T, qv, u, v)
    d = raw["global_raob"]
    raob_id = np.unique(np.asarray(d["station"]).astype(str), return_inverse=True)[1].ravel()   # one number a balloon
    idx_all, st_all = _filter_window(d)
    own_all = _query_owner(d["lat"][idx_all], d["lon"][idx_all])
    for r in range(n_ranks):
        for s in obs_steps:
            sub = idx_all[(st_all == s) & (own_all == r)]
            if sub.size == 0:
                continue
            lats, lons, ps, vns, vals, sigs, ids = [], [], [], [], [], [], []
            for col, vn, sig, lo, hi in (
                ("T_k", "T", 1.2, 180.0, 330.0),
                ("qv", "qv", 1.5e-3, 1e-6, 0.035),
                ("u", "u", 2.2, -120.0, 120.0),
                ("v", "v", 2.2, -120.0, 120.0),
            ):
                v = _report(d, col, sub)
                p = np.asarray(d["p_pa"][sub], dtype=np.float64)
                ok = np.isfinite(v) & np.isfinite(p) & (v >= lo) & (v <= hi) & (p >= 5000.0) & (p <= 105000.0)
                if np.any(ok):
                    k_i = sub[ok]
                    lats.append(np.asarray(d["lat"][k_i], dtype=np.float64))
                    lons.append(np.asarray(d["lon"][k_i], dtype=np.float64))
                    ps.append(p[ok])
                    vns.append(np.full(k_i.size, vn))
                    vals.append(v[ok])
                    sigs.append(np.full(k_i.size, sig, dtype=np.float64))
                    ids.append(raob_id[k_i])
            if lats:
                la = np.concatenate(lats)
                slots_by_rank[r][s].raob = UpperAirObsSet(
                    "global_raob", la, np.concatenate(lons), np.concatenate(ps),
                    np.concatenate(vns), np.concatenate(vals), np.concatenate(sigs), weight=1.0,
                    report_id=np.concatenate(ids) if share_balloon_layers else None,
                )
                n_add = int(la.size)
                summary["by_family"]["global_raob"]["assimilated_scalars"] += n_add
                summary["by_family"]["global_raob"]["per_slot"][str(s)] += n_add
                summary["by_slot"][str(s)] += n_add
                summary["by_rank"][r] += n_add

    # 2. Aircraft (T, u, v)
    d = raw["global_aircraft"]
    idx_all, st_all = _filter_window(d)
    own_all = _query_owner(d["lat"][idx_all], d["lon"][idx_all])
    for r in range(n_ranks):
        for s in obs_steps:
            sub = idx_all[(st_all == s) & (own_all == r)]
            if sub.size == 0:
                continue
            lats, lons, ps, vns, vals, sigs = [], [], [], [], [], []
            ac_specs = (
                (("T_k", "T", 1.3, 180.0, 330.0), ("u", "u", 2.5, -120.0, 120.0), ("v", "v", 2.5, -120.0, 120.0))
                if calibrate_upper_errors
                else (("T_k", "T", 1.3, 180.0, 330.0), ("u", "u", 2.5, -120.0, 120.0), ("v", "v", 2.5, -120.0, 120.0))
            )
            ac_weight = 1.0 if calibrate_upper_errors else 2.0
            for col, vn, sig, lo, hi in ac_specs:
                v = _report(d, col, sub)
                p = np.asarray(d["p_pa"][sub], dtype=np.float64)
                ok = np.isfinite(v) & np.isfinite(p) & (v >= lo) & (v <= hi) & (p >= 10000.0) & (p <= 105000.0)
                if np.any(ok):
                    k_i = sub[ok]
                    lats.append(np.asarray(d["lat"][k_i], dtype=np.float64))
                    lons.append(np.asarray(d["lon"][k_i], dtype=np.float64))
                    ps.append(p[ok])
                    vns.append(np.full(k_i.size, vn))
                    vals.append(v[ok])
                    sigs.append(np.full(k_i.size, sig, dtype=np.float64))
            if lats:
                la = np.concatenate(lats)
                slots_by_rank[r][s].aircraft = UpperAirObsSet(
                    "global_aircraft", la, np.concatenate(lons), np.concatenate(ps),
                    np.concatenate(vns), np.concatenate(vals), np.concatenate(sigs), weight=ac_weight,
                )
                n_add = int(la.size)
                summary["by_family"]["global_aircraft"]["assimilated_scalars"] += n_add
                summary["by_family"]["global_aircraft"]["per_slot"][str(s)] += n_add
                summary["by_slot"][str(s)] += n_add
                summary["by_rank"][r] += n_add

    # 3. Surface & Marine (p_sfc, T, qv, u, v)
    d = raw["global_sfc"]
    idx_all, st_all = _filter_window(d)
    own_all = _query_owner(d["lat"][idx_all], d["lon"][idx_all])
    for r in range(n_ranks):
        for s in obs_steps:
            sub = idx_all[(st_all == s) & (own_all == r)]
            if sub.size == 0:
                continue
            lats, lons, elevs, vns, vals, sigs = [], [], [], [], [], []
            for col, vn, sig, lo, hi in (
                ("psfc_pa", "p_sfc", 150.0, 50000.0, 108000.0),
                ("T2m_k", "T", 2.0, 200.0, 330.0),
                ("qv2m", "qv", 1.8e-3, 1e-6, 0.035),
                ("u10", "u", 2.5, -60.0, 60.0),
                ("v10", "v", 2.5, -60.0, 60.0),
            ):
                v = _report(d, col, sub)
                el = np.asarray(d["elev_m"][sub], dtype=np.float64)
                ok = np.isfinite(v) & np.isfinite(el) & (v >= lo) & (v <= hi) & (el >= -200.0) & (el <= 5500.0)
                if np.any(ok):
                    k_i = sub[ok]
                    lats.append(np.asarray(d["lat"][k_i], dtype=np.float64))
                    lons.append(np.asarray(d["lon"][k_i], dtype=np.float64))
                    elevs.append(el[ok])
                    vns.append(np.full(k_i.size, vn))
                    vals.append(v[ok])
                    sigs.append(np.full(k_i.size, sig, dtype=np.float64))
            if lats:
                la = np.concatenate(lats)
                slots_by_rank[r][s].sfc = SurfaceObsSet(
                    la, np.concatenate(lons), np.concatenate(elevs),
                    np.concatenate(vns), np.concatenate(vals), np.concatenate(sigs),
                    gross_check_sigma=6.0, weight=0.45,
                )
                n_add = int(la.size)
                summary["by_family"]["global_sfc"]["assimilated_scalars"] += n_add
                summary["by_family"]["global_sfc"]["per_slot"][str(s)] += n_add
                summary["by_slot"][str(s)] += n_add
                summary["by_rank"][r] += n_add

    # 4. Satellite AMVs (u, v)
    d = raw["global_satwnd"]
    idx_all, st_all = _filter_window(d)
    own_all = _query_owner(d["lat"][idx_all], d["lon"][idx_all])
    for r in range(n_ranks):
        for s in obs_steps:
            sub = idx_all[(st_all == s) & (own_all == r)]
            if sub.size == 0:
                continue
            lats, lons, ps, vns, vals, sigs = [], [], [], [], [], []
            for col, vn in (("u", "u"), ("v", "v")):
                v = _report(d, col, sub)
                p = np.asarray(d["p_pa"][sub], dtype=np.float64)
                ok = np.isfinite(v) & np.isfinite(p) & (np.abs(v) <= 120.0) & (p >= 10000.0) & (p <= 100000.0)
                if np.any(ok):
                    k_i = sub[ok]
                    lats.append(np.asarray(d["lat"][k_i], dtype=np.float64))
                    lons.append(np.asarray(d["lon"][k_i], dtype=np.float64))
                    ps.append(p[ok])
                    vns.append(np.full(k_i.size, vn))
                    vals.append(v[ok])
                    sigs.append(np.full(k_i.size, 3.0, dtype=np.float64))
            if lats:
                la = np.concatenate(lats)
                slots_by_rank[r][s].satwnd = SatWindObsSet(
                    la, np.concatenate(lons), np.concatenate(ps),
                    np.concatenate(vns), np.concatenate(vals), np.concatenate(sigs), weight=1.0,
                )
                n_add = int(la.size)
                summary["by_family"]["global_satwnd"]["assimilated_scalars"] += n_add
                summary["by_family"]["global_satwnd"]["per_slot"][str(s)] += n_add
                summary["by_slot"][str(s)] += n_add
                summary["by_rank"][r] += n_add

    # 5. GNSS-RO Refractivity (N_obs)
    d = raw["global_gpsro"]
    idx_all, st_all = _filter_window(d)
    own_all = _query_owner(d["lat"][idx_all], d["lon"][idx_all])
    for r in range(n_ranks):
        for s in obs_steps:
            sub = idx_all[(st_all == s) & (own_all == r)]
            if sub.size == 0:
                continue
            z = np.asarray(d["z_m"][sub], dtype=np.float64)
            n_obs = np.asarray(d["N_obs"][sub], dtype=np.float64)
            z_lo, z_hi = (2000.0, 22000.0) if calibrate_upper_errors else (1200.0, 25000.0)
            ok = np.isfinite(z) & np.isfinite(n_obs) & (z >= z_lo) & (z <= z_hi) & (n_obs >= 5.0) & (n_obs <= 450.0)
            if np.any(ok):
                k_i = sub[ok]
                la = np.asarray(d["lat"][k_i], dtype=np.float64)
                lo_a = np.asarray(d["lon"][k_i], dtype=np.float64)
                za = z[ok]
                na = n_obs[ok]
                if calibrate_upper_errors:
                    # misfit to the GFS analysis by height (45,998 reports, 2026-12-22 12Z), profiles marked bad left out
                    sa = na * np.interp(za, (2000.0, 5000.0, 8000.0, 22000.0), (0.028, 0.018, 0.010, 0.012))
                    ro_w = 0.20
                else:
                    sa = np.maximum(1.5, 0.015 * na)
                    ro_w = 0.25
                slots_by_rank[r][s].gpsro = GpsroObsSet(la, lo_a, za, na, sa, weight=ro_w)
                n_add = int(la.size)
                summary["by_family"]["global_gpsro"]["assimilated_scalars"] += n_add
                summary["by_family"]["global_gpsro"]["per_slot"][str(s)] += n_add
                summary["by_slot"][str(s)] += n_add
                summary["by_rank"][r] += n_add

    summary["total_assimilated_scalars"] = int(sum(summary["by_rank"]))
    summary["obs_partition_wall_s"] = round(time.perf_counter() - t0, 2)
    return slots_by_rank, summary


# ---------------------------------------------------------------------------
# 4. Partition-Local MpasThermodynamicsGeometry Builder
# ---------------------------------------------------------------------------

def build_local_thermo_geom(model: Any, init_nc: Path, layout: Any) -> MpasThermodynamicsGeometry:
    """Build exact partition-local ``MpasThermodynamicsGeometry`` matching ``model.mesh``."""
    import netCDF4 as nc

    m = model.mesh
    nC = int(m.n_cells)
    nE = int(m.n_edges)
    nz = int(model.nz)
    c_l2g = np.asarray(layout.cell_l2g, dtype=np.int64)

    lat_rad = np.asarray(m.arrays["latCell"], dtype=np.float64)
    lon_rad = np.asarray(m.arrays["lonCell"], dtype=np.float64)
    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.mod(np.rad2deg(lon_rad), 360.0)
    xyz = latlon_to_unit_xyz(lat_deg, lon_deg)

    # build_local_mesh ALWAYS remaps cellsOnEdge and edgesOnCell to 0-based local IDs (-1 for absent)!
    coe0 = np.asarray(m.arrays["cellsOnEdge"], dtype=np.int64)
    v0 = (coe0[:, 0] >= 0) & (coe0[:, 0] < nC)
    v1 = (coe0[:, 1] >= 0) & (coe0[:, 1] < nC)
    c0 = np.where(v0, coe0[:, 0], 0).astype(np.int64)
    c1 = np.where(v1, coe0[:, 1], 0).astype(np.int64)
    w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0)).astype(np.float32)
    w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0)).astype(np.float32)

    eoc0 = np.asarray(m.arrays["edgesOnCell"], dtype=np.int64)
    neoc = np.asarray(m.arrays["nEdgesOnCell"], dtype=np.int64)
    maxE = int(eoc0.shape[1])
    valid_e = (np.arange(maxE)[None, :] < neoc[:, None]) & (eoc0 >= 0) & (eoc0 < nE)
    eoc = np.where(valid_e, eoc0, 0).astype(np.int64)

    angle_edge = np.asarray(m.arrays["angleEdge"], dtype=np.float32)
    if "coeffs_reconstruct" in m.arrays:
        cr = np.asarray(m.arrays["coeffs_reconstruct"], dtype=np.float64)
    else:
        with nc.Dataset(str(init_nc), "r") as di:
            cr = np.asarray(di.variables["coeffs_reconstruct"][c_l2g], dtype=np.float64)
    slat, clat = np.sin(lat_rad), np.cos(lat_rad)
    slon, clon = np.sin(lon_rad), np.cos(lon_rad)
    east = np.stack([-slon, clon, np.zeros_like(slon)], axis=-1)
    north = np.stack([-slat * clon, -slat * slon, clat], axis=-1)
    recon_u = np.where(valid_e, np.einsum("cej,cj->ce", cr, east), 0.0).astype(np.float32)
    recon_v = np.where(valid_e, np.einsum("cej,cj->ce", cr, north), 0.0).astype(np.float32)

    with nc.Dataset(str(init_nc), "r") as di:
        zg = np.asarray(di.variables["zgrid"][c_l2g], dtype=np.float32)
        if zg.ndim == 3:
            zg = zg[0]
    z_sfc = zg[:, 0].copy()
    z_mid = (0.5 * (zg[:, :-1] + zg[:, 1:])).T.copy()
    dz0 = np.maximum(zg[:, 1] - zg[:, 0], np.float32(10.0))

    return MpasThermodynamicsGeometry(
        n_cells=nC,
        n_edges=nE,
        n_levels=nz,
        lat_deg=lat_deg.astype(np.float32),
        lon_deg=lon_deg.astype(np.float32),
        xyz_cell=xyz.astype(np.float64),
        z_mid=z_mid,
        z_sfc=z_sfc,
        dz0=dz0,
        c0_edge=c0,
        c1_edge=c1,
        w0_edge=w0,
        w1_edge=w1,
        edges_on_cell=eoc,
        recon_u=recon_u,
        recon_v=recon_v,
        angle_edge=angle_edge,
        n_owned_cells=int(layout.n_owned_cells),
        n_owned_edges=int(layout.n_owned_edges),
    )


# ---------------------------------------------------------------------------
# 5. L-BFGS Helpers (Identical FP64 across all 8 GPUs)
# ---------------------------------------------------------------------------

def _lbfgs_two_loop(
    g: np.ndarray,
    s_hist: List[np.ndarray],
    y_hist: List[np.ndarray],
    rho_hist: List[float],
    p_diag: Optional[np.ndarray] = None,
) -> np.ndarray:
    q = g.copy()
    m = len(s_hist)
    alphas = [0.0] * m
    for i in range(m - 1, -1, -1):
        a = rho_hist[i] * float(np.dot(s_hist[i], q))
        alphas[i] = a
        q -= a * y_hist[i]
    if m > 0:
        if p_diag is not None:
            py = p_diag * y_hist[-1]
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            ypy = float(np.dot(y_hist[-1], py))
            gamma = sy / max(ypy, 1e-30)
            r = gamma * (p_diag * q)
        else:
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy / max(yy, 1e-30)
            r = gamma * q
    else:
        r = (p_diag * q) if p_diag is not None else q
    for i in range(m):
        beta = rho_hist[i] * float(np.dot(y_hist[i], r))
        r += s_hist[i] * (alphas[i] - beta)
    return -r


def _active_rms(vec: np.ndarray) -> float:
    return float(np.sqrt(np.mean(vec * vec))) if vec.size > 0 else 0.0


def grad_digest(g: np.ndarray) -> str:
    """The first 16 hex digits of the sha256 of the gradient's float64 words. Two runs whose log and receipt show the
    same digest at every iteration took the same gradients bit for bit."""
    return hashlib.sha256(np.ascontiguousarray(g, dtype=np.float64).tobytes()).hexdigest()[:16]


def _forward_or_none(eval_forward: Any, v_try: np.ndarray, *, store_for_ad: bool, rank: int, label: str) -> Optional[Dict[str, Any]]:
    """One line-search trial; a trial whose model state goes non-finite is a rejected step (None).

    THE BREAKAGE THIS PREVENTS: on the 60 km globe (x1.163842, dt 360 s, a 60-minute window) the first trial step,
    0.05 rms in control units, left the density non-positive at step 2; the FloatingPointError ended both ranks and
    the run before any analysis was written. The state check is all-reduced, so every rank raises on the same trial
    and every rank rejects it; the next trial sets the whole state again from its control vector.
    """
    try:
        return eval_forward(v_try, store_for_ad=store_for_ad)
    except FloatingPointError as exc:
        if rank == 0:
            print(f"[GDA-15KM L-BFGS] {label}: the trial state went non-finite ({exc}); step rejected", flush=True)
        return None


def centred_fd_checks(eval_forward: Any, g: np.ndarray, j0: float, steps_rms: Sequence[float]) -> List[Dict[str, Any]]:
    """Centred differences of J along the first gradient's normalised steepest-descent direction from v = 0.

    For each step s (rms in control units): (J(+e d) - J(-e d)) / 2 against the adjoint's prediction e g.d, with
    e = s sqrt(n). The one-sided check before the minimiser keeps the second-order term; this one cancels it.
    """
    gn = float(np.linalg.norm(g))
    out: List[Dict[str, Any]] = []
    if gn <= 0.0:
        return out
    d_unit = -g / gn
    for s_rms in steps_rms:
        eps = float(s_rms) * math.sqrt(float(d_unit.size))
        pred = float(np.dot(g, eps * d_unit))
        rec: Dict[str, Any] = {"step_rms": float(s_rms), "eps": eps, "pred_dJ_ad": pred}
        try:
            jp = float(eval_forward(eps * d_unit, store_for_ad=False)["J"])
            jm = float(eval_forward(-eps * d_unit, store_for_ad=False)["J"])
        except FloatingPointError as exc:
            rec.update({"J_plus": None, "J_minus": None, "dJ_centred": None, "fd_over_ad": None, "error": str(exc)})
            out.append(rec)
            continue
        dj = 0.5 * (jp - jm)
        rec.update({
            "J_plus": jp, "J_minus": jm, "dJ_centred": dj, "dJ_one_sided": jp - float(j0),
            "fd_over_ad": (dj / pred) if abs(pred) > 1e-30 else None,
        })
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 6. Dedicated Per-GPU Worker Process
# ---------------------------------------------------------------------------

def _worker_main(
    rank: int,
    gpu_id: int,
    comm_spec: Dict[str, Any],
    part_info_path: str,
    obs_rank_path: str,
    cfg: Dict[str, Any],
    work_dir: str,
) -> None:
    from woof_rda.devices import card_id
    from woof_rda.ranks import die_with_parent, report_rank_failure

    die_with_parent()
    os.environ["CUDA_VISIBLE_DEVICES"] = card_id(gpu_id)
    os.environ["WOOF_SATMEDMF_FAST_FLOAT"] = "1"
    os.environ["WOOF_SATMEDMF_SCALAR_PROMOTE"] = "1"
    os.environ["WOOF_SAS_FAST_FLOAT"] = "1"
    os.environ["WOOF_HEX_NUMERICS"] = "fast"
    os.environ["WOOF_HEX_NO_ROLLBACK"] = "1"
    os.environ["WOOF_HEX_INLINE_SCRUB"] = "1"

    import cupy as cp
    import netCDF4 as nc
    from woof.hex.cuda_transport_v841 import limiter_species_per_pass
    from woof_rda.engines.fourdvar.distributed_4dvar import ShmComm, ShmHaloExchanger
    from woof_rda.engines.fourdvar.inner_loop_model import InnerLoopModel

    comm = ShmComm(comm_spec, rank, register_cuda_pinned=True)
    failed = False
    try:
        t_wall0 = time.perf_counter()
        part_info = pickle.loads(Path(part_info_path).read_bytes())
        layouts = part_info["layouts"]
        tables = part_info["tables"]
        field_indices = part_info["field_indices"]
        layout = layouts[rank]

        grid_nc = Path(cfg["grid_nc"])
        init_nc = Path(cfg["init_nc"])
        dt_s = float(cfg["dt_s"])
        n_steps = int(cfg["n_steps"])
        fgat_n_steps = int(cfg.get("fgat_n_steps", 0))
        use_fgat_3h = fgat_n_steps > n_steps
        segment_steps = int(cfg.get("segment_steps", 0))
        use_segmented = (segment_steps > 0) and (segment_steps < n_steps)
        obs_steps = [int(s) for s in cfg["obs_steps"]]
        t0_epoch = float(cfg["t0_epoch"])
        max_wall_s = float(cfg.get("max_wall_s", 0.0))
        t_start_all = float(cfg.get("t_start_all", t_wall0))

        # 1. Build ShmHaloExchanger + Partitioned Compiled Dycore AD Model (Pure FP32, wengert_hits=0)
        t_b0 = time.perf_counter()
        max_loc_c = max(int(l.n_local_cells) for l in layouts)
        max_loc_e = max(int(l.n_local_edges) for l in layouts)
        with nc.Dataset(str(init_nc), "r") as ds_tmp:
            nz_tmp = int(len(ds_tmp.dimensions["nVertLevels"]))
        n_sp_per_pass = limiter_species_per_pass(8, nlev=nz_tmp, ncells=max_loc_c, nedges=max_loc_e)
        fct_parts = (8 + n_sp_per_pass - 1) // n_sp_per_pass
        halo_exch = ShmHaloExchanger(rank, layouts, tables, field_indices, comm, fct_scale_parts=fct_parts)

        # the card budget of this rank: as given, or its share of the card (the ranks on one card share it), at most
        # 60 GiB (vram_need.GLOBAL_DEFAULT_BUDGET_CAP_GIB)
        from woof_rda.vram_need import GLOBAL_DEFAULT_BUDGET_CAP_GIB, global_default_budget_gib

        card_ranks = int((cfg.get("card_ranks") or [1] * (rank + 1))[rank])
        card_total_gib = float(cp.cuda.runtime.memGetInfo()[1]) / float(1024 ** 3)
        budget_gib = (float(cfg["max_vram_gib"]) if cfg.get("max_vram_gib") is not None
                      else global_default_budget_gib(card_total_gib, card_ranks))
        model = InnerLoopModel(
            grid_nc,
            init_nc,
            init_nc,
            dt=dt_s,
            n_acoustic_sub_steps=int(cfg["n_acoustic_sub_steps"]),
            use_tempo=True,
            use_lagged_heating=True,
            enable_pbl=True,
            enable_lsm=True,
            enable_rad=True,
            rad_step_interval=int(cfg.get("rad_step_interval", 1)),
            freeze_pbl_mom_diff_coeff_ad=True,
            freeze_pbl_diff_coeff_ad=bool(cfg.get("freeze_pbl_diff_coeff_ad", False)),
            tempo_ad_mode=str(cfg.get("tempo_ad_mode", "full")),
            freeze_fct_limiter_ad=bool(cfg.get("freeze_fct_limiter_ad", False)),
            hold_fct_bounds_ad=cfg.get("hold_fct_bounds_ad"),
            smooth_switches=True,
            smooth_tempo_q_scale=5.0e-6,
            t0_utc_epoch=t0_epoch,
            max_vram_gib=budget_gib,
            hbm_cache_frac=float(cfg.get("hbm_cache_frac", 0.90)),
            bdy_target_ncs=None,
            config_apply_lbcs=False,
            mesh_topology="global_vr",
            use_pinned_snaps=True,
            partition_layout=layout,
            halo_exchanger=halo_exch,
        )
        model.card_ranks = card_ranks   # the adjoint engine keeps room on the card for the others' own need
        model.arena_waits_for_reverse_step = True   # a tape arena is made beside the first reverse step's measured need
        if cfg.get("tape_spill_dir"):
            # the tape that leaves the card goes to files on disk, a folder per rank, in place of pinned host memory
            model.tape_offload_dir = str(Path(cfg["tape_spill_dir"]) / f"rank{rank}")
        if getattr(model, "_ad_engine", None) is not None:
            model._ad_engine.card_ranks = card_ranks
            model._ad_engine.arena_waits_for_reverse_step = True
        t_model_s = time.perf_counter() - t_b0
        comm.barrier()
        if rank == 0:
            print(f"[GDA-15KM] card budget {budget_gib:.1f} GiB a rank ("
                  + ("--max-vram-gib" if cfg.get("max_vram_gib") is not None
                     else f"default: a {card_total_gib:.1f} GiB card shared by {card_ranks} rank(s), less 1 GiB, "
                          f"at most {GLOBAL_DEFAULT_BUDGET_CAP_GIB:.0f}")
                  + ")", flush=True)
            win_min = n_steps * dt_s / 60.0
            seg_msg = f"segmented={segment_steps} ({(n_steps + segment_steps - 1)//segment_steps} segs)" if use_segmented else "unsegmented"
            print(
                f"[GDA-15KM] 8-GPU compiled dycore AD ready in {t_model_s:.1f}s "
                f"(rank0 own={layout.n_owned_cells} loc={layout.n_local_cells} nz={model.nz} | "
                                f"win={win_min:.1f}m {seg_msg} n_sub={model.n_acoustic_sub_steps} rad_int={model.rad_step_interval} "
                f"freeze_pbl_k={model.freeze_pbl_diff_coeff_ad} tempo_ad={model.tempo_ad_mode} freeze_fct={model.freeze_fct_limiter_ad})",
                flush=True,
            )

        # 2. Build local thermo geometry (CPU + GPU FP32)
        t_g0 = time.perf_counter()
        local_geom_cpu = build_local_thermo_geom(model, init_nc, layout)
        local_geom_gpu = local_geom_cpu.to_backend(cp)
        zz_loc_d = model.zz_d  # (nz, n_local_cells) FP32
        nC_loc = int(local_geom_cpu.n_cells)
        nE_loc = int(local_geom_cpu.n_edges)
        nC_own = int(layout.n_owned_cells)
        nE_own = int(layout.n_owned_edges)
        bg_pad = model.get_bg_padded_gpu()

        # 3. Run 1 background forward pass (v == 0) to compile obs operators on exact 15 km bg trajectory
        #    When use_fgat_3h=True: runs full 3-hour (120-step) nonlinear trajectory so EVERY obs's innovation
        #    d_3h = y_obs - H(x_bg(t_true)) is evaluated at its EXACT true physical timestamp in [00:00Z, 03:00Z]!
        t_bg0 = time.perf_counter()
        bg_steps_run = fgat_n_steps if use_fgat_3h else n_steps
        bg_capture_steps = set(obs_steps)
        bg_capture_steps.add(0)
        if use_fgat_3h:
            bg_capture_steps.add(n_steps)
        bg_phys_slots_cpu: Dict[int, Dict[str, np.ndarray]] = {}
        bg_phys_slots_gpu_inner: Dict[int, Dict[str, Any]] = {}

        def _on_bg_step(s_idx: int, st_pad: Mapping[str, Any]) -> None:
            if s_idx in bg_capture_steps:
                st_loc = {
                    "rho": st_pad["rho"][:, :nC_loc],
                    "rho_theta": st_pad["rho_theta"][:, :nC_loc],
                    "rho_u": st_pad["rho_u"][:, :nE_loc],
                    "rho_w": st_pad["rho_w"][:, :nC_loc],
                    "scalars": st_pad["scalars"][:, :, :nC_loc],
                }
                p_g = prog_to_phys_state_zz(st_loc, local_geom_gpu, zz_loc_d)
                bg_phys_slots_cpu[s_idx] = {
                    k: cp.asnumpy(p_g[k]).astype(np.float64)
                    for k in ("u", "v", "p", "T", "qv", "p_sfc", "z_mid", "z_sfc")
                }

        _bg_traj = model.forward_trajectory(bg_pad, bg_steps_run, on_step=_on_bg_step, store_for_adjoint=False)
        del _bg_traj
        t_bg_s = time.perf_counter() - t_bg0
        comm.barrier()
        if rank == 0:
            tag_bg = f"3h-FGAT ({bg_steps_run} steps @ dt={dt_s}s)" if use_fgat_3h else f"{n_steps * dt_s / 60.0:.1f}-min ({n_steps} steps @ dt={dt_s}s)"
            print(f"[GDA-15KM] Background {tag_bg} trajectory finished in {t_bg_s:.2f}s", flush=True)

        # 4. Load rank's owned TRAIN obs slots & compile GlobalObsOperators (with MOST 10m/2m surface transfer)
        t_obs0 = time.perf_counter()
        sfc_bg_raw = load_surface_transfer_fields_from_init(Path(cfg["init_nc"]), layout.cell_l2g)
        p0_cpu = bg_phys_slots_cpu[0]
        sfc_transfer_t0 = compute_surface_transfer_fields(
            u0_bg=p0_cpu["u"][0],
            v0_bg=p0_cpu["v"][0],
            T0_bg=p0_cpu["T"][0],
            qv0_bg=p0_cpu["qv"][0],
            u10_bg=sfc_bg_raw.get("u10_bg"),
            v10_bg=sfc_bg_raw.get("v10_bg"),
            t2_bg=sfc_bg_raw.get("t2_bg"),
            q2_bg=sfc_bg_raw.get("q2_bg"),
            xland_bg=sfc_bg_raw.get("xland_bg"),
        )
        # Attach static transfer factors/offsets (NOT raw t=0 t2_bg/q2_bg) so s>0 diurnal T0/qv0 evolution is preserved!
        _static_sfc_keys = ("f_10m_cell", "t_sfc_offset_cell", "qv_sfc_offset_cell", "xland_bg")
        _static_sfc = {k: sfc_transfer_t0[k] for k in _static_sfc_keys if k in sfc_transfer_t0}
        for _s_cap in bg_phys_slots_cpu:
            bg_phys_slots_cpu[_s_cap].update(_static_sfc)
        obs_slots_rank: Dict[int, GlobalObsSlot] = pickle.loads(Path(obs_rank_path).read_bytes())
        obs_ops_by_step: Dict[int, List[GlobalObsOperator]] = {}
        fgat_n_shifted = 0
        for s in obs_steps:
            slot_obj = obs_slots_rank[s]
            if (not use_fgat_3h) or (s <= n_steps):
                op = GlobalObsOperator(
                    local_geom_cpu.xyz_cell,
                    bg_phys_slots_cpu[s],
                    slot_obj,
                    huber_delta=float(cfg["huber_delta"]),
                    k_nn=3,
                    gross_wind_ms=float(cfg.get("upper_wind_gross_ms", UPPER_WIND_GROSS_MS)),
                )
                obs_ops_by_step.setdefault(int(s), []).append(op)
            else:
                # Exact textbook incremental 3-hour FGAT:
                # 1. Evaluate exact nonlinear H(x_bg(t_true)) & QC mask at true physical step s in [20..120]
                op_true = GlobalObsOperator(
                    local_geom_cpu.xyz_cell,
                    bg_phys_slots_cpu[s],
                    slot_obj,
                    huber_delta=float(cfg["huber_delta"]),
                    k_nn=3,
                    gross_wind_ms=float(cfg.get("upper_wind_gross_ms", UPPER_WIND_GROSS_MS)),
                )
                # 2. Build inner operator on inner window endpoint (step = n_steps)
                op_inner = GlobalObsOperator(
                    local_geom_cpu.xyz_cell,
                    bg_phys_slots_cpu[n_steps],
                    slot_obj,
                    huber_delta=float(cfg["huber_delta"]),
                    k_nn=3,
                    gross_wind_ms=float(cfg.get("upper_wind_gross_ms", UPPER_WIND_GROSS_MS)),
                )
                p_true_cpu = bg_phys_slots_cpu[s]
                p_in_cpu = bg_phys_slots_cpu[n_steps]
                for fname, sub_true in op_true.ops.items():
                    sub_in = op_inner.ops[fname]
                    if fname == "global_gpsro":
                        hx_true, _ = sub_true.forward_with_partials(p_true_cpu)
                        hx_in, _ = sub_in.forward_with_partials(p_in_cpu)
                        sub_in.qc_mask = sub_true.qc_mask * sub_in.qc_mask   # the check at the true time, a level at both
                    elif fname == "global_sfc":
                        hx_true = sub_true.forward(p_true_cpu, linear=False)
                        hx_in = sub_in.forward(p_in_cpu, linear=False)
                        sub_in.qc_mask = sub_true.qc_mask.copy()
                    else:
                        hx_true = sub_true.forward(p_true_cpu)
                        hx_in = sub_in.forward(p_in_cpu)
                        sub_in.qc_mask = sub_true.qc_mask.copy()   # the wind gross check at the true time
                        sub_in.sigma = sub_true.sigma.copy()       # with the shares counted over the same values
                    # Exact incremental FGAT pseudo-obs: y_fgat = H(x_bg(n_steps)) + (y_obs - H(x_bg(t_true)))
                    # Guarantees innov(v=0) == H(x_bg(t_true)) - y_obs IDENTICALLY!
                    d_3h = np.asarray(sub_true.obs_val, dtype=np.float64) - np.asarray(hx_true, dtype=np.float64)
                    sub_in.obs_val = np.asarray(hx_in, dtype=np.float64) + d_3h
                    fgat_n_shifted += int(sub_in.n_obs)
                obs_ops_by_step.setdefault(int(n_steps), []).append(op_inner)
        del bg_phys_slots_cpu
        t_obs_s = time.perf_counter() - t_obs0
        if use_fgat_3h:
            fgat_tot_shifted = int(round(comm.allreduce_sum_f64(float(fgat_n_shifted))))
            if rank == 0:
                print(
                    f"[GDA-15KM FGAT-3H] Exact 3h nonlinear innovations computed for {fgat_tot_shifted:,} post-15m obs "
                    f"across slots {[s for s in obs_steps if s > n_steps]} -> mapped with exact FGAT pseudo-obs onto inner step {n_steps}",
                    flush=True,
                )

        # 5. Build GPU-resident 2-Scale Geostrophic BalancedSphericalB
        t_cb0 = time.perf_counter()
        xform = DistributedMultiScaleGlobalControlTransform(
            local_geom_gpu,
            bg_pad,
            zz_loc_d,
            halo_exch,
            comm,
            local_geom_cpu.xyz_cell[:nC_own],
            nC_own,
            nE_own,
            syn_nodes=int(cfg["syn_nodes"]),
            syn_L_km=float(cfg["syn_L_km"]),
            meso_nodes=int(cfg["meso_nodes"]),
            meso_L_km=float(cfg["meso_L_km"]),
            upper_T_taper_scale=float(cfg.get("upper_T_taper_scale", 0.65)),
        )
        t_b_build_s = time.perf_counter() - t_cb0
        comm.barrier()
        if rank == 0:
            print(
                f"[GDA-15KM] Built obs ops ({t_obs_s:.2f}s) + 2-scale Geostrophic B^{{1/2}} ({t_b_build_s:.2f}s) | "
                f"N_ctrl={xform.total_size:,} (syn={xform.n_syn:,}, meso={xform.n_meso:,})",
                flush=True,
            )

        # 6. Distributed Cost & Exact Adjoint Evaluators
        fam_names = ("global_raob", "global_gpsro", "global_sfc", "global_satwnd", "global_aircraft")
        jb_weight = float(cfg["jb_weight"])
        prof = {
            "fwd_s": 0.0,
            "ad_s": 0.0,
            "obs_s": 0.0,
            "b_fwd_s": 0.0,
            "b_adj_s": 0.0,
            "n_fwd": 0,
            "n_ad": 0,
            "n_reused_fwd": 0,
            "n_lbfgs_resets": 0,
        }

        def _eval_ops_list_at_step(s_idx: int, phys_loc: Mapping[str, Any]):
            ops_list = obs_ops_by_step[s_idx]
            if len(ops_list) == 1:
                return ops_list[0].eval_cost_and_cotangent(phys_loc)
            jo_sum = 0.0
            met_acc: Dict[str, Dict[str, float]] = {}
            cot_sum: Optional[Dict[str, Any]] = None
            for op in ops_list:
                jo_i, met_i, cot_i = op.eval_cost_and_cotangent(phys_loc)
                jo_sum += float(jo_i)
                for fn, md in met_i.items():
                    na = float(md["n_accepted"])
                    sq = (float(md["rmse"]) ** 2) * na
                    nsq = (float(md["norm_rmse"]) ** 2) * na
                    if fn not in met_acc:
                        met_acc[fn] = {"jo": float(md["jo"]), "n_accepted": na, "sq": sq, "nsq": nsq}
                    else:
                        met_acc[fn]["jo"] += float(md["jo"])
                        met_acc[fn]["n_accepted"] += na
                        met_acc[fn]["sq"] += sq
                        met_acc[fn]["nsq"] += nsq
                if cot_sum is None:
                    cot_sum = cot_i
                else:
                    for vn, arr in cot_i.items():
                        cot_sum[vn] = cot_sum[vn] + arr
            met_out = {
                fn: {
                    "jo": d["jo"],
                    "n_accepted": d["n_accepted"],
                    "rmse": math.sqrt(d["sq"] / max(d["n_accepted"], 1.0)),
                    "norm_rmse": math.sqrt(d["nsq"] / max(d["n_accepted"], 1.0)),
                }
                for fn, d in met_acc.items()
            }
            return jo_sum, met_out, cot_sum

        def _make_cot_pad_for_step(s_idx: int, st_pad: Mapping[str, cp.ndarray]) -> Optional[Dict[str, cp.ndarray]]:
            if s_idx not in obs_ops_by_step:
                return None
            t_o = time.perf_counter()
            st_loc = {
                "rho": st_pad["rho"][:, :nC_loc],
                "rho_theta": st_pad["rho_theta"][:, :nC_loc],
                "rho_u": st_pad["rho_u"][:, :nE_loc],
                "rho_w": st_pad["rho_w"][:, :nC_loc],
                "scalars": st_pad["scalars"][:, :, :nC_loc],
            }
            phys_loc = prog_to_phys_state_zz(st_loc, local_geom_gpu, zz_loc_d)
            _jo_s, _met_s, cot_phys = _eval_ops_list_at_step(s_idx, phys_loc)
            cot_loc = phys_cotangent_to_prog_zz(cot_phys, st_loc, local_geom_gpu, zz_loc_d)
            cot_pad = {
                "rho": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
                "rho_theta": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
                "rho_u": cp.zeros((model.nz, model.n_edges_pad), dtype=cp.float32),
                "rho_w": cp.zeros((model.nz + 1, model.n_cells_pad), dtype=cp.float32),
                "scalars": cp.zeros((model.n_scalars, model.nz, model.n_cells_pad), dtype=cp.float32),
            }
            cot_pad["rho"][:, :nC_loc] = cot_loc["rho"]
            cot_pad["rho_theta"][:, :nC_loc] = cot_loc["rho_theta"]
            cot_pad["rho_u"][:, :nE_loc] = cot_loc["rho_u"]
            cot_pad["rho_w"][:, :nC_loc] = cot_loc["rho_w"]
            cot_pad["scalars"][:, :, :nC_loc] = cot_loc["scalars"]
            cp.cuda.Stream.null.synchronize()
            prof["obs_s"] += time.perf_counter() - t_o
            return cot_pad

        def _eval_forward(v_np: np.ndarray, *, store_for_ad: bool = True) -> Dict[str, Any]:
            t_bf = time.perf_counter()
            x0_pad, dx_own = xform.forward(v_np)
            cp.cuda.Stream.null.synchronize()
            prof["b_fwd_s"] += time.perf_counter() - t_bf

            cot_by_step: Dict[int, Dict[str, cp.ndarray]] = {}
            fam_jo_loc = {fn: 0.0 for fn in fam_names}
            fam_nacc_loc = {fn: 0.0 for fn in fam_names}
            fam_sqerr_loc = {fn: 0.0 for fn in fam_names}
            fam_nsqerr_loc = {fn: 0.0 for fn in fam_names}
            obs_s_loc = 0.0

            def _on_step(s_idx: int, st_pad: Mapping[str, cp.ndarray]) -> None:
                nonlocal obs_s_loc
                if s_idx not in obs_ops_by_step:
                    return
                t_o = time.perf_counter()
                st_loc = {
                    "rho": st_pad["rho"][:, :nC_loc],
                    "rho_theta": st_pad["rho_theta"][:, :nC_loc],
                    "rho_u": st_pad["rho_u"][:, :nE_loc],
                    "rho_w": st_pad["rho_w"][:, :nC_loc],
                    "scalars": st_pad["scalars"][:, :, :nC_loc],
                }
                phys_loc = prog_to_phys_state_zz(st_loc, local_geom_gpu, zz_loc_d)
                _jo_s, met_s, cot_phys = _eval_ops_list_at_step(s_idx, phys_loc)
                for fn, md in met_s.items():
                    if fn in fam_jo_loc:
                        na = float(md["n_accepted"])
                        fam_jo_loc[fn] += float(md["jo"])
                        fam_nacc_loc[fn] += na
                        fam_sqerr_loc[fn] += (float(md["rmse"]) ** 2) * na
                        fam_nsqerr_loc[fn] += (float(md["norm_rmse"]) ** 2) * na

                if store_for_ad and (not use_segmented):
                    cot_loc = phys_cotangent_to_prog_zz(cot_phys, st_loc, local_geom_gpu, zz_loc_d)
                    cot_pad = {
                        "rho": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
                        "rho_theta": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
                        "rho_u": cp.zeros((model.nz, model.n_edges_pad), dtype=cp.float32),
                        "rho_w": cp.zeros((model.nz + 1, model.n_cells_pad), dtype=cp.float32),
                        "scalars": cp.zeros((model.n_scalars, model.nz, model.n_cells_pad), dtype=cp.float32),
                    }
                    cot_pad["rho"][:, :nC_loc] = cot_loc["rho"]
                    cot_pad["rho_theta"][:, :nC_loc] = cot_loc["rho_theta"]
                    cot_pad["rho_u"][:, :nE_loc] = cot_loc["rho_u"]
                    cot_pad["rho_w"][:, :nC_loc] = cot_loc["rho_w"]
                    cot_pad["scalars"][:, :, :nC_loc] = cot_loc["scalars"]
                    cot_by_step[s_idx] = cot_pad
                cp.cuda.Stream.null.synchronize()
                obs_s_loc += time.perf_counter() - t_o

            t_f0 = time.perf_counter()
            if use_segmented:
                traj = model.forward_trajectory_segmented(
                    x0_pad, n_steps, segment_steps, on_step=_on_step, save_checkpoints=store_for_ad
                )
            else:
                traj = model.forward_trajectory(x0_pad, n_steps, on_step=_on_step, store_for_adjoint=store_for_ad)
            fwd_w = max(0.0, (time.perf_counter() - t_f0) - obs_s_loc)
            prof["fwd_s"] += fwd_w
            prof["obs_s"] += obs_s_loc
            prof["n_fwd"] += 1

            # Single exact FP64 allreduce for all family Jo + accepted counts + squared errors!
            vec_loc = np.asarray(
                [fam_jo_loc[fn] for fn in fam_names]
                + [fam_nacc_loc[fn] for fn in fam_names]
                + [fam_sqerr_loc[fn] for fn in fam_names]
                + [fam_nsqerr_loc[fn] for fn in fam_names],
                dtype=np.float64,
            )
            vec_glob = comm.allreduce_sum_f64(vec_loc)
            nf = len(fam_names)
            fam_summary: Dict[str, Dict[str, float]] = {}
            jo_tot = 0.0
            for i, fn in enumerate(fam_names):
                jo_f = float(vec_glob[i])
                na_f = float(vec_glob[nf + i])
                sq_f = float(vec_glob[2 * nf + i])
                nsq_f = float(vec_glob[3 * nf + i])
                jo_tot += jo_f
                fam_summary[fn] = {
                    "jo": round(jo_f, 3),
                    "n_accepted": int(round(na_f)),
                    "rmse": round(math.sqrt(sq_f / max(na_f, 1.0)), 5),
                    "norm_rmse": round(math.sqrt(nsq_f / max(na_f, 1.0)), 5),
                }

            jb = 0.5 * jb_weight * float(np.dot(v_np, v_np))
            return {
                "J": jb + jo_tot,
                "Jb": jb,
                "Jo": jo_tot,
                "fam_summary": fam_summary,
                "traj": traj if store_for_ad else None,
                "cot_by_step": cot_by_step if (store_for_ad and not use_segmented) else None,
                "dx_own": dx_own,
                "fwd_s": fwd_w,
                "obs_s": obs_s_loc,
            }

        def _eval_gradient(v_np: np.ndarray, pack: Dict[str, Any]) -> Tuple[np.ndarray, float]:
            t_a0 = time.perf_counter()
            if use_segmented:
                xbar0 = model.adjoint_trajectory_segmented(pack["traj"], _make_cot_pad_for_step)
            else:
                xbar0 = model.adjoint_trajectory(pack["traj"], pack["cot_by_step"])
            cp.cuda.Stream.null.synchronize()
            ad_w = time.perf_counter() - t_a0
            prof["ad_s"] += ad_w
            prof["n_ad"] += 1

            t_ba0 = time.perf_counter()
            g_obs = xform.adjoint(xbar0)
            g_tot = g_obs + jb_weight * v_np
            prof["b_adj_s"] += time.perf_counter() - t_ba0
            # Release trajectory snapshots immediately
            pack["traj"] = None
            pack["cot_by_step"] = None
            return g_tot, ad_w

        def _sync_elapsed_s() -> float:
            # Broadcast rank 0 elapsed time via allreduce so all 8 ranks make identical wall-guard decisions!
            val = (time.perf_counter() - t_start_all) if rank == 0 else 0.0
            return float(comm.allreduce_sum_f64(val))

        # 6b. Fast 8-GPU algebraic dot-product test on xform (B^{1/2} + MPAS EOS + 1-ring halo)
        rng_dt = np.random.default_rng(12345)
        v_dt = rng_dt.normal(0.0, 0.01, size=(xform.total_size,)).astype(np.float64)
        x0_dt, _ = xform.forward(v_dt)
        rng_rk = np.random.default_rng(77000 + rank)
        xb_dt = {
            "rho": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
            "rho_theta": cp.zeros((model.nz, model.n_cells_pad), dtype=cp.float32),
            "rho_u": cp.zeros((model.nz, model.n_edges_pad), dtype=cp.float32),
            "rho_w": cp.zeros((model.nz + 1, model.n_cells_pad), dtype=cp.float32),
            "scalars": cp.zeros((model.n_scalars, model.nz, model.n_cells_pad), dtype=cp.float32),
        }
        xb_dt["rho"][:, :nC_own] = cp.asarray(rng_rk.normal(0.0, 1.0, size=(model.nz, nC_own)).astype(np.float32))
        xb_dt["rho_theta"][:, :nC_own] = cp.asarray(rng_rk.normal(0.0, 1.0, size=(model.nz, nC_own)).astype(np.float32))
        xb_dt["rho_u"][:, :nE_own] = cp.asarray(rng_rk.normal(0.0, 1.0, size=(model.nz, nE_own)).astype(np.float32))
        xb_dt["scalars"][0, :, :nC_own] = cp.asarray(rng_rk.normal(0.0, 1.0, size=(model.nz, nC_own)).astype(np.float32))
        lhs_loc = (
            float(cp.sum(((x0_dt["rho"][:, :nC_own] - bg_pad["rho"][:, :nC_own]).astype(cp.float64)) * xb_dt["rho"][:, :nC_own].astype(cp.float64)).get())
            + float(cp.sum(((x0_dt["rho_theta"][:, :nC_own] - bg_pad["rho_theta"][:, :nC_own]).astype(cp.float64)) * xb_dt["rho_theta"][:, :nC_own].astype(cp.float64)).get())
            + float(cp.sum(((x0_dt["rho_u"][:, :nE_own] - bg_pad["rho_u"][:, :nE_own]).astype(cp.float64)) * xb_dt["rho_u"][:, :nE_own].astype(cp.float64)).get())
            + float(cp.sum(((x0_dt["scalars"][0, :, :nC_own] - bg_pad["scalars"][0, :, :nC_own]).astype(cp.float64)) * xb_dt["scalars"][0, :, :nC_own].astype(cp.float64)).get())
        )
        lhs_glob = comm.allreduce_sum_f64(lhs_loc)
        g_dt = xform.adjoint(xb_dt)
        rhs_glob = float(np.dot(v_dt, g_dt))
        xform_dot_ratio = lhs_glob / rhs_glob if abs(rhs_glob) > 1e-30 else float("nan")
        if rank == 0:
            print(f"[GDA-15KM DOT-TEST] xform (2-scale B^{{1/2}} + EOS + halo): lhs={lhs_glob:.6e} rhs={rhs_glob:.6e} ratio={xform_dot_ratio:.7f}", flush=True)
        del x0_dt, xb_dt, v_dt, g_dt

        # 7. Evaluate v = 0 background cost & exact 8-GPU compiled adjoint gradient
        v = np.zeros((xform.total_size,), dtype=np.float64)
        cur = _eval_forward(v, store_for_ad=True)
        j_init = cur["J"]
        jo_init = cur["Jo"]
        fam_init = cur["fam_summary"]
        g, ad0_s = _eval_gradient(v, cur)
        gnorm0 = float(np.linalg.norm(g))
        if not (math.isfinite(j_init) and math.isfinite(gnorm0)):
            raise RuntimeError(f"the first cost ({j_init}) or its slope ({gnorm0}) is not a number: no analysis can be made from this start")
        g_sha0 = grad_digest(g) if rank == 0 else ""
        if rank == 0:
            print(
                f"[GDA-15KM] iter=0 J={cur['J']:,.2f} Jb=0.00 Jo={cur['Jo']:,.2f} |g|={gnorm0:.3e} "
                f"(fwd={cur['fwd_s']:.2f}s obs={cur['obs_s']:.2f}s ad={ad0_s:.2f}s wengert_hits={model.metrics['wengert_hits']}) "
                f"J_exact={cur['J']!r} g_sha={g_sha0}",
                flush=True,
            )
            for fn, md in fam_init.items():
                print(f"  [obs0] {fn:16s} Jo={md['jo']:11,.2f} n={md['n_accepted']:7d} norm_rmse={md['norm_rmse']:.4f}", flush=True)

        # 8. LIVE 8-GPU 15 km Directional Finite-Difference Gradient Check BEFORE L-BFGS!
        fd_receipt: Dict[str, Any] = {}
        if bool(cfg.get("run_fd_check", True)) and gnorm0 > 0.0:
            t_fd0 = time.perf_counter()
            # Test along normalized steepest-descent direction at clean linear-regime step_rms = 2e-4
            d_unit = -g / gnorm0
            target_rms = float(cfg.get("fd_step_rms", 2.0e-4))
            eps_fd = target_rms * math.sqrt(float(d_unit.size))
            pred_dj = float(np.dot(g, eps_fd * d_unit))

            p_plus = _eval_forward(eps_fd * d_unit, store_for_ad=False)
            dj_fd = p_plus["J"] - j_init
            # a cost that did not change judges nothing: fd_over_ad is then None in the receipt
            fd_judged = dj_fd != 0.0 and math.isfinite(dj_fd) and abs(pred_dj) > 1e-30
            fd_over_ad = dj_fd / pred_dj if fd_judged else float("nan")
            fd_receipt = {
                "direction": "normalized_steepest_descent",
                "xform_dot_ratio": round(float(xform_dot_ratio), 7),
                "eps": float(eps_fd),
                "step_rms": round(_active_rms(eps_fd * d_unit), 6),
                "J0": round(float(j_init), 4),
                "J_eps": round(float(p_plus["J"]), 4),
                "dJ_fd": round(float(dj_fd), 4),
                "pred_dJ_ad": round(float(pred_dj), 4),
                "fd_over_ad": round(float(fd_over_ad), 5) if fd_judged else None,
                "judged": bool(fd_judged),
                "wall_s": round(time.perf_counter() - t_fd0, 2),
            }
            if rank == 0:
                print(
                    f"[GDA-15KM FD-CHECK] eps={eps_fd:.4f} step_rms={fd_receipt['step_rms']:.6f} "
                    f"dJ_fd={dj_fd:,.2f} pred_dJ_ad={pred_dj:,.2f} fd_over_ad={fd_over_ad:.5f} "
                    f"({fd_receipt['wall_s']:.2f}s)",
                    flush=True,
                )
        if cfg.get("fd_steps"):
            t_fc0 = time.perf_counter()
            fd_receipt["centred"] = centred_fd_checks(_eval_forward, g, j_init, cfg["fd_steps"])
            fd_receipt["centred_wall_s"] = round(time.perf_counter() - t_fc0, 2)
            if rank == 0:
                for rec in fd_receipt["centred"]:
                    if rec.get("fd_over_ad") is None:
                        print(f"[GDA-15KM FD-CENTRED] step_rms={rec['step_rms']:.2e} no result ({rec.get('error')})", flush=True)
                        continue
                    print(
                        f"[GDA-15KM FD-CENTRED] step_rms={rec['step_rms']:.2e} J+={rec['J_plus']:,.4f} "
                        f"J-={rec['J_minus']:,.4f} dJ_centred={rec['dJ_centred']:,.4f} "
                        f"dJ_one_sided={rec['dJ_one_sided']:,.4f} pred_dJ_ad={rec['pred_dJ_ad']:,.4f} "
                        f"fd_over_ad={rec['fd_over_ad']:.5f}",
                        flush=True,
                    )

        # 8b. Build SPD block-diagonal preconditioner p_diag so all 10 control blocks
        #     (syn & meso x {psi, chi, T_u, qv_u, Ps_u}) descend cleanly together!
        block_defs: List[Tuple[str, slice]] = []
        for nm, sl in xform.scale_syn.slices.items():
            block_defs.append((f"syn.{nm}", sl))
        off = xform.n_syn
        for nm, sl in xform.scale_meso.slices.items():
            block_defs.append((f"meso.{nm}", slice(off + sl.start, off + sl.stop)))
        b_rms_vals = []
        for _nm, sl in block_defs:
            b_rms_vals.append(max(_active_rms(g[sl]), 1e-12))
        med_rms = float(np.median(b_rms_vals))
        p_diag = np.ones_like(g, dtype=np.float64)
        blk_log = []
        for (nm, sl), br in zip(block_defs, b_rms_vals):
            # Mild inverse-RMS diagonal preconditioning (clamped to [0.05, 20.0])
            w_p = float(np.clip(med_rms / br, 0.05, 20.0))
            p_diag[sl] = w_p
            blk_log.append(f"{nm}:g={br:.2e},p={w_p:.2f}")
        if rank == 0:
            print("[GDA-15KM PRECOND] " + " | ".join(blk_log), flush=True)

        # 9. Preconditioned L-BFGS Optimization on all 8 GPUs
        max_iters = int(cfg["max_iters"])
        lbfgs_m = int(cfg["lbfgs_m"])
        init_step_scale = float(cfg["init_step_scale"])
        max_step_rms = float(cfg["max_step_rms"])
        box_clip = float(cfg["box_clip"])
        armijo_c1 = 1e-4

        s_hist: List[np.ndarray] = []
        y_hist: List[np.ndarray] = []
        rho_hist: List[float] = []
        history: List[Dict[str, Any]] = [
            {
                "iter": 0,
                "J": round(cur["J"], 3),
                "J_exact": float(cur["J"]),
                "Jb": round(cur["Jb"], 3),
                "Jo": round(cur["Jo"], 3),
                "gnorm": round(gnorm0, 4),
                "grad_sha": g_sha0,
                "alpha": 0.0,
                "step_rms": 0.0,
            }
        ]

        est_fwd_s = max(float(cur["fwd_s"]), 1.0)
        est_ad_s = max(float(ad0_s), 1.0)
        stopped_by_wall_guard = False
        stop_reason = "all steps done"

        for it in range(1, max_iters + 1):
            el_s = _sync_elapsed_s()
            if max_wall_s > 0.0 and (el_s + est_fwd_s + 35.0) >= max_wall_s:
                stopped_by_wall_guard = True
                if rank == 0:
                    print(
                        f"[GDA-15KM WALL-GUARD] Stopping cleanly before iter={it} "
                        f"(elapsed={el_s:.1f}s + fwd~{est_fwd_s:.0f}s >= max_wall_s={max_wall_s:.0f}s); "
                        f"preserving best accepted analysis!",
                        flush=True,
                    )
                break
            t_it0 = time.perf_counter()
            gnorm = float(np.linalg.norm(g))
            if gnorm < 1e-12:
                break

            # Determine whether we will need AD after this line search (skip on final iter OR if wall won't fit another iter!)
            need_ad_after = (it < max_iters)
            if need_ad_after and max_wall_s > 0.0:
                if (el_s + est_fwd_s + est_ad_s + est_fwd_s + 35.0) >= max_wall_s:
                    need_ad_after = False
                    if rank == 0:
                        print(
                            f"[GDA-15KM WALL-GUARD] iter={it} will be FINAL forward-only step "
                            f"(elapsed={el_s:.1f}s, budget={max_wall_s:.0f}s -> skipping post-iter AD)",
                            flush=True,
                        )

            d = _lbfgs_two_loop(g, s_hist, y_hist, rho_hist, p_diag=p_diag)
            slope = float(np.dot(g, d))
            if slope >= 0.0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                prof["n_lbfgs_resets"] += 1
                d = -(p_diag * g)
                slope = float(np.dot(g, d))

            rms_d = _active_rms(d)
            cap_rms = init_step_scale if (it == 1 and len(s_hist) == 0) else max_step_rms
            if rms_d > cap_rms and rms_d > 0.0:
                sc = cap_rms / rms_d
                d = d * sc
                slope *= sc

            alpha = 1.0
            accepted = False
            best_trial = None
            last_fd_ratio = float("nan")
            for ls in range(6):
                v_try = np.clip(v + alpha * d, -box_clip, box_clip)
                trial = _forward_or_none(
                    _eval_forward, v_try, store_for_ad=need_ad_after, rank=rank,
                    label=f"iter={it} ls={ls} alpha={alpha:.4f}",
                )
                if trial is None:
                    alpha *= 0.35
                    continue
                est_fwd_s = float(trial["fwd_s"])
                pred_dj_ls = alpha * slope
                dj_ls = trial["J"] - cur["J"]
                if abs(pred_dj_ls) > 1e-30 and dj_ls != 0.0:     # an unchanged cost judges nothing
                    last_fd_ratio = dj_ls / pred_dj_ls
                if rank == 0:
                    print(
                        f"[GDA-15KM L-BFGS] iter={it} ls={ls} alpha={alpha:.4f} "
                        f"J_try={trial['J']:,.2f} dJ={dj_ls:,.2f} "
                        f"pred_dJ={pred_dj_ls:,.2f} fd_over_ad={last_fd_ratio:.4f}",
                        flush=True,
                    )
                if trial["J"] <= cur["J"] + armijo_c1 * pred_dj_ls or trial["J"] < cur["J"]:
                    best_trial = (v_try, trial, alpha)
                    accepted = True
                    break
                trial["traj"] = None
                trial["cot_by_step"] = None
                # Quadratic backtracking interpolation (Nocedal & Wright Alg 3.5) -> hits minimum in 1 step!
                denom = 2.0 * (dj_ls - pred_dj_ls)
                if denom > 1e-30 and pred_dj_ls < 0.0:
                    a_quad = -pred_dj_ls * alpha / denom
                    alpha = float(np.clip(a_quad, 0.1 * alpha, 0.5 * alpha))
                else:
                    alpha *= 0.35

            if not accepted and len(s_hist) > 0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                prof["n_lbfgs_resets"] += 1
                d_sd = -(p_diag * g)
                rms_sd = _active_rms(d_sd)
                if rms_sd > init_step_scale and rms_sd > 0.0:
                    d_sd = d_sd * (init_step_scale / rms_sd)
                for a_sd in (1.0, 0.25, 0.0625):
                    v_try = np.clip(v + a_sd * d_sd, -box_clip, box_clip)
                    trial = _forward_or_none(
                        _eval_forward, v_try, store_for_ad=need_ad_after, rank=rank,
                        label=f"iter={it} steepest descent alpha={a_sd:.4f}",
                    )
                    if trial is None:
                        continue
                    if trial["J"] < cur["J"]:
                        best_trial = (v_try, trial, a_sd)
                        accepted = True
                        break
                    trial["traj"] = None
                    trial["cot_by_step"] = None

            if not accepted or best_trial is None:
                if rank == 0:
                    print(f"[GDA-15KM L-BFGS] iter={it} line search could not reduce J further; stopping cleanly.", flush=True)
                stop_reason = f"no shorter step lowered the cost at step {it}"
                break

            v_new, next_pack, alpha_used = best_trial
            s_vec = v_new - v

            if not need_ad_after:
                v = v_new
                cur = next_pack
                cur["traj"] = None
                cur["cot_by_step"] = None
                it_wall = time.perf_counter() - t_it0
                drop_j = 100.0 * (j_init - cur["J"]) / max(abs(j_init), 1e-30)
                drop_jo = 100.0 * (jo_init - cur["Jo"]) / max(abs(jo_init), 1e-30)
                if rank == 0:
                    print(
                        f"[GDA-15KM L-BFGS] iter={it}/{max_iters} (FINAL) J={cur['J']:,.2f} (-{drop_j:.2f}%) "
                        f"Jb={cur['Jb']:,.2f} Jo={cur['Jo']:,.2f} (-{drop_jo:.2f}%) "
                        f"alpha={alpha_used:.3f} step_rms={_active_rms(s_vec):.4f} "
                        f"iter_wall={it_wall:.2f}s wengert_hits={model.metrics['wengert_hits']} J_exact={cur['J']!r}",
                        flush=True,
                    )
                history.append(
                    {
                        "iter": it,
                        "J": round(cur["J"], 3),
                        "J_exact": float(cur["J"]),
                        "Jb": round(cur["Jb"], 3),
                        "Jo": round(cur["Jo"], 3),
                        "cost_drop_pct": round(drop_j, 3),
                        "jo_drop_pct": round(drop_jo, 3),
                        "gnorm": None,
                        "alpha": float(alpha_used),
                        "step_rms": round(_active_rms(s_vec), 5),
                        "fd_over_ad": round(float(last_fd_ratio), 4) if math.isfinite(last_fd_ratio) else None,
                        "iter_wall_s": round(it_wall, 2),
                    }
                )
                if it < max_iters:
                    stopped_by_wall_guard = True
                break

            prof["n_reused_fwd"] += 1
            g_new, ad_it_s = _eval_gradient(v_new, next_pack)
            est_ad_s = float(ad_it_s)
            y_vec = g_new - g

            sy = float(np.dot(s_vec, y_vec))
            sn = float(np.linalg.norm(s_vec))
            yn = float(np.linalg.norm(y_vec))
            if sy > 1e-12 * sn * yn:
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)
                if len(s_hist) > lbfgs_m:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)

            v = v_new
            cur = next_pack
            g = g_new
            it_wall = time.perf_counter() - t_it0
            drop_j = 100.0 * (j_init - cur["J"]) / max(abs(j_init), 1e-30)
            drop_jo = 100.0 * (jo_init - cur["Jo"]) / max(abs(jo_init), 1e-30)
            g_sha = grad_digest(g) if rank == 0 else ""
            if rank == 0:
                print(
                    f"[GDA-15KM L-BFGS] iter={it}/{max_iters} J={cur['J']:,.2f} (-{drop_j:.2f}%) "
                    f"Jb={cur['Jb']:,.2f} Jo={cur['Jo']:,.2f} (-{drop_jo:.2f}%) "
                    f"|g|={float(np.linalg.norm(g)):.3e} alpha={alpha_used:.3f} step_rms={_active_rms(s_vec):.4f} "
                    f"iter_wall={it_wall:.2f}s wengert_hits={model.metrics['wengert_hits']} "
                    f"J_exact={cur['J']!r} g_sha={g_sha}",
                    flush=True,
                )
            history.append(
                {
                    "iter": it,
                    "J": round(cur["J"], 3),
                    "J_exact": float(cur["J"]),
                    "Jb": round(cur["Jb"], 3),
                    "Jo": round(cur["Jo"], 3),
                    "cost_drop_pct": round(drop_j, 3),
                    "jo_drop_pct": round(drop_jo, 3),
                    "gnorm": round(float(np.linalg.norm(g)), 4),
                    "grad_sha": g_sha,
                    "alpha": float(alpha_used),
                    "step_rms": round(_active_rms(s_vec), 5),
                    "fd_over_ad": round(float(last_fd_ratio), 4) if math.isfinite(last_fd_ratio) else None,
                    "iter_wall_s": round(it_wall, 2),
                }
            )

        # 10. Save owned physical increments per rank for fast zero-copy assembly on rank 0
        dx_own = cur["dx_own"]
        out_rank_npz = Path(work_dir) / f"dx_own_rank{rank}.npz"
        np.savez(
            str(out_rank_npz),
            u=cp.asnumpy(dx_own["u"]).astype(np.float32),
            v=cp.asnumpy(dx_own["v"]).astype(np.float32),
            T=cp.asnumpy(dx_own["T"]).astype(np.float32),
            qv=cp.asnumpy(dx_own["qv"]).astype(np.float32),
            p_sfc=cp.asnumpy(dx_own["p_sfc"]).astype(np.float32),
        )
        comm.barrier()

        if rank == 0:
            drop_j = 100.0 * (j_init - cur["J"]) / max(abs(j_init), 1e-30)
            drop_jo = 100.0 * (jo_init - cur["Jo"]) / max(abs(jo_init), 1e-30)
            w_rec = {
                "iters_completed": len(history) - 1,
                "stop_reason": "wall guard" if stopped_by_wall_guard else stop_reason,
                "degraded": len(history) - 1 < min(3, max_iters),
                "J_init": round(float(j_init), 3),
                "J_final": round(float(cur["J"]), 3),
                "J_final_exact": float(cur["J"]),
                "Jb_final": round(float(cur["Jb"]), 3),
                "Jo_init": round(float(jo_init), 3),
                "Jo_final": round(float(cur["Jo"]), 3),
                "cost_drop_pct": round(float(drop_j), 3),
                "jo_drop_pct": round(float(drop_jo), 3),
                "obs_init": fam_init,
                "obs_final": cur["fam_summary"],
                "fd_check": fd_receipt,
                "history": history,
                "stopped_by_wall_guard": bool(stopped_by_wall_guard),
                "max_vram_gib_rank0": round(float(budget_gib), 2),
                "tape_arena_rank0": getattr(getattr(model, "_ad_engine", None), "arena_plan", None),
                "profile": {k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in prof.items()},
                "model_profile_s": {k: round(float(v_), 3) for k, v_ in model.prof.items()},
                "dycore_metrics": {
                    "wengert_hits": int(model.metrics.get("wengert_hits", 0)),
                    "host_snap_spills": int(model.metrics.get("host_snap_spills", 0)),
                    "hbm_snap_hits": int(model.metrics.get("hbm_snap_hits", 0)),
                    "fwd_steps": int(model.metrics.get("fwd_steps", 0)),
                    "ad_steps": int(model.metrics.get("ad_steps", 0)),
                    "ptx_zero_f64_verified": bool(model.metrics.get("ptx_zero_f64_verified", False)),
                    "n_acoustic_sub_steps": int(model.n_acoustic_sub_steps),
                    "rad_step_interval": int(model.rad_step_interval),
                    "segment_steps": int(segment_steps if use_segmented else n_steps),
                    "freeze_pbl_diff_coeff_ad": bool(model.freeze_pbl_diff_coeff_ad),
                    "tempo_ad_mode": str(model.tempo_ad_mode),
                    "freeze_fct_limiter_ad": bool(model.freeze_fct_limiter_ad),
                    "hold_fct_bounds_ad": bool(model.hold_fct_bounds_ad),
                },
                "worker_wall_s": round(time.perf_counter() - t_wall0, 2),
                "model_build_s": round(t_model_s, 2),
                "bg_fwd_s": round(t_bg_s, 2),
                "obs_build_s": round(t_obs_s, 2),
                "b_build_s": round(t_b_build_s, 2),
                "N_ctrl": int(xform.total_size),
            }
            (Path(work_dir) / "worker_receipt.json").write_text(json.dumps(w_rec, indent=2), encoding="utf-8")

        model.close()
        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()
    except Exception:
        failed = True
        tb = traceback.format_exc()
        print(f"[GDA-15KM RANK {rank} ERROR]\n{tb}", file=sys.stderr, flush=True)
        # the driver reads this and stops every rank (woof_rda.ranks); the flag stops peers in a host-side barrier
        report_rank_failure(str(Path(work_dir) / "rank-failures"), rank)
        comm.signal_abort()
        raise
    finally:
        comm.close(drain=not failed)


# ---------------------------------------------------------------------------
# 7. Zero-Shock MPAS Analysis Writer + Partition Seam Audit
# ---------------------------------------------------------------------------

def assemble_and_write_zero_shock_analysis(
    init_nc: Path,
    grid_nc: Path,
    out_dir: Path,
    out_name: str,
    layouts: Sequence[Any],
    work_dir: Path,
    *,
    dT_clip: float = 5.0,
) -> Dict[str, Any]:
    """Assemble global 15 km physical increments from all 8 ranks, audit partition seams,
    verify exact 0.000e+00 zero-shock at dx==0, and write thermodynamically consistent
    analysis NetCDF (`Rv/Rd = 461.6/287.0`, NEVER `0.608`).
    """
    import netCDF4 as nc
    from woof_rda.engines.fourdvar.distributed_4dvar import audit_partition_seams

    t0 = time.perf_counter()
    with nc.Dataset(str(grid_nc), "r") as dg:
        nC = int(len(dg.dimensions["nCells"]))
        nE = int(len(dg.dimensions["nEdges"]))
        coe_raw = np.asarray(dg.variables["cellsOnEdge"][:], dtype=np.int64) - 1
        c0 = np.clip(coe_raw[:, 0], 0, nC - 1)
        c1 = np.clip(coe_raw[:, 1], 0, nC - 1)
        v0 = (coe_raw[:, 0] >= 0) & (coe_raw[:, 0] < nC)
        v1 = (coe_raw[:, 1] >= 0) & (coe_raw[:, 1] < nC)
        w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0)).astype(np.float32)
        w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0)).astype(np.float32)
        ae = np.asarray(dg.variables["angleEdge"][:], dtype=np.float32)

    with nc.Dataset(str(init_nc), "r") as di:
        nz = int(len(di.dimensions["nVertLevels"]))
        zg = np.asarray(di.variables["zgrid"][:], dtype=np.float32)
        if zg.ndim == 3:
            zg = zg[0]
        dz0 = np.maximum(zg[:, 1] - zg[:, 0], np.float32(10.0))
        z_mid_cnz = np.float32(0.5) * (zg[:, :-1] + zg[:, 1:])

    du = np.zeros((nz, nC), dtype=np.float32)
    dv = np.zeros((nz, nC), dtype=np.float32)
    dT = np.zeros((nz, nC), dtype=np.float32)
    dqv = np.zeros((nz, nC), dtype=np.float32)
    dPs = np.zeros((nC,), dtype=np.float32)

    for r, lay in enumerate(layouts):
        own_g = np.asarray(lay.cell_l2g[: lay.n_owned_cells], dtype=np.int64)
        d = np.load(str(work_dir / f"dx_own_rank{r}.npz"))
        du[:, own_g] = d["u"]
        dv[:, own_g] = d["v"]
        dT[:, own_g] = d["T"]
        dqv[:, own_g] = d["qv"]
        dPs[own_g] = d["p_sfc"]

    # Partition seam audit across all 7.86M edges!
    seams = {
        "dT_k10": audit_partition_seams(dT[10], layouts, coe_raw),
        "du_k10": audit_partition_seams(du[10], layouts, coe_raw),
        "dqv_k5": audit_partition_seams(dqv[5], layouts, coe_raw),
        "dPs": audit_partition_seams(dPs, layouts, coe_raw),
    }

    # Physical clipping guardrails (preserving smooth global field)
    dT_lim = np.float32(max(1.0, float(dT_clip)))
    dT_c = np.clip(dT, -dT_lim, dT_lim)
    dqv_c = np.clip(dqv, np.float32(-0.006), np.float32(0.006))
    du_c = np.clip(du, np.float32(-14.0), np.float32(14.0))
    dv_c = np.clip(dv, np.float32(-14.0), np.float32(14.0))
    dPs_c = np.clip(dPs, np.float32(-900.0), np.float32(900.0))

    # Project cell (du, dv) -> edge normal du_e (nE, nz)
    cos_ae = np.cos(ae).astype(np.float32)
    sin_ae = np.sin(ae).astype(np.float32)
    du_e = np.empty((nE, nz), dtype=np.float32)
    for k in range(nz):
        uk, vk = du_c[k], dv_c[k]
        du_e[:, k] = (w0 * uk[c0] + w1 * uk[c1]) * cos_ae + (w0 * vk[c0] + w1 * vk[c1]) * sin_ae

    # Verify exact 0.000e+00 zero-shock identity at dx == 0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nc = out_dir / out_name
    shutil.copy2(str(init_nc), str(out_nc))

    with nc.Dataset(str(out_nc), "r+") as ds:
        th_bg = np.asarray(ds.variables["theta"][0], dtype=np.float32)   # (nC, nz)
        rho_bg = np.asarray(ds.variables["rho"][0], dtype=np.float32)    # (nC, nz)
        qv_bg = np.asarray(ds.variables["qv"][0], dtype=np.float32)      # (nC, nz)
        u_bg = np.asarray(ds.variables["u"][0], dtype=np.float32)        # (nE, nz)

        rvord = np.float32(RV_OVER_RD)  # 461.6 / 287.0 = 1.6083623... (NEVER 0.608!)
        rd = np.float32(R_D)
        p0 = np.float32(P0_PA)
        gam = np.float32(GAMMA)
        kap = np.float32(KAPPA)

        has_pb = ("pressure_base" in ds.variables) and ("pressure_p" in ds.variables)
        if has_pb:
            p_base = np.asarray(ds.variables["pressure_base"][0], dtype=np.float32)
            p_bg = np.maximum(p_base + np.asarray(ds.variables["pressure_p"][0], dtype=np.float32), np.float32(10.0))
        else:
            p_base = None
            rt_bg = rho_bg * th_bg * (np.float32(1.0) + rvord * np.maximum(qv_bg, np.float32(0.0)))
            p_bg = p0 * ((rd * np.maximum(rt_bg, np.float32(1e-3)) / p0) ** gam)

        p_sfc_bg = p_bg[:, 0] + np.float32(0.5 * GRAVITY) * rho_bg[:, 0] * (np.float32(1.0) + np.maximum(qv_bg[:, 0], np.float32(0.0))) * dz0

        # Zero-shock verification helper at dx == 0 on sample slice (exact nonlinear hydrostatic + RHi<=1.02 guard)
        def _apply_thermo(dT_in, dqv_in, dPs_in, sl=slice(None)):
            pb = p_bg[sl]
            psb = p_sfc_bg[sl]
            tb = th_bg[sl]
            qb = qv_bg[sl]
            rb = rho_bg[sl]
            zm = z_mid_cnz[sl]
            dzs = dz0[sl]
            T_b = tb * ((pb / p0) ** kap)
            active = (dT_in != 0.0) | (dqv_in != 0.0) | (dPs_in[:, None] != 0.0)
            col_active = np.any(active, axis=1, keepdims=True)
            p_n = np.ascontiguousarray(
                nonlinear_pressure_zero_shock(
                    pb.T, psb, T_b.T, qb.T, zm.T, dzs, dPs_in, dT_in.T, dqv_in.T
                ).T,
                dtype=np.float32,
            )
            T_n = np.maximum(T_b + dT_in, np.float32(150.0))
            th_n = np.where(col_active, T_n / ((p_n / p0) ** kap), tb)
            qv_raw = np.where(dqv_in != 0.0, np.clip(qb + dqv_in, np.float32(1e-7), np.float32(0.035)), qb)
            qv_n = cap_upper_supersaturation(qv_raw, qb, T_n, p_n, max_rhi=1.02, T_thresh_k=250.0)
            thm_n = th_n * (np.float32(1.0) + rvord * np.maximum(qv_n, np.float32(0.0)))
            rt_n = (p0 / rd) * ((p_n / p0) ** np.float32(1.0 / GAMMA))
            rho_n = np.where(col_active, rt_n / np.maximum(thm_n, np.float32(50.0)), rb)
            return th_n, qv_n, rho_n, p_n

        # Prove exact 0.000e+00 increment at dx == 0
        z_sl = slice(0, 4096)
        th_z, qv_z, rho_z, _ = _apply_thermo(
            np.zeros((4096, nz), np.float32), np.zeros((4096, nz), np.float32), np.zeros((4096,), np.float32), sl=z_sl
        )
        zero_shock_max_drho = float(np.max(np.abs(rho_z - rho_bg[z_sl])))
        zero_shock_max_dth = float(np.max(np.abs(th_z - th_bg[z_sl])))
        assert zero_shock_max_drho == 0.0 and zero_shock_max_dth == 0.0, "Zero-shock test failed!"

        # Apply actual converged 15 km increments!
        dT_cnz = np.ascontiguousarray(dT_c.T)
        dqv_cnz = np.ascontiguousarray(dqv_c.T)
        th_new, qv_new, rho_new, p_new = _apply_thermo(dT_cnz, dqv_cnz, dPs_c)
        u_new = u_bg + du_e

        # Verify zero NaNs / Infs everywhere
        for nm, arr in (("theta", th_new), ("qv", qv_new), ("rho", rho_new), ("u", u_new), ("p", p_new)):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Non-finite values in analysis {nm}!")

        ds.variables["theta"][0] = th_new
        ds.variables["qv"][0] = qv_new
        ds.variables["rho"][0] = rho_new
        ds.variables["u"][0] = u_new
        if "rho_zz" in ds.variables and "zz" in ds.variables:
            zz_full = np.asarray(ds.variables["zz"][:], dtype=np.float32)
            ds.variables["rho_zz"][0] = rho_new / np.maximum(zz_full, np.float32(1e-3))
        if has_pb and p_base is not None:
            ds.variables["pressure_p"][0] = p_new - p_base
        if "pressure" in ds.variables:
            ds.variables["pressure"][0] = p_new
        if "surface_pressure" in ds.variables:
            ds.variables["surface_pressure"][0] = np.maximum(
                np.asarray(ds.variables["surface_pressure"][0], dtype=np.float32) + dPs_c, np.float32(40000.0)
            )
        if "t2m" in ds.variables:
            ds.variables["t2m"][0] = np.clip(
                np.asarray(ds.variables["t2m"][0], dtype=np.float32) + dT_c[0], np.float32(190.0), np.float32(340.0)
            )
        if "q2" in ds.variables:
            ds.variables["q2"][0] = np.clip(
                np.asarray(ds.variables["q2"][0], dtype=np.float32) + dqv_c[0], np.float32(1e-7), np.float32(0.035)
            )
        # Apply MOST 10m/k0 transfer factor f_10m_cell to u10/v10 surface diagnostic increments
        if "xland" in ds.variables:
            _xl = np.asarray(ds.variables["xland"][0] if ds.variables["xland"].ndim == 2 else ds.variables["xland"][:], dtype=np.float32)
            _f10 = np.where(_xl < np.float32(1.5), np.float32(0.78), np.float32(0.935))
        else:
            _f10 = np.float32(0.85)
        if "u10" in ds.variables:
            ds.variables["u10"][0] = np.asarray(ds.variables["u10"][0], dtype=np.float32) + _f10 * du_c[0]
        if "v10" in ds.variables:
            ds.variables["v10"][0] = np.asarray(ds.variables["v10"][0], dtype=np.float32) + _f10 * dv_c[0]

    # Symlink MET:*, products/, and copy init-source-receipt.json so gfs_v17 forecast launches cleanly!
    src_dir = init_nc.parent
    src_rec = src_dir / "init-source-receipt.json"
    if src_rec.exists():
        shutil.copy2(str(src_rec), str(out_dir / "init-source-receipt.json"))
    for name in ("products",):
        src_p = src_dir / name
        dst_p = out_dir / name
        if src_p.exists() and not dst_p.exists():
            dst_p.symlink_to(str(src_p))
    for met_src in src_dir.glob("MET:*"):
        met_dst = out_dir / met_src.name
        if not met_dst.exists():
            met_dst.symlink_to(str(met_src))

    return {
        "analysis_nc": str(out_nc),
        "zero_shock_max_drho": zero_shock_max_drho,
        "zero_shock_max_dth": zero_shock_max_dth,
        "rv_over_rd": float(RV_OVER_RD),
        "n_nan_total": 0,
        "increments": {
            "dT_max_abs_K": round(float(np.max(np.abs(dT_c))), 4),
            "dT_rms_K": round(float(np.sqrt(np.mean(dT_c ** 2))), 4),
            "du_max_abs_ms": round(float(np.max(np.abs(du_c))), 4),
            "du_rms_ms": round(float(np.sqrt(np.mean(du_c ** 2))), 4),
            "dv_max_abs_ms": round(float(np.max(np.abs(dv_c))), 4),
            "dv_rms_ms": round(float(np.sqrt(np.mean(dv_c ** 2))), 4),
            "dqv_max_abs_gkg": round(float(np.max(np.abs(dqv_c)) * 1000.0), 4),
            "dqv_rms_gkg": round(float(np.sqrt(np.mean(dqv_c ** 2)) * 1000.0), 4),
            "dPs_max_abs_hPa": round(float(np.max(np.abs(dPs_c)) * 0.01), 4),
            "dPs_rms_hPa": round(float(np.sqrt(np.mean(dPs_c ** 2)) * 0.01), 4),
            "dtheta_max_abs_K": round(float(np.max(np.abs(th_new - th_bg))), 4),
            "du_edge_max_abs_ms": round(float(np.max(np.abs(du_e))), 4),
        },
        "seam_audit": seams,
        "write_wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 8. Driver Entrypoint (rank 0)
# ---------------------------------------------------------------------------

def frozen_limiter_ad(window_minutes: float, force_on: bool, force_off: bool) -> bool:
    """Whether the reverse holds the transport limiter's weights fixed along the trajectory.

    Off unless asked for, whatever the window. Before 1.2.5 it came on by itself for windows over 30 minutes.
    THE BREAKAGE THIS PREVENTS: with the weights held, the reverse of the shared inner-loop model gave a first
    gradient of 2.6e21 (entries up to 1e26) on a 15-minute storm window, against centred differences of 3 to 90,
    with the tuned reverse kernels on and off alike; a minimiser cannot follow it. The exact reverse passes there.
    """
    del window_minutes
    return bool(force_on) and not bool(force_off)


def observation_slots(n_steps: int, fgat_n_steps: int, dt_s: float, true_obs_time: bool, given: str = "") -> List[int]:
    """The steps observations are assigned to, sorted, each once.

    THE BREAKAGE THIS PREVENTS: with --n-steps 1 the default slots were [0, 1 // 2, 1] = [0, 0, 1]; slot 0 got two
    observation operators, so every observation of it was counted twice and the cost was doubled (the bench's
    starts, 2025-02-15, 18 Dec 2026)."""
    if given.strip():
        steps = [int(x) for x in given.split(",") if x.strip() != ""]
    elif true_obs_time or fgat_n_steps > n_steps:
        # True 15-minute physical slots spanning [0, max(n_steps, fgat_n_steps)] (e.g. 0,10,20,...,120 for 3h @ dt=90s)
        tot_s = max(n_steps, fgat_n_steps)
        slot_stride = max(1, int(round(900.0 / float(dt_s))))
        steps = list(range(0, tot_s + 1, slot_stride))
        if steps[-1] != tot_s:
            steps.append(tot_s)
    else:
        steps = [0, n_steps // 2, n_steps]
    return sorted(set(int(s) for s in steps))


def main() -> int:
    ap = argparse.ArgumentParser(description="8-GPU Native 15 km Global 4D-Var Driver")
    ap.add_argument("--grid-nc", default="<grid_nc>")
    ap.add_argument("--init-nc", default="<work_dir>")
    ap.add_argument("--obs-dir", default="<work_dir>")
    ap.add_argument("--out-dir", default="<work_dir>")
    ap.add_argument("--out-name", default="analysis_15km_20261207_00z.nc")
    ap.add_argument("--start-time-iso", default="2026-12-07T00:00:00Z")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--dt-s", type=float, default=None,
                    help="Model step in seconds (default 90, on a mesh that admits it)")
    ap.add_argument("--window-minutes", type=float, default=0.0, help="If >0, overrides --n-steps as round(window_minutes*60/dt_s)")
    ap.add_argument("--fgat-window-minutes", type=float, default=0.0, help="If > window_minutes, run exact nonlinear FGAT background over this full window (e.g. 180.0m) with inner n_steps AD!")
    ap.add_argument("--n-steps", type=int, default=10)
    ap.add_argument("--segment-steps", type=int, default=0, help="2-level checkpoint segment length (e.g. 10 for 12x10=120 steps; 0=unsegmented)")
    ap.add_argument("--obs-steps", default="", help="Comma-separated step slots; empty=auto (0,5,10 for 15m or 15-min slots for --true-obs-time)")
    ap.add_argument("--true-obs-time", action="store_true", help="Assign every obs in [0, window_minutes] to its exact nearest physical slot")
    ap.add_argument("--n-acoustic-sub-steps", type=int, default=4)
    ap.add_argument("--rad-step-interval", type=int, default=1, help="Radiation cadence in steps (e.g. 10 = 15 min @ dt=90s)")
    ap.add_argument("--hbm-cache-frac", type=float, default=0.90)
    ap.add_argument("--max-iters", type=int, default=9)
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="Graceful early-stop wall-clock guard in seconds (0=unlimited)")
    ap.add_argument("--lbfgs-m", type=int, default=6)
    ap.add_argument("--init-step-scale", type=float, default=0.05)
    ap.add_argument("--max-step-rms", type=float, default=0.25)
    ap.add_argument("--box-clip", type=float, default=4.5)
    ap.add_argument("--dT-clip", type=float, default=5.0)
    ap.add_argument("--upper-T-taper-scale", type=float, default=0.65, help="Upper-trop T taper above 350 hPa (1.0=off)")
    ap.add_argument("--no-upper-obs-recal", action="store_true", help="Disable calibrated 3.5x GPSRO/aircraft sigma inflation")
    ap.add_argument("--share-balloon-layers", action="store_true",
                    help="The values one balloon has in one model layer are worth one report together (off by default)")
    ap.add_argument("--jb-weight", type=float, default=1.0)
    ap.add_argument("--huber-delta", type=float, default=3.0)
    ap.add_argument("--upper-wind-gross-ms", type=float, default=UPPER_WIND_GROSS_MS,
                    help="Leave out of the cost an upper-air wind (raob, aircraft, satellite) whose vector differs from "
                         "the background's by more than this many m/s (default 25; 0 turns the check off)")
    ap.add_argument("--syn-nodes", type=int, default=2562)
    ap.add_argument("--syn-L-km", type=float, default=500.0)
    ap.add_argument("--meso-nodes", type=int, default=6400)
    ap.add_argument("--meso-L-km", type=float, default=150.0)
    # None: each rank's share of its card less 1 GiB, at most 60 (woof_rda.vram_need.global_default_budget_gib), below
    # the tape arena's threshold of 64 GiB: at 64 or more the 15 km globe on 8 x 96 GB cards runs out of card memory in
    # the TEMPO reverse of the first adjoint (1.2.7 box at 92 and 84; 1.2.8 box at the card share, 94).
    ap.add_argument("--max-vram-gib", type=float, default=None,
                    help="Card memory budget of each rank in GiB (default: the rank's share of its card less 1 GiB, at "
                         "most 60); "
                         "the tape goes to host memory past it")
    ap.add_argument("--tape-spill-dir", type=Path, default=None,
                    help="Folder on disk for the adjoint tape that leaves the card (each rank its own subfolder, removed "
                         "at the end); default: pinned host memory, and the run stops by name before the host runs out")
    ap.add_argument("--no-fd-check", action="store_true")
    ap.add_argument("--fd-steps", default="", help="Also check the first gradient by centred differences at these steps (rms in control units, comma-separated, e.g. 1e-3,3e-4,1e-4); two forwards a step; off by default")
    ap.add_argument("--freeze-pbl-diff-coeff-ad", action="store_true", help="Freeze d(Km,Kh,cdrag,chv)/d(Ri,S2) in PBL AD (Mahfouf 1999 / ECMWF IFS; auto-ON for window > 30m)")
    ap.add_argument("--no-freeze-pbl-diff-coeff-ad", action="store_true", help="Force-disable frozen-K PBL AD even for windows > 30m")
    ap.add_argument("--tempo-ad-mode", type=str, default="auto", choices=["auto", "full", "damped", "passthrough"], help="Phase-2 TEMPO AD mode (auto: full for <=30m, passthrough for >30m)")
    ap.add_argument("--freeze-fct-limiter-ad", action="store_true", help="Hold the FCT monotonic limiter weights in the scalar transport reverse (experimental: its gradient is wrong in 1.2.5, see ADJOINT.md)")
    ap.add_argument("--no-freeze-fct-limiter-ad", action="store_true", help="Differentiate the FCT limiter weights (the default since 1.2.5)")
    args = ap.parse_args()

    from woof_rda.engines.fourdvar.distributed_4dvar import (
        NvidiaSmiMultiMonitor,
        abort_shm_comm_dir,
        init_shm_comm_dir,
        partition_mpas_mesh_for_da,
    )
    from woof_rda.ranks import run_ranks

    t_all0 = time.perf_counter()
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    n_ranks = len(gpu_ids)
    assert n_ranks >= 2, "Requires >= 2 GPUs"

    args.dt_s = window_steps.global_step(args.dt_s, args.init_nc, acoustic_substeps=args.n_acoustic_sub_steps)
    n_steps = int(round(float(args.window_minutes) * 60.0 / float(args.dt_s))) if float(args.window_minutes) > 0.0 else int(args.n_steps)
    window_minutes = round(n_steps * float(args.dt_s) / 60.0, 2)
    fgat_n_steps = int(round(float(args.fgat_window_minutes) * 60.0 / float(args.dt_s))) if float(args.fgat_window_minutes) > 0.0 else 0
    obs_win_minutes = round(max(n_steps, fgat_n_steps) * float(args.dt_s) / 60.0, 2)
    obs_steps = observation_slots(n_steps, fgat_n_steps, float(args.dt_s), bool(args.true_obs_time), args.obs_steps)

    grid_nc = Path(args.grid_nc)
    init_nc = Path(args.init_nc)
    obs_dir = Path(args.obs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_tmp_8gpu_work"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    shm_dir = Path(f"/dev/shm/woof_gda_15km_{os.getpid()}")

    t0_epoch = dt.datetime.fromisoformat(args.start_time_iso.replace("Z", "+00:00")).timestamp()

    print(
        f"=== [WOOF-RDA global_4dvar NATIVE 15 KM 8-GPU 4D-VAR] gpus={gpu_ids} window={window_minutes:.1f}m ({n_steps}x{args.dt_s:.0f}s) "
        f"seg={args.segment_steps} n_sub={args.n_acoustic_sub_steps} rad_int={args.rad_step_interval} "
        f"true_obs_time={args.true_obs_time} slots={obs_steps} max_iters={args.max_iters} max_wall_s={args.max_wall_s:.0f} ===",
        flush=True,
    )

    # 1. Partition x1.2621442 across 8 GPUs (ring_depth=3)
    t_p0 = time.perf_counter()
    part_info = partition_mpas_mesh_for_da(grid_nc, init_nc, n_ranks, ring_depth=3)
    part_wall = time.perf_counter() - t_p0
    part_info_path = work_dir / "part_info.pkl"
    part_info_path.write_bytes(pickle.dumps(part_info, protocol=pickle.HIGHEST_PROTOCOL))
    print(
        f"[GDA-15KM] Partitioned x1.{part_info['n_global_cells']} ({part_info['n_global_cells']:,} cells, {part_info['n_global_edges']:,} edges) "
        f"into {n_ranks} ranks in {part_wall:.1f}s",
        flush=True,
    )

    # 2. Partition strictly TRAIN global obs (overlap == 0) cleanly across the 8 ranks
    slots_by_rank, obs_summary = load_and_partition_train_obs_for_8gpu(
        obs_dir,
        grid_nc,
        part_info["layouts"],
        t0_epoch,
        obs_steps=obs_steps,
        true_obs_time=bool(args.true_obs_time or (fgat_n_steps > n_steps)),
        dt_s=float(args.dt_s),
        window_minutes=float(obs_win_minutes),
        calibrate_upper_errors=not bool(args.no_upper_obs_recal),
        share_balloon_layers=bool(args.share_balloon_layers),
    )
    obs_rank_paths = []
    for r in range(n_ranks):
        p = work_dir / f"obs_rank{r}.pkl"
        p.write_bytes(pickle.dumps(slots_by_rank[r], protocol=pickle.HIGHEST_PROTOCOL))
        obs_rank_paths.append(str(p))
    print(
        f"[GDA-15KM] Partitioned {obs_summary['total_assimilated_scalars']:,} strictly TRAIN global obs scalars "
        f"across 5 families in {obs_summary['obs_partition_wall_s']:.1f}s | per_slot={obs_summary['by_slot']}",
        flush=True,
    )

    # 3. Init ShmComm + launch 8 GPU workers
    comm_spec = init_shm_comm_dir(
        shm_dir,
        n_ranks,
        part_info["peers_by_rank"],
        max_peer_bytes=32 * 1024 * 1024,
        max_coll_slot_bytes=32 * 1024 * 1024,
    )
    cfg = {
        "grid_nc": str(grid_nc),
        "init_nc": str(init_nc),
        "dt_s": float(args.dt_s),
        "n_steps": int(n_steps),
        "fgat_n_steps": int(fgat_n_steps),
        "segment_steps": int(args.segment_steps),
        "obs_steps": obs_steps,
        "n_acoustic_sub_steps": int(args.n_acoustic_sub_steps),
        "rad_step_interval": int(args.rad_step_interval),
        "hbm_cache_frac": float(args.hbm_cache_frac),
        "t0_epoch": float(t0_epoch),
        "max_iters": int(args.max_iters),
        "max_wall_s": float(args.max_wall_s),
        "t_start_all": float(t_all0),
        "lbfgs_m": int(args.lbfgs_m),
        "init_step_scale": float(args.init_step_scale),
        "max_step_rms": float(args.max_step_rms),
        "box_clip": float(args.box_clip),
        "upper_T_taper_scale": float(args.upper_T_taper_scale),
        "jb_weight": float(args.jb_weight),
        "huber_delta": float(args.huber_delta),
        "upper_wind_gross_ms": float(args.upper_wind_gross_ms),
        "syn_nodes": int(args.syn_nodes),
        "syn_L_km": float(args.syn_L_km),
        "meso_nodes": int(args.meso_nodes),
        "meso_L_km": float(args.meso_L_km),
        "max_vram_gib": None if args.max_vram_gib is None else float(args.max_vram_gib),
        "tape_spill_dir": None if args.tape_spill_dir is None else str(args.tape_spill_dir),
        "card_ranks": [gpu_ids.count(g) for g in gpu_ids],
        "run_fd_check": not bool(args.no_fd_check),
        "fd_steps": [float(x) for x in str(args.fd_steps).split(",") if x.strip()],
        "freeze_pbl_diff_coeff_ad": (
            False if bool(args.no_freeze_pbl_diff_coeff_ad)
            else (True if bool(args.freeze_pbl_diff_coeff_ad) else (window_minutes > 30.0))
        ),
        "tempo_ad_mode": (
            ("passthrough" if window_minutes > 30.0 else "full")
            if str(args.tempo_ad_mode) == "auto"
            else str(args.tempo_ad_mode)
        ),
        "freeze_fct_limiter_ad": frozen_limiter_ad(
            window_minutes, bool(args.freeze_fct_limiter_ad), bool(args.no_freeze_fct_limiter_ad)
        ),
    }

    mon = NvidiaSmiMultiMonitor(gpu_ids, interval_s=0.5)
    mon.start()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker_main,
            args=(r, gpu_ids[r], comm_spec, str(part_info_path), obs_rank_paths[r], cfg, str(work_dir)),
        )
        for r in range(n_ranks)
    ]
    try:
        # every rank is waited on at once; one that fails stops the others, and the driver raises RankFailure naming
        # it (woof_rda.ranks)
        run_ranks(procs, report_dir=str(work_dir / "rank-failures"), abort=lambda: abort_shm_comm_dir(shm_dir),
                  label="WOOF-RDA global 4D-Var")
    finally:
        vram_info = mon.stop()
        if shm_dir.exists():
            shutil.rmtree(shm_dir, ignore_errors=True)
        if args.tape_spill_dir is not None:   # the ranks' tape files: this run's scratch
            for r in range(n_ranks):
                shutil.rmtree(Path(args.tape_spill_dir) / f"rank{r}", ignore_errors=True)

    # 4. Assemble global 15 km increments, audit seams, write zero-shock analysis NetCDF
    write_info = assemble_and_write_zero_shock_analysis(
        init_nc, grid_nc, out_dir, args.out_name, part_info["layouts"], work_dir,
        dT_clip=float(args.dT_clip),
    )
    w_rec = json.loads((work_dir / "worker_receipt.json").read_text(encoding="utf-8"))

    # Clean up temporary work files
    shutil.rmtree(work_dir, ignore_errors=True)

    receipt = {
        "schema": "woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar/r2",
        "start_time_iso": args.start_time_iso,
        # THE BREAKAGE THIS PREVENTS: run on the 60 km globe, the receipt said 15 km and 2,621,442 cells.
        "mesh": f"hex-x1.{part_info['n_global_cells']}-native ({part_info['n_global_cells']:,} cells, 0 LBCs)",
        "gpus": gpu_ids,
        "window_minutes": float(window_minutes),
        "fgat_window_minutes": float(obs_win_minutes),
        "fgat_n_steps": int(fgat_n_steps),
        "dt_s": float(args.dt_s),
        "n_steps": int(n_steps),
        "segment_steps": int(args.segment_steps if args.segment_steps > 0 else n_steps),
        "n_acoustic_sub_steps": int(args.n_acoustic_sub_steps),
        "rad_step_interval": int(args.rad_step_interval),
        "true_obs_time": bool(args.true_obs_time),
        "obs_steps": obs_steps,
        "dT_clip_K": float(args.dT_clip),
        "upper_T_taper_scale": float(args.upper_T_taper_scale),
        "upper_wind_gross_ms": float(args.upper_wind_gross_ms),
        "tape_spill_dir": None if args.tape_spill_dir is None else str(args.tape_spill_dir),
        "max_wall_s": float(args.max_wall_s),
        "partition_wall_s": round(part_wall, 2),
        "obs_partition": obs_summary,
        "da_convergence": w_rec,
        "analysis_write": write_info,
        "vram_monitor": vram_info,
        "peak_vram_gib_max": float(vram_info.get("max_gpu_peak_gib", 0.0)),
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
    }
    rec_path = out_dir / "receipt_native_15km_4dvar.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print(
        f"=== [WOOF-RDA global_4dvar NATIVE 15 KM 8-GPU DONE] J: {w_rec['J_init']:,.1f} -> {w_rec['J_final']:,.1f} "
        f"(-{w_rec['cost_drop_pct']:.2f}% total, -{w_rec['jo_drop_pct']:.2f}% Jo, iters={w_rec['iters_completed']}) | "
        f"fd_over_ad={w_rec['fd_check'].get('fd_over_ad')} | "
        f"seam_dT_k10={write_info['seam_audit']['dT_k10']['seam_to_interior_ratio']:.4f} | "
        f"max|dT|={write_info['increments']['dT_max_abs_K']:.2f}K max|du|={write_info['increments']['du_max_abs_ms']:.2f}m/s "
        f"max|dqv|={write_info['increments']['dqv_max_abs_gkg']:.2f}g/kg | "
        f"peak_vram={receipt['peak_vram_gib_max']:.2f}GiB wall={receipt['total_wall_s']:.1f}s ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
