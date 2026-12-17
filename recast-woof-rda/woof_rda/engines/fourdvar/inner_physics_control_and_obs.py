#!/usr/bin/env python3
"""WOOF-RDA — Standalone GPU-Native Rapid Storm-Scale 4D-Var.

Inner-Physics Control Transform (extending SynopticPlusConvControlTransform with
coupled RUC tskin/tsoil control) and Monin-Obukhov Surface 2m/10m Observation
Operator for InnerPhysicsCompiledHrrrv5Model.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, Mapping, Optional, Tuple

import cupy as cp
import numpy as np


from ..det_scatter import GatherPlan, add_at_each
from .all7_obs_operators_gpu import DenseSurfaceObs, eval_all7_extra_obs_and_cotangent
from .inner_physics_model import InnerPhysicsCompiledHrrrv5Model
from .global_vr_support import (
    SphericalSurface2DCoarseB,
    detect_mesh_topology,
    spans_dateline_or_high_lat,
)
from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
from woof_rda.engines.fast.multi_radar_obs_gpu import huber_loss_and_grad
from .obs_and_b_gpu import ControlConfig
from .synoptic_control import SynopticPlusConvControlTransform


class Surface2DCoarseB:
    """Exact-transpose 2D Gaussian-correlated coarse-grid B^{1/2} for land skin/soil temperature.

    Automatically uses 3D unit-vector SphericalSurface2DCoarseB (dateline & pole safe)
    when mesh_topology == 'global_vr' or coordinates span +/-180 deg / high latitudes!
    """

    def __init__(
        self,
        geom: MpasGpuGeometry,
        *,
        dx_km: float = 18.0,
        corr_km: float = 45.0,
        mesh_topology: str = "auto",
    ) -> None:
        import math
        self.nC = int(geom.nCells)
        topo_info = detect_mesh_topology(geom, requested_mode=mesh_topology)
        self.mesh_topology = topo_info.topology
        use_spherical = (self.mesh_topology == "global_vr") or spans_dateline_or_high_lat(geom.lat_deg, geom.lon_deg)
        self._spherical_b: Optional[SphericalSurface2DCoarseB] = None
        if use_spherical:
            self._spherical_b = SphericalSurface2DCoarseB(geom, dx_km=dx_km, corr_km=corr_km, use_cupy=True)
            self.coarse_size = int(self._spherical_b.coarse_size)
            self.ny = self.coarse_size
            self.nx = 1
            return

        lat_min = float(np.min(geom.lat_deg)) - 0.3
        lat_max = float(np.max(geom.lat_deg)) + 0.3
        lon_min = float(np.min(geom.lon_deg)) - 0.3
        lon_max = float(np.max(geom.lon_deg)) + 0.3
        dlat = dx_km / 111.32
        dlon = dx_km / (111.32 * max(0.2, math.cos(math.radians(float(np.mean(geom.lat_deg))))))
        self.ny = int(math.ceil((lat_max - lat_min) / dlat)) + 1
        self.nx = int(math.ceil((lon_max - lon_min) / dlon)) + 1
        self.coarse_size = self.ny * self.nx

        def _gauss_mat(n: int, sigma_pts: float) -> cp.ndarray:
            idx = np.arange(n, dtype=np.float64)
            K = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) ** 2) / max(1e-6, sigma_pts ** 2))
            row_n = np.sqrt(np.maximum(1e-12, np.sum(K * K, axis=1)))
            return cp.asarray((K / row_n[:, None]).astype(np.float32))

        sig_pts = max(0.8, corr_km / dx_km)
        self.Gy = _gauss_mat(self.ny, sig_pts)
        self.Gx = _gauss_mat(self.nx, sig_pts)

        fy = (geom.lat_deg - lat_min) / dlat
        fx = (geom.lon_deg - lon_min) / dlon
        iy0 = np.clip(np.floor(fy).astype(np.int32), 0, self.ny - 2)
        ix0 = np.clip(np.floor(fx).astype(np.int32), 0, self.nx - 2)
        wy1 = np.clip(fy - iy0, 0.0, 1.0).astype(np.float32)
        wx1 = np.clip(fx - ix0, 0.0, 1.0).astype(np.float32)
        wy0 = (1.0 - wy1).astype(np.float32)
        wx0 = (1.0 - wx1).astype(np.float32)

        self.idx00 = cp.asarray((iy0 * self.nx + ix0).astype(np.int32))
        self.idx01 = cp.asarray((iy0 * self.nx + (ix0 + 1)).astype(np.int32))
        self.idx10 = cp.asarray(((iy0 + 1) * self.nx + ix0).astype(np.int32))
        self.idx11 = cp.asarray(((iy0 + 1) * self.nx + (ix0 + 1)).astype(np.int32))
        self.w00 = cp.asarray(wy0 * wx0)
        self.w01 = cp.asarray(wy0 * wx1)
        self.w10 = cp.asarray(wy1 * wx0)
        self.w11 = cp.asarray(wy1 * wx1)
        # The transpose of the bilinear read: each coarse point sums its cells in a fixed order (det_scatter).
        self._adj_plan = GatherPlan(
            cp.stack([self.idx00, self.idx01, self.idx10, self.idx11], axis=1).ravel(),
            cp.repeat(cp.arange(self.nC, dtype=cp.int64), 4),
        )
        self._adj_w = self._adj_plan.weight("bilinear", cp.stack([self.w00, self.w01, self.w10, self.w11], axis=1))

    def fwd(self, v_flat: cp.ndarray) -> cp.ndarray:
        if self._spherical_b is not None:
            return self._spherical_b.fwd(v_flat)
        c2d = self.Gy @ v_flat.reshape(self.ny, self.nx) @ self.Gx.T
        cf = c2d.ravel()
        return self.w00 * cf[self.idx00] + self.w01 * cf[self.idx01] + self.w10 * cf[self.idx10] + self.w11 * cf[self.idx11]

    def adj(self, adj_nC: cp.ndarray) -> cp.ndarray:
        if self._spherical_b is not None:
            return self._spherical_b.adj(adj_nC)
        cf = cp.zeros((self.coarse_size,), dtype=cp.float32)
        self._adj_plan.gather(cf, cp.ascontiguousarray(adj_nC, dtype=cp.float32), wa=self._adj_w)
        return (self.Gy.T @ cf.reshape(self.ny, self.nx) @ self.Gx).ravel()


class InnerPhysicsControlTransform:
    """Extends SynopticPlusConvControlTransform with a smooth 2D RUC Skin/Soil control block.

    Control vector layout:
      [0 .. n_atm-1]             : SynopticPlusConvControlTransform (u,v,w,th,qv,sr,ss,sg + synoptic u,v,th,qv)
      [n_atm .. n_atm+n_sfc-1]   : 2D smooth land-surface tskin control (sigma_tskin, coupled tsoil = soil_couple * dtskin)

    Exact zero-shock at v == 0: x0["tskin"] == tskin0_d, x0["tsoil"] == tsoil0_d bitwise!
    """

    def __init__(
        self,
        model: InnerPhysicsCompiledHrrrv5Model,
        geom: MpasGpuGeometry,
        cfg: ControlConfig,
        *,
        sigma_tskin: float = 2.0,
        soil_couple: float = 0.45,
        sfc_grid_km: float = 18.0,
        sfc_corr_km: float = 45.0,
        mesh_topology: str = "auto",
        dx_storm_cutoff_km: float = 6.5,
        dx_storm_width_km: float = 1.2,
        **syn_kwargs,
    ) -> None:
        self.model = model
        self.geom = geom
        self.cfg = cfg
        self.atm_xform = SynopticPlusConvControlTransform(
            model,
            geom,
            cfg,
            mesh_topology=mesh_topology,
            dx_storm_cutoff_km=dx_storm_cutoff_km,
            dx_storm_width_km=dx_storm_width_km,
            **syn_kwargs,
        )
        self.mesh_topology = self.atm_xform.mesh_topology
        self.base = self.atm_xform.base
        self.sigma_tskin = float(sigma_tskin)
        self.soil_couple = float(soil_couple)

        # 2D smooth horizontal correlation operator for land skin/soil temperature
        self.sfc_B = Surface2DCoarseB(
            geom, dx_km=float(sfc_grid_km), corr_km=float(sfc_corr_km), mesh_topology=self.mesh_topology
        )
        self.n_atm = int(self.atm_xform.total_size)
        self.n_sfc = int(self.sfc_B.coarse_size)
        self.total_size = self.n_atm + self.n_sfc

        # Land interior mask (water and boundary cells keep background skin/soil!)
        self.land_keep_nC = (model.landmask_d[:model.n_cells] * model.cell_keep_d[:model.n_cells]).astype(cp.float32)

        # Expose block slices for preconditioned L-BFGS (12 atm blocks + 1 tskin block = 13 blocks)
        self.block_slices = list(self.atm_xform.block_slices) + [(self.n_atm, self.total_size)]
        self.block_scale_rel = tuple(self.atm_xform.block_scale_rel) + (0.75,)

    def forward(self, v_flat: cp.ndarray) -> Tuple[Dict[str, cp.ndarray], Dict[str, Any]]:
        x0, atm_cache = self.atm_xform.forward(v_flat[:self.n_atm])
        v_sfc = v_flat[self.n_atm:self.total_size]

        # Exact zero-shock when v_sfc == 0
        dts_nC = self.sfc_B.fwd(v_sfc) * np.float32(self.sigma_tskin) * self.land_keep_nC
        ts_new = self.model.tskin0_d.copy()
        t1_new = self.model.tsoil0_d.copy()
        ts_new[:self.model.n_cells] = ts_new[:self.model.n_cells] + dts_nC
        t1_new[:self.model.n_cells] = t1_new[:self.model.n_cells] + np.float32(self.soil_couple) * dts_nC
        if self.model.n_cells_pad > self.model.n_cells:
            ts_new[-1] = ts_new[0]
            t1_new[-1] = t1_new[0]
        x0["tskin"] = ts_new
        x0["tsoil"] = t1_new
        return x0, {"atm_cache": atm_cache}

    def adjoint(self, xbar_pad: Mapping[str, cp.ndarray], cache: Mapping[str, Any]) -> cp.ndarray:
        g_atm = self.atm_xform.adjoint(xbar_pad, cache["atm_cache"])
        nC = self.model.n_cells
        def surface_seed(name: str) -> cp.ndarray:
            if name not in xbar_pad:
                return cp.zeros(nC, dtype=cp.float32)
            seed = cp.asarray(xbar_pad[name], dtype=cp.float32)
            if self.model.n_cells_pad > nC and seed.size == self.model.n_cells_pad:
                # forward copies cell zero into the last slot. Its seed
                # belongs to cell zero before masking and smoothing.
                owned = seed[:nC].copy()
                owned[:1] += seed[-1:]
                return owned
            return seed[:nC]

        a_ts = surface_seed("tskin")
        a_t1 = surface_seed("tsoil")
        a_dts = (a_ts + np.float32(self.soil_couple) * a_t1) * self.land_keep_nC * np.float32(self.sigma_tskin)
        g_sfc = self.sfc_B.adj(a_dts)
        return cp.concatenate([g_atm, g_sfc])


def eval_mo_surface_obs_and_cotangent(
    model: InnerPhysicsCompiledHrrrv5Model,
    state_pad: Mapping[str, cp.ndarray],
    cot_pad: Dict[str, cp.ndarray],
    *,
    dense_sfc: Optional[DenseSurfaceObs] = None,
    w_dense_sfc: float = 20.0,
    sigma_t2m: float = 1.3,
    sigma_q2m: float = 0.0012,
    sigma_uv10: float = 2.0,
    huber_delta: float = 3.0,
) -> float:
    """Evaluate dense surface stations (T2m, Q2m, U10, V10) through differentiable Monin-Obukhov
    diagnostics and accumulate exact cotangents into (rho_theta, rho, scalars[0], rho_u, tskin)."""
    if dense_sfc is None or dense_sfc.n_obs <= 0 or w_dense_sfc <= 0.0:
        return 0.0

    t2m, q2m, u10, v10, cache = model.diagnose_surface_2m10m(state_pad)
    ci = dense_sfc.cell_idx
    w_s = np.float32(w_dense_sfc)

    # Exact outer-loop innovation anchoring (Courtier et al. 1994):
    # H_eff(x) = H_inner(x) + (H_outer(x_b) - H_inner(x_b)) cancels M_inner-M_outer drift identically!
    t2_ev = (t2m[ci] + dense_sfc.bias_t) if getattr(dense_sfc, "bias_t", None) is not None else t2m[ci]
    q2_ev = (q2m[ci] + dense_sfc.bias_qv) if getattr(dense_sfc, "bias_qv", None) is not None else q2m[ci]
    u10_ev = (u10[ci] + dense_sfc.bias_u) if getattr(dense_sfc, "bias_u", None) is not None else u10[ci]
    v10_ev = (v10[ci] + dense_sfc.bias_v) if getattr(dense_sfc, "bias_v", None) is not None else v10[ci]
    inv_sig_q = (
        (np.float32(1.0) / cp.maximum(np.float32(3.0e-4), dense_sfc.sigma_qv))
        if getattr(dense_sfc, "sigma_qv", None) is not None
        else cp.full_like(ci, np.float32(1.0 / sigma_q2m), dtype=cp.float32)
    )

    jt, gt = huber_loss_and_grad(
        t2_ev, dense_sfc.t_obs,
        cp.full_like(ci, np.float32(1.0 / sigma_t2m), dtype=cp.float32),
        dense_sfc.valid_t * w_s, huber_delta,
    )
    jq, gq = huber_loss_and_grad(
        q2_ev, dense_sfc.qv_obs,
        inv_sig_q,
        dense_sfc.valid_qv * w_s, huber_delta,
    )
    ju, gu = huber_loss_and_grad(
        u10_ev, dense_sfc.u_obs,
        cp.full_like(ci, np.float32(1.0 / sigma_uv10), dtype=cp.float32),
        dense_sfc.valid_uv * w_s, huber_delta,
    )
    jv, gv = huber_loss_and_grad(
        v10_ev, dense_sfc.v_obs,
        cp.full_like(ci, np.float32(1.0 / sigma_uv10), dtype=cp.float32),
        dense_sfc.valid_uv * w_s, huber_delta,
    )

    nC = model.n_cells
    a_t2m = cp.zeros((nC,), dtype=cp.float32)
    a_q2m = cp.zeros((nC,), dtype=cp.float32)
    a_u10 = cp.zeros((nC,), dtype=cp.float32)
    a_v10 = cp.zeros((nC,), dtype=cp.float32)
    add_at_each(ci, (a_t2m, gt), (a_q2m, gq), (a_u10, gu), (a_v10, gv))

    model.diagnose_surface_2m10m_adjoint(cache, a_t2m, a_q2m, a_u10, a_v10, cot_pad)
    return float(jt + jq + ju + jv)


def eval_all7_inner_physics_extra_obs(
    model: InnerPhysicsCompiledHrrrv5Model,
    state_pad: Mapping[str, cp.ndarray],
    cot_pad: Dict[str, cp.ndarray],
    *,
    upper_air=None,
    dense_sfc: Optional[DenseSurfaceObs] = None,
    abi_wv=None,
    glm_slot=None,
    w_upper_uv: float = 20.0,
    w_upper_tq: float = 12.0,
    w_dense_sfc: float = 20.0,
    w_abi_wv: float = 30.0,
    w_glm: float = 200.0,
    sigma_t2m: float = 1.3,
    sigma_uv10: float = 2.0,
) -> Dict[str, float]:
    """All-7 extra obs evaluator using Monin-Obukhov T2m/Q2m/U10/V10 for dense_sfc
    (coupled directly to tskin + PBL) and existing exact GPU ops for upper_air, ABI WV, GLM."""
    costs = eval_all7_extra_obs_and_cotangent(
        model, state_pad, cot_pad,
        upper_air=upper_air,
        dense_sfc=None,  # Handled below via Monin-Obukhov surface layer!
        abi_wv=abi_wv,
        glm_slot=glm_slot,
        w_upper_uv=w_upper_uv,
        w_upper_tq=w_upper_tq,
        w_dense_sfc=0.0,
        w_abi_wv=w_abi_wv,
        w_glm=w_glm,
    )
    costs["Jo_dense_sfc"] = eval_mo_surface_obs_and_cotangent(
        model, state_pad, cot_pad,
        dense_sfc=dense_sfc,
        w_dense_sfc=w_dense_sfc,
        sigma_t2m=sigma_t2m,
        sigma_uv10=sigma_uv10,
    )
    return costs
