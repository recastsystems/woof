#!/usr/bin/env python3
"""WOOF-RDA Synoptic + Storm-Scale Coupled Control Transform (exact analytical adjoint, zero-shock at v==0)."""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cupy as cp
import numpy as np

from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
from .all7_obs_operators_gpu import SynopticCoarseB
from .compiled_hrrrv5_model import PROG_KEYS, RVORD, RegionalCompiledHrrrv5Model
from .global_vr_support import (
    SphericalSynopticCoarseB,
    compute_cell_dx_km,
    compute_storm_scale_taper,
    detect_mesh_topology,
    spans_dateline_or_high_lat,
)
from .obs_and_b_gpu import ControlConfig, ControlToMpasTransform, coupled_rain_number
from .true_spread import LargeParts, column_heights, refuse_global_mesh


class SynopticPlusConvControlTransform:
    """Combines storm/mesoscale Voronoi B^{1/2} (8 fields) + true synoptic-scale (L=240 km)
    coarse-grid B_syn^{1/2} (4 fields: u, v, theta, qv) with EXACT analytical adjoint and
    exact zero-shock (0.000e+00 at v==0)!"""

    def __init__(
        self,
        model: RegionalCompiledHrrrv5Model,
        geom: MpasGpuGeometry,
        cfg: ControlConfig,
        *,
        w_syn_uv: float = 0.65,
        w_syn_tq: float = 0.55,
        sigma_syn_u: float = 3.5,
        sigma_syn_th: float = 1.5,
        sigma_syn_qv: float = 0.0020,
        mesh_topology: str = "auto",
        dx_storm_cutoff_km: float = 6.5,
        dx_storm_width_km: float = 1.2,
        large_parts: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        if (large_parts is not None) != bool(cfg.true_spread):
            raise ValueError("true_spread is one choice for the storm part and the larger parts")
        self.base = ControlToMpasTransform(model, geom, cfg)
        topo_info = detect_mesh_topology(geom, requested_mode=mesh_topology)
        self.mesh_topology = topo_info.topology
        use_spherical = (self.mesh_topology == "global_vr") or spans_dateline_or_high_lat(geom.lat_deg, geom.lon_deg)
        self.large = None
        if large_parts is not None:
            if use_spherical:
                refuse_global_mesh()
            self.large = LargeParts(lambda dx, corr: SynopticCoarseB(geom, dx_km=dx, corr_km=corr), large_parts,
                                    column_heights(geom.z_agl_np), np.asarray(geom.z_agl_np))
            self.syn_B = self.large
        elif use_spherical:
            self.syn_B = SphericalSynopticCoarseB(geom, dx_km=25.0, corr_km=240.0, use_cupy=True)
        else:
            self.syn_B = SynopticCoarseB(geom, dx_km=25.0)
        if self.mesh_topology == "global_vr":
            dx_km = compute_cell_dx_km(geom)
            w_st = compute_storm_scale_taper(
                dx_km, dx_cutoff_km=float(dx_storm_cutoff_km), width_km=float(dx_storm_width_km)
            )
            self.storm_taper_nzc = cp.asarray(w_st[None, :], dtype=cp.float32)
        else:
            self.storm_taper_nzc = None
        self.model = model
        self.cfg = cfg
        self.w_syn_uv = float(w_syn_uv)
        self.w_syn_tq = float(w_syn_tq)
        self.sigma_syn = (float(sigma_syn_u), float(sigma_syn_u), float(sigma_syn_th), float(sigma_syn_qv))
        self.n_base = self.base.total_size
        self.syn_field_size = self.syn_B.coarse_size
        self.n_syn_fields = 4  # u, v, theta, qv
        self.total_size = self.n_base + self.n_syn_fields * self.syn_field_size

        # Expose layout metadata for per-field preconditioning (8 base + 4 synoptic = 12 blocks!)
        self.block_slices = (
            [(i * self.base.field_size, (i + 1) * self.base.field_size) for i in range(8)]
            + [(self.n_base + j * self.syn_field_size, self.n_base + (j + 1) * self.syn_field_size) for j in range(4)]
        )
        self.block_scale_rel = (1.0, 1.0, 0.80, 0.80, 0.90, 0.55, 0.55, 0.55, 0.65, 0.65, 0.50, 0.50)

    def _large_sigma(self, j: int) -> np.float32:
        return np.float32((self.w_syn_uv if j < 2 else self.w_syn_tq) * self.sigma_syn[j])

    def large_increment(self, v: cp.ndarray, j: int) -> cp.ndarray:
        """(nz, nCells) increment of the larger parts in field j: 0 u, 1 v, 2 theta, 3 vapour."""
        return self.large.fwd(v, j).T if self.large is not None else self.syn_B.fwd(v).T * self._large_sigma(j)

    def large_increment_adj(self, x: cp.ndarray, j: int) -> cp.ndarray:
        return self.large.adj(x, j) if self.large is not None else self.syn_B.adj(x) * self._large_sigma(j)

    def forward(self, v_flat: cp.ndarray) -> Tuple[Dict[str, cp.ndarray], Dict[str, Any]]:
        b = self.base
        c = self.cfg
        vs_base = b._unpack_v(v_flat[:self.n_base])
        vs_syn = [
            v_flat[self.n_base + j * self.syn_field_size:self.n_base + (j + 1) * self.syn_field_size]
            for j in range(4)
        ]

        # Storm/mesoscale (tapered by dx_cell in global_vr) + true L=240 km synoptic increments (full global!)
        du_syn = self.large_increment(vs_syn[0], 0)
        dv_syn = self.large_increment(vs_syn[1], 1)
        dth_syn = self.large_increment(vs_syn[2], 2)
        dqv_syn = self.large_increment(vs_syn[3], 3)

        st_mask = b.int_mask_nzc if self.storm_taper_nzc is None else (b.int_mask_nzc * self.storm_taper_nzc)
        du = (b.B_dyn.apply_sqrt(vs_base[0]).T * np.float32(c.sigma_u) * st_mask + du_syn * b.int_mask_nzc)
        dv = (b.B_dyn.apply_sqrt(vs_base[1]).T * np.float32(c.sigma_v) * st_mask + dv_syn * b.int_mask_nzc)
        dw = b.B_dyn.apply_sqrt(vs_base[2]).T * np.float32(c.sigma_w) * st_mask
        dth = (b.B_dyn.apply_sqrt(vs_base[3]).T * np.float32(c.sigma_th) * st_mask + dth_syn * b.int_mask_nzc)
        dqv = (b.B_dyn.apply_sqrt(vs_base[4]).T * np.float32(c.sigma_qv) * st_mask + dqv_syn * b.int_mask_nzc) * b.qv_shape
        dsr = b.B_hyd.apply_sqrt(vs_base[5]).T * np.float32(c.sigma_sr) * st_mask * b.qr_shape
        dss = b.B_hyd.apply_sqrt(vs_base[6]).T * np.float32(c.sigma_ss) * st_mask
        dsg = b.B_hyd.apply_sqrt(vs_base[7]).T * np.float32(c.sigma_sg) * st_mask

        x0 = {k: b.bg_pad[k].copy() for k in PROG_KEYS}
        du_edge_pad = self.model.cell_uv_to_edge(cp.ascontiguousarray(du), cp.ascontiguousarray(dv))
        x0["rho_u"][:, :self.model.n_edges] += (
            du_edge_pad[:, :self.model.n_edges] * self.model.rho_edge0_d * self.model.edge_keep_d[None, :self.model.n_edges]
        )
        dw_if = cp.zeros((b.nz + 1, b.nC), dtype=cp.float32)
        dw_if[1:b.nz] = np.float32(0.5) * (dw[0:b.nz - 1] + dw[1:b.nz])
        x0["rho_w"][:, :b.nC] += dw_if * self.model.rho_if0_d

        qv_raw = b.qv0 + dqv
        qv_mask = (qv_raw >= np.float32(1e-7)) & (qv_raw <= np.float32(0.035))
        qv_new = cp.clip(qv_raw, np.float32(1e-7), np.float32(0.035))
        th_new = b.th0 + dth
        d_thm = (th_new * (np.float32(1.0) + np.float32(RVORD) * qv_new)) - (b.th0 * (np.float32(1.0) + np.float32(RVORD) * b.qv0))
        x0["rho_theta"][:, :b.nC] += b.rho_zz0 * d_thm
        x0["scalars"][0, :, :b.nC] = qv_new

        from woof_rda.engines.fast.tempo_refl_gpu import Q_EPS_G, Q_EPS_R, Q_EPS_S
        s_min_r = np.float32(math.sqrt(Q_EPS_R))
        s_min_s = np.float32(math.sqrt(Q_EPS_S))
        s_min_g = np.float32(math.sqrt(Q_EPS_G))
        sr_raw = b.sr0 + dsr; ss_raw = b.ss0 + dss; sg_raw = b.sg0 + dsg
        sr_pos = (sr_raw > s_min_r).astype(np.float32)
        ss_pos = (ss_raw > s_min_s).astype(np.float32)
        sg_pos = (sg_raw > s_min_g).astype(np.float32)
        sr_new = cp.maximum(s_min_r, sr_raw)
        ss_new = cp.maximum(s_min_s, ss_raw)
        sg_new = cp.maximum(s_min_g, sg_raw)
        qr_new = cp.maximum(np.float32(0.0), sr_new * sr_new - np.float32(Q_EPS_R))
        qs_new = cp.maximum(np.float32(0.0), ss_new * ss_new - np.float32(Q_EPS_S))
        qg_new = cp.maximum(np.float32(0.0), sg_new * sg_new - np.float32(Q_EPS_G))
        x0["scalars"][2, :, :b.nC] = cp.where(dsr != np.float32(0.0), qr_new, x0["scalars"][2, :, :b.nC])
        x0["scalars"][4, :, :b.nC] = cp.where(dss != np.float32(0.0), qs_new, x0["scalars"][4, :, :b.nC])
        x0["scalars"][5, :, :b.nC] = cp.where(dsg != np.float32(0.0), qg_new, x0["scalars"][5, :, :b.nC])

        dnr_dqr = cp.zeros_like(qr_new)
        if c.couple_nr_to_qr:
            nr_new, dnr_dqr = coupled_rain_number(qr_new, b.qr0, b.bg_pad["scalars"][7, :, :b.nC], b.n0r_nzc, b.rho_dry0)
            x0["scalars"][7, :, :b.nC] = cp.where(dsr != np.float32(0.0), nr_new, x0["scalars"][7, :, :b.nC])

        cache = {
            "th_new": th_new, "qv_new": qv_new, "qv_mask": qv_mask.astype(np.float32),
            "sr_new": sr_new, "ss_new": ss_new, "sg_new": sg_new,
            "sr_pos": sr_pos, "ss_pos": ss_pos, "sg_pos": sg_pos,
            "dnr_dqr": dnr_dqr,
            "du_syn": du_syn, "dv_syn": dv_syn,
        }
        return x0, cache

    def adjoint(self, xbar_pad: Mapping[str, cp.ndarray], cache: Mapping[str, Any]) -> cp.ndarray:
        b = self.base
        c = self.cfg
        nC = b.nC; nE = self.model.n_edges

        adj_ue_pad = cp.zeros((b.nz, self.model.n_edges_pad), dtype=cp.float32)
        adj_ue_pad[:, :nE] = xbar_pad["rho_u"][:, :nE] * self.model.rho_edge0_d * self.model.edge_keep_d[None, :nE]
        adj_du, adj_dv = self.model.cell_uv_to_edge_adj(adj_ue_pad)

        adj_dw_if = xbar_pad["rho_w"][:, :nC] * self.model.rho_if0_d
        adj_dw = cp.zeros((b.nz, nC), dtype=cp.float32)
        adj_dw[0:b.nz - 1] += np.float32(0.5) * adj_dw_if[1:b.nz]
        adj_dw[1:b.nz] += np.float32(0.5) * adj_dw_if[1:b.nz]

        adj_rt = xbar_pad["rho_theta"][:, :nC]
        th_new = cache["th_new"]; qv_new = cache["qv_new"]
        adj_dth = adj_rt * b.rho_zz0 * (np.float32(1.0) + np.float32(RVORD) * qv_new)
        adj_dqv = (xbar_pad["scalars"][0, :, :nC] + adj_rt * b.rho_zz0 * th_new * np.float32(RVORD)) * cache["qv_mask"] * b.qv_shape

        adj_qr = xbar_pad["scalars"][2, :, :nC] + xbar_pad["scalars"][7, :, :nC] * cache["dnr_dqr"]
        adj_qs = xbar_pad["scalars"][4, :, :nC]
        adj_qg = xbar_pad["scalars"][5, :, :nC]
        adj_dsr = adj_qr * (np.float32(2.0) * cache["sr_new"]) * cache["sr_pos"]
        adj_dss = adj_qs * (np.float32(2.0) * cache["ss_new"]) * cache["ss_pos"]
        adj_dsg = adj_qg * (np.float32(2.0) * cache["sg_new"]) * cache["sg_pos"]

        guard = getattr(self, "column_guard", None)
        if guard is not None:          # single columns that ran away, cut before the smoothing spreads them (column_guard)
            m = b.int_mask_nzc; f = np.float32
            adj_du, adj_dv, adj_dw, adj_dth, adj_dqv, adj_dsr, adj_dss, adj_dsg = guard(
                [adj_du[:, :nC], adj_dv[:, :nC], adj_dw, adj_dth, adj_dqv, adj_dsr, adj_dss, adj_dsg],
                [m * f(c.sigma_u), m * f(c.sigma_v), m * f(c.sigma_w), m * f(c.sigma_th), m * f(c.sigma_qv),
                 m * b.qr_shape * f(c.sigma_sr), m * f(c.sigma_ss), m * f(c.sigma_sg)])

        # Masked cell-major (nC, nz) cotangents (exact transpose of storm_taper_nzc for B_dyn/B_hyd; full global for syn_B!)
        st_mask = b.int_mask_nzc if self.storm_taper_nzc is None else (b.int_mask_nzc * self.storm_taper_nzc)
        au_syn_cnz = cp.ascontiguousarray((adj_du * b.int_mask_nzc).T)
        av_syn_cnz = cp.ascontiguousarray((adj_dv * b.int_mask_nzc).T)
        ath_syn_cnz = cp.ascontiguousarray((adj_dth * b.int_mask_nzc).T)
        aqv_syn_cnz = cp.ascontiguousarray((adj_dqv * b.int_mask_nzc).T)

        au_st_cnz = au_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_du * st_mask).T)
        av_st_cnz = av_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dv * st_mask).T)
        aw_st_cnz = cp.ascontiguousarray((adj_dw * st_mask).T)
        ath_st_cnz = ath_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dth * st_mask).T)
        aqv_st_cnz = aqv_syn_cnz if self.storm_taper_nzc is None else cp.ascontiguousarray((adj_dqv * st_mask).T)

        g_base = [
            b.B_dyn.apply_sqrt_t(au_st_cnz) * np.float32(c.sigma_u),
            b.B_dyn.apply_sqrt_t(av_st_cnz) * np.float32(c.sigma_v),
            b.B_dyn.apply_sqrt_t(aw_st_cnz) * np.float32(c.sigma_w),
            b.B_dyn.apply_sqrt_t(ath_st_cnz) * np.float32(c.sigma_th),
            b.B_dyn.apply_sqrt_t(aqv_st_cnz) * np.float32(c.sigma_qv),
            b.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsr * st_mask * b.qr_shape).T)) * np.float32(c.sigma_sr),
            b.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dss * st_mask).T)) * np.float32(c.sigma_ss),
            b.B_hyd.apply_sqrt_t(cp.ascontiguousarray((adj_dsg * st_mask).T)) * np.float32(c.sigma_sg),
        ]
        g_syn = [
            self.large_increment_adj(au_syn_cnz, 0),
            self.large_increment_adj(av_syn_cnz, 1),
            self.large_increment_adj(ath_syn_cnz, 2),
            self.large_increment_adj(aqv_syn_cnz, 3),
        ]
        return cp.concatenate([g.ravel() for g in g_base] + [g.ravel() for g in g_syn]).astype(cp.float32)


