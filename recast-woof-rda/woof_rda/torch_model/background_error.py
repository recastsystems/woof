"""RDA's two-scale balanced background error model on a model's latitude-longitude grid, and the increment of every
controlled key.

``B^{1/2}`` is the global driver's: two ``BalancedSphericalB`` scales (synoptic 2,562 Fibonacci nodes at 500 km, weight
sqrt(0.65); mesoscale 6,400 nodes at 150 km, weight sqrt(0.35)) with the calibrated error standard deviations
(``calibrated_multiscale_b_sigmas``), geostrophic and thermal-wind balance, the upper-troposphere temperature taper and
the moisture taper. It is defined on the nodes, so the grid enters only through the nodes-to-grid weights (k=4
spherical inverse distance) and the levels: the thermal-wind operator uses the model's pressure levels, and the
vertical correlation length, given in kilometres, is converted to the grid's level spacing (``vertical_lengths``).

Its output (u, v, T, qv on the levels, one surface-pressure field) reaches the model's keys by ``schema.INCREMENTS``:
the surface-pressure increment is the sea-level pressure increment; geopotential follows hydrostatically from the
sea-level pressure, temperature and moisture increments with the background's virtual temperature; near-surface
fields follow the level of highest pressure. That last map is torch (linear, differentiated by autograd).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from ..engines.global_4dvar.balanced_hybrid_b import BalancedSphericalB, StaticBConfig
from ..engines.global_4dvar.gfs17_window_adapter import GRAVITY, R_D
from ..engines.global_4dvar.physics_calibration import (
    build_qv_vertical_taper,
    calibrated_multiscale_b_sigmas,
    upper_temperature_taper,
)
from .grid_obs import LAPSE_RATE, GridTables, surface_pressure
from .schema import INCREMENTS, StateSchema

B_KEYS = ("u", "v", "T", "qv", "p_sfc")
#: Scale height used to turn the vertical correlation length from kilometres into log-pressure [km].
SCALE_HEIGHT_KM = 7.3
#: The global driver's vertical correlation lengths (L_v = 4 and 3 model levels on its 55-level meshes, about 2.2 and
#: 1.6 km in the lower troposphere), in kilometres so that they carry to any level set.
VERTICAL_LENGTH_KM = {"syn": 2.2, "meso": 1.6}


def vertical_lengths(p_pa: np.ndarray, p_floor_pa: float = 10000.0) -> Dict[str, float]:
    """The vertical correlation lengths in units of this grid's levels: kilometres over the mean level spacing (in
    scale heights of log pressure) of the levels at or below ``p_floor_pa`` (100 hPa)."""
    p = np.sort(np.asarray(p_pa, dtype=np.float64))[::-1]
    p = p[p >= p_floor_pa]
    dz_km = SCALE_HEIGHT_KM * float(np.mean(np.abs(np.diff(np.log(p))))) if p.size > 1 else 1.0
    return {k: max(v / dz_km, 0.25) for k, v in VERTICAL_LENGTH_KM.items()}


class LatLonBalancedB:
    """``v -> dx = (u, v, T, qv on levels; p_sfc)`` and its exact transpose, in the solver's ``xform`` interface."""

    def __init__(self, tables: GridTables, T_mean: np.ndarray, qv_mean: np.ndarray, *, syn_nodes: int = 2562,
                 syn_L_km: float = 500.0, meso_nodes: int = 6400, meso_L_km: float = 150.0,
                 upper_T_taper_scale: float = 0.65):
        self.tables = tables
        nz = tables.nz
        p_ref = tables.p_pa
        sig = calibrated_multiscale_b_sigmas()
        lv = vertical_lengths(p_ref)
        self.config = {"syn": {"nodes": syn_nodes, "L_km": syn_L_km, "L_v_levels": lv["syn"], "weight": 0.65, **sig["syn"]},
                       "meso": {"nodes": meso_nodes, "L_km": meso_L_km, "L_v_levels": lv["meso"], "weight": 0.35,
                                **sig["meso"]},
                       "upper_T_taper_scale": upper_T_taper_scale, "vertical_length_km": VERTICAL_LENGTH_KM}
        cfg_syn = StaticBConfig(n_nodes=int(syn_nodes), length_km=float(syn_L_km), L_v=lv["syn"],
                                sigma_psi=sig["syn"]["sigma_psi"], sigma_chi=sig["syn"]["sigma_chi"],
                                sigma_T_u=sig["syn"]["sigma_T_u"], sigma_qv_u=sig["syn"]["sigma_qv_u"],
                                sigma_Ps_u=sig["syn"]["sigma_Ps_u"], geo_balance_strength=0.75, geo_taper_lat_deg=15.0,
                                ps_balance_alpha=0.65)
        cfg_meso = StaticBConfig(n_nodes=int(meso_nodes), length_km=float(meso_L_km), L_v=lv["meso"],
                                 sigma_psi=sig["meso"]["sigma_psi"], sigma_chi=sig["meso"]["sigma_chi"],
                                 sigma_T_u=sig["meso"]["sigma_T_u"], sigma_qv_u=sig["meso"]["sigma_qv_u"],
                                 sigma_Ps_u=sig["meso"]["sigma_Ps_u"], geo_balance_strength=0.55,
                                 geo_taper_lat_deg=15.0, ps_balance_alpha=0.45)
        self.syn = BalancedSphericalB(tables.mesh_xyz, nz, cfg=cfg_syn, p_ref_pa=p_ref)
        self.meso = BalancedSphericalB(tables.mesh_xyz, nz, cfg=cfg_meso, p_ref_pa=p_ref)
        self.w_syn = math.sqrt(0.65)
        self.w_meso = math.sqrt(0.35)
        self.n_syn = int(self.syn.control_size)
        self.total_size = self.n_syn + int(self.meso.control_size)
        self.T_taper = upper_temperature_taper(p_ref, upper_T_taper_scale).astype(np.float64)
        self.qv_taper = build_qv_vertical_taper(p_ref, np.asarray(qv_mean, dtype=np.float64))
        self.config["T_taper"] = self.T_taper.tolist()
        self.config["qv_taper"] = self.qv_taper.tolist()

    def forward(self, v: np.ndarray) -> Dict[str, np.ndarray]:
        v = np.asarray(v, dtype=np.float64)
        a = self.syn.forward(v[: self.n_syn])
        b = self.meso.forward(v[self.n_syn:])
        dx = {k: self.w_syn * a[k] + self.w_meso * b[k] for k in B_KEYS}
        dx["T"] = dx["T"] * self.T_taper[:, None]
        dx["qv"] = dx["qv"] * self.qv_taper[:, None]
        return dx

    def adjoint(self, dx_bar: Mapping[str, np.ndarray]) -> np.ndarray:
        bar = {k: np.asarray(dx_bar[k], dtype=np.float64) for k in B_KEYS}
        bar["T"] = bar["T"] * self.T_taper[:, None]
        bar["qv"] = bar["qv"] * self.qv_taper[:, None]
        return np.concatenate([self.w_syn * self.syn.adjoint(bar), self.w_meso * self.meso.adjoint(bar)])

    # the global solver's xform interface
    def forward_prog_state(self, v: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        dx = self.forward(v)
        return dx, dx

    def adjoint_from_prog_cot(self, grad: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.adjoint(grad)


class IncrementMap:
    """dx of the balanced B (torch, operator layout: levels ground up, cells flattened) -> an increment of every
    controlled key in the model's layout, by ``schema.INCREMENTS``. Linear, with the background's coefficients."""

    def __init__(self, tables: GridTables, schema: StateSchema, xb: Mapping[str, Any],
                 static: Optional[Mapping[str, Any]] = None):
        import torch

        self.tables = tables
        self.schema = schema
        nz, nc = tables.nz, tables.n_cells
        t_key, q_key = schema.key("T"), schema.key("qv")
        dev = xb[t_key].device
        order = torch.as_tensor(tables.order, device=dev)
        self.inverse = torch.as_tensor(np.argsort(tables.order), device=dev)   # operator level -> model level
        T = xb[t_key][0].index_select(0, order).reshape(nz, nc).double()
        q = (xb[q_key][0].index_select(0, order).reshape(nz, nc).double() if q_key
             else torch.zeros_like(T))
        self.c_T = 1.0 + 0.608 * q                      # dTv = c_T dT + c_q dq
        self.c_q = 0.608 * T
        lnp = np.log(tables.p_pa)
        self.dlnp = torch.as_tensor(lnp[:-1] - lnp[1:], device=dev, dtype=torch.float64)[:, None]   # ln(p_k-1 / p_k)
        mslp_key = schema.key("mslp")
        if mslp_key:
            tv0 = T[0] * self.c_T[0]
            self.c_ps = (R_D * tv0 / xb[mslp_key][0].reshape(nc).double())   # dPhi(lowest level) / d mslp
        else:
            self.c_ps = None
        self.rules = {k: r for k, r in INCREMENTS.items() if k in schema.dynamic_keys}
        # "lowest": the increment at the ground, interpolated linearly in log pressure between the two model levels
        # either side of the background's surface pressure (as the surface operator reads it: where the geopotential
        # profile meets the orography); the lowest level where the ground is below it, and without those fields.
        self.k_lo = torch.zeros((1, nc), dtype=torch.int64, device=dev)
        self.k_hi = torch.zeros((1, nc), dtype=torch.int64, device=dev)
        self.w_hi = torch.zeros((1, nc), dtype=torch.float64, device=dev)
        z_key, t2_key = schema.key("z_sfc"), schema.key("t2m")
        zg_key = schema.key("z")
        if static is not None and z_key in (static or {}) and ((mslp_key and t2_key) or zg_key in schema.level_keys):
            zs = torch.as_tensor(static[z_key], device=dev, dtype=torch.float64).reshape(nc) / GRAVITY
            if zg_key in schema.level_keys:
                h = xb[zg_key][0].index_select(0, order).reshape(nz, nc).double() / GRAVITY
                ps = surface_pressure(h, T, q, tables.p_pa, zs)
            else:
                t2 = xb[t2_key][0].reshape(nc).double()
                ps = (xb[mslp_key][0].reshape(nc).double()
                      * torch.exp(-GRAVITY * zs / (R_D * (t2 + 0.5 * LAPSE_RATE * zs))))
            p_lev = torch.as_tensor(tables.p_pa, device=dev, dtype=torch.float64)
            above = p_lev[:, None] <= ps[None]
            k = torch.where(above.any(0), above.to(torch.float32).argmax(0), nz - 1)
            under = k > 0
            k_lo = torch.where(under, k - 1, k)
            lnp = torch.log(p_lev)
            span = torch.where(under, lnp[k_lo] - lnp[k], torch.ones_like(ps))
            w = torch.where(under, (lnp[k_lo] - torch.log(ps)) / span, torch.zeros_like(ps)).clamp(0.0, 1.0)
            self.k_lo, self.k_hi, self.w_hi = k_lo.reshape(1, nc), k.reshape(1, nc), w.reshape(1, nc)
        self.columns_above_lowest_level = int((self.k_hi > 0).sum())

    def hydrostatic(self, dx: Mapping[str, Any]):
        import torch

        dtv = self.c_T * dx["T"].double() + self.c_q * dx["qv"].double()
        layer = R_D * 0.5 * (dtv[:-1] + dtv[1:]) * self.dlnp                 # (nz-1, nc)
        base = (self.c_ps * dx["p_sfc"].double())[None] if self.c_ps is not None else torch.zeros_like(dtv[:1])
        return torch.cat([base, base + torch.cumsum(layer, dim=0)], dim=0)     # (nz, nc), ground up

    def __call__(self, dx: Mapping[str, Any]) -> Dict[str, Any]:
        ny, nx, nz = self.tables.ny, self.tables.nx, self.tables.nz
        out: Dict[str, Any] = {}
        phi = None
        for key, rule in self.rules.items():
            if rule.startswith("level:"):
                f = dx[rule.split(":", 1)[1]]
                out[key] = f.index_select(0, self.inverse).reshape(1, nz, ny, nx)
            elif rule.startswith("lowest:"):
                f = dx[rule.split(":", 1)[1]]
                w = self.w_hi.to(f.dtype)
                out[key] = ((1.0 - w) * f.gather(0, self.k_lo) + w * f.gather(0, self.k_hi)).reshape(1, ny, nx)
            elif rule == "mslp":
                out[key] = dx["p_sfc"].reshape(1, ny, nx)
            elif rule == "hydrostatic":
                if phi is None:
                    phi = self.hydrostatic(dx)
                out[key] = phi.index_select(0, self.inverse).reshape(1, nz, ny, nx)
            else:
                raise ValueError(f"unknown increment rule {rule!r} for {key!r}")
        return out

    def describe(self) -> Dict[str, Any]:
        return {**self.rules, "lowest": "the increment at the background's surface pressure, linear in log pressure "
                                         "between the levels either side", "columns_with_ground_above_the_lowest_level":
                self.columns_above_lowest_level}
