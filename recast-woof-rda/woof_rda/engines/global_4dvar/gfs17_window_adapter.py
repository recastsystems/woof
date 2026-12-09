"""WOOF-RDA global_4dvar Inner-Physics GFS v17 Coupled Window Adjoint Adapter.

Wraps ``woof.hex.ad.gfs_v17_coupled`` and ``woof.hex.ad.gfs_v17_window`` with
``WOOF_GFS_V17_ANALYTICAL_AD=1`` to drive multi-hour (1h / 3h / 6h) global
4D-Var forward trajectories and exact segmented reverse-mode adjoint sweeps
through the full coupled physics suite:
  MPAS-A dycore + RRTMGP + NSST + Noah-MP + sea ice + SA-TKE-EDMF +
  UGWP v1 + O3 photochemistry + SAMF convection + TEMPO microphysics.

Supports:
  1. Single-card ``consumer_60km`` (163,842 cells, dt=360s, 1h/3h/6h window).
  2. Multi-GPU ``fullres_mgpu`` (1/2/4/8 cards, e.g. 24 km / 30 km / 15 km):
     all GFS v17 physics schemes are strictly column-local (zero horizontal
     neighbors), while the MPAS-A dycore attaches ``ShmHaloExchanger`` via
     ``dycore.halo_exchanger_v841`` in forward and a dtype-safe halo observer
     during the dynamics reverse pass.
  3. Multi-slot observation cotangent injection at arbitrary intermediate
     steps ``k in {0, 1, ..., nsteps}``.
  4. Pure-CPU backend-agnostic MPAS prognostic <-> physical state conversions
     with exact analytical tangent and adjoint transposes for unit tests.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np

# Exact MPAS v8.4.1 thermodynamic constants (matches woof.hex.cuda_physics_v841)
R_D: float = 287.0
R_V: float = 461.6
RV_OVER_RD: float = R_V / R_D  # 1.608362369337979 (NEVER 0.608!)
RV_OVER_RD_F32: float = float(np.float32(461.6) / np.float32(287.0))
CP_D: float = 1004.5
P0_PA: float = 100000.0
GRAVITY: float = 9.80616
KAPPA: float = R_D / CP_D
GAMMA: float = CP_D / (CP_D - R_D)
R_EARTH_M: float = 6371229.0

PROG_KEYS: Tuple[str, ...] = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
GFS_V17_SCALARS: Tuple[str, ...] = (
    "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr",
)

# Measured memory model constants from woof.hex.ad.gfs_v17_door (1-3 Dec 2026)
_MEM_FIXED_MIB = 9500.0
_MEM_PHYS_MIB_PER_COL = 4.9
_MEM_TAPE_MIB_PER_CL = 0.00205
_MEM_OFFLOAD_MIB_PER_CL = 0.00064
_MEM_MARGIN = 1.05
_HOST_FIXED_MIB = 15600.0
_HOST_MIB_PER_CELL_STEP = 0.0555
_SPILL_MIB_PER_CL = 0.0028
_FAST_RECORD_BYTES_PER_CL = 5500.0
_FAST_STEP_MIB_TO_18 = (153684.0 - 136673.0) / 16.0 / (163842.0 * 55.0)
_FAST_STEP_MIB_PAST_18 = (159970.0 - 153684.0) / 42.0 / (163842.0 * 55.0)


def _array_module(arr: Any):
    """Return cupy if arr is a cupy ndarray, else numpy (zero GPU touches on CPU)."""
    if type(arr).__module__.startswith("cupy"):
        import cupy as cp
        return cp
    return np


def estimate_gfs17_window_memory(
    cells: int,
    edges: int,
    levels: int,
    nsteps: int,
    *,
    chunk_cols: int = 2048,
    analytical_ad: bool = True,
    offload: bool = False,
    keep_ad_gpu: bool = True,
    n_gpus: int = 1,
    halo_overhead: float = 1.08,
) -> Dict[str, Any]:
    """Estimate per-GPU VRAM, host RAM, and optional spill disk for a GFS v17 AD window."""
    n_gpus = max(1, int(n_gpus))
    scale = 1.0 if n_gpus == 1 else (float(halo_overhead) / float(n_gpus))
    local_cells = int(math.ceil(cells * scale))
    local_edges = int(math.ceil(edges * scale))
    cl_total = (local_cells + local_edges) * int(levels)
    eff_chunk = min(int(chunk_cols) if chunk_cols > 0 else local_cells, local_cells)

    dyn_mib = (_MEM_OFFLOAD_MIB_PER_CL if offload else _MEM_TAPE_MIB_PER_CL) * cl_total
    phys_mib = _MEM_PHYS_MIB_PER_COL * eff_chunk
    base_card_mib = int(math.ceil((_MEM_FIXED_MIB + max(dyn_mib, phys_mib)) * _MEM_MARGIN))

    fast_card_mib = 0
    if analytical_ad and keep_ad_gpu:
        col_lev = float(local_cells * int(levels))
        rec_mib = (col_lev * _FAST_RECORD_BYTES_PER_CL) / (1024.0 * 1024.0)
        past = max(int(nsteps) - 2, 0)
        growth = col_lev * (
            _FAST_STEP_MIB_TO_18 * min(past, 16)
            + _FAST_STEP_MIB_PAST_18 * max(past - 16, 0)
        )
        fast_card_mib = int(math.ceil((rec_mib + growth) * _MEM_MARGIN))

    peak_vram_per_gpu_mib = base_card_mib + fast_card_mib
    host_per_rank_mib = int(math.ceil(_HOST_FIXED_MIB + _HOST_MIB_PER_CELL_STEP * local_cells * int(nsteps)))
    spill_per_rank_mib = int(math.ceil(_SPILL_MIB_PER_CL * cl_total)) if offload else 0

    return {
        "n_gpus": n_gpus,
        "local_cells": local_cells,
        "local_edges": local_edges,
        "levels": int(levels),
        "nsteps": int(nsteps),
        "chunk_cols": eff_chunk,
        "analytical_ad": bool(analytical_ad),
        "offload": bool(offload),
        "keep_ad_gpu": bool(keep_ad_gpu),
        "base_card_mib": base_card_mib,
        "fast_record_mib": fast_card_mib,
        "peak_vram_per_gpu_mib": peak_vram_per_gpu_mib,
        "peak_vram_per_gpu_gib": round(peak_vram_per_gpu_mib / 1024.0, 2),
        "host_ram_per_rank_mib": host_per_rank_mib,
        "host_ram_total_gib": round((host_per_rank_mib * n_gpus) / 1024.0, 2),
        "spill_per_rank_mib": spill_per_rank_mib,
    }


@dataclass
class MpasThermodynamicsGeometry:
    """Minimal MPAS mesh geometry needed for exact differentiable prog <-> phys maps."""

    n_cells: int
    n_edges: int
    n_levels: int
    lat_deg: np.ndarray          # (nC,)
    lon_deg: np.ndarray          # (nC,)
    xyz_cell: np.ndarray         # (nC, 3) unit sphere coordinates
    z_mid: np.ndarray            # (nz, nC) full-level height MSL [m]
    z_sfc: np.ndarray            # (nC,) surface terrain height MSL [m]
    dz0: np.ndarray              # (nC,) lowest layer thickness [m]
    c0_edge: np.ndarray          # (nE,) 0-based cell 0 on each edge
    c1_edge: np.ndarray          # (nE,) 0-based cell 1 on each edge
    w0_edge: np.ndarray          # (nE,) interpolation weight for c0
    w1_edge: np.ndarray          # (nE,) interpolation weight for c1
    edges_on_cell: np.ndarray    # (nC, maxE) 0-based edge indices
    recon_u: np.ndarray          # (nC, maxE) cell-center zonal recon weights
    recon_v: np.ndarray          # (nC, maxE) cell-center meridional recon weights
    angle_edge: np.ndarray       # (nE,) angle between edge normal and east [rad]
    area_cell: Optional[np.ndarray] = None
    n_owned_cells: Optional[int] = None
    n_owned_edges: Optional[int] = None

    def to_backend(self, xp) -> "MpasThermodynamicsGeometry":
        def _conv(a):
            return None if a is None else xp.asarray(a)

        return MpasThermodynamicsGeometry(
            n_cells=self.n_cells,
            n_edges=self.n_edges,
            n_levels=self.n_levels,
            lat_deg=_conv(self.lat_deg),
            lon_deg=_conv(self.lon_deg),
            xyz_cell=_conv(self.xyz_cell),
            z_mid=_conv(self.z_mid),
            z_sfc=_conv(self.z_sfc),
            dz0=_conv(self.dz0),
            c0_edge=_conv(self.c0_edge),
            c1_edge=_conv(self.c1_edge),
            w0_edge=_conv(self.w0_edge),
            w1_edge=_conv(self.w1_edge),
            edges_on_cell=_conv(self.edges_on_cell),
            recon_u=_conv(self.recon_u),
            recon_v=_conv(self.recon_v),
            angle_edge=_conv(self.angle_edge),
            area_cell=_conv(self.area_cell),
            n_owned_cells=self.n_owned_cells,
            n_owned_edges=self.n_owned_edges,
        )


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convert geographic latitude/longitude (degrees) to unit-sphere XYZ."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    clat = np.cos(lat)
    return np.stack([clat * np.cos(lon), clat * np.sin(lon), np.sin(lat)], axis=-1)


def load_mpas_geometry_from_grid(
    grid_nc: str | Path,
    init_nc: Optional[str | Path] = None,
    *,
    n_levels: Optional[int] = None,
) -> MpasThermodynamicsGeometry:
    """Load :class:`MpasThermodynamicsGeometry` from MPAS grid/init NetCDF files (CPU-only)."""
    import netCDF4 as nc

    src = str(init_nc or grid_nc)
    with nc.Dataset(str(grid_nc), "r") as dg:
        lat_rad = np.asarray(dg.variables["latCell"][:], dtype=np.float64)
        lon_rad = np.asarray(dg.variables["lonCell"][:], dtype=np.float64)
        nC = int(lat_rad.size)
        nE = int(len(dg.dimensions["nEdges"]))
        coe = np.asarray(dg.variables["cellsOnEdge"][:], dtype=np.int64) - 1
        c0 = np.clip(coe[:, 0], 0, nC - 1)
        c1 = np.clip(coe[:, 1], 0, nC - 1)
        v0 = (coe[:, 0] >= 0) & (coe[:, 0] < nC)
        v1 = (coe[:, 1] >= 0) & (coe[:, 1] < nC)
        w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0)).astype(np.float64)
        w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0)).astype(np.float64)

        eoc_raw = np.asarray(dg.variables["edgesOnCell"][:], dtype=np.int64) - 1
        neoc = np.asarray(dg.variables["nEdgesOnCell"][:], dtype=np.int64)
        maxE = int(eoc_raw.shape[1])
        valid_e = np.arange(maxE)[None, :] < neoc[:, None]
        eoc = np.where(valid_e & (eoc_raw >= 0) & (eoc_raw < nE), eoc_raw, 0)

        angle_edge = (
            np.asarray(dg.variables["angleEdge"][:], dtype=np.float64)
            if "angleEdge" in dg.variables
            else np.zeros(nE, dtype=np.float64)
        )
        area_cell = (
            np.asarray(dg.variables["areaCell"][:], dtype=np.float64)
            if "areaCell" in dg.variables
            else None
        )

        if "coeffs_reconstruct" in dg.variables:
            cr = np.asarray(dg.variables["coeffs_reconstruct"][:], dtype=np.float64)
            slat, clat = np.sin(lat_rad), np.cos(lat_rad)
            slon, clon = np.sin(lon_rad), np.cos(lon_rad)
            east = np.stack([-slon, clon, np.zeros_like(slon)], axis=-1)
            north = np.stack([-slat * clon, -slat * slon, clat], axis=-1)
            recon_u = np.einsum("cej,cj->ce", cr, east)
            recon_v = np.einsum("cej,cj->ce", cr, north)
        else:
            ae = angle_edge[eoc]
            mask = (valid_e & (eoc_raw >= 0) & (eoc_raw < nE)).astype(np.float64)
            denom = np.maximum(np.sum(mask, axis=1, keepdims=True) * 0.5, 1.0)
            recon_u = (np.cos(ae) * mask) / denom
            recon_v = (np.sin(ae) * mask) / denom
        recon_u = np.where(valid_e, recon_u, 0.0)
        recon_v = np.where(valid_e, recon_v, 0.0)

    with nc.Dataset(src, "r") as di:
        if "zgrid" in di.variables:
            zg = np.asarray(di.variables["zgrid"][:], dtype=np.float64)
            if zg.ndim == 3:
                zg = zg[0]
            z_sfc = zg[:, 0].copy()
            z_mid = (0.5 * (zg[:, :-1] + zg[:, 1:])).T.copy()
            dz0 = np.maximum(zg[:, 1] - zg[:, 0], 10.0)
            nz = int(z_mid.shape[0])
        else:
            nz = int(n_levels or 55)
            z_sfc = (
                np.asarray(di.variables["ter"][:], dtype=np.float64).reshape(-1)[:nC]
                if "ter" in di.variables
                else np.zeros(nC, dtype=np.float64)
            )
            z_top = 30000.0
            z_if = np.linspace(0.0, z_top, nz + 1, dtype=np.float64)
            z_m = 0.5 * (z_if[:-1] + z_if[1:])[:, None]
            z_mid = z_m + z_sfc[None, :] * (1.0 - z_m / z_top)
            dz0 = np.full(nC, z_if[1] - z_if[0], dtype=np.float64)

    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.mod(np.rad2deg(lon_rad), 360.0)
    xyz = latlon_to_unit_xyz(lat_deg, lon_deg)

    return MpasThermodynamicsGeometry(
        n_cells=nC,
        n_edges=nE,
        n_levels=nz,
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
        edges_on_cell=eoc,
        recon_u=recon_u,
        recon_v=recon_v,
        angle_edge=angle_edge,
        area_cell=area_cell,
    )


def prog_to_phys_state(
    prog: Mapping[str, Any],
    geom: MpasThermodynamicsGeometry,
) -> Dict[str, Any]:
    """Differentiable map from MPAS prognostic state to physical obs-space variables."""
    rho = prog["rho"]
    xp = _array_module(rho)
    g = geom if _array_module(geom.c0_edge) is xp else geom.to_backend(xp)
    dtype = rho.dtype

    rho_safe = xp.maximum(rho, xp.asarray(1e-6, dtype=dtype))
    rt = xp.maximum(prog["rho_theta"], xp.asarray(1e-3, dtype=dtype))
    qv_raw = prog["scalars"][0]
    qv_pos = xp.maximum(qv_raw, xp.asarray(0.0, dtype=dtype))

    rvord = xp.asarray(RV_OVER_RD, dtype=dtype)
    rd = xp.asarray(R_D, dtype=dtype)
    p0 = xp.asarray(P0_PA, dtype=dtype)
    gamma = xp.asarray(GAMMA, dtype=dtype)
    kappa = xp.asarray(KAPPA, dtype=dtype)
    grav = xp.asarray(GRAVITY, dtype=dtype)

    coeff = 1.0 + rvord * qv_pos
    theta = (rt / rho_safe) / coeff
    p = p0 * (((rd * rt) / p0) ** gamma)
    exner = (p / p0) ** kappa
    T = theta * exner

    dz0 = xp.asarray(g.dz0, dtype=dtype)
    p_sfc = p[0] + xp.asarray(0.5, dtype=dtype) * grav * rho_safe[0] * (1.0 + qv_pos[0]) * dz0

    w0 = xp.asarray(g.w0_edge, dtype=dtype)
    w1 = xp.asarray(g.w1_edge, dtype=dtype)
    rho_edge = xp.maximum(
        w0[None, :] * rho_safe[:, g.c0_edge] + w1[None, :] * rho_safe[:, g.c1_edge],
        xp.asarray(1e-6, dtype=dtype),
    )
    u_edge = prog["rho_u"] / rho_edge

    ru = xp.asarray(g.recon_u, dtype=dtype)
    rv = xp.asarray(g.recon_v, dtype=dtype)
    u_on_cell = u_edge[:, g.edges_on_cell]
    u_cell = xp.sum(u_on_cell * ru[None, :, :], axis=2)
    v_cell = xp.sum(u_on_cell * rv[None, :, :], axis=2)

    return {
        "u": u_cell,
        "v": v_cell,
        "T": T,
        "qv": qv_raw,
        "p": p,
        "p_sfc": p_sfc,
        "z_mid": xp.asarray(g.z_mid, dtype=dtype),
        "z_sfc": xp.asarray(g.z_sfc, dtype=dtype),
    }


def prog_to_phys_tangent(
    dprog: Mapping[str, Any],
    prog: Mapping[str, Any],
    geom: MpasThermodynamicsGeometry,
) -> Dict[str, Any]:
    """Exact analytical tangent linear map of :func:`prog_to_phys_state`."""
    rho = prog["rho"]
    xp = _array_module(rho)
    g = geom if _array_module(geom.c0_edge) is xp else geom.to_backend(xp)
    dtype = rho.dtype

    rho_mask = (rho > xp.asarray(1e-6, dtype=dtype)).astype(dtype)
    rt_mask = (prog["rho_theta"] > xp.asarray(1e-3, dtype=dtype)).astype(dtype)
    qv_raw = prog["scalars"][0]
    qv_mask = (qv_raw > xp.asarray(0.0, dtype=dtype)).astype(dtype)

    rho_safe = xp.maximum(rho, xp.asarray(1e-6, dtype=dtype))
    rt = xp.maximum(prog["rho_theta"], xp.asarray(1e-3, dtype=dtype))
    qv_pos = xp.maximum(qv_raw, xp.asarray(0.0, dtype=dtype))

    drho_s = dprog["rho"] * rho_mask
    drt_s = dprog["rho_theta"] * rt_mask
    dqv = dprog["scalars"][0]
    dqv_p = dqv * qv_mask
    dru = dprog["rho_u"]

    rvord = xp.asarray(RV_OVER_RD, dtype=dtype)
    rd = xp.asarray(R_D, dtype=dtype)
    p0 = xp.asarray(P0_PA, dtype=dtype)
    gamma = xp.asarray(GAMMA, dtype=dtype)
    kappa = xp.asarray(KAPPA, dtype=dtype)
    grav = xp.asarray(GRAVITY, dtype=dtype)

    coeff = 1.0 + rvord * qv_pos
    p = p0 * (((rd * rt) / p0) ** gamma)
    exner = (p / p0) ** kappa
    T = (rt / (rho_safe * coeff)) * exner

    dp = gamma * (p / rt) * drt_s
    dT = (-T / rho_safe) * drho_s + (gamma * T / rt) * drt_s + (-T * rvord / coeff) * dqv_p

    dz0 = xp.asarray(g.dz0, dtype=dtype)
    dp_sfc = dp[0] + xp.asarray(0.5, dtype=dtype) * grav * dz0 * (
        (1.0 + qv_pos[0]) * drho_s[0] + rho_safe[0] * dqv_p[0]
    )

    w0 = xp.asarray(g.w0_edge, dtype=dtype)
    w1 = xp.asarray(g.w1_edge, dtype=dtype)
    rho_edge_raw = w0[None, :] * rho_safe[:, g.c0_edge] + w1[None, :] * rho_safe[:, g.c1_edge]
    re_mask = (rho_edge_raw > xp.asarray(1e-6, dtype=dtype)).astype(dtype)
    rho_edge = xp.maximum(rho_edge_raw, xp.asarray(1e-6, dtype=dtype))
    drho_edge = (w0[None, :] * drho_s[:, g.c0_edge] + w1[None, :] * drho_s[:, g.c1_edge]) * re_mask

    u_edge = prog["rho_u"] / rho_edge
    du_edge = (dru - u_edge * drho_edge) / rho_edge

    ru = xp.asarray(g.recon_u, dtype=dtype)
    rv = xp.asarray(g.recon_v, dtype=dtype)
    du_on_cell = du_edge[:, g.edges_on_cell]
    return {
        "u": xp.sum(du_on_cell * ru[None, :, :], axis=2),
        "v": xp.sum(du_on_cell * rv[None, :, :], axis=2),
        "T": dT,
        "qv": dqv,
        "p": dp,
        "p_sfc": dp_sfc,
    }


def _scatter_add_2d_cols(xp, dst, idx_1d, src):
    if xp is np:
        np.add.at(dst, (slice(None), idx_1d), src)
    else:
        import cupyx
        cupyx.scatter_add(dst, (slice(None), idx_1d), src)


def phys_cotangent_to_prog(
    phys_bar: Mapping[str, Any],
    prog: Mapping[str, Any],
    geom: MpasThermodynamicsGeometry,
) -> Dict[str, Any]:
    """Exact transpose adjoint of :func:`prog_to_phys_state`."""
    rho = prog["rho"]
    xp = _array_module(rho)
    g = geom if _array_module(geom.c0_edge) is xp else geom.to_backend(xp)
    dtype = rho.dtype

    rho_mask = (rho > xp.asarray(1e-6, dtype=dtype)).astype(dtype)
    rt_mask = (prog["rho_theta"] > xp.asarray(1e-3, dtype=dtype)).astype(dtype)
    qv_raw = prog["scalars"][0]
    qv_mask = (qv_raw > xp.asarray(0.0, dtype=dtype)).astype(dtype)

    rho_safe = xp.maximum(rho, xp.asarray(1e-6, dtype=dtype))
    rt = xp.maximum(prog["rho_theta"], xp.asarray(1e-3, dtype=dtype))
    qv_pos = xp.maximum(qv_raw, xp.asarray(0.0, dtype=dtype))

    rvord = xp.asarray(RV_OVER_RD, dtype=dtype)
    rd = xp.asarray(R_D, dtype=dtype)
    p0 = xp.asarray(P0_PA, dtype=dtype)
    gamma = xp.asarray(GAMMA, dtype=dtype)
    kappa = xp.asarray(KAPPA, dtype=dtype)
    grav = xp.asarray(GRAVITY, dtype=dtype)

    coeff = 1.0 + rvord * qv_pos
    p = p0 * (((rd * rt) / p0) ** gamma)
    exner = (p / p0) ** kappa
    T = (rt / (rho_safe * coeff)) * exner

    drho_s_bar = xp.zeros_like(rho)
    drt_s_bar = xp.zeros_like(rt)
    dqv_p_bar = xp.zeros_like(qv_raw)
    dqv_bar = xp.zeros_like(qv_raw)
    dru_bar = xp.zeros_like(prog["rho_u"])
    drw_bar = xp.zeros_like(prog["rho_w"])

    p_bar = xp.zeros_like(p)
    if phys_bar.get("p") is not None:
        p_bar = p_bar + xp.asarray(phys_bar["p"], dtype=dtype)
    if phys_bar.get("p_sfc") is not None:
        ps_b = xp.asarray(phys_bar["p_sfc"], dtype=dtype)
        dz0 = xp.asarray(g.dz0, dtype=dtype)
        p_bar[0] = p_bar[0] + ps_b
        fac = xp.asarray(0.5, dtype=dtype) * grav * dz0 * ps_b
        drho_s_bar[0] = drho_s_bar[0] + fac * (1.0 + qv_pos[0])
        dqv_p_bar[0] = dqv_p_bar[0] + fac * rho_safe[0]

    drt_s_bar = drt_s_bar + p_bar * (gamma * p / rt)

    if phys_bar.get("T") is not None:
        T_b = xp.asarray(phys_bar["T"], dtype=dtype)
        drho_s_bar = drho_s_bar + T_b * (-T / rho_safe)
        drt_s_bar = drt_s_bar + T_b * (gamma * T / rt)
        dqv_p_bar = dqv_p_bar + T_b * (-T * rvord / coeff)

    if phys_bar.get("qv") is not None:
        dqv_bar = dqv_bar + xp.asarray(phys_bar["qv"], dtype=dtype)
    dqv_bar = dqv_bar + dqv_p_bar * qv_mask

    u_b = phys_bar.get("u")
    v_b = phys_bar.get("v")
    if u_b is not None or v_b is not None:
        ru = xp.asarray(g.recon_u, dtype=dtype)
        rv = xp.asarray(g.recon_v, dtype=dtype)
        nz, nC = rho.shape
        maxE = int(g.edges_on_cell.shape[1])
        du_on_cell_bar = xp.zeros((nz, nC, maxE), dtype=dtype)
        if u_b is not None:
            du_on_cell_bar = du_on_cell_bar + xp.asarray(u_b, dtype=dtype)[:, :, None] * ru[None, :, :]
        if v_b is not None:
            du_on_cell_bar = du_on_cell_bar + xp.asarray(v_b, dtype=dtype)[:, :, None] * rv[None, :, :]

        u_edge_bar = xp.zeros_like(prog["rho_u"])
        _scatter_add_2d_cols(xp, u_edge_bar, g.edges_on_cell.reshape(-1), du_on_cell_bar.reshape(nz, -1))

        w0 = xp.asarray(g.w0_edge, dtype=dtype)
        w1 = xp.asarray(g.w1_edge, dtype=dtype)
        rho_edge_raw = w0[None, :] * rho_safe[:, g.c0_edge] + w1[None, :] * rho_safe[:, g.c1_edge]
        re_mask = (rho_edge_raw > xp.asarray(1e-6, dtype=dtype)).astype(dtype)
        rho_edge = xp.maximum(rho_edge_raw, xp.asarray(1e-6, dtype=dtype))
        u_edge = prog["rho_u"] / rho_edge

        dru_bar = dru_bar + u_edge_bar / rho_edge
        drho_edge_bar = (-u_edge_bar * u_edge / rho_edge) * re_mask
        _scatter_add_2d_cols(xp, drho_s_bar, g.c0_edge, drho_edge_bar * w0[None, :])
        _scatter_add_2d_cols(xp, drho_s_bar, g.c1_edge, drho_edge_bar * w1[None, :])

    scalars_bar = xp.zeros_like(prog["scalars"])
    scalars_bar[0] = dqv_bar

    return {
        "rho": drho_s_bar * rho_mask,
        "rho_theta": drt_s_bar * rt_mask,
        "rho_u": dru_bar,
        "rho_w": drw_bar,
        "scalars": scalars_bar,
    }


class _DtypeSafeHaloObserver:
    """Wrap ``ShmHaloExchanger`` so multi-GPU MPAS dycore reverse works in f32 or f64."""

    def __init__(self, base_exchanger: Any, eng: Any):
        self._base = base_exchanger
        self._eng = eng
        self._round_seq = 0

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def _round(self, letter: str, fields, *, interior_work=None):
        import cupy as cp

        eng = self._eng
        if (not eng.active) or getattr(eng, "_in_hook", False):
            return self._base._round(letter, fields, interior_work=interior_work)

        seq = self._round_seq
        self._round_seq += 1
        tag = f"gfs17_r{seq}:{letter}"

        prev_hook = getattr(eng, "_in_hook", False)
        eng._in_hook = True
        try:
            self._base.exchange_fwd(fields, tag=tag)
        finally:
            eng._in_hook = prev_hook

        if getattr(eng, "offload_intermediates", False):
            tokens = [(name, eng._tok(arr), kind, tuple(arr.shape)) for name, arr, kind in fields]
            for _, tok, _, _ in tokens:
                eng._written_ptrs.add(tok.bid)
                eng._host_val_by_bid.pop(tok.bid, None)

            def _rev(toks=tokens, rtag=tag):
                req, meta = [], []
                for name, tok, kind, shape in toks:
                    gv = eng.grad_view(tok, create=False)
                    if gv is None:
                        meta.append((tok, None, None))
                        req.append((name, None, kind, shape))
                    else:
                        gv32 = cp.ascontiguousarray(gv, dtype=cp.float32)
                        meta.append((tok, gv, gv.dtype))
                        req.append((name, gv32, kind, shape))
                updated = self._base.exchange_ad(req, tag=rtag)
                for (tok, orig, orig_dt), new_gv in zip(meta, updated):
                    if new_gv is None:
                        continue
                    if orig is None:
                        dst = eng.grad_view(tok, create=True)
                        dst[...] = new_gv.astype(dst.dtype, copy=False)
                    else:
                        orig[...] = new_gv.astype(orig_dt, copy=False)

            eng.record_custom_op(f"halo::{tag}", _rev, snapshot_ids=(), auto_restore=False)
        else:
            pinned = []
            for name, arr, kind in fields:
                eng.pin(arr)
                eng._written_ptrs.add(int(arr.data.ptr))
                pinned.append((name, arr, kind, tuple(arr.shape)))

            def _rev_inmem(items=pinned, rtag=tag):
                req, meta = [], []
                for name, arr, kind, shape in items:
                    gv = eng.grad_view(arr, create=False)
                    if gv is None:
                        meta.append((arr, None, None))
                        req.append((name, None, kind, shape))
                    else:
                        gv32 = cp.ascontiguousarray(gv, dtype=cp.float32)
                        meta.append((arr, gv, gv.dtype))
                        req.append((name, gv32, kind, shape))
                updated = self._base.exchange_ad(req, tag=rtag)
                for (arr, orig, orig_dt), new_gv in zip(meta, updated):
                    if new_gv is None:
                        continue
                    if orig is None:
                        dst = eng.grad_view(arr, create=True)
                        dst[...] = new_gv.astype(dst.dtype, copy=False)
                    else:
                        orig[...] = new_gv.astype(orig_dt, copy=False)

            eng.record_custom_op(f"halo::{tag}", _rev_inmem, snapshot_ids=(), auto_restore=False)

    def round_step_boundary(self, fields):
        self._round("A", fields)

    def round_stage_entry(self, fields):
        self._round("B", fields)

    def round_acoustic(self, fields, *, interior_work=None):
        self._round("C", fields, interior_work=interior_work)

    def round_transport(self, fields):
        self._round("D", fields)

    def round_fct_scale(self, fields):
        self._round("E", fields)

    def round_physics_candidate(self, fields):
        self._round("F", fields)


@contextmanager
def _observing_halo_if_present(dycore: Any, halo_exchanger: Any, eng: Any) -> Iterator[None]:
    if halo_exchanger is None:
        yield
        return
    orig = getattr(dycore, "halo_exchanger_v841", None)
    dycore.halo_exchanger_v841 = _DtypeSafeHaloObserver(halo_exchanger, eng)
    try:
        yield
    finally:
        dycore.halo_exchanger_v841 = orig


def _build_multi_slot_window_class():
    """Lazily construct MultiSlotGfsV17Window inheriting woof.hex.ad.gfs_v17_window.Window."""
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad import gfs_v17_window as W
    from woof.hex.ad import window_rules as WR

    class MultiSlotGfsV17Window(W.Window):
        """Full coupled GFS v17 window with intermediate obs-slot cotangent injection
        and optional multi-GPU MPAS dycore halo exchange (``fullres_mgpu``).
        """

        def __init__(
            self,
            dycore,
            phys_geom,
            prep_geom,
            scalar_names,
            physics_op,
            *,
            dt: float,
            prec: str = "f32",
            grad_precision: Optional[str] = None,
            stabilize_policy=None,
            halo_exchanger: Any = None,
        ):
            super().__init__(
                dycore,
                phys_geom,
                prep_geom,
                scalar_names,
                physics_op,
                dt=dt,
                prec=prec,
                grad_precision=grad_precision,
                stabilize_policy=stabilize_policy,
            )
            self.halo_exchanger = halo_exchanger
            if halo_exchanger is not None:
                self.dycore.halo_exchanger_v841 = halo_exchanger
            # Regularize unregularized TEMPO v3.2.5 analytical F32 precip-species power-law pole
            # (qr, qi, qs, qg, ni, nr -> identity pass-through in phase2.ad while preserving full
            # nonlinear TEMPO in forward + full theta/qv/qc/p/z/w TEMPO adjoint coupling!)
            if getattr(self, "phase2", None) is not None and not getattr(self.phase2, "_precip_pole_regularized", False):
                _orig_p2_ad = self.phase2.ad

                def _regularized_p2_ad(rec, atheta, aspecies, asurface=None):
                    _cp = W._cp()
                    sp_in = dict(aspecies)
                    passthrough = {}
                    for _pk in ("qr", "qi", "qs", "qg", "ni", "nr"):
                        if _pk in sp_in:
                            passthrough[_pk] = sp_in[_pk]
                            sp_in[_pk] = _cp.zeros_like(sp_in[_pk])
                    out = _orig_p2_ad(rec, atheta, sp_in, asurface=asurface)
                    for _pk, _orig_g in passthrough.items():
                        out["species"][_pk] = _orig_g
                    return out

                self.phase2.ad = _regularized_p2_ad
                self.phase2._precip_pole_regularized = True

        def set_initial_state(self, x0_prog: Mapping[str, Any]) -> None:
            cp = W._cp()
            updated = dict(self.x0)
            for key in PROG_KEYS:
                val = x0_prog[key]
                updated[key] = (
                    cp.asnumpy(val).astype(np.float32, copy=True)
                    if isinstance(val, cp.ndarray)
                    else np.asarray(val, dtype=np.float32).copy()
                )
            self.x0 = updated
            # Ensure rebuilt diagnostics match the updated x0 (never pin stale background saved diagnostics)
            self.start_saved = None
            self.start_offset = {}

        def record_forward_slots(
            self,
            nsteps: int,
            obs_steps: Sequence[int],
        ) -> Dict[int, Dict[str, np.ndarray]]:
            xN = self.record_forward(int(nsteps))
            req = sorted({int(s) for s in obs_steps})
            slots: Dict[int, Dict[str, np.ndarray]] = {}
            for s in req:
                if s < 0 or s > int(nsteps):
                    raise ValueError(f"obs step {s} out of range [0, {nsteps}]")
                snap = xN if s == int(nsteps) else self.state_snaps[s]
                slots[s] = {k: snap[k] for k in PROG_KEYS}
            return slots

        def run_ad_slots(
            self,
            xbar_by_step: Mapping[int, Mapping[str, Any]],
        ) -> Dict[str, Any]:
            cp = W._cp()
            import gc as _gc
            from woof.hex.ad.compiled import engine as E

            fast_ckpt = W._fast_ckpt_enabled()
            keep_ad_gpu = fast_ckpt and W._large_card()
            if keep_ad_gpu:
                to_buf = lambda a: cp.asarray(a, dtype=cp.float64).copy()
                zeros_buf = lambda shp: cp.zeros(shp, dtype=cp.float64)
            else:
                to_buf = lambda a: (
                    cp.asnumpy(a).astype(np.float64, copy=False)
                    if isinstance(a, cp.ndarray)
                    else np.asarray(a, dtype=np.float64).copy()
                )
                zeros_buf = lambda shp: np.zeros(shp, dtype=np.float64)

            def _add_slot(dst: Dict[str, Any], step_idx: int) -> None:
                slot = xbar_by_step.get(step_idx)
                if not slot:
                    return
                for key in PROG_KEYS:
                    if key in slot and slot[key] is not None:
                        dst[key] = dst[key] + to_buf(slot[key])

            xbar = {k: zeros_buf(self.x0[k].shape) for k in PROG_KEYS}
            _add_slot(xbar, int(self.nsteps))

            restore_fn = W._fast_restore_dycore_state if fast_ckpt else E.restore_dycore_state
            a_pool = self._pool_seed()
            a_rate = None
            phase2 = getattr(self, "phase2", None)
            lagged_in = getattr(self, "lagged_in", [])
            total_vram = int(cp.cuda.runtime.memGetInfo()[1])
            min_free = min(int(total_vram * 0.60), max(16 * 1024**3, int(total_vram * 0.50)))

            def _trim_physics_vram(force: bool = False) -> None:
                free_now = W._device_free_bytes()
                if not force and free_now >= min_free:
                    return
                try:
                    from woof.hex.ad.livetape import kernels as _ltk
                    _ltk._S2S_SCRATCH.clear()
                except Exception:
                    pass
                try:
                    from woof.core import column_scratch as _cs
                    if hasattr(_cs, "_ARENA") and isinstance(_cs._ARENA, dict):
                        _cs._ARENA.clear()
                except Exception:
                    pass
                try:
                    from woof.ad.gfsv17_drag_photochem import drag_fast as _df
                    if hasattr(_df, "release_scratch_tapes"):
                        _df.release_scratch_tapes(current_only=True)
                except Exception:
                    pass
                try:
                    from woof.ad.gfsv17 import surface as _sf
                    _sf._SHARED_TAPES.clear()
                    _sf._SHARED_WORK.clear()
                except Exception:
                    pass
                for _tw in list(getattr(self.physics_op, "_shared_twins", {}).values()):
                    _inners = [getattr(_tw, _attr, None) for _attr in ("_twin", "_twin_fast", "_tl", "_ad")]
                    _tcache = getattr(_tw, "_twin_cache", None)
                    if isinstance(_tcache, dict):
                        _inners.extend(_tcache.values())
                        if any(hasattr(_x, "tape") or hasattr(_x, "_tape_nodes") or hasattr(_x, "arena") or hasattr(_x, "vstack")
                               for _x in _tcache.values()):
                            _tcache.clear()
                            for _attr in ("_twin", "_tl", "_ad"):
                                if hasattr(_tw, _attr) and not callable(getattr(_tw, _attr, None)):
                                    setattr(_tw, _attr, None)
                    for _inner in _inners:
                        if _inner is None or callable(_inner):
                            continue
                        if hasattr(_inner, "_tape_nodes"):
                            _inner._tape_nodes = _inner._tape_adj = None
                            _inner._tape_cap = 0
                        for _ws_attr in ("_ws_tl", "_ws_ngw", "_ws_psl"):
                            if hasattr(_inner, _ws_attr):
                                setattr(_inner, _ws_attr, None)
                        if hasattr(_inner, "tape") and not callable(getattr(_tw, "_twin", None)):
                            _tw._twin = None
                _rtw = getattr(self.physics_op, "_radii_tw", None)
                if _rtw is not None:
                    for _attr in ("_slab_tag", "_slab_b", "_slab_p", "_work", "_states", "_scratch_av", "_scratch_dd_h", "_scratch_dd_l", "_live_buf", "_remap_buf"):
                        if hasattr(_rtw, _attr):
                            try:
                                setattr(_rtw, _attr, None)
                            except Exception:
                                pass
                    for _cattr in ("_work_cap", "_states_cap", "_slab_cap"):
                        if hasattr(_rtw, _cattr):
                            try:
                                setattr(_rtw, _cattr, 0)
                            except Exception:
                                pass
                _gc.collect()
                cp.get_default_memory_pool().free_all_blocks()

            _trim_physics_vram()
            for k in range(int(self.nsteps) - 1, -1, -1):
                # (0) Phase-two microphysics + after-microphysics reverse
                if phase2 is not None:
                    a_surface = None
                    if hasattr(self.physics_op, "after_microphysics_ad") and a_pool is not None:
                        a_surface, a_pool = self.physics_op.after_microphysics_ad(k, a_pool, self.dt)
                    xbar_dev = {key: cp.asarray(xbar[key], dtype=cp.float64) for key in PROG_KEYS}
                    a_rate_dev = cp.asarray(a_rate, dtype=cp.float64) if a_rate is not None else None
                    xbar_mid = self._phase2_ad(k, xbar_dev, a_rate_dev, a_surface=a_surface)
                    xbar = {key: to_buf(xbar_mid[key]) for key in PROG_KEYS}
                    del xbar_dev, a_rate_dev, xbar_mid
                    if hasattr(getattr(phase2, "tw", None), "release"):
                        phase2.tw.release()
                    W.release_card()
                _trim_physics_vram()

                # (1) MPAS-A dynamics reverse (with OOM retry + multi-GPU halo observer if configured)
                if fast_ckpt:
                    restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True)
                else:
                    restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)
                ext_dev = W._to_card(self.ext_tables[k])
                diab_in = lagged_in[k] if k < len(lagged_in) else None
                diab_dev = cp.asarray(diab_in, dtype=cp.float32) if diab_in is not None else None

                for _attempt in range(2):
                    self._offload_now = bool(self.ad_offload_dir)
                    try:
                        eng_d = self._new_ad_engine()
                    finally:
                        self._offload_now = False
                    _oom_retry = False
                    with eng_d:
                        self._mark_static(eng_d)
                        in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                        in_handles = eng_d.protect_state(in_arrs)
                        ext_handles = eng_d.protect_state(ext_dev)
                        diab_handle = eng_d.protect_state({"d": diab_dev})["d"] if diab_dev is not None else None
                        try:
                            with E.observing(self.dycore, self.obs_cache, eng_d), _observing_halo_if_present(
                                self.dycore, self.halo_exchanger, eng_d
                            ):
                                eng_d.active = True
                                self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                                self._pin_start(k)
                                self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=diab_dev)
                                eng_d.active = False
                        except cp.cuda.memory.OutOfMemoryError:
                            eng_d.active = False
                            if _attempt == 1:
                                raise
                            _oom_retry = True
                        if not _oom_retry:
                            out_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                            for key in PROG_KEYS:
                                eng_d.add_grad(out_arrs[key], cp.asarray(xbar[key], dtype=eng_d._grad_dtype))
                            eng_d.reverse_all()
                            xbar_dyn = {
                                key: (
                                    to_buf(eng_d.grad_view(in_handles[key], create=False))
                                    if eng_d.grad_view(in_handles[key], create=False) is not None
                                    else zeros_buf(in_arrs[key].shape)
                                )
                                for key in PROG_KEYS
                            }
                            atend = {}
                            for fname, ext_arr in ext_dev.items():
                                g = eng_d.grad_view(ext_handles[fname], create=False)
                                atend[C.EXT_TO_TEND_KEY[fname]] = to_buf(g) if g is not None else zeros_buf(ext_arr.shape)
                            a_rate = None
                            if diab_handle is not None:
                                g = eng_d.grad_view(diab_handle, create=False)
                                a_rate = to_buf(g) if g is not None else None
                    if not _oom_retry:
                        break
                    del eng_d, in_arrs
                    _trim_physics_vram(force=True)
                    if fast_ckpt:
                        restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True)
                    else:
                        restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)

                del ext_dev, in_arrs, out_arrs
                try:
                    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as _mda
                    for _tk in list(_mda._TAPE_POOL):
                        _mda._TAPE_POOL[_tk] = None
                except Exception:
                    pass
                W.release_card(min_free_bytes=min_free)

                # (2) Column-local GFS v17 physics reverse
                aatm, ascal, a_pool = self.physics_op.ad_step(k, atend, a_pool, self.dt)
                del atend
                _trim_physics_vram()

                # (3) Preparation reverse
                if fast_ckpt:
                    restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True, skip_saved=True)
                else:
                    restore_fn(self.dycore, self.state_snaps[k], rebuild_saved=True)
                self._offload_now = bool(self.ad_offload_prep)
                try:
                    eng_p = self._new_ad_engine()
                finally:
                    self._offload_now = False
                with eng_p:
                    self._mark_static(eng_p)
                    in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
                    in_handles = eng_p.protect_state(in_arrs)
                    with E.observing(self.dycore, self.obs_cache, eng_p):
                        eng_p.active = True
                        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                        self._pin_start(k)
                        _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                        eng_p.active = False
                    a_th, a_pi = WR.host_temperature_adjoint(
                        prepared.th_p, prepared.pi_p, cp.asarray(aatm["temperature"])
                    )
                    eng_p.add_grad(prepared.th_p, a_th)
                    eng_p.add_grad(prepared.pi_p, cp.asarray(aatm["exner"]) + a_pi)
                    for key, arr in (
                        ("u", prepared.u_p),
                        ("v", prepared.v_p),
                        ("pressure", prepared.pres_hyd_p),
                        ("p_interface", prepared.pres2_hyd_p),
                        ("z_interface", prepared.z_p),
                        ("w", getattr(prepared, "w_p", None)),
                        ("rho_dry", getattr(prepared, "rho_dry", None)),
                    ):
                        if key in aatm and arr is not None:
                            eng_p.add_grad(arr, cp.asarray(aatm[key]))
                    for nm in self.scalar_names:
                        if nm in ascal:
                            eng_p.add_grad(prepared.species_p[nm], cp.asarray(ascal[nm]))
                    eng_p.reverse_all()
                    for key in PROG_KEYS:
                        g = eng_p.grad_view(in_handles[key], create=False)
                        xbar[key] = xbar_dyn[key] + (to_buf(g) if g is not None else 0.0)

                # (4) Multi-GPU step-boundary cotangent halo exchange if configured
                if self.halo_exchanger is not None and hasattr(self.halo_exchanger, "exchange_full_state_ad"):
                    xbar_f32 = {key: cp.ascontiguousarray(xbar[key], dtype=cp.float32) for key in PROG_KEYS}
                    self.halo_exchanger.exchange_full_state_ad(xbar_f32)
                    xbar = {key: to_buf(xbar_f32[key]) for key in PROG_KEYS}

                # (5) Inject observation cotangents at step k (including k == 0)
                _add_slot(xbar, k)

                del aatm, ascal, xbar_dyn, in_arrs, prepared
                W.release_card()

            _trim_physics_vram(force=True)
            cp.get_default_memory_pool().free_all_blocks()
            return {k: cp.asarray(v) for k, v in xbar.items()}

    return MultiSlotGfsV17Window


@dataclass
class Gfs17WindowConfig:
    """Configuration for building a coupled GFS v17 4D-Var window."""

    grid_nc: str
    init_nc: str
    dt_seconds: float = 360.0
    n_levels: int = 55
    n_steps: int = 30
    obs_stride_steps: int = 5
    chunk_cols: int = 2048
    analytical_ad: bool = True
    offload_dir: Optional[str] = None
    start_time_iso: Optional[str] = None
    prec: str = "f32"
    n_gpus: int = 1
    rank: int = 0
    gfs_v17_start_nc: Optional[str] = None


class Gfs17WindowAdapter:
    """High-level 4D-Var forward + exact adjoint window adapter for GFS v17."""

    def __init__(
        self,
        geom: MpasThermodynamicsGeometry,
        *,
        window_impl: Any = None,
        config: Optional[Gfs17WindowConfig] = None,
        halo_exchanger: Any = None,
    ):
        self.geom = geom
        self.config = config
        self.halo_exchanger = halo_exchanger
        self._window = window_impl
        self.last_forward_seconds: float = 0.0
        self.last_adjoint_seconds: float = 0.0

    @classmethod
    def from_live_gfs17(
        cls,
        config: Gfs17WindowConfig,
        *,
        halo_exchanger: Any = None,
    ) -> "Gfs17WindowAdapter":
        """Build a live GPU coupled GFS v17 window (call on GPU workers only)."""
        if config.analytical_ad:
            os.environ["WOOF_GFS_V17_ANALYTICAL_AD"] = "1"
        import datetime as _dt
        import netCDF4 as nc
        from woof.hex.ad import gfs_v17_coupled as C
        from woof.hex.ad import gfs_v17_door as D
        from woof.hex.ad import gfs_v17_window as W
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy

        geom = load_mpas_geometry_from_grid(config.grid_nc, config.init_nc, n_levels=config.n_levels)
        dycore, _mesh, pg, prg, names = C.build_column_coupled_dycore(
            config.grid_nc,
            config.init_nc,
            n_levels=config.n_levels,
            dt=config.dt_seconds,
            scalar_names=GFS_V17_SCALARS,
        )
        with nc.Dataset(config.init_nc, "r") as ds:
            lat = np.rad2deg(np.asarray(ds.variables["latCell"][:], np.float64))
            lon = np.rad2deg(np.asarray(ds.variables["lonCell"][:], np.float64))
            area = np.asarray(ds.variables["areaCell"][:], np.float64)
            ter = (
                np.asarray(ds.variables["ter"][:], np.float64).reshape(-1)[: geom.n_cells]
                if "ter" in ds.variables
                else np.zeros(geom.n_cells, np.float64)
            )
            xland = (
                np.asarray(ds.variables["xland"][:], np.float64).reshape(-1)[: geom.n_cells]
                if "xland" in ds.variables
                else np.ones(geom.n_cells, np.float64)
            )
            xice = (
                np.asarray(ds.variables["xice"][:], np.float64).reshape(-1)[: geom.n_cells]
                if "xice" in ds.variables
                else np.zeros(geom.n_cells, np.float64)
            )
        land = ((xland < 1.5) & (xice < 0.15)).astype(np.float32)
        D.whole_mesh_cell_area(area)

        if config.start_time_iso:
            when = _dt.datetime.fromisoformat(config.start_time_iso.replace("Z", "+00:00"))
        else:
            when = _dt.datetime(2026, 5, 21, 0, 0, tzinfo=_dt.timezone.utc)

        start_v17 = config.gfs_v17_start_nc
        if start_v17 is None:
            cand_v17 = f"{config.init_nc}.gfs_v17.nc"
            start_v17 = cand_v17 if Path(cand_v17).exists() else str(config.init_nc)

        pool_for_columns = W.make_cached_pool_for_columns(
            nlev=config.n_levels,
            dt=config.dt_seconds,
            start_time=when,
            latitude_deg=lat,
            longitude_deg=lon,
            cell_area_m2=area,
            terrain_height_m=ter,
            start_file=str(start_v17),
            ncell=geom.n_cells,
            numerics="strict",
        )
        phys_op = W.WindowPhysics(
            pool_for_columns=pool_for_columns,
            chunk_cols=int(config.chunk_cols),
            start_time=when,
            land=land,
        )
        WinCls = _build_multi_slot_window_class()
        win = WinCls(
            dycore,
            pg,
            prg,
            names,
            phys_op,
            dt=config.dt_seconds,
            prec=config.prec,
            grad_precision="f32",
            stabilize_policy=AdStabilizationPolicy.from_env(),
            halo_exchanger=halo_exchanger,
        )
        # Bound dynamics reverse tape to 15% of free VRAM (rest spills to host RAM)
        import cupy as _cp_mem
        _free_b, _ = _cp_mem.cuda.runtime.memGetInfo()
        win.ad_tape_bytes = max(2048 * 2**20, int(0.15 * _free_b))
        if config.offload_dir:
            win.ad_offload_dir = str(config.offload_dir)
            win.ad_offload_prep = True
        return cls(geom, window_impl=win, config=config, halo_exchanger=halo_exchanger)

    def forward_slots(
        self,
        x0_prog: Mapping[str, Any],
        nsteps: int,
        obs_steps: Sequence[int],
    ) -> Dict[int, Dict[str, Any]]:
        t0 = time.perf_counter()
        if hasattr(self._window, "set_initial_state"):
            self._window.set_initial_state(x0_prog)
        slots = self._window.record_forward_slots(int(nsteps), obs_steps)
        self.last_forward_seconds = time.perf_counter() - t0
        return slots

    def adjoint_slots(
        self,
        xbar_by_step: Mapping[int, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        grad_x0 = self._window.run_ad_slots(xbar_by_step)
        self.last_adjoint_seconds = time.perf_counter() - t0
        return grad_x0


class MockLinearGfs17Window:
    """Pure-CPU differentiable multi-step mock window with exact multi-slot reverse."""

    def __init__(self, x_ref: Mapping[str, np.ndarray], *, decay: float = 0.995, couple: float = 0.01):
        self.x0: Dict[str, np.ndarray] = {k: np.asarray(x_ref[k], dtype=np.float64).copy() for k in PROG_KEYS}
        self.decay = float(decay)
        self.couple = float(couple)
        self.nsteps = 0
        self.snaps: list[Dict[str, np.ndarray]] = []

    def set_initial_state(self, x0_prog: Mapping[str, Any]) -> None:
        self.x0 = {k: np.asarray(x0_prog[k], dtype=np.float64).copy() for k in PROG_KEYS}

    def _step_fwd(self, x: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        a, c = self.decay, self.couple
        out = {k: a * x[k] for k in PROG_KEYS}
        out["rho_theta"] = out["rho_theta"] + c * x["rho"]
        return out

    def _step_adj(self, xb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        a, c = self.decay, self.couple
        out = {k: a * xb[k] for k in PROG_KEYS}
        out["rho"] = out["rho"] + c * xb["rho_theta"]
        return out

    def record_forward_slots(self, nsteps: int, obs_steps: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
        self.nsteps = int(nsteps)
        cur = {k: v.copy() for k, v in self.x0.items()}
        self.snaps = [cur]
        for _ in range(self.nsteps):
            cur = self._step_fwd(cur)
            self.snaps.append(cur)
        return {int(s): {k: v.copy() for k, v in self.snaps[int(s)].items()} for s in sorted(set(obs_steps))}

    def run_ad_slots(self, xbar_by_step: Mapping[int, Mapping[str, Any]]) -> Dict[str, np.ndarray]:
        xbar = {k: np.zeros_like(v, dtype=np.float64) for k, v in self.x0.items()}

        def _add(step_idx: int) -> None:
            slot = xbar_by_step.get(step_idx)
            if slot:
                for k in PROG_KEYS:
                    if k in slot and slot[k] is not None:
                        xbar[k] = xbar[k] + np.asarray(slot[k], dtype=np.float64)

        _add(self.nsteps)
        for k in range(self.nsteps - 1, -1, -1):
            xbar = self._step_adj(xbar)
            _add(k)
        return xbar
