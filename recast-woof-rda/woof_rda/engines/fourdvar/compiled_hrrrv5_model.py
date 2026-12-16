#!/usr/bin/env python3
"""Compiled-Adjoint MPAS-A v8.4.1 + TEMPO v3.2.5 Microphysics Engine
(Pure FP32 sm_120, HbmFirstCompiledAdjointEngine 100% HBM, Tempo325AnalyticalF32Twin).

Differentiates the REAL nonlinear regional MPAS-A nonhydrostatic dynamical core:
  - 3-stage RK3 + 4 acoustic substeps + 3D advection + Rayleigh damping + monotonic FCT scalar transport
  - Coupled to REAL unregularized TEMPO v3.2.5 microphysics (Tempo325AnalyticalF32Twin, 0 .f64 PTX)
  - Coupled to lagged microphysics diabatic heating (lagged_theta_m_rate -> add_lagged_diabatic_theta_v842_f32)
  - Symmetric regional LBC boundary projection (bdyMaskCell > 0, bdyMaskEdge > 0, garbage slot)
  - Exact MPAS Rv/Rd = 461.6 / 287.0 and exact zz terrain Jacobian (zero-shock dx == 0)

Phase-1 slow tendencies (MYNN PBL / RUC LSM / RRTMGP radiation) are omitted inside the short
15-30 min inner 4D-Var trajectory and explicitly documented in every receipt; the 19:00Z->21:00Z
free forecast runs 100% full `WOOF-HEX-A --physics-suite hrrrv5` (MYNN + RUC + RRTMGP + TEMPO + HRRR LBCs).
"""
from __future__ import annotations

from dataclasses import replace as _dc_replace
import gc
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cupy as cp
import netCDF4 as nc
import numpy as np


from woof.hex.ad.compiled import engine as _eng_mod
from woof.hex.ad.compiled.kernels import mpas_dycore_ad as _mpas_dycore_ad
from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as _fg
from woof.hex.config_v841 import V841DryDycoreConfig, V841MpasColumnPhysicsConfig
from woof.hex.cuda_driver import CudaDryDycoreDriver, V841ReferenceWindProfiles
from woof.hex.cuda_physics_prep_v841 import CudaMpasToPhysGeometryV841, prepare_mpas_to_phys_cuda_v841
from woof.hex.cuda_physics_v841 import (
    RV_OVER_RD_F32,
    CudaPhaseOneExecutionProvenanceV841,
    CudaRawColumnPhysicsV841,
    CudaPhysicsGeometryV841,
    _launch,
    clamp_wsm6_scalars_in_place_v841,
    couple_raw_column_physics_v841,
)
from woof.hex.cuda_regional_forecast_v841 import (
    PaddedRegionalHostMesh,
    build_regional_device_atmosphere,
    derive_regional_masks,
    regional_padded_advection_coefficients,
    regional_padded_context_v841,
)
from woof.hex.cuda_transport import CudaAdvectionCoefficients
from woof.hex.damping_v841 import build_v841_vertical_velocity_damping
from woof.hex.driver import (
    DryReferenceState,
    DrySavedDiagnostics,
    TerrainMetrics,
    load_mpas_initial_state,
    load_mpas_vertical_grid,
)
from woof.hex.lagged_heating_v841 import lagged_theta_m_rate
from woof.hex.mesh import Mesh
from woof.hex.offcentering_v841 import build_v841_acoustic_offcentering
from woof.hex.rust_geometry import derived_geometry
from woof.hex.state import PrognosticState
from woof.hex.transport import build_advection_coefficients
from .global_vr_support import detect_mesh_topology
from .hbm_adjoint_engine import HbmFirstCompiledAdjointEngine

RD = 287.0
CP = 1004.5
CV = CP - RD
RV = 461.6
RVORD = RV / RD  # 1.608362369337979 (EXACT MPAS Rv/Rd, NEVER 0.608!)
P0 = 1.0e5
RCP = RD / CP
GAMMA = CP / CV

PROG_KEYS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
TEMPO_SCALARS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")


def _detect_u_var(nc_path: Path | str) -> str:
    import netCDF4 as _nc
    with _nc.Dataset(str(nc_path), "r") as _ds:
        if "u" in _ds.variables:
            return "u"
        if "normal_u" in _ds.variables:
            return "normal_u"
    return "u"


def _ensure_tempo_scheme_row(scalar_names: Sequence[str]) -> str:
    from woof.hex.ad import external_tendency as ET
    return ET._ensure_gfs_v17_species_row(tuple(scalar_names))


def load_earth_mesh(grid_nc: Path | str, init_nc: Path | str) -> Mesh:
    """The Earth-scaled mesh of a regional or global init file, with its derived geometry."""
    with nc.Dataset(str(grid_nc), "r") as ds_g, nc.Dataset(str(init_nc), "r") as ds_i:
        ds_i.set_auto_maskandscale(False)
        required = {"fEdge", "fVertex", "deriv_two", "coeffs_reconstruct", "cellTangentPlane"}
        keep = set(ds_g.variables) | required
        if float(getattr(ds_i, "sphere_radius", 0.0)) < 1000.0 or not required.issubset(ds_i.variables):
            raise ValueError(f"{init_nc}: expected Earth-scaled native MPAS init")
        mesh = Mesh.from_netcdf(init_nc, exclude_variables=frozenset(set(ds_i.variables) - keep))
    for k, v in derived_geometry(mesh).items():
        mesh.arrays.setdefault(k, v)
    for k in ("defc_a", "defc_b"):
        mesh.arrays.setdefault(k, np.zeros((mesh.n_cells, mesh.max_edges), dtype=np.float32))
    return mesh


def wind_projection_tables(
    lat: np.ndarray,
    lon: np.ndarray,
    coeffs_rec: np.ndarray,
    eoc_1b: np.ndarray,
    neoc: np.ndarray,
    coe_1b: np.ndarray,
    env_vec: Optional[np.ndarray],
    n_edges: int,
    angle_edge: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Edge to cell wind reconstruction weights and cell to edge projection weights, on the host."""
    n_cells, max_edges = eoc_1b.shape
    slat = np.sin(lat)
    clat = np.cos(lat)
    slon = np.sin(lon)
    clon = np.cos(lon)
    we = (-slon[:, None] * coeffs_rec[:, :, 0] + clon[:, None] * coeffs_rec[:, :, 1]).astype(np.float32)
    wn = (
        -slat[:, None] * clon[:, None] * coeffs_rec[:, :, 0]
        - slat[:, None] * slon[:, None] * coeffs_rec[:, :, 1]
        + clat[:, None] * coeffs_rec[:, :, 2]
    ).astype(np.float32)
    eoc0 = eoc_1b - 1
    valid_j = (np.arange(max_edges)[None, :] < neoc[:, None]) & (eoc0 >= 0) & (eoc0 < n_edges)
    we = np.where(valid_j, we, 0.0).astype(np.float32)
    wn = np.where(valid_j, wn, 0.0).astype(np.float32)
    eoc_safe = np.where(valid_j, eoc0, 0).astype(np.int32)

    c0 = coe_1b[:, 0] - 1
    c1 = coe_1b[:, 1] - 1
    v0 = (c0 >= 0) & (c0 < n_cells)
    v1 = (c1 >= 0) & (c1 < n_cells)
    c0_s = np.where(v0, c0, 0).astype(np.int32)
    c1_s = np.where(v1, c1, 0).astype(np.int32)
    w0 = np.where(v0 & v1, 0.5, np.where(v0, 1.0, 0.0)).astype(np.float64)
    w1 = np.where(v0 & v1, 0.5, np.where(v1, 1.0, 0.0)).astype(np.float64)

    if env_vec is not None:
        ex0 = (-np.sin(lon[c0_s]) * env_vec[:, 0] + np.cos(lon[c0_s]) * env_vec[:, 1])
        ny0 = (
            -np.sin(lat[c0_s]) * np.cos(lon[c0_s]) * env_vec[:, 0]
            - np.sin(lat[c0_s]) * np.sin(lon[c0_s]) * env_vec[:, 1]
            + np.cos(lat[c0_s]) * env_vec[:, 2]
        )
        ex1 = (-np.sin(lon[c1_s]) * env_vec[:, 0] + np.cos(lon[c1_s]) * env_vec[:, 1])
        ny1 = (
            -np.sin(lat[c1_s]) * np.cos(lon[c1_s]) * env_vec[:, 0]
            - np.sin(lat[c1_s]) * np.sin(lon[c1_s]) * env_vec[:, 1]
            + np.cos(lat[c1_s]) * env_vec[:, 2]
        )
    else:
        ang = np.asarray(angle_edge, dtype=np.float64)
        ex0 = ex1 = np.cos(ang)
        ny0 = ny1 = np.sin(ang)
    return {
        "eoc": eoc_safe, "we": we, "wn": wn, "c0": c0_s, "c1": c1_s,
        "ex0": (w0 * ex0).astype(np.float32), "ny0": (w0 * ny0).astype(np.float32),
        "ex1": (w1 * ex1).astype(np.float32), "ny1": (w1 * ny1).astype(np.float32),
        "w0": w0.astype(np.float32), "w1": w1.astype(np.float32),
    }


class _DeferredTempoPhase2:
    """Lightweight TempoRuntime holder so InnerLoopModel avoids building & discarding stock TempoPhase2."""

    def __init__(self, nz: int) -> None:
        from woof.core.tempo_runtime import TempoRuntime
        from woof.tempo_assets import ensure_tempo_tables
        self.rt = TempoRuntime(
            table_dir=ensure_tempo_tables(),
            nz_max=int(nz),
            hailaware=False,
            version="v3.2.5",
            precision="auto",
            host_constants="gfs",
            max_work_bytes=256 << 20,
        )
        self.tw = None

    def release(self) -> None:
        pass


class RegionalCompiledHrrrv5Model:
    """Single-GPU regional MPAS-A v8.4.1 + TEMPO v3.2.5 compiled forward & adjoint trajectory engine."""

    def __init__(
        self,
        grid_nc: Path,
        init_template_nc: Path,
        start_state_nc: Path,
        *,
        dt: float = 15.0,
        use_tempo: bool = True,
        use_lagged_heating: bool = True,
        max_vram_gib: float = 90.0,
        bdy_target_ncs: Optional[List[Tuple[float, Path]]] = None,
        config_apply_lbcs: Optional[bool] = None,
        mesh_topology: str = "auto",
        partition_layout: Optional[Any] = None,
        halo_exchanger: Optional[Any] = None,
        n_acoustic_sub_steps: Optional[int] = None,
        dynamics_split_steps: int = 3,
        defer_phase2_build: bool = False,
    ) -> None:
        # Mandatory sm_120 FP32 flags
        os.environ["WOOF_GFS_V17_ANALYTICAL_AD"] = "1"
        os.environ["WOOF_SATMEDMF_FAST_FLOAT"] = "1"
        os.environ["WOOF_SATMEDMF_SCALAR_PROMOTE"] = "1"
        os.environ["WOOF_SAS_FAST_FLOAT"] = "1"

        t0 = time.perf_counter()
        self.grid_nc = Path(grid_nc)
        self.init_template_nc = Path(init_template_nc)
        self.start_state_nc = Path(start_state_nc)
        self.dt = float(dt)
        self.use_tempo = bool(use_tempo)
        self.use_lagged_heating = bool(use_lagged_heating and use_tempo)
        self.scalar_names = TEMPO_SCALARS
        self.n_scalars = len(self.scalar_names)
        self.max_vram_bytes = int(float(max_vram_gib) * (1024 ** 3))
        self.partition_layout = partition_layout
        self.halo_exchanger = halo_exchanger

        # 1. Load Earth-scaled regional mesh from init_template_nc
        mesh = load_earth_mesh(self.grid_nc, self.init_template_nc)
        with nc.Dataset(str(self.init_template_nc), "r") as ds_i:
            ds_i.set_auto_maskandscale(False)
            n_c_tmp = int(len(ds_i.dimensions["nCells"]))
            n_e_tmp = int(len(ds_i.dimensions["nEdges"]))
            self.bdy_mask_cell = (
                np.asarray(ds_i["bdyMaskCell"][:], dtype=np.int32)
                if "bdyMaskCell" in ds_i.variables
                else np.zeros((n_c_tmp,), dtype=np.int32)
            )
            self.bdy_mask_edge = (
                np.asarray(ds_i["bdyMaskEdge"][:], dtype=np.int32)
                if "bdyMaskEdge" in ds_i.variables
                else np.zeros((n_e_tmp,), dtype=np.int32)
            )
            self.mesh_topology_info = detect_mesh_topology(ds_i, requested_mode=mesh_topology)
            self.mesh_topology = self.mesh_topology_info.topology
            self.config_apply_lbcs = (
                self.mesh_topology_info.apply_lbcs if config_apply_lbcs is None else bool(config_apply_lbcs)
            )
            self.lat_cell = np.asarray(ds_i["latCell"][:], dtype=np.float64)
            self.lon_cell = np.asarray(ds_i["lonCell"][:], dtype=np.float64)
            self.zgrid_nc = np.asarray(ds_i["zgrid"][:], dtype=np.float32)  # (nCells, nVert+1)
            self.ter_nc = np.asarray(ds_i["ter"][:], dtype=np.float32)
            coeffs_rec = np.asarray(ds_i["coeffs_reconstruct"][:], dtype=np.float64)
            eoc_1b = np.asarray(ds_i["edgesOnCell"][:], dtype=np.int64)
            neoc = np.asarray(ds_i["nEdgesOnCell"][:], dtype=np.int64)
            coe_1b = np.asarray(ds_i["cellsOnEdge"][:], dtype=np.int64)
            env_vec = np.asarray(ds_i["edgeNormalVectors"][:], dtype=np.float64) if "edgeNormalVectors" in ds_i.variables else None

        # 2. Load native 59-level vertical grid & terrain metrics from init_template_nc
        native = load_mpas_vertical_grid(self.init_template_nc, mesh, allow_regional_sentinels=True)
        vert_g = native.vertical_grid
        terr_g = native.terrain_metrics
        is_init_file = (self.start_state_nc.resolve() == self.init_template_nc.resolve())
        st0_g, ref0_g = load_mpas_initial_state(
            self.start_state_nc,
            mesh,
            vert_g,
            reference_path=self.init_template_nc,
            terrain_metrics=terr_g,
            scalar_names=self.scalar_names,
            cold_start=is_init_file,
            allow_regional_sentinels=True,
            normal_velocity_name=_detect_u_var(self.start_state_nc),
        )

        # Optional domain-decomposed multi-GPU slice (every GPU holds ONLY owned + halo cells/edges/vertices!)
        self._global_mesh_for_bdy = None
        self._global_vert_for_bdy = None
        self._global_terr_for_bdy = None
        if self.partition_layout is not None:
            from woof.hex.partition_local_mesh_v841 import build_local_mesh
            from woof.hex.partition_state_v841 import gather_cells, gather_edges, gather_scalars

            lay = self.partition_layout
            nc_g = int(mesh.n_cells)
            ne_g = int(mesh.n_edges)
            if self.config_apply_lbcs and bdy_target_ncs:
                self._global_mesh_for_bdy = mesh
                self._global_vert_for_bdy = vert_g
                self._global_terr_for_bdy = terr_g
            local_mesh = build_local_mesh(mesh, lay)
            if "fEdge" not in local_mesh.arrays and "fEdge" in mesh.arrays:
                local_mesh.arrays["fEdge"] = np.ascontiguousarray(gather_edges(mesh.arrays["fEdge"], lay), dtype=np.float32)
            if "fVertex" not in local_mesh.arrays and "fVertex" in mesh.arrays:
                local_mesh.arrays["fVertex"] = np.ascontiguousarray(mesh.arrays["fVertex"][lay.vertex_l2g], dtype=np.float32)
            c_l2g = np.asarray(lay.cell_l2g, dtype=np.int64)
            e_l2g = np.asarray(lay.edge_l2g, dtype=np.int64)
            self.bdy_mask_cell = np.ascontiguousarray(self.bdy_mask_cell[c_l2g], dtype=np.int32)
            self.bdy_mask_edge = np.ascontiguousarray(self.bdy_mask_edge[e_l2g], dtype=np.int32)
            self.lat_cell = np.ascontiguousarray(self.lat_cell[c_l2g], dtype=np.float64)
            self.lon_cell = np.ascontiguousarray(self.lon_cell[c_l2g], dtype=np.float64)
            self.zgrid_nc = np.ascontiguousarray(self.zgrid_nc[c_l2g], dtype=np.float32)
            self.ter_nc = np.ascontiguousarray(self.ter_nc[c_l2g], dtype=np.float32)
            coeffs_rec = np.ascontiguousarray(coeffs_rec[c_l2g], dtype=np.float64)
            env_vec = np.ascontiguousarray(env_vec[e_l2g], dtype=np.float64) if env_vec is not None else None
            # build_local_mesh remaps edgesOnCell / cellsOnEdge to 0-based local ids (-1 for absent);
            # add +1 so _build_wind_projection_gpu's 1-based logic sees local_id+1 (0 for absent).
            eoc_loc0 = np.asarray(local_mesh.arrays["edgesOnCell"], dtype=np.int64)
            coe_loc0 = np.asarray(local_mesh.arrays["cellsOnEdge"], dtype=np.int64)
            eoc_1b = np.where(eoc_loc0 >= 0, eoc_loc0 + 1, 0)
            coe_1b = np.where(coe_loc0 >= 0, coe_loc0 + 1, 0)
            neoc = np.asarray(local_mesh.arrays["nEdgesOnCell"], dtype=np.int64)

            # Slice vertical grid, terrain metrics, reference state, and initial prognostic state
            lv_kw = {}
            for fn in vert_g.__dataclass_fields__:
                val = getattr(vert_g, fn)
                if isinstance(val, np.ndarray):
                    if val.ndim >= 2 and val.shape[-1] == nc_g:
                        lv_kw[fn] = np.ascontiguousarray(gather_cells(val, lay))
                    elif val.ndim >= 2 and val.shape[-1] == ne_g:
                        lv_kw[fn] = np.ascontiguousarray(gather_edges(val, lay))
                    elif val.ndim == 1 and val.shape[0] == nc_g:
                        lv_kw[fn] = np.ascontiguousarray(gather_cells(val, lay))
                    elif val.ndim == 1 and val.shape[0] == ne_g:
                        lv_kw[fn] = np.ascontiguousarray(gather_edges(val, lay))
                    else:
                        lv_kw[fn] = np.ascontiguousarray(val)
                else:
                    lv_kw[fn] = val
            self.vertical = type(vert_g)(**lv_kw)
            self.terrain = TerrainMetrics(
                zb_cell=np.ascontiguousarray(terr_g.zb_cell[:, c_l2g, :]),
                zb3_cell=np.ascontiguousarray(terr_g.zb3_cell[:, c_l2g, :]),
            )
            self.ref_f32 = DryReferenceState(
                rho_base=np.ascontiguousarray(gather_cells(ref0_g.rho_base, lay), dtype=np.float32),
                rho_theta_base=np.ascontiguousarray(gather_cells(ref0_g.rho_theta_base, lay), dtype=np.float32),
                pressure_base=np.ascontiguousarray(gather_cells(ref0_g.pressure_base, lay), dtype=np.float32),
                exner_base=np.ascontiguousarray(gather_cells(ref0_g.exner_base, lay), dtype=np.float32),
            )
            self.state0_host = {
                "rho": np.ascontiguousarray(gather_cells(st0_g.rho, lay), dtype=np.float32),
                "rho_theta": np.ascontiguousarray(gather_cells(st0_g.rho_theta, lay), dtype=np.float32),
                "rho_u": np.ascontiguousarray(gather_edges(st0_g.rho_u, lay), dtype=np.float32),
                "rho_w": np.ascontiguousarray(gather_cells(st0_g.rho_w, lay), dtype=np.float32),
                "scalars": np.ascontiguousarray(st0_g.scalars[:, :, c_l2g], dtype=np.float32),
            }
            mesh = local_mesh
            self.n_owned_cells = int(lay.n_owned_cells)
            self.n_owned_edges = int(lay.n_owned_edges)
        else:
            self.vertical = vert_g
            self.terrain = terr_g
            self.ref_f32 = DryReferenceState(
                rho_base=np.ascontiguousarray(ref0_g.rho_base, dtype=np.float32),
                rho_theta_base=np.ascontiguousarray(ref0_g.rho_theta_base, dtype=np.float32),
                pressure_base=np.ascontiguousarray(ref0_g.pressure_base, dtype=np.float32),
                exner_base=np.ascontiguousarray(ref0_g.exner_base, dtype=np.float32),
            )
            self.state0_host = {
                "rho": np.ascontiguousarray(st0_g.rho, dtype=np.float32),
                "rho_theta": np.ascontiguousarray(st0_g.rho_theta, dtype=np.float32),
                "rho_u": np.ascontiguousarray(st0_g.rho_u, dtype=np.float32),
                "rho_w": np.ascontiguousarray(st0_g.rho_w, dtype=np.float32),
                "scalars": np.ascontiguousarray(st0_g.scalars, dtype=np.float32),
            }
            self.n_owned_cells = int(mesh.n_cells)
            self.n_owned_edges = int(mesh.n_edges)

        self.mesh = mesh
        self.n_cells = int(mesh.n_cells)
        self.n_edges = int(mesh.n_edges)
        self.n_vertices = int(mesh.n_vertices)
        self.max_edges = int(mesh.max_edges)
        self.nz = int(self.vertical.zz.shape[0])
        self.zz_d = cp.asarray(np.ascontiguousarray(self.vertical.zz, dtype=np.float32))  # (nz, nCells)
        self.fzm_d = cp.asarray(np.ascontiguousarray(self.vertical.fzm, dtype=np.float32))  # (nz,)
        self.fzp_d = cp.asarray(np.ascontiguousarray(self.vertical.fzp, dtype=np.float32))  # (nz,)
        self.state0_host["scalars"] = np.maximum(0.0, self.state0_host["scalars"])
        self.state0_host["scalars"][0] = np.maximum(1.0e-7, self.state0_host["scalars"][0])

        # 3. Build PaddedRegionalHostMesh + DeviceAtmosphere + CudaDryDycoreDriver (1 GPU, pure FP32)
        self.obs_cache = _eng_mod.ObservingKernelCache()
        _init_n_sub = (
            int(n_acoustic_sub_steps)
            if n_acoustic_sub_steps is not None
            else int(os.environ.get("WOOF_HEX_INIT_N_SUB", "4"))
        )
        _init_split = max(1, int(dynamics_split_steps))
        self.dynamics_split_steps = _init_split
        if self.use_tempo:
            scheme_name = _ensure_tempo_scheme_row(self.scalar_names)
            self.cfg: Any = V841MpasColumnPhysicsConfig(
                config_dt=self.dt,
                config_microp_scheme=scheme_name,
                config_radt_seconds=float(max(1, int(round(900.0 / max(1.0, float(self.dt))))) * float(self.dt)),
                config_bldt_seconds=self.dt,
                config_cudt_seconds=self.dt,
                config_time_integration_order=2,
                config_number_of_sub_steps=_init_n_sub,
                config_dynamics_split_steps=_init_split,
                config_split_dynamics_transport=True,
                config_scalar_advection=True,
                config_monotonic=True,
                config_positive_definite=False,
                config_scalar_adv_order=3,
                config_scalar_vadv_order=3,
                config_coef_3rd_order=0.25,
                config_apvm_upwinding=0.5,
                config_divergence_damping=True,
                config_smdiv=0.1,
                config_xnutr=0.2,
                config_zd=16000.0,
                config_terrain_following=True,
            )
        else:
            self.cfg = V841DryDycoreConfig(
                config_dt=self.dt,
                config_time_integration_order=2,
                config_number_of_sub_steps=_init_n_sub,
                config_dynamics_split_steps=_init_split,
                config_split_dynamics_transport=True,
                config_scalar_advection=True,
                config_monotonic=True,
                config_positive_definite=False,
                config_scalar_adv_order=3,
                config_scalar_vadv_order=3,
                config_coef_3rd_order=0.25,
                config_apvm_upwinding=0.5,
                config_divergence_damping=True,
                config_smdiv=0.1,
                config_xnutr=0.2,
                config_zd=16000.0,
                config_terrain_following=True,
            )

        if not (hasattr(mesh, "bdyMaskCell") or hasattr(mesh, "bdy_mask_cell")) or not self.config_apply_lbcs:
            class _GlobalZeroBdyMesh:
                def __init__(self, inner, nc, ne, nv):
                    self._inner = inner
                    self.bdyMaskCell = np.zeros((nc,), dtype=np.int32)
                    self.bdyMaskEdge = np.zeros((ne,), dtype=np.int32)
                    self.bdyMaskVertex = np.zeros((nv,), dtype=np.int32)
                    self.bdy_mask_cell = self.bdyMaskCell
                    self.bdy_mask_edge = self.bdyMaskEdge
                    self.bdy_mask_vertex = self.bdyMaskVertex
                def __getattr__(self, k):
                    return getattr(self._inner, k)
            _nv = int(getattr(mesh, "nVertices", getattr(mesh, "n_vertices", len(getattr(mesh, "latVertex", getattr(mesh, "lat_vertex", []))))))
            _mesh_for_bdy = _GlobalZeroBdyMesh(mesh, self.n_cells, self.n_edges, _nv)
        else:
            _mesh_for_bdy = mesh
        reg_masks = derive_regional_masks(_mesh_for_bdy, np.dtype(np.float32))
        self.padded_mesh = PaddedRegionalHostMesh(_mesh_for_bdy, reg_masks)
        self.n_cells_pad = self.n_cells + 1
        self.n_edges_pad = self.n_edges + 1

        offc = build_v841_acoustic_offcentering(
            np.asarray(self.vertical.rdzw),
            minimum=self.cfg.config_epssm_minimum,
            maximum=self.cfg.config_epssm_maximum,
            transition_bottom_z=self.cfg.config_epssm_transition_bottom_z,
            transition_top_z=self.cfg.config_epssm_transition_top_z,
        )
        dss = build_v841_vertical_velocity_damping(
            np.asarray(self.vertical.zgrid), xnutr=self.cfg.config_xnutr, damping_start_z=self.cfg.config_zd
        )

        class _VertDss:
            def __init__(self, v, d):
                self._v = v
                self._d = d
            def __getattr__(self, k: str) -> Any:
                return self._d if k == "dss" else getattr(self._v, k)

        vert_f32 = type(self.vertical)(**{
            f: np.ascontiguousarray(getattr(self.vertical, f), dtype=np.float32)
            if isinstance(getattr(self.vertical, f), np.ndarray) else getattr(self.vertical, f)
            for f in self.vertical.__dataclass_fields__
        })
        tm_f32 = TerrainMetrics(
            zb_cell=np.ascontiguousarray(self.terrain.zb_cell, dtype=np.float32),
            zb3_cell=np.ascontiguousarray(self.terrain.zb3_cell, dtype=np.float32),
        )
        prog_st = PrognosticState(
            rho=self.state0_host["rho"],
            rho_theta=self.state0_host["rho_theta"],
            rho_u=self.state0_host["rho_u"],
            rho_w=self.state0_host["rho_w"],
            scalars=self.state0_host["scalars"],
            time_seconds=0.0,
        )
        saved_kw = {
            k: (
                np.zeros((self.nz, self.n_edges), np.float32)
                if ("edge" in k or "normal" in k or k == "u")
                else (
                    np.zeros((self.nz + 1, self.n_cells), np.float32)
                    if ("vertical" in k or k == "w")
                    else np.zeros((self.nz, self.n_cells), np.float32)
                )
            )
            for k in DrySavedDiagnostics.__slots__
        }
        atm = build_regional_device_atmosphere(
            self.padded_mesh, prog_st, _VertDss(vert_f32, np.ascontiguousarray(dss, dtype=np.float32)),
            self.ref_f32, DrySavedDiagnostics(**saved_kw), tm_f32,
        )

        # Seed padded garbage slot (-1) with donor col 0 so global kernels never divide by zero
        for attr in dir(atm.mesh):
            if attr.startswith("_"):
                continue
            val = getattr(atm.mesh, attr)
            if isinstance(val, cp.ndarray) and val.dtype.kind == "f" and val.ndim >= 1:
                if val.shape[-1] in (self.n_cells_pad, self.n_edges_pad, self.n_vertices + 1):
                    val[..., -1] = val[..., 0]
                elif val.shape[0] in (self.n_cells_pad, self.n_edges_pad, self.n_vertices + 1):
                    val[-1] = val[0]
        for obj in (atm.vertical, atm.reference, atm.state):
            for attr in dir(obj):
                if attr.startswith("_"):
                    continue
                val = getattr(obj, attr)
                if isinstance(val, cp.ndarray) and val.dtype.kind == "f" and val.ndim >= 1 and val.shape[-1] in (self.n_cells_pad, self.n_edges_pad):
                    val[..., -1] = val[..., 0]

        ref_winds = V841ReferenceWindProfiles(
            u_init=np.zeros((self.nz,), dtype=np.float32),
            v_init=np.zeros((self.nz,), dtype=np.float32),
        )
        ctx = regional_padded_context_v841(mesh, offc, ref_winds, n_vert_levels=self.nz)
        hcoeff = build_advection_coefficients(
            mesh,
            config_scalar_adv_order=self.cfg.config_scalar_adv_order,
            n_vert_levels=self.nz,
            source_order_v841=True,
            allow_regional_sentinels=True,
        )
        dcoeff = CudaAdvectionCoefficients.from_host(
            regional_padded_advection_coefficients(hcoeff, self.padded_mesh.garbage_cell)
        )
        self.dycore = CudaDryDycoreDriver(atm, self.cfg, dcoeff, kernel_cache=self.obs_cache, v841_context=ctx)
        if self.halo_exchanger is not None:
            self.dycore.halo_exchanger_v841 = self.halo_exchanger
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

        # 4. Physics prep/couple geometry + TEMPO v3.2.5 Phase-2 Analytical FP32 Twin
        self.phys_geom = None
        self.prep_geom = None
        self.phase2 = None
        if self.use_tempo:
            self.phys_geom = CudaPhysicsGeometryV841.from_host(self.padded_mesh)
            self.prep_geom = CudaMpasToPhysGeometryV841.from_host(self.padded_mesh)
            if defer_phase2_build:
                self.phase2 = _DeferredTempoPhase2(self.nz)
            else:
                from woof.ad.tempo_gfs.phase2 import TempoPhase2
                _tile = self.n_cells_pad if self.partition_layout is not None else max(163842, self.n_cells_pad)
                self.phase2 = TempoPhase2(self.nz, self.dt, tile=_tile)

        # 5. Precompute interior masks on GPU (exact symmetric projection; full ones(nCells) for global_vr!)
        cell_keep = np.zeros((self.n_cells_pad,), dtype=np.float32)
        edge_keep = np.zeros((self.n_edges_pad,), dtype=np.float32)
        if self.config_apply_lbcs:
            cell_keep[:self.n_cells] = (self.bdy_mask_cell == 0).astype(np.float32)
            edge_keep[:self.n_edges] = (self.bdy_mask_edge == 0).astype(np.float32)
        else:
            cell_keep[:self.n_cells] = 1.0
            edge_keep[:self.n_edges] = 1.0
        self.cell_keep_d = cp.asarray(cell_keep)
        self.edge_keep_d = cp.asarray(edge_keep)
        self.bdy_cell_idx_d = cp.asarray(np.flatnonzero(cell_keep == 0.0).astype(np.int32))
        self.bdy_edge_idx_d = cp.asarray(np.flatnonzero(edge_keep == 0.0).astype(np.int32))

        # 6. Precompute exact edge <-> cell wind projection operators
        self._build_wind_projection_gpu(coeffs_rec, eoc_1b, neoc, coe_1b, env_vec)

        # Precompute background edge rho_zz for fast, exact linear rho_u = rho_e * u transform
        rho0_d = cp.asarray(self.state0_host["rho"], dtype=cp.float32)
        self.rho_edge0_d = cp.maximum(
            np.float32(1e-5),
            self.w0_e_d[None, :] * rho0_d[:, self.coe_c0_d] + self.w1_e_d[None, :] * rho0_d[:, self.coe_c1_d],
        )  # (nz, nEdges)
        self.rho_if0_d = cp.empty((self.nz + 1, self.n_cells), dtype=cp.float32)
        self.rho_if0_d[0] = rho0_d[0]
        self.rho_if0_d[1:self.nz] = (
            self.fzm_d[1:self.nz, None] * rho0_d[1:self.nz]
            + self.fzp_d[1:self.nz, None] * rho0_d[0:self.nz - 1]
        )
        self.rho_if0_d[self.nz] = rho0_d[self.nz - 1]

        # 7. Shared compiled AD caches & reusable HBM-first engine
        self._mesh_cache = _fg.MeshTransposeCache()
        self._registry = _mpas_dycore_ad.load_registry()
        self._ad_engine: Optional[HbmFirstCompiledAdjointEngine] = None

        # 8. Time-interpolated LBC boundary series (None when config_apply_lbcs == False in global_vr mode!)
        self.bdy_series: Optional[List[Tuple[float, Dict[str, cp.ndarray]]]] = None
        if self.config_apply_lbcs:
            self.bdy_series = []
            self._load_bdy_series(bdy_target_ncs)
        # Drop any temporary global host references used for regional LBC loading
        self._global_mesh_for_bdy = None
        self._global_vert_for_bdy = None
        self._global_terr_for_bdy = None

        self.metrics: Dict[str, Any] = {
            "wengert_hits": 0,
            "host_snap_spills": 0,
            "hbm_snap_hits": 0,
            "unhandled_kernels": [],
            "fwd_steps": 0,
            "ad_steps": 0,
            "fwd_wall_s": 0.0,
            "ad_wall_s": 0.0,
            "tempo_twin_class": (
                type(self.phase2.tw).__name__
                if (self.phase2 is not None and getattr(self.phase2, "tw", None) is not None)
                else None
            ),
        }
        print(
            f"[CompiledHrrrv5Model] Built in {time.perf_counter()-t0:.2f}s | "
            f"nCells={self.n_cells} nEdges={self.n_edges} nz={self.nz} dt={self.dt}s | "
            f"tempo={self.use_tempo} ({self.metrics['tempo_twin_class']}) lagged_heat={self.use_lagged_heating} | "
            f"bdy_cells={int(self.bdy_cell_idx_d.size)-1}",
            flush=True,
        )

    def _build_wind_projection_gpu(
        self,
        coeffs_rec: np.ndarray,
        eoc_1b: np.ndarray,
        neoc: np.ndarray,
        coe_1b: np.ndarray,
        env_vec: Optional[np.ndarray],
    ) -> None:
        t = wind_projection_tables(
            self.lat_cell, self.lon_cell, coeffs_rec, eoc_1b, neoc, coe_1b, env_vec, self.n_edges,
            None if env_vec is not None else self.mesh.arrays["angleEdge"],
        )
        self.eoc_d = cp.asarray(t["eoc"])
        self.we_d = cp.asarray(t["we"])
        self.wn_d = cp.asarray(t["wn"])
        self.coe_c0_d = cp.asarray(t["c0"])
        self.coe_c1_d = cp.asarray(t["c1"])
        self.proj_ex0_d = cp.asarray(t["ex0"])
        self.proj_ny0_d = cp.asarray(t["ny0"])
        self.proj_ex1_d = cp.asarray(t["ex1"])
        self.proj_ny1_d = cp.asarray(t["ny1"])
        self.w0_e_d = cp.asarray(t["w0"])
        self.w1_e_d = cp.asarray(t["w1"])

        self._wind_mod = cp.RawModule(code=r"""
        extern "C" __global__ void edge_to_cell_uv_f32(
            const int nz, const int nCells, const int nEdgesPad, const int maxEdges,
            const int* __restrict__ eoc, const float* __restrict__ we, const float* __restrict__ wn,
            const float* __restrict__ u_edge,
            float* __restrict__ u_cell, float* __restrict__ v_cell
        ) {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int total = nz * nCells;
            if (idx >= total) return;
            int k = idx / nCells;
            int c = idx - k * nCells;
            const int* e_row = eoc + c * maxEdges;
            const float* we_row = we + c * maxEdges;
            const float* wn_row = wn + c * maxEdges;
            const float* ue_k = u_edge + k * nEdgesPad;
            float su = 0.0f, sv = 0.0f;
            for (int j = 0; j < maxEdges; ++j) {
                float w_e = we_row[j];
                float w_n = wn_row[j];
                if (w_e != 0.0f || w_n != 0.0f) {
                    float uv = ue_k[e_row[j]];
                    su += w_e * uv;
                    sv += w_n * uv;
                }
            }
            u_cell[idx] = su;
            v_cell[idx] = sv;
        }

        extern "C" __global__ void edge_to_cell_uv_adj_f32(
            const int nz, const int nCells, const int nEdgesPad, const int maxEdges,
            const int* __restrict__ eoc, const float* __restrict__ we, const float* __restrict__ wn,
            const float* __restrict__ adj_u_cell, const float* __restrict__ adj_v_cell,
            float* __restrict__ adj_u_edge
        ) {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int total = nz * nCells;
            if (idx >= total) return;
            int k = idx / nCells;
            int c = idx - k * nCells;
            float gu = adj_u_cell[idx];
            float gv = adj_v_cell[idx];
            if (gu == 0.0f && gv == 0.0f) return;
            const int* e_row = eoc + c * maxEdges;
            const float* we_row = we + c * maxEdges;
            const float* wn_row = wn + c * maxEdges;
            float* aue_k = adj_u_edge + k * nEdgesPad;
            for (int j = 0; j < maxEdges; ++j) {
                float contrib = we_row[j] * gu + wn_row[j] * gv;
                if (contrib != 0.0f) {
                    atomicAdd(&aue_k[e_row[j]], contrib);
                }
            }
        }

        extern "C" __global__ void cell_uv_to_edge_f32(
            const int nz, const int nCells, const int nEdges, const int nEdgesPad,
            const int* __restrict__ c0, const int* __restrict__ c1,
            const float* __restrict__ ex0, const float* __restrict__ ny0,
            const float* __restrict__ ex1, const float* __restrict__ ny1,
            const float* __restrict__ u_cell, const float* __restrict__ v_cell,
            float* __restrict__ u_edge
        ) {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int total = nz * nEdges;
            if (idx >= total) return;
            int k = idx / nEdges;
            int e = idx - k * nEdges;
            int i0 = k * nCells + c0[e];
            int i1 = k * nCells + c1[e];
            float val = ex0[e] * u_cell[i0] + ny0[e] * v_cell[i0]
                      + ex1[e] * u_cell[i1] + ny1[e] * v_cell[i1];
            u_edge[k * nEdgesPad + e] = val;
        }

        extern "C" __global__ void cell_uv_to_edge_adj_f32(
            const int nz, const int nCells, const int nEdges, const int nEdgesPad,
            const int* __restrict__ c0, const int* __restrict__ c1,
            const float* __restrict__ ex0, const float* __restrict__ ny0,
            const float* __restrict__ ex1, const float* __restrict__ ny1,
            const float* __restrict__ adj_u_edge,
            float* __restrict__ adj_u_cell, float* __restrict__ adj_v_cell
        ) {
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int total = nz * nEdges;
            if (idx >= total) return;
            int k = idx / nEdges;
            int e = idx - k * nEdges;
            float g = adj_u_edge[k * nEdgesPad + e];
            if (g == 0.0f) return;
            int i0 = k * nCells + c0[e];
            int i1 = k * nCells + c1[e];
            atomicAdd(&adj_u_cell[i0], ex0[e] * g);
            atomicAdd(&adj_v_cell[i0], ny0[e] * g);
            atomicAdd(&adj_u_cell[i1], ex1[e] * g);
            atomicAdd(&adj_v_cell[i1], ny1[e] * g);
        }
        """, options=("--std=c++17",))

    def edge_to_cell_uv(self, u_edge_pad: cp.ndarray) -> Tuple[cp.ndarray, cp.ndarray]:
        """u_edge_pad (nz, nEdges+1) -> u_cell, v_cell (nz, nCells)."""
        u_c = cp.empty((self.nz, self.n_cells), dtype=cp.float32)
        v_c = cp.empty((self.nz, self.n_cells), dtype=cp.float32)
        tot = self.nz * self.n_cells
        tpb = 256
        self._wind_mod.get_function("edge_to_cell_uv_f32")(
            ((tot + tpb - 1) // tpb,), (tpb,),
            (self.nz, self.n_cells, self.n_edges_pad, self.max_edges,
             self.eoc_d, self.we_d, self.wn_d, u_edge_pad, u_c, v_c),
        )
        return u_c, v_c

    def edge_to_cell_uv_adj(self, adj_u_cell: cp.ndarray, adj_v_cell: cp.ndarray) -> cp.ndarray:
        """Exact adjoint of edge_to_cell_uv: (nz, nCells) -> (nz, nEdges+1)."""
        adj_ue = cp.zeros((self.nz, self.n_edges_pad), dtype=cp.float32)
        tot = self.nz * self.n_cells
        tpb = 256
        self._wind_mod.get_function("edge_to_cell_uv_adj_f32")(
            ((tot + tpb - 1) // tpb,), (tpb,),
            (self.nz, self.n_cells, self.n_edges_pad, self.max_edges,
             self.eoc_d, self.we_d, self.wn_d, adj_u_cell, adj_v_cell, adj_ue),
        )
        return adj_ue

    def cell_uv_to_edge(self, u_cell: cp.ndarray, v_cell: cp.ndarray) -> cp.ndarray:
        """(u_cell, v_cell) (nz, nCells) -> u_edge_pad (nz, nEdges+1)."""
        ue = cp.zeros((self.nz, self.n_edges_pad), dtype=cp.float32)
        tot = self.nz * self.n_edges
        tpb = 256
        self._wind_mod.get_function("cell_uv_to_edge_f32")(
            ((tot + tpb - 1) // tpb,), (tpb,),
            (self.nz, self.n_cells, self.n_edges, self.n_edges_pad,
             self.coe_c0_d, self.coe_c1_d, self.proj_ex0_d, self.proj_ny0_d,
             self.proj_ex1_d, self.proj_ny1_d, u_cell, v_cell, ue),
        )
        return ue

    def cell_uv_to_edge_adj(self, adj_u_edge_pad: cp.ndarray) -> Tuple[cp.ndarray, cp.ndarray]:
        """Exact adjoint of cell_uv_to_edge."""
        au = cp.zeros((self.nz, self.n_cells), dtype=cp.float32)
        av = cp.zeros((self.nz, self.n_cells), dtype=cp.float32)
        tot = self.nz * self.n_edges
        tpb = 256
        self._wind_mod.get_function("cell_uv_to_edge_adj_f32")(
            ((tot + tpb - 1) // tpb,), (tpb,),
            (self.nz, self.n_cells, self.n_edges, self.n_edges_pad,
             self.coe_c0_d, self.coe_c1_d, self.proj_ex0_d, self.proj_ny0_d,
             self.proj_ex1_d, self.proj_ny1_d, adj_u_edge_pad, au, av),
        )
        return au, av

    def _pad_state_dict(self, host_state: Mapping[str, np.ndarray]) -> Dict[str, cp.ndarray]:
        out: Dict[str, cp.ndarray] = {}
        for k in PROG_KEYS:
            arr = np.asarray(host_state[k], dtype=np.float32)
            if k == "rho_u":
                pad = cp.empty((self.nz, self.n_edges_pad), dtype=cp.float32)
                pad[:, :self.n_edges] = cp.asarray(arr)
                pad[:, -1] = pad[:, 0]
            elif k == "scalars":
                pad = cp.empty((self.n_scalars, self.nz, self.n_cells_pad), dtype=cp.float32)
                pad[:, :, :self.n_cells] = cp.asarray(arr)
                pad[:, :, -1] = pad[:, :, 0]
            else:
                pad = cp.empty((arr.shape[0], self.n_cells_pad), dtype=cp.float32)
                pad[:, :self.n_cells] = cp.asarray(arr)
                pad[:, -1] = pad[:, 0]
            out[k] = pad
        return out

    def _load_bdy_series(self, bdy_target_ncs: Optional[List[Tuple[float, Path]]]) -> None:
        bc = cp.asnumpy(self.bdy_cell_idx_d)
        be = cp.asnumpy(self.bdy_edge_idx_d)
        bc_real = np.where(bc < self.n_cells, bc, 0)
        be_real = np.where(be < self.n_edges, be, 0)

        def _extract_bdy(st_d: Mapping[str, np.ndarray]) -> Dict[str, cp.ndarray]:
            return {
                "rho": cp.asarray(st_d["rho"][:, bc_real], dtype=cp.float32),
                "rho_theta": cp.asarray(st_d["rho_theta"][:, bc_real], dtype=cp.float32),
                "rho_u": cp.asarray(st_d["rho_u"][:, be_real], dtype=cp.float32),
                "rho_w": cp.asarray(st_d["rho_w"][:, bc_real], dtype=cp.float32),
                "scalars": cp.asarray(st_d["scalars"][:, :, bc_real], dtype=cp.float32),
            }

        if not bdy_target_ncs:
            self.bdy_series = [(0.0, _extract_bdy(self.state0_host))]
            return

        series = []
        for t_s, p in sorted(bdy_target_ncs, key=lambda x: x[0]):
            is_init = (Path(p).resolve() == self.init_template_nc.resolve())
            m_use = self._global_mesh_for_bdy if self._global_mesh_for_bdy is not None else self.mesh
            v_use = self._global_vert_for_bdy if self._global_vert_for_bdy is not None else self.vertical
            t_use = self._global_terr_for_bdy if self._global_terr_for_bdy is not None else self.terrain
            st, _ = load_mpas_initial_state(
                Path(p), m_use, v_use, reference_path=self.init_template_nc,
                terrain_metrics=t_use, scalar_names=self.scalar_names,
                cold_start=is_init, allow_regional_sentinels=True,
                normal_velocity_name=_detect_u_var(p),
            )
            if self.partition_layout is not None:
                from woof.hex.partition_state_v841 import gather_cells, gather_edges, gather_scalars
                lay = self.partition_layout
                st_d = {
                    "rho": np.ascontiguousarray(gather_cells(st.rho, lay), dtype=np.float32),
                    "rho_theta": np.ascontiguousarray(gather_cells(st.rho_theta, lay), dtype=np.float32),
                    "rho_u": np.ascontiguousarray(gather_edges(st.rho_u, lay), dtype=np.float32),
                    "rho_w": np.ascontiguousarray(gather_cells(st.rho_w, lay), dtype=np.float32),
                    "scalars": np.maximum(0.0, np.ascontiguousarray(st.scalars[:, :, np.asarray(lay.cell_l2g, dtype=np.int64)], dtype=np.float32)),
                }
            else:
                st_d = {
                    "rho": np.asarray(st.rho, dtype=np.float32),
                    "rho_theta": np.asarray(st.rho_theta, dtype=np.float32),
                    "rho_u": np.asarray(st.rho_u, dtype=np.float32),
                    "rho_w": np.asarray(st.rho_w, dtype=np.float32),
                    "scalars": np.maximum(0.0, np.asarray(st.scalars, dtype=np.float32)),
                }
            st_d["scalars"][0] = np.maximum(1.0e-7, st_d["scalars"][0])
            series.append((float(t_s), _extract_bdy(st_d)))
        self.bdy_series = series

    def _apply_lbc_clamp_inplace(self, t_sec: float) -> None:
        if (not self.config_apply_lbcs) or (not self.bdy_series):
            return
        st = self.dycore.atmosphere.state
        if len(self.bdy_series) == 1 or t_sec <= self.bdy_series[0][0]:
            b = self.bdy_series[0][1]
            st.rho[:, self.bdy_cell_idx_d] = b["rho"]
            st.rho_theta[:, self.bdy_cell_idx_d] = b["rho_theta"]
            st.rho_u[:, self.bdy_edge_idx_d] = b["rho_u"]
            st.rho_w[:, self.bdy_cell_idx_d] = b["rho_w"]
            st.scalars[:, :, self.bdy_cell_idx_d] = b["scalars"]
            return
        if t_sec >= self.bdy_series[-1][0]:
            b = self.bdy_series[-1][1]
            st.rho[:, self.bdy_cell_idx_d] = b["rho"]
            st.rho_theta[:, self.bdy_cell_idx_d] = b["rho_theta"]
            st.rho_u[:, self.bdy_edge_idx_d] = b["rho_u"]
            st.rho_w[:, self.bdy_cell_idx_d] = b["rho_w"]
            st.scalars[:, :, self.bdy_cell_idx_d] = b["scalars"]
            return
        for i in range(len(self.bdy_series) - 1):
            t0, b0 = self.bdy_series[i]
            t1, b1 = self.bdy_series[i + 1]
            if t0 <= t_sec <= t1:
                a = np.float32((t_sec - t0) / max(1e-6, t1 - t0))
                w0 = np.float32(1.0) - a
                st.rho[:, self.bdy_cell_idx_d] = w0 * b0["rho"] + a * b1["rho"]
                st.rho_theta[:, self.bdy_cell_idx_d] = w0 * b0["rho_theta"] + a * b1["rho_theta"]
                st.rho_u[:, self.bdy_edge_idx_d] = w0 * b0["rho_u"] + a * b1["rho_u"]
                st.rho_w[:, self.bdy_cell_idx_d] = w0 * b0["rho_w"] + a * b1["rho_w"]
                st.scalars[:, :, self.bdy_cell_idx_d] = w0 * b0["scalars"] + a * b1["scalars"]
                return

    def mask_cotangent_lbc(self, xbar: Dict[str, cp.ndarray]) -> Dict[str, cp.ndarray]:
        # Mirror _apply_lbc_clamp_inplace. With no prescribed boundary,
        # even the padded atmospheric entries pass through unchanged.
        # Surface temperatures have a separate clamp in the inner model.
        if not self.config_apply_lbcs or not self.bdy_series:
            return {key: xbar[key].copy() for key in PROG_KEYS}
        return {
            "rho": xbar["rho"] * self.cell_keep_d[None, :],
            "rho_theta": xbar["rho_theta"] * self.cell_keep_d[None, :],
            "rho_u": xbar["rho_u"] * self.edge_keep_d[None, :],
            "rho_w": xbar["rho_w"] * self.cell_keep_d[None, :],
            "scalars": xbar["scalars"] * self.cell_keep_d[None, None, :],
        }

    def get_bg_padded_gpu(self) -> Dict[str, cp.ndarray]:
        return self._pad_state_dict(self.state0_host)

    def _restore_state_gpu(self, snap: Mapping[str, Any], *, rebuild_saved: bool = True) -> None:
        st = self.dycore.atmosphere.state
        for k in PROG_KEYS:
            v = snap[k]
            dst = getattr(st, k)
            if isinstance(v, cp.ndarray):
                dst[...] = v
            else:
                dst.set(v)
        if rebuild_saved:
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

    def _snapshot_state_cpu(self) -> Dict[str, np.ndarray]:
        st = self.dycore.atmosphere.state
        return {k: cp.asnumpy(getattr(st, k)) for k in PROG_KEYS}

    def _get_engine(self) -> HbmFirstCompiledAdjointEngine:
        if self._ad_engine is None:
            m = self.dycore.atmosphere.mesh
            self._ad_engine = HbmFirstCompiledAdjointEngine(
                registry=self._registry,
                mesh_cache=self._mesh_cache,
                use_fast_gather=True,
                max_vram_bytes=self.max_vram_bytes,
                cells_on_edge=m.cells_on_edge,
                edges_on_cell=m.edges_on_cell,
                n_edges_on_cell=m.n_edges_on_cell,
                max_edges=int(m.edges_on_cell.shape[1]),
                edges_on_vertex=m.edges_on_vertex,
                vertex_degree=int(m.edges_on_vertex.shape[1]),
                offload_intermediates=True,
                strict_hbm=False,
                hbm_cache_frac=0.84,
                precision="f32",
                grad_precision="f32",
                allow_multi_rank=True,
                pointer_tables=True,
                enforce_fp32_on_low_fp64=True,
            )
        else:
            self._ad_engine.reset_step()
        return self._ad_engine

    def _mark_static(self, eng: HbmFirstCompiledAdjointEngine) -> None:
        eng.mark_dycore_static(self.dycore)
        for arr in (
            getattr(self.phys_geom, "cells_on_edge", None),
            getattr(self.phys_geom, "east_cell", None),
            getattr(self.phys_geom, "north_cell", None),
            getattr(self.phys_geom, "edge_normal_vectors", None),
        ):
            if arr is not None:
                eng.mark_static(arr)

    def _step_dynamics_only(self, diabatic: Optional[cp.ndarray]) -> None:
        if not self.use_tempo:
            cand = self.dycore.step_device()
            self.dycore.atmosphere = cand.atmosphere
            return
        start_state = self.dycore.atmosphere.state
        nz, nc_p = tuple(start_state.rho.shape)
        zeros = cp.zeros((nz, nc_p), dtype=cp.float32)
        dscalars = {nm: cp.zeros((nz, nc_p), dtype=cp.float32) for nm in self.scalar_names}
        raw = CudaRawColumnPhysicsV841(
            du=zeros, dv=zeros.copy(), dtheta=zeros.copy(), dscalars=dscalars,
            time_seconds=float(start_state.time_seconds),
            execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
            scalar_names=self.scalar_names,
        )
        edge_fields = self.dycore.horizontal.recover_edge_fields(start_state.rho, start_state.rho_u)
        held = couple_raw_column_physics_v841(
            raw, state=start_state, scalar_names=self.scalar_names,
            geometry=self.phys_geom, rho_edge=edge_fields.rho_edge, kernel_cache=self.obs_cache,
        )
        if diabatic is not None and self.use_lagged_heating:
            held = _dc_replace(held, diabatic_theta=diabatic)
        cand = self.dycore.step_device_with_physics(held)
        self.dycore.atmosphere = cand.atmosphere
        self.dycore._pending_v841_physics_candidate = None

    def _phase2_inputs(self) -> Tuple[Any, Dict[str, cp.ndarray], cp.ndarray]:
        from woof.ad.tempo_gfs.phase2 import SPECIES
        atm = self.dycore.atmosphere
        clamp_wsm6_scalars_in_place_v841(atm.state.scalars, scalar_names=self.scalar_names, kernel_cache=self.obs_cache)
        theta_m_before = atm.saved.theta_m
        prepared = prepare_mpas_to_phys_cuda_v841(
            atm, scalar_names=self.scalar_names, geometry=self.prep_geom,
            kernel_cache=self.obs_cache, post_rk_wsm6=True, phase2_only=True,
        )
        view = prepared.wsm6_input_view()
        species = {k: view.species[k] for k in SPECIES}
        return prepared, species, theta_m_before

    def _phase2_commit(self, prepared: Any, species: Dict[str, cp.ndarray], theta_m_before: cp.ndarray) -> cp.ndarray:
        st = self.dycore.atmosphere.state
        rate = lagged_theta_m_rate(
            theta_m_before=theta_m_before, theta_after=prepared.th_p, qv_after=species["qv"],
            dt=float(self.dt), rvord=RV_OVER_RD_F32, kernel_cache=self.obs_cache,
        )
        nlev, ncell = tuple(st.rho.shape)
        count = nlev * ncell
        names = tuple(self.scalar_names)
        water = cp.asarray(np.asarray(
            [int(species[n].data.ptr) if n in species else int(st.scalars[i].data.ptr) for i, n in enumerate(names)],
            dtype=np.uint64,
        ))
        radius = cp.zeros((1,), dtype=cp.uint64)
        cand_rt = cp.empty_like(st.rho_theta)
        cand_sc = cp.empty_like(st.scalars)
        invalid = cp.zeros((1,), dtype=cp.int32)
        _launch(
            self.obs_cache, "recover_wsm6_v841_f32", count,
            (np.int32(count), np.int32(len(names)), np.int32(0), RV_OVER_RD_F32,
             st.rho, prepared.th_p, water, radius, cand_rt, cand_sc, invalid),
        )
        if int(invalid.get()[0]) != 0:
            raise FloatingPointError("TEMPO Phase-2 recovery produced invalid/NaN state")
        _launch(
            self.obs_cache, "commit_wsm6_state_v841_f32", count,
            (np.int32(count), np.int32(len(names)), cand_rt, cand_sc, st.rho_theta, st.scalars),
        )
        return rate

    def _phase2_forward(self) -> Optional[cp.ndarray]:
        if not self.use_tempo:
            return None
        prepared, species, theta_m_before = self._phase2_inputs()
        theta_m_before = theta_m_before.copy()
        rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        prepared.th_p[...] = rec["theta"]
        for k, v in species.items():
            v[...] = rec["species"][k]
        rate = self._phase2_commit(prepared, species, theta_m_before)
        del rec
        self.phase2.release()
        return rate

    def forward_trajectory(
        self,
        x0_pad: Mapping[str, cp.ndarray],
        n_steps: int,
        *,
        on_step: Optional[Callable[[int, Dict[str, cp.ndarray]], None]] = None,
        store_for_adjoint: bool = True,
    ) -> Dict[str, Any]:
        """Run exact nonlinear MPAS-A v8.4.1 + TEMPO v3.2.5 trajectory for n_steps."""
        t0 = time.perf_counter()
        self._restore_state_gpu(x0_pad, rebuild_saved=True)
        self._apply_lbc_clamp_inplace(0.0)
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

        pre_snaps: List[Dict[str, np.ndarray]] = []
        mid_snaps: List[Dict[str, np.ndarray]] = []
        lagged_rates: List[Optional[np.ndarray]] = []

        if on_step is not None:
            on_step(0, {k: getattr(self.dycore.atmosphere.state, k) for k in PROG_KEYS})

        diabatic: Optional[cp.ndarray] = None
        for k in range(n_steps):
            if store_for_adjoint:
                pre_snaps.append(self._snapshot_state_cpu())
                lagged_rates.append(cp.asnumpy(diabatic) if (diabatic is not None and self.use_lagged_heating) else None)

            self._step_dynamics_only(diabatic if self.use_lagged_heating else None)

            if self.use_tempo:
                if store_for_adjoint:
                    mid_snaps.append(self._snapshot_state_cpu())
                rate = self._phase2_forward()
                diabatic = (rate * self.cell_keep_d[None, :]) if (rate is not None and self.use_lagged_heating) else None
            else:
                diabatic = None

            self._apply_lbc_clamp_inplace((k + 1) * self.dt)
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

            if on_step is not None:
                on_step(k + 1, {k_p: getattr(self.dycore.atmosphere.state, k_p) for k_p in PROG_KEYS})

        endpoint = {k: getattr(self.dycore.atmosphere.state, k).copy() for k in PROG_KEYS}
        dt_wall = time.perf_counter() - t0
        self.metrics["fwd_steps"] += n_steps
        self.metrics["fwd_wall_s"] += dt_wall
        return {
            "endpoint": endpoint,
            "n_steps": n_steps,
            "pre_snaps": pre_snaps,
            "mid_snaps": mid_snaps,
            "lagged_rates": lagged_rates,
            "wall_s": dt_wall,
        }

    def _record_engine_stats(self, eng: HbmFirstCompiledAdjointEngine) -> None:
        wh = int(getattr(eng, "wengert_hits", 0))
        sp = int(getattr(eng, "host_snap_spills", 0))
        hh = int(getattr(eng, "hbm_snap_hits", 0))
        uh = sorted(
            set(getattr(eng, "unhandled_kernels", []) or [])
            - {"validate_prep_v841_f32", "prep_noahmp_sounding_v841_f32"}
        )
        self.metrics["wengert_hits"] += wh
        self.metrics["host_snap_spills"] += sp
        self.metrics["hbm_snap_hits"] += hh
        if uh:
            for nm in uh:
                if nm not in self.metrics["unhandled_kernels"]:
                    self.metrics["unhandled_kernels"].append(nm)
            raise RuntimeError(f"Unhandled kernels in compiled adjoint: {uh}")

    def _phase2_ad_step(
        self,
        mid_snap: Mapping[str, np.ndarray],
        xbar: Mapping[str, cp.ndarray],
        a_rate: Optional[cp.ndarray],
    ) -> Dict[str, cp.ndarray]:
        self._restore_state_gpu(mid_snap, rebuild_saved=True)
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=False)
        in_handles = eng.protect_state(in_arrs)
        with _eng_mod.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            prepared, species, theta_m_before = self._phase2_inputs()
            eng.active = False
        self._record_engine_stats(eng)

        rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        th_new = rec["theta"].astype(cp.float32)
        qv_new = rec["species"]["qv"]
        mask = ~cp.signbit(qv_new)
        rvord = np.float32(RV_OVER_RD_F32)
        coeff = np.float32(1.0) + rvord * cp.where(mask, qv_new, np.float32(0.0))
        rho = self.dycore.atmosphere.state.rho

        a_rt = cp.asarray(xbar["rho_theta"], dtype=cp.float32)
        if a_rate is not None and self.use_lagged_heating:
            a_rate_m = cp.asarray(a_rate, dtype=cp.float32) * self.cell_keep_d[None, :]
        else:
            a_rate_m = cp.zeros_like(th_new)

        inv_dt = np.float32(1.0 / self.dt)
        a_thm_after = a_rt * rho + a_rate_m * inv_dt
        a_rho = a_rt * th_new * coeff
        a_tmb = -a_rate_m * inv_dt
        a_th = a_thm_after * coeff

        xs = cp.asarray(xbar["scalars"], dtype=cp.float32)
        a_q_out: Dict[str, cp.ndarray] = {}
        for i, n in enumerate(self.scalar_names):
            if n in species:
                a_q_out[n] = xs[i].copy()
        a_q_out["qv"] = a_q_out["qv"] + cp.where(mask, a_thm_after * th_new * rvord, np.float32(0.0))

        back = self.phase2.ad(rec, a_th, a_q_out, None)
        del rec
        self.phase2.release()

        eng.add_grad(in_arrs["rho"], cp.asarray(xbar["rho"], dtype=cp.float32) + a_rho)
        eng.add_grad(in_arrs["rho_u"], cp.asarray(xbar["rho_u"], dtype=cp.float32))
        eng.add_grad(in_arrs["rho_w"], cp.asarray(xbar["rho_w"], dtype=cp.float32))
        sc = in_arrs["scalars"]
        for i, n in enumerate(self.scalar_names):
            if n not in species:
                eng.add_grad(sc[i], xs[i])
        for n, v in species.items():
            eng.add_grad(v, cp.asarray(back["species"][n], dtype=cp.float32))
        eng.add_grad(prepared.th_p, cp.asarray(back["theta"], dtype=cp.float32))
        eng.add_grad(prepared.pres_p, cp.asarray(back["pressure"], dtype=cp.float32))
        eng.add_grad(prepared.z_p, cp.asarray(back["z_interface"], dtype=cp.float32))
        eng.add_grad(prepared.w_p, cp.asarray(back["w_interface"], dtype=cp.float32))
        eng.add_grad(theta_m_before, a_tmb)
        eng.reverse_all()
        self._record_engine_stats(eng)

        xbar_mid = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32).copy()
                if eng.grad_view(in_handles[key], create=False) is not None
                else cp.zeros(in_arrs[key].shape, dtype=cp.float32)
            )
            for key in PROG_KEYS
        }
        eng.reset_step()
        return xbar_mid

    def _dynamics_ad_step(
        self,
        pre_snap: Mapping[str, np.ndarray],
        diabatic_host: Optional[np.ndarray],
        xbar_after: Mapping[str, cp.ndarray],
    ) -> Tuple[Dict[str, cp.ndarray], Optional[cp.ndarray]]:
        self._restore_state_gpu(pre_snap, rebuild_saved=True)
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=False)
        in_handles = eng.protect_state(in_arrs)
        diabatic_d = cp.asarray(diabatic_host, dtype=cp.float32) if (diabatic_host is not None and self.use_lagged_heating) else None
        diab_handle = eng.protect_state({"diab": diabatic_d})["diab"] if diabatic_d is not None else None

        with _eng_mod.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            self._step_dynamics_only(diabatic_d)
            eng.active = False
        self._record_engine_stats(eng)

        out_arrs = _eng_mod.dycore_state_arrays(self.dycore, include_saved=True)
        for key in PROG_KEYS:
            if key in out_arrs:
                eng.add_grad(out_arrs[key], cp.asarray(xbar_after[key], dtype=cp.float32))
        eng.reverse_all()
        self._record_engine_stats(eng)

        xbar_prev = {
            key: (
                eng.grad_view(in_handles[key], create=False).astype(cp.float32).copy()
                if eng.grad_view(in_handles[key], create=False) is not None
                else cp.zeros(in_arrs[key].shape, dtype=cp.float32)
            )
            for key in PROG_KEYS
        }
        a_rate = None
        if diab_handle is not None:
            g = eng.grad_view(diab_handle, create=False)
            if g is not None:
                a_rate = g.astype(cp.float32).copy()
        eng.reset_step()
        return xbar_prev, a_rate

    def adjoint_trajectory(
        self,
        traj: Mapping[str, Any],
        obs_cotangents_by_step: Mapping[int, Dict[str, cp.ndarray]],
    ) -> Dict[str, cp.ndarray]:
        """Exact reverse sweep injecting obs_cotangents_by_step[k] at every observation time k."""
        t0 = time.perf_counter()
        n_steps = int(traj["n_steps"])
        pre_snaps = traj["pre_snaps"]
        mid_snaps = traj["mid_snaps"]
        lagged_rates = traj["lagged_rates"]

        xbar = {
            "rho": cp.zeros((self.nz, self.n_cells_pad), dtype=cp.float32),
            "rho_theta": cp.zeros((self.nz, self.n_cells_pad), dtype=cp.float32),
            "rho_u": cp.zeros((self.nz, self.n_edges_pad), dtype=cp.float32),
            "rho_w": cp.zeros((self.nz + 1, self.n_cells_pad), dtype=cp.float32),
            "scalars": cp.zeros((self.n_scalars, self.nz, self.n_cells_pad), dtype=cp.float32),
        }
        a_rate: Optional[cp.ndarray] = None

        for k in range(n_steps - 1, -1, -1):
            step_t = k + 1
            if step_t in obs_cotangents_by_step:
                c_t = obs_cotangents_by_step[step_t]
                for key in PROG_KEYS:
                    if key in c_t and c_t[key] is not None:
                        xbar[key] += c_t[key]
            xbar = self.mask_cotangent_lbc(xbar)

            if self.use_tempo:
                xbar_mid = self._phase2_ad_step(mid_snaps[k], xbar, a_rate)
            else:
                xbar_mid = xbar

            xbar, a_rate = self._dynamics_ad_step(pre_snaps[k], lagged_rates[k], xbar_mid)

        if 0 in obs_cotangents_by_step:
            c0 = obs_cotangents_by_step[0]
            for key in PROG_KEYS:
                if key in c0 and c0[key] is not None:
                    xbar[key] += c0[key]
        xbar = self.mask_cotangent_lbc(xbar)

        dt_wall = time.perf_counter() - t0
        self.metrics["ad_steps"] += n_steps
        self.metrics["ad_wall_s"] += dt_wall
        return xbar

    def close(self) -> None:
        if self._ad_engine is not None:
            self._ad_engine.close()
            self._ad_engine = None
        if self.phase2 is not None:
            self.phase2.release()
        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()
