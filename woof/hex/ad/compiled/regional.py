# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL: the compiled reverse of a regional, moist MPAS step (``--compiled-model regional-moist``; opt-in,
off by default; nothing in the forecast imports this module).

What the model is, plainly:

* the v841 split-explicit dynamical core (RK3 with acoustic substeps, monotonic scalar transport) on a limited-area
  mesh, with the eight TEMPO scalars ``qv qc qr qi qs qg ni nr`` carried as transported scalars;
* microphysics after each dynamics step: TEMPO v3.2.5 **as the woof engine's GFS v17 profile runs it**
  (``woof.ad.tempo_gfs.phase2.TempoPhase2`` with the analytical binary32 twin). This is not the RRFS-fork TEMPO
  of hrrrv5's forecast: it is TEMPO v3.2.5 with GFS v17 settings;
* the microphysics heating handed to the next dynamics step as a lagged potential-temperature tendency
  (``woof.hex.lagged_heating_v841``);
* the lateral-boundary zone (every cell and edge with ``bdyMaskCell`` / ``bdyMaskEdge`` > 0, the specified AND the
  relaxation rows) is HELD at the driving data after every step: overwritten with the driving states, linearly
  interpolated in time, and its cotangent set to zero. This is not MPAS's relaxation zone, which blends the
  forecast toward the driving data over several rows; here the whole zone is clamped;
* no boundary layer, surface layer, land, radiation or convection: those processes are absent from the model.

The forward that is differentiated is this model's own forward (:meth:`RegionalMoistCompiledModel.forward_trajectory`),
not ``woof hex forecast``. Its reverse replays one step at a time from stored step-start states: each dynamics step
is recorded with hex's compiled dynamical-core rules (:class:`woof.hex.ad.compiled.card_tape.CardTapeStepEngine`) and
each TEMPO call is reversed by the engine's twin, so the card holds one step's tape. binary32 throughout.

The derivative follows the branch the forward took at every switch (the transport limiter, TEMPO's thresholds, the
clamps at zero); it is not smoothed.
"""
from __future__ import annotations

import contextlib
import gc
import os
import time
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import cupy as cp
import numpy as np

PROG_KEYS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
TEMPO_SCALARS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")

#: the dynamics settings of the model (MPAS v8.4.1 regional defaults as hrrrv5 sets them for the dynamical core;
#: written into every receipt)
DYNAMICS = dict(
    config_time_integration_order=2,
    config_number_of_sub_steps=4,
    config_dynamics_split_steps=3,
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

#: what the model covers, for the door's lines and receipts
COVERS = ("the regional moist step: the v841 dynamical core on a limited-area mesh with its whole lateral-boundary "
          "zone held at the driving states (clamped, cotangent zero; not MPAS's relaxation zone), the eight TEMPO "
          "scalars transported, and TEMPO v3.2.5 with GFS v17 settings (the woof engine's twin, not hrrrv5's "
          "RRFS-fork TEMPO) after each step, its heating lagged one step; no boundary layer, land, radiation or "
          "convection; binary32")


@contextlib.contextmanager
def _env(name: str, value: str) -> Iterator[None]:
    old = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def _tempo_scheme_row(scalar_names: Sequence[str]) -> str:
    from .. import external_tendency as ET
    return ET._ensure_gfs_v17_species_row(tuple(scalar_names))


def interior_masks(bdy_mask_cell: np.ndarray, bdy_mask_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cell_keep, edge_keep): 1 on interior cells / edges, 0 on the lateral-boundary zone and on the padded slot
    (one past the mesh) the regional kernels write into. float32, lengths nCells+1 and nEdges+1."""
    cell_keep = np.zeros((bdy_mask_cell.size + 1,), dtype=np.float32)
    cell_keep[:-1] = (np.asarray(bdy_mask_cell) == 0).astype(np.float32)
    edge_keep = np.zeros((bdy_mask_edge.size + 1,), dtype=np.float32)
    edge_keep[:-1] = (np.asarray(bdy_mask_edge) == 0).astype(np.float32)
    return cell_keep, edge_keep


def interpolation_weights(times: Sequence[float], t: float) -> list[tuple[int, float]]:
    """[(index, weight)] of the driving states at time ``t`` (seconds from the window start): linear between the two
    that bracket it, the first (last) one before (after) the series."""
    ts = [float(x) for x in times]
    if len(ts) == 1 or t <= ts[0]:
        return [(0, 1.0)]
    if t >= ts[-1]:
        return [(len(ts) - 1, 1.0)]
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1]:
            a = (t - ts[i]) / max(1e-6, ts[i + 1] - ts[i])
            return [(i, 1.0 - a), (i + 1, a)]
    raise ValueError(f"time {t} is not inside the driving series {ts}")


class RegionalMoistCompiledModel:
    """Forward and compiled reverse of the regional moist step on one card (binary32).

    grid_nc, init_nc: the limited-area mesh and the regional init file (the mesh, levels, terrain and reference
    state are read from init_nc). start_nc: the state at the window start (init_nc itself, or a history file of
    the same mesh). boundary_series: [(seconds from the window start, file)] of the driving states the boundary
    zone is held at (history or init files of the same mesh); one entry holds the zone fixed."""

    def __init__(self, grid_nc: Path, init_nc: Path, start_nc: Path, *, dt: float,
                 boundary_series: Sequence[tuple[float, Path]] | None = None,
                 max_vram_bytes: int = 30 * 1024**3, use_tempo: bool = True, lagged_heating: bool = True,
                 pinned_snapshots: bool = True, host_snapshots: bool = False,
                 grad_precision: str = "f32", dycore_kernels: str = "stock") -> None:
        import netCDF4 as nc
        from ...config_v841 import V841DryDycoreConfig, V841MpasColumnPhysicsConfig
        from ...cuda_driver import CudaDryDycoreDriver, V841ReferenceWindProfiles
        from ...cuda_physics_prep_v841 import CudaMpasToPhysGeometryV841
        from ...cuda_physics_v841 import CudaPhysicsGeometryV841
        from ...cuda_regional_forecast_v841 import (PaddedRegionalHostMesh, build_regional_device_atmosphere,
                                                    derive_regional_masks, regional_padded_advection_coefficients,
                                                    regional_padded_context_v841)
        from ...cuda_transport import CudaAdvectionCoefficients
        from ...damping_v841 import build_v841_vertical_velocity_damping
        from ...driver import (DryReferenceState, DrySavedDiagnostics, TerrainMetrics, load_mpas_initial_state,
                               load_mpas_vertical_grid)
        from ...mesh import Mesh
        from ...offcentering_v841 import build_v841_acoustic_offcentering
        from ...rust_geometry import derived_geometry
        from ...state import PrognosticState
        from ...transport import build_advection_coefficients
        from . import engine as E
        from .kernels import mpas_dycore_ad, mpas_v841_fast_gather as fg

        t0 = time.perf_counter()
        self.grid_nc, self.init_nc, self.start_nc = Path(grid_nc), Path(init_nc), Path(start_nc)
        self.dt = float(dt)
        self.use_tempo = bool(use_tempo)
        self.lagged_heating = bool(lagged_heating and use_tempo)
        self.scalar_names = TEMPO_SCALARS
        self.n_scalars = len(self.scalar_names)
        self.max_vram_bytes = int(max_vram_bytes)
        #: the type one step's reverse accumulates its gradients in (f32: the gather reverses' atomic additions in
        #: binary32, whose order varies from run to run; f64: in binary64); the step's result is binary32 either way
        self.grad_precision = str(grad_precision)
        #: the dynamics reverse's kernels (--compiled-dycore-kernels): "stock", the gather reverses; "hoisted"
        #: (EXPERIMENTAL), the level-hoisted binary32 reverses of ten of them (needs grad_precision f32)
        if dycore_kernels not in E.DYCORE_KERNELS:
            raise ValueError(f"dycore_kernels {dycore_kernels!r}: one of {', '.join(E.DYCORE_KERNELS)}")
        if dycore_kernels == "hoisted" and self.grad_precision != "f32":
            # THE BREAKAGE THIS PREVENTS: the hoisted reverses add into binary32 gradients; the step engine would
            # refuse them only after the forward window had run
            raise ValueError("dycore_kernels 'hoisted' needs grad_precision f32 (the hoisted reverses are binary32)")
        self.dycore_kernels = str(dycore_kernels)
        self._load_initial_state = load_mpas_initial_state

        with nc.Dataset(str(self.grid_nc), "r") as ds_g, nc.Dataset(str(self.init_nc), "r") as ds_i:
            ds_i.set_auto_maskandscale(False)
            required = {"fEdge", "fVertex", "deriv_two", "coeffs_reconstruct", "cellTangentPlane"}
            needs = required | {"bdyMaskCell", "bdyMaskEdge"}
            if float(getattr(ds_i, "sphere_radius", 0.0)) < 1000.0 or not needs.issubset(ds_i.variables):
                raise ValueError(f"{self.init_nc}: not an Earth-scaled regional MPAS init file (it needs "
                                 f"{', '.join(sorted(needs))})")
            keep = set(ds_g.variables) | required
            mesh = Mesh.from_netcdf(self.init_nc, exclude_variables=frozenset(set(ds_i.variables) - keep))
            self.bdy_mask_cell = np.asarray(ds_i["bdyMaskCell"][:], dtype=np.int32)
            self.bdy_mask_edge = np.asarray(ds_i["bdyMaskEdge"][:], dtype=np.int32)
            self.lat_cell = np.degrees(np.asarray(ds_i["latCell"][:], dtype=np.float64))
            self.lon_cell = ((np.degrees(np.asarray(ds_i["lonCell"][:], dtype=np.float64)) + 180.0) % 360.0) - 180.0
        if not (self.bdy_mask_cell > 0).any():
            raise ValueError(f"{self.init_nc}: bdyMaskCell is zero everywhere: not a limited-area mesh")
        for k, v in derived_geometry(mesh).items():
            mesh.arrays.setdefault(k, v)
        for k in ("defc_a", "defc_b"):
            mesh.arrays.setdefault(k, np.zeros((mesh.n_cells, mesh.max_edges), dtype=np.float32))
        self.mesh = mesh
        self.n_cells, self.n_edges, self.n_vertices = int(mesh.n_cells), int(mesh.n_edges), int(mesh.n_vertices)
        self.n_cells_pad, self.n_edges_pad = self.n_cells + 1, self.n_edges + 1

        native = load_mpas_vertical_grid(self.init_nc, mesh, allow_regional_sentinels=True)
        self.vertical, self.terrain = native.vertical_grid, native.terrain_metrics
        self.nz = int(self.vertical.zz.shape[0])

        st0, ref0 = load_mpas_initial_state(
            self.start_nc, mesh, self.vertical, reference_path=self.init_nc, terrain_metrics=self.terrain,
            scalar_names=self.scalar_names, cold_start=(self.start_nc.resolve() == self.init_nc.resolve()),
            allow_regional_sentinels=True)
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)   # noqa: E731
        self.ref_f32 = DryReferenceState(rho_base=f32(ref0.rho_base), rho_theta_base=f32(ref0.rho_theta_base),
                                         pressure_base=f32(ref0.pressure_base), exner_base=f32(ref0.exner_base))
        self.state0_host = self._host_state(st0)

        self.obs_cache = E.ObservingKernelCache()
        cfg_kw = dict(config_dt=self.dt, **DYNAMICS)
        if self.use_tempo:
            # no radiation runs in this model; its cadence only has to be a whole number of steps for the config
            radt = self.dt * max(1, round(900.0 / self.dt))
            self.cfg: Any = V841MpasColumnPhysicsConfig(
                config_microp_scheme=_tempo_scheme_row(self.scalar_names), config_radt_seconds=radt,
                config_bldt_seconds=self.dt, config_cudt_seconds=self.dt, **cfg_kw)
        else:
            self.cfg = V841DryDycoreConfig(**cfg_kw)

        self.padded_mesh = PaddedRegionalHostMesh(mesh, derive_regional_masks(mesh, np.dtype(np.float32)))
        offc = build_v841_acoustic_offcentering(
            np.asarray(self.vertical.rdzw), minimum=self.cfg.config_epssm_minimum,
            maximum=self.cfg.config_epssm_maximum, transition_bottom_z=self.cfg.config_epssm_transition_bottom_z,
            transition_top_z=self.cfg.config_epssm_transition_top_z)
        dss = build_v841_vertical_velocity_damping(np.asarray(self.vertical.zgrid), xnutr=self.cfg.config_xnutr,
                                                   damping_start_z=self.cfg.config_zd)

        class _VertWithDamping:
            def __init__(self, v, d):
                self._v, self._d = v, d

            def __getattr__(self, k: str) -> Any:
                return self._d if k == "dss" else getattr(self._v, k)

        vert_f32 = type(self.vertical)(**{
            f: f32(getattr(self.vertical, f)) if isinstance(getattr(self.vertical, f), np.ndarray)
            else getattr(self.vertical, f) for f in self.vertical.__dataclass_fields__})
        terrain_f32 = TerrainMetrics(zb_cell=f32(self.terrain.zb_cell), zb3_cell=f32(self.terrain.zb3_cell))
        prog = PrognosticState(time_seconds=0.0, **{k: self.state0_host[k] for k in PROG_KEYS})
        saved = DrySavedDiagnostics(**{
            k: (np.zeros((self.nz, self.n_edges), np.float32) if ("edge" in k or "normal" in k or k == "u")
                else np.zeros((self.nz + 1, self.n_cells), np.float32) if ("vertical" in k or k == "w")
                else np.zeros((self.nz, self.n_cells), np.float32))
            for k in DrySavedDiagnostics.__slots__})
        atm = build_regional_device_atmosphere(self.padded_mesh, prog, _VertWithDamping(vert_f32, f32(dss)),
                                               self.ref_f32, saved, terrain_f32)
        # the padded slot (index -1) takes column 0's geometry and state, so no kernel divides by zero there; the
        # slot is never read back (its cotangent is zero: interior_masks)
        sizes = (self.n_cells_pad, self.n_edges_pad, self.n_vertices + 1)
        for attr in dir(atm.mesh):
            if attr.startswith("_"):
                continue
            val = getattr(atm.mesh, attr)
            if isinstance(val, cp.ndarray) and val.dtype.kind == "f" and val.ndim >= 1:
                if val.shape[-1] in sizes:
                    val[..., -1] = val[..., 0]
                elif val.shape[0] in sizes:
                    val[-1] = val[0]
        for obj in (atm.vertical, atm.reference, atm.state):
            for attr in dir(obj):
                if attr.startswith("_"):
                    continue
                val = getattr(obj, attr)
                if (isinstance(val, cp.ndarray) and val.dtype.kind == "f" and val.ndim >= 1
                        and val.shape[-1] in (self.n_cells_pad, self.n_edges_pad)):
                    val[..., -1] = val[..., 0]

        ref_winds = V841ReferenceWindProfiles(u_init=np.zeros((self.nz,), np.float32),
                                              v_init=np.zeros((self.nz,), np.float32))
        ctx = regional_padded_context_v841(mesh, offc, ref_winds, n_vert_levels=self.nz)
        hcoeff = build_advection_coefficients(mesh, config_scalar_adv_order=self.cfg.config_scalar_adv_order,
                                              n_vert_levels=self.nz, source_order_v841=True,
                                              allow_regional_sentinels=True)
        dcoeff = CudaAdvectionCoefficients.from_host(
            regional_padded_advection_coefficients(hcoeff, self.padded_mesh.garbage_cell))
        self.dycore = CudaDryDycoreDriver(atm, self.cfg, dcoeff, kernel_cache=self.obs_cache, v841_context=ctx)
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

        self.phys_geom = self.prep_geom = self.phase2 = None
        if self.use_tempo:
            from .. import tempo_sweep
            from woof.ad.tempo_gfs.phase2 import TempoPhase2
            self.phys_geom = CudaPhysicsGeometryV841.from_host(self.padded_mesh)
            self.prep_geom = CudaMpasToPhysGeometryV841.from_host(self.padded_mesh)
            with _env("WOOF_GFS_V17_ANALYTICAL_AD", "1"):   # the analytical binary32 twin of TEMPO v3.2.5
                self.phase2 = tempo_sweep.install(TempoPhase2(self.nz, self.dt, tile=max(163842, self.n_cells_pad)))

        cell_keep, edge_keep = interior_masks(self.bdy_mask_cell, self.bdy_mask_edge)
        self.cell_keep_d, self.edge_keep_d = cp.asarray(cell_keep), cp.asarray(edge_keep)
        self.bdy_cell_idx_d = cp.asarray(np.flatnonzero(cell_keep == 0.0).astype(np.int32))
        self.bdy_edge_idx_d = cp.asarray(np.flatnonzero(edge_keep == 0.0).astype(np.int32))

        self._mesh_cache = fg.MeshTransposeCache()
        self._registry = mpas_dycore_ad.load_registry()
        self._engine = None
        self.boundary_times: list[float] = []
        self._boundary: list[dict[str, cp.ndarray]] = []
        self._load_boundary_series(boundary_series)

        self.pinned_snapshots = bool(pinned_snapshots)
        # Optional host storage for launch inputs above the device cache budget.
        # The physics, dynamics and their transposes always execute on the card.
        self.host_snapshots = bool(host_snapshots)
        self._zero_grid = self._zero_scalars = None
        if self.use_tempo:
            self._zero_grid = cp.zeros((self.nz, self.n_cells_pad), dtype=cp.float32)
            self._zero_scalars = {nm: self._zero_grid for nm in self.scalar_names}
        self._invalid = cp.zeros((1,), dtype=cp.int32)
        self._ring_steps = 0
        self._ring_pre: list[dict[str, np.ndarray]] = []
        self._ring_mid: list[dict[str, np.ndarray]] = []
        self._ring_rates: list[np.ndarray] = []
        self.metrics: dict[str, Any] = {
            "fast_gather_hits": 0, "rule_hits": 0, "card_snap_hits": 0, "host_snap_spills": 0,
            "kernels_without_rule": [], "forward_steps": 0, "adjoint_steps": 0, "forward_s": 0.0, "adjoint_s": 0.0,
            "build_s": round(time.perf_counter() - t0, 2),
            "tempo_twin": type(self.phase2.tw).__name__ if self.phase2 is not None else None,
            "boundary_cells": int(self.bdy_cell_idx_d.size) - 1, "boundary_edges": int(self.bdy_edge_idx_d.size) - 1,
        }
        if self.dycore_kernels != "stock":   # the default's metrics are unchanged
            self.metrics.update({"dycore_kernels": self.dycore_kernels, "hoisted_hits": 0})

    # -- states ------------------------------------------------------------------------------------------------
    def _host_state(self, st: Any) -> dict[str, np.ndarray]:
        out = {k: np.ascontiguousarray(getattr(st, k), dtype=np.float32) for k in PROG_KEYS}
        out["scalars"] = np.maximum(0.0, out["scalars"])
        out["scalars"][0] = np.maximum(1.0e-7, out["scalars"][0])   # qv floor, as the forecast's start
        return out

    def _pad(self, host: Mapping[str, np.ndarray]) -> dict[str, cp.ndarray]:
        out: dict[str, cp.ndarray] = {}
        for k in PROG_KEYS:
            arr = np.asarray(host[k], dtype=np.float32)
            n = self.n_edges_pad if k == "rho_u" else self.n_cells_pad
            pad = cp.empty(arr.shape[:-1] + (n,), dtype=cp.float32)
            pad[..., :-1] = cp.asarray(arr)
            pad[..., -1] = pad[..., 0]
            out[k] = pad
        return out

    def initial_state(self) -> dict[str, cp.ndarray]:
        """The window start as padded device arrays (a fresh copy)."""
        return self._pad(self.state0_host)

    def interior_cell_mask(self) -> np.ndarray:
        """bool over the mesh's cells: True off the lateral-boundary zone."""
        return self.bdy_mask_cell == 0

    def _load_boundary_series(self, series: Sequence[tuple[float, Path]] | None) -> None:
        bc = cp.asnumpy(self.bdy_cell_idx_d)
        be = cp.asnumpy(self.bdy_edge_idx_d)
        bc = np.where(bc < self.n_cells, bc, 0)
        be = np.where(be < self.n_edges, be, 0)

        def zone(st: Mapping[str, np.ndarray]) -> dict[str, cp.ndarray]:
            return {"rho": cp.asarray(st["rho"][:, bc]), "rho_theta": cp.asarray(st["rho_theta"][:, bc]),
                    "rho_u": cp.asarray(st["rho_u"][:, be]), "rho_w": cp.asarray(st["rho_w"][:, bc]),
                    "scalars": cp.asarray(st["scalars"][:, :, bc])}

        if not series:
            self.boundary_times, self._boundary = [0.0], [zone(self.state0_host)]
            return
        times, zones = [], []
        for t_s, p in sorted(series, key=lambda x: float(x[0])):
            p = Path(p)
            if p.resolve() == self.start_nc.resolve():
                host = self.state0_host
            else:
                st, _ = self._load_initial_state(
                    p, self.mesh, self.vertical, reference_path=self.init_nc, terrain_metrics=self.terrain,
                    scalar_names=self.scalar_names, cold_start=(p.resolve() == self.init_nc.resolve()),
                    allow_regional_sentinels=True)
                host = self._host_state(st)
            times.append(float(t_s))
            zones.append(zone(host))
        self.boundary_times, self._boundary = times, zones

    def _clamp_boundary(self, t: float) -> None:
        st = self.dycore.atmosphere.state
        w = interpolation_weights(self.boundary_times, t)
        for k in PROG_KEYS:
            val = None
            for i, a in w:
                term = self._boundary[i][k] if a == 1.0 else np.float32(a) * self._boundary[i][k]
                val = term if val is None else val + term
            dst = getattr(st, k)
            if k == "rho_u":
                dst[:, self.bdy_edge_idx_d] = val
            elif k == "scalars":
                dst[:, :, self.bdy_cell_idx_d] = val
            else:
                dst[:, self.bdy_cell_idx_d] = val

    def mask_boundary_cotangent(self, xbar: Mapping[str, cp.ndarray]) -> dict[str, cp.ndarray]:
        """The cotangent with the lateral-boundary zone (and the padded slot) set to zero: the zone is held."""
        c, e = self.cell_keep_d, self.edge_keep_d
        return {"rho": xbar["rho"] * c[None, :], "rho_theta": xbar["rho_theta"] * c[None, :],
                "rho_u": xbar["rho_u"] * e[None, :], "rho_w": xbar["rho_w"] * c[None, :],
                "scalars": xbar["scalars"] * c[None, None, :]}

    def _restore(self, snap: Mapping[str, Any], t: float, *, rebuild_saved: bool) -> None:
        st = self.dycore.atmosphere.state
        for k in PROG_KEYS:
            v, dst = snap[k], getattr(st, k)
            if isinstance(v, cp.ndarray):
                dst[...] = v
            else:
                dst.set(v)
        st.time_seconds = float(t)
        if rebuild_saved:
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()

    def _ensure_ring(self, n_steps: int) -> None:
        if not self.pinned_snapshots or self._ring_steps >= n_steps:
            return
        import cupyx
        st = self.dycore.atmosphere.state
        shapes = {k: tuple(getattr(st, k).shape) for k in PROG_KEYS}
        self._ring_pre = [{k: cupyx.empty_pinned(shapes[k], dtype=np.float32) for k in PROG_KEYS}
                          for _ in range(n_steps)]
        self._ring_mid = [{k: cupyx.empty_pinned(shapes[k], dtype=np.float32) for k in PROG_KEYS}
                          for _ in range(n_steps)] if self.use_tempo else []
        self._ring_rates = [cupyx.empty_pinned(shapes["rho"], dtype=np.float32) for _ in range(n_steps)]
        self._ring_steps = n_steps

    def _snapshot(self, ring: list[dict[str, np.ndarray]] | None, k: int) -> dict[str, np.ndarray]:
        st = self.dycore.atmosphere.state
        if ring is None:
            return {key: cp.asnumpy(getattr(st, key)) for key in PROG_KEYS}
        for key in PROG_KEYS:
            getattr(st, key).get(out=ring[k][key])
        return ring[k]

    # -- the forward -------------------------------------------------------------------------------------------
    def _step_dynamics(self, diabatic: cp.ndarray | None) -> None:
        from ...cuda_physics_v841 import (CudaPhaseOneExecutionProvenanceV841, CudaRawColumnPhysicsV841,
                                          couple_raw_column_physics_v841)
        if not self.use_tempo:
            self.dycore.atmosphere = self.dycore.step_device().atmosphere
            return
        start = self.dycore.atmosphere.state
        raw = CudaRawColumnPhysicsV841(
            du=self._zero_grid, dv=self._zero_grid, dtheta=self._zero_grid, dscalars=self._zero_scalars,
            time_seconds=float(start.time_seconds),
            execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
            scalar_names=self.scalar_names)
        edge = self.dycore.horizontal.recover_edge_fields(start.rho, start.rho_u)
        held = couple_raw_column_physics_v841(raw, state=start, scalar_names=self.scalar_names,
                                              geometry=self.phys_geom, rho_edge=edge.rho_edge,
                                              kernel_cache=self.obs_cache)
        if diabatic is not None and self.lagged_heating:
            held = _dc_replace(held, diabatic_theta=diabatic)
        self.dycore.atmosphere = self.dycore.step_device_with_physics(held).atmosphere
        self.dycore._pending_v841_physics_candidate = None

    def _tempo_inputs(self):
        from woof.ad.tempo_gfs.phase2 import SPECIES
        from ...cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841
        from ...cuda_physics_v841 import clamp_wsm6_scalars_in_place_v841
        atm = self.dycore.atmosphere
        clamp_wsm6_scalars_in_place_v841(atm.state.scalars, scalar_names=self.scalar_names,
                                         kernel_cache=self.obs_cache)
        theta_m_before = atm.saved.theta_m
        prepared = prepare_mpas_to_phys_cuda_v841(atm, scalar_names=self.scalar_names, geometry=self.prep_geom,
                                                  kernel_cache=self.obs_cache, post_rk_wsm6=True, phase2_only=True)
        view = prepared.wsm6_input_view()
        return prepared, {k: view.species[k] for k in SPECIES}, theta_m_before

    def _tempo_commit(self, prepared: Any, species: dict[str, cp.ndarray], theta_m_before: cp.ndarray) -> cp.ndarray:
        from ...cuda_physics_v841 import RV_OVER_RD_F32, _launch
        from ...lagged_heating_v841 import lagged_theta_m_rate
        st = self.dycore.atmosphere.state
        rate = lagged_theta_m_rate(theta_m_before=theta_m_before, theta_after=prepared.th_p,
                                   qv_after=species["qv"], dt=float(self.dt), rvord=RV_OVER_RD_F32,
                                   kernel_cache=self.obs_cache)
        count = int(st.rho.size)
        names = tuple(self.scalar_names)
        water = cp.asarray(np.asarray([int(species[n].data.ptr) if n in species else int(st.scalars[i].data.ptr)
                                       for i, n in enumerate(names)], dtype=np.uint64))
        radius = cp.zeros((1,), dtype=cp.uint64)
        cand_rt, cand_sc = cp.empty_like(st.rho_theta), cp.empty_like(st.scalars)
        _launch(self.obs_cache, "recover_wsm6_v841_f32", count,
                (np.int32(count), np.int32(len(names)), np.int32(0), RV_OVER_RD_F32, st.rho, prepared.th_p, water,
                 radius, cand_rt, cand_sc, self._invalid))
        _launch(self.obs_cache, "commit_wsm6_state_v841_f32", count,
                (np.int32(count), np.int32(len(names)), cand_rt, cand_sc, st.rho_theta, st.scalars))
        return rate

    def _tempo_forward(self) -> cp.ndarray:
        prepared, species, theta_m_before = self._tempo_inputs()
        theta_m_before = theta_m_before.copy()
        rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        prepared.th_p[...] = rec["theta"]
        for k, v in species.items():
            v[...] = rec["species"][k]
        rate = self._tempo_commit(prepared, species, theta_m_before)
        del rec
        self.phase2.release()
        return rate

    def forward_trajectory(self, x0: Mapping[str, cp.ndarray], n_steps: int, *,
                           on_step: Callable[[int, dict[str, cp.ndarray]], None] | None = None,
                           store_for_adjoint: bool = True, start_step: int = 0,
                           initial_heating=None, carry_heating: bool = False) -> dict[str, Any]:
        """The model's forward over ``n_steps`` from ``x0`` (padded device arrays). With store_for_adjoint the
        step-start (and post-dynamics) states and the lagged heating are kept on the host for the reverse."""
        t0 = time.perf_counter()
        self._invalid.fill(0)
        if store_for_adjoint:
            self._ensure_ring(n_steps)
        pre_ring = self._ring_pre if (store_for_adjoint and self.pinned_snapshots) else None
        mid_ring = self._ring_mid if (store_for_adjoint and self.pinned_snapshots and self.use_tempo) else None
        self._restore(x0, start_step * self.dt, rebuild_saved=False)
        self._clamp_boundary(start_step * self.dt)
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        pre, mid, rates = [], [], []
        if on_step is not None:
            on_step(0, {k: getattr(self.dycore.atmosphere.state, k) for k in PROG_KEYS})
        diabatic = initial_heating
        for k in range(n_steps):
            step = start_step + k
            if store_for_adjoint:
                pre.append(self._snapshot(pre_ring, k))
                if diabatic is not None:
                    if self.pinned_snapshots:
                        diabatic.get(out=self._ring_rates[k])
                        rates.append(self._ring_rates[k])
                    else:
                        rates.append(cp.asnumpy(diabatic))
                else:
                    rates.append(None)
            self.dycore.atmosphere.state.time_seconds = step * self.dt
            self._step_dynamics(diabatic)
            diabatic = None
            if self.use_tempo:
                if store_for_adjoint:
                    mid.append(self._snapshot(mid_ring, k))
                rate = self._tempo_forward()
                if self.lagged_heating:
                    diabatic = rate * self.cell_keep_d[None, :]
            self._clamp_boundary((step + 1) * self.dt)
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            if on_step is not None:
                on_step(k + 1, {kk: getattr(self.dycore.atmosphere.state, kk) for kk in PROG_KEYS})
        if int(self._invalid.get()[0]) != 0:
            raise FloatingPointError("regional moist forward: the TEMPO state recovery produced an invalid "
                                     "(negative or non-finite) state")
        end = {k: getattr(self.dycore.atmosphere.state, k).copy() for k in PROG_KEYS}
        cp.cuda.Stream.null.synchronize()
        wall = time.perf_counter() - t0
        self.metrics["forward_steps"] += n_steps
        self.metrics["forward_s"] += wall
        result = {"endpoint": end, "n_steps": n_steps, "pre": pre, "mid": mid, "rates": rates, "wall_s": wall}

        if carry_heating:
            result.update(start_step=start_step, final_heating=diabatic)
        return result

    # -- the reverse -------------------------------------------------------------------------------------------
    def _get_engine(self):
        from .card_tape import CardTapeStepEngine
        if self._engine is None:
            m = self.dycore.atmosphere.mesh
            self._engine = CardTapeStepEngine(
                registry=self._registry, mesh_cache=self._mesh_cache, use_fast_gather=True,
                max_vram_bytes=self.max_vram_bytes, cells_on_edge=m.cells_on_edge, edges_on_cell=m.edges_on_cell,
                n_edges_on_cell=m.n_edges_on_cell, max_edges=int(m.edges_on_cell.shape[1]),
                edges_on_vertex=m.edges_on_vertex, vertex_degree=int(m.edges_on_vertex.shape[1]),
                offload_intermediates=True, strict_card=not self.host_snapshots, card_cache_frac=0.94, precision="f32",
                grad_precision=self.grad_precision, pointer_tables=True, dycore_kernels=self.dycore_kernels)
        else:
            self._engine.reset_step()
        return self._engine

    def _mark_static(self, eng) -> None:
        eng.mark_dycore_static(self.dycore)
        for arr in (getattr(self.phys_geom, "cells_on_edge", None), getattr(self.phys_geom, "east_cell", None),
                    getattr(self.phys_geom, "north_cell", None), getattr(self.phys_geom, "edge_normal_vectors", None),
                    self._zero_grid):
            if arr is not None:
                eng.mark_static(arr)

    def _account(self, eng, *, counts: bool = True) -> None:
        """After a recording (counts=False) or a reverse: a launch with no compiled rule stops the sweep by name."""
        if counts:
            self.metrics["fast_gather_hits"] += int(eng.fast_gather_hits)
            self.metrics["rule_hits"] += int(eng.wengert_hits)
            self.metrics["card_snap_hits"] += int(eng.card_snap_hits)
            self.metrics["host_snap_spills"] += int(eng.host_snap_spills)
            if self.dycore_kernels != "stock":
                self.metrics["hoisted_hits"] += int(eng.hoisted_hits)
        # the two launches of the shared physics prep that only validate (an integer flag) or fill a sounding the
        # TEMPO twin does not read
        missing = sorted(set(eng.unhandled_kernels) - {"validate_prep_v841_f32", "prep_noahmp_sounding_v841_f32"})
        if missing:
            for nm in missing:
                if nm not in self.metrics["kernels_without_rule"]:
                    self.metrics["kernels_without_rule"].append(nm)
            raise RuntimeError(f"regional moist reverse: kernels without a compiled rule: {', '.join(missing)}")

    def _grads(self, eng, handles, arrays) -> dict[str, cp.ndarray]:
        out = {}
        for key in PROG_KEYS:
            g = eng.grad_view(handles[key], create=False)
            out[key] = g.astype(cp.float32).copy() if g is not None else cp.zeros(arrays[key].shape, cp.float32)
        return out

    def _tempo_reverse(self, mid: Mapping[str, np.ndarray], t: float, xbar: Mapping[str, cp.ndarray],
                       a_rate: cp.ndarray | None) -> dict[str, cp.ndarray]:
        from ...cuda_physics_v841 import RV_OVER_RD_F32
        from . import engine as E
        self._restore(mid, t, rebuild_saved=False)
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
        handles = eng.protect_state(in_arrs)
        with E.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            prepared, species, theta_m_before = self._tempo_inputs()
            eng.active = False
        self._account(eng, counts=False)

        rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        th_new = rec["theta"].astype(cp.float32)
        qv_new = rec["species"]["qv"]
        wet = ~cp.signbit(qv_new)
        rvord = np.float32(RV_OVER_RD_F32)
        coeff = np.float32(1.0) + rvord * cp.where(wet, qv_new, np.float32(0.0))
        rho = self.dycore.atmosphere.state.rho
        a_rt = cp.asarray(xbar["rho_theta"], dtype=cp.float32)
        a_rate_m = (cp.asarray(a_rate, dtype=cp.float32) * self.cell_keep_d[None, :]
                    if (a_rate is not None and self.lagged_heating) else cp.zeros_like(th_new))
        inv_dt = np.float32(1.0 / self.dt)
        # rho_theta = rho * theta * (1 + rvord qv) (the commit) and rate = (theta_m_after - theta_m_before) / dt
        a_thm_after = a_rt * rho + a_rate_m * inv_dt
        a_rho = a_rt * th_new * coeff
        a_tmb = -a_rate_m * inv_dt
        a_th = a_thm_after * coeff
        xs = cp.asarray(xbar["scalars"], dtype=cp.float32)
        a_q = {n: xs[i].copy() for i, n in enumerate(self.scalar_names) if n in species}
        a_q["qv"] = a_q["qv"] + cp.where(wet, a_thm_after * th_new * rvord, np.float32(0.0))
        back = self.phase2.ad(rec, a_th, a_q, None)
        del rec
        self.phase2.release()

        eng.add_grad(in_arrs["rho"], cp.asarray(xbar["rho"], dtype=cp.float32) + a_rho)
        eng.add_grad(in_arrs["rho_u"], cp.asarray(xbar["rho_u"], dtype=cp.float32))
        eng.add_grad(in_arrs["rho_w"], cp.asarray(xbar["rho_w"], dtype=cp.float32))
        for i, n in enumerate(self.scalar_names):
            if n not in species:
                eng.add_grad(in_arrs["scalars"][i], xs[i])
        for n, v in species.items():
            eng.add_grad(v, cp.asarray(back["species"][n], dtype=cp.float32))
        eng.add_grad(prepared.th_p, cp.asarray(back["theta"], dtype=cp.float32))
        eng.add_grad(prepared.pres_p, cp.asarray(back["pressure"], dtype=cp.float32))
        eng.add_grad(prepared.z_p, cp.asarray(back["z_interface"], dtype=cp.float32))
        eng.add_grad(prepared.w_p, cp.asarray(back["w_interface"], dtype=cp.float32))
        eng.add_grad(theta_m_before, a_tmb)
        eng.reverse_all()
        self._account(eng)
        out = self._grads(eng, handles, in_arrs)
        eng.reset_step()
        return out

    def _dynamics_reverse(self, pre: Mapping[str, np.ndarray], t: float, diabatic_host: np.ndarray | None,
                          xbar_after: Mapping[str, cp.ndarray]) -> tuple[dict[str, cp.ndarray], cp.ndarray | None]:
        from . import engine as E
        self._restore(pre, t, rebuild_saved=False)
        eng = self._get_engine()
        self._mark_static(eng)
        in_arrs = E.dycore_state_arrays(self.dycore, include_saved=False)
        handles = eng.protect_state(in_arrs)
        diabatic = (cp.asarray(diabatic_host, dtype=cp.float32)
                    if (diabatic_host is not None and self.lagged_heating) else None)
        diab_handle = eng.protect_state({"diab": diabatic})["diab"] if diabatic is not None else None
        with E.observing(self.dycore, self.obs_cache, eng):
            eng.active = True
            self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
            self._step_dynamics(diabatic)
            eng.active = False
        self._account(eng, counts=False)
        out_arrs = E.dycore_state_arrays(self.dycore, include_saved=True)
        for key in PROG_KEYS:
            eng.add_grad(out_arrs[key], cp.asarray(xbar_after[key], dtype=cp.float32))
        eng.reverse_all()
        self._account(eng)
        out = self._grads(eng, handles, in_arrs)
        a_rate = None
        if diab_handle is not None:
            g = eng.grad_view(diab_handle, create=False)
            if g is not None:
                a_rate = g.astype(cp.float32).copy()
        eng.reset_step()
        return out, a_rate

    def zero_cotangent(self) -> dict[str, cp.ndarray]:
        return {"rho": cp.zeros((self.nz, self.n_cells_pad), cp.float32),
                "rho_theta": cp.zeros((self.nz, self.n_cells_pad), cp.float32),
                "rho_u": cp.zeros((self.nz, self.n_edges_pad), cp.float32),
                "rho_w": cp.zeros((self.nz + 1, self.n_cells_pad), cp.float32),
                "scalars": cp.zeros((self.n_scalars, self.nz, self.n_cells_pad), cp.float32)}

    def adjoint_trajectory(self, traj: Mapping[str, Any],
                           cotangents_by_step: Mapping[int, Mapping[str, cp.ndarray]], *,
                           boundary_vjp=None, final_heating_grad=None, initial_heating_vjp=None) -> dict[str, cp.ndarray]:
        """The reverse sweep of ``traj`` (forward_trajectory with store_for_adjoint): ``cotangents_by_step[k]`` is
        added to the cotangent of the state after step k (k = 0: the start). Returns the gradient with respect to
        the window start, zero on the lateral-boundary zone."""
        t0 = time.perf_counter()
        n = int(traj["n_steps"])
        xbar = self.zero_cotangent()
        a_rate = final_heating_grad
        offset = traj.get("start_step", 0)
        for k in range(n - 1, -1, -1):
            step = offset + k
            c_t = cotangents_by_step.get(k + 1)
            if c_t:
                for key in PROG_KEYS:
                    if c_t.get(key) is not None:
                        xbar[key] += c_t[key]
            if boundary_vjp is not None:
                boundary_vjp(step + 1, xbar)
            xbar = self.mask_boundary_cotangent(xbar)
            xmid = self._tempo_reverse(traj["mid"][k], (step + 1) * self.dt, xbar, a_rate) if self.use_tempo else xbar
            xbar, a_rate = self._dynamics_reverse(traj["pre"][k], step * self.dt, traj["rates"][k], xmid)
        c0 = cotangents_by_step.get(0)
        if c0:
            for key in PROG_KEYS:
                if c0.get(key) is not None:
                    xbar[key] += c0[key]
        if boundary_vjp is not None:
            boundary_vjp(offset, xbar)
        if initial_heating_vjp is not None:
            initial_heating_vjp(a_rate)
        xbar = self.mask_boundary_cotangent(xbar)
        cp.cuda.Stream.null.synchronize()
        self.metrics["adjoint_steps"] += n
        self.metrics["adjoint_s"] += time.perf_counter() - t0
        return xbar

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        if self.phase2 is not None:
            # a phase two with close() (--compiled-tempo zero-tape keeps its scratch between steps, and its
            # release() leaves it by design) gives its memory back here; the generated one releases as before
            closer = getattr(self.phase2, "close", None)
            (closer if callable(closer) else self.phase2.release)()
        self._ring_pre.clear()
        self._ring_mid.clear()
        self._ring_rates.clear()
        self._ring_steps = 0
        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()
