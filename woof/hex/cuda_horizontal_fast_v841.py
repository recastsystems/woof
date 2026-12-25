"""Opt-in fast MPAS-A v8.4.1 horizontal operator methods (bound only when fast_dycore_enabled()).

Leaves ``woof.hex.cuda_horizontal_v841`` byte-unchanged so the regional kernel-set
digest and frozen execution sources remain untouched.
"""
from __future__ import annotations

import os
import types
from typing import Any

import numpy as np

from .cuda_horizontal_v841 import (
    CudaDryMixingTendencies,
    CudaSolveDiagnostics,
    retain_pv_diagnostics,
)

def mass_flux_divergence(self, rho_u: Any) -> Any:
    from .turbo_controls import fast_dycore_enabled as _fast_mdiv
    if _fast_mdiv():
        from .cuda_dycore_fast_v841 import get_cached_mass_divergence
        hit = get_cached_mass_divergence(self, rho_u)
        if hit is not None:
            return hit
    rho_u = self._edge_field("rho_u", rho_u)
    out = self.cp.empty((self.nlev, self.ncells), dtype=self.cp.float32)
    arguments = (
        rho_u,
        self.mesh.edges_on_cell,
        self.mesh.n_edges_on_cell,
        self.mesh.cells_on_edge,
        self.mesh.dv_edge,
        self.v841.inv_area_cell,
        np.int32(self.nlev),
        np.int32(self.ncells),
        np.int32(self.nedges),
        np.int32(self.max_edges),
    )
    self._launch_cell_chunked("mass_flux_divergence_chunk_v841_f32",
                              "mass_flux_divergence_v841_f32", arguments, (out,))
    return out


def solve_diagnostics(
    self,
    rho: Any,
    rho_u: Any,
    *,
    dt: float,
    apvm_upwinding: float = 0.0,
    normal_velocity: Any | None = None,
    cached_tangential_velocity: Any | None = None,
    rk_step: int | None = 3,
) -> CudaSolveDiagnostics:
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.isfinite(apvm_upwinding) or apvm_upwinding < 0.0:
        raise ValueError("apvm_upwinding must be finite and non-negative")
    from .turbo_controls import fast_dycore_enabled as _fast_diag
    if _fast_diag() and normal_velocity is not None and not retain_pv_diagnostics():
        from .cuda_dycore_fast_v841 import launch_solve_diagnostics_fast
        return launch_solve_diagnostics_fast(
            self, rho, rho_u,
            dt=dt, apvm_upwinding=apvm_upwinding,
            normal_velocity=normal_velocity,
            cached_tangential_velocity=cached_tangential_velocity,
            rk_step=rk_step,
            compute_mass_divergence=True,
        )
    cp = self.cp
    normal, rho_edge, ke_edge = self._edge_state(rho, rho_u, normal_velocity)
    reconstruct_v = rk_step is None or rk_step == 3
    if reconstruct_v:
        tangential = cp.empty_like(normal)
        tangential_arguments = (
            normal,
            self.mesh.edges_on_edge,
            self.mesh.n_edges_on_edge,
            self.mesh.weights_on_edge,
            np.int32(self.nlev),
            np.int32(self.nedges),
            np.int32(self.max_edges2),
        )
        from . import cuda_edge_hoist
        if cuda_edge_hoist.enabled(self.nedges):
            lpt = cuda_edge_hoist.levels_per_thread(
                "tangential_velocity_hoist_v841_f32", self.nedges, self.nlev,
                lambda value: self._launch_v841(
                    "tangential_velocity_hoist_v841_f32",
                    self.nedges * cuda_edge_hoist.chunks(self.nlev, value),
                    (*tangential_arguments, tangential, np.int32(value))), cp)
            self._launch_v841("tangential_velocity_hoist_v841_f32",
                              self.nedges * cuda_edge_hoist.chunks(self.nlev, lpt),
                              (*tangential_arguments, tangential, np.int32(lpt)))
            if cuda_edge_hoist.check_wanted("tangential_velocity_hoist_v841_f32", cp):
                element = cp.empty_like(tangential)
                self._launch("tangential_velocity_f32", self.nedges, (*tangential_arguments, element))
                cuda_edge_hoist.compare("tangential_velocity_hoist_v841_f32", tangential, element, cp)
        else:
            self._launch("tangential_velocity_f32", self.nedges, (*tangential_arguments, tangential))
    else:
        if cached_tangential_velocity is None:
            raise ValueError("RK1/RK2 diagnostics require cached tangential velocity")
        # Bound, not copied: every consumer of the tangential velocity in
        # this tree takes it as a const float* -- the APVM kernel, the
        # v8.4.1 mixing operator and the vertex diagnostics all read it and
        # write their own outputs -- so the RK1/RK2 reuse of the RK3 field
        # needs a reference, not a private nlev x nEdges image per stage.
        tangential = self._edge_field(
            "cached_tangential_velocity", cached_tangential_velocity
        )

    from .turbo_controls import fast_dycore_enabled as _fast_dycore_h
    vorticity = cp.empty((self.nlev, self.nvertices), dtype=cp.float32)
    ke_vertex = cp.empty_like(vorticity)
    pv_vertex = cp.empty_like(vorticity)
    self._launch_v841(
        "vertex_diagnostics_v841_f32",
        self.nlev * self.nvertices,
        (
            normal,
            ke_edge,
            self.mesh.edges_on_vertex,
            self.mesh.vertices_on_edge,
            self.mesh.dc_edge,
            self.v841.inv_area_triangle,
            self.mesh.f_vertex,
            np.int32(self.nlev),
            np.int32(self.nedges),
            np.int32(self.nvertices),
            np.int32(self.vertex_degree),
            vorticity,
            ke_vertex,
            pv_vertex,
        ),
    )
    divergence = cp.empty((self.nlev, self.ncells), dtype=cp.float32)
    kinetic_energy = cp.empty_like(divergence)
    self._launch_cell_chunked(
        "cell_diagnostics_chunk_v841_f32", "cell_diagnostics_v841_f32",
        (
            normal,
            ke_edge,
            ke_vertex,
            self.mesh.edges_on_cell,
            self.mesh.n_edges_on_cell,
            self.mesh.cells_on_edge,
            self.mesh.vertices_on_cell,
            self.mesh.cells_on_vertex,
            self.mesh.dv_edge,
            self.v841.inv_area_cell,
            self.mesh.kite_areas_on_vertex,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.nvertices),
            np.int32(self.max_edges),
            np.int32(self.vertex_degree),
        ),
        (divergence, kinetic_energy),
    )
    retain = retain_pv_diagnostics()
    if not retain:
        # The edge and vertex kinetic energies are inputs of the two
        # launches above and of nothing else; release them before the PV
        # fields are formed so the solve's own high-water drops by two
        # fields.  Stream-ordered pool reuse keeps the launches safe.
        del ke_edge, ke_vertex
    pv_edge = cp.empty_like(normal)
    self._launch(
        "pv_edge_base_f32",
        self.nedges,
        (
            pv_vertex,
            self.mesh.vertices_on_edge,
            np.int32(self.nlev),
            np.int32(self.nedges),
            np.int32(self.nvertices),
            pv_edge,
        ),
    )
    if retain:
        pv_cell = cp.zeros((self.nlev, self.ncells), dtype=cp.float32)
        grad_normal = cp.zeros_like(normal)
        grad_tangential = cp.zeros_like(normal)
    elif apvm_upwinding > 0.0:
        pv_cell = cp.zeros((self.nlev, self.ncells), dtype=cp.float32)
        from .device_memory_release import shared_card_memory
        # These outputs have no reader. Keep the native gradient values
        # in registers for pv_edge, without allocating a write-only sink.
        grad_normal = grad_tangential = (np.uint64(0) if shared_card_memory()
                                         else cp.empty_like(normal))
    else:
        pv_cell = grad_normal = grad_tangential = None
    if apvm_upwinding > 0.0:
        self._launch_cell_chunked(
            "pv_cell_chunk_v841_f32", "pv_cell_v841_f32",
            (
                pv_vertex,
                self.mesh.vertices_on_cell,
                self.mesh.n_edges_on_cell,
                self.mesh.cells_on_vertex,
                self.mesh.kite_areas_on_vertex,
                self.v841.inv_area_cell,
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.int32(self.nvertices),
                np.int32(self.max_edges),
                np.int32(self.vertex_degree),
            ),
            (pv_cell,),
        )
        scale = np.float32(apvm_upwinding) * np.float32(dt)
        _pv_args = (
            normal,
            tangential,
            pv_vertex,
            pv_cell,
            self.mesh.vertices_on_edge,
            self.mesh.cells_on_edge,
            self.v841.inv_dc_edge,
            self.v841.inv_dv_edge,
            scale,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.nvertices),
            pv_edge,
            grad_normal,
            grad_tangential,
        )
        if (_fast_dycore_h()
                or os.environ.get("WOOF_HEX_PV_APVM_HOIST", "0").strip() == "1"
                or os.environ.get("WOOF_HEX_FCT_TRACER_HOIST", "0").strip() == "1"):
            _pv_lpt = 32
            _pv_chunks = (self.nlev + _pv_lpt - 1) // _pv_lpt
            self._launch_v841("pv_apvm_hoist_v841_f32", _pv_chunks * self.nedges, (*_pv_args, np.int32(_pv_lpt)))
        else:
            self._launch_v841("pv_apvm_v841_f32", self.nlev * self.nedges, _pv_args)
    if not retain:
        # pv_edge is complete; its intermediates leave with this frame.
        pv_vertex = pv_cell = grad_normal = grad_tangential = None
    return CudaSolveDiagnostics(
        h_edge=rho_edge,
        normal_velocity=normal,
        tangential_velocity=tangential,
        vorticity=vorticity,
        divergence=divergence,
        kinetic_energy=kinetic_energy,
        pv_edge=pv_edge,
        pv_vertex=pv_vertex,
        pv_cell=pv_cell,
        grad_pv_normal=grad_normal,
        grad_pv_tangential=grad_tangential,
    )


def compute_dry_mixing_tendencies_v841(
    self,
    normal_velocity: Any,
    tangential_velocity: Any,
    vertical_velocity: Any,
    theta_m: Any,
    rho_edge: Any,
    divergence: Any,
    vorticity: Any,
    *,
    dt: float,
    config: Any | None = None,
    cam_damping_levels: int = 4,
    n_cells_solve: int | None = None,
    initial_u_tendency: Any | None = None,
    retain_scratch: bool = True,
) -> CudaDryMixingTendencies:
    """v8.4.1 2-D Smagorinsky mixing on device.

    kdiff mirrors ``smagorinsky_2d`` (mpas_atm_dissipation_models.F:
    119-204) through the ``smagorinsky_v841_f32`` kernel with the
    v8.4.1 deformation weights; the u/w/theta applications reuse the
    inherited armored filter kernels, which implement the same non-LES
    stencils as ``u_dissipation_3d`` / ``w_dissipation_3d`` /
    ``scalar_dissipation_3d_les`` (see woof.hex.mixing_v841).
    """

    from .mixing_v841 import V841MixingConfig

    cfg = V841MixingConfig() if config is None else config
    if not isinstance(cfg, V841MixingConfig):
        raise TypeError("config must be a mixing_v841.V841MixingConfig")
    cfg.validate()
    timestep = float(dt)
    if not np.isfinite(timestep) or timestep <= 0.0:
        raise ValueError("dt must be finite and positive")
    deformation = getattr(self, "_deformation_v841", None)
    if deformation is None:
        raise RuntimeError(
            "v8.4.1 deformation weights are not attached; call "
            "attach_deformation_weights_v841 first"
        )

    normal = self._edge_field("normal_velocity", normal_velocity)
    tangential = self._edge_field(
        "tangential_velocity", tangential_velocity
    )
    vertical = self._interface_field("vertical_velocity", vertical_velocity)
    theta = self._cell_field("theta_m", theta_m)
    edge_rho = self._edge_field("rho_edge", rho_edge)
    div = self._cell_field("divergence", divergence)
    vort = self._field(
        "vorticity", vorticity, (self.nlev, self.nvertices)
    )
    cp = self.cp

    configured_length = float(cfg.config_len_disp)
    length = (
        float(self.mesh.nominal_min_dc)
        if configured_length == 0.0
        else configured_length
    )
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError(
            "config_len_disp or DeviceMesh.nominal_min_dc must be positive"
        )
    # Host-side scalar staging matches the float32 CPU authority bit for
    # bit: (c_s*len)**2, invDt = 1/dt, ceiling = (0.01*len**2)*invDt,
    # h4 = visc4*len**3 (dissipation-models lines 189-190, 199-200;
    # time-integration line 6323).
    length32 = np.float32(length)
    cs = np.float32(cfg.config_smagorinsky_coef)
    strain_scale = np.float32((cs * length32) * (cs * length32))
    inv_dt = np.float32(np.float32(1.0) / np.float32(timestep))
    ceiling = np.float32(
        (np.float32(0.01) * (length32 * length32)) * inv_dt
    )
    visc4 = np.float32(cfg.config_visc4_2dsmag)
    h4 = np.float32(visc4 * ((length32 * length32) * length32))

    from .turbo_controls import fast_dycore_enabled as _fast_dycore_mix
    if _fast_dycore_mix():
        from .cuda_dycore_fast_v841 import (
            _is_capturing,
            _record_stream_ready,
            _wait_stream_ready,
            launch_dry_mixing_fast,
        )
        scale_flag = bool(cfg.config_h_ScaleWithMesh)
        del2_del4_cache = getattr(self, "_fast_mixing_scale_cache_v841", None)
        coe = self.mesh.cells_on_edge
        md = self.mesh.mesh_density
        skey = (int(cp.cuda.Device().id), int(coe.data.ptr), int(md.data.ptr), int(self.nedges), scale_flag)
        # Only reuse cached (del2, del4) when warmed on an immutable driver mesh or when mesh_density is unused.
        allow_cache = (not scale_flag) or bool(getattr(self, "_fast_mixing_scale_warmed", False))
        hit = del2_del4_cache.get(skey) if (allow_cache and del2_del4_cache is not None) else None
        if hit is not None and hit[0] is coe and hit[1] is md:
            _wait_stream_ready(cp, hit[4], hit[5])
            del2, del4 = hit[2], hit[3]
        else:
            del2 = cp.empty((self.nedges,), dtype=cp.float32)
            del4 = cp.empty_like(del2)
            self._launch(
                "mixing_scaling_f32",
                self.nedges,
                (
                    coe,
                    md,
                    np.int32(self.nedges),
                    np.int32(scale_flag),
                    del2,
                    del4,
                ),
            )
            if allow_cache and not _is_capturing(cp):
                if del2_del4_cache is None:
                    del2_del4_cache = {}
                    self._fast_mixing_scale_cache_v841 = del2_del4_cache
                elif len(del2_del4_cache) >= 4:
                    del2_del4_cache.clear()
                ev, sptr = _record_stream_ready(cp)
                del2_del4_cache[skey] = (coe, md, del2, del4, ev, sptr)
        return launch_dry_mixing_fast(
            self,
            normal, tangential, vertical, theta, edge_rho, div, vort,
            deformation=deformation, del2=del2, del4=del4,
            strain_scale=strain_scale, ceiling=ceiling, h4=h4,
            cfg=cfg, cam_damping_levels=cam_damping_levels,
            n_cells_solve=n_cells_solve,
            initial_u_tendency=initial_u_tendency,
            retain_scratch=retain_scratch,
        )

    del2 = cp.empty((self.nedges,), dtype=cp.float32)
    del4 = cp.empty_like(del2)
    self._launch(
        "mixing_scaling_f32",
        self.nedges,
        (
            self.mesh.cells_on_edge,
            self.mesh.mesh_density,
            np.int32(self.nedges),
            np.int32(bool(cfg.config_h_ScaleWithMesh)),
            del2,
            del4,
        ),
    )

    kdiff = cp.empty((self.nlev, self.ncells), dtype=cp.float32)
    self._launch_v841(
        "smagorinsky_v841_f32",
        self.nlev * self.ncells,
        (
            normal,
            tangential,
            self.mesh.edges_on_cell,
            self.mesh.n_edges_on_cell,
            deformation["coef_c2"],
            deformation["coef_s2"],
            deformation["coef_cs"],
            strain_scale,
            ceiling,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.max_edges),
            kdiff,
        ),
    )

    if cfg.config_mpas_cam_coef > 0:
        from .cuda_upper_damping_v841 import apply_cam_floor_cuda
        apply_cam_floor_cuda(kdiff, length=length, coefficient=cfg.config_mpas_cam_coef,
            levels=cam_damping_levels, solved=n_cells_solve, cache=self.kernel_cache)
    delsq_u = cp.empty_like(normal)
    tend_u = cp.empty_like(normal) if initial_u_tendency is None else cp.array(
        self._edge_field("initial_u_tendency", initial_u_tendency), copy=True
    )
    launch_lap2 = self._launch if initial_u_tendency is None else self._launch_v841
    launch_lap2(
        "momentum_filter_lap2_f32" if initial_u_tendency is None else "momentum_filter_seed_v841_f32",
        self.nedges,
        (
            edge_rho,
            div,
            vort,
            kdiff,
            del2,
            self.mesh.cells_on_edge,
            self.mesh.vertices_on_edge,
            self.mesh.dc_edge,
            self.mesh.dv_edge,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.nvertices),
            delsq_u,
            tend_u,
        ),
    )
    delsq_div = delsq_vort = None
    if retain_scratch or h4 > np.float32(0.0):
        delsq_div = cp.zeros((self.nlev, self.ncells), dtype=cp.float32)
        delsq_vort = cp.zeros((self.nlev, self.nvertices), dtype=cp.float32)
    if h4 > np.float32(0.0):
        self._launch_v841(
            "laplacian_divergence_v841_f32",
            self.ncells,
            (
                delsq_u,
                self.mesh.edges_on_cell,
                self.mesh.n_edges_on_cell,
                self.mesh.cells_on_edge,
                self.mesh.dv_edge,
                self.mesh.area_cell,
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.int32(self.nedges),
                np.int32(self.max_edges),
                delsq_div,
            ),
        )
        self._launch_v841(
            "laplacian_vorticity_v841_f32",
            self.nvertices,
            (
                delsq_u,
                self.mesh.edges_on_vertex,
                self.mesh.vertices_on_edge,
                self.mesh.dc_edge,
                self.mesh.area_triangle,
                np.int32(self.nlev),
                np.int32(self.nedges),
                np.int32(self.nvertices),
                np.int32(self.vertex_degree),
                delsq_vort,
            ),
        )
        self._launch_v841(
            "momentum_filter_lap4_v841_f32",
            self.nedges,
            (
                edge_rho,
                delsq_div,
                delsq_vort,
                del4,
                self.mesh.cells_on_edge,
                self.mesh.vertices_on_edge,
                self.mesh.dc_edge,
                self.mesh.dv_edge,
                h4,
                np.float32(cfg.config_del4u_div_factor),
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.int32(self.nedges),
                np.int32(self.nvertices),
                tend_u,
            ),
        )

    if not retain_scratch:
        # The momentum Laplacians have had their last read. The normal
        # forecast consumes only the Euler tendencies and viscosity;
        # standalone witnesses can still request the intermediate words.
        # Reuse their pool blocks for theta/w on the same CUDA stream.
        delsq_u = delsq_div = delsq_vort = None
    delsq_theta = cp.empty_like(theta)
    tend_theta = cp.empty_like(theta)
    self._launch_v841(
        "theta_filter_lap2_v841_f32",
        self.ncells,
        (
            theta,
            edge_rho,
            kdiff,
            del2,
            self.mesh.edges_on_cell,
            self.mesh.n_edges_on_cell,
            self.mesh.cells_on_edge,
            self.mesh.dc_edge,
            self.mesh.dv_edge,
            self.mesh.area_cell,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.max_edges),
            delsq_theta,
            tend_theta,
        ),
    )
    if h4 > np.float32(0.0):
        self._launch_v841(
            "theta_filter_lap4_v841_f32",
            self.ncells,
            (
                delsq_theta,
                del4,
                self.mesh.edges_on_cell,
                self.mesh.n_edges_on_cell,
                self.mesh.cells_on_edge,
                self.mesh.dc_edge,
                self.mesh.dv_edge,
                self.mesh.area_cell,
                h4,
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.int32(self.max_edges),
                tend_theta,
            ),
        )

    if not retain_scratch:
        delsq_theta = None
    delsq_w = cp.empty((self.nlev, self.ncells), dtype=cp.float32)
    tend_w = cp.zeros((self.nlev + 1, self.ncells), dtype=cp.float32)
    self._launch_v841(
        "w_filter_lap2_v841_f32",
        self.ncells,
        (
            vertical,
            edge_rho,
            kdiff,
            del2,
            self.mesh.edges_on_cell,
            self.mesh.n_edges_on_cell,
            self.mesh.cells_on_edge,
            self.mesh.dc_edge,
            self.mesh.dv_edge,
            self._w_mixing_geometry_v841(),
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            np.int32(self.max_edges),
            delsq_w,
            tend_w,
        ),
    )
    if h4 > np.float32(0.0):
        self._launch_v841(
            "w_filter_lap4_v841_f32",
            self.ncells,
            (
                delsq_w,
                del4,
                self.mesh.edges_on_cell,
                self.mesh.n_edges_on_cell,
                self.mesh.cells_on_edge,
                self.mesh.dc_edge,
                self.mesh.dv_edge,
                self.mesh.area_cell,
                h4,
                np.int32(self.nlev),
                np.int32(self.ncells),
                np.int32(self.max_edges),
                tend_w,
            ),
        )

    if not retain_scratch:
        delsq_w = None
    return CudaDryMixingTendencies(
        kdiff=kdiff,
        h_mom_eddy_visc4=h4,
        h_theta_eddy_visc4=h4,
        tend_u_euler=tend_u,
        tend_w_euler=tend_w,
        tend_theta_euler=tend_theta,
        delsq_u=delsq_u,
        delsq_divergence=delsq_div,
        delsq_vorticity=delsq_vort,
        delsq_w=delsq_w,
        delsq_theta=delsq_theta,
    )


def pressure_gradient_euler_tendency(
    self,
    pressure_perturbation: Any,
    dpdz: Any,
    cqu: Any,
    zz: Any,
    zxu: Any,
) -> Any:
    pressure = self._cell_field("pressure_perturbation", pressure_perturbation)
    dpdz = self._cell_field("dpdz", dpdz)
    cqu = self._edge_field("cqu", cqu)
    zz = self._cell_field("zz", zz)
    zxu = self._edge_field("zxu", zxu)
    from .turbo_controls import fast_dycore_enabled as _fast_pg
    if _fast_pg():
        from .cuda_dycore_fast_v841 import launch_pressure_gradient_fast
        return launch_pressure_gradient_fast(self, pressure, dpdz, cqu, zz, zxu)
    out = self.cp.empty_like(cqu)
    self._launch_v841(
        "pressure_gradient_v841_f32",
        self.nedges,
        (
            pressure,
            dpdz,
            cqu,
            zz,
            zxu,
            self.mesh.cells_on_edge,
            self.v841.inv_dc_edge,
            np.int32(self.nlev),
            np.int32(self.ncells),
            np.int32(self.nedges),
            out,
        ),
    )
    return out


def warm_del2_del4_cache(horizontal: Any) -> None:
    """Pre-compute and mark immutable (del2, del4) mixing scales outside CUDA Graph capture."""
    cp = horizontal.cp
    from .cuda_dycore_fast_v841 import _is_capturing, _record_stream_ready

    if _is_capturing(cp):
        return
    coe = getattr(horizontal.mesh, "cells_on_edge", None)
    md = getattr(horizontal.mesh, "mesh_density", None)
    if coe is None or md is None:
        return
    cache = getattr(horizontal, "_fast_mixing_scale_cache_v841", None)
    if cache is None:
        cache = {}
        horizontal._fast_mixing_scale_cache_v841 = cache
    dev = int(cp.cuda.Device().id)
    for scale_flag in (False, True):
        skey = (dev, int(coe.data.ptr), int(md.data.ptr), int(horizontal.nedges), scale_flag)
        if skey in cache:
            continue
        del2 = cp.empty((horizontal.nedges,), dtype=cp.float32)
        del4 = cp.empty_like(del2)
        horizontal._launch(
            "mixing_scaling_f32",
            horizontal.nedges,
            (
                coe,
                md,
                np.int32(horizontal.nedges),
                np.int32(scale_flag),
                del2,
                del4,
            ),
        )
        ev, sptr = _record_stream_ready(cp)
        cache[skey] = (coe, md, del2, del4, ev, sptr)
    horizontal._fast_mixing_scale_warmed = True


def solve_vorticity(self, rho: Any, rho_u: Any, *, normal_velocity: Any | None = None) -> Any:
    from .turbo_controls import fast_dycore_enabled as _fast_vort
    if _fast_vort() and normal_velocity is not None:
        from .cuda_dycore_fast_v841 import launch_vorticity_only_fast
        return launch_vorticity_only_fast(self, self._edge_field("normal_velocity", normal_velocity))
    from .cuda_horizontal_v841 import CudaHorizontalV841
    return CudaHorizontalV841.solve_vorticity(self, rho, rho_u, normal_velocity=normal_velocity)


def install_fast_horizontal_methods(horizontal: Any) -> None:
    """Bind the opt-in fast v8.4.1 horizontal methods onto a live operator instance; the horizontal of NOAA's 8.3.1
    fork (an rrfs_* suite) keeps its own, as its driver does (cuda_driver_fast_v841.install_fast_driver_methods)."""
    from .cuda_horizontal_rrfs import CudaHorizontalRRFS
    if isinstance(horizontal, CudaHorizontalRRFS):
        return
    horizontal.mass_flux_divergence = types.MethodType(mass_flux_divergence, horizontal)
    horizontal.solve_diagnostics = types.MethodType(solve_diagnostics, horizontal)
    horizontal.solve_vorticity = types.MethodType(solve_vorticity, horizontal)
    horizontal.compute_dry_mixing_tendencies_v841 = types.MethodType(compute_dry_mixing_tendencies_v841, horizontal)
    horizontal.pressure_gradient_euler_tendency = types.MethodType(pressure_gradient_euler_tendency, horizontal)
    # Wave 5 (WOOF_HEX_FAST_WAVE5=1 only): the physics preparation's wind reconstruction checks its sealed
    # geometry once per geometry instead of in every lane.  Nothing is replaced with the switch unset.
    from .cuda_winds_fast_w5 import install as _install_wave5_winds
    _install_wave5_winds()
