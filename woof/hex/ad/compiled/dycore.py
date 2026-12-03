# SPDX-License-Identifier: Apache-2.0
"""The case the compiled reverse covers: the dry v841 dynamical core step (CudaDryDycoreDriver) from a real init.nc.

Dynamics and scalar transport only: no physics scheme runs. The prognostic state is the init's columns interpolated
to a 45-level hybrid terrain-following grid with a 30 km top; the moisture species are the init's own where it
carries them (zero where it does not). Nothing here changes how the forecast builds or runs its dynamical core.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MOIST_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg")
PROG_KEYS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
R_EARTH = 6371229.0


def read_init(path: str | Path) -> dict[str, np.ndarray]:
    """The columns the dynamical core start needs from an MPAS init.nc (first time level)."""
    import netCDF4
    with netCDF4.Dataset(str(path)) as d:
        have = set(d.variables)
        need = ("ter", "zgrid", "theta", "rho", "qv", "u", "cellsOnEdge")
        missing = [v for v in need if v not in have]
        if missing:
            raise ValueError(f"{path}: not an MPAS init file the dynamical core can start from (missing "
                             f"{', '.join(missing)})")
        out = {v: np.asarray(d.variables[v][:]) for v in need}
        for v in MOIST_SPECIES[1:]:
            if v in have:
                out[v] = np.asarray(d.variables[v][:])
    return out


def _interp_cols(z_src: np.ndarray, f_src: np.ndarray, z_tgt: np.ndarray) -> np.ndarray:
    """Column-by-column linear interpolation in height, extrapolated linearly past either end."""
    out = np.empty_like(z_tgt)
    for i in range(z_src.shape[0]):
        zs, fs, zt = z_src[i], f_src[i], z_tgt[i]
        v = np.interp(zt, zs, fs)
        lo = zt < zs[0]
        if lo.any():
            v[lo] = fs[0] + (zt[lo] - zs[0]) * (fs[1] - fs[0]) / (zs[1] - zs[0])
        hi = zt > zs[-1]
        if hi.any():
            v[hi] = fs[-1] + (zt[hi] - zs[-1]) * (fs[-1] - fs[-2]) / (zs[-1] - zs[-2])
        out[i] = v
    return out


def build_dry_dycore(grid_nc: str | Path, init_nc: str | Path, *, n_levels: int = 45, dt: float = 60.0,
                     ztop: float = 30000.0, kernel_cache=None):
    """An unmodified ``CudaDryDycoreDriver`` (v8.4.1 dry dynamical core) started from a real init.nc."""
    from woof.hex.mesh import Mesh
    from woof.hex.rust_geometry import derived_geometry
    from woof.hex.transport import initialize_deriv_two
    from woof.hex.vertical import build_vertical_grid, build_edge_vertical_metrics
    from woof.hex.initialization import ModelLevelFields, assemble_prognostic_state
    from woof.hex.state import PrognosticState
    from woof.hex.driver import DryReferenceState, TerrainMetrics, build_terrain_coupling
    from woof.hex.config_v841 import V841DryDycoreConfig
    from woof.hex.cuda_driver import CudaDryDycoreDriver, V841ReferenceWindProfiles, KernelCache

    ini = read_init(init_nc)
    mesh = Mesh.from_netcdf(str(grid_nc))
    nc = int(mesh.n_cells)
    nz = int(n_levels)
    sphere_r = float(mesh.attrs.get("sphere_radius", 1.0))
    if sphere_r < 1000.0:   # a unit-sphere grid file: scale to the Earth
        scale_l = R_EARTH / sphere_r
        scale_a = scale_l * scale_l
        for k in ("xCell", "yCell", "zCell", "xEdge", "yEdge", "zEdge",
                  "xVertex", "yVertex", "zVertex", "dcEdge", "dvEdge"):
            if k in mesh.arrays:
                mesh.arrays[k] = np.ascontiguousarray(np.asarray(mesh.arrays[k], dtype=np.float64) * scale_l)
        if "nominalMinDc" in mesh.arrays:
            mesh.arrays["nominalMinDc"] = np.array(
                float(np.asarray(mesh.arrays["nominalMinDc"]).item()) * scale_l, dtype=np.float64)
        for k in ("areaCell", "areaTriangle", "kiteAreasOnVertex"):
            if k in mesh.arrays:
                mesh.arrays[k] = np.ascontiguousarray(np.asarray(mesh.arrays[k], dtype=np.float64) * scale_a)
        mesh.attrs["sphere_radius"] = R_EARTH
        if isinstance(getattr(mesh, "grid_attrs", None), dict):
            mesh.grid_attrs["sphere_radius"] = R_EARTH
    if int(ini["ter"].shape[-1]) != nc:
        raise ValueError(f"{init_nc} has {int(ini['ter'].shape[-1])} cells and {grid_nc} has {nc}: not the same mesh")

    dg = derived_geometry(mesh)
    omega_earth = 7.292115e-5
    max_edges = int(mesh.max_edges)
    mesh.arrays.update(dg)
    mesh.arrays["fVertex"] = np.ascontiguousarray(
        2.0 * omega_earth * np.sin(np.asarray(mesh.arrays["latVertex"], dtype=np.float64)), dtype=np.float32)
    mesh.arrays["fEdge"] = np.ascontiguousarray(
        2.0 * omega_earth * np.sin(np.asarray(mesh.arrays["latEdge"], dtype=np.float64)), dtype=np.float32)
    mesh.arrays["defc_a"] = np.zeros((nc, max_edges), dtype=np.float32)
    mesh.arrays["defc_b"] = np.zeros((nc, max_edges), dtype=np.float32)
    mesh.arrays["deriv_two"] = np.ascontiguousarray(initialize_deriv_two(mesh), dtype=np.float32)

    ter = np.asarray(ini["ter"], dtype=np.float64).reshape(-1)
    vertical = build_vertical_grid(
        mesh, ter, n_vert_levels=nz, ztop=ztop, scheme="tc",
        terrain_smoothing_passes=1, surface_smoothing_passes=20,
        hybrid_coordinate=True, hybrid_transition_height=22000.0,
        xnutr=0.2, damping_start=22000.0,
    )
    terrain_metrics = build_edge_vertical_metrics(mesh, vertical, theta_adv_order=2)

    zg_s = np.asarray(ini["zgrid"], dtype=np.float64)
    zm_s = 0.5 * (zg_s[:, :-1] + zg_s[:, 1:])
    theta = np.asarray(ini["theta"][0], dtype=np.float64)
    rho = np.asarray(ini["rho"][0], dtype=np.float64)
    qv = np.maximum(np.asarray(ini["qv"][0], dtype=np.float64), 1e-8)
    rd, cpd = 287.0, 1004.5
    cv = cpd - rd
    p = 1.0e5 * (rho * rd * theta * (1.0 + (461.6 / rd) * qv) / 1.0e5) ** (cpd / cv)
    t = theta * (p / 1.0e5) ** (rd / cpd)
    zg_t = np.asarray(vertical.zgrid, dtype=np.float64)
    zm_t = (0.5 * (zg_t[:-1] + zg_t[1:])).T
    T = _interp_cols(zm_s, t, zm_t).T
    P = np.exp(_interp_cols(zm_s, np.log(p), zm_t)).T
    Q = np.clip(_interp_cols(zm_s, qv, zm_t).T, 1e-8, 0.03)
    coe = np.asarray(ini["cellsOnEdge"], dtype=np.int64)
    c1, c2 = coe[:, 0] - 1, coe[:, 1] - 1
    ze_s = 0.5 * (zm_s[c1] + zm_s[c2])
    ze_t = 0.5 * (zm_t[c1] + zm_t[c2])
    UN = _interp_cols(ze_s, np.asarray(ini["u"][0], dtype=np.float64), ze_t).T
    mlf = ModelLevelFields(pressure=P, temperature=T, water_vapor_mixing_ratio=Q,
                           zonal_wind=np.zeros_like(T), meridional_wind=np.zeros_like(T), edge_normal_wind=UN)
    assembly = assemble_prognostic_state(mesh, vertical, mlf, scalar_names=MOIST_SPECIES, config_theta_adv_order=2)
    scalars = np.asarray(assembly.state.scalars, dtype=np.float32).copy()
    for k, name in enumerate(MOIST_SPECIES):
        if k == 0 or name not in ini:   # qv from the assembly; a species the init does not carry stays zero
            continue
        q = np.maximum(_interp_cols(zm_s, np.asarray(ini[name][0], dtype=np.float64), zm_t).T, 0.0)
        scalars[k] = q.astype(np.float32)

    state_f32 = PrognosticState(
        rho=np.ascontiguousarray(assembly.state.rho, dtype=np.float32),
        rho_theta=np.ascontiguousarray(assembly.state.rho_theta, dtype=np.float32),
        rho_u=np.ascontiguousarray(assembly.state.rho_u, dtype=np.float32),
        rho_w=np.ascontiguousarray(assembly.state.rho_w, dtype=np.float32),
        scalars=np.ascontiguousarray(scalars, dtype=np.float32),
        time_seconds=0.0,
    )
    p_base = np.ascontiguousarray(assembly.diagnostics.pressure, dtype=np.float32)
    exner_base = np.ascontiguousarray((p_base / np.float32(100000.0)) ** np.float32(287.0 / 1004.5),
                                      dtype=np.float32)
    ref_f32 = DryReferenceState(rho_base=state_f32.rho.copy(), rho_theta_base=state_f32.rho_theta.copy(),
                                pressure_base=p_base, exner_base=exner_base)
    vert_f32 = type(vertical)(**{
        f: np.ascontiguousarray(getattr(vertical, f), dtype=np.float32)
        if isinstance(getattr(vertical, f), np.ndarray) else getattr(vertical, f)
        for f in vertical.__dataclass_fields__
    })
    coupling = build_terrain_coupling(
        n_edges_on_cell=np.asarray(mesh.arrays["nEdgesOnCell"], dtype=np.int64),
        edges_on_cell=np.asarray(mesh.arrays["edgesOnCell"], dtype=np.int64),
        cells_on_edge=np.asarray(mesh.arrays["cellsOnEdge"], dtype=np.int64),
        zb=np.asarray(terrain_metrics.zb, dtype=np.float32),
        zb3=np.asarray(terrain_metrics.zb3, dtype=np.float32),
        config_coef_3rd_order=0.25, array_layout="logical",
    )
    tm_f32 = TerrainMetrics(zb_cell=np.ascontiguousarray(coupling.zb_cell, dtype=np.float32),
                            zb3_cell=np.ascontiguousarray(coupling.zb3_cell, dtype=np.float32))
    cfg = V841DryDycoreConfig(
        config_dt=float(dt), config_time_integration_order=2, config_number_of_sub_steps=4,
        config_dynamics_split_steps=3, config_split_dynamics_transport=True, config_scalar_advection=True,
        config_monotonic=True, config_positive_definite=False, config_scalar_adv_order=3,
        config_scalar_vadv_order=3, config_coef_3rd_order=0.25, config_apvm_upwinding=0.5,
        config_divergence_damping=True, config_smdiv=0.1, config_xnutr=0.2, config_zd=22000.0,
        config_terrain_following=True,
    )
    ref_winds = V841ReferenceWindProfiles(u_init=np.zeros((nz,), dtype=np.float32),
                                          v_init=np.zeros((nz,), dtype=np.float32))
    return CudaDryDycoreDriver.from_host(
        mesh, state_f32, vert_f32, ref_f32, cfg, terrain_metrics=tm_f32,
        kernel_cache=kernel_cache if kernel_cache is not None else KernelCache(),
        reference_wind_profiles=ref_winds,
    )
