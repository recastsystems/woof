# SPDX-License-Identifier: Apache-2.0
"""Coupled MPAS Dynamics + GFS v17 Physics Whole-Step Tangent-Linear and Adjoint.

Implements the exact coupled linear model of ``WHOLE-STEP.md``:

    dx(k+1) = D_k dx(k) + B_k dT_k,      dT_k = P_k dx(k)

and its interleaved segmented reverse-mode adjoint:

    (x_bar_dyn(k), T_bar_k) = (D_k^T x_bar(k+1), B_k^T x_bar(k+1))
    x_bar(k) = x_bar_dyn(k) + P_k^T T_bar_k

where:
  - ``D_k`` is the MPAS v8.4.1 dynamical core step (``CudaDryDycoreDriver.step_device_with_physics``)
    coupled to ``B_k`` (``external_tendency_f32`` Axpy c=1 + ``couple_raw_column_physics_v841``),
    recorded and differentiated per step via :class:`woof.hex.ad.compiled.engine.NativeCompiledAdjointEngine`
    (with O(1) per-step tape release during segmented reverse!).
  - ``P_k = gfs_state_out . GfsV17StepTwin . gfs_state_in . phy_prep``:
    - ``phy_prep``: ``prepare_mpas_to_phys_cuda_v841`` differentiated via ``NativeCompiledAdjointEngine``
      (exact compiled ``prep_mass_v841_f32_tl/_ad`` + ``prep_interfaces_v841_f32_tl/_ad``) plus the host's
      temperature ``T = theta * exner`` in binary64, whose tangent and reverse are generated from its kernel
      (:mod:`woof.hex.ad.window_rules`).
    - ``gfs_state_in`` / ``gfs_state_out``: generated hand-over twins
      (:mod:`woof.ad.gfs_v17.generated.handover_gen`).
    - ``GfsV17StepTwin``: the folded ``gfs_v17`` step twin (carrying persistent pool derivatives
      across steps exactly as the forward pool carries persistent state).

All 13 ``gfs_v17`` tendency fields (``theta, u, v, qv, qc, qr, qi, qs, qg, ni, nr, sgs_tke, o3mr``)
travel through ``external_tendency_f32`` with the exact same linear ``R::Axpy { c: 1 }`` rule.

Phase two (TEMPO), after the dynamics, as the forecast step runs it (``run_cuda_v841_full_physics_x4``: clamp,
the backend's finish, recover, commit): the post-transport clamp of the carriers (``clamp_wsm6_v841_f32``), the
post-RK preparation (``prepare_mpas_to_phys_cuda_v841(post_rk_wsm6=True, phase2_only=True)``), TEMPO as the
engine's column seam runs it for gfs_v17 (:class:`woof.ad.tempo_gfs.phase2.TempoPhase2`: the generated column twin
with its hand-over), the lagged microphysics heating that rides the next step's RK stages
(``lagged_theta_m_rate`` / ``held.diabatic_theta``), and the recovery of ``rho_theta`` and the carriers.  The
clamp and the preparation are differentiated by the compiled engine's rules; TEMPO by its twin; the recovery
(``rho_theta = rho theta (1 + rvord max(0, qv))``) and the lagged rate (``(theta_m_after - theta_m_before) / dt``)
line by line here.  Without microphysics (``include_microphysics=False``, gates only) none of this runs.

The step after the microphysics, as the forecast runs it (the engine's column seam, ``run_phase2``: TEMPO, then the
GFS host's ``after_microphysics``): GFS_MP_generic_post and maximum_hourly_diagnostics on the host's pool, with
TEMPO's surface precipitation of the step.  It writes what the land surface of the NEXT step reads (the
precipitation amount and type, Noah-MP's amounts and rates of the previous step).  Forward: the host's own method
on the pool phase one left (:meth:`StepPhysicsOperator.after_microphysics`).  Derivative: the engine's generated
twin (:class:`woof.ad.gfs_v17.after_microphysics.AfterMicrophysics`), fed by TEMPO's surface tangents and feeding
TEMPO's surface adjoints.  THE BREAKAGE THIS PREVENTS: without it every later step's land surface ran on the start
file's precipitation, forward and derivative: the rain of a step never reached the soil.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import external_tendency as ET
from . import tempo_sweep
from . import window_rules as WR
from .compiled.dycore import PROG_KEYS, read_init

GFS_V17_SCALARS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
EXT_TO_TEND_KEY = {f: "d" + f for f in ET.FIELDS}
#: The forecast's species row names the TKE tracer as the engine's column state does (``tke_edmf``); the
#: tendency slot calls it ``sgs_tke``.  A dycore built on the forecast's own start carries the forecast's names.
FIELD_OF_SCALAR = {"tke_edmf": "sgs_tke"}

#: GFS pool fields made fresh from the column state at every step (the hand-over), never carried between steps.
NOT_CARRIED = (
    "physics_timestep_initial_air_temperature", "air_temperature",
    "physics_timestep_initial_x_wind", "x_wind",
    "physics_timestep_initial_y_wind", "y_wind",
    "air_pressure", "air_pressure_at_interface", "surface_air_pressure",
    "air_pressure_difference_between_midlayers",
    "dimensionless_exner_function", "dimensionless_exner_function_at_interface",
    "height_above_mean_sea_level", "geopotential_at_interface", "geopotential",
    "_mpas_exner", "physics_timestep_initial_tracer_concentration", "tracer_concentration",
    "physics_timestep_initial_specific_humidity", "specific_humidity",
)


#: the derivative registry's families of the hand-over between the dynamics and the physics
_HAND_OVER_FAMILIES = ("mpas_prep", "mpas_couple")


def rules_without_binary64(registry=None) -> list[str]:
    """The hand-over rules of the derivative registry whose tangent or adjoint has no binary64 form (takes no
    ``precision`` word)."""
    import inspect
    if registry is None:
        from .compiled.kernels import mpas_dycore_ad
        registry = mpas_dycore_ad.load_registry()
    return sorted(name for name, entry in registry.items()
                  if entry.family in _HAND_OVER_FAMILIES
                  and not all("precision" in inspect.signature(fn).parameters for fn in (entry.jvp, entry.bwd)))


def refuse_precision(prec: str, registry=None) -> None:
    """The coupled step's derivative precision, checked before anything is built.

    PREVENTS: ``prec="f64"`` (the window's former default) stopped inside the first tangent with ``TypeError:
    jvp_fn() got an unexpected keyword argument 'precision'`` from prep_mass_v841_f32 (120 km, 1 Dec 2026): the
    hand-over rules between the dynamics and the physics have a binary32 form only.  The word is refused here, by
    the rules' names, for as long as one of them lacks the binary64 form."""
    if prec == "f32":
        return
    if prec != "f64":
        raise ValueError(f"prec {prec!r}: one of 'f32', 'f64'")
    missing = rules_without_binary64(registry)
    if missing:
        raise ValueError("the coupled gfs_v17 step's derivative runs with prec='f32' (the dynamics' own binary32; "
                         "the physics twins are binary64 either way): prec='f64' is refused because the hand-over "
                         f"rules {', '.join(missing)} have no binary64 form")


def _engine():
    """woof.hex.ad.compiled.engine, imported on use: it imports cupy, and the kernel inventory and the CPU tests
    import this module in processes without it."""
    from .compiled import engine
    return engine


def scale_lagged_rate(pol, rate):
    """The lagged microphysics heating's derivative times the policy's ``lagged_rate_scale`` (a fixed scalar, so the
    same factor is its own transpose: the tangent and every reverse path call this one function)."""
    if rate is None or pol is None or not getattr(pol, "enabled", False):
        return rate
    s = float(getattr(pol, "lagged_rate_scale", 1.0))
    if s == 1.0:
        return rate
    if s == 0.0:   # an exact zero, also where the rate is not finite (0 * inf would be NaN)
        if type(rate).__module__.startswith("cupy"):
            import cupy as cp
            return cp.zeros_like(rate)
        return np.zeros_like(rate)
    return rate * s


def _cp():
    import cupy as cp
    return cp


def build_column_coupled_dycore(
    grid_nc: str | Path,
    init_nc: str | Path,
    *,
    n_levels: int = 55,
    dt: float = 720.0,
    ztop: float = 30000.0,
    scalar_names: Sequence[str] = GFS_V17_SCALARS,
    kernel_cache=None,
):
    """Build an unmodified ``CudaDryDycoreDriver`` configured with ``V841MpasColumnPhysicsConfig``
    and the requested ``gfs_v17`` scalar row, plus ``CudaPhysicsGeometryV841`` and
    ``CudaMpasToPhysGeometryV841`` (following ``compiled/dycore.py`` verbatim)."""
    from ..config_v841 import V841MpasColumnPhysicsConfig
    from ..cuda_driver import CudaDryDycoreDriver, V841ReferenceWindProfiles
    from ..cuda_backend.runtime import KernelCache
    from ..cuda_physics_v841 import CudaPhysicsGeometryV841
    from ..cuda_physics_prep_v841 import CudaMpasToPhysGeometryV841
    from ..driver import DryReferenceState, TerrainMetrics, build_terrain_coupling
    from ..initialization import ModelLevelFields, assemble_prognostic_state
    from ..mesh import Mesh
    from ..rust_geometry import derived_geometry
    from ..state import PrognosticState
    from ..transport import initialize_deriv_two
    from ..vertical import build_edge_vertical_metrics, build_vertical_grid
    from .compiled.dycore import R_EARTH, _interp_cols

    snames = tuple(scalar_names)
    ET._ensure_gfs_v17_species_row(snames)

    ini = read_init(init_nc)
    import netCDF4
    with netCDF4.Dataset(str(init_nc)) as ds:
        for nm in snames:
            if nm not in ini and nm in ds.variables:
                ini[nm] = np.asarray(ds.variables[nm][:])

    mesh = Mesh.from_netcdf(str(grid_nc))
    nc = int(mesh.n_cells)
    nz = int(n_levels)
    sphere_r = float(mesh.attrs.get("sphere_radius", 1.0))
    if sphere_r < 1000.0:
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
    if zg_s.ndim == 3:
        zg_s = zg_s[0]
    zm_s = 0.5 * (zg_s[:, :-1] + zg_s[:, 1:])
    theta = np.asarray(ini["theta"][0] if ini["theta"].ndim == 3 else ini["theta"], dtype=np.float64)
    rho = np.asarray(ini["rho"][0] if ini["rho"].ndim == 3 else ini["rho"], dtype=np.float64)
    qv = np.maximum(np.asarray(ini["qv"][0] if ini["qv"].ndim == 3 else ini["qv"], dtype=np.float64), 1e-8)
    rd, cpd = 287.0, 1004.5
    cv = cpd - rd
    p = 1.0e5 * (rho * rd * theta * (1.0 + (461.6 / rd) * qv) / 1.0e5) ** (cpd / cv)
    t_arr = theta * (p / 1.0e5) ** (rd / cpd)
    zg_t = np.asarray(vertical.zgrid, dtype=np.float64)
    zm_t = (0.5 * (zg_t[:-1] + zg_t[1:])).T
    T = _interp_cols(zm_s, t_arr, zm_t).T
    P = np.exp(_interp_cols(zm_s, np.log(p), zm_t)).T
    Q = np.clip(_interp_cols(zm_s, qv, zm_t).T, 1e-8, 0.03)
    coe = np.asarray(ini["cellsOnEdge"], dtype=np.int64)
    c1, c2 = coe[:, 0] - 1, coe[:, 1] - 1
    ze_s = 0.5 * (zm_s[c1] + zm_s[c2])
    ze_t = 0.5 * (zm_t[c1] + zm_t[c2])
    u_raw = np.asarray(ini["u"][0] if ini["u"].ndim == 3 else ini["u"], dtype=np.float64)
    UN = _interp_cols(ze_s, u_raw, ze_t).T
    mlf = ModelLevelFields(pressure=P, temperature=T, water_vapor_mixing_ratio=Q,
                           zonal_wind=np.zeros_like(T), meridional_wind=np.zeros_like(T), edge_normal_wind=UN)
    assembly = assemble_prognostic_state(mesh, vertical, mlf, scalar_names=snames, config_theta_adv_order=2)
    scalars = np.asarray(assembly.state.scalars, dtype=np.float32).copy()
    for k, name in enumerate(snames):
        if k == 0 or name not in ini:
            continue
        raw_s = np.asarray(ini[name][0] if ini[name].ndim == 3 else ini[name], dtype=np.float64)
        q = np.maximum(_interp_cols(zm_s, raw_s, zm_t).T, 0.0)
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
    exner_base = np.ascontiguousarray((p_base / np.float32(100000.0)) ** np.float32(287.0 / 1004.5), dtype=np.float32)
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
    _gfs_scheme = ET._ensure_gfs_v17_species_row(snames)
    cfg = V841MpasColumnPhysicsConfig(
        config_dt=float(dt), config_microp_scheme=_gfs_scheme, config_radt_seconds=3600.0, config_bldt_seconds=float(dt), config_cudt_seconds=float(dt), config_time_integration_order=2, config_number_of_sub_steps=4,
        config_dynamics_split_steps=3, config_split_dynamics_transport=True, config_scalar_advection=True,
        config_monotonic=True, config_positive_definite=False, config_scalar_adv_order=3,
        config_scalar_vadv_order=3, config_coef_3rd_order=0.25, config_apvm_upwinding=0.5,
        config_divergence_damping=True, config_smdiv=0.1, config_xnutr=0.2, config_zd=22000.0,
        config_terrain_following=True,
    )
    kc = kernel_cache if kernel_cache is not None else _engine().ObservingKernelCache()
    ref_winds = V841ReferenceWindProfiles(u_init=np.zeros((nz,), dtype=np.float32),
                                          v_init=np.zeros((nz,), dtype=np.float32))
    dycore = CudaDryDycoreDriver.from_host(
        mesh, state_f32, vert_f32, ref_f32, cfg, terrain_metrics=tm_f32,
        kernel_cache=kc, reference_wind_profiles=ref_winds,
    )
    phys_geom = CudaPhysicsGeometryV841.from_host(mesh)
    prep_geom = CudaMpasToPhysGeometryV841.from_host(mesh)
    return dycore, mesh, phys_geom, prep_geom, snames


@dataclass
class StepPhysicsOperator:
    """Adapter for one physics step ``P_k = gfs_state_out . GfsV17StepTwin . gfs_state_in`` with
    forecast-order radiation cadence (``GFS_radiation`` before ``phys_ps`` on radiation steps)
    and Phase-2 microphysics (``mp_tempo`` / ``mp_tempo_post`` after the dycore step).

    The coupled operator is a coupled derivative door and NEVER silently omits schemes:
    - ``slots=None`` (default) enforces the FULL schedule (``physics_schedule`` + microphysics +
      radiation on its cadence), refusing any missing slot by name via :class:`GfsV17TwinMissing`.
    - Passing a partial ``slots`` subset or disabling radiation/microphysics is refused by name
      unless ``allow_partial_slots_for_gate=True`` is explicitly set for isolated coupling-machinery gates.
    """

    slots: Sequence[str] | None = None
    pool_init_fn: Callable[[dict, dict], dict] | None = None
    include_radiation: bool = True
    radiation_seconds: float = 3600.0
    # The radiation step's clock and columns, as the forecast host has them (woof.core.gfs_v17_host.GfsV17Host):
    # the run's start, the mesh index of each column (McICA seeds are drawn over the mesh) and the mesh size, the
    # radiation data folder, and TEMPO's effective radii ({CCPP radius name: (lev, col) microns}) of the step.
    start_time: Any = None
    cells: Any = None
    nmesh: int | None = None
    radiation_data: Any = None
    radii: dict | None = None
    include_microphysics: bool = True
    allow_partial_slots_for_gate: bool = False
    step_twins: list[Any] = field(default_factory=list)
    step_rad_twins: list[Any] = field(default_factory=list)
    step_rad_snaps: list[dict | None] = field(default_factory=list)
    step_mp_twins: list[Any] = field(default_factory=list)
    step_atm: list[dict] = field(default_factory=list)
    step_scal: list[dict] = field(default_factory=list)
    step_gfs_after: list[Any] = field(default_factory=list)
    step_mp_post: list[Any] = field(default_factory=list)   # the after-microphysics records, one a step
    step_stab_weights: list[Any] = field(default_factory=list)  # trajectory-frozen Phase-1 damping weights
    persistent_fields: dict[str, Any] = field(default_factory=dict)
    stabilize_policy: Any = None
    last_slot_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        from woof.ad.gfs_v17.step import GfsV17TwinMissing
        if self.stabilize_policy is None:
            self.stabilize_policy = AdStabilizationPolicy.from_env()
        if self.slots is not None and not self.allow_partial_slots_for_gate:
            raise GfsV17TwinMissing(
                "Coupled StepPhysicsOperator refuses a partial slots subset on the coupled derivative door "
                f"(got {len(self.slots)} slots); pass slots=None for the whole gfs_v17 schedule"
            )
        if not self.allow_partial_slots_for_gate:
            omitted = []
            if not self.include_radiation:
                omitted.append("GFS_radiation (radiation group disabled)")
            if not self.include_microphysics:
                omitted.append("mp_tempo, mp_tempo_post (phase-2 microphysics disabled)")
            if omitted:
                raise GfsV17TwinMissing(
                    "Coupled StepPhysicsOperator refuses to omit pieces of the gfs_v17 step: "
                    + ", ".join(omitted)
                )

    def _is_radiation_step(self, k: int, dt: float) -> bool:
        if not self.include_radiation or self.radiation_seconds <= 0.0:
            return False
        cad = max(1, int(round(float(self.radiation_seconds) / float(dt))))
        return (k % cad) == 0

    def _step_context(self, k: int, dt: float):
        from woof.core import gfs_group as G
        return G.StepContext(dt=float(dt), kdt=int(k) + 1, iteration=0, extra={"dtf": float(dt)})

    def forward_step(self, k: int, atm: dict, scal: dict, dt: float, *, record_trajectory: bool = True) -> dict[str, Any]:
        """Run forward ``gfs_state_in -> [GFS_radiation on cadence] -> GfsV17StepTwin.record -> gfs_state_out``.

        With ``record_trajectory=False`` (used by checkpointed initial forwards in :class:`WindowPhysics`),
        runs the exact same bound forward physics and radiation without recording per-slot derivative
        snapshots or cloning trajectory state that would be discarded immediately.
        """
        cp = _cp()
        from woof.core import gfs_state as GS
        from woof.core import gfs_v17_bind as B
        from woof.ad.gfs_v17.step import GfsV17StepTwin, GfsV17TwinMissing, registered_twins

        st = GS.from_column_state(atm, scal, dtype=cp.float64)
        # Merge persistent pool fields from step k-1 (or initial static/surface fields at k==0)
        if k == 0 and self.pool_init_fn is not None:
            extra = self.pool_init_fn(atm, scal)
            for ek, ev in extra.items():
                if ek not in st.fields:
                    st.fields[ek] = ev
        else:
            for ek, ev in self.persistent_fields.items():
                if ek not in st.fields:
                    st.fields[ek] = ev

        import os as _os
        _fast_an = _os.environ.get('WOOF_GFS_V17_ANALYTICAL_AD', '').strip().lower() in ('1', 'true', 'yes', 'on')
        pol = self.stabilize_policy
        if pol is None:
            from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
            pol = self.stabilize_policy = AdStabilizationPolicy.from_env()
        if _fast_an:
            _t_ref = st.fields['physics_timestep_initial_air_temperature']
            _bnum = _os.environ.get('WOOF_GFS_V17_BINDINGS_NUMERICS', 'fast')
            _dev_id = int(cp.cuda.Device().id)
            _bkey = (_dev_id, int(_t_ref.shape[1]), int(_t_ref.shape[0]), self.radiation_data, _bnum, pol.cache_key())
            _bcache = getattr(self, '_bindings_cache', None)
            if _bcache is None:
                _bcache = self._bindings_cache = {}
            bindings = _bcache.get(_bkey)
            if bindings is None:
                if len(_bcache) >= 4:
                    _bcache.clear()
                bindings = B.bindings_for(st, numerics=_bnum, radiation_data=self.radiation_data)
                _bcache[_bkey] = bindings
            if getattr(self, '_shared_twins', None) is None:
                self._shared_twins = {}
            # P0-04 fix: Keep cached forward binder's drag and photochemistry subobjects 100% consistent
            # with current vertical coordinate, whole-mesh area, overrides, init date, forcing flags, and chunk lat!
            _pfn = bindings.get("GFS_photochemistry") or next(iter(bindings.values()), None)
            _binder = getattr(_pfn, "__self__", None)
            if _binder is not None:
                # 1. Drag subobject validity check
                if getattr(_binder, "drag", None) is not None:
                    from woof.core import gfs_v17_whole_mesh as _wm
                    _ak_d = st.fields.get("sigma_pressure_hybrid_coordinate_a_coefficient")
                    _bk_d = st.fields.get("sigma_pressure_hybrid_coordinate_b_coefficient")
                    if _ak_d is not None and _bk_d is not None:
                        _n_ab = int(_ak_d.size)
                        _ab_h = cp.asnumpy(cp.concatenate([_ak_d.reshape(-1), _bk_d.reshape(-1)]))
                        _wa = _wm.cell_area(None)
                        if _wa is not None:
                            _amean = float(np.asarray(_wa, dtype=np.float64).mean())
                        elif "cell_area" in st.fields:
                            _amean = float(np.asarray(cp.asnumpy(st.fields["cell_area"]), dtype=np.float64).mean())
                        else:
                            _amean = None
                        _ov = tuple(sorted((getattr(_binder, "drag_overrides", None) or {}).items()))
                        _dsig = (_ab_h[:_n_ab].tobytes(), _ab_h[_n_ab:].tobytes(), _amean, _ov)
                        if getattr(_binder, "_t9_drag_sig", None) != _dsig:
                            _binder.drag = None
                            _binder._t9_drag_sig = _dsig
                elif "sigma_pressure_hybrid_coordinate_a_coefficient" in st.fields and "sigma_pressure_hybrid_coordinate_b_coefficient" in st.fields:
                    from woof.core import gfs_v17_whole_mesh as _wm
                    _ak_d = st.fields["sigma_pressure_hybrid_coordinate_a_coefficient"]
                    _bk_d = st.fields["sigma_pressure_hybrid_coordinate_b_coefficient"]
                    _n_ab = int(_ak_d.size)
                    _ab_h = cp.asnumpy(cp.concatenate([_ak_d.reshape(-1), _bk_d.reshape(-1)]))
                    _wa = _wm.cell_area(None)
                    if _wa is not None:
                        _amean = float(np.asarray(_wa, dtype=np.float64).mean())
                    elif "cell_area" in st.fields:
                        _amean = float(np.asarray(cp.asnumpy(st.fields["cell_area"]), dtype=np.float64).mean())
                    else:
                        _amean = None
                    _ov = tuple(sorted((getattr(_binder, "drag_overrides", None) or {}).items()))
                    _binder._t9_drag_sig = (_ab_h[:_n_ab].tobytes(), _ab_h[_n_ab:].tobytes(), _amean, _ov)

                # 2. Photochemistry subobject validity + chunk lat refresh
                _iso_raw = st.fields.get("date_and_time_at_model_initialization_in_iso_order")
                if _iso_raw is not None:
                    _iso_arr = cp.asnumpy(_iso_raw) if isinstance(_iso_raw, cp.ndarray) else np.asarray(_iso_raw)
                    _psig = (
                        tuple(int(x) for x in _iso_arr[:6]),
                        bool(B.scalar(st.fields, "flag_for_nrl_2015_ozone_scheme", False)),
                        bool(B.scalar(st.fields, "flag_for_stratospheric_water_vapor_physics", False)),
                    )
                    if getattr(_binder, "_photo", None) is not None and getattr(_binder, "_t9_photo_sig", None) != _psig:
                        _binder._photo = None
                    _binder._t9_photo_sig = _psig
                _photo = getattr(_binder, "_photo", None)
                if _photo is not None and "latitude_in_degree" in st.fields:
                    _lat_cur = cp.ascontiguousarray(cp.asarray(st.fields["latitude_in_degree"], dtype=cp.float64))
                    _photo.latitude_deg = _lat_cur
                    _photo._dev["lat"] = _lat_cur
                    _photo.ncol = int(_lat_cur.size)
        else:
            bindings = B.bindings_for(st)
        ctx = self._step_context(k, dt)

        # Radiation group on its cadence BEFORE phys_ps (exact forecast order): the host's own radiation step runs on
        # the pool (woof.ad.gfs_v17.radiation.step.RadiationStep.record) and its record is the twin's trajectory; the
        # heating it leaves is carried to the steps that reuse it by the pool, and its derivative by the derivative
        # pool (dcyc2t3 reads both every step).
        rad_twin = None
        rad_snap = None
        if self._is_radiation_step(k, dt):
            from datetime import timedelta
            twins = registered_twins(check_pins=True)
            rad_cls = twins.get("GFS_radiation")
            if rad_cls is None or not hasattr(rad_cls, "record"):
                raise GfsV17TwinMissing("the gfs_v17 coupled step has no derivative for GFS_radiation (no derivative twin)")
            if self.start_time is None:
                raise GfsV17TwinMissing("GFS_radiation on the coupled step needs the forecast's start time "
                                        "(StepPhysicsOperator start_time=)")
            rad_twin = rad_cls() if record_trajectory else None
            rad_snap = rad_cls.record(st.fields, start_time=self.start_time,
                                      valid=self.start_time + timedelta(seconds=float(k) * float(dt)), dt=dt,
                                      radii=self.radii, cells=self.cells, nmesh=self.nmesh,
                                      radiation_data=self.radiation_data, keep_record=record_trajectory)

        # Full schedule check (including Phase-2 microphysics when include_microphysics=True & slots=None)
        from woof.ad.gfs_v17 import step as _step_mod
        _pin_sig = _step_mod._pins_stat_signature() if _fast_an else None
        _st_cache = getattr(self, '_shared_twins', None) if _fast_an else None
        if self.slots is None:
            # Verify full microphysics coverage bound to the active verified pin signature (P0-07)!
            _mp_sig = (_pin_sig, pol.cache_key()) if _pin_sig is not None else None
            if self.include_microphysics and not (_mp_sig is not None and getattr(self, '_mp_cov_sig', None) == _mp_sig):
                GfsV17StepTwin(bindings, microphysics=True, stabilize_policy=pol)
                self._mp_cov_sig = _mp_sig
            twin = GfsV17StepTwin(bindings, microphysics=False, shared_twins=_st_cache, stabilize_policy=pol)
            mp_twin = (
                None if (_fast_an or not record_trajectory) else (
                    GfsV17StepTwin(
                        bindings,
                        microphysics=True,
                        slots=("mp_tempo", "mp_tempo_post"),
                        shared_twins=_st_cache,
                        stabilize_policy=pol,
                    )
                    if self.include_microphysics else None
                )
            )
        else:
            twin = GfsV17StepTwin(bindings, microphysics=False, slots=self.slots, shared_twins=_st_cache, stabilize_policy=pol)
            mp_twin = None

        # P1-09: Propagate forward binder's drag_overrides onto ugwpv1_gsldrag twin for exact settings parity!
        _drag_tw = twin.twins.get("ugwpv1_gsldrag")
        if _drag_tw is not None:
            _bfn = bindings.get("ugwpv1_gsldrag") or next(iter(bindings.values()), None)
            _bobj = getattr(_bfn, "__self__", None)
            _drag_tw.drag_overrides = dict(getattr(_bobj, "drag_overrides", None) or {})
        twin.record(st, ctx, record_trajectory=record_trajectory)
        tend = GS.tendencies(st, dt)

        # Keep persistent fields for step k+1
        self.persistent_fields = {ek: ev for ek, ev in st.fields.items() if ek not in NOT_CARRIED}
        self._last_record_trajectory = bool(record_trajectory)
        self._after_phase_one = st.fields if (record_trajectory or self.runs_after_microphysics()) else None
        if not record_trajectory:
            self.step_twins.append(None)
            self.step_rad_twins.append(None)
            self.step_rad_snaps.append(None)
            self.step_mp_twins.append(None)
            self.step_atm.append(None)
            self.step_scal.append(None)
            self.step_stab_weights.append(None)
            if self.runs_after_microphysics():
                from woof.ad.gfs_v17.after_microphysics import ATMOSPHERE_READS
                self.step_gfs_after.append(GS.GfsState(
                    fields={kk: st.fields[kk] for kk in ATMOSPHERE_READS if kk in st.fields},
                    present=st.present, dtype=st.dtype,
                ))
            else:
                self.step_gfs_after.append(None)
            return tend

        from woof.ad.gfs_v17.stabilize import compute_phase1_weights
        w_p1 = compute_phase1_weights(tend, pol)
        self.step_stab_weights.append(w_p1)

        self.step_twins.append(twin)
        self.step_rad_twins.append(rad_twin)
        self.step_rad_snaps.append(rad_snap)
        self.step_mp_twins.append(mp_twin)
        self.step_atm.append({ak: av.copy() for ak, av in atm.items()})
        self.step_scal.append({sk: sv.copy() for sk, sv in scal.items()})
        if _fast_an:
            _out_keys = ('air_temperature', 'physics_timestep_initial_air_temperature', '_mpas_exner',
                         'physics_timestep_initial_tracer_concentration', 'tracer_concentration',
                         'geopotential', 'air_pressure', 'air_pressure_difference_between_midlayers',
                         'air_pressure_at_interface', 'surface_air_pressure')
            self.step_gfs_after.append(GS.GfsState(
                fields={kk: cp.asarray(st.fields[kk], dtype=cp.float64).copy() for kk in _out_keys if kk in st.fields},
                present=st.present, dtype=cp.float64,
            ))
        else:
            self.step_gfs_after.append(GS.GfsState(
                fields={kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in st.fields.items()},
                present=st.present, dtype=st.dtype,
            ))
        return tend

    def tl_step(self, k: int, datm: dict, dscal: dict, d_pool, dt: float) -> tuple[dict[str, Any], Any]:
        """Forward tangent ``dT_k = P_k(datm, dscal)`` carrying persistent ``d_pool`` across steps."""
        from woof.ad.gfs_v17.generated import handover_gen as HO
        twin = self.step_twins[k]
        if twin is None:
            raise RuntimeError(f"StepPhysicsOperator.tl_step({k}) requires forward_step(..., record_trajectory=True)")
        if d_pool is None:
            d_pool = twin.pool()
        else:
            d_pool.shapes.update({sk: sv for sk, sv in twin.shapes.items() if sk != "__own__"})
        HO.state_in_tl(self.step_atm[k], self.step_scal[k], datm, dscal, d_pool)
        rad_twin = self.step_rad_twins[k]
        if rad_twin is not None and self.step_rad_snaps[k] is not None:
            rad_twin.tl(self.step_rad_snaps[k], d_pool)
        twin.tl(d_pool)
        self.last_slot_counts = twin.dispatch_receipt()
        dtend = HO.state_out_tl(self.step_gfs_after[k], d_pool, dt)
        w_p1 = self.step_stab_weights[k] if (isinstance(self.step_stab_weights, dict) and k in self.step_stab_weights) or (isinstance(self.step_stab_weights, list) and k < len(self.step_stab_weights)) else None
        pol = getattr(self, "stabilize_policy", None)
        if pol is not None and pol.enabled and pol.phase1_tendency_damping and w_p1 is None:
            raise ValueError(f"StepPhysicsOperator.tl_step missing trajectory-frozen Phase-1 weights at step {k}")
        if w_p1 is not None:
            from woof.ad.gfs_v17.stabilize import apply_phase1_damping
            dtend = apply_phase1_damping(dtend, w_p1)
        return dtend, d_pool

    def ad_step(self, k: int, atend: dict, a_pool, dt: float) -> tuple[dict, dict, Any]:
        """Reverse adjoint ``(atm_bar, scal_bar) = P_k^T(atend)`` carrying persistent ``a_pool`` backward."""
        from woof.ad.gfs_v17.generated import handover_gen as HO
        twin = self.step_twins[k]
        if twin is None:
            raise RuntimeError(f"StepPhysicsOperator.ad_step({k}) requires forward_step(..., record_trajectory=True)")
        if a_pool is None:
            a_pool = twin.pool()
        else:
            a_pool.shapes.update({sk: sv for sk, sv in twin.shapes.items() if sk != "__own__"})
        w_p1 = self.step_stab_weights[k] if (isinstance(self.step_stab_weights, dict) and k in self.step_stab_weights) or (isinstance(self.step_stab_weights, list) and k < len(self.step_stab_weights)) else None
        pol = getattr(self, "stabilize_policy", None)
        if pol is not None and pol.enabled and pol.phase1_tendency_damping and w_p1 is None:
            raise ValueError(f"StepPhysicsOperator.ad_step missing trajectory-frozen Phase-1 weights at step {k}")
        atend_eff = atend
        if w_p1 is not None:
            from woof.ad.gfs_v17.stabilize import apply_phase1_damping
            atend_eff = apply_phase1_damping(atend, w_p1)
        HO.state_out_ad(self.step_gfs_after[k], atend_eff, a_pool, dt)
        twin.ad(a_pool)
        self.last_slot_counts = twin.dispatch_receipt()
        rad_twin = self.step_rad_twins[k]
        if rad_twin is not None and self.step_rad_snaps[k] is not None:
            rad_twin.ad(self.step_rad_snaps[k], a_pool)
        aatm, ascal = HO.state_in_ad(self.step_atm[k], self.step_scal[k], a_pool)
        for nm in (
            "physics_timestep_initial_air_temperature", "air_temperature",
            "physics_timestep_initial_x_wind", "x_wind",
            "physics_timestep_initial_y_wind", "y_wind",
            "air_pressure", "air_pressure_at_interface", "surface_air_pressure",
            "air_pressure_difference_between_midlayers",
            "dimensionless_exner_function", "dimensionless_exner_function_at_interface",
            "height_above_mean_sea_level", "geopotential_at_interface", "geopotential",
            "_mpas_exner", "physics_timestep_initial_tracer_concentration", "tracer_concentration",
            "process_split_cumulative_tendency_of_air_temperature",
            "process_split_cumulative_tendency_of_x_wind",
            "process_split_cumulative_tendency_of_y_wind",
            "process_split_cumulative_tendency_of_tracers",
        ):
            if nm in a_pool:
                a_pool[nm][...] = 0.0
        return aatm, ascal, a_pool

    # ---- the step after the microphysics (GFS_MP_generic_post, maximum_hourly_diagnostics on the host's pool)
    def _after_mp(self):
        twin = getattr(self, "_after_mp_twin", None)
        if twin is None:
            from woof.ad.gfs_v17.after_microphysics import AfterMicrophysics
            twin = self._after_mp_twin = AfterMicrophysics()
        return twin

    def runs_after_microphysics(self) -> bool:
        """The whole step only: a gate's sub-chain of slots has no land surface and no TEMPO to feed it."""
        return bool(self.include_microphysics) and self.slots is None

    def after_microphysics(self, k: int, surface: Mapping[str, Any], dt: float) -> None:
        """The forecast host's step after TEMPO, by the host's own method, on the pool phase one left, with
        TEMPO's surface amounts of step ``k`` (mm); the fields it writes are carried to step ``k + 1``."""
        if not self.runs_after_microphysics():
            return
        f = self._after_phase_one
        if f is None:
            raise RuntimeError("StepPhysicsOperator.after_microphysics() called without an active phase-one pool")
        keep = getattr(self, "_last_record_trajectory", True)
        self.step_mp_post.append(self._after_mp().record(f, surface, kdt=int(k) + 1, dt=float(dt), keep=keep))
        self.persistent_fields = {ek: ev for ek, ev in f.items() if ek not in NOT_CARRIED}
        self._after_phase_one = None

    def after_microphysics_tl(self, k: int, dsurface, d_pool, dt: float):
        """Tangent of :meth:`after_microphysics`: TEMPO's surface tangents into the derivative pool."""
        if self.runs_after_microphysics() and d_pool is not None:
            self._after_mp().tl(self.step_mp_post[k], d_pool, dsurface)
        return d_pool

    def after_microphysics_ad(self, k: int, a_pool, dt: float):
        """Adjoint of :meth:`after_microphysics`: (the adjoints of TEMPO's surface amounts or None, the pool)."""
        if not self.runs_after_microphysics() or a_pool is None:
            return None, a_pool
        return self._after_mp().ad(self.step_mp_post[k], a_pool), a_pool


def in_wide_tiles(phase2, most: int, run):
    """``run()`` (a TEMPO forward that keeps no tape) with ``phase2.tile`` as wide as ``most`` columns, less where the
    work area would take over half of the card memory left; the twin's own tile is put back for the sweeps that keep
    a tape.  A wide tile that still finds no room is halved, down to the twin's own."""
    cp = _cp()
    own = int(phase2.tile)
    twin = getattr(phase2, "tw", None)
    column = int(getattr(twin, "col_bytes", 0) or 0) + int(getattr(twin, "work_bytes", 0) or 0)
    tile = max(own, int(most))
    if column > 0 and tile > own:
        left = int(cp.cuda.runtime.memGetInfo()[0]) + int(cp.get_default_memory_pool().free_bytes())
        while tile > own and tile * column > left // 2:
            tile //= 2
    try:
        while True:
            phase2.tile = max(own, tile)
            try:
                return run()
            except cp.cuda.memory.OutOfMemoryError:
                if tile <= own:
                    raise
                phase2.release()
                tile //= 2
    finally:
        phase2.tile = own


class CoupledGfsV17Adjoint:
    """Full coupled MPAS dynamics + GFS v17 physics trajectory, TL, and segmented reverse AD."""

    def __init__(
        self,
        dycore,
        phys_geom,
        prep_geom,
        scalar_names: Sequence[str],
        physics_op: StepPhysicsOperator,
        *,
        dt: float,
        prec: str = "f32",
        grad_precision: str | None = None,
        stabilize_policy=None,
    ):
        refuse_precision(prec)
        from woof.ad.gfs_v17.stabilize import AdStabilizationPolicy
        self.dycore = dycore
        self.obs_cache = dycore.cache
        if not isinstance(self.obs_cache, _engine().ObservingKernelCache):
            raise TypeError("dycore.cache must be an ObservingKernelCache (use build_column_coupled_dycore)")
        self.phys_geom = phys_geom
        self.prep_geom = prep_geom
        self.scalar_names = tuple(scalar_names)
        self.physics_op = physics_op
        self.dt = float(dt)
        self.prec = prec
        if stabilize_policy is None:
            stabilize_policy = getattr(physics_op, "stabilize_policy", None)
        if stabilize_policy is None:
            stabilize_policy = AdStabilizationPolicy.from_env()
        self.stabilize_policy = stabilize_policy
        self.physics_op.stabilize_policy = stabilize_policy
        if grad_precision is None and stabilize_policy.enabled and stabilize_policy.grad_precision is not None:
            grad_precision = stabilize_policy.grad_precision
        self.grad_precision = grad_precision
        self.tl_telemetry: list[dict[str, Any]] = []
        self.ad_telemetry: list[dict[str, Any]] = []
        self._mesh_cache = None
        self.nsteps = 0
        self.state_snaps: list[dict[str, np.ndarray]] = []
        self.ext_tables: list[dict[str, np.ndarray]] = []
        self.forward_seconds: float = 0.0
        # phase two (TEMPO): the post-dynamics snapshots, the lagged heating each step's dynamics took and made
        self.mid_snaps: list[dict[str, np.ndarray]] = []
        self.lagged_in: list[Any] = []
        self.lagged_out: list[Any] = []
        self._lagged = None
        self._d_surface = None
        #: gates: the derivative pool at the window's end after :meth:`run_tl` (the base operator's pool; a
        #: chunked window's {chunk: (layout, host arrays)}), and the adjoint of the GFS pool at the window's end
        #: that :meth:`run_ad` starts from (the same form; None: the doors' measures are of the dycore state)
        self.tl_pool = None
        self.pool_seed = None
        #: a snapshot whose ``saved.*`` diagnostics the recorded forward starts from, values only (the forecast's
        #: first step reads the diagnostics its start was loaded with; a rebuild from the prognostic state differs
        #: from them in the last place).  None: the forward starts from the rebuild, as a nudged forward must.
        self.start_saved = None
        self._branch_recorder = None
        self.phase2 = None
        if getattr(physics_op, "include_microphysics", False):
            from woof.ad.tempo_gfs.phase2 import TempoPhase2
            nz = int(dycore.atmosphere.state.rho.shape[0])
            self.phase2 = tempo_sweep.install(TempoPhase2(
                nz,
                self.dt,
                inner_seconds=float(getattr(physics_op, "tempo_inner_seconds", 0.0) or 0.0),
                stabilize_policy=self.stabilize_policy, runtime=tempo_sweep.shared_runtime(nz),
            ))

    #: columns of TEMPO's forward launched at a time where its tape is not kept.  The twin's own tile (512) is sized for
    #: a kept tape; at 120 km it made 81 launches a step, 24 s of the 36 s a forward step took, where 8,192 takes 2 s
    #: with every word of the window's end state the same (one 24 GB card, 19 Dec 2026)
    phase2_forward_tile: int = 8192

    def _phase2_run(self, *args, **kw):
        """``phase2.forward`` in tiles of up to :attr:`phase2_forward_tile` columns (:func:`in_wide_tiles`)."""
        return in_wide_tiles(self.phase2, self.phase2_forward_tile, lambda: self.phase2.forward(*args, **kw))

    def reset_carry(self) -> None:
        """Forget the lagged microphysics heating carried into the next step (a window starts without one, as the
        forecast's first step does)."""
        self._lagged = None

    def _run_dynamics_step_with_ext(
        self,
        ext_dev: dict[str, Any],
        kernel_cache,
        diabatic=None,
    ):
        """Launch ``external_tendency_f32 -> couple_raw_column_physics_v841 -> step_device_with_physics``."""
        cp = _cp()
        from ..cuda_physics_v841 import (
            CudaPhaseOneExecutionProvenanceV841,
            CudaRawColumnPhysicsV841,
            couple_raw_column_physics_v841,
        )

        start_state = self.dycore.atmosphere.state
        nz, nc = tuple(start_state.rho.shape)
        du = cp.zeros((nz, nc), dtype=cp.float32)
        dv = cp.zeros((nz, nc), dtype=cp.float32)
        dtheta = cp.zeros((nz, nc), dtype=cp.float32)
        dscalars = {nm: cp.zeros((nz, nc), dtype=cp.float32) for nm in self.scalar_names
                    if FIELD_OF_SCALAR.get(nm, nm) in ET.FIELDS}
        targets = {"u": du, "v": dv, "theta": dtheta,
                   **{FIELD_OF_SCALAR.get(nm, nm): arr for nm, arr in dscalars.items()}}

        # Launch external_tendency_f32 for every active tendency field (Axpy c=1!)
        kern = kernel_cache.raw_kernel(ET.KIND, ET.SOURCE, module_key=ET.MODULE_KEY)
        n = nz * nc
        grid = ((n + ET.THREADS - 1) // ET.THREADS,)
        block = (ET.THREADS,)
        for fname, ext_arr in ext_dev.items():
            if fname in targets:
                kern(grid, block, (np.int32(n), ext_arr, targets[fname]))

        raw = CudaRawColumnPhysicsV841(
            du=du, dv=dv, dtheta=dtheta, dscalars=dscalars,
            time_seconds=float(start_state.time_seconds),
            execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
            scalar_names=self.scalar_names,
        )
        edge_fields = self.dycore.horizontal.recover_edge_fields(start_state.rho, start_state.rho_u)
        held = couple_raw_column_physics_v841(
            raw,
            state=start_state,
            scalar_names=self.scalar_names,
            geometry=self.phys_geom,
            rho_edge=edge_fields.rho_edge,
            kernel_cache=kernel_cache,
        )
        if diabatic is not None:
            # the previous step's microphysics heating rides every RK stage of this one (MPAS rt_diabatic_tend;
            # with_lagged_diabatic_theta_v841 in the forecast step)
            from dataclasses import replace as _replace
            held = _replace(held, diabatic_theta=diabatic)
        cand = self.dycore.step_device_with_physics(held)
        self.dycore.atmosphere = cand.atmosphere
        self.dycore._pending_v841_physics_candidate = None
        return cand

    def _prepare_atm_scal(self, kernel_cache):
        """Run ``prepare_mpas_to_phys_cuda_v841`` and build ``(atm, scal, prepared)``."""
        from ..cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841

        prepared = prepare_mpas_to_phys_cuda_v841(
            self.dycore.atmosphere,
            scalar_names=self.scalar_names,
            geometry=self.prep_geom,
            kernel_cache=kernel_cache,
            post_rk_wsm6=False,
        )
        # the temperature the forecast's host forms (GfsV17Host._atmosphere): binary64 theta times binary64
        # exner.  THE BREAKAGE THIS PREVENTS: the binary32 product handed the physics a temperature that differed
        # from the forecast's in the last place of binary32 in most words (2 Dec 2026).  It is the kernel the
        # window's derivative rules are generated from (woof.hex.ad.window_rules): the same words as the host's.
        temp = WR.host_temperature(prepared.th_p, prepared.pi_p)
        atm = {
            "temperature": temp,
            "u": prepared.u_p,
            "v": prepared.v_p,
            "pressure": prepared.pres_hyd_p,
            "p_interface": prepared.pres2_hyd_p,
            "z_interface": prepared.z_p,
            "exner": prepared.pi_p,
            # the vertical wind and dry density the forecast's seam hands the GFS host (its omega), as
            # cuda_arwen_physics_v841 passes them (w=prepared.w_p, rho_dry=prepared.rho_dry)
            "w": prepared.w_p,
            "rho_dry": prepared.rho_dry,
        }
        scal = {nm: prepared.species_p[nm] for nm in self.scalar_names}
        return atm, scal, prepared

    # ------------------------------------------------------------------ phase two (TEMPO)
    def _phase2_inputs(self, kernel_cache):
        """Clamp, then the post-RK preparation: (prepared, the species views into the carriers, theta_m before)."""
        from ..cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841
        from ..cuda_physics_v841 import clamp_wsm6_scalars_in_place_v841
        from woof.ad.tempo_gfs.phase2 import SPECIES
        atm = self.dycore.atmosphere
        clamp_wsm6_scalars_in_place_v841(atm.state.scalars, scalar_names=self.scalar_names, kernel_cache=kernel_cache)
        theta_m_before = atm.saved.theta_m
        prepared = prepare_mpas_to_phys_cuda_v841(
            atm, scalar_names=self.scalar_names, geometry=self.prep_geom, kernel_cache=kernel_cache,
            post_rk_wsm6=True, phase2_only=True)
        view = prepared.wsm6_input_view()
        missing = [k for k in SPECIES if k not in view.species]
        if missing:
            raise ValueError(f"the gfs_v17 carriers lack TEMPO's {missing}")
        species = {k: view.species[k] for k in SPECIES}
        return prepared, species, theta_m_before

    def _phase2_commit(self, prepared, species, theta_m_before, kernel_cache):
        """The lagged heating rate for the next step, then rho_theta and the carriers recovered and committed by
        the forecast's own kernels (recover_wsm6_v841_f32, commit_wsm6_state_v841_f32; no radius is published here,
        so none is validated).  Returns the rate."""
        cp = _cp()
        from ..cuda_physics_v841 import RV_OVER_RD_F32, _launch
        from ..lagged_heating_v841 import lagged_theta_m_rate
        st = self.dycore.atmosphere.state
        rate = lagged_theta_m_rate(theta_m_before=theta_m_before, theta_after=prepared.th_p, qv_after=species["qv"],
                                   dt=float(self.dt), rvord=RV_OVER_RD_F32, kernel_cache=kernel_cache)
        nlev, ncell = tuple(st.rho.shape)
        count = nlev * ncell
        names = tuple(self.scalar_names)
        water = cp.asarray(np.asarray([int(species[n].data.ptr) if n in species else int(st.scalars[i].data.ptr)
                                       for i, n in enumerate(names)], dtype=np.uint64))
        radius = cp.zeros((1,), dtype=cp.uint64)
        cand_rt = cp.empty_like(st.rho_theta)
        cand_sc = cp.empty_like(st.scalars)
        invalid = cp.zeros((1,), dtype=cp.int32)
        _launch(kernel_cache, "recover_wsm6_v841_f32", count,
                (np.int32(count), np.int32(len(names)), np.int32(0), RV_OVER_RD_F32, st.rho, prepared.th_p, water,
                 radius, cand_rt, cand_sc, invalid))
        if int(invalid.get()[0]) != 0:
            raise FloatingPointError("the coupled gfs_v17 phase two produced a state the recovery refuses")
        _launch(kernel_cache, "commit_wsm6_state_v841_f32", count,
                (np.int32(count), np.int32(len(names)), cand_rt, cand_sc, st.rho_theta, st.scalars))
        return rate

    def _phase2_forward(self, kernel_cache, step: int | None = None):
        """Phase two on the post-dynamics state, in place: returns (the lagged heating rate, TEMPO's record)."""
        if self.phase2 is None:
            return None, None
        prepared, species, theta_m_before = self._phase2_inputs(kernel_cache)
        theta_m_before = theta_m_before.copy()
        br = getattr(self, "_branch_recorder", None)
        if br is not None:
            rec = self.phase2.forward(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species,
                                      log_branches=True)
            br.record_tempo_step(0 if step is None else int(step), rec, int(prepared.th_p.shape[-1]),
                                 int(self.phase2.tile))
        else:
            rec = self._phase2_run(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        prepared.th_p[...] = rec["theta"]
        for k, v in species.items():
            v[...] = rec["species"][k]
        rate = self._phase2_commit(prepared, species, theta_m_before, kernel_cache)
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        rec = {"surface": rec["surface"]}          # the only part a caller reads; TL and AD run the calls again
        self.phase2.release()
        return rate, rec

    def dynamics_and_phase2(self, ext_dev: dict[str, Any], kernel_cache, k: int):
        """Step ``k`` after the physics: the dynamics with this step's tendencies and the lagged heating carried
        in, then phase two, which makes the heating the next step carries, then the host's step after the
        microphysics.  A window's forward calls this in place of :meth:`_run_dynamics_step_with_ext`."""
        self._run_dynamics_step_with_ext(ext_dev, kernel_cache, diabatic=self._lagged)
        br = getattr(self, "_branch_recorder", None)
        if br is not None:
            br.record_dycore_step(int(k), self.dycore.atmosphere.state.scalars, self.scalar_names)
        rate, rec = self._phase2_forward(kernel_cache, step=k)
        self._lagged = rate
        self._after_microphysics(k, rec)

    def _after_microphysics(self, k: int, rec) -> None:
        """TEMPO's surface precipitation of step ``k`` into the GFS pool the next step's land surface reads."""
        op = self.physics_op
        if rec is not None and hasattr(op, "after_microphysics"):
            op.after_microphysics(k, rec["surface"], self.dt)

    def _pool_seed(self):
        seed = self.pool_seed
        if seed is None:
            return None
        if hasattr(seed, "zeros_like"):
            return seed.copy()
        if isinstance(seed, Mapping):
            return {k: (v.copy() if hasattr(v, "zeros_like") else v) for k, v in seed.items()}
        return seed

    def _phase2_tl(self, k: int, dx: Mapping[str, Any]):
        """Tangent of phase two at step ``k``: the post-dynamics tangent ``dx`` -> (the tangent after phase two, the
        tangent of the lagged heating rate the next step carries)."""
        cp = _cp()
        from ..cuda_physics_v841 import RV_OVER_RD_F32
        tl_dtype = cp.float64 if self.prec == "f64" else cp.float32
        _engine().restore_dycore_state(self.dycore, self.mid_snaps[k], rebuild_saved=True)
        with self._new_tl_engine() as eng:
            st_arrs = _engine().dycore_state_arrays(self.dycore)
            for key in PROG_KEYS:
                eng.set_tl(st_arrs[key], dx[key])
            with _engine().observing(self.dycore, self.obs_cache, eng):
                eng.tl_active = True
                self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                self._pin_saved(k)
                prepared, species, theta_m_before = self._phase2_inputs(self.obs_cache)
                eng.tl_active = False
            self._refuse_unhandled(eng, "the phase-two tangent")

            def tv(arr):
                v = eng.tl_view(arr, create=False)
                return v.astype(cp.float64) if v is not None else cp.zeros(arr.shape, dtype=cp.float64)

            d_th, d_p, d_z, d_w = tv(prepared.th_p), tv(prepared.pres_p), tv(prepared.z_p), tv(prepared.w_p)
            d_q = {kk: tv(v) for kk, v in species.items()}
            d_tmb = tv(theta_m_before)
            dx_after = {key: tv(st_arrs[key]) for key in PROG_KEYS}
        rec = self._phase2_run(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
        out = self.phase2.tl(rec, d_th, d_p, d_z, d_w, d_q)
        self._d_surface = dict(out["surface"])   # TEMPO's surface tangents, for the step after the microphysics
        th = rec["theta"].astype(cp.float64)
        qv = rec["species"]["qv"]
        mask = ~cp.signbit(qv)
        rvord = float(RV_OVER_RD_F32)
        coeff = 1.0 + rvord * cp.where(mask, qv.astype(cp.float64), 0.0)
        rho = self.dycore.atmosphere.state.rho.astype(cp.float64)
        dqv = cp.where(mask, out["species"]["qv"], 0.0)
        d_thm_after = out["theta"] * coeff + th * rvord * dqv
        d_rate = (d_thm_after - d_tmb) / float(self.dt)
        d_rate = scale_lagged_rate(getattr(self, "stabilize_policy", None), d_rate)
        dx_new = dict(dx_after)
        dx_new["rho_theta"] = dx_after["rho"] * th * coeff + rho * d_thm_after
        sc = dx_after["scalars"].copy()
        for i, n in enumerate(self.scalar_names):
            if n in out["species"]:
                sc[i] = out["species"][n]
        dx_new["scalars"] = sc
        self.phase2.release()
        return {key: cp.ascontiguousarray(v, dtype=tl_dtype) for key, v in dx_new.items()}, d_rate

    def _phase2_ad(self, k: int, xbar: Mapping[str, Any], a_rate, a_surface=None):
        """Adjoint of phase two at step ``k``: the adjoint after phase two (of the lagged rate it made, and of
        TEMPO's surface amounts, which the step after the microphysics read) -> the adjoint of the post-dynamics
        state."""
        cp = _cp()
        from ..cuda_physics_v841 import RV_OVER_RD_F32
        _engine().restore_dycore_state(self.dycore, self.mid_snaps[k], rebuild_saved=True)
        with self._new_ad_engine() as eng:
            self._mark_static(eng)
            in_arrs = _engine().dycore_state_arrays(self.dycore, include_saved=False)
            in_handles = eng.protect_state(in_arrs)
            with _engine().observing(self.dycore, self.obs_cache, eng):
                eng.active = True
                self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                self._pin_saved(k)
                prepared, species, theta_m_before = self._phase2_inputs(self.obs_cache)
                eng.active = False
            self._refuse_unhandled(eng, "the phase-two adjoint")
            rec = self._phase2_run(prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
            th_new = rec["theta"].astype(cp.float64)
            qv_new = rec["species"]["qv"]
            mask = ~cp.signbit(qv_new)
            rvord = float(RV_OVER_RD_F32)
            coeff = 1.0 + rvord * cp.where(mask, qv_new.astype(cp.float64), 0.0)
            rho = self.dycore.atmosphere.state.rho.astype(cp.float64)
            a_rt = cp.asarray(xbar["rho_theta"], dtype=cp.float64)
            a_rate = cp.zeros_like(th_new) if a_rate is None else cp.asarray(a_rate, dtype=cp.float64)
            a_rate = scale_lagged_rate(getattr(self, "stabilize_policy", None), a_rate)
            # rate = (theta_m_after - theta_m_before) / dt ; rho_theta = rho * theta_m_after,
            # theta_m_after = theta (1 + rvord max(0, qv))
            a_thm_after = a_rt * rho + a_rate / float(self.dt)
            a_rho = a_rt * th_new * coeff
            a_tmb = -a_rate / float(self.dt)
            a_th = a_thm_after * coeff
            xs = cp.asarray(xbar["scalars"], dtype=cp.float64)
            a_q_out = {}
            for i, n in enumerate(self.scalar_names):
                if n in species:
                    a_q_out[n] = xs[i].copy()
            a_q_out["qv"] = a_q_out["qv"] + cp.where(mask, a_thm_after * th_new * rvord, 0.0)
            back = self.phase2.ad(rec, a_th, a_q_out, a_surface)
            del rec
            self.phase2.release()
            # the post-dynamics state's own pass-through: rho (also through the recovery), rho_u, rho_w and the
            # carriers TEMPO does not touch; rho_theta is overwritten by the recovery and enters only through the
            # preparation and theta_m
            eng.add_grad(in_arrs["rho"], cp.asarray(xbar["rho"], dtype=cp.float64) + a_rho)
            eng.add_grad(in_arrs["rho_u"], cp.asarray(xbar["rho_u"], dtype=cp.float64))
            eng.add_grad(in_arrs["rho_w"], cp.asarray(xbar["rho_w"], dtype=cp.float64))
            sc = in_arrs["scalars"]
            for i, n in enumerate(self.scalar_names):
                if n not in species:
                    eng.add_grad(sc[i], xs[i])
            for n, v in species.items():
                eng.add_grad(v, back["species"][n])
            eng.add_grad(prepared.th_p, back["theta"])
            eng.add_grad(prepared.pres_p, back["pressure"])
            eng.add_grad(prepared.z_p, back["z_interface"])
            eng.add_grad(prepared.w_p, back["w_interface"])
            eng.add_grad(theta_m_before, a_tmb)
            eng.reverse_all()
            xbar_mid = {
                key: (eng.grad_view(in_handles[key], create=False).astype(cp.float64).copy()
                      if eng.grad_view(in_handles[key], create=False) is not None
                      else cp.zeros(in_arrs[key].shape, dtype=cp.float64))
                for key in PROG_KEYS
            }
        return xbar_mid

    def _pin_saved(self, k: int) -> None:
        """Put the forward's own post-dynamics diagnostics (the dynamics' last stage, as the forecast's phase two
        reads them) back into the rebuilt ones, values only: the derivative keeps the rebuild's links to the state,
        and phase two is linearised about the exact forward trajectory (a rebuild differs from the dynamics' own
        diagnostics in the last place of a few hundred words, which moved the replayed phase two off the forward)."""
        self._pin_saved_from(self.mid_snaps[k])

    def _pin_start(self, k: int) -> None:
        """At the window's first step, when the window starts from the diagnostics its start was loaded with
        (:attr:`start_saved`): those values into the rebuilt diagnostics, values only, in the recorded forward and
        in every replay of that step by the tangent and the adjoint, so the derivative is linearised about the
        forward that ran and keeps the rebuild's links to the state.  THE BREAKAGE THIS PREVENTS: the forecast's
        first step reads the loaded diagnostics; a rebuild differs from them (120 km: vertical velocity in
        1,655,207 of 2,293,872 words, up to 0.114 m/s), so a window that rebuilt them stepped another first step."""
        if k == 0 and self.start_saved is not None:
            self._pin_saved_from(self.start_saved)

    def _pin_saved_from(self, snap) -> None:
        """The ``saved.*`` values of ``snap`` into the dycore's current diagnostics, values only."""
        cp = _cp()
        sv = self.dycore.atmosphere.saved
        for key in _engine().SAVED_KEYS:
            name = f"saved.{key}"
            cur = getattr(sv, key, None)
            if name in snap and isinstance(cur, cp.ndarray):
                cur[...] = cp.asarray(snap[name], dtype=cur.dtype)

    @staticmethod
    def _refuse_unhandled(eng, what: str) -> None:
        """A kernel the derivative engine has no rule for, in phase two, would carry no derivative: refused by name."""
        bad = sorted(set(getattr(eng, "unhandled_kernels", []) or []) - {"validate_prep_v841_f32"})
        if bad:
            raise RuntimeError(f"{what} met kernels with no derivative rule: {', '.join(bad)}")

    def record_forward(self, nsteps: int) -> dict[str, np.ndarray]:
        """Execute ``nsteps`` coupled forward steps, storing per-step state checkpoints, tendency
        tables (for ``external_tendency_f32`` replay), and ``GfsV17StepTwin`` trajectories."""
        cp = _cp()
        self.nsteps = int(nsteps)
        self.state_snaps = []
        self.ext_tables = []
        self.physics_op.step_twins.clear()
        self.physics_op.step_rad_twins.clear()
        self.physics_op.step_rad_snaps.clear()
        self.physics_op.step_mp_twins.clear()
        self.physics_op.step_atm.clear()
        self.physics_op.step_scal.clear()
        self.physics_op.step_gfs_after.clear()
        if hasattr(self.physics_op, "step_mp_post"):
            self.physics_op.step_mp_post.clear()
        if hasattr(self.physics_op, "step_stab_weights"):
            self.physics_op.step_stab_weights.clear()
        self.mid_snaps = []
        self.lagged_in = []
        self.lagged_out = []
        self.reset_carry()

        t0 = time.perf_counter()
        self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
        self._pin_start(0)
        for k in range(self.nsteps):
            self.state_snaps.append(_engine().snapshot_dycore_state(self.dycore))
            atm, scal, _ = self._prepare_atm_scal(self.obs_cache)
            tend = self.physics_op.forward_step(k, atm, scal, self.dt)
            ext_dev = {}
            ext_host = {}
            for fname in ET.FIELDS:
                tkey = EXT_TO_TEND_KEY[fname]
                if tkey in tend:
                    arr32 = cp.ascontiguousarray(tend[tkey], dtype=cp.float32)
                    ext_dev[fname] = arr32
                    ext_host[fname] = cp.asnumpy(arr32)
            self.ext_tables.append(ext_host)
            self.lagged_in.append(self._lagged)
            self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=self._lagged)
            if self.phase2 is not None:
                self.mid_snaps.append(_engine().snapshot_dycore_state(self.dycore))
                self._lagged, rec2 = self._phase2_forward(self.obs_cache)
                self.lagged_out.append(self._lagged)
                self._after_microphysics(k, rec2)
        cp.cuda.Stream.null.synchronize()
        self.forward_seconds = time.perf_counter() - t0
        return _engine().snapshot_dycore_state(self.dycore)

    def _new_tl_engine(self) -> Any:
        # pointer_tables: the species tendencies reach the coupling kernel through a pointer table.
        # tangent_precision f64: every tangent rule with a binary64 form runs it and keeps its tangent buffers in
        # binary64, as the reverse adds up its gradients in binary64 (the transport and its limiter keep binary32:
        # engine.TANGENT_BINARY32_KERNELS). THE BREAKAGE THIS PREVENTS (240 km, GFS 2024-05-21 00Z, default path,
        # 1 step, 4 Dec 2026): with the binary32 tangent the window was not the transpose of its reverse on the
        # end-of-window snow, graupel and rain pairs (-25.32, -22.08, -6.04 roundings, bar 4), although every launch
        # alone was; the binary32 tangent's own linearity residual on those pairs was of the same size (-1.31, -7.10,
        # +8.16). With this tangent every pair the door reads was inside the bar (worst 0.89; snow -0.29, graupel
        # +0.23, rain -0.32).
        return _engine().NativeCompiledAdjointEngine(use_fast_gather=False, precision=self.prec, pointer_tables=True,
                                                     tangent_precision="f64")

    def _new_ad_engine(self) -> Any:
        m = self.dycore.atmosphere.mesh
        if self._mesh_cache is None:
            from .compiled.kernels import mpas_v841_fast_gather as _fg
            self._mesh_cache = _fg.MeshTransposeCache()
        return _engine().NativeCompiledAdjointEngine(
            mesh_cache=self._mesh_cache,
            grad_precision=self.grad_precision,
            use_fast_gather=True,
            max_vram_bytes=24 * 1024**3,
            cells_on_edge=m.cells_on_edge,
            edges_on_cell=m.edges_on_cell,
            n_edges_on_cell=m.n_edges_on_cell,
            max_edges=int(m.edges_on_cell.shape[1]),
            edges_on_vertex=m.edges_on_vertex,
            vertex_degree=int(m.edges_on_vertex.shape[1]),
            precision=self.prec,
            pointer_tables=True,
        )

    def _mark_static(self, eng: Any) -> None:
        eng.mark_dycore_static(self.dycore)
        for arr in (
            getattr(self.phys_geom, "cells_on_edge", None),
            getattr(self.phys_geom, "east_cell", None),
            getattr(self.phys_geom, "north_cell", None),
            getattr(self.phys_geom, "edge_normal_vectors", None),
        ):
            if arr is not None:
                eng.mark_static(arr)

    def run_tl(self, dx0: Mapping[str, Any]) -> dict[str, Any]:
        """Coupled forward tangent-linear ``dx(0) -> dx(N)`` along the recorded trajectory."""
        cp = _cp()
        tl_dtype = cp.float64 if self.prec == "f64" else cp.float32
        dx = {k: cp.asarray(dx0[k], dtype=tl_dtype).copy() for k in PROG_KEYS}
        d_pool = None
        d_rate = None
        self.tl_telemetry = []

        for k in range(self.nsteps):
            _engine().restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
            # (A) Prep TL: dx(k) -> (datm, dscal)
            with self._new_tl_engine() as eng_p:
                st_arrs = _engine().dycore_state_arrays(self.dycore)
                for key in PROG_KEYS:
                    eng_p.set_tl(st_arrs[key], dx[key])
                with _engine().observing(self.dycore, self.obs_cache, eng_p):
                    eng_p.tl_active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                    eng_p.tl_active = False

                def _tv64(arr):
                    v = eng_p.tl_view(arr, create=False)
                    return v.astype(cp.float64) if v is not None else cp.zeros(arr.shape, dtype=cp.float64)

                d_th = _tv64(prepared.th_p)
                d_pi = _tv64(prepared.pi_p)
                # the temperature's tangent: the rule generated from the forward's kernel (window_rules)
                _, d_temp = WR.host_temperature_tangent(prepared.th_p, prepared.pi_p, d_th, d_pi)
                datm = {
                    "temperature": d_temp,
                    "u": _tv64(prepared.u_p),
                    "v": _tv64(prepared.v_p),
                    "pressure": _tv64(prepared.pres_hyd_p),
                    "p_interface": _tv64(prepared.pres2_hyd_p),
                    "z_interface": _tv64(prepared.z_p),
                    "exner": d_pi,
                    "w": _tv64(prepared.w_p),
                    "rho_dry": _tv64(prepared.rho_dry),
                }
                dscal = {nm: _tv64(prepared.species_p[nm]) for nm in self.scalar_names}

            # (B) Physics TL: (datm, dscal) -> dT_k
            dtend, d_pool = self.physics_op.tl_step(k, datm, dscal, d_pool, self.dt)

            # (C) Dynamics + external_tendency TL: dx(k+1) = D_k dx(k) + B_k dT_k
            _engine().restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
            ext_dev = {fname: cp.asarray(harr, dtype=cp.float32) for fname, harr in self.ext_tables[k].items()}
            dext_dev = {
                fname: cp.ascontiguousarray(dtend[EXT_TO_TEND_KEY[fname]], dtype=tl_dtype)
                for fname in ext_dev
                if EXT_TO_TEND_KEY[fname] in dtend
            }
            with self._new_tl_engine() as eng_d:
                st_arrs = _engine().dycore_state_arrays(self.dycore)
                for key in PROG_KEYS:
                    eng_d.set_tl(st_arrs[key], dx[key])
                for fname, ext_arr in ext_dev.items():
                    if fname in dext_dev:
                        eng_d.set_tl(ext_arr, dext_dev[fname])
                diabatic = self.lagged_in[k] if k < len(self.lagged_in) else None
                if diabatic is not None and d_rate is not None:
                    eng_d.set_tl(diabatic, d_rate)
                with _engine().observing(self.dycore, self.obs_cache, eng_d):
                    eng_d.tl_active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=diabatic)
                    eng_d.tl_active = False
                out_arrs = _engine().dycore_state_arrays(self.dycore)
                dx = {
                    key: (
                        eng_d.tl_view(out_arrs[key], create=False).copy()
                        if eng_d.tl_view(out_arrs[key], create=False) is not None
                        else cp.zeros(out_arrs[key].shape, dtype=tl_dtype)
                    )
                    for key in PROG_KEYS
                }
            # (D) Phase two (TEMPO) TL: post-dynamics dx -> dx(k+1), and the lagged heating's tangent
            if self.phase2 is not None:
                dx, d_rate = self._phase2_tl(k, dx)
                # (E) The step after the microphysics TL: TEMPO's surface tangents into the pool step k+1 reads
                if hasattr(self.physics_op, "after_microphysics_tl"):
                    d_pool = self.physics_op.after_microphysics_tl(k, self._d_surface, d_pool, self.dt)
                self._d_surface = None
            if getattr(self, "stabilize_policy", None) is not None and self.stabilize_policy.telemetry:
                from woof.ad.gfs_v17.stabilize import format_telemetry_line, state_telemetry_record
                rec_t = state_telemetry_record(
                    k, "tl_step_end", dx, scalar_names=self.scalar_names,
                    slot_counts=getattr(self.physics_op, "last_slot_counts", None),
                    lagged_rate=d_rate,
                    pool=d_pool if isinstance(d_pool, Mapping) else None,
                )
                self.tl_telemetry.append(rec_t)
                print(format_telemetry_line(rec_t), flush=True)
        self.tl_pool = d_pool
        return dx

    def run_ad(self, xbar_N: Mapping[str, Any]) -> dict[str, Any]:
        """Coupled segmented reverse adjoint ``x_bar(N) -> x_bar(0)`` interleaved per step."""
        cp = _cp()
        xbar = {k: cp.asarray(xbar_N[k], dtype=cp.float64).copy() for k in PROG_KEYS}
        a_pool = self._pool_seed()
        a_rate = None
        self.ad_telemetry = []

        for k in reversed(range(self.nsteps)):
            # (0) The step after the microphysics, then phase two (TEMPO), reversed: the pool's adjoint of what step
            # k+1's land surface read -> TEMPO's surface adjoints; x_bar(k+1), those and the adjoint of the lagged
            # heating it made -> the adjoint of the post-dynamics state
            if self.phase2 is not None:
                a_surface = None
                if hasattr(self.physics_op, "after_microphysics_ad"):
                    a_surface, a_pool = self.physics_op.after_microphysics_ad(k, a_pool, self.dt)
                xbar = self._phase2_ad(k, xbar, a_rate, a_surface)
            # (1) Segmented dynamics + external_tendency reverse: (x_bar_dyn(k), T_bar_k)
            _engine().restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
            ext_dev = {fname: cp.asarray(harr, dtype=cp.float32) for fname, harr in self.ext_tables[k].items()}
            diabatic = self.lagged_in[k] if k < len(self.lagged_in) else None
            with self._new_ad_engine() as eng_d:
                self._mark_static(eng_d)
                in_arrs = _engine().dycore_state_arrays(self.dycore, include_saved=False)
                in_handles = eng_d.protect_state(in_arrs)
                ext_handles = eng_d.protect_state(ext_dev)
                diab_handle = eng_d.protect_state({"d": diabatic})["d"] if diabatic is not None else None
                with _engine().observing(self.dycore, self.obs_cache, eng_d):
                    eng_d.active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    self._run_dynamics_step_with_ext(ext_dev, self.obs_cache, diabatic=diabatic)
                    eng_d.active = False
                out_arrs = _engine().dycore_state_arrays(self.dycore, include_saved=True)
                for key in PROG_KEYS:
                    if key in out_arrs:
                        eng_d.add_grad(out_arrs[key], xbar[key])
                eng_d.reverse_all()
                xbar_dyn = {
                    key: (
                        eng_d.grad_view(in_handles[key], create=False).astype(cp.float64).copy()
                        if eng_d.grad_view(in_handles[key], create=False) is not None
                        else cp.zeros(in_arrs[key].shape, dtype=cp.float64)
                    )
                    for key in PROG_KEYS
                }
                atend = {
                    EXT_TO_TEND_KEY[fname]: (
                        eng_d.grad_view(ext_handles[fname], create=False).astype(cp.float64).copy()
                        if eng_d.grad_view(ext_handles[fname], create=False) is not None
                        else cp.zeros(ext_arr.shape, dtype=cp.float64)
                    )
                    for fname, ext_arr in ext_dev.items()
                }
                a_rate = None
                if diab_handle is not None:
                    g = eng_d.grad_view(diab_handle, create=False)
                    a_rate = g.astype(cp.float64).copy() if g is not None else None

            # (2) Physics reverse: (atm_bar, scal_bar) = P_k^T(T_bar_k)
            aatm, ascal, a_pool = self.physics_op.ad_step(k, atend, a_pool, self.dt)

            # (3) Prep reverse: x_bar_phys(k) = prep_k^T(atm_bar, scal_bar)
            _engine().restore_dycore_state(self.dycore, self.state_snaps[k], rebuild_saved=True)
            with self._new_ad_engine() as eng_p:
                self._mark_static(eng_p)
                in_arrs = _engine().dycore_state_arrays(self.dycore, include_saved=False)
                in_handles = eng_p.protect_state(in_arrs)
                with _engine().observing(self.dycore, self.obs_cache, eng_p):
                    eng_p.active = True
                    self.dycore.atmosphere.saved = self.dycore._rebuild_saved_diagnostics()
                    self._pin_start(k)
                    _, _, prepared = self._prepare_atm_scal(self.obs_cache)
                    eng_p.active = False
                # the temperature's reverse: the rule generated from the forward's kernel (window_rules)
                a_th, a_pi = WR.host_temperature_adjoint(prepared.th_p, prepared.pi_p, aatm["temperature"])
                a_pi = aatm["exner"] + a_pi
                eng_p.add_grad(prepared.th_p, a_th)
                eng_p.add_grad(prepared.pi_p, a_pi)
                eng_p.add_grad(prepared.u_p, aatm["u"])
                eng_p.add_grad(prepared.v_p, aatm["v"])
                eng_p.add_grad(prepared.pres_hyd_p, aatm["pressure"])
                eng_p.add_grad(prepared.pres2_hyd_p, aatm["p_interface"])
                eng_p.add_grad(prepared.z_p, aatm["z_interface"])
                for key, arr in (("w", prepared.w_p), ("rho_dry", prepared.rho_dry)):
                    if key in aatm:
                        eng_p.add_grad(arr, aatm[key])
                for nm in self.scalar_names:
                    if nm in ascal:
                        eng_p.add_grad(prepared.species_p[nm], ascal[nm])
                eng_p.reverse_all()
                xbar_phys = {
                    key: (
                        eng_p.grad_view(in_handles[key], create=False).astype(cp.float64).copy()
                        if eng_p.grad_view(in_handles[key], create=False) is not None
                        else cp.zeros(in_arrs[key].shape, dtype=cp.float64)
                    )
                    for key in PROG_KEYS
                }

            xbar = {key: xbar_dyn[key] + xbar_phys[key] for key in PROG_KEYS}
            if getattr(self, "stabilize_policy", None) is not None and self.stabilize_policy.telemetry:
                from woof.ad.gfs_v17.stabilize import format_telemetry_line, state_telemetry_record
                rec_a = state_telemetry_record(
                    k, "ad_step_end", xbar, scalar_names=self.scalar_names,
                    slot_counts=getattr(self.physics_op, "last_slot_counts", None),
                    lagged_rate=a_rate,
                    pool=a_pool if isinstance(a_pool, Mapping) else None,
                )
                self.ad_telemetry.append(rec_a)
                print(format_telemetry_line(rec_a), flush=True)
        return xbar


class CoupledDynamicsTwin:
    """Registry entry for the coupled MPAS dynamics + external_tendency_f32 (all 13 gfs_v17 fields) twin."""
    slot = "dynamics"
    forward = (
        "hexfile:cuda_driver.py",
        "hexfile:cuda_physics_v841.py",
        "hexfile:cuda_physics_prep_v841.py",
        "hexfile:ad/external_tendency.py",
        "hexfile:ad/compiled/kernels/mpas_dycore_ad.py",
        "hexfile:lagged_heating_v841.py",
    )
    reads = inputs = outputs = ()
    switches = ("MPAS dycore RK3 + scalar advection limiters held on trajectory (NativeCompiledAdjointEngine); phase "
                "two's carrier clamp held at the trajectory's sign bits")


TWINS = {"dynamics": CoupledDynamicsTwin}
