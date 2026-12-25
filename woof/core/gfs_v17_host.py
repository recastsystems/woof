"""The GFS v17 physics host on the column route (RunConfig physics_order = "gfs_v17_group"; experimental, opt-in).

A CCPP host keeps one pool of physics state keyed by standard name, sets it up once (the start fields), refreshes the
atmosphere and the clock every physics step, resets the step's interstitials, runs the radiation group on its
cadence and the physics group every step, and hands the dynamics the group's tendency.  This module is that host for
gfs_v17 on MPAS columns:

* the pool's shape and GFS v17's settings: ``woof/data/gfs_v17_pool_template.json`` (the reference harness's pool
  after GFS_time_vary_pre and GFS_phys_time_vary, 2,048 real columns of the 60 km case: every setting value and every
  array's dimensions; ``tools/gfs_v17_bind/gen_tables.py``);
* the start fields: the gfs_v17 start door's companion file ``<physics-init>.gfs_v17.nc`` (woof.gfs_v17_start),
  mapped to standard names below;
* each step: the atmosphere from the column seam's phase-one inputs (moist mass fractions, heights above the ground,
  longitude in [0, 2 pi)), GFS_time_vary_pre's clock, the surface interstitial reset, the radiation group every
  ``period_of_shortwave_radiation_calls`` (woof.core.gfs_radiation + woof.core.gfs_radiation_inputs, TEMPO's GFS
  radii), then :class:`woof.core.gfs_group.GfsGroup` with :mod:`woof.core.gfs_v17_bind`;
* after microphysics: the step's precipitation for the next step's surface (GFS_MP_generic_post's tprcp, srflag).

Nothing here runs unless the gfs_v17 row sets physics_order = "gfs_v17_group".
"""
from __future__ import annotations

import calendar
import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
HUGE = 9.9692099683868690e36
CON_G = 9.80665
CON_RD = 287.05
CON_CP = 1004.6
CON_RV = 461.50
ROCP = CON_RD / CON_CP

#: Template arrays the bound group never reads (no allocation): the forcing the photochemistry slot interpolates on
#: the card itself, the MG aerosol, the WAM heating table, the stochastic patterns.
_SKIP = {"ozone_forcing", "stratospheric_water_vapor_forcing", "mass_mixing_ratio_of_aerosol_from_gocart_or_merra2",
         "tendency_of_air_temperature_due_to_integrated_dynamics_through_earths_atmosphere",
         'convective_cloud_area_fraction', 'dissipation_estimate_of_air_temperature_at_model_layers', 'horizontal_atmosphere_momentum_diffusivity_for_dynamics', 'horizontal_atmosphere_tke_diffusivity_for_dynamics', 'horizontal_transfer_rate_of_tke_due_to_dynamics', 'ice_nucleation_number_from_climatology', 'process_split_cumulative_tendency_of_x_wind', 'process_split_cumulative_tendency_of_y_wind', 'radar_reflectivity_10cm', 'square_of_horizontal_shear_due_to_dynamics', 'square_of_vertical_shear_due_to_dynamics', 'tendency_of_activated_cloud_condensation_nuclei_from_climatology', 'tendency_of_air_temperature_due_to_longwave_heating_assuming_clear_sky_on_radiation_timestep', 'tendency_of_air_temperature_due_to_shortwave_heating_assuming_clear_sky_on_radiation_timestep', 'tendency_of_cloud_ice_mixing_ratio', 'tendency_of_cloud_liquid_water_mixing_ratio', 'tendency_of_graupel_mixing_ratio', 'tendency_of_mass_number_concentration_of_cloud_ice_water_crystals_in_air', 'tendency_of_mass_number_concentration_of_rain_water_in_air', 'tendency_of_rain_mixing_ratio', 'tendency_of_snow_mixing_ratio', 'tendency_of_x_wind_due_to_blocking_drag', 'tendency_of_x_wind_due_to_form_drag', 'tendency_of_x_wind_due_to_mesoscale_orographic_gravity_wave_drag', 'tendency_of_x_wind_due_to_small_scale_gravity_wave_drag', 'tendency_of_y_wind_due_to_blocking_drag', 'tendency_of_y_wind_due_to_form_drag', 'tendency_of_y_wind_due_to_mesoscale_orographic_gravity_wave_drag', 'tendency_of_y_wind_due_to_small_scale_gravity_wave_drag', 'unsmoothed_nonhydrostatic_upward_air_velocity'}

#: Companion (start door) field -> (standard name, scale).  Soil/snow layer fields are handled below.
_COMPANION = {
    "gfs_slmsk": ("area_type", 1.0), "gfs_landfrac": ("land_area_fraction", 1.0),
    "gfs_lakefrac": ("lake_area_fraction", 1.0), "gfs_fice": ("sea_ice_area_fraction_of_sea_area_fraction", 1.0),
    "gfs_tsfc": ("surface_skin_temperature", 1.0), "gfs_tsfco": ("sea_surface_temperature", 1.0),
    "gfs_tsfcl": ("surface_skin_temperature_over_land", 1.0), "gfs_tisfc": ("surface_skin_temperature_over_ice", 1.0),
    "gfs_zorlw": ("surface_roughness_length_over_water", 100.0), "gfs_zorll": ("surface_roughness_length_over_land", 100.0),
    "gfs_zorli": ("surface_roughness_length_over_ice", 100.0),
    "gfs_hice": ("sea_ice_thickness", 1.0), "gfs_tg3": ("deep_soil_temperature", 1.0),
    "gfs_canopy": ("canopy_water_amount", 1.0), "gfs_vfrac": ("vegetation_area_fraction", 1.0),
    "gfs_shdmin": ("min_vegetation_area_fraction", 1.0), "gfs_shdmax": ("max_vegetation_area_fraction", 1.0),
    "gfs_snoalb": ("upper_bound_of_max_albedo_assuming_deep_snow", 1.0),
    "gfs_f10m": ("ratio_of_wind_at_surface_adjacent_layer_to_wind_at_10m", 1.0),
    "gfs_ffmm": ("Monin_Obukhov_similarity_function_for_momentum", 1.0),
    "gfs_ffhh": ("Monin_Obukhov_similarity_function_for_heat", 1.0),
    "gfs_uustar": ("surface_friction_velocity", 1.0), "gfs_t2m": ("air_temperature_at_2m", 1.0),
    "gfs_q2m": ("specific_humidity_at_2m", 1.0),
    "gfs_tprcp": ("nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep", 1.0),
    "gfs_srflag": ("precipitation_type", 1.0), "gfs_snowd": ("lwe_surface_snow", 1.0),
    "gfs_vtype": ("vegetation_type_classification", 1.0), "gfs_stype": ("soil_type_classification", 1.0),
    "gfs_slope": ("surface_slope_classification", 1.0), "gfs_scolor": ("soil_color_classification", 1.0),
    "gfs_orog": ("height_above_mean_sea_level", 1.0),
}


def _template():
    return json.loads((DATA / "gfs_v17_pool_template.json").read_text())


def _ocean_requested() -> bool:
    """The opt-in coupled ocean's word (woof.core.gfs_v17_ocean_coupler); read here so a run without it imports
    nothing of the coupler."""
    import os
    return bool(os.environ.get("WOOF_GFS_V17_OCEAN_GRID", "").strip())


def _ocean_attach(host):
    """The coupled ocean for ``host`` when the run asked for it (experimental, opt-in), else None."""
    if not _ocean_requested():
        return None
    from woof.core.gfs_v17_ocean_coupler import attach
    return attach(host)


#: GFS pool entries held only for the derivative twins (woof.core.gfs_v17_bind.SURFACE_VEGTYPE: the surface
#: buffer's vegetation type after GFS_surface_generic_pre). A checkpoint does not carry them: each is written again by
#: the step's own arithmetic before anything reads it, so a gfs_v17 forecast's restart state is the same with the
#: derivative package installed as without it.
DERIVATIVE_ONLY_POOL_ENTRIES = ("__gfs_surface_vegtype_after_generic_pre__",)


def _ocean_mark(host, payload: dict) -> dict:
    """A coupled run's checkpoint payload with its ocean and ice (an uncoupled one is left exactly as it was)."""
    if getattr(host, "ocean", None) is not None:
        from woof.core.gfs_v17_ocean_coupler import COUPLED_KEY, STATE_KEY
        payload[COUPLED_KEY] = True
        payload[STATE_KEY] = host.ocean.export_state()
    return payload


def _ocean_of_checkpoint(payload):
    """The checkpoint's ocean state, or None when the run is uncoupled; a resume that cannot be coupled stops here."""
    if not (_ocean_requested() or (isinstance(payload, dict) and payload.get("ocean_coupled"))):
        return None
    from woof.core.gfs_v17_ocean_coupler import check_resume
    return check_resume(payload)


def _ocean_resume(host, state) -> None:
    """The ocean, the ice and the coupling clock go on where the checkpoint left them."""
    if state is not None:
        from woof.core.gfs_v17_ocean_coupler import resume
        resume(host, state)


def _rad_prep_only(rad, cols, ts):
    """Run ONLY gfs_rad_prep (~1.5 ms) to obtain (p_lev, p_lay, t_lay, relhum) for aerosol optics
    without running the LW/SW g-point solvers twice and without touching pinned gfs_radiation.py."""
    from woof.core import gfs_radiation as R
    cp = rad.cp
    rad._keep = []
    dt = rad.dt
    L = rad.nlay
    nc = int(cols["tsfc"].size)
    c = {k: cp.ascontiguousarray(cp.asarray(v, dtype=dt)) for k, v in cols.items()}
    w = {n: cp.empty((L, nc), dt) for n in rad.COLWORK_LAY}
    w["p_lev"] = cp.empty((L + 1, nc), dt)
    w["t_lev"] = cp.empty((L + 1, nc), dt)
    for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
        w[n] = cp.empty(nc, dt)
    w["cloudy_lw"] = cp.empty(nc, cp.int32)
    colin = rad._struct(rad.COLIN, dict(nc=nc, nlay=L, **c))
    colwork = rad._struct(rad.COLWORK, w)
    co2map = rad._arr(ts["co2map"])
    cfg = dict(
        lw_tmin=rad.lw["temp_ref_min"], lw_tmax=rad.lw["temp_ref_max"],
        lw_pmin=rad.lw["press_ref_min"], lw_pmax=rad.lw["press_ref_max"],
        radliq_lwr=rad.cl["radliq_lwr"], radliq_upr=rad.cl["radliq_upr"],
        radice_lwr=rad.cl["radice_lwr"], radice_upr=rad.cl["radice_upr"],
        con_g=R.CON_G, con_rd=R.CON_RD, con_eps=R.CON_EPS, con_epsm1=R.CON_EPSM1,
        con_fvirt=R.CON_FVIRT, con_epsqs=R.CON_EPSQS, con_ttp=R.CON_TTP,
        con_pi=R.CON_PI, alpha0=200.0, smear=1,
        tbpvs=rad.tbpvs_dev, nxpvs=rad.nxpvs, c1xpvs=rad.c1xpvs, c2xpvs=rad.c2xpvs,
        co2map=co2map, co2_glb_cyc=ts["co2glb"], prsco2=788.0,
        resco2_tmp=(180.0 / R.CON_PI) / 15.0, hfpi=0.5 * R.CON_PI,
        ch4=R.CH4VMR_DEF, n2o=R.N2OVMR_DEF, o2=R.O2VMR_DEF,
        sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"],
        solhr=ts["solhr"], anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
    )
    prepcfg = rad._struct(rad.PREPCFG, cfg)
    rad.mod.get_function("gfs_rad_prep")(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
    return w


class GfsV17Host:
    """The pool, the clock and the group for ``ncol`` MPAS columns of ``nlev`` layers."""

    def __init__(self, *, ncol, nlev, dt, start_time, latitude_deg, longitude_deg, cell_area_m2, terrain_height_m,
                 start_file, numerics="fast", radiation_data=None, cells=None, nmesh=None):
        import cupy as cp
        from woof.core import gfs_group, gfs_v17_bind
        self.cp = cp
        self.ncol, self.nlev, self.dt = int(ncol), int(nlev), float(dt)
        self.start_time = start_time
        self.numerics = numerics
        self.kdt = 0
        t = _template()
        self.f = f = {}
        for k, v in t["scalars"].items():
            f[k] = v
        for k, v in (
            ("vertical_layer_dimension", self.nlev),
            ("vertical_interface_dimension", self.nlev + 1),
            ("vertical_dimension_for_radiation", self.nlev),
            ("horizontal_dimension", self.ncol),
            ("horizontal_loop_extent", self.ncol),
            ("number_of_points_in_x_direction_for_this_MPI_rank", self.ncol),
            ("number_of_x_points_for_current_cubed_sphere_tile", self.ncol),
        ):
            if k in f:
                f[k] = v
        dims = dict(t["dims"])
        dims.update(col=self.ncol, lev=self.nlev, levi=self.nlev + 1)
        for k, (dnames, dtype) in t["arrays"].items():
            if k in _SKIP:
                continue
            shape = tuple(dims[d] for d in dnames)
            if "col" not in dnames:
                small = t.get("small", {}).get(k)
                if small is not None:
                    arr = np.asarray(small, dtype=dtype)
                    f[k] = cp.asarray(arr) if arr.shape == shape else cp.zeros(shape, dtype=dtype)
                else:
                    f[k] = cp.zeros(shape, dtype=dtype)
            else:
                f[k] = cp.zeros(shape, dtype=np.int32 if dtype.startswith("int") else np.float64)
        from woof.core.gfs_v17_bind import _SLICES, _TRACER_SLICES
        for name in list(_SLICES) + list(_TRACER_SLICES):
            if name in f and name not in ("surface_air_pressure", "surface_dimensionless_exner_function"):
                del f[name]                    # slices of the pool's own arrays, as the CCPP host passes them
        lat = np.radians(np.asarray(latitude_deg, np.float64).reshape(-1))
        lon = np.mod(np.radians(np.asarray(longitude_deg, np.float64).reshape(-1)), 2.0 * math.pi)
        area = np.asarray(cell_area_m2, np.float64).reshape(-1)
        put = lambda k, v: f.__setitem__(k, cp.asarray(np.ascontiguousarray(v)))
        put("latitude", lat); put("longitude", lon)
        put("latitude_in_degree", np.degrees(lat)); put("longitude_in_degree", np.degrees(lon))
        put("sine_of_latitude", np.sin(lat)); put("cosine_of_latitude", np.cos(lat))
        put("cell_area", area); put("characteristic_grid_lengthscale", np.sqrt(area))
        put("height_above_mean_sea_level", np.asarray(terrain_height_m, np.float64).reshape(-1))
        if cells is None:
            cells = registered_start_cells()
        if nmesh is None:
            nmesh = registered_start_nmesh()
        self.cells = np.arange(self.ncol, dtype=np.int64) if cells is None else np.asarray(cells, dtype=np.int64).reshape(-1)
        if self.cells.size != self.ncol:
            raise ValueError(f"GfsV17Host cells length {self.cells.size} != ncol {self.ncol}")
        self.nmesh = self.ncol if nmesh is None else int(nmesh)
        self._load_start(start_file)
        for name in ("timestep_for_physics", "timestep_for_dynamics"):
            f[name] = self.dt
        for name in ("number_of_timesteps_between_shortwave_radiation_calls",
                     "number_of_timesteps_between_longwave_radiation_calls"):
            f[name] = max(int(round(float(f["period_of_shortwave_radiation_calls"]) / self.dt)), 1)
        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        resolved_rad = ensure_radiation_data_dir(radiation_data, year=getattr(start_time, "year", None))
        self.binder = gfs_v17_bind.GfsV17Bindings(self.ncol, self.nlev, numerics=numerics,
                                                  radiation_data=resolved_rad)
        self.group = gfs_group.GfsGroup(self.binder.bindings_full())
        self.state = None
        self._rad = None
        self._rad_inputs = None
        self.radiation_data = resolved_rad
        self.ocean = _ocean_attach(self)

    # -- start fields -------------------------------------------------------------------------------
    def _load_start(self, path):
        import cupy as cp
        from netCDF4 import Dataset
        from woof.io.netcdf_serialization import netcdf4_session
        from woof.core.gfs_v17_bind import local_to_standard
        f = self.f
        with netcdf4_session(), Dataset(path) as d:
            d.set_auto_mask(False)

            idx = self.cells
            _full = (idx.size == self.nmesh and np.array_equal(idx, np.arange(self.ncol, dtype=np.int64)))

            def col(name):
                arr = np.asarray(d.variables[name][...], np.float64).reshape(-1)
                return arr[: self.ncol] if _full else arr[idx]

            for name, (std, scale) in _COMPANION.items():
                if name in d.variables and std in f:
                    f[std][...] = cp.asarray(col(name) * scale).astype(f[std].dtype)
            slmsk = col("gfs_slmsk")
            f["sea_land_ice_mask"][...] = cp.asarray(np.rint(slmsk).astype(np.int32))
            f["sea_area_fraction"][...] = cp.asarray(1.0 - col("gfs_landfrac") - col("gfs_lakefrac"))
            for k in range(4):
                f["soil_temperature"][k] = cp.asarray(col("gfs_stc%d" % (k + 1)))
                f["volume_fraction_of_condensed_water_in_soil"][k] = cp.asarray(col("gfs_smc%d" % (k + 1)))
                f["volume_fraction_of_unfrozen_water_in_soil"][k] = cp.asarray(col("gfs_slc%d" % (k + 1)))
            land = slmsk == 1
            icy = slmsk == 2
            weasd, snowd = col("gfs_weasd"), col("gfs_snowd")
            for std, val in (("lwe_thickness_of_surface_snow_amount", weasd),
                             ("lwe_surface_snow", snowd),
                             ("water_equivalent_accumulated_snow_depth_over_land", np.where(land, weasd, 0.0)),
                             ("surface_snow_thickness_water_equivalent_over_land", np.where(land, snowd, 0.0)),
                             ("water_equivalent_accumulated_snow_depth_over_ice", np.where(icy, weasd, 0.0)),
                             ("surface_snow_thickness_water_equivalent_over_ice", np.where(icy, snowd, 0.0))):
                if std in f:
                    f[std][...] = cp.asarray(val)
            ti = f.get("temperature_in_ice_layer")
            if ti is not None:
                ti[0] = cp.asarray(col("gfs_tiice1")); ti[1] = cp.asarray(col("gfs_tiice2"))
            # NSST and Noah-MP: the companion names are the schemes' own argument names, gfs_<name>
            for scheme in ("sfc_nst_pre", "sfc_nst", "sfc_nst_post", "noahmpdrv"):
                for local, std in local_to_standard(scheme).items():
                    name = "gfs_" + local
                    if name not in d.variables or std not in f:
                        continue
                    arr = np.asarray(d.variables[name][...], np.float64)
                    v = arr[: self.ncol] if _full else arr[idx]
                    v = v.reshape(v.shape[0], -1).T if v.ndim == 2 else v.reshape(-1)
                    f[std][...] = cp.asarray(np.ascontiguousarray(v)).astype(f[std].dtype)
            # the 24 orographic statistics of the GSL drag (GFS hprime order; nmtvr 24)
            # gwd_opt 2 reads the GSL large-scale set in rows 1-10 and the small-scale set in 15-24 (the drag
            # module's mesh_statics); elvmax is the maximum above the cell's mean surface, as GFS's is.
            hp = f["statistical_measures_of_subgrid_orography_collection_array"]
            order = ["gfs_var_ls", "gfs_oc1_ls", "gfs_oa1_ls", "gfs_oa2_ls", "gfs_oa3_ls", "gfs_oa4_ls", "gfs_ol1_ls",
                     "gfs_ol2_ls", "gfs_ol3_ls", "gfs_ol4_ls", "gfs_theta", "gfs_gamma", "gfs_sigma", None,
                     "gfs_varss", "gfs_oc1ss", "gfs_oa1ss", "gfs_oa2ss", "gfs_oa3ss", "gfs_oa4ss", "gfs_ol1ss",
                     "gfs_ol2ss", "gfs_ol3ss", "gfs_ol4ss"]
            for j, name in enumerate(order):
                if name is not None and name in d.variables:
                    hp[j] = cp.asarray(col(name))
            hp[13] = cp.asarray(np.maximum(col("gfs_elvmax") - col("gfs_orog"), 0.0))
            if "standard_deviation_of_subgrid_orography" in f:
                f["standard_deviation_of_subgrid_orography"][...] = hp[0]
            if "o3mr" in d.variables:
                _o3 = np.asarray(d.variables["o3mr"][0], np.float64)
                self.o3mr0 = _o3[: self.ncol] if _full else _o3[idx]
            else:
                self.o3mr0 = None
        # until radiation and Noah-MP write them: GFS's land and ice emissivity and a land albedo first guess
        for std, val in (("surface_longwave_emissivity_over_land", 0.95), ("surface_longwave_emissivity_over_ice", 0.96),
                         ("surface_longwave_emissivity_over_water", 0.97),
                         ("surface_albedo_direct_visible_over_land", 0.2), ("surface_albedo_diffuse_visible_over_land", 0.2),
                         ("surface_albedo_direct_NIR_over_land", 0.3), ("surface_albedo_diffuse_NIR_over_land", 0.3)):
            if std in f:
                f[std][...] = val
        lf, fi = f["land_area_fraction"], f["sea_ice_area_fraction_of_sea_area_fraction"]
        wf = (1.0 - lf) * (1.0 - fi)
        f["surface_roughness_length"][...] = (lf * f["surface_roughness_length_over_land"]
                                              + (1.0 - lf) * fi * f["surface_roughness_length_over_ice"]
                                              + wf * f["surface_roughness_length_over_water"])
        # the surface temperatures the composites start from
        f["surface_skin_temperature_over_water"][...] = cp.maximum(f["sea_surface_temperature"], 271.2)
        for std in ("surface_skin_temperature_after_iteration_over_water",):
            f[std][...] = f["surface_skin_temperature_over_water"]
        f["surface_skin_temperature_after_iteration_over_land"][...] = f["surface_skin_temperature_over_land"]
        f["surface_skin_temperature_after_iteration_over_ice"][...] = f["surface_skin_temperature_over_ice"]

    # -- each step ---------------------------------------------------------------------------------
    def _clock(self, elapsed):
        f = self.f
        self.kdt += 1
        kdt, dt = self.kdt, self.dt
        sec = elapsed
        f["index_of_timestep"] = kdt
        f["forecast_time"] = (sec + dt) / 3600.0
        f["forecast_time_on_previous_timestep"] = sec / 3600.0
        f["forecast_time_in_seconds"] = sec
        f["flag_for_first_timestep"] = 1 if kdt == 1 else 0
        valid = self.start_time + timedelta(seconds=sec)
        f["forecast_utc_hour"] = valid.hour + valid.minute / 60.0 + valid.second / 3600.0
        doy = valid.timetuple().tm_yday
        f["forecast_julian_day"] = (doy - 1) + f["forecast_utc_hour"] / 24.0
        # the pool template is of 2024: a run in another year kept its 366 days
        f["number_of_days_in_current_year"] = 366 if calendar.isleap(valid.year) else 365
        f["date_and_time_of_forecast_in_united_states_order"] = self.cp.asarray(
            np.array([valid.year, valid.month, valid.day, 0, valid.hour, valid.minute, valid.second, 0], np.int32))
        s = self.start_time
        f["date_and_time_at_model_initialization_in_iso_order"] = self.cp.asarray(
            np.array([s.year, s.month, s.day, 0, s.hour, s.minute, 0, 0], np.int32))
        f["date_and_time_at_model_initialization_in_united_states_order"] = self.cp.asarray(
            np.array([s.hour, s.month, s.day, s.year], np.int32))
        return valid

    def _atmosphere(self, *, u, v, theta, pressure, pressure_interface, z_interface, w, rho_dry, species, exner):
        """GFS's step-start state from the seam's inputs (cupy (nz, ncol) float32)."""
        cp = self.cp
        f = self.f
        d = cp.float64
        p = cp.asarray(pressure, d)
        pi = cp.asarray(pressure_interface, d)
        ex = cp.asarray(exner, d)
        t = cp.asarray(theta, d) * ex
        zi = cp.asarray(z_interface, d)
        zi = zi - zi[0:1]
        rv = cp.maximum(cp.asarray(species["qv"], d), 0.0)
        tr = f["physics_timestep_initial_tracer_concentration"]
        order = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr")
        for n, name in enumerate(order):
            if name not in species:
                tr[n] = 0.0
                continue
            r = cp.asarray(species[name], d)
            tr[n] = r if name == "tke_edmf" else r / (1.0 + rv)
        f["tracer_concentration"][...] = tr
        for cur, start, val in (("air_temperature", "physics_timestep_initial_air_temperature", t),
                                ("x_wind", "physics_timestep_initial_x_wind", cp.asarray(u, d)),
                                ("y_wind", "physics_timestep_initial_y_wind", cp.asarray(v, d))):
            f[start][...] = val
            f[cur][...] = val
        f["air_pressure"][...] = p
        f["air_pressure_at_interface"][...] = pi
        f["dimensionless_exner_function"][...] = (p / 1.0e5) ** ROCP
        if "dimensionless_exner_function_at_interface" in f:
            f["dimensionless_exner_function_at_interface"][...] = (pi / 1.0e5) ** ROCP
        f["geopotential_at_interface"][...] = zi * CON_G
        f["geopotential"][...] = 0.5 * (f["geopotential_at_interface"][:-1] + f["geopotential_at_interface"][1:])
        wl = 0.5 * (cp.asarray(w, d)[1:] + cp.asarray(w, d)[:-1])
        rho = cp.asarray(rho_dry, d) * (1.0 + rv)
        f["lagrangian_tendency_of_air_pressure"][...] = -rho * CON_G * wl
        exi0 = (pi[0] / 1.0e5) ** ROCP
        ex0 = f["dimensionless_exner_function"][0]
        f["surface_air_pressure"][...] = pi[0]
        for std, val in (("physics_timestep_initial_air_temperature_at_surface_adjacent_layer", t[0]),
                         ("physics_timestep_initial_specific_humidity_at_surface_adjacent_layer", tr[0][0]),
                         ("physics_timestep_initial_x_wind_at_surface_adjacent_layer", f["x_wind"][0]),
                         ("physics_timestep_initial_y_wind_at_surface_adjacent_layer", f["y_wind"][0]),
                         ("x_wind_at_surface_adjacent_layer", f["x_wind"][0]),
                         ("y_wind_at_surface_adjacent_layer", f["y_wind"][0]),
                         ("air_temperature_at_surface_adjacent_layer", t[0]),
                         ("air_pressure_at_surface_adjacent_layer", p[0]),
                         ("dimensionless_exner_function_at_surface_adjacent_layer", ex0),
                         ("surface_dimensionless_exner_function", exi0),
                         ("ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer", exi0 / ex0),
                         ("height_above_ground_at_lowest_model_layer", 0.5 * zi[1])):
            if std in f:
                f[std][...] = val
        self._exner_mpas = ex

    def _reset(self):
        """The surface interstitials GFS resets every physics step (GfsSurface.interstitial_reset's lists, by
        their standard names), and the convective tracer array."""
        from woof.core.gfs_surface import _RESET_HUGE, _RESET_ONE, _RESET_ZERO
        from woof.core.gfs_v17_bind import surface_map
        f = self.f
        names = {}
        for m in surface_map().values():
            for fld, a in m.items():
                names.setdefault(fld, a["standard_name"])
        for lst, val in ((_RESET_HUGE, HUGE), (_RESET_ZERO, 0.0), (_RESET_ONE, 1.0)):
            for fld in lst:
                std = names.get(fld)
                if std in f and hasattr(f[std], "shape"):
                    f[std][...] = val

    def radiation_due(self) -> bool:
        n = int(round(float(self.f["period_of_shortwave_radiation_calls"]) / self.dt))
        return n <= 1 or (self.kdt % n) == 1

    def radiation_due_next(self) -> bool:
        """Whether the step about to run (kdt + 1) is a radiation step."""
        n = int(round(float(self.f["period_of_shortwave_radiation_calls"]) / self.dt))
        return n <= 1 or ((self.kdt + 1) % n) == 1

    def phase_one(self, *, elapsed, seam_state, **inputs):
        """One GFS v17 physics step on the seam's inputs; returns {dtheta, du, dv, d<species>} (1/s)."""
        from woof.core.gfs_group import StepContext
        from woof.core.gfs_state import GfsState
        cp = self.cp
        f = self.f
        valid = self._clock(float(elapsed))
        self._atmosphere(**inputs)
        if self.kdt == 1:
            # the vertical coordinate the drag's NGW set-up reads: MPAS is height based, so a pure sigma that no
            # column of the start moves (woof.core.gfs_v17_whole_mesh.drag_sigma)
            from woof.core import gfs_v17_whole_mesh
            f["sigma_pressure_hybrid_coordinate_a_coefficient"][...] = 0.0
            b = gfs_v17_whole_mesh.drag_sigma(f["air_pressure_at_interface"],
                                              f["geopotential_at_interface"] / CON_G, nmesh=self.nmesh)
            f["sigma_pressure_hybrid_coordinate_b_coefficient"][...] = b
            f["sigma_pressure_hybrid_vertical_coordinate"][...] = b
        self._reset()
        self.radiation_ran = self.radiation_due()
        if self.radiation_ran:
            self._radiation(seam_state, valid)
        if self.state is None:
            self.state = GfsState(fields=f)
        ctx = StepContext(dt=self.dt, kdt=self.kdt, extra={"dtf": self.dt})
        self.group.run(self.state, ctx)
        rdt = 1.0 / self.dt
        cp.get_default_memory_pool().free_all_blocks()
        out = {
            "dtheta": ((f["air_temperature"] - f["physics_timestep_initial_air_temperature"]) / self._exner_mpas * rdt).astype(cp.float32),
            "du": ((f["x_wind"] - f["physics_timestep_initial_x_wind"]) * rdt).astype(cp.float32),
            "dv": ((f["y_wind"] - f["physics_timestep_initial_y_wind"]) * rdt).astype(cp.float32),
        }
        q0 = f["physics_timestep_initial_tracer_concentration"]
        q1 = f["tracer_concentration"]
        # GFS moves its tracers on the layer mass of the step start, M = dp/g = rho_dry (1 + r_v) dz, which no scheme
        # of the group changes; the dynamics multiplies a tendency by the dry mass Md = rho_dry dz = M (1 - q0_v).
        # A tracer's change M (q1 - q0) is therefore Md (q1 - q0) / (1 - q0_v), for vapour and for all the rest.
        # THE BREAKAGE THIS PREVENTS: dividing the new fractions by 1 - q1_v (the dry share of the NEW vapour) added
        # 1/(1 - q1_v) of every vapour change, up to 2 % more than the surface evaporated and the convection rained
        # out, and made or took condensate and ozone wherever vapour alone changed.
        inv0 = 1.0 / (1.0 - q0[0])
        for n, name in enumerate(("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr")):
            if name == "tke_edmf":
                out["d" + name] = ((q1[n] - q0[n]) * rdt).astype(cp.float32)
            else:
                out["d" + name] = (((q1[n] - q0[n]) * inv0) * rdt).astype(cp.float32)
        del inv0
        return out

    # -- radiation ---------------------------------------------------------------------------------
    def _radiation(self, seam_state, valid):
        """The GFS v17 radiation group on this step's state (woof.core.gfs_radiation; its inputs
        woof.core.gfs_radiation_inputs; TEMPO's GFS v17 effective radii)."""
        cp = self.cp
        f = self.f
        from woof.core.gfs_radiation import GfsRadiation
        from woof.core.gfs_radiation_inputs import GfsRadiationInputs
        prec = "double" if self.numerics == "strict" else "single"
        if self._rad is None:
            from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
            rad_dir = ensure_radiation_data_dir(self.radiation_data, year=valid.year)
            from woof.core import gfs_v17_lid   # clear layers that close the column above a low model top
            self._rad = gfs_v17_lid.build(GfsRadiation, self.nlev, numerics=self.numerics, precision=prec,
                                          data_dir=rad_dir, top_pa=1.0e5 * float(f["sigma_pressure_hybrid_vertical_coordinate"][-1]))
            self._rad_inputs = GfsRadiationInputs(cp.asnumpy(f["latitude"]), cp.asnumpy(f["longitude"]),
                                                  self._rad.dir, fast=(prec == "single"))
        rad, inp = self._rad, self._rad_inputs
        tr = f["tracer_concentration"]
        n = self.ncol
        effc = cp.asarray(seam_state.effc, cp.float64).reshape(self.nlev, n)
        effi = cp.asarray(seam_state.effi, cp.float64).reshape(self.nlev, n)
        effs = cp.asarray(seam_state.effs, cp.float64).reshape(self.nlev, n)
        landfrac = f["land_area_fraction"]
        sfc = {"landfrac": landfrac, "lakefrac": f["lake_area_fraction"],
               "fice": f["sea_ice_area_fraction_of_sea_area_fraction"],
               # GFS_radiation_surface snodi = surface_snow_thickness_water_equivalent_over_ice, in mm (setalb
               # asnow = 0.02*snodi); lwe_surface_snow * 1e-3 was the all-surface depth in m: no snow on sea ice
               "snodi": f["surface_snow_thickness_water_equivalent_over_ice"],
               "zorl": f["surface_roughness_length"], "hprime": f["statistical_measures_of_subgrid_orography_collection_array"][0],
               "tsfg": f["surface_skin_temperature"], "tisfc": f["surface_skin_temperature_over_ice"],
               "sncovr_ice": f.get("surface_snow_area_fraction_over_ice", cp.zeros(n)), "albdvis_lnd": f.get("surface_albedo_direct_visible_over_land", cp.full(n, 0.2)),
               "albdnir_lnd": f.get("surface_albedo_direct_NIR_over_land", cp.full(n, 0.3)),
               "albivis_lnd": f.get("surface_albedo_diffuse_visible_over_land", cp.full(n, 0.2)),
               "albinir_lnd": f.get("surface_albedo_diffuse_NIR_over_land", cp.full(n, 0.3)),
               "semis_lnd": f["surface_longwave_emissivity_over_land"], "semis_ice": f["surface_longwave_emissivity_over_ice"]}
        y, m, d, h, mi = valid.year, valid.month, valid.day, valid.hour, valid.minute
        st, coszen, _ = inp.sun(y, m, d, h, mi)
        srf = inp.surface(sfc, coszen)
        s = self.start_time
        sec = (valid - s).total_seconds()
        ts = rad.time_scalars((s.hour, s.month, s.day, s.year), (y, m, d, 0, h, mi, 0, 0), sec, self.dt)
        cols = {"prsl": f["air_pressure"], "prsi": f["air_pressure_at_interface"], "tgrs": f["air_temperature"],
                "q": tr[0], "o3": tr[9], "qc": tr[1], "qi": tr[3], "qr": tr[2], "qs": tr[4],
                "effc": effc, "effi": effi, "effs": effs,
                "cnvw": f.get("convective_cloud_condensate_mixing_ratio", cp.zeros((self.nlev, n))),
                "tsfc": f["surface_skin_temperature"], "semis": srf["semis"],
                "lat": f["latitude"], "lon": f["longitude"],
                "alb_nir_dir": srf["sfc_alb_nir_dir"], "alb_nir_dif": srf["sfc_alb_nir_dif"],
                "alb_vis_dir": srf["sfc_alb_uvvis_dir"], "alb_vis_dif": srf["sfc_alb_uvvis_dif"]}
        # MERRA-2 aerosol optics (iaer 1011) on GFS_rrtmgp_pre's layer state, chunked by columns so
        # high-resolution multi-GPU ranks (e.g., 15 km ~664k cols/rank) keep aerosol band temporaries <3 GiB
        # while remaining bit-identical (every column is independent; self.cells[c0:c1] preserves McICA seeds).
        from woof.core.gfs_radiation import CON_FVIRT
        T = lambda a: cp.ascontiguousarray(cp.asarray(a).T)                 # (lev, col) <-> (col, lev)
        B = lambda a: cp.ascontiguousarray(a.transpose(2, 1, 0))           # (col, lev, band) -> (band, lev, col)
        _ch = 65536
        olr = cp.empty(n, cp.float64)
        for c0 in range(0, n, _ch):
            c1 = min(n, c0 + _ch)
            sl = slice(c0, c1)
            cc = {k: (cp.ascontiguousarray(v[:, sl]) if v.ndim == 2 else cp.ascontiguousarray(v[sl])) for k, v in cols.items()}
            c_ids = self.cells[c0:c1]
            prs = _rad_prep_only(rad, cc, ts)
            amix = inp.aerosol_mixing_ratios(T(f["air_pressure"][:, sl]), y, m, d, h, col_slice=sl)
            opt = inp.aerosol_optics(amix, T(prs["p_lev"]), T(prs["p_lay"]),
                                     T(prs["t_lay"] * (1.0 + CON_FVIRT * tr[0][:, sl])), T(prs["relhum"]))
            del amix, prs
            aer = {"lw_tau": B(opt["aerlw_tau"]), "sw_tau": B(opt["aersw_tau"]), "sw_ssa": B(opt["aersw_ssa"]),
                   "sw_g": B(opt["aersw_g"])}
            del opt
            o = rad.run(cc, ts, c_ids, self.nmesh, aer=aer)
            del aer, cc
            for std, key in (("tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep", "htrsw"),
                             ("tendency_of_air_temperature_due_to_longwave_heating_on_radiation_timestep", "htrlw"),
                             ("surface_downwelling_longwave_flux_on_radiation_timestep", "sfcdlw"),
                             ("surface_upwelling_longwave_flux_on_radiation_timestep", "sfculw"),
                             ("surface_downwelling_shortwave_flux_on_radiation_timestep", "sfcdsw"),
                             ("surface_net_downwelling_shortwave_flux_on_radiation_timestep", "sfcnsw"),
                             ("surface_downwelling_shortwave_flux_on_radiation_timestep_assuming_clear_sky", "sfcdswc"),
                             ("cosine_of_solar_zenith_angle_for_daytime_points_on_radiation_timestep", "coszen"),
                             ("air_temperature_at_surface_adjacent_layer_on_radiation_timestep", "tsfa")):
                if std in f:
                    val = cp.asarray(o[key], cp.float64)
                    if f[std].ndim == 2:
                        f[std][:, sl] = val
                    else:
                        f[std][sl] = val
            for std, key, alb in (("surface_downwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm", None),
                                  ("surface_downwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf", None),
                                  ("surface_downwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm", None),
                                  ("surface_downwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf", None),
                                  ("surface_upwelling_direct_nir_shortwave_flux_on_radiation_timestep", "nirbm", "sfc_alb_nir_dir"),
                                  ("surface_upwelling_diffuse_nir_shortwave_flux_on_radiation_timestep", "nirdf", "sfc_alb_nir_dif"),
                                  ("surface_upwelling_direct_uv_and_vis_shortwave_flux_on_radiation_timestep", "visbm", "sfc_alb_uvvis_dir"),
                                  ("surface_upwelling_diffuse_uv_and_vis_shortwave_flux_on_radiation_timestep", "visdf", "sfc_alb_uvvis_dif")):
                if std in f:
                    v = cp.asarray(o[key], cp.float64)
                    f[std][sl] = v if alb is None else v * srf[alb][sl]
            olr[sl] = cp.asarray(o["topflw_up"], cp.float64)
            del o
        cp.get_default_memory_pool().free_all_blocks()
        for std, key in (("surface_longwave_emissivity_over_water", "semis_wat"),
                         ("surface_longwave_emissivity_over_ice", "semis_ice"),
                         ("surface_longwave_emissivity", "semis")):
            if std in f:
                f[std][...] = cp.asarray(srf[key], cp.float64)
        # The history's outgoing longwave (driver field olr) is GFS_radiation_post's top-of-atmosphere upward
        # longwave flux (topflw%upfxc), held between radiation calls as the radiation slot always held it.
        # THE BREAKAGE THIS PREVENTS (fold check, int 3fdd5c9c6b, 60 km 5 days): every gfs_v17 history frame
        # carried olr = 0 and the map door's OLR map was blank, because the old RRTMGP slot that fills it is not
        # run under physics_order gfs_v17_group.
        # Chunked by columns since 22ccee171e: each chunk's top-of-atmosphere upward longwave goes into its slice.
        self.olr = olr
        f["equation_of_time"] = float(ts["slag"])
        f["sine_of_solar_declination_angle"] = float(ts["sdec"])
        f["cosine_of_solar_declination_angle"] = float(ts["cdec"])

    # -- after microphysics ------------------------------------------------------------------------
    def after_microphysics(self, *, rain_m, frozen_fraction, snow_m=None, graupel_m=None, ice_m=None,
                           rain0_m=None, refl_10cm=None):
        """Run GFS_MP_generic_post (buckets, precip type, Noah-MP *prv rates, pwat, tprcp, srflag)
        and maximum_hourly_diagnostics on the step's TEMPO precipitation outputs."""
        cp = self.cp
        f = self.f
        from woof.core import gfs_mp_post as mp_post
        from woof.core.gfs_v17_bind import get, local_to_standard, need, put, scalar
        rain1 = cp.maximum(cp.asarray(rain_m, cp.float64).reshape(self.ncol), 0.0)
        snow0 = cp.zeros(self.ncol, cp.float64) if snow_m is None else cp.maximum(
            cp.asarray(snow_m, cp.float64).reshape(self.ncol), 0.0)
        graupel0 = cp.zeros(self.ncol, cp.float64) if graupel_m is None else cp.maximum(
            cp.asarray(graupel_m, cp.float64).reshape(self.ncol), 0.0)
        ice0 = cp.zeros(self.ncol, cp.float64) if ice_m is None else cp.maximum(
            cp.asarray(ice_m, cp.float64).reshape(self.ncol), 0.0)
        rain0 = (cp.maximum(rain1 - snow0 - graupel0 - ice0, 0.0) if rain0_m is None
                 else cp.maximum(cp.asarray(rain0_m, cp.float64).reshape(self.ncol), 0.0))
        sr = cp.asarray(frozen_fraction, cp.float64).reshape(self.ncol)
        put(f, "lwe_thickness_of_explicit_precipitation_amount", rain1)
        put(f, "lwe_thickness_of_explicit_rain_amount", rain0)
        put(f, "lwe_thickness_of_snow_amount", snow0)
        put(f, "lwe_thickness_of_graupel_amount", graupel0)
        put(f, "lwe_thickness_of_ice_amount", ice0)
        put(f, "ratio_of_snowfall_to_rainfall", sr)

        n = local_to_standard("GFS_MP_generic_post")
        s = "GFS_MP_generic_post"
        gq0 = need(f, "tracer_concentration", s)
        ntcw = int(scalar(f, "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array", 2))
        nncl = int(scalar(f, "number_of_condensate_species", 5))
        q_list = [gq0[0]] + [gq0[ntcw - 1 + c] for c in range(nncl)]
        acc = cp.stack([cp.ascontiguousarray(need(f, n[k], s), dtype=cp.float64) for k in mp_post.ACC])
        cnv_b = cp.ascontiguousarray(need(f, n["cnvprcpb"], s), dtype=cp.float64)
        tot_b = cp.ascontiguousarray(need(f, n["totprcpb"], s), dtype=cp.float64)
        nbuckets = int(cnv_b.shape[0]) if cnv_b.ndim == 2 else 1
        buckets = cp.stack([cnv_b.reshape(nbuckets, self.ncol), tot_b.reshape(nbuckets, self.ncol)])
        refl_c = None if refl_10cm is None else cp.ascontiguousarray(cp.asarray(refl_10cm, cp.float64))
        out = mp_post.mp_generic_post_tempo(
            dtp=self.dt,
            rainc=need(f, n["rainc"], s),
            rain1=rain1, rain0=rain0, snow0=snow0, ice0=ice0, graupel0=graupel0,
            tsfc=need(f, n["tsfc"], s), t2m=need(f, n["t2m"], s), dpt2m=need(f, n["dpt2m"], s),
            u10m=need(f, n["u10m"], s), v10m=need(f, n["v10m"], s), lsmask=need(f, n["lsmask"], s),
            prsl=need(f, n["prsl"], s), dell=need(f, n["del"], s), q=q_list,
            phil=need(f, n["phil"], s), gt0=need(f, n["gt0"], s), htop=need(f, n["htop"], s),
            refl_10cm=refl_c, acc=acc, buckets=buckets, nbuckets=nbuckets,
            con_g=float(scalar(f, "gravitational_acceleration", CON_G)),
            con_t0c=float(scalar(f, "temperature_at_zero_celsius", 273.15)),
            rainmin=float(scalar(f, "lwe_thickness_of_minimum_rain_amount", 1.0e-13)),
            frain=1.0,
        )
        for k in ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "pwat"):
            put(f, n[k], out[k])
        for k in mp_post.PRV:
            put(f, n[k], out[k])
        if bool(scalar(f, "flag_for_diagnostics", True)):
            for j, k in enumerate(mp_post.ACC):
                put(f, n[k], out["acc"][j])
            put(f, n["cnvprcpb"], out["buckets"][0].reshape(cnv_b.shape))
            put(f, n["totprcpb"], out["buckets"][1].reshape(tot_b.shape))

        # maximum_hourly_diagnostics (reset every 3600 s per CCPP_typedefs max_hourly_reset)
        nm = local_to_standard("maximum_hourly_diagnostics")
        sm = "maximum_hourly_diagnostics"
        maxima = cp.stack([cp.ascontiguousarray(need(f, nm[k], sm), dtype=cp.float64) for k in mp_post.MAX])
        reset = mp_post.hourly_reset_due(self.kdt, self.dt)
        f["flag_reset_maximum_hourly_fields"] = 1 if reset else 0
        mp_post.maximum_hourly(
            dtp=self.dt, reset=reset,
            u10m=need(f, nm["u10m"], sm), v10m=need(f, nm["v10m"], sm),
            pgr=need(f, nm["pgr"], sm), gt0_lowest=need(f, nm["gt0"], sm)[0],
            t2m=need(f, nm["t2m"], sm), q2m=need(f, nm["q2m"], sm),
            rain=need(f, nm["rain"], sm), maxima=maxima,
        )
        for j, k in enumerate(mp_post.MAX):
            put(f, nm[k], maxima[j])
        ocean = getattr(self, "ocean", None)
        if ocean is not None:
            ocean.after_step(f, dt=self.dt, kdt=self.kdt)

    # -- checkpoint / restart (Item #6) ------------------------------------------------------------
    def export_state(self) -> dict:
        """Serialize the GFS group's persistent pool (host arrays + scalars + clock) for a checkpoint."""
        cp = self.cp
        from woof.core.gfs_v17_bind import _SLICES, _TRACER_SLICES
        slice_keys = set(_SLICES) | set(_TRACER_SLICES)
        arrays = {}
        scalars = {}
        views = []
        for k, v in self.f.items():
            if k in DERIVATIVE_ONLY_POOL_ENTRIES:
                # THE BREAKAGE THIS PREVENTS: the surface twins' copy of the vegetation type (written at
                # GFS_surface_generic_pre every step) went into every checkpoint and into the backend restart
                # state the multi-rank boundary writer hashes, so installing the derivative package changed a
                # forecast's restart bytes (60 km, 6 h, 1 Dec: history files equal, checkpoint and boundary
                # fingerprints not).
                continue
            if k in slice_keys and getattr(v, "base", None) is not None:
                # Never serialize a live slice view (e.g., specific_humidity -> tracer_concentration[0])
                # as a detached copy; restore re-binds it as a live view of the owning array.
                views.append(k)
                continue
            if hasattr(v, "shape") and getattr(v, "ndim", 0) > 0:
                arrays[k] = np.ascontiguousarray(cp.asnumpy(v))
            elif hasattr(v, "item"):
                scalars[k] = v.item()
            else:
                scalars[k] = v
        olr = getattr(self, "olr", None)
        return _ocean_mark(self, {
            "schema": "gpuwm.gfs_v17_host/v1",
            "ncol": int(self.ncol),
            "nlev": int(self.nlev),
            "dt": float(self.dt),
            "kdt": int(self.kdt),
            "radiation_ran": bool(getattr(self, "radiation_ran", False)),
            "olr": None if olr is None else np.ascontiguousarray(cp.asnumpy(olr)),
            "views": views,
            "scalars": scalars,
            "arrays": arrays,
        })

    def restore_state(self, payload: dict) -> None:
        """Restore a checkpointed GFS group pool in place (preserving exact array dtypes and live views)."""
        ocean_state = _ocean_of_checkpoint(payload)
        cp = self.cp
        if not isinstance(payload, dict) or payload.get("schema") != "gpuwm.gfs_v17_host/v1":
            raise ValueError(f"unsupported gfs_v17_host restart payload: {payload.get('schema') if isinstance(payload, dict) else type(payload)}")
        if int(payload["ncol"]) != self.ncol or int(payload["nlev"]) != self.nlev:
            raise ValueError(
                f"gfs_v17_host restart shape ({payload['ncol']}, {payload['nlev']}) != live ({self.ncol}, {self.nlev})")
        self.kdt = int(payload["kdt"])
        self.radiation_ran = bool(payload.get("radiation_ran", False))
        olr = payload.get("olr")
        if olr is not None:
            self.olr = cp.ascontiguousarray(cp.asarray(olr))
        f = self.f
        for k, v in payload["scalars"].items():
            f[k] = v
        for k, arr in payload["arrays"].items():
            src_arr = np.asarray(arr)
            if k in f and hasattr(f[k], "shape") and f[k].shape == src_arr.shape and f[k].dtype == src_arr.dtype:
                f[k][...] = cp.asarray(src_arr)
            else:
                f[k] = cp.ascontiguousarray(cp.asarray(src_arr))
        from woof.core.gfs_v17_bind import get as _pool_get
        for k in payload.get("views", ()):
            f.pop(k, None)
            v = _pool_get(f, k)
            if v is not None:
                f[k] = v
        _ocean_resume(self, ocean_state)


import threading as _threading
_START_LOCAL = _threading.local()
_START = {"path": None, "cells": None, "nmesh": None}


def register_start_file(path, *, cells=None, nmesh=None) -> None:
    """The gfs_v17 start door's companion file of the forecast about to be built (the hex forecast driver
    and same-host rank constructor register it beside the init they open; physics_order "gfs_v17_group" reads it)."""
    p = None if path is None else str(path)
    c = None if cells is None else np.asarray(cells, dtype=np.int64).reshape(-1)
    n = None if nmesh is None else int(nmesh)
    _START["path"], _START["cells"], _START["nmesh"] = p, c, n
    _START_LOCAL.path, _START_LOCAL.cells, _START_LOCAL.nmesh = p, c, n
    from woof.core import gfs_v17_whole_mesh
    gfs_v17_whole_mesh.clear()     # a new forecast: no whole-mesh values until its rank driver registers them


def registered_start_file():
    return getattr(_START_LOCAL, "path", None) or _START["path"]


def registered_start_cells():
    c = getattr(_START_LOCAL, "cells", None)
    return _START["cells"] if c is None else c


def registered_start_nmesh():
    n = getattr(_START_LOCAL, "nmesh", None)
    return _START["nmesh"] if n is None else n
