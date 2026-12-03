#!/usr/bin/env python3
"""Build a noahmpdrv columns file (harness layout: CCPP standard names, Fortran (col,...) order) from the
c55 60 km case's own state: the init file (statics, soil liquid, deep soil T) and one hourly history frame
(lowest-level atmosphere, radiation, precipitation over the hour, soil, snow, skin).  The Noah-MP prognostic
state is set by GFS's own cold start (ccpp-physics GFS_phys_time_vary.fv3.F90, noahmp_init block, written
out here in numpy).  The option set is GFS v17's (the CCPP SCM namelist input_GFS_v17_p8_ugwpv1_tempo.nml, NCAR/ccpp-scm 23afadd4)."""
import argparse, math
import numpy as np
import netCDF4 as nc

GFS_V17_OPTIONS = {  # iopt word -> value (the CCPP SCM namelist input_GFS_v17_p8_ugwpv1_tempo.nml, NCAR/ccpp-scm 23afadd4)
    "dveg": 4, "crs": 2, "btr": 1, "run": 1, "sfc": 3, "frz": 1, "inf": 1, "rad": 3, "alb": 1,
    "snf": 4, "tbot": 2, "stc": 3, "trs": 2, "diag": 2,
}
STD_OPT = {
    "dveg": "control_for_land_surface_scheme_dynamic_vegetation",
    "crs": "control_for_land_surface_scheme_canopy_stomatal_resistance",
    "btr": "control_for_land_surface_scheme_soil_moisture_factor_stomatal_resistance",
    "run": "control_for_land_surface_scheme_runoff_and_groundwater",
    "sfc": "control_for_land_surface_scheme_surface_layer_drag_coefficient",
    "frz": "control_for_land_surface_scheme_supercooled_liquid_water",
    "inf": "control_for_land_surface_scheme_frozen_soil_permeability",
    "rad": "control_for_land_surface_scheme_radiative_transfer",
    "alb": "control_for_land_surface_scheme_surface_snow_albedo",
    "snf": "control_for_land_surface_scheme_precipitation_type_partition",
    "tbot": "control_for_land_surface_scheme_lower_boundary_soil_temperature",
    "stc": "control_for_land_surface_scheme_soil_and_snow_temperature_time_integration",
    "trs": "control_for_land_surface_scheme_surface_thermal_roughness",
    "diag": "control_for_land_surface_scheme_surface_diagnose_approach",
}
# physcons.F90 (ccpp-physics hooks) values
CON = dict(con_g=9.80665, con_rd=2.8705e2, con_rv=4.6150e2, con_cp=1.0046e3, con_hvap=2.5e6, con_hfus=3.3358e5,
           con_jcal=4.1855, rhoh2o=1000.0)
CON["con_eps"] = CON["con_rd"] / CON["con_rv"]
CON["con_epsm1"] = CON["con_rd"] / CON["con_rv"] - 1.0
CON["con_fvirt"] = CON["con_rv"] / CON["con_rd"] - 1.0


def coszen(lat, lon, doy, hour_utc):
    # simple astronomy, input data only
    g = 2 * math.pi / 366 * (doy - 1 + (hour_utc - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = (hour_utc / 24.0) * 2 * math.pi + lon - math.pi
    return np.sin(lat) * math.sin(decl) + np.cos(lat) * math.cos(decl) * np.cos(ha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--hist", required=True, help="history frame at the valid hour")
    ap.add_argument("--hist-prev", required=True, help="history frame one hour earlier (precip over the hour)")
    ap.add_argument("--hour", type=float, required=True)
    ap.add_argument("--doy", type=int, default=142)
    ap.add_argument("--dt", type=float, default=360.0)
    ap.add_argument("--ncol", type=int, default=2048)
    ap.add_argument("--table", required=True, help="noahmptable.tbl (for the cold start's laim/sla/smcmax)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    I, H, P = nc.Dataset(a.init), nc.Dataset(a.hist), nc.Dataset(a.hist_prev)
    g = lambda d, v: np.array(d[v][:], dtype=np.float64).squeeze()
    lat, lon = g(I, "latCell"), g(I, "lonCell")
    veg = np.array(I["ivgtyp"][:]).astype(np.int32)
    soil = np.array(I["isltyp"][:]).astype(np.int32)
    land = (np.array(I["landmask"][:]) == 1) & (g(H, "xice") < 0.5)
    ter = g(I, "ter")
    cz = coszen(lat, lon, a.doy, a.hour)
    rain_hr = (g(H, "rainc") + g(H, "rainnc") - g(P, "rainc") - g(P, "rainnc"))  # mm over the hour
    rainc_hr = g(H, "rainc") - g(P, "rainc")
    snow_hr = g(H, "snownc") - g(P, "snownc")
    grau_hr = g(H, "graupelnc") - g(P, "graupelnc")
    snowh = g(H, "snowh")
    rng = np.random.default_rng(20240521)
    classes = [  # (name, mask, count)
        ("glacier_antarctic_polar_night", land & (veg == 15) & (lat < np.radians(-60)), 192),
        ("glacier_greenland_polar_day", land & (veg == 15) & (lat > np.radians(55)), 128),
        ("snow_on_land", land & (veg != 15) & (snowh > 0.01), 256),
        ("tropics_deep_convection", land & (np.abs(lat) < np.radians(20)) & (rainc_hr > 2.0), 256),
        ("high_terrain_2000m", land & (ter > 2000) & (veg != 15), 256),
        ("daytime_land", land & (veg != 15) & (cz > 0.3), 384),
        ("night_land", land & (veg != 15) & (cz <= 0.0), 320),
        ("rain_on_land", land & (veg != 15) & (rain_hr > 0.5), 128),
        ("sea_not_run", ~land, 128),
    ]
    picked, cls = [], []
    taken = np.zeros(lat.size, bool)
    for k, (name, m, n) in enumerate(classes):
        idx = np.flatnonzero(m & ~taken)
        if idx.size == 0:
            continue
        sel = rng.choice(idx, size=min(n, idx.size), replace=False)
        taken[sel] = True
        picked.append(sel)
        cls.append(np.full(sel.size, k + 1, np.int32))
    sel = np.concatenate(picked)
    cls = np.concatenate(cls)
    if sel.size < a.ncol:  # fill with other land
        idx = np.flatnonzero(land & ~taken)
        extra = rng.choice(idx, size=a.ncol - sel.size, replace=False)
        sel = np.concatenate([sel, extra])
        cls = np.concatenate([cls, np.full(extra.size, 0, np.int32)])
    sel, cls = sel[:a.ncol], cls[:a.ncol]
    n = sel.size
    # --- table values needed by the cold start
    tab = parse_tbl(a.table)
    rocp = CON["con_rd"] / CON["con_cp"]
    p0 = 1.0e5
    pres = g(H, "pressure")[:, 0]
    ps = g(H, "surface_pressure")
    theta1 = g(H, "theta")[:, 0]
    qv1 = g(H, "qv")[:, 0]
    u1, v1 = g(H, "u_zonal")[:, 0], g(H, "v_meridional")[:, 0]
    prslk1 = (pres / p0) ** rocp
    prsik1 = (ps / p0) ** rocp
    t1 = theta1 * prslk1
    q1 = qv1 / (1.0 + qv1)
    zgrid = g(I, "zgrid")
    zf = 0.5 * (zgrid[:, 1] - zgrid[:, 0])
    wind = np.maximum(np.sqrt(u1 * u1 + v1 * v1), 1.0)
    F = {}
    col = lambda x: np.asarray(x)[sel]
    F["surface_air_pressure"] = col(ps)
    F["physics_timestep_initial_x_wind_at_surface_adjacent_layer"] = col(u1)
    F["physics_timestep_initial_y_wind_at_surface_adjacent_layer"] = col(v1)
    F["physics_timestep_initial_air_temperature_at_surface_adjacent_layer"] = col(t1)
    F["physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"] = col(q1)
    F["soil_type_classification"] = col(soil).astype(np.int32)
    F["soil_color_classification"] = (1 + (sel % 20)).astype(np.int32)
    F["vegetation_type_classification"] = col(veg).astype(np.int32)
    gf = g(I, "greenfrac")[:, 4] / 100.0
    F["bounded_vegetation_area_fraction"] = np.clip(col(gf), 0.01, 0.99)
    F["surface_downwelling_longwave_flux"] = col(g(H, "glw"))
    F["surface_downwelling_shortwave_flux"] = col(g(H, "swdown"))
    F["surface_net_downwelling_shortwave_flux"] = col(g(H, "swdown")) * 0.8
    F["timestep_for_dynamics"] = np.float64(a.dt)
    F["deep_soil_temperature"] = col(g(I, "tmn"))
    F["surface_drag_coefficient_for_momentum_in_air_over_land"] = np.full(n, 2.0e-3)
    F["surface_drag_coefficient_for_heat_and_moisture_in_air_over_land"] = np.full(n, 2.0e-3)
    F["air_pressure_at_surface_adjacent_layer"] = col(pres)
    F["dimensionless_exner_function_at_surface_adjacent_layer"] = col(prslk1)
    F["ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer"] = col(prsik1 / prslk1)
    F["surface_dimensionless_exner_function"] = col(prsik1)
    F["height_above_ground_at_lowest_model_layer"] = col(zf)
    F["atmosphere_boundary_layer_thickness"] = col(g(H, "pblh"))
    F["flag_nonzero_land_surface_fraction"] = col(land).astype(np.int32)
    F["wind_speed_at_lowest_model_layer"] = col(wind)
    F["surface_slope_classification"] = (1 + (sel % 9)).astype(np.int32)
    F["min_vegetation_area_fraction"] = col(g(I, "shdmin")) / 100.0
    F["max_vegetation_area_fraction"] = col(g(I, "shdmax")) / 100.0
    F["upper_bound_of_max_albedo_assuming_deep_snow"] = col(g(I, "snoalb"))
    F["surface_albedo_for_diffused_shortwave_on_radiation_timestep"] = np.full(n, 0.2)
    F["flag_for_iteration"] = np.ones(n, np.int32)
    F["gravitational_acceleration"] = np.float64(CON["con_g"])
    for k, v in GFS_V17_OPTIONS.items():
        F[STD_OPT[k]] = np.int32(v)
    F["latitude"] = col(lat)
    F["instantaneous_cosine_of_zenith_angle"] = col(cz)
    F["number_of_days_in_current_year"] = np.int32(366)
    F["forecast_julian_day"] = np.float64(a.doy - 1 + a.hour / 24.0)
    F["cell_area"] = col(g(I, "areaCell"))
    rate = lambda mm: col(mm) / 3600.0          # mm per hour -> mm s-1
    F["explicit_precipitation_rate_on_previous_timestep"] = rate(np.maximum(rain_hr - rainc_hr - snow_hr - grau_hr, 0))
    F["convective_precipitation_rate_on_previous_timestep"] = rate(np.maximum(rainc_hr, 0))
    F["snowfall_rate_on_previous_timestep"] = rate(np.maximum(snow_hr, 0))
    F["graupel_precipitation_rate_on_previous_timestep"] = rate(np.maximum(grau_hr, 0))
    F["ice_precipitation_rate_on_previous_timestep"] = np.zeros(n)
    F["surface_frozen_precipitation_density"] = np.full(n, 100.0)
    F["latent_heat_of_vaporization_of_water_at_0C"] = np.float64(CON["con_hvap"])
    F["specific_heat_of_dry_air_at_constant_pressure"] = np.float64(CON["con_cp"])
    F["joules_per_calorie_constant"] = np.float64(CON["con_jcal"])
    F["fresh_liquid_water_density_at_0c"] = np.float64(CON["rhoh2o"])
    F["ratio_of_dry_air_to_water_vapor_gas_constants"] = np.float64(CON["con_eps"])
    F["ratio_of_dry_air_to_water_vapor_gas_constants_minus_one"] = np.float64(CON["con_epsm1"])
    F["ratio_of_vapor_to_dry_air_gas_constants_minus_one"] = np.float64(CON["con_fvirt"])
    F["gas_constant_of_dry_air"] = np.float64(CON["con_rd"])
    F["latent_heat_of_fusion_of_water_at_0C"] = np.float64(CON["con_hfus"])
    F["flag_for_reference_pressure_theta"] = np.int32(1)
    F["flag_for_land_coupling"] = np.int32(0)
    F["flag_for_one_way_land_coupling_to_atmosphere"] = np.int32(0)
    F["flag_for_mellor_yamada_nakanishi_niino_surface_layer_scheme"] = np.int32(0)
    F["flag_for_mellor_yamada_nakanishi_niino_pbl_scheme"] = np.int32(0)
    tot_mm = np.maximum(col(rain_hr), 0)
    F["nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep_over_land"] = tot_mm / 3600.0 * a.dt / 1000.0
    fz = np.where(tot_mm > 0, np.clip((col(snow_hr) + col(grau_hr)) / np.maximum(tot_mm, 1e-12), 0, 1), 0.0)
    F["precipitation_type"] = fz
    weasd = col(g(H, "snow"))
    snwdph = col(snowh) * 1000.0
    tsk = col(g(H, "tsk"))
    smc = col(g(H, "smois")).T.copy()          # (soil, col)
    stc = col(g(H, "tslb")).T.copy()
    sh2o0 = col(g(I, "sh2o")).T
    slc = np.minimum(sh2o0, smc)
    canopy = np.zeros(n)
    tg3 = F["deep_soil_temperature"]
    st = cold_start(tab, F["vegetation_type_classification"], F["soil_type_classification"], tsk, weasd, snwdph,
                    canopy, smc, stc, slc, tg3, land[sel], month=5)
    F["water_equivalent_accumulated_snow_depth_over_land"] = st.pop("weasd")
    F["surface_snow_thickness_water_equivalent_over_land"] = snwdph
    F["surface_skin_temperature_over_land"] = tsk
    F["volume_fraction_of_condensed_water_in_soil"] = st.pop("smc")
    F["soil_temperature"] = st.pop("stc")
    F["volume_fraction_of_unfrozen_water_in_soil"] = st.pop("slc")
    F["canopy_water_amount"] = canopy
    F["transpiration_flux"] = np.zeros(n)
    F["surface_skin_temperature_after_iteration_over_land"] = tsk.copy()
    F["surface_roughness_length_over_land"] = np.full(n, 10.0)
    for nm, v in [("bulk_richardson_number_at_lowest_model_level_over_land", 0.0),
                  ("Monin_Obukhov_similarity_function_for_momentum_over_land", 8.0),
                  ("Monin_Obukhov_similarity_function_for_heat_over_land", 9.0),
                  ("surface_friction_velocity_over_land", 0.3),
                  ("surface_wind_stress_over_land", 0.1),
                  ("Monin_Obukhov_similarity_function_for_momentum_at_10m_over_land", 6.0),
                  ("Monin_Obukhov_similarity_function_for_heat_at_2m_over_land", 7.0),
                  ("reciprocal_of_obukhov_length", 0.0),
                  ("surface_exchange_coefficient_for_heat", 0.0),
                  ("surface_exchange_coefficient_for_moisture", 0.0)]:
        F[nm] = np.full(n, v)
    for k, v in st.items():
        F[k] = v
    F["vertical_dimension_of_soil"] = np.int32(4)
    F["lower_bound_of_vertical_dimension_of_surface_snow"] = np.int32(-2)
    F["upper_bound_of_vertical_dimension_of_surface_snow"] = np.int32(0)
    F["vertical_dimension_of_soil_internal_to_land_surface_scheme"] = np.int32(4)
    F["index_of_timestep"] = np.int32(1)
    F["control_for_land_surface_scheme"] = np.int32(2)
    F["identifier_for_noahmp_land_surface_scheme"] = np.int32(2)
    F["control_for_soil_type_dataset"] = np.int32(1)
    F["control_for_vegetation_dataset"] = np.int32(1)
    F["iounit_of_namelist"] = np.int32(17)
    write(a.out, F, sel, cls, [c[0] for c in classes], a)


SNOWDIM = {"temperature_in_surface_snow": "snow3", "lwe_thickness_of_ice_in_surface_snow": "snow3",
           "lwe_thickness_of_liquid_water_in_surface_snow": "snow3",
           "depth_from_snow_surface_at_bottom_interface": "snowsoil7"}


def write(path, F, sel, cls, names, a):
    d = nc.Dataset(path, "w")
    n = sel.size
    d.createDimension("col", n)
    d.createDimension("soil", 4)
    d.createDimension("snow3", 3)
    d.createDimension("snowsoil7", 7)
    for k, v in F.items():
        v = np.asarray(v)
        if v.ndim == 0:
            x = d.createVariable(k, v.dtype)
            x.assignValue(v)
        elif v.ndim == 1:
            d.createVariable(k, v.dtype, ("col",))[:] = v
        else:
            dim = SNOWDIM.get(k, "soil")
            d.createVariable(k, v.dtype, (dim, "col"))[:] = v
    d.createVariable("column_class", "i4", ("col",))[:] = cls
    d.createVariable("cell_index", "i4", ("col",))[:] = sel + 1
    d.case = "c55"
    d.source_frame = a.hist
    d.column_class_names = ";".join(f"{i+1}={nm}" for i, nm in enumerate(names)) + ";0=other_land"
    d.close()


def parse_tbl(path):
    """Minimal namelist reader for the tables the cold start reads (modis veg, stas soil)."""
    txt = chr(10).join(line.split("!")[0] for line in open(path).read().splitlines())
    out = {}

    def group(name):
        i = txt.lower().index("&" + name.lower())
        j = txt.index("/", i)
        body = txt[i + len(name) + 1:j]
        vals, key = {}, None
        for line in body.splitlines():
            line = line.split("!")[0]
            if "=" in line:
                key, rest = line.split("=", 1)
                key = key.strip().lower()
                vals[key] = []
                line = rest
            if key is None:
                continue
            for tok in line.replace(",", " ").split():
                tok = tok.strip("'\"")
                try:
                    vals[key].append(float(tok.replace("d", "e").replace("D", "e")))
                except ValueError:
                    vals[key].append(tok)
        return vals
    m = group("noahmp_modis_parameters")
    s = group("noahmp_soil_stas_parameters")
    out["isbarren"], out["isice"], out["isurban"], out["iswater"] = (int(m["isbarren"][0]), int(m["isice"][0]),
                                                                    int(m["isurban"][0]), int(m["iswater"][0]))
    out["laim"] = np.array([m[f"lai_{mo}"] for mo in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                                       "sep", "oct", "nov", "dec"]]).T  # (veg, 12)
    out["sla"] = np.array(m["sla"])
    out["smcmax"] = np.array(s["maxsmc"])
    return out


def cold_start(tab, vtype, stype, tsfcl, weasd, snowd, canopy, smc, stc, slc, tg3, land, month):
    t0c = 273.15
    n = vtype.size
    weasd = weasd.copy(); smc = smc.copy(); stc = stc.copy(); slc = slc.copy()
    S = {k: np.full(n, -9999.0) for k in [
        "canopy_temperature", "ground_temperature", "air_temperature_in_canopy", "canopy_intercepted_ice_mass",
        "canopy_intercepted_liquid_water", "air_vapor_pressure_in_canopy",
        "surface_drag_coefficient_for_momentum_for_noahmp", "surface_drag_coefficient_for_heat_and_moisture_for_noahmp",
        "wet_canopy_area_fraction", "lwe_thickness_of_snowfall_amount_on_previous_timestep",
        "surface_albedo_assuming_deep_snow_on_previous_timestep", "lwe_snowfall_rate", "water_storage_in_lake",
        "dimensionless_age_of_surface_snow", "water_storage_in_aquifer", "water_storage_in_aquifer_and_saturated_soil",
        "water_table_depth", "leaf_area_index", "stem_area_index", "leaf_mass_content", "stem_mass_content",
        "fine_root_mass_content", "wood_mass_content", "slow_soil_pool_mass_content_of_carbon",
        "fast_soil_pool_mass_content_of_carbon", "volumetric_soil_moisture_between_soil_bottom_and_water_table",
        "water_table_recharge_assuming_deep", "water_table_recharge_assuming_shallow", "number_of_snow_layers"]}
    tsno = np.zeros((3, n)); snice = np.zeros((3, n)); snliq = np.zeros((3, n)); zsnso = np.zeros((7, n))
    smoiseq = np.zeros((4, n))
    dzs = [0.1, 0.3, 0.6, 1.0]
    for i in range(n):
        if not land[i]:
            continue
        T = tsfcl[i]
        tv = tg = tah = T
        if snowd[i] > 0.01 and T > t0c:
            tv = tg = tah = t0c
        S["canopy_temperature"][i], S["ground_temperature"][i], S["air_temperature_in_canopy"][i] = tv, tg, tah
        S["canopy_intercepted_ice_mass"][i] = 0.0
        S["canopy_intercepted_liquid_water"][i] = canopy[i]
        S["air_vapor_pressure_in_canopy"][i] = 2000.0
        for k in ["surface_drag_coefficient_for_momentum_for_noahmp",
                  "surface_drag_coefficient_for_heat_and_moisture_for_noahmp", "wet_canopy_area_fraction",
                  "lwe_snowfall_rate", "water_storage_in_lake", "dimensionless_age_of_surface_snow"]:
            S[k][i] = 0.0
        S["lwe_thickness_of_snowfall_amount_on_previous_timestep"][i] = weasd[i]
        S["surface_albedo_assuming_deep_snow_on_previous_timestep"][i] = 0.65
        S["water_storage_in_aquifer"][i] = 4900.0
        S["water_storage_in_aquifer_and_saturated_soil"][i] = 4900.0
        S["water_table_depth"][i] = (25.0 + 2.0) - 4900.0 / 1000.0 / 0.2
        vt = int(vtype[i]) or 7
        if vt in (tab["isbarren"], tab["isice"], tab["isurban"], tab["iswater"]):
            for k in ["leaf_area_index", "stem_area_index", "leaf_mass_content", "stem_mass_content",
                      "fine_root_mass_content", "wood_mass_content", "slow_soil_pool_mass_content_of_carbon",
                      "fast_soil_pool_mass_content_of_carbon"]:
                S[k][i] = 0.0
        else:
            lai = max(tab["laim"][vt - 1, month - 1], 0.05)
            sai = max(lai * 0.1, 0.05)
            S["leaf_area_index"][i], S["stem_area_index"][i] = lai, sai
            S["leaf_mass_content"][i] = lai * (1000.0 / max(tab["sla"][vt - 1], 1.0))
            S["stem_mass_content"][i] = sai * (1000.0 / 3.0)
            S["fine_root_mass_content"][i] = 500.0
            S["wood_mass_content"][i] = 500.0
            S["slow_soil_pool_mass_content_of_carbon"][i] = 1000.0
            S["fast_soil_pool_mass_content_of_carbon"][i] = 1000.0
        if vt == tab["isice"]:
            for k in range(4):
                stc[k, i] = min(stc[k, i], min(tg3[i], 263.15))
                smc[k, i] = 1.0
                slc[k, i] = 0.0
        snd = snowd[i] / 1000.0
        if weasd[i] != 0.0 and snd == 0.0:
            snd = weasd[i] / 1000.0
        if vt == 15:
            weasd[i] = 600.0
            snd = 2.0
        dz = np.zeros(3)  # index 0..2 = layers -2..0
        if snd < 0.025:
            ns = 0
        elif snd <= 0.05:
            ns = -1; dz[2] = snd
        elif snd <= 0.10:
            ns = -2; dz[1] = 0.5 * snd; dz[2] = 0.5 * snd
        elif snd <= 0.25:
            ns = -2; dz[1] = 0.05; dz[2] = snd - 0.05
        elif snd <= 0.45:
            ns = -3; dz[0] = 0.05; dz[1] = 0.5 * (snd - 0.05); dz[2] = 0.5 * (snd - 0.05)
        else:
            ns = -3; dz[0] = 0.05; dz[1] = 0.20; dz[2] = snd - 0.05 - 0.20
        S["number_of_snow_layers"][i] = float(ns)
        isnow = ns + 1
        for js in range(isnow, 1):
            k = js + 2
            tsno[k, i] = tg + ((dz[isnow + 2:k + 1].sum() - 0.5 * dz[k]) / snd) * (stc[0, i] - tg)
            snliq[k, i] = 0.0
            snice[k, i] = 1.0 * dz[k] * weasd[i] / snd
        dzsnso = np.zeros(7)
        for js in range(isnow, 1):
            dzsnso[js + 2] = -dz[js + 2]
        for k in range(4):
            dzsnso[3 + k] = -dzs[k]
        zsnso[isnow + 2, i] = dzsnso[isnow + 2]
        for js in range(isnow + 1, 5):
            zsnso[js + 2, i] = zsnso[js + 1, i] + dzsnso[js + 2]
        smcmax = tab["smcmax"][int(stype[i]) - 1] if stype[i] > 0 else 0.45
        smoiseq[:, i] = smcmax          # only opt_run 5 reads it (GFS v17 runs opt_run 1)
        S["volumetric_soil_moisture_between_soil_bottom_and_water_table"][i] = smcmax
        S["water_table_recharge_assuming_deep"][i] = 0.0
        S["water_table_recharge_assuming_shallow"][i] = 0.0
    S["temperature_in_surface_snow"] = tsno
    S["lwe_thickness_of_ice_in_surface_snow"] = snice
    S["lwe_thickness_of_liquid_water_in_surface_snow"] = snliq
    S["depth_from_snow_surface_at_bottom_interface"] = zsnso
    S["volumetric_equilibrium_soil_moisture"] = smoiseq
    S["weasd"] = weasd; S["smc"] = smc; S["stc"] = stc; S["slc"] = slc
    return S


if __name__ == "__main__":
    main()
