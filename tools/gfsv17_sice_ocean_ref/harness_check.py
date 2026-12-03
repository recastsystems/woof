"""Second check: GPU sfc_sice on the reference harness's columns (c55 03 UTC, inputs chained from
its own sfc_diff and NSST references), against its ref_sfc_sice output.  usage: harness_check.py IN.nc OUT.nc"""
import sys
import numpy as np
import netCDF4 as nc
import cupy as cp
from woof.core import gfs_sice_ocean as G

MAP_IN = {"ps": "surface_air_pressure",
          "t1": "physics_timestep_initial_air_temperature_at_surface_adjacent_layer",
          "q1": "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer",
          "sfcemis": "surface_longwave_emissivity_over_ice",
          "dlwflx": "surface_downwelling_longwave_flux_absorbed_by_ground_over_ice",
          "sfcnsw": "surface_net_downwelling_shortwave_flux", "sfcdsw": "surface_downwelling_shortwave_flux",
          "srflag": "precipitation_type", "cm": "surface_drag_coefficient_for_momentum_in_air_over_ice",
          "ch": "surface_drag_coefficient_for_heat_and_moisture_in_air_over_ice",
          "prsl1": "air_pressure_at_surface_adjacent_layer",
          "prslki": "ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer",
          "prsik1": "surface_dimensionless_exner_function",
          "prslk1": "dimensionless_exner_function_at_surface_adjacent_layer",
          "wind": "wind_speed_at_lowest_model_layer"}
MAP_IO = {"hice": "sea_ice_thickness", "fice": "sea_ice_area_fraction_of_sea_area_fraction",
          "tice": "surface_skin_temperature_over_ice", "weasd": "water_equivalent_accumulated_snow_depth_over_ice",
          "tsfc_wat": "surface_skin_temperature_over_water",
          "tprcp": "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep_over_ice",
          "ep": "surface_upward_potential_latent_heat_flux_over_ice",
          "snwdph": "surface_snow_thickness_water_equivalent_over_ice",
          "qss_i": "surface_specific_humidity_over_ice", "qss_w": "surface_specific_humidity_over_water",
          "snowmt": "surface_snow_melt", "gflux": "upward_heat_flux_in_soil_over_ice",
          "cmm": "surface_drag_wind_speed_for_momentum_in_air_over_ice",
          "chh": "surface_drag_mass_flux_for_heat_and_moisture_in_air_over_ice",
          "evapi": "kinematic_surface_upward_latent_heat_flux_over_ice",
          "evapw": "kinematic_surface_upward_latent_heat_flux_over_water",
          "hflxi": "kinematic_surface_upward_sensible_heat_flux_over_ice",
          "hflxw": "kinematic_surface_upward_sensible_heat_flux_over_water"}


def main():
    fin, fout = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2])
    delt = float(fin["timestep_for_dynamics"][...])
    thsfc = bool(int(fin["flag_for_reference_pressure_theta"][...]))
    ti = np.asarray(fin["temperature_in_ice_layer"][...], float)     # (kice, col) in numpy order
    tio = np.asarray(fout["temperature_in_ice_layer"][...], float)
    cls = np.asarray(fin["column_class"][...]) if "column_class" in fin.variables else None
    n = ti.shape[-1]
    print("columns", n, "delt", delt, "thsfc_loc", thsfc, "ice columns",
          int((np.asarray(fin["sea_land_ice_mask_cice"][...]) == 2).sum()))
    for dt in (np.float64, np.float32):
        a = {k: cp.asarray(np.asarray(fin[v][...], float).astype(dt)) for k, v in {**MAP_IN, **MAP_IO}.items()}
        a["tiice1"] = cp.asarray(ti[0].astype(dt)); a["tiice2"] = cp.asarray(ti[1].astype(dt))
        a["flag_iter"] = cp.asarray(np.asarray(fin["flag_for_iteration"][...]) != 0)
        a["use_lake_model"] = cp.asarray(np.asarray(fin["flag_for_using_lake_model"][...]).astype(np.int32))
        a["islmsk"] = cp.asarray(np.asarray(fin["sea_land_ice_mask_cice"][...]).astype(np.int32))
        G.sfc_sice(a, delt=delt, thsfc_loc=thsfc)
        cp.cuda.Device().synchronize()
        tot = same = 0; worst = (0.0, None)
        for k, v in MAP_IO.items():
            r = np.asarray(fout[v][...], float); g = cp.asnumpy(a[k]).astype(float)
            tot += r.size; same += int((r == g).sum())
            rel = float(np.max(np.abs(r - g) / np.maximum(np.abs(r), 1e-30)))
            if rel > worst[0]: worst = (rel, k)
        for j, k in enumerate(("tiice1", "tiice2")):
            r = tio[j]; g = cp.asnumpy(a[k]).astype(float)
            tot += r.size; same += int((r == g).sum())
        dh = np.abs(cp.asnumpy(a["hice"]).astype(float) - np.asarray(fout["sea_ice_thickness"][...], float)).max()
        dT = np.abs(cp.asnumpy(a["tice"]).astype(float) - np.asarray(fout["surface_skin_temperature_over_ice"][...], float)).max()
        print(np.dtype(dt).name, f"words bitwise {same}/{tot}; max rel {worst[0]:.3e} ({worst[1]}); "
              f"max |dhice| {dh:.3e} m, max |dtice| {dT:.3e} K")


if __name__ == "__main__":
    main()
