# Every run-file setting

Written by `python -m woof.settings_page --page docs/public/SETTINGS.md` from the
code; `tests/test_settings_page.py` fails when a setting is missing here or has
neither a sentence nor a page. The settings stand in `[shared]` for every domain, or in a `[[domain]]`
table for one, where that page allows it. A link leads to the page that explains
the setting; [CONFIGURATION.md](CONFIGURATION.md) also covers the run file's other
tables. Combinations are checked when the file is read: `woof check RUN.toml`
names what does not fit. A default is the one of a file that leaves the setting
out; `woof domain` and the physics profiles write values of their own.

| Setting | Default | What it does |
|---|---|---|
| `nx` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `ny` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `nz` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `dx` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `dy` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `ztop` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `dt` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `run_seconds` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `clock_dt` | 0 | [domain-api.md](../domain-api.md) |
| `p_surf` | 100000 | [domain-api.md](../domain-api.md) |
| `time_step_sound` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `epssm` | 0.1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `smdiv` | 0.1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `khdif` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `kvdif` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `damp_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `zdamp` | 5000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dampcoef` | 0.2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `output_interval_s` | 300 | [04-gpu-numerics.md](../manual/04-gpu-numerics.md) |
| `case` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `hybrid_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `etac` | 0.2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `moist` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `moist_adv_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tracer_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tracer_adv_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tracer_mix2_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `tracer_mix6_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `tracer_pblmix` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `traj_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `dm_has_traj` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `num_traj` | 1000 | [PHYSICS.md](PHYSICS.md) |
| `trajectory_input` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `no_mp_heating` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp_tend_lim` | 10 | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_factor` | 0.12 | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_slopeopt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_thresh` | 0.1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `km_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `c_s` | 0.25 | [CONFIGURATION.md](CONFIGURATION.md) |
| `w_damping` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `open_x` | false | `true` opens the west and east edges of an idealised run; `false` joins them. |
| `open_y` | false | `true` opens the south and north edges of an idealised run; `false` joins them. |
| `base_temp` | 290 | [CONFIGURATION.md](CONFIGURATION.md) |
| `specified` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `spec_bdy_width` | 5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `spec_zone` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `relax_zone` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `spec_exp` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `emdiv` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `h_sca_adv_order` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `terrain_opt` | 0 | 0 is flat ground; 1 has terrain, which is the prepared terrain of a real case or the bell hill of an idealised one. |
| `hill_height` | 100 | Height in metres of the idealised bell hill. |
| `hill_halfwidth` | 10000 | Half-width in metres of the idealised bell hill. |
| `map_proj` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sf_sfclay_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sf_surface_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_pbl_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ysu_topdown_pblmix` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ra_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cu_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `shcu_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `accum_mode` | 1e+09 | Number per kg of accumulation-mode aerosol that the CAM microphysics is given. |
| `aitken_mode` | 3e+08 | Number per kg of Aitken-mode aerosol that the CAM microphysics is given. |
| `coarse_mode` | 200000 | Number per kg of coarse-mode aerosol that the CAM microphysics is given. |
| `radt_minutes` | 12 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cudt_minutes` | 5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `radt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bldt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `hypsometric_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `restart_interval_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nested` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `grid_id` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `top_lid` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `moist_cq` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `morr_rimed_ice` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wsm6_hail_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ntu_ccnty` | 2 | Background aerosol of the NTU microphysics (`mp_physics = 56`): 1 marine, 2 clean continental, 3 average continental, 4 urban. |
| `ntu_version` | "wrf_480" | [CONFIGURATION.md](CONFIGURATION.md) |
| `udm_version` | "wrf_480" | [CONFIGURATION.md](CONFIGURATION.md) |
| `ra_lw_physics` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ra_sw_physics` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `icloud` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `swrad_scat` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wrf_rrtmg_compatibility` | "none" | [CONFIGURATION.md](CONFIGURATION.md) |
| `num_soil_layers` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ra_rrtmg_variant` | "rte-rrtmgp" | [CONFIGURATION.md](CONFIGURATION.md) |
| `nest_microphysics_transition` | "same-scheme-only" | [CONFIGURATION.md](CONFIGURATION.md) |
| `isftcflx` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `iz0tlnd` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `usemonalb` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `rdlai2d` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_thcnd` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_closure` | 2.6 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_cloudpdf` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_mixlength` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_edmf` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_edmf_mom` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_edmf_tke` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_mixscalars` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_cloudmix` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_mixqt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_output` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_tkeadvect` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `icloud_bl` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dveg` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_crs` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_btr` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_run` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_sfc` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_frz` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_scf` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `opt_inf` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_rad` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_alb` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `snicar_snowshape_opt` | 3 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_snowbc_intmix` | true | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_snowdust_intmix` | false | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_bc_ppb` | 0 | [SNOW-PAPERS.md](../SNOW-PAPERS.md) |
| `snicar_dust_ppm` | 0 | [SNOW-PAPERS.md](../SNOW-PAPERS.md) |
| `snicar_ice_density` | 900 | [SNOW-PAPERS.md](../SNOW-PAPERS.md) |
| `snicar_bubble_radius_um` | 1000 | [SNOW-PAPERS.md](../SNOW-PAPERS.md) |
| `snicar_fresh_grain_opt` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_lap_opt` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_lap_table` | empty | File with fixed deposition of soot and dust on snow, for `snicar_lap_opt = 1`; empty takes the shipped table, which deposits nothing. |
| `snicar_lap_series` | empty | The deposition producer's `receipt.json`, required by `snicar_lap_opt = 2`, which deposits soot and dust on snow from a time series. |
| `snicar_ice_ri_opt` | 2 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_dust_optics_opt` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `noahmp_wetland` | 0 | Noah-MP: 1 adds a wetland store that fills, evaporates and spills (Zhang et al. 2022); needs `opt_run` 1, 2 or 5 and its static maps. Experimental. |
| `snicar_solarspec_opt` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_bandnumber_opt` | 2 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `snicar_solver_opt` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `opt_snf` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_tbot` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_stc` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_gla` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_tksno` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `noahmp_snow_tinit` | 2 | Starting snow temperature profile of Noah-MP: 1 is WRF's, 2 is the profile that verified warmer over snow; an exact run uses 1. |
| `opt_rsf` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_soil` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_pedo` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_crop` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_irr` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_irrm` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_infdv` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `opt_tdrn` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wtddt` | 30 | Minutes between groundwater updates of Noah-MP's MMF scheme. |
| `soiltstep` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `noahmp_output` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `noahmp_acc_dt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mosaic_lu` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mosaic_soil` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `flag_sm_adj` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `spp_lsm` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nwp_diagnostics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `isfflx` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `o3input` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `use_mp_re` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `seaice_albedo_default` | 0.65 | Albedo of sea ice where `seaice_albedo_opt = 0`. |
| `rdmaxalb` | true | `true` takes the maximum snow albedo from the static data; `false` takes it from the land-use table. |
| `mix_isotropic` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mix_upper_bound` | 0.1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_heat_flux` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_drag_coefficient` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `c_k` | 0.15 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_upper_bound` | 1000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_budget` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `aer_init_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wif_input_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sase_flux_diag` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `sase_moist_n2` | true | [PHYSICS.md](PHYSICS.md) |
| `sase_stable_dissipation` | false | [PHYSICS.md](PHYSICS.md) |
| `sase_additive_dissipation` | true | [PHYSICS.md](PHYSICS.md) |
| `hmix_k_diag` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `km_opt_zero_acknowledgement` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `inflow_perturbation` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `inflow_perturbation_seed` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `inflow_perturbation_amplitude_scale` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `inflow_perturbation_faces` | "inflow" | [CONFIGURATION.md](CONFIGURATION.md) |
| `moist_mix6_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `clos_choice` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ishallow` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nssl_2moment_on` | -1 | NSSL microphysics: 1 predicts number as well as mass, 0 mass only, -1 what the chosen `mp_physics` means in WRF. |
| `nssl_hail_on` | -1 | [PHYSICS.md](PHYSICS.md) |
| `nssl_ccn_on` | -1 | [PHYSICS.md](PHYSICS.md) |
| `nssl_density_on` | -1 | [PHYSICS.md](PHYSICS.md) |
| `nssl_3moment` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wdm6_hail_opt` | 0 | WDM6 microphysics: 1 treats the dense ice category as hail, 0 as graupel (WRF `hail_opt`). |
| `wdm6_ccn_conc` | 1e+08 | WDM6 microphysics: starting number of cloud condensation nuclei per cubic metre (WRF `ccn_conc`). |
| `surface_radiation_policy` | "required" | `required` stops a run whose land surface would read radiation nothing computed; `wrf_compat_zero` reads zero there, for experiments only. |
| `wif_climatology_path` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp28_aerosol_source` | "auto" | [CONFIGURATION.md](CONFIGURATION.md) |
| `p3_backend` | "cuda" | [PHYSICS.md](PHYSICS.md) |
| `ntiedtke_tiedtke_closure` | false | [cumulus-cu6.md](../cumulus-cu6.md) |
| `use_adaptive_time_step` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `step_to_output_time` | true | [ADAPTIVE-TIMESTEP.md](../ADAPTIVE-TIMESTEP.md) |
| `adaptation_domain` | 1 | [ADAPTIVE-TIMESTEP.md](../ADAPTIVE-TIMESTEP.md) |
| `target_cfl` | 1.2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `target_hcfl` | 0.84 | [CONFIGURATION.md](CONFIGURATION.md) |
| `max_step_increase_pct` | 5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `starting_time_step` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `starting_time_step_den` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `max_time_step` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `max_time_step_den` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `min_time_step` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `min_time_step_den` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `eta_levels` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `relax_timescale_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `relax_w` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `min_time_step_sound` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `adaptive_nest_lattice` | false | With the adaptive clock and nests, `true` picks a shorter outer step when that saves nested steps; it changes the answer. |
| `sf_urban_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `use_wudapt_lcz` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `num_urban_hi` | 15 | Number of building-height bins the urban canopy reads. |
| `slope_rad` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `topo_shading` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `shadlen` | 25000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `zadvect_implicit` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `w_crit_cfl` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sf_surface_mosaic` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mosaic_cat` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mosaic_urban_canopy` | "dominant" | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_opt` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mix_full_fields` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `topo_wind` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `gwd_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `zadvect_implicit_variant` | "wrf_471" | [CONFIGURATION.md](CONFIGURATION.md) |
| `scalar_pblmix` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `use_rap_aero_icbc` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `sf_lake_physics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `use_lakedepth` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lakedepth_default` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lake_min_elev` | 5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `spp_conv` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `spp_pbl` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_soilprop` | "wrf_45" | [CONFIGURATION.md](CONFIGURATION.md) |
| `fractional_seaice` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mynn_sfclay_variant` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `terrain_clock` | "local_face" | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_form` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `diff_6th_factor2` | not set | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp_zero_out` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp_zero_out_thresh` | 1e-08 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mp_zero_out_all` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `upper_wind_limiter_form` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `v_sca_adv_order` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `v_mom_adv_order` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `h_mom_adv_order` | 5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_irrigation` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_qvg_cold_start` | "wrf" | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_2m_diagnostic` | "flux" | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_snow` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_version` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_gsd41_unsquared_qtke` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `bl_mynn_cloud_tendency_form` | "wrf_461" | [PHYSICS.md](PHYSICS.md) |
| `swint_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `aer_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `alb_sol` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `thompson_version` | "wrf_461" | [CONFIGURATION.md](CONFIGURATION.md) |
| `thompson_fork_snow_fall` | "blend" | [CONFIGURATION.md](CONFIGURATION.md) |
| `rrtmg_cloud_optics_form` | "wrf_461" | Cloud droplet and ice radii in legacy RRTMG: `wrf_461` or NOAA's `noaa_wrf39`. |
| `rrtmg_smoke_manifest` | empty | File describing a prescribed smoke layer that the legacy RRTMG shortwave sees; empty has none. The smoke does not move with the wind. |
| `surface_energy_diag` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `cycling` | false | [PHYSICS.md](PHYSICS.md) |
| `rrtmg_aer3_type_source` | "rural" | [model-presets.md](../model-presets.md) |
| `bl_mynn_mixaerosols` | 0 | 1 makes the MYNN boundary layer mix the Thompson aerosol numbers. |
| `bl_mynn_mixnumcon` | 0 | 1 makes the MYNN boundary layer mix the cloud and ice number concentrations. |
| `tempo_ml_for_bl_nc` | false | TEMPO microphysics: `true` takes the droplet number of subgrid clouds from TEMPO's trained network. |
| `tempo_surface_emission_before` | false | TEMPO microphysics: `true` adds the surface aerosol emission before the physics, not after it. |
| `tempo_version` | "v3.2.5" | TEMPO microphysics: `v3.2.5` is upstream's release; `v3.0.3` is the version RRFS v2 pins. |
| `tempo_hailhyperaware` | true | TEMPO microphysics v3.2.5: `true` splits graupel from hail (hail-hyperaware), as upstream TEMPO does. |
| `tempo_rain_snow_limiter` | "auto" | [03-physics.md](../manual/03-physics.md) |
| `satmedmf_precision` | "double" | [03-physics.md](../manual/03-physics.md) |
| `satmedmf_options` | "hr4" | Version of the GFS boundary layer: `hr4`, or `gfs_v17` for GFS v17's code and options. |
| `gfs_sas_precision` | "double" | [03-physics.md](../manual/03-physics.md) |
| `oz_phys_2015` | false | `true` carries ozone with GFS's 2015 ozone chemistry and its monthly forcing. Off by default. |
| `h2o_phys` | false | `true` adds GFS's stratospheric water-vapour chemistry. Off by default. |
| `gfs_photochem_precision` | "double" | Precision of the two GFS chemistry schemes: `double`, or `single` in fast numerics. |
| `tempo_precision` | "auto" | [03-physics.md](../manual/03-physics.md) |
| `tempo_inner_seconds` | 0 | TEMPO microphysics (experimental): longest inner step in seconds; a longer model step calls TEMPO several times. 0 is one call per step. |
| `tempo_sedi_semi` | -1 | TEMPO microphysics (experimental): 1 lets rain and ice fall by the semi-Lagrangian method; -1 and 0 keep the explicit one. |
| `tempo_decfl` | 0 | TEMPO microphysics: Courant limit of the semi-Lagrangian fall; 0 is TEMPO's own, 10. |
| `tempo_profile` | empty | [03-physics.md](../manual/03-physics.md) |
| `physics_order` | "wrf" | Experimental: `gfs_v17` runs the physics in GFS v17's order; `wrf` is WRF's. |
| `thompson_table_dir` | not set | Folder with Thompson microphysics tables to use in place of the shipped ones. |
| `scalar_adv_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_ucm_generation` | "wrf_471" | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_treeoption` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_ttscheme` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_fvg` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_table_dir` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `solar_generation` | "almanac" | [CONFIGURATION.md](CONFIGURATION.md) |
| `ysu_version` | "wrf_480" | [CONFIGURATION.md](CONFIGURATION.md) |
| `noahmp_snow_age` | "wrf_470" | [CONFIGURATION.md](CONFIGURATION.md) |
| `urban_water_balance` | "wrf_480" | [CONFIGURATION.md](CONFIGURATION.md) |
| `aer_type` | 1 | User aerosol (`aer_opt = 2`): aerosol type, 1 rural, 2 urban or 3 maritime. |
| `aer_aod550_opt` | 1 | User aerosol (`aer_opt = 2`): optical depth at 550 nm from `aer_aod550_val` (1) or from the file (2). |
| `aer_angexp_opt` | 1 | User aerosol (`aer_opt = 2`): Angstrom exponent from `aer_angexp_val` (1), from the file (2) or from the type (3). |
| `aer_ssa_opt` | 1 | User aerosol (`aer_opt = 2`): single-scattering albedo from `aer_ssa_val` (1), from the file (2) or from the type (3). |
| `aer_asy_opt` | 1 | User aerosol (`aer_opt = 2`): asymmetry factor from `aer_asy_val` (1), from the file (2) or from the type (3). |
| `aer_aod550_val` | 0.12 | User aerosol (`aer_opt = 2`): optical depth at 550 nm, one value everywhere. |
| `aer_angexp_val` | 1.3 | User aerosol (`aer_opt = 2`): Angstrom exponent, one value everywhere. |
| `aer_ssa_val` | 0.85 | User aerosol (`aer_opt = 2`): single-scattering albedo, one value everywhere. |
| `aer_asy_val` | 0.9 | User aerosol (`aer_opt = 2`): asymmetry factor, one value everywhere. |
| `aer_auxinput15` | empty | User aerosol (`aer_opt = 2`): file with the gridded aerosol fields (WRF `auxinput15_inname`). |
| `aer_auxinput15_interval` | 0 | User aerosol (`aer_opt = 2`): seconds between the times of that file; 0 reads one time. |
| `lightning_option` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lightning_dt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lightning_start_seconds` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `flashrate_factor` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `iccg_method` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `iccg_prescribed_num` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `iccg_prescribed_den` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cellcount_method` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cldtop_adjustment` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `do_radar_ref` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wsm6_conservative_surface` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `ntiedtke_dry_mass_coupling` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `wdm6_conservative_surface` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `thompson_cloud_surface_booking` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `wsm3_conservative_surface` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `wsm5_conservative_surface` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `wsm7_conservative_surface` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `hydrometeor_handover_numbers` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `noahmp_melt_reset_esat` | true | Noah-MP over melting snow: `true` computes the saturation vapour pressure again at the reset ground temperature. `false` is WRF's arithmetic, which `mode = "exact"` uses. |
| `mynn_boulac_down_sign` | true | MYNN boundary layer: `true` corrects the sign of the last step of the downward mixing length. `false` is WRF's arithmetic, which `mode = "exact"` uses. |
| `pbl_boulac_down_sign` | true | BouLac and k-epsilon boundary layers: `true` corrects the same sign. `false` is WRF's arithmetic, which `mode = "exact"` uses. |
| `mynn_column_mass` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `mynn_fill_heat_once` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `cumulus_dry_mass_coupling` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `cumulus_rain_ends_with_hold` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `gf_closed_column` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `tiedtke_closed_budget` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `kf_closed_heat` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `sas_closed_budget` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `nscv_closed_budget` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `shallow_dry_mass_coupling` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `uwshcu_surface_rain` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `sf_ocean_physics` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `ocean_levels` | 30 | 3-D PWP ocean (`sf_ocean_physics = 2`): number of ocean levels, 2 to 256. |
| `ocean_analysis` | empty | File with an ocean analysis that the mixed-layer or 3-D PWP ocean starts from; empty starts from the profile or depth settings below. |
| `ocean_analysis_source` | "rtofs" | Which model wrote `ocean_analysis`. |
| `ocean_mld_climatology` | "woa18" | Starting mixed-layer depth without an ocean analysis: `woa18` is the World Ocean Atlas month, `configured_uniform_mld` is `oml_hml0` everywhere. |
| `omdt` | 1 | 3-D PWP ocean (`sf_ocean_physics = 2`): longest ocean step, in minutes. |
| `ocean_z` | empty | 3-D PWP ocean (`sf_ocean_physics = 2`): depths in metres of a starting profile given in the run file. |
| `ocean_t` | empty | 3-D PWP ocean (`sf_ocean_physics = 2`): temperatures in kelvin of that profile. |
| `ocean_s` | empty | 3-D PWP ocean (`sf_ocean_physics = 2`): salinities of that profile. |
| `oml_hml0` | 50 | Mixed-layer ocean (`sf_ocean_physics = 1`): starting depth in metres; 0 or less takes it from the input. |
| `oml_gamma` | 0.14 | Mixed-layer ocean (`sf_ocean_physics = 1`): temperature lapse rate below the mixed layer, kelvin per metre. |
| `oml_relaxation_time` | 0 | Mixed-layer ocean (`sf_ocean_physics = 1`): seconds over which it relaxes to its starting state; 0 never does. |
| `cugd_avedx` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `maxiens` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `maxens` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `maxens2` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `maxens3` | 16 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ensdim` | 144 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cu_diag` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `convtrans_avglen_m` | 30 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nsas_dx_factor` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sas_pgcon` | 0.55 | [CONFIGURATION.md](CONFIGURATION.md) |
| `shalconv` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `force_read_thompson` | false | Thompson microphysics: `true` reads the tables from file and stops if they are missing. |
| `write_thompson_tables` | true | Thompson microphysics: `true` keeps computed tables on disk for the next run. |
| `write_thompson_mp38table` | false | `true` keeps the hail-aware Thompson table (`mp_physics = 38`) on disk. |
| `chem_sets` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `chem_sources` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `chem_adv_opt` | 1 | Transport of the chemistry and smoke fields: 1 positive-definite, 2 monotonic, 3 WENO fifth order, 4 WENO fifth order with the positive-definite limiter. |
| `chem_mix2_off` | false | `true` leaves the chemistry and smoke fields out of horizontal mixing. |
| `chem_mix6_off` | false | `true` leaves the chemistry and smoke fields out of the sixth-order filter. |
| `chemdt` | 0 | Minutes between chemistry calls; 0 is every step. |
| `kemit` | 9 | Number of model layers that take emissions. |
| `biomass_burn_opt` | 0 | Fire emission option of the chemistry and smoke runs (WRF `&chem`); 0 has none. |
| `plumerisefire_frq` | 180 | Minutes between plume-rise calculations of fire smoke. |
| `dust_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `seas_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dmsemis_opt` | 0 | Sea emission of dimethyl sulphide; only 0, off, is supported. |
| `wetscav_onoff` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `chem_conv_tr` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `vertmix_onoff` | 1 | 1 mixes the chemistry and smoke fields vertically; 0 does not. |
| `aer_ra_feedback` | 0 | [SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md) |
| `aer_op_opt` | 1 | [chem-radiation-feedback.md](../chem-radiation-feedback.md) |
| `dust_alpha` | 1 | AFWA dust: factor on the dust emission. |
| `dust_gamma` | 1 | AFWA dust: exponent of the soil erodibility. |
| `dust_smtune` | 1 | AFWA dust: factor on the soil moisture effect. |
| `dust_ustune` | 1 | AFWA dust: factor on the friction velocity. |
| `mynn_chem_vertmx` | false | [SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md) |
| `fire_emission_mode` | "trailing_24h_dcycle" | [CONFIGURATION.md](CONFIGURATION.md) |
| `plume_fire_properties` | "frp" | What sizes a smoke plume: `frp`, the measured fire power, or `landuse`, WRF-Chem's table. |
| `aerosol_mp_coupling` | "auto" | [SMOKE-AND-AIR-QUALITY.md](SMOKE-AND-AIR-QUALITY.md) |
| `simple_dir_fdb` | 0 | [solar-products.md](../solar-products.md) |
| `enh_vermix` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `flam_part` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `aer_drydep_opt` | 0 | 111 deposits smoke at the ground as HRRR-Smoke does; 0 deposits none for fields without a scheme of their own. |
| `conv_tr_wetscav` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_flux_curve` | "off" | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_spray` | "off" | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_spray_partition` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_wave_roughness` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_wave_source` | "fetch" | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_fetch_m` | 100000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tc_horizontal_length_m` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nfmc` | 5 | Fire: number of fuel moisture classes. |
| `fmoist_run` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fmoist_interp` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fmoist_only` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fmoist_freq` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fmoist_dt` | 600 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fmep_decay_tlag` | 999999 | Fire: hours over which assimilated fuel moisture corrections fade. |
| `ifire` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_boundary_guard` | 8 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_num_ignitions` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_ros1` | 0.01 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lon1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lat1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lon1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lat1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_radius1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_time1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_time1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_ros2` | 0.01 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lon2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lat2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lon2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lat2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_radius2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_time2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_time2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_ros3` | 0.01 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lon3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lat3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lon3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lat3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_radius3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_time3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_time3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_ros4` | 0.01 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lon4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lat4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lon4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lat4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_radius4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_time4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_time4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_ros5` | 0.01 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lon5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_lat5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lon5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_lat5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_radius5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_time5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_time5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_x1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_y1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_x1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_y1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_x2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_y2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_x2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_y2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_x3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_y3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_x3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_y3` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_x4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_y4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_x4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_y4` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_x5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_start_y5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_x5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ignition_end_y5` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lat_init` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lon_init` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ign_time` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `grav_settling` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `kfeta_trigger` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_shape` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_sprd_mdl` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_crwn_hgt` | 15 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ext_grnd` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_ext_crwn` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_sfc_flx` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_heat_peak` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_tg_ub` | 1000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_smk_scheme` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_smk_peak` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_smk_ext` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_wind_height` | 6.096 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_read` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_cat` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fmc_read` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_print_msg` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_print_file` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_left_method` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_left_irl` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_left_jrl` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_grows_only` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_upwinding` | 9 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_upwind_split` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_viscosity` | 0.4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lfn_ext_up` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_topo_from_atm` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_advection` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_test_steps` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_const_time` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_const_grnhfx` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_const_grnqfx` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_atm_feedback` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_type` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_height` | 500 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_start_x` | 100 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_start_y` | 100 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_end_x` | 100 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_mountain_end_y` | 100 | [CONFIGURATION.md](CONFIGURATION.md) |
| `delt_perturbation` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `xrad_perturbation` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `yrad_perturbation` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `zrad_perturbation` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `hght_perturbation` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `stretch_grd` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `stretch_hyp` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `z_grd_scale` | 0.4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_full_init` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_lu_index` | 28 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_tsk` | 285 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_tmn` | 285 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_lu` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_tsk` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_tmn` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_atm_ht` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_fire_ht` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_atm_grad` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_read_fire_grad` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_vegfra` | 0.5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_canwat` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_ivgtyp` | 18 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfc_isltyp` | 7 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lsm_reinit` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lsm_reinit_iter` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_upwinding_reinit` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_is_real_perim` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lsm_band_ngp` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lsm_zcoupling` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_lsm_zcoupling_ref` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_tracer_smoke` | 0.02 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_viscosity_bg` | 0.4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_viscosity_band` | 0.5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_viscosity_ngp` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_slope_factor` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fs_array_maxsize` | 100000 | Fire spotting (`ifire = 2`): most embers in the air at one time. |
| `fs_firebrand_gen_lim` | 0 | Fire spotting (`ifire = 2`): most embers released at one time; 0 turns spotting off. |
| `fs_firebrand_gen_dt` | 5 | Fire spotting (`ifire = 2`): model steps between releases. |
| `fs_firebrand_gen_levels` | 5 | Fire spotting (`ifire = 2`): number of release heights between 1 m and `fs_firebrand_gen_maxhgt`. |
| `fs_firebrand_gen_maxhgt` | 50 | Fire spotting (`ifire = 2`): highest release height, metres above ground. |
| `fs_firebrand_gen_levrand` | false | Fire spotting (`ifire = 2`): `true` releases at random heights. |
| `fs_firebrand_gen_levrand_seed` | 1 | Fire spotting (`ifire = 2`): seed of those random heights. |
| `fs_firebrand_gen_mom3d_dt` | 4 | Fire spotting (`ifire = 2`): model steps an ember drifts without mass after its release. |
| `fs_firebrand_gen_prop_diam` | 10 | Fire spotting (`ifire = 2`): starting ember diameter, mm. |
| `fs_firebrand_gen_prop_effd` | 10 | Fire spotting (`ifire = 2`): starting effective ember diameter, mm. |
| `fs_firebrand_gen_prop_temp` | 900 | Fire spotting (`ifire = 2`): starting ember temperature, K. |
| `fs_firebrand_gen_prop_tvel` | 0 | Fire spotting (`ifire = 2`): starting fall speed, m/s. |
| `fs_firebrand_dens` | 513000 | Fire spotting (`ifire = 2`): ember density, g per cubic metre. |
| `fs_firebrand_dens_char` | 299000 | Fire spotting (`ifire = 2`): char density, g per cubic metre. |
| `fs_firebrand_max_life_dt` | 200 | Fire spotting (`ifire = 2`): longest ember life, in model steps. |
| `fs_firebrand_land_hgt` | 0.15 | Fire spotting (`ifire = 2`): height above ground at which an ember has landed, metres. |
| `fuel_crosswalk` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `trackember` | false | Fire spotting (`ifire = 2`): `true` writes the properties of every ember, for tests. |
| `sr_x` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sr_y` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_static` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_fuel_namelist` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `fire_smoke` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `ocean_config` | empty | [README.md](../ocean/README.md) |
| `waves` | "off" | [CONFIGURATION.md](CONFIGURATION.md) |
| `waves_options` | empty | Settings of the wave model named by `waves`, as a table; `--waves-options` gives the same. |
| `hailcast_opt` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `haildt` | 60 | [CONFIGURATION.md](CONFIGURATION.md) |
| `seaice_prognostic` | true | Sea ice: `true` lets the ice of a domain that contains some grow and melt. |
| `seaice_initial_thickness` | 1 | Sea ice: starting thickness in metres where the source gives none; another number than 1 holds everywhere. |
| `seaice_new_ice_thickness` | 0.5 | Sea ice: thickness in metres of newly formed ice. |
| `seaice_ocean_heat_flux` | 2 | Sea ice: heat from the ocean into the ice, W per square metre. |
| `ra_sw_eclipse` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lake_state_source` | "auto" | [CONFIGURATION.md](CONFIGURATION.md) |
| `lake_state_path` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `lake_state_accept_licence` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `seaice_threshold` | 100 | Sea ice: water colder than this many kelvin becomes ice at the start; 100 converts none. |
| `prec_acc_dt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `prec_acc_dt1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `gsd_diagnostics` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `reset_interval1` | 60 | [CONFIGURATION.md](CONFIGURATION.md) |
| `history_interval2_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `history_interval_change_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `smoke_off_reason` | empty | Written by the planner when it turns smoke off for want of room; not for a run file. |
| `diag_print` | 0 | [PHYSICS.md](PHYSICS.md) |
| `output_diagnostics` | 0 | [PHYSICS.md](PHYSICS.md) |
| `diag_int` | 15 | HRRR climate statistics: minutes per window of temperature, moisture and radiation. |
| `wind_int` | 5 | HRRR climate statistics: minutes per window of wind. |
| `nest_accumulation_archive` | true | [nest-lifecycle.md](../nest-lifecycle.md) |
| `ghg_input` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cldovrlp` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `idcor` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `umove` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `vmove` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wind_farm_scheme` | "off" | [CONFIGURATION.md](CONFIGURATION.md) |
| `wind_farms` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `wind_farm_table` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_tke_factor` | 0.25 | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_ij` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_wake_model` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_overlap_method` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_induction` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_deg` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `wind_farm_max_dx_m` | 3000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tslist` | empty | [PHYSICS.md](PHYSICS.md) |
| `ts_buf_size` | 200 | [PHYSICS.md](PHYSICS.md) |
| `max_ts_locs` | -1 | [PHYSICS.md](PHYSICS.md) |
| `max_ts_level` | 15 | [PHYSICS.md](PHYSICS.md) |
| `tslist_unstagger_winds` | false | [PHYSICS.md](PHYSICS.md) |
| `windturbines_spec` | "none" | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_turbgridid` | -1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_hubheight` | 100 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_diameter` | 60 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_stdthrcoef` | 0.158 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_cutinspeed` | 4 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_cutoutspeed` | 27 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_power` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_turbpercell` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_ewfx` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_ewfy` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_pwfx` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `td_pwfy` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `hailcast_version` | "wrf_39_noaa" | [CONFIGURATION.md](CONFIGURATION.md) |
| `use_theta_m` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_adv_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sfs_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `m_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_mix2_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `tke_mix6_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `do_avgflx_em` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `do_avgflx_cugd` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `numbins` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `thbinsize` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `rbinsize` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mindeepfreq` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `minshallowfreq` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `shallowcu_forced_ra` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `gsfcgce_hail` | 0 | [PHYSICS.md](PHYSICS.md) |
| `gsfcgce_2ice` | 0 | [PHYSICS.md](PHYSICS.md) |
| `sst_skin` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `sst_update` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `surface_analysis` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `tmn_update` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `lagday` | 150 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ua_phys` | false | [PHYSICS.md](PHYSICS.md) |
| `sf_surf_irr_scheme` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_daily_amount` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_start_hour` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_num_hours` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_start_julianday` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_end_julianday` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_freq` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `irr_ph` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `seaice_albedo_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `seaice_snowdepth_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `seaice_thickness_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `seaice_thickness_default` | 3 | Sea ice: thickness in metres that the land surface uses when `seaice_thickness_opt = 0`. |
| `seaice_snowdepth_min` | 0.001 | Sea ice: least snow depth on ice, metres. |
| `seaice_snowdepth_max` | 1e+10 | Sea ice: most snow depth on ice, metres. |
| `co2tf` | 1 | [PHYSICS.md](PHYSICS.md) |
| `ifsnow` | 1 | Slab land surface (`sf_surface_physics = 1`): 1 holds snow-covered ground at or below 0 C. |
| `aercu_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `bmj_rad_feedback` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `cam_abs_freq_s` | 21600 | CAM radiation: seconds between full computations of clear-sky longwave absorption. |
| `mfshconv` | 1 | [PHYSICS.md](PHYSICS.md) |
| `aercu_fct` | 1 | [PHYSICS.md](PHYSICS.md) |
| `kf_edrates` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `afwa_bad_data_check` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_diag_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_therm_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_ptype_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_vil_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_radar_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_vis_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_icing_opt` | 0 | AFWA diagnostics: 1 writes the aircraft icing fields. |
| `afwa_buoy_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_severe_opt` | 0 | [PHYSICS.md](PHYSICS.md) |
| `afwa_ptype_ccn_tmp` | 264.15 | AFWA diagnostics: temperature in kelvin at which ice forms, for precipitation type. |
| `afwa_ptype_tot_melt` | 50 | AFWA diagnostics: energy in J/kg that melts all falling ice, for precipitation type. |
| `bucket_mm` | -1 | [PHYSICS.md](PHYSICS.md) |
| `bucket_j` | -1 | [PHYSICS.md](PHYSICS.md) |
| `acc_phy_tend` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `p_lev_diags` | 0 | [PHYSICS.md](PHYSICS.md) |
| `z_lev_diags` | 0 | [PHYSICS.md](PHYSICS.md) |
| `p_lev_diags_dfi` | 0 | Pressure and height level output: 1 also writes the pressure levels while the digital filter runs. |
| `z_lev_diags_dfi` | 0 | Pressure and height level output: 1 also writes the height levels while the digital filter runs. |
| `press_levels` | empty | Pressure and height level output: the pressures, in Pa, at most 100. |
| `z_levels` | empty | Pressure and height level output: the heights, in metres, at most 100. |
| `use_tot_or_hyd_p` | 2 | Pressure and height level output: interpolate on total (1) or hydrostatic (2) pressure. |
| `extrap_below_grnd` | 1 | Pressure and height level output: below ground write the missing value (1) or extrapolate (2). |
| `p_lev_missing` | -999 | Pressure and height level output: value written where a pressure level has none. |
| `z_lev_missing` | -999 | Pressure and height level output: value written where a height level has none. |
| `auxhist22_interval_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist22_begin_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist22_end_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist22_outname` | "auxhist22_d<domain>_<date>" | [CONFIGURATION.md](CONFIGURATION.md) |
| `frames_per_auxhist22` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist23_interval_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist23_begin_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist23_end_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist23_outname` | "auxhist23_d<domain>_<date>" | [CONFIGURATION.md](CONFIGURATION.md) |
| `frames_per_auxhist23` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `p_lev_interval_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `z_lev_interval_s` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dfi_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dfi_savehydmeteors` | 0 | Digital filter start (`dfi_opt`): 1 keeps the starting cloud and rain; 0 lets the filter change them. |
| `dfi_nfilter` | 7 | [PHYSICS.md](PHYSICS.md) |
| `dfi_cutoff_seconds` | 3600 | Digital filter start (`dfi_opt`): shortest period kept, in seconds. |
| `dfi_bckstop_seconds` | 0 | Digital filter start (`dfi_opt`): how far back the filter runs, as negative seconds from the start. |
| `dfi_fwdstop_seconds` | 0 | Digital filter start (`dfi_opt`): how far forward the filter runs, seconds from the start. |
| `dfi_write_filtered_input` | true | Digital filter start (`dfi_opt`): `true` writes the filtered start as a file. |
| `dfi_write_dfi_history` | false | Digital filter start (`dfi_opt`): `true` writes history while the filter runs. |
| `time_step_dfi` | -1 | Digital filter start (`dfi_opt`): its time step in whole seconds; -1 takes the model's. |
| `moist_adv_dfi_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `dfi_constant_bc` | false | Digital filter start (`dfi_opt`): `true` holds the edges fixed while the filter runs. |
| `dfi_time_dim` | 1000 | Digital filter start (`dfi_opt`): most steps the filter may take. |
| `couple_farms` | false | [PHYSICS.md](PHYSICS.md) |
| `cu_rad_feedback` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `rrtmg_aer3_source` | "operational_fork" | Aerosol optics under `aer_opt = 3`: `operational_fork` is HRRR's code, `wrf_461` stock WRF's. |
| `rk_ord` | 3 | [CONFIGURATION.md](CONFIGURATION.md) |
| `momentum_adv_opt` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `auxhist3_interval` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `solar_diagnostics` | 0 | [PHYSICS.md](PHYSICS.md) |
| `mean_diag` | 0 | [PHYSICS.md](PHYSICS.md) |
| `diurnal_diag` | 0 | [PHYSICS.md](PHYSICS.md) |
| `mean_freq` | 0 | Unit of `mean_interval` for time-mean output: 1 seconds, 2 minutes, 3 hours, 4 days, 5 calendar months; 0 is off. |
| `mean_interval` | 0 | Length of each time mean, in the unit `mean_freq` names. |
| `obs_nudge_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `max_obs` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fdda_start` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `fdda_end` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudge_wind` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_coef_wind` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudge_temp` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_coef_temp` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudge_mois` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_coef_mois` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudge_pstr` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_coef_pstr` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_no_pbl_nudge_uv` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_no_pbl_nudge_t` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_no_pbl_nudge_q` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_sfc_scheme_horiz` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_sfc_scheme_vert` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_max_sndng_gap` | 20 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr1_uv` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr1_uv` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr2_uv` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr2_uv` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr4_uv` | -5000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr4_uv` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr1_t` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr1_t` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr2_t` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr2_t` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr4_t` | -5000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr4_t` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr1_q` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr1_q` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr2_q` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr2_q` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullr4_q` | -5000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampr4_q` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezfullmin` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezrampmin` | 50 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_nudgezmax` | 3000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_sfcfact` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_sfcfacr` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_dpsmx` | 7.5 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_rinxy` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_rinsig` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_twindo` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_npfi` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_ionf` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_idynin` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_dtramp` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_prt_max` | 1000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_prt_freq` | 1000 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_ipf_in4dob` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_ipf_errob` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_ipf_nudob` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_ipf_init` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_scl_neg_qv_innov` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_inputfile` | empty | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_domain_id` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_parent_grid_ratio` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_levelidn` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_truelat1` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_truelat2` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `obs_stand_lon` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `pxlsm_smois_init` | 1 | Pleim-Xiu land surface: starting soil moisture from the analysis (0) or from land-use moisture availability (1). |
| `pxlsm_modis_veg` | 0 | Pleim-Xiu land surface: 1 takes the vegetation fraction from the lower-boundary file. |
| `pxlsm_soil_nudge` | 0 | [PHYSICS.md](PHYSICS.md) |
| `sgfdda_interval_m` | 180 | [NUDGING.md](NUDGING.md) |
| `sgfdda_inname` | "sgfdda_d<domain>" | [NUDGING.md](NUDGING.md) |
| `io_form_sgfdda` | 2 | Format of the surface nudging file; 2, NetCDF, is the one read. |
| `nssl_cccn` | 5e+08 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nssl_alphah` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nssl_alphahl` | 1 | [CONFIGURATION.md](CONFIGURATION.md) |
| `nssl_icdx` | 6 | [PHYSICS.md](PHYSICS.md) |
| `nssl_icdxhl` | 6 | [PHYSICS.md](PHYSICS.md) |
| `polar` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `fft_filter_lat` | 45 | Latitude-longitude global grid: latitude in degrees poleward of which short waves are filtered. |
| `ra_call_offset` | -1; 0 in an exact run | [CONFIGURATION.md](CONFIGURATION.md) |
| `madwrf_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `madwrf_cldinit` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `madwrf_dt_relax` | 60 | [CONFIGURATION.md](CONFIGURATION.md) |
| `madwrf_dt_nudge` | 60 | [CONFIGURATION.md](CONFIGURATION.md) |
| `uh_layers` | 0 | [RESTARTS.md](RESTARTS.md) |
| `sf_mynn_sfcflux_land` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `sf_mynn_sfcflux_water` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `shalwater_z0` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `kim_tofd` | false | [MULTIGPU.md](MULTIGPU.md) |
| `tofd_factor` | 0.003 | Size of the small-scale terrain drag that `kim_tofd` adds in the surface layer. |
| `gwdo_version` | "wrf_471" | [CONFIGURATION.md](CONFIGURATION.md) |
| `gwd_dx_factor` | 2 | [CONFIGURATION.md](CONFIGURATION.md) |
| `gwd_if_nonhyd` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `windfarm_fitch_version` | "wrf_480" | [CONFIGURATION.md](CONFIGURATION.md) |
| `cu_gf_version` | "gfl_873b414" | [CONFIGURATION.md](CONFIGURATION.md) |
| `shinhong_version` | "wrf_480" | Shin-Hong boundary layer (`bl_pbl_physics = 11`): code of WRF 4.8.0 (`wrf_480`) or 4.6.1 (`wrf_461`). |
| `shinhong_nonlocal_flux` | true | Shin-Hong, WRF 4.8.0: `true` adds the transport by large eddies. |
| `shinhong_scu_mixing` | false | Shin-Hong, WRF 4.8.0: `true` adds mixing from the tops of stratocumulus. |
| `shinhong_ke_dissipation` | false | Shin-Hong, WRF 4.8.0: `true` returns dissipated wind energy as heat. |
| `dyn_lightning_option` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `coul_pos` | 2.5e-05 | [CONFIGURATION.md](CONFIGURATION.md) |
| `coul_neg` | 2.5e-05 | [CONFIGURATION.md](CONFIGURATION.md) |
| `coul_neu` | 2.5e-05 | [CONFIGURATION.md](CONFIGURATION.md) |
| `j_pos` | 5e+09 | [CONFIGURATION.md](CONFIGURATION.md) |
| `j_neg` | 1e+09 | [CONFIGURATION.md](CONFIGURATION.md) |
| `j_neu` | 1e+09 | [CONFIGURATION.md](CONFIGURATION.md) |
| `mynn_fixes_v61` | true | MYNN boundary layer: `true` has the fixes of NCAR's v6.1. `false` is WRF's arithmetic, which `mode = "exact"` uses. |
| `opt_snow_compact` | 1 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `opt_runsrf` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `opt_runsub` | 0 | [WRF-NAMELIST-VALUES.md](WRF-NAMELIST-VALUES.md) |
| `lbc_hydrometeor_envelope_km` | 25 | [CONFIGURATION.md](CONFIGURATION.md) |
| `ruc_snow_closure` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `pbl3d_opt` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `cloud_shadow_3d` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `p3_wet_ice_refl` | 0 | [CONFIGURATION.md](CONFIGURATION.md) |
| `qv_relaxation_mass` | "standard" | [vapor-relaxation.md](../vapor-relaxation.md) |
| `rain_mix6_off` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `relax_theta_inflow_only` | false | [CONFIGURATION.md](CONFIGURATION.md) |
| `vinterp_ground_floor` | true | [CONFIGURATION.md](CONFIGURATION.md) |
| `lbc_outflow` | "model" | [CONFIGURATION.md](CONFIGURATION.md) |
