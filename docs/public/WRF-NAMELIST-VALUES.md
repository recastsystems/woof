# Which WRF namelist values import

Written by `python -m woof.namelist_contract --page` from the tables
`woof import-namelist` runs; `tests/test_namelist_values_page.py` fails when the
two differ. A key that is not here takes any value WRF allows, or a value the
importer checks against the other keys. Pairings of schemes, the geometry of nests
and output intervals are checked by the importer itself: run
`woof import-namelist` on the namelist to see them all at once.

`use_adaptive_time_step`, `use_theta_m` 0 and 1, and `max_dom` up to 21 import as
they are. A nest that moves imports too: `num_moves` and its rows become
`[[relocation.move]]`, and `vortex_interval`, `track_level`, `max_vortex_speed`
and `corral_dist` become `[relocation.follow]`
([every key](../rw-wps-namelist-compatibility.md)). `--storm-nests` makes a
storm-following nest without a namelist ([storm nests](../storm-nests.md)).

## `&domains`

| key | imports | why the rest is refused |
|---|---|---|
| `input_from_hires` | `.false.` | high-resolution child terrain input is rejected (children SINT + blend the parent terrain). |
| `interp_method_type` | `2` | only SINT (2, the WRF default per Registry.EM_COMMON:2301) is implemented. |
| `nest_interp_coord` | `0` | isobaric nest re-interpolation is not implemented. |
| `vert_refine_method` | `0` | vertical nest refinement is rejected (identical e_vert/eta_levels/p_top on all domains). |

## `&dynamics`

| key | imports | why the rest is refused |
|---|---|---|
| `diff_opt` | `1`, `2` | 1 selects model-coordinate diffusion for km_opt=2/4; 2 selects the metric stress/scalar form. |
| `gwd_opt` | `0`, `1`, `3` | must be 0, 1 or 3 on every domain (WRF v4.7.1: 1 the KIM drag, 3 the GSL drag suite; 2 is not ported). |
| `mix_full_fields` | `.false.`, `.true.` | must contain Fortran logicals; the coordinate operator and named source requests import supplied values as declared. Generic metric-operator import retains its established full-field resolution. |
| `moist_adv_opt` | `0`, `1`, `2`, `3`, `4` | transport of moisture: 0 ordinary, 1 positive definite, 2 monotonic, 3 WENO, 4 WENO with the positive-definite limiter (3 and 4 experimental). |
| `momentum_adv_opt` | `1`, `3` | 1 standard, 3 fifth-order WENO; the positive-definite WENO, 4, belongs to moist_adv_opt and scalar_adv_opt. |
| `non_hydrostatic` | `.true.` | non_hydrostatic=.false. requires WRF calc_p_rho_phi hydrostatic density and the small_step_prep hydrostatic geopotential solve; the engine currently advances nonhydrostatic vertical momentum instead. |
| `scalar_adv_opt` | `0`, `1`, `2`, `3`, `4` | transport of numbers, volumes and aerosol: 0 ordinary, 1 positive definite, 2 monotonic, 3 WENO, 4 WENO with the positive-definite limiter (3 and 4 experimental). |
| `sfs_opt` | `0` | woof implements sfs_opt = 0 only (nonlinear backscatter stresses are not implemented). |

## `&fdda`

| key | imports | why the rest is refused |
|---|---|---|
| `grid_fdda` | `0`, `1`, `2` | 0 disables nudging; 1 selects grid analysis nudging; 2 selects spectral nudging. Active modes require a positive analysis interval and complete prepared analyses. |
| `grid_sfdda` | `0`, `1`, `2` | Surface analysis nudging requires grid_fdda=1 and complete native auxinput9 OLD/NEW records. Mode 2 couples FASDAS to Noah. |
| `obs_nudge_opt` | `0`, `1` | 0 disables observation nudging; 1 reads native OBS_DOMAIN files and runs WRF observation weights and tendencies on the GPU. |

## `&geogrid`

| key | imports | why the rest is refused |
|---|---|---|
| `geog_data_res` | `30s`, `5m`, `bnu_soil_30s`, `cglc_modis_lcz`, `default`, `islscp_soiltemp`, `modis_15s`, `modis_fpar`, `modis_lai`, `soilgrids` | each '+'-separated token must be one woof builds: 30s, 5m, bnu_soil_30s, default, islscp_soiltemp, modis_15s, modis_fpar, modis_lai, soilgrids from the GEOG tree, cglc_modis_lcz as the [static.highres] land cover (which also replaces terrain and soil); any other names a dataset woof does not build. |
| `map_proj` | `lambert`, `mercator`, `polar` | implemented projections: 'lambert', 'mercator', 'polar'. |

## `&noah_mp`

| key | imports | why the rest is refused |
|---|---|---|
| `dveg` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` | WRF has no other value that WOOF-ArWen runs |
| `noahmp_output` | `0`, `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_alb` | `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_btr` | `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_compact` | `2` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `opt_crop` | `0`, `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_crs` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_frz` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_gla` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_inf` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_infdv` | `0`, `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_irr` | `0`, `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_irrm` | `0`, `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_pedo` | `1` | woof's Noah-MP port implements opt_pedo values [1] (native PEDOTRANSFER_SR2006 when opt_soil=3; inactive with table-category soils). |
| `opt_rad` | `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_rsf` | `1`, `2`, `3`, `4` | WRF has no other value that WOOF-ArWen runs |
| `opt_run` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that WOOF-ArWen runs |
| `opt_runsrf` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that WOOF-ArWen runs |
| `opt_runsub` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that WOOF-ArWen runs |
| `opt_scf` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_sfc` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_snf` | `1`, `2`, `3`, `4`, `5` | WRF has no other value that WOOF-ArWen runs |
| `opt_snow_compact` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_soil` | `1`, `2`, `3`, `4` | WRF has no other value that WOOF-ArWen runs |
| `opt_stc` | `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `opt_tbot` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_tdrn` | `0`, `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `opt_tksno` | `1`, `2`, `3`, `4`, `5` | WRF has no other value that WOOF-ArWen runs |
| `opt_wetland` | `0` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_aerosol_readtable` | `.true.` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_bandnumber_opt` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `snicar_dust_optics_opt` | `0`, `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `snicar_dustoptics_opt` | `1` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_fresh_grain_opt` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `snicar_ice_ri_opt` | `1`, `2`, `3` | WRF has no other value that WOOF-ArWen runs |
| `snicar_lap_opt` | `0`, `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `snicar_rtsolver_opt` | `2` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_snowbc_intmix` | `.true.`, `.false.` | WRF has no other value that WOOF-ArWen runs |
| `snicar_snowdust_intmix` | `.true.`, `.false.` | WRF has no other value that WOOF-ArWen runs |
| `snicar_snowoptics_opt` | `3` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_snowshape_opt` | `1`, `2`, `3`, `4` | WRF has no other value that WOOF-ArWen runs |
| `snicar_solarspec_opt` | `0`, `1`, `2`, `3`, `4`, `5`, `6` | WRF has no other value that WOOF-ArWen runs |
| `snicar_solver_opt` | `1`, `2` | WRF has no other value that WOOF-ArWen runs |
| `snicar_use_aerosol` | `.true.` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_use_oc` | `.false.` | Noah-MP v5 option (UCAR licence, not taken); WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |

## `&physics`

| key | imports | why the rest is refused |
|---|---|---|
| `alb_sol` | `0`, `1` | must be 0 (unchanged land albedo) or 1 (sun-angle-dependent ALBSOL/ALBBCKSOL updated on radiation steps). |
| `bl_mynn_closure` | `2.5`, `2.6`, `3.0` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_cloudmix` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_cloudpdf` | `0`, `1`, `2` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf_dd` | `0` | WRF 4.8.0 MYNN-EDMF 8f8e8b5 option; WOOF-ArWen's MYNN generations do not read it |
| `bl_mynn_edmf_mom` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf_tke` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_ess` | `1` | WRF 4.8.0 MYNN-EDMF 8f8e8b5 option; WOOF-ArWen's MYNN generations do not read it |
| `bl_mynn_mixlength` | `0`, `1`, `2` | must be 1 or 2 (the implemented WRF MYNN mixing-length branches). |
| `bl_mynn_mixqt` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_mixscalars` | `0`, `1` | must be 0 (off) or 1 (MYNN scalar plume transport). |
| `bl_mynn_output` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_pbl_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `8`, `9`, `10`, `11`, `12`, `16`, `17`, `99`, `900`, `901` | WRF has no other value that WOOF-ArWen runs |
| `bl_pbl_physics = 6` | refused | WRF v4.6.1 to v4.8.0 define no bl_pbl_physics = 6 (the old MYNN level-3 selector), and wrf.exe stops on it ('The pbl option does not exist'); WRF selects the level-3 closure as bl_pbl_physics = 5 with bl_mynn_closure = 3.0, selecting the source-pinned WRF 4.7.1 MYNN generation |
| `bl_pbl_physics = 98` | refused | the WRF v4.7 surface-drag boundary-layer package (surfdragscheme) is not ported in this release |
| `cu_physics` | `0`, `1`, `2`, `3`, `5`, `6`, `7`, `10`, `11`, `14`, `16`, `93`, `94`, `95`, `96`, `99` | WRF has no other value that WOOF-ArWen runs |
| `cu_physics = 4` | refused | scale-aware SAS (WRF scalesasscheme) is not ported in this release; New SAS (96) is a different SAS generation |
| `cu_physics = 98` | refused | the WRF v4.7 cumulus package ducuscheme is not ported in this release |
| `flag_sm_adj` | `0`, `1` | real.exe's Noah-to-RUC soil moisture adjustment; must be 0 or 1, and nonzero requires RUC land surface. |
| `gwd_opt` | `0`, `1`, `3` | must be 0, 1 or 3 on every domain (WRF v4.7.1: 1 the KIM drag, 3 the GSL drag suite; 2 is not ported). |
| `icloud_bl` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `isfflx` | `0`, `1` | must be 0 (surface heat/moisture fluxes off) or 1 (on); WRF value 2 also needs woof's unported prescribed-flux/diffusion forcing path. |
| `isftcflx` | `0`, `1`, `2`, `3` | must be 0 (standard roughness over water), 1 (Donelan drag), 2 (Donelan drag with Garratt heat and moisture roughness) or 3 (Taylor-Yelland drag, MYNN surface layer only). |
| `iz0tlnd` | `0`, `1`, `2` | must be 0 (standard CZIL), 1 (Chen-Zhang), or 2 (fixed CZIL 0.1). |
| `kf_edrates` | `0`, `1` | 1 publishes KF entrainment/detrainment profiles and convective timescale; requires cu_physics=99. |
| `mfshconv` | `0`, `1` | must be 0 (off) or 1 (the EDMF shallow mass flux beside the QNSE PBL, module_bl_mfshconvpbl.F; WRF runs it only when the switch .EQ. 1, module_pbl_driver.F:1519). |
| `mosaic_lu` | `0`, `1` | must be 0 or 1; nonzero requires RUC land surface. |
| `mosaic_soil` | `0`, `1` | must be 0 or 1; nonzero requires RUC land surface. |
| `mp_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `10`, `11`, `13`, `14`, `15`, `16`, `17`, `18`, `19`, `21`, `22`, `24`, `26`, `27`, `28`, `29`, `30`, `38`, `40`, `50`, `51`, `52`, `53`, `55`, `56`, `95`, `96`, `97`, `106`, `900` | WRF has no other value that WOOF-ArWen runs |
| `mp_physics = 12` | refused | mp_physics=12 (Milbrandt-Yau three-moment, package milbrandt3mom) is not ported, and WRF 4.6.1 and 4.7.1 do not build it either: their Registry.EM_COMMON has its package line commented out and they ship no module_mp_milbrandt3mom.F, so wrf.exe stops on it too. It predicts a third moment (reflectivity) for each precipitating class; the two-moment Milbrandt-Yau scheme (mp_physics=9) carries no third moment and is not run in its place. |
| `mp_physics = 32` | refused | mp_physics=32 (full Khain-Lynn spectral bin microphysics, package full_khain_lynn) is not ported. It carries mass and number in dozens of size bins per hydrometeor class; the fast spectral bin scheme (mp_physics=30) is a different, reduced scheme and is not run in its place. |
| `mp_physics = 98` | refused | mp_physics=98 (large-scale condensation, package lscondscheme) is not ported. It removes supersaturation as instantaneous rain with no cloud or ice species; no woof scheme runs it, and none is run in its place. |
| `mp_physics = 99` | refused | mp_physics=99 (modified Kessler, package mkesslerscheme) is not ported. Its warm-rain rates differ from Kessler (mp_physics=1), which is not run in its place. |
| `mp_zero_out` | `0`, `1`, `2` | must be 0 (off), 1 (zero non-vapour species below mp_zero_out_thresh) or 2 (also floor vapour at zero), WRF phys/module_microphysics_zero_out.F. |
| `mp_zero_out_all` | `0`, `1` | must be 0 (moist array only, the WRF v4.6.1 default) or 1 (also the scalar arrays). |
| `no_mp_heating` | `0`, `1` | must be 0 (microphysics latent heating on, the WRF default) or 1 (heating off, module_big_step_utilities_em.F:5770-5782). |
| `num_land_cat` | `20`, `21`, `61` | the MODIFIED_IGBP_MODIS_NOAH category count the static build stamps: 21, 20 where geog_data_res selects the 15 arc-second MODIS land use without its lake class (modis_15s), or 61 where geog_data_res names a Local Climate Zone land cover (cglc_modis_lcz) and the urban canopy runs with use_wudapt_lcz = 1 (the importer checks that pairing). |
| `num_radn_layers` | `2` | Noah-MP v5 SNICAR band count; WOOF-ArWen runs the WRF-lineage v4.x Noah-MP, which has no such control |
| `opt_thcnd` | `1`, `2` | must be 1 (Johansen soil thermal conductivity) or 2 (McCumber-Pielke). |
| `pert_sas` | `.false.`, `.true.` | ARW omits the HWRF-only trigger perturbation, regardless of pert_sas (module_cu_sas.F:3063-3069, #if HWRF==1) |
| `ra_call_offset` | `-1`, `0` | must be -1 (old radiation call phase) or 0 (new radiation call phase). |
| `ra_lw_physics` | `0`, `1`, `3`, `4`, `5`, `7`, `31`, `99` | WRF has no other value that WOOF-ArWen runs |
| `ra_lw_physics = 14` | refused | WRF RRTMG-K longwave is not ported; RRTMG (4, with ra_rrtmg_variant = rrtmg_legacy for WRF's transcription) is the nearest scheme and is a different k-distribution |
| `ra_lw_physics = 24` | refused | WRF fast RRTMG longwave (module_ra_rrtmg_lwf) is a separately coded solver that is not ported; ra_lw_physics = 4 with ra_rrtmg_variant = rrtmg_legacy runs WRF's RRTMG transcription |
| `ra_sw_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `99` | WRF has no other value that WOOF-ArWen runs |
| `ra_sw_physics = 14` | refused | WRF RRTMG-K shortwave is not ported; RRTMG (4, with ra_rrtmg_variant = rrtmg_legacy for WRF's transcription) is the nearest scheme and is a different k-distribution |
| `ra_sw_physics = 24` | refused | WRF fast RRTMG shortwave (module_ra_rrtmg_swf) is a separately coded solver that is not ported; ra_sw_physics = 4 with ra_rrtmg_variant = rrtmg_legacy runs WRF's RRTMG transcription |
| `scalar_pblmix` | `0`, `1` | must be 0 (off) or 1 (WRF post-PBL scalar diffusion). |
| `sf_lake_physics` | `0`, `1` | must be integer 0 (off) or 1 (CLM lake). |
| `sf_mynn_sfcflux_land` | `0`, `1`, `2`, `3`, `4` | must be 0 or 1 (Zilitinkevich 1995), 2 (Yang 2008), 3 (Garratt 1992) or 4 (GFS). |
| `sf_mynn_sfcflux_water` | `0`, `1`, `2`, `3`, `4`, `5` | must be 0 (COARE 3.0), 1 (COARE 3.5), 2 (Davis z0, COARE 3.5 zt), 3 (Davis z0, Garratt zt), 4 (Taylor-Yelland z0, COARE 3.5 zt) or 5 (GFS). |
| `sf_ocean_physics` | `0`, `1`, `2` | must be 0 (off), 1 (Pollard) or 2 (3DPWP) |
| `sf_sfclay_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `10`, `89`, `91` | WRF has no other value that WOOF-ArWen runs |
| `sf_surface_physics` | `0`, `1`, `2`, `3`, `4`, `7`, `8` | WRF has no other value that WOOF-ArWen runs |
| `sf_surface_physics = 5` | refused | CLM4 (WRF clmscheme) is not ported in this release |
| `sf_surface_physics = 6` | refused | CTSM (WRF ctsmscheme) needs NCAR's external CTSM library, which this engine does not carry |
| `shalconv` | `0`, `1` | CU_SAS optional ARW shallow switch, default 1; explicit extension. |
| `shalwater_z0` | `0`, `1` | must be 0 (off) or 1 (the shallow-water roughness blend). |
| `slope_rad` | `0`, `1` | must be 0 or 1 on every domain (WRF Registry.EM_COMMON: 1 turns it on). |
| `sst_skin` | `0`, `1` | 0 disables skin SST; 1 evolves SSTSK and DTW |
| `swint_opt` | `0`, `1`, `2` | must be 0 (hold the radiation call's surface shortwave for the interval) or 1 (fit it to the zenith cosine at every radiation call and evaluate the fit on every step) or 2 (FARMS, woof.core.farms). |
| `tempo_aerosolaware` | `0` | WRF 4.8.0 TEMPO flag; read only with mp_physics = 88 |
| `tempo_hailaware` | `0` | WRF 4.8.0 TEMPO flag; read only with mp_physics = 88 |
| `tke_budget` | `0`, `1` | MYNN TKE budget output |
| `topo_shading` | `0`, `1` | must be 0 or 1 on every domain (WRF Registry.EM_COMMON: 1 turns it on). |
| `topo_wind` | `0`, `1`, `2` | must be 0, 1 or 2 on every domain (WRF v4.7.1: 1 Jimenez-Dudhia, 2 the VAR form). |
| `use_lakedepth` | `0`, `1` | must be integer 0 (constant depth) or 1 (input bathymetry). |
| `use_mp_re` | `0`, `1` | must be 0 (legacy-RRTMG calculated radii) or 1 (use the WRF microphysics scheme table). |
| `ysu_topdown_pblmix` | `0`, `1` | must be 0 or 1 (top-down radiation-driven PBL mixing). |

## `&share`

| key | imports | why the rest is refused |
|---|---|---|
| `wrf_core` | `ARW` | only ARW is supported. |
