"""A191: every checkpoint writer echoes a run's configuration the same way.

The breakage this prevents: the resident writer dropped nine default-off
RunConfig keys from a checkpoint's ``config`` echo and the streamed writer
wrote ``dataclasses.asdict(cfg)`` whole, so two checkpoints of one state,
one per memory road, compared unequal though every array matched
(tests/test_streamed_relocation_rebuild_gpu.py's
test_live_bounded_move_keeps_owner_and_continues_exactly failed on the
2.8.1 bench cards).  The out-of-core store writer had the same raw echo.

Each case writes the same NumPy-backed state through the resident writer
(``woof.io.restart.write_restart``), the streamed writer
(``tilestream.restart_stream.write_streamed_restart``) and the store writer
(``tilestream.checkpoint.write_store_restart``) and requires one echo from
all three, at the defaults and with each default-off field moved.  CPU only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core import thompson_contract
from woof.core.thompson_contract import TableAsset
from woof.io import restart
from woof.physics_compat import THOMPSON_FORK_TABLE_ROOT_ENV
from test_restart import (
    _cfg, _fill_setup, _identity_bound_physics_state, _shim_driver_state)


@pytest.fixture(autouse=True)
def staged_fork_tables(tmp_path, monkeypatch):
    """A staged Thompson WRF 3.9 fork table set, pinned by its own sizes and SHA-256.

    An mp=28 checkpoint under thompson_version = "wrf_39_noaa" binds the fork's
    process tables (restart._thompson_fork_table_identity validates every asset).
    The v4.6.1 tables these tests bind come from the checkout's packaged root;
    the fork set has no checkout copy, so on a machine whose HOME had not staged
    it every fork row refused with a missing qr_acr_qg.dat.  Stand-ins pinned as
    tests/test_thompson_fork_restart_identity.py pins them keep the validation
    real and the rows independent of the machine.
    """
    fork = tmp_path / "staged-thompson-wrf39-noaa"
    fork.mkdir()
    assets = []
    for asset in thompson_contract.FORK_TABLE_ASSETS:
        payload = f"fork stand-in {asset.filename}".encode()
        (fork / asset.filename).write_bytes(payload)
        assets.append(TableAsset(asset.filename, len(payload),
                                 hashlib.sha256(payload).hexdigest()))
    monkeypatch.setattr(thompson_contract, "FORK_TABLE_ASSETS", tuple(assets))
    monkeypatch.setenv(THOMPSON_FORK_TABLE_ROOT_ENV, str(fork))
    return fork


#: development branch: bound wherever a land surface runs prognostic sea ice.
_SEAICE_BOUND = ("seaice_prognostic", "seaice_initial_thickness",
                 "seaice_new_ice_thickness", "seaice_ocean_heat_flux")

#: Every default-off field restart._drop_default_off_run_keys drops at its
#: default, moved, as (overrides, the keys the echo must then carry).
MOVED = {
    "umove": (dict(umove=12.0), {"umove"}),
    "vmove": (dict(vmove=-8.0), {"vmove"}),
    "output_diagnostics": (dict(output_diagnostics=1), {"output_diagnostics", "diag_int", "wind_int"}),
    "diag_int": (dict(diag_int=30), {"diag_int"}),
    "wind_int": (dict(wind_int=10), {"wind_int"}),
    "thompson_version": (dict(mp_physics=28, moist=True, thompson_version="wrf_39_noaa"), {"thompson_version"}),
    "thompson_fork_snow_fall": (dict(mp_physics=28, moist=True, thompson_version="wrf_39_noaa", thompson_fork_snow_fall="wrf_39_noaa"), {"thompson_version", "thompson_fork_snow_fall"}),
    "upper_wind_limiter_form": (dict(upper_wind_limiter_form="noaa_wrf39"),
                                {"upper_wind_limiter_form"}),
    "adaptive_nest_lattice": (dict(adaptive_nest_lattice=True),
                              {"adaptive_nest_lattice"}),
    "zadvect_implicit": (dict(zadvect_implicit=1), {"zadvect_implicit"}),
    "zadvect_implicit_variant": (
        dict(zadvect_implicit=1, zadvect_implicit_variant="wrf_legacy"),
        {"zadvect_implicit", "zadvect_implicit_variant"}),
    "ruc_irrigation": (dict(ruc_irrigation="wrf_45"), {"ruc_irrigation"}),
    "ruc_qvg_cold_start": (dict(ruc_qvg_cold_start="air"),
                           {"ruc_qvg_cold_start"}),
    "ruc_2m_diagnostic": (dict(ruc_2m_diagnostic="log_profile"),
                          {"ruc_2m_diagnostic"}),
    "ruc_snow": (dict(ruc_snow="wrf_45"), {"ruc_snow"}),
    "w_crit_cfl": (dict(zadvect_implicit=1, w_crit_cfl=2.0),
                   {"zadvect_implicit", "w_crit_cfl"}),
    "slope_rad": (dict(slope_rad=1), {"slope_rad"}),
    "topo_shading": (dict(slope_rad=1, topo_shading=1, shadlen=20000.0),
                     {"slope_rad", "topo_shading", "shadlen"}),
    # YSU runs here, so its generation (default wrf_480, 2.9.0) is bound too.
    "topo_wind": (dict(bl_pbl_physics=1, sf_sfclay_physics=1, topo_wind=1),
                  {"topo_wind", "ysu_version"}),
    "gwd_opt": (dict(gwd_opt=1), {"gwd_opt"}),
    # Noah runs here, so development branch's default-on prognostic sea ice
    # and its parameters are read and bound too (_SEAICE_BOUND).
    "sf_surface_mosaic": (dict(sf_surface_physics=2, sf_surface_mosaic=1,
                               mosaic_cat=2),
                          {"sf_surface_mosaic", "mosaic_cat",
                           *_SEAICE_BOUND}),
    # The single-layer urban model runs here, so its water-balance
    # generation (default wrf_480, 2.9.0) is bound too.
    "mosaic_urban_canopy": (dict(sf_surface_physics=2, sf_urban_physics=1,
                                 sf_surface_mosaic=1,
                                 mosaic_urban_canopy="every_tile"),
                            {"sf_surface_mosaic", "mosaic_cat",
                             "urban_water_balance",
                             "mosaic_urban_canopy", *_SEAICE_BOUND}),
    "diff_opt": (dict(diff_opt=1), {"diff_opt", "mix_full_fields"}),
    "mix_full_fields": (dict(diff_opt=1, mix_full_fields=False),
                        {"diff_opt", "mix_full_fields"}),
    "scalar_pblmix": (dict(scalar_pblmix=1), {"scalar_pblmix"}),
    "use_rap_aero_icbc": (dict(use_rap_aero_icbc=True), {"use_rap_aero_icbc"}),
    "sf_lake_physics": (dict(sf_lake_physics=1),
                        {"sf_lake_physics", "use_lakedepth",
                         "lakedepth_default", "lake_min_elev"}),
    "spp_conv": (dict(spp_conv=1), {"spp_conv"}),
    "spp_pbl": (dict(spp_pbl=1), {"spp_pbl"}),
    "ruc_soilprop": (dict(ruc_soilprop="wrf_461"), {"ruc_soilprop"}),
    # terrain_clock is no longer default-off: from 2.8.8 its default
    # ("local_face") is echoed and "measured" drops out
    # (test_the_terrain_clock_default_is_echoed_and_measured_drops_out).
    "bl_mynn_cloud_tendency_form": (
        dict(bl_mynn_version="gsd_41", bl_mynn_cloud_tendency_form="gsd_41"),
        {"bl_mynn_version", "bl_mynn_cloud_tendency_form"}),
    "bl_mynn_version": (dict(bl_mynn_version="gsd_41"), {"bl_mynn_version"}),
    "bl_mynn_gsd41_unsquared_qtke": (dict(bl_mynn_gsd41_unsquared_qtke=True),
                                     {"bl_mynn_gsd41_unsquared_qtke"}),
    "mynn_sfclay_variant": (dict(mynn_sfclay_variant="gsl_wrf39"),
                            {"mynn_sfclay_variant"}),
    # MY1 (3.0.3): on by default, echoed only where the wrf_461 MYNN PBL
    # reads it, so moving it means running that PBL.  ML1 (the BouLac length
    # sign) is read by the same PBL and is echoed with it.
    "mynn_fixes_v61": (dict(bl_pbl_physics=5, sf_sfclay_physics=5),
                       {"mynn_fixes_v61", "mynn_boulac_down_sign",
                        "mynn_fill_heat_once"}),
    # ML1's second key (3.0.3): on by default, echoed only where the BouLac
    # (8) or k-epsilon (17) PBL reads it.
    "pbl_boulac_down_sign": (dict(bl_pbl_physics=8, sf_sfclay_physics=1),
                             {"pbl_boulac_down_sign"}),
    # MY2 (3.0.16): on by default, echoed only under a MYNN generation that
    # reads it.
    "mynn_column_mass": (dict(bl_pbl_physics=5, sf_sfclay_physics=5,
                              bl_mynn_version="gsd_41"),
                         {"mynn_column_mass", "mynn_boulac_down_sign",
                          "mynn_fill_heat_once", "bl_mynn_version"}),
    # MY3 (3.0.18): on by default, echoed only under a MYNN generation that
    # reads it (wrf_461 and gsd_41), with the other keys that PBL reads.
    "mynn_fill_heat_once": (dict(bl_pbl_physics=5, sf_sfclay_physics=5),
                            {"mynn_fixes_v61", "mynn_boulac_down_sign",
                             "mynn_fill_heat_once"}),
    "cycling": (dict(bl_mynn_version="gsd_41", cycling=True),
                {"bl_mynn_version", "cycling"}),
    "diff_6th_form": (dict(diff_6th_form="noaa_wrf39", diff_6th_factor2=0.04),
                      {"diff_6th_form", "diff_6th_factor2"}),
    "mp_zero_out": (dict(mp_zero_out=2),
                    {"mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all"}),
    "v_sca_adv_order": (dict(v_sca_adv_order=5), {"v_sca_adv_order"}),
    "v_mom_adv_order": (dict(v_mom_adv_order=5), {"v_mom_adv_order"}),
    "rrtmg_cloud_optics_form": (
        dict(rrtmg_cloud_optics_form="noaa_wrf39"),
        {"rrtmg_cloud_optics_form"}),
    "swint_opt": (dict(swint_opt=1), {"swint_opt"}),
    "aer_opt": (dict(aer_opt=3, mp_physics=28, moist=True,
                     ra_physics=4, ra_rrtmg_variant="rrtmg_legacy"),
                {"aer_opt"}),
    "rrtmg_aer3_type_source": (
        dict(aer_opt=3, mp_physics=28, moist=True, ra_physics=4,
             ra_rrtmg_variant="rrtmg_legacy",
             rrtmg_aer3_type_source="landmask"),
        {"aer_opt", "rrtmg_aer3_type_source"}),
    "alb_sol": (dict(alb_sol=1), {"alb_sol"}),
}

#: The keys an echo at every default leaves out.
DEFAULT_OFF = frozenset({
    "mfshconv",  # Read only by the active QNSE (PBL=4) package.
    "use_theta_m",
    # Added port controls are absent while their scheme or forcing is off.
    "bmj_rad_feedback", "cam_abs_freq_s", "co2tf", "ifsnow",
    "force_read_thompson", "write_thompson_mp38table", "write_thompson_tables",
    "gsfcgce_2ice", "gsfcgce_hail",
    "lagday", "sst_skin", "sst_update", "surface_analysis", "tmn_update",
    "mindeepfreq", "minshallowfreq", "numbins", "rbinsize", "shalconv",
    "shallowcu_forced_ra", "thbinsize",
    # Settings intake: neutral SMS controls and disabled averaged fluxes
    # preserve the pre-intake header bytes.
    "tke_adv_opt", "sfs_opt", "m_opt", "tke_mix2_off", "tke_mix6_off",
    "do_avgflx_em", "do_avgflx_cugd",
    "output_diagnostics", "diag_int", "wind_int",
    # 2.9.10: WRF's ghg_input at the engine's fixed gases (0), absent as in
    # a header written before the key (checkpoint_identity).
    "ghg_input",
    # 3.0.20: WRF's cloud overlap at the one every earlier run drew.
    "cldovrlp", "idcor",
    "rain_mix6_off",
    # Theta relaxed on inflow cells only (experimental): off is absent.
    "relax_theta_inflow_only",
    # The isobaric ground floor at its default is absent, as in every earlier header.
    "vinterp_ground_floor",
    # The outflow edge at its default ("model") is absent; "forcing" binds.
    "lbc_outflow",
    # 3.0.2: the boundary hydrometeor envelope at 25 km, the constant every
    # earlier run served with, is absent as in a header written before the
    # key (checkpoint_identity).
    "lbc_hydrometeor_envelope_km",
    "ruc_snow_closure",
    "qv_relaxation_mass",
    "umove", "vmove",
    # 2.9.11: the Fitch wind-farm controls with farm physics off
    # (labs/windfarm, woof.wind_table.drop_inert_config).
    "wind_farm_scheme", "wind_farms", "wind_farm_table",
    "windfarm_tke_factor", "wind_farm_max_dx_m",
    # The ocean mixed layer (2.9.1) off: dropped, as in a header written
    # before the keys existed.
    "sf_ocean_physics", "oml_hml0", "oml_gamma", "oml_relaxation_time",
    # Inactive G3 fields preserve pre-G3 checkpoint identities.
    "cugd_avedx",
    "maxiens",
    "maxens",
    "maxens2",
    "maxens3",
    "ensdim",
    "cu_diag",
    "convtrans_avglen_m",
    # Inactive New SAS knobs (read only by cu_physics = 96) preserve
    # pre-NSAS checkpoint identities.
    "nsas_dx_factor", "sas_pgcon",
    # The aer_opt = 2 controls and the lightning package (golden/ports-rad),
    # absent while unread, as in a 2.8.9 header
    # (config.drop_inactive_radiation_port_keys).
    "aer_type", "aer_aod550_opt", "aer_angexp_opt", "aer_ssa_opt",
    "aer_asy_opt", "aer_aod550_val", "aer_angexp_val", "aer_ssa_val",
    "aer_asy_val", "aer_auxinput15", "aer_auxinput15_interval",
    "lightning_option", "lightning_dt", "lightning_start_seconds",
    "flashrate_factor", "iccg_method", "iccg_prescribed_num",
    "iccg_prescribed_den", "cellcount_method", "cldtop_adjustment",
    "do_radar_ref",
    "thompson_version", "thompson_fork_snow_fall", "thompson_table_dir",
    "upper_wind_limiter_form",
    "adaptive_nest_lattice", "zadvect_implicit", "w_crit_cfl", "slope_rad",
    "topo_shading", "shadlen", "topo_wind", "gwd_opt", "sf_surface_mosaic",
    "mosaic_cat", "mosaic_urban_canopy", "diff_opt", "mix_full_fields",
    "zadvect_implicit_variant",
    # 2.8.5: post-PBL scalar diffusion, the analyzed aerosol start and the
    # CLM lake quartet, each absent at its default as in a 2.8.4 header.
    "scalar_pblmix", "use_rap_aero_icbc", "sf_lake_physics", "use_lakedepth",
    "lakedepth_default", "lake_min_elev",
    # MYNN-EDMF's split number-species mixing keys, absent at 0.
    "bl_mynn_mixaerosols", "bl_mynn_mixnumcon",
    "spp_conv", "spp_pbl",
    "ruc_soilprop",
    # terrain_clock left this set in 2.8.8: its default, "local_face",
    # is echoed, and "measured" (every earlier header's clock) drops out.
    "bl_mynn_version", "bl_mynn_gsd41_unsquared_qtke", "bl_mynn_cloud_tendency_form",
    "mynn_sfclay_variant",
    # WRF v4.8.0 MYNN-SFC roughness keys, absent at their Registry defaults.
    "sf_mynn_sfcflux_land", "sf_mynn_sfcflux_water", "shalwater_z0",
    # The upstream MYNN v6.1 fixes (correct-mode MY1): default on, echoed
    # only under the wrf_461 MYNN PBL; this fixture runs no PBL.
    "mynn_fixes_v61",
    # WRF v4.8.0 assembly: dynamic lightning (option 0), the gwd_opt = 1
    # generation and its two keys (gwd_opt 0), and the Shin-Hong generation
    # and logicals (bl_pbl_physics != 11) are dropped while their scheme is off.
    "dyn_lightning_option", "coul_pos", "coul_neg", "coul_neu", "j_pos", "j_neg", "j_neu",
    "gwdo_version", "gwd_dx_factor", "gwd_if_nonhyd",
    "shinhong_version", "shinhong_nonlocal_flux", "shinhong_scu_mixing", "shinhong_ke_dissipation",
    # Noah-MP SNICAR optical sets and LAP controls: absent unless opt_alb = 3
    # selects them (woof.checkpoint_identity).
    "snicar_ice_ri_opt", "snicar_dust_optics_opt",
    "snicar_lap_opt", "snicar_lap_table", "snicar_lap_series",
    # SNICAR incident spectrum, band count and solver, and the Noah-MP wetland
    # option: absent at their defaults (fold/noahmp-clean wetland/spectra/Toon).
    "snicar_solarspec_opt", "snicar_bandnumber_opt", "snicar_solver_opt", "noahmp_wetland",
    # The experimental physics options, absent while off.
    "pbl3d_opt", "cloud_shadow_3d", "p3_wet_ice_refl",
    # Noah-MP snow conductivity at option 1 and the snow-layer cold-start
    # profile while Noah-MP is off: absent (woof.checkpoint_identity).
    "opt_tksno", "noahmp_snow_tinit",
    # TEMPO's optional coupling arms, absent while off.
    "tempo_ml_for_bl_nc", "tempo_surface_emission_before",
    # The TEMPO generation and its hail switch, absent unless TEMPO runs
    # v3.2.5 (a header without them ran v3.0.3).
    "tempo_version", "tempo_hailhyperaware",
    # TEMPO's limiter, absent at "auto".
    "tempo_rain_snow_limiter",
    # The SA-TKE-EDMF and GFS SAS column arithmetic, absent at "double".
    "satmedmf_precision", "gfs_sas_precision",
    # TEMPO's arithmetic, absent at "auto".
    "tempo_precision",
    # The phase-one physics order, absent at "wrf".
    "physics_order",
    # SA-TKE-EDMF's option set (absent at "hr4") and GFS photochemistry (absent off, "double").
    "satmedmf_options", "oz_phys_2015", "h2o_phys", "gfs_photochem_precision",
    # TEMPO's inner step (opt-in), absent at 0 (off).
    "tempo_inner_seconds",
    # TEMPO's sedimentation words (opt-in), absent at -1 (explicit) and 0 (decfl 10).
    "tempo_sedi_semi", "tempo_decfl", "tempo_profile",
    # The RUC sea-ice threshold switch, absent at 0 as in a 2.8.5 header.
    "fractional_seaice",
    # real.exe's seaice_threshold at its 100 K Registry default (converts
    # nothing), and the operational output controls while off.
    "seaice_threshold", "prec_acc_dt", "prec_acc_dt1", "gsd_diagnostics",
    "reset_interval1", "history_interval2_s", "history_interval_change_s",
    # The per-run smoke-off sentence, absent while empty.
    "smoke_off_reason",
    # The WRF v4.6.1 sixth-order filter form and no mp_zero_out pass.
    "diff_6th_form", "diff_6th_factor2",
    "mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all",
    "ruc_irrigation", "ruc_qvg_cold_start", "ruc_2m_diagnostic",
    "ruc_snow",
    # WRF's advection orders, dropped by the echo at their Registry
    # defaults (3, 3, 5) as in a header written before they existed.
    "v_sca_adv_order", "v_mom_adv_order", "h_mom_adv_order",
    "swint_opt", "aer_opt", "rrtmg_cloud_optics_form", "rrtmg_smoke_manifest",
    "alb_sol", "rrtmg_aer3_type_source",
    # Output-only surface energy carriers, dropped by the echo when off.
    "surface_energy_diag",
    "cycling",
    # 2.9.0 (golden/wrf-fixes).  WRF's only implemented scalar advection
    # operator and the WRF 4.7.1 urban canopy drop at their defaults; the
    # YSU, Noah-MP snow-aging and SLUCM water selectors are scheme-scoped
    # and absent while their scheme is off (this fixture runs none of
    # them).  solar_generation is NOT here: its default, "wrf_480", is
    # echoed, and "wrf_461" (every earlier header's sun) drops out.
    "scalar_adv_opt", "urban_ucm_generation", "urban_treeoption",
    "urban_ttscheme", "urban_fvg", "urban_table_dir", "ysu_version",
    "noahmp_snow_age", "urban_water_balance",
    # The NTU/UDM source generations (woof.mp_generations) are scheme-scoped
    # too; this fixture runs neither scheme.
    "ntu_version", "udm_version",
    # 2.9.0 correct mode (woof/correct_mode.py): default on, but echoed only
    # where its scheme reads it; this fixture runs neither WSM6 nor New
    # Tiedtke, so both are absent, as in a 2.8.9 header.
    "wsm6_conservative_surface", "ntiedtke_dry_mass_coupling",
    "wdm6_conservative_surface", "thompson_cloud_surface_booking",
    "wsm3_conservative_surface", "wsm5_conservative_surface",
    "wsm7_conservative_surface",
    # 2.9.7 HN1 (hydrometeor handover numbers): read by Thompson and
    # Morrison only, so absent here, as in a 2.9.6 header.
    "hydrometeor_handover_numbers",
    # SN1 (Noah-MP snowmelt-reset ESTG): read by Noah-MP only, so absent here.
    "noahmp_melt_reset_esat",
    # 3.0.3 ML1 (MYNN BouLac downward length sign): read by MYNN only, so
    # absent here.
    "mynn_boulac_down_sign",
    # 3.0.3 ML1's second key (BouLac and k-epsilon PBL length sign): read by
    # those PBLs only, so absent here.
    "pbl_boulac_down_sign",
    # 3.0.16 MY2 (MYNN column water): read by MYNN only, so absent here.
    "mynn_column_mass",
    # 3.0.18 MY3 (MYNN repair fill heat): read by MYNN only, so absent here.
    "mynn_fill_heat_once",
    # 3.0.20: WB4's second key, read by the cumulus schemes it scales.
    "cumulus_dry_mass_coupling",
    "cumulus_rain_ends_with_hold",
    # 3.0.20 GF1 (Grell-Freitas column): read by Grell-Freitas only, so absent here.
    "gf_closed_column",
    # 3.0.20 TK1: read by the original Tiedtke only, so absent here.
    "tiedtke_closed_budget",
    "kf_closed_heat",
    # 3.0.20: read by the Arakawa-Schubert and shallow schemes only, so absent here.
    "sas_closed_budget",
    "nscv_closed_budget",
    "shallow_dry_mass_coupling",
    "uwshcu_surface_rain",
    # 2.9.7 tc/nest: the nest accumulation archive is echoed only on a nested
    # domain with the archive on (restart._drop_inert_nest_archive); this
    # fixture is not nested, so it is absent, as in a 2.9.6 header.
    "nest_accumulation_archive",
    # 2.9.4 capabilities campaign, each absent at its default as in a 2.9.3
    # header: development branch's 3-D PWP controls (dropped with the
    # ocean off), development branch's default-on shadow (explicit 0 binds),
    # development branch's ocean door, development branch's output-only
    # HAILCAST selectors, development branch's keys (read only under a land
    # surface) and development branch's lake-state analysis.
    "ocean_levels", "ocean_analysis", "ocean_analysis_source",
    "ocean_mld_climatology", "omdt", "ocean_z", "ocean_t", "ocean_s",
    "ra_sw_eclipse", "ocean_config", "hailcast_opt", "haildt",
    # fix/hailcast: the HAILCAST generation, absent at its default like the
    # other output-only HAILCAST selectors.
    "hailcast_version",
    "seaice_prognostic", "seaice_initial_thickness",
    "seaice_new_ice_thickness", "seaice_ocean_heat_flux",
    "lake_state_source", "lake_state_path", "lake_state_accept_licence",
    # Qualified port controls absent while their feature is inactive.
    # The historical emitted-byte and checkpoint digest tests below
    # retain their original authorities. Active-feature tests bind these.
    'acc_phy_tend', 'accum_mode', 'aercu_fct', 'afwa_bad_data_check',
    'afwa_diag_opt', 'afwa_icing_opt', 'afwa_ptype_ccn_tmp', 'afwa_ptype_opt',
    'afwa_ptype_tot_melt', 'afwa_radar_opt', 'afwa_therm_opt', 'afwa_vil_opt',
    'afwa_vis_opt', 'aitken_mode', 'auxhist22_begin_s', 'auxhist22_end_s',
    'auxhist22_interval_s', 'auxhist22_outname', 'auxhist23_begin_s', 'auxhist23_end_s',
    'auxhist23_interval_s', 'auxhist23_outname', 'auxhist3_interval', 'bucket_j',
    'bucket_mm', 'coarse_mode', 'couple_farms', 'cu_rad_feedback',
    'dfi_bckstop_seconds', 'dfi_constant_bc', 'dfi_cutoff_seconds', 'dfi_fwdstop_seconds',
    'dfi_nfilter', 'dfi_opt', 'dfi_savehydmeteors', 'dfi_time_dim',
    'dfi_write_dfi_history', 'dfi_write_filtered_input', 'diurnal_diag', 'dm_has_traj',
    'extrap_below_grnd', 'fdda_end', 'fdda_start', 'fft_filter_lat',
    'frames_per_auxhist22', 'frames_per_auxhist23', 'io_form_sgfdda', 'max_obs',
    'max_ts_level', 'max_ts_locs', 'mean_diag', 'mean_freq',
    'mean_interval', 'mfshconv', 'moist_adv_dfi_opt', 'nssl_alphah',
    'nssl_alphahl', 'nssl_cccn', 'nssl_icdx', 'nssl_icdxhl',
    'ntu_ccnty', 'num_traj', 'obs_coef_mois', 'obs_coef_pstr',
    'obs_coef_temp', 'obs_coef_wind', 'obs_domain_id', 'obs_dpsmx',
    'obs_dtramp', 'obs_idynin', 'obs_inputfile', 'obs_ionf',
    'obs_ipf_errob', 'obs_ipf_in4dob', 'obs_ipf_init', 'obs_ipf_nudob',
    'obs_levelidn', 'obs_max_sndng_gap', 'obs_no_pbl_nudge_q', 'obs_no_pbl_nudge_t',
    'obs_no_pbl_nudge_uv', 'obs_npfi', 'obs_nudge_mois', 'obs_nudge_opt',
    'obs_nudge_pstr', 'obs_nudge_temp', 'obs_nudge_wind', 'obs_nudgezfullmin',
    'obs_nudgezfullr1_q', 'obs_nudgezfullr1_t', 'obs_nudgezfullr1_uv', 'obs_nudgezfullr2_q',
    'obs_nudgezfullr2_t', 'obs_nudgezfullr2_uv', 'obs_nudgezfullr4_q', 'obs_nudgezfullr4_t',
    'obs_nudgezfullr4_uv', 'obs_nudgezmax', 'obs_nudgezrampmin', 'obs_nudgezrampr1_q',
    'obs_nudgezrampr1_t', 'obs_nudgezrampr1_uv', 'obs_nudgezrampr2_q', 'obs_nudgezrampr2_t',
    'obs_nudgezrampr2_uv', 'obs_nudgezrampr4_q', 'obs_nudgezrampr4_t', 'obs_nudgezrampr4_uv',
    'obs_parent_grid_ratio', 'obs_prt_freq', 'obs_prt_max', 'obs_rinsig',
    'obs_rinxy', 'obs_scl_neg_qv_innov', 'obs_sfc_scheme_horiz', 'obs_sfc_scheme_vert',
    'obs_sfcfacr', 'obs_sfcfact', 'obs_stand_lon', 'obs_truelat1',
    'obs_truelat2', 'obs_twindo', 'p_lev_diags', 'p_lev_diags_dfi',
    'p_lev_interval_s', 'p_lev_missing', 'polar', 'press_levels',
    'pxlsm_modis_veg', 'pxlsm_smois_init', 'pxlsm_soil_nudge', 'rrtmg_aer3_source',
    'sgfdda_inname', 'sgfdda_interval_m', 'shcu_physics', 'solar_diagnostics',
    'td_cutinspeed', 'td_cutoutspeed', 'td_diameter', 'td_ewfx',
    'td_ewfy', 'td_hubheight', 'td_power', 'td_pwfx',
    'td_pwfy', 'td_stdthrcoef', 'td_turbgridid', 'td_turbpercell',
    'time_step_dfi', 'tracer_adv_opt', 'tracer_mix2_off', 'tracer_mix6_off',
    'tracer_opt', 'tracer_pblmix', 'traj_opt', 'trajectory_input',
    'ts_buf_size', 'tslist', 'tslist_unstagger_winds', 'use_tot_or_hyd_p',
    'windfarm_deg', 'windfarm_fitch_version', 'windfarm_ij', 'windfarm_induction', 'windfarm_overlap_method',
    'windfarm_wake_model', 'windturbines_spec', 'z_lev_diags', 'z_lev_diags_dfi',
    'z_lev_interval_s', 'z_lev_missing', 'z_levels',
    # The 3.0.0 port folds (WRF 4.7.1 options, irrigation, MAD-WRF, sea-ice
    # snow and thickness, SNICAR, the TC surface and waves, UH layers): each
    # control is dropped from the echo while it holds its default, so pre-3.0
    # headers keep their identities (woof/io/restart.py configuration_echo).
    '_legacy_h_sca', 'afwa_buoy_opt', 'afwa_severe_opt', 'diag_print',
    'grav_settling', 'irr_daily_amount', 'irr_end_julianday', 'irr_freq',
    'irr_num_hours', 'irr_ph', 'irr_start_hour', 'irr_start_julianday',
    'kfeta_trigger', 'madwrf_cldinit', 'madwrf_dt_nudge', 'madwrf_dt_relax',
    'madwrf_opt', 'momentum_adv_opt', 'opt_runsrf', 'opt_runsub', 'ra_call_offset', 'rk_ord',
    'seaice_albedo_opt', 'seaice_snowdepth_max', 'seaice_snowdepth_min',
    'seaice_snowdepth_opt', 'seaice_thickness_default', 'seaice_thickness_opt',
    'sf_surf_irr_scheme', 'snicar_bc_ppb', 'snicar_bubble_radius_um',
    'snicar_dust_ppm', 'snicar_fresh_grain_opt', 'snicar_ice_density', 'snicar_snowbc_intmix',
    'snicar_snowdust_intmix', 'snicar_snowshape_opt', 'tc_fetch_m',
    'tc_flux_curve', 'tc_horizontal_length_m', 'tc_spray', 'tc_spray_partition',
    'tc_wave_roughness', 'tc_wave_source', 'ua_phys', 'uh_layers', 'waves',
    'waves_options', 'wtddt',
    # WRF v4.8.0 kim_tofd (port/wrf-480 L07), absent while off.
    'kim_tofd', 'tofd_factor',
    # WRF v4.8.0 port: cu_physics=3's generation is dropped from the echo
    # unless cu_physics=3 runs GFL, so earlier headers keep their identities.
    'cu_gf_version',
    # Noah-MP snow compaction C_bd option, dropped at its WRF default 1.
    'opt_snow_compact',
    # Noah-MP scale-aware ground SCF selector, absent at its default 1.
    'opt_scf',
})


def _checkpoint_state(cfg, monkeypatch):
    """The same bound NumPy-backed setup for echo and restore witnesses."""
    state, driver = _shim_driver_state(cfg, monkeypatch)
    if cfg.ra_rrtmg_variant == "rrtmg_legacy" and (
            cfg.ra_physics > 0 or cfg.ra_lw_physics > 0 or cfg.ra_sw_physics > 0):
        # The selected legacy adapter has a real stock identity even though
        # these CPU tests never execute radiation. Bind its required setup
        # just as the restart identity fixture binds the modern adapter.
        from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
        setup = _identity_bound_physics_state(cfg, monkeypatch)[1].radiation_callable
        radiation = object.__new__(RRTMGLegacyRadiation)
        for name in ("start_time", "latitude_deg", "longitude_deg"):
            setattr(radiation, name, getattr(setup, name))
        driver.radiation_callable = radiation
    if cfg.sf_surface_physics == 2:
        driver.noah_params = _identity_bound_physics_state(
            cfg, monkeypatch)[1].noah_params
    if cfg.sf_surface_mosaic:
        # The tile identity a mosaic header binds, without the tiles: this
        # file reads the configuration echo, not the tile carriers
        # (tests/test_noah_mosaic_driver.py checkpoints those on a card).
        from woof.core.noah_mosaic import MosaicCategories
        driver.noah_mosaic = SimpleNamespace(
            mosaic_cat=cfg.mosaic_cat, xice_threshold=0.5,
            categories=MosaicCategories(isurban=13, isice=15, iswater=17,
                                        natural=7, lcz=()))
    _fill_setup(state)
    return state, driver


def _echoes(cfg, monkeypatch, tmp_path, *, surface_receipt=None) -> dict[str, dict]:
    """The ``config`` each of the three writers puts in its header."""
    from tilestream import checkpoint, physics_inventory, restart_stream

    state, _driver = _checkpoint_state(cfg, monkeypatch)
    if cfg.umove or cfg.vmove:
        # _fill_setup deliberately writes nonzero bytes into every setup
        # array; active moving-frame fixtures must represent flat ground.
        state.ht[...] = 0.0
    if surface_receipt is not None:
        state._ensemble_surface_state = surface_receipt
    paths = {"resident": restart.write_restart(
        tmp_path / "resident.npz", state, cfg)}
    # After the resident write, which seeds diff_opt = 1's thermal
    # reference on the state it checkpoints.
    store = {key: value.copy() for key, value in
             physics_inventory.carrier_manifest(state).items()}
    scalars = physics_inventory.carrier_scalars(state)
    paths |= {
        "streamed": restart_stream.write_streamed_restart(
            tmp_path / "streamed.npz", store, cfg, scalars=scalars,
            setup=restart_stream.capture_domain_setup(state),
            template_state=state, check_pinned=False).path,
        "store": checkpoint.write_store_restart(
            tmp_path / "store.npz", store, scalars,
            checkpoint.DomainSetup.capture(state, cfg), cfg),
    }
    return {road: restart.read_restart_header(path)["config"]
            for road, path in paths.items()}


def test_every_writer_echoes_the_defaults_alike(monkeypatch, tmp_path):
    cfg = _cfg()
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert echo == expected, road
        # Every writer encodes the header with this serializer. Keep the
        # configuration member's UTF-8 bytes and key order fixed too.
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == \
            json.dumps(expected, allow_nan=False).encode("utf-8"), road
    # At the defaults every default-off key is absent, as in a header
    # written before the field existed, and every other field is echoed.
    assert not DEFAULT_OFF & set(expected)
    # Output export options are not checkpointed forecast settings.
    assert not {"grib2", "grib2_out", "verify_visuals"} & set(expected)
    from woof.config import CHEM_RUN_FIELDS, FIRE_RUN_FIELDS
    assert set(expected) == ({f.name for f in dataclasses.fields(cfg)}
                             - DEFAULT_OFF - {"aercu_opt", "kf_edrates"} - set(CHEM_RUN_FIELDS)
                             - set(FIRE_RUN_FIELDS))


def test_inactive_fire_does_not_change_prior_checkpoint_identity():
    """ifire 0 omits the whole fire block, so pre-fire headers still match."""
    from dataclasses import replace
    from woof.config import FIRE_RUN_FIELDS

    cfg = _cfg()
    prior = dataclasses.asdict(cfg)
    for name in FIRE_RUN_FIELDS:
        prior.pop(name)
    unused = replace(cfg, fire_num_ignitions=2, sr_x=4, sr_y=4)
    assert restart.configuration_echo(unused) == restart.configuration_echo(cfg)
    restart._require_config_match(prior, unused, "fire-off-checkpoint")


@pytest.mark.parametrize("live", [{"ifire": 2, "sr_x": 4, "sr_y": 4}])
def test_active_fire_refuses_a_fire_off_checkpoint_both_ways(live):
    from woof.config import FIRE_RUN_FIELDS

    off = restart.configuration_echo(_cfg())
    assert not set(FIRE_RUN_FIELDS) & set(off)
    on = _cfg(**live)
    with pytest.raises(restart.RestartMismatchError, match="ifire"):
        restart._require_config_match(off, on, "fire-off-to-on")
    on_echo = restart.configuration_echo(on)
    assert set(FIRE_RUN_FIELDS) <= set(on_echo)
    with pytest.raises(restart.RestartMismatchError, match="ifire"):
        restart._require_config_match(on_echo, _cfg(), "fire-on-to-off")


@pytest.mark.parametrize("fork", [{}, dict(simple_dir_fdb=1, enh_vermix=True,
                                         flam_part=0.75, aer_drydep_opt=111)])
def test_every_writer_echoes_active_chemistry_alike(monkeypatch, tmp_path, fork):
    from woof.config import CHEM_RUN_FIELDS

    # The smoke fork's keys (c363fd55ff, fc1e2df360) are absent at their
    # defaults so chem checkpoints written before them keep their digest
    # (tests/test_restart_287_header.py); stated, every writer echoes them.
    fork = restart.CHEM_FORK_RUN_DEFAULTS
    for cfg, fork_echoed in (
            (_cfg(chem_sets="tracer_test"), set()),
            (_cfg(chem_sets="tracer_test", aer_drydep_opt=111,
                  flam_part=0.5), {"aer_drydep_opt", "flam_part"})):
        expected = restart.configuration_echo(cfg)
        assert set(CHEM_RUN_FIELDS) - set(fork) <= expected.keys()
        assert set(fork) & expected.keys() == fork_echoed
        for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
            assert echo == expected, road


def test_inactive_chemistry_does_not_change_prior_checkpoint_identity():
    from dataclasses import replace
    from woof.config import CHEM_RUN_FIELDS

    cfg = _cfg()
    prior = dataclasses.asdict(cfg)
    for name in CHEM_RUN_FIELDS:
        prior.pop(name)
    unused = replace(cfg, chem_adv_opt=2, kemit=17, dust_alpha=3.0,
                     aer_ra_feedback=1)
    assert restart.configuration_echo(unused) == restart.configuration_echo(cfg)
    restart._require_config_match(prior, unused, "chemistry-off-checkpoint")


@pytest.mark.parametrize("chem_sets", ["", "tracer_test"])
def test_every_writer_default_fork_echo_is_admitted(
        monkeypatch, tmp_path, chem_sets):
    cfg = _cfg(chem_sets=chem_sets)
    for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
        restart._require_config_match(echo, cfg, tmp_path / f"{road}.npz")


def test_default_fork_checkpoint_restores_the_actual_resident_words(
        monkeypatch, tmp_path):
    from test_restart import _fill_serialized

    cfg = _cfg()
    state, _ = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(state)
    _fill_serialized(state, seed=20261004)
    expected = {name: getattr(state, name).tobytes()
                for name in restart.serialized_state_attrs(state)
                if getattr(state, name, None) is not None}
    path = restart.write_restart(tmp_path / "default-fork.npz", state, cfg)
    header = restart.read_restart_header(path)
    assert not {"diff_6th_form", "diff_6th_factor2", "upper_wind_limiter_form",
                "mp_zero_out", "mp_zero_out_all", "mp_zero_out_thresh"} & set(header["config"])
    fresh, _ = _shim_driver_state(cfg, monkeypatch)
    _fill_setup(fresh)
    restart.restore_restart(path, fresh, cfg)
    for name, value in expected.items():
        assert getattr(fresh, name).tobytes() == value, name


@pytest.mark.parametrize("stored,live,field", [
    ({}, {"diff_6th_form": "noaa_wrf39"}, "diff_6th_form"),
    ({}, {"diff_6th_factor2": 0.04}, "diff_6th_factor2"),
    ({}, {"upper_wind_limiter_form": "noaa_wrf39"}, "upper_wind_limiter_form"),
    ({}, {"mp_zero_out": 1}, "mp_zero_out"),
    ({"mp_zero_out": 1}, {"mp_zero_out": 1, "mp_zero_out_all": 1}, "mp_zero_out_all"),
    ({"mp_zero_out": 1}, {"mp_zero_out": 1, "mp_zero_out_thresh": 2.0e-8}, "mp_zero_out_thresh"),
])
def test_nondefault_fork_checkpoint_changes_still_refuse(stored, live, field):
    echo = restart.configuration_echo(_cfg(**stored))
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(echo, _cfg(**live), "changed-fork-checkpoint")
    reverse = restart.configuration_echo(_cfg(**live))
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(reverse, _cfg(**stored), "changed-fork-checkpoint")


def test_inactive_zero_out_controls_follow_the_writer_omission_rule():
    cfg = _cfg(mp_zero_out=0, mp_zero_out_all=1, mp_zero_out_thresh=2.0e-8)
    echo = restart.configuration_echo(cfg)
    restart._require_config_match(echo, _cfg(), "inactive-zero-out-checkpoint")


@pytest.mark.parametrize("field,value", [("gsfcgce_hail", 1), ("gsfcgce_2ice", 1)])
def test_active_goddard_switch_changes_refuse_both_resume_directions(field, value):
    """The column-switch scope repair must keep active physics binding."""
    original = _cfg(moist=True, mp_physics=97)
    changed = _cfg(moist=True, mp_physics=97, **{field: value})
    for stored, live in ((original, changed), (changed, original)):
        with pytest.raises(restart.RestartMismatchError, match=field):
            restart._require_config_match(restart.configuration_echo(stored), live,
                                          "changed-goddard-checkpoint")


def test_old_inactive_column_switch_echo_resumes_but_active_one_still_binds():
    cfg = _cfg(moist=True, mp_physics=8)
    old_echo = restart.configuration_echo(cfg)
    old_echo.update(gsfcgce_hail=1, gsfcgce_2ice=1)
    restart._require_config_match(old_echo, cfg, "old-unscoped-column-switches")


@pytest.mark.parametrize("case", ["generic_dry", "non_feature_moist"])
@pytest.mark.parametrize("inactive_nondefaults", [False, True])
def test_chemistry_off_emitted_config_bytes_match_recovery_staging(
        case, inactive_nondefaults):
    """Actual checkpoint configuration JSON is unchanged by the opt-in block."""
    from woof.config import RunConfig

    baseline = json.loads((Path(__file__).parent / "data" /
                           "aq_off_emitted_config_bytes.json").read_text())
    assert baseline["staging_sha"] == "00bbfcf9a91723125b4a1328248e90b66e611256"
    row = baseline["cases"][case]
    # These bytes were pinned under the measured terrain clock, the default
    # until 2.8.8; the local-face default is echoed and is checked in
    # test_the_terrain_clock_default_is_echoed_and_measured_drops_out.
    # ... and under the WRF 4.6.1 solar generation, the default until 2.9.0;
    # the WRF 4.8 default is echoed (tests/test_restart.py
    # test_the_wrf480_solar_default_moves_only_the_solar_binding).
    # ... and before the 2.9.7 hydrometeor handover numbers (HN1), which
    # bind under the moist case's Thompson; off is every earlier header's ring.
    # ... and before 3.0.20 opened the model top by default.
    cfg = RunConfig(**{"top_lid": True,
                       "terrain_clock": "measured",
                       "solar_generation": "wrf_461",
                       "hydrometeor_handover_numbers": False,
                       **row["constructor"]})
    if inactive_nondefaults:
        cfg = dataclasses.replace(cfg, chem_adv_opt=2, kemit=17,
                                  dust_alpha=3.0, aer_ra_feedback=1)
    encoded = json.dumps(restart.configuration_echo(cfg), sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    assert encoded == row["config_json"].encode()
    assert hashlib.sha256(encoded).hexdigest() == row["config_sha256"]
    digest = json.dumps(restart._configuration_digest_values(
        dataclasses.asdict(cfg)), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()
    assert digest == row["digest_json"].encode()


@pytest.mark.parametrize("field", ["tke_mix2_off", "tke_mix6_off"])
def test_sms_filter_default_omission_resumes_and_changes_refuse(field):
    cfg = _cfg(km_opt=5, bl_pbl_physics=0)
    old = restart.configuration_echo(cfg)
    for key in ("tke_adv_opt", "sfs_opt", "m_opt",
                "tke_mix2_off", "tke_mix6_off"):
        assert key not in old
    restart._require_config_match(old, cfg, "pre-sms-controls")
    changed = dataclasses.replace(cfg, **{field: True})
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(old, changed, "changed-sms-filter")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(restart.configuration_echo(changed), cfg,
                                      "removed-sms-filter")


def test_every_writer_echoes_prescribed_source_identity_alike(monkeypatch, tmp_path):
    """Each memory road binds the same manifest and binary member hashes."""
    from test_rrtmg_smoke_manifest import _fixture
    from woof.core.rrtmg_smoke_identity import SMOKE_IDENTITY_KEY

    source = tmp_path / "source"
    source.mkdir()
    path, raw = _fixture(source)
    # Configuration serialization uses the existing NumPy state shim. The
    # source mode admission is covered by test_rrtmg_smoke_source_doors.
    cfg = _cfg(nz=2, rrtmg_smoke_manifest=str(path))
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert json.dumps(echo).encode() == json.dumps(expected).encode(), road
        assert echo[SMOKE_IDENTITY_KEY]["frames"][0]["value"]["sha256"] == \
            raw["frames"][0]["value"]["sha256"]


def test_member_surface_provenance_does_not_change_checkpoint_config_echo_bytes(monkeypatch, tmp_path):
    cfg = _cfg()
    receipt = {"identity": {"member_id": 7, "seed": 907,
               "options": {"kind": "surface-state", "sst_offset_k": 1.0}},
               "receipt": {"realized_fp32_hex": "0000803f0000803f"}}
    expected = json.dumps(restart.configuration_echo(cfg), allow_nan=False).encode("utf-8")
    for road, echo in _echoes(cfg, monkeypatch, tmp_path, surface_receipt=receipt).items():
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == expected, road
        assert not {"ensemble", "perturbation", "seed", "member_id"} & echo.keys()


def _with_handover(cfg, kept):
    """HN1 (2.9.7) is default on and echoed where its scheme reads it
    (Thompson and Morrison), so a moved field selected under Thompson keeps
    it as well."""
    from woof.correct_mode import key_in_scope
    key = "hydrometeor_handover_numbers"
    if getattr(cfg, key) is True and key_in_scope(key, dataclasses.asdict(cfg)):
        return set(kept) | {key}
    return set(kept)


@pytest.mark.parametrize("field", sorted(MOVED))
def test_every_writer_echoes_a_moved_field_alike(monkeypatch, tmp_path, field):
    overrides, kept = MOVED[field]
    cfg = _cfg(**overrides)
    kept = _with_handover(cfg, kept)
    echoes = _echoes(cfg, monkeypatch, tmp_path)
    expected = restart.configuration_echo(cfg)
    for road, echo in echoes.items():
        assert echo == expected, road
        assert json.dumps(echo, allow_nan=False).encode("utf-8") == \
            json.dumps(expected, allow_nan=False).encode("utf-8"), road
    assert DEFAULT_OFF & set(expected) == kept
    for key in kept:
        assert expected[key] == getattr(cfg, key), key


def test_the_digest_drops_what_the_echo_drops():
    """The configuration digest reads the echo's drops, so a default-off
    field absent from one is absent from the other."""
    for overrides, kept in [({}, set())] + list(MOVED.values()):
        cfg = _cfg(**overrides)
        digest = restart._configuration_digest_values(dataclasses.asdict(cfg))
        assert DEFAULT_OFF & set(digest) == _with_handover(cfg, kept), overrides


@pytest.mark.parametrize("field", (
    "bl_mynn_version", "bl_mynn_gsd41_unsquared_qtke",
    "bl_mynn_cloud_tendency_form", "swint_opt", "aer_opt", "alb_sol",
))
def test_inherited_default_off_fields_bind_both_restart_directions(field):
    """An old header may omit the default, never an active selector."""
    default = _cfg()
    legacy = restart.configuration_echo(default)
    assert field not in legacy
    restart._require_config_match(legacy, default, "legacy-default.npz")
    overrides, _kept = MOVED[field]
    changed = _cfg(**overrides)
    active = restart.configuration_echo(changed)
    assert active[field] == getattr(changed, field)
    restart._require_config_match(active, changed, "active-selector.npz")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(legacy, changed, "legacy-default.npz")
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(active, default, "active-selector.npz")


def test_current_echo_resumes_with_omitted_fork_dycore_defaults():
    cfg = _cfg()
    echo = restart.configuration_echo(cfg)
    assert not {"diff_6th_form", "diff_6th_factor2", "upper_wind_limiter_form",
                "mp_zero_out", "mp_zero_out_thresh", "mp_zero_out_all"} & set(echo)
    restart._require_config_match(echo, cfg, "current.npz")


def test_unread_zero_out_knobs_do_not_refuse_continuation():
    stored = _cfg(mp_zero_out=0, mp_zero_out_thresh=2.0e-5, mp_zero_out_all=1)
    live = _cfg(mp_zero_out=0, mp_zero_out_thresh=1.0e-8, mp_zero_out_all=0)
    restart._require_config_match(dataclasses.asdict(stored), live, "off.npz")
    restart._require_config_match(restart.configuration_echo(stored), live, "off-echo.npz")


@pytest.mark.parametrize("name,value", [("mp_zero_out_thresh", 2.0e-5), ("mp_zero_out_all", 1)])
def test_active_zero_out_knobs_still_bind_continuation(name, value):
    stored = _cfg(mp_zero_out=1)
    live = _cfg(mp_zero_out=1, **{name: value})
    with pytest.raises(restart.RestartMismatchError, match=name):
        restart._require_config_match(restart.configuration_echo(stored), live, "on.npz")


@pytest.mark.parametrize("name", ["mp_zero_out_thresh", "mp_zero_out_all"])
def test_active_zero_out_cannot_restore_an_unrecorded_read_knob(name):
    cfg = _cfg(mp_zero_out=1)
    stored = restart.configuration_echo(cfg)
    stored.pop(name)
    with pytest.raises(restart.RestartMismatchError, match=name):
        restart._require_config_match(stored, cfg, "incomplete-on.npz")


@pytest.mark.parametrize("field", ["diff_6th_form", "mp_zero_out", "upper_wind_limiter_form"])
def test_omitted_dycore_default_still_refuses_an_active_selector(field):
    overrides, _kept = MOVED[field]
    with pytest.raises(restart.RestartMismatchError, match=field):
        restart._require_config_match(restart.configuration_echo(_cfg()), _cfg(**overrides), "default.npz")


@pytest.mark.parametrize("overrides", [{}, {"moist": True, "mp_physics": 6}])
@pytest.mark.parametrize("theme", ["paper", "woof-light", "woof-dark", "inherited"])
def test_renderer_environment_preserves_checkpoint_config_bytes(
        monkeypatch, tmp_path, overrides, theme):
    """Renderer settings must not enter any memory road's checkpoint echo."""
    cfg = _cfg(**overrides)
    before_root, after_root = tmp_path / "before", tmp_path / "after"
    before_root.mkdir()
    after_root.mkdir()
    before = _echoes(cfg, monkeypatch, before_root)
    if theme == "inherited":
        theme_file = tmp_path / "site-theme.json"
        theme_file.write_text(json.dumps({"extends": "woof-dark", "name": "site"}),
                              encoding="utf-8")
        theme = str(theme_file)
    for key, value in {
            "RUSTWX_THEME": theme, "RUSTWX_RADAR_COLORS": "nws",
            "RUSTWX_WIND_STREAMLINES": "1"}.items():
        monkeypatch.setenv(key, value)
    after = _echoes(cfg, monkeypatch, after_root)

    def payload(echo):
        return json.dumps(echo, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")

    expected = payload(restart.configuration_echo(cfg))
    assert {payload(echo) for echo in before.values()} == {expected}
    assert {payload(echo) for echo in after.values()} == {expected}


@pytest.mark.parametrize("overrides", [{}, {
    "diff_6th_form": "noaa_wrf39", "diff_6th_factor2": 0.04,
    "upper_wind_limiter_form": "noaa_wrf39", "mp_zero_out": 2,
    "mp_zero_out_all": 1, "mp_zero_out_thresh": 1.0e-8,
}])
def test_every_writer_echo_resumes_its_unchanged_dycore(
        monkeypatch, tmp_path, overrides):
    """A written echo must accept the configuration that produced it."""
    cfg = _cfg(**overrides)
    for road, echo in _echoes(cfg, monkeypatch, tmp_path).items():
        restart._require_config_match(echo, cfg, road)


@pytest.mark.parametrize("key,value", [
    ("diff_6th_form", "noaa_wrf39"),
    ("diff_6th_factor2", 0.04),
    ("upper_wind_limiter_form", "noaa_wrf39"),
    ("mp_zero_out", 2),
])
def test_omitted_dycore_default_refuses_an_enabled_or_changed_value(key, value):
    cfg = _cfg()
    echo = restart.configuration_echo(cfg)
    assert key not in echo
    restart._require_config_match(echo, cfg, "checkpoint")
    with pytest.raises(ValueError, match=key):
        restart._require_config_match(
            echo, dataclasses.replace(cfg, **{key: value}), "checkpoint")


def test_omitted_staged_dycore_defaults_restore_the_same_configuration(tmp_path):
    cfg = _cfg()
    restart._require_config_match(restart.configuration_echo(cfg), cfg, tmp_path / "state.npz")


@pytest.mark.parametrize("key,value", (
    ("diff_6th_form", "noaa_wrf39"), ("diff_6th_factor2", 0.04),
    ("mp_zero_out", 2), ("mp_zero_out_thresh", 1.0e-12),
    ("mp_zero_out_all", 1), ("upper_wind_limiter_form", "noaa_wrf39"),
))
def test_missing_staged_dycore_selector_refuses_a_changed_value(tmp_path, key, value):
    cfg = _cfg()
    header = restart.configuration_echo(cfg)
    overrides = {key: value}
    if key in ("mp_zero_out_thresh", "mp_zero_out_all"):
        overrides["mp_zero_out"] = 2
    changed = dataclasses.replace(cfg, **overrides)
    with pytest.raises(restart.RestartMismatchError, match=key):
        restart._require_config_match(header, changed, tmp_path / "state.npz")


def test_unread_zero_out_parameters_do_not_block_an_off_restart(tmp_path):
    cfg = _cfg(mp_zero_out=0, mp_zero_out_thresh=1.0e-12, mp_zero_out_all=1)
    restart._require_config_match(restart.configuration_echo(cfg), cfg, tmp_path / "state.npz")


@pytest.mark.parametrize("option,default", [("grib2", False), ("verify_visuals", True)])
def test_output_choices_preserve_every_actual_writer_echo(monkeypatch, tmp_path, option, default):
    """Output options stay outside the configuration in all three headers."""
    from woof.runplan import PLAN_SCHEMA, build_plan, resolve_plan
    from test_case_data import make_case_toml

    config = make_case_toml(tmp_path)
    document = {"schema": PLAN_SCHEMA, "name": "writer-output-choice", "route": "experiment",
                "config": {"path": str(config)}, "output_root": str(tmp_path / "run")}
    ordinary = build_plan(document, source="writer-output-choice", base_dir=tmp_path, sha256="0" * 64)
    assert ordinary.run_options[option] is default
    echoes = []
    for selected in (False, True):
        plan = build_plan({**document, "run_options": {option: selected}},
                          source="writer-output-choice", base_dir=tmp_path, sha256="0" * 64)
        assert plan.run_options[option] is selected
        _, experiment, _ = resolve_plan(plan, require_inputs=False)
        folder = tmp_path / str(selected)
        folder.mkdir()
        echoes.append(_echoes(experiment.domains[0].run, monkeypatch, folder))
    before, after = echoes
    for road in ("resident", "streamed", "store"):
        assert json.dumps(before[road], allow_nan=False).encode("utf-8") == \
            json.dumps(after[road], allow_nan=False).encode("utf-8"), road
        assert option not in before[road] and option not in after[road]


def test_the_terrain_clock_default_is_echoed_and_measured_drops_out():
    """From 2.8.8 the default terrain clock is "local_face", and it binds:
    a header without the key ran "measured" (every earlier header), so the
    echo keeps dropping "measured" and an earlier checkpoint resumes only
    under "measured".  Breakage the binding prevents: a head-bound tree
    re-derives its clock as each boundary interval arrives, so a resume
    under the other clock can take a different step later in the run."""
    from dataclasses import replace
    from woof.config import TERRAIN_CLOCK_RESTART_BREAK_NOTICE

    default = _cfg()
    assert default.terrain_clock == "local_face"
    echo = restart.configuration_echo(default)
    assert echo["terrain_clock"] == "local_face"
    measured = replace(default, terrain_clock="measured")
    legacy = restart.configuration_echo(measured)
    assert "terrain_clock" not in legacy
    pinned = restart.configuration_echo(replace(default, terrain_clock="pinned"))
    assert pinned["terrain_clock"] == "pinned"
    digest = restart._configuration_digest_values(dataclasses.asdict(measured))
    assert "terrain_clock" not in digest
    assert restart._configuration_digest_values(
        dataclasses.asdict(default))["terrain_clock"] == "local_face"
    # An earlier header resumes under "measured" and under nothing else;
    # the refusal under the new default says why and what to write.
    restart._require_config_match(legacy, measured, "earlier.npz")
    with pytest.raises(restart.RestartMismatchError,
                       match="terrain_clock") as caught:
        restart._require_config_match(legacy, default, "earlier.npz")
    assert TERRAIN_CLOCK_RESTART_BREAK_NOTICE in str(caught.value)
    with pytest.raises(restart.RestartMismatchError,
                       match="terrain_clock") as caught:
        restart._require_config_match(echo, measured, "new.npz")
    assert TERRAIN_CLOCK_RESTART_BREAK_NOTICE not in str(caught.value)
    restart._require_config_match(echo, default, "new.npz")
