"""swint_opt and aer_opt on the RunConfig: the implemented values, the
refusals by name, and the route namelist that carries them.

CPU only.  The numerics are graded in tests/test_swint_interpolation.py and
tests/test_rrtmg_aerosol_optics.py; this file holds the doors.
"""
from __future__ import annotations

import dataclasses

import pytest

from woof.config import RunConfig, validate_radiation_driver_options


def _cfg(**overrides):
    values = dict(nx=6, ny=4, nz=5, dx=3000.0, dy=3000.0, ztop=20000.0,
                  dt=20.0, run_seconds=0.0)
    values.update(overrides)
    return RunConfig(**values)


_HRRR = dict(mp_physics=28, ra_physics=4, ra_rrtmg_variant="rrtmg_legacy")


def test_defaults_are_wrf_defaults_and_pass():
    cfg = _cfg()
    assert cfg.swint_opt == 0 and cfg.aer_opt == 0
    validate_radiation_driver_options(cfg)


def test_the_operational_hrrr_values_pass_on_legacy_rrtmg_with_mp28():
    validate_radiation_driver_options(_cfg(swint_opt=1, aer_opt=3, **_HRRR))


@pytest.mark.parametrize(("overrides", "match"), [
    # swint_opt = 2 (FARMS) runs since its port; 3 is no WRF value.
    (dict(swint_opt=3), "swint_opt=3"),
    (dict(swint_opt=True), "swint_opt=True"),
    (dict(aer_opt=4), "aer_opt=4"),

    # aer_opt = 3 without the Thompson aerosol numbers
    (dict(aer_opt=3, mp_physics=8, ra_physics=4,
          ra_rrtmg_variant="rrtmg_legacy"), "mp_physics=28"),
    # aer_opt = 3 on the RTE+RRTMGP mapping, which takes no aerosol optics
    (dict(aer_opt=3, mp_physics=28, ra_physics=4,
          ra_rrtmg_variant="rte-rrtmgp"), "legacy RRTMG"),
    # swint_opt = 1 without a shortwave, and on a shortwave that hands the
    # fit no direct beam
    (dict(swint_opt=1, ra_lw_physics=4, ra_sw_physics=0,
          ra_rrtmg_variant="rrtmg_legacy"), "needs a shortwave"),
    (dict(swint_opt=1, ra_physics=1), "Ruiz-Arias"),
])
def test_refusals_name_the_breakage(overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_radiation_driver_options(_cfg(**overrides))


def test_the_aerosol_climatology_runs_on_a_nest_in_fast_numerics(monkeypatch):
    """aer_opt = 1 with a nest was refused whatever the numerics.  In fast
    numerics a nest evaluates the six-type climatology on its own columns;
    strict numerics, which holds to WRF's forcing of the outer grid's aerod
    into the nest, still refuses and says how to run it."""
    import woof.numerics as numerics
    cfg = _cfg(aer_opt=1, nested=True, **_HRRR)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    validate_radiation_driver_options(cfg)
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    with pytest.raises(ValueError, match="strict numerics.*fast numerics"):
        validate_radiation_driver_options(cfg)


def test_the_route_namelist_carries_the_moved_values_and_omits_defaults():
    """The HRRR route runs from the namelist it writes, so swint_opt = 1 and
    aer_opt = 3 must be in it; at 0 the emission keeps its bytes."""
    from types import SimpleNamespace

    from woof import hrrr_route_inputs as route

    def physics_tail(runs):
        lines = []
        for key in ("swint_opt", "aer_opt", "alb_sol", "isftcflx"):
            values = {int(getattr(r, key, 0) or 0) for r in runs}
            (value,) = values
            if value:
                lines.append(f" {key:<36s}= {value},")
        return lines

    on = [SimpleNamespace(swint_opt=1, aer_opt=3)] * 2
    off = [SimpleNamespace(swint_opt=0, aer_opt=0)] * 2
    assert physics_tail(on) == [
        " swint_opt                           = 1,",
        " aer_opt                             = 3,"]
    assert physics_tail(off) == []
    # the route module carries exactly that block
    import inspect
    source = inspect.getsource(route.render_namelist_input)
    assert 'for key in ("swint_opt", "aer_opt", "alb_sol", "isftcflx"):' in source
    assert 'lines.append(f" {key:<36s}= {value},")' in source


def test_the_checkpoint_echo_drops_both_at_their_default():
    from woof.io import restart
    echo = restart.configuration_echo(_cfg())
    assert "swint_opt" not in echo and "aer_opt" not in echo
    assert "smoke_off_reason" not in echo
    echo = restart.configuration_echo(_cfg(swint_opt=1, aer_opt=3, **_HRRR))
    assert echo["swint_opt"] == 1 and echo["aer_opt"] == 3
    from woof.config import CHEM_RUN_FIELDS, FIRE_RUN_FIELDS
    names = [field.name for field in dataclasses.fields(RunConfig)]
    # Appended last after the campaign, keyword-only: sea ice's real.exe
    # threshold (4c82704f8f) and the HRRR v4 output controls
    # (development branch: e55b68accb, bd4a1c2090, f80ac46aeb).
    later = ["seaice_threshold", "prec_acc_dt", "prec_acc_dt1",
             "gsd_diagnostics", "reset_interval1", "history_interval2_s",
             "history_interval_change_s", "smoke_off_reason",
             # 2.9.7, keyword-only: the HRRR v4 climate statistics
             # (development branch) and tc/nest's fixed-frame archive.
             "output_diagnostics", "diag_int", "wind_int",
             "nest_accumulation_archive",
             # 2.9.10, keyword-only: WRF's ghg_input (fix/wrf461-2dom-exact,
             # placed last by d1e35bf2da).
             "ghg_input", "umove", "vmove",
             # 2.9.11, keyword-only: the Fitch wind-farm controls
             # (labs/windfarm 73cb37dd11), folded after ds-umove's frame.
             "wind_farm_scheme", "wind_farms", "wind_farm_table",
             "windfarm_tke_factor", "wind_farm_max_dx_m",
             # fix/hailcast, keyword-only: the HAILCAST generation.
             "hailcast_version"]
    # Since 3.0 the port lanes append their own keyword-only fields after
    # and among this block (observation nudging, DFI, AFWA, time series,
    # wind-farm details, ...).  What the block protects is unchanged: every
    # field from seaice_threshold on is keyword-only, so positional
    # construction keeps its order, and the fields listed keep theirs.
    tail = names[names.index(later[0]):]
    keyword_only = {f.name: f.kw_only for f in dataclasses.fields(RunConfig)}
    assert all(keyword_only[name] for name in tail)
    assert [name for name in tail if name in later] == later
    for field in dataclasses.fields(RunConfig):
        if field.name in ("umove", "vmove"):
            assert field.kw_only and field.default == 0.0
    names = names[:names.index(later[0])]
    # The 2.9.4 capabilities campaign's keyword-only keys follow the fire
    # block: development branch, cap-hail, cap-seaice, cap-eclipse and
    # cap-lake, in merge order.
    # The keyword-only ocean-wave pair rides beside ocean_config
    # (6cd9d58b72, waves: run options and device exchange).
    campaign = ["ocean_config", "waves", "waves_options", "hailcast_opt", "haildt",
                "seaice_prognostic", "seaice_initial_thickness",
                "seaice_new_ice_thickness", "seaice_ocean_heat_flux",
                "ra_sw_eclipse", "lake_state_source", "lake_state_path",
                "lake_state_accept_licence"]
    assert names[-len(campaign):] == campaign
    names = names[:-len(campaign)]
    # The keyword-only fire block follows the chem block.  3.0 port lanes put
    # their own keyword-only fields beside it (the TC surface, fog settling,
    # the KF trigger); keyword-only, they move no positional argument.
    interlopers = [name for name in names[names.index(CHEM_RUN_FIELDS[-1]) + 1:]
                   if name not in FIRE_RUN_FIELDS]
    assert all(keyword_only[name] for name in interlopers), interlopers
    names = [name for name in names if name not in interlopers]
    names = names[:-len(FIRE_RUN_FIELDS)]
    assert names[-len(CHEM_RUN_FIELDS):] == list(CHEM_RUN_FIELDS)
    names = names[:-len(CHEM_RUN_FIELDS)]
    start = names.index("swint_opt")
    assert names[start - 1:] == [
        "bl_mynn_cloud_tendency_form", "swint_opt", "aer_opt", "alb_sol",
        "thompson_version", "thompson_fork_snow_fall",
        "rrtmg_cloud_optics_form", "rrtmg_smoke_manifest",
        "surface_energy_diag", "cycling", "rrtmg_aer3_type_source",
        "bl_mynn_mixaerosols", "bl_mynn_mixnumcon", "tempo_ml_for_bl_nc",
        "tempo_surface_emission_before",
        # 3.0.0 (upstream L1): the TEMPO generation and its hail switch,
        # keyword-only beside TEMPO's other selectors.
        "tempo_version", "tempo_hailhyperaware", "tempo_rain_snow_limiter",
        "satmedmf_precision", "satmedmf_options", "gfs_sas_precision", "oz_phys_2015", "h2o_phys",
        "gfs_photochem_precision", "tempo_precision", "tempo_inner_seconds",
        "tempo_sedi_semi", "tempo_decfl", "tempo_profile", "physics_order",
        "thompson_table_dir",
        # 2.9.0 (golden/wrf-fixes): scalar advection selector, urban
        # canopy controls and the four WRF 4.7/4.8 fix selectors.
        "scalar_adv_opt", "urban_ucm_generation", "urban_treeoption",
        "urban_ttscheme", "urban_fvg", "urban_table_dir",
        "solar_generation", "ysu_version", "noahmp_snow_age",
        "urban_water_balance",
        # golden/ports-rad: aer_opt = 2 controls and the lightning package.
        "aer_type", "aer_aod550_opt", "aer_angexp_opt",
        "aer_ssa_opt", "aer_asy_opt", "aer_aod550_val", "aer_angexp_val",
        "aer_ssa_val", "aer_asy_val", "aer_auxinput15", "aer_auxinput15_interval",
        "lightning_option", "lightning_dt", "lightning_start_seconds",
        "flashrate_factor", "iccg_method", "iccg_prescribed_num",
        "iccg_prescribed_den", "cellcount_method", "cldtop_adjustment",
        "do_radar_ref",
        # 2.9.0 correct mode (woof/correct_mode.py): the WB5 and WB4 keys.
        "wsm6_conservative_surface", "ntiedtke_dry_mass_coupling",
        "wdm6_conservative_surface", "thompson_cloud_surface_booking",
        "wsm3_conservative_surface", "wsm5_conservative_surface",
        "wsm7_conservative_surface",
        # 2.9.7: HN1, the keyword-only hydrometeor handover numbers key.
        "hydrometeor_handover_numbers",
        # SN1 (fix/noahmp-small-defects): the Noah-MP snowmelt-reset key.
        "noahmp_melt_reset_esat",
        # 3.0.3: ML1, the MYNN BouLac downward length sign key.
        "mynn_boulac_down_sign",
        # 3.0.3: ML1's second key, the BouLac and k-epsilon PBL length sign.
        "pbl_boulac_down_sign",
        # 3.0.16: MY2, the MYNN column water key.
        "mynn_column_mass",
        # 3.0.18: MY3, the MYNN repair fill-heat key.
        "mynn_fill_heat_once",
        # 3.0.20: WB4's second key.
        "cumulus_dry_mass_coupling",
        "cumulus_rain_ends_with_hold",
        # 3.0.20: GF1, the Grell-Freitas column key.
        "gf_closed_column",
        # 3.0.20: TK1, the original Tiedtke's closed budget.
        "tiedtke_closed_budget",
        "kf_closed_heat",
        # 3.0.20: the Arakawa-Schubert schemes and the shallow ones.
        "sas_closed_budget", "nscv_closed_budget", "shallow_dry_mass_coupling", "uwshcu_surface_rain",
        # 2.9.1: WRF's ocean mixed layer, appended after the correct-mode keys.
        "sf_ocean_physics",
        # development branch: the keyword-only 3-D PWP controls.
        "ocean_levels", "ocean_analysis", "ocean_analysis_source",
        "ocean_mld_climatology", "omdt", "ocean_z", "ocean_t", "ocean_s",
        "oml_hml0", "oml_gamma", "oml_relaxation_time",
        # golden/ports-cu: Grell 3D and New SAS controls.
        "cugd_avedx", "maxiens", "maxens", "maxens2", "maxens3",
        "ensdim", "cu_diag", "convtrans_avglen_m",
        "nsas_dx_factor", "sas_pgcon",
        # fix(cu94) 5bcae8d34e: the CU_SAS shallow switch; 82024a1f6c8: the
        # Thompson table-cache controls (MP38 native arithmetic).
        "shalconv", "force_read_thompson", "write_thompson_tables",
        "write_thompson_mp38table"]
    assert _cfg().cycling is False
    assert "cycling" not in restart.configuration_echo(_cfg())
    for name, default in {"thompson_version": "wrf_461",
            "thompson_fork_snow_fall": "blend", "rrtmg_cloud_optics_form": "wrf_461",
            "rrtmg_smoke_manifest": "", "rrtmg_aer3_type_source": "rural"}.items():
        assert RunConfig.__dataclass_fields__[name].default == default
    # The land/water aerosol type binds only when moved off rural.
    assert "rrtmg_aer3_type_source" not in restart.configuration_echo(
        _cfg(aer_opt=3, **_HRRR))
    echo = restart.configuration_echo(
        _cfg(aer_opt=3, rrtmg_aer3_type_source="landmask", **_HRRR))
    assert echo["rrtmg_aer3_type_source"] == "landmask"


@pytest.mark.parametrize("kind", ["relocation", "follow", "spawn"])
def test_a_nest_rebuilt_mid_run_admits_shortwave_interpolation(kind):
    """The refusal is retired: a rebuilt driver calls radiation on its first
    step (force_radiation_next_step), so swint_opt = 1 loads on a moving or
    spawned nest exactly as on a still one."""
    from types import SimpleNamespace

    from woof.experiment import _refuse_rebuilt_nest_shortwave_interpolation

    run = SimpleNamespace(swint_opt=1)
    tree = [SimpleNamespace(grid_id=1, run=run, follow=None, spawn=None),
            SimpleNamespace(grid_id=2, run=run,
                            follow=object() if kind == "follow" else None,
                            spawn=object() if kind == "spawn" else None)]
    moving = SimpleNamespace(enabled=True, grid_id=2, moves=(), follow=object())
    _refuse_rebuilt_nest_shortwave_interpolation(
        tree, moving if kind == "relocation" else None, "t.toml")


def test_a_rebuilt_driver_calls_radiation_on_its_first_step():
    """The cause fix behind the retired refusal, read at its two ends: the
    rebuild sets the flag and the physics step consumes it once."""
    import inspect

    from woof import runtime
    from woof.core import physics

    rebuild = inspect.getsource(runtime.rebuild_child_driver_from_land_state)
    assert "driver.force_radiation_next_step = True" in rebuild
    step = inspect.getsource(physics)
    assert 'if getattr(self, "force_radiation_next_step", False):' in step
    assert "self.force_radiation_next_step = False" in step


def test_the_fork_cloud_wrapper_is_explicit_and_legacy_only():
    cfg = _cfg(rrtmg_cloud_optics_form="noaa_wrf39", **_HRRR)
    validate_radiation_driver_options(cfg)
    from woof.io import restart
    assert "rrtmg_cloud_optics_form" not in restart.configuration_echo(_cfg())
    assert restart.configuration_echo(cfg)["rrtmg_cloud_optics_form"] == "noaa_wrf39"
    for overrides in (
            dict(rrtmg_cloud_optics_form="unknown"),
            dict(rrtmg_cloud_optics_form="noaa_wrf39"),
            dict(rrtmg_cloud_optics_form="noaa_wrf39", ra_physics=4,
                 ra_rrtmg_variant="rte-rrtmgp")):
        with pytest.raises(ValueError, match="rrtmg_cloud_optics_form"):
            validate_radiation_driver_options(_cfg(**overrides))


def test_six_type_aerosol_legacy_admission_is_independent_of_microphysics():
    for mp in (1, 6, 8, 10):
        validate_radiation_driver_options(_cfg(aer_opt=1, mp_physics=mp,
            ra_physics=4, ra_rrtmg_variant="rrtmg_legacy"))
