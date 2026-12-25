"""A scheme the run's MPAS physics suite does not have is refused by name at the door, with the suite that runs it.

THE BREAKAGE THIS PREVENTS (16 Dec 2026): a region with ``--physics=config_microp_scheme=mp_p3`` and no suite takes the
regional default suite, whose MPAS physics has no P3.  It downloaded its analysis, built its mesh, start and boundaries,
and stopped at the forecast with "illegal MPAS v8.4.2 config_microp_scheme='mp_p3'"; the advice on an older woof, "run
with --convection off", led straight there.
"""
import pytest

from woof.hex import convective_ice
from woof.hex.scheme_routes import carrier, door_flags, refusal

P3 = "--physics=config_microp_scheme=mp_p3"


@pytest.mark.parametrize("flags", [
    ["--physics-suite=convection_permitting", "--physics-profile=hrrr-like-aerosol", P3, "--convection=off"],
    ["--physics-suite", "hrrrv5", "--physics", "config_microp_scheme='mp_p3'"],
    ["--forecast-arg=--physics-suite=convection_permitting", f"--forecast-arg={P3}"],
])
def test_p3_over_an_mpas_suite_names_the_suite_that_runs_it(flags):
    text = refusal(flags)
    assert text.startswith("mp_p3 is not a microphysics scheme of the ") and "\n" not in text
    assert "--physics-suite arwen_mpas_column" in text and "mp_thompson" in text


@pytest.mark.parametrize("flags", [
    [], [P3],                                                       # no suite named: the door's own suite runs P3
    ["--physics-suite=arwen_mpas_column", P3],
    ["--physics-suite=convection_permitting", "--physics=config_microp_scheme=mp_wsm6"],
    ["--physics-suite=convection_permitting", "--physics=config_microp_scheme=suite"],
    ["--physics-suite=hrrrv5", "--physics=config_microp_scheme=mp_nssl2m"],
    ["--physics-suite=no_such_suite", P3],                          # the forecast door refuses that name itself
    ["--physics-suite=convection_permitting", "--physics=config_oml1d=true"],
])
def test_what_the_door_runs_is_admitted(flags):
    assert refusal(flags) is None


def test_every_scheme_the_mpas_tables_carry_is_admitted():
    """The refusal reads the tables the forecast door resolves with: it never refuses a scheme a suite has."""
    from woof.hex.mpasphys.forecast_v842 import suite_route_providers

    for _, row in suite_route_providers():
        pins = [f"--physics-pin-set={row['pin_set']}"] if row.get("pin_set") else []
        for suite in row["suite_routes"]:
            for slot in row["slots"].values():
                if slot.get("selector") and slot["selector"].endswith("_scheme"):
                    for scheme in slot["schemes"]:
                        flags = [f"--physics-suite={suite}", *pins, f"--physics={slot['selector']}={scheme}"]
                        assert refusal(flags) is None, flags


def _region(tmp_path, *flags, stage="plan", source="hrrr"):
    return ["regional", "--point", "39.5,-98", "--fine-dx-m", "3000", "--radius-km", "150", "--source", source,
            "--cycle", "2026-12-09T00", "--hours", "1", "--work-dir", str(tmp_path / "region"), "--stage", stage, *flags]


@pytest.mark.parametrize("scheme, suite, companions", [
    (scheme, "arwen_mpas_column", ["config_pbl_scheme=bl_mynn", "config_sfclayer_scheme=sf_mynn",
                                   "config_lsm_scheme=sf_noah", "config_radt_cld_scheme=cld_fraction_mynn"])
    for scheme in ("mp_tempo", "mp_nssl2m", "mp_p3")])
def test_a_plain_region_runs_the_cloud_schemes_mpas_does_not_have(monkeypatch, tmp_path, capsys, scheme, suite, companions):
    """0.7.13 refused all three on the default suite; each runs with that suite's other schemes, and a line says so."""
    from woof.hex import regional_door
    from woof.hex.cli import build_parser

    monkeypatch.setattr(convective_ice, "engine_numbers_fed_ice", lambda: True)
    regional_door._SAID.clear()
    args = build_parser().parse_args(_region(tmp_path, f"--forecast-arg=--physics=config_microp_scheme={scheme}"))
    flags = regional_door.plan(args)["forecast_args"]
    assert flags[0] == f"--physics-suite={suite}"
    assert [item.removeprefix("--physics=") for item in flags[1:1 + len(companions)]] == companions
    assert refusal(flags) is None and f"config_microp_scheme={scheme}" in " ".join(flags)
    assert f"--physics-suite {suite}" in capsys.readouterr().err


def test_a_named_suite_is_told_the_words_that_run_the_scheme():
    text = refusal(["--physics-suite=convection_permitting", "--physics=config_microp_scheme=mp_tempo"])
    assert "--physics-suite arwen_mpas_column --physics config_pbl_scheme=bl_mynn" in text
    assert "--physics-suite hrrrv5." in text
    assert carrier("convection_permitting", ["config_microp_scheme=mp_wsm6"]) is None
    assert carrier("hrrrv5", ["config_microp_scheme=mp_p3"]) is None
    # A land or boundary-layer scheme of the ArWen physics alone is not mixed into the default suite's set.
    assert carrier("convection_permitting", ["config_pbl_scheme=bl_satmedmf"]) is None
    # Another boundary layer takes MYNN's surface layer and cloud with it; a land scheme stands alone.
    assert carrier("convection_permitting", ["config_microp_scheme=mp_p3", "config_pbl_scheme=bl_ysu"])[
        "physics"] == ["config_lsm_scheme=sf_noah"]


def test_the_forecast_door_says_the_same_sentence():
    from types import SimpleNamespace

    arguments = SimpleNamespace(physics_suite="convection_permitting", physics=["config_microp_scheme=mp_p3"])
    assert refusal(door_flags(arguments)) == refusal(["--physics-suite=convection_permitting", P3])
    assert refusal(door_flags(SimpleNamespace(physics_suite=None, physics=None))) is None


def test_the_advice_for_p3_without_convection_is_one_the_region_runs():
    """P3 without convection on a region, as the refusal's own advice words it, passes both checks."""
    flags = ["--physics-suite=arwen_mpas_column", P3, "--convection=off"]
    assert refusal(flags) is None
    assert convective_ice.refusal(*convective_ice.forecast_args_selection(flags)) is None


RRTMGP = "--physics=config_radt_lw_scheme=rrtmgp_lw"
MYNN_NOAH = ["config_pbl_scheme=bl_mynn", "config_sfclayer_scheme=sf_mynn", "config_lsm_scheme=sf_noah",
             "config_radt_cld_scheme=cld_fraction_mynn"]


@pytest.mark.parametrize("spacing, microphysics", [(3000.0, "mp_thompson_aerosols"), (15000.0, "mp_thompson")])
def test_the_fast_radiation_keeps_the_default_set(spacing, microphysics):
    """0.7.13 ran RTE+RRTMGP asked for on a plain run with WSM6, YSU and Noah-MP, WOOF-ArWen's own set; it runs with the
    default set's microphysics, boundary layer and land."""
    from woof.hex import physics_default

    flags = physics_default.ensure([RRTMGP], spacing)
    assert flags[0] == "--physics-suite=arwen_mpas_column"
    assert [item.removeprefix("--physics=") for item in flags[1:6]] == [f"config_microp_scheme={microphysics}", *MYNN_NOAH]
    line = physics_default.describe([RRTMGP], spacing)
    assert f"microphysics {microphysics}," in line and "boundary layer bl_mynn," in line and "land sf_noah," in line
    assert "longwave rrtmgp_lw, shortwave rrtmgp_sw" in line


def test_a_start_without_the_aerosol_fields_carries_plain_thompson():
    from woof.hex.physics_default import carried_flags

    flags = carried_flags([RRTMGP], 3000.0, missing_species=["nifa", "nwfa"])
    assert "--physics=config_microp_scheme=mp_thompson" in flags


def test_a_plain_region_runs_the_fast_radiation_with_the_default_set(monkeypatch, tmp_path, capsys):
    from woof.hex import regional_door
    from woof.hex.cli import build_parser

    regional_door._SAID.clear()
    args = build_parser().parse_args(_region(tmp_path, f"--forecast-arg={RRTMGP}"))
    flags = regional_door.plan(args)["forecast_args"]
    assert flags[0] == "--physics-suite=arwen_mpas_column"
    assert [item.removeprefix("--physics=") for item in flags[1:6]] == ["config_microp_scheme=mp_thompson_aerosols",
                                                                         *MYNN_NOAH]
    assert refusal(flags) is None and "config_radt_lw_scheme=rrtmgp_lw" in " ".join(flags)
    assert "--physics-suite arwen_mpas_column" in capsys.readouterr().err


def test_hrrrv5_is_told_the_suite_that_runs_its_schemes_with_the_fast_radiation():
    text = refusal(["--physics-suite=hrrrv5", RRTMGP])
    assert text.startswith("rrtmgp_lw is not a longwave radiation scheme of the hrrrv5 suite")
    assert text.endswith("--physics-suite rrfs_v2_tempo_candidate.")
