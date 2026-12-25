"""``--noaa-settings`` (woof.hex.noaa_settings): a hrrrv5 run with NOAA's choices, and the page that lists them.

THE BREAKAGE THIS PREVENTS (0.7.13): the parts in which a plain hrrrv5 run differs from NOAA's RRFS v2 stood on five
pages, each behind its own setting, and nothing set them together."""
from pathlib import Path

import pytest

from woof.hex import cli, noaa_settings

TREE = Path(__file__).resolve().parents[1]
PAGE = TREE / "docs" / "hrrrv5-and-noaa.md"


def test_a_region_takes_every_choice_of_noaas():
    env = {}
    argv = noaa_settings.apply("regional", ["regional", "--at", "41.6,-93.6", "--noaa-settings"], env)
    assert argv[-3:] == ["--physics-suite=hrrrv5", "--physics-mode=exact", "--boundary-recipe=noaa"]
    assert env == {"WOOF_HEX_RUC_SNOW": "ruclsm", "WOOF_HEX_RUC_TRANSPIRATION": "ruclsm", "WOOF_HEX_RUC_WATER": "ruclsm",
                   "WOOF_HEX_RUC_GROUND_COVER": "0", "WOOF_HEX_RUC_GROUND_STEP": "ruclsm",
                   "WOOF_HEX_RUC_SOIL_STEP": "1d6e370e", "WOOF_HEX_SNOW_DEPTH": "mpas",
                   "WOOF_HEX_SOURCE_CLOUD": "off", "WOOF_HEX_START_NUMBERS": "zero",
                   "WOOF_HEX_START_REPAIRS": "none", "WOOF_HEX_SEA_ICE_SHARE": "off",
                   "WOOF_HEX_RIDGE_TEMPERATURE": "fixed"}


def test_the_words_reach_the_forecast_of_a_region():
    """The command's own parser reads the line: the suite and the mode go to the forecast, the recipe to the start."""
    parser = cli.build_parser()
    argv = noaa_settings.apply("regional", ["regional", "--at", "41.6,-93.6", "--cycle", "2026-07-28T12",
                                            "--work-dir", "run", "--noaa-settings"], {})
    from woof.hex.option_spellings import leaf, own_words
    args = parser.parse_args(own_words(leaf(parser, argv), argv))
    joined = " ".join(args.forecast_arg)
    assert "--physics-suite" in joined and "hrrrv5" in joined and "--physics-mode" in joined and "exact" in joined
    assert args.boundary_recipe == "noaa" and args.noaa_settings is True


def test_what_the_line_names_itself_stays():
    env = {"WOOF_HEX_RUC_SNOW": "hrrr"}
    argv = noaa_settings.apply("forecast", ["forecast", "--physics-suite", "hrrrv5", "--physics-mode=correct",
                                            "--noaa-settings"], env)
    assert argv == ["forecast", "--physics-suite", "hrrrv5", "--physics-mode=correct", "--noaa-settings"]
    assert env == {"WOOF_HEX_RUC_SNOW": "hrrr", "WOOF_HEX_RUC_TRANSPIRATION": "ruclsm", "WOOF_HEX_RUC_WATER": "ruclsm",
                   "WOOF_HEX_RUC_GROUND_COVER": "0", "WOOF_HEX_RUC_GROUND_STEP": "ruclsm"}


@pytest.mark.parametrize("argv", [["regional", "--noaa-settings", "--physics-suite", "convection_permitting"],
                                  ["regional", "--forecast-arg=--physics-suite=rrfs_v2_dev", "--noaa-settings"]])
def test_another_suite_beside_it_is_refused_before_anything_runs(argv, capsys):
    assert cli.main(argv) == 2
    assert "this run names" in capsys.readouterr().err


def test_without_the_option_nothing_changes():
    env, argv = {}, ["regional", "--at", "41.6,-93.6"]
    assert noaa_settings.apply("regional", argv, env) == argv and env == {}


def test_the_start_leaves_the_counts_at_zero_where_it_is_asked(monkeypatch):
    from woof.hex.mpasphys.rrfs.cold_start_rrfs import RrfsInitError, start_numbers

    monkeypatch.delenv("WOOF_HEX_START_NUMBERS", raising=False)
    assert start_numbers("from-mass") == "from-mass"
    monkeypatch.setenv("WOOF_HEX_START_NUMBERS", "zero")
    assert start_numbers("from-mass") == "zero"
    monkeypatch.setenv("WOOF_HEX_START_NUMBERS", "none")
    with pytest.raises(RrfsInitError, match="WOOF_HEX_START_NUMBERS"):
        start_numbers("from-mass")


def test_the_page_names_every_setting_and_the_front_page_links_it():
    page = PAGE.read_text(encoding="utf-8")
    for name, value in {**noaa_settings.FORECAST_ENVIRONMENT, **noaa_settings.START_ENVIRONMENT}.items():
        assert f"`{name}={value}`" in page, name
    for name, value in {**noaa_settings.FORECAST_WORDS, **noaa_settings.START_WORDS}.items():
        assert f"{name} {value}" in page, name
    assert "hrrrv5-and-noaa.md" in (TREE / "README.md").read_text(encoding="utf-8")


def test_noaas_mode_takes_noaas_microphysics_version():
    import json
    import woof.hex

    table = Path(woof.hex.__file__).parent / "data" / "profiles" / "mpas-physics-suites.v1.json"
    rows = [value for value in json.loads(table.read_text(encoding="utf-8")).values()
            if isinstance(value, dict) and "exact_mode_defaults" in value]
    assert rows and all(row["exact_mode_defaults"] == {"config_tempo_version": "v3.0.3"} for row in rows)
