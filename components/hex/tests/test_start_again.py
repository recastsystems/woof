"""A start made again for a land model with other soil layers is the start `woof hex init` makes for it (woof.hex.start_again).

THE BREAKAGE THIS PREVENTS (found 22 Dec 2026): a start with Noah's four soil layers was made again for RUC's nine by running
rw_mpas_init with a hand-kept list of options. The list missed every option and step since then, so the forecast began with
no cloud water, rain, ice, snow or graupel and with skin temperatures up to 40 K off. Host-only: the words of the command and
what stops it are tested here. The fields were compared on real starts: 60 km and 120 km globes and a region's 12 km globe,
GFS 20 Dec 2026 00Z, equal to a direct start in every one."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from woof.hex import init_door, start_again
from woof.hex.file_digest import sha256_file
from woof.hex.published_static import ENV

SWITCHES = {"nfglevels": "34", "nfgsoillevels": "4", "extrap-airtemp": "constant", "use-spechumd": "no",
            "theta-adv-order": "3", "coef-3rd-order": "0.25", "virtual-factor": "reproduce-fortran",
            "deep-soil-moisture": "corrected", "landuse-table": "MODIFIED_IGBP_MODIS_NOAH", "frac-seaice": "yes",
            "tsk-seaice-threshold": "100.0", "oned-underflow": "preserve"}
RUC = {"land_surface_scheme": "ruc", "n_soil_levels": 9}


def parsed(words):
    """The words as the start door reads them: a word it does not have stops here."""
    parser = argparse.ArgumentParser()
    init_door.add_init_parser(parser.add_subparsers())
    return parser.parse_args(["init", *words])


@pytest.fixture
def start(tmp_path):
    """A start's record with everything a start can have, its files on disk."""
    files = {}
    for name in ("met", "sfc_met", "seaice_met", "static", "grid", "vertical_spec", "vertical_artifact", "donor"):
        files[name] = tmp_path / name
        files[name].write_text(name)
    described = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in files.items() if name != "donor"}
    argv = ["rw_mpas_init", "--met", str(files["met"]), "--static", str(files["static"]), "--capsule",
            str(files["vertical_artifact"]), "--reference", str(files["vertical_artifact"]), "--out", "init.nc",
            "--start-time", "2026-12-20_00:00:00", *(w for k, v in SWITCHES.items() for w in ("--" + k, v)),
            "--model-name", "woof hex"]
    return {"engine_argv": argv, "inputs": {**described, "capsule": None, "reference": None},
            "vertical_source": {"summary": {"vertical_cache": {"dir": str(tmp_path / "cache")}}},
            "first_guess_hydrometeors": {"requested": "yes", "applied": True},
            "masked_skintemp": {"requested": "yes", "applied": True}, "condensate_balance": {"enabled": True},
            "observed_lakes": {"applied": True}, "observed_snow": {"applied": True},
            "soil_choices": {"soil_remap": "auto", "soil_donor": str(files["donor"]), "soil_contract": "a-contract",
                             "deep_soil_keep_above_m": 1.0, "deep_soil_model": "noah", "deep_soil_donor": "gfs"},
            "published_static": {"form": "repaired"}}


def test_the_new_start_has_every_choice_of_the_first(start, tmp_path):
    said = parsed(start_again.words(start, "ruc"))
    assert said.land_surface == "ruc" and said.start_time == "2026-12-20_00:00:00"
    assert (said.first_guess_hydrometeors, said.masked_skintemp, said.condensate_balance) == ("yes", "yes", "yes")
    for name in ("met", "sfc_met", "seaice_met", "static", "grid", "vertical_spec"):
        assert getattr(said, name) == tmp_path / name
    assert said.capsule is said.reference is None and said.vertical_cache == str(tmp_path / "cache")
    for name, value in SWITCHES.items():
        assert str(getattr(said, name.replace("-", "_"))) == value
    assert start_again.soil_choices(said) == start["soil_choices"]


def test_a_named_suite_goes_to_the_door_with_its_choices(start):
    """Its aerosols are then made on the pressure a direct start makes them on."""
    said = parsed(start_again.words(start, "ruc", {"suite": "rrfs_v2_dev", "overrides": {"config_microp_scheme": "mp_nssl2m"}}))
    assert (said.physics_suite, said.physics, said.land_surface) == ("rrfs_v2_dev", ["config_microp_scheme=mp_nssl2m"], None)
    for physics in ({"suite": "hrrrv5"}, {"suite": "convection_permitting"}, {}):  # own program; another land model; none
        said = parsed(start_again.words(start, "ruc", physics))
        assert (said.physics_suite, said.land_surface) == (None, "ruc")


def test_every_option_of_the_start_door_is_carried_or_named_here():
    """A new option of `woof hex init` belongs in start_again.words, or in this list with its reason."""
    parser = argparse.ArgumentParser()
    init_door.add_init_parser(parser.add_subparsers())
    options = {action.dest for action in parser._subparsers._group_actions[0].choices["init"]._actions} - {"help"}
    carried = {name.replace("-", "_") for name in start_again.CHOICES} | {
        "met", "sfc_met", "seaice_met", "static", "grid", "vertical_spec", "vertical_cache", "capsule", "reference", "start_time",
        "first_guess_hydrometeors", "masked_skintemp", "condensate_balance", "soil_remap", "soil_donor", "soil_contract",
        "deep_soil_keep_above_m", "deep_soil_model", "deep_soil_donor", "land_surface"}
    of_the_run = {"out", "receipt", "engine",          # where the file goes and the program that makes it
                  "vertical_artifact",                  # where a constructed vertical grid is put
                  "physics_suite", "physics_profile", "physics", "wif_climatology"}  # the forecast's own, initialize_species
    own_program = {"geog", "rrfs_worker", "physics_pin_set", "lbc_met", "wait_for_all_boundaries", "lbc_dir",
                   "boundary_recipe", "ugwp_oro", "deep_soil_temperature", "ruc_soil_step"}  # the RRFS start program's
    assert options - carried - of_the_run - own_program == set()


@pytest.mark.parametrize("gone,reason", [("met", "its source file"), ("static", "its static file"),
                                         ("sfc_met", "its surface file")])
def test_a_file_that_is_gone_or_another_stops_it(start, tmp_path, gone, reason):
    (tmp_path / gone).write_text("another file")
    with pytest.raises(start_again.NotWhole, match=reason + ".*has changed since"):
        start_again.words(start, "ruc")
    (tmp_path / gone).unlink()
    with pytest.raises(start_again.NotWhole, match=reason + ".*has been removed"):
        start_again.words(start, "ruc")


def test_without_its_vertical_table_it_takes_the_file_the_program_read(start, tmp_path):
    (tmp_path / "vertical_spec").unlink()
    said = parsed(start_again.words(start, "ruc"))
    assert said.capsule == said.reference == tmp_path / "vertical_artifact" and said.vertical_spec is None
    (tmp_path / "vertical_artifact").unlink()
    with pytest.raises(start_again.NotWhole, match="vertical grid's table .* has been removed"):
        start_again.words(start, "ruc")


def test_a_start_of_an_older_version(start, tmp_path):
    """0.7.8's record names the soil analysis only where it was used, and the depth of another source's soil nowhere."""
    del start["soil_choices"]
    start["cold_soil_remap"] = {"mode": "auto", "donor": str(tmp_path / "donor"), "contract": "a-contract"}
    said = parsed(start_again.words(start, "ruc"))
    assert (said.soil_donor, said.soil_contract) == (tmp_path / "donor", "a-contract")
    start["cold_soil_remap"] = {"mode": "auto", "reason": "the table's contract is Noah's, this init is ruc"}
    start_again.words(start, "ruc")
    with pytest.raises(start_again.NotWhole, match="does not name the soil analysis"):
        start_again.words(start, "noah")
    start["deep_soil_remap"] = {"donor": "gfs"}
    with pytest.raises(start_again.NotWhole, match="from which depth"):
        start_again.words(start, "ruc")
    with pytest.raises(start_again.NotWhole, match="does not say how it was made"):
        start_again.words({"producer": {"key": "hrrrv5"}, "inputs": start["inputs"]}, "noah")


@pytest.mark.parametrize("name", sorted(start_again.TAKEN))
def test_it_stops_where_the_new_start_lost_what_the_first_had(start, tmp_path, monkeypatch, name):
    """The breakage itself: a program that does not know an option makes the start without it and says nothing. The lake
    analysis is fetched, so a machine without a network has none (60 lake cells by up to 12.8 K, GFS 15 Jan 2026)."""
    made = {key: start[key] for key in start_again.TAKEN}
    ran = []

    def door(command, *, env, **_):
        ran.append(env[ENV])
        out = Path(command[command.index("--out") + 1])
        out.write_text("a start")
        Path(f"{out}.provenance.json").write_text(json.dumps(made))
        return subprocess.CompletedProcess(command, 0, "", "")
    monkeypatch.setattr(start_again.subprocess, "run", door)
    words = start_again.words(start, "ruc")
    out, record = start_again.make(start, words, tmp_path, start_time="2026-12-20_00:00:00")
    assert out.is_file() and record == made and ran == ["repaired"]
    made[name] = {start_again.TAKEN[name][0]: False, "errors": ["URLError: no network"]}
    with pytest.raises(start_again.NotWhole, match="lacks " + start_again.TAKEN[name][1] + r".*\(URLError: no network\)"):
        start_again.make(start, words, tmp_path, start_time="2026-12-20_00:00:00")


def test_a_blend_of_two_sources_is_not_made_again_from_one(start):
    """`init-source --source hrrr-gfs` writes the GFS half's record with `blend` added. The start made again from it was GFS
    alone, everywhere, and the screen said only "made again"."""
    start["blend"] = {"schema": "hex.blend/v1", "inside_init": {"path": "inside/init.nc"}, "taper_km": 300.0}
    with pytest.raises(start_again.NotWhole, match="a blend of two sources"):
        start_again.words(start, "ruc")


def test_the_refusal_is_one_line_with_the_command(start, tmp_path, monkeypatch):
    said = "note\nwoof hex: no geometry program\n  build it\n"
    monkeypatch.setattr(start_again.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 2, "", said))
    with pytest.raises(start_again.NotWhole) as stopped:
        start_again.make(start, start_again.words(start, "ruc"), tmp_path, start_time="2026-12-20_00:00:00")
    line = start_again.refusal(tmp_path / "init.nc", 4, RUC, {
        "suite": "rrfs_v2_dev", "overrides": {"config_microp_scheme": "mp_nssl2m"}}, str(stopped.value))
    assert "\n" not in line and "woof hex init stopped: no geometry program build it" in line
    assert "--physics-suite rrfs_v2_dev --physics config_microp_scheme=mp_nssl2m" in line


def test_the_global_and_country_doors_name_the_suite_to_the_start():
    from woof.hex.global_door import start_suite_flags
    from woof.hex.physics_default import init_producer
    from woof.hex.physics_suites import load_table
    options = load_table()["options"]["config_lsm_scheme"]
    seen = set()
    for row in load_table()["suites"]:
        suite = row["name"]
        layers = (options[row["selectors"]["config_lsm_scheme"]].get("carried") or {}).get("n_soil_levels", 4)
        words = start_suite_flags([f"--physics-suite={suite}"])
        seen.add(layers)
        if not init_producer(suite):
            assert words == (["--physics-suite", suite] if layers == 9 else []), suite
    assert seen == {4, 9}
    assert start_suite_flags(["--physics-suite=arwen_mpas_column", "--physics=config_lsm_scheme=sf_ruc"]) == [
        "--physics-suite", "arwen_mpas_column", "--physics", "config_lsm_scheme=sf_ruc"]
    assert start_suite_flags(["--physics-suite=hrrrv5"]) == []  # its own start program, its own words
