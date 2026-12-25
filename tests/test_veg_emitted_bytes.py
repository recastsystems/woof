"""Generic vegetation emission retains original pre-lane configuration bytes."""
from datetime import datetime
from pathlib import Path
import tomllib

import pytest

from woof.domain_wizard import render_config
from woof.experiment import build_experiment_from_config_tables
from woof.namelist_import import import_namelists
from test_audit_parent_generic_bytes import (
    assert_old_bytes, assert_old_recipe_bytes, controls)


VEG_AUDIT_PARENT = "1077c6e8abe502aab59de103d7e6d70dbb8588a1"
SWITCHES = ("usemonalb", "rdlai2d", "fractional_seaice")


def assert_generic_runtime_off(text):
    experiment = build_experiment_from_config_tables(
        tomllib.loads(text), source="generic vegetation byte control",
        base_dir=Path.cwd())
    for domain in experiment.domains:
        assert domain.run.usemonalb is False
        assert domain.run.rdlai2d is False
        assert domain.run.fractional_seaice == 0


@pytest.mark.parametrize("case", ("ruc_monthly_omitted", "ruc_monthly_false0"))
def test_generic_vegetation_namelist_bytes_match_original_parent(case, tmp_path):
    matrix, pins = controls(VEG_AUDIT_PARENT)
    documents = matrix["namelists"][case]
    wps, inp = tmp_path / "namelist.wps", tmp_path / "namelist.input"
    wps.write_text(documents["wps"], encoding="utf-8")
    inp.write_text(documents["input"], encoding="utf-8")
    # The recorded parent wrote RTE+RRTMGP for radiation 4 on its own; since
    # 539078db02 an import that says nothing keeps WRF's RRTMG, so it is asked.
    emitted, _ = import_namelists(wps, inp, rrtmg_variant="rte-rrtmgp")
    shared = tomllib.loads(emitted)["shared"]
    if case == "ruc_monthly_omitted":
        assert set(SWITCHES).isdisjoint(shared)
    else:
        # These explicit false booleans were emitted by the old importer.
        # Fractional sea-ice zero was omitted by that historical importer.
        assert shared["usemonalb"] is False and shared["rdlai2d"] is False
        assert "fractional_seaice" not in shared
    assert_old_bytes(VEG_AUDIT_PARENT, pins, "namelist/" + case, emitted)
    assert_generic_runtime_off(emitted)


@pytest.mark.parametrize("source", ("gfs", "era5", "rap", "rrfs"))
def test_generic_vegetation_recipe_bytes_match_original_parent(source):
    matrix, pins = controls(VEG_AUDIT_PARENT)
    recipe = matrix["recipes"]
    emitted = render_config(
        name=recipe["name"], start_time=datetime.fromisoformat(recipe["start_time"]),
        hours=recipe["hours"], projection=recipe["projection"],
        dims=[tuple(row) for row in recipe["dims"]], ratios=tuple(recipe["ratios"]),
        root_dx_m=recipe["root_dx_m"], fetch_hints={"source": source},
        case_data=None, profile=recipe["profile"],
    )
    shared = tomllib.loads(emitted)["shared"]
    # The matrix recipe's suite runs RUC land, and since f9226dec7c every RUC
    # suite takes HRRR's land settings from every start: the monthly albedo
    # and the land files' leaf area are stated on; sea ice keeps WRF's
    # whole-cell default and is not written.
    assert shared["sf_surface_physics"] == 3
    assert shared["usemonalb"] is True and shared["rdlai2d"] is True
    assert "fractional_seaice" not in shared
    # The parent's bytes plus exactly the lines a recipe gained since,
    # the source row's fork generation and the RUC land lines included
    # (the audit-parent rule).
    assert_old_recipe_bytes(VEG_AUDIT_PARENT, pins, source, emitted)
    experiment = build_experiment_from_config_tables(
        tomllib.loads(emitted), source="RUC suite vegetation byte control",
        base_dir=Path.cwd())
    for domain in experiment.domains:
        assert domain.run.usemonalb is True
        assert domain.run.rdlai2d is True
        assert domain.run.fractional_seaice == 0
