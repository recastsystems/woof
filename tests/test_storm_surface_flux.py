"""The hurricane drag law (WRF isftcflx) reaches every surface layer that has it.

3.0.19 and earlier refused isftcflx on the MYNN surface layer, whose kernel
implements 0 to 3, never handed it over, and left it at 0 in a storm setup.
"""
from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

from woof.config import surface_water_flux_options, validate_run_config
from woof.experiment import load_experiment

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "configs" / "starters" / "regional-gfs-rrtmgp.toml"


def _mynn(**shared):
    """The 3 km starter on the HRRR suite's surface layer."""

    from dataclasses import replace

    return replace(load_experiment(STARTER).root.run, **{
        "sf_sfclay_physics": 5, "bl_pbl_physics": 5, **shared})


@pytest.mark.parametrize("option", (0, 1, 2, 3))
def test_mynn_takes_every_drag_law_its_kernel_has(option):
    cfg = _mynn(isftcflx=option)
    assert cfg.sf_sfclay_physics == 5
    validate_run_config(cfg)


def test_a_scheme_that_reads_no_drag_law_still_refuses_it():
    with pytest.raises(ValueError, match="sf_mynn_sfcflux_water"):
        validate_run_config(_mynn(isftcflx=1,
                                  mynn_sfclay_variant="mynnsfc_b66187f"))
    with pytest.raises(ValueError, match="it takes 0, 1, 2"):
        validate_run_config(_mynn(isftcflx=3, sf_sfclay_physics=1,
                                  bl_pbl_physics=1))
    assert surface_water_flux_options(2) == (0,)


@pytest.mark.parametrize("path,calls", (
    ("woof/core/physics.py", 2),
    ("woof/ensemble/packed_production_physics.py", 1)))
def test_every_mynn_launch_is_handed_the_configured_drag_law(path, calls):
    names = {"launch_mynn_surface_layer", "prepare_mynn_surface_column_batch"}
    found = [node for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8")))
             if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) in names]
    assert len(found) == calls
    assert all("isftcflx" in {keyword.arg for keyword in node.keywords} for node in found)


@pytest.mark.parametrize("asked,written", ((None, 1), (0, 0), (2, 2)))
def test_a_storm_setup_writes_the_tropical_cyclone_drag(asked, written):
    from woof.cyclone_setup import configuration_text

    text, experiment = configuration_text(
        cycle="2026-08-20T00", point=(25.0, -75.0), forcing_source="gfs", isftcflx=asked)
    assert tomllib.loads(text)["shared"]["isftcflx"] == written
    assert {dc.run.isftcflx for dc in experiment.domains} == {written}
