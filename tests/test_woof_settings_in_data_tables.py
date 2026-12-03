"""Recast WOOF: a setting a data table names for the folded Python to read is spelled WOOF_ and takes effect.

The rename moves setting names in Python code; the data tables keep their bytes, so a table that names the setting
its reader looks up kept the engine's GPUWM_ spelling.  woof._env copies an old GPUWM_X onto WOOF_X, not back, so a
WOOF_X set after import (a notebook, a test, a driver) never reached the reader: the documented
WOOF_SOIL_LAND_STATE=off and WOOF_SNOW_ANALYSIS=off did nothing, and a WOOF_RW_ICECHUNK override was not read.
"""
from __future__ import annotations

import pytest


@pytest.fixture
def no_engine_spelling(monkeypatch):
    for name in ("GPUWM_SOIL_LAND_STATE", "GPUWM_SNOW_ANALYSIS", "GPUWM_RW_ICECHUNK",
                 "WOOF_SOIL_LAND_STATE", "WOOF_SNOW_ANALYSIS", "WOOF_RW_ICECHUNK"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_soil_opt_out_takes_its_woof_name(no_engine_spelling):
    from woof.ingest import land_state

    assert land_state.load_rules()["opt_out_env"] == "WOOF_SOIL_LAND_STATE"
    assert not land_state._disabled()
    no_engine_spelling.setenv("WOOF_SOIL_LAND_STATE", "off")
    assert land_state._disabled()


def test_the_snow_opt_out_takes_its_woof_name(no_engine_spelling):
    from woof.ingest import snow_analysis

    rules = snow_analysis.load_rules()
    assert rules["opt_out_env"] == "WOOF_SNOW_ANALYSIS"
    assert not snow_analysis._disabled(rules)
    no_engine_spelling.setenv("WOOF_SNOW_ANALYSIS", "off")
    assert snow_analysis._disabled(rules)


def test_the_icechunk_writer_override_takes_its_woof_name(no_engine_spelling, tmp_path):
    from woof import output_formats

    row = next(r for r in output_formats.table()["rows"] if r["writer"])
    assert row["env"] == "WOOF_RW_ICECHUNK"
    # an override naming a missing file is a hard error that names the setting: it was read
    no_engine_spelling.setenv("WOOF_RW_ICECHUNK", str(tmp_path / "no-such-writer"))
    with pytest.raises(FileNotFoundError, match="WOOF_RW_ICECHUNK"):
        output_formats.find_binary(row)
