# SPDX-License-Identifier: Apache-2.0
"""A recording from --init on the 12 km row runs the deck its example plan was recorded with: no cumulus scheme.

THE BREAKAGE: the 12 km row's example plan (recorded 2026-11-14) runs no cumulus scheme (its plan.json physics.active
reads radiation_lw and radiation_sw on, convection off). Since 2026-11-16 the hrrrv5 deck takes NOAA's conus12km row
on a 12 km mesh, which turns New Tiedtke on, and the door handed the recorder no cumulus word, so
'adjoint-test --row hrrrv5-q12... --init <the example start>' recorded with convection on: another model than the
row's, and the pair could not seal (stage-2 residual: 637 unresolved arguments; a compute capability 9.0 card,
2026-12-01). The door now passes the row's recorded deck (record_physics); --cumulus cu_ntiedtke still records NOAA's
12 km cumulus, and a row that names no deck records exactly as before.
"""
from __future__ import annotations

import argparse
import subprocess
import types

import pytest

from woof.hex import ad_doors as d

ROW12 = "hrrrv5-q12.96.2890.n40.60w91.30"


def _recorded_argv(tmp_path, monkeypatch, row, cumulus=None):
    for name in ("grid.nc", "oro.nc", "init.nc"):
        (tmp_path / name).write_bytes(b"x")
    seen = {}

    def run(argv, stdout=None, stderr=None, env=None, **kw):
        seen["argv"] = argv
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setenv(d.RECORDER_ENV, "recorder --init {init} --out {out}")
    args = types.SimpleNamespace(grid=str(tmp_path / "grid.nc"), oro=str(tmp_path / "oro.nc"), steps=None,
                                 out=str(tmp_path / "out"), init=str(tmp_path / "init.nc"), card="0", cards=None,
                                 runner=None, cumulus=cumulus, case=None)
    with pytest.raises(d.AdDoorError, match="recording from"):
        d.record_plan(args, tmp_path, row)
    return seen["argv"]


def _physics(argv):
    return [argv[i + 1] for i, word in enumerate(argv) if word == "--physics"]


def _global_twin(name):
    """The row with its mesh kind made global, so record_plan needs no limited-area case (the deck is the subject)."""
    row = dict(d.load_table()["rows"][name])
    row["mesh_kind"] = "global"
    return row


def test_the_12km_row_names_the_deck_of_its_example_plan():
    row = d.load_table()["rows"][ROW12]
    assert row["record_physics"] == {"config_convection_scheme": "off"}
    assert "no cumulus" in row["what"] or "runs no cumulus scheme" in row["derivative_holds"]["cumulus"]["what"]


def test_a_12km_recording_from_init_runs_no_cumulus_scheme(tmp_path, monkeypatch):
    argv = _recorded_argv(tmp_path, monkeypatch, _global_twin(ROW12))
    assert _physics(argv) == ["config_convection_scheme=off"]


def test_cumulus_still_records_noaa_12km_scheme_on_that_row(tmp_path, monkeypatch):
    argv = _recorded_argv(tmp_path, monkeypatch, _global_twin(ROW12), cumulus="cu_ntiedtke")
    assert _physics(argv) == ["config_convection_scheme=cu_ntiedtke"]


def test_a_row_that_names_no_deck_records_as_before(tmp_path, monkeypatch):
    for name, row in d.load_table()["rows"].items():
        if name != ROW12:
            assert "record_physics" not in row, name
    argv = _recorded_argv(tmp_path, monkeypatch, _global_twin("hrrrv5-x1.40962"))
    assert _physics(argv) == []


def test_the_words_follow_the_radiation_seed_words():
    row = d.load_table()["rows"][ROW12]
    seed = ["--", "--physics", "config_radt_mcica_seed=cell"]
    assert d.forecast_words(seed, argparse.Namespace(cumulus=None), row) == seed + [
        "--physics", "config_convection_scheme=off"]
    assert d.forecast_words([], argparse.Namespace(cumulus=None), row) == [
        "--", "--physics", "config_convection_scheme=off"]
    assert d.forecast_words([], argparse.Namespace(cumulus=None)) == []
