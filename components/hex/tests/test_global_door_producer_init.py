# SPDX-License-Identifier: Apache-2.0
"""The global door names a producer suite (hrrrv5, rrfs_*) to its init, so the start is the suite's own (RUC, nine soil
levels) and not the row's (Noah, four).  CPU only: the plan, no download."""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex import global_door
from woof.hex.cli import build_parser


def _flag(argv, name):
    argv = [str(a) for a in argv]
    return argv[argv.index(name) + 1] if name in argv else None


def _plan(tmp_path, *extra):
    args = build_parser().parse_args([
        "global", "--row", "global-60km", "--source", "gfs", "--cycle", "2026-12-16T12", "--hours", "6",
        "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"), "--stage", "plan", *extra])
    return global_door.plan(args)


@pytest.fixture(autouse=True)
def no_cards(monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])


def test_a_producer_suite_is_named_to_the_init(tmp_path):
    value = _plan(tmp_path, "--forecast-arg=--physics-suite=hrrrv5")
    init = value["commands"]["init"]
    assert _flag(init, "--physics-suite") == "hrrrv5"
    assert "--physics-suite=hrrrv5" in value["commands"]["forecast"]
    # its own folder: a cached start of the row's own suite is never taken for it
    assert Path(value["paths"]["init"]).parent.name == "hrrrv5"
    assert _flag(value["commands"]["forecast"], "--init") == value["paths"]["init"]
    assert _flag(init, "--out-dir") == str(Path(value["paths"]["init"]).parent)
    build_parser().parse_args(init)


def test_the_geography_goes_with_the_producer_suite(tmp_path):
    geog = tmp_path / "geog"
    value = _plan(tmp_path, "--forecast-arg=--physics-suite=hrrrv5", "--geog", str(geog))
    assert _flag(value["commands"]["init"], "--geog") == str(geog.absolute())


def test_the_row_s_own_start_is_unchanged(tmp_path):
    value = _plan(tmp_path)
    init = value["commands"]["init"]
    assert "--physics-suite" not in init and "--geog" not in init
    assert value["paths"]["init"] == str(tmp_path / "run" / "init" / "init.nc")
    named = _plan(tmp_path, "--forecast-arg=--physics-suite=mesoscale_reference")   # MPAS's own suite: case-7 init
    assert "--physics-suite" not in named["commands"]["init"]


@pytest.mark.parametrize("words,expected", [
    (["--physics-suite=hrrrv5"], ["--physics-suite", "hrrrv5"]),
    (["--physics-suite", "rrfs_convection_permitting"], ["--physics-suite", "rrfs_convection_permitting"]),
    (["--physics-suite=hrrrv5", "--physics=config_lsm_scheme=sf_noah"],
     ["--physics-suite", "hrrrv5", "--physics", "config_lsm_scheme=sf_noah"]),
    (["--physics-suite=gfs_v17"], []),
    (["--physics-suite=convection_permitting"], []),
    ([], []),
])
def test_producer_init_flags(words, expected):
    assert global_door.producer_init_flags(words) == expected
