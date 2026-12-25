"""The RRTMG choice says what it buys.

Radiation 4 runs WRF's own RRTMG on every door; RTE+RRTMGP is asked for by
name.  Named breakage: the import and the doors offered the newer scheme
with no word of its speed, and the one timing on record predated RRTMG's
present kernels.
"""
import argparse

import pytest

from woof.namelist_contract import _base_pair
from woof.namelist_import import import_parsed_namelists
from woof.rrtmg_choice import RRTMG_CALL_SECONDS, RRTMG_SPEED


def _helps():
    from woof.cli import build_parser
    commands = next(a.choices for a in build_parser()._actions
                    if isinstance(a, argparse._SubParsersAction))
    return {door: commands[door].format_help() for door in ("run", "import-namelist", "go")}


def test_the_measured_costs_are_the_ones_printed():
    assert RRTMG_CALL_SECONDS["rte-rrtmgp"] < RRTMG_CALL_SECONDS["rrtmg_legacy"]
    assert f"{RRTMG_CALL_SECONDS['rte-rrtmgp']:g} s against" in RRTMG_SPEED


def test_the_import_report_names_the_speed():
    wps, inp = _base_pair()
    inp["physics"]["ra_lw_physics"] = [4, 4]
    inp["physics"]["ra_sw_physics"] = [4, 4]
    _, report = import_parsed_namelists(wps, inp, wps_path="namelist.wps",
                                        input_path="namelist.input")
    assert any(RRTMG_SPEED in notice for notice in report.notices)


@pytest.mark.parametrize("door", ["run", "import-namelist", "go"])
def test_every_door_help_names_the_speed(door):
    text = " ".join(_helps()[door].split())
    assert "about a third of RRTMG's" in text
