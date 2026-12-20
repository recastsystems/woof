"""A limited-area forecast writes the updraft helicity layers its region's maps read.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.8 HX7 rrfs door, 16 Dec 2026): `woof hex regional --source rrfs` over
Mille Lacs listed the 0-1, 0-2 and 0-3 km updraft helicity maps and their reflectivity overlays, but its forecast
wrote only the 2-5 km maximum, so all nine were "not stored: updraft_helicity_0m_to_1000m_agl" (and 2000 m, 3000 m).
"""
from __future__ import annotations

import argparse

import pytest

from woof.hex import forecast_door, products_door
from woof.hex.uh_layers import BANDS, ENV


def _arguments(**given):
    values = {"uh_layers": None, "lbc_dir": None}
    values.update(given)
    return argparse.Namespace(**values)


@pytest.fixture(autouse=True)
def _no_outer_value(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def test_a_limited_area_run_writes_the_layers_by_default():
    assert forecast_door.uh_layers_choice(_arguments(lbc_dir="/run/lbc")) == "on"   # rc/0.7.12: None (2-5 km only)


def test_a_global_run_and_a_given_choice_are_unchanged(monkeypatch):
    assert forecast_door.uh_layers_choice(_arguments()) is None
    assert forecast_door.uh_layers_choice(_arguments(lbc_dir="/run/lbc", uh_layers="off")) == "off"
    assert forecast_door.uh_layers_choice(_arguments(uh_layers="on")) == "on"
    monkeypatch.setenv(ENV, "0")
    assert forecast_door.uh_layers_choice(_arguments(lbc_dir="/run/lbc")) is None    # the environment rules


def test_every_uh_map_a_region_lists_reads_a_layer_the_forecast_writes():
    """The nine 0-x km maps a region lists, and the bands the layers write (the renderer reads UP_HELI_MAX01/02/03,
    which rw_mpas_convert maps from updraft_helicity_max_01/_02/_03)."""
    listed = [name for name in products_door.REGIONAL_PRODUCTS if "uh0to" in name or name.startswith("uh_0to")]
    assert len(listed) == 9
    written = {name for name, _, _ in BANDS}
    for name in listed:
        km = name.split("0to")[1][0]
        assert f"updraft_helicity_max_0{km}" in written, name
