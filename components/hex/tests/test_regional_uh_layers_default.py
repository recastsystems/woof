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


def _mesh(path, spacing_km, radius=6371229.0):
    import netCDF4
    with netCDF4.Dataset(str(path), "w") as dataset:
        dataset.createDimension("nCells", len(spacing_km))
        area = dataset.createVariable("areaCell", "f8", ("nCells",))
        area[:] = [3 ** 0.5 / 2 * (km * 1000.0 * radius / 6371229.0) ** 2 for km in spacing_km]
        dataset.sphere_radius = radius
    return path


@pytest.mark.parametrize("radius", [6371229.0, 1.0])
def test_a_zoom_globe_with_storm_scale_cells_writes_them_and_a_coarse_one_does_not(tmp_path, monkeypatch, radius):
    zoom = _mesh(tmp_path / "zoom.grid.nc", (96.0, 24.0, 2.9), radius)
    coarse = _mesh(tmp_path / "coarse.grid.nc", (96.0, 12.0), radius)
    assert forecast_door.finest_cell_km(zoom) == pytest.approx(2.9, rel=1e-6)
    assert forecast_door.uh_layers_choice(_arguments(grid=zoom)) == "on"        # 0.7.13: None (2-5 km only)
    assert forecast_door.uh_layers_choice(_arguments(grid=None, init=zoom)) == "on"
    assert forecast_door.uh_layers_choice(_arguments(grid=coarse)) is None
    assert forecast_door.uh_layers_choice(_arguments(grid=zoom, uh_layers="off")) == "off"
    monkeypatch.setenv(ENV, "0")
    assert forecast_door.uh_layers_choice(_arguments(grid=zoom)) is None


def test_every_uh_map_a_region_lists_reads_a_layer_the_forecast_writes():
    """The nine 0-x km maps a region lists, and the bands the layers write (the renderer reads UP_HELI_MAX01/02/03,
    which rw_mpas_convert maps from updraft_helicity_max_01/_02/_03)."""
    listed = [name for name in products_door.REGIONAL_PRODUCTS if "uh0to" in name or name.startswith("uh_0to")]
    assert len(listed) == 9
    written = {name for name, _, _ in BANDS}
    for name in listed:
        km = name.split("0to")[1][0]
        assert f"updraft_helicity_max_0{km}" in written, name
