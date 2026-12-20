"""A blended start's ocean keeps the blend; only inland open water takes the outside init's surface.

THE BREAKAGE (a coastal zoom globe 96 to 3 km, 600 km core, hrrr-gfs 2026-11-18 06Z):
blend.water_from outside moved EVERY open-water cell to the outside (GFS) surface, the ocean included, so the start's
sea surface was GFS's to 0.000 K in every weight bin, 0.38 K under HRRR where HRRR's weight is 1; NDBC 41010 read
26.80 C against 26.33 C in the start (HRRR 26.83), 41113 23.10 C against 22.55 C (HRRR 23.09).

The synthetic parent (40 cells, cells 0-2 its own boundary rings) carries: an ocean body, cells 3..29 in one chain
whose middle cell 15 is ice-covered (ice must not cut the ocean in two); a small lake, cells 30..32; a sea that runs
off the parent's edge, cells 0, 1, 33, 34 (it reaches the rings, so it is ocean although it is small); land elsewhere.
"""
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import blend_start as blend

from test_blend_classic_route import _case
from test_blend_water_from_outside import _add_surface

OCEAN = np.arange(3, 30)
LAKE = np.arange(30, 33)
EDGE_SEA = np.array([0, 1, 33, 34])
ICE_CELL = 15
FIELDS = ("sst", "skintemp", "tmn", "tslb")


def _chain(cells):
    return [(int(a), int(b)) for a, b in zip(cells[:-1], cells[1:])]


def _ocean_lake_pair(tmp_path, monkeypatch):
    outside, inside = _case(tmp_path, monkeypatch)
    parent = blend._grid_geometry(Path("grid"))           # the dict the patched reader returns, every call
    n_edges = parent["cellsOnEdge"].shape[0]
    pairs = _chain(OCEAN) + _chain(LAKE) + _chain(EDGE_SEA)
    pairs += [(29, 35), (30, 35), (32, 36), (34, 37), (3, 2), (2, 30)]        # water to land: never joins two bodies
    land = [2, 35, 36, 37, 38, 39]
    while len(pairs) < n_edges:
        pairs.append((land[len(pairs) % len(land)], land[(len(pairs) + 1) % len(land)]))
    parent["cellsOnEdge"] = np.asarray(pairs[:n_edges], dtype=np.int64) + 1  # one-based, as a grid file stores it
    with Dataset(str(outside)) as o, Dataset(str(inside)) as i:
        n_out, n_in = len(o.dimensions["nCells"]), len(i.dimensions["nCells"])
    water = np.zeros(n_out, dtype=bool)
    water[np.concatenate([OCEAN, LAKE, EDGE_SEA])] = True
    ice = np.zeros(n_out)
    ice[ICE_CELL] = 0.7
    where = blend._element_index(blend._grid_geometry(Path("cut"))["Cell"], parent["Cell"], "Cell")
    _add_surface(outside, n_out, water=water, sst=284.0, ice=ice)
    _add_surface(inside, n_in, water=water[where], sst=293.9, ice=ice[where])
    return outside, inside, water, ice, where


@pytest.mark.parametrize("route", ["netcdf4", "auto"])
def test_ocean_keeps_the_blend_and_the_lake_takes_the_outside(tmp_path, monkeypatch, route):
    outside, inside, water, ice, where = _ocean_lake_pair(tmp_path, monkeypatch)
    kwargs = dict(taper_km=4000.0, parent_grid=Path("grid"), cut_grid=Path("cut"), lid_m=None, workers=2, route=route)
    plain = blend.blend_inits(outside, inside, tmp_path / "plain.nc", water_from="inside", **kwargs)
    new = blend.blend_inits(outside, inside, tmp_path / "new.nc", water_from="outside", **kwargs)
    every = blend.blend_inits(outside, inside, tmp_path / "all.nc", water_from="outside_all", **kwargs)
    w = new["_cell_weights"]
    open_water = water & (ice <= 0)
    ocean = np.zeros_like(water)
    ocean[np.concatenate([OCEAN, EDGE_SEA])] = True
    lake = np.zeros_like(water)
    lake[LAKE] = True
    in_cut = np.zeros_like(water)
    in_cut[where] = True
    assert np.any(w[ocean & open_water & in_cut] > 0) and np.any(w[lake & in_cut] > 0), "the case must test something"
    with Dataset(str(outside)) as o, Dataset(str(inside)) as i, Dataset(str(tmp_path / "plain.nc")) as p, \
            Dataset(str(tmp_path / "new.nc")) as b, Dataset(str(tmp_path / "all.nc")) as e:
        for name in FIELDS:
            ov, iv, pv, bv, ev = (np.asarray(d[name][:]) for d in (o, i, p, b, e))
            expected = ov[0].astype(np.float64)
            wc = w.reshape((-1,) + (1,) * (expected.ndim - 1))                         # tslb has soil levels
            expected[where] = expected[where] + wc[where] * (np.asarray(iv[0], dtype=np.float64) - expected[where])
            sea = ocean & open_water
            # the ocean: outside + w * (inside - outside), the plain blend's bytes
            assert np.array_equal(bv[0, sea], pv[0, sea]), name
            assert np.allclose(bv[0, sea], expected[sea], rtol=0, atol=1e-3), name
            assert np.any(bv[0, sea] != ov[0, sea]), name                               # HRRR's sea, not GFS's
            # the lake: the outside's surface
            assert np.array_equal(bv[0, lake], ov[0, lake]), name
            assert np.any(pv[0, lake & in_cut] != ov[0, lake & in_cut]), name          # the plain blend moved it
            # land and ice: the blend, untouched by the water step
            assert np.array_equal(bv[0, ~open_water], pv[0, ~open_water]), name
            # outside_all: every open-water cell, the ocean included, the outside's (the 71279938 behaviour)
            assert np.array_equal(ev[0, open_water], ov[0, open_water]), name
            assert np.array_equal(ev[0, ~open_water], pv[0, ~open_water]), name
        for name in p.variables:                                                       # every other field equal
            if name not in FIELDS:
                assert np.array_equal(np.asarray(p[name][:]), np.asarray(b[name][:])), name
    record = new["water"]
    assert record["water_from"] == "outside" and record["applied"], record
    assert record["ocean_cells_kept_blended"] == int((ocean & open_water).sum()) == 30, record
    assert record["inland_cells"] == 3 and record["water_bodies"] == 3 and record["ocean_bodies"] == 2, record
    assert record["largest_body_cells"] == OCEAN.size, record                          # ice joins the ocean
    assert 0 < record["cells_moved"] <= 3, record
    assert every["water"]["water_from"] == "outside_all" and every["water"]["open_water_cells"] == 33, every["water"]
    assert plain["water"] == {"water_from": "inside"}


def test_ocean_cells_global_mesh_largest_body_only():
    # a global mesh (no rings): two bodies, the larger is the ocean, a body of one cell is a lake
    water = np.array([1, 1, 1, 0, 1, 0, 1, 1], dtype=bool)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, -1]])
    ocean, info = blend.ocean_cells(water, edges)
    assert ocean.tolist() == [True, True, True, False, False, False, False, False]
    assert info == {"water_bodies": 3, "ocean_bodies": 1, "largest_body_cells": 3, "water_cells": 6, "ocean_cells": 3}
    ocean, info = blend.ocean_cells(water, edges, open_boundary=np.arange(8) == 7)
    assert ocean.tolist() == [True, True, True, False, False, False, True, True] and info["ocean_bodies"] == 2


def test_rows_accept_outside_all_and_refuse_others():
    row = {"id": "x", "blend": {"inside": "hrrr", "outside": "gfs", "taper_km": 100, "water_from": "outside_all"}}
    assert blend.blend_block(row)["water_from"] == "outside_all"
    row["blend"]["water_from"] = "ocean"
    with pytest.raises(blend.BlendRefusal):
        blend.blend_block(row)
