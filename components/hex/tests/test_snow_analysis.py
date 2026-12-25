"""A start's snow over the US is the national analysis carried to the hour of the start, as woof's is."""
from __future__ import annotations

import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import numerics, snow_analysis as O, snow_depth

ingest = pytest.importorskip("woof.ingest.snow_analysis")
if not hasattr(ingest, "snow_on_a_mesh"):
    pytest.skip("the installed woof has no snow analysis for a mesh", allow_module_level=True)

START = "2026-12-22_21:00:00"
#: Mountain land with a light pack, thawed land, Lake Michigan, sea ice, and land far outside the analysis.
LAT = np.array([39.0, 43.0, 43.0, 72.0, 60.0])
LON = np.array([253.5, 275.0, 273.0, 200.0, 20.0])
SNOW = np.array([325.0, 9.7, 0.0, 12.0, 30.0], np.float32)


def write_init(path):
    with Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("nCells", 5), ("maxEdges", 6)):
            ds.createDimension(name, size)
        for name, value in (("latCell", np.radians(LAT)), ("lonCell", np.radians(LON)), ("areaCell", np.full(5, 7.8e6))):
            ds.createVariable(name, "f8", ("nCells",))[:] = value
        ds.createVariable("landmask", "i4", ("nCells",))[:] = [1, 1, 0, 0, 1]
        ds.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = [2, 2, 1, 0, 0]
        ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = [
            [2, 6, 0, 0, 0, 0], [1, 3, 4, 4, 4, 4], [2, 5, 5, 5, 5, 5], [0] * 6, [0] * 6]
        for name, value in (("snow", SNOW), ("snowh", SNOW * 5 / 1000), ("snowc", SNOW >= 10)):
            ds.createVariable(name, "f4", ("Time", "nCells"))[0] = value
    return path


def read(path):
    with Dataset(path) as ds:
        return {name: np.asarray(ds[name][0]) for name in ("snow", "snowh", "snowc")}


@pytest.fixture
def analysis(monkeypatch):
    """940 mm on the mountain cell and none on the thawed one; every other cell is the source's own."""
    asked = []

    def carried(lat, lon, when, *, spacing_m, land, neighbours, water, depth):
        asked.append(dict(lat=lat, lon=lon, when=when, spacing_m=spacing_m, land=land, neighbours=neighbours))
        water, depth = np.array(water, float), np.array(depth, float)
        water[:2], depth[:2] = (940.0, 0.0), (2.9, 0.0)
        return water, depth, {"analysis": "snodas-conus", "analysis_time": "2026-12-22T06Z", "land_cells_covered": 2,
                              "water_mean_before_kg_m2": 167.3, "water_mean_after_kg_m2": 470.0}

    monkeypatch.setattr(ingest, "snow_on_a_mesh", carried)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv(O.ENV, raising=False)
    monkeypatch.delenv(snow_depth.ENV, raising=False)
    return asked


def test_the_land_takes_the_analysis_and_nothing_else_moves(tmp_path, analysis):
    path = write_init(tmp_path / "init.nc")
    before = read(path)
    record, got = O.observed_snow(path, START), read(path)
    np.testing.assert_array_equal(got["snow"][:2], np.float32([940.0, 0.0]))
    np.testing.assert_array_equal(got["snowh"][:2], np.float32([2.9, 0.0]))
    np.testing.assert_array_equal(got["snowc"][:2], [1.0, 0.0])
    for name in got:
        np.testing.assert_array_equal(got[name][2:], before[name][2:])
    assert record["applied"] and record["cells_changed"] == 2 and record["analysis_time"] == "2026-12-22T06Z"
    json.dumps(record, allow_nan=False)


def test_the_analysis_is_asked_for_the_meshs_own_cells(tmp_path, analysis):
    O.observed_snow(write_init(tmp_path / "init.nc"), START)
    (asked,) = analysis
    np.testing.assert_allclose((asked["lat"], asked["lon"]), (LAT, LON))
    assert asked["when"].isoformat() == "2026-12-22T21:00:00+00:00"
    np.testing.assert_allclose(asked["spacing_m"], 3001.1, atol=0.1)          # 7.8 km2 is a 3 km hexagon
    np.testing.assert_array_equal(asked["land"], [True, True, False, False, True])
    # Numbers past a cell's own edges, 0 and one more than there are cells name no neighbour.
    assert [sorted(set(row[row >= 0])) for row in asked["neighbours"]] == [[1], [0, 2], [1], [], []]


@pytest.mark.parametrize("how", ["strict", "off", "mpas"])
def test_left_out_the_start_keeps_every_byte(tmp_path, analysis, monkeypatch, how):
    path = write_init(tmp_path / "init.nc")
    before = path.read_bytes()
    if how == "strict":
        monkeypatch.setattr(numerics, "is_strict", lambda: True)
    else:
        monkeypatch.setenv(O.ENV if how == "off" else snow_depth.ENV, how)
    record = O.observed_snow(path, START)
    assert not record["applied"] and record["reason"] and path.read_bytes() == before and not analysis


def test_an_older_gpuwm_leaves_the_sources_snow_and_says_so(tmp_path, analysis, monkeypatch):
    path = write_init(tmp_path / "init.nc")
    before = path.read_bytes()
    monkeypatch.delattr(ingest, "snow_on_a_mesh")
    record = O.observed_snow(path, START)
    assert not record["applied"] and "installed woof" in record["reason"] and path.read_bytes() == before


def test_an_analysis_that_cannot_be_read_leaves_the_sources_snow(tmp_path, analysis, monkeypatch):
    path = write_init(tmp_path / "init.nc")
    before = path.read_bytes()
    monkeypatch.setattr(ingest, "snow_on_a_mesh", lambda *a, **k: (None, None, {"analysis": "none: no network"}))
    record = O.observed_snow(path, START)
    assert record["reason"] == "none: no network" and not record["applied"] and path.read_bytes() == before


def test_the_density_is_held_to_the_range_ruc_keeps(tmp_path, analysis, monkeypatch):
    """The breakage: snow of 50 kg/m3 from the analysis went into a start; RUC keeps 58.8 to 500."""
    def carried(lat, lon, when, *, spacing_m, land, neighbours, water, depth):
        water, depth = np.array(water, float), np.array(depth, float)
        water[:2], depth[:2] = (50.0, 60.0), (1.0, 0.1)
        return water, depth, {"analysis_time": "2026-12-22T06Z", "land_cells_covered": 2, "analysis": "snodas-conus",
                              "water_mean_before_kg_m2": 1.0, "water_mean_after_kg_m2": 55.0}
    monkeypatch.setattr(ingest, "snow_on_a_mesh", carried)
    path = write_init(tmp_path / "init.nc")
    before = read(path)
    O.observed_snow(path, START)
    got = read(path)
    np.testing.assert_allclose(got["snowh"][:2], [50.0 / 58.8, 60.0 / 500.0], rtol=1e-6)
    np.testing.assert_array_equal(got["snowh"][2:], before["snowh"][2:])
