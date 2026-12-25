"""A start's sea ice has the thickness its source gives it, not 1 m everywhere."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import arwen_land_statics as A, hrrr_intermediate as hi, ice_thickness as T, init_sources as isrc, numerics

#: Cells: on an ice point, half way from it to open water, on a land point's ice, and on water without ice.
LAT, LON, ICE = np.array([70.0, 70.0, 70.0, 0.0]), np.array([260.0, 265.0, 240.0, 100.0]), np.array([1.0, 0.4, 0.9, 0.0])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def first_guess(path, *, thick=0.25, fraction=True):
    """A global 10 degree source: ice of ``thick`` m at 70 N 100 W, open water round it, and 3 m on land at 120 W."""
    target = hi.LatLonTarget(south=-90.0, west=-180.0, dlat=10.0, dlon=10.0, nx=36, ny=19)
    metres, land = np.zeros((19, 36), np.float32), np.zeros((19, 36), np.float32)
    metres[16, 8], metres[16, 6], land[16, 5:7] = thick or 0.0, 3.0, 1.0
    records = [("LANDSEA", "proprtn", land)]
    records += [("SEAICE", "proprtn", (metres > 0).astype(np.float32))] if fraction else []
    records += [("ICETK", "m", metres)] if thick else []
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2025-12-22_12:00:00", xfcst=0.0, map_source="TEST", field_name=name, units=units,
                            description=name, level=200100.0, target=target, values=values)
        for name, units, values in records))
    return path


def start(path, ice=ICE):
    with Dataset(path, "w") as d:
        d.createDimension("Time", None), d.createDimension("nCells", 4)
        for name, values in (("latCell", np.radians(LAT)), ("lonCell", np.radians(LON))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("xice", "f4", ("Time", "nCells"))[0] = ice
    return path


def test_a_cell_takes_the_mean_of_the_ice_round_it(tmp_path):
    path = start(tmp_path / "init.nc")
    record = T.place_thickness(path, first_guess(tmp_path / "met"))
    with Dataset(path) as d:
        np.testing.assert_allclose(d["ice_thickness"][0], [0.25, 0.25, 0.0, 0.0], rtol=1e-6)
        assert d["ice_thickness"].dimensions == ("Time", "nCells") and d["ice_thickness"].units == "m"
    assert (record["applied"], record["cells_with_sea_ice"], record["cells_with_the_sources_thickness"],
            record["mean_thickness_m"], record["from"]) == (True, 3, 2, 0.25, "the source")
    json.dumps(record, allow_nan=False)


def test_the_thickness_comes_with_the_fraction(tmp_path):
    """ECMWF's rows borrow the fraction of the GFS analysis, and with it the thickness of that ice."""
    path, own = start(tmp_path / "init.nc"), first_guess(tmp_path / "own", thick=2.0)
    record = T.place_thickness(path, own, first_guess(tmp_path / "lent", thick=0.5))
    assert record["mean_thickness_m"] == 0.5 and record["from"] == "the analysis that lends the ice fraction"
    assert T.place_thickness(path, own, first_guess(tmp_path / "skin", thick=0.5, fraction=False))["mean_thickness_m"] == 2.0


@pytest.mark.parametrize("why", ["no field", "no ice", "strict"])
def test_a_start_that_takes_none_keeps_every_byte(tmp_path, monkeypatch, why):
    path = start(tmp_path / "init.nc", ICE * (why != "no ice"))
    before = path.read_bytes()
    if why == "strict":
        monkeypatch.setattr(numerics, "is_strict", lambda: True)
    record = T.place_thickness(path, first_guess(tmp_path / "met", thick=None if why == "no field" else 0.25))
    assert path.read_bytes() == before and not record["applied"]
    assert {"no field": "no sea-ice thickness", "no ice": "no sea ice", "strict": "strict"}[why] in record["reason"]


def test_every_source_that_publishes_the_thickness_hands_it_over():
    """GFS, GEFS, CFS and both ICONs with their own ice, ECMWF's and the AI models' rows with GFS's: the decode table of
    the ice fraction reads the thickness, and the same request or file set brings it."""
    table = json.loads((isrc.VTABLE_ROOT / "init-sources.v1.json").read_text(encoding="utf-8"))["sources"]
    rows = {row["id"]: row for row in table if "decode" in row}
    codes = lambda name: {cells[4].strip(): [cell.strip() for cell in cells[7:10]] for cells in
                          (line.split("|") for line in (isrc.VTABLE_ROOT / name).read_text(encoding="utf-8").splitlines())
                          if len(cells) > 10}
    for name in ("gfs", "gfs-gdex", "gfs-rrfs", "gefs", "cfs", "icon", "icon-d2",
                 "ifs", "ifs-gfs-top", "ifs-0p1", "ifs-ens", "aifs", "aifs-ifs-soil", "aifs-ens",
                 "aifs-ens-ifs-soil"):
        row = rows[name]
        read = codes((row.get("surface_input") or row["decode"])["vtable"])
        assert (read["SEAICE"], read["ICETK"]) == (["10", "2", "0"], ["10", "2", "1"]), name
        products = json.dumps(row["products"])
        whole = "index" not in row["products"][0] and "remap" not in row        # the file is taken as it is
        assert "ICETK" in products or "_H_ICE.grib2" in products or whole, name


def test_the_seam_starts_its_ice_at_the_thickness_and_says_so(monkeypatch):
    seeded = []
    seaice = types.ModuleType("woof.ocean.seaice")
    seaice.STATE = ("ice_volume",)
    seaice.start_thickness = lambda source, shape, cfg: (np.where(source > 0, source, np.float32(1)), source > 0)
    seaice.cold_seed_in_place = lambda fields, cfg, absent: seeded.append(sorted(absent))
    ocean = types.ModuleType("woof.ocean")
    ocean.seaice = seaice
    import woof                                                               # (WOOF) holds woof.hex as well: its ocean alone is stood in
    monkeypatch.setattr(woof, "ocean", ocean, raising=False)
    for name, module in (("woof.ocean", ocean), ("woof.ocean.seaice", seaice)):
        monkeypatch.setitem(sys.modules, name, module)

    def seam(**fields):
        fields = {name: np.asarray([value], np.float32) for name, value in fields.items()}
        return types.SimpleNamespace(_driver=types.SimpleNamespace(fields=fields, ruc_params=None),
                                     _cfg=types.SimpleNamespace(seaice_initial_thickness=1.0))

    values = {"ice_thickness": np.array([0.25, 0.0, 0.0], np.float32)}
    ice = seam(tsk=[250, 260, 280], ice_volume=[1, 0.5, 0], ice_thickness=[1, 1, 1])
    receipt = A.bind(ice, values)["ice_thickness"]
    np.testing.assert_array_equal(ice._driver.fields["ice_thickness"], [[0.25, 1.0, 1.0]])
    assert seeded == [["ice_volume"]] and receipt == {"engine_fill": [1.0, 1.0], "cells": 1, "start": [0.25, 0.25]}
    assert "ice_thickness" not in A.bind(seam(tsk=[250, 260, 280]), values)     # no ice model in this seam
    del seaice.start_thickness                                                  # an engine before 3.0.20
    assert "ice_thickness" not in A.bind(ice, values) and len(seeded) == 1


@pytest.mark.parametrize("engine", ("3.0.20", "earlier, no line", "woof raises"))
def test_gpuwms_own_line_is_held_while_the_seam_is_built(monkeypatch, engine):
    seaice = types.ModuleType("woof.ocean.seaice")
    said = {"another mesh"}
    if engine != "earlier, no line":
        seaice._SAID = said
    ocean = types.ModuleType("woof.ocean")
    ocean.seaice = seaice
    import woof                                                               # (WOOF) holds woof.hex as well: its ocean alone is stood in
    monkeypatch.setattr(woof, "ocean", ocean, raising=False)
    for name, module in (("woof.ocean", ocean), ("woof.ocean.seaice", seaice)):
        monkeypatch.setitem(sys.modules, name, module)
    if engine == "earlier, no line":
        with T.engine_line_held() as owed:
            pass
        assert owed == [] and not hasattr(seaice, "_SAID")
        return
    try:
        with T.engine_line_held() as owed:
            assert "another mesh" in seaice._SAID and owed == []            # printed before: nothing owed
            assert "this mesh" in seaice._SAID and "this mesh" in seaice._SAID
            if engine == "woof raises":
                raise RuntimeError
    except RuntimeError:
        pass
    assert owed == ["this mesh"] and seaice._SAID is said and said == {"another mesh", "this mesh"}


def test_the_line_names_the_ice_the_run_has(monkeypatch, capsys):
    pytest.importorskip("woof.hex.mpasphys.seaice_v842")                        # with the real woof, before its stand-in
    seaice = types.ModuleType("woof.ocean.seaice")
    seaice.start_thickness = lambda source, shape, cfg: (np.where(source > 0, source, np.float32(1)), source > 0)
    seaice.activation_line = lambda columns, cfg, *, thickness_given, mean=None, without=0: (columns, mean, without)
    ocean = types.ModuleType("woof.ocean")
    ocean.seaice = seaice
    import woof                                                               # (WOOF) holds woof.hex as well: its ocean alone is stood in
    monkeypatch.setattr(woof, "ocean", ocean, raising=False)
    for name, module in (("woof.ocean", ocean), ("woof.ocean.seaice", seaice)):
        monkeypatch.setitem(sys.modules, name, module)
    ocean_mode = ["prescribed"]
    monkeypatch.setattr("woof.hex.ocean_mixed_layer.mode", lambda: ocean_mode[0])
    fields = {name: np.asarray([value], np.float32) for name, value in
              dict(tsk=[250, 260, 280, 260], xice=[1, 0.5, 0, 1], lakemask=[0, 0, 0, 1], ice_volume=[1, 1, 0, 0]).items()}
    seam = types.SimpleNamespace(_cfg=None, _driver=types.SimpleNamespace(
        fields=fields, noahmp_params=types.SimpleNamespace(xice_threshold=0.02)))
    values = {"ice_thickness": np.array([0.25, 0, 0, 2], np.float32)}
    assert T.say_ice([], seam, values) is None and capsys.readouterr().out == ""
    assert T.say_ice(["mesh"], seam, values) == (2, 0.25, 1)
    assert T.say_ice(["mesh"], seam, {}) == (2, None, 0)
    del fields["ice_volume"]                                                    # MPAS's ice in the place of woof's
    line = T.say_ice(["mesh"], seam, values)
    assert line.startswith("sea ice: 3 columns run MPAS's sea-ice model") and "3 m thick" in line
    ocean_mode[0] = "pwp"
    assert "ocean model holds the ice" in T.say_ice(["mesh"], seam, values)
