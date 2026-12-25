"""A start's ice has the temperatures its source has down the ice, where a RUC model publishes them."""
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import hrrr_intermediate as hi, ice_column as C, numerics
from woof.hex.soil_handover import RUC_DEPTHS_M, RUC_NAMES

#: Cells: on an ice point, half way from it to a stale lake, on land, and on open water.
LAT, LON, ICE = np.array([70.0, 70.0, 70.0, 0.0]), np.array([260.0, 265.0, 240.0, 100.0]), np.array([1.0, 1.0, 0.0, 0.0])
#: A line in depth, so that every land model's own depths have a known answer.
COLUMN = 262.0 + 3.0 * RUC_DEPTHS_M


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def first_guess(path, *, names=RUC_NAMES, frozen=True):
    """A global 10 degree source: ice at 70 N 100 W, and at 90 W a lake that holds the ground of the summer before."""
    target = hi.LatLonTarget(south=-90.0, west=-180.0, dlat=10.0, dlon=10.0, nx=36, ny=19)
    ice, records = np.zeros((19, 36), np.float32), []
    ice[16, 8:10] = 1.0
    for (warm, wet), kelvin in zip(names, COLUMN):
        values = np.full((19, 36), 285.0, np.float32)
        values[16, 8], values[16, 9] = kelvin if frozen else 280.0, 300.0
        records += [(warm, "K", values), (wet, "m3 m-3", np.ones((19, 36), np.float32))]
    records += [("SEAICE", "proprtn", ice), ("LANDSEA", "proprtn", np.zeros((19, 36), np.float32))]
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2026-02-03_00:00:00", xfcst=0.0, map_source="NCEP HRRR Model", field_name=name,
                            units=units, description=name, level=200100.0, target=target, values=values)
        for name, units, values in records))
    return path


def start(path, levels=9):
    with Dataset(path, "w") as d:
        d.createDimension("Time", None), d.createDimension("nCells", 4), d.createDimension("nSoilLevels", levels)
        for name, values in (("latCell", np.radians(LAT)), ("lonCell", np.radians(LON))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("seaice", "f4", ("Time", "nCells"))[0] = ICE
        d.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[0] = 270.0
        if levels == 9:
            d.createVariable("zs", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.broadcast_to(RUC_DEPTHS_M, (4, 9))
    return path


POINTS = tuple((f"ST{round(z * 100):03d}{round(z * 100):03d}", f"SM{round(z * 100):03d}{round(z * 100):03d}") for z in RUC_DEPTHS_M)


@pytest.mark.parametrize("names", (RUC_NAMES, POINTS))
@pytest.mark.parametrize("levels, depths", ((9, RUC_DEPTHS_M), (4, np.array([0.375, 1.125, 1.875, 2.625]))))
def test_the_ice_takes_the_sources_column_at_the_land_models_depths(tmp_path, names, levels, depths):
    path = start(tmp_path / "init.nc", levels)
    record = C.place_column(path, first_guess(tmp_path / "met", names=names))
    with Dataset(path) as d:
        got = np.asarray(d["tslb"][0])
    want = 262.0 + 3.0 * depths
    # The cell beside the lake takes the ice and none of the lake's summer.
    np.testing.assert_allclose(got[:2], np.broadcast_to(want, (2, levels)), atol=1e-3)
    assert (got[2:] == 270.0).all()
    assert record["applied"] and (record["ice_cells"], record["cells_with_the_sources_column"]) == (2, 2)
    json.dumps(record, allow_nan=False)


def test_a_start_keeps_its_line_where_there_is_no_such_column(tmp_path, monkeypatch):
    path, layers = start(tmp_path / "init.nc"), (("ST000010", "SM000010"), ("ST010040", "SM010040"),
                                                 ("ST040100", "SM040100"), ("ST100200", "SM100200"))
    for met, reason in ((first_guess(tmp_path / "gfs", names=layers), "RUC's levels"),
                        (first_guess(tmp_path / "warm", frozen=False), "frozen at every level")):
        record = C.place_column(path, met)
        assert not record["applied"] and reason in record["reason"]
    good = first_guess(tmp_path / "met")
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert "strict" in C.place_column(path, good)["reason"]
    with Dataset(path) as d:
        assert (np.asarray(d["tslb"][0]) == 270.0).all()
