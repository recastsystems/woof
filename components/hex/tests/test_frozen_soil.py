"""A start's frozen soil, where HRRR, RRFS or RAP gave it too cold (woof/hex/frozen_soil.py)."""
import inspect
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import frozen_soil as F, hrrr_intermediate as hi, init_door, numerics
from woof.hex.mpasphys.rrfs import cold_start_rrfs

pytest.importorskip("woof.ingest.frozen_soil", reason="the installed woof has no table of sources with too cold frozen soil")

RUC_M = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.00, 1.60, 3.00])
NOAH_M = np.array([0.05, 0.25, 0.70, 1.50])
#: Manhattan, Kansas, HRRR 15 Dec 2025 00Z (C); the thermometers had +1.6, +3.6 and +4.3 at 5, 10 and 20 cm.
RUC_C = np.array([-7.0, -6.6, -4.4, -3.5, 1.9, 6.0, 8.9, 11.0, 11.8])
NOAH_C = np.array([-4.2, -1.5, 6.7, 10.7])
#: Cells: bare ground, half a metre of snow, warm ground, water, sea ice, land ice, and Alaska.
CELLS = ("bare", "snow", "warm", "water", "sea ice", "land ice", "alaska")


@pytest.fixture(autouse=True)
def asked(monkeypatch):
    monkeypatch.setenv(F.ENV, "repaired")
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def first_guess(path, label="NCEP HRRR Model", name="SOILT000"):
    target = hi.LatLonTarget(south=38.0, west=-96.0, dlat=1.0, dlon=1.0, nx=3, ny=3)
    path.write_bytes(hi.wps_record_bytes(hdate="2025-12-15_00:00:00", xfcst=0.0, map_source=label, field_name=name, units="K",
                                         description="soil", level=200100.0, target=target, values=np.full((3, 3), 270.0)))
    return path


def start(path, depths=RUC_M, column=RUC_C):
    n = len(CELLS)
    soil = np.repeat(273.15 + column[None, :], n, axis=0).astype(np.float32)
    soil[CELLS.index("warm")] = 280.0
    with Dataset(path, "w") as d:
        d.createDimension("Time", None), d.createDimension("nCells", n), d.createDimension("nSoilLevels", len(depths))
        rows = {"latCell": np.radians([39.0] * (n - 1) + [65.0]), "lonCell": np.radians([265.0] * (n - 1) + [210.0]),
                "landmask": [1, 1, 1, 0, 1, 1, 1], "isltyp": [8, 8, 8, 14, 16, 16, 8]}
        for name, values in rows.items():
            d.createVariable(name, "f8" if name.endswith("Cell") else "i4", ("nCells",))[:] = values
        for name, values in {"snowh": [0, 0.5, 0, 0, 0, 0, 0], "seaice": [0, 0, 0, 0, 1, 0, 0]}.items():
            d.createVariable(name, "f4", ("Time", "nCells"))[0] = values
        d.createVariable("zs", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.repeat(depths[None], n, axis=0)
        for name, values in {"tslb": soil, "smois": np.full_like(soil, 0.25), "sh2o": np.zeros_like(soil)}.items():
            d.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[0] = values
    return path


def soil(path, name="tslb"):
    with Dataset(path) as d:
        return np.asarray(d[name][0], np.float64) - (273.15 if name == "tslb" else 0.0)


@pytest.mark.parametrize("depths, column", [(RUC_M, RUC_C), (NOAH_M, NOAH_C)], ids=["RUC's levels", "Noah's layers"])
def test_frozen_soil_comes_nearer_to_freezing_and_nothing_else_changes(tmp_path, depths, column):
    path = start(tmp_path / "init.nc", depths, column)
    old, water = soil(path), soil(path, "smois")
    record = F.repair(path, first_guess(tmp_path / "met"))
    new = soil(path)
    line = column[0] + 50.0 * (depths - depths[0])  # 0.5 C for each cm under the first level
    wanted = np.where(column < 0, np.maximum(column, np.minimum(0.2 * column, line)), column)
    np.testing.assert_allclose(new[:2], np.repeat(wanted[None], 2, axis=0), atol=1e-4)  # bare ground and snow alike
    np.testing.assert_array_equal(new[:, 0], old[:, 0])  # the first level stays
    np.testing.assert_array_equal(new[:, column >= 0], old[:, column >= 0])
    np.testing.assert_array_equal(new[2:], old[2:])      # warm ground, water, sea ice, land ice, Alaska
    np.testing.assert_array_equal(soil(path, "smois"), water)
    assert (record["row"], record["cells"], record["applied"]) == ("hrrr", 2, True)
    assert "asked for by WOOF_HEX_FROZEN_SOIL" in F.spoken(record)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("how", ["default", "named", "strict", "another source"])
def test_the_source_keeps_its_soil(tmp_path, monkeypatch, how):
    if how == "default":
        monkeypatch.delenv(F.ENV)
    if how == "named":
        monkeypatch.setenv(F.ENV, "published")
    if how == "strict":
        monkeypatch.setattr(numerics, "is_strict", lambda: True)
    path = start(tmp_path / "init.nc")
    before = path.read_bytes()
    label = "NCEP GFS Analysis" if how == "another source" else "NCEP HRRR Model"
    record = F.repair(path, first_guess(tmp_path / "met", label, "ST000010"))
    assert path.read_bytes() == before and not record["applied"] and F.spoken(record) is None
    assert ("no row" in record["reason"]) if how == "another source" else record["choice"] == "published"


def test_a_wrong_word_is_refused(monkeypatch):
    monkeypatch.setenv(F.ENV, "warm")
    with pytest.raises(ValueError, match="warm"):
        F.choice()


def test_soil_laid_over_a_start_is_repaired_where_it_was_laid(tmp_path):
    path = start(tmp_path / "init.nc")
    old = soil(path)
    with Dataset(path, "r+") as d:
        d.set_auto_mask(False)
        record = F.repair_carried(d, "rrfs", np.arange(len(CELLS)) == 0)
    assert record["cells"] == 1 and record["row"] == "rrfs"
    np.testing.assert_array_equal(soil(path)[1:], old[1:])
    assert soil(path)[0, 3] == pytest.approx(RUC_C[0] + 5.0, abs=1e-4)


def test_every_start_program_calls_it():
    for text, call in ((inspect.getsource(init_door), "    frozen_receipt = _frozen_soil(out, met)"),
                       (inspect.getsource(cold_start_rrfs), "    frozen = _frozen_soil(out, Path(met))")):
        lines = text.splitlines()
        laid = [k for k, line in enumerate(lines) if "= _snow_depth(out, met, density)" in line]
        # after the source's snow, the snow analysis that takes its place over the US and the temperature of high ground
        assert laid and all("= _observed_snow(out, " in lines[k + 1] and "= _ridge_temperature(out, " in lines[k + 2]
                            and lines[k + 3].startswith(call) for k in laid)
