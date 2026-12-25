"""The Great Lakes of a start take the day's observed ice and water temperature, as woof's do."""
from __future__ import annotations

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import lake_analysis, numerics

START = "2026-02-10_12:00:00"


def write_init(path, levels=4):
    """Six cells: on Lake Erie the source has ice, ice, open water, open water; one shore land cell; one lake outside."""
    lat = np.array([42.0, 42.05, 42.1, 42.15, 41.5, 35.0])
    lon = np.array([278.5, 278.6, 278.7, 278.8, 278.5, 262.0])
    ice = np.array([0.9, 0.5, 0.0, 0.0, 0.0, 0.0])
    land = np.array([0, 0, 0, 0, 1, 0])
    frozen = ice > 0
    skin = np.where(frozen, 262.0, 276.0)
    fields = dict(xice=ice, seaice=frozen * 1.0, landmask=land, skintemp=skin, sst=np.where(frozen, 271.4, 276.0),
                  tmn=np.where(frozen, 271.4, 276.0), t2m=np.full(6, 265.0), snow=frozen * 12.0, snowh=frozen * 0.1,
                  snowc=frozen * 1.0, xland=np.where(frozen | (land == 1), 1.0, 2.0), snoalb=np.where(frozen, 0.75, 0.08),
                  vegfra=np.zeros(6), ivgtyp=np.where(frozen, 15, np.where(land == 1, 12, 21)),
                  isltyp=np.where(frozen, 16, np.where(land == 1, 6, 14)))
    with Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("nCells", 6), ("nSoilLevels", levels)):
            ds.createDimension(name, size)
        ds.mminlu = "MODIFIED_IGBP_MODIS_NOAH"
        phi, lam = np.radians(lat), np.radians(lon)
        for name, value in (("latCell", phi), ("lonCell", lam), ("xCell", np.cos(phi) * np.cos(lam)),
                            ("yCell", np.cos(phi) * np.sin(lam)), ("zCell", np.sin(phi))):
            ds.createVariable(name, "f8", ("nCells",))[:] = value
        for name, value in fields.items():
            kind = "i4" if name in ("ivgtyp", "isltyp", "landmask") else "f4"
            axes = ("nCells",) if kind == "i4" else ("Time", "nCells")
            ds.createVariable(name, kind, axes)[...] = value if kind == "i4" else value[None]
        for name, value in (("tslb", skin), ("smois", np.where(land == 1, 0.3, 1.0)), ("sh2o", np.where(frozen, 0.0, 1.0))):
            ds.createVariable(name, "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.repeat(value[None, :, None], levels, 2)
    return path


def read(path, name):
    with Dataset(path) as ds:
        data = np.asarray(ds[name][:])
    return data[0] if data.shape[0] == 1 else data


@pytest.fixture
def analysis(monkeypatch):
    """The analysis: water 273.5, 273.6, 274.0, 275.0 K and ice 0.95, 0.0, 0.8, 0.0 on the four Erie cells."""
    from woof.ingest import lake_state
    asked = []

    def load(source, when, lat, lon, **_):
        asked.append((source, when, np.round(lat, 2).tolist()))
        water = np.array([273.5, 273.6, 274.0, 275.0])[:lat.size]
        return ({"water_temperature": water, "ice_fraction": np.array([0.95, 0.0, 0.8, 0.0])[:lat.size]},
                {"source": "glsea", "status": "bound", "records": [], "errors": []})

    monkeypatch.setattr(lake_state, "load_state", load)
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.delenv(lake_analysis.ENV, raising=False)
    return asked


@pytest.mark.parametrize("levels", [4, 9])
def test_the_great_lakes_take_the_observed_ice_and_water(tmp_path, analysis, levels):
    init = write_init(tmp_path / "init.nc", levels)
    record = lake_analysis.observed_lakes(init, START)
    assert analysis[0][0] == "auto" and analysis[0][1].isoformat() == "2026-02-10T12:00:00+00:00"
    assert analysis[0][2] == [42.0, 42.05, 42.1, 42.15]                        # neither land nor a lake outside the box
    assert (record["cells"], record["cells_given_ice"], record["cells_opened"]) == (4, 1, 1)
    assert np.allclose(read(init, "xice"), [0.95, 0, 0.8, 0, 0, 0])
    assert np.allclose(read(init, "seaice"), [1, 0, 1, 0, 0, 0])
    # an opened cell is water like the open cells beside it; one that froze is the init's ice column
    assert read(init, "ivgtyp").tolist() == [15, 21, 15, 21, 12, 21]
    assert read(init, "isltyp").tolist() == [16, 14, 16, 14, 6, 14]
    assert read(init, "xland").tolist() == [1, 2, 1, 2, 1, 2]
    assert np.allclose(read(init, "skintemp"), [262.0, 273.6, 0.8 * 265.0 + 0.2 * 274.0, 275.0, 276.0, 276.0])
    assert np.allclose(read(init, "sst"), [273.5, 273.6, 274.0, 275.0, 276.0, 276.0])
    assert np.allclose(read(init, "snow"), [12, 0, 0, 0, 0, 0])
    soil = read(init, "tslb")
    assert np.allclose(soil[1], 273.6) and np.all(np.diff(soil[2]) > 0) and soil[2, -1] < 271.4
    assert np.allclose(read(init, "sh2o")[:, 0], [0, 1, 0, 1, 1, 1])
    assert np.allclose(soil[4:], 276.0)


@pytest.mark.parametrize("case", ["strict", "off"])
def test_strict_numerics_and_the_switch_keep_the_driving_models_lakes(tmp_path, analysis, monkeypatch, case):
    init = write_init(tmp_path / "init.nc")
    before = init.read_bytes()
    if case == "strict":
        monkeypatch.setattr(numerics, "_mode", "strict")
    else:
        monkeypatch.setenv(lake_analysis.ENV, "off")
    assert lake_analysis.observed_lakes(init, START)["applied"] is False
    assert init.read_bytes() == before and not analysis


def test_a_start_whose_analysis_cannot_be_read_keeps_its_lakes_and_says_so(tmp_path, analysis, monkeypatch, capsys):
    from woof.ingest import lake_state
    init = write_init(tmp_path / "init.nc")
    before = init.read_bytes()
    monkeypatch.setattr(lake_state, "load_state", lambda *a, **k: ({}, {"status": "forcing_fallback",
                                                                        "errors": ["ice_fraction: no route"]}))
    record = lake_analysis.observed_lakes(init, START)
    assert record["applied"] is False and init.read_bytes() == before
    assert "the Great Lakes keep the driving model's ice and temperature: ice_fraction: no route" in capsys.readouterr().err


def test_an_analysis_without_ice_keeps_the_driving_models_ice(tmp_path, analysis, monkeypatch):
    from woof.ingest import lake_state
    init = write_init(tmp_path / "init.nc")
    monkeypatch.setattr(lake_state, "load_state", lambda s, w, lat, lon, **k: (
        {"water_temperature": np.full(lat.size, 274.5)}, {"source": "glsea", "errors": ["ice_fraction: none posted"]}))
    record = lake_analysis.observed_lakes(init, START)
    assert record["cells_given_ice"] == record["cells_opened"] == 0
    assert np.allclose(read(init, "xice"), [0.9, 0.5, 0, 0, 0, 0])
    assert np.allclose(read(init, "skintemp"), [262.0, 262.0, 274.5, 274.5, 276.0, 276.0])


@pytest.mark.parametrize("ice_too", [True, False])
def test_open_water_with_the_ice_class_and_no_ice_share_becomes_water_whole(tmp_path, analysis, monkeypatch, ice_too):
    """THE BREAKAGE THIS PREVENTS: a start gives water under 271.4 K the ice class at an ice share of 0; the observed 275 K
    then lay under a snowy ice surface."""
    from woof.ingest import lake_state
    init = write_init(tmp_path / "init.nc")
    surface = dict(xland=1.0, ivgtyp=15, isltyp=16, snoalb=0.75, seaice=1.0, snow=30.0, snowh=0.67, snowc=1.0, sh2o=0.0,
                   skintemp=265.0, tslb=268.0, tmn=271.4, sst=271.4)
    with Dataset(init, "r+") as ds:                                       # cell 3 on the lake, cell 5 on a lake outside
        for name, value in surface.items():
            data = ds[name][:]
            data[(slice(None), [3, 5]) if data.shape[0] == 1 else [3, 5]] = value
            ds[name][:] = data
    outside = {name: read(init, name)[5].copy() for name in (*surface, "xice", "smois", "vegfra")}
    if not ice_too:
        monkeypatch.setattr(lake_state, "load_state", lambda s, w, lat, lon, **k: (
            {"water_temperature": np.full(lat.size, 275.0)}, {"source": "glsea", "errors": ["ice_fraction: none posted"]}))
    record = lake_analysis.observed_lakes(init, START)
    assert record["cells_opened_by_class"] == 1
    water = dict(xland=2.0, ivgtyp=21, isltyp=14, snoalb=0.08, seaice=0.0, snow=0.0, snowh=0.0, snowc=0.0, sh2o=1.0, smois=1.0,
                 xice=0.0, vegfra=0.0, skintemp=275.0, tslb=275.0, tmn=275.0, sst=275.0)
    for name, value in water.items():
        assert np.allclose(read(init, name)[3], value), name
    for name, value in outside.items():
        assert np.array_equal(read(init, name)[5], value), name


def test_an_iced_cell_that_had_only_the_class_gets_the_whole_ice_column(tmp_path, analysis):
    init = write_init(tmp_path / "init.nc")
    plain = write_init(tmp_path / "plain.nc")
    with Dataset(init, "r+") as ds:                                       # cell 2: the analysis has ice 0.8
        ds["xland"][0, 2], ds["ivgtyp"][2], ds["isltyp"][2], ds["seaice"][0, 2] = 1.0, 15, 16, 1.0
    for path in (init, plain):
        assert lake_analysis.observed_lakes(path, START)["cells_given_ice"] == 1
    for name in ("xland", "ivgtyp", "isltyp", "xice", "seaice", "skintemp", "tslb", "tmn", "snoalb", "sh2o"):
        assert np.array_equal(read(init, name)[2], read(plain, name)[2]), name
