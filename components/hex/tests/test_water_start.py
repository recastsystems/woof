"""Open water of a start takes a water temperature on both physics routes and from every source.

THE BREAKAGES THIS PREVENTS (woof hex 0.7.13): an `hrrrv5` start gave water beside land part of the land's afternoon
heat (274 open-water cells above 306 K over the southeast, 10 Dec 2026 18Z, 3 km); a start from ICON skipped the lake
rule for want of soil names it could read; a start from HRRR kept that model's own warm reservoirs all run.
"""
from datetime import datetime
import inspect

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

from woof.hex import numerics  # noqa: E402
from woof.hex.hrrr_intermediate import LatLonTarget, write_intermediate  # noqa: E402
from woof.hex.mpasphys.rrfs import cold_start_rrfs  # noqa: E402
from woof.hex.water_start import SMALL_LAKE_KM2, inland_water_pass  # noqa: E402

NOON = "2026-12-10_18:00:00"
COAST = LatLonTarget(south=20.0, west=-85.0, dlat=0.25, dlon=0.25, nx=40, ny=30)
BOX = LatLonTarget(south=32.0, west=-100.0, dlat=0.03, dlon=0.03, nx=200, ny=160)


def _write(path, target, values, source="NCEP GFS"):
    records = [dict(field=name, units="", description="", level=200100.0, values=np.asarray(v, np.float32))
               for name, v in values.items()]
    write_intermediate(path, records, valid_time=datetime(2026, 12, 10, 18), forecast_hour=0.0, map_source=source,
                       target=target)
    return path


def _init(path, cells, temperature):
    """Open water at ``cells`` [(lat, lon)], all at ``temperature``, and one land and one ice cell at the first place."""
    places = [*cells, cells[0], cells[0]]
    n = len(places)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n)
        ds.createDimension("nSoilLevels", 9)
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians([c[0] for c in places])
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians([c[1] % 360.0 for c in places])
        ds.createVariable("landmask", "i4", ("nCells",))[:] = [0] * len(cells) + [1, 0]
        ds.createVariable("xice", "f4", ("Time", "nCells"))[:] = np.array([[0.0] * (n - 1) + [0.9]], np.float32)
        skin = np.full((1, n), temperature, np.float32)
        for name in ("skintemp", "sst", "tmn"):
            ds.createVariable(name, "f4", ("Time", "nCells"))[:] = skin
        ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.repeat(skin[..., None], 9, axis=2)
    return path


def _water(path, count):
    with netCDF4.Dataset(path) as ds:
        got = {name: np.asarray(ds[name][0]) for name in ("skintemp", "sst", "tmn", "tslb")}
    for name in ("sst", "tmn"):
        assert np.array_equal(got[name], got["skintemp"])
    assert np.array_equal(got["tslb"], np.repeat(got["skintemp"][:, None], 9, axis=1))
    return got["skintemp"][:count], got["skintemp"][count:]


def _coast():
    lat, lon = COAST.mesh()
    land = lon < -80.0   # a straight coast; the land is hot in the afternoon
    return land, {"LANDSEA": land.astype(float), "SKINTEMP": np.where(land, 314.0, 299.0 + 0.1 * (lat - 20.0)),
                  "ST000010": np.where(land, 303.0, 0.0), "ST010040": np.where(land, 299.0, 0.0)}


def test_the_rrfs_suites_give_coastal_water_the_seas_temperature(tmp_path, monkeypatch):
    _, fields = _coast()
    met = _write(tmp_path / "MET:2026-12-10_18", COAST, fields)
    # between the last land and the first sea point; just off it; open sea; a lake inland with no source water near
    cells = [(24.1, -80.1), (24.1, -79.95), (24.1, -77.0), (24.1, -83.0)]
    init = _init(tmp_path / "init.nc", cells, 307.5)
    strict = init.read_bytes()
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert cold_start_rrfs._open_water(init, met, NOON)["applied"] is False and init.read_bytes() == strict
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setenv("WOOF_HEX_SNOW_MAP", "off")
    record = cold_start_rrfs._open_water(init, met, NOON)
    water, rest = _water(init, 4)
    assert record["applied"] and record["cells_masked"] == 2 and record["cells_without_source_water"] == 1
    assert np.allclose(water[:2], 299.41, atol=0.03)   # was 307.5; the sea there is 299.4 K
    assert water[2] == np.float32(307.5)               # open sea: no land near, the worker's own value
    assert water[3] == pytest.approx(301.0, abs=1e-3)  # the soil rule
    assert np.all(rest == np.float32(307.5))           # land and ice untouched


@pytest.mark.parametrize("mask", [True, False])
def test_a_source_water_point_with_the_lands_heat_is_left_out(tmp_path, mask):
    """GFS's own file, 10 Dec 2026: water points beside an island at 306 to 311 K in a sea of 299 K."""
    lat, lon = COAST.mesh()
    land, fields = _coast()
    hot = (lon == -80.0) & (abs(lat - 24.0) < 0.6)
    fields["SKINTEMP"] = np.where(hot, 309.0, fields["SKINTEMP"])
    met = _write(tmp_path / "MET:2026-12-10_18", COAST, fields)
    init = _init(tmp_path / "init.nc", [(24.1, -79.95), (22.1, -79.95)], 306.5)
    record = inland_water_pass(init, met, {"applied": True}, mask=mask)
    water, _ = _water(init, 2)
    assert water[0] == pytest.approx(299.41, abs=0.05)
    assert record["cells_masked"] == (2 if mask else 1)
    assert mask or water[1] == np.float32(306.5)   # no such point near: the engine's own masked value stays


def test_an_icon_start_gives_a_lake_the_soil_temperature(tmp_path):
    land, fields = _coast()
    nodes = {"SOILT001": 312.0, "SOILT002": 309.0, "SOILT006": 303.0, "SOILT018": 299.0, "SOILT054": 295.0}
    fields = {"LANDSEA": fields["LANDSEA"], "SKINTEMP": fields["SKINTEMP"],
              **{name: np.where(land, value, 0.0) for name, value in nodes.items()}}   # ICON writes 0 at sea
    met = _write(tmp_path / "MET:2026-12-10_18", COAST, fields, source="DWD ICON")
    init = _init(tmp_path / "init.nc", [(24.1, -83.0), (24.1, -77.0)], 299.4)
    record = inland_water_pass(init, met, {"applied": True})
    water, _ = _water(init, 2)
    at5, at25 = 309.0 + (303.0 - 309.0) * 0.75, 299.0 + (295.0 - 299.0) * 7.0 / 36.0
    assert record["applied"] and water[0] == pytest.approx(0.5 * (at5 + at25), abs=0.01)
    assert water[1] == np.float32(299.4)


def test_a_hrrr_start_moves_a_small_reservoir_half_way_to_the_soil_and_keeps_a_large_lake(tmp_path):
    lat, lon = BOX.mesh()
    small = (abs(lat - 33.5) < 0.08) & (abs(lon + 98.0) < 0.10)
    large = (abs(lat - 35.0) < 0.35) & (abs(lon + 96.0) < 0.35)
    sea = lat < 32.3
    water = small | large | sea
    skin = np.where(small, 294.0, np.where(large, 290.0, np.where(sea, 297.0, 280.0)))
    nodes = {0: 279.0, 1: 280.0, 4: 283.0, 10: 286.0, 30: 288.0, 60: 289.0}
    fields = {"LANDSEA": (~water).astype(float), "SKINTEMP": skin,
              **{f"SOILT{cm:03d}": np.where(water, skin, t) for cm, t in nodes.items()}}
    met = _write(tmp_path / "MET:2026-12-10_18", BOX, fields, source="NCEP HRRR Model")
    cells = [(33.5, -98.0), (35.0, -96.0), (32.1, -97.0), (34.2, -99.0)]
    init = _init(tmp_path / "init.nc", cells, 294.0)
    record = inland_water_pass(init, met, {"applied": True})
    got, _ = _water(init, 4)
    soil = 0.5 * ((283.0 + 3.0 / 6.0) + (286.0 + 2.0 * 0.75))
    assert record["small_lakes"] == 1 and SMALL_LAKE_KM2 >= 300.0
    assert got[0] == pytest.approx(0.5 * (294.0 + soil), abs=0.02)      # HRRR's own 294.0 before
    assert np.all(got[1:3] == np.float32(294.0))        # a large lake and the sea keep the engine's value away from land
    assert got[3] == pytest.approx(soil, abs=0.02)      # no HRRR water near


def test_a_hrrr_start_on_four_soil_layers_moves_the_same_reservoir(tmp_path):
    """The default regional suite reads HRRR's soil as Noah's four layers, not as RUC's nodes."""
    lat, lon = BOX.mesh()
    small = (abs(lat - 33.5) < 0.08) & (abs(lon + 98.0) < 0.10)
    skin = np.where(small, 284.4, 296.0)
    fields = {"LANDSEA": (~small).astype(float), "SKINTEMP": skin, "ST000010": np.where(small, skin, 297.0),
              "ST010040": np.where(small, skin, 295.0)}
    cells = [(33.5, -98.0), (34.2, -99.0)]
    for source, lake in (("NCEP HRRR Model", 0.5 * (284.4 + 296.0)), ("NCEP GFS", 284.4)):
        met = _write(tmp_path / f"MET-{source[5:8]}", BOX, fields, source=source)
        init = _init(tmp_path / f"init-{source[5:8]}.nc", cells, 284.4)
        record = inland_water_pass(init, met, {"applied": True})
        got, _ = _water(init, 2)
        assert got[0] == pytest.approx(lake, abs=0.02) and got[1] == pytest.approx(296.0, abs=0.02)
        assert ("small_lakes" in record) == (source == "NCEP HRRR Model")


def test_a_source_without_shallow_soil_says_so_in_one_plain_line(tmp_path, capsys):
    _, fields = _coast()
    met = _write(tmp_path / "MET:2026-12-10_18", COAST, {k: fields[k] for k in ("LANDSEA", "SKINTEMP")})
    init = _init(tmp_path / "init.nc", [(24.1, -83.0)], 299.4)
    assert inland_water_pass(init, met, {"applied": True})["applied"] is False
    said = capsys.readouterr().err.strip().splitlines()
    assert len(said) == 1 and "the source publishes no shallow soil temperature" in said[0] and "ST0000" not in said[0]


def _sea_beside_hot_land():
    """An afternoon in May: the skin of the sea points beside the land is part land, the file's SST is the sea."""
    lat, lon = COAST.mesh()
    land, fields = _coast()
    fields["SKINTEMP"] = np.where(~land & (lon < -79.7), 302.5, fields["SKINTEMP"])
    fields["SST"] = np.where(land, -1.0e30, 298.2)
    return fields


@pytest.mark.parametrize("mask", [True, False])
def test_the_files_own_sea_temperature_reaches_the_sea_on_both_routes(tmp_path, mask):
    """THE BREAKAGE (ERA5 and AIFS starts, 23 Dec 2026): the SST of the file was never read and the sea began at the skin."""
    met = _write(tmp_path / "MET:2026-05-16_17", COAST, _sea_beside_hot_land(), source="ECMWF")
    init = _init(tmp_path / "init.nc", [(24.1, -80.1), (24.1, -79.95), (24.1, -77.0), (24.1, -83.0)], 302.5)
    record = inland_water_pass(init, met, {"applied": True}, mask=mask)
    water, rest = _water(init, 4)
    assert np.allclose(water[:3], 298.2, atol=1e-3), water      # the shore and the open sea
    assert water[3] == pytest.approx(301.0, abs=1e-3)           # a lake with no sea near keeps the soil rule
    assert record["cells_on_the_sources_sst"] == 3 and np.all(rest == np.float32(302.5))


def test_a_sea_record_that_only_repeats_the_skin_changes_nothing(tmp_path):
    """Some model files hold the skin a second time under the name SST."""
    _, fields = _coast()
    got = []
    for name, extra in (("plain", {}), ("twice", {"SST": fields["SKINTEMP"]})):
        met = _write(tmp_path / f"MET-{name}", COAST, {**fields, **extra})
        init = _init(tmp_path / f"{name}.nc", [(24.1, -80.1), (24.1, -79.95), (24.1, -77.0)], 307.5)
        assert "cells_on_the_sources_sst" not in inland_water_pass(init, met, {"applied": True}, mask=True)
        got.append(_water(init, 3)[0])
    assert np.array_equal(*got) and got[0][2] == np.float32(307.5)


def test_the_sea_of_a_named_surface_file_stays(tmp_path, monkeypatch):
    """THE BREAKAGE: --sfc-met gave the sea its temperature, and the step after it laid the first guess's skin over it
    along every coast."""
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    lat, lon = COAST.mesh()
    _, fields = _coast()
    met = _write(tmp_path / "MET:2026-12-10_18", COAST, fields)
    sfc = _write(tmp_path / "SST:2026-12-10_18", COAST, {"LANDSEA": fields["LANDSEA"], "SST": np.full(lat.shape, 296.0)})
    ice = _write(tmp_path / "ICE:2026-12-10_18", COAST, {"LANDSEA": fields["LANDSEA"], "SEAICE": np.zeros(lat.shape)})
    cells = [(24.1, -80.1), (24.1, -77.0), (24.1, -83.0)]
    for name, shore in ((sfc, 296.0), (ice, 299.41), (None, 299.41)):
        init = _init(tmp_path / "init.nc", cells, 296.0)
        cold_start_rrfs._open_water(init, met, NOON, name)
        water, _ = _water(init, 3)
        assert water[0] == pytest.approx(shore, abs=0.03) and water[1] == np.float32(296.0)
        assert water[2] == pytest.approx(301.0, abs=1e-3)       # the lake: no water of that file near


def test_every_start_route_runs_the_pass():
    for door in (cold_start_rrfs.run_rrfs_init, cold_start_rrfs.init_on_template):
        assert "_open_water(out, Path(met), " in inspect.getsource(door)
    route = inspect.getsource(cold_start_rrfs.run_rrfs_init)
    assert '_open_water(out, Path(met), arguments.start_time, getattr(arguments, "sfc_met", None))' in route


LAKES = [(47.0, -95.0), (48.0, -92.0), (47.5, -98.0), (42.0, -99.0), (46.2, -94.0)]


def _frozen_or_not(path):
    """Five lakes no source point stands for: three that the start program took for ice (the last with a share of 0, as
    programs up to 3.0.20 left it), and two it left open."""
    ice = np.array([1, 0, 1, 1, 1])
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", 5)
        ds.createDimension("nSoilLevels", 9)
        for name, values in (("latCell", np.radians([c[0] for c in LAKES])), ("lonCell", np.radians([c[1] % 360 for c in LAKES])),
                             ("xCell", np.arange(5.0)), ("yCell", np.zeros(5)), ("zCell", np.zeros(5))):
            ds.createVariable(name, "f8", ("nCells",))[:] = values
        for name, values in (("landmask", np.zeros(5)), ("ivgtyp", np.where(ice, 15, 21)), ("isltyp", np.where(ice, 16, 14))):
            ds.createVariable(name, "i4", ("nCells",))[:] = values
        for name, values in (("xice", [1, 0, 1, 1, 0]), ("seaice", ice), ("xland", np.where(ice, 1.0, 2.0)), ("snow", 5.0 * ice),
                             ("skintemp", np.where(ice, 262.0, 274.0)), ("sst", np.where(ice, 262.0, 274.0)), ("tmn", np.full(5, 271.4)),
                             ("t2m", np.full(5, 268.0))):
            ds.createVariable(name, "f4", ("Time", "nCells"))[:] = np.asarray(values, np.float32)[None]
        ds.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[:] = np.full((1, 5, 9), 265.0, np.float32)
    return path


def _cold_land(path, soil):
    """A quarter-degree source with no water at all, its skin at 262 K and the soil under the northern lakes at ``soil``."""
    target = LatLonTarget(south=38.0, west=-105.0, dlat=0.25, dlon=0.25, nx=70, ny=60)
    lat, _ = target.mesh()
    ground = np.where(lat > 45.0, soil, 271.0)
    return _write(path, target, {"LANDSEA": np.ones_like(lat), "SKINTEMP": np.full(lat.shape, 262.0),
                                 "ST000010": ground, "ST010040": ground}, source="AIFS")


def test_the_days_map_says_which_small_lakes_are_frozen(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (AIFS, 23 Dec 2026 00Z): 4,658 of 6,795 small lakes began as ice from the night's cold
    ground beside them, five times as many as in HRRR, and stayed ice all run."""
    import gzip

    from woof.hex import seen_snow as S

    row = S.MAPS["ims"]
    j, i = S.map_cell(row, np.array([c[0] for c in LAKES]), np.array([c[1] for c in LAKES]))
    classes = np.full((row["cells"], row["cells"]), row["snow"], np.uint8)
    classes[j[0] + 8: j[0] + 11, i[0]] = row["water"]   # 32 km from the first lake: open
    classes[j[1], i[1]] = row["ice"]                    # the second itself: frozen
    classes[j[2], i[2] + 5] = row["ice"]                # near the third: frozen
    classes[j[4], i[4]] = row["ice"]                    # the fifth, whose ice had no share
    classes[j[3] - 40: j[3] + 40, i[3] + 60: i[3] + 200] = row["water"]   # 240 km from the fourth, and no lake: a sea
    raw = gzip.compress(b"\n".join(bytes(line + ord("0")) for line in classes))
    asked = []
    monkeypatch.setattr(S, "fetch_map", lambda row, valid: (asked.append(valid), (raw, "https://example.invalid/map"))[1])
    init, met = _frozen_or_not(tmp_path / "init.nc"), _cold_land(tmp_path / "MET:2026-12-10_18", 276.0)
    record = inland_water_pass(init, met, {"applied": True}, start_time=NOON)["small_lake_ice"]
    assert asked == [datetime(2026, 12, 10, 18)]
    assert (record["lakes"], record["seen_on_the_map"], record["frozen"], record["opened"], record["given_ice"]) == (5, 4, 4, 1, 2)
    with netCDF4.Dataset(init) as ds:
        got = {name: np.asarray(ds[name][0] if ds[name].ndim > 1 else ds[name][:]) for name in ds.variables}
    assert list(got["xice"]) == [0, 1, 1, 1, 1] and list(got["seaice"]) == [0, 1, 1, 1, 1]
    assert list(got["xland"]) == [2, 1, 1, 1, 1] and list(got["snow"][:3]) == [0, 0, 5]
    # Open: the water a lake follows, never under freezing. The third keeps every word of the start program's ice.
    assert got["skintemp"][0] == got["sst"][0] == pytest.approx(276.0) and got["skintemp"][2] == 262.0
    assert np.all(got["tslb"][2] == 265.0) and got["skintemp"][1] == 268.0


@pytest.mark.parametrize("tells_ice, sea, opened", [(False, False, 1), (True, False, 0), (False, True, 0)])
def test_a_lake_the_source_holds_without_a_word_on_its_ice_takes_the_maps_word(tmp_path, monkeypatch, tells_ice, sea, opened):
    """THE BREAKAGE THIS PREVENTS (AIFS, 22 Dec 2026 00Z): Mille Lacs is one water point of AIFS with a skin of 270.6 K; the
    start program made ice of it, and AIFS publishes no ice at all. The map had open water. A source that does publish ice
    keeps its own, and so does water with a sea nearer than any lake."""
    import gzip

    from woof.hex import seen_snow as S

    row = S.MAPS["ims"]
    j, i = S.map_cell(row, np.array([c[0] for c in LAKES]), np.array([c[1] for c in LAKES]))
    classes = np.full((row["cells"], row["cells"]), row["snow"], np.uint8)
    classes[j[0] + 8: j[0] + 11, i[0]] = row["water"]
    if sea:
        classes[j[0] - 60: j[0] - 4, i[0] - 40: i[0] + 40] = row["water"]
    raw = gzip.compress(b"\n".join(bytes(line + ord("0")) for line in classes))
    monkeypatch.setattr(S, "fetch_map", lambda row, valid: (raw, "https://example.invalid/map"))
    target = LatLonTarget(south=38.0, west=-105.0, dlat=0.25, dlon=0.25, nx=70, ny=60)
    lat, lon = target.mesh()
    near = np.hypot(lat - LAKES[0][0], lon - LAKES[0][1]) < 0.2
    fields = {"LANDSEA": np.where(near, 0.0, 1.0), "SKINTEMP": np.full(lat.shape, 262.0), "ST000010": np.full(lat.shape, 265.0),
              "ST010040": np.full(lat.shape, 265.0), **({"SEAICE": np.zeros(lat.shape)} if tells_ice else {})}
    init, met = _frozen_or_not(tmp_path / "init.nc"), _write(tmp_path / "MET:2026-12-10_18", target, fields, source="AIFS")
    record = inland_water_pass(init, met, {"applied": True}, mask=True, start_time=NOON)["small_lake_ice"]
    assert record["lakes"] == 4 and record.get("lakes_the_source_holds", {"opened": 0})["opened"] == opened
    with netCDF4.Dataset(init) as ds:
        assert np.asarray(ds["xice"][0])[0] == 1 - opened and np.asarray(ds["xland"][0])[0] == 1 + opened
        assert np.asarray(ds["skintemp"][0])[0] == pytest.approx(273.15 if opened else 262.0)


@pytest.mark.parametrize("own, mean, air, day, asked, ice", [
    (255.0, 255.0, 268.0, True, True, 1), (255.0, 255.0, 268.0, False, True, 0),
    (272.15, 272.15, 268.0, True, True, 1), (272.15, 272.15, 268.0, False, True, 0),   # -1 C under cold air
    (277.0, 262.0, 268.0, True, False, 0),      # 4 C, its mean with the frozen ground round it under the bound
    (271.6, 274.0, 279.0, True, False, 0),      # -1.5 C in July
    (255.0, 255.0, 268.0, None, True, 1), (272.15, 268.0, 268.0, None, True, 0), (277.0, 262.0, 268.0, None, False, 0)])
def test_a_lake_of_hrrr_starts_as_it_does_in_arwen(tmp_path, monkeypatch, capsys, own, mean, air, day, asked, ice):
    """THE BREAKAGES THIS PREVENTS: lakes of HRRR Alaska at 250 to 271 K with no word of ice began as water of 273.15 K in
    air of 245 K (20 Dec 2026 12Z), and lakes HRRR has above 0 C began as ice, because the file's skin there is a mean with the
    cold land's (10 Dec 2025 14Z, Lake Superior). NOAA's map (``day``: ice, water, no map) is asked only of a lake that is below
    freezing without ice."""
    from pathlib import Path

    from woof.ingest import lake_ice as L

    seen = L.ObservedLakeIce(L.load_lake_ice_sources()[0], Path("ims.asc.gz"), "0" * 64, datetime(2026, 12, 10), "")
    masks = []

    def decide(observation, lat, lon, mask, *, dx_m):
        masks.append((np.array(mask), np.array(lat)))
        return L.LakeIceDecision(np.array(mask) & day, {"provider": "ims-1km", "file": "ims.asc.gz", "analysis_valid_time": "x",
                                                          "frozen_cells": int((mask & day).sum())})

    monkeypatch.setattr(L, "acquire_observed_lake_ice", lambda *_, **__: (None, ["no line"]) if day is None else (seen, []))
    monkeypatch.setattr(L, "decide_lake_ice", decide)
    target = LatLonTarget(south=38.0, west=-105.0, dlat=0.1, dlon=0.1, nx=175, ny=150)
    lat, lon = target.mesh()
    lake = np.hypot(lat - LAKES[1][0], lon - LAKES[1][1]) < 0.12
    fields = {"LANDSEA": np.where(lake, 0.0, 1.0), "SKINTEMP": np.where(lake, mean, 250.0), "SEAICE": np.zeros(lat.shape),
              "LAKESKIN": np.where(lake, own, 250.0), "ST000010": np.full(lat.shape, 276.0), "ST010040": np.full(lat.shape, 276.0)}
    init, met = _frozen_or_not(tmp_path / "init.nc"), _write(tmp_path / "MET:2026-12-10_18", target, fields,
                                                             source="NCEP HRRR Model")
    with netCDF4.Dataset(init, "r+") as ds:
        ds["t2m"][0, 1] = air
    inland_water_pass(init, met, {"applied": True}, start_time=NOON)
    with netCDF4.Dataset(init) as ds:
        assert (np.asarray(ds["xice"][0])[1], np.asarray(ds["xland"][0])[1]) == (ice, 2 - ice)
        assert (np.asarray(ds["skintemp"][0])[1] < 271.4) == bool(ice)
    if day is not None:
        assert (48.0 in masks[0][1][masks[0][0]].round(6)) == asked
    said = [line for line in capsys.readouterr().err.splitlines() if "lake ice" in line]
    assert len(said) == 1 and "lake_ice =" not in said[0] and ("is missing: " in said[0]) == (day is None)
    # ArWen's own call on the same lake.
    one = lambda value: np.full((1, 1), value, np.float32)  # noqa: E731
    there, _, _ = L.resolve_lake_ice_provider(L.OWN_ICE, datetime(2026, 12, 10, 18), where="x").freeze(
        {"XICE": one(0.0), "T2": one(air)}, one(own), lat=one(48.0), lon=one(-92.0), lake_mask=np.ones((1, 1), bool), dx_m=3000.0,
        where="domain 1")
    assert there["XICE"][0, 0] == ice


@pytest.mark.parametrize("switch", ["WOOF_HEX_SNOW_MAP=off", "WOOF_OFFLINE=1"])
def test_no_map_is_fetched_for_hrrrs_lakes_when_the_user_says_so(tmp_path, monkeypatch, capsys, switch):
    from woof.ingest import lake_ice as L

    monkeypatch.setenv(*switch.split("="))
    monkeypatch.setenv("WOOF_SURFACE_OBS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(L, "urlopen", lambda *_, **__: pytest.fail("the map was asked for"))
    target = LatLonTarget(south=38.0, west=-105.0, dlat=0.1, dlon=0.1, nx=175, ny=150)
    lat, _ = target.mesh()
    ground = np.where(lat > 47.2, 270.0, 276.0)
    init = _frozen_or_not(tmp_path / "init.nc")
    met = _write(tmp_path / "MET:2026-12-10_18", target, {"LANDSEA": np.ones(lat.shape), "SKINTEMP": np.full(lat.shape, 262.0),
                 "SEAICE": np.zeros(lat.shape), "ST000010": ground, "ST010040": ground}, source="NCEP HRRR Model")
    record = inland_water_pass(init, met, {"applied": True}, start_time=NOON)["small_lake_ice"]
    assert switch.split("=")[0] in record["day"]["fallback"] and record["frozen"] == record["day"]["frozen_cells"] == 2
    with netCDF4.Dataset(init) as ds:       # the lakes HRRR does not hold, by the ground round them
        assert list(np.asarray(ds["xice"][0])) == [0, 1, 1, 0, 0]
    assert capsys.readouterr().err.count("or the ground round a lake it does not hold is frozen") == 1


@pytest.mark.parametrize("soil, frozen", [(275.0, 0), (270.0, 1)])
def test_without_a_map_a_lake_is_frozen_where_the_ground_is(tmp_path, monkeypatch, capsys, soil, frozen):
    from woof.hex import seen_snow as S

    def none(row, valid):
        raise OSError("no line")

    monkeypatch.setattr(S, "fetch_map", none)
    init, met = _frozen_or_not(tmp_path / "init.nc"), _cold_land(tmp_path / "MET:2026-12-10_18", soil)
    record = inland_water_pass(init, met, {"applied": True}, start_time=NOON)["small_lake_ice"]
    assert "no line" in record["reason"] and "could not be read" in capsys.readouterr().err
    with netCDF4.Dataset(init) as ds:
        assert list(np.asarray(ds["xice"][0])) == [frozen, frozen, frozen, 1, frozen]
        assert np.asarray(ds["skintemp"][0])[0] == (262.0 if frozen else pytest.approx(275.0))


def test_a_lake_the_map_opens_keeps_the_water_of_a_named_surface_file(tmp_path, monkeypatch):
    """Both words on one lake: the map says that it is open, the surface file how warm. THE BREAKAGE: a lake opened by the map
    took the temperature of the ground beside it, over the one the user had named."""
    import gzip

    from woof.hex import seen_snow as S

    row = S.MAPS["ims"]
    j, i = S.map_cell(row, np.array([c[0] for c in LAKES]), np.array([c[1] for c in LAKES]))
    classes = np.full((row["cells"], row["cells"]), row["snow"], np.uint8)
    classes[j[0] + 8: j[0] + 11, i[0]] = row["water"]
    raw = gzip.compress(b"\n".join(bytes(line + ord("0")) for line in classes))
    monkeypatch.setattr(S, "fetch_map", lambda row, valid: (raw, "https://example.invalid/map"))
    target = LatLonTarget(south=38.0, west=-105.0, dlat=0.25, dlon=0.25, nx=70, ny=60)
    lat, lon = target.mesh()
    near = np.hypot(lat - LAKES[0][0], lon - LAKES[0][1]) < 0.2
    sfc = _write(tmp_path / "SST:2026-12-10_18", target, {"LANDSEA": np.where(near, 0.0, 1.0), "SST": np.full(lat.shape, 279.0)})
    met = _cold_land(tmp_path / "MET:2026-12-10_18", 276.0)
    for name, warm in ((sfc, 279.0), (None, 276.0)):
        init = _frozen_or_not(tmp_path / "init.nc")
        with netCDF4.Dataset(init, "r+") as ds:
            ds["sst"][0, 0] = 279.0        # the start program's, from the file
        record = inland_water_pass(init, met, {"applied": True}, start_time=NOON, sfc_met=name)
        assert record["small_lake_ice"]["opened"] and record.get("cells_on_the_surface_file", 0) == (name is not None)
        with netCDF4.Dataset(init) as ds:
            assert float(ds["skintemp"][0, 0]) == float(ds["sst"][0, 0]) == pytest.approx(warm)
