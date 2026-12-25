"""A start's snow has the depth its source gives it, not its water at one fixed density."""
import json
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import hrrr_intermediate as hi, init_sources as isrc, numerics, snow_depth as S
from woof.hex.wps_intermediate import WpsIntermediateReader

#: Cells: on a source point, half way between two, beside bare ground, and where the source has no snow.
LAT, LON = np.array([40.0, 40.0, 60.0, -40.0]), np.array([260.0, 265.0, 265.0, 100.0])
WATER = np.array([50.0, 40.0, 5.0, 30.0])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)
    monkeypatch.delenv(S.GFS_ENV, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def first_guess(path, *, depth="SNOD", donor=False, derived=None):
    """A global 10 degree source: 50 mm at 100 kg/m3 at 100 W and 30 mm at 300 at 90 W, and 50 mm at 20 at 60 N 100 W."""
    target = hi.LatLonTarget(south=-90.0, west=-180.0, dlat=10.0, dlon=10.0, nx=36, ny=19)
    water, density = np.zeros((19, 36), np.float32), np.full((19, 36), 100.0, np.float32)
    for row, column, mm, rho in ((13, 8, 50.0, 100.0), (13, 9, 30.0, 300.0), (15, 8, 50.0, 20.0)):
        water[row, column], density[row, column] = mm, derived or rho
    words = f"Snow depth, as published ({S.GFS_DONOR})" if donor else "Snow depth, as published"
    records = [("SNOW", "kg m-2", "Water equivalent of accumulated snow", water)]
    if depth:
        records.append((depth, "-", words, density if depth == "SNOW_DEN" else water / density))
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2025-12-10_14:00:00", xfcst=0.0, map_source="TEST", field_name=name, units=units,
                            description=about, level=200100.0, target=target, values=values)
        for name, units, about, values in records))
    return path


def start(path):
    with Dataset(path, "w") as d:
        d.createDimension("Time", None), d.createDimension("nCells", 4)
        for name, values in (("latCell", np.radians(LAT)), ("lonCell", np.radians(LON))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        for name, values in (("snow", WATER), ("snowh", WATER * 5.0 / 1000.0), ("snowc", WATER >= 10.0)):
            d.createVariable(name, "f4", ("Time", "nCells"))[0] = values
    return path


def put(path, **fields):
    with Dataset(path, "r+") as d:
        for name, values in fields.items():
            d[name][0] = values


def read(path):
    with Dataset(path) as d:
        return {name: np.asarray(d[name][0], float) for name in ("snow", "snowh", "snowc")}


@pytest.mark.parametrize("name", ["SNOD", "SNOW_DEN", "SNOWH"])
def test_a_cell_takes_the_density_of_its_sources_snow(tmp_path, name):
    path = start(tmp_path / "init.nc")
    record = S.place_depth(path, first_guess(tmp_path / "met", depth=name))
    got = read(path)
    # 50 mm on a point with 100 kg/m3; 40 mm between it and 30 mm at 300, whose 80 mm lie 60 cm deep.
    np.testing.assert_allclose(got["snowh"][:2], [0.5, 0.040 / (0.080 / 0.6)], rtol=1e-6)
    # Beside bare ground the density is that of the snowy point, held at the least RUC keeps; no snow: 200 as before.
    np.testing.assert_allclose(got["snowh"][2:], [5.0 / 58.8, 0.15], rtol=1e-6)
    np.testing.assert_array_equal(got["snow"], WATER)
    np.testing.assert_array_equal(got["snowc"], WATER >= 10)
    assert (record["cells_with_snow"], record["cells_with_the_sources_density"], record["cells_at_200_kg_m3"],
            record["cells_held_to_the_density_range"]) == (4, 3, 1, 1)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("fields, words", [({"depth": None}, "no depth"),
                                           ({"depth": "SNOWH", "derived": 200.0}, "200 kg/m3"),
                                           ({"depth": "SNOWH", "derived": 250.0}, "250 kg/m3")],
                         ids=["no field", "WPS's 200", "WPS's 250"])
def test_a_source_with_snow_water_only_keeps_200_and_the_receipt_says_so(tmp_path, fields, words):
    path = start(tmp_path / "init.nc")
    before = path.read_bytes()
    record = S.place_depth(path, first_guess(tmp_path / "met", **fields))
    assert path.read_bytes() == before and not record["applied"]
    assert words in record["reason"] and record["depth"] == "the snow water at 200 kg/m3"


@pytest.mark.parametrize("how", ["named", "strict"])
def test_mpas_arithmetic_leaves_every_byte(tmp_path, monkeypatch, how):
    if how == "named":
        monkeypatch.setenv(S.ENV, "mpas")
    else:
        monkeypatch.setattr(numerics, "is_strict", lambda: True)
    path = start(tmp_path / "init.nc")
    before = path.read_bytes()
    record = S.place_depth(path, first_guess(tmp_path / "met", donor=True))
    assert path.read_bytes() == before and record["choice"] == "mpas" and not record["applied"]


def test_no_depth_is_left_where_the_start_has_no_snow_water(tmp_path):
    path = start(tmp_path / "init.nc")
    put(path, snow=np.where(np.arange(4) == 0, 0.0, WATER), snowh=np.full(4, 0.3))
    S.place_depth(path, first_guess(tmp_path / "met"))
    assert read(path)["snowh"][0] == 0 and (read(path)["snowh"][1:] > 0).all()


def test_strict_numerics_gives_way_to_the_name_and_a_wrong_name_is_refused(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.setenv(S.ENV, "source")
    assert S.choice() == ("source", S.ENV)
    monkeypatch.setenv(S.ENV, "hrrr")
    with pytest.raises(ValueError, match="source, mpas"):
        S.choice()


def test_a_donated_gfs_snow_water_is_doubled(tmp_path):
    path = start(tmp_path / "init.nc")
    record = S.place_depth(path, first_guess(tmp_path / "met", donor=True))
    got = read(path)
    np.testing.assert_allclose(got["snow"], 2 * WATER, rtol=1e-6)
    np.testing.assert_allclose(got["snowh"][0], 0.5, rtol=1e-6)        # GFS's own depth: 50 mm as published at 100 kg/m3
    assert got["snowc"].tolist() == [1, 1, 1, 1] and "doubled" in record["snow_water"]


def test_raw_keeps_a_donated_gfs_snow_water_and_its_depth(tmp_path, monkeypatch):
    monkeypatch.setenv(S.GFS_ENV, "raw")
    path = start(tmp_path / "init.nc")
    record = S.place_depth(path, first_guess(tmp_path / "met", donor=True))
    got = read(path)
    np.testing.assert_array_equal(got["snow"], WATER.astype(np.float32))
    np.testing.assert_allclose(got["snowh"][0], 0.5, rtol=1e-6)                        # the published depth, as under wps
    assert record["snow_water"] == "GFS's, as published"
    monkeypatch.setenv(S.GFS_ENV, "half")
    with pytest.raises(ValueError, match="wps, raw"):
        S.gfs_convention()


def water_of(met):
    with WpsIntermediateReader(met) as reader:
        return {field.field: np.array(field.values) for field in reader.iter_fields()}


def test_raw_takes_back_the_decoders_doubling_and_nothing_else(tmp_path, monkeypatch):
    met = first_guess(tmp_path / "met", depth="SNOWH", derived=200.0)
    before, old = met.read_bytes(), water_of(met)
    did, did_not = ([{"rule": "snow_water_equivalent_doubling", "applied": applied}] for applied in (True, False))
    # Under wps the doubling stays, on sea ice too where the file has no land mask to find it by.
    assert S.keep_published(met, did_not) is None and "doubled" in S.keep_published(met, did)["sea_ice"]
    monkeypatch.setenv(S.GFS_ENV, "raw")
    assert S.keep_published(met, did_not) is None and met.read_bytes() == before
    assert S.keep_published(met, did)["fields"] == 2
    new = water_of(met)
    assert all(np.array_equal(new[name], old[name] / 2) for name in ("SNOW", "SNOWH"))
    S.scale_snow(met, 2.0, ("SNOW", "SNOWH"))
    assert met.read_bytes() == before


GFS_ICE = json.loads((Path(__file__).parent / "fixtures/gfs_sea_ice_snow_20240521T12.json").read_text(encoding="utf-8"))


def gfs_ice(path, *, times=1.0, donor=False):
    """GFS's own snow of 21 May 2024 12Z from Baffin Bay to the Greenland Sea, its water ``times`` the published one."""
    water, depth, land = (np.asarray(GFS_ICE[name], np.float32) for name in ("water", "depth", "land"))
    target = hi.LatLonTarget(south=GFS_ICE["south"], west=GFS_ICE["west"], dlat=1.0, dlon=1.0, nx=water.shape[1], ny=water.shape[0])
    words = f"Snow depth, as published ({S.GFS_DONOR})" if donor else "Snow depth, as published"
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2024-05-21_12:00:00", xfcst=0.0, map_source="TEST", field_name=name, units=units,
                            description=about, level=200100.0, target=target, values=values)
        for name, units, about, values in (("SNOW", "kg m-2", "Water equivalent", np.float32(times) * water),
                                           ("SNOD", "m", words, depth), ("LANDSEA", "proportion", "Land mask", land))))
    lat, lon = np.meshgrid(GFS_ICE["south"] + np.arange(water.shape[0]), GFS_ICE["west"] + np.arange(water.shape[1]), indexing="ij")
    return path, *(a.reshape(-1).astype(float) for a in (lat, lon, water, depth, land))


def cells_of(path, lat, lon, water, land):
    with Dataset(path, "w") as d:
        d.createDimension("Time", None), d.createDimension("nCells", lat.size)
        for name, values in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("landmask", "i4", ("nCells",))[:] = land
        for name, values in (("snow", water), ("snowh", water * 5.0 / 1000.0), ("snowc", water >= 10.0)):
            d.createVariable(name, "f4", ("Time", "nCells"))[0] = values
    return path


@pytest.mark.parametrize("route", ["plain", "donor"])
def test_gfs_snow_on_sea_ice_keeps_gfss_water_and_depth(tmp_path, route):
    """THE BREAKAGE (22 Dec 2026): twice GFS's water on all sea ice, at 500 kg/m3: 181 mm for 90.5 in the Arctic of that day."""
    donor = route == "donor"
    met, lat, lon, water, depth, land = gfs_ice(tmp_path / "met", times=1.0 if donor else 2.0, donor=donor)
    if not donor:
        did = [{"rule": "snow_water_equivalent_doubling", "applied": True}]
        assert S.keep_published(met, did) == {"convention": "wps", "sea_ice": "as published"}
    path = cells_of(tmp_path / "init.nc", lat, lon, water if donor else water_of(met)["SNOW"].T.reshape(-1), land)
    S.place_depth(path, met)
    snowy = (water > 1) & (depth > 0.01) & (lon > lon.min()) & (lon < lon.max())     # the window's edge has points on one side
    got, ice, ground = read(path), snowy & (land < 0.5), snowy & (land > 0.5)
    assert ice.sum() > 100 and ground.sum() > 100
    # GFS's ice model holds its snow at 330 kg/m3, which is how the file itself says that this water is not half of it.
    assert np.median(water[ice] / depth[ice]) == pytest.approx(330, rel=0.01)
    np.testing.assert_allclose(got["snow"][ice], water[ice], rtol=1e-6)
    np.testing.assert_allclose(got["snowh"][ice], depth[ice], rtol=0.02)
    np.testing.assert_allclose(got["snow"][ground], 2 * water[ground], rtol=1e-6)


@pytest.mark.parametrize("how", ["strict", "mpas"])
def test_mpass_own_snow_keeps_the_doubling_on_sea_ice(tmp_path, monkeypatch, how):
    monkeypatch.setattr(numerics, "is_strict", lambda: how == "strict")
    if how == "mpas":
        monkeypatch.setenv(S.ENV, "mpas")
    met = gfs_ice(tmp_path / "met", times=2.0)[0]
    before = met.read_bytes()
    assert S.keep_published(met, [{"rule": "snow_water_equivalent_doubling", "applied": True}]) is None
    assert met.read_bytes() == before


def composed(folder, own, *lenders):
    """What woof's composition leaves beside its frames: the source's own table and the records of its lenders."""
    folder.mkdir(parents=True)
    (folder / "frames.json").write_text(json.dumps({"frames": [{"header": {"source_id": own}}]}))
    records = [{"source_id": name, "fields": ["soil_temperature", "snow_water_equivalent"], "alignment": {"status": status}}
               for name, status in lenders]
    (folder / "composition.json").write_text(json.dumps({"contributing_sources": records}))
    return folder


GFS, LENDER, IFS = "ncep-gfs-pgrb2-0p25-canonical-pressure", "earth2-gfs-physical-analysis-donor", "earth2-ifs-donor"


@pytest.mark.parametrize("own, lenders, times", [
    (GFS, (), 2), ("ncep-hafs-pressure-grib2", ((LENDER, "PASS"),), 2), ("ncep-rrfs", (), 1), (GFS, ((IFS, "PASS"),), 1),
    ("earth2-model", ((LENDER, "UNPUBLISHED"), (IFS, "PASS")), 1)])
def test_gpuwms_export_gets_gfss_snow_water_doubled_and_no_other(tmp_path, monkeypatch, own, lenders, times):
    """HAFS, GFS with a storm merge, and the AI models on GFS's land: woof writes that water as published."""
    import hashlib
    from woof.hex import packaged_export as E
    folder = composed(tmp_path / "work" / "composed", own, *lenders)
    for convention in ("wps", "raw"):
        monkeypatch.setenv(S.GFS_ENV, convention)
        met = first_guess(tmp_path / convention)
        before, old = met.read_bytes(), water_of(met)
        command = ["engine", "wps", "--frameset", str(folder.parent / "merged"), "--contract", "table", "--out", str(met)]
        printed = "progress\n" + json.dumps({"output": {"sha256": "as written", "bytes": len(before)}}) + "\n"
        receipt, new, want = E.settle_snow(command, printed), water_of(met), times if convention == "wps" else 1
        assert np.array_equal(new["SNOW"], old["SNOW"] * want) and np.array_equal(new["SNOD"], old["SNOD"])
        assert (met.read_bytes() == before) == (want == 1)
        if times == 1:
            assert receipt == printed
            continue
        receipt = json.loads(receipt.splitlines()[-1])
        assert receipt["gfs_snow_water"]["doubled"] is (convention == "wps")
        assert receipt["output"] == {"sha256": hashlib.sha256(met.read_bytes()).hexdigest(), "bytes": len(before)}


def test_gpuwms_export_of_gfss_snow_is_doubled_on_land_and_not_on_sea_ice(tmp_path):
    met, _, _, water, _, land = gfs_ice(tmp_path / "met")
    done = S.double_exported(met, composed(tmp_path / "composed", "ncep-gfs-pgrb2-0p25-canonical-pressure"))
    assert done["doubled"] is True and done["sea_ice"] == "as published"
    np.testing.assert_allclose(water_of(met)["SNOW"].T.reshape(-1), np.where(land < 0.5, 1.0, 2.0) * water, rtol=1e-6)


def test_both_engines_name_the_same_tables_and_words():
    placement = pytest.importorskip("woof.ingest.snow_placement")
    if not hasattr(placement, "GFS_SNOW_WATER_TABLES"):
        pytest.skip("this woof does not name the tables (before 3.0.19)")
    assert S.GFS_TABLES == placement.GFS_SNOW_WATER_TABLES
    for word in S.GFS_CONVENTIONS:
        assert placement.gfs_snow_factor(GFS, convention=word) == (2.0 if word == "wps" else 1.0)


def test_keyless_era5_takes_its_density_from_the_same_store(tmp_path, monkeypatch):
    """The file that woof fetches from the public store holds ERA5's snow water and no density."""
    row = next(row for row in isrc.load_table()["sources"] if row["id"] == "era5")
    met = first_guess(tmp_path / "met", depth=None)
    before, wanted = met.read_bytes(), 100.0 + np.arange(19 * 36).reshape(19, 36) / 4

    def store(valid, names, out):
        assert (valid, names) == ("hour", ["snow_density"])
        with Dataset(out, "w") as data:                           # north to south from 0 E, as the store has it
            data.createDimension("time", 1), data.createDimension("latitude", 19), data.createDimension("longitude", 36)
            data.createVariable("latitude", "f8", ("latitude",))[:] = np.arange(90.0, -91.0, -10.0)
            data.createVariable("longitude", "f8", ("longitude",))[:] = np.arange(0.0, 360.0, 10.0)
            data.createVariable("SNOW_DEN", "f4", ("time", "latitude", "longitude"))[0] = np.roll(wanted, -18, axis=1)[::-1]
        return out

    assert S.add_stored_density({"decode": {}}, met, "hour", tmp_path) is None
    with pytest.raises(isrc.InitSourceRefusal, match="not a store this build reads"):
        isrc.validate_row({**row, "decode": {**row["decode"], "snow_density": "elsewhere"}})
    monkeypatch.setenv(S.ENV, "mpas")
    assert S.add_stored_density(row, met, "hour", tmp_path, fetch=store)["applied"] is False and met.read_bytes() == before
    monkeypatch.delenv(S.ENV)
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    assert "WOOF_OFFLINE" in S.add_stored_density(row, met, "hour", tmp_path)["reason"] and met.read_bytes() == before
    assert S.add_stored_density(row, met, "hour", tmp_path, fetch=store)["applied"] is True
    assert met.read_bytes()[:len(before)] == before
    found = S.source_snow(met)
    assert found["depth"][8, 13] == pytest.approx(50.0 / wanted[13, 8]) and found["depth"][9, 13] == pytest.approx(30.0 / wanted[13, 9])


def test_gpuwms_export_gets_the_rows_it_lacks(tmp_path):
    """RRFS, its ensemble, ICON and GEM HRDPS: woof decodes the depth, and its field table has no row for it or for the ice thickness."""
    import subprocess
    from pathlib import Path
    from woof.hex import packaged_export as E
    woof = pytest.importorskip("woof")
    table = Path(woof.__file__).parent / "authorities" / "wps-intermediate-fields.v1.json"
    old = json.loads(table.read_text(encoding="utf-8"))["bindings"]
    given = E.table_with_depth(table, tmp_path / "work")
    new = json.loads(given.read_text(encoding="utf-8"))["bindings"]
    assert [row for row in new if row not in old] == ([] if given == table else [E.SNOW_DEPTH, E.ICE_THICKNESS])
    assert E.table_with_depth(given, tmp_path / "again") == given
    command = ["python", "-c", "import sys; print(sys.argv[2])", "--contract", str(table)]
    command[0] = __import__("sys").executable
    ran = E._Subprocess(subprocess, tmp_path / "work").run(command, capture_output=True, text=True)
    assert ran.stdout.strip() == command[-1] == str(given)


def test_the_decode_tables_hand_the_published_depth_over_beside_what_the_start_programs_read():
    """SNOD of GFS and GEFS, the snow density of ECMWF, and the depth that comes with a donated GFS snow water. No table
    turns a published depth into SNOWH, which NOAA's start program reads: its own arithmetic stays comparable."""
    table = lambda name: [[cell.strip() for cell in line.split("|")] for line in
                          (isrc.VTABLE_ROOT / "vtables" / name).read_text(encoding="utf-8").splitlines() if line.count("|") > 9]
    codes = lambda name, field: [row[7:10] for row in table(name) if row[4] == field]
    for name in ("Vtable.GFS-hydrometeors.rw", "Vtable.GFS-rrfs", "Vtable.ECMWF-OD.rw", "Vtable.ECMWF-AIFS-ENS.rw"):
        assert codes(name, "SNOD") == [["0", "1", "11"]] and ["0", "1", "11"] not in codes(name, "SNOWH")
    assert codes("Vtable.ECMWF-OD.rw", "SNOW_DEN") == codes("Vtable.ERA5.rw", "SNOW_DEN") == [["0", "1", "61"]]
    for name in ("Vtable.ECMWF-OD.rw", "Vtable.ECMWF-AIFS-ENS.rw"):
        assert [S.GFS_DONOR in row[6] for row in table(name) if row[4] == "SNOD"] == [True]


def test_the_hrrr_first_guess_carries_the_depth_beside_the_water():
    surface = hi.source_row("hrrr").surface
    assert surface["SNOWH"][0] == "SNOD" and surface["SNOWH"][3] == surface["SNOW"][3]
    assert hi._field_spec("SNOWH", *surface["SNOWH"])["transform"] == "nonnegative"
