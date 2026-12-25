"""A start from an ECMWF source keeps a glacier point's snow and cold ground out of the valleys round it."""
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from woof.hex import hrrr_intermediate as hi, snow_placement as P

LAYERS = ("000007", "007028", "028100", "100289")
DEPTHS = {4: [0.05, 0.25, 0.7, 1.5], 9: [0.0, 0.01, 0.04, 0.1, 0.3, 0.6, 1.0, 1.6, 3.0]}
#: Cells (height m, ice, land): a valley, half way up, the glacier's height, land ice in the valley, a lake; all in the
#: middle of the four points, whose average snow is a quarter of the glacier's.
CELLS = [(1000.0, 0, 1), (2500.0, 0, 1), (3000.0, 0, 1), (1000.0, 1, 1), (1000.0, 0, 0)]


def first_guess(path, *, glacier_mm, bare_soil_c=16.0, clear_mm=0.0, depths_m=None, leave_out=(), twice=(), about="snow by height fixture"):
    """A 3 by 3 source whose points at 46-46.25 N, 7.5-7.75 E are one glacier (3000 m) and three bare ones (2000 m)."""
    target = hi.LatLonTarget(south=46.0, west=7.5, dlat=0.25, dlon=0.25, nx=3, ny=3)
    glacier = np.zeros((3, 3), bool)
    glacier[0, 0] = True
    fields = {"SNOW": (glacier_mm, clear_mm), "SOILHGT": (3000.0, 2000.0), "LANDSEA": (1.0, 1.0),
              "SKINTEMP": (271.15, 273.15 + bare_soil_c), **{"ST" + layer: (272.15, 273.15 + bare_soil_c) for layer in LAYERS},
              **{"SM" + layer: (0.3, 0.3) for layer in LAYERS}, **({"SNOWH": depths_m} if depths_m else {})}
    path.write_bytes(b"".join(
        hi.wps_record_bytes(hdate="2026-07-07_06:00:00", xfcst=0.0, map_source="ECMWF", field_name=name, units="-",
                            description=about, level=200100.0, target=target,
                            values=np.where(glacier, *value).astype(np.float32).T)
        for name, value in fields.items() if name not in leave_out for _ in range(2 if name in twice else 1)))
    return path


def start(path, levels, *, snow):
    """What the start program makes of it: a quarter of the glacier in the snow, and a colder ground."""
    height, ice, land = (np.array(v) for v in zip(*CELLS))
    cells = len(CELLS)
    with Dataset(path, "w") as d:
        for name, size in (("Time", None), ("nCells", cells), ("nSoilLevels", levels), ("nVertLevelsP1", 2)):
            d.createDimension(name, size)
        for name, values in (("snow", np.full(cells, snow)), ("snowh", np.full(cells, 0.005 * snow)), ("snowc", np.ones(cells)),
                             ("skintemp", np.full(cells, 280.0)), ("seaice", np.zeros(cells)), ("tmn", np.full(cells, 278.0)),
                             ("latCell", np.full(cells, np.radians(46.125))), ("lonCell", np.full(cells, np.radians(7.625)))):
            d.createVariable(name, "f8" if "Cell" in name else "f4", ("nCells",) if "Cell" in name else ("Time", "nCells"))[:] = \
                values if "Cell" in name else values[None]
        for name, values in (("landmask", land), ("ivgtyp", np.where(ice, 15, 10))):
            d.createVariable(name, "i4", ("nCells",))[:] = values
        d.createVariable("isice_lu", "i4", ())[...] = 15
        d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.stack([height, height + 50.0], axis=1)
        d.createVariable("zs", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.tile(DEPTHS[levels], (cells, 1))
        d.createVariable("tslb", "f4", ("Time", "nCells", "nSoilLevels"))[0] = np.full((cells, levels), 279.0)
    return path


def read(path):
    with Dataset(path) as d:
        d.set_auto_mask(False)
        return {name: np.squeeze(np.asarray(d[name][...], dtype=np.float64)) for name in ("snow", "snowh", "snowc", "skintemp", "tslb")}


@pytest.mark.parametrize("levels", [4, 9], ids=["four soil layers", "RUC's nine levels"])
@pytest.mark.parametrize("glacier_mm", [400.0, 900.0], ids=["IFS", "deep snow"])
def test_valley_cells_lose_the_glaciers_snow_and_cold(tmp_path, levels, glacier_mm):
    met, path = first_guess(tmp_path / "met", glacier_mm=glacier_mm), start(tmp_path / "init.nc", levels, snow=glacier_mm / 4)
    record = P.place_snow(path, met, source_model="htessel")
    got, quarter = read(path), glacier_mm / 4
    np.testing.assert_allclose(got["snow"], [0.0, quarter / 2, quarter, quarter, quarter], rtol=1e-6)
    np.testing.assert_allclose(got["snowh"], 0.005 * got["snow"], rtol=1e-6)
    np.testing.assert_allclose(got["snowc"], [0, 1, 1, 1, 1])
    # 16 C at 2000 m is 22.5 C at 1000 m and 12.75 C at 2500 m, where half of the average stays
    np.testing.assert_allclose(got["skintemp"] - 273.15, [22.5, 0.5 * (6.85 + 12.75), 6.85, 6.85, 6.85], atol=1e-4)
    top, deepest = got["tslb"][:, 0] - 273.15, got["tslb"][:, -1] - 273.15
    np.testing.assert_allclose(top, [22.5, 0.5 * (5.85 + 12.75), 5.85, 5.85, 5.85], atol=1e-4)
    assert np.all(got["tslb"][2:] == 279.0)
    if levels == 9:
        assert deepest[0] == pytest.approx(4.85, abs=1e-4)                   # the 3 m temperature is the start's own
    else:
        share = (1.5 - 0.64) / (1.945 - 0.64)                                # between the source's third and fourth layer
        assert deepest[0] == pytest.approx((1 - share) * 22.5 + share * 22.5, abs=1e-4)
    assert record["applied"] and record["cells_lowered"] == 2 and record["cells_no_longer_covered"] == 1
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("clear_mm", [0.0, 40.0], ids=["bare beside it", "snow beside it"])
def test_era5s_ten_metres_of_ice_stay_on_the_glacier(tmp_path, clear_mm):
    """The points that touch the mark give way to the nearest clear ones: the cells below the glacier's height take
    their snow and ground. Where those have snow of their own, 40 mm of the 2500 stay, and the ground is theirs in that
    measure. The cell at the glacier's height keeps the ice, and so does land ice."""
    met, path = first_guess(tmp_path / "met", glacier_mm=10000.0, clear_mm=clear_mm), start(tmp_path / "init.nc", 4, snow=2500.0)
    record = P.place_snow(path, met, source_model="htessel")
    got = read(path)
    np.testing.assert_allclose(got["snow"], [clear_mm] * 2 + [2500.0] * 3, atol=1e-4)
    np.testing.assert_allclose(got["snowc"], [clear_mm > 0] * 2 + [1, 1, 1])
    kept = clear_mm / 2500.0
    bare = np.array([22.5, 12.75])                                                     # 16 C at 2000 m, at the cells' heights
    np.testing.assert_allclose(got["skintemp"][:2] - 273.15, kept * 6.85 + (1 - kept) * bare, atol=1e-3)
    assert record["cells_beside_a_glacier"] == 3 and record["cells_lowered"] == 2
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("glacier_mm", [2000.0, 10000.0], ids=["a small glacier", "ERA5's ten metres of ice"])
@pytest.mark.parametrize("clear_mm", [0.0, 40.0], ids=["bare beside it", "snow beside it"])
def test_in_winter_the_ice_stays_on_the_glacier_too(tmp_path, glacier_mm, clear_mm):
    """On cold ground a covered cell below the glacier takes the clear points' snow, at least 20 mm, and keeps its own ground."""
    met = first_guess(tmp_path / "met", glacier_mm=glacier_mm, bare_soil_c=-9.0, clear_mm=clear_mm)
    path = start(tmp_path / "init.nc", 4, snow=glacier_mm / 4)
    record, got = P.place_snow(path, met, source_model="htessel"), read(path)
    np.testing.assert_allclose(got["snow"], [max(clear_mm, 20.0)] * 2 + [glacier_mm / 4] * 3, rtol=1e-5)
    assert np.all(got["snowc"] == 1) and np.all(got["skintemp"] == 280.0) and np.all(got["tslb"] == 279.0)
    assert record["cells_that_lost_ice"] == 2 and record["cells_no_longer_covered"] == 0


@pytest.mark.parametrize("clear_mm", [40.0, 0.0], ids=["snow beside it", "bare beside it"])
def test_a_cell_that_lost_the_ice_takes_the_density_of_its_new_snow(tmp_path, monkeypatch, clear_mm):
    """The clear points' 40 mm lie 16 cm deep, at 250 kg/m3. A cell only kept covered has the start programs' 200."""
    from woof.hex import numerics, snow_depth
    monkeypatch.delenv(snow_depth.ENV, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    met = first_guess(tmp_path / "met", glacier_mm=10000.0, bare_soil_c=-9.0, clear_mm=clear_mm, depths_m=(20.0, clear_mm / 250.0))
    path, density = start(tmp_path / "init.nc", 4, snow=2500.0), {}
    P.place_snow(path, met, source_model="htessel", density=density)
    record, got = snow_depth.place_depth(path, met, density), read(path)
    if clear_mm:
        assert density["cells"].tolist() == [0, 1] and density["kg_m3"] == pytest.approx([250.0] * 2, rel=1e-5)
        assert got["snowh"] == pytest.approx([0.16, 0.16] + [got["snowh"][2]] * 3, rel=1e-5)
        assert got["snowh"][2] > 5.0 and record["cells_beside_a_glacier"] == 2             # the ice keeps the source's density
    else:
        assert got["snowh"][:2] == pytest.approx([0.1, 0.1], rel=1e-5)


@pytest.mark.parametrize("glacier_mm, clear_mm", [(100.0, 8.0), (100.0, 4.0), (200.0, 0.0)],
                         ids=["covered once doubled", "bare either way", "no snow beside it"])
def test_gfs_snow_lent_to_the_start_is_placed_by_its_true_amount(tmp_path, monkeypatch, glacier_mm, clear_mm):
    """GFS's snow water is doubled in the start. The rule's 10 mm speak of that amount: 8 mm as published are 16."""
    from woof.hex import numerics, snow_depth
    monkeypatch.delenv(snow_depth.ENV, raising=False)
    monkeypatch.delenv(snow_depth.GFS_ENV, raising=False)
    monkeypatch.setattr(numerics, "is_strict", lambda: False)

    def built(name, times, about):
        kind = dict(glacier_mm=times * glacier_mm, clear_mm=times * clear_mm, about=about,
                    depths_m=(times * glacier_mm / 300.0, times * clear_mm / 250.0))
        met = first_guess(tmp_path / f"{name}.met", **kind)
        path, density = start(tmp_path / f"{name}.nc", 4, snow=times * (glacier_mm + 3 * clear_mm) / 4), {}
        P.place_snow(path, met, source_model="htessel", density=density)
        snow_depth.place_depth(path, met, density)
        return read(path)
    lent, own = built("lent", 1.0, f"Snow, as published ({snow_depth.GFS_DONOR})"), built("own", 2.0, "Snow, as published")
    land = np.array([True, True, True, True, False])                    # on water GFS's amount stays as published
    for name in ("snow", "snowc", "skintemp", "tslb"):
        np.testing.assert_allclose(lent[name][land], own[name][land], rtol=1e-6)
    if clear_mm == 8.0:
        np.testing.assert_allclose(lent["snow"][land], 62.0, rtol=1e-6)     # every point is covered: the average stays


def unchanged(tmp_path, monkeypatch=None, source_model="htessel", **source):
    met, path = first_guess(tmp_path / "met", **{"glacier_mm": 400.0, **source}), start(tmp_path / "init.nc", 4, snow=100.0)
    before = path.read_bytes()
    record = P.place_snow(path, met, source_model=source_model)
    after = read(path)
    assert np.all(after["snow"] == 100.0) and np.all(after["tslb"] == 279.0) and len(before) == path.stat().st_size
    return record


def test_winter_snow_that_is_no_glacier_stays_as_it_is(tmp_path):
    record = unchanged(tmp_path, bare_soil_c=4.0)
    assert record["applied"] and record["cells_lowered"] == 0


def test_other_sources_keep_their_snow(tmp_path):
    assert unchanged(tmp_path, source_model="noah")["reason"] == "the source's snow is not ECMWF's"


def test_a_source_without_the_fields_says_which(tmp_path):
    assert unchanged(tmp_path, leave_out=("SNOW",))["reason"] == "the first guess has no SNOW"
    assert unchanged(tmp_path, leave_out=("SOILHGT", "SKINTEMP"))["reason"] == "the first guess has no SOILHGT, SKINTEMP"
    assert unchanged(tmp_path, twice=("SNOW",))["reason"] == "the first guess has 2 snow records"


def test_the_rule_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv(P.ENV, "off")
    assert unchanged(tmp_path)["reason"] == "WOOF_HEX_SNOW_BY_HEIGHT is off"


def test_cells_outside_the_source_grid_keep_their_snow(tmp_path):
    met, path = first_guess(tmp_path / "met", glacier_mm=400.0), start(tmp_path / "init.nc", 4, snow=100.0)
    with Dataset(path, "r+") as d:
        d["latCell"][0] = np.radians(60.0)
    P.place_snow(path, met, source_model="htessel")
    assert read(path)["snow"][0] == 100.0 and read(path)["snow"][1] == pytest.approx(50.0)


@pytest.mark.parametrize("source, model", [("IFS", "htessel"), ("GFS", "noah")])
def test_the_rrfs_door_places_the_snow_before_the_balance_and_records_it(tmp_path, monkeypatch, source, model):
    from woof.hex import init_balance, ruc_soil
    from woof.hex.init_door import run_init_command
    from test_rrfs_init_door import _door

    arguments, order = _door(tmp_path, monkeypatch), []
    if source == "IFS":
        first_guess(tmp_path / "GFS:2023-07-08_12", glacier_mm=400.0)
    arguments.ruc_soil_step = None
    monkeypatch.setattr(ruc_soil, "build_levels", lambda init, layers, **k: order.append("soil levels") or {})
    monkeypatch.setattr(P, "place_snow", lambda init, met, **k: order.append(("snow", k)) or {"applied": True})
    monkeypatch.setattr(init_balance, "complete_init", lambda path, **k: order.append("balance") or {})
    assert run_init_command(arguments) == 0
    assert order == ["soil levels", ("snow", {"source_model": model, "ruc_step": "pull-332", "density": {}}), "balance"]    # strict's
    assert json.loads((tmp_path / "init.nc.provenance.json").read_text())["snow_by_height"] == {"applied": True}


def test_the_init_door_removes_a_start_it_could_not_finish(tmp_path, monkeypatch):
    from woof.hex import init_door
    path = start(tmp_path / "init.nc", 4, snow=100.0)
    record = init_door._snow_by_height(path, first_guess(tmp_path / "met", glacier_mm=400.0), "htessel", {})
    assert record["cells_lowered"] == 2
    def broken(*_, **__):
        raise ValueError("a land point of the source has no snow")
    monkeypatch.setattr(P, "snow_by_height", broken)
    with pytest.raises(init_door.InitDoorRefusal, match="by height and the init was removed: a land point of the source"):
        init_door._snow_by_height(path, tmp_path / "met", "htessel", {})
    assert not path.exists()
