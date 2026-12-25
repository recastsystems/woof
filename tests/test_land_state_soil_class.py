"""ECMWF soil water is read against ECMWF's own soil class, and above field capacity by its place below saturation.

The breakage these hold shut (3 km / 1 km over the Florida panhandle, ECMWF 0.1 degree start, valid 19 Dec 2026 06Z to
18Z): HTESSEL's class was guessed from the target grid's texture.  Sandy loam read as the coarse class, porosity
0.403, where ECMWF held 0.47 in its fine class; the index line then ran past RUC's saturation and 6,791 values were
clipped there.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_wps_masked_chain_bridge
from woof.core.noah import load_tables, pack_params
from woof.ingest import land_state
from woof.ingest.soil_downscale import SoilMeshPlan, downscale_soil_moisture

_ERA5 = ("SM000007", "SM007028", "SM028100", "SM100289")
_WATER = 14
#: ECMWF's four layers at nine 0.1 degree points of that start (IFS open data, 18 Dec 2026 06Z f024): lat, lon, water.
_PANHANDLE = (
    (30.9, -88.1, (0.244, 0.254, 0.262, 0.250)), (30.9, -87.9, (0.381, 0.389, 0.394, 0.388)),
    (30.9, -87.5, (0.457, 0.467, 0.478, 0.469)), (30.8, -87.2, (0.469, 0.477, 0.484, 0.480)),
    (30.7, -87.3, (0.467, 0.475, 0.482, 0.478)), (30.7, -86.6, (0.291, 0.305, 0.322, 0.303)),
    (30.6, -87.4, (0.465, 0.473, 0.481, 0.477)), (30.6, -86.5, (0.244, 0.258, 0.275, 0.262)),
    (30.5, -87.6, (0.398, 0.406, 0.414, 0.409)))


def _context(lat, lon):
    return SimpleNamespace(latitude=np.asarray(lat, float), longitude=np.asarray(lon, float))


def _classes():
    block = land_state.load_rules()["hydraulics"]["htessel"]
    return land_state._class_values(block), float(block["porosity_tolerance"])


def _panhandle():
    """The nine points as a 3 x 3 grid of sandy loam."""
    lat = np.array([p[0] for p in _PANHANDLE]).reshape(3, 3)
    lon = np.array([p[1] for p in _PANHANDLE]).reshape(3, 3)
    water = np.array([p[2] for p in _PANHANDLE]).T.reshape(4, 3, 3)
    return lat, lon, water, np.full((3, 3), 3)


@pytest.mark.parametrize("target, tables", (("ruc", "STAS-RUC"), ("noah", "STAS")))
def test_the_panhandle_start_is_bounded_without_clipping(target, tables):
    lat, lon, water, soil_type = _panhandle()
    out, receipt = land_state.soil_moisture_index_remap(
        water, soil_type, source_model="htessel", target_model=target, latitude=lat, longitude=lon)
    assert receipt["source_soil_class"] == "map ifs-9km" and receipt["cells_with_mapped_class"] == 9
    assert receipt["values_bounded"] == 0
    table = load_tables(mminsl=tables)
    # No column the source holds below its saturation starts at the target's.
    assert (out < table.maxsmc[2] - 0.02).all()
    # The fine-class cells sit between field capacity and saturation on both sides.
    fine = water[0] > 0.45
    assert fine.sum() == 4 and (out[0][fine] > table.refsmc[2]).all()
    expected = table.refsmc[2] + (0.469 - 0.448) / (0.520 - 0.448) * (table.maxsmc[2] - table.refsmc[2])
    assert np.isclose(out[0][1, 0], expected, atol=1e-6)


def test_a_class_that_cannot_hold_the_water_is_never_used():
    """No position, so the target texture stands in: sandy loam is coarse (0.403) until the water rules it out."""
    values, tolerance = _classes()
    rules = land_state.load_rules()
    peak = np.array([0.10, 0.39, 0.42, 0.47, 0.58, 0.70, 0.90])
    soil = np.full(peak.shape, 3)
    wp, fc, sat, receipt = land_state._source_hydraulics(rules, "htessel", soil, peak)
    assert receipt["source_soil_class"].startswith("target texture")
    assert sat.tolist() == [0.403, 0.403, 0.430, 0.520, 0.614, 0.766, 0.766]
    assert (sat[:-1] + tolerance >= peak[:-1]).all()      # 0.90 is more than any class holds
    assert receipt["_replaced"].tolist() == [False, False, True, True, True, True, True]
    for w, f, s in zip(wp, fc, sat):                        # whole rows of the table, never a mix
        assert any(np.allclose((w, f, s), row) for row in values[1:])


def test_the_wettest_layer_decides_for_the_whole_column():
    lat, lon = np.full((1, 1), 30.8), np.full((1, 1), -86.5)
    water = np.array([0.30, 0.30, 0.30, 0.50]).reshape(4, 1, 1)
    rules = land_state.load_rules()
    _, _, sat, _ = land_state._source_hydraulics(
        rules, "htessel", np.full((1, 1), 3), water.max(axis=0), latitude=lat, longitude=lon)
    assert sat[0, 0] >= 0.50


@pytest.mark.parametrize("target", ("ruc", "noah"))
@pytest.mark.parametrize("cls", (1, 2, 3, 4, 5, 6, 7))
def test_every_source_anchor_lands_on_the_targets_own(target, cls, monkeypatch):
    """Wilting point, field capacity and saturation map onto the target's, in order, for every class."""
    values, _ = _classes()
    monkeypatch.setattr(land_state, "_mapped_hydraulics",
                        lambda row, table, lat, lon, spacing: (np.repeat(table[cls][:, None], 16, 1), np.ones(16, bool)))
    soil = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 3])
    theta = np.repeat(values[cls][:, None], 16, 1)
    out = np.stack([land_state.soil_moisture_index_remap(
        row[None], soil, source_model="htessel", target_model=target, latitude=np.zeros(16),
        longitude=np.zeros(16))[0][0] for row in (theta[1], theta[2])])
    table = load_tables(mminsl="STAS-RUC" if target == "ruc" else "STAS")
    assert np.allclose(out[0], np.asarray(table.refsmc)[soil - 1])
    assert np.allclose(out[1], np.asarray(table.maxsmc)[soil - 1])


def test_a_point_between_two_classes_is_no_wetter_than_its_neighbours():
    """Half coarse at 0.25, half fine at 0.47: both a little above field capacity, so the mean is too."""
    row = {"id": "t", "file": "t", "spacing_deg": 1.0, "search_radius_deg": 1.0}
    classes = np.zeros((181, 360), np.uint8)
    classes[50, 10], classes[50, 11] = 1, 4
    values, _ = _classes()
    land_state._CLASS_MAPS["t"] = classes
    try:
        got, found = land_state._mapped_hydraulics(row, values, np.array([40.0]), np.array([10.5]), None)
        lone, lone_found = land_state._mapped_hydraulics(row, values, np.array([41.2, 60.0]), np.array([10.0, 10.0]), None)
    finally:
        del land_state._CLASS_MAPS["t"]
    assert found.all() and np.allclose(got[:, 0], (values[1] + values[4]) / 2)
    index = ((0.25 + 0.47) / 2 - got[1, 0]) / (got[2, 0] - got[1, 0])
    assert 0.0 < index < 0.31                               # nearest class alone read 0.73
    assert lone_found.tolist() == [True, False]             # soil within reach, then none
    assert np.allclose(lone[:, 0], values[1]) and np.isnan(lone[:, 1]).all()


@requires_wps_masked_chain_bridge
def test_the_router_counts_the_targets_texture_once(capsys):
    """The converted moisture is on the target's texture, so the horizontal texture step leaves it alone."""
    from woof.ingest.ruc_soil import preprocess_land_surface_soil
    shape = (6, 6)
    rng = np.random.default_rng(3)
    soil_type = rng.choice([1, 3, 6, 12], shape)
    lat = 30.9 - 0.03 * np.arange(6)[:, None] * np.ones(6); lon = -87.5 + 0.03 * np.arange(6)[None] * np.ones((6, 1))
    fields = {name: np.full(shape, value, np.float32) for name, value in zip(_ERA5, (0.46, 0.47, 0.48, 0.47))}
    fields |= {name.replace("SM", "ST"): np.full(shape, 285.0, np.float32) for name in _ERA5}
    fields |= {"LANDSEA": np.ones(shape, np.float32), "SKINTEMP": np.full(shape, 285.0, np.float32)}
    context = land_state.LandStateContext(                  # a start before any donor analysis
        SimpleNamespace(latlon_mass=lambda: (lat, lon)), datetime(2000, 1, 1))
    plan = SoilMeshPlan(0.25, 0.25, 0.03, 0.03)
    state = preprocess_land_surface_soil(
        fields, sf_surface_physics=3, soil_type=soil_type, deep_soil_temperature=np.full(shape, 288.0),
        landmask=np.ones(shape), soil_mesh=plan, land_state=context)
    assert state.land_state["target_texture"] is True and state.land_state["values_bounded"] == 0
    assert state.soil_texture_downscale["applied"] is False
    assert "already" in state.soil_texture_downscale["reason"]
    printed = capsys.readouterr().err                       # the line a user sees names the class map
    assert "source soil class from map era5 on 36 cell(s), changed on 0" in printed
    converted, _ = land_state.convert_source_soil_moisture(
        fields, sf_surface_physics=3, soil_type=soil_type, landmask=np.ones(shape), context=context,
        source_spacing_deg=(0.25, 0.25))
    # RUC's 0 cm and 300 cm nodes are the slab ends; its mid nodes lie between converted slabs.
    low = min(converted[name].min() for name in _ERA5); high = max(converted[name].max() for name in _ERA5)
    moisture = np.asarray(state.soil_moisture)
    assert moisture.min() >= low - 0.02 and moisture.max() <= high + 0.02


#: sha256 of the converted arrays on the tip before this change (gpuwm 3.0.19, 9642d3dab6).
_UNCHANGED = {
    ("gfs", 2): "729b69f741d02b5d947f4a04284d29272ae13b85543918bdc2a3ac23862f5c28",
    ("gfs", 3): "c6f35abb067311b0724accb6515159b55a6e61cc47444a7d48432fc9657950a0",
    ("hrrr", 2): "3412f19aafb2c39dcd1af9dd4c43e804dd81d956375c931a5d4c0c4c55974e0e",
    ("hrrr", 3): "8f69206ff8bcd57214d51b45f17acf454d37a22e96ae881b32c77e67029e9870"}


def _source(kind):
    rng = np.random.default_rng(20261219)
    soil_type = rng.integers(1, 17, (12, 14))
    if kind == "gfs":
        names = [f"GFS_SM{a}" for a in ("000010", "010040", "040100", "100200")]
        return {n: rng.uniform(0.02, 0.47, (12, 14)).astype(np.float32) for n in names}, soil_type
    # HRRR and RRFS publish RUC's nine nodes
    return {"SOILW": rng.uniform(0.02, 0.47, (9, 12, 14)).astype(np.float32),
            "SOILT": np.full((9, 12, 14), 285.0, np.float32)}, soil_type


def _digest(kind, scheme, **extra):
    fields, soil_type = _source(kind)
    out, receipt = land_state.convert_source_soil_moisture(
        fields, sf_surface_physics=scheme, soil_type=soil_type, landmask=np.ones(soil_type.shape), **extra)
    params = pack_params(load_tables(mminsl="STAS-RUC" if scheme == 3 else "STAS"))
    stack = out["SOILW"] if kind == "hrrr" else np.stack([out[n] for n in sorted(fields)])
    plan = SoilMeshPlan(0.25, 0.25, 0.03, 0.03)
    down, _ = downscale_soil_moisture(stack, soil_type=soil_type, terrestrial=np.ones(soil_type.shape, bool),
                                      params=params, plan=plan, announce=False)
    return (hashlib.sha256(b"".join(np.asarray(out[n]).tobytes() for n in sorted(out))
                           + np.asarray(down).tobytes()).hexdigest(), receipt)


@pytest.mark.parametrize("kind, scheme", sorted(_UNCHANGED))
def test_gfs_hrrr_and_rrfs_conversions_are_the_bytes_they_were(kind, scheme):
    lat = np.linspace(45.0, 35.0, 12)[:, None] * np.ones(14); lon = np.linspace(-100.0, -88.0, 14)[None] * np.ones((12, 1))
    plain, _ = _digest(kind, scheme)
    placed, receipt = _digest(kind, scheme, context=_context(lat, lon), source_spacing_deg=(0.25, 0.25))
    assert plain == placed == _UNCHANGED[(kind, scheme)]
    assert "target_texture" not in receipt and "source_soil_class" not in receipt


def _half_and_half():
    """A 0.1 degree map, sand west of 10.05E and clay-rich soil east of it, with a lone soil point in the sea."""
    row = {"id": "t", "file": "t", "spacing_deg": 0.1, "soils_between_points": True, "search_radius_deg": 0.5}
    classes = np.zeros((1801, 3600), np.uint8)
    classes[480:520, 60:101], classes[480:520, 101:140] = 1, 4
    classes[300, 2000] = 2
    return row, classes


def test_a_coarse_file_is_read_against_the_soils_round_each_of_its_points(monkeypatch):
    """At a border the water of a 0.25 degree file is a mean over both soils; one point's class read it as wet sand.

    The weights fall to zero at the next file point: IFS open data at borders of soils misses its neighbours' wetness by
    0.041 m3/m3 with them, by 0.046 with a plain mean over half a degree, by 0.050 with one point."""
    row, classes = _half_and_half()
    monkeypatch.setitem(land_state._CLASS_MAPS, "t", classes)
    values, _ = _classes()
    lat, lon = np.array([40.0, 40.0, 40.0]), np.array([8.0, 10.0, 12.0])           # points of a 0.25 degree file
    got, found = land_state._mapped_hydraulics(row, values, lat, lon, (0.25, 0.25))
    assert found.all()
    assert np.allclose(got[:, 0], values[1]) and np.allclose(got[:, 2], values[4])   # away from the border: as before
    # 9.8 to 10.2E weigh 0.2, 0.6, 1 | 0.6, 0.2: the sand has 1.8 of 2.6.
    sand = 1.8 / 2.6
    assert np.allclose(got[:, 1], sand * values[1] + (1 - sand) * values[4])
    # A point of the file between two map points (10.25E): 10.1 and 10.2, 10.3 and 10.4 weigh 0.4, 0.8, 0.8, 0.4, all clay.
    beside, _ = land_state._mapped_hydraulics(row, values, np.array([40.0]), np.array([10.25]), (0.25, 0.25))
    assert np.allclose(beside[:, 0], values[4])
    # Water half way between wilting point and capacity on both soils is half way on their mean, not 0.85 of the way.
    half_wet = (sand * (values[1][0] + values[1][1]) + (1 - sand) * (values[4][0] + values[4][1])) / 2
    index = (half_wet - got[0, 1]) / (got[1, 1] - got[0, 1])
    assert np.isclose(index, 0.5) and (half_wet - values[1][0]) / (values[1][1] - values[1][0]) > 0.84
    # A file on the map's own spacing, a call without one, and a row without the rule keep the class of the point.
    plain = {key: value for key, value in row.items() if key != "soils_between_points"}
    for case, spacing in ((row, (0.1, 0.1)), (row, None), (plain, (0.25, 0.25))):
        one, _ = land_state._mapped_hydraulics(case, values, lat, lon, spacing)
        assert np.allclose(one[:, 1], values[1])


def test_the_mean_wraps_at_the_date_line_keeps_a_lone_soil_and_the_shape_of_the_grid(monkeypatch):
    row, classes = _half_and_half()
    classes[900, 3599], classes[900, 0] = 1, 4                      # the soils either side of 0E, on the equator
    monkeypatch.setitem(land_state._CLASS_MAPS, "t", classes)
    values, _ = _classes()
    lat, lon = np.array([[0.0, 60.0], [0.0, 60.2]]), np.array([[0.0, 200.0], [360.0, 200.1]])
    got, found = land_state._mapped_hydraulics(row, values, lat, lon, (0.25, 0.25))
    assert got.shape == (3, 2, 2) and found.all()
    assert np.allclose(got[:, 0, 0], (0.6 * values[1] + values[4]) / 1.6) and np.allclose(got[:, 1, 0], got[:, 0, 0])
    assert np.allclose(got[:, :, 1], values[2][:, None])            # a soil within reach is not thinned by the sea
    empty, none = land_state._mapped_hydraulics(row, values, np.zeros((0,)), np.zeros((0,)), (0.25, 0.25))
    assert empty.shape == (3, 0) and none.shape == (0,)


def test_an_ecmwf_start_at_a_quarter_degree_says_and_uses_the_mean():
    """The panhandle's water, read as a 0.25 degree file's and as a 0.1 degree file's."""
    lat, lon, water, soil_type = _panhandle()
    options = dict(source_model="htessel", target_model="ruc", latitude=lat, longitude=lon)
    coarse, receipt = land_state.soil_moisture_index_remap(water, soil_type, source_spacing_deg=(0.25, 0.25), **options)
    assert receipt["source_soil_class"] == "map ifs-9km, mean of the soils within 0.25 degrees"
    fine, receipt = land_state.soil_moisture_index_remap(water, soil_type, source_spacing_deg=(0.1, 0.1), **options)
    assert receipt["source_soil_class"] == "map ifs-9km"
    assert np.abs(coarse - fine).max() > 0.02
    # ERA5's own map is on ERA5's points: an ERA5 start keeps its numbers.
    era5 = [land_state.soil_moisture_index_remap(water, soil_type, soil_source="ECMWF ERA5", source_spacing_deg=spacing,
                                                 **options)[0] for spacing in ((0.25, 0.25), None)]
    assert np.array_equal(*era5)


#: Mappings whose soil is ERA5's although they come through a mapping, as the 9 km IFS's soil does.
_ERA5_MAPPINGS = ("ecmwf-era5-model-level-l137-grib2-native", "earth2-pl13-q-netcdf", "earth2-pl13-rh-netcdf",
                  "earth2-sparse-r-netcdf")


@pytest.mark.parametrize("name, expected", [
    *((name, "map era5") for name in (*_ERA5_MAPPINGS, "ECMWF ERA5")),
    ("ecmwf-aifs-single-oper-grib2-native", "map ifs-9km"), ("earth2-pl13-q-ifs-netcdf", "map ifs-9km"),
    ("ECMWF", "map ifs-9km"), (None, "map ifs-9km")])
def test_era5s_soil_is_read_against_era5s_map_whatever_road_it_came(name, expected):
    """ERA5 on model levels, the Earth2Studio starts and hex's ERA5 starts were read against the 9 km IFS's soils."""
    from woof.ingest.soil_contract import MAPPED_SOIL_MOISTURE
    from woof.physics_menu import _source_soil_contract
    shape = (2, 2); soil = np.full(shape, 6); water = np.full((4,) + shape, 0.3)
    lat, lon = np.full(shape, 50.0), np.full(shape, 20.0)
    direct, receipt = land_state.soil_moisture_index_remap(
        water, soil, source_model="htessel", target_model="ruc", latitude=lat, longitude=lon, soil_source=name)
    assert receipt["source_soil_class"] == expected
    routed, receipt = land_state.convert_source_soil_moisture(
        {MAPPED_SOIL_MOISTURE: water}, sf_surface_physics=3, soil_type=soil, context=_context(lat, lon),
        soil_layer_contract=_source_soil_contract("ecmwf-open-data"), soil_source=name)
    assert receipt["source_soil_class"] == expected and np.array_equal(routed[MAPPED_SOIL_MOISTURE], direct)


def test_the_table_names_every_packaged_mapping_whose_soil_is_era5s():
    """A packaged composition on ECMWF's four layers takes them from ERA5 or from the IFS; its mapping's row says which."""
    import json
    from pathlib import Path
    import woof
    root = Path(woof.__file__).resolve().parent / "authorities"
    era5 = set()
    for path in root.glob("rw-wps-*.composition.json"):
        layers = (json.loads(path.read_text(encoding="utf-8")).get("soil_layers") or {}).get("source_layers") or ()
        if not layers or [round(100 * row.get("bottom", 0)) for row in layers][:2] != [7, 28]:
            continue
        selector = layers[0]["selectors"]["volumetric_soil_moisture"]
        # The IFS publishes ordinal layers on GRIB2 surface 151; ERA5's come as GRIB1 or from its archive as NetCDF.
        if selector["format"] != "grib2":
            era5.add(json.loads(path.with_name(path.name.replace("composition", "mapping")).read_text(encoding="utf-8"))["name"])
    assert era5 == set(_ERA5_MAPPINGS)
    row = next(r for r in land_state.load_rules()["soil_models"]["htessel"]["soil_class_maps"] if r["id"] == "era5")
    assert era5 <= set(row["mappings"])
    assert all(land_state.names_class_map(name) for name in era5) and not land_state.names_class_map("ECMWF")


def test_era5_names_take_era5s_own_map_and_mapped_sources_the_9_km_one():
    shape = (2, 2); soil = np.full(shape, 6)
    context = _context(np.full(shape, 50.0), np.full(shape, 20.0))
    _, receipt = land_state.convert_source_soil_moisture(
        {n: np.full(shape, 0.3) for n in _ERA5}, sf_surface_physics=3, soil_type=soil, context=context)
    assert receipt["source_soil_class"] == "map era5"
    from woof.ingest.soil_contract import MAPPED_SOIL_MOISTURE
    from woof.physics_menu import _source_soil_contract
    _, receipt = land_state.convert_source_soil_moisture(
        {MAPPED_SOIL_MOISTURE: np.full((4,) + shape, 0.3)}, sf_surface_physics=3, soil_type=soil, context=context,
        soil_layer_contract=_source_soil_contract("ecmwf-open-data"))
    assert receipt["source_soil_class"] == "map ifs-9km"


def test_the_class_maps_are_the_files_the_table_names():
    for row in land_state.load_rules()["soil_models"]["htessel"]["soil_class_maps"]:
        classes = land_state._class_map(row)
        assert classes.dtype == np.uint8 and classes.max() == 7
        # the Florida panhandle fine, mid Atlantic no soil: row 0 is 90N and column 0 is 0E
        step = row["spacing_deg"]
        at = lambda lat, lon: classes[int(round((90 - lat) / step)), int(round((lon % 360) / step))]
        assert at(0.0, -30.0) == 0 and at(30.8, -87.2) == 4


@requires_wps_masked_chain_bridge
def test_a_met_em_start_reads_the_class_at_its_own_position_and_asks_no_donor(monkeypatch):
    """met_em files name no source, so the door passes where its cells are; it guessed the class from the texture."""
    from woof.ingest import ruc_soil
    from woof.ingest.soil_contract import MAPPED_SOIL_MOISTURE, MAPPED_SOIL_TEMPERATURE
    from woof.metem_forecast import metgrid_soil
    shape = (4, 4); ones = np.ones(shape, np.float32)
    water = np.stack([np.full(shape, v, np.float32) for v in (0.46, 0.47, 0.48, 0.47)])
    heat = np.full((4,) + shape, 285.0, np.float32)
    soil = {"SOIL_LAYERS": np.array([7.0, 28.0, 100.0, 289.0]), "ST": heat, "SM": water}
    for k, name in enumerate(_ERA5):
        soil[name] = water[k]; soil[name.replace("SM", "ST")] = heat[k]
    statics = {"LANDSEA": ones, "SKINTEMP": 285.0 * ones, "LANDMASK": ones, "LU_INDEX": ones, "SCT_DOM": 3.0 * ones,
               "SOILTEMP": 288.0 * ones, "HGT_M": 0.0 * ones, "SNOALB": 50.0 * ones,
               "GREENFRAC": np.ones((12,) + shape, np.float32), "XLAT_M": 30.8 * ones, "XLONG_M": -87.2 * ones}
    flags = {f"FLAG_{name}": 1 for name in soil if name[2:].isdigit()}
    case = SimpleNamespace(statics=statics, shape=shape, attributes=flags, source_orography=None, soil=soil,
                           variable_units={name: "" for name in soil}, path=SimpleNamespace(name="met_em.d01.nc"),
                           snapshot=SimpleNamespace(fields={}))
    seen = {}

    def keep(fields, **options):
        seen["fields"], seen["options"] = fields, options
        raise InterruptedError

    monkeypatch.setattr(ruc_soil, "preprocess_land_surface_soil", keep)
    with pytest.raises(InterruptedError):
        metgrid_soil(case, SimpleNamespace(sf_surface_physics=3, num_soil_layers=9, rdlai2d=False), fractional_seaice=False)
    monkeypatch.undo()
    assert {MAPPED_SOIL_MOISTURE, MAPPED_SOIL_TEMPERATURE} <= set(seen["fields"])
    state = ruc_soil.preprocess_land_surface_soil(seen["fields"], **seen["options"]).land_state
    assert state["source_soil_class"] == "map era5" and state["cells_with_mapped_class"] == 16
    assert state["cells_class_could_not_hold_the_water"] == 0 and state["values_bounded"] == 0
    assert "no domain context" in state["donor"]
    # The position is for the class alone: the snow and donor receipts are those of a call without it.
    bare = ruc_soil.preprocess_land_surface_soil(
        seen["fields"], **{**seen["options"], "soil_class_position": None}).land_state
    assert bare["source_soil_class"].startswith("target texture")
    assert (state["snow"], state["donor"]) == (bare["snow"], bare["donor"])


@pytest.mark.parametrize("source", ("icon-global", "icon-eu", "icon-d2"))
def test_icon_water_reaches_ruc_on_dwds_own_soil_and_noah_as_published(source, capsys):
    """ICON's water was copied into RUC and nothing said so: no row held TERRA's nine nodes."""
    from woof.ingest.soil_contract import MAPPED_SOIL_MOISTURE
    from woof.physics_menu import _source_soil_contract
    shape = (2, 2); soil = np.full(shape, 6)
    # sandy loam in DWD's soil type at 41 N 99 W, half way from its wilting point to its field capacity
    context = _context(np.full(shape, 41.0), np.full(shape, -99.0))
    row = land_state.load_rules()["soil_models"]["terra"]["soil_class_maps"][0]
    kind = int(land_state._class_map(row)[int(round((90 - 41) / 0.125)), int(round(261 / 0.125))])
    held = land_state.load_rules()["hydraulics"]["terra"]["classes"][str(kind)]
    water = 0.5 * (held["wilting_point"] + held["field_capacity"])
    fields = {MAPPED_SOIL_MOISTURE: np.full((9,) + shape, water)}
    contract = _source_soil_contract(source)
    out, receipt = land_state.convert_source_soil_moisture(fields, sf_surface_physics=3, soil_type=soil, context=context,
                                                           soil_layer_contract=contract, source_spacing_deg=(0.125, 0.125))
    assert receipt["source_soil_model"] == "terra" and receipt["source_soil_class"] == "map icon-13km"
    loam = load_tables(mminsl="STAS-RUC")
    middle = 0.5 * (loam.wltsmc[5] + loam.refsmc[5])
    np.testing.assert_allclose(out[MAPPED_SOIL_MOISTURE], middle, atol=0.02)
    same, receipt = land_state.convert_source_soil_moisture(fields, sf_surface_physics=2, soil_type=soil, context=context,
                                                            soil_layer_contract=contract)
    assert same is fields and receipt["moisture"] == "copied: the table's copy pair terra -> noah"
    assert "without conversion" not in capsys.readouterr().err


def test_water_of_an_unknown_soil_is_copied_with_a_warning(capsys):
    fields = {name: np.full((2, 2), 0.3) for name in ("SM000005", "SM005020")}
    same, receipt = land_state.convert_source_soil_moisture(fields, sf_surface_physics=3, soil_type=np.full((2, 2), 6))
    assert same is fields and receipt["source_soil_model"] is None
    said = capsys.readouterr().err
    assert said.startswith("warning: soil moisture copied without conversion") and "(0, 5), (5, 20)" in said


@pytest.mark.parametrize("scheme, target", ((2, "noah"), (3, "ruc")))
def test_canadas_own_layer_names_its_soil_and_why_it_is_copied(scheme, target, capsys):
    from woof.ingest.deep_soil_donor import effective_soil_layer_contract
    from woof.ingest.soil_contract import MAPPED_SOIL_MOISTURE
    from woof.physics_menu import _source_soil_contract
    contract = effective_soil_layer_contract(_source_soil_contract("gem-rdps"))
    _, receipt = land_state.convert_source_soil_moisture(
        {MAPPED_SOIL_MOISTURE: np.full((4, 2, 2), 0.25)}, sf_surface_physics=scheme, soil_type=np.full((2, 2), 6),
        landmask=np.ones((2, 2)), soil_layer_contract=contract)
    assert receipt["own_layers"] == {"layers_cm": [[0, 10]], "soil_model": "isba",
                                     "moisture": f"copied: the table's copy pair isba -> {target}"}
    assert "without conversion" not in capsys.readouterr().err
