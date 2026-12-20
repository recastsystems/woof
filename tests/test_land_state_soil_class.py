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
