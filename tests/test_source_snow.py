"""Snow at the start of runs from the ECMWF open-data feeds and AIFS: bound, placed by height, and never silently absent."""
from __future__ import annotations

import copy
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_wps_masked_chain_bridge
import woof
from woof.ingest import snow_placement
from woof.ingest.grib import Era5Snapshot
from woof.ingest.soil_contract import MAPPED_SOIL_TEMPERATURE as SOIL

AUTHORITIES = Path(woof.__file__).parent / "authorities"
PUBLISHING = ("ecmwf-open-data-oper-grib2", "ecmwf-ens-open-grib2")


def table(name, kind="mapping"):
    return json.loads((AUTHORITIES / f"rw-wps-{name}.{kind}.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def nothing_said():
    snow_placement._SAID.clear()
    yield
    snow_placement._SAID.clear()


# The tables

def test_every_table_that_reads_ecmwfs_snow_water_knows_both_table_versions():
    """Breakage: the lender of the Earth-2 starts named version 32 alone, so a start from a cycle of last winter (20
    November 2025 12Z to February 2026, version 34) stopped with "donor lacks requested snow_water_equivalent"."""
    found = {}
    for path in sorted(AUTHORITIES.glob("*.mapping.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))["fields"].get("snow_water_equivalent", {}).get("selectors", ())
        versions = {row["master_table_version"] for row in rows
                    if row.get("parameter") == 254 and row.get("center") == 98}
        if versions:
            found[path.name] = versions
    assert "rw-wps-earth2-ifs-donor.mapping.json" in found and len(found) >= 3
    assert {name: versions for name, versions in found.items() if versions != {32, 34}} == {}


@pytest.mark.parametrize("name", PUBLISHING)
def test_the_ecmwf_feeds_bind_their_own_snow(name):
    """ECMWF's snow water is metres of water in its local table, written with table version 34 until February 2026 and
    with 32 since; its snow density is a WMO parameter."""
    fields = table(name)["fields"]
    local = [row for row in fields["snow_water_equivalent"]["selectors"] if row["parameter"] == 254]
    assert {row["master_table_version"] for row in local} == {32, 34}
    assert all((row["discipline"], row["category"], row["center"], row["scale"]) == (0, 1, 98, 1000.0) for row in local)
    assert [row["parameter"] for row in fields["snow_density"]["selectors"]] == [61]
    assert fields["snow_water_equivalent"]["optional"] and fields["snow_density"]["optional"]


@pytest.mark.parametrize("name", (*PUBLISHING, "aifs-single-grib2"))
def test_the_analysis_that_lends_sea_ice_lends_snow_water(name):
    bound = [row for row in table(name, "composition")["field_sources"].values()
             if "snow_water_equivalent" in row["fields"]]
    assert len(bound) == 1 and "sea_ice_fraction" in bound[0]["fields"]
    assert bound[0]["source_id"] == "earth2-gfs-physical-analysis-donor"
    assert snow_placement.placed_by_height(table(name)["target"]["initialization_policies"])


def test_every_route_that_binds_snow_fetches_its_records():
    routes = json.loads((AUTHORITIES / "rw-wps-fetch-routes.v1.json").read_text(encoding="utf-8"))["routes"]
    for name in ("ecmwf-open-data", "ecmwf-open-data-0p1", "ecmwf-ens"):
        rows = routes[name]["files"] + [row for era in routes[name].get("publication_eras", ())
                                        if not era.get("prep_refusal") for row in era.get("files", ())]
        for row in rows:
            surface = [select for select in row["record_index"]["select"] if select["levtype"] == "sfc"]
            assert {"sd", "rsn"} <= set(surface[0]["param"]), (name, row["role"])
    for name in ("ecmwf-open-data", "ecmwf-open-data-0p1", "ecmwf-ens", "aifs"):
        (donor,) = [row for row in routes[name]["donors"] if row["role"] == "seaice_data"]
        assert {("ICEC|ICETK", "surface"), ("WEASD", "surface"), ("LAND", "surface")} <= {
            tuple(row) for row in donor["records"]["select"]}, name


def test_sources_that_keep_their_starts_do_not_ask_for_the_rule():
    """GFS, HRRR and RRFS starts keep their bytes."""
    for path in AUTHORITIES.glob("rw-wps-*.mapping.json"):
        if any(part in path.name for part in ("gfs-pressure", "hrrr", "rrfs")):
            target = json.loads(path.read_text(encoding="utf-8")).get("target", {})
            assert not snow_placement.placed_by_height(target.get("initialization_policies")), path.name


# A lender behind an optional field

def test_a_lender_gives_only_what_the_primary_has_no_record_of():
    from woof.mapped_composition import _yield_to_primary

    mapping = {"fields": {"snow_water_equivalent": {"optional": True}, "sea_ice_fraction": {}}}
    bindings = {"seaice": {"fields": ["sea_ice_fraction", "snow_water_equivalent"], "data_role": "seaice_data"}}
    left, kept = _yield_to_primary(mapping, bindings, {"air_temperature"})
    assert left["seaice"]["fields"] == ["sea_ice_fraction", "snow_water_equivalent"] and kept == {}
    left, kept = _yield_to_primary(mapping, bindings, {"air_temperature", "snow_water_equivalent"})
    assert left["seaice"]["fields"] == ["sea_ice_fraction"] and kept == {"seaice": ["snow_water_equivalent"]}
    assert bindings["seaice"]["fields"] == ["sea_ice_fraction", "snow_water_equivalent"]


def test_a_field_that_is_not_optional_still_has_one_provider(tmp_path):
    from woof.mapped_composition import load_composition

    mapping, composition = table(PUBLISHING[0]), table(PUBLISHING[0], "composition")
    path, contract = tmp_path / "mapping.json", tmp_path / "composition.json"
    contract.write_text(json.dumps(composition), encoding="utf-8")
    path.write_text(json.dumps(mapping), encoding="utf-8")
    load_composition(contract, path)
    strict = copy.deepcopy(mapping)
    del strict["fields"]["snow_water_equivalent"]["optional"]
    path.write_text(json.dumps(strict), encoding="utf-8")
    with pytest.raises(ValueError, match="two providers"):
        load_composition(contract, path)


# Depth

def test_snow_depth_is_the_sources_own_water_over_its_own_density():
    depth = snow_placement.snow_depth_from_density([[0.0, 50.0, 300.0]], [[0.0, 100.0, 400.0]])
    assert depth.tolist() == [[0.0, 0.5, 0.75]]
    with pytest.raises(ValueError, match="density"):
        snow_placement.snow_depth_from_density([[5.0]], [[0.0]])


# The rule on the grid

def alpine_source():
    """Three by three points half a degree apart: a glacier in the middle, bare land round it, a lake in one corner."""
    snow, height = np.zeros((3, 3)), np.full((3, 3), 1500.0)
    snow[1, 1], height[1, 1] = 400.0, 3000.0
    soil = np.full((2, 3, 3), 288.15)
    soil[:, 1, 1] = 273.15
    skin = np.where(snow > 0, 271.15, 290.15)
    land = np.ones((3, 3))
    land[0, 0] = 0.0
    return {"SNOW": snow, "SOURCE_OROGRAPHY": height, "LANDSEA": land, "SKINTEMP": skin, SOIL: soil}


def mapped(source, y, x, land_ice=False, height=1500.0, **more):
    """The plain four-point average over land of every field, then the rule."""
    y, x = np.atleast_2d(np.asarray(y, float)), np.atleast_2d(np.asarray(x, float))
    index, weight = snow_placement.four_points(y, x, (3, 3))
    weight = weight * (source["LANDSEA"].ravel()[index] > 0.5)

    def mean(values):
        return ((values.ravel()[index] * weight).sum(0) / weight.sum(0)).reshape(y.shape)

    fields = {"SNOW": mean(source["SNOW"]), "SKINTEMP": mean(source["SKINTEMP"]),
              "SOURCE_OROGRAPHY": mean(source["SOURCE_OROGRAPHY"]), SOIL: np.stack([mean(v) for v in source[SOIL]]),
              **more}
    statics = snow_placement.SnowStatics(height=np.broadcast_to(np.asarray(height, float), y.shape).copy(),
                                         land_ice=np.broadcast_to(land_ice, y.shape).copy())
    degrees = 0.5 * np.arange(3)
    placed, counts = snow_placement.place_snow_by_height(
        fields, source, y=y, x=x, land=np.ones(y.shape, bool), statics=statics, soil_name=SOIL,
        positions=snow_placement.source_positions(45.0 + degrees, 7.0 + degrees, projected=False))
    return fields, {**fields, **placed}, counts


def test_a_valley_beside_one_glacier_point_is_bare_and_as_warm_as_its_bare_neighbours():
    before, after, counts = mapped(alpine_source(), 1.0, 1.4, height=800.0)
    assert before["SNOW"][0, 0] == pytest.approx(240.0) and after["SNOW"][0, 0] == 0.0
    # The bare points, at 1500 m, moved to the height of the source's terrain under the cell; the soil router's
    # elevation adjustment takes the column from there to the model's own height.
    under = before["SOURCE_OROGRAPHY"][0, 0]
    assert after["SKINTEMP"][0, 0] == pytest.approx(290.15 - 0.0065 * (under - 1500.0))
    assert after[SOIL][:, 0, 0] == pytest.approx([288.15 - 0.0065 * (under - 1500.0)] * 2)
    assert counts["placed_by_height"] == counts["cleared_by_height"] == 1


def test_the_glacier_itself_and_the_land_use_maps_ice_keep_their_snow():
    before, after, counts = mapped(alpine_source(), 1.0, 1.4, height=3200.0)
    assert counts == {} and after["SNOW"][0, 0] == before["SNOW"][0, 0]
    before, after, counts = mapped(alpine_source(), 1.0, 1.4, height=800.0, land_ice=True)
    assert counts == {} and after["SNOW"][0, 0] == before["SNOW"][0, 0]


def test_the_depth_is_lowered_with_the_water():
    before, after, _ = mapped(alpine_source(), 1.0, 1.4, height=2250.0, SNOWH=np.array([[0.8]]))
    share = after["SNOW"][0, 0] / before["SNOW"][0, 0]
    assert share == pytest.approx(0.5) and after["SNOWH"][0, 0] == pytest.approx(0.4)


def test_a_land_point_without_soil_takes_no_part():
    source = alpine_source()
    source[SOIL][:, 1, 2] = np.nan
    _, after, counts = mapped(source, 1.2, 1.4, height=800.0)
    assert after["SNOW"][0, 0] == 0.0 and np.isfinite(after["SKINTEMP"]).all() and counts["placed_by_height"] == 1


def glacier_source(clear_mm=0.0, clear_c=12.0):
    """Four by four points: ten metres of ice in one corner, interpolated over the points that touch it."""
    snow = np.full((4, 4), clear_mm)
    snow[:2, :2] = [[10000.0, 2500.0], [2500.0, 900.0]]
    soil = np.full((2, 4, 4), 273.15 + clear_c)
    soil[:, :2, :2] = 273.15
    return {"SNOW": snow, "SOURCE_OROGRAPHY": np.full((4, 4), 500.0), "LANDSEA": np.ones((4, 4)),
            "SKINTEMP": np.where(snow > 500.0, 272.15, 276.15 + clear_c), SOIL: soil}


def beside_the_glacier(source, at=1.4, **options):
    """One cell between the mark's neighbours and the clear points, 400 m above the source's terrain."""
    rows, columns = 64.0 + 0.25 * np.arange(4), -18.0 + 0.25 * np.arange(4)
    fields = {"SNOW": np.array([[1500.0]]), "SKINTEMP": np.array([[274.15]]), "SOURCE_OROGRAPHY": np.array([[500.0]]),
              SOIL: np.full((2, 1, 1), 273.65)}
    if "depth" in options:
        fields["SNOWH"] = np.array([[options.pop("depth")]])
    statics = snow_placement.SnowStatics(height=np.array([[900.0]]), land_ice=np.array([[options.pop("land_ice", False)]]))
    placed, counts = snow_placement.place_snow_by_height(
        fields, source, y=np.array([[at]]), x=np.array([[at]]), land=np.ones((1, 1), bool), statics=statics, soil_name=SOIL,
        positions=snow_placement.source_positions(rows, columns, projected=False), **options)
    return {**fields, **placed}, counts


def test_a_glaciers_ten_metres_of_ice_stay_on_the_glacier():
    after, counts = beside_the_glacier(glacier_source())
    assert after["SNOW"][0, 0] == 0.0 and counts["beside_a_glacier"] == counts["cleared_by_height"] == 1
    assert after["SKINTEMP"][0, 0] == pytest.approx(288.15) and after[SOIL][0, 0, 0] == pytest.approx(285.15)
    after, counts = beside_the_glacier(glacier_source(), land_ice=True)
    assert after["SNOW"][0, 0] == 1500.0 and counts == {}
    # With the mark itself among its points a cell as high as the mark keeps the ice, and one below it does not.
    for mark_height, kept in ((900.0, 1500.0), (901.0, 0.0)):
        source = glacier_source()
        source["SOURCE_OROGRAPHY"][0, 0] = mark_height
        assert beside_the_glacier(source, at=0.6)[0]["SNOW"][0, 0] == kept


@pytest.mark.parametrize("clear_c", [12.0, 1.0, -15.0])
def test_beside_a_glacier_the_clear_points_own_snow_stays_in_summer_and_in_winter(clear_c):
    after, counts = beside_the_glacier(glacier_source(clear_mm=40.0, clear_c=clear_c))
    assert after["SNOW"][0, 0] == pytest.approx(40.0) and counts["beside_a_glacier"] == 1
    assert after["SKINTEMP"][0, 0] == pytest.approx(288.15 if clear_c == 12.0 else 274.15, abs=0.5)   # cold ground stays


def test_bare_cold_ground_beside_a_glacier_keeps_20_mm_at_200_kg_m3():
    source = glacier_source(clear_mm=0.0, clear_c=-15.0)
    source["SNOWH"] = source["SNOW"] / 900.0
    after, counts = beside_the_glacier(source, depth=1500.0 / 900.0)
    assert after["SNOW"][0, 0] == pytest.approx(20.0) and after["SNOWH"][0, 0] == pytest.approx(0.10)
    assert after["SKINTEMP"][0, 0] == 274.15 and counts["cleared_by_height"] == 0


def test_beside_a_glacier_the_depth_comes_with_the_clear_points_snow():
    """The ice lies at 900 kg/m3 and the clear points' 40 mm at 200: the cell gets their 20 cm, not 40 mm of ice."""
    source = glacier_source(clear_mm=40.0, clear_c=-15.0)
    source["SNOWH"] = source["SNOW"] / np.where(source["SNOW"] > 500.0, 900.0, 200.0)
    after, _ = beside_the_glacier(source, depth=1500.0 / 900.0)
    assert after["SNOWH"][0, 0] == pytest.approx(0.20)


def test_the_nearest_point_is_found_over_the_date_line_and_in_a_projections_plane():
    at = snow_placement.source_positions([60.0], [179.75, 180.0, 180.25, 150.0], projected=False)
    here, *others = (at(0, k) for k in range(4))
    far = [float(np.linalg.norm(here - other)) for other in others]
    assert far[0] < far[1] < 0.01 < far[2]
    assert snow_placement.source_positions([0.0, 3.0], [0.0, 4.0], projected=True)(1, 1).tolist() == [3.0, 4.0]


def era5_snapshot():
    """ERA5's own field names and units: the glacier point of :func:`snapshot`, in metres, with four soil fields."""
    plain = snapshot()
    fields = {name: np.asarray(plain.fields[name]) for name in ("LANDSEA", "SKINTEMP")}
    fields["SNOW_EC"] = np.asarray(plain.fields["SNOW"]) / 1000.0
    fields["SOILGEO"] = 9.81 * np.asarray(plain.fields["SOURCE_OROGRAPHY"])
    for layer, name in enumerate(("ST000007", "ST007028", "ST028100", "ST100289")):
        fields[name] = np.asarray(plain.fields[SOIL])[layer]
    return Era5Snapshot(valid_time=plain.valid_time, levels_hpa=plain.levels_hpa, latitude=plain.latitude,
                        longitude=plain.longitude, fields=fields)


def _bridge_or_skip():
    """The starts below pass through the CPU preprocessing library; a machine without it (the cut's record stage) skips them."""
    try:
        from woof.ingest.cpu_backend import CpuPreprocessBackend
        CpuPreprocessBackend().weighted_combination
    except (OSError, AttributeError) as error:
        pytest.skip(f"CPU preprocessing bridge not loadable: {error}")


def test_era5s_snow_is_placed_where_the_route_passes_the_terrain_and_is_wrfs_average_elsewhere(capsys):
    from types import SimpleNamespace

    from woof.ingest.horiz import interpolate_era5_to_lambert

    _bridge_or_skip()
    shape, source = (30, 30), era5_snapshot()
    where = dict(backend="cpu", target_landmask=np.ones(shape, bool), source_orography_catalog=SimpleNamespace(
        snapshots=(source,), units={"SOILGEO": "m2 s-2"}))
    statics = snow_placement.SnowStatics(height=np.full(shape, 900.0), land_ice=np.zeros(shape, bool))
    plain = interpolate_era5_to_lambert(source, grid(), **where).fields
    covered = np.asarray(plain["SNOW_EC"]) >= 0.01
    assert covered.sum() > 100 and "placed by height" not in capsys.readouterr().err
    placed = interpolate_era5_to_lambert(source, grid(), snow_statics=statics, **where).fields
    assert float(np.asarray(placed["SNOW_EC"]).max()) == 0.0 and np.asarray(placed["SNOW_EC"]).dtype == np.float32
    for name in ("SKINTEMP", "ST000007", "ST100289"):
        before, after = np.asarray(plain[name]), np.asarray(placed[name])
        assert (after[covered] > before[covered]).all() and np.array_equal(after[~covered & (before == before.max())],
                                                                           before[~covered & (before == before.max())])
    assert "ERA5's snow placed by height on the 30x30 grid" in capsys.readouterr().err


def test_wrf_compat_and_a_cache_without_land_use_names_keep_era5s_average():
    grid_fields = dict(terrain=np.zeros((2, 2)), lu_index=np.full((2, 2), 15))
    make = snow_placement.SnowStatics.for_era5
    assert make(policy="wrf_compat", landuse_attrs={"ISICE": 15}, **grid_fields) is None
    assert make(policy=None, landuse_attrs=None, **grid_fields) is None
    assert make(policy=None, landuse_attrs={"ISICE": 15}, **grid_fields).land_ice.all()


def snapshot(**options):
    ny, nx = 12, 12
    plane = np.zeros((ny, nx))
    snow, height = plane.copy(), np.full((ny, nx), 1500.0)
    snow[6, 6], height[6, 6] = 400.0, 3000.0
    fields = {"LANDSEA": np.ones((ny, nx)), "SKINTEMP": np.where(snow > 0, 271.15, 290.15), "SNOW": snow,
              "SNOWH": snow / 400.0, "SOURCE_OROGRAPHY": height, SOIL: np.where(snow > 0, 273.15, 288.15)[None].repeat(4, 0)}
    return Era5Snapshot(valid_time=datetime(2026, 7, 7, 6), levels_hpa=np.array([1000.0]),
                        latitude=44.5 + 0.25 * np.arange(ny), longitude=6.0 + 0.25 * np.arange(nx), fields=fields, **options)


def grid():
    from woof.static.lambert import LambertGrid

    return LambertGrid(ref_lat=46.0, ref_lon=7.5, truelat1=36.0, truelat2=56.0, stand_lon=7.5, dx=3000.0, dy=3000.0,
                       e_we=31, e_sn=31)


@requires_wps_masked_chain_bridge
def test_the_horizontal_mapping_places_the_snow_only_for_a_source_that_asks(capsys):
    from woof.ingest.horiz import interpolate_era5_to_lambert

    shape = (30, 30)
    land = np.ones(shape, bool)
    statics = snow_placement.SnowStatics(height=np.full(shape, 900.0), land_ice=np.zeros(shape, bool))
    plain = interpolate_era5_to_lambert(snapshot(), grid(), backend="cpu", target_landmask=land)
    same = interpolate_era5_to_lambert(snapshot(), grid(), backend="cpu", target_landmask=land, snow_statics=statics)
    assert all(np.array_equal(plain.fields[name], same.fields[name]) for name in plain.fields)
    assert "placed by height" not in capsys.readouterr().err
    covered = np.asarray(plain.fields["SNOW"]) >= 10.0
    assert covered.sum() > 100                                  # one point's snow in a round spot of valley cells
    placed = interpolate_era5_to_lambert(snapshot(snow_placement="ifs"), grid(), backend="cpu", target_landmask=land,
                                         snow_statics=statics)
    assert float(np.asarray(placed.fields["SNOW"]).max()) == 0.0 == float(np.asarray(placed.fields["SNOWH"]).max())
    assert np.asarray(placed.fields["SNOW"]).dtype == np.float32
    assert float(np.asarray(placed.fields["SKINTEMP"])[covered].min()) > float(np.asarray(plain.fields["SKINTEMP"])[covered].min()) + 5
    assert "ifs's snow placed by height on the 30x30 grid" in capsys.readouterr().err


@requires_wps_masked_chain_bridge
def test_a_route_that_passes_no_terrain_is_refused_for_such_a_source():
    from woof.ingest.horiz import interpolate_era5_to_lambert

    with pytest.raises(ValueError, match="passed no terrain"):
        interpolate_era5_to_lambert(snapshot(snow_placement="ifs"), grid(), backend="cpu",
                                    target_landmask=np.ones((30, 30), bool))


def test_the_flag_survives_an_archive(tmp_path):
    for value in (None, "ifs"):
        snapshot(snow_placement=value).save_npz(tmp_path / "s.npz")
        assert Era5Snapshot.load_npz(tmp_path / "s.npz").snow_placement == value


# What a start says

def test_a_start_with_no_snow_field_says_so(capsys):
    snow_placement.announce_bare_ground("some-source")
    assert capsys.readouterr().err.startswith("warning: snow: the ground begins bare: some-source gives no snow water")
    snow_placement.announce_bare_ground()
    assert capsys.readouterr().err == ""                        # the plan review named it already


def test_the_soil_router_says_it_where_nobody_has(capsys):
    from woof.ingest.ruc_soil import preprocess_land_surface_soil

    with pytest.raises(Exception):                              # the line comes before anything else is read
        preprocess_land_surface_soil({"SKINTEMP": np.zeros((2, 2))}, sf_surface_physics=2, soil_type=None)
    assert "the ground begins bare: this source gives no snow water" in capsys.readouterr().err
    with pytest.raises(Exception):
        preprocess_land_surface_soil({"SNOW": np.zeros((2, 2))}, sf_surface_physics=2, soil_type=None)
    assert "begins bare" not in capsys.readouterr().err


def test_borrowed_snow_is_named_and_the_sources_own_is_not(capsys):
    record = {"fields": ["sea_ice_fraction", "snow_water_equivalent"], "source_id": "gfs-analysis",
              "data": [{"path": "/x/gfs.t00z.pgrb2.0p25.f000"}], "alignment": {"status": "PASS"}}
    snow_placement.announce_borrowed_snow([{**record, "fields": ["sea_ice_fraction"]}])
    assert capsys.readouterr().err == ""
    snow_placement.announce_borrowed_snow([record])
    assert "snow water and sea ice come from gfs.t00z.pgrb2.0p25.f000 (gfs-analysis)" in capsys.readouterr().err


def test_a_frames_density_becomes_the_snapshots_depth():
    from woof.mapped_source import _regular_snapshot_field_items

    def field(values, units):
        return SimpleNamespace(values=np.asarray(values, float), units=units, source_references=())

    plane = np.ones((2, 2))
    frame = SimpleNamespace(
        fields={"snow_water_equivalent": field(plane * 60, "kg m-2"), "snow_density": field(plane * 150, "kg m-3"),
                "land_fraction": field(plane, "1"), "soil_temperature": field(plane[None] * 270, "K"),
                "volumetric_soil_moisture": field(plane[None] * 0.3, "m3 m-3")},
        header=SimpleNamespace(source_id="ifs", initialization_policies={}), latitude=np.arange(2.0), longitude=np.arange(2.0))
    items = dict(_regular_snapshot_field_items(frame, np.ones((1, 2, 2)), soil_land_repair=None,
                                               initialize_absent_hydrometeors=False))
    assert items["SNOW"].tolist() == [[60.0] * 2] * 2 and items["SNOWH"] == pytest.approx(0.4)


# NCEP's global snow water, on every route that reads it

GFS_FIELD = {"gfs-pressure-grib2", "gdas-pgrb2-0p25-grib2", "gefs-ensemble-grib2", "gefs-v11-grib2", "gefs-v11-flat-grib2",
             "gefs-reforecast-grib2", "earth2-gdas-donor", "gdas-pgrb2-donor"}


def test_every_table_that_reads_ncep_global_snow_water_is_in_the_rule_and_no_other_is():
    """Breakage: GDAS, GEFS and every start that borrowed GFS's snow began with half the water of a GFS start.  A new table
    that reads NCEP's parameter (0, 1, 13) has to be put on one side or the other here."""
    readers = {}
    for path in sorted(AUTHORITIES.glob("*.mapping.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        rows = document["fields"].get("snow_water_equivalent", {}).get("selectors", ())
        if any((row.get("discipline"), row.get("category"), row.get("parameter")) == (0, 1, 13) for row in rows):
            readers[path.name[len("rw-wps-"):-len(".mapping.json")]] = document["name"]
    regional = {name for name in readers if name.split("-")[0] in ("hrrr", "rap", "rrfs", "nam218")} | {"earth2-hrrr-native-donor"}
    assert set(readers) - regional == GFS_FIELD
    assert {readers[name] for name in GFS_FIELD} == snow_placement.GFS_SNOW_WATER_TABLES


def test_the_factor_follows_who_gave_the_water():
    factor = snow_placement.gfs_snow_factor
    lent = {"source_id": "earth2-gfs-physical-analysis-donor", "fields": ["sea_ice_fraction", "snow_water_equivalent"]}
    ifs = "ecmwf-open-data-ifs-oper-0p25-grib2-native"
    assert factor(ifs, [lent]) == 2.0                                            # an IFS cycle before 20 Nov 2025 12Z
    assert factor(ifs, [{**lent, "fields": ["sea_ice_fraction"]}]) == 1.0        # a later one, with its own snow
    assert factor(ifs, [{**lent, "alignment": {"status": "UNPUBLISHED"}}]) == 1.0
    assert factor("ncep-gdas-pgrb2-0p25-grib2-native") == 2.0
    assert factor("ncep-gdas-pgrb2-0p25-grib2-native", convention="raw") == factor(ifs, [lent], convention="raw") == 1.0
    with pytest.raises(ValueError, match="'wps' or 'raw'"):
        factor(ifs, [lent], convention="double")


def composed(source_id, lenders=(), *, depth=False):
    """A composed bundle of one time: 30 mm of snow water, and 0.25 m of snow where the source gives a depth."""
    def field(values, units):
        return SimpleNamespace(values=np.asarray(values, float), units=units, source_references=())

    plane, block = np.ones((4, 4)), np.ones((2, 4, 4))
    fields = {"air_pressure": field(np.stack((plane * 9e4, plane * 5e4)), "Pa"), "air_temperature": field(block * 270, "K"),
              "terrain_height": field(plane * 100, "m"), "snow_water_equivalent": field(plane * 30, "kg m-2"),
              "land_fraction": field(plane, "1"), "soil_temperature": field(block * 270, "K"),
              "volumetric_soil_moisture": field(block * 0.3, "m3 m-3")}
    if depth:
        fields["snow_depth"] = field(plane * 0.25, "m")
    policies = {name: "explicit_zero_with_adapter_validation" for name in (
        "cloud_water_mixing_ratio", "rain_water_mixing_ratio", "cloud_ice_mixing_ratio", "snow_mixing_ratio",
        "graupel_or_hail_mixing_ratio")}
    header = SimpleNamespace(source_id=source_id, initialization_policies=policies,
                             grid=SimpleNamespace(projection="regular_latitude_longitude", parameters={}))
    frame = SimpleNamespace(valid_time=datetime(2026, 12, 19, 12), fields=fields, header=header,
                            latitude=np.arange(40.0, 44.0), longitude=np.arange(10.0, 14.0))
    return SimpleNamespace(frames=(frame,), contributing_sources=tuple(lenders), soil_layer_contract={"missing": {"land": "reject"}})


AIFS = ("ecmwf-aifs-single-oper-grib2-native",
        ({"source_id": "earth2-gfs-physical-analysis-donor", "fields": ("sea_ice_fraction", "snow_water_equivalent")},))


@pytest.mark.parametrize("source, depth, doubled", [
    (AIFS, False, True), (("ncep-gdas-pgrb2-0p25-grib2-native", ()), True, True),
    (("noaa-gefsv12-retrospective-mixed-grid-member", ()), False, True),
    (("ecmwf-open-data-ifs-oper-0p25-grib2-native", ()), False, False)], ids=["aifs", "gdas", "reforecast", "ifs"])
def test_the_mapped_route_doubles_once_and_keeps_a_published_depth(source, depth, doubled, capsys):
    from woof.mapped_composition import _RegularSnapshots
    from woof.ingest.snow_placement import SnowChoices
    from woof.mapped_direct import under_snow_choices

    series = _RegularSnapshots(composed(*source, depth=depth))
    water = lambda found: float(np.unique(found[0].fields["SNOW"]).item())
    plain, binding = under_snow_choices(series, SnowChoices())
    # However the series is sorted, sliced or selected, and however often it is read, the factor is applied once.
    assert {water(series), water(plain), water(plain), water(plain.sorted_by_valid_time()), water(plain[:1]),
            water(plain.select([0]))} == {60.0 if doubled else 30.0}
    said = capsys.readouterr().err
    assert said.count("is doubled, as WPS doubles it") == int(doubled)
    raw, kept = under_snow_choices(series, SnowChoices(water="raw"))
    assert {water(raw), water(raw.sorted_by_valid_time()), water(raw[:1]), water(raw.select([0]))} == {30.0}
    assert (binding, kept) == (({"gfs_snow_convention": "wps"}, {"gfs_snow_convention": "raw"}) if doubled else ({}, {}))
    if depth:
        assert np.unique(plain[0].fields["SNOWH"]) == np.unique(raw[0].fields["SNOWH"]) == 0.25
    else:
        assert "SNOWH" not in plain[0].fields
    assert under_snow_choices((1, 2), SnowChoices()) == ((1, 2), {})


def test_the_config_key_is_read_where_it_is_used():
    from woof import go_cli

    note = lambda source, **keys: go_cli.unread_gfs_ingest_note({"fetch": {"source": source}, "ingest": keys})
    for source in ("aifs", "gdas", "gefs", "aigfs", "aigefs", "ecmwf-open-data", "hafs-a"):
        assert note(source, gfs_snow_convention="raw") is None, source
        assert note(source, gfs_snow_convention="raw", lake_ice="wps") is None, source
        both = note(source, gfs_snow_convention="raw", gfs_lake_skin="wps")
        assert "gfs_lake_skin" in both and "gfs_snow_convention" not in both
    assert "gfs_snow_convention" in note("hrrr", gfs_snow_convention="raw")
