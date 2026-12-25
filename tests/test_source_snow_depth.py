"""The snow depth a start gets: its source's own, in agreement with its snow water, and WRF's where WRF is asked for."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_wps_masked_chain_bridge
import woof
from woof.case_data import cloud_fields_choice
from woof.ingest import snow_placement
from woof.ingest.snow_placement import MappedSnow, SnowChoices, source_snow_depth
from test_source_snow import AIFS, composed, era5_snapshot, grid

AUTHORITIES = Path(woof.__file__).parent / "authorities"
WRF = SnowChoices(depth="wrf")


def table(name, kind="mapping"):
    return json.loads((AUTHORITIES / f"rw-wps-{name}.{kind}.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def nothing_said():
    snow_placement._SAID.clear()
    yield
    snow_placement._SAID.clear()


# One point

def test_depth_and_water_agree_at_every_point():
    """Breakage: GEFS has points with 2 mm of water and no depth, and GDAS points denser than ice.  The land models divide
    the one by the other."""
    water = np.array([0.0, 0.0, 30.0, 2.0, 60.0, 5.0, np.nan])
    depth = np.array([0.0, 0.4, 0.10, 0.0, 0.05, 1.00, 0.2])
    made = source_snow_depth(water, depth)
    assert made[:2].tolist() == [0.0, 0.0] and np.isnan(made[6])          # no snow without water; no water known, no depth
    assert made[2] == pytest.approx(0.10)                                  # the source's own 300 kg/m3
    assert water[3] / made[3] == pytest.approx(200.0)                      # water without a depth
    assert water[4] / made[4] == pytest.approx(500.0) and water[5] / made[5] == pytest.approx(58.8)
    with pytest.raises(ValueError, match="different grids"):
        source_snow_depth(np.zeros((2, 2)), np.zeros(4))


def test_a_published_density_is_held_to_rucs_range_and_wrfs_choice_takes_it_as_it_is():
    make = snow_placement.snow_depth_from_density
    assert (30.0 / make(np.full(3, 30.0), [20.0, 300.0, 900.0])).tolist() == pytest.approx([58.8, 300.0, 500.0])
    assert (30.0 / make(np.full(3, 30.0), [20.0, 300.0, 900.0], held=False)).tolist() == pytest.approx([20.0, 300.0, 900.0])
    for bad in (5.0, 1200.0, np.nan):
        with pytest.raises(ValueError, match="10..1000"):
            make([30.0], [bad])
    assert make([0.0], [np.nan]).tolist() == [0.0]
    assert snow_placement.snow_water_from_density([0.0, 0.5], [np.nan, 120.0]).tolist() == [0.0, 60.0]


# A mapped start

IFS_LENT = ("earth2-pl13-q-ifs-netcdf", ({"source_id": "earth2-ifs-physical-analysis-donor", "fields": ("snow_water_equivalent",)},))
ERA5_LENT = ("ecmwf-era5-model-level-l137-grib2-native", (
    {"source_id": "ecmwf-era5-pressure-level-surface-donor-grib1-native", "fields": ("snow_water_equivalent",)},))
IFS = ("ecmwf-open-data-ifs-oper-0p25-grib2-native", ())
IFS_OLD = (IFS[0], AIFS[1])
#: A cycle with its own snow water: the lender's depth is still on the frame, and is not this water's.
IFS_BESIDE = (IFS[0], ({"source_id": "earth2-gfs-physical-analysis-donor", "fields": ("sea_ice_fraction", "snow_depth")},))
GFS = ("ncep-gfs-pgrb2-0p25-canonical-pressure", ())
GDAS, GDPS, HRRR = (("ncep-gdas-pgrb2-0p25-grib2-native", ()), ("msc-gdps-global-pressure-grib2-native", ()),
                    ("noaa-hrrr-conus-pressure-grib2-native", ()))


def snow(source, choices=SnowChoices(), **records):
    units = {"snow_water_equivalent": "kg m-2", "snow_depth": "m", "snow_density": "kg m-3", "land_fraction": "1"}
    frame = {name: SimpleNamespace(values=np.array([float(value)]), units=units[name]) for name, value in records.items()}
    return {name: float(value[0]) for name, value in MappedSnow.of(*source, choices).fields(frame).items()}


@pytest.mark.parametrize("source, records, now, wrf", [
    (AIFS, dict(snow_water_equivalent=30, snow_depth=0.24), {"SNOW": 60, "SNOWH": 0.24}, {"SNOW": 60}),
    (IFS_OLD, dict(snow_water_equivalent=30, snow_depth=0.24), {"SNOW": 60, "SNOWH": 0.24}, {"SNOW": 60}),
    (AIFS, dict(snow_water_equivalent=30), {"SNOW": 60}, {"SNOW": 60}),
    (GDAS, dict(snow_water_equivalent=30, snow_depth=0.24), {"SNOW": 60, "SNOWH": 0.24}, {"SNOW": 60, "SNOWH": 0.24}),
    (GFS, dict(snow_water_equivalent=30, snow_depth=0.24), {"SNOW": 60, "SNOWH": 0.24}, {"SNOW": 60}),
    (GDAS, dict(snow_water_equivalent=1, snow_depth=0.0), {"SNOW": 2, "SNOWH": 0.01}, {"SNOW": 2, "SNOWH": 0.0}),
    (IFS, dict(snow_water_equivalent=60, snow_density=150), {"SNOW": 60, "SNOWH": 0.4}, {"SNOW": 60, "SNOWH": 0.4}),
    (IFS_BESIDE, dict(snow_water_equivalent=60, snow_density=150, snow_depth=9), {"SNOW": 60, "SNOWH": 0.4}, {"SNOW": 60, "SNOWH": 0.4}),
    (IFS_BESIDE, dict(snow_water_equivalent=60, snow_depth=9), {"SNOW": 60}, {"SNOW": 60}),
    (IFS_LENT, dict(snow_water_equivalent=60, snow_density=150), {"SNOW": 60, "SNOWH": 0.4}, {"SNOW": 60}),
    (ERA5_LENT, dict(snow_water_equivalent=60, snow_density=150), {"SNOW": 60, "SNOWH": 0.4}, {"SNOW": 60}),
    (GDPS, dict(snow_depth=0.4, snow_density=150), {"SNOW": 60, "SNOWH": 0.4}, {"SNOW": 80, "SNOWH": 0.4}),  # real.exe's 200 kg/m3
    (HRRR, dict(snow_water_equivalent=60, snow_depth=0.1), {"SNOW": 60, "SNOWH": 0.1}, {"SNOW": 60, "SNOWH": 0.1}),
], ids=["aifs", "ifs-before-nov-2025", "aifs-old-file", "gdas", "gfs-staged", "gdas-no-depth", "ifs", "ifs-beside-a-lent-depth",
        "ifs-dec-2025",        "earth2-on-ifs", "era5-l137", "gdps", "hrrr"])
def test_the_depth_is_the_sources_own_and_wrfs_choice_is_the_start_of_3_0_19(source, records, now, wrf):
    assert snow(source, **records) == pytest.approx(now)
    assert snow(source, WRF, **records) == pytest.approx(wrf)


@pytest.mark.parametrize("source", [GFS, GDAS, AIFS], ids=["gfs-staged", "gdas", "aifs"])
def test_gfs_snow_on_sea_ice_keeps_gfss_water_and_depth(source):
    """GFS of 21 May 2024 12Z at 83.75 N 50 E: 330 kg/m3 as published, which is its ice model's constant."""
    ice = dict(snow_water_equivalent=120.5, snow_depth=0.36515, land_fraction=0)
    assert snow(source, **ice) == pytest.approx({"SNOW": 120.5, "SNOWH": 0.36515})
    assert snow(source, **{**ice, "land_fraction": 1}) == pytest.approx({"SNOW": 241.0, "SNOWH": 0.482})
    assert snow(source, WRF, **ice)["SNOW"] == 241.0                                  # WPS's rule, everywhere


def test_the_gfs_decoders_doubling_is_taken_back_on_sea_ice(tmp_path):
    from woof import gfs_direct
    root, point = tmp_path / "f000", {"SNOW": [[241.0, 241.0]], "SNOWH": [[0.36515, 0.36515]], "LANDSEA": [[0.0, 1.0]]}
    root.mkdir()
    for name in gfs_direct._THREE_D + gfs_direct._TWO_D:
        np.asarray(point.get(name, [[0.0, 0.0]]), "<f4").tofile(root / f"{name}.f32le")
    read = lambda **choice: gfs_direct._bridge_snapshot(
        tmp_path, datetime(2024, 5, 21, 12), 0, np.array([1000.0]), np.array([83.75]), np.array([50.0, 50.25]), 1, 2, **choice).fields
    now = read(source_depth=True)
    np.testing.assert_allclose(now["SNOW"], [[120.5, 241.0]], rtol=1e-6)
    np.testing.assert_allclose(now["SNOWH"], [[0.36515, 0.482]], rtol=1e-6)
    np.testing.assert_array_equal(read()["SNOW"], [[241.0, 241.0]])                   # snow_depth = "wrf"


def test_water_kept_as_published_keeps_its_published_depth():
    assert snow(GDAS, SnowChoices(water="raw"), snow_water_equivalent=30, snow_depth=0.02) == {"SNOW": 30.0, "SNOWH": 0.02}


@pytest.mark.parametrize("source, depth, bound", [
    (AIFS, True, {"gfs_snow_convention": "wps", "snow_depth": "wrf"}), (IFS, False, {})], ids=["aifs", "ifs"])
def test_a_preparation_binds_wrfs_choice_only_where_it_acts(source, depth, bound):
    from woof.mapped_composition import _RegularSnapshots
    from woof.mapped_direct import under_snow_choices

    series = _RegularSnapshots(composed(*source, depth=depth))
    plain, entries = under_snow_choices(series, SnowChoices())
    assert "snow_depth" not in entries and ("SNOWH" in plain[0].fields) == depth
    wrf, entries = under_snow_choices(series, WRF)
    assert entries == bound
    for found in (wrf, wrf.sorted_by_valid_time(), wrf[:1], wrf.select([0])):
        assert "SNOWH" not in found[0].fields


# The tables

def test_wrfs_choice_names_tables_that_publish_the_record_it_leaves_out():
    tables = {row["name"]: row["fields"] for row in (
        json.loads(path.read_text(encoding="utf-8")) for path in AUTHORITIES.glob("*.mapping.json"))}
    for name, record in snow_placement.WRF_LEAVES_OUT.items():
        assert tables[name][record]["optional"] is True, name            # an older file without it still starts


@pytest.mark.parametrize("name, record", [
    ("aifs-single-grib2", "snow_depth"), ("ecmwf-open-data-oper-grib2", "snow_depth"), ("ecmwf-ens-open-grib2", "snow_depth"),
    ("hafs-pressure-grib2", "snow_depth"), ("earth2-pl13-q-gfs-netcdf", "snow_depth"), ("earth2-sparse-r-gfs-netcdf", "snow_depth"),
    ("earth2-pl13-q-ifs-netcdf", "snow_density"), ("earth2-pl13-rh-netcdf", "snow_density"),
    ("era5-model-level-l137-grib2", "snow_density"), ("aigfs-gdas-hybrid-grib2", "snow_depth")])
def test_who_lends_the_water_lends_its_depth_or_density(name, record):
    (lender,) = [row for row in table(name, "composition")["field_sources"].values() if "snow_water_equivalent" in row["fields"]]
    assert record in lender["fields"] and record in table(name)["fields"]


def test_the_records_are_fetched():
    from woof.era5_arco import _SURFACE

    routes = json.loads(
        (AUTHORITIES / "rw-wps-fetch-routes.v1.json").read_text(encoding="utf-8"))["routes"]
    for name in ("ecmwf-open-data", "ecmwf-open-data-0p1", "ecmwf-ens", "aifs"):
        (donor,) = [row for row in routes[name]["donors"] if row["role"] == "seaice_data"]
        assert ["SNOD", "surface"] in donor["records"]["select"], name
    assert ["SNOD|CNWAT", "surface"] in routes["gfs-pressure"]["files"][0]["record_index"]["select"]
    for name in ("gem-gdps", "gem-rdps"):
        assert any({"SnowDepth", "SnowDensity"} <= set(row["names"]) for row in routes[name]["axes"]["field"]), name
    assert _SURFACE["snow_density"] == snow_placement.ERA5_SNOW_DENSITY


def test_a_lenders_optional_record_that_its_file_lacks_is_not_lent():
    from woof.mapped_composition import _not_lent

    donor = {"fields": {"snow_water_equivalent": {}, "snow_density": {"optional": True}}}
    both = ["snow_water_equivalent", "snow_density"]
    assert _not_lent(donor, both, set(both)) == []
    assert _not_lent(donor, both, {"snow_water_equivalent"}) == ["snow_density"]
    assert _not_lent(donor, both, {"snow_density"}) == []                # a required record is refused by the join


# ERA5's own route

def with_density(value=320.0):
    source = era5_snapshot()
    water = np.asarray(source.fields["SNOW_EC"])
    return source, replace(source, fields={**source.fields, "SNOW_DEN": np.where(water > 0, value, 100.0)})


def test_era5s_density_becomes_its_depth_and_wrfs_choice_is_the_file_without_it():
    bare, dense = with_density()
    made = snow_placement.era5_snow_depth(dense, "source").fields
    water = np.asarray(bare.fields["SNOW_EC"])
    assert set(made) == set(bare.fields) | {"SNOWH"}
    assert np.asarray(made["SNOWH"])[water > 0] == pytest.approx(1000.0 * water[water > 0] / 320.0)
    assert not np.asarray(made["SNOWH"])[water == 0].any()
    wrf = snow_placement.era5_snow_depth(dense, "wrf").fields
    assert set(wrf) == set(bare.fields)
    assert all(np.array_equal(wrf[name], bare.fields[name], equal_nan=True) for name in wrf)
    assert snow_placement.era5_snow_depth(bare, "source") is bare


@requires_wps_masked_chain_bridge
def test_a_cells_depth_goes_with_its_water_after_mapping_and_after_placing():
    from woof.ingest.horiz import interpolate_era5_to_lambert

    shape, (_, dense) = (30, 30), with_density()
    source = snow_placement.era5_snow_depth(dense, "source")
    where = dict(backend="cpu", target_landmask=np.ones(shape, bool), source_orography_catalog=SimpleNamespace(
        snapshots=(source,), units={"SOILGEO": "m2 s-2"}))
    # Half the grid lies high enough to keep the glacier's snow.
    statics = snow_placement.SnowStatics(height=np.where(np.arange(30) < 15, 900.0, 3000.0) * np.ones(shape),
                                         land_ice=np.zeros(shape, bool))
    for options in ({}, {"snow_statics": statics}):
        out = interpolate_era5_to_lambert(source, grid(), **where, **options).fields
        water, depth = 1000.0 * np.asarray(out["SNOW_EC"], float), np.asarray(out["SNOWH"], float)
        assert (water > 1).sum() > 20 and np.array_equal(depth > 0, water > 0)
        assert (water[water > 1] / depth[water > 1]) == pytest.approx(320.0, rel=1e-4)


# The config

def write(tmp_path, body):
    path = tmp_path / "case.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_wrf_compat_takes_wrfs_depth_and_a_declaration_wins(tmp_path):
    compat, plain = SimpleNamespace(water_temperature_policy="wrf_compat"), SimpleNamespace(water_temperature_policy=None)
    choose = snow_placement.snow_depth_choice
    assert (choose(None), choose(plain), choose(compat)) == ("source", "source", "wrf")
    assert choose(compat, "source") == "source" and choose(plain, "wrf") == "wrf"
    assert choose(SimpleNamespace(water_temperature_policy="wrf_compat", snow_depth="source")) == "source"
    cloud = cloud_fields_choice()  # this process's numerics decide it (tests/test_source_cloud_fields.py)
    assert SnowChoices.from_config(write(tmp_path, "[ingest]\nsnow_depth = \"wrf\"\n"), None) == replace(WRF, cloud=cloud)
    assert SnowChoices.from_config(write(tmp_path, "[ingest]\n"), None) == SnowChoices(cloud=cloud)
    with pytest.raises(ValueError, match="snow_depth in \\[ingest\\].*'source', 'wrf'"):
        SnowChoices.from_config(write(tmp_path, "[ingest]\nsnow_depth = \"measured\"\n"), None)


def test_the_key_says_where_it_changes_nothing():
    note = lambda source: snow_placement.unread_snow_depth_note({"fetch": {"source": source}, "ingest": {"snow_depth": "wrf"}})
    for source in ("gfs", "era5", "gdas", "gefs", "aifs", "aigfs", "ecmwf-open-data", "hafs-a", "gem-gdps"):
        assert note(source) is None, source
    for source in ("hrrr", "rap13", "icon-eu"):
        assert "changes nothing" in note(source), source
    assert snow_placement.unread_snow_depth_note({"fetch": {"source": "hrrr"}, "ingest": {}}) is None


def test_what_the_gfs_decoder_is_asked_for():
    """"wps" is the decoder's word for WRF's arithmetic on GFS's files: what a wrf_compat start has always asked for."""
    assert SnowChoices().gfs_decoder == "wps-source-depth"
    assert WRF.gfs_decoder == "wps"
    assert SnowChoices(water="raw").gfs_decoder == SnowChoices(water="raw", depth="wrf").gfs_decoder == "raw"
