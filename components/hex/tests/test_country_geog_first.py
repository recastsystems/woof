# SPDX-License-Identifier: Apache-2.0
"""A region on a producer suite reads its geography before it fetches a source hour. No card, no network.

THE BREAKAGE (a front-door run of a 0.6.0 build): ``woof hex country --source icon
--forecast-arg=--physics-suite=hrrrv5`` on a machine whose geography held the door's own datasets but not the fork
static's built the mesh and fetched and decoded seven ICON hours (186 s, 5.1 GB) before the init named the missing
datasets (modis_landuse_20class_15s).
"""
import argparse

import pytest

from woof.hex import country_door as door
from woof.hex.mpasphys.rrfs import cold_start_rrfs as cold

SUITE = "hrrrv5"
INIT = ["init", "--met", "MET:2026-11-15_12", "--static", "mesh.static.nc", "--grid", "mesh.grid.nc", "--out",
        "init.nc", "--start-time", "2026-11-15_12:00:00", "--nfglevels", "19", "--nfgsoillevels", "8",
        "--physics-suite", SUITE]


def _row():
    return cold.producer_for_suite(SUITE)[1]


def _geog(tmp_path, leave_out=()):
    root = tmp_path / "geog"
    root.mkdir()
    for name in cold.static_geog_datasets(_row()).values():
        if name not in leave_out:
            (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _args(geog, **given):
    return argparse.Namespace(geog=geog, static=None, **given)


@pytest.fixture(autouse=True)
def offline_geography(monkeypatch):
    """No network: the pinned fetch the door now makes (render-anywhere item 2) stages nothing here, so what a root
    cannot be given is still refused by name. ``fetched`` records each call."""
    from woof import geog_assets

    calls = []
    monkeypatch.setattr(geog_assets, "fetch_geog", lambda **given: calls.append(given) or 0)
    return calls


def test_the_door_fetches_the_land_use_a_stock_root_lacks_from_its_pinned_source(tmp_path, monkeypatch):
    """render-anywhere item 2 (hex 0.6.2, all five places): a stock root lacks modis_landuse_20class_15s (fetch-geog's
    default set leaves it out and the mirror does not carry it), and every hrrrv5 start stopped on it. The door now
    stages it from the source woof's table pins for it, then reads the root again."""
    from woof import geog_assets

    geog = _geog(tmp_path, leave_out=("modis_landuse_20class_15s",))
    calls = []

    def fetch(**given):
        calls.append(given)
        for name in given["datasets"]:
            (given["root"] / name).mkdir()
        return len(given["datasets"])

    monkeypatch.setattr(geog_assets, "fetch_geog", fetch)
    door.refuse_producer_geog_missing(_args(geog), {"commands": {"producer_init": list(INIT)}})
    assert [(c["root"], c["datasets"]) for c in calls] == [(geog, ("modis_landuse_20class_15s",))]
    pin = geog_assets.archive_for("modis_landuse_20class_15s")
    assert pin.archive_sha256 and pin.available_sources == ("ncar",)   # NCAR's own bytes, checked by sha256
    assert (geog / "modis_landuse_20class_15s").is_dir()


def test_init_source_stages_the_suite_geography_before_it_fetches_the_source(tmp_path, monkeypatch):
    """render-anywhere item 2: init-source fetched GFS (about 1.5 minutes) and only then refused for want of the
    15 s land use. It now reads the stock root (no --geog given), fetches what the fork static adds, and hands the
    root to the init, before any source byte moves."""
    from woof import geog_assets
    from woof.hex import init_sources

    root = _geog(tmp_path, leave_out=("modis_landuse_20class_15s",))
    monkeypatch.setattr(cold, "default_static_geog", lambda: root)
    staged = []
    monkeypatch.setattr(geog_assets, "fetch_geog", lambda **given: staged.append(given["datasets"])
                        or [(given["root"] / name).mkdir() for name in given["datasets"]])
    args = argparse.Namespace(physics_suite=SUITE, grid=tmp_path / "mesh.grid.nc", static=None, geog=None)
    assert init_sources.prepare_producer_geog(args) == root and args.geog == root
    assert staged == [("modis_landuse_20class_15s",)]
    plain = argparse.Namespace(physics_suite=None, grid=tmp_path / "mesh.grid.nc", static=None, geog=None)
    assert init_sources.prepare_producer_geog(plain) is None and plain.geog is None   # the door's own init


def test_the_fork_static_names_its_datasets():
    names = cold.static_geog_datasets(_row())
    assert "modis_landuse_20class_15s" in names.values() and names["soil_temperature"] == "soiltemp_era5_1deg"
    assert cold.static_geog_datasets(_row(), "islscp-i")["soil_temperature"] != names["soil_temperature"]


def test_a_whole_geography_passes(tmp_path):
    door.refuse_producer_geog_missing(_args(_geog(tmp_path)), {"commands": {"producer_init": list(INIT)}})


def test_a_missing_dataset_is_named_with_what_to_do(tmp_path):
    geog = _geog(tmp_path, leave_out=("modis_landuse_20class_15s",))
    with pytest.raises(cold.RrfsInitError, match=r"lacks modis_landuse_20class_15s, which the fork static reads "
                                                 r".*woof fetch-geog.*or point --geog at a root that has them"):
        door.refuse_producer_geog_missing(_args(geog), {"commands": {"producer_init": list(INIT)}})


def test_the_missing_datasets_come_with_the_exact_command(tmp_path):
    # 0.6.0 said "stage them with woof fetch-geog": its default set leaves these two out, so a user who ran it
    # met the same refusal again (seen with ArWen 3.0.3). The command must name them.
    geog = _geog(tmp_path, leave_out=("modis_landuse_20class_15s", "lai_modis_30s"))
    with pytest.raises(cold.RrfsInitError) as caught:
        door.refuse_producer_geog_missing(_args(geog), {"commands": {"producer_init": list(INIT)}})
    text = str(caught.value)
    names = text.split(" lacks ", 1)[1].split(", which", 1)[0].split(", ")
    assert set(names) >= {"modis_landuse_20class_15s"}
    assert f"woof fetch-geog --root {geog} --datasets {','.join(names)} " in text, text


def test_the_chosen_deep_soil_dataset_is_the_one_read(tmp_path):
    geog = _geog(tmp_path)   # holds the default (ERA5) deep-soil temperature only
    chosen = cold.static_geog_datasets(_row(), "islscp-i")["soil_temperature"]
    with pytest.raises(cold.RrfsInitError, match=f"lacks {chosen}"):
        door.refuse_producer_geog_missing(
            _args(geog), {"commands": {"producer_init": INIT + ["--deep-soil-temperature", "islscp-i"]}})


def test_other_suites_and_a_given_static_are_left_alone(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    door.refuse_producer_geog_missing(_args(empty), {"commands": {}})   # the door's own init: no producer
    given = argparse.Namespace(geog=empty, static=tmp_path / "fork.static.nc")
    door.refuse_producer_geog_missing(given, {"commands": {"producer_init": list(INIT)}})   # the init reads that file


def test_the_region_stops_before_its_first_source_hour(tmp_path, monkeypatch):
    def fetched(*a, **k):
        raise AssertionError("a source hour was fetched before the geography was read")

    monkeypatch.setattr(door, "_SourceBesideMesh", fetched)
    geog = _geog(tmp_path, leave_out=("modis_landuse_20class_15s",))
    args = _args(geog, work_dir=tmp_path / "work", endpoint_workers=None)
    value = {"commands": {"producer_init": list(INIT)}, "boundary_endpoints": []}
    with pytest.raises(cold.RrfsInitError, match="lacks modis_landuse_20class_15s"):
        door._prepare_region(args, value, status=None)
    assert not (tmp_path / "work").exists()


def test_the_init_still_says_it(tmp_path):
    geog = _geog(tmp_path, leave_out=("modis_landuse_20class_15s",))
    with pytest.raises(cold.RrfsInitError, match="lacks modis_landuse_20class_15s"):
        cold.static_job(_row(), grid=tmp_path / "g.nc", geog=geog, out=tmp_path / "s.nc",
                        valid_time="2026-11-15_12:00:00")
