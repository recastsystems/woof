"""A region from ERA5 reads its boundary times around the region, not the whole sphere.

THE BREAKAGE (a 3 km region from keyless ERA5 through `woof hex regional`, 3 Dec 2026): the ERA5 row's engine fetch
asked the ARCO store for the whole sphere (`--area=-90,0,90,360`) at every boundary time, and the region sat 18
minutes in its intermediate stage with nothing written.  One analysis time read whole is 2.3 GB; around a 400 km
region at 3 km it is 33 MB (18 Dec 2026).  ICON's boundary hours had been cut to the region since 0.7.7; ERA5's now
take the same window, through its fetch area, on the regional and country doors.  The start keeps the whole sphere,
as ICON's does.
"""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from woof.hex import init_sources, lbc_producer, regional_door
from woof.hex.init_sources import Cycle, load_table, plan_products, resolve_source

KENTUCKY = (22.9, 263.0, 52.4, 293.6)


def _row(name="era5"):
    return resolve_source(load_table(), name)


def _area_word(plans):
    (plan,) = [p for p in plans if p.transport == "engine-fetch"]
    words = [w for w in plan.fetch_args if w.startswith("--area=")]
    assert len(words) == 1, plan.fetch_args
    return words[0]


def test_without_a_window_era5_fetches_the_whole_sphere_as_before():
    assert _area_word(plan_products(_row(), Cycle.parse("2012-03-02T12"), None)) == "--area=-90,0,90,360"


def test_a_window_is_the_fetch_area():
    plans = plan_products(_row(), Cycle.parse("2012-03-02T13"), None, window=KENTUCKY)
    assert _area_word(plans) == "--area=22.9,263,52.4,293.6"


def test_a_window_wider_than_half_the_sphere_fetches_the_rows_own_area():
    # woof.fetch.parse_area reads a box wider than 180 degrees of longitude as the box around the other side.
    plans = plan_products(_row(), Cycle.parse("2012-03-02T13"), None, window=(10.0, 20.0, 60.0, 230.0))
    assert _area_word(plans) == "--area=-90,0,90,360"


def test_era5_takes_a_window_and_a_byte_range_row_does_not():
    assert init_sources.windows(_row("era5"))
    assert init_sources.windows(_row("icon"))
    assert not init_sources.windows(_row("gfs"))


def test_a_fetch_area_must_be_one_fetch_word_and_a_box():
    table = load_table()
    row = next(r for r in table["sources"] if r["id"] == "era5")
    product = next(p for p in row["products"] if p.get("transport") == "engine-fetch")
    assert product["area"] == [-90, 0, 90, 360] and "--area={area}" in product["fetch_args"]
    for broken in ({**product, "area": [90, 0, -90, 360]},
                   {**product, "fetch_args": [w for w in product["fetch_args"] if "{area}" not in w]}):
        bad = {**row, "products": [broken if p is product else p for p in row["products"]]}
        with pytest.raises(init_sources.InitSourceRefusal):
            init_sources.validate_row(bad)


def test_boundary_times_from_era5_are_cut_and_the_start_is_whole():
    commands = lbc_producer.source_endpoint_commands(
        source="era5", cycle="2012-03-02T12", hours=3, out_dir=Path("/tmp/x"), remap_window=KENTUCKY)
    assert not any(w.startswith("--remap-window=") for w in commands[0]["argv"])
    for item in commands[1:]:
        assert "--remap-window=22.9000,263.0000,52.4000,293.6000" in item["argv"]


def _value(tmp_path, **extra):
    row = regional_door.resolve_regional_source("era5")[1]
    return {"source": {"id": row["id"], "intermediate_row": None, "first_guess": row["first_guess"],
                       "display_name": row["display_name"]},
            "cycle": "2012-03-02T12", "lead_hours": 0, "boundary_interval_hours": 1, "hours": 12,
            "paths": {"met": str(tmp_path / "met"), "work": str(tmp_path)}, "point_deg": [37.67, -84.11],
            "radius_km": 400.0, "background_km": 96.0, "forecast_args": [], **extra}


def test_a_region_from_era5_plans_a_window_around_it_in_the_stores_longitudes(tmp_path):
    args = Namespace(stage="all", skip=[], workers=4, boundary_stream=None)
    south, west, north, east = regional_door._regional_stream_plan(args, _value(tmp_path))["boundary_window"]
    assert south < 37.67 < north and west < 360.0 - 84.11 < east
    assert 0.0 <= west and east < 360.0 and east - west <= init_sources.FETCH_AREA_MAX_LON_SPAN


@pytest.mark.parametrize("window, area, coverage", [
    (["--remap-window=22.9,263.0,52.4,293.6"], "--area=22.9,263,52.4,293.6", "regional"),
    ([], "--area=-90,0,90,360", None),
])
def test_init_source_fetches_the_window_it_is_given_and_decodes_it_as_a_region(tmp_path, monkeypatch, window, area,
                                                                                 coverage):
    # The mapped WPS export refuses a cropped frame as a whole-sphere init ("wps global init requires uncropped
    # longitude", the first windowed ERA5 boundary time, 18 Dec 2026): a windowed time is exported as a
    # region's, and the start, never windowed, stays a whole-sphere export.
    from woof.hex.cli import build_parser

    seen = {}

    class Decoded(Exception):
        pass

    def acquire(plans, *a, **k):
        seen["plans"] = plans
        return [{"role": "primary", "file": str(tmp_path / "era5-combined.nc")}], None

    def decode(row, inputs, cycle, out_dir, writer, **kwargs):
        seen["coverage"] = kwargs.get("coverage")
        raise Decoded

    for name in ("resolve_writer", "_resolve_mapped_writer", "resolve_vtable", "resolve_surface_input_vtable",
                 "prepare_producer_geog"):
        monkeypatch.setattr(init_sources, name, lambda *a, **k: None)
    monkeypatch.setattr(init_sources, "acquire_with_cold_soil", acquire)
    monkeypatch.setattr(init_sources, "decode", decode)
    args = build_parser().parse_args(["init-source", "--source", "era5", "--cycle", "2012-03-02T13",
                                      "--out-dir", str(tmp_path / "f001"), "--stop-after", "decode",
                                      "--soil-remap", "off", *window])
    with pytest.raises(Decoded):
        init_sources.run_init_source_command(args)
    assert _area_word(seen["plans"]) == area
    assert seen["coverage"] == coverage


def test_the_mapped_export_is_asked_for_a_region_only_when_the_fetch_was_cut():
    row = _row()
    assert init_sources.fetch_window_applies(row, KENTUCKY)
    assert not init_sources.fetch_window_applies(row, None)
    assert not init_sources.fetch_window_applies(row, (10.0, 20.0, 60.0, 230.0))
    assert not init_sources.fetch_window_applies(row, (-90.0, 0.0, 90.0, 360.0))


def test_a_window_on_a_row_with_nothing_to_cut_is_still_refused(tmp_path):
    from woof.hex.cli import build_parser

    args = build_parser().parse_args(["init-source", "--source", "gfs", "--cycle", "2026-12-12T06",
                                      "--out-dir", str(tmp_path / "x"), "--stop-after", "decode",
                                      "--remap-window=22.9,263.0,52.4,293.6"])
    with pytest.raises(init_sources.InitSourceRefusal, match="--remap-window applies"):
        init_sources.run_init_source_command(args)


def test_a_country_region_from_era5_cuts_its_boundary_times_and_reads_its_start_whole(tmp_path):
    import json
    import subprocess
    import sys

    argv = [sys.executable, "-m", "woof.hex.cli", "country", "--point", "37.670,-84.110", "--radius-km", "400",
            "--fine-dx-m", "3000", "--background-km", "96", "--cycle", "2012-03-02T12", "--hours", "6",
            "--history-every-minutes", "60", "--work-dir", str(tmp_path / "run"), "--skip", "score",
            "--stage", "plan", "--source", "era5", "--forecast-arg=--physics-suite=convection_permitting"]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-3000:]
    plan = json.loads(completed.stdout)
    south, west, north, east = plan["boundary_window"]      # in the store's longitudes, 0 to 360 E
    assert south < 37.67 < north and west < 360.0 - 84.11 < east and east - west <= 180.0
    words = [[w for w in item["argv"] if w.startswith("--remap-window=")] for item in plan["boundary_endpoints"]]
    assert words[0] == [] and all(len(w) == 1 for w in words[1:])
