"""ICON on DWD's v1 open-data tree: the icon row's new addresses, and the native ICON-EU and ICON-D2 rows.

THE BREAKAGE THIS PREVENTS: DWD stops serving /weather/nwp/{icon,icon-eu,icon-d2}/grib/... after 30 Nov 2026 (open-data
notices of 2 Sep, 3 Nov and 25 Nov 2026). Every hex start from ICON fetched from that tree, so every one would fail at
its download from 1 Dec. The v1 tree (/weather/nwp/v1/m/<model>/p/<PARAM>[/lvt1/<type>/lv1/<level>]/r/<run>/s/<step>
.grib2) serves one plain GRIB2 message per object: pressure in Pa, soil in metres (the first W_SO layer top is
spelled 0.0), static fields at step PT000H00M only. ICON-EU is published there on its native grid only (grid 62,
768,608 cells, the domain DWD enlarged on 6 Oct 2026), so hex reads it as it reads ICON global: gdt101_remap from the
cycle's own CLAT/CLON/FR_LAND, here onto a fixed regional window. The URLs below were each answered 200 by DWD for the
25 Nov 2026 18Z run (f000, f001, f006), and the windows were measured from that cycle's 12Z v1 CLAT/CLON.
"""
from __future__ import annotations

import argparse
import copy
import re
from datetime import datetime

import pytest

from woof.hex import init_sources as src
from woof.hex.packaged_intermediate import coverage_refusal

V1 = re.compile(r"^https://opendata\.dwd\.de/weather/nwp/v1/m/(icon|icon-eu|icon-d2)/p/[A-Z0-9_]+"
                r"(/lvt1/(100|106)/lv1/[0-9.]+)?/r/2026-11-25T12:00/s/PT\d{3}H00M\.grib2$")
CYCLE = src.Cycle(datetime(2026, 11, 25, 12))
#: gpuwm 3.0.7's windows (_ICON_EU_WINDOW: the box gdt101_remap admits, less halo and one step; _ICON_D2_WINDOW), which
#: the site's coverage uses too.
ENGINE_WINDOWS = {"icon-eu": (25.5625, -24.625, 70.875, 63.1875), "icon-d2": (44.0, 0.0, 57.3, 17.3)}


def _row(table, name):
    held = next(row.get("coverage", "global") for row in table["sources"] if row["id"] == name)
    return src.resolve_source(table, name, coverage=held)


@pytest.fixture(scope="module")
def table():
    return src.load_table()


@pytest.mark.parametrize("name", ["icon", "icon-eu", "icon-d2"])
@pytest.mark.parametrize("lead", [0, 6])
def test_every_object_is_a_v1_address_fetched_plain(table, name, lead):
    plans = src.plan_products(_row(table, name), CYCLE, None, lead)
    assert plans
    for plan in plans:
        assert V1.match(plan.url), plan.url
        assert plan.codec is None and plan.streams == 1
        # The local names keep the old grammar, so remap jobs, receipts and the Vtable read the same records.
        assert plan.filename.endswith(".grib2") and "regular-lat-lon" not in plan.filename
        step = "PT000H00M" if "_time-invariant_" in plan.filename else f"PT{lead:03d}H00M"
        assert plan.url.endswith(f"/s/{step}.grib2"), plan.url


def test_level_spellings_are_the_servers(table):
    by_name = {plan.filename: plan.url for plan in src.plan_products(_row(table, "icon"), CYCLE, None, 6)}
    assert by_name["icon_global_icosahedral_pressure-level_2026112512_006_850_T.grib2"] == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/T/lvt1/100/lv1/85000/r/2026-11-25T12:00/s/PT006H00M.grib2")
    assert by_name["icon_global_icosahedral_soil-level_2026112512_006_0_W_SO.grib2"].endswith(
        "/p/W_SO/lvt1/106/lv1/0.0/r/2026-11-25T12:00/s/PT006H00M.grib2")
    assert by_name["icon_global_icosahedral_soil-level_2026112512_006_5_T_SO.grib2"].endswith(
        "/p/T_SO/lvt1/106/lv1/0.005/r/2026-11-25T12:00/s/PT006H00M.grib2")
    assert by_name["icon_global_icosahedral_time-invariant_2026112512_CLAT.grib2"] == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon/p/CLAT/r/2026-11-25T12:00/s/PT000H00M.grib2")


def test_the_remap_selectors_are_unchanged_by_the_new_addresses(table):
    """The level in the remap selector is the GRIB2 scaled value, not the path's spelling (W_SO's first top is 0)."""
    plans = src.plan_products(_row(table, "icon"), CYCLE, None, 0)
    w_so = next(p for p in plans if p.filename.endswith("_0_W_SO.grib2"))
    assert w_so.remap["selector"] == "2,3,20,106,0,106,0.01"


def test_native_rows_declare_their_grids_and_published_fields(table):
    eu, d2 = _row(table, "icon-eu"), _row(table, "icon-d2")
    assert (eu["remap"]["mesh_cells"], d2["remap"]["mesh_cells"]) == (768608, 542040)
    assert eu["coverage"] == d2["coverage"] == "limited_area"
    eu_pa = [entry["pa"] for entry in eu["sets"]["pressure_levels"]]
    assert len(eu_pa) == 20 and eu_pa[0] == "5000" and "77500" in eu_pa
    assert [entry["hpa"] for entry in d2["sets"]["pressure_levels"]] == [
        "200", "250", "300", "400", "500", "600", "700", "850", "950", "975", "1000"]
    assert eu["first_guess"]["nfglevels"] == 21 and d2["first_guess"]["nfglevels"] == 12
    # ICON-EU publishes no FR_ICE; ICON-D2 publishes it at step 0 only.
    assert not any("FR_ICE" in p.filename for p in src.plan_products(eu, CYCLE, None, 0))
    assert any("FR_ICE" in p.filename for p in src.plan_products(d2, CYCLE, None, 0))
    assert not any("FR_ICE" in p.filename for p in src.plan_products(d2, CYCLE, None, 1))


@pytest.mark.parametrize("name, south, west, north, east", [
    ("icon-eu", 25.5, -24.6875, 70.9375, 63.25),
    ("icon-d2", 44.0, 0.0, 57.3, 17.3),
])
def test_the_remap_window_is_the_coverage_window_and_fits_the_remapper(table, name, south, west, north, east):
    row = _row(table, name)
    w, s, dx, dy, nx, ny = row["remap"]["target"].split()
    assert (float(w), float(s)) == (west, south)
    assert float(w) + float(dx) * (int(nx) - 1) == pytest.approx(east)
    assert float(s) + float(dy) * (int(ny) - 1) == pytest.approx(north)
    assert int(nx) * int(ny) <= 2_000_000  # gdt101_remap's MAX_TARGET
    window = row["coverage_window"]
    # The region check is the engine's and the site's window, inside the remap target.
    assert (window["south"], window["west"], window["north"], window["east"]) == ENGINE_WINDOWS[name]
    assert south <= window["south"] and west <= window["west"] and window["north"] <= north and window["east"] <= east


def test_regions_are_checked_against_the_native_domain(table):
    eu, d2 = _row(table, "icon-eu"), _row(table, "icon-d2")
    # Morocco: a 550 km reach from 31 N goes to 26.1 N, past the old lat-lon window (south edge 29.5 N) and inside
    # the enlarged native grid (cells from 24.86 N; the window from 25.5 N).
    assert coverage_refusal(eu, (31.0, -9.0), 550.0) is None
    assert coverage_refusal(eu, (51.0, 10.4), 600.0) is None
    assert coverage_refusal(eu, (70.5, 25.0), 600.0) is not None  # past the grid's own north edge, 71.6 N
    assert coverage_refusal(d2, (51.0, 10.4), 400.0) is None  # 400 km east of 10.4 E is 16.1 E
    assert coverage_refusal(d2, (40.2, -3.7), 300.0) is not None  # Iberia is not ICON-D2's


def test_a_global_mesh_refuses_the_limited_area_rows(table):
    for name in ("icon-eu", "icon-d2"):
        with pytest.raises(src.InitSourceRefusal, match="limited area"):
            src.resolve_source(table, name)
        assert src.resolve_source(table, name, coverage="limited_area")["id"] == name


def test_a_limited_area_table_row_must_declare_its_window(table):
    row = copy.deepcopy(_row(table, "icon-eu"))
    row.pop("coverage_window")
    with pytest.raises(src.InitSourceRefusal, match="coverage_window"):
        src.validate_row(row)


def test_init_source_takes_the_coverage_the_regional_door_passes():
    commands = argparse.ArgumentParser().add_subparsers()
    src.add_init_source_parser(commands)
    parser = commands.choices["init-source"]
    assert parser.parse_args(["--source", "icon-eu", "--coverage", "limited_area"]).coverage == "limited_area"
    assert parser.parse_args(["--source", "icon"]).coverage == "global"


def test_single_stream_objects_go_several_at_once(monkeypatch, tmp_path):
    """v1 objects carry no codec; declared streams 1, they still go SINGLE_STREAM_OBJECTS_AT_ONCE at a time."""
    import threading

    live, peak, lock, full = [0], [0], threading.Lock(), threading.Event()

    def fake_whole(plan, target, jobs=1):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            if live[0] == src.SINGLE_STREAM_OBJECTS_AT_ONCE:
                full.set()
        full.wait(20)  # every transfer stays open until the whole set is, however busy the machine is
        target.write_bytes(b"GRIB" + b"0" * 60)
        with lock:
            live[0] -= 1
        return {"url": plan.url}

    monkeypatch.setattr(src, "_fetch_whole", fake_whole)
    plans = [src.ProductPlan(role="primary", transport="https", filename=f"o{k}.grib2", url=f"https://h/o{k}",
                             index_url=None, streams=1) for k in range(16)]
    got = src.acquire(plans, tmp_path, CYCLE)
    assert [item["file"] for item in got] == [str(tmp_path / f"o{k}.grib2") for k in range(16)]
    assert peak[0] == src.SINGLE_STREAM_OBJECTS_AT_ONCE
