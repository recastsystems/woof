"""The kept store of a hex run (woof.hex.store_record): its views, its refusals, and a redraw from it alone.

The unit tests here need no engine. ``test_a_real_run_redraws_from_its_store_alone`` runs the real converter and
renderer on real history files when ``HEX_STORE_REAL`` names them (a JSON file: histories, mesh, init, start,
convert_exe, renderer_exe), keeps a store through the product door, locks the history files away and redraws."""

from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from woof.hex import store_record
from woof.hex.store_record import StoreError


def _lattice_mesh(fine_box=(30.0, 40.0, -125.0, -115.0), fine_km=25.0, coarse_km=200.0, step_deg=2.0):
    """A lattice of cells over the globe (4 neighbours each), coarse everywhere but a fine box."""

    lats = np.arange(-89.0, 89.0 + 1e-9, step_deg)
    lons = np.arange(-180.0, 180.0 - 1e-9, step_deg)
    lat, lon = np.meshgrid(lats, lons, indexing="ij")
    ny, nx = lat.shape
    south, north, west, east = fine_box
    inside = (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)
    spacing = np.where(inside, fine_km, coarse_km).astype(np.float64)
    index = np.arange(ny * nx).reshape(ny, nx)
    neighbours = np.stack([np.roll(index, 1, axis=1), np.roll(index, -1, axis=1),
                           np.vstack([index[:1], index[:-1]]), np.vstack([index[1:], index[-1:]])], axis=-1)
    return (np.radians(lat.ravel()), np.radians(lon.ravel()), spacing.ravel(),
            neighbours.reshape(-1, 4) + 1, np.full(ny * nx, 4))


def _window_numbers(window: str):
    assert window.startswith("latlon:")
    return [float(x) for x in window[len("latlon:"):].split(",")]


def test_a_refined_mesh_keeps_the_globe_and_its_fine_region_at_the_fine_spacing():
    plan = store_record.plan_from_arrays(*_lattice_mesh())
    names = [v["name"] for v in plan["views"]]
    assert names[0] == "global", names
    globe = plan["views"][0]
    assert globe["spacing_km"] <= 200.0 and globe["wraps"]
    fine = [v for v in plan["views"] if v["role"] == "tier"]
    assert fine, plan
    finest = fine[-1]
    # The fine cells are 25 km: the finest view samples them at 25 km or finer, over the whole fine box.
    assert finest["spacing_km"] <= 25.0
    w, e, s, n = finest["inside"]
    assert w <= -125.0 and e >= -115.0 and s <= 30.0 and n >= 40.0
    # Coarsest first, so a reader takes a point from the last view whose box holds it.
    spacings = [v["spacing_km"] for v in plan["views"]]
    assert spacings == sorted(spacings, reverse=True)


def test_every_window_partitions_its_bounds_as_the_converter_demands():
    for box, km in (((30.0, 40.0, -125.0, -115.0), 25.0), ((-35.0, -30.0, 17.0, 21.0), 3.0)):
        plan = store_record.plan_from_arrays(*_lattice_mesh(fine_box=box, fine_km=km))
        for view in plan["views"]:
            south, north, west, east, d = _window_numbers(view["window"])
            # rw-mpas window.rs axis(): the last point of first + k * step within 1e-9 degrees of the bound
            for first, last, count in ((south, north, view["ny"]), (west, east, view["nx"])):
                steps = round((last - first) / d)
                assert abs(first + steps * d - last) <= 1e-9, view["window"]
                assert steps + 1 == count
            assert view["nx"] <= store_record.SIDE_LIMIT and view["ny"] <= store_record.SIDE_LIMIT
            assert -90.0 <= south < north <= 90.0 and east - west < 360.0


def test_a_uniform_mesh_keeps_the_globe_only():
    lat, lon, spacing, cells, edges = _lattice_mesh()
    plan = store_record.plan_from_arrays(lat, lon, np.full_like(spacing, 100.0), cells, edges)
    assert [v["name"] for v in plan["views"]] == ["global"]
    assert "uniform mesh" in plan["notes"][0]


def test_a_limited_area_mesh_keeps_its_domain_at_its_finest_spacing():
    lat, lon, spacing, cells, edges = _lattice_mesh()
    keep = (np.degrees(lat) > 20) & (np.degrees(lat) < 50) & (np.degrees(lon) > -130) & (np.degrees(lon) < -60)
    plan = store_record.plan_from_arrays(lat[keep], lon[keep], np.full(int(keep.sum()), 3.0),
                                         cells[keep], edges[keep], limited_area=True)
    views = plan["views"]
    # 3 km over 30 x 70 degrees is more than the converter's 2,000 points a side: overlapping tiles, all at 3 km.
    assert {v["role"] for v in views} == {"domain"} and len(views) > 1
    assert all(v["spacing_km"] <= 3.0 for v in views)
    assert any("overlapping tiles" in note for note in plan["notes"])


def test_a_named_product_the_store_cannot_draw_is_refused_with_the_plane_it_lacks():
    rows = {"aod_550": ("direct", "missing", "not stored: aerosol_optical_depth_550"),
            "composite_reflectivity": ("direct", "renderable", ""),
            "mu_ecape": ("heavy", "renderable", "")}
    with pytest.raises(StoreError, match="aerosol_optical_depth_550"):
        store_record.checked_products("composite_reflectivity,aod_550", rows, set(), "tier-2p4km", heavy=False)
    with pytest.raises(StoreError, match="no plane wrf_mpas_nothing"):
        store_record.checked_products("var:wrf_mpas_nothing", rows, {"wrf_mpas_cape"}, "global", heavy=False)
    assert store_record.checked_products("var:mpas_cape", rows, {"wrf_mpas_cape"}, "global",
                                         heavy=False) == ["var:mpas_cape"]


def test_a_row_drawn_only_when_named_is_never_in_all(tmp_path):
    """The renderer's listing marks a row drawn only when named with a code starting "opt-in" (rw-wrfbatch
    NAMED_ONLY_CODE, the globe chart rows): the catalog reads it, ``all`` leaves the row out (so the hex table listing
    and every default tile run do), and a named one is drawn. Fails before: ``all`` took every renderable row."""
    fake = tmp_path / "rw_wrfbatch"
    fake.write_text("#!/bin/sh\nprintf 'PRODUCT\tmslp_10m_winds\tdirect\trenderable\tMSLP\trenderable\n"
                    "PRODUCT\tmslp_10m_wind_speed\tdirect\trenderable\tMSLP Isobars; a new row\topt-in-named-row\n"
                    "PRODUCT\tgefs_avg_x\tdirect\tmissing-fields\tnot stored\topt-in-ensemble-family\n'\n")
    fake.chmod(0o755)
    rows = store_record.catalog(fake, tmp_path, tmp_path / "work", heavy=False, env=dict(os.environ))
    assert rows["mslp_10m_wind_speed"][0] == store_record.OPT_IN_KIND
    assert rows["mslp_10m_winds"][0] == "direct"
    assert store_record.checked_products("all", rows, set(), "global", heavy=False) == ["mslp_10m_winds"]
    assert store_record.checked_products("mslp_10m_wind_speed", rows, set(), "global", heavy=False) == \
        ["mslp_10m_wind_speed"]
    from woof.hex import store_tiles
    assert store_tiles.table_products({"global": rows}, {"global": set()}, heavy=False) == ["mslp_10m_winds"]


def test_no_ecape_by_default():
    rows = {"composite_reflectivity": ("direct", "renderable", ""), "mu_ecape": ("heavy", "renderable", "")}
    assert store_record.checked_products("all", rows, set(), "global", heavy=False) == ["composite_reflectivity"]
    with pytest.raises(StoreError, match="--heavy"):
        store_record.checked_products("mu_ecape", rows, set(), "global", heavy=False)
    assert "mu_ecape" in store_record.checked_products("all", rows, set(), "global", heavy=True)


def test_no_heavy_plane_is_drawn_or_listed_by_default():
    """A store kept with --heavy holds the ECAPE family's planes; the renderer lists them as generic var: rows. `all`
    draws none of them, a named one is refused, and --heavy draws them (store-is-the-record proof 2, defect 4)."""

    rows = {"composite_reflectivity": ("direct", "renderable", ""),
            "var:ecape_el": ("generic", "renderable", "stored 2-D variable 'ecape_el'"),
            "var:ecape_lfc": ("generic", "renderable", "stored 2-D variable 'ecape_lfc'"),
            "var:wrf_ecape_cape": ("generic", "renderable", "stored 2-D variable 'wrf_ecape_cape'"),
            "var:wrf_ncape": ("generic", "renderable", ""),
            "var:wrf_mpas_cape": ("generic", "renderable", "the model's own CAPE: not heavy"),
            "sbecape": ("heavy", "renderable", "")}
    planes = {"ecape_el", "ecape_lfc", "wrf_ecape_cape", "wrf_ncape", "wrf_mpas_cape"}
    drawn = store_record.checked_products("all", rows, planes, "global", heavy=False)
    assert drawn == ["composite_reflectivity", "var:wrf_mpas_cape"], drawn
    for slug in ("var:ecape_el", "var:wrf_ecape_cape", "var:ncape", "sbecape"):
        with pytest.raises(StoreError, match="--heavy"):
            store_record.checked_products(slug, rows, planes, "global", heavy=False)
    with_heavy = store_record.checked_products("all", rows, planes, "global", heavy=True)
    assert {"var:ecape_el", "var:ecape_lfc", "var:wrf_ecape_cape", "sbecape"} <= set(with_heavy)
    # --only-drawable (the globe feed's way) names a heavy one instead of drawing it
    skipped: list[str] = []
    assert store_record.checked_products("var:ecape_el,composite_reflectivity", rows, planes, "global", heavy=False,
                                         skipped=skipped) == ["composite_reflectivity"]
    assert skipped and "--heavy" in skipped[0]
    assert store_record.is_heavy_plane("MU_ECAPE") and not store_record.is_heavy_plane("wrf_mpas_cape")


def test_hours_are_checked_against_the_store():
    assert store_record._parse_hours("all", [0, 1, 2]) == [0, 1, 2]
    assert store_record._parse_hours("f001,2", [0, 1, 2]) == [1, 2]
    assert store_record._parse_hours("0-1", [0, 1, 2]) == [0, 1]
    with pytest.raises(StoreError, match="no F007"):
        store_record._parse_hours("7", [0, 1, 2])


def _fake_store(tmp_path: Path, renderer: Path) -> Path:
    store = tmp_path / "out" / "ca" / "store"
    view = store / "tier-2p4km"
    run = view / "wrf" / "local_x_incremental_record"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"schema": "rw-store.run.v1", "hours": {
        "6": {"file": "f006.rws", "variables": ["composite_reflectivity", "wrf_mpas_cape"]}}}), encoding="utf-8")
    (run / "f006.rws").write_bytes(b"RWSTORE1")
    (view / "import.json").write_text(json.dumps({"schema": "rw-wrfbatch.saved-import.v1", "stored_slots": [6],
                                                  "frame_sources": [[6, "history.2026-11-22_06.00.00.nc"]]}),
                                      encoding="utf-8")
    plan = {"views": [{"name": "tier-2p4km", "role": "tier", "window": "latlon:36,40,-124,-118,0.0217",
                       "inside": [-124.0, -118.0, 36.0, 40.0], "nx": 10, "ny": 10, "spacing_km": 2.4}]}
    index = {"schema": store_record.SCHEMA, "case": "ca", "simulation_start": "2026-11-22_00:00:00",
             "label": "hex_ca", "plan": plan, "renderer": {"path": str(renderer), "sha256": "x"},
             "views": {"tier-2p4km": {"hours": [6]}}, "not_kept": []}
    (store / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return store


_FAKE_RENDERER = r'''#!{python}
import sys, json, pathlib
args = sys.argv[1:]
log = pathlib.Path({log!r})
with log.open("a") as f:
    f.write(json.dumps(args) + "\n")
if "--help" in args:
    print("usage: rw_wrfbatch --source-label TEXT --bare-frame W,E,S,N")
    sys.exit(0)
out = pathlib.Path(args[args.index("--out-dir") + 1]); out.mkdir(parents=True, exist_ok=True)
if "--list-products" in args:
    print("PRODUCT\tcomposite_reflectivity\tdirect\trenderable\t\t")
    print("PRODUCT\taod_550\tdirect\tmissing\tnot stored: aerosol_optical_depth_550\tmissing")
    sys.exit(0)
for slug in args[args.index("--products") + 1].split(","):
    png = out / f"d01_20261122_00z_f006_{{slug}}.png"
    png.write_bytes(b"\x89PNG fake")
    print(f"RENDERED {{slug}} {{png}}")
'''


def _renderer(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "renderer.log"
    exe = tmp_path / "rw_wrfbatch"
    exe.write_text(_FAKE_RENDERER.format(python=sys.executable, log=str(log)), encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe, log


@pytest.mark.skipif(os.name != "posix", reason="the stand-in renderer is a script with a shebang")
def test_a_redraw_files_maps_as_the_door_does_and_draws_nothing_it_cannot(tmp_path, monkeypatch):
    exe, log = _renderer(tmp_path)
    store = _fake_store(tmp_path, exe)
    basemap = tmp_path / "basemap"
    for part in ("natural_earth_10m", "natural_earth_110m", "us_counties_5m"):
        (basemap / part).mkdir(parents=True)
    monkeypatch.setattr(store_record.render_door, "resolve_basemap_dir", lambda exe, explicit: basemap)
    assert store_record.find_store(tmp_path / "out") == store
    summary = store_record.redraw(store, products="composite_reflectivity", hours="6", view="tier-2p4km",
                                  out=tmp_path / "maps")
    assert summary["drawn"] == 1 and not summary["refused"], summary
    assert (tmp_path / "maps" / "tier-2p4km" / "composite_reflectivity" / "2026-11-22"
            / "hex_ca_tier-2p4km_composite_reflectivity_f006.png").is_file()
    drawn = [json.loads(line) for line in log.read_text().splitlines()]
    draw = [a for a in drawn if "--products" in a][-1]
    # Every stored hour asked for: one renderer start for all of them.
    assert "--from-import" in draw and draw[draw.index("--frames") + 1] == "all"
    # A product the store lacks a plane for stops the redraw before any picture is drawn, naming the plane.
    log.write_text("")
    with pytest.raises(StoreError, match="aerosol_optical_depth_550"):
        store_record.redraw(store, products="composite_reflectivity,aod_550", hours="6", view="tier-2p4km",
                            out=tmp_path / "maps2")
    assert not any("--products" in json.loads(line) for line in log.read_text().splitlines())
    # A bare frame asks the renderer for the box and files one frame an hour per product.
    summary = store_record.redraw(store, products="composite_reflectivity", hours="6", out=tmp_path / "frames",
                                  bare_frame="-130,-110,30,45")
    assert (tmp_path / "frames" / "bare" / "composite_reflectivity" / "f006.png").is_file(), summary
    draw = [json.loads(line) for line in log.read_text().splitlines() if "--products" in line][-1]
    assert draw[draw.index("--bare-frame") + 1] == "-130,-110,30,45"


def test_the_products_door_keeps_the_store_unless_told_not_to():
    import argparse

    from woof.hex import products_door

    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    assert parser.parse_args([]).no_store is False
    assert parser.parse_args(["--no-store"]).no_store is True
    source = Path(products_door.__file__).read_text(encoding="utf-8")
    assert "store_record.keep_histories(record, histories)" in source


def test_the_product_stage_keeps_the_store_with_the_profile_the_forecast_door_was_asked(monkeypatch):
    """Values check fix 4: the product stage built its store Record with no keep profile, so a store it started was
    kept by the default whatever the forecast door was asked (--store-record-all was dropped). Fails before: the
    products door had no --store-record-all and the forecast door passed none."""

    import argparse
    from types import SimpleNamespace

    from woof.hex import forecast_door, products_door

    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    assert store_record.keep_profile_of(parser.parse_args(["--store-record-all"])) == "all"
    assert store_record.keep_profile_of(parser.parse_args([])) is None
    source = Path(products_door.__file__).read_text(encoding="utf-8")
    assert "keep_profile=store_record.keep_profile_of(args)" in source
    assert "keep_planes=store_record.reader_planes(forecast_dir)" in source
    seen = []
    monkeypatch.setattr(forecast_door, "products_command_for_this_install", lambda r, h, l: ["woof hex", "products"])
    monkeypatch.setattr(products_door, "label_argv", lambda a: [])
    monkeypatch.setattr(forecast_door, "start_detached_products", lambda r, h, command: seen.append(command) or 0)
    for record_all in (False, True):
        forecast_door.run_default_products(None, [], SimpleNamespace(store=True, record_all=record_all,
                                                                    products_detached=True))
    assert "--store-record-all" not in seen[0] and "--store-record-all" in seen[1], seen


def _real_case():
    path = os.environ.get("HEX_STORE_REAL")
    if not path:
        pytest.skip("HEX_STORE_REAL names no real case (histories, mesh, init, start, convert_exe, renderer_exe)")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_a_real_run_redraws_from_its_store_alone(tmp_path):
    """Keep a store from real history files, lock the files away, redraw, and compare with the same window drawn
    the old way (straight from the history files, the same renderer): byte for byte."""

    case = _real_case()
    histories = [Path(p) for p in case["histories"]]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    store_out = tmp_path / "products"
    common = ["--mesh", case["mesh"], "--init", case["init"], "--simulation-start", case["start"],
              "--convert-exe", case["convert_exe"], "--renderer-exe", case["renderer_exe"]]
    subprocess.run([sys.executable, "-m", "woof.hex", "store", "--history", *map(str, histories), "--out",
                    str(store_out), "--case", "ca", *common], check=True, env=env)
    store = store_record.find_store(store_out)
    index = store_record.read_index(store)
    view = next(v for v in index["plan"]["views"] if v["role"] == "tier")
    old = tmp_path / "old"
    subprocess.run([sys.executable, "-m", "woof.hex", "render", "--history", *map(str, histories), "--out", str(old),
                    "--window", view["window"], "--view", view["name"], "--grid-label",
                    store_record._grid_label(view), "--size", "1400x1000", "--series", "--products",
                    "composite_reflectivity", *common], check=True, env=env)
    folder = histories[0].parent
    mode = folder.stat().st_mode
    folder.chmod(0)
    try:
        summary = store_record.redraw(store, products="composite_reflectivity", view=view["name"],
                                      out=tmp_path / "redraw", renderer_exe=case["renderer_exe"])
    finally:
        folder.chmod(mode)
    assert summary["drawn"] == len(histories) and not summary["refused"], summary
    # The two routes name their files by their own label; a picture is its product and lead.
    redrawn = {"_".join(p.stem.split("_")[-3:]): p for p in (tmp_path / "redraw").rglob("*.png")}
    compared = 0
    for png in sorted((old / view["name"]).rglob("*.png")):
        again = redrawn["_".join(png.stem.split("_")[-3:])]
        assert again.read_bytes() == png.read_bytes(), png.name
        compared += 1
    assert compared == len(histories)


def test_a_box_west_of_greenwich_is_a_value_not_an_option():
    import argparse

    parser = argparse.ArgumentParser()
    store_record.add_store_parsers(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["redraw", "RUN", "--bare-frame", "-180,180,-90,90", "--products", "all"])
    assert args.bare_frame == "-180,180,-90,90"
    args = parser.parse_args(["redraw", "RUN", "--bare-frame", "-158,-114,27,49"])
    assert args.bare_frame == "-158,-114,27,49"


class _StubRecord:
    """A store that records what it was asked to keep."""

    def __init__(self, start: str):
        self.start = start
        self.kept: list[str] = []
        self.not_kept: list[str] = []

    def keep_hour(self, history):
        hour, _ = store_record.whole_hour(history, self.start)
        if hour is None:
            return []
        self.kept.append(Path(history).name)
        return [{"ok": True, "view": "global"}]

    def refresh_index(self, not_kept=None, catalogs=None, forecast=None):
        self.not_kept.extend(not_kept or ())
        if forecast is not None:
            self.forecast = forecast
        hours = sorted(store_record.whole_hour(Path(name), self.start)[0] for name in self.kept)
        return {"hours_in_every_view": hours, "bytes": 0}


def _died_forecast(folder: Path, start_hour: int = 12, hours: int = 5, durable: int = 4, rc: int = 137) -> None:
    """A forecast folder as a forecast killed part-way leaves it: ``hours`` whole histories, the first ``durable`` of
    them with their durable marks (the last was being written), and the door's end mark."""

    folder.mkdir(parents=True, exist_ok=True)
    for h in range(hours):
        name = f"history.2026-11-23_{start_hour + h:02d}.00.00.nc"
        (folder / name).write_bytes(b"")
        if h < durable:
            (folder / (name + store_record.DURABLE_SUFFIX)).write_text("{}", encoding="utf-8")
    (folder / store_record.FORECAST_ENDED).write_text(json.dumps({"rc": rc, "state": "died", "why": "killed"}))


def test_a_forecast_that_dies_keeps_every_whole_hour_on_disk_and_says_it_died(tmp_path):
    forecast = tmp_path / "fc"
    _died_forecast(forecast)
    record = _StubRecord("2026-11-23_12:00:00")
    summary = store_record.follow(record, forecast, poll_seconds=0.01, settle_seconds=3600.0,
                                  done_file=forecast / store_record.FORECAST_ENDED)
    # F000 to F003 are whole (durable marks); F004 was being written when the forecast was killed.
    assert record.kept == [f"history.2026-11-23_{12 + h:02d}.00.00.nc" for h in range(4)], record.kept
    block = record.forecast
    assert block["state"] == "died" and block["rc"] == 137
    assert block["hours_on_disk"] == [0, 1, 2, 3, 4] and block["hours_kept"] == [0, 1, 2, 3]
    assert list(block["not_kept"]) == ["4"] and "durable" in block["not_kept"]["4"]
    assert summary["forecast"] == block


def test_a_follow_ends_once_the_forecast_has_ended_even_when_an_hour_will_not_keep(tmp_path):
    forecast = tmp_path / "fc"
    _died_forecast(forecast, hours=2, durable=2)

    class Failing(_StubRecord):
        def keep_hour(self, history):
            if "13.00" in Path(history).name:
                return [{"ok": False, "view": "global", "refusal": "rw_mpas_convert exited 1: truncated"}]
            return super().keep_hour(history)

    record = Failing("2026-11-23_12:00:00")
    store_record.follow(record, forecast, poll_seconds=0.01, settle_seconds=3600.0,
                        done_file=forecast / store_record.FORECAST_ENDED)
    assert record.forecast["hours_kept"] == [0] and "truncated" in record.forecast["not_kept"]["1"]


def test_a_forecast_that_completed_is_recorded_as_completed(tmp_path):
    forecast = tmp_path / "fc"
    _died_forecast(forecast, hours=2, durable=2, rc=0)
    (forecast / store_record.FORECAST_ENDED).write_text(json.dumps({"rc": 0, "state": "completed"}))
    record = _StubRecord("2026-11-23_12:00:00")
    store_record.follow(record, forecast, poll_seconds=0.01, settle_seconds=3600.0,
                        done_file=forecast / store_record.FORECAST_ENDED)
    assert record.forecast["state"] == "completed" and record.forecast["hours_kept"] == [0, 1]


def test_a_live_cycles_done_line_is_read_as_the_forecasts_exit_status(tmp_path):
    done = tmp_path / ".forecast-done"
    done.write_text("rc -9\n")
    outcome = store_record.forecast_outcome(tmp_path, done, forecast_pid=None)
    assert outcome["state"] == "died" and outcome["rc"] == -9
    done.write_text("rc 0\n")
    assert store_record.forecast_outcome(tmp_path, done, forecast_pid=None)["state"] == "completed"


def test_the_mpas_route_receipt_tells_a_died_forecast_from_a_completed_one(tmp_path):
    finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(finished.stdout)
    (tmp_path / store_record.NATIVE_RECEIPT).write_text(json.dumps({"completed": False}))
    assert store_record.forecast_outcome(tmp_path, None, forecast_pid=dead)["state"] == "died"
    # A running forecast's receipt says completed: false too: without its process gone it is still running.
    assert store_record.forecast_outcome(tmp_path, None, forecast_pid=None)["state"] == "running"
    (tmp_path / store_record.NATIVE_RECEIPT).write_text(json.dumps({"completed": True}))
    assert store_record.forecast_outcome(tmp_path, None, forecast_pid=dead)["state"] == "completed"


@pytest.mark.skipif(os.name != "posix", reason="a real child process stands in for the follower")
def test_the_forecast_door_waits_for_its_follower_when_the_forecast_dies(tmp_path):
    """The door writes the end mark and waits for the follower (a stand-in that waits for the mark, records the
    forecast block in the store's index as the real one does, and exits); a completed forecast is not waited for."""

    from woof.hex import forecast_door

    out = tmp_path / "fc"
    out.mkdir()
    index = out / "products" / "case" / "store" / "index.json"
    script = (
        "import json, pathlib, sys, time\n"
        f"mark = pathlib.Path({str(out / store_record.FORECAST_ENDED)!r})\n"
        "while not mark.exists():\n    time.sleep(0.02)\n"
        "time.sleep(0.5)\n"
        f"index = pathlib.Path({str(index)!r}); index.parent.mkdir(parents=True)\n"
        "index.write_text(json.dumps({'forecast': {'state': 'died', 'hours_on_disk': [0, 1, 2, 3, 4], "
        "'hours_kept': [0, 1, 2, 3], 'not_kept': {'4': 'no durable mark'}}}))\n")
    child = subprocess.Popen([sys.executable, "-c", script])
    forecast_door._STORE_FOLLOWERS.append((child, out))
    forecast_door.finish_store_followers(137, "killed")
    assert child.poll() == 0, "the door returned before its follower had kept the hours"
    mark = json.loads((out / store_record.FORECAST_ENDED).read_text())
    assert mark["rc"] == 137 and mark["state"] == "died"
    # Completed: the mark is written and the door does not wait (the follower finishes CPU only, off the card).
    (out / store_record.FORECAST_ENDED).unlink()
    slow = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    forecast_door._STORE_FOLLOWERS.append((slow, out))
    forecast_door.finish_store_followers(0, "the forecast completed")
    assert slow.poll() is None and json.loads((out / store_record.FORECAST_ENDED).read_text())["state"] == "completed"
    slow.kill()
    slow.wait()


@pytest.mark.skipif(os.name != "posix", reason="a real child process stands in for the follower")
def test_the_door_does_not_wait_for_a_follower_it_could_not_tell(tmp_path):
    """A died forecast whose end mark cannot be written (a full disk): the follower learns the end only when the door
    exits, so the door returns instead of the two waiting for each other while the card is held."""

    from woof.hex import forecast_door

    out = tmp_path / "fc"
    (out / (store_record.FORECAST_ENDED + ".tmp")).mkdir(parents=True)   # the mark cannot be written
    untold = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    forecast_door._STORE_FOLLOWERS.append((untold, out))
    started = time.monotonic()
    try:
        forecast_door.finish_store_followers(1, "Disk quota exceeded")
        assert time.monotonic() - started < 30 and untold.poll() is None
        assert not (out / store_record.FORECAST_ENDED).exists()
    finally:
        untold.kill()
        untold.wait()


def test_the_follower_is_a_cpu_only_tail_the_card_runner_leaves_to_finish():
    from woof.hex import forecast_door

    source = Path(forecast_door.__file__).read_text(encoding="utf-8")
    start = source.index("def start_store_follower(")
    body = source[start:source.index("\ndef ", start + 10)]
    assert 'CUDA_VISIBLE_DEVICES=""' in body and 'WOOF_CARD_TAIL="keep"' in body and "--forecast-done" in body


def test_an_hour_is_kept_as_soon_as_its_durable_mark_appears(tmp_path):
    """Hex history speed T8: the 15 km L127 hours were kept only after the next hour existed or a minute of quiet; a
    forecast that writes durable marks has its hour kept within seconds of the mark, with no later hour on disk."""
    import threading
    import time as _time

    forecast = tmp_path / "fc"
    forecast.mkdir()
    (forecast / store_record.DURABLE_PROTOCOL).write_text("gpuwm.hex-history-durable/v1\n")
    name = "history.2026-11-23_12.00.00.nc"
    (forecast / name).write_bytes(b"")
    record = _StubRecord("2026-11-23_12:00:00")
    kept_at = []
    keep = record.keep_hour
    record.keep_hour = lambda history: (kept_at.append(_time.monotonic()), keep(history))[1]
    summary = {}
    follower = threading.Thread(target=lambda: summary.update(store_record.follow(
        record, forecast, poll_seconds=30.0, settle_seconds=3600.0, until_hour=0, forecast_pid=os.getpid())))
    follower.start()
    _time.sleep(0.5)
    assert record.kept == []          # whole only with its mark: not kept before it
    marked = _time.monotonic()
    (forecast / (name + store_record.DURABLE_SUFFIX)).write_text("{}")
    follower.join(timeout=15)
    assert not follower.is_alive(), "the hour was not kept at its mark"
    assert record.kept == [name] and summary["kept_hours"] == [0]
    assert kept_at[0] - marked <= 5.0


@pytest.mark.skipif(not hasattr(os, "wait4"), reason="wait4 measures a child's own CPU")
def test_a_view_hours_tools_report_their_own_cpu():
    result, measured = store_record._run_measured(
        [sys.executable, "-c", "import sys, time\nt = time.process_time()\nwhile time.process_time() - t < 0.3: pass\n"
                               "print('out'); print('err', file=sys.stderr); sys.exit(3)"], dict(os.environ))
    assert result.returncode == 3 and result.stdout.strip() == "out" and result.stderr.strip() == "err"
    assert measured["cpu_seconds"] >= 0.25 and measured["cores"] > 0 and measured["max_rss_mb"] > 0


def test_a_30_minute_run_keeps_every_whole_hour_and_names_the_frames_between(tmp_path):
    start = "2026-11-23_12:00:00"
    names = [f"history.2026-11-23_{h:02d}.{m:02d}.00.nc" for h in (12, 13, 14) for m in (0, 30)]
    for name in names:
        (tmp_path / name).write_bytes(b"")
    assert store_record.whole_hour(tmp_path / names[1], start) == (None, "2026-11-23_12:30:00")
    assert store_record.whole_hour(tmp_path / names[2], start)[0] == 1
    record = _StubRecord(start)
    summary = store_record.keep_histories(record, [tmp_path / n for n in names])
    assert record.kept == [names[0], names[2], names[4]] and summary["between_hours"] == 3
    assert any(store_record.BETWEEN_HOURS_MARK in line for line in record.not_kept)


def test_follow_started_before_the_forecast_waits_for_its_first_history(tmp_path):
    import threading
    import time as _time

    from woof.hex.products_door import FORECAST_RECEIPT

    forecast = tmp_path / "fc"  # does not exist yet: the driver makes it
    start = "2026-11-23_12:00:00"

    def forecast_run():
        _time.sleep(0.3)
        forecast.mkdir()
        for h in range(3):
            (forecast / f"history.2026-11-23_{12 + h:02d}.00.00.nc").write_bytes(b"")
            (forecast / f"history.2026-11-23_{12 + h:02d}.30.00.nc").write_bytes(b"")
            _time.sleep(0.2)
        (forecast / FORECAST_RECEIPT).write_text("{}", encoding="utf-8")

    writer = threading.Thread(target=forecast_run)
    writer.start()
    record = _StubRecord(start)
    summary = store_record.follow(record, forecast, poll_seconds=0.05, settle_seconds=3600.0)
    writer.join()
    assert summary["kept_hours"] == [0, 1, 2], summary
    assert summary["between_hours"] == 3


def test_a_follow_whose_forecast_died_with_no_history_keeps_nothing_and_says_so(tmp_path):
    finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(finished.stdout)
    assert store_record._wait_for_first_history(tmp_path / "fc", forecast_pid=dead, poll_seconds=0.01) is None


def test_every_cell_is_read_at_its_own_resolution():
    lat, lon, spacing, cells, edges = _lattice_mesh()
    lat_deg = np.degrees(lat)
    # A stray fine patch too small to be a tier (MIN_TIER_CELLS), and finer cells round the north pole.
    patch = (np.abs(lat_deg - 10.0) <= 2.0) & (np.abs(np.degrees(lon) - 60.0) <= 2.0)
    spacing = np.where(patch, 40.0, spacing)
    spacing = np.where(lat_deg >= 88.0, 60.0, spacing)
    plan = store_record.plan_from_arrays(lat, lon, spacing, cells, edges)
    coverage = plan["coverage"]
    assert coverage["cells_read_coarser_than_factor"] == 0, (coverage, plan["notes"])
    assert coverage["worst_ratio"] <= store_record.COVER_FACTOR
    assert any(v["role"] == "fill" for v in plan["views"]), [v["name"] for v in plan["views"]]
    spacings = [v["spacing_km"] for v in plan["views"]]
    assert spacings == sorted(spacings, reverse=True)


@pytest.mark.skipif(os.name != "posix", reason="the stand-in renderer is a script with a shebang")
def test_a_bare_frame_redraw_asks_the_renderer_what_has_a_bare_frame(tmp_path, monkeypatch):
    exe, log = _renderer(tmp_path)
    store = _fake_store(tmp_path, exe)
    basemap = tmp_path / "basemap"
    for part in ("natural_earth_10m", "natural_earth_110m", "us_counties_5m"):
        (basemap / part).mkdir(parents=True)
    monkeypatch.setattr(store_record.render_door, "resolve_basemap_dir", lambda exe, explicit: basemap)
    store_record.redraw(store, products="composite_reflectivity", hours="6", out=tmp_path / "frames",
                        bare_frame="-130,-110,30,45")
    listed = [a for a in (json.loads(line) for line in log.read_text().splitlines()) if "--list-products" in a]
    assert listed and all(a[a.index("--bare-frame") + 1] == "-130,-110,30,45" for a in listed)


def test_the_forecast_door_keeps_the_store_while_the_forecast_runs():
    from types import SimpleNamespace

    from woof.hex import forecast_door

    off = SimpleNamespace(preflight=False, store=False)
    assert forecast_door.start_store_follower(off, out=Path("x"), mesh=Path("m"), init=None, start=None,
                                              case=None) is None
    preflight = SimpleNamespace(preflight=True, store=True)
    assert forecast_door.start_store_follower(preflight, out=Path("x"), mesh=Path("m"), init=None, start=None,
                                              case=None) is None
    source = Path(forecast_door.__file__).read_text(encoding="utf-8")
    # Started before the driver integrates, on both routes.
    assert source.index("start_store_follower(arguments, out=request.out") < source.index(
        "rc = int(driver.main(driver_argv))\n        else:")
    assert source.index("start_store_follower(\n                arguments, out=Path(arguments.out)") < source.index(
        "lambda: run_native_physics(arguments, native_config, native_text)")


def test_only_drawable_draws_what_it_can_and_names_the_rest():
    rows = {"aod_550": ("direct", "missing", "not stored: aerosol_optical_depth_550"),
            "composite_reflectivity": ("direct", "renderable", ""),
            "precipitation_type": ("direct", "excluded", "a composed canvas of 4 panels, not one field")}
    skipped: list[str] = []
    slugs = store_record.checked_products("composite_reflectivity,aod_550,precipitation_type", rows, set(), "global",
                                          heavy=False, skipped=skipped)
    assert slugs == ["composite_reflectivity"]
    assert any("aerosol_optical_depth_550" in s for s in skipped) and any("composed canvas" in s for s in skipped)


# ------------------------------------------------------------------------------------- globe keep (27 Nov 2026)

_PROFILE_IMPORTER = r'''#!{python}
import sys
args = sys.argv[1:]
known = {{"profile": {{"--keep-profile"}}, "True": {{"--keep-profile", "--keep-planes"}}}}.get("{speaks}", set())
i = 0
while i < len(args):
    a = args[i]
    if a == "--abi":
        print("gpuwm-rw-wrfbatch-catalog-v1\tPRODUCT")
        sys.exit(0)
    if a in known:
        i += 2
        continue
    print(f"unknown option {{a}}", file=sys.stderr)
    sys.exit(2)
'''


def _importer(tmp_path: Path, speaks) -> Path:
    """A stand-in importer: ``True`` takes --keep-profile and --keep-planes (the close build), ``"profile"`` only
    --keep-profile (the fold build), ``False`` neither (the release's pinned build)."""

    exe = tmp_path / {True: "new", "profile": "fold", False: "old"}[speaks] / "rw_wrfbatch"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(_PROFILE_IMPORTER.format(python=sys.executable, speaks=speaks), encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def _record(tmp_path: Path, renderer: Path, **kw) -> store_record.Record:
    convert = renderer.with_name("rw_mpas_convert")
    convert.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    convert.chmod(convert.stat().st_mode | stat.S_IXUSR)
    views = kw.pop("views", None) or [{"name": "global", "role": "globe", "window": "latlon:-90,90,-180,179.6,0.4",
                                       "inside": [-180, 180, -90, 90], "nx": 900, "ny": 451, "spacing_km": 44.0,
                                       "points": 405900}]
    return store_record.Record(tmp_path / kw.pop("case", "case"), mesh=tmp_path / "absent.grid.nc", init=None,
                               start="2026-11-25_00:00:00", case="case", convert_exe=convert, renderer_exe=renderer,
                               views=views, cpu_threads=8, **kw)


@pytest.mark.skipif(os.name != "posix", reason="the stand-in importer is a script with a shebang")
def test_no_default_keep_passes_heavy_and_the_globe_profile_is_asked_by_name(tmp_path):
    """Plan section 0, builder C: no default keep command line carries --heavy (the ECAPE family takes an hour's
    import from 36 s to 98 s at 60 km), the default keep passes the 'globe' profile by name, --record-all keeps
    'all' (the importer's own default, no flag), and an importer that predates profiles is refused by name rather
    than keeping everything instead."""

    new = _importer(tmp_path, speaks=True)
    record = _record(tmp_path, new)
    assert record.keep_profile == "globe"
    command = record.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
    assert "--heavy" not in command and command[command.index("--keep-profile") + 1] == "globe", command
    assert command[-1] == str(tmp_path / "frame")
    assert json.loads((record.root / "index.json").read_text())["renderer"]["keep_profile"] == "globe"
    every = _record(tmp_path, new, case="case-all", keep_profile="all")
    command = every.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
    assert "--heavy" not in command and "--keep-profile" not in command
    heavy = _record(tmp_path, new, case="case-heavy", heavy=True)
    assert "--heavy" in heavy.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
    # Asked for by name, the profile is refused by an importer that predates it rather than keeping everything.
    old = _record(tmp_path, _importer(tmp_path, speaks=False), case="case-old", keep_profile="globe")
    with pytest.raises(StoreError, match="--record-all"):
        old.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
    # A store keeps the profile it was started with.
    again = _record(tmp_path, new, keep_profile="all")
    assert again.keep_profile == "globe"


@pytest.mark.skipif(os.name != "posix", reason="the stand-in importer is a script with a shebang")
def test_the_default_keep_falls_back_by_name_on_the_bridges_a_release_pins(tmp_path, monkeypatch, capsys):
    """Values check fix 1 (the release blocker, 27 Nov 2026): the release pins an importer with no keep profiles and a
    converter with no --views, and the two new defaults refused both, so an installed hex kept no store and made no
    globe. Fails before: every default keep on those bridges was refused. Now the default is the fastest the bridges
    keep, said in the log and the index; asked for by name, each is still refused by name."""

    for speaks in (False, "profile"):
        record = _record(tmp_path, _importer(tmp_path, speaks=speaks), case=f"case-{speaks}")
        assert record.keep_profile == "all" and record.keep_route == "frame", speaks
        command = record.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
        assert "--keep-profile" not in command and "--keep-planes" not in command and "--heavy" not in command
        index = json.loads((record.root / "index.json").read_text())
        assert index["renderer"]["keep_profile"] == "all"
        assert set(index["keep_chosen"]) == {"keep_profile", "keep_route"}, index["keep_chosen"]
    said = capsys.readouterr().out
    assert said.count("STORE default keep:") == 4 and "'all' profile" in said and "frame route" in said
    with pytest.raises(StoreError, match="--keep-planes"):
        _record(tmp_path, _importer(tmp_path, speaks="profile"), case="fold-globe",
                keep_profile="globe").profile_flags()
    # The close build with a converter that takes --views keeps the fast defaults, and says nothing.
    monkeypatch.setattr(store_record, "converter_takes_views", lambda exe: True)
    capsys.readouterr()
    record = _record(tmp_path, _importer(tmp_path, speaks=True), case="case-new")
    assert (record.keep_profile, record.keep_route, record.keep_chosen) == ("globe", "views-all", {})
    command = record.import_command(tmp_path / "v", tmp_path / "w", tmp_path / "frame")
    assert command[command.index("--keep-profile") + 1] == "globe"
    assert "wrf_snow_level_ft" in command[command.index("--keep-planes") + 1].split(",")
    assert "STORE default keep:" not in capsys.readouterr().out


def test_hex_own_var_maps_are_kept_beside_the_globe_profile(tmp_path):
    """Values check fix 3: the globe profile left out wrf_snow_level_ft, so the products door's high-ground map
    var:wrf_snow_level_ft could not be redrawn from a default store. Every var: map of the door's own tables is a kept
    plane (read from the tables, so a new row is kept with no edit), a chemistry run's species too, and never a heavy
    one. Fails before: no reader list existed and the importer was given none."""

    from woof.hex import chem_transport, products_door

    planes = store_record.reader_planes()
    offered = {slug[4:] for _why, _test, maps in products_door.REGIME_PRODUCTS for slug in maps
               if slug.startswith("var:")}
    assert offered and offered <= set(planes) and "wrf_snow_level_ft" in planes, planes
    assert not [p for p in planes if store_record.is_heavy_plane(p)]
    receipt = tmp_path / "chemistry-receipt.json"
    receipt.write_text(json.dumps({"schema": chem_transport.SCHEMA, "species": [
        {"name": "smoke", "dry_deposition_m_s": 0.001, "settling_m_s": 0.0, "mass_extinction_m2_kg": 4000.0}]}))
    species = {s[4:] for s in chem_transport.product_slugs(tmp_path)}
    assert "wrf_smoke_column_mass" in species and species <= set(store_record.reader_planes(tmp_path))
    assert set(store_record.reader_planes(tmp_path / "no-run")) == set(planes)


def test_a_store_a_refused_keep_left_empty_is_kept_with_the_right_build(tmp_path):
    """Values check fix 2: a keep refused for its bridge left an empty store stamped with that bridge, and every later
    keep with the right one was refused ("one store holds one build's hours"). Fails before. A store that holds an
    hour still refuses another build."""

    first = tmp_path / "a" / "rw_wrfbatch"
    first.parent.mkdir()
    first.write_text("#!/bin/sh\nexit 1\n")
    second = tmp_path / "b" / "rw_wrfbatch"
    second.parent.mkdir()
    second.write_text("#!/bin/sh\nexit 0\n")
    _record(tmp_path, first, keep_profile="all")
    record = _record(tmp_path, second, keep_profile="all")
    index = json.loads((record.root / "index.json").read_text())
    assert index["renderer"]["sha256"] == record.renderer_sha and index["renderer"]["path"] == str(second)
    index["views"]["global"]["hours"] = [0]
    (record.root / "index.json").write_text(json.dumps(index))
    with pytest.raises(StoreError, match="one build's hours"):
        _record(tmp_path, first, keep_profile="all")


def test_a_killed_keeps_work_folder_is_removed_by_the_next_keep(tmp_path):
    """Values check fix 6: a keep killed mid-hour left its work frame under <store>/.work for good (612 MB at 60 km).
    Fails before. The next keep removes the work of a keep that has gone, by the pid in owner.json or in the folder's
    own name, and leaves the work of a keep that is still running."""

    exe = tmp_path / "rw_wrfbatch"
    exe.write_text("#!/bin/sh\nexit 0\n")
    record = _record(tmp_path, exe, keep_profile="all")
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    work = record.root / ".work"
    legacy = work / f"views-f003-{gone.pid}-140000"
    (legacy / "global").mkdir(parents=True)
    (legacy / "global" / "wrfout_d01_2026-11-25_03_00_00").write_bytes(b"CDF" * 100)
    owned = record._work_folder(f"global-f004-{gone.pid}-1")
    (owned / store_record.WORK_OWNER).write_text(json.dumps({"host": store_record.socket.gethostname(),
                                                              "pid": gone.pid}))
    running = record._work_folder("views-f005-1-1")  # this process: still running
    _record(tmp_path, exe, keep_profile="all")
    assert not legacy.exists() and not owned.exists(), sorted(p.name for p in work.iterdir())
    assert running.is_dir()


def test_no_default_command_line_carries_heavy(monkeypatch):
    """Every default keep command line: store (finished and --follow), globe (and the keeper it starts), tiles,
    redraw, and the forecast door's keeper."""

    import argparse
    from types import SimpleNamespace

    from woof.hex import forecast_door, store_tiles

    commands = argparse.ArgumentParser().add_subparsers(dest="command")
    store_record.add_store_parsers(commands)
    for argv in (["store", "RUN"], ["store", "RUN", "--follow"], ["globe", "RUN", "--out", "T"],
                 ["globe", "RUN", "--out", "T", "--follow"], ["tiles", "RUN", "--out", "T"],
                 ["redraw", "RUN", "--tiles", "--out", "T"]):
        args = commands.choices[argv[0]].parse_args(argv[1:])
        assert args.heavy is False, argv
        if argv[0] in ("store", "globe"):
            # None: the default profile, globe where the importer keeps it (Record).
            assert store_record.keep_profile_of(args) is None and args.keep_route is None, argv
    globe = commands.choices["globe"].parse_args(["RUN", "--out", "T"])
    assert "--heavy" not in store_tiles._keeper_argv(globe) and "--record-all" not in store_tiles._keeper_argv(globe)
    every = commands.choices["globe"].parse_args(["RUN", "--out", "T", "--record-all"])
    assert "--record-all" in store_tiles._keeper_argv(every)
    seen = []

    class Child:
        pid = 1

    monkeypatch.setattr("subprocess.Popen", lambda command, **kw: seen.append(command) or Child())
    monkeypatch.setattr(forecast_door, "_STORE_FOLLOWERS", [])
    monkeypatch.setattr(forecast_door, "_stop_on_sigterm", lambda: None)
    for record_all in (False, True):
        forecast_door.start_store_follower(SimpleNamespace(preflight=False, store=True, model_label=None,
                                                           record_all=record_all),
                                           out=Path("fc"), mesh=Path("m.nc"), init=None, start=None, case=None)
    assert len(seen) == 2 and all("--heavy" not in command for command in seen)
    assert "--record-all" not in seen[0] and "--record-all" in seen[1]


def test_a_keep_route_this_hex_cannot_run_is_refused_by_name(tmp_path, monkeypatch):
    exe = tmp_path / "rw_wrfbatch"
    exe.write_text("#!/bin/sh\nexit 0\n")
    with pytest.raises(StoreError, match="keep-hour"):
        _record(tmp_path, exe, keep_route="keep", keep_profile="all")
    with pytest.raises(StoreError, match="one of"):
        _record(tmp_path, exe, keep_route="fast", keep_profile="all")
    # The default: views-all where the converter takes --views, frame where it predates it.
    assert _record(tmp_path, exe, keep_profile="all").keep_route == "frame"
    monkeypatch.setattr(store_record, "converter_takes_views", lambda exe: True)
    assert _record(tmp_path, exe, keep_profile="all").keep_route == "views-all"


class _Ran:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _two_views():
    return [{"name": n, "role": "tier", "window": f"latlon:{s},{s + 4},-124,-118,0.02", "inside": [-124, -118, s, s + 4],
             "nx": 301, "ny": 201, "spacing_km": 2.2, "points": 60501} for n, s in (("a", 30.0), ("b", 40.0))]


def test_views_all_converts_every_view_of_an_hour_in_one_call(tmp_path, monkeypatch):
    """Globe-keep fold (stage 1): the default route converts every view of an hour with one rw_mpas_convert --views
    call (one read of the history, the store's own plan), each view imports its own frame from it, and the frames
    are deleted once the last view is done. Fails before: one converter call a view (ten reads of the hour on the
    variable mesh)."""

    renderer = tmp_path / "rw_wrfbatch"
    renderer.write_text("#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(store_record, "converter_takes_views", lambda exe: True)
    record = _record(tmp_path, renderer, views=_two_views(), keep_profile="all")
    assert record.keep_route == "views-all"
    converts, imports = [], []

    def run(command, env):
        if Path(command[0]).name == "rw_mpas_convert":
            converts.append(command)
            out = Path(command[command.index("--out-dir") + 1])
            for name in command[command.index("--views") + 1].split(","):
                (out / name).mkdir(parents=True)
                frame = out / name / "wrfout_d01_2026-11-25_01_00_00"
                frame.write_bytes(b"CDF")
                (out / name / "convert.json").write_text(json.dumps({"frames": [
                    {"output": str(frame), "output_bytes": 3, "record_planes": 1, "planes_not_kept": []}]}))
            return _Ran(), {"cpu_seconds": 1.0}
        imports.append(command)
        assert Path(command[-1]).is_file(), "the frame was deleted before its view imported it"
        return _Ran(2, "", "stop after the import starts"), {}

    monkeypatch.setattr(store_record, "_run_measured", run)
    monkeypatch.setattr(store_record.render_door, "write_graticule_overlays", lambda *a, **k: (None, None))
    history = tmp_path / "diag.2026-11-25_01.00.00.nc"
    history.write_bytes(b"CDF")
    rows = record.keep_hour(history)
    assert len(converts) == 1 and len(imports) == 2, (converts, imports)
    command = converts[0]
    assert sorted(command[command.index("--views") + 1].split(",")) == ["a", "b"]
    assert command[command.index("--plan") + 1] == str(record.root / "index.json")
    assert "--window" not in command and "--grid-label" not in command
    assert command[command.index("--remap") + 1] == "cells"
    assert {Path(c[-1]).parent.name for c in imports} == {"a", "b"}
    assert all(row["keep_route"] == "views-all" and row["convert_shared_by"] == 2 for row in rows), rows
    assert not record._frames and not list((record.root / ".work").glob("views-*")), "the hour's frames were kept"


def test_views_all_with_a_converter_that_predates_it_is_refused_by_name(tmp_path, monkeypatch):
    convert = tmp_path / "old" / "rw_mpas_convert"
    convert.parent.mkdir()
    convert.write_text("#!/bin/sh\necho 'gpuwm-rw-mpas-convert-v1\tCONVERTED'\n")
    convert.chmod(convert.stat().st_mode | stat.S_IXUSR)
    assert not store_record.converter_takes_views(convert)
    renderer = tmp_path / "rw_wrfbatch"
    renderer.write_text("#!/bin/sh\nexit 0\n")
    # Asked for by name (the default falls to frame on such a converter, said in the log).
    record = _record(tmp_path, renderer, views=_two_views(), keep_profile="all", keep_route="views-all")
    monkeypatch.setattr(store_record, "converter_takes_views", lambda exe: False)
    history = tmp_path / "diag.2026-11-25_01.00.00.nc"
    history.write_bytes(b"CDF")
    rows = record.keep_hour(history)
    assert rows and all(not r["ok"] and "--keep-route frame" in r["refusal"] for r in rows), rows


class _TimedRecord:
    """A store of views whose view-hours take their own time; what started when, on how many threads."""

    def __init__(self, start: str, seconds: dict, cpu_threads: int = 8):
        import threading

        self.start = start
        self.cpu_threads = cpu_threads
        self.views = [{"name": name, "points": 1000} for name in seconds]
        self.seconds = seconds
        self.events: list = []
        self.lock = threading.Lock()
        self.kept: list[int] = []

    def held(self, view, hour, source):
        return False

    def _keep_view_hour_locked(self, view, history, hour, source, threads):
        import time as _time

        with self.lock:
            self.events.append(("start", view["name"], hour, threads, _time.monotonic()))
        _time.sleep(self.seconds[view["name"]])
        with self.lock:
            self.events.append(("end", view["name"], hour, threads, _time.monotonic()))
        return {"view": view["name"], "hour": hour, "ok": True}

    def _hour_done(self, hour, rows):
        self.kept.append(hour)
        return rows

    def pipeline(self):
        return store_record.KeepPipeline(self)

    def keep_hour(self, history):
        raise AssertionError("a store with a pipeline keeps through it")

    def refresh_index(self, not_kept=None, catalogs=None, forecast=None):
        if forecast is not None:
            self.forecast = forecast
        return {"hours_in_every_view": sorted(self.kept), "bytes": 0}


def test_a_view_starts_its_next_hour_without_waiting_for_the_slow_view(tmp_path):
    """Plan builder C, work 2: the fast view keeps hours 1 and 2 while the slow view is still on hour 0; each hour
    is handed back once both views hold it, in order; a view left alone with work takes every core. Fails before:
    keep_hour started hour N+1 only once the slowest view had ended hour N."""

    record = _TimedRecord("2026-11-25_00:00:00", {"slow": 0.6, "fast": 0.05})
    for h in range(3):
        (tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc").write_bytes(b"")
    pipe = record.pipeline()
    try:
        for h in range(3):
            assert pipe.submit(tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc") == h
        got = []
        while len(got) < 3:
            got += [hour for _, hour, _rows in pipe.take(timeout=5.0)]
    finally:
        pipe.close()
    assert got == [0, 1, 2] and record.kept == [0, 1, 2]
    at = {(e[0], e[1], e[2]): e for e in record.events}
    assert at[("start", "fast", 2)][4] < at[("end", "slow", 0)][4], "the fast view waited for the slow one"
    # Once the fast view has nothing left, the slow view's next start takes every core.
    assert at[("start", "slow", 0)][3] == 4 and at[("start", "slow", 2)][3] == 8, record.events


class _ConvertingRecord(_TimedRecord):
    """One view on the one-call route: an hour is converted, then imported."""

    def __init__(self, start, convert=0.2, import_=0.3):
        super().__init__(start, {"globe": import_})
        self.convert, self.done, self.dropped = convert, {}, 0
        self.room = True

    def _views_all_frame(self, name, history, hour, source):
        import time as _time

        with self.lock:
            job = self.done.setdefault(hour, {"lock": __import__("threading").Lock(), "ended": False})
        with job["lock"]:
            if not job["ended"]:
                self.events.append(("convert", name, hour, 0, _time.monotonic()))
                _time.sleep(self.convert)
                job["ended"] = True

    def _keep_view_hour_locked(self, view, history, hour, source, threads):
        self._views_all_frame(view["name"], history, hour, source)
        return super()._keep_view_hour_locked(view, history, hour, source, threads)

    def converted(self, history, hour):
        return bool(self.done.get(hour, {}).get("ended"))

    def converts_ahead(self):
        return self.room

    def convert_ahead(self, history, hour, source):
        self._views_all_frame("globe", history, hour, source)

    def drop_frames(self):
        self.dropped += 1


def _kept_in(record, tmp_path, hours):
    import time as _time

    for h in range(hours):
        (tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc").write_bytes(b"")
    pipe, got, started = record.pipeline(), [], _time.monotonic()
    try:
        for h in range(hours):
            pipe.submit(tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc")
        while len(got) < hours:
            got += [hour for _, hour, _rows in pipe.take(timeout=5.0)]
    finally:
        pipe.close()
    assert got == list(range(hours)) and record.dropped == 1
    return _time.monotonic() - started


def test_the_next_hour_is_converted_while_this_one_is_imported(tmp_path):
    """458: the converter waited for the import before it, so an hour cost both. Fails before: 5 hours took 5 x both."""

    record = _ConvertingRecord("2026-11-25_00:00:00")
    took = _kept_in(record, tmp_path, 5)
    assert took < 5 * 0.5 - 0.4, took
    at = {(e[0], e[2]): e[4] for e in record.events}
    assert at[("convert", 2)] < at[("end", 1)] and at[("convert", 3)] > at[("end", 1)] - 0.05, "one hour ahead, not more"
    assert [e[2] for e in record.events if e[0] == "convert"] == [0, 1, 2, 3, 4]      # each hour once
    short = _ConvertingRecord("2026-11-25_00:00:00")
    short.room = False                                                                # no memory for it: one by one
    _kept_in(short, tmp_path, 3)
    at = {(e[0], e[2]): e[4] for e in short.events}
    assert at[("convert", 1)] > at[("end", 0)]


def test_a_view_with_hours_waiting_keeps_several_at_once(tmp_path):
    """458: an import leaves most cores idle and the next hour waited for it. The first hour is kept alone (it makes the
    store's grid), then as many as the cores hold, and the hours come back in order whichever ended first."""

    record = _TimedRecord("2026-11-25_00:00:00", {"globe": 0.3}, cpu_threads=16)
    record.hours_at_once = lambda threads: store_record.Record.hours_at_once(record, threads)
    keep, wait = record._keep_view_hour_locked, {1: 0.5}
    def slow_first(view, history, hour, source, threads):
        row = keep(view, history, hour, source, threads)
        __import__("time").sleep(wait.get(hour, 0.0))
        return row
    record._keep_view_hour_locked = slow_first
    for h in range(9):
        (tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc").write_bytes(b"")
    pipe, got = record.pipeline(), []
    try:
        for h in range(9):
            pipe.submit(tmp_path / f"history.2026-11-25_{h:02d}.00.00.nc")
        while len(got) < 9:
            got += [hour for _, hour, _rows in pipe.take(timeout=5.0)]
    finally:
        pipe.close()
    assert got == list(range(9)) == record.kept
    at = {(e[0], e[2]): e for e in record.events}
    assert at[("start", 1)][4] >= at[("end", 0)][4] and at[("start", 0)][3] == 16
    beside = max(sum(at[("start", b)][4] <= at[("start", a)][4] < at[("end", b)][4] for b in range(9)) for a in range(9))
    assert beside == 4 and {at[("start", h)][3] for h in range(1, 6)} == {4}, record.events


def test_hours_at_once_can_be_named(monkeypatch):
    at_once = store_record.Record.hours_at_once
    monkeypatch.delenv("WOOF_HEX_KEEP_HOURS_AT_ONCE", raising=False)
    assert [at_once(None, n) for n in (1, 4, 8, 16, 96)] == [1, 1, 2, 4, store_record.MOST_HOURS_AT_ONCE]
    monkeypatch.setenv("WOOF_HEX_KEEP_HOURS_AT_ONCE", "1")
    assert at_once(None, 96) == 1
    monkeypatch.setenv("WOOF_HEX_KEEP_HOURS_AT_ONCE", "0")
    with pytest.raises(store_record.StoreError):
        at_once(None, 96)


def test_the_import_that_ends_last_lists_every_hour(tmp_path):
    """Two hours of one view imported at once: the later end had listed the store before the other hour was in it."""

    view, record = tmp_path / "globe", store_record.Record.__new__(store_record.Record)
    view.mkdir()
    for name, hour, stored in (("late", 2, [0, 1, 2]), ("early", 1, [0, 1]), ("other", 0, [0])):
        (tmp_path / name).write_text(json.dumps(
            {"run": "b" if name == "other" else "a", "stored_slots": stored, "frame_sources": [[hour, "frame"]]}))
    listed = [record._merge_import(view, tmp_path / "late", 2, Path("h2.nc")),
              record._merge_import(view, tmp_path / "early", 1, Path("h1.nc"))]
    doc = json.loads((view / "import.json").read_text())
    assert doc["stored_slots"] == [0, 1, 2] and doc["frame_sources"] == [[1, "h1.nc"], [2, "h2.nc"]]
    record._merge_import(view, tmp_path / "other", 0, Path("h0.nc"))
    assert json.loads((view / "import.json").read_text())["stored_slots"] == [0]      # another run's hours

    # The products over several hours come from the import that saw them all, whichever hour that was.
    told = []
    record._listed, record.root = {}, tmp_path
    record.refresh_index = lambda **k: told.append(k["catalogs"])
    row = lambda hours, products: {"view": "globe", "ok": True, "seconds": 1, "listed_from_hours": hours, "products": products}
    record._hour_done(1, [row(listed[0], ["rain", "run_wind_max"])])
    record._hour_done(2, [row(listed[1], ["rain"])])
    assert listed == [3, 2] and told == [{"globe": ["rain", "run_wind_max"]}, {}]


def test_the_store_takes_every_core_once_the_forecast_has_ended(tmp_path):
    """458: the forecast door's follower kept half the cores for a forecast that was over."""

    forecast = tmp_path / "fc"
    _died_forecast(forecast, start_hour=0, hours=4, durable=3)
    record = _TimedRecord("2026-11-23_00:00:00", {"a": 0.01})
    record.cpu_threads_ended = 16
    store_record.follow(record, forecast, poll_seconds=0.01, settle_seconds=3600.0,
                        done_file=forecast / store_record.FORECAST_ENDED)
    assert {e[3] for e in record.events} == {16}


def test_follow_keeps_through_the_pipeline_and_records_the_forecast(tmp_path):
    forecast = tmp_path / "fc"
    _died_forecast(forecast, start_hour=0, hours=4, durable=3)
    record = _TimedRecord("2026-11-23_00:00:00", {"a": 0.05, "b": 0.01})
    summary = store_record.follow(record, forecast, poll_seconds=0.01, settle_seconds=3600.0,
                                  done_file=forecast / store_record.FORECAST_ENDED)
    assert summary["kept_hours"] == [0, 1, 2] and record.kept == [0, 1, 2]
    assert record.forecast["state"] == "died" and list(record.forecast["not_kept"]) == ["3"]


def test_imports_wait_for_the_memory_they_need_and_one_always_runs():
    """Globe-keep fold: a view's import starts only while the host has room for it beside the imports already
    running; a lone import is never held; an import's own last peak is its next estimate. Fails before: every view's
    import started at once (two variable-mesh keeps ended by memory)."""

    import threading
    import time as _time

    free = {"bytes": 30 * 2**30}
    gate = store_record.MemoryGate(headroom=4 * 2**30, available=lambda: free["bytes"])
    big = {"name": "big", "points": 1_000_000}      # 17.5 GB estimate
    other = {"name": "other", "points": 1_000_000}
    order = []
    with gate.admit(big) as need:
        assert need == 1_000_000 * store_record.IMPORT_BYTES_PER_POINT + store_record.IMPORT_BYTES_BASE
        def second():
            with gate.admit(other):
                order.append("other")

        waiter = threading.Thread(target=second)
        waiter.start()
        _time.sleep(0.3)
        assert order == [], "a second import started without the memory for it"
    waiter.join(timeout=5)
    assert order == ["other"]
    lone = store_record.MemoryGate(headroom=4 * 2**30, available=lambda: 0)
    with lone.admit(big):
        pass  # nothing else running: never held
    gate.measured(big, 2000.0)
    assert gate.estimate(big) == int(2000.0 * 2**20 * 1.1)
    assert store_record.MemoryGate(available=lambda: None).estimate(other) > 0

