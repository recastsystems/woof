"""The 0.7.6 site rows folded into woof hex 0.7.7 as source, one test each; every test fails on published 0.7.6.

Each row was a text row on the WOOF worker (anchored edits on the published file). The folded code is the row's own
text; these tests hold the behaviour each row added. No card, no network.
"""
from __future__ import annotations

import inspect
import json
import types
from pathlib import Path

import numpy as np
import pytest


# hex-maps-0706: a limited-area mesh whose spacing grows outward is converted on a frame at its core's spacing, not
# at the median of every cell (the converter's own limited-area grid).
def test_limited_area_frame_draws_a_graded_region_at_its_core_spacing():
    from woof.hex import render_door

    lat = np.linspace(33.0, 38.0, 400)
    lon = np.linspace(-100.0, -95.0, 400)
    spacing = np.concatenate([np.full(100, 3000.0), np.linspace(3000.0, 12000.0, 300)])
    window, why = render_door.limited_area_frame(lat, lon, spacing)
    assert why is not None and "core" in why
    assert not window.startswith("mesh")
    uniform, none = render_door.limited_area_frame(lat, lon, np.full(400, 3000.0))
    assert (uniform, none) == ("mesh", None)


# hex-maps-pace-0706: a live draw takes its share of the cores (RAYON_NUM_THREADS), not every core, while the forecast
# runs.
def test_live_draw_takes_its_share_of_the_cores(monkeypatch):
    from woof.hex import first_look

    monkeypatch.setattr(first_look, "LIVE_DRAW_THREADS", "auto")
    monkeypatch.setattr(first_look, "_cores", lambda: 8)
    assert first_look._live_draw_threads(2) == {"RAYON_NUM_THREADS": "4"}
    monkeypatch.setattr(first_look, "LIVE_DRAW_THREADS", "3")
    assert first_look._live_draw_threads(2) == {"RAYON_NUM_THREADS": "3"}


# hex-drawtime-0706: a live draw is split into the core part and the rest; the part is read only in a live draw.
def test_live_part_is_read_only_in_a_live_draw():
    from woof.hex import products_door

    assert products_door.live_part({"WOOF_HEX_LIVE_PART": "core"}) == ""
    assert products_door.live_part({"WOOF_HEX_LIVE_DRAW": "1", "WOOF_HEX_LIVE_PART": "core"}) == "core"
    assert products_door.live_part({"WOOF_HEX_LIVE_DRAW": "1", "WOOF_HEX_LIVE_PART": "rest"}) == "rest"
    assert products_door.live_part({"WOOF_HEX_LIVE_DRAW": "1", "WOOF_HEX_LIVE_PART": "other"}) == ""
    assert products_door.store_switched_off({"WOOF_HEX_STORE": "off"})
    assert not products_door.store_switched_off({})


# hex-drawthreads-0706: once the forecast has ended, a draw started then runs on every core.
def test_a_draw_after_the_forecast_runs_on_every_core(monkeypatch):
    from woof.hex import first_look

    monkeypatch.setattr(first_look, "LIVE_DRAW_THREADS", "auto")
    monkeypatch.setattr(first_look, "_cores", lambda: 8)
    method = next(value for name, value in vars(first_look.FirstLook).items() if name == "_draw_threads")
    stopped = types.SimpleNamespace(is_set=lambda: True)
    owner = types.SimpleNamespace(stopped=stopped, running=[1, 2], left=3, slots=2)
    assert method(owner) == {"RAYON_NUM_THREADS": "8"}


# hex-importgate-0706, then the host budget (0.7.12): converter, import and render commands of every view are held by
# the memory gate, the core views first in line (rank 0).
def test_import_gate_holds_every_view_the_core_first():
    from woof.hex import first_look

    assert first_look.gated_view(["rw_mpas_convert", "--out", "/r/render-refined-context/f001.nc"]) == "refined-context"
    assert first_look.gated_view(["rw_wrfbatch", "/r/render-global-series/x"]) == "global"
    assert first_look.gated_view(["rw_wrfbatch", "/r/render-refined-core/x"]) == "refined-core"
    assert (first_look.step_kind(["rw_wrfbatch", "/r/render-refined-core-2/x"], "RENDER")[:2]
            == ("refined-core-2:RENDER", 0))
    assert (first_look.step_kind(["rw_wrfbatch", "/r/render-global-series/x"], "RENDER")[:2]
            == ("global/series:RENDER", 1))
    assert first_look.gated_view(["rw_wrfbatch", "/r/elsewhere/x"]) is None


# hex-cyclone-name-0706: a track is named only after three fixes in a row over at least two hours meet the naming
# floors; one strong fix is not a name.
def test_a_cyclone_is_named_after_three_fixes_over_two_hours():
    from woof.hex import tc_products

    def fix(hours, strong=True):
        return {"lead_hours": hours, "lat": 15.0, "over_water": True,
                "depression_hpa": tc_products.NAME_MIN_DEPRESSION_HPA + (1.0 if strong else -1.0),
                "cyclonic_tangential_ms": tc_products.NAME_MIN_TANGENTIAL_MS + 1.0}

    assert tc_products.named_at([fix(1.0)]) is None
    assert tc_products.named_at([fix(1.0), fix(2.0), fix(3.0)]) == pytest.approx(3.0)
    assert tc_products.named_at([fix(1.0), fix(2.0, strong=False), fix(3.0), fix(4.0)]) is None
    assert tc_products.view_name(1) == "tropical-cyclone" and tc_products.view_name(2) == "tropical-cyclone-2"


# hex-viewproducts-0706, folded opt-in: by default every view draws its whole set (as 0.7.6); "lite" leaves the
# parcel, helicity and shear maps out of the refined-context view only.
def test_view_products_default_is_whole_and_lite_is_opt_in(monkeypatch):
    from woof.hex import products_door

    monkeypatch.delenv(products_door.VIEW_PRODUCTS_ENV, raising=False)
    assert products_door.view_products_table() == {}
    monkeypatch.setenv(products_door.VIEW_PRODUCTS_ENV, "lite")
    table = products_door.view_products_table()
    kept = products_door.view_kept("refined-context", ("sbcape", "t2m", "srh_0_1km"), table)
    assert kept == ("t2m",)
    assert products_door.view_kept("refined-core", ("sbcape", "t2m"), table) == ("sbcape", "t2m")
    assert products_door.view_kept("refined-core", ("visibility", "t2m"), table) == ("t2m",)
    monkeypatch.setenv(products_door.VIEW_PRODUCTS_ENV, "not json")
    with pytest.raises(SystemExit):
        products_door.view_products_table()


# hex-oroinit-0706: the GSL drag statistics start beside the static and the decode, before the static stage.
def test_orographic_statistics_start_before_the_static():
    from woof.hex import mesh_plan_door

    text = inspect.getsource(mesh_plan_door.run_global_mesh)
    started = text.index("oro_job = orographic_statistics_job(")
    assert started < text.index('stored_stage("static"')
    assert started < text.index("finish_orographic_statistics(oro_job")


# hex-store-0706: a stored fork static is restamped to the job's valid time in place, and refused when its bytes are
# not the stored time.
def test_fork_static_restamp_writes_the_valid_time(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.mpasphys.rrfs import cold_start_rrfs as rrfs

    path = tmp_path / "static.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        xtime = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        xtime[0, :] = netCDF4.stringtochar(np.array(["2000-01-01_00:00:00".ljust(64)], dtype="S64"))
        ds.setncattr("config_start_time", "2000-01-01_00:00:00")
    before = path.read_bytes()
    rrfs.restamp_xtime(path, "2000-01-01_00:00:00", "2026-12-08_06:00:00")
    after = path.read_bytes()
    assert len(after) == len(before)
    assert b"2026-12-08_06:00:00" in after and b"2000-01-01_00:00:00" not in after
    with pytest.raises(rrfs.RrfsInitError):
        rrfs.restamp_xtime(path, "2000-01-01_00:00:00", "2026-12-08_12:00:00")


# gefs-840-0706: a 00Z GEFS cycle reaches f840 (3-hourly to f240, then 6-hourly); other cycles keep their ladder.
def test_gefs_00z_reaches_f840():
    table = json.loads((Path(__import__("woof.hex", fromlist=["hex"]).__file__).parent / "data/init-sources.v1.json").read_text())
    rows = [row for row in table["sources"] if row["id"] == "gefs"]
    assert rows, "no gefs row"
    forecast = rows[0]["forecast"]
    assert forecast["max_hours"] == 840
    zero = [ladder for ladder in forecast["ladders"] if ladder.get("cycle_hours") == [0]]
    assert zero and zero[0]["steps"] == [[240, 3], [840, 6]]


# hex-resume-start-0706: a run resumed from a checkpoint keeps its own start (initial_time) for the end pass.
def test_a_resumed_run_keeps_its_own_start(tmp_path, monkeypatch):
    from woof.hex import products_door

    request = {"start": "2026-12-10T18:00:00", "initial_time": "2026-12-09T00:00:00",
               "streams": [{"input_file": str(tmp_path / "init.nc")}]}
    monkeypatch.setattr(products_door, "native_request", lambda forecast_dir: request)
    assert products_door.forecast_receipt(tmp_path)["schedule"]["start_time"] == "2026-12-09T00:00:00"


# render_door thumbnails (experimental, RUSTWX_THUMBS): a map's thumbnail moves with it under the placed name.
def test_a_thumbnail_moves_with_its_map():
    from woof.hex import render_door

    text = inspect.getsource(render_door._run_render_inner)
    assert '.thumb.jpg"' in text and "shutil.move(str(thumb)" in text


# hex-tc-redraw-0706: the end pass of a run with live draws draws the cyclone views over the redrawn frames.
def test_the_end_pass_draws_cyclones_over_the_redrawn_frames():
    from woof.hex import products_door

    text = inspect.getsource(products_door._run_products)
    assert "tc_draw = histories if live is None else redraw" in text
    assert "tc_products.frames_through(tc_draw, lead_of)" in text


# hex-static-each-frame-0706: a series call's skipped static map is drawn at its own frame.
def test_static_maps_are_drawn_at_each_frame():
    from woof.hex import render_door

    series = ["f000.nc", "f001.nc", "f002.nc"]
    skipped = [{"product": "terrain_height", "reason": f"{render_door.STATIC_SKIP} ({series[2]})"}]
    calls = []

    def render_at(index, slugs):
        calls.append((index, tuple(slugs)))
        return [{"product": slugs[0], "frame": index}], [], [], ["rw_wrfbatch", "--frames", str(index)]

    args = types.SimpleNamespace(frames="all", output_leads=None)
    rendered, left, failed = render_door.static_each_frame(
        [], skipped, [], series, [{"lead_seconds": 3600 * i} for i in range(3)], args, [], render_at,
        lambda index, slug: False)
    assert calls == [(2, ("terrain_height",))]
    assert rendered == [{"product": "terrain_height", "frame": 2}] and left == [] and failed == []


# hex-arwen-region-multirank-0706: on several ranks the first call's fields are cut to each rank's local cells (a
# limited-area seam is one column wider), as the one-card driver cuts them.
def test_rank_first_call_is_cut_to_the_local_cells(monkeypatch):
    from woof.hex import f000_first_call
    from woof.hex.drivers import samehost_rank_group_v841 as group

    seen = {}
    monkeypatch.setattr(f000_first_call, "read_arwen_first_call",
                        lambda backend, cp, solve_cells=None: seen.setdefault("solve_cells", solve_cells))
    ctx = types.SimpleNamespace(stack={"backend": object()}, cp=object(),
                                layout=types.SimpleNamespace(n_local_cells=77377))
    group.op_first_call(ctx)
    assert seen["solve_cells"] == 77377
    from woof.hex.drivers import fullstep_lts_forecast_v841 as lts
    assert inspect.getsource(lts).count("solve_cells=int(layouts[") == 2
