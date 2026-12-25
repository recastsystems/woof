"""The product door over stand-in engines: views, layout, standard-set
expansion, the remap it asks for, and the points stage."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from threading import Event

import pytest

from woof.hex import products_door, render_door
from woof.hex.errors import MpasPortError


class TestRemapResolution:
    def test_auto_is_product_for_one_run_and_nearest_for_a_composite(self):
        assert render_door.resolve_remap("auto", composite=False) == "product"
        assert render_door.resolve_remap("auto", composite=True) == "nearest"
        assert render_door.resolve_remap("nearest", composite=False) == "nearest"

    def test_product_with_a_composite_is_refused_by_name(self):
        with pytest.raises(MpasPortError, match="no single mesh"):
            render_door.resolve_remap("product", composite=True)

    def test_unknown_remap_is_refused(self):
        with pytest.raises(MpasPortError):
            render_door.resolve_remap("bilinear", composite=False)

    @pytest.mark.parametrize("remap,expect", [("product", True), ("nearest", False)])
    def test_the_converter_is_asked_for_the_remap(self, monkeypatch, tmp_path, remap, expect):
        seen = {}

        class Result:
            returncode = 0
            stdout = "REMAP\tproduct\tabc\nBUDGET\tt\tRAINC+RAINNC\trel=1e-5\n"
            stderr = ""

        def fake_run(command, *, log_prefix, env=None):
            seen["command"] = [str(c) for c in command]
            Path(command[command.index("--json") + 1]).write_text("{}", encoding="utf-8")
            return Result()

        monkeypatch.setattr(render_door, "_run", fake_run)
        render_door.convert_frames(
            Path("rw_mpas_convert"), histories=[tmp_path / "h.nc"], mesh=tmp_path / "m.nc",
            scratch=tmp_path / "s", window="global-mesh", field_set="full",
            simulation_start=None, nc_format="cdf2", remap=remap)
        command = seen["command"]
        assert ("--remap" in command) is expect
        if expect:
            assert command[command.index("--remap") + 1] == "product"


class TestHelpers:
    def test_case_token_comes_from_the_data(self):
        token = products_door.case_token(None, Path("/m/x1.655362.ordered.grid.nc"), "2026-10-03_12:00:00")
        assert token == "x1.655362-2026100312"
        assert products_door.case_token("my run", Path("m.nc"), "2026-10-03_12:00:00") == "my-run"
        # a grid stored under a role name takes the forecast's mesh name, else its folder's
        nameless = Path("/meshes/global30/ordered.grid.nc")
        assert products_door.case_token(None, nameless, "2026-10-03_12:00:00") == "global30-2026100312"
        assert products_door.case_token(None, nameless, "2026-10-03_12:00:00",
                                        "x1.655362-ordered") == "x1.655362-ordered-2026100312"

    def test_window_centre_reads_both_window_kinds(self):
        lam = {"convert": {"window_spec": {"kind": "lambert", "centre_lat": 37.5, "centre_lon": -97.5,
                                           "dx_metres": 3000.0, "nx": 300, "ny": 200}}}
        assert products_door.window_centre(lam) == (37.5, -97.5, 300.0)
        ll = {"convert": {"window_spec": json.dumps({"kind": "latlon", "south": -10.0, "north": 10.0,
                                                    "west": 20.0, "east": 40.0, "spacing_degrees": 0.1})}}
        lat, lon, half = products_door.window_centre(ll)
        assert (lat, lon) == (0.0, 30.0) and half == pytest.approx(10 * 111.195)
        assert products_door.window_centre({}) is None

    def test_histories_are_discovered_in_time_order_or_refused(self, tmp_path):
        with pytest.raises(MpasPortError, match="no cuda-history"):
            products_door.discover_histories(tmp_path)
        for stamp in ("2026-10-03_18.00.00", "2026-10-03_12.00.00"):
            (tmp_path / f"cuda-history.{stamp}.nc").write_bytes(b"h")
        found = products_door.discover_histories(tmp_path)
        assert [p.name for p in found] == ["cuda-history.2026-10-03_12.00.00.nc",
                                           "cuda-history.2026-10-03_18.00.00.nc"]
        assert products_door.simulation_start(None, None, found) == "2026-10-03_12:00:00"

    def test_the_forecast_door_hands_its_own_files_to_the_product_door(self, tmp_path):
        from woof.hex import forecast_door

        request = argparse.Namespace(out=tmp_path / "fc", grid=tmp_path / "g.nc",
                                     init=tmp_path / "i.nc", start_time="2026-10-03_12:00:00")
        command = forecast_door.products_command(request, [tmp_path / "fc" / "h.nc"])
        assert command[:2] == ["woof hex", "products"]
        assert command[command.index("--forecast") + 1] == str(tmp_path / "fc")
        assert command[command.index("--init") + 1] == str(tmp_path / "i.nc")
        assert command[command.index("--out") + 1] == str(tmp_path / "fc" / "products")
        parser = argparse.ArgumentParser()
        products_door.add_products_arguments(parser)
        parsed = parser.parse_args(command[2:])
        assert parsed.remap == "auto" and not parsed.no_points

    def test_the_forecast_door_offers_the_opt_out(self):
        from woof.hex import forecast_door

        parser = argparse.ArgumentParser()
        forecast_door.add_forecast_arguments(parser)
        assert "--no-products" in parser.format_help()


def _stand_in_engines(monkeypatch, tmp_path, *, uniform: bool, seen: list):
    """Converter, catalog and renderer stand-ins through render_door._run."""

    # Stand-in frames carry no column state, so the column store is off for every caller, not only for the tests
    # in this file (its autouse fixture). THE BREAKAGE THIS PREVENTS (the 0.7.15 public battery, 21 Dec 2026): a test in
    # another file ran the whole pass with an install whose sounding program loads, wrote the store from the stand-in
    # frames through the stand-in subprocess, and the door ended 1 ("soundings missing for 2 hour(s)").
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    basemap = tmp_path / "basemap"
    (basemap / "natural_earth_110m").mkdir(parents=True, exist_ok=True)
    (basemap / "natural_earth_110m" / "ne_110m_coastline.shp").write_bytes(b"s")
    monkeypatch.setenv("RUSTWX_BASEMAP_DIR", str(basemap))
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda explicit=None: Path("rw_mpas_convert"))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda explicit=None: Path("rw_wrfbatch"))
    monkeypatch.setattr(render_door, "sha256_file", lambda path: "0" * 64)
    # the stand-in engines are current builds: they take the frame-parallel flags
    monkeypatch.setattr(render_door, "engine_accepts", lambda exe, flag: True)

    class Result:
        def __init__(self):
            self.returncode, self.stdout, self.stderr = 0, "", ""

    def fake_run(command, *, log_prefix, env=None):
        command = [str(c) for c in command]
        seen.append((log_prefix, command))
        result = Result()
        if log_prefix == "CONVERT":
            window = command[command.index("--window") + 1]
            if window == "mesh" and uniform:
                result.returncode = 1
                result.stderr = ("rw_mpas_convert: this mesh is uniform to within the refinement "
                                 "factor -- so there is no refined region to derive a window from")
                return result
            frames = Path(command[command.index("--out-dir") + 1])
            outs = []
            histories = command[command.index("--history") + 1:command.index("--mesh")]
            for k, history in enumerate(histories):
                # The frame is named by its history's own valid time, as the converter names it, so a frame
                # converted in another call (a live draw's, reused from the run's frame cache) is the same frame.
                stamp = re.search(r"_(\d{2})\.00\.00", Path(history).name)
                hour = int(stamp.group(1)) if stamp else 12 + 6 * k
                wrfout = frames / f"wrfout_d01_2026-10-03_{hour:02d}_00_00"
                wrfout.write_bytes(b"w")
                outs.append({"output": str(wrfout), "valid_time": f"2026-10-03T{hour:02d}:00:00",
                             "lead_seconds": 3600 * (hour - 12), "absent_wrf_fields": [],
                             "precipitation_budget": {"relative_difference": 1e-5}})
            spec = ({"kind": "lambert", "centre_lat": 37.5, "centre_lon": -97.5, "dx_metres": 3000.0,
                     "nx": 300, "ny": 300} if window == "mesh" else {"kind": "latlon"})
            Path(command[command.index("--json") + 1]).write_text(json.dumps({
                "grid_label": "hex 48-3 km", "window_spec": spec,
                "product_remap": {"sha256": "r"}, "frames": outs}), encoding="utf-8")
        elif log_prefix == "CATALOG":
            result.stdout = ("PRODUCT\t2m_temperature_10m_winds\tdirect\trenderable\tready\t\n"
                             "PRODUCT\ttotal_qpf\tdirect\trenderable\tready\t\n"
                             "PRODUCT\tvar:wrf_precip_type_rate\tvariable\tmissing-fields\tnot stored: qrain\t\n"
                             "PRODUCT\tqpf_6h\twindowed\trenderable\t6 h APCP differenced (F006 minus F000)\trenderable\n"
                             "PRODUCT\tqpf_24h\twindowed\tblocked\t24-h QPF requires forecast hour >= 24\twindowed-blocked\n")
        elif log_prefix == "RENDER":
            raw = Path(command[command.index("--out-dir") + 1])
            drawn = command[command.index("--products") + 1].split(",")
            lines = []
            # Every frame of the series arrives in one start, in one store.
            for wrfout in [c for c in command if Path(c).name.startswith("wrfout_d01_")]:
                lead = int(Path(wrfout).name.split("_")[3]) - 12
                for slug in drawn:
                    if slug == "qpf_6h" and lead < 6:
                        lines.append(f"SKIPPED {slug} {wrfout}: F{lead:03d}: 6-h QPF requires forecast hour >= 6")
                        continue
                    png = raw / f"rustwx_wrf_20261003_12z_f{lead:03d}_hex48-3km_{slug}.png"
                    png.write_bytes(b"png")
                    lines.append(f"RENDERED {slug} {png}")
            result.stdout = "\n".join(lines) + "\n"
        return result

    monkeypatch.setattr(render_door, "_run", fake_run)


def _points_stand_in(monkeypatch, seen: list):
    # Stand-in history bytes do not carry real NetCDF headers.
    monkeypatch.setattr(products_door, "histories_without_ground", lambda histories: ([], []))
    class Done:
        returncode, stderr = 0, ""
        stdout = "POINT\tx\nFINISHED\tpoints=1\n"

    def fake_subprocess_run(command, **kwargs):
        command = [str(c) for c in command]
        seen.append(("POINTS", command))
        out = Path(command[command.index("--out-dir") + 1])
        names = [item.split("@")[0] for item in command[command.index("--points") + 1].split(";")]
        slug = names[0].lower().replace(" ", "-")
        (out / slug).mkdir(parents=True, exist_ok=True)
        (out / slug / f"sounding_{slug}_20261003_1800_f006.png").write_bytes(b"s")
        (out / slug / f"meteogram_{slug}_20261003_12.png").write_bytes(b"m")
        Path(command[command.index("--json") + 1]).write_text('{"soundings": []}', encoding="utf-8")
        return Done()

    monkeypatch.setattr(products_door.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(products_door.step_watch, "run_watched", fake_subprocess_run)    # the point pictures
    monkeypatch.setattr(products_door, "resolve_points_exe", lambda explicit, convert: Path("rw_hex_points"))
    # the stand-in rw_hex_points is a current build: it draws --brand
    monkeypatch.setattr(products_door, "points_take_brand", lambda exe: True)


def _arguments(tmp_path, histories, **over):
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    init = tmp_path / "init.nc"
    init.write_bytes(b"i")
    argv = ["--history", *[str(h) for h in histories], "--mesh", str(tmp_path / "patch.grid.nc"),
            "--init", str(init), "--out", str(tmp_path / "out"), "--no-store"]
    for key, value in over.items():
        argv += [f"--{key.replace('_', '-')}", value]
    return parser.parse_args(argv)


def _histories(tmp_path):
    (tmp_path / "patch.grid.nc").write_bytes(b"m")
    out = []
    for stamp in ("2026-10-03_12.00.00", "2026-10-03_18.00.00"):
        path = tmp_path / f"cuda-history.{stamp}.nc"
        path.write_bytes(b"h")
        out.append(path)
    return out


@pytest.mark.parametrize("context_before_global", [False, True])
def test_a_refined_mesh_gets_global_core_context_and_points_in_the_ruled_layout(
        monkeypatch, tmp_path, context_before_global):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    if context_before_global:
        # The core can finish and launch its context while global is delayed.
        run = render_door._run
        context_started = Event()

        def delayed_global(command, *, log_prefix, env=None):
            if log_prefix == "CONVERT":
                window = command[command.index("--window") + 1]
                if window == "global-mesh":
                    assert context_started.wait(timeout=10), "context conversion never started"
                elif window.startswith("region:"):
                    result = run(command, log_prefix=log_prefix, env=env)
                    context_started.set()
                    return result
            return run(command, log_prefix=log_prefix, env=env)

        monkeypatch.setattr(render_door, "_run", delayed_global)
    histories = _histories(tmp_path)
    args = _arguments(tmp_path, histories, case="patch-case")
    assert products_door.run_products(args) == 0

    case = tmp_path / "out" / "patch-case"
    # case -> domain -> product -> valid-day
    assert (case / "global" / "2m_temperature_10m_winds" / "2026-10-03"
            / "hex48-3km_global_2m_temperature_10m_winds_f006.png").is_file()
    assert (case / "refined-core" / "total_qpf" / "2026-10-03"
            / "hex48-3km_refined-core_total_qpf_f000.png").is_file()
    assert (case / "refined-context" / "total_qpf" / "2026-10-03").is_dir()
    # the middle of the fine region first, before any listed city
    assert (case / "points" / "sounding-refined-core-centre" / "2026-10-03"
            / "sounding_refined-core-centre_20261003_1800_f006.png").is_file()
    assert (case / "points" / "meteogram-refined-core-centre" / "2026-10-03").is_dir()
    assert not list(case.rglob("rustwx_*"))

    converts = [c for stage, c in seen if stage == "CONVERT"]
    assert all(c[c.index("--remap") + 1] == "product" for c in converts)
    # All three views run concurrently; converter arrival order is unspecified.
    windows = [c[c.index("--window") + 1] for c in converts]
    assert len(windows) == 3
    assert windows.count("global-mesh") == windows.count("mesh") == 1
    context = [c for c in converts if c[c.index("--window") + 1].startswith("region:")]
    assert len(context) == 1
    context_window = context[0][context[0].index("--window") + 1]
    assert context_window.startswith("region:37.500,-97.500,")
    if context_before_global:
        assert windows.index(context_window) < windows.index("global-mesh")
    renders = [c for stage, c in seen if stage == "RENDER"]
    assert all("precipitation_type" not in c[c.index("--products") + 1] for c in renders)
    assert all("wrf_precip_type_rate" not in c[c.index("--products") + 1] for c in renders)
    # one renderer start per view, every frame in it, one shared store
    assert len(renders) == 3
    assert all(sum(Path(c).name.startswith("wrfout_d01_") for c in r) == 2 for r in renders)
    assert all(Path(r[r.index("--store-root") + 1]).name == "store-series" for r in renders)
    # the interval product is filed at the frame that closes its window ...
    assert (case / "refined-core" / "qpf_6h" / "2026-10-03"
            / "hex48-3km_refined-core_qpf_6h_f006.png").is_file()
    assert not list(case.rglob("*qpf_6h_f000.png"))
    render_manifest = json.loads((case / "refined-core" / "render-manifest.json").read_text())
    assert render_manifest["series_store"] is True
    first, second = render_manifest["frames"]
    # ... the frame that cannot close it carries the renderer's own skip ...
    assert [item["product"] for item in first["skipped"]] == ["qpf_6h"]
    assert second["skipped"] == [] and "qpf_6h" in second["rendered"]
    # ... and a window the run is too short for is named, never dropped
    index = (case / "index.html").read_text(encoding="utf-8")
    assert "refined-core/qpf_6h/2026-10-03/hex48-3km_refined-core_qpf_6h_f006.png" in index
    assert "points/sounding-refined-core-centre" in index

    manifest = json.loads((case / "products-manifest.json").read_text())
    core = next(v for v in manifest["views"] if v["view"] == "refined-core")
    assert "precipitation_type" not in core["products_unavailable"], "the four-panel sheet is drawn when named"
    # a window the run is too short for is not requested, and named with the reason in the manifest
    assert "qpf_24h" not in core["products_unavailable"]
    assert "needs 24 h" in manifest["windows_not_requested"]["qpf_24h"]
    assert "not stored: qrain" in core["products_unavailable"]["var:wrf_precip_type_rate"]
    # the door's one history-header read also runs through subprocess.run, which this stand-in records
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    named = points[points.index("--points") + 1]
    assert "Oklahoma City@" in named and "Tokyo" not in named  # only points inside the core
    assert manifest["failed_views"] == []


def test_a_uniform_mesh_draws_global_and_the_default_regions(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    histories = _histories(tmp_path)
    args = _arguments(tmp_path, histories)
    assert products_door.run_products(args) == 0
    manifest = json.loads(next((tmp_path / "out").rglob("products-manifest.json")).read_text())
    views = {v["view"]: v for v in manifest["views"]}
    assert set(views) == {"global", "refined-core", *products_door.DEFAULT_REGIONS}
    assert views["refined-core"]["note"].startswith("uniform mesh")
    # the door's one history-header read also runs through subprocess.run, which this stand-in records
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert "Tokyo@" in points[points.index("--points") + 1]


def test_a_uniform_globe_draws_the_default_regions_when_the_converter_draws_its_mesh_window(monkeypatch, tmp_path):
    # The 0.6.0 converter (engine f717cd5e2c) draws --window mesh on a uniform globe instead of refusing it, so the
    # door must know the mesh is uniform from the mesh itself: a plain 120 km x1.40962 forecast rendered a second globe
    # ("refined-core", "Core zoom 121 km") and "refined-context" where 0.5.0 rendered North America and Europe.
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)   # the converter frames any mesh it is given
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: [118.0 + 0.01 * k for k in range(400)])
    histories = _histories(tmp_path)
    args = _arguments(tmp_path, histories)
    assert products_door.run_products(args) == 0
    manifest = json.loads(next((tmp_path / "out").rglob("products-manifest.json")).read_text())
    views = {v["view"]: v for v in manifest["views"]}
    assert set(views) == {"global", "refined-core", *products_door.DEFAULT_REGIONS}
    assert views["refined-core"]["note"].startswith("uniform mesh")
    converts = [c for stage, c in seen if stage == "CONVERT"]
    assert all(c[c.index("--window") + 1] != "mesh" for c in converts)   # no core conversion at all
    assert manifest["failed_views"] == []


def test_a_variable_resolution_globe_is_not_taken_for_a_uniform_one(monkeypatch):
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: [3.0] * 300 + [48.0] * 100)
    assert products_door.mesh_is_uniform_globe("x.grid.nc") is False
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: None)
    assert products_door.mesh_is_uniform_globe("x.grid.nc") is False


@pytest.mark.parametrize("takes_brand", [True, False])
def test_the_model_label_and_brand_reach_the_point_pictures(monkeypatch, tmp_path, capsys, takes_brand):
    # WOOF sounding labels (2026-10-23): a host names the model top left and the brand top right.
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "points_take_brand", lambda exe: takes_brand)
    histories = _histories(tmp_path)
    brand = "WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z"
    args = _arguments(tmp_path, histories, model_label="WOOF Hex", brand=brand)
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--model-label") + 1] == "WOOF Hex"
    if takes_brand:
        assert points[points.index("--brand") + 1] == brand
    else:
        # an older rw_hex_points refuses unknown flags, so it draws without the brand and says so
        assert "--brand" not in points
        assert "POINTS brand not drawn" in capsys.readouterr().out
    assert points.index("--history") > points.index("--json")


def test_a_missing_points_engine_is_refused_by_name(monkeypatch, tmp_path):
    from woof.hex import engines

    monkeypatch.delenv(products_door.POINTS_ENV, raising=False)
    monkeypatch.delenv(engines.POINTS.gpuwm_env, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: tmp_path / "none" / spec.name)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: ())
    monkeypatch.setattr(engines.shutil, "which", lambda name: None)
    with pytest.raises(MpasPortError, match="rw_hex_points not found") as refusal:
        products_door.resolve_points_exe(None, tmp_path / "rw_mpas_convert")
    # the shared ladder's refusal, with the build line and the way round it
    assert "--bin rw_hex_points" in str(refusal.value)
    assert "--no-points" in str(refusal.value)
    # the build beside the converter in use is the one a run takes
    beside = tmp_path / "rw_hex_points"
    beside.write_bytes(b"x")
    assert products_door.resolve_points_exe(None, tmp_path / "rw_mpas_convert") == beside
    # doctor's engine table names it
    assert engines.POINTS in engines.ENGINES


def test_a_series_shares_a_store_only_when_every_frame_has_its_own_lead():
    assert render_door.series_leads([{"lead_seconds": 0}, {"lead_seconds": 10800}]) == [0, 10800]
    assert render_door.series_leads([{"lead_seconds": 0}]) is None            # nothing to window
    assert render_door.series_leads([{"lead_seconds": 0}, {"lead_seconds": 0}]) is None
    assert render_door.series_leads([{"lead_seconds": 0}, {}]) is None        # an older converter
    name = "rustwx_wrf_20261003_12z_f006_hex48-3km_qpf_6h.png"
    assert render_door.engine_lead_seconds(name) == 21600
    sub = "rustwx_wrf_20261003_12z_f000_hex48-3km_total_qpf_lead_000h30m00s.png"
    assert render_door.engine_lead_seconds(sub) == 1800
    assert render_door.engine_lead_seconds("something-else.png") is None


def test_without_distinct_leads_the_render_keeps_a_store_per_frame(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(render_door, "series_leads", lambda frames: None)
    args = _arguments(tmp_path, _histories(tmp_path), case="patch-case")
    args.no_points = True
    assert products_door.run_products(args) == 0
    renders = [c for stage, c in seen if stage == "RENDER"]
    assert len(renders) == 6  # three views, two frames, a store each
    assert {Path(r[r.index("--store-root") + 1]).name for r in renders} == {"store-000", "store-001"}


def test_the_default_product_stage_draws_maps_when_the_point_tool_is_absent(monkeypatch, tmp_path, capsys):
    # gpuwm 2.9.0 builds rw_hex_points standalone, so a pip install can lack
    # it. The forecast's automatic stage must still draw the maps (they never
    # need it) and name what it skipped; before, the whole stage refused.
    from woof.hex import forecast_door, products_door, render_door

    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda explicit=None: tmp_path / "rw_mpas_convert")

    def absent(explicit, convert_exe):
        raise products_door.ProductDoorError("rw_hex_points not found\n  # build line")

    monkeypatch.setattr(products_door, "resolve_points_exe", absent)
    seen = {}

    def fake_run(args):
        seen["no_points"] = args.no_points
        return 0

    monkeypatch.setattr(products_door, "run_products", fake_run)
    monkeypatch.setattr(forecast_door, "release_device_memory", lambda: None)
    out = tmp_path / "fc"
    out.mkdir()
    request = argparse.Namespace(out=out, grid=tmp_path / "g.nc", init=tmp_path / "i.nc",
                                 start_time="2026-10-03_12:00:00")
    # the in-command stage (--no-products-detached); the detached default
    # builds the same command and hands it to its own process
    inline = argparse.Namespace(products_detached=False)
    assert forecast_door.run_default_products(request, [out / "h.nc"], inline) == 0
    assert seen["no_points"] is True
    printed = capsys.readouterr().out
    assert "soundings and meteograms skipped: rw_hex_points not found" in printed
    assert "the maps are drawn" in printed

    # With the point tool present the stage draws everything, as before.
    monkeypatch.setattr(products_door, "resolve_points_exe", lambda explicit, convert_exe: tmp_path / "rw_hex_points")
    assert forecast_door.run_default_products(request, [out / "h.nc"], inline) == 0
    assert seen["no_points"] is False


def test_the_forecast_door_can_hand_the_product_stage_to_its_own_process(monkeypatch, tmp_path):
    from woof.hex import forecast_door

    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    assert "--products-detached" in parser.format_help()

    started = {}

    class Child:
        pid = 4242

    def fake_popen(command, **kwargs):
        started["command"], started["kwargs"] = [str(c) for c in command], kwargs
        return Child()

    import subprocess

    from woof.hex import engines
    monkeypatch.setattr(engines, "_loader_answer", lambda *a: None)      # it starts a program of its own to ask
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    out = tmp_path / "fc"
    out.mkdir()
    request = argparse.Namespace(out=out, grid=tmp_path / "g.nc", init=tmp_path / "i.nc",
                                 start_time="2026-10-03_12:00:00")
    arguments = argparse.Namespace(products_detached=True)
    assert forecast_door.run_default_products(request, [out / "h.nc"], arguments) == 0
    command = started["command"]
    assert command[1:4] == ["-m", "woof.hex.cli", "products"]
    assert command[command.index("--forecast") + 1] == str(out)
    # no card for the child, and it outlives the forecast process
    assert started["kwargs"]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert started["kwargs"]["start_new_session"] is True
    assert (out / "products.log").is_file()


def test_the_product_stage_is_detached_by_default_so_the_cards_are_released(monkeypatch, tmp_path, capsys):
    """A bare forecast must not hold its card grant while CPU-only products draw
    (rented box 2026-10-13: four cards held ~66 GB each for 30 min after the forecast)."""
    from woof.hex import forecast_door

    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    assert parser.parse_args([]).products_detached is True
    assert parser.parse_args(["--no-products-detached"]).products_detached is False

    started = {}

    class Child:
        pid = 4343

    def fake_popen(command, **kwargs):
        started["command"] = [str(c) for c in command]
        return Child()

    import subprocess

    monkeypatch.setattr("woof.hex.engines.does_not_load", lambda path: None)   # asked with a process of its own
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    out = tmp_path / "fc"
    out.mkdir()
    request = argparse.Namespace(out=out, grid=tmp_path / "g.nc", init=tmp_path / "i.nc",
                                 start_time="2026-10-03_12:00:00")
    # a caller that never set the flag gets the default, the detached stage
    assert forecast_door.run_default_products(request, [out / "h.nc"], argparse.Namespace()) == 0
    assert started["command"][1:4] == ["-m", "woof.hex.cli", "products"]
    said = capsys.readouterr().out.splitlines()[-1]
    assert "still being drawn, by process 4343" in said and "--no-products-detached" in said


def test_releasing_device_memory_is_a_no_op_without_a_device_stack(monkeypatch):
    import sys

    from woof.hex import forecast_door

    monkeypatch.setitem(sys.modules, "cupy", None)  # import cupy -> ImportError
    assert forecast_door.release_device_memory() is None


def test_what_the_point_pictures_need_is_asked_for_before_any_view_is_drawn(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)

    def absent(explicit, convert):
        raise products_door.ProductDoorError("rw_hex_points is not installed")

    monkeypatch.setattr(products_door, "resolve_points_exe", absent)
    args = _arguments(tmp_path, _histories(tmp_path), case="patch-case")
    with pytest.raises(MpasPortError, match="rw_hex_points is not installed"):
        products_door.run_products(args)
    assert seen == []  # no converter, catalog or renderer start was spent


def test_frames_in_flight_are_sized_from_the_host(tmp_path):
    histories = []
    for k in range(9):
        path = tmp_path / f"h{k}.nc"
        path.write_bytes(b"x" * 1000)
        histories.append(path)
    gib = 1 << 30
    # memory: half of 192 kB available / (8 x 1 kB x 3 views) = 4 frames
    assert products_door.auto_frame_jobs(histories, 3, available=192_000, cpus=256) == 4
    # cores: 12 cores / (2 x 3 views) = 2
    assert products_door.auto_frame_jobs(histories, 3, available=gib, cpus=12) == 2
    # never more than the frames there are, nor than the ceiling
    assert products_door.auto_frame_jobs(histories[:2], 1, available=gib, cpus=256) == 2
    assert products_door.auto_frame_jobs(histories, 1, available=gib, cpus=256) == len(histories)
    many = histories * 10   # 90 frames on a big host: the converter's ceiling, no lower fixed cap
    assert products_door.auto_frame_jobs(many, 1, available=gib, cpus=256) == products_door.MAX_FRAME_JOBS == 64
    # An Arizona box (192 vCPU, 2 TB) with three views of 1.5 GB frames: 28 a view, not 8
    big = 1536 * (1 << 20)
    assert min(int(0.5 * 2048 * gib // (products_door.FRAME_MEMORY_FACTOR * big * 3)), 192 // 6) == 28
    # a host that cannot hold two frames, or cannot be read, runs one at a time
    assert products_door.auto_frame_jobs(histories, 3, available=10_000, cpus=256) == 1
    assert products_door.auto_frame_jobs([], 3, available=gib, cpus=256) == 1


def test_frame_jobs_reach_both_engines_and_only_when_they_take_them(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    args = _arguments(tmp_path, _histories(tmp_path), case="patch-case", frame_jobs="2")
    args.no_points = True
    assert products_door.run_products(args) == 0
    converts = [c for stage, c in seen if stage == "CONVERT"]
    assert converts and all(c[c.index("--jobs") + 1] == "2" for c in converts)
    imports = [c for stage, c in seen if stage in ("CATALOG", "RENDER")]
    assert imports and all(c[c.index("--import-jobs") + 1] == "2" for c in imports)
    manifest = json.loads((tmp_path / "out" / "patch-case" / "products-manifest.json").read_text())
    assert manifest["frame_jobs"] == 2

    # an engine built before the flags is never handed them
    seen.clear()
    monkeypatch.setattr(render_door, "engine_accepts", lambda exe, flag: False)
    args = _arguments(tmp_path, _histories(tmp_path), case="older-engines", frame_jobs="2")
    args.no_points = True
    assert products_door.run_products(args) == 0
    assert not any("--jobs" in c or "--import-jobs" in c for _stage, c in seen)

    with pytest.raises(MpasPortError, match="--frame-jobs"):
        render_door.checked_frame_jobs("many")


def test_after_a_forecast_the_run_folder_is_the_whole_command(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = tmp_path / "fc"
    run.mkdir()
    grid = tmp_path / "meshes" / "patch.grid.nc"
    grid.parent.mkdir()
    grid.write_bytes(b"m")
    init = tmp_path / "meshes" / "patch.init.nc"
    init.write_bytes(b"i")
    for stamp in ("2026-10-03_18.00.00", "2026-10-04_00.00.00"):
        (run / f"cuda-history.{stamp}.nc").write_bytes(b"h")
    # the forecast door's own receipt: grid, init and the run's start (six hours
    # before the first frame kept here, which a guess from the frames would miss)
    (run / "forecast-receipt.json").write_text(json.dumps({
        "mesh": {"grid": str(grid)}, "init": {"path": str(init)},
        "schedule": {"start_time": "2026-10-03_12:00:00"}}), encoding="utf-8")
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    assert products_door.run_products(parser.parse_args([str(run), "--no-store"])) == 0

    case = run / "products" / "patch-2026100312"
    manifest = json.loads((case / "products-manifest.json").read_text())
    assert manifest["mesh"] == str(grid) and manifest["init"] == str(init)
    assert manifest["simulation_start"] == "2026-10-03_12:00:00"
    converts = [c for stage, c in seen if stage == "CONVERT"]
    assert all(c[c.index("--mesh") + 1] == str(grid) and c[c.index("--init") + 1] == str(init)
               for c in converts)
    assert not list(run.glob("products/*/rustwx_*"))

    # a receipt that names a grid no longer on disk is refused as the receipt's
    grid.unlink()
    with pytest.raises(MpasPortError, match=r"forecast-receipt.json \(mesh.grid\) names a missing file"):
        products_door.run_products(parser.parse_args([str(run)]))
    # and with no receipt and no flag the door says what it lacks
    (run / "forecast-receipt.json").unlink()
    with pytest.raises(MpasPortError, match="no mesh: --mesh was not given"):
        products_door.run_products(parser.parse_args([str(run)]))


def test_completed_chemistry_run_adds_species_to_normal_products(monkeypatch, tmp_path):
    """No extra product flags are required after a completed aerosol forecast."""
    histories = _histories(tmp_path)
    args = _arguments(tmp_path, histories, case="aerosols")
    args.forecast_dir = str(tmp_path)
    args.no_points = args.no_mesh_view = True
    species = [dict(name=name, dry_deposition_m_s=0., settling_m_s=0.,
                    mass_extinction_m2_kg=1.) for name in ("dust_bin_7", "salt_fine")]
    (tmp_path / "chemistry-receipt.json").write_text(json.dumps({
        "schema": "gpuwm-hex.chemistry/v1", "species": species}))
    seen = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    renderer = render_door._run
    # Real Rust raw-plane import uses wrf_ store names, never NetCDF names.
    stored = {
        "var:wrf_dust_bin_7_column_mass", "var:wrf_dust_bin_7_surface_concentration",
        "var:wrf_dust_bin_7_aod550", "var:wrf_dust_bin_7_dry_deposition",
        "var:wrf_dust_bin_7_settled_mass", "var:wrf_salt_fine_column_mass",
        "var:wrf_salt_fine_surface_concentration", "var:wrf_salt_fine_aod550",
        "var:wrf_salt_fine_dry_deposition", "var:wrf_salt_fine_settled_mass",
        "var:wrf_aod550",
    }
    def with_chemistry_catalog(command, *, log_prefix, env=None):
        result = renderer(command, log_prefix=log_prefix, env=env)
        if log_prefix == "CATALOG":
            result.stdout += "".join(f"PRODUCT\t{slug}\tdirect\trenderable\tready\t\n"
                for slug in sorted(stored))
        return result
    monkeypatch.setattr(render_door, "_run", with_chemistry_catalog)
    assert products_door.run_products(args) == 0
    commands = [command for label, command in seen if label == "RENDER"]
    assert commands
    drawn = commands[0][commands[0].index("--products")+1].split(",")
    assert stored <= set(drawn)
    assert "var:dust_bin_7_column_mass" not in drawn
    manifest = json.loads((tmp_path / "out/aerosols/products-manifest.json").read_text())
    assert "var:wrf_dust_bin_7_dry_deposition" in manifest["chemistry_products"]


def test_limited_area_products_only_convert_the_domain(monkeypatch, tmp_path):
    seen = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "admission": {"configuration": "limited-area"}})
    args = _arguments(tmp_path, _histories(tmp_path))
    args.no_points = True
    assert products_door.run_products(args) == 0
    converts = [command for stage, command in seen if stage == "CONVERT"]
    assert [command[command.index("--window") + 1] for command in converts] == ["mesh"]
    manifest = json.loads(next((tmp_path / "out").rglob("products-manifest.json")).read_text())
    assert [view["view"] for view in manifest["views"]] == ["refined-core"]
    assert manifest["maps_rendered"] > 0 and manifest["failed_views"] == []


def test_window_products_follow_the_stored_frames(tmp_path):
    """Rolling 2.9.4 run: a 3-hourly global history was asked for hourly windows it cannot close."""
    def frames(hours, step):
        return [tmp_path / f"cuda-history.2024-10-{8 + (12 + h) // 24:02d}_{(12 + h) % 24:02d}.00.00.nc"
                for h in range(0, hours + 1, step)]
    start = "2024-10-08_12:00:00"
    hourly, withheld = products_door.windowed_for_history(frames(24, 1), start)
    second_day = {slug for slug, (_, hours) in products_door.WINDOWED_REQUIREMENTS.items() if hours == 48}
    assert set(hourly) == set(products_door.WINDOWED_PRODUCTS) - second_day and set(withheld) == second_day
    two_days, withheld = products_door.windowed_for_history(frames(48, 1), start)
    assert two_days == products_door.WINDOWED_PRODUCTS and withheld == {}
    three, withheld = products_door.windowed_for_history(frames(24, 3), start)
    assert three == ("qpf_6h", "qpf_24h", "qpf_12h")
    assert {"qpf_1h", "10m_wind_run_max", "10m_wind_1h_max", "2m_temp_0_24h_max", "2m_temp_0_24h_min",
            "2m_rh_0_24h_min", "uh_2to5km_1h_max", "uh_2to5km_3h_max", "uh_2to5km_run_max"} <= set(withheld)
    assert "every 1 h" in withheld["qpf_1h"] and "F001" in withheld["qpf_1h"]
    short, withheld = products_door.windowed_for_history(frames(6, 1), start)
    assert short == ("qpf_1h", "qpf_6h", "10m_wind_run_max", "uh_2to5km_1h_max", "uh_2to5km_3h_max",
                     "uh_2to5km_run_max", "10m_wind_1h_max")
    assert "needs 24 h" in withheld["qpf_24h"]
    two, withheld = products_door.windowed_for_history(frames(2, 1), start)
    assert "uh_2to5km_1h_max" in two and "uh_2to5km_run_max" in two
    assert "needs 3 h" in withheld["uh_2to5km_3h_max"]


def test_the_uh_tracks_are_regional_windows_only():
    """The UH tracks (WOOF 2026-11-10) are drawn on every regional view and never on the global view: a storm-scale
    swath on a global map's spacing is empty paper."""
    assert set(products_door.REGIONAL_WINDOWED_PRODUCTS) == {"uh_2to5km_1h_max", "uh_2to5km_3h_max",
                                                              "uh_2to5km_run_max"}
    assert set(products_door.REGIONAL_WINDOWED_PRODUCTS) <= set(products_door.WINDOWED_PRODUCTS)


# -- the sounding brand from the run's own records ----------------------------------------------

@pytest.mark.parametrize("shape, km, expect", [
    ("global", 120.0, "WOOF-HEX-A · Global 120 km · Init GFS 23 Oct 2026 18Z"),
    ("variable-resolution", 3.0, "WOOF-HEX-A · Variable-resolution globe to 3 km · Init GFS 23 Oct 2026 18Z"),
    ("region", 3.75, "WOOF-HEX-A · Region 3.75 km · Init GFS 23 Oct 2026 18Z"),
    ("storm-following", 3.0, "WOOF-HEX-A · Storm-following 3 km · Init GFS 23 Oct 2026 18Z"),
])
def test_the_default_brand_names_each_shape(shape, km, expect):
    assert products_door.default_brand(shape=shape, spacing_km=km, source="GFS",
                                       start="2026-10-23_18:00:00") == expect


def test_the_default_brand_drops_what_the_run_does_not_record():
    assert products_door.default_brand(shape="global", spacing_km=120.0,
                                       start="2026-10-23_18:00:00") == "WOOF-HEX-A · Global 120 km · Init 23 Oct 2026 18Z"
    assert products_door.default_brand(shape="region", spacing_km=3.0, source="HRRR") == "WOOF-HEX-A · Region 3 km · Init HRRR"
    assert products_door.default_brand(shape="variable-resolution") == "WOOF-HEX-A · Variable-resolution globe"
    assert products_door.default_brand() == "WOOF-HEX-A"
    assert products_door.default_brand(model=None) == "WOOF"
    # a spacing measured from the grid's edges is written to the kilometre, or the quarter below 10 km
    assert products_door.default_brand(shape="global", spacing_km=120.4, spacing_measured=True) == "WOOF-HEX-A · Global 120 km"
    assert products_door.default_brand(shape="variable-resolution", spacing_km=2.93,
                                       spacing_measured=True) == "WOOF-HEX-A · Variable-resolution globe to 3 km"


def test_the_init_source_is_read_through_the_source_table():
    # what each door writes as --init-source: a row id or alias first, or the row's display name
    assert products_door.brand_source("gfs 2026-10-23T18; global row global-120km") == "GFS"
    assert products_door.brand_source("gfs analysis; moving run member m0") == "GFS"
    assert products_door.brand_source("era5 2024-07-14T15; spec abc") == "ERA5"
    assert products_door.brand_source("NCEP HRRR 3 km CONUS (native hybrid wrfnat + soil) 2024-07-14T15; cull") == "HRRR"
    assert products_door.brand_source("ifs-ens 2026-10-23T00") == "IFS ENS"
    # text that names no row gives no source, never a guess
    assert products_door.brand_source("staged analysis; moving run member m0") is None
    assert products_door.brand_source(None) is None


def test_a_storm_following_run_brands_its_soundings_from_its_own_records(monkeypatch, tmp_path):
    # A storm-following run (2026-10-23): `moving products` and the segment product stage
    # passed no --brand, and the soundings had nothing top right.
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = tmp_path / "run"
    fc = run / "segment-000" / "fc"
    fc.mkdir(parents=True)
    grid = tmp_path / "m0.grid.nc"
    grid.write_bytes(b"m")
    init = tmp_path / "m0.init.nc"
    init.write_bytes(b"i")
    for stamp in ("2026-10-23_18.00.00", "2026-10-24_00.00.00"):
        (fc / f"cuda-history.{stamp}.nc").write_bytes(b"h")
    (fc / "forecast-receipt.json").write_text(json.dumps({
        "mesh": {"name": "m0", "grid": str(grid)}, "init": {"path": str(init),
                 "source": "gfs analysis; moving run member m0"},
        "schedule": {"start_time": "2026-10-23_18:00:00"}}), encoding="utf-8")
    rows = tmp_path / "m0-rows.json"
    (run / "controller.json").write_text(json.dumps({
        "segments": [{"index": 0, "path": str(fc.parent)}],
        "members": {"m0": {"name": "m0", "mesh_rows": str(rows)}}}), encoding="utf-8")
    asked = []

    def member_row(name, mesh, extra_rows=()):
        asked.append((name, [str(p) for p in extra_rows]))
        return (3.0, 100.0) if str(rows) in [str(p) for p in extra_rows] and name == "m0" else (None, None)

    monkeypatch.setattr(products_door, "_mesh_row_spacing", member_row)
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    assert products_door.run_products(parser.parse_args([str(fc), "--no-store"])) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--brand") + 1] == "WOOF-HEX-A · Storm-following 3 km · Init GFS 23 Oct 2026 18Z"
    manifest = json.loads(next((fc / "products").rglob("products-manifest.json")).read_text(encoding="utf-8"))
    assert manifest["points"]["brand_from"] == "run metadata"


def test_a_global_row_without_brand_gets_one(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "_mesh_row_spacing", lambda name, mesh, extra_rows=(): (120.0, 120.0))
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "init": {"source": "gfs 2026-10-22T00; global row global-120km"},
        "schedule": {"start_time": "2026-10-22_00:00:00"}})
    args = _arguments(tmp_path, _histories(tmp_path))
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--brand") + 1] == "WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z"


@pytest.mark.parametrize("source, line", [("ifs", " \u00b7 \u00a9 2026 ECMWF, CC BY 4.0, modified"), ("gfs", "")])
def test_soundings_carry_the_credit_the_start_asks_for(monkeypatch, tmp_path, source, line):
    """Soundings and meteograms of a run from CC BY data named no licence holder; only its maps did (19 Dec 2026)."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    for name in ("WOOF_HEX_SOURCE_CREDIT", "WOOF_HEX_SOURCE_CREDIT_ROW"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(products_door, "_mesh_row_spacing", lambda name, mesh, extra_rows=(): (120.0, 120.0))
    (tmp_path / "init-source-receipt.json").write_text(json.dumps({
        "source": source, "cycle": "2026-10-22_00:00:00"}), encoding="utf-8")
    args = _arguments(tmp_path, _histories(tmp_path), simulation_start="2026-10-22_00:00:00")
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--model-label") + 1] == args.model_label + line
    assert len(points[points.index("--brand") + 1]) <= 120   # rw_hex_points refuses a longer one


def test_a_first_look_without_a_forecast_receipt_reads_the_init_source_receipt(monkeypatch, tmp_path):
    # the first look draws f000 with --history while the forecast runs, before its receipt exists
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "_mesh_row_spacing", lambda name, mesh, extra_rows=(): (3.0, 60.0))
    (tmp_path / "init-source-receipt.json").write_text(json.dumps({
        "source": "era5", "cycle": "2024-07-14_15:00:00"}), encoding="utf-8")
    args = _arguments(tmp_path, _histories(tmp_path), simulation_start="2024-07-14_15:00:00")
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--brand") + 1] == "WOOF-HEX-A · Variable-resolution globe to 3 km · Init ERA5 14 Jul 2024 15Z"


def test_frames_drawn_live_keep_their_maps_and_the_full_pass_draws_the_rest(monkeypatch, tmp_path):
    """2026-10-24 (hex global 60 km 24 h): every hour was drawn while the forecast ran, then the full pass rendered
    all 25 frames again (81 s). With the first look's receipt the pass draws the windowed maps over every frame, every
    map of the frames no live draw took, and the points; a frame rewritten after its draw is drawn again."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    histories = _histories(tmp_path)
    assert products_door.run_products(_arguments(tmp_path, histories, case="patch-case")) == 0   # f000 and f006 on disk
    case = tmp_path / "out" / "patch-case"
    f000 = histories[0]
    receipt = tmp_path / "live-frames.json"

    def write_receipt():
        receipt.write_text(json.dumps({
            "schema": "gpuwm-hex.live-frames/v1", "out": str(tmp_path / "out"), "case": "patch-case",
            "drawn": [f000.name], "stat": {f000.name: [f000.stat().st_size, f000.stat().st_mtime_ns]},
            "products": ["2m_temperature_10m_winds", "total_qpf"]}), encoding="utf-8")

    write_receipt()
    seen.clear()
    assert products_door.run_products(_arguments(tmp_path, histories, case="patch-case", live_frames=str(receipt))) == 0
    renders = [c for stage, c in seen if stage == "RENDER"]
    frames_of = lambda c: sorted(Path(x).name for x in c if Path(x).name.startswith("wrfout_d01_"))
    series = [c for c in renders if c[c.index("--products") + 1] == "qpf_6h"]
    rest = [c for c in renders if "qpf_6h" not in c[c.index("--products") + 1]]
    assert len(series) == len(rest) == 3                           # each view: the windowed maps, and the rest
    assert all(len(frames_of(c)) == 2 for c in series)             # the windowed maps over the whole series
    assert all(len(frames_of(c)) == 1 for c in rest)               # every map of the frame not drawn live (f006)
    manifest = json.loads((case / "products-manifest.json").read_text())
    assert manifest["live_frames"]["drawn_live"] == [f000.name]
    assert manifest["live_frames"]["drawn_here"] == [histories[1].name]
    assert manifest["first_maps"]["maps"][0] == "2m_temperature_10m_winds"
    assert (case / "global" / "2m_temperature_10m_winds" / "2026-10-03"
            / "hex48-3km_global_2m_temperature_10m_winds_f000.png").is_file()
    assert any(stage == "POINTS" for stage, _ in seen)

    # The forecast rewrote f000 after its draw: the receipt no longer names that frame, so every frame is drawn.
    os.utime(f000, ns=(f000.stat().st_atime_ns, f000.stat().st_mtime_ns + 10**9))
    seen.clear()
    assert products_door.run_products(_arguments(tmp_path, histories, case="patch-case", live_frames=str(receipt))) == 0
    renders = [c for stage, c in seen if stage == "RENDER"]
    assert len(renders) == 3 and all(len(frames_of(c)) == 2 for c in renders)
    assert json.loads((case / "products-manifest.json").read_text())["live_frames"] is None


def _write_patch_mesh(path: Path, *, lat0=35.0, lon0=-97.0, half_deg=3.0, step_deg=0.25, limited=True):
    """A tiny MPAS-shaped grid file: a lat-lon patch of cell centres (radians),
    unit-sphere areas, and a boundary ring when ``limited``."""
    np = pytest.importorskip("numpy")
    netcdf = pytest.importorskip("netCDF4")
    lats = np.arange(lat0 - half_deg, lat0 + half_deg + 1e-9, step_deg)
    lons = np.arange(lon0 - half_deg, lon0 + half_deg + 1e-9, step_deg)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    n = glat.size
    side = np.radians(step_deg)
    with netcdf.Dataset(path, "w") as grid:
        grid.setncattr("sphere_radius", 1.0)
        grid.createDimension("nCells", n)
        grid.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(glat.ravel())
        grid.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(glon.ravel())
        grid.createVariable("areaCell", "f8", ("nCells",))[:] = (
            side * side * np.cos(np.radians(glat.ravel())))
        ring = np.zeros(glat.shape, dtype="i4")
        if limited:
            ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = 1
        grid.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = ring.ravel()


def test_mesh_point_check_splits_on_and_off_mesh_points(tmp_path):
    # graded-plateau 1 km region, 2026-10-24: London was 7,025 km off a
    # 300 km Oklahoma region and its refusal took every sounding with it.
    mesh = tmp_path / "patch.grid.nc"
    _write_patch_mesh(mesh)
    check = products_door.mesh_point_check(mesh, [
        ("Oklahoma City", 35.47, -97.52), ("London", 51.51, -0.13), ("Wichita", 37.69, -97.34)])
    on_mesh, off_mesh, (clat, clon) = check
    assert [p[0] for p in on_mesh] == ["Oklahoma City", "Wichita"]
    assert [p[0] for p in off_mesh] == ["London"]
    assert abs(clat - 35.0) < 0.1 and abs(clon + 97.0) < 0.1
    # a point just outside the patch is off by the cell-spacing rule, with its distance
    near = products_door.mesh_point_check(mesh, [("Edge", 38.6, -97.0)])[1][0]
    assert near[3] is not None and near[3] > near[4]


def test_a_limited_area_run_drops_off_mesh_points_and_draws_the_rest(monkeypatch, tmp_path, capsys):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "admission": {"configuration": "limited-area"}})
    histories = _histories(tmp_path)
    _write_patch_mesh(tmp_path / "patch.grid.nc")
    args = _arguments(tmp_path, histories,
                      points="Oklahoma City@35.47,-97.52;London@51.51,-0.13;Wichita@37.69,-97.34")
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    named = points[points.index("--points") + 1]
    assert named == "Oklahoma City@35.47,-97.52;Wichita@37.69,-97.34"
    assert "POINTS dropped: London (51.51, -0.13) is off this limited-area mesh" in capsys.readouterr().out
    manifest = json.loads(next((tmp_path / "out").rglob("products-manifest.json")).read_text())
    assert [d["name"] for d in manifest["points"]["dropped"]] == ["London"]
    assert manifest["points"]["rc"] == 0


def test_a_limited_area_run_defaults_to_the_cities_on_its_mesh(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "admission": {"configuration": "limited-area"}})
    histories = _histories(tmp_path)
    _write_patch_mesh(tmp_path / "patch.grid.nc")
    assert products_door.run_products(_arguments(tmp_path, histories)) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    names = [item.split("@")[0] for item in points[points.index("--points") + 1].split(";")]
    assert names[:2] == ["Domain centre", "Oklahoma City"]  # the middle of the domain, then the cities nearest it
    assert {"Wichita", "Tulsa"} <= set(names)
    assert not {"London", "Tokyo", "Sydney", "Denver", "Chicago"} & set(names)
    assert len(names) <= products_door.DEFAULT_REGION_POINT_COUNT
    # the frames are 6 h apart, so every one has a sounding
    assert points[points.index("--sounding-every-hours") + 1] == "6"


def test_a_region_asked_for_at_a_point_draws_that_point_first(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "admission": {"configuration": "limited-area"}})
    histories = _histories(tmp_path)
    _write_patch_mesh(tmp_path / "patch.grid.nc")
    args = _arguments(tmp_path, histories, case="patch-case", requested_point="36.9,-97.1")
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    names = points[points.index("--points") + 1].split(";")
    assert names[0] == "Requested point@36.9,-97.1" and "Oklahoma City@35.47,-97.52" in names
    # The same command given by hand, without the door's words, draws the same places.
    seen.clear()
    assert products_door.run_products(_arguments(tmp_path, histories, case="patch-case")) == 0
    again = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert again[again.index("--points") + 1].split(";") == names


def test_a_place_asked_for_on_a_uniform_globe_is_drawn_first(monkeypatch, tmp_path):
    """0.7.15: a globe of one spacing left the place out, with nothing said, and drew six cities."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=True, seen=seen)
    _points_stand_in(monkeypatch, seen)
    args = _arguments(tmp_path, _histories(tmp_path), requested_point="41.6,-93.6")
    assert products_door.run_products(args) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    names = points[points.index("--points") + 1].split(";")
    assert names[0] == "Requested point@41.6,-93.6" and "Tokyo" in {name.split("@")[0] for name in names}


def test_a_limited_area_run_with_no_city_takes_its_centre(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    monkeypatch.setattr(products_door, "forecast_receipt", lambda path: {
        "admission": {"configuration": "limited-area"}})
    histories = _histories(tmp_path)
    _write_patch_mesh(tmp_path / "patch.grid.nc", lat0=-60.0, lon0=-140.0, half_deg=1.0)
    assert products_door.run_products(_arguments(tmp_path, histories)) == 0
    points = [c for stage, c in seen if stage == "POINTS" and Path(str(c[0])).name == "rw_hex_points"][0]
    assert points[points.index("--points") + 1].startswith("Domain centre@-60.0")


# ---------------------------------------------------------------------------
# each view's map headline (2026-10-30)
# ---------------------------------------------------------------------------
def test_each_view_title_names_the_view_as_the_site_menu_does():
    """THE BREAKAGE (2026-10-30): the site menu read 'Core zoom · 8 → 38 km' over a picture
    headlined '(hex 133-6.9 km) ... Δx 8.063 km': every view carried the
    whole mesh's range.  Each view now asks the converter for its own name and the spacing its
    picture samples."""
    assert products_door.view_title("refined-core") == "Core zoom {spacing}"
    assert products_door.view_title("refined-core", moving=True) == "Moving core {spacing}"
    assert products_door.view_title("refined-context") == "Around the core {spacing}"
    assert products_door.view_title("global") == "Whole globe {spacing}"
    assert products_door.view_title("region") == "Region {spacing}"
    assert products_door.view_title("event") == "Around the point {spacing}"
    assert products_door.view_title("north-america") == "North America {spacing}"
    # a long view name keeps its whole words that leave the spacing room in the 32-character headline
    long = products_door.view_title("southern-great-plains-and-ozarks")
    assert long == "Southern Great {spacing}"
    assert len(long.replace("{spacing}", "12.5-128 km")) <= render_door.GRID_LABEL_MAX_CHARS


def test_a_caller_view_label_is_drawn_in_plain_text_or_refused_by_name():
    labels = products_door.view_labels(["refined-core=Core zoom · 8 → 38 km",
                                        "refined-context=Around the core · 8 → 128 km"])
    assert labels == {"refined-core": "Core zoom 8-38 km", "refined-context": "Around the core 8-128 km"}
    for bad, why in (("refined-core", "VIEW=TEXT"), ("refined-core=a|b", "'|'"), ("Core Zoom=x", "--view")):
        with pytest.raises(MpasPortError, match=__import__("re").escape(why)):
            products_door.view_labels([bad])
    # a label too long for the headline is cut to its whole words, never refused (render-anywhere item 28)
    assert products_door.view_labels(["refined-core=" + "x" * 33]) == {"refined-core": "x" * 29 + "..."}
    # the doors forward it to their product stage with the other labels
    parser = argparse.ArgumentParser()
    products_door.add_label_arguments(parser)
    forwarded = products_door.label_argv(parser.parse_args(["--view-label", "global=Whole globe 8-128 km"]))
    assert forwarded == ["--view-label", "global=Whole globe 8-128 km"]


def test_a_long_place_label_keeps_room_for_its_spacing_and_never_costs_the_view():
    """render-anywhere item 28 (Svalbard, hex 0.6.2, 22 Nov 2026): "Svalbard and the Arctic {spacing}" passed the
    door, became "Svalbard and the Arctic 4.1-52 km" (33 characters) in the converter, which refused it, and the
    whole Arctic view was lost. The name is now cut to whole words that leave the widest spacing its room."""
    labels = products_door.view_labels(["arctic=Svalbard and the Arctic {spacing}",
                                        "cape=Western Cape {spacing}",
                                        "bay=San Francisco Bay and the Delta {spacing}"])
    assert labels["arctic"] == "Svalbard {spacing}"
    assert labels["cape"] == "Western Cape {spacing}"
    assert labels["bay"] == "San Francisco Bay {spacing}"
    for label in labels.values():
        assert len(label.replace("{spacing}", "12.5-128 km")) <= render_door.GRID_LABEL_MAX_CHARS
        assert len(label.replace("{spacing}", "4.1-52 km")) <= render_door.GRID_LABEL_MAX_CHARS


@pytest.mark.parametrize("caller", [False, True])
def test_each_view_is_headlined_by_its_own_picture_and_files_keep_the_mesh_token(monkeypatch, tmp_path, caller):
    """The converter draws the view's name with the spacing of the cells its picture samples
    (rw_mpas_convert --grid-label), and rw_wrfbatch then names its raw pictures after that label;
    the delivered names keep the mesh's token, so the WOOF worker files them as before."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = render_door._run
    sampled = {"mesh": "3-19 km", "global-mesh": "3-48 km"}
    by_frames: dict[str, str] = {}

    def slug(label: str) -> str:
        return "".join(ch for ch in label.lower() if ch.isalnum() or ch in "-.")

    def as_the_new_engines(command, *, log_prefix, env=None):
        result = run(command, log_prefix=log_prefix, env=env)
        command = [str(c) for c in command]
        if log_prefix == "CONVERT" and "--grid-label" in command:
            window = command[command.index("--window") + 1]
            drawn = command[command.index("--grid-label") + 1].replace("{spacing}", sampled.get(window, "3-30 km"))
            receipt = Path(command[command.index("--json") + 1])
            doc = json.loads(receipt.read_text(encoding="utf-8"))
            doc.update(grid_label=drawn, mesh_grid_label=doc["grid_label"])
            receipt.write_text(json.dumps(doc), encoding="utf-8")
            by_frames[command[command.index("--out-dir") + 1]] = drawn
        elif log_prefix == "RENDER":
            frames = next(str(Path(c).parent) for c in command if Path(c).name.startswith("wrfout_d01_"))
            lines = []
            for line in result.stdout.splitlines():
                if line.startswith("RENDERED ") and frames in by_frames:
                    product, _, path = line[len("RENDERED "):].partition(" ")
                    moved = Path(path).with_name(Path(path).name.replace("_hex48-3km_", f"_{slug(by_frames[frames])}_"))
                    Path(path).rename(moved)
                    line = f"RENDERED {product} {moved}"
                lines.append(line)
            result.stdout = "\n".join(lines) + "\n"
        return result

    monkeypatch.setattr(render_door, "_run", as_the_new_engines)
    histories = _histories(tmp_path)
    over = {"case": "patch-case"}
    if caller:
        over["view_label"] = "refined-core=Core zoom · 3 → 19 km"
    assert products_door.run_products(_arguments(tmp_path, histories, **over)) == 0

    converts = {c[c.index("--window") + 1].split(":")[0]: c for stage, c in seen if stage == "CONVERT"}
    asked = {window: c[c.index("--grid-label") + 1] for window, c in converts.items()}
    assert asked == {"mesh": "Core zoom 3-19 km" if caller else "Core zoom {spacing}",
                     "region": "Around the core {spacing}", "global-mesh": "Whole globe {spacing}"}
    case = tmp_path / "out" / "patch-case"
    core = json.loads((case / "refined-core" / "render-manifest.json").read_text())
    assert core["grid_label"] == "Core zoom 3-19 km" and core["mesh_grid_label"] == "hex 48-3 km"
    world = json.loads((case / "global" / "render-manifest.json").read_text())
    assert world["grid_label"] == "Whole globe 3-48 km"
    # delivered names and folders exactly as before the headline changed
    assert (case / "refined-core" / "total_qpf" / "2026-10-03"
            / "hex48-3km_refined-core_total_qpf_f000.png").is_file()
    assert (case / "global" / "2m_temperature_10m_winds" / "2026-10-03"
            / "hex48-3km_global_2m_temperature_10m_winds_f006.png").is_file()
    delivered = [p.name for p in case.rglob("*.png")]
    assert delivered and not [n for n in delivered if "zoom" in n or "globe" in n or "around" in n]


def _wide_context(monkeypatch):
    """The stand-in converter lays the context window down as an Arizona zoom globe did: a 2000 x 1401 Lambert
    grid at the core's 3.4 km (woof hex 0.4.10, 2026-10-30)."""
    fake = render_door._run

    def run(command, *, log_prefix, env=None):
        result = fake(command, log_prefix=log_prefix, env=env)
        if log_prefix == "CONVERT":
            command = [str(c) for c in command]
            window = command[command.index("--window") + 1]
            if window.startswith(("region:", "lambert:", "mesh")):
                report = Path(command[command.index("--json") + 1])
                doc = json.loads(report.read_text(encoding="utf-8"))
                doc["window_spec"] = ({"kind": "lambert", "centre_lat": 34.047, "centre_lon": -111.11,
                                       "dx_metres": 3427.0, "nx": 2000, "ny": 1401}
                                      if not window.startswith("mesh") else dict(doc["window_spec"]))
                doc["window_spec"].update(truelat1=29.047, truelat2=39.047, stand_lon=-111.11)
                report.write_text(json.dumps(doc), encoding="utf-8")
        return result

    monkeypatch.setattr(render_door, "_run", run)


def test_the_context_view_is_one_picture_not_tiles(monkeypatch, tmp_path):
    """An Arizona zoom globe on 8 cards (woof hex 0.4.10, 2026-10-30): --tiles auto cut the 6,850 km context
    view into six more passes (2,996 maps where 0.4.9 rendered 477), drawn after the forecast for 31 min."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    _wide_context(monkeypatch)
    args = _arguments(tmp_path, _histories(tmp_path), case="patch-case")
    args.no_points = True
    assert products_door.run_products(args) == 0
    converts = [c[c.index("--window") + 1] for stage, c in seen if stage == "CONVERT"]
    assert not any(w.startswith("lambert:") for w in converts)          # no cut was converted
    context = tmp_path / "out" / "patch-case" / "refined-context" / "total_qpf"
    assert (context / "2026-10-03").is_dir() and not (context / "full").exists()

    # asked for by name, the cuts are still drawn
    seen.clear()
    args = _arguments(tmp_path, _histories(tmp_path), case="tiled-case", tiles="regional")
    args.no_points = True
    assert products_door.run_products(args) == 0
    converts = [c[c.index("--window") + 1] for stage, c in seen if stage == "CONVERT"]
    assert sum(w.startswith("lambert:") for w in converts) >= 6


def test_a_variable_resolution_globe_is_drawn_at_its_pictures_pixels(monkeypatch, tmp_path):
    """An Arizona zoom globe (woof hex 0.4.10, 2026-10-30): the globe was converted at the mesh's 9.4 km median,
    a 4240 x 2121 grid (11 GB, 117 s a frame), for an 1800 x 1000 picture."""
    zoom = [3.0] * 600 + [6.0] * 100 + [12.0] * 100 + [24.0] * 100 + [48.0] * 100 + [96.0] * 100
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: zoom)
    window, why = products_door.global_window("mesh.nc", "1800x1000")
    assert window == "latlon:-90,90,-180,179.8,0.2" and "variable-resolution" in why
    # a quasi-uniform mesh keeps the sphere at its own spacing
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: [15.0 + 0.01 * k for k in range(100)])
    assert products_door.global_window("mesh.nc", "1800x1000") == ("global", None)
    # a refined mesh whose median is coarser than a pixel is never drawn finer than it holds
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: [3.0] * 10 + [60.0] * 90)
    assert products_door.global_window("mesh.nc", "1800x1000") == ("global", None)
    # a grid that cannot be read keeps the old window
    monkeypatch.setattr(products_door, "mesh_cell_spacing_km", lambda mesh: None)
    assert products_door.global_window("mesh.nc", "1800x1000") == ("global", None)


def test_the_context_box_is_converted_at_its_pictures_pixels():
    """An Arizona zoom globe (woof hex 0.4.10, 2026-10-30): the 6,850 km context box was a 2000 x 1401 grid at
    3.4 km for a 1400 x 1000 picture (4.9 km a pixel)."""
    window, why = products_door.context_window(34.047, -111.11, 6850.0, "1400x1000", 3000.0)
    assert window.startswith("lambert:34.047,-111.11,") and ",1400,981," in window and why
    # the converter's own region window: near the equator (lat-lon there), and where a pixel is finer than the core
    assert products_door.context_window(5.0, -60.0, 6850.0, "1400x1000", 3000.0) == ("region:5.000,-60.000,6850,4795", None)
    assert products_door.context_window(34.0, -97.0, 1500.0, "1400x1000", 3000.0)[1] is None


def _wide_core(monkeypatch):
    """The stand-in converter frames the core as a 240 -> 60 km zoom globe's (Iowa, 800 km radius): a 5,886 km wide
    refined window, and refuses a region past half a meridian, as rw_mpas_convert does."""
    fake = render_door._run

    def run(command, *, log_prefix, env=None):
        command = [str(c) for c in command]
        if log_prefix == "CONVERT":
            window = command[command.index("--window") + 1]
            if window.startswith("region:"):
                width, height = (float(v) for v in window.split(":", 1)[1].split(",")[2:4])
                if max(width, height) > 20012.0:
                    refused = type("Refused", (), {"returncode": 1, "stdout": "", "stderr": (
                        "rw_mpas_convert: a region window's width and height must be positive and at most 20012 km")})
                    return refused()
        result = fake(command, log_prefix=log_prefix, env=env)
        if log_prefix == "CONVERT" and command[command.index("--window") + 1] == "mesh":
            report = Path(command[command.index("--json") + 1])
            doc = json.loads(report.read_text(encoding="utf-8"))
            doc["window_spec"] = {"kind": "lambert", "centre_lat": 41.499, "centre_lon": -92.997,
                                  "dx_metres": 30000.0, "nx": 283, "ny": 196,
                                  "truelat1": 36.499, "truelat2": 46.499, "stand_lon": -92.997}
            report.write_text(json.dumps(doc), encoding="utf-8")
        return result

    monkeypatch.setattr(render_door, "_run", run)


def test_a_wide_core_gets_a_context_view_the_converter_accepts(monkeypatch, tmp_path, capsys):
    """both-routes matrix, woof hex 0.4.14 candidate (2026-11-06): on a 240 -> 60 km zoom globe the context box came out
    23,547 x 16,483 km, rw_mpas_convert refused it (at most 20,012 km) and the door exited 1 after a finished forecast,
    on both physics routes. The box is capped where its corners stay within a quarter turn of the core."""
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    _wide_core(monkeypatch)
    args = _arguments(tmp_path, _histories(tmp_path), case="wide-core")
    args.no_points = True
    assert products_door.run_products(args) == 0
    manifest = json.loads((tmp_path / "out" / "wide-core" / "products-manifest.json").read_text(encoding="utf-8"))
    assert manifest["failed_views"] == []
    context = next(v for v in manifest["views"] if v["view"] == "refined-context")
    assert context["rc"] == 0 and context["refusal"] is None
    width, height = (float(v) for v in context["window"].split(":", 1)[1].split(",")[2:4])
    assert width == pytest.approx(products_door.CONTEXT_MAX_EXTENT_KM, abs=1.0) and height < width
    assert "capped at 16394 km" in capsys.readouterr().out
    assert (tmp_path / "out" / "wide-core" / "refined-context" / "total_qpf" / "2026-10-03").is_dir()


def test_the_context_extent_is_four_core_widths_up_to_the_quarter_turn():
    assert products_door.context_extent_km(100.0) == (1500.0, None)               # the floor
    assert products_door.context_extent_km(856.0) == (6848.0, None)               # an Arizona 800 km core
    extent, why = products_door.context_extent_km(2940.0)                         # a 240 -> 60 km zoom globe
    assert round(extent) == 16394 and "23520 km" in why
    corner = 0.5 * extent * (1.0 + 0.7 ** 2) ** 0.5
    assert corner == pytest.approx(0.5 * math.pi * 6370.0)                         # the corner at a quarter turn
    assert extent < 20012.0                                                        # inside the converter's limit


# ------------------------------------------------- a grid file's lengths are in the units of its own sphere
#: A 240-to-60 km zoom globe's own figures: its shortest and longest edge on the unit sphere.
UNIT_FINE, UNIT_COARSE = 0.0077, 0.046


def _sphere_grid(path, radius, *, scale=1.0, cells=400, edges=1200):
    """A grid file with a refined patch: a fifth of its edges are UNIT_FINE, the rest run up to UNIT_COARSE."""
    np = pytest.importorskip("numpy")
    netcdf = pytest.importorskip("netCDF4")
    dc = np.concatenate([np.full(edges // 5, UNIT_FINE),
                         np.linspace(UNIT_FINE * 1.5, UNIT_COARSE, edges - edges // 5)]) * scale
    area = np.concatenate([np.full(cells // 5, UNIT_FINE * UNIT_FINE * math.sqrt(3.0) / 2.0),
                           np.full(cells - cells // 5, UNIT_COARSE * UNIT_COARSE * math.sqrt(3.0) / 2.0)]) * scale * scale
    with netcdf.Dataset(path, "w") as grid:
        if radius is not None:
            grid.setncattr("sphere_radius", radius)
        grid.createDimension("nEdges", dc.size)
        grid.createDimension("nCells", area.size)
        grid.createVariable("dcEdge", "f8", ("nEdges",))[:] = dc
        grid.createVariable("areaCell", "f8", ("nCells",))[:] = area
    return path


def test_a_unit_sphere_zoom_globe_is_branded_with_its_finest_spacing(tmp_path):
    """THE BREAKAGE (a 240-to-60 km zoom globe, hrrrv5, 2023-03-31 12Z, drawn 2026-11-14): the grid file was on the
    unit sphere (``sphere_radius = 1.0``, shortest ``dcEdge`` 0.0077), the brand's measured spacing read ``dcEdge``
    as metres, and every sounding and meteogram of the run was headed "Variable-resolution globe to 0 km"."""
    metadata = products_door.run_brand_metadata(
        forecast_dir=None, receipt={}, mesh=_sphere_grid(tmp_path / "unit.grid.nc", 1.0), limited_area=False,
        uniform=None, start="2023-03-31_12:00:00")
    brand = products_door.default_brand(**metadata)
    assert "to 0 km" not in brand
    assert brand == "WOOF-HEX-A · Variable-resolution globe to 49 km · Init 31 Mar 2023 12Z"
    assert metadata["shape"] == "variable-resolution" and metadata["spacing_measured"]
    assert metadata["spacing_km"] == pytest.approx(UNIT_FINE * 6371.229)      # 49.06 km


def test_a_registered_globe_is_branded_with_its_declared_spacing(tmp_path):
    """THE BREAKAGE (0.7.13, a 120 km globe): the run recorded no mesh name, the brand measured the grid's median
    edge (121.2 km on x1.40962) and every sounding and meteogram read "Global 121 km"."""
    grid = _sphere_grid(tmp_path / "x1.40962.grid.nc", 1.0, scale=1.0)
    metadata = products_door.run_brand_metadata(
        forecast_dir=None, receipt={}, mesh=grid, limited_area=False, uniform=None, start="2026-11-30_12:00:00")
    assert metadata["spacing_km"] == 120.0 and not metadata["spacing_measured"]
    assert products_door.default_brand(**metadata) == "WOOF-HEX-A · Global 120 km · Init 30 Nov 2026 12Z"


def test_the_same_mesh_reads_the_same_spacing_on_either_sphere(tmp_path):
    """A file already scaled to the Earth reads as before; one that names no sphere is read as metres."""
    earth = products_door.MPAS_EARTH_RADIUS_M
    unit = products_door._mesh_file_spacing(_sphere_grid(tmp_path / "unit.grid.nc", 1.0))
    scaled = products_door._mesh_file_spacing(_sphere_grid(tmp_path / "earth.grid.nc", earth, scale=earth))
    bare = products_door._mesh_file_spacing(_sphere_grid(tmp_path / "bare.grid.nc", None, scale=earth))
    assert unit == pytest.approx(scaled) and scaled == bare
    assert scaled == (pytest.approx(UNIT_FINE * earth / 1000.0), pytest.approx(UNIT_COARSE * earth / 1000.0))
    # A sphere of another radius (a file in kilometres here) is scaled the same way.
    km = products_door._mesh_file_spacing(
        _sphere_grid(tmp_path / "km.grid.nc", earth / 1000.0, scale=earth / 1000.0))
    assert km == pytest.approx(scaled)


def test_the_views_and_the_brand_measure_one_grid_with_one_scale(tmp_path):
    """The cell spacings behind the views and the brand's edges come out in the same kilometres."""
    earth = products_door.MPAS_EARTH_RADIUS_M
    for name, radius, scale in (("unit", 1.0, 1.0), ("earth", earth, earth)):
        mesh = _sphere_grid(tmp_path / f"{name}.grid.nc", radius, scale=scale)
        cells = products_door.mesh_cell_spacing_km(mesh)
        fine, coarse = products_door._mesh_file_spacing(mesh)
        assert min(cells) == pytest.approx(fine) and max(cells) == pytest.approx(coarse), name
        assert products_door.grid_length_to_earth_m(radius) == pytest.approx(earth / radius)
    assert products_door.grid_length_to_earth_m(earth) == 1.0


def test_a_regional_view_draws_the_severe_weather_set_the_arwen_route_draws():
    """WOOF 2026-11-15: a hex region rendered surface and most-unstable CAPE alone, though its frames carry HGT and
    every field the shear, helicity and composite maps read (a live hex region run)."""

    from woof.hex import products_door
    for slug in ("mlcape", "sbcin", "mlcin", "mucin", "srh_0_1km", "srh_0_3km", "bulk_shear_0_1km",
                 "bulk_shear_0_6km", "stp_fixed", "ehi_0_1km"):
        assert slug in products_door.REGIONAL_PRODUCTS
        assert slug not in products_door.GLOBAL_PRODUCTS


def test_regional_views_carry_the_lightning_threat_and_the_gust():
    """Brought from fork jacobbieker/woof PR 433 (Apache-2.0): through hex 0.6.1 a regional view had neither."""
    from woof.hex.products_door import GLOBAL_PRODUCTS, REGIONAL_PRODUCTS

    for name in ("lightning_threat_3", "10m_wind_gusts", "mlcape", "srh_0_1km", "stp_fixed"):
        assert name in REGIONAL_PRODUCTS
    assert "lightning_threat_3" not in GLOBAL_PRODUCTS


def test_a_view_gets_the_maps_its_ground_snow_and_ice_call_for():
    """render-anywhere items 36 and 39 (Everest and Lhasa; Svalbard, 22 Nov 2026): the door rendered no snow, terrain,
    freezing-level or sea-ice map anywhere, though the render door draws them from the same frames. A view whose
    ground reaches 1,500 m, or that holds snow or sea ice, now gets them; a tropical sea view gets none."""
    import numpy as np

    from woof.hex import products_door as door

    lat = np.array([27.9, 29.6, 79.0, 78.0, -17.5, -41.0])
    lon = np.array([86.9, 91.1, 14.0, 30.0, 178.7, 18.5])
    fields = {"lat": lat, "lon": lon, "terrain": np.array([7400.0, 3650.0, 900.0, 0.0, 300.0, 0.0]),
              "snow": np.array([True, False, True, False, False, False]),
              "ice": np.array([False, False, False, True, False, False])}
    everest, why = door.regime_products(fields, "region:27.7,87.2,330,230", None)
    assert {"terrain_height", "freezing_level", "snow_depth_total", "categorical_snow",
            "snow_column_max"} <= set(everest) and why == ["high ground", "snow"]
    lhasa, why = door.regime_products(fields, "region:29.72,91.0,330,220", None)
    assert "terrain_height" in lhasa and why == ["high ground", "high ground under 600 hPa"]
    # render-anywhere item 29: the plateau gets the 600 hPa map; a view standing above 5,000 m (this one-cell
    # Everest) does not, nor does one whose ground stays under 3,000 m
    assert "600mb_temperature_height_winds" in lhasa and "600mb_temperature_height_winds" not in everest
    # 700 hPa (about 3,000 m) is underground over most of the plateau: no empty 700 hPa map there (the Lhasa valley
    # rerun got one); a view whose ground is mostly lower, Sabah under Kinabalu, gets it
    assert "700mb_temperature_height_winds" not in everest + lhasa
    sabah = {"lat": np.array([6.07, 5.98, 6.3]), "lon": np.array([116.56, 116.07, 117.0]),
             "terrain": np.array([3600.0, 10.0, 400.0]), "snow": np.zeros(3, bool), "ice": np.zeros(3, bool)}
    assert "700mb_temperature_height_winds" in door.regime_products(sabah, "region:6.1,116.9,360,280", None)[0]
    assert "600mb_temperature_height_winds" in door.regime_products(sabah, "region:6.1,116.9,360,280", None)[0]
    lowland = dict(sabah, terrain=np.array([2900.0, 10.0, 400.0]))
    assert "600mb_temperature_height_winds" not in door.regime_products(lowland, "region:6.1,116.9,360,280", None)[0]
    barents, why = door.regime_products(fields, "region:77.5,29.0,400,300", None)
    assert barents == ("var:wrf_seaice",) and why == ["sea ice"]
    spitsbergen, _ = door.regime_products(fields, "region:79.2,14.4,260,300", None)
    assert {"snow_10to1_total", "snow_kuchera_total"} <= set(spitsbergen) and "terrain_height" not in spitsbergen
    # The land model's own snowfall depth: only where a frame holds it (the RUC land model writes it, Noah does not).
    assert "snowfall_window" in spitsbergen
    assert "snowfall_window" not in door.regime_products(dict(fields, snowfall_depth=False),
                                                         "region:79.2,14.4,260,300", None)[0]
    assert door.regime_products(fields, "region:-17.5,178.7,500,500", None) == ((), [])   # Fiji: none
    assert door.regime_products(fields, "region:-41.1,18.5,380,280", None) == ((), [])    # open Southern Ocean
    whole, _ = door.regime_products(fields, "latlon:-90,90,-180,179.8,0.2", None)
    assert "var:wrf_seaice" in whole and "terrain_height" in whole
    assert door.regime_products(None, "global", None) == ((), [])



def test_a_view_where_snow_falls_draws_the_runs_snowfall_from_the_whole_series(tmp_path):
    """THE BREAKAGE THIS GUARDS (woof hex 0.7.13, a December run over snow on the default suite): the only snowfall map
    asked for was the land model's own depth, which the default suite does not write, so a winter region drew no
    snowfall map at all. The 10:1 and Kuchera run totals read what every suite stores."""
    import numpy as np
    from netCDF4 import Dataset

    from woof.hex import products_door as door

    mesh, frame = tmp_path / "mesh.nc", tmp_path / "history.2026-12-16_18.00.00.nc"
    with Dataset(mesh, "w") as data:
        data.createDimension("nCells", 3)
        for name, words in (("latCell", [47.0, 47.1, 25.0]), ("lonCell", [-85.0, -85.1, -80.0])):
            data.createVariable(name, "f8", ("nCells",))[:] = np.radians(words)
    with Dataset(frame, "w") as data:
        data.createDimension("Time", None)
        data.createDimension("nCells", 3)
        data.createVariable("ter", "f4", ("nCells",))[:] = 200.0
        # Snow in the air over bare ground: no depth yet, 2 mm of water fallen as snow at the first cell.
        data.createVariable("snowh", "f4", ("Time", "nCells"))[0] = [0.0, 0.0, 0.0]
        data.createVariable("snownc", "f4", ("Time", "nCells"))[0] = [2.0, 0.0, 0.0]
    fields = door.regime_fields(mesh, [frame])
    assert fields["snow"].tolist() == [True, False, False] and fields["snowfall_depth"] is False
    added, why = door.regime_products(fields, "region:47,-85,300,300", None)
    assert why == ["snow"] and {"snow_10to1_total", "snow_kuchera_total"} <= set(added)
    assert "snowfall_window" not in added
    assert door.regime_products(fields, "region:25,-80,300,300", None) == ((), [])      # Florida draws none
    # They read every stored hour, so they go with the windowed maps and never into a frame's own draw.
    assert door.windowed_alone(added) == door.SNOWFALL_TOTALS
    assert not set(door.SNOWFALL_TOTALS) & set(door.WINDOWED_PRODUCTS)


def test_the_whole_globe_is_never_tiled_whichever_spelling_its_window_takes():
    """render-anywhere item 17, reopened (22 Nov 2026): the variable-resolution globe's lat-lon window took --tiles
    auto, so its click store was written on the picture grid (1.42 GB for 4 frames at the Cape)."""
    assert products_door.view_tiles("global", "auto") == "none"
    assert products_door.view_tiles("latlon:-90,90,-180,179.8,0.2", "auto") == "none"
    assert products_door.view_tiles("latlon:-90,90,-180,179.8,0.2", "regional") == "none"
    # a regional window keeps what the caller asked
    assert products_door.view_tiles("region:-33.4,19.1,320,320", "auto") == "auto"
    assert products_door.view_tiles("latlon:-60,10,-70,40,0.25", "regional") == "regional"
    assert products_door.view_tiles("mesh", "none") == "none"



def test_a_view_over_open_sea_gets_the_sea_surface_and_high_ground_the_snow_level():
    """render-anywhere items 36 and 45 (22 Nov 2026): no map showed the sea surface under a tropical cyclone, a polar
    low or a cold outbreak, and the snow level was not in the mountain set."""
    import numpy as np

    from woof.hex import products_door as door

    fiji = {"lat": np.array([-17.5, -18.1, -16.8, -17.0]), "lon": np.array([178.7, 178.4, 179.3, 178.0]),
            "terrain": np.array([0.0, 0.0, 600.0, 0.0]), "snow": np.zeros(4, bool), "ice": np.zeros(4, bool),
            "water": np.array([True, True, False, True])}
    added, why = door.regime_products(fiji, "region:-17.5,178.7,500,500", None)
    assert added == ("var:wrf_sst",) and why == ["open sea"]
    inland = dict(fiji, water=np.zeros(4, bool))
    assert door.regime_products(inland, "region:-17.5,178.7,500,500", None) == ((), [])
    everest = {"lat": np.array([27.9]), "lon": np.array([86.9]), "terrain": np.array([7400.0]),
               "snow": np.zeros(1, bool), "ice": np.zeros(1, bool), "water": np.zeros(1, bool)}
    assert "var:wrf_snow_level_ft" in door.regime_products(everest, "region:27.7,87.2,330,230", None)[0]


@pytest.fixture(autouse=True)
def _no_column_store(monkeypatch):
    """These tests are about the pictures, drawn from stand-in frames with no column state. A door now ends failed,
    naming the hours, when its column store lacks them (woof.hex.column_store), so the store is switched off by its
    own name here; tests/test_column_store.py tests the store and the doors' exit on it."""
    monkeypatch.setenv("WOOF_COLUMNS", "off")


def test_renderer_passes_are_bounded_by_host_memory(tmp_path, monkeypatch):
    """hex 0.7.6 walk (global-options-0): three views' rw_wrfbatch side by side on a 31 GB host, each planning on
    three quarters of the available memory, were killed for memory; the renderers now run as many at once as half
    the available memory carries at 12 GB each, the conversions untouched."""
    history = tmp_path / "history.2026-12-08_00.00.00.nc"
    history.write_bytes(b"x" * 1000)
    histories = [history]
    gib = 1024 ** 3
    # test host: 31 GB host, 25.6-28.5 GB available at the stage's start -> one renderer at a time.
    assert products_door.auto_renderer_jobs(histories, 3, available=28_500 * 1024 ** 2) == 1
    # A 2 TB host keeps the three views' renderers side by side; never more than the views drawn.
    assert products_door.auto_renderer_jobs(histories, 3, available=2048 * gib) == 3
    assert products_door.auto_renderer_jobs(histories, 1, available=2048 * gib) == 1
    # Memory that cannot be read: one at a time.
    monkeypatch.setattr(products_door, "available_memory_bytes", lambda: None)
    assert products_door.auto_renderer_jobs(histories, 3) == 1


def test_products_help_names_the_renderer_bound():
    parser = argparse.ArgumentParser()
    products_door.add_products_arguments(parser)
    text = parser.format_help()
    assert "one at a time" in text


def test_an_mpas_suite_region_is_branded_with_its_init_source(tmp_path):
    """THE BREAKAGE (0.7.6 walk, 8 Dec 2026): the MPAS suite route writes no forecast-receipt.json, so the brand of
    every hrrrv5 and default region read 'WOOF-HEX-A · Region 3 km · Init 8 Dec 2026 17Z' with no HRRR, though
    `regional --help` says it is composed from the init source.  The route's request now carries --init-source."""
    forecast = tmp_path / "fc"
    forecast.mkdir()
    (forecast / products_door.NATIVE_REQUEST).write_text(json.dumps({
        "schema": "mpas-native-door-v1", "start": "2026-12-08_17:00:00", "grid": str(tmp_path / "cull.grid.nc"),
        "init": str(tmp_path / "init.nc"),
        "init_source": "NCEP HRRR 3 km CONUS (native hybrid wrfnat + soil) 2026-12-08T17; regional row point-3000m "
                       "at [46.5, -111.0]"}), encoding="utf-8")
    receipt = products_door.forecast_receipt(forecast)
    assert products_door.receipt_text(receipt, "init", "source").startswith("NCEP HRRR")
    assert products_door.receipt_text(receipt, "init", "path") == str(tmp_path / "init.nc")
    metadata = products_door.run_brand_metadata(
        forecast_dir=forecast, receipt=receipt, mesh=None, limited_area=True, uniform=None,
        start=products_door.receipt_text(receipt, "schedule", "start_time"))
    assert metadata["source"] == "HRRR"
    assert products_door.default_brand(**{**metadata, "spacing_km": 3.0}) == \
        "WOOF-HEX-A · Region 3 km · Init HRRR 8 Dec 2026 17Z"


def test_a_step_the_host_budget_refuses_is_named_and_the_other_views_still_draw(monkeypatch, tmp_path, capsys):
    """A step the host-memory budget refuses (its measured need more than the host can give) is named in the manifest's
    budget_refused and the run ends 0 with every other view drawn. THE BREAKAGE THIS PREVENTS (run_8c4f9cfb1d59fcdc,
    18 Dec 2026): the step ran, the host ran out of memory, and the views beside it lost their maps too."""
    monkeypatch.setenv("WOOF_HEX_HOST_BUDGET_DIR", str(tmp_path / "holders"))
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = render_door._run
    words = "HOST-BUDGET refused refined-context:CATALOG over 2 frames: it needs 116.5G"

    def refuse_the_context(command, *, log_prefix, env=None):
        if log_prefix == "CATALOG" and any("/render-refined-context" in str(c) for c in command):
            raise render_door.HostBudgetRefusal(words)
        return run(command, log_prefix=log_prefix, env=env)

    monkeypatch.setattr(render_door, "_run", refuse_the_context)
    histories = _histories(tmp_path)
    args = _arguments(tmp_path, histories, case="patch-case")
    assert products_door.run_products(args) == 0
    manifest = json.loads((tmp_path / "out" / "patch-case" / "products-manifest.json").read_text())
    assert manifest["budget_refused"] == [{"view": "refined-context", "part": "frames", "reason": words}]
    assert manifest["failed_views"] == []
    assert (tmp_path / "out" / "patch-case" / "refined-core" / "total_qpf").is_dir()
    assert f"PRODUCTS budget refused view=refined-context part=frames: {words}" in capsys.readouterr().out


def test_a_host_that_cannot_hold_the_full_set_draws_the_standard_one(monkeypatch, tmp_path, capsys):
    """The full set's import holds more memory than the standard set's (a 1.62 M point globe: 22.3 GB against 16.4):
    where the host budget refuses it, the view draws the standard maps, never nothing."""
    monkeypatch.setenv("WOOF_HEX_HOST_BUDGET_DIR", str(tmp_path / "holders"))
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = render_door._run
    asked = []

    def refuse_the_full_set(command, *, log_prefix, env=None):
        if log_prefix == "CATALOG" and any("/render-refined-context" in str(c) for c in command):
            asked.append(set(command[command.index("--products") + 1].split(",")))
            if "visibility" in asked[-1]:
                raise render_door.HostBudgetRefusal("HOST-BUDGET refused")
        return run(command, log_prefix=log_prefix, env=env)

    monkeypatch.setattr(render_door, "_run", refuse_the_full_set)
    assert products_door.run_products(_arguments(tmp_path, _histories(tmp_path), case="patch-case")) == 0
    manifest = json.loads((tmp_path / "out" / "patch-case" / "products-manifest.json").read_text())
    assert manifest["budget_refused"] == [] and manifest["failed_views"] == []
    assert len(asked) == 2 and asked[1] < asked[0] and "2m_temperature_10m_winds" in asked[1]
    assert (tmp_path / "out" / "patch-case" / "refined-context" / "total_qpf").is_dir()
    assert "PRODUCTS view=refined-context draws the standard maps alone" in capsys.readouterr().out


def test_a_live_view_deferred_beside_the_forecast_is_drawn_by_the_products_pass_and_the_rest_of_its_frame_stands(
        monkeypatch, tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS (hex zoom 600 km on 62 GB host, 2026-12-18): the global view's live import, too big to
    sit beside the forecast, was run anyway and the kernel killed the forecast with it. Now the budget defers it
    (render_door.HostBudgetDeferral): the live draw ends 0 with its other views drawn and yields to the forecast; the
    deferral is kept in the run's gate folder, the first look names it in live-frames.json, and the products pass draws
    the global view's frame again, and only that view's."""
    monkeypatch.setenv("WOOF_HEX_HOST_BUDGET_DIR", str(tmp_path / "holders"))
    from woof.hex import first_look

    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    run = render_door._run
    words = "HOST-BUDGET deferred global:CATALOG over 1 frame: (hex zoom 600 km on 62 GB host, 2026-12-18)"

    def defer_the_global(command, *, log_prefix, env=None):
        if log_prefix == "CATALOG" and any("/render-global/" in str(c) for c in command):
            raise render_door.HostBudgetDeferral(words)
        return run(command, log_prefix=log_prefix, env=env)

    yielded = []
    monkeypatch.setattr(first_look, "yield_to_the_forecast", lambda: yielded.append(1) or True)
    histories = _histories(tmp_path)
    f000 = histories[0]
    gate_dir = tmp_path / "out.import-gate"
    # The live draw of f000, beside the running forecast.
    monkeypatch.setattr(render_door, "_run", defer_the_global)
    monkeypatch.setenv("WOOF_HEX_LIVE_DRAW", "1")
    monkeypatch.setenv("WOOF_HEX_BESIDE_FORECAST", "1")
    monkeypatch.setenv("WOOF_HEX_IMPORT_GATE", str(gate_dir))
    assert products_door.run_products(_arguments(tmp_path, histories[:1], case="patch-case")) == 0
    assert yielded == [1]
    case = tmp_path / "out" / "patch-case"
    manifest = json.loads((case / "products-manifest.json").read_text())
    assert manifest["budget_deferred"] == [{"view": "global", "part": "frames", "frames": [f000.name], "reason": words}]
    assert manifest["failed_views"] == [] and manifest["budget_refused"] == []
    assert (case / "refined-core" / "total_qpf").is_dir() and not list(case.glob("global/**/*_f000.png"))
    assert f"PRODUCTS budget deferred view=global part=frames frames={f000.name}: {words}" in capsys.readouterr().out
    assert first_look.deferrals(gate_dir)["global"]["frames"] == [f000.name]

    # The products pass after the forecast, with the first look's receipt naming the deferral.
    for name in ("WOOF_HEX_LIVE_DRAW", "WOOF_HEX_BESIDE_FORECAST", "WOOF_HEX_IMPORT_GATE"):
        monkeypatch.delenv(name)
    monkeypatch.setattr(render_door, "_run", run)
    receipt = tmp_path / "live-frames.json"
    receipt.write_text(json.dumps({
        "schema": "gpuwm-hex.live-frames/v1", "out": str(tmp_path / "out"), "case": "patch-case",
        "drawn": [f000.name], "stat": {f000.name: [f000.stat().st_size, f000.stat().st_mtime_ns]},
        "products": ["2m_temperature_10m_winds", "total_qpf"],
        "deferred": first_look.deferrals(gate_dir)}), encoding="utf-8")
    seen.clear()
    assert products_door.run_products(_arguments(tmp_path, histories, case="patch-case", live_frames=str(receipt))) == 0
    frames_of = lambda c: sorted(Path(x).name for x in c if Path(x).name.startswith("wrfout_d01_"))  # noqa: E731
    rest = {re.search(r"/render-([a-z0-9-]+?)-rest/", " ".join(command)).group(1): frames_of(command)
            for stage, command in seen if stage == "RENDER" and "qpf_6h" not in command[command.index("--products") + 1]}
    assert rest["global"] == ["wrfout_d01_2026-10-03_12_00_00", "wrfout_d01_2026-10-03_18_00_00"]
    assert rest["refined-core"] == rest["refined-context"] == ["wrfout_d01_2026-10-03_18_00_00"]
    assert (case / "global" / "2m_temperature_10m_winds" / "2026-10-03"
            / "hex48-3km_global_2m_temperature_10m_winds_f000.png").is_file()


def test_point_pictures_are_skipped_when_the_frames_lack_the_ground_fields(monkeypatch):
    """THE BREAKAGE (woof hex 0.7.13, the `none` suite, a 1 h 3 km region, 21 Dec 2026): the frames had
    surface_pressure but no t2m, q2, u10 or v10; only surface_pressure was looked for, rw_hex_points refused ("carries
    no T2, which a sounding needs") and the products ended with exit 1, every map drawn."""
    from types import SimpleNamespace

    import woof.netcdf_bridge as bridge

    full = {"surface_pressure", "t2m", "q2", "u10", "v10"}
    heads = {"history.2026-12-19_12.00.00.nc": full, "history.2026-12-19_13.00.00.nc": {"surface_pressure"}}
    monkeypatch.setattr(bridge, "open_dataset",
                        lambda path: SimpleNamespace(variables=dict.fromkeys(heads[Path(path).name])))
    frames = [Path("/run") / name for name in heads]
    assert products_door.histories_without_ground(frames) == (frames, ["t2m", "q2", "u10", "v10"])
    heads["history.2026-12-19_13.00.00.nc"] = full
    assert products_door.histories_without_ground(frames) == ([], [])


def test_the_done_line_counts_the_maps_drawn_while_the_forecast_ran(tmp_path):
    """A 1 h held_suarez run on a 3 km region (21 Dec 2026) drew both frames live, 199 maps, and its products pass
    ended "maps=0": the tree's maps are counted, the point pictures apart."""
    for rel in ("refined-core/500mb_height_winds/2026-12-19/a_f001.png", "refined-core/qpf_1h/2026-12-19/a_f001.png",
                "points/milan/a_f001.png"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"png")
    assert products_door.maps_in_tree(tmp_path) == 2
    assert products_door.maps_in_tree(tmp_path / "absent") == 0
