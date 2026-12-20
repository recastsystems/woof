"""A fine region too wide for a projected window draws its maps on lat-lon, and a view the converter refuses by name
never fails a run whose other views were made (woof hex 0.7.12).

THE BREAKAGE THESE PREVENT (price-cliff leg B, 18 Dec 2026): `mesh-plan --global-mesh --generate --run` of a 120 km
globe with a 60 km box 50 S-50 N, 160 W-4 W (87,906 cells, gfs_v17) forecast, then rw_mpas_convert refused the
refined-core view ("the refined region reaches 102.76 degrees of arc from its own centre, past the 90.00 degree
horizon a projected window has"), the products exited 1 and the command returned 2 with 51 global maps drawn.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from woof.hex import export_door, fine_regions, products_door, render_door  # noqa: E402
from test_products_door import _arguments, _histories, _points_stand_in, _stand_in_engines  # noqa: E402

LEG_B_WINDOW = ("latlon:-61.40657131501348,62.85454035403538,-175.45389179142092,12.018307117970181,"
                "0.5402657029089081")


def _sphere(n=60000):
    """Points spread evenly over the sphere (a Fibonacci lattice), in radians."""
    k = np.arange(n) + 0.5
    lat = np.arcsin(1.0 - 2.0 * k / n)
    lon = (np.pi * (1.0 + 5.0 ** 0.5) * k) % (2.0 * np.pi) - np.pi
    return lat, lon


def _box_mesh(south, north, west, east, fine=60.0, coarse=130.0, ramp=30.0):
    """A globe at ``coarse`` km with a ``fine`` km box (degrees; east may pass 180), its spacing ramping over ``ramp``
    degrees outside the box, as the generator grades a zone into its background."""
    lat, lon = _sphere()
    lat_d, lon_d = np.degrees(lat), np.degrees(lon)
    dlat = np.maximum(0.0, np.maximum(south - lat_d, lat_d - north))
    rel = (lon_d - west) % 360.0
    width = (east - west) % 360.0 or 360.0
    dlon = np.where(rel <= width, 0.0, np.minimum(rel - width, 360.0 - rel)) * np.cos(lat)
    spacing = fine + (coarse - fine) * np.clip(np.hypot(dlat, dlon) / ramp, 0.0, 1.0)
    return lat, lon, spacing


def _parsed(window):
    assert window.startswith("latlon:")
    return [float(v) for v in window.split(":", 1)[1].split(",")]


def _covers(west, east, lon):
    """Whether the run of longitude west..east (east may pass 180, as the converter takes it) holds ``lon``."""
    return (lon - west) % 360.0 <= east - west


def test_the_leg_b_box_is_framed_on_latlon_over_its_fine_cells():
    framed = fine_regions.wide_window_from_arrays(*_box_mesh(-50.0, 50.0, -160.0, -4.0))
    assert framed is not None
    window, why = framed
    south, north, west, east, step = _parsed(window)
    assert south < -50.0 and north > 50.0 and east - west < 360.0 and -90.0 <= south and north <= 90.0
    # the whole box and its edges, and not the far side of the globe (the Indian Ocean)
    assert all(_covers(west, east, lon) for lon in (-160.0, -100.0, -4.0)) and not _covers(west, east, 80.0)
    # the fine cells' own spacing, every extent a whole number of steps, inside the converter's 2,000 points a side
    assert step == pytest.approx(math.degrees(60.0 / fine_regions._EARTH_KM), rel=0.05)
    for extent in (east - west, north - south):
        assert extent / step == pytest.approx(round(extent / step), abs=1e-6)
        assert round(extent / step) + 1 <= fine_regions.WIDE_MAX_POINTS
    assert "past the 90 degree horizon" in why


def test_a_region_the_converter_can_project_keeps_its_own_window():
    assert fine_regions.wide_window_from_arrays(*_box_mesh(30.0, 50.0, -110.0, -80.0)) is None


def test_a_uniform_globe_has_no_wide_window():
    lat, lon = _sphere(20000)
    assert fine_regions.wide_window_from_arrays(lat, lon, np.full(lat.shape, 120.0)) is None


def test_a_wide_region_across_the_antimeridian_runs_east_past_180():
    framed = fine_regions.wide_window_from_arrays(*_box_mesh(-50.0, 50.0, 120.0, 276.0))
    south, north, west, east, step = _parsed(framed[0])
    assert west < 120.0 < 180.0 < east and east - west < 360.0  # one run across the antimeridian, east past 180
    assert all(_covers(west, east, lon) for lon in (120.0, 180.0, -84.0)) and not _covers(west, east, 30.0)


def test_the_door_window_mesh_resolves_to_the_wide_box(monkeypatch):
    monkeypatch.setattr(fine_regions, "separate_regions", lambda mesh: None)
    monkeypatch.setattr(fine_regions, "wide_window", lambda mesh: (LEG_B_WINDOW, "wide"))
    assert fine_regions.mesh_window("m.grid.nc") == (LEG_B_WINDOW, "wide")
    plan = export_door.export_plan("mesh", "m.grid.nc")
    assert [(p["view"], p["window"]) for p in plan] == [("mesh", LEG_B_WINDOW)]


def _converter(monkeypatch, *, mesh_stderr=None, mesh_rc=1):
    """The stand-in converter (test_products_door) answering --window mesh with a refusal or a crash, and a lat-lon
    window with its own bounds, as rw_mpas_convert's receipt records them."""
    fake = render_door._run

    def run(command, *, log_prefix, env=None):
        command = [str(c) for c in command]
        window = command[command.index("--window") + 1] if "--window" in command else None
        if log_prefix == "CONVERT" and window == "mesh" and mesh_stderr is not None:
            return type("Refused", (), {"returncode": mesh_rc, "stdout": "", "stderr": mesh_stderr})()
        result = fake(command, log_prefix=log_prefix, env=env)
        if log_prefix == "CONVERT" and window and window.startswith("latlon:"):
            south, north, west, east, step = _parsed(window)
            report = Path(command[command.index("--json") + 1])
            doc = json.loads(report.read_text(encoding="utf-8"))
            doc["window_spec"] = {"kind": "latlon", "south": south, "north": north, "west": west, "east": east}
            report.write_text(json.dumps(doc), encoding="utf-8")
        return result

    monkeypatch.setattr(render_door, "_run", run)


REFUSAL = ("rw_mpas_convert: the refined region reaches 102.76 degrees of arc from its own centre, past the 90.00 "
           "degree horizon a projected window has")


def test_a_view_the_converter_refuses_by_name_does_not_fail_the_run(monkeypatch, tmp_path, capsys):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    _converter(monkeypatch, mesh_stderr=REFUSAL)
    monkeypatch.setenv("WOOF_COLUMNS", "off")  # the stand-in engines write no column store
    args = _arguments(tmp_path, _histories(tmp_path), case="refused")
    args.no_points = True
    assert products_door.run_products(args) == 0
    manifest = json.loads((tmp_path / "out" / "refused" / "products-manifest.json").read_text(encoding="utf-8"))
    assert manifest["failed_views"] == []
    assert [(v["view"], v["reason"]) for v in manifest["refused_views"]] == [
        ("refined-core", f"rw_mpas_convert exited 1: {REFUSAL}")]
    assert manifest["maps_rendered"] > 0
    lines = capsys.readouterr().out.splitlines()
    assert f"PRODUCTS refused view=refined-core: rw_mpas_convert exited 1: {REFUSAL}" in lines


def test_a_converter_crash_still_fails_the_run(monkeypatch, tmp_path):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    _converter(monkeypatch, mesh_stderr="thread 'main' panicked at src/window.rs:1:1", mesh_rc=101)
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    args = _arguments(tmp_path, _histories(tmp_path), case="crash")
    args.no_points = True
    assert products_door.run_products(args) == 1
    manifest = json.loads((tmp_path / "out" / "crash" / "products-manifest.json").read_text(encoding="utf-8"))
    assert manifest["failed_views"] == ["refined-core"] and manifest["refused_views"] == []


def test_a_wide_core_is_drawn_on_latlon_and_its_context_is_left_out_by_name(monkeypatch, tmp_path, capsys):
    seen: list = []
    _stand_in_engines(monkeypatch, tmp_path, uniform=False, seen=seen)
    _points_stand_in(monkeypatch, seen)
    _converter(monkeypatch, mesh_stderr=REFUSAL)  # 'mesh' itself would be refused, as on leg B
    monkeypatch.setattr(fine_regions, "wide_window", lambda mesh: (LEG_B_WINDOW, "wide"))
    monkeypatch.setattr(products_door, "wide_window", lambda mesh: (LEG_B_WINDOW, "wide"))
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    args = _arguments(tmp_path, _histories(tmp_path), case="wide")
    args.no_points = True
    assert products_door.run_products(args) == 0
    manifest = json.loads((tmp_path / "out" / "wide" / "products-manifest.json").read_text(encoding="utf-8"))
    views = {v["view"]: v for v in manifest["views"]}
    assert views["refined-core"]["rc"] == 0 and manifest["refused_views"] == [] and manifest["failed_views"] == []
    windows = [c[c.index("--window") + 1] for stage, c in seen if stage == "CONVERT" and "--window" in c]
    assert LEG_B_WINDOW in windows and "mesh" not in windows
    assert "refined-context" not in views
    assert [v["view"] for v in manifest["views_not_drawn"]] == ["refined-context"]
    assert (tmp_path / "out" / "wide" / "refined-core" / "total_qpf" / "2026-10-03").is_dir()
    assert any(line.startswith("PRODUCTS refined-context not drawn: ") for line in capsys.readouterr().out.splitlines())


def test_the_mesh_plan_receipt_names_a_refused_view_and_the_run_is_complete(tmp_path, monkeypatch):
    from woof.hex import card_fit, mesh_plan_door
    from test_mesh_plan_door_defaults import _args, _bind

    _bind(tmp_path, monkeypatch, [])
    stand_in = card_fit.run_stage
    refused = [{"view": "refined-core", "window": "mesh", "reason": f"rw_mpas_convert exited 1: {REFUSAL}"}]

    def run(argv, *, name, directory, env):
        result = stand_in(argv, name=name, directory=directory, env=env)
        if name == "products":
            out = Path(argv[argv.index("--out") + 1]) / argv[argv.index("--case") + 1]
            out.mkdir(parents=True)
            (out / "products-manifest.json").write_text(json.dumps({"refused_views": refused, "views_not_drawn": []}))
        return result

    monkeypatch.setattr(card_fit, "run_stage", run)
    request = _args(tmp_path, "--generate", "--run", "--source", "gfs", "--cycle", "2023-03-31T12",
                    "--physics-suite", "convection_permitting")
    assert mesh_plan_door.run_global_mesh(request) == 0
    receipt = json.loads((tmp_path / "global-vr-receipt.json").read_text())
    assert receipt["status"] == "complete" and receipt["products_refused_views"] == refused
    assert "products_views_not_drawn" not in receipt
