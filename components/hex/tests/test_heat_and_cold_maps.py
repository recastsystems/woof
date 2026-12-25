"""Heat stress and wind chill maps are drawn where they show something, and by name whatever they show.

THE BREAKAGE THESE PREVENT (a January snowstorm at 3 km): the default set drew a wet bulb globe temperature map every
hour, and each was one dark blue, because every value lay below the 50 F its scale starts at.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from woof.hex import products_door, render_door

REASON = ("nothing to show yet: wet-bulb globe temperature of 50 F (10 C) or more covers less than one cell in a "
          "hundred of the map in these frames")
HOURS = ("06", "07")


@pytest.fixture
def door(tmp_path, monkeypatch):
    """The render door over stand-in engines. ``warm`` names the hours whose air reaches the scale."""
    mesh = tmp_path / "mesh.nc"
    mesh.write_bytes(b"m")
    histories = [tmp_path / f"cuda-history.2026-01-10_{hour}.00.00.nc" for hour in HOURS]
    for history in histories:
        history.write_bytes(b"h")
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda explicit=None: Path("rw_mpas_convert"))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda explicit=None: Path("rw_wrfbatch"))
    monkeypatch.setattr(render_door, "engine_accepts", lambda exe, flag: flag == "--when-shown")
    monkeypatch.setattr(render_door, "sha256_file", lambda path: "0" * 64)
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    (tmp_path / "basemap/natural_earth_110m").mkdir(parents=True)
    (tmp_path / "basemap/natural_earth_110m/ne_110m_coastline.shp").write_bytes(b"s")
    monkeypatch.setenv("RUSTWX_BASEMAP_DIR", str(tmp_path / "basemap"))
    commands: list[list[str]] = []

    def run(products, *, when_shown=(), warm=(), **more):
        def fake_run(command, *, log_prefix, env=None):
            command = [str(part) for part in command]
            out = ""
            if log_prefix == "CONVERT":
                folder = Path(command[command.index("--out-dir") + 1])
                frames = []
                for index, hour in enumerate(HOURS):
                    wrfout = folder / f"wrfout_d01_2026-01-10_{hour}_00_00"
                    wrfout.write_bytes(b"w")
                    frames.append({"output": str(wrfout), "valid_time": f"2026-01-10T{hour}:00:00",
                                   "lead_seconds": 3600 * int(hour), "absent_wrf_fields": []})
                Path(command[command.index("--json") + 1]).write_text(
                    json.dumps({"grid_label": "hex 3 km", "frames": frames}), encoding="utf-8")
            elif log_prefix == "CATALOG":
                out = "".join(f"PRODUCT\t{slug}\tderived\trenderable\tready\t\n" for slug in products.split(","))
            elif log_prefix == "RENDER":
                commands.append(command)
                raw = Path(command[command.index("--out-dir") + 1])
                frame = command[command.index("--frames") + 1]
                hour = (HOURS[int(frame)] if frame != "all"
                        else next(hour for hour in HOURS if any(f"_{hour}_00_00" in part for part in command)))
                waits = command[command.index("--when-shown") + 1].split(",") if "--when-shown" in command else []
                for slug in command[command.index("--products") + 1].split(","):
                    if slug in waits and hour not in warm:
                        out += f"SKIPPED {slug} {REASON}\n"
                        continue
                    png = raw / f"rustwx_wrf_20260110_0z_f0{hour}_hex3km_{slug}.png"
                    png.write_bytes(b"png")
                    out += f"RENDERED {slug} {png}\n"
            return subprocess.CompletedProcess(command, 0, out, "")

        monkeypatch.setattr(render_door, "_run", fake_run)
        args = argparse.Namespace(
            history=[str(p) for p in histories], mesh=str(mesh), init=None, compose=None, compose_base_only=False,
            out=str(tmp_path / "png"), scratch=None, products=products, frames="all", window="latlon:35,42,-100,-90,0.03",
            field_set="full", simulation_start="2026-01-10_00:00:00", size="1400x1000", heavy=False, nc_format="cdf2",
            keep_scratch=False, convert_exe=None, renderer_exe=None, view="mesh", model_label="hex", source_label=None,
            standard_set=True, when_shown=when_shown, **more)
        code = render_door.run_render(args)
        return code, json.loads(max((tmp_path / "png/mesh").glob("render-manifest*.json"),
                                    key=lambda path: path.stat().st_mtime_ns).read_text(encoding="utf-8"))

    run.commands = commands
    return run


def test_a_map_with_nothing_on_it_is_named_once_with_its_reason_and_counts_as_nothing(door, capsys):
    code, manifest = door("2m_temperature,wbgt_2m", when_shown=("wbgt_2m",))
    assert code == 0
    assert manifest["products_unavailable"] == {"wbgt_2m": REASON}
    assert manifest["products_drawn"] == "2m_temperature"
    assert {key: manifest["counts"][key] for key in ("rendered", "skipped", "failed")} == {
        "rendered": 2, "skipped": 0, "failed": 0}
    assert all(frame["skipped"] == [] for frame in manifest["frames"])
    assert capsys.readouterr().out.count("wbgt_2m") == 1


def test_a_map_that_begins_later_is_drawn_from_there(door):
    code, manifest = door("2m_temperature,wbgt_2m", when_shown=("wbgt_2m",), warm=("07",))
    assert code == 0 and manifest["products_unavailable"] == {}
    assert [frame["rendered"] for frame in manifest["frames"]] == [["2m_temperature"], ["2m_temperature", "wbgt_2m"]]
    assert manifest["products_drawn"] == "2m_temperature,wbgt_2m" and manifest["counts"]["skipped"] == 0


def test_a_map_asked_for_by_name_is_drawn(door):
    code, manifest = door("2m_temperature,wbgt_2m")
    assert code == 0 and manifest["counts"]["rendered"] == 4 and manifest["products_unavailable"] == {}
    assert not any("--when-shown" in command for command in door.commands)


def test_a_draw_whose_every_map_had_nothing_to_show_is_no_failure(door):
    code, manifest = door("wbgt_2m", when_shown=("wbgt_2m",))
    assert code == 0
    assert {key: manifest["counts"][key] for key in ("rendered", "skipped", "failed")} == {
        "rendered": 0, "skipped": 0, "failed": 0}


def test_a_segment_without_a_whole_hour_has_no_window_map_due(door, capsys):
    """The stand-in draws the series at its first hour alone, as the renderer closes windows on whole hours: that map is
    the earlier segment's. The view of a moving run's last half hour was reported as not drawn."""
    code, manifest = door("qpf_1h", series=True, output_leads={3600 * int(HOURS[1])})
    assert code == 0 and manifest["counts"]["rendered"] == 0 and len(manifest["frames"]) == 1
    assert "whole hours" in capsys.readouterr().out
    # The hour the map belongs to has it.
    code, manifest = door("qpf_1h", series=True, output_leads={3600 * int(HOURS[0])})
    assert code == 0 and manifest["frames"][0]["rendered"] == ["qpf_1h"]


def test_the_hours_drawn_during_the_run_are_not_asked_again_for_what_they_left_out(door):
    door("2m_temperature,wbgt_2m", when_shown=("wbgt_2m",))
    door.commands.clear()
    code, manifest = door("2m_temperature,wbgt_2m", when_shown=("wbgt_2m",), series=True, preserve_leads=["f006", "f007"])
    assert code == 0 and door.commands == [], "no renderer start for a map each hour had nothing to show on"
    assert manifest["counts"]["preserved"] == 2 and manifest["counts"]["failed"] == 0
    assert manifest["products_unavailable"]["wbgt_2m"].startswith(render_door.NOTHING_TO_SHOW)
    # An hour no draw reached is drawn whole.
    code, manifest = door("2m_temperature,wbgt_2m", when_shown=("wbgt_2m",), warm=("07",), series=True,
                          preserve_leads=["f006"])
    assert code == 0 and [command[command.index("--products") + 1] for command in door.commands] == [
        "2m_temperature,wbgt_2m"]
    assert manifest["products_unavailable"] == {} and manifest["frames"][1]["rendered"] == ["2m_temperature", "wbgt_2m"]


def test_a_views_own_list_names_its_maps(monkeypatch):
    def waits(choice):
        monkeypatch.setenv(products_door.VIEW_PRODUCTS_ENV, choice)
        return products_door.when_shown("mesh", products_door.view_products_table())

    assert waits("full") == waits("standard") == render_door.HEAT_AND_COLD_PRODUCTS
    assert waits('{"mesh": ["wbgt_2m", "total_qpf"]}') == ("heat_index_2m", "wind_chill_2m")
    assert waits('{"global": ["wbgt_2m"]}') == render_door.HEAT_AND_COLD_PRODUCTS
    for products in products_door.view_product_lists(()):
        assert set(render_door.HEAT_AND_COLD_PRODUCTS) <= set(products)


def test_a_view_drawn_in_parts_does_not_call_a_drawn_map_unavailable():
    part = lambda drawn, unavailable: (0, {"counts": {"rendered": 1}, "products_drawn": drawn,
                                           "products_unavailable": unavailable}, None)
    _, merged, _ = products_door._merge_views([
        part("2m_temperature", {"wbgt_2m": REASON, "hdw": "not in the renderer catalog"}), part("wbgt_2m", {})])
    assert merged["products_unavailable"] == {"hdw": "not in the renderer catalog"}
    _, merged, _ = products_door._merge_views([part("2m_temperature", {"wbgt_2m": REASON}), part("qpf_1h", {})])
    assert merged["products_unavailable"] == {"wbgt_2m": REASON}
