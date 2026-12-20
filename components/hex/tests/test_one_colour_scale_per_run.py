"""One colour scale per product and view for a whole run (render_door.scale_environment).

THE BREAKAGE THESE PREVENT (a 120 km globe, 19 Dec 2026): each hour's maps come from a renderer start of their own, which
chose its scale from its own field, so the whole globe's 2 m temperature ran -60 to 120 F at hours 0 and 1 and up to 16 F
lower at hours 2 and 3: the same sea changed colour in the loop.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from woof.hex import render_door, store_record
from woof.hex.render_door import GLOBE_STANDARD_SCALES, SCALE_HOLD_ENV, SCALE_HOLD_FOLDER, SCALES_ENV, scale_environment


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for name in (SCALE_HOLD_ENV, SCALES_ENV):
        monkeypatch.delenv(name, raising=False)


def test_every_hour_of_a_run_is_given_one_folder_and_another_run_another(tmp_path):
    first = scale_environment(tmp_path, "2024-05-21_12:00:00", globe=False)
    assert first == {SCALE_HOLD_ENV: str(tmp_path / SCALE_HOLD_FOLDER / "20240521120000")}
    assert scale_environment(tmp_path, "2024-05-21_12:00:00", globe=False) == first
    assert scale_environment(tmp_path, "2024-05-22_12:00:00", globe=False) != first
    assert scale_environment(tmp_path, None, globe=False)[SCALE_HOLD_ENV].endswith("run")


def test_a_whole_globe_keeps_the_fixed_2_m_temperature_colours(tmp_path):
    words = scale_environment(tmp_path, "x", globe=True)[SCALES_ENV]
    assert words.split(";") == [f"{p}=standard" for p in GLOBE_STANDARD_SCALES]


def test_what_the_caller_set_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv(SCALE_HOLD_ENV, "/elsewhere")
    monkeypatch.setenv(SCALES_ENV, "2m_temperature_10m_winds=0:50; qpf_1h=0:2;")
    assert scale_environment(tmp_path, "x", globe=True) == {
        SCALES_ENV: "2m_temperature_10m_winds=0:50;qpf_1h=0:2;2m_temperature=standard"}
    monkeypatch.setenv(SCALES_ENV, "all=standard")
    assert scale_environment(tmp_path, "x", globe=True) == {}


def test_the_render_door_hands_the_folder_to_the_renderer(tmp_path, monkeypatch):
    """Over stand-in engines: a globe's and a region's renderer starts name the delivered tree's folder."""
    import argparse

    history, mesh = tmp_path / "cuda-history.2026-10-10_06.00.00.nc", tmp_path / "mesh.nc"
    history.write_bytes(b"h")
    mesh.write_bytes(b"m")
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda explicit=None: Path("rw_mpas_convert"))
    monkeypatch.setattr(render_door, "resolve_renderer_exe", lambda explicit=None: Path("rw_wrfbatch"))
    monkeypatch.setattr(render_door, "engine_accepts", lambda exe, flag: True)
    monkeypatch.setattr(render_door, "sha256_file", lambda path: "0" * 64)
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    (tmp_path / "basemap/natural_earth_110m").mkdir(parents=True)
    (tmp_path / "basemap/natural_earth_110m/ne_110m_coastline.shp").write_bytes(b"s")
    monkeypatch.setenv("RUSTWX_BASEMAP_DIR", str(tmp_path / "basemap"))
    seen: list[dict] = []

    def fake_run(command, *, log_prefix, env=None):
        command = [str(part) for part in command]
        out = ""
        if log_prefix == "CONVERT":
            wrfout = Path(command[command.index("--out-dir") + 1]) / "wrfout_d01_2026-10-10_06_00_00"
            wrfout.write_bytes(b"w")
            Path(command[command.index("--json") + 1]).write_text(json.dumps({"grid_label": "hex 121 km", "frames": [
                {"output": str(wrfout), "valid_time": "2026-10-10T06:00:00", "lead_seconds": 21600,
                 "absent_wrf_fields": []}]}), encoding="utf-8")
        elif log_prefix == "CATALOG":
            out = "PRODUCT\t2m_temperature\tdirect\trenderable\tready\t\n"
        elif log_prefix == "RENDER":
            seen.append(env)
            raw = Path(command[command.index("--out-dir") + 1])
            png = raw / "rustwx_wrf_20261010_0z_f006_hex121km_2m_temperature.png"
            png.write_bytes(b"png")
            (raw / "render-georef.json").write_text(json.dumps({
                "schema": "rustwx.render-georef/v1", "panels": {png.name: {"projection": "latlon"}},
                "without_georeference": []}), encoding="utf-8")
            out = f"RENDERED 2m_temperature {png}\n"
        return subprocess.CompletedProcess(command, 0, out, "")

    monkeypatch.setattr(render_door, "_run", fake_run)
    for window in ("global", "latlon:20,50,-120,-70,0.25"):
        args = argparse.Namespace(
            history=[str(history)], mesh=str(mesh), init=None, compose=None, compose_base_only=False,
            out=str(tmp_path / "png"), scratch=None, products="2m_temperature", frames="all", window=window,
            field_set="full", simulation_start="2026-10-10_00:00:00", size="1400x1000", heavy=False, nc_format="cdf2",
            keep_scratch=False, convert_exe=None, renderer_exe=None, view=None, model_label="hex", source_label=None)
        assert render_door.run_render(args) == 0
    folder = str(tmp_path / "png" / SCALE_HOLD_FOLDER / "20261010000000")
    assert [env[SCALE_HOLD_ENV] for env in seen] == [folder, folder]
    assert "2m_temperature_10m_winds=standard" in seen[0][SCALES_ENV] and SCALES_ENV not in seen[1]


def test_a_redraw_reads_the_scales_its_run_holds():
    """The redraw starts the renderer once an hour as well; its words come from the same function."""
    import inspect

    text = inspect.getsource(store_record.redraw)
    assert "render_door.scale_environment(" in text and "env=view_env" in text

