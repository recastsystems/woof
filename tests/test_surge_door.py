"""The storm-surge door runs on a pip install: no CUDA toolkit, sea floor fetched, forecast files read."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from woof.ocean.surge import _gpu, door

SURGE = Path(_gpu.__file__).parent


def test_no_surge_path_asks_for_nvcc():
    """Both doors stopped at 'nvcc is required' on every pip install (3.0.19)."""
    for path in (*SURGE.glob("*.py"), *(SURGE / "kernels").glob("*.cu")):
        text = path.read_text(encoding="utf-8")
        assert "which(" not in text and "cuda_runtime" not in text, path.name


@pytest.mark.parametrize("name,kernels", [
    ("surge.cu", ("init", "wave", "timestep", "faces", "draining", "limit_faces", "advance", "tick",
                  "keep", "extract", "gauge", "statistics", "mask_maxima", "reset_wave")),
    ("device.cu", ("device_init", "device_clock", "device_stress", "device_boundary", "device_draining",
                   "device_advance", "faces", "limit_faces"))])
def test_the_kernels_compile_with_the_runtime_compiler(name, kernels):
    pytest.importorskip("cupy.cuda.compiler")
    from cupy.cuda import nvrtc
    try:
        nvrtc.getVersion()
    except Exception as error:  # noqa: BLE001 - a machine without NVRTC, not a kernel that fails to compile
        pytest.skip(f"no NVRTC here: {error}")
    # NVRTC alone, so a machine without a card compiles too; through the keyed helper (A160)
    from woof.nvrtc_cache_key import compile_program
    ptx = compile_program(_gpu.source(name), (*_gpu.OPTIONS, "-arch=compute_80"), name=name)
    text = ptx if isinstance(ptx, bytes) else ptx.encode()
    for kernel in kernels:
        assert kernel.encode() in text


def test_structures_have_the_layout_the_kernels_read():
    sizes = {n: getattr(_gpu, n).itemsize for n in
             ("PARAMETERS", "CLOCK", "STATISTICS", "DEVICE_PARAMETERS", "DEVICE_PLANES")}
    assert sizes == dict(PARAMETERS=144, CLOCK=56, STATISTICS=32, DEVICE_PARAMETERS=56, DEVICE_PLANES=192)
    text = (SURGE / "kernels" / "device.cu").read_text(encoding="utf-8")
    body = text[text.index("struct DevicePlanes"):text.index("};", text.index("struct DevicePlanes"))]
    assert body.replace(" ", "").count("*") == len(_gpu.PLANES)


def test_forecast_files_of_one_grid_without_receipts(tmp_path):
    for name in ("wrfout/wrfout_d01_2026-01-01_00_00_00", "wrfout/wrfout_d01_2026-01-01_01_00_00",
                 "wrfout/wrfout_d02_2026-01-01_00_00_00", "ready/wrfout_d01_2026-01-01_00_00_00.json"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
    assert [p.name[-19:] for p in door.forecast_files(tmp_path, 1)] == [
        "2026-01-01_00_00_00", "2026-01-01_01_00_00"]
    with pytest.raises(FileNotFoundError, match="--domain"):
        door.forecast_files(tmp_path, 3)


def test_sea_floor_is_fetched_once_and_retried_after_a_server_error(tmp_path):
    box = door.etopo_box(dict(west=270., east=275., south=27., north=31.))
    assert box["west"] == pytest.approx(-90.05) and box["east"] == pytest.approx(-84.95)
    asked = []

    def opener(url, timeout):
        asked.append(url)
        if len(asked) == 1:
            raise HTTPError(url, 503, "busy", {}, None)
        return io.BytesIO(b"CDF\x02rest")

    first = door.fetch_etopo(box, tmp_path, opener=opener, wait=lambda s: None)
    again = door.fetch_etopo(box, tmp_path, opener=opener, wait=lambda s: None)
    assert first == again and first.read_bytes() == b"CDF\x02rest" and len(asked) == 2
    assert "west=-90.0500" in asked[0] and not list(tmp_path.glob("*.part"))
    # the second try went to NOAA's other host, whose file names its axes in full
    assert "ngdc.noaa.gov" in asked[0] and "coastwatch" in asked[1] and "%5B(-90.0500):2:(-84.9500)%5D" in asked[1]
    assert door.etopo_axes(first) == dict(latitude="latitude", longitude="longitude")
    assert door.etopo_axes(tmp_path / "etopo2022-30s_x.nc") == dict(latitude="lat", longitude="lon")
    with pytest.raises(ValueError, match="--bathymetry"):
        door.etopo_box(dict(west=176., east=184., south=-20., north=-10.))


def test_a_forecast_becomes_a_case(tmp_path, monkeypatch):
    """The grid is the box the reader found, at the asked spacing, in the sea floor's longitudes."""
    from woof.ocean.surge import driver
    source = tmp_path / "run"
    source.mkdir()
    (source / "wrfout_d01_2026-01-01_00_00_00").write_bytes(b"x")

    def call(command, *, log, timeout=0):
        assert command[1] == "forecast"
        request = json.loads(Path(command[2]).read_text())
        assert request["files"][0].endswith("00_00_00")
        (Path(command[3]) / "forecast.json").write_text(json.dumps(dict(
            grid=dict(nx=9, ny=9, west=271., east=273., south=29., north=31.), duration_seconds=7200.)))
    monkeypatch.setattr(driver, "_native", lambda *a: "rw_bathy")
    monkeypatch.setattr(driver, "_call", call)
    monkeypatch.setattr(door, "fetch_etopo", lambda box, cache: tmp_path / "floor.nc")
    case = json.loads(door.forecast_case(source, tmp_path / "out", domain=1, spacing_km=1., output_hours=1.,
                                         bathymetry=None, elevation="z", datum="", water_level=.5).read_text())
    assert case["grid"]["west"] == -89. and case["grid"]["ny"] == 223 and case["grid"]["nx"] == 194
    assert case["duration_seconds"] == 7200. and case["initial_water_level_m"] == .5
    assert case["bathymetry"]["elevation_units"] == "m"     # CoastWatch's file states none


def test_a_stage_that_stops_is_one_line_not_a_traceback(tmp_path, monkeypatch, capsys):
    from woof.cli import main

    def stopped(*a, **k):
        raise RuntimeError("the sea floor could not be fetched; try again, or give a NetCDF file with --bathymetry.")
    monkeypatch.setattr(door, "forecast_case", stopped)
    assert main(["surge", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "woof surge: the sea floor could not be fetched" in capsys.readouterr().err


def test_the_command_is_registered():
    from woof.cli import build_parser
    args = build_parser().parse_args(["surge", "runs/x", "--spacing-km", "2"])
    assert args.func is door.surge_main or args.command == "surge"
    assert args.spacing_km == 2.
