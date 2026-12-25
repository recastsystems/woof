"""``--grib2`` on export, global and forecast (woof.hex.grib2_door)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

from woof.hex import export_door, grib2_door
from woof.hex.errors import MpasPortError

grib2_live = pytest.importorskip("woof.grib2_live")


def _exporter(requests, *, code=0, write=True):
    def invoke(request):
        requests.append(request)
        if write:
            for name in ("wrfsfc_d01_20261216T130000Z.grib2", "wrfprs_d01_20261216T130000Z.grib2"):
                (Path(request["out"]) / name).write_bytes(b"GRIB")
        return code
    return invoke


def test_each_grid_gets_its_own_folder_and_a_surface_export_no_levels(tmp_path):
    rows = [{"view": view, "frame": str(tmp_path / view / f"wrfout_{hour}")} for hour in (13, 12)
            for view in ("global", "nest")]
    asked = []
    done = grib2_door.write_grids(rows, tmp_path, field_set="full", invoke=_exporter(asked))
    assert [row["view"] for row in done] == ["global", "nest"] and all(row["files"] == 2 for row in done)
    assert asked[0]["out"] == str((tmp_path / "global" / "grib2").resolve()) and asked[0]["fields"] == "standard"
    assert [p.rsplit("_", 1)[1] for p in asked[0]["inputs"]] == ["12", "13"]
    grib2_door.write_grids(rows[:1], tmp_path, field_set="surface", invoke=_exporter(asked))
    assert asked[-1]["fields"] == "surface"


@pytest.mark.parametrize("code, write", [(1, True), (0, False)])
def test_a_failed_export_is_named(tmp_path, code, write):
    with pytest.raises(MpasPortError, match="the NetCDF files of global are written"):
        grib2_door.write_grids([{"view": "global", "frame": "f"}], tmp_path, field_set="full",
                               invoke=_exporter([], code=code, write=write))


def test_the_converter_is_asked_for_the_surface_fields_a_grib2_file_carries(monkeypatch):
    from woof.hex import render_door
    monkeypatch.setattr(render_door, "engine_accepts", lambda exe, word: exe == "new")
    names = {(exe, grib2, field_set): grib2_door.converter_field_set(field_set, grib2, exe)
             for exe in ("new", "old") for grib2 in (True, False) for field_set in ("full", "surface")}
    assert names["new", True, "full"] == "grib2" and names["new", True, "surface"] == "grib2-surface"
    assert all(got == asked for (exe, grib2, asked), got in names.items() if not (exe == "new" and grib2))


def test_a_missing_exporter_stops_before_any_work(monkeypatch, tmp_path):
    def missing():
        raise RuntimeError("rw_grib2export is not installed")
    monkeypatch.setattr(grib2_live, "find_exporter", missing)
    parser = argparse.ArgumentParser()
    export_door.add_export_arguments(parser)
    with pytest.raises(MpasPortError, match="rw_grib2export is not installed"):
        export_door.run_export(parser.parse_args([str(tmp_path / "no-such-run"), "--grib2"]))


def test_the_forecast_exports_into_its_own_folder(tmp_path):
    calls = []

    class Child:
        pid = 7

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return Child()

    assert grib2_door.after_forecast(tmp_path, detached=True, run=run) == 0
    argv, kwargs = calls[0]
    assert argv[:3] == [sys.executable, "-m", "woof.hex.cli"] and argv[3:5] == ["export", str(tmp_path)]
    assert "--grib2" in argv and kwargs["start_new_session"] and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert (tmp_path / "export.log").is_file()


def test_the_option_is_on_the_three_commands():
    from woof.hex import forecast_door, global_door
    commands = argparse.ArgumentParser().add_subparsers()
    export_door.add_export_parser(commands)
    global_door.add_global_parser(commands)
    forecast_door.add_forecast_parser(commands)
    for name in ("export", "global", "forecast"):
        assert "--grib2" in commands.choices[name].format_help(), name
