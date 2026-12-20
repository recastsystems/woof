# SPDX-License-Identifier: Apache-2.0
"""Two windows exported into one ``--out`` keep a receipt and a column store each, named for the window.

THE BREAKAGE THIS PREVENTS (the public packages end to end, woof hex 0.7.11, 18 Dec 2026): a 60 km gfs_v17 globe was
exported onto two WOOF-ArWen parent windows into one folder, ``--view west`` then ``--view east``. The second export's
``export-receipt.json`` replaced the first's, and its column store "kept" the west window's files, because a store file
is named by domain and valid time only: the one receipt left named the east window and the west window's soundings.
Two windows given no ``--view`` (both ``region``) fared worse: the second replaced the first's frames, because frames
listed in ``export-ready.jsonl`` were replaceable whichever window had listed them.

The converter and the column writer are stand-ins that write each window's own bytes, so the test reads which window
every frame and every store file came from. Host only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from woof.hex import column_store, export_door, render_door

WEST = "region-latlon:46.5,-121.25,2900,2600"
EAST = "region-latlon:43.3,-83.25,2900,2500"


@pytest.fixture()
def door(tmp_path, monkeypatch):
    """A forecast of two hourly frames, a converter that writes ``<window>|<valid>`` into each frame, and a column
    writer that copies a frame's bytes into its store file (rw-store's name: ``<domain>/<YYYYMMDDTHHMMSSZ>.wcol``)."""

    soundings = pytest.importorskip("woof.soundings")

    def convert(convert_exe, *, histories, scratch, window, **_kwargs):
        frames = Path(scratch) / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        rows = []
        for history in histories:
            valid = export_door.history_valid_time(Path(history))
            out = frames / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
            out.write_bytes(f"{window}|{valid:%H}".encode())
            rows.append({"output": str(out), "output_sha256": "x" * 64, "valid_time": f"{valid:%Y-%m-%dT%H:%M:%S}"})
        return {"frames": rows}, ["stand-in"]

    def write_columns(frame, out):
        stamp = Path(frame).name.split("_", 2)[2].replace("-", "").replace("_", "")
        target = Path(out) / "d01" / f"{stamp[:8]}T{stamp[8:]}Z.wcol"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(frame).read_bytes())
        return [{"path": str(target), "bytes": target.stat().st_size}]

    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda value: Path("stand-in"))
    monkeypatch.setattr(soundings, "write_columns", write_columns)
    monkeypatch.setattr(soundings, "write_series", lambda out, threads=None: [], raising=False)
    monkeypatch.setattr(column_store, "engine_writer", lambda: None)
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    forecast = tmp_path / "run" / "forecast"
    forecast.mkdir(parents=True)
    for hour in (0, 1):
        (forecast / f"history.2026-12-18_{hour:02d}.00.00.nc").write_bytes(b"h")
    (tmp_path / "run" / "grid.nc").write_bytes(b"g")
    (tmp_path / "run" / "init.nc").write_bytes(b"i")
    out = tmp_path / "export"

    def run(window, view=None, overwrite=False):
        args = argparse.Namespace(
            forecast_dir=str(forecast), history=None, mesh=str(tmp_path / "run" / "grid.nc"),
            init=str(tmp_path / "run" / "init.nc"), simulation_start="2026-12-18_00:00:00", out=str(out),
            scratch=None, window=window, view=view, field_set="full", remap="product", nc_format="cdf5",
            model_label="hex", jobs=1, keep_scratch=False, overwrite=overwrite, convert_exe=None, follow=False,
            follow_frames=None, follow_timeout_minutes=1.0, follow_poll_seconds=0.01, follow_from=None,
            follow_every_minutes=None)
        return export_door.run_export(args)

    return run, out


def _receipt(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _store(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((folder / "d01").glob("*.wcol"))}


def _frames(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*/wrfout_d01_*"))}


def test_two_views_keep_a_receipt_and_a_store_each(door):
    run, out = door
    assert run(WEST, "west") == 0
    first = (out / "export-receipt.json").read_bytes()
    assert run(EAST, "east") == 0

    # The first window keeps a single export's names, unchanged; the second's are named for its view.
    assert (out / "export-receipt.json").read_bytes() == first
    west, east = _receipt(out / "export-receipt.json"), _receipt(out / "export-receipt.east.json")
    assert (west["window"], west["view"]) == (WEST, "west")
    assert (east["window"], east["view"]) == (EAST, "east")
    assert sorted(p.name for p in out.glob("export-receipt*.json")) == ["export-receipt.east.json",
                                                                         "export-receipt.json"]
    assert west["columns"]["out"] == str(out / "columns") and east["columns"]["out"] == str(out / "columns.east")
    assert east["columns"]["files"] == 2 and east["columns"]["kept"] == 0
    assert all(Path(row["frame"]).parent.parent.name == "east" for row in east["frames"])

    # Each store holds its own window's columns, hour by hour.
    for folder, window in ((out / "columns", WEST), (out / "columns.east", EAST)):
        assert _store(folder) == {"20261218T000000Z.wcol": f"{window}|00".encode(),
                                  "20261218T010000Z.wcol": f"{window}|01".encode()}, folder


def test_an_export_run_again_keeps_its_own_names(door):
    run, out = door
    assert run(WEST, "west") == 0 and run(EAST, "east") == 0
    assert run(EAST, "east") == 0 and run(WEST, "west") == 0
    assert _receipt(out / "export-receipt.json")["view"] == "west"
    assert _receipt(out / "export-receipt.east.json")["view"] == "east"
    assert sorted(p.name for p in out.glob("columns*")) == ["columns", "columns.east"]
    assert set(_store(out / "columns.east").values()) == {f"{EAST}|00".encode(), f"{EAST}|01".encode()}


def test_one_export_keeps_the_names_it_always_had(door):
    run, out = door
    assert run(WEST) == 0
    assert sorted(p.name for p in out.iterdir()) == ["columns", export_door.READY_NAME, "export-receipt.json",
                                                     "region"]
    assert _receipt(out / "export-receipt.json")["view"] == "region"


def test_two_windows_on_one_default_view_keep_their_frames(door):
    run, out = door
    assert run(WEST) == 0 and run(EAST) == 0
    assert set(_frames(out / "region").values()) == {f"{WEST}|00".encode(), f"{WEST}|01".encode()}
    assert set(_frames(out / "region-w2").values()) == {f"{EAST}|00".encode(), f"{EAST}|01".encode()}
    assert _receipt(out / "export-receipt.json")["window"] == WEST
    second = _receipt(out / "export-receipt.region-w2.json")
    assert second["window"] == EAST and second["view"] == "region-w2"
    assert set(_store(out / "columns.region-w2").values()) == {f"{EAST}|00".encode(), f"{EAST}|01".encode()}
    # Run again, each window finds its own folder.
    assert run(EAST) == 0 and run(WEST) == 0
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["columns", "columns.region-w2", "region",
                                                                    "region-w2"]


def test_a_view_named_for_another_windows_folder_is_refused_unless_overwrite(door):
    run, out = door
    assert run(WEST, "west") == 0
    with pytest.raises(export_door.ExportDoorError, match="pass --overwrite to replace it"):
        run(EAST, "west")
    assert set(_frames(out / "west").values()) == {f"{WEST}|00".encode(), f"{WEST}|01".encode()}

    # With --overwrite the folder, its receipt and its store are the new window's: no store file of the old one kept.
    assert run(EAST, "west", overwrite=True) == 0
    assert set(_frames(out / "west").values()) == {f"{EAST}|00".encode(), f"{EAST}|01".encode()}
    receipt = _receipt(out / "export-receipt.json")
    assert receipt["window"] == EAST and receipt["columns"]["kept"] == 0
    assert set(_store(out / "columns").values()) == {f"{EAST}|00".encode(), f"{EAST}|01".encode()}


def test_a_follower_of_a_second_view_writes_its_own_receipt(tmp_path, monkeypatch, door):
    run, out = door
    assert run(WEST, "west") == 0
    forecast = tmp_path / "run" / "forecast"
    with (forecast / "history-ready.jsonl").open("w", encoding="utf-8") as stream:
        for hour in (0, 1):
            stream.write(json.dumps({"step": hour, "path": str(forecast / f"history.2026-12-18_{hour:02d}.00.00.nc")})
                         + "\n")
    args = argparse.Namespace(
        forecast_dir=str(forecast), mesh=str(tmp_path / "run" / "grid.nc"), init=str(tmp_path / "run" / "init.nc"),
        simulation_start="2026-12-18_00:00:00", follow=True, follow_frames=2, follow_timeout_minutes=1.0,
        follow_poll_seconds=0.01, out=str(out), scratch=None, window=EAST, remap="product", view="east",
        field_set="full", nc_format="cdf5", model_label="hex", keep_scratch=False, overwrite=False, convert_exe=None)
    assert export_door.run_export(args) == 0
    assert _receipt(out / "export-receipt.json")["window"] == WEST
    follower = _receipt(out / "export-receipt.east.json")
    assert follower["mode"] == "follow" and follower["window"] == EAST
