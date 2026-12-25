"""woof.hex.column_store: the any-point column store of a hex run, every output hour.

Breakage it prevents: a hex run whose soundings have no store for its last hour (a run ending off the hour), a
surface export that wrote no store though its frames carry the column, a store failure that fails the door, and a
reader that cannot tell which grid a view's store holds.
"""
from __future__ import annotations

from pathlib import Path

from woof.hex import column_store


def test_whole_hours_and_the_last_frame():
    frames = [Path(f"/x/wrfout_d01_2024-04-26_{h:02d}_{m:02d}_00") for h in (12, 13) for m in (0, 30)]
    picked = [f.name for f in column_store.chosen(frames)]
    assert picked == ["wrfout_d01_2024-04-26_12_00_00", "wrfout_d01_2024-04-26_13_00_00",
                      "wrfout_d01_2024-04-26_13_30_00"]


def test_switched_off_writes_nothing(monkeypatch):
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    assert column_store.write([Path("/x/wrfout_d01_2024-04-26_12_00_00")], Path("/o"),
                              say=lambda *a, **k: None)["skipped"] == "WOOF_COLUMNS=off"


def test_a_surface_export_writes_its_store(monkeypatch, tmp_path):
    """The surface set carries every field a sounding reads (T, P, PB, QVAPOR, PH, PHB, U, V, W). The refusal that
    said it "carries no 3-D fields for soundings" was untrue on every woof this package runs on, and kept the
    surface export (the WOOF site's, every ensemble member's) from writing the store its frames make."""
    import woof.soundings as soundings

    def fake(frame, out):
        path = Path(out) / "d01" / "20240426T120000Z.wcol"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RWSTORE2")
        return [{"path": str(path), "bytes": 8}]
    monkeypatch.setattr(soundings, "write_columns", fake)
    receipt = column_store.write([tmp_path / "wrfout_d01_2024-04-26_12_00_00"], tmp_path / "columns",
                                 field_set="surface", say=lambda *a, **k: None)
    assert (receipt["files"], receipt["field_set"]) == (1, "surface")


def test_the_columns_index_lists_every_views_store_finest_first(tmp_path):
    """Every view's store sits under its own view folder but names its grid d01 (the frame file's own name), so a
    reader that filed stores by that name took a 96 -> 3 km zoom globe's ~25 km globe for its 3 km core (WOOF
    production, 2026-10-28). The index names each view's store, its spacing and its window, finest first."""
    import json

    from woof.hex.products_door import write_columns_index

    case = tmp_path / "case"
    globe = {"kind": "latlon", "spacing_degrees": 0.2293, "west": -180.0, "south": -90.0, "east": 180.0, "north": 90.0}
    core = {"kind": "lambert", "dx_metres": 3021.0, "centre_lat": 35.5, "centre_lon": -97.5, "nx": 300, "ny": 260}
    for view in ("global", "refined-core"):
        for hour in (18, 19):
            path = case / view / "columns" / "d01" / f"20250519T{hour}0000Z.wcol"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"RWSTORE2" + view.encode())
    # The core was drawn live: its window is in the render manifest beside its maps, not in this pass's record.
    (case / "refined-core" / "render-manifest.json").write_text(json.dumps({"convert": {"window_spec": core}}))
    views = [{"view": "global", "window": "global", "window_spec": globe}, {"view": "refined-core", "window": "mesh"},
             {"view": "points"}, {"view": "event", "window": "region:35.5,-97.5,1000,1000"}]
    doc = json.loads(write_columns_index(case, views).read_text())
    assert [(v["view"], v["rank"], v["spacing_km"]) for v in doc["views"]] == [("refined-core", 0, 3.021),
                                                                               ("global", 1, 25.497)]
    assert doc["views"][0]["folder"] == "refined-core/columns/d01"
    assert doc["views"][0]["valid_times"] == ["2025-05-19T18:00:00Z", "2025-05-19T19:00:00Z"]
    assert doc["views"][0]["centre"]["lat"] == 35.5 and doc["views"][0]["bounds"] is None
    assert doc["views"][1]["bounds"] == [-180.0, -90.0, 180.0, 90.0]
    assert write_columns_index(tmp_path / "nothing", views) is None


def test_a_frame_the_live_loop_stored_is_kept_not_written_again(monkeypatch, tmp_path):
    """The zoom globe's products pass converts every frame again for its whole-run maps; the frames whose store the live
    loop wrote keep it (RESULT.md defect 3: 162 s after a 3 h 3 km zoom globe, 15-20 min after a 24 h one)."""
    import woof.soundings as soundings

    calls = []

    def fake(frame, out):
        m = column_store._FRAME.match(Path(frame).name)
        path = Path(out) / m[1] / f"{m[2]}{m[3]}{m[4]}T{m[5]}{m[6]}{m[7]}Z.wcol"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RWSTORE2")
        calls.append(Path(frame).name)
        return [{"path": str(path), "bytes": 8}]
    monkeypatch.setattr(soundings, "write_columns", fake)
    frames = [tmp_path / f"wrfout_d01_2025-05-19_{h:02d}_00_00" for h in (18, 19, 20, 21)]
    out = tmp_path / "columns"
    # The live loop: one frame at a time as each lands.
    for frame in frames[:3]:
        assert column_store.write([frame], out, say=lambda *a, **k: None)["files"] == 1
    # The products pass: every frame; only the one the live loop did not reach is written.
    calls.clear()
    receipt = column_store.write(frames, out, say=lambda *a, **k: None)
    assert calls == ["wrfout_d01_2025-05-19_21_00_00"]
    assert (receipt["files"], receipt["kept"]) == (1, 3)
    # Everything stored already: nothing written, and the writer is not even loaded.
    calls.clear()
    assert column_store.write(frames, out, say=lambda *a, **k: None)["kept"] == 4 and calls == []
    # An empty file (never left by rw-store, which renames whole files in) is written again.
    (out / "d01" / "20250519T180000Z.wcol").write_bytes(b"")
    column_store.write(frames, out, say=lambda *a, **k: None)
    assert calls == ["wrfout_d01_2025-05-19_18_00_00"]


def test_an_hour_that_fails_once_is_written_again(monkeypatch):
    """THE BREAKAGE (a live cycle, 2026-11-23: 17 of 164 whole-globe writes aborted "has overflowed its stack", and
    every one worked when run again): an hour that failed once was given up on."""
    import woof.soundings as soundings

    calls = []

    def flaky(frame, out):
        calls.append(Path(frame).name)
        if len(calls) == 1:
            raise RuntimeError("column store not written: soundings: thread '<unknown>' has overflowed its stack")
        return [{"path": "x.wcol", "bytes": 7}]
    monkeypatch.setattr(soundings, "write_columns", flaky)
    said = []
    receipt = column_store.write([Path("/x/wrfout_d01_2024-04-26_12_00_00")], Path("/o"),
                                 say=lambda line, **k: said.append(line))
    assert calls == ["wrfout_d01_2024-04-26_12_00_00"] * 2
    assert receipt["files"] == 1 and receipt["failed"] == [] and receipt["missing"] is None
    assert [r["hour"] for r in receipt["retried"]] == ["2024-04-26 12:00Z"]
    assert any(line.startswith("COLUMNS retry 2024-04-26 12:00Z: RuntimeError") for line in said)


def test_an_hour_that_fails_twice_is_named_in_one_line(monkeypatch):
    import woof.soundings as soundings

    def boom(frame, out):
        raise RuntimeError("column store not written: no PH")
    monkeypatch.setattr(soundings, "write_columns", boom)
    said = []
    receipt = column_store.write([Path("/x/wrfout_d01_2024-04-26_12_00_00"), Path("/x/wrfout_d01_2024-04-26_13_00_00")],
                                 Path("/o"), say=lambda line, **k: said.append(line))
    assert receipt["files"] == 0 and len(receipt["failed"]) == 2
    assert receipt["missing"] == ("soundings missing for 2 hour(s): 2024-04-26 12:00Z: RuntimeError: column store not "
                                  "written: no PH; 2024-04-26 13:00Z: RuntimeError: column store not written: no PH")
    assert f"COLUMNS {receipt['missing']}" in said
    assert column_store.missing_line({"files": 0, "skipped": "WOOF_COLUMNS=off"}) is None


def _export(tmp_path, monkeypatch, writer, columns_off=False):
    """The export door over two hours, the converter a stand-in and the column writer ``writer``."""
    import argparse
    import json

    import woof.soundings as soundings

    from woof.hex import export_door, render_door

    def convert(convert_exe, *, histories, scratch, window, **_kwargs):
        frames = Path(scratch) / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        rows = []
        for history in histories:
            valid = export_door.history_valid_time(Path(history))
            out = frames / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
            out.write_bytes(b"frame")
            rows.append({"output": str(out), "output_sha256": "x" * 64, "valid_time": f"{valid:%Y-%m-%dT%H:%M:%S}"})
        return {"frames": rows}, ["fake"]

    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda value: Path("fake"))
    monkeypatch.setattr(soundings, "write_columns", writer)
    monkeypatch.setattr(soundings, "write_series", lambda out, threads=None: [], raising=False)
    if columns_off:
        monkeypatch.setenv("WOOF_COLUMNS", "off")
    else:
        monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    run = tmp_path / "run"
    forecast = run / "forecast"
    forecast.mkdir(parents=True)
    for h in (0, 1):
        (forecast / f"history.2026-11-24_{h:02d}.00.00.nc").write_bytes(b"h")
    (run / "grid.nc").write_bytes(b"g")
    (run / "init.nc").write_bytes(b"i")
    args = argparse.Namespace(
        forecast_dir=str(forecast), history=None, mesh=str(run / "grid.nc"), init=str(run / "init.nc"),
        simulation_start="2026-11-24_00:00:00", out=str(tmp_path / "export"), scratch=None,
        window="region-latlon:35.5,-97.5,1300,1300", view="nest", field_set="full", remap="product",
        nc_format="cdf5", model_label="hex", jobs=1, keep_scratch=False, overwrite=False, convert_exe=None,
        follow=False, follow_frames=None, follow_timeout_minutes=1.0, follow_poll_seconds=0.01, follow_from=None,
        follow_every_minutes=None)
    rc = export_door.run_export(args)
    receipt = json.loads((tmp_path / "export" / export_door.RECEIPT_NAME).read_text(encoding="utf-8"))
    return rc, receipt


def test_the_export_door_retries_an_hour_and_succeeds(tmp_path, monkeypatch, capsys):
    calls = []

    def flaky(frame, out):
        calls.append(Path(frame).name)
        if calls.count(Path(frame).name) == 1 and "01_00_00" in Path(frame).name:
            raise RuntimeError("column store not written: soundings: stack overflow")
        return [{"path": str(Path(out) / "d01" / Path(frame).name), "bytes": 3}]

    rc, receipt = _export(tmp_path, monkeypatch, flaky)
    assert rc == 0
    assert receipt["columns"]["files"] == 2 and receipt["columns"]["missing"] is None
    assert [r["hour"] for r in receipt["columns"]["retried"]] == ["2026-11-24 01:00Z"]
    assert "soundings missing" not in capsys.readouterr().out


def test_the_export_door_fails_and_names_an_hour_that_fails_twice(tmp_path, monkeypatch, capsys):
    def broken_at_one(frame, out):
        if "01_00_00" in Path(frame).name:
            raise RuntimeError("column store not written: soundings: stack overflow")
        return [{"path": str(Path(out) / "d01" / Path(frame).name), "bytes": 3}]

    rc, receipt = _export(tmp_path, monkeypatch, broken_at_one)
    line = ("soundings missing for 1 hour(s): 2026-11-24 01:00Z: RuntimeError: column store not written: soundings: "
            "stack overflow")
    assert rc == 1
    assert receipt["columns"]["missing"] == line and receipt["columns"]["files"] == 1
    assert f"EXPORT {line}" in capsys.readouterr().out.splitlines()


def test_soundings_switched_off_by_name_never_fail_the_export(tmp_path, monkeypatch):
    def never(frame, out):
        raise AssertionError("WOOF_COLUMNS=off writes no store")

    rc, receipt = _export(tmp_path, monkeypatch, never, columns_off=True)
    assert rc == 0 and receipt["columns"]["skipped"] == "WOOF_COLUMNS=off"


def test_a_finished_view_folds_its_store_into_the_point_series(monkeypatch, tmp_path):
    """A view's store, once its frames are all written, gets each grid's point-forecast series (the engine's
    write_series, every core); the columns index names it; a series that fails is said and the door goes on."""
    import json

    import woof.soundings as soundings
    from woof.hex import products_door

    folder = tmp_path / "global" / "columns"
    (folder / "d01").mkdir(parents=True)
    (folder / "d01" / "20240426T120000Z.wcol").write_bytes(b"RWSTORE2")
    calls = []

    def fake(store, threads=None, **_):
        calls.append(Path(store))
        (Path(store) / "d01" / "series.wser").write_bytes(b"RWSERIE1")
        return [{"domain": "d01", "path": str(Path(store) / "d01" / "series.wser"), "bytes": 8, "ms": 1.0,
                 "members": 1, "times": 1, "fields": 30}]
    # The series API is optional on supported older engine installs.
    monkeypatch.setattr(soundings, "write_series", fake, raising=False)
    path = products_door.write_columns_index(tmp_path, [{"view": "global", "window": "global"}])
    row = json.loads(path.read_text())["views"][0]
    assert calls == [folder]
    assert row["series"] == ["global/columns/d01/series.wser"]
    assert row["series_receipt"]["files"] == 1

    def broken(store, threads=None, **_):
        raise RuntimeError("disk full")
    monkeypatch.setattr(soundings, "write_series", broken)
    receipt = column_store.write_series(folder, say=lambda *a, **k: None)
    assert receipt["files"] == 0 and "disk full" in receipt["error"]


def test_a_finished_store_keeps_hourly_files_without_an_engine_series_writer(
        monkeypatch, tmp_path):
    import woof.soundings as soundings

    monkeypatch.delattr(soundings, "write_series", raising=False)
    hourly = tmp_path / "d01" / "20240426T120000Z.wcol"
    hourly.parent.mkdir()
    hourly.write_bytes(b"RWSTORE2")
    receipt = column_store.write_series(tmp_path, say=lambda *a, **k: None)
    assert receipt["files"] == 0 and "no series writer" in receipt["skipped"]
    assert hourly.read_bytes() == b"RWSTORE2"


def _frame(path: Path, names) -> Path:
    from netCDF4 import Dataset
    with Dataset(str(path), "w") as dataset:
        dataset.createDimension("x", 1)
        for name in names:
            dataset.createVariable(name, "f4", ("x",))
    return path


def test_a_frame_without_the_ground_fields_is_left_out_not_failed(monkeypatch, tmp_path):
    """THE BREAKAGE (woof hex 0.7.13, the `none` suite, a 1 h 3 km region and a 1 h 120 km globe, 21 Dec 2026): the
    frames had no T2, Q2, U10 or V10, every hour's write failed twice ("variable not found in WRF file: T2"), and the
    products ended with exit 1, every map drawn. Such an hour is left out and said once; an hour with them is written."""
    import woof.soundings as soundings

    calls = []

    def engine(frame, out):
        calls.append(Path(frame).name)
        if "14_00_00" not in Path(frame).name:
            raise RuntimeError("column store not written: variable not found in WRF file: T2")
        return [{"path": "x.wcol", "bytes": 7}]
    monkeypatch.setattr(soundings, "write_columns", engine)
    monkeypatch.delenv("WOOF_COLUMNS", raising=False)
    bare = (*column_store.COLUMN_FIELDS, "PSFC")
    frames = [_frame(tmp_path / f"wrfout_d01_2026-12-19_{h}_00_00", bare) for h in (12, 13)]
    frames.append(_frame(tmp_path / "wrfout_d01_2026-12-19_14_00_00", bare + ("T2", "Q2", "U10", "V10")))
    said = []
    receipt = column_store.write(frames, tmp_path / "out", say=lambda line, **k: said.append(line))
    assert calls == ["wrfout_d01_2026-12-19_14_00_00"]
    assert receipt["files"] == 1 and receipt["failed"] == [] and receipt["missing"] is None
    assert [(row["hour"], row["absent"]) for row in receipt["left_out"]] == [
        ("2026-12-19 12:00Z", ["T2", "Q2", "U10", "V10"]), ("2026-12-19 13:00Z", ["T2", "Q2", "U10", "V10"])]
    assert ("COLUMNS left out 2 hour(s): the frames carry no T2, Q2, U10, V10, which a sounding starts from (a run "
            "without a surface layer writes no 2 m or 10 m fields); the maps are drawn") in said
    calls.clear()
    receipt = column_store.write(frames[:2], tmp_path / "out2", say=lambda *a, **k: None)
    assert calls == [] and receipt["files"] == 0 and column_store.missing_line(receipt) is None
    assert receipt["skipped"].startswith("the frames carry no T2, Q2, U10, V10")
