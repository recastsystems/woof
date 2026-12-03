"""The globe store door (woof.hex.globe_store, ``woof hex globe-store``): the engine kit's command lines on a finished
hex run of either history route, and the refusals by name.

THE BREAKAGES THESE PIN: a store written with no vertical grid on the WOOF-ArWen route (its frames carry no zgrid, so every
level would sit at the wrong height), a limited-area run stored as a globe (the page would caption and clip it as
global), an hour listed whole that was never read back, and a run with no frames or no writer met by a traceback
instead of a line that names what is missing. The writer's own tests hold the store's bytes (rw-mpas-store,
rw-store-mesh); the store against the kit's own build on real 60 km runs is in the lane record."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from woof.hex import cli, engines, globe_store


def _frame(folder: Path, stamp: str, *, prefix: str = "cuda-history", mark: bool = True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}.{stamp}.nc"
    path.write_bytes(b"x" * 8)
    if mark:
        (folder / (path.name + ".durable.json")).write_text(json.dumps({"bytes": 8}))
    return path


def _stubs(tmp: Path, *, spacing: bool = True, extra_missing: list | None = None,
           old_check: bool = False) -> tuple[Path, Path, Path]:
    """rw_mpas_store and rw_store_mesh stand-ins: what the real ones write and print, with every call logged.
    ``old_check``: the check of engine 0bc754148c, which counted hour 0's left-out rows as not in the store."""

    calls = tmp / "calls.jsonl"
    extra_missing = list(extra_missing or [])
    store = tmp / "bin" / "rw_mpas_store"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(f"""#!/usr/bin/env python3
import json, pathlib, re, sys
from datetime import datetime
a = sys.argv[1:]
open({str(calls)!r}, "a").write(json.dumps(a) + "\\n")
out = pathlib.Path(a[a.index("--run-dir") + 1])
manifest = out / "run.json"
if a[0] == "mesh":
    (out / "mesh-0a0b0c0d.rwm").write_bytes(b"RWSTORE3 mesh")
    doc = {{"run": a[a.index("--run") + 1], "fields": [{{"id": "temperature"}}, {{"id": "mslp"}}, {{"id": "cape"}}],
           "hours": {{}}}}
    if {spacing!r}:
        doc["spacing_km"] = [58.2, 61.4]
    manifest.write_text(json.dumps(doc))
    print("STORE_MESH\\tfile=mesh-0a0b0c0d.rwm\\tbytes=13\\tcells=10\\tinterfaces=4\\trows=3\\twall_s=0.1")
elif a[0] == "spacing":
    doc = json.loads(manifest.read_text()); doc["spacing_km"] = [58.2, 61.4]; manifest.write_text(json.dumps(doc))
    print("STORE_SPACING\\tfinest_km=58.2\\tcoarsest_km=61.4")
elif a[0] == "hour":
    stamp = lambda s: datetime.strptime(re.search(r"(\\d{{4}}-\\d\\d-\\d\\d_\\d\\d.\\d\\d.\\d\\d)", s).group(1).replace(":", "."),
                                        "%Y-%m-%d_%H.%M.%S")
    hour = int((stamp(a[a.index("--history") + 1]) - stamp(a[a.index("--start") + 1])).total_seconds() // 3600)
    (out / "hours").mkdir(exist_ok=True)
    name = f"hours/{{hour:03d}}-1234abcd.rwm"
    (out / name).write_bytes(b"RWSTORE3 hour")
    doc = json.loads(manifest.read_text()); doc["hours"][str(hour)] = {{"file": name}}; manifest.write_text(json.dumps(doc))
    report = json.dumps({{"absent": ["olr"] if hour == 0 else [], "overlays": 16}})
    print(f"STORE_HOUR\\thour={{hour}}\\tfile={{name}}\\tbytes=13\\twall_s=42.5\\trss_gb=3.25\\tthreads=8\\t{{report}}")
elif a[0] == "check":
    # The engine's check asks the writer's own rule: the rows hour 0 leaves out are named, not counted missing (the
    # old check, 0bc754148c, counted them and exited 1).
    hour = int(a[a.index("--hour") + 1])
    by_rule = ["olr"] if hour == 0 else []
    left = (by_rule if {old_check!r} else []) + {extra_missing!r}
    named = "" if {old_check!r} else f"\\tleft_out_by_the_hour={{json.dumps(by_rule)}}"
    print(f"STORE_CHECK_DONE\\thour={{hour}}\\tfields=3\\tvalues=30\\tmisses=0\\tframe_fields_not_in_store={{json.dumps(left)}}{{named}}")
    sys.exit(1 if left else 0)
""")
    mesh = tmp / "bin" / "rw_store_mesh"
    mesh.write_text(f"""#!/usr/bin/env python3
import json, sys
open({str(calls)!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
print(json.dumps({{"ok": True, "file": sys.argv[2]}}))
""")
    for p in (store, mesh):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return store, mesh, calls


def _calls(path: Path) -> list[list[str]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _arwen_run(tmp: Path, *, zgrid: bool = True) -> Path:
    run = tmp / "run"
    fc = run / "forecast"
    for h in (12, 13, 14):
        _frame(fc, f"2026-11-25_{h:02d}.00.00")
    (run / "mesh").mkdir(parents=True)
    (run / "mesh" / "x1.163842.native.static.nc").write_bytes(b"static")
    if zgrid:
        (fc / "meta").mkdir()
        (fc / "meta" / "zgrid.nc").write_bytes(b"zgrid")
    (fc / "forecast-start.json").write_text(json.dumps({"start_time": "2026-11-25_12:00:00", "forecast_hours": 2.0}))
    return run


def test_the_door_is_its_own_command_and_the_old_store_door_is_unchanged():
    parser = cli.build_parser("globe-store")
    args = parser.parse_args(["globe-store", "RUN", "--out", "S"])
    assert (args.run, args.out, args.hours, args.limited_area, args.check) == ("RUN", "S", "all", "auto", False)
    with pytest.raises(SystemExit):
        parser.parse_args(["globe-store", "RUN"])  # --out is required
    old = cli.build_parser("store").parse_args(["store", "RUN_DIR"])
    assert old.forecast_dir == "RUN_DIR" and not hasattr(old, "limited_area")


def test_an_arwen_run_is_stored_with_the_kits_command_lines(tmp_path, capsys):
    store, mesh, calls = _stubs(tmp_path)
    run = _arwen_run(tmp_path)
    out = tmp_path / "store"
    s = globe_store.write_store(run, out, store_exe=str(store), mesh_exe=str(mesh), limited_area="none")
    assert s["route"] == "arwen" and s["hours_whole"] == [0, 1, 2] and not s["failed"] and s["rows"] == 3
    made = _calls(calls)
    first = made[0]
    assert first[0] == "mesh"
    opt = lambda c, k: c[c.index(k) + 1]
    assert opt(first, "--run") == "2026112512" and opt(first, "--name") == "Run 2026112512"
    assert opt(first, "--frame").endswith("cuda-history.2026-11-25_12.00.00.nc")
    assert opt(first, "--start") == "2026-11-25_12:00:00" and opt(first, "--hours") == "2"
    assert opt(first, "--zgrid") == str(run / "forecast/meta/zgrid.nc")
    assert opt(first, "--static") == str(run / "mesh/x1.163842.native.static.nc")
    assert "--limited-area" not in first
    hours = [c for c in made if c[0] == "hour"]
    assert len(hours) == 3 and all("--no-mark-ok" not in c and opt(c, "--static") == opt(first, "--static")
                                   for c in hours)
    checks = [c for c in made if c[0] == "validate"]
    assert len(checks) == 3 and all(c[2:] == ["--deep", "--cross"] for c in checks)
    assert sorted(p.name for p in (out / "validate").iterdir()) == ["000.json", "001.json", "002.json"]
    assert s["per_hour"][1]["wall_s"] == 42.5 and s["per_hour"][1]["rss_gb"] == 3.25
    line = globe_store.summary_line(s)
    assert line.startswith(f"GLOBE-STORE {out}/run.json: 3 hours whole (arwen route), 3 rows an hour")
    # Again: the hours run.json lists are kept, nothing is rewritten.
    calls.write_text("")
    again = globe_store.write_store(run, out, store_exe=str(store), mesh_exe=str(mesh), limited_area="none")
    assert again["hours_kept"] == [0, 1, 2] and _calls(calls) == []


def test_an_arwen_run_without_its_vertical_grid_is_refused_unless_an_init_is_given(tmp_path):
    store, mesh, calls = _stubs(tmp_path)
    run = _arwen_run(tmp_path, zgrid=False)
    with pytest.raises(globe_store.GlobeStoreError, match=r"WOOF-ArWen-route run .* no meta/zgrid.nc: pass --init"):
        globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none")
    assert not calls.exists()
    init = tmp_path / "init.nc"
    init.write_bytes(b"init")
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                init=str(init), hours="0-1")
    assert s["hours_whole"] == [0, 1]
    mesh_call = _calls(calls)[0]
    assert mesh_call[mesh_call.index("--zgrid") + 1] == str(init)


def test_an_mpas_route_run_takes_the_init_its_receipt_names(tmp_path):
    store, mesh, calls = _stubs(tmp_path)
    fc = tmp_path / "run" / "forecast"
    for h in (18, 19):
        _frame(fc, f"2026-11-26_{h:02d}.00.00", prefix="history")
    init, static = tmp_path / "init.nc", tmp_path / "x1.native.static.nc"
    init.write_bytes(b"init")
    static.write_bytes(b"static")
    (fc / "forecast-start.json").write_text(json.dumps({"start_time": "2026-11-26_18:00:00", "init": str(init),
                                                        "static": str(static), "forecast_hours": 6.0}))
    s = globe_store.write_store(tmp_path / "run", tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh),
                                limited_area="none")
    assert s["route"] == "mpas" and s["hours_whole"] == [0, 1]
    first = _calls(calls)[0]
    assert first[first.index("--zgrid") + 1] == str(init) and first[first.index("--static") + 1] == str(static)
    assert first[first.index("--hours") + 1] == "6"
    init.unlink()
    with pytest.raises(globe_store.GlobeStoreError, match="no vertical grid .* pass --init"):
        globe_store.write_store(tmp_path / "run", tmp_path / "s2", store_exe=str(store), mesh_exe=str(mesh))


def test_a_run_with_no_frames_or_no_marks_is_refused_by_name(tmp_path):
    store, mesh, _calls_file = _stubs(tmp_path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(globe_store.GlobeStoreError, match="no history frames under"):
        globe_store.write_store(tmp_path / "empty", tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh))
    run = tmp_path / "unmarked"
    _frame(run, "2026-11-25_12.00.00", mark=False)
    (run / "meta").mkdir()
    (run / "meta" / "zgrid.nc").write_bytes(b"z")
    (run / "x.grid.nc").write_bytes(b"g")
    with pytest.raises(globe_store.GlobeStoreError, match="--no-durable-marks"):
        globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh))
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), require_mark=False,
                                mesh=str(run / "x.grid.nc"), limited_area="none")
    assert s["hours_whole"] == [0]
    hour = [c for c in _calls(_calls_file) if c[0] == "hour"][0]
    assert "--no-mark-ok" in hour and hour[hour.index("--static") + 1] == str(run / "x.grid.nc")


def test_a_missing_writer_is_refused_by_name(tmp_path, monkeypatch):
    for spec in (engines.STORE_WRITER, engines.STORE_MESH):
        for name in (*spec.env_names, spec.gpuwm_env):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec: tmp_path / "none" / spec.name)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: ())
    monkeypatch.setattr(engines, "_fetch_on_demand", lambda spec: False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    with pytest.raises(globe_store.GlobeStoreError, match=r"rw_mpas_store not found.*--store-exe"):
        globe_store.write_store(_arwen_run(tmp_path), tmp_path / "s")


def test_a_limited_area_run_gets_its_box_and_a_store_without_spacing_gets_it(tmp_path, monkeypatch):
    store, mesh, calls = _stubs(tmp_path, spacing=False)
    run = _arwen_run(tmp_path)
    monkeypatch.setattr(globe_store, "limited_area_box", lambda static: "20.85,-134.47,54.30,-60.51")
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), hours="0",
                                check=True, name="United States 3 km")
    made = _calls(calls)
    assert made[0][made[0].index("--limited-area") + 1] == "20.85,-134.47,54.30,-60.51"
    assert made[0][made[0].index("--name") + 1] == "United States 3 km"
    assert made[1][0] == "spacing" and s["spacing_km"] == [58.2, 61.4]
    assert [c[0] for c in made[2:]] == ["hour", "validate", "check"] and s["per_hour"][0]["check"]["misses"] == "0"
    with pytest.raises(globe_store.GlobeStoreError, match="S,W,N,E"):
        globe_store.write_store(run, tmp_path / "s3", store_exe=str(store), mesh_exe=str(mesh), limited_area="1,2,3")


def test_a_failed_check_fails_its_hour_at_hour_0_too(tmp_path):
    """The engine's check now asks the writer's own rule for the rows an hour leaves out (engine
    fix/globe-store-check-absent), so the door reads its exit code as it is: no hour-0 tolerance. The door of
    0bc754148c's writer passed an hour 0 whose check exited 1 when the missing rows were the hour's own `absent`; a
    check that exits 1 now fails its hour, hour 0 included, and a frame field missing from the store fails every hour."""
    store, mesh, _calls_file = _stubs(tmp_path)
    run = _arwen_run(tmp_path)
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                check=True)
    assert s["hours_whole"] == [0, 1, 2] and not s["failed"]
    assert s["per_hour"][0]["check"]["left_out_by_the_hour"] == '["olr"]'
    store, mesh, _calls_file = _stubs(tmp_path / "old", old_check=True)
    s = globe_store.write_store(run, tmp_path / "s1", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                check=True)
    assert sorted(s["failed"]) == [0] and "olr" in s["failed"][0] and s["hours_whole"] == [1, 2]
    assert not hasattr(globe_store, "_absent_by_the_writer")
    store, mesh, _calls_file = _stubs(tmp_path / "b", extra_missing=["t2m"])
    s = globe_store.write_store(run, tmp_path / "s2", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                check=True)
    assert sorted(s["failed"]) == [0, 1, 2] and "t2m" in s["failed"][0] and s["hours_whole"] == []


def _preview_stub(tmp: Path, *, fail: str | None = None) -> tuple[Path, Path]:
    calls = tmp / "preview-calls.jsonl"
    exe = tmp / "bin" / "rw_store_preview"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f"""#!/usr/bin/env python3
import json, pathlib, sys
a = sys.argv[1:]
open({str(calls)!r}, "a").write(json.dumps(a) + "\\n")
if a[0] == {fail!r}:
    print("rw_store_preview " + a[0] + ": 3 records disagree", file=sys.stderr); sys.exit(1)
run = pathlib.Path(a[a.index("--run-dir") + 1])
doc = json.loads((run / "run.json").read_text())
if a[0] == "look":
    d = pathlib.Path(a[a.index("--out") + 1]); d.mkdir(parents=True, exist_ok=True)
    (d / "look-0a0b0c0d.rwp").write_bytes(b"RWPL")
elif a[0] == "hours":
    d = pathlib.Path(a[a.index("--out") + 1])
    for h in a[a.index("--hours") + 1].split(","):
        sha8 = doc["hours"][h]["file"].rsplit("-", 1)[-1][:8]
        (d / f"{{int(h):03d}}-{{sha8}}.rwp").write_bytes(b"RWPH")
print(json.dumps({{"ok": True}}))
""")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe, calls


def test_previews_are_opt_in_written_once_per_hour_file_and_checked(tmp_path):
    """`--previews` (experimental, off by default): rw_store_preview look, hours and check for every whole hour that
    has no preview of its own file yet. A plain run calls no preview program; a second run with every preview in
    place makes none; a failed check is a failed run (exit 1), not a silent store without previews."""
    store, mesh, _c = _stubs(tmp_path)
    run = _arwen_run(tmp_path)
    exe, calls = _preview_stub(tmp_path)
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none")
    assert "previewed" not in s and not calls.exists()
    args = cli.build_parser("globe-store").parse_args(["globe-store", "RUN", "--out", "S"])
    assert args.previews is False and args.store_preview_exe is None
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                previews=True, preview_exe=str(exe))
    made = _calls(calls)
    assert [c[0] for c in made] == ["look", "hours", "check"] and s["previewed"] == [0, 1, 2]
    assert made[1][made[1].index("--hours") + 1] == "0,1,2" and made[2][made[2].index("--dir") + 1].endswith("previews")
    assert sorted(p.name for p in (tmp_path / "s" / "previews").iterdir()) == [
        "000-1234abcd.rwp", "001-1234abcd.rwp", "002-1234abcd.rwp", "look-0a0b0c0d.rwp"]
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), limited_area="none",
                                previews=True, preview_exe=str(exe))
    assert len(_calls(calls)) == 3 and s["previewed"] == [] and s["previews_failed"] is None
    bad, _bc = _preview_stub(tmp_path / "bad", fail="check")
    args = cli.build_parser("globe-store").parse_args(
        ["globe-store", str(run), "--out", str(tmp_path / "s4"), "--limited-area", "none", "--store-exe", str(store),
         "--store-mesh-exe", str(mesh), "--previews", "--store-preview-exe", str(bad)])
    assert args.handler(args) == 1


def test_the_box_of_a_limited_area_mesh_is_read_from_its_vertices(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    import numpy as np

    path = tmp_path / "lam.static.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("nCells", 3)
        d.createDimension("nVertices", 4)
        d.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = [0, 1, 7]
        d.createVariable("latVertex", "f8", ("nVertices",))[:] = np.radians([20.85, 30.0, 54.3, 40.0])
        d.createVariable("lonVertex", "f8", ("nVertices",))[:] = np.radians([225.53, 250.0, 299.49, 260.0])
    assert globe_store.limited_area_box(path) == "20.85,-134.47,54.30,-60.51"
    with netCDF4.Dataset(path, "a") as d:
        d["bdyMaskCell"][:] = [0, 0, 0]
    assert globe_store.limited_area_box(path) is None


def test_a_failed_read_back_leaves_the_hour_failed(tmp_path):
    store, mesh, calls = _stubs(tmp_path)
    mesh.write_text("#!/bin/sh\necho '{\"ok\": false}'\nexit 1\n")
    run = _arwen_run(tmp_path)
    s = globe_store.write_store(run, tmp_path / "s", store_exe=str(store), mesh_exe=str(mesh), hours="0",
                                limited_area="none")
    assert list(s["failed"]) == [0] and "validate --deep --cross failed" in s["failed"][0]
    args = cli.build_parser("globe-store").parse_args(
        ["globe-store", str(run), "--out", str(tmp_path / "s"), "--hours", "0", "--limited-area", "none",
         "--store-exe", str(store), "--store-mesh-exe", str(mesh), "--again"])
    assert args.handler(args) == 1
