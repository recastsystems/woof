"""Native model levels are off by default, are written only from whole frames, are listed hour by hour, and reach a
tile folder by one flag (woof.hex.store_levels).

THE BREAKAGE THESE PIN: a level plane drawn from a frame still arriving (rsync dot files, a frame whose durable mark
names another size), a default globe run that suddenly writes about 2 GB an hour of levels, and a follow that never
picks up hours as their frames land. The engine's own tests hold the planes (WCP1 round trip, cell order, the
derivations, styles from every whole hour, a killed hour unlisted: rw_mpas keep::levels, rw_wxtiles levels); the
values check on real 20 km frames is tools/check_levels.py (BUILD-A.md)."""

from __future__ import annotations

import argparse
import json
import stat
import threading
import time
from pathlib import Path

import pytest

from woof.hex import store_levels, store_tiles


def _frame(folder: Path, stamp: str, *, mark: bool = True, size: int = 16, mark_bytes: int | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"cuda-history.{stamp}.nc"
    path.write_bytes(b"x" * size)
    if mark:
        (folder / (path.name + ".durable.json")).write_text(json.dumps({"bytes": size if mark_bytes is None else mark_bytes}))
    return path


def _stub(tmp: Path) -> tuple[Path, Path, Path]:
    """rw_mpas_levels and rw_wxtiles stand-ins that write what the real ones write for an hour, and log their calls."""

    calls = tmp / "calls.jsonl"
    levels = tmp / "bin" / "rw_mpas_levels"
    levels.parent.mkdir(parents=True, exist_ok=True)
    levels.write_text(f"""#!/usr/bin/env python3
import json, sys, pathlib, re
a = sys.argv[1:]
open({str(calls)!r}, "a").write(json.dumps(a) + "\\n")
root = pathlib.Path(a[a.index("--root") + 1])
if a[0] == "cells":
    (root / "cells.wcc").write_bytes(b"WCC1")
    sys.exit(0)
h = a[a.index("--history") + 1]
hh = int(re.search(r"_(\\d\\d)\\.00\\.00", h).group(1)) - 12
(root / "levels/hours").mkdir(parents=True, exist_ok=True)
(root / f"levels/hours/{{hh:03d}}.json").write_text(json.dumps({{"hour": hh}}))
print(f"LEVELS_HOUR\\thour={{hh}}")
""")
    tiles = tmp / "bin" / "rw_wxtiles"
    tiles.write_text(f"""#!/usr/bin/env python3
import json, sys, pathlib
a = sys.argv[1:]
open({str(calls)!r}, "a").write(json.dumps(a) + "\\n")
root = pathlib.Path(a[a.index("--root") + 1])
hours = sorted(int(p.stem) for p in (root / "levels/hours").glob("*.json"))
(root / "levels/index.json").write_text(json.dumps({{"hoursWhole": hours, "fields": [1], "bytes": 1}}))
print("LEVELS_INDEX")
""")
    for p in (levels, tiles):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return levels, tiles, calls


def test_only_whole_frames_are_read_and_never_a_dot_file(tmp_path):
    run = tmp_path / "run"
    _frame(run / "frames", "2026-11-25_12.00.00")
    _frame(run / "frames", "2026-11-25_13.00.00", mark=False)              # no durable mark yet
    _frame(run / "frames", "2026-11-25_14.00.00", mark_bytes=999)          # still arriving: its mark says otherwise
    (run / "frames" / ".cuda-history.2026-11-25_15.00.00.nc.Xyz12").write_bytes(b"x")  # rsync temp
    found = store_levels.durable_frames(run)
    assert [p.name for p in found.values()] == ["cuda-history.2026-11-25_12.00.00.nc"]
    # Without marks every frame counts; the dot file still does not.
    assert len(store_levels.durable_frames(run, require_mark=False)) == 3


def test_a_default_globe_and_tiles_write_no_levels(tmp_path):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    store_tiles.add_globe_parser(commands)
    store_tiles.add_tiles_parser(commands)
    store_levels.add_levels_parser(commands)
    g = parser.parse_args(["globe", "RUN", "--tiles-root", str(tmp_path)])
    t = parser.parse_args(["tiles", "RUN", "--out", str(tmp_path)])
    assert g.levels is None and t.levels is None
    # after_tiles does nothing without --levels: no levels/ appears and no program is looked for.
    assert store_levels.after_tiles(g, tmp_path) == 0
    assert not (tmp_path / "levels").exists()
    assert parser.parse_args(["globe", "RUN", "--out", "x", "--levels"]).levels == "all"
    assert parser.parse_args(["globe", "RUN", "--out", "x", "--levels", "demo"]).levels == "demo"
    # And the manifest names levels only when a levels index stands in the folder.
    assert store_tiles.levels_pointer(tmp_path) == {}
    (tmp_path / "levels").mkdir()
    (tmp_path / "levels" / "index.json").write_text("{}")
    assert store_tiles.levels_pointer(tmp_path) == {"levels": "levels/index.json"}


def test_a_default_levels_or_globe_writes_no_columns(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PINS: a plain ``levels`` or ``globe --levels`` writing the 0.8 GB-an-hour column companion
    nobody asked for. Only ``--columns`` writes it, and the manifest names columns and the neighbour file only where
    the folder holds them."""

    from woof.hex import store_columns

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    store_tiles.add_globe_parser(commands)
    store_levels.add_levels_parser(commands)
    calls = []
    monkeypatch.setattr(store_columns, "write_columns", lambda out, **kw: calls.append((out, kw)) or
                        {"out": str(out), "hours_whole": [0], "fields": 14, "bytes": 1, "seconds": 0.0, "failed": {}})
    lv = parser.parse_args(["levels", "RUN", "--out", str(tmp_path)])
    g = parser.parse_args(["globe", "RUN", "--tiles-root", str(tmp_path), "--levels"])
    assert lv.columns is False and g.columns is False
    assert store_levels._columns_after(lv, tmp_path) == 0 and store_levels._columns_after(g, tmp_path) == 0
    assert calls == [] and not (tmp_path / "columns").exists()
    on = parser.parse_args(["levels", "RUN", "--out", str(tmp_path), "--columns", "--zgrid", "z.nc", "--mesh", "m.nc"])
    assert store_levels._columns_after(on, tmp_path, follow=False) == 0
    assert calls and calls[0][1]["zgrid"] == "z.nc" and calls[0][1]["mesh"] == "m.nc"
    assert parser.parse_args(["globe", "RUN", "--out", "x", "--levels", "--columns"]).columns is True
    (tmp_path / "levels").mkdir()
    (tmp_path / "levels" / "index.json").write_text("{}")
    assert store_tiles.levels_pointer(tmp_path) == {"levels": "levels/index.json"}
    (tmp_path / "columns").mkdir()
    (tmp_path / "columns" / "index.json").write_text("{}")
    (tmp_path / "cells.wcn").write_bytes(b"WCN1")
    assert store_tiles.levels_pointer(tmp_path) == {"levels": "levels/index.json", "columns": "columns/index.json",
                                                    "cellsNeighbours": "cells.wcn"}


def test_levels_write_each_whole_hour_then_the_index(tmp_path):
    run = tmp_path / "run"
    for hh in (12, 13, 14):
        _frame(run / "frames", f"2026-11-25_{hh}.00.00")
    (run / "mesh").mkdir()
    (run / "mesh" / "x1.20km.grid.nc").write_bytes(b"CDF")
    lexe, texe, calls = _stub(tmp_path)
    out = store_levels.levels_out(run, None, str(tmp_path / "tiles"), None)
    assert out.name == "2026112512"
    s = store_levels.write_levels(run, out, levels_exe=str(lexe), tiles_exe=str(texe), fields="temperature",
                                  forecast_hours=24)
    assert s["hours_done"] == [0, 1, 2] and s["hours_whole"] == [0, 1, 2] and not s["failed"]
    lines = [json.loads(x) for x in calls.read_text().splitlines()]
    assert lines[0][0] == "cells" and "--mesh" in lines[0]
    hour_calls = [c for c in lines if c[0] == "hour"]
    assert [c[c.index("--start") + 1] for c in hour_calls] == ["2026-11-25_12:00:00"] * 3
    assert all(c[c.index("--fields") + 1] == "temperature" for c in hour_calls)
    # No static file in the run: no land mask named (the soil rows are then left out, and the marker says why).
    assert all("--landmask" not in c for c in hour_calls)
    index_calls = [c for c in lines if c[0] == "levels"]
    assert len(index_calls) == 3 and index_calls[0][index_calls[0].index("--forecast-hours") + 1] == "24"
    # The log is in the private state, not in the folder the site serves and the uploader sends.
    assert (out / ".tiles" / "levels.log").is_file() and not (out / "levels" / "levels.log").exists()


def test_the_soil_layers_are_given_the_runs_land_mask(tmp_path):
    """The history carries no land mask: without the static file the soil layers painted the sea."""
    run = tmp_path / "run"
    _frame(run / "frames", "2026-11-25_12.00.00")
    (run / "mesh").mkdir()
    (run / "mesh" / "x1.20km.grid.nc").write_bytes(b"CDF")
    (run / "mesh" / "x1.20km.native.static.nc").write_bytes(b"CDF")
    lexe, texe, calls = _stub(tmp_path)
    out = store_levels.levels_out(run, None, str(tmp_path / "tiles"), None)
    store_levels.write_levels(run, out, levels_exe=str(lexe), tiles_exe=str(texe), fields="soil_temperature")
    hour_calls = [c for c in (json.loads(x) for x in calls.read_text().splitlines()) if c[0] == "hour"]
    assert hour_calls and all(c[c.index("--landmask") + 1].endswith("x1.20km.native.static.nc") for c in hour_calls)


def test_follow_adds_hours_as_frames_land(tmp_path):
    run = tmp_path / "run"
    _frame(run / "frames", "2026-11-25_12.00.00")
    lexe, texe, calls = _stub(tmp_path)
    out = tmp_path / "tiles" / "2026112512"
    out.mkdir(parents=True)
    (out / "cells.wcc").write_bytes(b"WCC1")

    def land():
        time.sleep(0.5)
        _frame(run / "frames", "2026-11-25_13.00.00")

    threading.Thread(target=land).start()
    s = store_levels.write_levels(run, out, levels_exe=str(lexe), tiles_exe=str(texe), follow=True, until_hour=1,
                                  poll_seconds=0.2, idle_minutes=0.5)
    assert s["hours_done"] == [0, 1] and s["hours_whole"] == [0, 1]


def test_the_caption_states_only_what_a_receipt_gives(tmp_path):
    run = tmp_path / "run"
    (run / "meta").mkdir(parents=True)
    assert store_levels.caption_from_receipts(run) == ({}, None)
    (run / "meta" / "forecast-receipt.json").write_text(json.dumps(
        {"config": {"physics_suite": "tempo_edmf"}, "forecast_hours": 24, "host": "never-shown"}))
    caption, hours = store_levels.caption_from_receipts(run)
    assert caption["suite"] == "tempo_edmf" and hours == 24 and "analysis" not in caption
    assert "never-shown" not in json.dumps(caption)


def test_the_levels_programs_come_from_the_wheels_libexec_and_beside_the_packer(tmp_path, monkeypatch):
    """hex 0.7.0 candidate: find_exe read only the environment, beside a program and PATH, and its first probe for
    rw_mpas_levels refused before the packer was found, so a wheel carrying both in woof/hex/libexec refused every
    ``woof hex levels`` it was not handed one. Now the ladder's libexec rung finds them, and a levels program beside
    a named packer is found even when the first probe finds nothing."""
    from woof.hex import engines
    libexec = tmp_path / "hexcore" / "libexec"
    libexec.mkdir(parents=True)
    for name in ("rw_mpas_levels", "rw_wxtiles"):
        (libexec / name).write_bytes(b"#!/bin/sh\n")
        (libexec / name).chmod(0o755)
    for spec in (engines.LEVELS, engines.TILES):
        for var in (*spec.env_names, spec.gpuwm_env, spec.name.upper()):
            monkeypatch.delenv(var, raising=False)
    # (WOOF) locate() asks bundled_candidate(spec, fetch=False): WOOF fetches the hex helpers on first use, and a
    # stand-in without the keyword stopped on TypeError before the ladder was read
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: libexec / spec.name)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: ())
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert store_levels.find_exe("rw_mpas_levels") == libexec / "rw_mpas_levels"
    assert store_levels.find_exe("rw_wxtiles") == libexec / "rw_wxtiles"
    # Nothing on the ladder: the packer named by hand, and the levels program beside it.
    monkeypatch.setattr(engines, "bundled_candidate", lambda spec, **_: tmp_path / "none" / spec.name)
    hand = tmp_path / "hand"
    hand.mkdir()
    for name in ("rw_mpas_levels", "rw_wxtiles"):
        (hand / name).write_bytes(b"#!/bin/sh\n")
        (hand / name).chmod(0o755)
    with pytest.raises(store_levels.sr.StoreError):
        store_levels.find_exe("rw_mpas_levels")
    assert store_levels.find_exe("rw_mpas_levels", None, hand / "rw_wxtiles") == hand / "rw_mpas_levels"


def test_columns_take_the_zgrid_the_levels_found(tmp_path, monkeypatch):
    """The 20 km L127 run from a wheel install: the levels found RUN/meta/zgrid*.nc, and --columns on the same command
    refused "name its zgrid with --zgrid". The columns now get the same file; an explicit --zgrid still wins."""
    import argparse
    from woof.hex import store_columns
    run = tmp_path / "run"
    (run / "meta").mkdir(parents=True)
    (run / "meta" / "zgrid-20km-l127.nc").write_bytes(b"")
    seen = {}

    def fake(out, **kw):
        seen.update(kw)
        return {"out": out, "hours_whole": [0], "fields": 1, "bytes": 1, "seconds": 0.0, "failed": []}

    monkeypatch.setattr(store_columns, "write_columns", fake)
    args = argparse.Namespace(columns=True, zgrid=None, mesh=None, cpu_threads=None, columns_exe=None)
    assert store_levels._columns_after(args, tmp_path / "out", run=run) == 0
    assert seen["zgrid"] == str(run / "meta" / "zgrid-20km-l127.nc")
    args.zgrid = "/x/init.nc"
    store_levels._columns_after(args, tmp_path / "out", run=run)
    assert seen["zgrid"] == "/x/init.nc"


def test_the_zgrid_comes_from_the_receipts_init_when_the_run_holds_none(tmp_path, monkeypatch):
    """hex 0.7.0 candidate: on the default route's run folder (no meta/zgrid.nc, the init beside the forecast folder)
    the levels found no zgrid and refused every hour on the history's missing ``ter``, while the store of the same
    ``globe`` command read the init its receipt names. The levels take that init too; a zgrid in the run still wins."""
    from woof.hex import products_door as pd
    from woof.hex import store_levels as sl

    run = tmp_path / "run" / "forecast"
    run.mkdir(parents=True)
    init = tmp_path / "run" / "init" / "init.nc"
    init.parent.mkdir()
    init.write_bytes(b"CDF")
    monkeypatch.setattr(pd, "forecast_receipt", lambda folder: {"init": {"path": str(init)}} if Path(folder) == run else {})
    assert sl._zgrid_for(run, None) == init
    (run / "meta").mkdir()
    (run / "meta" / "zgrid.nc").write_bytes(b"CDF")
    assert sl._zgrid_for(run, None) == run / "meta" / "zgrid.nc"
    assert sl._zgrid_for(run, "/x/z.nc") == Path("/x/z.nc")
    monkeypatch.setattr(pd, "forecast_receipt", lambda folder: {"init": {"path": str(tmp_path / "gone.nc")}})
    assert sl._zgrid_for(tmp_path / "empty", None) is None


def test_the_manifest_names_levels_and_columns_written_after_the_tiles(tmp_path):
    """hex 0.7.0 candidate: ``globe RUN --levels all --columns`` wrote the manifest while tiling, before the levels and
    columns existed, so it named neither. The keys are added once they are there; a folder without them, or a
    manifest that already names them, is not rewritten."""
    from woof.hex import store_tiles

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": "x", "hours": [0]}))
    assert store_tiles.refresh_levels_pointer(tmp_path) is False
    assert json.loads(manifest.read_text()) == {"schema": "x", "hours": [0]}
    for rel in ("levels/index.json", "columns/index.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}")
    assert store_tiles.refresh_levels_pointer(tmp_path) is True
    doc = json.loads(manifest.read_text())
    assert doc["levels"] == "levels/index.json" and doc["columns"] == "columns/index.json" and doc["hours"] == [0]
    before = manifest.stat().st_mtime_ns
    assert store_tiles.refresh_levels_pointer(tmp_path) is False
    assert manifest.stat().st_mtime_ns == before
    assert store_tiles.refresh_levels_pointer(tmp_path / "none") is False
