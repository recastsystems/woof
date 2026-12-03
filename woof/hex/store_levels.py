"""Native model levels on the globe: every 3-D field of a hex run on every model level, one per-cell plane a field,
level and hour, written beside the run's tiles (``levels/``, schema ``woof-wxlevels/1``) and named in its manifest by
one key, ``"levels"``.

    woof hex levels RUN --tiles-root DIR [--fields all|demo|a,b] [--follow]     the levels alone
    woof hex globe RUN --tiles-root DIR --levels [all|demo|a,b]                  the globe, then its levels
    woof hex tiles RUN --out DIR --levels [...] --levels-from FORECAST_DIR        the same after a store's tiles

Off by default: a plain ``globe`` or ``tiles`` writes no ``levels/`` and its bytes do not change. The planes are made
in Rust straight from each history (``rw_mpas_levels``: no work frame, no importer, no lat-lon view, so each plane
holds the cells' own values to the row's stated step); the styles, level labels and index in Rust too (``rw_wxtiles
levels``). This module only finds the hours and runs those two. The field table is the engine's
``rw_mpas::keep::levels::LEVEL_FIELDS``: a new field is one row there. No heavy row, no ECAPE.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import store_record as sr

LEVELS_DIR = "levels"
INDEX_FILE = "levels/index.json"
STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})[.:](\d{2})[.:](\d{2})")
#: The run receipts the caption may read (only what they state is shown; a fact they do not give stays off).
RECEIPTS = ("forecast-receipt.json", "forecast-start.json", "cuda-v841-forecast-receipt.json", "receipt.json")


def stamp_of(name: str) -> datetime | None:
    m = STAMP.search(name)
    if not m:
        return None
    return datetime(*map(int, m.groups()), tzinfo=timezone.utc)


def _frame_dirs(run: Path) -> list[Path]:
    return [d for d in (run, run / "frames", run / "history", run / "output", run / "forecast") if d.is_dir()]


def durable_frames(run: Path, *, require_mark: bool = True) -> dict[datetime, Path]:
    """The run's history frames by valid time: never a dot file (an rsync or writer temp), and, by default, only a
    frame whose durable mark (``<frame>.durable.json``) names its present size. THE BREAKAGE THIS PREVENTS: planes
    read from a frame still arriving, which the hour's marker would then call whole."""

    found: dict[datetime, Path] = {}
    for folder in _frame_dirs(run):
        for path in sorted(folder.glob("*.nc")):
            name = path.name
            if name.startswith(".") or "history" not in name:
                continue
            when = stamp_of(name)
            if when is None or when in found:
                continue
            mark = path.with_name(name + ".durable.json")
            if require_mark:
                try:
                    doc = json.loads(mark.read_text(encoding="utf-8"))
                    if int(doc.get("bytes", -1)) != path.stat().st_size:
                        continue
                except (OSError, ValueError):
                    continue
            found[when] = path
    return found


def _ladder_spec(name: str):
    from . import engines
    return {"rw_mpas_levels": engines.LEVELS, "rw_wxtiles": engines.TILES}.get(name)


def find_exe(name: str, explicit: str | None = None, *beside: Path | None) -> Path:
    """An engine program: as given, its environment variable (``RW_MPAS_LEVELS``, ``RW_WXTILES``, or the ladder's
    ``GPUWM_HEX_`` names), this distribution's ``woof/hex/libexec`` and woof's bridges (woof.hex.engines), beside a
    program already found, or on PATH.

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate): the levels door looked only at the environment, beside
    rw_wxtiles and PATH, and its first probe refused before the second could look beside rw_wxtiles, so a wheel that
    carries rw_mpas_levels in woof/hex/libexec refused every ``woof hex levels`` run it was not handed one."""

    if explicit:
        return Path(explicit)
    env = os.environ.get(name.upper())
    if env:
        return Path(env)
    spec = _ladder_spec(name)
    if spec is not None:
        from . import engines
        found, _where = engines.locate(spec)
        if found is not None:
            return Path(found)
    for other in beside:
        if other is not None and (Path(other).with_name(name)).is_file():
            return Path(other).with_name(name)
    on_path = shutil.which(name)
    if on_path:
        return Path(on_path)
    raise sr.StoreError(f"no {name}: name it with --{name.split('_')[-1]}-exe or {name.upper()}, or put it on PATH")


def _first(doc, keys):
    if isinstance(doc, dict):
        for k in keys:
            if k in doc and doc[k] not in (None, ""):
                return doc[k]
        for v in doc.values():
            found = _first(v, keys)
            if found is not None:
                return found
    return None


def caption_from_receipts(run: Path) -> tuple[dict, int | None]:
    """What the run's own receipts state for the caption: the physics suite, the analysis it started from, the
    forecast length. Nothing is guessed: a fact no receipt gives is left out."""

    caption: dict = {}
    hours = None
    used = []
    for folder in (run, run / "meta"):
        for name in RECEIPTS:
            path = folder / name
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            used.append(f"{folder.name}/{name}" if folder != run else name)
            suite = _first(doc, ("physics_suite", "config_physics_suite", "suite"))
            if isinstance(suite, str) and len(suite) < 40 and "suite" not in caption:
                caption["suite"] = suite
            analysis = _first(doc, ("analysis", "analysis_source", "init_source", "ic_source"))
            if isinstance(analysis, str) and len(analysis) < 24 and "analysis" not in caption:
                caption["analysis"] = analysis.upper() if analysis.lower() in ("gfs", "gdas", "ifs", "era5", "rap",
                                                                                "hrrr") else analysis
            fh = _first(doc, ("forecast_hours", "forecast_length_hours", "run_hours", "fcst_hours"))
            if hours is None and isinstance(fh, (int, float)) and 0 < fh < 10000:
                hours = int(fh)
    if used:
        caption["receipts"] = used
    return caption, hours


def _zgrid_for(run: Path, explicit: str | None) -> Path | None:
    """``--zgrid``, else RUN/meta/zgrid*.nc or an init in RUN, RUN/meta or RUN/mesh, else the init the run's
    forecast receipt names (the file the store and the products already read zgrid from: woof.hex.run_vertical).

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, ``globe RUN --levels all --columns`` from a wheel on the 60 km
    run of the default MPAS-physics route): that route writes no meta/zgrid.nc and its init sits beside the forecast
    folder, not in it, so the levels found no zgrid, fell back to the history's own ``ter``, which that history does
    not carry, and refused every hour "ter: variable not found"; the store of the same command had read the init."""
    if explicit:
        return Path(explicit)
    for folder in (run / "meta", run, run / "mesh"):
        for pattern in ("zgrid*.nc", "init.nc", "*.init.nc"):
            hits = sorted(p for p in folder.glob(pattern) if not p.name.startswith("."))
            if hits:
                return hits[0]
    from . import products_door as pd
    from .run_vertical import resolve_init

    init, _why = resolve_init(None, pd.receipt_text(pd.forecast_receipt(run), "init", "path"), run)
    return init if init is not None and init.is_file() else None


def _landmask_for(run: Path, explicit: str | None, mesh: Path | None) -> Path | None:
    """The run's static (or init) file, for the land mask of the soil rows: --landmask, else a ``*.static.nc`` or
    init file in RUN/mesh, RUN/meta or RUN, or beside the mesh. THE BREAKAGE THIS PREVENTS: soil layers drawn over the
    sea (the land model's fill values, 273 K over the open Pacific), the history itself carrying no land mask."""
    if explicit:
        return Path(explicit)
    folders = [run / "mesh", run / "meta", run] + ([mesh.parent] if mesh is not None else [])
    for folder in folders:
        for pattern in ("*.static.nc", "*static*.nc", "init.nc", "*.init.nc"):
            hits = sorted(p for p in folder.glob(pattern) if not p.name.startswith("."))
            if hits:
                return hits[0]
    return None


def _mesh_for(run: Path, explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    for folder in (run / "mesh", run):
        hits = sorted(p for p in folder.glob("*.grid.nc") if not p.name.startswith("."))
        if hits:
            return hits[0]
    return None


def _hours_wanted(spec: str | None) -> set[int] | None:
    if not spec or spec == "all":
        return None
    out: set[int] = set()
    for part in spec.replace("f", "").split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def _run(command: list[str], log) -> tuple[int, str]:
    print("LEVELS " + " ".join(str(c) for c in command[:2]) + " ...", flush=True)
    done = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 -- the engine's own programs
    text = (done.stdout or "") + (done.stderr or "")
    if log is not None:
        log.write(text)
        log.flush()
    for line in text.splitlines():
        if line.startswith(("LEVELS_HOUR", "LEVELS_INDEX", "HELD", "CLAIMED", "FINISHED", "rw_mpas_levels:")):
            print(line, flush=True)
    return done.returncode, text


def write_levels(run: Path, out: Path, *, fields: str = "all", levels_subset: str | None = None,
                 hours: str | None = None, start: str | None = None, threads: int | None = None,
                 mesh: str | None = None, zgrid: str | None = None, landmask: str | None = None,
                 levels_exe: str | None = None,
                 tiles_exe: str | None = None, forecast_hours: int | None = None, again: bool = False,
                 follow: bool = False, until_hour: int | None = None, idle_minutes: float = 360.0,
                 poll_seconds: float = 30.0, require_mark: bool = True) -> dict:
    """The levels of ``run``'s whole hours into the tile folder ``out``, each hour listed once it is whole; with
    ``follow``, hour by hour as frames land, until ``until_hour`` is whole or no frame has come for ``idle_minutes``."""

    out.mkdir(parents=True, exist_ok=True)
    try:
        lexe = find_exe("rw_mpas_levels", levels_exe)
    except sr.StoreError:
        lexe = None  # looked for again beside the packer
    texe = find_exe("rw_wxtiles", tiles_exe, lexe)
    lexe = find_exe("rw_mpas_levels", levels_exe, texe)
    want = _hours_wanted(hours)
    caption, receipt_hours = caption_from_receipts(run)
    forecast_hours = forecast_hours if forecast_hours is not None else receipt_hours
    caption_file = out / LEVELS_DIR / "caption.json"
    caption_file.parent.mkdir(parents=True, exist_ok=True)
    caption_file.write_text(json.dumps(caption), encoding="utf-8")
    # The log goes to the folder's private state (a dot name: never served, never uploaded). THE BREAKAGE THIS
    # PREVENTS (publish gate, 27 Nov 2026): levels/levels.log sat in the public folder with this machine's paths
    # in it, the uploader sent it, and each run appended to it, so every later publish changed a published key.
    (out / ".tiles").mkdir(parents=True, exist_ok=True)
    log = open(out / ".tiles" / "levels.log", "a", encoding="utf-8")
    started = time.monotonic()
    done: dict[int, str] = {}
    failed: dict[int, str] = {}
    try:
        if not (out / "cells.wcc").is_file():
            m = _mesh_for(run, mesh)
            if m is None:
                raise sr.StoreError(f"no cells.wcc in {out} and no mesh to make it from: name it with --mesh")
            code, text = _run([str(lexe), "cells", "--root", str(out), "--mesh", str(m)]
                              + (["--threads", str(threads)] if threads else []), log)
            if code != 0:
                raise sr.StoreError(f"rw_mpas_levels cells failed: {text.strip()[-400:]}")
        zg = _zgrid_for(run, zgrid)
        lm = _landmask_for(run, landmask, _mesh_for(run, mesh))
        last_new = time.monotonic()
        while True:
            frames = durable_frames(run, require_mark=require_mark)
            if not frames:
                if not follow:
                    raise sr.StoreError(f"no whole history frames under {run}")
            first = min(frames) if frames else None
            t0 = (datetime.strptime(start.replace("T", "_").replace(":", "."), "%Y-%m-%d_%H.%M.%S")
                  .replace(tzinfo=timezone.utc) if start else first)
            todo = []
            for when, path in sorted(frames.items()):
                hour = int((when - t0) / timedelta(hours=1)) if t0 else 0
                if (when - t0) % timedelta(hours=1) or hour < 0:
                    continue
                if want is not None and hour not in want:
                    continue
                if hour in done or hour in failed:
                    continue
                todo.append((hour, path))
            for hour, path in todo:
                command = [str(lexe), "hour", "--root", str(out), "--history", str(path),
                           "--start", t0.strftime("%Y-%m-%d_%H:%M:%S"), "--fields", fields]
                if levels_subset:
                    command += ["--levels-subset", levels_subset]
                if zg is not None:
                    command += ["--zgrid", str(zg)]
                if lm is not None:
                    command += ["--landmask", str(lm)]
                if threads:
                    command += ["--threads", str(threads)]
                if again:
                    command.append("--again")
                code, text = _run(command, log)
                if code != 0:
                    failed[hour] = text.strip()[-400:]
                    continue
                done[hour] = "claimed" if "CLAIMED" in text else "whole"
                index_command = [str(texe), "levels", "--root", str(out), "--caption-json", str(caption_file)]
                if forecast_hours is not None:
                    index_command += ["--forecast-hours", str(forecast_hours)]
                code, text = _run(index_command, log)
                if code != 0:
                    failed[hour] = "index: " + text.strip()[-400:]
                last_new = time.monotonic()
            if not follow:
                break
            if until_hour is not None and until_hour in done:
                break
            if time.monotonic() - last_new > idle_minutes * 60.0:
                break
            time.sleep(poll_seconds)
    finally:
        log.close()
    index = {}
    try:
        index = json.loads((out / INDEX_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"out": str(out), "hours_done": sorted(done), "failed": failed, "hours_whole": index.get("hoursWhole", []),
            "bytes": index.get("bytes"), "fields": len(index.get("fields") or []),
            "seconds": round(time.monotonic() - started, 1)}


def levels_out(run: Path, out: str | None, tiles_root: str | None, start: str | None) -> Path:
    """``--out``, or under ``--tiles-root`` the run's start as YYYYMMDDHH (the name the globe lists a run by)."""

    if out:
        return Path(out)
    if not tiles_root:
        raise sr.StoreError("--out names the tile folder (or --tiles-root the folder of tile folders)")
    when = stamp_of(start) if start else None
    if when is None:
        frames = durable_frames(run, require_mark=False)
        if not frames:
            raise sr.StoreError(f"no history frames under {run} to name the run's folder by; give --out")
        when = min(frames)
    return Path(tiles_root) / when.strftime("%Y%m%d%H")


def _summary_line(s: dict) -> None:
    print(f"LEVELS {s['out']}: {len(s['hours_whole'])} hours whole, {s['fields']} fields, {s['bytes']} bytes, "
          f"{s['seconds']} s" + (f"; failed hours {sorted(s['failed'])}" if s["failed"] else ""), flush=True)


def run_levels(args) -> int:
    run = Path(args.run)
    out = levels_out(run, args.out, args.tiles_root, args.simulation_start)
    s = write_levels(run, out, fields=args.fields, levels_subset=args.levels_subset, hours=args.hours,
                     start=args.simulation_start, threads=args.cpu_threads, mesh=args.mesh, zgrid=args.zgrid, landmask=args.landmask,
                     levels_exe=args.levels_exe, tiles_exe=args.tiles_exe, forecast_hours=args.forecast_hours,
                     again=args.again, follow=args.follow, until_hour=args.until_hour,
                     idle_minutes=args.idle_minutes, poll_seconds=args.poll_seconds,
                     require_mark=not args.no_durable_marks)
    _summary_line(s)
    code = 0 if not s["failed"] and s["hours_whole"] else 1
    code = max(code, _columns_after(args, out, run=run, follow=args.follow, until_hour=args.until_hour,
                                    idle_minutes=args.idle_minutes, poll_seconds=args.poll_seconds))
    _name_in_manifest(out)
    return code


def _name_in_manifest(out: Path) -> None:
    """A tile folder's manifest names the levels and columns written into it (woof.hex.store_tiles)."""

    from . import store_tiles

    if store_tiles.refresh_levels_pointer(out):
        print(f"LEVELS {out}: manifest.json names them", flush=True)


def _columns_after(args, out: Path, run: Path | None = None, **follow) -> int:
    """``--columns``: the level planes' column companion (woof.hex.store_columns), after the levels; off unless given,
    so a default ``levels`` or ``globe --levels`` writes no ``columns/``. The interface heights come from the zgrid
    the levels found (``--zgrid``, else RUN/meta/zgrid*.nc or init.nc). THE BREAKAGE THIS PREVENTS (the 20 km L127
    run from a wheel install, 27 Nov 2026): the levels found the run's zgrid themselves, and --columns on the same
    command then refused "name its zgrid with --zgrid"."""

    if not getattr(args, "columns", False):
        return 0
    from . import store_columns

    try:
        zgrid = getattr(args, "zgrid", None) or (_zgrid_for(run, None) if run is not None else None)
        c = store_columns.write_columns(out, zgrid=str(zgrid) if zgrid else None, mesh=getattr(args, "mesh", None),
                                        threads=getattr(args, "cpu_threads", None),
                                        exe=getattr(args, "columns_exe", None), **follow)
    except store_columns.ColumnsError as e:
        print(f"COLUMNS {out}: {e}", flush=True)
        return 1
    print(store_columns.summary_line(c), flush=True)
    return 0 if not (c["failed"] or c.get("steps_failed")) else 1


def after_tiles(args, out: Path) -> int:
    """``--levels`` on ``globe`` and ``tiles``: the same tile folder gets the run's levels."""

    spec = getattr(args, "levels", None)
    if not spec:
        return 0
    source = Path(getattr(args, "levels_from", None) or args.run)
    s = write_levels(source, out, fields=spec, hours=getattr(args, "hours", None), threads=getattr(args, "cpu_threads", None),
                     mesh=getattr(args, "mesh", None), zgrid=getattr(args, "zgrid", None),
                     landmask=getattr(args, "landmask", None),
                     levels_exe=getattr(args, "levels_exe", None), tiles_exe=getattr(args, "tiles_exe", None),
                     start=getattr(args, "simulation_start", None))
    _summary_line(s)
    code = max(0 if not s["failed"] else 1, _columns_after(args, out, run=source))
    _name_in_manifest(out)
    return code


def add_levels_arguments(parser) -> None:
    """``--levels`` on ``globe`` and ``tiles``: off unless given."""

    parser.add_argument("--levels", nargs="?", const="all", default=None, metavar="FIELDS",
                        help="also write the native model levels (all, demo or a,b,...): every 3-D field on every "
                             "model level, cell for cell, into the same folder; a lot of bytes (about 1.9 GB an hour "
                             "at 20 km, 127 levels), so off by default")
    parser.add_argument("--levels-from", default=None, metavar="DIR",
                        help="with --levels: the folder holding the history frames (default RUN)")
    parser.add_argument("--landmask", default=None, metavar="FILE",
                        help="with --levels: the run's static or init file, for the soil layers' land mask")
    parser.add_argument("--zgrid", default=None, metavar="FILE",
                        help="with --levels: the run's zgrid (its init.nc, or a file holding zgrid) for the level "
                             "heights; default RUN/meta/zgrid*.nc or init.nc, else worked out hydrostatically")
    parser.add_argument("--levels-exe", default=None, metavar="FILE", help="rw_mpas_levels (default: beside rw_wxtiles)")
    from . import store_columns

    store_columns.add_columns_arguments(parser)


def add_levels_parser(commands) -> None:
    parser = commands.add_parser(
        "levels",
        help="write a hex run's native model levels for the globe: every 3-D field on every model level and hour, "
             "one cell-exact plane each, beside its tiles (off by default elsewhere: globe/tiles --levels)")
    parser.add_argument("run", metavar="RUN", help="the forecast folder (its history frames, or RUN/frames)")
    parser.add_argument("--out", default=None, metavar="DIR", help="the run's tile folder")
    parser.add_argument("--tiles-root", default=None, metavar="DIR",
                        help="in place of --out: the folder of tile folders; the run goes to DIR/<YYYYMMDDHH>")
    parser.add_argument("--fields", default="all", help="all (default), demo, or comma-separated field ids")
    parser.add_argument("--levels-subset", default=None, metavar="L,L,A-B",
                        help="only these levels of each field (a carry-away demo set)")
    parser.add_argument("--hours", default="all", help="hours: all, 6, 0-12, f006,f012 (default all)")
    parser.add_argument("--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS",
                        help="the run's start (default: its first frame)")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="the forecast's length, when no receipt states it (the index is complete once every "
                             "hour to it is whole)")
    parser.add_argument("--mesh", default=None, metavar="FILE", help="the mesh's grid file (for cells.wcc)")
    parser.add_argument("--zgrid", default=None, metavar="FILE", help="a file holding the run's zgrid")
    parser.add_argument("--landmask", default=None, metavar="FILE",
                        help="the run's static or init file, for the soil layers' land mask (default: a *.static.nc "
                             "in RUN/mesh, RUN/meta or RUN, or beside the mesh)")
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--levels-exe", default=None, metavar="FILE")
    parser.add_argument("--tiles-exe", default=None, metavar="FILE")
    parser.add_argument("--again", action="store_true", help="write again hours that are already whole")
    parser.add_argument("--follow", action="store_true", help="write each hour as its frame lands")
    parser.add_argument("--until-hour", type=int, default=None)
    parser.add_argument("--idle-minutes", type=float, default=360.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0, help=argparse.SUPPRESS)
    parser.add_argument("--no-durable-marks", action="store_true",
                        help="take frames with no durable mark (a finished run written without them)")
    from . import store_columns

    store_columns.add_columns_arguments(parser)
    parser.set_defaults(handler=sr._guarded(run_levels))
