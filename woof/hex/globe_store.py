"""The globe store of a finished hex run: every field in a frame, every level and hour, in rw-store's native-mesh
layout (RWSTORE3), the store the globe page reads. Experimental, opt-in: nothing else writes it.

    woof hex globe-store RUN --out STORE_DIR [--hours 0-6] [--name TEXT] [--limited-area auto|none|S,W,N,E]

    from woof.hex import globe_store
    summary = globe_store.write_store("RUN", "STORE_DIR")

RUN is a forecast folder (its ``history.*.nc`` or ``cuda-history.*.nc`` frames) or the run folder a door wrote
(frames under ``RUN/forecast``). Both hex history routes are read: the MPAS-physics route's frames (MPAS-A's Registry
spellings, integer fields) and the ArWen-physics route's (``cuda-history``, with the run's own ``meta/zgrid.nc``).

The store is written in Rust by the engine's own writer, the same command lines as the engine's globe-one-box kit
(``--route final``): ``rw_mpas_store mesh`` once (the mesh file and ``run.json``, with ``spacing_km``), then
``rw_mpas_store hour`` an hour (one ``hours/<HHH>-<sha8>.rwm`` each, registered in ``run.json``), each hour file then
read back whole by ``rw_store_mesh validate --deep --cross`` (every block inflates; every column decodes to its maps).
``--check`` also runs ``rw_mpas_store check`` an hour (every field, level and cell against the frame, within half a
step; the rows the hour leaves out by design are the writer's own rule, which check asks too). ``--previews``
(experimental, off by default) then writes the store's low-detail level with ``rw_store_preview`` into
``STORE_DIR/previews`` (``look-<mesh8>.rwp`` and one ``<HHH>-<hour8>.rwp`` an hour, each made from the file it names)
and checks it, so the page draws a whole-Earth first picture before the whole map is read. This module only finds the
run's files and runs those programs; it holds no store format of its own.

What it refuses, by name: a run with no history frames; a writer program it cannot find; an ArWen-route run with no
``meta/zgrid.nc`` when no ``--init`` (or ``--zgrid``) is given, since those frames carry no vertical grid; an MPAS-route
run with neither its own vertical grid nor the init its receipt names.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import store_levels
from . import store_record as sr

#: The store's private folder: logs (a dot name, never served).
STATE_DIR = ".globe-store"
#: The hour-file checks (what the kit writes beside the store; never uploaded).
VALIDATE_DIR = "validate"
_TIMESTAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})[.:](\d{2})[.:](\d{2})")


class GlobeStoreError(sr.StoreError):
    """A globe store request refused, in one line that names what is missing."""


def _program(spec, explicit: str | None = None) -> Path:
    """One engine program through the engine ladder (flag, environment, this wheel's woof/hex/libexec, woof's
    bridges, PATH), or a refusal naming it."""

    from . import engines

    try:
        return engines.resolve(spec, explicit)
    except engines.EngineRefusal as error:
        raise GlobeStoreError(str(error).splitlines()[0] + f" (name it with {spec.flag} or "
                              f"${spec.env_names[0]})") from None


def _programs(store_exe: str | None = None, mesh_exe: str | None = None) -> tuple[Path, Path]:
    """rw_mpas_store and rw_store_mesh, or a refusal naming the missing one."""

    from . import engines

    return _program(engines.STORE_WRITER, store_exe), _program(engines.STORE_MESH, mesh_exe)


def history_frames(run: Path, *, require_mark: bool = True) -> tuple[Path, dict[datetime, Path], str]:
    """The folder holding the run's frames, its frames by valid time, and the route they came from (``mpas`` or
    ``arwen``). A run with no frame is refused; so is a folder mixing both routes' frames."""

    from . import store_tiles

    folder = store_tiles.forecast_folder(Path(run))
    frames = store_levels.durable_frames(folder, require_mark=require_mark)
    if not frames:
        unmarked = store_levels.durable_frames(folder, require_mark=False) if require_mark else {}
        if unmarked:
            raise GlobeStoreError(
                f"{folder} has {len(unmarked)} history frames but none with a durable mark naming its size "
                "(<frame>.durable.json); pass --no-durable-marks for a finished run written without them")
        raise GlobeStoreError(f"no history frames under {run} (history.*.nc or cuda-history.*.nc, in RUN, "
                              "RUN/frames or RUN/forecast)")
    routes = {"arwen" if p.name.startswith("cuda-history") else "mpas" for p in frames.values()}
    if len(routes) > 1:
        raise GlobeStoreError(f"{folder} holds frames of both history routes (history.* and cuda-history.*); "
                              "a store is one run's")
    return folder, frames, routes.pop()


def _start_doc(folder: Path) -> dict:
    for path in (folder / "forecast-start.json", folder.parent / "forecast" / "forecast-start.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            return doc
    return {}


def _receipt_path(folder: Path, *keys: str) -> Path | None:
    from . import products_door as pd

    value = pd.receipt_text(pd.forecast_receipt(folder), *keys)
    return Path(value) if value else None


def vertical_grid(run: Path, folder: Path, route: str, *, zgrid: str | None = None,
                  init: str | None = None) -> tuple[Path, str]:
    """The file the mesh's level heights and terrain come from, and where it came from.

    ``--zgrid``, else ``--init``, else the run's own ``meta/zgrid*.nc`` (the forecast door writes ``meta/zgrid.nc``
    at a run's end; a kit-shaped run has ``meta/zgrid-<mesh>.nc``), else, on the MPAS-physics route, the init the
    run's receipt names. THE BREAKAGE THE REFUSAL PREVENTS: an ArWen-route frame holds no zgrid and no model terrain,
    so a store written without the run's vertical grid would place every level at the wrong height."""

    if zgrid:
        return Path(zgrid), "--zgrid"
    if init:
        return Path(init), "--init"
    for base in (folder, Path(run)):
        hits = sorted(p for p in (base / "meta").glob("zgrid*.nc") if not p.name.startswith("."))
        if hits:
            return hits[0], "the run's own vertical grid"
    if route == "arwen":
        raise GlobeStoreError(
            f"{folder} is a WOOF-ArWen-route run (cuda-history frames, which carry no zgrid or model terrain) and has no "
            "meta/zgrid.nc: pass --init INIT.nc (the init the run started from) or --zgrid FILE")
    named = _receipt_path(folder, "init", "path")
    if named is None and _start_doc(folder).get("init"):
        named = Path(_start_doc(folder)["init"])
    if named is not None and named.is_file():
        return named, "the forecast receipt's init"
    raise GlobeStoreError(
        f"no vertical grid for {folder}: no --init or --zgrid, no meta/zgrid.nc, and the init its receipt names "
        f"({named or 'none'}) is not there: pass --init INIT.nc, the init the run started from")


def static_file(run: Path, folder: Path, *, static: str | None = None, mesh: str | None = None) -> Path:
    """The mesh geometry (and the soil rows' land mask) the writer reads: ``--static``, else the static file the run
    was bound to (its forecast-start record), else ``RUN/mesh/*static*.nc``, else the grid file (``--mesh``, the
    run's own, or ``RUN/mesh/*.grid.nc``): the kit's order."""

    if static:
        return Path(static)
    start = _start_doc(folder)
    if start.get("static") and Path(start["static"]).is_file():
        return Path(start["static"])
    for base in (Path(run), folder):
        hits = sorted(p for p in (base / "mesh").glob("*static*.nc") if not p.name.startswith("."))
        if hits:
            return hits[0]
    if mesh:
        return Path(mesh)
    for candidate in (start.get("grid"), _receipt_path(folder, "mesh", "grid")):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    for base in (Path(run), folder):
        hits = sorted(p for p in (base / "mesh").glob("*.grid.nc") if not p.name.startswith("."))
        if hits:
            return hits[0]
    raise GlobeStoreError(f"no static or grid file for {folder}: name it with --static (or --mesh)")


def limited_area_box(static: Path) -> str | None:
    """``S,W,N,E`` (degrees) of a limited-area mesh (one with boundary rings, ``bdyMaskCell`` > 0), from its vertices
    (else its cells), or None for a global mesh. A box crossing the date line keeps W > E."""

    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    with NETCDF, Dataset(str(static)) as grid:
        if "bdyMaskCell" not in grid.variables or int(np.asarray(grid["bdyMaskCell"][:]).max()) <= 0:
            return None
        lat_name, lon_name = ("latVertex", "lonVertex") if "latVertex" in grid.variables else ("latCell", "lonCell")
        lat = np.degrees(np.asarray(grid[lat_name][:], dtype=np.float64))
        lon = np.degrees(np.asarray(grid[lon_name][:], dtype=np.float64))
    lon = (lon + 180.0) % 360.0 - 180.0
    west, east = float(lon.min()), float(lon.max())
    if east - west > 180.0:  # the date line runs through it: measure on 0..360
        shifted = lon % 360.0
        west, east = float(shifted.min()), float(shifted.max())
        west, east = (west + 180.0) % 360.0 - 180.0, (east + 180.0) % 360.0 - 180.0
    return f"{float(lat.min()):.2f},{west:.2f},{float(lat.max()):.2f},{east:.2f}"


def _parse_start(start: str) -> datetime:
    m = _TIMESTAMP.search(start)
    if not m:
        raise GlobeStoreError(f"--simulation-start {start!r} is not YYYY-MM-DD_HH:MM:SS")
    return datetime(*map(int, m.groups()), tzinfo=timezone.utc)


def _run(command: list, log) -> tuple[int, str, float, int]:
    """One engine program: its exit code, its output, its wall seconds and its own peak resident memory (KiB)."""

    t0 = time.monotonic()
    proc = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE,  # noqa: S603 -- the engine's programs
                            stderr=subprocess.STDOUT, text=True)
    text = proc.stdout.read()
    proc.stdout.close()
    # Reaped here, not by Popen.wait, so the child's own peak memory (ru_maxrss) is read.
    _pid, status, usage = os.wait4(proc.pid, 0)
    rc = proc.returncode = os.waitstatus_to_exitcode(status)
    peak = int(usage.ru_maxrss)
    if log is not None:
        log.write("$ " + " ".join(str(c) for c in command) + "\n" + (text or ""))
        log.flush()
    return rc, text or "", time.monotonic() - t0, peak


def _fields(line: str) -> dict:
    return dict(part.split("=", 1) for part in line.split("\t") if "=" in part)


def _manifest(out: Path) -> dict:
    try:
        return json.loads((out / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _checked(out: Path) -> dict:
    """{hour: hour file} of the hours this door read back whole (``.globe-store/checked.json``)."""
    try:
        return json.loads((out / STATE_DIR / "checked.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _mark_checked(out: Path, hour: int, name: str) -> None:
    doc = _checked(out)
    doc[str(hour)] = name
    path = out / STATE_DIR / "checked.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


#: The store's low-detail level (``--previews``): new keys beside the run's own; no byte of the mesh, an hour or
#: run.json changes.
PREVIEW_DIR = "previews"


def _write_previews(out: Path, previewer: Path, manifest: dict, checked: dict, failed: dict,
                    log) -> tuple[list[int], str | None]:
    """``rw_store_preview`` look (when the mesh file has none), hours and check, for every whole hour that has no
    preview of its own file yet: (the hours given one, the failure text or None). A preview is named by the file it
    was made from, so a rewritten hour gets a new one and an old preview is never read for it."""

    pdir = out / PREVIEW_DIR
    meshes = sorted(out.glob("mesh-*.rwm"))
    if len(meshes) != 1:
        return [], f"expected one mesh file in {out}, found {len(meshes)}"
    mesh8 = meshes[0].stem.rsplit("-", 1)[-1]
    if not (pdir / f"look-{mesh8}.rwp").is_file():
        rc, text, _w, _p = _run([previewer, "look", "--run-dir", out, "--out", pdir], log)
        if rc != 0:
            return [], f"rw_store_preview look: {text.strip()[-300:]}"
    want = []
    for h, entry in sorted((manifest.get("hours") or {}).items(), key=lambda kv: int(kv[0])):
        name = Path(entry.get("file", "")).stem
        if checked.get(h) != entry.get("file") or int(h) in failed or "-" not in name:
            continue
        if not (pdir / f"{int(h):03d}-{name.rsplit('-', 1)[-1]}.rwp").is_file():
            want.append(int(h))
    if not want:
        return [], None
    hours = ",".join(str(h) for h in want)
    for step, flag in (("hours", "--out"), ("check", "--dir")):
        rc, text, _w, _p = _run([previewer, step, "--run-dir", out, flag, pdir, "--hours", hours], log)
        if rc != 0:
            return [], f"rw_store_preview {step}: {text.strip()[-300:]}"
    return want, None


def _hours_wanted(spec: str | None) -> set[int] | None:
    return store_levels._hours_wanted(spec)


def write_store(run, out, *, hours: str | None = None, start: str | None = None, run_id: str | None = None,
                name: str | None = None, static: str | None = None, mesh: str | None = None,
                zgrid: str | None = None, init: str | None = None, limited_area: str = "auto",
                forecast_hours: int | None = None, top_level: int | None = None, threads: int | None = None,
                store_exe: str | None = None, mesh_exe: str | None = None, require_mark: bool = True,
                again: bool = False, check: bool = False, previews: bool = False,
                preview_exe: str | None = None) -> dict:
    """The globe store of ``run`` in ``out``, hour by hour; returns what was written (``hours_whole``, ``failed``,
    ``rows``, ``bytes``, ``seconds``, the writer's own seconds and peak memory an hour; with ``previews``, the
    hours given a preview and ``previews_failed``)."""

    run, out = Path(run), Path(out)
    writer, packer = _programs(store_exe, mesh_exe)
    if previews:
        from . import engines

        previewer = _program(engines.STORE_PREVIEW, preview_exe)
    folder, frames, route = history_frames(run, require_mark=require_mark)
    zg, zg_why = vertical_grid(run, folder, route, zgrid=zgrid, init=init)
    st = static_file(run, folder, static=static, mesh=mesh)
    for path, what in ((zg, "vertical grid"), (st, "static file")):
        if not path.is_file():
            raise GlobeStoreError(f"the {what} {path} is not there")
    if limited_area in (None, "", "auto"):
        box = limited_area_box(st)
    elif limited_area == "none":
        box = None
    else:
        parts = limited_area.split(",")
        try:
            if len(parts) != 4:
                raise ValueError
            [float(p) for p in parts]
        except ValueError:
            raise GlobeStoreError("--limited-area is auto, none or S,W,N,E (four numbers, degrees)") from None
        box = limited_area
    from . import products_door as pd

    histories = [frames[k] for k in sorted(frames)]
    t0 = _parse_start(pd.simulation_start(start, folder, histories))
    stamp = t0.strftime("%Y-%m-%d_%H:%M:%S")
    want = _hours_wanted(hours)
    by_hour: dict[int, Path] = {}
    for when, path in sorted(frames.items()):
        lead = when - t0
        if lead < timedelta(0) or lead % timedelta(hours=1):
            continue
        hour = int(lead / timedelta(hours=1))
        if want is None or hour in want:
            by_hour[hour] = path
    if not by_hour:
        raise GlobeStoreError(f"no frame of {folder} falls on the hours asked ({hours})")
    if forecast_hours is None:
        _caption, forecast_hours = store_levels.caption_from_receipts(folder)
        if forecast_hours is None and _start_doc(folder).get("forecast_hours") is not None:
            forecast_hours = int(float(_start_doc(folder)["forecast_hours"]))
    if forecast_hours is None:
        forecast_hours = max(by_hour)
    run_id = run_id or t0.strftime("%Y%m%d%H")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise GlobeStoreError(f"--run-id {run_id!r}: letters, digits, '_' and '-' only")
    out.mkdir(parents=True, exist_ok=True)
    (out / STATE_DIR).mkdir(exist_ok=True)
    log = open(out / STATE_DIR / "globe-store.log", "a", encoding="utf-8")
    started = time.monotonic()
    tail = ["--threads", str(threads)] if threads else []
    done: dict[int, dict] = {}
    failed: dict[int, str] = {}
    kept: list[int] = []
    print(f"GLOBE-STORE {folder}: {route} route, {len(by_hour)} frames, start {stamp}, vertical grid {zg} ({zg_why}), "
          f"static {st}" + (f", limited area {box}" if box else ""), flush=True)
    try:
        if not list(out.glob("mesh-*.rwm")) or not (out / "run.json").is_file():
            first = by_hour[min(by_hour)]
            command = [writer, "mesh", "--run-dir", out, "--run", run_id, "--name", name or f"Run {run_id}",
                       "--frame", first, "--start", stamp, "--static", st, "--zgrid", zg,
                       "--hours", str(forecast_hours)]
            if box:
                command += ["--limited-area", box]
            if top_level is not None:
                command += ["--top-level", str(top_level)]
            rc, text, _wall, _peak = _run(command + tail, log)
            if rc != 0:
                raise GlobeStoreError(f"rw_mpas_store mesh failed: {text.strip()[-400:]}")
            for line in text.splitlines():
                if line.startswith("STORE_MESH"):
                    print(line, flush=True)
        if not _manifest(out).get("spacing_km"):
            rc, text, _wall, _peak = _run([writer, "spacing", "--run-dir", out, "--static", st], log)
            if rc != 0:
                raise GlobeStoreError(f"rw_mpas_store spacing failed: {text.strip()[-400:]}")
        for hour, frame in sorted(by_hour.items()):
            listed = (_manifest(out).get("hours") or {}).get(str(hour)) or {}
            # Kept only when this door read that very file back before: an hour whose read-back failed is redone.
            if (not again and listed.get("file") and (out / listed["file"]).is_file()
                    and _checked(out).get(str(hour)) == listed["file"]):
                kept.append(hour)
                continue
            command = [writer, "hour", "--run-dir", out, "--history", frame, "--start", stamp, "--static", st]
            if not require_mark:
                command.append("--no-mark-ok")
            rc, text, wall, peak = _run(command + tail, log)
            line = next((l for l in text.splitlines() if l.startswith("STORE_HOUR")), None)
            if rc != 0 or line is None:
                failed[hour] = text.strip()[-400:] or f"rw_mpas_store hour exit {rc}"
                continue
            row = _fields(line)
            entry = (_manifest(out).get("hours") or {}).get(str(hour)) or {}
            hour_file = out / entry.get("file", row.get("file", ""))
            if not hour_file.is_file():
                hour_file = Path(row.get("file", ""))
            rc, vtext, _w, _p = _run([packer, "validate", hour_file, "--deep", "--cross"], log)
            (out / VALIDATE_DIR).mkdir(exist_ok=True)
            (out / VALIDATE_DIR / f"{hour:03d}.json").write_text(vtext, encoding="utf-8")
            if rc != 0:
                failed[hour] = f"rw_store_mesh validate --deep --cross failed: {vtext.strip()[-300:]}"
                continue
            result = {"file": str(hour_file.relative_to(out)) if hour_file.is_relative_to(out) else str(hour_file),
                      "bytes": hour_file.stat().st_size, "wall_s": float(row.get("wall_s", wall)),
                      "rss_gb": float(row.get("rss_gb", peak / 1048576.0)), "peak_rss_kb": peak}
            if check:
                rc, ctext, _w, _p = _run([writer, "check", "--run-dir", out, "--hour", str(hour), "--history", frame]
                                         + tail, log)
                last = next((l for l in reversed(ctext.splitlines()) if l.startswith("STORE_CHECK_DONE")), "")
                result["check"] = _fields(last)
                if rc != 0:
                    failed[hour] = f"rw_mpas_store check: {last or ctext.strip()[-300:]}"
                    continue
            # An hour redone writes a new name; once the new file is checked, the older files of that hour go
            # (run.json names only the new one), as the kit does.
            for old in out.glob(f"hours/{hour:03d}-*.rwm"):
                if old != hour_file:
                    old.unlink()
            _mark_checked(out, hour, result["file"])
            done[hour] = result
            print(f"GLOBE-STORE hour {hour}: {result['file']} {result['bytes']} bytes, writer {result['wall_s']:.1f} s, "
                  f"peak {result['rss_gb']:.2f} GB" + (f", check misses {result['check'].get('misses')}"
                                                       if check else ""), flush=True)
        manifest = _manifest(out)
        checked = _checked(out)
        if previews:
            previewed, previews_failed = _write_previews(out, previewer, manifest, checked, failed, log)
    finally:
        log.close()
    manifest = _manifest(out)
    # Whole: listed in run.json and read back by this door, that very file. A listed hour whose read-back failed
    # is not whole (run.json still names it; the next run redoes it).
    checked = _checked(out)
    whole = sorted(int(h) for h, e in (manifest.get("hours") or {}).items()
                   if checked.get(h) == e.get("file") and int(h) not in failed)
    extra = {"previewed": previewed, "previews_failed": previews_failed} if previews else {}
    return {**extra, "out": str(out), "route": route, "run": manifest.get("run", run_id), "hours_done": sorted(done),
            "hours_kept": kept, "hours_whole": whole, "failed": failed, "rows": len(manifest.get("fields") or []),
            "bytes": sum(p.stat().st_size for p in out.glob("hours/*.rwm")) + sum(
                p.stat().st_size for p in out.glob("mesh-*.rwm")),
            "spacing_km": manifest.get("spacing_km"), "limited_area": box, "vertical_grid": str(zg),
            "static": str(st), "per_hour": done, "seconds": round(time.monotonic() - started, 1)}


def summary_line(s: dict) -> str:
    return (f"GLOBE-STORE {s['out']}/run.json: {len(s['hours_whole'])} hours whole ({s['route']} route), "
            f"{s['rows']} rows an hour, {s['bytes']} bytes, {s['seconds']} s"
            + (f"; failed hours {sorted(s['failed'])}" if s["failed"] else "")
            + (f"; previews for {len(s['previewed'])} hours" if s.get("previewed") else "")
            + (f"; previews FAILED: {s['previews_failed']}" if s.get("previews_failed") else ""))


def run_globe_store(args) -> int:
    s = write_store(args.run, args.out, hours=args.hours, start=args.simulation_start, run_id=args.run_id,
                    name=args.name, static=args.static, mesh=args.mesh, zgrid=args.zgrid, init=args.init,
                    limited_area=args.limited_area, forecast_hours=args.forecast_hours, top_level=args.top_level,
                    threads=args.cpu_threads, store_exe=args.store_exe, mesh_exe=args.store_mesh_exe,
                    require_mark=not args.no_durable_marks, again=args.again, check=args.check,
                    previews=args.previews, preview_exe=args.store_preview_exe)
    for hour, why in sorted(s["failed"].items()):
        print(f"GLOBE-STORE hour {hour} FAILED: {why}", flush=True)
    print(summary_line(s), flush=True)
    return 0 if not s["failed"] and s["hours_whole"] and not s.get("previews_failed") else 1


def add_globe_store_parser(commands) -> None:
    parser = commands.add_parser(
        "globe-store",
        help="experimental: write a finished hex run's globe store (every field in a frame, every level and hour, "
             "rw-store's native-mesh layout, the store the globe page reads) with the engine's own writer")
    parser.add_argument("run", metavar="RUN", help="the forecast folder (its history frames), or the run folder a "
                                                   "door wrote (frames under RUN/forecast)")
    parser.add_argument("--out", required=True, metavar="STORE_DIR",
                        help="the store folder: run.json, mesh-*.rwm, hours/*.rwm (validate/ beside, not for upload)")
    parser.add_argument("--hours", default="all", help="hours: all, 6, 0-12, f006,f012 (default all)")
    parser.add_argument("--simulation-start", default=None, metavar="YYYY-MM-DD_HH:MM:SS",
                        help="the run's start (default: its receipt's, else its first frame)")
    parser.add_argument("--run-id", default=None, help="the run's id in run.json (default the start as YYYYMMDDHH)")
    parser.add_argument("--name", default=None, help="the run's caption in run.json (default 'Run <id>')")
    parser.add_argument("--forecast-hours", type=int, default=None,
                        help="the forecast's length, when no receipt states it (default: its receipt, else the last "
                             "frame's hour)")
    parser.add_argument("--top-level", type=int, default=None, help="the level the page opens on")
    parser.add_argument("--limited-area", default="auto", metavar="auto|none|S,W,N,E",
                        help="a limited-area run's box in degrees; auto (default) reads it from a mesh with boundary "
                             "rings (bdyMaskCell), none for a global run")
    parser.add_argument("--init", default=None, metavar="FILE",
                        help="the init the run started from, for its level heights and terrain (default: the run's "
                             "meta/zgrid.nc, else on the MPAS route the init its receipt names)")
    parser.add_argument("--zgrid", default=None, metavar="FILE", help="a file holding the run's zgrid and ter")
    parser.add_argument("--static", default=None, metavar="FILE",
                        help="the mesh's static file (geometry and land mask; default the run's own)")
    parser.add_argument("--mesh", default=None, metavar="FILE", help="the mesh's grid file, when no static file is "
                                                                    "found")
    parser.add_argument("--cpu-threads", type=int, default=None, help="the writer's threads (default every core)")
    parser.add_argument("--check", action="store_true",
                        help="also check every hour file against its frame (rw_mpas_store check: every field, level "
                             "and cell within half its step)")
    parser.add_argument("--previews", action="store_true",
                        help="experimental: also write the store's low-detail level (rw_store_preview) into "
                             "STORE_DIR/previews for every whole hour without one, and check it, so the page draws a "
                             "whole-Earth first picture before the whole map is read")
    parser.add_argument("--again", action="store_true", help="write again hours run.json already lists")
    parser.add_argument("--no-durable-marks", action="store_true",
                        help="take frames with no durable mark (a finished run written without them)")
    parser.add_argument("--store-exe", default=None, metavar="FILE", help="rw_mpas_store (default: the bundled one)")
    parser.add_argument("--store-mesh-exe", default=None, metavar="FILE",
                        help="rw_store_mesh (default: the bundled one)")
    parser.add_argument("--store-preview-exe", default=None, metavar="FILE",
                        help="rw_store_preview, for --previews (default: the bundled one)")
    parser.set_defaults(handler=sr._guarded(run_globe_store))
