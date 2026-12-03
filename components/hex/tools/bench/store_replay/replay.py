"""store_replay: one real hour of a hex run kept into its store and drawn into globe tiles, on processors and the
disk only, every tool call timed from its own output; then a hash of every store hour file and tile file.

  replay.py --row g60|mesh|l127 --engine-bin DIR --hex-tree DIR --work DIR [--threads 16[,8,...]] [--label NAME]
            [--follow] [--hex-args "..."] [--route frame|keep] [--keep] [--guard-gib 8] [--python PY]

One results row (schema store-replay.v1) per run is appended to WORK/results.jsonl; WORK/<label>/<row>-t<T>/ holds
the calls (arguments, stamped output, /usr/bin/time of each), the hash table (hashes.json) and the hex command's own
output. The store and the tile folder are deleted after their hashes are written (--keep keeps them).

Stages, per forecast hour (each read from the tools' own stamped lines and /usr/bin/time, never estimated):
  start-up  the run's start to its first keep tool call (Python start, the store's view plan, cells.wcc, drawing)
  convert   rw_mpas_convert, every view (first start to last end); import: rw_wrfbatch --save-import, every view
  keep      the hour's first convert start to its last import end (or rw_wrfbatch keep-hour, when the route has it)
  draw      rw_wrfbatch --from-import with RW_OUTPUTS=tiles, every view; pack: rw_wxtiles pack
  hour      keep + draw + pack, as a finished run takes them one after another
ECAPE is its own row: the seconds of every ECAPE-family diagnostic the importer stamped, and whether any keep tool
was given --heavy. On a default run it must read 0 and no.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

SCHEMA = "store-replay.v1"
HERE = Path(__file__).resolve().parent
TOOLS = ("rw_mpas_convert", "rw_wrfbatch", "rw_wxtiles", "rw_mpas_keepplan")
#: The globe basemap folder the tile draw is given (WOOF_HEX_BENCH_BASEMAP; the shipped tree names no host path).
BASEMAP = os.environ.get("WOOF_HEX_BENCH_BASEMAP") or None
#: The ECAPE family, as the importer names its diagnostics and products (rw-wrfbatch's Heavy group).
ECAPE = re.compile(r"ecape|ncape|ecin", re.I)
DURABLE_SUFFIX = ".durable.json"
DURABLE_PROTOCOL = ".history-durable-v1"
FORECAST_ENDED = "store-forecast-ended.json"
RECEIPTS = ("forecast-start.json", "native-physics-request.json", "native-physics-receipt.json")


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load1() -> float:
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except OSError:
        return float("nan")


def mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


def hour_files(src: Path, stamp: str) -> tuple[list[Path], list[Path]]:
    """The frame of one hour in ``src``: (its data files, its durable marks)."""

    data, marks = [], []
    for path in sorted(src.iterdir()):
        if stamp not in path.name:
            continue
        (marks if path.name.endswith(DURABLE_SUFFIX) else data).append(path)
    if not any(p.name.endswith(".nc") and "history" in p.name for p in data):
        raise SystemExit(f"store_replay: no history frame {stamp} in {src}")
    return data, marks


def link(paths: list[Path], into: Path) -> None:
    for path in paths:
        target = into / path.name
        if not target.exists():
            os.symlink(path, target)


def hour_of_stamp(stamp: str, start: str) -> int:
    t = _dt.datetime.strptime(stamp.replace("_", " ").replace(".", ":"), "%Y-%m-%d %H:%M:%S")
    s = _dt.datetime.strptime(start.replace("_", " "), "%Y-%m-%d %H:%M:%S")
    return int(round((t - s).total_seconds() / 3600.0))


def read_time(path: Path) -> dict:
    out = {}
    try:
        for kv in path.read_text().split():
            if "=" in kv:
                key, value = kv.split("=", 1)
                out[key] = value
    except OSError:
        pass
    return out


def calls(log: Path, start: str) -> list[dict]:
    """Every tool call of a run, with its kind, view, forecast hour, wall, CPU, peak memory and bytes written."""

    rows = []
    tsv = log / "calls.tsv"
    if not tsv.is_file():
        return rows
    for line in tsv.read_text().splitlines():
        cid, tool, t0, t1, rc = line.split("\t")
        base = log / "calls" / f"{cid}.{tool}"
        args = Path(f"{base}.args").read_text().split("\n")
        env = dict(l.split("=", 1) for l in Path(f"{base}.env").read_text().splitlines() if "=" in l) \
            if Path(f"{base}.env").is_file() else {}
        tm = read_time(Path(f"{base}.time"))
        kind, view, hour = tool, None, None
        joined = " ".join(args)
        if tool == "rw_mpas_convert":
            kind = "convert"
            m = re.search(r"history\.(\d{4}-\d\d-\d\d_\d\d\.\d\d\.\d\d)\.nc", joined)
            hour = hour_of_stamp(m.group(1), start) if m else None
            m = re.search(r"/\.work/([A-Za-z0-9p_-]+?)-f(\d{3})", joined)
            if m:
                view = m.group(1)
            if "--views" in args:
                view = "all"
        elif tool == "rw_mpas_keepplan":
            kind = "keepplan"
        elif tool == "rw_wrfbatch":
            if args and args[0] == "keep-hour":
                kind = "keep-hour"
                hour = int(args[args.index("--hour") + 1]) if "--hour" in args else None
                view = "all"
            elif "--save-import" in args:
                kind = "import"
                m = re.search(r"wrfout_d01_(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)_(\d\d)", joined)
                if m:
                    hour = hour_of_stamp(f"{m.group(1)}_{m.group(2)}.{m.group(3)}.{m.group(4)}", start)
                m = re.search(r"/store/([^/\s]+)$", args[args.index("--store-root") + 1]) if "--store-root" in args else None
                view = m.group(1) if m else None
            elif "--from-import" in args and env.get("RW_OUTPUTS") == "tiles":
                kind = "draw"
                m = re.search(r"/lanes/f(\d{3})", env.get("RW_TILES_DIR", ""))
                hour = int(m.group(1)) if m else None
                view = (env.get("RW_TILES_DOMAIN") or ":").split(":")[0]
            else:
                kind = "list"
        elif tool == "rw_wxtiles":
            kind = "pack" if args and args[0] == "pack" else "wxtiles"
            m = re.search(r"/lanes/f(\d{3})", joined)
            hour = int(m.group(1)) if m else None
        user, sys_ = float(tm.get("user", 0) or 0), float(tm.get("sys", 0) or 0)
        rows.append({"id": cid, "tool": tool, "kind": kind, "view": view, "hour": hour, "rc": int(rc),
                     "t0": float(t0), "t1": float(t1), "wall": round(float(t1) - float(t0), 3),
                     "cpu": round(user + sys_, 2), "sys": sys_,
                     "rss_gb": round(int(tm.get("maxrss_kb", 0) or 0) / 1048576, 3),
                     "written_gb": round(int(tm.get("fs_out", 0) or 0) * 512 / 1e9, 3),
                     "heavy": "--heavy" in args, "base": str(base)})
    rows.sort(key=lambda r: r["t0"])
    return rows


def ecape_seconds(rows: list[dict]) -> dict:
    """The ECAPE family's seconds in every keep call, from the importer's stamped diagnostic lines: each
    diagnostic of its serial loop lasts until the next stamped line."""

    total, named = 0.0, {}
    for row in rows:
        if row["kind"] not in ("import", "keep-hour"):
            continue
        out = Path(row["base"] + ".out")
        if not out.is_file():
            continue
        stamped = []
        for line in out.read_text(errors="replace").splitlines():
            t, _, text = line.partition("\t")
            try:
                stamped.append((float(t), text))
            except ValueError:
                continue
        for k, (t, text) in enumerate(stamped):
            m = re.search(r"Computing WRF diagnostic \d+/\d+: (\S+)", text)
            name = m.group(1) if m else ("shared heavy (ECAPE) recipe grids" if "shared heavy (ECAPE)" in text else None)
            if name is None or not ECAPE.search(name + (" ecape" if "ECAPE" in text else "")):
                continue
            nxt = stamped[k + 1][0] if k + 1 < len(stamped) else row["t1"]
            seconds = max(0.0, nxt - t)
            total += seconds
            named[name] = round(named.get(name, 0.0) + seconds, 2)
    return {"seconds": round(total, 2), "by_name": named,
            "heavy_flag_given": any(r["heavy"] for r in rows if r["kind"] in ("import", "keep-hour", "draw"))}


def keep_timing(rows: list[dict]) -> list[dict]:
    """The importer's own stage lines (I2: ``KEEP_TIMING stage=<name> wall_s=<x> cpu_s=<y> rss_gb=<z>``), as printed."""

    out = []
    for row in rows:
        if row["kind"] not in ("import", "keep-hour"):
            continue
        path = Path(row["base"] + ".out")
        for line in path.read_text(errors="replace").splitlines() if path.is_file() else []:
            text = line.partition("\t")[2]
            if text.startswith("KEEP_TIMING"):
                fields = dict(kv.split("=", 1) for kv in text.split()[1:] if "=" in kv)
                out.append({"view": row["view"], "hour": row["hour"], **fields})
    return out


def span(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    return {"wall": round(max(r["t1"] for r in rows) - min(r["t0"] for r in rows), 2),
            "cpu": round(sum(r["cpu"] for r in rows), 1), "calls": len(rows),
            "rss_gb_max": round(max(r["rss_gb"] for r in rows), 2),
            "written_gb": round(sum(r["written_gb"] for r in rows), 3),
            "rc_nonzero": sum(1 for r in rows if r["rc"] != 0)}


def stages_by_hour(rows: list[dict], t_run: float) -> tuple[dict, dict]:
    keep_kinds = ("convert", "import", "keep-hour")
    first_keep = min((r["t0"] for r in rows if r["kind"] in keep_kinds + ("keepplan",)), default=None)
    startup = {"wall": round(first_keep - t_run, 2) if first_keep else None,
               "keepplan": span([r for r in rows if r["kind"] == "keepplan"])}
    hours: dict[int, dict] = {}
    for h in sorted({r["hour"] for r in rows if r["hour"] is not None}):
        mine = [r for r in rows if r["hour"] == h]
        st = {k: span([r for r in mine if r["kind"] == k]) for k in ("convert", "import", "keep-hour", "draw", "pack")}
        st = {k: v for k, v in st.items() if v}
        st["keep"] = span([r for r in mine if r["kind"] in keep_kinds])
        tiles = [r for r in mine if r["kind"] in ("draw", "pack")]
        st["tiles"] = span(tiles)
        hour_wall = sum((st.get(k) or {}).get("wall") or 0.0 for k in ("keep", "draw", "pack"))
        st["hour"] = {"wall": round(hour_wall, 2), "cpu": round(sum(r["cpu"] for r in mine), 1),
                      "rss_gb_max": round(max(r["rss_gb"] for r in mine), 2),
                      "written_gb": round(sum(r["written_gb"] for r in mine), 3)}
        st["views"] = sorted({r["view"] for r in mine if r["view"] and r["kind"] in keep_kinds})
        hours[h] = st
    return startup, hours


def hash_table(store: Path | None, tiles: Path) -> dict:
    """sha256 of every store hour file (fNNN.rws, the planes the store holds) and cell file, and of every tile file
    the page reads (planes, marks, style, products, cells.wcc), plus the manifest's planes and products as parsed
    JSON (its times are left out). Also the tile folder's bytes as listed and as on disk (hard links count once)."""

    table: dict[str, str] = {}
    if store is not None and store.is_dir():
        for path in sorted(store.rglob("*")):
            if path.is_file() and (path.suffix == ".rws" or path.name == "cells.wcc"):
                table["store/" + str(path.relative_to(store))] = sha256(path)
    logical = disk = 0
    seen = set()
    linked = 0
    if tiles.is_dir():
        for path in sorted(tiles.rglob("*")):
            rel = path.relative_to(tiles)
            if not path.is_file() or rel.parts[0] in (".tiles", "hours") or rel.name == "manifest.json":
                continue
            table["tiles/" + str(rel)] = sha256(path)
            st = path.stat()
            logical += st.st_size
            if st.st_nlink > 1:
                linked += 1
            if (st.st_dev, st.st_ino) not in seen:
                seen.add((st.st_dev, st.st_ino))
                disk += st.st_size
        manifest = tiles / "manifest.json"
        if manifest.is_file():
            doc = json.loads(manifest.read_text())
            for key in ("planes", "products"):
                table[f"tiles/manifest.json#{key}"] = hashlib.sha256(
                    json.dumps(doc.get(key), sort_keys=True).encode()).hexdigest()
    return {"files": table, "tile_bytes_listed": logical, "tile_bytes_on_disk": disk, "tile_files_linked": linked}


def tool_shas(engine_bin: Path) -> dict:
    return {t: sha256(engine_bin / t) for t in TOOLS if (engine_bin / t).is_file()}


def git_rev(tree: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(tree), "rev-parse", "--short=9", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tiles_only(a, row_name: str, row: dict, threads: int) -> dict:
    """The tile stage alone, from a store kept earlier (the row's 'store', read only): draw and pack its hours."""

    out = Path(a.work) / a.label / f"{row_name}-t{threads}-tiles"
    if out.exists():
        shutil.rmtree(out)
    log, tiles, wrap = out / "log", out / "tiles", out / "wrap"
    log.mkdir(parents=True)
    wrap.mkdir()
    engine_bin = Path(a.engine_bin).resolve()
    for tool in TOOLS:
        if (engine_bin / tool).is_file():
            shutil.copyfile(HERE / "wrap.sh", wrap / tool)
            os.chmod(wrap / tool, 0o755)
    store = Path(a.store or row["store"])
    index = json.loads((store / "index.json").read_text())
    py = a.python or sys.executable
    command = [py, "-m", "woof.hex.cli", "tiles", str(store), "--out", str(tiles), "--hours", a.hours or row.get("store_hours", "all"),
               "--renderer-exe", str(wrap / "rw_wrfbatch"), "--tiles-exe", str(wrap / "rw_wxtiles"),
               "--basemap-dir", a.basemap, "--cpu-threads", str(threads)] + shlex.split(a.hex_args or "")
    env = dict(os.environ, SR_REAL=str(engine_bin), SR_LOG=str(log), PYTHONPATH=str(Path(a.hex_tree) / "src"),
               WOOF_HEX_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="", WOOF_HEX_NO_PROGRESS_BAR="1")
    full = ["/usr/bin/time", "-o", str(log / "tiles.time"), "-f",
            "wall=%e user=%U sys=%S maxrss_kb=%M fs_in=%I fs_out=%O cpu=%P"]
    if a.nice:
        full += ["nice", "-n", str(a.nice)]
    full += command
    (out / "command.txt").write_text(shlex.join(full) + "\n")
    loads = [load1()]
    t_run = time.time()
    with open(log / "tiles.out", "w") as stdout:
        rc = subprocess.run(full, stdout=stdout, stderr=subprocess.STDOUT, env=env, cwd=str(out)).returncode
    t_end = time.time()
    loads.append(load1())
    rows = calls(log, index.get("simulation_start") or row["start"])
    _, hours = stages_by_hour(rows, t_run)
    hashes = hash_table(None, tiles)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1, sort_keys=True))
    (out / "calls-summary.json").write_text(json.dumps(rows, indent=1))
    packs = {}
    for p in sorted((tiles / ".tiles" / "log").glob("pack-f*.log")) if (tiles / ".tiles" / "log").is_dir() else []:
        packs[p.stem] = [l for l in p.read_text(errors="replace").splitlines() if l.startswith("PACKED")]
    result = {
        "schema": SCHEMA, "row": row_name, "what": row["what"] + " (tiles from the kept store)", "label": a.label,
        "mode": "tiles", "route": "-", "threads": threads, "hex_args": a.hex_args or "", "host": socket.gethostname(),
        "started_utc": utc(), "rc": rc, "guard": None, "load": {"before": loads[0], "after": loads[-1],
                                                                "max": max(loads)},
        "wall_total": round(t_end - t_run, 2), "engine_bin": str(engine_bin), "tools": tool_shas(engine_bin),
        "hex_tree": str(Path(a.hex_tree).resolve()), "hex_rev": git_rev(Path(a.hex_tree)), "startup": {},
        "hours": {str(h): v for h, v in hours.items()}, "cpu_seconds": round(sum(r["cpu"] for r in rows), 1),
        "rss_gb_max": round(max((r["rss_gb"] for r in rows), default=0.0), 2),
        "written_gb": round(sum(r["written_gb"] for r in rows), 3), "ecape": ecape_seconds(rows),
        "failed_calls": [f"{r['kind']} {r['view']} f{r['hour']}: rc {r['rc']}" for r in rows if r["rc"] != 0],
        "tile_bytes_listed": hashes["tile_bytes_listed"], "tile_bytes_on_disk": hashes["tile_bytes_on_disk"],
        "tile_files_linked": hashes["tile_files_linked"], "files_hashed": len(hashes["files"]), "packed": packs,
        "store": str(store), "out": str(out),
        "hex_lines": [l for l in (log / "tiles.out").read_text(errors="replace").splitlines()
                      if l.startswith("TILES")][-20:],
    }
    with open(Path(a.work) / "results.jsonl", "a") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
    if not a.keep:
        shutil.rmtree(tiles, ignore_errors=True)
    return result


def run_one(a, row_name: str, row: dict, threads: int) -> dict:
    if a.stage == "tiles":
        return tiles_only(a, row_name, row, threads)
    out = Path(a.work) / a.label / f"{row_name}-t{threads}{'-follow' if a.follow else ''}"
    if out.exists():
        shutil.rmtree(out)
    log = out / "log"
    fc, case, tiles = out / "fc", out / "case", out / "tiles"
    for d in (log, fc):
        d.mkdir(parents=True)
    wrap = out / "wrap"
    wrap.mkdir()
    engine_bin = Path(a.engine_bin).resolve()
    for tool in TOOLS:
        if (engine_bin / tool).is_file():
            shutil.copyfile(HERE / "wrap.sh", wrap / tool)
            os.chmod(wrap / tool, 0o755)
    src = Path(row["src"])
    stamps = row["follow_hours"] if a.follow else [row["hour"]]
    frames = [hour_files(src, s) for s in stamps]
    receipts = [src / name for name in RECEIPTS if (src / name).is_file()]
    done = fc / FORECAST_ENDED
    if a.follow:
        # As the writer does before its first frame: marks are in use from the start, so the keeper keeps an hour
        # at its mark.
        (fc / DURABLE_PROTOCOL).write_text("gpuwm.hex-history-durable/v1\n")
        link([p for p in receipts if p.name != "native-physics-receipt.json"], fc)
    else:
        for data, marks in frames:
            link(data, fc)
            link(marks, fc)
        link(receipts, fc)
    py = a.python or sys.executable
    command = [py, "-m", "woof.hex.cli", "globe", str(fc), "--mesh", row["mesh"], "--init", row["init"],
               "--case", f"sr-{row_name}", "--simulation-start", row["start"], "--store-out", str(case),
               "--out", str(tiles), "--convert-exe", str(wrap / "rw_mpas_convert"),
               "--renderer-exe", str(wrap / "rw_wrfbatch"), "--tiles-exe", str(wrap / "rw_wxtiles"),
               "--basemap-dir", a.basemap, "--cpu-threads", str(threads)]
    if a.route:
        command += ["--keep-route", a.route]
    command += shlex.split(a.hex_args or "")
    if a.follow:
        # The follow's own look intervals (no --poll-seconds): what a user's `globe --follow` waits between looks.
        command += ["--follow", "--forecast-done", str(done),
                    "--until-hour", str(hour_of_stamp(stamps[-1], row["start"]))]
    env = dict(os.environ, SR_REAL=str(engine_bin), SR_LOG=str(log), PYTHONPATH=str(Path(a.hex_tree) / "src"),
               WOOF_HEX_NO_LOCAL_GPU="1", CUDA_VISIBLE_DEVICES="", WOOF_HEX_NO_PROGRESS_BAR="1",
               OMP_NUM_THREADS=str(threads))
    full = ["/usr/bin/time", "-o", str(log / "globe.time"), "-f",
            "wall=%e user=%U sys=%S maxrss_kb=%M fs_in=%I fs_out=%O cpu=%P"]
    if a.nice:
        full += ["nice", "-n", str(a.nice)]
    full += command
    (out / "command.txt").write_text(shlex.join(full) + "\n")
    loads, guard = [load1()], {}
    marks_at: dict[int, float] = {}
    t_run = time.time()
    with open(log / "globe.out", "w") as stdout:
        proc = subprocess.Popen(full, stdout=stdout, stderr=subprocess.STDOUT, env=env, cwd=str(out),
                                start_new_session=True)
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(1.0):
            loads.append(load1())
            free = mem_available_gib()
            if free < a.guard_gib:
                guard.update(at=round(time.time() - t_run, 1), free_gib=round(free, 1))
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                return

    def drop() -> None:
        # The forecast's files at the model's own spacing: the frame, then its durable mark, then the next hour.
        for k, (data, marks) in enumerate(frames):
            if stop.wait(max(0.0, t_run + k * row["step_seconds"] - time.time())):
                return
            link(data, fc)
            link(marks or [], fc)
            if not marks:
                (fc / (next(p for p in data if p.name.endswith(".nc") and "history" in p.name).name
                       + DURABLE_SUFFIX)).write_text("{}")
            marks_at[hour_of_stamp(stamps[k], row["start"])] = time.time()
        link([p for p in receipts if p.name == "native-physics-receipt.json"], fc)
        done.write_text(json.dumps({"rc": 0, "state": "completed", "why": "store_replay dropped every frame"}))

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    dropper = threading.Thread(target=drop, daemon=True) if a.follow else None
    if dropper:
        dropper.start()
    rc = proc.wait()
    t_end = time.time()
    stop.set()
    watcher.join(timeout=5)
    loads.append(load1())
    rows = calls(log, row["start"])
    startup, hours = stages_by_hour(rows, t_run)
    store = case / "store" if (case / "store").is_dir() else None
    hashes = hash_table(store, tiles)
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1, sort_keys=True))
    (out / "calls-summary.json").write_text(json.dumps(rows, indent=1))
    result = {
        "schema": SCHEMA, "row": row_name, "what": row["what"], "label": a.label,
        "mode": "follow" if a.follow else "finished", "route": a.route or "default", "threads": threads,
        "hex_args": a.hex_args or "", "host": socket.gethostname(), "started_utc": utc(), "rc": rc,
        "guard": guard or None, "load": {"before": loads[0], "after": loads[-1], "max": max(loads)},
        "wall_total": round(t_end - t_run, 2), "globe_time": read_time(log / "globe.time"),
        "engine_bin": str(engine_bin), "tools": tool_shas(engine_bin),
        "hex_tree": str(Path(a.hex_tree).resolve()), "hex_rev": git_rev(Path(a.hex_tree)),
        "startup": startup, "hours": {str(h): v for h, v in hours.items()},
        "cpu_seconds": round(sum(r["cpu"] for r in rows), 1),
        "rss_gb_max": round(max((r["rss_gb"] for r in rows), default=0.0), 2),
        "written_gb": round(sum(r["written_gb"] for r in rows), 3),
        "ecape": ecape_seconds(rows), "keep_timing": keep_timing(rows),
        "failed_calls": [f"{r['kind']} {r['view']} f{r['hour']}: rc {r['rc']}" for r in rows if r["rc"] != 0],
        "tile_bytes_listed": hashes["tile_bytes_listed"], "tile_bytes_on_disk": hashes["tile_bytes_on_disk"],
        "tile_files_linked": hashes["tile_files_linked"], "files_hashed": len(hashes["files"]),
        "out": str(out),
    }
    if a.follow:
        lags = {}
        for h, at in sorted(marks_at.items()):
            marker = tiles / "hours" / f"{h:03d}.json"
            if marker.is_file():
                lags[str(h)] = round(marker.stat().st_mtime - at, 1)
        # Per hour, the tile stage alone: from the hour's last import to its first draw (the tile follow's wait),
        # the draws and the pack, and from the last import to the pack's end.
        tile_side = {}
        for h in sorted({r["hour"] for r in rows if r["hour"] is not None}):
            imp = [r for r in rows if r["hour"] == h and r["kind"] in ("import", "keep-hour")]
            drw = [r for r in rows if r["hour"] == h and r["kind"] == "draw"]
            pck = [r for r in rows if r["hour"] == h and r["kind"] == "pack"]
            if imp and drw and pck:
                kept, d0, end = max(r["t1"] for r in imp), min(r["t0"] for r in drw), max(r["t1"] for r in pck)
                tile_side[str(h)] = {"wait": round(d0 - kept, 1), "draw_pack": round(end - d0, 1),
                                     "kept_to_whole": round(end - kept, 1)}
        result["follow"] = {"step_seconds": row["step_seconds"], "lag_seconds": lags,
                            "hours_dropped": len(marks_at), "tile_side": tile_side}
    tail = [l for l in (log / "globe.out").read_text(errors="replace").splitlines()
            if l.startswith(("STORE", "TILES", "GLOBE"))]
    result["hex_lines"] = tail[-40:]
    with open(Path(a.work) / "results.jsonl", "a") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
    if not a.keep:
        for d in (case, tiles, fc):
            shutil.rmtree(d, ignore_errors=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--row", required=True, help="g60, mesh, l127 (rows.json), or several: g60,mesh")
    p.add_argument("--engine-bin", required=True, help="folder holding rw_mpas_convert, rw_wrfbatch, rw_wxtiles")
    p.add_argument("--hex-tree", required=True, help="the hex worktree's tree/ (its src is put first on PYTHONPATH)")
    p.add_argument("--work", required=True)
    p.add_argument("--label", default="run")
    p.add_argument("--threads", default="16", help="one or a list: 4,8,16,24 (the scaling curve)")
    p.add_argument("--follow", action="store_true", help="drop the row's frames at the model's own spacing and "
                                                         "follow them with woof hex globe --follow")
    p.add_argument("--route", default=None, choices=("frame", "keep", "views-all"),
                   help="passed to the hex command as --keep-route (omitted: the hex default)")
    p.add_argument("--hex-args", default="", help="more arguments for woof hex globe, e.g. --record-all")
    p.add_argument("--python", default=None)
    p.add_argument("--basemap", default=BASEMAP)
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--guard-gib", type=float, default=8.0,
                   help="end the run (its own process group) when the host's free memory falls under this")
    p.add_argument("--keep", action="store_true", help="keep the store and the tile folder")
    p.add_argument("--stage", default="all", choices=("all", "tiles"),
                   help="tiles: the tile stage alone, from the row's kept store (read only), --hours of it")
    p.add_argument("--hours", default=None, help="with --stage tiles: the store hours to tile (default the row's)")
    p.add_argument("--store", default=None, help="with --stage tiles: a kept store in place of the row's")
    p.add_argument("--rows-file", default=str(HERE / "rows.json"),
                   help="the rows table (another host's copy of the frames: its own paths)")
    a = p.parse_args(argv)
    rows = json.loads(Path(a.rows_file).read_text())
    if not a.basemap:
        raise SystemExit("store_replay: no basemap: set WOOF_HEX_BENCH_BASEMAP or pass --basemap")
    for name in a.row.split(","):
        if name not in rows or name == "rule":
            raise SystemExit(f"store_replay: no row {name!r} in rows.json")
        rows[name] = {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in rows[name].items()}
        unset = sorted({v for v in rows[name].values() if isinstance(v, str) and "${GPUWM_HEX_BENCH" in v})
        if unset:
            raise SystemExit(f"store_replay: row {name} names {unset[0]}: set GPUWM_HEX_BENCH_DATA and "
                             "GPUWM_HEX_BENCH_DATA2 to the data roots that hold its frames, or pass --rows-file")
        for t in [int(x) for x in a.threads.split(",")]:
            r = run_one(a, name, rows[name], t)
            h = next(iter(r["hours"].values()), {})
            print(f"STORE_REPLAY {name} t{t} rc={r['rc']} hour={(h.get('hour') or {}).get('wall')}s "
                  f"keep={(h.get('keep') or {}).get('wall')}s draw={(h.get('draw') or {}).get('wall')}s "
                  f"pack={(h.get('pack') or {}).get('wall')}s cpu={r['cpu_seconds']} ecape={r['ecape']['seconds']}s "
                  f"guard={r['guard']} -> {r['out']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
