"""Time a cold/warm forecast pair on a whole-card pool allocation (Linux)."""
import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import select
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from render_benchmarks import validate


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required_env(name):
    try:
        return os.environ[name]
    except KeyError:
        raise ValueError(f"set {name} before starting the benchmark") from None


def revision(name, package, subdir):
    """Verify the runtime Python/CUDA sources against the requested clean checkout."""
    root = Path(required_env(name)).resolve()
    version = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    paths = subprocess.check_output(["git", "-C", root, "ls-files", "-z", "--", subdir]).decode().split("\0")
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ValueError(f"install {package} in this interpreter's forecast environment")
    installed = Path(next(iter(spec.submodule_search_locations)))
    tracked = [Path(f) for f in paths if Path(f).suffix in {".py", ".cu", ".cuh"}]
    if not tracked or subprocess.run(["git", "-C", root, "diff", "--quiet", "HEAD", "--", subdir]).returncode:
        raise ValueError(f"missing or modified source tree for {package}")
    # Wheels may omit development-only modules. All installed tracked runtime sources must match.
    anchors = {"woof": ["__init__.py", "core/gfs_v17_pool_f32.py"],
               "hexcore": ["__init__.py", "cli.py", "turbo_controls.py"]}[package]
    if not all((installed / path).is_file() for path in anchors):
        raise ValueError(f"incomplete {package} installation")
    for path in tracked:
        file = installed / path.relative_to(subdir)
        if file.is_file() and sha(file) != sha(root / path):
            raise ValueError(f"installed {package} differs from {version} at {path}")
    return version


def cli_command(args, work):
    cli = Path(sys.executable).parent / "woof"          # (WOOF) the hex model is its "hex" command
    if not cli.is_file():
        raise ValueError("use the Python interpreter beside the installed woof command")
    if args.km == 3:
        deck = Path(required_env("BENCH_REGIONAL")).resolve()
        inputs = [deck / "mesh_rw" / ("la3km-cull." + s + ".nc") for s in ("grid", "static")]
        inputs += [deck / "hrrrv5" / ("la3km-cull-hrrrv5." + s) for s in ("init.nc", "lbc")]
        if not all(p.exists() for p in inputs):
            raise ValueError("regional deck is missing a grid, static, init or LBC input")
        return [sys.executable, str(cli), "hex", "forecast", "--mesh", "q3.96.59419.n34.00w118.30", "--grid", str(inputs[0]),
                "--static", str(inputs[1]), "--init", str(inputs[2]), "--lbc-dir", str(inputs[3]),
                "--init-source", "GFS 2026-11-30T12", "--start-time", "2026-11-30_12:00:00",
                "--hours", str(args.hours), "--dt", "15", "--radiation-seconds", "900",
                "--history-every-minutes", "60", "--physics-suite", "hrrrv5",
                "--out", str(work / "forecast"), "--scratch", str(work / "scratch"), "--no-products"]
    devices = ",".join(str(i * args.cards // args.ranks) for i in range(args.ranks))
    cmd = [sys.executable, str(cli), "hex", "global", "--row", f"global-{args.km}km", "--cycle", "2024-05-21T00",
           "--hours", str(args.hours), "--devices", devices, "--geog", required_env("BENCH_GEOG"),
           "--history-every-minutes", "60", "--forecast-arg=--physics-suite=gfs_v17",
           "--forecast-arg=--radiation-seconds=3600", "--work-dir", str(work),
           "--skip", "products", "--skip", "export", "--skip", "score"]
    if args.levels == 127:
        cmd += ["--vertical-spec", "gfs-v17-l127"]
    if args.checkpoint:
        cadence = 1 if args.samehost_reference else 3600 // {60:360, 30:180, 15:90}[args.km]
        cmd += [f"--forecast-arg=--checkpoint-hours={args.checkpoint}",
                f"--forecast-arg=--samehost-fingerprint-every={cadence}"]
    if args.samehost_reference:
        cmd.append(f"--forecast-arg=--samehost-reference={args.samehost_reference}")
    return cmd


class OutputEvents:
    """Observe CLOSE_WRITE and atomic rename into the output directory, using a monotonic clock."""
    CREATE_DIR = 0x100
    CLOSE_WRITE = 0x8
    MOVED_FROM = 0x40
    MOVED_TO = 0x80
    IS_DIR = 0x40000000
    OVERFLOW = 0x4000
    EVENT = struct.Struct("iIII")

    def __init__(self, folder, recursive=False):
        self.lib = ctypes.CDLL(None, use_errno=True)
        self.fd = self.lib.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.folder = folder
        self.parent = self.watch(folder.parent, self.CREATE_DIR | self.MOVED_TO)
        self.directories = {}
        self.recursive = recursive
        self.events = []
        self.closed = {}
        self.moves = {}
        self.created = {}

    def watch(self, path, mask):
        watch = self.lib.inotify_add_watch(self.fd, os.fsencode(path), mask)
        if watch < 0:
            raise OSError(ctypes.get_errno(), f"inotify watch {path}")
        return watch

    def add_directory(self, path):
        mask = self.CLOSE_WRITE | self.MOVED_FROM | self.MOVED_TO | self.CREATE_DIR
        self.directories[self.watch(path, mask)] = path
        if self.recursive:
            for child in path.iterdir():
                if child.is_dir():
                    self.add_directory(child)

    def poll(self, timeout, start):
        if not select.select([self.fd], [], [], timeout)[0]:
            return
        data = os.read(self.fd, 65536)
        observed = time.monotonic() - start
        offset = 0
        while offset < len(data):
            wd, mask, cookie, size = self.EVENT.unpack_from(data, offset)
            offset += self.EVENT.size
            name = os.fsdecode(data[offset:offset+size].rstrip(b"\0"))
            offset += size
            if mask & self.OVERFLOW:
                raise ValueError("output event queue overflow")
            if wd == self.parent and name == self.folder.name and mask & self.IS_DIR:
                self.add_directory(self.folder)
            elif wd in self.directories:
                path = self.directories[wd] / name
                if mask & self.IS_DIR:
                    if self.recursive and mask & (self.CREATE_DIR | self.MOVED_TO):
                        self.add_directory(path)
                    continue
                if mask & self.CREATE_DIR:
                    self.closed.pop(path, None)
                    # A hard link publishes a finished file with no close or rename under its new name.
                    self.created[path] = observed
                elif mask & self.MOVED_FROM:
                    self.moves[cookie] = self.closed.pop(path, None)
                elif mask & self.CLOSE_WRITE:
                    self.closed[path] = observed
                elif mask & self.MOVED_TO:
                    # Preserve the close of an atomic writer's temporary file across its rename.
                    self.closed[path] = self.moves.pop(cookie, None)
                if name.endswith(".nc") and mask & (self.CLOSE_WRITE | self.MOVED_TO):
                    self.events.append({"file": str(path.relative_to(self.folder)), "seconds": observed,
                                        "closed_s": self.closed[path],
                                        "event": "published" if mask & self.MOVED_TO else "closed"})

    def settle(self):
        """Add hard-link publications and drop temporary files that no longer exist."""
        seen = {e["file"] for e in self.events}
        for path, observed in self.created.items():
            name = str(path.relative_to(self.folder))
            if name.endswith(".nc") and name not in seen and path.is_file():
                self.events.append({"file": name, "seconds": observed, "closed_s": None, "event": "linked"})
        self.events = sorted((e for e in self.events if (self.folder / e["file"]).is_file()),
                             key=lambda e: e["seconds"])



def read_steps(folder, log):
    stepfile = folder / "step-receipts.jsonl"
    result = {}
    with (stepfile if stepfile.exists() else log).open() as stream:
        for line in stream:
            if line.startswith("{") and (stepfile.exists() or line.startswith('{"step":')):
                entry = json.loads(line)
                if "step" in entry and "seconds" in entry:
                    n, t = entry["step"], entry["seconds"]
                    if n in result or not math.isfinite(t) or t <= 0:
                        raise ValueError("invalid step timing")
                    result[n] = t
    return result


def steady(steps, dt, hours, checkpoint=False):
    count = 3600 // dt
    if set(steps) != set(range(1, hours * count + 1)):
        raise ValueError("incomplete model-step receipt")
    if hours == 1:
        return None
    sums = [sum(steps[i] for i in range(h * count + 1, (h + 1) * count + 1)) for h in range(1, hours)]
    return statistics.median(sums) if checkpoint else statistics.mean(sums)


def telemetry(path, devices, launch, window_s):
    """Require 1 Hz samples on every card from launch to the last output publication.

    launch is the command launch in the sampler's clock; window_s is the last publication in seconds after launch.
    Samples after the window are kept and their longest gap is reported, but they are not required."""
    end = launch + timedelta(seconds=window_s)
    samples = {k: [] for k in devices}
    hardware = {}
    for stamp, uuid, name, total, used in csv.reader(path.read_text().splitlines(), skipinitialspace=True):
        samples[uuid].append((datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f"), int(used)))
        hardware[uuid] = (name, int(total))
    inside, after = 0.0, 0.0
    for values in samples.values():
        if (len(values) < 2 or (values[0][0] - launch).total_seconds() > 3
                or (end - values[-1][0]).total_seconds() > 2.5):
            raise ValueError("incomplete 1 Hz telemetry")
        for a, b in zip(values, values[1:]):
            gap = (b[0] - a[0]).total_seconds()
            if a[0] < end:
                # A gap that starts before the last output leaves part of the window unobserved.
                if not 0 < gap < 3:
                    raise ValueError("incomplete 1 Hz telemetry before the last output")
                inside = max(inside, gap)
            else:
                after = max(after, gap)
    if len(set(hardware.values())) != 1:
        raise ValueError("the benchmark row requires cards of one model and capacity")
    return list(hardware.values())[0], [max(v for _,v in samples[k]) for k in devices], inside, after


def scan(files):
    import netCDF4
    import numpy as np
    nonfinite = 0
    shape = None
    for file in files:
        with netCDF4.Dataset(file) as dataset:
            dataset.set_auto_maskandscale(False)
            if "nCells" in dataset.dimensions and "nVertLevels" in dataset.dimensions:
                current = tuple(len(dataset.dimensions[d]) for d in ("nCells", "nVertLevels"))
                if shape and current != shape:
                    raise ValueError("mesh changed across output files")
                shape = current
            for var in dataset.variables.values():
                if np.dtype(var.dtype).kind != "f":
                    continue
                # Slice along the longest dimension to bound memory even on the 15 km mesh.
                if not var.ndim:
                    nonfinite += int(not np.isfinite(var[...]))
                    continue
                axis = max(range(var.ndim), key=lambda i: var.shape[i])
                width = max(1, (8 << 20) // max(1, var.dtype.itemsize * math.prod(
                    n for i,n in enumerate(var.shape) if i != axis)))
                for start in range(0, var.shape[axis], width):
                    sl = [slice(None)] * var.ndim
                    sl[axis] = slice(start, start + width)
                    arr = var[tuple(sl)]
                    nonfinite += int(arr.size - np.isfinite(arr).sum())
    return shape, nonfinite


def forecast_files(folder, regional):
    return sorted(folder.rglob("*.nc") if regional else folder.glob("*.nc"))


def arm(args, cache, revisions, devices):
    work = args.out / cache
    work.mkdir()
    folder = work / "forecast"
    log, smi = work / "command.log", work / "smi.csv"
    cmd = cli_command(args, work)
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("GPUWM_") and any(t in k for t in (
                "TRACE", "PROFILE", "TIMELINE", "NUMERICS", "STRICT", "EXACT", "FAST", "FP32_POOL", "FWD_SPEED", "WARM_PARENT_INCLUDES")):
            del env[k]
    if any(env.get(k) for k in ("NSYS_PROFILING_SESSION_ID", "CUDA_INJECTION64_PATH", "NVPROF_ID",
                                 "COMPUTE_PROFILE", "CUPTI_INJECTION64_PATH")):
        raise ValueError("run the benchmark outside the profiler")
    if args.km == 3:
        mesh_rows = Path(required_env("BENCH_REGIONAL")) / "mesh_rw/mesh-rows.json"
        if not mesh_rows.is_file():
            raise ValueError("regional deck is missing mesh_rw/mesh-rows.json")
        env["WOOF_HEX_MESH_ROWS"] = str(mesh_rows.resolve())
    cache_root = args.out / "cache"
    if cache == "warm" and not any(f.is_file() for f in cache_root.rglob("*")):
        raise ValueError("the cold run left no kernel cache to reuse")
    for key, sub in [("CUPY_CACHE_DIR","cupy"), ("CUDA_CACHE_PATH","cuda"), ("XDG_CACHE_HOME","xdg"),
                     ("WOOF_HEX_CACHE_ROOT","hex"), ("WOOF_HEX_KERNEL_CACHE_ROOT","hex"),
                     ("WOOF_CACHE_DIR","engine"), ("WOOF_HEX_WARM_PACK_DIR","warm-packs")]:
        env[key] = str(cache_root / sub)
    env["WOOF_HEX_SYSTEM_KERNEL_CACHE"] = ""
    if args.mode == "fast":
        env["GPUWM_FWD_SPEED"] = "1"
    if args.pool32:
        env["WOOF_GFS_V17_FP32_POOL"] = "1"
    bench_env = {k:env[k] for k in ("CUDA_VISIBLE_DEVICES", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH",
                                     "XDG_CACHE_HOME", "WOOF_HEX_CACHE_ROOT", "GPUWM_FWD_SPEED",
                                     "WOOF_GFS_V17_FP32_POOL", "WOOF_HEX_SYSTEM_KERNEL_CACHE", "WOOF_HEX_KERNEL_CACHE_ROOT",
                                     "WOOF_CACHE_DIR", "WOOF_HEX_WARM_PACK_DIR", "WOOF_HEX_GLOBAL_CACHE") if k in env}
    save(work / "command.json", {"argv":cmd, "environment":bench_env, "revisions":revisions})
    events = OutputEvents(folder, recursive=args.km == 3)
    try:
        with log.open("w") as out, smi.open("w") as stream:
            monitor = subprocess.Popen(["nvidia-smi", "-i", ",".join(devices),
                    "--query-gpu=timestamp,uuid,name,memory.total,memory.used",
                    "--format=csv,noheader,nounits", "-l", "1"], stdout=stream)
            try:
                start = time.monotonic()
                launch = datetime.now()
                with subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT) as proc:
                    while proc.poll() is None:
                        events.poll(0.05, start)
                    while select.select([events.fd], [], [], 0)[0]:
                        events.poll(0, start)
                    wall = time.monotonic() - start
                    if monitor.poll() is not None:
                        raise ValueError("telemetry stopped before command completion")
                    if proc.returncode:
                        raise ValueError(f"forecast exited {proc.returncode}, see {log}")
            finally:
                monitor.terminate()
                monitor.wait()
    finally:
        os.close(events.fd)
        events.settle()
        save(work / "file-events.json", events.events)
    record(args, cache, revisions, devices, events.events, wall, launch,
           "command wall from a monotonic clock; launch in the card sampler's clock")


def record(args, cache, revisions, devices, events, wall, launch, clock, kept=True):
    """Turn one invocation's command log, file events and card samples into its measurement."""
    work = args.out / cache
    folder = work / "forecast"
    log, smi = work / "command.log", work / "smi.csv"
    by_file = {e["file"]:e["seconds"] for e in events}
    closes = {e["file"]:e["closed_s"] for e in events}
    if not by_file:
        raise ValueError("incomplete close/publication record")
    if kept:
        files = forecast_files(folder, args.km == 3)
        if set(by_file) != {str(p.relative_to(folder)) for p in files}:
            raise ValueError("incomplete close/publication record")
    dt = {3:15, 60:360, 30:180, 15:90}[args.km]
    regional = args.km == 3
    cycle = datetime(2026,11,30,12) if regional else datetime(2024,5,21)
    history = [("history." if regional else "cuda-history.") +
               (cycle+timedelta(hours=h)).strftime("%Y-%m-%d_%H.%M.%S.nc") for h in range(args.hours+1)]
    if any(f not in by_file for f in history):
        raise ValueError("missing forecast hour")
    steps = read_steps(folder, log)
    includes_io = regional and not steps
    if includes_io:
        rate = (by_file[history[-1]]-by_file[history[1]])/(args.hours-1) if args.hours>1 else None
    else:
        rate = steady(steps, dt, args.hours, bool(args.checkpoint))
    (name, total_mib), peak, gap_inside, gap_after = telemetry(smi, devices, launch, max(by_file.values()))
    cells = {3:59419, 60:163842, 30:655362, 15:2621442}[args.km]
    ident = f"{args.out.name}-{cache}"
    r = dict(id=ident, suite="hrrrv5" if regional else "gfs_v17",
             mesh="q3.96.59419.n34.00w118.30" if regional else f"x1.{cells}", spacing_km=args.km,
             cells=cells, levels=args.levels, step_s=dt, cycle=cycle.strftime("%Y-%m-%dT%H"),
             precision=(("fast mode" if args.mode == "fast" else "suite default") + " (fast numerics)") if regional
                       else ("binary32" if args.mode=="fast" or args.pool32 else "binary64"),
             mode=args.mode, cache=cache, engine_commit=revisions["engine"], hex_commit=revisions["hex"],
             cards=len(devices), ranks=args.ranks, card_name=name, card_memory_gb=round(total_mib * (2**20) / 1e9, 2),
             card_memory_mib=total_mib, forecast_hours=args.hours, first_output_s=min(e["seconds"] for e in events),
             last_output_closed_s=max(closes.values()) if None not in closes.values() else None,
             last_output_published_s=max(by_file.values()), last_output_mtime_s=None, command_wall_s=wall,
             steady_s_per_fh=rate, steady_hours=[2,args.hours] if rate is not None else None,
             statistic=("mean hourly history publication interval" if includes_io else "mean hourly step sum") if rate else None,
             steady_includes_output=includes_io, minutes_per_forecast_day=rate*0.4 if rate is not None else None,
             peak_mib_per_card=peak, nonfinite_count=None, nonfinite_scope=None,
             reservation="RESERVED-CARD", reservation_evidence="Whole-card pool allocation", untraced=True,
             protocol="regional forecast, prepared inputs" if regional else "global door, mesh through forecast",
             telemetry_window="launch to last output publication",
             telemetry_max_gap_in_window_s=gap_inside, telemetry_max_gap_after_window_s=gap_after,
             clock=clock, output_files_kept=kept)
    if args.checkpoint:
        if rate is not None:
            r["statistic"] = "median hourly step sum"
        r["protocol"] = f"checkpoint proof, {args.ranks} ranks, checkpoint every {args.checkpoint} h"
    sources = {"command":work/"command.json", "forecast_log":log, "telemetry":smi,
               "file_events":work/"file-events.json", "reservation":args.out/"reservation.json"}
    if (folder/"step-receipts.jsonl").exists():
        sources["steps"] = folder/"step-receipts.jsonl"
    save(work / "measurement.json", {"run": r, "source_sha256": {k: sha(p) for k,p in sources.items()}})


def finish(out, cache):
    work = out / cache
    evidence = json.loads((work / "measurement.json").read_text())
    r = evidence["run"]
    if r.get("output_files_kept", True):
        files = forecast_files(work / "forecast", r["spacing_km"] == 3)
        shape, bad = scan(files)
        if shape != (r["cells"], r["levels"]):
            raise ValueError(f"unexpected output dimensions {shape}")
        r.update(nonfinite_count=bad, nonfinite_scope=f"{len(files)} forecast files")
    else:
        # The forecast files are gone: no count is claimed.
        bad = 0
        r.update(nonfinite_count=None, nonfinite_scope=None)
    receipt = out / "receipts" / (r["id"] + ".json")
    save(receipt, evidence)
    r.update(receipt=str(receipt.relative_to(out)), receipt_sha256=sha(receipt))
    validate(r, out)
    save(work/"row.json", r)
    if bad:
        raise ValueError(f"{bad} non-finite values in forecast output")
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        "Set BENCH_LEASE to the allocation name, BENCH_POOL to a card-allocation runner (called as RUNNER LEASE --exclusive --cards N --host-mib M --est S -- COMMAND; it exports BENCH_ALLOCATED_CARDS, the cards it granted, and sets BENCH_ALLOCATION_PHASE only for a shared phase), BENCH_GEOG to staged geography, and BENCH_ENGINE_SOURCE / "
        "BENCH_HEX_SOURCE to the installed builds' clean checkouts. WOOF_HEX_GLOBAL_CACHE holds staged global mesh/static. BENCH_REGIONAL contains "
        "mesh_rw/la3km-cull.{grid,static}.nc and hrrrv5/la3km-cull-hrrrv5.{init.nc,lbc}."))
    p.add_argument("--km", type=int, choices=[3,15,30,60], required=True)
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--mode", choices=["default","fast"], required=True)
    p.add_argument("--pool32", action="store_true", help="binary32 GFS state with the master switch off")
    p.add_argument("--levels", type=int)
    p.add_argument("--cards", type=int, default=1)
    p.add_argument("--ranks", type=int)
    p.add_argument("--checkpoint", type=int, help="write a checkpoint at this many forecast hours")
    p.add_argument("--samehost-reference", type=Path, help="compare every boundary with a staged one-rank reference")
    p.add_argument("--host-mib", type=int, required=True, help="peak resident memory of this job in MiB")
    p.add_argument("--minutes", type=int, default=40, help="reservation estimate for both invocations")
    p.add_argument("--out", type=Path, required=True, help="new directory for caches, output and receipts")
    p.add_argument("--evaluate", action="store_true",
                   help="measure the kept records of an earlier invocation in --out again, without running it")
    p.add_argument("--leased", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    a.out = a.out.resolve()
    a.levels = a.levels or (59 if a.km==3 else 55)
    a.ranks = a.cards if a.ranks is None else a.ranks
    if min(a.hours,a.cards,a.ranks,a.host_mib,a.minutes)<1 or a.ranks<a.cards:
        p.error("invalid allocation, duration or rank count")
    if a.km==3 and (a.levels!=59 or a.ranks!=1 or a.pool32 or a.checkpoint or a.samehost_reference):
        p.error("regional row uses one rank, 59 levels and the native physics state")
    if a.km!=3 and a.levels not in (55,127) or a.pool32 and a.mode=="fast":
        p.error("unsupported level or precision selection")
    if a.evaluate:
        return evaluate(p, a)
    if not a.leased:
        runner = required_env("BENCH_POOL")
        if a.samehost_reference:
            a.samehost_reference = a.samehost_reference.resolve(strict=True)
        versions = {"engine":revision("BENCH_ENGINE_SOURCE","woof","woof"),
                    "hex":revision("BENCH_HEX_SOURCE","hexcore","tree/src/hexcore")}
        cli_command(a, a.out / "cold")
        if a.km != 3 and not Path(required_env("WOOF_HEX_GLOBAL_CACHE")).is_dir():
            raise ValueError("stage the global mesh/static cache before the run")
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out/"revisions.json", versions)
        cmd = [runner, required_env("BENCH_LEASE"), "--exclusive", "--cards", str(a.cards),
               "--host-mib", str(a.host_mib), "--est", str(a.minutes*60), "--",
               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--leased"]
        save(a.out/"allocation-request.json", cmd)
        result = subprocess.run(cmd)
        if result.returncode:
            return result.returncode
        # The pool has released the cards. Validate every output on the CPU.
        (a.out / "receipts").mkdir()
        rows = [finish(a.out, cache) for cache in ("cold", "warm")]
        save(a.out / "rows.json", rows)
        return 0
    cards = required_env("BENCH_ALLOCATED_CARDS").split(",")
    visible = required_env("CUDA_VISIBLE_DEVICES").split(",")
    if len(set(cards))!=a.cards or len(set(visible))!=a.cards or "BENCH_ALLOCATION_PHASE" in os.environ:
        raise ValueError("exclusive pool allocation does not match the requested cards")
    if not (a.out/"allocation-request.json").exists():
        raise ValueError("missing parent allocation request")
    ids = subprocess.check_output(["nvidia-smi", "-i", ",".join(visible), "--query-gpu=uuid",
                                   "--format=csv,noheader"], text=True).splitlines()
    if len(set(ids))!=a.cards:
        raise ValueError("cannot resolve the allocated GPU UUIDs")
    packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                if (dist.metadata["Name"] or "").lower().startswith(("woof", "cupy", "nvidia-cuda-runtime"))}
    save(a.out/"reservation.json", {"mode":"exclusive", "cards":cards, "devices":ids,
         "request_sha256":sha(a.out/"allocation-request.json"),
         "python": sys.version, "packages":packages})
    versions = json.loads((a.out / "revisions.json").read_text())
    for cache in ("cold", "warm"):
        arm(a, cache, versions, ids)
    return 0


def evaluate(parser, a):
    """Measure an earlier invocation from its kept records: request, reservation, command log, events, samples.

    The launch and exit times come from the modification times of command.json (written just before launch)
    and file-events.json (written just after exit). Forecast files that were not kept are not scanned."""
    request = json.loads((a.out / "allocation-request.json").read_text())
    original = parser.parse_args(request[request.index("--") + 3:-1])
    original.levels = original.levels or (59 if original.km == 3 else 55)
    original.ranks = original.cards if original.ranks is None else original.ranks
    for key in ("km", "hours", "mode", "pool32", "levels", "cards", "ranks", "checkpoint"):
        if getattr(original, key) != getattr(a, key):
            raise ValueError(f"--{key} differs from the recorded request")
    versions = json.loads((a.out / "revisions.json").read_text())
    devices = json.loads((a.out / "reservation.json").read_text())["devices"]
    done = []
    for cache in ("cold", "warm"):
        work = a.out / cache
        if not (work / "command.json").exists() or (work / "measurement.json").exists():
            continue
        launched = (work / "command.json").stat().st_mtime
        ended = (work / "file-events.json").stat().st_mtime
        launch = datetime.fromtimestamp(launched, timezone.utc).replace(tzinfo=None)
        kept = any(forecast_files(work / "forecast", a.km == 3))
        record(a, cache, versions, devices, json.loads((work / "file-events.json").read_text()),
               ended - launched, launch, "offline evaluation: launch and exit from the modification times of "
               "command.json and file-events.json; card samples in UTC", kept)
        done.append(cache)
    (a.out / "receipts").mkdir(exist_ok=True)
    save(a.out / "rows.json", [finish(a.out, cache) for cache in done])
    return 0


if __name__ == "__main__":
    sys.exit(main())
