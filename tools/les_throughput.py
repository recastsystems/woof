"""How much large-eddy data one card makes: the probe behind THROUGHPUT.md.

Three commands:

``probe``    builds the engine's own idealized large-eddy case
             (``woof.verify.cases.convective_boundary_layer``: doubly
             periodic, 1.5-order TKE closure, boundary-layer scheme off),
             optionally with Thompson microphysics, or Thompson plus
             RRTMGP radiation and the Noah land surface, steps it through
             the production ``woof.core.dycore.step`` and appends one JSON
             line: seconds per step, model seconds per wall second, cells
             per second, peak card memory, how long the host takes to queue
             a step.
``count``    counts the engine kernels launched per step through the
             engine's own launch observer (``woof.core.launch_observer``).
             CuPy's own array operations are not counted.
``summarize`` sums the lines of several probe processes that shared one
             card (``tools/les_throughput_shared_card.sh``): total model
             seconds per wall second and total cells per second per set.

Nothing here is used by a forecast.  Example, one 117 x 117 x 118 run at
120 m with full physics for 15 wall seconds::

    python -m tools.les_throughput probe --nx 117 --nz 118 --physics full \\
        --wall-s 15 --out probe.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import threading
import time

PHYSICS = ("dry", "thompson", "full")


def _case(nx: int, nz: int, dx: float, dt: float, ztop: float,
          physics: str, km_opt: int = 2):
    """The idealized case at the asked shape, with its physics attached."""
    import dataclasses
    import datetime

    import numpy as np

    from woof.verify.cases import convective_boundary_layer as cbl

    surface = "prescribed" if physics == "dry" else "most"
    cfg = cbl.make_config(nx=nx, ny=nx, nz=nz, dx=dx, ztop=ztop, dt=dt,
                          minutes=600.0, km_opt=km_opt, surface=surface)
    if physics != "dry":
        # build() attaches the physics driver itself (water surface).
        cfg = dataclasses.replace(cfg, mp_physics=8)
    state = cbl.build(cfg, seed=1)
    if physics == "full":
        import gc

        import cupy as cp

        from woof.core.physics import initialize_physics
        cfg = dataclasses.replace(
            cfg, ra_lw_physics=4, ra_sw_physics=4, radt=1.0,
            sf_sfclay_physics=1, sf_surface_physics=2, isfflx=1,
            tke_heat_flux=0.0, num_soil_layers=4)
        state.physics = None
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        driver = initialize_physics(
            state, cfg, landmask=1.0, tsk=300.0,
            radiation_start_time=datetime.datetime(2012, 6, 2, 18),
            radiation_latitude=np.full((cfg.ny, cfg.nx), 37.7),
            radiation_longitude=np.full((cfg.ny, cfg.nx), -84.1))
        if state.physics is None:
            state.physics = driver
    return cfg, state


def probe(args) -> dict:
    import cupy as cp

    from woof.core.dycore import stability_report, step

    device = cp.cuda.Device()
    free0, total = cp.cuda.runtime.memGetInfo()
    peak = {"used": total - free0}
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            free, whole = cp.cuda.runtime.memGetInfo()
            peak["used"] = max(peak["used"], whole - free)
            time.sleep(0.05)

    t_start = time.monotonic()
    cfg, state = _case(args.nx, args.nz, args.dx, args.dt, args.ztop,
                       args.physics)
    device.synchronize()
    threading.Thread(target=poll, daemon=True).start()
    t_built = time.monotonic()
    for _ in range(args.warm):
        step(state, cfg)
    device.synchronize()
    t_warm = time.monotonic()
    late = False
    if args.start_at > 0:
        # Processes sharing a card start timing together.
        wait = args.start_at - time.time()
        late = wait < 0
        if wait > 0:
            time.sleep(wait)

    per = []
    t0 = time.perf_counter()
    while True:
        s = time.perf_counter()
        step(state, cfg)
        device.synchronize()
        per.append(time.perf_counter() - s)
        if args.wall_s > 0:
            if time.perf_counter() - t0 >= args.wall_s:
                break
        elif len(per) >= args.steps:
            break
    loop = time.perf_counter() - t0
    n = len(per)

    # Host time to queue one step when the card is not waited on.  The
    # first few steps show it before the launch queue fills.
    queue_times = []
    for _ in range(5):
        s = time.perf_counter()
        step(state, cfg)
        queue_times.append(time.perf_counter() - s)
    device.synchronize()

    report = stability_report(state, cfg)
    stop.set()
    pool = cp.get_default_memory_pool()
    per.sort()
    cells = args.nx * args.nx * args.nz
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    record = {
        "tag": args.tag, "pid": os.getpid(),
        "nx": args.nx, "ny": args.nx, "nz": args.nz, "dx": args.dx,
        "dt": float(cfg.dt), "physics": args.physics,
        "gpuwm_file": sys.modules["woof"].__file__,
        "fwd_speed": os.environ.get("GPUWM_FWD_SPEED", ""),
        "device": props["name"].decode(),
        "multiprocessors": int(props["multiProcessorCount"]),
        "threads_per_multiprocessor": int(
            props["maxThreadsPerMultiProcessor"]),
        "start_late": late,
        "build_s": round(t_built - t_start, 2),
        "warm_s": round(t_warm - t_built, 2),
        "steps_timed": n, "loop_s": round(loop, 3),
        "step_s_median": round(per[n // 2], 5),
        "step_s_mean": round(loop / n, 5),
        "host_queue_s_first_steps": round(min(queue_times), 5),
        "model_s_per_wall_s": round(float(cfg.dt) / (loop / n), 4),
        "cells": cells,
        "cell_steps_per_s": round(cells / (loop / n), 1),
        "device_used_peak_mib": round(peak["used"] / 2**20, 1),
        "device_used_at_start_mib": round((total - free0) / 2**20, 1),
        "pool_total_mib": round(pool.total_bytes() / 2**20, 1),
        "pool_used_mib": round(pool.used_bytes() / 2**20, 1),
        "nan": bool(report["nan"]), "w_max": float(report["w_max"]),
    }
    return record


def count(args) -> dict:
    import woof.core.launch_observer as observer_slot

    counts: collections.Counter = collections.Counter()
    on = {"v": False}

    def observer(phase, kernel, _args, _kwargs):
        if phase == "before" and on["v"]:
            counts[getattr(kernel, "name", "?")] += 1

    # Attached before any kernel handle is fetched, so every engine kernel
    # handed out from here on is seen.
    observer_slot.OBSERVER = observer
    try:
        import cupy as cp

        from woof.core.dycore import step
        cfg, state = _case(args.nx, args.nz, args.dx, args.dt, args.ztop,
                           args.physics)
        for _ in range(3):
            step(state, cfg)
        cp.cuda.Device().synchronize()
        on["v"] = True
        for _ in range(args.steps):
            step(state, cfg)
        cp.cuda.Device().synchronize()
        on["v"] = False
    finally:
        observer_slot.OBSERVER = None
    return {"tag": args.tag, "nx": args.nx, "nz": args.nz,
            "physics": args.physics,
            "engine_launches_per_step": sum(counts.values()) / args.steps,
            "distinct_kernels": len(counts),
            "top": {k: v / args.steps for k, v in counts.most_common(15)}}


_SET_TAG = re.compile(r"(?P<set>.+)-n(?P<n>\d+)-p(?P<p>\d+)$")


def summarize(lines) -> list[dict]:
    """One row per shared-card set from probe lines tagged SET-nN-pI.

    A set whose N processes did not all finish, or whose processes did not
    all start timing together, is reported as such: its sum would
    overstate or understate what the card did.
    """
    sets: "collections.OrderedDict[tuple, list]" = collections.OrderedDict()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        match = _SET_TAG.match(record.get("tag", ""))
        if match is None:
            continue
        key = (match["set"], int(match["n"]))
        sets.setdefault(key, []).append(record)
    rows = []
    for (name, n), records in sets.items():
        rates = [r["model_s_per_wall_s"] for r in records]
        rows.append({
            "set": name, "runs": n, "finished": len(records),
            "complete": len(records) == n,
            "late_starts": sum(1 for r in records if r.get("start_late")),
            "model_s_per_wall_s_each": round(sum(rates) / len(rates), 3),
            "model_s_per_wall_s_total": round(sum(rates), 3),
            "cell_steps_per_s_total": round(
                sum(r["cell_steps_per_s"] for r in records), 1),
        })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.les_throughput",
                                     description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("probe", "count"):
        p = sub.add_parser(name)
        p.add_argument("--nx", type=int, default=117,
                       help="points per side (default 117: 14 km at 120 m)")
        p.add_argument("--nz", type=int, default=118)
        p.add_argument("--dx", type=float, default=120.0)
        p.add_argument("--dt", type=float, default=0.6,
                       help="seconds (default 0.6: 5 s per km of spacing)")
        p.add_argument("--ztop", type=float, default=4000.0)
        p.add_argument("--physics", choices=PHYSICS, default="dry")
        p.add_argument("--tag", default="")
        p.add_argument("--out", required=True)
        if name == "probe":
            p.add_argument("--warm", type=int, default=15)
            p.add_argument("--steps", type=int, default=100)
            p.add_argument("--wall-s", type=float, default=0.0,
                           help="time this many wall seconds instead")
            p.add_argument("--start-at", type=float, default=0.0,
                           help="Unix time at which timing starts")
        else:
            p.add_argument("--steps", type=int, default=5)
    p = sub.add_parser("summarize")
    p.add_argument("jsonl")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        with open(args.jsonl) as fh:
            for row in summarize(fh):
                print(json.dumps(row))
        return 0
    record = probe(args) if args.command == "probe" else count(args)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "top"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
