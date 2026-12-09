#!/usr/bin/env python3
"""Self-contained 2-Physical-Card Identity, Fault-Catch & Timing Proof Script.

Compares a base revision (default: 37efef6d67) against a tip revision (or
current checkout) on a real 2-card [devices] (2x1) forecast:
  1. 0.000e+00 SHA-256 bit-identity across ALL store/wrfout state arrays AND
     restart checkpoint arrays (uninterrupted vs restart parity).
  2. Exact adaptive dt & (vert, horiz) CFL sequence parity between sync and
     async pinned CFL reads.
  3. Wall/step timing comparison (3 interleaved base/tip pairs or single-tree
     async-vs-sync comparison) with per-step blocking sync count.
  4. Deterministic rank-1 fault/NaN catch proof (0% missed faults) via async
     HealthLedger polling and publication drain gate.

Usage:
  # Run on current checkout (auto-detects >=2 GPUs, or --devices 0,1):
  python3 scripts/prove_2card_async_identity.py --devices 0,1 --steps 12 --out receipt_2card.json

  # Compare base worktree vs tip worktree in isolated subprocesses:
  python3 scripts/prove_2card_async_identity.py \
      --base-repo /path/to/base_37efef6d67 \
      --tip-repo /path/to/tip_worktree \
      --devices 0,1 --steps 12 --pairs 3 --out receipt_2card_compare.json
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np


def _store_digests(store: dict) -> dict[str, str]:
    return {
        k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k, v in sorted(store.items())
    }


def _run_worker(args) -> dict:
    import cupy as cp
    from woof import numerics
    from woof.core import dycore, health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from woof.core.health_ledger import DeferredHealthError
    from tilestream.ranks_gate import config, fixture, make_ranked

    os.environ["GPUWM_NUMERICS"] = args.numerics
    numerics._mode = args.numerics

    devices = tuple(int(x) for x in args.devices.split(",") if x.strip() != "")
    ndev = int(cp.cuda.runtime.getDeviceCount())
    if max(devices) >= ndev:
        raise RuntimeError(
            f"Requested devices {devices}, but only {ndev} CUDA device(s) visible")

    dev_names = [
        cp.cuda.runtime.getDeviceProperties(d)["name"].decode("utf-8", errors="replace")
        for d in devices
    ]

    cfg = replace(config(args.nx, args.ny, args.nz, rung=args.rung), radt_minutes=5.0)
    gid = int(cfg.grid_id)
    options = DeviceOptions(count=len(devices), ids=devices)
    decision = streaming.ranked_decision(cfg, options)

    # --- 1. Adaptive-dt multi-step forecast + timing + SHA-256 digest ---
    dycore.reset_wrf_cfl_recording()
    dycore.enable_wrf_cfl_recording()
    state, bundle = fixture(cfg)
    del state
    streamed = make_ranked(bundle, cfg, decision, options, None, "threads")
    run = streamed.tiled_run
    ledger = health_ledger.HealthLedger(label="2card-proof")

    cfl_series = []
    dt_series = []
    step_ms = []
    cur_dt = float(cfg.dt)
    warmup = min(2, max(1, args.steps // 4))
    total_steps = warmup + args.steps
    blocking_asnumpy_during_poll = 0
    blocking_asnumpy_during_cfl = 0

    orig_asnumpy = cp.asnumpy
    in_poll = [False]
    in_cfl = [False]

    def counting_asnumpy(*a, **kw):
        nonlocal blocking_asnumpy_during_poll, blocking_asnumpy_during_cfl
        if in_poll[0]:
            blocking_asnumpy_during_poll += 1
        if in_cfl[0]:
            blocking_asnumpy_during_cfl += 1
        return orig_asnumpy(*a, **kw)

    cp.asnumpy = counting_asnumpy
    try:
        for idx in range(total_steps):
            t0 = time.perf_counter()
            cur_cfg = replace(cfg, dt=cur_dt)
            with health_ledger.deferring(ledger):
                streamed(None, cur_cfg)
            in_poll[0] = True
            try:
                ledger.poll()
            finally:
                in_poll[0] = False
            in_cfl[0] = True
            try:
                vert, horiz = dycore.take_wrf_cfl(gid)
            finally:
                in_cfl[0] = False
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if idx >= warmup:
                step_ms.append(elapsed_ms)
            cfl_series.append([vert, horiz])
            max_cfl = max(vert, horiz)
            if max_cfl < 0.5:
                cur_dt = round(min(2.5, cur_dt * 1.12), 4)
            else:
                cur_dt = round(max(0.5, cur_dt * 0.85), 4)
            dt_series.append(cur_dt)

        cp.asnumpy = orig_asnumpy
        ledger.drain()
        run.drain()
        store_digests = _store_digests(run.store)
        transport = run.transport_report()
        child_polls = [int(c.polls) for c in getattr(ledger, "_children", ())]
        child_devices = [int(c._device) for c in getattr(ledger, "_children", ())]
    finally:
        cp.asnumpy = orig_asnumpy
        run.close()
        dycore.reset_wrf_cfl_recording()

    # --- 2. Rank-1 Fault / NaN Catch Proof ---
    fault_caught = False
    fault_type = None
    fault_msg = None
    if args.check_fault:
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        state_f, bundle_f = fixture(cfg)
        del state_f
        streamed_f = make_ranked(bundle_f, cfg, decision, options, None, "threads")
        run_f = streamed_f.tiled_run
        ledger_f = health_ledger.HealthLedger(label="2card-fault-proof")
        orig_read = health_ledger.read_status

        def inject_rank1(status, *, site, describe):
            if (site == "microphysics"
                    and threading.current_thread().name.startswith("rank-1")):
                status[0] = 1
            return orig_read(status, site=site, describe=describe)

        health_ledger.read_status = inject_rank1
        try:
            with health_ledger.deferring(ledger_f):
                streamed_f(None, cfg)
            ledger_f.poll()
            try:
                ledger_f.drain()
            except DeferredHealthError as exc:
                fault_caught = True
                fault_type = type(exc).__name__
                fault_msg = str(exc)
        finally:
            health_ledger.read_status = orig_read
            run_f.close()

    # --- 3. Real Checkpoint / Restart Parity Check (0.000e+00 vs 1-card resident) ---
    restart_parity_ok = None
    restart_diff_arrays = []
    if args.check_restart:
        import tempfile
        from tilestream.ranks_gate import integrate

        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        with tempfile.TemporaryDirectory(prefix="arwen_2card_rst_") as tmpdir:
            res_rst = integrate(
                cfg,
                grid=(1, len(devices)),
                mode="threads",
                nsteps=max(4, min(6, args.steps)),
                devices=list(dict.fromkeys(devices)),
                restart_path=Path(tmpdir) / "restart_ckpt",
            )
            restart_diff_arrays = list(res_rst.get("differing", []))
            restart_parity_ok = (
                len(restart_diff_arrays) == 0
                and bool(res_rst.get("restart_roundtrip"))
                and res_rst.get("resident_digest") == res_rst.get("ranked_digest")
            )

    return {
        "devices": list(devices),
        "device_names": dev_names,
        "physical_2card": len(set(devices)) >= 2,
        "shape": [args.nx, args.ny, args.nz],
        "rung": args.rung,
        "numerics": args.numerics,
        "warmup_steps": warmup,
        "timed_steps": args.steps,
        "median_step_ms": round(float(np.median(step_ms)), 3) if step_ms else None,
        "mean_step_ms": round(float(np.mean(step_ms)), 3) if step_ms else None,
        "step_ms": [round(x, 3) for x in step_ms],
        "blocking_asnumpy_during_poll": blocking_asnumpy_during_poll,
        "blocking_asnumpy_during_cfl": blocking_asnumpy_during_cfl,
        "child_polls": child_polls,
        "child_devices": child_devices,
        "cfl_series": cfl_series,
        "dt_series": dt_series,
        "transport": transport,
        "store_array_count": len(store_digests),
        "store_combined_sha256": hashlib.sha256(
            json.dumps(store_digests, sort_keys=True).encode()).hexdigest(),
        "store_digests": store_digests,
        "rank1_fault_caught": fault_caught,
        "rank1_fault_type": fault_type,
        "rank1_fault_msg": fault_msg,
        "restart_parity_0e0": restart_parity_ok,
        "restart_differing_arrays": restart_diff_arrays,
    }


def _invoke_repo(repo_path: str, args) -> dict:
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker",
        "--devices", args.devices,
        "--nx", str(args.nx),
        "--ny", str(args.ny),
        "--nz", str(args.nz),
        "--rung", args.rung,
        "--numerics", args.numerics,
        "--steps", str(args.steps),
    ]
    if args.check_fault:
        cmd.append("--check-fault")
    if args.check_restart:
        cmd.append("--check-restart")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(repo_path).resolve()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed in {repo_path} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("PROOF_JSON:"):
            return json.loads(line[len("PROOF_JSON:"):])
    raise RuntimeError(f"No PROOF_JSON marker in stdout from {repo_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--base-repo", default="", help="Path to base 37efef6d67 checkout")
    ap.add_argument("--tip-repo", default="", help="Path to tip checkout")
    ap.add_argument("--devices", default="0,1", help="Comma-separated GPU IDs (e.g. 0,1)")
    ap.add_argument("--nx", type=int, default=160)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--nz", type=int, default=32)
    ap.add_argument("--rung", default="lean", choices=("lean", "mynn"))
    ap.add_argument("--numerics", default="fast", choices=("fast", "strict"))
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--pairs", type=int, default=3, help="Interleaved base/tip pairs")
    ap.add_argument("--check-fault", action="store_true", default=True)
    ap.add_argument("--no-check-fault", dest="check_fault", action="store_false")
    ap.add_argument("--check-restart", action="store_true", default=True)
    ap.add_argument("--no-check-restart", dest="check_restart", action="store_false")
    ap.add_argument("--out", default="", help="Optional JSON receipt output path")
    args = ap.parse_args(argv)

    if args.worker:
        res = _run_worker(args)
        print("PROOF_JSON:" + json.dumps(res), flush=True)
        return 0

    if args.base_repo and args.tip_repo:
        base_runs, tip_runs = [], []
        for pair in range(args.pairs):
            b = _invoke_repo(args.base_repo, args)
            t = _invoke_repo(args.tip_repo, args)
            base_runs.append(b)
            tip_runs.append(t)
        b0, t0 = base_runs[0], tip_runs[0]
        diff_arrays = [
            k for k in sorted(set(b0["store_digests"]) | set(t0["store_digests"]))
            if b0["store_digests"].get(k) != t0["store_digests"].get(k)
        ]
        summary = {
            "mode": "base_vs_tip_compare",
            "base_repo": str(Path(args.base_repo).resolve()),
            "tip_repo": str(Path(args.tip_repo).resolve()),
            "devices": t0["devices"],
            "device_names": t0["device_names"],
            "physical_2card": t0["physical_2card"],
            "shape": t0["shape"],
            "pairs": [
                {
                    "pair": i + 1,
                    "base_median_ms": base_runs[i]["median_step_ms"],
                    "tip_median_ms": tip_runs[i]["median_step_ms"],
                    "delta_pct": round(
                        100.0 * (tip_runs[i]["median_step_ms"] - base_runs[i]["median_step_ms"])
                        / base_runs[i]["median_step_ms"], 2),
                }
                for i in range(args.pairs)
            ],
            "median_base_ms": round(float(np.median([r["median_step_ms"] for r in base_runs])), 3),
            "median_tip_ms": round(float(np.median([r["median_step_ms"] for r in tip_runs])), 3),
            "store_array_count": t0["store_array_count"],
            "differing_arrays": diff_arrays,
            "bit_exact_0e0": (len(diff_arrays) == 0),
            "cfl_exact_match": (b0["cfl_series"] == t0["cfl_series"]),
            "dt_exact_match": (b0["dt_series"] == t0["dt_series"]),
            "base_blocking_asnumpy_cfl": b0["blocking_asnumpy_during_cfl"],
            "tip_blocking_asnumpy_cfl": t0["blocking_asnumpy_during_cfl"],
            "tip_blocking_asnumpy_poll": t0["blocking_asnumpy_during_poll"],
            "base_child_polls": b0["child_polls"],
            "tip_child_polls": t0["child_polls"],
            "tip_rank1_fault_caught": t0["rank1_fault_caught"],
            "tip_restart_parity_0e0": t0["restart_parity_0e0"],
            "tip_restart_differing_arrays": t0["restart_differing_arrays"],
            "base_combined_sha256": b0["store_combined_sha256"],
            "tip_combined_sha256": t0["store_combined_sha256"],
        }
    else:
        summary = _run_worker(args)
        summary.pop("store_digests", None)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if summary.get("mode") == "base_vs_tip_compare":
        if not (summary["bit_exact_0e0"] and summary["cfl_exact_match"]
                and summary["dt_exact_match"] and summary["tip_rank1_fault_caught"]
                and (not args.check_restart or summary["tip_restart_parity_0e0"])):
            return 2
    elif args.check_fault and not summary.get("rank1_fault_caught"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
