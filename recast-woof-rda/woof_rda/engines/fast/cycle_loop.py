#!/usr/bin/env python3
"""Back-to-back multi-cycle warm-start loop for the fast engine.

Runs cycle 1 (cold start with --cold-window-min), then cycles 2..N with --warm-start,
checks that no /dev/shm scratch is left after each cycle, and writes one JSON receipt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PKG_ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Run consecutive back-to-back warm-start cycles")
    ap.add_argument("--cycles", type=str, required=True, help="Comma-separated UTC ISO cycle times (e.g. 2026-12-06T18:30:00Z,2026-12-06T18:45:00Z,2026-12-06T19:00:00Z,2026-12-06T19:15:00Z)")
    ap.add_argument("--cold-window-min", type=int, default=30, help="Cold window minutes for Cycle 1 (e.g. 30 for 18:30Z from 18:00Z init)")
    ap.add_argument("--profile", choices=("3km", "2km"), default="3km")
    ap.add_argument("--center", type=str, default="33.17,-86.77")
    ap.add_argument("--bounds", type=str, default="-92.2,-81.3,29.5,36.9")
    ap.add_argument("--mesh-receipt", type=Path, required=True)
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--public-label", type=str, default="Rapid-Update Forecast")
    ap.add_argument("--skip-ctrl", action="store_true")
    ap.add_argument("--no-control-maps", action="store_true")
    ap.add_argument("--keep-warm-states", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    cycle_times = [c.strip() for c in args.cycles.split(",") if c.strip()]
    if not cycle_times:
        print("ERROR: no cycle times specified", file=sys.stderr)
        return 3

    # the last cycle's forecast needs the last boundary file: say so now, not after the cycles before it
    from woof_rda.config import load_and_validate_config
    from woof_rda.engines.fast import cycle_driver as driver

    mesh = json.loads(args.mesh_receipt.read_text(encoding="utf-8"))
    hours = float(load_and_validate_config("fast")[0]["cycling"]["forecast_hours"])
    first, final = (dt.datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(dt.timezone.utc) for t in (cycle_times[0], cycle_times[-1]))
    try:
        driver.require_boundary_files(Path(mesh["lbc_dir"]), first - dt.timedelta(minutes=args.cold_window_min), final + dt.timedelta(hours=hours))
    except driver.MissingDataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return driver.EXIT_MISSING_DATA

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    prev_cycle_dir: Path | None = None
    t_loop0 = time.time()

    for idx, t0_iso in enumerate(cycle_times):
        t0_dt = dt.datetime.fromisoformat(t0_iso.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
        cid = f"c_{t0_dt:%Y%m%dT%H%MZ}"
        cdir = args.out_dir / "cycles" / cid
        cmd = [
            sys.executable, "-m", "woof_rda.engines.fast.cycle_driver",
            "--profile", args.profile,
            "--start", t0_iso,
            f"--center={args.center}",
            f"--bounds={args.bounds}",
            "--mesh-receipt", str(args.mesh_receipt),
            "--obs-dir", str(args.obs_dir),
            "--gpus", args.gpus,
            "--public-label", args.public_label,
            "--checkpoint-mode", "warm",
            "--keep-warm-states", str(args.keep_warm_states),
            "--out-dir", str(args.out_dir),
        ]
        if args.skip_ctrl:
            cmd.append("--skip-ctrl")
        if args.no_control_maps:
            cmd.append("--no-control-maps")
        if idx == 0:
            cmd.extend(["--cold-window-min", str(args.cold_window_min)])
        else:
            assert prev_cycle_dir is not None
            cmd.extend(["--warm-start", str(prev_cycle_dir)])

        print(f"\n[loop] === Cycle {idx + 1}/{len(cycle_times)}: {cid} (warm={idx > 0}) ===", flush=True)
        t_c0 = time.time()
        rc = subprocess.call(cmd)
        wall_s = round(time.time() - t_c0, 2)
        shm_left = bool(list(Path("/dev/shm").glob(f"woof_rda_fast_{cid}*")))
        if rc != 0:
            print(f"[loop] Cycle {cid} FAILED rc={rc} (shm_leaked={shm_left})", file=sys.stderr, flush=True)
            return rc

        rec_p = cdir / "cycle_receipt.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.is_file() else {}
        results.append({
            "cycle_index": idx + 1,
            "cycle_id": cid,
            "init_utc": t0_iso,
            "warm_start": idx > 0,
            "warm_start_from": str(prev_cycle_dir) if prev_cycle_dir else None,
            "rc": rc,
            "subprocess_wall_s": wall_s,
            "driver_total_wall_s": rec.get("total_end_to_end_wall_s"),
            "last_radar_in_to_f120_out_s": rec.get("last_radar_volume_in_to_f120_out_s"),
            "stage_wall_table_s": rec.get("stage_wall_table_s"),
            "peak_vram_gib": rec.get("peak_vram_gib"),
            "mrms_files_opened_analysis": rec.get("mrms_files_opened_analysis"),
            "mrms_files_opened_verif_panel_count": len(rec.get("mrms_files_opened_verif_panel", [])),
            "obs_counts": rec.get("obs_counts"),
            "shm_scratch_leaked": shm_left,
            "da_ctrl_2d_nc": rec.get("compact_fields", {}).get("da_ctrl_2d_nc"),
            "ctrl_2d_nc": rec.get("compact_fields", {}).get("ctrl_2d_nc"),
        })
        prev_cycle_dir = cdir

    summary = {
        "schema": "woof-rda-fast-warm-loop/1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cycles": len(results),
        "total_loop_wall_s": round(time.time() - t_loop0, 2),
        "any_shm_leaked": any(r["shm_scratch_leaked"] for r in results),
        "all_analysis_mrms_zero": all(r["mrms_files_opened_analysis"] == [] for r in results),
        "cycles": results,
    }
    out_p = args.out_dir / "warm_4cycle_proof_receipt.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[loop] ALL {len(results)} CYCLES COMPLETE in {summary['total_loop_wall_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
