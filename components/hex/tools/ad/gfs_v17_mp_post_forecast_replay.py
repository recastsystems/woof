#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The coupled step's forward after the microphysics, replayed on a forecast's own step and set against it.

    python tools/ad/gfs_v17_mp_post_forecast_replay.py --before CHECKPOINT_K --after CHECKPOINT_K1 --json FILE

The two files are the forecast door's checkpoints after two consecutive steps of a gfs_v17 run (``--checkpoint-hours``
at every step's frame).  The GFS host's pool in the later one is the pool after that step's physics, TEMPO and the
host's step after the microphysics; everything that step read is still in it:

* the fields the step only reads (the convective precipitation, the 2 m and 10 m fields, pressure, tracers, ...);
* its own arguments, which it writes into the pool first (the clamped precipitation amounts and the frozen fraction);
* the running fields it updates (accumulations, buckets, hourly extremes) are in the EARLIER checkpoint as they were
  before it.

So the pool the step saw is rebuilt exactly, every field it writes is overwritten with NaN, and the coupled step's
own forward (:meth:`woof.ad.gfs_v17.after_microphysics.AfterMicrophysics.record`: the hand-over of TEMPO's surface
amounts, then the host's method) is run on it.  Every array of the pool is then compared with the later checkpoint,
word for word.  The hand-over is checked on the way: the forecast's amounts are float32 millimetres times 1e-3, the
form the coupled step's hand-over gives.

Exit 0 when no word differs, 3 otherwise.  One card; a developer tool, nothing here ships in the wheel.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np


def host_state(path: Path) -> dict:
    """The GFS host's part of a forecast checkpoint: {arrays, scalars, kdt, dt, step, valid_time}."""
    with open(path, "rb") as fh:
        payload = pickle.load(fh)
    node = payload
    for key in ("backend_state", "seam", "scalars", "gfs_v17_host"):
        if not isinstance(node, dict) or key not in node:
            raise SystemExit(f"{path}: no backend_state/seam/scalars/gfs_v17_host (a one-card gfs_v17 checkpoint is "
                             f"needed; stopped at {key!r})")
        node = node[key]
    return {"arrays": node["arrays"], "scalars": node.get("scalars", {}), "kdt": int(node["kdt"]),
            "dt": float(node["dt"]), "step": payload.get("step"), "valid_time": payload.get("valid_time")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--before", required=True, type=Path, help="the checkpoint after step k")
    ap.add_argument("--after", required=True, type=Path, help="the checkpoint after step k + 1")
    ap.add_argument("--json", required=True, type=Path)
    a = ap.parse_args(argv)
    import cupy as cp
    from woof.ad.gfs_v17 import after_microphysics as AM
    from woof.core import gfs_mp_post as mp_post
    from woof.core import gfs_v17_bind as B

    before, after = host_state(a.before), host_state(a.after)
    if after["kdt"] != before["kdt"] + 1:
        raise SystemExit(f"the checkpoints are steps {before['kdt']} and {after['kdt']}: two consecutive steps are needed")
    n, nm = B.local_to_standard("GFS_MP_generic_post"), B.local_to_standard("maximum_hourly_diagnostics")
    running = [n[k] for k in mp_post.ACC] + [n["cnvprcpb"], n["totprcpb"]] + [nm[k] for k in mp_post.MAX]
    written = ([std for std, _ in AM.LWE] + [n[k] for k in AM.OUT1] + [n[k] for k in mp_post.PRV])
    arguments = dict(AM.LWE)      # pool field -> the argument written there
    arr = after["arrays"]
    missing = [name for name in running + written if name not in arr or name not in before["arrays"]]
    if missing:
        raise SystemExit(f"the checkpoints' host arrays lack {missing}")

    f = {name: cp.asarray(value) for name, value in arr.items()}
    f.update(after["scalars"])
    for name in running:
        f[name] = cp.asarray(before["arrays"][name]).copy()
    # the step's arguments, read back from where it wrote them
    by_arg = {arg: cp.asarray(arr[field], dtype=cp.float64).reshape(-1) for field, arg in arguments.items()}
    ncol = int(by_arg["rain1"].size)
    hand_over = {}
    for arg in ("rain1", "snow0", "graupel0"):
        v = by_arg[arg]
        back = (v * 1.0e3).astype(cp.float32).astype(cp.float64) * 1.0e-3
        hand_over[arg] = {"columns": ncol, "nonzero": int(cp.count_nonzero(v)),
                          "not_float32_millimetres_times_1e-3": int(cp.count_nonzero(back != v))}
    hand_over["ice0_nonzero"] = int(cp.count_nonzero(by_arg["ice0"]))
    surface = {"rain_precip": (by_arg["rain1"] - by_arg["snow0"] - by_arg["graupel0"]) * 1.0e3,
               "ice_liquid_equiv_precip": cp.zeros(ncol, cp.float64),
               "snow_liquid_equiv_precip": by_arg["snow0"] * 1.0e3,
               "graupel_liquid_equiv_precip": by_arg["graupel0"] * 1.0e3,
               "frozen_fraction": by_arg["sr"]}
    formed = AM.host_arguments(surface)
    hand_over["arguments_formed_differ_from_the_forecasts"] = {
        "rain_m": int(cp.count_nonzero(cp.maximum(formed["rain_m"], 0.0) != by_arg["rain1"])),
        "snow_m": int(cp.count_nonzero(cp.maximum(formed["snow_m"], 0.0) != by_arg["snow0"])),
        "graupel_m": int(cp.count_nonzero(cp.maximum(formed["graupel_m"], 0.0) != by_arg["graupel0"])),
        "frozen_fraction": int(cp.count_nonzero(formed["frozen_fraction"] != by_arg["sr"]))}
    # nothing the step writes may survive from the checkpoint
    for name in written:
        if f[name].dtype.kind == "f":
            f[name] = cp.full(f[name].shape, cp.nan, dtype=f[name].dtype)
        else:
            f[name] = cp.full(f[name].shape, -9999, dtype=f[name].dtype)
    AM.AfterMicrophysics().record(f, surface, kdt=after["kdt"], dt=after["dt"], keep=False)

    rows, equal, differ = [], 0, 0
    touched = set(running) | set(written)
    for name, want in sorted(arr.items()):
        got = cp.asnumpy(f[name])
        want = np.asarray(want)
        same = got.shape == want.shape and np.array_equal(got, want, equal_nan=want.dtype.kind == "f")
        if same:
            equal += 1
        else:
            differ += 1
        if name in touched or not same:
            g64, w64 = got.astype(np.float64).reshape(-1), want.astype(np.float64).reshape(-1)
            nd = int(np.count_nonzero(~((g64 == w64) | (np.isnan(g64) & np.isnan(w64))))) if g64.size == w64.size else -1
            scale = float(np.nanmax(np.abs(w64))) if w64.size else 0.0
            rows.append({"field": name, "written_by_the_step": name in touched, "words": int(want.size),
                         "words_differing": nd, "nonzero_in_the_forecast": int(np.count_nonzero(w64)),
                         "largest_difference_of_field_max": (float(np.nanmax(np.abs(g64 - w64))) / scale
                                                             if nd > 0 and scale > 0.0 else 0.0)})
    wrote = [r for r in rows if r["written_by_the_step"]]
    bad = [r for r in rows if r["words_differing"] != 0]
    doc = {"schema": "gpuwm-hex.ad-gfs-v17-mp-post-forecast-replay/v1",
           "before": {"file": str(a.before), "kdt": before["kdt"], "valid_time": before["valid_time"]},
           "after": {"file": str(a.after), "kdt": after["kdt"], "valid_time": after["valid_time"]},
           "dt": after["dt"], "columns": ncol, "hand_over": hand_over,
           "host_arrays_compared": equal + differ, "host_arrays_equal": equal, "host_arrays_differing": differ,
           "fields_the_step_writes": len(wrote), "fields_the_step_writes_equal": sum(1 for r in wrote
                                                                                     if r["words_differing"] == 0),
           "words_the_step_writes": int(sum(r["words"] for r in wrote)),
           "rows": rows, "pass": not bad}
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"forecast step {after['kdt']} ({after['valid_time']}), {ncol:,} columns, dt {after['dt']:g} s: the forecast's "
          f"amounts are float32 millimetres times 1e-3 in all but {hand_over['rain1']['not_float32_millimetres_times_1e-3']} "
          f"/ {hand_over['snow0']['not_float32_millimetres_times_1e-3']} / "
          f"{hand_over['graupel0']['not_float32_millimetres_times_1e-3']} columns (total / snow / graupel; "
          f"{hand_over['rain1']['nonzero']:,} columns with precipitation); the hand-over's arguments differ from the "
          f"forecast's in {hand_over['arguments_formed_differ_from_the_forecasts']} columns", flush=True)
    print(f"replayed: {doc['fields_the_step_writes_equal']} of {len(wrote)} fields the step writes equal the forecast's "
          f"word for word ({doc['words_the_step_writes']:,} words); all host arrays: {equal} of {equal + differ} equal",
          flush=True)
    for r in bad[:40]:
        print(f"  differs: {r['field']}: {r['words_differing']:,} of {r['words']:,} words, largest "
              f"{r['largest_difference_of_field_max']:.2e} of the field's largest value", flush=True)
    print(("PASS" if not bad else "FAIL") + f": {a.json}", flush=True)
    return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
