#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the coupled gfs_v17 window's forward with a forecast's own steps, field by field.

    python tools/ad/gfs_v17_forecast_pool_compare.py --window OUT --checkpoint STEP=FILE [STEP=FILE ...] --json FILE

``OUT`` is the folder tools/ad/gfs_v17_mp_post_check.py wrote with ``--dump-pool`` (``pool-stepK.npz``: the GFS pool
the coupled step carries after step K; ``state-end.npz``: the dycore state after the last step).  Each ``FILE`` is the
forecast door's checkpoint after step ``STEP`` of the same start (``--checkpoint-hours`` at a history frame of every
step).  Every array of the checkpoint whose path ends in a name the window holds is compared word for word: the
host's pool arrays against the window's pool, the dycore's prognostic arrays against the window's end state.

Prints one line a field that differs (how many words, the largest difference relative to the field's largest
value) and the totals; exit 0 when nothing differs, 3 otherwise.  A developer tool; nothing here ships.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

#: The fields the host's step after the microphysics writes (GFS_MP_generic_post, maximum_hourly_diagnostics).
AFTER_MICROPHYSICS = (
    "lwe_thickness_of_precipitation_amount_on_dynamics_timestep",
    "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep",
    "explicit_precipitation_rate_on_previous_timestep", "convective_precipitation_rate_on_previous_timestep",
    "snowfall_rate_on_previous_timestep", "graupel_precipitation_rate_on_previous_timestep",
    "ice_precipitation_rate_on_previous_timestep", "lwe_thickness_of_explicit_precipitation_amount",
    "lwe_thickness_of_explicit_precipitation_amount_on_previous_timestep", "column_precipitable_water",
    "maximum_precipitation_rate_over_maximum_hourly_time_interval",
)


def leaves(tree, path=()):
    """(path, array) for every array in a nested dict / list / object tree."""
    if isinstance(tree, np.ndarray):
        yield path, tree
    elif isinstance(tree, Mapping):
        for k, v in tree.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            yield from leaves(v, path + (str(i),))
    elif dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        # the checkpoint's prognostic state is a slotted dataclass (no __dict__): its fields are its arrays
        for f in dataclasses.fields(tree):
            yield from leaves(getattr(tree, f.name, None), path + (f.name,))
    elif hasattr(tree, "__dict__") and not isinstance(tree, type):
        yield from leaves(vars(tree), path)


def compare(name: str, a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    if a.size != b.size:
        return {"name": name, "shapes": [list(a.shape), list(b.shape)], "comparable": False}
    b = b.reshape(a.shape)
    same_type = a.dtype == b.dtype
    x, y = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(x - y)
    nd = int(np.count_nonzero(x != y))
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    return {"name": name, "comparable": True, "words": int(a.size), "differ": nd, "same_dtype": bool(same_type),
            "dtypes": [str(a.dtype), str(b.dtype)],
            "max_abs": float(diff.max()) if x.size else 0.0,
            "max_rel_of_field_max": (float(diff.max()) / scale) if scale > 0.0 else 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, nargs="+", metavar="STEP=FILE")
    ap.add_argument("--json", required=True, type=Path)
    a = ap.parse_args(argv)
    doc = {"schema": "gpuwm-hex.ad-gfs-v17-forecast-pool-compare/v1", "steps": {}}
    total = differ = state_total = state_differ = 0
    for item in a.checkpoint:
        step, _, path = item.partition("=")
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        found = {}
        for p, arr in leaves(payload):
            found.setdefault(p[-1], []).append(("/".join(p), arr))
        pool = np.load(a.window / f"pool-step{int(step)}.npz")
        rows = []
        for name in pool.files:
            for where, arr in found.get(name, ()):
                if "gfs_v17_host" not in where and "gfs" not in where.lower():
                    continue
                row = compare(name, arr, pool[name])
                row["checkpoint_path"] = where
                rows.append(row)
        state_rows = []
        state_file = a.window / f"state-step{int(step)}.npz"
        if state_file.exists():
            state = np.load(state_file)
            for name in state.files:
                for where, arr in found.get(name, ()):
                    if where.split("/")[0] != "state":     # the prognostic state, not a diagnostic of that name
                        continue
                    if arr.size == state[name].size:
                        row = compare(name, arr, state[name])
                        row["checkpoint_path"] = where
                        state_rows.append(row)
        cmp_rows = [r for r in rows if r.get("comparable")]
        bad = [r for r in cmp_rows if r["differ"]]
        state_differ += sum(1 for r in state_rows if r["differ"])
        state_total += len(state_rows)
        mine = [r for r in cmp_rows if r["name"] in AFTER_MICROPHYSICS]
        total += len(cmp_rows)
        differ += len(bad)
        doc["steps"][step] = {
            "checkpoint": str(path), "checkpoint_arrays": sum(len(v) for v in found.values()),
            "pool_fields_in_window": len(pool.files), "pool_fields_compared": len(cmp_rows),
            "pool_fields_differing": len(bad), "pool_fields_not_comparable": [r for r in rows if not r.get("comparable")],
            "after_microphysics_fields": mine, "differing": sorted(bad, key=lambda r: -r["max_rel_of_field_max"]),
            "state": state_rows,
        }
        print(f"step {step}: {len(cmp_rows)} pool fields compared with the forecast's checkpoint, {len(bad)} differ; "
              f"the after-microphysics fields: {sum(1 for r in mine if not r['differ'])} of {len(mine)} equal word "
              "for word", flush=True)
        for r in sorted(bad, key=lambda r: -r["max_rel_of_field_max"])[:40]:
            print(f"  differs: {r['name']}: {r['differ']:,} of {r['words']:,} words, largest "
                  f"{r['max_rel_of_field_max']:.2e} of the field's largest value ({r['dtypes'][0]} vs {r['dtypes'][1]})",
                  flush=True)
        for r in state_rows:
            print(f"  state {r['name']}: {r['differ']:,} of {r['words']:,} words differ, largest "
                  f"{r['max_rel_of_field_max']:.2e}", flush=True)
        if not rows:
            tops = sorted({w.split('/')[0] for v in found.values() for w, _ in v})
            print(f"  no pool array of the checkpoint matched a window field by name; top-level keys: {tops[:20]}; "
                  f"sample paths: {[w for v in list(found.values())[:8] for w, _ in v][:8]}", flush=True)
    doc["pool_fields_compared"] = total
    doc["pool_fields_differing"] = differ
    doc["state_arrays_compared"] = state_total
    doc["state_arrays_differing"] = state_differ
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"TOTAL: {total} pool fields compared, {differ} differ; {state_total} prognostic arrays compared, "
          f"{state_differ} differ; {a.json}", flush=True)
    return 0 if total and not differ and not state_differ else 3


if __name__ == "__main__":
    sys.exit(main())
