"""Maps and a books summary of a coupled run's ocean (``RUN/coupled-ocean/``), drawn by woof's
Rust renderer through gpuwm-global's ocean maps (SST, surface current, sea level, and the SST change
since the start).

    python tools/coupled_ocean_maps.py RUN/coupled-ocean --grid grid.npz [--out MAPS]
"""
from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os

import numpy as np


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--grid", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from woof.globe.ocean_dyn.grid import OceanGrid
    from woof.globe.ocean_dyn.maps import state_maps

    grid = OceanGrid.load(a.grid)
    out = a.out or os.path.join(a.folder, "maps")
    states = sorted(glob.glob(os.path.join(a.folder, "state-*.npz")))
    if not states:
        raise SystemExit(f"no state-*.npz in {a.folder}")
    with np.load(states[0]) as d:
        top0 = np.asarray(d["theta"][0], dtype=np.float64)
    made = []
    for path in states:
        with np.load(path) as d:
            meta = json.loads(str(d["meta_json"]))
            st = {k: np.asarray(d[k], dtype=np.float64) for k in ("theta", "u", "v", "eta")}
        when = datetime.strptime(meta["valid_utc"], "%Y-%m-%dT%H:%MZ")
        tag = when.strftime("%Y%m%dT%H%MZ")
        made += [str(x) for x in state_maps(grid, st, None, os.path.join(out, tag), when,
                                            extra={"SSTCHANGE": st["theta"][0] - top0})]
    books = os.path.join(a.folder, "books.jsonl")
    summary = {"maps": made}
    if os.path.isfile(books):
        rows = [json.loads(line) for line in open(books, encoding="utf-8") if line.strip()]
        summary["books"] = {
            "windows": len(rows),
            "heat_rel_max": max(r["heat_rel"] for r in rows),
            "water_rel_max": max(r["water_rel"] for r in rows),
            "ocean_surface_vs_atm_rel_max": max(r.get("ocean_surface_vs_atm_rel", 0.0) for r in rows),
            "sst_min_c": min(r["sst_min_c"] for r in rows), "sst_max_c": max(r["sst_max_c"] for r in rows),
            "heat_atm_j_total": sum(r["heat_atm_j"] for r in rows),
            "water_atm_kg_total": sum(r["water_atm_kg"] for r in rows),
            "frazil_j_total": sum(r.get("ocean_frazil_j", 0.0) for r in rows),
        }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary.get("books", {}), indent=1))
    print(f"{len(made)} maps in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
