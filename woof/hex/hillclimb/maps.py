# SPDX-License-Identifier: Apache-2.0
"""Matched dev fields from the scorer's reduced grid, without another forecast or mesh remap."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

from . import compare
from .bench_common import bench_root, case_by_id, load_cases, valid_time, write_json

PRODUCTS = {"z500": ("500 hPa height", "m", 1., 4500., 150., 120.),
            "t850": ("850 hPa temperature", "K", 1., 220., 8., 6.),
            "mslp": ("Sea-level pressure", "hPa", .01, 950., 10., 12.)}


def fields(x, y, truth, mask=None):
    """A positive absolute-error change is worse. Mask all panels on the same support."""
    import numpy as np

    if x.shape != y.shape or x.shape != truth.shape:
        raise ValueError("score grids differ")
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(truth)
    if mask is not None:
        valid &= mask.astype(bool)
    if not valid.any():
        raise ValueError("no common finite cells")
    a, b, t = [np.where(valid, v, np.nan) for v in (x, y, truth)]
    return {"base": a, "trial": b, "reference": t, "change": b-a,
            "error_change": np.abs(b-t) - np.abs(a-t)}


def _draw(renderer, folder, name, plane, title, units, levels, colours, valid, bounds, credit=None):
    from types import SimpleNamespace
    import numpy as np
    from woof.rustwx import run_cf_renderer
    from ..ad_doors import write_cf_plane
    from .bench_fields import LAT15, LON15

    folder.mkdir(parents=True, exist_ok=True)
    scale = folder / "scale.json"
    write_json(scale, [{"names": [name], "standard_names": [], "product": name, "title": title,
                        "default_units": units, "display_units": units, "unit_factors": {units: 1},
                        "scale": {"levels": levels, "colors": colours}}])
    # The reduced field already lies on the scorer's regular grid in host memory.
    host = SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray)
    lon, lat = np.meshgrid(LON15, LAT15)
    data, receipt = folder / "grid.nc", folder / "render.json"
    write_cf_plane(data, host, lat, lon, valid, name, units, np.clip(plane, levels[0], levels[-1]),
                   "Hex dev benchmark on the 1.5 degree verification grid", credit)
    rc = run_cf_renderer(renderer, data, variable=name, out_dir=folder / "map",
                         valid=valid.strftime("%Y-%m-%dT%H:%M:%SZ"), bounds=bounds, table=scale,
                         size=(1152, 720), receipt=receipt)
    images = sorted((folder / "map").rglob("*.png"))
    if rc or len(images) != 1:
        raise ValueError(f"renderer returned {rc} with {len(images)} images for {name}")
    return {"path": str(images[0]), "receipt": str(receipt), "levels": levels,
            "min": float(np.nanmin(plane)), "max": float(np.nanmax(plane))}


def maps(base, trial, case, out, *, var="z500", leads=(72, 120), truth="era5", root=None,
         bounds="-180,180,-89,89", difference_span=None):
    from .bench_truth import content_digest, load_pack
    from .investigate_report import DIVERGING, MSLP_COLOURS
    from ..ocean_products import physical_renderer

    records = [compare.read_dev(path) for path in (base, trial)]
    if case_by_id(case)["split"] != "dev" or not all(case in r["case_ids"] for r in records):
        raise ValueError("name a dev case in both scored bench run directories")
    if var not in PRODUCTS or truth not in ("era5", "gfs-analysis"):
        raise ValueError("choose z500, mslp or t850 against era5 or gfs-analysis")
    if not leads or len(set(leads)) != len(leads) or any(h not in load_cases()["leads_h"] for h in leads):
        raise ValueError("use distinct scored leads, 12 to 120 hours in steps of 12")
    packs = []
    ref = load_pack(bench_root(root) / "truth" / case / "truth.npz")
    digest = content_digest(ref)
    for r, path in zip(records, (base, trial)):
        pack = load_pack(Path(path) / case / "reduced.npz")
        meta = r["per_case"][case]
        if content_digest(pack) != meta["reduced_sha256"] or digest != meta["truth_content_sha256"]:
            raise ValueError(f"{case}: reduced or truth pack differs from the receipt")
        packs.append(pack)
    renderer = physical_renderer()
    from ..start_credit import joined, table_row, words
    year = str(valid_time(case_by_id(case), leads[0]).year)
    credit = joined([words(table_row("era5"), year)] if truth == "era5" else [])
    title, unit, factor, lo, step, span = PRODUCTS[var]
    if difference_span is not None:
        if not math.isfinite(difference_span) or difference_span < .01:
            raise ValueError("the symmetric difference span must be finite and at least 0.01 in display units")
        span = difference_span
    report = {"case": case, "variable": var, "units": unit, "truth": truth, "bounds": bounds,
              "base": records[0]["recipe_id"], "trial": records[1]["recipe_id"],
              "seals": [r["receipt_sha256"] for r in records],
              "grid_degrees": 1.5, "positive_error_change": "larger absolute error", "maps": []}
    for h in leads:
        key = f"fc_{h}_{var}"
        reference = ref[f"{'era5' if truth == 'era5' else 'anl'}_{h}_{var}"]
        group = fields(packs[0][key], packs[1][key], reference, ref.get("mask_" + var))
        labels = {"reference": truth.upper(), "base": "Baseline", "trial": "Candidate",
                  "change": "Candidate minus baseline", "error_change": "Change in absolute error"}
        for kind, array in group.items():
            diff = kind in ("change", "error_change")
            levels = ([round(span * (2*i/11-1), 3) for i in range(12)] if diff
                      else [lo + i*step for i in range(12)])
            folder = Path(out) / f"{var}-{h:03d}" / kind
            entry = _draw(renderer, folder, var + "_" + kind, array * factor,
                          f"{title} / {labels[kind]} / +{h} h", unit, levels, DIVERGING if diff else MSLP_COLOURS,
                          valid_time(case_by_id(case), h), bounds, credit)
            report["maps"].append({"kind": kind, "lead_h": h, **entry})
    write_json(Path(out) / "maps.json", report)
    return report


def _run(args):
    try:
        # The native renderer inherits file descriptor 1. Keep its transcript off the CLI JSON stream.
        sys.stdout.flush()
        saved = os.dup(1)
        try:
            os.dup2(2, 1)
            result = maps(**{k: getattr(args, k) for k in PROPS})
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"hillclimb maps: {exc}", file=sys.stderr)
        return 2


PROPS = {**{k: {"type": "string"} for k in ("base", "trial", "case", "out", "root", "bounds")},
         "difference_span": {"type": "number", "minimum": .01}, "var": {"enum": list(PRODUCTS)}, "truth": {"enum": ["era5", "gfs-analysis"]},
         "leads": {"type": "array", "items": {"type": "integer"}}}


def add_parsers(words):
    p = words.add_parser("maps", help="EXPERIMENTAL: paired dev maps from reduced runs, no forecast or GPU")
    p.add_argument("base", help="baseline bench run folder")
    p.add_argument("trial", help="candidate bench run folder")
    p.add_argument("--case", required=True, help="common dev case")
    p.add_argument("--out", required=True, help="map directory")
    p.add_argument("--var", choices=PRODUCTS, default="z500")
    p.add_argument("--truth", choices=("era5", "gfs-analysis"), default="era5")
    p.add_argument("--leads", type=int, nargs="+", default=[72, 120])
    p.add_argument("--bounds", default="-180,180,-89,89", help="west,east,south,north in degrees")
    p.add_argument("--difference-span", type=float, help="symmetric difference scale in display units")
    p.add_argument("--root", help="benchmark root")
    p.set_defaults(handler=_run)


TOOLS = [{"name": "maps", "description": "Render a common dev case from two sealed bench run folders on the 1.5 "
          "degree verification grid. Compare reference, baseline, candidate and changes in field and absolute error. "
          "Uses reduced packs. No forecast or GPU.",
          "input_schema": {"type": "object", "required": ["base", "trial", "case", "out"], "properties": PROPS},
          "handler": lambda a: maps(**a)}]
