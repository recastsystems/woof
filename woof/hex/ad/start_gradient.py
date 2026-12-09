# SPDX-License-Identifier: Apache-2.0
"""dJ/d(start field) from a window's raw cotangent dumps: the one rule for one card and for a split.

A one-card plan starts after the forecast has built, from the start state, the physics' own copies of it (theta_m,
exner, rho, pressure_p, scalars and the perturbation fields, byte-equal at boundary 0) and the physics' start cell
winds (R u, kernel reconstruct_winds_v841_f32). Its recorded program reads them as start words of their own, so the
reverse leaves part of dJ/d(start field) on each copy and on the cell winds. A rank plan builds them inside step 1
(the rank threads' first step), so its reverse carries all of it back to the field's own allocation. Both reverses
are right; they are cut at different places. The gradient of a start field is therefore

    every copy of the field summed on the mesh (ad_doors._sum_copies), and, on one card,
    dJ/du += R^T dJ/d(start cell winds)      (woof.hex.ad.startwinds; a split's dJ/du already holds it),

with a split's rank dumps first summed back onto the one-card allocations (rank_gather: owned and halo copies alike).
THE BREAKAGE THIS PREVENTS: read as the field's own allocation alone, the two-rank start gradient of the 5,548-cell
30 km row looked 2.8 to 21.7 times off in the edge wind, 87 to 168 times in theta_m and 54 to 265 times in exner,
which looked like a defect of the halo exchange's reverse; read by this rule every start field agrees within 3e-7.
And --keep-gradient wrote one card's u.npy without the cell-wind term, so a one-card and a split run of the same plan
wrote different u.npy.

  sum_copies(win, f)                        f = {"copies": [(alloc, byte offset)], "copy_shapes": [...], "shape": [...]}
  gradients(win, fields, start_winds, plan_dir, split) -> ({name: dJ/dfield}, {name: why missing}, wind note)
  fields_of_plan(plan_dir, ncells, nedges)  the alloc map's start fields as such dicts
  compare(one_plan, one_win, rank_prefix, rank_wins) -> the field-by-field table
  python -m woof.hex.ad.start_gradient compare --one-plan P --one DIR --rank-prefix PFX --two DIR0,DIR1 [--out J]
It needs numpy (scipy for the cell-wind fold) and reads only files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from . import rank_gather as _rg
from . import startwinds as _sw


WIND_NAMES = ("u", "normal_velocity")


def on_mesh(values, shape):
    """A copy's values on the mesh's own columns (a padding column dropped)."""
    return values[..., :shape[-1]] if values.shape[-1] != shape[-1] else values


def sum_copies(win, f: dict):
    """dJ/d(field at boundary 0) before any fold: the gradients of every byte-equal copy, summed in order."""
    import numpy as np
    total = np.zeros(f["shape"], np.float64)
    for (alloc, off), shape in zip(f["copies"], f["copy_shapes"]):
        g = np.fromfile(Path(win) / f"grad-{alloc}.f32", "<f4", count=math.prod(shape), offset=off).reshape(shape)
        total += on_mesh(g, f["shape"])
    return total


def start_winds_note(split: bool, info: dict | None) -> str:
    if split:
        return "split window: every rank rebuilds the cell winds from u at the start of step 1"
    return "folded" if info else "the plan keeps no start cell winds"


def gradients(win, fields: list[dict], *, start_winds: dict | None = None, plan_dir=None, split: bool = False):
    """Every field's start gradient by the rule above. ``start_winds`` is startwinds.plan_info of a one-card plan
    (None on a split, or when the plan needs no fold). A field whose dump is missing is named, not guessed."""
    grads, missing = {}, {}
    for f in fields:
        try:
            grads[f["name"]] = sum_copies(win, f)
        except (OSError, ValueError) as error:   # the runner skips an allocation it holds no gradient for
            missing[f["name"]] = str(error)
    note = {"folded": False, "why": start_winds_note(split, None if split else start_winds)}
    wind = next((n for n in WIND_NAMES if n in grads), None)   # the door's table says u, a plan's alloc map normal_velocity
    if not split and start_winds and start_winds.get("needed") and wind:
        term = _sw.term(start_winds, plan_dir, win, grads[wind].shape[1])
        import numpy as np
        grads[wind] = grads[wind] + term
        note = {"folded": True, "why": "folded", "allocations": _sw.dump_allocations(start_winds),
                "first_rebuild": start_winds.get("first_rebuild"),
                "step1_reads_before_rebuild": start_winds.get("step1_reads_before_rebuild"),
                "term_max_abs": float(np.max(np.abs(term))),
                "term_max_over_folded_dJ_du_max": float(np.max(np.abs(term)) / (np.max(np.abs(grads[wind])) or 1.0))}
    return grads, missing, note


def fields_of_plan(plan_dir, ncells: int, nedges: int) -> list[dict]:
    """The start fields of a plan's alloc-map.json (its allocation and every byte-equal copy, each at byte 0), with the
    field's shape on the mesh (ncells cells or nedges edges in the last axis)."""
    doc = json.loads((Path(plan_dir) / "alloc-map.json").read_text())
    out = []
    for name, f in sorted(doc["fields"].items()):
        shape = [int(x) for x in f["shape"]]
        copies = [int(f["allocation"])] + [int(c) for c in f.get("copies", [])]
        shapes = [shape] + [[int(x) for x in (f.get("copy_shapes") or {}).get(str(c), shape)] for c in copies[1:]]
        last = ncells if shape[-1] in (ncells, ncells + 1) else nedges if shape[-1] in (nedges, nedges + 1) else shape[-1]
        out.append({"name": name, "copies": [(a, 0) for a in copies], "copy_shapes": shapes, "shape": shape[:-1] + [last]})
    return out


def gather_split(rank_wins: list, maps: list[dict], fields: list[dict], out_dir) -> dict:
    """The ranks' dumps (rank_wins[k]/grad-<local alloc>.f32) summed back into the one-card allocations, written as
    out_dir/grad-<alloc>.f32: what ad_doors.Context.gather_rank_grads does for the door's split windows."""
    import numpy as np
    need = {}
    for f in fields:
        for (alloc, off), shape in zip(f["copies"], f["copy_shapes"]):
            need[int(alloc)] = max(need.get(int(alloc), 0), int(off) // 4 + math.prod(shape), _rg.global_words(maps, alloc))
    grads, rep = _rg.gather_allocs(maps, sorted(need),
                                   lambda r, a: np.fromfile(Path(rank_wins[r]) / f"grad-{a}.f32", "<f4"), need)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for alloc, g in grads.items():
        g.tofile(out_dir / f"grad-{alloc}.f32")
    return {str(k): v for k, v in rep.items()}


def compare(one_plan, one_win, rank_prefix: str, rank_wins: list, out_dir=None) -> dict:
    """One card's window against a split window of the same case, every start field by the rule above, and beside it
    the field's own allocation alone (the reading that looked like a split defect)."""
    import numpy as np
    maps = [_rg.load(f"{rank_prefix}-r{k}") for k in range(len(rank_wins))]
    ncells = sum(int(m["entities"]["cell"]["owned"]) for m in maps)
    nedges = sum(int(m["entities"]["edge"]["owned"]) for m in maps)
    fields = fields_of_plan(one_plan, ncells, nedges)
    gathered = Path(out_dir or Path(rank_wins[0]).parent / "gathered")
    report = gather_split(rank_wins, maps, fields, gathered)
    info = _sw.plan_info(one_plan)
    g1, miss1, note1 = gradients(one_win, fields, start_winds=info, plan_dir=one_plan, split=False)
    g2, miss2, note2 = gradients(gathered, fields, split=True)

    def rel(a, b):
        n = float(np.linalg.norm(a))
        return float(np.linalg.norm(b - a)) / n if n else (0.0 if not np.any(b) else math.inf)
    rows = {}
    for f in fields:
        n = f["name"]
        if n in miss1 or n in miss2:
            rows[n] = {"rel": math.inf, "missing": {"one": miss1.get(n), "two": miss2.get(n)}}
            continue
        own = {"copies": f["copies"][:1], "copy_shapes": f["copy_shapes"][:1], "shape": f["shape"]}
        a1, a2 = sum_copies(one_win, own), sum_copies(gathered, own)
        rows[n] = {"rel": rel(g1[n], g2[n]), "norm_one_card": float(np.linalg.norm(g1[n])),
                   "max_abs_diff": float(np.max(np.abs(g2[n] - g1[n]), initial=0.0)),
                   "own_allocation_alone_rel": rel(a1, a2), "copies": [a for a, _ in f["copies"]]}
    return {"schema": "hexad.start-gradient-compare/v1", "rule": "every copy summed on the mesh; one card's dJ/du plus "
            "R^T of its start cell winds; the split's rank copies summed back first (owned and halo alike)",
            "one_card_start_winds": note1, "split_start_winds": note2, "fields": rows, "gather": report,
            "max_rel": max((r["rel"] for r in rows.values()), default=math.inf)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m woof.hex.ad.start_gradient", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="a one-card window against a split window, every start field")
    c.add_argument("--one-plan", type=Path, required=True)
    c.add_argument("--one", type=Path, required=True, help="the one-card window's grad-<alloc>.f32 directory")
    c.add_argument("--rank-prefix", required=True, help="the split's rank plans PREFIX-r<k> (with rank-gather.json)")
    c.add_argument("--two", required=True, help="the ranks' dump directories, comma-separated, in rank order")
    c.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    rep = compare(a.one_plan, a.one, a.rank_prefix, [Path(x) for x in a.two.split(",")])
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"{'field':24s} {'|dJ/dx| one card':>16s} {'one card vs split':>18s} {'own allocation alone':>21s}")
    for n, r in rep["fields"].items():
        if "missing" in r:
            print(f"{n:24s} missing {r['missing']}")
            continue
        print(f"{n:24s} {r['norm_one_card']:16.4e} {r['rel']:18.3e} {r['own_allocation_alone_rel']:21.3e}")
    print(f"start cell winds: one card {rep['one_card_start_winds']['why']}; {rep['split_start_winds']['why']}")
    return 0 if rep["max_rel"] <= 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
