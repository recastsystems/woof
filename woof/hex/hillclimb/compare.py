# SPDX-License-Identifier: Apache-2.0
"""Experimental, read-only comparisons of sealed development scores."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from . import bench, bench_receipt
from .bench_common import cases_table_sha256, load_scorer, select_cases
from .climb import paired_delta

FIELDS = ("metric", "var", "region", "lead_h", "truth", "family", "threshold_mm")


def read_dev(path):
    """Accept a receipt or its run directory. Never silently intersect two case sets."""
    path = Path(path)
    r = bench_receipt.load(path / "receipt.json" if path.is_dir() else path)
    if not bench_receipt.check_seal(r):
        raise ValueError(f"{path}: receipt seal failed")
    if r.get("final") or r.get("split") != "dev":
        raise ValueError(f"{path}: only non-final dev receipts can be compared")
    ids = sorted(r["case_ids"])
    if not ids or len(set(ids)) != len(ids) or [c["id"] for c in select_cases(",".join(ids))] != ids:
        raise ValueError(f"{path}: need distinct dev case ids")
    scores = r["scores"]
    if any(sorted(row) != ids for row in (r["per_case"], scores["per_case"], scores["cases"])):
        raise ValueError(f"{path}: inconsistent case lists")
    for key, expected in (("bench", bench.BENCH_ID), ("cases_sha256", cases_table_sha256()),
                          ("input_manifest_sha256", bench.manifest_sha256()),
                          ("scorer_version", load_scorer()["version"]),
                          ("recipe_id", bench.load_recipe(r["recipe"]).recipe_id)):
        if not expected or r.get(key) != expected:
            raise ValueError(f"{path}: {key} differs from the installed benchmark or recipe")
    rules = r.get("recipe_rules")
    if rules is None:  # early v1 builds used another name for the checks
        rules = bench.recipe_rules(bench.load_recipe(r["recipe"]))
    if scores["scorer"] != r["scorer_version"] or not rules["passed"]:
        raise ValueError(f"{path}: scorer or recipe checks failed")
    if scores.get("composite") is None or not math.isfinite(scores["composite"]):
        raise ValueError(f"{path}: no finite composite, score the run with frozen references")
    return r


def pairing_warnings(base, trial):
    ids = sorted(base["case_ids"])
    if ids != sorted(trial["case_ids"]):
        raise ValueError("different dev cases: score both on the same cases before comparing")
    warnings = []
    for tree in ("hexcore_engine_tree", "gpuwm_tree"):
        hashes = [(r["packages"].get(tree) or {}).get("sha256") for r in (base, trial)]
        if not hashes[0] or hashes[0] != hashes[1]:
            warnings.append(f"{tree} differs or is unknown")
    for cid in ids:
        a, b = (r["per_case"][cid] for r in (base, trial))
        truth = a.get("truth_content_sha256")
        if not truth or truth != b.get("truth_content_sha256"):
            raise ValueError(f"{cid}: missing or different truth packs")
        if base["recipe"].get("start") == trial["recipe"].get("start"):
            key = "init_content_sha256" if all(x.get("init_content_sha256") for x in (a, b)) else "init_sha256"
            if not a.get(key) or a[key] != b.get(key):
                raise ValueError(f"{cid}: same start recipe but missing or different start digests")
        cards = [(row.get("card") or r["card"]).get("class") for row, r in ((a, base), (b, trial))]
        if not cards[0] or cards[0] in ("mixed", "none") or cards[0] != cards[1]:
            warnings.append(f"{cid}: card class differs or is unknown")
    return warnings


def sign_test(deltas):
    """Exact two-sided sign test on non-tied cases. Assumes independent, equiprobable signs."""
    wins = sum(x > 0 for x in deltas)
    losses = sum(x < 0 for x in deltas)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return {"wins": wins, "losses": losses, "ties": len(deltas) - n,
            "two_sided_p": min(1.0, 2 * tail / 2**n) if n else None}


def component_changes(a, b, select):
    def rows(scores):
        return {tuple(c.get(k) for k in FIELDS): c for c in scores["components"]
                if c["value"] is not None and all(c.get(k) == v for k, v in select.items())}

    left, right = rows(a), rows(b)
    out = []
    for key, row in left.items():
        if key in right:
            x, y = row["value"], right[key]["value"]
            out.append({**{k: row[k] for k in FIELDS if k in row}, "base": x, "trial": y,
                        "delta": round(y - x, 9), "n_base": row["n_cases"], "n_trial": right[key]["n_cases"]})
    if select and not out:
        raise ValueError(f"no matched component for {select}")
    return out


def compare(base, trial, *, select=None, components=False):
    """Report trial minus base in score units and, on request, in each component's own units."""
    if select and set(select) - set(FIELDS):
        raise ValueError(f"select from {', '.join(FIELDS)}")
    a, b = read_dev(base), read_dev(trial)
    warnings = pairing_warnings(a, b)
    x, y = a["scores"], b["scores"]
    delta = paired_delta(y, x)
    per_case = {c: round(y["per_case"][c]["composite"]["value"] - x["per_case"][c]["composite"]["value"], 9)
                for c in sorted(a["case_ids"])}
    if len(per_case) < 2:
        warnings.append("one pair gives no estimate of case spread")
    terms = {}
    for name, spec in load_scorer()["terms"].items():
        old, new = x["terms"][name], y["terms"][name]
        weight = spec["weight"]
        if old["weight"] != weight or new["weight"] != weight:
            raise ValueError(f"{name}: weight differs from the frozen scorer")
        move = new["skill"] - old["skill"]
        terms[name] = {"weight": weight, "skill_delta": round(move, 9), "contribution": round(weight * move, 10)}
    residue = delta["mean"] - sum(t["contribution"] for t in terms.values())
    if not math.isfinite(residue) or abs(residue) > 2.1e-6:
        raise ValueError("weighted terms do not reproduce the composite change within receipt rounding")
    result = {"base": a["recipe_id"], "trial": b["recipe_id"], "base_score": x["composite"],
              "trial_score": y["composite"], "composite_delta": round(delta["mean"], 9),
              "terms": terms, "rounding_residual": round(residue, 10), "per_case": per_case,
              "mean_case_delta": sum(per_case.values()) / len(per_case), "mean_case_ci90": delta["ci90"],
              "sign_test": sign_test(list(per_case.values())), "warnings": warnings,
              "seals": [a["receipt_sha256"], b["receipt_sha256"]]}
    if select or components:
        result["components"] = component_changes(x, y, select or {})
    return result


def _run(args):
    try:
        select = {k: getattr(args, k) for k in FIELDS if getattr(args, k, None) is not None}
        if "lead_h" in select and select["lead_h"].isdigit():
            select["lead_h"] = int(select["lead_h"])
        report = compare(args.base, args.trial, select=select, components=args.components)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"hillclimb compare: {exc}", file=sys.stderr)
        return 2


def add_parsers(words):
    p = words.add_parser("compare", help="EXPERIMENTAL: paired dev scores, weighted terms and field changes",
                         description="Trial minus base from sealed receipts or bench run folders. No card. "
                         "The bootstrap here describes the mean of case deltas. Field deltas use native units.")
    p.add_argument("base")
    p.add_argument("trial")
    p.add_argument("--components", action="store_true", help="include all matched field rows, or give filters")
    for key in FIELDS:
        p.add_argument("--" + key.replace("_", "-"), type=float if key == "threshold_mm" else str,
                       help=f"include matched components with this {key}")
    p.set_defaults(handler=_run)


TOOLS = [{
    "name": "compare",
    "description": "Trial minus base on identical dev cases. Check seals and inputs, flag engine/card changes, "
                   "show weighted terms, paired mean-case interval and two-sided sign test. Filter components by "
                   "region, lead_h (integer hours, 'all' or rain span), var, metric, truth, family or threshold_mm.",
    "input_schema": {"type": "object", "required": ["base", "trial"], "properties": {
        "base": {"type": "string"}, "trial": {"type": "string"}, "components": {"type": "boolean"},
        "select": {"type": "object", "properties": {
            k: {"type": ["integer", "string"] if k == "lead_h" else "number" if k == "threshold_mm" else "string"}
            for k in FIELDS}, "additionalProperties": False}}},
    "handler": lambda a: compare(a["base"], a["trial"], select=a.get("select"), components=a.get("components", False)),
}]
