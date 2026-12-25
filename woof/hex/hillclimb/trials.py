# SPDX-License-Identifier: Apache-2.0
"""Experimental local dev case library. Derived statistics stay separate from benchmark receipts."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..case_interval import widen
from . import bench, bench_receipt, compare
from .bench_common import (bench_root, canonical_json, case_by_id, cases_table_sha256, load_cases, load_scorer,
                           select_cases, sha256_text)

DEFAULT_STORE = "hillclimb/trials"
SCHEMA = "gpuwm-hex.hillclimb-trial/1"


def benchmark_key():
    return {"manifest": bench.manifest_sha256(), "cases": cases_table_sha256(),
            "scorer": sha256_text(canonical_json(load_scorer()))}


def panel(packages, card):
    """What has to match before attributing a difference to the recipe."""
    trees = {k: (packages.get(k) or {}).get("sha256") for k in ("hexcore_engine_tree", "gpuwm_tree")}
    if not all(trees.values()) or card in (None, "", "mixed", "none", "unknown"):
        raise ValueError("the forecast engine digests and a known per-case card class are required")
    return {**trees, "card": card}


def trial_id(recipe_id, platform):
    return recipe_id + "." + sha256_text(canonical_json(platform))[:12]


def _publish(folder, record):
    """Atomic first writer wins. Never replace a completed experiment with a conflicting result."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (record["case"] + ".json")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as tmp:
        json.dump(bench_receipt.seal(record), tmp, allow_nan=False, sort_keys=True)
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        old = _read(path, record["benchmark"])
        if any(record[k] != old[k] for k in ("recipe", "platform", "init", "truth", "reduced", "stats")):
            raise ValueError(f"{path}: conflicting case, use a separate store to inspect the repeat")
        return "reused"
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return "added"


def _read(path, key):
    row = json.loads(path.read_text(encoding="utf-8"))
    if row.get("schema") != SCHEMA or not bench_receipt.check_seal(row):
        raise ValueError(f"{path}: damaged trial record")
    if row["benchmark"] != key:
        raise ValueError(f"{path}: benchmark changed, use a store for this scorer and its inputs")
    if case_by_id(row["case"])["split"] != "dev" or path.stem != row["case"]:
        raise ValueError(f"{path}: expected a matching dev case")
    recipe_id = bench.load_recipe(row["recipe"]).recipe_id
    if recipe_id != row["recipe_id"] or trial_id(recipe_id, row["platform"]) != path.parent.name:
        raise ValueError(f"{path}: trial identity mismatch")
    return row


def add(store, run, root=None):
    """Keep only sufficient statistics and provenance from an intact, scored bench run."""
    from .bench_score import case_stats
    from .bench_truth import content_digest, load_pack

    run = Path(run)
    rec = compare.read_dev(run)
    root = bench_root(root)
    key = benchmark_key()
    rows = []
    for cid in rec["case_ids"]:
        meta = rec["per_case"][cid]
        cdir = run / cid
        info = json.loads((cdir / "case-run.json").read_text())
        if info.get("case") != cid or info.get("recipe_id") != rec["recipe_id"]:
            raise ValueError(f"{cid}: case-run recipe or case does not match the sealed receipt")
        platform = panel(rec["packages"], (meta.get("card") or rec["card"]).get("class"))
        init = meta.get("init_content_sha256") or meta.get("init_sha256")
        if not init or init != (info.get("init_content_sha256") or info.get("init_sha256")):
            raise ValueError(f"{cid}: missing or different start")
        reduced = load_pack(cdir / "reduced.npz")
        truth = load_pack(root / "truth" / cid / "truth.npz")
        for label, data, digest in (("reduced", reduced, "reduced_sha256"),
                                    ("truth", truth, "truth_content_sha256")):
            if content_digest(data) != meta.get(digest) or info.get(digest) != meta[digest]:
                raise ValueError(f"{cid}: {label} pack differs from the receipt or case-run")
        stats = case_stats(reduced, truth, load_scorer(), load_cases(), case_by_id(cid))
        stats = {k: v for k, v in stats.items() if math.isfinite(v)}
        value = float(composite({cid: stats})[0])
        if abs(value - rec["scores"]["per_case"][cid]["composite"]["value"]) > 0.00000051:
            raise ValueError(f"{cid}: recomputed case score differs from the sealed score")
        rows.append({"schema": SCHEMA, "benchmark": key, "recipe_id": rec["recipe_id"], "recipe": rec["recipe"],
                     "case": cid, "platform": platform, "source_seal": rec["receipt_sha256"],
                     "source_utc": rec["created_utc"], "forecast_seconds": meta.get("forecast_door_seconds"),
                     "init": init, "truth": meta["truth_content_sha256"], "reduced": meta["reduced_sha256"],
                     "stats": stats})
    out = []
    for row in rows:
        tid = trial_id(row["recipe_id"], row["platform"])
        out.append({"trial": tid, "case": row["case"], "status": _publish(Path(store) / tid, row)})
    return out


def inventory(store):
    key = benchmark_key()
    trials = {}
    for path in sorted(Path(store).glob("r-*.*/*.json")):
        row = _read(path, key)
        trials.setdefault(path.parent.name, {})[row["case"]] = row
    return trials


def resolve(trials, name):
    ids = [k for k in trials if k == name or k.split(".")[0] == name]
    if len(ids) != 1:
        raise ValueError(f"{name}: expected one trial, found {len(ids)}. Use a full id from trials list")
    return trials[ids[0]]


def summary(trials):
    results = []
    for name, rows in trials.items():
        r = next(iter(rows.values()))
        seconds = [row["forecast_seconds"] for row in rows.values()]
        results.append({"trial": name, "recipe": r["recipe"], "platform": r["platform"], "cases": sorted(rows),
                        "composite": float(composite({c: row["stats"] for c, row in rows.items()})[0]),
                        "forecast_seconds": sum(seconds) if None not in seconds else None,
                        "source_seals": sorted({x["source_seal"] for x in rows.values()})})
    return results


def contributions(stats, weights=None, scorer=None):
    """Use scorer v1 aggregation on every draw, including pooled rain counts and root mean squares."""
    import numpy as np
    from .bench_score import aggregate, derive, term_skill

    scorer = scorer or load_scorer()
    terms = derive(*aggregate(stats, weights), scorer)
    result = {name: scorer["terms"][name]["weight"] * term_skill(name, term, scorer)
              for name, term in terms.items()}
    for name, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: incomplete or nonfinite term in these dev cases")
    return result


def composite(stats, weights=None, scorer=None):
    return sum(contributions(stats, weights, scorer).values())


def matched(a, b, cases=None):
    if cases is None and set(a) != set(b):
        raise ValueError("different case sets. Name an explicit common subset with --cases")
    ids = sorted(a) if cases is None else [c["id"] for c in select_cases(cases)]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate cases would overweight a forecast")
    for cid in ids:
        if cid not in a or cid not in b:
            raise ValueError(f"{cid}: missing from one or both trials")
        x, y = a[cid], b[cid]
        if x["platform"] != y["platform"]:
            raise ValueError(f"{cid}: engine or card differs. Use compare for a descriptive comparison")
        if x["truth"] != y["truth"]:
            raise ValueError(f"{cid}: different truth packs")
        if x["recipe"].get("start") == y["recipe"].get("start") and x["init"] != y["init"]:
            raise ValueError(f"{cid}: start digest differs without a start change")
    return [{cid: rows[cid]["stats"] for cid in sorted(ids)} for rows in (a, b)]


def contrast(arms, coefficients):
    """The same case draws in every arm of a paired difference or factorial interaction."""
    import numpy as np
    from .bench_score import bootstrap_weights

    scorer = load_scorer()
    n = len(arms[0])
    weights = np.vstack([np.ones(n), np.eye(n), bootstrap_weights(n, scorer)])
    values = [contributions(s, weights) for s in arms]
    terms = {k: sum(c * v[k] for c, v in zip(coefficients, values, strict=True)) for k in values[0]}
    delta = sum(terms.values())
    per_case = {c: float(v) for c, v in zip(arms[0], delta[1:1+n])}

    low, high = scorer["bootstrap"]["interval"]

    def interval(arr):
        if n < 2:
            return None
        return list(widen(float(arr[0]), *map(float, np.percentile(arr[1+n:], [low, high])), n, (high - low) / 100.0))

    return {"scores": [float(sum(v.values())[0]) for v in values],
            "composite_delta": float(delta[0]), "pooled_ci90": interval(delta),
            "per_case": per_case, "sign_test": compare.sign_test(list(per_case.values())),
            "terms": {k: {"contribution": float(v[0]), "ci90": interval(v)} for k, v in terms.items()},
            "bootstrap": scorer["bootstrap"] if n > 1 else None}


def pair(a, b, cases=None):
    result = contrast(matched(a, b, cases), [-1, 1])
    result["base"], result["trial"] = result.pop("scores")
    return result


def action(a):
    store = a.get("store", DEFAULT_STORE)
    if a["action"] == "add":
        if not a.get("runs"):
            raise ValueError("trials add needs scored bench run folders")
        return {"cases": [row for run in a["runs"] for row in add(store, run, a.get("root"))]}
    trials = inventory(store)
    if a["action"] == "list":
        from .fast import leaderboard
        regular = summary(trials)
        fast = leaderboard(store, regular)
        return {"trials": regular, **({"fast": fast} if fast else {})}
    if a["action"] == "pair":
        return pair(resolve(trials, a["base"]), resolve(trials, a["trial"]), a.get("cases"))
    raise ValueError("choose add, list or pair")


def _run(args):
    try:
        print(json.dumps(action(vars(args)), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"hillclimb trials: {exc}", file=sys.stderr)
        return 2


def add_parsers(words):
    p = words.add_parser("trials", help="EXPERIMENTAL: retain dev case statistics and compare pooled scores")
    subs = p.add_subparsers(dest="action", required=True)
    for name, help_text in (("add", "check sealed bench runs and cache each case without the forecast files"),
                            ("list", "show regular scores and matching fast trajectory trials"),
                            ("pair", "recompute the paired composite and its interval on matched cases")):
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("--store", default=DEFAULT_STORE, help="dev trial library (default hillclimb/trials)")
        if name == "add":
            sub.add_argument("runs", nargs="+", help="bench run folders with receipts and reduced packs")
            sub.add_argument("--root", help="bench root with frozen truth packs")
        if name == "pair":
            sub.add_argument("base", help="baseline trial or unambiguous recipe id")
            sub.add_argument("trial", help="candidate trial or unambiguous recipe id")
            sub.add_argument("--cases", help="explicit dev subset, comma separated (default identical sets)")
        sub.set_defaults(handler=_run)


TOOLS = [{
    "name": "trials",
    "description": "Dev library. add runs (bench folders) before cleanup, list recipes, fast proxy and regular scores, or pair "
                   "base and trial IDs using the same case draws to recompute both full nonlinear composites. "
                   "Name cases explicitly for a subset. No card. Small samples and repeated searches limit inference.",
    "input_schema": {"type": "object", "required": ["action"], "properties": {
        "action": {"enum": ["add", "list", "pair"]}, "runs": {"type": "array", "items": {"type": "string"}},
        **{k: {"type": "string"} for k in ("store", "root", "base", "trial", "cases")}}},
    "handler": action,
}]
