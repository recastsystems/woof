# SPDX-License-Identifier: Apache-2.0
"""Replay cheap screens against full dev moves before trusting a promotion rule."""

from __future__ import annotations

from itertools import combinations
import json
import math
import sys

from . import trials
from .bench_common import case_by_id, load_cases, load_scorer, select_cases


def prefix_scorer(cases, hours):
    """Fixed v1 weights and references, restricted to terms available in every case."""
    from .bench_truth import rain_days

    table = load_cases()
    if hours not in table["leads_h"]:
        raise ValueError(f"choose a benchmark lead from {table['leads_h']}")
    rules = load_scorer()
    rain = all(rain_days(case_by_id(c), hours) for c in cases)
    rules["terms"] = {name: spec for name, spec in rules["terms"].items()
                      if (spec["metric"] != "acc" or spec["lead_h"][0] <= hours)
                      and (spec["metric"] != "ets" or rain)}
    return rules


def prefix_case(data, cid, hours, rules):
    """Reconstruct the aggregates from individual leads. Never read a full-window statistic."""
    from .bench_truth import rain_days

    leads = [h for h in load_cases()["leads_h"] if h <= hours]
    out = {}
    for spec in rules["terms"].values():
        if spec["metric"] == "acc":
            for region in spec["regions"]:
                k = f"f|{spec['truth']}|{spec['var']}|{region}|{spec['lead_h'][0]}|acc"
                out[k] = data[k]
        elif spec["metric"] == "ets":
            for t in spec["thresholds_mm_per_day"]:
                for v in "abcd":
                    out[f"r|all|{t:g}|{v}"] = sum(data[f"r|{s}_{e}|{t:g}|{v}"]
                                                   for s, e in rain_days(case_by_id(cid), hours))
        elif "family" in spec:
            for var in spec["vars"]:
                prefix = f"o|{spec['family']}|{var}|globe"
                counts = {h: data[f"{prefix}|{h}|n"] for h in leads}
                total = sum(counts.values())
                if total <= 0:
                    raise ValueError(f"{cid}: no {prefix} observations through hour {hours}")
                out[prefix + "|all|mse"] = sum(n * data[f"{prefix}|{h}|mse"]
                                                for h, n in counts.items() if n) / total
        else:
            prefix = f"f|{spec['truth']}|{spec['var']}|globe"
            out[prefix + "|all|mse"] = sum(data[f"{prefix}|{h}|mse"] for h in leads) / len(leads)
    return out


def proxy(stats, hours):
    rules = prefix_scorer(stats, hours)
    kept = {c: prefix_case(d, c, hours, rules) for c, d in stats.items()}
    return float(trials.composite(kept, scorer=rules)[0]), list(rules["terms"])


def agreement(estimates, target):
    """Tied predictions cannot choose between two recipes. Report them separately."""
    hits = misses = ties = 0
    for i, j in combinations(target, 2):
        product = (estimates[i] - estimates[j]) * (target[i] - target[j])
        if product == 0:
            ties += 1
        elif product > 0:
            hits += 1
        else:
            misses += 1
    best = max(estimates.values())
    chosen = [name for name, value in estimates.items() if value == best]
    return {"concordant": hits, "discordant": misses, "ties": ties, "screen_leaders": chosen,
            "worst_regret": max(target.values()) - min(target[k] for k in chosen)}


def evaluate(library, base, candidates, *, cases=None, screen_cases=None, leads=(24, 48, 72, 96)):
    if not candidates or not leads:
        raise ValueError("choose candidates and at least one lead")
    names = [base, *candidates]
    selected = [trials.resolve(library, name) for name in names]
    if len(set(map(id, selected))) != len(names):
        raise ValueError("the same trial appears twice")
    stats = {}
    for name, other in zip(candidates, selected[1:]):
        stats[base], stats[name] = trials.matched(selected[0], other, cases)
    ids = sorted(stats[base])
    subset = ids if screen_cases is None else [c["id"] for c in select_cases(screen_cases)]
    if len(set(subset)) != len(subset) or not set(subset) <= set(ids):
        raise ValueError("screen cases must be distinct and within the matched dev set")
    withheld = sorted(set(ids) - set(subset))

    def scores(group):
        return {name: float(trials.composite({c: rows[c] for c in group})[0]) for name, rows in stats.items()}

    def differences(values):
        return {name: value - values[base] for name, value in values.items()}

    target = differences(scores(ids))
    unseen = differences(scores(withheld)) if withheld else None
    rows = []
    for hour in dict.fromkeys(leads):
        raw = {}
        for name, cases_by_id in stats.items():
            raw[name], terms = proxy({c: cases_by_id[c] for c in subset}, hour)
        estimates = differences(raw)
        rows.append({"hours": hour, "terms": terms, "proxy_delta": estimates,
                     "against_full": agreement(estimates, target),
                     "against_other_cases": agreement(estimates, unseen) if unseen is not None else None})
    return {"base": base, "cases": ids, "screen_cases": subset, "other_cases": withheld,
            "full_delta": target, "other_cases_delta": unseen, "screens": rows,
            "scope": "Retrospective dev replay. The full target includes the screen cases. Pair counts share "
                     "recipes. No fitted weights, no time saving measured and no automatic rejection."}


def transfer(result, records, sources):
    """Use the exact exported weights and one common reference. Never silently drop a missing model."""
    from .bench import load_recipe
    from . import fast_data
    base = result["base"]
    if records[base]["recipe_id"] != load_recipe("default").recipe_id:
        raise ValueError("the fast reference is the default. Supply its matched 60 km trial as the base")
    predictions, seals, reference = {base: 0.}, {}, None
    for name, row in records.items():
        if name == base:
            continue
        weights = row["recipe"]["options"].get("ml.weights")
        matches = [r for r in sources if r["recipe_id"] == row["recipe_id"] and
                   weights and r["weights_sha256"] == weights]
        if not matches:
            raise ValueError(f"{name}: no matching fast receipt for this exact recipe and weights")
        for r in matches:
            score = r["score"]
            signature = {k: score[k] for k in ("reference", "reference_crps", "leads_h", "variables",
                                               "noise_std", "members", "noise_seed", "metric")}
            if r["held_out"] != list(fast_data.VALID) or (reference is not None and reference != signature):
                raise ValueError("fast trials must share held-out cases, variables, leads, noise and reference CRPS")
            reference = signature
            if not math.isfinite(score["skill"]) or predictions.get(name, score["skill"]) != score["skill"]:
                raise ValueError(f"{name}: inconsistent fast scores. Use one matched run family in the store")
            predictions[name] = score["skill"]
            seals.setdefault(name, []).append(r["receipt_sha256"])

    def compare_ranks(target):
        if target is None:
            return None
        models = {k: v for k, v in target.items() if k != base}
        return {"including_default": agreement(predictions, target),
                "between_models": agreement({k: predictions[k] for k in models}, models) if len(models) > 1 else None,
                "sign_reversals": [k for k in models if predictions[k] * target[k] < 0]}

    return {"skill": predictions, "receipts": seals, "against_full": compare_ranks(result["full_delta"]),
            "against_other_cases": compare_ranks(result["other_cases_delta"]),
            "scope": "Only nominated, paired recipes. Unconfirmed trials may rank differently. "
                     "Regret is measured in 60 km composite points."}


def _call(a):
    store = a.get("store", trials.DEFAULT_STORE)
    library = trials.inventory(store)
    result = evaluate(library, a["base"], a["candidates"], cases=a.get("cases"), screen_cases=a.get("screen_cases"),
                      leads=a.get("leads", (24, 48, 72, 96)))
    if a.get("fast"):
        from .fast import receipts
        records = {key: next(iter(trials.resolve(library, key).values())) for key in result["full_delta"]}
        result["fast"] = transfer(result, records, list(receipts(store)))
    return result


def _run(args):
    try:
        print(json.dumps(_call(vars(args)), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"hillclimb screen: {exc}", file=sys.stderr)
        return 2


def add_parsers(words):
    p = words.add_parser("screen", help="EXPERIMENTAL: check short leads and fewer cases against five-day rankings",
                         description="Replay trial statistics without a card. Inspect missed pairs, ties, "
                         "leader regret and performance on dev cases outside the screen.")
    p.add_argument("base", help="baseline id from trials list")
    p.add_argument("candidates", nargs="+", help="distinct candidate ids from trials list")
    p.add_argument("--store", default=trials.DEFAULT_STORE, help="trial library")
    p.add_argument("--cases", help="comma-separated matched dev cases for the five-day target")
    p.add_argument("--screen-cases", help="cases to use for the screen only (default all target cases)")
    p.add_argument("--fast", action="store_true", help="compare cached 120 km skill with confirmed 60 km "
                   "rankings and sign reversals. Use the default as base and registered exports as candidates")
    p.add_argument("--leads", nargs="+", type=int, default=[24, 48, 72, 96], help="prefix hours, multiples of 12")
    p.set_defaults(handler=_run)


TOOLS = [{
    "name": "screen",
    "description": "Replay shorter leads or fewer cases on dev trials. Compare recipe rankings, ties and lost "
                   "five-day gain, including on the remaining dev cases. With fast=true check the 120 km "
                   "ranking of confirmed exports and the default. Retrospective only. No card or submission.",
    "input_schema": {"type": "object", "required": ["base", "candidates"], "properties": {
        **{k: {"type": "string"} for k in ("store", "base", "cases", "screen_cases")},
        "fast": {"type": "boolean"}, "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "leads": {"type": "array", "items": {"type": "integer"}, "minItems": 1}}},
    "handler": _call,
}]
