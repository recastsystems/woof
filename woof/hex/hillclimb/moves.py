# SPDX-License-Identifier: Apache-2.0
"""Experimental recipe combinations and measured response of the five-day objective."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from . import bench, options, trials


def changes(base, move):
    if base.start != move.start:
        raise ValueError("use the same start to isolate an option change")
    keys = sorted(set(base.options) | set(move.options))
    return {k: move.options.get(k) for k in keys if base.options.get(k) != move.options.get(k)}


def combine(base, moves):
    """Three-way merge each complete candidate against the same canonical baseline."""
    merged = dict(base.options)
    owners = {}
    if len(moves) < 2:
        raise ValueError("combine needs at least two recipes")
    for move in moves:
        diff = changes(base, move)
        if not diff:
            raise ValueError(f"{move.recipe_id}: no change from the baseline")
        for k, v in diff.items():
            if k in owners:
                raise ValueError(f"{k} changed in both {owners[k]} and {move.recipe_id}. Use disjoint moves")
            owners[k] = move.recipe_id
            if k in move.options:
                merged[k] = v
            else:
                merged.pop(k)
    return bench.load_recipe({**base.canonical_doc(), "options": merged})


def _number(recipe, key):
    row = options.catalogue().get(key)
    if not row or not row["allowed"] or row["kind"] != "float":
        raise ValueError(f"{key}: need a settable float for a finite difference")
    value = recipe.options.get(key, row["default"])
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{key}: specify a numeric baseline value")
    return value


def bracket(base, key, step):
    if not math.isfinite(step) or step <= 0:
        raise ValueError("step must be finite and positive")
    value = _number(base, key)
    probes = [base.with_options({key: value + offset}) for offset in (-step, step)]
    if len({base.recipe_id, *(r.recipe_id for r in probes)}) != 3:
        raise ValueError(f"{key}: step does not produce distinct recipes")
    return probes


def response(rows, cases=None):
    """A score difference per unit of one option, or an interaction on a matched 2 x 2 design."""
    recipes = [bench.load_recipe(next(iter(arm.values()))["recipe"]) for arm in rows]
    base = recipes[0]
    if len(rows) == 2:
        diff = changes(base, recipes[1])
        if len(diff) != 1:
            raise ValueError(f"slope needs exactly one changed option. Found {sorted(diff)}")
        key = next(iter(diff))
        x, y = [_number(r, key) for r in recipes]
        dx = y - x
        if not dx or not math.isfinite(dx) or not math.isfinite(1 / dx):
            raise ValueError(f"{key}: endpoints need a finite nonzero separation")
        stats = trials.matched(*rows, cases)
        result = trials.contrast(stats, [-1, 1])
        interval = result["pooled_ci90"]
        result.update(option=key, endpoints=[x, y], slope=result["composite_delta"] / dx,
                      slope_ci90=sorted(v / dx for v in interval) if interval else None,
                      scope="Finite difference of the pooled five-day score per unit, over these endpoints only.")
    elif len(rows) == 4:
        if combine(base, recipes[1:3]).recipe_id != recipes[3].recipe_id:
            raise ValueError("the joint trial is not the exact combination of the two isolated moves")
        pairs = [trials.matched(rows[0], r, cases) for r in rows[1:]]
        result = trials.contrast([pairs[0][0], *(p[1] for p in pairs)], [1, -1, -1, 1])
        ref, a, b, joint = result["scores"]
        result.update(gain_a=a-ref, gain_b=b-ref, gain_joint=joint-ref,
                      scope="Interaction = joint - A - B + base. Positive means the combination gained more "
                            "than the sum of the isolated gains on these same cases.")
    else:
        raise ValueError("slope needs two arms and interaction needs four")
    return {**result, "recipes": [r.recipe_id for r in recipes]}


def action(a):
    op, names = a["action"], a["inputs"]
    if op in ("combine", "bracket"):
        if not names:
            raise ValueError("supply the baseline recipe")
        if a.get("cases"):
            raise ValueError("cases belong to slope or interaction")
        base = bench.load_recipe(names[0])
        if op == "combine":
            made = [combine(base, [bench.load_recipe(n) for n in names[1:]])]
        else:
            if len(names) != 1 or not a.get("option") or a.get("step") is None:
                raise ValueError("bracket needs one baseline, --option and --step")
            made = bracket(base, a["option"], a["step"])
        result = []
        for r in made:
            checks = bench.recipe_rules(r)
            if not checks["passed"]:
                raise ValueError(", ".join(checks["refusals"]))
            row = {"recipe_id": r.recipe_id, "recipe": r.canonical_doc()}
            if a.get("out"):
                directory = Path(a["out"])
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / (r.recipe_id + ".json")
                try:
                    with path.open("x", encoding="utf-8") as f:
                        f.write(r.canonical() + "\n")
                except FileExistsError:
                    if bench.load_recipe(path).canonical() != r.canonical():
                        raise ValueError(f"{path}: a different recipe is already there") from None
                row["path"] = str(path)
            result.append(row)
        return {"recipes": result}
    if {"slope": 2, "interaction": 4}.get(op) != len(names):
        raise ValueError("slope needs two trial ids, interaction needs base, A, B and joint ids in that order")
    library = trials.inventory(a.get("store", trials.DEFAULT_STORE))
    return response([trials.resolve(library, n) for n in names], a.get("cases"))


def _run(args):
    try:
        print(json.dumps(action(vars(args)), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"hillclimb moves: {exc}", file=sys.stderr)
        return 2


def add_parsers(words):
    p = words.add_parser("moves", help="EXPERIMENTAL: compose options and measure five-day slopes and interactions")
    subs = p.add_subparsers(dest="action", required=True)
    for op, inputs, about in (
            ("combine", "+", "baseline and two or more disjoint recipe files"),
            ("bracket", 1, "baseline recipe to perturb both ways"),
            ("slope", 2, "two matched trial ids differing in one float"),
            ("interaction", 4, "four matched trial ids in order base, A, B, combination")):
        sub = subs.add_parser(op, help=about, description=about)
        sub.add_argument("inputs", nargs=inputs, help=about)
        if op in ("combine", "bracket"):
            sub.add_argument("--out", help="also write canonical recipes to this directory")
            if op == "bracket":
                sub.add_argument("--option", required=True, help="settable float, for example mult.qv")
                sub.add_argument("--step", type=float, required=True, help="positive half width, never clipped")
        else:
            sub.add_argument("--store", default=trials.DEFAULT_STORE, help="dev trial library")
            sub.add_argument("--cases", help="explicit common dev subset")
        sub.set_defaults(handler=_run)


TOOLS = [{
    "name": "moves",
    "description": "combine complete recipe files against a common base, or bracket one float using option and "
                   "step. No card. For paired five-day slope give two trial IDs. For interaction give base, A, B, "
                   "joint trial IDs. Finite changes only. A single case gives no uncertainty interval.",
    "input_schema": {"type": "object", "required": ["action", "inputs"], "properties": {
        "action": {"enum": ["combine", "bracket", "slope", "interaction"]},
        "inputs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "option": {"type": "string"}, "step": {"type": "number"},
        **{k: {"type": "string"} for k in ("out", "store", "cases")}}},
    "handler": action,
}]
