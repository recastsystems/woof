# SPDX-License-Identifier: Apache-2.0
"""Opt-in waves of complete benchmark cases, one process and run folder per forecast."""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile

from . import bench, bench_receipt, trials
from .bench_common import dir_lock, select_cases, write_json


def _platform(library, like, execute):
    if like:
        if execute:
            raise ValueError("--like is for replay only. Execution uses the installed engine and local cards")
        return next(iter(trials.resolve(library, like).values()))["platform"]
    card = bench_receipt.card().get("class")
    if not execute and card in (None, "none"):
        return None
    return trials.panel(bench_receipt.packages(), card)


def _recipes(base, candidates):
    if not candidates:
        raise ValueError("supply at least one candidate")
    recipes = {}
    for source in [base, *candidates]:
        recipe = bench.load_recipe(source)
        checks = bench.recipe_rules(recipe)
        if not checks["passed"]:
            raise ValueError(", ".join(checks["refusals"]))
        if recipe.start is not None:
            raise ValueError("batch counts one forecast per job. Use bench run for starts with extra preparation runs")
        recipes.setdefault(recipe.recipe_id, recipe)
    if len(recipes) < 2:
        raise ValueError("all candidates are the canonical baseline")
    return recipes


def _slots(workers, devices):
    pool = os.environ.get("WOOF_HEX_HILLCLIMB_POOL", "").strip()
    if os.environ.get("WOOF_HEX_HILLCLIMB_IN_LEASE") == "1":
        raise ValueError("run batch outside a lease so each forecast can request its own card")
    if pool and devices is not None:
        raise ValueError("the configured pool assigns devices. Omit --devices")
    if pool:
        return [None] * workers
    if not devices:
        raise ValueError("configure WOOF_HEX_HILLCLIMB_POOL or name dedicated devices with --devices")
    ids = devices.split(",")
    if not all(x.isdecimal() for x in ids) or len(set(map(int, ids))) != len(ids):
        raise ValueError("dedicated devices must be distinct nonnegative card ordinals")
    if len(ids) != workers:
        raise ValueError("set --workers to the number of dedicated devices")
    return ids


def _forecast(store, work, root, recipe, tid, cid, slot):
    # A second local batch can arrive while the first has this case queued.
    with dir_lock(Path(store) / "locks" / tid / cid):
        if cid in trials.inventory(store).get(tid, {}):
            return {"state": "reused"}
        parent = Path(work) / tid / cid
        parent.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=parent, prefix="run-")).resolve()
        write_json(run / "recipe.json", recipe.canonical_doc())
        env = dict(os.environ)
        if slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = slot
        command = [sys.executable, "-m", "woof.hex", "hillclimb", "bench", "run", str(run / "recipe.json"),
                   "--cases", cid, "--out", str(run)]
        if root:
            command.extend(["--root", str(root)])
        with (run / "batch.log").open("w") as log:
            proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            tail = (run / "batch.log").read_text(errors="replace")[-800:]
            raise ValueError(f"{cid} {recipe.recipe_id} exited {proc.returncode}, see {run}/batch.log: {tail}")
        added = trials.add(store, run, root)
        if len(added) != 1 or added[0]["trial"] != tid or added[0]["case"] != cid:
            raise ValueError(f"{run}: run platform or case differed from the planned trial")
        return {"state": "ran", "receipt": str(run / "receipt.json")}


def _dispatch(jobs, recipes, slots, store, work, root):
    pool = queue.Queue()
    for device in slots:
        pool.put(device)

    def worker(job):
        slot = pool.get()
        try:
            return _forecast(store, work, root, recipes[job["recipe"]], job["trial"], job["case"], slot)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return {"state": "failed", "reason": str(exc)}
        finally:
            pool.put(slot)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as executor:
        for job, result in zip(jobs, executor.map(worker, jobs)):
            job.update(result)


def batch(base, candidates, cases, *, store=trials.DEFAULT_STORE, work="hillclimb/batch", root=None,
          workers=1, devices=None, wave=1, max_new=None, stop_below=None, min_pairs=3, execute=False, like=None):
    if not isinstance(execute, bool):
        raise ValueError("execute must be a boolean")
    if workers < 1 or wave < 1 or min_pairs < 2 or (max_new is not None and max_new < 0):
        raise ValueError("need positive workers and wave, min_pairs >= 2 and a nonnegative new forecast limit")
    if stop_below is not None and not math.isfinite(stop_below):
        raise ValueError("stop_below must be finite")
    ids = [c["id"] for c in select_cases(cases)]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate dev case in batch")
    recipes = _recipes(base, candidates)
    baseline, *active = recipes
    library = trials.inventory(store)
    platform = _platform(library, like, execute)
    tids = {rid: trials.trial_id(rid, platform) if platform else None for rid in recipes}
    if execute:
        slots = _slots(workers, devices)
    report = {"execute": execute, "platform": platform, "baseline": baseline, "cases": ids,
              "distinct_recipes": len(recipes), "duplicates": 1 + len(candidates) - len(recipes),
              "waves": [], "stopped": {}, "pairs": {}, "max_new": max_new, "status": "complete" if execute else "plan"}
    new = 0
    for start in range(0, len(ids), wave):
        if not active:
            break
        group = ids[start:start + wave]
        jobs = []
        for cid in group:
            for rid in (baseline, *active):
                tid = tids[rid]
                cached = cid in library.get(tid, {})
                if cached:
                    state = "reused"
                elif max_new is not None and new >= max_new:
                    state = "deferred"
                else:
                    state = "planned"
                    new += 1
                jobs.append({"case": cid, "recipe": rid, "trial": tid, "state": state})
        report["waves"].append(jobs)
        due = [j for j in jobs if j["state"] == "planned"]
        if execute and due:
            _dispatch(due, recipes, slots, store, work, root)
            library = trials.inventory(store)
        if any(j["state"] == "failed" for j in jobs):
            report["status"] = "failed"
            break
        complete = ids[:start + len(group)]
        for rid in active.copy():
            a, b = (library.get(tids[k], {}) for k in (baseline, rid))
            if not all(c in a and c in b for c in complete):
                continue
            result = trials.pair(a, b, ",".join(complete))
            report["pairs"][rid] = result
            if (stop_below is not None and len(complete) >= min_pairs and len(complete) < len(ids)
                    and result["pooled_ci90"][1] < stop_below):
                report["stopped"][rid] = {"after": complete, "upper": result["pooled_ci90"][1],
                                          "below": stop_below, "skipped": [c for c in ids[len(complete):] if c not in b]}
                active.remove(rid)
        if any(j["state"] == "deferred" for j in jobs) and execute:
            report["status"] = "limit"
            break
    all_jobs = [j for group in report["waves"] for j in group]
    report["counts"] = {state: sum(j["state"] == state for j in all_jobs)
                        for state in ("planned", "ran", "failed", "reused", "deferred")}
    return report


def _run(args):
    try:
        result = batch(**{k: getattr(args, k) for k in PROPERTIES})
        print(json.dumps(result, indent=2, allow_nan=False))
        return 4 if result["status"] == "failed" else 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"hillclimb batch: {exc}", file=sys.stderr)
        return 2


PROPERTIES = {
    "base": {"type": "string", "description": "baseline recipe file or default"},
    "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                   "description": "candidate recipe files, deduplicated by canonical id"},
    "cases": {"type": "string", "description": "dev or an ordered comma-separated dev list"},
    "store": {"type": "string", "default": trials.DEFAULT_STORE, "description": "case library"},
    "work": {"type": "string", "default": "hillclimb/batch", "description": "new bench run folders"},
    "root": {"type": "string", "description": "benchmark root"},
    "workers": {"type": "integer", "default": 1, "description": "concurrent processes, one pool lease per forecast"},
    "devices": {"type": "string", "description": "dedicated card ordinals separated by commas, without a pool"},
    "wave": {"type": "integer", "default": 1, "description": "complete cases per decision, in the supplied order"},
    "max_new": {"type": "integer", "description": "maximum new recipe-case jobs per invocation"},
    "stop_below": {"type": "number", "description": "drop if paired pooled 90% upper end falls below this gain"},
    "min_pairs": {"type": "integer", "default": 3, "description": "minimum pairs before optional dropping (>=2)"},
    "like": {"type": "string", "description": "preview using this stored trial's engine and card"},
    "execute": {"type": "boolean", "default": False, "description": "actually run missing jobs (default preview)"},
}


def add_parsers(words):
    p = words.add_parser("batch", help="EXPERIMENTAL: preview or run matched dev cases in parallel waves",
                         description="Model recipes only. Preview by default. Stopping between waves is an optional "
                         "search heuristic, not a significance test. Reissue the command to reuse completed cases.")
    for name, spec in PROPERTIES.items():
        # argparse interpolates percent signs. Keep the shared MCP text literal.
        kw = {"help": spec["description"].replace("%", "%%")}
        if name in ("base", "candidates"):
            p.add_argument(name, **kw, **({"nargs": "+"} if name == "candidates" else {}))
        else:
            if spec["type"] == "boolean":
                kw["action"] = "store_true"
            elif spec["type"] in ("integer", "number"):
                kw["type"] = int if spec["type"] == "integer" else float
            p.add_argument("--" + name.replace("_", "-"), required=name == "cases",
                           default=spec.get("default"), **kw)
    p.set_defaults(handler=_run)


TOOLS = [{
    "name": "batch",
    "description": "Preview matched dev jobs and prior results. Only execute=true spends card time. Set max_new "
                   "to cap new jobs. Use a homogeneous card pool or dedicated ordinals. Optional stopping uses "
                   "the paired upper bound as a search heuristic. Inspect status and per-job failures.",
    "input_schema": {"type": "object", "required": ["base", "candidates", "cases"], "properties": PROPERTIES,
                     "additionalProperties": False},
    "handler": lambda a: batch(**a),
}]
