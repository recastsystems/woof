# SPDX-License-Identifier: Apache-2.0
"""The climb: propose a recipe, run it on dev cases, score it, take a gradient, repeat (EXPERIMENTAL).

    woof hex hillclimb propose [--climb DIR] [--out RECIPE.json]
    woof hex hillclimb run RECIPE.json --cases dev|ID,ID [--climb DIR] [--keep-output]
    woof hex hillclimb score [RECIPE_ID] [--climb DIR]
    woof hex hillclimb grad [RECIPE_ID] --case ID [--component NAME] [--climb DIR]
    woof hex hillclimb status [--climb DIR] [--json]

A climb is one folder (default ``./hillclimb``) holding ``climb.json`` (the stop rule, and a budget in card-hours when one was given),
``log.jsonl`` (every recipe, run, score, gradient and refusal, one JSON object a line, appended only),
``recipes/<recipe_id>.json`` and ``receipts/<recipe_id>.json``.  Forecast output is deleted once its receipt is
written unless ``--keep-output`` is given: the receipt keeps each output file's SHA-256, which is what ``hillclimb
verify`` checks a rerun against.

The forecasts and the scorer are the bench core's (:mod:`.bench`: ``run_cases``, ``score_runs``,
``write_receipt``); a card is taken through the host's pool runner (``WOOF_HEX_POOL_RUN``) for the forecast part
only.  ``run`` and ``score`` refuse test cases: the test split is scored once, by ``hillclimb bench submit``.

THE GRADIENT. ``grad`` runs ``woof hex param-grad --suite gfs_v17`` on the case's start: dJ/d(alpha_f) for the 13
tendency multipliers (``mult.<f>``), J the mean of a window metric (theta, qv or ps) over the scorer component's
region and levels, taken at alpha = 1.  The squared bias b^2 of that component has gradient 2 b dJ_lead/d(alpha);
the window (a few steps) is shorter than the component's lead, so dJ_lead/d(alpha) is estimated as dJ/d(alpha) times
lead / window (a tendency's effect grown linearly), and that factor is written down as an estimate.  The proposed
step is the Gauss-Newton step that removes the bias under that estimate, capped at ``--max-step`` per multiplier;
whether it helps is decided by running it, not by the gradient.  The gradient is taken from the same cycle on the
finest mesh where such a window was run on a card like this one (gfs_v17_door.WINDOWS_RUN), and labelled a coarse-mesh
direction.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..case_interval import widen
from . import options as O
from . import pool
from . import recipe as R
from ..netcdf_lock import NETCDF

LOG = "log.jsonl"
CONFIG = "climb.json"
#: ``budget_card_hours`` None: no limit; ``--budget`` sets one.  ``est_seconds_per_case`` None: this climb's own last
#: runs, else the measured 60 km rate of the card (:func:`case_seconds`).
DEFAULTS = {"budget_card_hours": None, "patience": 3, "max_steps": 12, "cases": "dev", "bootstrap": 2000,
            "seed": 20261218, "lease_vram_mib": 31600, "lease_host_mib": 40000, "est_seconds_per_case": None,
            "max_step": 0.05, "min_step": 0.005}
#: What a climb folder of woof hex 0.7.13 and before wrote for a budget nobody had asked for: 4 card-hours beside a
#: guess of 1,800 s a case, under which one pass over the 20 default cases was refused.  Read as "not set".
OLD_DEFAULTS = {"budget_card_hours": 4.0, "est_seconds_per_case": 1800}
#: The environment word naming the host's card queue (:mod:`.pool`); unset, the visible card is used.
POOL_RUN_ENV = pool.ENV
#: Window metric of the gfs_v17 derivative door for a scorer variable (woof.hex.ad.gfs_v17_door.METRICS).
METRIC_OF_VAR = {"t": "theta", "t2m": "theta", "temp": "theta", "temperature": "theta", "theta": "theta",
                 "q": "qv", "qv": "qv", "q2m": "qv", "td2m": "qv", "rh": "qv", "spfh": "qv",
                 "mslp": "ps", "ps": "ps", "psfc": "ps", "prmsl": "ps"}
#: Regions by name: lat0, lat1, lon0, lon1 (the door's --box).
REGION_BOX = {"global": "-90,90,-180,180", "globe": "-90,90,-180,180", "nh": "20,90,-180,180",
              "sh": "-90,-20,-180,180", "tropics": "-20,20,-180,180", "nhx": "20,90,-180,180",
              "shx": "-90,-20,-180,180", "conus": "24,50,-125,-66", "na": "15,75,-170,-50",
              "europe": "35,72,-12,42", "eu": "35,72,-12,42", "asia": "10,60,60,150", "arctic": "60,90,-180,180",
              "antarctic": "-90,-60,-180,180", "australia": "-45,-10,110,155"}
#: mesh -> (global row, step seconds, free card MiB the 60 km window needs: priced 88,871 MiB, a 96 GB class card).
GRAD_MESH = {"x1.163842": ("global-60km", 360.0, 82_000), "x1.40962": ("global-120km", 720.0, 0)}
#: x1.163842's shape, for the door's own host price
NATIVE_SHAPE = {"cells": 163_842, "edges": 491_520, "levels": 55}
#: Host MiB of the 60 km window by steps where the door's own price function is absent (a build before
#: woof hex 0.7.12): its prices with a full 96 GB card's tape share, 1 and 2 steps, and the step
#: between them beyond that.
NATIVE_HOST_FALLBACK = (62_042, 71_317)


#: (WOOF) the hex command line as this installation starts it.  The engine starts its own program, gpuwm-hex; the rename
#: made that one word, "woof hex", which is no program, so no gradient of a climb and no start for one could run.
HEX_DOOR = (sys.executable, "-m", "woof.hex.cli")


class ClimbError(RuntimeError):
    """A refusal of the climb (budget, stop rule, test split, missing bench); nothing ran on a card.  Exit 3."""


class ClimbRanError(ClimbError):
    """Card time was spent and the step still did not finish (the leased run failed, or the scorer gave no
    composite).  Exit 4, so a caller that charges for card time can tell it from a refusal (exit 3)."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bench():
    try:
        from . import bench
    except ImportError as error:
        raise ClimbError("hillclimb run/score need the bench core (woof.hex.hillclimb.bench: cases, runner and "
                         f"scorer), which this build does not carry: {error}") from None
    return bench


class Climb:
    """One climb folder.  Every public method appends what it did to ``log.jsonl``."""

    def __init__(self, folder: str | os.PathLike = "hillclimb", **config: Any):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / CONFIG
        stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        kept = dict(stored)
        if all(stored.get(key) == value for key, value in OLD_DEFAULTS.items()):
            kept = {k: v for k, v in stored.items() if k not in OLD_DEFAULTS}
        self.config = {**DEFAULTS, **kept, **{k: v for k, v in config.items() if v is not None}}
        if self.config != stored:
            path.write_text(json.dumps(self.config, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    # ---- the log ---------------------------------------------------------------------------------------------
    def log(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {"at": _now(), "kind": kind, **fields}
        with (self.dir / LOG).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
        return event

    def events(self, kind: str | None = None) -> list[dict[str, Any]]:
        path = self.dir / LOG
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if kind is None or r["kind"] == kind]

    def save_recipe(self, recipe: R.Recipe) -> Path:
        path = self.dir / "recipes" / f"{recipe.recipe_id}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(recipe.to_json(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def recipe(self, recipe_id: str) -> R.Recipe:
        return R.load(self.dir / "recipes" / f"{recipe_id}.json")

    # ---- money -----------------------------------------------------------------------------------------------
    def spent_card_hours(self) -> float:
        return sum(float(e.get("card_seconds") or 0.0) for e in self.events() if e["kind"] in ("run", "grad")) / 3600

    def left_card_hours(self) -> float | None:
        """Card-hours left of the budget; None when no budget was given."""
        budget = self.config.get("budget_card_hours")
        return None if budget is None else float(budget) - self.spent_card_hours()

    def scored(self) -> list[dict[str, Any]]:
        return [e for e in self.events("score") if e.get("composite") is not None]

    def incumbent(self) -> dict[str, Any] | None:
        """The best scored recipe so far, or None.

        A composite is a mean over the cases it was scored on, and the cases differ in difficulty by more than recipes
        do. Two recipes scored on the same cases are ranked by their composites; on different cases a later one takes
        over only with a gain on the cases both ran, and with none in common the earlier one stays.  Each recipe stands
        with its widest run and the widest are compared first: a recipe that won on three cases alone would otherwise be
        the measure for the next one, and a recipe worse than the default on all 20 could become the best."""
        widest: dict[Any, dict[str, Any]] = {}
        for row in self.scored():
            held = widest.get(row["recipe_id"])
            if held is None or len(row.get("cases") or ()) >= len(held.get("cases") or ()):
                widest[row["recipe_id"]] = row
        best = None
        for row in sorted(widest.values(), key=lambda event: -len(event.get("cases") or ())):
            if best is None or self._beats(row, best):
                best = row
        return best

    def _beats(self, row: Mapping[str, Any], best: Mapping[str, Any]) -> bool:
        a, b = set(row.get("cases") or ()), set(best.get("cases") or ())
        if a == b or not a or not b:
            return row["composite"] > best["composite"]
        if row["recipe_id"] == best["recipe_id"]:
            return len(a) > len(b)
        mean = paired_delta(self._scores(row), self._scores(best), resamples=1)["mean"]
        return mean is not None and mean > 0.0

    @staticmethod
    def _scores(event: Mapping[str, Any]) -> dict[str, Any]:
        receipt = json.loads(Path(event["receipt"]).read_text(encoding="utf-8"))
        return receipt.get("scores", receipt)

    def stop_reason(self) -> str | None:
        cfg = self.config
        if self.left_card_hours() is not None and self.left_card_hours() <= 0.0:
            return f"budget spent: {self.spent_card_hours():.2f} of {cfg['budget_card_hours']} card-hours"
        scores = self.scored()
        if len(scores) - 1 >= int(cfg["max_steps"]):
            return f"max_steps {cfg['max_steps']} reached"
        streak = 0
        for event in scores[1:]:
            streak = 0 if event.get("improves") else streak + 1
        if streak >= int(cfg["patience"]):
            return (f"stop rule: the last {streak} scored recipes did not beat the incumbent beyond its paired "
                    "bootstrap range (patience {})".format(cfg["patience"]))
        return None

    # ---- cases -----------------------------------------------------------------------------------------------
    def case_ids(self, spec: str) -> list[str]:
        bench = _bench()
        dev = list(bench.case_ids("dev"))
        test = set(bench.case_ids("test"))
        ids = dev if spec == "dev" else [c.strip() for c in spec.split(",") if c.strip()]
        bad = sorted(set(ids) & test)
        if bad or spec == "test":
            raise ClimbError(f"{bad or 'test'}: test cases are scored once, by `hillclimb bench submit`; a climb "
                             "runs and scores dev cases only")
        unknown = sorted(set(ids) - set(dev))
        if unknown:
            raise ClimbError(f"{unknown}: not dev cases (woof hex hillclimb bench cases --split dev)")
        return ids

    # ---- propose ---------------------------------------------------------------------------------------------
    def propose(self) -> R.Recipe:
        """The next recipe: the default first; then a pending gradient step; then the next untried single move."""
        tried = {e["recipe_id"] for e in self.events("run")} | {e["recipe_id"] for e in self.events("score")}
        base = R.default()
        if base.recipe_id not in tried:
            return self._proposed(base, "the bench default (every climb scores it first)")
        best = self.incumbent()
        current = self.recipe(best["recipe_id"]) if best else base
        scores = {e["recipe_id"]: e for e in self.scored()}
        for grad in reversed(self.events("grad")):
            if not grad.get("step"):
                continue
            origin = self.recipe(grad["recipe_id"])
            # A line search along the gradient's step from the recipe it was taken at: the step itself, then twice
            # it when the step beat its origin beyond the bootstrap range, or half of it when it did not.
            first = self._along(origin, grad, 1.0)
            if first.recipe_id not in tried:
                return self._proposed(first, f"Gauss-Newton step on the multipliers ({grad['grad_id']})")
            if first.recipe_id in scores:
                factor = 2.0 if scores[first.recipe_id].get("improves") else 0.5
                follow = self._along(origin, grad, factor)
                if follow.recipe_id not in tried:
                    return self._proposed(follow, f"line search: {factor:g} x the step of {grad['grad_id']} "
                                                  f"({'it improved' if factor > 1 else 'it did not improve'})")
        for option_id, value, why in self._moves(current):
            try:
                candidate = current.with_options({option_id: value}, note=why)
            except R.RecipeError:
                continue
            if candidate.recipe_id not in tried and candidate.recipe_id != current.recipe_id:
                return self._proposed(candidate, why)
        raise ClimbError("no untried single move is left from the incumbent; write a recipe by hand")

    def _along(self, origin: R.Recipe, grad: Mapping[str, Any], factor: float) -> R.Recipe:
        """``origin`` moved ``factor`` times the gradient's step.  A multiplier whose step is under ``min_step`` (0.005)
        is left where it is: a change that small moves the forecast by less than its own rounding over a 5-day run, and
        every extra option is one more way to fit the dev cases."""
        changes = {}
        floor = float(self.config.get("min_step", 0.0))
        for field, delta in grad["step"].items():
            if abs(float(delta)) < floor:
                continue
            value = float(origin.options.get(f"mult.{field}", 1.0)) + factor * float(delta)
            changes[f"mult.{field}"] = round(min(1.5, max(0.5, value)), 6)
        return origin.with_options(changes, note=f"{factor:g} x the step of {grad['grad_id']}")

    def _proposed(self, recipe: R.Recipe, why: str) -> R.Recipe:
        self.save_recipe(recipe)
        self.log("propose", recipe_id=recipe.recipe_id, why=why, recipe=recipe.to_json())
        return recipe

    def _moves(self, current: R.Recipe):
        """Single changes from the incumbent, physics multipliers first, then dynamics, then numerics."""
        rows = O.catalogue()
        order = {"physics": 0, "dynamics": 1, "numerics": 2}
        allowed = sorted((r for r in rows.values() if r["allowed"] and r["class"] in order),
                         key=lambda r: (order[r["class"]], not r["id"].startswith("mult."), r["id"]))
        for row in allowed:
            now = current.options.get(row["id"], row.get("default"))
            values = row.get("values") or (row.get("choices") if row["kind"] == "enum" else None)
            if values:
                for value in values:
                    if value != now:
                        yield row["id"], value, f"try {row['id']}={value!r} (was {now!r})"
            elif row["kind"] == "float" and isinstance(now, (int, float)):
                for factor in (1.05, 0.95) if row["id"].startswith("mult.") else (1.25, 0.8):
                    yield row["id"], round(now * factor, 6), f"try {row['id']} x{factor}"
            elif row["kind"] == "bool" and isinstance(now, bool):
                yield row["id"], not now, f"try {row['id']}={not now}"

    # ---- run -------------------------------------------------------------------------------------------------
    def run(self, recipe: R.Recipe | Mapping | str, cases: str | Sequence[str] | None = None, *,
            devices: str | None = None, keep_output: bool = False, lease: bool = True) -> dict[str, Any]:
        """Run a recipe on dev cases, score it and write its receipt; returns the score event."""
        recipe = R.load(recipe)
        reason = self.stop_reason()
        if reason:
            raise ClimbError(f"the climb has stopped ({reason}); `hillclimb status` says why")
        ids = self.case_ids(cases if isinstance(cases, str) else ",".join(cases) if cases else self.config["cases"])
        est = self._estimate_seconds(len(ids))
        left = self.left_card_hours()
        if left is not None and est > left * 3600:
            raise ClimbError(f"this run is estimated at {est / 3600:.2f} card-hours and {left:.2f} are left of the "
                             f"--budget of {self.config['budget_card_hours']}; name fewer cases, or a larger budget")
        print(f"[hillclimb] {len(ids)} case(s), about {est / 3600:.1f} card-hours ({est / len(ids) / 60:.0f} min a case)"
              + ("" if left is None else f", {left:.2f} left of the budget"), file=sys.stderr, flush=True)
        self.save_recipe(recipe)
        out = self.dir / "runs" / recipe.recipe_id
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        t0 = time.monotonic()
        result = self._run_cases(recipe, ids, out, devices=devices, lease=lease, est=est, keep_output=keep_output)
        card_seconds = float(result.get("card_seconds", time.monotonic() - t0))
        run_dirs = result["run_dirs"]
        self.log("run", recipe_id=recipe.recipe_id, cases=ids, card_seconds=card_seconds,
                 seconds_per_case=card_seconds / max(1, len(ids)), out=dict(run_dirs))
        return self.score(recipe.recipe_id, run_dirs=run_dirs, card_seconds=card_seconds, keep_output=keep_output)

    def _estimate_seconds(self, n_cases: int) -> float:
        per = [float(e["seconds_per_case"]) for e in self.events("run") if e.get("seconds_per_case")]
        if per:
            return n_cases * sum(per[-3:]) / len(per[-3:])
        return n_cases * float(self.config.get("est_seconds_per_case") or case_seconds())

    def _run_cases(self, recipe: R.Recipe, ids: list[str], out: Path, *, devices, lease: bool,
                   est: float, keep_output: bool = False) -> dict[str, Any]:
        prefix = self._lease(f"hillclimb-{recipe.recipe_id}", est) if lease else []
        if not prefix:
            t0 = time.monotonic()
            run_dir = _bench().run_cases(recipe, ids, str(out), devices=devices, keep_output=keep_output)
            return {"run_dirs": _run_dirs(run_dir, ids), "card_seconds": time.monotonic() - t0}
        result = out / "lease-result.json"
        command = [*prefix, sys.executable, "-m", "woof.hex", "hillclimb", "run",
                   str(self.dir / "recipes" / f"{recipe.recipe_id}.json"), "--cases", ",".join(ids),
                   "--inside-lease", str(result)] + (["--devices", devices] if devices else []) + (
                   ["--keep-output"] if keep_output else [])
        proc = subprocess.run(command, env={**os.environ, "WOOF_HEX_HILLCLIMB_CLIMB": str(self.dir),
                                            "WOOF_HEX_HILLCLIMB_IN_LEASE": "1"})
        if proc.returncode != 0 or not result.exists():
            self.log("failed", recipe_id=recipe.recipe_id, what="run", exit=proc.returncode)
            raise ClimbRanError(f"the leased run of {recipe.recipe_id} exited {proc.returncode}; its log is the "
                                "pool runner's output above")
        return json.loads(result.read_text(encoding="utf-8"))

    def _lease(self, name: str, est: float) -> list[str]:
        return pool.prefix(name, est_s=est, vram_mib=self.config["lease_vram_mib"],
                           host_mib=self.config["lease_host_mib"])

    # ---- score -----------------------------------------------------------------------------------------------
    def score(self, recipe_id: str, *, run_dirs: Mapping[str, str] | None = None, card_seconds: float = 0.0,
              keep_output: bool = False, imported: bool = False, rescore: bool = False) -> dict[str, Any]:
        """Score a recipe's run folders (or re-read its receipt).  ``imported``: the folders were made elsewhere (the
        bench core's own default run, or a rented card running ``hillclimb bench run``): they are scored as they
        are, their test-split refusal and card time are logged, and they are never deleted here."""
        recipe = self.recipe(recipe_id)
        if run_dirs is not None and imported and not rescore:
            ids = self.case_ids(",".join(sorted(run_dirs)))
            self.log("run", recipe_id=recipe_id, cases=ids, card_seconds=float(card_seconds),
                     seconds_per_case=float(card_seconds) / max(1, len(ids)) if card_seconds else None,
                     imported=True, out={k: str(v) for k, v in run_dirs.items()})
            keep_output = True
        receipt_path = self.dir / "receipts" / f"{recipe_id}.json"
        if run_dirs is None:
            if not receipt_path.exists():
                raise ClimbError(f"{recipe_id}: no receipt; run it first")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        else:
            bench = _bench()
            scores = bench.score_runs(dict(run_dirs), split="dev")
            receipt_path.parent.mkdir(exist_ok=True)
            receipt = bench.write_receipt(recipe, dict(run_dirs), scores, card_seconds, str(receipt_path))
            if not keep_output:
                for path in set(Path(p) for p in run_dirs.values()):
                    shutil.rmtree(path, ignore_errors=True)
                shutil.rmtree(self.dir / "runs" / recipe_id, ignore_errors=True)
        scores = receipt.get("scores", receipt)
        if scores.get("composite") is None:
            # The scorer's references are not frozen yet: its components (bias, RMSE, ACC per field, region and
            # lead) are final, the composite is not.  The receipt is kept, a pending score is logged (not counted by
            # scored(), so no comparison is made on it), and `score ID --rescore` recomputes it from the same reduced
            # folders once the references exist; grad can already use its bias components.
            return self.log("score", recipe_id=recipe_id, composite=None, receipt=str(receipt_path),
                            receipt_sha256=receipt.get("receipt_sha256"),
                            pending="the scorer's references are not frozen yet: components final, no composite; "
                                    "`hillclimb score ID --rescore` once they are")
        event = {"recipe_id": recipe_id, "composite": float(scores["composite"]),
                 "composite_ci90": scores.get("composite_ci90"), "receipt": str(receipt_path),
                 "receipt_sha256": receipt.get("receipt_sha256"), "cases": sorted((scores.get("per_case") or {}))}
        best = self.incumbent()
        if best is not None and best["recipe_id"] != recipe_id:
            delta = paired_delta(scores, self._scores(best),
                                 resamples=int(self.config["bootstrap"]), seed=int(self.config["seed"]))
            event.update({"against": best["recipe_id"], "delta": delta,
                          "improves": bool(delta["ci90"][0] > 0.0) if delta.get("ci90") else
                          bool(delta["mean"] is not None and delta["mean"] > 0.0)})
        return self.log("score", **event)

    def rescore(self, recipe_id: str) -> dict[str, Any]:
        """Score a recipe again from the folders its last run recorded (after the scorer's references froze)."""
        runs = [e for e in self.events("run") if e["recipe_id"] == recipe_id and isinstance(e.get("out"), Mapping)]
        if not runs:
            raise ClimbError(f"{recipe_id}: no run with recorded case folders to score again")
        return self.score(recipe_id, run_dirs=runs[-1]["out"], card_seconds=0.0, keep_output=True, rescore=True)

    # ---- gradient --------------------------------------------------------------------------------------------
    def grad(self, recipe_id: str | None = None, *, case: str, component: str | None = None, steps: int = 2,
             mesh: str | None = None, lease: bool = True, max_step: float | None = None,
             chunk_cols: int | None = None, from_dir: str | os.PathLike | None = None,
             card_seconds: float = 0.0) -> dict[str, Any]:
        """Run param-grad on a case's start and turn it into a step on the multipliers.

        ``from_dir``: a param-grad output folder made elsewhere (a rented 96 GB card running the 60 km window while
        the climb runs at home): its receipt is read instead of running the door; ``mesh`` and ``steps`` must say
        what it ran, and its own receipt's region and levels are recorded."""
        best = self.incumbent()
        recipe_id = recipe_id or (best["recipe_id"] if best else None) or R.default().recipe_id
        scored = [e for e in self.events("score") if e["recipe_id"] == recipe_id and e.get("receipt")]
        if not scored:
            raise ClimbError(f"{recipe_id}: not scored yet")
        self.case_ids(case)
        receipt = json.loads(Path(scored[-1]["receipt"]).read_text(encoding="utf-8"))
        comp = pick_component(receipt.get("scores", receipt), component)
        metric, level = component_target(comp)
        if metric is None:
            raise ClimbError(f"component {comp.get('var')!r}: the gfs_v17 derivative door's metrics are theta, qv "
                             "and ps; name a temperature, humidity or pressure component with --component")
        if from_dir is not None and not mesh:
            raise ClimbError("--from needs --mesh (and --steps) naming what the param-grad run used")
        mesh = mesh or grad_mesh(steps, metric)
        row, window_dt = GRAD_MESH[mesh][:2]
        if from_dir is not None:
            return self._grad_event(recipe_id, case, comp, metric, mesh, window_dt, steps, Path(from_dir), None,
                                    None, 0, float(card_seconds), max_step, imported=True)
        start = self._grad_start(case, row)
        box = REGION_BOX.get(str(comp.get("region", "global")).lower(), REGION_BOX["global"])
        levels = None if metric == "ps" else model_levels(start, level)
        out = self.dir / "grads" / f"{recipe_id}-{case}-{metric}-{len(self.events('grad'))}"
        if out.exists():
            shutil.rmtree(out)
        command = [*HEX_DOOR, "param-grad", "--suite", "gfs_v17", "--mesh", mesh, "--init", str(start),
                   "--steps", str(steps), "--metric", metric, "--box", box, "--out", str(out)]
        if levels:
            command += ["--levels", levels]
        if chunk_cols:   # unset, the door fits its physics chunk to the card's free memory itself
            command += ["--chunk-cols", str(int(chunk_cols))]
        env = {k: v for k, v in os.environ.items() if k != O.TENDENCY_ENV}
        if lease:
            command = self._lease(f"hillclimb-grad-{recipe_id}", 7200) + command
        t0 = time.monotonic()
        proc = subprocess.run(command, env=env)
        card_seconds = time.monotonic() - t0
        return self._grad_event(recipe_id, case, comp, metric, mesh, window_dt, steps, out, box, levels,
                                proc.returncode, card_seconds, max_step)

    def _grad_event(self, recipe_id, case, comp, metric, mesh, window_dt, steps, out: Path, box, levels, exit_code,
                    card_seconds, max_step, imported: bool = False) -> dict[str, Any]:
        doc = _read_param_receipt(out)
        if imported:
            if not doc:
                raise ClimbError(f"{out}: no param-grad receipt.json")
            where = doc.get("metric") or {}
            if where.get("name") not in (None, metric):
                raise ClimbError(f"{out}: its metric is {where.get('name')!r}, the component needs {metric!r}")
            box, levels = where.get("region"), where.get("levels")
            exit_code = doc.get("exit", 0)
            window = doc.get("window")
            if isinstance(window, Mapping):
                for key, expected in (("case", case), ("mesh", mesh), ("steps", steps), ("dt_s", window_dt)):
                    if key in window and window[key] != expected:
                        raise ClimbError(f"{out}: imported {key}={window[key]!r}, expected {expected!r}")
        params = doc.get("params") or {}
        gradient = params.get("gradient") or {}
        withheld = set(params.get("not_offered") or {})
        if imported and exit_code:
            # Interrupted imports can contain raw derivatives for unchecked parameters.
            # Only a positive individual check can justify using one of them in a proposal.
            from ..ad.gfs_v17_verdict import OFFERED
            alone = (doc.get("check") or {}).get("alone") or {}
            for name in gradient:
                row = alone.get(name)
                if isinstance(row, Mapping):
                    offered = row.get("offered") is True and not row.get("smooth_only")
                else:
                    offered = str(row).split(":", 1)[0] in OFFERED
                if not offered:
                    withheld.add(name)
            gradient = {k: v for k, v in gradient.items() if k not in withheld}
        lead_s = float(comp.get("lead_h") or 0) * 3600.0
        window_s = steps * window_dt
        scale = (lead_s / window_s) if lead_s > 0 else 1.0
        bias = float(comp["value"]) if comp.get("metric") == "bias" else float(comp.get("bias", 0.0))
        sens = {f: g * scale for f, g in gradient.items()}
        norm2 = sum(v * v for v in sens.values())
        cap = float(max_step if max_step is not None else self.config["max_step"])
        step = {}
        if norm2 > 0 and bias:
            for f, v in sens.items():
                step[f] = max(-cap, min(cap, -bias * v / norm2))
        grad_id = f"g-{recipe_id}-{len(self.events('grad'))}"
        event = self.log(
            "grad", grad_id=grad_id, recipe_id=recipe_id, case=case, mesh=mesh,
            coarse=mesh != "x1.163842", component=comp, metric=metric, box=box, levels=levels, steps=steps,
            exit=exit_code, imported_from=str(out) if imported else None,
            verdict=(doc.get("check") or {}).get("verdict"), J=(doc.get("metric") or {}).get("J"),
            dJ_dalpha=gradient, not_offered=sorted(withheld),
            lead_over_window=scale, bias=bias,
            dbias2_dalpha={f: 2.0 * bias * v for f, v in sens.items()}, step=step, card_seconds=card_seconds,
            note=("gradient at alpha = 1 of the window metric; the lead/window factor is an estimate (linear growth of "
                  "a tendency's effect)" + ("; coarse-mesh gradient (120 km), a direction only" if mesh != "x1.163842"
                                            else "")))
        if imported:
            out = self.dir / "grads" / grad_id
        (out / "grad.json").parent.mkdir(parents=True, exist_ok=True)
        (out / "grad.json").write_text(json.dumps(event, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return event

    def _grad_start(self, case: str, row: str) -> Path:
        """The global door's run folder for the case's cycle on the gradient's mesh (built once, CPU first)."""
        folder = self.dir / "grad-starts" / f"{case}-{row}"
        marker = folder / "hillclimb-start.json"
        if marker.exists():
            return folder
        cycle = _bench().case_cycle(case)
        command = [*HEX_DOOR, "global", "--row", row, "--cycle", cycle, "--hours", "1", "--work-dir", str(folder),
                   "--skip", "products", "--skip", "score", "--skip", "export"]
        command = self._lease(f"hillclimb-start-{row}", 1200) + command
        proc = subprocess.run(command, env={k: v for k, v in os.environ.items() if k != O.TENDENCY_ENV})
        if proc.returncode != 0:
            raise ClimbError(f"the {row} start for {case} ({cycle}) exited {proc.returncode}")
        marker.write_text(json.dumps({"case": case, "cycle": cycle, "row": row, "at": _now()}) + "\n",
                          encoding="utf-8")
        return folder

    # ---- status ----------------------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        best = self.incumbent()
        scored = self.scored()
        default = next((e for e in scored if e["recipe_id"] == R.default().recipe_id), None)
        return {"climb": str(self.dir), "config": self.config, "spent_card_hours": round(self.spent_card_hours(), 3),
                "left_card_hours": None if self.left_card_hours() is None else round(self.left_card_hours(), 3),
                "scored": len(scored), "stop": self.stop_reason(), "default": default, "incumbent": best,
                "history": [{k: e.get(k) for k in ("recipe_id", "composite", "composite_ci90", "delta", "improves")}
                            for e in scored]}


# ---------------------------------------------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------------------------------------------

def case_seconds(hours: float = 120.0) -> float:
    """Card seconds of one benchmark case (a 60 km global forecast of ``hours``), from the measured rate of this card's
    class (data/hillclimb/investigate-rates.v1.json: about 10 minutes for 120 h on a 32 GB and on a 96 GB card)."""
    from . import investigate_plan as P
    total = _card_mib()
    row = P.rate("forecast", mesh="global-60km", card=P.card_class(total) if total else None)
    return float(row.get("startup_s", 60.0)) + float(hours) * float(row.get("s_per_hour", 4.2))


def grad_mesh(steps: int, metric: str) -> str:
    """The finest mesh a param-grad of ``steps`` steps for ``metric`` was run on in this card's memory (gfs_v17_door.WINDOWS_RUN), 60 km
    only where its window also fits this machine; 120 km when none was, whose door then says why."""
    from woof.hex.ad import gfs_v17_door as G
    cells, free = {"x1.163842": NATIVE_SHAPE["cells"], "x1.40962": 40_962}, _card_mib(free=True) or None
    for mesh, (_row, dt, _mib) in GRAD_MESH.items():
        if G.window_run("param-grad", steps * dt / 3600.0, cells=cells[mesh], card_mib=free, metric=metric) and (
                mesh != "x1.163842" or native_window_fits(steps)):
            return mesh
    return "x1.40962"


def native_window_fits(steps: int) -> bool:
    """Whether this machine can run the 60 km window: its card's free memory, and the host memory the door itself
    would price for that card and ``steps`` (gfs_v17_door.host_need_mib with the card's tape share, against
    ad_doors.host_available_mib), so this choice cannot drift from the door's refusal."""
    free = _card_mib(free=True)
    if free < GRAD_MESH["x1.163842"][2]:
        return False
    try:
        from woof.hex import ad_doors as A
        from woof.hex.ad import gfs_v17_door as G
        need = G.host_need_mib(NATIVE_SHAPE["cells"], NATIVE_SHAPE["edges"], NATIVE_SHAPE["levels"], int(steps),
                               tape_card_mib=G.tape_card_share_mib(free), door="param-grad")
        have = A.host_available_mib()
    except (ImportError, AttributeError, TypeError):   # a build before the door priced the pinned tape
        one, two = NATIVE_HOST_FALLBACK
        need = one if steps <= 1 else two + (int(steps) - 2) * (two - one)
        have = _host_mib()
    return have is not None and have >= need


def _host_mib() -> int:
    """Host memory available now (MemAvailable), in MiB; 0 when it cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _card_mib(free: bool = False) -> int:
    try:
        query = "--query-gpu=memory.free" if free else "--query-gpu=memory.total"
        text = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout
        return max(int(x) for x in text.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _run_dirs(run_dir: Any, ids: Sequence[str]) -> dict[str, str]:
    if isinstance(run_dir, Mapping):
        return {str(k): str(v) for k, v in run_dir.items()}
    root = Path(run_dir)
    return {case: str(root / case) if (root / case).is_dir() else str(root) for case in ids}


def _read_param_receipt(out: Path) -> dict[str, Any]:
    path = out / "receipt.json"
    if not path.exists():
        return {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    stack = [doc]
    while stack:
        item = stack.pop()
        if isinstance(item, Mapping):
            if "params" in item and isinstance(item["params"], Mapping) and "gradient" in item["params"]:
                return dict(item)
            stack.extend(item.values())
    return doc


def component_target(comp: Mapping[str, Any]) -> tuple[str | None, Any]:
    """(window metric, pressure level in hPa or "surface" or None) for a scorer component's variable: t850, t500 ->
    theta at that level; t2m -> theta near the ground; q* -> qv; mslp -> ps (the column); z500 and winds have no
    metric of the gfs_v17 derivative door."""
    var = str(comp.get("var", "")).lower()
    level = comp.get("level_hpa")
    digits = "".join(ch for ch in var if ch.isdigit())
    if var in ("t2m", "2t", "tmp2m") or (var.startswith("t") and var.endswith("2m")):
        return "theta", "surface"
    if var in METRIC_OF_VAR:
        return METRIC_OF_VAR[var], level
    head = var.rstrip("0123456789")
    if head in ("t", "q") and digits:
        return METRIC_OF_VAR[head], int(digits)
    return None, None


def pick_component(scores: Mapping[str, Any], name: str | None) -> dict[str, Any]:
    """The scorer component whose bias the gradient step removes: named (its ``key`` or ``name``), or the largest
    |bias| among the gridded temperature, humidity and pressure components at a single lead."""
    comps = [dict(c) for c in scores.get("components") or []]
    for c in comps:
        c.setdefault("name", c.get("key") or ":".join(str(c.get(k)) for k in ("metric", "var", "region", "lead_h",
                                                                             "truth")))
    if name:
        hit = [c for c in comps if name in (c["name"], c.get("key"))]
        if not hit:
            raise ClimbError(f"no scorer component {name!r}; components: {[c['name'] for c in comps][:40]}")
        return hit[0]
    bias = [c for c in comps if c.get("metric") == "bias" and component_target(c)[0] is not None
            and isinstance(c.get("lead_h"), int) and isinstance(c.get("value"), (int, float))
            and "family" not in c]
    if not bias:
        raise ClimbError("the scorer reports no single-lead bias component of temperature, humidity or pressure")
    return max(bias, key=lambda c: abs(float(c["value"])))


def model_levels(start: Path, level_hpa: Any) -> str | None:
    """Model levels within 1 km of a pressure level's standard-atmosphere height, from the start's own heights."""
    if level_hpa in (None, "", "surface", "sfc", 0):
        return "1-2"
    try:
        import netCDF4
        import numpy as np
        path = next(iter(sorted(Path(start).rglob("init.nc"))), None) or next(iter(sorted(Path(start).rglob("*.init.nc"))))
        with NETCDF, netCDF4.Dataset(path) as nc:
            z = np.asarray(nc.variables["zgrid"][:]).mean(axis=0)
    except (StopIteration, OSError, KeyError, ImportError):
        return None
    zmid = 0.5 * (z[1:] + z[:-1])
    target = 44330.8 * (1.0 - (float(level_hpa) / 1013.25) ** 0.190263)
    near = [i + 1 for i, h in enumerate(zmid) if abs(h - target) <= 1000.0]
    if not near:
        near = [int(np.argmin(abs(zmid - target))) + 1]
    return f"{near[0]}-{near[-1]}"


def _case_composite(row: Any) -> float | None:
    """A case's composite from the scorer's per_case row: a number, {"composite": x} or {"composite": {"value": x}}."""
    value = row.get("composite") if isinstance(row, Mapping) else row
    if isinstance(value, Mapping):
        value = value.get("value")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def paired_delta(new: Mapping[str, Any], old: Mapping[str, Any], *, resamples: int = 2000,
                 seed: int = 20261218) -> dict[str, Any]:
    """The composite's gain of ``new`` over ``old`` with a paired bootstrap over the cases both scored.

    ``mean`` is the difference of the two composites when both scored the same cases. When they did not, that
    difference is mostly the difficulty of the cases, so ``mean`` is the mean gain over the common ones (None without
    any)."""
    a = new.get("per_case") or {}
    b = old.get("per_case") or {}
    cases = sorted(set(a) & set(b))
    diffs = []
    for case in cases:
        x, y = _case_composite(a[case]), _case_composite(b[case])
        if x is not None and y is not None:
            diffs.append(x - y)
    same = set(a) == set(b)
    mean = (float(new["composite"]) - float(old["composite"]) if same else
            sum(diffs) / len(diffs) if diffs else None)
    scope = {} if same else {"scope": f"over the {len(diffs)} cases both scored (of {len(a)} and {len(b)})"}
    if len(diffs) < 2:
        return {"mean": mean, "n_cases": len(diffs), "ci90": None, **scope,
                "note": "fewer than two paired cases: no bootstrap range"}
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    paired = sum(diffs) / len(diffs)
    lo, hi = widen(paired, means[int(0.05 * resamples)], means[max(int(0.95 * resamples) - 1, 0)], len(diffs), 0.90)
    return {"mean": mean, "paired_mean": paired, "n_cases": len(diffs), "ci90": [lo, hi],
            "resamples": resamples, "seed": seed, **scope}


# ---------------------------------------------------------------------------------------------------------------
# Words.
# ---------------------------------------------------------------------------------------------------------------

def _climb(args: argparse.Namespace) -> Climb:
    return Climb(args.climb, budget_card_hours=getattr(args, "budget", None))


def _guard(fn):
    def handler(args: argparse.Namespace) -> int:
        try:
            return fn(args)
        except ClimbRanError as error:
            print(f"woof hex hillclimb {args.hillclimb_word}: RAN, NOT FINISHED: {error}", file=sys.stderr)
            return 4
        except (ClimbError, R.RecipeError) as error:
            print(f"woof hex hillclimb {args.hillclimb_word}: REFUSED: {error}", file=sys.stderr)
            return 3
    return handler


@_guard
def _propose(args: argparse.Namespace) -> int:
    recipe = _climb(args).propose()
    text = json.dumps(recipe.to_json(), indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


@_guard
def _run(args: argparse.Namespace) -> int:
    if args.inside_lease:   # the leased child: forecasts only, then hand the folders back
        t0 = time.monotonic()
        recipe = R.load(args.recipe)
        climb = Path(os.environ.get("WOOF_HEX_HILLCLIMB_CLIMB", args.climb))
        ids = [c for c in args.cases.split(",") if c]
        run_dir = _bench().run_cases(recipe, ids, str(climb / "runs" / recipe.recipe_id), devices=args.devices,
                                     keep_output=args.keep_output)
        Path(args.inside_lease).write_text(json.dumps({"run_dirs": _run_dirs(run_dir, ids),
                                                       "card_seconds": time.monotonic() - t0}) + "\n",
                                           encoding="utf-8")
        return 0
    event = _climb(args).run(args.recipe, args.cases, devices=args.devices, keep_output=args.keep_output,
                             lease=not args.no_lease)
    print(json.dumps(event, indent=1, sort_keys=True))
    return 0


@_guard
def _score(args: argparse.Namespace) -> int:
    climb = _climb(args)
    if args.run_dirs:
        if not args.recipe:
            raise ClimbError("--run-dirs needs --recipe (the recipe those folders ran)")
        recipe = R.load(args.recipe)
        climb.save_recipe(recipe)
        dirs = dict(item.split("=", 1) for item in args.run_dirs.split(",") if item)
        print(json.dumps(climb.score(recipe.recipe_id, run_dirs=dirs, card_seconds=args.card_seconds,
                                     imported=True), indent=1, sort_keys=True))
        return 0
    if args.recipe_id:
        event = climb.rescore(args.recipe_id) if args.rescore else climb.score(args.recipe_id)
        print(json.dumps(event, indent=1, sort_keys=True))
        return 0
    for event in climb.scored():
        line = f"{event['recipe_id']}  composite {event['composite']:.4f}"
        ci = event.get("composite_ci90")
        if ci:
            line += f" ci90 [{ci[0]:.4f}, {ci[1]:.4f}]"
        delta = event.get("delta")
        if delta:
            line += (f"  vs {event['against']}: " +
                     ("no case in common" if delta["mean"] is None else f"{delta['mean']:+.4f}"))
            if delta.get("scope") and delta["mean"] is not None:
                line += f" {delta['scope']}"
            if delta.get("ci90"):
                line += f" (paired ci90 [{delta['ci90'][0]:+.4f}, {delta['ci90'][1]:+.4f}])"
        if "improves" in event:
            line += "  IMPROVES" if event["improves"] else "  no gain"
        print(line)
    return 0


@_guard
def _grad(args: argparse.Namespace) -> int:
    event = _climb(args).grad(args.recipe_id, case=args.case, component=args.component, steps=args.steps,
                              mesh=args.mesh, lease=not args.no_lease, max_step=args.max_step,
                              chunk_cols=args.chunk_cols, from_dir=args.from_dir, card_seconds=args.card_seconds)
    print(json.dumps(event, indent=1, sort_keys=True))
    return 0 if event.get("exit") == 0 else 4


@_guard
def _status(args: argparse.Namespace) -> int:
    doc = _climb(args).status()
    if args.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
        return 0
    best = doc["incumbent"]
    budget = doc["config"].get("budget_card_hours")
    print(f"climb {doc['climb']}: {doc['scored']} scored, {doc['spent_card_hours']}"
          f"{'' if budget is None else f' of {budget}'} card-hours spent; "
          f"{'STOPPED: ' + doc['stop'] if doc['stop'] else 'running'}")
    if best:
        print(f"incumbent {best['recipe_id']} composite {best['composite']:.4f}")
    for row in doc["history"]:
        print(f"  {row['recipe_id']} {row['composite']:.4f} {row.get('delta') or ''}")
    return 0


def add_parsers(words: argparse._SubParsersAction) -> None:
    def common(p):
        p.add_argument("--climb", default="hillclimb", help="the climb folder (default ./hillclimb)")
        p.add_argument("--budget", type=float, default=None, help="a limit in card-hours for the whole climb (none "
                                                                   "unless given; stored in climb.json)")

    p = words.add_parser("propose", help="the next recipe to try (the default first, then gradient steps and "
                                         "single moves from the incumbent)")
    common(p)
    p.add_argument("--out", help="write the recipe here as well")
    p.set_defaults(handler=_propose)

    r = words.add_parser("run", help="run a recipe on dev cases through the pool, score it, write its receipt")
    common(r)
    r.add_argument("recipe", help="recipe JSON")
    r.add_argument("--cases", default=None, help="dev (default) or dev case ids, comma separated; test is refused")
    r.add_argument("--devices", default=None, help="card ordinals for the forecasts")
    r.add_argument("--keep-output", action="store_true", help="keep the forecast output (deleted by default once "
                                                              "the receipt holds its SHA-256)")
    r.add_argument("--no-lease", action="store_true", help="run on the visible card without the pool runner")
    r.add_argument("--inside-lease", default=None, help=argparse.SUPPRESS)
    r.set_defaults(handler=_run)

    s = words.add_parser("score", help="the climb's scores, or one recipe's (from its receipt)")
    common(s)
    s.add_argument("recipe_id", nargs="?", help="one recipe id")
    s.add_argument("--run-dirs", default=None, help="score folders made elsewhere (`hillclimb bench run` on another "
                                                    "card): CASE=DIR,CASE=DIR; with --recipe")
    s.add_argument("--recipe", default=None, help="with --run-dirs: the recipe JSON those folders ran")
    s.add_argument("--card-seconds", type=float, default=0.0, help="with --run-dirs: the card time they took, "
                                                                   "counted against the climb's budget")
    s.add_argument("--rescore", action="store_true", help="with RECIPE_ID: score again from the folders its last run "
                                                         "recorded (once the scorer's references are frozen)")
    s.set_defaults(handler=_score)

    g = words.add_parser("grad", help="param-grad on a case's start: the multipliers' gradient of a scorer "
                                      "component's squared bias, and the step it proposes")
    common(g)
    g.add_argument("recipe_id", nargs="?", help="a scored recipe (default the incumbent)")
    g.add_argument("--case", required=True, help="a dev case id")
    g.add_argument("--component", default=None, help="scorer component name (default the largest |bias| of a "
                                                     "temperature, humidity or pressure component)")
    g.add_argument("--steps", type=int, default=2, help="window steps (default 2, the documented example's)")
    g.add_argument("--chunk-cols", type=int, default=None, help="physics columns a chunk (default: param-grad fits "
                                                                 "it to the card's free memory)")
    g.add_argument("--mesh", choices=sorted(GRAD_MESH), default=None,
                   help="x1.40962 (120 km), a coarse direction, or x1.163842 (60 km) with --from; "
                        "default by the card's memory")
    g.add_argument("--max-step", type=float, default=None, help="largest change of one multiplier (default 0.05)")
    g.add_argument("--no-lease", action="store_true", help="run on the visible card without the pool runner")
    g.add_argument("--from", dest="from_dir", default=None,
                   help="read param-grad output (interrupted imports use individually checked fields only) "
                        "instead of running it; needs --mesh and --steps")
    g.add_argument("--card-seconds", type=float, default=0.0,
                   help="with --from: the card time that run took, counted against the climb's budget")
    g.set_defaults(handler=_grad)

    t = words.add_parser("status", help="budget, incumbent, stop rule and history")
    common(t)
    t.add_argument("--json", action="store_true")
    t.set_defaults(handler=_status)
