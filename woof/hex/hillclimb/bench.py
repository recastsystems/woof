# SPDX-License-Identifier: Apache-2.0
"""``woof hex hillclimb bench`` and ``woof hex hillclimb verify``: the benchmark's frozen cases, its one scorer,
its receipts, and the re-run that checks a receipt.

EXPERIMENTAL, opt-in: these words run nothing unless called, and no forecast path imports this module; a plain
forecast is byte-identical with or without it.

Words::

    woof hex hillclimb bench cases [--split dev|test|all] [--json]
    woof hex hillclimb bench fetch [--cases dev|test|all|ID,..] [--what start|truth|refs|all] [--jobs N]
    woof hex hillclimb bench run RECIPE [--cases dev|ID,..] --out DIR [--keep-output] [--no-score]
    woof hex hillclimb bench score DIR [--select JSON] [--json]
    woof hex hillclimb bench submit RECIPE --out DIR          (the locked test set, once per recipe)
    woof hex hillclimb bench reference gfs [--split dev] --out DIR
    woof hex hillclimb bench manifest [--freeze]
    woof hex hillclimb verify RECEIPT [--cases ID,..] --out DIR

RECIPE is a recipe file (``gpuwm-hex-hillclimb-recipe/1``) or the word ``default`` (the engine default for the
benchmark: gfs_v17, the case's own GFS start, nothing changed). The bench root holds the frozen cases, truth and
references: ``--root``, else ``$WOOF_HEX_HILLCLIMB_ROOT``, else ``$XDG_CACHE_HOME/gpuwm-hex/hillclimb``. Forecasts
take a card through ``$WOOF_HEX_HILLCLIMB_POOL`` when it is set (a command template with ``{name}``, ``{est}``,
``{vram}`` and ``{host}``), else they run on the visible card.

Exit codes: 0 done (verify: every check passed), 1 verify found a difference outside its rule, 2 refused (the
message names why), 3 a forecast or fetch failed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as _cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from .bench_common import (BenchError, Ledger, MANIFEST_FILE, all_cases, bench_root, canonical_json,
                           case_by_id, cases_table_sha256, load_cases, load_scorer, select_cases, sha256_text,
                           utc_now, write_json)

BENCH_ID = "hex-gfs_v17-60km"
RECIPE_SCHEMA = "gpuwm-hex-hillclimb-recipe/1"


# ------------------------------------------------------------------------------------------------------------ recipe

class _DefaultRecipe:
    """The benchmark default when the recipe module (another branch of the same package) is not installed: the
    canonical form and id follow recipe v1's rules, so they equal woof.hex.hillclimb.recipe's for this recipe."""

    options: dict = {}
    start = None
    edits = None
    track = competition = "model"
    start_source = "gfs"
    cycling = "cold"
    correction = None

    def canonical(self) -> str:
        return canonical_json({"base": "default", "bench": BENCH_ID, "options": {}, "schema": RECIPE_SCHEMA,
                               "start": None})

    @property
    def recipe_id(self) -> str:
        return "r-" + sha256_text(self.canonical())[:16]

    def forecast_args(self):
        return []

    def global_args(self):
        return []

    def env(self):
        return {}


def load_recipe(spec: Any):
    """A recipe from a path, a dict, or the word ``default``."""

    try:
        from . import recipe as _recipe
    except ImportError:
        _recipe = None
    if _recipe is not None:
        if spec == "default":
            spec = {"schema": RECIPE_SCHEMA, "bench": BENCH_ID, "base": "default", "options": {}, "start": None}
        return _recipe.load(spec)
    if spec == "default":
        return _DefaultRecipe()
    obj = json.loads(Path(spec).read_text()) if not isinstance(spec, dict) else spec
    if obj.get("options") or obj.get("start"):
        raise BenchError("this install has no woof.hex.hillclimb.recipe module; only the default recipe can run")
    return _DefaultRecipe()


def _catalogue():
    try:
        from . import options as _options
    except ImportError:
        return None
    return _options.catalogue()


def recipe_rules(recipe) -> dict:
    from .bench_rules import check

    refusals = check(recipe, _catalogue())
    return {"checks": ["option-table", "no-future-data", "no-nudging", "no-state-edit-after-start",
                       "model-track-has-no-start-edit"], "refusals": refusals, "passed": not refusals}


# ---------------------------------------------------------------------------------------------------------- manifest

def manifest_sha256() -> str | None:
    if not MANIFEST_FILE.exists():
        return None
    m = json.loads(MANIFEST_FILE.read_text())
    return sha256_text(canonical_json(m))


def _pinned() -> dict:
    if not MANIFEST_FILE.exists():
        return {}
    return json.loads(MANIFEST_FILE.read_text()).get("inputs", {})


def build_manifest(root: Path) -> dict:
    """Every input's URL, byte ranges and sha256, and every derived pack's content sha256, from the bench root."""

    inputs: dict[str, dict] = {}
    derived: dict[str, dict] = {}
    missing_starts = []
    for case in all_cases():
        cid = case["id"]
        cj = root / "cases" / cid / "default" / "case.json"
        if cj.exists():
            m = json.loads(cj.read_text())
            derived[f"start/{cid}/init.nc"] = {"content_sha256": m.get("init_content_sha256"),
                                               "file_sha256_this_build": m["init_sha256"]}
            dec = m.get("init_source_receipt") or {}
            if dec.get("met_sha256"):
                derived[f"start/{cid}/met"] = {"sha256": dec["met_sha256"]}
            # the start's own downloads, as the init-source door recorded them (URL and sha256 of each file)
            isr = Path(m["init"]).parent / "init-source-receipt.json"
            if isr.exists():
                for i, prod in enumerate(json.loads(isr.read_text()).get("products") or []):
                    if prod.get("url") and prod.get("sha256"):
                        inputs[f"start/{cid}/{i}"] = {"url": prod["url"], "sha256": prod["sha256"]}
            plan = Path(m["init"]).parent.parent / "global-plan.json"
            if plan.exists():
                mesh = json.loads(plan.read_text()).get("mesh") or {}
                if mesh.get("url"):
                    inputs[f"mesh/{mesh.get('id')}"] = {"url": mesh["url"], "sha256": mesh.get("archive_sha256"),
                                                        "bytes": mesh.get("archive_bytes")}
        else:
            missing_starts.append(cid)
        for sub, key in (("truth", "truth_npz_content_sha256"), ("refs/gfs", "reduced_content_sha256")):
            sj = root / sub / cid / "sources.json"
            if sj.exists():
                s = json.loads(sj.read_text())
                inputs.update(s.get("inputs", {}))
                derived[f"{sub}/{cid}"] = {"content_sha256": s.get(key)}
    # the prepBUFR cycle files each truth pack read, by archive member: an archive fetched by an earlier build is
    # recorded in no later case's sources, so the members the ingest read are pinned here directly
    from .bench_common import sha256_file
    from .bench_truth import GDEX_PREPBUFR

    for f in sorted((root / "raw" / "prepbufr").glob("prepbufr.gdas.*.nr")):
        day = f.name.split(".")[2]
        inputs[f"prepbufr-member/{f.name}"] = {
            "url": GDEX_PREPBUFR.format(yyyy=day[:4], yyyymmdd=day), "member": f.name,
            "bytes": f.stat().st_size, "sha256": sha256_file(f)}
    return {"schema": "gpuwm-hex.hillclimb-manifest/1", "bench": BENCH_ID, "cases_sha256": cases_table_sha256(),
            "package_pinned": "the gfs_v17 fix files and MERRA-2 aerosol months are pinned by sha256 in "
                              "woof/hex/data/gfs-v17-radiation-inputs.v1.json and checked by the engine itself",
            "missing_starts": missing_starts,
            "inputs": dict(sorted(inputs.items())), "derived": dict(sorted(derived.items()))}


# -------------------------------------------------------------------------------------------------------- public API

def case_ids(split: str) -> list[str]:
    """Case ids of a split: dev, test (the spread test cases and the block's scored cases), block, all."""

    table = load_cases()
    if split == "block":
        return [c["id"] for b in table.get("blocks", []) for c in b["cases"]]
    return [c["id"] for c in all_cases(table) if split == "all" or c["split"] == split]


def case_cycle(case_id: str) -> str:
    return case_by_id(case_id)["cycle"]


def case_forecast_argv(case_id: str, out_dir, root=None) -> list[str]:
    from .bench_run import case_forecast_argv as _argv

    return _argv(case_id, out_dir, root)


def fetch(case_spec: str = "all", what: str = "all", root=None, jobs: int = 4, log=print) -> dict:
    from .bench_run import prepare_case
    from .bench_truth import build_gfs_reference, build_truth

    root = bench_root(root)
    table = load_cases()
    cases = select_cases(case_spec, table, allow_test=True)
    ledger = Ledger(_pinned())
    if what in ("start", "all"):
        for case in cases:
            prepare_case(case, root, log=log)
    if what in ("truth", "all"):
        with _cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            list(ex.map(lambda c: build_truth(c, root, table, ledger=ledger, log=log), cases))
    if what in ("refs", "all"):
        with _cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            list(ex.map(lambda c: build_gfs_reference(c, root, table, ledger=ledger, log=log), cases))
    m = build_manifest(root)
    write_json(root / "manifest.json", m)
    return m


def run_cases(recipe, case_ids, out_dir, devices=None, root=None, *, allow_test: bool = False,
              keep_output: bool = False, log=print, workers: int = 1) -> Path:
    """Run a recipe on frozen cases; writes OUT/run.json and OUT/<case>/{case-run.json,reduced.npz}."""

    from .bench_run import run_case

    root = bench_root(root)
    recipe = load_recipe(recipe) if isinstance(recipe, (str, dict, Path)) else recipe
    h = recipe_rules(recipe)
    if getattr(recipe, "track", None) == "ml":
        from . import ml
        ml.resolve(ml.settings(recipe.options), root)
        h["checks"].append("training-provenance")
    if not h["passed"]:
        raise BenchError("recipe refused: " + "; ".join(h["refusals"]))
    spec = case_ids if isinstance(case_ids, str) else ",".join(case_ids)
    cases = select_cases(spec, allow_test=allow_test)
    if workers < 1:
        raise BenchError("workers must be positive")
    if workers > 1:
        if devices is not None or not os.environ.get("WOOF_HEX_HILLCLIMB_POOL", "").strip() or (
                os.environ.get("WOOF_HEX_HILLCLIMB_IN_LEASE") == "1"):
            raise BenchError("parallel cases require a forecast pool outside any existing card lease")
        if getattr(recipe, "start", None):
            raise BenchError("start preparation may share a cycling history. Run start recipes with one worker")
    if len({c["id"] for c in cases}) != len(cases):
        raise BenchError("a repeated case would share its forecast folder")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(devices)
    prior_recipe = None
    if (out_dir / "run.json").exists():
        prior_recipe = json.loads((out_dir / "run.json").read_text()).get("recipe_id")
    if prior_recipe and recipe.recipe_id != prior_recipe:
        raise BenchError("output directory belongs to another recipe. Use a separate directory")
    stale = set(run_dir_cases(out_dir)) - {case["id"] for case in cases}
    if stale:
        raise BenchError("output directory contains cases outside this selection. Use a separate directory")
    from .bench_receipt import packages

    reused = {c["id"] for c in cases if _resumable(out_dir / c["id"], recipe.recipe_id, prior_recipe)}
    # Record the producing build before the first forecast so interrupted runs retain it too.
    # A pure replay must never adopt the scoring machine's package hashes.
    if reused:
        original = _producing_packages([out_dir / cid for cid in reused])
        if len(reused) < len(cases) and original != packages():
            raise BenchError("cannot extend a run from a different or unknown forecast build. "
                             "Keep the original packages.json and use the same build or a new output folder")
    else:
        write_json(out_dir / "packages.json", packages())
    run = {"recipe": json.loads(recipe.canonical()), "recipe_id": recipe.recipe_id, "cases": [c["id"] for c in cases],
           "started_utc": utc_now(), "recipe_rules": h, "root": str(root)}
    write_json(out_dir / "run.json", run)
    from .bench_run import finish_case

    if workers > 1:
        import multiprocessing
        # Separate processes keep native file handles and CUDA contexts out of other cases.
        run["workers"] = workers
        with _cf.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {}
            for case in cases:
                if case["id"] in reused:
                    log(f"{case['id']}: resumed from matching reduced pack")
                    continue
                job = pool.submit(run_case, case, recipe, out_dir, root, keep_output=keep_output)
                jobs[job] = case["id"]
            for job in _cf.as_completed(jobs):
                job.result()
                log(f"{jobs[job]}: finished")
    else:
        finishing = _cf.ThreadPoolExecutor(max_workers=2)   # reduce on the CPU while the next forecast has the card
        futures = []
        for case in cases:
            if case["id"] in reused:
                log(f"{case['id']}: resumed (case-run.json of the same recipe, reduced pack matches its digest)")
                continue
            start_info = None
            if getattr(recipe, "start", None) is not None or getattr(recipe, "track", "model") == "start":
                from . import bench_starts  # the start side of the benchmark (start sources and cycling modes)

                start = {"source": recipe.start_source, "cycling": recipe.cycling,
                         "recentre_every_h": getattr(recipe, "recentre_every_h", None),
                         "correction": getattr(recipe, "correction", None), "edits": getattr(recipe, "edits", None)}
                start_info = bench_starts.prepare_start(case, start, root)
            run_case(case, recipe, out_dir, root, keep_output=keep_output, start_info=start_info, defer_finish=True,
                     log=log)
            futures.append(finishing.submit(finish_case, case, out_dir / case["id"], root, keep_output=keep_output,
                                            log=log))
        finishing.shutdown(wait=True)
        for f in futures:
            f.result()
    run["finished_utc"] = utc_now()
    write_json(out_dir / "run.json", run)
    return out_dir


def _resumable(cdir: Path, recipe_id: str, prior_recipe: str | None) -> bool:
    """A case already finished in this folder by the same recipe, its reduced pack intact: a run that stopped part
    way, or cases run on another machine and brought home, are taken instead of being run again."""

    from .bench_truth import content_digest, load_pack

    cr = cdir / "case-run.json"
    if not cr.exists() or not (cdir / "reduced.npz").exists():
        return False
    info = json.loads(cr.read_text())
    if (info.get("recipe_id") or prior_recipe) != recipe_id:
        return False
    return content_digest(load_pack(cdir / "reduced.npz")) == info.get("reduced_sha256")


def _stats_for(case_dirs: dict[str, Path], root: Path) -> dict[str, dict[str, float]]:
    from .bench_score import case_stats
    from .bench_truth import load_pack

    table = load_cases()
    scorer = load_scorer()
    out = {}
    for cid, d in sorted(case_dirs.items()):
        tsrc = json.loads((root / "truth" / cid / "sources.json").read_text())
        made = None
        for meta in ("case-run.json", "sources.json"):
            if (Path(d) / meta).exists():
                m = json.loads((Path(d) / meta).read_text())
                made = m.get("truth_content_sha256")
                break
        if made is not None and made != tsrc.get("truth_npz_content_sha256"):
            # THE BREAKAGE THIS PREVENTS: model equivalents aligned with one truth pack's observations scored
            # against another's pair each model value with a different observation
            raise BenchError(f"{cid}: {d} was reduced against another truth pack than the bench root's "
                             f"({made[:12]} vs {tsrc.get('truth_npz_content_sha256', '')[:12]}); reduce it again "
                             "(`hillclimb bench reduce`) from its kept history")
        reduced = load_pack(Path(d) / "reduced.npz")
        truth = load_pack(root / "truth" / cid / "truth.npz")
        for k, eq in reduced.items():          # a pack from before the digest was recorded: its shapes tell
            if k.startswith("eq_") and k.endswith("_t"):
                ok = "obs_" + k[len("eq_"):]
                if ok in truth and truth[ok].shape != eq.shape:
                    raise BenchError(f"{cid}: {d} was reduced against another truth pack than the bench root's "
                                     f"({k}: {eq.shape[0]} model values, {truth[ok].shape[0]} observations); "
                                     "reduce it again (`hillclimb bench reduce`) from its kept history")
        out[cid] = case_stats(reduced, truth, scorer, table, case_by_id(cid, table))
    return out


def score_runs(run_dirs: dict, root=None, split: str = "dev", select: dict | None = None, *,
               final: bool = False) -> dict:
    """Score per-case folders ({case_id: folder holding reduced.npz}); test cases only with ``final``."""

    from .bench_score import score

    root = bench_root(root)
    for cid in run_dirs:
        if case_by_id(cid)["split"] != "dev" and not final:
            raise BenchError(f"{cid} is in the locked test set; its scores come only from `hillclimb bench submit`")
    return score(_stats_for({c: Path(d) for c, d in run_dirs.items()}, root), load_scorer(), select)


def run_dir_cases(out_dir: Path) -> dict[str, Path]:
    return {p.parent.name: p.parent for p in sorted(Path(out_dir).glob("*/reduced.npz"))}


def _producing_packages(case_dirs):
    """Read the forecast provenance of local or imported packs without attributing them to the scorer."""
    paths = sorted({Path(folder).parent / "packages.json" for folder in case_dirs})
    builds = [json.loads(p.read_text()) if p.is_file() else None for p in paths]
    if any(b != builds[0] for b in builds):
        raise BenchError("cannot seal cases from different or partly unknown forecast builds")
    if not builds or not builds[0]:
        return {"forecast_build": "unknown (no packages.json supplied with the forecast)"}
    return builds[0]


def write_receipt(recipe, run_dirs: dict, scores: dict, card_seconds: float | None, out_path, *,
                  final: bool = False, split: str = "dev", extra: dict | None = None,
                  packages_used: dict | None = None) -> dict:
    from . import bench_receipt as br

    recipe = load_recipe(recipe) if isinstance(recipe, (str, dict, Path)) else recipe
    if packages_used is None:
        packages_used = _producing_packages(run_dirs.values())
    per_case = {}
    cards = []
    for cid, d in sorted(run_dirs.items()):
        info = json.loads((Path(d) / "case-run.json").read_text())
        if info.get("recipe_id") not in (None, recipe.recipe_id) or info.get("case", cid) != cid:
            raise BenchError(f"{cid}: case-run differs from the recipe or case being scored")
        if info.get("forecast_door_seconds") is None and (Path(d) / "forecast" / "forecast-receipt.json").exists():
            info["forecast_door_seconds"] = json.loads((Path(d) / "forecast" / "forecast-receipt.json").read_text()
                                                       ).get("door_seconds")
        cards.append(info.get("card") or {})
        per_case[cid] = {k: info.get(k) for k in ("outputs", "outputs_content", "reduced_sha256", "forecast_seconds",
                                                  "forecast_door_seconds", "init_sha256", "init_content_sha256",
                                                  "truth_content_sha256", "start", "card")}
        if info.get("ml"):
            per_case[cid]["ml"] = info["ml"]
    if getattr(recipe, "track", None) == "ml":
        bindings = [v.get("ml", {}).get("binding") for v in per_case.values()]
        if not bindings or any(not b or b != bindings[0] or b["weights_sha256"] != recipe.options["ml.weights"]
                               for b in bindings):
            raise BenchError("missing or inconsistent ML evidence across cases")
        for cid, info in per_case.items():
            applied = info["ml"].get("applied") or {}
            if any(applied.get(k) != bindings[0][k] for k in ("weights_sha256", "manifest_sha256")):
                raise BenchError(f"{cid}: applied ML model differs from the recorded binding")
        extra = {**(extra or {}), "track": "ml", "ml": bindings[0]}
    elif any("ml" in v for v in per_case.values()):
        raise BenchError("a learned forecast cannot be scored under a physics-only recipe")
    classes = sorted({c.get("class", "none") for c in cards})
    card_info = cards[0] if len(classes) == 1 and cards else {"class": "mixed", "classes": classes}
    if card_seconds is None:
        card_seconds = round(sum((v.get("forecast_door_seconds") or v["forecast_seconds"] or 0)
                                 for v in per_case.values()), 1)
    r = br.build(recipe=json.loads(recipe.canonical()), recipe_id=recipe.recipe_id, bench=BENCH_ID,
                 cases_sha256=cases_table_sha256(), split=split, case_ids=sorted(run_dirs),
                 manifest_sha256=manifest_sha256(), per_case=per_case, scores=scores, recipe_rules=recipe_rules(recipe),
                 card_info=card_info or br.card(), final=final,
                 extra={"card_seconds": card_seconds, **(extra or {})}, packages_used=packages_used)
    write_json(Path(out_path), r)
    return r


def score_run(run_dir, root=None, *, final: bool = False) -> dict:
    """Score a `bench run` folder and write its receipt.json; returns the receipt."""

    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    dirs = run_dir_cases(run_dir)
    split = "test" if final else "dev"
    if set(dirs) != set(run["cases"]):
        raise BenchError("incomplete or mixed run. Finish the selected cases before scoring")
    if final:
        expected = case_ids("block") if load_recipe(run["recipe"]).cycling.startswith("warm") else case_ids("test")
        if set(dirs) != set(expected):
            raise BenchError("the final submission must contain the complete locked selection")
    scores = score_runs(dirs, root, split, final=final)
    # the install that ran the forecasts (a run made on a rented box and scored at home carries its own)
    used = json.loads((run_dir / "packages.json").read_text()) if (run_dir / "packages.json").exists() else None
    return write_receipt(run["recipe"], dirs, scores, None, run_dir / "receipt.json", final=final, split=split,
                         packages_used=used)


# ------------------------------------------------------------------------------------------------------------ verify

def _tolerance_file() -> Path | None:
    """The newest shipped cross-card tolerance (tolerance.vN.json, highest N)."""

    found = sorted((int(p.stem.split(".v")[-1]), p) for p in
                   (Path(__file__).resolve().parent.parent / "data" / "hillclimb").glob("tolerance.v*.json")
                   if p.stem.split(".v")[-1].isdigit())
    return found[-1][1] if found else None


def _tolerance() -> dict:
    p = _tolerance_file()
    return json.loads(p.read_text()) if p else {}


def judge_scores(ref: dict, got: dict, case_ids, tol: dict, whole: bool) -> dict:
    """The verdict across card classes, on the thing ranked: the composite. Each case passes when its composite
    moved within the measured composite limit; the receipt passes when its composite did too (``whole``: the
    re-run covers all the receipt's cases, so its composite is compared with the receipt's; else the mean of the
    verified cases' composites on both sides). A term beyond its own limit is a warning with its size, never a
    failure: single terms of single cases have a heavy tail across card classes (z500 ACC day 3 on c-2025022400
    moved 1.14x its v1 limit while that case's composite moved 0.06x its limit)."""

    lim = (tol.get("composite") or {}).get("value")
    cases = {}
    for cid in case_ids:
        r, g = ref["per_case"].get(cid, {}), got["per_case"].get(cid, {})
        deltas, warnings = {}, []
        for term, vals in r.items():
            for v, x in vals.items():
                y = (g.get(term) or {}).get(v)
                if x is None or y is None:
                    continue
                d = y - x
                deltas[f"{term}.{v}"] = round(d, 6)
                tl = (tol.get(term) or {}).get(v)
                if term != "composite" and tl and abs(d) > tl:
                    warnings.append({"term": f"{term}.{v}", "delta": round(d, 6), "limit": tl,
                                     "times_limit": round(abs(d) / tl, 2)})
        cd = deltas.get("composite.value")
        ok = lim is not None and cd is not None and abs(cd) <= lim
        cases[cid] = {"term_deltas": deltas, "composite_delta": cd, "within_tolerance": ok if lim is not None else None,
                      "terms_within_tolerance": not warnings, "warnings": warnings,
                      "verdict": "PASS" if ok else ("NO-TOLERANCE" if lim is None else "FAIL")}

    def case_mean(scores):
        xs = [((scores["per_case"].get(c) or {}).get("composite") or {}).get("value") for c in case_ids]
        return None if (not xs or any(x is None for x in xs)) else sum(xs) / len(xs)

    if whole:
        x, y, over = ref.get("composite"), got.get("composite"), "receipt composite, all its cases"
    else:
        x, y, over = case_mean(ref), case_mean(got), "mean of the verified cases' composites"
    d = None if (x is None or y is None) else y - x
    comp = {"over": over, "receipt": x, "rerun": y, "delta": None if d is None else round(d, 6), "limit": lim,
            "within_tolerance": (lim is not None and d is not None and abs(d) <= lim)}
    ok_all = comp["within_tolerance"] and all(c["verdict"] == "PASS" for c in cases.values())
    return {"cases": cases, "composite": comp, "warnings": sum(len(c["warnings"]) for c in cases.values()),
            "verdict": "PASS" if ok_all else "FAIL"}


def verify(receipt_path, case_ids=None, out_dir=None, root=None, log=print, reuse_run=None) -> dict:
    """Re-run a receipt's cases and check them: byte-identical outputs on the same card class and package trees,
    else the composite (the receipt's and each case's) within the measured cross-card tolerance, terms beyond their
    own limits reported as warnings (``judge_scores``).

    ``reuse_run``: a ``bench run`` folder made on this machine with the same recipe (its run.json names the
    recipe_id) whose cases are taken as the re-run instead of running them again; a case it lacks is run."""

    from . import bench_receipt as br

    root = bench_root(root)
    rec = br.load(Path(receipt_path))
    report: dict[str, Any] = {"receipt": str(receipt_path), "receipt_sha256": rec.get("receipt_sha256"),
                              "started_utc": utc_now(), "checks": {}}
    report["checks"]["seal"] = br.check_seal(rec)
    report["checks"]["cases_table"] = rec.get("cases_sha256") == cases_table_sha256()
    report["checks"]["input_manifest"] = rec.get("input_manifest_sha256") == manifest_sha256()
    report["checks"]["scorer_version"] = rec.get("scorer_version") == load_scorer()["version"]
    recipe = load_recipe(rec["recipe"])
    report["checks"]["recipe_id"] = recipe.recipe_id == rec.get("recipe_id")
    if getattr(recipe, "track", None) == "ml":
        from . import ml
        report["checks"]["training_manifest"] = ml.binding(ml.settings(recipe.options), root) == rec.get("ml")
        if not report["checks"]["training_manifest"]:
            raise BenchError("registered ML model differs from the sealed training manifest")
    ids = list(case_ids) if case_ids else list(rec["case_ids"])
    unknown = [c for c in ids if c not in rec["per_case"]]
    if unknown:
        raise BenchError(f"{', '.join(unknown)} not in the receipt")
    out_dir = Path(out_dir or (root / "verify" / rec["receipt_sha256"][:16]))
    reused = []
    if reuse_run:
        rr = Path(reuse_run)
        prior = json.loads((rr / "run.json").read_text())
        if prior.get("recipe_id") != rec["recipe_id"]:
            raise BenchError(f"{rr} ran recipe {prior.get('recipe_id')}, the receipt {rec['recipe_id']}")
        out_dir = rr
        reused = [c for c in ids if (rr / c / "case-run.json").exists()]
    todo = [c for c in ids if c not in reused]
    if todo:
        run_cases(recipe, todo, out_dir, root=root, allow_test=True, log=log)
    report["reused_cases"] = reused
    # the card and install that made the re-run: the re-run's own records (a --reuse-run folder may have been made
    # on a rented box and brought home), else this machine
    first = json.loads((out_dir / ids[0] / "case-run.json").read_text())
    here = first.get("card") or br.card()
    same_card = here.get("class") == (rec.get("card") or {}).get("class")
    pk = br.packages()
    rerun_pk = None
    if reuse_run and (Path(reuse_run) / "packages.json").exists():
        rerun_pk = json.loads((Path(reuse_run) / "packages.json").read_text())
    pk = rerun_pk or pk
    same_pkgs = all(pk.get(k) == rec["packages"].get(k) for k in ("hexcore_engine_tree", "gpuwm_tree"))
    mode = "bytes" if (same_card and same_pkgs) else "scores"
    report.update({"mode": mode, "card_here": here, "card_receipt": rec.get("card"), "same_card_class": same_card,
                   "same_package_trees": same_pkgs, "cases": {}})
    dirs = {c: out_dir / c for c in ids}
    # bytes mode compares the outputs themselves; only scores mode needs the re-run scored
    rescored = score_runs(dirs, root, final=True) if mode == "scores" else {"per_case": {}}
    tol = _tolerance().get("terms", {})
    tf = _tolerance_file()
    report["tolerance"] = ({"file": tf.name, "sha256": hashlib.sha256(tf.read_bytes()).hexdigest()}
                           if tf and mode == "scores" else None)
    ok_all = all(report["checks"].values())
    judged = (judge_scores(rec["scores"], rescored, ids, tol, set(ids) == set(rec["case_ids"]))
              if mode == "scores" else None)
    if judged:
        report["composite"] = judged["composite"]
        report["warnings"] = judged["warnings"]
        ok_all = ok_all and judged["composite"]["within_tolerance"]
    for cid in ids:
        info = json.loads((out_dir / cid / "case-run.json").read_text())
        want = rec["per_case"][cid]
        same = info["outputs"] == want["outputs"]
        diffs = sorted(k for k in set(info["outputs"]) | set(want["outputs"])
                       if info["outputs"].get(k) != want["outputs"].get(k))
        same_content = bool(want.get("outputs_content")) and info.get("outputs_content") == want.get("outputs_content")
        row: dict[str, Any] = {"outputs_identical": same, "outputs_content_identical": same_content,
                               "files_compared": len(want["outputs"]), "files_different": diffs,
                               "reduced_identical": info["reduced_sha256"] == want["reduced_sha256"],
                               "init_content_identical": info.get("init_content_sha256") == want.get(
                                   "init_content_sha256")}
        if judged:
            row.update(judged["cases"][cid])
        else:
            row.update({"term_deltas": {}, "within_tolerance": None, "verdict": "PASS" if same else "FAIL"})
        ok_all = ok_all and row["verdict"] == "PASS"
        report["cases"][cid] = row
    report["verdict"] = "PASS" if ok_all else "FAIL"
    report["finished_utc"] = utc_now()
    write_json(out_dir / "verify-report.json", report)
    return report


def verify_receipt(receipt_path, cases=None, root=None) -> dict:
    """The verify verdict of a receipt (the MCP verify tool's entry point)."""

    return verify(receipt_path, cases, None, root)


# --------------------------------------------------------------------------------------------------------------- CLI

def _print(obj, as_json: bool):
    if as_json:
        print(json.dumps(obj, indent=1, sort_keys=True))


def _cmd_cases(args) -> int:
    table = load_cases()
    rows = [c for c in all_cases(table) if args.split == "all" or c["split"] == args.split]
    if args.json:
        _print({"bench": table["bench"], "mesh": table["mesh"], "suite": table["suite"], "hours": table["hours"],
                "cases": rows}, True)
        return 0
    print(f"{table['bench']} v{table['version']}: {table['mesh']} ({table['cells']} cells), {table['suite']}, "
          f"{table['levels']} levels, {table['hours']} h, history every {table['history_every_minutes']} min")
    for c in rows:
        print(f"{c['id']}  {c['cycle']}  {c['split']:5s}  {c.get('note', '')}")
    return 0


def _cmd_fetch(args) -> int:
    m = fetch(args.cases, args.what, args.root, args.jobs)
    print(f"manifest: {len(m['inputs'])} inputs, {len(m['derived'])} derived packs -> "
          f"{bench_root(args.root) / 'manifest.json'}")
    return 0


def _cmd_run(args) -> int:
    recipe = load_recipe(args.recipe)
    out = run_cases(recipe, args.cases, args.out, root=args.root, keep_output=args.keep_output,
                    workers=args.workers)
    if not args.no_score:
        r = score_run(out, args.root)
        print(f"receipt {out / 'receipt.json'}  sha256 {r['receipt_sha256']}  composite {r['scores']['composite']}")
    return 0


def _cmd_score(args) -> int:
    d = Path(args.dir)
    if (d / "run.json").exists() and not args.select:
        r = score_run(d, args.root)
        s = r["scores"]
    else:
        s = score_runs(run_dir_cases(d), args.root, select=json.loads(args.select) if args.select else None)
    if args.json:
        _print(s, True)
    else:
        print(f"composite {s['composite']} {s['composite_ci90']}  ({s['scorer']}, {len(s['cases'])} cases)")
        for name, t in s["terms"].items():
            print(f"  {name:15s} " + "  ".join(f"{k}={v}" for k, v in t.items()))
    return 0


def _cmd_submit(args) -> int:
    root = bench_root(args.root)
    recipe = load_recipe(args.recipe)
    if args.preflight:
        selected = select_cases(args.preflight)
        if len(selected) != 1:
            raise BenchError("preflight needs exactly one dev case")
        return _submit_once(args, recipe, root, preflight=selected[0]["id"])
    from .bench_common import dir_lock
    with dir_lock(root / "submissions" / recipe.recipe_id):
        return _submit_once(args, recipe, root)


def _submit_once(args, recipe, root, *, preflight=None):
    mark = root / "submissions" / f"{recipe.recipe_id}.json"
    if preflight is None and mark.exists():
        raise BenchError(f"{recipe.recipe_id} already has its final submission ({mark}); the test set is scored "
                         "once per recipe")
    # a warm start mode cycles, so it exists only on the consecutive block; every other recipe takes the whole
    # locked test set (the spread cases and the block's scored cycles)
    warm = str(getattr(recipe, "cycling", "cold") or "cold").startswith("warm")
    cases = ",".join(case_ids("block")) if warm else "test"
    if preflight is not None:
        cases = preflight
        if Path(args.out).exists() and any(Path(args.out).iterdir()):
            raise BenchError("preflight needs a new output directory to exercise a fresh forecast")
    out = run_cases(recipe, cases, args.out, root=root, allow_test=preflight is None, keep_output=args.keep_output,
                    workers=args.workers)
    r = score_run(out, root, final=preflight is None)
    if preflight is not None:
        print(f"preflight dev receipt {out / 'receipt.json'}  composite {r['scores']['composite']}")
        return 0
    write_json(mark, {"recipe_id": recipe.recipe_id, "receipt": str(out / "receipt.json"),
                      "receipt_sha256": r["receipt_sha256"], "utc": utc_now()})
    print(f"final receipt {out / 'receipt.json'}  composite {r['scores']['composite']}")
    return 0


def _cmd_reference(args) -> int:
    from .bench_score import score

    root = bench_root(args.root)
    cases = select_cases(args.split, allow_test=args.split != "dev" and args.final)
    dirs = {c["id"]: root / "refs" / args.name / c["id"] for c in cases}
    s = score(_stats_for(dirs, root), load_scorer())
    out = Path(args.out)
    write_json(out / f"reference-{args.name}-{args.split}.json", {"reference": args.name, "split": args.split,
                                                                   "scores": s, "created_utc": utc_now()})
    print(json.dumps({k: v for k, v in s["terms"].items()}, indent=1))
    return 0


def _cmd_reduce(args) -> int:
    """Reduce again the cases of a run folder whose history files are still there (after a truth rebuild)."""

    from .bench_run import finish_case

    root = bench_root(args.root)
    out = Path(args.dir)
    done = 0
    for cf in sorted(out.glob("*/case-forecast.json")):
        cdir = cf.parent
        if not any((cdir / "forecast").glob("cuda-history.*.nc")):
            print(f"{cdir.name}: no history kept; run it again")
            continue
        finish_case(case_by_id(cdir.name), cdir, root, keep_output=args.keep_output)
        done += 1
    print(f"reduced {done} case(s)")
    return 0


def _cmd_manifest(args) -> int:
    root = bench_root(args.root)
    m = build_manifest(root)
    write_json(root / "manifest.json", m)
    if args.freeze:
        if m["missing_starts"]:
            raise BenchError(f"no frozen start for {', '.join(m['missing_starts'])}: `bench fetch --what start` "
                             "first; a manifest that lacks a case's start cannot pin it")
        write_json(MANIFEST_FILE, m)
    print(f"{len(m['inputs'])} inputs, {len(m['derived'])} derived; sha256 {sha256_text(canonical_json(m))}")
    return 0


def _up2(x: float) -> float:
    """``x`` rounded up to two significant digits."""

    if x <= 0:
        return 0.0
    import math
    e = math.floor(math.log10(x)) - 1
    return float(f"{math.ceil(round(x / 10 ** e, 6)) * 10 ** e:.2g}")  # round first: float noise never adds a digit


def measure_tolerance(receipts, factor: float = 3.0) -> dict:
    """The cross-card tolerance from receipts of one recipe made on exactly two card classes (any number of receipts
    per class; a case in two receipts of one class must score the same in both): per term and variable the largest
    per-case |difference| over the cases both classes ran, and the limit ``factor`` times it (rounded up to two
    digits). ``leave_one_out`` holds, per case, the terms whose difference the limit measured on the other cases
    would not have covered: the check of the limits on cases they were not measured on."""

    from . import bench_receipt as br

    loaded = [br.load(Path(p)) for p in receipts]
    if len({r["recipe_id"] for r in loaded}) != 1:
        raise BenchError("the receipts ran different recipes")
    sides: dict[str, dict] = {}
    for r in loaded:
        cls = (r.get("card") or {}).get("class")
        side = sides.setdefault(cls, {"card": r.get("card"), "receipts": [], "per_case": {}})
        side["receipts"].append(r["receipt_sha256"])
        for c, vals in r["scores"]["per_case"].items():
            if c in side["per_case"] and side["per_case"][c] != vals:
                raise BenchError(f"two receipts of card class {cls} score {c} differently")
            side["per_case"][c] = vals
    if len(sides) != 2:
        raise BenchError(f"the receipts come from {len(sides)} card classes ({', '.join(map(str, sides))}); "
                         "a tolerance is measured between exactly two")
    (cls_a, a), (cls_b, b) = sorted(sides.items(), key=lambda kv: str(kv[0]))
    cases = sorted(set(a["per_case"]) & set(b["per_case"]))
    if not cases:
        raise BenchError("the two card classes share no case")
    diff: dict[str, dict[str, dict[str, float]]] = {}
    rows = []
    for c in cases:
        for term, vals in a["per_case"][c].items():
            for v, x in vals.items():
                y = b["per_case"][c].get(term, {}).get(v)
                if x is None or y is None:
                    continue
                d = abs(y - x)
                rows.append({"case": c, "term": term, "var": v, "a": x, "b": y, "abs_diff": round(d, 6)})
                diff.setdefault(term, {}).setdefault(v, {})[c] = d
    worst = {t: {v: max(per.values()) for v, per in d.items()} for t, d in diff.items()}
    loo: dict[str, list] = {}
    if len(cases) > 1:
        for c in cases:
            missed = []
            for t, d in diff.items():
                for v, per in d.items():
                    others = [x for k, x in per.items() if k != c]
                    if c in per and others and per[c] > _up2(factor * max(others)):
                        missed.append({"term": t, "var": v, "abs_diff": round(per[c], 6),
                                       "limit_from_others": _up2(factor * max(others))})
            loo[c] = missed
    return {"schema": "gpuwm-hex.hillclimb-tolerance/2",
            "about": f"per-case term differences between two card classes, the same recipe and cases; limit = "
                     f"{factor:g} x the largest difference measured",
            "card_a": a["card"], "card_b": b["card"], "receipts_a": a["receipts"], "receipts_b": b["receipts"],
            "cases": cases, "factor": factor,
            "max_abs_diff": {t: {v: round(x, 6) for v, x in d.items()} for t, d in worst.items()},
            "terms": {t: {v: _up2(factor * x) for v, x in d.items()} for t, d in worst.items()},
            "leave_one_out": loo,
            "leave_one_out_covered": sum(1 for m in loo.values() if not m),
            "rows": rows}


def _cmd_tolerance(args) -> int:
    t = measure_tolerance(args.receipts, args.factor)
    write_json(Path(args.out), t)
    print(json.dumps({"cases": t["cases"], "max_abs_diff": t["max_abs_diff"], "limits": t["terms"]}, indent=1))
    return 0


def _cmd_verify(args) -> int:
    rep = verify(args.receipt, args.cases.split(",") if args.cases else None, args.out, args.root,
                 reuse_run=args.reuse_run)
    print(json.dumps({"verdict": rep["verdict"], "mode": rep["mode"], "checks": rep["checks"],
                      "composite": rep.get("composite"),
                      "cases": {c: r["verdict"] for c, r in rep["cases"].items()},
                      "warnings": [dict(w, case=c) for c, r in rep["cases"].items() for w in r.get("warnings", [])]},
                     indent=1))
    return 0 if rep["verdict"] == "PASS" else 1


def _guard(fn):
    def run(args) -> int:
        try:
            return fn(args)
        except (BenchError, ValueError, OSError) as error:
            print(f"woof hex hillclimb: {error}", file=sys.stderr)
            return 2
    return run


def add_parsers(words) -> None:
    bench = words.add_parser("bench", help="EXPERIMENTAL: the frozen gfs_v17 60 km case set, its scorer and receipts",
                             description=__doc__.split("\n\n")[0])
    sub = bench.add_subparsers(dest="bench_word", required=True)

    def common(p):
        p.add_argument("--root", default=None, help="the bench root (frozen cases, truth, references)")
        return p

    p = common(sub.add_parser("cases", help="list the frozen cases"))
    p.add_argument("--split", default="all", choices=["dev", "test", "all"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_guard(_cmd_cases))

    p = common(sub.add_parser("fetch", help="build the cases' starts, truth packs and GFS references, all hashed"))
    p.add_argument("--cases", default="all")
    p.add_argument("--what", default="all", choices=["start", "truth", "refs", "all"])
    p.add_argument("--jobs", type=int, default=4)
    p.set_defaults(handler=_guard(_cmd_fetch))

    p = common(sub.add_parser("run", help="run a recipe on frozen dev cases and score it (writes receipt.json)"))
    p.add_argument("recipe", help="recipe file, or 'default'")
    p.add_argument("--cases", default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1, help="concurrent cases on a homogeneous forecast pool")
    p.add_argument("--keep-output", action="store_true", help="keep the history files (deleted once reduced)")
    p.add_argument("--no-score", action="store_true")
    p.set_defaults(handler=_guard(_cmd_run))

    p = common(sub.add_parser("score", help="score a run folder by the fixed rules (writes receipt.json)"))
    p.add_argument("dir")
    p.add_argument("--select", default=None, help='JSON filter of the components, e.g. {"var": "mslp"}')
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_guard(_cmd_score))

    p = common(sub.add_parser("submit", help="the one final submission: run and score the locked test set"))
    p.add_argument("recipe")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1, help="concurrent cases on a homogeneous forecast pool")
    p.add_argument("--keep-output", action="store_true")
    p.add_argument("--preflight", metavar="DEV_CASE", help="rehearse submission on one fresh dev forecast, "
                   "without opening the locked split or consuming a submission")
    p.set_defaults(handler=_guard(_cmd_submit))

    p = common(sub.add_parser("reference", help="score a reference row (gfs: NOAA's own forecasts)"))
    p.add_argument("name", choices=["gfs"])
    p.add_argument("--split", default="dev")
    p.add_argument("--final", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(handler=_guard(_cmd_reference))

    p = common(sub.add_parser("reduce", help="reduce again a run folder's kept history against the current truth"))
    p.add_argument("dir")
    p.add_argument("--keep-output", action="store_true")
    p.set_defaults(handler=_guard(_cmd_reduce))

    p = common(sub.add_parser("manifest", help="write the input manifest (--freeze: into the package)"))
    p.add_argument("--freeze", action="store_true")
    p.set_defaults(handler=_guard(_cmd_manifest))

    p = common(sub.add_parser("tolerance", help="measure the cross-card tolerance from receipts on two card classes"))
    p.add_argument("receipts", nargs="+", help="receipts of one recipe, from exactly two card classes")
    p.add_argument("--factor", type=float, default=3.0)
    p.add_argument("--out", required=True)
    p.set_defaults(handler=_guard(_cmd_tolerance))

    v = words.add_parser("verify", help="EXPERIMENTAL: re-run a hillclimb receipt and check it")
    common(v)
    v.add_argument("receipt")
    v.add_argument("--cases", default=None, help="comma-separated case ids (default: every case of the receipt)")
    v.add_argument("--out", default=None)
    v.add_argument("--reuse-run", default=None,
                   help="a bench run folder of the same recipe on this machine whose cases count as the re-run")
    v.set_defaults(handler=_guard(_cmd_verify))
