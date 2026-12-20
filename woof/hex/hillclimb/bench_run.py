# SPDX-License-Identifier: Apache-2.0
"""Frozen cases and their forecasts: build a case's start once, run a recipe on it, hash and reduce what it wrote.

A case is prepared by the global door itself (``woof hex global --row global-60km ... --stage mesh|static|init``) in
``ROOT/cases/<id>/work``; its plan's own forecast command is the forecast every recipe runs, with the recipe's
forecast arguments added. The plain default recipe therefore runs exactly what ``woof hex global`` runs.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

from . import bench_fields as bf
from .bench_common import (NC_DIGEST_RULE, BenchError, cycle_datetime, dir_lock, load_cases, load_scorer,
                           nc_content_digest, sha256_file, write_json)
from .bench_truth import load_pack, obs_from_pack, rain_days, save_pack

HISTORY_RE = re.compile(r"^cuda-history\.(\d{4}-\d{2}-\d{2}_\d{2})\.(\d{2})\.(\d{2})\.nc$")
OUTPUT_GLOBS = ("cuda-history.*.nc", "gfs-sfcf.*.nc")
VRAM_MIB = 31600     # the forecast door's own admission figure for the 60 km gfs_v17 default on one card
HOST_MIB = 28000


def _hex(*args: str) -> list[str]:
    return [sys.executable, "-m", "woof.hex", *args]


def global_args(case: dict, table: dict) -> list[str]:
    a = ["global", "--row", table["row"], "--cycle", case["cycle"], "--hours", str(table["hours"]),
         "--history-every-minutes", str(table["history_every_minutes"]),
         f"--forecast-arg=--physics-suite={table['suite']}"]
    geog = os.environ.get("WOOF_HEX_HILLCLIMB_GEOG")
    if geog:
        a += ["--geog", geog]
    return a


def prepare_case(case: dict, root: Path, *, extra_global: list[str] | None = None, log: Callable = print) -> dict:
    """The case's start, built once: ROOT/cases/<id>/case.json names the init, its sha256 and the forecast argv."""

    table = load_cases()
    key = "default" if not extra_global else "g-" + __import__("hashlib").sha256(
        "\0".join(extra_global).encode()).hexdigest()[:12]
    cdir = root / "cases" / case["id"] / key
    with dir_lock(cdir):
        return _prepare_case_locked(case, table, cdir, key, extra_global, log)


def _prepare_case_locked(case: dict, table: dict, cdir: Path, key: str, extra_global, log) -> dict:
    meta_path = cdir / "case.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if Path(meta["init"]).exists():
            if meta.get("init_content_rule") != NC_DIGEST_RULE:   # frozen before this digest rule
                meta["init_content_sha256"] = nc_content_digest(Path(meta["init"]))
                meta["init_content_rule"] = NC_DIGEST_RULE
                write_json(meta_path, meta)
            return meta
    work = cdir / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    t0 = time.time()
    for stage in ("mesh", "static", "init"):
        argv = _hex(*global_args(case, table), *(extra_global or []), "--work-dir", str(work), "--stage", stage)
        with open(cdir / f"{stage}.log", "w") as f:
            r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            tail = (cdir / f"{stage}.log").read_text(errors="replace")[-600:]
            raise BenchError(f"{case['id']}: the global door's {stage} stage exited {r.returncode}: {tail}")
    plan = json.loads((work / "global-plan.json").read_text())
    argv = list(plan["commands"]["forecast"])
    init = Path(argv[argv.index("--init") + 1])
    grid = Path(argv[argv.index("--grid") + 1])
    if key == "default":
        # the decoded intermediate of the GFS start: the forecast reads init.nc and the GFS products, not this.
        # THE BREAKAGE THIS PREVENTS (start-mode builds, 18 Dec 2026): the gfs_v17 start of any other source reads the
        # MET file at the forecast, so a start built with --source keeps it
        for p in init.parent.glob("MET:*"):
            p.unlink()
    meta = {
        "case": case["id"], "cycle": case["cycle"], "key": key, "extra_global": extra_global or [],
        "init": str(init), "init_sha256": sha256_file(init), "init_content_sha256": nc_content_digest(init),
        "init_content_rule": NC_DIGEST_RULE,
        "grid": str(grid),
        "forecast_argv": argv, "plan_sha256": sha256_file(work / "global-plan.json"),
        "init_source_receipt": json.loads((init.parent / "init-source-receipt.json").read_text()).get("decode"),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(meta_path, meta)
    log(f"case {case['id']} prepared in {meta['seconds']} s: init sha256 {meta['init_sha256'][:16]}")
    return meta


def case_forecast_argv(case_id: str, out_dir: str | Path, root: str | Path | None = None, *,
                       init: str | Path | None = None) -> list[str]:
    """The exact forecast command of a frozen case (the global door's plan), writing into ``out_dir``."""

    from .bench_common import bench_root, case_by_id

    root = bench_root(root)
    meta = prepare_case(case_by_id(case_id), root)
    a = list(meta["forecast_argv"])
    out_dir = Path(out_dir)
    a[a.index("--out") + 1] = str(out_dir / "forecast")
    a[a.index("--scratch") + 1] = str(out_dir / "scratch")
    if init is not None:
        a[a.index("--init") + 1] = str(init)
    return a


def pool_prefix(name: str, est_s: int) -> list[str]:
    tpl = os.environ.get("WOOF_HEX_HILLCLIMB_POOL", "").strip()
    # inside a caller's own card lease (the climb runner's leased child) no second lease is taken
    if not tpl or os.environ.get("WOOF_HEX_HILLCLIMB_IN_LEASE") == "1":
        return []
    return shlex.split(tpl.format(name=name, est=int(est_s), vram=VRAM_MIB, host=HOST_MIB))


def run_forecast(argv: list[str], env: dict | None, cdir: Path, name: str, est_s: int = 1500) -> dict:
    """One ``woof hex forecast`` (``argv`` without the program: ``["forecast", ...]``) through the card pool when
    WOOF_HEX_HILLCLIMB_POOL is set; the post-run observation scorecard of the forecast door is off (the global
    door's ``--skip score``: the bench scores with its own scorer). Returns {returncode, seconds, log}."""

    cdir.mkdir(parents=True, exist_ok=True)
    full_env = dict(os.environ)
    # Untracked rates could supply verifying observations or bypass the recipe's weights hash.
    for key in ("WOOF_HEX_LEARNED_CORRECTION", "WOOF_HEX_EXTERNAL_TENDENCY", "GPUWM_HEX_NEURAL_PBL",
                "WOOF_HEX_HILLCLIMB_MODEL"):
        if full_env.get(key):
            raise BenchError(f"{key}: untracked forecast input. Unset it and register the training manifest")
    full_env.update({k: str(v) for k, v in (env or {}).items()})
    full_env["WOOF_HEX_OBSERVATION_SCORING"] = "off"
    cmd = pool_prefix(name, est_s) + _hex(*argv)
    write_json(cdir / "command.json", {"argv": cmd, "env_set": dict(sorted((env or {}).items())),
                                      "WOOF_HEX_OBSERVATION_SCORING": "off"})
    log = cdir / "forecast.log"
    t0 = time.time()
    for attempt in range(3):
        with open(log, "w") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env)
        # THE BREAKAGE THIS PREVENTS (18 Dec 2026, one 32 GB card): a lease sized to the door's own figure let a small
        # co-tenant into the card's last gigabyte, and the forecast door then refused the run before its start
        # ("Not enough GPU memory"); the refusal is retried with the card's next lease instead of ending the run
        if r.returncode == 0 or "Not enough GPU memory" not in log.read_text(errors="replace")[-4000:]:
            break
        time.sleep(30)
    return {"returncode": r.returncode, "seconds": round(time.time() - t0, 1), "log": str(log)}


def output_hashes(forecast_dir: Path) -> dict[str, str]:
    out = {}
    for pat in OUTPUT_GLOBS:
        for p in sorted(forecast_dir.glob(pat)):
            out[p.name] = sha256_file(p)
    return out


def output_content_hashes(forecast_dir: Path) -> dict[str, str]:
    out = {}
    for pat in OUTPUT_GLOBS:
        for p in sorted(forecast_dir.glob(pat)):
            out[p.name] = nc_content_digest(p)
    return out


def _frames(forecast_dir: Path, case: dict) -> dict[int, Path]:
    cyc = cycle_datetime(case)
    out = {}
    for p in forecast_dir.iterdir():
        m = HISTORY_RE.match(p.name)
        if not m:
            continue
        v = _dt.datetime.strptime(f"{m.group(1)}:{m.group(2)}:{m.group(3)}", "%Y-%m-%d_%H:%M:%S").replace(
            tzinfo=_dt.timezone.utc)
        out[int(round((v - cyc).total_seconds() / 3600.0))] = p
    return out


def _export_one(history: Path, grid: Path, init: Path, start: str, window: str, field_set: str, out: Path) -> Path:
    shutil.rmtree(out, ignore_errors=True)
    argv = _hex("export", "--history", str(history), "--mesh", str(grid), "--init", str(init), "--out", str(out),
                "--window", window, "--view", "v", "--field-set", field_set, "--simulation-start", start,
                "--overwrite")
    # the any-point column store the export also writes is not read by the scorer (WOOF_COLUMNS=off skips it)
    r = subprocess.run(argv, capture_output=True, text=True, env=dict(os.environ, WOOF_COLUMNS="off"))
    if r.returncode != 0:
        raise BenchError(f"export of {history.name} onto {window} failed: {r.stdout[-400:]}{r.stderr[-400:]}")
    frames = sorted((out / "v").rglob("wrfout_d01_*"))
    if len(frames) != 1:
        raise BenchError(f"export of {history.name}: {len(frames)} frames written, expected 1")
    return frames[0]


def reduce_case(forecast_dir: Path, case: dict, truth: dict, grid: Path, init: Path, work: Path) -> dict:
    """The scored form of one forecast: 1.5 degree fields, model equivalents of the withheld observations and daily
    rain on the GPCP grid, from the history frames through the Rust converter."""

    table = load_cases()
    scorer = load_scorer()
    frames = _frames(forecast_dir, case)
    start = cycle_datetime(case).strftime("%Y-%m-%d_%H:%M:%S")
    data: dict[str, np.ndarray] = {}
    acc10: dict[int, np.ndarray] = {}
    for lead in [0] + [int(x) for x in table["leads_h"]]:
        if lead not in frames:
            raise BenchError(f"{case['id']}: no history frame at +{lead} h in {forecast_dir}")
        rf = _export_one(frames[lead], grid, init, start, "latlon:-89.5,89.5,0.5,359.5,1", "surface",
                         work / f"r{lead}")
        acc10[lead] = bf.rain_from_wrfout(rf)
        shutil.rmtree(work / f"r{lead}", ignore_errors=True)
        if lead == 0:
            continue
        wf = _export_one(frames[lead], grid, init, start, "latlon:-90,90,0,359.5,0.5", "full", work / f"f{lead}")
        st = bf.stack_from_wrfout(wf, scorer)
        shutil.rmtree(work / f"f{lead}", ignore_errors=True)
        for name, f in bf.fields15(st, scorer).items():
            data[f"fc_{lead}_{name}"] = f
        for fam, eq in bf.obs_equivalents(st, obs_from_pack(truth, lead), scorer).items():
            for k, arr in eq.items():
                data[f"eq_{lead}_{fam}_{k}"] = arr
    for s, e in rain_days(case, int(table["hours"])):
        data[f"rain_{s}_{e}"] = np.maximum(acc10[e] - acc10[s], 0.0)
    return data


def run_case(case: dict, recipe: Any, out_dir: Path, root: Path, *, keep_output: bool = False,
             start_info: dict | None = None, defer_finish: bool = False, log: Callable = print) -> dict:
    """One recipe on one frozen case: forecast (through the card pool when WOOF_HEX_HILLCLIMB_POOL is set), output
    hashes, the reduced pack; the history is deleted afterwards unless ``keep_output``."""

    from .bench_receipt import card

    meta = prepare_case(case, root, extra_global=list(getattr(recipe, "global_args", lambda: [])() or []) or None)
    cdir = out_dir / case["id"]
    cdir.mkdir(parents=True, exist_ok=True)
    init = Path(start_info["init"]) if start_info else Path(meta["init"])
    argv = list(meta["forecast_argv"])
    argv[argv.index("--out") + 1] = str(cdir / "forecast")
    argv[argv.index("--scratch") + 1] = str(cdir / "scratch")
    argv[argv.index("--init") + 1] = str(init)
    argv += list(recipe.forecast_args() or []) + list((start_info or {}).get("forecast_args", []))
    env = {k: str(v) for k, v in (recipe.env() or {}).items()}
    env.update({k: str(v) for k, v in ((start_info or {}).get("env") or {}).items()})
    model = None
    if getattr(recipe, "track", None) == "ml":
        from . import ml
        evidence = cdir / ("ml-" + __import__("uuid").uuid4().hex + ".json")
        model_env, model = ml.forecast_env(ml.settings(recipe.options), root, init, meta["grid"], evidence)
        env.update(model_env)
    shutil.rmtree(cdir / "forecast", ignore_errors=True)
    r = run_forecast(argv, env, cdir, f"hexbench-{case['id']}", 1500)
    seconds = r["seconds"]
    if r["returncode"] != 0:
        tail = (cdir / "forecast.log").read_text(errors="replace")[-800:]
        raise BenchError(f"{case['id']}: forecast exited {r['returncode']} after {seconds} s: {tail}")
    hashes = output_hashes(cdir / "forecast")
    door_seconds = None
    try:   # the forecast door's own wall time (the command's wall above includes any wait for a card lease)
        door_seconds = json.loads((cdir / "forecast" / "forecast-receipt.json").read_text()).get("door_seconds")
    except (OSError, ValueError):
        pass
    pending = {"forecast_door_seconds": door_seconds, "case": case["id"], "recipe_id": getattr(recipe, "recipe_id", None), "outputs": hashes,
               "forecast_seconds": seconds,
               "init": str(init), "grid": meta["grid"],
               "init_sha256": sha256_file(init) if start_info else meta["init_sha256"],
               "init_content_sha256": nc_content_digest(init) if start_info else meta.get("init_content_sha256"),
               "card": card(),
               "start": (start_info or {}).get("receipt")}
    if model:
        if not evidence.is_file():
            raise BenchError("the forecast never applied the requested ML correction")
        used = json.loads(evidence.read_text())
        if used["weights_sha256"] != model["weights_sha256"] or used["manifest_sha256"] != model["manifest_sha256"]:
            raise BenchError("the applied model differs from the registered training manifest")
        pending["ml"] = {"binding": model, "applied": used}
    write_json(cdir / "case-forecast.json", pending)
    log(f"{case['id']}: forecast {seconds} s, {len(hashes)} output files hashed")
    if defer_finish:
        return pending
    return finish_case(case, cdir, root, keep_output=keep_output, log=log)


def finish_case(case: dict, cdir: Path, root: Path, *, keep_output: bool = False, truth_wait_s: float = 14400.0,
                log: Callable = print) -> dict:
    """Reduce a finished forecast against its case's truth pack (waiting for a truth build in progress, else
    building it), write case-run.json, and delete the history unless ``keep_output``."""

    from .bench_truth import build_truth
    from .bench_common import Ledger

    pending = json.loads((cdir / "case-forecast.json").read_text())
    # the truth pack: built here unless another process holds its lock, which this waits for
    tp = build_truth(case, root, load_cases(), ledger=Ledger(), log=log)
    truth = load_pack(tp)
    reduced = reduce_case(cdir / "forecast", case, truth, Path(pending["grid"]), Path(pending["init"]),
                          cdir / "reduce-work")
    shutil.rmtree(cdir / "reduce-work", ignore_errors=True)
    digest = save_pack(cdir / "reduced.npz", reduced)
    info = {k: pending.get(k) for k in ("case", "recipe_id", "outputs", "forecast_seconds", "forecast_door_seconds",
                                         "init_sha256", "init_content_sha256", "card", "start")}
    if pending.get("ml"):
        info["ml"] = pending["ml"]
    info["outputs_content"] = output_content_hashes(cdir / "forecast")
    info["reduced_sha256"] = digest
    info["truth_content_sha256"] = json.loads((tp.parent / "sources.json").read_text()).get(
        "truth_npz_content_sha256")
    write_json(cdir / "case-run.json", info)
    if not keep_output:
        for pat in OUTPUT_GLOBS:
            for p in (cdir / "forecast").glob(pat):
                p.unlink()
        shutil.rmtree(cdir / "scratch", ignore_errors=True)
    log(f"{case['id']}: reduced {digest[:16]}")
    return info
