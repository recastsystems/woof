# SPDX-License-Identifier: Apache-2.0
"""Opt-in, timed ML screen on stored 120 km trajectories. The 60 km score is separate."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from . import bench_receipt, fast_data as data, ml
from .bench_common import canonical_json, cases_table_sha256, sha256_file, sha256_text, utc_now, write_json

SCHEMA = "gpuwm-hex.hillclimb-fast/1"
DEFAULTS = {"minutes": 5, "seed": 20261120, "updates": 512, "lr": .001, "batch": 4, "penalty": .01,
            "decay": .01, "precision": "fp32", "compile": False, "curriculum": True}
STORE = "hillclimb/trials"


def validate(config):
    if set(config) != set(DEFAULTS):
        raise ValueError("expected exactly the documented fast training controls")
    for key, low, high in (("seed", 0, 2**31 - 1), ("updates", 1, 1000000), ("batch", 1, 8)):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"{key} must be an integer in [{low}, {high}]")
    if type(config["minutes"]) is not int or config["minutes"] not in (5, 15):
        raise ValueError("choose a 5 or 15 minute wall budget")
    for key in ("compile", "curriculum"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("lr", "penalty", "decay"):
        value = config[key]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be finite in [0, 1]")
    if config["lr"] == 0:
        raise ValueError("lr must be positive")
    if config["precision"] not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")


def _record(out, config, result, store, root):
    from .recipe import load
    digest = sha256_file(out / "weights.npz")
    manifest = ml.seal_manifest({"schema": ml.SCHEMA, "architecture": ml.COLUMN, "autograd": "trajectory",
                                 "cases_sha256": cases_table_sha256(), **data.training_provenance(),
                                 "caps": ml.COLUMN_CAPS, "weights_file": "weights.npz", "weights_sha256": digest,
                                 "fit": {"config": config, "updates": result["updates"],
                                         "objective": "two-member fair CRPS and scaled rate penalty"}})
    write_json(out / "manifest.json", manifest)
    ml.register_artifact(out, root)
    recipe = load({"options": {"ml.architecture": ml.COLUMN, "ml.weights": digest, "ml.form": "column",
                               "ml.duration_steps": 240}})
    write_json(out / "recipe.json", recipe.canonical_doc())
    record = bench_receipt.seal({"schema": SCHEMA, "created_utc": utc_now(), "config": config,
                                 "recipe_id": recipe.recipe_id, "weights_sha256": digest,
                                 "manifest_sha256": manifest["manifest_sha256"], "source_sha256": data.SOURCE,
                                 "training": list(data.TRAIN), "held_out": list(data.VALID), "mesh": "x1.40962",
                                 "cache": data.PINS, "packages": bench_receipt.packages(),
                                 "scope": "Cached 120 km local rate response. Confirm on a new 60 km forecast.",
                                 **result})
    write_json(out / "fast-receipt.json", record)
    write_json(Path(store) / "fast" / (record["receipt_sha256"] + ".json"), record)
    return record


def run(cache, out, *, store=STORE, root=None, **kwargs):
    """The queue wait does not count. Measure from the start of the worker through its held-out score."""
    config = {**DEFAULTS, **kwargs}
    validate(config)
    out, cache = Path(out).resolve(), Path(cache).resolve()
    if not (cache / "data.json").is_file():
        raise ValueError("stage the paired data with fast prepare first")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("each fast trial requires an empty output folder")
    spec = {**config, "cache": str(cache), "out": str(out)}
    write_json(out / "request.json", spec)
    result = _launch(out, config["minutes"])
    return _record(out, config, result, store, root)


def _launch(out, minutes):
    template = os.environ.get("WOOF_HEX_HILLCLIMB_FAST_POOL") or os.environ.get("WOOF_HEX_HILLCLIMB_POOL", "")
    prefix = shlex.split(template.format(name="fast-" + sha256_text(str(out))[:10], vram=8192, host=8192, est=minutes * 60 + 30))
    cmd = prefix + [sys.executable, "-m", "woof.hex.hillclimb.fast", str(out / "request.json")]
    log = out / "fit.log"
    with log.open("x") as fd:
        code = subprocess.call(cmd, stdout=fd, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"fast worker exited {code}, see {log}. " + log.read_text(errors="replace")[-700:])
    return json.loads((out / "result.json").read_text())


def candidates(proposals, minutes, seed):
    if not isinstance(proposals, list) or not 1 <= len(proposals) <= 64:
        raise ValueError("sweep expects a JSON list of 1 to 64 trial objects")
    configs = []
    for row in proposals:
        if not isinstance(row, dict) or set(row) - (set(DEFAULTS) - {"minutes", "seed"}):
            raise ValueError("use documented fast settings per trial. The seed and minutes are shared")
        config = {**DEFAULTS, **row, "minutes": minutes, "seed": seed}
        validate(config)
        if config in configs:
            raise ValueError("duplicate proposal in the same sweep")
        configs.append(config)
    return configs


def sweep(cache, out, proposals, *, minutes=5, seed=20261120, store=STORE, root=None):
    configs = candidates(proposals, minutes, seed)
    out, cache = Path(out).resolve(), Path(cache).resolve()
    if not (cache / "data.json").is_file():
        raise ValueError("stage the paired data with fast prepare first")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("each fast sweep requires an empty output folder")
    spec = {"cache": str(cache), "out": str(out), "minutes": minutes, "candidates": configs,
            "proposal_sha256": sha256_text(canonical_json(configs))}
    write_json(out / "request.json", spec)
    report = _launch(out, minutes)
    ranked = []
    for i in report["finished"]:
        folder = out / f"move-{i:02d}"
        result = json.loads((folder / "result.json").read_text())
        config = configs[i-1]
        r = _record(folder, config, result, store, root)
        if result["updates"] == config["updates"]:
            ranked.append({"position": i, "recipe_id": r["recipe_id"], "skill": r["score"]["skill"],
                           "receipt_sha256": r["receipt_sha256"], "folder": folder.name})
    ranked.sort(key=lambda r: (-r["skill"], r["position"]))
    result = bench_receipt.seal({**report, "ranking": ranked, "proposal_sha256": spec["proposal_sha256"],
                                 "best": ranked[0]["folder"] if ranked else None})
    write_json(out / "sweep.json", result)
    return result


def receipts(store):
    """Check the content-addressed 120 km trial records before using any scores."""
    for path in sorted((Path(store) / "fast").glob("*.json")):
        r = json.loads(path.read_text())
        if (r.get("schema") != SCHEMA or not bench_receipt.check_seal(r) or path.stem != r["receipt_sha256"]
                or r.get("cache") != data.PINS):
            raise ValueError(f"{path} changed or belongs to a different trajectory screen")
        yield r


def leaderboard(store, regular):
    """Show the matching full scores only for the exact exported recipe. Do not pool different cases."""
    rows = []
    for r in receipts(store):
        matches = [t for t in regular if t["trial"].split(".")[0] == r["recipe_id"]]
        rows.append({"recipe_id": r["recipe_id"], "fast_skill": r["score"]["skill"], "wall_s": r["wall_s"],
                     "budget_s": r["budget_s"], "updates": r["updates"], "receipt_sha256": r["receipt_sha256"],
                     "regular_dev": [{k: t[k] for k in ("trial", "cases", "composite")} for t in matches]})
    return sorted(rows, key=lambda t: (-t["fast_skill"], t["receipt_sha256"]))


def action(args):
    a = dict(args)
    mode = a.pop("action")
    if mode == "prepare":
        return data.prepare(**a)
    if mode == "run":
        return run(**a)
    if mode == "sweep":
        return sweep(**a)
    raise ValueError("choose prepare, run or sweep")


def _cli(args):
    try:
        keys = set(DEFAULTS) | {"source", "cache", "out", "store", "root", "action"}
        values = {k: v for k, v in vars(args).items() if k in keys}
        if args.action == "sweep":
            values["proposals"] = json.loads(Path(args.proposals).read_text(encoding="utf-8"))
        print(json.dumps(action(values), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"hillclimb fast: {exc}", file=sys.stderr)
        return 2


def add_parsers(words):
    p = words.add_parser("fast", help="EXPERIMENTAL: train on stored 120 km Hex trajectories and score held-out ERA5")
    subs = p.add_subparsers(dest="action", required=True)
    stage = subs.add_parser("prepare", help="check the hex-era5-v1 archive and stage 2016 and 2017 once (CPU, zarr 3)")
    stage.add_argument("source", help="hex-era5-v1/v1 folder containing MANIFEST.json")
    stage.add_argument("--cache", required=True, help="empty output folder for the 120 km screen")
    stage.set_defaults(handler=_cli)
    fit = subs.add_parser("run", help="fit a column network and report four-member fair CRPS on 2017",
                          description="One CUDA card. Fit on 2016, then score the frozen export on 2017. "
                                      "Local rate approximation only. Use bench run on dev for a full score.",
                          formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    fit.add_argument("--cache", required=True, help="output of fast prepare")
    fit.add_argument("--out", required=True, help="new weights, manifest, recipe and receipt folder")
    fit.add_argument("--store", default=STORE, help="local history shown by trials list")
    fit.add_argument("--root", help="benchmark root for weights registration")
    fit.add_argument("--minutes", type=int, choices=(5, 15), help="wall budget after admission")
    fit.add_argument("--seed", type=int, help="initialization, minibatches and training noise")
    fit.add_argument("--updates", type=int, help="stop early after this many AdamW steps")
    fit.add_argument("--lr", type=float, help="AdamW learning rate")
    fit.add_argument("--decay", type=float, help="AdamW weight decay")
    fit.add_argument("--penalty", type=float, help="regularize the squared local response in noise units")
    fit.add_argument("--batch", type=int, help="full native windows per update, 1 through 8")
    fit.add_argument("--precision", choices=("fp32", "bf16"), help="training matmuls only. Scoring stays FP32")
    fit.add_argument("--compile", action="store_true", help="compile the training loss inside the wall budget")
    fit.add_argument("--curriculum", action=argparse.BooleanOptionalAction, help="grow from 6 to 12 to 24 h")
    fit.set_defaults(handler=_cli, **DEFAULTS)
    group = subs.add_parser("sweep", help="one GPU lease and wall budget for a list of independent fast trials")
    group.add_argument("proposals", help="JSON array of run settings, e.g. two objects with different lr values")
    group.add_argument("--cache", required=True, help="output of fast prepare")
    group.add_argument("--out", required=True, help="new sweep and per-trial artifact directory")
    group.add_argument("--minutes", choices=(5, 15), default=5, type=int, help="total time for the whole list")
    group.add_argument("--seed", default=20261120, type=int, help="reset to this seed before each fit")
    group.add_argument("--store", default=STORE, help="trial history")
    group.add_argument("--root", help="model registry root")
    group.set_defaults(handler=_cli)


TOOLS = [{"name": "fast", "description": "Prepare a 120 km trajectory cache (source and cache) or run one "
          "5 or 15 minute GPU trial (cache and out). Use sweep with proposals, cache and out to share one "
          "budget and GPU admission. Trains 2016 column rates and scores a four-member ERA5 "
          "CRPS proxy on 2017. See trials list and confirm the exported recipe with bench run on dev.",
          "input_schema": {"type": "object", "required": ["action", "cache"], "properties": {
              "action": {"enum": ["prepare", "run", "sweep"]},
              "proposals": {"type": "array", "items": {"type": "object"}, "minItems": 1, "maxItems": 64},
              "minutes": {"enum": [5, 15]},
              "precision": {"enum": ["fp32", "bf16"]},
              **{k: {"type": "string"} for k in ("cache", "source", "out", "store", "root")},
              **{k: {"type": "integer"} for k in ("updates", "batch", "seed")},
              **{k: {"type": "number"} for k in ("lr", "decay", "penalty")},
              **{k: {"type": "boolean"} for k in ("compile", "curriculum")}}}, "handler": action}]


if __name__ == "__main__":
    from .fast_fit import fit, fit_many
    request = json.loads(Path(sys.argv[1]).read_text())
    worker = fit_many if "candidates" in request else fit
    write_json(Path(request["out"]) / "result.json", worker(request))
