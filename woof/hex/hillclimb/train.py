# SPDX-License-Identifier: Apache-2.0
"""Experimental, dev-only column training through the native 60 km GFS reverse."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from . import ml
from .bench_common import (bench_root, cases_table_sha256, cycle_datetime, nc_content_digest, select_cases,
                           sha256_file, valid_time, write_json)

OBJECTIVE = "Mean squared 10-level dry theta (K) and vapour (g/kg) drift from the frozen initial column"


def _inputs(root, cases, steps, verify):
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("use each dev start once per batch")
    windows, sources, inputs = [], [], {}
    for case in cases:
        cid = case["id"]
        path = root / "cases" / cid / "default" / "case.json"
        if not path.is_file():
            raise ValueError(f"{cid}: prepare the frozen start first with bench fetch --what start --cases {cid}")
        meta = json.loads(path.read_text())
        key, digest = ml.start_pin(cid)
        init, grid = Path(meta["init"]), Path(meta["grid"])
        if not init.is_file() or not grid.is_file():
            raise ValueError(f"{cid}: stage the frozen grid and init before training")
        if meta["case"] != cid or meta["cycle"] != case["cycle"] or meta.get(key) != digest:
            raise ValueError(f"{cid}: start metadata differs from the frozen benchmark")
        verify_hash = nc_content_digest if key == "init_content_sha256" else sha256_file
        if verify and verify_hash(init) != digest:
            raise ValueError(f"{cid}: actual start content differs from the frozen benchmark")
        windows.append({"case": cid, "begin_utc": cycle_datetime(case).isoformat(),
                        "end_utc": valid_time(case, steps * .1).isoformat(), "steps": steps, "dt_s": 360})
        sources.append({"kind": "frozen-start", "case": cid, "sha256": digest, "digest_rule": key})
        inputs[cid] = {"init": str(init.resolve()), "grid": str(grid.resolve())}
    return windows, sources, inputs


def _rates(model, inputs, levels, caps):
    from torch.nn.functional import pad
    from ..torch_bridge.column_tendency import QV_CAP, THETA_CAP
    theta, qv = model(inputs)
    return {k: pad(rate * (caps[k] / factor), (0, 0, 0, levels - rate.shape[0])).contiguous()
            for k, rate, factor in (("theta", theta, THETA_CAP), ("qv", qv, QV_CAP))}


def _state(x):
    qv = x["scalars"][0, :10]
    theta = (x["rho_theta"][:10] / x["rho"][:10]) / (1. + (461.6 / 287.) * qv)
    return theta, qv


def _loss(terminal, target):
    theta, qv = _state(terminal)
    return .5 * ((theta - target[0]).square().mean() + ((qv - target[1]) * 1000.).square().mean())


def _network_check(model, x, levels, caps, rates, norm):
    """Check the weight pullback against finite changes, with native rate cotangents fixed."""
    import torch
    from ..torch_bridge.training.centered_check import check

    with torch.no_grad():
        center = {k: p.detach().clone() for k, p in model.named_parameters()}

        def project(delta):
            for key, p in model.named_parameters():
                p.copy_(center[key] + p.grad * (delta / norm))
            trial = _rates(model, x, levels, caps)
            return float(sum((trial[k][:10].double() * v.grad[:10]).sum() for k, v in rates.items()))

        pairs = []
        try:
            base = project(0.)
            for h in (.01, .005, .0025):
                pairs.append({"h": h, "plus": project(h), "minus": project(-h)})
        finally:
            for key, p in model.named_parameters():
                p.copy_(center[key])
        result = check(base, pairs, "coefficient", gradient=norm)
        result["scope"] = "Network VJP only, holding the native reverse's rate cotangents fixed"
        result["scale_gradient"] = base
        result["cap_gradient"] = {k: float((v[:10].double() * v.grad[:10]).sum()) / caps[k]
                                  for k, v in rates.items() if caps[k]}
        return result


def _record(run_global, window, steps, rates, duration):
    # A correction that expires within the window must also expire during the reverse.
    limit = {"rate_steps": duration} if 0 < duration < steps else {}
    return run_global(window, steps, rates=rates, fields=("rho", "rho_theta", "scalars"), **limit)


def _window(spec):
    """One isolated recording per process. Keep the engine's own memory and coverage checks."""
    from ..ad import gfs_v17_door as g

    step_count = spec["steps"]
    work = Path(spec["work"])
    args = argparse.Namespace(suite="gfs_v17", mesh="x1.163842", init=spec["init"], grid=spec["grid"],
                              steps=step_count, dt=360, out=str(work / "window"), card=None)
    g.refuse_missing_samf_nvcc("param-grad")
    g.refuse_fast_reverse("param-grad")
    g.strict_process("param-grad")
    g.refuse_uncovered("param-grad")
    run = g.Run(args, "param-grad")
    run.build()
    # The forecast compiler must initialize before torch selects a CUDA runtime.
    import numpy as np
    import torch
    from ..torch_bridge import column_tendency as col
    from ..torch_bridge.global_window import run_global
    from .ml_runtime import features

    start = time.monotonic()
    device = torch.device("cuda", torch.cuda.current_device())
    model = col.load_weights(Path(spec["center"])).to(device)
    x, levels = features(spec["init"], spec["grid"])
    if x.shape != (163842, 31) or levels != 55:
        raise ValueError("train needs the 60 km, 55-level benchmark start")
    features_gpu = torch.as_tensor(x, device=device)
    initial = {k: torch.as_tensor(run.x0[k], device=device) for k in ("rho", "rho_theta", "scalars")}
    target = tuple(a.detach().clone() for a in _state(initial))
    del initial
    rates = _rates(model, features_gpu, levels, spec["caps"])
    for value in rates.values():
        value.retain_grad()
    run.stage("prepare column network", start)
    start = time.monotonic()
    endpoint = _record(run_global, run.window, step_count, rates, spec.get("duration_steps", 0))
    loss = _loss(endpoint, target)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite training objective")
    run.stage("record global window", start)
    start = time.monotonic()
    loss.backward()
    run.stage("global adjoint and column weight gradients", start)
    gradients = {k: v.grad.detach().cpu().numpy() for k, v in model.named_parameters()}
    norm = math.sqrt(sum(float(np.sum(a.astype(np.float64)**2)) for a in gradients.values()))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("the native reverse gave no finite nonzero weight gradient")
    start = time.monotonic()
    check = _network_check(model, features_gpu, levels, spec["caps"], rates, norm)
    run.stage("check network pullback at fixed rate cotangents", start)
    col.atomic_npz(work / "gradient.npz", **gradients)
    report = {"network_check": check, "cycle": spec["case"], "loss": float(loss.detach()), "gradient_norm": norm,
              "parameters": sum(x.size for x in gradients.values()), "cells": run.cells, "levels": run.levels,
              "steps": run.steps, "center_sha256": sha256_file(Path(spec["center"])),
              "gradient_sha256": sha256_file(work / "gradient.npz"), "stages": run.stages,
              "card_peak_mib": run.card_peak_mib, "host_need_mib": run.host_need,
              "max_rate_grad": {k: float(v.grad.abs().max()) for k, v in rates.items()}}
    write_json(work / "gradient.json", report)
    print(json.dumps(report), flush=True)


def _fit(center, folders, out, rate, seed):
    """Pull back full native gradients, averaged with equal weight per dev start."""
    import numpy as np
    import torch
    from ..torch_bridge import column_optimizer as opt
    from ..torch_bridge.column_tendency import load_weights, save_weights
    from ..torch_bridge.training.smooth_step import per_date

    torch.set_num_threads(1)
    days = per_date([p / "gradient.json" for p in folders.values()], list(folders))
    model = load_weights(center)
    for param in model.parameters():
        param.grad = torch.zeros_like(param)
    for cid, folder in folders.items():
        doc = days[cid]
        if doc["network_check"]["size_pass"] is not True:
            raise ValueError(f"{cid}: network pullback failed or no consistent centered pair, see gradient.json")
        path = folder / "gradient.npz"
        if doc["center_sha256"] != sha256_file(center) or doc["gradient_sha256"] != sha256_file(path):
            raise ValueError(f"{cid}: weights or gradient changed during the batch")
        with np.load(path, allow_pickle=False) as grads:
            for k, p in model.named_parameters():
                if tuple(p.shape) != grads[k].shape:
                    raise ValueError(f"{cid}: wrong shape for {k}")
                p.grad.add_(torch.from_numpy(grads[k]), alpha=1. / len(days))
    update, _ = opt.adam_update(model, 1, learning_rate=rate)
    predicted = sum(float((p.grad.double() * update[k].double()).sum()) for k, p in model.named_parameters())
    if not math.isfinite(predicted) or predicted >= 0:
        raise ValueError("the optimizer gave no descent direction")
    opt.trial(model, {k: p.detach().clone() for k, p in model.named_parameters()}, update, 0)
    save_weights(out, model)
    return {"objective": OBJECTIVE, "seed": seed, "learning_rate": rate, "optimizer": "Adam",
            "predicted_change": predicted, "mean_loss_before": sum(d["loss"] for d in days.values()) / len(days),
            "gradients": list(days.values())}


def train(cases, out, *, root=None, steps=1, learning_rate=.001, seed=20261120, duration_steps=0, plan=False):
    """One full-batch Adam step, using only frozen dev starts and simulated endpoints."""
    if type(steps) is not int or not 1 <= steps <= 1200:
        raise ValueError("steps must be a positive number of 360 s steps within the five-day case")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if type(duration_steps) is not int or not 0 <= duration_steps <= 1200:
        raise ValueError("duration_steps must be 0 (all steps) or 1 to 1200")
    root, out = bench_root(root), Path(out).resolve()
    chosen = select_cases(cases)
    windows, sources, inputs = _inputs(root, chosen, steps, not plan)
    if 0 < duration_steps < steps:
        for window in windows:
            window["rate_steps"] = duration_steps
    m = {"schema": ml.SCHEMA, "architecture": ml.COLUMN, "autograd": "v0", "cases_sha256": cases_table_sha256(),
         "training_cases": list(inputs), "sources": sources, "windows": windows, "caps": ml.COLUMN_CAPS,
         "weights_file": "weights.npz"}
    if plan:
        return {"plan": m, "objective": OBJECTIVE, "windows": len(chosen), "learning_rate": learning_rate,
                "duration_steps": duration_steps, "device": "one native 60 km reverse per start, one at a time"}
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out}: choose a new training output folder to preserve the previous weights")
    from ..torch_bridge.column_tendency import ColumnPhysicsCorrector, save_weights
    out.mkdir(parents=True, exist_ok=True)
    center = out / "initial.npz"
    save_weights(center, ColumnPhysicsCorrector(seed=seed))
    folders = {}
    template = os.environ.get("WOOF_HEX_HILLCLIMB_TRAIN_POOL") or os.environ.get("WOOF_HEX_HILLCLIMB_POOL", "")
    for cid, paths in inputs.items():
        folder = out / "work" / cid
        folders[cid] = folder
        spec = {**paths, "case": cid, "center": str(center), "work": str(folder), "steps": steps,
                "duration_steps": duration_steps, "caps": m["caps"]}
        write_json(folder / "window.json", spec)
        prefix = shlex.split(template.format(name="train-" + cid, vram=96000, host=90000, est=2700 * steps))
        env = dict(os.environ, GPUWM_NUMERICS="strict", WOOF_HEX_NUMERICS="strict")
        command = prefix + [sys.executable, "-m", "woof.hex.hillclimb.train", str(folder / "window.json")]
        with (folder / "window.log").open("w") as log:
            proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            tail = (folder / "window.log").read_text(errors="replace")[-700:]
            raise RuntimeError(f"{cid}: native training exited {proc.returncode}. See {folder}/window.log. {tail}")
    m["fit"] = _fit(center, folders, out / m["weights_file"], learning_rate, seed)
    m["weights_sha256"] = sha256_file(out / m["weights_file"])
    write_json(out / "manifest.json", ml.seal_manifest(m))
    ml.register_artifact(out, root)
    from .recipe import load
    recipe = load({"options": {"ml.architecture": ml.COLUMN, "ml.weights": m["weights_sha256"],
                               "ml.form": "column", "ml.duration_steps": duration_steps}})
    write_json(out / "recipe.json", recipe.canonical_doc())
    return {"recipe": recipe.canonical_doc(), "recipe_id": recipe.recipe_id, "directory": str(out),
            "manifest": str(out / "manifest.json"), "weights_sha256": m["weights_sha256"], "fit": m["fit"]}


def _cli(args):
    try:
        if args.hillclimb_word == "register":
            result = ml.register_artifact(args.directory, args.root)
        else:
            result = train(**{k: getattr(args, k) for k in PROPERTIES})
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, KeyError, OSError, ImportError) as exc:
        print(f"hillclimb {args.hillclimb_word}: {exc}", file=sys.stderr)
        return 2


PROPERTIES = {"cases": {"type": "string", "description": "comma-separated frozen dev cases"},
              "out": {"type": "string", "description": "new output directory"},
              "root": {"type": "string", "description": "benchmark root with prepared starts"},
              "steps": {"type": "integer", "default": 1, "description": "360 s steps in each native reverse"},
              "learning_rate": {"type": "number", "default": .001, "description": "Adam step size"},
              "seed": {"type": "integer", "default": 20261120, "description": "column initialization seed"},
              "duration_steps": {"type": "integer", "default": 0, "description": "initial steps to correct in training and forecast, 0 for all"},
              "plan": {"type": "boolean", "default": False, "description": "check metadata only, use no card"}}


def add_parsers(words):
    p = words.add_parser("train", help="EXPERIMENTAL: train a bounded column network through the 60 km adjoint",
                         description=OBJECTIVE + ". One Adam step. Writes weights, manifest and recipe. Needs torch.")
    for name, spec in PROPERTIES.items():
        kw = {"action": "store_true"} if name == "plan" else {"type": {"integer": int, "number": float}.get(spec["type"], str)}
        p.add_argument("--" + name.replace("_", "-"), default=spec.get("default"), required=name in ("cases", "out"),
                       help=spec["description"], **kw)
    p.set_defaults(handler=_cli)
    p = words.add_parser("register", help="verify a training manifest and register its weights by content hash")
    p.add_argument("directory", help="local directory with manifest.json and weights")
    p.add_argument("--root", help="benchmark root")
    p.set_defaults(handler=_cli)


TOOLS = [{"name": "train", "description": "Train a column network through native Hex on dev starts. One Adam "
          "update on short-window theta and humidity drift. duration_steps limits training and forecast rates. "
          "Costs a native reverse per case unless plan=true. "
          "Returns registered weights, training manifest and recipe. No verifying observations.",
          "input_schema": {"type": "object", "required": ["cases", "out"], "properties": PROPERTIES},
          "handler": lambda a: train(**a)},
         {"name": "register_model", "description": "Check a local model's dev training provenance and weights hash, "
          "then register under the benchmark root. No card.",
          "input_schema": {"type": "object", "required": ["directory"], "properties": {
              "directory": {"type": "string"}, "root": {"type": "string"}}},
          "handler": lambda a: ml.register_artifact(a["directory"], a.get("root"))}]


if __name__ == "__main__":
    _window(json.loads(Path(sys.argv[1]).read_text()))
