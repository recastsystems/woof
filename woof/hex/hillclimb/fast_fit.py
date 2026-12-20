# SPDX-License-Identifier: Apache-2.0
"""Timed column training and fair ensemble scoring on native 120 km trajectory windows."""

from __future__ import annotations

import math
from pathlib import Path
import time

from . import fast_data as data
from . import ml

NOISE = (.6, .35)  # K and g/kg, fixed for all candidates
MEMBERS = 4
EVAL_SEED = 12040962


def fair_crps(residuals):
    """Unbiased finite-ensemble CRPS, ensemble axis first, forecast minus observation."""
    n = residuals.shape[0]
    if n < 2:
        raise ValueError("fair CRPS requires at least two members")
    spread = sum((residuals[i] - residuals[j]).abs() for i in range(n) for j in range(i))
    return residuals.abs().mean(0) - spread / (n * (n - 1))


def skill(candidate, reference):
    """Equal weight per variable and lead, positive for an improvement."""
    import torch
    if (candidate.shape != reference.shape or not torch.isfinite(candidate).all() or
            not torch.isfinite(reference).all() or (candidate < 0).any() or (reference <= 0).any()):
        raise ValueError("need finite nonnegative CRPS and a positive matched reference at each lead")
    if (candidate == 0).any():
        return 100.
    return float(-100. * torch.expm1(torch.log(candidate.double() / reference.double()).mean()))


def response(model, x, projection, hours, precision):
    """Frozen-column approximation. No advection or feedback from the corrected state."""
    import torch
    from ..torch_bridge.column_features import THETA_CAP, QV_CAP
    from ..torch_bridge.fast_columns import batched_rates
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        theta, qv = batched_rates(model, x)
    t = (theta * projection).sum(1) * (ml.COLUMN_CAPS["theta"] / THETA_CAP * .925 ** (287. / 1004.))
    r = (qv * projection).sum(1) * (ml.COLUMN_CAPS["qv"] / QV_CAP * 1000.)
    return torch.stack((t, r), dim=1)[:, None] * (hours * 3600.)


def _batch(cache, split, device):
    import torch
    return tuple(torch.from_numpy(a).to(device) for a in data.load(cache, split))


def evaluate(model, batch, hours):
    import torch
    x, project, delta, area = batch
    # Same four independent Gaussian perturbations for a candidate and its uncorrected reference.
    rng = torch.Generator(device=x.device).manual_seed(EVAL_SEED)
    scale = delta.new_tensor(NOISE).view(1, 1, 2, 1)
    with torch.no_grad():
        totals, bases = [], []
        for start in range(0, len(x), 4):
            part = slice(start, start + 4)
            correction = response(model, x[part], project[part], hours, "fp32")
            raw = delta[part]
            draws = torch.randn((MEMBERS, *raw.shape), generator=rng, device=x.device) * scale
            ref = raw + draws
            weight = area[part, :, None]
            totals.append((fair_crps(ref + correction) * weight).sum(-1))
            bases.append((fair_crps(ref) * weight).sum(-1))
        sums, default = torch.cat(totals).double().cpu(), torch.cat(bases).double().cpu()
    a, b = sums.mean(0), default.mean(0)
    by_start, i = {}, 0
    for cid, n in data.VALID.items():
        by_start[cid] = skill(sums[i:i+n].mean(0), default[i:i+n].mean(0))
        i += n
    return {"skill": skill(a, b), "by_start": by_start, "crps": a.tolist(),
            "reference_crps": b.tolist(), "leads_h": list(data.LEADS), "variables": list(data.VARIABLES),
            "noise_std": list(NOISE), "members": MEMBERS, "noise_seed": EVAL_SEED,
            "reference": "cached 120 km Hex default physics with matched noise",
            "metric": "100 times one minus geometric mean fair CRPS ratio"}


def fit(spec, device="cuda", *, batches=None, deadline=None):
    """Run inside a lease. Include loads, warmup, export and evaluation in the wall budget."""
    start = time.monotonic()
    import torch
    from ..torch_bridge.column_tendency import ColumnPhysicsCorrector, save_weights

    gpu = device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise ValueError("the 120 km screen needs an available CUDA card")
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(2)
    out = Path(spec["out"])
    budget = spec["minutes"] * 60
    stop = start + budget if deadline is None else min(deadline, start + budget)
    timings = {}
    def stamp(label):
        if gpu:
            torch.cuda.synchronize()
        timings[label] = time.monotonic() - start - sum(timings.values())

    seed = spec["seed"]
    rng = torch.Generator(device=device).manual_seed(seed)
    if batches is None:
        batches = tuple(_batch(spec["cache"], split, device) for split in ("train", "held_out"))
    (x, project, delta, area), valid = batches
    # No reads from the validation tensors until the weights have been frozen on disk.
    stamp("imports_and_staging")
    model = ColumnPhysicsCorrector(seed=seed).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["decay"])
    hours = x.new_tensor(data.LEADS).view(1, -1, 1, 1)
    scale = x.new_tensor(NOISE).view(1, 1, 2, 1)
    def objective(features, projection, raw, weights, noise, curriculum):
        dx = response(model, features, projection, hours, spec["precision"])
        crps = fair_crps(raw + dx + noise)
        terms = ((crps / scale + spec["penalty"] * (dx / scale).square()) * weights[:, :, None]).sum(-1)
        return (terms.mean((0, 2)) * curriculum).sum()
    if spec["compile"]:
        objective = torch.compile(objective, fullgraph=True)
    phases = x.new_tensor([[1., 0., 0.], [.5, .5, 0.], [1./3] * 3])
    stamp("optimizer_setup")
    n, target = 0, spec["updates"]
    curve = []
    last = time.monotonic()
    block = 1
    while n < target:
        # Reserve time for scoring and writing the result. Synchronize between short blocks.
        if time.monotonic() >= stop - 12.:
            break
        for _ in range(min(target-n, block)):
            idx = torch.randint(len(x), (spec["batch"],), generator=rng, device=device)
            raw = delta[idx]
            noise = torch.randn((2, *raw.shape), generator=rng, device=device) * scale
            phase = min(2, n * 4 // target) if spec["curriculum"] else 2
            opt.zero_grad(set_to_none=True)
            loss = objective(x[idx], project[idx], raw, area[idx], noise, phases[phase])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            n += 1
        value = float(loss.detach())
        if not math.isfinite(value):
            raise ValueError("nonfinite trajectory loss")
        if n == 1 or n == target or n % 128 == 1:
            curve.append({"step": n, "objective": value, "leads": phase + 1})
        elapsed = max(.0001, time.monotonic() - last)
        if n == 1:
            stamp("first_update")
        block = max(1, min(16, int(block / elapsed)))
        last = time.monotonic()
    if not n:
        raise ValueError("budget exhausted during setup")
    stamp("remaining_updates")
    save_weights(out / "weights.npz", model)
    stamp("export")
    held = evaluate(model, valid, hours)
    stamp("held_out_score")
    wall = time.monotonic() - start
    if start + wall > stop:
        raise ValueError(f"Exceeded the {budget}s wall budget. This trial does not qualify")
    return {"score": held, "budget_s": budget, "wall_s": wall, "timings_s": timings, "updates": n,
            "stop": "update limit" if n == target else "time reserve", "curve": curve,
            "card": torch.cuda.get_device_name() if gpu else "cpu",
            "torch": torch.__version__, "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if gpu else 0,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20 if gpu else 0}


def fit_many(spec, device="cuda"):
    """One admission and one data load. Model, optimizer, random draws and gradients restart every trial."""
    from .bench_common import write_json
    start = time.monotonic()
    deadline = start + spec["minutes"] * 60
    batches = tuple(_batch(spec["cache"], split, device) for split in ("train", "held_out"))
    stage = time.monotonic() - start
    rows = []
    for index, config in enumerate(spec["candidates"], 1):
        if time.monotonic() >= deadline - 12.:
            break
        directory = Path(spec["out"]) / f"move-{index:02d}"
        directory.mkdir()
        trial = {**config, "out": str(directory), "cache": spec["cache"]}
        write_json(directory / "request.json", trial)
        result = fit(trial, device, batches=batches, deadline=deadline)
        end = time.monotonic() - start
        result["sweep"] = {"position": index, "through_s": end, "shared_stage_s": stage,
                           "planned": len(spec["candidates"]), "proposal_sha256": spec["proposal_sha256"]}
        write_json(directory / "result.json", result)
        rows.append(index)
        if result["updates"] != config["updates"]:
            break
    return {"finished": rows, "planned": len(spec["candidates"]), "wall_s": time.monotonic() - start,
            "budget_s": spec["minutes"] * 60, "shared_stage_s": stage}
