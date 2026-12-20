"""Experimental CUDA stream test. Run separately with GPUWM_NUMERICS=strict and fast.

Advance the production pattern generators for 48 model hours with variable
accepted steps. Check a chain of hourly restarts against an uninterrupted
trajectory. This isolates spectral continuity from the full forecast.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def binding(seed):
    from woof.ensemble.stochastic import StochasticConfig, StochasticTimestepHook
    from woof.ensemble.stochastic_execution import StochasticPhysicsBinding

    policy = StochasticConfig.wrf_reference
    hook = StochasticTimestepHook(
        (381, 519), dx=3000, dy=3000, dt=18, member_seed=seed,
        sppt=policy("sppt"), skebs_psi=policy("skebs_psi"), skebs_theta=policy("skebs_theta"),
        spp=True, spp_levels={"conv": 4, "pbl": 49, "lsm": 9})
    return StochasticPhysicsBinding(hook, member_id=0)


def patterns(run, step, dt):
    hook = run.hook
    if run.next_update_index() != step:
        raise ValueError("wrong Philox index")
    hook.set_time_step(dt)
    hook.before_timestep(step)
    data = {"sppt": hook._pattern, **{"skebs_" + k: v for k, v in hook._forcing.items()}}
    for k, field in hook.parameter_patterns.items():
        # A broadcast stores one independent plane, repeated at all levels.
        if field.strides[0] != 0 or field.shape[0] != hook.spp_levels[k]:
            raise ValueError(f"unexpected SPP level layout for {k}")
        data["spp_" + k] = field[0]
    if len(data) != 7:
        raise ValueError("missing random stream")
    hook.complete_timestep()
    return data


def compare(cp, a, b, count, errors):
    if a.keys() != b.keys() or not a:
        raise ValueError("stream inventories differ or are empty")
    for key, x in a.items():
        y = b[key]
        if x.shape != y.shape or x.dtype != y.dtype or x.dtype != cp.float32:
            raise ValueError(f"incompatible words in {key}")
        if x.data.ptr == y.data.ptr or not x.size:
            raise ValueError(f"empty or aliased field {key}")
        count[key] += x.size
        errors[key] = errors.get(key, 0) + cp.count_nonzero(x.view(cp.uint32) != y.view(cp.uint32))


def exercise(seed, folder):
    import cupy as cp
    from woof.ensemble.stochastic_execution import checkpoint_payload, restore_checkpoint_payload

    control = {}
    compare(cp, {"zero": cp.array([0.], dtype=cp.float32)},
            {"zero": cp.array([-0.], dtype=cp.float32)}, Counter(), control)
    if int(control["zero"]) != 1:
        raise RuntimeError("signed-zero control failed")
    reference, candidate = binding(seed), binding(seed)
    counts, failures = Counter(), {}
    snapshots = []
    step = 0
    for hour in range(1, 49):
        # Each quarter hour is exactly divisible by its chosen time step.
        for dt in (12, 15, 18, 15):
            for _ in range(900 // dt):
                compare(cp, patterns(reference, step, dt), patterns(candidate, step, dt),
                        counts, failures)
                step += 1
        left, x = checkpoint_payload(reference)
        right, y = checkpoint_payload(candidate)
        if left != right or len(x) != 6:
            raise ValueError(f"wrong RNG state at hour {hour}")
        compare(cp, x, y, counts, failures)
        if any(int(value) for value in failures.values()):
            raise ValueError(f"stream divergence by hour {hour}: {failures}")
        words = {k: cp.asnumpy(v) for k, v in y.items()}
        encoded = json.dumps(right, allow_nan=False, sort_keys=True).encode()
        digest = hashlib.sha256(encoded)
        for key in sorted(words):
            digest.update(words[key].tobytes())
        snapshots.append(dict(hour=hour, steps=step, sha256=digest.hexdigest()))
        if hour < 48:
            path = folder / "streams.npz"
            np.savez(path, header=np.frombuffer(encoded, dtype=np.uint8), **words)
            candidate = binding(seed)
            with np.load(path, allow_pickle=False) as saved:
                restore_checkpoint_payload(candidate, json.loads(saved["header"].tobytes()),
                                           {k: saved[k] for k in saved.files if k != "header"})
            recovered, z = checkpoint_payload(candidate)
            if recovered != left:
                raise ValueError(f"wrong metadata restored at hour {hour}")
            compare(cp, x, z, counts, failures)
        print(json.dumps(snapshots[-1]), flush=True)
    return dict(shape_yx=[380, 518], dx_m=3000, seed=seed, hours=48, steps=step,
                mode=os.environ["GPUWM_NUMERICS"], bound_ulp=0, cuts=list(range(1, 48)),
                signed_zero_control=int(control["zero"]), snapshots=snapshots,
                words=counts, differences={k: int(n) for k, n in failures.items()},
                card=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("GPUWM_NUMERICS") not in ("strict", "fast"):
        parser.error("set GPUWM_NUMERICS to strict or fast")
    with TemporaryDirectory() as tmp:
        receipt = exercise(args.seed, Path(tmp))
    with args.out.open("x") as out:
        json.dump(receipt, out, indent=2, sort_keys=True)
