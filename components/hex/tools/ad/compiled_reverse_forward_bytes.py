#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Does the compiled reverse leave the forward untouched? A check that can fail.

In ONE process: a forward of the dry dynamical core step from the init (A), then the compiled adjoint and tangent
(``--reverse compiled``'s own calls), then the forward again, both on a newly built dycore (B) and on the first
dycore object restored to its start (C). In a FRESH process (``python -I``, nothing of woof.hex.ad imported): the same
forward (F). Every prognostic array of A, B and C is compared with F byte for byte. It also checks that the observed
dycore's ``cp`` is the object it was before the adjoint, that its kernel cache carries no engine, and that no engine
and no compiled-rule module state is left after the adjoint.

    python tools/ad/compiled_reverse_forward_bytes.py --grid G.grid.nc --init init.nc --out DIR [--steps 2]

Exit 0 and ``ALL 0 BYTES`` when every comparison is 0 bytes and nothing outlived the adjoint; exit 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

KEYS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")


def forward(grid: str, init: str, steps: int, levels: int, dt: float) -> dict:
    import cupy as cp
    from woof.hex.ad.compiled.dycore import build_dry_dycore
    dycore = build_dry_dycore(grid, init, n_levels=levels, dt=dt)
    for _ in range(steps):
        res = dycore.step_device()
        dycore.atmosphere = res.atmosphere
    cp.cuda.Stream.null.synchronize()
    return {k: cp.asnumpy(getattr(dycore.atmosphere.state, k)) for k in KEYS}, dycore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--grid", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--levels", type=int, default=45)
    ap.add_argument("--dt", type=float, default=60.0)
    ap.add_argument("--fresh", default=None, help=argparse.SUPPRESS)   # the fresh process writes here
    a = ap.parse_args()
    import numpy as np
    if a.fresh:
        state, _ = forward(a.grid, a.init, a.steps, a.levels, a.dt)
        leaked = sorted(m for m in sys.modules if m.startswith(("hexcore.ad.compiled.engine",
                                                                 "hexcore.ad.compiled.tape",
                                                                 "hexcore.ad.compiled.kernels")))
        np.savez(a.fresh, **state)
        print(f"fresh process: forward written; compiled-reverse modules imported: {leaked or 'none'}", flush=True)
        return 0 if not leaked else 1

    a.out.mkdir(parents=True, exist_ok=True)
    import cupy as cp
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.dycore import build_dry_dycore
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad, mpas_v841_fast_gather as fg, det_scatter_parallel as ds

    A, first = forward(a.grid, a.init, a.steps, a.levels, a.dt)
    # the first object's start, for C: a dycore built the same way, before any step
    start_dycore = build_dry_dycore(a.grid, a.init, n_levels=a.levels, dt=a.dt)
    start = E.snapshot_dycore_state(start_dycore)
    del start_dycore

    cache = E.ObservingKernelCache(engine=None)
    obs = build_dry_dycore(a.grid, a.init, n_levels=a.levels, dt=a.dt, kernel_cache=cache)
    cp_before = obs.cp
    base = E.snapshot_dycore_state(obs)
    rng = np.random.default_rng(7)
    cot = {k: rng.standard_normal(base[k].shape) for k in KEYS}
    offload = int(obs.ncells) > 60000
    g, info = E.run_dycore_uncheckpointed_adjoint(obs, cache, base, 1, cot, offload_intermediates=offload)
    dy, info_tl = E.run_dycore_whole_step_tl(obs, cache, base, {k: rng.standard_normal(base[k].shape) * 1e-3
                                                                  for k in KEYS}, n_steps=1)
    try:   # an exception inside the observed block must leave the dycore as it was
        with E.NativeCompiledAdjointEngine() as eng, E.observing(obs, cache, eng):
            raise KeyError("planted")
    except KeyError:
        pass
    left = {
        "dycore_cp_restored": obs.cp is cp_before,
        "cache_engine_none": cache.engine is None,
        "open_engine_none": E._OPEN_ENGINE is None,
        "rule_modules_empty": not mpas_dycore_ad._MOD_CACHE and mpas_dycore_ad._SPECIAL_MOD is None
        and mpas_dycore_ad._SCATTER_FN is None and all(v is None for v in mpas_dycore_ad._tape_pool().values()),
        "gather_modules_empty": not (fg._FAST_MODS or fg._FAST_MODS2 or fg._FAST_MODS3 or fg._FAST_MODS4)
        and not (fg._FN1_CACHE or fg._FN2_CACHE or fg._FN3_CACHE or fg._FN4_CACHE) and not fg._MESH_CACHE._edge_slots and not fg._MESH_CACHE._eoe_csr
        and not fg._MESH_CACHE._adv_csr,
        "scatter_modules_empty": ds._MOD_F32 is None and ds._MOD_F64 is None,
    }
    del obs, cache

    B, _ = forward(a.grid, a.init, a.steps, a.levels, a.dt)
    E.restore_dycore_state(first, start)
    for _ in range(a.steps):
        res = first.step_device()
        first.atmosphere = res.atmosphere
    cp.cuda.Stream.null.synchronize()
    C = {k: cp.asnumpy(getattr(first.atmosphere.state, k)) for k in KEYS}

    fresh = a.out / "fresh.npz"
    subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--grid", a.grid, "--init", a.init,
                    "--out", str(a.out), "--steps", str(a.steps), "--levels", str(a.levels), "--dt", str(a.dt),
                    "--fresh", str(fresh)], check=True)
    F = dict(np.load(fresh))

    def diff(x, y):
        return {k: int(np.count_nonzero(np.ascontiguousarray(x[k]).view(np.uint8)
                                        != np.ascontiguousarray(y[k]).view(np.uint8))) for k in KEYS}
    cmp = {"A_before_vs_fresh": diff(A, F), "B_new_after_vs_fresh": diff(B, F), "C_same_object_after_vs_fresh":
           diff(C, F)}
    total = sum(sum(v.values()) for v in cmp.values())
    nbytes = sum(int(np.asarray(F[k]).nbytes) for k in KEYS)
    ok = total == 0 and all(left.values())
    doc = {"grid": a.grid, "init": a.init, "steps": a.steps, "cells": int(F["rho"].shape[-1]), "bytes_per_state": nbytes,
           "diff_bytes": cmp, "left_after_adjoint": left, "adjoint_unhandled": info["unhandled_kernels"],
           "tangent_unhandled": info_tl["unhandled_kernels"], "pass": ok}
    (a.out / "forward_bytes.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    for name, v in cmp.items():
        print(f"{name}: {sum(v.values())} of {nbytes} bytes differ {v}", flush=True)
    print(f"left after the adjoint: {left}", flush=True)
    print("ALL 0 BYTES" if ok else "DIFFERS (or something outlived the adjoint)", flush=True)
    fresh.unlink(missing_ok=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
