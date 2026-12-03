#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The coupled gfs_v17 window's forward, step by step, written out for a comparison with a forecast's own steps.

    python tools/ad/gfs_v17_forward_identity.py --mesh x1.40962 --init RUN --out OUT --steps N [--chunk-cols C]
                                                [--rebuilt-start] [--column CELL]

``RUN`` is a ``woof hex global`` run folder of a gfs_v17 forecast.  The window is built by the derivative door's
own ``Run`` (so on the forecast's own start) and stepped ``N`` times as the door's forward steps it; after every
step the GFS pool the window carries (``pool-stepK.npz``), the dycore's prognostic state (``state-stepK.npz``) and
the column state handed to the physics at the step's start (``atm-stepK.npz``) are written to ``OUT``.

    python tools/ad/gfs_v17_forecast_pool_compare.py --window OUT --checkpoint 1=CKPT1 2=CKPT2 ... --json FILE

then sets them, word for word, against the forecast door's checkpoints of the same run folder
(``woof hex global ... --forecast-arg=--checkpoint-hours=H1,H2,...`` with a history frame at every step), both in
strict numerics (GPUWM_NUMERICS=strict WOOF_HEX_NUMERICS=strict).  Exit 0 there means the window's forward is the
forecast's history over those steps.

The recorded start reads the diagnostics the start was loaded with, as the forecast's first step does;
``--rebuilt-start`` starts from the diagnostics rebuilt from the prognostic state instead, as every nudged forward of
a door's check does, and so measures what that rebuild costs against the forecast.  ``--column CELL`` prints that
column's lowest levels and tendencies each step.  One card; a developer tool, nothing here ships in the wheel.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


def gather(carried: dict, chunks: list) -> dict:
    """The carried pool over the mesh from {chunk: host fields}: the last axis is the column axis; a field with
    no column axis is the first chunk's."""
    fields = {}
    for name in sorted(set().union(*[set(p) for p in carried.values()])):
        parts = [carried[c].get(name) for c in range(len(chunks))]
        if any(not isinstance(p, np.ndarray) for p in parts):
            continue
        if all(p.ndim > 0 and p.shape[-1] == sl.stop - sl.start for p, sl in zip(parts, chunks)):
            fields[name] = np.concatenate(parts, axis=-1)
        else:
            fields[name] = parts[0]
    return fields


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--init", required=True, help="the woof hex global run folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--chunk-cols", type=int, default=8192)
    ap.add_argument("--rebuilt-start", action="store_true")
    ap.add_argument("--column", type=int, default=None)
    ap.add_argument("--write-steps", default=None, metavar="K1,K2,...",
                    help="write the pool and the state after these steps only (default: every step)")
    a = ap.parse_args(argv)
    for name in ("GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        if os.environ.get(name) != "strict":
            print(f"forward-identity: {name} is not strict: the window's physics is the strict forward. Nothing ran")
            return 2
    from woof.hex.ad import gfs_v17_coupled as C
    from woof.hex.ad import gfs_v17_door as G
    from woof.hex.ad import gfs_v17_window as W
    from woof.hex.ad.compiled import engine as E
    args = argparse.Namespace(suite="gfs_v17", mesh=a.mesh, grid=None, init=a.init, steps=a.steps, out=str(a.out),
                              chunk_cols=a.chunk_cols, dt=None, gfs_start=None, card=None, wait_card=0.0,
                              metric="theta", levels=None)
    r = G.Run(args, "sensitivity")
    r.build()
    import cupy as cp
    win, op = r.window, r.window.physics_op
    print(f"forward-identity: {r.mesh['mesh']} {r.cells:,} cells, {r.levels} levels, step {r.dt:g} s, scalars "
          f"{list(win.scalar_names)}, dynamics options {type(win.dycore.config).__name__}", flush=True)
    E.restore_dycore_state(win.dycore, win.x0, rebuild_saved=True)
    sv = win.dycore.atmosphere.saved
    moved = {}
    for key in E.SAVED_KEYS:
        rebuilt = cp.asnumpy(getattr(sv, key))
        loaded = np.asarray(win.x0[f"saved.{key}"]).reshape(rebuilt.shape)
        moved[key] = (int(np.count_nonzero(rebuilt != loaded)), int(rebuilt.size),
                      float(np.max(np.abs(rebuilt.astype(np.float64) - loaded.astype(np.float64)))))
    print("forward-identity: the start's diagnostics rebuilt from the prognostic state against the ones the start "
          "was loaded with (words differing of words, largest difference): "
          + "; ".join(f"{k} {v[0]:,} of {v[1]:,}, {v[2]:.3g}" for k, v in moved.items()), flush=True)
    if a.rebuilt_start:
        win.start_saved, win.start_offset = None, None
    else:
        win._pin_saved_from(win.x0)
    op.reset(keep=False)
    op.keep = False
    win.reset_carry()
    chunks = W.column_chunks(r.cells, r.chunk)
    wanted = ({int(k) for k in a.write_steps.split(",")} if a.write_steps else set(range(1, a.steps + 1)))
    a.out.mkdir(parents=True, exist_ok=True)
    # TEMPO's radii as the window hands them to a radiation step, chunk by chunk (radii-stepK.npz)
    radii: dict = {}
    record_radii = op._record_radii

    def keeping(k, atm_c, scal_c, dt):
        record_radii(k, atm_c, scal_c, dt)
        if getattr(op, "_radii_rec", None) is not None and isinstance(op.radii, dict):
            for name, value in op.radii.items():
                radii.setdefault(name, []).append(cp.asnumpy(value))
    op._record_radii = keeping
    for k in range(a.steps):
        t0 = time.monotonic()
        radii.clear()
        atm, scal, _ = win._prepare_atm_scal(win.obs_cache)
        if k + 1 in wanted:
            np.savez(a.out / f"atm-step{k + 1}.npz", **{n: cp.asnumpy(v) for n, v in atm.items()},
                     **{"scalar_" + n: cp.asnumpy(v) for n, v in scal.items()})
        tend = op.forward_step(k, atm, scal, win.dt)
        if radii and k + 1 in wanted:
            np.savez(a.out / f"radii-step{k + 1}.npz", **{n: np.concatenate(v, axis=-1) for n, v in radii.items()})
        ext = {f: cp.ascontiguousarray(tend[C.EXT_TO_TEND_KEY[f]], dtype=cp.float32)
               for f in C.ET.FIELDS if C.EXT_TO_TEND_KEY[f] in tend}
        if a.column is not None:
            j = int(a.column)
            row = lambda v: np.array2string(cp.asnumpy(v[:3, j]).astype(float), precision=6)  # noqa: E731
            print(f"   column {j} step {k + 1}: T {row(atm['temperature'])} qv {row(scal['qv'])} dtheta "
                  f"{row(ext['theta'])} dqv {row(ext['qv'])} slots {sorted(ext)}", flush=True)
        try:
            win.dynamics_and_phase2(ext, win.obs_cache, k)
        except FloatingPointError as error:
            print(f"forward-identity: STOPPED in step {k + 1}: {str(error)[:400]}", flush=True)
            return 4
        state = E.snapshot_dycore_state(win.dycore)
        fields = gather(op.carried, chunks) if k + 1 in wanted else {}
        if k + 1 in wanted:
            np.savez(a.out / f"state-step{k + 1}.npz",
                     **{key: state[key] for key in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")})
            np.savez(a.out / f"pool-step{k + 1}.npz", **fields)
        bad = int(sum(np.count_nonzero(~np.isfinite(state[key])) for key in ("rho", "rho_theta", "rho_u", "rho_w")))
        print(f"forward-identity: step {k + 1} ({(k + 1) * r.dt:g} s): {len(fields)} pool fields written, "
              f"{bad} non-finite words, {time.monotonic() - t0:.1f} s", flush=True)
        del atm, scal, tend, ext, state, fields
    print(f"forward-identity: {a.steps} steps in {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
