"""Grade the GPU NSST pass against the Fortran reference record.

Two arms on every call the reference made (each model step, both passes of the
surface loop):

* ``per_call``: the GPU starts each call from the Fortran's own state before
  that call, with the same inputs; its state after is compared word for word.
* ``free_run``: the GPU carries its own NSST state from the cold start through
  the whole run, taking from the record only what the atmosphere and the
  surface layer hand NSST (forcing, exchange coefficients, loop flags); the
  water skin temperature that starts each step is its own.

Usage: python -m tools.gfs_nsst_oracle.check REF.bin --precision f64|f32 --out RECEIPT.json
(run in a process whose GPUWM_NUMERICS is the mode to grade).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.gfs_nsst_oracle import refio

COMPARED = ("tsurf_wat", "tseal", "tsfc_wat", "xt", "xs", "xu", "xv", "xz", "zm", "xtts", "xzts",
            "dt_cool", "z_c", "c_0", "c_d", "w_0", "w_d", "d_conv", "ifd", "qrain", "qsurf", "cmm",
            "chh", "evap", "hflx", "dtzm")


def _ulp(a, b):
    ia = a.view(np.int64).astype(np.int64)
    ib = b.view(np.int64).astype(np.int64)
    ia = np.where(ia < 0, np.int64(-0x8000000000000000) - ia, ia)
    ib = np.where(ib < 0, np.int64(-0x8000000000000000) - ib, ib)
    return np.abs(ia - ib)


class Grade:
    def __init__(self):
        self.rows = {k: {"max_abs": 0.0, "max_rel": 0.0, "max_ulp": 0, "words_differ": 0, "words": 0,
                         "nonfinite": 0} for k in COMPARED}

    def add(self, ref, c, gpu, mask):
        for k in COMPARED:
            a = np.ascontiguousarray(np.asarray(ref[k])[c])[mask]
            b = np.asarray(gpu[k])[mask]
            r = self.rows[k]
            r["words"] += int(a.size)
            r["nonfinite"] += int((~np.isfinite(b)).sum())
            d = np.abs(a - b)
            if d.size:
                r["max_abs"] = max(r["max_abs"], float(np.nanmax(d)))
                scale = np.maximum(np.abs(a), 1e-300)
                r["max_rel"] = max(r["max_rel"], float(np.nanmax(d / scale)))
                r["max_ulp"] = max(r["max_ulp"], int(_ulp(a, b).max()))
                r["words_differ"] += int((a.view(np.int64) != b.view(np.int64)).sum())


def _inputs(rec, c, cp):
    i = rec["inputs"]
    out = {k: cp.asarray(np.ascontiguousarray(i[k][c])) for k in refio.INPUTS
           if k not in ("flag_iter", "flag_guess", "wet")}
    return out


def _flags(rec, c, nsst, cp):
    i = rec["inputs"]
    return nsst.flags(cp.asarray(i["wet"][c] > .5), cp.asarray(i["flag_iter"][c] > .5),
                      cp.asarray(i["flag_guess"][c] > .5))


def run(ref_path: Path, precision: str) -> dict:
    import cupy as cp
    from woof.ocean import nsst
    from woof import numerics
    rec = refio.read(ref_path)
    n = rec["ncol"]
    table = nsst.fpvs_table()
    wet = rec["inputs"]["wet"][0] > .5
    all_cols = np.ones(n, dtype=bool)
    per_call, free = Grade(), Grade()
    state = None
    ncall = rec["kdt"].size
    for c in range(ncall):
        kdt, it, solhr = int(rec["kdt"][c]), int(rec["iter"][c]), float(rec["solhr"][c])
        inputs = _inputs(rec, c, cp)
        fl = _flags(rec, c, nsst, cp)
        # per-call arm
        st = {k: cp.asarray(np.ascontiguousarray(rec["before"][k][c])) for k in refio.STATE}
        st["dtzm"] = cp.zeros(n, dtype=cp.float64)
        nsst.run_pass(inputs, st, fl, timestep=rec["dt"], kdt=kdt, solhr=solhr, precision=precision,
                      table=table)
        per_call.add(rec["after"], c, {k: v.get() for k, v in st.items()}, all_cols)
        # free-running arm
        if state is None:
            state = {k: cp.asarray(np.ascontiguousarray(rec["before"][k][0])) for k in refio.STATE}
            state["dtzm"] = cp.zeros(n, dtype=cp.float64)
            tsfco = state["tsfc_wat"].copy()
        if it == 1:
            if c > 0:
                tsfco = cp.where(cp.asarray(wet), state["tsfc_wat"], tsfco)
            state["tsfc_wat"][...] = tsfco
            state["tsurf_wat"][...] = tsfco
            state["tseal"][...] = tsfco
            for k in ("qsurf", "gflux", "cmm", "chh", "evap", "hflx", "ep"):
                state[k][...] = 0
        inputs["tsfco"] = tsfco
        nsst.run_pass(inputs, state, fl, timestep=rec["dt"], kdt=kdt, solhr=solhr, precision=precision,
                      table=table)
        free.add(rec["after"], c, {k: v.get() for k, v in state.items()}, all_cols)
    return {"precision": precision, "numerics": numerics.mode(), "columns": n, "wet_columns": int(wet.sum()),
            "calls": int(ncall), "steps": int(rec["kdt"].max()), "timestep": rec["dt"],
            "per_call": per_call.rows, "free_run": free.rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref", type=Path)
    p.add_argument("--precision", default="f64")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = run(a.ref, a.precision)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    worst = {arm: max(r["max_ulp"] for r in result[arm].values()) for arm in ("per_call", "free_run")}
    differ = {arm: sum(r["words_differ"] for r in result[arm].values()) for arm in ("per_call", "free_run")}
    print(json.dumps({"precision": result["precision"], "numerics": result["numerics"],
                      "max_ulp": worst, "words_differ": differ}))


if __name__ == "__main__":
    main()
