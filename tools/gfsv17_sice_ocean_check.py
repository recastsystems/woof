"""Grade the GPU sfc_sice / sfc_ocean against the pinned Fortran on real columns.

usage: python tools/gfsv17_sice_ocean_check.py IN.bin REF_PREFIX THSFC_LOC [--steps 240 REF9.bin] [--json OUT]

IN.bin and the reference outputs are X(n, 55) binary64 (int64 n, int64 55, then field-major data)
from the Fortran driver ref_sio (field order: woof.core.gfs_sice_ocean column test, COLUMN_FIELDS).
Strict (float64) must match to rounding; fast (float32) is reported against the Fortran binary64.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

COLUMN_FIELDS = ["ps", "u1", "v1", "t1", "q1", "prsl1", "prslki", "prsik1", "prslk1", "wind",
                 "tsfc_wat", "cm_wat", "ch_wat", "fm_wat", "fm10_wat", "cm_ice", "ch_ice", "semis_ice",
                 "dlwflx_ice", "sfcnsw", "sfcdsw", "srflag", "hice", "fice", "tice", "weasd_ice",
                 "tprcp_ice", "tiice1", "tiice2", "ep1d_ice", "snowd_ice", "qss_ice", "qss_wat", "snowmt",
                 "gflx_ice", "cmm_ice", "chh_ice", "evap_ice", "evap_wat", "hflx_ice", "hflx_wat", "wet",
                 "islmsk_cice", "flag_iter", "use_lake_model", "qsurf_wat", "cmm_wat", "chh_wat",
                 "gflx_wat", "ep1d_wat", "usfco", "vsfco", "column_class", "lat", "lon"]
OCEAN_OUT = ["qsurf_wat", "cmm_wat", "chh_wat", "gflx_wat", "evap_wat", "hflx_wat", "ep1d_wat"]
SICE_OUT = ["hice", "tice", "weasd_ice", "tsfc_wat", "tprcp_ice", "tiice1", "tiice2", "ep1d_ice",
            "snowd_ice", "qss_ice", "qss_wat", "snowmt", "gflx_ice", "cmm_ice", "chh_ice", "evap_ice",
            "evap_wat", "hflx_ice", "hflx_wat"]


def read(path):
    with open(path, "rb") as f:
        n, nf = np.fromfile(f, dtype="<i8", count=2)
        X = np.fromfile(f, dtype="<f8", count=int(n) * int(nf)).reshape(int(nf), int(n))
    assert nf == 55
    return {k: X[i].copy() for i, k in enumerate(COLUMN_FIELDS)}


def ulp_diff(a, b):
    ai = a.view(np.int64); bi = b.view(np.int64)
    ai = np.where(ai < 0, np.int64(-0x8000000000000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(-0x8000000000000000) - bi, bi)
    return np.abs(ai - bi)


def run_gpu(X0, dtype, thsfc_loc, steps, delt=360.0, stage_cb=None):
    import cupy as cp
    from woof.core import gfs_sice_ocean as G
    d = {k: cp.asarray(v.astype(dtype)) for k, v in X0.items()}
    reset = COLUMN_FIELDS[:22] + ["tprcp_ice", "ep1d_ice", "tsfc_wat"]
    for s in range(steps):
        if s > 0:
            for k in reset:
                d[k][...] = cp.asarray(X0[k].astype(dtype))
        G.sfc_ocean({"ps": d["ps"], "u1": d["u1"], "v1": d["v1"], "t1": d["t1"], "q1": d["q1"],
                     "tskin": d["tsfc_wat"], "cm": d["cm_wat"], "ch": d["ch_wat"], "fm": d["fm_wat"],
                     "fm10": d["fm10_wat"], "usfco": d["usfco"], "vsfco": d["vsfco"], "prsl1": d["prsl1"],
                     "prslki": d["prslki"], "wind": d["wind"], "wet": d["wet"] != 0,
                     "use_lake_model": cp.rint(d["use_lake_model"]).astype(cp.int32),
                     "flag_iter": d["flag_iter"] != 0, "qsurf": d["qsurf_wat"], "cmm": d["cmm_wat"],
                     "chh": d["chh_wat"], "gflux": d["gflx_wat"], "evap": d["evap_wat"],
                     "hflx": d["hflx_wat"], "ep": d["ep1d_wat"]}, lseaspray=True)
        if stage_cb and steps == 1:
            stage_cb(1, {k: cp.asnumpy(v).astype(np.float64) for k, v in d.items()})
        G.sfc_sice({"ps": d["ps"], "t1": d["t1"], "q1": d["q1"], "sfcemis": d["semis_ice"],
                    "dlwflx": d["dlwflx_ice"], "sfcnsw": d["sfcnsw"], "sfcdsw": d["sfcdsw"],
                    "srflag": d["srflag"], "cm": d["cm_ice"], "ch": d["ch_ice"], "prsl1": d["prsl1"],
                    "prslki": d["prslki"], "prsik1": d["prsik1"], "prslk1": d["prslk1"], "wind": d["wind"],
                    "flag_iter": d["flag_iter"] != 0,
                    "use_lake_model": cp.rint(d["use_lake_model"]).astype(cp.int32),
                    "islmsk": cp.rint(d["islmsk_cice"]).astype(cp.int32),
                    "hice": d["hice"], "fice": d["fice"], "tice": d["tice"], "weasd": d["weasd_ice"],
                    "tsfc_wat": d["tsfc_wat"], "tprcp": d["tprcp_ice"], "tiice1": d["tiice1"],
                    "tiice2": d["tiice2"], "ep": d["ep1d_ice"], "snwdph": d["snowd_ice"],
                    "qss_i": d["qss_ice"], "qss_w": d["qss_wat"], "snowmt": d["snowmt"],
                    "gflux": d["gflx_ice"], "cmm": d["cmm_ice"], "chh": d["chh_ice"],
                    "evapi": d["evap_ice"], "evapw": d["evap_wat"], "hflxi": d["hflx_ice"],
                    "hflxw": d["hflx_wat"]}, delt=delt, thsfc_loc=thsfc_loc)
        if stage_cb and steps == 1:
            stage_cb(2, {k: cp.asnumpy(v).astype(np.float64) for k, v in d.items()})
    cp.cuda.Device().synchronize()
    return {k: cp.asnumpy(v).astype(np.float64) for k, v in d.items()}


def grade(ref, got, fields, cls, strict):
    rows = {}
    for k in fields:
        a, b = ref[k], got[k]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        absd = np.abs(a - b)
        scale = np.maximum(np.abs(a), 1e-300)
        rel = np.where(a != 0, absd / scale, absd)
        r = {"n_differ": int((~same).sum()), "max_abs": float(absd.max()), "max_rel": float(rel.max())}
        if strict:
            u = ulp_diff(a, b)
            r["max_ulp"] = int(u.max())
            r["ulp_hist"] = {str(v): int((u == v).sum()) for v in (0, 1, 2, 3)}
            r["ulp_gt3"] = int((u > 3).sum())
        if r["n_differ"]:
            w = int(np.argmax(rel))
            r["worst"] = {"col": w, "class": int(cls[w]), "ref": float(a[w]), "gpu": float(b[w])}
        rows[k] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("ref_prefix"); ap.add_argument("thsfc_loc", type=int)
    ap.add_argument("--steps", type=int, default=1); ap.add_argument("--ref9")
    ap.add_argument("--json")
    a = ap.parse_args()
    X0 = read(a.inp)
    cls = X0["column_class"]
    report = {"n_columns": int(cls.size),
              "classes": {str(c): int((cls == c).sum()) for c in sorted(set(cls.astype(int)))},
              "thsfc_loc": a.thsfc_loc}
    every = COLUMN_FIELDS
    if a.steps == 1:
        ref1, ref2 = read(a.ref_prefix + ".1.bin"), read(a.ref_prefix + ".2.bin")
        stages = {}
        got = run_gpu(X0, np.float64, bool(a.thsfc_loc), 1, stage_cb=lambda k, d: stages.__setitem__(k, d))
        report["strict_after_sfc_ocean"] = grade(ref1, stages[1], every, cls, True)
        report["strict_after_sfc_sice"] = grade(ref2, stages[2], every, cls, True)
        stages = {}
        run_gpu(X0, np.float32, bool(a.thsfc_loc), 1, stage_cb=lambda k, d: stages.__setitem__(k, d))
        report["fast_after_sfc_ocean"] = grade(ref1, stages[1], OCEAN_OUT, cls, False)
        report["fast_after_sfc_sice"] = grade(ref2, stages[2], SICE_OUT, cls, False)
        # ice-thickness tendency and ice-surface-temperature change over the step (diagnostic view)
        icy = X0["islmsk_cice"] == 2
        report["ref_dhice_dt_range_m_per_day"] = [float(v) for v in
            (np.array([((ref2["hice"] - np.clip(X0["hice"], 0.1, 8.0)) / 360.0 * 86400.0)[icy].min(),
                       ((ref2["hice"] - np.clip(X0["hice"], 0.1, 8.0)) / 360.0 * 86400.0)[icy].max()]))]
    else:
        ref9 = read(a.ref9)
        got = run_gpu(X0, np.float64, bool(a.thsfc_loc), a.steps)
        report[f"strict_after_{a.steps}_steps"] = grade(ref9, got, every, cls, True)
        got32 = run_gpu(X0, np.float32, bool(a.thsfc_loc), a.steps)
        report[f"fast_after_{a.steps}_steps"] = grade(ref9, got32, SICE_OUT + OCEAN_OUT, cls, False)
        icy = X0["islmsk_cice"] == 2
        dh = (ref9["hice"] - np.clip(X0["hice"], 0.1, 8.0))[icy]
        report["ref_hice_change_24h_m"] = {"min": float(dh.min()), "max": float(dh.max()),
                                           "n_vanished": int((ref9["hice"][icy] == 0).sum()),
                                           "n_snow_melting": int((ref9["snowmt"][icy] > 0).sum())}
    js = json.dumps(report, indent=1)
    if a.json:
        open(a.json, "w").write(js)
    # one line per graded set: worst ULP / rel
    for key, rows in report.items():
        if isinstance(rows, dict) and rows and isinstance(next(iter(rows.values())), dict):
            nd = sum(r["n_differ"] for r in rows.values())
            mu = max((r.get("max_ulp", 0) for r in rows.values()), default=0)
            mr = max(r["max_rel"] for r in rows.values())
            worst = max(rows, key=lambda k: rows[k]["max_rel"])
            print(f"{key}: values differing {nd}, max ulp {mu}, max rel {mr:.3e} (field {worst})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
