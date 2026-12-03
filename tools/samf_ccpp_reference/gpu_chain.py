#!/usr/bin/env python3
"""GFS v17 convection chain on the GPU (woof.core.samf_ccpp) against the Fortran chain (samf_ref chain) on the
same columns.  WOOF-ArWen contribution, Apache-2.0.

  gpu_chain.py --cols DIR --ref DIR [--numerics strict|fast] [--precision double|single] [--json OUT]
               [--replicate N --repeat R]   (timing: the columns repeated N times)
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import cupy as cp

ap = argparse.ArgumentParser()
ap.add_argument("--cols", required=True)
ap.add_argument("--ref", default="")
ap.add_argument("--numerics", default="strict")
ap.add_argument("--precision", default="double")
ap.add_argument("--module", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "samf_ccpp.py"))
ap.add_argument("--kernels", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--json", default="")
ap.add_argument("--replicate", type=int, default=1)
ap.add_argument("--repeat", type=int, default=0)
ap.add_argument("--save", default="")
a = ap.parse_args()
# the engine NVRTC boundary (woof.numerics) reads this before the first compile
os.environ["GPUWM_NUMERICS"] = a.numerics

spec = importlib.util.spec_from_file_location("samf_ccpp", a.module)
S = importlib.util.module_from_spec(spec)
sys.modules['samf_ccpp'] = S
spec.loader.exec_module(S)

sc = open(os.path.join(a.cols, "scalars.txt")).read().split()
im, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(x) for x in sc[:9])
delt = float(sc[9])
R = a.replicate
ncol = im * R


def rd(name, shape, dt=np.float64):
    x = np.fromfile(os.path.join(a.cols, name + ".bin"), dtype=dt).reshape(shape)
    if R > 1:
        x = np.concatenate([x] * R, axis=-1)
    return cp.asarray(np.ascontiguousarray(x))


st = dict(gt0=rd("t1", (km, im)), gu0=rd("u1", (km, im)), gv0=rd("v1", (km, im)), gq0=rd("gq0", (ntrac, km, im)),
          clw=rd("qtr", (nn, km, im)), prsl=rd("prslp", (km, im)), delp=rd("delp", (km, im)),
          phil=rd("phil", (km, im)), dot=rd("dot", (km, im)), q=rd("q", (km, im)), prevsq=rd("prevsq", (km, im)),
          qmicro=rd("qmicro", (km, im)), tkeh=rd("tkeh", (km + 1, im)), tmf=rd("tmf", (ntrac, km, im)),
          psp=rd("psp", (im,)), garea=rd("garea", (im,)), hpbl=rd("hpbl", (im,)),
          islimsk=rd("islimsk", (im,), np.int32), kcnv=rd("kcnv", (im,), np.int32),
          cnvw_phy_f3d=cp.zeros((km, ncol)), rainc=cp.zeros(ncol), cldwrk=cp.zeros(ncol),
          sigmain=rd("sigmain", (km, im)), sigmaout=rd("sigmaout", (km, im)))
settings = S.SamfSettings(progsigma=bool(progsig))
t0 = time.time()
eng = S.SamfGfsV17(km, ncol, numerics=a.numerics, precision=a.precision, settings=settings, kernel_dir=a.kernels)
tinit = time.time() - t0
keep = {k: v.copy() for k, v in st.items()}
out = eng.chain(st, delt=delt, first_time_step=bool(first), restart=bool(restart))
cp.cuda.Device().synchronize()
res = {"numerics": a.numerics, "precision": a.precision, "columns": ncol, "levels": km, "progsigma": bool(progsig),
       "first_time_step": bool(first), "init_s": round(tinit, 2)}
if a.repeat:
    ts = []
    for _ in range(a.repeat):
        st2 = {k: v.copy() for k, v in keep.items()}
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        e0.record()
        eng.chain(st2, delt=delt, first_time_step=bool(first), restart=bool(restart))
        e1.record(); e1.synchronize()
        ts.append(cp.cuda.get_elapsed_time(e0, e1))
    res["chain_ms"] = sorted(ts)
    res["chain_ms_median"] = float(np.median(ts))
if a.ref and R == 1:
    fields = {"gt0": st["gt0"], "gu0": st["gu0"], "gv0": st["gv0"], "gq0": st["gq0"], "rainc": st["rainc"],
              "cldwrk_acc": st["cldwrk"], "cnvw_phy_f3d": st["cnvw_phy_f3d"], "rn_deep": out["deep"]["rn"],
              "rn_shal": out["shallow"]["rn"], "kcnv": st["kcnv"], "sigmaout": st["sigmaout"]}
    res["fields"] = {}
    worst = 0.0
    for n, g in fields.items():
        isint = n == "kcnv"
        ref = np.fromfile(os.path.join(a.ref, n + ".bin"), dtype=np.int32 if isint else np.float64)
        got = cp.asnumpy(g).ravel()
        if isint:
            res["fields"][n] = {"differing": int((ref != got).sum())}
            continue
        ref0 = np.fromfile(os.path.join(a.cols, {"gt0": "t1", "gu0": "u1", "gv0": "v1"}.get(n, "zz") + ".bin"),
                           dtype=np.float64) if n in ("gt0", "gu0", "gv0") else None
        if n == "gq0":
            ref0 = np.fromfile(os.path.join(a.cols, "gq0.bin"), dtype=np.float64)
        d = np.abs(got - ref)
        # scale: the convective change of the field where it has a base state, else the field itself
        chg = np.abs(ref - ref0) if ref0 is not None else np.abs(ref)
        scale = float(chg.max()) if chg.size else 0.0
        rel = float(d.max() / scale) if scale > 0 else float(d.max())
        res["fields"][n] = {"differing_words": int((got != ref).sum()), "words": int(ref.size),
                            "max_abs": float(d.max()), "max_rel_to_max_change": rel, "max_change": scale}
        worst = max(worst, rel)
    res["worst_rel_to_max_change"] = worst
    k = np.fromfile(os.path.join(a.ref, "kcnv.bin"), dtype=np.int32)
    res["deep_columns"] = int((k == 1).sum())
    res["shallow_columns"] = int((k == 2).sum())
print(json.dumps(res, indent=1))
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
if a.save:
    os.makedirs(a.save, exist_ok=True)
    for n in ("gt0", "gu0", "gv0", "gq0", "rainc", "cnvw_phy_f3d"):
        cp.asnumpy(st[n]).tofile(os.path.join(a.save, n + ".bin"))
