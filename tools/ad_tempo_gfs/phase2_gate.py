# SPDX-License-Identifier: Apache-2.0
"""Gates of gfs_v17's phase-two TEMPO (woof.ad.tempo_gfs.phase2.TempoPhase2) on real columns, strict numerics.

  GPUWM_WRF_EXACT=1 phase2_gate.py COLS.npz OUT.json [--dt 360] [--inner 0]

The columns' temperature, pressure, layer depths, vertical velocity and species become the seam's float32 phase-two
arrays (theta = T / Exner, interface heights from the depths, the vertical velocity on the lower interfaces).
G1: TempoPhase2.forward (the twin's primal) against forward_runtime (the forecast's TempoRuntime.step through the
float32 theta interface, then moist_physics_finish), words differing.  G2: <TL x, w> against <x, AD w>.
G3: woof.ad.gates.taylor_test per input on J = <TL y, y(x + h d)> / <TL y, TL y> over theta and the species, the
forward branch-held (every TEMPO call's logged branches imposed, the house switch treatment).
G4: zero in gives zero out.
"""
import json
import math
import sys

import numpy as np

cols_path, out_path = sys.argv[1:3]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DT = float(arg("--dt", "360"))
INNER = float(arg("--inner", "0"))
import cupy as cp
from woof.ad import gates as G
from woof.ad.tempo_gfs.phase2 import SPECIES, TempoPhase2

D = np.load(cols_path)
ncol, nz = D["t"].shape
ph = TempoPhase2(nz, DT, inner_seconds=INNER)
p32 = cp.asarray(np.ascontiguousarray(D["p"].T), dtype=cp.float32)
pii = ph._exner(p32)
th32 = (cp.asarray(np.ascontiguousarray(D["t"].T), dtype=cp.float32) / pii).astype(cp.float32)
dz = np.ascontiguousarray(D["dz"].T).astype(np.float64)
z32 = cp.asarray(np.concatenate([np.zeros((1, ncol)), np.cumsum(dz, axis=0)], axis=0), dtype=cp.float32)
w = np.ascontiguousarray(D["w"].T)
w32 = cp.asarray(np.concatenate([w, w[-1:]], axis=0), dtype=cp.float32)
q32 = {k: cp.asarray(np.ascontiguousarray(D[k].T), dtype=cp.float32) for k in SPECIES}
R = {"columns": int(ncol), "levels": int(nz), "dt": DT, "calls": ph.n_sub, "call_seconds": ph.sub_dt}

rec = ph.forward(th32, p32, z32, w32, q32)
ref = ph.forward_runtime(th32, p32, z32, w32, q32)
diff = int((rec["theta"].view(cp.int32) != ref["theta"].view(cp.int32)).sum())
words = int(rec["theta"].size)
for k in SPECIES:
    diff += int((rec["species"][k].view(cp.int32) != ref["species"][k].view(cp.int32)).sum())
    words += int(rec["species"][k].size)
R["G1"] = {"words": words, "words_differing": diff, "holds": diff == 0}
print("G1", R["G1"], flush=True)

rng = np.random.default_rng(5)


def dirs():
    return {"theta": cp.asarray(rng.standard_normal((nz, ncol))),
            "pressure": cp.asarray(rng.standard_normal((nz, ncol))) * p32.astype(cp.float64) * 1e-3,
            "z": cp.zeros((nz + 1, ncol)), "w": cp.asarray(rng.standard_normal((nz + 1, ncol))) * 0.1,
            "species": {k: cp.asarray(rng.standard_normal((nz, ncol))) * cp.abs(q32[k].astype(cp.float64))
                        for k in SPECIES}}


x = dirs()
x["z"][1:] = cp.cumsum(cp.asarray(rng.standard_normal((nz, ncol))) * 1e-3 * cp.asarray(dz), axis=0)
ty = ph.tl(rec, x["theta"], x["pressure"], x["z"], x["w"], x["species"])
wb = {"theta": cp.asarray(rng.standard_normal((nz, ncol))),
      "species": {k: cp.asarray(rng.standard_normal((nz, ncol))) / (cp.sqrt(cp.mean(q32[k].astype(cp.float64) ** 2))
                                                                  + 1e-30) for k in SPECIES},
      "surface": {k: cp.asarray(rng.standard_normal(ncol)) for k in
                  ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                   "graupel_liquid_equiv_precip", "frozen_fraction")}}
ab = ph.ad(rec, wb["theta"], wb["species"], wb["surface"])
lhs = math.fsum((ty["theta"] * wb["theta"]).ravel().tolist())
lhs += sum(math.fsum((ty["species"][k] * wb["species"][k]).ravel().tolist()) for k in SPECIES)
lhs += sum(math.fsum((ty["surface"][k] * wb["surface"][k]).ravel().tolist()) for k in wb["surface"])
rhs = math.fsum((x["theta"] * ab["theta"]).ravel().tolist()) + math.fsum((x["pressure"] * ab["pressure"]).ravel().tolist())
rhs += math.fsum((x["z"] * ab["z_interface"]).ravel().tolist()) + math.fsum((x["w"] * ab["w_interface"]).ravel().tolist())
rhs += sum(math.fsum((x["species"][k] * ab["species"][k]).ravel().tolist()) for k in SPECIES)
R["G2"] = G.dot_test(lhs, rhs, "float64")
print("G2", R["G2"], flush=True)

z0 = ph.tl(rec, cp.zeros((nz, ncol)), cp.zeros((nz, ncol)), cp.zeros((nz + 1, ncol)), cp.zeros((nz + 1, ncol)),
           {k: cp.zeros((nz, ncol)) for k in SPECIES})
a0 = ph.ad(rec, cp.zeros((nz, ncol)), {k: cp.zeros((nz, ncol)) for k in SPECIES})
nz_words = int(cp.count_nonzero(z0["theta"])) + sum(int(cp.count_nonzero(v)) for v in z0["species"].values())
nz_words += sum(int(cp.count_nonzero(v)) for v in a0["species"].values()) + int(cp.count_nonzero(a0["theta"]))
R["G4"] = {"nonzero_words": nz_words, "holds": nz_words == 0}
print("G4", R["G4"], flush=True)

# G3: theta and species out, per input (held trajectory: the forward's float32 rounding is part of it)
SIZES = list(G.DEFAULT_SIZES)


def outvec(r):
    return cp.concatenate([r["theta"].astype(cp.float64).ravel()] +
                          [r["species"][k].astype(cp.float64).ravel() for k in SPECIES])


recl = ph.forward(th32, p32, z32, w32, q32, log_branches=True)      # the trajectory's branch logs
th64, p64, z64, w64 = (a.astype(cp.float64) for a in (th32, p32, z32, w32))
q64 = {k: q32[k].astype(cp.float64) for k in SPECIES}


def forward64(th, p, z, w, q):
    """The hand-over of TempoPhase2.forward in binary64 with every TEMPO call branch-held on the trajectory: the
    float32 seam rounds a theta change below about 3e-5 K away, so a difference through it cannot read the
    hand-over's derivative; this replica keeps its formulas (Exner, temperature = theta x Exner, depths from the
    interfaces, theta = temperature / Exner between calls, the moist finish) with no rounding to float32."""
    pii = (p / ph.p0) ** ph.rcp
    dzz = z[1:] - z[:-1]
    ww = w[:-1]
    t_ = th
    qq = dict(q)
    for i in range(ph.n_sub):
        f = {"t": t_ * pii, "p": p, "w": ww, "dz": dzz, **qq}
        y = ph._run(f, held=recl["logs"][i])
        t_ = y["t"] / pii
        qq = {k: y[k] for k in SPECIES}
    lim = float(np.float32(np.float32(ph.mp_tend_lim) * np.float32(ph.dt)))
    return {"theta": th + cp.clip(t_ - th, -lim, lim), "species": qq}


pairs = []
for name in ("theta", "pressure", "z", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"):
    d = dirs()
    d["z"][1:] = cp.cumsum(cp.asarray(rng.standard_normal((nz, ncol))) * 1e-3 * cp.asarray(dz), axis=0)
    for key in ("theta", "pressure", "z"):
        if key != name:
            d[key] = cp.zeros_like(d[key])
    d["w"] = cp.zeros_like(d["w"])
    for k in SPECIES:
        if k != name:
            d["species"][k] = cp.zeros_like(d["species"][k])
    t = ph.tl(rec, d["theta"], d["pressure"], d["z"], d["w"], d["species"])
    tv = cp.concatenate([t["theta"].ravel()] + [t["species"][k].ravel() for k in SPECIES])
    tt = float(cp.sum(tv * tv))
    if tt == 0.0:
        pairs.append({"input": name, "g3": "zero tangent"}); continue
    r0 = forward64(th64, p64, z64, w64, q64)
    j0 = float(cp.sum(tv * outvec(r0))) / tt
    jp, jm = [], []
    finite = True
    for h in SIZES:
        vals = []
        for s in (1, -1):
            r = forward64(th64 + s * h * d["theta"], p64 + s * h * d["pressure"], z64 + s * h * d["z"], w64,
                          {k: q64[k] + s * h * d["species"][k] for k in SPECIES})
            vals.append(float(cp.sum(tv * outvec(r))) / tt)
        jp.append(vals[0]); jm.append(vals[1])
    res = G.taylor_test(j0, jp, jm, SIZES, 1.0,
                        floor=8 * np.finfo(np.float64).eps * math.sqrt(float(cp.sum((tv * outvec(r0)) ** 2))) / tt)
    errs = [abs(v - 1.0) if math.isfinite(v) else math.inf for v in res.ratios]
    ib = int(np.argmin(errs))
    pairs.append({"input": name, "g3": res.outcome, "reason": res.reason, "window": res.window, "best_err": errs[ib],
                  "best_h": SIZES[ib], "ratios": res.ratios})
    print(f"{name}: {res.outcome} best |r-1| {errs[ib]:.2e} at {SIZES[ib]:g} window {res.window}", flush=True)
R["G3"] = pairs
json.dump(R, open(out_path, "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
print("wrote", out_path)
