"""24 h of GFS sea ice (our GPU sfc_sice, 240 x 360 s) over every ice cell of the 60 km mesh, driven hourly
by the 60 km run's lowest level, radiation and precipitation (linear in time between hourly frames).
Strict (binary64) and fast (binary32).  usage: offline_run.py forcing.npz out.npz"""
import sys
import numpy as np
import cupy as cp
from woof.core import gfs_sice_ocean as G

f = dict(np.load(sys.argv[1]))
n = f["idx"].size
rocp = G.CON_RD / G.CON_CP
DT = 360.0


def run(dtype):
    a = {k: cp.asarray(f["init_" + k].astype(dtype)) for k in ("hice", "fice", "tice", "tiice1", "tiice2")}
    a["weasd"] = cp.asarray(f["init_weasd"].astype(dtype))
    for k in ("tsfc_wat", "tprcp", "ep", "snwdph", "qss_i", "qss_w", "snowmt", "gflux", "cmm", "chh",
              "evapi", "evapw", "hflxi", "hflxw"):
        a[k] = cp.zeros(n, dtype)
    a["flag_iter"] = cp.ones(n, bool); a["use_lake_model"] = cp.zeros(n, cp.int32)
    a["islmsk"] = cp.full(n, 2, cp.int32)
    z1 = f["z1"]; k = 0.4; z0 = 1.0e-3
    lm = np.log(z1 / z0); lh = np.log(z1 / (0.1 * z0))
    cm = (k / lm) ** 2; ch = k * k / (lm * lh)
    hourly = {"tice": [], "hice": [], "weasd": [], "gflux": [], "hflxi": [], "snowmt": []}
    melt = np.zeros(n)
    for s in range(240):
        t = (s + 1) * DT / 3600.0
        h = min(int(np.floor(t - 1e-9)), 23); w = t - h
        F = lambda key: (1 - w) * f[key][h] + w * f[key][h + 1]
        p1, ps = F("p1"), F("ps")
        t1 = F("theta") * (p1 / 1.0e5) ** rocp
        qv = F("qv"); q1 = qv / (1.0 + qv)
        u1, v1 = F("u1"), F("v1")
        prec = f["prec"][h + 1] * 1.0e-3 / 10.0
        snow = f["snow"][h + 1] * 1.0e-3 / 10.0
        fice = f["init_fice"]
        we = cp.asnumpy(a["weasd"]).astype(float)
        alb = np.where(we > 0.0, 0.75, 0.6)
        sw = np.maximum(F("swd"), 0.0)
        prsik1 = (ps / 1.0e5) ** rocp; prslk1 = (p1 / 1.0e5) ** rocp
        inp = {"ps": ps, "t1": t1, "q1": q1, "sfcemis": np.full(n, 0.97), "dlwflx": 0.97 * F("glw"),
               "sfcnsw": sw * (1.0 - (fice * alb + (1.0 - fice) * 0.06)), "sfcdsw": sw,
               "srflag": np.where(prec > 0, np.clip(snow / np.maximum(prec, 1e-30), 0, 1), 0.0),
               "cm": cm, "ch": ch, "prsl1": p1, "prslki": prsik1 / prslk1, "prsik1": prsik1, "prslk1": prslk1,
               "wind": np.maximum(np.sqrt(u1 * u1 + v1 * v1), 1.0)}
        for key, v in inp.items():
            a[key] = cp.asarray(np.ascontiguousarray(v).astype(dtype))
        a["tprcp"][...] = cp.asarray(prec.astype(dtype)); a["ep"][...] = 0
        G.sfc_sice(a, delt=DT, thsfc_loc=True)
        melt += cp.asnumpy(a["snowmt"]).astype(float)
        if (s + 1) % 10 == 0:
            for key in hourly:
                hourly[key].append(cp.asnumpy(a[key]).astype(float))
    cp.cuda.Device().synchronize()
    return {k: np.array(v) for k, v in hourly.items()}, melt


r64, m64 = run(np.float64)
r32, m32 = run(np.float32)
out = {f"f64_{k}": v for k, v in r64.items()}
out.update({f"f32_{k}": v for k, v in r32.items()})
out["f64_melt_total"] = m64; out["f32_melt_total"] = m32
np.savez_compressed(sys.argv[2], **out)
print("cells", n, "hour-24 tice range", r64["tice"][-1].min(), r64["tice"][-1].max(),
      "hice change range", (r64["hice"][-1] - np.clip(f["init_hice"], 0.1, 8)).min(),
      (r64["hice"][-1] - np.clip(f["init_hice"], 0.1, 8)).max())
print("fast vs strict at 24 h: max |dtice|", np.abs(r32["tice"][-1] - r64["tice"][-1]).max(),
      "max |dhice|", np.abs(r32["hice"][-1] - r64["hice"][-1]).max())
