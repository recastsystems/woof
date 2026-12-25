"""What MYNN 4.8.0 makes of a plume's cloud, and of the aerosol over the sea: WRF's words beside a plain run's.

    python tools/mynn_wrf480_port/plume_and_sea_check.py

``plume``: condensation_edmf (updraft) and condensation_ddmf (downdraft) of the text a run compiles, on the processor: the
cloud water they keep of 300 K liquid potential temperature and a given total water.  Beside it the answer of the balance they
solve, q = q_total - q_sat(exner * theta), with theta = thl + Lv/(cp exner) q.
``sea``: one whole call on a sea and a land column that are alike, aerosol mixed, 3e9 per kg in the lowest 1.5 km: what is left
in the lowest layer.  Prints one JSON object."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "thompson_real_column_parity")]
os.environ.update(GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0")
import numpy as np  # noqa: E402
import host_backend  # noqa: E402
host_backend.install()
from woof.core import mynn480_gpu as M  # noqa: E402
from woof.fp32 import cold_fits  # noqa: E402

F, NZ, N = np.float32, 49, 2
PROBE = r'''
extern "C" __global__ void plume_probe(int n, const float*qt, const float*thl, const float*p, const float*z, float*thv, float*qc,
 float*qi, float*tv2, float*sat) {
 int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n) return;
 static unsigned char work[1 << 16]; int off = 0;
 float a = qt[c], b = thl[c], d = p[c], e = z[c], v = 0.f, q = 0.f;
 condensation_edmf__(work, 1, &a, &b, &d, &e, &v, &q); thv[c] = v; qc[c] = q;
 float qd = 1.e-6f, qx = 0.f, vd = 0.f;
 condensation_ddmf__(work, 1, &a, &b, &d, &e, &vd, &qd, &qx, &off); tv2[c] = vd; qi[c] = qd;
 float t = sat[c]; sat[c] = (float)qsat_blend__(work, 1, &t, &d);
}
'''


def on_processor(text):
    """The card's words said for a processor: the rounded operations, one comparison, and no launch bounds."""
    for name, sign in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        text = text.replace(f'asm("{name}.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));', f"r = a {sign} b;")
    text = re.sub(r'asm\("\{ \.reg \.pred q; setp\.gt\.f32 [^;]*;[^;]*; \}"\s*: "=r"\(p\) : "f"\(a\), "f"\(b\)\);', "p = a > b;", text)
    return re.sub(r"__launch_bounds__\([^)\n]*\)", "", text)


def balance(module, qt, thl, p):
    """The scheme's own saturation curve, bisected for the cloud water the balance leaves."""
    exner, lo, hi = (p / 1.0e5) ** 0.2857143, 0.0, qt
    for _ in range(50):
        q = 0.5 * (lo + hi)
        qs = probe(module, qt, thl, p, exner * thl + 2488.8003 * q)["sat"]
        lo, hi = (q, hi) if qt - qs > q else (lo, q)
    return q


def probe(module, qt, thl, p, t):
    a = lambda v: np.full(1, v, F)
    out = {n: a(0.0) for n in ("thv", "qc", "qd", "tv2")}
    out["sat"] = a(t)
    module.get_function("plume_probe")((1,), (1,), (np.int32(1), a(qt), a(thl), a(p), a(2000.0), out["thv"], out["qc"],
                                                    out["qd"], out["tv2"], out["sat"]))
    return {n: float(v[0]) for n, v in out.items()}


def pack_here(meta, slabs, arena, values, aliases, scalars, n):
    """mynn471_gpu.pack_inputs for arrays of this computer: every argument into its slab, level first."""
    for name, f in meta["arguments"].items():
        if f["type"] == "character":
            continue
        value = values.get(name, values.get(aliases.get(name, name), scalars.get(name, 0)))
        rows = slabs[f["slab"]][f["offset"]:f["offset"] + f["count"]]
        rows[...] = np.asarray(value).reshape(n, -1).T if isinstance(value, np.ndarray) else value


def sea(module):
    """The lowest layer's aerosol after one call, over sea and over land (1e9 per kg)."""
    dz = np.minimum(40.0 * 1.085 ** np.arange(NZ), 600.0)
    z = np.cumsum(dz) - 0.5 * dz
    th = 290.0 + np.where(z < 1000.0, 0.0, 2.0 + 0.005 * (z - 1000.0))
    p = 1.0e5 * np.exp(-z / 8200.0)
    ex = (p / 1.0e5) ** 0.2857143
    col = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, F), (N, NZ)))
    qv = np.where(z < 1000.0, 0.007, 0.002)
    val = {"dz": dz, "u": 8.0 + 0.002 * z, "v": 0 * z, "w": 0 * z, "th": th, "p": p, "exner": ex, "rho": p / (287.0 * th * ex),
           "tk": th * ex, "sqv": qv, "qnwfa": np.where(z < 1500.0, 3.0e9, 1.0e8), "qnifa": 1.0e6 + 0 * z}
    val = {k: col(v) for k, v in val.items()}
    for name in ("sqc", "sqi", "sqs", "qnc", "qni", "qnbca", "ozone", "qke", "qke_adv", "el", "sh", "sm", "tsq", "qsq", "cov", "qc_bl",
                 "qi_bl", "cldfra_bl", "exch_h", "exch_m", "rstoch"):
        val[name] = np.zeros((N, NZ), F)
    one = lambda v: np.full(N, v, F)
    val.update(xland=np.asarray([2.0, 1.0], F), ts=one(291.0), ps=one(1.0e5), ust=one(0.3), hfx=one(20.0), qfx=one(5.0e-5), wspd=one(8.0),
               pblh=one(1000.0), rmol=one(-0.01), ch=one(0.01), dx=one(3000.0), znt=one(1.0e-4), uoce=one(0.0), voce=one(0.0),
               kpbl=np.ones(N, np.int32))
    M.image, M.pack_inputs = lambda nz, device, exact: (module, None), pack_here
    out = M.driver(val, initflag=1, delt=20.0, flag_qnwfa=True, flag_qnifa=True, bl_mynn_mixaerosols=1)
    left = val["qnwfa"][:, 0] + 20.0 * np.asarray(out["rqnwfablten"]).reshape(N, NZ)[:, 0]
    return {"sea": round(float(left[0]) / 1.0e9, 4), "land": round(float(left[1]) / 1.0e9, 4)}


def main():
    text, out = cold_fits(M.source(NZ)), {}
    for name, words in (("wrf", text), ("plain", M.repaired(text))):
        module = host_backend.HostModule("mynn480-" + name, on_processor(words) + PROBE)
        out[name] = {"plume": {}, "sea": sea(module)}
        for p, qt in ((85000.0, 0.016), (70000.0, 0.014), (50000.0, 0.010)):
            got, right = probe(module, qt, 300.0, p, 280.0), balance(module, qt, 300.0, p)
            out[name]["plume"][f"{p / 100:.0f} hPa"] = {
                "right": round(1e3 * right, 3), "up": round(1e3 * got["qc"], 3), "down": round(1e3 * got["qd"], 3),
                "thv": round(got["thv"], 3)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
