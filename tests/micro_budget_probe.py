"""One run of a cloud scheme on a storm column, for tests/test_micro_budget_fast.py.

usage: micro_budget_probe.py MP DT STEPS [key=value ...]   (prints one JSON line)

The production entry ``woof.core.microphysics.apply`` on four columns of 49
stretched layers (50 m at the ground, 560 m aloft) with a moist, warm-season
sounding and a storm in place: cloud, rain, ice, snow and graupel.  No motion:
what the column loses is what reached the ground.  The layer mass is the dry
air's, 1/alt, the one the dynamics carries every mixing ratio with.
"""

import json
import sys

import numpy as np


def main(mp, dt, steps, options):
    import cupy as cp
    from woof.config import RunConfig
    from woof.core import constants as c
    from woof.core import microphysics
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState

    warm_cloud = options.pop("_warm", 0)  # cloud water between 800 and 3200 m, and nothing else
    lifted_rain = options.pop("_lifted", 0)  # heavy rain on few drops in air at 56 %, as a storm's updraught holds it
    nz, n = 49, 4
    dz = 50.0 * 1.0515 ** np.arange(nz)
    zw = np.concatenate([[0.0], np.cumsum(dz)])
    z = 0.5 * (zw[1:] + zw[:-1])
    t = np.maximum(303.0 - 6.8e-3 * z, 205.0)
    p, pw = np.empty(nz), 95000.0
    for k in range(nz):
        p[k] = pw * np.exp(-0.5 * dz[k] * c.G / (287.0 * t[k]))
        pw *= np.exp(-dz[k] * c.G / (287.0 * t[k]))
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qvs = 0.622 * es / np.maximum(p - es, es)
    rh = np.where(z < 1200.0, 0.85, np.where(z < 9000.0, 1.0, 0.3))
    if lifted_rain:
        rh = np.where(z < 3200.0, 0.56, rh)
    qv = rh * qvs
    pii = (p / c.P0) ** c.RCP
    th = t / pii
    cfg = RunConfig(nx=n, ny=1, nz=nz, dx=3000.0, dy=3000.0, ztop=float(zw[-1]), dt=dt, run_seconds=0.0,
                    moist=True, mp_physics=mp, use_theta_m=0, **options)
    s = DomainState(cfg)
    f32 = np.float32

    def put(field, column):
        base = np.broadcast_to(np.asarray(column, dtype=f32).reshape((-1,) + (1,) * (field.ndim - 1)), field.shape)
        field[...] = cp.asarray(base)
    put(s.thb, th)
    put(s.phb, zw * c.G)
    s.thp.fill(0.0)
    s.php.fill(0.0)
    put(s.p, p)
    put(s.qv, qv)
    put(s.alt, c.RD * t * (1.0 + c.RVOVRD * qv) / p)
    initialize_physics(s, cfg)

    def shaft(lo, hi, amount):
        return amount * np.where((z > lo) & (z < hi), np.sin(np.pi * np.clip((z - lo) / (hi - lo), 0, 1)), 0.0)
    scale = cp.asarray(np.array([0.3, 1.0, 2.0, 3.0], dtype=f32))
    water = {"qc": shaft(1500, 7000, 1.5e-3), "qr": shaft(500, 5000, 1.5e-3), "qi": shaft(6500, 9200, 2e-4),
             "qs": shaft(5000, 9200, 1e-3), "qg": shaft(4000, 9000, 1.5e-3)}
    if warm_cloud:
        water = {"qc": np.where((z > 800) & (z < 3200), 1.0e-3, 0.0)}
    if lifted_rain:
        water = {"qr": np.where(z < 3200.0, 1.2e-3, 0.0)}      # 0.36 to 3.6 g/kg
    count = {"nr": ("qr", 1.0e6), "ni": ("qi", 1e9), "ns": ("qs", 1e7), "ng": ("qg", 1e6)}
    for name, column in water.items():
        if getattr(s, name, None) is not None:
            put(getattr(s, name), column)
            getattr(s, name)[...] *= scale
    for name, (mass, per_kg) in count.items():
        if getattr(s, name, None) is not None and getattr(s, mass, None) is not None:
            getattr(s, name)[...] = getattr(s, mass) * f32(per_kg)
    if getattr(s, "nn", None) is not None:
        s.nn.fill(1.0e8)
        if warm_cloud:
            s.nc[...] = cp.where(s.qc > 0, f32(1.0e8), f32(0.0))
    if lifted_rain:
        s.nr[...] = cp.where(s.qr > 0, f32(3.25e4), f32(0.0))
    species = [q for q in ("qv", "qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3") if getattr(s, q, None) is not None]
    mass = cp.asarray(1.0 / cp.asnumpy(s.alt).astype(np.float64)) * cp.asarray(dz)[:, None, None]

    def column():
        return sum((getattr(s, q).astype(cp.float64) * mass).sum(0) for q in species)
    before, per_call = column(), 0.0
    rh_top = cp.asarray(rh)[:, None, None]
    for step in range(steps):
        out = microphysics.apply(s, cfg, dt, refl_10cm_due=mp in (14, 16, 26, 27, 50, 51, 52, 53) and step == steps - 1)
        per_call = per_call + out.rainncv.astype(cp.float64)
        if options.get("_hold"):
            s.qv[...] = cp.maximum(s.qv, (rh_top * cp.asarray(qvs)[:, None, None]).astype(cp.float32))
    rain = cp.asnumpy(out.rainnc).astype(np.float64).reshape(n)
    gap = cp.asnumpy(column() - before).reshape(n) + rain
    row = dict(rain=rain.tolist(), gap=gap.tolist(), per_call=cp.asnumpy(per_call).reshape(n).tolist())
    if getattr(s, "nn", None) is not None:
        row["nuclei"] = float((s.nn + s.nc).max())
    if 50 <= mp <= 53:
        from woof.core import p3_device
        from woof.core.refl import consume_refl_10cm
        written = cp.asnumpy(consume_refl_10cm(s)).copy()
        gap = np.abs(cp.asnumpy(p3_device.reflectivity(s)) - written)[written > 0.0]
        row["echo_gap"] = [int(gap.size), float(np.median(gap)), float(gap.max())]
    if mp in (14, 16, 26, 27):
        from woof.core.refl import consume_refl_10cm
        echo = cp.asnumpy(consume_refl_10cm(s)).astype(np.float64)
        q = {name: cp.asnumpy(getattr(s, name)).astype(np.float64) for name in species + ["nr"]}
        frozen = sum(q[name] for name in ("qi", "qs", "qg", "qh") if name in q)
        warm = cp.asnumpy(s.thb + s.thp if s.thb.ndim == 3 else s.thb[:, None, None] + s.thp) * pii[:, None, None]
        rho = 0.622 * p[:, None, None] / (287.0 * warm * (q["qv"] + 0.622))
        cells = (warm > 274.0) & (frozen <= 0.0) & (q["qr"] > 1.0e-5) & (q["nr"] > 1.0)
        # The slope the scheme falls and evaporates with; the sixth moment of N lambda^2 D exp(-lambda D).
        lam = (4.0e3 * np.pi * q["nr"][cells] / (rho[cells] * q["qr"][cells])) ** (1.0 / 3.0)
        off = echo[cells] - 10.0 * np.log10(5040.0 * q["nr"][cells] / lam ** 6 * 1.0e18)
        row["echo_off"] = [int(off.size), float(off.min()), float(off.mean()), float(off.max())]
    if lifted_rain:
        row["cloud"] = [float(v) for v in cp.asnumpy(s.qc.max(0)).ravel()]
        row["rain_left"] = [float(v) for v in cp.asnumpy(s.qr.max(0)).ravel()]
    print("PROBE " + json.dumps(row))


if __name__ == "__main__":
    opts = dict(kv.split("=") for kv in sys.argv[4:])
    main(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), {k: int(v) for k, v in opts.items()})
