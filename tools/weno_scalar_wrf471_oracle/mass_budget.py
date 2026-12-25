"""mass_budget.py OUT.json : what the plain run's transport does to mass and to the zero of water.  A supercell's wind and warm bubble in a
doubly periodic box, 168 x 168 x 60 at 1 km, no microphysics, momentum option 3, orders 5, 1 h of 6 s steps by dycore.step.
qv: the sounding. qc: a block of 1 g/kg with sharp edges. qr: a fifth of the cells between 1e-14 and 1e-3, nothing between."""
import json, sys, time
import numpy as np
import cupy as cp
from woof.config import RunConfig, validate_run_config
from woof.core.dycore import step
from woof.core.grid import make_base_state, make_vertical_coord
from woof.verify.cases import wk82
out = {}
for option in (0, 1, 2, 3, 4):
    cfg = validate_run_config(RunConfig(nx=168, ny=168, nz=60, dx=1000.0, dy=1000.0, ztop=20000.0, dt=6.0, run_seconds=3600.0, moist=True, mp_physics=0,
        c_s=0.25, km_opt=4, damp_opt=3, zdamp=5000.0, dampcoef=0.2, emdiv=0.01, time_step_sound=6, w_damping=1, diff_6th_opt=0,
        h_mom_adv_order=5, v_mom_adv_order=5, h_sca_adv_order=5, v_sca_adv_order=5, momentum_adv_opt=3, moist_adv_opt=option, scalar_adv_opt=option))
    coord = make_vertical_coord(cfg.nz); base = make_base_state(coord, lambda z: wk82.wk82_sounding(z)[0], p_surf=cfg.p_surf, ztop=cfg.ztop)
    s = wk82.build(cfg, coord, base); z = np.asarray(s.height_half())
    dnw = cp.asarray(np.abs(np.asarray(coord.dnw, np.float64)))
    block = np.zeros(s.qc.shape, np.float32); block[(z > 1000) & (z < 5000), 40:80, 60:100] = 1e-3
    rng = np.random.default_rng(3); q = np.where(rng.random(s.qr.shape) < 0.2, 10.0 ** rng.uniform(-14, -3, s.qr.shape), 0).astype(np.float32)
    s.qc[...] = cp.asarray(block); s.qr[...] = cp.asarray(q)
    def total(name):
        c1, c2 = (cp.asarray(np.asarray(getattr(coord, k), np.float64))[:s.qv.shape[0], None, None] for k in ("c1h", "c2h"))
        return float((getattr(s, name).astype(cp.float64) * (c1 * (s.mub2d.astype(cp.float64) + s.mup) + c2) * dnw[:, None, None]).sum())
    look = lambda: {n: dict(total=total(n), least=float(getattr(s, n).min()), most=float(getattr(s, n).max()), below_zero=int((getattr(s, n) < 0).sum())) for n in ("qv", "qc", "qr")}
    first = look(); rows = []; t = time.perf_counter(); least = {n: 0.0 for n in first}
    for i in range(1, 601):
        step(s, cfg)
        for n in least: least[n] = min(least[n], float(getattr(s, n).min()))
        if i % 100 == 0: rows.append(dict(minute=i // 10, wmax=float(s.w.max()), **look()))
    last = rows[-1]
    out[option] = dict(start=first, rows=rows, least_of_all_steps=least, drift={n: last[n]["total"] / first[n]["total"] - 1 for n in first}, seconds=time.perf_counter() - t)
    print("option", option, "drift", {n: f"{v:+.2e}" for n, v in out[option]["drift"].items()}, "least", {n: f"{v:.2e}" for n, v in least.items()},
          "most", {n: f"{last[n]['most']:.3e}" for n in first}, "wmax", round(last["wmax"], 1), "finite", bool(cp.isfinite(s.w).all()), f"{out[option]['seconds']:.0f} s", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
