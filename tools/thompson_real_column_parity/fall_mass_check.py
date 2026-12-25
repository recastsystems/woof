"""Does the ground get the water Thompson's layers lose?  The closed form (mp_physics 8, 28, and 28 as WRF 3.9), on the
processor.

    python tools/thompson_real_column_parity/fall_mass_check.py

Built columns of 48 levels up to 14 km with every species, from supersaturated updrafts (they warm the air the rain falls
through) to dry air under cloud base (it cools), one step of 18 and one of 60 s.  A model layer keeps its dry air through
the call, so the water its layers hold by that air, before minus after, is what the ground gets.  ``left`` is the ground's
water minus the layers' loss over all columns, and ``worst`` the largest of one column, both per unit of rain; ``wrf_fall``
is the same with the falls on the newest density, as WRF has them.  Prints one JSON object."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
for _name in [n for n in os.environ if n.startswith(("WOOF_FAST_DEFAULTS", "GPUWM_FAST_DEFAULTS", "WOOF_THOMPSON_F",
                                                    "GPUWM_THOMPSON_F", "ARWEN_"))]:
    del os.environ[_name]          # the binary32 forms run the same launches
os.environ.update(GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", WOOF_THOMPSON_CLOSED="1")

import numpy as np  # noqa: E402

import host_backend  # noqa: E402

host_backend.install()
import real_column_parity as R  # noqa: E402
from woof.core import microphysics as M, microphysics_aerosol as A, thompson, thompson_runtime  # noqa: E402

thompson_runtime.snow_moment_table = lambda axis: None      # the files' table: this check is about the fall
f32, NCOL, NZ = np.float32, 400, 48
WATER = ("qv", "qc", "qr", "qi", "qs", "qg")


def columns(mp):
    r = np.random.default_rng(5)
    z = np.concatenate([[0.0], np.cumsum(np.linspace(60.0, 520.0, NZ))])
    mid = 0.5 * (z[1:] + z[:-1])[None, :]
    t = np.maximum(r.uniform(284.0, 303.0, (NCOL, 1)) - 6.8e-3 * mid, 206.0)
    p = 1.0e5 * np.exp(-mid / 8000.0) * np.ones((NCOL, 1))
    ice, warm = (611.2 * np.exp(a * (t - 273.15) / (t - b)) for a, b in ((21.8745584, 7.66), (17.67, 29.65)))
    full = 0.622 * np.where(t < 268.0, ice, warm) / p
    base = r.uniform(300.0, 2500.0, (NCOL, 1))
    qv = full * np.where(mid < base, r.uniform(0.25, 0.95, (NCOL, 1)), r.uniform(0.95, 1.12, (NCOL, 1)))
    storm = r.uniform(0.02, 1.0, (NCOL, 1)) ** 2
    hump = lambda lo, hi: np.clip((mid - lo) / 800.0, 0.0, 1.0) * np.clip((hi - mid) / 1500.0, 0.0, 1.0)
    cold = np.clip((275.0 - t) / 12.0, 0.0, 1.0)
    cols = {"p": p, "th": t * (1.0e5 / p) ** (287.0 / 1004.0), "qv": qv, "w": np.zeros((NCOL, NZ + 1)),
            "geop": np.broadcast_to(z * 9.81, (NCOL, NZ + 1)),
            "qc": 1.5e-3 * storm * hump(base, 7000.0), "qr": 4.0e-3 * storm * (t > 266.0),
            "qi": 4.0e-4 * storm * cold, "qs": 2.0e-3 * storm * cold, "qg": 4.0e-3 * storm * hump(2500.0, 9000.0)}
    cols["nr"], cols["ni"] = 2.0e3 * (cols["qr"] / 1.0e-3), 1.0e5 * (cols["qi"] / 1.0e-4)
    if mp == 28:
        cols.update(nc=1.0e8 * (cols["qc"] > 0.0), nwfa=np.full_like(t, 1.0e9), nifa=np.full_like(t, 1.0e6),
                    nwfa2d=np.zeros(NCOL), nifa2d=np.zeros(NCOL))
    return R.prepare({k: np.asarray(v, f32) for k, v in cols.items()}, mp)


def left(mp, version, dt):
    inp = columns(mp)
    state = R.ColumnState(inp, mp)
    cfg = SimpleNamespace(mp_physics=mp, no_mp_heating=0, mp_tend_lim=10.0, thompson_version=version,
                          thompson_fork_snow_fall="blend", thompson_cloud_surface_booking=True)
    wide = lambda name: np.asarray(inp[name], np.float64)
    mass = wide("p") / (287.0 * wide("T") * (1.0 + wide("qv") * 461.6 / 287.0)) * wide("dz")
    before = sum(wide(n) for n in WATER)
    surface = (A._apply_thompson_aerosol if mp == 28 else M._apply_thompson_default)(state, cfg, dt)
    after = sum(R._cols(getattr(state, n)) for n in WATER)
    ground = np.asarray(surface.rainncv, np.float64).ravel() + np.asarray(state._scratch["mp_cloudncv"], np.float64).ravel()
    gap = ground - ((before - after) * mass).sum(axis=1)
    return {"rain_mm": float(ground.mean()), "left": float(gap.sum() / ground.sum()),
            "worst": float(np.abs(gap).max() / ground.mean()), "below": int((gap < -1e-6 * ground.mean()).sum())}


def main():
    result = {}
    air, fall = thompson.launch_layer_air, thompson.launch_fall_air
    for name, mp, version in (("mp8", 8, "wrf_461"), ("mp28", 28, "wrf_461"), ("fork", 28, "wrf_39_noaa")):
        for dt in (18.0, 60.0):
            row = left(mp, version, dt)
            held = {}

            def keep(temperature, pressure, qv, scratch):
                held["p"] = pressure

            thompson.launch_layer_air, thompson.launch_fall_air = keep, lambda *a: held["p"]
            row["wrf_fall"] = left(mp, version, dt)["left"]
            thompson.launch_layer_air, thompson.launch_fall_air = air, fall
            result[f"{name} {dt:.0f} s"] = row
    print(json.dumps(result))


if __name__ == "__main__":
    main()
