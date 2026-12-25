# SPDX-License-Identifier: Apache-2.0
"""GFS v17's fused binary32 TEMPO: rain levels a sedimentation sub-step empties.

TEMPO reads rain and drop number back from the tendencies after each semi-Lagrangian sub-step.  At a level left at the
floors r1 and r2 the last bit of its binary64 sum decides whether the level keeps a fall speed, and the deformation
limit of the next sub-step carries that speed down the column.  The same sum in binary32 is off by the rounding of what
the level held before, up to 60 r1, and decides otherwise.

Breakage this prevents: surface rain 2.3 and 1.5 % too low in total on two sets of real 60 km columns at a 360 s step,
the missing water left in the air, and 16 % too low in columns like the one below, where rain falls off to r1 under
melting snow.  The fused kernel takes the decisions at the floors in binary64.
"""
import numpy as np
import pytest

from woof.core import tempo_runtime as trt

NZ, NCOL = 55, 4096

# One real 60 km column (the lowest 33 of 55 levels, from the ground up; mixing ratios and numbers per kg of dry air).
COLUMN = {
    "t": "290.8 290.1 289.5 289.0 288.2 287.3 286.4 285.5 284.6 283.8 282.6 281.3 280.1 279.2 277.9 276.8 275.7 274.3 272.6 270.5 268.0 265.5 262.7 259.8 256.7 253.4 249.7 245.8 241.1 236.6 231.1 225.5 218.1",
    "p": "101044 100418 99647 98729 97662 96445 95076 93555 91885 90069 88109 86009 83772 81410 78930 76339 73648 70869 68010 65079 62084 59038 55952 52841 49717 46596 43488 40408 37365 34375 31447 28593 25822",
    "dz": "47 59 72 86 99 113 128 143 159 175 192 209 226 244 262 281 301 320 341 361 383 404 426 449 472 496 520 545 570 596 623 649 675",
    "qv": "1.14e-02 1.12e-02 1.10e-02 1.09e-02 1.07e-02 1.05e-02 1.02e-02 9.53e-03 9.27e-03 8.91e-03 8.41e-03 7.89e-03 7.45e-03 7.15e-03 6.77e-03 6.41e-03 6.18e-03 5.80e-03 5.34e-03 4.68e-03 3.99e-03 3.39e-03 2.78e-03 2.26e-03 1.78e-03 1.37e-03 1.02e-03 7.41e-04 5.03e-04 3.38e-04 2.00e-04 1.14e-04 5.05e-05",
    "qc": "0 0 0 0 0 0 2.0e-05 1.8e-04 9.3e-05 6.4e-05 2.1e-04 4.8e-04 7.3e-04 8.9e-04 8.8e-04 1.2e-03 1.1e-03 1.9e-04 3.6e-05 1.2e-05 1.1e-05 1.1e-05 9.8e-06 8.1e-06 6.3e-06 4.6e-06 2.9e-06 1.7e-06 9.8e-07 0 0 0 0",
    "qr": "1.11e-04 1.20e-04 1.36e-04 1.59e-04 1.90e-04 2.30e-04 2.78e-04 3.04e-04 5.11e-04 5.02e-04 3.72e-04 1.86e-04 6.90e-06 1.43e-07 2.50e-09 3.78e-11 1.56e-12 2.95e-14 1.14e-12 9.60e-15 6.81e-17 3.60e-19 0 0 0 0 0 0 0 0 0 0 0",
    "nr": "7.42e+03 7.82e+03 8.23e+03 8.55e+03 8.56e+03 8.88e+03 9.43e+03 9.74e+03 1.24e+04 2.11e+04 2.26e+04 1.65e+04 6.11e+02 1.27e+01 2.21e-01 3.35e-03 6.09e-05 8.80e-07 1.78e-05 1.50e-07 1.06e-09 5.62e-12 1.65e-14 2.26e-17 2.29e-20 0 0 0 0 0 0 0 0",
    "qi": "0 0 0 0 0 0 0 0 0 1.2e-19 1.3e-18 2.1e-17 5.5e-16 2.6e-14 1.4e-12 9.0e-11 6.6e-09 5.6e-07 5.5e-05 7.1e-05 5.9e-05 4.6e-05 2.8e-05 2.3e-05 2.8e-05 4.6e-05 8.1e-05 1.4e-04 5.5e-05 9.8e-05 2.0e-04 1.6e-04 7.0e-05",
    "ni": "3.8e-15 5.6e-15 9.0e-15 1.8e-14 4.1e-14 7.9e-14 2.1e-13 1.2e-12 7.5e-12 9.9e-11 1.1e-09 1.8e-08 4.7e-07 2.2e-05 1.2e-03 7.7e-02 5.7e+00 4.8e+02 4.7e+04 7.8e+04 7.7e+04 5.7e+04 3.5e+04 2.2e+04 3.1e+04 8.4e+04 2.5e+05 8.3e+05 6.2e+05 9.9e+06 1.1e+07 1.0e+07 4.7e+06",
    "qs": "2.0e-12 2.9e-12 4.7e-12 9.5e-12 2.1e-11 4.1e-11 1.1e-10 6.1e-10 3.4e-09 2.8e-08 1.6e-07 8.5e-07 4.0e-06 1.6e-05 5.2e-05 1.3e-04 2.7e-04 4.1e-04 4.5e-04 4.5e-04 4.9e-04 4.9e-04 4.8e-04 4.9e-04 4.8e-04 4.5e-04 4.1e-04 3.7e-04 3.2e-04 2.3e-04 1.4e-04 4.0e-05 5.4e-08",
    "qg": "1.1e-12 1.5e-12 2.4e-12 5.0e-12 1.1e-11 2.2e-11 5.8e-11 3.3e-10 2.1e-09 2.7e-08 3.0e-07 2.5e-06 1.3e-05 3.9e-05 5.8e-05 1.6e-05 2.1e-07 2.4e-09 2.3e-11 2.2e-13 2.5e-12 4.0e-12 3.7e-12 5.1e-15 5.1e-18 0 0 2.5e-19 6.4e-16 2.2e-12 4.9e-16 1.1e-19 0",
}


def _columns(seed):
    """The column with small random changes: 0.5 K, 5 % in every constituent."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, text in COLUMN.items():
        a = np.array([float(x) for x in text.split()])[:, None] * np.ones(NCOL)
        if name == "t":
            a = a + rng.uniform(-0.5, 0.5, NCOL)
        elif name not in ("p", "dz"):
            a = a * (1.0 + 0.05 * rng.uniform(-1.0, 1.0, NCOL))
        above = a[-1:] if name in ("t", "p", "dz", "qv") else 0.0 * a[-1:]
        out[name] = np.vstack([a, np.repeat(above, NZ - len(a), 0)])
    exner = (out["p"] / 100000.0) ** (287.05 / 1004.6)
    out["t"] = out["t"] / exner
    return out, exner


def _rain(cp, monkeypatch, binary64, dt, seed):
    from woof import numerics
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("WOOF_TEMPO_GFS_FAST", raising=False)
    if binary64:
        monkeypatch.setenv("WOOF_TEMPO_FAST_FLOAT", "0")
    else:
        monkeypatch.delenv("WOOF_TEMPO_FAST_FLOAT", raising=False)
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=NZ, hailaware=False, version="v3.2.5", host_constants="gfs",
                         snow_moments="upstream")   # one snow for both: the fast default corrects its moments
    host, exner = _columns(seed)
    put = lambda a: cp.asarray(np.ascontiguousarray(a[:, None, :].astype(np.float32)))
    fields = {n: put(host.get(n, np.zeros((NZ, NCOL)))) for n in trt.STATE_FIELDS}
    cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1, refl10cm=False, rain_snow_limiter="upstream")
    rt.first_call = True
    out = rt.step(fields, dt, cfg, exner=put(exner), skip_coldiag=True)
    assert (rt._gfs_fast_mod is not None) == (not binary64)
    return cp.asnumpy(cp.asarray(out["surface"]["rain_precip"])).reshape(-1).astype(np.float64)


@pytest.mark.parametrize("snow", ["upstream", "mass"])
def test_the_floors_are_decided_in_binary64_in_a_default_run(monkeypatch, snow):
    """A default run compiles every kernel through the binary32 rewrite; this one names its own widths."""
    from pathlib import Path
    from woof import fp32
    from woof.core.tempo_gfs_fast import gfs_fast_source
    monkeypatch.setattr(fp32, "active", lambda: True)
    text = fp32.source_for(gfs_fast_source(Path(trt.__file__).resolve().parent / "kernels" / "tempo325", snow), ())
    assert "const double q1 = q0 + (t0 + (dr1 - r_old) * orh * dodt) * ddt;" in text


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [360.0, 180.0])
def test_rain_at_the_ground_is_not_low_in_total(monkeypatch, dt):
    cp = pytest.importorskip("cupy")
    ref = _rain(cp, monkeypatch, True, dt, 1)
    fast = _rain(cp, monkeypatch, False, dt, 1)
    shift = fast.sum() / ref.sum() - 1.0
    low, high = int((fast < 0.98 * ref).sum()), int((fast > 1.02 * ref).sum())
    print(f"dt {dt}: total {shift:+.3%}, columns lower {low}, higher {high}")
    # Binary32 moves single columns both ways; the total of 4,096 is known to 0.35 % (one standard deviation).
    assert abs(shift) < 0.015, (shift, low, high)
