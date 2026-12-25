# SPDX-License-Identifier: Apache-2.0
"""GFS v17's fused binary32 TEMPO: a species a process uses up is gone.

TEMPO's start value plus tendency, in binary64, reads back 1e-16 of the start where melting takes all the snow: below the
floor r1, so the level holds none and takes its fall speed from the snow above.  In binary32 the sum leaves up to 2.4e-7
of the start, above r1, and the level was given a speed of its own.

Breakage this prevents: the snow at the ground left the spread of the binary64 column in 32 of 2,867 and 40 of 3,072 real
60 km columns, by up to 40 mm a day.  Of the copies of the column below, one in three had it wrong, 36 % low in the mean.
"""
import numpy as np
import pytest

from woof.core import tempo_runtime as trt

NZ, NCOL = 55, 1024

# One real 60 km column (the lowest 34 of 55 levels, from the ground up; mixing ratios and numbers per kg of dry air).
COLUMN = {
    "t": "275.55 274.92 274.40 273.77 273.01 272.17 271.17 270.09 269.00 267.81 266.70 265.98 265.36 264.70 263.94 262.89 261.55 259.90 257.97 255.53 252.84 249.94 246.76 243.17 239.69 236.20 232.91 229.64 225.91 222.00 218.68 216.73 216.40 217.08",
    "p": "98338 97693 96900 95955 94857 93605 92197 90635 88919 87053 85041 82890 80610 78208 75694 73076 70361 67559 64679 61730 58722 55667 52578 49467 46348 43239 40159 37126 34155 31257 28449 25759 23213 20832",
    "dz": "47 59 72 85 99 113 128 143 159 175 192 209 226 244 262 281 301 320 341 361 382 404 426 449 472 495 519 544 569 594 620 646 673 700",
    "qv": "4.340e-03 4.249e-03 4.182e-03 4.096e-03 3.976e-03 3.779e-03 3.606e-03 3.398e-03 3.103e-03 2.829e-03 2.628e-03 2.539e-03 2.495e-03 2.450e-03 2.390e-03 2.277e-03 2.115e-03 1.919e-03 1.700e-03 1.449e-03 1.215e-03 1.013e-03 7.945e-04 4.902e-04 1.457e-04 1.107e-05 1.248e-05 2.355e-05 2.486e-05 1.160e-05 8.607e-06 8.558e-06 8.612e-06 6.790e-06",
    "qc": "6.2e-06 5.0e-07 0 0 1.4e-05 4.0e-05 1.2e-05 6.3e-06 2.9e-07 6.4e-09 8.7e-11 1.1e-12 1.2e-14 1.1e-16 7.1e-19 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
    "qr": "1.57e-12 1.56e-12 1.62e-12 1.60e-12 1.49e-12 1.16e-12 2.92e-13 4.97e-14 2.33e-15 5.04e-17 6.92e-19 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
    "nr": "8.77e-05 9.81e-05 1.34e-04 2.01e-04 2.42e-04 2.22e-04 5.60e-05 9.53e-06 4.47e-07 9.68e-09 1.33e-10 1.70e-12 1.90e-14 1.68e-16 1.08e-18 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
    "qi": "1.0e-06 1.6e-06 4.1e-06 1.2e-05 1.9e-05 2.4e-05 3.3e-05 3.6e-05 3.3e-05 2.9e-05 2.5e-05 2.0e-05 1.6e-05 1.2e-05 8.9e-06 7.5e-06 7.0e-06 7.4e-06 8.4e-06 9.7e-06 1.0e-05 9.6e-06 6.9e-06 1.1e-08 5.2e-12 1.8e-15 4.9e-19 0 0 0 0 0 0 0",
    "ni": "1.5e+03 2.2e+03 5.8e+03 1.8e+04 2.6e+04 3.2e+04 4.6e+04 5.5e+04 6.4e+04 6.5e+04 5.4e+04 3.7e+04 2.3e+04 1.3e+04 9.0e+03 6.7e+03 6.0e+03 6.3e+03 7.2e+03 8.3e+03 9.0e+03 9.5e+03 1.0e+04 3.1e+01 1.4e-02 5.0e-06 1.3e-09 2.7e-13 4.2e-17 0 0 0 0 0",
    "qs": "2.24e-04 3.12e-04 4.55e-04 3.36e-04 2.46e-04 2.22e-04 2.14e-04 2.38e-04 2.45e-04 2.52e-04 2.58e-04 2.61e-04 2.59e-04 2.54e-04 2.45e-04 2.31e-04 2.12e-04 1.88e-04 1.57e-04 1.22e-04 8.11e-05 4.06e-05 1.12e-05 2.26e-08 3.48e-11 1.18e-10 2.91e-12 8.94e-16 2.00e-12 2.32e-16 2.05e-20 0 0 0",
    "qg": "3.2e-08 0 3.3e-08 3.8e-08 4.1e-08 3.3e-08 1.1e-08 2.3e-09 4.3e-10 4.6e-10 2.8e-10 3.7e-12 2.2e-12 4.2e-12 2.7e-14 1.2e-16 3.4e-19 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
}


def _columns(seed):
    """The column with small random changes: 0.05 K, 1 % in every constituent."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, text in COLUMN.items():
        a = np.array([float(x) for x in text.split()])[:, None] * np.ones(NCOL)
        if name == "t":
            a = a + rng.uniform(-0.05, 0.05, NCOL)
        elif name not in ("p", "dz"):
            a = a * (1.0 + 0.01 * rng.uniform(-1.0, 1.0, NCOL))
        above = a[-1:] if name in ("t", "p", "dz", "qv") else 0.0 * a[-1:]
        out[name] = np.vstack([a, np.repeat(above, NZ - len(a), 0)])
    exner = (out["p"] / 100000.0) ** (287.05 / 1004.6)
    out["t"] = out["t"] / exner
    return out, exner


def _snow(cp, monkeypatch, binary64, dt, seed):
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
    return cp.asnumpy(cp.asarray(out["surface"]["snow_liquid_equiv_precip"])).reshape(-1).astype(np.float64)


@pytest.mark.gpu
def test_melted_snow_does_not_set_a_fall_speed(monkeypatch):
    cp = pytest.importorskip("cupy")
    ref = _snow(cp, monkeypatch, True, 360.0, 1)
    fast = _snow(cp, monkeypatch, False, 360.0, 1)
    wrong = int((np.abs(fast - ref) > 0.05 * ref.mean()).sum())
    print(f"snow {ref.mean() * 240.0:.2f} mm/day, shift {fast.sum() / ref.sum() - 1.0:+.3%}, columns off by over 5 %: {wrong}")
    assert ref.min() > 0.0
    assert wrong <= 10, wrong
