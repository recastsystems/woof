# SPDX-License-Identifier: Apache-2.0
"""GFS v17's fused binary32 TEMPO: vapour that settles on ice near the tropopause.

TEMPO's saturation over ice is an eighth-degree polynomial about 0 C, whose terms of up to 1e3 Pa cancel to less than
0.1 Pa in the cold.  In binary32 it came out 0.95 % too high on average at 193-200 K and 0.18 % at 200-210 K.

Breakage this prevents: on two sets of real 60 km columns the vapour ice takes up at 180-200 K was 24 and 31 % too small,
and the ice there 0.4 and 0.5 % too little.  The fused kernel writes the same polynomial about -60 C.
"""
import numpy as np
import pytest

from woof.core import tempo_runtime as trt

NZ, NCOL = 55, 512


def _columns():
    """Cirrus at 185-205 K, 5 % supersaturated to 5 % subsaturated over ice."""
    rng = np.random.default_rng(4)
    shape = (NZ, NCOL)
    t = rng.uniform(185.0, 205.0, shape)
    p = np.linspace(20000.0, 8000.0, NZ)[:, None] * np.ones(NCOL)
    x = np.maximum(-80.0, t - 273.16)
    e = np.polyval([.161444444e-12, .105785160e-9, .307839583e-7, .521693933e-5, .565392987e-3, .402737184e-1,
                    .184672631e1, .499320233e2, .609868993e3], x)
    qv = 0.622 * e / (p - e) * rng.uniform(0.95, 1.05, shape)
    qi = 10.0 ** rng.uniform(-6.5, -5.5, shape)
    exner = (p / 100000.0) ** (287.05 / 1004.6)
    return {"t": t / exner, "p": p, "qv": qv, "dz": np.full(shape, 300.0), "qi": qi, "ni": qi / 5.0e-12}, exner


def _vapour_change(cp, monkeypatch, binary64):
    from woof import numerics
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("WOOF_TEMPO_GFS_FAST", raising=False)
    if binary64:
        monkeypatch.setenv("WOOF_TEMPO_FAST_FLOAT", "0")
    else:
        monkeypatch.delenv("WOOF_TEMPO_FAST_FLOAT", raising=False)
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=NZ, hailaware=False, version="v3.2.5", host_constants="gfs",
                         snow_moments="upstream")
    host, exner = _columns()
    put = lambda a: cp.asarray(np.ascontiguousarray(a[:, None, :].astype(np.float32)))
    fields = {n: put(host.get(n, np.zeros((NZ, NCOL)))) for n in trt.STATE_FIELDS}
    before = cp.asnumpy(fields["qv"]).astype(np.float64)
    cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1, refl10cm=False,
                          rain_snow_limiter="upstream")
    rt.first_call = True
    rt.step(fields, 360.0, cfg, exner=put(exner), skip_coldiag=True)
    assert (rt._gfs_fast_mod is not None) == (not binary64)
    return cp.asnumpy(fields["qv"]).astype(np.float64) - before


@pytest.mark.gpu
def test_vapour_settles_on_cold_ice_as_in_binary64(monkeypatch):
    cp = pytest.importorskip("cupy")
    ref = _vapour_change(cp, monkeypatch, True)
    fast = _vapour_change(cp, monkeypatch, False)
    shift = (fast - ref).sum() / np.abs(ref).sum()
    print(f"vapour change: binary64 {ref.sum():+.4e}, fast {fast.sum():+.4e}, shift {shift:+.3%} of what moves")
    assert abs(shift) < 2.0e-3, shift
