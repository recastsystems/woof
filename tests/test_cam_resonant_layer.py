"""Fast CAM shortwave near the delta-Eddington zero divisor (3.0.18).

THE BREAKAGE.  ``raddedmx`` (WRF module_ra_cam.F) divides a layer's direct-beam
terms by 1 - (lm mu)**2.  The reflection and transmission it builds from them stay finite where that
passes through zero, because the terms cancel.  Native CAM evaluates them in REAL(R8); the fast image
evaluated them in REAL32, where a divisor of 1e-7 leaves nothing of the cancellation.  A 325 x 348 x 36
domain evaluates more than a hundred million layers a call, so a few landed there: one column of a 9 km
run over southern Brazil was handed 19,420 W m-2 of sunlight beside neighbours at 330 to 550, and its
skin temperature rose from 301 K to 522 K in one step.
"""
from __future__ import annotations

import numpy as np


def _layer(kind, w, g, t, mu):
    """raddedmx's direct-beam reflection and transmission of one layer, in one precision."""
    one, three = kind(1), kind(3)
    w, g, t, mu = (np.asarray(v, kind) for v in (w, g, t, mu))
    lm = np.sqrt(three * (one - w) * (one - w * g))
    d = one - lm * lm * mu * mu
    alp = kind(.75) * w * mu * ((one + g * (one - w)) / d)
    gam = kind(.5) * w * ((three * g * (one - w) * mu * mu + one) / d)
    ue = kind(1.5) * (one - w * g) / lm
    ex = np.exp(-np.minimum(lm * t, kind(25)))
    ne = (ue + one) * (ue + one) / ex - (ue - one) * (ue - one) * ex
    rf, tf = (ue + one) * (ue - one) * (one / ex - ex) / ne, ue * kind(4) / ne
    el = np.exp(-np.minimum(t / mu, kind(25)))
    apg, amg = alp + gam, alp - gam
    return d, amg * (tf * el - one) + apg * rf, apg * tf + (amg * rf - (apg - one)) * el


def test_real32_loses_the_layer_where_the_divisor_passes_zero():
    """Where the repair switches precision REAL32 is still good to 1e-4; near zero it is not."""
    from woof.core.cam3_fast import RESONANT_DIVISOR
    rng = np.random.default_rng(4)
    n = 400_000
    w = rng.uniform(.3, .65, n).astype(np.float32)
    g = rng.uniform(0., .85, n).astype(np.float32)
    t = (10. ** rng.uniform(-2., 1., n)).astype(np.float32)
    lm = np.sqrt(3. * (1. - w.astype(np.float64)) * (1. - w.astype(np.float64) * g))
    offset = 10. ** rng.uniform(-7.5, -1., n) * rng.choice([-1., 1.], n)
    mu = (np.sqrt(1. - offset) / lm).astype(np.float32)
    keep = (mu > .05) & (mu < 1.)
    with np.errstate(all="ignore"):
        d, r8, t8 = _layer(np.float64, w[keep], g[keep], t[keep], mu[keep])
        _, r4, t4 = _layer(np.float32, w[keep], g[keep], t[keep], mu[keep])
    error = np.maximum(np.abs(r4 - r8), np.abs(t4 - t8))
    d = np.abs(d)
    assert keep.sum() > 50_000
    assert r8.max() <= 1.2 and t8.max() <= 1.2 and min(r8.min(), t8.min()) > -.5   # finite through zero
    assert not np.nanmax(error[d < 2e-7]) < .05 or np.isnan(error[d < 2e-7]).any()
    assert np.nanmax(error[d > RESONANT_DIVISOR]) < 1e-4


def _image(strict, monkeypatch):
    from woof import numerics
    from woof.core.kernels import module_source_int_defines
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    return module_source_int_defines(
        "cam3_emissivity", (("CAM_LEVELS", 36), ("CAM_LONGWAVE_MODE", 1), ("CAM_SHORTWAVE_MODE", 1)))


def test_the_fast_image_evaluates_those_layers_in_real8(monkeypatch):
    """Fails on 3.0.17: no such layer.  One call for the all-sky layer, one for the clear-sky one."""
    source = _image(False, monkeypatch)
    body = source[source.rindex("__device__ int raddedmx_("):]
    assert body.count("cam_resonant_layer(ws,gs,ts,coszrs[i__],&rdir[") == 1
    assert body.count("cam_resonant_layer(ws,gs,ts,coszrs[i__],&rdirc[") == 1
    assert source.count("double w=ws,g=gs,t=ts,m=mu") == 1
    assert "cam_resonant_layer" not in _image(True, monkeypatch)
