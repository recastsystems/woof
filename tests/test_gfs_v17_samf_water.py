# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 convection gives back exactly the water it takes: rain + detrained cloud = vapour removed.

Run on the kernels a plain run uses (binary32, compacted), on convective soundings.  With NOAA's own lines
(WOOF_GFS_V17_SAMF_WATER=0) the layer a plume starts from loses the flux-limited content and not the plume's."""
from __future__ import annotations

import numpy as np
import pytest

KM, NC, DT, GRAV = 55, 256, 360.0, 9.80665


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")


def _run(deep: bool):
    """Rain, vapour change, cloud and tracer change (all kg m-2 s-1) of one call; a moist layer aloft makes the limiter act."""
    import cupy as cp
    from woof.core import gfs_v17_fast_kernels as fk, gfs_v17_pbl_conv_gwd_fast as t16
    t16._samf_t16_modules.cache_clear()
    rng = np.random.default_rng(17)
    pi = np.linspace(101325.0, 1000.0, KM + 1, dtype=np.float32)
    phil = np.linspace(150.0, 260000.0, KM, dtype=np.float32)
    z = phil / 9810.0
    top = 8.0 if deep else 2.6
    t = (303.0 - 7.8 * z).clip(195.0, 310.0) if deep else np.where(z < top, 301.0 - 7.6 * z, 301.0 - 7.6 * top - 1.0 * (z - top)).clip(210.0, 310.0)
    q = (0.021 if deep else 0.017) * np.exp(-z / 2.8)
    if not deep:
        q = np.where(z > top, 0.35 * q, q)
    t1 = (t[:, None] + rng.uniform(-0.2, 0.2, (KM, NC))).astype(np.float32)
    q1 = (q[:, None] * rng.uniform(0.85, 1.05, (KM, NC))).clip(1e-6).astype(np.float32)
    samf = fk.SamfGfsF32(km=KM, ncol=NC, tile=64)
    tr = samf.tr
    f3 = lambda a: cp.asarray(np.broadcast_to(np.asarray(a, np.float32)[:, None], (KM, NC)).copy())
    z3, z1 = (lambda: cp.zeros((KM, NC), cp.float32)), (lambda: cp.zeros(NC, cp.float32))
    tracer = cp.asarray(rng.uniform(0.5e-3, 1.5e-3, (tr.nn, KM, NC)).astype(np.float32))
    tracer[:2] = 0.0  # cloud water and ice start at zero
    a = dict(prslp=f3(0.5 * (pi[:-1] + pi[1:])), delp=f3(pi[:-1] - pi[1:]), psp=cp.full(NC, 101325.0, cp.float32), phil=f3(phil),
             t1=cp.asarray(t1), q1=cp.asarray(q1), q=cp.asarray(q1), u1=z3() + 3.0, v1=z3(), dot=z3() - 0.5,
             hpbl=cp.full(NC, 900.0, cp.float32), garea=cp.full(NC, 3.6e9, cp.float32), islimsk=cp.zeros(NC, cp.int32),
             kcnv=cp.zeros(NC, cp.int32), clw=tracer.copy(), qtr=tracer.copy(), fscav=cp.zeros(1, cp.float32),
             ten_q=cp.zeros((tr.ntrac, KM, NC), cp.float32), dqtr=cp.zeros((tr.nn, KM, NC), cp.float32),
             tmf=cp.zeros((tr.ntrac, KM, NC), cp.float32), tkeh=cp.full((KM + 1, NC), 0.1, cp.float32),
             kbot=cp.zeros(NC, cp.int32), ktop=cp.zeros(NC, cp.int32),
             **{k: z1() for k in ("rn", "cldwrk", "rainevap", "maxmf", "ca_deep", "ca_shal", "ca_closure")},
             **{k: z3() for k in ("ten_t", "ten_u", "ten_v", "cnvw", "cnvc", "ud_mf", "dd_mf", "dt_mf", "prevsq", "qmicro", "omegain",
                                  "omegaout", "sigmain", "sigmaout", "qlcn", "qicn", "w_upi", "cf_upi", "cnv_mfd", "cnv_dqldt", "clcn",
                                  "cnv_fice", "cnv_ndrop", "cnv_nice")})
    ext = dict(ten_t=(1, KM, 1), ten_u=(1, KM, 1), ten_v=(1, KM, 1), ten_q=(1, KM, tr.ntrac), dqtr=(1, KM, tr.nn),
               tmf=(1, KM, tr.ntrac), qtr=(1, KM, tr.nn))
    t16.launch_samf_t16(samf, deep=deep, arrays=a, scal=samf._scalars(deep, DT, False, False), extents=ext)
    m = (pi[:-1] - pi[1:]).astype(np.float64)[:, None] / GRAV
    get = lambda x: cp.asnumpy(x).astype(np.float64)
    rain = get(a["rn"]) * 1000.0 / DT
    vap = (get(a["ten_q"])[0] * m).sum(0)
    cld = (get(a["dqtr"])[:2] * m).sum(0)
    if cld.ndim == 2:
        cld = cld.sum(0)
    trc = (get(a["dqtr"])[2:] * m).sum(1)
    on = get(a["ktop"]) > get(a["kbot"])
    on &= np.abs(vap) > 1e-7
    return rain, vap, cld, trc, on


@pytest.mark.gpu
@pytest.mark.parametrize("deep", [True, False])
def test_water_in_equals_water_out(deep, monkeypatch):
    monkeypatch.delenv("WOOF_GFS_V17_SAMF_WATER", raising=False)
    rain, vap, cld, _, on = _run(deep)
    assert on.sum() > 20
    err = np.abs(rain + vap + cld)[on]
    turn = (rain + cld)[on]
    assert err.mean() < 2e-4 * turn.mean(), (err.mean(), turn.mean())


@pytest.mark.gpu
@pytest.mark.parametrize("deep", [True, False])
def test_the_switch_keeps_the_scheme_as_noaa_wrote_it(deep, monkeypatch):
    monkeypatch.setenv("WOOF_GFS_V17_SAMF_WATER", "0")
    rain, vap, cld, _, on = _run(deep)
    assert on.sum() > 20
    err = np.abs(rain + vap + cld)[on]
    assert err.mean() > 2e-3 * (rain + cld)[on].mean(), (err.mean(), (rain + cld)[on].mean())
