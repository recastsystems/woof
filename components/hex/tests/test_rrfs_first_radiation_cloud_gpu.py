"""Correct-mode RC1: a fresh start's first radiation call sees the cloud its start holds (GPU tier).

THE BREAKAGE THIS PREVENTS: the RRFS fork's cld_fraction_mynn takes MYNN's cloud fraction whenever itimestep > 0
(mpas_atmphys_driver_cloudiness.F:205 @ 1d6e370e) and MPAS starts itimestep at 1, so the first radiation call of a
fresh start reads a fraction MYNN has not yet diagnosed: zero.  The whole first radiation interval (900 s on hrrrv5)
is then clear sky over every cloud of the start.  On a 3 km hrrrv5 case (51,761 cells,
2026-12-06 18Z over Alabama) a forecast started from the straight run's 18:36 state had, at 18:48,
domain-mean shortwave +324 W/m2, land skin +1.62 K and 2 m air +0.65 K against the straight run (with RC1:
+18 W/m2, +0.01 K, -0.07 K); the straight run's own 18:00-18:15 interval was clear sky (mean 540 W/m2 at the
ground; 183 with RC1).

What is measured: the real cloudiness slot (radiation_rrfs.cloudiness_slot, its bind's words) on columns with cloud
water, ice, snow and none, MYNN's fraction still zero.  Native's first call (exact mode) gives no cloud anywhere;
RC1's gives the fork's own first-call cloud, 1 where the condensate passes the fork's thresholds; a restart and a
second call keep MYNN's carried fraction.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from woof.hex.mpasphys.rrfs import radiation_rrfs as rad

NZ, NC, HALO = 4, 6, 2


def pools(itimestep, fresh_start, cldfrac_bl=0.0):
    """One slot binding: columns 0-3 hold cloud water, ice, snow and nothing at level 1; 4-5 thin condensate."""
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    zero = np.zeros((NZ, NC + HALO), np.float32)
    qc, qi, qs = zero.copy(), zero.copy(), zero.copy()
    qc[1, 0], qi[1, 1], qs[1, 2] = 2.0e-4, 5.0e-6, 3.0e-5
    qc[2, 4], qi[2, 5] = 5.0e-7, 5.0e-10          # below the fork's thresholds (1e-6, 1e-9): no cloud
    t = np.full((NZ, NC + HALO), 270.0, np.float32)
    pres = np.linspace(9.0e4, 6.0e4, NZ, dtype=np.float32)[:, None] * np.ones((1, NC + HALO), np.float32)
    prepared = dict(qv=f32(zero + 3.0e-3), qc=f32(qc), qi=f32(qi), qs=f32(qs), t=f32(t), pres=f32(pres),
                    pres_hyd=f32(pres), rho=f32(zero + 1.0))
    diag = dict(cldfrac_bl=f32(zero + cldfrac_bl), qc_bl=f32(zero), qi_bl=f32(zero), cldfrac=f32(zero - 1.0))
    return dict(prepared=prepared, diag_physics=diag, nCellsSolve=NC, itimestep=itimestep, fresh_start=fresh_start,
                mesh=dict(meshDensity=f32(np.ones(NC + HALO))), sfc_input=dict(xland=f32(np.ones(NC + HALO))),
                len_disp=3000.0, f_qc=1, f_qi=1)


def cloud(itimestep, fresh_start, corrections, cldfrac_bl=0.0):
    p = pools(itimestep, fresh_start, cldfrac_bl)
    call = NS(pools=p, scheme="cld_fraction_mynn", corrections=corrections,
              options=dict(config_convection_scheme="off", config_len_disp=3000.0))
    rad.cloudiness_slot(call)
    return cp.asnumpy(p["diag_physics"]["cldfrac"])[:, :NC]


def test_native_first_call_is_clear_sky_and_rc1_sees_the_starts_cloud():
    native = cloud(1, True, ())
    assert not native.any(), "native's first call reads MYNN's undiagnosed fraction: no cloud anywhere"
    fixed = cloud(1, True, ("RC1",))
    expected = np.zeros((NZ, NC), np.float32)
    expected[1, 0] = expected[1, 1] = expected[1, 2] = 1.0
    np.testing.assert_array_equal(fixed, expected)


def test_rc1_leaves_restarts_and_later_calls_on_mynns_fraction():
    for itimestep, fresh in ((2, True), (1, False), (7, False)):
        carried = cloud(itimestep, fresh, ("RC1",), cldfrac_bl=0.4)
        np.testing.assert_array_equal(carried, np.full((NZ, NC), 0.4, np.float32))
        np.testing.assert_array_equal(carried, cloud(itimestep, fresh, (), cldfrac_bl=0.4))
