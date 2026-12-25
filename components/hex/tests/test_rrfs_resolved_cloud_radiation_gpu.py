"""Correct-mode RC2: the radiation sees the resolved cloud where MYNN has cleared its own fraction (GPU tier).

THE BREAKAGE THIS PREVENTS: cld_fraction_mynn hands MYNN's cloud fraction to RRTMG as the only cloud fraction
(mpas_atmphys_driver_cloudiness.F:205-215 @ 44c0849), and MYNN sets that fraction to zero from its tropopause up
(module_bl_mynnedmf.F90:4075-4081 @ c6d08709).  Resolved ice and snow there had no optical effect.  In a 3 km
hrrrv5 forecast over Iowa (2024-05-21 13Z, 10,739 cells) 14 % of the cloudy cells and 22 % of all cloud ice were
clear air to both radiation schemes, among them nearly every cloud above 12 km.

What is measured: the real cloudiness slot on columns whose upper levels hold resolved ice, snow and cloud water
under a zero MYNN fraction, and whose lower level keeps a partial one.  Native leaves them clear, RC2 gives them
fraction 1; a partial MYNN fraction, clear air and condensate under the thresholds stay as they are.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from woof.hex.mpasphys.rrfs import radiation_rrfs as rad

NZ, NC, HALO = 4, 6, 2


def cloud(corrections, itimestep=50, scheme="cld_fraction_mynn"):
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    zero = np.zeros((NZ, NC + HALO), np.float32)
    qc, qi, qs, bl = zero.copy(), zero.copy(), zero.copy(), zero.copy()
    qi[3, 0], qs[3, 1], qc[3, 2] = 4.6e-5, 3.0e-5, 2.0e-4      # above MYNN's tropopause: its fraction is zero
    qi[1, 3], bl[1, 3] = 4.6e-5, 0.4                           # below it: MYNN's partial fraction
    qc[2, 4], qi[2, 5], qs[1, 5] = 5.0e-7, 5.0e-10, 5.0e-9     # under the fork's thresholds: no cloud
    pres = np.linspace(9.0e4, 1.6e4, NZ, dtype=np.float32)[:, None] * np.ones((1, NC + HALO), np.float32)
    prepared = dict(qv=f32(zero + 1.0e-4), qc=f32(qc), qi=f32(qi), qs=f32(qs), t=f32(zero + 230.0), pres=f32(pres),
                    pres_hyd=f32(pres), rho=f32(zero + 1.0))
    diag = dict(cldfrac_bl=f32(bl), qc_bl=f32(zero), qi_bl=f32(zero), cldfrac=f32(zero - 1.0))
    pools = dict(prepared=prepared, diag_physics=diag, nCellsSolve=NC, itimestep=itimestep, fresh_start=False,
                 mesh=dict(meshDensity=f32(np.ones(NC + HALO))), sfc_input=dict(xland=f32(np.ones(NC + HALO))),
                 len_disp=3000.0, f_qc=1, f_qi=1)
    rad.cloudiness_slot(NS(pools=pools, scheme=scheme, corrections=corrections,
                           options=dict(config_convection_scheme="off", config_len_disp=3000.0)))
    return cp.asnumpy(diag["cldfrac"])[:, :NC]


def test_rc2_keeps_the_resolved_cloud_above_mynns_tropopause():
    native = np.zeros((NZ, NC), np.float32)
    native[1, 3] = 0.4
    fixed = native.copy()
    fixed[3, 0] = fixed[3, 1] = fixed[3, 2] = 1.0
    for corrections in ((), ("RC1",)):
        np.testing.assert_array_equal(cloud(corrections), native)
    np.testing.assert_array_equal(cloud(("RC1", "RC2")), fixed)


def test_rc2_touches_no_other_cloud_scheme():
    for scheme in ("cld_fraction", "cld_incidence"):
        np.testing.assert_array_equal(cloud(("RC2",), scheme=scheme), cloud((), scheme=scheme))
