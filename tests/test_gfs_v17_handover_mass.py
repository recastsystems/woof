# SPDX-License-Identifier: Apache-2.0
"""Water the GFS v17 physics group moved is the water the dynamics receives.

The group works in mass fractions of the step-start moist layer mass M = dp/g; the dynamics multiplies a mixing-ratio
tendency by its dry mass Md = M (1 - q0_v), which physics does not change.  So for every tracer and every layer
Md * dt * d(r)/dt must equal M * (q1 - q0): the evaporation the surface gave, the rain the convection took, and nothing
else.  THE BREAKAGE THIS PREVENTS: the new fractions were divided by 1 - q1_v, the dry share of the NEW vapour.  A layer
at 18 g/kg then took 1.9 % more vapour than evaporated, and cloud water, ice, ozone and the drop numbers changed where
only the vapour had."""
from __future__ import annotations

import numpy as np
import pytest

from woof.core import gfs_state as GS

DT = 360.0
NAMES = ("dqv", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr", "dtke_edmf", "do3mr")


def _group_result(dtype):
    """A tropical marine column set (surface vapour 14 to 20 g/kg) before and after one step: two layers next to the
    ground moistened by the surface flux, a convecting layer dried and given cloud water, the rest untouched."""
    rng = np.random.default_rng(11)
    nlev, ncol = 20, 64
    q0 = np.zeros((10, nlev, ncol))
    q0[0] = rng.uniform(0.014, 0.020, ncol) * np.exp(-np.arange(nlev) / 7.0)[:, None]
    q0[1] = 4.0e-4
    q0[3] = 1.0e-5
    q0[6] = 2.0e5
    q0[7] = 1.0e4
    q0[8] = 0.4
    q0[9] = 5.0e-8
    q0 = q0.astype(dtype)
    q1 = q0.copy()
    q1[0, :2] += dtype(2.0e-4)
    q1[0, 5] -= dtype(3.0e-4)
    q1[1, 5] += dtype(1.0e-4)
    q1[8, 3] += dtype(0.1)
    return q0, q1


def _judge(rates, q0, q1, rtol):
    q0, q1 = q0.astype(np.float64), q1.astype(np.float64)
    dry_share = 1.0 - q0[0]
    for n, key in enumerate(NAMES):
        got = np.asarray(rates[key], np.float64) * DT
        want = (q1[n] - q0[n]) if key == "dtke_edmf" else (q1[n] - q0[n]) / dry_share
        assert np.abs(got - want).max() <= rtol * max(np.abs(want).max(), 1e-300), key
        still = q1[n] == q0[n]
        assert not got[still].any(), f"{key}: a tracer the group did not change was changed"
    water = sum(np.asarray(rates[k], np.float64) for k in NAMES[:6]) * DT * dry_share
    moved = (q1[:6] - q0[:6]).sum(0)
    assert np.abs(water - moved).max() <= rtol * np.abs(moved).max()


def test_the_binary64_hand_over_keeps_the_groups_water():
    q0, q1 = _group_result(np.float64)
    zero = np.zeros(q0.shape[1:])
    f = {"physics_timestep_initial_tracer_concentration": q0, "tracer_concentration": q1, "_mpas_exner": zero + 1.0}
    for a, b in (("air_temperature", "physics_timestep_initial_air_temperature"),
                 ("x_wind", "physics_timestep_initial_x_wind"), ("y_wind", "physics_timestep_initial_y_wind")):
        f[a] = f[b] = zero
    got = GS.tendencies(GS.GfsState(fields=f, present=GS.TRACERS, dtype=np.float64), DT)
    _judge({("dtke_edmf" if k == "dsgs_tke" else k): v for k, v in got.items()}, q0, q1, 1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("entry", ["gfs_tend_unpack_f32", "gfs_tend_unpack_box_f32"])
def test_the_forecasts_binary32_kernels_keep_the_groups_water(entry):
    cp = pytest.importorskip("cupy")
    from woof.core import gfs_v17_fast_graph as G
    from woof.core import gfs_v17_pool_f32 as P
    q0, q1 = _group_result(np.float32)
    nlev, ncol = q0.shape[1:]
    plane = nlev * ncol
    mod = cp.RawModule(code=P._build_host_kernels_src(fast_fwd=True), options=("-std=c++14",))
    zero, one = cp.zeros((nlev, ncol), cp.float32), cp.ones((nlev, ncol), cp.float32)
    d0, d1 = cp.asarray(q0), cp.asarray(q1)
    out = {k: cp.full((nlev, ncol), cp.nan, cp.float32) for k in ("dtheta", "du", "dv") + NAMES}
    pairs = (zero, zero, zero, zero, d1, d0) + tuple(out.values())
    if entry.endswith("box_f32"):
        rec = np.zeros(1, G.STEP_PARAMS_DTYPE)
        rec["rdt"] = 1.0 / DT
        rec["atm_ptrs"][0, 3] = one.data.ptr
        args = (np.int64(plane), cp.asarray(rec.view(np.uint8)), zero, zero) + pairs
    else:
        args = (np.int64(plane), np.float32(1.0 / DT), zero, zero, one) + pairs
    mod.get_function(entry)(((plane + 255) // 256,), (256,), args)
    _judge({k: cp.asnumpy(v) for k, v in out.items()}, q0, q1, 2e-6)
