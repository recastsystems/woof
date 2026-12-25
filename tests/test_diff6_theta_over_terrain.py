"""The sixth-order filter differences theta - 300 K, as WRF's does, not theta minus a base state that follows the ground.

WRF hands ``sixth_order_diffusion`` its ``t`` (theta - 300) along model
surfaces.  Fast numerics carries ``thp``, theta minus the base state, and over
terrain the base differs from column to column.  The mirror
``woof.verify.npref.np_diff6`` is WRF's filter in binary64.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.wrf_exact import ENABLED

pytestmark = pytest.mark.gpu


def _hill(slopeopt=1):
    import cupy as cp

    from woof.core.dycore import _PROGNOSTICS
    from woof.verify.npref import random_acoustic_state

    state, cfg = random_acoustic_state(seed=11, nz=8, ny=14, nx=16, hybrid_opt=2, hill_height=800.0)
    cfg = dataclasses.replace(cfg, diff_6th_opt=2, diff_6th_factor=0.12, diff_6th_slopeopt=slopeopt)
    for name in _PROGNOSTICS:
        getattr(state, name + "0")[...] = getattr(state, name)
    # The fixture's base is one number a level; the real one follows the ground, about 3.5 K a km.
    state.thb += cp.float32(0.0035 / 9.81) * state.phb[:1]
    return state, cfg


def _mirror(state, cfg, theta):
    import cupy as cp

    from woof.verify.npref import np_diff6

    host = {n: cp.asnumpy(getattr(state, n)).astype(np.float64)
            for n in ("mup0", "mub2d", "c1h", "c2h", "phb", "msfu", "msfv")}
    return np_diff6(theta, host["mub2d"] + host["mup0"], host["c1h"], host["c2h"], cfg.diff_6th_factor, cfg.dt,
                    cfg.diff_6th_opt, stagger="", phb=host["phb"], msfu=host["msfu"], msfv=host["msfv"],
                    slopeopt=cfg.diff_6th_slopeopt, thresh=cfg.diff_6th_thresh, dx=cfg.dx, dy=cfg.dy)


@requires_gpu
@pytest.mark.skipif(ENABLED, reason="strict carries theta - 300 K itself")
@pytest.mark.parametrize("slopeopt", (0, 1))
def test_the_step_filters_theta_less_300_over_a_hill(slopeopt):
    import cupy as cp

    from woof.core.dycore import prepare_fixed_tendencies

    state, cfg = _hill(slopeopt)
    departure = cp.asnumpy(state.thp0).astype(np.float64)
    theta = departure + cp.asnumpy(state.thb).astype(np.float64) - 300.0
    want, old = _mirror(state, cfg, theta), _mirror(state, cfg, departure)
    prepare_fixed_tendencies(state, cfg)
    msf = cp.asnumpy(state.msft).astype(np.float64) if state.has_msf else 1.0
    got = cp.asnumpy(state.scratch(state.thp.shape, "smag_rth")).astype(np.float64) * msf
    scale = np.abs(want).max()
    assert np.abs(want - old).max() > 0.02 * scale          # the two temperatures give different heating here
    # binary32 against the binary64 mirror; the limiter may switch at a point where a difference rounds to nothing.
    assert (np.abs(got - want) > 1e-4 * scale).mean() < 0.005
    np.testing.assert_array_equal(cp.asnumpy(state.thp0), departure.astype(np.float32))


@requires_gpu
@pytest.mark.skipif(ENABLED, reason="strict carries theta - 300 K itself")
def test_flat_ground_keeps_its_words():
    import cupy as cp

    from woof.core import dycore

    departure = cp.ones((4, 5, 6), cp.float32)
    state = SimpleNamespace(thb=cp.linspace(290.0, 320.0, 4, dtype=cp.float32))
    assert dycore._diff6_theta_field(state, departure) is departure
