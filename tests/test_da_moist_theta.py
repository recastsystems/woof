"""Analysis increments and perturbations on a state that carries moist theta.

WHAT BREAKAGE THIS PREVENTS (gate law): ``woof run --wrfinput`` takes moist theta from a WRF 4 namelist.  The analysis
door added the bundle's dry theta and vapour increments to it as they were, so each g/kg of vapour added cooled the air
0.48 K; while an analysis was forced in, the physics' own theta rate lost its moist conversion; and a vapour
perturbation moved temperature.
"""
from copy import copy
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.constants import RVOVRD
from woof.da import analysis_door, iau
from woof.da.perturb import _on_dry_theta

RATIO = np.float32(RVOVRD)


def _state(moist, nz=4, ny=5, nx=6):
    rng = np.random.default_rng(11)
    f32 = lambda lo, hi, shape=(nz, ny, nx): rng.uniform(lo, hi, shape).astype(np.float32)
    theta, qv = f32(292, 312), f32(1e-3, 1.5e-2)
    thb = np.linspace(290, 310, nz, dtype=np.float32)
    state = SimpleNamespace(
        use_theta_m=moist, qv=qv, thb=thb, u=f32(0, 5, (nz, ny, nx + 1)), v=f32(0, 5, (nz, ny + 1, nx)),
        w=np.zeros((nz + 1, ny, nx), np.float32), php=np.zeros((nz + 1, ny, nx), np.float32),
        mup=f32(-50, 50, (ny, nx)), mub2d=np.full((ny, nx), 9.0e4, np.float32), c1h=np.ones(nz, np.float32),
        c2h=np.zeros(nz, np.float32), has_msf=False, elapsed_seconds=0.0)
    factor = np.float32(1) + RATIO * qv if moist else np.float32(1)
    state.thp = theta * factor - thb[:, None, None]

    def total_theta():
        full = state.thb[:, None, None] + state.thp
        return full / (np.float32(1) + RATIO * state.qv) if state.use_theta_m else full
    state.total_theta = total_theta
    return state, theta


def _increments(shape, seed=3):
    rng = np.random.default_rng(seed)
    return {"thp": rng.normal(0, 1.0, shape), "qv": rng.normal(0, 4e-3, shape)}


@pytest.mark.parametrize("names", [("thp", "qv"), ("qv",), ("thp",)])
@pytest.mark.parametrize("moist", [0, 1])
def test_an_increment_put_in_at_once_moves_dry_theta_by_the_analysis(moist, names):
    state, theta = _state(moist)
    increments = {n: v for n, v in _increments(theta.shape).items() if n in names}
    qv = np.maximum(state.qv + increments.get("qv", 0.0), 0.0)
    carried = analysis_door.carried_increments(increments, state)
    if not moist:
        assert carried == increments
    state.thp = (state.thp + carried.get("thp", 0.0)).astype(np.float32)
    state.qv = qv.astype(np.float32)
    np.testing.assert_allclose(state.total_theta(), theta + increments.get("thp", 0.0), atol=2e-4)


@pytest.mark.parametrize("moist", [0, 1])
def test_a_forced_window_lands_the_dry_increment(moist):
    state, theta = _state(moist)
    steps, dt = 60, 10.0
    increments = _increments(theta.shape)
    increments["qv"] = np.abs(increments["qv"])
    forcing = iau.IauForcing(state, [iau.IauNode(increments, iau.box_density(0.0, steps * dt), label="analysis")],
                             dry_theta=True)
    qv0, mass = state.qv.copy(), (state.mub2d + state.mup)[None]
    cfg = SimpleNamespace(dt=dt)
    for step in range(steps):
        state.elapsed_seconds = step * dt
        held = forcing.fold(state, cfg, None)
        state.thp = state.thp + held.slow["rth_t"] / mass * dt
        state.qv = state.qv + held.scalars["qv"] / mass * dt
    np.testing.assert_allclose(state.qv, qv0 + increments["qv"], atol=2e-6)
    np.testing.assert_allclose(state.total_theta(), theta + increments["thp"], atol=3e-3)


def test_the_physics_rate_converted_for_the_step_is_the_one_added():
    class Physics:
        rtheta, rqv = np.ones(3), np.ones(3)

        def add_to_slow(self, state):
            state.rth_t += self.rtheta

    held = Physics()
    step = copy(iau.IauStepTendencies(held, {"rth_t": np.full(3, 0.5)}, {}))
    step.rtheta = step.rtheta.copy()
    step.rtheta += 2.0
    state = SimpleNamespace(rth_t=np.zeros(3))
    step.add_to_slow(state)
    np.testing.assert_array_equal(state.rth_t, 3.5)
    np.testing.assert_array_equal(held.rtheta, 1.0)
    assert iau.IauStepTendencies(None, {}, {}).rtheta is None


def test_a_vapour_perturbation_leaves_dry_theta_and_untouched_cells_alone():
    state, theta = _state(1)
    before = state.thp.copy()

    @_on_dry_theta
    def add_vapour(inner):
        assert inner.use_theta_m == 0
        np.testing.assert_allclose(inner.thb[:, None, None] + inner.thp, theta, atol=1e-4)
        inner.qv[:, 1:-1, 1:-1] += np.float32(2e-3)
        return "receipt"

    assert add_vapour(state) == "receipt" and state.use_theta_m == 1
    np.testing.assert_allclose(state.total_theta(), theta, atol=2e-4)
    rim = np.ones(theta.shape, bool)
    rim[:, 1:-1, 1:-1] = False
    np.testing.assert_array_equal(state.thp[rim], before[rim])
