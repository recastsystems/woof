"""Rain the control adds enters the window with the drops the reflectivity operator reads it with. Runs without a card.

Breakage prevented: 0.19 of the right number of drops at 0.1 g/kg of new rain, 0.46 at 1 g/kg. Too few drops are too
large: they fell at 6.3 m/s where 4.3 is right and evaporated at half the rate."""
import inspect

import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar import distributed_4dvar, obs_and_b_gpu as O, synoptic_control  # noqa: E402

RHO, N0 = 1.1, 5.6e6


@pytest.fixture(autouse=True)
def _host(monkeypatch):
    monkeypatch.setattr(O, "cp", np)


def number(q_new, q_old, n_old, n0=N0):
    f = lambda a: np.atleast_1d(np.asarray(a, "f4"))
    n, slope = O.coupled_rain_number(f(q_new), f(q_old), f(n_old), f(n0), f(RHO))
    return n.astype("f8"), slope.astype("f8")


def spectrum(q, n0=N0):
    """Drops per kg of an exponential spectrum with intercept n0."""
    return n0 / (np.pi * 1000.0 * n0 / (RHO * q)) ** 0.25 / RHO


def test_new_rain_has_the_drops_of_the_spectrum():
    q = np.array([1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3])
    share = number(q, 0.0 * q, 0.0 * q)[0] / spectrum(q)
    assert np.all(share > 0.92) and np.all(share < 1.01), share


def test_the_forecasts_rain_keeps_its_drops():
    q, n = np.array([2.0e-5, 5.0e-4, 2.0e-3]), np.array([30.0, 200.0, 4000.0])
    np.testing.assert_allclose(number(q, q, n)[0], n, rtol=1e-6)
    np.testing.assert_allclose(number(0.5 * q[1:], q[1:], n[1:])[0], 0.5 * n[1:], rtol=0.03)       # half the rain, half the drops
    more = number(3.0 * q, q, n)[0]
    assert np.all(more > n)


def test_the_slope_is_the_functions_own():
    q0 = np.array([0.0, 0.0, 0.0, 5.0e-4, 5.0e-4, 2.0e-3])
    q = np.array([1.0e-5, 1.0e-4, 1.0e-3, 8.0e-4, 2.0e-4, 2.5e-3])
    n0 = np.where(q0 > 0, 300.0, 0.0)
    h = 0.01 * q
    slope = (number(q + h, q0, n0)[0] - number(q - h, q0, n0)[0]) / (2.0 * h)
    np.testing.assert_allclose(number(q, q0, n0)[1], slope, rtol=2e-3)
    assert np.all(np.isfinite(number(np.zeros(3), np.zeros(3), np.zeros(3))[1]))


@pytest.mark.parametrize("owner", [O.ControlToMpasTransform, synoptic_control.SynopticPlusConvControlTransform,
                                   distributed_4dvar.DistributedInnerPhysicsControlTransform])
def test_every_copy_of_the_control_uses_it(owner):
    assert "nr_new, dnr_dqr = coupled_rain_number(" in inspect.getsource(owner.forward)
