"""The torch path reads the surface pressure with the lapse inside the layer (WOOF-RDA 1.2.9).

THE BREAKAGE THIS PREVENTS: the torch path as first built (its runs of record, 18 Dec 2026) read the surface
pressure where the model's geopotential profile meets its orography with log pressure linear in height between the
levels either side. That leaves out the lapse inside the layer: 64.5 Pa low at 2,000 m, between the 850 and 700 hPa
levels, in a constant-lapse atmosphere. With WeatherNext 2 at 0.25 degree the stations above 1,500 m kept a surface-
pressure O-B bias of +71 Pa (2025-01-06 and 2023-03-31); with ERA5 as the background (2025-01-06 12Z) they had +54.6
Pa through that read, +5.7 Pa with ERA5's own surface pressure, and +14.4 Pa through the 1.2.9 read.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof_rda.engines.global_4dvar.gfs17_window_adapter import GRAVITY, R_D  # noqa: E402
from woof_rda.torch_model.grid_obs import surface_pressure  # noqa: E402

LEV = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50], float) * 100.0   # ground up
P0, T0, GAM = 101325.0, 288.15, 0.0065
GROUND = np.array([-150.0, 300.0, 1200.0, 1500.0, 2000.0, 2600.0, 3500.0, 4500.0, 5500.0])


def _read(h, t, zs):
    q = np.zeros_like(h)
    return surface_pressure(*(torch.as_tensor(a, dtype=torch.float64) for a in (h, t, q)), LEV,
                            torch.as_tensor(zs, dtype=torch.float64)).numpy()


def test_a_constant_lapse_atmosphere_is_read_within_a_pascal():
    """The standard atmosphere's lapse (6.5 K/km) with the module's own g and R: 1.2.8's read was 64.5 Pa low at 2 km."""
    z_of = lambda p: T0 / GAM * (1.0 - (p / P0) ** (R_D * GAM / GRAVITY))
    p_of = lambda z: P0 * (1.0 - GAM * z / T0) ** (GRAVITY / (R_D * GAM))
    h = np.repeat(z_of(LEV)[:, None], GROUND.size, 1)
    got = _read(h, T0 - GAM * h, GROUND)
    assert np.abs(got - p_of(GROUND)).max() < 1.0, (got - p_of(GROUND)).round(2)


def test_an_isothermal_atmosphere_is_read_exactly_between_levels():
    t, zs = 250.0, GROUND[1:]
    h = np.repeat((R_D * t / GRAVITY * np.log(P0 / LEV))[:, None], zs.size, 1)
    got = _read(h, np.full_like(h, t), zs)
    assert np.abs(got / (P0 * np.exp(-GRAVITY * zs / (R_D * t))) - 1.0).max() < 1e-12


def test_the_read_is_continuous_across_a_level():
    """Model profiles are not exactly hydrostatic: the read still moves smoothly as the ground crosses a level."""
    rng = np.random.default_rng(3)
    z_of = lambda p: T0 / GAM * (1.0 - (p / P0) ** (R_D * GAM / GRAVITY))
    h1 = z_of(LEV) + rng.normal(0.0, 15.0, LEV.size)
    t1 = T0 - GAM * z_of(LEV) + rng.normal(0.0, 2.0, LEV.size)
    for k in (1, 2, 3, 4):
        zs = np.array([h1[k] - 1e-6, h1[k], h1[k] + 1e-6])
        got = _read(np.repeat(h1[:, None], 3, 1), np.repeat(t1[:, None], 3, 1), zs)
        assert np.ptp(got) < 1e-3, (k, got)
