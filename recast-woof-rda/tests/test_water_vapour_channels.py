"""The clear-sky water vapour channels and the lightning layer look at the right heights, and their transposes are exact.

Until 22 Dec 2026 both used fixed level numbers of another mesh. On the 59-level mesh they were 373-596, 628-814 and
835-931 hPa for the 6.2, 6.9 and 7.3 um channels, and 0.9 to 4.0 km for the lightning. Against 4,426 clear GOES-19 pixels of
19 and 21 Dec 2026 the 6.9 um channel's correlation was 0.76 and 0.85 and its mean 34 to 40 K off; now 0.98 and 0.97, 0.3 K."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof_rda.engines.fourdvar.all7_obs_operators_gpu import WV_CHANNELS, goes_longitude, mixed_phase_weights, wv_brightness, wv_path


def _standard_column(levels=120, top=30000.0):
    """US Standard Atmosphere 1976 to 20 km with its mean vapour (5.9 g/m3 at the ground, 2 km scale height)."""
    z = (np.arange(levels) + 0.5) * top / levels
    t = np.where(z < 11000.0, 288.15 - 0.0065 * z, np.where(z < 20000.0, 216.65, 216.65 + 0.001 * (z - 20000.0)))
    p = np.where(z < 11000.0, 101325.0 * (1.0 - 0.0065 * z / 288.15) ** 5.2559, 22632.0 * np.exp(-(z - 11000.0) / 6341.6))
    rho = p / (287.0 * t)
    q = np.maximum(5.9e-3 * np.exp(-z / 2000.0), 3e-6 * rho) / rho
    return z, t[:, None], q[:, None], rho[:, None], p[:, None], np.full((levels, 1), top / levels)


@pytest.mark.parametrize("name,lo,hi", [("c08", 350.0, 420.0), ("c09", 430.0, 510.0), ("c10", 570.0, 680.0)])
def test_each_channel_sees_its_own_layer(name, lo, hi):
    """A line-by-line calculation of a standard column has 381, 467 and 611 hPa. With one absorption strength a channel
    (WOOF-RDA 1.2.11) this column gave 315, 410 and 506: the 7.3 um channel looked about 110 hPa too high."""
    z, t, q, rho, p, path = _standard_column()
    tb, back = wv_brightness(name, t, q, rho, p, path)
    of_temperature = back(np.ones(1))[0][:, 0]
    assert abs(of_temperature.sum() - 1.0) < 0.2                       # a column 1 K warmer is 1 K brighter
    centre = (of_temperature * p[:, 0]).sum() / of_temperature.sum() / 100.0
    assert lo < centre < hi, centre
    assert wv_brightness(name, t, 1.2 * q, rho, p, path)[0] < tb        # more vapour, higher and colder


@pytest.mark.parametrize("name", list(WV_CHANNELS))
def test_transpose_matches_differences(name):
    rng = np.random.default_rng(3)
    _, t, q, rho, p, path = _standard_column(59)
    x = [a * (1.0 + 0.02 * rng.normal(size=(59, 7))) for a in (t, q, rho, p)]
    path = np.repeat(path, 7, axis=1)
    seed = rng.normal(size=7)
    back = wv_brightness(name, *x, path)[1](seed)
    for i, scale in enumerate((1e-4, 1e-5, 1e-5, 1e-5)):
        d = rng.normal(size=x[i].shape) * x[i] * scale
        up, down = ([a + s * d if j == i else a for j, a in enumerate(x)] for s in (1, -1))
        fd = 0.5 * float(((wv_brightness(name, *up, path)[0] - wv_brightness(name, *down, path)[0]) * seed).sum())
        np.testing.assert_allclose(float((back[i] * d).sum()), fd, rtol=2e-6)


def test_line_of_sight_and_satellite():
    mid = np.array([[100.0, 350.0, 750.0]])
    geom = NS(z_mid_np=mid + 500.0, z_agl_np=mid, lat_deg=np.array([0.0]), lon_deg=np.array([-75.2]))
    np.testing.assert_allclose(wv_path(geom, np.array([0]), -75.2)[:, 0], [200.0, 300.0, 500.0], rtol=1e-6)    # overhead
    geom.lat_deg, geom.lon_deg = np.array([35.0]), np.array([-85.0])
    np.testing.assert_allclose(wv_path(geom, np.array([0]), -75.2)[1, 0], 300.0 / np.cos(np.radians(42.1)), rtol=0.01)
    assert goes_longitude("goes19_abi_20261219.npz", -85.0) == -75.2
    assert goes_longitude("goes18_abi_20261219.npz", -100.0) == -137.0


def test_lightning_pulls_the_layer_where_graupel_charges():
    z, t, *_ = _standard_column(59, 20000.0)
    summer, warm = t + 12.0, np.full((59, 1), 290.0)
    warm[40, 0] = 262.9 - 9.0
    w = mixed_phase_weights(np.concatenate([t, summer, warm], axis=1))
    np.testing.assert_allclose(w.sum(axis=0), 1.0, rtol=1e-6)
    np.testing.assert_allclose(w.T[:2] @ z, [5400.0, 7250.0], atol=200.0)         # was 0.9 to 4.0 km on the 59-level mesh
    assert np.flatnonzero(w[:, 2]).tolist() == [40]


def test_the_satellite_is_read_from_noaas_own_name_too():
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import goes_longitude

    noaa = "goes_abi_OR_ABI-L2-CMIPC-M6C08_G%d_s20263540431171.npz"
    assert goes_longitude(noaa % 18, -100.0) == goes_longitude("goes18_abi_20261220.npz", -100.0) == -137.0
    assert goes_longitude(noaa % 19, -110.0) == goes_longitude("goes19_abi_20261220.npz", -110.0) == -75.2
    assert goes_longitude("goes_abi_20261220.npz", -110.0) == -137.0
