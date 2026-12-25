"""The ozone start's layer pressure is the model's own."""
import numpy as np

from woof.hex import ozone_start


def test_layer_pressure_is_the_models_own():
    """Build theta and rho from a known pressure and temperature with MPAS's constants (cp = 7/2 rgas), send them
    through; cp 1003 / cv 716 placed the ozone 0.14 % low in pressure at 100 hPa and 0.27 % at 10 hPa."""
    p = np.array([95000.0, 50000.0, 10000.0, 1000.0, 10.0])
    t = np.array([290.0, 253.0, 205.0, 227.0, 235.0])
    qv = np.array([0.012, 0.002, 3.0e-6, 3.0e-6, 3.0e-6])
    theta = t * (1.0e5 / p) ** (2.0 / 7.0)
    rho = p / (287.0 * t * (1.0 + 461.6 / 287.0 * qv))
    np.testing.assert_allclose(ozone_start.layer_pressure(np, theta, rho, qv), p, rtol=1.0e-9)
