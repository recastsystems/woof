"""Trace rain in the analysis file has a drop number its amount can have (WOOF-RDA 1.2.5)."""
import numpy as np
import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fourdvar.obs_and_b_gpu import trace_rain_number  # noqa: E402


def _dbz(q, n, rho):
    """Rayleigh reflectivity of exponential rain."""
    lam = np.cbrt(np.pi * 1000.0 * n / q)
    return 10.0 * np.log10(720.0 * n * rho / lam ** 6 * 1.0e18)


def test_trace_rain_no_longer_looks_like_echo_and_real_rain_is_untouched():
    rho = np.full(5, 1.1)
    qr = np.array([2.0e-6, 5.0e-4, 2.0e-6, 0.0, 3.0e-5])
    nr = np.array([0.1, 50.0, 4.0e3, 0.0, 1.0], dtype=np.float32)   # the last: few large drops at a storm's edge
    out = trace_rain_number(qr, nr, rho)
    assert _dbz(qr[0], float(nr[0]), 1.1) > 15.0      # what the map showed over dry land
    assert _dbz(qr[0], float(out[0]), 1.1) < 0.0
    assert out[1] == nr[1]                            # rain of 0.5 g/kg keeps its analysed number
    assert out[2] == nr[2] and out[3] == 0.0 and out[4] == nr[4]   # sound spectra and dry points stay
    assert out.dtype == nr.dtype and (out >= nr).all()
