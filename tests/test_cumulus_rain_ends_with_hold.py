"""A Kain-Fritsch event rains for as long as it takes water out of its column, and no longer.

THE BREAKAGE THIS PREVENTS (2026-12-21): the scheme gives an event NIC steps and RAINCV*NIC of rain
(module_cu_kfeta.F:2508).  WRF, and this engine after it, cleared the event's tendencies after NIC steps and let its rain
rate fall on until the scheme's next call: an event of 23 steps of 20 s at 4 km, called every 15, rained for 30."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("key,steps", [(True, (23, 30, 7)), (False, (30, 30, 15))])
def test_the_rain_falls_for_the_steps_of_the_event(monkeypatch, key, steps, fused):
    cp = pytest.importorskip("cupy")
    from woof.core import cumulus_clock
    from _run_config_fake import run_config_fake
    from test_cumulus_clock_fused import _COUPLED, _RATES, _driver

    dt, every, held = 20.0, 15, np.array([[23.0, 30.0, 7.0]], np.float32)
    if not fused:
        monkeypatch.setattr(cumulus_clock, "device_arrays", lambda *a: False)
    ones = {name: np.ones((4, 1, 3), np.float32) for name in _RATES + _COUPLED}
    zero = {name: np.zeros((1, 3), np.float32) for name in ("rainc", "rainbl", "raincv")}
    driver = _driver(cp, np.full((1, 3), 1.0e-3, np.float32), held * np.float32(dt), zero, ones, land=True, coupled=())
    driver.cu_raincv = driver.cu_pratec * np.float32(dt)
    cfg = run_config_fake(dt=dt, clock_dt=0.0, cu_physics=1, cudt_minutes=5.0, cumulus_rain_ends_with_hold=key)
    taken, bucket = np.zeros(3), np.zeros(3)
    for step in range(30):                                                # two calls' worth
        if step % every == 0:                                             # the scheme's call resets an ended event
            ended = driver.cu_nca < 0.5 * dt
            driver.cu_pratec[ended] = 0.0
        taken += cp.asnumpy(driver.cu_rates["rqvcuten"])[0, 0]
        driver._advance_cumulus_clock(SimpleNamespace(elapsed_seconds=step * dt), cfg)
        bucket += cp.asnumpy(driver.cu_raincv)[0]                         # PREC_ACC_C, the climate means and AFWA read it here
    np.testing.assert_array_equal(taken, held[0])
    np.testing.assert_allclose(cp.asnumpy(driver.rainc)[0] / (1.0e-3 * dt), steps, rtol=1e-5)
    np.testing.assert_allclose(cp.asnumpy(driver._pending_rainbl)[0] / (1.0e-3 * dt), steps, rtol=1e-5)
    if key:
        np.testing.assert_allclose(bucket, cp.asnumpy(driver.rainc)[0], rtol=1e-5)
