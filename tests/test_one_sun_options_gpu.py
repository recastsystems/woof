"""FLG and the solar diagnostics light the model with the sun the run chose.

Both kept a sun of their own under every ``solar_generation``: FLG WRF's circular
orbit with no equation of time (its flux up to 16 minutes from the sun of the slope,
the albedo and the land), and ``solar_diagnostics = 1`` WRF 4.6.1's, which it writes
into the model's own COSZEN at every step, where the land surface reads it.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
WHEN = datetime(2026, 11, 3, 14, 30)


def _sun(lat, lon, generation, minutes):
    import cupy as cp
    from woof.core.solar import geometry_at
    ds, cosz, _ = geometry_at(WHEN, np.float32(lat), np.float32(lon), generation=generation,
                              hour_offset_seconds=30.0 * minutes)
    return float(ds[1]), cp.asnumpy(cosz).reshape(-1)


@pytest.mark.parametrize("generation", ["almanac", "wrf_480"])
def test_the_solar_diagnostics_leave_the_chosen_sun_in_coszen(generation, monkeypatch):
    import cupy as cp
    import woof.core.solar_diagnostics as solar
    import test_solar_diagnostics_kessler_gpu as kessler
    cfg = kessler._kessler_cfg(solar_generation=generation)
    state, atmosphere = kessler._cloudy_kessler_state(cfg)
    state.physics.native_diagnostic_epoch = WHEN - timedelta(hours=6)
    state.elapsed_seconds = 6 * 3600.0
    state.physics.fields["coszen"] = cp.zeros((cfg.ny, cfg.nx), cp.float32)
    solar.prepare(state, cfg, atmosphere)
    _, want = _sun([38.0], [-97.0], generation, cfg.radt if cfg.radt > 0 else cfg.radt_minutes)
    assert 0.1 < want[0] < 0.3
    np.testing.assert_allclose(cp.asnumpy(state.physics.fields["coszen"]), want[0], atol=2e-6)


def test_flg_takes_the_almanacs_sun():
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere
    from test_restart import _physics_state
    state, cfg, driver = _physics_state(cp, mp_physics=6, cu_physics=0, ra_physics=0,
                                        ra_lw_physics=7, ra_sw_physics=7, ztop=16000.0,
                                        solar_generation="almanac")
    adapter = driver.radiation_callable
    adapter.start_time = WHEN
    adapter.latitude_deg.fill(38.0)
    adapter.longitude_deg.fill(-97.0)
    state.elapsed_seconds = 0.0
    result = adapter(atmosphere=_prepare_atmosphere(state), fields=driver.fields, state=state, cfg=cfg)
    solcon, want = _sun([38.0], [-97.0], "almanac", cfg.radt if cfg.radt > 0 else cfg.radt_minutes)
    np.testing.assert_allclose(cp.asnumpy(adapter.inputs["coszen"]), want[0], atol=2e-6)
    np.testing.assert_allclose(cp.asnumpy(result.coszen), want[0], atol=2e-6)
    assert float(adapter.inputs["solar_constant"][0]) == pytest.approx(solcon, rel=1e-6)
