"""Solar diagnostics on a Kessler state (``mp_physics = 1``, ``solar_diagnostics = 1``).

A Kessler state carries only qv, qc and qr (``DomainState`` allocates no ice
or snow), and ``solar_diagnostics.prepare`` read ``state.qi`` directly, so the
first physics call stopped with ``AttributeError``.  WRF's ``solar_diag``
(phys/module_diag_solar.F) takes ice and snow only under ``f_qi`` / ``f_qs``;
here the absent species are zero, the fallback the code already intended and
the one ``update`` already used.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu


def _kessler_cfg(**extra):
    from woof.config import RunConfig
    return RunConfig(nx=12, ny=10, nz=30, dx=3000.0, dy=3000.0,
                     ztop=16000.0, dt=15.0, run_seconds=0.0, moist=True,
                     mp_physics=1, solar_diagnostics=1, **extra)


def _cloudy_kessler_state(cfg):
    import cupy as cp
    from woof.core.solar_diagnostics import scratch_shapes
    from woof.core.state import DomainState

    state = DomainState(cfg)
    assert not hasattr(state, "qi") and not hasattr(state, "qs")
    for slot, shape in scratch_shapes(cfg).items():
        state.scratch(shape, slot)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    rng = np.random.default_rng(5)
    level = np.linspace(0.0, 1.0, nz)[:, None, None]
    temperature = (295.0 - 75.0 * level) * np.ones((nz, ny, nx))
    pressure = 1.0e5 * (1.0 - 0.85 * level) * np.ones((nz, ny, nx))
    state.p[...] = cp.asarray(pressure, dtype=cp.float32)
    state.alt[...] = cp.asarray(287.0 * temperature / pressure, dtype=cp.float32)
    state.qv[...] = cp.asarray(0.012 * (1.0 - level) * np.ones((nz, ny, nx)),
                               dtype=cp.float32)
    cloud = np.where(rng.random((nz, ny, nx)) < 0.4, 4.0e-4, 0.0)
    state.qc[...] = cp.asarray(cloud, dtype=cp.float32)
    state.qr[...] = cp.asarray(0.5 * cloud, dtype=cp.float32)
    height = 9.81 * 16000.0 * np.linspace(0.0, 1.0, nz + 1)
    if state.phb.ndim == 3:
        state.phb[...] = cp.asarray(np.broadcast_to(
            height[:, None, None], state.phb.shape), dtype=cp.float32)
    else:
        state.phb[...] = cp.asarray(height[:state.phb.shape[0]], dtype=cp.float32)
    n = nx * ny
    state.physics = SimpleNamespace(
        fields={},
        native_diagnostic_epoch=datetime(2026, 6, 21, 18),
        native_diagnostic_lat=cp.full(n, 38.0, dtype=cp.float32),
        native_diagnostic_lon=cp.full(n, -97.0, dtype=cp.float32))
    state.elapsed_seconds = 0.0
    atmosphere = {"temperature": cp.asarray(temperature, dtype=cp.float32)}
    return state, atmosphere


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("strict", [False, True], ids=["fast", "strict"])
def test_solar_prepare_takes_zero_ice_and_snow_on_a_kessler_state(
        monkeypatch, strict):
    import cupy as cp
    import woof.core.solar_diagnostics as solar

    monkeypatch.setattr(solar, "WRF_EXACT", strict)
    cfg = _kessler_cfg()
    state, atmosphere = _cloudy_kessler_state(cfg)
    solar.prepare(state, cfg, atmosphere)
    cp.cuda.runtime.deviceSynchronize()
    kessler = {slot: cp.asnumpy(state.existing_scratch(slot)).copy()
               for slot in solar.scratch_shapes(cfg)}

    # The same state with ice and snow carriers that hold zero.
    for slot in solar.scratch_shapes(cfg):
        state.existing_scratch(slot)[...] = 0.0
    state.qi = cp.zeros_like(state.qc)
    state.qs = cp.zeros_like(state.qc)
    solar.prepare(state, cfg, atmosphere)
    cp.cuda.runtime.deviceSynchronize()
    for slot in solar.scratch_shapes(cfg):
        np.testing.assert_array_equal(
            kessler[slot], cp.asnumpy(state.existing_scratch(slot)),
            err_msg=slot)
    assert np.isfinite(kessler["solar_input_cldfrac3d"]).all()
    assert kessler["solar_input_cldfrac3d"].max() > 0.0   # the warm cloud
    assert not kessler["solar_input_qi_tot"].any()
