"""Item 125: a run with the 3-D ocean writes its upper-ocean diagnostics.

They used to be written only under WOOF_TC_OCEAN_DIAGNOSTICS=1, which no
run file or flag could set, so a tropical run with the ocean on left out
ocean heat content, the 26 C depth and the layer depths.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.io import history_layout
from woof.io.history_layout import live_state_history_fields

SIX = {"OCEAN_OHC26", "OCEAN_D26", "OCEAN_D26_CENSORED", "OCEAN_ILD",
       "OCEAN_MLD", "OCEAN_BARRIER_LAYER"}


def _ocean_state(xp, nz=30, ny=4, nx=5):
    depth = xp.asarray(np.broadcast_to(
        (np.arange(1, nz + 1, dtype=np.float32) * 5.0)[:, None, None],
        (nz, ny, nx)).copy())
    temperature = 302.0 - 0.1 * depth
    fields = {
        "om_tmp": temperature, "om_s": xp.full((nz, ny, nx), 35.0, xp.float32),
        "om_depth": depth,
        "om_density": 1022.0 + 0.02 * depth,
        "xland": xp.full((ny, nx), 2.0, xp.float32),
    }
    physics = SimpleNamespace(scheme_dispatch={"sf_ocean_physics": "pwp"},
                              fields=fields)
    return SimpleNamespace(physics=physics)


def test_the_history_plan_carries_the_six_fields_with_nothing_set(monkeypatch):
    monkeypatch.delenv("WOOF_TC_OCEAN_DIAGNOSTICS", raising=False)
    fields = live_state_history_fields(_ocean_state(np))
    assert SIX <= set(fields)
    assert tuple(fields["OCEAN_OHC26"].shape) == (4, 5)


def test_a_run_without_the_3d_ocean_writes_none(monkeypatch):
    state = _ocean_state(np)
    del state.physics.fields["om_tmp"]
    assert not SIX & set(live_state_history_fields(state))


def test_the_wrf_exact_history_carries_none(monkeypatch):
    from woof import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert not SIX & set(live_state_history_fields(_ocean_state(np)))


def test_a_live_ocean_frame_carries_the_six_computed_fields(monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    monkeypatch.delenv("WOOF_TC_OCEAN_DIAGNOSTICS", raising=False)
    fields = live_state_history_fields(_ocean_state(cp))
    assert SIX <= set(fields)
    ohc = cp.asnumpy(fields["OCEAN_OHC26"])
    assert ohc.shape == (4, 5) and np.all(np.isfinite(ohc)) and np.all(ohc > 0)
