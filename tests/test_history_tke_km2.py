"""km_opt = 2's prognostic TKE reaches the history (it is WRF's tke_2, history name TKE).

3.0.11 wrote TKE only when the state carried km_opt = 5's ``gamu``, so a km_opt = 2 run (the LES TKE
closure, which allocates ``state.tke`` and integrates it every step) wrote no TKE at all.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from woof.io.history_layout import live_state_history_fields


def _state(**fields):
    return SimpleNamespace(**fields)


def test_km_opt_2_tke_is_in_the_history_inventory():
    tke = np.full((3, 4, 5), 0.25, np.float32)
    fields = live_state_history_fields(_state(tke=tke))
    assert fields["TKE"] is tke


def test_km_opt_5_still_writes_tke():
    tke = np.full((3, 4, 5), 0.5, np.float32)
    fields = live_state_history_fields(_state(tke=tke, gamu=np.zeros((4, 5), np.float32)))
    assert fields["TKE"] is tke


def test_no_tke_carrier_writes_no_tke():
    assert "TKE" not in live_state_history_fields(_state(tke=None))
    assert "TKE" not in live_state_history_fields(_state())


def test_a_real_km_opt_2_state_carries_tke_into_the_history():
    from woof.config import RunConfig
    from woof.core.state import DomainState

    cfg = RunConfig(nx=6, ny=5, nz=4, dx=100.0, dy=100.0, ztop=2000.0, dt=0.5,
                    run_seconds=0.0, km_opt=2, bl_pbl_physics=0, isfflx=0)
    state = DomainState(cfg, array_module=np)
    assert state.tke is not None and getattr(state, "gamu", None) is None
    fields = live_state_history_fields(state)
    assert "TKE" in fields and fields["TKE"].shape == (4, 5, 6)
    from woof.io.wrf_output_schema import REGISTRY_VAR_META
    assert REGISTRY_VAR_META["TKE"] == ("TURBULENCE KINETIC ENERGY", "m2 s-2")
