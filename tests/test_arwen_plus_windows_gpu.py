"""WOOF-ArWen+'s fused step on one card's slab of a split domain, and on a tile of a streamed one.

THE BREAKAGE THIS PREVENTS: a fused kernel that reads further than the kernels it replaces, treats a window's inner
edge as the domain's, or keeps a word between launches.  Each window is stepped with a whole step's halo and only its
interior is kept, so a split or streamed forecast must be the one-card fused forecast word for word.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture(autouse=True)
def fused(monkeypatch):
    from woof import numerics
    from woof.core import arwen_plus_advection, dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    launch, taken = arwen_plus_advection.launch, []
    monkeypatch.setattr(arwen_plus_advection, "launch", lambda *a, **k: taken.append(launch(*a, **k)) or taken[-1])
    yield taken
    assert taken and all(taken), "the fused advection did not run in every window"


def _config():
    from tilestream.ranks_gate import config
    cfg = dataclasses.replace(config(nx=96, ny=80, nz=12, rung="mynn"), bl_mynn_version="gsd_41",
                              bl_mynn_mixscalars=0, ra_physics=0, ra_lw_physics=4, ra_sw_physics=4,
                              h_sca_adv_order=5, h_mom_adv_order=5, diff_opt=2)
    from woof.core import arwen_plus
    assert all(arwen_plus.holds(part, cfg) for part in arwen_plus.DYNAMICS)
    assert arwen_plus.holds("ARWEN_PLUS_LAND", cfg) and arwen_plus.holds("ARWEN_PLUS_RADIATION", cfg)
    return cfg


@pytest.mark.parametrize("grid", [(1, 2), (2, 2)])
def test_a_split_domain_is_the_one_card_domain(grid):
    from tilestream.ranks_gate import integrate
    integrate(_config(), grid=grid, mode="threads", nsteps=8, change_live=False)


def test_a_streamed_domain_is_the_one_card_domain():
    import cupy as cp
    from woof.core import dycore, streaming
    from woof.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream import harness
    from tilestream.ranks_gate import _clock, fixture
    cfg = _config()
    state, bundle = fixture(cfg)
    clocks = _clock(cfg), _clock(cfg)
    bind_lateral_boundary_clock(state, clocks[0])
    decision = streaming.StreamingDecision(True, "test", 32, 40, 2, harness.halo_radius(cfg))
    streamed = streaming.store_domain_builder(bundle, clock=clocks[1])(None, cfg, decision)
    for _ in range(6):
        for clock in clocks:
            clock.step_ticks = int(round(cfg.dt * clock.tick_den))
            clock.dt_fp32 = np.float32(cfg.dt)
            if clock.lbc_reset_due():
                clock.mark_force()
            clock.prepare_step()
        dycore.step(state, cfg)
        streamed(None, cfg)
        for clock in clocks:
            clock.advance()
    streamed.tiled_run.drain()
    cp.cuda.runtime.deviceSynchronize()
    got = streamed.tiled_run.store
    want = {name: cp.asnumpy(value) for name, value in streaming.streamed_store_inventory()(state).items()}
    assert all(np.isfinite(value).all() for value in want.values() if value.dtype.kind == "f")
    assert [name for name in want if want[name].tobytes() != got[name].tobytes()] == []


def test_a_tiles_price_counts_the_fused_work_planes(fused, monkeypatch):
    from tilestream.autoplan import footprint_for
    cfg = _config()
    on = footprint_for(cfg)
    monkeypatch.setenv("ARWEN_PLUS", "0")
    off = footprint_for(cfg)
    assert 50.0 < on.bytes_per_cell - off.bytes_per_cell < 70.0
    assert on.store_bytes_per_cell == off.store_bytes_per_cell
    fused.append(True)
