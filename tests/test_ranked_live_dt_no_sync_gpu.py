"""A split run's step after an adaptive dt change is issued without stopping the cards.

``RankedRun.sweep`` synchronized every card before applying a changed live
config.  An adaptive clock changes dt almost every step, so every such step
waited for every card, its halo exchange included, before it was issued; a
fixed clock never took the sync at all.  It is gone.

THE BREAKAGES THIS PINS: the sync coming back (counted here), and a dt change
without it reading anything stale.  The second is the identity half:
``tilestream.ranks_gate.integrate`` halves dt at mid-run and refuses unless
every ranked carrier, the scalars and the canonical digest equal the one-card
run's (also run by tests/test_ranked_located_refresh_gpu.py).
"""
from dataclasses import replace

import pytest

pytestmark = pytest.mark.gpu


def test_a_changed_dt_issues_the_next_step_without_a_device_sync(monkeypatch):
    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks import RankedRun
    from tilestream.ranks_gate import config, fixture, make_ranked

    cfg = config(96, 80, 12, rung="lean")
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    syncs = []
    original = RankedRun.sync_all

    def sync_all(self):
        syncs.append(self.cfg.dt)
        return original(self)

    assert {int(tile.thp.device.id) for tile in run.tiles} == {cp.cuda.Device(0).id}
    try:
        streamed(None, cfg)
        monkeypatch.setattr(RankedRun, "sync_all", sync_all)
        for dt in (0.9, 0.8, 0.85):
            streamed(None, replace(cfg, dt=dt))
            assert run.cfg.dt == dt and all(sub.dt == dt for sub in run.sub_cfgs)
    finally:
        monkeypatch.setattr(RankedRun, "sync_all", original)
        run.close()
    assert syncs == [], f"{len(syncs)} device syncs in 3 dt changes"


def test_a_structural_live_change_still_drains_and_is_refused(monkeypatch):
    """The other half of the sweep's guard (tilestream.ranks._clock_only_change): a live
    config that changes anything besides the clock still drains every card, and the ranks
    refuse it by name.  The breakage this prevents: the sweep treating every live change as a
    clock change."""
    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks import RankedRun, RankedRunError
    from tilestream.ranks_gate import config, fixture, make_ranked

    cfg = config(96, 80, 12, rung="lean")
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run
    syncs = []
    original = RankedRun.sync_all

    def sync_all(self):
        syncs.append(1)
        return original(self)

    try:
        streamed(None, cfg)
        monkeypatch.setattr(RankedRun, "sync_all", sync_all)
        with pytest.raises(RankedRunError, match="cannot change"):
            run.sweep(1, live_config=replace(cfg, epssm=0.2))
    finally:
        monkeypatch.setattr(RankedRun, "sync_all", original)
        run.close()
    assert syncs, "a structural live change was swapped in without draining the cards"
    assert cp.cuda.Device(0).id == 0


def test_two_ranks_across_a_dt_change_match_the_resident_run():
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    from tilestream.ranks_gate import config, integrate

    result = integrate(config(96, 80, 12, rung="lean"), grid=(1, 2), mode="threads",
                       nsteps=8, devices=[0])
    assert result["completed_steps"] == 8
