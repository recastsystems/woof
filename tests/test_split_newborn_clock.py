"""A split domain that starts after the run numbers its steps from its own start.

WRF's ITIMESTEP is 1 on a nest's first step, whenever that is.  The model
loop gave every slab of a split nest the model time and not the time the nest
was born, so a nest born at 300 s with a 5 s step took its first step for
step 61: radiation was not due, the surface and boundary-layer start
branches were skipped, and every cell left the one-card forecast within the
nest's first minute (up to 0.30 K).
"""
from __future__ import annotations

from types import SimpleNamespace


def test_the_model_loop_hands_a_streamed_newborn_its_start_time(monkeypatch):
    """The real walk and executor: the parent started with the run, the nest
    was born at 120 s, and each domain's carriers say so."""
    import numpy as np
    from woof.core.spawn_runner import SpawnRunner
    from woof.runtime import walk_spawn_legs
    from test_spawn_runner import _CountingCoupler, _CountingPreparer
    from test_spawn_streaming import _FakeStreamed, _case, _model_for

    monkeypatch.setattr("woof.core.dycore.step", lambda *_a, **_k: None)
    dexp = _case()
    runner = SpawnRunner.from_experiment(
        dexp, on_child_built=_CountingPreparer(), array_module=np)
    model = _model_for(dexp, runner)
    parent, born = _FakeStreamed(1), {}

    def factory(grid_id, node):
        born[int(grid_id)] = _FakeStreamed(grid_id)
        return born[int(grid_id)]

    walk_spawn_legs(model, dexp, None, spawn_runner=runner, writers=None,
                    lbc_interval_s=None, coupler_factory=_CountingCoupler,
                    spawned_stepper_factory=factory, validate_state=False,
                    steppers={1: parent})
    birth = runner.birth_times[2]
    assert birth == 120.0
    assert parent.scalars["domain_start_offset"] == 0.0
    assert born[2].scalars["domain_start_offset"] == birth


def test_the_start_time_reaches_every_slab_and_its_step_count():
    """Through the rank's own clock onto the state physics reads it from."""
    from woof.core.streaming import StreamedDomain
    from tilestream import physics_inventory
    from tilestream.ranks import RankedRun

    run = RankedRun.__new__(RankedRun)
    run._clock = {"elapsed_seconds": 300.0}
    domain = StreamedDomain.__new__(StreamedDomain)
    domain._run, domain.ranked = run, True
    domain.scalars = {"elapsed_seconds": 300.0}
    domain.impose_clock(300.0, start_offset=300.0)
    slab = SimpleNamespace(elapsed_seconds=0.0)
    physics_inventory.set_carrier_scalars(slab, run._clock)
    assert (slab.elapsed_seconds, slab.domain_start_offset) == (300.0, 300.0)
    # A caller with no start time to give leaves the slab's alone.
    run._clock = {"elapsed_seconds": 305.0}
    physics_inventory.set_carrier_scalars(slab, run._clock)
    assert (slab.elapsed_seconds, slab.domain_start_offset) == (305.0, 300.0)
