"""A nest born split over two slabs steps byte for byte as on one card.

The CPU half of this seam, and what went wrong, is in
tests/test_split_newborn_clock.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu


def _born_nest(monkeypatch, *, split, adaptive=False, drop_start=False):
    """One-way tree, real physics: d02 born at 24 s, then 6 parent steps."""
    import gc
    from dataclasses import replace

    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from woof.core.nest import NestCoupler
    from woof.core.nest_spawn import SpawnConfig
    from woof.core.spawn_runner import SpawnRunner
    from woof.ingest.lateral_bc import bind_lateral_boundary_clock
    from woof.runtime import walk_spawn_legs
    from tilestream import driver, gather, physics_inventory
    from tilestream import test_moving_nest as moving
    from tilestream import test_nest_executor as executor

    monkeypatch.setattr(executor, "I_PARENT_START", 41)
    monkeypatch.setattr(executor, "J_PARENT_START", 41)
    monkeypatch.setattr(executor, "PARENT_DT", 6.)
    steps = 10
    cfg = moving.parent_cfg(nx=96, ny=96, nz=24, dt=6., run_seconds=steps * 6.,
                            radt_minutes=.5, cudt_minutes=.5,
                            **(dict(use_adaptive_time_step=True, max_step_increase_pct=5,
                                    min_time_step=3, max_time_step=12) if adaptive else {}))
    boundaries = moving.domain_boundaries(cfg, seconds=21600.)
    state, geography = moving.build_parent(cfg, boundaries=boundaries)
    exp = executor.experiment(cfg, moving.child_cfg(cfg, nx=48, ny=48), steps=steps)
    exp = replace(exp, domains=(
        replace(exp.domains[0], history_interval_s=24.),
        replace(exp.domains[1], spawn=SpawnConfig(trigger="time", at_s=24.0))))

    class Preparer:
        def __init__(self):
            self.prepared_by_grid_id = {}

        def __call__(self, initialized, child_dc, parent_node):
            moving._preparer(initialized.state, child_dc, initialized.grid, moving.START_TIME)
            streaming.prime_lazy_carriers(initialized.state, child_dc.run)
            self.prepared_by_grid_id[int(child_dc.grid_id)] = SimpleNamespace(static_fields=None)

    runner = SpawnRunner.from_experiment(exp, on_child_built=Preparer())
    model = executor.assemble(runner.active, state, geography.grid)
    model._prepared_by_grid_id = {1: SimpleNamespace(static_fields=None)}
    bind_lateral_boundary_clock(model.root.state, model.root.clock)
    cards = tuple(range(min(2, cp.cuda.runtime.getDeviceCount())))
    options = DeviceOptions(count=2, grid=(1, 2), ids=(cards[0], cards[-1]))
    steppers = {}

    def split_newborn(grid_id, node):
        store = {}
        for name, value in streaming.streamed_store_inventory()(node.state).items():
            host = cp.asnumpy(value)
            store[name] = gather.pinned_empty(host.shape, host.dtype)
            store[name][...] = host
        bundle = SimpleNamespace(
            store=store, scalars=physics_inventory.carrier_scalars(node.state),
            geography=driver.geography_store(node.state, host=True),
            boundaries=None, template=node.state)
        owner = streaming.ranked_domain_builder(
            bundle, clock=node.clock, options=options, node=node,
            check_geography=False)(None, node.cfg.run,
                                   streaming.ranked_decision(node.cfg.run, options))
        owner._state = node.state
        node.state._streamed_domain = owner
        steppers[int(grid_id)] = owner
        return owner

    if drop_start:
        original = streaming.StreamedDomain.impose_clock
        monkeypatch.setattr(streaming.StreamedDomain, "impose_clock",
                            lambda self, seconds, **_k: original(self, seconds))
    try:
        walk_spawn_legs(
            model, exp, None, spawn_runner=runner, writers=None, lbc_interval_s=None,
            coupler_factory=lambda node, feedback=0: NestCoupler(node, feedback=feedback),
            spawned_stepper_factory=split_newborn if split else (lambda *_a: None),
            validate_state=True, pool_trim_per_period=False)
        assert runner.birth_times == {2: 24.0}
        nest = model.node(2)
        owner = steppers.get(2)
        _digest, fields = moving.carrier_digest(nest.state if owner is None else owner.store)
        return dict(fields=fields, calls=moving.cadence_census(model, steppers)["d02"])
    finally:
        for owner in steppers.values():
            owner.tiled_run.close()
        del model, state, steppers
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()


def test_a_nest_born_split_matches_the_same_nest_on_one_card(monkeypatch):
    def arm(**kwargs):
        with monkeypatch.context() as patch:
            return _born_nest(patch, **kwargs)

    whole = arm(split=False)
    split = arm(split=True)
    differing = sorted(key for key in whole["fields"].keys() | split["fields"].keys()
                       if whole["fields"].get(key) != split["fields"].get(key))
    assert not differing
    assert split["calls"] == whole["calls"] and whole["calls"]["radiation"] >= 2
    # Without the start time the slabs' first step is step 13 of the run, and
    # radiation runs on other steps than the nest's own 1 and 16.
    blind = arm(split=True, drop_start=True)
    assert blind["fields"] != whole["fields"]


def _differing(one, other):
    return sorted(key for key in one["fields"].keys() | other["fields"].keys()
                  if one["fields"].get(key) != other["fields"].get(key))


def test_a_nest_born_split_matches_it_under_the_adaptive_clock(monkeypatch):
    """The birth ends a leg, the parent's step goes on from where it was, and
    the nest's first step follows it: the same on one card and on two slabs."""
    with monkeypatch.context() as patch:
        whole = _born_nest(patch, split=False, adaptive=True)
    with monkeypatch.context() as patch:
        split = _born_nest(patch, split=True, adaptive=True)
    assert not _differing(whole, split)
    assert split["calls"] == whole["calls"] and whole["calls"]["radiation"] >= 2


@pytest.mark.parametrize("site", ["halo between stages", "window read"])
def test_new_seam_buffers_wait_for_the_blocks_they_were_given(monkeypatch, site):
    """The pool hands out a block that a queued kernel still has to write.

    That is safe for the next kernel on the same stream.  The first exchange
    between RK stages, and the first read of the nest's frame by FORCE, use
    their new buffers on other streams.  A split nest in a process that had
    already run a forecast then differed from one card at rounding level or
    stopped on an illegal memory access.  Here the late writer is made, so
    the order is tested and not the timing.
    """
    import cupy as cp
    from tilestream.stage_exchange import StageExchange
    from tilestream.window_batch import WindowBatch

    with monkeypatch.context() as patch:
        whole = _born_nest(patch, split=False)
    work = cp.ones((2048, 2048), dtype=cp.float32)
    product = cp.empty_like(work)
    given = []

    def from_blocks_still_being_written(build):
        def call(self, *args):
            block = cp.empty(64 * 2**20, dtype=cp.uint8)
            for _ in range(200):
                cp.matmul(work, work, out=product)
            block.fill(0)
            used = 0

            def malloc(size):
                nonlocal used
                start, used = used, used + (int(size) + 511) // 512 * 512
                assert used <= block.nbytes
                given.append(size)
                return cp.cuda.MemoryPointer(block.data.mem, start)

            with cp.cuda.using_allocator(malloc):
                return build(self, *args)
        return call

    with monkeypatch.context() as patch:
        owner, name = ((StageExchange, "_build") if site == "halo between stages"
                       else (WindowBatch, "__init__"))
        patch.setattr(owner, name, from_blocks_still_being_written(getattr(owner, name)))
        split = _born_nest(patch, split=True)
    assert given
    assert not _differing(whole, split)
