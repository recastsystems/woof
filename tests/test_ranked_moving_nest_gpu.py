"""A nest split over cards moves: its slabs are cut again at the new placement and the run goes on as unsplit."""
from copy import deepcopy
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _attach_ranks(model, grids):
    """The split grids as a prepared run holds them: a host store, a view of it as the state, slabs on the cards."""
    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from woof.core.nest import NestCoupler
    from woof.core.streamed_relocation import StreamedChildReconstruction
    from woof.prepared_domain_tree_forecast import _attach_ranked_tree_stepper
    from tilestream import driver, gather, physics_inventory

    cards = tuple(range(min(2, cp.cuda.runtime.getDeviceCount())))
    options = DeviceOptions(count=2, grid=(1, 2), ids=(cards[0], cards[-1]))
    owners = {}
    for node in model.walk_parent_first():
        gid = int(node.cfg.grid_id)
        if gid not in grids:
            continue
        whole = node.state
        streaming.prime_lazy_carriers(whole, node.cfg.run)
        store = {}
        for name, value in streaming.streamed_store_inventory()(whole).items():
            host = cp.asnumpy(value)
            store[name] = gather.pinned_empty(host.shape, host.dtype)
            store[name][...] = host
        bundle = SimpleNamespace(
            store=store, scalars=physics_inventory.carrier_scalars(whole),
            geography=driver.geography_store(whole, host=True),
            boundaries=getattr(whole, "lateral_boundaries", None) if gid == 1 else None, template=whole)
        node.state = StreamedChildReconstruction._facade(
            whole, node.cfg.run, store, bundle.geography, bundle.scalars,
            scratch_allocator=lambda shape, slot, dtype=None: cp.zeros(
                shape, dtype=np.float32 if dtype is None else dtype))
        node.state.lateral_boundaries = bundle.boundaries
        owners[gid] = _attach_ranked_tree_stepper(
            node, bundle, options, streaming.ranked_decision(node.cfg.run, options))
    if owners:
        child = model.node(2)
        child.coupler = NestCoupler(child, feedback=0)
    return owners


class _Follower:
    """Moves as told and keeps what it read of its parent, as a storm tracker reads it."""

    def __init__(self, moves):
        self.moves, self.seen = {at: (di, dj) for at, di, dj in moves}, []

    def __call__(self, parent_state, footprint, t, refinement=None):
        host = [np.asarray(value if isinstance(value, np.ndarray) else value.get())
                for value in (parent_state.w, parent_state.thp, parent_state.mup)]
        self.seen.append((float(t), [hashlib.sha256(value.tobytes()).hexdigest() for value in host]))
        return self.moves.get(float(t))


def _run(monkeypatch, split, moves, staging="host", roads=None):
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    from woof.core.model import execute_experiment
    from woof.core.relocation_runner import RelocationRunner
    from woof.core.streamed_relocation import wire_reconstruction_runner
    from woof.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from woof.experiment import RelocationConfig
    from woof.ingest.lateral_bc import bind_lateral_boundary_clock
    from woof.runtime import PreparedTreeRelocationChildPreparer
    from tilestream import test_nest_executor as executor
    from tilestream.physics_inventory import carrier_scalars

    monkeypatch.setattr(executor, "PARENT_DT", 6.)
    initialize, moved, parent, model = _real_window_case(
        monkeypatch, size=72, complete_statics=True, return_model=True, forecast_steps=5)
    child = model.node(2)
    first = initialize(child.cfg, parent)
    child.state, child.grid = first.state, first.grid
    model._prepared_by_grid_id = {2: SimpleNamespace(static_fields=first.static_fields)}
    preparer = PreparedTreeRelocationChildPreparer(
        exp=executor.experiment(parent.cfg.run, child.cfg.run, steps=5), model=model)
    preparer._rebuild_driver(first, child.cfg, parent, {})
    child.state.physics.microphysics_updates = 9
    prime_lazy_carriers(child.state, child.cfg.run)
    bind_lateral_boundary_clock(parent.state, parent.clock)
    owners = _attach_ranks(model, split)
    before = {gid: owner.tiled_run for gid, owner in owners.items()}
    follower = _Follower(moves)
    runner = wire_reconstruction_runner(RelocationRunner(
        config=RelocationConfig(enabled=True, grid_id=2), provider=follower,
        schedule=model.schedule, on_child_built=preparer, initializer=initialize,
        static_provenance=initialize.static_provenance, staging=staging))
    result = execute_experiment(model, steppers=owners, relocation_runner=runner, validate_state=True,
                                pool_trim_per_period=False)
    assert runner.moves_executed == len(moves)
    if roads is not None:
        roads.extend(row["staging"]["mode"] for row in runner.receipts
                     if isinstance(row.get("staging"), dict))
    if 2 in owners:
        assert before[2].closed and not owners[2].tiled_run.closed and owners[2].tiled_run.ranked
        assert child.state._streamed_domain is owners[2]
    if 1 in owners:
        assert owners[1].tiled_run is before[1]
    found = {}
    for gid in (1, 2):
        node = model.node(gid)
        if gid in owners:
            found[gid] = {key: np.array(value) for key, value in owners[gid].store.items()}
        else:
            prime_lazy_carriers(node.state, node.cfg.run)
            found[gid] = {key: cp.asnumpy(value) for key, value in streamed_store_inventory()(node.state).items()}
    scalars = deepcopy(owners[2].scalars if 2 in owners else carrier_scalars(child.state))
    placement = (int(child.cfg.i_parent_start), int(child.cfg.j_parent_start))
    for owner in owners.values():
        owner.tiled_run.close()
    return found, follower.seen, scalars, int(result.steps), int(child.coupler.force_count), placement


#: Seconds, and parent cells east and north: two overlapping moves, a hold, a move back.
MOVES = ((6., 0, 1), (12., 2, 0), (24., -1, 0))


@pytest.mark.parametrize("split", [(2,), (1, 2)], ids=["nest", "tree"])
def test_a_split_nest_follows_as_the_whole_one_does(monkeypatch, split):
    import gc

    whole = _run(monkeypatch, (), MOVES)
    gc.collect()
    cut = _run(monkeypatch, split, MOVES)
    # The follower's own reads come first: they are what decides a move.
    assert len({tuple(shas) for _, shas in whole[1]}) == len(whole[1]) > 3
    assert cut[1:] == whole[1:]
    for gid in (1, 2):
        assert set(cut[0][gid]) == set(whole[0][gid])
        for key, value in whole[0][gid].items():
            np.testing.assert_array_equal(cut[0][gid][key], value, err_msg=f"d{gid:02d} {key}")


def test_a_move_on_the_card_ends_where_the_move_through_host_memory_ends(monkeypatch):
    """A nest the card holds twice moves on the card (staging "auto") and steps on bitwise as host staging does."""
    import gc

    host_roads, card_roads = [], []
    host = _run(monkeypatch, (), MOVES, staging="host", roads=host_roads)
    gc.collect()
    card = _run(monkeypatch, (), MOVES, staging="auto", roads=card_roads)
    assert host_roads == ["host"] * len(MOVES) and card_roads == ["device"] * len(MOVES)
    assert card[1:] == host[1:]
    for gid in (1, 2):
        assert set(card[0][gid]) == set(host[0][gid])
        for key, value in host[0][gid].items():
            np.testing.assert_array_equal(card[0][gid][key], value, err_msg=f"d{gid:02d} {key}")
