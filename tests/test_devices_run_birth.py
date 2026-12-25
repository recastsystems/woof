"""woof run: a time-triggered nest split across cards is built at its birth (CPU gates)."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core.devices import DEVICES_OFF, DeviceOptions, DevicesRefused

ROOT = Path(__file__).resolve().parents[1]


def _spawn_tree():
    from woof.core.nest_spawn import SpawnConfig
    from woof.experiment import load_experiment
    tree = load_experiment(ROOT / "configs" / "gfs_wrf_hierarchy_proof.toml")
    root, nest = tree.domains
    nest = replace(nest, spawn=SpawnConfig(trigger="time", at_s=600.0),
                   run=replace(nest.run, mp_physics=root.run.mp_physics))
    return replace(tree, domains=(root, nest), feedback=0,
                   devices=DeviceOptions(count=2, ids=(0, 1), domains=(2,)))


def test_run_admits_a_split_nest_that_is_born_mid_run(tmp_path):
    """Before: 'woof run cannot build ranked slabs at the birth of grid(s) [2]'."""
    from woof.core.devices_runtime import RuntimeRanks
    ranks = RuntimeRanks(_spawn_tree(), tmp_path)
    assert ranks.split_ids == (2,)
    assert ranks.spawn_split_ids == frozenset({2})
    assert ranks.progress_callback is None


def test_a_resume_builds_a_born_split_nest_on_its_cards_before_the_checkpoint_lands():
    """Before: both routes refused, 'cannot restore an already-born split nest (d02)', and the run started over."""
    from tests.test_nest_lifecycle_runtime import _peek, _restore_case, _spawn_block
    from woof.ingest.nest_spawn_init import spawn_child_from_parent
    from woof.runtime import restore_nest_lifecycle
    case, order = _restore_case(), []

    def on_its_cards(child_dc, parent_node, *, trigger_receipt, **kwargs):
        order.append(("slabs", int(child_dc.grid_id), trigger_receipt["trigger"]))
        return spawn_child_from_parent(child_dc, parent_node, **kwargs)

    def stepper(grid_id, node):
        assert case.model.node(grid_id) is node and node.coupler is not None
        order.append(("stepper", grid_id))

    case.runner.child_materializer = on_its_cards
    episodes = restore_nest_lifecycle(
        case.model, case.exp, _peek(_spawn_block()), spawn_runner=case.runner,
        lbc_interval_s=None, coupler_factory=case.coupler_factory, split_stepper=stepper)
    assert episodes == {2: 0}
    assert order == [("slabs", 2, "restart"), ("stepper", 2)]


def test_resident_parents_beside_a_split_nest_carry_no_split():
    """Before: replacing the tree with its resident grids kept domains = [2] and was refused."""
    tree = _spawn_tree()
    resident = tuple(dc for dc in tree.domains if dc.grid_id != 2)
    with pytest.raises(DevicesRefused, match="names grid"):
        replace(tree, domains=resident)
    assert replace(tree, domains=resident, devices=DEVICES_OFF).devices is DEVICES_OFF


def test_split_birth_is_published_as_a_work_sized_write(tmp_path, monkeypatch):
    """Before: the supervisor timed a minutes-long 200 m split birth as one model step and stopped it."""
    import woof.ingest.ranked_spawn as ranked_spawn
    from woof.core.devices_runtime import RuntimeRanks
    ranks = RuntimeRanks(_spawn_tree(), tmp_path)
    ranks.admission = {"grids": [{"grid_id": 2, "host_bytes": 3 * 2**30,
                                  "cards": [{"card": 0, "total_bytes": 2**30},
                                            {"card": 1, "total_bytes": 2**30}]}]}
    beats = []
    ranks.progress_callback = SimpleNamespace(
        writing=lambda phase, work_bytes=None: beats.append(("writing", phase, work_bytes)),
        written=lambda: beats.append(("written",)))
    preparer = SimpleNamespace()
    materialize = ranks.spawn_materializer(preparer)
    assert preparer.ranked_births == {}

    def fake(child_dc, parent_node, **kwargs):
        beats.append(("birth", int(child_dc.grid_id), kwargs["admission"]["grid_id"]))
        return {"child_result": None}
    monkeypatch.setattr(ranked_spawn, "materialize_ranked_spawn", fake)
    materialize(SimpleNamespace(grid_id=2), None, static_fields={}, on_child_built=preparer,
                blend_width=5, trigger_receipt={}, vertical=None)
    assert beats == [("writing", "spawn-d02", 5 * 2**30), ("birth", 2, 2), ("written",)]


def test_unsplit_newborns_keep_the_resident_road(tmp_path):
    from woof.core.devices_runtime import RuntimeRanks
    ranks = RuntimeRanks(_spawn_tree(), tmp_path)
    assert ranks.newborn_stepper(1, SimpleNamespace()) is None


def test_receipt_names_only_built_split_grids(tmp_path, monkeypatch):
    """Before: a split nest whose birth lay past the run's end raised KeyError in the receipt."""
    import woof.prepared_domain_tree_forecast as tree_forecast
    from woof.core.devices_runtime import RuntimeRanks
    seen = []
    monkeypatch.setattr(tree_forecast, "_devices_tree_receipt",
                        lambda exp, split, *a: seen.append(split) or {"grids": {}})
    ranks = RuntimeRanks(_spawn_tree(), tmp_path)
    ranks.admission = {}
    assert ranks.receipt(_spawn_tree()) == {"grids": {}}
    assert seen == [()]


def test_a_split_birth_needs_no_switch(monkeypatch):
    """Refused by name from 3.0.11 to 3.0.15 unless an environment variable was set: a nest born split
    differed from one card (up to 0.30 K).  It now matches (tests/test_split_newborn_clock_gpu.py)."""
    import woof.core.devices as devices
    monkeypatch.delenv("WOOF_EXPERIMENTAL_SPLIT_BIRTH", raising=False)
    assert devices.validate_tree_devices(_spawn_tree()) == (2,)
    assert not hasattr(devices, "split_birth_refusal")
