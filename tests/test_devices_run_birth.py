"""woof run: a time-triggered nest split across cards is built at its birth (CPU gates)."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core.devices import DEVICES_OFF, DeviceOptions, DevicesRefused

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _experimental_split_birth(monkeypatch):
    """These gates exercise the experimental split birth, refused by default in 3.0.11."""
    from woof.core.devices import SPLIT_BIRTH_ENV
    monkeypatch.setenv(SPLIT_BIRTH_ENV, "1")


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


def test_run_refuses_to_restore_a_born_split_nest(tmp_path, monkeypatch):
    import woof.io.restart as restart_io
    import woof.supervisor as supervisor
    from woof.core.devices_runtime import RuntimeRanks
    monkeypatch.setattr(supervisor, "validate_manifest_checkpoint", lambda path: path)
    monkeypatch.setattr(restart_io, "read_tree_lifecycle_header",
                        lambda path: SimpleNamespace(domain_ids=(1, 2)))
    with pytest.raises(DevicesRefused, match=r"already-born split nest \(d02\)"):
        RuntimeRanks(_spawn_tree(), tmp_path, restart=tmp_path / "rst.npz")
    monkeypatch.setattr(restart_io, "read_tree_lifecycle_header",
                        lambda path: SimpleNamespace(domain_ids=(1,)))
    assert RuntimeRanks(_spawn_tree(), tmp_path, restart=tmp_path / "rst.npz").spawn_split_ids == {2}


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


def test_a_split_birth_is_refused_by_name_by_default(monkeypatch):
    """3.0.11: a nest born split over cards differs from one card (up to 0.30 K), so it is refused."""
    from woof.core.devices import SPLIT_BIRTH_ENV, validate_tree_devices
    monkeypatch.delenv(SPLIT_BIRTH_ENV, raising=False)
    with pytest.raises(DevicesRefused) as refused:
        validate_tree_devices(_spawn_tree())
    message = str(refused.value)
    assert "d02, a nest born after the start" in message
    assert "0.30 K" in message
    assert "out of [devices] domains" in message
    assert SPLIT_BIRTH_ENV in message
