"""--prepared-store: members prepared ahead of an order, then restored instead of prepared (EXPERIMENTAL).

The door body is the real one on a CPU (the request, the plan, the member
configs, the keys, the receipts); each member's fetch and preparation chain,
the card gates and the forecast runner are the recorders of
test_ensemble_recipe_door.py.  The recorder's preparation writes real files,
so a restore is checked file by file.
"""
import json
from pathlib import Path

import pytest

from woof.ensemble import prepared_store, recipe_door
from tests.test_ensemble_recipe_door import (  # noqa: F401  (pytest fixtures)
    RECIPE_FLAGS, _case, _receipt, door, stages)


@pytest.fixture
def filled(stages, monkeypatch):
    """The recorder's preparation, writing a small tree the way a real chain writes its bundle."""
    from woof import regional_preparation
    chain = regional_preparation.preparation_chains()["prepared:go"]

    def writing_chain(plan, **kwargs):
        result = chain(plan, **kwargs)
        root = Path(result["prepared_root"])
        (root / "prepared-cache").mkdir()
        (root / "prepared-cache" / "a00000.npy").write_bytes(b"\x93NUMPY" + bytes(range(256)) * 64)
        (root / "proof.json").write_text(json.dumps({"member_config": result["experiment_config"]}))
        return result

    monkeypatch.setattr(regional_preparation, "preparation_chains", lambda: {
        key: writing_chain for key in ("prepared:go", "prepared:hrrr", "prepared:staged")})
    return stages


def _entries(store):
    return sorted(path for path in Path(store).iterdir() if (path / prepared_store.ENTRY_NAME).is_file())


def test_an_order_restores_members_prepared_ahead_and_prepares_none(tmp_path, door, filled):
    config = _case(tmp_path)
    store = tmp_path / "store"
    ahead = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "ahead", "--prepare-only",
                 "--prepared-store", store)
    assert ahead.code == 0, ahead.text
    assert len(filled.prepared) == 2 and len(_entries(store)) == 2
    assert not filled.forecast
    # The order: a new case folder, the same config and store.
    order = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store,
                 "--products", "none")
    assert order.code == 0, order.text
    assert len(filled.prepared) == 2, "the order prepared a member the store holds"
    assert len(filled.forecast) == 1
    run, receipt = _receipt(tmp_path / "order")
    assert receipt["status"] == "complete"
    for row in receipt["members"]:
        assert row["prepared_store"]["mode"] == "copy"
        restored = Path(row["prepared_root"])
        assert restored.is_relative_to(run / "members" / f"member-{row['member_id']:03d}" / "restored")
        (entry,) = [path for path in _entries(store) if path.name == row["prepared_store"]["key"]]
        assert (restored / "prepared-cache" / "a00000.npy").read_bytes() == (
            entry / "prepared" / "prepared-cache" / "a00000.npy").read_bytes()
        assert Path(row["experiment_config"]).is_file() and Path(row["wps_namelist"]).is_file()
        assert row["preparation_reused_from_run"] == f"prepared store {store.resolve()}"
    # copy leaves the store whole for the next order
    assert len(_entries(store)) == 2
    assert "takes its preparation from the prepared store" in order.text


def test_move_restore_takes_the_entries_out_of_a_store_staged_for_one_order(tmp_path, door, filled):
    config = _case(tmp_path)
    store = tmp_path / "store"
    assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "ahead", "--prepare-only",
                "--prepared-store", store).code == 0
    order = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store,
                 "--prepared-store-restore", "move", "--products", "none")
    assert order.code == 0, order.text
    assert len(filled.prepared) == 2
    _, receipt = _receipt(tmp_path / "order")
    assert {row["prepared_store"]["mode"] for row in receipt["members"]} == {"move"}
    assert _entries(store) == []


def test_a_store_from_another_preparation_context_is_not_used(tmp_path, door, filled, monkeypatch):
    config = _case(tmp_path)
    store = tmp_path / "store"
    assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "ahead", "--prepare-only",
                "--prepared-store", store).code == 0
    monkeypatch.setattr(recipe_door, "_preparation_context_sha256", lambda *args: "another-engine-build")
    order = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store,
                 "--products", "none")
    assert order.code == 0, order.text
    assert len(filled.prepared) == 4
    _, receipt = _receipt(tmp_path / "order")
    assert all("prepared_store" not in row for row in receipt["members"])


def test_a_damaged_entry_is_said_and_its_member_prepared_here(tmp_path, door, filled):
    config = _case(tmp_path)
    store = tmp_path / "store"
    assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "ahead", "--prepare-only",
                "--prepared-store", store).code == 0
    damaged = _entries(store)[0]
    (damaged / "prepared" / "prepared-cache" / "a00000.npy").write_bytes(b"short")
    order = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store,
                 "--products", "none")
    assert order.code == 0, order.text
    assert len(filled.prepared) == 3
    assert "is damaged" in order.text


def test_a_second_preparer_reads_what_the_store_holds_and_publishes_nothing_twice(tmp_path, door, filled):
    config = _case(tmp_path)
    store = tmp_path / "store"
    for folder in ("ahead", "again"):
        assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / folder, "--prepare-only",
                    "--prepared-store", store).code == 0
    assert len(filled.prepared) == 2 and len(_entries(store)) == 2
    _, receipt = _receipt(tmp_path / "again")
    assert {row["prepared_store"]["mode"] for row in receipt["members"]} == {"in-place"}


def test_store_flags_are_refused_by_name_where_they_cannot_act(tmp_path, door, filled):
    config = _case(tmp_path)
    missing = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "o1", "--prepared-store",
                   tmp_path / "absent")
    assert missing.code != 0 and "is not a folder" in missing.text
    alone = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "o2", "--prepared-store-restore", "move")
    assert alone.code != 0 and "takes a --prepared-store" in alone.text
    one_run = door("go", config, "--outdir", tmp_path / "o3", "--prepared-store", tmp_path, "--dry-run")
    assert one_run.code != 0 and "recipe and roster ensemble door only" in one_run.text
    assert not filled.prepared


def test_the_key_binds_an_anomaly_by_what_it_is_not_where_it_was_written(tmp_path):
    from woof.ensemble import roster
    declaration = {"schema": roster.ANOMALY_SCHEMA, "donor": {"store_sha256": "d" * 64, "member": "p19"},
                   "sign": 1, "scale": 1.0, "at": ["start", "boundaries"]}
    names = []
    for folder in ("preparer", "order"):
        path = tmp_path / folder / "anomaly.json"
        path.parent.mkdir()
        path.write_text(json.dumps({**declaration, "written_in": folder}))
        names.append(prepared_store._portable_document({"fetch": {"source": "gfs-pressure",
                                                                  "anomaly": str(path)}}))
    assert names[0] == names[1]
    assert names[0]["fetch"]["anomaly"]["member"] == "p19"


def test_a_relaunched_order_reuses_its_own_restored_members_in_place(tmp_path, door, filled):
    config = _case(tmp_path)
    store = tmp_path / "store"
    assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "ahead", "--prepare-only",
                "--prepared-store", store).code == 0
    filled.forecast_result = 2
    assert door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store).code == 2
    (first,) = (tmp_path / "order").glob("run-*")
    filled.forecast_result = 0
    again = door("go", config, *RECIPE_FLAGS, "--outdir", tmp_path / "order", "--prepared-store", store)
    assert again.code == 0, again.text
    assert len(filled.prepared) == 2
    runs = sorted((tmp_path / "order").glob("run-*"))
    receipt = json.loads((runs[-1] / recipe_door.RECEIPT_NAME).read_text())
    assert [row["preparation_reused_from_run"] for row in receipt["members"]] == [str(first)] * 2
    assert all(Path(row["prepared_root"]).is_relative_to(first) for row in receipt["members"])
    assert len(list(runs[-1].rglob("restored"))) == 0
