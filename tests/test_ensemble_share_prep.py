"""One preparation per start (ens-startup share-prep): what members of one start share, and what stays theirs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import threading

import numpy as np
import pytest

from woof.ensemble.member_variants import (
    preparation_binding_parts, preparation_inert_run_fields, require_distinct_variants)
from woof.ensemble.shared_horizontal import HorizontalBank, bound, current


def _raw(**shared):
    return {"experiment": {"run_seconds": 43200},
            "shared": {"mp_physics": 28, "bl_pbl_physics": 5, "sf_surface_physics": 3,
                       "num_soil_layers": 9, **shared},
            "domain": [{"grid_id": 1}],
            "fetch": {"source": "gfs-pressure", "cycle": "2026-11-18T06", "hours": 12,
                      "initial_source": "hrrr-gfs"}}


# ---- (a) selectors no preparation reads leave the binding -------------------------------------

def test_the_inert_table_is_the_prepared_caches_own_and_holds_no_arm_selector():
    inert = preparation_inert_run_fields()
    assert {"thompson_version", "epssm", "ysu_version", "bl_mynn_version"} <= inert
    # Every selector of the roster's physics arms changes prepared arrays (species, number
    # closure, aerosol, TKE, the 10 m seed): none may be applied at start.
    for name in ("mp_physics", "bl_pbl_physics", "sf_sfclay_physics", "scalar_pblmix",
                 "aer_init_opt", "wif_input_opt", "sf_surface_physics", "num_soil_layers"):
        assert name not in inert


def test_members_differing_only_in_selectors_preparation_never_reads_share_one_prepared_set():
    base = preparation_binding_parts("trajectory", _raw())
    for name, value in (("thompson_version", "wrf_461"), ("epssm", 0.1), ("bl_mynn_version", "gsd_41")):
        arm = preparation_binding_parts("trajectory", _raw(**{name: value}))
        assert arm.key == base.key, name
        assert arm.start_selectors != base.start_selectors
        assert dict(dict(arm.start_selectors)["shared"])[name] == value


def test_selectors_preparation_reads_still_make_their_own_set():
    base = preparation_binding_parts("trajectory", _raw())
    for selectors in ({"mp_physics": 18}, {"bl_pbl_physics": 2, "sf_sfclay_physics": 2},
                      {"aer_init_opt": 0}, {"sf_surface_physics": 2, "num_soil_layers": 4}):
        arm = preparation_binding_parts("trajectory", _raw(**selectors))
        assert arm.source_key == base.source_key
        assert arm.key != base.key, selectors


def test_a_domain_tree_keeps_every_selector_bound():
    tree = _raw()
    tree["domain"] = [{"grid_id": 1}, {"grid_id": 2, "parent_id": 1}]
    changed = deepcopy(tree)
    changed["shared"]["thompson_version"] = "wrf_461"
    assert preparation_binding_parts("t", changed).key != preparation_binding_parts("t", tree).key


def test_members_differing_only_at_start_are_still_distinct_members():
    raw = _raw()
    variants = ({"name": "a", "physics": {}, "surface": {"soil_moisture_scale": 1.0, "sst_offset_k": 0.0}},
                {"name": "b", "physics": {"thompson_version": "wrf_461"},
                 "surface": {"soil_moisture_scale": 1.0, "sst_offset_k": 0.0}})
    require_distinct_variants(raw, variants, experiments=[None, None])
    with pytest.raises(ValueError, match="identical"):
        require_distinct_variants(raw, (variants[0], dict(variants[0], name="c")), experiments=[None, None])


# ---- (d) anomaly members share the start's source -----------------------------------------------

def test_anomaly_members_share_the_start_source_and_keep_their_own_tail(tmp_path):
    plus, minus = tmp_path / "plus.json", tmp_path / "minus.json"
    plus.write_text('{"sign": 1}')
    minus.write_text('{"sign": -1}')
    centre = preparation_binding_parts("trajectory", _raw())
    members = []
    for path in (plus, minus):
        raw = _raw()
        raw["fetch"]["anomaly"] = str(path)
        members.append(preparation_binding_parts("trajectory", raw))
    assert {member.source_key for member in members} == {centre.source_key}
    assert len({centre.physics_tail, *(member.physics_tail for member in members)}) == 3
    # By content: the same declaration bytes at another path are the same member.
    moved = tmp_path / "moved.json"
    moved.write_bytes(plus.read_bytes())
    raw = _raw()
    raw["fetch"]["anomaly"] = str(moved)
    assert preparation_binding_parts("trajectory", raw).key == members[0].key


# ---- the horizontal step, once per forcing time ---------------------------------------------------

@dataclass(frozen=True)
class _Snapshot:
    valid_time: str
    fields: dict
    receipt: dict = field(default_factory=dict)


def test_each_forcing_time_is_mapped_once_and_every_member_gets_its_own_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_SHARED_HORIZONTAL", "1")
    bank = HorizontalBank(tmp_path / "bank", 4)
    calls = []
    gate = threading.Event()

    def build():
        calls.append(1)
        gate.wait(5)
        return _Snapshot("2026-11-18T06", {"TT": np.arange(12, dtype=np.float32).reshape(3, 4),
                                           "UU": np.asfortranarray(np.ones((3, 5), dtype=np.float32)),
                                           "SOURCE_OROGRAPHY": np.ones((3, 4))}, {"op": "parabolic"})

    results = [None] * 4

    def member(slot):
        with bound(bank):
            results[slot] = current().take((0, "2026-11-18T06", False, False, "cpu"), build)

    threads = [threading.Thread(target=member, args=(slot,)) for slot in range(4)]
    for thread in threads:
        thread.start()
    gate.set()
    for thread in threads:
        thread.join(10)
    assert len(calls) == 1
    assert bank.receipt()["built"] == 1 and bank.receipt()["reused"] == 3
    for result in results:
        assert type(result) is _Snapshot and result.receipt == {"op": "parabolic"}
        assert result.fields["TT"].tobytes() == results[0].fields["TT"].tobytes()
        assert result.fields["TT"].dtype == np.float32
        assert result.fields["UU"].flags.f_contiguous
    results[1].fields["TT"][:] = -1
    assert results[2].fields["TT"][0, 1] == 1.0
    assert not list((tmp_path / "bank").glob("*.pkl"))      # the last member released the time


def test_a_failed_build_leaves_every_member_to_build_its_own(tmp_path):
    bank = HorizontalBank(tmp_path / "bank", 2)
    attempts = []

    def build():
        attempts.append(1)
        if len(attempts) == 1:
            raise MemoryError("card full")
        return _Snapshot("t", {"TT": np.zeros(2)})

    with pytest.raises(MemoryError):
        bank.take("k", build)
    assert bank.take("k", build).fields["TT"].tolist() == [0.0, 0.0]
    assert bank.receipt()["fallbacks"] == 1


def test_the_horizontal_bank_is_opt_in_and_needs_two_members(tmp_path, monkeypatch):
    monkeypatch.delenv("WOOF_SHARED_HORIZONTAL", raising=False)
    with bound(HorizontalBank(tmp_path / "three", 3)):
        assert current() is None                      # off by default (not faster on the CPU route)
    monkeypatch.setenv("WOOF_SHARED_HORIZONTAL", "1")
    assert current() is None
    with bound(HorizontalBank(tmp_path / "one", 1)):
        assert current() is None
    with bound(HorizontalBank(tmp_path / "three", 3)):
        assert current() is not None


def test_a_relaunched_preparation_inherits_the_doors_banks(tmp_path, monkeypatch):
    """Each member prepares in its own process: the bindings ride its environment."""
    from woof.ensemble.shared_horizontal import child_environment, inherited_bindings
    from woof.mapped_composition import _SHARED_COMPOSITION, shared_composition_source
    monkeypatch.setenv("WOOF_SHARED_HORIZONTAL", "1")
    assert child_environment() == {}
    with bound(HorizontalBank(tmp_path / "bank", 3)), shared_composition_source("start-key", tmp_path / "decode"):
        environment = child_environment()
    assert set(environment) == {"WOOF_SHARED_HORIZONTAL_BANK", "WOOF_SHARED_COMPOSITION_BANK"}
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    with inherited_bindings():
        assert current().directory == tmp_path / "bank" and current().consumers == 3
        assert _SHARED_COMPOSITION.get() == ("start-key", (tmp_path / "decode").resolve())
    assert current() is None and _SHARED_COMPOSITION.get() is None


# ---- (c) one roster process: as many donor patterns as the rows name ------------------------------

def test_a_pattern_three_pair_runs_in_the_same_roster_process(tmp_path, monkeypatch):
    from test_roster_door import CONFIG, _donor, _roster
    from types import SimpleNamespace
    from datetime import datetime
    from woof.ensemble import roster as R
    from woof.ensemble import roster_door as D
    import woof.experiment
    path = tmp_path / "areaA54.toml"
    path.write_text(CONFIG, encoding="utf-8")
    experiment = SimpleNamespace(start_time=datetime(2026, 9, 18, 12), run_seconds=54 * 3600.0,
                                 projection=SimpleNamespace(ref_lat=30.5, ref_lon=-80.5),
                                 domains=[SimpleNamespace(run=SimpleNamespace(nx=518, ny=380, dx=3000.0, dy=3000.0))])
    monkeypatch.setattr(woof.experiment, "load_experiment", lambda _path: experiment)
    asked = []
    real = R.roster_selection
    monkeypatch.setattr(R, "roster_selection", lambda *a, **k: asked.append(k["k"]) or real(*a, **k))
    roster = _roster()
    rows = roster.document["rows"]
    pert = dict(rows[2]["perturbation"], member="eof3")
    rows += [{"id": "m12", "engine": "regional", "start": "centre", "perturbation": dict(pert),
              "stochastic": {"sppt": True, "skeb": True, "seed": 12}},
             {"id": "m13", "engine": "regional", "start": "centre", "perturbation": dict(pert, sign=-1),
              "stochastic": {"sppt": True, "skeb": True, "seed": 13}}]
    roster = R.validate(roster.document)
    target, plan = D.plan(roster, path, donor=_donor(tmp_path / "donor"), log=lambda *_: None)
    assert asked == [3]
    assert [m["row"] for m in plan["members"]] == ["m2", "m5", "m6", "m12", "m13"]
    assert len(plan["selection"]["patterns"]) == 3


def test_a_centre_row_and_an_rrfs_start_row_on_one_boundary_run_are_two_members():
    from types import SimpleNamespace
    raw = _raw()
    plain = {"name": "m16", "physics": {}, "surface": {"soil_moisture_scale": 1.0, "sst_offset_k": 0.0}}
    variants = (plain, dict(plain, name="m2s"))
    same_run = (SimpleNamespace(identity="gfs-pressure 2026-11-18T00"),) * 2
    fetches = ({"source": "gfs-pressure", "cycle": "2026-11-18T06", "initial_source": "hrrr-gfs"},
               {"source": "gfs-pressure", "cycle": "2026-11-18T06", "initial_source": "rrfs-gfs"})
    require_distinct_variants(raw, variants, experiments=[None, None], trajectories=same_run, fetches=fetches)
    with pytest.raises(ValueError, match="identical"):
        require_distinct_variants(raw, variants, experiments=[None, None], trajectories=same_run,
                                  fetches=(fetches[0], dict(fetches[0])))


@pytest.mark.parametrize("arm", ["nssl2m-mynn", "morrison-ysu", "thompson-myj"])
def test_every_arm_keeps_the_gsd_diagnostics_so_its_members_write_the_lightning_threat(arm):
    """The roster keeps the GSD diagnostics for NSSL and Morrison. The default configuration
    runs gsd_diagnostics for every microphysics scheme (hail from the scheme's own PSD row), so those members write
    LTG1/2/3_MAX in each run; the arm adds no gsd_diagnostics key of its own."""
    from test_roster_door import _roster
    from woof.ensemble import roster_door as D
    roster = _roster()
    row = {"id": "x", "engine": "regional", "start": "centre", "physics": arm}
    physics = D._physics(roster, row, {})
    assert "gsd_diagnostics" not in physics


def test_the_receipt_names_each_starts_sets_what_they_share_and_each_overlay(tmp_path):
    import json
    from woof.ensemble.recipe_door import _shared_preparation_receipt

    def cache(name, arrays):
        root = tmp_path / name
        (root / "prepared-cache").mkdir(parents=True)
        (root / "prepared-cache" / "header.json").write_text(json.dumps({"arrays": {
            key: {"sha256": digest, "nbytes": 8} for key, digest in arrays.items()}}))
        return str(root)

    centre = cache("centre", {"state/u": "a", "state/qnwfa": "b", "lbc/0001/U_BXS": "c"})
    arm = cache("arm", {"state/u": "a", "lbc/0001/U_BXS": "c"})        # a Thompson arm: a subset
    pair = cache("pair", {"state/u": "z", "state/qnwfa": "b", "lbc/0001/U_BXS": "y"})
    members = [{"member_id": 0, "source_binding_sha256": "S", "prepared_root": centre},
               {"member_id": 1, "source_binding_sha256": "S", "prepared_root": centre,
                "preparation_reused_from_member": 0},
               {"member_id": 2, "source_binding_sha256": "S", "prepared_root": arm},
               {"member_id": 3, "source_binding_sha256": "S", "prepared_root": pair},
               {"member_id": 4, "source_binding_sha256": "R", "prepared_root": cache("rrfs", {"state/u": "r"})}]
    report = _shared_preparation_receipt(members, {}, decode_shared={"S"})
    assert report["starts"] == 2 and report["prepared_sets"] == 4
    start = report["by_start"]["S"]
    assert start["shared"] == ["download", "decode"] and start["members"] == [0, 1, 2, 3]
    sets = {row["member_id"]: row for row in start["sets"]}
    assert sets[0]["role"] == "start" and 1 not in sets
    assert sets[2]["overlay"]["arrays"] == 0 and sets[2]["overlay"]["of_arrays"] == 2
    assert sets[3]["overlay"]["arrays"] == 2 and sets[3]["overlay"]["fields"] == ["U_BXS", "u"]
    assert report["by_start"]["R"]["shared"] == ["download"]
