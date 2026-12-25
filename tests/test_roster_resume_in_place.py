"""A storm-scale roster process started again from its sealed restart (the worker's run_groups, restart check), and
the two-member processes' own ensemble maps switched off (WOOF_ENSEMBLE_MAPS=none). No card."""
import json
from argparse import Namespace
from types import SimpleNamespace

import pytest

from woof.ensemble import restart_roster, roster_door
from woof.ensemble.lineage import provenance_label


def _row(member, stochastic=True):
    row = {"member": member, "schema": "gpuwm-member-provenance.v2", "parent_family": "physics", "model_key": "gfs-pressure",
           "cycle": "2026-11-18T00", "perturbation_recipe": {"rung": "source-member", "physics_arm": f"m{15 + member}",
                                                             **({"stochastic": {"skebs": True, "sppt": True}} if stochastic else {})}}
    row["label"] = provenance_label(row)
    return row


def _sealed(row):
    """The row as the session seals it: the resolved stochastic settings bound, the label over them."""
    row = json.loads(json.dumps(row))
    row["perturbation_recipe"]["runtime_stochastic"] = {"process_configurations": {"skebs_psi": {"backscatter": 1e-05}}}
    row["label"] = provenance_label(row)
    return row


class _Request:
    def __init__(self, provenance):
        self.provenance = tuple(provenance)
        self.family_weights = None

    def receipt(self):
        return {"members": 2, "keep_member_files": True, "provenance": list(self.provenance)}


def test_a_stochastic_roster_restart_is_accepted_and_carries_the_sealed_rows(monkeypatch):
    """THE BREAKAGE: the sealed rows carry runtime_stochastic, the configuration declares only `stochastic`, and every
    restart of a stochastic member-roster run was refused ("a different declared recipe request")."""
    import dataclasses
    declared = [_row(0), _row(1)]
    stored = [_sealed(r) for r in declared]
    identities = {"request": {"members": 2, "keep_member_files": True, "provenance": stored}}
    monkeypatch.setattr(dataclasses, "replace", lambda request, **kw: SimpleNamespace(**kw))
    resumed = restart_roster.resume_recipe_request(_Request(declared), identities)
    assert list(resumed.provenance) == stored


def test_a_restart_of_another_roster_is_still_refused(monkeypatch):
    declared = [_row(0), _row(1)]
    other = [_sealed(_row(0)), _sealed({**_row(1), "cycle": "2026-11-18T06"})]
    other[1]["label"] = provenance_label({k: v for k, v in other[1].items() if k != "label"})
    identities = {"request": {"members": 2, "keep_member_files": True, "provenance": other}}
    with pytest.raises(ValueError, match="different declared recipe request"):
        restart_roster.resume_recipe_request(_Request(declared), identities)


def test_a_resumed_roster_run_files_its_members_from_the_plan_beside_its_config(tmp_path):
    config = tmp_path / "experiment.roster-storm-scale-arwen-16.toml"
    config.write_text("[ensemble]\n")
    document = {"roster": "storm-scale-arwen-16", "roster_sha256": "0" * 64, "cycle": "2026-11-18T06", "start": None,
                "members": [{"row": "m15", "member_index": 0, "start": "centre", "boundary": {}, "fetch": {}, "hours": 6,
                             "keepForLag": False}]}
    (tmp_path / "experiment.roster-storm-scale-arwen-16").mkdir()
    (tmp_path / "experiment.roster-storm-scale-arwen-16" / "roster-plan.json").write_text(json.dumps(document))
    run = tmp_path / "experiment.roster-storm-scale-arwen-16-go" / "run-1"
    (run / "run" / "member-pool" / "d01" / "member-0000").mkdir(parents=True)
    (run / "run" / "member-pool" / "d01" / "member-0000" / "pool.json").write_text(json.dumps({"member_index": 0}))
    (run / "ensemble-recipe.json").write_text("{}")
    roster_door.file_resumed(Namespace(config=str(config), outdir=None), log=lambda s: None)
    record = json.loads((run / "members" / "m15" / "roster-member.json").read_text())
    assert (record["row"], record["outcome"]) == ("m15", "succeeded")


def test_gpuwm_resume_goes_on_with_members_that_carry_stochastic_physics(monkeypatch):
    """`woof resume` hands over the sealed request itself, its resolved settings included, and was refused with "a
    different declared recipe request" (seen on a card, 24 Dec 2026: the command a storm-scale set prints after a member
    failed). Every storm-scale set has such members."""
    import dataclasses
    stored = [_sealed(_row(0)), _sealed(_row(1))]
    identities = {"request": {"members": 2, "keep_member_files": True, "provenance": stored}}
    monkeypatch.setattr(dataclasses, "replace", lambda request, **kw: SimpleNamespace(**kw))
    assert list(restart_roster.resume_recipe_request(_Request(stored), identities).provenance) == stored
    other = [stored[0], _sealed({**_row(1), "cycle": "2026-11-18T06"})]
    with pytest.raises(ValueError, match="different declared recipe request"):
        restart_roster.resume_recipe_request(_Request(other), identities)
