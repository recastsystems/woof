"""Resume the sealed group even when another run was created later."""
import json
import os
from argparse import Namespace

import pytest

from woof.ensemble import roster_door


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_file_the_exact_sealed_group(tmp_path, explicit, nested):
    config = tmp_path / "case.toml"
    config.write_text("[ensemble]\n")
    plan = config.with_suffix("") / "roster-plan.json"
    plan.parent.mkdir()
    document = {"roster": "test", "roster_sha256": "0" * 64, "cycle": "2026-01-01T00",
                "members": [{"row": "m1", "member_index": 0, "start": "centre", "boundary": {},
                             "fetch": {}, "hours": 48, "keepForLag": False}]}
    plan.write_text(json.dumps(document))
    root = tmp_path / ("custom" if explicit else "case-go")
    first, later = (root / name for name in ("run-first", "run-later"))
    for run in (first, later):
        output = run / "run" if nested else run
        pool = output / "member-pool" / "d01" / "000"
        pool.mkdir(parents=True)
        (pool / "pool.json").write_text(json.dumps({"member_index": 0, "source": run.name}))
        (run / "ensemble-recipe.json").write_text("{}")
    os.utime(first / "ensemble-recipe.json", (1, 1))
    seal = (first / "run" if nested else first) / "ensemble-restart.json"
    seal.write_text("{}")
    args = Namespace(config=str(config), restart_roster=str(seal),
                     outdir=str(seal.parent) if explicit else None)
    roster_door.file_resumed(args)
    record = first / "members" / "m1" / "roster-member.json"
    assert record.is_file()
    assert json.loads(record.read_text())["outcome"] == "succeeded"
    assert json.loads((record.parent / "pool" / "pool.json").read_text())["source"] == first.name
    assert not (later / "members").exists()
