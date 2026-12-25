"""``woof resume`` on an ensemble continues every member from the run's sealed restart.

THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): a stopped ensemble was told to start a new one, with its
``ensemble-restart.json`` on disk and ``woof go --restart-roster`` able to continue it."""
import json
import os
from argparse import Namespace

import pytest

from woof.ensemble import restart_roster, roster_door
from woof.ensemble.request import EnsembleRequest


def _run(root, statuses, *, config, prepared=True, when=1000):
    root.mkdir(parents=True)
    members = range(len(statuses))
    request = EnsembleRequest.from_mapping({"members": len(statuses), "base_seed": 7}).receipt()
    (root / "ensemble-restart.json").write_text(json.dumps(
        {"members": [{"member_id": m, "status": status} for m, status in zip(members, statuses)]}))
    (root / "ensemble-identities.json").write_text(json.dumps({"request": request, "member_order": list(members)}))
    (root / "ensemble-inputs.json").write_text(json.dumps({"members": [
        {"member_id": m, "prepared_root": str(root / "prepared") if prepared else ""} for m in members]}))
    (root.parent / "ensemble-recipe.json").write_text(json.dumps({"config": str(config)}))
    os.utime(root / "ensemble-restart.json", (when, when))
    return root / "ensemble-restart.json"


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "case.toml"
    path.write_text('[ensemble]\nrecipe = "time-lagged"\nmembers = 3\n', encoding="utf-8")
    return path


def _resume(monkeypatch, *argv):
    from woof import cli
    seen = {}

    def prepared(args, request, **_):
        seen.update(roster=args.restart_roster, request=request, config=args.config, outdir=args.outdir)
        return 0

    monkeypatch.setattr(restart_roster, "resume_prepared_roster", prepared)
    monkeypatch.setattr(roster_door, "file_resumed", lambda args: seen.setdefault("filed", True))
    seen["code"] = cli.main(["resume", *map(str, argv)])
    return seen


@pytest.mark.parametrize("named", ["the run folder", "the case folder", "nothing"])
def test_resume_continues_every_member_of_the_ensemble(tmp_path, config, monkeypatch, capsys, named):
    monkeypatch.chdir(tmp_path)
    seal = _run(tmp_path / "case-go" / "run-1" / "run", ["completed", "checkpoint", "pending"], config=config)
    outdir = {"the run folder": ["--outdir", seal.parent.parent], "the case folder": ["--outdir", tmp_path / "case-go"],
              "nothing": []}[named]
    seen = _resume(monkeypatch, config, *outdir)
    assert seen["code"] == 0 and seen["roster"] == seal.resolve() and seen["filed"] and seen["config"] == config
    # The sealed request, with nothing asked for again on the command line.
    assert (seen["request"].members, seen["request"].base_seed) == (3, 7)
    assert "continuing 2 of 3 members" in capsys.readouterr().out


def test_a_finished_ensemble_is_left_alone_and_the_newest_unfinished_one_continues(tmp_path, config, monkeypatch, capsys):
    done = _run(tmp_path / "case-go" / "run-3" / "run", ["completed"] * 2, config=config, when=3000)
    newer = _run(tmp_path / "case-go" / "run-2" / "run", ["checkpoint"] * 2, config=config, when=2000)
    older = _run(tmp_path / "case-go" / "run-1" / "run", ["checkpoint"] * 2, config=config, when=1000)
    seen = _resume(monkeypatch, config, "--outdir", tmp_path / "case-go")
    assert seen["roster"] == newer.resolve() and str(older.parent) in capsys.readouterr().out
    seen = _resume(monkeypatch, config, "--outdir", done.parent)
    assert seen["code"] == 0 and "roster" not in seen and "nothing is left to run" in capsys.readouterr().out


def test_an_ensemble_of_the_run_route_continues_on_that_route(tmp_path, config, monkeypatch):
    seal = _run(tmp_path / "out" / "run", ["checkpoint"] * 2, config=config, prepared=False)
    args = Namespace(config=config, outdir=tmp_path / "out", from_checkpoint="latest", members=None)
    assert restart_roster.resume_run(args, restart_roster.find_rosters(args.outdir)) is None
    assert (args.restart_roster, args.outdir, args.members, args.restart) == (seal.resolve(), seal.resolve().parent, 2, None)


def test_the_supervised_worker_is_given_the_restart_roster(tmp_path):
    from woof import supervisor
    command = supervisor._worker_command(tmp_path / "c", tmp_path / "p", tmp_path / "o", restart=None, health_debug=False,
                                         restart_roster=tmp_path / "ensemble-restart.json")
    args = supervisor._parser().parse_args(command[command.index("worker"):])
    assert args.restart_roster == tmp_path / "ensemble-restart.json"


def test_a_recipe_run_without_a_seal_says_what_resume_looks_for(tmp_path, config, monkeypatch, capsys):
    from woof import cli
    monkeypatch.chdir(tmp_path)
    code = cli.main(["resume", str(config), "--outdir", str(tmp_path / "elsewhere")])
    said = "".join(capsys.readouterr())
    assert code and "ensemble-restart.json" in said
