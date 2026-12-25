"""A stage that refuses by name is recorded by the global door as refused, with its words, not as failed.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026, one 16 GB card): the forecast stage's memory
refusal exited 2 in its own process and the global door wrote status.json state "failed" with reason "the forecast
stage exited 2", against docs/global-door.md ("a refusal is an answer, not a crash").
"""
from __future__ import annotations

import json
from pathlib import Path

from woof.hex import cli, global_door
from woof.hex.forecast_door import ForecastDoorRefusal

WORDS = "Not enough GPU memory for x1.40962 (40,962 columns, 55 levels, gfs_v17 on one card). Forecast has not started."


def _args(tmp_path, *extra):
    return cli.build_parser().parse_args(
        ["global", "--row", "global-60km-morrison", "--cycle", "2026-10-11T12", "--work-dir", str(tmp_path / "run"),
         "--cache-dir", str(tmp_path / "cache"), *extra])


def test_a_forecast_stage_refusal_is_recorded_as_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    monkeypatch.delenv(cli.REFUSAL_FILE_ENV, raising=False)

    def child(argv, env=None):
        # What the forecast door's process does on a memory refusal: cli._main_once prints it and exits 2.
        assert argv[0] == "forecast"
        cli._write_refusal(ForecastDoorRefusal(WORDS))
        return 2

    monkeypatch.setattr(cli, "run_stage", child)
    args = _args(tmp_path, "--stage", "forecast")
    assert global_door.run_global(args) == 2
    work = Path(args.work_dir)
    status = json.loads((work / "status.json").read_text())
    assert status["state"] == "refused", status
    assert WORDS in status["reason"]
    receipt = json.loads((work / "global-receipt.json").read_text())
    assert receipt["refused"] == WORDS and receipt["stages"]["forecast"]["returncode"] == 2


def test_a_stage_that_exits_nonzero_without_a_refusal_is_still_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    monkeypatch.setattr(cli, "run_stage", lambda argv, env=None: 1)
    args = _args(tmp_path, "--stage", "forecast")
    assert global_door.run_global(args) == 1
    status = json.loads((Path(args.work_dir) / "status.json").read_text())
    assert status["state"] == "failed" and "exited 1" in status["reason"]


def test_main_once_writes_a_named_refusal_only_where_asked(tmp_path, monkeypatch):
    target = tmp_path / "refusal.txt"
    monkeypatch.setenv(cli.REFUSAL_FILE_ENV, str(target))
    cli._write_refusal(ForecastDoorRefusal(WORDS))
    assert target.read_text().strip() == WORDS
    monkeypatch.delenv(cli.REFUSAL_FILE_ENV)
    other = tmp_path / "none.txt"
    cli._write_refusal(ForecastDoorRefusal(WORDS))
    assert not other.exists()


def test_main_once_relays_a_door_refusal_to_the_file(tmp_path, monkeypatch):
    import argparse

    def handler(arguments):
        raise ForecastDoorRefusal(WORDS)

    parser = argparse.ArgumentParser()
    parser.add_argument("word")
    parser.set_defaults(handler=handler, command="word")
    monkeypatch.setattr(cli, "_print_help", list)       # "word" is none of the program's commands
    monkeypatch.setattr(cli, "build_parser", lambda word: parser)
    monkeypatch.setattr(cli, "_fold_stochastic_switches", lambda arguments: None)
    monkeypatch.setattr(cli, "_select_numerics", lambda arguments: None)
    target = tmp_path / "refusal.txt"
    monkeypatch.setenv(cli.REFUSAL_FILE_ENV, str(target))
    assert cli._main_once(["word"]) == 2
    assert target.read_text().strip() == WORDS
