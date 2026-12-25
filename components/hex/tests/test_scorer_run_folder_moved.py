"""A scoring pass already running never makes its run folder again after the folder was moved, deleted or replaced.

THE BREAKAGE THIS PREVENTS (16 Dec 2026, a 0.7.8 region run): a run folder moved aside about a second
after its forecast ended was made again by the detached observation scorer, whose pass was already running (an
acquisition's mkdir(parents=True) under the pass's scratch), and the next forecast into that folder name was refused
("--out ... exists"). The watcher checked that the folder was still its own only between passes.
Host-only: the scorer's own command runner runs with stand-in processes; no archive is read."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from woof.hex import observation_scorecard as oc

START = "2024-05-21T00:00:00Z"
HISTORY = "history.2024-05-21_00.00.00.nc"


def _stage(tmp_path, monkeypatch, *, during, action):
    """A run folder with one 00Z frame and a stand-in native binary. While the command whose argv holds ``during``
    runs, ``action`` is done to the run folder (moved aside, deleted, or moved and made again by a next forecast),
    as a person or a cleanup does while the pass is at work."""
    run = tmp_path / "forecast"
    run.mkdir()
    (run / HISTORY).write_bytes(b"forecast")
    moved = tmp_path / "moved-aside"
    native = tmp_path / "bin" / "hex_obs_scorecard"
    native.parent.mkdir()
    native.write_bytes(b"stand-in binary")
    config = {"start": START, "init": str(run / HISTORY), "references": [], "thresholds_mm": [1.0],
              "widths_km": [30.0], "grib_parameters": {}, "sonde_sources": ["gdas_prepbufr", "igra2_snapshot"],
              "prepbufr_url_template": "https://example.invalid/gdas.{YYYYMMDD}.t{HH}z", "run": str(run)}
    frames = [{"valid_time": START, "history": str(run / HISTORY)}]
    monkeypatch.setattr(oc, "discover", lambda folder, given=None: ({**config, **(given or {})}, frames))
    monkeypatch.setattr(oc, "binary", lambda name: str(native))
    monkeypatch.setattr(oc, "acquire_surface", lambda *a, **k: (_ for _ in ()).throw(LookupError("no surface stand-in")))
    seen = []

    def process(self, argv, **kw):
        argv = list(map(str, argv))
        seen.append(argv)
        if "--abi" in argv:
            out = "gpuwm-hex.native-observation-score/v1\n"
        elif "--footprint" in argv:
            out = json.dumps({"limited_area": False})
        else:
            out = "{}"
        if during in argv and run.exists():
            if action == "delete":
                shutil.rmtree(run)
            else:
                shutil.move(str(run), str(moved))
                if action == "replace":
                    (run / "observation-scorecard").mkdir(parents=True)
                    (run / HISTORY).write_bytes(b"next forecast")
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr(oc.Commands, "_process", process)
    return run, moved, seen, config


def _tried_second_archive(seen):
    return any("--fetch-igra2-snapshot" in argv for argv in seen)


def test_a_pass_whose_run_folder_is_moved_mid_pass_does_not_make_it_again(tmp_path, monkeypatch):
    # The first sonde archive's fetch is running when the folder is moved; the pass used to go on to the next archive
    # and make <run>/observation-scorecard/.inputs-*/0/radiosonde/igra2_snapshot again, with every parent.
    run, moved, seen, _ = _stage(tmp_path, monkeypatch, during="--fetch-input", action="move")
    with pytest.raises(FileNotFoundError, match="is gone"):
        oc.score(run, budget=60)
    assert not run.exists(), sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    assert (moved / HISTORY).read_bytes() == b"forecast"
    card = moved / "observation-scorecard"
    # Nothing is written into the moved folder after the move, and the pass's scratch there is taken away.
    assert not (card / "scorecard.json").exists()
    assert not list(card.glob(".inputs-*"))
    assert not _tried_second_archive(seen)


def test_a_pass_whose_run_folder_is_deleted_mid_pass_does_not_make_it_again(tmp_path, monkeypatch):
    run, moved, seen, _ = _stage(tmp_path, monkeypatch, during="--fetch-input", action="delete")
    with pytest.raises(FileNotFoundError, match="is gone"):
        oc.score(run, budget=60)
    assert not run.exists() and not moved.exists()
    assert not _tried_second_archive(seen)


def test_a_pass_whose_run_folder_is_replaced_writes_nothing_into_the_new_one(tmp_path, monkeypatch):
    # The folder is moved aside and the next forecast makes a new folder of the same name, with its own scorecard folder.
    run, moved, seen, _ = _stage(tmp_path, monkeypatch, during="--fetch-input", action="replace")
    with pytest.raises(FileNotFoundError, match="is gone"):
        oc.score(run, budget=60)
    assert sorted(p.name for p in (run / "observation-scorecard").iterdir()) == []
    assert (run / HISTORY).read_bytes() == b"next forecast"
    assert not (moved / "observation-scorecard" / "scorecard.json").exists()


def test_a_pass_left_in_place_still_writes_its_card(tmp_path, monkeypatch):
    run, moved, seen, _ = _stage(tmp_path, monkeypatch, during="--never-given", action="move")
    card = oc.score(run, budget=60)
    assert card["status"] == "NOT_MEASURED" and "error" not in card
    written = json.loads((run / "observation-scorecard" / "scorecard.json").read_text())
    assert written["status"] == "NOT_MEASURED" and not moved.exists()
    assert not list((run / "observation-scorecard").glob(".inputs-*"))
    assert any("--decode-sondes" in argv for argv in seen)       # the sondes are still fetched and decoded


def test_the_queued_watcher_stops_without_writing_when_its_pass_loses_the_folder(tmp_path, monkeypatch):
    run, moved, seen, config = _stage(tmp_path, monkeypatch, during="--fetch-input", action="move")
    (run / "observation-scorecard").mkdir()

    class Child:
        pid = 4242

    monkeypatch.setattr(oc.subprocess, "Popen", lambda argv, **kw: Child())
    oc.queue_retry(run, {**config, "observation_delay_hours": 0})
    plan = run / "observation-scorecard" / "automatic-retry.json"
    monkeypatch.setattr(oc, "future_frames", lambda frames, config: {})
    assert oc.watch(run, plan) == 0
    assert not run.exists()
    kept = moved / "observation-scorecard"
    assert not (kept / "scorecard.json").exists()
    assert json.loads((kept / "automatic-retry-receipt.json").read_text())["status"] == "QUEUED"
    assert not list(kept.glob(".inputs-*"))
