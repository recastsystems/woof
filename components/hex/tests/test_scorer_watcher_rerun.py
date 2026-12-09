"""The queued observation scorer never writes into a run folder that was removed or replaced.

THE BREAKAGE THIS PREVENTS (a 60 km case run on 1 Dec 2026): the first arm's scorer
watcher was still fetching ASOS and IGRA after the arm ended; the second arm's work folder was cleared, the watcher
wrote <work>/forecast/observation-scorecard again, and the second forecast stopped on "output root must be absent".
Host-only: discovery and scoring are stand-ins; no archive is read."""
from __future__ import annotations

import json
import shutil

import pytest

from woof.hex import observation_scorecard as oc

START = "2024-05-21_00:00:00"
FRAMES = [{"valid_time": "2024-05-21_01:00:00", "history": "history.2024-05-21_01.00.00.nc"}]


def _queue(run, monkeypatch):
    """queue_retry as the forecast door calls it, with the detached process replaced by a stand-in."""
    (run / "observation-scorecard").mkdir(parents=True)
    started = []

    class Child:
        pid = 4242

    monkeypatch.setattr(oc.subprocess, "Popen", lambda argv, **kw: started.append(argv) or Child())
    oc.queue_retry(run, {"start": START, "observation_delay_hours": 0})
    assert started
    return run / "observation-scorecard" / "automatic-retry.json"


def test_a_watcher_whose_run_folder_was_replaced_scores_nothing_and_writes_nothing(tmp_path, monkeypatch):
    run = tmp_path / "forecast"
    plan = _queue(run, monkeypatch)
    token = json.loads(plan.read_text()).get("watcher_token")
    scored = []

    def discover(folder, config):
        # The second arm clears the work folder and its forecast makes a new output root while the watcher starts.
        shutil.rmtree(run)
        run.mkdir()
        (run / "history.2024-05-21_00.00.00.nc").write_bytes(b"new run")
        return config, FRAMES

    monkeypatch.setattr(oc, "discover", discover)
    monkeypatch.setattr(oc, "score", lambda *a, **k: scored.append(a) or {"status": "MEASURED"})
    monkeypatch.setattr(oc, "future_frames", lambda frames, config: {})
    assert oc.watch(run, plan) == 0
    assert scored == []
    assert sorted(p.name for p in run.iterdir()) == ["history.2024-05-21_00.00.00.nc"]
    assert token


def test_score_does_not_make_a_run_folder_that_is_gone(tmp_path, monkeypatch):
    run = tmp_path / "forecast"
    monkeypatch.setattr(oc, "discover", lambda folder, config: ({"start": START}, FRAMES))
    with pytest.raises(FileNotFoundError, match="is gone"):
        oc.score(run, config={"start": START})
    assert not run.exists()


def test_a_watcher_with_its_plan_in_place_still_scores(tmp_path, monkeypatch):
    run = tmp_path / "forecast"
    plan = _queue(run, monkeypatch)
    scored = []
    monkeypatch.setattr(oc, "discover", lambda folder, config: (config, FRAMES))
    monkeypatch.setattr(oc, "score", lambda *a, **k: scored.append(k.get("leads")) or {"status": "MEASURED"})
    monkeypatch.setattr(oc, "future_frames", lambda frames, config: {})
    assert oc.watch(run, plan) == 0
    assert scored == [{1}]
    receipt = json.loads((run / "observation-scorecard" / "automatic-retry-receipt.json").read_text())
    assert receipt["status"] == "MEASURED"
