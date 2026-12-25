# SPDX-License-Identifier: Apache-2.0
"""One setting names the card queue of every hillclimb job, and none is needed: the visible card is used.

THE BREAKAGE THESE PREVENT: a start correction refused for want of a queue runner on a machine that has a card and no
queue, one job reading a setting another job's guide names differently, and the documented climb refused by a limit
nobody set (woof hex 0.7.13: 4 card-hours against an estimate of 10 for the 20 default cases).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex.hillclimb import bench_correction as BC
from woof.hex.hillclimb import climb as C
from woof.hex.hillclimb import pool


@pytest.fixture(autouse=True)
def _no_queue(monkeypatch):
    for key in (pool.ENV, *pool.OLDER, pool.IN_LEASE, pool.NO_LEASE, "WOOF_HEX_HILLCLIMB_FAST_POOL",
                "CARD_QUEUE_CARDS", "WOOF_CARD_QUEUE_PREFIX", *pool.RDA_PYTHON, *pool.RDA_PATH):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WOOF_CARD_QUEUE_PREFIX", "")


def _runner(tmp_path: Path) -> Path:
    path = tmp_path / "queue"
    path.write_text("#!/bin/sh\nshift 9\nexec \"$@\"\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_the_correction_runs_on_the_visible_card_without_a_queue(tmp_path, monkeypatch):
    seen = tmp_path / "seen"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    argv = BC.card_argv(["sh", "-c", f'echo "$@" > {seen}', "driver"], 2, tmp_path / "log", tmp_path / "stamp")
    assert BC.pool_runner(BC.DEFAULTS)(argv, {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "3"}) == 0
    assert seen.read_text().split() == ["--gpus", "3,3"]


def test_the_correction_finds_the_card_a_uuid_names(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '0, GPU-aaaa, 16384'\necho '1, GPU-bbbb, 32768'\n", encoding="utf-8")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert BC.visible_card({"CUDA_VISIBLE_DEVICES": "GPU-bbbb"}) == "1"
    assert BC.visible_card({}, 28000) == "1"        # unset: the first card that holds the run
    assert BC.visible_card({}, 9000) == "0"
    with pytest.raises(BC.CorrectionRefused, match="no card nvidia-smi lists"):
        BC.visible_card({"CUDA_VISIBLE_DEVICES": "GPU-cccc"})


def test_every_job_reads_one_setting_in_both_its_forms(tmp_path, monkeypatch):
    from woof.hex.hillclimb import bench_run
    want = dict(est_s=60, vram_mib=100, host_mib=200)
    assert pool.prefix("job", **want) == [] and not pool.in_use()
    runner = _runner(tmp_path)
    for name in (pool.ENV, pool.OLDER[0]):
        monkeypatch.setenv(name, str(runner))
        assert pool.prefix("job", **want) == [str(runner), "job", "--cards", "1", "--vram-mib", "100", "--host-mib",
                                              "200", "--est", "60", "--"]
        monkeypatch.setenv(name, "q {name} {vram} {host} {est} --")
        assert pool.prefix("job", **want) == ["q", "job", "100", "200", "60", "--"]
        assert bench_run.pool_prefix("case", 60)[:2] == ["q", "case"] and pool.in_use()
        monkeypatch.setenv(pool.IN_LEASE, "1")      # its caller holds the card
        assert pool.prefix("job", **want) == [] and not pool.in_use()
        monkeypatch.delenv(pool.IN_LEASE)
        monkeypatch.delenv(name)


def test_the_correction_goes_through_the_named_queue(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(BC.subprocess, "run", lambda argv, env=None: calls.append(argv) or type("R", (), {"returncode": 0}))
    monkeypatch.setenv(pool.ENV, "q {name} --")
    assert BC.pool_runner(BC.DEFAULTS)(["driver"], {}) == 0
    assert calls == [["q", BC.POOL_NAME, "--", "driver"]]


def test_one_name_for_the_python_with_woof_rda(monkeypatch):
    from woof.hex.hillclimb import bench_truth
    monkeypatch.setenv(pool.RDA_PYTHON[0], "/opt/rda/bin/python")
    assert bench_truth.rda_ingest_command()[0] == "/opt/rda/bin/python"
    with pytest.raises(BC.CorrectionRefused, match="/opt/rda/bin/python could not be run"):
        BC.locate_woof_rda()


def test_a_climb_has_no_limit_unless_one_is_given(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "_card_mib", lambda free=False: 32_607)
    climb = C.Climb(tmp_path / "climb")
    assert climb.left_card_hours() is None and climb.stop_reason() is None
    climb.log("run", recipe_id="r", card_seconds=90 * 3600.0, seconds_per_case=300.0)
    assert climb.stop_reason() is None and climb.status()["left_card_hours"] is None
    assert climb._estimate_seconds(20) == 20 * 300.0      # its own last runs
    # the first run's estimate is the measured rate of the card's class, not a guess of 30 minutes a case
    assert 300 < C.Climb(tmp_path / "fresh")._estimate_seconds(1) < 900


def test_a_climb_folder_of_an_older_version_loses_the_limit_it_never_asked_for(tmp_path):
    for folder, budget, est, left in (("old", 4.0, 1800, None), ("asked", 6.0, 1800, 6.0)):
        path = tmp_path / folder
        path.mkdir()
        (path / C.CONFIG).write_text(json.dumps({"budget_card_hours": budget, "est_seconds_per_case": est}))
        assert C.Climb(path).left_card_hours() == left
