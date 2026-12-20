"""``woof downscale --restart``: the parts of a child restart that need no card.

The GPU half -- a child stopped after a checkpoint and continued, frame for
frame against its unbroken run -- is measured on a card; these hold the
admission, location, clock and refusal logic it stands on
(:mod:`woof.offline_child_resume`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import offline_child_resume as resume_child
from woof.offline_child import CHILD_REPORT_PIPELINE, OfflineChildContractError

START = datetime(2026, 3, 2, 12, 0, 0)


def _stopped_child(folder: Path, *, result="FAIL") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "downscale-plan.json").write_text("{}", encoding="utf-8")
    (folder / "child.toml").write_text("dt = 15.0\n", encoding="utf-8")
    report = {"result": result, "pipeline": CHILD_REPORT_PIPELINE}
    if result != "PASS":
        report["stop"] = {"summary": "stopped by request (SIGTERM)"}
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def _checkpoint(folder: Path, minutes: int, grid_id: int = 2) -> Path:
    from woof.io.restart import restart_filename

    path = folder / restart_filename(START + timedelta(minutes=minutes),
                                     domain=f"d{grid_id:02d}")
    path.write_bytes(b"checkpoint-" + str(minutes).encode())
    return path


# -- the step a checkpoint is, and the clock carried to it -------------------

def test_checkpoint_step_is_a_whole_number_of_steps():
    assert resume_child.checkpoint_step(900.0, 15.0) == 60
    assert resume_child.checkpoint_step(10.0, 10.0 / 3.0) == 3
    assert resume_child.checkpoint_step(905.0, 15.0) is None


def _child_clock(steps: int, *, dt=15.0, lbc=900.0):
    from woof.offline_child_run import _child_boundary_clock

    cfg = SimpleNamespace(dt=dt, grid_id=2)
    return _child_boundary_clock(cfg, lbc_interval_seconds=lbc, steps=steps,
                                 output_steps=60)


def _drive(clock, first: int, last: int) -> list[tuple[int, bytes]]:
    """The runner's own per-step recurrence, recording what a solve sees."""
    seen = []
    for _ in range(first, last + 1):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        seen.append((clock.ticks, np.float32(clock.dtbc_launch_fp32).tobytes()))
        clock.advance()
    return seen


@pytest.mark.parametrize("dt,lbc,stop", [(15.0, 900.0, 60), (15.0, 900.0, 77),
                                         (10.0 / 3.0, 300.0, 271)])
def test_seek_child_clock_continues_the_unbroken_clock_bit_for_bit(dt, lbc, stop):
    steps = 4 * int(round(lbc / dt))
    unbroken = _child_clock(steps, dt=dt, lbc=lbc)
    whole = _drive(unbroken, 1, steps)
    resumed = _child_clock(steps, dt=dt, lbc=lbc)
    resume_child.seek_child_clock(resumed, stop)
    assert resumed.step_count == stop
    assert resumed.ticks == stop * resumed.spec.step_ticks
    assert _drive(resumed, stop + 1, steps) == whole[stop:]
    assert resumed.ticks == unbroken.ticks
    assert resumed.dtbc_fp32.tobytes() == unbroken.dtbc_fp32.tobytes()


def test_seek_child_clock_refuses_a_clock_already_moved():
    clock = _child_clock(240)
    _drive(clock, 1, 3)
    with pytest.raises(ValueError):
        resume_child.seek_child_clock(clock, 10)


# -- the frames a restart keeps ----------------------------------------------

def _frames(folder: Path, minutes) -> list[Path]:
    from woof.io.wrfout import wrfout_filename

    paths = []
    for minute in minutes:
        path = folder / wrfout_filename(START + timedelta(minutes=minute),
                                        domain_id=2)
        path.write_bytes(b"frame")
        paths.append(path)
    return paths


def test_kept_frames_are_every_frame_up_to_the_checkpoint(tmp_path):
    written = _frames(tmp_path, (0, 15, 30, 45))
    kept = resume_child.kept_frames(tmp_path, start=START, grid_id=2,
                                    output_steps=60, dt=15.0, step=120)
    assert kept == written[:3]


def test_kept_frames_refuses_a_hole_before_the_checkpoint(tmp_path):
    _frames(tmp_path, (0, 30))
    with pytest.raises(OfflineChildContractError, match="1 of them are not"):
        resume_child.kept_frames(tmp_path, start=START, grid_id=2,
                                 output_steps=60, dt=15.0, step=120)


# -- the folder a restart continues -------------------------------------------

def test_restart_refuses_a_folder_that_is_not_there(tmp_path):
    with pytest.raises(OfflineChildContractError, match="no such directory"):
        resume_child.stopped_child_at(tmp_path / "absent")


def test_restart_refuses_a_folder_that_holds_no_child(tmp_path):
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(OfflineChildContractError,
                       match="does not hold a downscaled child"):
        resume_child.stopped_child_at(tmp_path)


def test_restart_refuses_a_child_that_finished(tmp_path):
    _stopped_child(tmp_path, result="PASS")
    with pytest.raises(OfflineChildContractError, match="reached its last frame"):
        resume_child.stopped_child_at(tmp_path)


def test_restart_takes_a_stopped_child_and_refuses_a_running_one(tmp_path):
    from woof import ownership
    from woof.offline_child import output_owner_path

    _stopped_child(tmp_path)
    assert resume_child.stopped_child_at(tmp_path).result == "FAIL"
    held = ownership.claim(output_owner_path(tmp_path), purpose="downscale output")
    try:
        with pytest.raises(OfflineChildContractError, match="is in use by"):
            resume_child.claim_stopped_child(tmp_path)
    finally:
        held.release()
    claim = resume_child.claim_stopped_child(tmp_path)
    claim.release()


# -- which checkpoint -----------------------------------------------------------

def _header(path):
    return {"elapsed_seconds": 0.0}


def test_latest_is_the_newest_checkpoint_that_reads_whole(tmp_path):
    _stopped_child(tmp_path)
    older = _checkpoint(tmp_path, 15)
    torn = _checkpoint(tmp_path, 30)

    def validate(path):
        if path == torn:
            raise ValueError("member 'state/u' disagrees with its manifest")

    path, skipped = resume_child.locate_child_checkpoint(
        tmp_path, "latest", grid_id=2, validate=validate, read_header=_header)
    assert path == older
    assert len(skipped) == 1 and "disagrees with its manifest" in skipped[0]


def test_latest_refuses_a_child_with_no_checkpoint(tmp_path):
    _stopped_child(tmp_path)
    with pytest.raises(OfflineChildContractError, match="no checkpoint of this child"):
        resume_child.locate_child_checkpoint(tmp_path, "latest", grid_id=2)


def test_latest_refuses_when_no_checkpoint_reads_whole(tmp_path):
    _stopped_child(tmp_path)
    _checkpoint(tmp_path, 15)

    def validate(path):
        raise ValueError("truncated")

    with pytest.raises(OfflineChildContractError, match="failed validation"):
        resume_child.locate_child_checkpoint(
            tmp_path, "latest", grid_id=2, validate=validate,
            read_header=_header)


def test_a_named_checkpoint_must_be_this_childs_own(tmp_path):
    child = _stopped_child(tmp_path / "child")
    elsewhere = tmp_path / "parent"
    elsewhere.mkdir()
    parent = _checkpoint(elsewhere, 15, grid_id=2)
    other_grid = _checkpoint(child, 15, grid_id=3)
    for path in (parent, other_grid):
        with pytest.raises(OfflineChildContractError,
                           match="not one of this child's own"):
            resume_child.locate_child_checkpoint(
                child, str(path), grid_id=2, validate=lambda p: None)


def test_a_named_half_written_checkpoint_is_refused(tmp_path):
    child = _stopped_child(tmp_path)
    path = _checkpoint(child, 15)
    # The engine's own validator, on bytes that are no archive at all.
    with pytest.raises(OfflineChildContractError, match="cannot be continued from"):
        resume_child.locate_child_checkpoint(child, str(path), grid_id=2)


# -- the checkpoint held to this child ------------------------------------------

def _admit(monkeypatch, tmp_path, header, *, mismatch=None, steps=240):
    from woof.io import restart

    path = _checkpoint(_stopped_child(tmp_path), 30)
    monkeypatch.setattr(restart, "read_restart_header", lambda p: header)

    def config_match(stored, cfg, where):
        if mismatch is not None:
            raise restart.RestartMismatchError(mismatch)

    monkeypatch.setattr(restart, "_require_config_match", config_match)
    cfg = SimpleNamespace(dt=15.0, grid_id=2)
    return resume_child.admit_child_checkpoint(
        path, cfg, steps=steps, requested="latest")


def test_admission_reads_the_step_off_the_checkpoint(monkeypatch, tmp_path):
    admitted = _admit(monkeypatch, tmp_path,
                      {"config": {}, "elapsed_seconds": 1800.0})
    assert admitted.step == 120
    assert admitted.receipt()["checkpoint_sha256"] == admitted.sha256
    assert len(admitted.sha256) == 64


def test_admission_refuses_another_childs_configuration(monkeypatch, tmp_path):
    with pytest.raises(OfflineChildContractError,
                       match="does not belong to this child: .*nx differs"):
        _admit(monkeypatch, tmp_path, {"config": {}, "elapsed_seconds": 900.0},
               mismatch="restart config field nx differs")


@pytest.mark.parametrize("elapsed,words", [
    (905.0, "not a whole number"), (0.0, "the child's start"),
    (3600.0, "the child's last step")])
def test_admission_refuses_a_clock_this_child_cannot_continue(
        monkeypatch, tmp_path, elapsed, words):
    with pytest.raises(OfflineChildContractError, match=words):
        _admit(monkeypatch, tmp_path, {"config": {}, "elapsed_seconds": elapsed})


def test_admission_refuses_a_header_with_no_configuration(monkeypatch, tmp_path):
    with pytest.raises(OfflineChildContractError, match="no configuration echo"):
        _admit(monkeypatch, tmp_path, {"elapsed_seconds": 900.0})


# -- the doors ------------------------------------------------------------------

def test_downscale_refuses_restart_with_a_flag_that_moves_the_child(tmp_path):
    from woof.downscale import _require_same_derived_child

    recorded = tmp_path / "child.toml"
    recorded.write_text("nx = 60\nny = 60\n", encoding="utf-8")
    _require_same_derived_child(recorded, "nx = 60\nny = 60\n")
    with pytest.raises(OfflineChildContractError,
                       match="line 2: 'ny = 60' there, 'ny = 90' now"):
        _require_same_derived_child(recorded, "nx = 60\nny = 90\n")
    with pytest.raises(OfflineChildContractError, match="is missing"):
        _require_same_derived_child(tmp_path / "absent.toml", "nx = 60\n")


def _downscale_args(argv):
    from woof.downscale import register_cli

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())
    return parser.parse_args(["downscale", *argv])


def test_downscale_restart_is_parsed_and_absent_by_default(tmp_path):
    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c")])
    assert args.restart is None
    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c"), "--restart", "latest"])
    assert args.restart == "latest"


def test_downscale_refuses_restart_with_dry_run(tmp_path):
    from woof.downscale import downscale_main

    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c"), "--restart",
                            "latest", "--dry-run", "--render-products", "none"])
    with pytest.raises(OfflineChildContractError, match="--dry-run plans a new one"):
        downscale_main(args)
    assert not (tmp_path / "c").exists()


def test_downscale_refuses_restart_of_a_following_child(tmp_path):
    from woof.downscale import downscale_main

    args = _downscale_args([str(tmp_path), "--point", "38,-97", "--child-size",
                            "60,60", "--follow", "fixed", "--out",
                            str(tmp_path / "c"), "--restart", "latest",
                            "--render-products", "none"])
    with pytest.raises(OfflineChildContractError, match="chain of segments"):
        downscale_main(args)


def test_runner_door_takes_restart():
    from woof.offline_child_run import _CAPABILITIES, _parser

    args = _parser().parse_args([
        "--parent-history", "a.nc", "b.nc", "--parent-restart", "r.npz",
        "--child-config", "c.toml", "--parent-grid-ratio", "3",
        "--i-parent-start", "10", "--j-parent-start", "10",
        "--max-boundary-interval-seconds", "900", "--outdir", "o",
        "--restart", "latest"])
    assert args.restart == "latest"
    assert _CAPABILITIES["restart"] == "own-checkpoint-continuation"


def test_gpuwm_resume_sends_a_stopped_child_to_downscale_restart(tmp_path):
    from woof.resume import offline_child_resume_refusal, offline_child_run_at

    _stopped_child(tmp_path)
    _frames(tmp_path, (0, 15))
    without = offline_child_resume_refusal(offline_child_run_at(tmp_path))
    assert "fresh --out" in without and "--restart" in without
    _checkpoint(tmp_path, 15)
    with_checkpoint = offline_child_resume_refusal(offline_child_run_at(tmp_path))
    assert "--restart latest" in with_checkpoint
    assert "gpuwmrst_d02_2026-03-02_12_15_00.npz" in with_checkpoint
