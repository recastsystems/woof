"""The global door prices a one-card gfs_v17 forecast against the card before the mesh, the static and any download.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026, one RTX 5070 Ti, 15,610.5 MiB free of 15,841.8):
the plain global run from a GFS start downloaded and built for about 9.5 min and then the forecast stage refused the
card for memory (gfs_v17 at 120 km and 55 levels asks 20,002.4 MiB).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import cli, global_door

MIB = 1024 * 1024


def _args(tmp_path, *extra, host_memory="off"):
    return cli.build_parser().parse_args(
        ["global", "--row", "global-120km", "--cycle", "2026-10-11T12", "--work-dir", str(tmp_path / "run"),
         "--cache-dir", str(tmp_path / "cache"), "--hours", "6", "--forecast-arg=--physics-suite=gfs_v17", *extra]
        + ([f"--forecast-arg=--host-memory={host_memory}"] if host_memory else []))


@pytest.fixture
def card16(monkeypatch):
    for name in ("WOOF_GFS_V17_FP32_POOL", "GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS",
                 "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [int(15_841.8 * MIB)])
    monkeypatch.setattr(global_door, "_visible_card_free", lambda: [int(15_610.5 * MIB)])

    def no_stage(*args, **kwargs):
        raise AssertionError("a stage ran before the memory refusal")

    monkeypatch.setattr(global_door, "stage_mesh", no_stage)
    monkeypatch.setattr(global_door, "stage_static", no_stage)
    monkeypatch.setattr(cli, "run_stage", no_stage)


def test_gfs_v17_on_a_16gb_card_is_refused_before_any_stage(tmp_path, card16, monkeypatch):
    # The binary64 path (the 0.7.5 default, kept by WOOF_HEX_GFS_V17_FAST_DEFAULT=0) is the one that does not fit.
    # Under the binary32 default of a plain fast run the price fits this card (the next test); the run here held
    # that default off only when an earlier test in the same process had bound strict numerics, so it passed or
    # failed by test order (hex 0.7.7 fold, G0).
    monkeypatch.setenv("WOOF_HEX_GFS_V17_FAST_DEFAULT", "0")
    args = _args(tmp_path)
    with pytest.raises(global_door.GlobalDoorError) as refused:
        global_door.run_global(args)
    text = str(refused.value)
    assert "Not enough GPU memory" in text and "nothing was built or downloaded" in text
    assert "GPUWM_FWD_SPEED=1" in text and "--physics-row mpas" in text
    status = json.loads((Path(args.work_dir) / "status.json").read_text())
    assert status["state"] == "refused"


def test_the_fast_switch_that_fits_is_not_refused_early(tmp_path, card16, monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    value = global_door.plan(_args(tmp_path))
    assert global_door.forecast_memory_refusal(value) is None


def test_the_plain_gfs_v17_fast_default_is_not_refused_early(tmp_path, card16, monkeypatch):
    from woof.hex import numerics, turbo_controls
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(numerics, "_bound", False)
    for name, _value in turbo_controls.GFS_V17_FAST_DEFAULT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(turbo_controls.GFS_V17_FAST_DEFAULT_MARK, raising=False)
    value = global_door.plan(_args(tmp_path))
    assert turbo_controls.apply_gfs_v17_fast_default("gfs_v17")
    assert global_door.forecast_memory_refusal(value) is None


@pytest.mark.parametrize("asked, used_mib, early", [(None, 200, False), ("on", 200, False), (None, 4_000, True)])
def test_a_card_that_could_never_hold_it_is_left_to_the_door_that_takes_the_machines_memory(
        tmp_path, card16, monkeypatch, asked, used_mib, early):
    """556: the forecast door runs it with its rest in the machine's memory (woof.hex.host_memory), so it is not refused
    here first; a card somebody else uses is, by default, and the refusal names the forecast word."""
    from woof.hex import host_memory
    monkeypatch.setenv("WOOF_HEX_GFS_V17_FAST_DEFAULT", "0")
    monkeypatch.setattr(host_memory, "offered", lambda: True)
    monkeypatch.setattr(host_memory, "host_free_bytes", lambda meminfo="": 64 << 30)
    monkeypatch.setattr(global_door, "_visible_card_free", lambda: [int((15_841.8 - used_mib) * MIB)])
    words = global_door.forecast_memory_refusal(global_door.plan(_args(tmp_path, host_memory=asked)))
    assert (words is not None) is early
    if early:
        assert "--forecast-arg=--host-memory=on" in words and "Or give --host-memory on" not in words


def test_no_card_read_leaves_the_decision_to_the_forecast_door(tmp_path, card16, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = global_door.plan(_args(tmp_path))
    assert global_door.forecast_memory_refusal(value) is None


def test_a_named_card_is_left_to_the_forecast_door(tmp_path, card16):
    value = global_door.plan(_args(tmp_path, "--devices", "0"))
    assert global_door.forecast_memory_refusal(value) is None
