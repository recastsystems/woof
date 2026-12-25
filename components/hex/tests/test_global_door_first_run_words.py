"""What a first run reads from `woof hex global` (a fresh install of 0.7.5 met each of these):

1. --help showed [--work-dir WORK_DIR] as optional, and the plain command without it exited 2 with
   "--work-dir is required": the help line now says required (except with --list), and the refusal names every
   missing flag with an example.
2. With GPUWM_FWD_SPEED=1 the first line still read "runs in binary64 unless GPUWM_FWD_SPEED=1": it now says which
   precision THIS run uses.
3. --physics-row's help and doctor called the MPAS suite "the hex default"; a plain global run from a gfs_v17 start
   source runs gfs_v17. CPU.
"""
from __future__ import annotations

import argparse

import pytest

from woof.hex import global_door


def _parser():
    parser = argparse.ArgumentParser()
    global_door._add_common(parser)
    return parser


def test_help_says_the_three_flags_are_required_and_names_no_mpas_default():
    text = _parser().format_help()
    options = text[text.index("\n  --"):]
    for flag in ("--row", "--cycle", "--work-dir"):
        line = options[options.index("\n  " + flag + " "):]
        assert "required (except with --list)" in " ".join(line.split()[:12]), flag
    assert "the hex default" not in text


def test_the_refusal_names_every_missing_flag(monkeypatch):
    args = _parser().parse_args([])
    args.list = False
    with pytest.raises(global_door.GlobalDoorError) as error:
        global_door.run_global(args)
    words = str(error.value)
    assert "--row and --cycle and --work-dir are required" in words and "--work-dir runs/" in words
    args = _parser().parse_args(["--row", "global-120km", "--cycle", "2026-12-04T00"])
    args.list = False
    with pytest.raises(global_door.GlobalDoorError, match="--work-dir is required"):
        global_door.run_global(args)


@pytest.mark.parametrize("env,words", [
    ({}, "This run's column physics is binary64 (WOOF_HEX_FAST_DEFAULT=0"),
    ({"GPUWM_FWD_SPEED": "1"}, "This run's column physics is binary32 (GPUWM_FWD_SPEED=1"),
    ({"GPUWM_FWD_SPEED": "1", "WOOF_HEX_GFS_V17_FAST_DEFAULT": "1"},
     "This run's column physics is binary32, the default"),
    ({"WOOF_GFS_V17_FP32_POOL": "1"}, "This run's GFS physics state is binary32"),
])
def test_the_first_line_names_the_precision_this_run_uses(env, words):
    assert words in global_door._gfs_v17_precision_words(env)


def test_doctor_does_not_call_the_mpas_route_the_hex_default():
    from pathlib import Path
    import woof.hex
    text = (Path(woof.hex.__file__).parent / "doctor.py").read_text(encoding="utf-8")
    assert "the MPAS-physics route (the hex default)" not in text


class _Status:
    def __init__(self):
        self.notes = []

    def note(self, text):
        self.notes.append(text)


def test_a_refused_attempts_folder_moves_aside_so_the_same_command_runs_again(tmp_path):
    """A fresh install of 0.7.5: after "Not enough GPU memory" the same command exited 2 with "--out .../forecast
    exists"; the refused attempt had left only its receipt and timeline."""
    from woof.hex.forecast_resume import settle
    forecast = tmp_path / "forecast"
    forecast.mkdir()
    (forecast / "forecast-receipt.json").write_text("{}")
    (forecast / "timeline.jsonl").write_text("")
    (tmp_path / "forecast.physics-init.nc").write_text("x")
    status = _Status()
    assert settle(["forecast", "--out", str(forecast)], status.note) and not forecast.exists()
    aside = next(tmp_path.glob("forecast.earlier-attempt-*Z"))
    assert (aside / "forecast-receipt.json").is_file()
    assert (tmp_path / (aside.name + ".physics-init.nc")).is_file()
    assert status.notes and "wrote no hour" in status.notes[0]


def test_an_orphan_physics_init_moves_aside(tmp_path):
    """An attempt stopped after its physics initialization and before its forecast folder left only
    forecast.physics-init.nc, and the forecast door refused 'physics initialization destination already exists'."""
    forecast = tmp_path / "forecast"
    (tmp_path / "forecast.physics-init.nc").write_text("x")
    status = _Status()
    global_door._orphans_aside(forecast, status)
    assert not (tmp_path / "forecast.physics-init.nc").exists()
    moved = list(tmp_path.glob("forecast.unstarted-*.physics-init.nc"))
    assert len(moved) == 1 and status.notes


def test_run_global_settles_its_forecast_folder_before_the_forecast(tmp_path):
    import inspect
    src = inspect.getsource(global_door.run_global)
    assert "settle(command, status.note)" in src and "_orphans_aside(" in src


def test_forecast_hook_prints_terminal_line_for_future_frames(tmp_path, capsys, monkeypatch):
    """REVIEW 6 call-site test: forecast_hook prints OBSERVATIONS NOT YET OBSERVABLE with ready time and score command."""
    from woof.hex import observation_scorecard as obs

    out = tmp_path / "forecast"
    out.mkdir()
    init = tmp_path / "init.nc"
    init.write_bytes(b"")
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"")
    future_valid = "2099-01-01T06:00:00Z"
    monkeypatch.setattr(obs, "discover", lambda d, c: ({**c, "references": [], "thresholds_mm": [1.0], "widths_km": [9.0]}, [{"valid_time": future_valid, "history": str(out / "h.nc"), "lead_hours": 6.0}]))
    res = obs.forecast_hook(out, init=init, grid=grid, start="2099-01-01_00:00:00")
    assert res["status"] == "NOT_YET_OBSERVABLE"
    captured = capsys.readouterr().out
    assert "OBSERVATIONS NOT YET OBSERVABLE" in captured
    assert f"woof hex score {out}" in captured
