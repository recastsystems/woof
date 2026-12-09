"""Cloud-decision files belong to one case. The public forecast owns the capture lifetime."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import woof.hex
from woof.hex import training_smooth
from woof.hex.errors import MpasPortError


def test_ordinary_forecast_and_argument_pair(tmp_path):
    parser = argparse.ArgumentParser()
    training_smooth.add_arguments(parser)
    assert training_smooth.run(parser.parse_args([]), lambda _: 19) == 19
    for argv in (["--training-smooth", "capture"], ["--training-decisions", str(tmp_path)]):
        with pytest.raises(MpasPortError, match="together"):
            training_smooth.run(parser.parse_args(argv), lambda _: 0)


@pytest.fixture
def fake_physics(monkeypatch):
    sessions = []
    class Session:
        def __init__(self, mode, directory, **options):
            self.options = options
            self.mode, self.directory = mode, directory
            self.closed = False
            if mode == "record":
                directory.mkdir()
            sessions.append(self)

        def finish(self, receipt):
            receipt.write_text(json.dumps({"calls": 17}))

        def close(self):
            self.closed = True
    module = SimpleNamespace(start=Session)
    monkeypatch.setitem(sys.modules, "woof.hex.physics_training_smooth", module)
    monkeypatch.setattr(woof.hex, "physics_training_smooth", module, raising=False)
    return sessions


def test_capture_replay_and_case_identity(tmp_path, monkeypatch, fake_physics):
    init = tmp_path / "init.nc"
    init.write_bytes(b"April")
    weights = tmp_path / "flux.npy"
    weights.write_bytes(b"base")
    tape = tmp_path / "tape"
    args = SimpleNamespace(training_smooth="capture", training_decisions=tape, init=init, hours=1.0,
                           out=tmp_path / "control")
    monkeypatch.setenv("WOOF_HEX_SURFACE_FLUX_TABLE", str(weights))
    monkeypatch.delenv("WOOF_HEX_TRAINING_SMOOTH", raising=False)
    assert training_smooth.run(args, lambda _: 0) == 0
    captured = json.loads((args.out / "training-smooth.json").read_text())
    assert captured["calls"] == 17 and captured["tape"] == str(tape)
    assert "WOOF_HEX_TRAINING_SMOOTH" not in os.environ
    with pytest.raises(MpasPortError, match="new tape"):
        training_smooth.run(args, lambda _: 0)
    args.training_smooth = "replay"
    args.init = tmp_path / "relocated.nc"
    args.init.write_bytes(init.read_bytes())
    args.out = tmp_path / "perturbed"
    weights.write_bytes(b"perturbed")
    assert training_smooth.run(args, lambda _: 0) == 0
    assert json.loads((args.out / "training-smooth.json").read_text()) == captured
    args.init.write_bytes(b"January")
    with pytest.raises(MpasPortError, match="different forecast inputs"):
        training_smooth.run(args, lambda _: 0)
    assert len(fake_physics) == 2 and all(s.closed for s in fake_physics)


def test_failed_capture_is_retryable(tmp_path, fake_physics):
    args = SimpleNamespace(training_smooth="capture", training_decisions=tmp_path / "tape", out=tmp_path / "out")
    assert training_smooth.run(args, lambda _: 9) == 9
    assert not args.training_decisions.exists()
    assert fake_physics[0].closed
    assert training_smooth.run(args, lambda _: 0) == 0


def test_extinction_requires_its_own_captured_trajectory(tmp_path, fake_physics):
    args = SimpleNamespace(training_smooth="capture", training_decisions=tmp_path / "tape",
                           training_cloud_onset="hold-radius-and-extinction", out=tmp_path / "out")
    assert training_smooth.run(args, lambda _: 0) == 0
    assert fake_physics[-1].options == {"hold_new_cloud_radius": True, "hold_extinction_radius": True}
    args.training_smooth = "replay"
    args.training_cloud_onset = "hold-radius"
    with pytest.raises(MpasPortError, match="different forecast inputs"):
        training_smooth.run(args, lambda _: 0)


def test_snow_donor_is_independent_of_cloud_radius(tmp_path, fake_physics):
    parser = argparse.ArgumentParser()
    training_smooth.add_arguments(parser)
    args = parser.parse_args(["--training-snow-donor","hold-trace"])
    with pytest.raises(MpasPortError, match="training trajectory"):
        training_smooth.run(args, lambda _: 0)
    args = SimpleNamespace(training_smooth="capture", training_decisions=tmp_path/"tape",
                           training_snow_donor="hold-trace", out=tmp_path/"out")
    assert training_smooth.run(args, lambda _: 0) == 0
    assert fake_physics[-1].options == {"hold_trace_snow_donor": True}
    args.training_smooth = "replay"
    args.training_snow_donor = "live"
    with pytest.raises(MpasPortError, match="different forecast inputs"):
        training_smooth.run(args, lambda _: 0)
