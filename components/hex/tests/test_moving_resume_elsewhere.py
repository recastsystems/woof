"""A storm-following region whose machine went away goes on from its folder put back on another one, along its track.

The worker stores the run folder as it goes and puts it back at the same place on the next machine (hex_restart
MovingRestarts in the site worker), then runs the same command with --resume. No process of the first machine is left:
the controller died mid-segment, and its newest durable seal is the carrier the run goes on from."""
import json
import os
from types import SimpleNamespace

import pytest

from woof.hex import moving_run


def put_back_seal(control, seconds, written):
    control.mkdir(parents=True, exist_ok=True)
    seal = control / f"seal-{seconds:09d}.pkl"
    seal.write_bytes(b"carrier" * 64)
    seal.with_suffix(".pkl.json").write_text(json.dumps({"time_seconds": seconds, "bytes": seal.stat().st_size}))
    for path in (seal, seal.with_suffix(".pkl.json")):
        os.utime(path, (written, written))      # the first machine's times, as the worker puts them back
    return seal


def test_a_run_put_back_on_another_machine_goes_on_from_its_newest_seal_with_its_track(tmp_path):
    segment = tmp_path / "segments" / "001"
    put_back_seal(segment / "control", 21600, 1_000)
    newest = put_back_seal(segment / "control", 43200, 2_000)
    # A seal the first machine had begun and not finished has no receipt: it is not a carrier.
    (segment / "control" / "seal-000050400.pkl").write_bytes(b"half")
    controller = object.__new__(moving_run.Controller)
    controller.a = SimpleNamespace(resume=True, member_fallback=False)
    controller.duration = 86400
    frames = (0, 21600, 43200, 46800, 50400)
    controller.state = dict(t=50400, t_seen=50400, boundary=str(tmp_path / "resident-handoff"),
                            segments=[dict(index=1, path=str(segment), member="m002", begin_seconds=21600)],
                            frames=[dict(model_seconds=t, fix=dict(lat=20 + t / 21600, lon=-60 - t / 21600))
                                    for t in frames],
                            pending_move=dict(target="m003"))
    controller.session = SimpleNamespace(fixes=[SimpleNamespace(seconds=t) for t in frames],
                                         decisions=[SimpleNamespace(seconds=t) for t in frames])
    events = []
    controller.event = lambda kind, **data: events.append((kind, data))
    controller.save = lambda: None

    class LaunchReached(Exception):
        pass

    def launch(kind):
        assert kind == "recover"
        assert controller.state["boundary"] == str(newest)
        assert controller.state["t"] == 43200
        # The track as it stood at the carrier: its fixes and decisions after it are made again from the frames.
        assert [f["model_seconds"] for f in controller.state["frames"]] == [0, 21600, 43200]
        assert controller.state["frames"][-1]["fix"] == dict(lat=22.0, lon=-62.0)
        assert [f.seconds for f in controller.session.fixes] == [0, 21600, 43200]
        assert controller.state["pending_move"] is None
        raise LaunchReached

    controller.launch = launch
    with pytest.raises(LaunchReached):
        controller.run()
    assert controller.state["segments"][0]["rc"] == "controller-lost"
    assert ("rewind-tracking-to-carrier", dict(t=43200, frames_discarded=2)) in events
