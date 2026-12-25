"""A SIGTERM to the forecast door stops the forecast in seconds, in setup and while it steps (woof.hex.stop_signal).

THE BREAKAGE (E4 moving case, 17 Dec 2026): a move decided at the first frame stops the first forecast and
starts the run on the new member at 0 s (moving_run.Controller.start_over). The forecast ignored the controller's
SIGTERM for the whole 60 s grace and was killed (61 s of card time): the class thread kept waiting for the controller's
verdict at the 0.5 h frame while the coordinator joined it, and the door then waited for its store follower to keep
F000.

Each case runs a stand-in forecast in a child process through the real forecast door (forecast_door.run_forecast,
with the route replaced by a CPU loop), the real store-follower bookkeeping (a slow follower of its own session, as
start_store_follower starts it), the real moving control (MovingControl.at_frame waiting for a verdict) and the real
signal path: the child is started and stopped as the moving controller starts and stops a segment
(moving_run.start_child, moving_run.stop_process_tree: SIGTERM, then SIGKILL when the grace runs out). The
class-verdict case without a follower holds each cause apart: its coordinator joins the class thread after a failure
as run_lts_classes does, so the old door outlives the grace there with no follower to wait for.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals and process groups")

#: A few seconds: the step in hand, the history writes in flight and the door's own records.
STOP_SECONDS = 5.0
#: The controller's grace in these tests; the old door outlives it (it waits for its follower).
GRACE_SECONDS = 15.0

FAKE = textwrap.dedent('''
    import contextlib, json, os, subprocess, sys, threading, time
    from pathlib import Path
    from types import SimpleNamespace

    from woof.hex import forecast_door
    from woof.hex.moving_control import AWAIT_NAME, MovingControl
    try:
        from woof.hex import stop_signal
    except ImportError:          # a door without step-boundary stops: the loop has no boundary to declare
        stop_signal = None

    mode, out, marks, with_follower = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "1"
    CHUNKS, CHUNK = 20, b"x" * 1024


    def mark(name):
        (marks / name).write_text(str(time.time()))


    def write_frame(step):
        # A history frame written in pieces, then renamed into place: one cut mid-write leaves a .partial.
        partial = out / f"history.{step:05d}.nc.partial"
        with partial.open("wb") as stream:
            for _ in range(CHUNKS):
                stream.write(CHUNK)
                stream.flush()
                time.sleep(0.002)
        partial.replace(out / f"history.{step:05d}.nc")


    def frame_verdict(step):
        control = MovingControl(out / "control")
        (out / "control" / AWAIT_NAME).write_text(json.dumps({"from_seconds": 0, "timeout_seconds": 300}))
        return control.at_frame(model_seconds=step * 60.0, final=False, seal=lambda path: {"bytes": 0})


    def fake_route(arguments):
        out.mkdir()
        # The store follower as start_store_follower starts it (its own session), keeping F000 slowly; and the
        # door's SIGTERM handling as start_store_follower takes it.
        # Without a follower to wait for, one that has already ended: the door still took SIGTERM when it started it.
        follower = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({300 if with_follower else 0})"],
                                    start_new_session=True)
        (marks / "follower.pid").write_text(str(follower.pid))
        if not with_follower:
            follower.wait()
        forecast_door._STORE_FOLLOWERS.append((follower, out))
        forecast_door._stop_on_sigterm()
        if mode == "setup":
            mark("ready")
            began = time.monotonic()
            while time.monotonic() - began < 120:     # setup: host work, no step loop yet
                sum(range(20000))
            return 0
        loop = stop_signal.stepping("fake") if stop_signal is not None else contextlib.nullcontext()
        with loop:
            for step in range(100000):
                write_frame(step)
                if step == 3:
                    if mode == "stepping":
                        mark("ready")
                    elif mode == "verdict":          # the frame waits for the controller on the step thread
                        mark("ready")
                        frame_verdict(step)
                    elif mode == "class-verdict":    # ... on a class thread, the coordinator waiting for it
                        worker = threading.Thread(target=frame_verdict, args=(step,), daemon=True)
                        worker.start()
                        mark("ready")
                        try:
                            while worker.is_alive():
                                worker.join(0.2)
                        except BaseException:
                            worker.join(60)          # as run_lts_classes joins its classes after a failure
                            raise
                if stop_signal is not None:
                    loop.boundary(step=step, model_seconds=step * 60.0)
        return 0


    forecast_door._run_forecast_with_outputs = fake_route
    arguments = SimpleNamespace(out=str(out), physics_suite=None, waves="off", waves_options="{}", preflight=False)
    sys.exit(forecast_door.run_forecast(arguments))
''')


def _source_root() -> Path:
    import woof.hex

    return Path(woof.hex.__file__).resolve().parent.parent.parent


def _follower_gone(marks: Path) -> None:
    path = marks / "follower.pid"
    if path.is_file():
        try:
            os.kill(int(path.read_text()), signal.SIGKILL)
        except (ProcessLookupError, ValueError):
            pass


@pytest.mark.parametrize("mode,follower", [("setup", True), ("stepping", True), ("verdict", True),
                                           ("class-verdict", True), ("class-verdict", False)])
def test_a_sigterm_stops_the_forecast_door_in_seconds(tmp_path, mode, follower):
    from woof.hex.moving_run import start_child, stop_process_tree

    script = tmp_path / "fake_forecast.py"
    script.write_text(FAKE, encoding="utf-8")
    out, marks = tmp_path / "fc", tmp_path / "marks"
    marks.mkdir()
    env = dict(os.environ, PYTHONPATH=str(_source_root()), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    log = (tmp_path / "forecast.log").open("wb")
    proc = start_child([sys.executable, str(script), mode, str(out), str(marks), "1" if follower else "0"],
                       stdout=log, env=env)
    try:
        began = time.monotonic()
        while not (marks / "ready").is_file():
            assert proc.poll() is None, (tmp_path / "forecast.log").read_text(errors="replace")
            assert time.monotonic() - began < 60, "the stand-in forecast never reached its stop point"
            time.sleep(0.05)
        time.sleep(0.3)                      # inside the setup loop, the step loop or the frame's verdict wait
        sent = time.monotonic()
        stopped = stop_process_tree(proc, grace_seconds=GRACE_SECONDS)
        took = time.monotonic() - sent
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        _follower_gone(marks)
        log.close()
    text = (tmp_path / "forecast.log").read_text(errors="replace")
    assert took <= STOP_SECONDS, f"{took:.1f} s from SIGTERM to exit (rc {proc.returncode})\n{text[-3000:]}"
    assert proc.returncode == 128 + signal.SIGTERM, text[-3000:]
    # The controller's own record of the stop (its log line child-stopped).
    assert isinstance(stopped, dict) and not stopped["killed"] and stopped["seconds"] <= STOP_SECONDS, stopped
    # A receipt beside the history says it was stopped, where and how fast.
    receipt = json.loads((out / "forecast-stopped.json").read_text())
    assert receipt["signal"] == "SIGTERM" and receipt["rc"] == 143
    assert receipt["seconds_to_stop"] <= STOP_SECONDS
    if mode == "setup":
        assert receipt["where"]["where"] == "setup"
    else:
        assert receipt["where"]["where"] == "step boundary" and receipt["where"]["step"] >= 3
    # Every frame begun was finished: none was cut mid-write.
    assert not list(out.glob("*.partial"))
    assert all(frame.stat().st_size == 20 * 1024 for frame in out.glob("history.*.nc"))
    if mode.endswith("verdict"):
        rows = [json.loads(line) for line in (out / "control" / "progress.jsonl").read_text().splitlines()]
        assert rows[-1]["verdict"] is None and "signal" in rows[-1]["reason"]


def test_a_second_sigterm_ends_the_door_at_once(tmp_path):
    """The step in hand is waited for once; a second SIGTERM is the default action, at once."""
    script = tmp_path / "loop.py"
    script.write_text(textwrap.dedent('''
        import sys, time
        from pathlib import Path
        from woof.hex import stop_signal
        assert stop_signal.install()
        with stop_signal.stepping("fake") as loop:
            Path(sys.argv[1]).write_text("")
            while True:
                time.sleep(3600)     # a step that never ends
                loop.boundary()
    '''), encoding="utf-8")
    ready = tmp_path / "ready"
    env = dict(os.environ, PYTHONPATH=str(_source_root()), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen([sys.executable, str(script), str(ready)], env=env, start_new_session=True)
    try:
        began = time.monotonic()
        while not ready.is_file():
            assert proc.poll() is None and time.monotonic() - began < 30
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)           # the first waits for the step boundary
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=5) == -signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
