"""Ctrl-C or SIGTERM to a command that runs stages: ``stopped`` in its record, one printed line, no process left.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): Ctrl-C on ``woof hex global`` printed a page of traceback and left
status.json at "running" for good; SIGTERM ended the command alone and left its forecast running.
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

# The global command's own run loop with a stand-in plan, and a stage in a child process as the forecast is.
CHILD = textwrap.dedent('''
    import sys, time
    from pathlib import Path
    from woof.hex import stop_signal
    marks = Path(sys.argv[1])
    stop_signal.install()
    with stop_signal.stepping("stand-in") as loop:
        for step in range(100000):
            (marks / "partial").write_text("x")
            time.sleep(0.2)
            (marks / "partial").rename(marks / f"frame{step:05d}")
            (marks / "ready").write_text("1")
            loop.boundary(step=step)
''')
COMMAND = textwrap.dedent('''
    import sys
    from pathlib import Path
    from woof.hex import cli, run_stop
    from woof.hex.run_status import StatusWriter
    work, marks, child = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

    def handler(argv):
        status = StatusWriter(work, "global", stages=("mesh", "forecast"))
        status.stage("forecast")
        stops = run_stop.take(status, command="global", work=work,
                              receipt=lambda reason: (work / "receipt").write_text(reason))
        try:
            rc = run_stop.run_child([sys.executable, child, str(marks)])
            status.failed(f"the forecast stage exited {rc}")
            return rc
        except BaseException as error:
            stops.record(error)
            raise
        finally:
            stops.release()

    cli.main = handler
    sys.argv = ["woof hex", "global"]
    raise SystemExit(cli.entry())
''')


def _interrupts():
    """A shell starts a background job with SIGINT ignored, and the test run may be one."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _start(tmp_path):
    import woof.hex

    (tmp_path / "command.py").write_text(COMMAND)
    (tmp_path / "child.py").write_text(CHILD)
    work, marks = tmp_path / "work", tmp_path / "marks"
    marks.mkdir()
    env = dict(os.environ, PYTHONPATH=str(Path(woof.hex.__file__).resolve().parent.parent.parent), CUDA_VISIBLE_DEVICES="")
    process = subprocess.Popen([sys.executable, str(tmp_path / "command.py"), str(work), str(marks),
                                str(tmp_path / "child.py")], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True, preexec_fn=_interrupts)
    deadline = time.monotonic() + 60
    while not (marks / "ready").exists():
        assert process.poll() is None and time.monotonic() < deadline, process.communicate()
        time.sleep(0.05)
    return process, work, marks


def _group_gone(pid):
    """Nothing of the command runs (a killed child stays a zombie until the container's init reaps it)."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        states = []
        for path in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = path.read_text().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(fields[2]) == pid and fields[0] != "Z":
                states.append(path)
        if not states:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("how, code, said", [("terminal", 130, "Ctrl-C"), ("SIGINT to the command alone", 130, "Ctrl-C"),
                                             ("SIGTERM", 143, "a stop signal (SIGTERM)")])
def test_a_stop_is_recorded_and_said_in_one_line(tmp_path, how, code, said):
    process, work, marks = _start(tmp_path)
    if how == "terminal":
        os.killpg(process.pid, signal.SIGINT)      # as a terminal does: every process of the command
    else:
        process.send_signal(signal.SIGTERM if how == "SIGTERM" else signal.SIGINT)
    out, err = process.communicate(timeout=30)
    assert process.returncode == code, err
    assert "Traceback" not in out + err
    line = f"[global] stopped by {said} in the forecast stage. What had finished is in {work}"
    assert line in err
    record = json.loads((work / "status.json").read_text())
    assert record["state"] == "stopped" and record["reason"] == f"stopped by {said} in the forecast stage"
    assert json.loads((work / "events.jsonl").read_text().splitlines()[-1])["event"] == "stopped"
    assert (work / "receipt").read_text() == record["reason"]
    assert not (marks / "partial").exists()        # the child ended at its boundary, its frame complete
    assert _group_gone(process.pid)


def test_a_second_one_ends_everything_at_once(tmp_path):
    (tmp_path / "x").mkdir()
    process, work, marks = _start(tmp_path / "x")
    # A child that never comes to a boundary.
    children = [int(p) for p in Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()]
    for pid in children:
        os.kill(pid, signal.SIGSTOP)
    process.send_signal(signal.SIGINT)
    time.sleep(1.0)
    assert process.poll() is None
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=10)
    assert process.returncode == 130 and json.loads((work / "status.json").read_text())["state"] == "stopped"
    assert _group_gone(process.pid)


def test_the_running_commands_hold_their_stops():
    """Every command that writes status.json records a stop: a StatusWriter without run_stop.take leaves "running"."""
    import woof.hex

    root = Path(woof.hex.__file__).resolve().parent
    without = [str(path.relative_to(root)) for path in sorted(root.rglob("*.py"))
               if path.name != "run_status.py" and "StatusWriter(" in (text := path.read_text(encoding="utf-8"))
               and "run_stop.take(" not in text]
    assert without == ["global_ensemble.py"]       # mesh-plan's members: mesh_plan_door records its own stop


def test_mesh_plan_stage_raises_a_stop(tmp_path):
    from woof.hex import card_fit
    from woof.hex.run_stop import RunStopped

    signal.signal(signal.SIGALRM, lambda *_: os.kill(os.getpid(), signal.SIGINT))
    signal.setitimer(signal.ITIMER_REAL, 1.5)
    try:
        with pytest.raises(RunStopped) as stop:
            card_fit.run_stage([sys.executable, "-c", "import time; time.sleep(60)"], name="forecast",
                               directory=tmp_path)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
    assert stop.value.code == 130
