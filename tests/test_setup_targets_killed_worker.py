"""A killed worker of the ``--follow target`` pool ends the command; it does not hang it.

THE BREAKAGE: under ``woof downscale`` the workers were forked with the command's own SIGTERM handler, which raises.
The pool ends its other workers with SIGTERM when one dies; they took the raise for their job's error, lived on, and the
command waited for them without end.
"""
import os
import subprocess
import sys

import pytest

PROGRAM = """
import datetime, os, signal, threading, time, types
from woof import setup_targets
from woof.offline_child_run import stop_on_signal

def frame(path, payload):
    if path == "f0":
        time.sleep(0.5)
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(3)

setup_targets.frame_field = frame
setup_targets._workers = lambda n: n
config = types.SimpleNamespace(target="low", stride_km=15, boundary_field="", object_field="", storm_field="", segment=None)
times = [datetime.datetime(2024, 1, 1, hour) for hour in range(6)]
with stop_on_signal():
    try:
        setup_targets.follow_track([f"f{i}" for i in range(6)], times, config, (40.0, -90.0))
    except Exception as error:
        print("ENDED", type(error).__name__, flush=True)
"""


@pytest.mark.skipif(os.name != "posix", reason="a forked worker and SIGKILL are POSIX")
def test_a_killed_follow_worker_ends_the_command():
    process = subprocess.Popen([sys.executable, "-c", PROGRAM], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        out, err = process.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, 9)
        process.communicate()
        pytest.fail("the command still waited for its workers 300 s after one was killed")
    assert "ENDED BrokenProcessPool" in out, err[-2000:]
