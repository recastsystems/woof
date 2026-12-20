"""The history writer process can run behind the forecast for CPU time (WOOF_HEX_HISTORY_WRITER_NICE, experimental,
off by default).

THE BREAKAGE THIS PREVENTS: an unmeasured scheduling change reaching every run by default (unset must leave the writer
at the forecast's own priority, as in 0.7.1); a set value that does not reach the encoder threads started later; a
writer process that lowers itself only after those threads exist.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux scheduling only")

_PROBE = r"""
import json, os, threading
from woof.hex.history_writer import lower_writer_cpu_priority
applied = lower_writer_cpu_priority()
seen = {}
def worker():
    seen["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
    seen["batch"] = os.sched_getscheduler(0) == os.SCHED_BATCH
t = threading.Thread(target=worker); t.start(); t.join()
print(json.dumps({"applied": applied, "main_nice": os.getpriority(os.PRIO_PROCESS, 0),
                  "main_batch": os.sched_getscheduler(0) == os.SCHED_BATCH, "thread": seen,
                  "start_nice": int(os.environ.get("PROBE_START_NICE", "0"))}))
"""


def _probe(env_extra):
    env = dict(os.environ)
    env.pop("WOOF_HEX_HISTORY_WRITER_NICE", None)
    env.update(env_extra)
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_writer_and_its_later_threads_run_behind_the_forecast(monkeypatch):
    start = os.getpriority(os.PRIO_PROCESS, 0)
    got = _probe({"WOOF_HEX_HISTORY_WRITER_NICE": "10"})
    assert got["main_nice"] >= max(10, start)
    assert got["thread"]["nice"] == got["main_nice"]
    assert got["main_batch"] and got["thread"]["batch"]


def test_unset_leaves_the_writer_at_the_forecast_priority():
    start = os.getpriority(os.PRIO_PROCESS, 0)
    got = _probe({})
    assert got["applied"] == {"policy": None, "nice": None}
    assert got["main_nice"] == start and not got["main_batch"]
    assert got["thread"]["nice"] == start and not got["thread"]["batch"]


def test_a_value_that_is_not_a_number_leaves_the_writer_at_the_forecast_priority():
    start = os.getpriority(os.PRIO_PROCESS, 0)
    got = _probe({"WOOF_HEX_HISTORY_WRITER_NICE": "high"})
    assert got["main_nice"] == start and not got["main_batch"]


def test_zero_leaves_the_writer_at_the_forecast_priority():
    start = os.getpriority(os.PRIO_PROCESS, 0)
    got = _probe({"WOOF_HEX_HISTORY_WRITER_NICE": "0"})
    assert got["main_nice"] == start and not got["main_batch"]


def test_the_writer_process_lowers_itself_before_serving():
    import inspect
    from woof.hex import history_writer
    src = inspect.getsource(history_writer._serve)
    assert src.index("lower_writer_cpu_priority()") < src.index("pickle.load(stdin)")


def test_the_gfs_writer_process_lowers_itself_before_its_encoder():
    import inspect
    from woof.hex import gfs_history
    src = inspect.getsource(gfs_history._serve)
    assert src.index("lower_writer_cpu_priority()") < src.index("history_deflate.prepare()")
    assert src.index("lower_writer_cpu_priority()") < src.index("pickle.load(stdin)")


def _gfs_writer_process_scheduling(env_extra):
    """Start the real GFS-format writer process, read its niceness and policy from /proc once it has replied."""
    import pickle
    env = dict(os.environ)
    env.pop("WOOF_HEX_HISTORY_WRITER_NICE", None)
    env.update(env_extra)
    env["PYTHONPATH"] = os.pathsep.join(
        [p for p in sys.path if p] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    child = subprocess.Popen([sys.executable, "-m", "woof.hex.gfs_history"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, env=env, close_fds=True)
    try:
        ready = pickle.load(child.stdout)
        fields = open(f"/proc/{ready['pid']}/stat").read().rsplit(")", 1)[1].split()
        return int(fields[16]), int(fields[38])     # stat fields 19 (nice) and 41 (policy)
    finally:
        child.stdin.close()
        child.kill()
        child.wait(timeout=30)


def test_the_real_gfs_writer_process_runs_at_the_forecast_priority_by_default():
    start = os.getpriority(os.PRIO_PROCESS, 0)
    nice, policy = _gfs_writer_process_scheduling({})
    assert (nice, policy) == (start, os.sched_getscheduler(0))


def test_the_real_gfs_writer_process_runs_behind_the_forecast_when_asked():
    start = os.getpriority(os.PRIO_PROCESS, 0)
    nice, policy = _gfs_writer_process_scheduling({"WOOF_HEX_HISTORY_WRITER_NICE": "12"})
    assert nice == max(12, start) and policy == os.SCHED_BATCH
