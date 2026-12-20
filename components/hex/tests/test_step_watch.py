# SPDX-License-Identifier: Apache-2.0
"""A map step that makes no progress is stopped and its view named (woof.hex.step_watch).

THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release check, 18 Dec 2026): two view threads of one products pass locked the
netCDF library; the pass stood at zero processor time and never ended, and nothing said which view it was drawing.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from woof.hex import first_look, render_door, step_watch, store_record
from woof.hex.errors import MpasPortError

pytestmark = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="the watch reads /proc")
SRC = str(Path(step_watch.__file__).resolve().parents[1])


@pytest.fixture
def short(monkeypatch):
    """A two-second limit: the stopped child and the working one both show themselves in seconds."""
    monkeypatch.setenv(step_watch.STALL_ENV, "2")


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", textwrap.dedent(code)]


def test_the_limit_is_a_number_of_seconds_and_zero_turns_it_off():
    assert step_watch.stall_seconds({}) == 600.0
    assert step_watch.stall_seconds({step_watch.STALL_ENV: "90"}) == 90.0
    assert step_watch.stall_seconds({step_watch.STALL_ENV: "0"}) is None
    for bad in ("soon", "-1", "nan", "inf"):
        with pytest.raises(MpasPortError, match=step_watch.STALL_ENV):
            step_watch.stall_seconds({step_watch.STALL_ENV: bad})


def test_a_child_that_does_nothing_is_stopped_with_everything_under_it(short, tmp_path):
    held = tmp_path / "under.pid"
    code = f"""
        import subprocess, sys, time
        under = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        open({str(held)!r}, "w").write(str(under.pid))
        time.sleep(600)
    """
    began = time.monotonic()
    with pytest.raises(step_watch.StepStalled, match="view global: RENDER made no progress for"):
        step_watch.run_watched(_python(code), what="view global: RENDER")
    assert time.monotonic() - began < 30
    for _ in range(50):
        stat = step_watch._stat(f"/proc/{held.read_text()}/stat")
        if stat is None or stat[0] == "Z":
            break
        time.sleep(0.1)
    else:
        pytest.fail("the process under the stopped step is still there")


@pytest.mark.parametrize("work", [
    "while time.monotonic() < end: sum(range(200000))",                                         # processor time
    "f = open('slow.bin', 'wb')\nwhile time.monotonic() < end: f.write(b'x' * 65536); f.flush(); time.sleep(0.3)",  # bytes
])
def test_a_slow_step_is_not_a_stopped_one(short, tmp_path, monkeypatch, work):
    monkeypatch.chdir(tmp_path)
    done = step_watch.run_watched([sys.executable, "-c", f"import time\nend = time.monotonic() + 6\n{work}\nprint('whole')"],
                                  what="view global: CONVERT")
    assert done.returncode == 0 and done.stdout == "whole\n"


def test_the_result_is_subprocess_runs_own(short):
    code = _python("import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)")
    theirs = subprocess.run(code, capture_output=True, text=True)
    ours = step_watch.run_watched(code, what="RENDER")
    assert (ours.returncode, ours.stdout, ours.stderr) == (theirs.returncode, theirs.stdout, theirs.stderr)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _quiet(rows, limit=600.0, step=10.0):
    clock, rows = _Clock(), iter(rows)
    quiet = step_watch.Quiet(1, limit, usage=lambda pid: next(rows), clock=clock)
    out = []
    while True:
        clock.now += step
        try:
            out.append(quiet.sample())
        except StopIteration:
            return out


def test_what_counts_as_progress():
    still = [(5.0, 1000, 1000)]
    assert _quiet(still * 61)[-1] == 600.0
    # Wake-ups and the reads of a watcher are not progress; 3 s of one core, or the bytes of a slow disk, are.
    assert _quiet([(5.0 + 0.001 * n, 1000, 1000 + 4000 * n) for n in range(61)])[-1] == 600.0
    assert max(_quiet([(5.0 + 0.1 * n, 1000, 1000) for n in range(200)])) <= 310.0
    assert max(_quiet([(5.0, 1000 + 40_000 * n, 1000) for n in range(200)])) <= 310.0
    assert max(_quiet([(5.0, 1000, 1000 + 2_000_000 * n) for n in range(200)])) <= 310.0
    # Held by a stop signal, or this process itself held for an hour: nothing is said about the step.
    assert _quiet(still * 30 + [None] + still * 30)[-1] == 290.0
    assert _quiet(still * 5, step=3600.0)[-1] == 120.0


def test_the_gated_road_names_the_view_and_keeps_no_peak(short, tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_IMPORT_GATE", str(tmp_path / "gate"))
    recorded = []
    monkeypatch.setattr(first_look.ImportGate, "record", lambda self, *a, **k: recorded.append(a))
    frame = tmp_path / "render-refined-core" / "wrfout_d01"
    with pytest.raises(step_watch.StepStalled, match="refined-core:RENDER over 1 frame made no progress"):
        render_door._run([*_python("import time; time.sleep(600)"), str(frame)], log_prefix="RENDER")
    assert not recorded
    assert render_door._run([*_python("print('drawn')"), str(frame)], log_prefix="RENDER").stdout == "drawn\n"
    assert recorded
    monkeypatch.delenv("WOOF_HEX_IMPORT_GATE")
    with pytest.raises(step_watch.StepStalled, match="view refined-core: CONVERT made no progress"):
        render_door._run([*_python("import time; time.sleep(600)"), str(frame)], log_prefix="CONVERT")


def test_a_kept_hour_names_the_stopped_tool(short):
    result, _ = store_record._run_measured(_python("import time; time.sleep(600)"), dict(os.environ))
    assert result.returncode == -9 and "made no progress for" in result.stderr.splitlines()[-1]
    result, measured = store_record._run_measured(_python("print('kept')"), dict(os.environ))
    assert (result.returncode, result.stdout, result.stderr) == (0, "kept\n", "") and measured["max_rss_mb"] > 0


PASS = """
    import sys, threading, time
    from concurrent.futures import ThreadPoolExecutor
    from woof.hex import step_watch
    library = threading.Lock()
    def view(name, seconds):
        with step_watch.step(f"view {name}"):
            if name == "global":
                with ThreadPoolExecutor(max_workers=1, **step_watch.pool_words()) as pool:
                    return pool.submit(hold).result()
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                sum(range(100000))
            print(f"{name} drawn", flush=True)
    def hold():
        library.acquire(); library.acquire()
    with step_watch.watching("PRODUCTS"), step_watch.step(step_watch.THE_PASS):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for one in [pool.submit(view, "global", 0), pool.submit(view, "refined-core", WORK)]:
                one.result()
"""


def test_a_pass_held_inside_a_library_ends_and_names_the_view(tmp_path):
    """The 0.7.12 shape: one view's thread is held for ever in a call nothing can interrupt, beside a view that works."""
    package = tmp_path / "hexcore_pass.py"
    package.write_text(textwrap.dedent(PASS).replace("WORK", "4"))
    began = time.monotonic()
    done = subprocess.run([sys.executable, str(package)], capture_output=True, text=True, timeout=90,
                          env={**os.environ, step_watch.STALL_ENV: "2", "PYTHONPATH": SRC})
    assert done.returncode == step_watch.STALLED_RC, done.stderr[-2000:]
    assert 5.5 < time.monotonic() - began < 60                       # the other view was drawn whole first
    assert "refined-core drawn" in done.stdout
    last = done.stdout.splitlines()[-1]
    assert last.startswith("PRODUCTS stopped: view global at hexcore_pass.py:") and "made no progress for" in last
    assert "view refined-core" not in last and step_watch.THE_PASS not in last
    assert "hold" in done.stderr                                     # every thread's stack, for the repair


def test_the_stopped_pass_says_where_each_open_view_stands():
    def view():
        with step_watch.step("view global"), ThreadPoolExecutor(max_workers=1, **step_watch.pool_words()) as pool:
            pool.submit(render_door._run_renderer, ["true"], log_prefix="RENDER", env=None).result()
    gate = threading.BoundedSemaphore(1)
    gate.acquire()
    previous, render_door._RENDERER_GATE = render_door._RENDERER_GATE, gate
    thread = threading.Thread(target=view)
    try:
        thread.start()
        for _ in range(100):
            words = step_watch.open_steps()
            if words and "_run_renderer" in words[0]:
                break
            time.sleep(0.05)
        assert words == [words[0]] and words[0].startswith("view global at render_door.py:")
    finally:
        gate.release()
        thread.join()
        render_door._RENDERER_GATE = previous
    del thread
    gc.collect()
    assert step_watch.open_steps() == [] and not len(step_watch._LABELS)     # no name left for a later thread to carry


def test_waiting_for_another_process_is_not_a_stop(tmp_path):
    code = textwrap.dedent("""
        import time
        from woof.hex import step_watch
        with step_watch.watching("PRODUCTS"):
            with step_watch.waiting():
                time.sleep(7)
        print("whole")
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                          env={**os.environ, step_watch.STALL_ENV: "2", "PYTHONPATH": SRC})
    assert (done.returncode, done.stdout) == (0, "whole\n"), done.stderr


def test_one_watch_at_a_time_and_none_left_behind(short):
    with step_watch.watching("PRODUCTS"):
        outer = step_watch._WATCH
        with step_watch.watching("RENDER"):
            assert step_watch._WATCH is outer
        assert step_watch._WATCH is outer and outer[1].is_alive()
    assert step_watch._WATCH is None and not outer[1].is_alive()
