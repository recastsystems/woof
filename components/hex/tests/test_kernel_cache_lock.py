"""A forecast never waits without an end on a kernel lock, its own prewarm's included.

THE BREAKAGE (gfs_v17 adjoint-test, 240 km, 3 and 4 Dec 2026; 0.7.1 to 0.7.7): the forecast thread took a
module's lock and waited for the prewarm's copy of that module, whose compile waited for the same lock.  On
0.7.7 the first two tests below never end (each is cut at 20 s), and a stopped holder's lock was held for as
long as it stayed stopped.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from woof.hex import kernel_cache_lock as lock
from woof.hex import kernel_prewarm, prep_cache
from woof.hex.cuda_backend import cupy_cache

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a holder's state is read from /proc")
SOURCE = Path(__file__).resolve().parents[1] / "src"
KEY = ("module", (), "120")


class _StubCompiler:
    def __init__(self):
        self.calls = []

    def _compile_with_cache_cuda(self, source, options, arch, extra_source=None, backend="nvrtc",
                                 enable_cooperative_groups=False, name_expressions=None,
                                 log_stream=None, cache_in_memory=False, jitify=False, to_ltoir=False):
        self.calls.append(source)
        return object()

    @staticmethod
    def _get_nvrtc_version():
        return (13, 3)

    @staticmethod
    def _get_cupy_cache_key():
        return "stub-key"


@pytest.fixture
def stub(tmp_path, monkeypatch):
    monkeypatch.setenv(prep_cache.ENVIRONMENT, str(tmp_path / "prep"))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "kernels"))
    monkeypatch.delenv("WOOF_HEX_KERNEL_CACHE_ROOT", raising=False)
    monkeypatch.delenv(kernel_prewarm.ENVIRONMENT, raising=False)
    monkeypatch.delenv("WOOF_HEX_NVRTC_FLOCK", raising=False)
    monkeypatch.setenv("WOOF_KERNEL_PLAN", "off")
    compiler = _StubCompiler()
    monkeypatch.setattr(kernel_prewarm, "_compiler", lambda: compiler)
    monkeypatch.setattr(kernel_prewarm, "_cupy_version", lambda: "14.2.0")
    monkeypatch.setattr(kernel_prewarm, "_use_device", lambda device: None)
    monkeypatch.setattr(kernel_prewarm, "_context_token", lambda: (0, 101), raising=False)
    monkeypatch.setattr(kernel_prewarm.atexit, "register", lambda function: None)
    monkeypatch.setattr(kernel_prewarm, "_recorded", {})
    monkeypatch.setattr(kernel_prewarm, "_state", {"recording": False, "replay": None})
    monkeypatch.setattr(kernel_prewarm, "_inflight", {})
    return compiler


def _forecast_meets_its_own_prewarm(stub, cache, replay_lock):
    """The 4 Dec order: an outer compile wrapper holds the module's lock, the replay of that module is
    running and needs the same lock, and the forecast asks for the module."""
    kernel_prewarm.install_recorder()
    recorder = stub._compile_with_cache_cuda
    recorder(*KEY)
    kernel_prewarm.save_manifest()
    original = kernel_prewarm._state["original"]
    asking = threading.Event()

    def replay(*args):
        assert asking.wait(120)
        replay_lock()
        return original(*args)

    kernel_prewarm._state["original"] = replay
    stub.calls.clear()
    outcome = concurrent.futures.Future()

    def forecast():
        try:
            with cupy_cache._nvrtc_module_flock(cache, KEY):
                kernel_prewarm.start_replay(device_id=0)
                asking.set()
                time.sleep(0.2)  # the replay is running: the forecast waits for it, it cannot take it back
                outcome.set_result(recorder(*KEY))
            assert not cupy_cache._held_locks()
        except BaseException as error:  # a failure here must reach the test, not a silent thread
            if not outcome.done():
                outcome.set_exception(error)

    threading.Thread(target=forecast, name="forecast", daemon=True).start()
    outcome.result(20)  # never ends on 0.7.7
    record = kernel_prewarm._state["replay"]
    for _ in range(200):
        if record["seconds"] is not None:
            break
        time.sleep(0.01)
    assert record["waited_for"] == record["served_replay"] == 1
    assert stub.calls == ["module"]


def test_the_forecast_gives_back_its_module_lock_to_a_replay_thread(stub, tmp_path):
    cache = str(tmp_path / "cupy")

    def replay_lock():
        with cupy_cache._nvrtc_module_flock(cache, KEY):
            pass

    _forecast_meets_its_own_prewarm(stub, cache, replay_lock)


@pytest.mark.skipif(os.name == "nt", reason="the 4 Dec compile worker was a Linux process")
def test_the_forecast_gives_back_its_module_lock_to_a_compile_worker(stub, tmp_path):
    cache = str(tmp_path / "cupy")
    worker = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(SOURCE)!r})
        from woof.hex.cuda_backend import cupy_cache
        with cupy_cache._nvrtc_module_flock({cache!r}, {KEY!r}):
            pass
    """)

    def replay_lock():
        subprocess.run([sys.executable, "-c", worker], check=True, timeout=60)

    _forecast_meets_its_own_prewarm(stub, cache, replay_lock)


HOLD = textwrap.dedent("""
    import sys, time
    sys.path.insert(0, sys.argv[1])
    from woof.hex.cuda_backend import cupy_cache
    with cupy_cache._nvrtc_module_flock(sys.argv[2], ("module", (), "120")):
        print("holding", flush=True)
        time.sleep(float(sys.argv[3]))
""")


@linux
def test_a_stopped_runs_module_lock_is_taken_over_with_one_line(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv("WOOF_HEX_NVRTC_FLOCK", raising=False)
    cache = str(tmp_path / "cupy")
    holder = subprocess.Popen([sys.executable, "-c", HOLD, str(SOURCE), cache, "60"], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "holding"
        os.kill(holder.pid, signal.SIGSTOP)
        began = time.monotonic()
        with cupy_cache._nvrtc_module_flock(cache, KEY):
            assert time.monotonic() - began < lock.STOPPED_SECONDS + 5
        said = capfd.readouterr().err.splitlines()
        assert said == [f"woof hex: process {holder.pid} is stopped while it was making a kernel module; "
                        "this run makes it instead."]
    finally:
        holder.kill()
        holder.wait()


@linux
def test_a_killed_runs_module_lock_kept_by_its_helper_is_taken_over(tmp_path, monkeypatch):
    monkeypatch.delenv("WOOF_HEX_NVRTC_FLOCK", raising=False)
    cache = str(tmp_path / "cupy")
    forks = HOLD.replace('print("holding"', 'import os\n    if os.fork() == 0:\n        time.sleep(60)\n        os._exit(0)\n    print("holding"')
    holder = subprocess.Popen([sys.executable, "-c", textwrap.dedent(forks), str(SOURCE), cache, "60"],
                              stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        assert holder.stdout.readline().strip() == "holding"
        holder.kill()
        holder.wait()
        began = time.monotonic()
        with cupy_cache._nvrtc_module_flock(cache, KEY):
            assert time.monotonic() - began < lock.ENDED_SECONDS + 5
    finally:
        try:
            os.killpg(holder.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(os.name == "nt", reason="holds the lock through a second POSIX descriptor")
def test_a_wait_on_a_holder_out_of_sight_ends_with_one_line(tmp_path, monkeypatch, capfd):
    import fcntl
    path = tmp_path / "unit.lock"
    other = open(path, "a+b")
    fcntl.flock(other.fileno(), fcntl.LOCK_EX)
    other.write(json.dumps({**lock._record("a unit"), "place": "another machine", "pid": 999999999}).encode())
    other.flush()
    monkeypatch.setattr(lock, "NOTICE_SECONDS", 0.2)
    monkeypatch.setenv(lock.WAIT_ENV, "1")
    began = time.monotonic()
    with lock.held(path, "a unit") as mine:
        assert mine is False
    assert 0.9 < time.monotonic() - began < 5.0
    assert capfd.readouterr().err.splitlines() == [
        "woof hex: waiting for process 999999999 to finish a unit; after 1 s this run makes it itself."]
    other.close()


def test_threads_take_turns_and_a_thread_holding_a_lock_goes_straight_on(tmp_path):
    path, inside, most = tmp_path / "unit.lock", [], []

    def work(_):
        with lock.held(path, "a unit") as mine, lock.held(path, "a unit") as again:
            assert mine and again
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.01)
            inside.pop()

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(24)))
    assert max(most) == 1 and len(most) == 24 and not lock.mine()


def test_released_gives_the_lock_to_another_thread_and_takes_it_again(tmp_path):
    path = tmp_path / "unit.lock"

    def other(limit):
        handle = lock.take(path, "a unit", limit=limit)
        lock.give(handle)
        return handle is not None

    with lock.held(path, "a unit") as mine:
        assert mine
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            with lock.released():
                assert pool.submit(other, 1.0).result(5)
            assert pool.submit(other, 0.3).result(5) is False  # this thread holds it again
        assert lock.mine()[os.path.abspath(path)][0] is not None
    assert not lock.mine()
