"""A run never waits without an end on another run's kernel compile, and never loads part of an image.

On the release before this file, the killed, stopped and finished holders below left the second process
waiting for as long as the helper lived or the holder stayed stopped (each was still waiting after 60 s).
"""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from woof import kernel_cache_lock as lock

posix = pytest.mark.skipif(os.name == "nt", reason="uses signals, forks or a second lock descriptor")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a holder's state is read from /proc")

#: The direct compile route of the engine in a process of its own, with a slow stand-in for NVRTC.
#: ``helper`` forks a process while the lock is held, as a default process pool does.
RUN = textwrap.dedent("""
    import multiprocessing, os, sys, threading, time
    from types import SimpleNamespace
    from woof import nvrtc_ptx_cache as cache
    directory, seconds, helper = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "helper"
    class Compiler:
        def get_cache_dir(self):
            return directory
        def compile_using_nvrtc(self, source, options, arch, filename, **kwargs):
            if helper:
                child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(120,))
                child.start()
                print("helper", child.pid, flush=True)
            print("compiling", flush=True)
            time.sleep(seconds)
            return b"\\x7fELF" + source.encode() * 1000, None
    cache._compiler_runtime = lambda: (None, Compiler())
    cache._cache_identity = lambda cupy, owner, source, options, arch, filename: {"source": source}
    import woof.local_gpu
    woof.local_gpu.no_local_gpu = lambda: False
    image, _ = cache.compile_using_nvrtc("unit", (), "120", "unit.cu")
    print(cache.cache_events()[-1]["status"], len(image), flush=True)
    os._exit(0)
""")


@pytest.fixture
def runs(tmp_path):
    started, helpers = [], []

    def start(seconds=0.0, helper=False):
        process = subprocess.Popen([sys.executable, "-c", RUN, str(tmp_path / "cache"), str(seconds),
                                    "helper" if helper else "none"], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True,
                                   cwd=Path(__file__).resolve().parents[1],
                                   env={k: v for k, v in os.environ.items() if k != "CUPY_CACHE_IN_MEMORY"})
        started.append(process)
        return process

    def compiling(process):
        for line in process.stdout:
            if line.startswith("helper"):
                helpers.append(int(line.split()[1]))
            if line.startswith("compiling"):
                return
        raise AssertionError(process.stderr.read())

    yield start, compiling
    for pid in helpers + [p.pid for p in started if p.poll() is None]:
        try:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except ProcessLookupError:
            pass
    for process in started:
        process.wait()


def finish(process, seconds=30):
    """The second run's output; a run that never ends fails here."""
    out, err = process.communicate(timeout=seconds)
    assert process.returncode == 0, err
    return out, err


def test_two_runs_on_an_empty_cache_compile_once(runs):
    start, compiling = runs
    first = start(2.0)
    compiling(first)
    out, err = finish(start())
    assert out.split() == ["hit", "4004"] and err == ""
    assert finish(first)[0].split() == ["miss", "4004"]


@linux
def test_a_killed_runs_lock_kept_by_its_helper_is_taken_over(runs):
    start, compiling = runs
    first = start(60.0, helper=True)
    compiling(first)
    second = start()
    time.sleep(1.0)
    first.kill()
    out, err = finish(second)
    assert out.split() == ["compiling", "miss", "4004"]
    assert err == f"woof: process {first.pid} ended while it was making the kernel image of unit.cu; " \
                  "this run makes it instead.\n"


@posix
def test_a_finished_run_gives_its_lock_back_although_a_helper_holds_a_copy(runs, tmp_path, monkeypatch):
    start, compiling = runs
    first = start(2.0, helper=True)
    compiling(first)
    out, err = finish(start())
    assert out.split() == ["hit", "4004"] and err == ""
    # The lock itself is free too, for an entry whose store failed.
    (name,) = (tmp_path / "cache" / "gpuwm-direct-nvrtc.locks").glob("*.image.lock")
    # A lock the helper still held would be waited on for as long as the helper lived, or taken over from the
    # ended run after ENDED_SECONDS: lengthened here so that path too is far past the bound a loaded host needs.
    monkeypatch.setattr(lock, "ENDED_SECONDS", 60.0)
    began = time.monotonic()
    with lock.held(name, "a unit") as mine:
        assert mine and time.monotonic() - began < 10.0


@linux
def test_a_stopped_runs_lock_is_taken_over_and_it_may_go_on_later(runs):
    start, compiling = runs
    first = start(1.0)
    compiling(first)
    os.kill(first.pid, signal.SIGSTOP)
    out, err = finish(start())
    assert out.split() == ["compiling", "miss", "4004"]
    assert f"process {first.pid} is stopped while it was making" in err and err.count("\n") == 1
    os.kill(first.pid, signal.SIGCONT)
    assert finish(first)[0].split() == ["miss", "4004"]
    assert finish(start())[0].split() == ["hit", "4004"]


def foreign(path, **changes):
    """A lock held through another descriptor, with the record of a holder this machine cannot see."""
    import fcntl
    handle = open(path, "a+b")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    handle.truncate(0)
    handle.write(json.dumps({**lock._record("a unit"), **changes}).encode())
    handle.flush()
    return handle


@posix
@pytest.mark.parametrize("record", [{"place": "another machine", "pid": 999999999}, None])
@pytest.mark.parametrize("notice", [0.2, 5.0])
def test_a_wait_on_a_holder_out_of_sight_ends_with_one_line(tmp_path, monkeypatch, capsys, record, notice):
    """A shared folder's lock held from another machine, or by a release that writes no record."""
    path = tmp_path / "unit.lock"
    holder = foreign(path, **(record or {}))
    if record is None:
        holder.truncate(0)
    monkeypatch.setattr(lock, "NOTICE_SECONDS", notice)
    monkeypatch.setenv(lock.WAIT_ENV, "1")
    began = time.monotonic()
    with lock.held(path, "a unit") as mine:
        assert mine is False
    assert 0.9 < time.monotonic() - began < 15.0  # the 1 s limit, not the default half hour
    said = capsys.readouterr().err.splitlines()
    who = "another process" if record is None else "process 999999999"
    assert said == [f"woof: waiting for {who} to finish a unit; after 1 s this run makes it itself." if notice < 1
                    else f"woof: {who} has not finished a unit in 1 s; this run makes it itself."]
    holder.close()
    with lock.held(path, "a unit") as mine:
        assert mine is True
    assert path.read_bytes() == b""


@posix
def test_a_wait_ends_as_soon_as_the_work_is_done(tmp_path, capsys):
    path, image = tmp_path / "unit.lock", tmp_path / "unit.image"
    holder = foreign(path, place="another machine")
    image.write_bytes(b"whole")
    with lock.held(path, "a unit", ready=image.exists) as mine:
        assert mine is False
    assert capsys.readouterr().err == ""
    holder.close()


@posix
@pytest.mark.parametrize("name", ["ENOLCK", "EOPNOTSUPP", "ENOSYS"])
def test_a_file_system_without_locks_does_the_work_without_one(tmp_path, monkeypatch, capsys, name):
    import errno
    import fcntl

    def refuse(*_):
        raise OSError(getattr(errno, name), "no locks here")

    monkeypatch.setattr(fcntl, "flock", refuse)
    with lock.held(tmp_path / "unit.lock", "a unit") as mine:
        assert mine is False
    assert capsys.readouterr().err == ""


@posix
def test_a_late_takeover_leaves_the_new_lock_alone(tmp_path):
    """Two waiters judged one dead holder; the slower one must not remove the faster one's lock."""
    path = tmp_path / "unit.lock"
    stale = foreign(path, pid=999999999)
    dead = lock._owner(stale)
    assert lock._retire(stale, path, dead) and not path.exists()
    with lock.held(path, "a unit") as mine:
        assert mine
        assert lock._retire(stale, path, dead) is None
        assert path.exists()
    stale.close()


@linux
def test_a_process_id_used_again_is_not_the_holder(tmp_path):
    record = lock._record("a unit")
    assert lock._state(record) == "running"
    assert lock._state({**record, "started": "1"}) == "ended"
    assert lock._state({**record, "pid": 999999999}) == "ended"
    assert lock._state({**record, "place": "elsewhere"}) == lock._state(None) == "running"


def test_threads_of_one_run_take_turns(tmp_path):
    path, inside, most = tmp_path / "unit.lock", [], []

    def work(_):
        with lock.held(path, "a unit") as mine:
            assert mine
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.01)
            inside.pop()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(24)))
    assert max(most) == 1 and len(most) == 24


def test_a_thread_holding_a_lock_goes_straight_on_and_can_lend_it(tmp_path):
    """A second descriptor in the holding thread would wait on itself; a thread that waits on work done
    elsewhere gives its locks back meanwhile (woof hex's forecast and prewarm, 3 and 4 Dec)."""
    path = tmp_path / "unit.lock"

    def other(limit):
        handle = lock.take(path, "a unit", limit=limit)
        lock.give(handle)
        return handle is not None

    with lock.held(path, "a unit") as mine, lock.held(path, "a unit") as again:
        assert mine and again
        with ThreadPoolExecutor(1) as pool:
            with lock.released():
                assert pool.submit(other, 1.0).result(5)
            assert pool.submit(other, 0.3).result(5) is False
    assert not lock.mine()


def test_an_error_in_the_work_frees_the_lock(tmp_path):
    with pytest.raises(ValueError), lock.held(tmp_path / "unit.lock", "a unit"):
        raise ValueError
    began = time.monotonic()
    with lock.held(tmp_path / "unit.lock", "a unit"):
        assert time.monotonic() - began < 10.0


@pytest.mark.parametrize("text,seconds", [("", 1800.0), ("30", 30.0), ("0", 0.0), ("-1", 1800.0), ("soon", 1800.0)])
def test_the_longest_wait_can_be_set(monkeypatch, text, seconds):
    monkeypatch.setenv(lock.WAIT_ENV, text)
    assert lock.wait_limit() == seconds


@posix
def test_a_run_that_exits_does_not_wait_for_ever_to_index_its_images(tmp_path, monkeypatch):
    """The index merge runs at exit: the lock of a stopped or distant run held that exit open."""
    from woof import kernel_warm_pack

    monkeypatch.setattr(kernel_warm_pack, "INDEX_WAIT_SECONDS", 0.5)
    images = kernel_warm_pack.WarmImages(tmp_path, {"compiler": "x"}, None, "120")
    images.root.mkdir(parents=True)
    holder = foreign(images.root / "index.lock", place="another machine")
    images.pending["a" * 64] = {"image": "b" * 64, "mapping": None, "sha256": "c" * 64}
    began = time.monotonic()
    images.save()
    assert time.monotonic() - began < 10.0
    assert list(json.loads(images.index.read_text())["entries"]) == ["a" * 64]
    holder.close()


def test_a_launcher_library_record_cut_short_is_built_again(tmp_path, monkeypatch):
    """A run killed between the library and its record left a record that stopped every later run."""
    from types import SimpleNamespace

    from woof import hip_backend

    built = []

    def run(command, **_):
        Path(command[command.index("-o") + 1]).write_bytes(b"library")
        built.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(hip_backend, "toolchain_identity", lambda: ("hipcc", "banner"))
    monkeypatch.setattr(hip_backend, "compiler_dependencies", lambda _: "toolchain")
    monkeypatch.setattr(hip_backend, "translate", lambda source: source)
    monkeypatch.setattr(hip_backend.subprocess, "run", run)
    image = hip_backend.compile_shared("source", "gfx942")
    record = image.with_suffix(".so.json")
    assert hip_backend.compile_shared("source", "gfx942") == image and len(built) == 1
    record.write_text(record.read_text()[:20])
    assert hip_backend.compile_shared("source", "gfx942") == image and len(built) == 2
    assert json.loads(record.read_text())["image_sha256"]
