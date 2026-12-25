# SPDX-License-Identifier: Apache-2.0
"""A first run's kernel compiles stay inside a host-memory budget (woof.compile_memory, kernel_plan.compiler_pool).

THE BREAKAGE THIS PREVENTS (18 Dec 2026, woof hex's copy of this pool, a 120 km sensitivity window on 24 cores and
126,204 MiB): the pool planned 1 GiB a worker and one worker a core; 25 compile processes held 51,298 MiB beside a
window of 25,046 MiB, the run's processes reached 98,857 MiB, and the machine ran out of memory.
"""
from __future__ import annotations

import concurrent.futures
import threading
import time

import pytest

from woof import compile_memory as cm
from woof import kernel_plan, warm_kernels

#: The kernel's own table when it ended that run, MiB a process: the workers, and the window's own process.
WORKERS_AT_THE_KILL = [11314, 7061, 7060, 7035, 7035, 1962, 1888, 860, 830, 709, 512, 481, 456, 449, 415, 412, 404, 389,
                       373, 373, 359, 311, 311, 281]
WINDOW_AT_THE_KILL = 25_046
TREE_PEAK_MIB, WINDOW_PRICE_MIB, HOST_MIB = 98_857, 50_555, 126_204


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    for name in (cm.MEMORY_ENVIRONMENT, kernel_plan.WORKERS_ENVIRONMENT):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cm, "_held_for_run", {"mib": 0})
    monkeypatch.setattr(cm, "_shared_by", {"processes": 1})
    monkeypatch.setattr(cm, "available_mib", lambda: 64_000)   # not this machine's free memory


def test_the_old_rule_started_every_worker_and_the_new_one_holds_to_the_host():
    """That host, that window: the old rule allowed 24 workers of any size. The window's price and the new budget
    together stay under what was free, and the five largest workers alone are over the budget, so they take turns."""
    free = 110_000
    assert min(24, (free // 2) // 1024) == 24
    cm.hold_for_run(WINDOW_PRICE_MIB)
    budget = cm.budget_mib(free)
    assert budget == min(free // 2, free - WINDOW_PRICE_MIB - cm.MARGIN_MIB)
    assert WINDOW_PRICE_MIB + budget < free < HOST_MIB
    tight = cm.budget_mib(80_000)
    assert WINDOW_PRICE_MIB + tight + cm.MARGIN_MIB == 80_000
    assert sum(WORKERS_AT_THE_KILL[:5]) > tight
    assert WINDOW_AT_THE_KILL + sum(WORKERS_AT_THE_KILL) < TREE_PEAK_MIB


def test_the_budget_takes_the_smallest_bound(monkeypatch):
    assert cm.budget_mib(40_000) == 20_000                         # half of what is free
    monkeypatch.setenv(cm.MEMORY_ENVIRONMENT, "16384")
    assert cm.budget_mib(40_000) == 16_384                         # a scheduler's grant
    cm.hold_for_run(30_000)
    assert cm.budget_mib(40_000) == 40_000 - 30_000 - cm.MARGIN_MIB
    assert cm.budget_mib(20_000) == 0                              # nothing free past the run: nothing ahead of it
    monkeypatch.setattr(cm, "available_mib", lambda: None)
    assert cm.budget_mib() == 16_384
    monkeypatch.delenv(cm.MEMORY_ENVIRONMENT)
    assert cm.budget_mib() is None


def test_the_size_table_is_measured_and_unknown_kernels_count_high():
    table = cm._table()
    for name, mib in table["kernels"].items():
        source = f'extern "C" __global__ void {name}(float* a) {{}}'
        assert cm.compile_mib({"filename": "kern.cu", "source": source}) >= max(cm.WORKER_MIB, mib)
    for name, mib in table["files"].items():
        assert cm.compile_mib({"filename": name, "source": "x"}) == max(cm.WORKER_MIB, mib)
    assert table["largest_mib"] == max([*table["kernels"].values(), *table["files"].values(), *(mib for _, mib in table["by_source_bytes"])])
    sizes = [cm.compile_mib({"filename": "unheard_of.cu", "source": "x" * n}) for n in (10, 200_000, 600_000, 9_000_000)]
    assert sizes == sorted(sizes) and sizes[0] >= cm.WORKER_MIB and sizes[-1] == table["by_source_bytes"][-1][1]


def test_profiles_warmed_side_by_side_share_one_budget(monkeypatch):
    """``woof warm-kernels`` runs several profiles at once, each with a compile pool of its own."""
    seen = {}

    class Pool(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, workers, mp_context=None, initializer=None, initargs=()):
            seen.update(workers=workers, initializer=initializer, initargs=initargs)
            super().__init__(workers)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(warm_kernels, "_profile_worker", lambda profile, levels: {
        "profile": profile, "longwave": "300 W m-2", "seconds": 0.0, "direct_events": [], "nvrtc_compiles": 0})
    warm_kernels._warm_side_by_side(["a", "b", "c"], 49, 3, None, [], [])
    assert seen == {"workers": 3, "initializer": cm.share_between, "initargs": (3,)}
    whole = cm.budget_mib(60_000)
    cm.share_between(3)
    assert cm.budget_mib(60_000) == whole // 3


class _Pool:
    """A ProcessPoolExecutor stand-in whose jobs are threads."""
    def __init__(self, workers, **_):
        self.threads = concurrent.futures.ThreadPoolExecutor(workers)
        self._processes, self._result_queue, self.closed = {}, None, 0

    def submit(self, fn, /, *args, **kwargs):
        return self.threads.submit(fn, *args, **kwargs)

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.closed += 1
        self.threads.shutdown(wait=wait, cancel_futures=cancel_futures)


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(kernel_plan.concurrent.futures, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(kernel_plan.threading, "_register_atexit", lambda f: None, raising=False)
    made = []

    def make(workers, budget):
        monkeypatch.setattr(cm, "budget_mib", lambda available=None: budget)
        made.append(kernel_plan.compiler_pool(workers))
        return made[-1]
    yield make
    for p in made:
        p.shutdown(wait=False, cancel_futures=True)


def _run(pool, sizes, seconds=0.03):
    lock, held, seen = threading.Lock(), [0], []

    def job(mib):
        with lock:
            held[0] += mib
            seen.append(held[0])
        time.sleep(seconds)
        with lock:
            held[0] -= mib
        return mib
    done = [pool.submit(job, mib, compile_mib=mib) for mib in sizes]
    return [f.result(timeout=30) for f in done], max(seen)


def test_the_pool_never_holds_more_than_its_budget_and_finishes_every_kernel(pool):
    sizes = [11314, 7061, 7060, 7035, 7035, 1962, 1888] + [1024] * 60
    done, most = _run(pool(24, 16_384), sizes)
    assert done == sizes
    assert 11314 <= most <= 16_384


def test_a_kernel_over_the_budget_runs_alone(pool):
    done, most = _run(pool(8, 4_000), [11314, 1024, 1024, 1024])
    assert len(done) == 4 and most == 11314


def test_small_kernels_still_use_every_worker(pool):
    _, most = _run(pool(12, 64_000), [1024] * 48)
    assert most == 12 * 1024


def test_what_the_workers_really_hold_counts_when_it_is_more():
    """A kernel the table does not know may take far more than its estimate: nothing joins it until it is done."""
    gate = cm.Gate(16_000, 8, measure=lambda mib: 15_500 + mib)
    assert gate.try_take(1_024) and not gate.try_take(1_024)
    gate.give(1_024)
    assert gate.try_take(1_024)                                     # alone, always
    assert cm.resident_mib([threading.get_native_id(), 2**22 + 1]) >= 0


def test_a_waiting_kernel_can_be_taken_back(pool):
    p, gate = pool(1, 64_000), threading.Event()
    first = p.submit(gate.wait, 10)
    second = p.submit(lambda: "never")
    assert second.cancel()
    gate.set()
    assert first.result(timeout=10) is True and second.cancelled()


def test_closing_lets_waiting_kernels_finish_and_dropping_cancels_them(pool):
    p, gate = pool(1, 64_000), threading.Event()
    first, second = p.submit(gate.wait, 10), p.submit(lambda: "late")
    p.shutdown(wait=False)
    with pytest.raises(RuntimeError):
        p.submit(lambda: None)
    gate.set()
    assert second.result(timeout=10) == "late" and first.result(timeout=10)
    q, gate = pool(1, 64_000), threading.Event()
    first, second = q.submit(gate.wait, 10), q.submit(lambda: "late")
    time.sleep(0.05)
    q.shutdown(wait=False, cancel_futures=True)
    gate.set()
    assert second.cancelled() and first.result(timeout=10)


def test_a_failed_compile_gives_its_memory_back(pool):
    p = pool(2, 8_000)
    bad = [p.submit(lambda: 1 / 0, compile_mib=7_000) for _ in range(5)]
    assert all(isinstance(f.exception(timeout=10), ZeroDivisionError) for f in bad)
    assert p.submit(lambda: "ok", compile_mib=7_000).result(timeout=10) == "ok"
    assert p.compile_gate.held == p.compile_gate.running == 0


def test_a_large_compile_gets_a_worker_of_its_own_that_ends_with_it(pool, monkeypatch):
    """A worker keeps the heap of its largest compile and lives as long as the pool, so a large kernel does not go to
    one: 24 workers that had each compiled one would hold it all at once."""
    p, opened = pool(4, 16_384), []
    real = kernel_plan.concurrent.futures.ProcessPoolExecutor
    monkeypatch.setattr(kernel_plan.concurrent.futures, "ProcessPoolExecutor",
                        lambda width, **kwargs: opened.append(real(width, **kwargs)) or opened[-1])
    names = [p.submit(lambda: threading.current_thread().name, compile_mib=mib) for mib in (7_000, 1_024, 7_000, 1_024)]
    names = [f.result(timeout=10) for f in names]
    assert len(opened) == 2 and all(one.closed == 1 for one in opened)   # one for each large kernel, closed behind it
    assert names[0] != names[2] and not {names[0], names[2]} & {names[1], names[3]}
    p.shutdown(wait=True)
    assert p.compile_apart == {}


def _compile(tag, seconds=0.0, deaths=None):
    """A stand-in compile.  ``deaths``: a folder where the first N tries of it die abruptly, as a crash inside NVRTC does."""
    import os
    import pathlib
    time.sleep(seconds)
    if deaths is not None:
        folder, most = deaths
        tried = len(list(pathlib.Path(folder).glob(f"{tag}-*")))
        pathlib.Path(folder, f"{tag}-{tried}").touch()
        if tried < most:
            os._exit(11)
    return tag, os.getpid()


def test_a_compile_worker_killed_in_the_middle_of_a_run_loses_no_kernel(tmp_path):
    """THE BREAKAGE (19 Dec 2026): a worker's segmentation fault inside NVRTC failed every kernel the pool still held
    and made it refuse the rest.  Real processes: one kernel kills its worker once, another worker is killed from outside
    as the OOM killer does, and every kernel still comes back, those asked for afterwards included."""
    import os
    import signal
    p = kernel_plan.compiler_pool(3)
    try:
        jobs = [p.submit(_compile, i, 0.05, (tmp_path, 1) if i == 7 else None) for i in range(30)]
        jobs += [p.submit(_compile, 100 + i, 0.05, (tmp_path, 1) if i == 1 else None, compile_mib=3_000) for i in range(3)]
        assert [f.result(timeout=120)[0] for f in jobs] == [*range(30), 100, 101, 102]
        assert p.compile_gate.lost >= 2 and p.compile_gate.held == p.compile_gate.running == 0
        slow = p.submit(_compile, "slow", 5.0)
        deadline = time.monotonic() + 60
        pids = set()
        while not (slow.running() and pids) and time.monotonic() < deadline:
            pids = {pid for _, processes, _ in list(p.compile_apart.values()) for pid in list(processes) if cm.resident_mib([pid])}
            time.sleep(0.05)
        time.sleep(1.0)
        for pid in pids:
            os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
        after = [p.submit(_compile, f"after {i}") for i in range(5)]
        assert slow.result(timeout=120)[0] == "slow" and [f.result(timeout=120)[0] for f in after] == [f"after {i}" for i in range(5)]
    finally:
        kernel_plan._drop_all_at_exit(p, None, p._result_queue)


def test_a_kernel_whose_second_process_dies_too_is_left_to_the_run(tmp_path):
    p = kernel_plan.compiler_pool(1)
    try:
        dead, fine = p.submit(_compile, "dead", 0.0, (tmp_path, 99)), p.submit(_compile, "fine")
        assert isinstance(dead.exception(timeout=120), concurrent.futures.BrokenExecutor)
        assert fine.result(timeout=120)[0] == "fine" and len(list(tmp_path.iterdir())) == 2
        p.shutdown(wait=True)
    finally:
        kernel_plan._drop_all_at_exit(p, None, p._result_queue)


def test_the_pool_of_a_compile_that_died_is_let_go_on_the_spawner_thread(tmp_path):
    """THE BREAKAGE (25 Dec 2026): the pool was let go on its own manager thread, which holds the pool's lock while it
    fails the requests; Python 3.12.3 takes that lock again there and the run waited for ever.  The thread that lets go is
    looked at, so this fails on every Python, not only on one that hangs."""
    import weakref
    p, let_go = kernel_plan.compiler_pool(1), []
    try:
        dead = p.submit(_compile, "dead", 0.5, (tmp_path, 99), compile_mib=3_000)
        deadline, watched = time.monotonic() + 120, []
        while not dead.done() and time.monotonic() < deadline:
            for own, _, _ in list(p.compile_apart.values()):
                if not any(one() is own for one in watched):
                    watched.append(weakref.ref(own, lambda _: let_go.append(threading.current_thread().name)))
            own = None
            time.sleep(0.01)
        assert isinstance(dead.exception(timeout=0), concurrent.futures.BrokenExecutor)
        p.shutdown(wait=True)
        assert p.compile_apart == {} and len(watched) == 2 and let_go == ["kernel-compile-spawner"] * 2
    finally:
        kernel_plan._drop_all_at_exit(p, None, p._result_queue)


def test_a_compile_whose_process_died_is_not_started_again_once_the_pool_is_closed_for_good():
    calls, jobs = [], []

    class Pool:
        _processes, _result_queue = {}, None

        def submit(self, *call):
            calls.append(concurrent.futures.Future())
            return calls[-1]

        def shutdown(self, wait=True, **_):
            pass

    p = cm.gate_pool(Pool(), 1, jobs.append, lambda width: Pool())
    died = p.submit(len, "", compile_mib=3_000)
    jobs.pop(0)()
    calls[0].set_exception(concurrent.futures.BrokenExecutor("killed"))   # what the pool's manager thread does
    p.shutdown(wait=False, cancel_futures=True)
    while jobs:
        jobs.pop(0)()
    assert isinstance(died.exception(timeout=0), concurrent.futures.BrokenExecutor) and len(calls) == 1


def test_a_compile_that_dies_takes_no_lock_of_ours_on_the_manager_thread():
    """The manager thread holds its pool's lock while it fails the requests; a thread of ours that holds the guard may be
    waiting for just that lock (closing the pool), so the callback goes through while the guard is held."""
    calls, jobs, inside, go_on = [], [], threading.Event(), threading.Event()

    class Pool:
        _processes, _result_queue = {}, None

        def submit(self, *call):
            calls.append(concurrent.futures.Future())
            return calls[-1]

        def shutdown(self, wait=True, **_):
            pass

    p = cm.gate_pool(Pool(), 1, jobs.append, lambda width: Pool())
    first, second = p.submit(len, "", compile_mib=3_000), p.submit(len, "a", compile_mib=3_000)
    jobs.pop(0)()
    second.cancelled = lambda: inside.set() or go_on.wait(60) or False   # pump asks this with the guard held
    holder = threading.Thread(target=jobs.pop(0), daemon=True)
    holder.start()
    assert inside.wait(20)
    dies = threading.Thread(target=calls[0].set_exception, args=(concurrent.futures.BrokenExecutor("killed"),), daemon=True)
    dies.start()
    dies.join(20)
    stuck = dies.is_alive()
    go_on.set()
    holder.join(20)
    assert not stuck and not holder.is_alive()
    while jobs:
        jobs.pop(0)()
    calls[1].set_result(0)
    assert first.result(timeout=5) == 0


def test_at_exit_a_large_compile_still_running_is_stopped_and_not_started_again():
    p = kernel_plan.compiler_pool(1)
    slow, held = p.submit(time.sleep, 600, compile_mib=5_000), []
    deadline = time.monotonic() + 60
    while not held and time.monotonic() < deadline:
        held = [process for _, processes, _ in list(p.compile_apart.values()) for process in list(processes.values())]
        time.sleep(0.01)
    kernel_plan._drop_all_at_exit(p, p._processes, p._result_queue)
    assert len(held) == 1
    held[0].join(20)
    assert not held[0].is_alive()
    assert isinstance(slow.exception(timeout=20), concurrent.futures.BrokenExecutor) and p.compile_gate.lost == 0


def test_the_heap_idle_workers_keep_is_given_back_before_a_large_compile(monkeypatch):
    """Four workers that each keep 600 MiB after a small kernel, and the largest kernel of the table beside them: 6,712 MiB
    under a 6,144 MiB limit (the cold compile of 19 Dec 2026 held 6,662).  They end first; small kernels after it run in
    new workers, and the sum stays under the limit throughout."""
    heap, most, lock = {}, [0], threading.Lock()

    class Pool(_Pool):
        def submit(self, fn, /, *args, **kwargs):
            if len(self._processes) < self.width:
                with lock:
                    pid = len(heap) + 1
                    heap[pid] = 0
                self._processes[pid] = None

            def job():
                value = fn(*args, **kwargs)
                with lock:
                    if not self.closed:
                        heap.update(dict.fromkeys(self._processes, 600))
                    most[0] = max(most[0], sum(heap.values()))
                return value
            return super().submit(job)

        def __init__(self, workers, **_):
            super().__init__(workers)
            self.width = workers

        def shutdown(self, wait=True, *, cancel_futures=False):
            super().shutdown(wait=wait, cancel_futures=cancel_futures)
            with lock:
                heap.update(dict.fromkeys(self._processes, 0))

    def large():
        with lock:
            heap["large"] = 4_312
            most[0] = max(most[0], sum(heap.values()))
        time.sleep(0.2)
        with lock:
            most[0] = max(most[0], sum(heap.values()))
            heap["large"] = 0
        return "large"
    monkeypatch.setattr(kernel_plan.concurrent.futures, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(kernel_plan.threading, "_register_atexit", lambda f: None, raising=False)
    monkeypatch.setattr(cm, "budget_mib", lambda available=None: 6_144)
    monkeypatch.setattr(cm, "resident_mib", lambda pids: sum(heap.get(pid, 0) for pid in pids))
    p = kernel_plan.compiler_pool(4)
    try:
        assert [f.result(30) for f in [p.submit(int, n, compile_mib=1024) for n in range(8)]] == list(range(8))
        later = [p.submit(large, compile_mib=4_312), *(p.submit(int, n, compile_mib=1024) for n in range(8))]
        assert [f.result(30) for f in later] == ["large", *range(8)]
        assert most[0] <= 6_144 and p.compile_gate.lost == 0
    finally:
        p.shutdown(wait=False, cancel_futures=True)


def test_a_short_source_the_table_does_not_name_shares_a_worker():
    """THE BREAKAGE (hex, 19 Dec 2026, before release): three short sources that include a large scheme set the size of
    every short source, so each of 700 small kernels (0.2 s to compile) counted above WORKER_MIB and would have paid for a
    process of its own.  Such a source is named in the table by a kernel it defines."""
    assert cm.compile_mib({"source": "x" * 100, "filename": "kern.cu"}) == cm.WORKER_MIB
    assert cm.compile_mib({"source": "x" * 100_000, "filename": "kern.cu"}) == cm.WORKER_MIB
