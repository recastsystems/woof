# SPDX-License-Identifier: Apache-2.0
"""Host memory of the kernel compiles a run makes ahead of its first step.

THE BREAKAGE THIS PREVENTS (a 120 km sensitivity window of 15 steps, 24 cores, 18 Dec 2026): the compile pool planned
1 GiB a worker and started one worker a core.  With no prebuilt kernel pack for its compiler it compiled the whole
shipped inventory: 25 processes held 51 GB beside a window of 25 GB (the largest worker 11.3 GB, four more about 7 GB),
the run's processes reached 98.9 GB together, and the machine ran out of memory.

A kernel's compile takes from 0.4 to several GiB, so the pool now counts each one at its own size (:func:`compile_mib`,
measured) and starts it only while the sum fits a budget read once from the memory free at the start
(:func:`budget_mib`).  Small kernels still compile on every core; the large ones take turns, each in a process of its
own that ends with it (:func:`gate_pool`).

The same file ships in woof and in woof hex (``woof.hex``), byte for byte; each has its own measured table,
``compile_memory.json``.
"""
from __future__ import annotations

import collections
import concurrent.futures
import functools
import itertools
import json
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

MIB = 1 << 20
#: A cap on the compiles' host memory (MiB), for a scheduler that granted the run a fixed amount.
MEMORY_ENVIRONMENT = "WOOF_KERNEL_PLAN_MEMORY_MIB"
#: The least a compile worker is counted at: the process and a small kernel (0.96-1.02 GB for each of four workers
#: compiling a cold 9 km regional kernel set: jacobbieker/woof#239, 2026-11-09).
WORKER_MIB = 1024
#: The share of the free host memory the compiles may take; the run beside them is still growing.
SHARE = 0.5
#: Kept free past what the run itself is priced at (:func:`hold_for_run`).
MARGIN_MIB = 2048
#: How often a pool whose worker died is opened again before its requests are left to the caller.
REOPENS = 3
TABLE = Path(__file__).with_name("compile_memory.json")

_held_for_run = {"mib": 0}
_shared_by = {"processes": 1}


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def compile_mib(arguments, family: str | None = None) -> int:
    """Peak host memory (MiB) of the process that compiles this request: the size measured for its physics family, its
    program file or a kernel it defines, or the largest measured for a source of its length."""
    table, source = _table(), str(arguments.get("source") or "")
    known = table.get("families", {}).get(str(family or "")) or table["files"].get(str(arguments.get("filename") or ""))
    if not known:
        known = max((mib for name, mib in table.get("kernels", {}).items() if f" {name}(" in source), default=0)
    if known:
        return max(WORKER_MIB, int(known))
    for bound, mib in table["by_source_bytes"]:
        if len(source) <= bound:
            return max(WORKER_MIB, int(mib))
    return max(WORKER_MIB, int(table["by_source_bytes"][-1][1]))


def available_mib() -> int | None:
    try:
        from woof.ingest.preparation_workers import host_available_bytes
        available = host_available_bytes()
    except Exception:
        return None
    return int(available) // MIB if available else None


def hold_for_run(mib: int) -> None:
    """What this run itself is priced at on the host (MiB): the compiles ahead take only what is free past it."""
    _held_for_run["mib"] = max(0, int(mib or 0))


def share_between(processes: int) -> None:
    """This many processes compile side by side on this host (a pool initializer): each takes its part of the share."""
    _shared_by["processes"] = max(1, int(processes))


def budget_mib(available: int | None = None) -> int | None:
    """Host memory (MiB) the compiles ahead may hold together, or None when the free memory cannot be read and nobody
    set a cap: SHARE of what is free now, at most what is free past the run's own price, at most MEMORY_ENVIRONMENT."""
    free = available_mib() if available is None else int(available)
    bounds = []
    if free is not None:
        bounds.append(int(free * SHARE) // _shared_by["processes"])
        if _held_for_run["mib"]:
            bounds.append(max(0, free - _held_for_run["mib"] - MARGIN_MIB))
    cap = os.environ.get(MEMORY_ENVIRONMENT, "").strip()
    if cap.isdigit():
        bounds.append(int(cap))
    return min(bounds) if bounds else None


class Gate:
    """Admits compiles while their sizes fit the budget.  One always runs, whatever its size: a kernel the run needs is
    compiled somewhere, and alone is the least it takes.  ``measure(mib)`` says what the compiles would hold with one more of
    that size, from what their processes hold now (MiB): where that is more than their sizes say, it counts instead."""

    def __init__(self, budget: int | None, width: int, measure=None):
        self.budget, self.width, self.measure = budget, max(1, int(width)), measure
        self.held = self.running = self.peak_held = 0
        self.lost = 0   # requests whose process died and that were compiled again
        self._free = threading.Condition()

    def fits(self, mib: int) -> bool:
        if self.running == 0:
            return True
        if self.running >= self.width:
            return False
        if self.budget is None:
            return True
        if self.held + mib > self.budget:
            return False
        return self.measure is None or self.measure(mib) <= self.budget

    def try_take(self, mib: int) -> bool:
        with self._free:
            if not self.fits(mib):
                return False
            self.running += 1
            self.held += mib
            self.peak_held = max(self.peak_held, self.held)
            return True

    def take(self, mib: int) -> None:
        with self._free:
            while not self.fits(mib):
                self._free.wait()
            self.running += 1
            self.held += mib
            self.peak_held = max(self.peak_held, self.held)

    def give(self, mib: int) -> None:
        with self._free:
            self.running -= 1
            self.held -= mib
            self._free.notify_all()


def resident_mib(pids) -> int:
    """Resident memory of these processes together (MiB); 0 where /proc cannot be read."""
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{int(pid)}/statm") as f:
                total += int(f.read().split()[1])
        except (OSError, ValueError, IndexError):
            continue
    return total * 4096 // MIB


def gate_pool(pool, workers: int, post, opened=None):
    """Make this process pool start a request only while its measured size fits the budget.  ``post(job)`` runs a job on
    the thread the pool's workers are spawned from and does not wait for it.

    A request waits in this process until then, and can still be taken back (``cancel``).  Requests start in the order
    given, except that a smaller one may pass one that does not fit yet.  ``pool.compile_gate`` is the :class:`Gate`.

    ``opened(width)`` opens another pool like this one.  With it:

    * A request counted above WORKER_MIB compiles in a process of its own, which ends with it: a worker of ``pool`` lives
      as long as the pool and keeps the heap of its largest compile (0.3-0.7 GB after most kernels, 1.4 GB after an 8 GB
      one).  Where the heap idle workers keep is all that leaves no room for a request, they are ended, and the pool starts
      new ones for the next small kernel.  THE BREAKAGE (19 Dec 2026, 1,146 kernels, a 6,144 MiB limit): four workers kept
      2.5 GB beside the last, largest kernel, and the compiles held 6,662 MiB together.
    * A compile process that dies loses nothing.  THE BREAKAGE (19 Dec 2026, a cold compile of 1,146 kernels, twice): one
      worker ended in a segmentation fault inside NVRTC 12.9, ProcessPoolExecutor then failed every request it still held
      and refused the rest (61 kernels), and a forecast's next new kernel would have raised BrokenProcessPool.  The
      requests that were in hand are now compiled once more, each in a process of its own, and the rest go to a new pool
      (REOPENS times).  A kernel whose second process dies too is left to the caller.

    ``pool.compile_apart`` holds the pools opened here: what for -> (pool, its processes, its result queue).
    """
    main = {"submit": pool.submit, "shutdown": pool.shutdown, "reopened": 0, "ended": 0,
            "processes": getattr(pool, "_processes", None)}
    first = main["processes"]   # shutdown() takes the pool's attribute away while its workers still end
    own_size: dict = {}         # the requests that have a process of their own
    apart: dict = {}
    leaving: dict = {}          # pools of finished requests, until the spawner thread drops them
    places = itertools.count()
    started: dict = {}                            # requests handed out and not answered yet
    waiting: collections.deque = collections.deque()      # (size, the caller's future, the call, compiled before?)
    returned: collections.deque = collections.deque()     # requests whose process died, until ``take_back``
    guard = threading.Lock()
    state = {"closed": False, "dropped": False}
    drained = threading.Event()

    def small_running() -> int:
        return max(0, gate.held - sum(list(own_size.values()))) // WORKER_MIB

    def held_with(mib) -> int:
        """What every compile process holds or will hold (MiB) once a request of this size runs too.  A process of one
        request counts at that request's size at least.  The pool's workers: each running request counts WORKER_MIB at
        least, in the workers that hold the least now (the most they can still grow), and an idle worker keeps its heap."""
        own, shared = 0, [resident_mib([pid]) for pid in list(first or ())]
        for what, (_, processes, _) in list(apart.items()):
            resident = [resident_mib([pid]) for pid in list(processes or ())]
            if what in own_size:
                own += max(sum(resident), own_size[what])
            else:
                shared += resident
        if opened is None:
            return max(gate.held, sum(shared)) + mib
        small = mib <= WORKER_MIB
        busy = small_running() + small
        shared = [0] * (busy - len(shared)) + sorted(shared)
        return own + sum(max(WORKER_MIB, r) for r in shared[:busy]) + sum(shared[busy:]) + (0 if small else mib)

    gate = Gate(budget_mib(), int(workers), held_with)

    def another(width, what):
        own = opened(width)
        apart[what] = (own, getattr(own, "_processes", None), getattr(own, "_result_queue", None))
        return own

    def end_idle_workers() -> bool:
        """End the pool's workers, when every one is idle, and open the pool again with none started."""
        if opened is None or not main["processes"] or small_running():
            return False
        for what, (_, processes, _) in list(apart.items()):
            if what not in own_size and not resident_mib(list(processes or ())):
                apart.pop(what, None)   # a pool ended earlier
        main["shutdown"](wait=False)
        main["ended"] += 1
        own = another(workers, f"after {main['ended']}")
        main.update(submit=own.submit, shutdown=own.shutdown, processes=apart[f"after {main['ended']}"][1])
        return True

    def start(size, outer, call, again):
        if opened is not None and (again or size > WORKER_MIB):
            own_size[outer] = size
            if gate.budget is not None and held_with(size) > gate.budget:   # nothing else runs: the gate let it start
                end_idle_workers()
            own = another(1, outer)
            inner = own.submit(*call[0], **call[1])
            own.shutdown(wait=False)   # nothing more comes: its process ends with this request
            return inner
        try:
            return main["submit"](*call[0], **call[1])
        except concurrent.futures.BrokenExecutor:
            if opened is None or state["dropped"] or main["reopened"] >= REOPENS:
                raise
            main["reopened"] += 1
            own = another(workers, f"pool {main['reopened']}")
            main.update(submit=own.submit, shutdown=own.shutdown, processes=apart[f"pool {main['reopened']}"][1])
            return own.submit(*call[0], **call[1])

    def let_go(place):
        leaving.pop(place, None)   # returns nothing: a result would keep the pool

    def finished(size, outer, call, again, inner):
        # On the pool's manager thread, which may hold the pool's own lock here: never submit from it, and never let go
        # of the pool on it.  THE BREAKAGE (25 Dec 2026, Python 3.12.3, Ubuntu 24.04's own): a compile process that died, or
        # was stopped at exit, had its pool dropped right here; the pool's clean-up takes the lock this thread already
        # holds, and the run waited for ever.  So the spawner thread drops it.
        place = next(places)
        leaving[place] = apart.pop(outer, None)
        post(functools.partial(let_go, place))
        own_size.pop(outer, None)
        error = None if inner.cancelled() else inner.exception()
        lost = isinstance(error, concurrent.futures.BrokenExecutor) and opened is not None and not again
        if lost and not state["dropped"]:
            returned.append((size, outer, call, True))   # no ``guard`` here: its holder may wait for this pool's lock
            gate.lost += 1
            gate.give(size)
            post(pump)
            return
        gate.give(size)
        post(pump)
        if inner.cancelled():
            outer.set_exception(concurrent.futures.CancelledError())
        elif error is not None:
            outer.set_exception(error)
        else:
            outer.set_result(inner.result())
        started.pop(outer, None)

    def next_job():
        """The first waiting request that fits now, taken from the gate (``guard`` held)."""
        refused = None
        for job in waiting:
            if refused is None or job[0] < refused:   # sizes repeat: what did not fit is not measured again
                if gate.try_take(job[0]):
                    return job
                refused = job[0]
        fits = [job[0] for job in waiting if gate.budget is not None and gate.held + job[0] <= gate.budget]
        if fits and gate.running < gate.width and end_idle_workers():   # their kept heap was in the way
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                job = next((job for job in waiting if job[0] == fits[0] and gate.try_take(job[0])), None)
                if job is not None:
                    return job
                time.sleep(0.02)
        return None

    def take_back():
        """The requests whose process died go to the front of the line (``guard`` held)."""
        while returned:
            waiting.appendleft(returned.popleft())

    def pump():
        """Start every waiting request that fits now (on the spawner thread only)."""
        while True:
            with guard:
                take_back()
                for job in [job for job in waiting if job[1].cancelled()]:
                    waiting.remove(job)
                picked = next_job()
                last = picked is None and state["closed"] and not waiting
                if picked is not None:
                    waiting.remove(picked)
            if last:   # not under ``guard``: closing takes the pool's lock, and a manager thread that holds it wants ``guard``
                drained.set()
                main["shutdown"](wait=False)
            if picked is None:
                return
            size, outer, call, again = picked
            if again and state["dropped"]:   # its process died as the pool was closed for good
                gate.give(size)
                outer.set_exception(concurrent.futures.BrokenExecutor("the compile's process died and the pool was closed"))
                started.pop(outer, None)
                continue
            if not again and not outer.set_running_or_notify_cancel():
                gate.give(size)
                continue
            started[outer] = None
            try:
                inner = start(size, outer, call, again)
            except BaseException as error:
                gate.give(size)
                apart.pop(outer, None)
                own_size.pop(outer, None)
                outer.set_exception(error)
                started.pop(outer, None)
                continue
            inner.add_done_callback(functools.partial(finished, size, outer, call, again))

    def submit(fn, /, *args, compile_mib=None, **kwargs):
        if compile_mib is None:
            request = args[0] if args and isinstance(args[0], dict) and "source" in args[0] else None
            compile_mib = WORKER_MIB if request is None else _size_of(request)
        outer: concurrent.futures.Future = concurrent.futures.Future()
        with guard:
            if state["closed"]:
                raise RuntimeError("cannot schedule new futures after shutdown")
            waiting.append((int(compile_mib), outer, ((fn, *args), kwargs), False))
        post(pump)
        return outer

    def shutdown(wait=True, *, cancel_futures=False):
        with guard:
            state["closed"] = True
            state["dropped"] = state["dropped"] or cancel_futures
            take_back()
            dropped = list(waiting) if cancel_futures else []
            if cancel_futures:
                waiting.clear()
            left = bool(waiting)
        for _, outer, _, again in dropped:
            if again:
                outer.set_exception(concurrent.futures.BrokenExecutor("the compile's process died and the pool was closed"))
                started.pop(outer, None)
            elif outer.cancel():
                outer.set_running_or_notify_cancel()
        if left:
            post(pump)   # it closes the pool once the last waiting request has started
            if wait:
                drained.wait()
        if wait or not left:
            main["shutdown"](wait=wait, **({"cancel_futures": True} if cancel_futures else {}))
        if wait:
            concurrent.futures.wait(list(started))
            dropped_all = threading.Event()
            post(dropped_all.set)   # behind the jobs that drop the pools of finished requests
            dropped_all.wait()

    pool.submit, pool.shutdown, pool.compile_gate, pool.compile_apart = submit, shutdown, gate, apart
    return pool


_size_of = compile_mib   # ``submit`` takes a keyword of that name
