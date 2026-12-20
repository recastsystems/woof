# SPDX-License-Identifier: Apache-2.0
"""A map step that makes no progress is stopped, and its view named.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 release check, 18 Dec 2026): two view threads of one products pass called
the netCDF library at once and locked it, so the pass stood at zero processor time with every map it had left undrawn,
said nothing, and never ended.  That cause is closed (``netcdf_lock``); this is what any other such stop meets.

Progress is what the kernel counts for a process tree: processor time used, and bytes read or written.  A step is taken
as stopped when for ``WOOF_HEX_STEP_STALL_S`` seconds (600; 0 turns the watch off) its whole tree used under
``QUIET_CORES`` of one core and moved next to nothing, so a slow step is never taken for a stopped one.  Two watches:

- a child (a converter, an import, a render: :func:`run_watched`, ``first_look.run_gated``) is killed and its step
  fails by name; the other views go on;
- the pass itself (:func:`watching`): a thread held inside a library cannot be interrupted, so once nothing in the whole
  tree moves, the views still open are named with where each stands, and the process ends (``STALLED_RC``) instead of
  waiting for ever.

Waiting for another process (the host-memory budget, another draw's import lock) is not a stop: :func:`waiting`.
Needs /proc; elsewhere nothing is watched.
"""

from __future__ import annotations

import contextlib
import faulthandler
import os
import signal
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

from .errors import MpasPortError

STALL_ENV = "WOOF_HEX_STEP_STALL_S"
STALL_SECONDS = 600.0
#: Under this share of one core over the whole limit, with the byte rates below, a tree does nothing.  A process held on
#: a lock still shows its watchers' wake-ups (about 0.0001 of a core); a step limited by a slow disk shows its bytes.
QUIET_CORES = 0.005
#: Bytes a second to or from storage, and through read and write calls (page cache, pipes and /proc included).
QUIET_STORAGE_RATE = 2 * 1024
QUIET_CALL_RATE = 100 * 1024
#: The step of the thread a pass runs on, named only when no other step is open.
THE_PASS = "the pass"
#: The exit of a pass that was stopped because nothing in it moved.
STALLED_RC = 6


class StepStalled(MpasPortError):
    """A map step did nothing for the whole limit and was stopped."""


def stall_seconds(environ=None) -> float | None:
    """The limit in seconds; None where nothing is watched (the word is 0, or there is no /proc)."""
    text = (os.environ if environ is None else environ).get(STALL_ENV, "").strip()
    try:
        limit = float(text) if text else STALL_SECONDS
        if not 0 <= limit < float("inf"):
            raise ValueError(text)
    except ValueError:
        raise MpasPortError(f"{STALL_ENV}={text!r} is not a number of seconds (0 turns the watch off)") from None
    return limit if limit > 0 and Path("/proc/self/stat").exists() else None


def _stat(path: str) -> tuple[str, int, int] | None:
    """(state, ppid, processor ticks with those of the children it has reaped) of one /proc stat file."""
    try:
        with open(path, encoding="ascii", errors="replace") as stream:
            text = stream.read()
        rest = text[text.rindex(")") + 2:].split()
        return rest[0], int(rest[1]), sum(int(rest[i]) for i in (11, 12, 13, 14))
    except (OSError, ValueError, IndexError):
        return None


def _io(path: str) -> tuple[int, int]:
    """(storage bytes, call bytes) of one /proc io file; (0, 0) where it cannot be read."""
    found = {}
    try:
        with open(path, encoding="ascii", errors="replace") as stream:
            for line in stream:
                name, _, value = line.partition(":")
                found[name] = int(value)
    except (OSError, ValueError):
        return 0, 0
    return (found.get("read_bytes", 0) + found.get("write_bytes", 0), found.get("rchar", 0) + found.get("wchar", 0))


def _tree(pid: int) -> list[int]:
    """``pid`` and every process under it."""
    children: dict[int, list[int]] = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            stat = _stat(f"/proc/{name}/stat")
            if stat is not None:
                children.setdefault(stat[1], []).append(int(name))
    found, todo = [], [pid]
    while todo:
        one = todo.pop()
        found.append(one)
        todo += children.get(one, [])
    return found


def tree_usage(pid: int, *, without_this_thread: bool = False) -> tuple[float, int, int] | None:
    """(processor seconds, storage bytes, call bytes) of ``pid`` and everything under it so far; None when ``pid`` is
    gone or held by a stop signal (a debugger, a suspended job).  ``without_this_thread`` leaves the caller's own share
    out: reading /proc is the watch's work, not the step's."""
    root = _stat(f"/proc/{pid}/stat")
    if root is None or root[0] in "TtXZ":
        return None
    ticks = os.sysconf("SC_CLK_TCK")
    cpu, storage, calls = 0.0, 0, 0
    for one in _tree(pid):
        stat = _stat(f"/proc/{one}/stat")
        if stat is None:
            continue
        cpu += stat[2] / ticks
        stored, called = _io(f"/proc/{one}/io")
        storage, calls = storage + stored, calls + called
    if without_this_thread:
        own = f"/proc/self/task/{threading.get_native_id()}"
        stored, called = _io(f"{own}/io")
        cpu, storage, calls = cpu - time.thread_time(), storage - stored, calls - called
    return cpu, storage, calls


class Quiet:
    """How long one process tree has done nothing: :meth:`sample` as often as liked, it reads /proc every ``every`` s."""

    def __init__(self, pid: int, limit: float, *, usage=tree_usage, clock=time.monotonic, **words):
        self.pid, self.limit, self.clock = pid, float(limit), clock
        self.read = lambda: usage(pid, **words)
        self.every = min(10.0, max(0.2, self.limit / 60.0))
        self.enough = (QUIET_CORES * self.limit, QUIET_STORAGE_RATE * self.limit, QUIET_CALL_RATE * self.limit)
        self.base, self.seconds, self.at = None, 0.0, clock()

    def reset(self) -> None:
        self.base, self.seconds, self.at = None, 0.0, self.clock()

    def sample(self) -> float:
        """Seconds without progress so far."""
        now = self.clock()
        if self.base is not None and now - self.at < self.every:
            return self.seconds
        # A gap far past the interval is this process itself having been held: it says nothing about the step.
        step, self.at = min(now - self.at, 3 * self.every), now
        seen = self.read()
        if seen is None:
            self.base, self.seconds = None, 0.0
        elif self.base is None or any(value - was >= enough for value, was, enough in
                                      zip(seen, self.base, self.enough)):
            self.base, self.seconds = seen, 0.0
        else:
            self.seconds += step
        return self.seconds


def stop_tree(pid: int, *, itself: bool = True) -> None:
    """SIGKILL to ``pid`` (unless not ``itself``) and everything under it."""
    for one in reversed(_tree(pid)):
        if one != pid or itself:
            with contextlib.suppress(OSError):
                os.kill(one, signal.SIGKILL)


def stalled_words(what: str, seconds: float) -> str:
    return (f"{what} made no progress for {seconds:.0f} s (no processor time used, nothing read or written), so it was "
            f"stopped; {STALL_ENV} sets that limit, 0 turns it off")


def run_watched(command, *, what: str, env=None) -> subprocess.CompletedProcess:
    """``subprocess.run(command, capture_output=True, text=True, errors="replace")``, stopped when the child does
    nothing for the limit: :class:`StepStalled` names ``what``."""
    command = [str(part) for part in command]
    limit = stall_seconds()
    if limit is None:
        return subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                          env=env) as process:
        quiet, stopped = Quiet(process.pid, limit), None
        while True:
            try:
                stdout, stderr = process.communicate(timeout=quiet.every)
                break
            except subprocess.TimeoutExpired:
                if stopped is None and quiet.sample() >= limit:
                    stopped = quiet.seconds
                    stop_tree(process.pid)
            except BaseException:
                process.kill()
                raise
    if stopped is not None:
        raise StepStalled(stalled_words(what, stopped))
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


class guard:
    """Watches a child its caller waits for itself (``os.wait4``): killed with everything under it when it does nothing
    for the limit, and ``stalled`` then holds the seconds.  Without a limit it watches nothing."""

    def __init__(self, pid: int):
        self.pid, self.stalled, self.limit = pid, None, stall_seconds()

    def __enter__(self) -> "guard":
        self.done = threading.Event()
        if self.limit is not None:
            self.thread = threading.Thread(target=self._watch, name="child-watch", daemon=True)
            self.thread.start()
        return self

    def _watch(self) -> None:
        quiet = Quiet(self.pid, self.limit)
        while not self.done.wait(quiet.every):
            if quiet.sample() >= self.limit:
                self.stalled = quiet.seconds
                stop_tree(self.pid)
                return

    def __exit__(self, *exc) -> bool:
        self.done.set()
        if self.limit is not None:
            self.thread.join()
        return False


# --- the pass itself ------------------------------------------------------------------------------------------------
_LOCK = threading.Lock()
#: Thread -> the steps it has open, outermost first.  Keyed by the thread itself, not its number: the system gives an
#: ended thread's number to a new one, which would then carry the ended one's view.
_LABELS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_WAITING = 0
_WATCH: tuple[threading.Event, threading.Thread] | None = None
_exit = os._exit


@contextlib.contextmanager
def step(label: str):
    """Names what the calling thread works on ("view refined-core") while the block runs."""
    thread = threading.current_thread()
    with _LOCK:
        _LABELS.setdefault(thread, []).append(label)
    try:
        yield
    finally:
        with _LOCK:
            _LABELS[thread].pop()
            if not _LABELS[thread]:
                del _LABELS[thread]


def _adopt(labels) -> None:
    with _LOCK:
        _LABELS[threading.current_thread()] = list(labels)


def pool_words() -> dict:
    """Keywords for a ThreadPoolExecutor whose threads work for the calling thread's step: they carry its name."""
    with _LOCK:
        labels = list(_LABELS.get(threading.current_thread(), ()))
    return {"initializer": _adopt, "initargs": (labels,)}


@contextlib.contextmanager
def waiting():
    """The calling thread waits for another process: the pass is not stopped while it does."""
    global _WAITING
    with _LOCK:
        _WAITING += 1
    try:
        yield
    finally:
        with _LOCK:
            _WAITING -= 1


#: (WOOF) This package's folder, wherever it is installed and whatever it is called there.
PACKAGE = Path(__file__).parent


def _where(frame) -> tuple[str, int]:
    """(the innermost line of this package, else the innermost line; how little it says: 0 a thread held in a call, 1
    one that waits for another thread of this process at a line of this package, 2 one that waits elsewhere)."""
    def line(of) -> str:
        return f"{Path(of.f_code.co_filename).name}:{of.f_lineno} {of.f_code.co_name}"

    innermost = frame
    idle = Path(frame.f_code.co_filename).name in ("threading.py", "thread.py", "_base.py", "queue.py")
    while frame is not None:
        if PACKAGE in Path(frame.f_code.co_filename).parents:
            return line(frame), int(idle)
        frame = frame.f_back
    return line(innermost), 2 * idle


def open_steps() -> list[str]:
    """Each step still open with where it stands: its threads held in a call, the ones waiting for them only when it
    has no other."""
    frames = sys._current_frames()
    with _LOCK:
        labels = {thread.ident: tuple(found) for thread, found in _LABELS.items() if thread.ident in frames}
    steps: dict[str, dict[int, list[str]]] = {}
    for ident, found in labels.items():
        place, rank = _where(frames[ident])
        if found:
            places = steps.setdefault(found[-1], {}).setdefault(rank, [])
            if place not in places:
                places.append(place)
    if len(steps) > 1:
        steps.pop(THE_PASS, None)       # it waits for the others
    return [f"{label} at {', '.join(where[min(where)])}" for label, where in sorted(steps.items())]


def _stop_pass(what: str, seconds: float) -> None:
    steps = open_steps()
    sys.stdout.flush()
    faulthandler.dump_traceback(all_threads=True)
    stop_tree(os.getpid(), itself=False)
    words = (stalled_words("; ".join(steps) if steps else THE_PASS, seconds)
             + ". The forecast's files are whole: give the same command again to draw what is missing")
    print(f"{what} stopped: {words}", file=sys.stderr, flush=True)
    print(f"{what} stopped: {words}", flush=True)
    _exit(STALLED_RC)


@contextlib.contextmanager
def watching(what: str):
    """Watch this process and everything under it while the block runs.  One watch at a time: inside another it adds
    nothing."""
    global _WATCH
    limit = stall_seconds()
    with _LOCK:
        mine = limit is not None and _WATCH is None
        if mine:
            done = threading.Event()

            def watch() -> None:
                quiet = Quiet(os.getpid(), limit, without_this_thread=True)
                while not done.wait(quiet.every):
                    if _WAITING:
                        quiet.reset()
                    elif quiet.sample() >= limit:
                        _stop_pass(what, quiet.seconds)
                        return

            _WATCH = (done, threading.Thread(target=watch, name="step-watch", daemon=True))
    if not mine:
        yield
        return
    _WATCH[1].start()
    try:
        yield
    finally:
        done.set()
        with _LOCK:
            watcher, _WATCH = _WATCH[1], None
        watcher.join()
