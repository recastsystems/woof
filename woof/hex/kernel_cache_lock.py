"""One process makes a kernel image and the others wait for it, never without an end.

THE BREAKAGE THIS ENDS (gfs_v17 adjoint-test, 240 km, 3 and 4 Dec 2026; woof hex 0.7.1 to 0.7.7).  The
module lock beside CuPy's cache was a blocking ``flock``.  The forecast thread took a module's lock and then
waited for the prewarm's copy of that module, while the prewarm's compile waited for the same lock; neither
could go on, and every other run on that cache waited behind them (14 min once, 56 min once, until killed).
A plain blocking ``flock`` also holds until the last copy of its descriptor closes: a run killed or stopped
in a compile, or one that forked a helper meanwhile, left the next run on that cache waiting, silent.

THE RULES HERE are woof's own (``woof.kernel_cache_lock`` in 3.0.16; this copy keeps 3.0.14 and 3.0.15
working).  The holder writes who it is into the lock file.  A waiter looks again every quarter of a second
at most and goes on as soon as the work is on disk.  A lock whose holder has ended, or stays stopped, is
taken over.  Any other wait ends after :data:`WAIT_SECONDS`, and the waiter then does the work itself.  A
wait longer than :data:`NOTICE_SECONDS`, or one that ends at the limit, prints one line; a takeover says so
in one line.  A thread that waits for another thread or process gives its locks back first
(:func:`released`).

THE LOCK ONLY SAVES WORK.  CuPy's cache and the warm store write a temporary file, rename it into place and
check what they read, so a caller that goes on without the lock can repeat a compile, never load part of
an image.

``WOOF_KERNEL_LOCK_WAIT`` is the longest wait in seconds; 0 never waits.  On a file system without locks
every run does the work itself, as before.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

WAIT_ENV = "WOOF_KERNEL_LOCK_WAIT"
#: The longest wait on a holder that still runs: far past the longest single compile on record (sfclay, 115 s).
WAIT_SECONDS = 1800.0
#: A wait this long is worth a line on the terminal.
NOTICE_SECONDS = 10.0
#: How long a holder must look ended, or stopped, before its lock is taken over.  The first covers the
#: moment between a new holder's lock and its record; the second a debugger's or a job control pause.
ENDED_SECONDS = 1.0
STOPPED_SECONDS = 5.0
_POLL_SECONDS = (0.02, 0.25)
_RECORD_BYTES = 4096
#: Windows locks a byte range, and other processes cannot read a locked byte: one far past the record.
_WINDOWS_BYTE = 1 << 30


def wait_limit() -> float:
    """The longest wait in seconds, from :data:`WAIT_ENV` or the default."""
    text = os.environ.get(WAIT_ENV, "").strip()
    try:
        value = float(text) if text else WAIT_SECONDS
    except ValueError:
        return WAIT_SECONDS
    return value if value >= 0.0 else WAIT_SECONDS


def _lock(handle) -> None:
    """Take the lock without waiting; OSError with :data:`_BUSY` when another holds it."""
    if os.name == "nt":
        import msvcrt
        os.lseek(handle.fileno(), _WINDOWS_BYTE, os.SEEK_SET)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


_BUSY = (errno.EAGAIN, errno.EACCES, errno.EINTR, errno.EDEADLK)


def _unlock(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(handle.fileno(), _WINDOWS_BYTE, os.SEEK_SET)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return
        import fcntl
        # Not the close alone: a helper process forked meanwhile holds a copy of this descriptor.
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _read(path) -> str:
    with open(path, encoding="ascii", errors="replace") as stream:
        return stream.read()


@lru_cache(maxsize=1)
def _place() -> str | None:
    """This machine, boot and process namespace: where a process id means one process."""
    try:
        return "/".join((os.uname().nodename, _read("/proc/sys/kernel/random/boot_id").strip(),
                         os.readlink("/proc/self/ns/pid")))
    except (AttributeError, OSError):
        return None


def _process(pid: int) -> tuple[str, str] | None:
    """(state letter, start time) of a live process, None when there is no such process.

    Only where :func:`_place` names this machine: on Windows signal 0 is Ctrl-C, not a question.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass  # it runs as another user
    try:
        # The command name may hold spaces and brackets; the numbers follow the last bracket.
        fields = _read(f"/proc/{pid}/stat").rpartition(")")[2].split()
        return fields[0], fields[19]
    except (OSError, IndexError):
        return "?", "?"


def _record(what: str) -> dict:
    place = _place()
    own = None if place is None else _process(os.getpid())
    return {"pid": os.getpid(), "place": place, "started": own[1] if own else "?", "what": what}


def _owner(handle) -> dict | None:
    """Who holds the lock, as it wrote it; None when nothing readable is there."""
    try:
        os.lseek(handle.fileno(), 0, os.SEEK_SET)
        row = json.loads(os.read(handle.fileno(), _RECORD_BYTES))
        return row if isinstance(row, dict) and isinstance(row.get("pid"), int) else None
    except (OSError, ValueError):
        return None


def _state(owner: dict | None) -> str:
    """``ended``, ``stopped`` or ``running``: what this process can see of the lock's holder."""
    place = _place()
    if owner is None or place is None or owner.get("place") != place:
        return "running"  # another machine, or a release that wrote no record: only the time limit applies
    now = _process(owner["pid"])
    if now is None:
        return "ended"
    state, started = now
    if "?" not in (started, owner.get("started")) and started != owner.get("started"):
        return "ended"  # its process id belongs to a newer process
    return {"Z": "ended", "X": "ended", "T": "stopped"}.get(state, "running")


def _current(handle, path: Path) -> bool:
    """Whether the open file is still the one at ``path``; a lock that was taken over is not."""
    try:
        here, there = os.fstat(handle.fileno()), os.stat(path)
    except OSError:
        return False
    return (here.st_dev, here.st_ino) == (there.st_dev, there.st_ino)


def _retire(handle, path: Path, owner: dict) -> bool | None:
    """Remove a lock file whose holder ended or stopped, so the next one to open the path gets a new lock.

    True when this process removed it, None when another waiter already had, False when it could not
    look (the next poll tries again).  Removals go one at a time, and look again first: a waiter that
    judged the old file late must not remove the new one.
    """
    try:
        with open(path.with_name("takeover.lock"), "a+b", buffering=0) as guard:
            _lock(guard)
            try:
                if _current(handle, path) and _owner(handle) == owner:
                    os.unlink(path)
                    return True
                return None
            finally:
                _unlock(guard)
    except OSError:
        return False


def _say(text: str) -> None:
    try:
        print(f"woof hex: {text}", file=sys.stderr, flush=True)
    except (OSError, ValueError, AttributeError):
        pass  # a closed terminal does not stop a compile


def _span(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


def take(path, what: str, *, ready=None, limit: float | None = None):
    """The locked file, for :func:`give`; None to go on without the lock.  See :func:`held`."""
    path, what = Path(path), str(what)
    limit = wait_limit() if limit is None else min(wait_limit(), limit)
    handle = None
    began = time.monotonic()
    pause = _POLL_SECONDS[0]
    noticed = False
    seen, since = None, began
    try:
        while True:
            try:
                if handle is None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = open(path, "a+b", buffering=0)
                _lock(handle)
            except OSError as error:
                if handle is None or error.errno not in _BUSY:
                    if handle is not None:
                        handle.close()
                    return None  # a cache that cannot be written, or a file system without locks
            else:
                if _current(handle, path):
                    try:
                        handle.truncate(0)
                        handle.write(json.dumps(_record(what)).encode("utf-8"))
                    except OSError:
                        pass  # a full disk: the lock holds, only its record is missing
                    return handle
                _unlock(handle)  # taken over while this process waited: lock the new file
                handle.close()
                handle = None
                continue
            if ready is not None and ready():
                handle.close()
                return None
            now = time.monotonic()
            owner = _owner(handle)
            state = _state(owner)
            if (owner, state) != seen:
                seen, since = (owner, state), now
            holder = ("another process" if owner is None else
                      "another thread of this run" if (owner["pid"], owner.get("place")) == (os.getpid(), _place())
                      else f"process {owner['pid']}")
            needed = {"ended": ENDED_SECONDS, "stopped": STOPPED_SECONDS}.get(state)
            retired = False if needed is None or now - since < needed else _retire(handle, path, owner)
            if retired is not False:
                if retired:
                    _say(f"{holder} {'ended' if state == 'ended' else 'is stopped'} while it was making "
                         f"{what}; this run makes it instead.")
                handle.close()
                handle = None
                continue
            if now - began >= limit:
                if limit > 0.0 and not noticed:  # the waiting line already named this end
                    _say(f"{holder} has not finished {what} in {_span(limit)}; this run makes it itself.")
                handle.close()
                return None
            if not noticed and now - began >= NOTICE_SECONDS:
                noticed = True
                _say(f"waiting for {holder} to finish {what}; after {_span(limit)} this run makes it itself.")
            time.sleep(max(0.0, min(pause, limit - (now - began))))
            pause = min(pause * 1.5, _POLL_SECONDS[1])
    except BaseException:
        if handle is not None:
            handle.close()
        raise


def give(handle) -> None:
    """Free the lock :func:`take` returned; None is nothing to free."""
    if handle is None:
        return
    try:
        handle.truncate(0)
    except OSError:
        pass
    _unlock(handle)
    try:
        handle.close()
    except OSError:
        pass


_THREAD = threading.local()


def mine() -> dict:
    """The locks this thread holds through :func:`held`: path to ``[locked file or None, what]``."""
    rows = getattr(_THREAD, "rows", None)
    if rows is None:
        rows = _THREAD.rows = {}
    return rows


@contextlib.contextmanager
def held(path, what: str, *, ready=None, limit: float | None = None):
    """Hold the lock at ``path`` for the block; yields False when the block runs without it.

    ``what`` names the work in the waiting line.  ``ready()`` is asked while waiting and ends the wait
    when the work is already done.  After the wait the caller looks at its store again, as before.  A
    thread that holds the lock already goes straight on: a second descriptor would wait on itself.
    """
    key = os.path.abspath(path)
    rows = mine()
    if key in rows:
        yield rows[key][0] is not None
        return
    row = rows[key] = [take(path, what, ready=ready, limit=limit), str(what)]
    try:
        yield row[0] is not None
    finally:
        rows.pop(key, None)
        give(row[0])


@contextlib.contextmanager
def released():
    """Give back this thread's locks while it waits for another thread or process, then take them again.

    A thread that waits for work done elsewhere must hold none of these locks: that work may need one
    of them, and neither side could go on (0.7.1 to 0.7.7, 14 and 56 min, until killed).
    """
    given = [(key, row) for key, row in mine().items() if row[0] is not None]
    for _, row in given:
        give(row[0])
        row[0] = None
    try:
        yield
    finally:
        for key, row in given:
            row[0] = take(key, row[1])


__all__ = ["ENDED_SECONDS", "NOTICE_SECONDS", "STOPPED_SECONDS", "WAIT_ENV", "WAIT_SECONDS", "give", "held", "mine",
           "released", "take", "wait_limit"]
