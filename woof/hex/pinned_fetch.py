"""Say how a download is going, and go on with a file a dropped connection cut short.

THE BREAKAGES THIS ENDS (woof hex 0.7.13): a new install's first forecast fetched a 235 MB kernel pack, and a plain
global run about 3 GB of physics tables, with one line before the bytes and none while they moved; and a connection that
dropped at 90 % threw the 90 % away, so a slow line never finished.
"""
from __future__ import annotations

import errno
import http.client
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

#: Tries in a row that bring no new byte before a fetch gives up (a try that brought some starts the count again).
ATTEMPTS = 4
#: Seconds between progress lines on a terminal, and in a log.
EVERY_S = (5.0, 15.0)
_BLOCK = 1 << 20
_clock = time.monotonic
_sleep = time.sleep


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def size_words(count: float) -> str:
    """A download's size as a user reads it (decimal, as the pages give sizes)."""
    if count >= 1e9:
        return f"{count / 1e9:,.1f} GB"
    return f"{count / 1e6:,.0f} MB" if count >= 1e6 else f"{max(1, round(count / 1e3)):,} kB"


class Progress:
    """One line every few seconds while the bytes of one or more files arrive, from any number of threads.

    ``total`` is what the files hold, ``have`` what an earlier fetch already brought.  A download that ends inside the
    first interval says nothing."""

    def __init__(self, label: str, total: int, *, have: int = 0, say: Callable[[str], None] | None = None,
                 every: float | None = None):
        self.label, self.total, self.have = label, int(total), int(have)
        self.say = say or _say
        if every is None:
            every = EVERY_S[0 if getattr(sys.stderr, "isatty", lambda: False)() else 1]
        self.every = every
        self.moved = 0
        self.started = self.last = _clock()
        self.lines = 0
        self._lock = threading.Lock()

    def add(self, count: int) -> None:
        """``count`` more bytes are in (negative: a try's bytes are thrown away)."""
        with self._lock:
            self.moved += count
            now = _clock()
            if now - self.last < self.every or self.have + self.moved >= self.total:
                return
            self.last = now
            self.lines += 1
            line = self.line(now)
        self.say(line)

    def line(self, now: float | None = None) -> str:
        now = _clock() if now is None else now
        done = min(self.have + self.moved, self.total)
        rate = self.moved / max(now - self.started, 1e-9)
        text = f"{self.label}: {done / 1e6:,.0f} of {self.total / 1e6:,.0f} MB"
        if self.total:
            text += f" ({100 * done // self.total}%)"
        if rate > 0:
            left = (self.total - done) / rate
            text += f", {rate / 1e6:,.1f} MB/s, about " + (f"{left / 60:,.0f} min" if left >= 90 else
                                                           f"{max(1, round(left)):,} s") + " left"
        return text


def passing(error: BaseException) -> bool:
    """A fault that a new request may not meet: the net_retry rule."""
    from .net_retry import transient
    return transient(error)


def fetch_resumable(url: str, partial: Path, size: int, *, timeout: float = 20, progress: Progress | None = None,
                    ready: Callable[[], bool] | None = None) -> int:
    """``url``'s bytes in ``partial``, taking up where an earlier fetch of it stopped; returns the bytes it brought.

    ``partial`` holds the front of the file at every moment, so a dropped connection, a stopped process or a machine
    switched off costs the bytes in flight.  Nothing is written before the server answers, and ``ready()`` is asked then:
    True means another process finished the file.  A server that knows no byte ranges sends the file from its start.

    A connection that drops is made again, up to ``ATTEMPTS`` times in a row without a new byte.  A host that cannot be
    reached at all costs one attempt, so an install without a network is not slowed.  The caller checks the bytes
    against its pin and removes a file that does not match."""
    partial = Path(partial)
    brought = idle = 0
    asked = False
    failed: BaseException | None = None
    while True:
        have = partial.stat().st_size if partial.is_file() else 0
        if have > size:
            partial.unlink()
            have = 0
        if have == size and size:
            return brought
        before = brought
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"}) if have else url
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if not asked:
                    asked = True
                    if ready is not None and ready():
                        return brought
                    now = partial.stat().st_size if partial.is_file() else 0
                    if now != have:         # another process wrote it while this one waited: ask for the rest of that
                        continue
                if have and not _continues(response, have):
                    if progress is not None:
                        progress.have = 0
                    have = 0
                partial.parent.mkdir(parents=True, exist_ok=True)
                with partial.open("ab" if have else "wb") as out:
                    while have < size:
                        block = response.read(min(_BLOCK, size - have))
                        if not block:
                            raise http.client.IncompleteRead(b"", size - have)
                        out.write(block)
                        have += len(block)
                        brought += len(block)
                        if progress is not None:
                            progress.add(len(block))
                return brought
        except Exception as error:   # noqa: BLE001 (only a passing one is tried again; every other is raised as it came)
            if isinstance(error, urllib.error.HTTPError) and error.code == 416 and have:
                partial.unlink(missing_ok=True)   # the part kept here is not of the file the server holds now
            elif not passing(error) or (not brought and _no_host(error)):
                raise
            failed = error
        idle = 0 if brought > before else idle + 1
        if idle >= ATTEMPTS:
            if not have:
                raise failed
            raise ConnectionError(f"{url}: {size_words(have)} of {size_words(size)} came, then {ATTEMPTS} tries brought "
                                  f"no new byte ({failed}); the part is kept, and the next fetch goes on from it"
                                  ) from failed
        _sleep(min(2.0 ** idle, 15.0))


def _no_host(error: BaseException) -> bool:
    """No server answered at all: a refused or unreachable address, a name that does not resolve, a connect timeout."""
    if isinstance(error, urllib.error.URLError) and not isinstance(error, urllib.error.HTTPError):
        error = error.reason if isinstance(error.reason, BaseException) else error
    return isinstance(error, (ConnectionRefusedError, TimeoutError, socket.gaierror)) or (
        isinstance(error, OSError) and error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH))


def _continues(response: Any, have: int) -> bool:
    """Whether an answer carries the file from byte ``have`` on (a server may send the whole file instead)."""
    answered = (response.headers.get("Content-Range") or "").strip()
    return getattr(response, "status", None) == 206 and answered.startswith(f"bytes {have}-")


def link_or_copy(source: Path, target: Path) -> str:
    """The same bytes under a second name, without a second copy where the disk allows it: ``hard link`` or ``copy``."""
    import shutil
    import tempfile
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    os.close(handle)
    try:
        os.unlink(temporary)
        try:
            os.link(Path(source).resolve(), temporary)
            how = "hard link"
        except OSError:
            shutil.copyfile(source, temporary)
            how = "copy"
        os.replace(temporary, target)
        return how
    finally:
        Path(temporary).unlink(missing_ok=True)
