"""What a download says while it runs: the engine's own lines that show it moving, and a line whenever nothing does.

THE BREAKAGE THIS PREVENTS (21 Dec 2026, a regional HRRR start on a shared machine): the first hour printed nothing for
105 s before its download began (the engine cleared its shared download store first), and a packaged source printed one
``FETCH`` line and then nothing until its last file had landed. A waiting download and a hung command looked the same.
"""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path

#: Seconds without a new byte before the first line, and between later ones.
QUIET_AFTER_S = 15.0
QUIET_AGAIN_S = 60.0

#: What the engine's download log holds that a person waiting wants to see.
_MOVING = (" starting (", " files done", "another fetch on this box", "waited ", "waiting ", "asking again")


class Listening:
    """The clock of one download: when it last moved, and how long it took to start."""

    def __init__(self, label: str, log, *, after: float, again: float):
        self.label, self.log, self.after, self.again = label, log, after, again
        self.began = self.last = time.monotonic()
        self.first: float | None = None
        self._due = after
        self._seen: object = None

    def heard(self) -> None:
        self.last, self._due = time.monotonic(), self.after
        if self.first is None:
            self.first = self.last

    def event(self, name: str, **fields) -> None:
        """An engine transfer event; one that repeats the last byte count is no movement."""

        facts = (name, fields.get("file"), fields.get("bytes"))
        if facts != self._seen:
            self._seen = facts
            self.heard()

    @property
    def waited_s(self) -> float:
        """Seconds before the first file started (all of them when none did)."""

        return round((self.first if self.first is not None else time.monotonic()) - self.began, 3)

    def tick(self) -> None:
        quiet = time.monotonic() - self.last
        if quiet < self._due:
            return
        self._due = quiet + self.again
        what = "no file has started" if self.first is None else "nothing new has arrived"
        self.log(f"{self.label}: {what} for {quiet:.0f} s; the download waits for its host, for another download of the "
                 "same files on this machine, or for the disk")


@contextlib.contextmanager
def listening(label: str, log, *, log_file: Path | None = None, after: float = QUIET_AFTER_S,
              again: float = QUIET_AGAIN_S):
    """Say through ``log`` what a download inside the block is doing.

    ``log_file`` is the log of a download run as its own process: its transfer lines are passed on as they are written.
    Without it the engine's transfer events in this process are followed; the engine prints its own lines then.
    """

    heard = Listening(label, log, after=after, again=again)
    stop = threading.Event()
    offset = 0

    def relay() -> None:
        nonlocal offset
        try:
            with open(log_file, "rb") as handle:
                handle.seek(offset)
                text = handle.read()
        except OSError:
            return
        text = text[:text.rfind(b"\n") + 1]
        if not text:
            return
        offset += len(text)
        for line in text.decode("utf-8", "replace").replace("\r", "\n").splitlines():
            if any(words in line for words in _MOVING):
                if " starting (" in line or " files done" in line:
                    heard.heard()
                log(line.strip())

    def follow() -> None:
        while not stop.wait(min(1.0, after / 4)):
            if log_file is not None:
                relay()
            heard.tick()

    sink = contextlib.nullcontext()
    if log_file is None:
        try:
            from woof.progress import event_sink
            sink = event_sink(heard.event)
        except ImportError:  # an engine without transfer events: the lines count from the start alone
            pass
    thread = threading.Thread(target=follow, name="download-words", daemon=True)
    with sink:
        thread.start()
        try:
            yield heard
        finally:
            stop.set()
            thread.join(timeout=5)
            if log_file is not None:
                relay()
