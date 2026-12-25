"""What ``regional``, ``global`` and ``country`` show while they run: stage, hour, warnings and the map folder.

:func:`show` points this process's output, and that of every program its stages start, at one file,
``<work>/<command>-output.log``, and copies to the screen the lines a person acts on:

* each stage as it starts and how long it took, each forecast hour as its frame appears, a sign of life every
  :data:`QUIET_SECONDS` while a long stage says nothing, and at the end the map page;
* every other line the stages print except the kinds in :data:`LOG_ONLY` (tuning records, renderer and converter
  bookkeeping, whole receipts), which are in the file. A line of a kind not listed is shown, so a new warning is never
  hidden. A shown line longer than :data:`LINE_CHARACTERS` is cut, and says where the whole one is.

``WOOF_HEX_SCREEN=full`` shows everything where it always was. A program that has replaced ``sys.stdout`` (a notebook, a
test) is left as it is.

The output goes to a file, not a pipe: a helper that outlives the command (the scorer, the store's follower) keeps a
place to write.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): three 6 h regions printed 4.3 MB of text on the screen, 4.2 MB of it three
receipts of 1.4 MB on one line each, and the few lines a user needs were lost in it. No line said which hour a forecast
had reached.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable

ENV = "WOOF_HEX_SCREEN"
#: The longest the screen says nothing while a stage works (a host that watches the output for life reads this too).
QUIET_SECONDS = 60.0
LINE_CHARACTERS = 400
POLL_SECONDS = 0.25

#: Lines the file keeps and the screen does not show, by how they start.
LOG_ONLY = (
    # records for programs: kernel tuning, admission, initialization, the finished forecast's whole receipt
    '{"', "[{", "RECEIPT ", "ADMISSION ", "TIME-LEDGER", "time ledger",
    # the map pipeline's own bookkeeping
    "RENDER ", "CATALOG ", "CONVERT ", "HOST-BUDGET ", "FRAME-JOBS ", "BASEMAP ", "COLUMNS ", "SERIES ", "SCRATCH ",
    "MANIFEST ", "TILES ", "GRATICULE ", "DOOR ", "FRAME ", "POINTS ", "UNAVAILABLE ", "SKIPPED ", "PRODUCTS ",
    # the forecast's bookkeeping
    "STORE ", "VERTICAL ", "history writer:", "hailcast: armed", "woof hex: waiting for process",
    "CORRECT MODE:   applied corrections", "PHYSICS MODE ",
    # a storm day has these from the first step on; the screen says it once, when the forecast ends (Screen._event)
    "hex scalar donor:", "hex scalar transport: Courant number past", "hex scalar transport: rate class",
)
#: Shown although their kind is in :data:`LOG_ONLY`.
SHOWN = ("PRODUCTS done", "PRODUCTS refused", "PRODUCTS failed", "PRODUCTS reflectivity", "PRODUCTS live: failed")
#: A word that makes a line worth showing whatever its kind.
ALARM = re.compile(r"\b(WARNING|REFUSED|DEFECT|ERROR|Error|Traceback|out of memory)\b|failed=[1-9]")
#: What woof.hex.scalar_substep writes at its first five steps in parts and at every hundredth: parts, steps so far, most parts.
_PARTS = re.compile(r"hex scalar transport: Courant number past .*\(steps so far (\d+), most needed (\d+)\)")
_FRAME = re.compile(r"history.*?(\d{4}-\d\d-\d\d[_T]\d\d[.:]\d\d[.:]\d\d)")


def shown(line: str) -> bool:
    """Whether the screen shows this line (a whole JSON record is never shown, whatever words it holds)."""
    text = line.strip()
    if not text or text.startswith(('{"', "[{")):
        return False
    return text.startswith(SHOWN) or not text.startswith(LOG_ONLY) or bool(ALARM.search(text))


def _seconds(value: float) -> str:
    whole = int(round(value))
    if whole < 60:
        return f"{whole} s"
    return f"{whole // 60} min {whole % 60} s" if whole < 3600 else f"{whole // 3600} h {whole % 3600 // 60} min"


class Screen:
    """One running command's screen (:func:`show`); :meth:`close` puts the output back, whatever ended the run."""

    def __init__(self, status: Any, *, command: str, work: Path, hours: float | None = None,
                 forecast: Path | None = None, maps: Path | None = None, members: bool = False):
        self.members = members          # an ensemble: each member that ends a stage is a line
        self.status, self.command, self.work = status, command, Path(work)
        self.hours, self.forecast, self.maps = hours, forecast, maps
        self.path = self.work / f"{command}-output.log"
        self.active = False
        self._began = self._stage_began = self._spoke = time.monotonic()
        self._stage: str | None = None
        self._first: datetime | None = None
        self._hour = -1
        self._partial = b""
        self._block = False
        self._lock = threading.RLock()
        self._parts = (0, 0)            # steps that moved their water in parts, and the most parts of one step
        self._closing = threading.Event()

    # -- the output ------------------------------------------------------------------------------------------------
    def open(self) -> "Screen":
        if os.environ.get(ENV, "").strip().lower() == "full":
            return self
        try:
            if (sys.stdout.fileno(), sys.stderr.fileno()) != (1, 2):
                return self
            log = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        except (AttributeError, OSError, ValueError):       # replaced streams, or a folder that cannot be written
            return self
        sys.stdout.flush()
        sys.stderr.flush()
        self._stream = self.path.open("rb")
        self._stream.seek(0, os.SEEK_END)
        self._out, self._err = os.dup(1), os.dup(2)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.close(log)
        self.active = True
        self.status.listeners.append(self._event)
        self.say(f"every line the stages print is in {self.path} ({ENV}=full shows them here)")
        self._thread = threading.Thread(target=self._follow, name="run-screen", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if not self.active:
            return
        sys.stdout.flush()
        sys.stderr.flush()
        self._closing.set()
        self._thread.join(5.0)
        with self._lock:
            self.active = False
            if self._event in self.status.listeners:
                self.status.listeners.remove(self._event)
            os.dup2(self._out, 1)
            os.dup2(self._err, 2)
            os.close(self._out)
            os.close(self._err)
            self._stream.close()

    def _write(self, line: str) -> None:
        with self._lock:
            if not self.active:
                return
            self._spoke = time.monotonic()
            data = (line + "\n").encode("utf-8", "replace")
            try:
                while data:
                    data = data[os.write(self._out, data):]
            except OSError:
                pass        # a closed terminal does not end the run

    def say(self, text: str) -> None:
        self._write(f"[{self.command}] {text}")

    # -- what the stages print ---------------------------------------------------------------------------------------
    def _follow(self) -> None:
        while True:
            closing = self._closing.is_set()
            self._read()
            self._look_for_hours()
            if closing:
                if self._partial:
                    self._line(self._partial.decode("utf-8", "replace"))
                    self._partial = b""
                return
            if self._stage is not None and time.monotonic() - self._spoke >= QUIET_SECONDS:
                self.say(f"{self._stage}: working, {_seconds(time.monotonic() - self._stage_began)}")
            self._closing.wait(POLL_SECONDS)

    def _read(self) -> None:
        with self._lock:
            while chunk := self._stream.read(1 << 20):
                *lines, self._partial = (self._partial + chunk).split(b"\n")
                for line in lines:
                    self._line(line.decode("utf-8", "replace"))

    def _line(self, line: str) -> None:
        # A bar redraws its line with carriage returns: only what stands at the end was meant to stay.
        line = line.rstrip("\r").rsplit("\r", 1)[-1].rstrip()
        # An indented JSON document: from its lone brace to the matching one.
        if self._block:
            self._block = line not in ("}", "]")
            return
        if line in ("{", "["):
            self._block = True
            return
        if parts := _PARTS.match(line):
            self._parts = max(self._parts, (int(parts[1]), int(parts[2])))
        if shown(line):
            self._write(line if len(line) <= LINE_CHARACTERS else
                        f"{line[:LINE_CHARACTERS]} ... ({len(line):,} characters, whole in {self.path})")

    # -- stages and hours ---------------------------------------------------------------------------------------------
    def _event(self, kind: str, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        sys.stdout.flush()
        self._read()            # what the stage printed before this event stands before it on the screen
        if kind == "stage-start":
            self._stage, self._stage_began, self._parts = payload.get("stage"), now, (0, 0)
            self.say(f"{self._stage} ...")
        elif kind == "stage-end":
            if self._parts[0]:
                self.say(f"{payload.get('stage')}: rain, cloud and vapour moved in up to {self._parts[1]} parts on "
                         f"{self._parts[0]:,} or more steps, because the wind crossed a grid cell within one step "
                         f"(usual in storms; details in {self.path.name})")
            self.say(f"{payload.get('stage')}: done in {_seconds(now - self._stage_began)}")
            self._stage = None
        elif kind == "step" and self.members and payload.get("note") and not str(payload["note"]).endswith(" bytes"):
            count = payload.get("step_count")
            self.say(f"{payload.get('stage')}: {payload.get('step')}" + (f" of {count}" if count else "")
                     + f", {str(payload['note']).replace(' exited 0 in ', ' done in ')}")
        elif kind == "stage-skip":
            self.say(f"{payload.get('stage')}: skipped, {payload.get('reason')}")
        elif kind == "done":
            self._look_for_hours()
            pages = sorted(self.maps.glob("*/index.html"), key=lambda p: p.stat().st_mtime) if self.maps else []
            self.say(f"done in {_seconds(now - self._began)}" + (f". Maps: {pages[-1]}" if pages else ""))

    def _look_for_hours(self) -> None:
        if self._stage != "forecast" or self.forecast is None:
            return
        with self._lock:
            self._hours_now()

    def _hours_now(self) -> None:
        try:
            times = sorted(datetime.strptime(found[1].replace(":", ".").replace("T", "_"), "%Y-%m-%d_%H.%M.%S")
                           for entry in os.scandir(self.forecast)
                           if entry.name.endswith(".nc") and (found := _FRAME.match(entry.name)))
        except (OSError, ValueError):
            return
        if not times:
            return
        self._first = self._first or times[0]
        hour = int((times[-1] - self._first).total_seconds() // 3600)
        if hour > self._hour:
            self._hour = hour
            self.say(f"forecast hour {hour}" + (f" of {self.hours:g}" if self.hours else ""))


def show(status: Any, *, command: str, work: Path, hours: float | None = None, forecast: Path | None = None,
         maps: Path | None = None, members: bool = False) -> Screen:
    """Take the screen for ``command`` until :meth:`Screen.close`; ``status`` is its StatusWriter."""
    screen = Screen(status, command=command, work=work, hours=hours, forecast=forecast, maps=maps,
                    members=members).open()
    status.screen = screen
    return screen
