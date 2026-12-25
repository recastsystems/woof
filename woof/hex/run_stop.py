"""Ctrl-C or a stop signal to a command that runs several stages ends it as ``stopped``, in one line.

``global``, ``regional`` (with members too), ``country``, ``s2s`` and ``hillclimb`` keep ``status.json`` and
``events.jsonl`` (woof.hex.run_status) for whoever watches the run. :func:`take` holds Ctrl-C and SIGTERM for as long as
the command runs. On the first one:

* the stage in hand is asked to stop: a forecast ends at its next step boundary with its frames complete
  (woof.hex.stop_signal), any other child process ends at once;
* the command unwinds through its own ``finally`` blocks, writes ``"state": "stopped"`` with the stage it was in to
  ``status.json``, a ``stopped`` line to ``events.jsonl`` and its receipt, prints one line and exits with status 130
  (Ctrl-C) or 143 (SIGTERM), as a shell expects;
* a second one, or :data:`GRACE_SECONDS` without an end, stops everything at once, with the same record.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13): Ctrl-C on ``woof hex global`` printed a page of Python traceback and left
``status.json`` at "running" for good; SIGTERM ended the command alone, left the same file, and the forecast it had
started kept the card.
"""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

#: How long a stopped command may take to unwind before everything it started is killed.
GRACE_SECONDS = 60.0


class RunStopped(SystemExit):
    """This command was asked to stop (exit status 128 + the signal's number; no traceback)."""

    def __init__(self, signum: int = signal.SIGINT):
        super().__init__(128 + int(signum))
        self.signum = int(signum)


def words(signum: int) -> str:
    return "Ctrl-C" if signum == signal.SIGINT else f"a stop signal ({signal.Signals(signum).name})"


def child_pids(parent: int | None = None) -> list[int]:
    """This process's children (Linux; empty elsewhere, where a console's Ctrl-C reaches them by itself)."""
    found: list[int] = []
    for path in Path(f"/proc/{parent or os.getpid()}/task").glob("*/children"):
        try:
            found += [int(word) for word in path.read_text().split()]
        except (OSError, ValueError):
            pass
    return found


def _signal_children(signum: int) -> None:
    for pid in child_pids():
        try:
            os.kill(pid, signum)
        except OSError:
            pass


def stopped_by(error: BaseException | None) -> int | None:
    """The signal an exception stands for, or None when it is not a stop."""
    if isinstance(error, KeyboardInterrupt):
        return int(signal.SIGINT)
    signum = getattr(error, "signum", None)
    return int(signum) if isinstance(error, SystemExit) and signum is not None else None


class Stops:
    """What :func:`take` returns: ``record`` writes the stop once, ``release`` gives the signals back."""

    def __init__(self, status: Any, *, command: str, work: Path, receipt: Callable[[str], None] | None = None,
                 grace: float = GRACE_SECONDS):
        self.status, self.command, self.work = status, command, Path(work)
        self.receipt, self.grace = receipt, float(grace)
        self.signum: int | None = None
        self._recorded = False
        self._before: dict[int, Any] = {}
        self._ended = threading.Event()

    def install(self) -> "Stops":
        if threading.current_thread() is not threading.main_thread():
            return self
        for signum, default in ((signal.SIGINT, signal.default_int_handler), (signal.SIGTERM, signal.SIG_DFL)):
            # An embedding program's own handler, or an outer command's, is kept.
            if signal.getsignal(signum) == default:
                self._before[signum] = signal.signal(signum, self._asked)
        return self

    def _asked(self, signum: int, _frame: Any) -> None:
        if self.signum is not None:
            self._end_now()
        self.signum = int(signum)
        _signal_children(signal.SIGTERM)
        threading.Thread(target=self._watch, name="run-stop", daemon=True).start()
        raise RunStopped(signum)

    def _watch(self) -> None:
        if not self._ended.wait(self.grace):
            self._end_now()

    def _end_now(self) -> None:
        self.record(RunStopped(self.signum or signal.SIGINT))
        _signal_children(getattr(signal, "SIGKILL", signal.SIGTERM))
        screen = getattr(self.status, "screen", None)       # woof.hex.run_screen: the last lines reach the terminal
        if screen is not None:
            screen.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(128 + (self.signum or signal.SIGINT))

    def record(self, error: BaseException | None) -> bool:
        """When ``error`` is a stop: say so in status.json, events.jsonl, the receipt and one printed line."""
        signum = stopped_by(error)
        if signum is None:
            return False
        if self._recorded:
            return True
        self._recorded = True
        stage = getattr(self.status, "current_stage", None)
        reason = f"stopped by {words(signum)}" + (f" in the {stage} stage" if stage else "")
        if self.status is not None:
            self.status.stopped(reason)
        if self.receipt is not None:
            self.receipt(reason)
        log = getattr(self.status, "log_path", None)
        print(f"\n[{self.command}] {reason}. What had finished is in {self.work}"
              + (f"; log: {log}" if log is not None else ""), file=sys.stderr, flush=True)
        return True

    def release(self) -> None:
        self._ended.set()
        for signum, handler in self._before.items():
            signal.signal(signum, handler)
        self._before.clear()


def take(status: Any, *, command: str, work: Path, receipt: Callable[[str], None] | None = None,
         grace: float = GRACE_SECONDS) -> Stops:
    """Hold Ctrl-C and SIGTERM for ``command`` until :meth:`Stops.release`."""
    return Stops(status, command=command, work=work, receipt=receipt, grace=grace).install()


def run_child(argv: Sequence[str], *, env: dict[str, str] | None = None, grace: float = GRACE_SECONDS) -> int:
    """``subprocess.run(argv).returncode``, with a stopped command waiting for the child it asked to stop.

    THE BREAKAGE THIS PREVENTS: ``subprocess.run`` kills its child at once when the command is interrupted, so a
    forecast lost the frame it was writing."""
    process = subprocess.Popen(list(argv), env=env)
    try:
        return process.wait()
    except BaseException:
        deadline = time.monotonic() + grace
        try:
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
        raise
