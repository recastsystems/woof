"""Ctrl-C or a SIGTERM to a forecast door stops the forecast at its next safe point, in seconds.

The door takes SIGTERM and Ctrl-C (SIGINT) for the whole forecast (:func:`install`, called by ``forecast_door.run_forecast``):

* **Setup** (no step loop running): the forecast ends at once, as an exit (:class:`Stopped`, status 143), so the
  door's ``finally`` blocks still run (the store follower's end mark, the run's vertical grid, this receipt).
* **Stepping**: a step loop that declares itself (:func:`stepping`) is let finish the step in hand; it ends at its
  next step boundary (:meth:`Stepping.boundary`), where every history frame it started is complete, and its
  output closes as on any exit. A wait inside the loop (the moving controller's verdict at a frame,
  ``moving_control.MovingControl``) ends at once (:func:`wait`). No moving carrier is sealed at a stop: a carrier
  holds only an instant a controller asked for.
* A second SIGTERM, or a second Ctrl-C, ends the process at once (the default action). One of each is one stop: a
  command that runs the forecast as a stage passes its Ctrl-C on as SIGTERM (woof.hex.run_stop).

The door then writes ``<out>/forecast-stopped.json`` (:func:`receipt`) and does not wait for its store follower (a
CPU-only process of its own session that keeps the hours on disk by itself).

THE BREAKAGE THIS PREVENTS (E4 moving case, 17 Dec 2026): a move decided at the first frame stops the first
forecast and starts the run on the new member at 0 s (``moving_run.Controller.start_over``). The forecast ignored the
controller's SIGTERM for the whole 60 s grace and was killed (61 s of card time, segment rc -9): the handler raised
in the main thread (the LTS coordinator), which then joined the class thread for up to 60 s while that thread kept
waiting for the controller's verdict at the 0.5 h frame, and the door then waited for its store follower to keep
F000 (154.7 s for that segment in the 0.7.10 run).

The handler takes no lock and writes no Python stream: it sets plain attributes, writes one line to fd 2, and raises
only outside a step loop. Waiters poll (:func:`wait`), so no thread blocks on a lock the handler would need.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

SCHEMA = "gpuwm-hex.forecast-stopped/v1"
#: Written in the forecast's output folder when a signal stopped it.
RECEIPT_NAME = "forecast-stopped.json"
#: How often a wait looks at the stop (seconds).
POLL_SECONDS = 0.05


class Stopped(SystemExit):
    """The forecast stopped on a signal (exit status 128 + the signal's number)."""

    def __init__(self, signum: int | None = None):
        import signal

        signum = int(signum if signum is not None else (_state.signum or signal.SIGTERM))
        super().__init__(128 + signum)
        self.signum = signum


class _State:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.door_pid: int | None = None
        self.handler = None
        self.signum: int | None = None
        self.received_wall: float | None = None
        self.received_monotonic: float | None = None
        self.stopped_monotonic: float | None = None
        self.where: dict[str, Any] | None = None
        self.depth = 0          # step loops running that stop at their own boundary
        self.loops_ended = 0    # step loops that ended (a stop outside a loop after one is after the steps)
        self.raised = False     # a Stopped has been raised for this stop


_state = _State()
_depth_lock = threading.Lock()
#: The signals that stopped this door, first first (forecast_door._STOPPED_BY is this list).
STOPPED_BY: list[int] = []


def requested() -> bool:
    """Whether a signal asked this forecast to stop."""
    return _state.signum is not None


def wait(seconds: float) -> bool:
    """Sleep up to ``seconds``; True at once when a stop is (or becomes) requested."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while not requested():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(POLL_SECONDS, remaining))
    return True


def _say(text: str) -> None:
    try:
        os.write(2, f"woof hex: {text}\n".encode())
    except OSError:
        pass


def _handler(signum, _frame):
    import signal

    if os.getpid() != _state.door_pid:
        # A forked child inherited this handler: it ends as the default action would end it.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    if requested() and signum not in STOPPED_BY:
        STOPPED_BY.append(int(signum))
        return
    if requested():
        # The second of the same signal: the default action, at once.
        signal.signal(signum, signal.SIG_DFL)
        _say(f"{signal.Signals(signum).name} again: the forecast ends now")
        os.kill(os.getpid(), signum)
        return
    _state.signum = int(signum)
    _state.received_wall = time.time()
    _state.received_monotonic = time.monotonic()
    STOPPED_BY.append(int(signum))
    name = signal.Signals(signum).name
    if _state.depth > 0:
        _say(f"{name}: the forecast stops at its next step boundary (a second {name} ends it at once)")
        return
    where = "after the steps" if _state.loops_ended else "setup"
    _say(f"{name}: the forecast stops now ({where}; a second {name} ends it at once)")
    _note(where=where)
    _state.raised = True
    raise Stopped(signum)


def install() -> bool:
    """Take SIGTERM for this door (main thread only). An embedding application's own handler is kept; a default or
    ignored SIGTERM is taken and unblocked (a forecast that inherited it ignored or blocked outlived every SIGTERM,
    as 21 of 89 compile workers did on 29 Oct 2026, kernel_compile_worker). True when this door's handler is in
    place."""
    import signal

    if threading.current_thread() is not threading.main_thread():
        return False
    current = signal.getsignal(signal.SIGTERM)
    if current is _handler and _state.door_pid == os.getpid():
        return True
    if current not in (signal.SIG_DFL, signal.SIG_IGN, None):
        return False
    _state.door_pid = os.getpid()
    signal.signal(signal.SIGTERM, _handler)
    if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
        signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "pthread_sigmask"):
        try:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        except (OSError, ValueError):
            pass
    return True


def installed() -> bool:
    import signal

    return signal.getsignal(signal.SIGTERM) is _handler


def _note(**where) -> None:
    if _state.where is None:
        _state.where = {key: value for key, value in where.items() if value is not None}
    if _state.stopped_monotonic is None:
        _state.stopped_monotonic = time.monotonic()


class Stepping:
    """A step loop that stops at its own boundary (:func:`stepping`). Ended by :meth:`close` (or the ``with``)."""

    def __init__(self, route: str | None = None):
        self.route = route
        self.open = False

    def __enter__(self) -> "Stepping":
        with _depth_lock:
            _state.depth += 1
        self.open = True
        if requested() and not _state.raised:
            self.boundary(where="before the first step")
        return self

    def boundary(self, *, where: str = "step boundary", **at) -> None:
        """At a step boundary: raise :class:`Stopped` when a stop was asked for."""
        if not requested():
            return
        _note(where=where, route=self.route, **at)
        self.close(raise_pending=False)
        _state.raised = True
        raise Stopped()

    def leg_end(self, model_seconds: float) -> None:
        """At a step boundary: end a leg that a recovery runs on a shorter step, once its checkpoint is taken
        (woof.hex.forecast_resume). The door then goes on from there on the forecast's own step."""
        from .forecast_resume import reached
        if reached(model_seconds):
            self.close(raise_pending=False)
            raise SystemExit(0)

    def close(self, raise_pending: bool = True) -> None:
        """The loop ended: SIGTERM stops the door at once again. A stop that arrived after the last boundary is
        raised here (``raise_pending``), after the last step."""
        if self.open:
            self.open = False
            with _depth_lock:
                _state.depth -= 1
                _state.loops_ended += 1
        if raise_pending and requested() and not _state.raised:
            _note(where="after the last step", route=self.route)
            _state.raised = True
            raise Stopped()

    def __exit__(self, kind, error, trace) -> None:
        self.close(raise_pending=kind is None)


def stepping(route: str | None = None) -> Stepping:
    """Declare a step loop: while it runs, SIGTERM stops the forecast at the loop's next :meth:`Stepping.boundary`."""
    return Stepping(route)


def receipt() -> dict[str, Any] | None:
    """What stopped this forecast, when, and where; None when no signal did."""
    import signal
    from datetime import datetime, timezone

    if not requested():
        return None
    now = time.monotonic()
    ended = _state.stopped_monotonic if _state.stopped_monotonic is not None else now
    stamp = lambda wall: datetime.fromtimestamp(wall, timezone.utc).isoformat(timespec="milliseconds")
    return {"schema": SCHEMA, "signal": signal.Signals(_state.signum).name, "rc": 128 + _state.signum,
            "received_utc": stamp(_state.received_wall),
            "stopped_utc": stamp(_state.received_wall + (ended - _state.received_monotonic)),
            # From the signal to the stop point (a step boundary, or at once outside a step loop), and to this
            # receipt (the history closed and the door's own records written).
            "seconds_to_stop": round(ended - _state.received_monotonic, 3),
            "seconds_to_receipt": round(now - _state.received_monotonic, 3),
            "where": dict(_state.where or {"where": "outside a step loop"}),
            "carrier": "none: a stop seals no moving carrier"}


def write_receipt(out) -> str | None:
    """``<out>/forecast-stopped.json`` when a signal stopped the forecast and its folder exists (the driver makes
    it; it is never made here, since a rerun into an existing --out is refused)."""
    import json
    from pathlib import Path

    record = receipt()
    if record is None or out is None or not Path(out).is_dir():
        return None
    target = Path(out) / RECEIPT_NAME
    temporary = target.with_suffix(".json.partial")
    temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return str(target)


def reset() -> None:
    """Forget a stop (tests only)."""
    _state.reset()
    STOPPED_BY.clear()
