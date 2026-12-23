"""The rank processes of a multi-card run, stopped together when one of them fails.

THE BREAKAGE THIS PREVENTS: the multi-card drivers joined their rank processes one after another. When a rank stopped
with an error, the others waited for it at their next halo exchange (a stream on the card waiting for a flag the dead
rank would never write, which no host-side check reaches), and the driver waited on rank 0 for ever. On the 15 km globe
at --max-vram-gib 84 (8 x 96 GB cards, 17 Dec 2026) ranks 1, 4 and 6 ran out of card memory in the first adjoint and the
other five held their full cards at 0 % until the run was ended by hand.

Now the driver waits on every rank at once. The first rank that fails (an error it reports, or a non-zero exit) starts
the stop: the shared abort flag is raised, so ranks waiting in a host-side barrier stop at once; ranks still running
RANK_STOP_GRACE_S later are sent SIGTERM, and SIGKILL RANK_KILL_AFTER_S after that. The driver then raises RankFailure,
which names the rank that failed first and its error. Rank processes also die with the driver (PR_SET_PDEATHSIG), so a
driver ended from outside (a timeout, a kill) never leaves ranks holding cards.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import traceback
from multiprocessing.connection import wait as _wait_sentinels
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

#: Seconds the other ranks get, after the first failure, to stop on their own (the abort flag) or report their own
#: error, before they are sent SIGTERM.
RANK_STOP_GRACE_S = 10.0
#: Seconds from SIGTERM to SIGKILL.
RANK_KILL_AFTER_S = 10.0
#: Seconds between looks at the ranks while they run.
RANK_POLL_S = 0.5
#: The error a rank raises when it stopped because another rank raised the abort flag (distributed_4dvar.ShmComm).
PEER_ABORT_TEXT = "Peer rank signaled abort"


class RankFailure(RuntimeError):
    """A rank of a multi-card run failed; every rank has been stopped."""

    def __init__(self, label: str, first: Optional[int], reports: Mapping[int, Mapping[str, Any]],
                 exit_codes: Mapping[int, Optional[int]], stopped: Sequence[int], stop_s: Optional[float]) -> None:
        self.first_rank = first
        self.reports = dict(reports)
        self.exit_codes = dict(exit_codes)
        self.stopped = list(stopped)
        self.stop_s = stop_s
        super().__init__(describe_failure(label, first, reports, exit_codes, stopped, stop_s))


def _ranks_text(ranks: Sequence[int]) -> str:
    rs = sorted(int(r) for r in ranks)
    return ("rank " if len(rs) == 1 else "ranks ") + ", ".join(str(r) for r in rs)


def _exit_text(code: Optional[int]) -> str:
    if code is None:
        return "still running"
    if code < 0:
        try:
            return f"ended by {signal.Signals(-code).name}"
        except ValueError:
            return f"ended by signal {-code}"
    return f"exit code {code}"


def describe_failure(label: str, first: Optional[int], reports: Mapping[int, Mapping[str, Any]],
                     exit_codes: Mapping[int, Optional[int]], stopped: Sequence[int],
                     stop_s: Optional[float]) -> str:
    """One paragraph: which rank failed first and with what, which failed after it, which the driver stopped."""
    head = f"{label}: " if label else ""
    if first is None:
        return head + "a rank failed (no rank reported an error)"
    rep = reports.get(first)
    what = rep.get("error", "") if rep else _exit_text(exit_codes.get(first))
    where = f" at {rep['where']}" if rep and rep.get("where") else ""
    parts = [f"{head}rank {first} failed first: {what}{where}"]
    own = [r for r in reports if r != first and PEER_ABORT_TEXT not in str(reports[r].get("error", ""))]
    own += [r for r, c in exit_codes.items() if r != first and r not in reports and c not in (0, None)
            and r not in stopped]
    if own:
        parts.append(f"{_ranks_text(own)} failed too")
    aborted = [r for r in reports if r != first and PEER_ABORT_TEXT in str(reports[r].get("error", ""))]
    if aborted:
        parts.append(f"{_ranks_text(aborted)} stopped at the abort flag")
    if stopped:
        when = f" {stop_s:.0f} s after the first failure" if stop_s is not None else ""
        were = "was" if len(stopped) == 1 else "were"
        parts.append(f"{_ranks_text(stopped)} {were} still running and {were} ended by the driver{when}")
    return "; ".join(parts)


def report_rank_failure(report_dir: Optional[str], rank: int, exc: Optional[BaseException] = None) -> None:
    """Called by a rank in its error path, before it re-raises: leaves its error where the driver reads it. Never
    raises (the rank's own error is the one that matters)."""
    if not report_dir:
        return
    try:
        et, ev, tb = sys.exc_info() if exc is None else (type(exc), exc, exc.__traceback__)
        frames = traceback.extract_tb(tb) if tb is not None else []
        own = [f for f in frames if "woof_rda" in f.filename or "woof" in f.filename] or frames
        where = f"{Path(own[-1].filename).name}:{own[-1].lineno} ({own[-1].name})" if own else ""
        msg = str(ev).strip()
        first = msg.splitlines()[0].strip() if msg else ""
        name = getattr(et, "__name__", "Error")
        rec = {"rank": int(rank), "t": time.time(), "pid": os.getpid(),
               "error": (f"{name}: {first}" if first else name)[:500], "where": where}
        d = Path(report_dir)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"rank{int(rank)}.json.tmp"
        tmp.write_text(json.dumps(rec), encoding="utf-8")
        os.replace(tmp, d / f"rank{int(rank)}.json")
    except Exception:
        pass


def read_rank_reports(report_dir: Optional[str]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    if not report_dir:
        return out
    d = Path(report_dir)
    if not d.is_dir():
        return out
    for p in d.glob("rank*.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            out[int(rec["rank"])] = rec
        except Exception:
            continue
    return out


def die_with_parent() -> None:
    """Called first in a rank process: the kernel sends it SIGKILL when the driver that started it dies, however the
    driver ends. Linux only; elsewhere nothing."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        import multiprocessing as mp

        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        parent = mp.parent_process()
        if parent is not None and parent.pid is not None and os.getppid() != parent.pid:
            os._exit(1)   # the driver died before the line above took effect
    except Exception:
        pass


def end_with_parent() -> None:
    """Called first in a worker process of a pool: a thread waits for the program that started the pool and ends the
    worker with it, however that program ends (killed, stopped, crashed). A pool closes its workers only when its program
    ends by itself; without this they stay for ever, one holding the queue and the rest waiting for it. Works with every
    way Python starts a process, where :func:`die_with_parent` needs the parent to be the process that forked."""
    import multiprocessing as mp

    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        _wait_sentinels([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch, name="end-with-parent", daemon=True).start()


def _first_failed(reports: Mapping[int, Mapping[str, Any]], exit_order: Sequence[int]) -> Optional[int]:
    """The rank that failed first: the earliest error a rank reported of its own; else the first rank that exited
    non-zero without a report (killed outright); else the earliest report."""
    def earliest(recs: Mapping[int, Mapping[str, Any]]) -> int:
        return min(recs, key=lambda r: (float(recs[r].get("t", 0.0)), r))

    own = {r: rec for r, rec in reports.items() if PEER_ABORT_TEXT not in str(rec.get("error", ""))}
    if own:
        return earliest(own)
    silent = [r for r in exit_order if r not in reports]
    if silent:
        return silent[0]
    if reports:
        return earliest(reports)
    return exit_order[0] if exit_order else None


def run_ranks(procs: Sequence[Any], *, report_dir: Optional[str] = None,
              abort: Optional[Callable[[], None]] = None, label: str = "",
              grace_s: Optional[float] = None, kill_after_s: Optional[float] = None,
              poll_s: Optional[float] = None, log: Callable[[str], None] = None) -> None:
    """Start the rank processes (multiprocessing Process objects, rank r at index r) and wait for all of them. Returns
    when every rank exited with 0. When one fails, stops the rest (see the module text) and raises RankFailure.
    If the driver itself is interrupted (an exception here, KeyboardInterrupt, SystemExit), the ranks are stopped the
    same way before it propagates."""
    grace = RANK_STOP_GRACE_S if grace_s is None else float(grace_s)
    kill_after = RANK_KILL_AFTER_S if kill_after_s is None else float(kill_after_s)
    poll = RANK_POLL_S if poll_s is None else float(poll_s)
    say = log or (lambda s: print(s, file=sys.stderr, flush=True))
    alive: Dict[int, Any] = {}
    exit_codes: Dict[int, Optional[int]] = {}
    exit_order: List[int] = []
    stopped: List[int] = []
    t_fail: Optional[float] = None
    t_stopped: List[float] = []
    reports: Dict[int, Dict[str, Any]] = {}

    def _reap() -> None:
        for r, p in list(alive.items()):
            if not p.is_alive():
                p.join()
                exit_codes[r] = p.exitcode
                del alive[r]
                if p.exitcode != 0:
                    exit_order.append(r)

    def _stop_all() -> None:
        for r, p in alive.items():
            try:
                p.terminate()
            except Exception:
                pass
        t_end = time.monotonic() + kill_after
        for r, p in list(alive.items()):
            p.join(max(0.0, t_end - time.monotonic()))
        for r, p in list(alive.items()):
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
                p.join(5.0)
        for r, p in list(alive.items()):
            stopped.append(r)
            exit_codes[r] = p.exitcode
            del alive[r]
        t_stopped.append(time.monotonic())

    try:
        for r, p in enumerate(procs):
            p.start()
            alive[r] = p
        while alive:
            _wait_sentinels([p.sentinel for p in alive.values()], timeout=poll)
            _reap()
            if t_fail is None:
                reports = read_rank_reports(report_dir)
                if exit_order or reports:
                    t_fail = time.monotonic()
                    first = _first_failed(reports, exit_order)
                    rep = reports.get(first, {})
                    say(f"[ranks] {label + ': ' if label else ''}rank {first} failed "
                        f"({rep.get('error') or _exit_text(exit_codes.get(first))}); "
                        f"stopping the other ranks (abort flag now, SIGTERM in {grace:.0f} s if still running)")
                    if abort is not None:
                        try:
                            abort()
                        except Exception:
                            pass
            elif alive and time.monotonic() - t_fail >= grace:
                _stop_all()
    finally:
        if alive:
            if t_fail is None:
                t_fail = time.monotonic()
                if abort is not None:
                    try:
                        abort()
                    except Exception:
                        pass
            _stop_all()
    if t_fail is None:
        return
    reports = read_rank_reports(report_dir)
    first = _first_failed(reports, exit_order)
    stop_s = (t_stopped[0] - t_fail) if (stopped and t_stopped) else None
    err = RankFailure(label, first, reports, exit_codes, stopped, stop_s)
    say(f"[ranks] {err}")
    raise err
