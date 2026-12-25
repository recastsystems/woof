"""Execute independent per-card queues of memory-admitted member batches.

Run control lives here too. A stop (Ctrl-C, or a SystemExit raised by a stop
signal) reaches the thread that waits for the wave, never the member threads,
so the wave owns one ``MemberRunControl`` and every member observes it at its
next step boundary through its progress callback.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
import sys
import threading
import traceback

#: How long the waiting thread sleeps between looks at its members. A bounded
#: wait is what lets the interpreter deliver an interrupt on every platform:
#: an untimed lock wait is not interruptible on Windows.
WAIT_POLL_SECONDS = 0.2


class MemberStopRequested(KeyboardInterrupt):
    """A running member ends at its step boundary because the run was stopped.

    It is a ``KeyboardInterrupt`` on purpose. Every forecast runner already
    treats that class as the stop the user asked for, and no ``except
    Exception`` handler between a step and the wave can swallow it.
    """


class MemberRunControl:
    """One stop request shared by every member of an ensemble run."""

    def __init__(self):
        self._stop = threading.Event()
        self._reason = None

    @property
    def stop_requested(self):
        return self._stop.is_set()

    @property
    def reason(self):
        return self._reason

    def request_stop(self, reason):
        if not self._stop.is_set():
            self._reason = str(reason)
            self._stop.set()

    def check(self):
        """Called by a member between steps; raises once a stop was asked."""
        if self._stop.is_set():
            raise MemberStopRequested(self._reason or "the ensemble run was stopped")


_CONTROL = ContextVar("gpuwm_ensemble_run_control", default=None)


def current_run_control():
    return _CONTROL.get()


@contextmanager
def member_run_scope(control):
    """Bind one control for every wave, nested or not, of one ensemble run."""
    token = _CONTROL.set(control)
    try:
        yield control
    finally:
        _CONTROL.reset(token)


def member_label(member_ids):
    ids = tuple(member_ids)
    return (f"member {ids[0]}" if len(ids) == 1 else
            "members " + ", ".join(str(member) for member in ids))


def name_failing_members(error, member_ids, *, device_id=None, wave=None, execution_mode=None):
    """Say which member an error belongs to without changing its type.

    Callers above the wave tell refusals apart by exception class (a memory
    refusal exits 2 with one sentence, a late source exits 75), so the error
    object is kept and the member is written into it: structured attributes,
    a traceback note, and the message itself when the message is the plain
    first argument. The first attribution wins, so a health gate that already
    named one member of a pack is not overwritten with the whole pack.
    """
    if getattr(error, "ensemble_member_ids", None) is not None:
        if getattr(error, "ensemble_device_id", None) is None:
            error.ensemble_device_id = device_id
        if getattr(error, "ensemble_wave", None) is None:
            error.ensemble_wave = wave
        return error
    ids = tuple(int(member) for member in member_ids)
    error.ensemble_member_ids = ids
    error.ensemble_device_id = device_id
    error.ensemble_wave = wave
    error.ensemble_execution_mode = execution_mode
    label = member_label(ids)
    where = "" if device_id is None else f" on card {device_id}"
    try:
        error.add_note(f"ensemble {label}{where}")
    except (AttributeError, TypeError):
        pass
    args = getattr(error, "args", ())
    if (len(args) == 1 and isinstance(args[0], str) and str(error) == args[0]
            and not args[0].startswith(("member ", "members "))):
        error.args = (f"{label}: {args[0]}",)
    return error


def failed_member_rows(error):
    """Every failing batch of the wave an error came from, as receipt rows."""
    rows = []
    for failure in getattr(error, "ensemble_wave_errors", None) or (error,):
        ids = getattr(failure, "ensemble_member_ids", None)
        if ids is None:
            continue
        rows.append({"member_ids": list(ids),
                     "device_id": getattr(failure, "ensemble_device_id", None),
                     "wave": getattr(failure, "ensemble_wave", None),
                     "execution_mode": getattr(failure, "ensemble_execution_mode", None),
                     "error_type": type(failure).__name__, "error": str(failure)})
    return rows


def may_lose(members):
    """How many of a set's members may fail while it still goes on: at least half of them, and two, must finish."""
    return max(0, int(members) - max(2, (int(members) + 1) // 2))


class LostMembers:
    """The members whose forecasts failed in an ensemble that goes on without them.

    THE BREAKAGE THIS PREVENTS (23 Dec 2026): one failed member of ten cost the other nine every combined map from its
    last hour on, the members not yet started, and the run. An ensemble goes on while at least half of the members asked
    for, and at least two, can still finish: when most fail the cause is common, and the run ends with it."""

    def __init__(self, members, *, whole_run=None, release=None):
        self.allowed = may_lose(members)
        self.whole_run = whole_run or (lambda error: False)
        self.release = release or (lambda: None)
        self.errors, self.count = [], 0
        self._lock = threading.Lock()

    def take(self, errors, count):
        """Whether the run goes on after these errors ended ``count`` members."""
        with self._lock:
            if self.count + count > self.allowed or any(
                    not isinstance(error, Exception) or self.whole_run(error) for error in errors):
                return False
            self.errors.extend(errors)
            self.count += count
        for error in errors:
            _say(f"{error} ({type(error).__name__}); the run goes on with the other members")
            # The error is kept for the run's record; the frames it holds are the failed member's model on the card.
            held = set()
            while error is not None and id(error) not in held:
                held.add(id(error))
                traceback.clear_frames(error.__traceback__)
                error = error.__cause__ or error.__context__
        self.release()
        return True


def _say(text):
    print(f"ensemble: {text}", file=sys.stderr, flush=True)


def _join_stopped(pending):
    """Wait for running members to reach the step boundary where they stop."""
    while pending:
        _, pending = wait(pending, timeout=WAIT_POLL_SECONDS, return_when=FIRST_COMPLETED)


def execute_concurrent_members(batch, execute_member, *, member_scope, control=None, lost=None):
    """Run admitted ordinary models in independent member stream scopes.

    Every model retains its own original clock and nesting operations. The
    caller supplies the priced wave and owns all output. Results and errors
    keep roster order even when workers finish in another order. ``lost``
    (LostMembers): a wave that some members finished returns those members.
    """
    from dataclasses import replace
    control = control or current_run_control() or MemberRunControl()
    jobs = []
    pool = ThreadPoolExecutor(max_workers=batch.members, thread_name_prefix="ensemble-member")
    def run(member):
        control.check()
        single = replace(batch, member_indices=(member,), execution_mode="ordinary_member",
                         required_bytes=batch.required_bytes // batch.members)
        try:
            with member_scope(member_id=member, device_id=batch.device_id) as owned:
                result = execute_member(single)
            return {"member_id": member, "result": result, "cuda_scope": owned.receipt()}
        except BaseException as error:
            name_failing_members(error, (member,), device_id=batch.device_id,
                                 wave=batch.wave, execution_mode="ordinary_member")
            raise
    try:
        for member in batch.member_indices:
            context = copy_context()
            jobs.append((member, pool.submit(context.run, run, member)))
        pending = {future for _, future in jobs}
        while pending:
            finished, pending = wait(pending, timeout=WAIT_POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in finished:
                stop = future.exception()
                if isinstance(stop, (KeyboardInterrupt, SystemExit)):
                    control.request_stop(f"{type(stop).__name__} during the ensemble forecast")
                    _join_stopped(pending)
                    raise stop
        errors = [future.exception() for _, future in jobs if future.exception() is not None]
        if errors and (lost is None or len(errors) == len(jobs) or not lost.take(errors, len(errors))):
            errors[0].ensemble_wave_errors = tuple(errors)
            raise errors[0]
        return {"status": "PASS", "backend": "ordinary_concurrent_members",
                "members": [future.result() for _, future in jobs if future.exception() is None]}
    except (KeyboardInterrupt, SystemExit) as stop:
        control.request_stop(f"{type(stop).__name__} during the ensemble forecast")
        _join_stopped({future for _, future in jobs if not future.cancel() and not future.done()})
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def execute_member_packing(plan, execute_batch, *, control=None, lost=None):
    """Independent cards refill their own queues as each batch completes.

    ``execute_batch`` owns a device context and the admitted state. A member
    error propagates after the other owned jobs in that wave finish, names
    its members, and carries every other error of the wave. No failed state
    is retried and no same-card member processes exist. With ``lost``
    (LostMembers) the queues go on after a member's own failure, and the
    batches that finished are returned.

    A ``KeyboardInterrupt`` or ``SystemExit`` in the waiting thread, or one
    raised by a member itself, stops the run: members not yet started are
    cancelled, running members are asked to stop at their next step
    boundary, the wave joins them, and the original stop is raised again.
    """
    if control is None:
        control = current_run_control() or MemberRunControl()
    results, errors = {}, []
    jobs = []
    queues = {card.device_id: iter(tuple(batch for batch in plan.batches
              if batch.device_id == card.device_id)) for card in plan.cards}
    pool = ThreadPoolExecutor(max_workers=len(plan.cards), thread_name_prefix="ensemble-card")
    pending = {}

    def submit_next(device):
        control.check()
        batch = next(queues[device], None)
        if batch is not None:
            future = pool.submit(copy_context().run, execute_batch, batch)
            pending[future] = batch
            jobs.append((batch, future))

    try:
        for card in plan.cards:
            submit_next(card.device_id)
        while pending:
            done, _ = wait(pending, timeout=WAIT_POLL_SECONDS, return_when=FIRST_COMPLETED)
            finished_cards = []
            # Inspect all completions before refilling: a failure that ends
            # the run must not dispatch another member from any card's queue.
            for future in done:
                batch = pending.pop(future)
                error = future.exception()
                if isinstance(error, (KeyboardInterrupt, SystemExit)) and not isinstance(error, MemberStopRequested):
                    raise error
                if error is not None:
                    name_failing_members(error, batch.member_indices,
                        device_id=batch.device_id, wave=batch.wave,
                        execution_mode=batch.execution_mode)
                    if lost is not None and lost.take(getattr(error, "ensemble_wave_errors", (error,)), batch.members):
                        finished_cards.append(batch.device_id)
                    else:
                        errors.append(error)
                else:
                    results[(batch.wave, batch.device_id)] = (batch, future.result())
                    finished_cards.append(batch.device_id)
            if not errors:
                for device in finished_cards:
                    submit_next(device)
        if errors:
            # Member order, not completion order: the cards finish in any
            # order, and the raised error names the lowest failing member
            # of the wave with the receipt rows following it.
            # Members side by side on one card fail as one batch, whose error carries the others.
            errors = [each for error in errors for each in getattr(error, "ensemble_wave_errors", None) or (error,)]
            errors.sort(key=lambda error: tuple(getattr(error, "ensemble_member_ids", ())))
            first = errors[0]
            for other in errors[1:]:
                _say(f"{other} ({type(other).__name__})")
            errors.extend(() if lost is None else lost.errors)
            first.ensemble_wave_errors = tuple(errors)
            for other in errors[1:]:
                first.add_note(f"also failed in this wave: {type(other).__name__}: {other}")
            raise first
    except (KeyboardInterrupt, SystemExit) as stop:
        if isinstance(stop, MemberStopRequested):
            raise
        control.request_stop(f"{type(stop).__name__} during the ensemble forecast")
        running = set()
        for _, future in jobs:
            if not future.cancel() and not future.done():
                running.add(future)
        if running:
            _say(f"stopping: {len(running)} running member "
                 f"{'batch ends' if len(running) == 1 else 'batches end'} at the next "
                 "model step, and members not yet started are cancelled")
        _join_stopped(running)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return tuple(results[(batch.wave, batch.device_id)] for batch in plan.batches
                 if (batch.wave, batch.device_id) in results)


__all__ = ["WAIT_POLL_SECONDS", "may_lose", "LostMembers", "MemberStopRequested", "MemberRunControl",
           "current_run_control", "member_run_scope", "member_label",
           "name_failing_members", "failed_member_rows", "execute_member_packing", "execute_concurrent_members"]
