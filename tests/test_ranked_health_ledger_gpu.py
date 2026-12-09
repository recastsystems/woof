"""A ranked step's scheme health reads defer into the step's ledger.

The forecast executor wraps every domain step in
``health_ledger.deferring(step_ledger)`` (woof/core/model.py, ``on_step``)
so the scheme status words are recorded on the device and read once, at the
step's drain.  On the [devices] road that step is ``RankedRun.sweep``, which
hands each rank's step to a worker thread the run started in its constructor
(tilestream/ranks.py).  The active ledger is a ContextVar set on the
executor's thread, and a plain ``threading.Thread`` does not see it.

THE BREAKAGE this pins: every scheme site inside a rank step then finds no
ledger and takes its historical immediate read -- a blocking device-to-host
copy that drains the rank's compute stream -- on every rank, every step,
while the executor's drain finds nothing recorded.  Two ranks share one card
here, which is all the fact needs: the threads are the same on any cards.
"""
import threading

import pytest

pytestmark = pytest.mark.gpu


def test_rank_worker_scheme_reads_defer_into_the_step_ledger(monkeypatch):
    from woof.core import health_ledger, streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked

    # The MYNN rung: Thompson, MYNN, RUC and legacy RRTMG, the HRRR-route
    # families, with radiation due on the first step.
    cfg = config(96, 80, 12, rung="mynn")
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=(0, 0))
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, "threads")
    run = streamed.tiled_run

    calls = []
    original_read = health_ledger.read_status
    original_check = health_ledger.check_finite

    def read_status(status, *, site, describe):
        calls.append((threading.current_thread().name, site,
                      describe is not None, health_ledger.active() is not None))
        return original_read(status, site=site, describe=describe)

    def check_finite(array, *, site, message):
        calls.append((threading.current_thread().name, site, True,
                      health_ledger.active() is not None))
        return original_check(array, site=site, message=message)

    monkeypatch.setattr(health_ledger, "read_status", read_status)
    monkeypatch.setattr(health_ledger, "check_finite", check_finite)
    ledger = health_ledger.HealthLedger(label="ranked step")
    try:
        with health_ledger.deferring(ledger):
            for _ in range(2):
                streamed(None, run.cfg)
        ledger.drain()
    finally:
        run.close()

    rank_calls = [row for row in calls if row[0].startswith("rank-")]
    assert rank_calls, "no scheme health site ran on a rank thread; nothing was tested"
    immediate = sorted({(name, site) for name, site, describes, deferred in rank_calls
                        if describes and not deferred})
    assert immediate == [], (
        f"{len([r for r in rank_calls if r[2] and not r[3]])} of {len(rank_calls)} "
        f"rank-thread health reads in 2 steps were immediate (no ledger on the "
        f"rank thread): {immediate}")


# --- the fix: one ledger per rank, drained by the caller's ledger ----------

def _cards():
    """Two cards when the machine has them (the shape the defect was seen
    on); otherwise both ranks on card 0, which runs the same threads."""
    import cupy as cp

    return (0, 1) if cp.cuda.runtime.getDeviceCount() >= 2 else (0, 0)


def _two_ranks(mode="threads", rung="mynn"):
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream.ranks_gate import config, fixture, make_ranked

    cfg = config(96, 80, 12, rung=rung)
    state, bundle = fixture(cfg)
    del state
    options = DeviceOptions(count=2, ids=_cards())
    streamed = make_ranked(bundle, cfg, streaming.ranked_decision(cfg, options),
                           options, None, mode)
    return streamed, streamed.tiled_run


def _sicken(monkeypatch, sick):
    """Force the microphysics status word of every rank ``sick(name, ledger)``
    picks to a flagged value just before its site reads it."""
    from woof.core import health_ledger

    original = health_ledger.read_status
    seen = []

    def read_status(status, *, site, describe):
        name = threading.current_thread().name
        active = health_ledger.active()
        if site == "microphysics" and sick(name, active):
            status[0] = 1
        seen.append((name, site, active))
        return original(status, site=site, describe=describe)

    monkeypatch.setattr(health_ledger, "read_status", read_status)
    return seen


def test_sick_rank_refuses_at_the_step_drain_as_a_deferred_health_error(monkeypatch):
    """A rank's refusal is raised where one card raises it: by the caller's
    step-ledger drain, typed so the nested health recovery answers it.  Both
    ranks flagged in one step raise once and leave nothing for the next drain
    (a recovery that retried would otherwise trip on the other rank's stale
    flag)."""
    from woof.core import health_ledger
    from woof.core.health_ledger import DeferredHealthError
    from woof.stability_recovery import HEALTH_FAILURES

    streamed, run = _two_ranks()
    seen = _sicken(monkeypatch, lambda name, _active: name.startswith("rank-"))
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    try:
        with health_ledger.deferring(ledger):
            streamed(None, run.cfg)  # the step itself does not raise
        assert len(ledger._children) == 2
        assert [child._device for child in ledger._children] == list(_cards())
        with pytest.raises(DeferredHealthError, match="RAINNC") as caught:
            ledger.drain()
        assert isinstance(caught.value, HEALTH_FAILURES)
        assert caught.value.site == "microphysics"
        ledger.drain()  # cleared on every rank before the raise
    finally:
        run.close()
    rank_reads = [row for row in seen
                  if row[0].startswith("rank-") and row[1] == "microphysics"]
    assert len(rank_reads) == 2
    assert all(active is not None and active is not ledger
               for _name, _site, active in rank_reads)
    assert ledger._children == []  # close() detached the rank ledgers


def test_rank_ledgers_live_on_their_rank_and_drain_on_its_compute_stream(monkeypatch):
    """Each rank ledger is pinned to its own rank's compute stream, and the
    caller's drain reads each rank's slots ON that stream.

    BREAKAGE PREVENTED: the ranks record on non-blocking compute streams and
    the caller drains from the executor's thread, whose current stream is the
    legacy default stream, which does not wait for a non-blocking one.  An
    unpinned rank ledger (``stream=None``) is read there and can copy its
    slots before the rank's last record, missing the flag.  Two ranks on one
    card have two distinct compute streams, so the pin is checked here on
    one card.

    What one card cannot show: that each ledger's slots are built on its own
    rank's card (inside ``Device(dev)``) -- with ids (0, 0) both ranks are
    card 0, so dropping that context passes -- and the drain across cards
    from the executor's thread.  Both need two physical cards; with two
    visible, the device assertions below check them."""
    import cupy
    from woof.core import health_ledger

    streamed, run = _two_ranks()
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    reads = []
    plain = cupy.asnumpy

    def asnumpy(array, *args, **kwargs):
        reads.append((id(array), cupy.cuda.get_current_stream().ptr,
                      cupy.cuda.runtime.getDevice()))
        return plain(array, *args, **kwargs)

    try:
        with health_ledger.deferring(ledger):
            streamed(None, run.cfg)
        children = list(ledger._children)
        streams = run.compute_streams
        assert len(children) == 2 and len(streams) == 2
        assert streams[0] is not streams[1] and streams[0].ptr != streams[1].ptr
        assert all(stream.ptr != 0 for stream in streams), \
            "a rank compute stream is the legacy default stream"
        for rank, child in enumerate(children):
            assert child._device == run.devices[rank]
            assert child.slots.device.id == run.devices[rank]
            assert child.records > 0, f"rank {rank} recorded nothing"
        monkeypatch.setattr(cupy, "asnumpy", asnumpy)
        ledger.drain()  # from this thread, whose current stream is the default
        monkeypatch.setattr(cupy, "asnumpy", plain)
    finally:
        run.close()
    by_slots = {key: (stream, device) for key, stream, device in reads}
    for rank, child in enumerate(children):
        assert id(child.slots) in by_slots, f"rank {rank}'s slots were not read"
        assert by_slots[id(child.slots)] == (streams[rank].ptr,
                                             run.devices[rank]), (
            f"rank {rank}'s slots were read on stream/card "
            f"{by_slots[id(child.slots)]}, not its compute stream "
            f"{streams[rank].ptr} on card {run.devices[rank]}")
        assert child._poll_stream is streams[rank], (
            f"rank {rank}'s ledger is not pinned to its compute stream")


def test_no_caller_ledger_keeps_the_immediate_rank_refusal(monkeypatch):
    """Health debug mode (no executor ledger): the rank reads at once and the
    step refuses inside the sweep, exactly as before the fix."""
    from woof.core import health_ledger
    from tilestream.ranks import RankedRunError

    streamed, run = _two_ranks()
    seen = _sicken(monkeypatch, lambda name, _active: name.startswith("rank-1"))
    try:
        with pytest.raises(RankedRunError,
                           match=f"rank 1 card {_cards()[1]} failed") as caught:
            streamed(None, run.cfg)
        assert isinstance(caught.value.__cause__, FloatingPointError)
        assert run._health == {}
    finally:
        run.close()
    assert all(active is None for name, _site, active in seen
               if name.startswith("rank-"))
    assert health_ledger.active() is None


def test_sequential_ranks_record_into_their_own_card_ledgers(monkeypatch):
    """step_mode="sequential" steps the ranks on the caller's thread; each
    still records into its own rank ledger, never the caller's one card."""
    from woof.core import health_ledger
    from woof.core.health_ledger import DeferredHealthError

    streamed, run = _two_ranks("sequential")
    seen = _sicken(monkeypatch, lambda _name, active: active is not None
                   and active._label.startswith("rank 1 "))
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    try:
        with health_ledger.deferring(ledger):
            streamed(None, run.cfg)
        assert ledger.records == 0
        children = list(ledger._children)
        assert len(children) == 2 and all(c.records > 0 for c in children)
        with pytest.raises(DeferredHealthError):
            ledger.drain()
    finally:
        run.close()
    labels = {active._label for _n, site, active in seen if site == "microphysics"}
    first, second = _cards()
    assert labels == {f"rank 0 card {first}", f"rank 1 card {second}"}


def test_concurrent_members_keep_their_own_rank_ledgers(monkeypatch):
    """Two members on copy_context threads, as woof.ensemble.execution runs
    them, each with its own ranked run and step ledger: only the sick
    member's drain refuses, and no rank ledger is attached to the wrong
    member (the breakage the ContextVar above _ACTIVE prevents)."""
    import contextvars
    from woof.core import health_ledger
    from woof.core.health_ledger import DeferredHealthError

    members = {"a": _two_ranks(), "b": _two_ranks()}
    sick_runs = {id(members["b"][1])}
    gate = threading.Barrier(2)
    outcome = {}

    def owner(active):
        for _key, (_streamed, run) in members.items():
            if any(active is c for _p, ledgers in run._health.values()
                   for c in ledgers):
                return run
        return None

    _sicken(monkeypatch, lambda name, active: name.startswith("rank-")
            and active is not None and id(owner(active)) in sick_runs)

    def member(key):
        streamed, run = members[key]
        ledger = health_ledger.HealthLedger(label=f"member {key}")
        gate.wait()
        try:
            for _ in range(2):
                with health_ledger.deferring(ledger):
                    streamed(None, run.cfg)
                ledger.drain()
            outcome[key] = ("clean", ledger)
        except DeferredHealthError as exc:
            outcome[key] = ("refused", ledger, exc)

    threads = [threading.Thread(target=contextvars.copy_context().run,
                                args=(member, key)) for key in members]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for _streamed, run in members.values():
            run.close()
    assert outcome["a"][0] == "clean" and outcome["b"][0] == "refused"
    assert health_ledger.active() is None


def test_one_card_ledger_drains_as_before(monkeypatch):
    """The one-card default never attaches a ledger, so drain() is the
    historical body, called once, on the historical stream choice."""
    import cupy as cp
    from woof.core import dycore, health_ledger
    from woof.core.model import execute_experiment
    from tilestream.ranks import RankedRun
    from test_model_stability_gpu import _model

    def refuse(*_a, **_k):
        raise AssertionError("one-card run reached the rank-ledger path")

    monkeypatch.setattr(health_ledger.HealthLedger, "attach", refuse)
    monkeypatch.setattr(RankedRun, "_rank_health_ledgers", refuse)
    own = health_ledger.HealthLedger._drain_own
    drains = []

    def drain_own(self):
        drains.append((self._children == [], self._poll_stream))
        return own(self)

    monkeypatch.setattr(health_ledger.HealthLedger, "_drain_own", drain_own)
    exp, model = _model(False)
    current = []

    def step(state, cfg, **kwargs):
        current.append(cp.cuda.get_current_stream())
        dycore.step(state, cfg, **kwargs)
        assert health_ledger.read_status(
            cp.zeros(1, dtype=cp.uint32), site="test-scheme",
            describe=lambda flags: None) == 0

    execute_experiment(model, steppers={1: step}, experiment=exp,
                       pool_trim_per_period=False)
    assert drains and all(no_children for no_children, _s in drains)
    # The one-card ledger is never pinned to a stream of its own: it reads on
    # the stream current in the executor's thread.  Since steady steps poll
    # asynchronously (b99f38ce7b), the first poll takes that stream before the
    # first drain, so the first drain sees either no stream yet or exactly the
    # executor's current stream, never a rank's non-blocking compute stream.
    first = drains[0][1]
    assert first is None or first.ptr == current[0].ptr, (first, current[0])


def test_close_raises_an_undrained_rank_flag_after_releasing_the_ranks(monkeypatch):
    """A step that failed before the caller drained leaves a rank flag; the
    run's close() still releases its ranks, then raises that flag instead of
    losing it, and the caller's ledger no longer holds the rank ledgers."""
    from woof.core import health_ledger
    from woof.core.health_ledger import DeferredHealthError

    streamed, run = _two_ranks()
    _sicken(monkeypatch, lambda name, _active: name.startswith("rank-0"))
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    with health_ledger.deferring(ledger):
        streamed(None, run.cfg)
    with pytest.raises(DeferredHealthError, match="RAINNC"):
        run.close()
    assert run.closed
    assert ledger._children == []
    ledger.drain()  # nothing left behind


class _StepFailed(RuntimeError):
    """The failure that stopped the run in the tests below."""


@pytest.mark.parametrize("where", ["finally", "except", "exit_stack"])
def test_close_during_another_exception_keeps_that_exception(where, monkeypatch,
                                                             capsys):
    """close() with an undrained rank flag while another exception is
    propagating -- a caller's finally or except, or the devices runtime's
    ExitStack callback -- must not replace that exception with the flag
    (it would survive only as __context__).  The flag is printed and noted
    on the propagating exception, and the run is still closed and detached.
    With nothing propagating, close() raises the flag (the test above)."""
    import contextlib
    from woof.core import health_ledger

    streamed, run = _two_ranks()
    _sicken(monkeypatch, lambda name, _active: name.startswith("rank-0"))
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    with health_ledger.deferring(ledger):
        streamed(None, run.cfg)
    with pytest.raises(_StepFailed, match="the step failed") as caught:
        if where == "finally":
            try:
                raise _StepFailed("the step failed")
            finally:
                run.close()
        elif where == "except":
            try:
                raise _StepFailed("the step failed")
            except _StepFailed:
                run.close()
                raise
        else:
            with contextlib.ExitStack() as cleanup:
                cleanup.callback(run.close)
                raise _StepFailed("the step failed")
    notes = getattr(caught.value, "__notes__", [])
    assert len(notes) == 1 and "RAINNC" in notes[0], notes
    assert "undrained rank health flag" in capsys.readouterr().err
    assert run.closed
    assert ledger._children == []
    ledger.drain()  # nothing left behind


def test_a_new_caller_ledger_releases_the_previous_legs_rank_ledgers(monkeypatch):
    """A retried leg steps the same run under a new caller ledger.  The
    previous leg's rank ledgers are detached from its ledger and their
    describing closures dropped -- a refused drain keeps them, and they may
    own whole input generations -- instead of being held until close().
    The retried leg starts clean and the run holds its entry only."""
    import gc
    import weakref
    from woof.core import health_ledger
    from woof.core.health_ledger import DeferredHealthError

    streamed, run = _two_ranks()
    sick = {"on": True}
    seen = _sicken(monkeypatch, lambda name, _active: sick["on"]
                   and name.startswith("rank-1"))
    failed = health_ledger.HealthLedger(label="failed leg")
    retried = health_ledger.HealthLedger(label="retried leg")
    try:
        with health_ledger.deferring(failed):
            streamed(None, run.cfg)
        old = list(failed._children)
        assert len(old) == 2
        with pytest.raises(DeferredHealthError, match="RAINNC"):
            failed.drain()
        assert old[1]._describe, "a refused drain keeps its descriptions"
        sick["on"] = False
        with health_ledger.deferring(retried):
            streamed(None, run.cfg)
        retried.drain()  # nothing of the failed leg reaches the retried one
        assert failed._children == []
        assert all(not ledger._describe and ledger._pending is None
                   for ledger in old)
        assert list(run._health) == [id(retried)]
        new = run._health[id(retried)][1]
        assert retried._children == new
        assert not any(n is o for n in new for o in old)
        # Nothing in the run still reaches the previous rank ledgers.
        refs = [weakref.ref(ledger) for ledger in old]
        del old
        seen.clear()
        gc.collect()
        assert [ref() for ref in refs] == [None, None]
    finally:
        run.close()
    assert retried._children == []


@pytest.mark.parametrize("rung", ["mynn", "lean"])
def test_each_suite_reads_once_per_rank_at_the_drain(rung, monkeypatch):
    """Both rank-gate suites -- "mynn" (Thompson, MYNN, RUC, legacy RRTMG,
    the HRRR-route families) and "lean" (Thompson, YSU, Noah, RRTMG) --
    record every rank-thread health read; the caller's drain then reads each
    rank's slots once.  Prints the per-rank counts for the record."""
    import cupy as cp
    from collections import Counter
    from woof.core import health_ledger

    streamed, run = _two_ranks(rung=rung)
    counts = Counter()
    original_read = health_ledger.read_status
    original_check = health_ledger.check_finite

    def read_status(status, *, site, describe):
        name = threading.current_thread().name
        deferred = health_ledger.active() is not None and describe is not None
        counts[(name, "read_status", deferred)] += 1
        return original_read(status, site=site, describe=describe)

    def check_finite(array, *, site, message):
        name = threading.current_thread().name
        counts[(name, "check_finite", health_ledger.active() is not None)] += 1
        return original_check(array, site=site, message=message)

    monkeypatch.setattr(health_ledger, "read_status", read_status)
    monkeypatch.setattr(health_ledger, "check_finite", check_finite)
    syncs = Counter()
    for owner in (cp.cuda.Stream, cp.cuda.Event):
        plain = owner.synchronize

        def counted(self, _plain=plain, _owner=owner.__name__):
            syncs[(threading.current_thread().name, _owner)] += 1
            return _plain(self)

        monkeypatch.setattr(owner, "synchronize", counted)
    ledger = health_ledger.HealthLedger(label="executor step ledger")
    steps = 2
    try:
        for _ in range(steps):
            with health_ledger.deferring(ledger):
                streamed(None, run.cfg)
            ledger.drain()
    finally:
        run.close()
    rank_rows = {k: v for k, v in counts.items() if k[0].startswith("rank-")}
    print(f"\n[{rung}] {steps} steps, rank-thread health reads "
          f"(thread, kind, deferred): {sorted(rank_rows.items())}")
    print(f"[{rung}] synchronize calls by thread: {sorted(syncs.items())}")
    assert rank_rows
    assert not [k for k in rank_rows if not k[2]], rank_rows
