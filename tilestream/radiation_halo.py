"""A split run's radiation halo, handed over by the ranks that own it.

BREAKAGE PREVENTED (time, not words).  Every rank of a split run computed
radiation over its whole compute window, so each halo column was computed by
its own rank and again by every rank whose halo holds it: on two 100-column
slabs with a 26-column halo, a quarter of each rank's radiation call was a
second copy of its neighbour's work.  Radiation is per column, so a rank now
computes only the columns it owns (woof.core.radiation_columns,
RRTMGLegacyRadiation.computing_columns) and the ranks meet once per call to
copy the halo columns of every result array from their owners, over the same
seam bands, transports and two-phase corner order as the step's own exchange
(tilestream.multigpu.seam_plan).  The halo then holds the words its owner
computed, which are the words the whole-window call computed there: the
halo's inputs are its owner's interior words, refreshed by the step exchange.

The meeting is a host barrier between the rank threads, so it exists only on
the threads step mode; the copies are queued by the last rank to arrive and
gated by events, so no rank waits for the device.
"""
from __future__ import annotations

from dataclasses import fields as dataclass_fields
import threading

import numpy as np

from tilestream import multigpu

#: How long a rank waits at the exchange for the others to arrive.
#: BREAKAGE PREVENTED: a rank that never reaches this radiation call (a
#: radiation decision that differs between ranks) would otherwise hold every
#: other rank's thread, and the run, forever.  The ranks of one step reach the
#: same call seconds apart at most; the wait turns a hang into a refusal.
WAIT_SECONDS = 900.0


class RadiationHaloError(RuntimeError):
    """The ranks could not exchange their radiation halo."""


class RadiationHaloAborted(RadiationHaloError):
    """Another rank failed (or never arrived) before this rank's exchange;
    that rank's own error is the one to report."""


def columnwise(radiation) -> bool:
    """Whether ``radiation`` computes a column subset of its grid (the native
    legacy RRTMG adapter; an ensemble member's rewritten subclass is not
    this type and keeps its whole-grid call)."""
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    return type(radiation) is RRTMGLegacyRadiation


def for_run(run):
    """The exchange for ``run`` (a RankedRun), or ``None`` where it does not
    apply: one rank, no seam, a sequential step, or a radiation adapter that
    cannot compute a column subset (it then keeps its whole-window call)."""
    # The domain's rank count and seams: on several hosts ([devices] hosts)
    # a host may hold one rank, and its halo still comes from the others.
    if (run.step_mode != "threads" or getattr(run, "global_count", run.ngpu) < 2
            or not getattr(run, "global_seams", run.seams)):
        return None
    physics = getattr(run.tiles[0], "physics", None)
    radiation = getattr(physics, "radiation_callable", None)
    if radiation is None or not columnwise(radiation):
        return None
    return RadiationHaloExchange(run)


def result_arrays(result, shape):
    """Every array of a RadiationResult with the rank's horizontal shape, by
    name (dict members as ``field/key``), each storage once."""
    import cupy as cp

    arrays, seen = {}, set()

    def take(name, value):
        if (not isinstance(value, cp.ndarray) or value.ndim < 2
                or tuple(value.shape[-2:]) != tuple(shape)):
            return
        if not value.flags.c_contiguous:
            raise RadiationHaloError(
                f"radiation result {name} is not C-contiguous; its halo "
                "columns cannot be copied by the seam bands")
        pointer = int(value.data.ptr)
        if pointer in seen:
            return
        seen.add(pointer)
        arrays[name] = value

    for item in dataclass_fields(result):
        value = getattr(result, item.name)
        if isinstance(value, dict):
            for key in sorted(value):
                take(f"{item.name}/{key}", value[key])
        else:
            take(item.name, value)
    return arrays


class RankRadiationHalo:
    """One rank's side: its owned columns and its call."""

    def __init__(self, exchange, rank):
        spec = exchange.run.specs[rank]
        self.exchange = exchange
        self.rank = int(rank)
        self.shape = (int(spec.cny), int(spec.cnx))
        rows = np.arange(spec.halo_south, spec.halo_south + spec.interior_ny,
                         dtype=np.int64)
        cols = np.arange(spec.halo_left, spec.halo_left + spec.interior_nx,
                         dtype=np.int64)
        self.columns = (rows[:, None] * int(spec.cnx) + cols[None, :]).reshape(-1)

    def owns(self, radiation) -> bool:
        """Whether ``radiation`` is this rank's own driver adapter.  Another
        domain's adapter stepped inside the same rank job, even one with the
        same window shape, never takes this rank's halo."""
        physics = getattr(self.exchange.run.tiles[self.rank], "physics", None)
        return radiation is getattr(physics, "radiation_callable", None)

    def applies(self, radiation) -> bool:
        """This rank's own verdict: the adapter can compute its owned columns."""
        import cupy as cp
        return (columnwise(radiation)
                and getattr(radiation, "_sw_diagnostic_sink", None) is None
                and tuple(np.shape(radiation.latitude_deg)) == self.shape
                and not cp.cuda.get_current_stream().is_capturing())

    def call(self, radiation, **kwargs):
        """The rank's radiation call: owned columns and the halo exchange when
        every rank's adapter applies, the whole window on every rank if any
        does not (:meth:`RadiationHaloExchange.agree`)."""
        if not self.exchange.agree(self.rank, self.applies(radiation)):
            return radiation(**kwargs)
        with radiation.computing_columns(self.columns):
            result = radiation(**kwargs)
        self.exchange.exchange(self.rank, result)
        return result


class RadiationHaloExchange:
    """The ranks' meeting: one barrier per radiation call, whose last arrival
    queues every seam's pack, transfer and unpack and makes each rank's
    compute stream wait for its own bands."""

    def __init__(self, run):
        import cupy as cp

        self.run = run
        self.ngpu = int(run.ngpu)
        self._barrier = threading.Barrier(self.ngpu, action=self._issue)
        # BREAKAGE PREVENTED: each rank decides alone whether its adapter can
        # compute its owned columns; a rank that said no made the whole-window
        # call and never reached the exchange, and the others waited there
        # WAIT_SECONDS and then stopped the run.  The ranks now agree first,
        # one verdict per call for all of them.
        self._agreement = threading.Barrier(self.ngpu, action=self._decide)
        self._verdicts = [None] * self.ngpu
        self._decision = {}
        self._calls_seen = [0] * self.ngpu
        self._slots = [None] * self.ngpu
        self._signature = None
        self.channels = []
        self._phases = []
        self._events = None
        self._previous = ()
        self.copy_streams, self.unpack_streams, self._ready = [], [], []
        for dev in run.devices:
            with cp.cuda.Device(dev):
                self.copy_streams.append(cp.cuda.Stream(non_blocking=True))
                self.unpack_streams.append(cp.cuda.Stream(non_blocking=True))
                self._ready.append(cp.cuda.Event(disable_timing=True))
        self.ranks = [RankRadiationHalo(self, rank) for rank in range(self.ngpu)]
        self.calls = 0
        self.halo_bytes = 0

    def reset(self) -> None:
        """Make a barrier broken by a failed step usable for the next one."""
        if self._barrier.broken:
            self._barrier.reset()
        if self._agreement.broken:
            self._agreement.reset()
        self._slots = [None] * self.ngpu
        self._verdicts = [None] * self.ngpu
        self._decision = {}
        self._calls_seen = [0] * self.ngpu

    def abort(self) -> None:
        """A rank failed: release every rank waiting at the exchange."""
        self._agreement.abort()
        self._barrier.abort()

    def _decide(self) -> None:
        """Runs once per call, in the last rank thread to agree."""
        call = self._calls_seen[0]
        verdict = all(self._verdicts)
        if getattr(self.run, "hosts", None):
            # Every rank of the domain agrees, on every host.
            from woof.core import multihost
            verdict = all(multihost.session().agree("sweep", "radiation-verdict", bool(verdict)))
        self._decision = {call: verdict}

    def agree(self, rank, verdict) -> bool:
        """Every rank's verdict for this radiation call, met at one barrier:
        True only when every rank's adapter computes its owned columns."""
        self._verdicts[rank] = bool(verdict)
        try:
            self._agreement.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise RadiationHaloAborted(
                f"rank {rank}'s radiation call was abandoned before the ranks "
                "agreed on it: another rank failed or did not reach the same "
                f"radiation call within {WAIT_SECONDS:.0f} s") from exc
        call = self._calls_seen[rank]
        decided = self._decision[call]
        self._calls_seen[rank] = call + 1
        return decided

    def exchange(self, rank, result) -> None:
        self._slots[rank] = result_arrays(result, self.ranks[rank].shape)
        self._ready[rank].record(self.run.compute_streams[rank])
        try:
            self._barrier.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise RadiationHaloAborted(
                f"rank {rank}'s radiation halo exchange was abandoned: another "
                "rank failed or did not reach the same radiation call within "
                f"{WAIT_SECONDS:.0f} s") from exc

    def _build(self, names, slots) -> None:
        import cupy as cp

        run = self.run
        channels = []
        for seam in run.seams:
            src, dst = seam.src_gpu, seam.dst_gpu
            bands, size = multigpu._bands(seam, slots[src], slots[dst], run.nz,
                                          run.specs[src], run.specs[dst], names)
            channels.append(multigpu._SeamChannel(
                seam, run.devices[src], run.devices[dst], bands, size,
                run._paths[(run.devices[src], run.devices[dst])]))
        hosts = getattr(run, "hosts", None)
        phase_ids = (run.phase_ids if hosts
                     else sorted({ch.seam.phase for ch in channels}))
        phases = [[(k, ch) for k, ch in enumerate(channels) if ch.seam.phase == phase]
                  for phase in phase_ids]
        self.remote = None
        if hosts:
            from tilestream.crosshost import CrossHostSeams
            self.remote = CrossHostSeams(run, "radiation")
            self.remote.build(slots, names, "sweep")

        def per_device():
            row = []
            for dev in run.devices:
                with cp.cuda.Device(dev):
                    row.append(cp.cuda.Event(disable_timing=True))
            return row

        arrived = []
        for ch in channels:
            with cp.cuda.Device(ch.src_dev):
                arrived.append(cp.cuda.Event(disable_timing=True))
        self._events = dict(arrived=arrived, packed=per_device(), unpacked=per_device(),
                            rounds=[per_device() for _ in range(max(0, len(phases) - 1))])
        # Built inside the last rank's step, with the others at the barrier.
        multigpu.settle_new_buffers(run.devices)
        self.channels, self._phases = channels, phases
        self.halo_bytes = sum(ch.nbytes for ch in channels) + (
            0 if self.remote is None else
            sum(h.nbytes for h in self.remote.halves if h.role == "send"))
        print(f"[devices] radiation: each rank computes its owned columns; "
              f"{len(names)} result arrays' halo columns come from their owners "
              f"({self.halo_bytes / 1e6:.1f} MB a call over {len(channels)} seams)",
              flush=True)

    def _issue(self) -> None:
        """Runs once per call, in the last rank thread to arrive."""
        import cupy as cp

        run = self.run
        slots, self._slots = self._slots, [None] * self.ngpu
        names = list(slots[0])
        for rank, arrays in enumerate(slots):
            if list(arrays) != names:
                raise RadiationHaloError(
                    f"rank {rank}'s radiation result holds {sorted(arrays)}, rank 0's "
                    f"{sorted(names)}; the halo bands need the same members")
        signature = tuple(tuple((name, value.shape, value.dtype.str)
                                for name, value in arrays.items()) for arrays in slots)
        if getattr(run, "hosts", None):
            # The far ranks' arrays are known by shape only; every host checks
            # the signature its seams were built for is the others' too.
            from woof.core import multihost
            multihost.session().check_same(
                "sweep", "radiation-names", [[n, list(v.shape[:-2]), v.dtype.str]
                                             for n, v in slots[0].items()])
        if signature != self._signature:
            self._build(names, slots)
            self._signature = signature
        events = self._events
        # A staging buffer is rewritten only after the previous call's
        # unpacks out of it have run.
        for g, dev in enumerate(run.devices):
            with cp.cuda.Device(dev):
                for event in self._previous:
                    self.copy_streams[g].wait_event(event)
        last = len(self._phases) - 1
        for p, group in enumerate(self._phases):
            for k, ch in group:
                s = ch.seam.src_gpu
                gate = self._ready[s] if p == 0 else events["rounds"][p - 1][s]
                with cp.cuda.Device(ch.src_dev):
                    stream = self.copy_streams[s]
                    stream.wait_event(gate)
                    ch.pack_batched(slots[s], stream)
                    ch.transfer(stream.ptr)
                    events["arrived"][k].record(stream)
            for k, ch in group:
                d = ch.seam.dst_gpu
                gate = self._ready[d] if p == 0 else events["rounds"][p - 1][d]
                with cp.cuda.Device(ch.dst_dev):
                    stream = self.unpack_streams[d]
                    stream.wait_event(events["arrived"][k])
                    stream.wait_event(gate)
                    ch.transfer_finish(stream.ptr)
                    ch.unpack_batched(slots[d], stream)
            if self.remote is not None:
                self.remote.issue(
                    p, gate=lambda g, p=p: (self._ready[g] if p == 0
                                            else events["rounds"][p - 1][g]),
                    arrays=slots, copy_streams=self.copy_streams,
                    unpack_streams=self.unpack_streams)
            if p < last:
                # The next phase packs rows whose x halo this phase filled
                # (seam_plan's corner order).
                for g, dev in enumerate(run.devices):
                    with cp.cuda.Device(dev):
                        events["rounds"][p][g].record(self.unpack_streams[g])
        for g, dev in enumerate(run.devices):
            with cp.cuda.Device(dev):
                events["packed"][g].record(self.copy_streams[g])
                events["unpacked"][g].record(self.unpack_streams[g])
                run.compute_streams[g].wait_event(events["packed"][g])
                run.compute_streams[g].wait_event(events["unpacked"][g])
        self._previous = tuple(events["unpacked"])
        self.calls += 1
