"""Per-RK-stage seam exchange for a split (ranked) run.

THE HALO A SPLIT RUN PAYS.  A rank's window carries a halo of cells it does
not own, recomputed every step so the owned cells see the same neighbours they
would on one card.  When the ranks exchange only after the whole step, the
halo must cover the whole step's dependency cone:
:func:`tilestream.harness.halo_radius`, ``(3 + 1) + (3 + ns // 2) + (3 + ns)``
cells, 25 at the acoustic ceiling ``ns = 10`` of a 6 km run whose adaptive
step may reach 72 s.  Every one of those cells is computed twice, once by its
owner and once by its neighbour, on every field and in every scheme.

This module refreshes the halo between RK stages instead.  After each stage
but the last, every rank's stage-advanced fields (the dry prognostics, every
transported scalar and the few stage-carried work arrays, :func:`stage_arrays`)
are exchanged across the seams, so the next stage starts from a halo that is
exact again and the halo only has to cover ONE stage's cone:
:func:`tilestream.harness.stage_halo_radius`, ``3 + ns`` and one cell for a
limited transport, 14 at ``ns = 10``.
The whole-step exchange after the last stage is unchanged and still moves
every seam carrier, so the next step starts exactly as before.

What a stage reads, and why the list is complete:

* the stage-advanced fields of the previous stage -- exchanged here;
* the time-t copies and the held once-per-step tendencies (Smagorinsky,
  sixth-order filter, the held lateral-boundary scalar tendency), built at
  the step's start from fields the post-step exchange made exact across the
  whole window, with a reach no wider than the advection stencil the stage
  radius already pays;
* diagnostics the stage rebuilds from the above at its start (p, al, alt,
  the coupled fluxes, the acoustic perturbations) -- column-local or within
  the same stencil;
* the emdiv mass-divergence tendency the acoustic loop of stage k leaves for
  stage k+1 (WRF zeroes MUDF on the first stage only) and, in strict
  numerics, WRF's carried stage mass ``muts`` -- exchanged here as
  ``scratch/`` members.

Chemistry species and the SFIRE fire grid also advance inside the step and
are not listed; :func:`refusal` keeps the whole-step halo for them.
"""
from __future__ import annotations

import threading

#: Dry prognostics every RK stage advances (woof.core.state.DomainState).
DRY_STAGE_FIELDS = ("u", "v", "w", "php", "thp", "mup")

#: Work arrays one stage leaves for the next (woof.core.dycore.step): the
#: emdiv filter's MUDF, and strict numerics' carried stage masses.
STAGE_SCRATCH = ("acoustic_mudf", "wrf_exact_muts", "acoustic_wrf_muts")


def refusal(cfg):
    """Why ``cfg``'s split run keeps the whole-step halo, or None.

    Each reason names a field that advances inside the step but is not in
    :func:`stage_arrays`: a stage-wide halo would leave its halo cells stale
    inside the next stage's reach, and the owned cells next to a seam would
    read them.
    """
    if getattr(cfg, "chem_sets", ""):
        return ("chem_sets is on: chemistry species advance every RK stage "
                "(woof.core.chem_transport.advance_chem_stage) and are not "
                "in the stage seam list")
    if int(getattr(cfg, "ifire", 0) or 0) == 2:
        return ("ifire = 2: the fire grid and its atmosphere coupling are "
                "joined through the host store after the step, not between "
                "RK stages")
    return None


def stage_arrays(state) -> dict:
    """``{carrier key: device array}`` the next RK stage reads from this one.

    Taken from the live state at each exchange: the moist registry
    (:func:`woof.core.moist.moist_species`, the list the stage's scalar
    update itself loops over: every microphysics mass and number, QKE, the
    PBL scalars, passive tracers, the lightning scalars, prognostic ozone),
    prognostic TKE, and the stage-carried scratch slots that exist.
    """
    from woof.core.moist import moist_species

    out = {}
    names = DRY_STAGE_FIELDS
    if getattr(state, "qv", None) is not None:
        names = names + tuple(moist_species(state))
    names = names + ("tke",)
    for name in dict.fromkeys(names):
        value = getattr(state, name, None)
        if value is not None:
            out[f"state/{name}"] = value
    scratch = getattr(state, "_scratch", None) or {}
    for slot in STAGE_SCRATCH:
        value = scratch.get(slot)
        if value is not None:
            out[f"scratch/{slot}"] = value
    return out


class StageExchange:
    """The seam exchange a :class:`tilestream.ranks.RankedRun` runs between RK
    stages, from inside each rank's step.

    Every rank thread calls :meth:`exchange` at the same stage boundary
    (``woof.core.dycore.stage_boundaries``).  Each records an event behind
    its stage on its compute stream and waits at a barrier; once all have,
    rank 0 queues every seam's pack, transfer and unpack on the copy and
    unpack streams (the same channels, phases and corner order as the
    post-step exchange, :class:`tilestream.multigpu._ExchangeSchedule`), and
    makes every compute stream wait for them; a second barrier releases the
    ranks to queue their next stage.  Nothing blocks the host on the cards.

    The barriers carry the CUDA ordering: a stream may wait only on an event
    already recorded, so no rank may queue a wait before every source rank
    has recorded its stage.  A rank that fails inside its step aborts both
    barriers (:meth:`abort`), so the others raise instead of waiting forever;
    the sweep resets them before the next step (:meth:`reset`).
    """

    def __init__(self, run):
        import cupy as cp

        self.run = run
        self.ngpu = len(run.devices)
        self._pre = threading.Barrier(self.ngpu)
        self._post = threading.Barrier(self.ngpu)
        self.channels = None
        self.phases = None
        self.names = None
        self.exchanges = 0
        self.seam_bytes = 0
        self.stepped, self.packed, self.unpacked = [], [], []
        for dev in run.devices:
            with cp.cuda.Device(dev):
                self.stepped.append(cp.cuda.Event(disable_timing=True))
                self.packed.append(cp.cuda.Event(disable_timing=True))
                self.unpacked.append(cp.cuda.Event(disable_timing=True))
        self.arrived = None
        self.round_done = None

    def abort(self) -> None:
        self._pre.abort()
        self._post.abort()

    def reset(self) -> None:
        """Re-arm after an aborted step.  Call only while no rank is stepping."""
        if self._pre.broken:
            self._pre.reset()
        if self._post.broken:
            self._post.reset()

    def _build(self, arrays) -> None:
        import cupy as cp
        from tilestream import multigpu

        run = self.run
        names = sorted(arrays[0])
        for rank, rank_arrays in enumerate(arrays[1:], start=1):
            if sorted(rank_arrays) != names:
                raise multigpu.MultiGPUError(
                    f"rank {rank} stage fields {sorted(rank_arrays)} differ from "
                    f"rank 0's {names}; a seam band needs the field on both ends")
        channels = []
        for seam in run.seams:
            src, dst = seam.src_gpu, seam.dst_gpu
            bands, size = multigpu._bands(seam, arrays[src], arrays[dst], run.nz,
                                          run.specs[src], run.specs[dst], names)
            channels.append(multigpu._SeamChannel(
                seam, run.devices[src], run.devices[dst], bands, size,
                run._paths[(run.devices[src], run.devices[dst])]))
        hosts = getattr(run, "hosts", None)
        # On several hosts the rounds are the domain's (a host may hold no
        # seam of its own in a round), and the seams to other hosts take
        # NCCL legs of the same bands (tilestream.crosshost).
        phase_ids = (run.phase_ids if hosts
                     else sorted({ch.seam.phase for ch in channels}))
        self.phases = [[(k, ch) for k, ch in enumerate(channels) if ch.seam.phase == phase]
                       for phase in phase_ids]
        self.remote = None
        if hosts:
            from tilestream.crosshost import CrossHostSeams
            self.remote = CrossHostSeams(run, "stage")
            self.remote.build(arrays, names, "sweep")
        self.arrived = []
        for ch in channels:
            with cp.cuda.Device(ch.src_dev):
                self.arrived.append(cp.cuda.Event(disable_timing=True))
        self.round_done = []
        for _ in range(max(0, len(self.phases) - 1)):
            row = []
            for dev in run.devices:
                with cp.cuda.Device(dev):
                    row.append(cp.cuda.Event(disable_timing=True))
            self.round_done.append(row)
        # Built inside rank 0's step, with every rank at the barrier.
        multigpu.settle_new_buffers(run.devices)
        self.names = names
        self.seam_bytes = sum(ch.nbytes for ch in channels) + (
            0 if self.remote is None else
            sum(h.nbytes for h in self.remote.halves if h.role == "send"))
        self.channels = channels

    def exchange(self, rank: int) -> None:
        import cupy as cp

        run = self.run
        with cp.cuda.Device(run.devices[rank]):
            self.stepped[rank].record(run.compute_streams[rank])
        self._pre.wait()
        if rank == 0:
            try:
                self._issue()
            except BaseException:
                self.abort()
                raise
        self._post.wait()

    def _issue(self) -> None:
        import cupy as cp

        run = self.run
        arrays = [stage_arrays(tile) for tile in run.tiles]
        if self.channels is None:
            self._build(arrays)
        batched = run.batched_seam_copies
        for p, group in enumerate(self.phases):
            for k, ch in group:
                s = ch.seam.src_gpu
                gate = self.stepped[s] if p == 0 else self.round_done[p - 1][s]
                with cp.cuda.Device(ch.src_dev):
                    stream = run.copy_streams[s]
                    stream.wait_event(gate)
                    if batched:
                        ch.pack_batched(arrays[s], stream)
                    else:
                        ch.pack(arrays[s], stream.ptr)
                    ch.transfer(stream.ptr)
                    self.arrived[k].record(stream)
            for k, ch in group:
                d = ch.seam.dst_gpu
                gate = self.stepped[d] if p == 0 else self.round_done[p - 1][d]
                with cp.cuda.Device(ch.dst_dev):
                    stream = run.unpack_streams[d]
                    stream.wait_event(self.arrived[k])
                    stream.wait_event(gate)
                    ch.transfer_finish(stream.ptr)
                    if batched:
                        ch.unpack_batched(arrays[d], stream)
                    else:
                        ch.unpack(arrays[d], stream.ptr)
            if self.remote is not None:
                self.remote.issue(
                    p, gate=lambda g, p=p: (self.stepped[g] if p == 0
                                            else self.round_done[p - 1][g]),
                    arrays=arrays, copy_streams=run.copy_streams,
                    unpack_streams=run.unpack_streams)
            if p < len(self.phases) - 1:
                for g, dev in enumerate(run.devices):
                    with cp.cuda.Device(dev):
                        self.round_done[p][g].record(run.unpack_streams[g])
        for g, dev in enumerate(run.devices):
            with cp.cuda.Device(dev):
                self.unpacked[g].record(run.unpack_streams[g])
                self.packed[g].record(run.copy_streams[g])
        # The next stage of each rank waits for its own outbound packs (they
        # read cells it is about to rewrite) and for every unpack (its halo,
        # and the receive buffers the next exchange reuses).
        for g, dev in enumerate(run.devices):
            with cp.cuda.Device(dev):
                compute = run.compute_streams[g]
                compute.wait_event(self.packed[g])
                for h in range(self.ngpu):
                    compute.wait_event(self.unpacked[h])
        self.exchanges += 1

    def report(self) -> dict:
        out = dict(fields=list(self.names or ()), seam_bytes_per_exchange=self.seam_bytes,
                   exchanges=self.exchanges)
        if getattr(self, "remote", None) is not None:
            out["cross_host"] = self.remote.report()
        return out


def required_halo(cfg, *, stage_exchange: bool) -> int:
    """The halo ``cfg`` needs at its own ``time_step_sound``: the stage or
    whole-step radius, plus the seam fiction a specified or nested window
    carries (:func:`tilestream.realcase.seam_fiction_width`)."""
    from tilestream import harness
    from tilestream.realcase import seam_fiction_width

    radius = harness.stage_halo_radius if stage_exchange else harness.halo_radius
    forced = bool(getattr(cfg, "specified", False)) or bool(getattr(cfg, "nested", False))
    return int(radius(cfg)) + (seam_fiction_width(cfg) if forced else 0)
