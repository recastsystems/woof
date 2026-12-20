"""The seams of a ranked domain that cross hosts (``[devices] hosts``, EXPERIMENTAL).

A seam whose two ranks are on one host is the channel it always was
(:class:`tilestream.multigpu._SeamChannel`).  A seam between two hosts keeps
the same packed band -- the same carriers, rows, widths and offsets, packed by
the same band kernel -- and splits its one copy into two halves: the source
host packs into a send buffer on its card and ``ncclSend``s it; the
destination host ``ncclRecv``s into a receive buffer on its card and unpacks
it.  The bytes that land in the halo are the bytes a one-host copy lands.

Each host knows the other end's array shapes from the slab plan alone (the
same plan on every host): an array of a rank's window is that window plus its
stagger, so the far end's shape is its window plus the same stagger.  When a
host builds its half channels it checks with the other host that both halves
describe the same band, before any byte moves.

Ordering, all on the GPU, nothing blocking the host:

* a send's pack waits for its rank's gate (the step, the stage, the radiation
  result, or the previous round's unpacks) on the rank's copy stream;
* the NCCL legs of one round go in one ``ncclGroupStart/End`` on a stream per
  card, behind those packs and behind the previous unpack of each receive
  buffer; NCCL matches the sends and receives of a host pair in the order of
  the domain's seam list, which every host walks the same way;
* a receive's unpack waits for its card's NCCL legs and its rank's gate, on
  the rank's unpack stream; the copy stream waits for the NCCL legs before
  any later pack rewrites a send buffer.
"""
from __future__ import annotations

from types import SimpleNamespace

from tilestream import multigpu


class CrossHostError(RuntimeError):
    pass


class _Shape:
    """An array the far host holds: its shape and dtype, nothing else."""

    def __init__(self, shape, dtype):
        self.shape = tuple(int(n) for n in shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.flags = SimpleNamespace(c_contiguous=True)


def far_arrays(arrays, local_spec, far_spec, names):
    """The far rank's arrays for ``names``, as shapes: the near rank's arrays
    with the near window's extents replaced by the far window's."""
    out = {}
    for name in names:
        array = arrays[name]
        if array.ndim < 2:
            out[name] = array
            continue
        dy = int(array.shape[-2]) - int(local_spec.cny)
        dx = int(array.shape[-1]) - int(local_spec.cnx)
        out[name] = _Shape(tuple(array.shape[:-2]) + (int(far_spec.cny) + dy,
                                                      int(far_spec.cnx) + dx), array.dtype)
    return out


class _Half:
    """One end of a seam between hosts."""

    def __init__(self, key, seam, role, local, peer, device, bands, nbytes):
        import cupy as cp
        self.key = int(key)
        self.seam = seam
        self.role = role            # "send" or "recv"
        self.local = int(local)     # this host's rank, local index
        self.peer = int(peer)       # the other end's domain rank
        self.device = int(device)
        self.bands = bands
        self.nbytes = int(nbytes)
        names = [b.name for b in bands]
        widths = [b.width for b in bands]
        with cp.cuda.Device(self.device):
            self.buffer = cp.empty(max(self.nbytes, 1), dtype=cp.uint8)
            self.done = cp.cuda.Event(disable_timing=True)
        self.ptr = int(self.buffer.data.ptr)
        if role == "send":
            self.table = multigpu._BandTable(
                self.device, names, [b.src_off for b in bands], [b.src_pitch for b in bands],
                [b.buf_off for b in bands], widths, widths, [b.rows for b in bands],
                live_is_source=True)
        else:
            self.table = multigpu._BandTable(
                self.device, names, [b.dst_off for b in bands], [b.dst_pitch for b in bands],
                [b.buf_off for b in bands], widths, widths, [b.rows for b in bands],
                live_is_source=False)

    def describe(self):
        return [self.key, self.nbytes, [(b.name, b.variant, b.rows, b.width, b.src_pitch,
                                         b.dst_pitch, b.src_off, b.dst_off, b.buf_off)
                                        for b in self.bands]]


class CrossHostSeams:
    """The cross-host halves of one exchange (post-step, RK stage or radiation)."""

    def __init__(self, run, label):
        import cupy as cp
        from woof.core import multihost
        self.run = run
        self.label = label
        self.session = multihost.session()
        if self.session is None:
            raise CrossHostError("[devices] hosts: no multi-host session in this process")
        self.nccl = multihost.nccl_ranks(
            self.session, run.global_count,
            [(g, d) for g, d in zip(run.global_ranks, run.devices)])
        self.local_of = {int(g): l for l, g in enumerate(run.global_ranks)}
        self.phase_ids = list(run.phase_ids)
        self.halves = None
        self.streams, self.legs_done = [], []
        for dev in run.devices:
            with cp.cuda.Device(dev):
                self.streams.append(cp.cuda.Stream(non_blocking=True))
                self.legs_done.append(cp.cuda.Event(disable_timing=True))
        self.packed = {}
        self.rounds = 0
        self.bytes_sent = self.bytes_received = 0

    @property
    def built(self):
        return self.halves is not None

    def build(self, arrays, names, channel):
        """Make this host's halves for ``arrays`` (one dict per local rank)
        and check every one against the other end's description."""
        run = self.run
        halves = []
        for key, seam in enumerate(run.global_seams):
            src, dst = int(seam.src_gpu), int(seam.dst_gpu)
            src_here, dst_here = src in self.local_of, dst in self.local_of
            if src_here == dst_here:
                continue
            if src_here:
                ls = self.local_of[src]
                src_arrays = arrays[ls]
                dst_arrays = far_arrays(src_arrays, run.all_specs[src], run.all_specs[dst], names)
                role, local, peer = "send", ls, dst
            else:
                ld = self.local_of[dst]
                dst_arrays = arrays[ld]
                src_arrays = far_arrays(dst_arrays, run.all_specs[dst], run.all_specs[src], names)
                role, local, peer = "recv", ld, src
            bands, nbytes = multigpu._bands(seam, src_arrays, dst_arrays, run.nz,
                                            run.all_specs[src], run.all_specs[dst], names)
            halves.append(_Half(key, seam, role, local, peer, run.devices[local], bands, nbytes))
        import json
        # As the other hosts receive it (JSON lists), so the two compare as equals.
        mine = json.loads(json.dumps({str(h.key): h.describe() for h in halves}))
        everyone = self.session.agree(channel, f"seams-{self.label}", mine)
        for host, theirs in enumerate(everyone):
            if host == self.session.host_index:
                continue
            for key, row in theirs.items():
                if key in mine and mine[key] != row:
                    ours, theirs_bands = mine[key][2], row[2]
                    first = next((f"here {a} there {b}" for a, b in zip(ours, theirs_bands)
                                  if list(a) != list(b)),
                                 f"{len(ours)} bands here, {len(theirs_bands)} there")
                    raise CrossHostError(
                        f"[devices] hosts: the {self.label} seam {key} is described "
                        f"differently on host {host} and on this host ({first}); stopped "
                        "before a halo could take the wrong bytes")
        self.halves = halves
        # Keyed by the round's INDEX in the domain's rounds (phase_ids), the
        # index every exchange loop walks.
        self.by_phase = {index: [h for h in halves if int(h.seam.phase) == phase]
                         for index, phase in enumerate(self.phase_ids)}
        for h in halves:
            if h.role == "send":
                import cupy as cp
                with cp.cuda.Device(h.device):
                    self.packed[h.key] = cp.cuda.Event(disable_timing=True)

    def inbound(self, phase, local):
        """``phase`` is a round index.  Whether this round brings a halo from another host into local rank ``local``."""
        return any(h.role == "recv" and h.local == int(local)
                   for h in self.by_phase.get(phase, ()))

    def has_phase(self, phase):
        return bool(self.by_phase.get(phase))

    def issue(self, phase, *, gate, arrays, copy_streams, unpack_streams):
        """One round's cross-host legs.  ``gate(local)`` is the event a pack
        from, or an unpack into, local rank ``local`` waits for."""
        import cupy as cp
        group = self.by_phase.get(phase, ())
        if not group:
            return
        sends = [h for h in group if h.role == "send"]
        recvs = [h for h in group if h.role == "recv"]
        for h in sends:
            event = gate(h.local)
            if event is None:
                raise CrossHostError(f"[devices] hosts: rank {h.local}'s pack was issued "
                                     "before its gate was recorded")
            with cp.cuda.Device(h.device):
                stream = copy_streams[h.local]
                stream.wait_event(event)
                h.table.launch(arrays[h.local], h.ptr, stream)
                self.packed[h.key].record(stream)
        involved = sorted({h.local for h in group})
        for local in involved:
            with cp.cuda.Device(self.run.devices[local]):
                stream = self.streams[local]
                for h in sends:
                    if h.local == local:
                        stream.wait_event(self.packed[h.key])
                for h in recvs:
                    if h.local == local:
                        # The receive buffer is rewritten only after its last unpack.
                        stream.wait_event(h.done)
        nccl = self.nccl
        nccl.group_start()
        try:
            # Sends and receives in the order of the domain's seam list: NCCL
            # pairs the legs of one host pair in the order both hosts post them.
            for h in group:
                g = self.run.global_ranks[h.local]
                stream = int(self.streams[h.local].ptr)
                if h.role == "send":
                    nccl.send(g, h.ptr, h.nbytes, h.peer, stream)
                    self.bytes_sent += h.nbytes
                else:
                    nccl.recv(g, h.ptr, h.nbytes, h.peer, stream)
                    self.bytes_received += h.nbytes
        finally:
            nccl.group_end()
        for local in involved:
            with cp.cuda.Device(self.run.devices[local]):
                self.legs_done[local].record(self.streams[local])
                # A later pack rewrites a send buffer only after its leg.
                copy_streams[local].wait_event(self.legs_done[local])
        for h in recvs:
            event = gate(h.local)
            if event is None:
                raise CrossHostError(f"[devices] hosts: rank {h.local}'s unpack was issued "
                                     "before its gate was recorded")
            with cp.cuda.Device(h.device):
                stream = unpack_streams[h.local]
                stream.wait_event(self.legs_done[h.local])
                stream.wait_event(event)
                h.table.launch(arrays[h.local], h.ptr, stream)
                h.done.record(stream)
        self.rounds += 1

    def report(self):
        halves = self.halves or ()
        return dict(label=self.label, halves=len(halves),
                    send_bytes_per_exchange=sum(h.nbytes for h in halves if h.role == "send"),
                    recv_bytes_per_exchange=sum(h.nbytes for h in halves if h.role == "recv"),
                    rounds=self.rounds, bytes_sent=self.bytes_sent,
                    bytes_received=self.bytes_received)
