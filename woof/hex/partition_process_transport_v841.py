"""Halo rounds between rank processes (one process per card), with no host numerics and no host wait on a GPU.

The same rounds, packets and byte kernels as :class:`~woof.hex.partition_samehost_transport_v841.SameHostTransport`
(this class reuses its schema check, packet layout, descriptor cache and pack/unpack launches), so a halo carries
the same bytes in the same round order and the forecast's words do not depend on the executor.

What differs is how a packet crosses from one process to the other.  For each neighbour and field schema the sender
owns one host buffer in shared memory (a ``memfd``, registered for DMA in both processes):

1. the sender packs on its compute stream; its staging stream waits for that, copies the packet into the shared
   buffer and then writes the round number into a flag word in shared host memory (``cuStreamWriteValue32``);
2. the receiver's copy stream waits on the GPU until that flag reaches the round (``cuStreamWaitValue32``), copies
   the buffer to its device packet, writes a "consumed" flag the sender's next copy into the same buffer waits for,
   and unpacks; its compute stream then waits for the unpack.

No host thread waits for a GPU, so each rank's host keeps running ahead of its card as on the thread route.  The
hosts meet over their sockets only in each field schema's first round with a neighbour: that header carries the round,
the digest of tag and field schema, the packet size and the buffer's fd, and the receiver checks it.  Every later
round of that schema crosses on the GPU flags alone.  The round check stays, in shared memory: each rank folds every
round's digest into a running chain and writes (round, chain) into each neighbour's flag page; whichever end of a
link reaches a round second compares the other's chain with its own for that round, so a schedule or schema
disagreement still stops the run instead of mixing halos, and no host waits for a neighbour's host to get there.
At close each rank writes its final round, compares it with each neighbour's, and releases the flags its neighbours'
cards wait on, so a rank that ran more rounds than a neighbour stops with that named instead of hanging on a flag.

Breakage the per-round header caused: conus3km on 8 x RTX PRO 6000, one process per card, rank 0's host waited
48.9 s per forecast hour (about 272 ms of each 861 ms step) for neighbours' headers it only needed for the round
check (eight-card system lease mcs2-tmr-8c, 2026-10-29, MULTICARD/SCALING-2.md section 4).

``WOOF_HEX_HALO_HOT_STAGING=1`` (experimental, off by default) sends every packet of a link through one small ring of
slots instead of a buffer for each field schema (:class:`_HotRing`).  Host memory that a card has not touched for a
while takes a copy at a third of the speed of memory it has just used, and a schema's own buffer is used once a step:
on an RTX 5090 with PCIe 5, 4.5 MB went out at 54.6 GB/s when the buffer had just been used, at 13.4 GB/s when 50 ms of
other copies lay between two uses, and at 36.4 GB/s in 1 MB pieces through a used slot (24 Dec 2026).  In pieces the
receiver also starts on the first while the last is still being sent.

The probe on 8x RTX 5090 with no peer access (2026-10-28): 1,000 rounds of 6 MiB each way between cards 0 and 1,
0 wrong words, 0.71 ms per round.
"""

from __future__ import annotations

from collections import deque
import ctypes
import hashlib
import mmap
import os
import socket
import struct
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .partition_samehost_transport_v841 import (_ROUND_PENDING, SameHostTransport, SameHostTransportError,
                                                exchange_timing_requested)

__all__ = ["ProcessHaloTransport"]

_HEADER = struct.Struct("!Q16sQB")   # round, digest of tag and schema, packet bytes, carries an fd
_FLAG_SPACING = 128
_WAIT_GEQ = 0x0
# The round-check record each end of a link writes into the pair's 4 KiB flag page (the four flag words use bytes
# 0-511): round, chain digest of every round up to it, final (the writer has closed), and a check word over the
# three, so a record read while it is being rewritten is skipped instead of compared.
_ROUND_RECORD = struct.Struct("=Q16sQQ")
_ROUND_RECORD_OFFSET = (1024, 2048)   # written by the lower rank of the pair, by the higher rank
_FLAG_PAGE = 4096
#: The hot ring of one direction of a link: slots, and bytes a slot.
_RING_SLOTS = 4
_RING_SLOT_BYTES = 1 << 20
# CUDA GEQ waits compare the signed 32-bit difference. All ones is behind every positive round and
# cannot release it. Reserve the largest signed value and keep rounds below it, including at wraparound.
_RELEASED = 0x7FFFFFFF


class RoundCheck:
    """The per-round schedule check between rank processes, through shared memory instead of a host rendezvous.

    ``pages`` maps each neighbour to ``(buffer, out_offset, in_offset)``: a writable buffer shared with that neighbour
    (the pair's flag page), where this rank writes its record and reads the neighbour's.  Every round's digest (tag
    and field schema) is folded into a chain, so two ranks that agree on round ``n`` agree on every round before it;
    the end of a link that reaches a round second compares, and the history of chains kept here reaches back only
    to the slowest neighbour's last compared round.
    """

    def __init__(self, rank: int, pages: Mapping[int, tuple[Any, int, int]]):
        self.rank = int(rank)
        self.pages = {int(peer): (buffer, int(out_offset), int(in_offset))
                      for peer, (buffer, out_offset, in_offset) in pages.items()}
        self.round = 0
        self.chain = bytes(16)
        self.history: dict[int, bytes] = {0: self.chain}
        self._oldest = 0
        self.compared = {peer: 0 for peer in self.pages}
        self.comparisons = 0

    @staticmethod
    def _check_word(round_: int, chain: bytes, final: int) -> int:
        return int.from_bytes(hashlib.blake2b(struct.pack("=Q", round_) + chain + struct.pack("=Q", final),
                                              digest_size=8).digest(), "little")

    def _write(self, final: int) -> None:
        record = _ROUND_RECORD.pack(self.round, self.chain, final, self._check_word(self.round, self.chain, final))
        for buffer, out_offset, _ in self.pages.values():
            buffer[out_offset:out_offset + _ROUND_RECORD.size] = record

    def read(self, peer: int):
        """The neighbour's (round, chain, final), or None when it has written nothing yet or is mid-write."""
        buffer, _, in_offset = self.pages[peer]
        round_, chain, final, check = _ROUND_RECORD.unpack_from(buffer, in_offset)
        if check != self._check_word(round_, chain, final):
            return None
        return round_, chain, bool(final)

    def advance(self, round_: int, digest: bytes, tag: Any = None) -> None:
        """Fold this rank's round into the chain, publish it, and compare every neighbour that is not ahead."""
        if int(round_) >= _RELEASED:
            raise SameHostTransportError("halo round counter exhausted its CUDA wait range")
        if int(round_) != self.round + 1:
            raise SameHostTransportError(f"rank {self.rank}: round {round_} follows round {self.round}")
        self.round = int(round_)
        self.chain = hashlib.blake2b(self.chain + struct.pack("=Q", self.round) + bytes(digest),
                                     digest_size=16).digest()
        self.history[self.round] = self.chain
        self._write(0)
        for peer in self.pages:
            self._compare(peer, tag)
        self._trim()

    def _trim(self) -> None:
        floor = min(self.compared.values(), default=self.round)
        while self._oldest < floor:
            self.history.pop(self._oldest, None)
            self._oldest += 1

    def _compare(self, peer: int, tag: Any = None, *, closing: bool = False) -> None:
        record = self.read(peer)
        if record is None:
            return
        theirs, chain, final = record
        if final and theirs < self.round:
            raise SameHostTransportError(
                f"rank {peer} closed after {theirs} halo rounds, but rank {self.rank} is at round {self.round}: "
                "the ranks disagree on the halo schedule")
        if closing and theirs > self.round:
            raise SameHostTransportError(
                f"rank {peer} is at halo round {theirs}, but rank {self.rank} closed after {self.round}: "
                "the ranks disagree on the halo schedule")
        if self.compared[peer] < theirs <= self.round:
            mine = self.history.get(theirs)
            if mine is not None:
                self.comparisons += 1
                if mine != chain:
                    raise SameHostTransportError(
                        f"rank {self.rank} and rank {peer} disagree on the halo schedule at or before round {theirs} "
                        f"(tag or field schema; this rank's latest tag {tag!r}); stopped instead of mixing halos")
        # A neighbour ahead of this rank never writes an older round again: nothing at or below this rank's round
        # is left for this end to compare (that neighbour compares them against this rank's record).
        self.compared[peer] = max(self.compared[peer], min(theirs, self.round))

    def finish(self) -> None:
        """Write this rank's final round, so a neighbour still running can tell it ran more rounds than this one."""
        self._write(1)

    def close(self) -> None:
        """Compare this rank's final round with every neighbour that has got that far or closed."""
        self._write(1)
        for peer in self.pages:
            self._compare(peer, closing=True)
        self._trim()


class _Driver:
    """The two CUDA driver stream memory operations this transport needs (libcuda, through ctypes)."""

    def __init__(self):
        from woof.gpu_smi import is_amd
        self.hip = is_amd()
        if self.hip:
            from woof.hip_runtime import library
            cuda = library()
        else:
            cuda = ctypes.CDLL("libcuda.so.1")

        def symbol(*names):
            for name in names:
                function = getattr(cuda, name, None)
                if function is not None:
                    return function
            raise OSError(f"GPU driver has none of {names}")

        self.wait = symbol("hipStreamWaitValue32") if self.hip else symbol("cuStreamWaitValue32_v2", "cuStreamWaitValue32")
        self.wait.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        if self.hip:
            # HIP has a fifth mask argument; CUDA's four-argument ABI does not.
            self.wait.argtypes.append(ctypes.c_uint32)
        self.write = symbol("hipStreamWriteValue32") if self.hip else symbol("cuStreamWriteValue32_v2", "cuStreamWriteValue32")
        self.write.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self.device_pointer = symbol("hipHostGetDevicePointer") if self.hip else symbol("cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer")
        self.device_pointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]

    def wait_geq(self, stream, address: int, value: int) -> None:
        code = self.wait(ctypes.c_void_p(int(stream.ptr)), ctypes.c_uint64(address), ctypes.c_uint32(value), _WAIT_GEQ, *([0xFFFFFFFF] if self.hip else []))
        if code:
            raise SameHostTransportError(f"cuStreamWaitValue32 failed with CUDA driver error {code}")

    def write_value(self, stream, address: int, value: int) -> None:
        code = self.write(ctypes.c_void_p(int(stream.ptr)), ctypes.c_uint64(address), ctypes.c_uint32(value), 0)
        if code:
            raise SameHostTransportError(f"cuStreamWriteValue32 failed with CUDA driver error {code}")

    def mapped(self, address: int) -> int:
        pointer = ctypes.c_uint64()
        code = self.device_pointer(ctypes.byref(pointer), ctypes.c_void_p(address), 0)
        if code:
            raise SameHostTransportError(f"cuMemHostGetDevicePointer failed with CUDA driver error {code}")
        return int(pointer.value)


class _Shared:
    """A shared-memory file mapped and registered for DMA in this process."""

    def __init__(self, xp, fd: int, size: int, *, mapped: bool = False, owner_fd: bool = True):
        self.xp, self.size = xp, int(size)
        self.fd = fd if owner_fd else None
        self.map = mmap.mmap(fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        # Portable (1), plus mapped (2) for the flag words the GPU reads and writes.
        if xp.cuda.runtime.is_hip:
            from woof.hip_runtime import host_register
            host_register(self.address, self.size, 1 | (2 if mapped else 0))
        else:
            xp.cuda.runtime.hostRegister(self.address, self.size, 1 | (2 if mapped else 0))
        self.registered = True
        self.generation = 0

    def close_fd(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def release(self) -> None:
        if self.registered:
            try:
                if self.xp.cuda.runtime.is_hip:
                    from woof.hip_runtime import host_unregister
                    host_unregister(self.address)
                else:
                    self.xp.cuda.runtime.hostUnregister(self.address)
            except Exception:
                pass
            self.registered = False
        self.close_fd()



def hot_staging() -> int:
    """Bytes of a ring slot, 0 for no rings. ``WOOF_HEX_HALO_HOT_STAGING``: 1 (slots of 1 MiB), or a slot's size in KiB."""
    raw = os.environ.get("WOOF_HEX_HALO_HOT_STAGING", "0").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return _RING_SLOT_BYTES
    if raw in ("", "0", "off", "false", "no"):
        return 0
    if not raw.isdigit() or not 64 <= int(raw) <= 65536:
        raise ValueError(f"WOOF_HEX_HALO_HOT_STAGING must be 0, 1 or a slot size of 64 to 65536 KiB, got {raw!r}")
    return int(raw) << 10


class _HotRing:
    """One direction of a link: a packet crosses in pieces, each through the next slot of a small shared ring.

    The sender's piece n waits on the GPU until piece n - slots has been taken, fills the slot and writes n into
    ``ready``; the receiver's piece n waits for ``ready`` to reach n, empties the slot and writes n into ``taken``.
    Both ends cut a packet the same way (its size is checked by the schema's first header), and each end queues a
    link's pieces on one stream, so the running numbers agree without a word between the hosts."""

    def __init__(self, share: _Shared, slot_bytes: int):
        self.share, self.slot_bytes, self.count = share, int(slot_bytes), 0

    def pieces(self, size: int):
        for start in range(0, size, self.slot_bytes):
            self.count += 1
            slot = (self.count - 1) % _RING_SLOTS
            yield self.count, start, min(self.slot_bytes, size - start), self.share.address + slot * self.slot_bytes

    def send(self, driver: _Driver, runtime: Any, stream: Any, source: int, size: int, ready: int, taken: int) -> None:
        for count, start, length, host in self.pieces(size):
            if count > _RING_SLOTS:
                driver.wait_geq(stream, taken, count - _RING_SLOTS)
            runtime.memcpyAsync(host, source + start, length, runtime.memcpyDeviceToHost, stream.ptr)
            driver.write_value(stream, ready, count)

    def receive(self, driver: _Driver, runtime: Any, stream: Any, target: int, size: int, ready: int, taken: int) -> None:
        for count, start, length, host in self.pieces(size):
            driver.wait_geq(stream, ready, count)
            runtime.memcpyAsync(target + start, host, length, runtime.memcpyHostToDevice, stream.ptr)
            driver.write_value(stream, taken, count)


def fields_released_after_fence() -> bool:
    """Whether a rank process's halo transport forgets a round's fields once its consumer fence is queued.

    ``WOOF_HEX_HALO_FIELD_RELEASE``: ``fence`` (the default, as on the thread executor's transport) or ``completion``
    / ``step`` (the fields stay referenced until the round's unpack event has completed and a later round retires it).

    Why this is safe: a rank process runs its whole forecast on one compute stream (process_ranks_v842), so every
    field it exchanges was allocated on that stream, and CuPy returns a freed block to the arena of the stream that
    allocated it.  The pack reads the field on that stream before the fence, and the fence makes every later kernel
    on that stream wait for the unpack, so a block freed after the fence is reused only by work the unpack precedes.
    Dropping the reference changes no word of the forecast.

    THE BREAKAGE THIS PREVENTS (24 km x1.1024002 on two 96 GB cards, mesoscale_reference, 26 Nov 2026, allocation
    census): the retained rounds kept every field a step handed to a halo round -- each RK stage's transported
    scalar block, each recovered candidate, every acoustic substep's temporaries -- referenced until a later round
    found its unpack event done, and no round runs during the physics, so at the microphysics a rank held 22.5 GB of
    dead step temporaries (43,000 bytes a local column) that a one-card run frees as it goes.  That is why a rank
    held about 1.5 times per column what one card holds (146,400 against 96,300 bytes).
    """

    value = os.environ.get("WOOF_HEX_HALO_FIELD_RELEASE", "fence")
    if value not in ("fence", "completion", "step"):
        raise ValueError("WOOF_HEX_HALO_FIELD_RELEASE must be fence, completion or step")
    return value == "fence"

class ProcessHaloTransport(SameHostTransport):
    """This rank's end of the halo rounds; the other ranks run their own ends in their own processes.

    ``links`` maps each neighbouring rank to ``(socket, flag_fd)``: the socket carries round headers and buffer fds,
    the 4 KiB flag file holds the four flag words of the pair (ready and consumed, each direction).
    """

    _hot = 0   # bytes of a slot of the hot rings, which are asked for when a transport opens (hot_staging)
    _send_ring: Mapping[int, _HotRing] = {}
    _recv_ring: Mapping[int, _HotRing] = {}

    def __init__(self, tables: Sequence[Any], devices: Sequence[int], rank: int,
                 links: Mapping[int, tuple[socket.socket, int]], *, xp: Any, timeout: float = 1800.0,
                 field_halo_indices: Mapping[tuple[int, int, str, str], Any] | None = None,
                 measure_gpu: bool | None = None,
                 p2p_config: Mapping[str, Any] | None = None,
                 p2p_adapter: Any = None,
                 p2p_memfd_factory: Any = None,
                 p2p_atomic_ops: Any = None) -> None:
        # Not SameHostTransport.__init__: that enables peer routes and builds streams on every card from one
        # process.  This process touches only its own card.
        self.xp = xp
        self._cpu = xp is np
        if self._cpu:
            raise SameHostTransportError("the process transport moves CUDA packets; the CPU reference is SameHostTransport")
        # GPU-event halo timing (WOOF_HEX_EXCHANGE_TIMING=1 unless given): this rank's receive (neighbour ready
        # flag, host-to-device copy, unpack) and its exposed stall (compute stream waiting for the unpack after the
        # interior work). Events are read only once complete, in _retire: no host sync is added to the step.
        self.measure_gpu = exchange_timing_requested() if measure_gpu is None else bool(measure_gpu)
        self.gpu_step_timings = {}
        self.tables = tuple(tables)
        self.devices = tuple(map(int, devices))
        self.rank = int(rank)
        self.device = self.devices[self.rank]
        self.timeout = float(timeout)
        self.descriptor_cache_size = int(os.environ.get("WOOF_HEX_HALO_DESCRIPTOR_CACHE", "4096"))
        self.stage_same_device = False
        self.field_halo_indices = dict(field_halo_indices or {})
        # A rank drops its fields once its consumer fence is queued (fields_released_after_fence).
        self.release_fields_after_fence = fields_released_after_fence()
        self.release_fields_on_retire = True
        if not self.tables or len(self.tables) != len(self.devices) or not 0 <= self.rank < len(self.tables):
            raise SameHostTransportError("one table and one device are required for every rank")
        self.n_ranks = len(self.tables)
        self._peers = []
        self._validate_tables()
        self._validate_field_indices()
        # The launcher links only ranks that share halo words (active_peers, process_ranks_v842); on four or more
        # ranks a table can list a peer with no cell or edge packet (rank 1 of a 2x2 cut touches rank 2 only at a
        # vertex). Such a peer carries nothing, so it gets no link, buffer or round record here either. Breakage it
        # prevents: every MPAS-physics run on 4 cards refused "rank 1 has links to [0, 3], but its halo peers are
        # [0, 2, 3]" (physical 4-card leg, 2026-11-03).
        # The ArWen-physics rank group still links every table peer; that keeps its packet-less peers as before.
        from .partition_samehost_tables_v841 import active_peers
        if sorted(int(peer) for peer in links) != sorted(self._peers[self.rank]):
            self._peers = [{peer: table for peer, table in peers.items() if peer in set(active_peers(self.tables[rank]))}
                           for rank, peers in enumerate(self._peers)]
        neighbours = sorted(self._peers[self.rank])
        if sorted(int(peer) for peer in links) != neighbours:
            raise SameHostTransportError(f"rank {self.rank} has links to {sorted(links)}, but its halo peers are {neighbours}")
        self._stats_lock = threading.Lock()
        self._submit_lock = threading.RLock()
        self._condition = threading.Condition()
        self._cache = [dict() for _ in self.tables]
        self.paths = {(src, dst): "process-shared-host" for src in set(self.devices) for dst in set(self.devices)}
        self.rank_paths: dict[tuple[int, int], str] = {
            (self.rank, peer): "process-shared-host" for peer in neighbours
        }
        self.copy_policy = "process"
        self.collective_close = False
        self._p2p: Any = None
        self._error = None
        self._closed = False
        self._generation = 0
        self._retained: deque = deque()
        self._send_host: dict[tuple[int, Any], _Shared] = {}
        self._recv_host: dict[tuple[int, Any], _Shared] = {}
        # WOOF_HEX_HALO_HOT_STAGING: the rings in place of the two tables above, one a neighbour and direction.
        self._hot = hot_staging()
        self._send_ring: dict[int, _HotRing] = {}
        self._recv_ring: dict[int, _HotRing] = {}
        self._driver = _Driver()
        self._sockets = {}
        self._flags = {}
        with xp.cuda.Device(self.device):
            self._kernel = xp.RawKernel(_byte_copy_source(), "halo_copy_bytes")
            self._word_kernel = xp.RawKernel(_word_copy_source(), "halo_copy_words_2d")
            self._ptr_byte_kernel = xp.RawKernel(_ptr_byte_copy_source(), "halo_copy_bytes_ptr")
            self._ptr_word_kernel = xp.RawKernel(_ptr_word_copy_source(), "halo_copy_words_nd_ptr")
            self._serial_peer_kernel = xp.RawKernel(_serial_peer_copy_source(), "halo_copy_bytes_serial_peer")
            self._kernel.compile()
            self._word_kernel.compile()
            self._ptr_byte_kernel.compile()
            self._ptr_word_kernel.compile()
            self._serial_peer_kernel.compile()
            from .partition_samehost_transport_v841 import _query_sm_count
            self._sm_counts = {int(self.device): _query_sm_count(xp, int(self.device))}
            self._copy_stream = xp.cuda.Stream(non_blocking=True)
            self._stage_streams = {peer: xp.cuda.Stream(non_blocking=True) for peer in neighbours}
            # WOOF_HEX_HALO_PARALLEL_RECV (speed_words, off: every receive copy queued on the one copy stream): each
            # peer's host-to-card receive copy on its own stream, joined on the copy stream before the unpack, so a
            # peer that arrives late no longer holds back the copies of peers that are ready.  The bytes copied and
            # the unpack are the same; only the stream a receive copy is queued on changes.
            from .speed_words import HALO_PARALLEL_RECV, on as _word_on
            self._recv_streams = ({peer: xp.cuda.Stream(non_blocking=True) for peer in neighbours}
                                  if _word_on(HALO_PARALLEL_RECV) else None)
            self._digest_cache = {} if self._recv_streams is not None else None
            for peer in neighbours:
                sock, flag_fd = links[peer]
                sock.settimeout(self.timeout)
                self._sockets[peer] = sock
                flags = _Shared(xp, flag_fd, _FLAG_PAGE, mapped=True)
                flags.close_fd()
                base = self._driver.mapped(flags.address)
                low = self.rank < peer
                # Slots: 0 ready low->high, 1 consumed low->high, 2 ready high->low, 3 consumed high->low.
                slots = dict(ready_out=0 if low else 2, consumed_out=1 if low else 3,
                             ready_in=2 if low else 0, consumed_in=3 if low else 1)
                if self._hot:
                    # The hot rings' own four words, in the same order, between the words above and the round records.
                    slots.update({"ring_" + name: slot + 4 for name, slot in tuple(slots.items())})
                self._flags[peer] = dict(share=flags, slots=slots,
                                         **{name: base + _FLAG_SPACING * slot for name, slot in slots.items()})
        if (p2p_config is not None and bool(p2p_config.get("enabled"))
                and not bool(getattr(getattr(xp, "cuda", None), "runtime", None) and getattr(xp.cuda.runtime, "is_hip", False))):
            from .partition_p2p_ipc_v841 import CudaIpcAdapter, P2PManager
            adapter = CudaIpcAdapter(xp, self.device) if p2p_adapter is None else p2p_adapter
            self._p2p = P2PManager(
                rank=self.rank,
                device=self.device,
                neighbours=neighbours,
                p2p_config=p2p_config,
                adapter=adapter,
                memfd_factory=p2p_memfd_factory,
                atomic_ops=p2p_atomic_ops,
            )
            self.collective_close = True
        # Headers cross a link only in a field schema's first round (and whenever a buffer's fd must); the round
        # check is the shared-memory chain in each pair's flag page.
        self._announced: set = set()
        self._heard: set = set()
        self._round_check = RoundCheck(self.rank, {
            peer: (flags["share"].map, _ROUND_RECORD_OFFSET[0 if self.rank < peer else 1],
                   _ROUND_RECORD_OFFSET[1 if self.rank < peer else 0])
            for peer, flags in self._flags.items()})
        self.stats: dict[str, int | float] = {
            "rounds": 0, "bytes": 0, "local_bytes": 0, "peer_bytes": 0, "staged_bytes": 0, "seconds": 0.0,
            "completed_rounds": 0, "pack_launches": 0, "unpack_launches": 0, "descriptor_uploads": 0,
            "dimension_uploads": 0, "descriptor_cache_hits": 0, "descriptor_cache_misses": 0,
            "descriptor_cache_evictions": 0, "descriptor_cache_retired": 0,
            "template_cache_hits": 0, "template_cache_misses": 0, "template_uploads": 0,
            "word_kernel_launches": 0, "byte_kernel_launches": 0,
            "serial_unpack_batches": 0, "serial_unpack_launches": 0,
            "header_wait_seconds": 0.0, "headers_sent": 0, "headers_received": 0, "round_checks": 0,
            "shared_buffers": 0, "shared_buffer_bytes": 0,
            "p2p_rounds": 0, "p2p_local_stage_bytes": 0, "p2p_ipc_alloc_bytes": 0,
            "p2p_submission_wait_seconds": 0.0, "p2p_fallbacks": 0,
        }

    def negotiate_p2p(self) -> dict[int, Any]:
        """Run symmetric P2P HELLO + canary negotiation with all neighbours (no-op when P2P is off)."""
        if self._p2p is None:
            return {}
        self._check_open()
        peers = self._p2p.negotiate_hello(
            self._sockets,
            stage_streams=self._stage_streams,
            recv_stream_fn=(lambda p: self._recv_streams[p] if self._recv_streams is not None else self._copy_stream),
            timeout=self.timeout,
            is_aborted=lambda: self._error is not None or self._closed,
        )
        for peer, st in peers.items():
            self.rank_paths[(self.rank, peer)] = "p2p-ipc" if st.p2p_capable else "process-shared-host"
        return peers

    def _header_due(self, seen: set, peer: int, schema: Any, needs_fd: bool) -> bool:
        """A header crosses this link in the schema's first round with this neighbour, and whenever an fd must.

        Both ends decide from the same facts (the round's schema and packet size, which the first header checks),
        so a sender sends exactly the headers its receiver reads.
        """
        key = (peer, schema)
        if key in seen and not needs_fd:
            return False
        seen.add(key)
        return True

    # -- headers ---------------------------------------------------------------------------------------------------

    def _send_header(self, peer: int, generation: int, digest: bytes, size: int, fd: int | None) -> None:
        message = _HEADER.pack(generation, digest, size, 0 if fd is None else 1)
        try:
            if fd is None:
                self._sockets[peer].sendall(message)
            else:
                socket.send_fds(self._sockets[peer], [message], [fd])
        except (OSError, socket.timeout) as error:
            raise SameHostTransportError(f"rank {self.rank}: halo header to rank {peer} failed ({error}); "
                                         "that rank has stopped") from error

    def _recv_header(self, peer: int):
        sock = self._sockets[peer]
        out = bytearray(_HEADER.size)
        view = memoryview(out)
        fds: list[int] = []
        got = 0
        while got < _HEADER.size:
            try:
                chunk, received, _flags, _address = socket.recv_fds(sock, _HEADER.size - got, 2)
            except socket.timeout as error:
                raise SameHostTransportError(f"rank {self.rank}: no halo header from rank {peer} in "
                                             f"{self.timeout:.0f} s") from error
            except OSError as error:
                raise SameHostTransportError(f"rank {self.rank}: halo header from rank {peer} failed ({error})") from error
            fds.extend(received)
            if not chunk:
                raise SameHostTransportError(f"rank {self.rank}: rank {peer} closed its halo link (it failed or stopped)")
            view[got:got + len(chunk)] = chunk
            got += len(chunk)
        generation, digest, size, has_fd = _HEADER.unpack(out)
        if bool(has_fd) != bool(fds) or len(fds) > 1:
            for fd in fds:
                os.close(fd)
            raise SameHostTransportError(f"rank {self.rank}: malformed halo header from rank {peer}")
        return generation, digest, size, (fds[0] if fds else None)

    # -- the round -------------------------------------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise SameHostTransportError("process halo transport is closed")
        if self._error is not None:
            raise self._error

    def _retire(self) -> None:
        while self._retained:
            head = self._retained[0]
            if not head[0].done:
                break
            if head[3] is not None and not head[3][4].done:
                break
            if len(head) > 4 and not all(ev.done for ev in head[4]):
                break
            timing = self._retained.popleft()[3]
            if timing is not None:
                self._record_timing(timing)
        self.stats["completed_rounds"] = self.stats["rounds"] - len(self._retained)

    def _record_timing(self, timing) -> None:
        step, receive_start, unpacked, wait_start, wait_end = timing
        elapsed = self.xp.cuda.get_elapsed_time
        wait = float(elapsed(wait_start, wait_end)) / 1000.
        receive = float(elapsed(receive_start, unpacked)) / 1000.
        with self._stats_lock:
            row = self.gpu_step_timings.setdefault(step, {"rounds": 0, "wait_seconds": 0., "receive_seconds": 0.})
            row["rounds"] += 1
            row["wait_seconds"] += wait
            row["receive_seconds"] += receive

    def exchange(self, rank: int, tag: Any, fields: Sequence[tuple[str, Any, str]], *,
                 interior_work=None, open_fences: list | None = None) -> dict[str, int | float]:
        """Queue this rank's half of one round and the consumer fence on its compute stream.

        ``open_fences``: the round is queued and its fence is not; the fence is appended there as a call without
        arguments. The caller launches work that reads no word of the round, then calls it once, before the first
        reader and before the next round."""
        started = time.perf_counter()
        if self._p2p is not None and int(rank) == self.rank and not self._closed and self._error is None:
            with self.xp.cuda.Device(self.device):
                active_stream = self.xp.cuda.get_current_stream()
                if self._p2p.adapter.is_stream_capturing(active_stream):
                    raise SameHostTransportError(
                        "ProcessHaloTransport with P2P active cannot run inside CUDA stream capture"
                    )
        try:
            if int(rank) != self.rank:
                raise SameHostTransportError(f"rank {rank} used rank {self.rank}'s process transport")
            self._check_open()
            xp = self.xp
            fields = tuple(fields)
            schema = self._schema(self.rank, fields)
            if self._p2p is not None and not self._p2p._hello_done:
                self.negotiate_p2p()
            self._generation += 1
            generation = self._generation
            digest = None if self._digest_cache is None else self._digest_cache.get((tag, schema))
            if digest is None:
                digest = hashlib.blake2b(repr((tag, schema)).encode(), digest_size=16).digest()
                if self._digest_cache is not None and len(self._digest_cache) < 4096:
                    self._digest_cache[(tag, schema)] = digest   # the same (tag, schema) gives the same digest
            # The round check, before this round queues anything: publish this round's chain to every neighbour and
            # compare every neighbour that has got here first.  No wait for a neighbour that has not.
            self._round_check.advance(generation, digest, tag)
            sent = peer_sent = staged_sent = local_stage_bytes = received_bytes = 0
            header_wait = submission_wait = 0.0
            headers_sent = headers_received = 0
            p2p_round_used = False
            with xp.cuda.Device(self.device):
                stream = xp.cuda.get_current_stream()
                buffers = self._buffers(self.rank, schema, fields)
                schema_routes: dict[int, Any] = {}
                if self._p2p is not None:
                    send_sizes = {peer: int(pkt.buffer.nbytes) for peer, pkt in buffers.send.items()}
                    recv_sizes = {peer: int(pkt.buffer.nbytes) for peer, pkt in buffers.recv.items()}
                    schema_routes = self._p2p.prepare_schema_routes(
                        self._sockets, schema, generation, digest, send_sizes, recv_sizes,
                        timeout=self.timeout, is_aborted=lambda: self._error is not None or self._closed,
                    )
                    for peer, route in schema_routes.items():
                        if route.mode == "p2p":
                            self._announced.add((peer, schema))
                            self._heard.add((peer, schema))
                # Reserve this round's owners BEFORE the first enqueue (M7): if anything below raises after a pack,
                # copy or unpack is queued, the packets, descriptors and live fields stay referenced until close()
                # has drained every stream.  The entry is completed (unpack event, staging events, timing) below.
                owners = [buffers, buffers.send_batch.descriptor, *buffers.send_batch.owners]
                copied = []
                retained_entry = [_ROUND_PENDING, owners, fields, None, copied]
                self._retained.append(retained_entry)
                # The next pack into these send packets waits for the copies out of them in the previous round.
                for event in getattr(buffers, "process_copied", ()):
                    stream.wait_event(event)
                self._copy_packets(fields, buffers.send.values(), buffers.send_batch, scatter=False, stream=stream)
                produced = xp.cuda.Event(disable_timing=True)
                produced.record(stream)
                for peer, packet in buffers.send.items():
                    size = int(packet.buffer.nbytes)
                    route = schema_routes.get(peer)
                    if route is not None and route.mode == "p2p":
                        if size:
                            slot = route.send_uses & 1
                            staging = self._stage_streams[peer]
                            staging.wait_event(produced)
                            prev_gen = route.send_slot_gen[slot]
                            if prev_gen:
                                submission_wait += route.control.wait_for_generation(
                                    route.consumed_out_offsets[slot], prev_gen,
                                    timeout=self.timeout,
                                    is_aborted=lambda: self._error is not None or self._closed,
                                    peer_check=lambda p=peer, t=tag: self._round_check._compare(p, t),
                                    label=f"rank {self.rank}->peer {peer} P2P consumed notice",
                                )
                            with self._submit_lock:
                                self._check_open()
                                if prev_gen:
                                    self._p2p.adapter.stream_wait_event(staging, route.imported_consumed[slot])
                                slot_ptr = route.send_ipc_base + slot * route.send_slot_stride
                                self._p2p.adapter.memcpy_d2d_async(slot_ptr, packet.buffer.data.ptr, size, staging)
                                self._p2p.adapter.event_record(route.ready_events[slot], staging)
                            route.control.store_release(route.ready_out_offsets[slot], generation)
                            route.send_slot_gen[slot] = generation
                            route.send_uses += 1
                            done = xp.cuda.Event(disable_timing=True)
                            done.record(staging)
                            copied.append(done)
                            sent += size
                            peer_sent += size
                            local_stage_bytes += size
                            p2p_round_used = True
                        continue
                    fd = None
                    if size and self._hot:
                        ring = self._send_ring.get(peer)
                        if ring is None:
                            ring_bytes = _RING_SLOTS * self._hot
                            ring = _HotRing(_Shared(xp, _memfd(f"hex-ring-{self.rank}-{peer}", ring_bytes), ring_bytes), self._hot)
                            self._send_ring[peer] = ring
                            self.stats["shared_buffers"] += 1
                            self.stats["shared_buffer_bytes"] += ring_bytes
                            fd = ring.share.fd
                        flags = self._flags[peer]
                        staging = self._stage_streams[peer]
                        staging.wait_event(produced)
                        ring.send(self._driver, xp.cuda.runtime, staging, packet.buffer.data.ptr, size,
                                  flags["ring_ready_out"], flags["ring_consumed_out"])
                        done = xp.cuda.Event(disable_timing=True)
                        done.record(staging)
                        copied.append(done)
                        sent += size
                        staged_sent += size
                    elif size:
                        key = (peer, schema)
                        host = self._send_host.get(key)
                        if host is None:
                            host = _Shared(xp, _memfd(f"hex-halo-{self.rank}-{peer}", size), size)
                            self._send_host[key] = host
                            self.stats["shared_buffers"] += 1
                            self.stats["shared_buffer_bytes"] += size
                            fd = host.fd
                        flags = self._flags[peer]
                        staging = self._stage_streams[peer]
                        staging.wait_event(produced)
                        if host.generation:
                            # The receiver has copied the previous round out of this buffer.
                            self._driver.wait_geq(staging, flags["consumed_out"], host.generation)
                        xp.cuda.runtime.memcpyAsync(host.address, packet.buffer.data.ptr, size,
                                                    xp.cuda.runtime.memcpyDeviceToHost, staging.ptr)
                        self._driver.write_value(staging, flags["ready_out"], generation)
                        host.generation = generation
                        done = xp.cuda.Event(disable_timing=True)
                        done.record(staging)
                        copied.append(done)
                        sent += size
                        staged_sent += size
                    if self._header_due(self._announced, peer, schema, fd is not None):
                        self._send_header(peer, generation, digest, size, fd)
                        headers_sent += 1
                    if fd is not None:
                        (self._send_ring[peer].share if self._hot else self._send_host[(peer, schema)]).close_fd()
                buffers.process_copied = tuple(copied)
                copy = self._copy_stream
                with copy:
                    copy.wait_event(produced)   # the unpack writes storage this rank's pack read
                    receive_start = None
                    if self.measure_gpu:
                        receive_start = xp.cuda.Event()
                        receive_start.record(copy)
                    landed = []
                    for peer, packet in buffers.recv.items():
                        size = int(packet.buffer.nbytes)
                        key = (peer, schema)
                        route = schema_routes.get(peer)
                        if route is not None and route.mode == "p2p":
                            if size:
                                slot = route.recv_uses & 1
                                receive = copy
                                if self._recv_streams is not None:
                                    receive = self._recv_streams[peer]
                                    previous = getattr(buffers, "process_unpacked", None)
                                    # First use of newly allocated buffers must wait on `produced` so
                                    # a recycled compute-stream pool block finishes prior compute work.
                                    receive.wait_event(produced if previous is None else previous)
                                submission_wait += route.control.wait_for_generation(
                                    route.ready_in_offsets[slot], generation,
                                    timeout=self.timeout,
                                    is_aborted=lambda: self._error is not None or self._closed,
                                    peer_check=lambda p=peer, t=tag: self._round_check._compare(p, t),
                                    label=f"rank {self.rank}<-peer {peer} P2P ready notice",
                                )
                                with self._submit_lock:
                                    self._check_open()
                                    self._p2p.adapter.stream_wait_event(receive, route.imported_ready[slot])
                                    slot_ptr = route.recv_imported_base + slot * route.recv_slot_stride
                                    self._p2p.adapter.memcpy_d2d_async(packet.buffer.data.ptr, slot_ptr, size, receive)
                                    self._p2p.adapter.event_record(route.consumed_events[slot], receive)
                                route.control.store_release(route.consumed_in_offsets[slot], generation)
                                route.recv_uses += 1
                                if receive is not copy:
                                    done = xp.cuda.Event(disable_timing=True)
                                    done.record(receive)
                                    landed.append(done)
                                received_bytes += size
                                p2p_round_used = True
                            continue
                        known = peer in self._recv_ring if self._hot else key in self._recv_host
                        if self._header_due(self._heard, peer, schema, bool(size) and not known):
                            waited = time.perf_counter()
                            their_generation, their_digest, their_size, fd = self._recv_header(peer)
                            header_wait += time.perf_counter() - waited
                            headers_received += 1
                            if fd is not None:
                                if known:
                                    os.close(fd)
                                    raise SameHostTransportError(f"rank {peer} sent a second buffer for one schema")
                                share = _Shared(xp, fd, _RING_SLOTS * self._hot if self._hot else their_size)
                                share.close_fd()
                                if self._hot:
                                    self._recv_ring[peer] = _HotRing(share, self._hot)
                                else:
                                    self._recv_host[key] = share
                            if (their_generation, their_digest, their_size) != (generation, digest, size):
                                raise SameHostTransportError(
                                    f"round {generation} rank {self.rank} and rank {peer} disagree on the round, tag "
                                    f"or field schema (tag {tag!r}; {their_size} bytes against {size})")
                        if size:
                            host = self._recv_ring.get(peer) if self._hot else self._recv_host.get(key)
                            if host is None:
                                raise SameHostTransportError(f"rank {peer} never shared its buffer for this schema")
                            flags = self._flags[peer]
                            receive = copy
                            if self._recv_streams is not None:
                                # The previous round's unpack of these buffers is the last reader of this packet;
                                # on first use, wait on `produced` to order past any recycled compute-stream block.
                                receive = self._recv_streams[peer]
                                previous = getattr(buffers, "process_unpacked", None)
                                receive.wait_event(produced if previous is None else previous)
                            if self._hot:
                                host.receive(self._driver, xp.cuda.runtime, receive, packet.buffer.data.ptr, size,
                                             flags["ring_ready_in"], flags["ring_consumed_in"])
                            else:
                                self._driver.wait_geq(receive, flags["ready_in"], generation)
                                xp.cuda.runtime.memcpyAsync(packet.buffer.data.ptr, host.address, size,
                                                            xp.cuda.runtime.memcpyHostToDevice, receive.ptr)
                                self._driver.write_value(receive, flags["consumed_in"], generation)
                            if receive is not copy:
                                done = xp.cuda.Event(disable_timing=True)
                                done.record(receive)
                                landed.append(done)
                            received_bytes += size
                    for done in landed:
                        copy.wait_event(done)
                    self._copy_packets(fields, buffers.recv.values(), buffers.recv_batch, scatter=True, stream=copy)
                    owners.extend((buffers.recv_batch.descriptor, *buffers.recv_batch.owners))
                    unpacked = xp.cuda.Event(disable_timing=not self.measure_gpu)
                    unpacked.record(copy)
                    if self._recv_streams is not None:
                        buffers.process_unpacked = unpacked
                # The round's entry (reserved before the first enqueue) now waits on the unpack event; owners and
                # live fields stay referenced through interior_work, so a callback exception cannot free them (M7).
                retained_entry[0] = unpacked
                retained_entry[4] = tuple(copied)
                if interior_work is not None:
                    # Pack is ordered before the caller's work; the unpack runs on the copy stream.
                    interior_work()
                if open_fences is not None:
                    open_fences.append(self._later_fence(stream, unpacked, tag, retained_entry, receive_start))
                    fence_now = False
                else:
                    fence_now = True
                timing = None
                if self.measure_gpu and fence_now:
                    wait_start = xp.cuda.Event()
                    wait_start.record(stream)
                if fence_now:
                    stream.wait_event(unpacked)
                if self.measure_gpu and fence_now:
                    wait_end = xp.cuda.Event()
                    wait_end.record(stream)
                    timing = (str(tag).split(":", 1)[0], receive_start, unpacked, wait_start, wait_end)
                # Descriptors and packet buffers stay referenced until both unpack and local staging have completed;
                # the fields only when the fence does not order their reuse (fields_released_after_fence).
                if self.release_fields_after_fence and fence_now:
                    retained_entry[2] = ()
                retained_entry[3] = timing
                with self._stats_lock:
                    self.stats["rounds"] += 1
                    self.stats["bytes"] += sent
                    self.stats["peer_bytes"] += peer_sent
                    self.stats["staged_bytes"] += staged_sent
                    self.stats["p2p_local_stage_bytes"] += local_stage_bytes
                    self.stats["p2p_submission_wait_seconds"] += submission_wait
                    if p2p_round_used:
                        self.stats["p2p_rounds"] += 1
                    if self._p2p is not None:
                        self.stats["p2p_ipc_alloc_bytes"] = self._p2p.ipc_alloc_bytes
                        self.stats["p2p_fallbacks"] = len(self._p2p.fallback_events)
                    self.stats["header_wait_seconds"] += header_wait
                    self.stats["headers_sent"] += headers_sent
                    self.stats["headers_received"] += headers_received
                    self.stats["round_checks"] = self._round_check.comparisons
                    self.stats["seconds"] += time.perf_counter() - started
                self._retire()
            return {"bytes_sent": sent, "bytes_received": received_bytes, "seconds": time.perf_counter() - started}
        except BaseException as exc:
            self.abort(f"rank {self.rank} process halo exchange failed: {exc}")
            if isinstance(exc, SameHostTransportError):
                raise
            raise self._error from exc

    def _later_fence(self, stream, unpacked, tag, entry, receive_start):
        """The consumer fence of a round queued with ``open_fences``: once, on the stream the round was queued on."""
        done = []

        def fence() -> None:
            if done:
                raise SameHostTransportError(f"the fence of round {tag!r} was placed twice")
            done.append(True)
            self._check_open()
            with self.xp.cuda.Device(self.device):
                if self.measure_gpu:
                    before = self.xp.cuda.Event()
                    before.record(stream)
                stream.wait_event(unpacked)
                if self.measure_gpu:
                    after = self.xp.cuda.Event()
                    after.record(stream)
                    entry[3] = (str(tag).split(":", 1)[0], receive_start, unpacked, before, after)
                if self.release_fields_after_fence:
                    entry[2] = ()

        return fence

    # -- lifecycle -------------------------------------------------------------------------------------------------

    def quiesce_p2p_before_kill(self, reason: Any, *, timeout: float = 1.0) -> bool:
        """Stop new P2P submissions, drain local GPU streams, and close all local P2P imports.

        Returns ``True`` ONLY when no open local IPC imports remain (safe for supervisor
        to stop surviving child exporters). Returns ``False`` if draining or closing
        imports failed, signaling that exporters must not be killed while this context stays live.
        """
        p2p = getattr(self, "_p2p", None)
        if p2p is None:
            return True
        if self._error is None:
            self._error = SameHostTransportError(str(reason))
        p2p.signal_abort()
        for sock in self._sockets.values():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        with self._submit_lock:
            if not p2p.has_any_open_imports():
                return True
            try:
                self.synchronize(timeout=float(timeout))
            except Exception:
                return False
            ok, _err = p2p.close_all_local_imports()
            return bool(ok)

    def abort(self, reason: Any) -> None:
        """Stop this rank's rounds and close its halo links, so neighbours waiting on a header stop too.

        The flag words this rank's card waits on are set to their largest value, so no copy queued on this card
        waits for a peer that has stopped: a later drain or context teardown cannot hang on them.
        For P2P IPC routes, abort signals the distinct CPU abort word and never synthesizes Ready/Consumed.
        """
        if self._error is None:
            self._error = SameHostTransportError(str(reason))
        p2p = getattr(self, "_p2p", None)
        if p2p is not None:
            p2p.signal_abort()
        p2p_active = set(p2p.active_p2p_peers()) if p2p is not None else set()
        shm_peers = {peer for peer, _ in (*getattr(self, "_send_host", ()), *getattr(self, "_recv_host", ()))}
        shm_peers.update(getattr(self, "_send_ring", ()), getattr(self, "_recv_ring", ()))
        for peer, flags in self._flags.items():
            if peer in p2p_active and peer not in shm_peers:
                continue
            share = flags["share"]
            for name in ("ready_in", "consumed_out", "ring_ready_in", "ring_consumed_out"):
                if name not in flags["slots"]:
                    continue
                try:
                    struct.pack_into("=I", share.map, _FLAG_SPACING * flags["slots"][name], _RELEASED)
                except (ValueError, TypeError, OSError):
                    pass
        for sock in self._sockets.values():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _release_neighbours(self, *, flags_names: Sequence[str] = ("ready_out", "consumed_in")) -> None:
        for flags in self._flags.values():
            share = flags["share"]
            for name in (*flags_names, *("ring_" + name for name in flags_names)):
                if name in flags["slots"]:
                    struct.pack_into("=I", share.map, _FLAG_SPACING * flags["slots"][name], _RELEASED)

    def _wait_stream_bounded(self, stream: Any, deadline: float, label: str) -> None:
        event = self.xp.cuda.Event(disable_timing=True)
        event.record(stream)
        while not event.done:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise SameHostTransportError(f"rank {self.rank}: timed out draining {label}")
            time.sleep(min(0.005, rem))

    def synchronize(self, *, timeout: float | None = None) -> None:
        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        with self.xp.cuda.Device(self.device):
            streams: list[tuple[str, Any]] = [("copy", self._copy_stream)]
            for peer, staging in self._stage_streams.items():
                streams.append((f"stage-{peer}", staging))
            for peer, receive in (getattr(self, "_recv_streams", None) or {}).items():
                streams.append((f"recv-{peer}", receive))
            if deadline is None:
                for _label, st in streams:
                    st.synchronize()
            else:
                for label, st in streams:
                    self._wait_stream_bounded(st, deadline, label)
            if self.measure_gpu and self._error is None:
                # Drain only: the last rounds' compute-stream wait events, so their timings are kept.
                for entry in self._retained:
                    if entry[3] is not None:
                        if deadline is None:
                            entry[3][4].synchronize()
                        else:
                            while not entry[3][4].done:
                                rem = deadline - time.monotonic()
                                if rem <= 0.0:
                                    raise SameHostTransportError(f"rank {self.rank}: timed out draining timing event")
                                time.sleep(min(0.005, rem))
                        self._record_timing(entry[3])
        self._retained.clear()

    def close(self, *, timeout: float | None = None) -> None:
        p2p = getattr(self, "_p2p", None)
        if self._closed:
            if p2p is not None:
                p2p.collective_close(
                    self._sockets, self._round_check.round, self._round_check.chain,
                    drain_fn=lambda rem: self.synchronize(timeout=rem),
                    timeout=(self.timeout if timeout is None else float(timeout)),
                    aborted=(self._error is not None),
                )
            return
        close_error: BaseException | None = None
        drained = False
        try:
            if p2p is not None:
                eff_timeout = self.timeout if timeout is None else float(timeout)
                # Publish final round in shared memory BEFORE collective_close so any neighbour
                # that queued an extra round fails fast on RoundCheck instead of waiting out timeout.
                if self._error is None:
                    self._round_check.finish()
                    # If any schema used SHM fallback, drain SHM staging streams before releasing
                    # ready_out, and drain SHM receive streams before releasing consumed_in (never
                    # releasing consumed_in while an H2D read is still pending!).
                    if self._send_host or self._recv_host or self._send_ring or self._recv_ring:
                        try:
                            shm_deadline = time.monotonic() + min(eff_timeout, 5.0)
                            with self.xp.cuda.Device(self.device):
                                if self._send_host or self._send_ring:
                                    for peer in sorted({p for p, _ in self._send_host} | set(self._send_ring)):
                                        if peer in self._stage_streams:
                                            self._wait_stream_bounded(self._stage_streams[peer], shm_deadline, f"shm-stage-{peer}")
                                    self._release_neighbours(flags_names=("ready_out",))
                                if self._recv_host or self._recv_ring:
                                    self._wait_stream_bounded(self._copy_stream, shm_deadline, "shm-copy")
                                    for peer in sorted({p for p, _ in self._recv_host} | set(self._recv_ring)):
                                        if self._recv_streams is not None and peer in self._recv_streams:
                                            self._wait_stream_bounded(self._recv_streams[peer], shm_deadline, f"shm-recv-{peer}")
                                    self._release_neighbours(flags_names=("consumed_in",))
                        except BaseException as shm_err:
                            close_error = shm_err
                            if self._error is None:
                                self._error = SameHostTransportError(str(shm_err))
                try:
                    p2p.collective_close(
                        self._sockets,
                        self._round_check.round,
                        self._round_check.chain,
                        drain_fn=lambda rem: self.synchronize(timeout=rem),
                        timeout=eff_timeout,
                        aborted=(self._error is not None),
                    )
                except BaseException as err:
                    if close_error is None:
                        close_error = err
                    else:
                        BaseException.add_note(close_error, f"collective_close also failed: {err}")
                    if self._error is None:
                        self._error = SameHostTransportError(str(err))
            if self._error is None:
                self.synchronize(timeout=timeout)
                drained = True
                # This rank's rounds are all on the shared buffers and its flags are final.  Publish the final
                # round, then release the flags the neighbours' cards wait on (every round this rank served is
                # already below them), so a neighbour that queued more rounds than this rank reaches its own close
                # and stops there with the disagreement named, instead of hanging its card on a flag.
                self._round_check.finish()
                self._release_neighbours()
                self._round_check.close()
                self.stats["round_checks"] = self._round_check.comparisons
            else:
                # On error, abort() has already released local wait flags.  Releasing the neighbours' flags and
                # draining are separate steps: a failure to release them must not skip the drain (M7), and the
                # shared host memory is unregistered below only once every transport stream has drained.
                # The transport already failed with its own error, so these are recorded, not raised over it.
                try:
                    self._release_neighbours()
                except Exception as release_err:
                    self.stats["close_release_error"] = repr(release_err)
                try:
                    self.synchronize(timeout=timeout)
                    drained = True
                except Exception as drain_err:
                    self.stats["close_drain_error"] = repr(drain_err)
        finally:
            self._closed = True
            shares = (*self._send_host.values(), *self._recv_host.values(),
                      *(ring.share for ring in (*self._send_ring.values(), *self._recv_ring.values())),
                      *(flags["share"] for flags in self._flags.values()))
            if drained:
                for share in shares:
                    share.release()
            else:
                # A copy or flag wait may still be queued against these pages: leave them registered and mapped
                # (the process's context teardown reclaims them) rather than unregister under in-flight DMA (M7).
                self.stats["undrained_shares_kept"] = len(shares)
            for sock in self._sockets.values():
                try:
                    sock.close()
                except OSError:
                    pass
        if close_error is not None:
            raise close_error

    def transport_report(self) -> list[dict[str, Any]]:
        p2p = getattr(self, "_p2p", None)
        if p2p is None:
            return [{"source_device": self.device, "destination_rank": peer,
                     "actual": "shared host memory between processes", "host_legs": 2}
                    for peer in sorted(self._sockets)]
        rows = []
        for peer in sorted(self._sockets):
            st = p2p.peers.get(peer)
            capable = bool(st is not None and st.p2p_capable)
            peer_routes = [r for (rp, _s), r in p2p.routes.items() if rp == peer]
            n_p2p = sum(1 for r in peer_routes if r.mode == "p2p")
            n_shm = sum(1 for r in peer_routes if r.mode == "shm")
            if capable and n_p2p > 0 and n_shm == 0:
                actual = "gpu-direct P2P IPC (PIX)"
                host_legs = 0
            elif capable and n_p2p == 0 and n_shm == 0:
                actual = "p2p-capable (no schemas committed)"
                host_legs = 0
            elif n_p2p > 0 and n_shm > 0:
                actual = "mixed P2P IPC + shared host fallback"
                host_legs = 2
            else:
                actual = "shared host memory between processes"
                host_legs = 2
            rows.append({
                "source_rank": self.rank,
                "destination_rank": peer,
                "source_device": self.device,
                "source_uuid": p2p.own_uuid,
                "destination_uuid": st.peer_uuid if st is not None else p2p.peer_uuids.get(peer, ""),
                "peer_capable": capable,
                "schema_modes": {"p2p": n_p2p, "shm": n_shm},
                "actual": actual,
                "host_legs": host_legs,
                "reason": st.reason if st is not None else p2p.peer_reasons.get(peer, "not-negotiated"),
            })
        return rows

    def receipt(self) -> dict[str, Any]:
        with self._stats_lock:
            p2p = getattr(self, "_p2p", None)
            has_p2p = p2p is not None and bool(p2p.active_p2p_peers())
            out = {
                "transport_version": "partition-process-transport-v841/1",
                "rank": self.rank, "ranks": self.n_ranks, "device": self.device,
                "neighbours": sorted(self._sockets),
                "timeout_seconds": self.timeout,
                "descriptor_cache_size": self.descriptor_cache_size,
                "pack_unpack": "all-peer byte kernels (SameHostTransport's); overlapping field storage retains serial peer scatter",
                "routes": self.transport_report(), "stats": dict(self.stats),
                "gpu_step_timings": {step: dict(row) for step, row in self.gpu_step_timings.items()},
                "gpu_timing": _timing_summary(self.gpu_step_timings) if self.measure_gpu else None,
                "gpu_timing_law": "this rank only: receive = neighbour ready-flag wait + host-to-device copy + "
                                  "unpack on the copy stream; wait = compute stream stalled on the unpack after the "
                                  "interior work (exposed halo stall); seconds summed per step label",
                "aborted": self._error is not None,
                "completion": ("mixed GPU-Direct P2P IPC events (PIX) + shared-host flags (non-PIX)" if has_p2p else
                               "GPU-side flags in shared host memory (cuStreamWriteValue32/cuStreamWaitValue32); "
                               "no host thread waits for a card"),
                "headers": "socket header per link only in a field schema's first round (round, digest, size, fd)",
                "round_check": "every round: running chain digest of tag and field schema in each pair's flag page; "
                               "the end that reaches a round second compares; final rounds compared at close",
                "seconds_law": "host enqueue time including first-round header waits; GPU completion is ordered on the "
                               "card",
            }
            if p2p is not None:
                out["p2p_ipc"] = {
                    "enabled": True,
                    "protocol_version": p2p.wire.version,
                    "active_peers": p2p.active_p2p_peers(),
                    "ipc_alloc_bytes": p2p.ipc_alloc_bytes,
                    "fallbacks": list(p2p.fallback_events),
                }
            return out


def _timing_summary(rows: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    waits = sorted(float(row["wait_seconds"]) for row in rows.values())
    receives = sorted(float(row["receive_seconds"]) for row in rows.values())
    middle = len(waits) // 2
    return {
        "steps": len(waits), "rounds": sum(int(row["rounds"]) for row in rows.values()),
        "exposed_wait_seconds": sum(waits), "receive_seconds": sum(receives),
        "median_step_exposed_wait_seconds": waits[middle] if waits else None,
        "median_step_receive_seconds": receives[middle] if receives else None,
    }


def _memfd(name: str, size: int) -> int:
    from .rank_processes import memfd
    return memfd(name, size)


def _byte_copy_source() -> str:
    from . import partition_samehost_transport_v841 as base
    return base._BYTE_COPY


def _word_copy_source() -> str:
    from . import partition_samehost_transport_v841 as base
    return base._WORD_COPY_2D


def _ptr_byte_copy_source() -> str:
    from . import partition_samehost_transport_v841 as base
    return base._BYTE_COPY_PTR


def _ptr_word_copy_source() -> str:
    from . import partition_samehost_transport_v841 as base
    return base._WORD_COPY_ND_PTR



def _serial_peer_copy_source() -> str:
    from . import partition_samehost_transport_v841 as base
    return base._BYTE_COPY_SERIAL_PEER
