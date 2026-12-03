"""Rank frames (history captures, boundary collections) from rank processes to rank 0, off the forecast thread.

THE COST THIS REMOVES (16 ranks on two 8-card hosts, 15 km x1.2621442, 127 levels, tempo_edmf, 2026-11-26): each
history capture held the forecast thread 24.5 s (f000) and 32.8 s (f003) against 2.3 s on 8 cards of one host.  A
rank process replied to ``capture`` with its whole frame on its control link; rank 0 read the replies one rank after
another, the other host's 8 ranks (18.9 GB) over plain TCP into fresh ``bytearray`` objects, and only then let the
forecast step.  The boundary fingerprints did the same with every rank's whole restart state (about 123 GB at this
shape, in band as pickled ``bytes``): 418.69 s on the forecast thread for two boundaries.

What happens now:

* A rank process downloads its frame into a :class:`HostPool` lease: shared memory (``memfd``) segments kept for the
  whole run and registered with CUDA as pinned memory once, so a frame is not allocated afresh field by field.
* Its control reply is only the frame's description (:class:`FrameAck`); the forecast thread waits for every rank's
  download to finish, not for the words to move.
* Same host: rank 0 maps the rank's segments once (their descriptors pass once on the rank's data link) and reads the
  words in place.  No copy into a message, no copy out of one.  When rank 0 has dropped every view of a frame, it
  sends the lease back.
* Other host: a sender thread in the rank process streams the frame on the rank's own TCP data link, field by field
  in sorted name order, and rank 0 receives every rank on its own thread.  Before the hop each chunk may be byte
  shuffled and compressed with zstd level 1 (lossless: the words that arrive are the words sent).  It is on only when
  the measured codec rate beats the measured link rate by a margin and the measured ratio is worth it; the decision is
  logged with its numbers.
* Rank 0 hands each rank's frame to the coordinator as a :class:`RankFrame`: ``.result()`` is the whole rank dict as
  before, ``.field(name)`` a Future that resolves once that field is on rank 0's host, so assembly can follow the wire.

Values never change: the bytes delivered for a field are the bytes the rank downloaded, every time (tests compare them
word for word, and the gather bench compares every assembled field's SHA-256 with the source frame's).
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import mmap
import os
import pickle
import socket
import struct
import sys
import threading
import time
import weakref

import numpy as np

#: Small arrays share segments of this size; a larger array gets a segment of its own (rounded to 2 MiB), so the same
#: field sizes find the same free segments frame after frame and the pool stops growing after the frames in flight.
SEGMENT_BYTES = 64 << 20
_ROUND = 2 << 20
_ALIGN = 4096
#: Bytes per wire chunk (each is shuffled and compressed on its own, so chunks of one field run side by side).
CHUNK_BYTES = 8 << 20
#: How much faster than the link the codec must be, and how much smaller its output, before compression is used.
CODEC_MARGIN = 1.15
CODEC_RATIO_LIMIT = 0.85
#: Bytes the codec must have seen (one probe chunk a field) before the rule decides.
CODEC_SAMPLE_BYTES = 32 << 20
_HEAD = struct.Struct("!I")
_WIRE = struct.Struct("!Q")


def _log(text: str) -> None:
    print(f"woof hex: {text}", file=sys.stderr, flush=True)


def _aligned(size: int, align: int = _ALIGN) -> int:
    return -(-int(size) // align) * align


class FrameTransportError(RuntimeError):
    """A rank's frame could not be delivered; the message names the rank, the frame and the field."""


# ---------------------------------------------------------------------------------------------------------------
# Shared host memory
# ---------------------------------------------------------------------------------------------------------------

class Segment:
    """One shared-memory segment (memfd), mapped in this process; ``fd`` stays open where it must be passed on."""

    def __init__(self, ident: int, nbytes: int, *, fd: int | None = None, populate: bool = False):
        from .rank_processes import memfd
        self.ident = int(ident)
        self.nbytes = int(nbytes)
        self.fd = memfd(f"hex-frame-{self.ident}", self.nbytes) if fd is None else int(fd)
        flags = mmap.MAP_SHARED | (getattr(mmap, "MAP_POPULATE", 0) if populate else 0)
        try:
            self.map = mmap.mmap(self.fd, self.nbytes, flags, mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(self.fd)
            raise
        probe = np.frombuffer(self.map, dtype=np.uint8, count=1)
        self.address = int(probe.ctypes.data)
        del probe
        self.registered = False

    def view(self, offset: int, dtype, shape, strides=None, *, base=None) -> np.ndarray:
        """An array over this segment's bytes (``base``: the buffer object that owns the view, default the map)."""
        dtype = np.dtype(dtype)
        return np.ndarray(tuple(int(v) for v in shape), dtype=dtype, buffer=self.map if base is None else base,
                          offset=int(offset), strides=None if strides is None else tuple(int(v) for v in strides))

    def close_fd(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1


class HostPool:
    """Reusable shared host memory for one process's rank frames.

    Segments are created on demand and never returned to the system during the run; a lease takes free segments
    (an exact size first) and gives them back when released.  ``register(address, nbytes)`` pins a new segment for
    the card's copy engine once; ``on_segment(segment)`` tells the receiving side about it (same-host ranks pass the
    descriptor on their data link).
    """

    def __init__(self, *, name: str = "rank", register=None, on_segment=None):
        self.name = name
        self.register = register
        self.on_segment = on_segment
        self._condition = threading.Condition()
        self._segments: dict[int, Segment] = {}
        self._free: dict[int, Segment] = {}
        self._next_segment = 1
        self._next_lease = 1
        self.leases_out: dict[int, "Lease"] = {}
        self.peak_bytes = 0
        self.register_failures = 0
        self.register_seconds = 0.0
        self._announced = 0

    @property
    def bytes(self) -> int:
        return sum(segment.nbytes for segment in self._segments.values())

    def take(self, nbytes: int) -> Segment:
        want = max(SEGMENT_BYTES, _aligned(nbytes, _ROUND))
        with self._condition:
            exact = [s for s in self._free.values() if s.nbytes == want]
            fits = exact or sorted((s for s in self._free.values() if want <= s.nbytes <= 2 * want),
                                   key=lambda s: s.nbytes)
            if fits:
                segment = fits[0]
                del self._free[segment.ident]
                return segment
            ident = self._next_segment
            self._next_segment += 1
        segment = Segment(ident, want)
        if self.register is not None:
            began = time.perf_counter()
            try:
                segment.registered = bool(self.register(segment.address, segment.nbytes))
            except Exception as error:   # pinned registration is speed only; the words are the same without it
                self.register_failures += 1
                if self.register_failures == 1:
                    _log(f"{self.name} frame pool: pinned registration of a {want / 2**20:.0f} MiB segment failed "
                         f"({type(error).__name__}: {error}); its frames download through pageable memory")
            self.register_seconds += time.perf_counter() - began
        with self._condition:
            self._segments[ident] = segment
            total = self.bytes
            self.peak_bytes = max(self.peak_bytes, total)
        if self.on_segment is not None:
            self.on_segment(segment)
        return segment

    def give(self, segment: Segment) -> None:
        with self._condition:
            if segment.ident in self._segments:
                self._free[segment.ident] = segment
            self._condition.notify_all()

    def lease(self, kind: str) -> "Lease":
        with self._condition:
            ident = self._next_lease
            self._next_lease += 1
        lease = Lease(self, ident, kind)
        with self._condition:
            self.leases_out[ident] = lease
            held = len(self.leases_out)
        if held > self._announced and held > 3:
            # Not an error: rank 0 still holds older frames (the writer is behind).  Memory grows by one frame.
            self._announced = held
            _log(f"{self.name} frame pool holds {held} frames ({self.bytes / 2**30:.1f} GiB); rank 0 has not yet "
                 "returned the older ones")
        return lease

    def returned(self, lease_ident: int) -> None:
        with self._condition:
            lease = self.leases_out.pop(int(lease_ident), None)
        if lease is not None:
            lease._give_back()

    def segment(self, ident: int) -> Segment:
        return self._segments[int(ident)]

    def receipt(self) -> dict:
        return dict(segments=len(self._segments), bytes=self.bytes, peak_bytes=self.peak_bytes,
                    leases_out=len(self.leases_out), registered=sum(s.registered for s in self._segments.values()),
                    register_failures=self.register_failures, register_seconds=round(self.register_seconds, 3))


class Lease:
    """One frame's arrays in a pool: bump allocation inside shared segments, given back once at the end."""

    def __init__(self, pool: HostPool, ident: int, kind: str):
        self.pool, self.ident, self.kind = pool, int(ident), str(kind)
        self.segments: list[Segment] = []
        self._open: Segment | None = None
        self._used = 0
        self._given = False
        self.nbytes = 0

    def array(self, shape, dtype) -> np.ndarray:
        dtype = np.dtype(dtype)
        shape = tuple(int(v) for v in shape)
        nbytes = int(math.prod(shape)) * dtype.itemsize
        self.nbytes += nbytes
        if nbytes >= SEGMENT_BYTES // 2:
            segment = self.pool.take(nbytes)
            self.segments.append(segment)
            return segment.view(0, dtype, shape)
        offset = _aligned(self._used, 64)
        if self._open is None or offset + nbytes > self._open.nbytes:
            self._open = self.pool.take(SEGMENT_BYTES)
            self.segments.append(self._open)
            offset = 0
        self._used = offset + max(nbytes, 1)
        return self._open.view(offset, dtype, shape)

    def locate(self, array: np.ndarray):
        """``(segment id, byte offset, dtype, shape, strides)`` of an array inside this lease, or None."""
        if not isinstance(array, np.ndarray) or array.dtype.hasobject:
            return None
        start = int(array.__array_interface__["data"][0])
        for segment in self.segments:
            if segment.address <= start < segment.address + segment.nbytes:
                return (segment.ident, start - segment.address, array.dtype.str, list(array.shape),
                        list(array.strides))
        return None

    def adopt(self, array) -> np.ndarray:
        """``array`` if it already lives in this lease, else a copy of it that does."""
        host = np.asarray(array)
        if self.locate(host) is not None:
            return host
        target = self.array(host.shape, host.dtype)
        target[...] = host
        return target

    def release(self) -> None:
        self.pool.returned(self.ident)

    def _give_back(self) -> None:
        if not self._given:
            self._given = True
            for segment in self.segments:
                self.pool.give(segment)
            self.segments = []
            self._open = None


_SCOPE = threading.local()


class lease_scope:
    """Within this scope, :class:`woof.hex.snapshot_transfer.SnapshotTransfer` downloads into ``lease``."""

    def __init__(self, lease: Lease | None):
        self.lease = lease

    def __enter__(self):
        self._before = getattr(_SCOPE, "lease", None)
        _SCOPE.lease = self.lease
        return self.lease

    def __exit__(self, *exc):
        _SCOPE.lease = self._before
        return False


def current_lease() -> Lease | None:
    return getattr(_SCOPE, "lease", None)


def cuda_register(cp):
    """A ``HostPool.register`` that pins a segment for the card's copies (portable registration, as the halo
    transport's shared flag files are registered: ``partition_process_transport_v841._Shared``), or None.

    ``WOOF_HEX_FRAME_PIN=0`` leaves segments pageable (the words are the same; the copies are slower)."""
    if cp is None or os.environ.get("WOOF_HEX_FRAME_PIN", "1").strip() == "0":
        return None

    def register(address: int, nbytes: int) -> bool:
        if getattr(cp.cuda.runtime, "is_hip", False):
            from woof.hip_runtime import host_register
            host_register(int(address), int(nbytes), 1)
        else:
            cp.cuda.runtime.hostRegister(int(address), int(nbytes), 1)
        return True
    return register


# ---------------------------------------------------------------------------------------------------------------
# The wire codec (between hosts only)
# ---------------------------------------------------------------------------------------------------------------

def zstd_module():
    try:
        from compression import zstd   # Python 3.14 standard library
        return zstd
    except Exception:
        return None


def _shuffle(chunk: np.ndarray, itemsize: int) -> np.ndarray:
    raw = chunk.view(np.uint8).reshape(-1)
    if itemsize <= 1 or raw.size % itemsize:
        return raw
    return np.ascontiguousarray(raw.reshape(-1, itemsize).T)


def _unshuffle(data: bytes, itemsize: int, out: np.ndarray) -> None:
    """Undo :func:`_shuffle` into ``out`` (a 1-D uint8 view of the destination bytes)."""
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size != out.size:
        raise FrameTransportError(f"a wire chunk decoded to {raw.size} bytes, {out.size} expected")
    if itemsize <= 1 or raw.size % itemsize:
        out[...] = raw
    else:
        out.reshape(-1, itemsize)[...] = raw.reshape(itemsize, -1).T


def _byte_chunks(array: np.ndarray, limit: int = CHUNK_BYTES):
    """C-order pieces of ``array`` (contiguous arrays) whose bytes, joined, are ``array.tobytes()``."""
    if array.size == 0:
        return
    if array.flags.c_contiguous:
        flat = array.reshape(-1).view(np.uint8) if array.ndim else array.reshape(1).view(np.uint8)
        step = max(array.dtype.itemsize, limit - limit % array.dtype.itemsize)
        for start in range(0, flat.size, step):
            yield flat[start:start + step]
        return
    if array.ndim <= 1:
        yield np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        return
    row = int(math.prod(array.shape[1:])) * array.dtype.itemsize
    if row > limit:
        for index in range(array.shape[0]):
            yield from _byte_chunks(array[index], limit)
        return
    rows = max(1, limit // max(row, 1))
    for start in range(0, array.shape[0], rows):
        yield np.ascontiguousarray(array[start:start + rows]).reshape(-1).view(np.uint8)


class WireRule:
    """Whether a link's chunks are compressed: measured codec rate against measured link rate, logged on change."""

    def __init__(self, name: str, *, threads: int, mode: str | None = None):
        self.name = name
        self.threads = max(1, int(threads))
        mode = (mode or os.environ.get("WOOF_HEX_WIRE_CODEC") or "auto").strip().lower()
        if mode not in ("auto", "off", "zstd"):
            raise ValueError("WOOF_HEX_WIRE_CODEC must be auto, off or zstd; prevents an unnamed wire format")
        self.zstd = zstd_module()
        if mode != "off" and self.zstd is None:
            if mode == "zstd":
                raise ValueError("WOOF_HEX_WIRE_CODEC=zstd needs Python 3.14's compression.zstd")
            mode = "off"
        self.mode = mode
        self.link_bytes = 0          # bytes and seconds of sends (delivery: includes rank 0's back-pressure)
        self.link_seconds = 0.0
        self.probed = None           # bytes a second of the link probe (an idle link, all ranks at once)
        self.codec_raw = 0
        self.codec_seconds = 0.0
        self.codec_out = 0
        self.on = mode == "zstd"
        self.decided = None
        self.changes = []

    def link_rate(self) -> float | None:
        """The link's rate: the probe's, sent when the link opened (sends during frames include rank 0's
        back-pressure, which would make any link look slow and switch the codec on for nothing)."""
        if self.probed is not None:
            return self.probed
        return self.link_bytes / self.link_seconds if self.link_seconds > 0.05 else None

    def delivered_rate(self) -> float | None:
        return self.link_bytes / self.link_seconds if self.link_seconds > 0.05 else None

    def codec_rate(self) -> float | None:
        """Raw bytes a second the codec pool can take (one-thread rate times threads: the pool's own scaling)."""
        return self.codec_raw / self.codec_seconds * self.threads if self.codec_seconds > 0 else None

    def ratio(self) -> float | None:
        return self.codec_out / self.codec_raw if self.codec_raw else None

    def probe(self, chunk: np.ndarray, itemsize: int) -> None:
        """Measure the codec on one chunk (one thread), so a link that is off can be judged."""
        if self.zstd is None or chunk.size == 0:
            return
        began = time.perf_counter()
        data = self.zstd.compress(_shuffle(chunk, itemsize), level=1)
        self.codec_seconds += time.perf_counter() - began
        self.codec_raw += chunk.size
        self.codec_out += len(data)

    def decide(self) -> bool:
        if self.mode != "auto":
            return self.on
        link, codec, ratio = self.link_rate(), self.codec_rate(), self.ratio()
        if link is None or codec is None or ratio is None or self.codec_raw < CODEC_SAMPLE_BYTES:
            return self.on   # judge on a fair sample (the first field may be all zeros, which says nothing)
        on = codec > CODEC_MARGIN * link and ratio < CODEC_RATIO_LIMIT
        if on != self.decided:
            self.decided = on
            row = dict(on=on, link_mb_s=round(link / 1e6, 1), codec_mb_s=round(codec / 1e6, 1),
                       codec_threads=self.threads, ratio=round(ratio, 3))
            self.changes.append(row)
            _log(f"{self.name} wire: zstd-1 with byte shuffle {'ON' if on else 'off'} (link {link / 1e6:.0f} MB/s, "
                 f"codec {codec / 1e6:.0f} MB/s on {self.threads} threads, ratio {ratio:.2f}; on when the codec "
                 f"beats the link by {CODEC_MARGIN}x and the ratio is under {CODEC_RATIO_LIMIT})")
        self.on = on
        return on

    def receipt(self) -> dict:
        link, codec, ratio = self.link_rate(), self.codec_rate(), self.ratio()
        delivered = self.delivered_rate()
        return dict(mode=self.mode, on=self.on, link_mb_s=None if link is None else round(link / 1e6, 1),
                    delivered_mb_s=None if delivered is None else round(delivered / 1e6, 1),
                    codec_mb_s=None if codec is None else round(codec / 1e6, 1), codec_threads=self.threads,
                    ratio=None if ratio is None else round(ratio, 3), changes=self.changes)


# ---------------------------------------------------------------------------------------------------------------
# Messages on a data link
# ---------------------------------------------------------------------------------------------------------------

def _send_message(sock: socket.socket, message, fds=()) -> None:
    data = pickle.dumps(message, protocol=5)
    head = _HEAD.pack(len(data))
    if fds:
        socket.send_fds(sock, [head + data], list(fds))
    else:
        sock.sendall(head + data)


def _recv_exact(sock: socket.socket, view: memoryview) -> None:
    got = 0
    while got < len(view):
        count = sock.recv_into(view[got:], len(view) - got)
        if count == 0:
            raise ConnectionError("the peer closed its data link")
        got += count


def _recv_message(sock: socket.socket, *, with_fds: bool = False):
    fds: list[int] = []
    head = bytearray(_HEAD.size)
    if with_fds:
        got = 0
        while got < _HEAD.size:
            chunk, received, _flags, _address = socket.recv_fds(sock, _HEAD.size - got, 8)
            fds.extend(received)
            if not chunk:
                raise ConnectionError("the peer closed its data link")
            head[got:got + len(chunk)] = chunk
            got += len(chunk)
    else:
        _recv_exact(sock, memoryview(head))
    (length,) = _HEAD.unpack(head)
    data = bytearray(length)
    if with_fds and not fds:
        got = 0
        while got < length:
            chunk, received, _flags, _address = socket.recv_fds(sock, length - got, 8)
            fds.extend(received)
            if not chunk:
                raise ConnectionError("the peer closed its data link")
            data[got:got + len(chunk)] = chunk
            got += len(chunk)
    else:
        _recv_exact(sock, memoryview(data))
    return pickle.loads(data), fds


# ---------------------------------------------------------------------------------------------------------------
# A rank process's side
# ---------------------------------------------------------------------------------------------------------------

class DataSender:
    """A rank process's end of its data link.

    Same host (``shared``): each new pool segment's descriptor is passed once; rank 0 returns leases on the link.
    Other host: frames queue for a sender thread that streams them field by field; a lease goes back to the pool
    when its last byte is sent.
    """

    def __init__(self, sock: socket.socket, *, rank: int, shared: bool, register=None, codec_threads: int | None = None):
        self.sock = sock
        self.rank = int(rank)
        self.shared = bool(shared)
        self._send_lock = threading.Lock()
        self.pool = HostPool(name=f"rank {self.rank}", register=register,
                             on_segment=self._pass_segment if self.shared else None)
        self.frames = 0
        self.failure = None
        self._queue: deque = deque()
        self._condition = threading.Condition()
        self._closing = False
        self.sent = []
        if codec_threads is None:
            codec_threads = _codec_threads()
        self.rule = None if self.shared else WireRule(f"rank {self.rank}", threads=codec_threads)
        self._codec = None if self.shared else ThreadPoolExecutor(max_workers=max(1, codec_threads),
                                                                 thread_name_prefix="hex-wire-codec")
        target = self._read_returns if self.shared else self._stream
        self._thread = threading.Thread(target=target, name=f"hex-frame-data-{self.rank}", daemon=True)
        self._thread.start()

    # -- same host ---------------------------------------------------------------------------------------------
    def _pass_segment(self, segment: Segment) -> None:
        with self._send_lock:
            _send_message(self.sock, ("segment", segment.ident, segment.nbytes), fds=[segment.fd])
        segment.close_fd()   # rank 0 holds its own descriptor now; the mapping here keeps the memory

    def _read_returns(self) -> None:
        try:
            while True:
                message, fds = _recv_message(self.sock, with_fds=True)
                for fd in fds:
                    os.close(fd)
                if message[0] == "return":
                    for ident in message[1]:
                        self.pool.returned(ident)
                elif message[0] == "close":
                    return
        except (OSError, ConnectionError, EOFError):
            return

    # -- other host --------------------------------------------------------------------------------------------
    def _probe_link(self) -> None:
        """Time ``WOOF_HEX_WIRE_PROBE_MIB`` (default 64) of bytes on the idle link: the link rate the codec rule
        compares with (every rank of a host probes at once, so each measures its share)."""
        nbytes = int(float(os.environ.get("WOOF_HEX_WIRE_PROBE_MIB", "64")) * 2**20)
        if nbytes <= 0 or self.rule.mode != "auto":
            return
        block = memoryview(bytes(min(nbytes, CHUNK_BYTES)))
        _send_message(self.sock, ("probe", nbytes))
        began = time.perf_counter()
        sent = 0
        while sent < nbytes:
            piece = block[: min(len(block), nbytes - sent)]
            self.sock.sendall(piece)
            sent += len(piece)
        reply = bytearray(1)
        _recv_exact(self.sock, memoryview(reply))   # rank 0 has every probe byte
        self.rule.probed = nbytes / max(time.perf_counter() - began, 1e-6)

    def _stream(self) -> None:
        try:
            self._probe_link()
            while True:
                with self._condition:
                    while not self._queue and not self._closing:
                        self._condition.wait()
                    if not self._queue:
                        return
                    item = self._queue[0]
                self._send_frame(*item)
                with self._condition:
                    self._queue.popleft()
                    self._condition.notify_all()
        except BaseException as error:   # the receiving side names the frame; this side only stops
            self.failure = f"{type(error).__name__}: {error}"
            with self._condition:
                for frame in self._queue:
                    frame[1].release()
                self._queue.clear()
                self._condition.notify_all()

    def _send_frame(self, frame_id, lease, names, arrays, kind) -> None:
        began = time.perf_counter()
        raw = wire = 0
        probe = True
        _send_message(self.sock, ("frame", frame_id, kind, list(names)))
        for name in names:
            array = arrays[name]
            itemsize = array.dtype.itemsize
            compress = self.rule.decide() if self.rule is not None else False
            chunks = _byte_chunks(array)
            header = ("field", name, array.dtype.str, list(array.shape), "zstd1-shuffle" if compress else "raw")
            _send_message(self.sock, header)
            if compress:
                zstd = self.rule.zstd

                def encode(chunk, itemsize=itemsize):
                    start = time.perf_counter()
                    data = zstd.compress(_shuffle(chunk, itemsize), level=1)
                    return data, chunk.size, time.perf_counter() - start
                window = deque()
                for chunk in chunks:
                    window.append(self._codec.submit(encode, chunk))
                    if len(window) > 2 * self.rule.threads:
                        wire += self._put(window.popleft().result())
                while window:
                    wire += self._put(window.popleft().result())
            else:
                for chunk in chunks:
                    if (probe or self.rule is not None and self.rule.codec_raw < CODEC_SAMPLE_BYTES)                             and self.rule is not None and self.rule.mode == "auto" and itemsize > 1:
                        # One chunk a frame keeps the codec's measured rate current while it is off.
                        self.rule.probe(chunk, itemsize)
                        probe = False
                    wire += self._put_raw(chunk)
            raw += array.nbytes
            self.sock.sendall(_WIRE.pack(0))   # end of field
            del array
        _send_message(self.sock, ("end", frame_id))
        self.sent.append(dict(frame=frame_id, kind=kind, raw_bytes=raw, wire_bytes=wire,
                              seconds=round(time.perf_counter() - began, 3)))
        del arrays
        lease.release()

    def _put(self, encoded) -> int:
        data, raw, seconds = encoded
        self.rule.codec_raw += raw
        self.rule.codec_seconds += seconds
        self.rule.codec_out += len(data)
        began = time.perf_counter()
        self.sock.sendall(_WIRE.pack(len(data) | (1 << 63)))
        self.sock.sendall(data)
        self.rule.link_bytes += len(data)
        self.rule.link_seconds += time.perf_counter() - began
        return len(data) + _WIRE.size

    def _put_raw(self, chunk: np.ndarray) -> int:
        began = time.perf_counter()
        self.sock.sendall(_WIRE.pack(chunk.size))
        self.sock.sendall(memoryview(chunk))
        if self.rule is not None:
            self.rule.link_bytes += chunk.size
            self.rule.link_seconds += time.perf_counter() - began
        return chunk.size + _WIRE.size

    # -- both --------------------------------------------------------------------------------------------------
    def publish(self, kind: str, arrays: dict, lease: Lease, *, header=None) -> "FrameAck":
        """Describe a downloaded frame for rank 0 and start moving it.  Arrays not in ``lease`` are copied into it."""
        if self.failure is not None:
            raise FrameTransportError(f"rank {self.rank}: data link failed earlier ({self.failure})")
        order = list(arrays)
        held = {name: lease.adopt(value) for name, value in arrays.items()}
        self.frames += 1
        frame_id = self.frames
        if self.shared:
            fields = {name: lease.locate(value) for name, value in held.items()}
            ack = FrameAck(rank=self.rank, frame=frame_id, kind=kind, lease=lease.ident, order=order,
                           shared=True, fields=fields, header=header)
            return ack
        fields = {name: (value.dtype.str, list(value.shape)) for name, value in held.items()}
        names = sorted(held)
        with self._condition:
            self._queue.append((frame_id, lease, names, held, kind))
            self._condition.notify_all()
        return FrameAck(rank=self.rank, frame=frame_id, kind=kind, lease=lease.ident, order=order, shared=False,
                        fields=fields, header=header)

    def close(self, timeout: float = 3600.0) -> None:
        """Send what is queued (another host's frames still streaming), then stop."""
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if not self.shared:
            self._thread.join(timeout)
            if self._codec is not None:
                self._codec.shutdown(wait=False)

    def receipt(self) -> dict:
        return dict(rank=self.rank, transport="shared memory" if self.shared else "tcp", frames=self.frames,
                    pool=self.pool.receipt(), wire=None if self.rule is None else self.rule.receipt(),
                    sent=self.sent[-8:])


def _codec_threads() -> int:
    text = os.environ.get("WOOF_HEX_WIRE_THREADS", "").strip()
    if text:
        value = int(text)
        if value < 1:
            raise ValueError("WOOF_HEX_WIRE_THREADS must be a positive integer")
        return value
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    local = int(os.environ.get("WOOF_HEX_HOST_RANKS", "8") or 8)
    return max(1, min(8, cpus // max(1, local)))


class FrameAck:
    """A rank process's control reply for a frame: what it downloaded and where, not the words themselves."""

    __slots__ = ("rank", "frame", "kind", "lease", "order", "shared", "fields", "header")

    def __init__(self, *, rank, frame, kind, lease, order, shared, fields, header=None):
        self.rank, self.frame, self.kind, self.lease = int(rank), int(frame), str(kind), int(lease)
        self.order, self.shared, self.fields, self.header = list(order), bool(shared), dict(fields), header

    def __reduce__(self):
        return (_ack, (self.rank, self.frame, self.kind, self.lease, self.order, self.shared, self.fields,
                       self.header))

    def nbytes(self) -> int:
        total = 0
        for value in self.fields.values():
            dtype, shape = (value[2], value[3]) if self.shared else value
            total += int(math.prod(shape)) * np.dtype(dtype).itemsize
        return total


def _ack(rank, frame, kind, lease, order, shared, fields, header):
    return FrameAck(rank=rank, frame=frame, kind=kind, lease=lease, order=order, shared=shared, fields=fields,
                    header=header)


# ---------------------------------------------------------------------------------------------------------------
# Rank 0's side
# ---------------------------------------------------------------------------------------------------------------

class _SegmentToken:
    """The buffer object behind rank 0's views of one frame in one segment; its end returns the frame's lease."""

    __slots__ = ("map", "__weakref__")

    def __init__(self, segment_map):
        self.map = segment_map

    def __buffer__(self, flags):
        return memoryview(self.map)


class FieldFuture(Future):
    """A field's Future whose result can be dropped once the field is assembled (so its memory can go)."""

    def drop(self) -> None:
        with self._condition:
            self._result = None


class RankFrame:
    """Rank 0's handle on one rank's frame: ``.result()`` (the whole rank dict) and ``.field(name)`` (a Future)."""

    def __init__(self, ack: FrameAck, receiver: "DataReceiver"):
        self.ack = ack
        self.rank = ack.rank
        self.kind = ack.kind
        self.header = ack.header
        self.order = list(ack.order)
        self._receiver = receiver
        self._futures = {name: FieldFuture() for name in self.order}
        for future in self._futures.values():
            future.set_running_or_notify_cancel()
        self._result = None
        # A boundary is fingerprinted from every block at once, so it is never held to the staging budget (only a
        # history frame, assembled field by field and released, is).
        self.unbounded = ack.kind != "capture"
        self.staged: dict[str, int] = {}
        self.began = time.perf_counter()
        self.finished = None
        self.raw_bytes = ack.nbytes()
        self.wire_bytes = 0
        self.codec = set()
        self.error = None

    @property
    def names(self):
        return list(self.order)

    def meta(self, name: str):
        value = self.ack.fields[name]
        dtype, shape = (value[2], value[3]) if self.ack.shared else value
        return np.dtype(dtype), tuple(shape)

    def field(self, name: str) -> Future:
        if self._result is not None:
            # The rank dict owns the arrays now (result() was called); hand out what it still holds.
            future = Future()
            if name in self._result:
                future.set_result(self._result[name])
            else:
                future.set_exception(KeyError(f"rank {self.rank} field {name} was already consumed"))
            return future
        return self._futures[name]

    def result(self) -> dict:
        """The whole rank dict, in the rank's own order (what a rank process's reply was before).

        The dict owns the arrays from here on (a consuming assembly pops them, and with that the memory goes), so
        the field Futures let go of theirs.
        """
        if self._result is None:
            self.unbounded = True
            self._receiver._wake()
            result = {name: self._futures[name].result() for name in self.order}
            for future in self._futures.values():
                future.drop()
            self._receiver._handed(self)
            self._result = result
        return self._result

    def release(self, name: str) -> None:
        """Rank 0 has assembled ``name``: drop the field's memory here (staging, or the view of the shared slab)."""
        if self._result is not None:
            self._result.pop(name, None)
            return
        future = self._futures.get(name)
        if future is None or not future.done() or future.exception() is not None:
            return
        value = future.result()
        future.drop()
        if value is not None:
            self._receiver._released(self, name, value)

    def fail(self, reason: str) -> None:
        self.error = reason
        for name, future in self._futures.items():
            if not future.done():
                future.set_exception(FrameTransportError(f"rank {self.rank} {self.kind} frame {self.ack.frame} "
                                                         f"field {name}: {reason}"))

    def stats(self) -> dict:
        return dict(rank=self.rank, transport="shared memory" if self.ack.shared else "tcp", kind=self.kind,
                    frame=self.ack.frame, raw_bytes=self.raw_bytes, wire_bytes=self.wire_bytes,
                    seconds=None if self.finished is None else round(self.finished - self.began, 3),
                    codec=sorted(self.codec) or ["none"], error=self.error)


class DataReceiver:
    """Rank 0's end of one rank's data link, served by its own thread."""

    def __init__(self, sock: socket.socket, *, rank: int, shared: bool, on_failure=None, budget: int | None = None,
                 budget_group=None):
        self.sock = sock
        self.rank = int(rank)
        self.shared = bool(shared)
        self.on_failure = on_failure
        self.failure = None
        self._condition = threading.Condition()
        self._segments: dict[int, Segment] = {}
        self._frames: dict[int, RankFrame] = {}
        self._send_lock = threading.Lock()
        self.budget_group = budget_group
        self.staged = 0
        self.peak_staged = 0
        self.history = []
        self._thread = threading.Thread(target=self._serve, name=f"hex-frame-receive-{self.rank}", daemon=True)
        self._thread.start()

    # -- the link ------------------------------------------------------------------------------------------------
    def _serve(self) -> None:
        current = None
        try:
            while True:
                message, fds = _recv_message(self.sock, with_fds=self.shared)
                kind = message[0]
                if kind == "segment":
                    _, ident, nbytes = message
                    if len(fds) != 1:
                        raise FrameTransportError(f"segment {ident} arrived with {len(fds)} descriptors")
                    segment = Segment(ident, nbytes, fd=fds[0], populate=True)
                    segment.close_fd()
                    with self._condition:
                        self._segments[int(ident)] = segment
                        self._condition.notify_all()
                elif kind == "probe":
                    left = int(message[1])
                    sink = bytearray(min(left, CHUNK_BYTES))
                    while left > 0:
                        count = self.sock.recv_into(sink, min(len(sink), left))
                        if count == 0:
                            raise ConnectionError("the peer closed its data link")
                        left -= count
                    self.sock.sendall(b"P")
                elif kind == "frame":
                    _, frame_id, frame_kind, names = message
                    current = self._frame(frame_id, wait=True)
                    for name in names:
                        self._receive_field(current)
                    end, = (self._expect("end"),)
                    if end[1] != frame_id:
                        raise FrameTransportError(f"frame {frame_id} ended as {end[1]}")
                    current.finished = time.perf_counter()
                    self._finished(current)
                    current = None
                else:
                    raise FrameTransportError(f"unexpected data message {kind!r}")
        except BaseException as error:   # the link is gone: every frame not finished fails by name
            reason = f"data link from rank {self.rank} failed ({type(error).__name__}: {error})"
            with self._condition:
                closing = getattr(self, "_closing", False)
            if closing and current is None and isinstance(error, (ConnectionError, OSError, EOFError)):
                return
            self.failure = reason
            with self._condition:
                frames = list(self._frames.values())
                self._condition.notify_all()
            for frame in frames:
                if frame.finished is None:
                    frame.fail(reason)
            if self.on_failure is not None:
                self.on_failure(reason)

    def _expect(self, kind):
        message, _ = _recv_message(self.sock)
        if message[0] != kind:
            raise FrameTransportError(f"expected {kind!r} on the data link, got {message[0]!r}")
        return message

    def _frame(self, frame_id: int, *, wait: bool) -> RankFrame:
        deadline = time.monotonic() + 3600.0
        with self._condition:
            while frame_id not in self._frames:
                if self.failure is not None or time.monotonic() > deadline:
                    raise FrameTransportError(f"frame {frame_id} of rank {self.rank} was never announced")
                self._condition.wait(1.0)
            return self._frames[frame_id]

    def _staging(self, frame: RankFrame, name: str, nbytes: int) -> None:
        """Hold a field until it fits this rank's share of the host's staging, unless it is the only field this
        rank holds (so every rank can always deliver the field assembly waits for: fields go in one sorted order)."""
        group = self.budget_group
        with self._condition:
            while (group is not None and not frame.unbounded and self.staged > 0
                   and self.staged + nbytes > group.share(self)):
                self._condition.wait(1.0)
            self.staged += nbytes
            frame.staged[name] = nbytes
            self.peak_staged = max(self.peak_staged, self.staged)
        if group is not None:
            group.add(nbytes)

    def _unstage(self, frame: RankFrame, names) -> None:
        freed = 0
        with self._condition:
            for name in names:
                freed += frame.staged.pop(name, 0)
            self.staged -= freed
            self._condition.notify_all()
        if self.budget_group is not None and freed:
            self.budget_group.add(-freed)

    def _handed(self, frame: RankFrame) -> None:
        """``frame.result()`` handed every field to its caller: it is no longer staging here."""
        self._unstage(frame, list(frame.staged))

    def _receive_field(self, frame: RankFrame) -> None:
        message = self._expect("field")
        _, name, dtype, shape, codec = message
        dtype = np.dtype(dtype)
        nbytes = int(math.prod(shape)) * dtype.itemsize
        self._staging(frame, name, nbytes)
        spare = None if self.budget_group is None or frame.unbounded else self.budget_group.take(shape, dtype)
        out = np.empty(shape, dtype=dtype) if spare is None else spare
        flat = out.reshape(-1).view(np.uint8) if out.ndim else out.reshape(1).view(np.uint8)
        filled = 0
        head = bytearray(_WIRE.size)
        scratch = None
        while True:
            _recv_exact(self.sock, memoryview(head))
            (length,) = _WIRE.unpack(head)
            if length == 0:
                break
            compressed = bool(length >> 63)
            length &= (1 << 63) - 1
            frame.wire_bytes += length + _WIRE.size
            if not compressed:
                if filled + length > flat.size:
                    raise FrameTransportError(f"field {name} overflows its {flat.size} bytes")
                _recv_exact(self.sock, memoryview(flat[filled:filled + length]))
                filled += length
                frame.codec.add("raw")
                continue
            if scratch is None or len(scratch) < length:
                scratch = bytearray(max(length, CHUNK_BYTES))
            _recv_exact(self.sock, memoryview(scratch)[:length])
            data = zstd_module().decompress(memoryview(scratch)[:length])
            if filled + len(data) > flat.size:
                raise FrameTransportError(f"field {name} overflows its {flat.size} bytes")
            _unshuffle(data, dtype.itemsize, flat[filled:filled + len(data)])
            filled += len(data)
            frame.codec.add("zstd1-shuffle")
        if filled != flat.size:
            raise FrameTransportError(f"field {name} carried {filled} of its {flat.size} bytes")
        frame.field(name).set_result(out)

    def _finished(self, frame: RankFrame) -> None:
        """A frame's words are all here: keep its receipt row, not the frame (its arrays belong to the caller)."""
        self.history.append(frame.stats())
        del self.history[:-64]
        with self._condition:
            if self._frames.get(frame.ack.frame) is frame:
                del self._frames[frame.ack.frame]

    def _wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def _released(self, frame: RankFrame, name: str, value) -> None:
        if frame.ack.shared:
            return   # the view dies with its last reference; the lease returns when every view of the frame is gone
        if self.budget_group is not None and sys.getrefcount(value) <= 3:
            # Nothing else holds it (the caller's name, this argument, getrefcount's own): the next field of this
            # shape lands in these pages, already faulted in, instead of fresh ones.
            self.budget_group.give(value)
        self._unstage(frame, [name])

    # -- frames --------------------------------------------------------------------------------------------------
    def frame(self, ack: FrameAck) -> RankFrame:
        """The rank's frame for its control reply ``ack``."""
        if self.failure is not None:
            raise FrameTransportError(self.failure)
        frame = RankFrame(ack, self)
        if ack.shared:
            self._map_frame(frame, ack)   # every field is here already
            return frame
        with self._condition:
            self._frames[ack.frame] = frame   # until its last field arrives (then _finished drops it)
            self._condition.notify_all()
        return frame

    def _map_frame(self, frame: RankFrame, ack: FrameAck) -> None:
        needed = {int(where[0]) for where in ack.fields.values() if where is not None}
        deadline = time.monotonic() + 600.0
        with self._condition:
            while not needed <= set(self._segments):
                if self.failure is not None:
                    raise FrameTransportError(self.failure)
                if time.monotonic() > deadline:
                    raise FrameTransportError(f"rank {self.rank}: segments {sorted(needed - set(self._segments))} "
                                              "of a frame never arrived")
                self._condition.wait(1.0)
            segments = {ident: self._segments[ident] for ident in needed}
        tokens = {ident: _SegmentToken(segment.map) for ident, segment in segments.items()}
        lease, link = ack.lease, weakref.ref(self)
        remaining = [len(tokens)]
        lock = threading.Lock()

        def gone():
            with lock:
                remaining[0] -= 1
                last = remaining[0] == 0
            receiver = link()
            if last and receiver is not None:
                receiver.give_back(lease)
        if not tokens:
            self.give_back(lease)
        for token in tokens.values():
            weakref.finalize(token, gone)
        for name in ack.order:
            ident, offset, dtype, shape, strides = ack.fields[name]
            view = segments[int(ident)].view(offset, dtype, shape, strides, base=tokens[int(ident)])
            frame.field(name).set_result(view)
        del tokens
        frame.finished = time.perf_counter()
        self._finished(frame)

    def give_back(self, lease: int) -> None:
        """Return a rank's lease (rank 0 holds no view of that frame any more)."""
        try:
            with self._send_lock:
                _send_message(self.sock, ("return", [int(lease)]))
        except OSError:
            pass   # the rank has stopped; nothing to return to

    def close(self) -> None:
        with self._condition:
            self._closing = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def receipt(self) -> dict:
        return dict(rank=self.rank, transport="shared memory" if self.shared else "tcp",
                    segments=len(self._segments), segment_bytes=sum(s.nbytes for s in self._segments.values()),
                    peak_staged_bytes=self.peak_staged, frames=self.history[-8:], failure=self.failure)


class StagingGroup:
    """The other host's ranks share one staging budget on rank 0 (``WOOF_HEX_WIRE_STAGING_MIB``, default 1024)."""

    def __init__(self, members: int, budget: int | None = None):
        if budget is None:
            budget = int(float(os.environ.get("WOOF_HEX_WIRE_STAGING_MIB", "1024")) * 2**20)
        self.budget = int(budget)
        self.members = max(1, int(members))
        self.staged = 0
        self.peak = 0
        self._lock = threading.Lock()
        self._spare: dict[tuple, list] = {}
        self.spare_bytes = 0
        self.reused = 0

    def take(self, shape, dtype):
        """A released staging array of this shape (pages already faulted in), or None."""
        key = (tuple(int(v) for v in shape), np.dtype(dtype).str)
        with self._lock:
            spare = self._spare.get(key)
            if not spare:
                return None
            value = spare.pop()
            self.spare_bytes -= value.nbytes
            self.reused += 1
            return value

    def give(self, value) -> None:
        """Keep a released array for reuse while spares stay within the budget (so staging is at most twice it)."""
        with self._lock:
            if self.spare_bytes + value.nbytes > self.budget:
                return
            self._spare.setdefault((tuple(value.shape), value.dtype.str), []).append(value)
            self.spare_bytes += value.nbytes

    def share(self, receiver) -> int:
        return self.budget // self.members

    def add(self, nbytes: int) -> None:
        with self._lock:
            self.staged += int(nbytes)
            self.peak = max(self.peak, self.staged)


class LocalFrame:
    """Rank 0's own frame (a pending pinned download in this process) with the same face as :class:`RankFrame`."""

    def __init__(self, pending, rank: int = 0):
        self.pending = pending
        self.rank = int(rank)
        self._lock = threading.Lock()
        self._arrays = None

    def result(self):
        with self._lock:
            if self._arrays is None:
                self._arrays = self.pending.result()
            return self._arrays

    def field(self, name: str) -> Future:
        future = Future()
        try:
            future.set_result(self.result()[name])
        except BaseException as error:
            future.set_exception(error)
        return future

    def release(self, name: str) -> None:
        if self._arrays is not None:
            self._arrays.pop(name, None)

    @property
    def names(self):
        return list(self.result())


def json_line(kind: str, rows) -> str:
    return json.dumps({"frame_transport": {"kind": kind, "ranks": rows}}, default=str)
