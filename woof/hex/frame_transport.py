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
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
import ctypes
import errno
from fractions import Fraction
import functools
import json
import math
import mmap
import operator
import os
import pickle
import socket
import struct
import sys
import threading
import time
import weakref

import numpy as np

#: Minimum / base segment size; ``HostPool`` sub-allocates arrays inside large shared arenas (growing geometrically up to
#: ``ARENA_MAX_BYTES``) so a rank's entire frame traffic stays within a handful of ``memfd`` descriptors and registrations.
_DEFAULT_SEGMENT_BYTES = 64 << 20
SEGMENT_BYTES = _DEFAULT_SEGMENT_BYTES
#: Maximum size of one auto-grown shared arena (4 GiB by default; override with ``WOOF_HEX_FRAME_ARENA_MAX_MIB``).
ARENA_MAX_BYTES = 4 << 30
_ARENA_GROWTH_FACTOR = 4
_ROUND = 2 << 20
_ALIGN = 4096
#: OSError errnos that represent an expected peer disconnect or local socket shutdown (never EMFILE / ENOMEM / ENOSPC).
_EXPECTED_CLOSE_ERRNOS = frozenset(
    code for code in (
        errno.EBADF,
        errno.ECONNRESET,
        errno.EPIPE,
        errno.ENOTCONN,
        errno.ESHUTDOWN,
        getattr(errno, "ECANCELED", None),
    ) if code is not None
)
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


#: Maximum control message payload length accepted on a data link (64 MiB; prevents corrupt-header OOM).
_MAX_CONTROL_MESSAGE_BYTES = 64 << 20


class _CleanEOF(ConnectionError):
    """Peer closed the data link cleanly at a message boundary (0 bytes read of the next header)."""


def _is_expected_close_error(error: BaseException, *, allow_socket_shutdown: bool = True) -> bool:
    """True only for clean message-boundary EOF or local socket shutdown errnos, NEVER EMFILE, ENOMEM, pickle EOF."""
    if isinstance(error, _CleanEOF):
        return True
    if not allow_socket_shutdown:
        return False
    if isinstance(error, ConnectionError):
        return True
    if isinstance(error, OSError):
        return error.errno in _EXPECTED_CLOSE_ERRNOS
    return False


def _array_byte_span(base_address: int, dtype: np.dtype, shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[int, int]:
    """Lowest and exclusive highest byte address touched by an ndarray view (handles 0-d, empty, and negative strides)."""
    if int(math.prod(shape)) == 0:
        return base_address, base_address
    lo = base_address
    hi = base_address + int(dtype.itemsize)
    for dim, stride in zip(shape, strides):
        span = (int(dim) - 1) * int(stride)
        if span < 0:
            lo += span
        else:
            hi += span
    return lo, hi


def _coalesce_free(intervals: list[tuple[int, int]], offset: int, length: int) -> list[tuple[int, int]]:
    """Insert ``(offset, length)`` into a sorted disjoint list of free intervals and merge adjacent spans.

    Raises ``RuntimeError`` on any strictly overlapping free interval (double-free / corruption guard).
    """
    if length <= 0:
        return list(intervals)
    end = offset + length
    merged: list[tuple[int, int]] = []
    inserted = False
    for cur_off, cur_len in intervals:
        cur_end = cur_off + cur_len
        if cur_end < offset:
            merged.append((cur_off, cur_len))
        elif end < cur_off:
            if not inserted:
                merged.append((offset, end - offset))
                inserted = True
            merged.append((cur_off, cur_len))
        elif cur_end == offset or end == cur_off:
            # Exactly adjacent: coalesce cleanly.
            offset = min(offset, cur_off)
            end = max(end, cur_end)
        else:
            raise RuntimeError(
                f"frame pool invariant violation: overlapping free interval [{offset}, {end}) "
                f"vs existing free [{cur_off}, {cur_end})"
            )
    if not inserted:
        merged.append((offset, end - offset))
    return merged


def _arena_max_bytes() -> int:
    """Maximum auto-grown arena size in bytes (``WOOF_HEX_FRAME_ARENA_MAX_MIB`` or ``ARENA_MAX_BYTES``).

    When ``SEGMENT_BYTES`` has been shrunk below its 64 MiB default (e.g. unit tests) and the env override is unset,
    keep arenas bounded at ``SEGMENT_BYTES`` so test size assumptions remain exact.
    """
    text = os.environ.get("WOOF_HEX_FRAME_ARENA_MAX_MIB", "").strip()
    if text:
        if text.startswith("-") or "/" in text:
            raise ValueError(f"WOOF_HEX_FRAME_ARENA_MAX_MIB must be a positive decimal number, got {text!r}")
        try:
            mib = Fraction(text)
        except ValueError as error:
            raise ValueError(f"WOOF_HEX_FRAME_ARENA_MAX_MIB must be a positive decimal number, got {text!r}") from error
        if mib <= 0 or mib > _MAX_PIN_MIB:
            raise ValueError(f"WOOF_HEX_FRAME_ARENA_MAX_MIB must be a positive finite number <= {_MAX_PIN_MIB}, got {text!r}")
        return max(int(SEGMENT_BYTES), math.floor(mib * (1 << 20)))
    if int(SEGMENT_BYTES) < _DEFAULT_SEGMENT_BYTES:
        return int(SEGMENT_BYTES)
    return max(int(SEGMENT_BYTES), int(ARENA_MAX_BYTES))


class FrameTransportError(RuntimeError):
    """A rank's frame could not be delivered; the message names the rank, the frame and the field."""


# ---------------------------------------------------------------------------------------------------------------
# Shared host memory
# ---------------------------------------------------------------------------------------------------------------

#: Segments that cannot be safely unmapped/unregistered (unconfirmed GPU DMA or failed unregister) are held
#: for the process lifetime so GC never unmaps memory CUDA still treats as registered.
_DMA_RETAINED_SEGMENTS: list["Segment"] = []
_PINNED_RETAINED_SEGMENTS: set["Segment"] = set()
_RETAINED_LOCK = threading.Lock()


class Segment:
    """One shared-memory segment (memfd), mapped in this process; ``fd`` stays open until teardown."""

    def __init__(self, ident: int, nbytes: int, *, fd: int | None = None, populate: bool = False):
        self.fd = -1
        self.map = None
        owned_fd = fd
        try:
            self.ident = int(ident)
            self.nbytes = int(nbytes)
            if owned_fd is None:
                from .rank_processes import memfd
                owned_fd = memfd(f"hex-frame-{self.ident}", self.nbytes)
            else:
                owned_fd = int(owned_fd)
            self.fd = owned_fd
            flags = mmap.MAP_SHARED | (getattr(mmap, "MAP_POPULATE", 0) if populate else 0)
            try:
                self.map = mmap.mmap(self.fd, self.nbytes, flags, mmap.PROT_READ | mmap.PROT_WRITE, trackfd=False)
            except TypeError:   # Python before 3.13: no trackfd parameter
                self.map = mmap.mmap(self.fd, self.nbytes, flags, mmap.PROT_READ | mmap.PROT_WRITE)
            probe = np.frombuffer(self.map, dtype=np.uint8, count=1)
            self.address = int(probe.ctypes.data)
            del probe
        except BaseException:
            if self.map is not None:
                try:
                    self.map.close()
                except Exception:
                    pass
                self.map = None
            close_target = self.fd if self.fd >= 0 else (owned_fd if isinstance(owned_fd, int) and owned_fd >= 0 else -1)
            if close_target >= 0:
                try:
                    os.close(close_target)
                except OSError:
                    pass
            self.fd = -1
            raise
        self.registered = False
        self._pinned_accounted = False
        self.dma_incomplete = False
        self._unannounced = False
        self._closed = False
        self.checkout_token: int | None = None

    def view(self, offset: int, dtype, shape, strides=None, *, base=None) -> np.ndarray:
        """An array over this segment's bytes (``base``: the buffer object that owns the view, default the map)."""
        if self._closed and not isinstance(base, _SegmentToken):
            raise RuntimeError(f"segment {self.ident} is closed")
        buf = self.map if base is None else base
        if buf is None:
            raise RuntimeError(f"segment {self.ident} is closed")
        dtype = np.dtype(dtype)
        return np.ndarray(tuple(int(v) for v in shape), dtype=dtype, buffer=buf,
                          offset=int(offset), strides=None if strides is None else tuple(int(v) for v in strides))

    def close_fd(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1

    def close(self) -> None:
        """Detach this segment's mapping and close its descriptor (callers must unregister pinning first).

        Detaching ``self.map`` immediately unmaps the segment via refcount drop when no live NumPy view or
        ``_SegmentToken`` references it, while keeping live views safe from use-after-unmap until they drop.
        """
        self._closed = True
        self.map = None
        self.close_fd()


_MAX_PIN_MIB = 1 << 40


def _validate_pin_max_bytes(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("pin_max_bytes must be an integer, not bool")
    try:
        nbytes = operator.index(value)
    except TypeError as error:
        raise ValueError(f"pin_max_bytes must be a non-negative integer, got {value!r}") from error
    if nbytes < 0:
        raise ValueError("pin_max_bytes must be non-negative")
    return nbytes


def _pin_max_bytes() -> int | None:
    """Cumulative pinned-byte cap for one rank's :class:`HostPool`, from ``WOOF_HEX_FRAME_PIN_MAX_MIB``.

    Unset or empty means unlimited (preserving existing behavior); ``0`` leaves every segment pageable (same effect
    as ``WOOF_HEX_FRAME_PIN=0``).  Values are parsed with arbitrary-precision exact rational arithmetic and floored
    to bytes so a limit can never be crossed by rounding.
    """
    text = os.environ.get("WOOF_HEX_FRAME_PIN_MAX_MIB", "").strip()
    if not text:
        return None
    if text.startswith("-") or "/" in text:
        raise ValueError(f"WOOF_HEX_FRAME_PIN_MAX_MIB must be a non-negative decimal number, got {text!r}")
    try:
        mib = Fraction(text)
    except ValueError as error:
        raise ValueError(f"WOOF_HEX_FRAME_PIN_MAX_MIB must be a non-negative decimal number, got {text!r}") from error
    if mib < 0 or mib > _MAX_PIN_MIB:
        raise ValueError(f"WOOF_HEX_FRAME_PIN_MAX_MIB must be a non-negative finite number <= {_MAX_PIN_MIB}, got {text!r}")
    return math.floor(mib * (1 << 20))


class SegmentCheckout:
    """Exclusive per-checkout handle returned by :meth:`HostPool.take`.

    Delegates attribute reads/writes to the underlying :class:`Segment` while carrying an
    immutable ``checkout_token`` generation so a stale ``pool.give(old_handle)`` can never
    release a later checkout of the same underlying arena.
    """

    __slots__ = ("_segment", "checkout_token", "_returned")

    def __init__(self, segment: Segment, token: int):
        object.__setattr__(self, "_segment", segment)
        object.__setattr__(self, "checkout_token", int(token))
        object.__setattr__(self, "_returned", False)

    def view(self, *args, **kwargs):
        if object.__getattribute__(self, "_returned"):
            raise RuntimeError(f"segment checkout {self.checkout_token} has already been returned")
        return object.__getattribute__(self, "_segment").view(*args, **kwargs)

    def __hash__(self) -> int:
        return hash(object.__getattribute__(self, "_segment"))

    def __eq__(self, other) -> bool:
        if isinstance(other, Segment):
            return object.__getattribute__(self, "_segment") is other
        if isinstance(other, SegmentCheckout):
            return self is other
        return NotImplemented

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_segment"), name)

    def __setattr__(self, name: str, value) -> None:
        if name in ("_segment", "checkout_token", "_returned"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_segment"), name, value)


class HostPool:
    """Reusable shared host memory for one process's rank frames.

    Segments are created on demand and kept for the run; a lease takes free segments (an exact size first) and gives
    them back when released.  ``register(address, nbytes)`` pins a new segment for the card's copy engine once
    (up to ``pin_max_bytes`` / ``WOOF_HEX_FRAME_PIN_MAX_MIB`` when set); ``unregister(address)`` releases that
    pinning in :meth:`close` strictly before detaching the mapping and closing its descriptor; ``on_segment(segment)``
    tells the receiving side about it (same-host ranks pass the descriptor on their data link).
    """

    def __init__(self, *, name: str = "rank", register=None, unregister=None, on_segment=None,
                 pin_max_bytes: int | None = None):
        if register is not None and unregister is None:
            raise ValueError("HostPool requires an unregister callback whenever register is provided")
        self.name = name
        self.register = register
        self.unregister = unregister
        self.on_segment = on_segment
        self.pin_max_bytes = _pin_max_bytes() if pin_max_bytes is None else _validate_pin_max_bytes(pin_max_bytes)
        self._condition = threading.Condition()
        self._segments: dict[int, Segment] = {}
        self._free: dict[int, Segment] = {}
        self._checked_out: dict[int, tuple[Segment, int]] = {}
        self._checkout_gen = 1
        self._arena_free: dict[int, list[tuple[int, int]]] = {}
        self._next_segment = 1
        self._next_lease = 1
        self.leases_out: dict[int, "Lease"] = {}
        self.peak_bytes = 0
        self.pinned_bytes = 0
        self._reserved_pinned_bytes = 0
        self.peak_pinned_bytes = 0
        self.register_failures = 0
        self.register_seconds = 0.0
        self.register_capped = 0
        self.unregistered = 0
        self.unregister_failures = 0
        self.unregister_skipped_dma = 0
        self.closed = False
        self._in_flight = 0
        self._active_dma = 0
        self._closing_active = False
        self._before_close: dict | None = None
        self._announced = 0

    def __enter__(self) -> "HostPool":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    @property
    def bytes(self) -> int:
        return sum(segment.nbytes for segment in self._segments.values())

    def _teardown_segment(self, segment: Segment) -> bool:
        """Unregister pinning strictly before detaching the mapping and closing the fd.

        Returns True if the segment was fully torn down and can be dropped; returns False if the segment must
        remain retained (unconfirmed GPU DMA or failed ``unregister``).  Retained pinned segments are also rooted
        in ``_PINNED_RETAINED_SEGMENTS`` so dropping the last pool reference never unmaps registered memory.
        """
        if segment.dma_incomplete:
            with self._condition:
                self.unregister_skipped_dma += 1
                first = self.unregister_skipped_dma == 1
            if first:
                try:
                    _log(f"{self.name} frame pool: retaining segment {segment.ident} until process exit because "
                         "GPU DMA completion could not be confirmed")
                except Exception:
                    pass
            return False
        if segment.registered:
            unregister = self.unregister
            if unregister is None:
                with _RETAINED_LOCK:
                    _PINNED_RETAINED_SEGMENTS.add(segment)
                with self._condition:
                    self.unregister_failures += 1
                    first = self.unregister_failures == 1
                if first:
                    try:
                        _log(f"{self.name} frame pool: cannot unregister pinned segment {segment.ident} without "
                             "an unregister callback; retaining segment")
                    except Exception:
                        pass
                return False
            try:
                unregister(segment.address)
            except Exception as error:
                with _RETAINED_LOCK:
                    _PINNED_RETAINED_SEGMENTS.add(segment)
                with self._condition:
                    self.unregister_failures += 1
                    first = self.unregister_failures == 1
                if first:
                    try:
                        _log(f"{self.name} frame pool: pinned unregistration failed "
                             f"({type(error).__name__}: {error}); retaining segment")
                    except Exception:
                        pass
                return False
            except BaseException:
                with _RETAINED_LOCK:
                    _PINNED_RETAINED_SEGMENTS.add(segment)
                raise
            segment.registered = False
            with _RETAINED_LOCK:
                _PINNED_RETAINED_SEGMENTS.discard(segment)
            with self._condition:
                self.unregistered += 1
                if segment._pinned_accounted:
                    segment._pinned_accounted = False
                    self.pinned_bytes = max(0, self.pinned_bytes - segment.nbytes)
        segment.close()
        return True

    def _next_arena_size_locked(self, alloc_size: int) -> int:
        """Choose the byte size of a newly created shared arena (caller holds ``self._condition``)."""
        base = max(int(SEGMENT_BYTES), _ALIGN)
        cap_arena = _arena_max_bytes()
        min_fit = _aligned(alloc_size, _ROUND)
        prev_max = max((s.nbytes for s in self._segments.values() if not s.dma_incomplete and not s._unannounced),
                       default=0)
        if prev_max == 0:
            target = base
        else:
            target = min(cap_arena, max(base, prev_max * _ARENA_GROWTH_FACTOR))
        want = max(target, min_fit)
        # When a pin cap is configured and a page-aligned registerable extent >= alloc_size fits in the
        # remaining pin budget, clamp the new arena to fit inside that budget instead of overshooting.
        # If remaining pin budget is smaller than max(alloc_size, _ALIGN), keep normal pageable arena growth.
        if self.register is not None and self.pin_max_bytes is not None and self.pin_max_bytes > 0:
            rem_pin = self.pin_max_bytes - (self.pinned_bytes + self._reserved_pinned_bytes)
            if alloc_size <= rem_pin < want:
                if rem_pin >= min_fit:
                    clamped = (rem_pin // _ROUND) * _ROUND
                    if clamped >= min_fit:
                        want = clamped
                else:
                    clamped = (rem_pin // _ALIGN) * _ALIGN
                    if clamped >= max(alloc_size, _ALIGN):
                        want = clamped
        return want

    def _create_segment(self, want: int, *, lease_alloc: tuple["Lease", int] | None = None,
                        checkout: bool = False) -> tuple[Segment, int]:
        """Allocate, optionally pin, announce while private, then atomically commit one new ``Segment``.

        No sibling lease can allocate from a newly created arena until BOTH CUDA registration and
        ``on_segment(segment)`` announcement have succeeded. Any failure before commit rolls back cleanly
        (unregistering, detaching, and closing the private segment with zero leaked FDs or pins).
        """
        with self._condition:
            if self.closed:
                raise RuntimeError(f"{self.name} frame pool is closed")
            if lease_alloc is not None and lease_alloc[0]._state != "building":
                raise RuntimeError(f"{self.name} frame pool lease is closed")
            ident = self._next_segment
            self._next_segment += 1
            self._in_flight += 1
        segment = None
        inserted = False
        reserved = False
        try:
            segment = Segment(ident, want)
            register = self.register
            can_pin = False
            first_capped = False
            pinned_before = 0
            cap = None
            if register is not None:
                if self.unregister is None:
                    raise ValueError("HostPool requires an unregister callback whenever register is provided")
                with self._condition:
                    cap = self.pin_max_bytes
                    if cap is None or self.pinned_bytes + self._reserved_pinned_bytes + want <= cap:
                        self._reserved_pinned_bytes += want
                        reserved = True
                        can_pin = True
                    else:
                        self.register_capped += 1
                        first_capped = self.register_capped == 1
                        pinned_before = self.pinned_bytes
                if first_capped:
                    _log(f"{self.name} frame pool: pinned limit {cap / 2**20:.0f} MiB reached "
                         f"({pinned_before / 2**20:.0f} MiB pinned); new {want / 2**20:.0f} MiB segment "
                         "stays pageable")
            if can_pin:
                began = time.perf_counter()
                reg_error = None
                try:
                    segment.registered = bool(register(segment.address, segment.nbytes))
                except Exception as error:   # pinned registration is speed only; the words are the same without it
                    reg_error = error
                except BaseException:
                    # An interrupt may arrive after the C hostRegister call succeeded and before Python returns True.
                    # Conservatively mark registered and root the segment so rollback unregisters rather than unmaps.
                    segment.registered = True
                    with _RETAINED_LOCK:
                        _PINNED_RETAINED_SEGMENTS.add(segment)
                    with self._condition:
                        self._reserved_pinned_bytes = max(0, self._reserved_pinned_bytes - want)
                        reserved = False
                        if not segment._pinned_accounted:
                            segment._pinned_accounted = True
                            self.pinned_bytes += want
                            self.peak_pinned_bytes = max(self.peak_pinned_bytes, self.pinned_bytes)
                    raise
                elapsed = time.perf_counter() - began
                first_failure = False
                with self._condition:
                    self._reserved_pinned_bytes = max(0, self._reserved_pinned_bytes - want)
                    reserved = False
                    self.register_seconds += elapsed
                    if reg_error is not None:
                        self.register_failures += 1
                        first_failure = self.register_failures == 1
                    if segment.registered and not segment._pinned_accounted:
                        segment._pinned_accounted = True
                        self.pinned_bytes += want
                        self.peak_pinned_bytes = max(self.peak_pinned_bytes, self.pinned_bytes)
                if first_failure:
                    _log(f"{self.name} frame pool: pinned registration of a {want / 2**20:.0f} MiB segment failed "
                         f"({type(reg_error).__name__}: {reg_error}); its frames download through pageable memory")
            # Recheck closure and lease liveness BEFORE announcing the FD to the receiver.
            with self._condition:
                if self.closed:
                    raise RuntimeError(f"{self.name} frame pool is closed")
                if lease_alloc is not None and lease_alloc[0]._state != "building":
                    raise RuntimeError(f"{self.name} frame pool lease is closed")
            # Announce the new arena while it is STILL PRIVATE so no sibling can allocate an unannounced arena.
            if self.on_segment is not None:
                self.on_segment(segment)
            # Atomically commit membership, free remainder, and lease ownership together.
            with self._condition:
                if self.closed:
                    raise RuntimeError(f"{self.name} frame pool is closed")
                if checkout:
                    self._segments[ident] = segment
                    self.peak_bytes = max(self.peak_bytes, self.bytes)
                    gen = self._checkout_gen
                    self._checkout_gen += 1
                    segment.checkout_token = gen
                    self._checked_out[ident] = (segment, gen)
                    self._arena_free[ident] = []
                    inserted = True
                    return SegmentCheckout(segment, gen), 0
                if lease_alloc is not None:
                    lease, alloc_size = lease_alloc
                    if lease._state != "building" or lease._return_requested:
                        # Segment was validly announced; return its whole capacity to the free pool cleanly.
                        self._segments[ident] = segment
                        self.peak_bytes = max(self.peak_bytes, self.bytes)
                        self._arena_free[ident] = [(0, want)]
                        self._free[ident] = segment
                        inserted = True
                        raise RuntimeError(f"{self.name} frame pool lease is closed")
                    # Record lease ownership BEFORE marking inserted so any bookkeeping failure rolls back cleanly.
                    lease._record_region(segment, 0, alloc_size)
                    self._segments[ident] = segment
                    self.peak_bytes = max(self.peak_bytes, self.bytes)
                    rem = want - alloc_size
                    self._arena_free[ident] = [(alloc_size, rem)] if rem > 0 else []
                    inserted = True
                else:
                    self._segments[ident] = segment
                    self.peak_bytes = max(self.peak_bytes, self.bytes)
                    self._arena_free[ident] = [(0, want)]
                    self._free[ident] = segment
                    inserted = True
            return segment, 0
        except BaseException:
            if reserved:
                with self._condition:
                    self._reserved_pinned_bytes = max(0, self._reserved_pinned_bytes - want)
            if segment is not None and not inserted:
                segment._closed = True
                with self._condition:
                    self._segments[ident] = segment
                if self._teardown_segment(segment):
                    with self._condition:
                        self._segments.pop(ident, None)
            raise
        finally:
            with self._condition:
                self._in_flight -= 1
                self._condition.notify_all()

    def take(self, nbytes: int) -> SegmentCheckout:
        want = max(SEGMENT_BYTES, _aligned(nbytes, _ROUND))
        with self._condition:
            if self.closed:
                raise RuntimeError(f"{self.name} frame pool is closed")
            exact = [s for s in self._free.values() if s.nbytes == want and not s.dma_incomplete and not s._unannounced]
            fits = exact or sorted(
                (s for s in self._free.values()
                 if want <= s.nbytes <= 2 * want and not s.dma_incomplete and not s._unannounced),
                key=lambda s: s.nbytes,
            )
            if fits:
                segment = fits[0]
                del self._free[segment.ident]
                self._arena_free[segment.ident] = []
                gen = self._checkout_gen
                self._checkout_gen += 1
                segment.checkout_token = gen
                self._checked_out[segment.ident] = (segment, gen)
                return SegmentCheckout(segment, gen)
        handle, _ = self._create_segment(want, checkout=True)
        return handle

    def _alloc_region(self, lease: "Lease", alloc_size: int, align: int) -> tuple[Segment, int]:
        """Sub-allocate an aligned region ``[offset, offset + alloc_size)`` inside a pooled arena."""
        with self._condition:
            if self.closed or lease._state != "building":
                raise RuntimeError(f"{self.name} frame pool is closed")

            def find_fit(candidate_ids):
                best = None   # (waste, ident, idx, off, length, aligned_off)
                for ident in candidate_ids:
                    seg = self._segments.get(ident)
                    if seg is None or seg.dma_incomplete or seg._closed or seg._unannounced:
                        continue
                    free_list = self._arena_free.get(ident)
                    if not free_list:
                        continue
                    for idx, (off, length) in enumerate(free_list):
                        aligned_off = _aligned(off, align)
                        end = aligned_off + alloc_size
                        if end <= off + length:
                            waste = (off + length) - end + (aligned_off - off)
                            cand = (waste, ident, idx, off, length, aligned_off)
                            if best is None or cand < best:
                                best = cand
                return best

            # Prefer arenas already touched by this lease (keeps a frame compact), then best-fit across all arenas.
            chosen = find_fit(lease._segment_ids) if lease._segment_ids else None
            if chosen is None:
                chosen = find_fit(list(self._arena_free.keys()))
            if chosen is not None:
                _, ident, idx, off, length, aligned_off = chosen
                seg = self._segments[ident]
                free_list = self._arena_free[ident]
                replacement = []
                if aligned_off > off:
                    replacement.append((off, aligned_off - off))
                tail_start = aligned_off + alloc_size
                tail_len = (off + length) - tail_start
                if tail_len > 0:
                    replacement.append((tail_start, tail_len))
                # Pre-build the updated free list BEFORE recording ownership so installing it cannot raise MemoryError.
                new_free_list = free_list[:idx] + replacement + free_list[idx + 1:]
                lease._record_region(seg, aligned_off, alloc_size)
                self._arena_free[ident] = new_free_list
                self._free.pop(ident, None)
                return seg, aligned_off
            want = self._next_arena_size_locked(alloc_size)
        return self._create_segment(want, lease_alloc=(lease, alloc_size))

    def _free_regions_locked(self, regions: list[tuple[Segment, int, int]]) -> None:
        """Return carved regions to their arenas (caller holds ``self._condition``)."""
        for segment, offset, size in regions:
            if (not self.closed and not segment.dma_incomplete and not segment._unannounced
                    and self._segments.get(segment.ident) is segment
                    and segment.ident not in self._checked_out):
                updated = _coalesce_free(self._arena_free.get(segment.ident, []), offset, size)
                self._arena_free[segment.ident] = updated
                if updated == [(0, segment.nbytes)]:
                    self._free[segment.ident] = segment
        self._condition.notify_all()

    def _free_regions(self, regions: list[tuple[Segment, int, int]]) -> None:
        with self._condition:
            self._free_regions_locked(regions)

    def _finish_lease_return_locked(self, lease: "Lease") -> None:
        """Recycle a lease's regions once no operations or GPU DMA are still active (caller holds ``self._condition``)."""
        if lease._state in ("returned", "tainted"):
            return
        if lease._dma_pending or lease._active_ops > 0:
            lease._return_requested = True
            return
        lease._state = "returned"
        lease._given = True
        lease._return_requested = False
        self.leases_out.pop(lease.ident, None)
        regions = list(lease._regions)
        lease._regions = []
        lease.segments = []
        lease._segment_ids.clear()
        lease._open = None
        if regions:
            self._free_regions_locked(regions)
        else:
            self._condition.notify_all()

    def _taint_lease(self, lease: "Lease") -> None:
        with self._condition:
            self.leases_out.pop(lease.ident, None)
            if lease._state in ("returned", "tainted"):
                return
            lease._state = "tainted"
            lease._given = True
            lease._return_requested = False
            touched = list(lease.segments)
            other_live_ids: set[int] = set()
            for other in self.leases_out.values():
                other_live_ids.update(other._segment_ids)
            with _RETAINED_LOCK:
                for segment in touched:
                    segment.dma_incomplete = True
                    self._free.pop(segment.ident, None)
                    self._arena_free.pop(segment.ident, None)
                    self._checked_out.pop(segment.ident, None)
                    if segment.ident not in other_live_ids:
                        segment._closed = True
                    _DMA_RETAINED_SEGMENTS.append(segment)
            lease._regions = []
            lease.segments = []
            lease._segment_ids.clear()
            lease._open = None
            self._condition.notify_all()

    def give(self, segment: Segment | SegmentCheckout, *, token: int | None = None) -> None:
        """Return a segment that was exclusively checked out via :meth:`take`.

        Each :meth:`take` returns a distinct :class:`SegmentCheckout` bound to a monotonic
        ``checkout_token`` generation so a stale ``give(old_handle)`` can never release a
        subsequent checkout of the same underlying arena.
        """
        handle: SegmentCheckout | None = None
        if isinstance(segment, SegmentCheckout):
            handle = segment
            raw_seg = object.__getattribute__(handle, "_segment")
            handle_token = object.__getattribute__(handle, "checkout_token")
            if token is not None and token != handle_token:
                return
            eff_token = handle_token
        else:
            raw_seg = segment
            eff_token = token
        with self._condition:
            if handle is not None and object.__getattribute__(handle, "_returned"):
                return
            entry = self._checked_out.get(raw_seg.ident)
            if entry is None:
                return
            checked_seg, gen = entry
            if checked_seg is not raw_seg:
                return
            if eff_token is None or eff_token != gen:
                return
            del self._checked_out[raw_seg.ident]
            raw_seg.checkout_token = None
            if handle is not None:
                object.__setattr__(handle, "_returned", True)
            if (not self.closed and not raw_seg.dma_incomplete and not raw_seg._unannounced
                    and self._segments.get(raw_seg.ident) is raw_seg):
                updated = _coalesce_free(self._arena_free.get(raw_seg.ident, []), 0, raw_seg.nbytes)
                self._arena_free[raw_seg.ident] = updated
                if updated == [(0, raw_seg.nbytes)]:
                    self._free[raw_seg.ident] = raw_seg
            self._condition.notify_all()

    def lease(self, kind: str) -> "Lease":
        with self._condition:
            if self.closed:
                raise RuntimeError(f"{self.name} frame pool is closed")
            ident = self._next_lease
            self._next_lease += 1
        lease = Lease(self, ident, kind)
        with self._condition:
            if self.closed:
                raise RuntimeError(f"{self.name} frame pool is closed")
            self.leases_out[ident] = lease
            held = len(self.leases_out)
        if held > self._announced and held > 3:
            # Not an error: rank 0 still holds older frames (the writer is behind).  Memory grows by one frame.
            self._announced = held
            _log(f"{self.name} frame pool holds {held} frames ({self.bytes / 2**30:.1f} GiB); rank 0 has not yet "
                 "returned the older ones")
        return lease

    def returned(self, lease_ident: int, *, peer: bool = False) -> None:
        """Return a lease to the pool.

        Local returns (``peer=False``, via ``Lease.release()``) apply only while ``building``;
        once publication commits (``published``), only the shared peer return or TCP sender
        completion (``peer=True``) may recycle the lease. Any return arriving while an operation
        or GPU DMA is still active defers recycling until both settle (and never overrides a
        subsequent ``taint()``).
        """
        with self._condition:
            lease = self.leases_out.get(int(lease_ident))
            if lease is None:
                return
            if peer:
                if lease._state != "published":
                    return
            elif lease._state != "building":
                return
            self._finish_lease_return_locked(lease)

    def close(self, timeout: float | None = None) -> bool:
        """Unregister every pinned segment with CUDA/HIP strictly before detaching mappings and closing descriptors.

        Waits for any in-flight allocation/registration/publication, active GPU DMA fence, or concurrent close to
        finish (bounded by ``timeout`` when given).  Returns True if close completed without timing out on active
        users, False if ``timeout`` expired while users were still active.
        """
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            self.closed = True
            while self._in_flight > 0 or self._active_dma > 0 or self._closing_active:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._condition.wait(timeout=remaining)
                else:
                    self._condition.wait()
            if self._before_close is None:
                self._before_close = dict(
                    segments=len(self._segments),
                    bytes=self.bytes,
                    leases_out=len(self.leases_out),
                    registered=sum(s.registered for s in self._segments.values()),
                    pinned_bytes=self.pinned_bytes,
                )
            self._free.clear()
            self._checked_out.clear()
            self._arena_free.clear()
            self.leases_out.clear()
            for segment in self._segments.values():
                segment._closed = True
            if not self._segments:
                self._condition.notify_all()
                return True
            segments = list(self._segments.values())
            self._closing_active = True
        try:
            for segment in segments:
                if self._teardown_segment(segment):
                    with self._condition:
                        self._segments.pop(segment.ident, None)
        finally:
            with self._condition:
                self._closing_active = False
                self._condition.notify_all()
        return True

    def segment(self, ident: int) -> Segment:
        return self._segments[int(ident)]

    def receipt(self) -> dict:
        with self._condition:
            out = dict(segments=len(self._segments), bytes=self.bytes, peak_bytes=self.peak_bytes,
                       leases_out=len(self.leases_out),
                       registered=sum(s.registered for s in self._segments.values()),
                       pinned_bytes=self.pinned_bytes, peak_pinned_bytes=self.peak_pinned_bytes,
                       pin_max_bytes=self.pin_max_bytes, register_capped=self.register_capped,
                       unregistered=self.unregistered, unregister_failures=self.unregister_failures,
                       unregister_skipped_dma=self.unregister_skipped_dma,
                       closed=self.closed, register_failures=self.register_failures,
                       register_seconds=round(self.register_seconds, 3))
            if self._before_close is not None:
                out["before_close"] = dict(self._before_close)
            return out


class Lease:
    """One frame's arrays in a pool: sub-allocated regions inside shared arenas, returned as a batch on release."""

    def __init__(self, pool: HostPool, ident: int, kind: str):
        self.pool, self.ident, self.kind = pool, int(ident), str(kind)
        self.segments: list[Segment] = []
        self._segment_ids: set[int] = set()
        self._regions: list[tuple[Segment, int, int]] = []
        self._open: Segment | None = None
        self._state = "building"      # building -> published -> returned | tainted
        self._given = False
        self._dma_pending = False
        self._active_ops = 0
        self._return_requested = False
        self.nbytes = 0

    def _begin_op(self, *, require_building: bool = True) -> None:
        with self.pool._condition:
            if self.pool.closed or self._state in ("returned", "tainted"):
                raise RuntimeError(f"{self.pool.name} frame pool is closed")
            if require_building and self._state != "building":
                raise RuntimeError(f"{self.pool.name} lease {self.ident} is already {self._state}")
            self._active_ops += 1

    def _end_op(self) -> None:
        with self.pool._condition:
            self._active_ops = max(0, self._active_ops - 1)
            if self._return_requested and self._active_ops == 0 and not self._dma_pending:
                self.pool._finish_lease_return_locked(self)
            else:
                self.pool._condition.notify_all()

    def _record_region(self, segment: Segment, offset: int, alloc_size: int) -> None:
        """Record an allocated region owned by this lease atomically (caller holds ``pool._condition``)."""
        had_seg = segment.ident in self._segment_ids
        prev_regions = len(self._regions)
        prev_segs = len(self.segments)
        prev_open = self._open
        try:
            if not had_seg:
                self._segment_ids.add(segment.ident)
                self.segments.append(segment)
            self._regions.append((segment, int(offset), int(alloc_size)))
            self._open = segment
        except BaseException:
            del self._regions[prev_regions:]
            del self.segments[prev_segs:]
            if not had_seg:
                self._segment_ids.discard(segment.ident)
            self._open = prev_open
            raise

    def array(self, shape, dtype) -> np.ndarray:
        dtype = np.dtype(dtype)
        if dtype.hasobject:
            raise TypeError(f"frame transport does not support object dtype {dtype!r}")
        shape = tuple(operator.index(v) for v in shape)
        if any(v < 0 for v in shape):
            raise ValueError(f"negative dimension in shape {shape!r}")
        nbytes = int(math.prod(shape)) * dtype.itemsize
        align = max(64, int(dtype.alignment))
        alloc_size = _aligned(max(nbytes, 1), align)
        self._begin_op(require_building=True)
        try:
            segment, offset = self.pool._alloc_region(self, alloc_size, align)
            try:
                view = segment.view(offset, dtype, shape)
            except BaseException:
                # Roll back carved region if view construction fails.
                with self.pool._condition:
                    entry = (segment, offset, alloc_size)
                    if entry in self._regions:
                        self._regions.remove(entry)
                        if not any(s.ident == segment.ident for s, _, _ in self._regions):
                            self._segment_ids.discard(segment.ident)
                            self.segments = [s for s in self.segments if s.ident != segment.ident]
                        self.pool._free_regions_locked([entry])
                raise
            self.nbytes += nbytes
            return view
        finally:
            self._end_op()

    def locate(self, array: np.ndarray):
        """``(segment id, byte offset, dtype, shape, strides)`` of an array wholly inside this lease's regions, or None."""
        if not isinstance(array, np.ndarray) or array.dtype.hasobject:
            return None
        with self.pool._condition:
            if self.pool.closed or self._state in ("returned", "tainted"):
                return None
            regions = list(self._regions)
        start = int(array.__array_interface__["data"][0])
        lo, hi = _array_byte_span(start, array.dtype, array.shape, array.strides)
        for segment, offset, size in regions:
            reg_lo = segment.address + offset
            reg_hi = reg_lo + size
            if array.size == 0:
                if reg_lo <= start < reg_hi:
                    return (segment.ident, start - segment.address, array.dtype.str, list(array.shape),
                            list(array.strides))
            elif reg_lo <= lo and hi <= reg_hi:
                return (segment.ident, start - segment.address, array.dtype.str, list(array.shape),
                        list(array.strides))
        return None

    def adopt(self, array) -> np.ndarray:
        """``array`` if it already lives in this lease, else a copy of it that does."""
        host = np.asarray(array)
        if host.dtype.hasobject:
            raise TypeError(f"frame transport does not support object dtype {host.dtype!r}")
        if self.pool.closed or self._state != "building":
            raise RuntimeError(f"{self.pool.name} frame pool is closed")
        if self.locate(host) is not None:
            return host
        target = self.array(host.shape, host.dtype)
        target[...] = host
        return target

    def mark_dma_pending(self) -> None:
        """Atomically record that GPU D2H DMA is queued into this lease; blocks pool.close() until done/tainted."""
        with self.pool._condition:
            if not self._dma_pending:
                self._dma_pending = True
                self.pool._active_dma += 1

    def mark_dma_done(self) -> None:
        """Atomically record that queued GPU D2H DMA into this lease has synchronized cleanly."""
        with self.pool._condition:
            if self._dma_pending:
                self._dma_pending = False
                self.pool._active_dma = max(0, self.pool._active_dma - 1)
                if self._return_requested and self._active_ops == 0:
                    self.pool._finish_lease_return_locked(self)
                else:
                    self.pool._condition.notify_all()

    def release(self) -> None:
        """Request lease return. Defers recycling if GPU DMA is still marked pending so a later taint() wins."""
        self.pool.returned(self.ident, peer=False)

    def taint(self) -> None:
        """Quarantine this lease's arenas when GPU DMA completion cannot be confirmed."""
        self.pool._taint_lease(self)
        self.mark_dma_done()

    def _give_back(self) -> None:
        with self.pool._condition:
            self.pool._finish_lease_return_locked(self)

    def _taint(self) -> None:
        self.pool._taint_lease(self)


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

    ``WOOF_HEX_FRAME_PIN=0`` leaves segments pageable (the words are the same; the copies are slower).
    ``WOOF_HEX_FRAME_PIN_MAX_MIB`` bounds cumulative pinned bytes inside :class:`HostPool` (``0`` leaves all
    segments pageable without invoking ``hostRegister``)."""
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


def cuda_unregister(cp):
    """A ``HostPool.unregister`` pairing :func:`cuda_register`: unpins a segment before detaching its mapping."""
    if cp is None:
        return None

    def unregister(address: int) -> None:
        if getattr(cp.cuda.runtime, "is_hip", False):
            from woof.hip_runtime import host_unregister
            host_unregister(int(address))
        else:
            cp.cuda.runtime.hostUnregister(int(address))
    return unregister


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
    payload = head + data
    if fds:
        sent = socket.send_fds(sock, [payload], list(fds))
        if sent <= 0:
            raise ConnectionError("the peer closed its data link")
        if sent < len(payload):
            sock.sendall(memoryview(payload)[sent:])
    else:
        sock.sendall(payload)


def _recv_exact(sock: socket.socket, view: memoryview, *, clean_eof_at_zero: bool = False) -> None:
    got = 0
    while got < len(view):
        count = sock.recv_into(view[got:], len(view) - got)
        if count == 0:
            if clean_eof_at_zero and got == 0:
                raise _CleanEOF("the peer closed its data link")
            raise FrameTransportError(f"truncated data link read ({got} of {len(view)} bytes before EOF)")
        got += count


def _recv_message(sock: socket.socket, *, with_fds: bool = False):
    fds: list[int] = []
    ctrunc = getattr(socket, "MSG_CTRUNC", 0)
    try:
        head = bytearray(_HEAD.size)
        if with_fds:
            got = 0
            while got < _HEAD.size:
                chunk, received, flags, _address = socket.recv_fds(sock, _HEAD.size - got, 8)
                fds.extend(received)
                if ctrunc and (flags & ctrunc):
                    raise FrameTransportError(
                        f"ancillary descriptor message truncated (MSG_CTRUNC, got {len(received)} fd(s)); "
                        "likely RLIMIT_NOFILE / EMFILE on receiver"
                    )
                if not chunk:
                    if got == 0 and not fds:
                        raise _CleanEOF("the peer closed its data link")
                    raise FrameTransportError(f"truncated message header ({got} of {_HEAD.size} bytes before EOF)")
                head[got:got + len(chunk)] = chunk
                got += len(chunk)
        else:
            _recv_exact(sock, memoryview(head), clean_eof_at_zero=True)
        (length,) = _HEAD.unpack(head)
        if length <= 0 or length > _MAX_CONTROL_MESSAGE_BYTES:
            raise FrameTransportError(f"invalid control message length {length} (limit {_MAX_CONTROL_MESSAGE_BYTES})")
        data = bytearray(length)
        if with_fds and not fds:
            got = 0
            while got < length:
                chunk, received, flags, _address = socket.recv_fds(sock, length - got, 8)
                fds.extend(received)
                if ctrunc and (flags & ctrunc):
                    raise FrameTransportError(
                        f"ancillary descriptor message truncated (MSG_CTRUNC, got {len(received)} fd(s)); "
                        "likely RLIMIT_NOFILE / EMFILE on receiver"
                    )
                if not chunk:
                    raise FrameTransportError(f"truncated message body ({got} of {length} bytes before EOF)")
                data[got:got + len(chunk)] = chunk
                got += len(chunk)
        else:
            _recv_exact(sock, memoryview(data))
        return pickle.loads(data), fds
    except BaseException:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------------------------------------------
# A rank process's side
# ---------------------------------------------------------------------------------------------------------------

class DataSender:
    """A rank process's end of its data link.

    Same host (``shared``): each new pool segment's descriptor is passed once; rank 0 returns leases on the link.
    Other host: frames queue for a sender thread that streams them field by field; a lease goes back to the pool
    when its last byte is sent.
    """

    def __init__(self, sock: socket.socket, *, rank: int, shared: bool, register=None, unregister=None,
                 pin_max_bytes: int | None = None, codec_threads: int | None = None):
        self.sock = sock
        self.rank = int(rank)
        self.shared = bool(shared)
        self._send_lock = threading.Lock()
        self.pool = HostPool(name=f"rank {self.rank}", register=register, unregister=unregister,
                             on_segment=self._pass_segment if self.shared else None,
                             pin_max_bytes=pin_max_bytes)
        self.frames = 0
        self.failure = None
        self._queue: deque = deque()
        self._condition = threading.Condition()
        self._closing = False
        self._peer_closed = False
        self._publishing = 0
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
        try:
            with self._send_lock:
                _send_message(self.sock, ("segment", segment.ident, segment.nbytes), fds=[segment.fd])
        except BaseException as error:
            # A failed/partial send_fds leaves stream framing uncertain: poison sender and shut down the socket.
            with self._condition:
                if self.failure is None:
                    self.failure = f"rank {self.rank}: segment {segment.ident} announcement failed ({type(error).__name__}: {error})"
                self._condition.notify_all()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            raise
        # Keep the sender-owned descriptor until HostPool.close() unregisters pinning and detaches the mapping.

    def _read_returns(self) -> None:
        try:
            while True:
                message, fds = _recv_message(self.sock, with_fds=True)
                for fd in fds:
                    os.close(fd)
                if message[0] == "return":
                    for ident in message[1]:
                        self.pool.returned(ident, peer=True)
                elif message[0] == "close":
                    with self._condition:
                        self._peer_closed = True
                        self._condition.notify_all()
                    return
                else:
                    raise FrameTransportError(f"unexpected return-link message {message[0]!r}")
        except BaseException as error:
            expected_close = _is_expected_close_error(error)
            with self._condition:
                # close() sets a send timeout on this same socket to send ('close',); that puts the descriptor in
                # non-blocking mode, and a recv already waiting here can then return EAGAIN or EINTR. Once close
                # has begun that is the teardown, not a link failure (seen under load: 'BlockingIOError: [Errno 11]').
                if self._closing and isinstance(error, (BlockingIOError, InterruptedError)):
                    expected_close = True
                self._peer_closed = True
                if (not self._closing or not expected_close) and self.failure is None:
                    self.failure = f"rank {self.rank}: shared data link failed ({type(error).__name__}: {error})"
                self._condition.notify_all()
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
            with self._condition:
                if self.failure is None:
                    self.failure = f"{type(error).__name__}: {error}"
                queued = list(self._queue)
                self._queue.clear()
                self._condition.notify_all()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            for frame in queued:
                self.pool.returned(frame[1].ident, peer=True)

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

                encode_cond = threading.Condition()
                encode_cancelled = [False]
                active_encoders = [0]

                def encode(chunk, itemsize=itemsize):
                    with encode_cond:
                        if encode_cancelled[0]:
                            return b"", 0, 0.0
                        active_encoders[0] += 1
                    try:
                        start = time.perf_counter()
                        data = zstd.compress(_shuffle(chunk, itemsize), level=1)
                        return data, chunk.size, time.perf_counter() - start
                    finally:
                        with encode_cond:
                            active_encoders[0] -= 1
                            encode_cond.notify_all()
                window = deque()
                try:
                    for chunk in chunks:
                        window.append(self._codec.submit(encode, chunk))
                        if len(window) > 2 * self.rule.threads:
                            wire += self._put(window.popleft().result())
                    while window:
                        wire += self._put(window.popleft().result())
                except BaseException:
                    # Cancel any queued-but-unstarted chunk (including one whose submit() raised before returning a
                    # Future) and wait for every already-running codec worker to finish BEFORE releasing the lease.
                    with encode_cond:
                        encode_cancelled[0] = True
                    for fut in window:
                        fut.cancel()
                    with encode_cond:
                        while active_encoders[0] > 0:
                            encode_cond.wait()
                    raise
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
        self.pool.returned(lease.ident, peer=True)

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
        with self._condition:
            if self.failure is not None:
                raise FrameTransportError(f"rank {self.rank}: data link failed earlier ({self.failure})")
            if self._closing or self._peer_closed:
                raise FrameTransportError(f"rank {self.rank}: data sender is closing")
            self._publishing += 1
        op_acquired = False
        try:
            lease._begin_op(require_building=True)
            op_acquired = True
            order = list(arrays)
            held = {name: lease.adopt(value) for name, value in arrays.items()}
            if self.shared:
                fields = {name: lease.locate(value) for name, value in held.items()}
                if any(where is None for where in fields.values()):
                    missing = [name for name, where in fields.items() if where is None]
                    raise FrameTransportError(f"rank {self.rank}: fields {missing} did not locate inside lease {lease.ident}")
                with self._condition:
                    if self.failure is not None:
                        raise FrameTransportError(f"rank {self.rank}: data link failed earlier ({self.failure})")
                    if self._closing or self._peer_closed:
                        raise FrameTransportError(f"rank {self.rank}: data sender is closing")
                    frame_id = self.frames + 1
                    ack = FrameAck(rank=self.rank, frame=frame_id, kind=kind, lease=lease.ident, order=order,
                                   shared=True, fields=fields, header=header)
                    with self.pool._condition:
                        if lease._state != "building" or lease._return_requested or lease._dma_pending:
                            raise FrameTransportError(
                                f"rank {self.rank}: lease {lease.ident} cannot be published "
                                f"(state={lease._state}, return_requested={lease._return_requested}, "
                                f"dma_pending={lease._dma_pending})"
                            )
                        lease._state = "published"
                    self.frames = frame_id
                return ack
            fields = {name: (value.dtype.str, list(value.shape)) for name, value in held.items()}
            names = sorted(held)
            with self._condition:
                if self.failure is not None:
                    raise FrameTransportError(f"rank {self.rank}: data link failed earlier ({self.failure})")
                if self._closing or self._peer_closed:
                    raise FrameTransportError(f"rank {self.rank}: data sender is closing")
                frame_id = self.frames + 1
                ack = FrameAck(rank=self.rank, frame=frame_id, kind=kind, lease=lease.ident, order=order,
                               shared=False, fields=fields, header=header)
                entry = (frame_id, lease, names, held, kind)
                with self.pool._condition:
                    if lease._state != "building" or lease._return_requested or lease._dma_pending:
                        raise FrameTransportError(
                            f"rank {self.rank}: lease {lease.ident} cannot be published "
                            f"(state={lease._state}, return_requested={lease._return_requested}, "
                            f"dma_pending={lease._dma_pending})"
                        )
                    self._queue.append(entry)
                    lease._state = "published"
                self.frames = frame_id
                self._condition.notify_all()
            return ack
        finally:
            if op_acquired:
                lease._end_op()
            with self._condition:
                self._publishing -= 1
                self._condition.notify_all()

    def close(self, timeout: float = 3600.0) -> None:
        """Drain queued frames within ``timeout``, stop the data thread, then unregister and close the host pool."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            self._closing = True
            while self._publishing > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if self.failure is None:
                        self.failure = f"rank {self.rank}: data sender timed out waiting for in-flight publish"
                    return
                self._condition.wait(timeout=remaining)
            self._condition.notify_all()
        if not self.shared:
            remaining = max(0.0, deadline - time.monotonic())
            self._thread.join(remaining)
            if self._thread.is_alive():
                with self._condition:
                    if self.failure is None:
                        self.failure = f"rank {self.rank}: data sender timed out draining queued frames"
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                retry_wait = max(0.0, deadline - time.monotonic())
                if retry_wait > 0:
                    self._thread.join(min(1.0, retry_wait))
            if self._codec is not None and not self._thread.is_alive():
                self._codec.shutdown(wait=False, cancel_futures=True)
            if self._thread.is_alive():
                with self._condition:
                    if self.failure is None:
                        self.failure = f"rank {self.rank}: data sender thread did not stop before pool teardown"
                return
        else:
            remaining = max(0.0, deadline - time.monotonic())
            acquired = remaining > 0 and self._send_lock.acquire(timeout=min(remaining, 1.0))
            if acquired:
                try:
                    send_wait = max(0.0, deadline - time.monotonic())
                    if send_wait > 0:
                        prev_timeout = self.sock.gettimeout()
                        try:
                            self.sock.settimeout(min(send_wait, 1.0))
                            _send_message(self.sock, ("close",))
                        except OSError:
                            pass
                        finally:
                            try:
                                self.sock.settimeout(prev_timeout)
                            except OSError:
                                pass
                finally:
                    self._send_lock.release()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            if self._thread is not threading.current_thread():
                self._thread.join(min(max(0.0, deadline - time.monotonic()), 5.0))
            if self._thread.is_alive():
                with self._condition:
                    if self.failure is None:
                        self.failure = f"rank {self.rank}: shared return-reader thread did not stop before pool teardown"
                return
        if not self.pool.close(timeout=max(0.0, deadline - time.monotonic())):
            with self._condition:
                if self.failure is None:
                    self.failure = f"rank {self.rank}: host pool close timed out waiting for active allocations/DMA"

    def receipt(self) -> dict:
        return dict(rank=self.rank, transport="shared memory" if self.shared else "tcp", frames=self.frames,
                    pool=self.pool.receipt(), wire=None if self.rule is None else self.rule.receipt(),
                    sent=self.sent[-8:], failure=self.failure)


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
    """The buffer object behind rank 0's views of one frame in one segment; its end returns the frame's lease.

    A token is a ctypes byte array laid over the segment's mapping, so it hands numpy the segment's bytes through
    the C buffer protocol on every Python this package supports.  The array holds the mapping open while it
    lives, every view of the frame holds the token (it is the view's ``base``), and the lease goes back only when
    the last view drops.

    THE BREAKAGE THIS PREVENTS (0.7.0 on Python 3.11): the token was a plain class with only a ``__buffer__``
    method.  Python reads ``__buffer__`` from 3.12 on (PEP 688), so on 3.11 ``np.ndarray(buffer=token)`` raised
    "a bytes-like object is required" and rank 0 could not map any frame another rank sent through shared memory.
    """

    __slots__ = ()

    def __new__(cls, segment_map):
        return _segment_token_type(len(segment_map)).from_buffer(segment_map)

    def __init__(self, segment_map):
        pass   # the bytes are the mapping itself; ctypes would read the argument as element values


@functools.lru_cache(maxsize=256)
def _segment_token_type(nbytes: int) -> type:
    """The token class for segments of ``nbytes`` (a ctypes array type has a fixed length)."""
    return type("_SegmentToken", (_SegmentToken, ctypes.c_ubyte * int(nbytes)), {"__slots__": ()})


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
        #: Terminal frame completion future: resolved ONLY after end-marker and schema validation succeed.
        self._done: Future = Future()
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

    def done_future(self) -> Future:
        """Terminal frame future settled only after full wire/schema validation (or failed with FrameTransportError)."""
        return self._done

    def abort(self, reason: str) -> None:
        """Abort this frame on the receiver, failing pending field futures and releasing all staging charges."""
        self._receiver.abort_frame(self, reason)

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
        the field Futures let go of theirs.  Requires terminal frame validation (``_done``) to succeed.
        """
        if self._result is None:
            self.unbounded = True
            self._receiver._wake()
            result = {name: self._futures[name].result() for name in self.order}
            # Require terminal frame validation (end marker & schema) before returning whole-frame success.
            self._done.result()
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

    def _complete(self) -> None:
        try:
            self._done.set_result(True)
        except InvalidStateError:
            pass

    def fail(self, reason: str) -> None:
        self.error = reason
        err = FrameTransportError(f"rank {self.rank} {self.kind} frame {self.ack.frame}: {reason}")
        try:
            self._done.set_exception(err)
        except InvalidStateError:
            pass
        for name, future in self._futures.items():
            try:
                future.set_exception(FrameTransportError(f"rank {self.rank} {self.kind} frame {self.ack.frame} "
                                                         f"field {name}: {reason}"))
            except InvalidStateError:
                pass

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
        self._failure_notified = False
        self._condition = threading.Condition()
        self._closing = False
        self._draining = False
        self._peer_closed = False
        self.closed_unfinished = 0
        self._segments: dict[int, Segment] = {}
        self._frames: dict[int, RankFrame] = {}
        self._active_leases: set[int] = set()
        self._send_lock = threading.Lock()
        self.budget_group = budget_group
        self.staged = 0
        self.peak_staged = 0
        self.history = []
        self._return_cond = threading.Condition()
        self._return_queue: deque[int] = deque()
        self._return_stop = False
        self._return_thread: threading.Thread | None = None
        if self.shared:
            self._return_thread = threading.Thread(
                target=self._return_loop, name=f"hex-frame-return-{self.rank}", daemon=True
            )
            self._return_thread.start()
        self._thread = threading.Thread(target=self._serve, name=f"hex-frame-receive-{self.rank}", daemon=True)
        self._thread.start()

    # -- the link ------------------------------------------------------------------------------------------------
    def _record_failure(self, reason: str, *, mark_peer_closed: bool = False) -> bool:
        """Atomically latch ``self.failure`` BEFORE marking ``_peer_closed`` and notify; returns True if callback due."""
        with self._condition:
            if self.failure is None:
                self.failure = reason
            if mark_peer_closed:
                self._peer_closed = True
            should_notify = (not self._failure_notified) and (self.on_failure is not None)
            if should_notify:
                self._failure_notified = True
            reported = self.failure
            self._condition.notify_all()
        if should_notify:
            self.on_failure(reported)
        return should_notify

    def _return_loop(self) -> None:
        """Send batched lease returns off finalizer threads so GC never blocks on socket I/O."""
        while True:
            with self._return_cond:
                while not self._return_queue and not self._return_stop:
                    self._return_cond.wait()
                if not self._return_queue:
                    return
                batch = list(self._return_queue)
                self._return_queue.clear()
            try:
                with self._send_lock:
                    _send_message(self.sock, ("return", batch))
            except BaseException as error:
                with self._return_cond:
                    self._return_stop = True
                    self._return_queue.clear()
                    self._return_cond.notify_all()
                with self._condition:
                    benign = (self._closing or self._draining or self._peer_closed) and _is_expected_close_error(error)
                if not benign:
                    self._record_failure(
                        f"data link to rank {self.rank} failed returning leases {batch} "
                        f"({type(error).__name__}: {error})",
                        mark_peer_closed=True,
                    )
                    try:
                        self.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return

    def abort_frame(self, frame: RankFrame, reason: str) -> None:
        """Abort a single frame on consumer failure: fail pending futures and release all staging charges."""
        with self._condition:
            if self._frames.get(frame.ack.frame) is frame:
                del self._frames[frame.ack.frame]
            self._condition.notify_all()
        frame.fail(reason)
        self._unstage(frame, list(frame.staged))

    def begin_close(self) -> None:
        """Mark that orderly shutdown has begun: an idle EOF from the rank is expected, not a link failure."""
        with self._condition:
            self._draining = True
            self._condition.notify_all()

    def drain(self, timeout: float = 5.0) -> None:
        """Wait up to ``timeout`` for already-transmitted frames (e.g. buffered ``end`` markers) to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while (not self._closing and not self._peer_closed and self.failure is None
                   and any(f.finished is None for f in self._frames.values())):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._condition.wait(timeout=remaining)

    def _fail_frames(self, frames: list[RankFrame], reason: str) -> None:
        for frame in frames:
            frame.fail(reason)
            self._unstage(frame, list(frame.staged))

    def _serve(self) -> None:
        current = None
        try:
            while True:
                message, fds = _recv_message(self.sock, with_fds=self.shared)
                try:
                    kind = message[0]
                    if kind == "segment":
                        _, ident, nbytes = message
                        ident = int(ident)
                        nbytes = int(nbytes)
                        if nbytes <= 0:
                            raise FrameTransportError(f"segment {ident} has invalid size {nbytes}")
                        if len(fds) != 1:
                            raise FrameTransportError(f"segment {ident} arrived with {len(fds)} descriptors")
                        with self._condition:
                            if ident in self._segments:
                                raise FrameTransportError(f"rank {self.rank}: duplicate segment {ident} announced")
                        fd = fds.pop(0)
                        segment = Segment(ident, nbytes, fd=fd, populate=False)
                        segment.close_fd()
                        with self._condition:
                            if self._closing:
                                segment.close()
                                return
                            if ident in self._segments:
                                segment.close()
                                raise FrameTransportError(f"rank {self.rank}: duplicate segment {ident} announced")
                            self._segments[ident] = segment
                            self._condition.notify_all()
                    elif kind == "close":
                        reason = f"rank {self.rank} closed its data link with unfinished frames"
                        notify_reason = None
                        with self._condition:
                            unfinished = [f for f in self._frames.values() if f.finished is None]
                            for f in unfinished:
                                self._frames.pop(f.ack.frame, None)
                            if unfinished and not self._closing and self.failure is None:
                                self.failure = reason
                            self._peer_closed = True
                            if unfinished and not self._closing and not self._failure_notified and self.on_failure is not None:
                                self._failure_notified = True
                                notify_reason = self.failure or reason
                            self._condition.notify_all()
                        if unfinished:
                            self._fail_frames(unfinished, reason)
                            if notify_reason is not None:
                                self.on_failure(notify_reason)
                        return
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
                        if frame_kind != current.kind:
                            raise FrameTransportError(
                                f"frame {frame_id} kind {frame_kind!r} does not match ACK kind {current.kind!r}"
                            )
                        expected_names = sorted(current.order)
                        if list(names) != expected_names:
                            raise FrameTransportError(
                                f"frame {frame_id} wire field list {list(names)!r} does not match ACK {expected_names!r}"
                            )
                        for expected_name in expected_names:
                            self._receive_field(current, expected_name)
                        end, = (self._expect("end"),)
                        if end[1] != frame_id:
                            raise FrameTransportError(f"frame {frame_id} ended as {end[1]}")
                        current.finished = time.perf_counter()
                        current._complete()
                        self._finished(current)
                        current = None
                    else:
                        raise FrameTransportError(f"unexpected data message {kind!r}")
                finally:
                    for fd in fds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
        except BaseException as error:   # the link is gone: every frame not finished fails by name
            reason = f"data link from rank {self.rank} failed ({type(error).__name__}: {error})"
            notify_reason = None
            with self._condition:
                closing = self._closing
                draining = self._draining
                unfinished = [f for f in self._frames.values() if f.finished is None]
                if current is not None and current.finished is None and current not in unfinished:
                    unfinished.append(current)
                for f in unfinished:
                    self._frames.pop(f.ack.frame, None)
                expected_close = _is_expected_close_error(error, allow_socket_shutdown=(closing or draining))
                clean_eof = (closing or draining) and current is None and not unfinished and expected_close
                should_record = not clean_eof and (not closing or not expected_close)
                if should_record and self.failure is None:
                    self.failure = reason
                # Record failure BEFORE setting _peer_closed so any waking waiter sees the root cause first.
                self._peer_closed = True
                if should_record and not self._failure_notified and self.on_failure is not None:
                    self._failure_notified = True
                    notify_reason = self.failure or reason
                self._condition.notify_all()
            if clean_eof:
                return
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._fail_frames(unfinished, reason)
            if notify_reason is not None:
                self.on_failure(notify_reason)

    def _expect(self, kind):
        message, _ = _recv_message(self.sock)
        if message[0] != kind:
            raise FrameTransportError(f"expected {kind!r} on the data link, got {message[0]!r}")
        return message

    def _frame(self, frame_id: int, *, wait: bool) -> RankFrame:
        deadline = time.monotonic() + 3600.0
        with self._condition:
            while frame_id not in self._frames:
                if self.failure is not None:
                    raise FrameTransportError(self.failure)
                if self._closing:
                    raise FrameTransportError(f"data receiver for rank {self.rank} closed while waiting for frame {frame_id}")
                if time.monotonic() > deadline:
                    raise FrameTransportError(f"timed out waiting for frame {frame_id} of rank {self.rank} to be announced")
                self._condition.wait(1.0)
            return self._frames[frame_id]

    def _staging(self, frame: RankFrame, name: str, nbytes: int) -> None:
        """Hold a field until it fits this rank's share of the host's staging, unless it is the only field this
        rank holds (so every rank can always deliver the field assembly waits for: fields go in one sorted order)."""
        group = self.budget_group
        with self._condition:
            while (group is not None and not frame.unbounded and self.staged > 0
                   and self.staged + nbytes > group.share(self)):
                if self.failure is not None:
                    raise FrameTransportError(self.failure)
                if self._closing or frame.ack.frame not in self._frames:
                    raise FrameTransportError(f"data receiver for rank {self.rank} closed while staging {name}")
                self._condition.wait(1.0)
            if self.failure is not None:
                raise FrameTransportError(self.failure)
            if self._closing or frame.ack.frame not in self._frames:
                raise FrameTransportError(f"data receiver for rank {self.rank} closed before charging {name}")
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

    def _receive_field(self, frame: RankFrame, expected_name: str) -> str:
        message = self._expect("field")
        _, name, dtype, shape, codec = message
        if name != expected_name:
            raise FrameTransportError(
                f"frame {frame.ack.frame}: expected field {expected_name!r}, got {name!r}"
            )
        dtype = np.dtype(dtype)
        shape = tuple(operator.index(v) for v in shape)
        if dtype.hasobject or any(v < 0 for v in shape):
            raise FrameTransportError(f"field {name}: invalid dtype {dtype!r} or shape {shape!r}")
        exp_dtype, exp_shape = frame.meta(name)
        if dtype != exp_dtype or shape != exp_shape:
            raise FrameTransportError(
                f"field {name}: wire schema {dtype}{shape} does not match ACK {exp_dtype}{exp_shape}"
            )
        if codec not in ("raw", "zstd1-shuffle"):
            raise FrameTransportError(f"field {name}: unsupported wire codec {codec!r}")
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
            if compressed and codec != "zstd1-shuffle":
                raise FrameTransportError(f"field {name}: received compressed chunk under header codec {codec!r}")
            if not compressed and codec != "raw":
                raise FrameTransportError(f"field {name}: received raw chunk under header codec {codec!r}")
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
        return name

    def _finished(self, frame: RankFrame) -> None:
        """A frame's words are all here: keep its receipt row, not the frame (its arrays belong to the caller)."""
        self.history.append(frame.stats())
        del self.history[:-64]
        with self._condition:
            if self._frames.get(frame.ack.frame) is frame:
                del self._frames[frame.ack.frame]
            self._condition.notify_all()

    def _wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def _released(self, frame: RankFrame, name: str, value) -> None:
        if frame.ack.shared:
            return   # the view dies with its last reference; the lease returns when every view of the frame is gone
        self._unstage(frame, [name])

    # -- frames --------------------------------------------------------------------------------------------------
    def frame(self, ack: FrameAck) -> RankFrame:
        """The rank's frame for its control reply ``ack``."""
        if ack.rank != self.rank:
            raise FrameTransportError(f"ACK rank {ack.rank} does not match receiver rank {self.rank}")
        if bool(ack.shared) != self.shared:
            raise FrameTransportError(
                f"rank {self.rank}: ACK shared={ack.shared} does not match receiver shared={self.shared}"
            )
        if len(set(ack.order)) != len(ack.order) or set(ack.fields) != set(ack.order):
            raise FrameTransportError(f"rank {self.rank} frame {ack.frame}: ACK order/fields mismatch")
        frame = RankFrame(ack, self)
        with self._condition:
            if self.failure is not None:
                raise FrameTransportError(self.failure)
            if self._closing or self._peer_closed:
                raise FrameTransportError(f"data receiver for rank {self.rank} is closed")
            if not ack.shared and ack.frame in self._frames:
                raise FrameTransportError(f"rank {self.rank}: duplicate in-flight frame id {ack.frame}")
            if ack.shared:
                lease_id = int(ack.lease)
                if lease_id in self._active_leases:
                    raise FrameTransportError(f"rank {self.rank}: duplicate active shared lease {lease_id}")
                self._active_leases.add(lease_id)
            if not ack.shared:
                self._frames[ack.frame] = frame   # until its last field arrives (then _finished drops it)
                self._condition.notify_all()
                return frame
        try:
            self._map_frame(frame, ack)   # every field is here already
        except BaseException:
            # Ensure a failed shared mapping drops active tracking and returns its lease so sender capacity is not stranded.
            with self._condition:
                self._active_leases.discard(int(ack.lease))
            self.give_back(ack.lease)
            raise
        return frame

    def _map_frame(self, frame: RankFrame, ack: FrameAck) -> None:
        needed = {int(where[0]) for where in ack.fields.values() if where is not None}
        deadline = time.monotonic() + 600.0
        with self._condition:
            while not needed <= set(self._segments):
                if self.failure is not None:
                    raise FrameTransportError(self.failure)
                if self._closing or self._peer_closed:
                    raise FrameTransportError(f"data receiver for rank {self.rank} closed")
                if time.monotonic() > deadline:
                    raise FrameTransportError(f"rank {self.rank}: timed out waiting for segments "
                                              f"{sorted(needed - set(self._segments))} of frame {ack.frame}")
                self._condition.wait(1.0)
            if self.failure is not None:
                raise FrameTransportError(self.failure)
            if self._closing:
                raise FrameTransportError(f"data receiver for rank {self.rank} closed")
            segments = {ident: self._segments[ident] for ident in needed}
            tokens = {}
            for ident, segment in segments.items():
                if segment._closed or segment.map is None:
                    raise FrameTransportError(f"rank {self.rank}: segment {ident} was closed")
                tokens[ident] = _SegmentToken(segment.map)
        # Validate every field's reachable byte span inside its announced arena BEFORE exposing views.
        for name in ack.order:
            where = ack.fields.get(name)
            if where is None:
                raise FrameTransportError(f"rank {self.rank} frame {ack.frame}: missing descriptor for field {name!r}")
            ident, offset, dtype_str, shape, strides = where
            seg = segments[int(ident)]
            dt = np.dtype(dtype_str)
            if dt.hasobject:
                raise FrameTransportError(f"rank {self.rank} frame {ack.frame} field {name!r}: object dtype unsupported")
            shp = tuple(operator.index(v) for v in shape)
            st = tuple(operator.index(v) for v in strides)
            if any(v < 0 for v in shp) or len(st) != len(shp):
                raise FrameTransportError(
                    f"rank {self.rank} frame {ack.frame} field {name!r}: invalid shape {shp} / strides {st}"
                )
            off = operator.index(offset)
            lo, hi = _array_byte_span(off, dt, shp, st)
            if int(math.prod(shp)) == 0:
                if not (0 <= off <= seg.nbytes):
                    raise FrameTransportError(
                        f"rank {self.rank} frame {ack.frame} field {name!r}: offset {off} outside arena {ident} ({seg.nbytes} B)"
                    )
            elif lo < 0 or hi > seg.nbytes:
                raise FrameTransportError(
                    f"rank {self.rank} frame {ack.frame} field {name!r}: span [{lo}, {hi}) outside arena {ident} ({seg.nbytes} B)"
                )
        lease, link = int(ack.lease), weakref.ref(self)
        remaining = [len(tokens)]
        lock = threading.Lock()

        def gone():
            with lock:
                remaining[0] -= 1
                last = remaining[0] == 0
            receiver = link()
            if last and receiver is not None:
                with receiver._condition:
                    receiver._active_leases.discard(lease)
                receiver.give_back(lease)
        if not tokens:
            with self._condition:
                self._active_leases.discard(lease)
            self.give_back(lease)
        finalizers = []
        try:
            for name in ack.order:
                ident, offset, dtype, shape, strides = ack.fields[name]
                view = segments[int(ident)].view(offset, dtype, shape, strides, base=tokens[int(ident)])
                frame.field(name).set_result(view)
            for token in tokens.values():
                finalizers.append(weakref.finalize(token, gone))
        except BaseException:
            for fin in finalizers:
                fin.detach()
            raise
        del tokens
        frame.finished = time.perf_counter()
        frame._complete()
        self._finished(frame)

    def give_back(self, lease: int) -> None:
        """Queue a rank's lease return off the dropping thread (rank 0 holds no view of that frame any more)."""
        if self._return_thread is not None:
            with self._return_cond:
                if not self._return_stop:
                    self._return_queue.append(int(lease))
                    self._return_cond.notify()
            return
        try:
            with self._send_lock:
                _send_message(self.sock, ("return", [int(lease)]))
        except OSError as error:
            with self._condition:
                benign = (self._closing or self._draining or self._peer_closed) and _is_expected_close_error(error)
            if not benign:
                self._record_failure(
                    f"data link to rank {self.rank} failed returning lease {lease} ({type(error).__name__}: {error})"
                )

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._draining = True
            pending = [f for f in self._frames.values() if f.finished is None]
            for f in pending:
                self._frames.pop(f.ack.frame, None)
            self.closed_unfinished += len(pending)
            self._condition.notify_all()
        with self._return_cond:
            self._return_stop = True
            self._return_cond.notify_all()
        reason = self.failure or f"data receiver for rank {self.rank} closed before frame completed"
        self._fail_frames(pending, reason)
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        if self._return_thread is not None and self._return_thread is not threading.current_thread():
            self._return_thread.join(timeout=5.0)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        with self._condition:
            segments = list(self._segments.values())
            self._segments.clear()
        for segment in segments:
            segment.close()

    def receipt(self) -> dict:
        with self._condition:
            segs = list(self._segments.values())
            hist = list(self.history[-8:])
            failure = self.failure
            peak_staged = self.peak_staged
        return dict(rank=self.rank, transport="shared memory" if self.shared else "tcp",
                    segments=len(segs), segment_bytes=sum(s.nbytes for s in segs),
                    peak_staged_bytes=peak_staged, frames=hist, failure=failure)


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
