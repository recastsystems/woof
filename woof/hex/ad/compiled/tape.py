# SPDX-License-Identifier: Apache-2.0
"""The step tape of the compiled reverse: reverse callbacks and copy-before-write snapshots of device buffers.

Each recorded operation carries the snapshots taken of the buffers it overwrote. The reverse sweep pops the
operations last first; for each, it copies its snapshots back over the buffers (so the reverse rule reads the inputs
the forward launch read), then runs the operation's reverse callback. Snapshots live in device memory up to a byte
budget and in pinned host memory past it. Everything is CuPy: no external compiler, no shared library.

Opt-in GPU snapshot compression (``HEX_AD_TAPE_COMPRESSION=none|fp16_scaled|int8_block``):
  - ``none`` (default): exact raw-byte snapshots, bit-for-bit identical to stock StepTape.
  - ``fp16_scaled``: per-block (B=256) absmax-scaled FP16 + FP32 scale (~1.98x vs FP32, ~3.97x vs FP64).
  - ``int8_block``: per-block (B=256) affine [min, max] Int8 + FP32 midpoint/scale (~3.88x vs FP32, ~7.76x vs FP64).
"""
from __future__ import annotations

import os
import threading

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cupy as cp
import numpy as np


_VALID_COMPRESSIONS = ("none", "fp16_scaled", "int8_block")


def _effective_compression(compression: str | None) -> str:
    raw = os.environ.get("HEX_AD_TAPE_COMPRESSION", "") if compression is None else str(compression)
    norm = raw.strip().lower() or "none"
    if norm not in _VALID_COMPRESSIONS:
        raise ValueError(
            f"Unsupported HEX_AD_TAPE_COMPRESSION={raw!r}; expected one of {', '.join(_VALID_COMPRESSIONS)}"
        )
    return norm


def _float_tag_from_dtype(dtype: Any) -> str:
    if dtype is None:
        return ""
    try:
        dt = np.dtype(dtype)
    except TypeError:
        return ""
    if dt == np.float32:
        return "f32"
    if dt == np.float64:
        return "f64"
    return ""


@dataclass
class _Snapshot:
    dev_ptr: int
    nbytes: int
    device: Any = None       # cupy uint8 array (device copy), or None
    host: Any = None         # pinned numpy uint8 array (host copy), or None
    stored_nbytes: int = 0   # actual allocated bytes (equals nbytes when uncompressed)
    codec: str = "none"      # "none" | "fp16_scaled" | "int8_block"
    elem_dtype: str = ""     # "f32" | "f64" | ""
    n_elems: int = 0


@dataclass
class _Op:
    name: str
    fn: Callable[[], None]
    snapshot_ids: tuple[int, ...]
    auto_restore: bool


_PINNED_POOL: list[tuple[int, Any, Any]] = []  # (device_id, completion_event_or_None, full_pinned_buf)
_DEFAULT_MAX_VRAM_BYTES = 2 * 1024**3


def _backing_pinned(buf):
    """Recover the full un-sliced pinned ndarray backing a view so slabs NEVER shrink in _PINNED_POOL."""
    cur = buf
    while cur is not None:
        base = getattr(cur, "base", None)
        if base is not None and hasattr(base, "nbytes") and getattr(base, "dtype", None) == cur.dtype:
            cur = base
        else:
            break
    return cur


def _current_dev_id() -> int:
    try:
        return int(cp.cuda.Device().id)
    except Exception:
        return 0


_PINNED_POOL_LOCK = threading.Lock()


def _alloc_pinned(nbytes: int):
    """Rent a pinned host uint8 array of at least nbytes without shrinking slabs or racing across streams."""
    import cupyx
    need = int(nbytes)
    dev_id = _current_dev_id()
    max_ok = max(need * 4, 1 << 20)
    entry = None
    with _PINNED_POOL_LOCK:
        best_i = -1
        best_sz = 1 << 62
        for i, item in enumerate(_PINNED_POOL):
            edev, ev, buf = item if isinstance(item, tuple) else (dev_id, None, item)
            if edev != dev_id:
                continue
            sz = int(buf.nbytes)
            if need <= sz <= max_ok and sz < best_sz:
                best_sz = sz
                best_i = i
                if sz == need:
                    break
        if best_i >= 0:
            entry = _PINNED_POOL.pop(best_i)
    if entry is not None:
        _, ev, buf = entry if isinstance(entry, tuple) else (dev_id, None, entry)
        if ev is not None:
            if isinstance(ev, list):
                for _e in ev:
                    if _e is not None:
                        _e.synchronize()
            else:
                ev.synchronize()
        return buf[:need]
    return cupyx.empty_pinned((need,), dtype="uint8")


def pinned_pool_bytes() -> int:
    """Bytes of pinned host slabs kept for reuse (_PINNED_POOL), not counting CuPy's own cached pinned blocks."""
    with _PINNED_POOL_LOCK:
        return sum(int(getattr(item[2] if isinstance(item, tuple) else item, "nbytes", 0)) for item in _PINNED_POOL)


def release_pinned_pool() -> int:
    """Give the pinned host slabs kept for reuse back to the system once a reverse has consumed its tapes: wait for
    the copies that last used each slab, drop the slabs, and free CuPy's cached pinned blocks (cudaFreeHost). Returns
    the bytes dropped from the reuse list.
    THE BREAKAGE THIS PREVENTS (60 km gfs_v17 param-grad, 1 step, 96 GB card on a host of 63,760 MiB, 18 Dec 2026):
    the reverse spilled about 25 GB of its tape into pinned host memory; the slabs stayed held for reuse after the
    reverse had ended, and the check's first comparison forward, which needs no tape, added its anonymous memory on top
    of them. The kernel ended the run there (anon-rss 36,394,404 kB, shmem-rss 25,708,128 kB)."""
    with _PINNED_POOL_LOCK:
        items = list(_PINNED_POOL)
        _PINNED_POOL.clear()
    dropped = 0
    for item in items:
        _, ev, buf = item if isinstance(item, tuple) else (None, None, item)
        for e in (ev if isinstance(ev, list) else [ev]):
            if e is not None:
                e.synchronize()
        dropped += int(getattr(buf, "nbytes", 0))
    item = buf = ev = e = None   # the loop's last slab too: CuPy frees only blocks nothing refers to
    items.clear()
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:   # no CUDA runtime here: nothing pinned to give back
        pass
    return dropped


def _release_pinned(buf, *, event=None, dev_id: int | None = None) -> None:
    if buf is None or not hasattr(buf, "nbytes"):
        return
    full = _backing_pinned(buf)
    eff_dev = _current_dev_id() if dev_id is None else int(dev_id)
    with _PINNED_POOL_LOCK:
        if len(_PINNED_POOL) < 1024:
            _PINNED_POOL.append((eff_dev, event, full))


def _effective_vram_budget(max_vram_bytes: int | None) -> int:
    import math
    # Always honor explicit caller budgets (including 0 or 2 GiB); only auto-size when omitted (None).
    if max_vram_bytes is not None:
        return max(0, int(max_vram_bytes))
    env_gb = os.environ.get("HEX_AD_TAPE_VRAM_GB", "").strip()
    if env_gb:
        try:
            val = float(env_gb)
            if math.isfinite(val) and val >= 0.0:
                return int(val * (1024**3))
        except (ValueError, OverflowError):
            pass
    try:
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        if total_b >= 40 * (1024**3) and free_b >= 20 * (1024**3):
            return min(int(free_b // 2), 16 * (1024**3))
    except Exception:
        pass
    return _DEFAULT_MAX_VRAM_BYTES


class StepTape:
    """Operations and snapshots of one recorded step (or steps), reversed by ``reverse_all``."""

    def __init__(self, max_vram_bytes: int | None = None, *, compression: str | None = None) -> None:
        self.max_vram_bytes = _effective_vram_budget(max_vram_bytes)
        self.compression = _effective_compression(compression)
        self._ops: list[_Op] = []
        self._snaps: list[_Snapshot | None] = []
        self.current_vram_bytes = 0
        self.peak_vram_bytes = 0
        self.current_host_bytes = 0
        self.peak_host_bytes = 0
        self.n_snapshots_vram = 0
        self.n_snapshots_host = 0
        self.raw_bytes_captured = 0
        self.stored_bytes_captured = 0
        self.n_snapshots_compressed = 0
        self.n_snapshots_lossless = 0
        self._deferred_pinned: list[tuple[int, list[Any], Any]] = []
        self._deferred_device: list[Any] = []
        self._snap_events: dict[int, list[tuple[int, Any]]] = {}
        self._cap_events: dict[int, Any] = {}
        self._cap_streams: dict[int, tuple[int, Any]] = {}  # (device_id, stream) each snapshot was taken on
        self._buf_exact: dict[int, str] = {}
        self._buf_ranges: list[tuple[int, int, str]] = []
        self._spill_buf: Any = None
        self._spill_ev: Any = None
        self._spill_dev_id: int = -1
        self._lock = threading.Lock()

    @property
    def compression_ratio(self) -> float:
        """Cumulative raw-to-stored byte ratio across captured snapshots (>= 1.0 when compressed)."""
        if self.stored_bytes_captured <= 0:
            return 1.0
        return float(self.raw_bytes_captured) / float(self.stored_bytes_captured)

    def register_buffer(self, dev_ptr: int, nbytes: int, elem_size: int, name: str = "",
                        *, dtype: Any = None) -> None:
        """Record the floating-point element type of a device buffer so snapshots can compress safely. The default
        tape (no compression) keeps nothing here, as before."""
        if not dev_ptr or nbytes <= 0 or self.compression == "none":
            return
        if dtype is not None:
            tag = _float_tag_from_dtype(dtype)
        elif elem_size == 4:
            tag = "f32"
        elif elem_size == 8:
            tag = "f64"
        else:
            tag = ""
        ptr = int(dev_ptr)
        end = ptr + int(nbytes)
        with self._lock:
            if tag:
                self._buf_exact[ptr] = tag
                self._buf_ranges.append((ptr, end, tag))
            else:
                self._buf_exact[ptr] = ""

    def _resolve_float_spec(self, dev_ptr: int, nbytes: int, dtype: Any) -> tuple[str, int]:
        if dtype is not None:
            tag = _float_tag_from_dtype(dtype)
        else:
            tag = self._buf_exact.get(dev_ptr, "")
            if not tag and dev_ptr not in self._buf_exact:
                for start, end, rtag in self._buf_ranges:
                    if start <= dev_ptr and (dev_ptr + nbytes) <= end:
                        tag = rtag
                        break
        if tag == "f32" and (nbytes % 4) == 0:
            return "f32", nbytes // 4
        if tag == "f64" and (nbytes % 8) == 0:
            return "f64", nbytes // 8
        return "", 0

    def _acquire_spill_buf(self, need_bytes: int, stream_obj: Any) -> Any:
        dev_id = _current_dev_id()
        if self._spill_buf is not None and self._spill_dev_id == dev_id and int(self._spill_buf.nbytes) >= need_bytes:
            if self._spill_ev is not None:
                stream_obj.wait_event(self._spill_ev)
            return self._spill_buf
        if self._spill_ev is not None:
            self._spill_ev.synchronize()
            self._spill_ev = None
        self._spill_buf = cp.empty(int(need_bytes), dtype=cp.uint8)
        self._spill_dev_id = dev_id
        return self._spill_buf

    def snapshot_before_write(self, dev_ptr: int, nbytes: int, *, dtype: Any = None,
                              compress: bool = True) -> int:
        if not dev_ptr or nbytes <= 0:
            raise RuntimeError(f"snapshot_before_write: empty buffer (ptr {dev_ptr}, {nbytes} bytes)")
        nb = int(nbytes)
        ptr = int(dev_ptr)
        with self._lock:
            codec = "none"
            elem_tag = ""
            n_elems = 0
            stored_nb = nb
            if compress and self.compression != "none":
                elem_tag, n_elems = self._resolve_float_spec(ptr, nb, dtype)
                if elem_tag and n_elems > 0:
                    from . import tape_codec
                    codec = self.compression
                    stored_nb, _, _ = tape_codec.packed_layout(codec, n_elems)

            snap = _Snapshot(
                dev_ptr=ptr,
                nbytes=nb,
                stored_nbytes=stored_nb,
                codec=codec,
                elem_dtype=elem_tag,
                n_elems=n_elems,
            )
            if self.current_vram_bytes + stored_nb <= self.max_vram_bytes:
                try:
                    snap.device = cp.empty(stored_nb, dtype=cp.uint8)
                except cp.cuda.memory.OutOfMemoryError:
                    snap.device = None

            stream_obj = cp.cuda.get_current_stream()
            if codec == "none":
                if snap.device is not None:
                    cp.cuda.runtime.memcpyAsync(int(snap.device.data.ptr), ptr, nb,
                                                cp.cuda.runtime.memcpyDeviceToDevice, stream_obj.ptr)
                    self.current_vram_bytes += stored_nb
                    self.peak_vram_bytes = max(self.peak_vram_bytes, self.current_vram_bytes)
                    self.n_snapshots_vram += 1
                else:
                    snap.host = _alloc_pinned(stored_nb)
                    cp.cuda.runtime.memcpyAsync(int(snap.host.ctypes.data), ptr, nb,
                                                cp.cuda.runtime.memcpyDeviceToHost, stream_obj.ptr)
                    self.current_host_bytes += stored_nb
                    self.peak_host_bytes = max(self.peak_host_bytes, self.current_host_bytes)
                    self.n_snapshots_host += 1
                self.n_snapshots_lossless += 1
                ev = cp.cuda.Event()
                ev.record(stream_obj)
            else:
                from . import tape_codec
                if snap.device is not None:
                    tape_codec.pack_device_ptr(codec, ptr, int(snap.device.data.ptr), n_elems, elem_tag)
                    self.current_vram_bytes += stored_nb
                    self.peak_vram_bytes = max(self.peak_vram_bytes, self.current_vram_bytes)
                    self.n_snapshots_vram += 1
                    ev = cp.cuda.Event()
                    ev.record(stream_obj)
                else:
                    sbuf = self._acquire_spill_buf(stored_nb, stream_obj)
                    tape_codec.pack_device_ptr(codec, ptr, int(sbuf.data.ptr), n_elems, elem_tag)
                    snap.host = _alloc_pinned(stored_nb)
                    cp.cuda.runtime.memcpyAsync(int(snap.host.ctypes.data), int(sbuf.data.ptr), stored_nb,
                                                cp.cuda.runtime.memcpyDeviceToHost, stream_obj.ptr)
                    self.current_host_bytes += stored_nb
                    self.peak_host_bytes = max(self.peak_host_bytes, self.current_host_bytes)
                    self.n_snapshots_host += 1
                    ev = cp.cuda.Event()
                    ev.record(stream_obj)
                    self._spill_ev = ev
                self.n_snapshots_compressed += 1

            self.raw_bytes_captured += nb
            self.stored_bytes_captured += stored_nb
            sid = len(self._snaps)
            self._snaps.append(snap)
            self._cap_events[sid] = ev
            self._cap_streams[sid] = (_current_dev_id(), stream_obj)
            self._snap_events[sid] = [(_current_dev_id(), ev)]
            return sid

    def restore_snapshot(self, snapshot_id: int, dst_dev_ptr: int = 0) -> None:
        with self._lock:
            snap = self._snaps[snapshot_id]
            if snap is None:
                raise RuntimeError(f"restore_snapshot: snapshot {snapshot_id} was freed")
            dst = int(dst_dev_ptr) or snap.dev_ptr
            stream_obj = cp.cuda.get_current_stream()
            # Cross-stream safety: ensure capture on any other stream completed before restoring!
            cap_ev = self._cap_events.get(snapshot_id)
            if cap_ev is not None:
                stream_obj.wait_event(cap_ev)
            # The write the snapshot was taken for follows it on the capture's stream: on another stream the restore
            # waits for that too, or the forward write lands on the restored state.
            cap_dev, cap_stream = self._cap_streams.get(snapshot_id, (-1, None))
            if cap_stream is not None and (cap_dev, cap_stream.ptr) != (_current_dev_id(), stream_obj.ptr):
                with cp.cuda.Device(cap_dev):
                    written = cp.cuda.Event()
                    written.record(cap_stream)
                stream_obj.wait_event(written)
            stream = stream_obj.ptr
            if snap.codec == "none":
                if snap.device is not None:
                    cp.cuda.runtime.memcpyAsync(dst, int(snap.device.data.ptr), snap.nbytes,
                                                cp.cuda.runtime.memcpyDeviceToDevice, stream)
                else:
                    cp.cuda.runtime.memcpyAsync(dst, int(snap.host.ctypes.data), snap.nbytes,
                                                cp.cuda.runtime.memcpyHostToDevice, stream)
                ev = cp.cuda.Event()
                ev.record(stream_obj)
            else:
                from . import tape_codec
                if snap.device is not None:
                    tape_codec.unpack_device_ptr(snap.codec, int(snap.device.data.ptr), dst,
                                                 snap.n_elems, snap.elem_dtype)
                    ev = cp.cuda.Event()
                    ev.record(stream_obj)
                else:
                    sbuf = self._acquire_spill_buf(snap.stored_nbytes, stream_obj)
                    cp.cuda.runtime.memcpyAsync(int(sbuf.data.ptr), int(snap.host.ctypes.data), snap.stored_nbytes,
                                                cp.cuda.runtime.memcpyHostToDevice, stream)
                    tape_codec.unpack_device_ptr(snap.codec, int(sbuf.data.ptr), dst,
                                                 snap.n_elems, snap.elem_dtype)
                    ev = cp.cuda.Event()
                    ev.record(stream_obj)
                    self._spill_ev = ev
            self._snap_events.setdefault(snapshot_id, []).append((_current_dev_id(), ev))

    def record_op(self, op_name: str, fn: Callable[[], None], snapshot_ids: Sequence[int] = (),
                  auto_restore: bool = True) -> None:
        with self._lock:
            self._ops.append(_Op(str(op_name), fn, tuple(int(s) for s in snapshot_ids), bool(auto_restore)))

    def reverse_all(self) -> None:
        while True:
            with self._lock:
                if not self._ops:
                    break
                op = self._ops.pop()
            if op.auto_restore:
                for sid in op.snapshot_ids:
                    self.restore_snapshot(sid)
            try:
                op.fn()
            except BaseException as exc:
                raise RuntimeError(f"Reverse callback failed in {op.name}: {exc!r}") from exc
            # this op's snapshots are not read again: give their memory back as the sweep goes
            for sid in op.snapshot_ids:
                self._free(sid)

    def reverse_many(self, n_lanes: int, set_lane: Callable[[int], None]) -> None:
        """Reverse every recorded op for ``n_lanes`` independent gradient lanes in lockstep: each op's
        snapshots are restored once, every lane runs ``op.fn()`` against its own gradient map, and the
        snapshots are freed once (the same lifetime as ``reverse_all``). Singleton delegates to ``reverse_all``."""
        if n_lanes <= 0:
            self.reset()
            return
        if n_lanes == 1:
            set_lane(0)
            self.reverse_all()
            return
        while self._ops:
            op = self._ops.pop()
            if op.auto_restore:
                for sid in op.snapshot_ids:
                    self.restore_snapshot(sid)
            for lane in range(n_lanes):
                set_lane(lane)
                try:
                    op.fn()
                except BaseException as exc:
                    raise RuntimeError(f"Reverse callback failed in {op.name} (lane {lane}): {exc!r}") from exc
            # every lane has read this op's restored state: give the snapshots' memory back once
            for sid in op.snapshot_ids:
                self._free(sid)

    def _free(self, sid: int) -> None:
        with self._lock:
            snap = self._snaps[sid]
            if snap is None:
                return
            evs = self._snap_events.pop(sid, [])
            self._cap_events.pop(sid, None)
            self._cap_streams.pop(sid, None)
            sz = snap.stored_nbytes or snap.nbytes
            if snap.device is not None:
                # Keep device snapshot + ALL its capture/restore events alive until reset() synchronizes them!
                self._deferred_device.append((snap.device, [e for _, e in evs]))
                self.current_vram_bytes -= sz
            else:
                dev_id = evs[-1][0] if evs else _current_dev_id()
                self._deferred_pinned.append((dev_id, [e for _, e in evs], snap.host))
                self.current_host_bytes -= sz
            self._snaps[sid] = None

    def reset(self) -> None:
        with self._lock:
            cp.cuda.get_current_stream().synchronize()
            self._ops.clear()
            if self._spill_ev is not None:
                self._spill_ev.synchronize()
                self._spill_ev = None
            self._spill_buf = None
            self._spill_dev_id = -1
            # Synchronize ALL recorded capture/restore events across ALL streams before freeing device or pinned memory!
            for _dev_arr, evs in self._deferred_device:
                for ev in evs:
                    if ev is not None:
                        ev.synchronize()
            self._deferred_device.clear()
            for dev_id, evs, _b in self._deferred_pinned:
                for ev in evs:
                    if ev is not None:
                        ev.synchronize()
                _release_pinned(_b, event=None, dev_id=dev_id)
            self._deferred_pinned.clear()
            for sid, _s in enumerate(self._snaps):
                evs = self._snap_events.pop(sid, [])
                for _, ev in evs:
                    if ev is not None:
                        ev.synchronize()
                if _s is not None and _s.host is not None:
                    dev_id = evs[-1][0] if evs else _current_dev_id()
                    _release_pinned(_s.host, event=None, dev_id=dev_id)
            self._snap_events.clear()
            self._cap_events.clear()
            self._cap_streams.clear()
            self._snaps.clear()
            self.current_vram_bytes = 0
            self.current_host_bytes = 0

    def close(self) -> None:
        self.reset()
        with self._lock:
            self._buf_exact.clear()
            self._buf_ranges.clear()
