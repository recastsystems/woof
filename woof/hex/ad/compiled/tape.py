# SPDX-License-Identifier: Apache-2.0
"""The step tape of the compiled reverse: reverse callbacks and copy-before-write snapshots of device buffers.

Each recorded operation carries the snapshots taken of the buffers it overwrote. The reverse sweep pops the
operations last first; for each, it copies its snapshots back over the buffers (so the reverse rule reads the inputs
the forward launch read), then runs the operation's reverse callback. Snapshots live in device memory up to a byte
budget and in pinned host memory past it. Everything is CuPy: no compiler, no shared library.
"""
from __future__ import annotations

import threading

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cupy as cp


@dataclass
class _Snapshot:
    dev_ptr: int
    nbytes: int
    device: Any = None   # cupy uint8 array (device copy), or None
    host: Any = None     # pinned numpy uint8 array (host copy), or None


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
    import os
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

    def __init__(self, max_vram_bytes: int | None = None) -> None:
        self.max_vram_bytes = _effective_vram_budget(max_vram_bytes)
        self._ops: list[_Op] = []
        self._snaps: list[_Snapshot | None] = []
        self.current_vram_bytes = 0
        self.peak_vram_bytes = 0
        self.current_host_bytes = 0
        self.peak_host_bytes = 0
        self.n_snapshots_vram = 0
        self.n_snapshots_host = 0
        self._deferred_pinned: list[tuple[int, list[Any], Any]] = []
        self._deferred_device: list[Any] = []
        self._snap_events: dict[int, list[tuple[int, Any]]] = {}
        self._cap_events: dict[int, Any] = {}
        self._lock = threading.Lock()

    def register_buffer(self, dev_ptr: int, nbytes: int, elem_size: int, name: str = "") -> None:
        """Kept for the engine's call sites; buffers need no registration here."""

    def snapshot_before_write(self, dev_ptr: int, nbytes: int) -> int:
        if not dev_ptr or nbytes <= 0:
            raise RuntimeError(f"snapshot_before_write: empty buffer (ptr {dev_ptr}, {nbytes} bytes)")
        with self._lock:
            snap = _Snapshot(int(dev_ptr), int(nbytes))
            if self.current_vram_bytes + nbytes <= self.max_vram_bytes:
                try:
                    snap.device = cp.empty(int(nbytes), dtype=cp.uint8)
                except cp.cuda.memory.OutOfMemoryError:
                    snap.device = None
            stream_obj = cp.cuda.get_current_stream()
            if snap.device is not None:
                cp.cuda.runtime.memcpyAsync(int(snap.device.data.ptr), int(dev_ptr), int(nbytes),
                                            cp.cuda.runtime.memcpyDeviceToDevice, stream_obj.ptr)
                self.current_vram_bytes += nbytes
                self.peak_vram_bytes = max(self.peak_vram_bytes, self.current_vram_bytes)
                self.n_snapshots_vram += 1
            else:
                snap.host = _alloc_pinned(int(nbytes))
                cp.cuda.runtime.memcpyAsync(int(snap.host.ctypes.data), int(dev_ptr), int(nbytes),
                                            cp.cuda.runtime.memcpyDeviceToHost, stream_obj.ptr)
                self.current_host_bytes += nbytes
                self.peak_host_bytes = max(self.peak_host_bytes, self.current_host_bytes)
                self.n_snapshots_host += 1
            ev = cp.cuda.Event()
            ev.record(stream_obj)
            sid = len(self._snaps)
            self._snaps.append(snap)
            self._cap_events[sid] = ev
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
            stream = stream_obj.ptr
            if snap.device is not None:
                cp.cuda.runtime.memcpyAsync(dst, int(snap.device.data.ptr), snap.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToDevice, stream)
            else:
                cp.cuda.runtime.memcpyAsync(dst, int(snap.host.ctypes.data), snap.nbytes,
                                            cp.cuda.runtime.memcpyHostToDevice, stream)
            ev = cp.cuda.Event()
            ev.record(stream_obj)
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
            if snap.device is not None:
                # Keep device snapshot + ALL its capture/restore events alive until reset() synchronizes them!
                self._deferred_device.append((snap.device, [e for _, e in evs]))
                self.current_vram_bytes -= snap.nbytes
            else:
                dev_id = evs[-1][0] if evs else _current_dev_id()
                self._deferred_pinned.append((dev_id, [e for _, e in evs], snap.host))
                self.current_host_bytes -= snap.nbytes
            self._snaps[sid] = None

    def reset(self) -> None:
        with self._lock:
            cp.cuda.get_current_stream().synchronize()
            self._ops.clear()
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
            self._snaps.clear()
            self.current_vram_bytes = 0
            self.current_host_bytes = 0

    def close(self) -> None:
        self.reset()
