# SPDX-License-Identifier: Apache-2.0
"""The step tape of the compiled reverse: reverse callbacks and copy-before-write snapshots of device buffers.

Each recorded operation carries the snapshots taken of the buffers it overwrote. The reverse sweep pops the
operations last first; for each, it copies its snapshots back over the buffers (so the reverse rule reads the inputs
the forward launch read), then runs the operation's reverse callback. Snapshots live in device memory up to a byte
budget and in pinned host memory past it. Everything is CuPy: no compiler, no shared library.
"""
from __future__ import annotations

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


class StepTape:
    """Operations and snapshots of one recorded step (or steps), reversed by ``reverse_all``."""

    def __init__(self, max_vram_bytes: int = 2 * 1024**3) -> None:
        self.max_vram_bytes = int(max_vram_bytes)
        self._ops: list[_Op] = []
        self._snaps: list[_Snapshot | None] = []
        self.current_vram_bytes = 0
        self.peak_vram_bytes = 0
        self.current_host_bytes = 0
        self.peak_host_bytes = 0
        self.n_snapshots_vram = 0
        self.n_snapshots_host = 0

    def register_buffer(self, dev_ptr: int, nbytes: int, elem_size: int, name: str = "") -> None:
        """Kept for the engine's call sites; buffers need no registration here."""

    def snapshot_before_write(self, dev_ptr: int, nbytes: int) -> int:
        if not dev_ptr or nbytes <= 0:
            raise RuntimeError(f"snapshot_before_write: empty buffer (ptr {dev_ptr}, {nbytes} bytes)")
        snap = _Snapshot(int(dev_ptr), int(nbytes))
        if self.current_vram_bytes + nbytes <= self.max_vram_bytes:
            try:
                snap.device = cp.empty(int(nbytes), dtype=cp.uint8)
            except cp.cuda.memory.OutOfMemoryError:
                snap.device = None
        if snap.device is not None:
            cp.cuda.runtime.memcpyAsync(int(snap.device.data.ptr), int(dev_ptr), int(nbytes),
                                        cp.cuda.runtime.memcpyDeviceToDevice, cp.cuda.get_current_stream().ptr)
            self.current_vram_bytes += nbytes
            self.peak_vram_bytes = max(self.peak_vram_bytes, self.current_vram_bytes)
            self.n_snapshots_vram += 1
        else:
            import cupyx
            snap.host = cupyx.empty_pinned((int(nbytes),), dtype="uint8")
            cp.cuda.runtime.memcpyAsync(int(snap.host.ctypes.data), int(dev_ptr), int(nbytes),
                                        cp.cuda.runtime.memcpyDeviceToHost, cp.cuda.get_current_stream().ptr)
            self.current_host_bytes += nbytes
            self.peak_host_bytes = max(self.peak_host_bytes, self.current_host_bytes)
            self.n_snapshots_host += 1
        self._snaps.append(snap)
        return len(self._snaps) - 1

    def restore_snapshot(self, snapshot_id: int, dst_dev_ptr: int = 0) -> None:
        snap = self._snaps[snapshot_id]
        if snap is None:
            raise RuntimeError(f"restore_snapshot: snapshot {snapshot_id} was freed")
        dst = int(dst_dev_ptr) or snap.dev_ptr
        stream = cp.cuda.get_current_stream().ptr
        if snap.device is not None:
            cp.cuda.runtime.memcpyAsync(dst, int(snap.device.data.ptr), snap.nbytes,
                                        cp.cuda.runtime.memcpyDeviceToDevice, stream)
        else:
            cp.cuda.runtime.memcpyAsync(dst, int(snap.host.ctypes.data), snap.nbytes,
                                        cp.cuda.runtime.memcpyHostToDevice, stream)

    def record_op(self, op_name: str, fn: Callable[[], None], snapshot_ids: Sequence[int] = (),
                  auto_restore: bool = True) -> None:
        self._ops.append(_Op(str(op_name), fn, tuple(int(s) for s in snapshot_ids), bool(auto_restore)))

    def reverse_all(self) -> None:
        while self._ops:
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

    def _free(self, sid: int) -> None:
        snap = self._snaps[sid]
        if snap is None:
            return
        if snap.device is not None:
            self.current_vram_bytes -= snap.nbytes
        else:
            # a pinned host buffer may still feed an in-flight copy: finish the stream before it is given back
            cp.cuda.get_current_stream().synchronize()
            self.current_host_bytes -= snap.nbytes
        self._snaps[sid] = None

    def reset(self) -> None:
        cp.cuda.get_current_stream().synchronize()
        self._ops.clear()
        self._snaps.clear()
        self.current_vram_bytes = 0
        self.current_host_bytes = 0

    def close(self) -> None:
        self.reset()
