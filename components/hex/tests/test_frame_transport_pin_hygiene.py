"""CPU tests for frame-transport CUDA host-pinning hygiene and serialized boundary collection.

Covers:
1. ``HostPool.close()`` / ``DataSender.close()`` calling ``unregister`` (``cudaHostUnregister``) strictly BEFORE
   detaching the mapping and calling ``os.close(fd)`` (including real ``DataSender(shared=True)``), idempotence,
   failed-unregister retention and retry, in-flight take/close synchronization, live-view safety, and DMA-taint
   protection on failed GPU fences.
2. ``WOOF_HEX_FRAME_PIN_MAX_MIB`` exact Decimal cap parsing, reserved-vs-confirmed peak accounting, overflow
   segments staying cleanly pageable with identical delivered bytes, and ``0`` leaving all segments pageable.
3. ``DataReceiver.close()`` failing pending futures, waking waiters, preserving live views, orderly EOF via
   ``begin_close()``, and no unsafe Python-3.14 refcount recycling in TCP staging.
4. ``WOOF_HEX_BOUNDARY_SERIAL=1`` running ``collect_owned`` rank by rank on ``ProcessRankGroup`` and
   ``ThreadRankGroup`` / ``SameHostRanks`` with zero byte difference vs parallel collection, while refusing
   ``serial=True`` for collective operations.
"""
from __future__ import annotations

import gc
import json
import os
import socket
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import test_samehost_identity_v841 as base
from woof.hex import frame_transport as ft
from woof.hex.drivers import samehost_identity_v841 as identity
from woof.hex.drivers import samehost_rank_group_v841 as group_module
from woof.hex.partition_samehost_v841 import SameHostRanks
from woof.hex.rank_processes import Link


def _dumps(record) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _pair(shared: bool):
    if shared:
        return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = socket.create_connection(listener.getsockname())
    server, _ = listener.accept()
    listener.close()
    return server, client


class _TrackedMap:
    """Proxy around an ``mmap.mmap`` recording deterministic unmap on refcount drop."""

    def __init__(self, real_map, ident: int, events: list):
        self._real = real_map
        self._ident = ident
        self._events = events

    def __del__(self):
        self._events.append(("mmap_unmap", self._ident))
        try:
            self._real.close()
        except Exception:
            pass

    def __buffer__(self, flags):
        return memoryview(self._real)

    def __getattr__(self, name):
        return getattr(self._real, name)


# ---------------------------------------------------------------------------
# 1. HostPool.close(): strict unregister -> unmap -> os.close(fd) ordering
# ---------------------------------------------------------------------------

def test_host_pool_close_unregisters_strictly_before_unmap_and_fd_close(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    events: list[tuple] = []

    def fake_register(address: int, nbytes: int) -> bool:
        events.append(("register", address, nbytes))
        return True

    def fake_unregister(address: int) -> None:
        events.append(("unregister", address))

    real_os_close = os.close
    tracked_fds: set[int] = set()

    def spy_os_close(fd: int) -> None:
        if fd in tracked_fds:
            events.append(("os_close", fd))
            tracked_fds.discard(fd)
        real_os_close(fd)

    monkeypatch.setattr(ft.os, "close", spy_os_close)

    pool = ft.HostPool(name="rank 1", register=fake_register, unregister=fake_unregister)
    seg1 = pool.take(1 << 20)
    seg2 = pool.take(1 << 20)
    seg1_fd, seg2_fd = seg1.fd, seg2.fd
    tracked_fds.update((seg1_fd, seg2_fd))
    seg1.map = _TrackedMap(seg1.map, seg1.ident, events)
    seg2.map = _TrackedMap(seg2.map, seg2.ident, events)

    # Also add an unregistered segment to confirm unregister is NOT called for it, yet map+fd still close.
    pool.register = None
    seg3 = pool.take(1 << 20)
    seg3_fd = seg3.fd
    tracked_fds.add(seg3_fd)
    seg3.map = _TrackedMap(seg3.map, seg3.ident, events)
    assert seg1.registered and seg2.registered and not seg3.registered

    events.clear()
    pool.close()

    assert ("unregister", seg1.address) in events
    assert ("unregister", seg2.address) in events
    assert ("unregister", seg3.address) not in events

    assert events.index(("unregister", seg1.address)) < events.index(("mmap_unmap", seg1.ident)) < events.index(("os_close", seg1_fd))
    assert events.index(("unregister", seg2.address)) < events.index(("mmap_unmap", seg2.ident)) < events.index(("os_close", seg2_fd))
    assert events.index(("mmap_unmap", seg3.ident)) < events.index(("os_close", seg3_fd))

    assert not seg1.registered and not seg2.registered
    assert seg1.map is None and seg2.map is None and seg3.map is None
    assert seg1.fd == -1 and seg2.fd == -1 and seg3.fd == -1

    receipt = pool.receipt()
    assert receipt["closed"] is True
    assert receipt["segments"] == 0
    assert receipt["bytes"] == 0
    assert receipt["registered"] == 0
    assert receipt["pinned_bytes"] == 0
    assert receipt["peak_pinned_bytes"] == 2 << 20
    assert receipt["unregistered"] == 2
    assert receipt["unregister_failures"] == 0
    assert receipt["before_close"] == {
        "segments": 3, "bytes": 3 << 20, "leases_out": 0, "registered": 2, "pinned_bytes": 2 << 20,
    }

    # Idempotent double-close emits no extra events.
    before = list(events)
    pool.close()
    assert events == before

    # Closed pool refuses new allocations and leases.
    with pytest.raises(RuntimeError, match="closed"):
        pool.take(1 << 20)
    with pytest.raises(RuntimeError, match="closed"):
        pool.lease("capture")


def test_host_pool_requires_unregister_when_register_provided():
    with pytest.raises(ValueError, match="unregister"):
        ft.HostPool(register=lambda addr, n: True)
    pool = ft.HostPool()
    pool.register = lambda addr, n: True
    with pytest.raises(ValueError, match="unregister"):
        pool.take(1 << 20)
    pool.close()


def test_host_pool_close_retains_failed_unregister_and_retries_cleanly(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    attempts: list[int] = []
    fail_first = [True]

    def flaky_unregister(address: int) -> None:
        attempts.append(address)
        if fail_first[0] and len(attempts) == 1:
            fail_first[0] = False
            raise RuntimeError("transient CUDA unregister error")

    pool = ft.HostPool(name="rank 2", register=lambda addr, n: True, unregister=flaky_unregister)
    s1 = pool.take(1 << 20)
    s2 = pool.take(1 << 20)
    s3 = pool.take(1 << 20)

    pool.close()
    # s2 and s3 were unregistered and closed; s1 was RETAINED with registered=True and pinned_bytes preserved!
    assert attempts == [s1.address, s2.address, s3.address]
    assert s1.registered is True and s1.map is not None and s1.fd >= 0
    assert s2.registered is False and s2.map is None and s2.fd == -1
    assert s3.registered is False and s3.map is None and s3.fd == -1
    r1 = pool.receipt()
    assert r1["segments"] == 1
    assert r1["registered"] == 1
    assert r1["pinned_bytes"] == 1 << 20
    assert r1["unregistered"] == 2
    assert r1["unregister_failures"] == 1
    assert r1["closed"] is True

    # Retrying close() unregisters ONLY the retained s1 and releases its mapping and fd.
    # Even while s1's map was retained for retry, direct Segment.view() MUST refuse new views after close().
    with pytest.raises(RuntimeError, match="closed"):
        s1.view(0, np.float32, (4,))
    pool.close()
    assert attempts == [s1.address, s2.address, s3.address, s1.address]
    assert s1.registered is False and s1.map is None and s1.fd == -1
    r2 = pool.receipt()
    assert r2["segments"] == 0
    assert r2["registered"] == 0
    assert r2["pinned_bytes"] == 0
    assert r2["unregistered"] == 3
    assert r2["unregister_failures"] == 1


def test_host_pool_close_interrupted_retains_unvisited_segments(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    calls: list[int] = []
    interrupt_once = [True]

    def interrupting_unregister(address: int) -> None:
        calls.append(address)
        if interrupt_once[0]:
            interrupt_once[0] = False
            raise KeyboardInterrupt("simulated interrupt during unregister")

    pool = ft.HostPool(name="rank 2", register=lambda a, n: True, unregister=interrupting_unregister)
    s1 = pool.take(1 << 20)
    s2 = pool.take(1 << 20)
    with pytest.raises(KeyboardInterrupt):
        pool.close()
    # Both current (s1) and unvisited (s2) MUST remain tracked with accurate pinned_bytes.
    assert pool.receipt()["segments"] == 2
    assert pool.receipt()["pinned_bytes"] == 2 << 20
    # Next close() unregisters and closes both cleanly.
    pool.close()
    assert calls == [s1.address, s1.address, s2.address]
    assert pool.receipt()["segments"] == 0
    assert pool.receipt()["pinned_bytes"] == 0
    assert pool.receipt()["unregistered"] == 2


def test_host_pool_close_waits_for_inflight_register_and_invalidates_open_lease(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    entered = threading.Event()
    proceed = threading.Event()
    unregistered: list[int] = []

    def slow_register(addr: int, nbytes: int) -> bool:
        entered.set()
        proceed.wait(timeout=5.0)
        return True

    pool = ft.HostPool(name="rank 1", register=slow_register, unregister=lambda a: unregistered.append(a))
    # First lease with an existing _open segment, to verify lease.array() refuses allocation after pool.close().
    lease = pool.lease("capture")
    # Allocate one segment quickly before pausing.
    proceed.set()
    arr = lease.array((16,), np.float32)
    arr[:] = 1.5
    assert lease._open is not None

    # Now pause the next take() inside register() while close() runs concurrently.
    entered.clear()
    proceed.clear()
    take_error: list[BaseException] = []

    def do_take():
        try:
            pool.take(2 << 20)
        except BaseException as err:
            take_error.append(err)

    t_take = threading.Thread(target=do_take)
    t_take.start()
    assert entered.wait(timeout=5.0)

    close_done = threading.Event()

    def do_close():
        pool.close()
        close_done.set()

    t_close = threading.Thread(target=do_close)
    t_close.start()
    # close() MUST wait while in-flight register is still running.
    assert not close_done.wait(timeout=0.05)

    proceed.set()
    t_take.join(timeout=5.0)
    t_close.join(timeout=5.0)
    assert close_done.is_set()
    assert len(take_error) == 1 and isinstance(take_error[0], RuntimeError)

    # Both the earlier segment AND the in-flight segment were unregistered; pinned_bytes is 0.
    assert len(unregistered) == 2
    r = pool.receipt()
    assert r["closed"] is True
    assert r["segments"] == 0
    assert r["pinned_bytes"] == 0
    assert r["unregistered"] == 2

    # Existing lease with cached _open MUST refuse small allocations after close (never allocate a fresh ndarray).
    with pytest.raises(RuntimeError, match="closed"):
        lease.array((8,), np.float32)
    # Existing live view arr remains readable without segfault.
    assert float(arr[0]) == 1.5
    del arr
    gc.collect()


def test_host_pool_dma_taint_skips_unregister_and_reuse(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    unreg: list[int] = []
    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: unreg.append(a))
    lease = pool.lease("boundary")
    _ = lease.array((16,), np.float32)
    seg = lease.segments[0]
    lease.taint()

    # Tainted segment must NOT be returned to _free and must NOT be unregistered on close().
    assert seg.dma_incomplete is True
    assert seg.ident not in pool._free
    pool.close()
    assert unreg == []
    assert seg.registered is True
    r = pool.receipt()
    assert r["unregister_skipped_dma"] == 1
    assert r["unregistered"] == 0
    assert r["segments"] == 1
    assert r["pinned_bytes"] == 1 << 20

    # Clean up test fd/map after assertions by clearing taint.
    seg.dma_incomplete = False
    pool.close()
    assert unreg == [seg.address]
    assert pool.receipt()["segments"] == 0


def test_child_streamed_failed_gpu_fence_taints_lease(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    class _BadStream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def synchronize(self):
            raise RuntimeError("CUDA device-side assert during sync")

    class _DevCtx:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    fake_cp = SimpleNamespace(
        ndarray=np.ndarray,
        cuda=SimpleNamespace(Device=lambda d: _DevCtx(), get_current_stream=lambda: _BadStream()),
    )

    unreg: list[int] = []
    rank0_end, rank_end = _pair(shared=True)
    sender = ft.DataSender(rank_end, rank=1, shared=True,
                           register=lambda a, n: True, unregister=lambda a: unreg.append(a))
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=True)

    def fake_capture(ctx, **kwargs):
        lease = ft.current_lease()
        buf = lease.array((64,), np.float32)
        buf[:] = 7.0
        return {"a": buf}

    monkeypatch.setitem(group_module.OPS, "capture", fake_capture)
    ctx = SimpleNamespace(
        cp=fake_cp, rank=1, device=0, stream=_BadStream(), frame_sender=sender,
        physics_scope=SimpleNamespace(rank=lambda r, d: _DevCtx()),
        sync_seconds=0.0, sync_calls=0,
    )
    try:
        with pytest.raises(RuntimeError, match="CUDA device-side assert"):
            group_module._child_streamed(ctx, "capture", {})
        sender.close(5.0)
        assert unreg == []
        assert sender.pool.receipt()["unregister_skipped_dma"] == 1
        assert sender.pool.receipt()["registered"] == 1
    finally:
        # Clean up test resources after verification.
        for seg in list(sender.pool._segments.values()):
            seg.dma_incomplete = False
        sender.pool.close()
        receiver.close()
        rank_end.close()


def test_cuda_register_and_unregister_cuda_and_hip(monkeypatch):
    calls: list[tuple] = []
    fake_cp = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(
                is_hip=False,
                hostRegister=lambda addr, n, flags: calls.append(("cuda_reg", addr, n, flags)),
                hostUnregister=lambda addr: calls.append(("cuda_unreg", addr)),
            )
        )
    )
    monkeypatch.delenv("WOOF_HEX_FRAME_PIN", raising=False)
    monkeypatch.delenv("WOOF_HEX_FRAME_PIN_MAX_MIB", raising=False)

    reg = ft.cuda_register(fake_cp)
    unreg = ft.cuda_unregister(fake_cp)
    assert reg is not None and unreg is not None
    assert reg(0x1000, 4096) is True
    unreg(0x1000)
    assert calls == [("cuda_reg", 0x1000, 4096, 1), ("cuda_unreg", 0x1000)]

    # WOOF_HEX_FRAME_PIN=0 disables registration; cuda_unregister remains available.
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN", "0")
    assert ft.cuda_register(fake_cp) is None
    assert ft.cuda_unregister(fake_cp) is not None
    assert ft.cuda_unregister(None) is None

    # Production path with WOOF_HEX_FRAME_PIN_MAX_MIB=0: hostRegister is NEVER called and register_capped == 1.
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN", "1")
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN_MAX_MIB", "0")
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)
    calls.clear()
    with ft.HostPool(register=ft.cuda_register(fake_cp), unregister=ft.cuda_unregister(fake_cp)) as pool:
        seg = pool.take(1 << 20)
        assert not seg.registered
        assert calls == []
        assert pool.receipt()["register_capped"] == 1

    # HIP path dispatches to woof.hip_runtime.host_register / host_unregister.
    monkeypatch.delenv("WOOF_HEX_FRAME_PIN_MAX_MIB", raising=False)
    hip_calls: list[tuple] = []
    fake_hip = ModuleType("woof.hip_runtime")
    fake_hip.host_register = lambda addr, n, flags: hip_calls.append(("hip_reg", addr, n, flags))
    fake_hip.host_unregister = lambda addr: hip_calls.append(("hip_unreg", addr))
    fake_gpuwm = ModuleType("woof")
    fake_gpuwm.hip_runtime = fake_hip
    monkeypatch.setitem(sys.modules, "woof", fake_gpuwm)
    monkeypatch.setitem(sys.modules, "woof.hip_runtime", fake_hip)
    fake_hip_cp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=True)))
    assert ft.cuda_register(fake_hip_cp)(0x2000, 8192) is True
    ft.cuda_unregister(fake_hip_cp)(0x2000)
    assert hip_calls == [("hip_reg", 0x2000, 8192, 1), ("hip_unreg", 0x2000)]


# ---------------------------------------------------------------------------
# 2. WOOF_HEX_FRAME_PIN_MAX_MIB cap + DataSender/DataReceiver hygiene
# ---------------------------------------------------------------------------

def test_pin_max_mib_caps_cumulative_pinned_bytes_and_shared_sender_fd_order(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 2 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN_MAX_MIB", "4")

    events: list[tuple] = []
    reg_calls: list[tuple[int, int]] = []
    real_os_close = os.close
    sender_fds: set[int] = set()

    def spy_os_close(fd: int) -> None:
        if fd in sender_fds:
            events.append(("os_close", fd))
            sender_fds.discard(fd)
        real_os_close(fd)

    monkeypatch.setattr(ft.os, "close", spy_os_close)

    def reg(addr: int, nbytes: int) -> bool:
        reg_calls.append((addr, nbytes))
        return True

    def unreg(addr: int) -> None:
        events.append(("unregister", addr))

    rank0_end, rank_end = _pair(shared=True)
    sender = ft.DataSender(rank_end, rank=1, shared=True, register=reg, unregister=unreg)
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=True)
    try:
        assert sender.pool.pin_max_bytes == 4 << 20
        rng = np.random.default_rng(123)
        arrays = {f"f{i}": rng.standard_normal(1 << 19).astype(np.float32) for i in range(4)}  # 2 MiB each
        lease = sender.pool.lease("boundary")
        held = {k: lease.adopt(v) for k, v in arrays.items()}
        ack = sender.publish("boundary", held, lease)

        # Sender keeps its own fds open until close()!
        pinned_segs = [s for s in sender.pool._segments.values() if s.registered]
        assert len(pinned_segs) == 2
        for seg in sender.pool._segments.values():
            assert seg.fd >= 0
            sender_fds.add(seg.fd)

        receipt_before = sender.pool.receipt()
        assert len(reg_calls) == 2
        assert receipt_before["segments"] == 4
        assert receipt_before["registered"] == 2
        assert receipt_before["pinned_bytes"] == 4 << 20
        assert receipt_before["peak_pinned_bytes"] == 4 << 20
        assert receipt_before["register_capped"] == 2

        frame = receiver.frame(ack)
        delivered = frame.result()
        for name, expected in arrays.items():
            assert delivered[name].tobytes() == expected.tobytes(), name

        # Closing sender unregisters pinned segments strictly BEFORE closing their sender-owned fds,
        # while rank 0's own mmap views remain valid!
        pinned_info = [(s.address, s.fd) for s in pinned_segs]
        sender.close(10)
        for addr, fd in pinned_info:
            assert events.index(("unregister", addr)) < events.index(("os_close", fd))

        receipt_after = sender.pool.receipt()
        assert receipt_after["closed"] is True
        assert receipt_after["registered"] == 0
        assert receipt_after["pinned_bytes"] == 0
        assert receipt_after["unregistered"] == 2
        assert receipt_after["before_close"]["segments"] == 4
        assert receipt_after["before_close"]["registered"] == 2

        # Receiver views STILL readable even after receiver.close() (no UAF)!
        receiver.close()
        for name, expected in arrays.items():
            assert delivered[name].tobytes() == expected.tobytes(), name

        del delivered, frame
        gc.collect()
    finally:
        sender.close(10)
        receiver.close()
        rank_end.close()


def test_pin_max_mib_decimal_rounding_reservations_and_validation(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 2 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # Exact rational floor: 63.999... (40 nines) MiB is strictly 67,108,863 bytes and MUST NOT admit 64 MiB.
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN_MAX_MIB", "63." + "9" * 40)
    calls = []
    with ft.HostPool(register=lambda a, n: calls.append((a, n)) or True, unregister=lambda a: None) as pool:
        assert pool.pin_max_bytes == (64 << 20) - 1
        s = pool.take(64 << 20)
        assert not s.registered
        assert calls == []

    # Concurrent reservation must NOT inflate peak_pinned_bytes when one registration returns False.
    monkeypatch.setenv("WOOF_HEX_FRAME_PIN_MAX_MIB", "4")
    both_inside = threading.Barrier(2)
    idx = [0]
    idx_lock = threading.Lock()

    def race_reg(addr: int, nbytes: int) -> bool:
        with idx_lock:
            me = idx[0]
            idx[0] += 1
        both_inside.wait(timeout=5.0)
        return me == 0  # first succeeds, second returns False

    with ft.HostPool(register=race_reg, unregister=lambda a: None) as pool:
        t1 = threading.Thread(target=lambda: pool.take(2 << 20))
        t2 = threading.Thread(target=lambda: pool.take(2 << 20))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert pool.pinned_bytes == 2 << 20
        assert pool.peak_pinned_bytes == 2 << 20

    # Invalid values refused cleanly (including negative zero, negative tiny exponent, fractions, and huge exponent).
    for bad in ("-1", "-0", "-1e-9999", "1/2", "1e308", "nan", "inf", "abc"):
        monkeypatch.setenv("WOOF_HEX_FRAME_PIN_MAX_MIB", bad)
        with pytest.raises(ValueError, match="WOOF_HEX_FRAME_PIN_MAX_MIB"):
            ft.HostPool()


@pytest.mark.parametrize("shared", [True, False])
def test_data_sender_close_unregisters_and_rejects_late_publish(monkeypatch, shared):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 2 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    monkeypatch.setenv("WOOF_HEX_WIRE_PROBE_MIB", "0")

    reg_addrs: list[int] = []
    unreg_addrs: list[int] = []
    rank0_end, rank_end = _pair(shared=shared)
    sender = ft.DataSender(rank_end, rank=2, shared=shared,
                           register=lambda addr, n: reg_addrs.append(addr) or True,
                           unregister=lambda addr: unreg_addrs.append(addr),
                           codec_threads=1)
    receiver = ft.DataReceiver(rank0_end, rank=2, shared=shared)
    try:
        arr = np.arange(1 << 16, dtype=np.float32)
        lease = sender.pool.lease("boundary")
        ack = sender.publish("boundary", {"x": lease.adopt(arr)}, lease)
        got = receiver.frame(ack).result()
        assert got["x"].tobytes() == arr.tobytes()
        del got
        gc.collect()
    finally:
        receiver.begin_close()
        sender.close(10)
        receiver.close()
        rank_end.close()
    assert reg_addrs and unreg_addrs == reg_addrs
    assert receiver.failure is None
    rec = sender.receipt()
    assert rec["failure"] is None
    assert rec["pool"]["closed"] is True
    assert rec["pool"]["pinned_bytes"] == 0

    # Publishing after close fails cleanly with FrameTransportError.
    with pytest.raises(ft.FrameTransportError, match="closing"):
        sender.publish("capture", {}, SimpleNamespace())


def test_receiver_close_fails_pending_tcp_frame_and_no_staging_reuse_on_external_alias(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    monkeypatch.setenv("WOOF_HEX_WIRE_PROBE_MIB", "0")

    # 1. Announced TCP frame whose body never arrives must fail its futures on receiver.close() (never strand).
    rank0_end, rank_end = _pair(shared=False)
    receiver = ft.DataReceiver(rank0_end, rank=4, shared=False)
    try:
        ack = ft.FrameAck(rank=4, frame=1, kind="capture", lease=1, order=["theta"], shared=False,
                          fields={"theta": ("<f4", [4])})
        frame = receiver.frame(ack)
        fut = frame.field("theta")
        assert not fut.done()
        receiver.close()
        assert fut.done()
        with pytest.raises(ft.FrameTransportError, match="closed"):
            fut.result(timeout=1.0)
        with pytest.raises(ft.FrameTransportError, match="closed"):
            receiver.frame(ack)
    finally:
        receiver.close()
        rank_end.close()

    # 2. Releasing a field from a TCP RankFrame MUST NOT recycle it into StagingGroup while external alias exists.
    rank0_end, rank_end = _pair(shared=False)
    budget = ft.StagingGroup(1, budget=8 << 20)
    sender = ft.DataSender(rank_end, rank=5, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(rank0_end, rank=5, shared=False, budget_group=budget)
    try:
        a1 = np.full((1024,), 11.0, dtype=np.float32)
        lease1 = sender.pool.lease("capture")
        f1 = receiver.frame(sender.publish("capture", {"theta": lease1.adopt(a1)}, lease1))
        kept = f1.field("theta").result(timeout=10)
        f1.release("theta")
        # Send second frame of identical shape with different bytes; kept MUST NOT be overwritten!
        a2 = np.full((1024,), 22.0, dtype=np.float32)
        lease2 = sender.pool.lease("capture")
        f2 = receiver.frame(sender.publish("capture", {"theta": lease2.adopt(a2)}, lease2))
        second = f2.field("theta").result(timeout=10)
        assert np.all(kept == 11.0)
        assert np.all(second == 22.0)
        assert kept is not second
    finally:
        receiver.begin_close()
        sender.close(10)
        receiver.close()
        rank_end.close()


# ---------------------------------------------------------------------------
# 3. WOOF_HEX_BOUNDARY_SERIAL=1: sequential rank-by-rank collect_owned
# ---------------------------------------------------------------------------

def test_boundary_serial_env_parsing(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_BOUNDARY_SERIAL", raising=False)
    assert group_module.boundary_serial_enabled() is False
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", "0")
    assert group_module.boundary_serial_enabled() is False
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", "1")
    assert group_module.boundary_serial_enabled() is True
    for bad in ("2", "true", "yes", ""):
        monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", bad)
        with pytest.raises(ValueError, match="WOOF_HEX_BOUNDARY_SERIAL"):
            group_module.boundary_serial_enabled()


def test_serial_override_refused_for_non_collect_owned():
    pg = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    pg.failed, pg.failure = False, None
    with pytest.raises(ValueError, match="only supported for collect_owned"):
        pg.call("advance", serial=True)

    tg = group_module.ThreadRankGroup([SimpleNamespace(rank=0)], [0], cp=None, physics_scope=None, streams=None)
    with pytest.raises(ValueError, match="only supported for collect_owned"):
        tg.call("advance", serial=True)


def test_process_group_serial_boundary_matches_parallel_and_runs_one_rank_at_a_time(monkeypatch):
    """ProcessRankGroup.call('collect_owned') with WOOF_HEX_BOUNDARY_SERIAL=1 collects ranks 0..3
    strictly one at a time (max_active == 1) and yields a byte-identical boundary record vs parallel."""
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    n_ranks = 4
    layouts = base._layouts(n_ranks)
    collected_ref, _, _ = base._collections(layouts)
    expected_record = _dumps(identity.reconstruct_boundary(layouts, collected_ref, proof=base.legacy.proof))

    rank_stacks = []
    original = identity.collect_owned

    def _capture_stack(layouts_, rank, stack):
        rank_stacks.append(stack)
        return original(layouts_, rank, stack)

    monkeypatch.setattr(base, "collect_owned", _capture_stack)
    base._collections(layouts)
    assert len(rank_stacks) == n_ranks

    def run_mode(serial_flag: str):
        monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", serial_flag)
        group = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
        group.size, group.failed, group.failure = n_ranks, False, None
        group.sync_seconds, group.sync_calls = [0.0] * n_ranks, [0] * n_ranks
        group.abort = lambda reason: setattr(group, "failed", True)

        state_lock = threading.Lock()
        active = 0
        max_active = 0
        trace: list[tuple[str, int]] = []
        senders: list[ft.DataSender] = []
        step_links, data_sockets, threads = {}, {}, []

        def enter(rank: int):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
                trace.append(("start", rank))

        def leave(rank: int):
            nonlocal active
            with state_lock:
                trace.append(("end", rank))
                active -= 1

        for rank in range(1, n_ranks):
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            step_links[rank] = Link(parent, timeout=30, name=f"step-0-{rank}")
            data_parent, data_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            data_sockets[rank] = data_parent

            def serve(rank=rank, link=Link(child, timeout=30, name=f"step-{rank}-0"), data=data_child):
                sender = ft.DataSender(data, rank=rank, shared=True,
                                       register=lambda a, n: True, unregister=lambda a: None)
                senders.append(sender)
                try:
                    while True:
                        message = link.recv()
                        if message[0] == "close":
                            return
                        _, name, kwargs = message
                        assert name == "collect_owned" and kwargs.pop("_frame_stream") is True
                        enter(rank)
                        try:
                            time.sleep(0.03)
                            lease = sender.pool.lease("boundary")
                            header, hosts = identity.collect_owned_deferred(
                                layouts, rank, rank_stacks[rank], lambda v: lease.adopt(v))
                            header["form"] = "local"
                            ack = sender.publish("boundary", hosts, lease, header=header)
                        finally:
                            leave(rank)
                        link.send(("ok", ack, (0.0, 0)))
                finally:
                    sender.close(10)
                    data.close()
                    link.close()

            t = threading.Thread(target=serve, daemon=True)
            t.start()
            threads.append(t)

        group.group = SimpleNamespace(step_links=step_links, data_sockets=data_sockets)
        group._open_frame_links(None)

        def local_collect():
            enter(0)
            try:
                time.sleep(0.03)
                header, hosts = identity.collect_owned_deferred(
                    layouts, 0, rank_stacks[0], lambda v: np.array(v))
                header["form"] = "local"

                class _Local:
                    def __init__(self, h, a):
                        self.header = h
                        self._a = a

                    def field(self, name):
                        from concurrent.futures import Future
                        fut = Future()
                        fut.set_result(self._a[name])
                        return fut

                return _Local(header, hosts)
            finally:
                leave(0)

        monkeypatch.setattr(group, "_local_collect", local_collect)
        try:
            collected = group.call("collect_owned")
            record = _dumps(identity.reconstruct_boundary(layouts, collected, proof=base.legacy.proof))
            del collected
            gc.collect()
        finally:
            for receiver in group.receivers.values():
                receiver.begin_close()
            for rank in range(1, n_ranks):
                step_links[rank].send(("close",))
            for t in threads:
                t.join(timeout=10)
            for receiver in group.receivers.values():
                receiver.close()
            for rank in range(1, n_ranks):
                step_links[rank].close()
        assert group.failed is False
        return record, max_active, trace, senders

    par_record, par_max_active, _, par_senders = run_mode("0")
    ser_record, ser_max_active, ser_trace, ser_senders = run_mode("1")

    assert par_record == expected_record
    assert ser_record == expected_record
    assert ser_record == par_record
    assert par_max_active >= 2
    assert ser_max_active == 1
    assert ser_trace == [
        ("start", 0), ("end", 0),
        ("start", 1), ("end", 1),
        ("start", 2), ("end", 2),
        ("start", 3), ("end", 3),
    ]
    for sender in par_senders + ser_senders:
        r = sender.pool.receipt()
        assert r["closed"] is True
        assert r["registered"] == 0
        assert r["pinned_bytes"] == 0
        assert r["unregistered"] >= 1


def test_process_group_serial_stops_on_rank_error_without_contacting_later_ranks(monkeypatch):
    n_ranks = 3
    group = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    group.size, group.failed, group.failure = n_ranks, False, None
    group.sync_seconds, group.sync_calls = [0.0] * n_ranks, [0] * n_ranks
    group.receivers = {}
    aborted: list[str] = []

    def _abort(reason):
        aborted.append(reason)
        group.failed = True
        group.failure = reason

    group.abort = _abort
    seen: list[int] = []
    step_links, threads = {}, []
    for rank in (1, 2):
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        step_links[rank] = Link(parent, timeout=10, name=f"step-0-{rank}")

        def serve(rank=rank, link=Link(child, timeout=10, name=f"step-{rank}-0")):
            try:
                msg = link.recv()
                if msg[0] == "close":
                    return
                seen.append(rank)
                if rank == 1:
                    link.send(("error", "boom on rank 1", "tb"))
                else:
                    link.send(("ok", {"rank": rank}, (0.0, 0)))
            finally:
                link.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        threads.append(t)

    group.group = SimpleNamespace(step_links=step_links)
    monkeypatch.setattr(group, "_local", lambda name, kwargs, after=None: {"rank": 0})
    try:
        with pytest.raises(group_module.RankProcessFailed, match="boom on rank 1"):
            group.call("collect_owned", serial=True)
        assert seen == [1]
        assert group.failed is True
        assert aborted
    finally:
        step_links[2].send(("close",))
        for t in threads:
            t.join(timeout=5)
        for link in step_links.values():
            link.close()


def test_samehost_ranks_and_thread_group_serial_collect_owned(monkeypatch):
    class _DummyTransport:
        def __init__(self):
            self.aborted = []

        def abort(self, reason):
            self.aborted.append(reason)

    transport = _DummyTransport()
    lock = threading.Lock()
    active = 0
    max_active = 0
    order: list[tuple[str, int]] = []
    # Include signed zero and NaN payload bit patterns to verify 0-bit difference.
    payloads = [
        np.array([-0.0, 1.25], dtype=np.float64),
        np.frombuffer((0x7FF8000000001234).to_bytes(8, "little"), dtype=np.float64).copy(),
        np.array([3.5, -7.25], dtype=np.float64),
    ]

    def op(rank: int):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            order.append(("start", rank))
        time.sleep(0.02)
        with lock:
            order.append(("end", rank))
            active -= 1
        return payloads[rank].copy()

    with SameHostRanks([0, 1, 2], transport) as ranks:
        par = ranks.call(op)
        max_active = 0
        order.clear()
        ser = ranks._call_serial(op)
        assert [a.tobytes() for a in ser] == [a.tobytes() for a in par]
        assert max_active == 1
        assert order == [
            ("start", 0), ("end", 0),
            ("start", 1), ("end", 1),
            ("start", 2), ("end", 2),
        ]

    # ThreadRankGroup.call("collect_owned") honors WOOF_HEX_BOUNDARY_SERIAL=1 via _call_serial.
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", "1")
    seen_mode: list[str] = []

    class _SpyRanks:
        failed = False

        def call(self, fn):
            seen_mode.append("parallel")
            return [fn(r) for r in range(2)]

        def _call_serial(self, fn):
            seen_mode.append("serial")
            return [fn(r) for r in range(2)]

    monkeypatch.setitem(group_module.OPS, "collect_owned", lambda ctx: {"rank": ctx.rank})
    tgroup = group_module.ThreadRankGroup(
        [SimpleNamespace(rank=0), SimpleNamespace(rank=1)], [0, 1], cp=None, physics_scope=None, streams=None
    )
    tgroup.ranks = _SpyRanks()
    assert tgroup.call("collect_owned") == [{"rank": 0}, {"rank": 1}]
    assert seen_mode == ["serial"]
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_SERIAL", "0")
    assert tgroup.call("collect_owned") == [{"rank": 0}, {"rank": 1}]
    assert seen_mode == ["serial", "parallel"]


def test_v3_dma_pending_blocks_close_concurrent_publish_and_receiver_settlement(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # 1. HostPool.close() MUST wait while a lease has active GPU DMA pending; taint prevents unregister.
    unreg: list[int] = []
    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: unreg.append(a))
    lease = pool.lease("boundary")
    lease.mark_dma_pending()
    _ = lease.array((16,), np.float32)
    seg = lease.segments[0]

    close_done = threading.Event()
    t_close = threading.Thread(target=lambda: (pool.close(), close_done.set()))
    t_close.start()
    assert not close_done.wait(timeout=0.05)
    assert unreg == []

    # Simulate unconfirmed DMA fence failure -> taint unblocks close() without unregistering.
    lease.taint()
    t_close.join(timeout=5.0)
    assert close_done.is_set()
    assert unreg == []
    assert pool.receipt()["unregister_skipped_dma"] == 1
    assert seg in ft._DMA_RETAINED_SEGMENTS
    # Cleanup test-only retained segment after assertion.
    with ft._RETAINED_LOCK:
        ft._DMA_RETAINED_SEGMENTS.remove(seg)
    seg.dma_incomplete = False
    pool.close()
    assert unreg == [seg.address]

    # 2. Concurrent DataSender.publish() produces unique frame IDs (never duplicate IDs).
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    monkeypatch.setenv("WOOF_HEX_WIRE_PROBE_MIB", "0")
    r0_end, r1_end = _pair(shared=False)
    sender = ft.DataSender(r1_end, rank=1, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(r0_end, rank=1, shared=False)
    try:
        barrier = threading.Barrier(2)
        acks = [None, None]

        def pub(i: int):
            l = sender.pool.lease("capture")
            arr = np.full((64,), float(i), dtype=np.float32)
            barrier.wait(timeout=5.0)
            acks[i] = sender.publish("capture", {"v": l.adopt(arr)}, l)

        ts = [threading.Thread(target=pub, args=(i,)) for i in (0, 1)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
        assert sorted(a.frame for a in acks) == [1, 2]
        frames = [receiver.frame(a) for a in acks]
        for f in frames:
            f.result()
    finally:
        receiver.begin_close()
        sender.close(10)
        receiver.close()
        r1_end.close()

    # 3. RankFrame.fail() concurrent with already-completed field does NOT raise InvalidStateError and fails pending.
    r0_end, r1_end = _pair(shared=False)
    budget = ft.StagingGroup(1, budget=1 << 20)
    receiver = ft.DataReceiver(r0_end, rank=3, shared=False, budget_group=budget)
    try:
        ack = ft.FrameAck(rank=3, frame=1, kind="capture", lease=1, order=["x", "y"], shared=False,
                          fields={"x": ("<f4", [4]), "y": ("<f4", [4])})
        frame = receiver.frame(ack)
        receiver._staging(frame, "x", 16)
        frame.field("x").set_result(np.zeros(4, dtype=np.float32))
        receiver.close()
        assert frame.field("x").done() and frame.field("x").exception() is None
        assert frame.field("y").done()
        with pytest.raises(ft.FrameTransportError):
            frame.field("y").result()
        # Staging charges and receiver._frames must be cleared on close!
        assert receiver.staged == 0
        assert budget.staged == 0
        assert receiver._frames == {}
    finally:
        receiver.close()
        r1_end.close()

    # 4. Segment.__init__ closes fd cleanly if address probe raises MemoryError.
    real_frombuffer = ft.np.frombuffer
    closed_fds: list[int] = []
    real_close = ft.os.close

    def spy_close(fd: int):
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(ft.os, "close", spy_close)
    monkeypatch.setattr(ft.np, "frombuffer", lambda *a, **k: (_ for _ in ()).throw(MemoryError("probe oom")))
    fd = os.memfd_create("probe-fail")
    os.ftruncate(fd, 4096)
    with pytest.raises(MemoryError, match="probe oom"):
        ft.Segment(99, 4096, fd=fd)
    monkeypatch.setattr(ft.np, "frombuffer", real_frombuffer)
    monkeypatch.setattr(ft.os, "close", real_close)
    assert fd in closed_fds


def test_process_group_close_orderly_eof_and_late_data_failure_propagation():
    # 1. Real ProcessRankGroup.close() with orderly idle worker EOF selects session.finish() and failed=False.
    r0_data, r1_data = _pair(shared=True)
    p_step, c_step = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    session_calls: list[str] = []

    pg = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    pg.size, pg.started, pg.failed, pg.failure = 2, True, False, None
    pg.remote = [1]
    pg.ctx = SimpleNamespace(transport=None)
    pg.session = SimpleNamespace(finish=lambda: session_calls.append("finish"),
                                 kill=lambda: session_calls.append("kill"))
    pg.receivers = {1: ft.DataReceiver(r0_data, rank=1, shared=True, on_failure=pg._data_failed)}
    pg.group = SimpleNamespace(
        step_links={1: Link(p_step, timeout=10, name="step-0-1")},
        rank0_responded=lambda: None,
        join=lambda timeout: {1: 0},
        kill=lambda: None,
        close=lambda: p_step.close(),
        failure=None,
    )

    def child():
        link = Link(c_step, timeout=10, name="step-1-0")
        try:
            msg = link.recv()
            assert msg[0] == "close"
            r1_data.close()  # EOF before receiver.close() runs!
            link.send(("closed", {"rank": 1, "exit_code": 0}))
        finally:
            link.close()

    t = threading.Thread(target=child)
    t.start()
    pg.close()
    t.join(timeout=5.0)
    assert pg.failed is False
    assert session_calls == ["finish"]

    # 2. Late _data_failed() MUST raise from ProcessRankGroup.close() rather than returning normally.
    p_step2, c_step2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pg2 = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    pg2.size, pg2.started, pg2.failed, pg2.failure = 2, True, False, None
    pg2.remote = []
    pg2.ctx = SimpleNamespace(transport=None)
    pg2.receivers = {}
    pg2.group = SimpleNamespace(
        step_links={1: Link(p_step2, timeout=10, name="step-0-1")},
        rank0_responded=lambda: None,
        join=lambda timeout: {1: 1},
        kill=lambda: None,
        close=lambda: p_step2.close(),
        failure=None,
    )
    pg2._data_failed("late data link break")

    def child2():
        link = Link(c_step2, timeout=10, name="step-1-0")
        try:
            link.recv()
            link.send(("closed", {"rank": 1, "exit_code": 1}))
        finally:
            link.close()

    t2 = threading.Thread(target=child2)
    t2.start()
    with pytest.raises(RuntimeError, match="late data link break"):
        pg2.close()
    t2.join(timeout=5.0)

    # 3. Coordinator abort() followed by plain close() (samehost_forecast_v841 finally pattern)
    #    MUST NOT mask the coordinator's original exception with a close-time RuntimeError!
    p_step3, c_step3 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pg3 = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    pg3.size, pg3.started, pg3.failed, pg3.failure = 2, True, False, None
    pg3.remote = []
    pg3.ctx = SimpleNamespace(transport=None)
    pg3.receivers = {}
    pg3.group = SimpleNamespace(
        step_links={1: Link(p_step3, timeout=10, name="step-0-1")},
        rank0_responded=lambda: None,
        abort=lambda reason: None,
        join=lambda timeout: {1: 1},
        kill=lambda: None,
        close=lambda: p_step3.close(),
        failure=None,
    )

    def child3():
        link = Link(c_step3, timeout=10, name="step-1-0")
        try:
            link.recv()
            link.send(("closed", {"rank": 1, "exit_code": 1}))
        finally:
            link.close()

    t3 = threading.Thread(target=child3)
    t3.start()
    with pytest.raises(ValueError, match="original forecast error"):
        try:
            raise ValueError("original forecast error")
        except BaseException as err:
            pg3.abort(f"coordinator: {type(err).__name__}: {err}")
            raise
        finally:
            pg3.close()
    t3.join(timeout=5.0)


def test_v4_atomicity_retained_pin_base_view_bad_nbytes_and_close_deadline(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # 1. Concurrent mark_dma_done() on lease A MUST NOT double-decrement _active_dma while lease B is pending.
    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: None)
    la = pool.lease("boundary")
    lb = pool.lease("boundary")
    la.mark_dma_pending()
    lb.mark_dma_pending()
    barrier = threading.Barrier(2)
    ts = [threading.Thread(target=lambda: (barrier.wait(timeout=5.0), la.mark_dma_done())) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=5.0)
    assert pool._active_dma == 1 and lb._dma_pending is True
    lb.mark_dma_done()
    assert pool._active_dma == 0
    pool.close()

    # 2. Failed unregister roots segment in _PINNED_RETAINED_SEGMENTS, refuses base=segment.map view, and removes on retry.
    fail = [True]

    def unreg_retry(addr: int):
        if fail[0]:
            fail[0] = False
            raise RuntimeError("transient unreg fail")

    pool2 = ft.HostPool(name="rank 2", register=lambda a, n: True, unregister=unreg_retry)
    seg = pool2.take(1 << 20)
    pool2.close()
    assert seg in ft._PINNED_RETAINED_SEGMENTS
    with pytest.raises(RuntimeError, match="closed"):
        seg.view(0, np.float32, (4,), base=seg.map)
    pool2.close()
    assert seg not in ft._PINNED_RETAINED_SEGMENTS

    # 3. Segment.__init__ closes caller fd even if nbytes conversion fails before mmap.
    closed_fds: list[int] = []
    real_close = ft.os.close
    monkeypatch.setattr(ft.os, "close", lambda fd: (closed_fds.append(fd), real_close(fd)))
    fd = os.memfd_create("bad-nbytes")
    os.ftruncate(fd, 4096)
    with pytest.raises(ValueError):
        ft.Segment(1, "not-an-int", fd=fd)
    monkeypatch.setattr(ft.os, "close", real_close)
    assert fd in closed_fds

    # 4. DataSender.close(timeout) respects deadline when a publisher is blocked in register().
    entered = threading.Event()
    release = threading.Event()

    def blocked_reg(addr: int, nbytes: int) -> bool:
        entered.set()
        release.wait(timeout=5.0)
        return True

    r0_end, r1_end = _pair(shared=True)
    sender = ft.DataSender(r1_end, rank=1, shared=True, register=blocked_reg, unregister=lambda a: None)
    receiver = ft.DataReceiver(r0_end, rank=1, shared=True)
    pub_err: list[BaseException] = []

    def do_pub():
        try:
            lease = sender.pool.lease("capture")
            sender.publish("capture", {"a": np.zeros(8, dtype=np.float32)}, lease)
        except BaseException as err:
            pub_err.append(err)

    t_pub = threading.Thread(target=do_pub)
    t_pub.start()
    assert entered.wait(timeout=5.0)
    t0 = time.monotonic()
    sender.close(timeout=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert sender.failure is not None
    release.set()
    t_pub.join(timeout=5.0)
    sender.close(timeout=5.0)
    receiver.close()
    r1_end.close()


def test_v5_pre_enqueue_ack_interrupted_register_and_receiver_drain(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    monkeypatch.setenv("WOOF_HEX_WIRE_PROBE_MIB", "0")

    # 1. If FrameAck construction raises in TCP publish(), nothing is enqueued on _queue.
    r0_end, r1_end = _pair(shared=False)
    sender = ft.DataSender(r1_end, rank=1, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(r0_end, rank=1, shared=False)
    real_ack = ft.FrameAck
    try:
        monkeypatch.setattr(ft, "FrameAck", lambda **k: (_ for _ in ()).throw(MemoryError("ack oom")))
        lease = sender.pool.lease("capture")
        with pytest.raises(MemoryError, match="ack oom"):
            sender.publish("capture", {"a": lease.adopt(np.zeros(8, dtype=np.float32))}, lease)
        assert len(sender._queue) == 0
        lease.release()
    finally:
        monkeypatch.setattr(ft, "FrameAck", real_ack)
        receiver.begin_close()
        sender.close(5.0)
        receiver.close()
        r1_end.close()

    # 2. KeyboardInterrupt inside register() conservatively treats segment as registered and unregisters on rollback.
    unreg_addrs: list[int] = []

    def reg_then_interrupt(addr: int, nbytes: int) -> bool:
        raise KeyboardInterrupt("interrupted right after hostRegister")

    pool = ft.HostPool(name="rank 1", register=reg_then_interrupt, unregister=lambda a: unreg_addrs.append(a))
    with pytest.raises(KeyboardInterrupt):
        pool.take(1 << 20)
    assert len(unreg_addrs) == 1
    assert pool.receipt()["segments"] == 0
    assert pool.receipt()["pinned_bytes"] == 0
    pool.close()

    # 3. DataReceiver.drain() completes an in-flight TCP frame cleanly before close().
    r0_end, r1_end = _pair(shared=False)
    sender = ft.DataSender(r1_end, rank=2, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(r0_end, rank=2, shared=False)
    try:
        arr = np.arange(256, dtype=np.float32)
        lease = sender.pool.lease("capture")
        ack = sender.publish("capture", {"x": lease.adopt(arr)}, lease)
        frame = receiver.frame(ack)
        got = frame.result()
        assert got["x"].tobytes() == arr.tobytes()
        receiver.begin_close()
        receiver.drain(timeout=5.0)
        receiver.close()
        assert receiver.closed_unfinished == 0
        assert receiver.failure is None
    finally:
        sender.close(5.0)
        receiver.close()
        r1_end.close()




