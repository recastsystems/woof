"""Regression tests for Track 7: Zero-Stall Async History I/O + Single-FD Pooled frame_transport.

Covers:
1. Pooled slab-arena HostPool bounding FDs and CUDA registrations (<= 16 FDs per rank instead of 224)
   while keeping 0 persistent receiver mapping FDs via ``trackfd=False``.
2. Multi-lease shared-arena sub-allocation, coalescing free-interval reuse across history/boundary
   sizes, and strict per-lease interval checking in ``Lease.locate()`` (including negative strides,
   scalars, zero-size arrays, and sibling-lease isolation).
3. Failure causality: ``DataReceiver.frame()``, ``_map_frame()``, ``_serve()``, ``DataSender.publish()``,
   and ``begin_close()`` surfacing ``EMFILE`` / ``OSError`` / ``MSG_CTRUNC`` rather than masking them
   behind generic closure errors, plus short ``send_fds`` handling.
4. ``_AsyncBoundaryWriter`` releasing completed payloads immediately (weakref regression) and bounding
   in-flight boundaries before ``collect_owned``.
5. ``_AsyncHistoryWriter`` pipelined build/completion decoupling: dropping input frame leases before
   whole-file SHA-256 completes and avoiding build-worker starvation while preserving deterministic
   records, hashes, and ``history-ready.jsonl``.
6. ``store_record.follow()`` / ``record_forecast()`` enforcing ``.history-durable-v1`` per-file marker
   validation on F000 and terminal scans while preserving legacy unmarked-folder behavior.
7. ``_assemble_streamed()`` validating ``build_all(layouts)`` once per frame instead of once per field.
"""
from __future__ import annotations

import errno
import gc
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from woof.hex import frame_transport as ft
from woof.hex import store_record
from woof.hex.drivers import samehost_forecast_v841 as samehost
from woof.hex.drivers import samehost_identity_v841 as identity


def _unix_pair():
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)


def _count_open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


# ---------------------------------------------------------------------------
# 1. FD-count regression: <= 16 FDs per rank instead of 224 + 0 receiver FDs
# ---------------------------------------------------------------------------

def test_pooled_arena_fd_count_stays_bounded_for_224_arrays_and_zero_receiver_fds(monkeypatch):
    # Exercise 224 arrays of 512 KiB each (112 MiB total) with 4 MiB base arena growing 4x up to 32 MiB:
    # 4 + 16 + 32 + 32 + 32 = 116 MiB => 5 arenas (<= 16 FDs!), vs 224 per-array segments if unpooled.
    monkeypatch.setattr(ft, "_DEFAULT_SEGMENT_BYTES", 4 << 20)
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 4 << 20)
    monkeypatch.setattr(ft, "ARENA_MAX_BYTES", 32 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    reg_calls: list[tuple[int, int]] = []
    unreg_calls: list[int] = []
    rank0_end, rank_end = _unix_pair()
    sender = ft.DataSender(
        rank_end, rank=1, shared=True,
        register=lambda a, n: reg_calls.append((a, n)) or True,
        unregister=lambda a: unreg_calls.append(a),
    )
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=True)
    try:
        fds_before = _count_open_fds()
        lease = sender.pool.lease("boundary")
        expected: dict[str, bytes] = {}
        held = {}
        for i in range(224):
            arr = lease.array((128, 1024), np.float32)  # 512 KiB each
            arr.fill(float(i + 1))
            name = f"field_{i:03d}"
            held[name] = arr
            if i in (0, 1, 111, 223):
                expected[name] = arr.tobytes()
        ack = sender.publish("boundary", held, lease)
        del held

        receipt = sender.pool.receipt()
        assert receipt["segments"] <= 16, f"FD explosion regression: {receipt['segments']} segments"
        assert receipt["segments"] <= 6
        assert len(reg_calls) == receipt["segments"]

        frame = receiver.frame(ack)
        delivered = frame.result()
        for name, raw in expected.items():
            assert delivered[name].tobytes() == raw, name

        # Sender keeps 1 fd per arena; receiver closes received fd and maps with trackfd=False (0 persistent fds).
        # Python before 3.13 has no trackfd: every mapping (the sender's and the receiver's) keeps its own copy of
        # the descriptor, so each arena holds 3 there.  Still a fixed count per arena, never one per array.
        if fds_before > 0:
            fds_after_map = _count_open_fds()
            per_arena = 1 if sys.version_info >= (3, 13) else 3
            # Total open FDs added across BOTH sender + receiver in this single process.
            assert fds_after_map - fds_before <= per_arena * receipt["segments"] + 2

        del delivered, frame
        gc.collect()

        # Wait briefly for async return thread to return lease to sender.
        deadline = time.monotonic() + 120
        while sender.pool.receipt()["leases_out"] > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sender.pool.receipt()["leases_out"] == 0

        # A second 224-array frame of DIFFERENT shapes MUST reuse the existing arenas with ZERO new FDs!
        segs_before_reuse = sender.pool.receipt()["segments"]
        lease2 = sender.pool.lease("capture")
        held2 = {}
        for i in range(112):
            arr = lease2.array((256, 1024), np.float32)  # 1 MiB each (different size class!)
            arr.fill(float(1000 + i))
            held2[f"h_{i:03d}"] = arr
        ack2 = sender.publish("capture", held2, lease2)
        del held2
        assert sender.pool.receipt()["segments"] == segs_before_reuse
        assert len(reg_calls) == segs_before_reuse

        frame2 = receiver.frame(ack2)
        delivered2 = frame2.result()
        assert float(delivered2["h_000"][0, 0]) == 1000.0
        assert float(delivered2["h_111"][0, 0]) == 1111.0
        del delivered2, frame2
        gc.collect()
    finally:
        sender.close(10.0)
        receiver.close()
        rank_end.close()
    assert len(unreg_calls) == len(reg_calls)
    assert sender.pool.receipt()["pinned_bytes"] == 0
    assert sender.pool.receipt()["segments"] == 0


def test_default_64mib_pool_packs_large_36mib_fields_into_shared_arenas(monkeypatch):
    # At default SEGMENT_BYTES=64 MiB, old Lease.array() gave EVERY >=32 MiB array its own memfd!
    # Verify 4 x 36 MiB = 144 MiB packs into <= 2 arenas (64 MiB + 256 MiB), NOT 4 separate memfds.
    monkeypatch.setattr(ft, "ARENA_MAX_BYTES", 256 << 20)
    reg_calls = []
    unreg_calls = []
    with ft.HostPool(
        name="rank 1",
        register=lambda a, n: reg_calls.append((a, n)) or True,
        unregister=lambda a: unreg_calls.append(a),
    ) as pool:
        lease = pool.lease("capture")
        arrays = [lease.array((9 << 20,), np.float32) for _ in range(4)]  # 4 x 36 MiB = 144 MiB
        assert pool.receipt()["segments"] <= 2
        assert len(reg_calls) == pool.receipt()["segments"]
        del arrays
        lease.release()
    assert len(unreg_calls) == len(reg_calls)


# ---------------------------------------------------------------------------
# 2. Multi-lease shared-arena isolation, negative strides, scalars, empty
# ---------------------------------------------------------------------------

def test_shared_arena_concurrent_leases_and_strict_locate(monkeypatch):
    monkeypatch.setattr(ft, "_DEFAULT_SEGMENT_BYTES", 4 << 20)
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 4 << 20)
    monkeypatch.setattr(ft, "ARENA_MAX_BYTES", 4 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    rank0_end, rank_end = _unix_pair()
    sender = ft.DataSender(rank_end, rank=1, shared=True)
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=True)
    try:
        lease_a = sender.pool.lease("capture")
        lease_b = sender.pool.lease("capture")

        a_arr = lease_a.array((1024,), np.float32)
        a_arr[:] = np.arange(1024, dtype=np.float32)
        b_arr = lease_b.array((1024,), np.float32)
        b_arr[:] = np.arange(1024, dtype=np.float32) + 5000.0

        # Both leases MUST share the exact same single 4 MiB arena.
        assert sender.pool.receipt()["segments"] == 1
        assert lease_a.segments[0] is lease_b.segments[0]

        # Strict interval isolation: lease_b MUST NOT claim lease_a's array!
        assert lease_a.locate(a_arr) is not None
        assert lease_b.locate(a_arr) is None
        assert lease_a.locate(b_arr) is None
        assert lease_b.locate(b_arr) is not None

        # Negative-stride view wholly inside lease_a is accepted; scalar & empty arrays work cleanly.
        rev = a_arr[::-1]
        assert lease_a.locate(rev) is not None
        assert lease_b.locate(rev) is None
        scalar = lease_a.array((), np.float64)
        scalar[...] = 42.25
        empty = lease_a.array((0, 4), np.float32)
        assert lease_a.locate(scalar) is not None
        assert lease_a.locate(empty) is not None

        # Adopting lease_a's array into lease_b MUST copy it into lease_b's own region!
        adopted = lease_b.adopt(a_arr)
        assert adopted is not a_arr
        assert lease_b.locate(adopted) is not None

        ack_a = sender.publish("capture", {"a": a_arr, "rev": rev, "scalar": scalar, "empty": empty}, lease_a)
        ack_b = sender.publish("capture", {"b": b_arr, "copied_a": adopted}, lease_b)

        frame_a = receiver.frame(ack_a)
        frame_b = receiver.frame(ack_b)
        res_a = frame_a.result()
        res_b = frame_b.result()

        # Keep a sliced memoryview alias of frame_a while dropping frame_b entirely.
        alias_a = memoryview(res_a["a"][10:20])
        assert res_a["rev"][0] == 1023.0
        assert float(res_a["scalar"]) == 42.25
        assert res_a["empty"].shape == (0, 4)
        assert res_b["copied_a"][5] == 5.0

        del res_b, frame_b
        gc.collect()
        deadline = time.monotonic() + 120
        while lease_b.ident in sender.pool.leases_out and time.monotonic() < deadline:
            time.sleep(0.01)
        # Lease B returned while Lease A is STILL held by alias_a!
        assert lease_b.ident not in sender.pool.leases_out
        assert lease_a.ident in sender.pool.leases_out

        # Allocate Lease C into Lease B's freed region: must NOT corrupt alias_a!
        lease_c = sender.pool.lease("capture")
        c_arr = lease_c.array((1024,), np.float32)
        c_arr.fill(-999.0)
        assert sender.pool.receipt()["segments"] == 1
        assert np.frombuffer(alias_a, dtype=np.float32).tolist() == list(range(10, 20))

        del alias_a, res_a, frame_a
        gc.collect()
        deadline = time.monotonic() + 120
        while lease_a.ident in sender.pool.leases_out and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lease_a.ident not in sender.pool.leases_out
        lease_c.release()
    finally:
        sender.close(10.0)
        receiver.close()
        rank_end.close()


# ---------------------------------------------------------------------------
# 3. Failure causality: EMFILE surfaced before closed, never masked by drain
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("draining", [False, True])
def test_data_receiver_surfaces_emfile_before_closed_even_during_drain(monkeypatch, draining):
    rank0_end, rank_end = _unix_pair()
    fail_event = threading.Event()
    failures: list[str] = []

    real_recv = ft._recv_message

    def inject_emfile(sock, *, with_fds=False):
        if sock is rank0_end:
            fail_event.wait(timeout=120.0)
            raise OSError(errno.EMFILE, "Too many open files")
        return real_recv(sock, with_fds=with_fds)

    monkeypatch.setattr(ft, "_recv_message", inject_emfile)
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=True, on_failure=failures.append)
    try:
        if draining:
            receiver.begin_close()
        fail_event.set()
        receiver._thread.join(timeout=120.0)
        assert not receiver._thread.is_alive()

        # Root cause EMFILE MUST be latched and on_failure called ONCE (never swallowed by begin_close!).
        assert receiver.failure is not None
        assert "Too many open files" in receiver.failure
        assert len(failures) == 1
        assert "Too many open files" in failures[0]

        # frame() MUST raise the latched EMFILE cause, NEVER generic "data receiver for rank 1 is closed"!
        ack = ft.FrameAck(rank=1, frame=1, kind="capture", lease=1, order=[], shared=True, fields={})
        with pytest.raises(ft.FrameTransportError, match="Too many open files"):
            receiver.frame(ack)
    finally:
        receiver.close()
        rank_end.close()


def test_data_sender_publish_surfaces_failure_before_closing_and_short_send_fds(monkeypatch):
    rank0_end, rank_end = _unix_pair()
    sender = ft.DataSender(rank_end, rank=2, shared=True)
    try:
        sender.failure = "rank 2: injected EMFILE failure"
        sender._closing = True
        lease = ft.Lease(sender.pool, 99, "capture")
        with pytest.raises(ft.FrameTransportError, match="injected EMFILE failure"):
            sender.publish("capture", {}, lease)
    finally:
        sender.close(5.0)
        rank0_end.close()
        rank_end.close()

    # Verify _send_message completes a short socket.send_fds write without resending fds.
    sent_chunks: list[bytes] = []
    send_fds_calls: list[int] = []

    class _FakeSock:
        def sendall(self, data):
            sent_chunks.append(bytes(data))

    def fake_send_fds(sock, buffers, fds):
        send_fds_calls.append(len(fds))
        buf = bytes(buffers[0])
        sent_chunks.append(buf[:3])
        return 3  # short write

    monkeypatch.setattr(ft.socket, "send_fds", fake_send_fds)
    ft._send_message(_FakeSock(), ("segment", 1, 4096), fds=[7])
    assert send_fds_calls == [1]
    combined = b"".join(sent_chunks)
    (length,) = ft._HEAD.unpack(combined[:4])
    assert len(combined) == 4 + length


# ---------------------------------------------------------------------------
# 4. _AsyncBoundaryWriter: weakref release while idle + bounded admission
# ---------------------------------------------------------------------------

def test_async_boundary_writer_drops_completed_payload_and_bounds_inflight():
    class _Payload:
        pass

    done_first = threading.Event()
    allow_first = threading.Event()
    seen = []

    def process(step, payload):
        seen.append(step)
        if step == 0:
            done_first.set()
            allow_first.wait(timeout=120.0)

    writer = samehost._AsyncBoundaryWriter(process, max_pending=1)
    try:
        p0 = _Payload()
        ref0 = weakref.ref(p0)
        writer.submit(0, p0)
        del p0
        assert done_first.wait(timeout=120.0)

        # While boundary 0 is still running, capture(40, collect) MUST block BEFORE invoking collect()!
        collect_started = threading.Event()
        capture_done = threading.Event()

        def collect_step40():
            collect_started.set()
            return _Payload()

        t = threading.Thread(target=lambda: (writer.capture(40, collect_step40), capture_done.set()))
        t.start()
        time.sleep(0.05)
        assert not collect_started.is_set(), "collect_owned ran before previous boundary finished"

        allow_first.set()
        assert collect_started.wait(timeout=120.0)
        t.join(timeout=120.0)
        assert capture_done.is_set()

        # Once worker is idle after boundary 0, ref0 MUST be dead (no idle local-variable retention!).
        deadline = time.monotonic() + 120
        while ref0() is not None and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.01)
        assert ref0() is None, "idle _AsyncBoundaryWriter retained previous boundary payload"
    finally:
        writer.close()
    assert seen == [0, 40]


# ---------------------------------------------------------------------------
# 5. _AsyncHistoryWriter: decoupled completion, early lease drop & determinism
# ---------------------------------------------------------------------------

def test_async_history_writer_drops_input_before_digest_and_keeps_deterministic_output(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT", "off")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DEFLATE", "off")

    from woof.hex import history_writer

    # Use a real module-level function in test_history_pipeline or history_writer?
    # Better: use a small helper module on tmp_path so the child writer imports it cleanly!
    mod_file = tmp_path / "track7_dummy_writer.py"
    gate_file = tmp_path / "digest_release.flag"
    mod_file.write_text(
        "import hashlib, json, time\n"
        "from pathlib import Path\n"
        "def _digest(path):\n"
        "    flag = Path(path).parent / 'digest_release.flag'\n"
        "    if Path(path).name == 'h0.nc':\n"
        "        deadline = time.monotonic() + 120\n"
        "        while not flag.exists() and time.monotonic() < deadline:\n"
        "            time.sleep(0.02)\n"
        "    return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
        "def write_snapshot_netcdf(path, snapshot, static, *, _hash_file=True):\n"
        "    data = {k: snapshot['arrays'][k].tolist() for k in sorted(snapshot['arrays'])}\n"
        "    raw = json.dumps({'step': snapshot['receipt']['step'], 'data': data}, sort_keys=True).encode()\n"
        "    Path(path).write_bytes(raw)\n"
        "    rec = {'path': str(path), 'bytes': len(raw)}\n"
        "    if _hash_file:\n"
        "        rec['sha256'] = _digest(path)\n"
        "    return rec\n"
        "write_snapshot_netcdf.__history_digest__ = _digest\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    dummy_mod = importlib.import_module("track7_dummy_writer")

    def sha_arr(arr):
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    records, hashes = {}, {}
    ready_path = tmp_path / "history-ready.jsonl"
    writer = samehost._AsyncHistoryWriter(
        dummy_mod.write_snapshot_netcdf,
        sha_arr,
        records,
        hashes,
        workers=1,  # Only 1 build worker: proves slow SHA-256 on F0 does NOT starve F1's build!
        ready_path=ready_path,
        pipeline=True,
    )
    try:
        class _InputHolder:
            def __init__(self, arr):
                self.arr = arr

        arr0 = np.arange(16, dtype=np.float32)
        holder0 = _InputHolder(arr0)
        ref_holder0 = weakref.ref(holder0)

        def build0(holder=holder0, frame=None):
            out = frame.out("x", (16,), np.float32)
            out[...] = holder.arr
            return {"receipt": {"step": 0}, "arrays": {"x": out}}, None

        del holder0
        f0 = writer.submit(0, tmp_path / "h0.nc", build0)
        del build0

        # Wait until h0.nc is durable on disk while its slow SHA-256 is STILL paused!
        deadline = time.monotonic() + 120
        while not history_writer.durable_marker(tmp_path / "h0.nc").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert history_writer.durable_marker(tmp_path / "h0.nc").is_file()
        assert not f0.done(), "h0 digest should still be paused"

        # Input holder for F0 MUST already be released even while F0's SHA-256 is paused!
        deadline = time.monotonic() + 120
        while ref_holder0() is not None and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.01)
        assert ref_holder0() is None, "build worker held F0 input references during whole-file SHA-256"

        # Even with workers=1, F1 MUST be admitted, built, and become DURABLE while F0's digest is STILL paused!
        arr1 = np.arange(16, dtype=np.float32) + 100.0
        def build1(frame=None):
            out = frame.out("x", (16,), np.float32)
            out[...] = arr1
            return {"receipt": {"step": 1}, "arrays": {"x": out}}, None

        f1 = writer.submit(1, tmp_path / "h1.nc", build1)
        deadline = time.monotonic() + 120
        while not history_writer.durable_marker(tmp_path / "h1.nc").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert history_writer.durable_marker(tmp_path / "h1.nc").is_file(), (
            "F1 starved behind F0's post-durable SHA-256!"
        )

        # Release F0's digest and verify deterministic completion of both frames.
        gate_file.write_text("go", encoding="utf-8")
        r0 = f0.result(timeout=120.0)
        r1 = f1.result(timeout=120.0)
        assert r0["sha256"] and r1["sha256"]
    finally:
        gate_file.write_text("go", encoding="utf-8")
        writer.close()

    assert list(records.keys()) == ["0", "1"]
    assert hashes["0"]["x"] == sha_arr(arr0)
    assert hashes["1"]["x"] == sha_arr(arr1)
    ready_lines = [json.loads(line) for line in ready_path.read_text(encoding="utf-8").splitlines()]
    assert [row["step"] for row in ready_lines] == [0, 1]


# ---------------------------------------------------------------------------
# 6. store_record.follow(): durable-protocol first-marker safety + validation
# ---------------------------------------------------------------------------

class _StubRecord:
    def __init__(self, start: str):
        self.start = start
        self.kept: list[str] = []
        self.forecast_block = None

    def keep_hour(self, history: Path):
        self.kept.append(history.name)
        return [{"ok": True, "view": "globe"}]

    def refresh_index(self, *, forecast=None, not_kept=None):
        if forecast is not None:
            self.forecast_block = forecast
        kept_hours = [store_record.whole_hour(Path(n), self.start)[0] for n in self.kept]
        return {"hours_in_every_view": sorted(kept_hours)}


def test_store_follower_enforces_first_marker_under_durable_protocol(tmp_path):
    start = "2026-10-07_00:00:00"
    fdir = tmp_path / "run_protocol"
    fdir.mkdir()
    (fdir / store_record.DURABLE_PROTOCOL).write_text("gpuwm.hex-history-durable/v1\n", encoding="utf-8")
    f0 = fdir / "cuda-history.2026-10-07_00.00.00.nc"
    f1 = fdir / "cuda-history.2026-10-07_01.00.00.nc"
    f0.write_bytes(b"unmarked-f0")
    f1.write_bytes(b"marked-f1")
    old = time.time() - 300.0
    os.utime(f0, (old, old))  # aged well past settle_seconds!
    st1 = f1.stat()
    (fdir / (f1.name + store_record.DURABLE_SUFFIX)).write_text(
        json.dumps({"schema": store_record.DURABLE_MARKER_SCHEMA, "file": f1.name,
                    "bytes": st1.st_size, "mtime_ns": st1.st_mtime_ns}),
        encoding="utf-8",
    )
    done_file = fdir / store_record.FORECAST_ENDED
    done_file.write_text(json.dumps({"state": "died", "rc": 1}), encoding="utf-8")

    rec = _StubRecord(start)
    summary = store_record.follow(rec, fdir, poll_seconds=0.01, settle_seconds=1.0, done_file=done_file)
    # F000 has NO marker -> MUST NOT be kept even though it is aged and F001 exists!
    assert rec.kept == [f1.name]
    assert summary["kept_hours"] == [1]
    assert "0" in rec.forecast_block["not_kept"]

    # Malformed, type-coerced, incomplete-schema, or nonexistent-file markers MUST all be rejected!
    f0_mark = fdir / (f0.name + store_record.DURABLE_SUFFIX)
    for bad_payload in (
        "not-json",
        json.dumps({"bytes": None}),
        json.dumps({"bytes": float(f0.stat().st_size) + 0.5}),
        json.dumps({"bytes": True}),
        json.dumps({"file": f0.name, "bytes": 999999}),
        json.dumps({"schema": store_record.DURABLE_MARKER_SCHEMA, "file": f0.name}),  # missing bytes/mtime_ns
        json.dumps({"schema": "wrong-schema", "file": f0.name, "bytes": f0.stat().st_size, "mtime_ns": f0.stat().st_mtime_ns}),
    ):
        f0_mark.write_text(bad_payload, encoding="utf-8")
        assert not store_record._whole_file(f0, True)

    ghost = fdir / "cuda-history.2026-10-07_09.00.00.nc"
    (fdir / (ghost.name + store_record.DURABLE_SUFFIX)).write_text("{}", encoding="utf-8")
    assert not store_record._whole_file(ghost, True)

    # A complete valid v1 marker MUST be accepted immediately.
    st0 = f0.stat()
    f0_mark.write_text(
        json.dumps({"schema": store_record.DURABLE_MARKER_SCHEMA, "file": f0.name,
                    "bytes": st0.st_size, "mtime_ns": st0.st_mtime_ns}),
        encoding="utf-8",
    )
    assert store_record._whole_file(f0, True)

    # Legacy folder (no .history-durable-v1, no .durable.json) still admits ended unmarked F000.
    legacy = tmp_path / "run_legacy"
    legacy.mkdir()
    lf0 = legacy / "cuda-history.2026-10-07_00.00.00.nc"
    lf0.write_bytes(b"legacy-f0")
    ldone = legacy / store_record.FORECAST_ENDED
    ldone.write_text(json.dumps({"state": "completed", "rc": 0}), encoding="utf-8")
    rec_legacy = _StubRecord(start)
    store_record.follow(rec_legacy, legacy, poll_seconds=0.01, settle_seconds=1.0, done_file=ldone)
    assert rec_legacy.kept == [lf0.name]


# ---------------------------------------------------------------------------
# 7. _assemble_streamed validates layouts once per frame (not once per field)
# ---------------------------------------------------------------------------

def test_assemble_streamed_calls_build_all_once_per_frame(monkeypatch):
    import test_samehost_identity_v841 as base
    from woof.hex import partition_samehost_tables_v841 as tables_mod

    layouts = base._layouts(2)
    calls = []
    real_build_all = tables_mod.build_all

    def spy_build_all(ls):
        calls.append(len(ls))
        return real_build_all(ls)

    monkeypatch.setattr(tables_mod, "build_all", spy_build_all)
    monkeypatch.setattr(identity, "build_all", spy_build_all)

    rng = np.random.default_rng(7)
    names = [f"f{i}" for i in range(8)]
    per_rank = []
    for layout in layouts:
        per_rank.append({name: rng.standard_normal((3, int(layout.n_local_cells))).astype(np.float32) for name in names})

    class _StubFrame:
        def __init__(self):
            self.declared = None
            self.ready_names = []
            self.bufs = {}

        def declare(self, ns, *, meta=None, static=None):
            self.declared = list(ns)

        def out(self, name, shape, dtype):
            arr = np.empty(shape, dtype=dtype)
            self.bufs[name] = arr
            return arr

        def ready(self, name, arrays):
            self.ready_names.append(name)

    from woof.hex.drivers.samehost_rank_group_v841 import _Ready
    pending = [_Ready(dict(m)) for m in per_rank]
    stub = _StubFrame()
    assembled = samehost._assemble_streamed(layouts, pending, (), stub, meta={}, static=None)
    assert len(calls) == 1, f"expected 1 build_all call per frame, got {len(calls)}"

    # Verify byte-for-byte parity with whole-frame assemble_owned_arrays.
    expected = identity.assemble_owned_arrays(layouts, per_rank, kinds={n: "cell" for n in names})
    for name in names:
        assert assembled[name].tobytes() == expected[name].tobytes()


# ---------------------------------------------------------------------------
# 8. Round 2 P0 adversarial interleaving regressions
# ---------------------------------------------------------------------------

def test_p0_dma_pending_return_deferred_and_taint_wins_and_double_publish_refused(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    unreg: list[int] = []
    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: unreg.append(a))
    lease = pool.lease("capture")
    lease.mark_dma_pending()
    arr = lease.array((64,), np.float32)
    arr.fill(3.0)
    seg = lease.segments[0]

    # Peer return for an unpublished ("building") lease MUST be ignored.
    pool.returned(lease.ident, peer=True)
    assert lease.ident in pool.leases_out

    # Even an internal return during DMA pending MUST NOT recycle the region; a subsequent taint() MUST win!
    pool.returned(lease.ident, peer=False)
    assert lease._state == "building"
    assert lease._return_requested is True
    lease.taint()
    assert seg.dma_incomplete is True
    assert seg.ident not in pool._free
    assert seg.ident not in pool._arena_free

    pool.close()
    assert unreg == []
    seg.dma_incomplete = False
    pool.close()
    assert unreg == [seg.address]

    # Double publish of the same lease MUST be refused.
    r0, r1 = _unix_pair()
    sender = ft.DataSender(r1, rank=1, shared=True)
    receiver = ft.DataReceiver(r0, rank=1, shared=True)
    try:
        l2 = sender.pool.lease("capture")
        x = l2.array((8,), np.float32)
        ack = sender.publish("capture", {"x": x}, l2)
        with pytest.raises(RuntimeError, match="published"):
            sender.publish("capture", {"x": x}, l2)
        frame = receiver.frame(ack)
        del frame
        gc.collect()
    finally:
        sender.close(5.0)
        receiver.close()
        r1.close()


def test_p0_duplicate_give_cannot_clobber_suballocated_lease(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    with ft.HostPool(name="rank 1") as pool:
        seg = pool.take(1 << 20)
        pool.give(seg)

        lease1 = pool.lease("capture")
        a1 = lease1.array((256,), np.float32)
        a1.fill(11.0)
        # Stale duplicate give(seg) MUST be ignored and MUST NOT free lease1's live region!
        pool.give(seg)

        lease2 = pool.lease("capture")
        a2 = lease2.array((256,), np.float32)
        a2.fill(22.0)
        # a1 and a2 MUST be completely disjoint!
        assert float(a1[0]) == 11.0
        assert float(a2[0]) == 22.0
        assert a1.__array_interface__["data"][0] != a2.__array_interface__["data"][0]
        lease1.release()
        lease2.release()


def test_p0_on_segment_failure_keeps_arena_private_and_rolls_back(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    entered = threading.Event()
    release_cb = threading.Event()
    unreg: list[int] = []
    call_count = [0]

    def on_seg(seg):
        call_count[0] += 1
        if call_count[0] == 1:
            entered.set()
            release_cb.wait(timeout=120.0)
            raise OSError(errno.EPIPE, "broken announcement pipe")

    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: unreg.append(a),
                       on_segment=on_seg)
    l1 = pool.lease("capture")
    l2 = pool.lease("capture")
    err1: list[BaseException] = []

    def alloc1():
        try:
            l1.array((64,), np.float32)
        except BaseException as exc:
            err1.append(exc)

    t1 = threading.Thread(target=alloc1)
    t1.start()
    assert entered.wait(timeout=120.0)

    # While l1's new segment is blocked in on_segment, l2 MUST NOT allocate from that unannounced segment!
    arr2 = l2.array((64,), np.float32)
    arr2.fill(5.0)
    assert l2.segments[0].ident == 2  # got its own announced segment, not segment 1!

    release_cb.set()
    t1.join(timeout=120.0)
    assert len(err1) == 1 and isinstance(err1[0], OSError)
    # Segment 1 was rolled back and unregistered cleanly (only segment 2 remains).
    assert pool.receipt()["segments"] == 1
    assert len(unreg) == 1
    l1.release()
    l2.release()
    pool.close()
    assert pool.receipt()["segments"] == 0
    assert len(unreg) == 2


def test_p0_tcp_rank_frame_result_checks_terminal_done_future():
    r0, r1 = _unix_pair()
    receiver = ft.DataReceiver(r0, rank=1, shared=False)
    try:
        ack = ft.FrameAck(rank=1, frame=1, kind="capture", lease=1, order=["a"], shared=False,
                          fields={"a": ("<f4", [4])})
        frame = receiver.frame(ack)
        # Simulate field future resolving BEFORE end-marker validation fails!
        frame.field("a").set_result(np.ones(4, dtype=np.float32))
        frame.fail("frame 1 ended as 999")
        with pytest.raises(ft.FrameTransportError, match="ended as 999"):
            frame.result()
    finally:
        receiver.close()
        r1.close()


def test_p0_failed_history_reservation_and_two_worker_step_order(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT", "off")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DEFLATE", "off")

    mod_file = tmp_path / "track7_order_writer.py"
    mod_file.write_text(
        "import hashlib, json\n"
        "from pathlib import Path\n"
        "def _digest(path):\n"
        "    return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
        "def write_snapshot_netcdf(path, snapshot, static, *, _hash_file=True):\n"
        "    raw = json.dumps({'step': snapshot['receipt']['step']}, sort_keys=True).encode()\n"
        "    Path(path).write_bytes(raw)\n"
        "    rec = {'path': str(path), 'bytes': len(raw)}\n"
        "    if _hash_file:\n"
        "        rec['sha256'] = _digest(path)\n"
        "    return rec\n"
        "write_snapshot_netcdf.__history_digest__ = _digest\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module("track7_order_writer")

    def sha_arr(arr):
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    # 1. Two build workers where Frame 1 finishes build BEFORE Frame 0: ready JSONL MUST stay [0, 1]!
    f0_release = threading.Event()
    f1_built = threading.Event()
    records, hashes = {}, {}
    ready_path = tmp_path / "ready_order.jsonl"
    writer = samehost._AsyncHistoryWriter(
        mod.write_snapshot_netcdf, sha_arr, records, hashes,
        workers=2, ready_path=ready_path, pipeline=True,
    )
    try:
        def build0(frame=None):
            f0_release.wait(timeout=120.0)
            out = frame.out("x", (4,), np.float32)
            out.fill(0.0)
            return {"receipt": {"step": 0}, "arrays": {"x": out}}, None

        def build1(frame=None):
            out = frame.out("x", (4,), np.float32)
            out.fill(1.0)
            f1_built.set()
            return {"receipt": {"step": 1}, "arrays": {"x": out}}, None

        fut0 = writer.submit(0, tmp_path / "o0.nc", build0)
        fut1 = writer.submit(1, tmp_path / "o1.nc", build1)
        assert f1_built.wait(timeout=120.0)
        f0_release.set()
        fut0.result(timeout=120.0)
        fut1.result(timeout=120.0)
    finally:
        f0_release.set()
        writer.close()
    rows = [json.loads(line) for line in ready_path.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [0, 1]

    # 2. Pre-existing _error on a reserved frame MUST cancel/refuse and NEVER hang close()!
    records2, hashes2 = {}, {}
    writer2 = samehost._AsyncHistoryWriter(
        mod.write_snapshot_netcdf, sha_arr, records2, hashes2,
        workers=2, pipeline=True,
    )
    writer2._error = RuntimeError("prior frame failure")
    res = writer2._pipeline.reserve(5, tmp_path / "o5.nc")
    fut5 = writer2.submit(5, tmp_path / "o5.nc", lambda frame=None: ({"receipt": {"step": 5}, "arrays": {}}, None),
                          reservation=res)
    with pytest.raises(RuntimeError, match="prior frame failure"):
        fut5.result(timeout=120.0)
    with pytest.raises(RuntimeError, match="prior frame failure"):
        writer2.close()


def test_p1_boundary_writer_close_waits_for_inflight_collect():
    entered = threading.Event()
    allow_collect = threading.Event()
    close_done = threading.Event()
    seen = []

    writer = samehost._AsyncBoundaryWriter(lambda step, payload: seen.append(step), max_pending=1)
    capture_err: list[BaseException] = []

    def slow_collect():
        entered.set()
        allow_collect.wait(timeout=120.0)
        return {"ok": True}

    def do_capture():
        try:
            writer.capture(10, slow_collect)
        except BaseException as exc:
            capture_err.append(exc)

    t_cap = threading.Thread(target=do_capture)
    t_cap.start()
    assert entered.wait(timeout=120.0)

    t_close = threading.Thread(target=lambda: (writer.close(), close_done.set()))
    t_close.start()
    time.sleep(0.05)
    assert not close_done.is_set(), "close() must wait for admitted collect() before posting sentinel"

    allow_collect.set()
    t_cap.join(timeout=120.0)
    t_close.join(timeout=120.0)
    assert close_done.is_set()
    # Because close() already set _closed=True before submit() acquired _cond, submit() cleanly refused!
    assert len(capture_err) == 1 and isinstance(capture_err[0], RuntimeError)
    assert seen == []


# ---------------------------------------------------------------------------
# 9. Round 3 P0 adversarial reproductions (all 7 blockers + duplicate shared ACK)
# ---------------------------------------------------------------------------

def test_r3_p0_1_local_return_during_publish_and_double_publish_teardown_and_dma_release_taint(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # (a) Pending DMA followed by release(); taint() MUST quarantine the segment (release must not clear _dma_pending).
    unreg: list[int] = []
    pool = ft.HostPool(name="rank 1", register=lambda a, n: True, unregister=lambda a: unreg.append(a))
    l_dma = pool.lease("capture")
    l_dma.mark_dma_pending()
    arr = l_dma.array((32,), np.float32)
    arr.fill(7.0)
    seg = l_dma.segments[0]
    l_dma.release()
    assert l_dma._dma_pending is True
    assert l_dma._state == "building"
    l_dma.taint()
    assert l_dma._state == "tainted"
    assert seg.dma_incomplete is True
    assert seg.ident not in pool._arena_free
    pool.close()
    assert unreg == []
    seg.dma_incomplete = False
    pool.close()
    assert unreg == [seg.address]

    # (b) Local return arriving mid-publish MUST refuse ACK publication; double publish MUST NOT leak _publishing.
    r0, r1 = _unix_pair()
    sender = ft.DataSender(r1, rank=1, shared=True)
    receiver = ft.DataReceiver(r0, rank=1, shared=True)
    try:
        l1 = sender.pool.lease("capture")
        x = l1.array((16,), np.float32)
        x.fill(4.0)
        orig_locate = l1.locate

        def locate_and_return(value):
            sender.pool.returned(l1.ident, peer=False)
            return orig_locate(value)

        l1.locate = locate_and_return
        with pytest.raises(ft.FrameTransportError, match="cannot be published"):
            sender.publish("capture", {"x": x}, l1)
        assert sender._publishing == 0

        # Double publish on a healthy lease raises AND leaves sender._publishing == 0 so close(2.0) succeeds cleanly.
        l2 = sender.pool.lease("capture")
        y = l2.array((16,), np.float32)
        y.fill(9.0)
        ack = sender.publish("capture", {"y": y}, l2)
        with pytest.raises(RuntimeError, match="published"):
            sender.publish("capture", {"y": y}, l2)
        assert sender._publishing == 0
        frame = receiver.frame(ack)
        assert float(frame.field("y").result()[0]) == 9.0
        del frame
        gc.collect()
    finally:
        sender.close(2.0)
        receiver.close()
        r1.close()
    assert sender.failure is None
    assert sender.pool.closed is True


def test_r3_p0_2_stale_give_cannot_release_second_checkout(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    with ft.HostPool(name="rank 1") as pool:
        seg_a = pool.take(1 << 20)
        pool.give(seg_a)
        seg_b = pool.take(1 << 20)
        assert seg_a is not seg_b
        assert seg_a.ident == seg_b.ident
        assert seg_a.checkout_token != seg_b.checkout_token

        b_view = seg_b.view(0, np.float32, (64,))
        b_view.fill(11.0)

        # Stale give(seg_a) MUST NOT release seg_b's exclusive checkout!
        pool.give(seg_a)

        lease = pool.lease("capture")
        a_view = lease.array((64,), np.float32)
        a_view.fill(22.0)
        assert float(b_view[0]) == 11.0
        assert float(a_view[0]) == 22.0
        assert lease.segments[0].ident != seg_b.ident

        lease.release()
        pool.give(seg_b)


def test_r3_p0_3_record_region_failure_preserves_arena_free_list(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    with ft.HostPool(name="rank 1") as pool:
        # First populate one announced arena with free space.
        l_seed = pool.lease("capture")
        _ = l_seed.array((16,), np.float32)
        seg_id = l_seed.segments[0].ident
        l_seed.release()
        free_before = list(pool._arena_free[seg_id])

        # Failure inside _record_region during sub-allocation MUST leave _arena_free untouched.
        l_bad = pool.lease("capture")
        monkeypatch.setattr(l_bad, "_record_region", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            l_bad.array((16,), np.float32)
        assert pool._arena_free[seg_id] == free_before
        assert l_bad._regions == []
        l_bad.release()

        # Failure inside _record_region during new-segment creation MUST roll back the new segment completely.
        l_bad2 = pool.lease("capture")
        monkeypatch.setattr(l_bad2, "_record_region", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom2")))
        with pytest.raises(RuntimeError, match="boom2"):
            l_bad2.array((300000,), np.float32)  # > 1 MiB -> forces new arena creation
        assert pool.receipt()["segments"] == 1
        l_bad2.release()


def test_r3_p0_4_reserve_order_vs_out_of_order_submit_and_failed_enqueue_close(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT", "off")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DEFLATE", "off")

    mod_file = tmp_path / "track7_r3_order_writer.py"
    mod_file.write_text(
        "import hashlib, json\n"
        "from pathlib import Path\n"
        "def _digest(path):\n"
        "    return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
        "def write_snapshot_netcdf(path, snapshot, static, *, _hash_file=True):\n"
        "    raw = json.dumps({'step': snapshot['receipt']['step']}, sort_keys=True).encode()\n"
        "    Path(path).write_bytes(raw)\n"
        "    rec = {'path': str(path), 'bytes': len(raw)}\n"
        "    if _hash_file:\n"
        "        rec['sha256'] = _digest(path)\n"
        "    return rec\n"
        "write_snapshot_netcdf.__history_digest__ = _digest\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module("track7_r3_order_writer")

    def sha_arr(arr):
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

    # (a) Reserve (0, 1), submit (1, 0): public ready manifest MUST still be [0, 1]!
    records, hashes = {}, {}
    ready_path = tmp_path / "r3_ready.jsonl"
    writer = samehost._AsyncHistoryWriter(
        mod.write_snapshot_netcdf, sha_arr, records, hashes,
        workers=2, ready_path=ready_path, pipeline=True,
    )
    try:
        r0 = writer.reserve(0, tmp_path / "r0.nc")
        r1 = writer.reserve(1, tmp_path / "r1.nc")

        def make_build(step):
            def _b(frame=None):
                out = frame.out("x", (4,), np.float32)
                out.fill(float(step))
                return {"receipt": {"step": step}, "arrays": {"x": out}}, None
            return _b

        f1 = writer.submit(1, tmp_path / "r1.nc", make_build(1), reservation=r1)
        f0 = writer.submit(0, tmp_path / "r0.nc", make_build(0), reservation=r0)
        f0.result(timeout=120.0)
        f1.result(timeout=120.0)
    finally:
        writer.close()
    rows = [json.loads(line) for line in ready_path.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [0, 1]

    # (b) Failed _queue.put() after reserve() MUST settle ticket/reservation and NEVER hang close()!
    records2, hashes2 = {}, {}
    writer2 = samehost._AsyncHistoryWriter(
        mod.write_snapshot_netcdf, sha_arr, records2, hashes2,
        workers=1, pipeline=True,
    )
    orig_put = writer2._queue.put
    fail_once = [True]

    def flaky_put(item):
        if fail_once[0] and item is not None:
            fail_once[0] = False
            raise RuntimeError("injected queue put failure")
        return orig_put(item)

    writer2._queue.put = flaky_put
    with pytest.raises(RuntimeError, match="injected queue put failure"):
        writer2.submit(0, tmp_path / "fail.nc", lambda frame=None: ({"receipt": {"step": 0}, "arrays": {}}, None))
    writer2.close()  # Must return cleanly without hanging!

    # (c) capture() whose gather finishes after close() starts MUST fail cleanly and let close() finish!
    records3, hashes3 = {}, {}
    writer3 = samehost._AsyncHistoryWriter(
        mod.write_snapshot_netcdf, sha_arr, records3, hashes3,
        workers=1, pipeline=True,
    )
    in_gather = threading.Event()
    release_gather = threading.Event()
    cap_err: list[BaseException] = []

    def slow_gather():
        in_gather.set()
        release_gather.wait(timeout=120.0)
        return {}

    def run_cap():
        try:
            writer3.capture(0, tmp_path / "late.nc", slow_gather, lambda a, frame=None: ({"receipt": {"step": 0}, "arrays": {}}, None))
        except BaseException as exc:
            cap_err.append(exc)

    t_cap = threading.Thread(target=run_cap)
    t_cap.start()
    assert in_gather.wait(timeout=120.0)
    close_done = threading.Event()
    t_close = threading.Thread(target=lambda: (writer3.close(), close_done.set()))
    t_close.start()
    time.sleep(0.05)
    assert not close_done.is_set()
    release_gather.set()
    t_cap.join(timeout=120.0)
    t_close.join(timeout=120.0)
    assert close_done.is_set()
    assert len(cap_err) == 1 and isinstance(cap_err[0], RuntimeError)


def test_r3_p0_5_assemble_streamed_field_mismatch_aborts_and_frees_staging():
    import test_samehost_identity_v841 as base
    from woof.hex.partition_executor_v841 import ExecutorError

    layouts = base._layouts(2)
    r0, r1 = _unix_pair()
    group = ft.StagingGroup(members=1, budget=1024)
    receiver = ft.DataReceiver(r0, rank=1, shared=False, budget_group=group)
    try:
        # Rank 0 has {"a", "b"}; rank 1 ACK has {"a", "c"} with 16 bytes genuinely staged via TCP wire receive.
        ack1 = ft.FrameAck(rank=1, frame=1, kind="capture", lease=1, order=["a", "c"], shared=False,
                           fields={"a": ("<f4", [4]), "c": ("<f4", [4])})
        rf1 = receiver.frame(ack1)
        ft._send_message(r1, ("frame", 1, "capture", ["a", "c"]))
        ft._send_message(r1, ("field", "a", "<f4", [4], "raw"))
        raw_a = np.arange(4, dtype=np.float32).tobytes()
        r1.sendall(ft._WIRE.pack(len(raw_a)))
        r1.sendall(raw_a)
        r1.sendall(ft._WIRE.pack(0))
        assert rf1.field("a").result(timeout=120.0).nbytes == 16
        assert receiver.staged == 16
        assert group.staged == 16

        from woof.hex.drivers.samehost_rank_group_v841 import _Ready
        pending = [
            _Ready({"a": np.zeros(int(layouts[0].n_local_cells), dtype=np.float32),
                    "b": np.zeros(int(layouts[0].n_local_cells), dtype=np.float32)}),
            rf1,
        ]

        class _NoopFrame:
            def declare(self, *a, **kw):
                pass
            def out(self, n, s, d):
                return np.empty(s, dtype=d)
            def ready(self, *a, **kw):
                pass

        with pytest.raises(ExecutorError, match="diverge"):
            samehost._assemble_streamed(layouts, pending, (), _NoopFrame(), meta={}, static=None)
        # Abort guard MUST have released staging back to 0 and failed both pending field & terminal futures!
        assert receiver.staged == 0
        assert group.staged == 0
        with pytest.raises(ft.FrameTransportError):
            rf1.done_future().result()
    finally:
        receiver.close()
        r1.close()


def test_r3_p0_6_tcp_codec_mismatch_rejected_and_boundary_awaits_done_future():
    # (a) Declaring zstd1-shuffle in the field header while sending a raw chunk MUST fail!
    r0, r1 = _unix_pair()
    receiver = ft.DataReceiver(r0, rank=1, shared=False)
    try:
        ack = ft.FrameAck(rank=1, frame=1, kind="capture", lease=1, order=["a"], shared=False,
                          fields={"a": ("<f4", [4])})
        frame = receiver.frame(ack)
        ft._send_message(r1, ("frame", 1, "capture", ["a"]))
        ft._send_message(r1, ("field", "a", "<f4", [4], "zstd1-shuffle"))
        raw = np.arange(4, dtype=np.float32).tobytes()
        try:
            r1.sendall(ft._WIRE.pack(len(raw)) + raw + ft._WIRE.pack(0))  # high bit 0 => raw chunk, contradicting header!
        except OSError:
            pass  # receiver may shut down the socket immediately upon reading the mismatched chunk header
        with pytest.raises(ft.FrameTransportError, match="codec"):
            frame.field("a").result(timeout=120.0)
        with pytest.raises(ft.FrameTransportError):
            frame.done_future().result(timeout=120.0)
    finally:
        receiver.close()
        r1.close()

    # (b) Boundary _resolve_collected() MUST wait for item.done_future() before returning blocks!
    r0b, r1b = _unix_pair()
    receiver_b = ft.DataReceiver(r0b, rank=1, shared=False)
    try:
        header = {"entries": [{"path": "x"}], "backend_scalars": {}, "time_seconds": 0.0, "form": "owned"}
        ack_b = ft.FrameAck(rank=1, frame=1, kind="boundary", lease=1, order=["x"], shared=False,
                            fields={"x": ("<f4", [4])}, header=header)
        frame_b = receiver_b.frame(ack_b)
        ft._send_message(r1b, ("frame", 1, "boundary", ["x"]))
        ft._send_message(r1b, ("field", "x", "<f4", [4], "raw"))
        raw_b = np.ones(4, dtype=np.float32).tobytes()
        r1b.sendall(ft._WIRE.pack(len(raw_b)))
        r1b.sendall(raw_b)
        r1b.sendall(ft._WIRE.pack(0))
        ft._send_message(r1b, ("end", 999))  # wrong end ID!
        with pytest.raises(ft.FrameTransportError, match="999"):
            identity._resolve_collected(frame_b)
    finally:
        receiver_b.close()
        r1b.close()


def test_r3_p0_7_record_forecast_rejects_unmarked_replacement_of_kept_hour(tmp_path):
    start = "2026-10-07_00:00:00"
    fdir = tmp_path / "run_replace"
    fdir.mkdir()
    (fdir / store_record.DURABLE_PROTOCOL).write_text("gpuwm.hex-history-durable/v1\n", encoding="utf-8")
    f0 = fdir / "cuda-history.2026-10-07_00.00.00.nc"
    f0.write_bytes(b"replaced-without-marker")

    # Pretend hour 0 was previously recorded in every view before being replaced on disk without a marker.
    rec = _StubRecord(start)
    rec.kept.append(f0.name)
    block = store_record.record_forecast(rec, fdir, {"state": "completed", "rc": 0}, failed={})
    assert block["hours_kept"] == []
    assert "0" in block["not_kept"]


def test_r3_p1_duplicate_active_shared_lease_ack_rejected_without_freeing_live_lease(monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    r0, r1 = _unix_pair()
    sender = ft.DataSender(r1, rank=1, shared=True)
    receiver = ft.DataReceiver(r0, rank=1, shared=True)
    try:
        lease = sender.pool.lease("capture")
        x = lease.array((16,), np.float32)
        x.fill(42.0)
        ack = sender.publish("capture", {"x": x}, lease)
        frame1 = receiver.frame(ack)
        view1 = frame1.field("x").result()

        # Duplicate ACK referencing the SAME live lease MUST be rejected without returning the live lease!
        with pytest.raises(ft.FrameTransportError, match="duplicate active shared lease"):
            receiver.frame(ack)
        time.sleep(0.05)
        assert lease.ident in sender.pool.leases_out
        assert float(view1[0]) == 42.0

        del view1, frame1
        gc.collect()
        deadline = time.monotonic() + 120
        while lease.ident in sender.pool.leases_out and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lease.ident not in sender.pool.leases_out
    finally:
        sender.close(5.0)
        receiver.close()
        r1.close()


def test_r4_p0_post_commit_release_partial_record_region_and_submit_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # (a) Local release() AFTER publish() commits MUST NOT recycle a published lease (even during _active_ops > 0).
    r0, r1 = _unix_pair()
    sender = ft.DataSender(r1, rank=1, shared=True)
    receiver = ft.DataReceiver(r0, rank=1, shared=True)
    try:
        lease = sender.pool.lease("capture")
        x = lease.array((16,), np.float32)
        x.fill(77.0)
        ack = sender.publish("capture", {"x": x}, lease)
        # Local release() after publication commits MUST be ignored!
        lease.release()
        assert lease._state == "published"
        assert lease.ident in sender.pool.leases_out
        # Even a concurrent new lease cannot overwrite x's live bytes!
        lease_other = sender.pool.lease("capture")
        y = lease_other.array((16,), np.float32)
        y.fill(99.0)
        frame = receiver.frame(ack)
        assert float(frame.field("x").result()[0]) == 77.0
        lease_other.release()
        del frame
        gc.collect()
    finally:
        sender.close(5.0)
        receiver.close()
        r1.close()

    # (b) Partial failure inside _record_region() (e.g. MemoryError on segments.append) rolls back completely.
    with ft.HostPool(name="rank 1") as pool:
        l_seed = pool.lease("capture")
        _ = l_seed.array((16,), np.float32)
        seg_id = l_seed.segments[0].ident
        l_seed.release()
        free_before = list(pool._arena_free[seg_id])

        class _BoomList(list):
            def append(self, item):
                raise MemoryError("simulated partial _record_region failure")

        l_a = pool.lease("capture")
        l_a.segments = _BoomList()
        with pytest.raises(MemoryError, match="simulated partial"):
            l_a.array((16,), np.float32)
        assert l_a._regions == []
        assert l_a._segment_ids == set()
        assert pool._arena_free[seg_id] == free_before

        # Lease B takes the intact free range; releasing failed Lease A MUST NOT free Lease B's bytes!
        l_b = pool.lease("capture")
        b_arr = l_b.array((16,), np.float32)
        b_arr.fill(123.0)
        l_a.release()
        l_c = pool.lease("capture")
        c_arr = l_c.array((16,), np.float32)
        c_arr.fill(456.0)
        assert float(b_arr[0]) == 123.0
        assert float(c_arr[0]) == 456.0
        l_b.release()
        l_c.release()

    # (c) Failed _complete_queue.put() in reserve() cancels handle and decrements _admitting so close() returns.
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT", "off")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DEFLATE", "off")
    mod_file = tmp_path / "track7_r4_writer.py"
    mod_file.write_text(
        "import hashlib, json\n"
        "from pathlib import Path\n"
        "def _digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
        "def write_snapshot_netcdf(path, snapshot, static, *, _hash_file=True):\n"
        "    raw = b'ok'\n"
        "    Path(path).write_bytes(raw)\n"
        "    rec = {'path': str(path), 'bytes': len(raw)}\n"
        "    if _hash_file: rec['sha256'] = _digest(path)\n"
        "    return rec\n"
        "write_snapshot_netcdf.__history_digest__ = _digest\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module("track7_r4_writer")
    writer = samehost._AsyncHistoryWriter(mod.write_snapshot_netcdf, lambda a: "0", {}, {}, workers=1, pipeline=True)
    orig_cput = writer._complete_queue.put
    fail_once = [True]

    def flaky_cput(item):
        if fail_once[0] and item is not None:
            fail_once[0] = False
            raise MemoryError("complete queue put failed")
        return orig_cput(item)

    writer._complete_queue.put = flaky_cput
    with pytest.raises(MemoryError, match="complete queue put failed"):
        writer.reserve(0, tmp_path / "cfail.nc")
    assert writer._admitting == 0
    writer.close()

    # (d) Malformed descriptor failing inside RankFrame(ack, self) must NOT leak lease id into _active_leases.
    r0d, r1d = _unix_pair()
    rec_d = ft.DataReceiver(r0d, rank=1, shared=True)
    try:
        bad_ack = ft.FrameAck(rank=1, frame=1, kind="capture", lease=99, order=["x"], shared=True,
                              fields={"x": (1, 0, "not-a-dtype", [4], [4])})
        with pytest.raises(TypeError):
            rec_d.frame(bad_ack)
        assert 99 not in rec_d._active_leases
    finally:
        rec_d.close()
        r1d.close()


def test_r5_p0_freelist_prebuild_pipeline_log_rollback_and_publish_ack_order(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "SEGMENT_BYTES", 1 << 20)
    monkeypatch.setattr(ft, "_ROUND", 1 << 20)

    # (a) Pre-built free-list update: a fault in free-list slicing happens BEFORE _record_region, so B's bytes survive C!
    with ft.HostPool(name="rank 1") as pool:
        l_seed = pool.lease("capture")
        _ = l_seed.array((16,), np.float32)
        seg_id = l_seed.segments[0].ident
        l_seed.release()
        free_before = list(pool._arena_free[seg_id])

        class _BoomSliceList(list):
            def __getitem__(self, key):
                if isinstance(key, slice):
                    raise MemoryError("simulated free-list slice failure")
                return super().__getitem__(key)

        pool._arena_free[seg_id] = _BoomSliceList(free_before)
        l_a = pool.lease("capture")
        with pytest.raises(MemoryError, match="simulated free-list slice failure"):
            l_a.array((16,), np.float32)
        assert l_a._regions == []
        assert l_a._segment_ids == set()

        # Restore normal list and prove B takes the intact free range and survives releasing failed A + writing C!
        pool._arena_free[seg_id] = list(free_before)
        l_b = pool.lease("capture")
        b_arr = l_b.array((16,), np.float32)
        b_arr.fill(321.0)
        l_a.release()
        l_c = pool.lease("capture")
        c_arr = l_c.array((16,), np.float32)
        c_arr.fill(654.0)
        assert float(b_arr[0]) == 321.0
        assert float(c_arr[0]) == 654.0
        l_b.release()
        l_c.release()

    # (b) HistoryPipeline.reserve(): post-wait logger exception rolls back _in_flight and _handles cleanly!
    monkeypatch.setenv("WOOF_HEX_HISTORY_SPOOL", str(tmp_path / "maps"))
    monkeypatch.setenv("WOOF_HEX_HISTORY_DIRECT", "off")
    monkeypatch.setenv("WOOF_HEX_HISTORY_DEFLATE", "off")
    from woof.hex.history_pipeline import HistoryPipeline
    mod_file = tmp_path / "track7_r5_writer.py"
    mod_file.write_text(
        "import hashlib\n"
        "from pathlib import Path\n"
        "def _digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n"
        "def write_snapshot_netcdf(path, snapshot, static, *, _hash_file=True):\n"
        "    Path(path).write_bytes(b'ok')\n"
        "    return {'path': str(path), 'bytes': 2, 'sha256': _digest(path)}\n"
        "write_snapshot_netcdf.__history_digest__ = _digest\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module("track7_r5_writer")
    log_calls = [0]

    def flaky_log(msg):
        log_calls[0] += 1
        if "went on after" in msg:
            raise RuntimeError("post-wait log failed")

    pipe = HistoryPipeline(mod.write_snapshot_netcdf, lambda a: "0", frames_in_flight=1, log=flaky_log)
    try:
        h0 = pipe.reserve(0, tmp_path / "p0.nc")
        # Release h0 shortly after reserve(1) enters the wait loop so said=True triggers post-wait log!
        def release_h0():
            time.sleep(0.05)
            h0.cancel(RuntimeError("cancel h0"))
        t_rel = threading.Thread(target=release_h0)
        t_rel.start()
        with pytest.raises(RuntimeError, match="post-wait log failed"):
            pipe.reserve(1, tmp_path / "p1.nc")
        t_rel.join(timeout=120.0)
        # Slot MUST be completely freed so a subsequent reserve(2) succeeds immediately without hanging!
        assert len(pipe._in_flight) == 0
        # Also verify a one-shot MemoryError on _handles[fid] = handle rolls back _in_flight cleanly!
        class _FlakyHandles(dict):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.failed = False

            def __setitem__(self, k, v):
                if not self.failed:
                    self.failed = True
                    raise MemoryError("simulated _handles insert failure")
                return super().__setitem__(k, v)

        pipe._handles = _FlakyHandles(pipe._handles)
        with pytest.raises(MemoryError, match="simulated _handles insert failure"):
            pipe.reserve(2, tmp_path / "p2_fail.nc")
        assert len(pipe._in_flight) == 0
        assert len(pipe._handles) == 0

        h2 = pipe.reserve(3, tmp_path / "p3.nc")
        h2.cancel(RuntimeError("done"))
    finally:
        pipe.close()

    # (c) DataSender.publish(): FrameAck construction failure leaves lease in 'building' state (still locally releasable).
    r0p, r1p = _unix_pair()
    sender_p = ft.DataSender(r1p, rank=1, shared=True)
    receiver_p = ft.DataReceiver(r0p, rank=1, shared=True)
    try:
        lp = sender_p.pool.lease("capture")
        xp = lp.array((8,), np.float32)
        monkeypatch.setattr(ft, "FrameAck", lambda **kw: (_ for _ in ()).throw(MemoryError("ack oom")))
        with pytest.raises(MemoryError, match="ack oom"):
            sender_p.publish("capture", {"x": xp}, lp)
        assert lp._state == "building"
        lp.release()
        assert lp.ident not in sender_p.pool.leases_out
    finally:
        sender_p.close(5.0)
        receiver_p.close()
        r1p.close()




