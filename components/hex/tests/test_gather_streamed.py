"""Streamed rank frames (woof.hex.frame_transport) and the assembly and fingerprint paths that read them.

What these prevent: a change to the gather that moves a word, reorders a field, loses a frame without naming it, or
writes a boundary record that is not byte for byte the whole-array record.  No card is needed: downloads are numpy
copies, and rank processes are a sender and a receiver over a real socketpair or loopback TCP in one process.
"""
from __future__ import annotations

import gc
import json
import socket
import threading
import time

import numpy as np
import pytest

import test_samehost_identity_v841 as base
from test_snapshot_transfer import fake_cp  # noqa: F401  (a fixture)
from woof.hex import frame_transport as ft
from woof.hex.drivers import samehost_identity_v841 as identity
from woof.hex.partition_executor_v841 import ExecutorError


# --------------------------------------------------------------------------------------------- boundary records

def _with_stacks(monkeypatch, builder, layouts, **kwargs):
    stacks = []
    original = identity.collect_owned

    def capture(layouts_, rank, stack):
        stacks.append(stack)
        return original(layouts_, rank, stack)
    monkeypatch.setattr(base, "collect_owned", capture)
    collected, atmosphere, backend = builder(layouts, **kwargs)
    return collected, stacks


def _dumps(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize("n_ranks", [1, 2, 3, 4])
@pytest.mark.parametrize("builder,options", [
    (base._collections, {}), (base._collections, {"padded": True}),
    (base._regional_collections, {}), (base._regional_collections, {"staggered": True})])
@pytest.mark.parametrize("stream_bytes", [1 << 26, 40])
def test_streamed_boundary_record_is_the_whole_array_record_byte_for_byte(monkeypatch, n_ranks, builder, options,
                                                                          stream_bytes):
    layouts = base._layouts(n_ranks)
    collected = builder(layouts, **options)[0]
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_STREAMED", "0")
    whole = identity.reconstruct_boundary(layouts, collected, proof=base.legacy.proof)
    monkeypatch.setenv("WOOF_HEX_BOUNDARY_STREAMED", "1")
    monkeypatch.setattr(identity, "_STREAM_BYTES", stream_bytes)   # 40 bytes: one or two rows a pass
    streamed = identity.reconstruct_boundary(layouts, collected, proof=base.legacy.proof)
    assert _dumps(streamed) == _dumps(whole)


def test_streamed_boundary_refuses_non_finite_atmosphere_as_before(monkeypatch):
    from woof.hex.cuda_dualrun import CudaDualRunError
    layouts = base._layouts(2)
    collected = base._collections(layouts)[0]
    position = next(i for i, e in enumerate(collected[1]["entries"]) if e["path"] == "__atmosphere__/state/rho")
    entry = collected[1]["entries"][position]
    array = np.frombuffer(collected[1]["blobs"][position], dtype=entry["dtype"]).reshape(entry["shape"]).copy()
    array[0, 0] = np.nan
    collected[1]["blobs"][position] = array.tobytes()
    for flag in ("0", "1"):
        monkeypatch.setenv("WOOF_HEX_BOUNDARY_STREAMED", flag)
        with pytest.raises(CudaDualRunError, match="rho contains non-finite values"):
            identity.reconstruct_boundary(layouts, collected, proof=base.legacy.proof)


@pytest.mark.parametrize("n_ranks", [1, 3])
@pytest.mark.parametrize("builder,options", [(base._collections, {"padded": True}),
                                             (base._regional_collections, {"staggered": True})])
@pytest.mark.parametrize("form", ["local", "owned"])
def test_deferred_collection_gives_the_reply_record(monkeypatch, n_ranks, builder, options, form):
    layouts = base._layouts(n_ranks)
    collected, stacks = _with_stacks(monkeypatch, builder, layouts, **options)
    reference = identity.reconstruct_boundary(layouts, collected, proof=base.legacy.proof)

    class Frame:   # what a rank's streamed boundary looks like to rank 0
        def __init__(self, header, arrays):
            self.header, self._arrays = header, arrays

        def field(self, name):
            from concurrent.futures import Future
            future = Future()
            future.set_result(self._arrays[name])
            return future

    frames = []
    for rank, stack in enumerate(stacks):
        header, hosts = identity.collect_owned_deferred(layouts, rank, stack, lambda value: np.array(value))
        assert [e["path"] for e in header["entries"]] == [e["path"] for e in collected[rank]["entries"]]
        assert header["entries"] == collected[rank]["entries"]
        header["form"] = form
        if form == "owned":
            hosts = {path: identity._derive_block(hosts[path], *header["derive"][path], contiguous=False)
                     for path in hosts}
        frames.append(Frame(header, hosts))
    assert _dumps(identity.reconstruct_boundary(layouts, frames, proof=base.legacy.proof)) == _dumps(reference)


# --------------------------------------------------------------------------------------------- history assembly

def _history(layouts, *, regional=False):
    rng = np.random.default_rng(7)
    truth = {"theta": rng.standard_normal((5, 12)).astype(np.float32),
             "normal_u": rng.standard_normal((5, 24 + int(regional))).astype(np.float32),
             "t2m": rng.standard_normal(12).astype(np.float32),
             "nlev": np.array([5], dtype=np.int32)}
    mappings = []
    for layout in layouts:
        local = {"theta": truth["theta"][..., layout.cell_l2g].copy(),
                 "t2m": truth["t2m"][layout.cell_l2g].copy(),
                 "normal_u": truth["normal_u"][..., layout.edge_l2g].copy(),
                 "nlev": truth["nlev"].copy()}
        if regional:
            local["normal_u"] = np.concatenate((local["normal_u"], truth["normal_u"][..., -1:]), axis=-1)
        mappings.append(local)
    return truth, mappings


@pytest.mark.parametrize("n_ranks", [1, 2, 3])
@pytest.mark.parametrize("regional", [False, True])
def test_assembly_into_a_target_writes_todays_words_and_allocates_no_frame(n_ranks, regional):
    layouts = base._layouts(n_ranks)
    truth, mappings = _history(layouts, regional=regional)
    kinds = {"theta": "cell", "t2m": "cell", "normal_u": "edge", "nlev": "none"}
    pads = ("normal_u",) if regional else ()
    today = identity.assemble_owned_arrays(layouts, [dict(m) for m in mappings], kinds=kinds, native_pads=pads)
    targets = {}

    def out(name, shape, dtype):
        targets[name] = np.full(shape, np.nan if np.dtype(dtype).kind == "f" else -1, dtype=dtype)
        return targets[name]
    mapped = identity.assemble_owned_arrays(layouts, [dict(m) for m in mappings], kinds=kinds, native_pads=pads,
                                            out=out)
    assert sorted(mapped) == sorted(today)
    for name in today:
        assert mapped[name] is targets[name]
        assert mapped[name].tobytes() == today[name].tobytes() and mapped[name].shape == today[name].shape
    for name in kinds:
        assert today[name].tobytes() == truth[name].tobytes()
    field_targets = {}

    def out2(name, shape, dtype):
        field_targets[name] = np.empty(shape, dtype=dtype)
        return field_targets[name]
    pending = [ft.LocalFrame(_Pending(dict(m))) for m in mappings]
    for name in sorted(kinds):
        value = identity.assemble_owned_field(layouts, pending, name, kinds[name], out2, native_pad=name in pads)
        assert value is field_targets[name] and value.tobytes() == today[name].tobytes()
    assert all(not frame.result() for frame in pending)   # each rank's slab was let go once assembled


class _Pending:
    def __init__(self, arrays):
        self.arrays = arrays

    def result(self):
        return self.arrays


# --------------------------------------------------------------------------------------------- the transport

def _frame_arrays(rank, seed=0):
    rng = np.random.default_rng(seed + rank)
    smooth = (np.cumsum(rng.standard_normal((7, 50_000)), axis=1) * 0.01 + 280).astype(np.float32)
    return {"zeta": smooth, "alpha": rng.standard_normal(3000).astype(np.float64),
            "mid": np.arange(1 << 18, dtype=np.int32).reshape(4, -1),
            "strided": smooth[:, ::3], "empty": np.zeros((0, 4), dtype=np.float32)}


def _pair(shared):
    if shared:
        return socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    client = socket.create_connection(listener.getsockname())
    server, _ = listener.accept()
    listener.close()
    return server, client


def _publish(sender, arrays, kind="capture"):
    lease = sender.pool.lease(kind)
    held = {name: lease.adopt(value) for name, value in arrays.items() if name != "strided"}
    if "strided" in arrays:
        held["strided"] = held["zeta"][:, ::3]   # a view inside the lease (regional history slices are views)
    return sender.publish(kind, {name: held[name] for name in arrays}, lease)


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("codec", ["off", "zstd"])
def test_a_streamed_frame_delivers_the_rank_words_in_order(monkeypatch, shared, codec):
    if codec == "zstd" and (shared or ft.zstd_module() is None):
        pytest.skip("the wire codec is for another host's links, with Python 3.14's compression.zstd")
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", codec)
    monkeypatch.setattr(ft, "CHUNK_BYTES", 1 << 16)
    rank0_end, rank_end = _pair(shared)
    sender = ft.DataSender(rank_end, rank=3, shared=shared, codec_threads=2)
    receiver = ft.DataReceiver(rank0_end, rank=3, shared=shared)
    try:
        for frame_number in range(3):
            arrays = _frame_arrays(3, seed=frame_number)
            ack = _publish(sender, arrays)
            ack = __import__("pickle").loads(__import__("pickle").dumps(ack))   # it crosses the control link
            frame = receiver.frame(ack)
            assert frame.names == list(arrays)
            first = frame.field("alpha").result(timeout=30)
            assert first.tobytes() == arrays["alpha"].tobytes()
            result = frame.result()
            assert list(result) == list(arrays)
            for name, value in arrays.items():
                assert result[name].dtype == value.dtype and result[name].shape == value.shape
                assert result[name].tobytes() == value.tobytes(), name
            del result, first, frame
            gc.collect()
        if not shared:
            # The sender's thread writes a frame's row once its last chunk has left, which can be after rank 0 has
            # the frame whole (seen 27 Nov 2026 under load: {1, 2} of {1, 2, 3}); wait for the row, bounded.
            deadline = time.monotonic() + 120
            while len(sender.sent) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert {row["frame"] for row in sender.sent} == {1, 2, 3}
            if codec == "zstd":
                assert any(row["wire_bytes"] < row["raw_bytes"] for row in sender.sent)
        deadline = time.monotonic() + 120
        while sender.pool.leases_out and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.05)
        assert not sender.pool.leases_out, "every lease goes back once rank 0 holds none of its views"
        # Frames after the first reuse the pool's segments: no new segment for the same field sizes.
        segments = sender.pool.receipt()["segments"]
        ack = _publish(sender, _frame_arrays(3, seed=9))
        assert receiver.frame(ack).result()["zeta"].tobytes() == _frame_arrays(3, seed=9)["zeta"].tobytes()
        assert sender.pool.receipt()["segments"] == segments
    finally:
        sender.close(10)
        receiver.close()
        rank_end.close()


def test_assembly_follows_the_wire_and_staging_stays_inside_the_budget(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    monkeypatch.setattr(ft, "CHUNK_BYTES", 1 << 16)
    rank0_end, rank_end = _pair(False)
    budget = ft.StagingGroup(1, budget=3 << 20)
    sender = ft.DataSender(rank_end, rank=1, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(rank0_end, rank=1, shared=False, budget_group=budget)
    try:
        arrays = {f"f{index:02d}": np.full((1 << 18,), index, dtype=np.float32) for index in range(12)}  # 1 MiB each
        frame = receiver.frame(_publish(sender, arrays))
        for name in sorted(arrays):
            value = frame.field(name).result(timeout=30)
            assert value.tobytes() == arrays[name].tobytes()
            frame.release(name)
        assert budget.peak <= 3 << 20 and receiver.peak_staged <= 3 << 20
    finally:
        sender.close(10)
        receiver.close()
        rank_end.close()


def test_a_rank_that_stops_mid_frame_fails_that_frame_by_name(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    rank0_end, rank_end = _pair(False)
    failures = []
    receiver = ft.DataReceiver(rank0_end, rank=5, shared=False, on_failure=failures.append)
    ack = ft.FrameAck(rank=5, frame=1, kind="capture", lease=1, order=["a", "b"], shared=False,
                      fields={"a": ("<f4", [4]), "b": ("<f4", [1 << 20])})
    frame = receiver.frame(ack)
    ft._send_message(rank_end, ("frame", 1, "capture", ["a", "b"]))
    ft._send_message(rank_end, ("field", "a", "<f4", [4], "raw"))
    rank_end.sendall(ft._WIRE.pack(16) + np.arange(4, dtype=np.float32).tobytes() + ft._WIRE.pack(0))
    ft._send_message(rank_end, ("field", "b", "<f4", [1 << 20], "raw"))
    rank_end.sendall(ft._WIRE.pack(4 << 20) + b"\0" * 1000)
    rank_end.close()   # the rank process died
    assert frame.field("a").result(timeout=10).tolist() == [0, 1, 2, 3]
    with pytest.raises(ft.FrameTransportError, match="rank 5 capture frame 1 field b"):
        frame.field("b").result(timeout=10)
    deadline = time.monotonic() + 120
    while not failures and time.monotonic() < deadline:
        time.sleep(0.05)
    assert failures and "rank 5" in failures[0]
    with pytest.raises(ft.FrameTransportError):
        receiver.frame(ack)
    receiver.close()


def test_the_wire_rule_compresses_only_when_the_codec_beats_the_link(monkeypatch, capsys):
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "auto")
    rule = ft.WireRule("rank 9", threads=4)
    if rule.zstd is None:
        pytest.skip("no compression.zstd")
    rule.codec_raw, rule.codec_seconds, rule.codec_out = 100 << 20, 0.2, 40 << 20      # 2.1 GB/s on 4 threads
    rule.link_bytes, rule.link_seconds = 300 << 20, 1.0                                # a 2.5 GbE link
    assert rule.decide() is True
    rule.link_bytes, rule.link_seconds = 20 << 30, 1.0                                 # loopback
    assert rule.decide() is False
    text = capsys.readouterr().err
    assert "ON (link" in text and "off (link" in text


def test_snapshot_downloads_land_in_the_frame_lease(fake_cp):
    from woof.hex.snapshot_transfer import SnapshotTransfer
    cp = fake_cp
    pool = ft.HostPool()
    lease = pool.lease("capture")
    with ft.lease_scope(lease):
        transfer = SnapshotTransfer(cp)
        target = transfer.download(cp.ndarray(), cp)
        plain = transfer.download(np.arange(5, dtype=np.int64), cp)
        transfer.seal()
    transfer.wait()
    assert lease.locate(target) is not None and lease.locate(plain) is not None
    assert target.tolist() == list(range(8)) and plain.tolist() == list(range(5))
    outside = SnapshotTransfer(cp).download(np.arange(3), cp)
    assert lease.locate(outside) is None


# --------------------------------------------------------------------------------------------- the group's call

def test_process_group_capture_returns_streamed_rank_frames_and_assembly_reads_them(monkeypatch):
    """ProcessRankGroup.call("capture", deferred=True) with stand-in rank processes (threads on real links): the
    forecast thread gets one frame per rank back at acknowledgement; assembly gives today's words."""
    from types import SimpleNamespace
    from woof.hex.rank_processes import Link
    from woof.hex.drivers import samehost_rank_group_v841 as group_module
    layouts = base._layouts(3)
    truth, mappings = _history(layouts)
    group = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
    group.size, group.failed, group.failure = 3, False, None
    group.sync_seconds, group.sync_calls = [0.0] * 3, [0] * 3
    step_links, data_sockets, children = {}, {}, []
    for rank in (1, 2):
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        step_links[rank] = Link(parent, timeout=30, name=f"step-0-{rank}")
        data_parent, data_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        data_sockets[rank] = data_parent

        def serve(rank=rank, link=Link(child, timeout=30, name=f"step-{rank}-0"), data=data_child):
            sender = ft.DataSender(data, rank=rank, shared=True)
            while True:
                message = link.recv()
                if message[0] == "close":
                    return
                _, name, kwargs = message
                assert name == "capture" and kwargs.pop("_frame_stream") is True and kwargs["deferred"]
                lease = sender.pool.lease("capture")
                held = {key: lease.adopt(value) for key, value in mappings[rank].items()}
                link.send(("ok", sender.publish("capture", held, lease), (0.0, 0)))
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        children.append(thread)
    # A group made without __init__ needs what abort() reads, so a failed frame raises its own cause.
    group.ctx = SimpleNamespace(transport=None)
    group.group = SimpleNamespace(step_links=step_links, data_sockets=data_sockets, abort=lambda reason: None)
    group._open_frame_links(None)
    monkeypatch.setattr(group, "_local", lambda name, kwargs, after=None: _Pending(dict(mappings[0])))
    values = group.call("capture", step=0, deferred=True)
    assert [type(v).__name__ for v in values] == ["LocalFrame", "RankFrame", "RankFrame"]
    kinds = {"theta": "cell", "t2m": "cell", "normal_u": "edge", "nlev": "none"}
    for name in sorted(kinds):
        value = identity.assemble_owned_field(layouts, values, name, kinds[name])
        assert value.tobytes() == truth[name].tobytes()
    second = group.call("capture", step=1, deferred=True)
    assembled = identity.assemble_owned_arrays(layouts, [frame.result() for frame in second], kinds=kinds,
                                               consume=True)
    assert all(assembled[name].tobytes() == truth[name].tobytes() for name in kinds)
    for rank in (1, 2):
        step_links[rank].send(("close",))


def test_a_boundary_from_another_host_is_never_held_to_the_history_staging_budget(monkeypatch):
    """The boundary writer reads every block before releasing any: a budget there would wait forever."""
    monkeypatch.setenv("WOOF_HEX_WIRE_CODEC", "off")
    rank0_end, rank_end = _pair(False)
    sender = ft.DataSender(rank_end, rank=2, shared=False, codec_threads=1)
    receiver = ft.DataReceiver(rank0_end, rank=2, shared=False, budget_group=ft.StagingGroup(1, budget=1 << 20))
    try:
        arrays = {f"__backend__/b{index}": np.full((1 << 18,), index, dtype=np.float32) for index in range(6)}
        frame = receiver.frame(_publish(sender, arrays, kind="boundary"))
        for name in arrays:
            assert frame.field(name).result(timeout=20).tobytes() == arrays[name].tobytes()
    finally:
        sender.close(10)
        receiver.close()
        rank_end.close()


@pytest.mark.parametrize("regional", [False, True])
def test_row_split_scatter_writes_the_one_thread_words(monkeypatch, regional):
    layouts = base._layouts(3)
    truth, mappings = _history(layouts, regional=regional)
    kinds = {"theta": "cell", "t2m": "cell", "normal_u": "edge", "nlev": "none"}
    pads = ("normal_u",) if regional else ()
    monkeypatch.setattr(identity, "_SPLIT_BYTES", 1 << 62)
    whole = identity.assemble_owned_arrays(layouts, [dict(m) for m in mappings], kinds=kinds, native_pads=pads)
    monkeypatch.setattr(identity, "_SPLIT_BYTES", 0)
    split = identity.assemble_owned_arrays(layouts, [dict(m) for m in mappings], kinds=kinds, native_pads=pads,
                                           out=lambda n, s, d: np.full(s, 7, dtype=d))
    for name in kinds:
        assert split[name].tobytes() == whole[name].tobytes() == truth[name].tobytes()
