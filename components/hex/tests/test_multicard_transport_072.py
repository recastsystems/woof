"""woof hex 0.7.4 multi-card transport: the Track 17 fold's open audit items, each a test that fails on the R3 patch.

- B1 (third case): a halo receive into one field that lands on another field's owned bytes is refused, on the host
  transport (NumPy) and, with HEX_SAMEHOST_GPU_TEST=1, through the CUDA transport on one card (owned canaries).
- Minor 1: the >16-field legacy binding cache keys the packet layout (packet.specs), not only the field pointers.
- M7: Process and NCCL transports reserve a round's owners before the first enqueue and drain before they let go of
  them (host registrations, device owners), including when a neighbour release or the drain itself fails.
- The Round D #3 / Round B overlaps are opt-in (WOOF_HEX_FAST_TR_OVERLAP=1), off by default.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex.partition_samehost_transport_v841 import (  # noqa: E402
    SameHostTransport, SameHostTransportError, _Batch, _writes_meet_owned,
)

GPU = os.environ.get("HEX_SAMEHOST_GPU_TEST") == "1"


def _tables(n_owned: int, n_local: int):
    """Two ranks; each owns [0, n_owned) and receives [n_owned, n_local) from the other, which sends its first cells."""
    halo = n_local - n_owned
    tables = []
    for rank in range(2):
        peer = 1 - rank
        tables.append(SimpleNamespace(
            rank=rank,
            peers=(SimpleNamespace(peer=peer,
                                   cell_send=np.arange(halo, dtype=np.int64),
                                   cell_recv=np.arange(n_owned, n_local, dtype=np.int64),
                                   edge_send=np.zeros(0, dtype=np.int64),
                                   edge_recv=np.zeros(0, dtype=np.int64)),),
            n_owned_cells=n_owned, n_local_cells=n_local, n_owned_edges=0, n_local_edges=0))
    return tables


def _round(transport, per_rank, tag="C"):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(transport.exchange, rank, tag, fields) for rank, fields in enumerate(per_rank)]
        return [job.exception(timeout=30) for job in jobs]


# ---------------------------------------------------------------------------------------------------------------
# B1: cross-field receive-vs-owned byte spans


def test_b1_byte_check_finds_receive_into_other_fields_owned_words():
    base = np.zeros(3072, dtype=np.uint32)
    a, b = base[:2048], base[1024:3072]
    receive = np.arange(1024, 2048, dtype=np.int64)
    assert _writes_meet_owned(a, receive, b, 1024)          # a's halo is b's owned prefix
    assert not _writes_meet_owned(b, receive, a, 1024)      # b's halo is past a's end
    assert not _writes_meet_owned(a, receive, a, 1024)      # identical views: halo to halo only
    # strided rows: row r's halo never meets row r's or any other row's owned words when the pitch covers the row
    rows = np.zeros((4, 4096), dtype=np.float32)[:, :2048]
    assert not _writes_meet_owned(rows, receive, rows, 1024)
    # a receive one element short of the owned span does not meet it; one element in does
    c = base[1023:3071]
    assert not _writes_meet_owned(a, np.array([1022], dtype=np.int64), c, 1024)
    assert _writes_meet_owned(a, np.array([1023], dtype=np.int64), c, 1024)


def test_b1_cross_field_overlap_is_refused_on_both_ranks_and_owned_words_survive_cpu():
    tables = _tables(1024, 2048)
    transport = SameHostTransport(tables, [0, 0], xp=np, timeout=5)
    bases, per_rank, owned_before = [], [], []
    for rank in range(2):
        base = (np.arange(3072, dtype=np.uint32) + 100_000 * (rank + 1))
        a, b = base[:2048], base[1024:3072]
        bases.append(base)
        owned_before.append((a[:1024].copy(), b[:1024].copy()))
        per_rank.append((("a", a, "cell"), ("b", b, "cell")))
    errors = _round(transport, per_rank)
    assert all(isinstance(e, SameHostTransportError) for e in errors), errors
    assert any("owns" in str(e) for e in errors)
    for rank in range(2):
        a, b = per_rank[rank][0][1], per_rank[rank][1][1]
        assert np.array_equal(a[:1024], owned_before[rank][0])
        assert np.array_equal(b[:1024], owned_before[rank][1])   # 0 of 1,024 owned words changed


def test_b1_identical_views_and_disjoint_fields_still_exchange_cpu():
    tables = _tables(1024, 2048)
    transport = SameHostTransport(tables, [0, 0], xp=np, timeout=5)
    per_rank, owners = [], []
    for rank in range(2):
        x = np.arange(2048, dtype=np.uint32) + 10_000 * (rank + 1)
        y = np.arange(2048, dtype=np.uint32) + 50_000 * (rank + 1)
        owners.append((x.copy(), y.copy()))
        per_rank.append((("x", x, "cell"), ("x_again", x, "cell"), ("y", y, "cell")))
    errors = _round(transport, per_rank)
    assert errors == [None, None]
    for rank in range(2):
        x, y = per_rank[rank][0][1], per_rank[rank][2][1]
        other_x, other_y = owners[1 - rank]
        assert np.array_equal(x[:1024], owners[rank][0][:1024])
        assert np.array_equal(x[1024:], other_x[:1024])        # the second view writes the same words
        assert np.array_equal(y[1024:], other_y[:1024])


@pytest.mark.skipif(not GPU, reason="requires an explicitly assigned CUDA card (HEX_SAMEHOST_GPU_TEST=1)")
@pytest.mark.parametrize("case", ["aliased_destination", "pitched_rows", "shifted_window"])
def test_b1_owned_canaries_on_the_card(case):
    """The audit's three device cases, as owned canaries through SameHostTransport.exchange on one card."""
    cp = pytest.importorskip("cupy")
    tables = _tables(1024, 2048)
    transport = SameHostTransport(tables, [0, 0], xp=cp, timeout=20)
    per_rank, canaries = [], []
    for rank in range(2):
        seed = np.arange(4096, dtype=np.uint32) + 1_000_000 * (rank + 1)
        base = cp.asarray(seed)
        if case == "aliased_destination":
            a = base[:2048]
            fields = (("a", a, "cell"), ("a_again", a, "cell"))
            owned = [a[:1024]]
        elif case == "pitched_rows":
            rows = cp.lib.stride_tricks.as_strided(base, shape=(2, 2048), strides=(1024 * 4, 4))
            fields = (("rows", rows, "cell"),)
            owned = [base[:1024], base[1024:2048]]
        else:
            a, b = base[:2048], base[1024:3072]
            fields = (("a", a, "cell"), ("b", b, "cell"))
            owned = [a[:1024], b[:1024]]
        per_rank.append(fields)
        canaries.append([(view, cp.asnumpy(view).copy()) for view in owned])
    cp.cuda.Device(0).synchronize()

    def worker(rank):
        with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True):
            transport.exchange(rank, "C", per_rank[rank])

    with ThreadPoolExecutor(max_workers=2) as pool:
        errors = [job.exception(timeout=60) for job in [pool.submit(worker, r) for r in range(2)]]
    try:
        transport.synchronize()
    except Exception:  # noqa: BLE001 - a refused round has nothing queued
        pass
    cp.cuda.Device(0).synchronize()
    changed = sum(int(np.count_nonzero(cp.asnumpy(view) != before)) for rows in canaries for view, before in rows)
    assert changed == 0, f"{changed} owned words changed"
    if case == "aliased_destination":
        assert errors == [None, None]
        for rank in range(2):
            got = cp.asnumpy(per_rank[rank][0][1])[1024:]
            want = (np.arange(4096, dtype=np.uint32) + 1_000_000 * (2 - rank))[:1024]
            assert np.array_equal(got, want)
        assert transport.stats["serial_unpack_batches"] >= 1
    else:
        assert all(isinstance(e, SameHostTransportError) for e in errors), errors
    try:
        transport.close()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------------------------------------------
# Minor 1: legacy (>16 fields) binding cache keyed on the packet layout


def test_legacy_binding_cache_misses_when_packet_layout_changes(monkeypatch):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_track17_halo_overlap_batching_v841 import (  # noqa: E402
        _FakeDevArray, _FakeStream, _make_instrumented_transport, _make_packets_for_fields)
    monkeypatch.setenv("WOOF_HEX_HALO_TABLE_CACHE", "0")
    monkeypatch.setenv("WOOF_HEX_HALO_STATIC_TEMPLATE", "1")
    transport, _allocs, launches, _mem, _cur = _make_instrumented_transport(2, current_stream=_FakeStream(5))
    fields = tuple((f"f{i}", _FakeDevArray(np.empty((2, 8), dtype=np.float32), ptr=0x200000 + i * 0x1000), "cell")
                   for i in range(17))
    packets = _make_packets_for_fields(fields, peers_count=1)
    batch = _Batch()
    stream = _FakeStream(7)
    transport._copy_packets(fields, packets, batch, scatter=False, stream=stream)
    transport._copy_packets(fields, packets, batch, scatter=False, stream=stream)
    assert transport.stats["descriptor_cache_hits"] == 1
    misses, uploads = transport.stats["descriptor_cache_misses"], transport.stats["descriptor_uploads"]
    table_before = np.array(packets[0].host_descriptor, copy=True)
    specs = list(packets[0].specs)
    specs[0], specs[16] = ((specs[0][0], specs[0][1], specs[16][2], specs[0][3]),
                           (specs[16][0], specs[16][1], specs[0][2], specs[16][3]))
    packets[0].specs = tuple(specs)      # two valid offsets swapped, same pointers
    transport._copy_packets(fields, packets, batch, scatter=False, stream=stream)
    assert transport.stats["descriptor_cache_misses"] == misses + 1
    assert transport.stats["descriptor_uploads"] > uploads
    assert not np.array_equal(packets[0].host_descriptor, table_before)
    assert launches[-1]["kernel"] == "halo_copy_words_2d"


# ---------------------------------------------------------------------------------------------------------------
# M7: drain before unregister / before owners are dropped


def _process_shell(events, *, release_raises=False, drain_raises=False):
    from woof.hex.partition_process_transport_v841 import ProcessHaloTransport
    tr = object.__new__(ProcessHaloTransport)
    tr._closed = False
    tr._error = SameHostTransportError("injected neighbour failure")
    tr._flags = {}
    tr._sockets = {}
    tr.stats = {}
    tr._send_host = {0: SimpleNamespace(release=lambda: events.append("unregister_send"))}
    tr._recv_host = {0: SimpleNamespace(release=lambda: events.append("unregister_recv"))}

    def release():
        events.append("release_neighbours")
        if release_raises:
            raise OSError("injected neighbour-release failure")

    def drain(timeout=None):
        events.append("drain")
        if drain_raises:
            raise SameHostTransportError("injected drain failure")
    tr._release_neighbours = release
    tr.synchronize = drain
    return tr


def test_m7_process_close_drains_even_when_neighbour_release_fails():
    events = []
    tr = _process_shell(events, release_raises=True)
    tr.close()
    assert "drain" in events, events
    assert events.index("drain") < events.index("unregister_send")
    assert events.index("drain") < events.index("unregister_recv")
    assert "close_release_error" in tr.stats


def test_m7_process_close_keeps_registrations_when_the_drain_fails():
    events = []
    tr = _process_shell(events, drain_raises=True)
    tr.close()
    assert "drain" in events
    assert "unregister_send" not in events and "unregister_recv" not in events
    assert tr.stats["undrained_shares_kept"] == 2
    assert "close_drain_error" in tr.stats


def _nccl_shell(events, *, sync_raises=False):
    from woof.hex.partition_nccl_transport_v841 import NcclHaloTransport

    class _Stream:
        def synchronize(self):
            events.append("drain")
            if sync_raises:
                raise RuntimeError("injected comm-stream failure")

    tr = object.__new__(NcclHaloTransport)
    tr._closed = False
    tr._error = SameHostTransportError("injected NCCL failure")
    tr.stats = {}
    tr.device = 0
    tr._comm_stream = _Stream()
    tr.xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda d=0: _Ctx()))
    tr._nccl = SimpleNamespace(destroy=lambda: events.append("destroy"), abort=lambda r: events.append("abort"))
    from collections import deque
    tr._retained = deque([["event", ["owner"], ("field",), None, 0.0]])
    return tr


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_m7_failed_nccl_transport_drains_comm_stream_before_dropping_owners():
    events = []
    tr = _nccl_shell(events)
    tr.close()
    assert events == ["drain"]
    assert len(tr._retained) == 0


def test_m7_failed_nccl_drain_keeps_round_owners():
    events = []
    tr = _nccl_shell(events, sync_raises=True)
    tr.close()
    assert len(tr._retained) == 1
    assert tr.stats["undrained_rounds_kept"] == 1


def test_m7_nccl_round_reserved_before_first_enqueue():
    """A pack that fails after the reservation leaves the round's owners and live fields retained for the drain."""
    from collections import deque
    from woof.hex.partition_nccl_transport_v841 import NcclHaloTransport

    tr = object.__new__(NcclHaloTransport)
    tr.rank, tr._closed, tr._error, tr._generation = 0, False, None, 0
    tr.device, tr.timeout = 0, 30.0
    tr._retained, tr.stats = deque(), {}
    tr._schema = lambda rank, fields: ("schema",)
    send_batch = SimpleNamespace(descriptor="d", owners=("o",))
    buffers = SimpleNamespace(send={}, recv={}, send_batch=send_batch, recv_batch=send_batch)
    tr._buffers = lambda rank, schema, fields: buffers
    stream = SimpleNamespace(wait_event=lambda e: None)
    tr.xp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda d=0: _Ctx(), get_current_stream=lambda: stream))

    def failing_pack(*a, **k):
        raise RuntimeError("injected pack failure after launch")
    tr._copy_packets = failing_pack
    tr._nccl = SimpleNamespace(abort=lambda reason: None)
    field = np.zeros(4, dtype=np.float32)
    with pytest.raises(SameHostTransportError):
        tr.exchange(0, "C", (("f", field, "cell"),))
    assert len(tr._retained) == 1
    entry = tr._retained[0]
    assert entry[2][0][1] is field
    assert entry[0].done is False


def test_m7_process_round_reserved_before_first_enqueue():
    src = (ROOT / ".." / ".." / "woof" / "hex" / "partition_process_transport_v841.py").read_text()
    body = src[src.index("    def exchange("):]
    assert body.index("self._retained.append(retained_entry)") < body.index("self._copy_packets(fields, buffers.send")


# ---------------------------------------------------------------------------------------------------------------
# The D #3 / B overlaps are opt-in


def test_transport_overlaps_are_off_by_default(monkeypatch):
    from woof.hex.cuda_transport_fast_v841 import _transport_inline_overlap_admitted
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger
    tables = _tables(4, 6)
    link = SameHostTransport(tables, [0, 0], xp=np)
    exchanger = SameHostHaloExchanger(tables[0], link)
    monkeypatch.delenv("WOOF_HEX_FAST_TR_OVERLAP", raising=False)
    assert _transport_inline_overlap_admitted(exchanger) is False
    monkeypatch.setenv("WOOF_HEX_FAST_TR_OVERLAP", "1")
    assert _transport_inline_overlap_admitted(exchanger) is True
    assert _transport_inline_overlap_admitted(None) is False


def test_static_descriptor_templates_are_off_by_default(monkeypatch):
    """Track 17's pointer-independent templates are opt-in (WOOF_HEX_HALO_STATIC_TEMPLATE=1) in 0.7.4; the halo
    table cache (on by default since 0.7.0) no longer turns them on."""
    from woof.hex.partition_samehost_transport_v841 import _static_template_on
    monkeypatch.delenv("WOOF_HEX_HALO_STATIC_TEMPLATE", raising=False)
    monkeypatch.delenv("WOOF_HEX_HALO_TABLE_CACHE", raising=False)
    assert _static_template_on() is False
    monkeypatch.setenv("WOOF_HEX_HALO_TABLE_CACHE", "1")
    assert _static_template_on() is False
    monkeypatch.setenv("WOOF_HEX_HALO_STATIC_TEMPLATE", "1")
    assert _static_template_on() is True
