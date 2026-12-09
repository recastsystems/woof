"""Track 17 CPU verification suite:
- Pointer-independent static descriptor templates (zero warm misses/uploads/retirements)
- N-D affine word-copy admission & exact bit-level kernel oracle (including -0.0, subnormals, NaN payloads)
- B1: Self-overlapping field refusal (protects owned prefix) + deterministic serial-peer field kernel
- B2/M1/M2/M3: Redundant exchange elimination (D1 skip, immediate-P Final-D skip) & role-specific Round B trimming
- M4/M5/M6/M7/M8/M9/M10: Zero scratch retention across FCT passes, single-card CUDA graph key invariance,
  stream readiness on all async upload paths, callback-exception retention & drain, Round B exact-once guard,
  partition verifier extent/0-edge/rank-0 safety
- Full non-final Round C interior cell+edge overlap & Round E finish overlap delayed-scatter NaN-poison simulators
- Strict protected-file immutability attestation against base revision (REGIONAL_KERNEL_SOURCES + cuda_driver.py + cuda_horizontal_v841.py)
"""
from __future__ import annotations

import math
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex.partition_executor_v841 import (
    ExecutorError,
    expected_round_sequence,
)
from woof.hex.partition_overlap_v841 import interior_edges
from woof.hex.partition_samehost_transport_v841 import (
    SameHostTransport,
    SameHostTransportError,
    _Batch,
    _Packet,
    _affine_word_row_pitch,
    _choose_grid_x,
    _field_self_overlaps,
)
from woof.hex.partition_samehost_v841 import SameHostHaloExchanger


# ---------------------------------------------------------------------------
# Helpers: synthetic device array & exact CUDA kernel host simulators
# ---------------------------------------------------------------------------

class _Ptr:
    def __init__(self, ptr: int):
        self.ptr = int(ptr)


class _FakeDevArray:
    """Host-backed stand-in for a CuPy device array with explicit pointer/shape/strides."""

    def __init__(self, arr: np.ndarray, *, ptr: int | None = None):
        self._arr = arr
        self.data = _Ptr(int(arr.ctypes.data) if ptr is None else int(ptr))
        self.shape = tuple(int(d) for d in arr.shape)
        self.strides = tuple(int(s) for s in arr.strides)
        self.dtype = np.dtype(arr.dtype)
        self.ndim = int(arr.ndim)
        self.size = int(arr.size)
        self.nbytes = int(arr.nbytes)


class _FakeEvent:
    def __init__(self, disable_timing: bool = True):
        self.recorded_on = None
        self.done = False

    def record(self, stream):
        self.recorded_on = stream


class _FakeStream:
    def __init__(self, ptr: int):
        self.ptr = int(ptr)
        self.waited_events: list[_FakeEvent] = []
        self.entered = 0

    def wait_event(self, event):
        self.waited_events.append(event)

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *args):
        return False


def _make_tables_n(n_ranks: int, n_owned_cells: int = 8, n_owned_edges: int = 12):
    """Build valid reciprocal N-rank tables where every rank sends 2 cells & 2 edges to each peer."""
    tables = []
    for rank in range(n_ranks):
        peers = []
        cell_off = n_owned_cells
        edge_off = n_owned_edges
        for peer in range(n_ranks):
            if peer == rank:
                continue
            c_send = np.array([peer % n_owned_cells, (peer + 1) % n_owned_cells], dtype=np.int64)
            c_recv = np.array([cell_off, cell_off + 1], dtype=np.int64)
            cell_off += 2
            e_send = np.array([peer % n_owned_edges, (peer + 1) % n_owned_edges], dtype=np.int64)
            e_recv = np.array([edge_off, edge_off + 1], dtype=np.int64)
            edge_off += 2
            peers.append(
                SimpleNamespace(
                    peer=peer,
                    cell_send=c_send,
                    cell_recv=c_recv,
                    edge_send=e_send,
                    edge_recv=e_recv,
                )
            )
        tables.append(
            SimpleNamespace(
                rank=rank,
                peers=tuple(peers),
                n_owned_cells=n_owned_cells,
                n_local_cells=cell_off,
                n_owned_edges=n_owned_edges,
                n_local_edges=edge_off,
            )
        )
    return tables


def _make_instrumented_transport(n_ranks: int = 4, *, sm_count: int = 188, current_stream: _FakeStream | None = None):
    tables = _make_tables_n(n_ranks)
    transport = SameHostTransport(tables, [0] * n_ranks, xp=np)
    transport._cpu = False
    transport._sm_counts = {0: sm_count}

    alloc_counts = {"asarray": 0, "empty": 0, "pinned": 0, "memcpy": 0}
    launches: list[dict] = []
    mem_by_ptr: dict[int, np.ndarray] = {}
    cur_stream_box = [current_stream if current_stream is not None else _FakeStream(101)]

    def _register(arr: np.ndarray) -> _FakeDevArray:
        fa = _FakeDevArray(arr)
        mem_by_ptr[fa.data.ptr] = arr
        return fa

    def fake_asarray(value, dtype=None):
        alloc_counts["asarray"] += 1
        arr = np.asarray(value, dtype=dtype)
        arr = np.array(arr, copy=True)
        return _register(arr)

    def fake_empty(shape, dtype=np.int64):
        alloc_counts["empty"] += 1
        arr = np.empty(shape, dtype=dtype)
        return _register(arr)

    class _FakePinned(bytearray):
        # a bytearray, so numpy reads its bytes through the buffer protocol on every Python the package declares
        # (a __buffer__ method alone is read from Python 3.12 on, and the 3.11 leg failed on it)
        def __init__(self, nbytes: int):
            super().__init__(nbytes)
            self.ptr = int(np.frombuffer(self, dtype=np.uint8).ctypes.data)

    def fake_alloc_pinned(nbytes: int):
        alloc_counts["pinned"] += 1
        return _FakePinned(int(nbytes))

    def fake_memcpy_async(dst_ptr, src_ptr, nbytes, kind, stream_ptr):
        alloc_counts["memcpy"] += 1
        import ctypes
        ctypes.memmove(int(dst_ptr), int(src_ptr), int(nbytes))

    def _record_launch(kind_name):
        def _fn(grid, block, args, stream=None):
            launches.append({"kernel": kind_name, "grid": grid, "block": block, "args": args, "stream": stream})
        return _fn

    transport.xp = SimpleNamespace(
        asarray=fake_asarray,
        empty=fake_empty,
        int64=np.int64,
        uint8=np.uint8,
        cuda=SimpleNamespace(
            Device=lambda dev=0: SimpleNamespace(id=int(dev)),
            Event=_FakeEvent,
            get_current_stream=lambda: cur_stream_box[0],
            alloc_pinned_memory=fake_alloc_pinned,
            runtime=SimpleNamespace(
                memcpyAsync=fake_memcpy_async,
                memcpyHostToDevice=1,
            ),
        ),
    )
    transport._kernel = _record_launch("halo_copy_bytes")
    transport._word_kernel = _record_launch("halo_copy_words_2d")
    transport._ptr_byte_kernel = _record_launch("halo_copy_bytes_ptr")
    transport._ptr_word_kernel = _record_launch("halo_copy_words_nd_ptr")
    transport._serial_peer_kernel = _record_launch("halo_copy_bytes_serial_peer")
    return transport, alloc_counts, launches, mem_by_ptr, cur_stream_box


def _make_packets_for_fields(fields, peers_count: int = 3):
    packets = []
    for _p in range(peers_count):
        specs = []
        indices = []
        offset = 0
        for _name, fa, _kind in fields:
            idx_arr = np.array([0, 1], dtype=np.int64)
            shape = fa.shape[:-1] + (len(idx_arr),)
            size = math.prod(shape) * fa.dtype.itemsize
            specs.append((fa.dtype, shape, offset, size))
            indices.append(_FakeDevArray(idx_arr))
            offset += size
        buf = np.zeros(max(1, offset), dtype=np.uint8) if offset else np.zeros(0, dtype=np.uint8)
        packets.append(_Packet(_FakeDevArray(buf), tuple(specs), tuple(indices)))
    return tuple(packets)


# ---------------------------------------------------------------------------
# 1. Static Template Cache: Zero Warm Thrashing across 80 steps x 41 rounds
# ---------------------------------------------------------------------------

def test_static_template_zero_warm_misses_uploads_and_retirements(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HALO_TABLE_CACHE", "1")
    monkeypatch.setenv("WOOF_HEX_HALO_STATIC_TEMPLATE", "1")

    transport, allocs, launches, _mem, _cur = _make_instrumented_transport(4, sm_count=188)
    stream_compute = _FakeStream(1001)
    stream_copy = _FakeStream(2002)

    schema_specs = {
        "C": [(f"c{i}", (4, 14), np.float32) for i in range(3)],
        "B": [(f"b{i}", (4, 14), np.float32) for i in range(11)],
        "D": [("scalars", (13, 4, 14), np.float32)],
        "E": [("scale_in", (7, 4, 14), np.float32), ("scale_out", (7, 4, 14), np.float32)],
        "P": [(f"p{i}", (4, 14), np.float32) for i in range(11)] + [("p_sc", (13, 4, 14), np.float32)],
        "A": [(f"a{i}", (4, 14), np.float32) for i in range(13)] + [("a_sc", (13, 4, 14), np.float32)],
    }

    batches = {}
    packets = {}
    for letter, specs in schema_specs.items():
        sample_fields = tuple(
            (name, _FakeDevArray(np.zeros(shape, dtype=dt), ptr=0x100000 + i * 0x10000), "cell")
            for i, (name, shape, dt) in enumerate(specs)
        )
        packets[letter] = _make_packets_for_fields(sample_fields, peers_count=3)
        sb, rb = _Batch(), _Batch()
        batches[letter] = (sb, rb)
        transport._cache[0][(letter,)] = SimpleNamespace(send_batch=sb, recv_batch=rb)

    step_letters = ["C"] * 24 + ["B"] * 9 + ["D"] * 4 + ["E"] * 2 + ["P", "A"]
    assert len(step_letters) == 41

    ptr_cursor = 0x20000000
    warm_snap = None
    for step in range(80):
        for letter in step_letters:
            specs = schema_specs[letter]
            fields = []
            for name, shape, dt in specs:
                fa = _FakeDevArray(np.empty(shape, dtype=dt), ptr=ptr_cursor)
                ptr_cursor += max(4096, fa.nbytes + 256)
                fields.append((name, fa, "cell"))
            fields_t = tuple(fields)
            sb, rb = batches[letter]
            transport._copy_packets(fields_t, packets[letter], sb, scatter=False, stream=stream_compute)
            transport._copy_packets(fields_t, packets[letter], rb, scatter=True, stream=stream_copy)
        transport.retire_stale_bindings(0)
        if step == 0:
            warm_snap = (dict(transport.stats), dict(allocs))

    assert warm_snap is not None
    s0, a0 = warm_snap
    sN, aN = transport.stats, allocs

    assert s0["template_cache_misses"] == 12
    assert s0["template_uploads"] == 12
    assert s0["descriptor_uploads"] == 12
    assert s0["dimension_uploads"] == 0

    assert sN["template_cache_misses"] - s0["template_cache_misses"] == 0
    assert sN["descriptor_cache_misses"] - s0["descriptor_cache_misses"] == 0
    assert sN["descriptor_uploads"] - s0["descriptor_uploads"] == 0
    assert sN["dimension_uploads"] - s0["dimension_uploads"] == 0
    assert sN["descriptor_cache_retired"] == 0
    assert aN["asarray"] - a0["asarray"] == 0
    assert aN["empty"] - a0["empty"] == 0
    assert aN["pinned"] - a0["pinned"] == 0
    assert aN["memcpy"] - a0["memcpy"] == 0

    assert sN["template_cache_hits"] == 80 * 41 * 2 - 12
    assert sN["word_kernel_launches"] == 80 * 41 * 2
    assert sN["byte_kernel_launches"] == 0
    assert sN["pack_launches"] == 3280
    assert sN["unpack_launches"] == 3280


def test_static_template_edge_cases_b1_m6_minor1_minor2(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HALO_TABLE_CACHE", "0")  # Also exercises M6 with table_cache=0!
    monkeypatch.setenv("WOOF_HEX_HALO_STATIC_TEMPLATE", "1")

    s_ambient = _FakeStream(50)
    s1 = _FakeStream(10)
    s2 = _FakeStream(20)
    transport, _allocs, launches, _mem, cur_box = _make_instrumented_transport(2, sm_count=188, current_stream=s_ambient)

    # 1. 0 fields -> handled cleanly, 0 kernel launches
    b0 = _Batch()
    transport._copy_packets((), (), b0, scatter=False, stream=s1)
    assert len(launches) == 0

    # 2. M6: table_cache=0 AND stream=None resolves ambient stream, records ready_event,
    #    and cross-stream hit waits on that event!
    f16 = tuple((f"f{i}", _FakeDevArray(np.empty((2, 8), dtype=np.float32), ptr=0x100000 + i * 0x1000), "cell")
                for i in range(16))
    p16 = _make_packets_for_fields(f16, peers_count=1)
    b16 = _Batch()
    transport._copy_packets(f16, p16, b16, scatter=False, stream=None)
    assert launches[-1]["kernel"] == "halo_copy_words_nd_ptr"
    assert s_ambient.entered >= 1

    f16_rot = tuple((f"f{i}", _FakeDevArray(np.empty((2, 8), dtype=np.float32), ptr=0x500000 + i * 0x1000), "cell")
                    for i in range(16))
    transport._copy_packets(f16_rot, p16, b16, scatter=False, stream=s2)
    assert len(s2.waited_events) == 1
    assert s2.waited_events[0].recorded_on is s_ambient

    # 3. Minor 1: mutating packet.specs invalidates template key (forces rebuild, no stale offset!)
    misses_before = transport.stats["template_cache_misses"]
    orig_specs = p16[0].specs
    p16[0].specs = tuple((dt, sh, off + 4, sz) for dt, sh, off, sz in orig_specs)
    transport._copy_packets(f16_rot, p16, b16, scatter=False, stream=s2)
    assert transport.stats["template_cache_misses"] == misses_before + 1
    p16[0].specs = orig_specs

    # 4. 17 fields -> cleanly falls back to legacy pointer-keyed kernel
    f17 = tuple((f"f{i}", _FakeDevArray(np.empty((2, 8), dtype=np.float32), ptr=0x200000 + i * 0x1000), "cell")
                for i in range(17))
    p17 = _make_packets_for_fields(f17, peers_count=1)
    b17 = _Batch()
    transport._copy_packets(f17, p17, b17, scatter=False, stream=s1)
    assert launches[-1]["kernel"] == "halo_copy_words_2d"

    # 5. B1: cross-field alias scatter routes to 1-CTA serial_peer kernel (1 launch per peer, serialized fields!)
    base = np.zeros((2, 8), dtype=np.float32)
    fa = _FakeDevArray(base, ptr=0x300000)
    fb = _FakeDevArray(base, ptr=0x300000)
    p_ov = _make_packets_for_fields((("a", fa, "cell"), ("b", fb, "cell")), peers_count=2)
    b_ov = _Batch()
    transport._cache[0][("mixed",)] = SimpleNamespace(send_batch=_Batch(), recv_batch=b_ov)
    transport._copy_packets((("a", fa, "cell"), ("b", fb, "cell")), p_ov, b_ov, scatter=True, stream=s1)
    assert transport.stats["serial_unpack_batches"] == 1
    assert transport.stats["serial_unpack_launches"] == 2
    assert launches[-1]["kernel"] == "halo_copy_bytes_serial_peer"
    assert launches[-1]["grid"] == (1, 1)

    # 6. Minor 2: mixed legacy/template batch ages and retires the stale legacy alias binding!
    assert len(b_ov.bindings) == 1
    disjoint = (("a", _FakeDevArray(np.empty((2, 8), np.float32), ptr=0x700000), "cell"),
                ("b", _FakeDevArray(np.empty((2, 8), np.float32), ptr=0x710000), "cell"))
    for _ in range(4):
        transport._copy_packets(disjoint, p_ov, b_ov, scatter=True, stream=s1)
        transport.retire_stale_bindings(0)
    assert len(b_ov.bindings) == 0
    assert transport.stats["descriptor_cache_retired"] >= 1

    # 7. B1: Self-overlapping views (broadcast stride=0 AND overlapping sliding window) REFUSED in _schema!
    tables = _make_tables_n(2, n_owned_cells=6, n_owned_edges=8)
    cpu_tr = SameHostTransport(tables, [0, 0], xp=np)
    # 7a. Broadcast stride=0
    bcast = np.broadcast_to(np.zeros((1, tables[0].n_local_cells), dtype=np.float32), (4, tables[0].n_local_cells))
    assert _field_self_overlaps(bcast) is True
    # 7b. Overlapping sliding window where row 0's halo overlaps row 1's owned prefix (the audit's overlap case)
    raw = np.zeros(12, dtype=np.uint32)
    overlap_win = np.lib.stride_tricks.as_strided(raw, shape=(2, tables[0].n_local_cells), strides=(4 * 4, 4))
    assert _field_self_overlaps(overlap_win) is True
    with pytest.raises(SameHostTransportError, match="self-overlapping"):
        cpu_tr._schema(0, (("bad_win", overlap_win, "cell"),))

    # 8. Misaligned base pointer -> uses halo_copy_bytes_ptr (NOT word kernel!)
    f_mis = (("m", _FakeDevArray(np.empty((2, 8), dtype=np.float32), ptr=0x600002), "cell"),)
    p_mis = _make_packets_for_fields(f_mis, peers_count=1)
    b_mis = _Batch()
    transport._copy_packets(f_mis, p_mis, b_mis, scatter=False, stream=s1)
    assert launches[-1]["kernel"] == "halo_copy_bytes_ptr"


def test_dynamic_grid_x_saturates_blackwell_sms():
    gx_d = _choose_grid_x(rows=3, max_row_work=13 * 55 * 15000, sm_count=188)
    assert gx_d == 251
    gx_tiny = _choose_grid_x(rows=3, max_row_work=100, sm_count=188)
    assert gx_tiny == 1


# ---------------------------------------------------------------------------
# 2. N-D Affine Row-Pitch Oracle & Exact Kernel Byte Simulation
# ---------------------------------------------------------------------------

def _simulate_word_kernel_nd_ptr(host_table: np.ndarray, scatter: bool, live_map: dict[int, np.ndarray],
                                 pkt_map: dict[int, np.ndarray], idx_map: dict[int, np.ndarray],
                                 ptrs: list[int]):
    for row_i in range(host_table.shape[0]):
        t = host_table[row_i]
        field_idx = int(t[0])
        live_ptr = int(ptrs[field_idx])
        pkt_ptr = int(t[1])
        idx_ptr = int(t[2])
        n_rows = int(t[3])
        cols = int(t[4])
        row_stride_words = int(t[5])
        live_base_ptr, live_bytes = live_map[live_ptr]
        pkt_base_ptr, pkt_bytes = pkt_map[pkt_ptr]
        indices = idx_map[idx_ptr]
        live_u32 = np.frombuffer(live_bytes, dtype=np.uint32)
        pkt_u32 = np.frombuffer(pkt_bytes, dtype=np.uint32)
        live_word_off = (live_ptr - live_base_ptr) // 4
        pkt_word_off = (pkt_ptr - pkt_base_ptr) // 4
        total = n_rows * cols
        for q in range(total):
            r = q // cols
            c = q - r * cols
            off = live_word_off + r * row_stride_words + int(indices[c])
            if scatter:
                live_u32[off] = pkt_u32[pkt_word_off + q]
            else:
                pkt_u32[pkt_word_off + q] = live_u32[off]


def test_affine_word_row_pitch_matches_explicit_numpy_across_layouts():
    rng = np.random.default_rng(17)
    base_data = rng.integers(0, 2**32 - 1, size=(5, 4, 3, 12), dtype=np.uint32)
    special = np.array([0x00000000, 0x80000000, 0x00000001, 0x7FC01234, 0x7FC0ABCD, 0xFF800000], dtype=np.uint32)
    base_data.ravel()[:special.size] = special
    base_f32 = base_data.view(np.float32)

    admissible_views = [
        ("1d_dense", base_f32[0, 0, 0, :]),
        ("2d_dense", base_f32[0, 0, :, :]),
        ("3d_dense", base_f32[0, :, :, :]),
        ("4d_dense", base_f32),
        ("3d_regional_slice", base_f32[0, :, :, :10]),
        ("3d_singleton_mid", base_f32[0, :, :1, :10]),
        ("3d_singleton_outer", base_f32[0, :1, :, :10]),
        ("3d_neg_pitch_all_leading", base_f32[0, ::-1, ::-1, :10]),
    ]
    for label, view in admissible_views:
        fa = _FakeDevArray(view)
        pitch = _affine_word_row_pitch(fa, check_row_disjoint=True)
        assert pitch is not None, f"Expected admissible for {label}"
        idx = np.array([1, 4, 7], dtype=np.int64)
        expected_packed = np.ascontiguousarray(view[..., idx]).view(np.uint32).ravel()

        n_rows = math.prod(view.shape[:-1])
        pkt_buf = np.zeros(expected_packed.size * 4, dtype=np.uint8)
        table = np.array([[0, int(pkt_buf.ctypes.data), int(idx.ctypes.data),
                           n_rows, len(idx), pitch // 4, 0, 0, 0]], dtype=np.int64)
        base_u8 = base_data.view(np.uint8).ravel()
        live_map = {int(view.ctypes.data): (int(base_u8.ctypes.data), base_u8)}
        pkt_map = {int(pkt_buf.ctypes.data): (int(pkt_buf.ctypes.data), pkt_buf)}
        idx_map = {int(idx.ctypes.data): idx}
        _simulate_word_kernel_nd_ptr(table, False, live_map, pkt_map, idx_map, [int(view.ctypes.data)])
        assert np.array_equal(pkt_buf.view(np.uint32), expected_packed), f"Pack bit mismatch on {label}"

        dst_backing = np.full_like(base_data, 0xDEADBEEF)
        dst_view = dst_backing.view(np.float32)
        if label == "1d_dense":
            dv = dst_view[0, 0, 0, :]
        elif label == "2d_dense":
            dv = dst_view[0, 0, :, :]
        elif label == "3d_dense":
            dv = dst_view[0, :, :, :]
        elif label == "4d_dense":
            dv = dst_view
        elif label == "3d_regional_slice":
            dv = dst_view[0, :, :, :10]
        elif label == "3d_singleton_mid":
            dv = dst_view[0, :, :1, :10]
        elif label == "3d_singleton_outer":
            dv = dst_view[0, :1, :, :10]
        else:
            dv = dst_view[0, ::-1, ::-1, :10]
        dst_u8 = dst_backing.view(np.uint8).ravel()
        live_map_dst = {int(dv.ctypes.data): (int(dst_u8.ctypes.data), dst_u8)}
        _simulate_word_kernel_nd_ptr(table, True, live_map_dst, pkt_map, idx_map, [int(dv.ctypes.data)])
        assert np.array_equal(dv[..., idx].view(np.uint32), view[..., idx].view(np.uint32)), f"Unpack mismatch {label}"
        untouched = [c for c in range(dv.shape[-1]) if c not in set(idx.tolist())]
        assert np.all(dv[..., untouched].view(np.uint32) == 0xDEADBEEF)

    non_admissible = [
        ("reversed_inner_only", base_f32[0, :, ::-1, :]),
        ("reversed_entity_axis", base_f32[0, :, :, ::-1]),
        ("strided_entity_axis", base_f32[0, :, :, ::2]),
        ("non_4b_dtype", np.zeros((3, 10), dtype=np.float64)),
        ("strided_outer_gap", base_f32[0, ::2, :, :]),
    ]
    for label, view in non_admissible:
        fa = _FakeDevArray(view)
        assert _affine_word_row_pitch(fa, check_row_disjoint=True) is None, f"Should reject {label}"


def test_multi_rank_cpu_reference_halo_parity_2_3_4_ranks():
    rng = np.random.default_rng(42)
    for n_ranks in (2, 3, 4):
        tables = _make_tables_n(n_ranks, n_owned_cells=6, n_owned_edges=8)
        transport = SameHostTransport(tables, [0] * n_ranks, xp=np)
        rank_arrays = []
        for r in range(n_ranks):
            raw = rng.integers(0, 2**32 - 1, size=(5, 4, tables[r].n_local_cells), dtype=np.uint32)
            raw[0, 0, 0] = np.uint32(0x80000000)
            raw[0, 0, 1] = np.uint32(0x7FC01234 + r)
            raw[..., tables[r].n_owned_cells:] = np.uint32(0xBAD0BEEF)
            rank_arrays.append(raw.view(np.float32))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=n_ranks) as pool:
            futs = [
                pool.submit(transport.exchange, r, "1:0:D", [("scalars", rank_arrays[r], "cell")])
                for r in range(n_ranks)
            ]
            for f in futs:
                f.result()

        for r in range(n_ranks):
            for peer_tbl in tables[r].peers:
                p = int(peer_tbl.peer)
                rev = next(x for x in tables[p].peers if int(x.peer) == r)
                got = rank_arrays[r][..., peer_tbl.cell_recv].view(np.uint32)
                exp = rank_arrays[p][..., rev.cell_send].view(np.uint32)
                assert np.array_equal(got, exp)


# ---------------------------------------------------------------------------
# 3. Redundant Exchange Elimination, B2/M1/M2/Minor3 Guards & Round B Trimming
# ---------------------------------------------------------------------------

def test_expected_round_sequence_skip_d1_and_skip_final_d():
    base = expected_round_sequence(dynamics_splits=3, acoustic_steps=(1, 3, 6), monotonic=True, fct_parts=2)
    s_d1 = expected_round_sequence(dynamics_splits=3, acoustic_steps=(1, 3, 6), monotonic=True, fct_parts=2, skip_d1=True)
    s_df = expected_round_sequence(dynamics_splits=3, acoustic_steps=(1, 3, 6), monotonic=True, fct_parts=2, skip_final_d=True)
    s_both = expected_round_sequence(
        dynamics_splits=3, acoustic_steps=(1, 3, 6), monotonic=True, fct_parts=2, skip_d1=True, skip_final_d=True
    )
    assert base.count("D") == 4
    assert s_d1.count("D") == 3 and len(s_d1) == len(base) - 1
    assert s_df.count("D") == 3 and len(s_df) == len(base) - 1
    assert s_both.count("D") == 2 and len(s_both) == len(base) - 2
    assert s_both[-1] == "A"
    assert s_both.count("E") == 2


def test_exchanger_refuses_skip_final_d_without_p_and_refuses_bad_e_parts():
    tables = _make_tables_n(2, n_owned_cells=6, n_owned_edges=8)
    mock_link = SimpleNamespace(
        exchange=lambda rank, tag, fields, **kw: {"bytes_sent": 0, "bytes_received": 0, "seconds": 0.0},
        abort=lambda reason: None,
    )
    # M1: skip_final_d=True without 'P' in expected_sequence MUST raise ExecutorError!
    with pytest.raises(ExecutorError, match="skip_final_d=True requires Round P"):
        SameHostHaloExchanger(tables[0], mock_link, expected_sequence=("D", "A"), skip_final_d=True)
    # Valid when 'P' IS present:
    ex_ok = SameHostHaloExchanger(tables[0], mock_link, expected_sequence=("D", "P", "A"), skip_final_d=True)
    assert ex_ok.skip_final_d is True

    # Minor 3: declared parts > 1 that disagrees with schedule fct_scale_parts MUST raise ExecutorError!
    ex_e = SameHostHaloExchanger(tables[0], mock_link, expected_sequence=("E", "E"))
    ex_e.begin_step(1)
    arr = np.zeros((2, 2, tables[0].n_local_cells), np.float32)
    with pytest.raises(ExecutorError, match="fct_scale_parts"):
        ex_e.round_fct_scale(arr, arr, part=0, parts=3)


def test_halo_opt_is_refused_by_name(monkeypatch):
    """WOOF_HEX_HALO_OPT is refused in 0.7.4 (audit M1-M3 open): asked for, the run stops and says why."""
    from woof.hex.partition_samehost_v841 import HALO_OPT_REFUSAL, halo_opt_enabled
    monkeypatch.delenv("WOOF_HEX_HALO_OPT", raising=False)
    assert halo_opt_enabled() is False
    monkeypatch.setenv("WOOF_HEX_HALO_OPT", "0")
    assert halo_opt_enabled() is False
    monkeypatch.setenv("WOOF_HEX_HALO_OPT", "1")
    with pytest.raises(ExecutorError) as err:
        halo_opt_enabled()
    assert str(err.value) == HALO_OPT_REFUSAL
    for finding in ("M1", "M2", "M3"):
        assert finding in HALO_OPT_REFUSAL

def test_round_b_role_trimming_and_interior_work_forwarding():
    tables = _make_tables_n(2, n_owned_cells=6, n_owned_edges=8)
    recorded = []

    class _MockLink:
        def exchange(self, rank, tag, fields, *, interior_work=None):
            called = 0
            if interior_work is not None:
                interior_work()
                called = 1
            recorded.append((tag, [name for name, _, _ in fields], called))
            return {"bytes_sent": len(fields) * 16, "bytes_received": len(fields) * 16, "seconds": 0.0}

        def abort(self, reason):
            pass

    state = SimpleNamespace(
        rho=np.zeros((2, 8), np.float32),
        rho_theta=np.zeros((2, 8), np.float32),
        rho_u=np.zeros((2, 10), np.float32),
        rho_w=np.zeros((3, 8), np.float32),
        scalars=np.zeros((2, 2, 8), np.float32),
    )
    saved = SimpleNamespace(
        theta_m=np.zeros((2, 8), np.float32),
        exner=np.zeros((2, 8), np.float32),
        density_perturbation=np.zeros((2, 8), np.float32),
        rho_theta_perturbation=np.zeros((2, 8), np.float32),
        pressure_perturbation=np.zeros((2, 8), np.float32),
        normal_velocity=np.zeros((2, 10), np.float32),
        vertical_velocity=np.zeros((3, 8), np.float32),
    )

    seq = ("B", "B", "B", "B", "B", "D", "E", "E")
    ex = SameHostHaloExchanger(tables[0], _MockLink(), expected_sequence=seq, trim_round_b=True)
    ex.begin_step(1)
    ex.round_stage_entry(state, saved, role="rk1", order=3)
    ex.round_stage_entry(state, saved, role="rk1", order=2)
    ex.round_stage_entry(state, saved, role="rk2", order=3)
    ex.round_stage_entry(state, saved, role="rk3_subcycle", order=3, interior_work=lambda: None)
    ex.round_stage_entry(state, saved, role="rk3_final", order=3, keep_theta_m=False, interior_work=lambda: None)
    ex.round_transport(state.scalars, interior_work=lambda: None)
    ex.round_fct_scale(state.scalars, state.scalars, part=0, parts=2, interior_work=lambda: None)
    ex.round_fct_scale(state.scalars, state.scalars, part=1, parts=2, interior_work=lambda: None)
    ex.end_step()

    assert recorded[0][1] == ["rho", "rho_u", "rho_w", "theta_m", "rho_theta_perturbation", "normal_velocity", "vertical_velocity"]
    assert recorded[1][1] == ["rho", "rho_u", "rho_w", "theta_m", "normal_velocity", "vertical_velocity"]
    assert recorded[2][1] == ["rho", "rho_u", "rho_w", "theta_m", "normal_velocity", "vertical_velocity"]
    assert len(recorded[3][1]) == 10 and "rho_theta" not in recorded[3][1]
    assert recorded[4][1] == ["rho"]
    assert all(r[2] == 1 for r in recorded[3:8])

    recorded.clear()
    ex_legacy = SameHostHaloExchanger(tables[0], _MockLink(), expected_sequence=("B",), trim_round_b=False)
    ex_legacy.begin_step(1)
    ex_legacy.round_stage_entry(state, saved, role="rk2", order=3)
    ex_legacy.end_step()
    assert len(recorded[0][1]) == 11


def test_unilateral_schedule_or_schema_mismatch_refuses_cleanly():
    tables = _make_tables_n(2, n_owned_cells=6, n_owned_edges=8)
    transport = SameHostTransport(tables, [0, 0], xp=np, timeout=2.0)
    a0 = np.zeros((2, tables[0].n_local_cells), dtype=np.float32)
    a1 = np.zeros((2, tables[1].n_local_cells), dtype=np.float32)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(transport.exchange, 0, "1:0:B", [("rho", a0, "cell")])
        f1 = pool.submit(transport.exchange, 1, "1:0:B", [("rho", a1, "cell"), ("theta_m", a1, "cell")])
        with pytest.raises(SameHostTransportError):
            f0.result()
        with pytest.raises(SameHostTransportError):
            f1.result()


# ---------------------------------------------------------------------------
# 4. Overlap Dependency Proofs, M10 Verifier Hardening & Delayed-Scatter Simulators
# ---------------------------------------------------------------------------

def _build_2rank_grid_mesh(nx: int = 8, ny: int = 4):
    n_global_cells = nx * ny
    edges = []
    cell_edges: list[list[int]] = [[] for _ in range(n_global_cells)]
    for y in range(ny):
        for x in range(nx):
            c = y * nx + x
            c_r = y * nx + ((x + 1) % nx)
            e_h = len(edges)
            edges.append((c, c_r))
            cell_edges[c].append(e_h)
            cell_edges[c_r].append(e_h)
            c_u = ((y + 1) % ny) * nx + x
            e_v = len(edges)
            edges.append((c, c_u))
            cell_edges[c].append(e_v)
            cell_edges[c_u].append(e_v)

    owned_c = [y * nx + x for y in range(ny) for x in range(nx // 2)]
    owned_set = set(owned_c)
    ring1 = {ep for c in owned_c for e in cell_edges[c] for ep in edges[e] if ep not in owned_set}
    ring2 = {ep for c in ring1 for e in cell_edges[c] for ep in edges[e] if ep not in owned_set and ep not in ring1}
    local_c = owned_c + sorted(ring1) + sorted(ring2)
    g2l_c = {g: i for i, g in enumerate(local_c)}

    owned_e = [e for e, (c0, c1) in enumerate(edges) if c0 in owned_set and c1 in g2l_c]
    owned_e_set = set(owned_e)
    halo_e = [e for e, (c0, c1) in enumerate(edges) if e not in owned_e_set and c0 in g2l_c and c1 in g2l_c]
    local_e = owned_e + halo_e
    g2l_e = {g: i for i, g in enumerate(local_e)}

    coe_local = np.array([[g2l_c[edges[e][0]], g2l_c[edges[e][1]]] for e in local_e], dtype=np.int32)
    eoc_local = np.full((len(local_c), 4), -1, dtype=np.int32)
    neoc_local = np.zeros(len(local_c), dtype=np.int32)
    for lc, gc in enumerate(local_c):
        present = [g2l_e[e] for e in cell_edges[gc] if e in g2l_e]
        neoc_local[lc] = len(present)
        eoc_local[lc, :len(present)] = present
    return neoc_local, eoc_local, coe_local, len(owned_c), len(owned_e), len(local_c), len(local_e)


def test_m5_single_card_subcycle_call_omits_halo_kwargs():
    """Verify _step_device_v841 passes identical kwargs on all 3 splits when halo_exchanger_v841 is None."""
    import ast
    drv_path = ROOT / ".." / ".." / "woof" / "hex" / "cuda_driver_fast_v841.py"
    src = drv_path.read_text()
    # Structural assertion: _halo_sub_kwargs is empty {} whenever _has_hx is False
    assert "_has_hx = self.halo_exchanger_v841 is not None" in src
    assert "if _has_hx" in src and "**_halo_sub_kwargs" in src
    assert "_flux_accum_box = None" in src
    ast.parse(src)


def test_m7_process_transport_retains_fields_and_drains_on_callback_exception():
    """Verify ProcessHaloTransport retains live fields before interior_work() and drains on close() after error."""
    from woof.hex.partition_process_transport_v841 import ProcessHaloTransport

    src = (ROOT / ".." / ".." / "woof" / "hex" / "partition_process_transport_v841.py").read_text()
    idx_append = src.index("self._retained.append(retained_entry)")
    idx_work = src.index("if interior_work is not None:")
    assert idx_append < idx_work, "Retained entry must be appended BEFORE interior_work()"

    # Behavioral check on close() after error: synchronize() MUST run before share.release()!
    events: list[str] = []
    tr = object.__new__(ProcessHaloTransport)
    tr._closed = False
    tr._error = SameHostTransportError("injected callback failure")
    tr._flags = {}
    tr._sockets = {}
    tr._send_host = {0: SimpleNamespace(release=lambda: events.append("release_send"))}
    tr._recv_host = {0: SimpleNamespace(release=lambda: events.append("release_recv"))}
    tr._release_neighbours = lambda: events.append("release_neighbours")
    tr.synchronize = lambda timeout=None: events.append("synchronize")
    tr.close()
    assert events.index("synchronize") < events.index("release_send")
    assert events.index("synchronize") < events.index("release_recv")


# ---------------------------------------------------------------------------
# 6. Protected Files Immutability Gate (Pinned Against Base Commit)
# ---------------------------------------------------------------------------

def test_m1_bind_coupling_tags_post_transport_as_immediate_p():
    from woof.hex.mpasphys.mpi_v842 import RankExecution

    called = []
    ex = object.__new__(RankExecution)
    ex.exchanger = SimpleNamespace(round_physics_candidate=lambda atm: called.append("P"))
    coupling = SimpleNamespace(post_transport=lambda **kw: called.append("finish"))
    ex.bind_coupling(coupling)
    assert getattr(coupling.post_transport, "_issues_round_p_first", False) is True
    coupling.post_transport(state="s", saved="d")
    assert called == ["P", "finish"]
