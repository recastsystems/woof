"""The MPAS-route history writer's fast paths write the bytes the serial paths wrote (no GPU).

THE COST THESE REMOVE (24 km globe over 8 cards, 192 cores, 2026-11-25): history took 81.6 s of a 115 s
integration.  A frame took 36-45 s to encode, one fell due every 13 s, and two were allowed in flight, so the
forecast waited on its writer; inside the encode the frame's 10 GB of raw words were copied to the handoff one
field after another on one thread.  The raw words are now placed on several cores (``RawHandoff``), a frame
assembled on rank 0 is assembled straight into the files the stream bridge reads (``FrameStore``), and the
bound on frames in flight follows the host's cores and free memory (``PhysicsStreams.frames_allowed``).
Every file is the file the serial path wrote, byte for byte; the queue is still bounded and a failed frame
still fails the run.
"""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import restart_v842 as rv
from woof.hex.mpasphys import streams_output_v842 as so
from woof.hex.mpasphys.samehost_v842 import assemble_snapshot
from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
from woof.hex.output import HistoryField


def _arrays():
    rng = np.random.default_rng(7)
    wide = rng.standard_normal((55, 1000)).astype(np.float32)
    return [rng.standard_normal((1000, 55)).astype(np.float32),
            np.arange(6000, dtype=np.int32).reshape(1000, 6),
            wide.T,                                              # not C contiguous: tofile's own path
            np.frombuffer(b'abcd' * 16, dtype='S1').copy(),
            np.zeros((0, 4), dtype=np.float32),                  # an empty field still gets its (empty) file
            rng.standard_normal(3).astype(np.float64),
            np.array([True, False, True]),
            np.float32([[-0.0, np.nan], [1e-45, np.inf]])]


@pytest.mark.parametrize('threads', ['1', '4', None])
def test_raw_handoff_places_the_bytes_tofile_wrote(tmp_path, monkeypatch, threads):
    if threads is None:
        monkeypatch.delenv('WOOF_HEX_STREAM_HANDOFF_THREADS', raising=False)
    else:
        monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF_THREADS', threads)
    arrays = _arrays()
    words = rv.RawHandoff()
    sink = {}
    with rv.stage_sink(sink):
        placed = [words.place(array, tmp_path / f'field-{index}.raw') for index, array in enumerate(arrays)]
        assert not any(os.path.exists(path) for path in placed), 'nothing is written before flush'
        words.flush()
    for index, (array, path) in enumerate(zip(arrays, placed)):
        reference = tmp_path / f'reference-{index}.raw'
        array.tofile(reference)
        assert path == str(tmp_path / f'field-{index}.raw')
        assert open(path, 'rb').read() == reference.read_bytes(), index
    assert sink['handoff_copied_bytes'] == sum(a.nbytes for a in arrays) and sink['handoff_seconds'] >= 0


def test_handoff_threads_knob(monkeypatch):
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF_THREADS', '1')
    assert rv.handoff_threads(222) == 1
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF_THREADS', '64')
    assert rv.handoff_threads(222) == 64 and rv.handoff_threads(3) == 3
    monkeypatch.delenv('WOOF_HEX_STREAM_HANDOFF_THREADS')
    monkeypatch.setattr(rv, 'usable_cores', lambda: 192)
    assert rv.handoff_threads(222) == 16
    assert rv.handoff_threads(0) == 1


def test_a_failed_handoff_file_fails_the_write(tmp_path):
    words = rv.RawHandoff()
    words.place(np.ones(8, dtype=np.float32), tmp_path / 'ok.raw')
    words.place(np.ones(8, dtype=np.float32), tmp_path / 'no-such-folder' / 'field.raw')
    with pytest.raises(OSError):
        words.flush()


def test_a_frame_store_field_is_handed_over_in_place(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path))
    store = rv.FrameStore.create(1 << 20)
    assert store is not None and store.directory.parent == tmp_path
    assert store.directory.name.startswith(f'{rv._HANDOFF_PREFIX}p{os.getpid()}-'), 'a dead run is swept by PID'
    field = store.empty((10, 3), np.float32)
    field[...] = np.arange(30, dtype=np.float32).reshape(10, 3)
    own = rv.own_file(field)
    assert own is not None and os.path.dirname(own) == str(store.directory)
    assert rv.own_file(np.asarray(field)) == own                      # the view write_stream takes
    assert rv.own_file(HistoryField(field, ('nCells', 'nSoilLevels')).values) == own
    assert rv.own_file(field[1:]) is None and rv.own_file(field[:, :2]) is None    # part of the file
    assert rv.own_file(field.T) is None                               # not the file's order
    assert rv.own_file(np.array(field)) is None                       # a copy in ordinary memory
    words = rv.RawHandoff()
    assert words.place(np.asarray(field), tmp_path / 'never-written.raw') == own
    words.flush()
    assert not (tmp_path / 'never-written.raw').exists() and words.mapped == 1
    assert open(own, 'rb').read() == np.arange(30, dtype=np.float32).tobytes()
    assert isinstance(store.empty((0, 3), np.float32), np.ndarray)    # nothing to map
    store.release()
    assert not store.directory.exists()


def test_a_frame_store_is_declined_without_room_or_by_knob(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path))
    assert rv.FrameStore.create(1 << 62) is None                      # the frame does not fit twice over
    monkeypatch.setenv('WOOF_HEX_STREAM_FRAME_MAPS', '0')
    assert rv.FrameStore.create(1024) is None
    monkeypatch.delenv('WOOF_HEX_STREAM_FRAME_MAPS')
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', 'scratch')
    assert rv.FrameStore.create(1024) is None
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path / 'absent'))
    assert rv.FrameStore.create(1024) is None


def _two_rank_frame():
    parts = [SimpleNamespace(cell_l2g=np.array([0, 2, 4, 1]), n_owned_cells=3,
                             edge_l2g=np.array([1, 0, 2]), n_owned_edges=2,
                             vertex_l2g=np.array([0]), n_owned_vertices=1),
             SimpleNamespace(cell_l2g=np.array([1, 3, 0]), n_owned_cells=2,
                             edge_l2g=np.array([2, 1]), n_owned_edges=1,
                             vertex_l2g=np.array([1, 0]), n_owned_vertices=1)]
    layout = SimpleNamespace(dimensions={'nCells': 5, 'nEdges': 3, 'nVertices': 2})
    rows = {name: ({'name': name, 'pool': pool}, None) for name, pool in
            (('theta', 'state'), ('u', 'state'), ('ter', 'mesh'), ('cellsOnEdge', 'mesh'), ('rdzw', 'mesh'),
             ('xtime', 'state'))}
    rng = np.random.default_rng(11)
    snapshots = []
    for rank, part in enumerate(parts):
        local_cells, local_edges = len(part.cell_l2g), len(part.edge_l2g)
        snapshots.append({
            'theta': HistoryField(rng.standard_normal((local_cells, 4)).astype(np.float32), ('nCells', 'nVertLevels'), {}),
            'u': HistoryField(rng.standard_normal((local_edges, 4)).astype(np.float32), ('nEdges', 'nVertLevels'), {}),
            'ter': HistoryField(rng.standard_normal(local_cells).astype(np.float32), ('nCells',), {}),
            'cellsOnEdge': HistoryField(np.array([[1, 2], [2, 0], [1, 1]][:local_edges], dtype=np.int32),
                                        ('nEdges', 'TWO'), {}),
            'rdzw': HistoryField(np.float32([1.0, 2.0, 3.0, 4.0]), ('nVertLevels',), {}),
            'xtime': '2026-11-25_12:00:00'})
    return snapshots, parts, rows, layout


def test_a_frame_assembled_into_a_frame_store_holds_the_same_words(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path))
    snapshots, parts, rows, layout = _two_rank_frame()
    plain = assemble_snapshot(snapshots, parts, rows, layout, workers=1)
    store = rv.FrameStore.create(4096)
    mapped = assemble_snapshot(snapshots, parts, rows, layout, allocate=store.empty)
    assert list(mapped) == list(plain)
    for name, item in plain.items():
        if not isinstance(item, HistoryField):
            assert mapped[name] == item
            continue
        assert mapped[name].dimensions == item.dimensions
        assert np.asarray(mapped[name].values).tobytes() == np.asarray(item.values).tobytes(), name
    # Every field with a decomposed axis is its own file; a replicated field stays rank 0's words.
    for name in ('theta', 'u', 'ter', 'cellsOnEdge'):
        own = rv.own_file(np.asarray(mapped[name].values))
        assert own is not None and open(own, 'rb').read() == np.asarray(plain[name].values).tobytes(), name
    assert rv.own_file(np.asarray(mapped['rdzw'].values)) is None
    store.release()


def test_ranks_holding_column_major_words_assemble_the_same_frame():
    snapshots, parts, rows, layout = _two_rank_frame()
    plain = assemble_snapshot(snapshots, parts, rows, layout, workers=1)
    turned = [{name: (HistoryField(np.asfortranarray(item.values), item.dimensions, item.attrs)
                      if isinstance(item, HistoryField) else item) for name, item in snapshot.items()}
              for snapshot in snapshots]
    assembled = assemble_snapshot(turned, parts, rows, layout)
    for name, item in plain.items():
        if isinstance(item, HistoryField):
            assert np.asarray(assembled[name].values).tobytes() == np.asarray(item.values).tobytes(), name


# ---------------------------------------------------------------- the real stream bridge, byte for byte

def _stream_fixture(stream, packages):
    from woof.hex.streams_v842 import field_definition
    fields = {}
    dimensions = {'Time': 1, 'StrLen': 64, 'nCells': 1500, 'nEdges': 7, 'nVertices': 9, 'nVertLevels': 55,
                  'nVertLevelsP1': 56, 'nVertLevelsP2': 57, 'nSoilLevels': 4, 'TWO': 2, 'maxEdges': 6,
                  'maxEdges2': 12, 'vertexDegree': 3, 'nMonths': 12, 'nOro': 4}
    rng = np.random.default_rng(3)
    for name in stream.fields(packages, physics=True):
        definition = field_definition(name, physics=True)
        dims = tuple(d for d in definition['dimensions'] if d != 'Time')
        for dim in dims:
            dimensions.setdefault(dim, 2)
        if name in ('initial_time', 'xtime', 'Time'):
            continue
        if definition['type'] == 'text':
            fields[name] = 'TEST'
            continue
        shape = tuple(dimensions[d] for d in dims)
        data = rng.standard_normal(shape).astype(np.float32)
        if definition['type'] in ('integer', 'logical'):
            data = (data * 100).astype(np.int32)
        elif data.size > 4:
            data.view(np.uint32).flat[1] = 0x7fc01234      # a NaN payload survives every path
            data.flat[0] = np.float32(-0.0)
        fields[name] = HistoryField(data, dims)
    mesh = SimpleNamespace(arrays={}, dimensions=dimensions, attrs={}, converted_connectivity=())
    return mesh, fields


@pytest.fixture
def bridge():
    if not os.environ.get('WOOF_HEX_RW_MPAS_STREAM'):
        try:
            found = rv._bridge()
        except Exception:
            pytest.skip('real rw_mpas_stream artifact not supplied')
        # These tests need the build this release pins (ordered metadata). A tree checkout (the public CI's editable
        # install) bundles no helper, so the lookup reaches the engine's own older build, which refuses the ordered
        # request: that is the test host's bridge, not a defect of the writer. The wheel bundles the pinned build.
        import hashlib
        import json
        from pathlib import Path
        pins = json.loads((Path(rv.__file__).parent / 'data' / 'engine-bridges.json').read_text())
        want = pins['bridges']['rw_mpas_stream']['sha256']
        have = hashlib.sha256(Path(found).read_bytes()).hexdigest()
        if have != want:
            pytest.skip(f'the rw_mpas_stream found ({found}, sha256 {have[:12]}) is not the build this release pins '
                        f'({want[:12]}); set WOOF_HEX_RW_MPAS_STREAM to the pinned build to run')


@pytest.mark.parametrize('compressed', [True, False])
def test_history_file_bytes_do_not_depend_on_how_the_words_were_handed_over(tmp_path, monkeypatch, bridge, compressed):
    from woof.hex.streams_v842 import _all_packages, registry_stream
    packages = _all_packages()
    stream = registry_stream('output', physics=True)
    options = dict(stream.options, type='output', clobber_mode='overwrite')
    if compressed:
        options.update(output_interval='01:00:00', filename_template='history.$Y-$M-$D_$h.$m.$s.nc')
        options.pop('filename_interval', None)
    stream = replace(stream, options=options)
    mesh, fields = _stream_fixture(stream, packages)
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path / 'shm'))
    (tmp_path / 'shm').mkdir()

    def write(name, words, sink=None):
        path = tmp_path / name
        with rv.stage_sink({} if sink is None else sink):
            rv.write_stream(path, stream, mesh, words, '2026-11-25_13:00:00', initial_time='2026-11-25_12:00:00',
                            active_packages=packages, scratch=tmp_path / 'scratch')
        return path.read_bytes()

    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF_THREADS', '1')
    serial = write('serial.nc', fields)
    monkeypatch.delenv('WOOF_HEX_STREAM_HANDOFF_THREADS')
    threaded = write('threaded.nc', fields)
    store = rv.FrameStore.create(sum(v.values.nbytes for v in fields.values() if isinstance(v, HistoryField)))
    mapped_fields = {}
    for name, item in fields.items():
        if isinstance(item, HistoryField):
            target = store.empty(item.values.shape, item.values.dtype)
            target[...] = item.values
            item = HistoryField(target, item.dimensions, item.attrs)
        mapped_fields[name] = item
    sink = {}
    mapped = write('mapped.nc', mapped_fields, sink)
    store.release()
    # Fields kept column-major (a host field captured in its storage's order) are read as they lie.
    column_major = {name: (HistoryField(np.asfortranarray(item.values), item.dimensions, item.attrs)
                           if isinstance(item, HistoryField) and item.values.ndim > 1 else item)
                    for name, item in fields.items()}
    assert any(not item.values.flags.c_contiguous for item in column_major.values() if isinstance(item, HistoryField))
    turned = write('column-major.nc', column_major)
    assert threaded == serial, 'the threaded handoff changed the file'
    assert mapped == serial, 'the in-place handoff changed the file'
    assert turned == serial, 'column-major fields changed the file'
    assert sink['handoff_mapped_fields'] > 0 and sink['bridge_seconds'] > 0
    assert not any((tmp_path / 'shm').iterdir()), 'a handoff folder was left behind'


# ---------------------------------------------------------------- frames in flight follow the host

def _bare(frame_bytes=0, inflight=0):
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer._inflight = deque([None] * inflight)
    writer._frame_bytes = frame_bytes
    return writer


def test_frames_allowed_is_the_old_bound_on_a_small_host_and_before_the_first_frame(monkeypatch):
    monkeypatch.delenv('WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT', raising=False)
    monkeypatch.setattr(so, '_host_memory_available', lambda: 1 << 41)
    monkeypatch.setattr(so, 'usable_cores', lambda: 192)
    assert _bare(frame_bytes=0).frames_allowed() == PhysicsStreams.FRAMES_IN_FLIGHT == 2
    monkeypatch.setattr(so, 'usable_cores', lambda: 16)
    assert _bare(frame_bytes=10 << 30).frames_allowed() == 2
    monkeypatch.setattr(so, 'usable_cores', lambda: 24)
    assert _bare(frame_bytes=1 << 30).frames_allowed() == 3


def test_frames_allowed_grows_with_cores_and_free_memory_and_stays_bounded(monkeypatch):
    monkeypatch.delenv('WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT', raising=False)
    monkeypatch.setattr(so, 'usable_cores', lambda: 192)
    monkeypatch.setattr(so, '_host_memory_available', lambda: 1800 << 30)
    assert _bare(frame_bytes=10 << 30).frames_allowed() == PhysicsStreams.FRAMES_IN_FLIGHT_MAX == 8
    # 64 GB free holds one more 10 GB frame three times over within half of what is free.
    monkeypatch.setattr(so, '_host_memory_available', lambda: 64 << 30)
    assert _bare(frame_bytes=10 << 30, inflight=0).frames_allowed() == 2
    assert _bare(frame_bytes=10 << 30, inflight=2).frames_allowed() == 3
    monkeypatch.setattr(so, '_host_memory_available', lambda: 20 << 30)
    assert _bare(frame_bytes=10 << 30, inflight=5).frames_allowed() == 5      # no room for another
    monkeypatch.setattr(so, '_host_memory_available', lambda: None)
    assert _bare(frame_bytes=10 << 30).frames_allowed() == 2


def test_usable_cores_is_the_affinity_not_the_machine():
    if not hasattr(os, 'sched_getaffinity'):
        pytest.skip('no affinity on this system')
    assert rv.usable_cores() == len(os.sched_getaffinity(0)) >= 1
    before = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(before)})
        assert rv.usable_cores() == 1 and rv.handoff_threads(64) == 1
    finally:
        os.sched_setaffinity(0, before)


def test_frames_in_flight_knob(monkeypatch):
    monkeypatch.setenv('WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT', '1')
    assert _bare(frame_bytes=1).frames_allowed() == 1
    monkeypatch.setenv('WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT', '6')
    assert _bare().frames_allowed() == 6


def _queue_writer(monkeypatch, allowed):
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer._inflight = deque()
    writer._held_first = None
    writer._host_sets = [{}]
    monkeypatch.setattr(PhysicsStreams, 'frames_allowed', lambda self: allowed)
    return writer


def test_the_forecast_waits_when_the_queue_is_full(monkeypatch):
    writer = _queue_writer(monkeypatch, allowed=3)
    release = threading.Event()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for slot in range(3):
            writer._inflight.append((pool.submit(lambda: (release.wait(120), [])[1]), {}, slot))
            writer._host_sets.append({})
        waited = {}

        def take():
            began = time.perf_counter()
            waited['slot'] = writer._free_slot()
            waited['seconds'] = time.perf_counter() - began

        thread = threading.Thread(target=take)
        thread.start()
        time.sleep(0.3)
        assert thread.is_alive(), 'a fourth frame was taken with three in flight'
        release.set()
        thread.join(120)
    assert not thread.is_alive() and waited['seconds'] >= 0.25
    assert len(writer._inflight) <= 2 and waited['slot'] in range(4)


def test_a_slot_is_free_at_once_below_the_bound(monkeypatch):
    writer = _queue_writer(monkeypatch, allowed=8)
    release = threading.Event()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for slot in range(3):
            writer._inflight.append((pool.submit(lambda: (release.wait(120), [])[1]), {}, slot))
            writer._host_sets.append({})
        began = time.perf_counter()
        slot = writer._free_slot()
        assert time.perf_counter() - began < 0.2 and slot == 3 and len(writer._inflight) == 3
        release.set()


def test_a_failed_frame_still_fails_the_run(monkeypatch):
    writer = _queue_writer(monkeypatch, allowed=8)
    failed = Future()
    failed.set_exception(RuntimeError('compressed write: disk full'))
    writer._inflight.append((failed, {}, 0))
    with pytest.raises(RuntimeError, match='disk full'):
        writer._free_slot()                                            # the next frame's capture
    writer._inflight.append((failed, {}, 0))
    with pytest.raises(RuntimeError, match='disk full'):
        writer._drain()                                                # or close


def test_stage_seconds_are_kept_by_side():
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer._add_stage_seconds('forecast_thread', dict(capture=0.5, slot_wait=1.0))
    writer._add_stage_seconds('forecast_thread', dict(capture=0.25))
    writer._add_stage_seconds('writer', dict(bridge_seconds=3.0, note='text is not summed'))
    receipt = writer.stage_receipt()
    assert receipt['forecast_thread'] == {'capture': 0.75, 'slot_wait': 1.0}
    assert receipt['writer'] == {'bridge_seconds': 3.0} and receipt['frames_in_flight_max'] == 0


# ---------------------------------------------------------------- host fields: one read of the live storage

class _LiveNative:
    """A framework backend's two ways to a host field: the live storage, and get_field's whole copy."""

    def __init__(self, live):
        self.live, self.copies = live, 0

    def field_storage(self, pool, name, *, level=1):
        return self.live[pool, name]

    def get_field(self, pool, name, *, level=1):
        self.copies += 1
        return np.array(self.live[pool, name], order='F', copy=True)


class _CopyingNative:
    def __init__(self, live):
        self.live = live

    def get_field(self, pool, name, *, level=1):
        return np.array(self.live[pool, name], order='F', copy=True)


def _host_fields():
    rng = np.random.default_rng(5)
    live = {('mesh', 'edgesOnEdge'): np.asfortranarray(rng.integers(0, 1000, size=(400_001, 12), dtype=np.int32)),
            ('mesh', 'zgrid'): np.asfortranarray(rng.standard_normal((300_001, 56)).astype(np.float32)),
            ('mesh', 'meshDensity'): np.asfortranarray(rng.standard_normal(300_001).astype(np.float32)),
            ('state', 'Time'): np.asfortranarray(np.float32([16777216.0]))}
    expected = {key: tuple(n - 1 if n > 100 else n for n in array.shape) for key, array in live.items()}
    return live, expected


@pytest.mark.parametrize('threads', [1, 8])
def test_host_fields_are_read_once_from_the_live_storage_into_reused_storage(monkeypatch, threads):
    monkeypatch.setattr(PhysicsStreams, 'HOST_COPY_THREADS', threads)
    live, expected = _host_fields()
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer.native = _LiveNative(live)
    writer._host_storage = {}

    def frame():
        copies = []
        words = {key: writer._host_field(*key, expected[key], copies) for key in live}
        writer._copy_host_fields(copies)
        return words

    def reference(key):
        return _CopyingNative(live).get_field(*key)[tuple(slice(0, n) for n in expected[key])].copy()

    first = frame()
    for key, words in first.items():
        assert words.shape == expected[key] and words.dtype == live[key].dtype
        # The storage's own memory order (column-major for a field of two axes or more), the same logical words.
        assert words.flags.f_contiguous and (words.ndim < 2 or not words.flags.c_contiguous), key
        assert words.tobytes() == reference(key).tobytes(), key
        assert np.array_equal(words, reference(key))
    assert writer.native.copies == 0, 'get_field copied a field whole'
    live['mesh', 'zgrid'][...] += 1
    second = frame()
    assert all(second[key] is first[key] for key in live), 'the slot did not reuse its storage'
    assert second['mesh', 'zgrid'].tobytes() == reference(('mesh', 'zgrid')).tobytes()
    pool = getattr(writer, '_host_copy_pool', None)
    assert (pool is None) == (threads == 1)
    if pool is not None:
        pool.shutdown()


def test_a_backend_without_live_storage_keeps_its_two_copies():
    live, expected = _host_fields()
    writer = PhysicsStreams.__new__(PhysicsStreams)
    writer.native = _CopyingNative(live)
    writer._host_storage = {}
    copies = []
    key = ('mesh', 'zgrid')
    words = writer._host_field(*key, expected[key], copies)
    assert not copies and not writer._host_storage
    assert words.tobytes() == live[key][:300_000].copy().tobytes() and words.flags.c_contiguous


def test_frame_stores_left_at_close_are_removed(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path))
    writer = PhysicsStreams.__new__(PhysicsStreams)
    kept = writer._hold_frame_store(rv.FrameStore.create(1024))
    done = writer._hold_frame_store(rv.FrameStore.create(1024))
    assert writer._hold_frame_store(None) is None
    writer._drop_frame_store(done)
    writer._drop_frame_store(None)
    assert not done.directory.exists() and kept.directory.exists() and writer._frame_stores == {kept}
    # close() releases what is left (here: the part of close that does so).
    for store in list(writer._frame_stores):
        writer._drop_frame_store(store)
    assert not kept.directory.exists() and not any(tmp_path.iterdir())


def test_frame_store_fields_hold_no_file_descriptor(tmp_path, monkeypatch):
    """Many fields over many frames in flight: the maps must not each keep a descriptor (24 km, 8 cards, Errno 24)."""
    import sys
    if sys.version_info < (3, 13) or not os.path.isdir('/proc/self/fd'):
        pytest.skip('needs mmap trackfd (Python 3.13) and /proc/self/fd')
    monkeypatch.setenv('WOOF_HEX_STREAM_HANDOFF', str(tmp_path))
    store = rv.FrameStore.create(1 << 20)
    assert store is not None
    before = len(os.listdir('/proc/self/fd'))
    fields = [store.empty((64, 55), np.float32) for _ in range(300)]
    assert len(os.listdir('/proc/self/fd')) - before < 5
    for i, field in enumerate(fields):
        field[...] = i
    assert isinstance(fields[7], np.memmap) and fields[7].mode == 'w+'
    assert rv.own_file(fields[7]) == fields[7].filename
    fields[7].flush()
    words = np.fromfile(fields[7].filename, dtype=np.float32).reshape(64, 55)
    assert (words == 7).all()
    del fields
    store.release()
