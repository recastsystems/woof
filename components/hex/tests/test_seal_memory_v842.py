"""A checkpoint seal lets go of what it takes, and reads the card's words without publishing them into the host pools.

THE BREAKAGE (seal-mem, 21 Nov 2026): every seal published every resident pool field into the host pools before it read
them.  Those host pages are zero pages the run never writes otherwise (frames read the card), so the first seal made
them resident for the rest of the run, and each seal held the pools twice (the host mirror and the shard's copy).  The
lead rank of the two-host 43,324-cell 3 km disc kept 0.55 GiB after its 1 h seal; four ranks of the 337,297-cell disc
on one box kept 13.6 GiB and peaked at 80.7 GiB at the 2 h seal over the last frame.

These tests seal four times on two rank threads whose host pools are untouched zero pages and whose "card" holds the
words, and hold the process to: resident memory after every seal within a small margin of before the first; the peak
during a seal at most 1.5 times the pools the ranks seal; and the sealed words the ones publish + get_field gave.
"""
from copy import copy
from fractions import Fraction
from pathlib import Path
import gc
import os
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from woof.hex.mpasphys import checkpoint_shards_v842 as shards
from woof.hex.mpasphys.checkpoint_v842 import resolve_route
from woof.hex.mpasphys.device_pools_v842 import NativeDevicePoolViews
from woof.hex.mpasphys.moving_mpi_v842 import DistributedMoving, HostArrays, ServiceWords, WindowWords
from woof.hex.mpasphys.moving_v842 import SAVED_FIELDS, STATE_FIELDS, load_carrier

# serial: every test here holds THIS process's resident memory to a bar of a few tens of MiB, so it is run alone,
# not beside pytest-xdist workers. THE BREAKAGE IT PREVENTS (hex 0.7.6 final pass, G0 under 12 worksteal workers):
# test_four_seals_let_go_of_what_they_take read 0.055 GiB of growth against its 0.035 GiB bar from other tests'
# allocations in the same worker process, and passed 3 of 3 alone on the same venv.
pytestmark = [pytest.mark.skipif(not os.path.exists('/proc/self/status'), reason='reads resident memory from /proc'),
              pytest.mark.serial]

TEXT = "&nhyd_model\nconfig_start_time='2026-10-17_00:00:00'\n/\n"
CONFIG = SimpleNamespace(receipt=lambda: dict(suite='convection_permitting', options={}))
CELLS = 4
IDS = (np.array([2, 0, 3, 1], np.int32), np.array([3, 1, 2, 0], np.int32))   # 2 owned cells per rank, 2 halo
FIELDS = 24          # big pool fields a rank seals
ROWS = 262_144       # their leading extent: 262,144 x 5 local columns x 4 bytes = 5 MiB a field, 120 MiB a rank


def _give_back_free_heap():
    """Free heap pages back to the system (glibc's malloc_trim), so a reading counts what is held, not what the
    allocator keeps.  THE BREAKAGE THIS PREVENTS (public battery, 21 Dec 2026): after twenty thousand tests in one
    process the rank threads' first allocations stayed resident as free pages, and the growth read 0.057 GiB over its
    0.035 GiB bound in every reading; alone the test passes."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def resident_gib():
    for line in open('/proc/self/status'):
        if line.startswith('VmRSS'):
            return int(line.split()[1]) / 2**20
    raise RuntimeError('no VmRSS')


class Card(np.ndarray):
    """A host array standing for a device array: ``get`` downloads (a fresh host copy), as cupy's does."""

    def get(self, order='C'):
        return np.array(self, order=order).view(np.ndarray)


class Native:
    """The framework's host pools: live storage (zero pages until written), ``get_field`` a fresh copy, ``put_field``
    a copy into the storage (framework_backend_v842)."""

    def __init__(self, fields):
        self._storage = {key: [np.zeros(shape, dtype, order='F') for _ in range(levels)]
                         for key, (dtype, shape, levels) in fields.items()}
        self._fields = dict(fields)
        self.scheme_state = {}

    def field_storage(self, pool, name, *, level=1):
        return self._storage[pool, name][level - 1]

    def get_field(self, pool, name, *, level=1):
        return np.array(self._storage[pool, name][level - 1], order='F', copy=True)

    def put_field(self, pool, name, value, *, level=1, nlevels=1):
        target = self._storage[pool, name][level - 1]
        if value is not target:
            target[...] = value


def enabled(item):
    return True


def layout():
    rows = [dict(pool='diag_physics', name=f'big{index:02d}', pool_name=f'big{index:02d}',
                 dimensions=['nBig', 'nCells'], shape=[ROWS, CELLS + 1], nlevels=1, kind='real', components=[])
            for index in range(FIELDS)]
    rows.append(dict(pool='diag_physics', name='qke', pool_name='qke', dimensions=['nVertLevels', 'nCells'],
                     shape=[2, CELLS + 1], nlevels=2, kind='real', components=[]))
    rows += [dict(pool='sfc_input', name=name, pool_name=name, dimensions=['nCells'], shape=[CELLS + 1], nlevels=1,
                  kind='real', components=[]) for name in ('sst', 'xland', 'xice', 'isltyp', 'ivgtyp')]
    rows.append(dict(pool='sfc_input', name='isice_lu', pool_name='isice_lu', dimensions=[], shape=[], nlevels=1,
                     kind='integer', components=[]))
    stream = ''.join(f'<var name="{row["name"]}"/>' for row in rows if row['pool'] == 'diag_physics')
    return SimpleNamespace(fields=rows, configs=dict(config_do_restart=False, config_do_DAcycling=False),
                           dimensions=dict(nCells=CELLS, nEdges=CELLS, nVertices=CELLS, nVertLevels=2, nBig=ROWS),
                           root=ET.fromstring(f'<registry><streams><stream name="restart">{stream}</stream></streams>'
                                              '</registry>'),
                           enabled=enabled)


def partitions():
    return [SimpleNamespace(partition=rank, cell_l2g=ids, edge_l2g=ids, vertex_l2g=ids, n_owned_cells=2,
                            n_owned_edges=2, n_owned_vertices=2, n_local_cells=4, n_local_edges=4,
                            n_local_vertices=4, _global_cells=CELLS, _global_edges=CELLS, _global_vertices=CELLS)
            for rank, ids in enumerate(IDS)]


def member_inputs():
    mesh = SimpleNamespace(arrays=dict(areaCell=np.arange(CELLS, dtype=np.float32) + 1))
    grid = SimpleNamespace(vertical_grid=SimpleNamespace(zgrid=np.arange(12, dtype=np.float32).reshape(3, 4),
                                                         dzw=np.ones((2, 4), np.float32)))
    reference = SimpleNamespace(**{name: np.full((2, CELLS), index + 1, np.float32) for index, name in
                                   enumerate(('rho_base', 'rho_theta_base', 'pressure_base', 'exner_base'))})
    return (mesh, grid, None, None, reference, None, ('qv', 'qc', 'tke'))


class Collectives:
    def __init__(self, size):
        self.size, self.barrier, self.slots = size, threading.Barrier(size), [None] * size

    def comm(self, rank):
        shared = self

        class Comm:
            aborted = None

            def Get_rank(self):
                return rank

            def Get_size(self):
                return shared.size

            def gather(self, value, root=0):
                shared.slots[rank] = value
                shared.barrier.wait()
                result = list(shared.slots) if rank == root else None
                shared.barrier.wait()
                return result

            def bcast(self, value, root=0):
                if rank == root:
                    shared.slots[0] = value
                shared.barrier.wait()
                result = shared.slots[0]
                shared.barrier.wait()
                return result
        return Comm()


def rank_session(registry, rank):
    """A rank's session: host pools of untouched zero pages, the card holding every big field (full extent) and the
    rest of the words host-authoritative, and the views' own publish (NativeDevicePoolViews.publish)."""
    fields = {(row['pool'], row['pool_name']): (np.dtype(np.float32 if row['kind'] == 'real' else np.int32),
                                                tuple(row['shape'][:-1]) + (CELLS + 1,) if row['shape'] else (),
                                                row['nlevels'])
              for row in registry.fields}
    native = Native(fields)
    rng = np.random.default_rng(rank)
    views = SimpleNamespace(resident=True, resident_buffers={}, cp=np, native=native,
                            transfers=dict(publication_download_bytes=0))
    for row in registry.fields:
        if row['name'].startswith('big'):
            words = rng.standard_normal((ROWS, CELLS + 1), dtype=np.float32).view(Card)
            words.view(np.uint32)[0, 0] = 0x80000000                              # -0.0 survives
            views.resident_buffers[row['pool'], row['pool_name'], 1] = (
                native.field_storage(row['pool'], row['pool_name']), words, (...,))
    native._storage['diag_physics', 'qke'][1][...] = rng.standard_normal((2, CELLS + 1))
    session = SimpleNamespace(native=native, config=SimpleNamespace(suite='convection_permitting'),
                              precipitation_window=WindowWords({'rain': np.zeros(CELLS, np.float32)}),
                              surface_service=ServiceWords({'february': 29}), driver=None, device_pools=views)
    session.publish = lambda: NativeDevicePoolViews.publish(views)
    local = lambda shape: np.ascontiguousarray(rng.standard_normal(shape).astype(np.float32))
    dycore = SimpleNamespace(cp=HostArrays, atmosphere=SimpleNamespace(
        state=SimpleNamespace(**{k: local((3, 2, CELLS + 1) if k == 'scalars' else (3, CELLS + 1) if k == 'rho_w'
                                          else (2, CELLS + 1)) for k in STATE_FIELDS}),
        saved=SimpleNamespace(**{k: local((3, CELLS + 1) if k == 'vertical_velocity' else (2, CELLS + 1))
                                 for k in SAVED_FIELDS})))
    return session, dycore


def test_four_seals_let_go_of_what_they_take(tmp_path, monkeypatch):
    """Two ranks seal at 6, 12, 18 and 24 min.  Resident memory after every seal stays within 40 % of the sealed pools
    of before the first seal (the host pools are never written), and the peak during a seal stays under 1.5 times the
    pools the ranks seal (one copy of each rank's words, not the host mirror as well).

    40 % is under the one rank's copy of its words (half the pools) that a seal holding on to them would keep.  The
    process's own one-time growth when the ranks' threads and the writer start is not a seal's: on Python 3.11 it was
    0.058 GiB after every seal alike (the public battery's rehearsal, 21 Dec 2026), a quarter of these pools, and the
    seal-to-seal check below holds it to the same value each time."""
    monkeypatch.setenv(shards.ENVIRONMENT, '1')
    registry = layout()
    inputs = member_inputs()
    route, _ = resolve_route(SimpleNamespace(checkpoint_hours='0.1,0.2,0.3,0.4', history_every_minutes=6), TEXT)
    route.resolve_schedule(Fraction(1800), Fraction(60), [])
    route.begin('2026-10-17_00:00:00')
    route.bind_inputs(inputs, CONFIG)
    parts = partitions()
    collectives = Collectives(2)
    sessions = [rank_session(registry, rank) for rank in range(2)]
    pools_gib = 2 * FIELDS * ROWS * (CELLS + 1) * 4 / 2**30
    gc.collect()
    readings, peak, stop = [], [0.0], threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], resident_gib())
            time.sleep(0.002)

    errors = []
    sealed = threading.Barrier(3)

    def rank_run(rank):
        try:
            session, dycore = sessions[rank]
            prepared = dict(route=copy(route), control=None, layout=registry, mesh=inputs[0],
                            vertical=inputs[1].vertical_grid)
            moving = DistributedMoving(collectives.comm(rank), prepared, parts, None)
            values = dict(steps=30, dt=60, columns=SimpleNamespace(u_p=None, v_p=None), session=session,
                          dycore=dycore, mesh=None, vertical=None, names=inputs[6], layout=None, out=tmp_path)
            for step in (6, 12, 18, 24):
                assert moving.after_step(step, **values) is False
                moving._shards.wait()
                sealed.wait()      # the reading below
                sealed.wait()
            moving.finish(**values)
        except BaseException as error:
            errors.append(error)
            collectives.barrier.abort()
            sealed.abort()

    _give_back_free_heap()
    before = resident_gib()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    threads = [threading.Thread(target=rank_run, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(4):
            sealed.wait()
            gc.collect()
            _give_back_free_heap()
            readings.append(resident_gib())
            sealed.wait()
    except threading.BrokenBarrierError:
        pass
    for thread in threads:
        thread.join()
    stop.set()
    sampler.join()
    if errors:
        raise errors[0]
    grown = [round(value - before, 3) for value in readings]
    assert max(grown) < 0.40 * pools_gib, (f'resident memory grew {grown} GiB over {before:.3f} GiB after the seals '
                                          f'(sealed pools {pools_gib:.3f} GiB)')
    assert readings[-1] - readings[0] < 0.05 * pools_gib, f'grew from seal to seal: {grown} GiB'
    assert peak[0] - before < 1.5 * pools_gib, (f'a seal peaked {peak[0] - before:.3f} GiB over {before:.3f} GiB '
                                               f'(sealed pools {pools_gib:.3f} GiB)')
    for session, _ in sessions:      # the host pools were never written
        storage = session.native.field_storage('diag_physics', 'big00')
        assert not storage.any()
    carrier = load_carrier(tmp_path / 'checkpoint.t00001440.pkl')
    big = carrier['physics']['pools']['diag_physics.big00.1']
    for rank, (session, _) in enumerate(sessions):
        card = session.device_pools.resident_buffers['diag_physics', 'big00', 1][1]
        np.testing.assert_array_equal(big[..., IDS[rank][:2]].view(np.uint32),
                                      np.asarray(card)[..., :2].view(np.uint32))


def test_sealed_pools_are_the_words_publish_and_get_field_give():
    """Word for word, -0.0 included: the device words inside the resident extent, the host words outside it and in
    every field the card does not hold."""
    from woof.hex.mpasphys.moving_v842 import SealedPools
    fields = {('diag', 'a'): (np.dtype(np.float32), (3, 6), 2), ('diag', 'b'): (np.dtype(np.int32), (6,), 1),
              ('diag', 'c'): (np.dtype(np.float64), (2, 6), 1), ('diag', 'd'): (np.dtype(np.float32), (6,), 1)}
    words = {}
    for name in ('one', 'two'):
        rng = np.random.default_rng(3)
        native = Native(fields)
        for (pool, field), (dtype, shape, levels) in fields.items():
            for level in range(1, levels + 1):
                native.field_storage(pool, field, level=level)[...] = rng.integers(-9, 9, shape).astype(dtype)
        card = dict(a=rng.standard_normal((3, 4)).astype(np.float32), b=rng.integers(0, 9, 4).astype(np.int32),
                    c=rng.standard_normal((2, 4)))
        card['a'].view(np.uint32)[0, 0] = 0x80000000
        views = SimpleNamespace(resident=True, cp=np, native=native, transfers=dict(publication_download_bytes=0),
                                resident_buffers={('diag', name_, 1): (native.field_storage('diag', name_), card[name_]
                                                                       .view(Card), (..., slice(0, 4)))
                                                  for name_ in card})
        words[name] = (native, views)
    # 'one' publishes and reads the host pools, as the seal did; 'two' reads through SealedPools, writing nothing.
    native, views = words['one']
    NativeDevicePoolViews.publish(views)
    published = {(field, level): native.get_field('diag', field, level=level)
                 for (_, field), (_, _, levels) in fields.items() for level in range(1, levels + 1)}
    native, views = words['two']
    host_before = {key: np.array(value, copy=True) for key, value in
                   ((key, native.field_storage('diag', key[0], level=key[1])) for key in published)}
    reader = SealedPools(SimpleNamespace(native=native, device_pools=views))
    for (field, level), value in published.items():
        sealed = reader.get_field('diag', field, level=level)
        assert sealed.dtype == value.dtype and sealed.shape == value.shape
        assert sealed.flags.f_contiguous == value.flags.f_contiguous
        assert sealed.tobytes(order='A') == value.tobytes(order='A'), (field, level)
    for key, value in host_before.items():
        np.testing.assert_array_equal(native.field_storage('diag', key[0], level=key[1]), value)


def test_a_seal_step_publishes_the_host_pools_only_for_a_host_reader():
    """A checkpoint-only step publishes the state (its synchronize folds the diagnostics) but not the host pools; a
    tracker frame of a controlled moving route, step 0 and a final export still do."""
    from woof.hex.mpasphys.runtime_v842 import moving_host_pools_due, moving_publication_due
    route, _ = resolve_route(SimpleNamespace(checkpoint_hours='0.5', history_every_minutes=30), TEXT)
    moving = DistributedMoving(None, dict(route=route, control=None), [], None)
    for hook in (route, moving):
        assert moving_publication_due(hook, step=90, steps=180, dt=20)
        assert not moving_host_pools_due(hook, step=90, steps=180, dt=20)
        assert not moving_host_pools_due(hook, step=89, steps=180, dt=20)
        assert moving_host_pools_due(hook, step=0, steps=180, dt=20)
    framed = SimpleNamespace(checkpoint_due=lambda step, dt: step == 90, control=object(), frame_seconds=1800.0,
                             offset_seconds=0.0)
    assert moving_host_pools_due(framed, step=90, steps=180, dt=20)
    exporting = SimpleNamespace(checkpoint_due=lambda step, dt: step == 180, control=None, frame_seconds=0.0,
                                offset_seconds=0.0, export_path='carrier.pkl')
    assert moving_host_pools_due(exporting, step=180, steps=180, dt=20)


def test_a_joined_virtual_host_resumes_from_its_own_copy(tmp_path, monkeypatch):
    """`--hosts local0:0,local1:0 --restart-from F` hands host 1 rank 0's path F; host 1 reads its own copy under
    F's folder (.multihost/host1/), where its shards and the manifest mirror were sealed."""
    from woof.hex.mpasphys import checkpoint_v842
    given = tmp_path / 'checkpoint.f001.pkl'
    own = tmp_path / '.multihost' / 'host1' / given.name
    own.parent.mkdir(parents=True)
    own.with_name(own.name + '.json').write_text('{}')
    read = []

    def load(path):
        read.append(Path(path))
        raise LookupError('read')
    monkeypatch.setattr(checkpoint_v842, 'load_carrier', load)
    monkeypatch.setenv('WOOF_HEX_MULTIHOST_HOST_INDEX', '1')
    with pytest.raises(LookupError):
        resolve_route(SimpleNamespace(restart_from=str(given), checkpoint_hours=None, history_every_minutes=60), TEXT)
    assert read == [own.resolve()]
    monkeypatch.delenv('WOOF_HEX_MULTIHOST_HOST_INDEX')
    read.clear()
    with pytest.raises(LookupError):
        resolve_route(SimpleNamespace(restart_from=str(given), checkpoint_hours=None, history_every_minutes=60), TEXT)
    assert read == [given.resolve()]
