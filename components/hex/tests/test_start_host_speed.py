"""The host side of a large hex start runs on the cores it has, and builds the same words (no GPU).

THE COST THESE GUARD (15 km globe, x1.2621442, 55 levels, four same-host ranks, a job held to 8 cores of a 192-core
box, 26 Nov 2026): the processor-only part of the start, from the command to the launch of the rank processes,
was sampled.  Threads that should have run side by side were taking turns at the interpreter lock: each 16 MiB
block of the 40 GB of netCDF input was byte-swapped with the lock held, every partition's id list was sorted
with the lock held, the payload projection opened a worker for every field of a 192-core host on 8 cores, the
container's quota files were re-read for every blocked copy (3.3 s of the main thread), and the halo tables
were built twice.  Each test below pins one of those, and that the words are unchanged.
"""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import classic_netcdf, cpu_budget


def _every_kind_of_word(code, count, rng):
    raw = rng.integers(0, 256, count * np.dtype(code).itemsize, dtype=np.uint8)
    if code == "f4" and count >= 8:      # quiet and signalling NaNs with payloads, infinities, -0, a subnormal
        raw.view("u4")[:8] = [0x7fc00000, 0x7fa00001, 0xffc12345, 0x7f800001, 0xff800000, 0x7f800000, 0x80000000, 1]
    if code == "f8" and count >= 8:
        raw.view("u8")[:8] = [0x7ff8000000000000, 0x7ff4000000000001, 0xfff8123456789abc, 0x7ff0000000000001,
                              0xfff0000000000000, 0x7ff0000000000000, 0x8000000000000000, 1]
    return raw.view("=" + code)


@pytest.mark.parametrize("code", ["i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"])
def test_the_lock_free_swap_leaves_byteswaps_words(code):
    rng = np.random.default_rng(11)
    for count in (1, 7, 4096, (1 << 20) + 3):
        words = _every_kind_of_word(code, count, rng)
        expected = words.copy()
        expected.byteswap(inplace=True)
        swapped = words.copy()
        classic_netcdf.swap_in_place(swapped)
        assert swapped.dtype == expected.dtype
        assert swapped.tobytes() == expected.tobytes()
        # A block is a slice of the variable's array, not its start.
        whole = np.zeros(count + 3, dtype=words.dtype)
        whole[2:-1] = words
        classic_netcdf.swap_in_place(whole[2:-1])
        assert whole[2:-1].tobytes() == expected.tobytes()
        assert whole[0] == 0 and whole[1] == 0 and whole[-1] == 0


def test_a_block_swap_does_not_hold_the_interpreter_lock():
    """A second thread keeps running while a large block is swapped.  ``ndarray.byteswap`` held it for the whole
    call (measured on NumPy 2.5.5: the second thread waited the swap's full 30 ms for 256 MiB)."""
    words = np.arange(1 << 26, dtype=np.int32)          # 256 MiB: tens of milliseconds to swap
    stop = threading.Event()
    longest = [0.0]

    def tick():
        last = time.perf_counter()
        while not stop.is_set():
            now = time.perf_counter()
            longest[0] = max(longest[0], now - last)
            last = now

    probe = threading.Thread(target=tick)
    probe.start()
    ratios = []
    try:
        time.sleep(0.05)
        # With the lock held the probe's wait is the whole swap; released, it is a scheduler slice. A busy host can
        # also keep the probe off a core for a whole round (40 test workers on one host did, five rounds running),
        # so up to 20 rounds run and the first round where the probe kept running decides.
        for _ in range(20):
            longest[0] = 0.0
            began = time.perf_counter()
            classic_netcdf.swap_in_place(words)
            took = time.perf_counter() - began
            ratios.append(longest[0] / took)
            if ratios[-1] < 0.5:
                break
    finally:
        stop.set()
        probe.join()
    assert min(ratios) < 0.5, ratios


def test_the_quota_files_are_read_once_for_many_questions(monkeypatch, linux_box):
    calls = []
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: calls.append(1) or 4)
    monkeypatch.setattr(cpu_budget, "affinity_cpus", lambda: 32)
    assert [cpu_budget.available_cpus() for _ in range(50)] == [4] * 50
    assert len(calls) == 1
    # A changed quota is seen once the reading is older than QUOTA_SECONDS.
    monkeypatch.setattr(cpu_budget, "QUOTA_SECONDS", 0.0)
    assert cpu_budget.available_cpus() == 4
    assert len(calls) == 2


def test_a_replaced_quota_reader_is_asked_at_once(monkeypatch, linux_box):
    monkeypatch.setattr(cpu_budget, "affinity_cpus", lambda: 32)
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: 4)
    assert cpu_budget.available_cpus() == 4
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: 16)
    assert cpu_budget.available_cpus() == 16
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: None)
    assert cpu_budget.available_cpus() == 32


def test_affinity_is_still_read_every_time(monkeypatch, linux_box):
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: 61)
    seen = iter((32, 8, 2))
    monkeypatch.setattr(cpu_budget, "affinity_cpus", lambda: next(seen))
    assert [cpu_budget.available_cpus() for _ in range(3)] == [32, 8, 2]


@pytest.fixture
def linux_box(monkeypatch):
    monkeypatch.setattr(cpu_budget.sys, "platform", "linux")
    monkeypatch.setattr(cpu_budget, "_quota_reading", None)


def test_repeats_answers_what_unique_answered():
    from woof.hex.mpasphys.partition_v842 import _repeats
    rng = np.random.default_rng(5)
    for total in (1, 2, 17, 1000, 50_000):
        for _ in range(6):
            count = int(rng.integers(0, total + 1))
            ids = rng.permutation(total)[:count].astype(np.int64)
            assert _repeats(ids, total) is False
            assert (len(np.unique(ids)) != len(ids)) is False
            if count >= 1 and total > 1:
                doubled = np.concatenate((ids, ids[:1]))
                assert _repeats(doubled, total) is True
                assert len(np.unique(doubled)) != len(doubled)
    assert _repeats(np.zeros(0, dtype=np.int64), 5) is False


def test_maps_still_refuse_a_repeated_id():
    from woof.hex.mpasphys import partition_v842
    layout = SimpleNamespace(dimensions={"nCells": 6, "nEdges": 6, "nVertices": 6})
    names = {entity: pair for entity, pair in partition_v842._ENTITIES.items()}
    values = {}
    for entity, (ids_name, owned_name) in names.items():
        values[ids_name] = np.array([4, 1, 3], dtype=np.int64)
        values[owned_name] = 2
    maps = partition_v842._maps(layout, SimpleNamespace(**values))
    for entity in names:
        ids, owned, inverse = maps[entity]
        assert ids.tolist() == [4, 1, 3] and owned == 2
        assert inverse.tolist() == [0, 4, 2, 4, 3, 1, 4, 4]
    first = next(iter(names.values()))[0]
    values[first] = np.array([4, 1, 4], dtype=np.int64)
    with pytest.raises(ValueError, match="partition map"):
        partition_v842._maps(layout, SimpleNamespace(**values))


def test_the_projection_opens_workers_for_the_cores_it_may_use(monkeypatch):
    """Not one per field of the host: on 8 of 192 cores that was some 150 threads at the interpreter lock."""
    from woof.hex.mpasphys import partition_v842
    monkeypatch.setattr(cpu_budget, "available_cpus", lambda: 8)
    assert partition_v842._projection_workers(150) == 8
    assert partition_v842._projection_workers(3) == 3
    assert partition_v842._projection_workers(150, 2) == 2
    assert partition_v842._projection_workers(0) == 1


def test_request_options_hands_on_the_tables_it_built(tmp_path, monkeypatch):
    """The rank launcher takes the halo tables built while the layouts were verified, not a second build_all."""
    from woof.hex.drivers import samehost_forecast_v841 as door
    grid, layouts_file, part = (tmp_path / name for name in ("grid.nc", "layouts.npz", "graph.part.2"))
    for path in (grid, layouts_file, part):
        path.write_bytes(path.name.encode())
    layouts = [SimpleNamespace(_global_cells=10), SimpleNamespace(_global_cells=10)]
    tables = object()
    monkeypatch.setattr(door, "_layouts_and_tables", lambda path, **digests: (layouts, tables))
    arguments = SimpleNamespace(samehost_devices="0,1", samehost_layouts=layouts_file, samehost_part=part,
                                samehost_transport=None, samehost_reference=None, samehost_fingerprint_every=None)
    monkeypatch.setattr(door, "resolved_fingerprint_every", lambda arguments: None)
    options = door.request_options(arguments, SimpleNamespace(grid=grid, cells=10))
    assert options["layouts"] is layouts
    assert options["tables"] is tables
    import inspect
    from woof.hex.mpasphys import samehost_v842
    launcher = inspect.getsource(samehost_v842.run_samehost_ranks)
    assert "options.get('tables')" in launcher


def test_the_compile_pool_is_held_to_the_containers_quota(monkeypatch):
    """A box listing 256 CPUs under a 61-core quota (woof.hex.cpu_budget) opened one compiler process per listed
    core; affinity does not show a quota."""
    from woof.ingest import preparation_workers
    from woof.hex import kernel_plan
    monkeypatch.delenv(kernel_plan.WORKERS_ENVIRONMENT, raising=False)
    monkeypatch.setattr(kernel_plan.sys, "platform", "linux")
    monkeypatch.setattr(kernel_plan.os, "sched_getaffinity", lambda pid: set(range(256)), raising=False)
    monkeypatch.setattr(preparation_workers, "host_available_bytes", lambda *a, **k: 1 << 42)
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: 61)
    assert kernel_plan._workers() == 61
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: None)
    assert kernel_plan._workers() == 256
    monkeypatch.setattr(cpu_budget, "cgroup_cpus", lambda: 61)
    monkeypatch.setenv(kernel_plan.WORKERS_ENVIRONMENT, "12")
    assert kernel_plan._workers() == 12


def _small_payload(folder, fields=6):
    import hashlib
    import json
    data = np.asarray([[1., -0., 3.], [4., 5., 6.]], dtype='<f4', order='F')
    words = data.tobytes(order='F')
    rows, records = [], []
    for index in range(fields):
        name = f'field_{index}'
        (folder / f'{name}.bin').write_bytes(words)
        row = dict(pool='state', name=name, pool_name=name, kind='real',
                   dimensions=['nVertLevels', 'nCells'], shape=[2, 3], nlevels=2)
        record = {k: row[k] for k in ('pool', 'name', 'kind', 'dimensions', 'shape')}
        record.update(payload=f'{name}.bin', sha256=hashlib.sha256(words).hexdigest())
        rows.append(row)
        records.append(record)
    (folder / 'manifest.json').write_text(json.dumps(dict(schema='mpas-native-pool-payload-v1', fields=records)))
    return SimpleNamespace(fields=rows, configs={}, dimensions=dict(nVertLevels=2, nCells=2), indices={})


def test_two_hydrations_at_once_hash_each_payload_file_once(tmp_path, monkeypatch):
    """The projection's hydration and the global inputs' start in the same second: both hashed every file."""
    import hashlib
    from woof.hex.mpasphys import pool_v842
    layout = _small_payload(tmp_path)
    monkeypatch.setattr(pool_v842, "_VERIFIED_DIGESTS", {})
    monkeypatch.setattr(pool_v842, "_HASHING", {})
    real = hashlib.file_digest
    hashed = []
    both_in = threading.Barrier(2, timeout=20)
    release = threading.Event()

    def slow(handle, name):
        hashed.append(handle.name)
        release.wait(20)                       # hold every hash open until both hydrations have asked
        return real(handle, name)

    monkeypatch.setattr(pool_v842.hashlib, "file_digest", slow)
    results, errors = [], []

    def hydrate():
        try:
            both_in.wait()
            results.append(pool_v842.NativePoolHydration(None, layout, tmp_path))
        except BaseException as error:        # noqa: BLE001 - reported below
            errors.append(error)

    workers = [threading.Thread(target=hydrate) for _ in range(2)]
    for worker in workers:
        worker.start()
    time.sleep(0.5)                            # both are now inside, one hashing and one waiting, per file
    release.set()
    for worker in workers:
        worker.join(120)
    assert not errors, errors
    assert len(results) == 2
    assert sorted(hashed) == sorted(str(tmp_path / f'field_{index}.bin') for index in range(6))
    assert pool_v842._HASHING == {}
    for hydration in results:
        assert hydration.field_buffer('state', 'field_3').tobytes(order='F') == (tmp_path / 'field_3.bin').read_bytes()


def test_a_failed_hash_is_not_handed_on_as_a_digest(tmp_path, monkeypatch):
    from woof.hex.mpasphys import pool_v842
    layout = _small_payload(tmp_path, fields=1)
    monkeypatch.setattr(pool_v842, "_VERIFIED_DIGESTS", {})
    monkeypatch.setattr(pool_v842, "_HASHING", {})
    real = pool_v842.hashlib.file_digest
    monkeypatch.setattr(pool_v842.hashlib, "file_digest",
                        lambda handle, name: (_ for _ in ()).throw(OSError("read failed")))
    with pytest.raises(OSError, match="read failed"):
        pool_v842.NativePoolHydration(None, layout, tmp_path)
    assert pool_v842._HASHING == {} and pool_v842._VERIFIED_DIGESTS == {}
    monkeypatch.setattr(pool_v842.hashlib, "file_digest", real)
    pool_v842.NativePoolHydration(None, layout, tmp_path)      # the next hydration hashes the file itself
    (tmp_path / 'field_0.bin').write_bytes(b'\0' * 24)
    with pytest.raises(ValueError, match='digest differs'):
        pool_v842.NativePoolHydration(None, layout, tmp_path)


def _cold_init(path, cells, levels, data_model, seed=7, bad_block=None):
    """A small init with condensate in some columns of every block but one."""
    from netCDF4 import Dataset
    rng = np.random.default_rng(seed)
    with Dataset(path, "w", format=data_model) as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", cells)
        ds.createDimension("nVertLevels", levels)
        height = np.linspace(0.0, 1.0, levels)
        fields = {
            "rho": 1.2 * np.exp(-1.6 * height)[None, :] * (1 + 0.02 * rng.random((cells, levels))),
            "theta": 290.0 + 40.0 * height[None, :] + rng.random((cells, levels)),
            "qv": 0.012 * np.exp(-4 * height)[None, :] * rng.random((cells, levels)),
            "zz": 0.9 + 0.1 * rng.random((cells, levels)),
            "rho_base": 1.2 * np.exp(-1.6 * height)[None, :] * np.ones((cells, 1)),
            "theta_base": 290.0 + 40.0 * height[None, :] * np.ones((cells, 1)),
            "pressure_base": 1.0e5 * np.exp(-1.9 * height)[None, :] * np.ones((cells, 1)),
            "pressure_p": np.zeros((cells, levels)),
            "pressure": np.zeros((cells, levels)),
        }
        for name in ("qc", "qr", "qi", "qs", "qg"):
            mass = 1.0e-3 * rng.random((cells, levels)) * (rng.random((cells, 1)) < 0.4)
            mass[64:128] = 0.0                       # one whole block of clear columns
            fields[name] = mass
        if bad_block is not None:
            fields["qr"][bad_block * 64 + 3, 2] = -1.0e-6
        for name, value in fields.items():
            variable = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))
            variable[0] = value.astype("f4")
        ds.createVariable("surface_pressure", "f4", ("Time", "nCells"))[0] = np.zeros(cells, "f4")
        for name, value in (("fzm", np.full(levels, 0.5)), ("fzp", np.full(levels, 0.5)),
                            ("rdzu", np.full(levels, 1.0 / 400.0)), ("rdzw", np.full(levels, 1.0 / 400.0))):
            ds.createVariable(name, "f4", ("nVertLevels",))[:] = value.astype("f4")


@pytest.mark.parametrize("data_model", ["NETCDF3_64BIT_DATA", "NETCDF3_64BIT_OFFSET", "NETCDF4"])
def test_the_balance_on_threads_writes_the_one_thread_file(tmp_path, data_model):
    """2,560 blocks of the 15 km init were solved one after another; on threads each word is the same."""
    import shutil
    from woof.hex import init_balance
    one, many = tmp_path / "one.nc", tmp_path / "many.nc"
    _cold_init(one, cells=700, levels=9, data_model=data_model)
    shutil.copyfile(one, many)
    before = one.read_bytes()
    serial = init_balance.complete_init(one, block_size=64, workers=1)
    threaded = init_balance.complete_init(many, block_size=64, workers=6)
    assert serial["columns"] > 100 and serial["columns"] == threaded["columns"]
    for key in ("max_delta_density_percent", "max_delta_pressure_Pa", "species", "method"):
        assert serial[key] == threaded[key]
    assert set(serial) == set(threaded)
    assert one.read_bytes() != before
    assert one.read_bytes() == many.read_bytes()


def test_the_classic_file_is_read_on_the_threads(tmp_path, monkeypatch):
    from woof.hex import init_balance
    path = tmp_path / "init.nc"
    _cold_init(path, cells=700, levels=9, data_model="NETCDF3_64BIT_DATA")
    made = []
    real = init_balance._stored_words

    def recorded(*arguments, **options):
        made.append(real(*arguments, **options))
        return made[-1]

    monkeypatch.setattr(init_balance, "_stored_words", recorded)
    receipt = init_balance.complete_init(path, block_size=64, workers=4)
    assert receipt["columns"] > 100
    assert len(made) == 2 and made[0] is not None and made[1] is not None      # the words read, the words written
    # The views are let go of when the balance returns (a refused balance removes the file).
    assert made[0] == {} and made[1] == {}
    made.clear()
    init_balance.complete_init(path, block_size=64, workers=1)
    assert made == []


def test_a_refused_block_is_refused_on_threads_too(tmp_path):
    from woof.hex import init_balance
    for workers in (1, 5):
        path = tmp_path / f"bad{workers}.nc"
        _cold_init(path, cells=700, levels=9, data_model="NETCDF3_64BIT_DATA", bad_block=6)
        with pytest.raises(ValueError, match="invalid condensate in cold init"):
            init_balance.complete_init(path, block_size=64, workers=workers)


def test_a_large_file_read_ahead_of_its_hash_has_the_same_digest(tmp_path, monkeypatch):
    import hashlib
    from woof.hex import file_digest
    rng = np.random.default_rng(2)
    monkeypatch.setattr(file_digest, "_BLOCK", 1 << 12)
    for size in (0, 1, (1 << 12) - 1, 1 << 12, (1 << 12) + 1, 5 * (1 << 12), 37 * (1 << 12) + 17):
        path = tmp_path / f"f{size}.bin"
        words = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
        path.write_bytes(words)
        expected = hashlib.sha256(words).hexdigest()
        monkeypatch.setattr(file_digest, "READ_AHEAD_BYTES", 1 << 60)
        assert file_digest._hash(path) == expected
        monkeypatch.setattr(file_digest, "READ_AHEAD_BYTES", 0)
        assert file_digest._hash(path) == expected


def test_a_failed_read_ahead_is_raised_by_the_hash(tmp_path, monkeypatch):
    from woof.hex import file_digest
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 10000)
    monkeypatch.setattr(file_digest, "READ_AHEAD_BYTES", 0)
    monkeypatch.setattr(file_digest, "_BLOCK", 1 << 10)

    class Broken:
        def __init__(self, stream):
            self.stream, self.reads = stream, 0

        def fileno(self):
            return self.stream.fileno()

        def read(self, count):
            self.reads += 1
            if self.reads == 3:
                raise OSError("disk went away")
            return self.stream.read(count)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

    real_open = type(path).open
    monkeypatch.setattr(type(path), "open", lambda self, *a, **k: Broken(real_open(self, *a, **k)))
    with pytest.raises(OSError, match="disk went away"):
        file_digest._hash(path)
