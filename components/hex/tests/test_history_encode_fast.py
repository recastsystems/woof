"""The history encoder (rust/history-deflate v3, woof.hex.history_encode): fast, the same bytes, the same values."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import types
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from woof.hex import history_compression, history_deflate, history_encode
from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
from woof.hex.history_chunks import write_variable

CRATE = Path(__file__).resolve().parents[1] / "rust/history-deflate"


@pytest.fixture(scope="module")
def library():
    if not sys.platform.startswith("linux"):
        pytest.skip("the HDF5 filter-table hook is built for Linux")
    if history_deflate.library_path() is None:
        cargo = shutil.which("cargo")
        if cargo is None:
            pytest.skip("cargo is not on PATH to build rust/history-deflate")
        subprocess.run([cargo, "build", "--release", "--manifest-path", str(CRATE / "Cargo.toml")], check=True)
    ready = history_deflate.prepare()
    assert ready["engaged"], ready
    return ready


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _field(levels: int, cells: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = (np.sin(np.arange(cells, dtype=np.float32) * 1e-3) * 3).astype(np.float32)
    out = np.empty((levels, cells), dtype=np.float32)
    for k in range(levels):
        out[k] = 280 - 0.5 * k + base + rng.standard_normal(cells, dtype=np.float32) * 0.05
    return out


def _cached_writer(path: Path, arrays: Mapping[str, np.ndarray], caches: Mapping[str, int]) -> None:
    """A writer whose variables carry chosen chunk caches (each regime of history_encode.direct_chunks)."""
    from netCDF4 import Dataset
    first = next(iter(arrays.values()))
    with Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("Time", None)   # every writer the encoder serves has an unlimited time axis
        ds.createDimension("nCells", first.shape[1])
        ds.createDimension("nVertLevels", first.shape[0])
        for name in sorted(arrays):
            variable = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1,
                                         chunksizes=(1, 25_000, 7))
            variable.set_var_chunk_cache(size=caches[name], nelems=1009, preemption=0.75)
            variable.setncattr("units", "K")
            write_variable(variable, arrays[name].T[None])


def test_direct_chunk_rule_regimes_keep_the_single_thread_bytes(tmp_path, library):
    # 60,013 cells x 31 levels in chunks of (25,000 x 7) = 700,000 B: 3 x 5 = 15 chunks, edge chunks padded.
    arrays = {"a_bigger_than_cache": _field(31, 60_013, 1), "b_one_fits": _field(31, 60_013, 2),
              "c_three_fit": _field(31, 60_013, 3), "d_noise": np.random.default_rng(4).standard_normal(
                  (31, 60_013)).astype(np.float32)}
    chunk = 25_000 * 7 * 4
    caches = {"a_bigger_than_cache": chunk // 2, "b_one_fits": chunk + chunk // 2, "c_three_fit": 3 * chunk + 10,
              "d_noise": chunk + 1}
    plain, fast = tmp_path / "plain.nc", tmp_path / "fast.nc"
    _cached_writer(plain, arrays, caches)
    with history_deflate.encoder() as stats:
        _cached_writer(fast, arrays, caches)
    assert _sha(plain) == _sha(fast)
    rows = stats["encode_stats"]["variables"]
    assert rows["a_bigger_than_cache"]["direct"] == 15 and rows["a_bigger_than_cache"]["hooked"] == 0
    assert rows["b_one_fits"]["direct"] == 14 and rows["b_one_fits"]["hooked"] == 1
    # Three fit: HDF5's own eviction order (learned on a shadow dataset) goes straight in; the rest via the cache.
    assert rows["c_three_fit"]["direct"] > 0 and rows["c_three_fit"]["direct"] + rows["c_three_fit"]["hooked"] == 15
    assert rows["d_noise"]["direct"] == 14
    assert stats["misses"] == 0 and stats["unused"] == 0 and stats["hits"] == stats["chunks"] == 60


def test_cache_order_matches_hdf5_partial_edge_chunks(library):
    """The order is HDF5's own, not the order of writing: with an unlimited time axis the partly written chunk 2 of
    this shape leaves the cache before chunk 0 (with a fixed axis it left after chunk 4)."""
    with history_deflate.encoder():
        evicted, remaining, flushed = history_encode.cache_order(history_deflate._State.library, (127, 300_002),
                                                        [1, 100_001, 43], (67_108_864, 1000, 0.75))
    assert evicted[:5] == (2, 0, 1, 3, 4), evicted
    assert sorted(evicted + remaining) == list(range(9)) and sorted(flushed) == sorted(remaining)


def test_direct_chunks_rule():
    assert history_encode.direct_chunks(100, 64, 7) == 7
    assert history_encode.direct_chunks(40, 64, 7) == 6
    assert history_encode.direct_chunks(32, 64, 7) == 0
    assert history_encode.direct_chunks(64, 64, 1) == 0
    # The 15 km L127 shapes (netCDF-C 4.10.1 defaults, 64 MiB caches): cells 52 MB, edges 85 MB, 2-D 10 MB.
    cache = 67_108_864
    assert history_encode.direct_chunks(54_526_056, cache, 25) == 24
    assert history_encode.direct_chunks(85_384_100, cache, 47) == 47
    assert history_encode.direct_chunks(10_485_768, cache, 1) == 0


def test_encoder_memory_stays_under_four_gib_with_every_core():
    gib4 = 4096 * 1024 * 1024
    for chunk in (85_384_100, 54_526_056, 20_971_776):
        for cores in (8, 24, 64, 192):
            sized = history_encode.plan(chunk, cores)
            bound = chunk + chunk // 1000 + 4096
            cache_path = 3 * (history_encode.CHUNK_CACHE_BYTES + 2 * bound)
            assert sized["budget"] + cache_path <= gib4, (chunk, cores, sized)
            assert sized["budget"] >= 2 * 2 * chunk
            assert sized["workers"] == cores  # every core: the old cap of 16 is gone


def _small_frame(seed=1, cells=40_961, edges=122_877, levels=55, soil=4):
    rng = np.random.default_rng(seed)
    smooth = np.linspace(250, 320, cells, dtype=np.float32)
    arrays = {name: (rng.standard_normal((levels, cells)) * 1e-4).astype(np.float32) for name in proof.SCALAR_NAMES}
    arrays.update(theta=(smooth[None, :] + np.arange(levels, dtype=np.float32)[:, None]).astype(np.float32),
                  normal_u=np.sin(np.arange(levels * edges, dtype=np.float32)).reshape(levels, edges),
                  w=np.zeros((levels + 1, cells), dtype=np.float32),
                  smois=rng.uniform(0, 0.4, (soil, cells)).astype(np.float32),
                  t2=smooth.copy(), refl10cm=rng.uniform(-30, 60, (levels, cells)).astype(np.float32),
                  cuprec=rng.uniform(0, 1e-3, cells).astype(np.float32))
    static = {"indexToCellID": np.arange(1, cells + 1, dtype=np.int32),
              "latCell": rng.uniform(-1, 1, cells).astype(np.float32),
              "lonCell": rng.uniform(0, 6, cells).astype(np.float32),
              "ter": rng.uniform(0, 3000, cells).astype(np.float32),
              "indexToEdgeID": np.arange(1, edges + 1, dtype=np.int32),
              "latEdge": rng.uniform(-1, 1, edges).astype(np.float32),
              "lonEdge": rng.uniform(0, 6, edges).astype(np.float32)}
    return {"arrays": arrays, "receipt": {"step": 6}, "valid_time": "2026-11-25_12:00:00"}, static


@pytest.fixture
def mesh(monkeypatch):
    for name, value in (("N_CELLS", 40_961), ("N_EDGES", 122_877), ("N_LEVELS", 55),
                        ("N_INTERFACES", 56), ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)


class _Lazy(Mapping):
    """A frame whose fields arrive one at a time: records every read, refuses bulk reads."""

    def __init__(self, arrays):
        self._arrays = arrays
        self.reads: list[str] = []

    def __getitem__(self, name):
        self.reads.append(name)
        return self._arrays[name]

    def __iter__(self):
        return iter(self._arrays)

    def __len__(self):
        return len(self._arrays)

    def __contains__(self, name):
        return name in self._arrays

    def values(self):
        raise AssertionError("the writer read every field at once (.values())")

    def items(self):
        raise AssertionError("the writer read every field at once (.items())")


def test_writer_reads_a_lazy_frame_one_field_at_a_time_in_sorted_order(tmp_path, library, mesh):
    snapshot, static = _small_frame()
    eager = tmp_path / "eager.nc"
    proof.write_snapshot_netcdf(eager, snapshot, static)
    for inside in (False, True):
        lazy = _Lazy(snapshot["arrays"])
        path = tmp_path / f"lazy-{inside}.nc"
        frame = {**snapshot, "arrays": lazy}
        if inside:
            with history_deflate.frame(proof.write_snapshot_netcdf, (path, frame, static)) as stats:
                proof.write_snapshot_netcdf(path, frame, static)
            assert stats["misses"] == 0 and stats["unused"] == 0
            assert "refl10cm_max" in stats["encode_stats"]["variables"]
        else:
            proof.write_snapshot_netcdf(path, frame, static)
        assert lazy.reads == sorted(snapshot["arrays"]), lazy.reads
        assert _sha(path) == _sha(eager)


def _values(path: Path) -> dict[str, np.ndarray]:
    from netCDF4 import Dataset
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        return {name: np.asarray(v[...]) for name, v in ds.variables.items()}


def _layout(path: Path) -> dict:
    from netCDF4 import Dataset
    with Dataset(path) as ds:
        return {"format": ds.data_model, "dims": {k: len(v) for k, v in ds.dimensions.items()},
                "attrs": {k: str(ds.getncattr(k)) for k in ds.ncattrs()},
                "vars": [(n, v.dimensions, str(v.dtype), v.chunking(), v.filters(),
                          {k: str(v.getncattr(k)) for k in v.ncattrs()}) for n, v in ds.variables.items()]}


def test_deflate_fast_keeps_every_value_and_the_layout(tmp_path, library, mesh, monkeypatch):
    snapshot, static = _small_frame(7)
    default = tmp_path / "default.nc"
    proof.write_snapshot_netcdf(default, snapshot, static)
    monkeypatch.setenv(history_compression.CODEC_ENVIRONMENT, "deflate-fast")
    fast = tmp_path / "fast.nc"
    with history_deflate.frame(proof.write_snapshot_netcdf, (fast, snapshot, static)) as stats:
        proof.write_snapshot_netcdf(fast, snapshot, static)
    assert stats["codec"] == "libdeflate" and stats["history_codec"] == "deflate-fast"
    assert stats["misses"] == 0 and stats["unused"] == 0
    assert _sha(fast) != _sha(default)
    assert _layout(fast) == _layout(default)
    a, b = _values(default), _values(fast)
    assert a.keys() == b.keys() and "refl10cm_max" in a and "xtime" in a
    for name in a:
        assert a[name].dtype == b[name].dtype and a[name].tobytes() == b[name].tobytes(), name
    # In-process, outside any frame, the opt-in codec opens its own encoder rather than write the default.
    again = tmp_path / "again.nc"
    proof.write_snapshot_netcdf(again, snapshot, static)
    assert _layout(again) == _layout(default)
    assert all(_values(again)[n].tobytes() == a[n].tobytes() for n in a)


def test_unknown_or_unbuilt_codecs_are_refused_by_name(monkeypatch):
    monkeypatch.setenv(history_compression.CODEC_ENVIRONMENT, "zstd")
    with pytest.raises(ValueError, match="zstd history is not built"):
        history_compression.history_codec()
    monkeypatch.setenv(history_compression.CODEC_ENVIRONMENT, "lz4")
    with pytest.raises(ValueError, match="unknown history codec 'lz4'"):
        history_compression.history_codec()
    monkeypatch.setenv(history_compression.CODEC_ENVIRONMENT, "deflate-fast")
    assert history_compression.history_codec() == "deflate-fast"
    monkeypatch.delenv(history_compression.CODEC_ENVIRONMENT)
    assert history_compression.history_codec() == "deflate"


def test_deflate_fast_with_the_encoder_off_is_refused_not_written_the_default_way(tmp_path, mesh, monkeypatch):
    monkeypatch.setattr(history_deflate._State, "library", None)
    monkeypatch.setattr(history_deflate._State, "fault", "WOOF_HEX_HISTORY_DEFLATE=off")
    monkeypatch.setenv(history_compression.CODEC_ENVIRONMENT, "deflate-fast")
    snapshot, static = _small_frame(3)
    with pytest.raises(RuntimeError, match="deflate-fast"):
        proof.write_snapshot_netcdf(tmp_path / "refused.nc", snapshot, static)
    assert not (tmp_path / "refused.nc").exists()


def _replay_module(cells: int, levels: int):
    module = types.ModuleType("hex_replay_writer")
    module.N_CELLS, module.N_LEVELS, module.N_EDGES, module.N_INTERFACES, module.N_SOIL_LEVELS = (
        cells, levels, 3 * (cells - 2), levels + 1, 0)

    def write_snapshot_netcdf(path, snapshot, static):
        from netCDF4 import Dataset
        with Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
            ds.createDimension("Time", 1)
            ds.createDimension("nCells", cells)
            ds.createDimension("nVertLevels", levels)
            ds.createDimension("nEdges", 3 * (cells - 2))
            ds.createDimension("nVertLevelsP1", levels + 1)
            for name, value in sorted(snapshot["arrays"].items()):
                var = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"), zlib=True, complevel=1)
                write_variable(var, np.asarray(value, dtype=np.float32).T[None])
        return {"path": str(path)}

    write_snapshot_netcdf.__module__ = module.__name__
    module.write_snapshot_netcdf = write_snapshot_netcdf
    sys.modules[module.__name__] = module
    return module


@pytest.mark.parametrize("cells,fields,aliases", [(300_002, 12, 4)])
def test_over_400_l127_chunks_under_pressure_no_misses_no_orphans(tmp_path, library, monkeypatch, cells, fields, aliases):
    """The 26 Nov collapse (PROFILE-code replay_deflate.py): workers finishing out of order filled the store with
    chunks HDF5 had already compressed itself.  12 fields x 4 aliases at L127: 432 chunks, 64 MiB of room."""
    monkeypatch.setenv(history_deflate.BUDGET_ENVIRONMENT, "64")
    module = _replay_module(cells, 127)
    base = [_field(127, cells, s) for s in range(fields)]
    arrays = {f"f{i:02d}_{r}": a for r in range(aliases) for i, a in enumerate(base)}
    path = tmp_path / "replay.nc"
    with history_deflate.frame(module.write_snapshot_netcdf, (path, {"arrays": arrays}, {})) as stats:
        module.write_snapshot_netcdf(path, {"arrays": arrays}, {})
    assert stats["chunks"] >= 400, stats["chunks"]
    assert stats["misses"] == 0 and stats["unused"] == 0, {k: stats[k] for k in ("hits", "misses", "unused")}
    assert stats["hits"] == stats["chunks"]


@pytest.mark.skipif(os.environ.get("HEX_HEAVY_TESTS") != "1",
                    reason="21 GB of input at the 15 km L127 shape: set HEX_HEAVY_TESTS=1 on a node with 8 GB free")
def test_fifteen_km_l127_400_chunks_two_gib_no_misses_no_orphans(tmp_path, library, monkeypatch):
    monkeypatch.setenv(history_deflate.BUDGET_ENVIRONMENT, "2048")
    module = _replay_module(2_621_442, 127)
    base = [_field(127, 2_621_442, s) for s in range(4)]
    arrays = {f"f{i:02d}_{r}": a for r in range(4) for i, a in enumerate(base)}
    path = tmp_path / "replay15.nc"
    with history_deflate.frame(module.write_snapshot_netcdf, (path, {"arrays": arrays}, {})) as stats:
        module.write_snapshot_netcdf(path, {"arrays": arrays}, {})
    assert stats["chunks"] == 400
    assert stats["misses"] == 0 and stats["unused"] == 0


@pytest.mark.parametrize("flush_points", ["off", "on"])
@pytest.mark.parametrize("cells,levels", [(163_842, 55), (655_362, 55)])
def test_the_forecast_writer_puts_every_chunk_straight_in_and_keeps_the_bytes(tmp_path, library, monkeypatch,
                                                                                cells, levels, flush_points):
    """Off (the default), chunks HDF5 keeps in its cache go through it with precomputed bytes, and the rest straight
    in. On (WOOF_HEX_HISTORY_FLUSH_POINTS, experimental), write_snapshot_netcdf calls the session's flush points, so
    chunks HDF5 keeps in its cache (all of a variable that fits, 3 of 4 at 60 km, a 2-D field, the last of each 15 km
    variable) go straight in at the next definition; one chunk a variable still goes through H5Dwrite (it initialises
    the dataset's storage as HDF5's first write does). Shapes: every variable cached (60 km L55 cells), a 2-chunk
    cache of 36.7 MB edge chunks."""
    monkeypatch.setenv(history_encode.FLUSH_POINTS_ENVIRONMENT, flush_points)
    edges = 3 * (cells - 2)
    for name, value in (("N_CELLS", cells), ("N_EDGES", edges), ("N_LEVELS", levels),
                        ("N_INTERFACES", levels + 1), ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    rng = np.random.default_rng(11)
    arrays = {n: (280 + rng.standard_normal((levels, cells)) * 0.1).astype(np.float32) for n in ("qv", "theta")}
    arrays.update(normal_u=rng.standard_normal((levels, edges)).astype(np.float32),
                  t2=rng.standard_normal(cells).astype(np.float32),
                  smois=rng.uniform(0, 0.4, (4, cells)).astype(np.float32),
                  w=rng.standard_normal((levels + 1, cells)).astype(np.float32))
    static = {"indexToCellID": np.arange(cells, dtype=np.int32), "latCell": np.zeros(cells, np.float32),
              "lonCell": np.zeros(cells, np.float32), "ter": np.zeros(cells, np.float32),
              "indexToEdgeID": np.arange(edges, dtype=np.int32), "latEdge": np.zeros(edges, np.float32),
              "lonEdge": np.zeros(edges, np.float32)}
    snapshot = {"arrays": arrays, "receipt": {"step": 3}}
    plain, fast = tmp_path / "plain.nc", tmp_path / "fast.nc"
    proof.write_snapshot_netcdf(plain, snapshot, static, _hash_file=False)
    with history_deflate.frame(proof.write_snapshot_netcdf, (fast, snapshot, static)) as stats:
        proof.write_snapshot_netcdf(fast, snapshot, static, _hash_file=False)
    assert _sha(plain) == _sha(fast)
    totals = stats["encode_stats"]["totals"]
    if flush_points == "on":
        assert totals["hooked"] <= len(arrays) and totals["direct"] > totals["hooked"]
    assert stats["misses"] == 0 and stats["unused"] == 0 and stats["hits"] == stats["chunks"]


def _forecast_frame(monkeypatch, cells, levels, seed=11):
    edges = 3 * (cells - 2)
    for name, value in (("N_CELLS", cells), ("N_EDGES", edges), ("N_LEVELS", levels),
                        ("N_INTERFACES", levels + 1), ("N_SOIL_LEVELS", 4)):
        monkeypatch.setattr(proof, name, value)
    rng = np.random.default_rng(seed)
    arrays = {n: (280 + rng.standard_normal((levels, cells)) * 0.1).astype(np.float32) for n in ("qv", "theta")}
    arrays.update(normal_u=rng.standard_normal((levels, edges)).astype(np.float32),
                  t2=rng.standard_normal(cells).astype(np.float32),
                  smois=rng.uniform(0, 0.4, (4, cells)).astype(np.float32),
                  w=rng.standard_normal((levels + 1, cells)).astype(np.float32))
    static = {"indexToCellID": np.arange(cells, dtype=np.int32), "latCell": np.zeros(cells, np.float32),
              "lonCell": np.zeros(cells, np.float32), "ter": np.zeros(cells, np.float32),
              "indexToEdgeID": np.arange(edges, dtype=np.int32), "latEdge": np.zeros(edges, np.float32),
              "lonEdge": np.zeros(edges, np.float32)}
    return {"arrays": arrays, "receipt": {"step": 3}}, static


def test_wind_farm_fields_written_after_the_fields_keep_the_single_thread_bytes(tmp_path, library, monkeypatch):
    """--wind-farms frames (verify 1, 26 Nov 2026): the wind fields are written after the Fields block, and the
    encoder refused them ("the frame's input is closed"), so no wind-farm frame was written at all."""
    cells, levels = 163_842, 55
    snapshot, static = _forecast_frame(monkeypatch, cells, levels)
    rng = np.random.default_rng(99)
    snapshot["valid_time"] = "2026-11-25_12:00:00"
    snapshot["wind_fields"] = {
        "wind_farm_drag": (rng.standard_normal((3, cells), dtype=np.float32), ("nWindLevels", "nCells"), "m s-2"),
        "wind_farm_power": (rng.standard_normal((cells,), dtype=np.float32), ("nCells",), "W")}
    snapshot["wind_metadata"] = '{"farms": 2}'
    plain, fast = tmp_path / "plain.nc", tmp_path / "fast.nc"
    proof.write_snapshot_netcdf(plain, snapshot, static, _hash_file=False)
    with history_deflate.frame(proof.write_snapshot_netcdf, (fast, snapshot, static)) as stats:
        proof.write_snapshot_netcdf(fast, snapshot, static, _hash_file=False)
    assert _sha(plain) == _sha(fast)
    assert {"wind_farm_drag", "wind_farm_power"} <= set(stats["encode_stats"]["variables"])
    assert stats["misses"] == 0 and stats["unused"] == 0
    values = _values(fast)
    assert values["wind_farm_drag"][0].tobytes() == snapshot["wind_fields"]["wind_farm_drag"][0].tobytes()


def test_a_variable_written_after_the_input_closed_takes_hdf5s_own_path(tmp_path, library, monkeypatch):
    cells, levels = 40_961, 55
    snapshot, static = _forecast_frame(monkeypatch, cells, levels)
    arrays = {"late": _field(levels, cells, 5)}
    plain, fast = tmp_path / "plain.nc", tmp_path / "fast.nc"
    caches = {"late": 64 << 20}
    _cached_writer(plain, arrays, caches)
    with history_deflate.encoder() as stats:
        history_encode.active().close_input()
        _cached_writer(fast, arrays, caches)
    assert _sha(plain) == _sha(fast)
    assert "late" in stats["encode_stats"]["fallbacks"]


@pytest.mark.parametrize("cells,levels,last_small", [(163_842, 55, True), (163_842, 55, False), (40_961, 55, True)])
def test_a_frame_with_its_clock_keeps_the_single_thread_bytes(tmp_path, library, monkeypatch, cells, levels,
                                                              last_small):
    """The one-card route always writes xtime (verify 1, 26 Nov 2026: such a 60 km frame was 1,536 B larger than
    HDF5's own, every chunk shifted, values equal)."""
    snapshot, static = _forecast_frame(monkeypatch, cells, levels)
    snapshot["valid_time"] = "2026-11-25_12:00:00"
    if last_small:
        # The last variable a frame writes is a 2-D field that compresses to a few hundred bytes (xice over open
        # ocean), so its chunk is placed from HDF5's small-data block at close.
        snapshot["arrays"]["xice"] = np.zeros(cells, dtype=np.float32)
    plain, fast = tmp_path / "plain.nc", tmp_path / "fast.nc"
    proof.write_snapshot_netcdf(plain, snapshot, static, _hash_file=False)
    with history_deflate.frame(proof.write_snapshot_netcdf, (fast, snapshot, static)) as stats:
        proof.write_snapshot_netcdf(fast, snapshot, static, _hash_file=False)
    assert plain.stat().st_size == fast.stat().st_size
    assert _sha(plain) == _sha(fast)
    assert stats["misses"] == 0 and stats["unused"] == 0
