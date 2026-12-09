"""The adjoint's mesh transpose cache finds a restored copy of the same connectivity (0.7.4 fix: with host offload of
the adjoint's inputs every reverse restored the arrays at a new pointer and the cache grew by a table set each round,
+25 MiB of card memory per adjoint at 240 km)."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:
    pytest.skip("no CUDA device", allow_module_level=True)

from woof.hex.ad.compiled.kernels.mpas_v841_fast_gather import MeshTransposeCache


def _mesh(ncells=64, width=6, nedges=200, seed=7):
    rng = np.random.default_rng(seed)
    eoc = rng.integers(0, nedges, size=(ncells, width), dtype=np.int32)
    counts = rng.integers(5, width + 1, size=ncells, dtype=np.int32)
    return eoc, counts, nedges


def test_restored_copies_hit_the_first_tables():
    eoc, counts, nedges = _mesh()
    cache = MeshTransposeCache()
    first = cache.get_transpose_csr(cp.asarray(eoc), nedges, eoc.shape[0], eoc.shape[1], counts=cp.asarray(counts))
    held = len(cache.all_cached_arrays())
    keep = []
    for _ in range(5):
        # a restore: the same bytes at a new pointer (the old copy kept alive so the pointer cannot be reused)
        copy, ccount = cp.asarray(eoc), cp.asarray(counts)
        keep.append((copy, ccount))
        again = cache.get_transpose_csr(copy, nedges, eoc.shape[0], eoc.shape[1], counts=ccount)
        assert all(a is b for a, b in zip(again, first))
    assert len(cache.all_cached_arrays()) == held
    assert len(cache._transpose_csr) == 1


def test_other_bytes_get_their_own_tables():
    eoc, counts, nedges = _mesh()
    other = eoc.copy()
    other[0, 0] = (other[0, 0] + 1) % nedges
    cache = MeshTransposeCache()
    a = cache.get_transpose_csr(cp.asarray(eoc), nedges, eoc.shape[0], eoc.shape[1], counts=cp.asarray(counts))
    b = cache.get_transpose_csr(cp.asarray(other), nedges, eoc.shape[0], eoc.shape[1], counts=cp.asarray(counts))
    assert len(cache._transpose_csr) == 2
    assert not all(bool(cp.array_equal(x, y)) for x, y in zip(a, b))


def test_edge_slots_find_restored_copies():
    ncells, nedges, width = 64, 200, 6
    rng = np.random.default_rng(3)
    coe = rng.integers(0, ncells, size=(nedges, 2), dtype=np.int32)
    eoc = rng.integers(0, nedges, size=(ncells, width), dtype=np.int32)
    neoc = np.full(ncells, width, dtype=np.int32)
    cache = MeshTransposeCache()
    first = cache.get_edge_cell_slots(cp.asarray(coe), cp.asarray(eoc), cp.asarray(neoc), ncells, nedges, width)
    keep = []
    for _ in range(3):
        args = (cp.asarray(coe), cp.asarray(eoc), cp.asarray(neoc))
        keep.append(args)
        again = cache.get_edge_cell_slots(*args, ncells, nedges, width)
        assert all(x is y for x, y in zip(again, first))
    assert len(cache._edge_slots) == 1
