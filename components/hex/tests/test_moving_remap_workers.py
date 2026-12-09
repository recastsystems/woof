"""The moving-region remap's overlap build on a many-core host: at most 64 workers, and the same operator bytes
whatever the worker count.

THE BREAKAGE THIS PREVENTS (published 0.7.5, a 512-core host): ``ConservativeMap.build`` started one process per core,
512 at once; the spawn storm failed with BlockingIOError / "Too many open files" on a 175,170-cell 3 km moving-region
shift. CPU.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex import moving_remap as M


def _many_cores(monkeypatch, n=512):
    monkeypatch.setattr(M.os, "sched_getaffinity", lambda pid: set(range(n)))
    monkeypatch.delenv("WOOF_HEX_OVERLAP_THREADS", raising=False)


def test_a_512_core_host_starts_at_most_64_workers(monkeypatch):
    _many_cores(monkeypatch)
    assert M.overlap_workers(175_170) == 64
    assert M.overlap_workers(655_362) == 64
    assert M.overlap_workers(20_000) == 20_000 // 512
    assert M.overlap_workers(300) == 1
    monkeypatch.setenv("WOOF_HEX_OVERLAP_THREADS", "128")
    assert M.overlap_workers(175_170) == 128          # an explicit count is the user's


def test_a_small_host_keeps_its_cores(monkeypatch):
    _many_cores(monkeypatch, 24)
    assert M.overlap_workers(175_170) == 24


def _voronoi_cells(n, seed, rotation=0.0):
    from scipy.spatial import SphericalVoronoi
    rng = np.random.default_rng(seed)
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i + rotation
    pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pts += rng.normal(0.0, 1e-4, pts.shape)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    sv = SphericalVoronoi(pts, radius=1.0)
    sv.sort_vertices_of_regions()
    counts = np.array([len(r) for r in sv.regions])
    vertices = np.zeros((n, counts.max(), 3))
    for c, region in enumerate(sv.regions):
        poly = sv.vertices[region]
        if np.dot(np.cross(poly[0], poly[1]), poly.sum(axis=0)) < 0:
            poly = poly[::-1]
        vertices[c, :len(region)] = poly
        vertices[c, len(region):] = poly[-1]
    area = np.array([M.spherical_area(vertices[c, :counts[c]]) for c in range(n)])
    area *= 4 * np.pi / area.sum()
    return M.SphericalCells(pts, vertices, counts, area, 1.0)


@pytest.mark.parametrize("backend,threads", [("thread", "4"), ("process", "3")])
def test_the_operator_is_the_same_bytes_whatever_the_worker_count(monkeypatch, backend, threads):
    source, target = _voronoi_cells(2500, 1), _voronoi_cells(4200, 2, rotation=0.37)
    monkeypatch.setenv("WOOF_HEX_OVERLAP_EXECUTOR", "serial")
    serial = M.ConservativeMap.build(source, target).overlap
    monkeypatch.setenv("WOOF_HEX_OVERLAP_EXECUTOR", backend)
    monkeypatch.setenv("WOOF_HEX_OVERLAP_THREADS", threads)
    parallel = M.ConservativeMap.build(source, target).overlap
    for name in ("data", "indices", "indptr"):
        a, b = getattr(serial, name), getattr(parallel, name)
        assert a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8)), name


def test_conservative_map_build_caps_executor_workers_at_64_on_512_core_host(monkeypatch):
    """REVIEW 3: reverting ConservativeMap.build to len(os.sched_getaffinity(0)) must fail this test."""
    import concurrent.futures

    _many_cores(monkeypatch, 512)
    monkeypatch.setenv("WOOF_HEX_OVERLAP_EXECUTOR", "thread")
    monkeypatch.setattr(M, "OVERLAP_SERIAL_BELOW", 10)
    monkeypatch.setattr(M, "OVERLAP_CELLS_PER_WORKER", 1)

    recorded = []
    real_tpe = concurrent.futures.ThreadPoolExecutor

    class _RecordingExecutor(real_tpe):
        def __init__(self, max_workers=None, *args, **kwargs):
            recorded.append(max_workers)
            super().__init__(max_workers=min(max_workers or 1, 4), *args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", _RecordingExecutor)
    source, target = _voronoi_cells(200, 11), _voronoi_cells(250, 12, rotation=0.25)
    M.ConservativeMap.build(source, target)
    # Overlap executor call (after validate calls) must request at most 64 workers, never 512
    assert 64 in recorded, f"expected capped max_workers=64 in {recorded}"
    assert all(w is not None and w <= 64 for w in recorded), f"uncapped workers in {recorded}"
