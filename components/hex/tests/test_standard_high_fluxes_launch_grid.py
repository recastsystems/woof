# SPDX-License-Identifier: Apache-2.0
"""Regression guard: _EDGE_PER_THREAD divides count by ntracers inside _launch, so callers must pass ntracers * nedges * chunks."""
import inspect

from woof.hex import cuda_transport_v841 as tr


def test_edge_per_thread_launch_covers_all_edges_for_multi_tracer(monkeypatch):
    seen = []

    def fake_kernel(name, kernel_cache, dimensions):
        def runner(grid, block, arguments):
            seen.append((name, grid[0] * block[0], arguments))
        return runner

    monkeypatch.setattr(tr, "_kernel", fake_kernel)
    nedges, nlev, lpt = 122880, 55, 14
    chunks = (nlev + lpt - 1) // lpt
    for ntracers in (1, 2, 6, 14):
        seen.clear()
        args = (ntracers, nlev, 40962, nedges, 10)
        tr._launch("transport_edge_values_hoist_v841", ntracers * nedges * chunks, args, None)
        assert len(seen) == 1
        _, total_threads, _ = seen[0]
        assert total_threads >= nedges * chunks, (ntracers, total_threads, nedges * chunks)
        assert total_threads < nedges * chunks + 128


def test_standard_high_fluxes_passes_ntracers_times_nedges():
    src = inspect.getsource(tr._standard_high_fluxes)
    assert "ntracers * nedges * cuda_edge_hoist.chunks(nlev, lpt)" in src
    assert "ntracers * nedges * cuda_edge_hoist.chunks(nlev, value)" in src
