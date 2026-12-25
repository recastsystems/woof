"""The replayed physics call of a nested run: each domain keeps its own graph, and the card's memory does not grow."""
from __future__ import annotations

import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def test_two_domains_replay_their_own_graphs_on_one_stream():
    """THE BREAKAGE THIS PREVENTS: one graph a card.  Two domains then threw each other's away at every step, and each
    new one opened a stream: a 3-1 km nest filled a 16 GB card in three forecast hours."""
    import cupy as cp
    from woof.core import physics_graph

    kernel = cp.RawKernel("""extern "C" __global__ void add_one(float* a, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += 1.0f; }""", "add_one")
    graph, streams = physics_graph.StepGraph("the nest test"), set()
    fields = [cp.zeros(n, dtype=cp.float32) for n in (4096, 9000)]

    def body(a):
        def run():
            streams.add(int(cp.cuda.get_current_stream().ptr))
            work = cp.empty(a.shape, dtype=a.dtype)
            kernel(((a.size + 127) // 128,), (128,), (a, cp.int32(a.size)))
            del work
        return run

    how = []
    for step in range(40):
        for name, a in enumerate(fields):
            for _ in range(1 if name == 0 else 3):
                how.append(graph.run((name, a.data.ptr), body(a)))
    assert how.count("warm") == how.count("captured") == 2 and how.count("replayed") == len(how) - 4
    assert len(streams) == 1
    assert float(fields[0].min()) == float(fields[0].max()) == 40
    assert float(fields[1].min()) == float(fields[1].max()) == 120


def test_a_card_keeps_a_bounded_number_of_graphs(monkeypatch):
    """A moving nest gives its domain new addresses, so its old graphs are never replayed again."""
    import cupy as cp
    from woof.core import physics_graph
    monkeypatch.setattr(physics_graph, "KEPT", 3)
    graph = physics_graph.StepGraph("the bound test")
    for key in range(10):
        graph.run(key, lambda: None)
    assert [e.key[0] for e in graph._entries[int(cp.cuda.Device().id)].values()] == [7, 8, 9]
    assert graph.entry(int(cp.cuda.Device().id)).key[0] == 9


def test_a_key_that_keeps_changing_stops_making_graphs(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a call keyed by the time step was captured again at every change of the adaptive
    clock, and each capture left card memory behind."""
    from woof.core import physics_graph
    monkeypatch.setattr(physics_graph, "CAPTURES", 4)
    graph, ran = physics_graph.StepGraph("the changing step"), []
    held = [graph.run("held", lambda: ran.append("held")) for _ in range(3)]
    how = [graph.run(("dt", step), lambda: ran.append(step)) for step in range(8) for _ in range(2)]
    assert held == ["warm", "captured", "replayed"]
    assert how == ["warm", "captured"] * 3 + ["eager"] * 10
    assert graph.run("held", lambda: ran.append("held")) == "replayed"
    assert ran.count("held") == 2 and all(ran.count(step) == 2 for step in range(8))
