"""Two places the first tests of the step limiter and of the shared card's room do not reach: the spike guard's own
percentiles and blocks every rank holds alike, and the engine's reading of the card (_outside_of), not only its sum."""
import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest

FOURDVAR = Path(__file__).resolve().parents[1] / "woof_rda" / "engines" / "fourdvar"
GIB = 1 << 30


def _limits(monkeypatch):
    pytest.importorskip("cupy")
    from tests.test_fourdvar import _make_numpy_cupy_shim
    fake, wrap = _make_numpy_cupy_shim()
    if not hasattr(fake, "argsort"):
        fake.argsort = lambda a: wrap(np.argsort(a))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    mod = types.ModuleType("limits_under_test")
    exec(compile((FOURDVAR / "step_limits.py").read_text(encoding="utf-8"), "step_limits.py", "exec"), mod.__dict__)
    return mod, wrap


def test_spike_guard_reads_every_entry(monkeypatch):
    """The reference the guard writes down is the 99.99th percentile of all non-zero entries, not of every 16th."""
    m, wrap = _limits(monkeypatch)
    g = np.random.default_rng(5).standard_normal(2_000_000).astype(np.float32)
    g[7:7 + 160:16] = 1.0e6                               # ten bad points, none of them a 16th entry
    lay = m.StepLayout([(0, g.size)], (1.0,))
    m.clip_gradient(wrap(g), lay)
    want = np.percentile(np.abs(g).astype(np.float64), 99.99)
    assert lay.spikes and lay.spikes[0]["reference"] == pytest.approx(want, rel=2e-4)


def test_a_block_every_rank_holds_is_counted_once(monkeypatch):
    m, wrap = _limits(monkeypatch)
    a = np.abs(np.random.default_rng(6).standard_normal(20_001)).astype(np.float32)

    class Rank1:                                          # the second of two ranks: it must send nothing
        rank = 1
        def allgather_1d_f32(self, sent):
            assert np.size(sent) == 0
            return a
    lay = m.StepLayout([(0, a.size)], (1.0,), comm=Rank1(), block_is_replicated=[True])
    assert lay.percentile(wrap(a), a.size, 99.9, 0) == pytest.approx(np.percentile(a.astype(np.float64), 99.9), rel=1e-12)


def _engine(monkeypatch, mine):
    """The engine's own _outside_of, on a card described by numbers."""
    tree = ast.parse((FOURDVAR / "hbm_adjoint_engine.py").read_text(encoding="utf-8"))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in ("outside_beside_others", "_outside_of")]
    pool = types.SimpleNamespace(total_bytes=lambda: 4 * GIB)
    clock = types.SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    ns = {"cp": types.SimpleNamespace(get_default_memory_pool=lambda: pool), "time": clock,
          "card_bytes_of_this_process": lambda: mine[0]}
    exec(compile(ast.fix_missing_locations(ast.Module(fns, [])), "engine", "exec"), ns)
    e = types.SimpleNamespace(card_ranks=1, max_vram_bytes=14 * GIB)
    return e, (lambda free: ns["_outside_of"](e, free, 32 * GIB)), clock


def test_the_engine_asks_which_part_is_its_own(monkeypatch):
    mine = [5 * GIB]                                      # 4 in the pool, 1 outside it
    e, outside, clock = _engine(monkeypatch, mine)
    assert outside(12 * GIB) == 1 * GIB                   # 15 GiB are another program's, 17 left for a budget of 14
    clock.now += 6.0
    assert outside(6 * GIB) == (1 + 3) * GIB              # it grew by 6: 11 left, 3 less than the budget
    mine[0] = None
    clock.now += 6.0
    assert outside(6 * GIB) == (1 + 3) * GIB              # one question without an answer: the last one stands
    mine[0] = 6 * GIB
    assert outside(6 * GIB) == (2 + 2) * GIB              # and it is asked again at once


def test_a_driver_that_never_says_counts_everything(monkeypatch):
    e, outside, _ = _engine(monkeypatch, [None])
    assert outside(12 * GIB) == 16 * GIB


def test_ranks_on_one_card_count_everything(monkeypatch):
    e, outside, _ = _engine(monkeypatch, [5 * GIB])
    e.card_ranks = 2
    assert outside(12 * GIB) == 16 * GIB
