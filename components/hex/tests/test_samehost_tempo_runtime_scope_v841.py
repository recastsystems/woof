"""Rank threads cannot share the engine's TEMPO runtime (device table blob, module and column work area).

The breakage this prevents (tempo_edmf, 60 km, 2 cards, ``--samehost-ranks threads``, 26 Nov 2026): the engine
keeps one TEMPO runtime per process, table set and level count, with no card in the key, so the second card's rank
launched TEMPO with the first card's blob and work pointers and stopped at step 2 with cudaErrorIllegalAddress; two
thread ranks on one card shared one work area and hung. The test drives the engine's own ``woof.core.tempo._runtime``
(its code is not changed), with the runtime constructor and the table root replaced by stand-ins, so it runs with no
card and no CuPy.
"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from woof.hex.drivers.samehost_physics_scope_v841 import _GROUPS, scoped_physics_resources

tempo = pytest.importorskip("woof.core.tempo")
tempo_runtime = pytest.importorskip("woof.core.tempo_runtime")
tempo_assets = pytest.importorskip("woof.tempo_assets")

_OWNER = ContextVar("test_tempo_runtime_owner", default="ambient")


class _Runtime:
    """Stands in for TempoRuntime: records which rank and card built it (the real one uploads to the current card)."""

    def __init__(self, blob_path=None, *, table_dir=None, nz_max, max_work_bytes, version, precision="auto"):
        # precision: the engine 3.0.8 candidate passes RunConfig tempo_precision on (its opt-in mixed TEMPO, 592480101e)
        self.owner = _OWNER.get()
        self.precision = precision
        self.nz_max = nz_max
        self.version = version


@pytest.fixture
def engine_tempo(monkeypatch):
    monkeypatch.delenv("WOOF_TEMPO_BLOB", raising=False)
    monkeypatch.setattr(tempo_runtime, "TempoRuntime", _Runtime)
    monkeypatch.setattr(tempo_assets, "ensure_tempo_tables", lambda *a, **k: Path("/tempo-tables"))
    monkeypatch.setattr(tempo, "_RUNTIME", {})
    return tempo


def _scope_modules(engine_tempo):
    import importlib
    modules = {}
    for group, (module_name, _functions, _slots) in _GROUPS.items():
        modules[group] = engine_tempo if group == "tempo" else importlib.import_module(module_name)
    return modules


def test_the_engine_tempo_runtime_is_in_the_rank_scope():
    module_name, functions, slots = _GROUPS["tempo"]
    assert module_name == "woof.core.tempo" and functions == ("_runtime",) and set(slots) == {"_RUNTIME"}


@pytest.mark.parametrize("devices", [(0, 1), (0, 0)])
def test_each_rank_builds_its_own_tempo_runtime_on_its_own_card(engine_tempo, devices):
    cfg = SimpleNamespace(tempo_version="v3.2.5")
    barrier = threading.Barrier(2)
    try:
        modules = _scope_modules(engine_tempo)
    except Exception as error:  # an engine without one of the other audited modules cannot install the scope
        pytest.skip(f"the installed engine lacks an audited physics module: {error}")
    with scoped_physics_resources(modules=modules) as scope:
        def rank_call(rank):
            marker = (rank, devices[rank])
            token = _OWNER.set(marker)
            try:
                with scope.rank(*marker):
                    first = engine_tempo._runtime(cfg, 55)
                    barrier.wait(timeout=10)
                    again = engine_tempo._runtime(cfg, 55)
                    return marker, first, again
            finally:
                _OWNER.reset(token)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(rank_call, (0, 1)))
        for marker, first, again in results:
            assert first is again, "a rank must keep its runtime across calls"
            assert first.owner == marker, f"rank {marker} received a runtime built for {first.owner}"
        assert results[0][1] is not results[1][1], "two ranks shared one TEMPO runtime"
    # The process cache outside the scope is untouched, and unscoped calls keep the engine's behaviour.
    assert engine_tempo._RUNTIME == {}
    ambient = engine_tempo._runtime(cfg, 55)
    assert ambient.owner == "ambient" and engine_tempo._runtime(cfg, 55) is ambient
