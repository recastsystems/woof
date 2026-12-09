"""The regional contract deck sizes its processes by the card's free memory (0.7.4 fix: eight decks on one card ran a
CONUS 3 km cull out of a 96 GB card's memory). No card: the pool is replaced by an in-process fake."""
from types import SimpleNamespace as NS

import pytest

from woof.hex.drivers import run_cuda_regional_contract as deck

GIB = 2**30
NAMES = ["lbc-pool", "speczone-tendencies", "relaxzone-tendencies", "speczone-overwrites",
         "reset-speczone-values", "scalar-boundary", "acoustic-regional", "transport-regional"]


def _fake(monkeypatch, held, free, oom_beside=()):
    calls = []

    def pool(bundle, ledger, method, workers, names):
        calls.append((workers, list(names)))
        out = []
        for name in names:
            if workers > 1 and name in oom_beside:
                out.append((None, "cap", {"deck": name, "free_at_start": free, "total": free,
                                          "out_of_memory": "OutOfMemoryError: Out of memory allocating"}))
            else:
                out.append(({"deck": name, "verdict": True}, "cap", {"deck": name, "free_at_start": free,
                                                                       "total": free, "held": held}))
        return out

    monkeypatch.setattr(deck, "_pool", pool)
    monkeypatch.setattr(deck, "prepare_references", lambda bundle, selected: None)
    return calls


def _selected():
    return [NS(name=name) for name in NAMES]


def test_default_is_sized_by_the_card():
    import inspect
    assert "default=0" in inspect.getsource(deck.main)


def test_first_deck_alone_then_as_many_as_fit(monkeypatch):
    calls = _fake(monkeypatch, held=20 * GIB, free=96 * GIB)
    records, cap, workers = deck.run_selected(None, _selected(), 0, None)
    assert workers == 3  # 96 // (20 + 5)
    assert calls[0] == (1, NAMES[:1]) and calls[1] == (3, NAMES[1:])
    assert [r["deck"] for r in records] == NAMES


def test_a_deck_that_needs_most_of_the_card_runs_alone(monkeypatch):
    calls = _fake(monkeypatch, held=70 * GIB, free=96 * GIB)
    _, _, workers = deck.run_selected(None, _selected(), 0, None)
    assert workers == 1 and all(w == 1 for w, _ in calls)


def test_out_of_memory_beside_others_runs_again_alone(monkeypatch):
    calls = _fake(monkeypatch, held=10 * GIB, free=96 * GIB, oom_beside={"acoustic-regional"})
    records, _, workers = deck.run_selected(None, _selected(), 0, None)
    assert workers == 7
    assert calls[-1] == (1, ["acoustic-regional"])
    assert [r["deck"] for r in records] == NAMES


def test_out_of_memory_alone_is_an_error_by_name(monkeypatch):
    def pool(bundle, ledger, method, workers, names):
        return [(None, "cap", {"deck": n, "out_of_memory": "OutOfMemoryError: x"}) for n in names]
    monkeypatch.setattr(deck, "_pool", pool)
    monkeypatch.setattr(deck, "prepare_references", lambda bundle, selected: None)
    with pytest.raises(RuntimeError, match="lbc-pool ran out of card memory"):
        deck.run_selected(None, _selected(), 0, None)


def test_an_explicit_count_is_used_as_given(monkeypatch):
    calls = _fake(monkeypatch, held=20 * GIB, free=96 * GIB)
    _, _, workers = deck.run_selected(None, _selected(), 8, None)
    assert workers == 8 and calls == [(8, NAMES)]


def test_out_of_memory_is_recognised():
    class OutOfMemoryError(Exception):
        pass
    assert deck._is_out_of_memory(OutOfMemoryError("Out of memory allocating 1,715,009,024 bytes"))
    assert deck._is_out_of_memory(RuntimeError("cudaErrorMemoryAllocation: out of memory"))
    assert deck._is_out_of_memory(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"))
    assert not deck._is_out_of_memory(ValueError("bad deck"))
