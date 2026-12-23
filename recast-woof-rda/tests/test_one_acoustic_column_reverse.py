"""The acoustic column has one reverse in every run, whatever card memory is free.

THE BREAKAGE THIS PREVENTS: the fused reverse, whose gradient is not word for word that of the column's four kernels,
ran where a step's tape fitted the free card memory and the four kernels' arithmetic where it did not. The same analysis
beside another program on the card gave other numbers from the second iteration on (22 Dec 2026)."""
from __future__ import annotations

import inspect

import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fourdvar import tuned_dycore_ad as D


def _suite_flag(monkeypatch, **kw):
    """The flag the kernel suite settles on, without a card: the constructor stops at its first card call."""
    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    monkeypatch.setattr(D.cp, "RawModule", stop)
    cls = next(c for _, c in inspect.getmembers(D, inspect.isclass)
               if c.__module__ == D.__name__ and "zero_atomic_gather" in inspect.signature(c.__init__).parameters
               and "self.mod = cp.RawModule" in inspect.getsource(c.__init__))
    obj = object.__new__(cls)
    with pytest.raises(Stop):
        cls.__init__(obj, **kw)
    return obj.fused_acoustic_col


def test_the_fused_reverse_is_not_chosen_by_default(monkeypatch):
    monkeypatch.delenv("WOOF_FUSED_ACOUSTIC_COL", raising=False)
    assert _suite_flag(monkeypatch) is False


def test_the_fused_reverse_runs_where_it_is_asked_for(monkeypatch):
    monkeypatch.setenv("WOOF_FUSED_ACOUSTIC_COL", "1")
    assert _suite_flag(monkeypatch) is True
