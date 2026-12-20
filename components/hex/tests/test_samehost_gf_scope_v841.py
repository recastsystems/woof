"""Resident members of one roster cannot share the engine's Grell-Freitas column workspace or column counter.

The breakage this prevents (REFS region ensemble, arwen_mpas_column, 30,120 cells, two resident members of one roster
on an RTX 5090, 7 Dec 2026): ``woof.core.gfl_873b414`` keeps one column counter (``_NEXT``, zeroed on the stream
before each launch), one column workspace (``_SCRATCH``) and one SAVE error flag per card, with no rank in the key;
two members' GF launches on their own streams shared them and the group stopped on "cumulus rthcuten contains a
non-finite value" while each member alone ran clean. The test drives the engine's own ``_next_column`` (its code is
not changed) with CuPy replaced by a stand-in, so it runs with no card.
"""
import sys
from types import SimpleNamespace

import pytest

from woof.hex.drivers.samehost_physics_scope_v841 import _GROUPS, _group_modules, scoped_physics_resources

gfl = pytest.importorskip("woof.core.gfl_873b414")


class _Counter:
    def __init__(self):
        self.fills = 0

    def fill(self, value):
        self.fills += 1


class _Device:
    def __init__(self, ordinal):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_gf_caches_are_in_the_rank_scope():
    module_name, functions, slots = _GROUPS["gf_lanes"]
    assert module_name == "woof.core.gfl_873b414"
    assert {"_column_scratch", "_next_column", "_saved_fct_error"} <= set(functions)
    assert set(slots) == {"_SCRATCH", "_NEXT"}


def test_two_resident_members_on_one_card_get_their_own_column_counter(monkeypatch):
    pytest.importorskip("cupy")  # the scope imports every engine physics group, and some import CuPy at load
    modules = _group_modules()          # the engine modules import the real CuPy; only the call below sees the stand-in
    assert "gf_lanes" in modules
    # gpuwm 3.0.14 keys the counter by (card, queue) (gfl_873b414._stream_key reads the current stream), so the
    # stand-in carries one stream; hex 0.7.7 device run on the installed pair, 12 Dec 2026, found the old stand-in
    # without it.
    stream = SimpleNamespace(ptr=0)
    fake = SimpleNamespace(zeros=lambda *a, **k: _Counter(), uint64="uint64",
                           cuda=SimpleNamespace(Device=_Device, get_current_stream=lambda: stream))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(gfl, "_NEXT", {})
    with scoped_physics_resources(modules=modules) as scope:
        with scope.rank(0, 0):
            first = gfl._next_column(0)
            again = gfl._next_column(0)
        with scope.rank(1, 0):
            second = gfl._next_column(0)
    assert first is again              # one member keeps its own counter for the run
    assert first is not second         # another member on the same card gets another
    assert gfl._NEXT == {}             # the process-wide cache is untouched inside the scope
    # Outside any rank scope the engine's own cache is used, as before.
    key = gfl._stream_key(0) if hasattr(gfl, "_stream_key") else 0
    assert gfl._next_column(0) is gfl._NEXT[key]
