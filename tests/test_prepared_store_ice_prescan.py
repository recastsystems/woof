"""The ocean-ice pre-scan builds a prepared store once, and never a different one.

The breakages these prevent: a domain whose ocean ice lies in some row slabs
only was built twice (the first slab-by-slab pass stopped at the first slab that
disagreed and started again with the ice model on for the domain); and a pre-scan
that guessed wrong would switch the ice model on where the plain build leaves it
off, adding its state to every slab.  The build itself is replaced by a fake that
behaves as the slabs do; the pre-scan reads a fake cache.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import prepared_store
from woof.ocean.seaice import DOMAIN_OCEAN_ICE, OCEAN_ICE_SEEN


def _fake_build(slabs_with_ice, calls):
    """One build: slabs that hold ocean ice say so, and disagreeing slabs refuse unflagged."""
    def build(path, **kwargs):
        flagged = DOMAIN_OCEAN_ICE.get()
        calls.append(flagged)
        seen = OCEAN_ICE_SEEN.get()
        if any(slabs_with_ice) and seen is not None:
            seen.append(True)
        if not flagged and len(set(slabs_with_ice)) > 1:
            raise prepared_store._SlabIceDisagreement("slab 1 disagrees")
        return ("store", flagged)
    return build


@pytest.mark.parametrize("slabs,likely,expected_calls,expected", [
    ((False, True, True), True, [True], ("store", True)),        # mixed: one flagged build
    ((False, True, True), False, [False, True], ("store", True)),  # plain path: built twice
    ((True, True), True, [True], ("store", True)),                # all slabs: the same store
    ((False, False), True, [True, False], ("store", False)),       # wrong guess: the plain store
    ((False, False), False, [False], ("store", False)),
])
def test_prescan_builds_the_plain_paths_store(monkeypatch, slabs, likely, expected_calls, expected):
    calls = []
    monkeypatch.setattr(prepared_store, "_store_from_prepared_cache_once", _fake_build(slabs, calls))
    monkeypatch.setattr(prepared_store, "_domain_ocean_ice_likely", lambda path, kwargs: likely)
    assert prepared_store.store_from_prepared_cache("cache", cfg=None) == expected
    assert calls == expected_calls
    assert DOMAIN_OCEAN_ICE.get() is False and OCEAN_ICE_SEEN.get() is None


class _Reader:
    def __init__(self, xice):
        self.xice = xice

    def read_array(self, key):
        assert key == "met/XICE"
        if self.xice is None:
            raise KeyError(key)
        return self.xice


def _likely(xice, lu, *, prognostic=True, surface=4):
    cfg = SimpleNamespace(seaice_prognostic=prognostic, sf_surface_physics=surface)
    return prepared_store._domain_ocean_ice_likely("cache", dict(
        reader=_Reader(xice), cfg=cfg, static={"LU_INDEX": lu},
        landuse_attrs={"ISLAKE": 21, "ISWATER": 17, "MMINLU": "MODIFIED_IGBP_MODIS_NOAH"}))


def test_initialize_reports_ocean_ice_to_the_prescan_and_not_lake_ice(monkeypatch):
    """seaice.initialize appends to OCEAN_ICE_SEEN when its own columns hold ocean ice, and not
    for lake ice.  The breakage this prevents: without the append the build cannot tell that a
    slab confirmed the pre-scan, refuses the flagged store and builds every slab again."""
    import sys
    from woof.core import noah_fractional_seaice
    from woof.ocean import seaice
    monkeypatch.setitem(sys.modules, "cupy", np)           # host arrays stand in for the card
    monkeypatch.setattr(seaice, "validate", lambda cfg: None)
    monkeypatch.setattr(noah_fractional_seaice, "prescribed", lambda cfg: False)
    monkeypatch.setattr(seaice, "_launch", lambda *args, **kwargs: None)
    cfg = SimpleNamespace(seaice_prognostic=True, sf_surface_physics=4,
                          seaice_initial_thickness=1.5)

    def fields(xice, lakemask):
        n = len(xice)
        return {"xice": np.array(xice, np.float32), "lakemask": np.array(lakemask, np.float32),
                "tsk": np.full(n, 265.0, np.float32), "xland": np.full(n, 2.0, np.float32),
                "snow": np.zeros(n, np.float32), "sst": np.full(n, 271.0, np.float32)}

    for xice, lakemask, expected in (([0.0, 0.6], [0.0, 0.0], [True]),    # ocean ice
                                     ([0.0, 0.6], [0.0, 1.0], []),        # lake ice only
                                     ([0.0, 0.0], [0.0, 0.0], [])):       # no ice
        seen = []
        token = OCEAN_ICE_SEEN.set(seen)
        try:
            seaice.initialize(fields(xice, lakemask), cfg)
        finally:
            OCEAN_ICE_SEEN.reset(token)
        assert seen == expected, (xice, lakemask)


def test_prescan_counts_ocean_ice_and_not_lake_ice():
    lu = np.array([[21, 21], [17, 10]])
    assert _likely(np.array([[0.9, 0.5], [0.0, 0.0]], np.float32), lu) is False   # lake ice only
    assert _likely(np.array([[0.0, 0.0], [0.4, 0.0]], np.float32), lu) is True    # ocean ice
    assert _likely(np.zeros((2, 2), np.float32), lu) is False
    assert _likely(np.ones((2, 2), np.float32), lu, prognostic=False) is False
    assert _likely(np.ones((2, 2), np.float32), lu, surface=0) is False
    assert _likely(None, lu) is False                                              # unreadable
