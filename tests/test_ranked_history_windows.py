"""The writer still owns the pinned frame when the next window starts."""
from types import SimpleNamespace

import numpy as np

from woof.core.streamed_state import CanonicalStoreState
from woof.core.uh_diag import reset_up_heli_max


def test_ranked_reset_preserves_borrowed_history_until_written():
    slots = ["up_heli_max" + suffix for suffix in ("01", "02", "03")]
    frame = {"scratch/" + slot: np.full((3, 4), i + 1, dtype="f")
             for i, slot in enumerate(slots)}
    slabs = {key: value.copy() for key, value in frame.items()}
    state = CanonicalStoreState(SimpleNamespace(), SimpleNamespace(nx=4, ny=3, nz=5),
                                store=frame, geography={}, scalars={}, inventory={},
                                geography_inventory={})

    def zero_scratch(slot):
        if "scratch/" + slot in slabs:
            slabs["scratch/" + slot].fill(0)
        return True

    state._streamed_domain = SimpleNamespace(
        zero_scratch=zero_scratch, scalars={"_native_nwp_prepared": True})
    reset_up_heli_max(state)
    for i, slot in enumerate(slots):
        np.testing.assert_array_equal(slabs["scratch/" + slot], 0)
        np.testing.assert_array_equal(frame["scratch/" + slot], i + 1)


def test_ranked_reset_still_clears_an_independent_resident_copy():
    from woof.core.uh_diag import _zero_domain_slot

    buf = np.ones((3, 4), dtype="f")
    state = SimpleNamespace(existing_scratch=lambda slot: buf,
                            _streamed_domain=SimpleNamespace(zero_scratch=lambda slot: True))
    _zero_domain_slot(state, "up_heli_max01")
    np.testing.assert_array_equal(buf, 0)


def _ranked_pair(monkeypatch, frame, *, native=False):
    """Use the production fill loop and both slab inventories on CPU arrays."""
    from contextlib import nullcontext
    import sys

    from woof.core.streaming import StreamedDomain
    from tilestream.ranks import RankedRun

    run = object.__new__(RankedRun)
    run._home = frame
    run._fresh = set(frame)
    run._closed = run._exposed = False
    run.devices = [0, 1]
    run.output_report = {"scratch_zeroes": 0}
    run.tiles = [{k: a[..., cols].copy() for k, a in frame.items()}
                 for cols in (slice(None, 3), slice(3, None))]
    run.inventory_fn = lambda tile, keys: {k: tile[k] for k in keys}
    run.compute_streams = [nullcontext(), nullcontext()]
    # Only device and stream context entry are simulated.
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(Device=nullcontext)))
    state = CanonicalStoreState(SimpleNamespace(), SimpleNamespace(nx=7, ny=3, nz=5),
                                store=frame, geography={}, scalars={}, inventory={},
                                geography_inventory={})
    state._streamed_domain = StreamedDomain(
        run, None, state=state, scalars={"_native_nwp_prepared": native})
    return state, run


def test_two_slabs_keep_pending_maxima_until_download(monkeypatch):
    from woof.core import hail, uh_layers

    slots = ("up_heli_max", *uh_layers.PERSISTENT, *hail.WINDOW)
    frame = {"scratch/" + slot: np.arange(1, 22, dtype="f").reshape(3, 7) + i * 32
             for i, slot in enumerate(slots)}
    expected = {k: v.copy() for k, v in frame.items()}
    state, run = _ranked_pair(monkeypatch, frame)
    reset_up_heli_max(state)
    for key in expected:
        for tile in run.tiles:
            np.testing.assert_array_equal(tile[key], 0, err_msg=key)
        assert key not in run._fresh
    for key, prior in expected.items():
        np.testing.assert_array_equal(frame[key], prior, err_msg=key)


def test_two_slabs_respect_native_window_ownership(monkeypatch):
    from woof.core import uh_layers

    owned = {"scratch/" + slot for slot in ("up_heli_max", "hail_maxk1", "hail_max2d")}
    layers = {"scratch/" + slot for slot in uh_layers.PERSISTENT}
    frame = {key: np.full((3, 7), 7, dtype="f") for key in owned | layers}
    state, run = _ranked_pair(monkeypatch, frame, native=True)
    reset_up_heli_max(state)
    assert run._fresh == owned
    for key in owned | layers:
        for tile in run.tiles:
            np.testing.assert_array_equal(tile[key], 7 if key in owned else 0, err_msg=key)
        np.testing.assert_array_equal(frame[key], 7, err_msg=key)


def test_ranked_flux_reset_only_arms_slab_clocks(monkeypatch):
    key = "scratch/avgflx_clock"
    clock = np.zeros((2, 3, 7), dtype=np.int32)
    clock[0] = 5
    prior = clock.copy()
    state, run = _ranked_pair(monkeypatch, {key: clock})
    reset_up_heli_max(state)
    for tile in run.tiles:
        np.testing.assert_array_equal(tile[key][0], 5)
        np.testing.assert_array_equal(tile[key][1], 1)
    assert key not in run._fresh
    np.testing.assert_array_equal(clock, prior)


def test_independent_flux_clock_is_armed_for_reattachment():
    from woof.core.avgflx import history_written

    clock = np.zeros((2, 3, 7), dtype=np.int32)
    clock[0] = 5
    state = SimpleNamespace(existing_scratch=lambda slot: clock,
                            _streamed_domain=SimpleNamespace(arm_avgflx_reset=lambda: True))
    history_written(state)
    np.testing.assert_array_equal(clock[0], 5)
    np.testing.assert_array_equal(clock[1], 1)
