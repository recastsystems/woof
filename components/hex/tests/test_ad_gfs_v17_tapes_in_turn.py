# SPDX-License-Identifier: Apache-2.0
"""The physics reverse's two largest tapes are never on a small card together, and TEMPO's tables are there once (CPU).

THE BREAKAGE THIS PREVENTS (19 December 2026, 120 km x1.40962, chunks of 2,048 columns, a card of 24,100 MiB): the
convection adjoint's tape and the radii's, read one after the other, were held together; the physics reverse ran out
with 22,346 MiB held and 1,250 asked, where the door had priced the whole window at 22,981 MiB."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("woof.ad.samf_twin")

from woof.hex.ad import gfs_v17_window as W
from woof.hex.ad import tempo_sweep


class _Tape:
    """Stands for woof.ad.samf_twin.SamfChainTwin."""


def _window(monkeypatch, events, *, large, shared=False):
    """A WindowPhysics of 6 columns in 2 chunks whose physics only says what is on the card when it is called.  The
    convection twin is the replayed step's own, as a window's is, or (``shared``) the one every step uses under the
    fast adjoint's switch."""
    import woof.ad.samf_twin as samf
    monkeypatch.setattr(samf, "SamfChainTwin", _Tape)
    monkeypatch.setattr(np, "asnumpy", np.asarray, raising=False)   # the one name of CuPy's that NumPy lacks here
    monkeypatch.setattr(W, "_cp", lambda: np)
    monkeypatch.setattr(W, "_large_card", lambda: large)
    monkeypatch.setattr(W, "release_card", lambda *a, **k: None)
    monkeypatch.setattr(W, "_device_free_bytes", lambda: 2**50)
    monkeypatch.setattr(W, "_pool_to_card", lambda p: p)
    monkeypatch.setattr(W, "_pool_to_host", lambda p, **k: p)
    other = object()
    slot = SimpleNamespace(_twin_cache={"other": other}, _ad=None, _tl=other)
    w = object.__new__(W.WindowPhysics)
    w.ncol, w.chunk_cols, w.seconds = 6, 3, {"ad": 0.0}
    w._shared_twins = {"samfdeepcnv": slot} if shared else {}
    w._radii_tw = SimpleNamespace(**{n: None for n in W.RADII_BUFFERS})

    def on_card():
        return (any(isinstance(t, _Tape) for t in slot._twin_cache.values()), w._radii_tw._slab_p is not None)

    def replay(k, c, sl, dt):
        if not w._radii_again:
            w._radii_tw._slab_p = "tape"
        events.append(("replay", *on_card()))
        return {"step_twins": {k: SimpleNamespace(twins={"samfdeepcnv": slot, "no_twin": None})}}

    def ad_step(self, k, atend, pool, dt):
        slot._twin_cache["ad"] = slot._ad = _Tape()
        events.append(("physics", *on_card()))
        return {"temperature": np.ones((2, 3))}, {}, {}

    def radii_ad(pool, aa, asc):
        w._radii_tw._slab_p = "tape"
        events.append(("radii", *on_card()))

    w._replay, w._radii_ad, w._zero_reset = replay, radii_ad, lambda pool: None
    monkeypatch.setattr(W.C.StepPhysicsOperator, "ad_step", ad_step)
    return w, slot, other


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("lanes", [1, 2])
def test_the_two_largest_tapes_take_turns_on_a_small_card(monkeypatch, lanes, shared):
    events = []
    w, slot, other = _window(monkeypatch, events, large=False, shared=shared)
    seed = {"t": np.ones((2, 6))}
    if lanes == 1:
        aatm, _, _ = w.ad_step(0, seed, {}, 1200.0)
        assert aatm["temperature"].shape == (2, 6) and (aatm["temperature"] == 1).all()
    else:
        w.ad_step_many(0, [seed] * lanes, [{} for _ in range(lanes)], 1200.0)
    assert len(events) == 2 * (1 + 2 * lanes)
    assert not any(convection and radii for _, convection, radii in events)
    assert all(convection for what, convection, _ in events if what == "physics")
    # and neither is left for the next chunk, or for the dynamics' reverse after the last one
    assert slot._twin_cache == {"other": other} and slot._ad is None and slot._tl is other
    assert all(getattr(w._radii_tw, n) is None for n in W.RADII_BUFFERS)
    assert w._radii_again is False


def test_a_large_card_keeps_both_warm(monkeypatch):
    events = []
    w, slot, _ = _window(monkeypatch, events, large=True)
    w.ad_step(0, {"t": np.ones((2, 6))}, {}, 1200.0)
    assert isinstance(slot._twin_cache["ad"], _Tape) and w._radii_tw._slab_p == "tape"
    assert ("radii", True, True) in events


def test_a_replay_that_fails_leaves_the_next_record_as_it_was(monkeypatch):
    w, _, _ = _window(monkeypatch, [], large=False)

    def broken(k, c, sl, dt):
        raise RuntimeError("the replay failed")
    w._replay = broken
    with pytest.raises(RuntimeError, match="the replay failed"):
        w.ad_step(0, {"t": np.ones((2, 6))}, {}, 1200.0)
    assert w._radii_again is False


def test_tempos_tables_are_loaded_once_for_phase_two_and_the_radii(monkeypatch):
    """934 MiB of the same words were on the card twice."""
    pytest.importorskip("cupy")      # the code under test imports it
    import woof.core.tempo_mixed as mixed
    import woof.core.tempo_runtime as runtime
    import woof.tempo_assets as assets
    made = []
    monkeypatch.setattr(runtime, "TempoRuntime", lambda **kw: made.append(kw) or SimpleNamespace(kw=kw))
    monkeypatch.setattr(assets, "ensure_tempo_tables", lambda: "tables")
    monkeypatch.setattr(mixed, "use_mixed", lambda precision=None: False)
    fast = [True]
    monkeypatch.setattr(runtime, "fast_float_selected", lambda version: fast[0])
    device = SimpleNamespace(id=0)
    monkeypatch.setattr(tempo_sweep, "_cp", lambda: SimpleNamespace(cuda=SimpleNamespace(Device=lambda: device)))
    monkeypatch.setattr(tempo_sweep, "_RUNTIMES", {})
    first = tempo_sweep.shared_runtime(55)
    assert tempo_sweep.shared_runtime(55) is first and len(made) == 1
    assert made[0]["host_constants"] == "gfs" and made[0]["version"] == "v3.2.5" and made[0]["hailaware"] is False
    fast[0] = False                                         # another arithmetic is another table
    assert tempo_sweep.shared_runtime(55) is not first
    assert tempo_sweep.shared_runtime(60) is not first and len(made) == 3
