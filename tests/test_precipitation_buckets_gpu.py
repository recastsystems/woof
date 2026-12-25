"""Two-way nests with ``bucket_mm``: the child feeds back the rain that fell, on the card and from a streamed store."""
from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from woof import numerics
from woof.core.nest_interp import register_nest
from woof.core.nest_physics_feedback import feedback_physics

MM = 10.0


def emptied(total):
    counts = np.floor(total / MM).astype(np.int32)
    return (total - counts * np.float32(MM)).astype(np.float32), counts


def feedback(monkeypatch, *, strict, streamed):
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33, parent_nx=24,
                        parent_ny=23)
    fell = np.random.default_rng(7).uniform(0, 60, (33, 36)).astype(np.float32)

    def node(total):
        amount, counts = emptied(total)
        run = SimpleNamespace(bucket_mm=MM, spec_zone=1)
        slots = {"mp_rainnc": amount, "i_rainnc": counts}
        if streamed:
            state = SimpleNamespace(_streamed_domain=SimpleNamespace(
                store={"scratch/" + name: value.copy() for name, value in slots.items()}))
        else:
            state = SimpleNamespace(physics=None, _scratch={name: cp.asarray(value) for name, value in slots.items()})
        return SimpleNamespace(cfg=SimpleNamespace(run=run), state=state)

    parent, child = node(np.full((23, 24), 25.0, np.float32)), node(fell)
    child.parent = parent
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0, _transaction_chunk_shape=lambda: (8, 9))
    assert feedback_physics(coupler, child) == ("rainnc",)
    if streamed:
        store = parent.state._streamed_domain.store
        return store["scratch/mp_rainnc"], store["scratch/i_rainnc"], fell
    slots = parent.state._scratch
    return cp.asnumpy(slots["mp_rainnc"]), cp.asnumpy(slots["i_rainnc"]), fell


@pytest.mark.parametrize("streamed", [False, True])
def test_a_two_way_child_feeds_back_the_rain_that_fell(monkeypatch, streamed):
    amount, counts, fell = feedback(monkeypatch, strict=False, streamed=streamed)
    want = fell.reshape(11, 3, 12, 3).mean(axis=(1, 3))
    got = amount + MM * counts
    np.testing.assert_allclose(got[5:14, 5:15], want[1:10, 1:11], atol=1e-4)
    assert amount[5:14, 5:15].max() < MM and counts.dtype == np.int32
    np.testing.assert_array_equal(got[:4], 25.0)


@pytest.mark.parametrize("streamed", [False, True])
def test_strict_numerics_keep_wrfs_mean_of_the_emptied_amounts(monkeypatch, streamed):
    amount, counts, fell = feedback(monkeypatch, strict=True, streamed=streamed)
    want = emptied(fell)[0].reshape(11, 3, 12, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(amount[5:14, 5:15], want[1:10, 1:11], atol=1e-4)
    np.testing.assert_array_equal(counts, 2)
