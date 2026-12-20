"""A domain built whole on one card and then split (`woof downscale --devices N`) primes its lazy carriers before
its store inventory is taken, as the [tiles] road does.

THE BREAKAGE THIS PREVENTS (11 Dec 2026, gpuwm 3.0.14): `woof downscale --devices 2` of a 1 km HRRR-suite
child of a kept 3 km run (498 x 498 x 49, two slabs on card 0) stopped before its first frame: "gather: inventories
disagree; only in source [], only in destination ['scratch/refl_10cm']". resident_ranked_bundle took the child's
inventory without priming, while the slab template it gathers into primes REFL_10CM (and the other lazy carriers) on
every buffer. Every physics-on split child refused this way. Fails on gpuwm 3.0.14; the GPU proof is a step-down
pair of the same child (histories of one slab and two slabs byte-identical).
"""
import types

import pytest

from woof.core import streaming


class _Stop(Exception):
    pass


def test_the_domain_is_primed_before_its_inventory_is_taken(monkeypatch):
    pytest.importorskip("cupy")
    calls = []
    monkeypatch.setattr(streaming, "prime_lazy_carriers", lambda state, cfg: calls.append("prime") or ())

    def inventory(state):
        calls.append("inventory")
        raise _Stop

    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: inventory)
    with pytest.raises(_Stop):
        streaming.resident_ranked_bundle(object(), types.SimpleNamespace(nx=8, ny=8, nz=4))
    assert calls == ["prime", "inventory"]
