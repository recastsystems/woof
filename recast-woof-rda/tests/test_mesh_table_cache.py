"""A restored copy of a mesh array gets the table already built, and nothing of the copy is kept (WOOF-RDA 1.2.5)."""
from __future__ import annotations

import inspect
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("cupy")

from woof_rda.engines.fourdvar import soa_gather_tables as T  # noqa: E402


class _Card(np.ndarray):
    """A host array that answers like a card array: every copy sits at its own address."""

    @property
    def data(self):
        return type("P", (), {"ptr": self.__array_interface__["data"][0]})()


def _card(a):
    return np.array(a).view(_Card)


def test_every_address_keyed_getter_matches_by_content():
    getters = [n for n, f in inspect.getmembers(T.SoaGatherMeshCache, inspect.isfunction) if n.startswith("get_")]
    assert getters and all(hasattr(getattr(T.SoaGatherMeshCache, n), "__wrapped__") for n in getters), getters


def test_a_copy_at_another_address_reuses_the_table_and_is_not_kept():
    built = []

    class Cache:
        def __init__(self):
            self._tables_by_address, self._tables_by_content, self._owners = {}, {}, []
            self._recent_addresses, self.table_args = {}, set()

        @T._by_content
        def get_table(self, arr, n, *, flip):
            built.append(arr)
            self._owners.append(arr)
            return ("table", int(arr.sum()), n, flip)

    read_back = []

    def asnumpy(a):
        read_back.append(a)
        return np.asarray(a)

    fake = type("cp", (), {"ndarray": _Card, "asnumpy": staticmethod(asnumpy)})
    cache, mesh = Cache(), _card(np.arange(12, dtype=np.int32).reshape(3, 4))
    with mock.patch.object(T, "cp", fake):
        first = cache.get_table(mesh, 4, flip=True)
        for _ in range(5):
            assert cache.get_table(_card(mesh), 4, flip=True) is first      # a restored copy each reverse step
        assert cache.get_table(mesh, 4, flip=True) is first
        n = len(read_back)
        for _ in range(4):
            assert cache.get_table(mesh, 4, flip=True) is first             # the dycore's own array: no comparison
        assert len(read_back) == n
        other = _card(mesh)
        other[0, 0] = 99
        assert cache.get_table(other, 4, flip=True) != first                 # other content is another table
        assert cache.get_table(mesh, 4, flip=False) != first                 # and so is another option
    assert len(built) == 3 and len(cache._owners) == 3
    held = [arrays for sets in cache._recent_addresses.values() for _, arrays in sets]
    assert len(cache._tables_by_address) == len(held) <= 3 * T.RECENT_ADDRESSES
    assert id(mesh) in cache.table_args   # the tape learns which arguments are mesh constants
