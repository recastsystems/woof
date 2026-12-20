"""A test that switches the kernel numerics leaves none of its kernels to the next test (tests/conftest.py).

The two tests run in file order.  Before the fixture, the second was handed the first one's fast smag2d, with
multiply-adds contracted, and a strict comparison against it was off by one unit in the last place on any card.
"""
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
_LOADED = {}


def test_a_fast_test_loads_smag2d(monkeypatch):
    from woof import numerics
    from woof.core import kernels
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    _LOADED["fast"] = kernels._load_diffusion_module("smag2d")
    assert kernels._load_diffusion_module("smag2d") is _LOADED["fast"]


def test_the_next_strict_test_loads_its_own():
    from woof import numerics
    from woof.core import kernels
    assert numerics.mode() == "strict"
    assert kernels._load_diffusion_module("smag2d") is not _LOADED.pop("fast", None)
