"""cuda_cache publishes its settings, so a copy of a factory made elsewhere can be cached the same way.

woof hex's same-host rank scope rebuilds engine factories in a private namespace per rank. It knew how to re-cache
functools.lru_cache factories (cache_parameters) but not cuda_cache ones, so every rank copy ran uncached: RRTMGP's
McICA jump tables were rebuilt for every radiation chunk (a warm radiation call at 120 km on two ranks of one card: 175-272 ms uncached, 70-72 ms cached).
"""

from woof.core import device_cache, rrtmgp
from woof.core.device_cache import cuda_cache


def test_cuda_cache_publishes_its_parameters():
    @cuda_cache(maxsize=8, ready=True)
    def tables(n):
        return n

    @cuda_cache(stream=True)
    def scratch(n):
        return n

    assert tables.cuda_cache_parameters == {"maxsize": 8, "stream": False, "ready": True}
    assert scratch.cuda_cache_parameters == {"maxsize": None, "stream": True, "ready": False}
    assert not hasattr(tables, "cache_parameters")  # functools' name keeps its own meaning


def test_the_rrtmgp_jump_tables_carry_their_parameters():
    assert rrtmgp._mcica_jump_tables.cuda_cache_parameters == {"maxsize": 8, "stream": False, "ready": True}
    assert device_cache.cuda_cache is cuda_cache
