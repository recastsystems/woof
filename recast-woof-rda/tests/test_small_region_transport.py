"""The window of a small region takes the transport kernels that have a backward partner. No card needed."""
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fourdvar import compiled_hrrrv5_model as M  # noqa: E402


def test_small_regions_take_the_transport_with_a_backward_partner(monkeypatch):
    """Below 15,000 sides on a card the older transport kernels ran, and fct_finish_v841 has no backward partner."""
    from woof.hex import cuda_edge_hoist

    monkeypatch.setenv("WOOF_HEX_EDGE_HOIST", "0")
    with pytest.raises(Exception):
        M.RegionalCompiledHrrrv5Model("/no/grid.nc", "/no/init.nc", "/no/end.nc")
    assert cuda_edge_hoist.enabled(5_550)
