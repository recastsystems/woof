"""The clear-sky fluxes of a cloudy column are those of the same column without its cloud.

The fused longwave march keeps two 8-bit-significand words per cloudy layer for the
clear-sky sweep upward.  One held the layer's transmissivity: 0.999 became 1, the layer
then absorbed nothing and still shone, and the clear-sky outgoing longwave of a cloudy
column (LWUPTC, and the cloud forcing drawn from it) was up to 0.7 W m-2 too high.  The
word holds the absorptivity now, so its error is a part of what the layer absorbs.
"""
import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]


@pytest.mark.parametrize("hour", [0, 18], ids=["night", "day"])
def test_the_clear_sky_fluxes_do_not_see_the_cloud(hour, monkeypatch):
    import test_rrtmgp_one_answer_gpu as one
    cloudy = one.call(hour, one.NX * one.NY, workspace=False)
    columns = one.columns

    def without_cloud(seed=3):
        atmosphere, surface = columns(seed)
        atmosphere["qc"], atmosphere["qi"] = (cp.zeros_like(atmosphere[name]) for name in ("qc", "qi"))
        return atmosphere, surface

    monkeypatch.setattr(one, "columns", without_cloud)
    clear = one.call(hour, one.NX * one.NY, workspace=False)
    assert np.abs(cloudy["olr"] - clear["olr"]).max() > 20.0  # there is cloud
    for name in ("lwuptc", "lwupbc", "lwdnbc", "swuptc", "swupbc", "swdnbc"):
        got, want = cloudy["boundary_fluxes/" + name], clear["boundary_fluxes/" + name[:-1]]
        assert np.abs(got - want).max() < 0.03, name
