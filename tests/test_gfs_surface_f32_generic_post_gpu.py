"""On a card: the binary32 surface generic_post adds gflx*dtf and ep1d*dtf to the gflux and ep running totals.

THE BREAKAGE THIS PREVENTS: in 3.0.8 the generated gfs_generic_post_f32 took ``double dtf`` while its caller passes
a float32, so the kernel read dtf as about 5.5e-315 (0 in float) and, under WOOF_GFS_V17_FP32_POOL=1, gflux and ep
stayed 0 for the whole forecast.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("dtf", [60.0, 150.0])
def test_generic_post_f32_accumulates_with_the_real_timestep(dtf):
    from woof.core import gfs_surface as gs
    from woof.core.gfs_surface_f32 import GfsSurfaceF32

    g = GfsSurfaceF32(8)
    g.S[...] = 0
    g.S[gs.INDEX["gflx"]] = 2.0
    g.S[gs.INDEX["ep1d"]] = 3.0
    g.generic_post(dtf, True)
    np.testing.assert_allclose(cp.asnumpy(g.S[gs.INDEX["gflux"]]), np.float32(2.0 * dtf), rtol=1e-6)
    np.testing.assert_allclose(cp.asnumpy(g.S[gs.INDEX["ep"]]), np.float32(3.0 * dtf), rtol=1e-6)
