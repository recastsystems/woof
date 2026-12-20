"""Post-LSM Q2 on the MPAS route takes MYNN's own bound in correct mode (woof hex 0.7.6 convection_permitting zoom:
Q2 30.7 g/kg against 20.5 at the lowest level over tropical land, 120 g/kg at f000)."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import sfclay_mm5_v842 as sfc


def test_applies_only_for_mynn_with_noah_in_correct_mode():
    opts = {'config_sfclayer_scheme': 'sf_mynn', 'config_lsm_scheme': 'sf_noah'}
    assert sfc.mynn_q2_bound_applies(opts, SimpleNamespace(mode='correct'))
    assert not sfc.mynn_q2_bound_applies(opts, SimpleNamespace(mode='exact'))
    assert not sfc.mynn_q2_bound_applies(dict(opts, config_sfclayer_scheme='sf_monin_obukhov'),
                                         SimpleNamespace(mode='correct'))
    assert not sfc.mynn_q2_bound_applies(dict(opts, config_lsm_scheme='sf_ruc'), SimpleNamespace(mode='correct'))


def test_bound_on_the_zoom_cells():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    q2 = cp.asarray([0.03066, 0.120, 0.0010, 0.0180], cp.float32)
    qsfc = cp.asarray([0.0353, 0.0400, 0.0008, 0.0150], cp.float32)
    qv = cp.asarray([[0.0205, 0.019], [0.0170, 0.016], [0.0012, 0.0011], [0.0190, 0.018]], cp.float32)
    sfc.bound_q2_as_mynn(q2, qsfc, qv)
    assert np.allclose(cp.asnumpy(q2), [1.05 * 0.0205, 1.05 * 0.0170, 0.0010, 0.0180], rtol=1e-6)
