import sys
from types import SimpleNamespace

import numpy as np

from woof.hex import cuda_regional_v841 as regional
from woof.hex.cuda_regional_forecast_v841 import PaddedRegionalDrivingState


def test_padded_boundary_skips_the_full_edge_template(monkeypatch):
    cp = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "cupy", cp)
    allocations = []

    def zeros(shape, dtype):
        allocations.append(shape)
        return np.zeros(shape, dtype=dtype)

    cp.where = np.where
    cp.zeros = zeros
    cp.float32 = np.float32
    monkeypatch.setattr(regional, "require_resident_array", lambda _, array, **kwargs: array)
    masks = SimpleNamespace(n_cells=3, n_edges=4)
    fields = dict(cells_on_edge=np.zeros((4, 2), np.int32), zz=np.ones((2, 3), np.float32),
                  n_vert_levels=2, kernels=None)
    padded = PaddedRegionalDrivingState(None, masks, **fields, garbage_cell=2, garbage_edge=3)
    assert allocations == []
    assert padded._rho_edge_zero is None
    regular = regional.DeviceRegionalDrivingState(None, masks, **fields)
    assert allocations == [(2, 4)]
    np.testing.assert_array_equal(regular._rho_edge_zero, np.zeros((2, 4), dtype=np.float32))
