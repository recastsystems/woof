"""The declared-area bound of the conservative remap: FP32 rounding, or double precision on the smallest cell."""
from types import SimpleNamespace

import numpy as np

from woof.hex.moving_remap import declared_metric_tolerance

R = 6371229.0


def _mesh(edge_m):
    return SimpleNamespace(area=np.array([0.866 * edge_m ** 2, 2.0 * edge_m ** 2]), radius_m=R)


def test_kilometre_cells_keep_the_fp32_bound():
    assert declared_metric_tolerance(_mesh(1000.0), _mesh(3000.0)) == float(np.finfo(np.float32).eps)


def test_a_180_m_nest_measured_error_is_inside_the_bound():
    # 2 March 2012 Kentucky 1 km -> 180 m nest (min dcEdge 142.8 m): measured 9.772815230402188e-07, refused before.
    bound = declared_metric_tolerance(_mesh(1000.0), _mesh(142.769))
    assert 9.772815230402188e-07 < bound < 1e-4


def test_a_metric_off_by_percent_is_still_refused():
    assert declared_metric_tolerance(_mesh(50.0), _mesh(1000.0)) < 1e-2
