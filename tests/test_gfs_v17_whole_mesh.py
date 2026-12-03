"""gfs_v17's whole-mesh set-up values on ranks (woof.core.gfs_v17_whole_mesh).

What this prevents: a rank's gfs_v17 host formed the drag's vertical coordinate from its own columns' mean interface
pressure (and the drag's resolution row from its own mean cell area), so each rank of a multi-rank forecast ran a
different coordinate and the forecast was not the one-card forecast. With the whole mesh registered, the coordinate
a rank forms is the one card's, word for word; with nothing registered (one card) the host's own columns are used.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.core import gfs_v17_whole_mesh as wm


@pytest.fixture(autouse=True)
def _clean():
    wm.clear()
    yield
    wm.clear()


def _coordinate(pi):
    """The host's kdt-1 expression (gfs_v17_host.GfsV17Host.phase_one)."""
    return pi.mean(axis=1) / pi[0].mean()


def _mesh():
    rng = np.random.default_rng(7)
    surface = 1.0e5 + 2.0e3 * rng.standard_normal(40)
    sigma = np.linspace(1.0, 0.002, 6)[:, None]
    return (surface[None, :] * sigma).astype(np.float32)      # (levels + 1, cells), the seam's float32


def test_one_card_reads_its_own_columns():
    pi = _mesh().astype(np.float64)
    assert wm.interface_pressure(pi, nmesh=40) is pi
    area = np.full(40, 3.0)
    assert wm.cell_area(area) is not None and np.array_equal(wm.cell_area(area), area)


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_every_rank_forms_the_one_card_coordinate(ranks):
    whole = _mesh()
    one_card = _coordinate(whole.astype(np.float64))
    order = np.random.default_rng(ranks).permutation(40)
    parts = np.array_split(order, ranks)
    wm.register(interface_pressure=whole, cell_area=np.arange(1.0, 41.0))
    for cols in parts:
        own = whole[:, np.sort(cols)].astype(np.float64)      # a rank's local columns, as its pool holds them
        assert not np.array_equal(_coordinate(own), one_card)  # the defect: the rank's own mean
        b = _coordinate(wm.interface_pressure(own, nmesh=40))
        assert b.tobytes() == one_card.tobytes()
        assert float(np.sqrt(wm.cell_area(np.ones(cols.size)).mean())) == float(np.sqrt(np.arange(1.0, 41.0).mean()))


def test_a_rank_with_nothing_registered_is_refused_by_name():
    """What this prevents: a rank driver that registers nothing gave every rank its own coordinate and its own
    resolution row; the row is in no state a boundary record compares, so nothing stopped the run."""
    from woof.core import gfs_v17_host
    own = _mesh()[:, :10].astype(np.float64)                  # 10 of the mesh's 40 columns: a rank's host
    with pytest.raises(RuntimeError, match=r"holds 10 of the mesh's 40 columns and no whole-mesh interface pressure"):
        wm.interface_pressure(own, nmesh=40)
    with pytest.raises(RuntimeError, match=r"holds 10 of the mesh's 40 columns and no whole-mesh cell areas"):
        wm.cell_area(np.ones(10), nmesh=40)
    gfs_v17_host.register_start_file("start.gfs_v17.nc", cells=np.arange(10), nmesh=40)   # as a rank's constructor
    try:
        with pytest.raises(RuntimeError, match=r"holds 10 of the mesh's 40 columns and no whole-mesh cell areas"):
            wm.cell_area(np.ones(10))
        wm.register(interface_pressure=_mesh(), cell_area=np.arange(1.0, 41.0))
        assert wm.interface_pressure(own, nmesh=40).shape == (6, 40)
        assert wm.cell_area(np.ones(10)).size == 40
    finally:
        gfs_v17_host.register_start_file(None)


def test_one_card_with_a_start_file_and_no_mesh_count_reads_its_own_columns():
    from woof.core import gfs_v17_host
    gfs_v17_host.register_start_file("start.gfs_v17.nc")      # the one-card door: no cells, no mesh count
    try:
        area = np.full(41, 3.0)                               # a regional card's columns with its garbage column
        assert np.array_equal(wm.cell_area(area), area)
    finally:
        gfs_v17_host.register_start_file(None)


def test_dtype_follows_the_pool():
    whole = _mesh()
    wm.register(interface_pressure=whole)
    own32 = whole[:, :10].copy()
    assert wm.interface_pressure(own32, nmesh=40).dtype == np.float32


def test_a_whole_mesh_of_another_shape_is_refused():
    wm.register(interface_pressure=_mesh())
    with pytest.raises(ValueError, match="does not match the host"):
        wm.interface_pressure(np.zeros((6, 10)), nmesh=50)


def test_a_new_forecast_clears_the_registration():
    from woof.core import gfs_v17_host
    wm.register(interface_pressure=_mesh(), cell_area=np.ones(40))
    gfs_v17_host.register_start_file(None)
    own = np.zeros((6, 40))
    assert wm.interface_pressure(own, nmesh=40) is own
