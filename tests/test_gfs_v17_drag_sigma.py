"""The gfs_v17 drag's vertical coordinate depends on no column of the start (gfs_v17_whole_mesh.drag_sigma).

THE BREAKAGE THIS PREVENTS: GfsV17Host.phase_one formed the coordinate at kdt 1 from the first step's interface
pressures averaged over every column of the mesh. A change in one column of the start (an edited start, a
finite-difference check's perturbation) moved the NGW tables of every column at once (woof hex 0.7.12, defect 14
of its hillclimb edit record). Now: a registered coordinate's pressures (woof hex registers the nominal zeta
levels) or, with nothing registered, the host's static interface heights.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from woof.core import gfs_v17_whole_mesh as wm

NCOL, NLEV = 40, 30


@pytest.fixture(autouse=True)
def _clean():
    wm.clear()
    yield
    wm.clear()


def _start(edit=0.0, seed=3):
    rng = np.random.default_rng(seed)
    ter = np.abs(800.0 * rng.standard_normal(NCOL))
    zeta = np.concatenate(([0.0], np.cumsum(np.linspace(50.0, 1500.0, NLEV))))
    z = zeta[:, None] + ter[None, :] * (1.0 - zeta[:, None] / zeta[-1])      # static: terrain-following heights
    ps = 1.0e5 * np.exp(-ter / 8000.0) * (1.0 + 0.01 * rng.standard_normal(NCOL))
    p = ps[None, :] * np.exp(-(z - ter[None, :]) / 7300.0)
    p[:, 11] *= 1.0 + edit                                                     # one column of the start changed
    return p, z


def test_one_changed_column_moves_no_level_of_the_coordinate():
    p0, z = _start()
    p1, _ = _start(edit=0.003)
    old = lambda p: p.mean(axis=1) / p[0].mean()                               # the expression up to cut3018/e-prep
    assert np.count_nonzero(old(p0) != old(p1)) >= 10                          # the defect
    a, b = wm.drag_sigma(p0, z, nmesh=NCOL), wm.drag_sigma(p1, z, nmesh=NCOL)
    assert a.tobytes() == b.tobytes()
    zbar = (z - z[0]).mean(axis=1)
    np.testing.assert_allclose(-7000.0 * np.log(a), zbar, atol=1e-8)          # the drag's zu is the mean height


def test_a_registered_coordinate_is_taken_as_registered():
    p0, z = _start()
    column = 1.0e5 * np.exp(-np.linspace(0.0, 30000.0, NLEV + 1) / 7000.0)
    wm.register(interface_pressure=np.broadcast_to(column[:, None], (NLEV + 1, NCOL)))
    np.testing.assert_allclose(wm.drag_sigma(p0, z, nmesh=NCOL), column / column[0], rtol=1e-14)


def test_a_broadcast_column_is_read_as_the_column_with_no_mesh_sized_copy():
    p0, z = _start()
    column = 1.0e5 * np.exp(-np.linspace(0.0, 30000.0, NLEV + 1) / 7000.0)
    view = np.broadcast_to(column[:, None], (NLEV + 1, NCOL))
    assert view.strides[1] == 0
    wm.register(interface_pressure=view)
    b = wm.drag_sigma(p0, z, nmesh=NCOL)
    assert b.shape == (NLEV + 1,) and b.tobytes() == (column / column[0]).tobytes()
    with pytest.raises(ValueError, match="does not match"):
        wm.drag_sigma(p0[:-1], z[:-1], nmesh=NCOL)


def test_a_rank_with_nothing_registered_is_refused_by_name():
    p0, z = _start()
    with pytest.raises(RuntimeError, match="drag's vertical coordinate"):
        wm.drag_sigma(p0[:, :10], z[:, :10], nmesh=NCOL)


def test_both_hosts_form_the_coordinate_by_drag_sigma():
    from woof.core import gfs_v17_host, gfs_v17_pool_f32

    for host in (gfs_v17_host.GfsV17Host, gfs_v17_pool_f32.GfsV17HostF32):
        source = inspect.getsource(host.phase_one)
        assert "gfs_v17_whole_mesh.drag_sigma(" in source
        assert "pi.mean(axis=1)" not in source
