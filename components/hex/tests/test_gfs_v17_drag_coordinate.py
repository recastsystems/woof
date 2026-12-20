"""gfs_v17's drag coordinate comes from the vertical grid, not from the start's mean over every column.

THE BREAKAGE THIS PREVENTS: woof's gfs_v17 host formed the drag's coordinate at its first step as
``mean(p_interface) / mean(p_surface)`` over every column of the globe. A change in one column of the start (an
edited start, a finite-difference check's perturbation) moved the NGW tables of every column. Up to 41b9acc78 nothing
registered a coordinate on one card, so the host took its own columns. ``woof.hex.gfs_v17_drag_coordinate`` registers
the nominal zeta coordinate before the host's kdt-1 phase one, and the derivative window takes the same one.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

whole_mesh = pytest.importorskip("woof.core.gfs_v17_whole_mesh")
gfs_v17_host = pytest.importorskip("woof.core.gfs_v17_host")

from woof.hex import gfs_v17_drag_coordinate as drag  # noqa: E402

# a 55-level stretched grid: layer depths from 60 m at the ground to 1.2 km at the 30 km lid
DZ = np.linspace(60.0, 1200.0, 55)
RDZW = (1.0 / DZ).astype(np.float32)
NMESH = 40


def _host_sigma(own):
    """GfsV17Host.phase_one at kdt 1, by its own words: the registered whole mesh's interface pressure (or the host's
    own columns), b = mean over columns / mean surface pressure."""
    pi = whole_mesh.interface_pressure(own, nmesh=NMESH)
    return pi.mean(axis=1) / pi[0].mean()


def _start(seed, edit=0.0):
    rng = np.random.default_rng(seed)
    ps = 1.0e5 + 2.0e3 * rng.standard_normal(NMESH)
    z = np.concatenate(([0.0], np.cumsum(DZ)))
    p = ps[None, :] * np.exp(-z[:, None] / 7400.0)
    p[:, 7] *= 1.0 + edit                       # one column of the start changed
    return np.ascontiguousarray(p)


@pytest.fixture(autouse=True)
def _clean():
    gfs_v17_host.register_start_file(None)      # a new forecast: nothing registered
    yield
    gfs_v17_host.register_start_file(None)


def test_unregistered_the_host_coordinate_moves_with_one_column():
    """What 41b9acc78 did on one card: one changed column moves every level's coordinate."""
    a, b = _host_sigma(_start(1)), _host_sigma(_start(1, edit=0.004))
    assert np.count_nonzero(a != b) >= 20


def test_registered_the_coordinate_is_the_grids_and_no_column_moves_it():
    assert drag.register(RDZW, NMESH)
    a, b = _host_sigma(_start(1)), _host_sigma(_start(1, edit=0.004))
    c = _host_sigma(_start(2))                  # another day's start entirely
    assert a.tobytes() == b.tobytes() == c.tobytes()
    zeta = drag.nominal_interfaces(RDZW)
    np.testing.assert_allclose(a, np.exp(-zeta / 7000.0), rtol=1e-14)
    # the drag reads zu = -7000 ln(b): the nominal heights (woof GfsV17Bindings._drag_from_pool)
    np.testing.assert_allclose(-7000.0 * np.log(a[:-1]), zeta[:-1], atol=1e-6)


def test_the_mesh_count_is_the_start_files_on_ranks():
    gfs_v17_host.register_start_file(None, cells=np.arange(10), nmesh=NMESH)
    assert drag.register(RDZW, 10)
    own = _start(3)
    assert whole_mesh.interface_pressure(own, nmesh=NMESH).shape == (56, NMESH)


def test_the_view_holds_no_column_copies():
    view = drag.reference_interface_pressure(RDZW, 2_621_442)       # the 15 km mesh
    assert view.shape == (56, 2_621_442) and view.strides[1] == 0


def test_the_forecast_registers_before_its_first_phase_one():
    from woof.hex import cuda_arwen_physics_v841 as backend

    source = inspect.getsource(backend.PersistentTwoPhaseCudaPhysicsBackendV841.begin_step)
    register = source.index("gfs_v17_drag_coordinate.register(atmosphere.vertical.rdzw")
    assert source.index("_begin_step_num == 1") < register < source.index("self._seam.run_phase1(")


def test_the_derivative_window_takes_the_forecasts_coordinate():
    from woof.hex.ad import gfs_v17_door, gfs_v17_window

    window = inspect.getsource(gfs_v17_window.WindowPhysics.forward_step)
    assert "reference_interface_pressure(rdzw, ncol)" in window
    assert "_whole.interface_pressure(" in window
    assert "self.physics.drag_rdzw = dycore.atmosphere.vertical.rdzw" in inspect.getsource(gfs_v17_door)


def test_bad_spacings_are_refused():
    with pytest.raises(ValueError, match="rdzw"):
        drag.nominal_interfaces(np.array([1.0, 0.0, 2.0]))
