# SPDX-License-Identifier: Apache-2.0
"""Replay the drag actually used by a bound forecast, including its passive inputs."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ad.gfs_v17.step import GfsV17StepTwin
from woof.core import gfs_v17_bind as B, gfs_v17_whole_mesh as mesh, ugwpv1_gsldrag as U
from woof.core.gfs_group import StepContext


@pytest.fixture
def trajectory(monkeypatch):
    class Copies:
        asnumpy = staticmethod(np.asarray)

        def __getattr__(self, name):
            return getattr(np, name)

    monkeypatch.setitem(sys.modules, "cupy", Copies())
    nlev, ncol = 8, 3
    f = {name: np.zeros((nlev, ncol)) for name in U.SLOT_READS.values()}
    f.update(sigma_pressure_hybrid_coordinate_a_coefficient=np.geomspace(1e5, 100, nlev),
             sigma_pressure_hybrid_coordinate_b_coefficient=np.zeros(nlev),
             cell_area=np.full(ncol, 60000.**2),
             statistical_measures_of_subgrid_orography_collection_array=np.zeros((24, ncol)),
             standard_deviation_of_subgrid_orography=np.arange(ncol) + 10.,
             characteristic_grid_lengthscale=np.ones(ncol), latitude_in_degree=np.ones(ncol),
             sine_of_latitude=np.ones(ncol), timestep_for_physics=10.)
    # Isolate the recording around the kernel launch. All binding choices and packing are real.
    monkeypatch.setattr(U.GfsV17Drag, "run", lambda self, cols, statics, **kw:
                        {k: np.zeros_like(cols["u"]) for k in U.SLOT_WRITES})
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict", drag_overrides={"do_ugwp_v1": False})
    slot = "ugwpv1_gsldrag"
    step = GfsV17StepTwin(binder.bindings(), slots=(slot,))
    mesh.register(cell_area=np.full(2*ncol, 15000.**2))
    try:
        step.record(SimpleNamespace(fields=f), StepContext(dt=20., kdt=1))
    finally:
        mesh.clear()
    saved_hprime = f["standard_deviation_of_subgrid_orography"].copy()
    f["standard_deviation_of_subgrid_orography"].fill(-1)
    return step.twins[slot], step.records[0][2], binder.drag.drag.settings, saved_hprime


def test_drag_records_whole_mesh_and_overrides(trajectory):
    twin, snap, settings, _ = trajectory
    assert settings.resolution == "C768" and not settings.do_ugwp_v1
    assert twin._build_twin(snap).drag.settings == settings


def test_drag_records_named_terrain_and_step_time(trajectory):
    twin, snap, _, expected = trajectory
    _, terrain, dt = twin._pack(snap)
    np.testing.assert_array_equal(terrain["var"], expected)
    assert dt == 20.
