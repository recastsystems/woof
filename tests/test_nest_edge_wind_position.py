"""The boundary wind of a nest is read at the nest's own faces, at every ratio.

WRF's bdy_interp1 offsets the staggered donor lookup by MAX((nri-1)/2, 1)
where its initial interpolation uses (nri-1)/2 (interp_fcn.F:2505-2507 against
:922-925).  At ratio 2 that is u and v one child cell away from the child's
face, at ratio 1 a whole parent cell.  Strict numerics keeps WRF's word; the
default does not carry the displacement, and the offline child (WRF's ndown,
whose boundary file is cut from the fine grid it interpolated) never does.
"""
from datetime import datetime

import netCDF4
import numpy as np
import pytest

from woof import numerics
from woof.core import nest_interp
from woof.core.nest_interp import register_nest
from woof.offline_child import (OfflineChildPlacement,
                                 interpolate_parent_boundary_snapshot,
                                 interpolate_parent_initial_state)
from test_offline_child import _history


@pytest.fixture
def default_numerics(monkeypatch):
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _displacement(ratio, stagger, wrapper):
    """Largest distance (parent cells) between a child point and where its value was read."""
    start, child, parent = 7, 12, 40
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=start, j_parent_start=start,
                        child_nx=child * ratio, child_ny=child * ratio,
                        parent_nx=parent, parent_ny=parent, stagger=stagger, wrapper=wrapper)
    worst = 0.0
    for axis, own in (("x", stagger == "x"), ("y", stagger == "y")):
        n_parent, n_child = ((reg.nxp, reg.nxc) if axis == "x" else (reg.nyp, reg.nyc))
        # Position in parent cells from the parent's west/south edge.
        at_parent = np.arange(n_parent) + (0.0 if own else 0.5)
        at_child = (start - 1) + (np.arange(n_child) + (0.0 if own else 0.5)) / ratio
        field = np.broadcast_to(at_parent[None, :] if axis == "x" else at_parent[:, None],
                                (reg.nyp, reg.nxp)).astype(np.float32)
        read = np.asarray(nest_interp._numpy_sint(field, reg))
        want = at_child[None, :] if axis == "x" else at_child[:, None]
        worst = max(worst, float(np.abs(read - want).max()))
    return worst


@pytest.mark.parametrize("ratio", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("stagger", ["", "x", "y"])
def test_default_boundary_tables_read_the_childs_own_points(default_numerics, ratio, stagger):
    for wrapper in ("interp", "bdy"):
        assert _displacement(ratio, stagger, wrapper) < 1e-5, wrapper


def test_strict_keeps_wrfs_displaced_ratio_two_wind(monkeypatch):
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert _displacement(2, "x", "bdy") == pytest.approx(0.5)
    assert _displacement(2, "y", "bdy") == pytest.approx(0.5)
    assert _displacement(3, "x", "bdy") < 1e-5


@pytest.mark.parametrize("mode", ["fast", "strict"])
def test_offline_first_boundary_frame_is_the_start_state(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(numerics, "_mode", mode)
    path = tmp_path / "parent.nc"
    _history(path, datetime(1974, 4, 3, 12), ny=18, nx=20)
    with netCDF4.Dataset(path, "a") as dataset:
        nz, ny, nxs = dataset["U"].shape[1:]
        dataset["U"][0] = np.broadcast_to(3.0 * np.arange(nxs), (nz, ny, nxs))
        nz, nys, nx = dataset["V"].shape[1:]
        dataset["V"][0] = np.broadcast_to(2.0 * np.arange(nys)[:, None], (nz, nys, nx))
    placement = OfflineChildPlacement(parent_nx=20, parent_ny=18, child_nx=12, child_ny=10,
                                      parent_grid_ratio=2, i_parent_start=6, j_parent_start=6)
    initial = interpolate_parent_initial_state(path, placement, source_mp_physics=8, backend="cpu")
    frame = interpolate_parent_boundary_snapshot(path, placement, source_mp_physics=8, backend="cpu")
    for wind, name in (("u", "U"), ("v", "V")):
        # The column mass and the map factors are uniform: couple the start state by one number a level.
        start = np.asarray(initial.fields[name], dtype=np.float64)
        ring = np.asarray(frame.fields[wind], dtype=np.float64)
        mass = ring.sum(axis=(1, 2)) / start.sum(axis=(1, 2))
        back = ring / np.median(ring / start, axis=(1, 2))[:, None, None]
        assert np.abs(back - start).max() < 1e-3, (wind, mass)
