"""A split newborn's slabs never share the tree's radiation chunk workspace.

Resident domains step one after another, so the tree allocates one RRTMGP
chunk workspace on the first card and every resident domain borrows it.  The
slabs of a split newborn step at the same time, each on its own card in its
own rank thread: borrowing that workspace, two slabs radiated into each
other's chunks across the bridge.  The owner's 1505 x 1135 x 118 200 m nest,
born split over two RTX PRO 6000 under ``woof run``, reached a 407 K skin
after its first step and a non-finite surface by its third minute.  A slab's
driver is now built with no shared workspace; a resident newborn keeps it.
"""

from __future__ import annotations

import types
from datetime import datetime

import numpy as np
import pytest

import woof.runtime as runtime


class _Stop(Exception):
    pass


def _rebuild(monkeypatch, **kwargs):
    seen = {}

    def adapter(*args, radiation_workspace=None, **rest):
        seen["workspace"] = radiation_workspace
        raise _Stop

    import woof.core.landuse as landuse
    monkeypatch.setattr(runtime, "_child_radiation_adapter", adapter)
    monkeypatch.setattr(runtime, "monthly_interp_to_date", lambda field, now: 0.5)
    monkeypatch.setattr(landuse, "surface_leaf_area", lambda cfg, lai, now: None)
    shared = object()
    model = types.SimpleNamespace(_activation_context={"radiation_workspace": shared})
    initialized = types.SimpleNamespace(
        static_fields={"GREENFRAC": None, "LAI12M": None},
        grid=types.SimpleNamespace(
            latlon_mass=lambda: (np.zeros((2, 2)), np.zeros((2, 2))), cen_lat=37.0),
        state=types.SimpleNamespace(chem=None))
    parent = types.SimpleNamespace(
        clock=types.SimpleNamespace(elapsed_seconds=14400.0),
        state=types.SimpleNamespace(physics=None))
    with pytest.raises(_Stop):
        runtime.rebuild_child_driver_from_land_state(
            exp=types.SimpleNamespace(start_time=datetime(2012, 3, 2, 12)),
            data=None, model=model, initialized=initialized,
            child_dc=types.SimpleNamespace(run=types.SimpleNamespace(), grid_id=4),
            parent_node=parent, land={}, **kwargs)
    return seen["workspace"], shared


def test_a_resident_newborn_borrows_the_trees_workspace(monkeypatch):
    workspace, shared = _rebuild(monkeypatch)
    assert workspace is shared


def test_a_split_slab_builds_its_driver_without_the_shared_workspace(monkeypatch):
    workspace, shared = _rebuild(monkeypatch, shared_radiation_workspace=False)
    assert workspace is None


@pytest.mark.parametrize("window, shared", [(None, True), ((slice(0, 4), slice(0, 3)), False)])
def test_the_spawn_preparer_asks_for_a_private_workspace_per_slab(monkeypatch, window, shared):
    import woof.ingest.nest_spawn_init as nest_spawn_init

    seen = {}

    def rebuild(**kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr(runtime, "rebuild_child_driver_from_land_state", rebuild)
    monkeypatch.setattr(nest_spawn_init, "spawn_land_state_from_parent",
                        lambda *a, **k: {"fields": {}, "receipt": {}})
    monkeypatch.setattr(runtime.GeogSelection, "from_case_data",
                        classmethod(lambda cls, data, domain_id=None: types.SimpleNamespace(
                            landuse_global_attrs=lambda: {})))
    model = types.SimpleNamespace(
        _prepared_by_grid_id={3: types.SimpleNamespace(static_fields={"LU_INDEX": 1})})
    preparer = runtime.RealSpawnChildPreparer(
        exp=types.SimpleNamespace(), data=types.SimpleNamespace(), model=model)
    initialized = types.SimpleNamespace(static_fields={"LU_INDEX": 1})
    parent = types.SimpleNamespace(cfg=types.SimpleNamespace(grid_id=3))
    child = types.SimpleNamespace(grid_id=4)
    with pytest.raises(_Stop):
        if window is None:
            preparer(initialized, child, parent)
        else:
            preparer.prepare(initialized, child, parent, full_domain=child,
                             full_statics={"LU_INDEX": 1}, window=window)
    assert seen["shared_radiation_workspace"] is shared
