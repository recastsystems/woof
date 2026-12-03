# SPDX-License-Identifier: Apache-2.0
"""A gfs_v17 checkpoint carries no derivative-only pool entry.

THE BREAKAGE THIS PREVENTS: the surface twins' copy of the vegetation type, kept in the GFS pool at
GFS_surface_generic_pre, went into every checkpoint and the backend restart state, so a forecast's restart bytes
changed with the derivative package installed (the history files did not).
"""
from __future__ import annotations

import types

import numpy as np

from woof.core import gfs_v17_bind as B
from woof.core.gfs_v17_host import DERIVATIVE_ONLY_POOL_ENTRIES, GfsV17Host


def _host(pool):
    return types.SimpleNamespace(cp=types.SimpleNamespace(asnumpy=np.asarray), f=pool, ncol=4, nlev=3, dt=360.0,
                                 kdt=7, radiation_ran=True, olr=None, ocean=None)


def _pool():
    return {"air_temperature": np.arange(12.0).reshape(3, 4), "surface_skin_temperature": np.full(4, 290.0),
            "flag_for_hydrostatic_solver": False}


def test_the_derivative_stash_is_not_in_a_checkpoint_and_the_rest_is_unchanged():
    plain = GfsV17Host.export_state(_host(_pool()))
    stashed = _pool()
    stashed[B.SURFACE_VEGTYPE] = np.array([1.0, 7.0, 15.0, 0.0])
    with_stash = GfsV17Host.export_state(_host(stashed))
    assert B.SURFACE_VEGTYPE in DERIVATIVE_ONLY_POOL_ENTRIES
    assert B.SURFACE_VEGTYPE not in with_stash["arrays"] and B.SURFACE_VEGTYPE not in with_stash["scalars"]
    assert sorted(with_stash["arrays"]) == sorted(plain["arrays"]) == ["air_temperature", "surface_skin_temperature"]
    for k in plain["arrays"]:
        assert with_stash["arrays"][k].tobytes() == plain["arrays"][k].tobytes()
    assert with_stash["scalars"] == plain["scalars"]


def test_every_derivative_only_name_is_private():
    assert all(name.startswith("__") and name.endswith("__") for name in DERIVATIVE_ONLY_POOL_ENTRIES)
