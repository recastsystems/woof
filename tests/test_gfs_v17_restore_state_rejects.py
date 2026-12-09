"""The binary32 gfs_v17 pool refuses a bad checkpoint before it changes anything (GfsV17HostF32.restore_state).

THE BREAKAGE THIS PREVENTS (found 2 Dec 2026): a checkpoint whose array had another shape or dtype, whose
'scalars' were missing, or whose scalar named a live array (or carried an array) was half applied: the step counter,
the surface buffer or some pool arrays were already overwritten when the error came, so a caller that caught it went
on from a mixed state. Each test hands restore_state such a payload and checks that the error names the field and
that the live step counter and surface buffer are unchanged.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import gfs_v17_pool_f32 as pool


def _live():
    live_sfc = np.zeros((4, 2), dtype=np.float32)
    host = SimpleNamespace(
        cp=np, ncol=2, nlev=55, dt=180.0, kdt=10, radiation_ran=True, olr=None,
        _sfc_f32=SimpleNamespace(S=live_sfc),
        f={"air_temperature": np.zeros((55, 2), dtype=np.float32)},
        _graph_runner=None, _fast_fwd=False, _extra_resets=[], _mask_generation=0,
    )
    return host, live_sfc


def _payload(**over):
    p = {"schema": pool.STATE_SCHEMA, "ncol": 2, "nlev": 55, "dt": 180.0, "kdt": 99,
         "surface": np.ones((4, 2), dtype=np.float32), "scalars": {}, "arrays": {}}
    p.update(over)
    return p


def _unchanged(host, live_sfc):
    assert host.kdt == 10
    assert float(live_sfc[0, 0]) == 0.0
    assert float(host.f["air_temperature"][0, 0]) == 0.0


def test_an_array_of_another_shape_or_dtype_is_refused_before_any_change():
    host, sfc = _live()
    for bad in (np.ones((1,), dtype=np.float64), np.ones((55, 2), dtype=np.float64), np.ones((54, 2), np.float32)):
        with pytest.raises(ValueError, match="air_temperature"):
            pool.GfsV17HostF32.restore_state(host, _payload(arrays={"air_temperature": bad}))
        _unchanged(host, sfc)


def test_missing_scalars_or_a_scalar_over_a_live_array_is_refused_before_any_change():
    host, sfc = _live()
    missing = _payload()
    del missing["scalars"]
    with pytest.raises(ValueError, match="scalars"):
        pool.GfsV17HostF32.restore_state(host, missing)
    _unchanged(host, sfc)
    with pytest.raises(ValueError, match="cannot overwrite live array"):
        pool.GfsV17HostF32.restore_state(host, _payload(scalars={"air_temperature": 300.0}))
    _unchanged(host, sfc)


def test_an_array_carried_as_a_scalar_is_refused_before_any_change():
    host, sfc = _live()
    for bad in (np.array([1, 0], dtype=np.int32), np.ma.array([1, 0], dtype=np.int32)):
        with pytest.raises(ValueError, match="non-scalar"):
            pool.GfsV17HostF32.restore_state(host, _payload(scalars={"flag_for_diagnostics": bad}))
        _unchanged(host, sfc)
