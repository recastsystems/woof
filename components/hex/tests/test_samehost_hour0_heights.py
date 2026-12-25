"""A forecast on several ranks writes its hour-0 frame (samehost_forecast_v841).

What this prevents: the hour-0 frame's CAPE and cap are formed again from its completed 2 m fields
(``woof.hex.parcel_fields.refresh``), which needs the mesh's interface heights.  The frame is assembled on the history
writer's thread after ``host_lifetime.release_preparation`` has dropped ``host["prepared"].vertical``, so every forecast
on more than one rank, on either physics route, stopped at its first frame on "SimpleNamespace object has no attribute
vertical" (a 120 km gfs_v17 globe on two ranks, 21 Dec 2026).  The driver takes the heights before the release.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np

from woof.hex.drivers import samehost_forecast_v841 as driver
from woof.hex.host_lifetime import release_preparation


def _host():
    zgrid = np.arange(24.0).reshape(4, 6)
    return {"prepared": SimpleNamespace(vertical=SimpleNamespace(zgrid=zgrid), mesh=object(),
                                        expected_execution_fingerprint={"sha256": "0"})}


def test_the_heights_outlive_the_release():
    host = _host()
    heights = driver._hour0_heights(host["prepared"], 0)
    host["prepared"].vertical.zgrid[:] = -1.0          # the array is the driver's own copy
    release_preparation(host)
    assert not hasattr(host["prepared"], "vertical")   # what the writer's thread finds
    assert np.array_equal(heights, np.arange(24.0).reshape(4, 6))


def test_a_resumed_run_keeps_nothing():
    assert driver._hour0_heights(_host()["prepared"], 7) is None


def test_the_driver_reads_no_preparation_after_the_release():
    source = inspect.getsource(driver._execute_samehost)
    take = source.index("_hour0_heights(")
    release = source.index('local_call("release_preparation")')
    assert take < release
    assert 'host["prepared"].vertical' not in source[release:]
    assert 'hour0.pop("zgrid")' in source[release:]
