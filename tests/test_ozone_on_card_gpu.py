"""The RRTMG 4/4 radiation works its ozone out on the card and splits day from night there.

THE BREAKAGE (3.0.19): at every radiation call the legacy RRTMG adapter interpolated the CAM ozone climatology
to every column's latitude and date on host threads and uploaded the whole (columns, 59) table, copied the sun
angle back to the host to split day columns from night ones, and filled wrapper night arrays that reach no
result. The latitude and date interpolation now runs on the card from the live latitudes and the small
monthly table, bit for bit the host route's; the day and night lists are built on the card; the unused night
arrays are gone. Every output and the retained ozone field keep their bytes.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from test_rrtmg_legacy_wiring import (  # noqa: F401,E402  (fixtures)
    START, _call, _host_result, env, profile)

JULIANS = (0.0, 14.75, 45.5, 149.5, 274.875, 350.0, 355.25, 364.9)


def _latitudes(climo):
    rng = np.random.default_rng(20261221)
    return np.concatenate([
        climo.lat,                                          # every knot
        np.linspace(-95.0, 95.0, 1901, dtype=np.float32),   # past both ends: edge extrapolation
        rng.uniform(-90.0, 90.0, 300_000).astype(np.float32),  # more than one device pass
    ]).astype(np.float32)


@pytest.mark.gpu
@pytest.mark.parametrize("julian", JULIANS)
def test_device_ozone_is_the_host_route_bit_for_bit(julian):
    from woof.ingest import wrf_ozone
    climo = wrf_ozone.load_ozone_climatology()
    latitudes = _latitudes(climo)
    host = wrf_ozone.ozn_latitude_time_int(None, np.float32(julian), latitudes, climo)
    device = wrf_ozone.ozn_latitude_time_int_device(np.float32(julian), cp.asarray(latitudes), climo)
    assert device is not None
    got = cp.asnumpy(device)
    assert got.dtype == host.dtype and got.shape == host.shape
    assert np.array_equal(got.view(np.uint32), host.view(np.uint32)), (
        int(np.count_nonzero(got.view(np.uint32) != host.view(np.uint32))), julian)
    # float64 latitudes round to float32 first, as on the host
    wide = wrf_ozone.ozn_latitude_time_int_device(np.float32(julian), cp.asarray(latitudes, cp.float64), climo)
    assert np.array_equal(cp.asnumpy(wide).view(np.uint32), host.view(np.uint32))


@pytest.mark.gpu
def test_device_ozone_declines_what_the_host_route_refuses():
    from woof.ingest import wrf_ozone
    climo = wrf_ozone.load_ozone_climatology()
    bad = cp.asarray(np.array([10.0, np.nan], np.float32))
    assert wrf_ozone.ozn_latitude_time_int_device(np.float32(10.0), bad, climo) is None
    with pytest.raises(ValueError, match="non-finite"):
        wrf_ozone.ozn_latitude_time_int(None, np.float32(10.0), cp.asnumpy(bad), climo)


@pytest.mark.gpu
def test_radiation_keeps_its_bytes_with_no_host_ozone_and_no_night_arrays(env, monkeypatch):  # noqa: F811
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    from woof.ingest import wrf_ozone
    shape = (env.ny, env.nx)

    def fresh():
        return RRTMGLegacyRadiation(START, env.lat.reshape(shape).copy(), env.lon.reshape(shape).copy(),
                                    p_top=env.p_top)

    # The route before this change: the host interpolation and upload.
    with monkeypatch.context() as patch:
        patch.setattr(wrf_ozone, "ozn_latitude_time_int_device", lambda *args, **kwargs: None)
        before = fresh()
        want = _host_result(_call(before, env))
        want_ozone = np.asarray(before._o33d_grid).copy()

    def refused(*args, **kwargs):
        raise AssertionError("the radiation call took the host ozone route")

    with monkeypatch.context() as patch:
        patch.setattr(wrf_ozone, "ozn_latitude_time_int", refused)
        adapter = fresh()
        got = _host_result(_call(adapter, env))
    assert "_ozmixt_buf" not in adapter.__dict__
    assert "_night_outputs" not in adapter.__dict__
    assert set(got) == set(want)
    for name in want:
        assert np.array_equal(np.asarray(got[name]).view(np.uint8), np.asarray(want[name]).view(np.uint8)), name
    assert np.array_equal(np.asarray(adapter._o33d_grid).view(np.uint32), want_ozone.view(np.uint32))
