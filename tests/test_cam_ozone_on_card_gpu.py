"""The root CAM ozone producer works on the card when the pressure is there.

THE BREAKAGE (3.0.19): a nest on WRF's older radiation under a root on the newer default one made the root's CAM
ozone producer copy the whole 3-D pressure to the host at every radiation call, interpolate ozone there in blocks
of 4,096 columns and copy it back, holding the root while it did. A CuPy pressure is now answered on the card,
by the latitude and date interpolation of ``wrf_ozone`` and the legacy RRTMG root's own pressure interpolation
kernel, byte for byte the host chain.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _case(nz=49, ny=30, nx=40):
    latitude = np.linspace(-89.5, 89.5, ny * nx, dtype=np.float32).reshape(ny, nx)
    longitude = np.zeros_like(latitude)
    column = np.geomspace(101000.0, 50.0, nz).astype(np.float32)
    bend = np.linspace(0.97, 1.03, ny * nx, dtype=np.float32).reshape(1, ny, nx)
    pressure = (column[:, None, None] * bend).astype(np.float32)
    return latitude, longitude, pressure


@pytest.mark.gpu
@pytest.mark.parametrize("elapsed", [0.0, 1.0, 86401.0, 120 * 86400.0])
def test_cam_ozone_on_the_card_is_the_host_chain_byte_for_byte(elapsed):
    from woof.core.cam_ozone import CamOzoneState
    latitude, longitude, pressure = _case()
    owner = CamOzoneState(datetime(2000, 12, 30, 23, 59, 59), latitude, longitude, "root-climatology")
    host = owner.evaluate(pressure, elapsed)
    card = owner.evaluate(cp.asarray(pressure), elapsed)
    assert isinstance(card, cp.ndarray) and card.shape == host.shape and card.dtype == host.dtype
    got = cp.asnumpy(card)
    assert np.array_equal(got.view(np.uint32), host.view(np.uint32)), (
        int(np.count_nonzero(got.view(np.uint32) != host.view(np.uint32))), elapsed)


@pytest.mark.gpu
def test_cam_ozone_on_the_card_does_no_host_interpolation(monkeypatch):
    from woof.core.cam_ozone import CamOzoneState
    from woof.ingest import wrf_ozone
    latitude, longitude, pressure = _case(nz=12, ny=6, nx=7)

    def refused(*args, **kwargs):
        raise AssertionError("CAM ozone took the host chain")

    for name in ("interp_ozone_to_latitudes", "ozn_time_int", "ozn_p_int", "ozn_latitude_time_int"):
        monkeypatch.setattr(wrf_ozone, name, refused)
    owner = CamOzoneState(datetime(2011, 4, 27, 18), latitude, longitude, "root-climatology")
    card = owner.evaluate(cp.asarray(pressure), 3600.0)
    assert isinstance(card, cp.ndarray)
    assert bool(cp.isfinite(card).all()) and bool((card > 0).all())
