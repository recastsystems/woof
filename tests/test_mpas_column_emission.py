"""The NOAA domain initializer owns the surface CCN emission at first contact."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import constants, microphysics_aerosol
from woof.core.mpas_column_suite import MpasColumnPhysics


@pytest.mark.parametrize("version", ["wrf_461", "wrf_39_noaa"])
@pytest.mark.parametrize("filled", [True, False])
def test_column_keeps_the_selected_surface_emission(monkeypatch, version, filled):
    state = SimpleNamespace(
        nwfa=np.array([[[1.e9, 2.e9]]], dtype=np.float32),
        nwfa2d=np.zeros((1, 2), dtype=np.float32),
        php=np.array([[[0, 0]], [[40, 80]]], dtype=np.float32) * np.float32(constants.G))
    seam = MpasColumnPhysics.__new__(MpasColumnPhysics)
    seam._cp, seam._state = np, state
    seam._cfg = SimpleNamespace(mp_physics=28, thompson_version=version)
    marker = np.array([[13000., 26000.]], dtype=np.float32)

    def initialize(s, cfg):
        assert cfg is seam._cfg
        if filled or version == "wrf_39_noaa":
            s.nwfa2d[...] = marker
        return {"ccn": filled, "in": False}

    monkeypatch.setattr(microphysics_aerosol, "thompson_aerosol_init_fill", initialize)
    result = seam._thompson_first_contact()
    if filled or version == "wrf_39_noaa":
        expected = marker
        source = "thompson_init"
    else:
        depth = (state.php[1] - state.php[0]) / np.float32(constants.G)
        expected = (state.nwfa[0] * np.float32(.000196)) * (np.float32(50) / depth)
        source = "caller-aerosol"
    assert state.nwfa2d.tobytes() == expected.tobytes()
    assert result == {"ccn_filled": filled, "in_filled": False, "nwfa2d_source": source}
