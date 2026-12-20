"""A RUC start writes real.exe's ice column on every sea- or lake-ice cell at the binary default.

The breakage this prevents (11 Dec 2026): an ArWen 3 km start from GEM HRDPS over a frozen lake, on the HRRR suite (RUC
land) at ``fractional_seaice = 0``, failed before the first step: "surface.smois [0, 109, 99] value 1.188 exceeds upper
bound 1.0". ``preprocess_ruc_soil`` ran real.exe's RUC sea-ice post step only under ``fractional_seaice = 1``; at the
binary default the ice cell (land to the Noah surface call) kept the remap's land column, whose 0 m moisture anchor is
extrapolated off the top two layers: the source's 1.0 water fill at 5 cm over the deep donor's 0.248 at 25 cm gives
1.0 + 0.752 / 4 = 1.188.
"""
import numpy as np
import pytest

from woof.ingest.ruc_soil import preprocess_ruc_soil

GFS_T = ("GFS_ST000010", "GFS_ST010040", "GFS_ST040100", "GFS_ST100200")
GFS_M = ("GFS_SM000010", "GFS_SM010040", "GFS_SM040100", "GFS_SM100200")


def _case(ice: bool):
    """A 6 x 6 GFS-layer start, a 2 x 2 lake in it: its source top layer is the 1.0 water fill, the layer under it a
    land donor's 0.248; two lake cells are frozen when ``ice``."""
    shape = (6, 6)
    land = np.ones(shape, dtype=bool)
    land[2:4, 2:4] = False
    xice = np.zeros(shape)
    if ice:
        xice[2, 2] = xice[3, 3] = 1.0
    rng = np.random.default_rng(11)
    fields = {"LANDSEA": land.astype(np.float64), "SKINTEMP": np.full(shape, 275.75), "XICE": xice}
    for k, name in enumerate(GFS_T):
        fields[name] = (276.0 + 2.0 * k + rng.random(shape)).astype(np.float64)
    fields[GFS_M[0]] = np.where(land, 0.30 + 0.05 * rng.random(shape), 1.0)
    for name in GFS_M[1:]:
        fields[name] = np.full(shape, 0.248)
    kwargs = dict(soil_type=np.where(land, 6.0, 14.0), deep_soil_temperature=np.full(shape, 280.0),
                  landmask=land.astype(np.float64))
    return fields, kwargs, xice >= 0.5


def test_an_ice_cell_holds_real_exe_ice_column_at_the_binary_default():
    fields, kwargs, ice = _case(ice=True)
    state = preprocess_ruc_soil(dict(fields), **kwargs)
    assert (state.soil_moisture[:, ice] == 1.0).all()
    assert (state.liquid_moisture[:, ice] == 0.0).all()
    assert (np.asarray(state.tsk)[ice] <= np.float32(271.4)).all()
    assert np.allclose(state.soil_temperature[0][ice], np.asarray(state.tsk)[ice])
    assert np.allclose(state.soil_temperature[-1][ice], 271.4)
    assert 0.0 <= float(state.soil_moisture.min()) and float(state.soil_moisture.max()) <= 1.0


def test_cells_that_are_not_ice_match_the_same_start_without_ice():
    with_ice, kwargs, ice = _case(ice=True)
    without, _, _ = _case(ice=False)
    a = preprocess_ruc_soil(dict(with_ice), **kwargs)
    b = preprocess_ruc_soil(dict(without), **kwargs)
    for name in ("soil_moisture", "liquid_moisture", "soil_temperature"):
        x, y = np.asarray(getattr(a, name)), np.asarray(getattr(b, name))
        assert x.dtype == y.dtype and (x[:, ~ice] == y[:, ~ice]).all(), name
    assert np.asarray(a.tsk).dtype == np.asarray(b.tsk).dtype
    assert (np.asarray(a.tsk)[~ice] == np.asarray(b.tsk)[~ice]).all()


@pytest.mark.parametrize("ice", [False, True])
def test_the_fractional_arm_still_writes_the_ice_column(ice):
    fields, kwargs, cells = _case(ice=ice)
    state = preprocess_ruc_soil(dict(fields), fractional_seaice=True, **kwargs)
    assert (state.soil_moisture[:, cells] == 1.0).all()
    assert float(state.soil_moisture.max()) <= 1.0
