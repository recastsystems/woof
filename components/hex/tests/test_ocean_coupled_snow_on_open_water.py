# SPDX-License-Identifier: Apache-2.0
"""Snow that falls on open water takes the heat that melts it out of the coupled ocean, on every route."""
import numpy as np
import pytest

from woof.hex import ocean_coupled as OC
from woof.hex.mpasphys import ocean_coupled_v842 as OC_MPAS
from test_coupled_ocean_flux_contracts import _gfs_pool

DT, FALL = 300., 1./12.          # 1 mm of water an hour, in kg m-2 a step
MELT = 3.3358e5*FALL             # J m-2 a step: 92.7 W m-2


def gfs(frozen):
    pool = _gfs_pool()
    pool["precipitation_type"] = np.full(5, frozen)
    return OC.extract_gfs_v17_step_fluxes(pool, DT, np.full(5, FALL), np.array([1, 1, 1, 0, 1], bool), np)


def noahmp(frozen):
    cell = lambda v: np.full(5, v)
    f = {name: cell(v) for name, v in dict(
        swdown=80., albedo=.06, glw=240., emiss=.98, tsk=275., hfx=150., lh=120., qfx=4.8e-5, ust=.5, u10=12., v10=-5.,
        hex_seaice_hfx=150., hex_seaice_lh=120., hex_seaice_qfx=4.8e-5, hex_seaice_ust=.5, sr=frozen).items()}
    f["xice"] = np.array([0., .6, 0., 0., 0.])
    air = {name: np.full((1, 5), v) for name, v in dict(temperature=266., qv=.002, pressure=100500.).items()}
    return OC.extract_noahmp_step_fluxes(f, air, cell(275.), DT, cell(FALL), np.array([1, 1, 1, 0, 1], bool), np)


def mpas(frozen):
    cell = lambda v: np.full(5, v)
    sfc = dict(xice=np.array([0., .6, 0., 0., 0.]), sst=cell(275.), skintemp=cell(275.))
    dp = {name: cell(v) for name, v in dict(gsw=75., swdown=80., glw=240., sfc_emiss=.98, hfx=150., lh=120., qfx=4.8e-5,
                                            ust=.5, t2m=267., raincv=0., rainncv=FALL, sr=frozen).items()}
    return OC_MPAS.extract_mpas_step_fluxes(sfc, dp, cell(12.), cell(-5.), cell(100500.), DT,
                                            np.array([1, 1, 1, 0, 1], bool), np)


@pytest.mark.parametrize("route", (gfs, noahmp, mpas))
def test_melting_snow_cools_the_open_water_it_falls_on(route):
    rain, snow, half = route(0.), route(1.), route(.5)
    open_water = np.array([1., .4, 1., 0., 1.])      # cell 1 is six tenths ice, cell 3 is land
    np.testing.assert_allclose(rain["acc_q_ns"]-snow["acc_q_ns"], open_water*MELT, rtol=1e-9)
    np.testing.assert_allclose(rain["acc_q_ns"]-half["acc_q_ns"], open_water*MELT/2, rtol=1e-9)
    np.testing.assert_allclose(snow["acc_heat_gross"]-rain["acc_heat_gross"], open_water*MELT, rtol=1e-9)
    np.testing.assert_array_equal(snow["acc_fw"], rain["acc_fw"])            # the same water either way
    np.testing.assert_allclose(snow["acc_snowfall"], [FALL, FALL, FALL, 0., FALL], rtol=1e-12)
