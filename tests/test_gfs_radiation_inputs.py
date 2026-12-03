"""gfs_v17 radiation inputs (experimental, opt-in): host-side pieces against the ccpp-physics Fortran's own
numbers (ref: tools/gfsv17/radiation_inputs, 2048 real columns of the 60 km case at hour 24), and the card path."""
import os

import numpy as np
import pytest

from woof.core import gfs_radiation_inputs as gri

FIX = os.environ.get('WOOF_GFS_FIX_DIR')


def test_calendar_and_merra2_months():
    assert gri.jdn(2024, 5, 22) == 2460453
    assert gri.day_of_year(2024, 5, 22) == 143
    n1, n2, tx1, tx2 = gri.merra2_month_pair(2024, 5, 22, 0)
    assert (n1, n2) == (5, 6)
    assert tx1 == (166.0 - 143.0) / (166.0 - 135.5) and tx2 == 1.0 - tx1
    # past mid-December the weight uses January's time after the wrap, as aerinterpol writes it
    n1, n2, _, _ = gri.merra2_month_pair(2024, 12, 20, 0)
    assert (n1, n2) == (12, 1)


@pytest.mark.skipif(FIX is None, reason='set WOOF_GFS_FIX_DIR to the GFS fix files')
def test_solar_matches_fortran_bitwise():
    st = gri.solar_state(FIX, 2024, 5, 22, 0)
    # sol_update/solar of ccpp-physics 8b1a0085, gfortran -O2 -fdefault-real-8, 2024-05-22 00Z
    assert st.solcon == 1328.4976637647972
    assert st.sdec == 0.34926146502792443
    assert st.cdec == 0.937025308647823
    assert st.slag == 0.014304749335126564
    assert st.nstp == 10


@pytest.mark.skipif(FIX is None, reason='set WOOF_GFS_FIX_DIR to the GFS fix files')
def test_co2_and_tables():
    m, glb = gri.co2_month_map(FIX, 2024, 5)
    assert glb == 423.80 * 1.0e-6 and m.shape == (12, 24)
    t = gri.gocart_tables(FIX)
    assert t['nv_aod'] == 9
    assert np.all(t['ssarhd'][:14] <= 1.0 + 1e-12) and np.all(t['extrhi'] > 0)


@pytest.mark.skipif(FIX is None, reason='set WOOF_GFS_FIX_DIR to the GFS fix files')
def test_card_strict_and_fast_agree():
    cp = pytest.importorskip('cupy')
    rng = np.random.default_rng(3)
    n, nlev = 64, 20
    lat = np.deg2rad(rng.uniform(-89, 89, n)); lon = np.deg2rad(rng.uniform(0, 359.9, n))
    p_lev = np.empty((n, nlev + 1)); p_lev[:, 0] = 100000.0
    for k in range(nlev):
        p_lev[:, k + 1] = p_lev[:, k] * 0.82
    p_lay = np.sqrt(p_lev[:, :-1] * p_lev[:, 1:])
    tv = np.full((n, nlev), 250.0); rh = np.clip(rng.uniform(0, 1, (n, nlev)), 0, 1)
    out = {}
    for fast in (False, True):
        g = gri.GfsRadiationInputs(lat, lon, FIX, fast=fast)
        aer = g.aerosol_mixing_ratios(cp.asarray(p_lay), 2024, 5, 22, 0)
        o = g.aerosol_optics(aer, cp.asarray(p_lev), cp.asarray(p_lay), cp.asarray(tv), cp.asarray(rh))
        out[fast] = o['aerodp'].get()
    assert np.all(out[False][:, 0] > 0)
    np.testing.assert_allclose(out[True], out[False], rtol=1e-4, atol=1e-7)
