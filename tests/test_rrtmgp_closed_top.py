"""RTE+RRTMGP longwave closes the column above a high model top (gpuwm 3.0.8).

THE BREAKAGE THESE PREVENT: under a top above about 43 km (p_top below 200 Pa) WRF's ``nint(p_top/400)`` gives no
4-hPa buffer layer, and the longwave column ended at the model lid with nothing above it.  The top model layer then
cooled to space as if no air lay above it: on the 20 km, 127-level, 45 km-top global hex run (``tempo_edmf``, GFS
2026-11-25 12Z) its global-mean longwave heating at the start was -32.6 K/day against -10.4 with the column closed,
and the top level cooled about 1 K an hour for 24 hours.  WRF's own wrapper always ends at 0 Pa
(``rrtmg_legacy_prep.py``); the shortwave side here already appended its one closing layer.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.rrtmgp import (RRTMGP_TOA_PRESSURE_PA, _extend_above_model_profile,
                               rrtmgp_above_model_layer_counts)


@pytest.mark.parametrize("p_top", (139.2, 78.3, 199.0, 10.0, 2.02))
def test_longwave_closes_a_high_top_with_one_layer(p_top):
    lw, sw = rrtmgp_above_model_layer_counts(p_top)
    assert (lw, sw) == (1, 1)


@pytest.mark.parametrize("p_top,expected", ((200.0, 1), (1100.0, 3), (5000.0, 13), (10000.0, 25), (2.0, 0)))
def test_wrf_ladder_is_unchanged_where_it_has_a_layer(p_top, expected):
    # 2.0 Pa: half the top is below the coefficient floor, so neither side can represent a layer.
    assert rrtmgp_above_model_layer_counts(p_top)[0] == expected


def _standard_column(nlay, dz=550.0):
    """US Standard Atmosphere 1976 temperature on uniform layers; hydrostatic pressure.  Bottom first."""
    zi = np.arange(nlay + 1) * dz
    breaks = [(0, 288.15, -6.5e-3), (11e3, None, 0.0), (20e3, None, 1e-3), (32e3, None, 2.8e-3), (47e3, None, 0.0),
              (51e3, None, -2.8e-3), (71e3, None, -2.0e-3)]

    def temperature(z):
        t0 = 288.15
        out = np.empty_like(z)
        for i, (zb, _, lapse) in enumerate(breaks):
            ztop = breaks[i + 1][0] if i + 1 < len(breaks) else 1e9
            sel = (z >= zb) & (z < ztop)
            out[sel] = t0 + lapse * (z[sel] - zb)
            t0 = t0 + lapse * (ztop - zb)
        return out

    tlev = temperature(zi)
    lnp = np.empty(nlay + 1)
    lnp[0] = np.log(101325.0)
    for k in range(nlay):
        tm = 0.5 * (tlev[k] + tlev[k + 1])
        lnp[k + 1] = lnp[k] - 9.80665 * dz / (287.04 * tm)
    plev = np.exp(lnp)
    play = np.sqrt(plev[:-1] * plev[1:])
    tlay = temperature(0.5 * (zi[:-1] + zi[1:]))
    return play, plev, tlay, tlev


def test_closing_layer_reaches_the_floor_with_positive_thickness():
    play, plev, tlay, tlev = _standard_column(82)
    ncol = 3
    tile = lambda a: np.tile(a.astype(np.float32), (ncol, 1))
    qv = np.full((ncol, 82), 3.0e-6, np.float32)
    top = float(np.float32(plev[-1]))
    assert 100.0 < top < 200.0
    lw = _extend_above_model_profile(tile(play), tile(plev), tile(tlay), tile(tlev), qv, p_top=top, kind="lw",
                                     pressure_floor=RRTMGP_TOA_PRESSURE_PA, xp=np)
    assert lw.upper_nlay == 1
    assert np.all(lw.plev[:, -1] == np.float32(RRTMGP_TOA_PRESSURE_PA))
    assert np.all(np.diff(lw.plev, axis=1) < 0)
    np.testing.assert_allclose(lw.play[:, -1], 0.5 * (top + RRTMGP_TOA_PRESSURE_PA), rtol=1e-6)
    assert np.all(np.isfinite(lw.tlev)) and np.all((lw.tlev[:, -1] > 150) & (lw.tlev[:, -1] < 320))


def _heating(cp, nlay_keep, deep_nlay=120):
    """Clear-sky LW heating (K/day) of a standard column cut at ``nlay_keep`` layers, through the adapter.

    ``cp`` is cupy, imported by the card test itself so that only that test is marked ``gpu`` (tests/conftest.py
    marks a whole module when a helper imports cupy, which deselected the CPU cases here from stage 1).
    """
    from woof.core.rrtmgp import RRTMGPRadiation
    play, plev, tlay, tlev = _standard_column(deep_nlay)
    play, plev, tlay = play[:nlay_keep], plev[:nlay_keep + 1], tlay[:nlay_keep]
    ncol = 4
    col = lambda a: cp.asarray(np.tile(a[:, None], (1, ncol)).astype(np.float32)).reshape(a.size, 1, ncol)
    exner = (play / 1.0e5) ** (287.04 / 1004.5)
    zeros = cp.zeros((nlay_keep, 1, ncol), cp.float32)
    atmosphere = {"pressure": col(play), "p_interface": col(plev), "temperature": col(tlay), "exner": col(exner),
                  "qv": col(np.full(nlay_keep, 3.0e-6)), "qc": zeros, "qi": zeros}
    fields = {"tsk": cp.full((1, ncol), 288.0, cp.float32), "albedo": cp.full((1, ncol), 0.15, cp.float32),
              "emiss": cp.full((1, ncol), 0.98, cp.float32)}
    state = SimpleNamespace(p_top=float(np.float32(plev[-1])), elapsed_seconds=0.0, qc=None, qr=None, qi=None,
                            qs=None, physics=None)
    cfg = SimpleNamespace(mp_physics=1, radt=15.0, radt_minutes=15.0, dt=100.0, time_step=100.0, bl_pbl_physics=0,
                          icloud_bl=0, wrf_rrtmg_compatibility="none")
    lat = np.full((1, ncol), 0.0, np.float32)
    lon = np.linspace(0.0, 270.0, ncol, dtype=np.float32).reshape(1, ncol)
    rad = RRTMGPRadiation(start_time=datetime(2026, 11, 25, 12), latitude_deg=lat, longitude_deg=lon)
    result = rad(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    return cp.asnumpy(result.rthratenlw)[:, 0, :].mean(axis=1) * exner * 86400.0, plev[-1]


@pytest.mark.gpu
def test_top_layer_longwave_does_not_depend_on_the_lid():
    """The layer under a 45 km lid heats as the same layer does inside a 66 km column.

    With the lid open (the defect) the cut column's top layer cooled about 20 K/day more than the same layer with
    air above it; closed, the two agree within the closing layer's climatological temperature.
    """
    pytest.importorskip("cupy")
    import cupy as cp
    deep, deep_top = _heating(cp, 120)
    cut, cut_top = _heating(cp, 82)
    assert deep_top < 10.0 and 100.0 < cut_top < 200.0
    k = 81
    assert abs(cut[k] - deep[k]) < 3.0, (cut[k], deep[k])
    # Below it the one closing layer (standing for everything from 45 km up) leaves under 2 K/day.
    assert np.all(np.abs(cut[70:81] - deep[70:81]) < 2.5), (cut[70:81], deep[70:81])
