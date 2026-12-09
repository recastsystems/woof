"""--coupled-ocean-start-currents geostrophic (0.7.6, experimental, off by default): the coupled ocean's start
currents balanced from the start's own sea level when the start file carries none. CPU only, no ocean package."""
import json
import types

import numpy as np
import pytest

from woof.hex import ocean_coupled
from woof.hex.ocean_start_currents import GRAVITY, OMEGA, apply_to_start, geostrophic_currents

R = 6.371e6


def _grid(nz=5):
    lat = np.arange(-59.5, 60.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    lat2 = np.broadcast_to(lat[:, None], (lat.size, lon.size)).copy()
    lon2 = np.broadcast_to(lon[None, :], lat2.shape).copy()
    dxu = R * np.cos(np.deg2rad(lat2)) * np.deg2rad(1.0)
    dyv = np.full(lat2.shape, R * np.deg2rad(1.0))
    wet = np.ones(lat2.shape, dtype=bool)
    z = np.array([5.0, 15.0, 50.0, 500.0, 3000.0])[:nz]
    m3 = np.ones((nz,) + lat2.shape, dtype=bool)
    return types.SimpleNamespace(lat_t2=lat2, lon_t2=lon2, dxu=dxu, dyv=dyv, wet=wet, z_t_nom=z,
                                 umask=m3, vmask=m3.copy())


def _bump(g, lat0, lon0=180.0, amp=0.5, r_deg=4.0):
    d2 = (g.lat_t2 - lat0) ** 2 + ((g.lon_t2 - lon0) * np.cos(np.deg2rad(lat0))) ** 2
    return amp * np.exp(-d2 / r_deg ** 2)


def _at(g, lat, lon):
    return int(np.argmin(np.abs(g.lat_t2[:, 0] - lat))), int(np.argmin(np.abs(g.lon_t2[0] - lon)))


@pytest.mark.parametrize("lat0", [30.5, -30.5])
def test_sea_level_bump_turns_anticyclonically_with_geostrophic_speed(lat0):
    g = _grid()
    eta = _bump(g, lat0)
    u, v = geostrophic_currents(eta, g.wet, g.lat_t2, g.dxu, g.dyv, g.z_t_nom, g.umask, g.vmask)
    hemi = np.sign(lat0)
    # east of the high the flow runs south in the north (clockwise), north in the south (anticlockwise)
    j, i = _at(g, lat0, 184.5)
    assert np.sign(v[0, j, i]) == -hemi
    # north of the high it runs east in the north, west in the south
    j, i = _at(g, lat0 + 4.0, 180.5)
    assert np.sign(u[0, j, i]) == hemi
    # its speed is g/f |grad eta| at the face (v on the north face of T(j, i) at the T longitude)
    j, i = _at(g, lat0, 184.5)
    deta_dx = (eta[j, i + 1] - eta[j, i - 1]) / (2.0 * g.dxu[j, i])
    f = 2.0 * OMEGA * np.sin(np.deg2rad(g.lat_t2[j, i]))
    expect = GRAVITY / f * deta_dx
    vt = 0.5 * (v[0, j, i] + v[0, j - 1, i])
    assert abs(vt - expect) / abs(expect) < 0.05
    assert 0.05 < abs(vt) < 1.0
    # it decays with depth and never exceeds the cap
    assert abs(v[3, j, i]) < abs(v[0, j, i])
    assert np.abs(np.hypot(u, v)).max() <= 2.5 + 1e-6


def test_flat_sea_level_and_the_equator_give_no_current():
    g = _grid()
    u, v = geostrophic_currents(np.zeros(g.wet.shape), g.wet, g.lat_t2, g.dxu, g.dyv, g.z_t_nom, g.umask, g.vmask)
    assert not u.any() and not v.any()
    u, v = geostrophic_currents(_bump(g, 0.5), g.wet, g.lat_t2, g.dxu, g.dyv, g.z_t_nom, g.umask, g.vmask)
    j0, j1 = _at(g, -4.5, 0)[0], _at(g, 4.5, 0)[0]
    assert not u[:, j0:j1 + 1].any() and not v[:, j0:j1].any()


def _stepper(g, eta, u=None, v=None):
    shape = (g.z_t_nom.size,) + g.wet.shape
    arrays = {"eta": eta, "u": np.zeros(shape, np.float32) if u is None else u,
              "v": np.zeros(shape, np.float32) if v is None else v}
    return types.SimpleNamespace(grid=g, init=types.SimpleNamespace(arrays=arrays))


def test_default_off_leaves_the_start_byte_identical():
    g = _grid()
    st = _stepper(g, _bump(g, 30.5))
    before = {k: a.tobytes() for k, a in st.init.arrays.items()}
    assert ocean_coupled.balance_start_currents(st, ocean_coupled.options(_env(g))) is None
    assert {k: a.tobytes() for k, a in st.init.arrays.items()} == before


def test_geostrophic_option_sets_the_start_currents_and_keeps_a_start_that_has_its_own():
    g = _grid()
    st = _stepper(g, _bump(g, 30.5))
    got = ocean_coupled.balance_start_currents(st, ocean_coupled.options(_env(g, start_currents="geostrophic")))
    assert got["start_currents"] == "geostrophic" and got["surface_max_m_s"] > 0.05
    assert np.abs(st.init.arrays["v"][0]).max() > 0.05
    own = np.full((g.z_t_nom.size,) + g.wet.shape, 0.1, np.float32)
    st = _stepper(g, _bump(g, 30.5), u=own.copy(), v=own.copy())
    got = apply_to_start(st, "geostrophic")
    assert "own" in got["start_currents"]
    assert st.init.arrays["u"].tobytes() == own.tobytes()


def _env(g, **extra):
    import tempfile
    d = tempfile.mkdtemp()
    paths = {}
    for k in ("grid", "init"):
        p = f"{d}/{k}.npz"
        open(p, "wb").close()
        paths[k] = p
    return {ocean_coupled.ENV: json.dumps({**paths, **extra})}


def test_option_parsing_default_none_and_refusal():
    g = _grid()
    assert ocean_coupled.options(_env(g))["start_currents"] == "none"
    with pytest.raises(ocean_coupled.CoupledOceanRefusal, match="start-currents"):
        ocean_coupled.options(_env(g, start_currents="rtofs"))


def test_door_flag_reaches_the_coupler_options(tmp_path, monkeypatch):
    from woof.hex import ocean_pwp
    import argparse
    for k in ("grid", "init"):
        (tmp_path / f"{k}.npz").write_bytes(b"")
    args = argparse.Namespace(ocean_mode="coupled", coupled_ocean_grid=tmp_path / "grid.npz",
                              coupled_ocean_init=tmp_path / "init.npz", coupled_ocean_start_currents="geostrophic")
    import os
    with ocean_pwp.forecast_environment(args):
        assert json.loads(os.environ[ocean_coupled.ENV])["start_currents"] == "geostrophic"
