"""Every microphysics adapter hands its scheme dry theta, whatever theta the run carries.

WHAT BREAKAGE THIS PREVENTS (gate law): under ``use_theta_m = 1`` the prognostic theta is theta * (1 + Rv/Rd * qv).
CAMMGMP (mp_physics = 11), Morrison with aerosols (40) and NTU (56) were given that sum as dry theta while ``save_pre_mp_theta`` kept the dry one
as "before", so ``moist_physics_finish`` added the whole vapour factor as microphysics heating on every step: the lowest
level of a cloud-free 3 km CAMMGMP start warmed 3.5 K in its first minute.
"""
import importlib.util
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

NZ, NY, NX = 3, 1, 2


class _State(SimpleNamespace):
    """A state of host arrays with the thermal protocol of DomainState; a field nobody named is zero."""

    def __getattr__(self, name):
        if name.startswith("__") or name in ("physics",):
            raise AttributeError(name)
        value = np.zeros((NZ, NY, NX), np.float32)
        setattr(self, name, value)
        return value

    def scratch(self, shape, name):
        return self.slots.setdefault(name, np.zeros(shape, np.float32))

    def total_theta(self):
        full = self.thb[:, None, None] + self.thp
        if self.use_theta_m:
            full = full / (np.float32(1.0) + np.float32(461.6 / 287.0) * self.qv)
        return full


def _state(moist_theta):
    qv = np.array([.001, .01, .005, .02, .003, .015], np.float32).reshape(NZ, NY, NX)
    dry = np.array([299., 302., 306., 308., 310., 315.], np.float32).reshape(NZ, NY, NX)
    carried = dry * (np.float32(1.0) + np.float32(461.6 / 287.0) * qv) if moist_theta else dry
    thb = np.full(NZ, 290., np.float32)
    return _State(slots={}, qv=qv, use_theta_m=moist_theta, thb=thb, thp=carried - thb[:, None, None],
                  p=np.full((NZ, NY, NX), 90000., np.float32), alt=np.ones((NZ, NY, NX), np.float32),
                  phb=np.arange(NZ + 1, dtype=np.float32) * np.float32(981.0),
                  php=np.zeros((NZ + 1, NY, NX), np.float32), ht=np.zeros((NY, NX), np.float32),
                  w=np.zeros((NZ + 1, NY, NX), np.float32), elapsed_seconds=0.0, domain_start_offset=0.0)


@pytest.fixture
def host_cupy(monkeypatch):
    # Not importorskip("cupy"): the card rule of conftest.py reads that as a module that needs a device, and every case
    # of this file, the ones on host arrays too, left the processor suite without a word.
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("cupy is not installed")
    from woof.core import microphysics
    handed = []
    monkeypatch.setattr(microphysics, "save_pre_mp_theta", lambda state: None)
    monkeypatch.setattr(microphysics, "moist_physics_finish", lambda state, cfg, theta, dt: handed.append(theta.copy()))
    return handed


@pytest.mark.parametrize("moist_theta", [0, 1])
def test_cammgmp_is_given_dry_theta(monkeypatch, host_cupy, moist_theta):
    from woof.core import cam5_runtime, cammgmp, morrison
    state = _state(moist_theta)
    expected = state.total_theta().copy()
    faces = np.zeros((NZ + 1, NY, NX), np.float32)
    fields = {name: faces for name in ("cam_p_hyd", "cam_t_phy", "cam_p8w", "cam_kvh", "icwmrsh", "icwmrdp", "shfrc3d",
                                       "cmfmc", "cmfmc2", "xland", "snowh", "uw_kvh", "tke_pbl")}
    state.physics = SimpleNamespace(fields=fields)
    seen = []
    monkeypatch.setattr(cammgmp, "cp", np, raising=False)
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(morrison, "launch_exner", lambda p, pi: pi.fill(1.0))
    monkeypatch.setattr(cam5_runtime, "tke_on_faces", lambda driver, cfg: faces)
    monkeypatch.setattr(cam5_runtime, "workspace", lambda driver: None)
    monkeypatch.setattr(cammgmp, "cammgmp_step", lambda inputs, inout, **kw: seen.append(inout["th"].copy()))
    cfg = SimpleNamespace(mp_physics=11, bl_pbl_physics=5, cu_physics=0, shcu_physics=0, dt=15.0, nz=NZ,
                          accum_mode=1.0, aitken_mode=1.0, coarse_mode=1.0, use_theta_m=moist_theta)
    cammgmp.apply(state, cfg, 15.0)
    np.testing.assert_array_equal(seen[0], expected)
    np.testing.assert_array_equal(host_cupy[0], expected)


@pytest.mark.parametrize("moist_theta", [0, 1])
def test_ntu_and_its_reflectivity_are_given_dry_theta(monkeypatch, host_cupy, moist_theta):
    from woof.core import ntu
    state = _state(moist_theta)
    expected = state.total_theta().copy()
    monkeypatch.setitem(sys.modules, "cupy", np)
    seen = []
    monkeypatch.setattr(ntu, "launch", lambda fields, *a, **kw: seen.append(fields["theta"].copy()))
    monkeypatch.setattr(ntu, "version_of", lambda cfg: "default")
    ntu.apply(state, SimpleNamespace(mp_physics=56, use_theta_m=moist_theta), 15.0)
    np.testing.assert_array_equal(seen[0], expected)
    np.testing.assert_array_equal(host_cupy[0], expected)

    class Stop(Exception):
        pass

    def table(arrays):
        seen.append(state.slots["ntu_theta"].copy())
        raise Stop
    monkeypatch.setattr(ntu, "_ptr_table", table)
    state.slots["ntu_theta"][...] = 0.0
    with pytest.raises(Stop):
        ntu.reflectivity(state)
    np.testing.assert_array_equal(seen[1], expected)


def _selectors():
    """Every microphysics option of the registry, by its WRF selector."""
    from woof.physics_registry import component_options
    found = {int(match) for name in component_options("microphysics")
             for match in re.findall(r"mp(\d+)", name)}
    return sorted(found)


def test_the_list_is_the_registrys_and_holds_the_schemes_that_were_wrong():
    assert {1, 8, 11, 28, 40, 56} <= set(_selectors()) and len(_selectors()) > 20


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mp", [mp for mp in _selectors() if mp != 11])
def test_a_clear_column_is_not_heated_under_moist_theta(mp):
    """Twenty steps of a cloud-free, unsaturated column: theta, vapour and the heating rate stay put."""
    import cupy as cp
    from woof.core import constants as c, microphysics
    from test_mp_spec_zone_ring import _square_moist_state
    from woof.core.physics import initialize_physics
    state, cfg = _square_moist_state(ny=4, nx=5, nz=12, mp=mp, dt=12, specified=False)
    try:
        initialize_physics(state, cfg)
    except FileNotFoundError as exc:
        pytest.skip(f"mp_physics = {mp} needs a table this machine does not hold: {exc}")
    for name in ("qc", "qr", "qi", "qs", "qg", "qh", "qi2", "qi3", "qnc", "qnr", "nc", "nr", "ni", "ns", "ng", "nh"):
        value = getattr(state, name, None)
        if value is not None:
            value.fill(0)
    state.qv.fill(np.float32(0.001))
    state.p.fill(np.float32(90000))
    state.use_theta_m = 1
    full = cp.full(state.p.shape, np.float32(320)) * (np.float32(1) + np.float32(c.RVOVRD) * state.qv)
    state.thp[...] = full - state.thb[:, None, None]
    before = state.thp.copy()
    for _ in range(20):
        microphysics.apply(state, cfg, 12, refl_10cm_due=False)
    assert float(cp.max(cp.abs(state.thp - before))) < 0.01
    assert float(cp.max(cp.abs(state.h_diabatic))) < 1e-4
