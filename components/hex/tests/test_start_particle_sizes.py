"""RP16: the first radiation call reads the start state's own particle sizes; exact mode keeps native's zeros."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import radshared_v842, thompson_start_sizes as sizes


def snow_radius(qs, qv, t, p):
    """Half the ratio of the third to the second moment of the snow size spectrum of Field et al. (2005, QJRMS 131),
    their table 2: log10 a(n,Tc) and b(n,Tc) give the n-th moment from the second; mass is 0.069 D**2 (Thompson 2008)."""
    a = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285, 0.31255, 0.000204, 0.003199, 0.0, -0.015952)
    b = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141, 0.060366, 0.000079, 0.000594, 0.0, -0.003577)
    tc, n = np.minimum(-0.1, t - 273.15), 3.0
    terms = (1.0, tc, n, tc * n, tc**2, n**2, tc**2 * n, tc * n**2, tc**3, n**3)
    second = qs * 0.622 * p / (287.04 * t * (qv + 0.622)) / 0.069
    third = 10.0 ** sum(x * y for x, y in zip(a, terms)) * second ** sum(x * y for x, y in zip(b, terms))
    return np.minimum(0.5 * third / second, 999e-6)     # the driver's upper limit


def start_state(cp):
    nz, width = 6, 5
    t = np.repeat(np.array([285, 268, 255, 243, 232, 220], np.float32)[:, None], width, 1)
    p = np.repeat(np.array([95e3, 75e3, 60e3, 48e3, 38e3, 28e3], np.float32)[:, None], width, 1)
    state = dict(t=t, p=p, qv=np.full((nz, width), 1e-3, np.float32), qc=np.zeros((nz, width), np.float32),
                 qi=np.zeros((nz, width), np.float32), qs=np.zeros((nz, width), np.float32),
                 ni=np.zeros((nz, width), np.float32))
    state["qs"][1:, 1], state["qs"][1:, 2], state["qc"][0, 2] = 5e-5, 1e-3, 3e-4
    state["qi"][4:, 3], state["ni"][4:, 3] = 2e-5, 5e4
    return {name: cp.asarray(value) for name, value in state.items()}


def test_the_default_suite_applies_it_and_exact_mode_does_not():
    from woof.hex.mpasphys import driver_v842 as driver
    assert "RP16" in driver.CORRECTIONS_V842
    for scheme in ("cld_incidence", "cld_fraction", "cld_fraction_thompson"):
        assert "RP16" in driver.table_declarations("cloudiness", scheme, driver.Backend.HEX_CUDA)
        assert "RP16" not in driver.table_declarations("cloudiness", scheme, driver.Backend.NATIVE_CPU)
    namelist = "&physics\nconfig_physics_suite='convection_permitting'\nconfig_microp_re=true\n/"
    applied = {mode: driver.resolve_namelist(namelist, physics_mode=mode, default_backend="hex-cuda").corrections
               for mode in ("correct", "exact")}
    assert "RP16" in applied["correct"] and "RP16" not in applied["exact"]


@pytest.mark.parametrize("corrections,step,bound", [(("RP16",), 1, True), ((), 1, False), (("RP16",), 2, False)],
                         ids=["first-call", "exact", "later-step"])
def test_only_the_first_call_of_a_corrected_run_is_bound(corrections, step, bound):
    class Provider(dict):
        session = SimpleNamespace(layout=SimpleNamespace(indices={("state", "index_ni"): 1, ("state", "index_nc"): 2}))
        thompson_v842_resources = {"device_math_source": "x"}
    field = np.zeros((6, 5), np.float32)
    provider = Provider(state={"scalars": np.zeros((2, 6, 5), np.float32)},
                        diag_physics=dict(nt_c=field[0], re_cloud=field, re_ice=field, re_snow=field))
    call = SimpleNamespace(corrections=frozenset(corrections), itimestep=step,
                           options={"config_microp_scheme": "mp_thompson", "config_microp_re": True})
    assert (sizes.bind(provider, call) is not None) is bound


@pytest.mark.gpu
def test_the_sizes_are_the_schemes_and_the_first_radiation_call_gets_them():
    cp = pytest.importorskip("cupy")
    from woof.hex.mpasphys.thompson_refl_start_v842 import device_math_source
    state = start_state(cp)
    prepared = {**state, "pres": state["p"], "pres_hyd": state["p"], "rho": state["p"] / (287.0 * state["t"])}
    diag = {name: cp.zeros((6, 5), cp.float32) for name in (*sizes.RADII, "cldfrac")}
    pools = dict(prepared=prepared, nCellsSolve=4, mesh={"meshDensity": cp.ones(5, cp.float32)},
                 sfc_input={"xland": cp.ones(5, cp.float32)}, diag_physics=diag, config_len_disp=3000.0, f_qc=True,
                 f_qi=True, start_sizes=dict(ni=state["ni"], nc=None, ntc=cp.full(5, 1e8, cp.float32),
                                             radii={name: diag[name] for name in sizes.RADII},
                                             device_math_source=device_math_source()))
    radshared_v842.cloudiness_slot(SimpleNamespace(pools=pools, scheme="cld_fraction", options={}, itimestep=1))
    host = {name: cp.asnumpy(value) for name, value in state.items()}
    got = {name: cp.asnumpy(diag[name])[:6] for name in sizes.RADII}
    wanted = snow_radius(host["qs"][1:, 1:3], host["qv"][1:, 1:3], host["t"][1:, 1:3], host["p"][1:, 1:3])
    np.testing.assert_allclose(got["re_snow"][1:, 1:3], wanted, rtol=2e-3)
    assert got["re_snow"][1:, 1:3].min() > 4e-5                       # not the 10 micron floor
    assert 5e-6 < got["re_cloud"][0, 2] < 2e-5 and 1e-5 < got["re_ice"][4:, 3].min() < 1.25e-4
    np.testing.assert_allclose(got["re_snow"][:, 0], 9.99e-6)         # no snow: the scheme's own background
    assert not got["re_snow"][:, 4].any()                             # halo cells are not this slot's
    # A restart or a moved region brings its sizes: they stay.
    before = {name: diag[name].copy() for name in sizes.RADII}
    pools["prepared"] = {**prepared, "qs": prepared["qs"] * 0}
    radshared_v842.cloudiness_slot(SimpleNamespace(pools=pools, scheme="cld_fraction", options={}, itimestep=1))
    assert all(bool((diag[name] == before[name]).all()) for name in sizes.RADII)
