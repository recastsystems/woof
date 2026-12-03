"""The GFS physics state for gfs_v17 (woof.core.gfs_state).

THE BREAKAGE THIS FILE PREVENTS: every GFS kernel ported for gfs_v17 reads moist mass fractions,
GFS temperatures and pressures from this state and writes the "new state" back.  A conversion that
does not invert exactly would hand the dycore a tendency from a group that changed nothing, and a
wrong tracer index would hand one species' tendency to another.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")


def _atmosphere(nz=55, ncol=64, seed=3):
    rng = np.random.default_rng(seed)
    z = np.cumsum(np.full((nz + 1, ncol), 400.0), axis=0) - 400.0
    p_i = 1.0e5 * np.exp(-z / 8000.0)
    p = 0.5 * (p_i[:-1] + p_i[1:])
    exner = (p / 1.0e5) ** (287.0 / 1003.5)
    theta = 290.0 + 0.004 * 0.5 * (z[:-1] + z[1:]) + rng.normal(0, 0.5, (nz, ncol))
    a = {"temperature": theta * exner, "theta": theta, "exner": exner, "pressure": p,
         "p_interface": p_i, "z_interface": z,
         "u": rng.normal(5, 3, (nz, ncol)), "v": rng.normal(0, 3, (nz, ncol))}
    scalars = {"qv": 0.015 * np.exp(-0.5 * (z[:-1] + z[1:]) / 3000.0),
               "qc": np.abs(rng.normal(0, 1e-4, (nz, ncol))),
               "qi": np.abs(rng.normal(0, 1e-5, (nz, ncol))),
               "ni": np.abs(rng.normal(0, 1e5, (nz, ncol))),
               "tke_edmf": np.abs(rng.normal(0.3, 0.1, (nz, ncol)))}
    to = lambda x: cp.asarray(x, dtype=cp.float32)
    return {k: to(v) for k, v in a.items()}, {k: to(v) for k, v in scalars.items()}


@pytest.mark.gpu
@requires_gpu
def test_an_untouched_state_hands_the_dycore_zero():
    from woof.core import gfs_state

    atm, sc = _atmosphere()
    s = gfs_state.from_column_state(atm, sc)
    assert s.present == ("qv", "qc", "qi", "ni", "sgs_tke")
    for name, rate in gfs_state.tendencies(s, 360.0).items():
        assert float(cp.max(cp.abs(rate))) == 0.0, name


@pytest.mark.gpu
@requires_gpu
def test_moist_fractions_and_their_inverse():
    from woof.core import gfs_state

    atm, sc = _atmosphere()
    s = gfs_state.from_column_state(atm, sc)
    rv = sc["qv"].astype(cp.float64)
    q = s["physics_timestep_initial_tracer_concentration"]
    assert gfs_state.tracer_index("qv") == 1 and gfs_state.tracer_index("ni") == 7
    assert gfs_state.tracer_index("sgs_tke") == 9 and gfs_state.tracer_index("o3mr") == 10
    cp.testing.assert_allclose(q[0], rv / (1 + rv), rtol=1e-15)
    cp.testing.assert_allclose(q[3], sc["qi"].astype(cp.float64) / (1 + rv), rtol=1e-15)
    # TKE is not a mixing ratio and is not converted.
    cp.testing.assert_array_equal(q[8], sc["tke_edmf"].astype(cp.float64))
    # The specific humidity is tracer 1 itself (Fortran's qgrs(:,:,1) and gq0(:,:,1)), not a copy.
    assert s["physics_timestep_initial_specific_humidity"].data.ptr == q[0].data.ptr
    assert s["specific_humidity"].data.ptr == s["tracer_concentration"][0].data.ptr
    # ccpp-physics 8b1a0085 names: the current state (gt0, gq0) is air_temperature / tracer_concentration.
    assert s["air_temperature"].data.ptr != s["physics_timestep_initial_air_temperature"].data.ptr
    # A scheme that moistens by dq: the dycore receives the dry-mixing-ratio rate of the same change.
    dt = 360.0
    dq = cp.full_like(q[0], 1.0e-4)
    s["tracer_concentration"][0] += dq
    rates = gfs_state.tendencies(s, dt)
    q1 = q[0] + dq
    want = (q1 / (1 - q1) - rv) / dt
    cp.testing.assert_allclose(rates["dqv"], want, rtol=1e-9, atol=1e-18)
    # Condensate expressed per dry air changes with the vapour too (same moist mass fraction).
    want_qc = (q[1] / (1 - q1) - q[1] / (1 - q[0])) / dt
    cp.testing.assert_allclose(rates["dqc"], want_qc, rtol=1e-9, atol=1e-20)


@pytest.mark.gpu
@requires_gpu
def test_temperature_comes_back_as_theta_at_mpas_exner():
    from woof.core import gfs_state

    atm, sc = _atmosphere()
    s = gfs_state.from_column_state(atm, sc)
    gfs_state.apply(s, 360.0, ten_t=cp.full_like(s["air_temperature"], 1.0e-4),
                    ten_u=cp.full_like(s["x_wind"], -2.0e-4))
    rates = gfs_state.tendencies(s, 360.0)
    cp.testing.assert_allclose(rates["dtheta"], 1.0e-4 / atm["exner"].astype(cp.float64), rtol=1e-9)
    cp.testing.assert_allclose(rates["du"], -2.0e-4, rtol=1e-9)
    assert float(cp.max(cp.abs(rates["dv"]))) == 0.0
    # GFS's exner uses GFS's rd/cp, not MPAS's.
    p = s["air_pressure"]
    cp.testing.assert_allclose(s["dimensionless_exner_function"], (p / 1e5) ** (287.05 / 1004.6), rtol=1e-14)
    cp.testing.assert_allclose(s["air_pressure_difference_between_midlayers"],
                               s["air_pressure_at_interface"][:-1] - s["air_pressure_at_interface"][1:])


@pytest.mark.gpu
@requires_gpu
def test_geopotential_is_above_the_ground():
    """GFS's get_prs_fv3/get_phi_fv3 give phii(:,1) = 0: SA-TKE-EDMF, SAMF and the drag read phil/phii as heights
    above the surface.  MPAS's z_interface is above sea level (found by the end-to-end comparison: terrain*g, up to
    51,468 m2 s-2, at the surface of 1,113 of 2,048 real c55 columns)."""
    from woof.core import gfs_state

    atm, sc = _atmosphere()
    terrain = cp.linspace(0.0, 4000.0, atm["z_interface"].shape[1], dtype=cp.float32)
    atm["z_interface"] = atm["z_interface"] + terrain[None, :]
    s = gfs_state.from_column_state(atm, sc)
    phii = s["geopotential_at_interface"]
    assert float(cp.max(cp.abs(phii[0]))) == 0.0
    z = atm["z_interface"].astype(cp.float64)
    assert float(cp.max(cp.abs(phii - (z - z[0]) * gfs_state.CON_G))) == 0.0
    assert float(cp.max(cp.abs(s["height_above_mean_sea_level"] - z[0]))) == 0.0
    assert float(cp.max(cp.abs(s["geopotential"] - 0.5 * (phii[:-1] + phii[1:])))) == 0.0
