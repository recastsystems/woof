# SPDX-License-Identifier: Apache-2.0
"""The column hand-over of the coupled gfs_v17 step gives the words the forecast's host gives.

THE BREAKAGE THIS PREVENTS: the coupled step's hand-over (woof.core.gfs_state.from_column_state / tendencies)
and the forecast host's own (woof.core.gfs_v17_host.GfsV17Host._atmosphere / phase_one) are two pieces of code.
They differed in arithmetic: the host clamps the vapour of the moist conversion at zero and the hand-over did not,
and the host forms a species tendency as a product by one reciprocal where the hand-over divided twice.  A
derivative window stepped with the hand-over then did not step the forecast's own step: every tracer of a cell
with a negative vapour word started from another fraction, and tendencies differed in the last place before the
dynamics took them.

The card members put the same binary32 column state through both and compare every field word for word.  The
host member reads the two source texts, so a change of the host's arithmetic that the hand-over does not follow
fails without a card."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from woof.core import gfs_state as GS

SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr")
SAME_FIELDS = (
    "physics_timestep_initial_air_temperature", "air_temperature", "physics_timestep_initial_x_wind", "x_wind",
    "physics_timestep_initial_y_wind", "y_wind", "air_pressure", "air_pressure_at_interface",
    "dimensionless_exner_function", "dimensionless_exner_function_at_interface", "geopotential_at_interface",
    "geopotential", "lagrangian_tendency_of_air_pressure", "surface_air_pressure",
    "physics_timestep_initial_tracer_concentration", "tracer_concentration",
    "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer", "surface_dimensionless_exner_function",
    "ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer",
    "height_above_ground_at_lowest_model_layer",
)


def _columns(cp, nlev=12, ncol=96, seed=20240521):
    """A binary32 column state as the dynamics' preparation hands it, with negative vapour words in it."""
    rng = np.random.default_rng(seed)
    f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
    pi = np.sort(rng.uniform(2.0e3, 1.02e5, (nlev + 1, ncol)), axis=0)[::-1]
    p = 0.5 * (pi[:-1] + pi[1:])
    zi = np.cumsum(np.concatenate([rng.uniform(0.0, 3000.0, (1, ncol)), rng.uniform(40.0, 900.0, (nlev, ncol))]), 0)
    exner = (p / 1.0e5) ** (287.0 / 1004.5)
    theta = rng.uniform(280.0, 420.0, (nlev, ncol))
    species = {name: rng.uniform(0.0, 2.0e-3, (nlev, ncol)) for name in SPECIES}
    species["qv"] = rng.uniform(0.0, 2.0e-2, (nlev, ncol))
    dry = rng.random((nlev, ncol)) < 0.05
    species["qv"][dry] = -rng.uniform(1.0e-8, 2.0e-6, int(dry.sum()))
    species["qv"][0, :7] = -1.0e-6            # the lowest layer too
    species["ni"] *= 1.0e9
    species["nr"] *= 1.0e6
    species["tke_edmf"] = rng.uniform(0.0, 3.0, (nlev, ncol))
    assert (species["qv"] < 0.0).sum() > 20
    return {"u": f32(rng.normal(0.0, 15.0, (nlev, ncol))), "v": f32(rng.normal(0.0, 15.0, (nlev, ncol))),
            "theta": f32(theta), "pressure": f32(p), "pressure_interface": f32(pi), "z_interface": f32(zi),
            "w": f32(rng.normal(0.0, 0.3, (nlev + 1, ncol))), "rho_dry": f32(p / (287.0 * theta * exner)),
            "species": {name: f32(value) for name, value in species.items()}, "exner": f32(exner)}


def _host_pool(cp, nlev, ncol):
    f = {name: cp.full((nlev, ncol), cp.nan) for name in SAME_FIELDS}
    for name in ("air_pressure_at_interface", "dimensionless_exner_function_at_interface",
                 "geopotential_at_interface"):
        f[name] = cp.full((nlev + 1, ncol), cp.nan)
    for name in ("physics_timestep_initial_tracer_concentration", "tracer_concentration"):
        f[name] = cp.full((len(SPECIES), nlev, ncol), cp.nan)
    for name in ("surface_air_pressure", "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer",
                 "surface_dimensionless_exner_function", "height_above_ground_at_lowest_model_layer",
                 "ratio_of_exner_function_between_midlayer_and_interface_at_lowest_model_layer"):
        f[name] = cp.full((ncol,), cp.nan)
    return f


def _both(cp):
    from woof.core.gfs_v17_host import GfsV17Host
    x = _columns(cp)
    nlev, ncol = x["theta"].shape
    host = GfsV17Host.__new__(GfsV17Host)
    host.cp, host.f = cp, _host_pool(cp, nlev, ncol)
    host._atmosphere(**x)
    atmosphere = {"temperature": x["theta"].astype(cp.float64) * x["exner"].astype(cp.float64), "u": x["u"],
                  "v": x["v"], "pressure": x["pressure"], "p_interface": x["pressure_interface"],
                  "z_interface": x["z_interface"], "exner": x["exner"], "w": x["w"], "rho_dry": x["rho_dry"]}
    return host, GS.from_column_state(atmosphere, x["species"], dtype=cp.float64)


@pytest.mark.gpu
def test_the_hand_over_gives_the_hosts_step_start_words():
    cp = pytest.importorskip("cupy")
    host, state = _both(cp)
    assert state.present == GS.TRACERS
    for name in SAME_FIELDS:
        want, got = cp.asnumpy(host.f[name]), cp.asnumpy(state.fields[name])
        assert want.shape == got.shape and np.isfinite(want).all(), name
        assert np.array_equal(want, got), (name, int(np.count_nonzero(want != got)), want.size)
    assert np.array_equal(cp.asnumpy(host._exner_mpas), cp.asnumpy(state.fields["_mpas_exner"]))


@pytest.mark.gpu
def test_the_tendencies_handed_back_are_the_hosts_words():
    cp = pytest.importorskip("cupy")
    host, state = _both(cp)
    rng = np.random.default_rng(7)
    f, dt = state.fields, 360.0
    shape = f["air_temperature"].shape
    f["air_temperature"] += cp.asarray(rng.normal(0.0, 2.0, shape))
    f["x_wind"] += cp.asarray(rng.normal(0.0, 1.0, shape))
    f["y_wind"] += cp.asarray(rng.normal(0.0, 1.0, shape))
    f["tracer_concentration"] *= cp.asarray(rng.uniform(0.5, 1.5, f["tracer_concentration"].shape))
    got = GS.tendencies(state, dt)
    # GfsV17Host.phase_one's own lines after the group ran (the member below holds the two texts together)
    rdt = 1.0 / dt
    want = {"dtheta": (f["air_temperature"] - f["physics_timestep_initial_air_temperature"]) / host._exner_mpas * rdt,
            "du": (f["x_wind"] - f["physics_timestep_initial_x_wind"]) * rdt,
            "dv": (f["y_wind"] - f["physics_timestep_initial_y_wind"]) * rdt}
    q0, q1 = f["physics_timestep_initial_tracer_concentration"], f["tracer_concentration"]
    inv1 = 1.0 / (1.0 - q1[0])
    inv0 = 1.0 / (1.0 - q0[0])
    for n, name in enumerate(SPECIES):
        key = "d" + GS.TRACERS[n]
        want[key] = (q1[n] - q0[n]) * rdt if name == "tke_edmf" else (q1[n] * inv1 - q0[n] * inv0) * rdt
    assert sorted(got) == sorted(want)
    for key in want:
        a, b = cp.asnumpy(want[key]), cp.asnumpy(got[key])
        assert np.array_equal(a, b), (key, int(np.count_nonzero(a != b)), a.size)
        assert np.array_equal(a.astype(np.float32), b.astype(np.float32)), key   # as the dynamics takes them


def test_the_two_source_texts_hold_the_same_arithmetic():
    from woof.core import gfs_v17_host as H
    host_in = inspect.getsource(H.GfsV17Host._atmosphere)
    host_out = inspect.getsource(H.GfsV17Host.phase_one)
    mine_in = inspect.getsource(GS.from_column_state)
    mine_out = inspect.getsource(GS.tendencies)
    # the vapour of the moist conversion is clamped at zero in both
    assert 'rv = cp.maximum(cp.asarray(species["qv"], d), 0.0)' in host_in
    assert "rv = cp.maximum(_cols(src, dtype), dtype(0.0))" in mine_in
    # a species tendency is a product by one reciprocal in both
    assert "inv1 = 1.0 / (1.0 - q1[0])" in host_out and "inv0 = 1.0 / (1.0 - q0[0])" in host_out
    assert "(q1[n] * inv1 - q0[n] * inv0) * rdt" in host_out
    assert "inv1 = one / (one - q1[0])" in mine_out and "inv0 = one / (one - q0[0])" in mine_out
    assert "(q1[n] * inv1 - q0[n] * inv0) * rdt" in mine_out
    assert "/ (one - q0[0])\n            r1" not in mine_out
