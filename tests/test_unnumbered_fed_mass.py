"""P3 and ISHMAEL get the number of the mass they are handed alone.

No convection scheme returns a number beside the ice, cloud water and rain it
detrains, and an analysis without numbers starts them at zero.  P3 then holds
every such particle at the largest its table has, 48.8 mg of ice: on the
6 May 2024 storms (woof hex, 3 km, Grell-Freitas) 83 percent of the ice
cells after 30 minutes, under 25 to 30 dBZ of echo that was not there.
:mod:`woof.core.fed_numbers` gives such mass the number the engine's cold
starts give it.  The column cases run the schemes themselves, through the
column seam woof hex calls.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.core import constants as c
from woof.core import fed_numbers
from woof.core.thompson_entry import (make_droplet_number, make_ice_number,
                                       make_rain_number)

DT = 18.0
NZ = 40
MASSES = ("qi", "qr", "qc")
FEEDS = {"qi": "rqicuten", "qr": "rqrcuten", "qc": "rqccuten"}
NUMBERS = {"qi": "ni", "qr": "nr", "qc": "nc"}


def _cfg(mp=50, on=True, **more):
    return SimpleNamespace(mp_physics=mp, cu_physics=3,
                           hydrometeor_handover_numbers=on,
                           use_theta_m=0, **more)


def _column(columns=4):
    """A moist column of the Plains: 300 K at the ground, 212 K aloft."""
    edges = np.linspace(0.0, 18000.0, NZ + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    temp = np.maximum(300.0 - 6.8e-3 * mid, 212.0)
    depth = 9.81 / 287.0 / temp * np.diff(edges)
    p = 1.0e5 * np.exp(-np.cumsum(depth) + 0.5 * depth)
    over_ice = 611.2 * np.exp(21.87 * (temp - 273.16) / (temp - 7.66))
    vapour = 0.622 * over_ice / (p - over_ice)
    vapour = np.where(temp < 273.0, vapour, 0.6 * vapour)
    shape = (NZ, 1, columns)

    def level(a):
        return np.broadcast_to(np.asarray(a, np.float32)[:, None, None],
                               shape).copy()
    return SimpleNamespace(
        shape=shape, edges=edges, temp=level(temp), p=level(p), qv=level(vapour),
        theta=level(temp * (1.0e5 / p) ** c.RCP))


def _state(xp, column, *, rates=None, **fields):
    zero = np.zeros(column.shape, np.float32)
    arrays = {name: fields.get(name, zero).astype(np.float32).copy()
              for name in ("qi", "qr", "qc", "ni", "nr", "nc")}
    physics = SimpleNamespace(
        cu_rates={FEEDS[k]: xp.asarray(v.astype(np.float32))
                  for k, v in (rates or {}).items()},
        cumulus_tendencies=SimpleNamespace(extra_scalars=None), fields={})
    return SimpleNamespace(
        thb=xp.zeros(NZ, np.float32), thp=xp.asarray(column.theta),
        p=xp.asarray(column.p), qv=xp.asarray(column.qv), physics=physics,
        **{name: xp.asarray(value) for name, value in arrays.items()})


def _expected(kind, mass, column):
    rho = column.p / (np.float32(c.RD) * column.temp)
    if kind == "qi":
        number = make_ice_number(mass * rho, column.temp)
    elif kind == "qr":
        number = make_rain_number(np.maximum(mass, 1.0e-20) * rho, column.temp)
    else:
        number = make_droplet_number(mass * rho, np.float32(0.0),
                                     np.ones(column.shape, np.float32))
    return np.where(mass > 0, number / rho, 0.0)


def _backends():
    yield pytest.param("host", id="host")
    yield pytest.param("card", id="card")


@pytest.fixture(params=_backends())
def xp(request):
    if request.param == "host":
        return np
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - CPU-only host
        pytest.skip("needs a CUDA device")
    return cupy


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


@pytest.mark.parametrize("kind", MASSES)
def test_fed_mass_brings_its_number(xp, kind):
    column = _column()
    rate = np.zeros(column.shape, np.float32)
    rate[10:30, 0, 0] = 5.0e-8
    held = np.full(column.shape, 1.0e-4, np.float32)
    start = np.full(column.shape, 2.5e3, np.float32)
    state = _state(xp, column, rates={kind: rate},
                   **{kind: held, NUMBERS[kind]: start})
    assert fed_numbers.number_unnumbered_mass(state, _cfg(51), DT) is True
    owed = _expected(kind, rate * np.float32(DT), column)
    got = _host(getattr(state, NUMBERS[kind]))
    np.testing.assert_allclose(got, start + owed, rtol=2.0e-4)
    # A cell convection does not feed keeps its number bit for bit.
    assert np.array_equal(got[:, 0, 1:], start[:, 0, 1:])
    assert np.array_equal(_host(getattr(state, kind)), held)


@pytest.mark.parametrize("kind", MASSES)
def test_a_mass_with_no_number_is_numbered_whole(xp, kind):
    """A start or a boundary that publishes mass only."""
    column = _column()
    mass = np.zeros(column.shape, np.float32)
    mass[5:35, 0, :2] = 3.0e-4
    state = _state(xp, column, **{kind: mass})
    fed_numbers.number_unnumbered_mass(state, _cfg(51), DT)
    got = _host(getattr(state, NUMBERS[kind]))
    np.testing.assert_allclose(got, _expected(kind, mass, column), rtol=2.0e-4)
    assert not got[mass == 0].any()


@pytest.mark.parametrize("cfg", (
    _cfg(on=False), _cfg(8), _cfg(10), _cfg(28), _cfg(18), _cfg(6)),
    ids=("exact", "thompson", "morrison", "thompson-aero", "nssl", "wsm6"))
def test_exact_mode_and_every_other_scheme_are_untouched(xp, cfg):
    column = _column()
    mass = np.full(column.shape, 3.0e-4, np.float32)
    state = _state(xp, column, qi=mass, qr=mass, qc=mass,
                   rates={k: np.full(column.shape, 1.0e-7) for k in MASSES})
    assert fed_numbers.number_unnumbered_mass(state, cfg, DT) is False
    for name in NUMBERS.values():
        assert not _host(getattr(state, name)).any()


def test_a_number_the_convection_scheme_returns_is_not_counted_twice(xp):
    column = _column()
    mass = np.full(column.shape, 3.0e-4, np.float32)
    start = np.full(column.shape, 7.0e4, np.float32)
    state = _state(xp, column, qi=mass, ni=start,
                   rates={"qi": np.full(column.shape, 1.0e-7)})
    state.physics.cumulus_tendencies.extra_scalars = {"ni": state.ni}
    fed_numbers.number_unnumbered_mass(state, _cfg(), DT)
    assert np.array_equal(_host(state.ni), start)


def test_a_rate_on_another_grid_is_refused(xp):
    column = _column()
    state = _state(xp, column, qi=np.full(column.shape, 1.0e-4))
    state.physics.cu_rates["rqicuten"] = xp.zeros((NZ, 1, 9), np.float32)
    with pytest.raises(ValueError, match="does not cover"):
        fed_numbers.number_unnumbered_mass(state, _cfg(), DT)


def test_the_correction_names_its_schemes_and_exact_mode_drops_it():
    key = "hydrometeor_handover_numbers"
    for mp in fed_numbers.UNNUMBERED_MASS_SCHEMES:
        assert correct_mode.key_in_scope(key, {"mp_physics": mp})
    assert correct_mode.resolve("exact").settings[key] is False


def test_the_grell_freitas_ice_rate_is_in_every_checkpoint_that_holds_it():
    """A P3 run with Grell-Freitas could not resume: its checkpoint held the
    convective ice rate and a fresh driver had no array for it."""
    from woof.core.physics import _cumulus_optional_tendency_components
    from woof.core.physics_inventory import PBL_RQI_MICROPHYSICS

    for mp in sorted(set(PBL_RQI_MICROPHYSICS) - {96}):  # 96 runs no scheme
        names = _cumulus_optional_tendency_components(
            SimpleNamespace(cu_physics=3, mp_physics=mp))
        assert "rqi" in names and len(set(names)) == len(names), mp


def _run_fed_column(mp, kind, *, on, steps=100, rate=5.0e-8):
    """30 minutes of one fed mass through the seam: the particles' mean
    masses (kg) where the mass is above 1e-6 kg/kg, and the echo (dBZ)."""
    import datetime

    import cupy as cp

    from woof.core.mpas_column_suite import MpasColumnPhysics

    column = _column(columns=2)
    p, temp = column.p[:, 0, 0], column.temp[:, 0, 0]
    faces = np.concatenate(([1.0e5], np.sqrt(p[1:] * p[:-1]), [p[-1] * 0.95]))
    seam = MpasColumnPhysics(
        physics={"mp_physics": mp, "cu_physics": 1, "bl_pbl_physics": 0,
                 "sf_sfclay_physics": 0, "sf_surface_physics": 0,
                 "ra_lw_physics": 0, "ra_sw_physics": 0,
                 "hydrometeor_handover_numbers": on},
        n_levels=NZ, n_columns=2, dt=DT, radiation_seconds=1800.0,
        surface_pbl_seconds=DT, start_time=datetime.datetime(2024, 5, 6, 21),
        latitude_deg=np.full(2, 36.0), longitude_deg=np.full(2, -97.0),
        terrain_height_m=np.zeros(2), z_interface_nominal_m=column.edges,
        p_top_pa=float(faces[-1]), dx_m=12000.0)

    def card(values):
        values = np.asarray(values, np.float32)
        return cp.asarray(np.broadcast_to(values[:, None], (len(values), 2)).copy())

    species = {name: cp.zeros((NZ, 2), cp.float32) for name in seam.species}
    species["qv"] = card(column.qv[:, 0, 0])
    for name, value in (("nwfa", 1.0e8), ("nifa", 1.0e5), ("nn", 1.0e8)):
        if name in species:
            species[name][:] = value
    state = dict(theta=card(column.theta[:, 0, 0]), pressure=card(p),
                 z_interface=card(column.edges),
                 w=cp.zeros((NZ + 1, 2), cp.float32),
                 rho_dry=card(p / (287.0 * temp)))
    wind = cp.full((NZ, 2), 5.0, cp.float32)
    band = (215.0, 250.0) if kind == "qi" else (280.0, 292.0)
    feed = card(np.where((temp > band[0]) & (temp < band[1]), rate, 0.0))
    for step in range(steps):
        seam.run_phase1(dt=DT, u=wind, v=wind, pressure_interface=card(faces),
                        species=species, **state)
        rates = seam._driver.cu_rates
        for name in rates:
            rates[name][...] = 0.0
        rates[FEEDS[kind]][...] = feed.reshape(rates[FEEDS[kind]].shape)
        species[kind] += feed * np.float32(DT)
        receipt = seam.run_phase2(species=species, refl_10cm_due=step == steps - 1,
                                  **state)
    mass, number = species[kind].get(), species[NUMBERS[kind]].get()
    held = mass > 1.0e-6
    return mass[held] / number[held], float(receipt["refl_10cm"].max())


@pytest.fixture(scope="module")
def card():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - CPU-only host
        pytest.skip("needs a CUDA device")


@pytest.mark.parametrize("mp", (50, 51, 52, 53, 55))
def test_detrained_ice_is_not_hail(card, mp):
    """The defect and the repair, through the scheme."""
    particle, echo = _run_fed_column(mp, "qi", on=True)
    assert particle.size > 20
    assert np.median(particle) < 1.0e-8
    assert (particle > 1.0e-5).mean() == 0.0
    assert echo < 0.0
    # WRF's own arithmetic, kept in exact mode, is the defect: 48.8 mg, or
    # 27.8 mg in the three-moment package and 460 mg in ISHMAEL.
    particle, echo = _run_fed_column(mp, "qi", on=False)
    assert np.median(particle) > 2.5e-5
    assert echo > 20.0


@pytest.mark.parametrize("mp", (9, 27, 38, 50, 55, 900))
def test_kain_fritsch_rain_is_not_5_mm_drops(card, mp, monkeypatch):
    # The number of the fed rain belongs to fast numerics; the suite runs strict, which hands the scheme the mass
    # alone, as wrf.exe does.
    from woof import numerics
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    particle, echo = _run_fed_column(mp, "qr", on=True)
    assert not (particle > 1.0e-7).any()
    # 0.05 to 0.1 g/kg of rain at the Marshall-Palmer intercept: 10 to 11 dBZ.  It read below 0 while the number was given
    # anew for every step's feed, 30 times too many drops here (woof.core.microphysics, N(qr) - N(qr - dq)).
    assert echo < 15.0
