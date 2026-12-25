"""A member's precipitation type: rain and snow together above freezing, freezing rain and snow below."""
import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def test_a_mix_in_freezing_air_is_not_rain():
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): snow and rain falling together were typed rain and snow whatever the
    2 m temperature, down to -6 C, while the run's freezing-rain amount took the same water (Benjamin et al. 2016: rain at
    a 2 m temperature below 0 C is freezing rain, beside snow or not)."""
    cp = pytest.importorskip("cupy")
    from woof.ensemble.ice_accretion import SavedFrameIce
    from woof.ensemble.precip_type import SavedFramePrecipType
    # Freezing mix, warm mix, freezing rain, rain.
    row = lambda *values: cp.asarray(np.array([values], np.float32))
    fields = dict(T2=row(268.0, 275.0, 268.0, 275.0), PSFC=row(1e5, 1e5, 1e5, 1e5), Q2=row(2e-3, 4e-3, 2e-3, 4e-3),
                  U10=row(3, 3, 3, 3), V10=row(0, 0, 0, 0), QRAIN=row(1e-4, 1e-4, 1e-4, 1e-4),
                  QSNOW=row(5e-4, 5e-4, 0, 0), QGRAUP=row(0, 0, 0, 0), SNOWNC=row(0, 0, 0, 0), GRAUPELNC=row(0, 0, 0, 0))
    later = {**fields, "SNOWNC": row(3, 3, 0, 0)}
    types, ice = SavedFramePrecipType(cp), SavedFrameIce(cp)
    for owner in (types, ice):
        owner.submit("member", 0, fields, row(0, 0, 0, 0))
    out = {name: plane.get()[0] for name, plane in types.submit("member", 3_600_000_000, later, row(4, 4, 4, 4)).items()}
    frozen = ice.submit("member", 3_600_000_000, later, row(4, 4, 4, 4))["freezing_rain_total"].get()[0]
    np.testing.assert_array_equal(out["ptype_freezing_rain"], [1, 0, 1, 0])
    np.testing.assert_array_equal(out["ptype_rain"], [0, 1, 0, 1])
    # The amounts are what they were: the mix's frozen water is snow, the rest rain or freezing rain by its flag.
    np.testing.assert_array_equal(frozen, [1, 0, 4, 0])
    np.testing.assert_array_equal(out["rain_liquid_total"], [0, 1, 0, 4])
    assert ((frozen > 0) == (out["ptype_freezing_rain"] > 0)).all()


def _amounts(cells):
    """One hour of (T2, QRAIN, QSNOW, QGRAUP, SNOWNC, GRAUPELNC, RAINNC) in each cell: every plane of both kernels."""
    cp = pytest.importorskip("cupy")
    from woof.ensemble.ice_accretion import SavedFrameIce
    from woof.ensemble.precip_type import SavedFramePrecipType
    t2, qrain, qsnow, qgraup, snownc, graupelnc, rain = (cp.asarray(np.array([row], np.float32)) for row in zip(*cells))
    like = lambda value: cp.full(t2.shape, value, cp.float32)
    start = dict(T2=t2, TSK=t2, PSFC=like(1e5), Q2=like(2e-3), U10=like(3), V10=like(0), QRAIN=qrain, QSNOW=qsnow,
                 QGRAUP=qgraup, SNOWNC=like(0), GRAUPELNC=like(0))
    # The column over each cell: 6.5 K colder per km, from 200 m to 5.6 km above ground at sea level.
    height = np.array([200.0, 1000.0, 2500.0, 5600.0])[:, None, None]
    faces = np.array([0.0, 400.0, 1600.0, 3400.0, 7800.0])[:, None, None]
    pressure = 1e5 * np.exp(-height / 8000.0) * np.ones(t2.shape)
    theta = (t2.get()[None] - 0.0065 * height) / (pressure / 1e5) ** 0.2857142857 - 300.0
    start |= {name: cp.asarray(value, cp.float32) for name, value in dict(
        T=theta, P=0.0 * pressure, PB=pressure, PH=0.0 * faces * np.ones(t2.shape), PHB=9.81 * faces * np.ones(t2.shape)).items()}
    out = {}
    for owner in (SavedFramePrecipType(cp), SavedFrameIce(cp)):
        owner.submit("member", 0, start, like(0))
        planes = owner.submit("member", 3_600_000_000, {**start, "SNOWNC": snownc, "GRAUPELNC": graupelnc}, rain)
        out.update({name: plane.get()[0] for name, plane in planes.items()})
    return out


def test_hail_and_melting_graupel_under_a_warm_storm_are_rain():
    """THE BREAKAGE (22 Dec 2026, ten 3 km members over Oklahoma in 13 to 21 C air): graupel and hail that reached the
    ground were snow liquid and up to 1.4 in of 10:1 snow. The single run's twin is winter_single.rs
    hail_under_a_warm_storm_is_rain."""
    #        T2      qr    qs    qg    snow gr   rain
    cells = [(283.15, 0.0, 0.0, 0.0, 1.0, 2.0, 4.0),        # nothing falling at the end
             (283.15, 1e-4, 0.0, 5e-4, 1.0, 2.0, 4.0),      # rain and graupel
             (283.15, 0.0, 0.0, 1e-3, 1.0, 2.0, 4.0),       # graupel alone
             (276.15, 1e-4, 5e-4, 0.0, 3.0, 0.0, 4.0),      # 3 C
             (276.05, 1e-4, 5e-4, 0.0, 3.0, 0.0, 4.0)]      # 2.9 C: as before, rain and snow
    out = _amounts(cells)
    np.testing.assert_array_equal(out["rain_liquid_total"], [4, 4, 4, 4, 1])
    np.testing.assert_array_equal(out["snow_liquid_total"], [0, 0, 0, 0, 3])
    np.testing.assert_array_equal(out["snow_10to1_total"], [0, 0, 0, 0, 30])
    for name in ("ice_pellets_total", "freezing_rain_total", "ice_accretion", "ptype_ice_pellets", "ptype_freezing_rain"):
        np.testing.assert_array_equal(out[name], [0, 0, 0, 0, 0], err_msg=name)
    np.testing.assert_array_equal(out["ptype_rain"], [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(out["ptype_snow"], [0, 0, 0, 0, 1])


def test_ice_that_fell_before_the_rain_is_sleet_and_the_four_add_up():
    """THE BREAKAGE (5 Jan 2025, 18 h from HRRR): an hour that ended as freezing rain gave all its water to freezing rain,
    one that ended as rain all of it to rain, and the ice that fell in it was in no map: freezing rain 20 % too much, sleet
    36 % too little against the amounts HRRR adds up at every step. The single run keeps it (typed_split_keeping_ice)."""
    cells = [(270.0, 1e-3, 0.0, 0.0, 1.0, 2.0, 4.0),        # freezing rain at the end
             (274.0, 1e-3, 0.0, 0.0, 1.0, 2.0, 4.0),        # rain at the end
             (270.0, 1e-3, 0.0, 0.0, 0.0, 0.0, 4.0),        # freezing rain and no ice
             (270.0, 1e-3, 0.0, 0.0, 9.0, 0.0, 4.0)]        # a counter above the water that fell is held to it
    out = _amounts(cells)
    np.testing.assert_array_equal(out["ice_pellets_total"], [3, 3, 0, 4])
    np.testing.assert_array_equal(out["freezing_rain_total"], [1, 0, 4, 0])
    np.testing.assert_array_equal(out["rain_liquid_total"], [0, 1, 0, 0])
    np.testing.assert_array_equal(out["snow_liquid_total"], [0, 0, 0, 0])
    np.testing.assert_array_equal(out["snow_10to1_total"], [30, 30, 0, 40])
    total = sum(out[name] for name in ("snow_liquid_total", "ice_pellets_total", "freezing_rain_total", "rain_liquid_total"))
    np.testing.assert_array_equal(total, [4, 4, 4, 4])
