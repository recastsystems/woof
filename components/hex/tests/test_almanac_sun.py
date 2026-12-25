"""RP14 and SW1: correct mode's sun is the almanac's, on the MPAS suites and the RRFS route; exact mode keeps radconst's."""
import datetime
import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import almanac_sun
from woof.hex.mpasphys import rrtmg_sw_v842 as sw
from woof.hex.mpasphys import sunshine_v842 as sunshine
from woof.hex.mpasphys.rrfs import radiation_rrfs

#: when: (declination in degrees, equation of time in minutes, distance in astronomical units) of the apparent sun
#: from IAU SOFA's ephemeris routines (the pyerfa package).
SOFA = {
    datetime.datetime(2024, 2, 29, 18): (-7.5778, -12.346, 0.99077),
    datetime.datetime(2024, 4, 28, 6): (14.3176, 2.554, 1.00682),
    datetime.datetime(2024, 9, 28, 18): (-2.4210, 9.619, 1.00187),
    datetime.datetime(2025, 1, 3, 12): (-22.7677, -4.607, 0.98333),
    datetime.datetime(2025, 6, 21, 3): (23.4383, -1.775, 1.01621),
    datetime.datetime(2026, 1, 1, 0): (-23.0172, -3.330, 0.98333),
    datetime.datetime(2026, 2, 11, 12): (-13.9273, -14.175, 0.98702),
    datetime.datetime(2026, 3, 20, 15): (0.0039, -7.400, 0.99592),
    datetime.datetime(2026, 7, 28, 18): (18.8494, -6.530, 1.01534),
    datetime.datetime(2026, 10, 7, 18): (-5.7103, 12.249, 0.99944),
    datetime.datetime(2026, 11, 3, 12): (-15.1509, 16.447, 0.99206),
    datetime.datetime(2026, 12, 31, 23): (-23.0398, -3.184, 0.98334),
    datetime.datetime(2027, 8, 2, 10): (17.7627, -6.313, 1.01491),
}
WHEN = datetime.datetime(2026, 10, 7, 18)


def julian(when):
    return np.float32(when.timetuple().tm_yday - 1 + when.hour / 24.0)


@pytest.mark.parametrize("when", sorted(SOFA))
def test_the_almanac_is_the_ephemeris(when):
    declination, minutes, distance = SOFA[when]
    found = almanac_sun.sun(julian(when), when.year)
    assert math.degrees(found[0]) == pytest.approx(declination, abs=0.012)
    assert found[1] == pytest.approx(minutes, abs=0.06)
    assert found[2] == pytest.approx(1361.0 / distance ** 2, rel=4e-4)


def radconst(day):
    """MPAS's own circular orbit and eccentricity series (mpas_atmphys_driver_radiation_sw.F:1009-1050)."""
    r = 2.0 * math.pi * day / 365.0
    return (np.float32(sunshine.declination(day)), np.float32(1370.0 * (
        1.000110 + 0.034221 * math.cos(r) + 0.001280 * math.sin(r) + 0.000719 * math.cos(2 * r)
        + 0.000077 * math.sin(2 * r))))


def controls_of(module, engine, attribute, corrections):
    """The scalars a shortwave call is handed, through the slot's own native binder."""
    level = np.zeros((4, 2), np.float32)
    names = ("pres_hyd_p", "t_p", "dz_p", "pi_p", "qvrad_p", "qcrad_p", "qirad_p", "qsrad_p", "pres2_hyd_p", "t2_p")
    words = {"curr_julday": julian(WHEN), "gmt": np.float32(12.0), "julday": np.int32(280), "year": np.int32(WHEN.year)}

    class Provider(dict):
        native = SimpleNamespace(get_table=lambda name: (np.array(words[name.rpartition(".")[2]]), ()))
        session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nVertLevels": 3, "nCellsSolve": 2}))
        cp = np

    setattr(Provider, attribute, engine)
    provider = Provider(prepared={n: level for n in names}, constants={"degrad": .01745, "dpd": .98},
                        diag_physics={n: level for n in ("cldfrac", "re_cloud", "re_ice", "re_snow")},
                        scalar_state={"dt_radtsw": 900., "has_reqc": 0, "has_reqi": 0, "has_reqs": 0})
    provider.values = provider
    options = {"config_microp_re": False, "config_microp_scheme": "mp_wsm6", "config_tempo_aerosolaware": False}
    call = SimpleNamespace(slot="radiation_sw", options=options, time_seconds=21600.0, corrections=frozenset(corrections))
    return module.bind_native_pools(provider, call)["radiation_sw_input"]["controls"]


def native_controls(options, *, curr_julday, **_):
    declin, solcon = radconst(float(curr_julday))
    return {"declin": declin, "solcon": solcon, "julian": np.float32(curr_julday), "o3input": 2}


def test_the_mpas_suites_shortwave_takes_it():
    declination, minutes, distance = SOFA[WHEN]
    engine = SimpleNamespace(driver_controls=native_controls)
    correct = controls_of(sw, engine, "rrtmg_sw_v842_resources", sw.CORRECTIONS)
    assert math.degrees(correct["declin"]) == pytest.approx(declination, abs=0.012)
    assert correct["solcon"] == pytest.approx(1361.0 / distance ** 2, rel=4e-4)
    assert (float(correct["gmt"]) - 12.0) * 60.0 == pytest.approx(minutes, abs=0.06)
    exact = controls_of(sw, engine, "rrtmg_sw_v842_resources", ())
    assert (exact["declin"], exact["solcon"]) == radconst(float(julian(WHEN))) and exact["gmt"] == np.float32(12.0)
    assert math.degrees(exact["declin"]) - declination == pytest.approx(-0.99, abs=0.02)  # a degree too far south


@pytest.mark.parametrize("row", [{}, {"eot_day_offset": 0.5, "eot_second_sine": 0.040849}], ids=["1d6e370e", "44c0849"])
def test_the_rrfs_routes_shortwave_takes_it(row, monkeypatch):
    declination, minutes, distance = SOFA[WHEN]
    engine = radiation_rrfs.shortwave_class(**row).__new__(radiation_rrfs.shortwave_class(**row))
    monkeypatch.setattr(type(engine), "driver_controls", lambda self, options, **k: native_controls(options, **k))
    monkeypatch.setattr(radiation_rrfs, "_ozone_pool", lambda *a: {})
    correct = controls_of(radiation_rrfs, engine, "rrtmg_sw_rrfs_resources", ("SW1",))
    assert math.degrees(correct["declin"]) == pytest.approx(declination, abs=0.012)
    assert correct["solcon"] == pytest.approx(1361.0 / distance ** 2, rel=4e-4)
    # The fork's kernel adds its own equation of time to gmt; the two together are the almanac's.
    da = 2.0 * math.pi * (float(julian(WHEN)) - row.get("eot_day_offset", 1.0)) / 365.0
    kernel = 229.18 * (0.000075 + 0.001868 * math.cos(da) - 0.032077 * math.sin(da) - 0.014615 * math.cos(2 * da)
                       - row.get("eot_second_sine", 0.04089) * math.sin(2 * da))
    assert (float(correct["gmt"]) - 12.0) * 60.0 + kernel == pytest.approx(minutes, abs=0.06)
    exact = controls_of(radiation_rrfs, engine, "rrtmg_sw_rrfs_resources", ())
    assert (exact["declin"], exact["solcon"], exact["gmt"]) == (*radconst(float(julian(WHEN))), np.float32(12.0))


def test_the_sun_between_calls_is_the_same_one():
    import test_surface_sunshine_v842 as every
    lat, lon = [35.0, 45.0, -20.0], [-97.5, -120.0, -70.0]
    native = every.Native(lat, lon, [0.40, 0.20, 0.80], [400.0, 200.0, 800.0])
    pools = every.step(native, 4 * 3600.0, corrections=("RP9", "RP13", "RP14"))
    when = every.START + datetime.timedelta(seconds=4 * 3600.0 + 9.0)
    true = [every.true_cosz(a, b, when) for a, b in zip(lat, lon)]
    # The stand-in's calendar word is four hours old (a run's is this step's), which is 7e-4 here; radconst is 0.012 off.
    assert pools["diag_physics", "coszr"] == pytest.approx(true, abs=1e-3)
