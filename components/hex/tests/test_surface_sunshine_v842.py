"""RP13, SW3: the sunshine at the ground follows the sun between radiation calls (item 698 of the 20 Dec 2026 list)."""
import datetime
import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import sunshine_v842 as sunshine
from woof.hex.mpasphys.driver_v842 import NativeDriverHooks, resolve_namelist

TEXT = "&physics\nconfig_physics_suite='convection_permitting'\n/"
START = datetime.datetime(2026, 11, 3, 12)


class Native:
    """One radiation call's words on a few columns, held in host pools."""

    def __init__(self, lat, lon, coszr, flux):
        n = len(lat)
        self.layout = SimpleNamespace(dimensions={"nCellsSolve": n}, fields=[
            {"pool": "diag_physics", "name": name} for name in ("coszr", "gsw", "swdnb", "swddir", "swddni", "swdnt")])
        self.pools = {("mesh", "latCell"): np.radians(np.float32(lat)), ("mesh", "lonCell"): np.radians(np.float32(lon)),
                      ("diag_physics", "coszr"): np.float32(coszr)}
        for name in ("gsw", "swdnb", "swddir", "swddni", "swdnt"):
            self.pools["diag_physics", name] = np.float32(flux)
        self._fields = {key: (None, None, 1) for key in self.pools}

    def get_table(self, name):
        return np.array({"curr_julday": START.timetuple().tm_yday - 1 + START.hour / 24.0,
                         "gmt": float(START.hour), "year": START.year}[name.rpartition(".")[2]], np.float32), ()

    def get_field(self, pool, name):
        return self.pools[pool, name].copy()

    def put_field(self, pool, name, words, *, level, nlevels):
        self.pools[pool, name] = np.array(words)


def step(native, seconds, dt=18.0, corrections=("RP9", "RP13")):
    sunshine.SurfaceSunshine(native, native.layout, np)(
        SimpleNamespace(time_seconds=seconds, dt=dt, corrections=frozenset(corrections)))
    return native.pools


def true_cosz(lat, lon, when):
    """The sun's angle from its orbit (Meeus, low accuracy), nothing taken from the port."""
    n = (when - datetime.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    mean, anomaly = math.radians(280.460 + 0.9856474 * n), math.radians(357.528 + 0.9856003 * n)
    longitude = mean + math.radians(1.915 * math.sin(anomaly) + 0.020 * math.sin(2 * anomaly))
    tilt = math.radians(23.439 - 4e-7 * n)
    ascension = math.atan2(math.cos(tilt) * math.sin(longitude), math.cos(longitude))
    declin = math.asin(math.sin(tilt) * math.sin(longitude))
    hour = math.radians((18.697374558 + 24.06570982441908 * n) * 15.0 + lon) - ascension
    lat = math.radians(lat)
    return math.sin(lat) * math.sin(declin) + math.cos(lat) * math.cos(declin) * math.cos(hour)


def test_the_flux_and_the_sun_angle_follow_the_sun_every_step():
    lat, lon = [35.0, 45.0, -20.0], [-97.5, -120.0, -70.0]
    native = Native(lat, lon, [0.40, 0.20, 0.80], [400.0, 200.0, 800.0])
    for seconds in np.arange(4 * 3600.0, 4.2 * 3600.0, 18.0):          # 16:00 to 16:12 UTC, between two calls
        pools = step(native, float(seconds))
        when = START + datetime.timedelta(seconds=float(seconds) + 9.0)
        true = [true_cosz(a, b, when) for a, b in zip(lat, lon)]
        assert pools["diag_physics", "coszr"] == pytest.approx(true, abs=0.012)  # radconst's circular orbit
        for name in ("gsw", "swdnb", "swddir"):  # flux per cosine stays what the radiation call left (1000 W m-2)
            assert pools["diag_physics", name] == pytest.approx(1000.0 * pools["diag_physics", "coszr"], rel=1e-4)
    # On a plane facing the sun, and at the top of the atmosphere, the call's words stay.
    assert list(pools["diag_physics", "swddni"]) == [400.0, 200.0, 800.0] == list(pools["diag_physics", "swdnt"])


def test_night_stays_dark_and_a_setting_sun_leaves_nothing():
    native = Native([35.0, 35.0], [-97.5, -97.5], [0.0, 0.02], [0.0, 10.0])
    pools = step(native, 13 * 3600.0)                                  # 01 UTC: an hour after sunset in Oklahoma
    assert pools["diag_physics", "gsw"][0] == 0.0 and pools["diag_physics", "coszr"][0] == 0.0
    assert 0.0 <= pools["diag_physics", "gsw"][1] < 1.0 and pools["diag_physics", "coszr"][1] > 0.0
    assert np.isfinite(step(native, 13 * 3600.0 + 18.0)["diag_physics", "gsw"]).all()


def test_correct_mode_runs_it_after_radiation_and_exact_mode_does_not():
    correct = resolve_namelist(TEXT, physics_mode="correct", default_backend="hex-cuda")
    exact = resolve_namelist(TEXT, physics_mode="exact", default_backend="hex-cuda")
    assert "RP13" in correct.corrections and not exact.corrections
    probe, have = NativeDriverHooks.missing_operations, SimpleNamespace(
        external={}, native=SimpleNamespace(abi={"entries": {}}))
    assert sunshine.OPERATION in probe(have, correct)
    assert sunshine.OPERATION not in probe(have, exact)


def test_the_rrfs_route_has_it_too():
    from woof.hex.mpasphys.rrfs import driver_rrfs
    from test_rrfs_fork_corrections import deck
    ran = {}
    for mode in ("correct", "exact"):
        config = driver_rrfs.route_namelist(deck(), physics_mode=mode, default_backend="hex-cuda")
        assert ("SW3" in config.corrections) == (mode == "correct")
        hooks = SimpleNamespace(external={}, native=SimpleNamespace(abi={"entries": {}}))
        missing = driver_rrfs.shared.NativeDriverHooks.missing_operations(hooks, config)
        assert (sunshine.OPERATION in missing) == (mode == "correct")
        # The fork's own step order: after the radiation calls when they are due, and at every step between them.
        driver = driver_rrfs.PhysicsDriver.__new__(driver_rrfs.PhysicsDriver)
        for due in (True, False):
            calls = []
            driver.__dict__.update(
                config=config, _initialized=True, _pending=None,
                hooks=SimpleNamespace(resident_operations=("MPAS_to_physics",)),
                manager=SimpleNamespace(advance=lambda seconds, due=due: driver_rrfs.StepFlags(
                    radiation_sw=due, radiation_lw=due), pbl_due=True),
                _call=lambda op, *a, calls=calls, **k: calls.append(op))
            driver.begin_step(itimestep=7, time_seconds=108.0, pools={})
            ran[mode, due] = calls
    for due in (True, False):
        calls = ran["correct", due]
        assert calls.count(sunshine.OPERATION) == 1 and sunshine.OPERATION not in ran["exact", due]
        at = calls.index(sunshine.OPERATION)
        assert at < calls.index("surface_layer") and at < calls.index("land_surface")
        assert not due or at > calls.index("radiation_sw")
    # The sun it follows is the one the route's own shortwave call took.
    lat, lon = [35.0, 45.0, -20.0], [-97.5, -120.0, -70.0]
    native = Native(lat, lon, [0.40, 0.20, 0.80], [400.0, 200.0, 800.0])
    pools = step(native, 4.2 * 3600.0, corrections=("SW1", "SW3"))
    when = START + datetime.timedelta(seconds=4.2 * 3600.0 + 9.0)
    assert pools["diag_physics", "coszr"] == pytest.approx([true_cosz(a, b, when) for a, b in zip(lat, lon)], abs=1e-3)
    assert pools["diag_physics", "gsw"] == pytest.approx(1000.0 * pools["diag_physics", "coszr"], rel=1e-4)
