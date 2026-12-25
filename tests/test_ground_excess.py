"""A sunny day's 2 m excess of heat and vapour stays in the lowest tens of metres of a start from pressure levels.

The column is the mean of HRRR's native columns over land with unstable air near the ground (21 May 2024 18Z): the
2 m air 1.9 K warmer in potential temperature and 0.6 g/kg moister than the mixed air, the excess gone 40 m up.
ECMWF's open data has 1000, 925 and 850 hPa there and GFS every 25 hPa; real.exe joins the 2 m value to the first
level above the ground by a line, and the air between was too warm and too moist by half the excess.
"""
import numpy as np
import pytest

from conftest import requires_gpu
from woof import numerics
from woof.core import constants as c
from woof.ingest import real
from woof.verify.npref import np_wrf_real_vert_interp

GROUND = 97800.0
MIXED_THETA, MIXED_QV, EXCESS_K, EXCESS_QV = 303.0, 11.0e-3, 1.9, 0.6e-3
LEVELS = {"ecmwf": np.array([92500.0, 85000.0, 70000.0]), "gfs": np.array([95000.0, 92500.0, 90000.0, 85000.0, 80000.0])}
TARGET = GROUND - np.array([150.0, 500.0, 900.0, 1400.0, 2000.0, 2600.0])          # the lowest 26 hPa


def _exner(p):
    return (np.asarray(p, float) / c.P0) ** c.RCP


def _lowest(levels, temperature, qv):
    """The start's lowest 26 hPa from a mixed column and the two ground values given: (theta, qv)."""
    column = lambda values, ground, extrap: np_wrf_real_vert_interp(
        values[:, None, None], np.array([[ground]]), levels[:, None, None], np.array([[GROUND]]),
        TARGET[:, None, None], extrap=extrap, ground_floor=True)[:, 0, 0]
    t = column(MIXED_THETA * _exner(levels), temperature, "temperature")
    return t / _exner(TARGET), column(np.full(levels.size, MIXED_QV), qv, "constant")


@pytest.mark.parametrize("source", LEVELS)
def test_the_mixed_air_above_the_skin_is_not_warmed_or_moistened(source):
    levels = LEVELS[source]
    t2, q2 = (MIXED_THETA + EXCESS_K) * float(_exner(GROUND)), MIXED_QV + EXCESS_QV
    before = _lowest(levels, t2, q2)
    t, q = real.ground_values_under_mixed_air(
        np.float64(t2), np.float64(q2), GROUND, MIXED_THETA * _exner(levels[0]), MIXED_QV, levels[0])
    after = _lowest(levels, float(t), float(q))
    assert before[0].mean() - MIXED_THETA > 0.6 and before[1].mean() - MIXED_QV > 0.2e-3
    assert 0.0 <= after[0].mean() - MIXED_THETA < 0.3
    assert 0.0 <= after[1].mean() - MIXED_QV < 0.1e-3


def test_a_column_that_is_not_unstable_keeps_its_ground_values():
    """A cold night's 2 m air, and a ground value beside a level at the same potential temperature."""
    level = 92500.0
    for theta2 in (MIXED_THETA - 6.0, MIXED_THETA):
        t2 = theta2 * float(_exner(GROUND))
        t, q = real.ground_values_under_mixed_air(
            np.float64(t2), np.float64(14.0e-3), GROUND, (MIXED_THETA + 1.0e-6) * _exner(level), MIXED_QV, level)
        assert float(t) == t2 and float(q) == 14.0e-3


def test_a_moist_shallow_layer_under_dry_air_keeps_its_vapour():
    """Morning: 0.3 K of heat excess and 4 g/kg more vapour than the dry air 50 hPa up is the layer's own moisture."""
    level = 92500.0
    _, q = real.ground_values_under_mixed_air(
        np.float64((MIXED_THETA + 0.3) * _exner(GROUND)), np.float64(14.0e-3), GROUND, MIXED_THETA * _exner(level),
        10.0e-3, level)
    assert 13.8e-3 < float(q) < 14.0e-3


@pytest.mark.parametrize("how, moved", [("plain", True), ("strict", False), ("exact", False), ("key", False)])
def test_a_start_from_pressure_levels(monkeypatch, how, moved):
    """The whole start: a plain run's lowest level is cooler and drier than real.exe's line from the 2 m value makes it."""
    from woof import correct_mode
    import test_real_init as whole
    monkeypatch.setattr(numerics, "mode", lambda: "strict" if how == "strict" else "fast")
    more = {"exact": correct_mode.resolve("exact").settings, "key": {"vinterp_ground_floor": False}}.get(how, {})
    called = []
    keep = real.ground_values_under_mixed_air
    monkeypatch.setattr(real, "ground_values_under_mixed_air", lambda *a, **k: called.append(1) or keep(*a, **k))

    snapshot = whole.HorizontalSnapshot

    def sunny(**k):                      # 850 hPa has a potential temperature of 301 K
        k["fields"]["T2"][:] = 306.0
        k["fields"]["Q2"][:] = 0.006
        return snapshot(**k)
    monkeypatch.setattr(whole, "HorizontalSnapshot", sunny)

    def lowest():
        state = whole._analyzed_hrrr_real_init(28, shape=(4, 5), mp28_aerosol_source="synthetic", **more)[0].state
        return (np.asarray(state.thb)[0] + np.asarray(state.thp)[0]).mean(), np.asarray(state.qv)[0].mean()
    repaired = lowest()
    assert bool(called) is moved
    monkeypatch.setattr(real, "ground_values_under_mixed_air", lambda t2, q2, *a, **k: (t2, q2))
    line = lowest()
    if moved:
        assert repaired[0] < line[0] - 1.0 and repaired[1] < line[1] - 5.0e-4
    else:
        assert repaired == line


@pytest.mark.parametrize("source", LEVELS)
def test_wind_near_the_ground_grows_with_the_logarithm_of_height(source):
    """A column whose wind is that logarithm comes back near what it was; real.exe's line in the pressure takes 0.7 to 1 m/s off it."""
    levels = LEVELS[source]
    true = lambda p: 5.0 * (1.0 + 0.12 * np.log(np.maximum(real.NEAR_GROUND_SCALE_HEIGHT * np.log(GROUND / p), 10.0) / 10.0))
    line = np_wrf_real_vert_interp(true(levels)[:, None, None], np.array([[5.0]]), levels[:, None, None], np.array([[GROUND]]),
                                   TARGET[:, None, None], extrap="constant", ground_floor=True)
    got = real.wind_above_ten_metres(line.astype(np.float32), np.array([[5.0]]), np.array([[true(levels[0])]]), np.array([[levels[0]]]),
                                     np.array([[GROUND]]), TARGET[:, None, None], np.array([[1.0 / 3.0]]))[:, 0, 0]
    between = TARGET > levels[0]
    assert np.abs(got[between] - true(TARGET)[between]).max() < 0.35
    np.testing.assert_array_equal(got[~between], line[~between, 0, 0].astype(np.float32))
    assert (true(TARGET) - line[:, 0, 0]).max() > (0.8 if source == "ecmwf" else 0.5)


def test_a_far_level_does_not_set_the_wind_at_the_ground():
    """The ground at 840 hPa under ECMWF's 700: 20 m/s up there and 3 at 10 m leave under 5 m/s at 50 m, and the two ends are kept."""
    ground, first = 84000.0, 70000.0
    target = ground - np.array([450.0, 1500.0, 6000.0, 13999.0])
    wind = lambda ten, up, inversion: real.wind_above_ten_metres(
        np.zeros((4, 1, 1)), np.array([[ten]]), np.array([[up]]), np.array([[first]]), np.array([[ground]]), target[:, None, None],
        np.array([[inversion]]))[:, 0, 0]
    got = wind(3.0, 20.0, 0.0)
    assert 3.0 < got[0] < 5.0 and np.all(np.diff(got) > 0.0) and abs(got[-1] - 20.0) < 0.01
    assert wind(3.0, 20.0, 1.0)[0] > got[0]
    assert wind(10.0, 0.0, 1.0).max() < 16.0                                              # no jet beyond 0.6 of the 10 m wind


def test_the_share_of_an_inversion():
    t2, level, exner = 290.0, 85000.0, lambda p: float(_exner(p))
    share = lambda warmer: float(real.inversion_above_the_ground(np.float64(t2), (t2 / exner(GROUND) + warmer) * exner(level), GROUND, level))
    np.testing.assert_allclose([share(-3.0), share(0.0), share(2.5), share(9.0)], [0.0, 0.0, 0.5, 1.0], atol=1e-6)


@pytest.mark.parametrize("how, moved", [("plain", True), ("strict", False), ("exact", False), ("key", False)])
def test_the_wind_of_a_start_from_pressure_levels(monkeypatch, how, moved):
    from woof import correct_mode
    import test_real_init as whole
    monkeypatch.setattr(numerics, "mode", lambda: "strict" if how == "strict" else "fast")
    more = {"exact": correct_mode.resolve("exact").settings, "key": {"vinterp_ground_floor": False}}.get(how, {})

    def lowest():
        state = whole._analyzed_hrrr_real_init(28, shape=(4, 5), mp28_aerosol_source="synthetic", **more)[0].state
        return np.asarray(state.u)[:, 1, 1], np.asarray(state.v)[:, 1, 1]
    now = lowest()
    monkeypatch.setattr(real, "wind_above_ten_metres", lambda column, *a, **k: column)
    line = lowest()
    assert (np.abs(now[0] - line[0]).max() > 0.05) == moved
    np.testing.assert_array_equal(now[0][-2:], line[0][-2:])


def test_blocks_of_rows_build_the_same_wind(monkeypatch):
    """Every fourth row has no inversion, so the growth of the wind differs from row to row, over the seams as well."""
    import test_real_init as whole
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    snapshot = whole.HorizontalSnapshot

    def rows(**k):
        k["fields"]["T2"][::4] = 310.0                   # warmer than 850 hPa (301 K); 289 K is an inversion
        return snapshot(**k)
    monkeypatch.setattr(whole, "HorizontalSnapshot", rows)
    winds = [[np.asarray(getattr(whole._analyzed_hrrr_real_init(
        8, shape=(9, 5), preprocess_backend="cpu", init_kwargs={"column_block_rows": n})[0].state, name)) for name in "uv"] for n in (9, 3)]
    for one, blocks in zip(*winds):
        np.testing.assert_array_equal(one, blocks)
        assert np.ptp(one[0]) > 0.05


@pytest.mark.parametrize("source", LEVELS)
def test_the_cold_of_a_night_stays_near_the_ground(source):
    """HRRR's own columns under inversions of 6 to 10 K: a half of the 2 m deficit is left at 45 m where the first level
    is 100 to 250 m up, and two thirds where it is 500 m up; real.exe's line keeps 0.8 and 0.9 of it there."""
    levels = LEVELS[source]
    ground = GROUND if source == "gfs" else 98500.0
    height = lambda p: real.NEAR_GROUND_SCALE_HEIGHT * np.log(ground / p)
    target = ground * np.exp(-np.array([9.0, 45.0, 80.0, 130.0, 700.0]) / real.NEAR_GROUND_SCALE_HEIGHT)
    warm, deficit = 295.0, 8.0
    t2, first = (warm - deficit) * float(_exner(ground)), warm * float(_exner(levels[0]))
    line = np_wrf_real_vert_interp((warm * _exner(levels))[:, None, None], np.array([[t2]]), levels[:, None, None], np.array([[ground]]),
                                   target[:, None, None], extrap="temperature", ground_floor=True)
    run = lambda inversion, skin=t2 - 1.0: real.temperature_under_an_inversion(
        line, np.array([[t2]]), np.array([[skin]]), np.array([[first]]), np.array([[levels[0]]]), np.array([[ground]]),
        target[:, None, None], np.array([[inversion]]))
    left = lambda t: (warm - t[:, 0, 0] / _exner(target)) / deficit
    old, new = left(line), left(run(1.0))
    assert height(levels[0]) > 200.0 and np.all(new[:4] < old[:4]) and np.all(np.diff(new[:4]) < 0.0)
    if source == "gfs":
        np.testing.assert_allclose(new[:4], [0.88, 0.58, 0.37, 0.16], atol=0.1)
    else:
        np.testing.assert_allclose(new[:4], [0.92, 0.66, 0.53, 0.38], atol=0.1)
        assert old[1] > 0.88 and old[3] > 0.7
    np.testing.assert_array_equal(run(0.0), line)
    np.testing.assert_array_equal(run(1.0, skin=t2 + 0.1), line)        # a cold pool by day is mixed, and cold to its top
    np.testing.assert_array_equal(run(1.0)[4], line[4])


def _night(monkeypatch, whole, skin=288.0):
    """The whole start's column with the ground 1 K colder than its 2 m air of 289 K; 850 hPa has a potential temperature of 301 K."""
    snapshot = whole.HorizontalSnapshot

    def cold(**k):
        k["fields"]["SKINTEMP"] = np.full_like(k["fields"]["T2"], skin)
        return snapshot(**k)
    monkeypatch.setattr(whole, "HorizontalSnapshot", cold)


@pytest.mark.parametrize("how, moved", [("plain", True), ("strict", False), ("exact", False), ("key", False), ("warm skin", False)])
@pytest.mark.parametrize("humidity", ["RH", "SPFH"])
def test_a_night_start_is_warmer_above_the_skin_and_keeps_its_vapour(monkeypatch, how, moved, humidity):
    from woof import correct_mode
    import test_real_init as whole
    monkeypatch.setattr(numerics, "mode", lambda: "strict" if how == "strict" else "fast")
    more = {"exact": correct_mode.resolve("exact").settings, "key": {"vinterp_ground_floor": False}}.get(how, {})
    _night(monkeypatch, whole, skin=290.0 if how == "warm skin" else 288.0)
    keep = whole.initialize_real
    monkeypatch.setattr(whole, "initialize_real", lambda *a, **k: keep(*a, **{**k, "use_sh_qv": humidity == "SPFH"}))

    def lowest():
        state = whole._analyzed_hrrr_real_init(28, shape=(4, 5), mp28_aerosol_source="synthetic", **more)[0].state
        return np.asarray(state.thb) + np.asarray(state.thp), np.asarray(state.qv)
    now = lowest()
    monkeypatch.setattr(real, "temperature_under_an_inversion", lambda column, *a, **k: column)
    line = lowest()
    assert (now[0] - line[0]).max() > 0.3 if moved else np.array_equal(now[0], line[0])
    assert (now[0] - line[0]).min() > -1.0e-3
    np.testing.assert_allclose(now[1], line[1], rtol=2e-4)
    np.testing.assert_array_equal(now[0][-2:], line[0][-2:])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("whole_on_card", [True, False])
def test_a_start_prepared_on_the_card_has_the_same_lowest_layer(monkeypatch, whole_on_card):
    import test_real_init as whole
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    from woof.ingest.bounded_cuda import BoundedCudaPreprocessBackend
    _night(monkeypatch, whole)
    start = lambda name: whole._analyzed_hrrr_real_init(
        28, shape=(4, 5), mp28_aerosol_source="synthetic", preprocess_backend=name)[0].state
    host, card = start("cpu"), start("cuda" if whole_on_card else BoundedCudaPreprocessBackend(device_budget_bytes=1024**3))
    on_host = lambda value: value.get() if hasattr(value, "get") else np.asarray(value)
    assert on_host(host.u)[0].min() > 7.5                                                 # the line from 7 to 8 m/s gives 7.36
    for name in ("u", "v", "thp", "qv"):
        np.testing.assert_allclose(on_host(getattr(card, name)), on_host(getattr(host, name)), rtol=0, atol=2e-4, err_msg=name)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("hour", ["night", "day"])
def test_a_start_built_wholly_on_the_card_has_the_same_lowest_layer(monkeypatch, hour, bounded):
    """A source with its own pressure and specific humidity and a scheme without analysed aerosols: every step of the start is
    the card's, and ``np`` is CuPy inside initialize_real.

    THE BREAKAGE THIS PREVENTS (3.1.0 before its release): the wind near the ground took its arrays to main memory and gave them
    to CuPy's argmax, and an HRRR start with Thompson (mp_physics 8) stopped with a TypeError.  Every other test here ran scheme
    28, whose start keeps its fields in main memory.
    """
    import cupy as cp
    import test_real_init as whole
    from woof.ingest.bounded_cuda import BoundedCudaPreprocessBackend
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    snapshot = whole.HorizontalSnapshot

    def seen(**k):
        fields = k["fields"]
        if hour == "day":
            fields["T2"][:], fields["Q2"][:] = 306.0, 0.006
        fields["SKINTEMP"] = np.full_like(fields["T2"], 288.0 if hour == "night" else 312.0)
        return snapshot(**k)
    monkeypatch.setattr(whole, "HorizontalSnapshot", seen)
    modules, keep = [], real.lowest_level_above_ground
    monkeypatch.setattr(real, "lowest_level_above_ground", lambda *a, **k: modules.append(k.get("xp", a[3] if len(a) > 3 else np)) or keep(*a, **k))
    start = lambda backend, where: whole._analyzed_hrrr_real_init(
        8, shape=(4, 5), preprocess_backend=backend, state_backend=where)[0].state
    host = start("cpu", "cpu")
    assert modules and cp not in modules
    modules.clear()
    card = (start(BoundedCudaPreprocessBackend(device_budget_bytes=1024**3), "preprocess") if bounded else start("cuda", "cuda"))
    assert bounded or cp in modules, "this start did not take the card's route"
    on_host = lambda value: value.get() if hasattr(value, "get") else np.asarray(value)
    for name in ("u", "v", "thp", "qv", "mup"):
        np.testing.assert_allclose(on_host(getattr(card, name)), on_host(getattr(host, name)), rtol=0,
                                   atol=2e-4 if name != "mup" else 0.05, err_msg=name)
