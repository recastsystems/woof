"""RUC's ground is as moist as the air counts it (ruc_tier.ground_vapour), and a level of open soil gets the heat its neighbour
gives, the skin the heat of all the dew and of all the frost on snow (ruc_tier.level_heat).

THE BREAKAGE THIS PREVENTS: the ground's saturation was e/p beside the air's e/(p - e), so moist summer days evaporated 4 to 6 %
too little; dry ground over wet ground made or lost several W/m2; on a dewy night the skin missed up to 30 W/m2 that the air had
given.  Ground with frost keeps WRF's heat between its levels.  The text a card compiles is compiled for the CPU here.
"""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

import ruc_on_processor as processor
from woof.core import regional_speed, ruc_tier
from test_ruc_drainage import LEVELS, compiled, launch, needs_compiler

ARMS = (ruc_tier.GROUND_VAPOUR_ENV, ruc_tier.LEVEL_HEAT_ENV)
#: air C, relative humidity, soil C at 0 and below 1 m, water, snow mm, sun and sky W/m2, land class, wind's exchange m/s
CASES = {
    "moist summer noon": (30.0, 0.6, 31.0, 22.0, 0.30, 0.0, 850.0, 410.0, 10, 0.020),
    "dewy night": (20.0, 0.98, 16.0, 19.0, 0.28, 0.0, 0.0, 310.0, 10, 0.008),
    "snow": (-6.0, 0.8, -7.0, -1.0, 0.25, 30.0, 200.0, 220.0, 10, 0.012),
    "sea ice": (-15.0, 0.8, -12.0, -1.75, 1.0, 0.0, 0.0, 200.0, 15, 0.012),
    "frosty night": (-7.0, 0.98, -9.0, -1.0, 0.25, 40.0, 0.0, 220.0, 10, 0.012),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The land step of a fast run with the two arms on or off."""
    made = {}

    def library(*on, closure=False):
        key = (*on, closure)
        if key not in made:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(regional_speed, "_mode_now", lambda: "fast")
                patch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
                patch.setattr(regional_speed, "_adjoint_attached", lambda: False)
                patch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
                for name, one in zip(ARMS, on):
                    patch.setenv(name, "1" if one else "0")
                with ruc_tier.ruc_snow_closure_scope(closure):
                    text = ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
            made[key] = processor.library(tmp_path_factory.mktemp("ruc"), text, ("-O1",))
        if made[key] is None:
            pytest.skip("host C++ compiler unavailable")
        return made[key]
    return library


def columns(library, case):
    """The case's column after one step of 20 s."""
    air, damp, top, deep, water, snow, sun, sky, land, exchange = CASES[case]
    c = processor.Columns(library, 1)
    f, pressure, warm = c.field, 98000.0, air + 273.15
    e = damp * 611.2 * np.exp(17.67 * air / (air + 243.5))
    vapour = 0.622 * e / (pressure - e)
    f["tso"][:, 0] = np.interp(c.depth, [0.0, 3.0] if land == 15 else [0.0, 1.0], [top, deep]) + 273.15
    f["soilmois"][:] = water
    c.category["ivgtyp"][:], c.category["isltyp"][:] = land, 16 if land == 15 else 6
    start, rho, cpm = f["tso"][0].copy(), pressure / 287.0 / warm, 1004.5 * (1 + 0.8 * vapour)
    for name, value in dict(soilt=start, tbot=f["tso"][-1].copy(), xland=1.0, xice=float(land == 15), shdmin=5.0, shdmax=90.0,
                            vegfra=0.0 if land == 15 else 70.0, snoalb=0.7, albbck=0.2, alb=0.7 if snow else 0.2, emiss=0.95, lai=2.5,
                            psfc=pressure, p8w=pressure, t3d=warm, qv3d=vapour, rho3d=rho, z3d=20.0, chs=exchange, chs2=1.3 * exchange,
                            cqs2=1.3 * exchange, cpm=cpm, glw=sky, qvg=vapour, qsg=vapour, qsfc=vapour, tsk_save=start, tsk_sea=start,
                            tsnav=min(top, 0.0), soilt1=start, snow=snow, snowh=snow / 200.0, snowc=min(snow / 32.0, 1.0)).items():
        f[name][:] = value
    c.start()
    f["gsw"][:] = sun * (1.0 - f["alb"])
    f["flhc"][:], f["flqc"][:] = cpm * exchange * rho, exchange * rho * f["mavail"]
    c.step(20.0, 1)
    return c


@pytest.mark.parametrize("case", CASES)
def test_the_ground_holds_vapour_as_the_air_counts_it(built, case):
    for vapour in (False, True):
        c = columns(built(vapour, True), case)
        entry = np.interp(float(c.field["soilt"][0]), 173.15 + 0.05 * np.arange(5001), c.tbq.astype(float)) / 0.62198    # e, hPa
        ratio = 0.62198 * entry / (980.0 - entry * vapour)
        assert float(c.field["qsg"][0]) == pytest.approx(ratio, rel=3e-4), (case, vapour)


def test_the_closed_snow_step_counts_it_the_same_way(built):
    """``ruc_snow_closure`` solves the skin of a snow cover by itself, from the same table."""
    for vapour in (False, True):
        c = columns(built(vapour, True, closure=True), "snow")
        entry = np.interp(float(c.field["soilt"][0]), 173.15 + 0.05 * np.arange(5001), c.tbq.astype(float)) / 0.62198
        assert float(c.field["qsg"][0]) == pytest.approx(0.62198 * entry / (980.0 - entry * vapour), rel=3e-4), vapour


def test_a_moist_noon_evaporates_more(built):
    old, new = (float(columns(built(vapour, True), "moist summer noon").field["qfx"][0]) * 2.5e6 for vapour in (False, True))
    assert old > 200.0 and 1.03 < new / old < 1.12, (old, new)


def test_the_skin_gets_the_heat_of_all_the_dew(built):
    left = {}                                                                                         # W/m2 nobody received
    for on in (False, True):
        c = columns(built(True, on), "dewy night")
        c.step(20.0, 2)                         # the first step's skin jumps by a degree or two, and its long-wave is taken along a line
        left[on] = float(c.out["fltot"][0])
    assert abs(left[False]) > 5.0 and abs(left[True]) < 0.3, left


def test_the_skin_gets_the_heat_of_all_the_frost_on_snow(built):
    """THE BREAKAGE: frost on the leaves above a snow cover left the air and heated nothing, 10 W/m2 under 70 percent green cover."""
    left, skin = {}, {}
    for on in (False, True):
        c = columns(built(True, on), "frosty night")
        for number in range(2, 361):                                                                  # two hours, to rest
            c.step(20.0, number)
        left[on], skin[on] = float(c.out["fltot"][0]), float(c.field["soilt"][0])
        assert c.field["snowc"][0] == 1 and float(c.field["qfx"][0]) < 0
    assert left[False] > 5.0 and abs(left[True]) < 0.3 and skin[True] > skin[False] + 0.15, (left, skin)


@needs_compiler
@pytest.mark.parametrize("levels", (9, 6))
def test_what_one_level_gives_the_next_one_gets(tmp_path, levels):
    """Random soils without ice: what the levels gain is what crosses the first layer less what crosses the last."""
    n, dt, z = 400, 1800.0, np.array(LEVELS[levels])     # a long step: a 32-bit temperature moves in 3e-5 K
    rng = np.random.default_rng(3)
    word = lambda value: np.ascontiguousarray(np.broadcast_to(value, (n,)), np.float32)
    capacity = rng.uniform(1.2e6, 3.6e6, (levels, n)).astype(np.float32)                             # J/m3/K of a layer: dry to wet
    conducts = rng.uniform(0.2, 1.8, (levels, n))                                                    # W/m/K
    spread = (conducts / capacity).astype(np.float32)
    start = (290.0 + np.cumsum(rng.uniform(-2.0, 2.0, (levels, n)), axis=0)).astype(np.float32)
    left = {}
    for on in (False, True):
        folder = tmp_path / str(on)
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ruc_tier, "level_heat", lambda: on)
            library = compiled(folder, ruc_tier.ruc_kernel_source(levels))
        end = np.zeros((levels, n), np.float32)
        rest = [np.zeros(n, np.float32) for _ in range(5)]
        # no rain; 1000 hPa, air 293 K with 8 g/kg; sky, exchange, green cover, canopy, evaporation share; skin and its vapour
        launch(library, "ruc_soil_temperature_step", n, spread, capacity, start, *(word(v) for v in (
            0.0, 0.0, 1.0, 293.0, 0.008, 0.95, 300.0, 0.01, 0.01, 1.2, 0.4, 0.9, 0.1, 0.02, 0.5, 0.6, start[0], 0.009)),
            np.full(n, 4, np.int32), np.asarray(processor_table(), np.float32), ctypes.c_float(dt), word(10.0), ctypes.c_float(4.183e6),
            end, *rest, ctypes.c_int(n))
        middle = 0.5 * (start.astype(float) + end)
        crosses = spread[:-1].astype(float) * capacity[:-1] * (middle[:-1] - middle[1:]) / np.diff(z)[:, None]           # W/m2
        own = (capacity[:-2].astype(float) * np.diff(z)[:-1, None] + capacity[1:-1].astype(float) * np.diff(z)[1:, None]) / 2.0
        gained = (own * (end[1:-1].astype(float) - start[1:-1])).sum(axis=0) / dt
        left[on] = gained - (crosses[0] - crosses[-1])
    last = np.abs(own).sum(axis=0).max() * 3.1e-5 / dt                                                # half the last digit of a kelvin
    print(levels, "W/m2 from nothing: before %.1f rms, now %.3f rms" % tuple(np.sqrt(np.mean(left[on] ** 2)) for on in (False, True)))
    assert np.abs(left[True]).max() < 1.5 * last and np.sqrt(np.mean(left[False] ** 2)) > 20.0 * np.sqrt(np.mean(left[True] ** 2))


def test_a_column_with_frost_keeps_wrfs_heat_between_its_levels(built):
    """THE BREAKAGE: where soil freezes the capacity holds the heat of freezing, and the same division there warms the skin by 0.7
    to 1 C in six hours of a cold night: the closed heat step's change, which scored worse on calm winter nights, in every plain run."""
    z = np.array(LEVELS[9])
    for coldest, same in ((270.0, True), (274.0, False)):
        ends = []
        for on in (False, True):
            c = processor.Columns(built(True, on), 1)
            f, start = c.field, np.linspace(coldest, coldest + 8.0, 9)
            cold_case(c, start, np.where(z < 0.2, 0.08, 0.33))
            for number in (1, 2, 3):
                c.step(60.0, number)
            ends.append(f["tso"][:, 0].copy())
        assert np.array_equal(*ends) is same, (coldest, ends[1] - ends[0])


def cold_case(c, soil, water):
    """A clear night without dew over grassland on soil of these temperatures (K) and this water, no snow."""
    f, pressure, warm = c.field, 98000.0, float(soil[0])
    f["tso"][:, 0], f["soilmois"][:, 0] = soil, water
    c.category["ivgtyp"][:], c.category["isltyp"][:] = 10, 6
    rho, cpm = pressure / 287.0 / warm, 1004.5
    for name, value in dict(soilt=warm, tbot=soil[-1], xland=1.0, xice=0.0, shdmin=5.0, shdmax=90.0, vegfra=30.0, snoalb=0.7, albbck=0.2,
                            alb=0.2, emiss=0.95, lai=0.5, psfc=pressure, p8w=pressure, t3d=warm, qv3d=0.001, rho3d=rho, z3d=20.0,
                            chs=0.003, chs2=0.004, cqs2=0.004, cpm=cpm, glw=200.0, qvg=0.001, qsg=0.003, qsfc=0.001, tsk_save=warm,
                            tsk_sea=warm, tsnav=0.0, soilt1=warm, snow=0.0, snowh=0.0, snowc=0.0).items():
        f[name][:] = value
    c.start()
    f["gsw"][:] = 0.0
    f["flhc"][:], f["flqc"][:] = cpm * 0.003 * rho, 0.003 * rho * f["mavail"]


def processor_table():
    from woof.core.ruc import ruc_saturation_table
    return ruc_saturation_table()


def test_both_are_the_default_and_wrfs_where_a_run_is_wrfs(monkeypatch):
    for name in ARMS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(regional_speed.FAST_DEFAULTS_ENV, raising=False)
    mode, adjoint = ["fast"], [False]
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: mode[0])
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: adjoint[0])
    said = dict(zip(ARMS, ("ruc_vapour_entry", "ruc_level_heat(x1, x2")))

    def on():
        text = ruc_tier.ruc_fused_source(9, fast_libm=False)
        for name in ARMS:
            assert ((name, 1) in ruc_tier.ruc_module_defines(9)) == (said[name] in text), name
        return [name for name in ARMS if said[name] in text]

    assert on() == []
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert on() == list(ARMS)
    for name in ARMS:
        monkeypatch.setenv(name, "0")
        assert on() == [other for other in ARMS if other != name]
        monkeypatch.delenv(name)
    adjoint[0] = True
    assert on() == []
    adjoint[0], mode[0] = False, "strict"
    assert on() == []
    assert set(ARMS) <= set(regional_speed.FIXES_ON_BY_DEFAULT_ENVS)
