"""RUC's soil, snow and sea ice gain the heat that enters them (ruc_tier.heat_books), on the text a card compiles.  CPU only."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

import ruc_on_processor as processor
from woof.core import regional_speed, ruc_tier

FUSION, SPREAD, WATER, SNOW = 3.35e8, 2.083e6, 4.183e6, 2090.0        # J/m3, J/m3/K, J/m3/K, J/kg/K
FORMS = [("wrf_45", 9), ("wrf_461", 9), ("wrf_45", 6)]
#: air C, soil C at 0 and below 1 m, water m3/m3, snow mm, sun and sky W/m2
LAND = {
    "thin snow on warm ground, clear cold night": (-15.0, 1.0, 1.0, 0.25, 2.0, 0.0, 180.0),
    "10 mm of snow on warm ground, clear cold night": (-15.0, 1.0, 1.0, 0.25, 10.0, 0.0, 180.0),
    "40 mm of snow on warm ground, clear cold night": (-15.0, 1.0, 1.0, 0.25, 40.0, 0.0, 180.0),
    "bare wet ground that freezes": (-5.0, 0.85, 0.85, 0.30, 0.0, 0.0, 220.0),
    "frozen bare ground that thaws in the sun": (2.0, -5.0, -5.0, 0.30, 0.0, 600.0, 250.0),
    "drying ground at noon": (30.0, 33.0, 22.0, 0.15, 0.0, 900.0, 380.0),
    "patchy snow that melts in the sun": (5.0, 2.0, 2.0, 0.25, 5.0, 500.0, 300.0),
    "10 mm of snow on frozen ground, sun": (4.0, -4.0, -4.0, 0.25, 10.0, 500.0, 300.0),
}
ICE = {
    "bare sea ice, cold night": (-25.0, -10.0, -1.75, 1.0, 0.0, 0.0, 200.0),
    "20 mm of snow on sea ice, cold night": (-25.0, -10.0, -1.75, 1.0, 20.0, 0.0, 200.0),
    "20 mm of snow on sea ice, sun": (2.0, -3.0, -1.75, 1.0, 20.0, 600.0, 290.0),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The fused RUC of a fast WOOF-ArWen door as a processor library, by snow form, soil levels and heat."""
    cache = {}

    def library(snow, levels, heat, still, spp=False):
        key = (snow, levels, heat, still, spp)
        if key not in cache:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(regional_speed, "_mode_now", lambda: "fast")
                patch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
                for name in (ruc_tier.CANOPY_DRIP_ENV, ruc_tier.GROUND_COVER_ENV, ruc_tier.SNOW_BOOKS_ENV, ruc_tier.SOIL_BOOKS_ENV):
                    patch.setenv(name, "1")
                patch.setenv(ruc_tier.HEAT_BOOKS_ENV, "1" if heat else "0")
                for name in () if heat else (ruc_tier.LEVEL_HEAT_ENV, ruc_tier.GROUND_VAPOUR_ENV):
                    patch.setenv(name, "0")                  # beside the closed step stands WRF's own form, without the repairs of 3.1
                text = ruc_tier.ruc_fused_source(levels, snow=snow, fast_libm=False, spp=spp)
            cache[key] = processor.library(tmp_path_factory.mktemp("ruc"), hold_water(text) if still else text, ("-O1",))
        if cache[key] is None:
            pytest.skip("host C++ compiler unavailable")
        return cache[key]
    return library


def hold_water(text):
    """The soil's water stays where it is, so that a level's heat is its temperature and its ice alone."""
    def held(call):
        a = [word.strip() for word in call[1].split(",")]
        return (f"{{ ruc_soil_moisture_step({call[1]}); for (int k = 0; k < RUC_NZS; ++k) {{ "
                f"{a[25]}[k * n + c] = {a[4]}[k * n + c]; {a[26]}[k * n + c] = {a[5]}[k * n + c]; }} }}")
    text, calls = re.subn(r"ruc_soil_moisture_step\((a[^;]*)\);", held, text)
    assert calls == 3                                        # bare part, bare cell, under snow
    return text


class Run:
    """Every case of a table as one column each, grass on loam or sea ice."""

    def __init__(self, library, levels, table, *, green=40.0):
        self.c = processor.Columns(library, len(table), levels)
        f, air, depth = self.c.field, None, self.c.depth.astype(float)
        air, top, deep, water, snow, self.sun, sky = np.asarray(list(table.values()), float).T
        self.ice = water[0] == 1.0
        soil = np.stack([np.interp(depth, [0.0, 3.0] if self.ice else [0.0, 1.0], pair) for pair in zip(top, deep)], axis=1)
        f["tso"][:] = soil + 273.15
        if self.ice:
            f["tso"][-1] = 271.4
        f["soilmois"][:] = water
        self.c.category["ivgtyp"][:], self.c.category["isltyp"][:] = (15, 16) if self.ice else (10, 6)
        pressure, warm = 95000.0, air + 273.15
        vapour = 0.7 * 0.622 * 611.2 * np.exp(17.67 * air / (air + 243.5)) / pressure
        self.rho, self.cpm, self.exchange = pressure / 287.0 / warm, 1004.5 * (1 + 0.8 * vapour), 0.012
        start = f["tso"][0].copy()
        values = dict(soilt=start, tbot=f["tso"][-1].copy(), xland=1.0, xice=float(self.ice), shdmin=5.0, shdmax=60.0, vegfra=0.0 if self.ice else green,
                      snoalb=0.7, albbck=0.55 if self.ice else 0.2, alb=np.where(snow > 0, 0.7, 0.55 if self.ice else 0.2), emiss=0.95, lai=1.0,
                      psfc=pressure * 1.002, p8w=pressure, t3d=warm, qv3d=vapour, rho3d=self.rho, z3d=20.0, chs=self.exchange,
                      chs2=1.3 * self.exchange, cqs2=1.3 * self.exchange, cpm=self.cpm, glw=sky, qvg=vapour, qsg=vapour, qsfc=vapour,
                      tsk_save=start, tsk_sea=start, tsnav=np.minimum(start - 273.15, 0.0), soilt1=start, snow=snow, snowh=snow / 200.0,
                      snowc=np.minimum(snow / 32.0, 1.0))
        for name, value in values.items():
            f[name][:] = value
        self.c.start()
        self.step_number, self.dt, self.spp = 0, 12.0, None
        edge = np.r_[0.0, 0.5 * (depth[1:] + depth[:-1])]
        self.thick, self.gap = np.diff(edge)[:, None], depth[-1] - depth[-2]
        table = self.c.tables
        self.full, self.residual, self.rock = (float(table[name][5]) for name in ("maxsmc", "drysmc", "hc"))

    def state(self, whole=True):
        f = self.c.field
        rest = f["keepfr3dflag"].astype(float)
        t = f["tso"].astype(float) - 273.15 + (np.where(np.abs(rest) < 1e-4, rest, 0.0) if whole and not self.ice else 0.0)
        water, ice = f["soilmois"].astype(float), np.maximum(f["soilmois"].astype(float) - f["sh2o"], 0.0)
        return t[:-1], water[:-1], ice[:-1], f["snow"].astype(float) * SNOW * f["tsnav"].astype(float)

    def step(self):
        f = self.c.field
        self.step_number += 1
        f["gsw"][:] = self.sun * (1.0 - f["alb"])
        f["flhc"][:] = self.cpm * self.exchange * self.rho
        f["flqc"][:] = self.exchange * self.rho * f["mavail"]
        self.c.step(self.dt, self.step_number, spp=self.spp)

    def books(self, steps, whole=True):
        """W/m2 that the levels and the pack gained beyond what entered them (GRDFLX, which leaves out what melts snow), step by step."""
        left = []
        for _ in range(steps):
            before = self.state(whole)
            self.step()
            after = self.state(whole)
            if self.ice:                                      # ruc_snow_preparation's sea ice, 2.26 W/m/K, and the sea under it
                hold = (2115.85 + 7.7948 * before[0]) * (917.6 / (1.0 - 0.000165 * before[0]))
                gained = hold * (after[0] - before[0])
                sea = 2.260872 * (271.4 - 273.15 - 0.5 * (after[0][-1] + before[0][-1])) / self.gap
            else:
                hold = (1.0 - self.full) * self.rock * 1.0e6 + before[1] * WATER + (self.full - before[1]) * 1004.5 * 1.2
                ice = [np.where(state[0] > 0.0, 0.0, state[2]) for state in (before, after)]
                gained = hold * (after[0] - before[0]) - ice[1] * (FUSION + SPREAD * after[0]) + ice[0] * (FUSION + SPREAD * before[0])
                sea = 0.0
            left.append(((gained * self.thick).sum(axis=0) + after[3] - before[3]) / self.dt + self.c.field["grdflx"] - sea)
        return np.asarray(left)


@pytest.mark.parametrize("snow,levels", FORMS)
def test_soil_and_snow_gain_what_enters_them(built, snow, levels):
    """Two hours of each case: the books close to a tenth of a watt, where the pinned form is hundreds of watts out.  The last
    digit of a 32-bit temperature at 30 C is 0.2 W/m2 in the half metres of the six-level grid."""
    left = Run(built(snow, levels, True, True), levels, LAND).books(600)[1:]
    assert np.abs(left.mean(axis=0)).max() < (0.1 if levels == 9 else 0.3), dict(zip(LAND, left.mean(axis=0).round(3)))
    assert np.abs(left).max() < 2.0, dict(zip(LAND, np.abs(left).max(axis=0).round(2)))


def test_the_pinned_form_does_not(built):
    left = Run(built("wrf_45", 9, False, True), 9, LAND).books(600, whole=False)[1:].mean(axis=0)
    out = dict(zip(LAND, left))
    for case in list(LAND)[:5]:
        assert abs(out[case]) > 25.0, out


@pytest.mark.parametrize("snow", ["wrf_45", "wrf_461"])
def test_sea_ice_gains_what_enters_it(built, snow):
    """To what a 32-bit kelvin can hold of 3 m of ice."""
    left = Run(built(snow, 9, True, False), 9, ICE).books(600)[1:]
    assert np.abs(left.mean(axis=0)).max() < 1.0, dict(zip(ICE, left.mean(axis=0).round(3)))
    old = Run(built(snow, 9, False, False), 9, ICE).books(600, whole=False)[1:].mean(axis=0)
    assert abs(old[1]) > 25.0


@pytest.mark.parametrize("snow", ["wrf_45", "wrf_461"])
def test_snow_melts_with_the_heat_it_is_given(built, snow):
    """SNOH is what the cell's snow takes to melt; ACSNOM is the melt.  Patchy snow used to melt on a part of it."""
    ratio = {}
    for heat in (True, False):
        run, heat_in = Run(built(snow, 9, heat, False), 9, {"patchy": LAND["patchy snow that melts in the sun"]}), 0.0
        while run.c.field["snow"][0] > 1.0 and run.step_number < 2000:
            run.step()
            heat_in += float(run.c.out["snoh"][0]) * run.dt
        ratio[heat] = heat_in / 3.35e5 / float(run.c.field["snom"][0])
    assert ratio[True] == pytest.approx(1.0, abs=0.01), ratio
    assert snow == "wrf_461" or ratio[False] < 0.7, ratio


#: air C, ground C, snow mm, sky W/m2: the ground's temperature lies within the range of the air's
STILL = {"bare ground": (LAND, 12.0, 0.15, 0.0, 340.0), "40 mm of snow": (LAND, -8.0, 0.25, 40.0, 240.0), "patches of 5 mm": (LAND, -3.0, 0.25, 5.0, 270.0),
         "bare sea ice": (ICE, -8.0, 1.0, 0.0, 240.0), "snow on sea ice": (ICE, -8.0, 1.0, 20.0, 240.0)}


@pytest.mark.parametrize("snow", ["wrf_45", "wrf_461"])
def test_new_snow_a_foot_deep_covers_the_ground_it_lies_on(built, snow):
    """22 mm of new snow, 33 cm deep, hide 0.7 of a cell from the sky and all of its ground: the soil under them gave 150 W/m2
    to a clear night of -14 C when what shows above the snow was solved as open ground.  Thin old snow stays patches."""
    night = {"new and deep": (-14.0, -0.5, 1.0, 0.30, 22.0, 0.0, 185.0), "whole cover": (-14.0, -0.5, 1.0, 0.30, 60.0, 0.0, 185.0),
             "old and thin": (-14.0, -0.5, 1.0, 0.30, 5.0, 0.0, 185.0)}
    run = Run(built(snow, 9, True, False), 9, night)
    f = run.c.field
    f["snowh"][:] = 22.0 / 67.0, 60.0 / 98.0, 5.0 / 350.0
    given = []
    for step in range(1800):                                  # six hours
        run.step()
        given.append(f["grdflx"].astype(float))              # W/m2, from the ground to the air
    first, last = np.mean(given[:300], axis=0), np.mean(given[-300:], axis=0)
    assert last[0] < 30.0 and last[2] > 60.0, (snow, first, last)
    assert 0.05 < f["snowc"][2] < 0.75 and (0.6 < f["snowc"][0] < 0.75 or snow == "wrf_461"), f["snowc"]


@pytest.mark.parametrize("case", STILL)
def test_ground_and_air_of_one_potential_temperature_exchange_no_heat(built, case):
    """The first level is at 10 m, where air of the ground's potential temperature is 0.098 K colder than the ground.  WRF's form
    has no flux between equal temperatures."""
    _, ground, water, snow, sky = STILL[case]
    for heat, colder in ((True, 9.81 / 1004.5 * 10.0), (False, 0.0)):
        table = {air: (air, ground, ground if water < 1.0 else -1.75, water, snow, 0.0, sky) for air in ground + np.linspace(-3.0, 3.0, 13)}
        run = Run(built("wrf_461", 9, heat, False), 9, table)
        for _ in range(20):
            run.step()
        flux, gap = run.c.out["hfx"].astype(float), run.c.field["soilt"].astype(float) - run.c.field["t3d"]
        order = np.argsort(flux)
        assert flux.min() < -5.0 and flux.max() > 5.0
        assert np.interp(0.0, flux[order], gap[order]) == pytest.approx(colder, abs=0.004)


def test_a_start_split_for_another_soil_costs_the_ground_no_heat(built):
    """``ruclsminit`` splits the start's water for a cell's main soil class, the step for the mean of its classes
    (``mosaic_soil``).  In an HRRR start of 15 Dec 2025 (Kansas, 3 km) the first step paid for the difference in heat: ground
    at -7 C fell to -14 C in an hour, or rose by 3 C where the start held no ice."""
    table = {"frozen ground at night": (-8.0, -7.0, -5.0, 0.25, 0.0, 0.0, 230.0)}
    library = built("wrf_45", 9, True, False)
    after = []
    for share in (None, 0.0, 0.7):                            # the start's own ice; none; 70 % of the water
        run = Run(library, 9, table)
        f = run.c.field
        if share is not None:
            f["sh2o"][:] = f["soilmois"] * (1.0 - share)
            f["smfr3d"][:] = f["soilmois"] * share / 0.9
        run.step()
        after.append([f[name].copy() for name in ("tso", "sh2o", "soilt")])
    for other in after[1:]:
        assert np.abs(other[0] - after[0][0]).max() < 0.02 and np.abs(other[2] - after[0][2]).max() < 0.02
        assert np.abs(other[1] - after[0][1])[:-1].max() < 1e-3
    # Later the ice is the ground's own: water frozen from outside is paid for
    run = Run(library, 9, table)
    run.step()
    f = run.c.field
    warm = f["tso"].copy()
    f["sh2o"][:] = f["soilmois"]
    f["smfr3d"][:] = 0.0
    run.step()
    assert (f["tso"] - warm)[1:4].min() > 0.5


def test_a_start_with_its_frozen_soil_repaired_gains_no_heat_from_nothing(built):
    """HRRR's column of 15 Dec 2025 in Kansas, as published and repaired (woof.ingest.frozen_soil), bare and under 20 mm of
    snow.  The first steps gain what enters them, the split into water and ice costs no heat, and no level jumps."""
    from woof.ingest import frozen_soil

    # the lowest two are equal, so that no heat rises from the fixed bottom level into the sum
    published = np.array([-7.0, -6.6, -4.4, -3.5, 1.9, 6.0, 8.9, 11.0, 11.0])
    snow = np.array([0.0, 20.0])
    table = {f"{water:g} mm": (-8.0, -7.0, -5.0, 0.25, water, 0.0, 230.0) for water in snow}
    library = built("wrf_45", 9, True, True)
    for repaired in (False, True):
        run = Run(library, 9, table)
        f, column = run.c.field, np.repeat(published[:, None] + 273.15, 2, axis=1)
        if repaired:
            column = frozen_soil.repair_temperature(column, run.c.depth.astype(float),
                                                    frozen_soil.repair_row("NCEP HRRR Model", key="map_sources"), cells=True)
        f["tso"][:] = column
        for name in ("soilt1", "tbot"):
            f[name][:] = f["tso"][0 if name == "soilt1" else -1]
        # A start states no ice of its own; the first step takes the split its temperature asks, without heat.
        f["sh2o"][:], f["smfr3d"][:] = f["soilmois"], 0.0
        run.step()
        after = f["tso"].astype(float) - column
        assert np.abs(after[2:]).max() < 0.25, after.round(2)
        left = run.books(20)
        assert np.abs(left).max() < 2.0 and np.abs(left.mean(axis=0)).max() < 0.5, left.round(2)
        ice = (f["soilmois"].astype(float) - f["sh2o"])[2:4]
        assert (ice > 0.0).all()


def test_a_member_with_perturbed_soil_keeps_its_books(built):
    """spp_lsm = 1 (woof.core.ruc_spp) runs the same step: a pattern of zero is the plain run word for word, another one moves
    the water and leaves the heat closed."""
    shape = (9, len(LAND))
    runs = {}
    for name, wave in (("plain", None), ("zero", 0.0), ("wet", 0.4)):
        run = runs[name] = Run(built("wrf_461", 9, True, False, wave is not None), 9, LAND)
        if wave is not None:
            run.spp = np.full(shape, wave, np.float32), np.zeros(shape, np.float32)
        for _ in range(60):
            run.step()
    for name, value in runs["plain"].c.field.items():
        np.testing.assert_array_equal(runs["zero"].c.field[name], value, err_msg=name)
    assert (runs["wet"].c.field["soilmois"] != runs["plain"].c.field["soilmois"]).any(axis=0).sum() > 5   # not the dry ground
    assert (runs["wet"].spp[1] >= 0).all() and (runs["wet"].spp[1] > 0).any(axis=0).sum() > 5 and not runs["zero"].spp[1].any()
    still = Run(built("wrf_461", 9, True, True, True), 9, LAND)
    still.spp = np.full(shape, 0.4, np.float32), np.zeros(shape, np.float32)
    left = still.books(300)[1:]
    assert np.abs(left.mean(axis=0)).max() < 0.1, dict(zip(LAND, left.mean(axis=0).round(3)))


def test_a_level_holds_the_ice_its_temperature_asks(built):
    """RUC's curve of unfrozen water, at the level's own temperature; none above 0 C."""
    run = Run(built("wrf_45", 9, True, False), 9, LAND)
    for _ in range(900):
        run.step()
    t, water, ice, _ = run.state()
    psis, power = float(run.c.tables["satpsi"][5]), float(run.c.tables["bb"][5])
    below = np.maximum(-t, 1e-6)
    curve = run.full * (below / ((273.15 - below) * 9.81 * psis / 3.35e5)) ** (-1.0 / power)
    wet = np.minimum(curve, water)
    cold = (t < -0.05) & (ice > 0.002)
    assert cold.sum() > 10 and np.abs(water - ice - wet)[cold].max() < 0.004
    assert (ice[t > 0.002] < 1e-5).all()


def test_a_run_cut_in_two_is_the_run(built):
    """All the step remembers is in the restart's fields."""
    whole = Run(built("wrf_45", 9, True, False), 9, LAND)
    for _ in range(80):
        whole.step()
    first = Run(built("wrf_45", 9, True, False), 9, LAND)
    for _ in range(40):
        first.step()
    second = Run(built("wrf_45", 9, True, False), 9, LAND)
    for name, value in first.c.field.items():
        second.c.field[name][:] = value
    second.step_number = 40
    for _ in range(40):
        second.step()
    for name, value in whole.c.field.items():
        np.testing.assert_array_equal(second.c.field[name], value, err_msg=name)


def test_the_heat_books_run_only_when_they_are_asked_for(monkeypatch):
    """Off in a plain fast run too; without the word every run compiles the text it compiled before, and so do the leaf
    kernels the array form calls."""
    name = ruc_tier.HEAT_BOOKS_ENV
    for other in (name, ruc_tier.SNOW_BOOKS_ENV, ruc_tier.SOIL_BOOKS_ENV, ruc_tier.CANOPY_DRIP_ENV, ruc_tier.GROUND_COVER_ENV,
                  regional_speed.FAST_DEFAULTS_ENV):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)

    def on():
        text = ruc_tier.ruc_fused_source(9, fast_libm=False)
        assert ("ruc_heat_solve" in text) == ruc_tier.heat_books() == (name in text)
        assert name not in ruc_tier.ruc_kernel_source(9) and "ruc_heat_" not in ruc_tier.ruc_kernel_source(9)
        return ruc_tier.heat_books()
    assert not on()
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    assert not on()
    monkeypatch.setenv(name, "0")
    assert not on()
    monkeypatch.setenv(name, "1")
    assert on()
    monkeypatch.setenv(ruc_tier.SNOW_BOOKS_ENV, "0")          # a pack that loses water nobody receives cannot keep its heat
    with pytest.raises(ValueError, match=ruc_tier.SNOW_BOOKS_ENV):
        ruc_tier.heat_books()
    monkeypatch.delenv(ruc_tier.SNOW_BOOKS_ENV)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    with pytest.raises(ValueError, match="refused under strict"):
        ruc_tier.heat_books()
    monkeypatch.delenv(name)
    assert not on()


def test_every_other_run_compiles_the_text_it_compiled():
    """The arm of a run without the heat step is WRF's text, unmoved: the digests with every guard off (the root depth search leaves its loop one way only)."""
    from woof.core.kernels import _KDIR
    assert not ruc_tier.heat_books()
    pinned = {"ruc.cu": "f435298be63975bee606873f5aba969e4faae0ed1a506a8da9a973cca9dc10e2", "ruc_fused_sfctmp.cuh": "767102b293783e84887b0c5ffec1e7409a35cf014f61f157a6a9b5c057126d2f", "ruc_fused_driver.cuh": "15cafbf6c76d3b369145143e1eff9774870c679e164a41e540571f4e607a99f8"}
    for name, digest in pinned.items():
        text = ruc_tier.resolve_ruc_guards((_KDIR / name).read_text(encoding="utf-8"), fused=True)
        assert hashlib.sha256(text.encode()).hexdigest() == digest, name
