"""RUC's bare ground (woof.hex.mpasphys.rrfs.ruc_ground_step), through this package's own RUC source, one column at a time.

THE BREAKAGE: the skin's saturation was 0.622 e/p, 2 to 8 % under the mixing ratio of saturated air, so wet ground in the sun
gave 5 to 10 % too little vapour; heat that crossed from dry into wet soil came out of nothing or was lost, up to 20 W/m2; and
a dewy skin got a quarter of the heat that the dew it took from the air sets free, and a snow cover with leaves above it a
part of its frost's.
"""
import shutil

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_ground_step as ground
from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from test_ruc_snow_forms import CASE, host_library
from test_ruc_water import DT, ZS, column

DEPTH = np.diff(np.r_[0, 0.5 * (ZS[1:] + ZS[:-1]), 3.0])
XLV, SIGMA, CP, RHO, EXCHANGE = 2.5e6, 5.67051e-8, 1004.5, 1.2, 0.012            # of test_ruc_water.column
SUN = dict(soil_k=300.0, wet=0.35, soil=6, kelvin=303, vapour=0.014, sun=800, longwave=400)
NIGHT = dict(soil_k=295.0, wet=0.05, soil=1, kelvin=290, vapour=0.006, sun=0, longwave=300)
DEW = dict(soil_k=289, wet=0.10, green=80.0, soil=6, kelvin=290, vapour=0.012, sun=0, longwave=300)
FROST = dict(soil_k=262, wet=0.25, snow_mm=40, kelvin=266, vapour=0.0022, sun=0, longwave=220)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    built = {}

    def make(word, heat="ruclsm"):
        if (word, heat) not in built:
            built[word, heat] = host_library(tmp_path_factory.mktemp(f"{word}-{heat}"),
                                             ruc.forecast_source("fast", "hrrr", None, "whole", heat, "ruclsm", word))
        return built[word, heat]
    return make


def soil(kind, water):
    """Conductivity and heat capacity between the levels, from RUC's soil table (Johansen 1975, McCumber and Pielke 1981)."""
    words = CASE["tables"].view(np.float32)
    capacity, full, quartz = (float(words[at + kind - 1]) for at in (672, 702, 882))
    mean = 0.5 * (water[1:] + water[:-1])
    gravel = 2700.0 * (1 - full)
    dry = (0.135 * gravel + 64.7) / (2700.0 - 0.947 * gravel)
    solid = 7.7 ** quartz * (2.0 if quartz > 0.2 else 3.0) ** (1 - quartz)
    wet = solid ** (1 - full) * 0.57 ** full
    return ((np.log10(np.maximum(0.101, mean / full)) + 1) * (wet - dry) + dry,
            (1 - full) * capacity * 1e6 + mean * 4.183e6 + (full - mean) * CP * 1.2)


@pytest.mark.parametrize("heat", ["ruclsm", "whole"])
def test_wet_ground_in_the_sun_is_saturated_with_the_vapour_of_saturated_air(library, heat):
    pinned, corrected = ({} for _ in ground.FORMS)
    for word, out in (("ruclsm", pinned), ("corrected", corrected)):
        state, step = column(library(word, heat), **SUN)
        for number in range(1, 151):
            step(number)
        out.update({name: float(state[name][0]) for name in ("soilt", "qsg", "qfx")})
        over = 611.53 * np.exp(17.67 * (out["soilt"] - 273.15) / (out["soilt"] - 29.65))      # Pa at the skin
        out["ratio"], out["share"] = 0.62198 * over / (98000 - over), 0.62198 * over / 98000
    assert pinned["qsg"] == pytest.approx(pinned["share"], rel=2e-3) and pinned["qsg"] < 0.97 * pinned["ratio"]
    assert corrected["qsg"] == pytest.approx(corrected["ratio"], rel=2e-3)
    assert 1.02 < corrected["qfx"] / pinned["qfx"] < 1.10 and corrected["soilt"] < pinned["soilt"]


@pytest.mark.parametrize("dry, least", [(slice(0, 4), 5.0), (slice(4, 9), 15.0)], ids=["dry on wet", "wet on dry"])
def test_heat_that_crosses_between_dry_and_wet_soil_is_kept(library, dry, least):
    """What 1, 4, 10 and 30 cm gain in an hour of night less what crosses their two sides, W/m2. (Deeper, a step of
    binary32 at 290 K is itself 1 to 3 W/m2 of a level's heat.)"""
    gap, left_over = np.diff(ZS), {}
    for word in ground.FORMS:
        state, step = column(library(word), **NIGHT)
        water = np.full(9, 0.33)
        water[dry] = 0.05
        state["soilmois"][:, 0] = state["sh2o"][:, 0] = water
        state["tso"][:, 0] = 290 + 12 * np.sin(np.linspace(0, np.pi, 9))
        left = np.zeros(7)
        for number in range(1, 301):
            before, water = state["tso"][:, 0].astype(float).copy(), state["soilmois"][:, 0].astype(float).copy()
            step(number)
            after = state["tso"][:, 0].astype(float)
            conductivity, capacity = soil(1, water)
            level = (capacity[:-1] * gap[:-1] + capacity[1:] * gap[1:]) / (gap[:-1] + gap[1:])
            down = -conductivity / gap * 0.5 * (np.diff(before) + np.diff(after))
            left += (level * DEPTH[1:8] * (after - before)[1:8] - (down[:-1] - down[1:]) * DT) / 3600.0
        left_over[word] = np.abs(left[:4]).max()
    assert left_over["ruclsm"] > least and left_over["corrected"] < 0.4, left_over


def test_a_column_with_frost_keeps_the_pinned_heat_between_its_levels(library, tmp_path, monkeypatch):
    """THE BREAKAGE: where soil freezes the capacity holds the heat of freezing, and the same division there warmed a cold
    night's skin by 2 C: the closed step's change, which scored worse on calm winter nights, in every plain run."""
    monkeypatch.setattr(ground, "_LEVEL", "")
    without = host_library(tmp_path, ruc.forecast_source("fast", "hrrr", None, "whole", "ruclsm", "ruclsm", "corrected"))
    monkeypatch.undo()
    for coldest, same in ((270.0, True), (274.0, False)):
        ends = []
        for built in (library("corrected"), without):
            state, step = column(built, **{**NIGHT, "soil_k": coldest + 8, "kelvin": coldest + 2})
            state["soilmois"][:, 0] = np.where(ZS < 0.2, 0.08, 0.33)
            state["tso"][:, 0] = np.linspace(coldest, coldest + 8, 9)
            state["soilt"][0] = coldest
            state["sh2o"][:, 0] = np.where(state["tso"][:, 0] < 273.15, 0.04, state["soilmois"][:, 0])
            for number in range(1, 4):
                step(number)
            ends.append(state["tso"][:, 0].copy())
        assert np.array_equal(*ends) is same, (coldest, ends)


def drift(built, *, days=1.0, snow_mm=0.0, top=299.0, deep=291.0):
    """How far each level stands from the same equations in 64 bits under the same surface level, C, after ``days``."""
    gap = np.diff(ZS)
    state, step = column(built, **{**NIGHT, "soil_k": top, "kelvin": top - 5.0, "wet": 0.2}, snow_mm=snow_mm)
    state["tso"][:, 0] = np.linspace(top ** 2, deep ** 2, 9) ** 0.5
    exact = state["tso"][:, 0].astype(float).copy()
    for number in range(1, int(days * 86400 / DT) + 1):
        water = state["soilmois"][:, 0].astype(float).copy()
        step(number)
        conductivity, capacity = soil(1, water)
        level = (capacity[:-1] * gap[:-1] + capacity[1:] * gap[1:]) / (gap[:-1] + gap[1:]) * DEPTH[1:8]
        passes = 0.5 * DT * conductivity / gap
        matrix, right = np.zeros((9, 9)), exact.copy()
        matrix[0, 0] = matrix[8, 8] = 1.0
        right[0] = state["tso"][0, 0]
        for k in range(1, 8):
            up, down = passes[k - 1] / level[k - 1], passes[k] / level[k - 1]
            matrix[k, k - 1:k + 2] = -up, 1 + up + down, -down
            right[k] += up * (exact[k - 1] - exact[k]) - down * (exact[k] - exact[k + 1])
        exact = np.linalg.solve(matrix, right)
    return state["tso"][:, 0].astype(float) - exact


def test_deep_soil_does_not_drift_by_rounding(library, tmp_path, monkeypatch):
    """THE BREAKAGE: 1.6 m down a 20 s step changes a level by 1e-6 C and a 32-bit kelvin near 290 holds steps of 3e-5, so the
    level moved 0.1 C a day by rounding and 0.2 to 0.6 C in ten days."""
    monkeypatch.setattr(ground, "_keep_the_rest", lambda source: source)
    rounded = host_library(tmp_path, ruc.forecast_source("fast", "hrrr", None, "whole", "ruclsm", "ruclsm", "corrected"))
    monkeypatch.undo()
    before, after = drift(rounded), drift(library("corrected"))
    assert np.abs(before[6:8]).max() > 0.02, before
    assert np.abs(after[1:]).max() < 0.004, (before, after)


def test_the_skin_receives_the_heat_of_all_the_dew(library):
    """Radiation, air, vapour, soil and the skin's own store, W/m2: nothing is left over."""
    left_over, dew = {}, {}
    for word in ground.FORMS:
        state, step = column(library(word), **DEW)
        for number in range(1, 151):
            step(number)
        before, water = float(state["soilt"][0]), state["soilmois"][:, 0].astype(float).copy()
        held = float(state["qvg"][0])
        step(151)
        skin, emissivity = float(state["soilt"][0]), float(state["emiss"][0])
        _, capacity = soil(6, water)
        radiation = emissivity * (DEW["longwave"] - SIGMA * before ** 3 * 0.5 * (before + skin) )
        air = 0.5 * 10.0 / DT * RHO * (CP * (skin - before) + XLV * (float(state["qvg"][0]) - held))
        store = 0.5 * capacity[0] * 0.01 * (skin - before) / DT
        dew[word] = XLV * float(state["qfx"][0])
        left_over[word] = (radiation - EXCHANGE * CP * RHO * (skin - DEW["kelvin"]) - dew[word] + float(state["grdflx"][0]) - store - air)
    assert all(value < -20 for value in dew.values()), dew
    assert left_over["ruclsm"] > 0.4 * -dew["ruclsm"] and abs(left_over["corrected"]) < 0.5, (left_over, dew)


@pytest.mark.parametrize("green, least", [(0.0, None), (30.0, 4.0), (80.0, 12.0)])
def test_the_skin_receives_the_heat_of_all_the_frost_on_snow(library, green, least):
    """THE BREAKAGE: frost on the leaves above a snow cover left the air and heated nothing: 5 of 21 W/m2 at 30 % green, 14 of
    23 at 80 %, and the skin 0.2 to 0.5 C too cold. A night long enough to come to rest: air, sky, snow and frost close."""
    left_over, skins, latent = {}, {}, XLV + 3.35e5
    for word in ground.FORMS:
        state, step = column(library(word), **FROST, green=green)
        for number in range(1, 2401):
            step(number)
        skin, frost = float(state["soilt"][0]), latent * float(state["qfx"][0])
        radiation = float(state["emiss"][0]) * (FROST["longwave"] - SIGMA * skin ** 4)
        left_over[word] = radiation - EXCHANGE * CP * RHO * (skin - FROST["kelvin"]) - frost + float(state["grdflx"][0])
        skins[word] = skin
        assert frost < -15 and state["snowc"][0] == 1
    assert abs(left_over["corrected"]) < 0.5, left_over
    if least is None:
        assert abs(left_over["ruclsm"]) < 0.5 and abs(skins["corrected"] - skins["ruclsm"]) < 0.02, (left_over, skins)
    else:
        assert left_over["ruclsm"] > least and skins["corrected"] > skins["ruclsm"] + 0.1, (left_over, skins)


def test_the_form_is_a_word_of_its_own(monkeypatch):
    monkeypatch.delenv(ground.FORM_ENV, raising=False)
    assert (ground.form(), ground.form(numerics="strict")) == ("corrected", "ruclsm")
    monkeypatch.setenv(ground.FORM_ENV, "ruclsm")
    assert ground.form() == "ruclsm"
    monkeypatch.setenv(ground.FORM_ENV, "yes")
    with pytest.raises(ValueError, match="is not one of"):
        ground.form()
    monkeypatch.delenv(ground.FORM_ENV)
    assert ruc.forecast_source("strict") == ruc.CUDA_SOURCE and "ruc_saturated" in ruc.forecast_source("fast")
