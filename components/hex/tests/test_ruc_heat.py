"""RUC's soil and snow keep the heat that enters them (woof.hex.mpasphys.rrfs.ruc_heat), through this package's own RUC source.

THE BREAKAGE: 2 mm of snow on 1 C soil under air of -15 C. In five hours 204 W/m2 left through the top while the soil's
levels cooled and froze by 747 W/m2, and the skin fell 3 C too far; bare wet soil that froze gave up 234 W/m2 and lost 13.
"""
import ctypes
import hashlib
import re

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_heat as heat
from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from test_ruc_snow_forms import host_library
from test_ruc_water import CASE, DT, LAYER_MM, ZS, column

ZERO_C = float(np.float32(273.15))
#: By soil class: heat capacity of the dry matter (J/m3/K), pores, water that never leaves them.
SOIL = {3: (1.34e6, 0.435, 0.041), 6: (1.21e6, 0.451, 0.05), 8: (1.32e6, 0.477, 0.06)}
NIGHT = dict(soil_k=274.15, wet=0.25, soil=3, kelvin=258, vapour=0.0008, sun=0, longwave=170)
THAW = dict(wet=0.25, kelvin=276, vapour=0.004, sun=500, longwave=280)
PATCHY = dict(soil_k=273.3, wet=0.20, kelvin=278, vapour=0.0045, sun=500, longwave=300)
CASES = {
    "2 mm of snow on 1 C soil, cold night": dict(snow_mm=2, **NIGHT),
    "10 mm": dict(snow_mm=10, **NIGHT),
    "40 mm": dict(snow_mm=40, **NIGHT),
    "bare soil freezes": dict(soil_k=274.0, wet=0.25, soil=3, kelvin=268, vapour=0.0015, sun=0, longwave=220),
    "frozen bare soil in the sun": dict(soil_k=268.15, wet=0.25, soil=3, kelvin=275, vapour=0.003, sun=500, longwave=260),
    "dry soil at noon": dict(soil_k=293, wet=0.08, soil=6, kelvin=298, vapour=0.005, sun=900, longwave=330),
    "patches of 5 mm melt in the sun": dict(snow_mm=5, **PATCHY),
    "10 mm on frozen soil in the sun": dict(soil_k=268, snow_mm=10, **THAW),
}


@pytest.fixture(scope="module")
def left_over(tmp_path_factory):
    """W/m2 that the column gained at each step beyond what entered it, with the soil's water held in place."""
    libraries = {}

    def run(form, snow, steps=300, soil=8, **weather):
        if (form, snow) not in libraries:
            source = ruc.forecast_source("fast", snow, None, "whole", form)
            mover = re.search(r"^RUCDEV void land_soilmoist\([^\n]*\) \{$", source, re.M).end()
            source = source[:mover] + "\n    runoff = 0.f; runoff2 = 0.f; infmax = 0.f; return;" + source[mover:]
            libraries[form, snow] = host_library(tmp_path_factory.mktemp(f"{form}-{snow}"), source)
        state, step = column(libraries[form, snow], soil=soil, **weather)
        matter, pores, held = SOIL[soil]
        depth = LAYER_MM[:-1, 0] / 1e3                      # the lowest level's temperature is prescribed

        def store():
            kelvin = state["tso"][:-1, 0].astype("f8") - ZERO_C
            if form == "whole":
                kelvin = kelvin + state["keepfr3dflag"][:-1, 0]
            water = state["soilmois"][:-1, 0].astype("f8")
            ice = water - state["sh2o"][:-1, 0]
            capacity = (1 - pores) * matter + water * 4.183e6 + (pores - water) * 1004.5 * 1.2
            ground = capacity * kelvin - ice * (3.35e8 + 2.083e6 * kelvin)
            return (depth * ground).sum() + 2090.0 * float(state["snow"][0]) * float(state["tsnav"][0])
        step(1)
        found, before = [], store()
        for number in range(2, steps + 1):
            step(number)
            after = store()
            found.append((after - before) / DT + float(state["grdflx"][0]))
            before = after
        return np.array(found), float(state["soilt"][0]) - 273.15
    return run


@pytest.mark.parametrize("snow", ["hrrr", "ruclsm"])
@pytest.mark.parametrize("case", CASES)
def test_the_column_gains_the_heat_that_enters_it(left_over, case, snow):
    if snow == "ruclsm" and "snow_mm" not in CASES[case]:
        pytest.skip("no snow: the same words as the other form")
    pinned, _ = left_over("ruclsm", snow, **CASES[case])
    whole, _ = left_over("whole", snow, **CASES[case])
    assert abs(pinned.mean()) > 5
    assert abs(whole.mean()) < 0.03 and abs(whole).max() < 0.8      # binary32: 3 m of soil hold 8e6 J/m2/K


@pytest.mark.parametrize("snow", ["hrrr", "ruclsm"])
def test_new_snow_a_foot_deep_covers_the_ground_it_lies_on(tmp_path_factory, snow):
    """22 mm of new snow, 33 cm deep, hide 0.7 of a cell from the sky and all of its ground: the soil under them gave 150 W/m2
    to a clear night of -14 C when what shows above the snow was solved as open ground.  Thin old snow stays patches."""
    library = host_library(tmp_path_factory.mktemp(snow), ruc.forecast_source("fast", snow, None, "whole", "whole"))
    given, cover = {}, {}
    for snow_mm, dense in ((22, 67), (5, 350)):
        state, step = column(library, soil_k=272.65, wet=0.30, snow_mm=snow_mm, kelvin=259.15, vapour=0.001, sun=0.0, longwave=185.0)
        state["snowh"][...] = snow_mm / dense
        flux = []
        for number in range(1, 1801):                         # six hours
            step(number)
            flux.append(float(state["grdflx"][0]))            # W/m2, from the ground to the air
        given[snow_mm], cover[snow_mm] = np.mean(flux[-300:]), float(state["snowc"][0])
    assert given[22] < 30 and given[5] > 60, given
    assert 0.05 < cover[5] < 0.75 and (0.6 < cover[22] < 0.75 or snow == "ruclsm"), cover       # RUC's own cover is reported


def test_the_skin_no_longer_overshoots(left_over):
    """2 mm of snow on 1 C soil after an hour under air of -15 C."""
    skins = {form: left_over(form, "hrrr", **CASES["2 mm of snow on 1 C soil, cold night"])[1] for form in heat.FORMS}
    assert skins["ruclsm"] < skins["whole"] - 1.5


def ice_column(library, *, air, top, snow_mm, sun, longwave):
    """One column of pack ice, 3 m deep: its fields, and the call that steps them by its number."""
    layout, size = ruc.ARGUMENTS["ice_ruc_ice"], {"1:nsl": 9, "kms:kme": 1}
    s = {a["name"]: np.zeros((*(size[d] for d in a["dim"] if d in size), 1), "f4" if a["type"] == "float" else "i4") for a in layout}
    depth, kelvin = np.asarray(ZS, "f8").ravel(), air + ZERO_C
    ice = np.interp(depth, [0.0, 3.0], [top, -1.75]) + ZERO_C
    ice[-1] = 271.4
    ones = [a["name"] for a in layout if re.fullmatch("[ijk][dmt][se]", a["name"])]
    for name, value in dict({k: 1 for k in ones}, nsl=9, frpcpn=1, iswater=17, isice=15, globalcells=1, dt=DT, xice_threshold=0.5,
                            cp=1004.5, rovcp=287 / 1004.5, g0=9.80616, lv=2.5e6, stbolt=5.67051e-8, xland=1, xice=1, alb=0.55,
                            albbck=0.55, snoalb=0.75, emiss=0.98, soilt=ice[0], soilt1=ice[0], tsnav=ice[0] - ZERO_C, tbot=271.4,
                            z3d=20, qvg=0.0004, chklowq=1, ivgtyp=15, isltyp=16, znt=0.011, snow=snow_mm, snowh=snow_mm / 250,
                            snowc=min(snow_mm / 32.02, 1), t3d=kelvin, qv3d=0.0004, p8w=98000, glw=longwave, chs=0.012, rho3d=1.3,
                            flqc=0.012 * 1.3, flhc=0.012 * 1.3 * 1004.5).items():
        s[name][...] = value
    s["zs"][:, 0], s["tso"][:, 0] = depth, ice
    tables, run = CASE["tables"].view(np.float32).copy(), library.oracle_ice_ruc_ice
    run.argtypes, run.restype = [ctypes.c_void_p] * 4 + [ctypes.c_int], None

    def step(number):
        s["ktau"][:], s["gsw"][:] = number, np.float32(sun) * (1 - s["alb"])
        present, stop = np.ones(1, "i4"), np.array([1, 0], "i4")
        pointers = ([s[a["name"]].ctypes.data for a in layout] + [present.ctypes.data for a in layout if a["optional"]]
                    + [stop.ctypes.data, 0, 0])
        error, work = np.zeros(1, "i4"), np.zeros((ruc.WORK_WORDS, 1), "f4")
        library.set_cell(0)
        run((ctypes.c_ulonglong * len(pointers))(*pointers), tables.ctypes.data, work.ctypes.data, error.ctypes.data, 1)
        assert error[0] == 0
    return s, step


@pytest.mark.parametrize("snow", ["hrrr", "ruclsm"])
def test_sea_ice_and_the_snow_on_it_gain_the_heat_that_enters_them(tmp_path_factory, snow):
    """Ice has no remainder to keep, so it closes to what a binary32 kelvin holds of 3 m of it."""
    cases = {"snow, cold night": dict(air=-25.0, top=-10.0, snow_mm=20, sun=0, longwave=200),
             "snow, sun": dict(air=2.0, top=-3.0, snow_mm=20, sun=600, longwave=290),
             "bare, cold night": dict(air=-25.0, top=-10.0, snow_mm=0, sun=0, longwave=200)}
    depth, mean = np.asarray(ZS, "f8").ravel(), {}
    for form in heat.FORMS:
        library = host_library(tmp_path_factory.mktemp(f"ice-{form}-{snow}"), ruc.forecast_source("fast", snow, None, "whole", form))
        for case, weather in cases.items():
            s, step = ice_column(library, **weather)

            def state():
                return s["tso"][:-1, 0].astype("f8") - ZERO_C, 2090.0 * float(s["snow"][0]) * float(s["tsnav"][0])
            step(1)
            found, (ice, pack) = [], state()
            for number in range(2, 601):
                step(number)
                ice1, pack1 = state()
                capacity = (2115.85 + 7.7948 * ice) * 917.6 / (1 - 0.000165 * ice)
                sea = 2.260872 * (271.4 - ZERO_C - (ice[-1] + ice1[-1]) / 2) / (depth[-1] - depth[-2])
                gained = (capacity * (ice1 - ice) * LAYER_MM[:-1, 0] / 1e3).sum() + pack1 - pack
                found.append(gained / DT + float(s["grdflx"][0]) - sea)
                ice, pack = ice1, pack1
            mean[form, case] = np.mean(found)
    assert max(abs(mean["whole", case]) for case in cases) < 1.0, mean
    assert abs(mean["ruclsm", "snow, cold night"]) > 50, mean


def test_ground_and_air_of_one_potential_temperature_exchange_no_heat(tmp_path_factory):
    """The first level is at 10 m, where air of the ground's potential temperature is 0.098 K colder than the ground. The pinned
    form has no flux between equal temperatures."""
    for form, colder in (("whole", 9.81 / 1004.5 * 10), ("ruclsm", 0.0)):
        library = host_library(tmp_path_factory.mktemp(f"still-{form}"), ruc.forecast_source("fast", "hrrr", None, "whole", form))
        for ground, snow, longwave, ice in ((285.15, 0, 340, False), (265.15, 40, 240, False), (270.15, 5, 270, False),
                                            (265.15, 0, 240, True), (265.15, 20, 240, True)):
            found = []
            for above in np.linspace(-3, 3, 7):
                air = ground + above
                s, step = (ice_column(library, air=air - ZERO_C, top=ground - ZERO_C, snow_mm=snow, sun=0, longwave=longwave) if ice else
                           column(library, soil_k=ground, wet=0.2, snow_mm=snow, kelvin=air, vapour=0.0015, sun=0, longwave=longwave))
                for number in range(1, 21):
                    step(number)
                found.append((float(s["hfx"][0]), float(s["soilt"][0]) - float(s["t3d"].ravel()[0])))
            flux, gap = np.array(sorted(found)).T
            assert flux[0] < -5 and flux[-1] > 5
            assert np.interp(0, flux, gap) == pytest.approx(colder, abs=0.004), (form, ground, snow, ice)


def test_a_start_split_for_another_soil_costs_the_ground_no_heat(tmp_path_factory):
    """``ruclsminit`` splits the start's water for a cell's main soil class, the step for the mean of its classes, which
    hrrrv5 uses. In an HRRR start of 15 Dec 2025 (Kansas, 3 km) the first step paid for the difference in heat: ground at
    -7 C fell to -14 C in an hour, or rose by 3 C where the start held no ice."""
    library = host_library(tmp_path_factory.mktemp("begin"), ruc.forecast_source("fast", "hrrr", None, "whole", "whole"))
    after = []
    for share in (0.35, 0.0, 0.7):
        state, step = column(library, soil_k=266.15, wet=0.25, soil=3, kelvin=265, vapour=0.0012, sun=0, longwave=230)
        state["sh2o"][...] = state["soilmois"] * (1.0 - share)
        state["smfr3d"][...] = state["soilmois"] * share / 0.9
        cold = state["tso"].copy()
        step(1)
        after.append((state["tso"].copy(), state["sh2o"].copy()))
        assert np.abs(state["tso"] - cold)[2:-1].max() < 0.1
    for tso, liquid in after[1:]:
        assert np.abs(tso - after[0][0]).max() < 0.02 and np.abs(liquid - after[0][1])[:-1].max() < 1e-3


def test_gpuwm_runs_the_same_words():
    """The step itself is one text in both engines: woof/core/kernels/ruc_heat.cuh, pinned there by the same digest."""
    assert hashlib.sha256(heat.CORE.lstrip().encode()).hexdigest() == (
        "0b7ae48d1429fb5f4461fad2b2e7d6422465c485481c50028343f635a2687ea2")


def test_the_closed_heat_runs_only_when_it_is_named(monkeypatch):
    monkeypatch.delenv(heat.FORM_ENV, raising=False)
    monkeypatch.delenv("WOOF_HEX_RUC_WATER", raising=False)
    assert ruc.forecast_source("fast") == ruc.forecast_source("fast", heat="ruclsm") != ruc.forecast_source("fast", heat="whole")
    assert ruc.forecast_source("strict") == ruc.CUDA_SOURCE
    monkeypatch.setenv(heat.FORM_ENV, "flux")
    with pytest.raises(ValueError, match="WOOF_HEX_RUC_HEAT 'flux' is not one of ruclsm, whole"):
        ruc.forecast_source("fast")


def test_the_heat_needs_the_water():
    """A pack that loses water nobody receives cannot keep its heat."""
    with pytest.raises(ValueError, match="WOOF_HEX_RUC_HEAT=whole needs WOOF_HEX_RUC_WATER=whole"):
        ruc.forecast_source("fast", water="ruclsm", heat="whole")
