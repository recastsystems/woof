"""RUC's water on land (woof.hex.mpasphys.rrfs.ruc_water), through this package's own RUC source, step by step.

THE BREAKAGE: 5 mm of patchy snow melted in the sun and 0.4 mm of it reached the ground or the runoff; a snow pack under
grass lost 1.7 kg of water for every kg the air received; the soil took each night's dew up to twice; and the millimetres an
hour that leave wet sand at the bottom were in no output, wet ground lost half again what the air received, and the total of
the evaporation held it twice. With RUC's own drip a full canopy lost a fifth of 5 mm of rain over snow, and made as much
water again as half of it where rain and snow fell together; the default run's drip (ruc_lsm_8c9f1a8._rain_source) does not.
"""
import ctypes
import shutil

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from woof.hex.mpasphys.rrfs import ruc_water as water
from test_ruc_snow_forms import CASE, host_library

DT = 12.0
ZS = np.array([0, 0.01, 0.04, 0.1, 0.3, 0.6, 1, 1.6, 3])
LAYER_MM = np.diff(np.r_[0, 0.5 * (ZS[1:] + ZS[:-1]), 3.0])[:, None] * 1e3


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    built = {}

    def library(word, snow="hrrr"):
        if (word, snow) not in built:
            built[word, snow] = host_library(tmp_path_factory.mktemp(f"{word}-{snow}"), ruc.forecast_source("fast", snow, None, word))
        return built[word, snow]
    return library


def column(library, *, soil_k, wet, snow_mm=0.0, green=0.0, soil=8, **air):
    """One column of grassland: its fields, and the call that steps them by its number."""
    size, tables = {"1:nsl": 9, "1:nlcat": 21, "1:nscat": 16, "kms:kme": 1}, CASE["tables"].view(np.float32).copy()

    def blank(entry):
        return {a["name"]: np.zeros((*(size[d] for d in a["dim"] if d in size), 1), "f4" if a["type"] == "float" else "i4")
                for a in ruc.ARGUMENTS[entry]}

    def call(entry, values):
        layout = ruc.ARGUMENTS[entry]
        present, stop = np.ones(1, "i4"), np.array([1, 0], "i4")
        pointers = [values[a["name"]].ctypes.data for a in layout] + [present.ctypes.data for a in layout if a["optional"]]
        if entry == "land_ruc_land":
            pointers += [stop.ctypes.data, 0, 0]
        pointers = (ctypes.c_ulonglong * len(pointers))(*pointers)
        error, work = np.zeros(1, "i4"), np.zeros((ruc.WORK_WORDS, 1), "f4")
        run = getattr(library, f"oracle_{entry}")
        run.argtypes, run.restype = [ctypes.c_void_p] * 4 + [ctypes.c_int], None
        library.set_cell(0)
        run(pointers, tables.ctypes.data, work.ctypes.data, error.ctypes.data, 1)
        assert error[0] == 0

    s, exchange, rho = blank("land_ruc_land"), 0.012, 1.2
    extents = [a["name"] for a in ruc.ARGUMENTS["land_ruc_land"] if a["name"] in ruc.ARENA_COLUMN_EXTENTS]
    for name, value in dict({k: 1 for k in (*extents, "kds", "kde", "kms", "kme", "kts", "kte")}, nsl=9, frpcpn=1, nlcat=21,
                            nscat=16, mosaic_lu=1, mosaic_soil=1, iswater=17, isice=15, rdlai2d=1, globalcells=1, dt=DT,
                            xice_threshold=0.5, cp=1004.5, rovcp=287 / 1004.5, g0=9.80616, lv=2.5e6, stbolt=5.67051e-8, xland=1,
                            vegfra=green, shdmax=95, alb=0.2, albbck=0.2, snoalb=0.6, emiss=0.95, lai=1, soilt=soil_k, soilt1=soil_k,
                            tbot=soil_k, z3d=20, qvg=air["vapour"], chklowq=1, ivgtyp=10, isltyp=soil, mavail=0.3, snow=snow_mm,
                            snowh=snow_mm / 250, snowc=snow_mm / 32.02, tso=soil_k, soilmois=wet, sh2o=wet, t3d=air["kelvin"],
                            qv3d=air["vapour"], p8w=98000, glw=air["longwave"], chs=exchange, rho3d=rho, flqc=exchange * rho,
                            flhc=exchange * rho * 1004.5).items():
        s[name][...] = value
    s["zs"][:, 0] = ZS
    s["landusef"][9] = s["soilctop"][soil - 1] = 1
    start = blank("init_rucinit")
    start["ncells"][:], start["nsoillevels"][:] = 1, 9
    call("init_rucinit", {**start, **{name: s[other] for name, other in dict(
        ivgtyp="ivgtyp", isltyp="isltyp", tslb="tso", smois="soilmois", xice="xice", smfr3d="smfr3d", sh2o="sh2o", mavail="mavail",
        znt="znt", snow="snow", snowh="snowh").items()}})

    def step(number):
        s["ktau"][:], s["gsw"][:] = number, np.float32(air["sun"]) * (1 - s["alb"])
        call("land_ruc_land", s)
    return s, step


def water_mm(library, *, steps=300, rain=0.0, frozen=0.0, full=False, **weather):
    """Where the water of the column went over ``steps`` steps, in mm. ``rain``: mm an hour, the part ``frozen`` of it snow;
    ``full``: the leaves hold all they can at the start."""
    s, step = column(library, **weather)
    fallen = np.float32(rain * DT / 3600)
    for name, value in dict(rainbl=fallen, rainncv=fallen, snowncv=fallen * frozen, precipfr=fallen * frozen, frzfrac=frozen,
                            rhosnf=100 * (frozen > 0)).items():
        s[name][...] = value
    if full:
        s["lai"][...], s["canwat"][...] = 4, 0.5 * weather["green"] / 100

    def store():
        return {"snow": float(s["snow"][0]), "soil": float((s["soilmois"].astype("f8") * LAYER_MM).sum()),
                "leaves": float(s["canwat"][0]), "melt": float(s["snom"][0]),
                "runoff": float(s["sfcrunoff"][0]) + float(s["udrunoff"][0])}
    before, vapour = store(), 0.0
    for number in range(1, steps + 1):
        step(number)
        vapour += float(s["qfx"][0]) * DT
    gone = {name: value - before[name] for name, value in store().items()}
    return {**gone, "air": vapour, "lost": steps * float(fallen) - (gone["snow"] + gone["soil"] + gone["leaves"] + gone["runoff"] + vapour)}


PATCHY = dict(soil_k=273.3, wet=0.20, snow_mm=5, kelvin=278, vapour=0.0045, sun=500, longwave=300, steps=1500)
DRY_WIND = dict(soil_k=268, wet=0.20, snow_mm=40, green=40, kelvin=266, vapour=0.0008, sun=200, longwave=220)
FROST = dict(soil_k=262, wet=0.20, snow_mm=40, green=40, kelvin=266, vapour=0.0022, sun=0, longwave=190)
DEW = dict(soil_k=289, wet=0.25, kelvin=290, vapour=0.012, sun=0, longwave=300)


@pytest.mark.parametrize("snow", ["hrrr", "ruclsm"])
def test_the_melt_of_patchy_snow_reaches_the_ground(libraries, snow):
    pinned, whole = (water_mm(libraries(word, snow), **PATCHY) for word in water.FORMS)
    # The HRRR's form melts all 5 mm in these five hours, the pinned form about a fifth of it.
    assert whole["snow"] < -4.99 if snow == "hrrr" else whole["snow"] < -0.7
    assert pinned["lost"] > -0.5 * pinned["snow"] and abs(whole["lost"]) < 1500 * 4e-5     # binary32 rounding of 3 m of soil
    if snow == "hrrr":
        assert pinned["lost"] > 4 and whole["soil"] + whole["runoff"] > 4 and whole["melt"] == pytest.approx(5, abs=0.4)


@pytest.mark.parametrize("weather", [DRY_WIND, FROST], ids=["dry wind", "frost"])
def test_the_pack_loses_the_vapour_the_air_receives(libraries, weather):
    pinned, whole = (water_mm(libraries(word), **weather) for word in water.FORMS)
    assert abs(pinned["lost"]) > 0.4 * abs(pinned["air"])
    assert abs(whole["lost"]) < 0.004                                    # rounding: a tenth of the vapour of an hour


@pytest.mark.parametrize("wet", [0.25, 0.14])
def test_the_soil_takes_dew_once(libraries, wet):
    pinned, whole = (water_mm(libraries(word), **{**DEW, "wet": wet}) for word in water.FORMS)
    assert pinned["soil"] > -1.25 * pinned["air"] > 0
    assert whole["soil"] == pytest.approx(-whole["air"], rel=0.01)


@pytest.mark.parametrize("soil, wet, drained, dried", [(1, 0.33, 70, 0.1), (3, 0.42, 20, 0.15), (12, 0.45, 0.01, 0.03),
                                                       (1, 0.10, 0, 0)], ids=["wet sand", "wet sandy loam", "wet clay", "dry sand"])
def test_an_hour_of_sun_closes(libraries, soil, wet, drained, dried):
    """No rain: evaporation, the two runoffs and the change of the soil's water add up to nothing. The pinned form leaves out
    what drains, and takes more from ground past field capacity than the 0.35 mm the air receives."""
    sun = dict(soil_k=290, wet=wet, soil=soil, kelvin=293, vapour=0.006, sun=600, longwave=330, green=30)
    pinned, whole = (water_mm(libraries(word), **sun) for word in water.FORMS)
    assert abs(whole["lost"]) < 0.015                                                              # binary32: 3 m of soil water
    left = whole["runoff"] - pinned["runoff"]
    assert left >= drained and pinned["lost"] - left >= dried
    assert whole["air"] == pytest.approx(pinned["air"], rel=0.01)


THAW = dict(soil_k=272.5, wet=0.25, kelvin=274.5, vapour=0.0040, sun=50, longwave=310, rain=5.0, full=True)


@pytest.mark.parametrize("weather, own", [(dict(snow_mm=40, green=95), 1.0), (dict(snow_mm=4, green=95), 1.0),
                                          (dict(snow_mm=40, green=95, frozen=0.5), 0), (dict(snow_mm=4, green=95, frozen=0.5), -5.5),
                                          (dict(snow_mm=40, green=40), 0.13), (dict(snow_mm=40, green=0), 0), (dict(green=95, soil_k=276), 0)],
                         ids=["deep snow", "patchy snow", "sleet, deep snow", "sleet, patchy snow", "thin canopy", "no plants", "no snow"])
def test_rain_a_full_canopy_sheds_stays_in_the_column(libraries, monkeypatch, tmp_path, weather, own):
    """An hour of 5 mm of rain on leaves that are full: all of it is found again. ``own``: what RUC's own drip loses of it, mm."""
    assert abs(water_mm(libraries("whole"), **{**THAW, **weather})["lost"]) < 0.004
    monkeypatch.setattr(ruc, "_rain_source", lambda numerics: ruc.CUDA_SOURCE)
    pinned = host_library(tmp_path, ruc.forecast_source("fast", "hrrr", None, "whole"))
    assert water_mm(pinned, **{**THAW, **weather})["lost"] == pytest.approx(own, abs=0.05)


def test_the_evaporation_is_added_once(libraries):
    for word, times in zip(water.FORMS, (2, 1)):
        s, step = column(libraries(word), soil_k=290, wet=0.25, kelvin=293, vapour=0.006, sun=600, longwave=330)
        step(1)
        assert s["qfx"][0] > 0 and s["sfcevp"][0] == pytest.approx(times * s["qfx"][0] * DT, rel=1e-6)


def test_the_default_is_whole_and_strict_numerics_keeps_the_pinned_source(monkeypatch):
    monkeypatch.delenv(water.FORM_ENV, raising=False)
    assert ruc.forecast_source("fast") == ruc.forecast_source("fast", water="whole") != ruc.forecast_source("fast", water="ruclsm")
    assert ruc.forecast_source("strict") == ruc.CUDA_SOURCE
    monkeypatch.setenv(water.FORM_ENV, "noah")
    with pytest.raises(ValueError, match="WOOF_HEX_RUC_WATER 'noah' is not one of ruclsm, whole"):
        ruc.forecast_source("fast")


def test_a_prebuilt_device_image_holds_the_pinned_form_only(monkeypatch):
    monkeypatch.setenv("MPAS_RUC_DEVICE_IMAGE", "ruc.cubin")
    monkeypatch.setenv(water.FORM_ENV, "whole")
    with pytest.raises(ValueError, match="pinned water form"):
        ruc._module(0)
