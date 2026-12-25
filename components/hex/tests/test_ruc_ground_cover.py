"""Plants insulate the soil from RUC's skin (woof.hex.mpasphys.rrfs.ruc_ground_cover), through this package's own RUC source.

THE BREAKAGE: RUC joins its skin to the soil 1 cm down with the bare soil's conductivity under any plants. On a calm clear
night heat from the soil then holds the skin and the 2 m temperature up; woof's stations were 1.4 C too warm for it. With the
plants of grassland on every class shrubs were 0.5 C colder, and towns and deserts, too cold as it was, 0.6 to 0.7 C.
"""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_ground_cover as cover
from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from test_ruc_snow_forms import host_library
from test_ruc_water import column

NIGHT = dict(green=40.0, soil_k=280.0, wet=0.2, soil=6, kelvin=276, vapour=0.003, sun=0, longwave=230)


def test_the_covered_part_has_the_plants_conductance_in_series(tmp_path):
    """The statement the card compiles: the covered part, 85 % of grassland, has 10 W/m2/K in series with the soil."""
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    text = ("#define thdif(i) d\n#define cap(i) c\n#define zsmain(i) (.01f * ((i) - 1))\nstatic struct { float plant_cover = .85f; } arena;\n"
            'extern "C" float land(float k, float c, float vegfrac) { float d = k / c;' + cover._COVERED + " return d * c / .01f; }\n")
    subprocess.run(["c++", "-x", "c++", "-O1", "-fPIC", "-shared", "-o", tmp_path / "land.so", "-"], input=text, text=True, check=True)
    land = ctypes.CDLL(str(tmp_path / "land.so")).land
    land.restype, land.argtypes = ctypes.c_float, [ctypes.c_float] * 3
    for conductivity in (0.25, 0.8, 1.6):
        ground = conductivity / 0.01
        assert land(conductivity, 2e6, 0.0) == pytest.approx(ground, rel=1e-5)                # bare ground: the pinned source's
        for green in (0.05, 0.4, 0.95):                                                      # dead plants cover too
            assert land(conductivity, 2e6, green) == pytest.approx(0.15 * ground + 0.85 / (1 / 10.0 + 1 / ground), rel=1e-5)


def test_each_land_class_has_the_cover_of_its_own_plants(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    text = ("template<class T> static T ruc_max(T a, T b) { return a > b ? a : b; }\n#define lufrac(i) use[(i) - 1]\n"
            "static struct { float plant_cover = -1.f; } arena;\n"
            'extern "C" float land(const float *use, int nlcat, int iswater) { int k;' + cover._CLASSES + " return arena.plant_cover; }\n")
    subprocess.run(["c++", "-x", "c++", "-O1", "-fPIC", "-shared", "-o", tmp_path / "land.so", "-"], input=text, text=True, check=True)
    land = ctypes.CDLL(str(tmp_path / "land.so")).land
    land.restype, land.argtypes = ctypes.c_float, [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

    def share(water, classes, **parts):
        use = np.zeros(classes, "f4")
        for number, part in parts.items():
            use[int(number[1:]) - 1] = part
        return land(use.ctypes.data, classes, water)

    modis = {1: .85, 5: .85, 7: .5, 10: .85, 12: .85, 13: 0, 15: 0, 16: 0, 18: .5, 20: 0}
    usgs = {1: 0, 2: .85, 7: .85, 8: .5, 19: 0, 21: .5, 24: 0}
    for water, classes, table in ((17, 21, modis), (17, 20, modis), (16, 24, usgs)):
        for number, expected in table.items():
            assert share(water, classes, **{f"c{number}": 1.0}) == pytest.approx(expected, abs=1e-6), (water, number)
    assert share(17, 21, c10=1.0) == np.float32(.85)                                         # grassland's bit for bit
    assert share(17, 21, c10=.5, c13=.5) == pytest.approx(.425)
    assert share(17, 21, c10=.4, c17=.3, c21=.3) == pytest.approx(.85)                       # sea and lakes have no say
    assert share(17, 21, c17=1.0) == pytest.approx(.85)


@pytest.mark.parametrize("heat", ["ruclsm", "whole"])
def test_a_calm_clear_night_is_colder_over_plants_and_not_over_a_town(tmp_path, heat):
    skins, towns = {}, {}
    for word in cover.FORMS:
        source = ruc.forecast_source("fast", "hrrr", None, "whole", heat, word)
        (tmp_path / word).mkdir()
        library = host_library(tmp_path / word, source)
        for kind, out in ((10, skins), (13, towns)):
            state, step = column(library, **NIGHT)
            state["landusef"][:] = 0
            state["landusef"][kind - 1], state["ivgtyp"][:] = 1, kind
            for number in range(1, 301):
                step(number)
            out[word] = float(state["soilt"][0])
    assert -6.0 < skins["plants"] - skins["ruclsm"] < -0.5, skins
    assert towns["plants"] == towns["ruclsm"], towns


def test_the_form_is_a_word_of_its_own(monkeypatch):
    monkeypatch.delenv(cover.FORM_ENV, raising=False)
    assert (cover.form(), cover.form(numerics="strict")) == ("plants", "ruclsm")
    monkeypatch.setenv(cover.FORM_ENV, "0")
    assert cover.form() == "ruclsm"
    monkeypatch.setenv(cover.FORM_ENV, "yes")
    with pytest.raises(ValueError, match="is not 0 or 1"):
        cover.form()
    pinned = ruc.forecast_source("fast", "hrrr", None, "whole", "whole", "ruclsm")
    assert cover._COVERED not in pinned and cover.apply(pinned).count(cover._COVERED) == 1
