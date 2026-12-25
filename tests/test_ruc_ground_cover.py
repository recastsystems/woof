"""Plants insulate the soil from RUC's skin (ruc_tier.ground_cover), on the text a card compiles.  CPU only."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess

import pytest

from woof.core import ruc_tier


@pytest.fixture(scope="module")
def text():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ruc_tier.GROUND_COVER_ENV, "1")
        patch.setattr("woof.core.regional_speed._mode_now", lambda: "fast")
        patch.setattr("woof.core.regional_speed.wrf_exact_requested", lambda: False)
        return ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)


def conductance(text, folder, conductivity, green, land_class=10, classes=21):
    """Skin to soil, W/m2/K, from the function in the source: conductivity in W/m/K, its two levels 1 cm apart.  Class 10 is grass."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    body = re.search(r"__device__ __forceinline__ real ruc_covered_diffusivity\(.*?\n\}\n", text, re.S)[0]
    (folder / "cover.cc").write_text("#define __device__\n#define __forceinline__\ntypedef float real;\n"
                                     "static const real ruc_soil_layer_depth[2] = {0.0f, 0.01f};\n" + body
                                     + 'extern "C" float land(float k, float c, float v, int l, int n) { return ruc_covered_diffusivity(k / c, c, v, l, n) * c / 0.01f; }')
    subprocess.run([compiler, "-O1", "-shared", "-fPIC", "-w", str(folder / "cover.cc"), "-o", str(folder / "cover.so")], check=True)
    land = ctypes.CDLL(str(folder / "cover.so")).land
    land.restype, land.argtypes = ctypes.c_float, [ctypes.c_float] * 3 + [ctypes.c_int] * 2
    return land(conductivity, 2.0e6, green, land_class, classes)


def test_the_covered_part_has_the_plants_conductance_in_series(text, tmp_path):
    for conductivity in (0.25, 0.8, 1.6):
        soil = conductivity / 0.01
        assert conductance(text, tmp_path, conductivity, 0.0) == pytest.approx(soil, rel=1e-5)          # bare ground: WRF's
        covered = 0.15 * soil + 0.85 / (1 / 10.0 + 1 / soil)
        for green in (0.05, 0.4, 0.95):                                                                  # dead plants cover too
            assert conductance(text, tmp_path, conductivity, green) == pytest.approx(covered, rel=1e-5)
        assert covered < 0.45 * soil


def test_towns_and_bare_ground_have_no_plants_over_them_and_shrubs_half(text, tmp_path):
    """Town airports were 0.6 C colder on clear nights with the cover of grass, and further from their reports."""
    soil, green = 0.8 / 0.01, 0.6
    share = lambda land, classes: round((1.0 - conductance(text, tmp_path, 0.8, green, land, classes) / soil) / (1.0 - 10.0 / (10.0 + soil)), 3)
    assert [share(land, 21) for land in range(1, 21)] == [.85] * 5 + [.5] * 2 + [.85] * 5 + [0, .85, 0, 0, .85, .5, .5, 0]
    usgs = {1: 0.0, 7: 0.85, 8: 0.5, 9: 0.5, 13: 0.85, 15: 0.85, 19: 0.0, 21: 0.5, 23: 0.0, 24: 0.0}
    assert {land: share(land, 28) for land in usgs} == usgs


def test_the_skin_the_soil_and_the_ground_heat_flux_share_one_conductance(text):
    """The number takes the place of the soil's first diffusivity before the skin's balance, the soil's first layer and the
    flux read it; with one of them on the bare soil's, the heat that leaves the soil would not be the heat that arrives."""
    for solve in ("    if (a214[c]) { ruc_soil_temperature_step(a262, a265,", "    if (a223[c]) { ruc_soil_temperature_step(a751, a754,"):
        t, cap = solve.split("(")[-1].rstrip(",").split(", ")
        put = f"{t}[c] = ruc_covered_diffusivity({t}[c], {cap}[c], "
        assert text.count(put) == 1 and text.count(solve) == 1
        made, used = text.index(put), text.index(solve)
        assert text.index(f"{t}, ", text.rindex("ruc_soil_properties(", 0, made)) < made < used < text.index(f"{t}, {cap},", used + len(solve))
    assert text.count("ruc_covered_diffusivity(") == 3                      # the function and its two uses


def test_off_the_text_is_what_it_was(monkeypatch, text):
    monkeypatch.setenv(ruc_tier.GROUND_COVER_ENV, "0")
    off = ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False)
    assert "covered_diffusivity" not in off and "covered_diffusivity" in text
    monkeypatch.delenv(ruc_tier.GROUND_COVER_ENV)
    assert ruc_tier.ruc_fused_source(9, snow="wrf_45", fast_libm=False) == off                            # outside ArWen's doors
