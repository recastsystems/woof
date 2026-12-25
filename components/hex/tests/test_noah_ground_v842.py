"""The corrections to Noah's ground (noah_ground): the emitted text of both modes, run on the processor, one column at a time."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import noah_ground, noah_v842 as noah
from woof.hex.mpasphys.driver_v842 import Backend, resolve_namelist, table_declarations

FLOATS = {name: k for k, name in enumerate(noah.COLUMN_LAYOUTS["driver"]["float"])}
INTEGERS = {name: k for k, name in enumerate(noah.COLUMN_LAYOUTS["driver"]["int"])}
CONUS = "&physics\nconfig_physics_suite='convection_permitting'\n/"

#: VEGPARM (grassland and city), SOILPARM (silt loam) and GENPARM as MPAS-A v8.4.2 has them, the rows these columns read.
VEGETATION = {"NROTBL": (3, 1), "SNUPTBL": (.04, .04), "RSTBL": (40., 200.), "RGLTBL": (100., 999.), "HSTBL": (36.35, 999.),
              "SHDTBL": (.8, .1), "MAXALB": (70., 46.), "EMISSMINTBL": (.92, .88), "EMISSMAXTBL": (.96, .88),
              "LAIMINTBL": (.52, 1.), "LAIMAXTBL": (2.9, 1.), "Z0MINTBL": (.1, .5), "Z0MAXTBL": (.12, .5),
              "ALBEDOMINTBL": (.19, .15), "ALBEDOMAXTBL": (.23, .15)}
SOIL = {"BB": 5.33, "DRYSMC": .084, "F11": .162, "MAXSMC": .476, "REFSMC": .36, "SATPSI": .759, "SATDK": 2.81e-6, "SATDW": 2.39e-5,
        "WLTSMC": .084, "QTZ": .25}
GENERAL = {"TOPT_DATA": 298., "CMCMAX_DATA": 5e-4, "CFACTR_DATA": .5, "RSMAX_DATA": 5000., "SBETA_DATA": -2., "FXEXP_DATA": 2.,
           "CSOIL_DATA": 2e6, "SALP_DATA": 2.6, "REFDK_DATA": 2e-6, "REFKDT_DATA": 3., "FRZK_DATA": .15, "ZBOT_DATA": -8.,
           "SMLOW_DATA": .5, "SMHIGH_DATA": 3., "CZIL_DATA": .1, "LVCOEF_DATA": .5, "RD": 287.04, "SIGMA": 5.67e-8, "CPH2O": 4218.,
           "CPICE": 2106., "LSUBF": 3.335e5, "EMISSI_S": .95, "CP": 1004.5, "R_D": 287., "XLF": 3.5e5, "XLV": 2.5e6,
           "RHOWATER": 1000., "STBOLT": 5.67051e-8, "KARMAN": .4, "GRAVITY": 9.80616}
COUNTS = {"LUCATS": 20, "BARE": 16, "NATURAL": 14, **{f"LCZ_{n}": 50 + n for n in range(1, 12)}, "NLUS": 50, "SLCATS": 19, "NSLTYPE": 30, "SLPCATS": 9,
          "NSLOPE": 30}
GRASS, CITY, SILT_LOAM = 10, 13, 4
HOST = """#include <cmath>
#define __device__
#define __forceinline__
#define __global__
#define AD(a,b) ((float)((a)+(b)))
#define SU(a,b) ((float)((a)-(b)))
#define MU(a,b) ((float)((a)*(b)))
#define DV(a,b) ((float)((a)/(b)))
#define __fsqrt_rn sqrtf
#define r_pow powf
#define r_log logf
#define r_log10 log10f
#define r_exp expf
#define r_atan atanf
struct Cell { int x; }; static Cell blockDim{1}, threadIdx{0}, blockIdx{0};
"""


def tables():
    out = np.zeros(1, noah.table_dtype())
    for name, value in {**GENERAL, **COUNTS}.items():
        out[name] = value
    for name, (grass, city) in VEGETATION.items():
        out[name][:, :] = grass
        out[name][:, CITY - 1] = city
    for name, value in SOIL.items():
        out[name][:, :] = value
    out["SLOPE_DATA"][:, :] = .1
    out["LUTYPE"], out["SLTYPE"] = b"MODIFIED_IGBP_MODIS_NOAH".ljust(256), b"STAS".ljust(256)
    return out


@pytest.fixture(scope="module")
def lands(tmp_path_factory):
    """The land surface of each mode as MPAS's own driver calls it, from the text a card compiles."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    folder, table, out = tmp_path_factory.mktemp("noah"), tables(), {}
    every = tuple(noah_ground.CORRECT_MODE_SOURCE)
    for name, corrections in (("exact", ()), ("correct", every), ("no city heat", every)):
        text = noah.cuda_source(corrections)
        if name == "no city heat":
            text = text.replace(noah_ground._CITY_HEAT, "")
        text = text[text.index(noah._CORE_CUDA[:200]):text.index(noah._LANDUSE_CUDA)]
        (folder / f"{name}.cc").write_text(HOST + text.replace("fminf(", "std::fmin(").replace("fmaxf(", "std::fmax(") + """
extern "C" void land(float* x,int* ix,const NoahTables* t,int* status) { replay_driver(x,ix,t,status,1); }
""")
        library = folder / f"{name}.so"
        subprocess.run([compiler, "-O1", "-shared", "-fPIC", "-ffp-contract=off", "-w", str(folder / f"{name}.cc"), "-o",
                        str(library)], check=True)
        run = ctypes.CDLL(str(library)).land

        def call(x, ix, run=run):
            status = np.zeros(1, np.int32)
            run(*(a.ctypes.data_as(ctypes.c_void_p) for a in (x, ix, table, status)))
            assert status[0] == 0, f"Noah stopped at its line {status[0]}"
        out[name] = call
    return out


def column(vegetation, **changes):
    """A column of silt loam on a clear night, with what the test changes."""
    x, ix = np.zeros((1, len(FLOATS)), np.float32), np.zeros((1, len(INTEGERS)), np.int32)
    values = {"DT": 18., "TSK": 265., "TMN": 280., "XLAND": 1., "VEGFRA": 20., "SHDMIN": 10., "SHDMAX": 80., "SNOALB": .7,
              "ALBEDO": .2, "ALBBCK": .2, "EMISS": .95, "EMBCK": .95, "Z0": .05, "ZNT": .05, "CHS": .002, "CQS2": .002, "LAI": 1.,
              "XICE_THRESHOLD": .02, "GLW": 194.5, "QGH": .002, "air": 265., "vapour": .0015, "soil": (273., 274., 276., 279.),
              "water": .25, "liquid": .2, **changes}
    ix[0, [INTEGERS[k] for k in ("ITIMESTEP", "ISURBAN", "ISICE", "IVGTYP", "ISLTYP", "OPT_THCND")]] = 2, CITY, 15, vegetation, SILT_LOAM, 1
    for name, value in values.items():
        if name in FLOATS:
            x[0, FLOATS[name]] = value
    for k in range(2):
        for name, value in (("P8W3D", 98000. - 400. * k), ("T3D", values["air"]), ("QV3D", values["vapour"]), ("DZ8W", 30.)):
            x[0, FLOATS[f"{name}[{k}]"]] = value
    for k, depth in enumerate((.1, .3, .6, 1.)):
        for name, value in (("DZS", depth), ("TSLB", values["soil"][k]), ("SMOIS", values["water"]), ("SH2O", values["liquid"])):
            x[0, FLOATS[f"{name}[{k}]"]] = value
    return x, ix


def snow_night(land, steps, exchange=.002, **changes):
    """The skin temperature after each step of 18 s over 41 cm of snow holding 37 mm of water, and the column."""
    x, ix = column(GRASS, **{"SNOW": 37., "SNOWH": .41, "SNOWC": 1., "ALBEDO": .6, **changes})
    skin = [float(x[0, FLOATS["TSK"]])]
    for _ in range(steps):
        x[0, [FLOATS["CHS"], FLOATS["CQS2"]]] = exchange
        land(x, ix)
        skin.append(float(x[0, FLOATS["TSK"]]))
    return np.array(skin), x[0]


@pytest.mark.parametrize("exchange", (.0005, .002))
def test_calm_snow_cools_over_the_hour_and_not_in_the_first_step(lands, exchange):
    exact, last = snow_night(lands["exact"], 1200, exchange)
    held, kept = snow_night(lands["correct"], 1200, exchange)
    assert exact[0] - exact[1] > 8.0                                            # MPAS-A: the whole fall in 18 s
    assert held[0] - held[1] < 0.3 and np.all(np.diff(held) <= 1e-3)
    assert held[0] - held[100] > 0.5 * (exact[0] - exact[100])                  # most of it within half an hour
    # The night ends in the same balance: the same skin, the same flux to the air, the same snow.
    assert abs(held[-1] - exact[-1]) < 0.05
    for name, room in (("HFX", 0.2), ("SNOW", 1e-3), ("TSLB[0]", 0.05)):
        assert abs(kept[FLOATS[name]] - last[FLOATS[name]]) < room, name


def test_the_heat_the_snow_gives_up_is_what_its_top_layer_held(lands):
    """Thicker snow of the same density holds the same (its top 5 cm count); a dusting holds its own mass and no more."""
    change = {depth: abs(np.diff(snow_night(lands["correct"], 1, SNOW=90. * depth, SNOWH=depth)[0])[0]) for depth in (.6, .3, .05, .01)}
    assert change[.3] == pytest.approx(change[.6], rel=.15) and change[.01] > 3 * change[.05]


def test_snow_that_melts_takes_the_warming_from_the_melt(lands):
    """Warm air over cold snow: the skin rises to freezing over some steps, and not a drop melts before it is there."""
    day = {"air": 283., "GLW": 330., "SWDOWN": 400., "TSK": 263., "soil": (272., 273., 275., 278.), "exchange": .01}
    exact, melted = snow_night(lands["exact"], 200, **day)
    held, kept = snow_night(lands["correct"], 200, **day)
    assert exact[1] > 273.1 and held[1] < 266.0 and held[-1] == pytest.approx(exact[-1], abs=.05)
    assert 0.0 < 37. - kept[FLOATS["SNOW"]] < 37. - melted[FLOATS["SNOW"]]


def city(land, hours, sun=0.0, vegetation=CITY, **changes):
    """The skin temperature of a town in July after some hours of 18 s steps, and the column."""
    x, ix = column(vegetation, **{"air": 298., "TSK": 303., "TMN": 290., "GLW": 360., "vapour": .010, "QGH": .02, "VEGFRA": 40., "SHDMAX": 60.,
                                  "soil": (303., 301., 298., 294.), "SWDOWN": sun, "ALBEDO": .15, "ALBBCK": .15, **changes})
    for _ in range(int(hours * 200)):
        x[0, [FLOATS["CHS"], FLOATS["CQS2"]]] = .003 if sun == 0.0 else .02
        land(x, ix)
    return float(x[0, FLOATS["TSK"]]), x[0]


def test_a_city_cools_at_night_and_is_no_warmer_by_day(lands):
    (old, was), (new, now) = city(lands["exact"], 9), city(lands["correct"], 9)
    assert old - new > 1.5                                                      # less heat comes up from the ground
    (old, was), (new, now) = city(lands["exact"], 5, 700.), city(lands["correct"], 5, 700.)
    assert now[FLOATS["LH"]] > was[FLOATS["LH"]] + 20.0 and now[FLOATS["HFX"]] < was[FLOATS["HFX"]] + 20.0


def test_a_city_gives_off_its_own_heat_and_more_in_deep_cold(lands):
    """A city with its heat is the same city without it under a sky that sends that much more."""
    for air, own in ((248., 20. * (.308 + .0102 * 43.35)), (291.35, 6.16), (308., 20. * (.308 + .0099 * 16.65))):
        start = {"air": air, "TSK": air, "soil": (air + 2., 278., 282., 284.), "TMN": 284., "vapour": 1e-4, "QGH": 1e-4, "water": .1,
                 "liquid": .1 if air > 273. else .02}
        sky = 5.67e-8 * .8 * air ** 4
        heated, one = city(lands["correct"], 1, GLW=sky, **start)
        plain, two = city(lands["no city heat"], 1, GLW=sky + own / one[FLOATS["EMISS"]], **start)
        assert heated == pytest.approx(plain, abs=.01) and one[FLOATS["HFX"]] == pytest.approx(two[FLOATS["HFX"]], abs=.1)
        assert heated - city(lands["no city heat"], 1, GLW=sky, **start)[0] > .3


def test_bare_ground_without_a_city_is_the_same_word_for_word(lands):
    for vapour, sun in ((.0015, 0.), (.004, 500.)):
        one, two = (column(GRASS, air=285., TSK=285., soil=(284., 283., 282., 281.), vapour=vapour, SWDOWN=sun) for _ in "ab")
        for _ in range(20):
            lands["exact"](*one), lands["correct"](*two)
        assert one[0].tobytes() == two[0].tobytes()


def test_exact_mode_keeps_its_text_and_a_changed_source_refuses(monkeypatch):
    whole = (noah._device_math_source() + noah._CORE_CUDA + noah._ENTRY_CUDA + noah._LANDUSE_CUDA + noah._MPAS_IO_CUDA
             + noah._STATE_CUDA)
    assert noah.cuda_source() == whole
    for finding, lines in noah_ground.CORRECT_MODE_SOURCE.items():
        assert noah.cuda_source((finding,)) != whole
        with monkeypatch.context() as patch:
            patch.setattr(noah, "_CORE_CUDA", noah._CORE_CUDA.replace(lines[0][0], ""))
            with pytest.raises(RuntimeError, match=finding):
                noah.cuda_source((finding,))


def test_a_plain_run_applies_them_and_exact_mode_does_not():
    mine = set(noah_ground.CORRECT_MODE_SOURCE)
    for suite in ("convection_permitting", "mesoscale_reference"):
        text = CONUS.replace("convection_permitting", suite)
        run = resolve_namelist(text, physics_mode="correct", default_backend="hex-cuda")
        assert mine <= run.corrections and not mine & {gap.finding for gap in run.gaps}
        assert not mine & resolve_namelist(text, physics_mode="exact", default_backend="hex-cuda").corrections
        skipped = resolve_namelist(text, physics_mode="correct", correct_skip=("RP12",), default_backend="hex-cuda")
        assert "RP12" not in skipped.corrections
    assert mine == table_declarations("land_surface", "sf_noah", Backend.HEX_CUDA)


@pytest.mark.parametrize("corrections", ((), ("RP3", "RP12"), ("RP10", "RP12", "RP3"), ("RP1",)))
def test_the_slot_passes_only_its_own(monkeypatch, corrections):
    from types import SimpleNamespace
    seen = []
    monkeypatch.setattr(noah, "run_mpas_surface", lambda **kw: seen.append(kw["corrections"]) or np.zeros(0))
    noah.run_slot(SimpleNamespace(pools={}, itimestep=1, corrections=corrections, options={
        "config_sfc_albedo": True, "config_microp_scheme": "mp_thompson", "config_convection_scheme": "off"}))
    assert seen == [tuple(sorted({"LB1", "RP12", "RP10"} & set(corrections)))]
