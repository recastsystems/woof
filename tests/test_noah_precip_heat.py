"""The heat of rain and snowfall is taken from a snow surface once (woof.core.noah_precip_heat).

THE BREAKAGE THIS PREVENTS: WRF's Noah counts it twice on snow. With the air 5 C warmer than the snow, 6 mm of rain an hour
warmed the snow by 35 W/m2 more than the rain holds, and snowfall colder than the pack cooled it twice. NOAHRES, WRF's own
residual of the surface balance, showed the doubled part. The kernels' own text is compiled for the CPU here and stepped on
one column of each of Noah's snow surfaces, once as WRF has it and once as a run compiles it.
"""
import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, noah, noah_mosaic, noah_precip_heat, noah_rain
from woof.core.noah import load_tables, pack_params
from test_noah_rain_on_snow import SHIM

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")

SHIM = SHIM + "static inline int __clz(int x) { return x ? __builtin_clz(x) : 32; }\n"
DT, DZS, ICE = 18.0, (0.1, 0.3, 0.6, 1.0), 15
CP_WATER, CP_ICE = 4218.0, 2106.0
SURFACES = ("land", "land ice", "sea ice", "sea ice, options", "mosaic land", "mosaic land ice")


@pytest.fixture(scope="module")
def params():
    return pack_params(load_tables())


@pytest.fixture(scope="module")
def texts(tmp_path_factory):
    """[WRF's text, the text a run compiles], each a function (unit, entry) -> compiled column."""
    made = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(noah_rain, "applies", lambda: True)              # the other fix of these lines, on in the same runs
        for once in (False, True):
            patch.setattr(noah_precip_heat, "applies", lambda: once)
            where, units = tmp_path_factory.mktemp("once" if once else "wrf"), {}
            for unit in ("noah", "noah_seaice_options", "noah_mosaic"):
                (where / f"{unit}.cpp").write_text(SHIM + kernels.module_source(unit), encoding="utf-8")
                subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(where / f"{unit}.so"),
                                str(where / f"{unit}.cpp")], check=True)
                units[unit] = ctypes.CDLL(str(where / f"{unit}.so"))
            made.append(lambda unit, entry, units=units: getattr(units[unit], entry))
    return made


@pytest.fixture
def step(texts, params, monkeypatch):
    """One step of one surface with both texts: [state by name, ...]."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setattr(noah, "_device_tables", lambda params, dzs: tuple(
        np.ascontiguousarray(a, np.float32) for a in (params.veg, params.soil, params.gen, dzs)))
    monkeypatch.setattr(noah_mosaic, "_LCZ_DEVICE", {})

    def call(entry):
        return lambda grid, block, args: entry(*(
            a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
            else ctypes.c_int(int(a)) if isinstance(a, np.integer) else ctypes.c_float(float(a)) for a in args))

    def run(surface, *, mm_h, air, ground=262.0, snow=60.0, snowfall=False, glw=230.0, sun=0.0, chs=0.01):
        ice, sea, tiled = "land ice" in surface, "sea ice" in surface, "mosaic" in surface
        q_air = 0.622 * 611.2 * np.exp(17.67 * (air - 273.15) / (air - 29.65)) / 90000.0
        col = dict(psfc=90200.0, sfcprs=90000.0, sfctmp=air, qv1=0.9 * q_air, qgh=q_air, dz8w1=40.0, glw=glw, swdown=sun,
                   rainbl=mm_h / 3600.0 * DT, sr=float(snowfall), chs=chs, cqs2=0.02, chs2=0.01, rib=0.0, vegfra=30.0,
                   shdmin=10.0, shdmax=90.0, tmn=270.0, xland=1.0, xice=float(sea), snoalb=0.7, embck=0.95, tsk=ground,
                   canwat=0.0, snow=snow, snowh=snow * 0.004, snowc=1.0, smois=0.25, sh2o=0.05, albedo=0.6, albbck=0.2,
                   tslb=np.array([265.0, 268.0, 270.0, 271.0]), emiss=0.95, z0=0.1, znt=0.1, lai=2.0, qsfc=0.9 * q_air)
        out = []
        for text in texts:
            state = {n: np.zeros((4, 1, 1), np.float32) for n in noah._F3D}
            state.update({n: np.zeros((1, 1), np.float32) for n in dict.fromkeys((*noah._F2D, *noah.SEAICE_F2D))})
            state.update({n: np.full((1, 1), v, np.float32) for n, v in (("albsi", 0.65), ("icedepth", 3.0), ("snowsi", 0.05))})
            state.update(ivgtyp=np.full((1, 1), ICE if ice else 10, np.int32), ebal=np.zeros((1, 1), np.int32),
                         isltyp=np.full((1, 1), 16 if ice else 6, np.int32))
            for name, value in col.items():
                state[name][...] = np.asarray(value, np.float32).reshape(-1, 1, 1) if state[name].ndim == 3 else value
            if tiled:
                for name, (shape, dtype) in noah_mosaic.mosaic_array_shapes(1, 1, 1).items():
                    base = name.removesuffix("_mosaic")
                    state[name] = np.array(np.broadcast_to(state[base], shape)) if base in state else np.ones(shape, dtype)
                state["mosaic_cat_index"][...] = state["ivgtyp"]
                monkeypatch.setattr(noah_mosaic, "_mosaic_kernel", lambda ua=False, text=text: call(
                    text("noah_mosaic", "noah_mosaic_column")))
                noah_mosaic.launch_noah_mosaic(
                    state, params, DT, DZS, mosaic_cat=1, xice_threshold=0.5, frpcpn=True, usemonalb=False, rdlai2d=False,
                    categories=noah_mosaic.load_mosaic_categories("MODIFIED_IGBP_MODIS_NOAH", isurban=13, isice=ICE, iswater=17),
                    opt_thcnd=1, itimestep=2)
            else:
                monkeypatch.setattr(kernels, "get_kernel", lambda unit, entry, text=text: call(text(unit, entry)))
                if sea:
                    noah.launch_noah_seaice(state, DT, frpcpn=True, albedo_opt=int("options" in surface))
                else:
                    noah.launch_noah(state, params, DT, DZS, frpcpn=True)
            out.append({name: np.array(value).ravel().astype(float) for name, value in state.items()})
        return out
    return run


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("weather", [
    dict(mm_h=6.0, air=258.0, ground=263.0, snowfall=True, sun=300.0, chs=0.002),   # snowfall colder than the pack
    dict(mm_h=6.0, air=268.0, ground=262.0, snowfall=True, glw=150.0, chs=0.002),   # and warmer
    dict(mm_h=0.8, air=268.0, ground=260.0, glw=150.0, chs=0.002)])                 # drizzle that freezes
def test_the_heat_of_the_precipitation_is_taken_once(step, surface, weather):
    wrf, now = step(surface, **weather)
    air, heat = weather["air"], CP_ICE if weather.get("snowfall") else CP_WATER
    brought = lambda state: heat * weather["mm_h"] / 3600.0 * (air - state["tsk"][0])                      # W/m2
    # Noah takes the skin's radiation as a straight line about the air's temperature; the balance is out by its curve.
    curve = lambda state: state["emiss"][0] * 5.67e-8 * (
        state["tsk"][0] ** 4 - air ** 4 - 4.0 * air ** 3 * (state["tsk"][0] - air))
    assert now["tsk"][0] < 273.15 and abs(brought(wrf)) > 5.0
    assert wrf["noahres"][0] == pytest.approx(-curve(wrf) - brought(wrf), abs=0.15)
    assert now["noahres"][0] == pytest.approx(-curve(now), abs=0.15)
    # The surface was pulled too far toward the air's temperature.
    assert (now["tsk"][0] - wrf["tsk"][0]) * brought(wrf) < 0.0
    # The water is where it was.
    assert now["snow"][0] == pytest.approx(wrf["snow"][0], abs=0.001)


@pytest.mark.parametrize("surface", SURFACES)
def test_rain_melts_with_the_heat_it_gives_a_melting_surface(step, surface):
    # 6 mm/h of rain at 6.85 C on a pack that starts the step at 262 K and melts in it: the rain cools to 0 C, not to 262 K.
    wrf, now = step(surface, mm_h=6.0, air=280.0, ground=262.0, glw=250.0, chs=0.002)
    melt_heat = lambda state: -state["snopcx"][0] * 3.335e5 / 3.5e5                                         # W/m2
    assert now["tsk"][0] == pytest.approx(273.15, abs=0.05)
    # Ordinary land holds its cover at 0.98, so its skin, and with it the other fluxes, moves a little too.
    assert melt_heat(wrf) - melt_heat(now) == pytest.approx(CP_WATER * 6.0 / 3600.0 * (273.15 - 262.0),
                                                            abs=1.0 if "ice" in surface else 5.0)


@pytest.mark.parametrize("surface", SURFACES)
def test_a_dry_column_and_bare_ground_keep_every_word(step, surface):
    columns = [dict(mm_h=0.0, air=258.0), dict(mm_h=0.0, air=278.0, ground=272.0, glw=330.0)]
    if surface in ("land", "mosaic land"):
        columns.append(dict(mm_h=6.0, air=280.0, ground=278.0, snow=0.0))
    for column in columns:
        wrf, now = step(surface, **column)
        for name, value in wrf.items():
            np.testing.assert_array_equal(now[name], value, err_msg=name)


def test_who_compiles_which_text(monkeypatch):
    from woof.core import regional_speed
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    monkeypatch.setattr(numerics, "_mode", "strict")
    wrf = {name: kernels.module_source(name) for name in noah_precip_heat.UNITS}
    tiles = noah_mosaic.mosaic_ucm_source()
    assert not any("noah_precip_heat" in text for text in (*wrf.values(), tiles))
    if regional_speed.wrf_exact_requested():
        return
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    for name in noah_precip_heat.UNITS:
        assert kernels.module_source(name).count("gpuwm.core.noah_precip_heat") >= 4, name
    # The mosaic with the urban canopy reads its file by itself.
    assert noah_mosaic.mosaic_ucm_source().count("gpuwm.core.noah_precip_heat") == 4
    assert noah_mosaic.mosaic_ucm_source().count("gpuwm.core.noah_rain") == 1
    monkeypatch.setenv(noah_precip_heat.ENV, "0")
    assert "noah_precip_heat" not in kernels.module_source("noah")
    monkeypatch.delenv(noah_precip_heat.ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert "noah_precip_heat" not in kernels.module_source("noah")
