"""New snow leaves the pack on land ice and sea ice the density its mass gives (woof.core.noah_ice_snow).

THE BREAKAGE THIS PREVENTS: WRF's Noah sets the whole pack on ice to 200 kg/m3 when any snow falls on it in the cold. A tenth
of a millimetre made a pack of 400 kg/m3 twice as deep in one step, and its surface colder for want of the ground's heat.
The kernels' own text is compiled for the CPU here and stepped on one column, once as WRF has it and once as a run has it.
"""
import ctypes
import shutil
import subprocess
import sys

import numpy as np
import pytest

from woof import numerics
from woof.core import kernels, noah, noah_ice_snow, noah_mosaic, noah_rain
from woof.core.noah import load_tables, pack_params
from test_noah_rain_on_snow import SHIM

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ to compile the kernel text for the CPU")

SHIM = SHIM + "static inline int __clz(int x) { return x ? __builtin_clz(x) : 32; }\n"
DT, DZS, ICE = 18.0, (0.1, 0.3, 0.6, 1.0), 15
SURFACES = ("land ice", "sea ice", "sea ice, options", "mosaic land ice")
PACK = dict(snow=120.0, density=400.0, air=255.0, ground=253.0)


@pytest.fixture(scope="module")
def params():
    return pack_params(load_tables())


@pytest.fixture(scope="module")
def texts(tmp_path_factory):
    """[WRF's text, the text a run compiles], each a function (unit, entry) -> compiled column."""
    made = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(noah_rain, "applies", lambda: True)              # the other fix of these units, on in the same runs
        for kept in (False, True):
            patch.setattr(noah_ice_snow, "applies", lambda: kept)
            where, units = tmp_path_factory.mktemp("kept" if kept else "wrf"), {}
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

    def run(surface, *, fall, snow, density, air, ground):
        ice, sea, tiled = surface != "land", "sea ice" in surface, "mosaic" in surface
        ice = ice and not sea
        col = dict(psfc=98000.0, sfcprs=97800.0, sfctmp=air, qv1=0.0005, qgh=0.0006, dz8w1=30.0, glw=170.0, swdown=0.0,
                   rainbl=fall, sr=float(air < 273.15), chs=0.002, cqs2=0.02, chs2=0.01, rib=0.0, vegfra=30.0,
                   shdmin=10.0, shdmax=90.0, tmn=260.0, xland=1.0, xice=float(sea), snoalb=0.7, embck=0.95, tsk=ground,
                   canwat=0.0, snow=snow, snowh=snow / density, snowc=1.0, smois=0.25, sh2o=0.05, albedo=0.7, albbck=0.2,
                   tslb=np.array([ground + 2.0, ground + 5.0, 268.0, 270.0]), emiss=0.95, z0=0.1, znt=0.1, lai=2.0, qsfc=0.0005)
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
def test_a_tenth_of_a_millimetre_of_snow_keeps_the_pack(step, surface):
    wrf, now = step(surface, fall=0.1, **PACK)
    for state in (wrf, now):
        assert state["snow"][0] == pytest.approx(120.1, abs=0.02)
    assert wrf["snow"][0] / wrf["snowh"][0] == pytest.approx(200.0, abs=2.0)
    assert now["snow"][0] / now["snowh"][0] == pytest.approx(400.0, rel=0.02)
    # The deeper pack hid the ground's heat: its surface was colder.
    assert wrf["tsk"][0] < now["tsk"][0] - 0.01


@pytest.mark.parametrize("surface", ("land ice", "sea ice", "mosaic land ice"))
def test_the_first_snow_on_bare_ice_has_its_own_density(step, surface):
    """5 mm at -18 C is snow of 50 kg/m3, 10 cm deep, on what Noah holds on any ice: 10 kg/m2 at sea, 100 on land."""
    held = 10.0 if surface == "sea ice" else 100.0
    wrf, now = step(surface, fall=5.0, **{**PACK, "snow": 0.0})
    for state in (wrf, now):
        assert state["snow"][0] == pytest.approx(held + 5.0, abs=0.1)
    assert wrf["snow"][0] / wrf["snowh"][0] == pytest.approx(200.0, abs=2.0)
    assert now["snowh"][0] == pytest.approx(held / 200.0 + 0.10, rel=0.05)


@pytest.mark.parametrize("surface", SURFACES)
def test_without_new_snow_every_word_is_the_same(step, surface):
    for weather in (dict(), dict(air=275.0, ground=272.0)):
        wrf, now = step(surface, fall=0.0, **{**PACK, **weather})
        for name, value in wrf.items():
            np.testing.assert_array_equal(now[name], value, err_msg=name)


def test_the_land_without_ice_has_no_such_line(step):
    wrf, now = step("land", fall=0.1, **PACK)
    for name, value in wrf.items():
        np.testing.assert_array_equal(now[name], value, err_msg=name)


def test_who_compiles_which_text(monkeypatch):
    from woof.core import regional_speed
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    monkeypatch.setattr(numerics, "_mode", "strict")
    strict = [kernels.module_source(name) for name in noah_ice_snow.UNITS] + [noah_mosaic.mosaic_ucm_source()]
    assert not any("noah_ice_snow" in text for text in strict)
    if regional_speed.wrf_exact_requested():
        return
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")
    for name in noah_ice_snow.UNITS:
        assert kernels.module_source(name).count("gpuwm.core.noah_ice_snow") >= 1, name
    assert noah_mosaic.mosaic_ucm_source().count("gpuwm.core.noah_ice_snow") == 1
    monkeypatch.setenv(noah_ice_snow.ENV, "0")
    assert "noah_ice_snow" not in kernels.module_source("noah")
    monkeypatch.delenv(noah_ice_snow.ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert "noah_ice_snow" not in kernels.module_source("noah")
