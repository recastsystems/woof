"""The open water of a cell that ice covers in part gets the water routine's exchange (correction SF2).

THE BREAKAGE: MYNN-SFC works a part-ice cell twice, as ice and as open water, and its driver takes the ice routine wherever
the cell has part ice, in the second call too. At -15 C and 8 m/s the water at -1.8 C gave 4 to 5 % more heat and 7 % more
vapour than open sea beside it, and a latent heat of a seventh.
"""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import part_ice_skin, sf_mynnsfc_v600 as v600, sf_mynnsfc_v610 as v610
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist
from test_ruc_snow_forms import HOST
from test_surface_layer_root import MATHS

ICE = np.array([0.5, 0.03, 0.97, 0.0, 0.01, 1.0], "f4")          # three part-ice cells, then none, too little, all
PART = slice(0, 3)
CALLS = """
extern "C" void cells(float *f, float *sea, const float *density, const float *sst, const float *ice, int n) {
    int error; mynnsfc_tables(&error); blockDim.x = 1;
    for (int i = 0; i < n; ++i) { blockIdx.x = i; mynnsfc_from_mpas(f, sea, density, sst, ice, 3000.f, 0.02f, 1, n); }
}
extern "C" void columns(float *f, const int *options, const int *vegtype, unsigned long long present, int n) {
    int error; blockDim.x = 1;
    for (int i = 0; i < n; ++i) { blockIdx.x = i; mynnsfc_columns(f, options, vegtype, &error - i, 0.02f, present, n, 5, 0); }
}
"""


def fields(module, ice=ICE, **other):
    """Air at -15 C and 8 m/s over a cell whose land mask is the sea's, as MPAS has it before the call."""
    out = np.zeros((len(module.FIELDS), ice.size), "f4")
    for name, value in dict(dict(u3d=8, u3d2=9, dz8w=18, dz8w2=24, t3d=258.15, th3d=258.15 * (1e5 / 101200) ** 0.2857, qv3d=8e-4,
                                 p3d=101200, rho3d=1.36, psfcpa=101325, tsk=260, znt=1e-4, ust=0.2, pblh=600, mavail=1, xland=2,
                                 xice=ice, qsfc=0.003), **other).items():
        out[module.FIELDS.index(name)] = value
    return out


def words(module):
    names = dict.fromkeys(module.OPTIONS, 0)
    names.update(isfflx=1, flag_iter=1, flagc_lsm=3)
    return np.array([names[name] for name in module.OPTIONS], "i4")


@pytest.mark.parametrize("module", [v600, v610], ids=["v6.0.0", "v6.1.0"])
def test_open_water_beside_ice_exchanges_as_open_water_does(tmp_path, module):
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    subprocess.run(["c++", "-x", "c++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-o", tmp_path / "s.so", "-"],
                   input=HOST + MATHS + "typedef float real;\n" + module.SOURCE + module._driver_source() + CALLS, text=True, check=True)
    library, n, options, plants = ctypes.CDLL(str(tmp_path / "s.so")), ICE.size, words(module), np.ones(ICE.size, "i4")
    at = lambda array: array.ctypes.data_as(ctypes.c_void_p)
    row = lambda array, name: array[module.FIELDS.index(name)]

    def columns(array):
        for _ in range(20):
            library.columns(at(array), at(options), at(plants), ctypes.c_ulonglong(module.MPAS_PRESENT), n)
        return array

    def water(corrections):
        ice, sea = fields(module), np.empty((len(module.FIELDS), n), "f4")
        library.cells(at(ice), at(sea), at(np.ones(n, "f4")), at(np.full(n, 271.4, "f4")), at(ICE), n)
        part_ice_skin.open_water(sea, module.FIELDS, corrections)
        return columns(sea)

    pinned, corrected = water(()), water(("RP3", "SF2"))
    sea = columns(fields(module, np.zeros(n, "f4"), tsk=271.4, dx=3000, qsfc=0))
    for name in ("hfx", "qfx", "lh", "chs", "ust", "u10", "t2", "qsfc", "flhc"):
        np.testing.assert_array_equal(row(corrected, name)[PART], row(sea, name)[PART], err_msg=name)
        np.testing.assert_array_equal(row(corrected, name)[3:], row(pinned, name)[3:], err_msg=name)
    assert (row(pinned, "hfx")[PART] > 1.03 * row(corrected, "hfx")[PART]).all()
    assert (row(pinned, "qfx")[PART] > 1.05 * row(corrected, "qfx")[PART]).all()
    assert (row(pinned, "lh")[PART] < 0.2 * row(corrected, "lh")[PART]).all()


@pytest.mark.parametrize("table", ["mpasphys_rrfs", "mpasphys_rrfs_44c0849"])
def test_a_plain_run_has_it_and_exact_mode_has_not(table):
    run = lambda extra="", **kw: route_namelist(f"&physics config_physics_suite='hrrrv5' {extra} /", table_key=table, **kw)
    plain = run(physics_mode="correct")
    assert "SF2" in plain.corrections and "SF2" not in {gap.finding for gap in plain.gaps}
    assert not run(physics_mode="exact").corrections
    assert "SF2" not in run(physics_mode="correct", correct_skip=["SF2"]).corrections
    assert "SF2" not in run("config_frac_seaice=.false.", physics_mode="correct").corrections
    assert v600.cuda_source(corrections=("SF2",)) == v600.cuda_source()


@pytest.mark.gpu
@pytest.mark.parametrize("module", [v600, v610], ids=["v6.0.0", "v6.1.0"])
def test_both_ways_a_forecast_calls_it_agree_with_open_sea(module):
    """The ordinary driver and the resident slot (which a forecast runs), on the card."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    from woof.hex.mpasphys.rrfs import resident_sfclay_rrfs as resident
    n = ICE.size

    def run(ice, corrections, held):
        start = fields(module, ice, tsk=271.4)
        values = {name: cp.asarray(start[i]) for i, name in enumerate(module.FIELDS)}
        diagnostics = {module._DIAG_NAMES.get(name, name): values[name].copy() for name in {*module._DIAG_INPUT, *module._WRITE}}
        diagnostics["hpbl"] = values["pblh"].copy()
        surface = {key: values[name].copy() for name, key in module._SURFACE.items()}
        surface["sst"] = cp.full(n, 271.4, "f4")
        pair = lambda name: cp.stack([values[name], values.get(name + "2", values[name])])
        profiles = {name: pair(name) for name in ("u3d", "v3d", "t3d", "qv3d", "p3d", "dz8w", "th3d", "rho3d")}
        profiles["psfcpa"] = values["psfcpa"].copy()
        sea = {name + "_sea": cp.zeros(n, "f4") for name in module._SEA_HANDOFF}
        mesh = {"meshDensity": cp.ones(n, "f4")}
        if not held:
            module.driver(mesh, diagnostics, surface, profiles, itimestep=5, len_disp=3000.0, xice_threshold=0.02,
                          config_frac_seaice=True, sea_state=sea, corrections=corrections)
        else:
            class Provider(dict):
                pass
            provider = Provider(configs={"config_do_restart": False, "config_do_DAcycling": False, "config_len_disp": 3000.0},
                                scalar_state={"xice_threshold": 0.02}, diag_physics=diagnostics, sfc_input=surface,
                                atm_input=profiles, mesh=mesh, prepared=sea)
            provider.cp, provider.session = cp, SimpleNamespace(layout=SimpleNamespace(dimensions={"nCellsSolve": n}))
            call = SimpleNamespace(options=dict(config_frac_seaice=True, config_lsm_scheme="sf_ruc", config_mynn_sfcflux_water=0,
                                                config_mynn_sfcflux_land=0), itimestep=5, corrections=corrections)
            resident.ResidentSfclaySlot(provider, call, module).run(call)
        return {name: value.get() for name, value in sea.items()}

    for held in (False, True):
        sea = run(np.zeros(n, "f4"), ("SF2",), held)
        pinned, corrected = run(ICE, (), held), run(ICE, ("SF2",), held)
        assert (pinned["lh_sea"][PART] < 0.2 * corrected["lh_sea"][PART]).all(), held
        for name in ("hfx_sea", "qfx_sea", "chs_sea"):
            np.testing.assert_allclose(corrected[name][PART], sea[name][PART], rtol=2e-3, err_msg=f"{name} {held}")
