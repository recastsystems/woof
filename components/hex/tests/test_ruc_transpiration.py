"""RUC's transpiration by leaf area (woof.hex.mpasphys.rrfs.ruc_transpiration), through this package's own RUC source.

THE BREAKAGE: over Iowa on 28 July 2026 a 3 km hrrrv5 run ended the day several degrees too dry and too warm at 2 m.  Maize
and soybeans of leaf area 2.3 transpired at half the rate of a closed canopy, as if they had just come up."""
import ctypes
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from woof.hex.mpasphys.rrfs import ruc_transpiration as water
from test_ruc_snow_forms import CASE, HOST, host_library

#: Eight crop columns of a 3 km forecast over Iowa (28 July 2026, from ECMWF at 12Z) under its hourly weather: leaf area
#: 2.0 to 3.0, the root zone at about a fifth of its plant-available water.
CROPS = np.load(Path(__file__).with_name("fixtures") / "ruc_crop_columns.npz")

PROBE = """
extern "C" void leaf_probe(float *tables, float *work, float pc, float lai, float wet, float *total) {
    int error = 0; Tables tb(tables); Arena arena{work, 0, 1, &error};
    FArray<float> liquid = arena.alloc<float>(1, 9), half = arena.alloc<float>(1, 10), rate = arena.alloc<float>(1, 9);
    for (int k = 1; k <= 9; ++k) { liquid(k) = wet - 0.03f; half(k) = 0.1f * (k - 1); }
    half(10) = 0.9f;
    land_transf(tb, arena, 1, 1, 9, 5, liquid, 298.f, lai, 700.f, 0.4f, 0.03f, 0.35f, 0.17f, half, pc, 12, rate, *total);
}
"""


@pytest.fixture(scope="module")
def total(tmp_path_factory):
    """Root-zone transpiration factor of cropland at 25 C in full sun, by form, plant coefficient, leaf area and water."""
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    libraries = {}
    for name in water.FORMS:
        source = ruc.forecast_source("strict", "ruclsm", name)
        source = source.replace("if(blockIdx.x!=0 || threadIdx.x!=0)return;", "")
        source = source[:source.index('extern "C" __global__ void ruc_land_tile_preflight')] + PROBE
        path = tmp_path_factory.mktemp(name) / "ruc.so"
        subprocess.run(["c++", "-x", "c++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-o", path, "-"],
                       input=HOST + source, text=True, check=True)
        libraries[name] = ctypes.CDLL(str(path)).leaf_probe
        libraries[name].argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_float] * 3 + [ctypes.c_void_p]
        libraries[name].restype = None

    def run(form, pc, lai, wet=0.40):
        tables, work, found = CASE["tables"].view(np.float32).copy(), np.zeros(200, "f4"), np.zeros(1, "f4")
        libraries[form](tables.ctypes.data, work.ctypes.data, pc, lai, wet, found.ctypes.data)
        return float(found[0])
    return run


@pytest.mark.parametrize("pc, lai, gain", [
    (0.40, 0.3, 1.0), (0.40, 1.0, 1.0),          # bare or dormant ground as it was
    (0.40, 1.5, 1.5), (0.40, 2.3, 2.0),          # crops coming up, and Iowa in July: a closed canopy's 0.8
    (0.55, 3.3, 0.8 / 0.55), (0.40, 5.0, 1.0)])  # a summer forest; the pinned form is at 0.8 past leaf area 4
def test_the_plants_transpire_by_their_leaf_area(total, pc, lai, gain):
    assert total("ruclsm", pc, lai) > 0
    assert total("leaf", pc, lai) / total("ruclsm", pc, lai) == pytest.approx(gain, rel=1e-5)


def test_dry_soil_still_stops_the_plants(total):
    assert total("leaf", 0.40, 2.3, wet=0.16) == total("ruclsm", 0.40, 2.3, wet=0.16) == 0
    assert 0 < total("leaf", 0.40, 2.3, wet=0.26) < 0.6 * total("leaf", 0.40, 2.3, wet=0.40)


def test_the_default_is_by_leaf_area_and_strict_numerics_keeps_the_pinned_source(monkeypatch):
    monkeypatch.delenv(water.FORM_ENV, raising=False)
    assert ruc.forecast_source("fast") == ruc.forecast_source("fast", None, "leaf") != ruc.forecast_source("fast", None, "ruclsm")
    assert ruc.forecast_source("strict") == ruc.CUDA_SOURCE
    monkeypatch.setenv(water.FORM_ENV, "noah")
    with pytest.raises(ValueError, match="WOOF_HEX_RUC_TRANSPIRATION 'noah' is not one of ruclsm, leaf"):
        ruc.forecast_source("fast")


def test_a_prebuilt_device_image_holds_the_pinned_form_only(monkeypatch):
    monkeypatch.setenv("MPAS_RUC_DEVICE_IMAGE", "ruc.cubin")
    monkeypatch.setenv(water.FORM_ENV, "leaf")
    with pytest.raises(ValueError, match="pinned transpiration form"):
        ruc._module(0)


@pytest.mark.parametrize("wet, gain", [(0.40, 1.0), (0.26, 2.0), (0.215, 2.0), (0.16, None)])
def test_fao56_keeps_the_full_rate_down_to_half_the_available_water(total, wet, gain):
    """Wilting point 0.17, field capacity 0.35: half the available water is left at 0.26."""
    if gain is None:
        assert total("fao56", 0.40, 2.3, wet=wet) == total("leaf", 0.40, 2.3, wet=wet) == 0
    else:
        assert total("fao56", 0.40, 2.3, wet=wet) / total("leaf", 0.40, 2.3, wet=wet) == pytest.approx(gain, rel=1e-4)


def fluxes(folder, source, *, use=12, hours=9, dt=18.0):
    """(latent, sensible) heat in W/m2 of every Iowa crop column (land use ``use``) at hours 3, 6 and 9."""
    folder = folder / hashlib.sha256(source.encode()).hexdigest()[:12]   # one library to a folder: a loaded one is kept
    folder.mkdir(exist_ok=True)
    library, tables = host_library(folder, source), CASE["tables"].view(np.float32).copy()
    weather, soil_type, n = CROPS["weather"], CROPS["soil_type"], CROPS["soil_type"].size
    size = {"1:nsl": 9, "1:nlcat": 21, "1:nscat": 16, "kms:kme": 1}

    def blank(entry):
        return {a["name"]: np.zeros((*(size[d] for d in a["dim"] if d in size), n), "f4" if a["type"] == "float" else "i4")
                for a in ruc.ARGUMENTS[entry]}

    def call(entry, values):
        layout = ruc.ARGUMENTS[entry]
        present, stop = np.ones(n, "i4"), np.array([n, 0], "i4")
        pointers = [values[a["name"]].ctypes.data for a in layout] + [present.ctypes.data for a in layout if a["optional"]]
        if entry == "land_ruc_land":
            pointers += [stop.ctypes.data, 0, 0]
        pointers = (ctypes.c_ulonglong * len(pointers))(*pointers)
        error, work = np.zeros(1, "i4"), np.zeros((ruc.WORK_WORDS, n), "f4")
        run = getattr(library, f"oracle_{entry}")
        run.argtypes, run.restype = [ctypes.c_void_p] * 4 + [ctypes.c_int], None
        for cell in range(n):
            library.set_cell(cell)
            run(pointers, tables.ctypes.data, work.ctypes.data, error.ctypes.data, n)
        assert error[0] == 0

    state = blank("land_ruc_land")
    extents = [a["name"] for a in ruc.ARGUMENTS["land_ruc_land"] if a["name"] in ruc.ARENA_COLUMN_EXTENTS]
    green, green_min, green_max, albedo, leaf, skin, deep, height = CROPS["surface"]
    for name, value in dict({k: 1 for k in (*extents, "kds", "kde", "kms", "kme", "kts", "kte")}, nsl=9, frpcpn=1, nlcat=21,
                            nscat=16, mosaic_lu=1, mosaic_soil=1, iswater=17, isice=15, rdlai2d=1, globalcells=1, dt=dt,
                            xice_threshold=0.5, cp=1004.5, rovcp=287 / 1004.5, g0=9.80616, lv=2.5e6, stbolt=5.67051e-8, xland=1,
                            vegfra=green, shdmin=green_min, shdmax=green_max, alb=albedo, albbck=albedo, snoalb=0.55,
                            emiss=0.95, lai=leaf, soilt=skin, soilt1=skin, tbot=deep, z3d=height, qvg=weather[0, 1], chklowq=1,
                            ivgtyp=use, isltyp=soil_type, mavail=0.3).items():
        state[name][...] = value
    state["zs"][:] = np.array([0, 0.01, 0.04, 0.1, 0.3, 0.6, 1, 1.6, 3], "f4")[:, None]
    state["landusef"][use - 1] = state["soilctop"][soil_type - 1, np.arange(n)] = 1
    moisture = CROPS["soil_water"]
    state["tso"][:], state["soilmois"][:], state["sh2o"][:] = CROPS["soil_temperature"], moisture, moisture
    start = blank("init_rucinit")
    start["ncells"][:], start["nsoillevels"][:] = 1, 9
    shared = dict(ivgtyp="ivgtyp", isltyp="isltyp", tslb="tso", smois="soilmois", xice="xice", smfr3d="smfr3d", sh2o="sh2o",
                  mavail="mavail", znt="znt", snow="snow", snowh="snowh")
    call("init_rucinit", {**start, **{name: state[other] for name, other in shared.items()}})
    found = []
    for step in range(1, int(hours * 3600 / dt) + 1):
        time = (step - 0.5) * dt / 3600
        row, part = int(time), time - int(time)
        air, vapour, pressure, longwave, sun, exchange, rho = weather[row] * (1 - part) + weather[row + 1] * part
        for name, value in dict(ktau=step, t3d=air, qv3d=vapour, p8w=pressure, glw=longwave, chs=exchange, rho3d=rho,
                                flqc=exchange * rho * state["mavail"], flhc=exchange * rho * 1004.5).items():
            state[name][...] = value
        state["gsw"][:] = np.float32(sun) * (1 - state["alb"])
        call("land_ruc_land", state)
        if step * dt % 10800 == 0:
            found.append((state["lh"].copy(), state["hfx"].copy()))
    return np.array(found)


def test_iowa_july_crops_give_the_air_more_of_their_heat_as_vapour(tmp_path, monkeypatch):
    """The ground's evaporating share over all eight columns at hours 3, 6 and 9: the pinned form about a third, ``leaf``
    and ``crop`` about a half, ``fao56`` more again."""
    monkeypatch.delenv("WOOF_HEX_RUC_SNOW", raising=False)
    found = {word: fluxes(tmp_path, ruc.forecast_source("fast", None, word)).sum(-1) for word in water.FORMS}
    share = {word: latent / (latent + sensible) for word, (latent, sensible) in ((w, f.T) for w, f in found.items())}
    assert ((share["leaf"] > share["ruclsm"] + 0.1) & (share["crop"] > share["ruclsm"] + 0.1)
            & (share["fao56"] > share["leaf"] + 0.1)).all(), share


def test_the_crop_form_leaves_forest_as_it_was(tmp_path, monkeypatch):
    monkeypatch.delenv("WOOF_HEX_RUC_SNOW", raising=False)
    pinned, crop = (fluxes(tmp_path, ruc.forecast_source("fast", None, word), use=5, hours=3) for word in ("ruclsm", "crop"))
    assert np.array_equal(pinned, crop)
