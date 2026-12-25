"""RUC's snow on land: the pinned form and the operational HRRR branch's, through this package's own RUC source.

One thin-snow column (Scandinavia, 19 December 2026 12Z, air at 1.4 C) with twelve amounts of snow, six hours at 12 s.
The reference skin temperatures are the Fortran's: WRF 4.6.1 for the pinned form, the HRRR's WRF branch for ``hrrr``.
"""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import ruc_lsm_8c9f1a8 as ruc
from woof.hex.mpasphys.rrfs import ruc_snow_hrrr as snow

CASE = np.load(Path(__file__).with_name("fixtures") / "ruc_thin_snow_column.npz")
HOST = """#include <cmath>
#define RUCDEV
#define __constant__
#define __device__
#define __global__
static int cell_index = 0;
static float __fadd_rn(float a, float b) { return a + b; }
static float __fsub_rn(float a, float b) { return a - b; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fdiv_rn(float a, float b) { return a / b; }
static float __fsqrt_rn(float a) { return sqrtf(a); }
static float gfk_pow(float a, float b) { return powf(a, b); }
static float gfk_exp_fma(float a) { return expf(a); }
static float gfk_log(float a) { return logf(a); }
static float ruc_log10f_rn(float a) { return log10f(a); }
static float sfire_tanhf(float a) { return tanhf(a); }
static float glibc_cosf(float a) { return cosf(a); }
static void atomicOr(int *p, int x) { *p |= x; }
extern "C" void set_cell(int c) { cell_index = c; }
"""


def host_library(folder, source):
    """The land entries of the RUC source, compiled for the processor; one call runs the cell ``set_cell`` names."""
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    source = source.replace("int c=blockIdx.x*blockDim.x+threadIdx.x; if(c>=nc)return;", "int c=cell_index;")
    source = source.replace("if(blockIdx.x!=0 || threadIdx.x!=0)return;", "")
    begin = source.index('extern "C" __global__ void ruc_land_tile_preflight')
    source = source[:begin] + source[source.index('extern "C" __global__ void oracle_land_ruc_land'):]
    library = folder / "ruc.so"
    subprocess.run(["c++", "-x", "c++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-o", library, "-"],
                   input=HOST + source, text=True, check=True)
    library = ctypes.CDLL(str(library))
    library.ruc_tbq_init()
    return library


def skin_and_cover(folder, source, *, hours=6, dt=12.0):
    """{hour: (skin temperature K, snow cover)} of the twelve columns."""
    library, tables = host_library(folder, source), CASE["tables"].view(np.float32).copy()
    amounts, (use, soil, green, albedo, leaf, canopy, skin, density) = CASE["snow_mm"], CASE["head"]
    n, profile, forcing = len(amounts), CASE["profile"], CASE["forcing"]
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
    for name, value in dict({k: 1 for k in (*extents, "kds", "kde", "kms", "kme", "kts", "kte")}, nsl=9, frpcpn=1, nlcat=21,
                            nscat=16, mosaic_lu=1, mosaic_soil=1, iswater=17, isice=15, rdlai2d=1, globalcells=1, dt=dt,
                            xice_threshold=0.5, cp=1004.5, rovcp=287 / 1004.5, g0=9.80616, lv=2.5e6, stbolt=5.67051e-8, xland=1,
                            vegfra=green, shdmin=5, shdmax=95, alb=albedo, albbck=albedo, snoalb=0.55, emiss=0.95, lai=leaf,
                            canwat=canopy, soilt=skin, soilt1=skin, tbot=profile[-1, 0], z3d=40, qvg=forcing[0, 1], chklowq=1,
                            ivgtyp=int(use), isltyp=int(soil), mavail=0.6).items():
        state[name][...] = value
    state["zs"][:] = np.array([0, 0.01, 0.04, 0.1, 0.3, 0.6, 1, 1.6, 3], "f4")[:, None]
    state["landusef"][int(use) - 1] = state["soilctop"][int(soil) - 1] = 1
    state["tso"][:], state["soilmois"][:], state["sh2o"][:] = profile[:, :1], profile[:, 1:], profile[:, 1:]
    state["snow"][:], state["snowh"][:], state["snowc"][:] = amounts, amounts / np.float32(density), amounts >= 10
    start = blank("init_rucinit")
    start["ncells"][:], start["nsoillevels"][:] = 1, 9
    shared = dict(ivgtyp="ivgtyp", isltyp="isltyp", tslb="tso", smois="soilmois", xice="xice", smfr3d="smfr3d", sh2o="sh2o",
                  mavail="mavail", znt="znt", snow="snow", snowh="snowh")
    call("init_rucinit", {**start, **{name: state[other] for name, other in shared.items()}})
    found = {}
    for step in range(1, int(hours * 3600 / dt) + 1):
        time = (step - 0.5) * dt / 3600
        row = min(len(forcing) - 1, max(1, int(time)))
        part = min(1.0, max(0.0, time - row))
        air, vapour, pressure, longwave, sun, exchange, rho = forcing[row - 1] * (1 - part) + forcing[row] * part
        for name, value in dict(ktau=step, t3d=air, qv3d=vapour, p8w=pressure, glw=longwave, chs=exchange, rho3d=rho,
                                flqc=exchange * rho, flhc=exchange * rho * 1004.5).items():
            state[name][...] = value
        state["gsw"][:] = np.float32(sun) * (1 - state["alb"])
        call("land_ruc_land", state)
        if step * dt in (3600, 21600):
            found[int(step * dt / 3600)] = state["soilt"].copy(), state["snowc"].copy()
    return found


@pytest.mark.parametrize("form", snow.FORMS)
def test_thin_melting_snow_matches_the_fortran_of_its_form(tmp_path, form):
    found = skin_and_cover(tmp_path, ruc.forecast_source("strict", snow=form))
    for hour, (skin, cover) in found.items():
        np.testing.assert_allclose(skin, CASE[f"{form}_{hour}h_skin_k"], rtol=0, atol=0.015, err_msg=f"{form} {hour} h")
        np.testing.assert_allclose(cover, CASE[f"{form}_{hour}h_cover"], rtol=0, atol=0.002, err_msg=f"{form} {hour} h")


def test_three_millimetres_of_snow_no_longer_take_the_warmth_of_the_cell():
    bare, thin = (CASE["hrrr_1h_skin_k"][i] for i in (0, 4))
    assert CASE["snow_mm"][4] == 3 and bare - thin < 0.2 < 0.8 < bare - CASE["ruclsm_1h_skin_k"][4]


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_the_default_is_the_hrrrs_form_and_strict_numerics_keeps_the_pinned_source(monkeypatch, numerics):
    monkeypatch.delenv(snow.FORM_ENV, raising=False)
    monkeypatch.setenv("WOOF_HEX_RUC_WATER", "ruclsm")     # the snow's own change alone
    monkeypatch.delenv("WOOF_HEX_RUC_HEAT", raising=False)
    default = ruc.forecast_source(numerics)
    monkeypatch.setenv(snow.FORM_ENV, "ruclsm")
    pinned = ruc.forecast_source(numerics)
    assert (pinned == ruc.CUDA_SOURCE) is (numerics == "strict") and "HRRR branch's snow" not in pinned
    monkeypatch.setenv(snow.FORM_ENV, "hrrr")
    changed = ruc.forecast_source(numerics)
    assert default == (pinned if numerics == "strict" else changed)
    assert changed == snow.apply(pinned) != pinned
    assert changed.count("the HRRR branch's snow") == len(snow._PREPARE) + len(snow._TEMPERATURE)


def test_an_unknown_form_is_refused(monkeypatch):
    monkeypatch.setenv(snow.FORM_ENV, "wrf")
    with pytest.raises(ValueError, match="WOOF_HEX_RUC_SNOW 'wrf' is not one of ruclsm, hrrr"):
        ruc.forecast_source()


def test_a_prebuilt_device_image_holds_the_pinned_form_only(monkeypatch):
    monkeypatch.setenv("MPAS_RUC_DEVICE_IMAGE", "ruc.cubin")
    monkeypatch.setenv(snow.FORM_ENV, "hrrr")
    with pytest.raises(ValueError, match="pinned snow form"):
        ruc._module(0)


def test_the_kernel_packs_hold_the_form_a_plain_run_asks_for(monkeypatch):
    from woof.hex.cuda_backend import aot_build
    from woof.hex.mpasphys.binary32_source import default_text
    monkeypatch.delenv(snow.FORM_ENV, raising=False)
    for numerics in ("strict", "fast"):
        rows = [row for row in aot_build.physics_inventory(numerics=numerics) if row["physics_family"] == "rrfs_ruc_lsm"]
        text = ruc.shared_math_source() + ruc.forecast_source(numerics)
        # Fast numerics holds each unit in both its forms: a default run's binary32 text and the one behind the switch.
        forms = {text, default_text(text, numerics)}
        assert len(rows) == 2 * len(forms) and {row["source"] for row in rows} == forms
