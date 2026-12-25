"""MYNN heats a layer once for the cloud water, cloud ice and snow it fills in (correct mode PB5 and MY3).

THE BREAKAGE: ``moisture_check`` fills a layer's negative cloud from its vapour and adds the latent heat to thl.
``mynn_tendencies`` then builds theta from that thl plus the latent heat of the filled cloud, so the same heat goes in
twice: 24 W/m2 on average over 1,600 real columns, 1,271 W/m2 in the worst one, from no surface and no cloud.

The fill and the theta after it are taken from the text each scheme compiles and run on the CPU. The column's heat is
cp T less the latent heat its cloud holds; a fill moves water inside the layer and may not change it.
"""
import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import bl_mynn_v842 as v842
from woof.hex.mpasphys.driver_v842 import Backend, CORRECTIONS_V842, correct_source, table_declarations
from woof.hex.mpasphys.rrfs import (bl_mynn as fork, bl_mynnedmf_c6d08709 as pinned6, bl_mynnedmf_c942418 as pinned9,
                                   bl_mynnedmf_v611 as v611)

CP, XLV, XLS = 1004.5, 2.5e6, 2.85e6
N = 6
HEAD = """#include <cmath>
#include <initializer_list>
template<class T,int R> struct MynnArray {T *p; int lo=1; void rebase(std::initializer_list<int> a) {lo=*a.begin();}
  T &operator()(int k) const {return p[k-lo];}};
struct MynnFrame {MynnFrame(int) {}};
static const int arena=0, lane_sub=0, lane_width=1;
static void mynn_lane_sync() {}
static int mynn_trip(int lo,int hi,int step) {return (hi-lo)/step+1;}
template<class T> static T mynn_max(T a,T b) {return a>b?a:b;}
template<class T> static T mynn_min(T a,T b) {return a<b?a:b;}
#define __device__ static
#define __noinline__
#define __forceinline__
"""
OPS = "".join(f"static float {p}_{n}(float a,float b) {{return a{o}b;}}\n"
              for p in ("mpas", "r6") for n, o in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")))
CONSTANTS = f"static constexpr float xlvcp={XLV / CP}f, xlscp={XLS / CP}f, zero=0.f, one=1.f, two=2.f, p5=0.5f, p9=0.9f;\n"
FIELDS = ("exner", "delp", "sqv2", "sqc2", "sqi2", "sqs2", "thl", "th", "sqc", "sqi", "sqs", "dqv", "dqc", "dqi", "dqs", "dth")


def _program(source):
    """The compiled text of moisture_check and of mynn_tendencies' lines that call it and build theta."""
    lines = source.split("\n")
    first = next(i for i, line in enumerate(lines) if "void f_moisture_check(" in line)
    last = next(i for i in range(first, len(lines)) if lines[i] == "return;")
    check = "\n".join(lines[first:last + 2])
    at = next(i for i, line in enumerate(lines) if line.startswith("f_moisture_check("))
    thetas = [i for i, line in enumerate(lines) if line.startswith("dth(k) = ") and abs(i - at) < 60]
    assert len(thetas) == 2
    begin = min(at, max(i for i in range(thetas[0]) if lines[i] == "if (flag_qi) {"))
    depth, end = 0, max(at, thetas[1])
    for i in range(begin, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if i >= end and depth == 0:
            end = i
            break
    block = [line for line in lines[begin:end + 1] if "ozone" not in line or line.startswith("if (")]
    block = "\n".join(block).replace("dozone(k)", "0.f").replace("ozone(k)", "0.f")
    arrays = "\n".join(f"MynnArray<float,1> {n}{{f+{i * N}}};" for i, n in enumerate(FIELDS))
    return (HEAD + OPS + CONSTANTS + check + '\nextern "C" void column(float *f,int ice,float delt) {\n'
            + f"int k; const int kts=1,kte={N}; const bool flag_qi=ice;\n{arrays}\n{block}\n}}\n")


def _corrected(name):
    if name == "v842":
        return correct_source(v842.MYNN_MODULE_CUDA, v842.MYNN_TEXT_CORRECTIONS, set(v842.MYNN_TEXT_CORRECTIONS), "test")
    if name == "v611":
        return v611.MODULE_CUDA
    module = {"c6d08709": pinned6, "c942418": pinned9}[name]
    return module.module_cuda(module.CORRECTIONS)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("needs g++")
    folder, done = tmp_path_factory.mktemp("fill"), {}

    def build(source):
        if source not in done:
            stem = folder / f"m{len(done)}"
            stem.with_suffix(".cpp").write_text(_program(source))
            subprocess.run([compiler, "-std=c++17", "-O1", "-w", "-shared", "-fPIC", "-o", str(stem.with_suffix(".so")),
                            str(stem.with_suffix(".cpp"))], check=True)
            call = ctypes.CDLL(str(stem.with_suffix(".so"))).column
            call.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
            done[source] = call
        return done[source]
    return build


def _heat_added(call, ice=True, dt=18.0):
    """W/m2 the fill puts into a column, layer by layer: cp T less the cloud's latent heat, after less before."""
    f = {n: np.zeros(N, np.float32) for n in FIELDS}
    f["exner"][:] = np.linspace(0.99, 0.80, N)
    f["delp"][:] = 1500.0
    f["sqv2"][:] = np.linspace(14e-3, 6e-3, N)
    f["thl"][:] = np.linspace(302.0, 306.0, N)
    # Mixing left the cloud water below zero in two layers, the ice in two, and the snow in one; one layer holds cloud.
    f["sqc2"][:] = [0.0, -4e-5, -1e-5, 3e-4, 0.0, 0.0]
    if ice:
        f["sqi2"][:] = [0.0, 0.0, -2e-5, 0.0, -3e-5, 0.0]
    f["sqc"][:], f["sqi"][:] = np.maximum(f["sqc2"], 0), np.maximum(f["sqi2"], 0)
    f["th"][:] = f["thl"] + (XLV * f["sqc"] + XLS * f["sqi"]) / CP / f["exner"]
    thl, water = f["thl"].copy(), sum(f[n].astype(float) for n in ("sqv2", "sqc2", "sqi2", "sqs2"))
    block = np.concatenate([f[n] for n in FIELDS])
    call(block.ctypes.data, int(ice), dt)
    g = {n: block[i * N:(i + 1) * N].astype(float) for i, n in enumerate(FIELDS)}
    np.testing.assert_allclose(sum(g[n] for n in ("sqv2", "sqc2", "sqi2", "sqs2")), water, rtol=1e-6)
    assert (g["sqc2"] >= 0).all() and (g["sqi2"] >= 0).all()
    theta = g["th"] + g["dth"] * dt
    heat = CP * f["exner"] * (theta - thl) - XLV * g["sqc2"] - XLS * g["sqi2"]
    return heat * f["delp"] / 9.80616 / dt


@pytest.mark.parametrize("name", ["v842", "c942418", "c6d08709", "v611"])
@pytest.mark.parametrize("ice", [True, False])
def test_a_fill_leaves_the_heat_of_its_layer_as_it_was(compiled, name, ice):
    # 2.5 W/m2 is one last place of theta in a layer of 1,500 Pa over 18 s times three terms; the fault adds 850.
    added = _heat_added(compiled(_corrected(name)), ice)
    assert np.abs(added).max() < 2.5, added


def test_the_exact_texts_keep_the_heat_of_their_own_sources(compiled):
    # MPAS-A v8.4.2 puts the latent heat of the 4e-5 kg/kg fill in twice: 4e-5 * 2.5e6 J/kg * 1500 Pa / g / 18 s.
    native = _heat_added(compiled(v842.MYNN_MODULE_CUDA))
    assert native[1] == pytest.approx(4e-5 * XLV * 1500 / 9.80616 / 18, rel=0.02)
    assert np.abs(native[[0, 3, 5]]).max() < 2.5


def test_the_correction_is_on_by_default_and_never_in_exact_mode():
    assert CORRECTIONS_V842["PB5"]["slots"] == {"pbl": ("bl_mynn",)}
    assert "PB5" in table_declarations("pbl", "bl_mynn", Backend.HEX_CUDA)
    assert correct_source(v842.MYNN_MODULE_CUDA, v842.MYNN_TEXT_CORRECTIONS, (), "test") == v842.MYNN_MODULE_CUDA
    for numerics in ("fast", "strict"):
        text = v842.module_source("", {"PB5", "RP7"}, numerics=numerics)
        assert re.search(r"th\(k\) = mpas_add\(th\(k\), mpas_mul\(mpas_div\(xlscp, exner\(k\)\), dqs2\)\);", text)


def _deck(suite, **options):
    return "&physics\n" + "\n".join([f"config_physics_suite='{suite}'", *(f"{k}={v!r}" for k, v in options.items())]) + "\n/"


def test_the_default_suite_runs_it():
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    on, off = (resolve_namelist(_deck("convection_permitting"), default_backend="hex-cuda", physics_mode=mode)
               for mode in ("correct", "exact"))
    assert "PB5" in on.corrections and not off.corrections


FORK_TABLES = ("mpasphys_rrfs", "mpasphys_rrfs_44c0849")


@pytest.mark.parametrize("table", FORK_TABLES)
@pytest.mark.parametrize("suite,scheme,ids", [
    ("rrfs_convection_permitting", "bl_mynn", {"PB1", "PB2", "PB3", "PB4", "PB5", "PB6", "PB7", "RP1", "RP7", "RP8"}),
    ("rrfs_mesoscale_reference", "bl_ysu", {"PB1", "PB2"})])
def test_the_fork_suites_correct_mpas_own_boundary_layers_as_the_mpas_suites_do(table, suite, scheme, ids):
    # Breakage prevented: both suites ran the same YSU and MYNN as mesoscale_reference and convection_permitting
    # without one of their corrections.
    from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist, specification
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    run = route_namelist(_deck(suite), physics_mode="correct", table_key=table)
    assert run.selectors["pbl"] == scheme and {i for i in run.corrections if FORK_CORRECTIONS[i]["slot"] == "pbl"} == ids
    declared = specification(run)["slots"]["pbl"]["cuda_entries"][scheme]["corrections"]
    assert ids <= set(declared) == set(table_declarations("pbl", scheme, Backend.HEX_CUDA))
    assert not route_namelist(_deck(suite), physics_mode="exact", table_key=table).corrections
    # One can be left out, the land heat needs land that returns energy, and the native library is a named gap.
    assert run.corrections - route_namelist(_deck(suite), physics_mode="correct", correct_skip=["PB2"],
                                            table_key=table).corrections == {"PB2"}
    ruc = route_namelist(_deck(suite, config_lsm_scheme="sf_ruc"), physics_mode="correct", table_key=table)
    assert ruc.selectors["land_surface"] == "sf_ruc" and "PB1" not in ruc.corrections and "PB2" in ruc.corrections
    native = route_namelist(_deck(suite) + "\n&hex_mpasphys config_pbl_backend='native-cpu' /", physics_mode="correct",
                            table_key=table)
    assert not native.corrections & ids and ids <= {gap["finding"] for gap in native.receipt()["correct_mode"]["gaps"]}


def test_the_boulac_sign_follows_the_mixing_length():
    from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist
    run = route_namelist(_deck("rrfs_convection_permitting", config_mynn_mixlength=2), physics_mode="correct")
    assert "RP8" not in run.corrections and "PB5" in run.corrections


def test_the_fork_hands_the_corrections_to_the_shared_schemes(monkeypatch):
    from dataclasses import dataclass

    @dataclass
    class Call:
        corrections: frozenset
        options: dict
    monkeypatch.setattr(fork.shared, "run_slot", lambda call: call)
    ids = frozenset({"PB5", "RP7"})
    assert fork.run_slot(Call(ids, {"config_mynn_mixlength": 2, "config_x": 1})).corrections == ids
