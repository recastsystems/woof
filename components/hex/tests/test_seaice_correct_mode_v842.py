"""RP3's sea-ice half: the ice of a part-ice cell starts from its own temperature, as the native correct-mode referee does."""
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import seaice_v842 as seaice
from woof.hex.mpasphys.driver_v842 import Backend, resolve_namelist, table_declarations

CAPTURES = Path(__file__).parent / "sfclay_mm5_oracle/rp3/captures"
THRESHOLD = np.float32(0.02)


def referee(sst, tsk, xice):
    """seaice_component_tsk, correct_referee/mpas_atmphys_lsm_shared.F:60-103, in single precision."""
    f = np.float32
    ice_cell = (xice >= THRESHOLD) & (xice <= f(1))
    sea = np.maximum(sst, f(271.4))
    with np.errstate(all="ignore"):
        ice = np.maximum((tsk - (f(1) - xice) * sea) / xice, f(221.4))
    ice = np.where((xice < f(0.2)) & (tsk < f(253.15)), f(253.15), ice)
    ice = np.where((xice < f(0.1)) & (tsk < f(263.15)), f(263.15), ice)
    return np.where(ice_cell, ice, tsk).astype(f), np.where(ice_cell, sea, tsk).astype(f)


def pristine(tsk, xice):
    """correct_tsk_over_seaice, mpas_atmphys_lsm_shared.F:22-57."""
    f = np.float32
    ice_cell = (xice >= THRESHOLD) & (xice <= f(1))
    ice = np.where((xice < f(0.2)) & (tsk < f(253.15)), f(253.15), tsk)
    ice = np.where((xice < f(0.1)) & (ice < f(263.15)), f(263.15), ice)
    return np.where(ice_cell, ice, tsk).astype(f), np.where(ice_cell, np.maximum(tsk, f(271.4)), tsk).astype(f)


def fields(step):
    n = int(np.fromfile(step / "block.dimensions.nCellsSolve.bin", np.int32)[0])
    return [np.fromfile(step / f"sfc_input.{name}.bin", np.float32)[:n] for name in ("sst", "skintemp", "xice")]


def cases():
    """The recorded native steps, and one made column set: every edge of the rule, and broken ice in cold air."""
    for step in sorted(CAPTURES.glob("*/s*")):
        yield f"{step.parent.name}-{step.name}", fields(step)
    xice = np.repeat(np.float32([0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.5, 0.9, 0.999, 1]), 7)
    tsk = np.tile(np.float32([210, 230, 250, 260.7, 264, 271.4, 280]), 11)
    yield "made", [np.resize(np.float32([271.3, 273, 0]), xice.size), tsk, xice]


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    """The emitted seaice_from_MPAS and seaice_to_MPAS, both texts, run on the processor."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    folder, programs = tmp_path_factory.mktemp("seaice"), {}
    for name, corrections in (("exact", ()), ("correct", ("RP3",))):
        text = seaice.cuda_source(4, corrections)
        kernels = text[text.index('extern "C" __global__ void seaice_from_MPAS('):]
        names = "\n".join(re.findall(r"^#define (?:P_\w+ \d+|F\(name\).*)$", text, re.M))
        (folder / f"{name}.cc").write_text(f"""#include <cmath>
#include <cstdio>
#define __global__ static
struct D {{ int x; }}; static D blockDim{{1}}, blockIdx{{0}}, threadIdx{{0}};
static float si_add(float a,float b){{return a+b;}} static float si_sub(float a,float b){{return a-b;}}
static float si_mul(float a,float b){{return a*b;}} static float si_div(float a,float b){{return a/b;}}
{names}
{kernels.replace('extern "C" ', '')}
static float store[60][200000]; static float* a[60];
int main(int argc,char** argv) {{
  int n=atoi(argv[1]); for(int k=0;k<60;++k) {{ a[k]=store[k]; for(int i=0;i<n;++i) store[k][i]=0.5f; }}
  if(fread(store[59],4,n,stdin)!=(size_t)n||fread(a[P_tsk],4,n,stdin)!=(size_t)n||fread(a[P_xice],4,n,stdin)!=(size_t)n) return 2;
#ifdef P_sst
  a[P_sst]=store[59];
#endif
  for(blockIdx.x=0;blockIdx.x<n;++blockIdx.x) seaice_from_MPAS(a,n,0.02f,0.65f,0.001f,3.0f,0,0);
  fwrite(a[P_tsk],4,n,stdout); fwrite(a[P_tsk_sea],4,n,stdout);
  for(blockIdx.x=0;blockIdx.x<n;++blockIdx.x) seaice_to_MPAS(a,n,0.02f);
  fwrite(a[P_tsk],4,n,stdout);
}}
""".replace("#include <cstdio>", "#include <cstdio>\n#include <cstdlib>"))
        programs[name] = folder / name
        subprocess.run([compiler, "-O1", "-ffp-contract=off", str(folder / f"{name}.cc"), "-o", str(programs[name])], check=True)

    def run(name, sst, tsk, xice):
        done = subprocess.run([str(programs[name]), str(tsk.size)], input=sst.tobytes() + tsk.tobytes() + xice.tobytes(),
                              stdout=subprocess.PIPE, check=True)
        return np.frombuffer(done.stdout, np.float32).reshape(3, tsk.size)
    return run


@pytest.mark.parametrize("name,columns", cases(), ids=[name for name, _ in cases()])
def test_both_texts_equal_their_native_routine_word_for_word(emitted, name, columns):
    sst, tsk, xice = columns
    part = (xice >= THRESHOLD) & (xice < 1)
    assert part.any() and (xice == 0).any(), name
    for text, (ice, sea) in (("exact", pristine(tsk, xice)), ("correct", referee(sst, tsk, xice))):
        got = emitted(text, sst, tsk, xice)
        assert got[0].tobytes() == ice.tobytes() and got[1].tobytes() == sea.tobytes(), (name, text)
    correct, exact = emitted("correct", sst, tsk, xice), emitted("exact", sst, tsk, xice)
    # Open water and whole ice: the ice's start and the stored mean are the same in both modes (the referee's lower limit of
    # 221.4 K apart). The water's temperature under whole ice differs, and its weight there is nought.
    same = ~part & (tsk >= np.float32(221.4))
    assert correct[0][same].tobytes() == exact[0][same].tobytes() and correct[2][same].tobytes() == exact[2][same].tobytes()
    # A two-component state that nothing changed comes back as the stored mean, where no floor took hold.
    free = part & (xice >= np.float32(0.2)) & (referee(sst, tsk, xice)[0] > np.float32(221.4))
    if free.any():
        assert np.abs(correct[2][free] - tsk[free]).max() <= 1.0e-4


def test_half_a_cell_under_cold_ice_keeps_the_ice_cold(emitted):
    """Ice of 250 K beside water of 271.4 K: the stored mean is 260.7 K, and the old text started the ice from it."""
    sst, xice = np.float32([271.0]), np.float32([0.5])
    tsk = np.float32([260.7])
    assert emitted("exact", sst, tsk, xice)[0][0] == np.float32(260.7)
    assert abs(emitted("correct", sst, tsk, xice)[0][0] - 250.0) < 1e-3


def test_exact_mode_keeps_its_text_and_a_changed_source_refuses(monkeypatch):
    assert seaice.cuda_source(4).endswith(seaice._CORE_SOURCE) and "P_sst" not in seaice.cuda_source(4)
    monkeypatch.setattr(seaice, "_CORE_SOURCE", seaice._CORE_SOURCE.replace("F(tsk_sea)=fmaxf(F(tsk_sea),271.4f);", ""))
    with pytest.raises(RuntimeError, match="RP3"):
        seaice.cuda_source(4, ("RP3",))


@pytest.mark.parametrize("suite", ("convection_permitting", "mesoscale_reference"))
def test_a_plain_run_of_both_suites_applies_RP3_whole(suite):
    text = f"&physics\nconfig_physics_suite='{suite}'\n/"
    on_gpu = dict(default_backend="hex-cuda")
    run = resolve_namelist(text, physics_mode="correct", **on_gpu)
    assert "RP3" in run.corrections and not any(gap.finding == "RP3" for gap in run.gaps)
    assert "RP3" not in resolve_namelist(text, physics_mode="exact", **on_gpu).corrections
    assert "RP3" not in resolve_namelist(text, physics_mode="correct", correct_skip=("RP3",), **on_gpu).corrections
    assert {"LB2", "RP3", "SD2"} == table_declarations("seaice", run.selectors["seaice"], Backend.HEX_CUDA)


@pytest.mark.parametrize("corrections", ((), ("RP3",), ("RP1",)))
def test_the_slot_passes_only_its_own_correction(monkeypatch, corrections):
    seen = []
    monkeypatch.setattr(seaice, "driver_seaice", lambda *args, **kw: seen.append(kw["corrections"]))
    seaice.launch_slot(SimpleNamespace(
        dt=18.0, scheme="sf_noah", corrections=corrections, pools={"diag_physics": {}, "sfc_input": {}, "seaice_shared": {}},
        options={"config_frac_seaice": True, "config_microp_scheme": "mp_thompson", "config_convection_scheme": "off"}))
    assert seen == [("RP3",) if "RP3" in corrections else ()]


@pytest.mark.gpu
def test_the_card_gives_the_same_words():
    cp = pytest.importorskip("cupy")
    sst, tsk, xice = dict(cases())["made"]
    n, ones = tsk.size, lambda value=0.5: cp.full(tsk.size, value, dtype=cp.float32)
    diag = {name: ones() for name in (*seaice._DIAG_FIELDS, *seaice.OPTIONAL_FIELDS)}
    surface = {name: ones() for name in seaice._SFC_FIELDS if name != "tslb"}
    surface.update(tslb=cp.full((4, n), 260, dtype=cp.float32), skintemp=cp.asarray(tsk), xice=cp.asarray(xice), sst=cp.asarray(sst))
    column = {name: cp.full((2, n), 1, dtype=cp.float32) for name in ("t3d", "qv3d", "p8w3d", "dz8w")}
    for corrections, want in (((), pristine(tsk, xice)), (("RP3",), referee(sst, tsk, xice))):
        work = seaice.seaice_from_MPAS(diag, surface, column, seaice.options_from_MPAS(18.0, config_frac_seaice=True),
                                       lsm_scheme="sf_noah", microp_scheme="off", convection_scheme="off", corrections=corrections)
        assert (work["tsk"].get().tobytes(), work["tsk_sea"].get().tobytes()) == tuple(x.tobytes() for x in want)
