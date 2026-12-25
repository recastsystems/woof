"""MYNN's search for z/L, the stability of the lowest layer, reaches its answer in a default run.

Breakage: over rough ground in light wind the search creeps down to the answer in ever smaller steps. Where 19 steps were not
enough it took its own first guess, a z/L about five times too large, so the heat flux jumped by up to 146 W/m2 between
two columns a few thousandths of a degree apart: 1,801 of the 846,671 stable land columns of the night of 24 January 2026
in the HRRR's analysis. A default run now halves the interval that holds the answer.
"""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import binary32_source as b32, sf_mynn_v842 as mmm
from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600 as v600, sf_mynnsfc_v610 as v610
from test_ruc_snow_forms import HOST

MATHS = "".join(f"#define SL_{name} {function}\n" for name, function in (
    ("LOG", "logf"), ("EXP", "expf"), ("POW", "powf"), ("ATAN", "atanf"), ("SQRT", "sqrtf"))) + (
    "#define __noinline__\n#define __forceinline__ inline\nstatic struct { int x; } blockIdx, blockDim, threadIdx;\n")
CALL = """
extern "C" void search(const float *ri, const float *za, const float *z0, const float *zt, float *out, int n) {{
    int error = 0; {init};
    for (int i = 0; i < n; i++) {{
        float zol; m_{part}li_etal_2010(zol, ri[i], za[i] / z0[i], z0[i] / zt[i]);
        out[i] = m_{part}zolrib(ri[i], za[i], z0[i], zt[i], logf((za[i] + z0[i]) / z0[i]), logf((za[i] + zt[i]) / zt[i]), zol, 0{tables});
    }}
}}
"""
NOAA = dict(init="m_drv_psi_init(0, error)", tables=", psim_stab, psih_stab, psim_unstab, psih_unstab")
SURFACES = {"MPAS-A": (mmm, "", dict(init="m_psi_init(0)", tables="")),
            **{f"{name} {part}": (module, part + "_", NOAA) for name, module in (("v6.0.0", v600), ("v6.1.0", v610))
               for part in ("land", "water", "ice")}}


def searches(folder, surface):
    """(the scheme's own search, a default run's) for ``surface``, on the processor."""
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    module, part, words = SURFACES[surface]
    made = []
    for name, text in (("own", module.SOURCE), ("default", b32.surface_root(module.SOURCE))):
        library = folder / f"{name}.so"
        subprocess.run(["c++", "-x", "c++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-o", library, "-"],
                       input=HOST + MATHS + "typedef float real;\n" + text + CALL.format(part=part, **words), text=True, check=True)
        loaded = ctypes.CDLL(str(library))

        def run(ri, za, z0, zt, loaded=loaded):
            arrays = [np.ascontiguousarray(a, "f4") for a in np.broadcast_arrays(ri, za, z0, zt)]
            out = np.empty(arrays[0].size, "f4")
            loaded.search(*(a.ctypes.data_as(ctypes.c_void_p) for a in (*arrays, out)), out.size)
            return out
        made.append(run)
    return made


def answer(ri, za, z0, zt):
    """z/L in stable air from the published functions (Cheng and Brutsaert 2005), by halving in binary64, at most 20."""
    momentum = lambda z: -6.1 * np.log(z + (1 + z ** 2.5) ** (1 / 2.5))
    heat = lambda z: -5.3 * np.log(z + (1 + z ** 1.1) ** (1 / 1.1))
    low, high = np.zeros_like(ri), np.full_like(ri, 20.0)
    for _ in range(60):
        z = 0.5 * (low + high)
        m = np.log((za + z0) / z0) - momentum(z * (1 + z0 / za)) + momentum(z * z0 / za)
        h = np.log((za + zt) / zt) - heat(z * (1 + z0 / za)) + heat(z * zt / za)
        above = z * np.maximum(h, 1) / np.maximum(m, 1) ** 2 > ri
        low, high = np.where(above, low, z), np.where(above, z, high)
    return 0.5 * (low + high)


@pytest.mark.parametrize("surface", SURFACES)
def test_the_search_reaches_its_answer(tmp_path, surface):
    own, default = searches(tmp_path, surface)
    ri, za, z0, zt = (a.ravel() for a in np.meshgrid(np.arange(0.01, 0.6, 0.0005), [7.5, 9.0, 20.0], [0.2, 0.5, 0.8], [1e-3, 1e-4, 1e-5]))
    true, before, after = answer(ri, za, z0, zt), own(ri, za, z0, zt), default(ri, za, z0, zt)
    gave_up = before > 2 * true + 0.1
    assert gave_up.sum() > 20 and (before / true)[gave_up].max() > 4      # the scheme's own search does fail here
    assert np.abs(after - true)[gave_up].max() < 0.001                   # and the default run has the answer
    assert np.abs(after - np.where(true > 19.99, after, true)).max() < 0.1   # the scheme's own stop, 0.01 a step, stays elsewhere
    changed = after != before
    assert changed.sum() < 0.05 * ri.size and (after[changed] < before[changed]).all()


@pytest.mark.parametrize("surface", SURFACES)
def test_past_the_limit_it_is_the_limit_and_warm_ground_keeps_its_search(tmp_path, surface):
    own, default = searches(tmp_path, surface)
    ri, za, z0, zt = (a.ravel() for a in np.meshgrid(np.arange(-2, 0, 0.003), [7.5, 20.0], [1e-4, 0.03, 0.8], [1e-5, 0.005]))
    assert np.array_equal(own(ri, za, z0, zt), default(ri, za, z0, zt))
    assert default([2.0], [7.5], [1e-4], [1e-5])[0] >= 20.0


def test_a_default_run_has_it_and_strict_numerics_does_not():
    texts = [mmm._cuda_source(), mmm._cuda_source(stable="gfs"), v600.cuda_source(), v610.cuda_source(), v610.cuda_source(waves=True)]
    for text, searches_held in zip(texts, (1, 1, 3, 3, 3)):
        assert b32._ZOL_SOLVED not in text and b32.default_text(text, "strict") == text
        made = b32.default_text(text, "fast")
        assert made.count(b32._ZOL_SOLVED) == searches_held and b32.default_text(made, "fast") == made
    assert v610.fast_cuda_source().count(b32._ZOL_SOLVED) == 3
