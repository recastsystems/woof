"""The z/L search of WRF 4.6.1's and WRF 4.8.0's MYNN surface layers reaches its answer in a fast run.

Breakage: over rough ground in light wind the search creeps to the answer in ever smaller steps. Where 19 were not enough it
took its first guess, a z/L 5 to 9 times too large. That was 1,801 of 846,671 stable land columns of one winter analysis
at 3 km, and their heat flux was 23 W/m2 off on average and 146 at most. ``gsl_wrf39`` has a search of its own
(tests/test_mynn_sfclay_gsl_wrf39.py).
"""
import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest

from woof.core import mynn_surface, mynnsfc_b66187f
from woof.core.kernels import _KDIR

HOST = """#include <cmath>
typedef float real;
#define __constant__ static
#define __device__ static
#define __global__
#define __noinline__
#define __forceinline__ inline
#define SL_LOG logf
#define SL_EXP expf
#define SL_POW powf
#define SL_ATAN atanf
#define SL_SQRT sqrtf
static struct { int x; } blockIdx, blockDim, threadIdx;
static float __fadd_rn(float a, float b) { return a + b; }
static float __fsub_rn(float a, float b) { return a - b; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fdiv_rn(float a, float b) { return a / b; }
static float __fsqrt_rn(float a) { return sqrtf(a); }
"""
CALL = """
extern "C" void search(const float *ri, const float *za, const float *z0, const float *zt, float *out, int n) {{
    {init}
    for (int i = 0; i < n; i++) {{
        float lz = logf((za[i] + z0[i]) / z0[i]), lt = logf((za[i] + zt[i]) / zt[i]), zol; {first}; out[i] = {search};
    }}
}}
"""


def _texts(surface):
    """(WRF's, a fast run's) text of one surface's search, for the processor."""
    if surface == "wrf_461":
        unit = (_KDIR / "mynn_surface.cu").read_text(encoding="utf-8")
        text = unit[unit.index("__device__ __noinline__ real mynn_li_etal_2010("):unit.index("#ifdef MYNN_SFCLAY_GSL_WRF39")]
        # The published functions (Cheng and Brutsaert 2005) stand for the unit's tables of them.
        psi = "".join(f"static float mynn_psi{k}_stable(float z) {{ return -{a}f * logf(z + powf(1 + powf(z, {b}f), {c}f)); }}\n"
                      f"static float mynn_psi{k}_unstable(float z) {{ return 2 * logf(0.5f * (1 + sqrtf(1 - 16 * z))); }}\n"
                      for k, a, b, c in (("m", 6.1, 2.5, 0.4), ("h", 5.3, 1.1, 1 / 1.1)))
        call = CALL.format(init="", first="zol = mynn_li_etal_2010(ri[i], za[i] / z0[i], z0[i] / zt[i])",
                           search="mynn_zolrib(ri[i], za[i], z0[i], zt[i], lz, lt, zol)")
        return HOST + psi + text + call, "#define MYNN_ZOLRI_SOLVE 1\n" + HOST + psi + text + call
    unit, part = (_KDIR / "mynnsfc_b66187f.cu").read_text(encoding="utf-8"), surface
    call = CALL.format(init="int error = 0; m_drv_psi_init(0, error);",
                       first=f"m_{part}_li_etal_2010(zol, ri[i], za[i] / z0[i], z0[i] / zt[i])",
                       search=f"m_{part}_zolrib(ri[i], za[i], z0[i], zt[i], lz, lt, zol, 0, psim_stab, psih_stab, psim_unstab, psih_unstab)")
    return HOST + unit + call, HOST + mynnsfc_b66187f.solved_search(unit) + call


def _searches(folder, surface):
    if not shutil.which("c++"):
        pytest.skip("no C++ compiler")
    made = []
    for n, text in enumerate(_texts(surface)):
        library = folder / f"{n}.so"
        subprocess.run(["c++", "-x", "c++", "-std=c++17", "-O1", "-ffp-contract=off", "-fPIC", "-shared", "-w", "-o", library, "-"],
                       input=text, text=True, check=True)
        loaded = ctypes.CDLL(str(library))

        def run(ri, za, z0, zt, loaded=loaded):
            arrays = [np.ascontiguousarray(a, "f4") for a in np.broadcast_arrays(ri, za, z0, zt)]
            out = np.empty(arrays[0].size, "f4")
            loaded.search(*(a.ctypes.data_as(ctypes.c_void_p) for a in (*arrays, out)), out.size)
            return out
        made.append(run)
    return made


def _answer(ri, za, z0, zt):
    """z/L in stable air from the published functions, by halving in binary64, at most 20."""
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


@pytest.mark.parametrize("surface", ["wrf_461", "land", "water", "ice"])
def test_the_search_reaches_its_answer(tmp_path, surface):
    own, fast = _searches(tmp_path, surface)
    ri, za, z0, zt = (a.ravel() for a in np.meshgrid(np.arange(0.01, 0.6, 0.0005), [7.5, 9.0, 20.0], [0.2, 0.5, 0.8], [1e-3, 1e-4, 1e-5]))
    true, before, after = _answer(ri, za, z0, zt), own(ri, za, z0, zt), fast(ri, za, z0, zt)
    gave_up = before > 2 * true + 0.1
    assert gave_up.sum() > 20 and (before / true)[gave_up].max() > 4      # WRF's own search does fail here
    assert np.abs(after - true)[gave_up].max() < 0.001                    # and a fast run has the answer
    changed = after != before
    assert not (changed & ~gave_up).any()                                 # a search that settles keeps its words
    ri, za, z0, zt = (a.ravel() for a in np.meshgrid(np.arange(-2, 0, 0.003), [7.5, 20.0], [1e-4, 0.03, 0.8], [1e-5, 0.005]))
    assert np.array_equal(own(ri, za, z0, zt), fast(ri, za, z0, zt))


def test_only_a_fast_run_compiles_it(monkeypatch):
    from woof.core.kernels import module_source
    for on in (False, True):
        monkeypatch.setattr(mynn_surface, "zolri_solve_enabled", lambda on=on: on)
        assert ("#define MYNN_ZOLRI_SOLVE 1" in module_source("mynn_surface")) is on
        assert len(re.findall("float zol_low = 0.f", mynnsfc_b66187f.module_source(fast_libm=False))) == 3 * on
