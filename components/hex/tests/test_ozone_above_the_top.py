# SPDX-License-Identifier: Apache-2.0
"""RP18 and SW5: the layer the sun solver adds above the model top holds the climatology's own ozone from the top to space.

THE BREAKAGE THIS PREVENTS: that layer took the ozone at half the top's pressure, 11 hPa, where ozone is richest: 175 Dobson units for
149 above a 22.8 hPa top, and 1.0 W/m2 too little sun at the ground."""
import ctypes as ct
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import rrtmg_sw_v842 as sw

PIN = np.array([0.5, 1.0, 1.5, 2.2, 3.3, 5.0, 7.0, 10.0, 15.0, 22.0, 32.0, 50.0, 80.0, 150.0, 400.0, 1000.0], np.float32)
O3 = np.array([1.6, 2.6, 3.9, 5.3, 6.8, 7.9, 8.6, 8.9, 8.3, 6.6, 4.8, 2.6, 1.0, .25, .06, .03], np.float32) * 1e-6


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
def test_the_added_layer_holds_the_mean_from_the_top_to_space(tmp_path):
    import inspect
    source = inspect.getsource(sw)
    begin = source.index("__device__ float mpas_ozone_interp(")
    text = source[begin:source.index("// MPAS module_ra_rrtmg_sw.F:10197-10550, radiation", begin)]
    code = tmp_path / "ozone.cpp"
    code.write_text("#include <cmath>\nusing std::fminf;\n#define __device__ static\n#define FADD(a,b) ((a)+(b))\n#define FSUB(a,b) ((a)-(b))\n"
                    "#define FMUL(a,b) ((a)*(b))\n#define FDIV(a,b) ((a)/(b))\n" + text +
                    'extern "C" float mean(float p,int n,const float* a,const float* b){return mpas_ozone_mean_above(p,n,a,b);}\n'
                    'extern "C" float at(float p,int n,const float* a,const float* b){int u=0;return mpas_ozone_interp(p,n,a,b,u);}\n')
    subprocess.run(["c++", "-O1", "-shared", "-fPIC", str(code), "-o", str(tmp_path / "o.so")], check=True)
    library = ct.CDLL(str(tmp_path / "o.so"))
    for name in ("mean", "at"):
        getattr(library, name).restype = ct.c_float
        getattr(library, name).argtypes = [ct.c_float, ct.c_int, ct.c_void_p, ct.c_void_p]
    ask = lambda name, p: getattr(library, name)(p, PIN.size, PIN.ctypes.data, O3.ctypes.data)
    for top in (0.2, 0.5, 3.0, 10.0, 22.8, 50.0, 1100.0):
        p = (np.arange(200000) + 0.5) * top / 200000
        exact = np.where(p < PIN[0], O3[0] * p / PIN[0], np.interp(p, PIN, O3)).mean()
        assert ask("mean", top) == pytest.approx(exact, rel=1e-4)
    assert ask("at", 11.4) > 1.1 * ask("mean", 22.8)                                      # what the layer was given


def test_correct_mode_asks_for_it_on_both_routes_and_exact_mode_does_not():
    from woof.hex.mpasphys.driver_v842 import resolve_namelist as mpas
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as rrfs
    assert [sw.ozone_above(2, ids, "SW5") for ids in ((), ("SW4",), ("SW5",))] == [2, 2, 3] and sw.ozone_above(0, ("RP18",)) == 0
    for resolve, suite, finding in ((rrfs, "hrrrv5", "SW5"), (mpas, "convection_permitting", "RP18")):
        text = f"&physics\nconfig_physics_suite='{suite}'\n/"
        assert finding in resolve(text, default_backend="hex-cuda", physics_mode="correct").corrections
        assert finding not in resolve(text, default_backend="hex-cuda", physics_mode="exact").corrections

