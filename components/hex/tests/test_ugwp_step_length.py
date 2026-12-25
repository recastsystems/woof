# SPDX-License-Identifier: Apache-2.0
"""UG1: the drag of small hills on a calm night does not depend on the time step.

bl_ugwp.F:626-633 divides the small-scale stress by 1 + vtemp2*dt with the step of the model: the wind over hills lost 37 % more
speed at a 12 s step than at the 20 s HRRR tuned the drag at.  The kernel text is built for the processor here; no card."""
import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import ugwp_oro_v842 as oro

NZ = 20
PREAMBLE = r"""
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <algorithm>
using std::min; using std::max;
#define __global__
#define UGWP_LEVELS 20
#define UGWP_ALPHA_FD 12.0f
#define __fsqrt_rn(x) sqrtf(x)
#define __double2float_rn(x) ((float)(x))
#define __fsub_rn(a,b) ((a)-(b))
#define atomicExch(p,v) (*(p)=(v))
#define gfk_pow(x,y) powf(x,y)
#define gfk_exp(x) expf(x)
#define glibc_sinf(x) sinf(x)
#define atan2(y,x) ((double)atan2f((float)(y),(float)(x)))
struct dim3 { int x; };
static dim3 blockDim{1},blockIdx{0},threadIdx{0};
"""


def stress(folder, corrections, seconds):
    """The two surface stresses and the wind change of a clear calm night column over hills 40 m high (spread)."""
    name = "ug" + "_".join(corrections)
    library = folder / f"{name}.so"
    if not library.exists():
        (folder / f"{name}.cpp").write_text(PREAMBLE + oro._corrected(oro.CUDA_SOURCE, corrections))
        subprocess.run(["g++", "-O1", "-shared", "-fPIC", "-ffp-contract=off", "-w", "-o", str(library),
                        str(folder / f"{name}.cpp")], check=True)
    run = ctypes.CDLL(str(library)).ugwp_oro_run
    edges = np.linspace(0.0, 2000.0, NZ + 1)
    z = 0.5 * (edges[1:] + edges[:-1])
    theta = 285.0 + 0.02 * z
    pressure, half = 1.0e5 * np.exp(-z / 8000.0), 1.0e5 * np.exp(-edges / 8000.0)
    exner = (pressure / 1.0e5) ** (287.0 / 1004.5)
    layer = {"uproj": np.full(NZ, 3.0), "vproj": np.full(NZ, 1.0), "t1": theta * exner, "q1": np.full(NZ, 0.004),
             "prsl": pressure, "prslk": exner, "zl": z, "dz": np.diff(edges)}
    layers = np.stack([layer.get(name, np.zeros(NZ)) for name in oro.LAYER_INPUTS]).astype(np.float32).reshape(-1, NZ, 1)
    ground = {"cosa": 1.0, "hpbl": 250.0, "br1": 0.4, "xland1": 1.0, "dxmeter": 3000.0, "varss": 40.0}
    surface = np.array([ground.get(name, 0.0) for name in oro.SURFACE_INPUTS], np.float32).reshape(-1, 1)
    out, ends = np.zeros((12, NZ, 1), np.float32), np.zeros((10, 1), np.float32)
    status = np.zeros(1, np.int32)
    point = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    run(point(layers), point(half.astype(np.float32).copy()), point(surface), point(np.array([3], np.int32)), point(out), point(ends),
        point(status), *(ctypes.c_float(x) for x in (9.81, 1004.5, 287.0, 461.6, 0.608, 3.1415927, seconds)), NZ, 1, 1)
    assert not status[0] and np.isfinite(out).all() and np.isfinite(ends).all()
    return out, ends


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_the_small_hill_drag_is_the_same_at_every_step(tmp_path):
    tuned, tuned_ends = stress(tmp_path, (), 20.0)
    assert oro.SURFACE_OUTPUTS[6:8] == ("dusfc_ss", "dvsfc_ss")
    drag = lambda ends: np.hypot(*ends[6:8, 0])
    assert drag(tuned_ends) > 0.0
    short, short_ends = stress(tmp_path, (), 12.0)
    assert drag(short_ends) / drag(tuned_ends) > 1.1          # native: the step of the model sits in the divisor
    for seconds in (12.0, 18.0, 20.0, 25.0):
        out, ends = stress(tmp_path, ("UG1",), seconds)
        np.testing.assert_array_equal(ends[6:8], tuned_ends[6:8])
        if seconds == 20.0:                                   # HRRR's own step: every word as before
            np.testing.assert_array_equal(out, tuned)
            np.testing.assert_array_equal(ends, tuned_ends)


def test_correct_mode_takes_it_and_exact_mode_keeps_the_pinned_text():
    assert oro._corrected(oro.CUDA_SOURCE) is oro.CUDA_SOURCE
    assert oro.fast_cuda_source(59) == oro.fast_cuda_source(59, corrections=())
    assert "vtemp2*dt" in oro.fast_cuda_source(59) and "vtemp2*dt" not in oro.fast_cuda_source(59, corrections=("UG1",))
    call = SimpleNamespace(options={}, corrections=frozenset({"UG1", "MY1"}))
    assert oro.call_corrections(call) == ("UG1",)
    assert oro.call_corrections(SimpleNamespace(options={}, corrections=frozenset())) == ()


def test_a_plain_run_applies_it():
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist
    text = "&physics\nconfig_physics_suite='hrrrv5'\n/"
    assert "UG1" in resolve_namelist(text, default_backend="hex-cuda", physics_mode="correct").corrections and "UG1" in CORRECTIONS_V842
    assert "UG1" not in resolve_namelist(text, default_backend="hex-cuda", physics_mode="exact").corrections
