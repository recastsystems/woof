"""WDM5's rain never keeps its mass without drops in fast numerics.

THE BREAKAGE THIS PREVENTS.  WRF bounds the size of a raindrop only where there are at least 0.01 drops per cubic
metre.  At steps over 20 s one call could take every drop of 4 to 22 g/kg of rain and leave the mass: such rain reads
no echo at all, or 75 to 130 dBZ when a few drops are left.  The two columns are of a storm grown at a 60 s step on a
real sounding.  Both forms are compiled for the host from the text the loader hands to NVRTC; no GPU is needed.
"""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from test_nssl2_gs_forms_agree import _SHIM

_ROOT = Path(__file__).resolve().parents[1]
_FIELDS = ("theta", "qv", "qc", "qi", "qr", "qs", "nn", "nc", "nr", "den", "p", "pii", "dz")
_DRIVE = r'''
extern "C" int drive(float** a, float* o, float dt, int nz, int n) {
    int flags = 0;
    for (int c = 0; c < n; ++c)
        flags |= wdm5_column_impl(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12],
                                  o, o + n, o + 2 * n, o + 3 * n, o + 4 * n, o + 5 * n, o + 5 * n + nz * n,
                                  o + 5 * n + 2 * nz * n, dt, nz, n, c);
    return flags;
}
'''


def _coarsest(directory, numerics):
    """Smallest inverse drop size, (4 pi rho_w N / (rho q))^(1/3) in 1/m, of the rain after one 60 s call."""
    env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
    env.update(PYTHONPATH=os.pathsep.join([str(_ROOT), env.get("PYTHONPATH", "")]), GPUWM_NUMERICS=numerics,
               WOOF_FAST_DEFAULTS="1", WOOF_BINARY32="0")
    source = subprocess.run(
        [sys.executable, "-c", "from woof.core.kernels import module_source as m; print(m('wdm5'))"],
        env=env, cwd=_ROOT, capture_output=True, text=True, timeout=300)
    assert source.returncode == 0, source.stderr[-2000:]
    shim = _SHIM.replace("#define __device__ static", "#define __device__")
    text = source.stdout.replace('extern "C" __global__', 'extern "C"')
    path = directory / f"{numerics}.cpp"
    path.write_text(shim + "static inline void atomicOr(unsigned* a, unsigned b) { *a |= b; }\n" + text + _DRIVE,
                    encoding="utf-8")
    library = path.with_suffix(".so")
    subprocess.run([shutil.which("g++"), "-O1", "-w", "-fPIC", "-shared", "-ffp-contract=off", "-o", str(library),
                    str(path)], check=True, timeout=300)
    data = json.loads((_ROOT / "tests/data/wdm5_storm_columns.json").read_text(encoding="utf-8"))
    state = {name: np.ascontiguousarray(np.array(data[name]).T, dtype=np.float32) for name in _FIELDS}
    nz, n = state["qr"].shape
    pointers = (ctypes.c_void_p * len(_FIELDS))(*(state[name].ctypes.data for name in _FIELDS))
    out = np.zeros(5 * n + 3 * nz * n, dtype=np.float32)
    assert ctypes.CDLL(str(library)).drive(pointers, out.ctypes.data_as(ctypes.c_void_p), ctypes.c_float(60.0), nz,
                                           n) == 0
    rain = state["qr"] > 1.0e-7
    assert rain.any()
    size = (12566.371 * state["nr"].astype(float) / (state["den"] * np.maximum(state["qr"], 1.0e-9))) ** (1.0 / 3.0)
    return size[rain].min()


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")
def test_rain_is_never_coarser_than_the_schemes_own_bound(tmp_path):
    assert _coarsest(tmp_path, "strict") < 100.0          # WRF's answer, kept in strict numerics
    assert _coarsest(tmp_path, "fast") > 1990.0           # the scheme's bound is 2000 per metre
