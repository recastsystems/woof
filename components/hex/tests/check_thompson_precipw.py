"""Run the emitted aerosol precipitation kernel on complete native initial fields.

Use a host compiler on the column loop with binary32 intermediates and
contraction disabled. The initial file supplies the dry density directly.
"""
from pathlib import Path
import argparse
import ctypes
import json
import subprocess
import tempfile

import netCDF4
import numpy as np
from woof.hex.mpasphys import thompson_aero_v842 as aerosol, thompson_v842 as core
from woof.hex.mpasphys.driver_v842 import table_declarations


def kernel(directory, label, corrections):
    text = aerosol.cuda_source(device_math_source="// host", max_levels=55,
                               numerics="strict", **({"corrections": corrections} if corrections else {}))
    pos = text.index('extern "C" __global__ void mpas_thompson_precip')
    code = text[pos:core._body_end(text, text.index("{", pos))]
    code = code.replace('int col=blockIdx.x*blockDim.x+threadIdx.x;if(col>=columns)return;',
                        'for(int col=0;col<columns;++col){')
    assert 'for(int col=' in code
    source = """
#define __global__
#define tc_add(a,b) ((a)+(b))
#define tc_sub(a,b) ((a)-(b))
#define tc_mul(a,b) ((a)*(b))
#define tc_div(a,b) ((a)/(b))
""" + code + '}'
    path = directory / (label + ".so")
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                    "-x", "c++", "-", "-o", str(path)], check=True, text=True, input=source)
    f = ctypes.CDLL(str(path)).mpas_thompson_precip
    ptr = ctypes.c_void_p
    f.argtypes = [ptr]*6 + [ctypes.c_int]*4 + [ctypes.c_float]
    f.restype = None
    return f


def run(init, reference, current):
    with netCDF4.Dataset(init) as nc:
        nc.set_auto_mask(False)
        q, rho = [np.ascontiguousarray(nc[k][0].T, dtype="f") for k in ("qv", "rho")]
        dz = np.ascontiguousarray(np.diff(nc["zgrid"][:].T, axis=0), dtype="f")
        area = nc["areaCell"][:].astype("d")
    nz, n = q.shape
    assert (dz > 0).all() and (rho > 0).all() and (area > 0).all()
    work = np.zeros((7, n), dtype="f")
    work[0] = (np.arange(n) % 101) / 16.
    work[2] = work[0] * .25
    work[4] = work[0] * .125

    def execute(f):
        out = np.zeros((8, n), dtype="f")
        ic = np.zeros(n, dtype="i")
        ptrs = [(ctypes.c_void_p*len(a))(*(r.ctypes.data for r in a)) for a in (work, out)]
        f(q.ctypes.data, rho.ctypes.data, dz.ctypes.data, *ptrs, ic.ctypes.data, nz, n, 1, 1, 3.)
        return out[0], np.concatenate((out[1:].view("u4").ravel(), ic.view("u4")))

    old, before = execute(reference)
    new, after = execute(current)
    oracle = np.add.accumulate(q*rho*dz, axis=0, dtype="f")[-1]
    exact = (q.astype("d")*rho*dz).sum(axis=0)
    row = dict(grid=n, levels=nz, area_m2=area.sum(), path=init.name,
               water_kg_m2=float(np.average(exact, weights=area)),
               before_bias_kg_m2=float(np.average(old-exact, weights=area)),
               after_bias_kg_m2=float(np.average(new-exact, weights=area)),
               before_mismatches=int(np.count_nonzero(old != oracle)),
               after_mismatches=int(np.count_nonzero(new != oracle)),
               companion_words=before.size, changed_words=int(np.count_nonzero(before != after)))
    print(json.dumps(row), flush=True)
    return bool(row["before_mismatches"] and not row["after_mismatches"] and not row["changed_words"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("init", nargs="+", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        fixes = table_declarations("microphysics", "mp_thompson_aerosols", "hex-cuda")
        native = kernel(Path(tmp), "native", ())
        correct = kernel(Path(tmp), "correct", tuple(sorted(fixes)))
        assert all([run(path, native, correct) for path in args.init])
