"""Check directed flux weights at a near-tangential wind on a real MPAS mesh.

Run with a mesh path. Compile the package's scalar kernel bodies for a CPU
with contraction disabled. Float64 promotes arithmetic on the *stored* grid
weights to separate a coefficient defect from arithmetic roundoff.
"""

import ctypes
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np

from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import _MPAS_DYN_CUDA


def compile_host(directory, dtype):
    prefix = """
    #include <cmath>
    #define __device__
    #define __forceinline__ inline
    #define __global__
    struct Index {int x;} blockDim{1}, threadIdx{0};
    thread_local Index blockIdx;
    using std::fmax;
    """
    src = _MPAS_DYN_CUDA
    if dtype == np.float64:
        src = re.sub(r"\bfloat\b", "double", src).replace("fmaxf(", "fmax(")
    for name, signature in re.findall(
        r'extern "C" __global__ void (mpas_\w+)\(([^)]+)\)', src
    ):
        if not (name.startswith("mpas_div_") or name.startswith("mpas_4d_step_")):
            continue
        signature = re.sub(r"//[^\n]*", "", signature)
        names = [item.split()[-1] for item in signature.split(",")]
        src += f"""
        extern "C" void run_{name}(int start, int count, {signature}){{
            #pragma omp parallel for schedule(static)
            for(int idx=start; idx<start+count; ++idx){{
                blockIdx.x=idx;
                {name}({",".join(names)});
            }}
        }}
        """
    lib = Path(directory) / (np.dtype(dtype).name + ".so")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-ffp-contract=off",
            "-fopenmp",
            "-std=c++17",
            "-x",
            "c++",
            "-",
            "-o",
            str(lib),
            "-shared",
            "-fPIC",
        ],
        input=(prefix + src).encode(),
        check=True,
    )
    dll = ctypes.CDLL(str(lib))
    scalar = ctypes.c_float if dtype == np.float32 else ctypes.c_double

    def call(name, *args):
        fn = getattr(dll, "run_mpas_" + name + "_f32")
        fn.restype = None

        def arg(a):
            if isinstance(a, np.ndarray):
                assert a.flags.c_contiguous and a.dtype in (np.int32, dtype)
                return ctypes.c_void_p(a.ctypes.data)
            return scalar(a) if isinstance(a, float) else ctypes.c_int(a)

        fn(*(arg(a) for a in args))

    return call


def read(path):
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        coc, eoc, coe = [
            ds[k][:].astype("i") - 1
            for k in ("cellsOnCell", "edgesOnCell", "cellsOnEdge")
        ]
        ne = ds["nEdgesOnCell"][:].astype("i")
        a, dv, angle = [
            ds[k][:].astype("d") for k in ("areaCell", "dvEdge", "angleEdge")
        ]
        n, m = coc.shape
        valid = (np.arange(m) < ne[:, None]) & (coc >= 0) & (eoc >= 0)
        coc = np.where(valid, coc, -1).astype("i")
        fac = np.where(
            valid,
            np.where(coe[eoc, 0] == np.arange(n)[:, None], 1.0, -1.0)
            * dv[eoc]
            * 0.5
            / a[:, None],
            0.0,
        )
        flux = [(fac * f(angle[eoc])).astype("f") for f in (np.cos, np.sin)]
        return (
            n,
            len(ds.dimensions["nVertLevels"]),
            m,
            coc,
            ne,
            *flux,
            a.astype("f"),
            (valid.sum(1) == ne).astype("f"),
        )


def directed(call, geom, dtype):
    n, k, m, neighbors, degree, x, y, area, w = geom
    i, s = np.where((neighbors >= 0) & (w[:, None] > 0) & (w[neighbors] > 0))
    j = neighbors[i, s]
    r = np.argmax(neighbors[j] == i[:, None], axis=1)
    assert (neighbors[j, r] == i).all()
    ex, ey = x[i, s].astype(dtype), y[i, s].astype(dtype)
    ratio = area[j].astype(dtype) / area[i].astype(dtype)
    rx = -x[j, r].astype(dtype) * ratio
    ry = -y[j, r].astype(dtype) * ratio
    u = np.full(ex.size, 5.0, dtype=dtype)
    v = -(ex * u) / np.where(ey != 0, ey, 1)
    v = np.nextafter(v, np.where(ey > 0, -np.inf, np.inf).astype(dtype))
    # Inflow is the negative of the divergence weight.
    aa = -(ex * u + ey * v)
    bb = -(rx * u + ry * v)
    flips = (aa > 0) & (bb <= 0) & (np.abs(v) < 20) & (rx != ex)
    ti = np.flatnonzero(flips)[0]
    ii, jj = int(i[ti]), int(j[ti])
    p, q = ii * k + k // 2, jj * k + k // 2
    z = lambda: np.zeros((n, k), dtype=dtype)
    fields = [z() for _ in range(8)]
    fields[0].flat[q], fields[1].flat[q], fields[3].flat[q] = u[ti], v[ti], 1.0
    seed = [z() for _ in fields]
    seed[3].flat[p] = 1.0
    dx, dy = z(), z()
    fixed = (n, k, m, neighbors, degree)
    ec, es, a, weight = [t.astype(dtype) for t in [x, y, area, w]]
    call("div_adj", q, 1, *fixed, ec, es, a, weight, seed[3], dx, dy)
    bg = (
        z(),
        weight,
        np.zeros(n, dtype=dtype),
        z(),
        z(),
        z(),
        12.0,
        4.5,
        1.0,
        5.5,
        float(np.float32(1.0 / 90)),
    )
    outputs = [z() for _ in fields]
    neg = (-ec, -es)
    call("4d_step_fwd", p, 1, *fixed, *neg, *bg, *fields, *outputs)
    grad = [z() for _ in fields]
    call("4d_step_adj", q, 1, *fixed, *neg, a, *bg, *fields, *seed, *grad)
    ad = grad[0].flat[q]
    fd = -12.0 * float(ex[ti])
    print(
        json.dumps(
            dict(
                shape=[n, k],
                type=np.dtype(dtype).name,
                source=jj,
                destination=ii,
                count_interior=len(i),
                wrong_coeff=int(np.sum(rx != ex)),
                constructed_flips=int(flips.sum()),
                forward_dtheta=float(outputs[3].flat[p]),
                incoming=float(aa[ti]),
                rebuilt=float(bb[ti]),
                divergence=float(ex[ti]),
                div_ad=float(dx.flat[q]),
                expected=float(fd),
                actual=float(ad),
                relative=abs((float(ad) - fd) / fd),
            )
        )
    )
    return outputs[3].flat[p] > 0 and dx.flat[q] == ex[ti] and ad == dtype(fd)


if __name__ == "__main__":
    geometry = read(sys.argv[1])
    with TemporaryDirectory() as d:
        results = [
            directed(compile_host(d, t), geometry, t) for t in (np.float32, np.float64)
        ]
    assert all(results), results
