"""Exercise atmospheric tendency handoff on successive full saved states.

The imposed rates are forecast differences divided by elapsed seconds.
They are a test input at the interface, not a diagnosis of the stored
forecast's component rates. Use the PBL slots only. Check the actual
single-precision assembly expressions against independent reductions.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

import netCDF4
import numpy as np
from woof.hex.cuda_physics_v841 import _MPAS_V842_SOURCE, RV_OVER_RD_F32
from woof.hex.mpasphys.budget_v842 import Budget


def compile_host(root):
    source = _MPAS_V842_SOURCE
    part = source[
        source.index('extern "C" __global__ void mpas_rk_cells') : source.index(
            "// MPAS-Model v8.4.2 mpas_atmphys_update.F"
        )
    ]
    prefix = """
#define __global__
#define mpas_add(a,b) ((a)+(b))
#define mpas_mul(a,b) ((a)*(b))
#define mpas_div(a,b) ((a)/(b))
struct Idx { int x; };
static Idx blockDim{1}, blockIdx{0}, threadIdx{0};
"""
    wrapper = """
extern "C" void run(int nz,int n,int e,float rv,float** ptr) {
    int indices[8] = {0,-1,-1,-1,-1,-1,-1,-1};
    const float* rates[17] = {ptr[3],ptr[4]};
    for (int i=0; i<nz*n; ++i) {
        threadIdx.x = i;
        mpas_rk_cells_v842_f32(nz,n,n,1,1,0,0,0,indices,indices,rv,
            ptr[0],ptr[1],ptr[2],rates,ptr[5],ptr[6],ptr[7]);
    }
    for(int i=0; i<nz*e; ++i) {
        threadIdx.x=i;
        mpas_rk_edges_v842_f32(nz,e,e,1,0,1,ptr[8],ptr[9],nullptr,ptr[10],ptr[11]);
    }
}
"""
    so = Path(root) / "assembly.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-x",
            "c++",
            "-O3",
            "-shared",
            "-ffp-contract=off",
            "-fPIC",
            "-",
            "-o",
            str(so),
        ],
        input=(prefix + part + wrapper).encode(),
        check=True,
    )
    func = ct.CDLL(str(so)).run
    func.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_void_p]
    func.restype = None
    return func


def replay(d0, d1, func, omit):
    def read(k, d=d0):
        return np.ascontiguousarray(d[k][0].T, "f")

    def time(d):
        return datetime.strptime(
            d["xtime"][:].tobytes().decode().strip(), "%Y-%m-%d_%H:%M:%S"
        )

    dt = (time(d1) - time(d0)).total_seconds()
    assert dt > 0
    zz = d0["zz"][:].astype("f")
    mass = read("rho") / zz.T
    levels, n = mass.shape
    dt32 = np.float32(dt)
    dz = (np.diff(d0["zgrid"][:], axis=1) * zz).mean(axis=0, dtype="d")
    theta = read("theta")
    qv = read("qv")
    t = (read("theta", d1) - theta) / dt32
    v = (read("qv", d1) - qv) / dt32
    theta *= 1 + RV_OVER_RD_F32 * qv
    u = read("u")
    du = (read("u", d1) - u) / dt32
    coe = d0["cellsOnEdge"][:].astype("i") - 1
    valid = (coe >= 0).all(axis=1)
    e = len(coe)
    assert u.shape == (levels, e) and coe.max() < n
    edge_mass = np.empty_like(u)
    for k in range(levels):
        edge_mass[k] = 0.5 * (mass[k, coe[:, 0]] + mass[k, coe[:, 1]])
    edge_mass[:, ~valid] = 0
    out_t, out_v, out_m = (np.zeros_like(mass) for _ in range(3))
    out_u, tmp = np.empty_like(u), np.empty_like(u)
    arrays = [mass, theta, qv, t, v, out_t, out_v, out_m, edge_mass, du, out_u, tmp]
    assert all(a.flags.c_contiguous and a.dtype == np.float32 for a in arrays)
    ptrs = np.array([x.ctypes.data for x in arrays], dtype=np.uintp)
    func(levels, n, e, RV_OVER_RD_F32, ptrs.ctypes.data)
    assert not out_m.any() and np.array_equal(tmp, du)
    if omit:
        out_u[:, ::2] = 0
        out_t[:, ::2] = 0
        out_v[:, ::2] = 0
    mesh = NS(
        area_cell=d0["areaCell"][:], dv_edge=d0["dvEdge"][:], dc_edge=d0["dcEdge"][:]
    )
    saved = NS(exner=(read("pressure") / 1e5) ** (287 / 1004.5), normal_velocity=u)
    atm = NS(state=NS(rho=mass), saved=saved, mesh=mesh, vertical=NS(dzw=dz))
    c = NS(
        cp=np,
        dycore=NS(atmosphere=atm),
        session=NS(layout=NS(dimensions={"nCells": n})),
        names=["qv"],
    )
    b = Budget(c, dt, None)
    fields = {
        "tend_rtheta_physics": out_t,
        "tend_ru_physics": out_u,
        "scalars_tend": out_v[None],
    }
    b.coupled(
        mass,
        edge_mass,
        theta,
        qv,
        {"rthblten": t, "rqvblten": v},
        fields,
        0,
        RV_OVER_RD_F32,
        e,
        {"pbl": du},
    )
    violations = []
    for name in ["heat", "vapor", "normal", "work"]:
        r = {k.split(".")[1]: x for k, x in b.row.items() if k.endswith("." + name)}
        err = r["actual"] - r["expected"]
        screen = r["magnitude"] * 2**-23
        rate = (
            1 / dt
            if name in ("heat", "work")
            else 2.5e6 / dt
            if name == "vapor"
            else None
        )
        print(
            json.dumps(
                {
                    "field": name,
                    "start": str(time(d0)),
                    "dt_s": dt,
                    "n": n,
                    "e": e,
                    "levels": levels,
                    **r,
                    "signed": err,
                    "screen": screen,
                    "W_m2": err * rate if rate else None,
                },
                allow_nan=False,
            )
        )
        if r["abs_error"] > screen:
            violations.append(name)
    assert not violations, violations


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--omit-alternating", action="store_true")
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory() as tmp,
        netCDF4.Dataset(args.before) as d0,
        netCDF4.Dataset(args.after) as d1,
    ):
        d0.set_auto_mask(False)
        d1.set_auto_mask(False)
        replay(d0, d1, compile_host(tmp), args.omit_alternating)
