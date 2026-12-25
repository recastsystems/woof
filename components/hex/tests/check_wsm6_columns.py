"""Replay strict WSM6 on every column of each supplied history.

This is a single-call scheme test with saved dry theta, pressure, dry
density, geometric thicknesses and mixing ratios. Run through the top
of the file with no writeback truncation. Test host math uses glibc.
Use --omit-ground to verify the water check on a precipitating state.
"""

import argparse
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path

import netCDF4
import numpy as np
from woof.hex.mpasphys import wsm6_v842 as wsm
from wsm6_oracle.replay import CONSTANTS

HERE = Path(__file__).with_name("wsm6_oracle")


def kernel(tmp, nz, mode):
    changes = tuple(wsm.CORRECT_MODE_SOURCE) if mode == "correct" else ()
    text = wsm.cuda_source(
        (HERE / "host_math.hpp").read_text(),
        max_levels=nz,
        corrections=changes,
        numerics="strict",
    )
    text = text.replace("#include <cupy/complex.cuh>", "")
    # Initialization is a function of the constants and hail flag alone.
    # Like the cooperative implementation, copy one initialized state
    # within the batch. Validate the last column against a separate
    # single-column call with its own full initialization below.
    init = """ state_parameters(S);int err=0;
 mp_wsm6_init(S,c[15],c[16],100.f,c[17],c[2],hail,err);"""
    assert text.count(init) == 1
    text = text.replace(
        init,
        """ static Wsm6State cached{};
 int err=0;
 if (i == 0) {
    state_parameters(S);
    mp_wsm6_init(S,c[15],c[16],100.f,c[17],c[2],hail,err);
    cached=S;
 } else S=cached;""",
    )
    text = (
        (HERE / "host_glibc.hpp").read_text()
        + "\n"
        + text
        + r"""
extern "C" void batch(int nz, int n, float dt, const float* c, float *v,
    float *s, float *r, const float *pi, int *status) {
    for (int i=0; i<n; ++i) {
        blockIdx.x=i;
        wsm6_columns(nz,n,n,dt,0,c,v,s,r,nullptr,nullptr,pi,1,1,0,0,status);
    }
}
"""
    )
    name = Path(tmp) / f"wsm{nz}{mode}.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-x",
            "c++",
            "-fPIC",
            "-shared",
            "-O2",
            "-ffp-contract=off",
            "-",
            "-o",
            str(name),
        ],
        input=text.encode(),
        check=True,
    )
    f = ct.CDLL(str(name)).batch
    f.argtypes = [ct.c_int, ct.c_int, ct.c_float] + [ct.c_void_p] * 6
    f.restype = None
    return f


def replay(d, path, dt, compiled, omit, limit):
    area = d["areaCell"][:].astype("d")
    area /= area.sum()
    n, nz = d["rho"].shape[1:]
    dz = np.diff(d["zgrid"][:], axis=1)
    data = np.array(
        [d[k][0] for k in ("theta", *wsm.VOLUME_NAMES[1:7], "rho", "pressure")] + [dz],
        "f",
    )
    assert np.isfinite(data).all() and data[7:].min() > 0
    names = wsm.VOLUME_NAMES[1:7]
    initial = data.astype("d")
    m = initial[7] * initial[9]
    stock = {
        key: np.sum(a * m * area[:, None])
        for key, a in zip(names, initial[1:7], strict=True)
    }
    pi = (data[8] / 1.0e5) ** (CONSTANTS[3] / CONSTANTS[1])
    results = {}
    for mode, func in compiled.items():
        surface = np.zeros((7, n), "f")
        final = np.empty_like(data)
        for i in range(0, n, 1024):
            selection = slice(i, i + 1024)
            v = np.ascontiguousarray(data[:, selection, :].transpose(0, 2, 1))
            nv = v.shape[2]
            s = np.zeros((7, nv), "f")
            r = np.zeros((3, nz, nv), "f")
            exner = pi[selection].T.copy()
            status = np.full(nv, -1, "i")
            single = [a[..., -1:].copy() for a in (v, s, r, exner, status)]
            func(
                nz,
                nv,
                dt,
                *(a.ctypes.data for a in (CONSTANTS, v, s, r, exner, status)),
            )
            assert not status.any() and np.isfinite(v).all() and np.isfinite(s).all()
            func(nz, 1, dt, CONSTANTS.ctypes.data, *(a.ctypes.data for a in single))
            for a, b in zip((v, s, r, exner, status), single, strict=True):
                assert np.array_equal(a[..., -1:].view("u4"), b.view("u4"))
            surface[:, selection] = s
            final[:, selection, :] = v.transpose(0, 2, 1)
        assert np.array_equal(data[7:], final[7:])
        delta = final - initial
        change = {
            key: np.sum(a * m * area[:, None])
            for key, a in zip(names, delta[1:7], strict=True)
        }
        ground = {
            key: np.sum(a * area)
            for key, a in zip(wsm.SURFACE_NAMES, surface, strict=True)
            if key in ("rain", "snow", "graupel")
        }
        water0 = sum(stock.values())
        col = (m * delta[1:7].sum(axis=0)).sum(axis=1)
        residual = col + (0 if omit else surface[0])
        net = (residual * area).sum()
        spacing = 2**-23 * (water0 + abs(np.sum(col * area)) + abs(ground["rain"]))
        fusion = (
            change["qi"]
            + change["qs"]
            + change["qg"]
            + ground["snow"]
            + ground["graupel"]
        )
        sensible = (m * delta[0] * pi * area[:, None]).sum() * CONSTANTS[1]
        report = {
            "input": path.name,
            "mode": mode,
            "dt_s": dt,
            "n": n,
            "levels": nz,
            "stock": stock,
            "change": change,
            "ground": ground,
            "rain_liquid": ground["rain"] - ground["snow"] - ground["graupel"],
            "omitted": omit,
            "separate_initializations_checked": (n + 1023) // 1024,
            "delta": np.sum(col * area),
            "residual_mm": net,
            "abs_column_mean_mm": np.sum(abs(residual) * area),
            "max_column_mm": abs(residual).max(),
            "equivalent_W_m2": net * 2.5e6 / dt,
            "screen_mm": spacing,
            "enthalpy_proxy_W_m2": (sensible + 2.5e6 * change["qv"] - 3.5e5 * fusion)
            / dt,
        }
        if limit is not None:
            report["top_levels_kept"] = limit
            report["discarded_condensate_mm"] = (
                (m * area[:, None])[:, limit:]
                * final[2:7, :, limit:].astype("d").sum(axis=0)
            ).sum()
        results[mode] = report
        print(json.dumps(report, allow_nan=False), flush=True)
    current = results["correct"]
    assert abs(current["residual_mm"]) <= current["screen_mm"], current["residual_mm"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, nargs="+")
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--omit-ground", action="store_true")
    parser.add_argument("--levels-kept", type=int)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        with netCDF4.Dataset(args.history[0]) as first:
            levels = first["rho"].shape[-1]
        functions = {mode: kernel(root, levels, mode) for mode in ("exact", "correct")}
        for filename in args.history:
            with netCDF4.Dataset(filename) as state:
                state.set_auto_mask(False)
                assert state["rho"].shape[-1] == levels
                replay(
                    state,
                    filename,
                    args.dt,
                    functions,
                    args.omit_ground,
                    args.levels_kept,
                )
